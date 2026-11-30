"""Regression checks for the SM80 E5M2 exception and process isolation."""
import ast
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

from learner_profiling.io import ROOT
from learner_profiling.synthetic import runtime_settings

PATCH_DIR = ROOT / "runtime_patches/gptoss_a100_vllm028"
spec = importlib.util.spec_from_file_location("compat028", PATCH_DIR / "gptoss_ampere_fp8_028.py")
compat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compat)
UPSTREAM = ROOT / "tests/fixtures/vllm028_triton_attention_init.py"


def platform(capability=80, dtype="E5"):
    return types.SimpleNamespace(
        is_cuda=lambda: True, is_xpu=lambda: False, fp8_dtype=lambda: dtype,
        has_device_capability=lambda value: capability == value,
        get_device_capability=lambda: types.SimpleNamespace(
            as_version_str=lambda: str(capability), to_int=lambda: capability),
        get_device_name=lambda: "test GPU")


class PinnedConstructorTests(unittest.TestCase):
    def implementation(self):
        tree = ast.parse(UPSTREAM.read_text())
        constructor = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                           and node.name == "__init__")
        module = ast.Module(body=[ast.ImportFrom(module="__future__",
            names=[ast.alias(name="annotations")], level=0), constructor], type_ignores=[])
        ast.fix_missing_locations(module)
        namespace = {
            "current_platform": platform(),
            "torch": types.SimpleNamespace(float8_e5m2="E5", Tensor=object),
            "AttentionType": types.SimpleNamespace(DECODER="decoder", ENCODER="encoder", ENCODER_ONLY="encoder_only"),
            "envs": types.SimpleNamespace(VLLM_TRITON_USE_TD=None),
            "get_kv_quant_mode": lambda value: types.SimpleNamespace(is_per_token_head=False),
        }
        exec(compile(module, str(UPSTREAM), "exec"), namespace)
        return type("RealConstructor", (), {"__init__": namespace["__init__"]}), namespace

    def settings(self, dtype="fp8_e5m2"):
        return dict(num_heads=64, head_size=64, scale=0.125, num_kv_heads=8,
                    alibi_slopes=None, sliding_window=None, kv_cache_dtype=dtype)

    def test_upstream_failure_and_e5_fix_keep_sinks_and_kv_format(self):
        implementation, namespace = self.implementation()
        with self.assertRaisesRegex(ValueError, "SM89"):
            implementation(**self.settings())
        compat.adapt_triton(implementation)
        sinks = types.SimpleNamespace(shape=(64,))
        fixed = implementation(**self.settings(), sinks=sinks)
        self.assertFalse(fixed.supports_quant_query_input)
        self.assertEqual(fixed.kv_cache_dtype, "fp8_e5m2")
        self.assertEqual(fixed.fp8_dtype, "E5")
        self.assertIs(fixed.sinks, sinks)
        self.assertEqual(fixed.sliding_window, (-1, -1))
        self.assertEqual(implementation(**{**self.settings(), "sliding_window": 128}).sliding_window, (127, 0))
        wrapped = implementation.__init__
        compat.adapt_triton(implementation)
        self.assertIs(implementation.__init__, wrapped)

    def test_other_guards_and_formats_are_preserved(self):
        implementation, namespace = self.implementation()
        compat.adapt_triton(implementation)
        for dtype in ("fp8", "fp8_e4m3", "fp8_per_token_head"):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "SM89"):
                implementation(**self.settings(dtype))
        self.assertTrue(implementation(**self.settings("bfloat16")).supports_quant_query_input)
        namespace["current_platform"] = platform(70)
        with self.assertRaisesRegex(ValueError, "bfloat16 requires SM80"):
            implementation(**self.settings("bfloat16"))
        with self.assertRaisesRegex(ValueError, "restricted to CUDA SM80"):
            implementation(**self.settings())

    def test_wrong_cache_dtype_consumer_fails_closed(self):
        implementation, namespace = self.implementation()
        compat.adapt_triton(implementation)
        namespace["current_platform"] = platform(dtype="E4")
        with self.assertRaisesRegex(ValueError, "another FP8 dtype"):
            implementation(**self.settings())

    def test_changed_or_duplicate_guard_is_rejected(self):
        for source in ("def __init__(self): pass", f"def __init__(self):\n if {compat.GUARD}: pass\n if {compat.GUARD}: pass"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                compat.transform_constructor(source)


class BootstrapScopeTests(unittest.TestCase):
    def config(self):
        return dict(model_identity={"model_type": "gpt_oss"}, quantization="mxfp4",
                    engine_options={"kv_cache_dtype": "fp8_e5m2", "attention_config": {"backend": "TRITON_ATTN"}},
                    dtype="bfloat16", tensor_parallel_size=1, vllm_version=compat.EXPECTED_VERSION,
                    unified_runtime={"gptoss_a100": {"query_dtype": "bfloat16"}})

    def test_scope_rejects_other_models_versions_and_backend(self):
        config = self.config()
        compat.validate_config(config)
        for key, value in (("model_identity", {"model_type": "qwen3_5"}), ("quantization", "gptq"),
                           ("dtype", "float16"), ("tensor_parallel_size", 2), ("vllm_version", "0.21.0+cu129"),
                           ("engine_options", {"kv_cache_dtype": "fp8_e5m2", "attention_config": {"backend": "FLASHINFER"}})):
            changed = deepcopy(config)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compat.validate_config(changed)

    def test_patch_identity_is_part_of_runtime_settings(self):
        config = self.config()
        before = runtime_settings(config)
        config["unified_runtime"]["gptoss_a100"]["patch_files"] = ["runtime_patches/other.py"]
        self.assertNotEqual(before, runtime_settings(config))

    def test_platform_selection_is_scoped_to_sm80(self):
        class Platform:
            @classmethod
            def fp8_dtype(cls): return "E4"
            def is_cuda(self): return True
        instance = Platform()
        torch = types.SimpleNamespace(float8_e4m3fn="E4", float8_e5m2="E5")
        with self.assertRaisesRegex(ValueError, "SM80"):
            compat.select_dtype(instance, torch, (9, 0))
        self.assertEqual(instance.fp8_dtype(), "E4")
        compat.select_dtype(instance, torch, (8, 0))
        self.assertEqual(instance.fp8_dtype(), "E5")

    def test_opt_in_only_and_bad_bootstrap_stops_generation(self):
        env = {**os.environ, "PYTHONPATH": str(PATCH_DIR)}
        env.pop("GPTOSS_A100_FP8_COMPAT_028", None)
        result = subprocess.run([sys.executable, "-c", "import sys; assert 'torch' not in sys.modules"],
                                env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        env.update(GPTOSS_A100_FP8_COMPAT_028="1", GPTOSS_A100_FP8_CONFIG_028="/nonexistent/unified-model.json")
        result = subprocess.run([sys.executable, "-c", "print('must not generate')"],
                                env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 78)
        self.assertNotIn("must not generate", result.stdout)


class InstalledBackendTests(unittest.TestCase):
    def test_real_pinned_backend_constructor_on_cpu(self):
        try:
            import torch
            from importlib.metadata import version
            if version("vllm") != compat.EXPECTED_VERSION:
                self.skipTest("Requires the new vLLM 0.28 cu129 environment")
            from vllm.v1.attention.backends import triton_attn
        except ImportError:
            self.skipTest("Requires installed DICC GPU libraries, but no GPU allocation")
        implementation = triton_attn.TritonAttentionImpl
        original = implementation.__init__
        mock_platform = platform(dtype=torch.float8_e5m2)
        settings = PinnedConstructorTests().settings()
        try:
            with patch.object(triton_attn, "current_platform", mock_platform):
                with self.assertRaisesRegex(ValueError, "SM89"):
                    implementation(**settings)
                compat.adapt_triton(implementation)
                fixed = implementation(**settings, sinks=torch.zeros(64, dtype=torch.bfloat16))
                self.assertEqual(fixed.fp8_dtype, torch.float8_e5m2)
                self.assertFalse(fixed.supports_quant_query_input)
                with self.assertRaisesRegex(ValueError, "SM89"):
                    implementation(**{**settings, "kv_cache_dtype": "fp8_e4m3"})
        finally:
            implementation.__init__ = original

    def test_real_cache_writer_accepts_only_selected_e5_on_sm80(self):
        try:
            import torch
            from importlib.metadata import version
            if version("vllm") != compat.EXPECTED_VERSION:
                self.skipTest("Requires the new vLLM 0.28 cu129 environment")
            from vllm.v1.attention.ops import triton_reshape_and_cache_flash as writer
        except ImportError:
            self.skipTest("Requires the installed DICC environment")
        original = writer._is_supported_kv_cache_dtype
        try:
            with patch.object(writer, "current_platform", platform(dtype=torch.float8_e5m2)):
                self.assertFalse(original("fp8_e5m2"))
                compat.adapt_cache_writer(writer)
                self.assertTrue(writer._is_supported_kv_cache_dtype("fp8_e5m2"))
                self.assertFalse(writer._is_supported_kv_cache_dtype("fp8_e4m3"))
                self.assertFalse(writer._is_supported_kv_cache_dtype("fp8"))
                self.assertTrue(writer._is_supported_kv_cache_dtype("bfloat16"))
                wrapped = writer._is_supported_kv_cache_dtype
                compat.adapt_cache_writer(writer)
                self.assertIs(writer._is_supported_kv_cache_dtype, wrapped)
        finally:
            writer._is_supported_kv_cache_dtype = original


if __name__ == "__main__":
    unittest.main()
