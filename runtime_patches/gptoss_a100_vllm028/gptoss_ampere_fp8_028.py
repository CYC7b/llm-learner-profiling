"""Process-local E5M2-KV/BF16-query adaptation for GPT-OSS on SM80/vLLM 0.28.

The pinned constructor rejects *all* FP8 caches on SM80 because E4M3 requires
SM89. E5M2 conversions compile on SM80. Preserve that guard for every other
format, retain BF16 queries, and select E5M2 consistently for cache reads and
writes. This is preparation: kernel compilation does not prove GPU accuracy.
"""
import ast
from functools import wraps
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import textwrap

EXPECTED_VERSION = "0.28.0+cu129"
GUARD = '''self.kv_cache_dtype.startswith("fp8") and not current_platform.has_device_capability(89)'''


def validate_config(config):
    compatibility = config.get("unified_runtime", {}).get("gptoss_a100", {})
    if (config.get("model_identity", {}).get("model_type") != "gpt_oss"
            or config.get("quantization") != "mxfp4"
            or config.get("engine_options", {}).get("kv_cache_dtype") != "fp8_e5m2"
            or config.get("engine_options", {}).get("attention_config", {}).get("backend") != "TRITON_ATTN"
            or config.get("dtype") != "bfloat16"
            or config.get("tensor_parallel_size") != 1
            or config.get("vllm_version") != EXPECTED_VERSION
            or compatibility.get("query_dtype") != "bfloat16"):
        raise ValueError("Adaptation requires pinned vLLM 0.28 GPT-OSS MXFP4, BF16 queries, E5M2 KV, Triton and one SM80 GPU")


def select_dtype(platform, torch_module, capability):
    if not platform.is_cuda() or capability != (8, 0):
        raise ValueError(f"Adaptation is restricted to CUDA SM80, found {capability}")
    if platform.fp8_dtype() not in (torch_module.float8_e4m3fn, torch_module.float8_e5m2):
        raise ValueError("Unexpected platform FP8 dtype")
    type(platform).fp8_dtype = classmethod(lambda cls: torch_module.float8_e5m2)


def transform_constructor(source):
    """Change exactly one pinned FP8 guard; reject unfamiliar source shapes."""
    tree = ast.parse(textwrap.dedent(source))
    expected = ast.dump(ast.parse(GUARD, mode="eval").body)
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.If)
               and ast.dump(node.test) == expected]
    if len(matches) != 1 or len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Pinned Triton constructor's SM89 guard changed")
    guard = matches[0]
    guard.test = ast.BoolOp(op=ast.And(), values=[guard.test, ast.parse(
        'self.kv_cache_dtype != "fp8_e5m2"', mode="eval").body])
    ast.fix_missing_locations(tree)
    return tree


def adapt_triton(implementation):
    original = implementation.__init__
    if getattr(original, "_gptoss_vllm028_e5_bf16", False):
        return
    if original.__closure__:
        raise ValueError("Unexpected closure in pinned Triton constructor")
    namespace = {}
    exec(compile(transform_constructor(inspect.getsource(original)),
                 inspect.getsourcefile(original), "exec"), original.__globals__, namespace)
    modified = namespace[original.__name__]

    @wraps(original)
    def initialize(self, *args, **kwargs):
        modified(self, *args, **kwargs)
        if self.kv_cache_dtype == "fp8_e5m2":
            platform = original.__globals__["current_platform"]
            if not platform.is_cuda() or not platform.has_device_capability(80):
                raise ValueError("E5M2 exception is restricted to CUDA SM80")
            if self.fp8_dtype != original.__globals__["torch"].float8_e5m2:
                raise ValueError("E5M2 cache consumers selected another FP8 dtype")
            self.supports_quant_query_input = False

    initialize._gptoss_vllm028_e5_bf16 = True
    implementation.__init__ = initialize


def adapt_cache_writer(module):
    original = module._is_supported_kv_cache_dtype
    if getattr(original, "_gptoss_vllm028_e5_bf16", False):
        return

    @wraps(original)
    def supported(kv_cache_dtype):
        platform = module.current_platform
        if (kv_cache_dtype == "fp8_e5m2" and platform.is_cuda()
                and platform.has_device_capability(80)
                and platform.fp8_dtype() == module.torch.float8_e5m2):
            return True
        return original(kv_cache_dtype)

    supported._gptoss_vllm028_e5_bf16 = True
    module._is_supported_kv_cache_dtype = supported


def activate():
    config = json.loads(Path(os.environ["GPTOSS_A100_FP8_CONFIG_028"]).read_text())
    validate_config(config)
    if version("vllm") != EXPECTED_VERSION:
        raise ValueError("Installed vLLM differs from the pinned adaptation version")
    import torch
    from vllm.platforms import current_platform
    if not torch.cuda.is_available():
        raise ValueError("The GPT-OSS adaptation must run inside a GPU allocation")
    select_dtype(current_platform, torch, torch.cuda.get_device_capability())
    # Load after the dtype selection: module-level cache quantization constants
    # and EngineCore subprocesses must also consistently use E5M2.
    from vllm.v1.attention.backends import triton_attn
    from vllm.v1.attention.ops import triton_reshape_and_cache_flash
    adapt_cache_writer(triton_reshape_and_cache_flash)
    adapt_triton(triton_attn.TritonAttentionImpl)
    from vllm.v1.sample import thinking_budget_state
    from gptoss_thinking_budget_028 import adapt_holder
    adapt_holder(thinking_budget_state.ThinkingBudgetStateHolder)
    os.environ["GPTOSS_A100_FP8_ACTIVE_028"] = "fp8_e5m2/bfloat16"
