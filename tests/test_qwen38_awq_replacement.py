"""Guard the IQ3_S-to-native-AWQ swap against changed task settings and stale loaders."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from learner_profiling.backends import validate_runtime_config
from learner_profiling.io import read_json, write_json
from learner_profiling.model_profiles import PROFILES, QWEN38_AWQ_PROFILE
from learner_profiling.synthetic import runtime_settings
from scripts.prepare_qwen38_awq_unified import replacement
from tests.test_phase2_model_profiles import FOUR_BIT_CHECKPOINTS, SOURCE, VERSIONS

UNIFIED_VERSIONS = {**VERSIONS, "transformers_version": "5.15.0", "xgrammar_version": "0.2.8"}


class Qwen38AWQReplacementTests(unittest.TestCase):
    def model(self, root):
        payload = deepcopy(FOUR_BIT_CHECKPOINTS["qwen3.6-27b-awq-int4"])
        write_json(root / "config.json", payload)
        write_json(root / "tokenizer.json", {})
        write_json(root / "tokenizer_config.json", {})
        (root / "chat_template.jinja").write_text("{{ messages | tojson }}")
        (root / "model.safetensors").write_bytes(b"native-awq-checkpoint-fixture")

    def source(self):
        source = deepcopy(SOURCE)
        source.update(UNIFIED_VERSIONS)
        source.update(vllm_version=VERSIONS["vllm_version"], torch_version=VERSIONS["torch_version"],
                      quantization="gguf", model_profile="qwen3.8-27b-gsq-rco-iq3_s",
                      hf_config_path="old-native-tokenizer", gguf_plugin_version="old-plugin")
        source["unified_runtime"] = {"model_key": source["model_profile"], "gpu_validated": True}
        source["engine_options"].update(attention_config={"backend": "FLASHINFER", "disable_flashinfer_q_quantization": True},
                                       load_format="gguf", config_format="hf",
                                       model_loader_extra_config={"mm_proj": "old-projector"})
        return source

    def test_model_swap_keeps_budgets_and_task_but_removes_gguf_paths_and_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.model(root)
            source = self.source()
            before = deepcopy(source)
            config = replacement(source, root, UNIFIED_VERSIONS)
            validate_runtime_config(config)
            self.assertEqual(source, before)
            self.assertEqual(config["model_profile"], QWEN38_AWQ_PROFILE)
            self.assertEqual(config["quantization"], "compressed-tensors")
            self.assertEqual(config["revision"], PROFILES[QWEN38_AWQ_PROFILE]["revision"])
            self.assertNotEqual(runtime_settings(config), runtime_settings(source))
            for key in ("seed", "prompt_path", "max_tokens", "thinking_token_budget", "templates_path"):
                self.assertEqual(config[key], source[key])
            for key in ("hf_config_path", "gguf_plugin_version"):
                self.assertNotIn(key, config)
            for key in ("load_format", "config_format", "model_loader_extra_config"):
                self.assertNotIn(key, config["engine_options"])
            self.assertEqual(config["engine_options"]["kv_cache_dtype"], "fp8_e5m2")
            self.assertEqual(config["engine_options"]["max_num_seqs"], 16)
            self.assertIsNone(config["authorization"])
            self.assertFalse(config["unified_runtime"]["gpu_validated"])

    def test_wrong_weight_group_size_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.model(root)
            config = read_json(root / "config.json")
            config["quantization_config"]["config_groups"]["group_0"]["weights"]["group_size"] = 128
            write_json(root / "config.json", config)
            with self.assertRaisesRegex(ValueError, "group_size"):
                replacement(self.source(), root, UNIFIED_VERSIONS)


if __name__ == "__main__":
    unittest.main()
