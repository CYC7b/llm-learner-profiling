"""Nemotron 3.5 Lightning NVFP4: ModelOpt mixed-precision identity and its pinned E4M3 KV."""
from copy import deepcopy
import json
import unittest

from learner_profiling.io import ROOT
from learner_profiling.model_profiles import (
    NEMOTRON_NVFP4_PROFILE as NAME, PROFILES, checkpoint_identity, profile_engine_options, reasoning_settings)

CHECKPOINT = ROOT / "results/pr6_preparation/nemotron35_checkpoint_20261013"
CONFIG = CHECKPOINT / "config.json"


@unittest.skipUnless(
    CONFIG.is_file() and (CHECKPOINT / "checkpoint.json").is_file(),
    "local Nemotron checkpoint metadata unavailable",
)
class NemotronProfileTest(unittest.TestCase):
    def setUp(self):
        self.model_config = json.loads(CONFIG.read_text(encoding="utf-8"))

    def test_identity_pins_the_mixed_precision_layers(self):
        identity = checkpoint_identity(self.model_config, NAME)
        self.assertEqual((identity["quant_method"], identity["quantization_bits"]), ("modelopt", None))
        self.assertEqual(identity["modelopt_layer_algos"], ["FP8", "W4A16_NVFP4"])
        self.assertEqual((identity["hidden_size"], identity["num_hidden_layers"]), (2688, 52))

    def test_other_quantization_formats_are_rejected(self):
        for edit in (lambda q: q.update(quant_algo="NVFP4"), lambda q: q.update(quant_method="compressed-tensors"),
                     lambda q: next(iter(q["quantized_layers"].values())).update(quant_algo="W4A4_NVFP4")):
            config = deepcopy(self.model_config)
            edit(config["quantization_config"])
            with self.subTest(), self.assertRaises(ValueError):
                checkpoint_identity(config, NAME)

    def test_engine_options_pin_e4m3_kv_and_no_multimodal_switch(self):
        source = {"kv_cache_dtype": "fp8_e5m2", "language_model_only": True, "max_num_seqs": 32,
                  "attention_config": {"backend": "FLASHINFER"}, "enable_prefix_caching": True}
        options = profile_engine_options(self.model_config, NAME, source, 64)
        self.assertEqual(options["kv_cache_dtype"], "fp8_e4m3")  # what "auto" resolved to in 485890
        self.assertNotIn("language_model_only", options)
        self.assertEqual(options["max_num_seqs"], 64)
        # Only this profile overrides the KV dtype (E4M3 instead of the unified E5M2).
        self.assertEqual([name for name, profile in PROFILES.items() if "kv_cache_dtype" in profile], [NAME])

    def test_thinking_matches_qwen3_format(self):
        settings = reasoning_settings(NAME)
        self.assertEqual((settings["reasoning_parser"], settings["reasoning_start_str"], settings["reasoning_end_str"]),
                         ("qwen3", "<think>", "</think>"))
        template = json.loads((CHECKPOINT / "checkpoint.json").read_text(encoding="utf-8"))["chat_template"]
        self.assertIn("{{- '<|im_start|>assistant\\n<think>\\n' }}", template)


if __name__ == "__main__":
    unittest.main()
