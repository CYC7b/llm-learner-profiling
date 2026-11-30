"""GPT-OSS v8 smoke: the 483785 task with 482208's GPT-OSS model settings, c64, package-relative bootstrap pins."""
from pathlib import Path
import unittest

from learner_profiling.io import ROOT, read_json
from scripts import prepare_gptoss_v8_smoke as smoke
from scripts.prepare_gemma_v8_smoke import MODEL_KEYS
from tests.test_gemma_v8_smoke import TASK_ONLY

SMOKE_CONFIG = ROOT / smoke.PREP / f"{smoke.ARM}.json"


@unittest.skipUnless(
    SMOKE_CONFIG.is_file() and Path(smoke.MODEL_SOURCE).is_file(),
    "local GPT-OSS smoke preparation artifacts unavailable",
)
class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.config = read_json(ROOT / smoke.PREP / f"{smoke.ARM}.json")

    def test_task_settings_equal_483785(self):
        task = read_json(smoke.TASK_SOURCE)
        for key in TASK_ONLY:
            with self.subTest(key=key):
                self.assertEqual(self.config.get(key), task.get(key))
        self.assertIs(self.config["require_evidence_refs"], True)

    def test_model_settings_come_from_482208(self):
        model = read_json(smoke.MODEL_SOURCE)
        for key in MODEL_KEYS:
            with self.subTest(key=key):
                self.assertEqual(self.config.get(key), model.get(key))
        self.assertEqual(self.config["chat_template_kwargs"]["reasoning_effort"], "medium")
        from learner_profiling.gptoss_harmony import validate
        from runtime_patches.gptoss_a100_vllm028.gptoss_ampere_fp8_028 import validate_config
        validate(self.config)
        validate_config(self.config)

    def test_engine_and_bootstrap_pins(self):
        options = self.config["engine_options"]
        self.assertEqual((options["max_num_seqs"], options["max_cudagraph_capture_size"]), (64, 64))
        self.assertEqual(options["attention_config"], {"backend": "TRITON_ATTN"})
        self.assertNotIn("language_model_only", options)
        self.assertEqual(self.config["unified_runtime"]["gptoss_a100"]["query_dtype"], "bfloat16")

    def test_frozen(self):
        # The smoke (job 484914) froze its code at 113713e; it verifies there, not on later code.
        with self.assertRaises(ValueError):
            smoke.prepare()


@unittest.skipUnless(
    SMOKE_CONFIG.is_file(),
    "local GPT-OSS smoke preparation artifacts unavailable",
)
class FormalEntryTest(unittest.TestCase):
    def test_gptoss_pins_become_package_relative(self):
        import tempfile
        from pathlib import Path
        from scripts.prepare_formal_async_repeats import prepare
        with tempfile.TemporaryDirectory(dir=ROOT / "results") as tmp:
            prepared = prepare(SMOKE_CONFIG, Path(tmp) / "prep", "gptoss_entry_test", "01:00:00")
            config = read_json(Path(tmp) / "prep/runtime_config.json")
        self.assertTrue(prepared["passed"])
        pins = config["unified_runtime"]["gptoss_a100"].get("patch_files", [])
        self.assertTrue(all(not Path(p).is_absolute() and (ROOT / p).is_file() for p in pins))


class QuantizationAliasTest(unittest.TestCase):
    def test_vllm_resolved_gptoss_mxfp4_matches_the_frozen_name(self):
        # Job 485384 stopped because vLLM reported "gpt_oss_mxfp4" for the frozen "mxfp4".
        from learner_profiling.async_repeats import QUANTIZATION_ALIASES
        self.assertEqual(QUANTIZATION_ALIASES, {"gpt_oss_mxfp4": "mxfp4"})
        if SMOKE_CONFIG.is_file():
            self.assertEqual(read_json(SMOKE_CONFIG)["quantization"], "mxfp4")


if __name__ == "__main__":
    unittest.main()
