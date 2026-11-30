"""Gemma FlashInfer 0.7.1 smoke: 483972's FlashInfer arm with only the FlashInfer build and evidence-ref constraint changed."""
from pathlib import Path
import unittest

from learner_profiling.io import ROOT, read_json
from scripts import prepare_gemma_fi071_smoke as smoke


@unittest.skipUnless(
    (ROOT / smoke.PREP / f"{smoke.ARM}.json").is_file() and Path(smoke.SOURCE).is_file(),
    "local Gemma FlashInfer smoke preparation artifacts unavailable",
)
class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.config = read_json(ROOT / smoke.PREP / f"{smoke.ARM}.json")
        self.source = read_json(smoke.SOURCE)

    def test_only_flashinfer_identity_and_evidence_refs_change(self):
        changed = {k for k in set(self.config) | set(self.source) if self.config.get(k) != self.source.get(k)}
        self.assertEqual(changed, {"experiment_revision", "run_id",
                                   "require_evidence_refs", "unified_runtime"})
        unified = {k for k in set(self.config["unified_runtime"]) | set(self.source["unified_runtime"])
                   if self.config["unified_runtime"].get(k) != self.source["unified_runtime"].get(k)}
        self.assertEqual(unified, {"attention_experiment", "note"})
        self.assertIs(self.config["require_evidence_refs"], True)  # checkpoint validation runs in the DICC preflight

    def test_flashinfer_release_and_engine(self):
        experiment = self.config["unified_runtime"]["attention_experiment"]
        self.assertEqual((experiment["flashinfer_version"], experiment["venv"]), ("0.7.1", smoke.VENV))
        self.assertNotIn("flashinfer_candidate", experiment)  # no overlay: async_repeats checks only the version
        options = self.config["engine_options"]
        self.assertEqual(options["attention_config"], {"backend": "FLASHINFER", "disable_flashinfer_q_quantization": True})
        self.assertEqual((options["kv_cache_dtype"], options["max_num_seqs"]), ("fp8_e5m2", 32))

    def test_frozen(self):
        # The smoke (job 484781) froze its code at 3153fd3; it verifies there, not on later code.
        with self.assertRaises(ValueError):
            smoke.prepare()


class ProbeTest(unittest.TestCase):
    def test_gemma_shapes(self):
        from scripts.probe_flashinfer_gemma_sm80 import LAYERS, KV_LENS
        self.assertEqual(LAYERS["sliding"], {"num_qo_heads": 32, "num_kv_heads": 16, "head_dim": 256, "window_left": 1023})
        self.assertEqual(LAYERS["global"], {"num_qo_heads": 32, "num_kv_heads": 4, "head_dim": 512, "window_left": -1})
        self.assertGreater(max(KV_LENS), 1024)  # exercises the sliding window


if __name__ == "__main__":
    unittest.main()
