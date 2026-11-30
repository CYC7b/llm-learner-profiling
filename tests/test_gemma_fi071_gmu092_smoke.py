"""Gemma FlashInfer 0.92 smoke: 485122's arm with only gpu_memory_utilization lowered to 0.92."""
from pathlib import Path
import unittest

from learner_profiling.io import ROOT, read_json
from scripts import prepare_gemma_fi071_gmu092_smoke as smoke


@unittest.skipUnless(
    (ROOT / smoke.PREP / f"{smoke.ARM}.json").is_file() and Path(smoke.SOURCE).is_file(),
    "local Gemma FlashInfer 0.92 smoke preparation artifacts unavailable",
)
class ConfigTest(unittest.TestCase):
    def test_only_memory_utilization_and_identity_change(self):
        config, source = read_json(ROOT / smoke.PREP / f"{smoke.ARM}.json"), read_json(smoke.SOURCE)
        changed = {k for k in set(config) | set(source) if config.get(k) != source.get(k)}
        self.assertEqual(changed, {"experiment_revision", "run_id", "unified_runtime",
                                   "engine_options"})
        options = dict(config["engine_options"])
        self.assertEqual(options.pop("gpu_memory_utilization"), 0.92)
        self.assertEqual(source["engine_options"]["gpu_memory_utilization"], 0.95)
        self.assertEqual(options, {k: v for k, v in source["engine_options"].items() if k != "gpu_memory_utilization"})
        experiment = dict(config["unified_runtime"]["attention_experiment"])
        experiment.pop("memory_retry")
        self.assertEqual({**source["unified_runtime"]["attention_experiment"], "arm": smoke.ARM}, experiment)

    def test_frozen(self):
        # The smoke (job 485392) froze its code at cccd16b; it verifies there, not on later code.
        with self.assertRaises(ValueError):
            smoke.prepare()


if __name__ == "__main__":
    unittest.main()
