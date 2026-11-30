"""Explicit CPU integration on all 100 current students; no model or GPU validation."""
from pathlib import Path
import tempfile
import unittest

from learner_profiling.dynamic_evaluation import evaluate
from learner_profiling.dynamic_metrics import all_metrics
from learner_profiling.dynamic_offline import SimulatedBackend
from learner_profiling.dynamic_runner import run
from learner_profiling.io import ROOT, read_json, read_jsonl

GOLD100 = ROOT / "data/mooccubex_gold100_2w_v1"
GOLD100_FILES = (
    GOLD100 / "inputs/profiler_request_templates.jsonl",
    GOLD100 / "inputs/sequence_manifest.jsonl",
    GOLD100 / "accepted_reference.jsonl",
)


@unittest.skipUnless(all(p.is_file() for p in GOLD100_FILES), "local Gold100 dataset unavailable")
class Gold100PipelineTest(unittest.TestCase):
    def test_all_100_students_reach_generation_evaluation_and_metrics(self):
        templates = read_jsonl(GOLD100 / "inputs/profiler_request_templates.jsonl")
        manifest = read_jsonl(GOLD100 / "inputs/sequence_manifest.jsonl")
        gold = read_jsonl(GOLD100 / "accepted_reference.jsonl")
        sequences = {row["sequence_id"] for row in manifest}
        expected = {(sequence, week) for sequence in sequences for week in (1, 2)}
        self.assertEqual(len(manifest), 100)
        self.assertEqual(len(sequences), 100)
        for rows in (templates, gold):
            self.assertEqual(len(rows), 200)
            self.assertEqual({(r["sequence_id"], r["update_index"]) for r in rows}, expected)
        self.assertEqual(len({r["payload"]["profile_scope"]["learner_id"] for r in templates}), 100)

        # A single CPU replay tests population coverage. Five-round scheduling and
        # fault recovery stay in the small behavioural tests; this is not a formal run.
        config = {"backend": "simulated", "mode": "offline", "seed": 0,
                  "max_tokens": 4096, "max_model_len": 200000, "temperature": 0}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "gold100"
            records = run(templates, SimulatedBackend(sequences, mixed=False), config, output,
                          conditions=("dynamic_llm",), schedule="per_sequence",
                          run_id="gold100_cpu_integration")
            requests = read_jsonl(output / "requests.jsonl")
            self.assertEqual(len(records), 200)
            self.assertEqual(len(requests), 200)
            self.assertTrue(all(r["terminal_status"] == "success" for r in records))
            self.assertEqual(read_json(output / "manifest.json")["generation_kind"], "simulated_offline")
            by_slot = {(r["sequence_id"], r["update_index"]): r for r in records}
            for request in requests:
                if request["update_index"] == 2:
                    self.assertEqual(request["update_mode"], "state_inheritance")
                    self.assertEqual(request["previous_profile"]["profile"],
                                     by_slot[(request["sequence_id"], 1)]["profile"])
            rows = evaluate(records, requests, gold, templates, ("dynamic_llm",))
            result = all_metrics(rows, manifest=manifest)
        self.assertEqual(result["population"]["sequences"], 100)
        self.assertEqual(result["population"]["timepoints"], {"W1": 100, "W2": 100, "all": 200})
        self.assertEqual(result["population"]["slots"], 200)
        self.assertEqual(set(result["bootstrap"]["sequence_order"]), sequences)
        self.assertEqual(result["conditions"]["dynamic_llm"]["metrics"]
                         ["all.mastery.end_to_end.exact"]["denominator"], [200.0])


if __name__ == "__main__":
    unittest.main()
