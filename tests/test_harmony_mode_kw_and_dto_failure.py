"""Per-mode KW constraints under Harmony, byte-identical non-Harmony constraints, and
schema-invalid generation DTOs recorded as failed slots (run continues)."""
import copy
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from learner_profiling.backends import VLLMBackend, validate_runtime_config
from learner_profiling.dynamic_evaluation import validate_record
from learner_profiling.dynamic_runner import run
from learner_profiling.io import ROOT, encode, read_json, read_jsonl
from learner_profiling.v4_profile_walker import judgment_decoding_schema, judgment_decoding_schema_for_mode

MODES = ("initial", "state_inheritance", "history_reconstruction", "stateless", "raw_history_rebuild")
GPTOSS_CONFIG = Path("results/pr6_preparation/gptoss20b_v8_c64_source_20261012/runtime_config.json")
GEMMA_CONFIG = Path("results/pr6_preparation/gemma4_v8_c48_source_20261012/runtime_config.json")


def stub_backend():
    backend = VLLMBackend.__new__(VLLMBackend)
    backend.tokenizer = object()
    base = SimpleNamespace(temperature=0, structured_outputs=SimpleNamespace(json=judgment_decoding_schema()))
    backend._sampling_params_for = lambda config: base
    module = ModuleType("vllm.sampling_params")
    module.StructuredOutputsParams = lambda **kwargs: ("StructuredOutputsParams", kwargs)
    return backend, base, module


def messages(mode):
    return [{"role": "user", "content": encode({"update_mode": mode})}]


class PerModeConstraintTests(unittest.TestCase):
    def test_non_harmony_constraints_are_unchanged(self):
        # Pre-change behaviour: StructuredOutputsParams(json=judgment_decoding_schema_for_mode(mode, drop)).
        backend, base, module = stub_backend()
        drop = ["minItems"]
        with patch.dict("sys.modules", {"vllm.sampling_params": module}), \
             patch("learner_profiling.gptoss_harmony.structured_outputs", side_effect=AssertionError("Harmony used")):
            for output_mode in ("parser", "delimiter", None):
                for mode in MODES:
                    config = {"mode_specific_kw_constraints": True, "decoding_schema_drop_keywords": drop}
                    if output_mode:
                        config["reasoning_output_mode"] = output_mode
                    params = backend._sampling_params_for_messages(messages(mode), config)
                    expected = ("StructuredOutputsParams", {"json": judgment_decoding_schema_for_mode(mode, drop)})
                    self.assertEqual(json.dumps(params.structured_outputs, sort_keys=True),
                                     json.dumps(expected, sort_keys=True))
            self.assertIs(backend._sampling_params_for_messages(messages("initial"), {"reasoning_output_mode": "parser"}), base)
        self.assertEqual(base.structured_outputs.json, judgment_decoding_schema())

    def test_harmony_wraps_each_mode_schema_as_structural_tag(self):
        backend, base, module = stub_backend()
        calls = []
        def wrap(tokenizer, schema):
            calls.append((tokenizer, schema))
            return ("structural_tag", json.dumps(schema, sort_keys=True))
        with patch.dict("sys.modules", {"vllm.sampling_params": module}), \
             patch("learner_profiling.gptoss_harmony.structured_outputs", side_effect=wrap):
            for mode in MODES:
                params = backend._sampling_params_for_messages(messages(mode),
                    {"mode_specific_kw_constraints": True, "reasoning_output_mode": "harmony"})
                schema = judgment_decoding_schema_for_mode(mode, None)
                self.assertEqual(params.structured_outputs, ("structural_tag", json.dumps(schema, sort_keys=True)))
                self.assertIs(calls[-1][0], backend.tokenizer)
                self.assertIsNot(params, base)
        self.assertEqual(len(calls), len(MODES))
        self.assertEqual(base.structured_outputs.json, judgment_decoding_schema())

    def test_validator_allows_harmony_but_still_requires_compile_known_fields(self):
        config = read_json(ROOT / GPTOSS_CONFIG)
        self.assertTrue(config["mode_specific_kw_constraints"])
        def message(c):
            try:
                validate_runtime_config(c)
            except (ValueError, FileNotFoundError, OSError) as error:
                return str(error)
            return ""
        self.assertNotIn("Mode-specific KW constraints", message(copy.deepcopy(config)))
        bad = copy.deepcopy(config)
        bad["compile_known_fields"] = False
        self.assertIn("Mode-specific KW constraints", message(bad))


class DtoSchemaFailureTests(unittest.TestCase):
    def test_invalid_dto_is_a_valid_failed_record_and_run_continues(self):
        config = read_json(ROOT / GEMMA_CONFIG)
        templates_path = ROOT / config["templates_path"]
        if not templates_path.is_file():
            self.skipTest("local Gold100 templates unavailable")
        templates = [t for t in read_jsonl(templates_path) if t["sequence_id"] in ("DY001", "DY002")]
        class InvalidDto:
            calls = 0
            def count_tokens(self, messages):
                return 1000
            def generate(self, messages, window_id, config):
                InvalidDto.calls += 1
                return {"text": "{}", "raw_text": "{}", "reasoning": None, "finish_reason": "stop"}
        with tempfile.TemporaryDirectory(dir=ROOT / "results") as tmp:
            records = run(templates, InvalidDto(), config, Path(tmp) / "run", conditions=("dynamic_llm",),
                          prompt_path=ROOT / config["prompt_path"], run_id="dto_failure_test")
            self.assertEqual(len(records), 4)
            for record in records:
                self.assertEqual(validate_record(record, "run"), [])
            w1 = [r for r in records if r["update_index"] == 1]
            self.assertTrue(all(r["terminal_status"] == "schema_failure" for r in w1))
            for r in w1:
                self.assertEqual(set(r["failure"]) - {"details"}, {"code", "message"})
                self.assertIn("path", r["failure"]["details"][0])
            self.assertTrue((Path(tmp) / "run" / "run_records.jsonl").exists())


    def test_target_validation_records_invalid_dto_with_run_failure_contract(self):
        from learner_profiling import dynamic_target_validation as dtv
        from learner_profiling.dynamic_synthetic import UPDATE_MODES, render_prompt
        from learner_profiling.evidence_encoding import EVIDENCE_ENCODING_HEADING
        config = read_json(ROOT / GEMMA_CONFIG)
        class InvalidDto:
            def count_tokens(self, messages):
                return 1000
            def generate_many(self, message_lists, window_ids, config):
                return [{"response": {"text": "{}", "raw_text": "{}", "reasoning": None, "finish_reason": "stop"}}
                        for _ in message_lists]
        with tempfile.TemporaryDirectory(dir=ROOT / "results") as tmp,              patch.object(dtv, "validate_runtime_config", lambda config: None):
            prompt_dir = Path(tmp) / "prompt"
            prompt_dir.mkdir()
            (prompt_dir / "index.json").write_text((ROOT / config["prompt_path"]).read_text(encoding="utf-8"),
                                                   encoding="utf-8")
            for mode in UPDATE_MODES:
                text = render_prompt(mode, ROOT / config["prompt_path"]).replace(EVIDENCE_ENCODING_HEADING, "")
                (prompt_dir / f"{mode}.md").write_text(text, encoding="utf-8")
            out = Path(tmp) / "synthetic"
            try:
                dtv.run_synthetic(config, prompt_dir / "index.json", out, "test", "unit test", backend=InvalidDto())
            except Exception:
                pass  # report/receipt steps are out of scope; generation records are written first
            rows = read_jsonl(out / "generation_records.jsonl")
        self.assertTrue(rows)
        allowed = set(read_json(ROOT / "schemas/learner_profile_v4/dynamic_run_record.schema.json")
                      ["$defs"]["failure"]["properties"])
        failed = [r for r in rows if r["walker_error"]]
        self.assertTrue(failed)
        for row in failed:
            self.assertEqual(row["terminal_status"], "schema_failure")
            self.assertLessEqual(set(row["failure"]), allowed)
            self.assertTrue(row["failure"]["code"] and row["failure"]["message"])
            self.assertEqual(row["failure"]["details"], [row["walker_error"]])


if __name__ == "__main__":
    unittest.main()
