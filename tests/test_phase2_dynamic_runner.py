"""Ticket 29: behaviour of the chronological replay runner.

Every test drives the runner through real frozen templates and an injected backend,
so what is asserted is what the runner actually persisted, not a restated intention.
"""
import copy
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from learner_profiling import dynamic_runner as runner
from learner_profiling.dynamic_offline import offline_profile as model_profile
from learner_profiling.dynamic_contracts import validate_record
from learner_profiling.dynamic_inputs import CONDITION_MODE
from learner_profiling.dynamic_synthetic import UPDATE_MODES, render_prompt
from learner_profiling.io import ROOT, encode, loads, read_json, read_jsonl, value_hash
from learner_profiling.runner import InfrastructureFailure

TEMPLATES = ROOT / "data/mooccubex_gold100_2w_v1/inputs/profiler_request_templates.jsonl"
CONFIG = {"max_tokens": 4096, "max_model_len": 200000, "temperature": 0}
LLM = ("dynamic_llm", "stateless_llm", "history_rebuild_llm")
HUMAN_KEYS = ("human_final", "annotator_id", "annotator_role", "reviewed_at",
              "review_status", "adjudication", "labels", "rationale_text")


def keys_of(value):
    """Every key name anywhere in a structure, so a check matches keys and not substrings."""
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in keys_of(v)}
    if isinstance(value, list):
        return {k for v in value for k in keys_of(v)}
    return set()


class Spy:
    """Records what the backend was handed and in what order."""

    def __init__(self, answer=model_profile, tokens=None):
        self.calls, self.answer, self.tokens = [], answer, tokens

    def count_tokens(self, messages):
        return self.tokens(messages) if self.tokens else max(1, len(encode(messages)) // 4)

    def generate(self, messages, window_id, config):
        request = loads(messages[-1]["content"])
        # Stage 1 mechanical hints are message-only; durable request equality excludes them.
        for key in ("stage1_engagement_mechanical", "stage1_mastery_mechanical", "stage1_kw_mechanical"):
            request.pop(key, None)
        self.calls.append({"annotation_item": window_id, "request": request, "messages": messages})
        answered = self.answer(request)
        if isinstance(answered, BaseException):
            raise answered
        text = answered if isinstance(answered, str) else encode(answered)
        return {"text": text, "raw_text": f"<think>weighing the evidence</think>{text}",
                "reasoning": "weighing the evidence", "finish_reason": "stop"}

    def items(self):
        return [call["annotation_item"] for call in self.calls]


@unittest.skipUnless(TEMPLATES.is_file(), "local Gold100 templates unavailable")
class RunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.all_templates = read_jsonl(TEMPLATES)

    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)

    def templates(self, *sequences):
        chosen = sequences or ("DY001", "DY002")
        return [copy.deepcopy(row) for row in self.all_templates if row["sequence_id"] in chosen]

    def run_replay(self, templates=None, backend=None, conditions=LLM, config=None, output=None, **kwargs):
        backend = Spy() if backend is None else backend
        return backend, runner.run(templates if templates is not None else self.templates(), backend,
                                   {**CONFIG, **(config or {})}, output or self.directory / "run",
                                   conditions=conditions, **kwargs)

    def indexed(self, records):
        return {(r["condition_id"], r["sequence_id"], r["update_index"]): r for r in records}

    def requests_of(self, output=None):
        rows = read_jsonl((output or self.directory / "run") / "requests.jsonl")
        return {(r["condition_id"], r["sequence_id"], r["update_index"]): r for r in rows}

    # --- the second timepoint receives this condition's own first profile ---

    def test_the_second_week_is_handed_this_condition_s_own_first_profile(self):
        spy, records = self.run_replay()
        indexed = self.indexed(records)
        requests = self.requests_of()
        for sequence in ("DY001", "DY002"):
            first = indexed[("dynamic_llm", sequence, 1)]
            second = requests[("dynamic_llm", sequence, 2)]
            self.assertEqual(second["update_mode"], "state_inheritance")
            self.assertEqual(second["previous_profile"]["profile"], first["profile"])
            self.assertEqual(second["previous_profile"]["provenance"]["condition_id"], "dynamic_llm")
            self.assertEqual(second["previous_profile"]["provenance"]["run_record_id"],
                             f"{first['run_id']}/dynamic_llm/{sequence}_W1")
        # The spy saw the same body the request file recorded.
        seen = {(call["request"]["condition_id"], call["request"]["sequence_id"],
                 call["request"]["update_index"]): call["request"] for call in spy.calls}
        self.assertEqual(seen[("dynamic_llm", "DY001", 2)], requests[("dynamic_llm", "DY001", 2)])

    def test_no_condition_ever_receives_another_condition_s_state(self):
        _, records = self.run_replay()
        requests = self.requests_of()
        first = self.indexed(records)
        for sequence in ("DY001", "DY002"):
            inherited = requests[("dynamic_llm", sequence, 2)]["previous_profile"]
            self.assertEqual(inherited["provenance"]["condition_id"], "dynamic_llm")
            self.assertEqual(inherited["profile"], first[("dynamic_llm", sequence, 1)]["profile"])
            for condition in ("stateless_llm", "history_rebuild_llm"):
                self.assertIsNone(requests[(condition, sequence, 2)]["previous_profile"])

    def test_each_condition_keeps_its_own_information_edge(self):
        _, _ = self.run_replay(conditions=(*LLM, "stage1_rules"))
        requests = self.requests_of()
        for sequence in ("DY001", "DY002"):
            self.assertEqual(requests[("stateless_llm", sequence, 2)]["history_evidence"], None)
            self.assertEqual(requests[("stage1_rules", sequence, 2)]["history_evidence"], None)
            for condition in ("dynamic_llm", "history_rebuild_llm"):
                ledger = requests[(condition, sequence, 2)]["history_evidence"]["windows"]
                self.assertEqual([w["window_id"] for w in ledger],
                                 [requests[(condition, sequence, 1)]["profile_scope"]["window_id"]])
            self.assertEqual(requests[("history_rebuild_llm", sequence, 2)]["update_mode"], "raw_history_rebuild")

    # --- a failed first week never becomes a gold injection ---

    def test_a_failed_first_profile_rebuilds_from_raw_history_and_injects_nothing(self):
        def answer(request):
            return "not json at all" if request["update_index"] == 1 else model_profile(request)
        spy, records = self.run_replay(backend=Spy(answer), conditions=("dynamic_llm",))
        indexed = self.indexed(records)
        requests = self.requests_of()
        for sequence in ("DY001", "DY002"):
            self.assertEqual(indexed[("dynamic_llm", sequence, 1)]["terminal_status"], "parse_failure")
            second = requests[("dynamic_llm", sequence, 2)]
            self.assertEqual(second["update_mode"], "history_reconstruction")
            self.assertIsNone(second["previous_profile"])
            self.assertEqual(second["upstream_failure"]["failed_update_index"], 1)
            self.assertEqual(second["upstream_failure"]["terminal_status"], "parse_failure")
            self.assertTrue(second["history_evidence"]["windows"])
            self.assertTrue(indexed[("dynamic_llm", sequence, 2)]["history_reconstruction"])
        ledger = read_jsonl(self.directory / "run/dependency_ledger.jsonl")
        self.assertEqual({row["sequence_id"] for row in ledger}, {"DY001", "DY002"})
        self.assertTrue(all(row["upstream_failure"]["code"] for row in ledger))

    def test_a_semantically_invalid_first_profile_is_not_inherited(self):
        def scope_fault(profile):
            profile["profile_scope"]["learner_id"] = "U_someone_else"

        def reference_fault(profile):
            # Structurally valid, but it cites a week this request cannot see.
            profile["engagement"]["evidence_refs"] = [{"window_id": "U_0__C_0__w999", "event_id": "x"}]
        for name, damage, bucket in (("global", scope_fault, "global"), ("field", reference_fault, "engagement")):
            with self.subTest(fault=name):
                directory = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, directory, ignore_errors=True)

                def answer(request, damage=damage):
                    profile = model_profile(request)
                    if request["update_index"] == 1:
                        damage(profile)
                    return profile
                _, records = self.run_replay(backend=Spy(answer), conditions=("dynamic_llm",),
                                             templates=self.templates("DY001"), output=directory / "run")
                first = self.indexed(records)[("dynamic_llm", "DY001", 1)]
                self.assertEqual(first["terminal_status"], "success", "the envelope stays structurally successful")
                checked = read_json(directory / "run/slots" /
                                    value_hash(("dynamic_llm", "DY001", 1)) / "semantics.json")
                if bucket == "global":
                    self.assertFalse(checked["global_ok"])
                else:
                    self.assertTrue(checked["global_ok"])
                    self.assertIs(checked["semantic_ok"][bucket], False)
                second = self.requests_of(directory / "run")[("dynamic_llm", "DY001", 2)]
                self.assertEqual(second["update_mode"], "history_reconstruction")
                self.assertEqual(second["upstream_failure"]["terminal_status"], "semantic_failure")
                self.assertIsNone(second["previous_profile"])

    def test_no_assembled_request_carries_a_human_reference_key(self):
        _, _ = self.run_replay(conditions=(*LLM, "stage1_rules"))
        for request in self.requests_of().values():
            self.assertFalse(keys_of(request) & set(HUMAN_KEYS))
            self.assertFalse(request["provenance"]["contains_human_reference"])

    def test_the_runner_never_names_the_gold_set(self):
        source = (ROOT / "learner_profiling/dynamic_runner.py").read_text(encoding="utf-8")
        for forbidden in ("gold", "human_final", "accepted_reference", "annotator"):
            self.assertNotIn(forbidden, source.replace("never loads a human label", ""))

    # --- spec 9.1 sharing ---

    def test_a_frozen_first_week_is_reused_only_for_byte_identical_requests(self):
        snapshots = {("dynamic_llm", "DY001", 1): {"request": "a", "messages": "m"},
                     ("history_rebuild_llm", "DY001", 1): {"request": "b", "messages": "n"},
                     ("stage1_rules", "DY001", 1): {"request": "a", "messages": "m"}}
        same = {"request": "a", "messages": "m"}
        self.assertEqual(runner.share_source(snapshots, same, "stateless_llm"), ("dynamic_llm", "DY001", 1))
        self.assertIsNone(runner.share_source(snapshots, {"request": "c", "messages": "m"}, "stateless_llm"))
        self.assertIsNone(runner.share_source(snapshots, {"request": "a", "messages": "z"}, "stateless_llm"))
        # A rule baseline makes no model call, so it never lends or borrows a generation.
        self.assertEqual(runner.share_source(snapshots, same, "stage1_rules"), ("stage1_rules", "DY001", 1))
        self.assertIsNone(runner.share_source({k: v for k, v in snapshots.items() if k[0] != "dynamic_llm"},
                                              same, "stateless_llm"))
        # Only a first timepoint is shareable.
        self.assertIsNone(runner.share_source({("dynamic_llm", "DY001", 2): same}, same, "stateless_llm"))

    def test_the_real_conditions_do_not_share_a_first_week_and_the_run_says_so(self):
        _, records = self.run_replay(conditions=(*LLM, "stage1_rules"))
        self.assertEqual(read_jsonl(self.directory / "run/w1_sharing.jsonl"), [])
        self.assertEqual(read_json(self.directory / "run/completion.json")["shared_w1_slots"], 0)
        requests = self.requests_of()
        bodies = {condition: encode(requests[(condition, "DY001", 1)]) for condition in LLM}
        self.assertEqual(len(set(bodies.values())), len(LLM), "condition_id is inside the frozen request body")

    def test_a_shared_slot_copies_the_frozen_answer_and_records_the_dependency(self):
        first = {("dynamic_llm", "DY001", 1): {"response": {"text": "{}", "raw_text": "{}", "reasoning": None}}}
        borrowed = first[("dynamic_llm", "DY001", 1)]
        spy, records = self.run_replay(conditions=("dynamic_llm",), templates=self.templates("DY001"))
        request = self.requests_of()[("dynamic_llm", "DY001", 1)]
        slot = self.directory / "borrowed"
        slot.mkdir()
        saved = runner.snapshot(request, runner.PROMPT, Spy(), CONFIG)
        envelope = runner.execute_slot("dynamic_run", request, saved, None, CONFIG, slot, borrowed)
        self.assertEqual(envelope["terminal_status"], "schema_failure")
        self.assertEqual(read_json(slot / "attempts/1.json"), borrowed)
        self.assertEqual(runner.execute_slot("dynamic_run", request, saved, None, CONFIG, slot, borrowed), envelope)

    # --- missing, duplicated and blocked slots ---

    def test_a_duplicated_template_slot_stops_the_run(self):
        templates = self.templates("DY001")
        with self.assertRaisesRegex(ValueError, "Duplicate template slot"):
            runner.partition(templates + [copy.deepcopy(templates[0])])

    def test_a_half_sequence_stops_the_run_instead_of_shrinking_the_plan(self):
        templates = [row for row in self.templates("DY001") if row["update_index"] == 1]
        with self.assertRaisesRegex(ValueError, "missing timepoint"):
            runner.partition(templates)

    def test_a_blocked_source_window_keeps_its_slots_as_dependency_failures(self):
        templates = self.templates()
        for row in templates:
            if row["sequence_id"] == "DY002" and row["update_index"] == 2:
                row["status"] = "coverage_unknown"
        spy, records = self.run_replay(templates=templates, conditions=("dynamic_llm", "stateless_llm"))
        indexed = self.indexed(records)
        self.assertEqual(len(records), 8, "both conditions keep both timepoints of both sequences")
        for condition in ("dynamic_llm", "stateless_llm"):
            for step in (1, 2):
                blocked = indexed[(condition, "DY002", step)]
                self.assertEqual(blocked["terminal_status"], "dependency_failure")
                self.assertEqual(blocked["failure"]["code"], "source_coverage_gap")
                self.assertIsNone(blocked["profile"])
                self.assertEqual(validate_record(blocked, "run"), [])
                self.assertEqual(indexed[(condition, "DY001", step)]["terminal_status"], "success")
        self.assertNotIn("DY002", {call["request"]["sequence_id"] for call in spy.calls})
        self.assertEqual(read_json(self.directory / "run/completion.json")["blocked_slots"], 4)
        self.assertEqual(read_json(self.directory / "run/manifest.json")["slots_per_condition"], 4)

    # --- length, never truncation ---

    def test_an_oversized_request_fails_the_slot_without_calling_the_backend(self):
        spy = Spy(tokens=lambda messages: 500000)
        _, records = self.run_replay(backend=spy, conditions=("dynamic_llm",), templates=self.templates("DY001"))
        self.assertEqual(spy.calls, [])
        for record in records:
            self.assertEqual(record["terminal_status"], "runtime_failure")
            self.assertEqual(record["failure"]["code"], "context_length_exceeded")
            self.assertIn("no truncation", record["failure"]["message"])
            self.assertIsNone(record["profile"])
            self.assertEqual(record["attempt_count"], 1, "an oversized request is not retried")

    def test_the_second_week_is_measured_with_the_profile_it_actually_receives(self):
        # A budget that a request without the previous profile clears and the real one does not.
        def tokens(messages):
            body = loads(messages[-1]["content"])
            return 5000 + (20000 if body.get("previous_profile") else 0)
        spy = Spy(tokens=tokens)
        _, records = self.run_replay(backend=spy, conditions=("dynamic_llm",),
                                     templates=self.templates("DY001"),
                                     config={"max_tokens": 4000, "max_model_len": 12000})
        indexed = self.indexed(records)
        self.assertEqual(indexed[("dynamic_llm", "DY001", 1)]["terminal_status"], "success")
        second = indexed[("dynamic_llm", "DY001", 2)]
        self.assertEqual(second["failure"]["code"], "context_length_exceeded")
        self.assertIn("empty previous_profile length passed", second["failure"]["message"])
        report = {(r["condition_id"], r["sequence_id"], r["update_index"]): r
                  for r in read_jsonl(self.directory / "run/length_report.jsonl")}
        planned = report[("dynamic_llm", "DY001", 1)]["planned_w2_budget"]
        self.assertEqual(planned["previous_profile_budget_tokens"], 4000)
        self.assertTrue(planned["empty_previous_profile_fits"])
        self.assertFalse(planned["fits_context"], "planning already reserved the profile budget")
        self.assertTrue(report[("dynamic_llm", "DY001", 2)]["budget_underestimated"])
        self.assertEqual(report[("dynamic_llm", "DY001", 2)]["planned_budget"], planned)

    def test_every_slot_records_the_length_of_the_complete_request(self):
        _, _ = self.run_replay(conditions=("dynamic_llm", "stage1_rules"))
        report = read_jsonl(self.directory / "run/length_report.jsonl")
        self.assertEqual(len(report), 8)
        for row in report:
            expected = ("not_applicable_rules" if row["condition_id"] == "stage1_rules"
                        else "actual_complete_request")
            self.assertEqual(row["length_check"], expected)
            self.assertTrue(row["fits_context"])
            self.assertEqual(bool(row["planned_w2_budget"]), row["update_index"] == 1)

    # --- attempts ---

    def test_only_an_infrastructure_failure_is_retried_and_only_three_times(self):
        attempts = []

        def answer(request):
            attempts.append(request["annotation_item"])
            return InfrastructureFailure("engine_unavailable", "the engine went away", True)
        spy, records = self.run_replay(backend=Spy(answer), conditions=("dynamic_llm",),
                                       templates=self.templates("DY001"))
        first = self.indexed(records)[("dynamic_llm", "DY001", 1)]
        self.assertEqual(first["attempt_count"], 3)
        self.assertEqual(first["canonical_attempt"], 3)
        self.assertEqual(first["terminal_status"], "runtime_failure")
        self.assertEqual(attempts.count("DY001_W1"), 3)

    def test_a_complete_but_unusable_response_is_never_resampled(self):
        for text, status in (("not json", "parse_failure"), ('{"schema_version": "learner_profile_v4"}', "schema_failure")):
            with self.subTest(status=status):
                directory = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
                spy, records = self.run_replay(backend=Spy(lambda request, t=text: t), conditions=("dynamic_llm",),
                                               templates=self.templates("DY001"), output=directory / "run")
                first = self.indexed(records)[("dynamic_llm", "DY001", 1)]
                self.assertEqual(first["terminal_status"], status)
                self.assertEqual(first["attempt_count"], 1)
                self.assertEqual(first["raw_output"], f"<think>weighing the evidence</think>{text}")
                self.assertEqual(first["reasoning_text"], "weighing the evidence")
                self.assertEqual(first["answer_channel_text"], text)

    def test_a_crash_before_persistence_costs_one_attempt_and_then_resumes(self):
        request = self.requests_of(self.run_replay(conditions=("dynamic_llm",),
                                                   templates=self.templates("DY001"))[1] and self.directory / "run")
        slot = self.directory / "interrupted"
        (slot / "attempts").mkdir(parents=True)
        (slot / "attempts/1.started.json").write_text('{"attempt": 1}', encoding="utf-8")
        body = request[("dynamic_llm", "DY001", 1)]
        spy = Spy()
        saved = runner.snapshot(body, runner.PROMPT, spy, CONFIG)
        record = runner.execute_slot("dynamic_run", body, saved, spy, CONFIG, slot)
        self.assertEqual(record["canonical_attempt"], 2, "the lost generation consumed attempt 1")
        self.assertEqual(record["terminal_status"], "success")
        self.assertEqual(read_json(slot / "attempts/1.json")["failure"]["code"], "interrupted_before_persistence")

    # --- resume ---

    def test_resuming_regenerates_nothing_and_keeps_the_original_first_profile(self):
        spy, records = self.run_replay(conditions=("dynamic_llm",))
        self.assertEqual(len(spy.calls), 4)
        # A backend that would now answer differently must not be able to change the record.
        again = Spy(lambda request: {**model_profile(request), "update_mode": "tampered"})
        resumed = runner.run(self.templates(), again, CONFIG, self.directory / "run", conditions=("dynamic_llm",))
        self.assertEqual(again.calls, [])
        self.assertEqual(resumed, records)

    def test_resuming_refuses_a_replaced_observation_or_previous_profile(self):
        _, records = self.run_replay(conditions=("dynamic_llm",), templates=self.templates("DY001"))
        slot = self.directory / "run/slots" / value_hash(("dynamic_llm", "DY001", 2))
        saved = read_json(slot / "request.json")
        saved["request"]["previous_profile"]["profile"]["engagement"]["level"] = "very_high"
        (slot / "request.json").write_text(json.dumps(saved), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "would replace the original P1"):
            runner.run(self.templates("DY001"), Spy(), CONFIG, self.directory / "run", conditions=("dynamic_llm",))

    def test_a_canonical_edited_after_the_fact_is_detected(self):
        _, records = self.run_replay(conditions=("dynamic_llm",), templates=self.templates("DY001"))
        slot = self.directory / "run/slots" / value_hash(("dynamic_llm", "DY001", 1))
        canonical = read_json(slot / "canonical.json")
        canonical["profile"]["engagement"]["level"] = "very_high"
        (slot / "canonical.json").write_text(json.dumps(canonical), encoding="utf-8")
        with self.assertRaises(ValueError):
            runner.run(self.templates("DY001"), Spy(), CONFIG, self.directory / "run", conditions=("dynamic_llm",))

    def test_a_changed_frozen_manifest_stops_a_resume(self):
        self.run_replay(conditions=("dynamic_llm",), templates=self.templates("DY001"))
        with self.assertRaisesRegex(ValueError, "Immutable run artifact changed"):
            runner.run(self.templates("DY001"), Spy(), {**CONFIG, "max_tokens": 2048},
                       self.directory / "run", conditions=("dynamic_llm",))

    def test_an_unrelated_directory_is_not_adopted_as_a_run(self):
        stray = self.directory / "stray"
        stray.mkdir()
        (stray / "notes.txt").write_text("not a run", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "nonempty directory"):
            self.run_replay(conditions=("dynamic_llm",), output=stray)

    def test_frozen_inputs_and_schemas_are_not_writable_run_targets(self):
        for target in (ROOT / "data/mooccubex_gold100_2w_v1", ROOT / "schemas/learner_profile_v4"):
            with self.assertRaisesRegex(ValueError, "may not overwrite frozen"):
                self.run_replay(conditions=("dynamic_llm",), output=target)

    # --- order ---

    def test_every_first_week_runs_before_any_second_week(self):
        spy, _ = self.run_replay(conditions=("dynamic_llm", "history_rebuild_llm"))
        steps = [item.endswith("_W2") for item in spy.items()]
        self.assertEqual(steps, sorted(steps), "spec 9.2 finishes and persists W1 before assembling W2")
        self.assertEqual(len(spy.items()), 8)
        self.assertEqual(spy.items()[:4], ["DY001_W1", "DY002_W1", "DY001_W1", "DY002_W1"])

    def test_a_student_is_always_replayed_in_order(self):
        spy, _ = self.run_replay(conditions=LLM)
        for sequence in ("DY001", "DY002"):
            positions = [n for n, call in enumerate(spy.calls) if call["request"]["sequence_id"] == sequence]
            weeks = [spy.calls[n]["request"]["update_index"] for n in positions]
            self.assertEqual(weeks, sorted(weeks))

    # --- the rule baseline ---

    def test_the_rule_baseline_needs_no_backend_and_receives_no_prompt(self):
        records = runner.run(self.templates(), None, CONFIG, self.directory / "run", conditions=("stage1_rules",))
        self.assertEqual(len(records), 4)
        for record in records:
            self.assertEqual(record["terminal_status"], "success")
        for slot in (self.directory / "run/slots").iterdir():
            messages = read_json(slot / "request.json")["messages"]
            self.assertEqual([message["role"] for message in messages], ["user"])
        manifest = read_json(self.directory / "run/manifest.json")
        self.assertEqual(manifest["prompt_applies_to"], [])
        self.assertEqual(manifest["generation_kind"], "rule_baseline")
        self.assertIn("lowest admissible engagement band", manifest["rule_policy"])

    def test_the_rule_baseline_is_used_even_when_a_model_backend_is_present(self):
        spy, records = self.run_replay(conditions=("stage1_rules",))
        self.assertEqual(spy.calls, [], "a declared rule condition never reaches the model")
        self.assertTrue(all(record["update_mode"] in ("initial", "stateless") for record in records))

    def test_a_model_condition_is_given_only_its_own_prompt_section(self):
        _, _ = self.run_replay(conditions=("dynamic_llm",), templates=self.templates("DY001"))
        for step, mode in ((1, "initial"), (2, "state_inheritance")):
            messages = read_json(self.directory / "run/slots" /
                                 value_hash(("dynamic_llm", "DY001", step)) / "request.json")["messages"]
            self.assertEqual(messages[0]["role"], "system")
            self.assertEqual(messages[0]["content"], render_prompt(mode, runner.PROMPT))
            self.assertIn(f"## Condition: {mode}", messages[0]["content"])
            for other in UPDATE_MODES:
                if other != mode:
                    self.assertNotIn(f"## Condition: {other}", messages[0]["content"])

    # --- retention without new evidence ---

    def test_an_item_carried_without_new_evidence_survives_the_second_week(self):
        _, records = self.run_replay(conditions=("dynamic_llm",), templates=self.templates("DY007"))
        indexed = self.indexed(records)
        first = indexed[("dynamic_llm", "DY007", 1)]["profile"]["knowledge_weakness"]["active_items"]
        self.assertTrue(first, "this sequence needs a first-week weakness to carry")
        second = indexed[("dynamic_llm", "DY007", 2)]["profile"]
        carried = [i for i in second["knowledge_weakness"]["active_items"] if i["carried_without_new_evidence"]]
        self.assertTrue(carried)
        self.assertEqual({i["item_id"] for i in carried} | {i["item_id"] for i in first
                                                            if not i["carried_without_new_evidence"]},
                         {i["item_id"] for i in first} | {i["item_id"] for i in carried})
        self.assertIn("persisted", {r["operation"] for r in second["kw_update_records"]})
        checked = read_json(self.directory / "run/slots" /
                            value_hash(("dynamic_llm", "DY007", 2)) / "semantics.json")
        self.assertTrue(checked["global_ok"])
        self.assertTrue(all(checked["semantic_ok"].values()), checked["semantic_reasons"])

    def test_carrying_an_item_the_previous_profile_never_held_is_reported(self):
        def answer(request):
            profile = model_profile(request)
            if request["update_index"] == 2 and profile["knowledge_weakness"]["active_items"]:
                profile["knowledge_weakness"]["active_items"][0]["carried_without_new_evidence"] = True
            return profile
        _, records = self.run_replay(backend=Spy(answer), conditions=("dynamic_llm",),
                                     templates=self.templates("DY004"))
        second = self.indexed(records)[("dynamic_llm", "DY004", 2)]
        self.assertEqual(second["terminal_status"], "success", "this is a semantic fault, not a schema fault")
        checked = read_json(self.directory / "run/slots" /
                            value_hash(("dynamic_llm", "DY004", 2)) / "semantics.json")
        codes = {reason["code"] for reasons in checked["semantic_reasons"].values() for reason in reasons}
        self.assertIn("carried_item_not_in_previous_state", codes)

    # --- what the run leaves behind ---

    def test_clean_profiles_failures_and_dependencies_land_separately(self):
        def answer(request):
            return "not json" if request["sequence_id"] == "DY002" and request["update_index"] == 1 \
                else model_profile(request)
        _, records = self.run_replay(backend=Spy(answer), conditions=("dynamic_llm",))
        output = self.directory / "run"
        profiles = read_jsonl(output / "clean_profiles.jsonl")
        failures = read_jsonl(output / "failures.jsonl")
        self.assertEqual(len(profiles), 3)
        self.assertTrue(all(validate_record(profile, "output") == [] for profile in profiles))
        self.assertEqual([(f["sequence_id"], f["update_index"]) for f in failures], [("DY002", 1)])
        self.assertEqual([(r["sequence_id"], r["update_index"])
                          for r in read_jsonl(output / "dependency_ledger.jsonl")], [("DY002", 2)])
        self.assertEqual(len(read_jsonl(output / "run_records.jsonl")), 4)
        completion = read_json(output / "completion.json")
        self.assertEqual(completion["records"], completion["planned_slots"])
        self.assertEqual(completion["clean_profiles"], 3)

    def test_the_audit_queue_names_every_judgement_a_person_must_check(self):
        _, records = self.run_replay(conditions=("dynamic_llm",), templates=self.templates("DY007"))
        queue = read_jsonl(self.directory / "run/human_audit_queue.jsonl")
        self.assertTrue(queue)
        self.assertEqual({row["code"] for row in queue},
                         {"support_sufficiency_requires_human_review", "operation_evidence_requires_human_review"})
        for row in queue:
            self.assertEqual(row["condition_id"], "dynamic_llm")
            self.assertIn(row["update_index"], (1, 2))
        self.assertEqual(read_json(self.directory / "run/completion.json")["human_audit_targets"], len(queue))

    def test_the_manifest_freezes_what_the_run_depended_on(self):
        _, _ = self.run_replay(conditions=("dynamic_llm",), templates=self.templates("DY001"))
        manifest = read_json(self.directory / "run/manifest.json")
        self.assertEqual(manifest["version"], "dynamic_runner_v1")
        self.assertEqual(manifest["attempt_limit"], 3)
        self.assertEqual(manifest["config"]["temperature"], 0)
        self.assertEqual(manifest["prompt_text"], runner.PROMPT.read_text(encoding="utf-8"))
        # The projection is rebased into local definitions, so it carries no document
        # identity and needs no registry: guided decoding resolves it on its own.
        decoding = manifest["decoding_schema"]
        self.assertNotIn("$id", decoding)
        self.assertTrue(decoding["$defs"])
        self.assertEqual([ref for ref in re.findall(r'"\$ref": "([^"]+)"', json.dumps(decoding))
                          if not ref.startswith("#")], [])
        self.assertFalse(manifest["formal_acceptance"])
        self.assertIn("W1", manifest["run_order"])
        self.assertIn("byte-identical", manifest["w1_sharing_policy"])

    def test_a_projected_decoding_schema_records_exactly_what_it_dropped(self):
        _, _ = self.run_replay(conditions=("dynamic_llm",), templates=self.templates("DY001"),
                               config={"decoding_schema_drop_keywords": ["uniqueItems"]})
        manifest = read_json(self.directory / "run/manifest.json")
        self.assertEqual(manifest["config"]["decoding_schema_drop_keywords"], ["uniqueItems"])
        self.assertNotIn("uniqueItems", json.dumps(manifest["decoding_schema"]))
        self.assertIn("uniqueItems", (ROOT / "schemas/learner_profile_v4/learner_profile_v4.schema.json")
                      .read_text(encoding="utf-8"), "validation still uses the unmodified contract")

    # --- configuration ---

    def test_a_nondeterministic_or_unbudgeted_run_is_refused(self):
        for config, message in (({"temperature": 0.7}, "temperature"), ({"max_tokens": 0}, "positive"),
                                ({"max_model_len": "40000"}, "positive")):
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, message):
                    self.run_replay(conditions=("dynamic_llm",), config=config)

    def test_unknown_or_repeated_conditions_are_refused(self):
        for conditions in (("dynamic_llm", "dynamic_llm"), ("something_else",), ()):
            with self.subTest(conditions=conditions):
                with self.assertRaisesRegex(ValueError, "distinct supported conditions"):
                    self.run_replay(conditions=conditions)

    def test_a_model_condition_without_a_backend_is_refused(self):
        with self.assertRaisesRegex(ValueError, "need an explicit backend"):
            runner.run(self.templates(), None, CONFIG, self.directory / "run", conditions=("dynamic_llm",))

    def test_a_modified_template_payload_is_refused(self):
        templates = self.templates("DY001")
        templates[0]["payload"]["as_of_time"] = "2030-01-01T00:00:00Z"
        with self.assertRaisesRegex(ValueError, "template as_of_time mismatch"):
            self.run_replay(templates=templates, conditions=("dynamic_llm",))

    def test_a_backend_that_loses_the_answer_channel_is_refused(self):
        class Broken(Spy):
            def generate(self, messages, window_id, config):
                return {"raw_text": "gone", "reasoning": None}
        with self.assertRaisesRegex(ValueError, "answer string"):
            self.run_replay(backend=Broken(), conditions=("dynamic_llm",), templates=self.templates("DY001"))

    def test_a_backend_with_a_nonsense_token_count_is_refused(self):
        with self.assertRaisesRegex(ValueError, "invalid token count"):
            self.run_replay(backend=Spy(tokens=lambda messages: -1), conditions=("dynamic_llm",),
                            templates=self.templates("DY001"))

    def test_compile_known_fields_persists_compact_context_and_runner_assembly(self):
        class HandleDtoBackend:
            def count_tokens(self, messages):
                return max(1, len(encode(messages)) // 4)

            def generate_many(self, message_lists, window_ids, config):
                outcomes = []
                for messages in message_lists:
                    request = loads(messages[-1]["content"])
                    evidence = request["observed_evidence"]
                    texts = [row["event_id"] for row in evidence["text_events"]]
                    problems = [row["event_id"] for row in evidence["problem_attempt_events"]]
                    def attribute(refs):
                        return {"level": "moderate" if refs else "insufficient_evidence",
                                "confidence": "medium" if refs else "not_applicable",
                                "rationale": "Compact DTO test.", "evidence_refs": refs[:1]}
                    status = "no_observed_weakness" if problems else "insufficient_evidence"
                    dto = {"engagement": attribute(texts), "mastery": attribute(problems),
                           "knowledge_weakness": {
                               "status": status, "rationale": "Compact DTO test.",
                               "evidence_refs": problems[:1],
                               "examined_scope": "All attempts." if problems else None,
                               "active_items": []}, "kw_update_records": []}
                    text = encode(dto)
                    outcomes.append({"response": {"text": text, "raw_text": text,
                                                   "reasoning": None,
                                                   "finish_reason": "stop"}})
                return outcomes

        output = self.directory / "compiled"
        _, records = self.run_replay(
            backend=HandleDtoBackend(), conditions=("stateless_llm",),
            templates=self.templates("DY058"), output=output,
            config={"compile_known_fields": True, "evidence_encoding": "exercise_table_v1"})
        self.assertTrue(all(row["terminal_status"] == "success" for row in records))
        manifest = read_json(output / "manifest.json")
        self.assertEqual(manifest["generation_dto_version"], "learner_profile_v4_handles_v1")
        slot = output / "slots" / value_hash(("stateless_llm", "DY058", 2))
        snapshot = read_json(slot / "request.json")
        compact = loads(snapshot["messages"][-1]["content"])
        self.assertRegex(compact["observed_evidence"]["problem_attempt_events"][0]["event_id"], r"^e\d+$")
        self.assertEqual(read_json(slot / "generation_context.json"), snapshot["generation_context"])
        attempt = read_json(slot / "attempts/1.json")["response"]
        self.assertTrue(attempt["assembled"])
        self.assertIsNone(attempt["walker_error"])
        self.assertIn("judgments_text", attempt)
        self.assertEqual(loads(attempt["text"])["schema_version"], "learner_profile_v4")

    # --- the rule profile itself ---

    def test_the_rule_baseline_reports_only_this_week_and_only_chapters(self):
        records = runner.run(self.templates(), None, CONFIG, self.directory / "run", conditions=("stage1_rules",))
        for record in records:
            profile = record["profile"]
            self.assertEqual(profile["previous_profile_provenance"]["source"], "none")
            window = profile["profile_scope"]["window_id"]
            for item in profile["knowledge_weakness"]["active_items"]:
                self.assertEqual(item["granularity"], "chapter")
                self.assertEqual({ref["window_id"] for ref in item["support_refs"]}, {window})
            self.assertEqual({ref["window_id"] for ref in profile["knowledge_weakness"]["evidence_refs"]} or {window},
                             {window})
            self.assertNotIn("refined", {r["operation"] for r in profile["kw_update_records"]})
            self.assertNotIn("resolved", {r["operation"] for r in profile["kw_update_records"]})


@unittest.skipUnless(TEMPLATES.is_file(), "local Gold100 templates unavailable")
class PerSequenceScheduleTest(unittest.TestCase):
    """The per-sequence schedule drops only the cohort-wide W1 barrier."""

    OUTPUTS = ("run_records.jsonl", "requests.jsonl", "clean_profiles.jsonl", "failures.jsonl",
               "dependency_ledger.jsonl", "human_audit_queue.jsonl", "w1_sharing.jsonl", "length_report.jsonl")

    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)
        self.templates = [row for row in read_jsonl(TEMPLATES)
                          if row["sequence_id"] in ("DY001", "DY002", "DY003")]

    def replay(self, backend, name, schedule="per_sequence", conditions=(*LLM, "stage1_rules")):
        return runner.run(copy.deepcopy(self.templates), backend, CONFIG, self.directory / name,
                          conditions=conditions, schedule=schedule)

    def test_durable_results_match_the_phase_schedule(self):
        self.replay(Spy(), "phase", schedule="phase")
        self.replay(Spy(), "pipelined")
        for name in self.OUTPUTS:
            with self.subTest(name=name):
                phase, pipelined = ((self.directory / run / name).read_bytes() for run in ("phase", "pipelined"))
                if name == "human_audit_queue.jsonl":
                    # The phase listing is in completion order (rules first); the same rows.
                    phase, pipelined = sorted(phase.splitlines()), sorted(pipelined.splitlines())
                    self.assertTrue(phase)
                self.assertEqual(phase, pipelined)
        manifest = read_json(self.directory / "pipelined/manifest.json")
        self.assertEqual(manifest["schedule"], "per_sequence")
        self.assertEqual(manifest["run_order"], runner.PER_SEQUENCE_RUN_ORDER)
        self.assertNotIn("schedule", read_json(self.directory / "phase/manifest.json"))

    def test_a_second_week_starts_once_its_own_first_week_is_durable(self):
        from concurrent.futures import Future
        output = self.directory / "run"

        class Held(Spy):
            """DY002's W1 stays in flight until DY001's W2 has been submitted."""
            def __init__(self):
                super().__init__()
                self.held, self.order = None, []

            def submit(self, messages, window_id, config):
                request = loads(messages[-1]["content"])
                if request["update_index"] == 2:
                    first = (request["condition_id"], request["sequence_id"], 1)
                    durable = output / "slots" / value_hash(first) / "canonical.json"
                    self.order.append((window_id, durable.exists()))
                future = Future()
                if window_id == "DY002_W1" and self.held is None:
                    self.held = (future, messages, window_id, config)
                    return future
                future.set_result({"response": self.generate(messages, window_id, config)})
                if window_id == "DY001_W2" and self.held is not None:
                    held, *call = self.held
                    held.set_result({"response": self.generate(*call)})
                return future

        backend = Held()
        reports = []
        backend.w2_remaining = reports.append
        records = runner.run(copy.deepcopy(self.templates), backend, CONFIG, output,
                             conditions=("dynamic_llm",), schedule="per_sequence")
        self.assertTrue(all(record["terminal_status"] == "success" for record in records))
        self.assertTrue(all(durable for _, durable in backend.order))
        self.assertLess(backend.items().index("DY001_W2"), backend.items().index("DY002_W1"))
        self.assertEqual(reports[-1], 0)
        self.assertEqual(reports, sorted(reports, reverse=True))

    def test_retries_and_terminal_failures_finish_every_sequence(self):
        reports = []
        attempts = []

        def answer(request):
            attempts.append(request["annotation_item"])
            return InfrastructureFailure("engine_unavailable", "the engine went away", True)
        backend = Spy(answer)
        backend.w2_remaining = reports.append
        records = self.replay(backend, "run", conditions=("dynamic_llm",))
        self.assertTrue(all(r["attempt_count"] == 3 and r["terminal_status"] == "runtime_failure"
                            for r in records))
        self.assertEqual(sorted(attempts), sorted(f"DY00{n}_W{w}" for n in (1, 2, 3) for w in (1, 2) for _ in range(3)))
        self.assertEqual(reports[-1], 0)

    def test_a_crash_before_persistence_resumes_the_same_slot(self):
        self.replay(Spy(), "run", conditions=("dynamic_llm",))
        slot = self.directory / "run/slots" / value_hash(("dynamic_llm", "DY001", 2))
        (slot / "canonical.json").unlink()
        (slot / "attempts/1.json").unlink()
        (slot / "semantics.json").unlink()
        again = Spy()
        records = self.replay(again, "run", conditions=("dynamic_llm",))
        self.assertEqual(again.items(), ["DY001_W2"])
        record = next(r for r in records if r["annotation_item"] == "DY001_W2")
        self.assertEqual((record["canonical_attempt"], record["terminal_status"]), (2, "success"))
        self.assertEqual(read_json(slot / "attempts/1.json")["failure"]["code"], "interrupted_before_persistence")

    def test_an_unknown_schedule_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown schedule"):
            self.replay(Spy(), "run", schedule="eager")


if __name__ == "__main__":
    unittest.main()
