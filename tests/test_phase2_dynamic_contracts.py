"""Ticket 23: v4 timed input, profile, reference and run-envelope contracts."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from learner_profiling import dynamic_fixtures as fixtures
from learner_profiling.dynamic_contracts import (
    CONTRACTS, KW_INHERITS_MASTERY_LOCK, MASTERY_MIN_UNIQUE_PROBLEMS, SCHEMA_DIR,
    check_contract, check_profile, check_request, dispatch, validate_record,
)
from learner_profiling.io import read_json

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests/fixtures/phase2_dynamic"
W1, W2 = fixtures.W1_ID, fixtures.W2_ID


def codes(record, contract, request=None):
    return {error["code"] for error in check_contract(record, contract, request)}


def paired(name):
    """A committed fixture with the committed request it must pair with."""
    legal = fixtures.build_legal()
    request_name = fixtures.REQUEST_OF.get(name)
    return legal[name], (legal[request_name] if request_name else None)


class FrozenFixtureTests(unittest.TestCase):
    def test_committed_fixtures_match_the_builder(self):
        legal = fixtures.build_legal()
        invalid, expected = fixtures.build_invalid(legal)
        self.assertEqual(read_json(FIXTURE_DIR / "invalid/EXPECTED.json"), expected)
        for name, record in {**legal}.items():
            with self.subTest(fixture=name):
                self.assertEqual(read_json(FIXTURE_DIR / f"{name}.json"), record)
        for name, record in invalid.items():
            with self.subTest(invalid=name):
                self.assertEqual(read_json(FIXTURE_DIR / f"invalid/{name}.json"), record)

    def test_every_legal_fixture_passes_schema_and_contract(self):
        legal = fixtures.build_legal()
        self.assertEqual(sorted(legal), sorted(fixtures.CONTRACT_OF))
        for name, record in sorted(legal.items()):
            contract = fixtures.CONTRACT_OF[name]
            request = legal.get(fixtures.REQUEST_OF.get(name) or "")
            with self.subTest(fixture=name, contract=contract):
                self.assertEqual(validate_record(record, contract), [])
                self.assertEqual(dispatch(record), contract)
                if contract != "output" or request is not None:
                    self.assertEqual(check_contract(record, contract, request), [])

    def test_every_invalid_fixture_is_rejected_with_its_code(self):
        legal = fixtures.build_legal()
        expected = read_json(FIXTURE_DIR / "invalid/EXPECTED.json")
        self.assertGreaterEqual(len(expected), 20)
        for name, plan in sorted(expected.items()):
            record = read_json(FIXTURE_DIR / f"invalid/{name}.json")
            request = legal.get(plan["request"] or "")
            with self.subTest(invalid=name):
                found = codes(record, plan["contract"], request)
                self.assertTrue(found, f"{name} was accepted")
                self.assertLessEqual(set(plan["codes"]), found)


class ExpressibilityTests(unittest.TestCase):
    """Acceptance half one: the legal states the design needs must be sayable."""

    def test_w1_initialises_and_w2_inherits_the_same_condition_state(self):
        w1, _ = paired("profile_w1")
        w2, request = paired("profile_w2")
        self.assertEqual(w1["update_mode"], "initial")
        self.assertEqual(w1["previous_profile_provenance"]["source"], "none")
        self.assertEqual(w2["update_mode"], "state_inheritance")
        self.assertEqual(w2["previous_profile_provenance"]["previous_update_index"], 1)
        self.assertEqual(request["previous_profile"]["provenance"]["source"],
                         "same_condition_previous_profile")
        self.assertEqual(check_profile(w2, request), [])

    def test_history_singleton_survives_and_drives_a_cross_week_addition(self):
        w1, _ = paired("profile_w1")
        w2, request = paired("profile_w2")
        ledger = request["history_evidence"]["windows"][0]["observed_evidence"]
        singleton = next(event for event in ledger["problem_attempt_events"]
                         if event["event_id"] == "p5")
        self.assertEqual(singleton["is_correct"], 0)
        self.assertNotIn(fixtures.SERIES,
                         {item["item_id"] for item in w1["knowledge_weakness"]["active_items"]})
        added = next(record for record in w2["kw_update_records"]
                     if record["operation"] == "added")
        self.assertEqual(added["target_item_ids"], [fixtures.SERIES])
        self.assertEqual([ref["window_id"] for ref in added["support_refs"]], [W1, W2])
        self.assertEqual(check_profile(w2, request), [])

    def test_ledger_also_keeps_correct_performances(self):
        _, request = paired("profile_w2")
        ledger = request["history_evidence"]["windows"][0]["observed_evidence"]
        self.assertTrue(any(event["is_correct"] == 1
                            for event in ledger["problem_attempt_events"]))
        self.assertEqual(len(ledger["text_events"]), 4)

    def test_null_previous_profile_under_every_history_condition(self):
        legal = fixtures.build_legal()
        for name, condition, mode, has_ledger in (
                ("request_w2_stateless", "stateless_llm", "stateless", False),
                ("request_w2_history_rebuild", "history_rebuild_llm", "raw_history_rebuild", True),
                ("request_w2_history_reconstruction", "dynamic_llm", "history_reconstruction", True)):
            request = legal[name]
            with self.subTest(request=name):
                self.assertIsNone(request["previous_profile"])
                self.assertEqual(request["condition_id"], condition)
                self.assertEqual(request["update_mode"], mode)
                self.assertEqual(request["history_evidence"] is not None, has_ledger)
                self.assertEqual(check_request(request), [])

    def test_history_reconstruction_records_the_upstream_failure(self):
        request = fixtures.build_legal()["request_w2_history_reconstruction"]
        self.assertEqual(request["upstream_failure"]["failed_update_index"], 1)
        self.assertEqual(request["upstream_failure"]["terminal_status"], "schema_failure")
        record = copy.deepcopy(request)
        record["upstream_failure"] = None
        self.assertTrue(validate_record(record, "input"))

    def test_mixed_granularity_active_set(self):
        w2, request = paired("profile_w2")
        items = w2["knowledge_weakness"]["active_items"]
        self.assertEqual({item["granularity"] for item in items},
                         {"chapter", "concept", "skill_cluster"})
        cluster = next(item for item in items if item["granularity"] == "skill_cluster")
        self.assertEqual(cluster["source_chapter_ids"], [fixtures.CH2, fixtures.CH3])
        self.assertEqual(check_profile(w2, request), [])

    def test_chapter_retention_and_refinement_lineage_coexist(self):
        w1, request = paired("profile_w1")
        items = {item["item_id"]: item for item in w1["knowledge_weakness"]["active_items"]}
        self.assertEqual(items[fixtures.CH3]["lineage"]["refined_from"], [])
        self.assertEqual(items[fixtures.LIMIT]["lineage"]["refined_from"], [fixtures.CH2])
        self.assertNotIn(fixtures.CH2, items)
        self.assertEqual(check_profile(w1, request), [])

    def test_removal_needs_counter_evidence_and_leaves_the_active_set(self):
        w2, request = paired("profile_w2")
        resolved = next(record for record in w2["kw_update_records"]
                        if record["operation"] == "resolved")
        self.assertEqual(resolved["source_item_ids"], [fixtures.LIMIT])
        self.assertEqual([ref["window_id"] for ref in resolved["counter_evidence_refs"]], [W2, W2])
        self.assertNotIn(fixtures.LIMIT,
                         {item["item_id"] for item in w2["knowledge_weakness"]["active_items"]})

    def test_carried_without_new_evidence_cites_history_only(self):
        w2, request = paired("profile_w2")
        carried = next(item for item in w2["knowledge_weakness"]["active_items"]
                       if item["carried_without_new_evidence"])
        self.assertEqual({ref["window_id"] for ref in carried["support_refs"]}, {W1})
        self.assertEqual(check_profile(w2, request), [])

    def test_kw_is_identifiable_where_mastery_locks(self):
        sparse, request = paired("profile_w2_sparse")
        statistics = request["deterministic_statistics"]["current_window"]
        self.assertLess(statistics["unique_problem_count"], MASTERY_MIN_UNIQUE_PROBLEMS)
        self.assertFalse(KW_INHERITS_MASTERY_LOCK)
        self.assertEqual(sparse["mastery"]["level"], "insufficient_evidence")
        self.assertEqual(sparse["knowledge_weakness"]["status"], "identified")
        self.assertEqual(check_profile(sparse, request), [])
        unlocked = copy.deepcopy(sparse)
        unlocked["mastery"] = {"level": "moderate", "confidence": "medium",
                               "rationale": "Claims a level the rubric locks.",
                               "evidence_refs": [{"window_id": W2, "event_id": "p31"}]}
        self.assertIn("mastery_lock_not_applied", codes(unlocked, "output", request))

    def test_kw_may_cite_earlier_weeks_while_current_attributes_may_not(self):
        w2, request = paired("profile_w2")
        self.assertIn(W1, {ref["window_id"] for ref in w2["knowledge_weakness"]["evidence_refs"]})
        for attribute in ("engagement", "mastery"):
            self.assertEqual({ref["window_id"] for ref in w2[attribute]["evidence_refs"]}, {W2})
            record = copy.deepcopy(w2)
            record[attribute]["evidence_refs"].append({"window_id": W1, "event_id": "p1"})
            with self.subTest(attribute=attribute):
                self.assertIn(f"{attribute}_ref_not_current_window", codes(record, "output", request))

    def test_availability_and_reference_states_stay_distinguishable(self):
        legal = fixtures.build_legal()
        self.assertEqual(legal["availability_coverage_unknown"]["observation_status"],
                         "coverage_unknown")
        self.assertIsNone(legal["availability_coverage_unknown"]["problem_accuracy"])
        self.assertIsNone(legal["availability_empty"]["problem_accuracy"])
        self.assertFalse(legal["availability_w1"]["runnable_request"])
        self.assertEqual(legal["reference_coverage_blocked"]["review_status"],
                         "pending_source_coverage")
        self.assertIsNone(legal["reference_w1_pending"]["human_final"])
        self.assertEqual(legal["reference_w1_accepted"]["annotation_metadata"]["provenance"],
                         "human_reviewed_two_week_annotation")
        self.assertIsNotNone(legal["reference_w1_accepted"]["human_final"])

    def test_run_envelope_keeps_failures_out_of_the_profile_set(self):
        legal = fixtures.build_legal()
        success = legal["run_record_w2"]
        self.assertEqual(check_contract(success, "run", legal["request_w2"]), [])
        blocked = legal["run_record_dependency_failure"]
        self.assertIsNone(blocked["profile"])
        self.assertEqual(blocked["failure"]["upstream_annotation_item"], "DY001_W1")
        self.assertEqual(check_contract(blocked, "run"), [])


class RejectionTests(unittest.TestCase):
    """Acceptance half two: the illegal states must be refused, not merely discouraged."""

    def test_every_object_declaration_closes_its_key_set(self):
        checked = []
        def walk(node, path, origin):
            if isinstance(node, dict):
                if node.get("type") == "object" and "properties" in node:
                    checked.append(f"{origin}{path}")
                    self.assertIs(node.get("additionalProperties"), False, f"{origin}{path}")
                for key, value in node.items():
                    walk(value, f"{path}/{key}", origin)
            elif isinstance(node, list):
                for index, value in enumerate(node):
                    walk(value, f"{path}/{index}", origin)
        for path in sorted(SCHEMA_DIR.glob("*.schema.json")):
            walk(json.loads(path.read_text(encoding="utf-8")), "", path.name)
        self.assertGreaterEqual(len(checked), 25)

    def test_extra_keys_are_rejected_in_every_contract(self):
        legal = fixtures.build_legal()
        for name, contract in sorted(fixtures.CONTRACT_OF.items()):
            record = copy.deepcopy(legal[name])
            record["prompt_said_it_was_fine"] = True
            with self.subTest(fixture=name):
                self.assertTrue(validate_record(record, contract))

    def test_v3_reference_grammar_cannot_be_reused(self):
        w1, request = paired("profile_w1")
        bare = copy.deepcopy(w1)
        bare["engagement"]["evidence_refs"] = ["t1"]
        self.assertTrue(validate_record(bare, "output"))
        unqualified = copy.deepcopy(w1)
        unqualified["knowledge_weakness"]["active_items"][1]["item_id"] = "ch:2.1"
        self.assertTrue(validate_record(unqualified, "output"))

    def test_availability_placeholder_is_not_a_runnable_request(self):
        legal = fixtures.build_legal()
        for name in ("availability_w1", "availability_coverage_unknown"):
            with self.subTest(fixture=name):
                self.assertTrue(validate_record(legal[name], "input"))
                self.assertEqual(validate_record(legal[name], "availability"), [])
        blocked = copy.deepcopy(legal["request_w1"])
        blocked["observation_status"] = "coverage_unknown"
        self.assertTrue(validate_record(blocked, "input"))

    def test_gold_cannot_be_declared_as_the_previous_state(self):
        request = copy.deepcopy(fixtures.build_legal()["request_w2"])
        request["previous_profile"]["provenance"]["source"] = "human_reference"
        self.assertTrue(validate_record(request, "input"))

    def test_future_and_cross_course_references(self):
        w1, request = paired("profile_w1")
        future = copy.deepcopy(w1)
        future["knowledge_weakness"]["active_items"][0]["support_refs"].append(
            {"window_id": W2, "event_id": "p21"})
        self.assertIn("ref_window_not_visible", codes(future, "output", request))
        unknown = copy.deepcopy(w1)
        unknown["knowledge_weakness"]["evidence_refs"].append(
            {"window_id": W1, "event_id": "not-an-event"})
        self.assertIn("ref_unknown_event", codes(unknown, "output", request))
        other_course = copy.deepcopy(w1)
        other_course["profile_scope"]["course_id"] = "C_999"
        self.assertIn("scope_course_id_mismatch", codes(other_course, "output", request))
        _, w2_request = paired("profile_w2")
        for window_id, code in (("U_2__C_1__w001", "history_window_cross_learner"),
                                ("U_1__C_9__w001", "history_window_cross_course")):
            other = copy.deepcopy(w2_request)
            other["history_evidence"] = fixtures.history(
                window_id, fixtures.W1_START, fixtures.W1_END, fixtures.W1_EVIDENCE)
            with self.subTest(window_id=window_id):
                self.assertIn(code, codes(other, "input"))

    def test_event_after_as_of_time_is_refused_on_both_sides(self):
        w1, request = paired("profile_w1")
        late = copy.deepcopy(request)
        late["observed_evidence"]["problem_attempt_events"][0]["event_time"] = fixtures.W1_END
        self.assertIn("event_time_outside_window", codes(late, "input"))
        self.assertIn("ref_after_as_of_time", codes(w1, "output", late))

    def test_duplicate_active_ids_and_unknown_catalogue_ids(self):
        w1, request = paired("profile_w1")
        duplicate = copy.deepcopy(w1)
        duplicate["knowledge_weakness"]["active_items"].append(
            {**copy.deepcopy(duplicate["knowledge_weakness"]["active_items"][0]),
             "rationale": "A second entry for one identity."})
        self.assertIn("duplicate_active_item_id", codes(duplicate, "output", request))
        unknown = copy.deepcopy(w1)
        unknown["knowledge_weakness"]["active_items"][0]["item_id"] = "cn:C_1:absent"
        self.assertIn("unknown_catalogue_item_id", codes(unknown, "output", request))
        w1_only = copy.deepcopy(w1)
        w1_only["knowledge_weakness"]["active_items"][0]["item_id"] = fixtures.ALTERNATING
        self.assertIn("unknown_catalogue_item_id", codes(w1_only, "output", request))

    def test_w2_catalogue_additions_do_not_reach_back_into_w1(self):
        legal = fixtures.build_legal()
        w1_ids = {item["item_id"] for item in legal["catalogue_w1"]["items"]}
        w2_ids = {item["item_id"] for item in legal["catalogue_w2"]["items"]}
        self.assertEqual(w2_ids - w1_ids, {fixtures.ALTERNATING})
        backfilled = copy.deepcopy(legal["request_w1"])
        backfilled["concept_catalogue"] = legal["catalogue_w2"]
        self.assertIn("catalogue_not_visible_at_as_of", codes(backfilled, "input"))

    def test_removal_without_evidence_or_prior_state(self):
        w2, request = paired("profile_w2")
        no_counter = copy.deepcopy(w2)
        no_counter["kw_update_records"][3]["counter_evidence_refs"] = []
        self.assertTrue(validate_record(no_counter, "output"))
        never_active = copy.deepcopy(w2)
        never_active["kw_update_records"][3]["source_item_ids"] = [fixtures.ALTERNATING]
        self.assertIn("resolved_item_not_previously_active", codes(never_active, "output", request))
        still_active = copy.deepcopy(w2)
        still_active["kw_update_records"][3]["source_item_ids"] = [fixtures.SERIES]
        self.assertIn("resolved_item_still_active", codes(still_active, "output", request))

    def test_model_state_correction_is_not_a_removal(self):
        w2, request = paired("profile_w2")
        correction = copy.deepcopy(w2)
        correction["kw_update_records"][3].update(operation="prior_inference_correction")
        self.assertTrue(validate_record(correction, "output"))
        correction["kw_update_records"][3]["counter_evidence_refs"] = []
        self.assertEqual(validate_record(correction, "output"), [])
        self.assertEqual(check_profile(correction, request), [])

    def test_schema_alone_does_not_judge_understanding_or_recovery(self):
        w2, request = paired("profile_w2")
        reworded = copy.deepcopy(w2)
        reworded["knowledge_weakness"]["active_items"][0]["rationale"] = (
            "The learner is careless, which the evidence does not show.")
        self.assertEqual(check_profile(reworded, request), [])

    def test_profile_check_requires_its_request(self):
        w1, _ = paired("profile_w1")
        with self.assertRaisesRegex(ValueError, "needs its request"):
            check_contract(w1, "output")

    def test_pending_slots_cannot_carry_accepted_metadata(self):
        legal = fixtures.build_legal()
        faked = copy.deepcopy(legal["reference_w1_pending"])
        faked["review_status"] = "accepted"
        self.assertTrue(validate_record(faked, "reference"))
        faked["human_final"] = copy.deepcopy(legal["reference_w1_accepted"]["human_final"])
        self.assertTrue(validate_record(faked, "reference"))


def set_stat(field, value):
    return lambda record: record["deterministic_statistics"]["current_window"].update({field: value})


CATALOGUE_FAULTS = (
    ("duplicate_catalogue_item_id",
     lambda record: record["items"].append({**copy.deepcopy(record["items"][2]),
                                            "label_text": "A second entry for one identity."})),
    ("unknown_parent_item_id",
     lambda record: record["items"][2].update(parent_item_ids=["ch:C_1:99"])),
    ("source_chapter_not_a_chapter",
     lambda record: record["items"][2].update(source_chapter_ids=[fixtures.LIMIT])),
    ("ambiguous_catalogue_alias",
     lambda record: record["items"][3].update(aliases=record["items"][2]["aliases"][:1])),
    ("proposal_collides_with_item",
     lambda record: record["proposals"][0].update(proposal_id=fixtures.CH2)),
)
INPUT_FAULTS = (
    ("annotation_item_mismatch", "request_w1",
     lambda record: record.update(annotation_item="DY002_W1")),
    ("as_of_time_not_window_end", "request_w1",
     lambda record: record.update(as_of_time="2026-01-11T00:00:00Z")),
    ("window_not_seven_days", "request_w1",
     lambda record: (record["profile_scope"].update(window_end="2026-01-13T00:00:00Z"),
                     record.update(as_of_time="2026-01-13T00:00:00Z"))),
    ("duplicate_event_id", "request_w1",
     lambda record: record["observed_evidence"]["problem_attempt_events"][1].update(event_id="p1")),
    ("statistics_attempt_count_mismatch", "request_w1", set_stat("problem_attempt_count", 9)),
    ("statistics_correct_count_mismatch", "request_w1",
     set_stat("correct_problem_attempt_count", 4)),
    ("statistics_unique_problem_mismatch", "request_w1", set_stat("unique_problem_count", 9)),
    ("catalogue_course_mismatch", "request_w1",
     lambda record: record["concept_catalogue"].update(course_id="C_9")),
    ("history_window_not_before_current", "request_w2",
     lambda record: record["history_evidence"]["windows"][0].update(
         window_start=fixtures.W2_START, window_end=fixtures.W2_END,
         as_of_time=fixtures.W2_END)),
    ("previous_profile_scope_mismatch", "request_w2",
     lambda record: record["previous_profile"]["profile"]["profile_scope"].update(learner_id="U_2")),
)
OUTPUT_FAULTS = (
    ("last_supported_at_after_as_of", "profile_w1",
     lambda record, _: record["knowledge_weakness"]["active_items"][0].update(
         last_supported_at="2026-01-20T00:00:00Z")),
    ("carried_without_new_evidence_at_initialisation", "profile_w1",
     lambda record, _: record["knowledge_weakness"]["active_items"][0].update(
         carried_without_new_evidence=True)),
    ("engagement_lock_not_applied", "profile_w1",
     lambda _, request: request["deterministic_statistics"]["current_window"].update(
         all_event_active_days=0)),
    ("engagement_locked_despite_observed_activity", "profile_w1",
     lambda record, _: record["engagement"].update(
         level="insufficient_evidence", confidence="not_applicable", evidence_refs=[])),
    ("previous_update_index_mismatch", "profile_w2",
     lambda record, _: record["previous_profile_provenance"].update(previous_update_index=2)),
    ("operation_target_not_active", "profile_w2",
     lambda record, _: record["kw_update_records"][1].update(
         target_item_ids=[fixtures.ALTERNATING])),
    ("operation_source_not_previously_active", "profile_w2",
     lambda record, _: record["kw_update_records"][0].update(
         source_item_ids=[fixtures.ALTERNATING])),
    ("active_item_without_operation", "profile_w2",
     lambda record, _: record["kw_update_records"][0].update(target_item_ids=[fixtures.SERIES])),
)
RUN_FAULTS = (
    ("condition_id_mismatch", "run_record_w1",
     lambda record: record.update(condition_id="stateless_llm")),
    ("dependency_failure_without_upstream", "run_record_dependency_failure",
     lambda record: record["failure"].pop("upstream_annotation_item")),
)


class AttributableFaultTests(unittest.TestCase):
    """Every contract check reports an attributable code for a concrete record."""

    def assert_code(self, code, record, contract, request=None):
        found = codes(record, contract, request)
        self.assertIn(code, found, f"{contract}: got {sorted(found)}")

    def test_catalogue_faults(self):
        for code, mutate in CATALOGUE_FAULTS:
            record = copy.deepcopy(fixtures.build_legal()["catalogue_w1"])
            mutate(record)
            with self.subTest(code=code):
                self.assert_code(code, record, "catalogue")

    def test_request_faults(self):
        for code, base, mutate in INPUT_FAULTS:
            record = copy.deepcopy(fixtures.build_legal()[base])
            mutate(record)
            with self.subTest(code=code, base=base):
                self.assert_code(code, record, "input")

    def test_profile_faults(self):
        for code, base, mutate in OUTPUT_FAULTS:
            legal = fixtures.build_legal()
            record, request = legal[base], legal[fixtures.REQUEST_OF[base]]
            mutate(record, request)
            with self.subTest(code=code, base=base):
                self.assert_code(code, record, "output", request)

    def test_run_record_faults(self):
        for code, base, mutate in RUN_FAULTS:
            legal = fixtures.build_legal()
            record = legal[base]
            request = legal.get(fixtures.REQUEST_OF.get(base) or "")
            mutate(record)
            with self.subTest(code=code, base=base):
                self.assert_code(code, record, "run", request)

    def test_condition_boundary_faults_need_the_paired_request(self):
        legal = fixtures.build_legal()
        found = {error["code"] for error
                 in check_profile(legal["profile_w2"], legal["request_w2_history_rebuild"])}
        self.assertIn("update_mode_mismatch", found)
        self.assertIn("inherited_state_without_previous_profile", found)

    def test_checks_that_defend_against_an_inconsistent_upstream_record(self):
        """These fire below the schema, so they are exercised through the check directly."""
        legal = fixtures.build_legal()
        unparseable = copy.deepcopy(legal["request_w1"])
        unparseable["profile_scope"]["window_start"] = "not-a-time"
        self.assertIn("unparseable_window_bounds",
                      {error["code"] for error in check_request(unparseable)})
        no_attempts = copy.deepcopy(legal["request_w1"])
        no_attempts["observed_evidence"]["problem_attempt_events"] = []
        self.assertIn("accuracy_imputed_for_window_without_attempts",
                      {error["code"] for error in check_request(no_attempts)})
        disagreeing = copy.deepcopy(legal["request_w1"])
        disagreeing["concept_catalogue"]["items"][2]["granularity"] = "skill_cluster"
        self.assertIn("granularity_mismatch_with_catalogue",
                      {error["code"] for error
                       in check_profile(legal["profile_w1"], disagreeing)})


class DispatchTests(unittest.TestCase):
    def test_dispatch_reads_the_declared_version_only(self):
        legal = fixtures.build_legal()
        for name, contract in sorted(fixtures.CONTRACT_OF.items()):
            with self.subTest(fixture=name):
                self.assertEqual(dispatch(legal[name]), contract)
        for record in ({}, {"schema_version": None}, {"schema_version": "learner_profile_v5"}, []):
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    dispatch(record)

    def test_v3_records_are_not_absorbed_by_the_v4_family(self):
        for version in ("llm_profiler_input_v3", "learner_profile_v3",
                        "human_annotated_reference_v2", "clean_profiler_run_record_v1"):
            with self.subTest(version=version):
                with self.assertRaisesRegex(ValueError, "Unknown schema_version"):
                    dispatch({"schema_version": version})
        relabelled = copy.deepcopy(fixtures.build_legal()["profile_w1"])
        relabelled["schema_version"] = "learner_profile_v3"
        with self.assertRaises(ValueError):
            dispatch(relabelled)

    def test_only_the_v4_contracts_are_kept(self):
        self.assertEqual(SCHEMA_DIR.name, "learner_profile_v4")
        self.assertEqual(sorted(CONTRACTS),
                         ["availability", "catalogue", "human_reference_profile", "input", "output",
                          "reference", "run"])


class CliTests(unittest.TestCase):
    def run_cli(self, path, *args):
        return subprocess.run(
            [sys.executable, "-m", "learner_profiling.dynamic_contracts",
             "--format", "json" if path.suffix == ".json" else "jsonl", *args, str(path)],
            cwd=ROOT, capture_output=True, text=True)

    def test_read_only_cli_dispatches_reports_and_changes_nothing(self):
        legal = fixtures.build_legal()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.json"
            for name, arguments, expected in (
                    ("request_w1", ("--contract", "input"), 0),
                    ("request_w1", (), 0),
                    ("request_w1", ("--contract", "output"), 1),
                    ("profile_w2", (), 0),
                    ("availability_coverage_unknown", ("--contract", "input"), 1)):
                content = json.dumps(legal[name])
                path.write_text(content, encoding="utf-8")
                completed = self.run_cli(path, *arguments)
                with self.subTest(fixture=name, arguments=arguments):
                    self.assertEqual(completed.returncode, expected, completed.stderr)
                    result = json.loads(completed.stdout)
                    self.assertEqual(result["records"], 1)
                    self.assertEqual(result["valid"], expected == 0)
                    self.assertEqual(result["family"], "v4")
                    self.assertEqual(path.read_text(encoding="utf-8"), content)

    def test_cli_reports_parse_errors_with_line_numbers(self):
        legal = fixtures.build_legal()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            valid = json.dumps(legal["availability_w1"])
            for content, records, expected in ((valid + "\n\n" + valid, 2, 0),
                                               (valid + "\n{broken", 2, 1),
                                               ('{"schema_version": "nope"}', 1, 1),
                                               ('{"x": NaN}', 1, 1)):
                path.write_text(content, encoding="utf-8")
                completed = self.run_cli(path)
                with self.subTest(content=content[:20]):
                    self.assertEqual(completed.returncode, expected, completed.stderr)
                    result = json.loads(completed.stdout)
                    self.assertEqual(result["records"], records)
                    if "broken" in content:
                        self.assertEqual(result["errors"][0]["line"], 2)


if __name__ == "__main__":
    unittest.main()
