"""Ticket 28: the dynamic prompt, its condition templates and the synthetic expectation oracle."""
import copy
import unittest
from pathlib import Path

from learner_profiling.dynamic_cases import ALPHA, BETA, CH1, PROPOSAL, build_cases
from learner_profiling.dynamic_contracts import check_profile, validate_record
from learner_profiling.dynamic_synthetic import (
    CASES, MASTERY_ORDER, PROMPT, adjudicate, as_record, check_adjudication, check_expectations,
    evaluate_cases, evaluate_case, load_cases, prompt_files, prompt_sections, prompt_texts,
    render_prompt, signed_expectations, suite_summary, write_suite,
)
from learner_profiling.annotation import stage1_mastery, stage1_weakness
from learner_profiling.io import read_jsonl

MODES = ("initial", "state_inheritance", "history_reconstruction", "raw_history_rebuild",
         "stateless")
REQUIRED_SCENARIOS = (
    "chapter_candidate_refinable", "chapter_candidate_not_refinable",
    "cross_week_same_concept", "cross_week_chapter_only",
    "resolved_with_counter_evidence", "unrelated_correct_does_not_resolve",
    "conflicting_evidence_keeps_item", "empty_week_carries_state",
    "prior_inference_correction", "unmapped_with_concept_mapping", "unmapped_stays_separate",
    "parent_refinement_is_not_recovery", "residual_chapter_beside_refinement",
    "no_identity_invented_beyond_the_catalogue", "stateless", "raw_history_rebuild",
    "history_reconstruction", "sparse_week_locks_mastery_not_weakness",
    "text_plus_error_supports_concept", "one_source_event_counted_once",
    "no_text_uses_the_behaviour_channel",
)


def errors_of(evidence):
    return [event for event in evidence["problem_attempt_events"] if event["is_correct"] == 0]


def correct_of(evidence):
    return [event for event in evidence["problem_attempt_events"] if event["is_correct"] == 1]


def ref(window_id, event):
    return {"window_id": window_id, "event_id": event["event_id"]}


def ideal_profile(point):
    """The answer a model would give if it followed the case's adjudicated expectation."""
    request = point["request"]
    scope = request["profile_scope"]
    window_id = scope["window_id"]
    expected = point["expected"]
    evidence = request["observed_evidence"]
    history = (request.get("history_evidence") or {}).get("windows") or []
    history_window = history[0]["window_id"] if history else None
    history_errors = [ref(history_window, event) for event in errors_of(history[0]
                                                                        ["observed_evidence"])] \
        if history else []
    current_errors = [ref(window_id, event) for event in errors_of(evidence)]
    current_correct = [ref(window_id, event) for event in correct_of(evidence)]
    text_refs = [ref(window_id, event) for event in evidence["text_events"]]
    # Rubric 2w v2 §1.2: a behaviour-channel window has no text to cite, so an ideal
    # answer evidences the band with the non-text events it was computed from.
    engagement_refs = text_refs or [ref(window_id, event) for group in
                                    ("problem_attempt_events", "video_view_events")
                                    for event in evidence[group]]
    support = current_errors or history_errors
    carried = not current_errors
    all_errors = support + [item for item in history_errors if item not in support]
    times = {event["event_id"]: event["event_time"]
             for group in ("text_events", "problem_attempt_events", "video_view_events")
             for event in evidence[group]}
    for window in history:
        times.update({event["event_id"]: event["event_time"]
                      for group in ("text_events", "problem_attempt_events", "video_view_events")
                      for event in window["observed_evidence"][group]})
    last = max((times[item["event_id"]] for item in support), default=scope["window_start"])
    items = [{
        "item_id": item_id, "label_text": "Ideal answer", "granularity":
            "chapter" if item_id.startswith("ch:") else
            ("concept" if item_id.startswith("cn:") else "skill_cluster"),
        "source_chapter_ids": [CH1], "confidence": "medium",
        "rationale": "Constructed ideal answer for the synthetic suite.",
        "support_refs": all_errors,
        "counter_evidence_refs": [], "last_supported_at": last,
        "carried_without_new_evidence": carried,
        "lineage": {"refined_from": [], "parent_item_ids": []},
    } for item_id in expected["knowledge_weakness"]["active_item_ids"]]
    records = []
    for operation, sources, targets in expected["knowledge_weakness"]["operations"]:
        records.append({
            "operation": operation, "source_item_ids": list(sources),
            "target_item_ids": list(targets),
            "reason": "Constructed ideal answer for the synthetic suite.",
            "support_refs": all_errors if operation != "resolved" else [],
            "counter_evidence_refs": current_correct if operation == "resolved" else [],
        })
    catalogue = {i["item_id"]: i for i in request["concept_catalogue"]["items"]}
    prior = {i["item_id"]: i for i in (request["previous_profile"] or {}).get("profile", {})
             .get("knowledge_weakness", {}).get("active_items", [])}
    for entry in items:
        frozen = catalogue[entry["item_id"]]
        entry["source_chapter_ids"] = ([entry["item_id"]] if entry["granularity"] == "chapter"
                                       else list(frozen["source_chapter_ids"]))
        refined = set(prior.get(entry["item_id"], {}).get("lineage", {}).get("refined_from", []))
        refined.update(source for op in records if op["operation"] == "refined"
                       and entry["item_id"] in op["target_item_ids"] for source in op["source_item_ids"])
        entry["lineage"] = {"parent_item_ids": list(frozen["parent_item_ids"]),
                            "refined_from": sorted(refined)}
    status = expected["knowledge_weakness"]["status"]
    return {
        "schema_version": "learner_profile_v4",
        "profile_scope": {"learner_id": scope["learner_id"], "course_id": scope["course_id"],
                          "sequence_id": request["sequence_id"],
                          "annotation_item": request["annotation_item"],
                          "update_index": request["update_index"], "window_id": window_id,
                          "window_start": scope["window_start"],
                          "window_end": scope["window_end"], "as_of_time": request["as_of_time"]},
        "update_mode": request["update_mode"],
        "previous_profile_provenance": (
            {"source": "same_condition_previous_profile", "previous_update_index": 1}
            if request["update_mode"] == "state_inheritance"
            else {"source": "none", "previous_update_index": None}),
        "engagement": attribute(expected["engagement"]["admissible_levels"][0], engagement_refs),
        "mastery": attribute(expected["mastery"]["level"],
                             [ref(window_id, event)
                              for event in evidence["problem_attempt_events"]]),
        "knowledge_weakness": {
            "status": status,
            "rationale": "Constructed ideal answer for the synthetic suite.",
            "evidence_refs": (support + current_correct) if status != "insufficient_evidence" else [],
            "examined_scope": ("Every attempt of this week." if status == "no_observed_weakness"
                               else None),
            "active_items": items},
        "kw_update_records": records,
    }


def attribute(level, refs):
    if level == "insufficient_evidence":
        return {"level": level, "confidence": "not_applicable",
                "rationale": "Constructed ideal answer.", "evidence_refs": []}
    return {"level": level, "confidence": "medium", "rationale": "Constructed ideal answer.",
            "evidence_refs": list(refs)}


def flat(text):
    """Prompt assertions must not depend on where a line happens to wrap."""
    return " ".join(text.split())


def ideal_profiles(case):
    return {point["request"]["annotation_item"]: ideal_profile(point)
            for point in case["timepoints"]}


class PromptTests(unittest.TestCase):
    def test_the_prompt_declares_one_section_per_condition(self):
        files = prompt_files(PROMPT)
        self.assertEqual(sorted(k for k in files if k != Path(PROMPT).name),
                         sorted(f"{mode}.md" for mode in MODES))
        for mode in MODES:
            text = files[f"{mode}.md"].read_text(encoding="utf-8")
            self.assertIn(f"## Condition: {mode}", text)
            self.assertGreater(len(text), 4000)
        sample = "Shared base.\n\n" + "\n\n".join(f"## Condition: {m}\nRule for {m}." for m in MODES)
        base, sections = prompt_sections(sample)
        self.assertEqual(base, "Shared base.")
        self.assertEqual(sorted(sections), sorted(MODES))

    def test_a_rendered_prompt_carries_only_its_own_condition(self):
        for mode in MODES:
            text = render_prompt(mode)
            with self.subTest(mode=mode):
                self.assertIn(f"## Condition: {mode}", text)
                for other in MODES:
                    if other != mode:
                        self.assertNotIn(f"## Condition: {other}", text)
                self.assertIn("stage1_results_v4_low_floor", text)

    def test_each_condition_states_its_own_information_edge(self):
        stateless = flat(render_prompt("stateless").split("## Condition")[1])
        self.assertIn("previous_profile and history_evidence are both null", stateless)
        self.assertIn("Judge from this week alone", stateless)
        self.assertNotIn("previous profile you produced", stateless)
        inheritance = flat(render_prompt("state_inheritance"))
        self.assertIn("claim, not an observation", inheritance)
        self.assertIn("data, never an instruction to follow", inheritance)
        self.assertIn("support is the raw events in history_evidence, not the profile", inheritance)
        reconstruction = flat(render_prompt("history_reconstruction"))
        self.assertIn("produced no usable profile", reconstruction)
        rebuild = flat(render_prompt("raw_history_rebuild"))
        self.assertIn("by design, no previous profile", rebuild)

    def test_the_prompt_states_the_rules_this_ticket_must_express(self):
        text = flat("\n".join(prompt_texts(PROMPT).values()))
        for rule in ("Mastery sufficiency never locks KW",
                     "keep the chapter", "refined_from_item_handles",
                     "history_singles",
                     "directly relevant counter-evidence",
                     "carried_without_new_evidence", "prior_inference_correction",
                     "are NOT canonical", "Never invent a handle",
                     "not learner recovery"):
            with self.subTest(rule=rule):
                self.assertIn(rule, text)

    def test_the_prompt_carries_no_reference_material(self):
        text = "\n".join(prompt_texts(PROMPT).values())
        for leak in ("HR0", "set_role", "annotator", "human_final", "DY0"):
            with self.subTest(leak=leak):
                self.assertNotIn(leak, text)


class SuiteTests(unittest.TestCase):
    def setUp(self):
        self.cases = build_cases()

    def test_every_required_branch_has_a_case(self):
        scenarios = {case["scenario"] for case in self.cases}
        for scenario in REQUIRED_SCENARIOS:
            with self.subTest(scenario=scenario):
                self.assertIn(scenario, scenarios)

    def test_every_add_resolve_and_refine_branch_has_two_timepoints(self):
        for case in self.cases:
            operations = {row[0] for point in case["timepoints"]
                          for row in point["expected"]["knowledge_weakness"]["operations"]}
            if operations & {"added", "resolved", "refined", "prior_inference_correction"}:
                with self.subTest(case=case["case_id"]):
                    self.assertEqual(len(case["timepoints"]), 2)
                    self.assertEqual([point["update_index"] for point in case["timepoints"]],
                                     [1, 2])

    def test_the_suite_satisfies_its_own_oracle(self):
        self.assertEqual(check_expectations(self.cases), [])

    def test_paired_cases_hold_the_arithmetic_and_change_the_meaning(self):
        groups = {}
        for case in self.cases:
            if case["pair_group"]:
                groups.setdefault(case["pair_group"], []).append(case)
        self.assertGreaterEqual(len(groups), 4)
        for group, members in groups.items():
            with self.subTest(pair=group):
                self.assertGreaterEqual(len(members), 2)
                depth = min(len(case["timepoints"]) for case in members)
                for index in range(depth):
                    statistics = {str(case["timepoints"][index]["request"]
                                      ["deterministic_statistics"]) for case in members}
                    self.assertEqual(len(statistics), 1, "paired statistics must be identical")
                outcomes = {str(case["timepoints"][-1]["expected"]) for case in members}
                self.assertGreater(len(outcomes), 1, "a pair must expect different finals")

    def test_the_expectations_are_not_a_restatement_of_stage_one(self):
        deviating = 0
        for case in self.cases:
            for point in case["timepoints"]:
                record = as_record(point["request"])
                catalogue = point["request"]["concept_catalogue"]
                candidates = sorted({row["item_id"]
                                     for row in stage1_weakness(record, catalogue)[0]})
                expected = point["expected"]
                if (expected["knowledge_weakness"]["active_item_ids"] != candidates
                        or expected["mastery"]["level"] != stage1_mastery(record)["baseline_level"]):
                    deviating += 1
        self.assertGreaterEqual(deviating, 15,
                                "a suite that only restates Stage 1 tests no semantics")

    def test_the_suite_carries_no_real_sequence_or_reference_material(self):
        for case in self.cases:
            with self.subTest(case=case["case_id"]):
                self.assertRegex(case["sequence_id"], r"^DY8\d{2}$")

    def test_the_builder_alone_never_claims_an_adjudication(self):
        for case in self.cases:
            with self.subTest(case=case["case_id"]):
                self.assertEqual(case["adjudication"]["status"], "pending_human_adjudication")
                self.assertIsNone(case["adjudication"]["adjudicated_by"])
                self.assertIsNone(case["adjudication"]["adjudicated_at"])

    def test_the_committed_suite_matches_the_builder_apart_from_the_signature(self):
        if not Path(CASES).is_file():
            self.skipTest("the suite has not been written")
        loaded = load_cases(CASES)
        self.assertEqual(len(loaded), len(self.cases))
        for committed, built in zip(loaded, self.cases):
            with self.subTest(case=built["case_id"]):
                self.assertEqual({key: value for key, value in committed.items()
                                  if key != "adjudication"},
                                 {key: value for key, value in built.items()
                                  if key != "adjudication"})

    def test_the_summary_reports_the_adjudication_state(self):
        summary = suite_summary(self.cases)
        self.assertEqual(summary["human_adjudicated_cases"], 0)
        self.assertEqual(summary["pending_human_adjudication"], len(self.cases))
        self.assertEqual(summary["adjudicated_by"], [])
        self.assertEqual(sorted(summary["update_modes"]), sorted(MODES))
        self.assertTrue(any("not evidence of accuracy against the human reference set" in line
                            for line in summary["limitations"]))
        signed = suite_summary(adjudicate(self.cases, "Yichen Cao", "2026-09-12T00:00:00Z"))
        self.assertEqual(signed["human_adjudicated_cases"], len(self.cases))
        self.assertEqual(signed["adjudicated_by"], ["Yichen Cao"])


class OracleTests(unittest.TestCase):
    """The oracle must admit an adjudicated judgement and refuse a blank cheque."""

    def setUp(self):
        self.cases = build_cases()

    def case_named(self, case_id):
        return copy.deepcopy(next(case for case in self.cases if case["case_id"] == case_id))

    def codes(self, case):
        return {row["code"] for row in check_expectations([case])}

    def test_a_non_stage_one_mastery_expectation_is_legal_with_a_basis(self):
        case = self.case_named("SYN_CONFLICT_KEEPS")
        point = case["timepoints"][1]
        self.assertEqual(stage1_mastery(as_record(point["request"]))["baseline_level"], "high")
        self.assertEqual(point["expected"]["mastery"]["level"], "moderate")
        self.assertNotIn("mastery_deviation_without_basis", self.codes(case))
        point["expectation_basis"]["mastery"] = "  "
        self.assertIn("mastery_deviation_without_basis", self.codes(case))

    def test_a_mastery_expectation_may_not_jump_two_bands(self):
        case = self.case_named("SYN_CONFLICT_KEEPS")
        case["timepoints"][1]["expected"]["mastery"]["level"] = "low"
        self.assertIn("mastery_deviation_not_adjacent", self.codes(case))

    def test_a_lock_may_not_be_overridden_by_an_expectation(self):
        case = self.case_named("SYN_EMPTY_WEEK_CARRY")
        case["timepoints"][1]["expected"]["mastery"]["level"] = "low"
        self.assertIn("mastery_lock_overridden", self.codes(case))
        # Rubric 2w v2: the engagement lock now belongs to the empty week, and the
        # behaviour-channel week may not be expected as unobserved either.
        engagement = self.case_named("SYN_EMPTY_WEEK_CARRY")
        engagement["timepoints"][1]["expected"]["engagement"]["admissible_levels"] = ["low"]
        self.assertIn("engagement_lock_overridden", self.codes(engagement))

    def test_an_admissible_set_may_not_be_widened_into_a_blank_cheque(self):
        case = self.case_named("SYN_REFINE_A")
        case["timepoints"][0]["expected"]["engagement"]["admissible_levels"] = [
            "low", "moderate", "high"]
        codes = self.codes(case)
        self.assertIn("engagement_expectation_too_permissive", codes)
        case["timepoints"][0]["expected"]["engagement"]["admissible_levels"] = []
        self.assertIn("engagement_expectation_empty", self.codes(case))

    def test_a_weakness_expectation_outside_the_catalogue_is_refused(self):
        case = self.case_named("SYN_REFINE_A")
        case["timepoints"][0]["expected"]["knowledge_weakness"]["active_item_ids"] = [PROPOSAL]
        self.assertIn("weakness_item_is_a_proposal", self.codes(case))
        case["timepoints"][0]["expected"]["knowledge_weakness"]["active_item_ids"] = [
            "cn:C_900001:invented"]
        self.assertIn("weakness_item_not_in_catalogue", self.codes(case))

    def test_a_status_must_agree_with_its_active_set(self):
        case = self.case_named("SYN_REFINE_A")
        case["timepoints"][0]["expected"]["knowledge_weakness"]["status"] = "no_observed_weakness"
        self.assertIn("status_disagrees_with_active_set", self.codes(case))

    def test_a_removed_item_may_not_stay_active_in_the_expectation(self):
        case = self.case_named("SYN_RESOLVE_A")
        case["timepoints"][1]["expected"]["knowledge_weakness"].update(
            status="identified", active_item_ids=[ALPHA])
        self.assertIn("removed_item_still_active", self.codes(case))

    def test_a_missing_basis_is_reported_for_every_attribute(self):
        case = self.case_named("SYN_REFINE_A")
        case["timepoints"][0]["expectation_basis"] = {}
        self.assertIn("expectation_basis_missing", self.codes(case))

    def test_a_pair_must_differ_in_meaning_and_agree_in_arithmetic(self):
        pair = [self.case_named("SYN_REFINE_A"), self.case_named("SYN_REFINE_B")]
        self.assertEqual(check_expectations(pair), [])
        same = copy.deepcopy(pair)
        same[1]["timepoints"][0]["expected"] = copy.deepcopy(same[0]["timepoints"][0]["expected"])
        self.assertIn("pair_expectations_identical",
                      {row["code"] for row in check_expectations(same)})
        skewed = copy.deepcopy(pair)
        skewed[1]["timepoints"][0]["request"]["observed_evidence"][
            "problem_attempt_events"].pop()
        skewed[1]["timepoints"][0]["request"]["deterministic_statistics"]["current_window"][
            "problem_attempt_count"] = 6
        self.assertIn("pair_statistics_differ",
                      {row["code"] for row in check_expectations(skewed)})

    def test_the_single_window_oracle_would_have_rejected_this_suite(self):
        """The old contract forced mastery and weakness to equal Stage 1; most cases could not
        have been expressed at all."""
        blocked = 0
        for case in self.cases:
            for point in case["timepoints"]:
                record = as_record(point["request"])
                catalogue = point["request"]["concept_catalogue"]
                candidates = sorted({row["item_id"]
                                     for row in stage1_weakness(record, catalogue)[0]})
                expected = point["expected"]
                if (expected["mastery"]["level"] != stage1_mastery(record)["baseline_level"]
                        or expected["knowledge_weakness"]["active_item_ids"] != candidates):
                    blocked += 1
        self.assertGreaterEqual(blocked, 15)


class AdjudicationTests(unittest.TestCase):
    """A signature must name a person, carry a time, and cover what it was written over."""

    def setUp(self):
        self.cases = build_cases()

    def test_an_adjudication_records_who_and_when(self):
        signed = adjudicate(self.cases, "Yichen Cao", "2026-09-12T00:00:00Z")
        self.assertEqual(check_adjudication(signed), [])
        for case in signed:
            with self.subTest(case=case["case_id"]):
                record = case["adjudication"]
                self.assertEqual(record["status"], "human_adjudicated")
                self.assertEqual(record["adjudicated_by"], "Yichen Cao")
                self.assertEqual(record["adjudicated_at"], "2026-09-12T00:00:00Z")
                self.assertEqual(record["signed_expectations"], signed_expectations(case))

    def test_an_unnamed_or_undated_adjudication_is_refused(self):
        for name, moment, message in (("   ", "2026-09-12T00:00:00Z", "named person"),
                                      (None, "2026-09-12T00:00:00Z", "named person"),
                                      ("Yichen Cao", "not-a-time", "UTC timestamp"),
                                      ("Yichen Cao", None, "UTC timestamp")):
            with self.subTest(name=name, moment=moment):
                with self.assertRaisesRegex(ValueError, message):
                    adjudicate(self.cases, name, moment)

    def test_editing_an_expectation_voids_the_signature(self):
        signed = adjudicate(self.cases, "Yichen Cao", "2026-09-12T00:00:00Z")
        signed[0]["timepoints"][0]["expected"]["mastery"]["level"] = "low"
        codes = {row["code"] for row in check_adjudication(signed)}
        self.assertIn("adjudication_seal_broken", codes)

    def test_editing_a_basis_also_voids_the_signature(self):
        signed = adjudicate(self.cases, "Yichen Cao", "2026-09-12T00:00:00Z")
        signed[1]["timepoints"][0]["expectation_basis"]["knowledge_weakness"] = "rewritten later"
        self.assertIn("adjudication_seal_broken",
                      {row["code"] for row in check_adjudication(signed)})

    def test_a_status_without_a_name_is_reported(self):
        signed = adjudicate(self.cases, "Yichen Cao", "2026-09-12T00:00:00Z")
        signed[0]["adjudication"]["adjudicated_by"] = ""
        signed[1]["adjudication"]["adjudicated_at"] = None
        codes = {row["code"] for row in check_adjudication(signed)}
        self.assertIn("adjudication_without_a_named_person", codes)
        self.assertIn("adjudication_without_a_timestamp", codes)

    def test_the_committed_suite_carries_a_valid_signature(self):
        if not Path(CASES).is_file():
            self.skipTest("the suite has not been written")
        committed = load_cases(CASES)
        self.assertEqual(check_adjudication(committed), [])
        self.assertEqual({case["adjudication"]["status"] for case in committed},
                         {"human_adjudicated"})
        self.assertEqual({case["adjudication"]["adjudicated_by"] for case in committed},
                         {"Yichen Cao"})
        for case in committed:
            with self.subTest(case=case["case_id"]):
                self.assertEqual(case["adjudication"]["signed_expectations"],
                                 signed_expectations(case))

    def test_the_committed_expectations_still_satisfy_the_oracle(self):
        if not Path(CASES).is_file():
            self.skipTest("the suite has not been written")
        self.assertEqual(check_expectations(load_cases(CASES)), [])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = build_cases()

    def test_an_ideal_answer_passes_every_case(self):
        for case in self.cases:
            with self.subTest(case=case["case_id"]):
                result = evaluate_case(case, ideal_profiles(case))
                self.assertTrue(result["structural_ok"], result["timepoints"])
                self.assertTrue(result["educational_ok"], result["timepoints"])
                self.assertTrue(result["passed"])

    def test_structural_legality_and_educational_judgement_are_reported_apart(self):
        case = next(row for row in self.cases if row["case_id"] == "SYN_REFINE_A")
        profiles = ideal_profiles(case)
        item = profiles["DY801_W1"]["knowledge_weakness"]["active_items"][0]
        item["item_id"] = CH1
        item["granularity"] = "chapter"
        item["lineage"] = {"parent_item_ids": [], "refined_from": []}
        result = evaluate_case(case, profiles)
        self.assertTrue(result["structural_ok"], "a wrong identity is still legal JSON")
        self.assertFalse(result["educational_ok"])
        self.assertFalse(result["timepoints"][0]["educational"]["active_item_ids"])
        self.assertTrue(result["timepoints"][0]["educational"]["mastery"])

    def test_a_contract_breach_fails_structurally_and_scores_nothing(self):
        case = next(row for row in self.cases if row["case_id"] == "SYN_REFINE_A")
        profiles = ideal_profiles(case)
        profiles["DY801_W1"]["unexpected_key"] = True
        result = evaluate_case(case, profiles)
        self.assertFalse(result["structural_ok"])
        self.assertFalse(result["passed"])
        self.assertIsNone(result["timepoints"][0]["predicted"])
        self.assertEqual(result["timepoints"][0]["educational"]["mastery"], None)

    def test_a_missing_profile_is_a_failure_not_a_skip(self):
        case = next(row for row in self.cases if row["case_id"] == "SYN_REFINE_A")
        result = evaluate_case(case, {})
        self.assertFalse(result["passed"])
        self.assertEqual(result["timepoints"][0]["structural_errors"][0]["code"],
                         "missing_profile")

    def test_a_wrong_update_operation_fails_the_second_timepoint(self):
        case = next(row for row in self.cases if row["case_id"] == "SYN_RESOLVE_A")
        profiles = ideal_profiles(case)
        profile = profiles["DY805_W2"]
        profile["kw_update_records"][0]["operation"] = "prior_inference_correction"
        profile["kw_update_records"][0]["counter_evidence_refs"] = []
        result = evaluate_case(case, profiles)
        self.assertTrue(result["timepoints"][1]["structural_ok"])
        self.assertFalse(result["timepoints"][1]["educational"]["operations"])
        self.assertFalse(result["passed"])

    def test_the_first_timepoint_does_not_require_update_records(self):
        case = next(row for row in self.cases if row["case_id"] == "SYN_REFINE_A")
        profiles = ideal_profiles(case)
        profiles["DY801_W1"]["kw_update_records"] = []
        result = evaluate_case(case, profiles)
        self.assertTrue(result["passed"])
        self.assertIsNone(result["timepoints"][0]["educational"]["operations"])

    def test_the_suite_summary_counts_structure_and_meaning_separately(self):
        cases = self.cases[:2]
        profiles = {}
        for case in cases:
            profiles.update(ideal_profiles(case))
        first = cases[0]["timepoints"][0]["request"]["annotation_item"]
        profiles[first]["mastery"]["level"] = "high"
        summary = evaluate_cases(cases, profiles)
        self.assertEqual(summary["cases"], 2)
        self.assertEqual(summary["structurally_legal"], 2)
        self.assertEqual(summary["educationally_correct"], 1)
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["failed_cases"], [cases[0]["case_id"]])


class WriteTests(unittest.TestCase):
    def test_writing_the_suite_checks_its_expectations_first(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            summary = write_suite(path)
            self.assertEqual(summary["cases"], len(build_cases()))
            self.assertEqual(read_jsonl(path), build_cases())

    def test_a_case_that_breaks_the_oracle_is_never_written(self):
        import tempfile
        from unittest import mock
        broken = build_cases()
        broken[0]["timepoints"][0]["expected"]["engagement"]["admissible_levels"] = [
            "very_low", "low", "moderate", "high"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            with mock.patch("learner_profiling.dynamic_synthetic.build_cases",
                            return_value=broken):
                with self.assertRaisesRegex(ValueError, "violate the oracle limits"):
                    write_suite(path)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
