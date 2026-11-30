"""Ticket 25: two-week observation data, the W1 ledger and request templates."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from learner_profiling.dynamic_contracts import check_request, validate_record
from learner_profiling.dynamic_inputs import (
    CONDITION_MODE, build_inputs, build_statistics, observed_window, source_key, specialise,
)
from learner_profiling.io import read_json, read_jsonl, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data/mooccubex_gold100_2w_v1/inputs"
GROUPS = ("text_events", "problem_attempt_events", "video_view_events")
W1_START, W1_END = "2026-01-05T00:00:00Z", "2026-01-12T00:00:00Z"
W2_START, W2_END = "2026-01-12T00:00:00Z", "2026-01-19T00:00:00Z"


def text(event_id, moment, body="A comment long enough to count.", event_type="comment"):
    return {"event_id": event_id, "event_type": event_type, "event_time": moment, "text": body,
            "concept_ids": [], "source_file": "translated_comment.json", "learner_id": "U_1",
            "course_id": "C_1", "resource_id": "R_1", "mapping_method": "direct"}


def problem(event_id, problem_id, moment, correct=1, location="1", attempts=1):
    return {"event_id": event_id, "event_time": moment, "problem_id": problem_id,
            "is_correct": correct, "attempts": attempts, "score": 1.0, "concept_ids": [],
            "source_file": "user-problem.json", "event_type": "problem_attempt",
            "learner_id": "U_1", "course_id": "C_1", "resource_id": problem_id,
            "mapping_method": "problem-exercise-course",
            "problem_metadata": {"content": "A task.", "exercise_id": "Ex_1", "language": "en",
                                 "location": location, "title": "Homework"}}


def evidence_row(window_id, learner, start, end, texts=(), problems=(), videos=()):
    return {"window_id": window_id,
            "profile_scope": {"learner_id": learner, "course_id": "C_1", "window_index": 1,
                              "window_start": start, "window_end": end,
                              "cumulative_events_before_window": 999},
            "observed_evidence": {"text_events": list(texts),
                                  "problem_attempt_events": list(problems),
                                  "video_view_events": list(videos)},
            "deterministic_statistics": {"current_window": {"problem_accuracy": 0.5},
                                         "cumulative_problem_performance": {"attempts": 999}},
            "is_empty_window": not (texts or problems or videos), "previous_window_id": None}


def catalogue(as_of):
    return {"schema_version": "concept_catalogue_v1", "catalogue_version": "test_catalogue:C_1",
            "course_id": "C_1", "as_of_time": as_of,
            "items": [{"item_id": "ch:C_1:1", "granularity": "chapter", "label_text": "Chapter 1",
                       "definition": "Chapter 1 of the outline.", "source_chapter_ids": [],
                       "parent_item_ids": [], "aliases": [], "mapping_basis": "outline chapter 1"}],
            "proposals": [],
            }


def default_evidence():
    return [
        evidence_row("U_1__C_1__w001", "U_1", W1_START, W1_END,
                     texts=[text("t1", "2026-01-05T09:00:00Z")],
                     problems=[problem("p1", "Pm_1", "2026-01-05T09:30:00Z", correct=0),
                               problem("p2", "Pm_2", "2026-01-06T09:30:00Z", correct=1)]),
        evidence_row("U_1__C_1__w002", "U_1", W2_START, W2_END,
                     texts=[text("t2", "2026-01-13T09:00:00Z")],
                     problems=[problem("p3", "Pm_3", "2026-01-13T09:30:00Z", correct=0)]),
        evidence_row("U_2__C_1__w001", "U_2", W1_START, W1_END,
                     problems=[problem("p4", "Pm_4", "2026-01-05T10:00:00Z", correct=1)]),
        evidence_row("U_2__C_1__w002", "U_2", W2_START, W2_END),
    ]


def write_cohort(root, evidence):
    """A two-sequence freeze in the shape Tickets 22 and 24 leave behind."""
    rows = {row["window_id"]: row for row in evidence}
    cohort, availability, sequences, snapshots = [], [], [], []
    plan = [("DY001", "U_1", "forward_nonempty", 1), ("DY002", "U_2", "backward_nonempty", 2)]
    for sequence_id, learner, direction, anchor_index in plan:
        first, second = f"{learner}__C_1__w001", f"{learner}__C_1__w002"
        anchor = first if anchor_index == 1 else second
        cohort.append({"sequence_id": sequence_id, "learner_id": learner, "course_id": "C_1",
                       "anchor_window_id": anchor, "anchor_update_index": anchor_index,
                       "selection_direction": direction, "empty_neighbor": None,
                       "w1_window_id": first, "w1_window_start": W1_START, "w1_window_end": W1_END,
                       "w2_window_id": second, "w2_window_start": W2_START,
                       "w2_window_end": W2_END})
        points = []
        for update_index, window_id, start, end in ((1, first, W1_START, W1_END),
                                                    (2, second, W2_START, W2_END)):
            item = f"{sequence_id}_W{update_index}"
            row = rows[window_id]
            count = sum(len(row["observed_evidence"].get(group) or []) for group in GROUPS)
            availability.append({
                "sequence_id": sequence_id, "annotation_item": item,
                "update_index": update_index, "learner_id": learner, "course_id": "C_1",
                "window_id": window_id, "window_start": start, "window_end": end,
                "as_of_time": end, "is_anchor": window_id == anchor,
                "selection_direction": direction,
                "observation_status": "observed_nonempty" if count else "observed_empty",
                "event_arrays_present": True, "evidence_event_count": count,
                "cache_event_count": count, "raw_unextracted_event_count": 0,
                "problem_accuracy": None, "gaps": []})
            points.append({"update_index": update_index, "week_label": f"W{update_index}",
                           "annotation_item": item, "window_id": window_id,
                           "window_start": start, "window_end": end, "as_of_time": end,
                           "is_anchor": window_id == anchor, "source_window_index": update_index,
                           "source_pointer": {"evidence_window_id": window_id}})
            snapshots.append({"sequence_id": sequence_id, "annotation_item": item,
                              "update_index": update_index, "learner_id": learner,
                              "course_id": "C_1", "window_id": window_id, "as_of_time": end,
                              "visible_problem_count": 1,
                              "catalogue": catalogue(end)})
        sequences.append({"sequence_id": sequence_id, "learner_id": learner, "course_id": "C_1",
                          "anchor_window_id": anchor, "anchor_update_index": anchor_index,
                          "selection_direction": direction, "empty_neighbor": None,
                          "timepoints": points})
    cohort_dir = Path(root) / "cohort"
    catalogue_dir = Path(root) / "catalogue"
    write_jsonl(cohort_dir / "cohort.jsonl", cohort)
    write_jsonl(cohort_dir / "window_availability.jsonl", availability)
    write_jsonl(cohort_dir / "sequence_manifest.jsonl", sequences)
    write_json(cohort_dir / "manifest.json", {"kind": "test", "planned_windows": 4})
    write_jsonl(catalogue_dir / "catalogue_snapshots.jsonl", snapshots)
    write_jsonl(catalogue_dir / "problem_mapping.jsonl",
                [{"problem_id": f"Pm_{n}", "course_id": "C_1", "chapter_item_id": "ch:C_1:1",
                  "chapter_source": "course_outline", "extracted_location": "1",
                  "outline_chapter": "1", "extracted_location_disagreement": False,
                  "concept_item_ids": [], "material_title": "Homework", "has_content": True,
                  "mappable": True} for n in range(1, 6)])
    write_jsonl(Path(root) / "evidence.jsonl", evidence)
    return {"cohort_dir": cohort_dir, "catalogue_dir": catalogue_dir,
            "evidence_path": Path(root) / "evidence.jsonl"}


def build(root, evidence=None):
    paths = write_cohort(root, evidence if evidence is not None else default_evidence())
    output = Path(root) / "built"
    summary = build_inputs(output=output, **paths)
    records = {row["annotation_item"]: row for row
               in read_jsonl(output / "experimental_profile_inputs.jsonl")}
    templates = {row["annotation_item"]: row for row
                 in read_jsonl(output / "profiler_request_templates.jsonl")}
    return summary, records, templates, output


def keys_of(value):
    """Every JSON key anywhere in a decoded artefact; substring checks give false hits."""
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in keys_of(item)}
    if isinstance(value, list):
        return {key for item in value for key in keys_of(item)}
    return set()


def stub_profile(record):
    return {
        "schema_version": "learner_profile_v4",
        "profile_scope": {key: record[key] for key in
                          ("learner_id", "course_id", "sequence_id", "annotation_item",
                           "update_index", "window_id", "window_start", "window_end", "as_of_time")},
        "update_mode": "initial",
        "previous_profile_provenance": {"source": "none", "previous_update_index": None},
        "engagement": {"level": "insufficient_evidence", "confidence": "not_applicable",
                       "rationale": "Synthetic stub, not a model output.", "evidence_refs": []},
        "mastery": {"level": "insufficient_evidence", "confidence": "not_applicable",
                    "rationale": "Synthetic stub, not a model output.", "evidence_refs": []},
        "knowledge_weakness": {"status": "insufficient_evidence", "examined_scope": None,
                               "rationale": "Synthetic stub, not a model output.",
                               "evidence_refs": [], "active_items": []},
        "kw_update_records": [],
    }


def injected(record, condition_id="dynamic_llm"):
    profile = stub_profile(record)
    return {"profile": profile,
            "provenance": {"source": "same_condition_previous_profile",
                           "condition_id": condition_id, "sequence_id": record["sequence_id"],
                           "update_index": 1,
                           "run_record_id": "stub"}}


class WindowRebuildTests(unittest.TestCase):
    def test_the_frozen_identity_and_boundaries_survive_the_rebuild(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, records, _, _ = build(directory)
            self.assertEqual(summary["built_windows"], 4)
            self.assertEqual(summary["blocked_timepoints"], 0)
            for item, record in records.items():
                with self.subTest(timepoint=item):
                    self.assertEqual(record["as_of_time"], record["window_end"])
            first, second = records["DY001_W1"], records["DY001_W2"]
            self.assertEqual(first["window_end"], second["window_start"])
            self.assertLess(first["window_start"], second["window_start"])

    def test_a_backward_fallback_makes_the_original_anchor_the_second_week(self):
        with tempfile.TemporaryDirectory() as directory:
            _, records, _, _ = build(directory)
            self.assertFalse(records["DY002_W1"]["is_anchor"])
            self.assertTrue(records["DY002_W2"]["is_anchor"])
            self.assertEqual(records["DY002_W2"]["selection_direction"], "backward_nonempty")
            self.assertTrue(records["DY001_W1"]["is_anchor"])

    def test_the_window_keeps_exactly_the_events_the_freeze_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = write_cohort(directory, default_evidence())
            source = {row["window_id"]: row for row in read_jsonl(paths["evidence_path"])}
            _, records, _, _ = build(directory)
            for record in records.values():
                origin = source[record["window_id"]]
                with self.subTest(timepoint=record["annotation_item"]):
                    for group in GROUPS:
                        self.assertEqual(
                            [event["event_id"] for event in record["observed_evidence"][group]],
                            [event["event_id"] for event in origin["observed_evidence"][group]])

    def test_an_event_outside_its_window_stops_the_build(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence = default_evidence()
            evidence[0]["observed_evidence"]["problem_attempt_events"][0]["event_time"] = W2_START
            with self.assertRaisesRegex(ValueError, "event_outside_the_frozen_window"):
                build(directory, evidence=evidence)

    def test_a_missing_event_array_is_not_treated_as_an_empty_week(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence = default_evidence()
            del evidence[3]["observed_evidence"]["problem_attempt_events"]
            with self.assertRaisesRegex(ValueError, "missing problem_attempt_events"):
                build(directory, evidence=evidence)

    def test_a_coverage_gap_blocks_the_timepoint_instead_of_inventing_data(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = write_cohort(directory, default_evidence())
            availability = read_jsonl(paths["cohort_dir"] / "window_availability.jsonl")
            for row in availability:
                if row["annotation_item"] == "DY002_W2":
                    row.update(observation_status="coverage_unknown", gaps=["missing_event_arrays"])
            write_jsonl(paths["cohort_dir"] / "window_availability.jsonl", availability)
            summary = build_inputs(output=Path(directory) / "blocked", **paths)
            self.assertEqual(summary["built_windows"], 3)
            self.assertEqual(summary["blocked_timepoints"], 1)
            blocked = read_jsonl(Path(directory) / "blocked/blocked_timepoints.jsonl")
            self.assertEqual(blocked[0]["annotation_item"], "DY002_W2")
            templates = {row["annotation_item"]: row for row in
                         read_jsonl(Path(directory) / "blocked/profiler_request_templates.jsonl")}
            self.assertEqual(templates["DY002_W2"]["status"], "blocked_source_coverage")
            self.assertIsNone(templates["DY002_W2"]["payload"])


class StatisticsTests(unittest.TestCase):
    def test_accuracy_counts_events_not_attempts(self):
        evidence = {"text_events": [], "video_view_events": [], "problem_attempt_events": [
            {"problem_id": "Pm_1", "is_correct": 1, "attempts": 47, "event_time": W1_START,
             "event_id": "a"},
            {"problem_id": "Pm_2", "is_correct": 0, "attempts": 1, "event_time": W1_START,
             "event_id": "b"}]}
        statistics = build_statistics(evidence)
        self.assertEqual(statistics["problem_accuracy"], 0.5)
        self.assertEqual(statistics["problem_attempt_count"], 2)
        self.assertEqual(statistics["unique_problem_count"], 2)

    def test_an_empty_week_keeps_a_null_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, records, templates, _ = build(directory)
            empty = records["DY002_W2"]
            self.assertEqual(empty["observation_status"], "observed_empty")
            self.assertIsNone(empty["deterministic_statistics"]["problem_accuracy"])
            self.assertNotEqual(empty["deterministic_statistics"]["problem_accuracy"], 0)
            self.assertEqual(empty["source"]["event_count"], 0)
            self.assertEqual(summary["empty_weeks"], 1)
            self.assertEqual(templates["DY002_W2"]["status"], "ready")

    def test_the_old_cumulative_columns_are_not_carried_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            _, records, templates, _ = build(directory)
            carried = keys_of([records, templates])
            self.assertEqual(carried & {"cumulative_events_before_window",
                                        "cumulative_problem_performance", "is_empty_window",
                                        "previous_window_id", "mapping_method", "source_file",
                                        "resource_id"}, set())
            self.assertIn("source_event_key", carried)

    def test_statistics_are_recomputed_from_the_events(self):
        with tempfile.TemporaryDirectory() as directory:
            _, records, _, _ = build(directory)
            statistics = records["DY001_W1"]["deterministic_statistics"]
            self.assertEqual(statistics["problem_attempt_count"], 2)
            self.assertEqual(statistics["correct_problem_attempt_count"], 1)
            self.assertEqual(statistics["problem_accuracy"], 0.5)
            self.assertEqual(statistics["text_event_count"], 1)
            self.assertEqual(statistics["usable_text_count"], 1)
            self.assertEqual(statistics["text_active_days"], 2)
            self.assertEqual(statistics["event_counts"],
                             {"comment": 1, "reply": 0, "problem_attempt": 2, "video_view": 0})


class SourceKeyTests(unittest.TestCase):
    def test_the_same_key_twice_is_a_duplicate_import_and_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence = default_evidence()
            repeat = copy.deepcopy(
                evidence[0]["observed_evidence"]["problem_attempt_events"][0])
            evidence[1]["observed_evidence"]["problem_attempt_events"].append(repeat)
            summary, records, _, output = build(directory, evidence=evidence)
            dropped = read_jsonl(output / "duplicate_source_events.jsonl")
            self.assertEqual(len(dropped), 1)
            self.assertEqual(dropped[0]["reason"], "duplicate_source_event_key")
            self.assertEqual(dropped[0]["first_seen_window_id"], "U_1__C_1__w001")
            self.assertEqual(dropped[0]["dropped_from_window_id"], "U_1__C_1__w002")
            self.assertEqual(summary["duplicate_source_events_dropped"], 1)
            second = records["DY001_W2"]["observed_evidence"]["problem_attempt_events"]
            self.assertEqual([event["event_id"] for event in second], ["p3"])

    def test_two_real_attempts_on_one_problem_both_survive(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence = default_evidence()
            evidence[0]["observed_evidence"]["problem_attempt_events"].append(
                problem("p1b", "Pm_1", "2026-01-07T09:30:00Z", correct=1))
            summary, records, _, output = build(directory, evidence=evidence)
            self.assertEqual(read_jsonl(output / "duplicate_source_events.jsonl"), [])
            attempts = records["DY001_W1"]["observed_evidence"]["problem_attempt_events"]
            self.assertEqual([event["event_id"] for event in attempts], ["p1", "p2", "p1b"])
            self.assertEqual(records["DY001_W1"]["repeat_attempt_problem_ids"], ["Pm_1"])
            self.assertEqual(summary["problems_reattempted_within_one_week"], 1)
            self.assertEqual(len({event["source_event_key"] for event in attempts}), 3)

    def test_an_event_without_a_frozen_source_identity_is_refused(self):
        with self.assertRaisesRegex(ValueError, "without a frozen source identity"):
            source_key({"event_id": "x", "source_file": " "})


class HistoryLedgerTests(unittest.TestCase):
    def test_the_second_week_ledger_keeps_all_of_the_first_week(self):
        with tempfile.TemporaryDirectory() as directory:
            _, records, templates, _ = build(directory)
            ledger = templates["DY001_W2"]["payload"]["history_evidence"]["windows"]
            self.assertEqual(len(ledger), 1)
            self.assertEqual(ledger[0], observed_window(records["DY001_W1"]))
            singleton = ledger[0]["observed_evidence"]["problem_attempt_events"]
            self.assertEqual([event["event_id"] for event in singleton], ["p1", "p2"])
            self.assertIn(1, [event["is_correct"] for event in singleton])

    def test_first_week_evidence_is_never_counted_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            _, records, templates, _ = build(directory)
            first = {event["event_id"] for group in GROUPS
                     for event in records["DY001_W1"]["observed_evidence"][group]}
            payload = templates["DY001_W2"]["payload"]
            current = {event["event_id"] for group in GROUPS
                       for event in payload["observed_evidence"][group]}
            ledger = [event["event_id"] for group in GROUPS
                      for event in payload["history_evidence"]["windows"][0]["observed_evidence"][group]]
            self.assertEqual(first & current, set())
            self.assertEqual(sorted(ledger), sorted(first))
            self.assertEqual(len(ledger), len(set(ledger)))

    def test_the_first_week_has_no_ledger_of_its_own(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, templates, _ = build(directory)
            payload = templates["DY001_W1"]["payload"]
            self.assertIsNone(payload["history_evidence"])
            self.assertIsNone(payload["previous_profile"])
            self.assertEqual(payload["update_mode"], "initial")


class TemplateTests(unittest.TestCase):
    def test_a_template_is_not_a_runnable_request_until_its_slots_are_filled(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, templates, _ = build(directory)
            for item, expected in (("DY001_W1", ["condition_id"]),
                                   ("DY001_W2", ["condition_id", "update_mode",
                                                 "previous_profile"])):
                template = templates[item]
                with self.subTest(timepoint=item):
                    self.assertEqual(template["slots"], expected)
                    for slot in expected:
                        if slot == "condition_id" or item.endswith("W2"):
                            self.assertNotIn(slot, template["payload"])
                    self.assertTrue(validate_record(template["payload"], "input"))

    def test_every_condition_specialisation_satisfies_the_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            _, records, templates, _ = build(directory)
            for condition_id in CONDITION_MODE:
                request = specialise(templates["DY001_W1"], condition_id)
                with self.subTest(condition=condition_id, timepoint="W1"):
                    self.assertEqual(request["update_mode"], "initial")
                    self.assertEqual(validate_record(request, "input") + check_request(request), [])
            previous = injected(records["DY001_W1"])
            for condition_id, previous_profile, failure, mode, history in (
                    ("dynamic_llm", previous, None, "state_inheritance", True),
                    ("dynamic_llm", None, {"failed_update_index": 1,
                                           "terminal_status": "schema_failure",
                                           "code": "invalid", "message": "P1 was not valid."},
                     "history_reconstruction", True),
                    ("history_rebuild_llm", None, None, "raw_history_rebuild", True),
                    ("stateless_llm", None, None, "stateless", False),
                    ("stage1_rules", None, None, "stateless", False)):
                request = specialise(templates["DY001_W2"], condition_id, previous_profile, failure)
                with self.subTest(condition=condition_id, mode=mode):
                    self.assertEqual(request["update_mode"], mode)
                    self.assertEqual(request["history_evidence"] is not None, history)
                    self.assertEqual(validate_record(request, "input") + check_request(request), [])

    def test_each_condition_keeps_its_own_information_edge(self):
        with tempfile.TemporaryDirectory() as directory:
            _, records, templates, _ = build(directory)
            stateless = specialise(templates["DY001_W2"], "stateless_llm")
            self.assertIsNone(stateless["history_evidence"])
            self.assertIsNone(stateless["previous_profile"])
            rebuild = specialise(templates["DY001_W2"], "history_rebuild_llm")
            self.assertIsNotNone(rebuild["history_evidence"])
            self.assertIsNone(rebuild["previous_profile"])
            with self.assertRaisesRegex(ValueError, "may not receive a previous profile"):
                specialise(templates["DY001_W2"], "stateless_llm",
                           previous_profile=injected(records["DY001_W1"], "stateless_llm"))
            with self.assertRaisesRegex(ValueError, "needs its own P1 or a recorded upstream"):
                specialise(templates["DY001_W2"], "dynamic_llm")
            with self.assertRaisesRegex(ValueError, "no earlier state to inherit"):
                specialise(templates["DY001_W1"], "dynamic_llm",
                           previous_profile=injected(records["DY001_W1"]))

    def test_an_injected_previous_profile_is_covered_by_the_request_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            _, records, templates, _ = build(directory)
            previous = injected(records["DY001_W1"])
            request = specialise(templates["DY001_W2"], "dynamic_llm", previous)
            self.assertEqual(request["previous_profile"]["profile"], previous["profile"])
            self.assertEqual(check_request(request), [])

    def test_a_blocked_template_cannot_be_specialised(self):
        template = {"annotation_item": "DY001_W2", "status": "blocked_source_coverage",
                    "payload": None, "update_index": 2}
        with self.assertRaisesRegex(ValueError, "not runnable"):
            specialise(template, "dynamic_llm")


class IndependenceTests(unittest.TestCase):
    def test_two_builds_of_the_same_freeze_agree(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            _, _, _, one = build(first)
            _, _, _, two = build(second)
            for name in ("experimental_profile_inputs.jsonl", "profiler_request_templates.jsonl",
                         "duplicate_source_events.jsonl", "blocked_timepoints.jsonl"):
                with self.subTest(artefact=name):
                    self.assertEqual((one / name).read_bytes(), (two / name).read_bytes())

    def test_a_gold_file_beside_the_freeze_is_never_read(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = write_cohort(directory, default_evidence())
            gold = paths["cohort_dir"] / "human_annotated_reference_set.jsonl"
            write_jsonl(gold, [{"annotation_item": "DY001_W1", "engagement": "very_high",
                                "knowledge_weakness": {"status": "identified",
                                                       "weaknesses": ["ch:C_1:1"]}}])
            first = build_inputs(output=Path(directory) / "a", **paths)
            write_jsonl(gold, [{"annotation_item": "DY001_W1", "engagement": "very_low",
                                "knowledge_weakness": {"status": "no_observed_weakness",
                                                       "weaknesses": []}}])
            second = build_inputs(output=Path(directory) / "b", **paths)
            for name in ("experimental_profile_inputs.jsonl", "profiler_request_templates.jsonl"):
                with self.subTest(artefact=name):
                    self.assertEqual((Path(directory) / "a" / name).read_bytes(),
                                     (Path(directory) / "b" / name).read_bytes())
            self.assertEqual(first["built_windows"], second["built_windows"])

    def test_a_label_inside_the_source_row_changes_no_observation_and_no_label_key_appears(self):
        labelled = default_evidence()
        for row in labelled:
            row["knowledge_weakness"] = {"status": "identified", "weaknesses": ["ch:C_1:1"]}
            row["annotator_id"] = "someone"
        with tempfile.TemporaryDirectory() as plain, tempfile.TemporaryDirectory() as marked:
            _, clean_records, clean_templates, _ = build(plain)
            _, records, templates, _ = build(marked, evidence=labelled)
            for item, record in records.items():
                with self.subTest(timepoint=item):
                    for field in ("observed_evidence", "deterministic_statistics",
                                  "repeat_attempt_problem_ids", "observation_status"):
                        self.assertEqual(record[field], clean_records[item][field])
                    payload = templates[item]["payload"]
                    for field in ("observed_evidence", "deterministic_statistics",
                                  "history_evidence", "concept_catalogue"):
                        self.assertEqual(payload[field], clean_templates[item]["payload"][field])
            self.assertEqual(keys_of([records, templates]) &
                             {"knowledge_weakness", "annotator_id", "weaknesses"}, set())


class FrozenArtefactTests(unittest.TestCase):
    """The frozen inputs for the active two-week cohort."""

    def setUp(self):
        if not (FROZEN / "inputs_manifest.json").is_file():
            self.skipTest("Ticket 25 inputs have not been built")
        self.manifest = read_json(FROZEN / "inputs_manifest.json")
        self.records = {row["annotation_item"]: row for row
                        in read_jsonl(FROZEN / "experimental_profile_inputs.jsonl")}
        self.templates = {row["annotation_item"]: row for row
                          in read_jsonl(FROZEN / "profiler_request_templates.jsonl")}

    def test_all_timepoints_are_built_and_ready(self):
        total = self.manifest["planned_timepoints"]
        self.assertGreater(total, 0)
        self.assertEqual(len(self.records), total)
        self.assertEqual(len(self.templates), total)
        self.assertEqual(self.manifest["ready_templates"], total)
        self.assertEqual(self.manifest["blocked_timepoints"], 0)
        self.assertEqual(self.manifest["sequences_with_both_weeks"] * 2, total)
        self.assertEqual(sum(self.manifest["observation_status"].values()), total)

    def test_every_window_matches_the_ticket22_freeze(self):
        sequences = {row["sequence_id"]: row for row
                     in read_jsonl(FROZEN / "sequence_manifest.jsonl")}
        for item, record in self.records.items():
            frozen = next(point for point in sequences[record["sequence_id"]]["timepoints"]
                          if point["update_index"] == record["update_index"])
            with self.subTest(timepoint=item):
                self.assertEqual(record["window_id"], frozen["window_id"])
                self.assertEqual(record["as_of_time"], frozen["as_of_time"])

    def test_the_two_weeks_are_adjacent_and_increasing(self):
        for sequence_id in {record["sequence_id"] for record in self.records.values()}:
            first = self.records[f"{sequence_id}_W1"]
            second = self.records[f"{sequence_id}_W2"]
            with self.subTest(sequence=sequence_id):
                self.assertEqual(first["window_end"], second["window_start"])
                self.assertLess(first["window_start"], second["window_start"])
                self.assertEqual(first["as_of_time"], first["window_end"])

    def test_a_backward_fallback_puts_the_anchor_in_the_second_week(self):
        backward = [record for record in self.records.values()
                    if record["selection_direction"].startswith("backward")]
        self.assertEqual(len(backward), 56)
        for record in backward:
            with self.subTest(timepoint=record["annotation_item"]):
                self.assertEqual(record["is_anchor"], record["update_index"] == 2)

    def test_every_ledger_preserves_its_first_week_exactly_once(self):
        for sequence_id in {record["sequence_id"] for record in self.records.values()}:
            first = self.records[f"{sequence_id}_W1"]
            payload = self.templates[f"{sequence_id}_W2"]["payload"]
            with self.subTest(sequence=sequence_id):
                self.assertEqual(payload["history_evidence"]["windows"], [observed_window(first)])
                ledger = [event["event_id"] for group in GROUPS for event
                          in payload["history_evidence"]["windows"][0]["observed_evidence"][group]]
                current = {event["event_id"] for group in GROUPS
                           for event in payload["observed_evidence"][group]}
                self.assertEqual(len(ledger), len(set(ledger)))
                self.assertEqual(set(ledger) & current, set())

    def test_empty_weeks_keep_a_null_accuracy_and_stay_in_the_set(self):
        empty = [record for record in self.records.values()
                 if record["observation_status"] == "observed_empty"]
        self.assertEqual(len(empty), 25)
        for record in empty:
            with self.subTest(timepoint=record["annotation_item"]):
                self.assertIsNone(record["deterministic_statistics"]["problem_accuracy"])
                self.assertEqual(record["source"]["event_count"], 0)
                self.assertEqual(self.templates[record["annotation_item"]]["status"], "ready")

    def test_the_manifest_discloses_the_scarcity_of_cross_week_repetition(self):
        self.assertEqual(self.manifest["problems_attempted_in_both_weeks"], 0)
        self.assertEqual(self.manifest["problems_reattempted_within_one_week"], 0)
        self.assertEqual(self.manifest["duplicate_source_events_dropped"], 0)
        self.assertLess(self.manifest["sequences_with_a_chapter_erred_in_both_weeks"], 10)
        self.assertTrue(any("Cross-week repetition is scarce" in line
                            for line in self.manifest["limitations"]))

    def test_no_label_reaches_the_committed_inputs(self):
        forbidden = {"knowledge_weakness", "engagement", "mastery", "annotator_id",
                     "review_status", "human_final", "weaknesses", "rationale",
                     "cumulative_problem_performance", "cumulative_events_before_window"}
        for name in ("experimental_profile_inputs.jsonl", "profiler_request_templates.jsonl"):
            with self.subTest(artefact=name):
                self.assertEqual(keys_of(read_jsonl(FROZEN / name)) & forbidden, set())


if __name__ == "__main__":
    unittest.main()
