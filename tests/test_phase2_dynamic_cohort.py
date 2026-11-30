"""Ticket 22: two-week cohort freeze and coverage classification."""
import json
import tempfile
import unittest
from pathlib import Path

from collections import Counter

from learner_profiling.dynamic_cohort import (
    assign_status, build_dynamic_cohort, cache_ids_in_window, parse_utc,
    select_sequences,
)
from learner_profiling.io import read_jsonl, write_jsonl


def gold_row(item, window_id, start, end, role="attack_and_validation"):
    return {
        "annotation_item": item,
        "set_role": role,
        "window_id": window_id,
        "profile_scope": {"window": f"{start} .. {end}", "window_id": window_id, "course_name": "x"},
    }


def evidence_row(window_id, start, end, index, event_ids=None, omit_arrays=False, accuracy=None):
    learner, course, _ = window_id.split("__")
    events = [] if event_ids is None else [{"event_id": eid, "event_time": start} for eid in event_ids]
    evidence = {}
    if not omit_arrays:
        evidence = {
            "text_events": events[:1] if events else [],
            "problem_attempt_events": events[1:] if len(events) > 1 else events,
            "video_view_events": [],
        }
        if events:
            evidence["text_events"] = [events[0]]
            evidence["problem_attempt_events"] = events[1:] if len(events) > 1 else []
    stats = {"current_window": {"problem_accuracy": accuracy}}
    return {
        "window_id": window_id,
        "profile_scope": {
            "learner_id": learner, "course_id": course, "window_index": index,
            "window_start": start, "window_end": end,
        },
        "observed_evidence": evidence,
        "deterministic_statistics": stats,
        "is_empty_window": not event_ids,
        "previous_window_id": None,
    }


class BoundaryTests(unittest.TestCase):
    def test_event_at_end_belongs_to_next_week(self):
        start, end = "2020-05-06T00:00:00Z", "2020-05-13T00:00:00Z"
        events = [
            (parse_utc("2020-05-06T00:00:00Z"), "first"),
            (parse_utc("2020-05-12T23:59:59Z"), "inside"),
            (parse_utc("2020-05-13T00:00:00Z"), "next"),
        ]
        self.assertEqual(cache_ids_in_window(events, start, end), ["first", "inside"])
        self.assertEqual(cache_ids_in_window(events, end, "2020-05-20T00:00:00Z"), ["next"])


class SelectionTests(unittest.TestCase):
    def test_terminal_missing_next_uses_previous(self):
        gold = [gold_row("HR001", "U_1__C_1__w001", "2020-05-13T00:00:00Z", "2020-05-20T00:00:00Z")]
        evidence = [
            evidence_row("U_1__C_1__w000", "2020-05-06T00:00:00Z", "2020-05-13T00:00:00Z", 0, ["a", "b"]),
            evidence_row("U_1__C_1__w001", "2020-05-13T00:00:00Z", "2020-05-20T00:00:00Z", 1, ["c", "d"]),
        ]
        sequences, excluded, _ = select_sequences(gold, evidence, require_full_cohort=False)
        self.assertEqual(sequences[0]["selection_direction"], "backward_nonempty")
        self.assertEqual(sequences[0]["anchor_update_index"], 2)
        self.assertEqual(sequences[0]["w1"]["window_id"], "U_1__C_1__w000")
        self.assertEqual(sequences[0]["w2"]["window_id"], "U_1__C_1__w001")
        self.assertEqual(excluded, [])

    def test_existing_empty_next_kept(self):
        gold = [gold_row("HR001", "U_1__C_1__w000", "2020-05-06T00:00:00Z", "2020-05-13T00:00:00Z")]
        evidence = [
            evidence_row("U_1__C_1__w000", "2020-05-06T00:00:00Z", "2020-05-13T00:00:00Z", 0, ["a", "b"]),
            evidence_row("U_1__C_1__w001", "2020-05-13T00:00:00Z", "2020-05-20T00:00:00Z", 1, [], accuracy=None),
        ]
        sequences, _, _ = select_sequences(gold, evidence, require_full_cohort=False)
        self.assertEqual(sequences[0]["selection_direction"], "forward_empty")
        self.assertEqual(sequences[0]["empty_neighbor"], "W2")
        self.assertEqual(sequences[0]["w2"]["problem_accuracy"], None)

    def test_wrong_course_in_window_id_is_rejected(self):
        gold = [gold_row("HR001", "U_1__C_1__w000", "2020-05-06T00:00:00Z", "2020-05-13T00:00:00Z")]
        nxt = evidence_row("U_1__C_9__w001", "2020-05-13T00:00:00Z", "2020-05-20T00:00:00Z", 1, ["x"])
        nxt["profile_scope"]["course_id"] = "C_1"
        nxt["profile_scope"]["learner_id"] = "U_1"
        evidence = [
            evidence_row("U_1__C_1__w000", "2020-05-06T00:00:00Z", "2020-05-13T00:00:00Z", 0, ["a", "b"]),
            nxt,
        ]
        with self.assertRaisesRegex(ValueError, "course mismatch"):
            select_sequences(gold, evidence, require_full_cohort=False)

    def test_excluded_validation_only_not_in_cohort(self):
        gold = [
            gold_row("HR001", "U_1__C_1__w000", "2020-05-06T00:00:00Z", "2020-05-13T00:00:00Z"),
            gold_row("HR081", "U_2__C_1__w000", "2020-05-06T00:00:00Z", "2020-05-13T00:00:00Z", "validation_only"),
        ]
        evidence = [
            evidence_row("U_1__C_1__w000", "2020-05-06T00:00:00Z", "2020-05-13T00:00:00Z", 0, ["a", "b"]),
            evidence_row("U_1__C_1__w001", "2020-05-13T00:00:00Z", "2020-05-20T00:00:00Z", 1, ["c"]),
            evidence_row("U_2__C_1__w000", "2020-05-06T00:00:00Z", "2020-05-13T00:00:00Z", 0, ["z"]),
        ]
        sequences, excluded, _ = select_sequences(gold, evidence, require_full_cohort=False)
        self.assertEqual([row["sequence_id"] for row in sequences], ["DY001"])
        self.assertEqual(excluded[0]["annotation_item"], "HR081")
        self.assertEqual(excluded[0]["reason"], "historical_validation_only_identity")


class StatusTests(unittest.TestCase):
    def test_missing_arrays_are_not_empty(self):
        status, gaps = assign_status(None, [], 0, True, True)
        self.assertEqual(status, "coverage_unknown")
        self.assertIn("missing_event_arrays", gaps)

    def test_empty_week_with_cache_and_raw(self):
        status, gaps = assign_status([], [], 0, True, True)
        self.assertEqual(status, "observed_empty")
        self.assertEqual(gaps, [])

    def test_empty_week_without_raw_is_unknown(self):
        status, gaps = assign_status([], [], 0, True, False)
        self.assertEqual(status, "coverage_unknown")
        self.assertIn("raw_source_not_scanned", gaps)

    def test_accuracy_zero_is_not_used_as_empty_proof(self):
        status, _gaps = assign_status(["e1"], ["e1"], 0, True, True)
        self.assertEqual(status, "observed_nonempty")


class BuildTests(unittest.TestCase):
    def test_writes_ledgers_and_does_not_impute_accuracy(self):
        gold = [
            gold_row("HR001", "U_1__C_1__w000", "2020-05-06T00:00:00Z", "2020-05-13T00:00:00Z"),
            gold_row("HR081", "U_9__C_1__w000", "2020-05-06T00:00:00Z", "2020-05-13T00:00:00Z", "validation_only"),
        ]
        evidence = [
            evidence_row("U_1__C_1__w000", "2020-05-06T00:00:00Z", "2020-05-13T00:00:00Z", 0, ["a", "b"], accuracy=0.5),
            evidence_row("U_1__C_1__w001", "2020-05-13T00:00:00Z", "2020-05-20T00:00:00Z", 1, [], accuracy=None),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / "gold.jsonl", gold)
            write_jsonl(root / "evidence.jsonl", evidence)
            cache = [
                {"learner_id": "U_1", "course_id": "C_1", "event_id": "a", "event_time": "2020-05-06T01:00:00Z"},
                {"learner_id": "U_1", "course_id": "C_1", "event_id": "b", "event_time": "2020-05-06T02:00:00Z"},
            ]
            write_jsonl(root / "cache.jsonl", cache)
            out = root / "cohort"
            summary = build_dynamic_cohort(
                gold_path=root / "gold.jsonl", evidence_path=root / "evidence.jsonl",
                output=out, candidate_path=root / "cache.jsonl", scan_raw=False,
                require_full_cohort=False)
            self.assertEqual(summary["planned_windows"], 2)
            self.assertEqual(summary["written_sequences"], 1)
            self.assertEqual(summary["written_windows"], 2)
            self.assertFalse(summary["formal_experiment_data_complete"])
            self.assertFalse(summary["experimental_profile_inputs_built"])
            availability = [json.loads(line) for line in (out / "window_availability.jsonl").read_text().splitlines() if line]
            empty = next(row for row in availability if row["update_index"] == 2)
            self.assertIsNone(empty["problem_accuracy"])
            self.assertNotEqual(empty["problem_accuracy"], 0)
            self.assertEqual(empty["observation_status"], "coverage_unknown")
            excluded = [json.loads(line) for line in (out / "excluded.jsonl").read_text().splitlines() if line]
            self.assertEqual(excluded[0]["annotation_item"], "HR081")
            cohort = [json.loads(line) for line in (out / "cohort.jsonl").read_text().splitlines() if line]
            self.assertEqual(cohort[0]["selection_direction"], "forward_empty")
            self.assertEqual(sum(1 for _ in (out / "sequence_manifest.jsonl").read_text().splitlines() if _), 1)
