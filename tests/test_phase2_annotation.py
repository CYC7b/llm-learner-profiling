"""Ticket 26: two-week annotation slots and packets."""
import copy
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from learner_profiling.annotation import (
    RUBRIC_VERSION, SHEET_COLUMNS, build_annotation, stage1_engagement, stage1_mastery,
    stage1_weakness, stage_two_gate, slot_record,
)
from learner_profiling.dynamic_contracts import check_reference, validate_record
from learner_profiling.io import read_json, read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data/mooccubex_gold100_2w_v1"
PACKAGE = FROZEN
GOLD = ROOT / "data/mooccubex_gold100_2w_v1/accepted_reference.jsonl"
W1_START, W1_END = "2026-01-05T00:00:00Z", "2026-01-12T00:00:00Z"
W2_START, W2_END = "2026-01-12T00:00:00Z", "2026-01-19T00:00:00Z"
BLANK_SHEET_COLUMNS = ("FINAL_ENGAGEMENT", "FINAL_MASTERY", "FINAL_KW_STATUS", "FINAL_KW_ITEMS",
                       "KW_OPERATIONS", "EVIDENCE_SUFFICIENCY", "NOTES", "ANNOTATOR_ID",
                       "REVIEWED_AT")


def ref(window_id, event_id):
    return {"window_id": window_id, "event_id": event_id}


def attempt(event_id, problem_id, moment, correct, chapter="ch:C_1:1"):
    return {"event_id": event_id, "source_event_key": f"user-problem.json#{event_id}",
            "event_time": moment, "problem_id": problem_id, "is_correct": correct,
            "attempts": 1, "score": 1.0,
            "concept_ids": [] if chapter is None else [chapter],
            "problem_metadata": {"content": "A task.", "location": "1", "title": "Homework"}}


def comment(event_id, moment, body=None):
    body = body or f"A distinct comment {event_id} that is long enough to count as substantive."
    return {"event_id": event_id, "source_event_key": f"translated_comment.json#{event_id}",
            "event_type": "comment", "event_time": moment, "text": body, "concept_ids": [],
            "character_count": len(body), "usable_text": True}


def statistics(texts, attempts):
    correct = sum(event["is_correct"] for event in attempts)
    return {"event_counts": {"comment": len(texts), "reply": 0,
                             "problem_attempt": len(attempts), "video_view": 0},
            "text_event_count": len(texts),
            "text_character_count": sum(event["character_count"] for event in texts),
            "problem_attempt_count": len(attempts), "correct_problem_attempt_count": correct,
            "unique_problem_count": len({event["problem_id"] for event in attempts}),
            "problem_accuracy": None if not attempts else correct / len(attempts),
            "video_view_event_count": 0, "video_segment_count": 0, "watched_seconds": 0.0,
            "text_active_days": len({event["event_time"][:10]
                                     for event in texts + attempts}),
            "all_event_active_days": len({event["event_time"][:10]
                                          for event in texts + attempts}),
            "usable_text_count": len(texts), "substantive_text_count": len(texts),
            "substantive_mean_characters": (sum(event["character_count"] for event in texts)
                                            / len(texts)) if texts else 0.0}


def window(sequence_id, update_index, texts, attempts, status="observed_nonempty"):
    start, end = (W1_START, W1_END) if update_index == 1 else (W2_START, W2_END)
    return {"schema_version": "phase2_dynamic_window_observation_v1",
            "sequence_id": sequence_id, "annotation_item": f"{sequence_id}_W{update_index}",
            "update_index": update_index, "learner_id": "U_1", "course_id": "C_1",
            "window_id": f"U_1__C_1__w00{update_index}", "window_start": start,
            "window_end": end, "as_of_time": end, "observation_status": status,
            "is_anchor": update_index == 1, "selection_direction": "forward_nonempty",
            "observed_evidence": {"text_events": texts, "problem_attempt_events": attempts,
                                  "video_view_events": []},
            "deterministic_statistics": statistics(texts, attempts),
            "source": {"record_sha256": "0" * 64, "source_files": [],
                       "event_count": len(texts) + len(attempts),
                       "duplicate_source_events_dropped": 0},
            "repeat_attempt_problem_ids": []}


def catalogue(as_of):
    items = [{"item_id": f"ch:C_1:{n}", "granularity": "chapter", "label_text": f"Chapter {n}",
              "definition": f"Chapter {n}.", "source_chapter_ids": [], "parent_item_ids": [],
              "aliases": [], "mapping_basis": "outline"} for n in (1, 2)]
    return {"schema_version": "concept_catalogue_v1", "catalogue_version": "test:C_1",
            "course_id": "C_1", "as_of_time": as_of, "items": items, "proposals": [],
            }


def default_windows():
    w1_texts = [comment("t1", "2026-01-05T09:00:00Z"), comment("t2", "2026-01-06T09:00:00Z"),
                comment("t3", "2026-01-07T09:00:00Z"), comment("t4", "2026-01-08T09:00:00Z"),
                comment("t5", "2026-01-09T09:00:00Z"), comment("t6", "2026-01-09T10:00:00Z")]
    w1_attempts = [
        attempt("p1", "Pm_1", "2026-01-05T09:30:00Z", 0),               # chapter 1, error
        attempt("p2", "Pm_2", "2026-01-06T09:30:00Z", 0),               # chapter 1, error
        attempt("p3", "Pm_3", "2026-01-07T09:30:00Z", 0, "ch:C_1:2"),   # chapter 2, single error
        attempt("p4", "Pm_4", "2026-01-08T09:30:00Z", 1),
        attempt("p5", "Pm_5", "2026-01-09T09:30:00Z", 1),
        attempt("p6", "Pm_6", "2026-01-09T10:30:00Z", 0, None),         # unmapped error
    ]
    w2_texts = [comment("t7", "2026-01-13T09:00:00Z")]
    w2_attempts = [attempt("p7", "Pm_7", "2026-01-13T09:30:00Z", 0, "ch:C_1:2"),
                   attempt("p8", "Pm_8", "2026-01-14T09:30:00Z", 1)]
    return [window("DY001", 1, w1_texts, w1_attempts), window("DY001", 2, w2_texts, w2_attempts)]


def write_sources(root, windows=None):
    windows = windows if windows is not None else default_windows()
    inputs, catalogues = Path(root) / "inputs", Path(root) / "catalogue"
    write_jsonl(inputs / "experimental_profile_inputs.jsonl", windows)
    write_jsonl(catalogues / "catalogue_snapshots.jsonl",
                [{"annotation_item": row["annotation_item"], "course_id": "C_1",
                  "catalogue": catalogue(row["as_of_time"])} for row in windows])
    return {"inputs_dir": inputs, "catalogue_dir": catalogues}


def build(root, windows=None, stage="w1", accepted_path=None):
    paths = write_sources(root, windows)
    output = Path(root) / f"annotation_{stage}"
    summary = build_annotation(output=output, stage=stage, accepted_path=accepted_path, **paths)
    slots = {row["annotation_item"]: row for row in read_jsonl(output / "reference_slots.jsonl")}
    packets = {row["annotation_item"]: row for row
               in read_jsonl(output / f"annotation_packets_{stage}.jsonl")}
    return summary, slots, packets, output


def accept(slot, items=()):
    """A fabricated human acceptance, used only to exercise the stage gate."""
    frozen = copy.deepcopy(slot)
    frozen.update(review_status="accepted", human_final={
        "labels": {
            "engagement": {"level": "low", "rationale": "Stub.",
                           "evidence_refs": [ref(slot["profile_scope"]["window_id"], "t1")]},
            "mastery": {"level": "insufficient_evidence",
                        "rationale": "Stub.", "evidence_refs": []},
            "knowledge_weakness": {
                "status": "identified" if items else "insufficient_evidence",
                "rationale": "Stub.", "evidence_refs": [], "examined_scope": None,
                "active_items": list(items)},
            "kw_update_records": []},
        "evidence_sufficiency": "partial", "notes": "Fabricated for the gate check."})
    frozen["annotation_metadata"] = {
        "provenance": "human_reviewed_two_week_annotation",
        "rubric_version": RUBRIC_VERSION, "reviewed_at": "2026-03-01T00:00:00Z"}
    return frozen


def active_item(item_id, refs):
    return {"item_id": item_id, "label_text": item_id, "granularity": "chapter",
            "source_chapter_ids": [item_id], "rationale": "Stub.",
            "support_refs": list(refs), "counter_evidence_refs": [],
            "last_supported_at": W1_START, "carried_without_new_evidence": False,
            "lineage": {"refined_from": [], "parent_item_ids": []}}


class Stage1Tests(unittest.TestCase):
    def test_a_chapter_needs_two_distinct_source_errors(self):
        first = default_windows()[0]
        candidates, singles, unmapped = stage1_weakness(first, catalogue(W1_END))
        self.assertEqual([row["item_id"] for row in candidates], ["ch:C_1:1"])
        self.assertEqual(len(candidates[0]["error_event_refs"]), 2)
        self.assertEqual([row["item_id"] for row in singles], ["ch:C_1:2", None])
        self.assertEqual(len(unmapped), 1)

    def test_an_unmapped_error_never_joins_a_shared_identity(self):
        first = default_windows()[0]
        first["observed_evidence"]["problem_attempt_events"].append(
            attempt("p9", "Pm_9", "2026-01-09T11:30:00Z", 0, None))
        candidates, singles, unmapped = stage1_weakness(first, catalogue(W1_END))
        self.assertEqual(len(unmapped), 2)
        self.assertNotIn(None, [row["item_id"] for row in candidates])
        self.assertEqual(sum(1 for row in singles if row["item_id"] is None), 2)
        for row in singles:
            self.assertEqual(len(row["error_event_refs"]), 1)

    def test_mastery_locks_below_five_problems_while_weakness_does_not(self):
        sparse = window("DY001", 1, [comment("t1", "2026-01-05T09:00:00Z")],
                        [attempt("p1", "Pm_1", "2026-01-05T09:30:00Z", 0),
                         attempt("p2", "Pm_2", "2026-01-06T09:30:00Z", 0)])
        self.assertEqual(stage1_mastery(sparse)["baseline_level"], "insufficient_evidence")
        candidates, _, _ = stage1_weakness(sparse, catalogue(W1_END))
        self.assertEqual([row["item_id"] for row in candidates], ["ch:C_1:1"])

    def test_an_empty_week_keeps_a_null_accuracy_and_no_candidate(self):
        empty = window("DY001", 2, [], [], status="observed_empty")
        mastery = stage1_mastery(empty)
        self.assertIsNone(mastery["problem_accuracy"])
        self.assertEqual(mastery["baseline_level"], "insufficient_evidence")
        self.assertEqual(stage1_weakness(empty, catalogue(W2_END)), ([], [], []))


class SlotTests(unittest.TestCase):
    def test_every_slot_is_pending_with_no_annotator_and_no_review_time(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, slots, _, _ = build(directory)
            self.assertEqual(summary["written_slots"], 2)
            self.assertEqual(summary["accepted_slots"], 0)
            self.assertEqual(summary["review_status"], {"pending_human_review": 2})
            for item, slot in slots.items():
                with self.subTest(slot=item):
                    self.assertEqual(validate_record(slot, "reference"), [])
                    self.assertEqual(check_reference(slot), [])
                    self.assertIsNone(slot["human_final"])
                    self.assertNotIn("annotator_id", slot["annotation_metadata"])
                    self.assertNotIn("annotator_role", slot["annotation_metadata"])
                    self.assertIsNone(slot["annotation_metadata"]["reviewed_at"])
                    self.assertEqual(slot["annotation_metadata"]["provenance"],
                                     "slot_not_yet_annotated")

    def test_a_coverage_gap_becomes_pending_source_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            windows = default_windows()
            windows[1]["observation_status"] = "coverage_unknown"
            summary, slots, _, _ = build(directory, windows=windows)
            self.assertEqual(slots["DY001_W2"]["review_status"], "pending_source_coverage")
            self.assertEqual(slots["DY001_W1"]["review_status"], "pending_human_review")
            self.assertEqual(summary["review_status"],
                             {"pending_human_review": 1, "pending_source_coverage": 1})

    def test_a_slot_cannot_claim_acceptance_without_a_human(self):
        with tempfile.TemporaryDirectory() as directory:
            _, slots, _, _ = build(directory)
            faked = copy.deepcopy(slots["DY001_W1"])
            faked["review_status"] = "accepted"
            self.assertTrue(validate_record(faked, "reference"))


class PacketTests(unittest.TestCase):
    def test_the_first_week_packet_carries_nothing_from_the_second(self):
        with tempfile.TemporaryDirectory() as directory:
            _, slots, packets, _ = build(directory)
            self.assertEqual(sorted(packets), ["DY001_W1"])
            serialised = json.dumps(packets["DY001_W1"])
            second = slots["DY001_W2"]
            self.assertNotIn(second["profile_scope"]["window_id"], serialised)
            self.assertNotIn("t7", serialised)
            self.assertNotIn("Pm_7", serialised)
            self.assertIsNone(packets["DY001_W1"]["history_ledger"])
            self.assertIsNone(packets["DY001_W1"]["stage1"]["previous_human_state"])

    def test_the_packet_prints_stage1_and_leaves_the_final_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, packets, _ = build(directory)
            packet = packets["DY001_W1"]
            self.assertEqual(packet["stage1"]["engagement_basis"]["A"], 5)
            self.assertEqual(packet["stage1"]["mastery_basis"]["unique_problem_count"], 6)
            self.assertEqual([row["item_id"] for row in packet["stage1"]["kw_chapter_candidates"]],
                             ["ch:C_1:1"])
            final = packet["final"]
            self.assertIsNone(final["engagement"]["level"])
            self.assertIsNone(final["mastery"]["level"])
            self.assertIsNone(final["knowledge_weakness"]["status"])
            self.assertEqual(final["knowledge_weakness"]["active_items"], [])
            self.assertEqual(final["kw_update_records"], [])
            self.assertIsNone(final["notes"])

    def test_two_packets_do_not_share_one_final_object(self):
        with tempfile.TemporaryDirectory() as directory:
            windows = default_windows() + [
                {**window("DY002", 1, [comment("t9", "2026-01-05T09:00:00Z")],
                          [attempt("p9", "Pm_9", "2026-01-05T09:30:00Z", 0)]),
                 "learner_id": "U_2"}]
            _, _, packets, _ = build(directory, windows=windows)
            first, second = packets["DY001_W1"], packets["DY002_W1"]
            first["final"]["notes"] = "typed by the annotator"
            self.assertIsNone(second["final"]["notes"])

    def test_the_review_sheet_leaves_every_final_column_blank(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, _, output = build(directory)
            text = (output / "review_sheet_w1.tsv").read_text(encoding="utf-8")
            rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
            self.assertEqual(list(rows[0]), list(SHEET_COLUMNS))
            for column in BLANK_SHEET_COLUMNS:
                with self.subTest(column=column):
                    self.assertEqual({row[column] for row in rows}, {""})
            self.assertEqual(rows[0]["STAGE1_KW_CANDIDATES"], "ch:C_1:1")
            self.assertEqual(rows[0]["UNMAPPED_ERRORS"], "1")

    def test_no_model_output_or_historical_gold_is_reachable_from_a_packet(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, packets, _ = build(directory)

            def keys(value):
                if isinstance(value, dict):
                    return set(value) | {k for item in value.values() for k in keys(item)}
                if isinstance(value, list):
                    return {k for item in value for k in keys(item)}
                return set()

            found = keys(packets)
            for field in ("clean_profile", "attacked_profile", "set_role", "selection_score",
                          "previous_profile", "update_mode", "terminal_status"):
                with self.subTest(field=field):
                    self.assertNotIn(field, found)


class StageGateTests(unittest.TestCase):
    def test_the_second_week_stays_closed_while_the_first_is_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            _, slots, _, _ = build(directory)
            gate = stage_two_gate(list(slots.values()))
            self.assertFalse(gate["open"])
            self.assertEqual(gate["pending_w1"], ["DY001_W1"])
            with self.assertRaisesRegex(ValueError, "Stage two stays closed"):
                build(directory + "/again", stage="w2")

    def test_a_permanently_blocked_first_week_does_not_hold_the_gate_shut(self):
        windows = default_windows()
        windows[0]["observation_status"] = "coverage_unknown"
        with tempfile.TemporaryDirectory() as directory:
            _, slots, _, _ = build(directory, windows=windows)
            gate = stage_two_gate(list(slots.values()))
            self.assertTrue(gate["open"])
            self.assertEqual(gate["permanently_blocked_w1"], ["DY001_W1"])

    def test_the_second_week_opens_with_the_ledger_the_singletons_and_the_frozen_state(self):
        with tempfile.TemporaryDirectory() as directory:
            _, slots, _, _ = build(directory)
            frozen = accept(slots["DY001_W1"],
                            [active_item("ch:C_1:1", [ref("U_1__C_1__w001", "p1")])])
            accepted_path = Path(directory) / "accepted_w1.jsonl"
            write_jsonl(accepted_path, [frozen])
            summary, staged, packets, _ = build(directory, stage="w2",
                                                accepted_path=accepted_path)
            self.assertTrue(summary["stage_two_gate"]["open"])
            # The gate opened from the frozen reference; the staging ledger stays pending so
            # acceptance has exactly one home.
            self.assertEqual(summary["accepted_slots"], 0)
            self.assertEqual(staged["DY001_W1"]["review_status"], "pending_human_review")
            self.assertEqual(sorted(packets), ["DY001_W2"])
            packet = packets["DY001_W2"]
            self.assertEqual(packet["history_ledger"]["window_id"], "U_1__C_1__w001")
            self.assertEqual(len(packet["history_ledger"]["observed_evidence"]
                                 ["problem_attempt_events"]), 6)
            singles = packet["stage1"]["history_singleton_errors"]
            self.assertEqual([row["item_id"] for row in singles], ["ch:C_1:2", None])
            self.assertEqual(packet["stage1"]["previous_human_state"]["active_item_ids"],
                             ["ch:C_1:1"])
            self.assertIsNone(packet["final"]["knowledge_weakness"]["status"])

    def test_the_cross_week_single_error_stays_visible_in_the_second_week(self):
        with tempfile.TemporaryDirectory() as directory:
            _, slots, _, _ = build(directory)
            accepted_path = Path(directory) / "accepted_w1.jsonl"
            write_jsonl(accepted_path, [accept(slots["DY001_W1"])])
            _, _, packets, _ = build(directory, stage="w2", accepted_path=accepted_path)
            singles = packets["DY001_W2"]["stage1"]["history_singleton_errors"]
            chapter_two = next(row for row in singles if row["item_id"] == "ch:C_1:2")
            self.assertEqual(chapter_two["error_event_refs"],
                             [ref("U_1__C_1__w001", "p3")])
            candidates = packets["DY001_W2"]["stage1"]["kw_chapter_candidates"]
            self.assertEqual(candidates, [], "one W2 error alone is not a candidate")

    def test_an_accepted_slot_for_another_window_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            _, slots, _, _ = build(directory)
            frozen = accept(slots["DY001_W1"])
            frozen["profile_scope"]["window_id"] = "U_9__C_9__w001"
            accepted_path = Path(directory) / "accepted_w1.jsonl"
            write_jsonl(accepted_path, [frozen])
            with self.assertRaisesRegex(ValueError, "does not describe the built window"):
                build(directory + "/mismatch", stage="w2", accepted_path=accepted_path)


class FrozenArtefactTests(unittest.TestCase):
    """The frozen annotation material for the active two-week cohort."""

    def setUp(self):
        if not (FROZEN / "annotation_packets_w1.jsonl").is_file():
            self.skipTest("Ticket 26 annotation material has not been built")
        self.manifest = read_json(FROZEN / "manifest.json")
        self.slots = {row["annotation_item"]: row for row
                      in read_jsonl(FROZEN / "reference_slots.jsonl")}
        self.packets = {row["annotation_item"]: row for row
                        in read_jsonl(FROZEN / "annotation_packets_w1.jsonl")}

    def test_all_slots_are_traceable_and_the_ledger_is_not_a_second_gold(self):
        """Acceptance lives in the frozen reference; this staging ledger never duplicates it."""
        total = self.manifest["planned_slots"]
        self.assertGreater(total, 0)
        self.assertEqual(len(self.slots), total)
        self.assertEqual(self.manifest["written_slots"], total)
        self.assertEqual(self.manifest["accepted_slots"], 0)
        self.assertEqual(self.manifest["review_status"], {"pending_human_review": total})
        self.assertEqual(self.manifest["rubric_version"], RUBRIC_VERSION)
        for item, slot in self.slots.items():
            with self.subTest(slot=item):
                self.assertEqual(validate_record(slot, "reference"), [])
                self.assertIsNone(slot["human_final"])
                self.assertIsNone(slot["annotation_metadata"]["reviewed_at"])
                self.assertNotIn("annotator_id", slot["annotation_metadata"])

    def test_an_accepted_reference_records_review_provenance_and_final_labels(self):
        """The frozen gold is the only place acceptance may live, and it must record review metadata."""
        if not GOLD.is_file():
            self.skipTest("the frozen reference has not been written")
        for row in read_jsonl(GOLD):
            if row.get("review_status") != "accepted":
                continue
            metadata = row["annotation_metadata"]
            with self.subTest(slot=row["annotation_item"]):
                self.assertEqual(validate_record(row, "reference"), [])
                self.assertEqual(row["schema_version"], "human_dynamic_reference")
                self.assertIn(metadata["provenance"],
                              ("human_reviewed_two_week_annotation",
                               "human_adjudicated_two_week_annotation"))
                self.assertIsNotNone(metadata["reviewed_at"])
                self.assertIsNotNone(row["human_final"])
                self.assertNotIn("annotator_id", metadata)
                self.assertNotIn("annotator_role", metadata)

    def test_the_second_week_is_staged_only_behind_a_frozen_first_week(self):
        self.assertEqual(len(self.packets) * 2, len(self.slots))
        gate = read_json(FROZEN / "stage_two_gate.json")
        second = FROZEN / "annotation_packets_w2.jsonl"
        self.assertEqual(gate["open"], second.exists(),
                         "second-week material exists exactly when the gate is open")
        if not gate["open"]:
            self.assertTrue(gate["pending_w1"])
            return
        self.assertEqual(gate["pending_w1"], [])
        packets = read_jsonl(second)
        self.assertEqual(len(packets) * 2, len(self.slots))
        for packet in packets:
            with self.subTest(packet=packet["annotation_item"]):
                self.assertIsNotNone(packet["history_ledger"])
                self.assertIsNotNone(packet["stage1"]["previous_human_state"])
                self.assertIsNone(packet["final"]["knowledge_weakness"]["status"])

    def test_no_committed_first_week_packet_mentions_its_own_second_week(self):
        for item, packet in self.packets.items():
            second = self.slots[f"{packet['sequence_id']}_W2"]["profile_scope"]
            serialised = json.dumps(packet, ensure_ascii=False)
            with self.subTest(packet=item):
                self.assertNotIn(second["window_id"], serialised)
                self.assertNotIn(second["as_of_time"], serialised)
                self.assertIsNone(packet["history_ledger"])
                self.assertIsNone(packet["stage1"]["previous_human_state"])

    def test_the_first_week_prints_no_history_singleton(self):
        for item, slot in self.slots.items():
            if slot["update_index"] == 1:
                with self.subTest(slot=item):
                    self.assertEqual(slot["stage1_baseline"]["history_singleton_errors"], [])

    def test_the_committed_review_sheet_has_no_prefilled_judgement(self):
        text = (FROZEN / "review_sheet_w1.tsv").read_text(encoding="utf-8")
        rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
        self.assertEqual(len(rows) * 2, len(self.slots))
        for column in BLANK_SHEET_COLUMNS:
            with self.subTest(column=column):
                self.assertEqual({row[column] for row in rows}, {""})

    def test_the_guideline_and_rubric_are_shipped(self):
        for name in ("README.md", "RUBRIC.md"):
            with self.subTest(document=name):
                text = (PACKAGE / name).read_text(encoding="utf-8")
                self.assertGreater(len(text), 2000)
        rubric = (PACKAGE / "RUBRIC.md").read_text(encoding="utf-8")
        for topic in ("Chapter-level fallback", "Cross-week, same concept",
                      "Cross-week, same chapter only", "Unmapped", "No new evidence",
                      "Scattered errors are not carelessness"):
            with self.subTest(example=topic):
                self.assertIn(topic, rubric)


if __name__ == "__main__":
    unittest.main()
