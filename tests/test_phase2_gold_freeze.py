"""Ticket 27: human acceptance, reliability sample and gold freeze gates."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from learner_profiling.gold_freeze import (
    RELIABILITY_N, RELIABILITY_SEED, accept_judgements, agreement, apply_judgement,
    freeze_gold, reliability_sequences, status_report, write_accepted, write_freeze,
    write_status,
)
from learner_profiling.io import read_json, read_jsonl, write_jsonl
from tests.test_phase2_annotation import (
    FROZEN, accept, active_item, build, default_windows, ref, write_sources,
)


def judgement_from(slot, **extra):
    frozen = accept(slot)
    payload = {
        "annotation_item": slot["annotation_item"],
        "reviewed_at": "2026-09-26T12:00:00Z",
        "labels": frozen["human_final"]["labels"],
        "evidence_sufficiency": "sufficient",
        "notes": "Item reviewed from the packet evidence.",
        "rubric_version": frozen["annotation_metadata"]["rubric_version"],
    }
    payload.update(extra)
    return payload


def observations(root):
    catalogues = {r["annotation_item"]: r["catalogue"] for r in
                  read_jsonl(Path(root) / "catalogue" / "catalogue_snapshots.jsonl")}
    return [{**r, "concept_catalogue": catalogues[r["annotation_item"]]} for r in
            read_jsonl(Path(root) / "inputs" / "experimental_profile_inputs.jsonl")]


class SampleTests(unittest.TestCase):
    def test_fixed_seed_twenty_sequences(self):
        ids = [f"DY{i:03d}" for i in range(1, 101)]
        sample = reliability_sequences(ids)
        self.assertEqual(len(sample), RELIABILITY_N)
        self.assertEqual(len(set(sample)), RELIABILITY_N)
        self.assertEqual(sample, reliability_sequences(ids))
        self.assertEqual(sample, reliability_sequences(list(reversed(ids))))
        self.assertTrue(all(item.startswith("DY") for item in sample))
        self.assertEqual(RELIABILITY_SEED, 20260911)


class AcceptTests(unittest.TestCase):
    def test_human_judgement_accepts_and_opens_nothing_for_w2_until_all_w1_done(self):
        with tempfile.TemporaryDirectory() as root:
            summary, slots, _packets, _output = build(root)
            item = "DY001_W1"
            updated = accept_judgements(
                list(slots.values()), [judgement_from(slots[item])], observations(root))
            accepted = {row["annotation_item"]: row for row in updated if row["review_status"] == "accepted"}
            self.assertEqual(set(accepted), {item})
            self.assertEqual(accepted[item]["schema_version"], "human_dynamic_reference")
            self.assertNotIn("annotator_id", accepted[item]["annotation_metadata"])
            self.assertNotIn("annotator_role", accepted[item]["annotation_metadata"])
            self.assertEqual(accepted[item]["annotation_metadata"]["provenance"],
                             "human_reviewed_two_week_annotation")
            self.assertIsNotNone(accepted[item]["human_final"])
        with tempfile.TemporaryDirectory() as root:
            _summary, slots, _packets, _output = build(root)
            with self.assertRaisesRegex(ValueError, "W2 cannot be accepted before frozen W1"):
                accept_judgements(list(slots.values()), [judgement_from(slots["DY001_W2"])],
                                  observations(root))

    def test_labels_without_review_time_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            _summary, slots, _packets, _output = build(root)
            payload = judgement_from(slots["DY001_W1"], reviewed_at="")
            with self.assertRaisesRegex(ValueError, "reviewed_at"):
                apply_judgement(slots["DY001_W1"], payload, {})

    def test_a_mechanical_baseline_alone_is_not_an_acceptance(self):
        with tempfile.TemporaryDirectory() as root:
            _summary, slots, _packets, _output = build(root)
            payload = judgement_from(slots["DY001_W1"])
            payload.pop("labels")
            with self.assertRaisesRegex(ValueError, "a mechanical baseline is not an acceptance"):
                apply_judgement(slots["DY001_W1"], payload, {})

    def test_old_gold_and_incompatible_provenance_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            _summary, slots, _packets, _output = build(root)
            slot = slots["DY001_W1"]
            with self.assertRaisesRegex(ValueError, "old single-window"):
                apply_judgement(slot, judgement_from(slot, annotation_item="HR001"), {})
            with self.assertRaisesRegex(ValueError, "provenance"):
                apply_judgement(slot, judgement_from(slot, provenance="stage1_rule_baseline"), {})

    def test_reviewed_judgement_accepts_source_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            _, slots, _, _ = build(root)
            item = "DY001_W1"
            payload = judgement_from(
                slots[item],
                provenance="pending_human_review",
                condition_id="dynamic_llm", update_mode="state_inheritance",
                previous_profile={"source": "test_fixture"})
            updated = accept_judgements(
                list(slots.values()), [payload], observations(root))
            accepted = next(row for row in updated if row["annotation_item"] == item)
            self.assertEqual(accepted["schema_version"], "human_dynamic_reference")
            self.assertEqual(accepted["review_status"], "accepted")
            self.assertNotIn("annotator_id", accepted["annotation_metadata"])
            self.assertNotIn("annotator_role", accepted["annotation_metadata"])
            self.assertEqual(accepted["human_final"]["labels"], payload["labels"])

    def test_coverage_gap_cannot_be_gold(self):
        with tempfile.TemporaryDirectory() as root:
            windows = default_windows()
            windows[1]["observation_status"] = "coverage_unknown"
            _summary, slots, _packets, _output = build(root, windows)
            slot = slots["DY001_W2"]
            self.assertEqual(slot["review_status"], "pending_source_coverage")
            with self.assertRaisesRegex(ValueError, "coverage gap"):
                apply_judgement(slot, judgement_from(slot), {})

    def test_accepted_w1_is_not_replaced_except_by_adjudicator(self):
        with tempfile.TemporaryDirectory() as root:
            _summary, slots, _packets, _output = build(root)
            first = accept_judgements(
                list(slots.values()), [judgement_from(slots["DY001_W1"])], observations(root))
            again = judgement_from(slots["DY001_W1"], notes="A second look.")
            with self.assertRaisesRegex(ValueError, "already accepted"):
                accept_judgements(first, [again], observations(root))
            again["adjudicated"] = True
            updated = accept_judgements(first, [again], observations(root))
            accepted = next(row for row in updated if row["annotation_item"] == "DY001_W1")
            self.assertNotIn("annotator_role", accepted["annotation_metadata"])
            self.assertEqual(accepted["annotation_metadata"]["provenance"],
                             "human_adjudicated_two_week_annotation")


class FreezeTests(unittest.TestCase):
    def test_incomplete_set_does_not_freeze(self):
        with tempfile.TemporaryDirectory() as root:
            _summary, slots, _packets, _output = build(root)
            with self.assertRaisesRegex(ValueError, "pending_human_review"):
                freeze_gold(list(slots.values()), observations(root), disclose_single_annotator=True)

    def test_single_annotator_freeze_requires_complete_slots(self):
        with tempfile.TemporaryDirectory() as root:
            _summary, slots, _packets, output = build(root)
            w1 = slots["DY001_W1"]
            updated = accept_judgements(list(slots.values()), [judgement_from(w1)], observations(root))
            # The other W1 in this fixture? only DY001. W2 still pending.
            with self.assertRaisesRegex(ValueError, "pending_human_review"):
                freeze_gold(updated, observations(root))

    def test_reliability_discloses_intra_annotator(self):
        with tempfile.TemporaryDirectory() as root:
            _summary, slots, _packets, _output = build(root)
            w1 = accept_judgements(list(slots.values()), [judgement_from(slots["DY001_W1"])],
                                   observations(root))
            primary = [row for row in w1 if row["annotation_item"] == "DY001_W1"]
            secondary = copy.deepcopy(primary)
            secondary[0]["human_final"]["labels"]["engagement"]["level"] = "moderate"
            report = agreement(primary, secondary, ["DY001"])
            self.assertIsNone(report["intra_annotator"])
            self.assertFalse(report["called_inter_rater_reliability"])
            self.assertFalse(report["annotator_identities_recorded"])
            self.assertEqual(report["engagement_agreement"], 0.0)
            self.assertEqual(report["mastery_agreement"], 1.0)
            self.assertIsNone(report["stage2_move_quota"])

    def test_freeze_after_full_accept_writes_gold_and_keeps_w1_blind(self):
        with tempfile.TemporaryDirectory() as root:
            _summary, slots, _packets, _output = build(root)
            w1_item, w2_item = "DY001_W1", "DY001_W2"
            w1_slots = accept_judgements(
                list(slots.values()), [judgement_from(slots[w1_item])], observations(root))
            w2_payload = judgement_from(slots[w2_item])
            w2_payload["labels"]["engagement"]["evidence_refs"] = [ref("U_1__C_1__w002", "t7")]
            w2_payload["labels"]["mastery"]["evidence_refs"] = []
            w2_payload["labels"]["knowledge_weakness"]["evidence_refs"] = []
            w2_payload["labels"]["knowledge_weakness"]["active_items"] = []
            w2_payload["labels"]["knowledge_weakness"]["status"] = "insufficient_evidence"
            updated = accept_judgements(w1_slots, [w2_payload], observations(root))
            gold_dir = Path(root) / "gold"
            manifest = write_freeze(updated, observations(root), gold_dir,
                                    disclose_single_annotator=True)
            self.assertTrue(manifest["gold_frozen"])
            self.assertFalse(manifest["old_single_window_gold_copied"])
            self.assertFalse(manifest["script_signed"])
            gold = read_jsonl(gold_dir / "human_annotated_reference_set.jsonl")
            self.assertEqual({row["annotation_item"] for row in gold}, {w1_item, w2_item})
            w1 = next(row for row in gold if row["update_index"] == 1)
            w2 = next(row for row in gold if row["update_index"] == 2)
            self.assertEqual(w2["stage1_baseline"]["previous_human_state"]["annotation_item"], w1_item)
