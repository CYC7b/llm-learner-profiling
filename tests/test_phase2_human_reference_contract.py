"""Human reference contract and evaluator-only projection alongside the model output contract."""
import copy
import tempfile
import unittest

from learner_profiling import dynamic_fixtures as fixtures
from learner_profiling.dynamic_contracts import validate_record
from learner_profiling.dynamic_evaluation import reference_semantic_errors
from learner_profiling.gold_freeze import accept_judgements, agreement, freeze_gold
from tests.test_phase2_annotation import build, ref
from tests.test_phase2_gold_freeze import judgement_from, observations


def reference_judgement(slot, **extra):
    return judgement_from(slot, **extra)


class HumanReferenceContractTests(unittest.TestCase):
    def test_acceptance_uses_unified_human_reference_schema(self):
        with tempfile.TemporaryDirectory() as root:
            _, slots, _, _ = build(root)
            slot = slots["DY001_W1"]
            payload = reference_judgement(slot)
            updated = accept_judgements(list(slots.values()), [payload], observations(root))
            accepted = next(r for r in updated if r["annotation_item"] == "DY001_W1")
            self.assertEqual(accepted["schema_version"], "human_dynamic_reference")
            self.assertNotIn("annotator_id", accepted["annotation_metadata"])
            self.assertNotIn("annotator_role", accepted["annotation_metadata"])
            self.assertEqual(validate_record(accepted, "reference"), [])
            self.assertNotIn("confidence", accepted["human_final"]["labels"]["engagement"])
            forged = copy.deepcopy(accepted)
            # Acceptance is carried by the filled final columns, which the schema requires.
            forged["human_final"] = None
            self.assertTrue(validate_record(forged, "reference"))

    def test_human_reference_preserves_semantics_and_model_contract(self):
        legal = fixtures.build_legal()
        reference = copy.deepcopy(legal["reference_w1_accepted"])
        self.assertEqual(reference["schema_version"], "human_dynamic_reference")
        labels = reference["human_final"]["labels"]
        for attribute in ("engagement", "mastery"):
            self.assertNotIn("confidence", labels[attribute])
        for item in labels["knowledge_weakness"]["active_items"]:
            self.assertNotIn("confidence", item)
        self.assertEqual(validate_record(reference, "reference"), [])
        request = legal[fixtures.REQUEST_OF["reference_w1_accepted"]]
        self.assertEqual(reference_semantic_errors(reference, request), [])
        with_confidence = copy.deepcopy(reference)
        with_confidence["human_final"]["labels"]["engagement"]["confidence"] = None
        self.assertTrue(validate_record(with_confidence, "reference"))
        invalid = copy.deepcopy(reference)
        invalid["human_final"]["labels"]["engagement"]["evidence_refs"][0]["event_id"] = "missing-event"
        self.assertTrue(reference_semantic_errors(invalid, request))
        model = copy.deepcopy(legal["profile_w1"])
        model["engagement"]["confidence"] = None
        self.assertTrue(validate_record(model, "output"))
        model_missing = copy.deepcopy(legal["profile_w1"])
        model_missing["engagement"].pop("confidence")
        self.assertTrue(validate_record(model_missing, "output"))

    def test_freeze_derives_size_and_reports_descriptive_agreement(self):
        with tempfile.TemporaryDirectory() as root:
            _, slots, _, _ = build(root)
            w1 = reference_judgement(slots["DY001_W1"])
            w2 = reference_judgement(slots["DY001_W2"])
            w2["labels"]["engagement"]["evidence_refs"] = [ref("U_1__C_1__w002", "t7")]
            w2["labels"]["mastery"]["evidence_refs"] = []
            w2["labels"]["knowledge_weakness"]["evidence_refs"] = []
            w2["labels"]["knowledge_weakness"]["active_items"] = []
            w2["labels"]["knowledge_weakness"]["status"] = "insufficient_evidence"
            accepted = accept_judgements(list(slots.values()), [w2, w1], observations(root))
            manifest = freeze_gold(accepted, observations(root))
            self.assertEqual(manifest["planned_slots"], 2)
            self.assertEqual(manifest["planned_sequences"], 1)
            self.assertEqual(manifest["annotator_identities_omitted_slots"], 2)
            report = agreement(accepted, accepted, ["DY001"])
            self.assertIsNone(report["intra_annotator"])
            self.assertFalse(report["called_inter_rater_reliability"])
            self.assertFalse(report["annotator_identities_recorded"])
            self.assertEqual(report["engagement_agreement"], 1)
            named = copy.deepcopy(accepted)
            named[0]["annotation_metadata"]["annotator_id"] = "Reviewer A"
            self.assertFalse(agreement(named, accepted, ["DY001"])["called_inter_rater_reliability"])


if __name__ == "__main__":
    unittest.main()
