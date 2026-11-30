"""Behavioural regressions for the six pre-GPU review findings."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft202012Validator
from referencing import Registry

from learner_profiling import dynamic_fixtures as fixtures
from learner_profiling.dynamic_cases import build_cases
from learner_profiling.dynamic_contracts import (check_reference, decoding_schema, load_validator,
                                                validate_record)
from learner_profiling.dynamic_evaluation import profile_errors, semantics
from learner_profiling.dynamic_metrics import self_consistent
from learner_profiling.dynamic_offline import check_assets
from learner_profiling.dynamic_synthetic import evaluate_case, evaluate_timepoint, load_cases
from learner_profiling.io import ROOT, read_json, read_jsonl, write_json, write_jsonl
from tests.test_phase2_dynamic_synthetic import ideal_profile, ideal_profiles


def error_codes(errors):
    return {e["code"] for e in errors}


class DecodingBundleTests(unittest.TestCase):
    def test_projected_schema_resolves_without_any_external_registry(self):
        profile = copy.deepcopy(fixtures.PROFILE_W1)
        validator = Draft202012Validator(decoding_schema("output", ["uniqueItems"]), registry=Registry())
        validator.validate(profile)
        # Both a shared event-ref definition and a nested concept-ID definition must
        # remain constraints, not become arbitrary JSON after bundling.
        for damage in (
            lambda p: p["engagement"].update(evidence_refs=[{"window_id": "x"}]),
            lambda p: p["knowledge_weakness"]["active_items"][0].update(item_id="invented"),
            lambda p: p["profile_scope"].update(update_index="two"),
        ):
            changed = copy.deepcopy(profile)
            damage(changed)
            self.assertFalse(validator.is_valid(changed))

    def test_every_reachable_ref_in_every_contract_is_local_and_resolvable(self):
        def walk(node, root):
            if isinstance(node, dict):
                if "$ref" in node:
                    reference = node["$ref"]
                    self.assertTrue(reference == "#" or reference.startswith("#/"), reference)
                    target = root
                    for segment in reference[2:].split("/") if reference != "#" else []:
                        target = target[segment.replace("~1", "/").replace("~0", "~")]
                for value in node.values():
                    walk(value, root)
            elif isinstance(node, list):
                for value in node:
                    walk(value, root)
        for contract in ("output", "input", "reference", "run", "catalogue", "availability"):
            with self.subTest(contract=contract):
                schema = decoding_schema(contract, [])
                Draft202012Validator.check_schema(schema)
                walk(schema, schema)

    def test_full_schema_and_registry_are_not_mutated_by_projection(self):
        before = copy.deepcopy(load_validator("output").schema)
        projected = decoding_schema("output", ["uniqueItems"])
        projected["properties"].clear()
        self.assertEqual(load_validator("output").schema, before)
        duplicate = copy.deepcopy(fixtures.PROFILE_W1)
        refs = duplicate["engagement"]["evidence_refs"]
        refs.append(copy.deepcopy(refs[0]))
        self.assertTrue(validate_record(duplicate, "output"))


class SharedValidationTests(unittest.TestCase):
    def test_correct_answer_in_prior_support_can_be_an_inference_correction(self):
        case = next(c for c in build_cases() if c["case_id"] == "SYN_PRIOR_INFERENCE_CORRECTION")
        point = case["timepoints"][1]
        prior = point["request"]["previous_profile"]["profile"]
        self.assertEqual(profile_errors(prior, case["timepoints"][0]["request"]), [])
        profile = ideal_profile(point)
        self.assertTrue(evaluate_timepoint(point, profile)["passed"])
        checked = semantics(profile, point["request"])
        self.assertTrue(checked["semantic_ok"]["knowledge_weakness"])
        self.assertTrue(any(a.get("operation") == "prior_inference_correction"
                            for a in checked["human_audit_required"]))

    def test_all_adjudicated_ideal_outputs_pass_both_validation_paths(self):
        for case in load_cases():
            for point in case["timepoints"]:
                with self.subTest(case=case["case_id"], step=point["update_index"]):
                    profile = ideal_profile(point)
                    self.assertEqual(profile_errors(profile, point["request"]), [])
                    self.assertTrue(evaluate_timepoint(point, profile)["passed"])

    def test_synthetic_gate_rejects_missing_lineage_just_like_runtime(self):
        point = build_cases()[0]["timepoints"][0]
        profile = ideal_profile(point)
        profile["knowledge_weakness"]["active_items"][0]["lineage"]["parent_item_ids"] = []
        expected = profile_errors(profile, point["request"])
        self.assertIn("lineage_parents_mismatch", error_codes(expected))
        result = evaluate_timepoint(point, profile)
        self.assertFalse(result["passed"])
        self.assertEqual(result["structural_errors"], expected)

    def test_malformed_outputs_are_failed_timepoints_not_exceptions(self):
        case = next(c for c in build_cases() if len(c["timepoints"]) == 2)
        for malformed in ({}, [], 42, "wrong", {"schema_version": "learner_profile_v4"}):
            with self.subTest(malformed=malformed):
                profiles = ideal_profiles(case)
                profiles[case["timepoints"][0]["request"]["annotation_item"]] = malformed
                result = evaluate_case(case, profiles)
                self.assertFalse(result["passed"])
                first, second = result["timepoints"]
                self.assertFalse(first["structural_ok"])
                self.assertIsNone(first["predicted"])
                self.assertEqual(error_codes(first["structural_errors"]), {"schema_failure"})
                self.assertTrue(second["passed"])


class GoldContractTests(unittest.TestCase):
    def setUp(self):
        self.reference = copy.deepcopy(fixtures.build_references()["reference_w1_accepted"])
        self.request = copy.deepcopy(fixtures.build_requests()["request_w1"])

    def test_gold_rejects_the_same_catalogue_and_lineage_faults_as_predictions(self):
        for damage, code in (
            (lambda p: p["knowledge_weakness"]["active_items"][0]["lineage"].update(parent_item_ids=[]),
             "lineage_parents_mismatch"),
            (lambda p: p["knowledge_weakness"]["active_items"][0].update(item_id="cn:C_1:missing"),
             "unknown_catalogue_item_id"),
            (lambda p: p["knowledge_weakness"].update(evidence_refs=[{"window_id": fixtures.W2_ID, "event_id": "p21"}]),
             "ref_window_not_visible"),
        ):
            reference = copy.deepcopy(self.reference)
            damage(reference["human_final"]["labels"])
            self.assertIn(code, error_codes(check_reference(reference, self.request)))

    def test_w2_validation_uses_gold_g1_not_a_supplied_model_state(self):
        g2 = copy.deepcopy(self.reference)
        profile = copy.deepcopy(fixtures.PROFILE_W2)
        g2.update(update_index=2, annotation_item="DY001_W2", profile_scope=profile["profile_scope"])
        g2["human_final"]["labels"] = fixtures._human_labels(
            {f: profile[f] for f in ("engagement", "mastery", "knowledge_weakness", "kw_update_records")})
        request = copy.deepcopy(fixtures.build_requests()["request_w2"])
        request["previous_profile"]["profile"]["knowledge_weakness"]["active_items"] = []
        self.assertEqual(check_reference(g2, request, self.reference), [])
        self.assertIn("gold_previous_reference_missing", error_codes(check_reference(g2, request)))

class OperationConsistencyTests(unittest.TestCase):
    def consistent(self, before, after, operations):
        return self_consistent({"pred_labels": before}, {"pred_labels": after, "pred_operations": operations})

    def op(self, kind, sources=(), targets=()):
        return {"operation": kind, "source_item_ids": list(sources), "target_item_ids": list(targets)}

    def test_existing_item_cannot_be_added_and_nonexistent_item_cannot_be_removed(self):
        self.assertEqual(self.consistent(["a"], ["a"], [self.op("added", targets=["a"])]), 0)
        for kind in ("resolved", "prior_inference_correction"):
            self.assertEqual(self.consistent([], [], [self.op(kind, ["b"])]), 0)

    def test_missing_sources_duplicate_or_conflicting_operations_fail(self):
        invalid = [
            ([], ["b"], [self.op("refined", ["a"], ["b"])]),
            (["a"], ["a"], [self.op("persisted", ["a"], ["a"])] * 2),
            (["a"], ["b"], [self.op("resolved", ["a"]), self.op("refined", ["a"], ["b"])]),
            (["a"], ["b"], [self.op("persisted", ["a"], ["b"])]),
            (["a"], [], []),
        ]
        for before, after, operations in invalid:
            self.assertEqual(self.consistent(before, after, operations), 0)

    def test_valid_add_persist_refine_residual_resolve_and_correction(self):
        valid = [
            ([], [], []),
            ([], ["a"], [self.op("added", targets=["a"])]),
            (["a"], ["a"], [self.op("persisted", ["a"], ["a"])]),
            (["a"], ["b"], [self.op("refined", ["a"], ["b"])]),
            (["a"], ["a", "b"], [self.op("refined", ["a"], ["b"]), self.op("persisted", ["a"], ["a"])]),
            (["a"], [], [self.op("resolved", ["a"])]),
            (["a"], [], [self.op("prior_inference_correction", ["a"])]),
        ]
        for before, after, operations in valid:
            self.assertEqual(self.consistent(before, after, operations), 1)
