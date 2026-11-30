"""Ticket 30: temporal semantics, lineage and evaluation pairing.

The semantic tests drive the synthetic course `C_1`, whose frozen catalogue actually has
concepts beneath chapters, so a chapter-to-concept refinement is expressible. The pairing
tests drive the real frozen templates, gold and runner output, so what is asserted is the
join the experiment will actually perform.
"""
import copy
import shutil
import tempfile
import unittest
from pathlib import Path

from learner_profiling import dynamic_evaluation as evaluation
from learner_profiling import dynamic_fixtures as fixtures
from learner_profiling import dynamic_runner as runner
from learner_profiling.dynamic_offline import offline_profile
from learner_profiling.dynamic_contracts import check_profile, validate_record
from learner_profiling.evaluation import FIELDS
from learner_profiling.io import ROOT, encode, loads, read_jsonl

TEMPLATES = ROOT / "data/mooccubex_gold100_2w_v1/inputs/profiler_request_templates.jsonl"
GOLD = ROOT / "data/mooccubex_gold100_2w_v1/accepted_reference.jsonl"
CONFIG = {"max_tokens": 4096, "max_model_len": 200000, "temperature": 0}
CH2, CH3 = fixtures.CH2, fixtures.CH3
LIMIT, SERIES, SYMBOLIC = fixtures.LIMIT, fixtures.SERIES, fixtures.SYMBOLIC
W1_ID, W2_ID = fixtures.W1_ID, fixtures.W2_ID


def codes(checked):
    reasons = checked["global_reasons"] + [r for group in checked["semantic_reasons"].values() for r in group]
    return {reason["code"] for reason in reasons}


def paths(checked, code):
    reasons = checked["global_reasons"] + [r for group in checked["semantic_reasons"].values() for r in group]
    return [reason["path"] for reason in reasons if reason["code"] == code]


def backstop(profile, request):
    """The semantic codes the two checkers produce when the schema gate is not consulted.

    `semantics()` is schema-first, as spec 10 requires: a fault that is already a schema
    failure never reaches the semantic layer. Some catalogue faults are structurally
    impossible to express, so this is how the backstop behind them is asserted.
    """
    return {error["code"] for error in
            check_profile(profile, request) + evaluation.lineage_errors(profile, request)}


class Backend:
    def count_tokens(self, messages):
        return max(1, len(encode(messages)) // 4)

    def generate(self, messages, window_id, config):
        text = encode(offline_profile(loads(messages[-1]["content"])))
        return {"text": text, "raw_text": text, "reasoning": None, "finish_reason": "stop"}


class SemanticsTest(unittest.TestCase):
    """Per-attribute reference scope, catalogue identity, lineage and operation agreement."""

    @classmethod
    def setUpClass(cls):
        cls.requests = fixtures.build_requests()
        cls.profiles = fixtures.build_profiles()

    def pair(self, name="w2"):
        return (copy.deepcopy(self.profiles[f"profile_{name}"]),
                copy.deepcopy(self.requests[f"request_{name}"]))

    def damaged(self, damage, name="w2"):
        profile, request = self.pair(name)
        damage(profile, request)
        return evaluation.semantics(profile, request)

    # --- the baseline is clean, so every fault below is caused by its own damage ---

    def test_the_frozen_fixture_profiles_are_accepted_unchanged(self):
        for name in ("w1", "w2", "w2_sparse"):
            with self.subTest(name=name):
                profile, request = self.pair(name)
                checked = evaluation.semantics(profile, request)
                self.assertTrue(checked["global_ok"], checked["global_reasons"])
                self.assertEqual(checked["semantic_ok"], {field: True for field in FIELDS},
                                 checked["semantic_reasons"])

    # --- reference time scope, per attribute ---

    def test_the_first_week_may_not_cite_anything_after_its_boundary(self):
        def damage(profile, request):
            profile["engagement"]["evidence_refs"] = [fixtures.ref(W1_ID, "p1")]
            request["observed_evidence"]["problem_attempt_events"][0]["event_time"] = "2026-01-20T00:00:00Z"
        checked = self.damaged(damage, "w1")
        self.assertIn("ref_after_as_of_time", codes(checked))
        self.assertIs(checked["semantic_ok"]["engagement"], False)

    def test_the_second_week_may_cite_the_first_for_knowledge_weakness(self):
        profile, request = self.pair()
        cited = {ref["window_id"] for item in profile["knowledge_weakness"]["active_items"]
                 for ref in item["support_refs"]}
        self.assertIn(W1_ID, cited, "the fixture must exercise a cross-week citation")
        self.assertIs(evaluation.semantics(profile, request)["semantic_ok"]["knowledge_weakness"], True)

    def test_the_second_week_may_not_cite_the_first_for_engagement_or_mastery(self):
        for attribute in ("engagement", "mastery"):
            with self.subTest(attribute=attribute):
                checked = self.damaged(lambda p, r, a=attribute: p[a]["evidence_refs"].append(
                    fixtures.ref(W1_ID, "p1")))
                self.assertIn(f"{attribute}_ref_not_current_window", codes(checked))
                self.assertIs(checked["semantic_ok"][attribute], False)
                self.assertIs(checked["semantic_ok"]["knowledge_weakness"], True,
                              "a fault in one attribute does not invalidate the others")

    def test_a_reference_to_another_learner_or_course_is_not_visible(self):
        for window in ("U_2__C_1__w001", "U_1__C_9__w001"):
            with self.subTest(window=window):
                checked = self.damaged(lambda p, r, w=window: p["knowledge_weakness"]["active_items"][0]
                                       ["support_refs"].append(fixtures.ref(w, "p1")))
                self.assertIn("ref_window_not_visible", codes(checked))

    def test_a_reference_to_an_event_the_window_does_not_hold_is_rejected(self):
        checked = self.damaged(lambda p, r: p["knowledge_weakness"]["active_items"][0]
                               ["support_refs"].append(fixtures.ref(W2_ID, "no_such_event")))
        self.assertIn("ref_unknown_event", codes(checked))

    def test_a_stateless_week_cannot_reach_into_a_history_it_was_not_given(self):
        profile = copy.deepcopy(self.profiles["profile_w2"])
        request = copy.deepcopy(self.requests["request_w2_stateless"])
        checked = evaluation.semantics(profile, request)
        self.assertIn("ref_window_not_visible", codes(checked))

    # --- catalogue identity and granularity ---

    def test_an_item_outside_the_visible_catalogue_is_rejected(self):
        # A well-formed chapter identity that the frozen snapshot simply does not contain.
        checked = self.damaged(lambda p, r: p["knowledge_weakness"]["active_items"][0]
                               .__setitem__("item_id", "ch:C_1:invented"))
        self.assertIn("unknown_catalogue_item_id", codes(checked))
        self.assertIs(checked["semantic_ok"]["knowledge_weakness"], False)

    def test_a_granularity_that_disagrees_with_the_catalogue_is_rejected(self):
        profile, request = self.pair()
        profile["knowledge_weakness"]["active_items"][1]["granularity"] = "chapter"
        # Prefix and granularity are tied by both the profile and the catalogue contract,
        # so this can only arrive as a schema failure, which is the earlier bucket.
        self.assertTrue(validate_record(profile, "output"))
        self.assertEqual(codes(evaluation.semantics(profile, request)), {"schema_failure"})
        self.assertIn("granularity_mismatch_with_catalogue", backstop(profile, request))

    def test_the_chapter_projection_must_equal_the_frozen_catalogue(self):
        checked = self.damaged(lambda p, r: p["knowledge_weakness"]["active_items"][1]
                               .__setitem__("source_chapter_ids", [CH2]))
        self.assertIn("source_chapters_mismatch", codes(checked))

    def test_declared_parents_must_equal_the_frozen_catalogue(self):
        checked = self.damaged(lambda p, r: p["knowledge_weakness"]["active_items"][1]["lineage"]
                               .__setitem__("parent_item_ids", []))
        self.assertIn("lineage_parents_mismatch", codes(checked))

    def test_a_proposal_is_not_a_usable_weakness_identity(self):
        profile, request = self.pair()
        profile["knowledge_weakness"]["active_items"][0]["item_id"] = "prop:C_1:alternating_signs"
        # A proposal identity does not match the frozen item pattern at all, so it is
        # refused a layer earlier than the catalogue lookup that also refuses it.
        self.assertTrue(validate_record(profile, "output"))
        self.assertEqual(codes(evaluation.semantics(profile, request)), {"schema_failure"})
        self.assertIn("unknown_catalogue_item_id", backstop(profile, request))

    # --- refinement is not recovery ---

    def refinement(self):
        """The second week refines chapter 3 into the concept beneath it."""
        profile, request = self.pair()
        weakness = profile["knowledge_weakness"]
        weakness["active_items"] = [item for item in weakness["active_items"] if item["item_id"] != CH3]
        for item in weakness["active_items"]:
            if item["item_id"] == SERIES:
                item["lineage"]["refined_from"] = [CH3]
        profile["kw_update_records"] = [
            fixtures.operation("refined", [CH3], [SERIES], "Both chapter 3 errors are convergence tests.",
                               support=[fixtures.ref(W1_ID, "p3"), fixtures.ref(W2_ID, "p21")]),
            *[op for op in profile["kw_update_records"] if CH3 not in op["source_item_ids"]
              and CH3 not in op["target_item_ids"] and SERIES not in op["target_item_ids"]]]
        return profile, request

    def test_a_chapter_refined_into_its_concept_is_accepted_and_is_not_a_resolution(self):
        profile, request = self.refinement()
        checked = evaluation.semantics(profile, request)
        self.assertTrue(checked["global_ok"], checked["global_reasons"])
        self.assertIs(checked["semantic_ok"]["knowledge_weakness"], True, checked["semantic_reasons"])
        operations = {op["operation"] for op in profile["kw_update_records"]}
        self.assertIn("refined", operations)
        self.assertNotIn(CH3, {i for op in profile["kw_update_records"] if op["operation"] == "resolved"
                               for i in op["source_item_ids"]})

    def test_a_refinement_needs_no_counter_evidence(self):
        profile, request = self.refinement()
        self.assertEqual([op["counter_evidence_refs"] for op in profile["kw_update_records"]
                          if op["operation"] == "refined"], [[]])
        self.assertNotIn("resolved_without_current_counter_evidence",
                         codes(evaluation.semantics(profile, request)))

    def test_removing_a_chapter_while_its_concept_stays_active_is_not_a_recovery(self):
        profile, request = self.pair()
        # CH3 is dropped as "resolved" although the concept beneath it is still active.
        profile["kw_update_records"] = [
            fixtures.operation("resolved", [CH3], [], "Claimed recovery.",
                               counter=[fixtures.ref(W2_ID, "p22")]),
            *[op for op in profile["kw_update_records"] if CH3 not in op["source_item_ids"]]]
        profile["knowledge_weakness"]["active_items"] = [
            item for item in profile["knowledge_weakness"]["active_items"] if item["item_id"] != CH3]
        checked = evaluation.semantics(profile, request)
        self.assertIn("resolution_replaced_by_descendant", codes(checked))
        self.assertIs(checked["semantic_ok"]["knowledge_weakness"], False)

    def test_refinement_sources_must_be_frozen_ancestors_of_their_targets(self):
        profile, request = self.refinement()
        profile["kw_update_records"][0]["source_item_ids"] = [CH2]
        profile["knowledge_weakness"]["active_items"][1]["lineage"]["refined_from"] = [CH2]
        self.assertIn("refinement_not_catalogue_descendant", codes(evaluation.semantics(profile, request)))

    def test_a_refined_target_must_record_the_refinement_in_its_lineage(self):
        profile, request = self.refinement()
        for item in profile["knowledge_weakness"]["active_items"]:
            item["lineage"]["refined_from"] = []
        self.assertIn("refinement_lineage_missing", codes(evaluation.semantics(profile, request)))

    def test_new_lineage_without_a_refinement_record_is_rejected(self):
        checked = self.damaged(lambda p, r: p["knowledge_weakness"]["active_items"][1]["lineage"]
                               .__setitem__("refined_from", [CH3]))
        self.assertIn("lineage_without_refinement", codes(checked))

    def test_lineage_may_not_name_an_unrelated_item(self):
        checked = self.damaged(lambda p, r: p["knowledge_weakness"]["active_items"][1]["lineage"]
                               .__setitem__("refined_from", [CH2]))
        self.assertIn("lineage_not_ancestor", codes(checked))

    # --- resolution and model-state correction ---

    def test_a_resolution_needs_counter_evidence_from_this_week(self):
        checked = self.damaged(lambda p, r: [op.__setitem__("counter_evidence_refs",
                                                            [fixtures.ref(W1_ID, "p1")])
                                             for op in p["kw_update_records"] if op["operation"] == "resolved"])
        self.assertIn("resolved_without_current_counter_evidence", codes(checked))

    def test_a_prior_item_with_no_cited_event_may_not_be_called_a_recovery(self):
        profile, request = self.pair()
        ledger = request["history_evidence"]["windows"][0]["observed_evidence"]
        ledger["problem_attempt_events"] = [event for event in ledger["problem_attempt_events"]
                                            if event["event_id"] not in ("p1", "p2")]
        checked = evaluation.semantics(profile, request)
        self.assertIn("unsupported_prior_requires_correction", codes(checked))

    def test_correction_support_is_a_human_judgement_not_event_existence(self):
        profile, request = self.pair()
        for op in profile["kw_update_records"]:
            if op["operation"] == "resolved":
                op["operation"] = "prior_inference_correction"
                op["counter_evidence_refs"] = []
        checked = evaluation.semantics(profile, request)
        self.assertNotIn("correction_of_supported_prior", codes(checked))
        self.assertIs(checked["semantic_ok"]["knowledge_weakness"], True)
        self.assertTrue(any(target.get("operation") == "prior_inference_correction"
                            for target in checked["human_audit_required"]))

    def test_a_correction_of_an_unsupported_prior_item_is_accepted(self):
        profile, request = self.pair()
        ledger = request["history_evidence"]["windows"][0]["observed_evidence"]
        ledger["problem_attempt_events"] = [event for event in ledger["problem_attempt_events"]
                                            if event["event_id"] not in ("p1", "p2")]
        for op in profile["kw_update_records"]:
            if op["operation"] == "resolved":
                op["operation"] = "prior_inference_correction"
                op["counter_evidence_refs"] = []
        checked = evaluation.semantics(profile, request)
        self.assertNotIn("correction_of_supported_prior", codes(checked))
        self.assertNotIn("unsupported_prior_requires_correction", codes(checked))

    # --- duplicates and conflicts, locatable ---

    def repeated(self, profile):
        """The same normalized operation, worded differently so it is not a byte duplicate.

        An exact repeat is already refused by the contract; what the semantic layer adds
        is that two differently worded records can still be the same claimed update.
        """
        again = copy.deepcopy(profile["kw_update_records"][0])
        again["reason"] = f"{again['reason']} Restated in other words."
        profile["kw_update_records"].append(again)
        return profile

    def test_a_repeated_operation_is_reported_at_its_position(self):
        profile, request = self.pair()
        self.repeated(profile)
        self.assertEqual(validate_record(profile, "output"), [], "not a byte-for-byte repeat")
        checked = evaluation.semantics(profile, request)
        self.assertIn("duplicate_operation", codes(checked))
        self.assertEqual(paths(checked, "duplicate_operation"),
                         [f"/kw_update_records/{len(profile['kw_update_records']) - 1}"])

    def test_one_item_may_not_be_the_target_of_two_different_operations(self):
        profile, request = self.pair()
        profile["kw_update_records"].append(fixtures.operation(
            "added", [], [CH3], "Also claimed as new.", support=[fixtures.ref(W2_ID, "p24")]))
        checked = evaluation.semantics(profile, request)
        self.assertIn("conflicting_target_operations", codes(checked))

    def test_an_item_may_not_be_removed_and_kept_at_once(self):
        profile, request = self.pair()
        profile["kw_update_records"].append(fixtures.operation(
            "persisted", [LIMIT], [LIMIT], "Also claimed as persisting."))
        checked = evaluation.semantics(profile, request)
        self.assertIn("conflicting_source_operations", codes(checked))

    def test_persistence_may_not_change_the_canonical_identity(self):
        checked = self.damaged(lambda p, r: [op.__setitem__("target_item_ids", [SERIES])
                                             for op in p["kw_update_records"]
                                             if op["operation"] == "persisted" and op["source_item_ids"] == [CH3]])
        self.assertIn("persisted_changes_identity", codes(checked))

    def test_an_inherited_item_may_not_be_presented_as_new(self):
        checked = self.damaged(lambda p, r: [op.__setitem__("operation", "added") or
                                             op.__setitem__("source_item_ids", [])
                                             for op in p["kw_update_records"]
                                             if op["operation"] == "persisted" and op["source_item_ids"] == [CH3]])
        self.assertIn("added_previously_active", codes(checked))

    def test_the_same_item_may_not_be_active_twice(self):
        profile, request = self.pair()
        items = profile["knowledge_weakness"]["active_items"]
        items.append(copy.deepcopy(items[0]))
        # An identical repeat is refused by the contract; a reworded one by the semantics.
        self.assertTrue(validate_record(profile, "output"))
        self.assertEqual(codes(evaluation.semantics(profile, request)), {"schema_failure"})
        items[-1]["rationale"] = f"{items[-1]['rationale']} Restated."
        self.assertEqual(validate_record(profile, "output"), [])
        self.assertIn("duplicate_active_item_id", codes(evaluation.semantics(profile, request)))

    def test_an_active_item_needs_an_operation_and_a_dropped_one_needs_a_removal(self):
        profile, request = self.pair()
        profile["kw_update_records"] = []
        checked = evaluation.semantics(profile, request)
        self.assertIn("active_item_without_operation", codes(checked))
        self.assertIn("dropped_item_without_operation", codes(checked))

    def test_every_fault_points_at_the_place_it_was_found(self):
        profile, request = self.pair()
        profile["knowledge_weakness"]["active_items"][1]["item_id"] = "cn:C_1:invented"
        checked = evaluation.semantics(profile, request)
        for path in paths(checked, "unknown_catalogue_item_id"):
            self.assertTrue(path.startswith("/knowledge_weakness/active_items/1")
                            or path.startswith("/kw_update_records/"), path)

    # --- carrying and support times ---

    def test_carrying_an_item_the_previous_profile_never_held_is_rejected(self):
        checked = self.damaged(lambda p, r: p["knowledge_weakness"]["active_items"][1]
                               .__setitem__("carried_without_new_evidence", True))
        self.assertIn("carried_item_not_in_previous_state", codes(checked))

    def test_a_carried_item_may_not_cite_this_week_as_support(self):
        profile, request = self.pair()
        for item in profile["knowledge_weakness"]["active_items"]:
            if item["item_id"] == SYMBOLIC:
                item["support_refs"] = item["support_refs"] + [fixtures.ref(W2_ID, "p21")]
        self.assertIn("carried_item_cites_current_week", codes(evaluation.semantics(profile, request)))

    def test_the_last_supported_time_must_match_the_cited_support(self):
        checked = self.damaged(lambda p, r: p["knowledge_weakness"]["active_items"][0]
                               .__setitem__("last_supported_at", "2026-01-13T00:00:00Z"))
        self.assertIn("last_supported_at_mismatch", codes(checked))

    # --- the four buckets stay apart ---

    def test_a_global_fault_makes_every_field_unevaluable(self):
        checked = self.damaged(lambda p, r: p["profile_scope"].__setitem__("learner_id", "U_9"))
        self.assertFalse(checked["global_ok"])
        self.assertEqual(checked["semantic_ok"], {field: None for field in FIELDS},
                         "no field is blamed while the record does not describe this observation")

    def test_a_field_fault_leaves_the_other_fields_evaluable(self):
        checked = self.damaged(lambda p, r: p["mastery"]["evidence_refs"].append(fixtures.ref(W1_ID, "p1")))
        self.assertTrue(checked["global_ok"])
        self.assertIs(checked["semantic_ok"]["mastery"], False)
        self.assertIs(checked["semantic_ok"]["engagement"], True)

    def test_an_operation_fault_is_charged_to_knowledge_weakness(self):
        profile, request = self.pair()
        self.repeated(profile)
        checked = evaluation.semantics(profile, request)
        self.assertIs(checked["semantic_ok"]["knowledge_weakness"], False)
        self.assertIs(checked["semantic_ok"]["engagement"], True)

    def test_a_valid_record_still_asks_a_person_to_check_the_evidence(self):
        profile, request = self.pair()
        checked = evaluation.semantics(profile, request)
        self.assertTrue(all(checked["semantic_ok"].values()))
        queued = {(item["code"], item["path"]) for item in checked["human_audit_required"]}
        self.assertIn(("support_sufficiency_requires_human_review", "/knowledge_weakness/active_items/0"), queued)
        self.assertTrue(any(code == "operation_evidence_requires_human_review" for code, _ in queued))
        for position, op in enumerate(profile["kw_update_records"]):
            if op["operation"] in ("added", "refined", "resolved", "prior_inference_correction"):
                self.assertIn(("operation_evidence_requires_human_review", f"/kw_update_records/{position}"), queued)

    def test_a_persistence_is_not_queued_as_an_evidence_judgement(self):
        profile, request = self.pair()
        checked = evaluation.semantics(profile, request)
        queued = {item["path"] for item in checked["human_audit_required"]
                  if item["code"] == "operation_evidence_requires_human_review"}
        for position, op in enumerate(profile["kw_update_records"]):
            if op["operation"] == "persisted":
                self.assertNotIn(f"/kw_update_records/{position}", queued)

    # --- inheritance gate ---

    def test_only_a_globally_and_field_valid_profile_may_be_inherited(self):
        profile, request = self.pair("w1")
        record = {"profile": profile, "condition_id": "dynamic_llm", "sequence_id": fixtures.SEQUENCE,
                  "update_index": 1, "annotation_item": "DY001_W1", "run_id": "r",
                  "terminal_status": "success", "failure": None}
        self.assertTrue(evaluation.inheritable(record, request))
        record["profile"]["mastery"]["evidence_refs"] = [fixtures.ref("U_9__C_1__w001", "p1")]
        self.assertFalse(evaluation.inheritable(record, request))
        record["profile"] = None
        self.assertFalse(evaluation.inheritable(record, request))


@unittest.skipUnless(TEMPLATES.is_file() and GOLD.is_file(), "local Gold100 dataset unavailable")
class PairingTest(unittest.TestCase):
    """Compound-key joining against the real frozen plan, gold and run output."""

    CONDITIONS = ("dynamic_llm", "stage1_rules")

    @classmethod
    def setUpClass(cls):
        cls.directory = Path(tempfile.mkdtemp())
        cls.templates = [row for row in read_jsonl(TEMPLATES) if row["sequence_id"] in ("DY001", "DY002")]
        cls.gold = [row for row in read_jsonl(GOLD) if row["sequence_id"] in ("DY001", "DY002")]
        runner.run(cls.templates, Backend(), CONFIG, cls.directory / "run", conditions=cls.CONDITIONS)
        cls.records = read_jsonl(cls.directory / "run/run_records.jsonl")
        cls.requests = read_jsonl(cls.directory / "run/requests.jsonl")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, ignore_errors=True)

    def parts(self):
        return (copy.deepcopy(self.records), copy.deepcopy(self.requests),
                copy.deepcopy(self.gold), copy.deepcopy(self.templates))

    def joined(self, records=None, requests=None, gold=None, templates=None, conditions=None):
        r, q, g, t = self.parts()
        return evaluation.pair(records if records is not None else r,
                               requests if requests is not None else q,
                               gold if gold is not None else g,
                               templates if templates is not None else t,
                               conditions or self.CONDITIONS)

    # --- compound key, not row order ---

    def test_pairing_uses_the_compound_key_and_not_the_row_order(self):
        r, q, g, t = self.parts()
        straight = evaluation.pair(r, q, g, t, self.CONDITIONS)
        shuffled = evaluation.pair(r[::-1], q[::-1], g[::-1], t[::-1], self.CONDITIONS)
        self.assertEqual(len(straight), 8)
        self.assertEqual(straight, shuffled)

    def test_every_joined_row_describes_one_slot(self):
        joined = self.joined()
        keys = [(record["condition_id"], record["sequence_id"], record["update_index"])
                for record, _, _, _ in joined]
        self.assertEqual(len(set(keys)), len(keys))
        for record, request, reference, gap in joined:
            self.assertIsNone(gap)
            self.assertEqual(evaluation.key(record), evaluation.key(request))
            self.assertEqual(reference["annotation_item"], record["annotation_item"])

    # --- a missing, duplicated or unknown envelope stops the join ---

    def test_a_missing_envelope_stops_the_join(self):
        r, q, g, t = self.parts()
        with self.assertRaisesRegex(ValueError, "Incomplete pairing"):
            evaluation.pair(r[1:], q, g, t, self.CONDITIONS)

    def test_a_duplicated_envelope_stops_the_join(self):
        r, q, g, t = self.parts()
        with self.assertRaisesRegex(ValueError, "duplicate slot"):
            evaluation.pair(r + [copy.deepcopy(r[0])], q, g, t, self.CONDITIONS)

    def test_an_unknown_envelope_stops_the_join(self):
        r, q, g, t = self.parts()
        stray = copy.deepcopy(r[0])
        stray["sequence_id"], stray["annotation_item"] = "DY077", "DY077_W1"
        with self.assertRaisesRegex(ValueError, "extra envelopes"):
            evaluation.pair(r + [stray], q, g, t, self.CONDITIONS)

    def test_a_missing_request_stops_the_join(self):
        r, q, g, t = self.parts()
        with self.assertRaisesRegex(ValueError, "Incomplete pairing"):
            evaluation.pair(r, q[1:], g, t, self.CONDITIONS)

    def test_a_missing_gold_timepoint_stops_the_join(self):
        r, q, g, t = self.parts()
        with self.assertRaisesRegex(ValueError, "Incomplete pairing"):
            evaluation.pair(r, q, g[1:], t, self.CONDITIONS)

    def test_a_condition_without_a_complete_population_stops_the_join(self):
        r, q, g, t = self.parts()
        with self.assertRaisesRegex(ValueError, "Incomplete pairing"):
            evaluation.pair(r, q, g, t, (*self.CONDITIONS, "stateless_llm"))

    # --- the gold must be the accepted human label for this very observation ---

    def test_an_unaccepted_reference_is_refused(self):
        r, q, g, t = self.parts()
        g[0].update(review_status="pending_human_review", human_final=None)
        g[0]["annotation_metadata"] = {**g[0]["annotation_metadata"], "reviewed_at": None,
                                       "provenance": "pending_human_review"}
        self.assertEqual(validate_record(g[0], "reference"), [], "a pending slot is still a valid record")
        with self.assertRaisesRegex(ValueError, "not accepted"):
            evaluation.pair(r, q, g, t, self.CONDITIONS)

    def test_a_reference_that_contradicts_its_own_review_state_is_refused(self):
        r, q, g, t = self.parts()
        g[0]["review_status"] = "pending_human_review"
        with self.assertRaisesRegex(ValueError, "reference schema"):
            evaluation.pair(r, q, g, t, self.CONDITIONS)

    def test_a_reference_for_another_observation_is_refused(self):
        r, q, g, t = self.parts()
        g[0]["profile_scope"]["window_id"] = "U_0__C_0__w000"
        with self.assertRaisesRegex(ValueError, "does not match frozen observation scope"):
            evaluation.pair(r, q, g, t, self.CONDITIONS)

    # --- the request must be this condition's own frozen observation and P1 ---

    def test_a_request_built_from_another_condition_s_profile_is_refused(self):
        r, q, g, t = self.parts()
        envelopes, requests = evaluation.index(r, "envelopes"), evaluation.index(q, "requests")
        borrowed = evaluation.previous_state(envelopes[("stage1_rules", "DY001", 1)])
        target = requests[("dynamic_llm", "DY001", 2)]
        self.assertNotEqual(borrowed["profile"], target["previous_profile"]["profile"],
                            "the two conditions must really have answered differently")
        target["previous_profile"] = borrowed
        with self.assertRaisesRegex(ValueError, "previous_profile_condition_id_mismatch"):
            evaluation.pair(r, list(requests.values()), g, t, self.CONDITIONS)

    def test_a_request_carrying_a_profile_this_condition_never_produced_is_refused(self):
        r, q, g, t = self.parts()
        requests = evaluation.index(q, "requests")
        target = requests[("dynamic_llm", "DY001", 2)]
        altered = copy.deepcopy(target["previous_profile"]["profile"])
        altered["engagement"]["rationale"] += " (edited after the run)"
        target["previous_profile"] = {"profile": altered,
                                      "provenance": dict(target["previous_profile"]["provenance"])}
        # The contract is satisfied; only the join against the persisted W1 can catch this.
        self.assertEqual(evaluation.check_request(target), [])
        with self.assertRaisesRegex(ValueError, "frozen observation and original P1"):
            evaluation.pair(r, list(requests.values()), g, t, self.CONDITIONS)

    def test_a_tampered_observation_is_refused(self):
        r, q, g, t = self.parts()
        indexed = evaluation.index(q, "requests")
        indexed[("dynamic_llm", "DY001", 1)]["observed_evidence"]["problem_attempt_events"] = []
        with self.assertRaises(ValueError):
            evaluation.pair(r, list(indexed.values()), g, t, self.CONDITIONS)

    def test_an_envelope_that_does_not_match_its_request_is_refused(self):
        r, q, g, t = self.parts()
        indexed = evaluation.index(r, "envelopes")
        indexed[("dynamic_llm", "DY001", 2)]["update_mode"] = "stateless"
        with self.assertRaisesRegex(ValueError, "inheritance mismatch"):
            evaluation.pair(list(indexed.values()), q, g, t, self.CONDITIONS)

    # --- declared source gaps ---

    def blocked(self):
        r, q, g, t = self.parts()
        for row in t:
            if row["sequence_id"] == "DY002":
                row["status"] = "coverage_unknown"
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        records = runner.run(t, Backend(), CONFIG, directory / "run", conditions=self.CONDITIONS)
        requests = read_jsonl(directory / "run/requests.jsonl")
        gold = [row for row in g if row["sequence_id"] != "DY002"]
        return records, requests, gold, t

    def test_a_declared_coverage_gap_keeps_its_slot_without_a_request_or_gold(self):
        joined = evaluation.pair(*self.blocked(), self.CONDITIONS)
        self.assertEqual(len(joined), 8, "the blocked sequence stays in the denominator")
        gaps = [(record, gap) for record, _, _, gap in joined if gap is not None]
        self.assertEqual(len(gaps), 4)
        for record, gap in gaps:
            self.assertEqual(record["sequence_id"], "DY002")
            self.assertEqual(record["terminal_status"], "dependency_failure")
            self.assertEqual(gap["code"], "source_coverage_gap")

    def test_a_ready_timepoint_may_not_claim_a_coverage_gap(self):
        r, q, g, t = self.parts()
        indexed = evaluation.index(r, "envelopes")
        slot = indexed[("dynamic_llm", "DY001", 2)]
        slot.update(terminal_status="dependency_failure", profile=None,
                    raw_output=None, answer_channel_text=None,
                    failure={"code": "invented", "message": "no such gap"})
        with self.assertRaisesRegex(ValueError, "may not claim a source coverage gap"):
            evaluation.pair(list(indexed.values()), q, g, t, self.CONDITIONS)

    def test_a_blocked_timepoint_may_not_carry_an_assembled_generation(self):
        records, requests, gold, templates = self.blocked()
        indexed = evaluation.index(records, "envelopes")
        indexed[("dynamic_llm", "DY002", 1)]["failure"] = {
            "code": "upstream_profile_unavailable", "message": "invented",
            "upstream_annotation_item": "DY002_W1"}
        with self.assertRaisesRegex(ValueError, "unassembled dependency failure"):
            evaluation.pair(list(indexed.values()), requests, gold, templates, self.CONDITIONS)

    # --- the plan itself ---

    def test_a_duplicated_or_half_sequence_in_the_plan_stops_the_join(self):
        r, q, g, t = self.parts()
        with self.assertRaisesRegex(ValueError, "Duplicate template slot"):
            evaluation.pair(r, q, g, t + [copy.deepcopy(t[0])], self.CONDITIONS)
        with self.assertRaisesRegex(ValueError, "missing timepoint"):
            evaluation.pair(r, q, g, [row for row in t if row["annotation_item"] != "DY001_W2"],
                            self.CONDITIONS)

    def test_a_modified_template_payload_stops_the_join(self):
        r, q, g, t = self.parts()
        t[0]["payload"]["as_of_time"] = "2030-01-01T00:00:00Z"
        with self.assertRaisesRegex(ValueError, "template as_of_time mismatch"):
            evaluation.pair(r, q, g, t, self.CONDITIONS)

    def test_unknown_or_repeated_conditions_are_refused(self):
        for conditions in (("dynamic_llm", "dynamic_llm"), ("no_such_condition",), ()):
            with self.subTest(conditions=conditions):
                r, q, g, t = self.parts()
                with self.assertRaisesRegex(ValueError, "distinct supported conditions"):
                    evaluation.pair(r, q, g, t, conditions)

    # --- the evaluation rows ---

    def test_the_real_cohort_pair_evaluates_into_well_formed_rows(self):
        r, q, g, t = self.parts()
        rows = evaluation.evaluate(r, q, g, t, self.CONDITIONS)
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertIn(row["condition_id"], self.CONDITIONS)
            self.assertIsNone(row["source_gap"])
            self.assertTrue(row["schema_ok"])
            self.assertEqual(set(row["conditional"]), set(FIELDS))
            for field in FIELDS:
                self.assertIn(row["gold"][field], (row["pred"][field], *[]) if row["exact"][field] else
                              [row["gold"][field]])
        report = evaluation.validation_report(rows)
        self.assertEqual(report["slots"], 8)
        self.assertEqual(sum(report["buckets"].values()), 8)
        self.assertEqual(report["conditions"], sorted(self.CONDITIONS))
        self.assertIn("not whether the evidence supports", report["note"])


class EvaluationRowTest(unittest.TestCase):
    """How one slot turns into numbers, including when it is not evaluable."""

    @classmethod
    def setUpClass(cls):
        cls.request = fixtures.build_requests()["request_w1"]
        cls.profile = fixtures.build_profiles()["profile_w1"]
        cls.reference = fixtures.build_references()["reference_w1_accepted"]

    def record(self, profile=None, status="success"):
        return {"condition_id": "dynamic_llm", "sequence_id": fixtures.SEQUENCE, "update_index": 1,
                "annotation_item": "DY001_W1", "terminal_status": status,
                "history_reconstruction": False, "profile": profile}

    def row(self, profile=None, status="success", reference=None):
        return evaluation.evaluate_window(self.record(copy.deepcopy(profile), status),
                                          copy.deepcopy(self.request),
                                          copy.deepcopy(reference or self.reference))

    def test_a_profile_equal_to_the_gold_scores_exactly(self):
        row = self.row(self.profile)
        self.assertTrue(row["schema_ok"])
        self.assertEqual(row["exact"], {field: 1 for field in FIELDS})
        self.assertEqual(row["joint"], 1)
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (3, 0, 0))
        self.assertEqual(row["jaccard"], 1.0)

    def test_a_structural_failure_leaves_every_field_invalid_and_scores_zero(self):
        row = self.row(None, "parse_failure")
        self.assertFalse(row["schema_ok"])
        self.assertEqual(row["pred"], {field: "__invalid__" for field in FIELDS})
        self.assertEqual(row["exact"], {field: 0 for field in FIELDS})
        self.assertEqual(row["joint"], 0)
        self.assertEqual(row["pred_items"], [])
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (0, 0, 3))
        self.assertEqual(row["jaccard"], 0.0, "an identified gold with no usable prediction scores zero")

    def test_an_invalid_field_predicts_invalid_and_leaves_the_others_scored(self):
        damaged = copy.deepcopy(self.profile)
        damaged["mastery"]["evidence_refs"] = [fixtures.ref("U_9__C_1__w001", "p1")]
        row = self.row(damaged)
        self.assertEqual(row["pred"]["mastery"], "__invalid__")
        self.assertEqual(row["exact"]["mastery"], 0)
        self.assertEqual(row["exact"]["engagement"], 1)
        self.assertEqual(row["exact"]["knowledge_weakness"], 1)
        self.assertFalse(row["conditional"]["mastery"])
        self.assertTrue(row["conditional"]["knowledge_weakness"])

    def test_an_invalid_weakness_field_empties_the_predicted_set(self):
        damaged = copy.deepcopy(self.profile)
        damaged["knowledge_weakness"]["active_items"][0]["item_id"] = "cn:C_1:invented"
        row = self.row(damaged)
        self.assertEqual(row["pred_labels"], [])
        self.assertEqual(row["pred_operations"], [])
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (0, 0, 3))
        self.assertEqual(row["jaccard"], 0.0)
        self.assertEqual(row["joint"], 0)

    def test_a_partly_wrong_weakness_set_counts_both_sides(self):
        damaged = copy.deepcopy(self.profile)
        damaged["knowledge_weakness"]["active_items"] = [
            item for item in damaged["knowledge_weakness"]["active_items"] if item["item_id"] != SYMBOLIC]
        row = self.row(damaged)
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (2, 0, 1))
        self.assertAlmostEqual(row["jaccard"], 2 / 3)
        self.assertEqual(row["exact"]["knowledge_weakness"], 1, "the status is still identified")
        self.assertEqual(row["joint"], 0, "the active sets differ")

    def test_jaccard_is_undefined_where_the_gold_names_no_weakness(self):
        reference = copy.deepcopy(self.reference)
        weakness = reference["human_final"]["labels"]["knowledge_weakness"]
        weakness["status"], weakness["active_items"] = "no_observed_weakness", []
        row = self.row(self.profile, reference=reference)
        self.assertIsNone(row["jaccard"])
        self.assertEqual(row["fn"], 0)
        self.assertEqual(row["fp"], 3)

    def test_two_empty_sets_produce_no_counts_at_all(self):
        reference = copy.deepcopy(self.reference)
        weakness = reference["human_final"]["labels"]["knowledge_weakness"]
        weakness["status"], weakness["active_items"] = "no_observed_weakness", []
        empty = copy.deepcopy(self.profile)
        # The week was examined and the evidence cited; it simply showed no weakness.
        empty["knowledge_weakness"] = {**empty["knowledge_weakness"],
                                       "status": "no_observed_weakness", "active_items": []}
        self.assertEqual(validate_record(empty, "output"), [])
        row = self.row(empty, reference=reference)
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (0, 0, 0))
        self.assertIsNone(row["jaccard"])
        self.assertEqual(row["joint"], 1)

    def test_a_source_gap_row_scores_nothing_and_says_why(self):
        gap = {"code": "source_coverage_gap", "message": "DY001: coverage_unknown"}
        record = runner.blocked_envelope("run", "dynamic_llm", fixtures.SEQUENCE, 1, gap)
        row = evaluation.evaluate_window(record, None, None, gap)
        self.assertEqual(row["source_gap"], gap)
        self.assertEqual(row["observation_status"], "coverage_unknown")
        self.assertEqual(row["conditional"], {field: False for field in FIELDS})
        self.assertEqual(row["gold"], {field: None for field in FIELDS})
        self.assertEqual(row["exact"], {field: 0 for field in FIELDS})
        self.assertEqual(row["gold_operations"], [])
        self.assertIsNone(row["jaccard"])
        self.assertEqual(validate_record(record, "run"), [], "the row is built from a contract-valid envelope")

    def test_the_report_separates_the_four_buckets(self):
        damaged_field = copy.deepcopy(self.profile)
        damaged_field["mastery"]["evidence_refs"] = [fixtures.ref("U_9__C_1__w001", "p1")]
        damaged_global = copy.deepcopy(self.profile)
        damaged_global["profile_scope"]["learner_id"] = "U_9"
        gap = {"code": "source_coverage_gap", "message": "blocked"}
        rows = [self.row(self.profile), self.row(None, "schema_failure"),
                self.row(damaged_field), self.row(damaged_global),
                evaluation.evaluate_window(
                    runner.blocked_envelope("run", "dynamic_llm", fixtures.SEQUENCE, 1, gap), None, None, gap)]
        report = evaluation.validation_report(rows)
        self.assertEqual(report["buckets"], {"evaluable": 1, "schema_failure": 1,
                                             "field_semantic_failure": 1,
                                             "global_semantic_failure": 1, "source_gap": 1})
        self.assertEqual(report["field_evaluable"]["engagement"], 2)
        self.assertEqual(report["field_evaluable"]["mastery"], 1)
        self.assertIn("mastery_ref_not_current_window", report["fault_codes"])
        self.assertGreater(report["human_audit_targets"], 0)


if __name__ == "__main__":
    unittest.main()
