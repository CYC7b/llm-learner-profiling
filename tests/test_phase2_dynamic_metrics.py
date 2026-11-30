"""Ticket 31: per-week, sequence and bootstrap metrics.

The aggregation tests run on a four-sequence fixture small enough to compute on paper,
so the assertions below are arithmetic that was worked out by hand and not a restatement
of the implementation. Row construction itself belongs to Ticket 30 and is tested there;
`test_the_fixture_row_has_the_shape_the_validator_emits` keeps the two in step.
"""
import copy
import re
import unittest

from learner_profiling import dynamic_evaluation as evaluation
from learner_profiling import dynamic_fixtures as fixtures
from learner_profiling import dynamic_metrics as metrics
from learner_profiling.evaluation import FIELDS
from learner_profiling.io import ROOT

CHX, CHY, CHA, CHB, CHC = "ch:C:x", "ch:C:y", "ch:C:a", "ch:C:b", "ch:C:c"
CNY = "cn:C:y"
ALL_VALID = {field: True for field in FIELDS}
NONE_VALID = {field: False for field in FIELDS}


def item(item_id, granularity="chapter", chapters=None):
    return {"item_id": item_id, "granularity": granularity,
            "source_chapter_ids": list(chapters) if chapters is not None else
            ([item_id] if granularity == "chapter" else [])}


def operation(kind, sources=(), targets=()):
    return {"operation": kind, "source_item_ids": list(sources), "target_item_ids": list(targets)}


def row(condition, sequence, week, engagement, mastery, status, gold_items=(), pred_items=(),
        gold_ops=(), pred_ops=(), conditional=None, observation="observed_nonempty"):
    """One evaluation row, assembled the way the Ticket 30 validator assembles it.

    `engagement`, `mastery` and `status` are (gold, predicted) pairs.
    """
    conditional = ALL_VALID if conditional is None else conditional
    gold = {"engagement": engagement[0], "mastery": mastery[0], "knowledge_weakness": status[0]}
    predicted = {field: (value[1] if conditional[field] else "__invalid__") for field, value in
                 (("engagement", engagement), ("mastery", mastery), ("knowledge_weakness", status))}
    usable = conditional["knowledge_weakness"]
    gold_items, pred_items = list(gold_items), list(pred_items) if usable else []
    gs, ps = {i["item_id"] for i in gold_items}, {i["item_id"] for i in pred_items}
    identified = gold["knowledge_weakness"] == "identified"
    return {"condition_id": condition, "sequence_id": sequence, "update_index": week,
            "annotation_item": f"{sequence}_W{week}",
            "terminal_status": "success" if any(conditional.values()) else "schema_failure",
            "history_reconstruction": False, "observation_status": observation,
            "schema_ok": any(conditional.values()), "source_gap": None,
            "global_ok": any(conditional.values()), "global_reasons": [],
            "semantic_ok": {field: conditional[field] for field in FIELDS},
            "semantic_reasons": {field: [] for field in FIELDS}, "human_audit_required": [],
            "conditional": dict(conditional), "gold": gold, "pred": predicted,
            "gold_items": gold_items, "pred_items": pred_items,
            "gold_labels": sorted(gs), "pred_labels": sorted(ps),
            "gold_operations": list(gold_ops), "pred_operations": list(pred_ops) if usable else [],
            "exact": {field: int(conditional[field] and gold[field] == predicted[field]) for field in FIELDS},
            "joint": int(usable and gold["knowledge_weakness"] == predicted["knowledge_weakness"] and gs == ps),
            "tp": len(gs & ps), "fp": len(ps - gs), "fn": len(gs - ps),
            "jaccard": (len(gs & ps) / len(gs | ps) if gs else 0.0) if identified else None}


def fixture_rows(condition="A"):
    """Four sequences, each exercising one thing spec 11 insists on reporting.

    S1 refines a chapter into its concept; S2 is wrong at W1 and right at W2; S3 fails
    structurally at W1 and recovers at W2; S4 never changes and never had a weakness.
    """
    return [
        # S1: refinement, not recovery.
        row(condition, "S1", 1, ("moderate", "moderate"), ("high", "high"), ("identified", "identified"),
            [item(CHX)], [item(CHX)]),
        row(condition, "S1", 2, ("moderate", "moderate"), ("high", "high"), ("identified", "identified"),
            [item(CNY, "concept", [CHY])], [item(CNY, "concept", [CHY])],
            [operation("refined", [CHX], [CNY])], [operation("refined", [CHX], [CNY])]),
        # S2: the first profile is wrong and the second is right.
        row(condition, "S2", 1, ("low", "low"), ("high", "low"), ("identified", "no_observed_weakness"),
            [item(CHA)], []),
        row(condition, "S2", 2, ("low", "low"), ("high", "high"), ("identified", "identified"),
            [item(CHA)], [item(CHA)],
            [operation("persisted", [CHA], [CHA])], [operation("added", [], [CHA])]),
        # S3: a structural failure leaves an empty predicted set at the first timepoint.
        row(condition, "S3", 1, ("moderate", "moderate"), ("low", "low"), ("identified", "identified"),
            [item(CHB), item(CHC)], [item(CHB)], conditional=NONE_VALID),
        row(condition, "S3", 2, ("moderate", "moderate"), ("low", "low"), ("identified", "identified"),
            [item(CHB)], [item(CHB)],
            [operation("persisted", [CHB], [CHB]), operation("resolved", [CHC], [])], []),
        # S4: no weakness, no operations, and a label the other weeks do not carry.
        row(condition, "S4", 1, ("insufficient_evidence", "insufficient_evidence"),
            ("insufficient_evidence", "insufficient_evidence"),
            ("no_observed_weakness", "no_observed_weakness"), observation="observed_empty"),
        row(condition, "S4", 2, ("insufficient_evidence", "insufficient_evidence"),
            ("insufficient_evidence", "insufficient_evidence"),
            ("no_observed_weakness", "no_observed_weakness"), observation="observed_empty"),
    ]


def bootstrap_rows(condition="A", flip=False):
    """Two sequences right in both weeks and two wrong in both, so a replicate value
    can only be a multiple of one quarter if the two weeks always travel together."""
    rows = []
    for n, sequence in enumerate(("T1", "T2", "T3", "T4")):
        right = (n < 2) != flip
        for week in (1, 2):
            rows.append(row(condition, sequence, week, ("low", "low"),
                            ("high", "high" if right else "low"),
                            ("identified", "identified"), [item(CHA)],
                            [item(CHA)] if right else [item(CHB)],
                            [operation("persisted", [CHA], [CHA])] if week == 2 else (),
                            [operation("persisted", [CHA], [CHA])] if week == 2 and right else ()))
    return rows


def value(result, condition, name):
    return result["conditions"][condition]["metrics"][name]


class FixtureShapeTest(unittest.TestCase):
    def test_the_fixture_row_has_the_shape_the_validator_emits(self):
        request = fixtures.build_requests()["request_w1"]
        profile = fixtures.build_profiles()["profile_w1"]
        reference = fixtures.build_references()["reference_w1_accepted"]
        record = {"condition_id": "dynamic_llm", "sequence_id": fixtures.SEQUENCE, "update_index": 1,
                  "annotation_item": "DY001_W1", "terminal_status": "success",
                  "history_reconstruction": False, "profile": profile}
        real = evaluation.evaluate_window(record, request, reference)
        self.assertEqual(set(fixture_rows()[0]), set(real),
                         "the hand fixture must carry exactly the keys the metrics read")


class WeekMetricsTest(unittest.TestCase):
    """Numbers worked out by hand over the four-sequence fixture."""

    @classmethod
    def setUpClass(cls):
        cls.result = metrics.all_metrics(fixture_rows())

    def metric(self, name):
        return value(self.result, "A", name)

    def test_the_population_is_derived_and_not_assumed(self):
        population = self.result["population"]
        self.assertEqual(population["sequences"], 4)
        self.assertEqual(population["timepoints"], {"W1": 4, "W2": 4, "all": 8})
        self.assertEqual(population["gold_identified"], {"W1": {"A": 3}, "W2": {"A": 3}, "all": {"A": 6}})
        self.assertEqual(population["source"], "paired_evaluation_rows")

    def test_no_denominator_is_a_leftover_constant(self):
        source = (ROOT / "learner_profiling/dynamic_metrics.py").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"(?<![\d.])(96|86)(?![\d.])", source),
                          "spec 11.1 removes the old 96/86 denominators")

    def test_field_evaluability_counts_the_rows_a_field_can_be_scored_on(self):
        self.assertAlmostEqual(self.metric("W1.mastery.evaluability")["value"], 3 / 4)
        self.assertAlmostEqual(self.metric("W2.mastery.evaluability")["value"], 1.0)
        self.assertAlmostEqual(self.metric("all.knowledge_weakness.evaluability")["value"], 7 / 8)

    def test_conditional_and_end_to_end_exactness_use_different_denominators(self):
        self.assertAlmostEqual(self.metric("W1.mastery.conditional.exact")["value"], 2 / 3)
        self.assertAlmostEqual(self.metric("W1.mastery.end_to_end.exact")["value"], 2 / 4)
        self.assertAlmostEqual(self.metric("W2.mastery.conditional.exact")["value"], 1.0)
        self.assertAlmostEqual(self.metric("all.mastery.conditional.exact")["value"], 6 / 7)
        self.assertEqual(self.metric("W1.mastery.conditional.exact")["denominator"], [3.0])
        self.assertEqual(self.metric("W1.mastery.end_to_end.exact")["denominator"], [4.0])

    def test_a_failed_slot_predicts_an_empty_set_and_is_counted_as_a_miss(self):
        conditional = self.metric("W1.kw.canonical.conditional.f1")
        end_to_end = self.metric("W1.kw.canonical.end_to_end.f1")
        self.assertAlmostEqual(conditional["value"], 2 / 3, msg="S3 is excluded while it is unevaluable")
        self.assertAlmostEqual(end_to_end["value"], 2 / 5, msg="S3 contributes two false negatives")
        self.assertAlmostEqual(self.metric("W1.kw.conditional.identified_jaccard")["value"], 1 / 2)
        self.assertAlmostEqual(self.metric("W1.kw.end_to_end.identified_jaccard")["value"], 1 / 3)

    def test_status_macro_f1_averages_the_three_real_statuses_only(self):
        macro = self.metric("W2.kw_status.conditional.macro_f1")
        self.assertAlmostEqual(macro["value"], 2 / 3,
                               msg="identified 1.0, no_observed_weakness 1.0, insufficient_evidence 0/0")
        self.assertEqual(len(macro["numerator"]), 3, "__invalid__ is not a fourth target class")
        self.assertTrue(macro["zero_division"], "the absent class divides by zero and is flagged")

    def test_an_ordinal_distance_is_measured_only_where_both_sides_are_ordered(self):
        distance = self.metric("all.mastery.ordinal_distance")
        self.assertAlmostEqual(distance["value"], 2 / 5, msg="one two-band miss over five defined rows")
        self.assertEqual(distance["denominator"], [5.0])
        weeks = self.result["conditions"]["A"]["diagnostics"]["weeks"]
        self.assertEqual(weeks["W1"]["ordinal_defined"], {"engagement": 2, "mastery": 2})
        self.assertEqual(weeks["all"]["ordinal_defined"]["mastery"], 5)

    def test_the_diagnostics_count_what_the_metrics_cannot_show(self):
        weeks = self.result["conditions"]["A"]["diagnostics"]["weeks"]
        self.assertEqual(weeks["W1"]["invalid"], {"engagement": 1, "mastery": 1, "knowledge_weakness": 1})
        self.assertEqual(weeks["W1"]["gold_identified"], 3)
        self.assertEqual(weeks["W1"]["observation_status"], {"observed_nonempty": 3, "observed_empty": 1})
        self.assertEqual(weeks["W1"]["source_gap"], 0)
        self.assertEqual(weeks["W2"]["granularity"]["concept"], {"gold": 1, "pred": 1})
        self.assertEqual(weeks["W2"]["granularity"]["chapter"], {"gold": 2, "pred": 2})

    def test_the_confusion_matrix_keeps_invalid_as_its_own_column(self):
        matrix = self.result["conditions"]["A"]["diagnostics"]["weeks"]["W1"]["confusion_matrices"]["mastery"]
        self.assertEqual(matrix["columns"][-1], "__invalid__")
        self.assertEqual(matrix["rows"], ["low", "moderate", "high", "insufficient_evidence"])
        high = matrix["end_to_end"][matrix["rows"].index("high")]
        self.assertEqual(high[matrix["columns"].index("low")], 1, "S2 predicted low where the gold is high")
        self.assertEqual(high[matrix["columns"].index("high")], 1)
        self.assertEqual(matrix["conditional"][matrix["rows"].index("low")][-1], 0,
                         "the conditional matrix holds no invalid predictions")
        self.assertEqual(matrix["end_to_end"][matrix["rows"].index("low")][-1], 1, "S3 is invalid at W1")

    def test_the_chapter_projection_takes_the_union_and_does_not_pick_one(self):
        rows = fixture_rows()
        rows[1]["pred_items"] = [item("sk:C:s", "skill_cluster", [CHX, CHY])]
        rows[1]["pred_labels"] = ["sk:C:s"]
        rows[1]["gold_items"] = [item(CNY, "concept", [CHY])]
        result = metrics.all_metrics(rows)
        projection = value(result, "A", "W2.kw.chapter_projection.conditional.recall")
        self.assertAlmostEqual(projection["value"], 3 / 3,
                               msg="the skill cluster projects onto both of its chapters")
        canonical = value(result, "A", "W2.kw.canonical.conditional.recall")
        self.assertAlmostEqual(canonical["value"], 2 / 3, msg="the canonical identity still misses")


class SequenceMetricsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = metrics.all_metrics(fixture_rows())

    def metric(self, name):
        return value(self.result, "A", name)

    def test_a_sequence_is_exact_only_when_both_timepoints_are(self):
        self.assertAlmostEqual(self.metric("sequence.mastery.conditional.exact")["value"], 2 / 3)
        self.assertAlmostEqual(self.metric("sequence.mastery.end_to_end.exact")["value"], 2 / 4)
        self.assertAlmostEqual(self.metric("sequence.knowledge_weakness.conditional.exact")["value"], 2 / 3)

    def test_a_failure_at_one_timepoint_forces_the_sequence_to_zero(self):
        self.assertAlmostEqual(self.metric("sequence.knowledge_weakness.evaluability")["value"], 3 / 4)
        end_to_end = self.metric("sequence.knowledge_weakness.end_to_end.exact")
        self.assertAlmostEqual(end_to_end["value"], 2 / 4)
        self.assertEqual(end_to_end["denominator"], [4.0], "the broken sequence keeps its place")

    def test_refinement_is_scored_as_refinement_and_not_as_a_removal_and_an_addition(self):
        self.assertAlmostEqual(self.metric("sequence.operations.refined.conditional.f1")["value"], 1.0)
        self.assertAlmostEqual(self.metric("sequence.operations.resolved.conditional.precision")["value"], 0.0)
        self.assertTrue(self.metric("sequence.operations.resolved.conditional.f1")["zero_division"],
                        "no resolution was claimed or expected, which is not the same as being wrong")
        added = self.metric("sequence.operations.added.conditional.f1")
        self.assertAlmostEqual(added["value"], 0.0, msg="S2 invents an addition where the gold persists")
        self.assertAlmostEqual(self.metric("sequence.operations.persisted.conditional.f1")["value"], 0.0)

    def test_the_operation_tuple_is_compared_whole(self):
        self.assertAlmostEqual(self.metric("sequence.operations.conditional.strict_exact")["value"], 2 / 3)
        self.assertAlmostEqual(self.metric("sequence.operations.end_to_end.strict_exact")["value"], 2 / 4)

    def test_a_model_can_be_consistent_with_itself_while_disagreeing_with_the_gold(self):
        self.assertAlmostEqual(self.metric("sequence.operations.conditional.self_consistent")["value"], 1.0)
        self.assertAlmostEqual(self.metric("sequence.operations.conditional.strict_exact")["value"], 2 / 3)
        diagnostics = self.result["conditions"]["A"]["diagnostics"]["sequences"]
        self.assertEqual(diagnostics["self_consistent"], 3)

    def test_an_inconsistent_model_trajectory_is_reported(self):
        rows = fixture_rows()
        # S1 drops the chapter it held at W1 without naming any removal.
        rows[1]["pred_operations"] = [operation("added", [], [CNY])]
        result = metrics.all_metrics(rows)
        self.assertAlmostEqual(value(result, "A", "sequence.operations.conditional.self_consistent")["value"], 2 / 3)

    def test_direction_is_defined_only_between_two_ordered_gold_bands(self):
        direction = self.metric("sequence.engagement.conditional.direction_exact")
        self.assertAlmostEqual(direction["value"], 1.0)
        self.assertEqual(direction["denominator"], [2.0], "S4 has no ordered gold and S3 is unevaluable")
        transitions = self.result["conditions"]["A"]["diagnostics"]["sequences"]["insufficient_transitions"]
        self.assertEqual(transitions["engagement"], {"insufficient_evidence->insufficient_evidence": 1})

    def test_a_wrong_direction_is_caught(self):
        rows = fixture_rows()
        rows[2]["gold"]["engagement"], rows[3]["gold"]["engagement"] = "low", "moderate"
        rows[2]["pred"]["engagement"], rows[3]["pred"]["engagement"] = "low", "low"
        for n in (2, 3):
            rows[n]["exact"]["engagement"] = int(rows[n]["gold"]["engagement"] == rows[n]["pred"]["engagement"])
        result = metrics.all_metrics(rows)
        direction = value(result, "A", "sequence.engagement.conditional.direction_exact")
        self.assertAlmostEqual(direction["value"], 1 / 2, msg="S1 holds steady correctly, S2 misses a rise")

    def test_sequences_without_any_update_are_counted_rather_than_hidden(self):
        diagnostics = self.result["conditions"]["A"]["diagnostics"]["sequences"]
        self.assertEqual(diagnostics["gold_no_operations"], 1, "only S4 has no gold operation at all")
        self.assertEqual(diagnostics["gold_no_knowledge_change"], 2,
                         "S1 refines and S3 resolves; S2 only persists and S4 does nothing")
        self.assertEqual(diagnostics["model_no_knowledge_change"], 2, "S3 predicts nothing and S4 has nothing")
        self.assertEqual(diagnostics["operations"]["refined"], {"gold": 1, "pred": 1})
        self.assertEqual(diagnostics["operations"]["resolved"], {"gold": 1, "pred": 0})
        self.assertEqual(diagnostics["failed_pairs"]["knowledge_weakness"], 1)
        self.assertEqual(diagnostics["empty_second_week"], 1)

    def test_the_correction_operation_is_never_merged_into_knowledge_change(self):
        rows = fixture_rows()
        rows[3]["gold_operations"] = [operation("prior_inference_correction", [CHA], [])]
        rows[3]["pred_operations"] = [operation("prior_inference_correction", [CHA], [])]
        result = metrics.all_metrics(rows)
        self.assertAlmostEqual(
            value(result, "A", "sequence.operations.prior_inference_correction.conditional.f1")["value"], 1.0)
        change = value(result, "A", "sequence.operations.knowledge_change.conditional.f1")
        self.assertTrue(change["zero_division"], "a state correction is not a student knowledge change")


class BootstrapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = metrics.all_metrics(bootstrap_rows())
        cls.metric = value(cls.result, "A", "all.mastery.end_to_end.exact")

    def test_the_draw_is_reproducible_and_records_what_produced_it(self):
        again = metrics.all_metrics(bootstrap_rows())
        bootstrap = self.result["bootstrap"]
        self.assertEqual(bootstrap["seed"], 20260911)
        self.assertEqual(bootstrap["repeats"], 10000)
        self.assertEqual(bootstrap["generator"], "PCG64")
        self.assertEqual(bootstrap["cluster_unit"], "student_sequence")
        self.assertEqual(bootstrap["method"], "linear")
        self.assertTrue(bootstrap["numpy_version"])
        self.assertEqual(bootstrap, again["bootstrap"])
        self.assertEqual(self.metric["ci95"], value(again, "A", "all.mastery.end_to_end.exact")["ci95"])

    def test_a_student_s_two_weeks_are_always_resampled_together(self):
        # Each sequence contributes two identical weeks, so a replicate can only land on a
        # quarter. An independent draw over the 8 windows would produce eighths.
        observed = set(self.replicates())
        self.assertTrue(observed <= {0.0, 0.25, 0.5, 0.75, 1.0}, sorted(observed)[:8])
        self.assertIn(0.25, observed)
        self.assertNotIn(0.125, observed)
        self.assertAlmostEqual(self.metric["value"], 0.5)

    def replicates(self):
        import numpy as np
        rows = bootstrap_rows()
        sequences = sorted({r["sequence_id"] for r in rows})
        engine = metrics.Contributions(sequences)
        metrics.week_metrics(engine, "all", rows)
        generator = np.random.Generator(np.random.PCG64(metrics.SEED))
        indices = generator.integers(0, len(sequences), size=(metrics.REPEATS, len(sequences)))
        weights = np.zeros((metrics.REPEATS, len(sequences)))
        np.add.at(weights, (np.arange(metrics.REPEATS)[:, None], indices), 1)
        return engine.calculate(weights)["all.mastery.end_to_end.exact"]["value"]

    def test_every_condition_is_compared_on_the_same_draw(self):
        rows = bootstrap_rows("A") + bootstrap_rows("B")
        result = metrics.all_metrics(rows)
        own = value(result, "A", "all.mastery.end_to_end.exact")
        self.assertNotEqual(own["ci95"][0], own["ci95"][1],
                            "the metric must vary across students for the pairing to mean anything")
        difference = result["paired_differences"]["A_minus_B"]["all.mastery.end_to_end.exact"]
        self.assertEqual(difference["value"], 0.0)
        self.assertEqual(difference["ci95"], [0.0, 0.0],
                         "identical conditions differ by exactly zero in every shared replicate")
        self.assertEqual(difference["valid_replicates"], metrics.REPEATS)

    def test_the_same_index_set_reaches_every_condition(self):
        # Two conditions that disagree on exactly one student: with a shared draw the
        # difference tracks how often that student was resampled, so it can only land on
        # multiples of a quarter. Independent draws would produce other values.
        rows = bootstrap_rows("A")
        other = copy.deepcopy(bootstrap_rows("B"))
        for record in other:
            if record["sequence_id"] == "T1":
                record["pred"]["mastery"] = "low"
                record["exact"]["mastery"] = 0
        result = metrics.all_metrics(rows + other)
        difference = result["paired_differences"]["A_minus_B"]["all.mastery.end_to_end.exact"]
        self.assertAlmostEqual(difference["value"], 0.25)
        for bound in difference["ci95"]:
            self.assertAlmostEqual(bound * 4, round(bound * 4),
                                   msg="a shared draw moves both conditions by the same student count")

    def test_a_real_difference_survives_the_shared_draw(self):
        rows = bootstrap_rows("A") + bootstrap_rows("B", flip=True)
        result = metrics.all_metrics(rows)
        difference = result["paired_differences"]["A_minus_B"]["all.mastery.end_to_end.exact"]
        self.assertEqual(difference["value"], 0.0, "both conditions are right on half the students")
        low, high = difference["ci95"]
        self.assertLess(low, 0.0)
        self.assertGreater(high, 0.0)

    def test_undefined_replicates_are_dropped_and_never_filled_in(self):
        rows = bootstrap_rows()
        for record in rows:
            if record["sequence_id"] != "T1":
                record["gold"]["knowledge_weakness"] = "no_observed_weakness"
                record["gold_items"], record["gold_labels"] = [], []
                record["jaccard"] = None
                record["exact"]["knowledge_weakness"] = int(
                    record["pred"]["knowledge_weakness"] == "no_observed_weakness")
        result = metrics.all_metrics(rows)
        jaccard = value(result, "A", "all.kw.conditional.identified_jaccard")
        self.assertIsNotNone(jaccard["value"], "one student still carries an identified gold")
        self.assertLess(jaccard["valid_replicates"], metrics.REPEATS,
                        "replicates that never drew that student are undefined, not zero")
        self.assertGreater(jaccard["valid_replicates"], 0)
        self.assertIsNone(jaccard["ci95"])
        self.assertEqual(jaccard["ci_reason"], "fewer_than_9500_valid_replicates")

    def test_a_numeric_zero_is_kept_rather_than_dropped(self):
        rows = bootstrap_rows(flip=True)
        result = metrics.all_metrics(rows)
        exact = value(result, "A", "all.mastery.end_to_end.exact")
        self.assertEqual(exact["valid_replicates"], metrics.REPEATS)
        self.assertIsNotNone(exact["ci95"])

    def test_no_evaluable_record_is_null_while_a_zero_denominator_is_zero(self):
        # Spec 11.1 freezes both conventions and they are not the same convention.
        empty = [row("A", sequence, week, ("low", "low"), ("high", "high"), ("identified", "identified"),
                     [item(CHA)], [item(CHA)], conditional=NONE_VALID)
                 for sequence in ("U1", "U2") for week in (1, 2)]
        nothing_evaluable = value(metrics.all_metrics(empty), "A",
                                  "sequence.operations.added.conditional.f1")
        self.assertIsNone(nothing_evaluable["value"], "no evaluable record means null, not zero")
        self.assertEqual(nothing_evaluable["available"], [0.0])
        self.assertFalse(nothing_evaluable["zero_division"])
        zero_denominator = value(metrics.all_metrics(fixture_rows()), "A",
                                 "sequence.operations.resolved.conditional.f1")
        self.assertEqual(zero_denominator["value"], 0.0, "evaluable records with an empty class score zero")
        self.assertTrue(zero_denominator["zero_division"])
        self.assertGreater(zero_denominator["available"][0], 0)

    def test_a_metric_with_no_eligible_record_is_null_and_says_why(self):
        undefined = value(self.result, "A", "scene.chapter_refinement.kw_sequence_exact")
        self.assertIsNone(undefined["value"])
        self.assertIsNone(undefined["ci95"])
        self.assertEqual(undefined["ci_reason"], "point_undefined")
        self.assertEqual(undefined["undefined_reason"], "no_eligible_records")

    def test_every_condition_must_carry_the_same_population(self):
        rows = bootstrap_rows("A") + bootstrap_rows("B")[:-2]
        with self.assertRaisesRegex(ValueError, "same complete sequence population"):
            metrics.all_metrics(rows)

    def test_a_half_sequence_is_refused(self):
        with self.assertRaisesRegex(ValueError, "both timepoints"):
            metrics.all_metrics(bootstrap_rows()[:-1])


class ScenesTest(unittest.TestCase):
    def scene(self, sequence, names, **overrides):
        return {"sequence_id": sequence, "scenes": list(names), "source": "human",
                "fixed_before_model": True, "annotator_id": "Yichen Cao",
                "fixed_at": "2026-09-12T00:00:00Z", **overrides}

    def manifest(self, **per_sequence):
        return [self.scene(sequence, per_sequence.get(sequence, ())) for sequence in ("S1", "S2", "S3", "S4")]

    def test_a_scene_class_with_no_real_case_is_reported_as_zero(self):
        result = metrics.all_metrics(fixture_rows(), scenes=self.manifest(S1=["chapter_refinement"]))
        scenes = result["scenes"]
        self.assertEqual(scenes["status"], "human_fixed")
        self.assertEqual(scenes["support"]["chapter_refinement"], 1)
        self.assertEqual(scenes["support"]["counter_evidence_resolution"], 0)
        self.assertIsNone(value(result, "A", "scene.counter_evidence_resolution.kw_sequence_exact")["value"])
        self.assertAlmostEqual(value(result, "A", "scene.chapter_refinement.kw_sequence_exact")["value"], 1.0)
        self.assertIn("synthetic case never", scenes["note"])

    def test_the_manifest_must_label_every_sequence_including_the_empty_ones(self):
        with self.assertRaisesRegex(ValueError, "explicitly label every sequence"):
            metrics.all_metrics(fixture_rows(), scenes=[self.scene("S1", ["chapter_refinement"])])

    def test_a_scene_not_fixed_by_a_person_before_the_run_is_refused(self):
        for broken in ({"fixed_before_model": False}, {"source": "model"},
                       {"annotator_id": ""}, {"fixed_at": None}):
            with self.subTest(broken=broken):
                manifest = self.manifest(S1=["chapter_refinement"])
                manifest[0].update(broken)
                with self.assertRaises(ValueError):
                    metrics.all_metrics(fixture_rows(), scenes=manifest)

    def test_an_unknown_scene_name_or_sequence_is_refused(self):
        manifest = self.manifest(S1=["invented_scene"])
        with self.assertRaisesRegex(ValueError, "Unknown or unreviewed evidence scene"):
            metrics.all_metrics(fixture_rows(), scenes=manifest)
        synthetic = self.manifest() + [self.scene("DY801", ["chapter_refinement"])]
        with self.assertRaisesRegex(ValueError, "unique, human-fixed"):
            metrics.all_metrics(fixture_rows(), scenes=synthetic)

    def test_an_unannotated_run_says_so_instead_of_implying_coverage(self):
        scenes = metrics.all_metrics(fixture_rows())["scenes"]
        self.assertEqual(scenes["status"], "not_annotated")
        self.assertEqual(scenes["support"], {name: 0 for name in metrics.SCENES})


class AuditTest(unittest.TestCase):
    def rows(self):
        rows = fixture_rows()
        rows[1]["human_audit_required"] = [
            {"code": "operation_evidence_requires_human_review", "path": "/kw_update_records/0",
             "operation": "refined"}]
        rows[3]["human_audit_required"] = [
            {"code": "support_sufficiency_requires_human_review",
             "path": "/knowledge_weakness/active_items/0", "item_id": CHA}]
        return rows

    def queue(self, rows, evidence_audit=None):
        # The queue alone; all_metrics would also run the 10,000-draw bootstrap.
        return metrics.audit_report(rows, metrics.sequences_of(rows), evidence_audit)

    def audit(self, sequence, path, verdict="supported", **overrides):
        return {"condition_id": "A", "sequence_id": sequence, "update_index": 2, "path": path,
                "verdict": verdict, "source": "human", "annotator_id": "Yichen Cao", **overrides}

    def test_the_queue_covers_every_change_plus_a_sample_of_no_change_controls(self):
        report = self.queue(self.rows())
        self.assertEqual(report["required_targets"], 4, "two emitted judgements plus two controls")
        self.assertEqual(report["no_change_controls"], 2, "S3 and S4 claimed no knowledge change")
        self.assertEqual(report["pending_targets"], 4)
        self.assertIn("never selected by disagreement", report["selection"])
        controls = {(entry["sequence_id"], entry["path"]) for entry in report["queue"]
                    if entry["path"].endswith("no_change_control")}
        self.assertEqual({sequence for sequence, _ in controls}, {"S3", "S4"})

    def test_the_control_sample_is_seeded_and_blind_to_the_gold(self):
        rows = self.rows()
        first = self.queue(rows)["queue"]
        for record in rows:
            record["gold"]["knowledge_weakness"] = "no_observed_weakness"
            record["gold_items"], record["gold_labels"], record["jaccard"] = [], [], None
        second = self.queue(rows)["queue"]
        controls = lambda queue: sorted(entry["sequence_id"] for entry in queue
                                        if entry["path"].endswith("no_change_control"))
        self.assertEqual(controls(first), controls(second),
                         "moving the gold must not move which controls a person reviews")

    def test_a_larger_pool_is_sampled_down_to_the_frozen_size(self):
        sequence_rows = [{"condition_id": "A", "sequence_id": f"S{n:03d}", "pred_ops": set()}
                         for n in range(50)]
        chosen = metrics.no_change_controls(sequence_rows)
        self.assertEqual(len(chosen), metrics.NO_CHANGE_CONTROLS)
        self.assertEqual(chosen, metrics.no_change_controls(sequence_rows), "the draw is fixed")
        self.assertEqual(len(set(chosen)), len(chosen))

    def test_a_reviewed_target_leaves_the_queue_and_its_errors_are_counted(self):
        rows = self.rows()
        report = self.queue(rows, evidence_audit=[
            self.audit("S1", "/kw_update_records/0", "unsupported", error_types=["fabricated_reason"])])
        self.assertEqual(report["reviewed_targets"], 1)
        self.assertEqual(report["pending_targets"], 3)
        self.assertEqual(report["error_types"], {"fabricated_reason": 1})

    def test_an_audit_never_moves_a_primary_metric(self):
        rows = self.rows()
        plain = metrics.all_metrics(rows)
        audited = metrics.all_metrics(rows, evidence_audit=[
            self.audit("S1", "/kw_update_records/0", "unsupported", error_types=["fabricated_reason"])])
        self.assertFalse(audited["human_evidence_audit"]["changes_primary_metrics"])
        self.assertEqual(plain["conditions"]["A"]["metrics"], audited["conditions"]["A"]["metrics"])

    def test_an_audit_must_name_an_emitted_target_a_person_and_a_known_verdict(self):
        rows = self.rows()
        for broken in (self.audit("S1", "/kw_update_records/9"),
                       self.audit("S2", "/kw_update_records/0"),
                       self.audit("S1", "/kw_update_records/0", source="model"),
                       self.audit("S1", "/kw_update_records/0", annotator_id=None)):
            with self.subTest(broken=broken["path"]):
                with self.assertRaisesRegex(ValueError, "uniquely identify an emitted review target"):
                    self.queue(rows, evidence_audit=[broken])
        with self.assertRaisesRegex(ValueError, "Unknown human audit verdict"):
            self.queue(rows, evidence_audit=[self.audit("S1", "/kw_update_records/0", "looks fine")])
        duplicate = self.audit("S1", "/kw_update_records/0")
        with self.assertRaisesRegex(ValueError, "uniquely identify an emitted review target"):
            self.queue(rows, evidence_audit=[duplicate, copy.deepcopy(duplicate)])


if __name__ == "__main__":
    unittest.main()
