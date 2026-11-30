"""Ticket 31: per-week and sequence metrics with paired student-cluster bootstrap."""
from collections import Counter
from itertools import combinations

import numpy as np

from .dynamic_evaluation import index, operation_key
from .evaluation import FIELDS, LABELS


SEED, REPEATS, MIN_VALID = 20260911, 10000, 9500
OPERATIONS = ("added", "resolved", "persisted", "refined", "prior_inference_correction")
KNOWLEDGE_CHANGE = ("added", "resolved", "refined")
SCENES = ("cross_week_singleton_add", "counter_evidence_resolution", "chapter_refinement",
          "carry_without_relevant_new_evidence")
GRANULARITIES = ("chapter", "concept", "skill_cluster")
# Frozen before any result: how many no-change sequences a person must review per condition.
NO_CHANGE_CONTROLS = 20


class Contributions:
    """All numerators/denominators aggregate by sequence before resampling.

    Components are ratios; macro F1 is the mean of three fixed-class ratios.
    Availability distinguishes an absent evaluation population from zero division.
    """
    def __init__(self, sequences):
        self.positions = {s: n for n, s in enumerate(sequences)}
        self.columns, self.definitions = [], {}

    def add(self, name, rows, values, zero=False, components=1):
        # values(row) returns (numerator, denominator, available) per component.
        columns = np.zeros((len(self.positions), components * 3), dtype=float)
        for row in rows:
            columns[self.positions[row["sequence_id"]]] += np.asarray(values(row)).reshape(-1)
        start = len(self.columns)
        self.columns.extend(columns.T)
        self.definitions[name] = (start, components, zero)

    def calculate(self, weights):
        totals = weights @ np.asarray(self.columns).T
        result = {}
        for name, (start, components, zero) in self.definitions.items():
            part = totals[..., start:start + components * 3].reshape(*totals.shape[:-1], components, 3)
            numerator, denominator, available = part[..., 0], part[..., 1], part[..., 2]
            ratios = np.divide(numerator, denominator, out=np.full_like(numerator, 0.0 if zero else np.nan),
                               where=denominator != 0)
            ratios = np.where(available > 0, ratios, np.nan)
            value = np.mean(ratios, axis=-1)
            result[name] = {"value": value, "numerator": numerator, "denominator": denominator,
                            "available": available, "zero_division": np.any((denominator == 0) & (available > 0), axis=-1) & zero}
        return result


def set_counts(gold, predicted):
    return len(gold & predicted), len(predicted - gold), len(gold - predicted)


def set_metrics(engine, prefix, rows, sets, valid):
    for variant in ("conditional", "end_to_end"):
        for measure in ("precision", "recall", "f1"):
            def contribution(row, variant=variant, measure=measure):
                included = valid(row) or variant == "end_to_end"
                gold, predicted = sets(row)
                tp, fp, fn = set_counts(gold, predicted)
                numerator, denominator = {"precision": (tp, tp + fp), "recall": (tp, tp + fn),
                                          "f1": (2 * tp, 2 * tp + fp + fn)}[measure]
                return (numerator if included else 0, denominator if included else 0, int(included))
            engine.add(f"{prefix}.{variant}.{measure}", rows, contribution, zero=True)


def week_metrics(engine, name, rows):
    for bucket in ("runtime_failure", "parse_failure", "schema_failure", "dependency_failure"):
        engine.add(f"{name}.{bucket}_rate", rows, lambda r, b=bucket: (r["terminal_status"] == b, 1, 1))
    engine.add(f"{name}.global_semantic_failure_rate", rows,
               lambda r: (r["schema_ok"] and not r["global_ok"], 1, 1))
    engine.add(f"{name}.source_gap_rate", rows, lambda r: (r["source_gap"] is not None, 1, 1))
    for field in FIELDS:
        engine.add(f"{name}.{field}.evaluability", rows, lambda r, f=field: (r["conditional"][f], 1, 1))
        engine.add(f"{name}.{field}.semantic_failure_rate", rows,
                   lambda r, f=field: (r["global_ok"] and r["semantic_ok"][f] is False, 1, 1))
        for variant in ("conditional", "end_to_end"):
            engine.add(f"{name}.{field}.{variant}.exact", rows,
                       lambda r, f=field, v=variant: (r["exact"][f], int(r["conditional"][f] or v == "end_to_end"),
                                                    int(r["conditional"][f] or v == "end_to_end")))
    for field in ("engagement", "mastery"):
        # Spec 11.1 allows an ordinal distance only where both sides carry an ordered band.
        def ordinal(row, f=field, order=LABELS[field][:-1]):
            defined = row["conditional"][f] and row["gold"][f] in order and row["pred"][f] in order
            distance = abs(order.index(row["pred"][f]) - order.index(row["gold"][f])) if defined else 0
            return (distance, int(defined), int(defined))
        engine.add(f"{name}.{field}.ordinal_distance", rows, ordinal)
    valid = lambda r: r["conditional"]["knowledge_weakness"]
    for variant in ("conditional", "end_to_end"):
        def status(row, v=variant):
            included = valid(row) or v == "end_to_end"
            g, p = row["gold"]["knowledge_weakness"], row["pred"]["knowledge_weakness"]
            return [(2 * int(g == c and p == c) * included,
                     (2 * int(g == c and p == c) + int(g != c and p == c) + int(g == c and p != c)) * included,
                     int(included)) for c in LABELS["knowledge_weakness"]]
        engine.add(f"{name}.kw_status.{variant}.macro_f1", rows, status, zero=True, components=3)
        engine.add(f"{name}.kw.{variant}.joint_exact", rows,
                   lambda r, v=variant: (r["joint"], int(valid(r) or v == "end_to_end"), int(valid(r) or v == "end_to_end")))
        engine.add(f"{name}.kw.{variant}.identified_jaccard", rows,
                   lambda r, v=variant: ((r["jaccard"] or 0) if valid(r) or v == "end_to_end" else 0,
                     int(r["gold"]["knowledge_weakness"] == "identified" and (valid(r) or v == "end_to_end")),
                     int(r["gold"]["knowledge_weakness"] == "identified" and (valid(r) or v == "end_to_end"))))
    def sets(row, granularity=None, projection=False):
        def project(items):
            selected = [i for i in items if granularity is None or i["granularity"] == granularity]
            return {c for i in selected for c in i["source_chapter_ids"]} if projection else {i["item_id"] for i in selected}
        return project(row["gold_items"]), project(row["pred_items"])
    set_metrics(engine, f"{name}.kw.canonical", rows, sets, valid)
    set_metrics(engine, f"{name}.kw.chapter_projection", rows, lambda r: sets(r, projection=True), valid)
    for granularity in GRANULARITIES:
        set_metrics(engine, f"{name}.kw.{granularity}", rows, lambda r, g=granularity: sets(r, g), valid)
        # Correctness among predictions of this granularity is its item precision.
    set_metrics(engine, f"{name}.kw.fine_grained", rows,
                lambda r: tuple({i["item_id"] for i in r[f] if i["granularity"] != "chapter"}
                                for f in ("gold_items", "pred_items")), valid)


def self_consistent(first, second):
    """Do the model's own operations account for the change between its own two profiles?

    Spec 11.2 reports this apart from agreement with the gold: a condition without a
    previous profile can still be asked whether its claimed updates match its own
    trajectory. Refinement is read from the operation, never from a string-set difference.
    """
    before, after = set(first["pred_labels"]), set(second["pred_labels"])
    operations = second["pred_operations"]
    seen, accounted, removed, source_actions = set(), set(), set(), {}
    for op in operations:
        identity = operation_key(op)
        kind, sources, targets = identity[0], set(identity[1]), set(identity[2])
        if (identity in seen or len(sources) != len(op["source_item_ids"])
                or len(targets) != len(op["target_item_ids"]) or not sources <= before
                or not targets <= after or targets & accounted):
            return 0
        seen.add(identity)
        if kind == "added":
            legal = not sources and bool(targets) and not targets & before
        elif kind == "persisted":
            legal = bool(sources) and sources == targets
        elif kind == "refined":
            # The source can remain active for residual evidence, provided another
            # persisted operation accounts for it. Catalogue lineage is checked upstream.
            legal = bool(sources) and bool(targets) and not sources & targets
        elif kind in ("resolved", "prior_inference_correction"):
            legal = bool(sources) and not targets and not sources & after
        else:
            legal = False
        if not legal:
            return 0
        accounted.update(targets)
        if kind in ("refined", "resolved", "prior_inference_correction"):
            removed.update(sources)
        for source in sources:
            source_actions.setdefault(source, set()).add(kind)
    if any(kinds & {"resolved", "prior_inference_correction"} and len(kinds) > 1
           for kinds in source_actions.values()):
        return 0
    return int(accounted == after and (before - after) <= removed)


def sequences_of(rows):
    indexed = index(rows, "metric rows")
    result = []
    for condition, sequence in sorted({(r["condition_id"], r["sequence_id"]) for r in rows}):
        if any((condition, sequence, n) not in indexed for n in (1, 2)):
            raise ValueError("Metrics require both timepoints of every sequence")
        first, second = [indexed[(condition, sequence, n)] for n in (1, 2)]
        valid = {f: first["conditional"][f] and second["conditional"][f] for f in FIELDS}
        result.append({"condition_id": condition, "sequence_id": sequence, "first": first, "second": second,
            "valid": valid, "exact": {f: first["exact"][f] and second["exact"][f] for f in FIELDS},
            "joint": first["joint"] and second["joint"],
            "self_consistent": self_consistent(first, second) if valid["knowledge_weakness"] else 0,
            "gold_ops": {operation_key(o) for o in second["gold_operations"]},
            "pred_ops": {operation_key(o) for o in second["pred_operations"]} if valid["knowledge_weakness"] else set()})
    return result


def sequence_metrics(engine, rows):
    for field in FIELDS:
        engine.add(f"sequence.{field}.evaluability", rows, lambda r, f=field: (r["valid"][f], 1, 1))
        for variant in ("conditional", "end_to_end"):
            engine.add(f"sequence.{field}.{variant}.exact", rows,
                       lambda r, f=field, v=variant: (r["joint"] if f == "knowledge_weakness" else r["exact"][f],
                           int(r["valid"][f] or v == "end_to_end"), int(r["valid"][f] or v == "end_to_end")))
            if field == "knowledge_weakness":
                continue
            def direction(r, f=field, v=variant):
                order = LABELS[f][:-1]
                g = [r[w]["gold"][f] for w in ("first", "second")]
                p = [r[w]["pred"][f] for w in ("first", "second")]
                eligible = all(x in order for x in g) and (r["valid"][f] or v == "end_to_end")
                correct = (eligible and r["valid"][f] and all(x in order for x in p)
                           and np.sign(order.index(g[1]) - order.index(g[0])) == np.sign(order.index(p[1]) - order.index(p[0])))
                return (int(correct), int(eligible), int(eligible))
            engine.add(f"sequence.{field}.{variant}.direction_exact", rows, direction)
    valid = lambda r: r["valid"]["knowledge_weakness"]
    for operation in OPERATIONS:
        set_metrics(engine, f"sequence.operations.{operation}", rows,
                    lambda r, op=operation: tuple({o for o in r[k] if o[0] == op} for k in ("gold_ops", "pred_ops")), valid)
    set_metrics(engine, "sequence.operations.knowledge_change", rows,
                lambda r: tuple({o for o in r[k] if o[0] in ("added", "resolved")} for k in ("gold_ops", "pred_ops")), valid)
    for variant in ("conditional", "end_to_end"):
        engine.add(f"sequence.operations.{variant}.strict_exact", rows,
                   lambda r, v=variant: (int(valid(r) and r["gold_ops"] == r["pred_ops"]),
                                       int(valid(r) or v == "end_to_end"), int(valid(r) or v == "end_to_end")))
        # Agreement with the model's own trajectory, reported apart from agreement with the gold.
        engine.add(f"sequence.operations.{variant}.self_consistent", rows,
                   lambda r, v=variant: (r["self_consistent"], int(valid(r) or v == "end_to_end"),
                                       int(valid(r) or v == "end_to_end")))


def interval(point, repetitions):
    finite = repetitions[np.isfinite(repetitions)]
    reason = "point_undefined" if not np.isfinite(point) else "fewer_than_9500_valid_replicates" if len(finite) < MIN_VALID else None
    return {"ci95": None if reason else np.quantile(finite, [.025, .975], method="linear").tolist(),
            "ci_reason": reason, "valid_replicates": len(finite)}


def scalar(value):
    value = float(value)
    return value if np.isfinite(value) else None


def diagnostics(rows, sequence_rows):
    weeks = {}
    for name, selected in (("W1", [r for r in rows if r["update_index"] == 1]),
                           ("W2", [r for r in rows if r["update_index"] == 2]), ("all", rows)):
        matrices = {}
        for field in FIELDS:
            order = LABELS[field]
            columns = [*order, "__invalid__"]
            matrices[field] = {"rows": order, "columns": columns,
                "end_to_end": [[sum(r["gold"][field] == g and r["pred"][field] == p for r in selected)
                                for p in columns] for g in order],
                "conditional": [[sum(r["conditional"][field] and r["gold"][field] == g and r["pred"][field] == p
                                     for r in selected) for p in columns] for g in order]}
        weeks[name] = {"n": len(selected), "gold_identified": sum(r["gold"]["knowledge_weakness"] == "identified" for r in selected),
            "observation_status": dict(Counter(r["observation_status"] for r in selected)),
            "source_gap": sum(r["source_gap"] is not None for r in selected),
            "invalid": {f: sum(not r["conditional"][f] for r in selected) for f in FIELDS},
            "ordinal_defined": {f: sum(r["conditional"][f] and r["gold"][f] in LABELS[f][:-1]
                                       and r["pred"][f] in LABELS[f][:-1] for r in selected)
                                for f in ("engagement", "mastery")},
            "confusion_matrices": matrices,
            "granularity": {g: {side: sum(i["granularity"] == g for r in selected for i in r[f"{side}_items"])
                                  for side in ("gold", "pred")} for g in GRANULARITIES},
            "no_chapter_mapping": {side: sum(not i["source_chapter_ids"] for r in selected for i in r[f"{side}_items"])
                                   for side in ("gold", "pred")}}
    scored = [r for r in sequence_rows if r["first"]["source_gap"] is None and r["second"]["source_gap"] is None]
    sequences = {"n": len(sequence_rows), "history_reconstruction": sum(r["second"]["history_reconstruction"] for r in sequence_rows),
        "failed_pairs": {f: sum(not r["valid"][f] for r in sequence_rows) for f in FIELDS},
        "source_gap_pairs": len(sequence_rows) - len(scored),
        "operations": {op: {side: sum(sum(o[0] == op for o in r[f"{side}_ops"]) for r in sequence_rows)
                            for side in ("gold", "pred")} for op in OPERATIONS},
        "gold_no_operations": sum(not r["gold_ops"] for r in sequence_rows),
        "gold_no_knowledge_change": sum(not any(o[0] in KNOWLEDGE_CHANGE for o in r["gold_ops"]) for r in sequence_rows),
        "model_no_knowledge_change": sum(not any(o[0] in KNOWLEDGE_CHANGE for o in r["pred_ops"]) for r in sequence_rows),
        "self_consistent": sum(r["self_consistent"] for r in sequence_rows),
        "empty_second_week": sum(r["second"]["observation_status"] == "observed_empty" for r in sequence_rows),
        "insufficient_transitions": {f: dict(Counter(f"{r['first']['gold'][f]}->{r['second']['gold'][f]}" for r in scored
                        if "insufficient_evidence" in (r["first"]["gold"][f], r["second"]["gold"][f]))) for f in ("engagement", "mastery")}}
    return {"weeks": weeks, "sequences": sequences}


def no_change_controls(sequence_rows, size=NO_CHANGE_CONTROLS, seed=SEED):
    """A fixed, seeded sample of sequences whose model output claimed no knowledge change.

    Spec 11.1 forbids reviewing only the cases that disagree with the gold, so this draw
    is blind to the gold: eligibility reads the model's own operations and nothing else.
    """
    eligible = sorted({(row["condition_id"], row["sequence_id"]) for row in sequence_rows
                       if not any(op[0] in KNOWLEDGE_CHANGE for op in row["pred_ops"])})
    by_condition, chosen = {}, []
    for condition, sequence in eligible:
        by_condition.setdefault(condition, []).append(sequence)
    for condition in sorted(by_condition):
        pool = by_condition[condition]
        if len(pool) <= size:
            chosen.extend((condition, sequence) for sequence in pool)
            continue
        generator = np.random.Generator(np.random.PCG64(seed))
        picked = generator.choice(len(pool), size=size, replace=False)
        chosen.extend((condition, pool[n]) for n in sorted(picked))
    return chosen


def audit_report(rows, sequence_rows=(), evidence_audit=None, controls=NO_CHANGE_CONTROLS):
    """Audit annotations flag explanation quality, without relabelling gold or metrics."""
    targets = {(r["condition_id"], r["sequence_id"], r["update_index"], item["path"])
               for r in rows for item in r["human_audit_required"]}
    sampled = no_change_controls(sequence_rows, controls)
    targets |= {(condition, sequence, 2, "/knowledge_weakness/no_change_control")
                for condition, sequence in sampled}
    supplied = evidence_audit or []
    seen, errors = set(), Counter()
    for audit in supplied:
        target = (audit["condition_id"], audit["sequence_id"], audit["update_index"], audit["path"])
        if target not in targets or target in seen or not audit.get("annotator_id") or audit.get("source") != "human":
            raise ValueError("Evidence audit must uniquely identify an emitted review target and a human reviewer")
        if audit.get("verdict") not in ("supported", "unsupported", "uncertain"):
            raise ValueError("Unknown human audit verdict")
        seen.add(target)
        if audit["verdict"] != "supported":
            errors.update(audit.get("error_types") or [audit["verdict"]])
    return {"required_targets": len(targets), "reviewed_targets": len(seen), "pending_targets": len(targets - seen),
            "no_change_controls": len(sampled), "control_sample_size": controls,
            "error_types": dict(errors), "changes_primary_metrics": False,
            "selection": "every add/refine/resolve/correction output plus a seeded sample of "
                         "no-change sequences; never selected by disagreement with the gold",
            "queue": [{"condition_id": c, "sequence_id": s, "update_index": i, "path": p}
                      for c, s, i, p in sorted(targets - seen)]}


def population(rows, sequences, conditions, manifest=None):
    """Spec 11.1: N comes from the frozen plan, never from a window count left in the source."""
    declared = sorted({row["sequence_id"] for row in manifest}) if manifest is not None else None
    if declared is not None and declared != sequences:
        raise ValueError("The evaluated sequences are not the frozen sequence manifest")
    weeks = {"W1": [r for r in rows if r["update_index"] == 1],
             "W2": [r for r in rows if r["update_index"] == 2], "all": rows}
    per_condition = len(sequences)
    return {"sequences": per_condition, "conditions": list(conditions),
            "source": "frozen_sequence_manifest" if declared is not None else "paired_evaluation_rows",
            "timepoints": {name: len(group) // len(conditions) for name, group in weeks.items()},
            "gold_identified": {name: {condition: sum(
                r["gold"]["knowledge_weakness"] == "identified" and r["condition_id"] == condition
                for r in group) for condition in conditions} for name, group in weeks.items()},
            "slots": len(rows)}


def all_metrics(rows, scenes=None, evidence_audit=None, manifest=None, controls=NO_CHANGE_CONTROLS):
    sequence_rows = sequences_of(rows)
    conditions = sorted({r["condition_id"] for r in rows})
    sequences = sorted({r["sequence_id"] for r in rows})
    if len(rows) != len(conditions) * len(sequences) * 2:
        raise ValueError("Every condition must carry the same complete sequence population")
    scene_index = {}
    for scene in scenes or []:
        sequence = scene["sequence_id"]
        if sequence not in sequences or sequence in scene_index or scene.get("source") != "human" or scene.get("fixed_before_model") is not True:
            raise ValueError("Scene labels must be unique, human-fixed before seeing model outputs")
        if not scene.get("annotator_id") or not scene.get("fixed_at") or set(scene["scenes"]) - set(SCENES):
            raise ValueError("Unknown or unreviewed evidence scene")
        scene_index[sequence] = set(scene["scenes"])
    if scenes is not None and set(scene_index) != set(sequences):
        raise ValueError("Supplied scene manifest must explicitly label every sequence, including empty scene lists")
    rng = np.random.Generator(np.random.PCG64(SEED))
    indices = rng.integers(0, len(sequences), size=(REPEATS, len(sequences)))
    weights = np.zeros((REPEATS, len(sequences)))
    np.add.at(weights, (np.arange(REPEATS)[:, None], indices), 1)
    result = {"bootstrap": {"seed": SEED, "repeats": REPEATS, "minimum_valid": MIN_VALID,
        "generator": "PCG64", "numpy_version": np.__version__, "method": "linear", "cluster_unit": "student_sequence",
        "sequence_order": sequences, "shared_across_conditions": True},
        "population": population(rows, sequences, conditions, manifest),
        "conditions": {}, "paired_differences": {},
        "scenes": {"status": "human_fixed" if scenes is not None else "not_annotated",
                   "annotated_sequences": len(scene_index),
                   "support": {s: sum(s in value for value in scene_index.values()) for s in SCENES},
                   "note": "A scene with zero real support is reported as zero; a synthetic case never "
                           "stands in for real evidence."},
        "human_evidence_audit": audit_report(rows, sequence_rows, evidence_audit, controls)}
    estimates, samples = {}, {}
    for condition in conditions:
        selected = [r for r in rows if r["condition_id"] == condition]
        pairs = [r for r in sequence_rows if r["condition_id"] == condition]
        engine = Contributions(sequences)
        for name, group in (("W1", [r for r in selected if r["update_index"] == 1]),
                            ("W2", [r for r in selected if r["update_index"] == 2]), ("all", selected)):
            week_metrics(engine, name, group)
        sequence_metrics(engine, pairs)
        for scene in SCENES:
            subset = [r for r in pairs if scene in scene_index.get(r["sequence_id"], set())]
            engine.add(f"scene.{scene}.kw_sequence_exact", subset,
                       lambda r: (r["joint"], 1, 1))
        point, sampled = engine.calculate(np.ones(len(sequences))), engine.calculate(weights)
        metrics = {}
        for name, estimate in point.items():
            value = estimate["value"]
            metrics[name] = {"value": scalar(value), "numerator": estimate["numerator"].tolist(),
                "denominator": estimate["denominator"].tolist(), "available": estimate["available"].tolist(),
                "undefined_reason": None if np.isfinite(value) else "no_eligible_records",
                "zero_division": bool(estimate["zero_division"]), **interval(value, sampled[name]["value"])}
        result["conditions"][condition] = {"metrics": metrics, "diagnostics": diagnostics(selected, pairs)}
        estimates[condition] = {k: v["value"] for k, v in point.items()}
        samples[condition] = {k: v["value"] for k, v in sampled.items()}
    for a, b in combinations(conditions, 2):
        result["paired_differences"][f"{a}_minus_{b}"] = {name: {
            "value": scalar(estimates[a][name] - estimates[b][name]),
            **interval(estimates[a][name] - estimates[b][name], samples[a][name] - samples[b][name])}
            for name in estimates[a]}
    return result
