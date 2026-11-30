"""Window contributions, fixed-class metrics and reproducible percentile CI."""
import numpy as np

from .evaluation import FIELDS, LABELS


def features(rows):
    data = {"n": [], "runtime": [], "schema_failure": [], "schema": [], "global": [], "global_ok": [], "all_ok": [],
            "identified": [], "identified_valid": [], "joint": [], "jaccard": []}
    for f in FIELDS:
        for key in ("valid", "semantic", "exact"):
            data[f + "." + key] = []
    for c in LABELS["knowledge_weakness"]:
        for variant in ("conditional", "end_to_end"):
            for k in ("tp", "fp", "fn"):
                data[f"status.{variant}.{c}.{k}"] = []
    for k in ("tp", "fp", "fn"):
        for variant in ("conditional", "end_to_end"):
            data[f"labels.{variant}.{k}"] = []
    for r in rows:
        kw = r["conditional"]["knowledge_weakness"]
        basic = {"n": 1, "runtime": r["terminal_status"] == "runtime_failure",
                 "schema_failure": r["terminal_status"] in ("parse_failure", "schema_failure"),
                 "schema": r["schema_ok"], "global": r["schema_ok"] and not r["global_ok"],
                 "global_ok": r["global_ok"], "all_ok": all(r["conditional"].values()),
                 "identified": r["gold"]["knowledge_weakness"] == "identified",
                 "identified_valid": kw and r["gold"]["knowledge_weakness"] == "identified",
                 "joint": r["joint"], "jaccard": r["jaccard"] or 0}
        for key, value in basic.items():
            data[key].append(value)
        for f in FIELDS:
            data[f + ".valid"].append(r["conditional"][f])
            data[f + ".semantic"].append(r["global_ok"] and r["semantic_ok"][f] is False)
            data[f + ".exact"].append(r["exact"][f])
        for variant in ("conditional", "end_to_end"):
            include = kw or variant == "end_to_end"
            for k in ("tp", "fp", "fn"):
                data[f"labels.{variant}.{k}"].append(r[k] if include else 0)
            for c in LABELS["knowledge_weakness"]:
                g, p = r["gold"]["knowledge_weakness"], r["pred"]["knowledge_weakness"]
                for k, v in {"tp": g == c and p == c, "fp": g != c and p == c, "fn": g == c and p != c}.items():
                    data[f"status.{variant}.{c}.{k}"].append(include and v)
    return {key: np.asarray(value, dtype=float) for key, value in data.items()}


def calculations(s):
    result = {}
    def ratio(name, a, b, reason="zero_denominator", zero=False, available=None):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
        value = np.divide(a, b, out=np.full_like(a, 0 if zero else np.nan), where=b != 0)
        applied = (b == 0) & zero
        if available is not None:
            present = np.asarray(available) > 0
            value = np.where(present, value, np.nan)
            applied = applied & present
        result[name] = {"value": value, "numerator": a, "denominator": b,
                        "reason": reason, "zero": applied}
    for k in ("runtime", "schema_failure", "schema", "all_ok"):
        ratio(k + "_rate", s[k], s["n"])
    ratio("global_semantic_per_schema", s["global"], s["schema"])
    ratio("global_semantic_per_all", s["global"], s["n"])
    for f in FIELDS:
        ratio(f + ".evaluability", s[f + ".valid"], s["n"])
        ratio(f + ".semantic_per_global_valid", s[f + ".semantic"], s["global_ok"])
        ratio(f + ".semantic_per_all", s[f + ".semantic"], s["n"])
        ratio(f + ".conditional_accuracy", s[f + ".exact"], s[f + ".valid"], "no_evaluable_records")
        ratio(f + ".end_to_end_accuracy", s[f + ".exact"], s["n"])
    kw = s["knowledge_weakness.valid"]
    for variant, denom in (("conditional", kw), ("end_to_end", s["n"])):
        ratio(variant + ".joint", s["joint"], denom, "no_evaluable_records")
        jd = s["identified_valid"] if variant == "conditional" else s["identified"]
        ratio(variant + ".jaccard", s["jaccard"], jd, "no_gold_identified")
        tp, fp, fn = (s[f"labels.{variant}.{k}"] for k in ("tp", "fp", "fn"))
        for name, a, b in (("precision", tp, tp + fp), ("recall", tp, tp + fn), ("micro_f1", 2 * tp, 2 * tp + fp + fn)):
            ratio(f"{variant}.label_{name}", a, b, "no_evaluable_records", zero=True, available=denom)
        f1s = []
        for c in LABELS["knowledge_weakness"]:
            tp, fp, fn = (s[f"status.{variant}.{c}.{k}"] for k in ("tp", "fp", "fn"))
            b = 2 * tp + fp + fn
            f1s.append(np.divide(2 * tp, b, out=np.zeros_like(np.asarray(b, dtype=float)), where=b != 0))
        ratio(variant + ".status_macro_f1", sum(f1s), np.asarray(3.), "no_evaluable_records", available=denom)
    return result


def interval(values, defined=True):
    finite = np.isfinite(values)
    valid = int(finite.sum())
    reason = "undefined_point_estimate" if not defined else "insufficient_valid_bootstrap" if valid < 9500 else None
    return {"ci95": None if reason else np.quantile(values[finite], [.025, .975], method="linear").tolist(),
            "ci_reason": reason, "bootstrap_requested": 10000, "bootstrap_valid": valid,
            "bootstrap_invalid": int(len(values) - valid)}


def summarize(rows, seed):
    rows = sorted(rows, key=lambda row: row["annotation_item"])
    data = features(rows)
    sums = {k: v.sum() for k, v in data.items()}
    point = calculations(sums)
    indices = np.random.Generator(np.random.PCG64(seed)).integers(0, len(rows), size=(10000, len(rows)))
    boot = calculations({k: v[indices].sum(axis=1) for k, v in data.items()})
    metrics = {}
    for name, item in point.items():
        defined = bool(np.isfinite(item["value"]))
        ci = interval(boot[name]["value"], defined)
        invalid = ci["bootstrap_invalid"]
        metrics[name] = {"value": float(item["value"]) if defined else None,
                         "numerator": float(item["numerator"]), "denominator": float(item["denominator"]),
                         "reason": None if defined else item["reason"], "zero_division_applied": bool(item["zero"]),
                         **ci, "bootstrap_invalid_reasons": {item["reason"]: invalid} if invalid else {}}
    matrices = {}
    for f, labels in LABELS.items():
        matrices[f] = {}
        for variant in ("conditional", "end_to_end"):
            columns = labels if variant == "conditional" else labels + ["__invalid__"]
            matrix = [[0] * len(columns) for _ in labels]
            for row in rows:
                if variant == "end_to_end" or row["conditional"][f]:
                    matrix[labels.index(row["gold"][f])][columns.index(row["pred"][f])] += 1
            matrices[f][variant] = {"gold_rows": labels, "prediction_columns": columns, "counts": matrix}
    counts = {k: float(v) for k, v in sums.items()}
    per_class = {}
    for variant in ("conditional", "end_to_end"):
        per_class[variant] = {}
        for c in LABELS["knowledge_weakness"]:
            tp, fp, fn = (counts[f"status.{variant}.{c}.{k}"] for k in ("tp", "fp", "fn"))
            per_class[variant][c] = {"tp": tp, "fp": fp, "fn": fn,
                                     "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0}
    return {"metrics": metrics, "counts": counts, "status_per_class": per_class,
            "invalid_kw_count": len(rows) - int(sums["knowledge_weakness.valid"]),
            "confusion_matrices": matrices,
            "bootstrap": {"seed": seed, "repeats": 10000, "numpy_version": np.__version__,
                          "generator": "PCG64", "method": "linear"}}


def all_metrics(rows):
    groups = {"all": rows,
              "attack_and_validation": [r for r in rows if r["set_role"] == "attack_and_validation"],
              "validation_only": [r for r in rows if r["set_role"] == "validation_only"]}
    return {name: summarize(group, seed) if group else {"reason": "empty_stratum", "metrics": {}}
            for (name, group), seed in zip(groups.items(), (20260908, 20260909, 20260910))}
