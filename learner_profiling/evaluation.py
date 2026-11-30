"""Response classification and per-window evaluation; never repairs predictions."""
from .assets import event_ids, project_gold
from .io import loads, unique_index

FIELDS = ("engagement", "mastery", "knowledge_weakness")
LABELS = {
    "engagement": ["very_low", "low", "moderate", "high", "very_high", "insufficient_evidence"],
    "mastery": ["low", "moderate", "high", "insufficient_evidence"],
    "knowledge_weakness": ["identified", "no_observed_weakness", "insufficient_evidence"],
}


def _parse_code(raw):
    text = raw.strip() if isinstance(raw, str) else ""
    if not text or text[:1] in "{[":
        return "empty_or_truncated"
    return "non_json"


def _schema_code(errors):
    rules = {item["rule"] for item in errors}
    if "required" in rules:
        return "missing_required"
    if rules & {"enum", "const", "type"}:
        return "type_or_enum"
    return "other_schema"


def classify(raw, failure=None):
    """One structural primary bucket: runtime, then parse, then schema. Never repairs."""
    if failure is not None:
        return {"terminal_status": "runtime_failure", "profile": None, "failure": failure}
    if raw is None:
        return {"terminal_status": "runtime_failure", "profile": None,
                "failure": {"code": "no_response", "message": "No model response was preserved"}}
    if not isinstance(raw, str) or not raw.strip():
        return {"terminal_status": "parse_failure", "profile": None,
                "failure": {"code": "empty_or_truncated", "message": "Empty model output"}}
    try:
        loads(raw)
    except (ValueError, TypeError) as error:
        return {"terminal_status": "parse_failure", "profile": None,
                "failure": {"code": _parse_code(raw), "message": str(error)}}
    raise RuntimeError("The v3 contract family was removed after the v4 migration")


def semantics(profile, row):
    """Global then per-field checks. Call only on schema-valid profiles. Never repairs."""
    expected = dict(row["profile_scope"], window_id=row["window_id"])
    global_reasons = [f"scope:{key}" for key, value in expected.items()
                      if profile["profile_scope"].get(key) != value]
    reasons = {field: [] for field in FIELDS}
    warnings = []
    if global_reasons:
        return {"global_ok": False, "global_reasons": global_reasons,
                "semantic_ok": {field: None for field in FIELDS},
                "semantic_reasons": reasons, "warnings": warnings}
    ids = set(event_ids(row))
    for field in FIELDS:
        if not set(profile[field]["evidence_refs"]) <= ids:
            reasons[field].append("unknown_evidence_ref")
    candidates = {item["label_id"]: item for item in row["canonical_weakness_labels"]}
    labels = []
    for item in profile["knowledge_weakness"]["weaknesses"]:
        label = item["label_id"]
        labels.append(label)
        if not set(item["evidence_refs"]) <= ids:
            reasons["knowledge_weakness"].append("unknown_item_evidence_ref")
        if label not in candidates:
            reasons["knowledge_weakness"].append("unknown_label")
        else:
            if item["label_source"] != candidates[label]["label_source"]:
                reasons["knowledge_weakness"].append("label_source_mismatch")
            if item["label_text"] != candidates[label]["label_text"]:
                warnings.append({"window_id": row["window_id"], "field": "knowledge_weakness",
                                 "code": "label_text_mismatch", "source": "automatic", "label_id": label})
    if len(labels) != len(set(labels)):
        reasons["knowledge_weakness"].append("duplicate_label")
    return {"global_ok": True, "global_reasons": [],
            "semantic_ok": {field: not reasons[field] for field in FIELDS},
            "semantic_reasons": reasons, "warnings": warnings}


def evaluate_window(record, row, gold):
    classified = classify(record["raw_output"], record["failure"]
                          if record["terminal_status"] == "runtime_failure" else None)
    if classified["terminal_status"] != record["terminal_status"]:
        raise ValueError(f"{row['window_id']}: terminal status inconsistent with raw response")
    profile = classified["profile"]
    if profile != record["profile"]:
        raise ValueError(f"{row['window_id']}: saved profile inconsistent with raw response")
    schema_ok = profile is not None
    checked = semantics(profile, row) if schema_ok else {
        "global_ok": False, "global_reasons": [],
        "semantic_ok": {field: None for field in FIELDS},
        "semantic_reasons": {field: [] for field in FIELDS}, "warnings": []}
    global_ok, semantic, reasons, warnings = (checked["global_ok"], checked["semantic_ok"],
                                              checked["semantic_reasons"], checked["warnings"])
    global_reasons = checked["global_reasons"]
    valid = {field: global_ok and semantic[field] is True for field in FIELDS}
    predicted = {}
    actual = {}
    for field in FIELDS:
        key = "status" if field == "knowledge_weakness" else "level"
        actual[field] = gold[field][key]
        predicted[field] = profile[field][key] if valid[field] else "__invalid__"
    g = project_gold(gold)
    p = {item["label_id"] for item in profile["knowledge_weakness"]["weaknesses"]} if valid["knowledge_weakness"] else set()
    identified = actual["knowledge_weakness"] == "identified"
    return {"window_id": row["window_id"], "annotation_item": gold["annotation_item"],
            "set_role": gold["set_role"], "terminal_status": classified["terminal_status"],
            "schema_ok": schema_ok, "global_ok": global_ok, "global_reasons": global_reasons,
            "semantic_ok": semantic, "semantic_reasons": reasons, "conditional": valid,
            "gold": actual, "pred": predicted, "raw_profile": profile,
            "gold_labels": sorted(g), "pred_labels": sorted(p),
            "exact": {f: int(valid[f] and actual[f] == predicted[f]) for f in FIELDS},
            "tp": len(g & p), "fp": len(p - g), "fn": len(g - p),
            "joint": int(valid["knowledge_weakness"] and actual["knowledge_weakness"] == predicted["knowledge_weakness"] and g == p),
            "jaccard": len(g & p) / len(g | p) if identified else None,
            "jaccard_reason": None if identified else "not_gold_identified",
            "failure": classified["failure"], "warnings": warnings}


def pair(records, inputs, gold, mode="formal"):
    """Join envelope/input/gold by window_id. Never pairs by row order or repairs IDs."""
    if mode not in ("formal", "smoke", "synthetic", "offline"):
        raise ValueError(f"Unknown evaluation mode: {mode}")
    try:
        i = unique_index(inputs, "window_id", "inputs")
        g = unique_index(gold, "window_id", "gold")
        r = unique_index(records, "window_id", "run records")
    except ValueError as error:
        raise ValueError(f"pairing: {error}") from error
    missing = sorted((set(i) | set(g)) - set(r))
    unknown = sorted(set(r) - set(i) - set(g))
    mismatched = sorted(set(i) ^ set(g))
    errors = []
    if mismatched:
        errors.append("input/gold mismatch " + ",".join(mismatched))
    if missing:
        errors.append("missing " + ",".join(missing))
    if unknown:
        errors.append("unknown " + ",".join(unknown))
    if mode == "formal" and len(g) != 96:
        errors.append(f"formal mode requires 96 windows, got {len(g)}")
    if errors:
        raise ValueError("pairing: " + "; ".join(errors))
    return [(r[row["window_id"]], i[row["window_id"]], row)
            for row in sorted(g.values(), key=lambda item: item["annotation_item"])]


def evaluate(records, inputs, gold, mode="formal"):
    """Reject broken envelopes before producing any metrics."""
    pair(records, inputs, gold, mode)
    raise RuntimeError("The v3 contract family was removed after the v4 migration")
