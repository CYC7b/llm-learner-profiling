"""Ticket 30: temporal validation and complete, condition-isolated evaluation joins.

Machine-checkable evidence provenance is separate from educational support. The
latter is an audit task, never silently inferred from a valid catalogue ID.
"""
from collections import Counter, defaultdict
from copy import deepcopy

from .dynamic_contracts import (catalogue_index, check_profile, check_reference,
                                check_request, validate_record)
from .dynamic_inputs import CONDITION_MODE, specialise
from .evaluation import FIELDS, LABELS, _parse_code, _schema_code
from .io import loads


def key(row, condition=True):
    fields = ("condition_id", "sequence_id", "update_index") if condition else ("sequence_id", "update_index")
    return tuple(row[field] for field in fields)


def index(rows, name, condition=True):
    result = {}
    for row in rows:
        identity = key(row, condition)
        if identity in result:
            raise ValueError(f"{name}: duplicate slot {identity}")
        result[identity] = row
    return result


def require_valid(row, contract):
    errors = validate_record(row, contract)
    if errors:
        raise ValueError(f"{contract} schema: {errors[:3]}")


def normalize_lineage_arrays(profile):
    """Wire-format only: coerce lineage id fields to arrays before schema check.

    Models sometimes emit null or a bare item id for refined_from / parent_item_ids.
    That is not an educational repair — arrays are the only legal wire type. Returns
    a shallow-copied profile tree when any coercion runs; otherwise the input.
    """
    weakness = profile.get("knowledge_weakness") if isinstance(profile, dict) else None
    items = weakness.get("active_items") if isinstance(weakness, dict) else None
    if not isinstance(items, list):
        return profile
    changed = False
    out_items = []
    for item in items:
        if not isinstance(item, dict):
            out_items.append(item)
            continue
        lineage = item.get("lineage")
        if not isinstance(lineage, dict):
            out_items.append(item)
            continue
        new_lineage = dict(lineage)
        for field in ("refined_from", "parent_item_ids"):
            value = new_lineage.get(field)
            if value is None:
                new_lineage[field] = []
                changed = True
            elif isinstance(value, str):
                new_lineage[field] = [value]
                changed = True
        if new_lineage != lineage:
            item = dict(item)
            item["lineage"] = new_lineage
            changed = True
        out_items.append(item)
    if not changed:
        return profile
    out = dict(profile)
    out_weakness = dict(weakness)
    out_weakness["active_items"] = out_items
    out["knowledge_weakness"] = out_weakness
    return out



def fill_catalogue_projection(profile, catalogue):
    """Wire-format only: echo frozen catalogue chapter/parent projections onto active items.

    Spec requires source_chapter_ids and lineage.parent_item_ids to equal the catalogue
    entry for that item_id. Filling them is metadata echo, not an educational repair.
    Unknown item_ids are left untouched for schema/semantic checks to reject.
    """
    if not isinstance(profile, dict) or catalogue is None:
        return profile
    try:
        index = catalogue_index(catalogue)
    except Exception:
        index = {item["item_id"]: item for item in (catalogue.get("items") or [])}
    weakness = profile.get("knowledge_weakness")
    items = weakness.get("active_items") if isinstance(weakness, dict) else None
    if not isinstance(items, list) or not items:
        return profile
    changed = False
    out_items = []
    for item in items:
        if not isinstance(item, dict):
            out_items.append(item)
            continue
        item_id = item.get("item_id")
        entry = index.get(item_id) if item_id else None
        if not entry:
            out_items.append(item)
            continue
        if entry.get("granularity") == "chapter":
            chapters = [item_id]
        else:
            chapters = list(entry.get("source_chapter_ids") or [])
        parents = list(entry.get("parent_item_ids") or [])
        lineage = dict(item.get("lineage") or {})
        new_item = dict(item)
        if list(new_item.get("source_chapter_ids") or []) != chapters:
            new_item["source_chapter_ids"] = chapters
            changed = True
        if list(lineage.get("parent_item_ids") or []) != parents:
            lineage["parent_item_ids"] = parents
            new_item["lineage"] = lineage
            changed = True
        elif new_item.get("lineage") is None:
            new_item["lineage"] = lineage
            changed = True
        out_items.append(new_item)
    if not changed:
        return profile
    out = dict(profile)
    out_weakness = dict(weakness)
    out_weakness["active_items"] = out_items
    out["knowledge_weakness"] = out_weakness
    return out


def classify(answer, failure=None, catalogue=None):
    if failure is not None:
        return {"terminal_status": "runtime_failure", "profile": None, "failure": failure}
    try:
        profile = loads(answer)
    except (ValueError, TypeError) as error:
        return {"terminal_status": "parse_failure", "profile": None,
                "failure": {"code": _parse_code(answer), "message": str(error)}}
    profile = normalize_lineage_arrays(profile)
    if catalogue is not None:
        profile = fill_catalogue_projection(profile, catalogue)
    errors = validate_record(profile, "output")
    if errors:
        return {"terminal_status": "schema_failure", "profile": None,
                "failure": {"code": _schema_code(errors), "message": "v4 output schema rejected response",
                            "details": errors}}
    return {"terminal_status": "success", "profile": profile, "failure": None}


def operation_key(operation):
    return (operation["operation"], tuple(sorted(operation["source_item_ids"])),
            tuple(sorted(operation["target_item_ids"])))


def ancestors(item_id, catalogue):
    seen, pending = set(), [item_id]
    while pending:
        current = pending.pop()
        entry = catalogue.get(current, {})
        for parent in entry.get("parent_item_ids", []) + entry.get("source_chapter_ids", []):
            if parent != item_id and parent not in seen:
                seen.add(parent)
                pending.append(parent)
    return seen


def lineage_errors(profile, request):
    errors = []
    def fault(code, path, message):
        errors.append({"code": code, "path": path, "message": message})
    catalogue = catalogue_index(request["concept_catalogue"])
    active = {i["item_id"]: i for i in profile["knowledge_weakness"]["active_items"]}
    previous = request["previous_profile"]
    prior = {i["item_id"]: i for i in previous["profile"]["knowledge_weakness"]["active_items"]} if previous else {}
    current = request["profile_scope"]["window_id"]
    events = {}
    windows = list((request["history_evidence"] or {}).get("windows", []))
    windows.append({"window_id": current, "observed_evidence": request["observed_evidence"]})
    for window in windows:
        for group in window["observed_evidence"].values():
            for event in group:
                events[(window["window_id"], event["event_id"])] = event
    refined, targets, actions, seen = defaultdict(set), defaultdict(list), defaultdict(set), set()
    for n, op in enumerate(profile["kw_update_records"]):
        path = f"/kw_update_records/{n}"
        kind, sources, destinations = operation_key(op)
        if (kind, sources, destinations) in seen:
            fault("duplicate_operation", path, "Same normalized operation occurs more than once")
        seen.add((kind, sources, destinations))
        for destination in destinations:
            targets[destination].append(kind)
        for source in sources:
            actions[source].add(kind)
        if kind == "persisted" and sources != destinations:
            fault("persisted_changes_identity", path, "Persistence must keep the same canonical IDs")
        if kind == "added" and previous and set(destinations) & set(prior):
            fault("added_previously_active", path, "An inherited active item cannot be newly added")
        if kind == "refined":
            for destination in destinations:
                refined[destination].update(sources)
                if not set(sources) <= ancestors(destination, catalogue):
                    fault("refinement_not_catalogue_descendant", path,
                          "Refinement sources must be frozen ancestors of every target")
        if kind in ("resolved", "prior_inference_correction"):
            for source in sources:
                # Reference existence is a provenance check, not a support judgement.
                # Even a real error can concern another concept, and a correct answer
                # can have been misread by P1. Correction sufficiency goes to human audit.
                supported = source in prior and any((r["window_id"], r["event_id"]) in events
                                                    for r in prior[source]["support_refs"])
                if kind == "resolved" and source in prior and not supported:
                    fault("unsupported_prior_requires_correction", path,
                          "A prior item with no original source support is an inference correction")
        if kind == "resolved":
            if not any(r["window_id"] == current for r in op["counter_evidence_refs"]):
                fault("resolved_without_current_counter_evidence", path,
                      "Recovery requires relevant new counter-evidence, subject to human review")
            descendants = {t for t in active if set(sources) & ancestors(t, catalogue)}
            if descendants:
                # Spec 5.2: a chapter replaced by its own concept is a refinement, not recovery.
                fault("resolution_replaced_by_descendant", path,
                      f"{sorted(sources)} was removed while {sorted(descendants)} beneath it stayed active")
    for item_id, kinds in targets.items():
        if len(kinds) > 1:
            fault("conflicting_target_operations", "/kw_update_records", f"{item_id}: {kinds}")
    for item_id, kinds in actions.items():
        if kinds & {"resolved", "prior_inference_correction"} and len(kinds) > 1:
            fault("conflicting_source_operations", "/kw_update_records", f"{item_id}: {sorted(kinds)}")
    for n, item in enumerate(profile["knowledge_weakness"]["active_items"]):
        path = f"/knowledge_weakness/active_items/{n}"
        item_id, entry = item["item_id"], catalogue.get(item["item_id"])
        if entry:
            chapters = {item_id} if entry["granularity"] == "chapter" else set(entry["source_chapter_ids"])
            if set(item["source_chapter_ids"]) != chapters:
                fault("source_chapters_mismatch", path, "Chapter projection must equal the frozen catalogue")
            if set(item["lineage"]["parent_item_ids"]) != set(entry["parent_item_ids"]):
                fault("lineage_parents_mismatch", path, "Parents must equal the frozen catalogue")
        lineage = set(item["lineage"]["refined_from"])
        if not lineage <= ancestors(item_id, catalogue):
            fault("lineage_not_ancestor", path, "refined_from contains an unrelated or self ID")
        inherited = set(prior.get(item_id, {}).get("lineage", {}).get("refined_from", []))
        if refined[item_id] and not refined[item_id] <= lineage:
            fault("refinement_lineage_missing", path, "The refined operation must appear in target lineage")
        if previous and lineage - inherited - refined[item_id]:
            fault("lineage_without_refinement", path, "New lineage requires a matching refined operation")
        support_times = [events[(r["window_id"], r["event_id"])]["event_time"]
                         for r in item["support_refs"] if (r["window_id"], r["event_id"]) in events]
        if support_times:
            from .dynamic_cohort import parse_utc
            if parse_utc(item["last_supported_at"]) != max(map(parse_utc, support_times)):
                fault("last_supported_at_mismatch", path, "Last support time must match cited source support")
        if item["carried_without_new_evidence"] and previous and item_id not in prior:
            fault("carried_item_not_in_previous_state", path, "The supplied P1 did not contain this item")
    return errors


def profile_errors(profile, request, *, contract="output"):
    """One schema-first validator for model, synthetic and reference label projections."""
    errors = [{"code": "schema_failure", **error} for error in validate_record(profile, contract)]
    return errors if errors else check_profile(profile, request) + lineage_errors(profile, request)


def reference_semantic_errors(reference, request, previous_reference=None):
    """Validate Gt under the same rules as Pt, using G1 rather than the model's P1.

    These ephemeral adapters are evaluator-only. The context explicitly fails the
    model-input contract (contains_human_reference=True); it is never saved or sent
    to a generation backend. Only human-accepted records are scored.
    """
    errors = []
    def fail(code, message):
        errors.append({"code": code, "path": "/human_final", "message": message})
    context = deepcopy(request)
    context["previous_profile"] = None
    context["provenance"] = {**context.get("provenance", {}), "contains_human_reference": True}
    mode, inherited = "initial", False
    if reference["update_index"] == 2:
        if previous_reference is None or previous_reference.get("review_status") != "accepted":
            fail("gold_previous_reference_missing", "Full G2 validation needs this sequence's accepted G1")
            return errors
        for field in ("sequence_id", "learner_id", "course_id"):
            if previous_reference["profile_scope"][field] != reference["profile_scope"][field]:
                fail("gold_previous_reference_scope_mismatch", f"G1 disagrees on {field}")
        if (previous_reference["update_index"] != 1 or
                previous_reference["profile_scope"]["window_end"] != reference["profile_scope"]["window_start"]):
            fail("gold_previous_reference_scope_mismatch", "G1 must precede G2 by one adjacent week")
        if errors:
            return errors
        mode, inherited = "state_inheritance", True
        context["previous_profile"] = {
            "profile": {"profile_scope": previous_reference["profile_scope"],
                        **previous_reference["human_final"]["labels"]},
            "provenance": {"source": "human_reference_for_validation_only"}}
    context["update_mode"] = mode
    profile = {"schema_version": "human_reference_profile_v1", "profile_scope": reference["profile_scope"],
               "update_mode": mode, "previous_profile_provenance": {
                   "source": "same_condition_previous_profile" if inherited else "none",
                   "previous_update_index": 1 if inherited else None},
               **reference["human_final"]["labels"]}
    return [{**error, "path": "/human_final/labels" + error["path"]}
            for error in profile_errors(profile, context, contract="human_reference_profile")]


def semantics(profile, request):
    errors = profile_errors(profile, request)
    if any(error["code"] == "schema_failure" for error in errors):
        return {"global_ok": False, "global_reasons": errors,
                "semantic_ok": {f: None for f in FIELDS},
                "semantic_reasons": {f: [] for f in FIELDS}, "human_audit_required": []}
    global_errors, fields = [], {field: [] for field in FIELDS}
    for error in errors:
        head = error["path"].split("/")[1]
        field = "knowledge_weakness" if head == "kw_update_records" else head
        (fields[field] if field in fields else global_errors).append(error)
    audits = []
    for n, item in enumerate(profile["knowledge_weakness"]["active_items"]):
        audits.append({"code": "support_sufficiency_requires_human_review",
                       "path": f"/knowledge_weakness/active_items/{n}", "item_id": item["item_id"]})
    for n, op in enumerate(profile["kw_update_records"]):
        if op["operation"] in ("added", "refined", "resolved", "prior_inference_correction"):
            audits.append({"code": "operation_evidence_requires_human_review",
                           "path": f"/kw_update_records/{n}", "operation": op["operation"]})
    return {"global_ok": not global_errors, "global_reasons": global_errors,
            "semantic_ok": {f: not fields[f] if not global_errors else None for f in FIELDS},
            "semantic_reasons": fields, "human_audit_required": audits}


def inheritable(record, request):
    if record["profile"] is None:
        return False
    checked = semantics(record["profile"], request)
    return checked["global_ok"] and all(checked["semantic_ok"].values())


def previous_state(record):
    return {"profile": record["profile"], "provenance": {
        "source": "same_condition_previous_profile", "condition_id": record["condition_id"],
        "sequence_id": record["sequence_id"], "update_index": record["update_index"],
        "run_record_id": f"{record['run_id']}/{record['condition_id']}/{record['annotation_item']}"}}


def upstream_failure(record):
    # Semantic failure is a separate bucket; the structural envelope stays success.
    failure = record["failure"] or {"code": "upstream_semantic_invalid",
                                     "message": "P1 failed temporal/field semantic validation"}
    return {"failed_update_index": 1, "terminal_status": record["terminal_status"] if record["failure"] else "semantic_failure",
            "code": failure["code"], "message": failure["message"]}


def assemble(template, condition, record=None, request=None):
    previous, failure = None, None
    if template["update_index"] == 2 and condition == "dynamic_llm":
        if record is None or request is None:
            raise ValueError("W2 needs the persisted W1 envelope and request")
        if inheritable(record, request):
            previous = previous_state(record)
        else:
            failure = upstream_failure(record)
    return specialise(template, condition, previous, failure)


def plan(templates):
    """Split the frozen plan into replayable sequences and declared source gaps.

    Spec 10 keeps a blocked timepoint as an experimental slot, so a coverage gap is a
    declared dependency failure rather than a shrunken denominator or a fake runtime error.
    """
    steps = defaultdict(dict)
    for row in templates:
        if row["update_index"] in steps[row["sequence_id"]]:
            raise ValueError(f"Duplicate template slot {(row['sequence_id'], row['update_index'])}")
        steps[row["sequence_id"]][row["update_index"]] = row
    runnable, blocked = [], {}
    for sequence in sorted(steps):
        pair_of = steps[sequence]
        missing = [n for n in (1, 2) if n not in pair_of]
        if missing:
            raise ValueError(f"{sequence}: frozen plan is missing timepoint(s) {missing}")
        unready = {n: pair_of[n]["status"] for n in (1, 2) if pair_of[n]["status"] != "ready"}
        if unready:
            blocked[sequence] = {"code": "source_coverage_gap",
                                 "details": {"blocked_timepoints": {str(n): s for n, s in unready.items()}},
                                 "message": f"{sequence}: frozen template status {unready}; "
                                            "the whole sequence is unreplayable because W2 needs the W1 ledger"}
        else:
            runnable.extend(pair_of[n] for n in (1, 2))
    return runnable, blocked


def validate_templates(templates):
    indexed = index(templates, "templates", False)
    if not indexed:
        raise ValueError("No sequence templates")
    learners = set()
    for sequence in sorted({k[0] for k in indexed}):
        if (sequence, 1) not in indexed or (sequence, 2) not in indexed:
            raise ValueError(f"{sequence}: requires exactly W1 and W2")
        pair = [indexed[(sequence, n)] for n in (1, 2)]
        for row in pair:
            if row["status"] != "ready":
                raise ValueError(f"{sequence}: blocked template")
            for field in ("sequence_id", "update_index", "annotation_item", "as_of_time"):
                if row[field] != row["payload"][field]:
                    raise ValueError(f"{sequence}: template {field} mismatch")
        first, second = [row["payload"] for row in pair]
        for field in ("learner_id", "course_id"):
            if first["profile_scope"][field] != second["profile_scope"][field]:
                raise ValueError(f"{sequence}: cross-learner/course sequence")
        learner = first["profile_scope"]["learner_id"]
        if learner in learners:
            raise ValueError("One student must correspond to exactly one bootstrap sequence")
        learners.add(learner)
        if first["profile_scope"]["window_end"] != second["profile_scope"]["window_start"]:
            raise ValueError(f"{sequence}: windows are not adjacent and chronological")
        ledger = (second["history_evidence"] or {}).get("windows", [])
        expected = {**{f: first["profile_scope"][f] for f in ("window_id", "window_start", "window_end")},
                    "as_of_time": first["as_of_time"], "observation_status": first["observation_status"],
                    "observed_evidence": first["observed_evidence"],
                    "deterministic_statistics": first["deterministic_statistics"]["current_window"]}
        if ledger != [expected]:
            raise ValueError(f"{sequence}: W2 ledger differs from frozen W1 observations")
        for row in pair:
            probe = specialise(row, "history_rebuild_llm")
            require_valid(probe, "input")
            if check_request(probe):
                raise ValueError(f"{sequence}: invalid source request {check_request(probe)[:3]}")
    return indexed


def validate_envelope(record, request):
    require_valid(record, "run")
    if key(record) != key(request) or record["annotation_item"] != request["annotation_item"]:
        raise ValueError("Run/request compound key mismatch")
    if record["canonical_attempt"] > record["attempt_count"]:
        raise ValueError("Invalid canonical attempt accounting")
    if record["update_mode"] != request["update_mode"]:
        raise ValueError("Run/request inheritance mismatch")
    if record["terminal_status"] == "dependency_failure":
        if not request["upstream_failure"]:
            raise ValueError("Dependency failure needs a preserved upstream cause")
        return
    classified = classify(
        record["answer_channel_text"],
        record["failure"] if record["terminal_status"] == "runtime_failure" else None,
        catalogue=request.get("concept_catalogue"),
    )
    if any(classified[field] != record[field] for field in ("terminal_status", "profile")):
        raise ValueError("Canonical answer, profile and terminal status disagree")


def pair(records, requests, gold, templates, conditions):
    runnable, blocked = plan(templates)
    expected = validate_templates(runnable) if runnable else {}
    if not conditions or len(set(conditions)) != len(conditions) or set(conditions) - set(CONDITION_MODE):
        raise ValueError("Specify distinct supported conditions")
    r, q, g = index(records, "envelopes"), index(requests, "requests"), index(gold, "gold", False)
    gaps = {(sequence, step) for sequence in blocked for step in (1, 2)}
    slots = {(c, *k) for c in conditions for k in expected}
    gap_slots = {(c, *k) for c in conditions for k in gaps}
    # Spec 10: a declared coverage gap keeps its slot; a missing or unknown envelope stops here.
    if set(r) != slots | gap_slots or set(q) != slots or set(g) != set(expected):
        raise ValueError(f"Incomplete pairing: missing envelopes={sorted((slots | gap_slots)-set(r))}, "
                         f"extra envelopes={sorted(set(r)-slots-gap_slots)}; requests must cover the "
                         f"runnable slots and gold the runnable timepoints exactly")
    for k, ref in g.items():
        require_valid(ref, "reference")
        base = expected[k]["payload"]
        scope = {**base["profile_scope"], **{f: base[f] for f in (
            "sequence_id", "annotation_item", "update_index", "as_of_time")}}
        if (ref["review_status"] != "accepted" or ref["human_final"] is None
                or ref["profile_scope"] != scope or ref["observation_status"] != base["observation_status"]
                or check_reference(ref, base, g.get((k[0], 1)) if k[1] == 2 else None)):
            raise ValueError(f"{k}: gold is not accepted or does not match frozen observation scope")
    result = []
    for k in sorted(slots | gap_slots):
        c, seq, step = k
        if (seq, step) in gaps:
            record = r[k]
            require_valid(record, "run")
            if record["terminal_status"] != "dependency_failure" or record["failure"] != blocked[seq]:
                raise ValueError(f"{k}: a blocked timepoint may only carry an unassembled dependency failure")
            result.append((record, None, None, blocked[seq]))
            continue
        request = q[k]
        require_valid(request, "input")
        if check_request(request):
            raise ValueError(f"{k}: source_missing_or_invalid {check_request(request)[:3]}")
        prior = (c, seq, 1)
        assembled = assemble(expected[(seq, step)], c, r[prior] if step == 2 else None,
                             q[prior] if step == 2 else None)
        if request != assembled:
            raise ValueError(f"{k}: request is not this condition's frozen observation and original P1")
        # A runnable slot can only fail as a dependency of its own earlier timepoint.
        if (r[k]["terminal_status"] == "dependency_failure"
                and "upstream_annotation_item" not in (r[k]["failure"] or {})):
            raise ValueError(f"{k}: a runnable timepoint may not claim a source coverage gap")
        validate_envelope(r[k], request)
        result.append((r[k], request, g[(seq, step)], None))
    return result


EMPTY_SEMANTICS = {"global_ok": False, "global_reasons": [], "semantic_ok": {f: None for f in FIELDS},
                   "semantic_reasons": {f: [] for f in FIELDS}, "human_audit_required": []}


def evaluate_window(record, request, reference, source_gap=None):
    """One evaluation row per frozen slot, with the four buckets kept apart.

    `schema_ok` is the structural bucket, `semantic_ok[field]` the field bucket,
    `source_gap` the pre-inference data bucket, and `human_audit_required` the
    judgements no automatic check can settle.
    """
    profile = record["profile"]
    if source_gap is not None:
        checked, valid = dict(EMPTY_SEMANTICS), {f: False for f in FIELDS}
        actual = predicted = {f: None for f in FIELDS}
        gi = pi = []
    else:
        gold = reference["human_final"]["labels"]
        checked = semantics(profile, request) if profile else dict(EMPTY_SEMANTICS)
        valid = {f: checked["global_ok"] and checked["semantic_ok"][f] is True for f in FIELDS}
        actual = {f: gold[f]["status" if f == "knowledge_weakness" else "level"] for f in FIELDS}
        predicted = {f: profile[f]["status" if f == "knowledge_weakness" else "level"]
                     if valid[f] else "__invalid__" for f in FIELDS}
        gi = gold["knowledge_weakness"]["active_items"]
        pi = profile["knowledge_weakness"]["active_items"] if valid["knowledge_weakness"] else []
    gs, ps = {i["item_id"] for i in gi}, {i["item_id"] for i in pi}
    identified = actual["knowledge_weakness"] == "identified"
    return {**{f: record[f] for f in ("condition_id", "sequence_id", "update_index", "annotation_item",
                                     "terminal_status", "history_reconstruction")},
            "observation_status": request["observation_status"] if request else "coverage_unknown",
            "schema_ok": profile is not None, "source_gap": source_gap,
            **checked, "conditional": valid, "gold": actual, "pred": predicted,
            "gold_items": gi, "pred_items": pi, "gold_labels": sorted(gs), "pred_labels": sorted(ps),
            "gold_operations": reference["human_final"]["labels"]["kw_update_records"] if source_gap is None else [],
            "pred_operations": profile["kw_update_records"] if valid["knowledge_weakness"] else [],
            "exact": {f: int(valid[f] and actual[f] == predicted[f]) for f in FIELDS},
            "joint": int(valid["knowledge_weakness"] and actual["knowledge_weakness"] == predicted["knowledge_weakness"] and gs == ps),
            "tp": len(gs & ps), "fp": len(ps - gs), "fn": len(gs - ps),
            # Spec 11.1: Jaccard is defined only where the gold names weaknesses.
            "jaccard": (len(gs & ps) / len(gs | ps) if gs else 0.0) if identified else None}


def evaluate(records, requests, gold, templates, conditions):
    return [evaluate_window(*joined) for joined in pair(records, requests, gold, templates, conditions)]


def validation_report(rows):
    """Spec 10: the four buckets, counted, before any accuracy is computed."""
    buckets = Counter()
    for row in rows:
        if row["source_gap"] is not None:
            buckets["source_gap"] += 1
        elif not row["schema_ok"]:
            buckets[row["terminal_status"]] += 1
        elif not row["global_ok"]:
            buckets["global_semantic_failure"] += 1
        elif all(row["semantic_ok"][f] for f in FIELDS):
            buckets["evaluable"] += 1
        else:
            buckets["field_semantic_failure"] += 1
    codes = Counter(reason["code"] for row in rows for reason in
                    row["global_reasons"] + [r for reasons in row["semantic_reasons"].values() for r in reasons])
    return {"slots": len(rows), "buckets": dict(buckets), "fault_codes": dict(codes),
            "field_evaluable": {f: sum(row["conditional"][f] for row in rows) for f in FIELDS},
            "human_audit_targets": sum(len(row["human_audit_required"]) for row in rows),
            "conditions": sorted({row["condition_id"] for row in rows}),
            "note": "Automatic checks settle provenance, not whether the evidence supports the conclusion."}
