"""Ticket 27: accept human judgements, check reliability, freeze two-week gold.

Nothing here writes `accepted` without a recorded human review and a Stage 2
final. A mechanical baseline without final labels and an old single-window gold
record cannot become gold.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .annotation import ANNOTATION_DIR, RUBRIC_VERSION, previous_state, stage_two_gate
from .dynamic_contracts import check_reference, validate_record
from .dynamic_inputs import CATALOGUE_DIR, COHORT_DIR
from .io import ROOT, encode, read_json, read_jsonl, write_json, write_jsonl

BUILDER_VERSION = "phase2_gold_freeze_v1"
GOLD_DIR = ROOT / "data/mooccubex_gold100_2w_v1"
RELIABILITY_SEED = 20260911
RELIABILITY_N = 20
FORBIDDEN_PROVENANCE = frozenset({
    "slot_not_yet_annotated",
    "v8_stage1_baseline",
    "stage1_rule_baseline",
})
HUMAN_PROVENANCE = {
    "human_annotator": "human_reviewed_two_week_annotation",
    "adjudicator": "human_adjudicated_two_week_annotation",
}


def reliability_sequences(sequence_ids, n=RELIABILITY_N, seed=RELIABILITY_SEED):
    # Seeded deterministic ordering (a sampling rule, not an integrity check).
    ranked = sorted(sequence_ids, key=lambda sid: sha256(f"{seed}:{sid}".encode()).hexdigest())
    if len(ranked) < n:
        raise ValueError(f"reliability sample needs {n} sequences, have {len(ranked)}")
    return ranked[:n]


def record_scope(record):
    scope = record.get("profile_scope")
    if isinstance(scope, dict) and "window_id" in scope:
        return scope
    keys = ("learner_id", "course_id", "sequence_id", "annotation_item", "update_index",
            "window_id", "window_start", "window_end", "as_of_time")
    return {key: record[key] for key in keys}


def reference_catalogues(observations, catalogue_path=None):
    """Use explicitly supplied fixture catalogues or the frozen timepoint snapshots."""
    embedded = {row["annotation_item"]: row["concept_catalogue"] for row in observations
                if "concept_catalogue" in row}
    if len(embedded) == len(observations):
        return embedded
    return {**{row["annotation_item"]: row["catalogue"] for row in
               read_jsonl(catalogue_path or CATALOGUE_DIR / "catalogue_snapshots.jsonl")}, **embedded}


def observation_request(current, history=None, catalogue=None):
    """Evaluator-only observation context, sufficient for the full reference contract."""
    windows = []
    if history is not None:
        scope = record_scope(history)
        windows.append({
            "window_id": scope["window_id"], "window_start": scope["window_start"],
            "window_end": scope["window_end"], "as_of_time": scope["as_of_time"],
            "observed_evidence": history["observed_evidence"],
        })
    scope = record_scope(current)
    return {
        "profile_scope": scope,
        **{field: scope[field] for field in ("sequence_id", "annotation_item", "update_index")},
        "as_of_time": scope["as_of_time"],
        "observed_evidence": current["observed_evidence"],
        "history_evidence": None if not windows else {"windows": windows},
        "concept_catalogue": catalogue or current["concept_catalogue"],
        "deterministic_statistics": {"current_window": current["deterministic_statistics"]},
    }


def _is_adjudication(judgement):
    return (
        judgement.get("adjudicated") is True
        or judgement.get("provenance") == "human_adjudicated_two_week_annotation"
        or judgement.get("annotator_role") == "adjudicator"
    )


def _check_judgement_source(judgement):
    item = judgement.get("annotation_item") or ""
    if str(item).startswith("HR"):
        raise ValueError(f"{item}: old single-window gold ids cannot be accepted as two-week gold")
    if judgement.get("schema_version") in {"human_annotated_reference_v1", "human_annotated_reference_v2"}:
        raise ValueError(f"{item}: old gold schema cannot be copied into the two-week set")
    provenance = judgement.get("provenance") or (judgement.get("annotation_metadata") or {}).get("provenance")
    if provenance in FORBIDDEN_PROVENANCE:
        raise ValueError(f"{item}: provenance {provenance} is not a two-week human review")
    role = judgement.get("annotator_role")
    if role is not None and role not in HUMAN_PROVENANCE:
        raise ValueError(f"{item}: annotator_role must be human_annotator, adjudicator or null")


def apply_judgement(slot, judgement, accepted):
    """Write one human final onto a pending slot. The slot's Stage 1 printout is left intact."""
    _check_judgement_source(judgement)
    item = slot["annotation_item"]
    if judgement.get("annotation_item") != item:
        raise ValueError(f"judgement {judgement.get('annotation_item')} does not match slot {item}")
    if slot["review_status"] == "pending_source_coverage":
        raise ValueError(f"{item}: a coverage gap cannot be accepted as gold")
    adjudicated = _is_adjudication(judgement)
    if slot["review_status"] == "accepted" and not adjudicated:
        raise ValueError(f"{item}: already accepted; only an adjudicator may replace it")
    if slot["update_index"] == 2:
        previous = accepted.get(f"{slot['sequence_id']}_W1")
        if previous is None or previous.get("review_status") != "accepted":
            raise ValueError(f"{item}: W2 cannot be accepted before frozen W1")
        slot = {
            **slot,
            "stage1_baseline": {
                **slot["stage1_baseline"],
                "previous_human_state": slot["stage1_baseline"]["previous_human_state"]
                or previous_state(previous),
            },
        }
    labels = judgement.get("labels")
    if not labels:
        raise ValueError(f"{item}: human labels are required; a mechanical baseline is not an acceptance")
    notes = judgement.get("notes")
    sufficiency = judgement.get("evidence_sufficiency")
    if sufficiency not in {"sufficient", "partial", "insufficient"}:
        raise ValueError(f"{item}: evidence_sufficiency is required")
    reviewed_at = judgement.get("reviewed_at")
    if not reviewed_at:
        raise ValueError(f"{item}: reviewed_at is required")
    metadata = {
        "provenance": HUMAN_PROVENANCE["adjudicator" if adjudicated else "human_annotator"],
        "rubric_version": judgement.get("rubric_version") or slot["annotation_metadata"]["rubric_version"]
        or RUBRIC_VERSION,
        "reviewed_at": reviewed_at,
    }
    human_final = {"labels": labels, "evidence_sufficiency": sufficiency}
    if notes:
        human_final["notes"] = notes
    return {
        **slot,
        "schema_version": "human_dynamic_reference",
        "review_status": "accepted",
        "human_final": human_final,
        "annotation_metadata": metadata,
    }


def accept_judgements(slots, judgements, observations, already_accepted=None, catalogue_path=None):
    """Apply judgements in W1-then-W2 order. Returns the updated slot list."""
    by_item = {slot["annotation_item"]: slot for slot in slots}
    accepted = {slot["annotation_item"]: slot for slot in slots
                if slot.get("review_status") == "accepted"}
    accepted.update({item: slot for item, slot in (already_accepted or {}).items()
                     if slot.get("review_status") == "accepted"})
    by_obs = {row["annotation_item"]: row for row in observations}
    catalogues = reference_catalogues(observations, catalogue_path)
    ordered = sorted(judgements, key=lambda row: (row.get("update_index") or
                                                  by_item[row["annotation_item"]]["update_index"],
                                                  row["annotation_item"]))
    for judgement in ordered:
        item = judgement["annotation_item"]
        if item not in by_item:
            raise ValueError(f"{item}: no pending slot")
        updated = apply_judgement(by_item[item], judgement, accepted)
        current = by_obs[item]
        history = by_obs.get(f"{updated['sequence_id']}_W1") if updated["update_index"] == 2 else None
        request = observation_request(current, history, catalogues[item])
        errors = validate_record(updated, "reference")
        if not errors:
            errors = check_reference(updated, request, accepted.get(f"{updated['sequence_id']}_W1")
                                     if updated["update_index"] == 2 else None)
        if errors:
            raise ValueError(f"{item}: accepted slot is not contract-clean: {errors[:3]}")
        by_item[item] = updated
        accepted[item] = updated
    return [by_item[item] for item in sorted(by_item)]


def kw_active(slot):
    labels = slot["human_final"]["labels"]["knowledge_weakness"]
    return labels["status"], frozenset(item["item_id"] for item in labels["active_items"])


def kw_operations(slot):
    records = slot["human_final"]["labels"]["kw_update_records"]
    return frozenset(
        (row["operation"], tuple(sorted(row["source_item_ids"])), tuple(sorted(row["target_item_ids"])))
        for row in records)


def agreement(primary, secondary, sample):
    """Spec 8.5: level, KW set and update-operation disagreement. Not a pass threshold."""
    first = {row["annotation_item"]: row for row in primary if row["review_status"] == "accepted"}
    second = {row["annotation_item"]: row for row in secondary if row["review_status"] == "accepted"}
    items = [f"{sid}_W{week}" for sid in sample for week in (1, 2)]
    missing = [item for item in items if item not in first or item not in second]
    compared = [item for item in items if item not in missing]
    counts = Counter()
    for item in compared:
        a, b = first[item], second[item]
        for attribute in ("engagement", "mastery"):
            counts[f"{attribute}_n"] += 1
            if a["human_final"]["labels"][attribute]["level"] == b["human_final"]["labels"][attribute]["level"]:
                counts[f"{attribute}_agree"] += 1
        sa, ia = kw_active(a)
        sb, ib = kw_active(b)
        counts["kw_status_n"] += 1
        counts["kw_status_agree"] += int(sa == sb)
        counts["kw_set_n"] += 1
        counts["kw_set_agree"] += int(ia == ib)
        counts["kw_ops_n"] += 1
        counts["kw_ops_agree"] += int(kw_operations(a) == kw_operations(b))
    def rate(agree, n):
        return None if not n else agree / n
    records = list(first.values()) + list(second.values())
    omits_annotator = any(not row["annotation_metadata"].get("annotator_id") for row in records)
    annotators = sorted({row["annotation_metadata"]["annotator_id"] for row in records
                         if row["annotation_metadata"].get("annotator_id")})
    intra = None if omits_annotator else len(annotators) == 1
    return {
        "seed": RELIABILITY_SEED,
        "n_sequences": len(sample),
        "n_windows": len(items),
        "sequences": sample,
        "compared_windows": len(compared),
        "missing_windows": missing,
        "annotator_ids": annotators,
        "intra_annotator": intra,
        "called_inter_rater_reliability": not omits_annotator and len(annotators) > 1,
        "annotator_identities_recorded": not omits_annotator,
        "engagement_agreement": rate(counts["engagement_agree"], counts["engagement_n"]),
        "mastery_agreement": rate(counts["mastery_agree"], counts["mastery_n"]),
        "kw_status_agreement": rate(counts["kw_status_agree"], counts["kw_status_n"]),
        "kw_set_agreement": rate(counts["kw_set_agree"], counts["kw_set_n"]),
        "kw_operation_agreement": rate(counts["kw_ops_agree"], counts["kw_ops_n"]),
        "stage2_move_quota": None,
        "limitations": [
            "Agreement is a description, not a threshold and not a reason to retune labels.",
            "A single-annotator comparison is not inter-rater reliability.",
            "Human reference records omit per-slot annotator identifiers, so agreement is reported descriptively.",
            "The twenty sequences are a fixed-seed sample, not a second independent cohort.",
        ],
    }


def freeze_ready(slots):
    pending = [slot["annotation_item"] for slot in slots
               if slot["review_status"] == "pending_human_review"]
    accepted = [slot for slot in slots if slot["review_status"] == "accepted"]
    blocked = [slot["annotation_item"] for slot in slots
               if slot["review_status"] == "pending_source_coverage"]
    return pending, accepted, blocked


def freeze_gold(slots, observations, reliability_report=None, disclose_single_annotator=False,
                catalogue_path=None):
    pending, accepted, blocked = freeze_ready(slots)
    if pending:
        raise ValueError(f"cannot freeze: {len(pending)} slots still pending_human_review, "
                         f"e.g. {pending[:3]}")
    if not accepted:
        raise ValueError("cannot freeze an empty gold set")
    by_obs = {row["annotation_item"]: row for row in observations}
    catalogues = reference_catalogues(observations, catalogue_path)
    by_reference = {row["annotation_item"]: row for row in accepted}
    if len({row["annotation_item"] for row in slots}) != len(slots):
        raise ValueError("cannot freeze duplicate annotation slots")
    for slot in accepted:
        current = by_obs[slot["annotation_item"]]
        for field in ("learner_id", "course_id", "window_id", "sequence_id"):
            left = slot["profile_scope"][field]
            right = current[field] if field in current else current["profile_scope"][field]
            if left != right:
                raise ValueError(f"{slot['annotation_item']}: gold does not pair with the runnable window")
        previous_item = f"{slot['sequence_id']}_W1" if slot["update_index"] == 2 else None
        request = observation_request(current, by_obs.get(previous_item), catalogues[slot["annotation_item"]])
        errors = validate_record(slot, "reference")
        if not errors:
            errors = check_reference(slot, request, by_reference.get(previous_item))
        if errors:
            raise ValueError(f"{slot['annotation_item']}: gold contract invalid: {errors[:3]}")
    omits_annotator = [slot["annotation_item"] for slot in accepted
                       if not slot["annotation_metadata"].get("annotator_id")]
    annotators = sorted({slot["annotation_metadata"]["annotator_id"] for slot in accepted
                         if slot["annotation_metadata"].get("annotator_id")})
    if not omits_annotator and len(annotators) == 1 and not disclose_single_annotator:
        if reliability_report is None or not reliability_report.get("compared_windows"):
            raise ValueError("single-annotator freeze needs a reliability report or "
                             "--disclose-single-annotator")
    gate = stage_two_gate(slots)
    return {
        "kind": "phase2_gold_2w_v1",
        "ticket": 27,
        "builder_version": BUILDER_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "gold_frozen": True,
        "planned_slots": len(slots),
        "planned_sequences": len({slot["sequence_id"] for slot in slots}),
        "accepted_slots": len(accepted),
        "coverage_blocked_slots": blocked,
        "annotator_ids": annotators,
        "annotator_identities_omitted_slots": len(omits_annotator),
        "inter_rater_reliability_established": bool(
            not omits_annotator and reliability_report
            and reliability_report.get("called_inter_rater_reliability")
            and reliability_report.get("compared_windows")),
        "stage_two_gate": {"open": gate["open"], "pending_w1": gate["pending_w1"]},
        "reliability": reliability_report,
        "old_single_window_gold_copied": False,
        "script_signed": False,
        "sources": {},
        "limitations": [
            "Accepted records are the two-week human reference set.",
            "G2 knowledge weakness is the active set as of the end of week 2, not week-2 errors alone.",
            "Human reference records omit per-slot annotator identifiers; inter-rater reliability is not claimed.",
        ],
    }


def status_report(slots):
    counts = Counter(slot["review_status"] for slot in slots)
    pending, accepted, blocked = freeze_ready(slots)
    sequences = sorted({slot["sequence_id"] for slot in slots})
    sample = reliability_sequences(sequences) if len(sequences) >= RELIABILITY_N else []
    return {
        "kind": "phase2_gold_freeze_status_v1",
        "ticket": 27,
        "builder_version": BUILDER_VERSION,
        "planned_slots": len(slots),
        "written_slots": len(slots),
        "review_status": dict(counts),
        "accepted_slots": len(accepted),
        "pending_human_review": pending,
        "pending_source_coverage": blocked,
        "gold_frozen": False,
        "script_signed": False,
        "reliability_sample": sample,
        "stage_two_gate": stage_two_gate(slots),
        "limitations": [
            "A script cannot sign gold. Zero accepted slots means Ticket 27 gold is not frozen.",
            "A mechanical baseline is not an acceptance.",
            f"Reliability sampling uses seed {RELIABILITY_SEED} and {RELIABILITY_N} sequences.",
        ],
    }


def write_status(slots, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = status_report(slots)
    write_json(output / "freeze_status.json", report)
    return report


def write_accepted(slots, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    accepted = [slot for slot in slots if slot["review_status"] == "accepted"]
    write_jsonl(output / "accepted_reference.jsonl", accepted)
    write_jsonl(output / "reference_slots.jsonl", slots)
    write_json(output / "stage_two_gate.json", stage_two_gate(slots))
    return write_status(slots, output)


def write_freeze(slots, observations, output, reliability_report=None,
                 disclose_single_annotator=False, sources=None, catalogue_path=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = freeze_gold(slots, observations, reliability_report, disclose_single_annotator, catalogue_path)
    manifest["sources"] = sources or {}
    accepted = [slot for slot in slots if slot["review_status"] == "accepted"]
    write_jsonl(output / "human_annotated_reference_set.jsonl", accepted)
    write_json(output / "freeze_manifest.json", manifest)
    if reliability_report is not None:
        write_json(output / "reliability_report.json", reliability_report)
    return manifest
