"""Ticket 26: two-week annotation slots, packets and review sheets.

One slot per planned timepoint. Each slot prints this week's mechanical Stage 1,
the earlier single errors that formed no candidate, and, once W1 is frozen, the
accepted human state of the previous week. It never prints a model conclusion.

The final columns start empty. Every slot stays `pending_human_review` until a
human review is recorded; nothing here writes `accepted`.

Week 2 is staged behind week 1: `open_stage_two` refuses until every W1 slot is
either accepted or permanently blocked by a coverage gap, so hindsight cannot be
written back into W1.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .dynamic_contracts import MASTERY_MIN_UNIQUE_PROBLEMS, check_reference, validate_record
from .dynamic_inputs import CATALOGUE_DIR, COHORT_DIR
from .engagement_policy import TWO_WEEK_POLICY_REVISION, behaviour_counts, two_week_levels
from .rubric import counts
from .io import ROOT, read_jsonl, write_json, write_jsonl

RUBRIC_VERSION = "dynamic_annotation_rubric_2w_v2"
BUILDER_VERSION = "phase2_annotation_2w_v1"
ANNOTATION_DIR = ROOT / "data/mooccubex_gold100_2w_v1"
MIN_CANDIDATE_ERRORS = 2


def blank_final():
    """Spec 8.1: the Stage 2 columns start empty and stay empty until a human fills them."""
    return {
        "engagement": {"level": None, "rationale": None, "evidence_refs": []},
        "mastery": {"level": None, "rationale": None, "evidence_refs": []},
        "knowledge_weakness": {"status": None, "rationale": None, "examined_scope": None,
                               "evidence_refs": [], "active_items": []},
        "kw_update_records": [],
        "evidence_sufficiency": None,
        "notes": None,
    }


def ref(window_id, event_id):
    return {"window_id": window_id, "event_id": event_id}


def chapter_of(event):
    """Ticket 24 put the frozen catalogue identities on the event; a chapter is the coarse one."""
    found = sorted(item for item in event.get("concept_ids") or [] if item.startswith("ch:"))
    return found[0] if found else None


def error_events(record):
    return [event for event in record["observed_evidence"]["problem_attempt_events"]
            if event["is_correct"] == 0]


def group_errors(record):
    """Spec 5.1: group this week's error events by their real chapter; each event counts once."""
    grouped, unmapped = defaultdict(list), []
    for event in error_events(record):
        chapter = chapter_of(event)
        if chapter is None:
            unmapped.append(event)
        else:
            grouped[chapter].append(event)
    return grouped, unmapped


def label_of(catalogue, item_id):
    for item in catalogue["items"]:
        if item["item_id"] == item_id:
            return item["label_text"]
    return item_id


def stage1_weakness(record, catalogue):
    """Chapter candidates need at least two distinct source errors; singles are kept separately."""
    grouped, unmapped = group_errors(record)
    candidates, singles = [], []
    for chapter, events in sorted(grouped.items()):
        keys = {event["source_event_key"] for event in events}
        refs = [ref(record["window_id"], event["event_id"]) for event in events]
        if len(keys) >= MIN_CANDIDATE_ERRORS:
            candidates.append({"item_id": chapter, "label_text": label_of(catalogue, chapter),
                               "error_event_refs": refs})
        else:
            singles.append({"item_id": chapter, "error_event_refs": refs})
    for event in unmapped:
        # Spec 5.1: a shared missing chapter is not a shared candidate, so each stays on its own.
        singles.append({"item_id": None,
                        "error_event_refs": [ref(record["window_id"], event["event_id"])]})
    return candidates, singles, [ref(record["window_id"], event["event_id"])
                                 for event in unmapped]


def stage1_engagement(record):
    """A, B, S, L, the non-text volume and the admissible bands come from one computation.

    `channel` names which half of rubric 2w v2 §1 decided the baseline, so the sheet
    shows the annotator why a week without substantive text still carries a band.
    """
    features = counts(record, set())
    behaviour = behaviour_counts(record)
    return {
        "A": features["A"],
        "B": features["B"],
        "S": features["S"],
        "L": features["L"],
        "usable_text_count": features["usable_text_count"],
        "unique_problem_count": behaviour["unique_problem_count"],
        "watched_seconds": behaviour["watched_seconds"],
        "channel": "behaviour" if features["S"] == 0 else "text",
        "baseline_levels": two_week_levels(record, set()) or ["insufficient_evidence"],
    }


def engagement_disagreement(record, basis):
    """The printed basis must agree with the statistics the input builder froze."""
    statistics = record["deterministic_statistics"]
    return [field for field, printed, built in (
        ("A", basis["A"], statistics["text_active_days"]),
        ("B", basis["B"], statistics["all_event_active_days"]),
        ("S", basis["S"], statistics["substantive_text_count"]),
        ("L", basis["L"], statistics["substantive_mean_characters"]),
        ("usable_text_count", basis["usable_text_count"], statistics["usable_text_count"]),
        ("unique_problem_count", basis["unique_problem_count"], statistics["unique_problem_count"]),
        ("watched_seconds", basis["watched_seconds"], statistics["watched_seconds"]),
    ) if printed != built]


def stage1_mastery(record):
    """Spec 4.2 bands, with the fewer-than-five lock that knowledge weakness no longer inherits."""
    statistics = record["deterministic_statistics"]
    unique = statistics["unique_problem_count"]
    accuracy = statistics["problem_accuracy"]
    if unique < MASTERY_MIN_UNIQUE_PROBLEMS or accuracy is None:
        level = "insufficient_evidence"
    else:
        level = "high" if accuracy >= 0.80 else "moderate" if accuracy >= 0.60 else "low"
    return {"unique_problem_count": unique, "problem_accuracy": accuracy,
            "baseline_level": level}


def previous_state(accepted):
    """The frozen human G1 shown while W2 is annotated. It never enters a model request."""
    if accepted is None:
        return None
    labels = accepted["human_final"]["labels"]
    return {
        "annotation_item": accepted["annotation_item"],
        "engagement_level": labels["engagement"]["level"],
        "mastery_level": labels["mastery"]["level"],
        "active_item_ids": sorted(item["item_id"] for item
                                  in labels["knowledge_weakness"]["active_items"]),
    }


def stage1_baseline(record, catalogue, history=None, accepted=None):
    candidates, _singles, unmapped = stage1_weakness(record, catalogue)
    history_singles = [] if history is None else stage1_weakness(history, catalogue)[1]
    return {
        "engagement_basis": stage1_engagement(record),
        "mastery_basis": stage1_mastery(record),
        "kw_chapter_candidates": candidates,
        "history_singleton_errors": history_singles,
        "unmapped_error_events": unmapped,
        "previous_human_state": previous_state(accepted),
    }


def scope_of(record):
    return {key: record[key] for key in
            ("learner_id", "course_id", "sequence_id", "annotation_item", "update_index",
             "window_id", "window_start", "window_end", "as_of_time")}


def slot_record(record, catalogue, history=None, accepted=None):
    """A `human_dynamic_reference` slot: final columns empty, no review time."""
    baseline = stage1_baseline(record, catalogue, history, accepted)
    blocked = record["observation_status"] == "coverage_unknown"
    return {
        "schema_version": "human_dynamic_reference",
        "annotation_item": record["annotation_item"],
        "sequence_id": record["sequence_id"],
        "update_index": record["update_index"],
        "profile_scope": scope_of(record),
        "observation_status": record["observation_status"],
        "review_status": "pending_source_coverage" if blocked else "pending_human_review",
        "stage1_baseline": baseline,
        "human_final": None,
        "annotation_metadata": {"provenance": "slot_not_yet_annotated",
                                "rubric_version": RUBRIC_VERSION, "reviewed_at": None},
    }


def packet(slot, record, catalogue, history_record=None):
    """Everything the annotator may see for this timepoint, and nothing from later or from a model."""
    return {
        "annotation_item": slot["annotation_item"],
        "sequence_id": slot["sequence_id"],
        "update_index": slot["update_index"],
        "profile_scope": slot["profile_scope"],
        "observation_status": slot["observation_status"],
        "review_status": slot["review_status"],
        "rubric_version": RUBRIC_VERSION,
        "stage1": slot["stage1_baseline"],
        "deterministic_statistics": record["deterministic_statistics"],
        "current_week_evidence": record["observed_evidence"],
        "history_ledger": None if history_record is None else {
            "window_id": history_record["window_id"],
            "window_start": history_record["window_start"],
            "window_end": history_record["window_end"],
            "observed_evidence": history_record["observed_evidence"],
            "deterministic_statistics": history_record["deterministic_statistics"],
        },
        "catalogue": catalogue,
        "final": blank_final(),
        "instructions": ("Read stage1, then judge from the evidence. Leave `final` empty until "
                         "you have reviewed the item; a filled `final` only becomes gold through "
                         "the Ticket 27 acceptance step."),
    }


def digest_row(slot, record):
    baseline = slot["stage1_baseline"]
    return {
        "annotation_item": slot["annotation_item"],
        "sequence_id": slot["sequence_id"],
        "update_index": slot["update_index"],
        "observation_status": slot["observation_status"],
        "review_status": slot["review_status"],
        "event_count": record["source"]["event_count"],
        "engagement_baseline": baseline["engagement_basis"]["baseline_levels"],
        "engagement_channel": baseline["engagement_basis"]["channel"],
        "mastery_baseline": baseline["mastery_basis"]["baseline_level"],
        "kw_candidate_ids": [row["item_id"] for row in baseline["kw_chapter_candidates"]],
        "history_singleton_count": len(baseline["history_singleton_errors"]),
        "unmapped_error_count": len(baseline["unmapped_error_events"]),
        "previous_human_state_shown": baseline["previous_human_state"] is not None,
    }


SHEET_COLUMNS = (
    "ANNOTATION_ITEM", "SEQUENCE", "WEEK", "OBSERVATION_STATUS", "REVIEW_STATUS",
    "STAGE1_A", "STAGE1_B", "STAGE1_S", "STAGE1_L", "STAGE1_USABLE_TEXT",
    "STAGE1_WATCHED_SECONDS", "STAGE1_ENGAGEMENT_CHANNEL",
    "STAGE1_ENGAGEMENT", "STAGE1_UNIQUE_PROBLEMS", "STAGE1_ACCURACY", "STAGE1_MASTERY",
    "STAGE1_KW_CANDIDATES", "HISTORY_SINGLETONS", "UNMAPPED_ERRORS", "PREV_HUMAN_KW",
    "FINAL_ENGAGEMENT", "FINAL_MASTERY", "FINAL_KW_STATUS", "FINAL_KW_ITEMS",
    "KW_OPERATIONS", "EVIDENCE_SUFFICIENCY", "NOTES", "ANNOTATOR_ID", "REVIEWED_AT",
)


def sheet_row(slot):
    baseline = slot["stage1_baseline"]
    engagement, mastery = baseline["engagement_basis"], baseline["mastery_basis"]
    previous = baseline["previous_human_state"]
    filled = {
        "ANNOTATION_ITEM": slot["annotation_item"],
        "SEQUENCE": slot["sequence_id"],
        "WEEK": f"W{slot['update_index']}",
        "OBSERVATION_STATUS": slot["observation_status"],
        "REVIEW_STATUS": slot["review_status"],
        "STAGE1_A": engagement["A"], "STAGE1_B": engagement["B"], "STAGE1_S": engagement["S"],
        "STAGE1_L": round(engagement["L"], 2),
        "STAGE1_USABLE_TEXT": engagement["usable_text_count"],
        "STAGE1_WATCHED_SECONDS": round(engagement["watched_seconds"], 2),
        "STAGE1_ENGAGEMENT_CHANNEL": engagement["channel"],
        "STAGE1_ENGAGEMENT": "|".join(engagement["baseline_levels"]),
        "STAGE1_UNIQUE_PROBLEMS": mastery["unique_problem_count"],
        "STAGE1_ACCURACY": "" if mastery["problem_accuracy"] is None
                           else round(mastery["problem_accuracy"], 4),
        "STAGE1_MASTERY": mastery["baseline_level"],
        "STAGE1_KW_CANDIDATES": "|".join(row["item_id"]
                                         for row in baseline["kw_chapter_candidates"]),
        "HISTORY_SINGLETONS": "|".join(str(row["item_id"])
                                       for row in baseline["history_singleton_errors"]),
        "UNMAPPED_ERRORS": len(baseline["unmapped_error_events"]),
        "PREV_HUMAN_KW": "" if previous is None else "|".join(previous["active_item_ids"]),
    }
    # Spec 8.1 and 8.4: every final column, the annotator and the review time start empty.
    return [str(filled.get(column, "")) for column in SHEET_COLUMNS]


def review_sheet(slots):
    lines = ["\t".join(SHEET_COLUMNS)]
    lines += ["\t".join(sheet_row(slot)) for slot in slots]
    return "\n".join(lines) + "\n"


def mechanical_attribute(level, rationale, refs):
    if level == "insufficient_evidence":
        return {"level": level, "confidence": "not_applicable", "rationale": rationale,
                "evidence_refs": []}
    return {"level": level, "confidence": "low", "rationale": rationale,
            "evidence_refs": refs or []}


def mechanical_item(candidate, times):
    supported = max(times[item["event_id"]] for item in candidate["error_event_refs"])
    return {
        "item_id": candidate["item_id"], "label_text": candidate["label_text"],
        "granularity": "chapter", "source_chapter_ids": [candidate["item_id"]],
        "confidence": "low",
        "rationale": "Stage 1 chapter candidate: at least two distinct source errors.",
        "support_refs": candidate["error_event_refs"], "counter_evidence_refs": [],
        "last_supported_at": supported, "carried_without_new_evidence": False,
        "lineage": {"refined_from": [], "parent_item_ids": []},
    }


def stage_two_gate(slots, accepted=None):
    """Spec 8.2: W2 opens only after every W1 slot is accepted or permanently blocked.

    Acceptance is read from the frozen reference, not from this staging ledger. The ledger
    records the material as it was produced; duplicating gold into it would create a second
    source of truth for review status.
    """
    frozen = set(accepted or ())
    pending, blocked = [], []
    for slot in slots:
        if slot["update_index"] != 1:
            continue
        if slot["annotation_item"] in frozen or slot["review_status"] == "accepted":
            continue
        (blocked if slot["review_status"] == "pending_source_coverage" else pending).append(
            slot["annotation_item"])
    return {"open": not pending, "pending_w1": sorted(pending),
            "permanently_blocked_w1": sorted(blocked)}


def build_annotation(inputs_dir=None, catalogue_dir=None, output=None, stage="w1",
                     accepted_path=None):
    inputs_dir = Path(inputs_dir or COHORT_DIR)
    catalogue_dir = Path(catalogue_dir or CATALOGUE_DIR)
    output = Path(output or ANNOTATION_DIR)
    records = {row["annotation_item"]: row for row
               in read_jsonl(inputs_dir / "experimental_profile_inputs.jsonl")}
    catalogues = {row["annotation_item"]: row["catalogue"] for row
                  in read_jsonl(catalogue_dir / "catalogue_snapshots.jsonl")}
    accepted = {}
    if accepted_path is not None:
        accepted = {row["annotation_item"]: row for row in read_jsonl(accepted_path)
                    if row.get("review_status") == "accepted"}
    slots, errors = [], []
    for item in sorted(records):
        record = records[item]
        history = None
        if record["update_index"] == 2:
            history = records.get(f"{record['sequence_id']}_W1")
        frozen = accepted.get(f"{record['sequence_id']}_W1") if record["update_index"] == 2 else None
        # The frozen reference is checked against this window, then used only to open the gate
        # and to print the previous week's human state. It is never copied into this ledger.
        signed = accepted.get(item)
        if signed is not None and signed["profile_scope"] != scope_of(record):
            raise ValueError(f"Accepted slot {item} does not describe the built window")
        slot = slot_record(record, catalogues[item], history, frozen)
        errors += [{"annotation_item": item, **error} for error
                   in validate_record(slot, "reference") + check_reference(slot)]
        errors += [{"annotation_item": item, "code": "engagement_basis_disagrees_with_input",
                    "field": field} for field
                   in engagement_disagreement(record, slot["stage1_baseline"]["engagement_basis"])]
        slots.append(slot)
    if errors:
        raise ValueError(f"Annotation slots are not contract-clean: {errors[:3]}")
    gate = stage_two_gate(slots, accepted)
    if stage == "w2" and not gate["open"]:
        raise ValueError(f"Stage two stays closed: {len(gate['pending_w1'])} W1 slots are not "
                         f"accepted, e.g. {gate['pending_w1'][:3]}")
    update_index = 1 if stage == "w1" else 2
    staged = [slot for slot in slots if slot["update_index"] == update_index]
    packets, digests = [], []
    for slot in staged:
        record = records[slot["annotation_item"]]
        history = records.get(f"{slot['sequence_id']}_W1") if update_index == 2 else None
        catalogue = catalogues[slot["annotation_item"]]
        packets.append(packet(slot, record, catalogue, history))
        digests.append(digest_row(slot, record))
    summary = summarize(slots, staged, gate, stage, {
        "inputs": {"path": str(inputs_dir)},
        "catalogue": {"path": str(catalogue_dir)},
        "accepted_w1": None if accepted_path is None else {"path": str(accepted_path)}})
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "reference_slots.jsonl", slots)
    write_jsonl(output / f"annotation_packets_{stage}.jsonl", packets)
    write_jsonl(output / f"annotation_digests_{stage}.jsonl", digests)
    (output / f"review_sheet_{stage}.tsv").write_text(review_sheet(staged), encoding="utf-8")
    write_json(output / "stage_two_gate.json", gate)
    write_json(output / "manifest.json", summary)
    return summary


def summarize(slots, staged, gate, stage, sources):
    status = Counter(slot["review_status"] for slot in slots)
    return {
        "kind": "phase2_annotation_2w_v1",
        "ticket": 26,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "builder_version": BUILDER_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "rubric_revision": TWO_WEEK_POLICY_REVISION,
        "stage": stage,
        "planned_slots": len(slots),
        "written_slots": len(slots),
        "staged_slots": len(staged),
        "review_status": dict(status),
        "accepted_slots": status.get("accepted", 0),
        "stage_two_gate": {"open": gate["open"],
                           "pending_w1": len(gate["pending_w1"]),
                           "permanently_blocked_w1": len(gate["permanently_blocked_w1"])},
        "slots_with_a_kw_candidate": sum(1 for slot in staged
                                         if slot["stage1_baseline"]["kw_chapter_candidates"]),
        "slots_with_history_singletons": sum(1 for slot in staged
                                             if slot["stage1_baseline"]["history_singleton_errors"]),
        "sources": sources,
        "limitations": [
            "No slot is accepted here. Every record is pending and carries no annotator and no "
            "review time; only the Ticket 27 human pass may write accepted.",
            "The mechanical baseline in a packet is a rule rendering for reading; it is not a "
            "judgement and never enters a slot.",
            "Week 2 packets are only written once every W1 slot is accepted or permanently "
            "blocked, so no hindsight can be written back into W1.",
            "Packets print this week's evidence, the earlier raw ledger and the mechanical "
            "baseline. They never print a model profile or the historical single-window gold.",
            "Chapter candidates come from the Ticket 24 catalogue, which is chapter level only, "
            "so a concept-level refinement has almost no catalogue to refine into.",
        ],
    }
