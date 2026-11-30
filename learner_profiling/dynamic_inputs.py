"""Ticket 25: two-week unlabelled observation data, the W1 ledger and request templates.

Every window is rebuilt from the frozen extraction under the identity Ticket 22
froze: the anchor's own events, its chosen neighbour week, and the recorded
observation status. Weekly counts and engagement features are recomputed from the
events themselves; accuracy is correct events over events, never attempt-weighted,
and the old cumulative columns are dropped rather than carried forward.

Source events are deduplicated by `(source_file, event_id)`. Two events on one
problem with different source keys are two real attempts and both survive; the
same key twice is a duplicate import and is recorded where it was dropped.

Nothing here produces a label. `previous_profile` stays an unfilled slot: a W2
template is deliberately not a runnable request until the runner injects that
condition's own P1.
"""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json

from .assets import EVIDENCE, text_statistics, usable_text_ids
from .dynamic_cohort import WINDOW_DAYS, parse_utc
from .dynamic_contracts import check_request, validate_record
from .io import ROOT, read_jsonl, write_json, write_jsonl

COHORT_DIR = ROOT / "data/mooccubex_gold100_2w_v1/inputs"
CATALOGUE_DIR = ROOT / "data/mooccubex_concept_catalogue_v1"
BUILDER_VERSION = "phase2_dynamic_inputs_v1"
EVENT_GROUPS = ("text_events", "problem_attempt_events", "video_view_events")
METADATA_FIELDS = ("content", "exercise_id", "language", "location", "title")
W1_SLOTS = ("condition_id",)
W2_SLOTS = ("condition_id", "update_mode", "previous_profile")
CONDITION_MODE = {
    "dynamic_llm": "state_inheritance",
    "history_rebuild_llm": "raw_history_rebuild",
    "stateless_llm": "stateless",
    "stage1_rules": "stateless",
}


def source_key(event):
    """Spec 3.2: one source answer is one key, however many places it is summarised in."""
    source = str(event.get("source_file") or "").strip()
    event_id = str(event.get("event_id") or "").strip()
    if not source or not event_id:
        raise ValueError(f"Event without a frozen source identity: {event.get('event_id')!r}")
    return f"{source}#{event_id}"


def ordered(events):
    return sorted(events, key=lambda event: (event["event_time"], event["event_id"]))


def deduplicate(events, seen, window_id, group):
    """Same key twice is a duplicate import; the dropped copy is recorded, never silently lost."""
    kept, dropped = [], []
    for event in events:
        key = source_key(event)
        if key in seen:
            dropped.append({"source_event_key": key, "event_id": event["event_id"],
                            "group": group, "dropped_from_window_id": window_id,
                            "first_seen_window_id": seen[key],
                            "reason": "duplicate_source_event_key"})
            continue
        seen[key] = window_id
        kept.append(event)
    return kept, dropped


def catalogue_ids(event, mapping):
    """The frozen Ticket 24 identities this problem maps to; material only, no outcome."""
    row = mapping.get(event["problem_id"])
    if row is None:
        return []
    found = [row["chapter_item_id"]] if row["chapter_item_id"] else []
    return sorted(set(found + list(row["concept_item_ids"])))


def project_text(event, usable):
    projected = {
        "event_id": event["event_id"],
        "source_event_key": source_key(event),
        "event_type": event["event_type"],
        "event_time": event["event_time"],
        "text": event["text"],
        "concept_ids": sorted(set(event.get("concept_ids") or [])),
        "character_count": len(event["text"]),
        "usable_text": event["event_id"] in usable,
    }
    parent = str(event.get("parent_comment_id") or "").strip()
    if parent:
        projected["parent_comment_id"] = parent
    return projected


def project_problem(event, mapping):
    metadata = event.get("problem_metadata") or {}
    kept = {field: metadata[field] for field in METADATA_FIELDS
            if field in metadata and metadata[field] != ""}
    projected = {
        "event_id": event["event_id"],
        "source_event_key": source_key(event),
        "event_time": event["event_time"],
        "problem_id": event["problem_id"],
        "is_correct": event["is_correct"],
        "attempts": event["attempts"],
        "score": event["score"],
        "concept_ids": catalogue_ids(event, mapping),
    }
    if kept:
        projected["problem_metadata"] = kept
    return projected


def project_video(event):
    return {
        "event_id": event["event_id"],
        "source_event_key": source_key(event),
        "event_time": event["event_time"],
        "video_id": event["video_id"],
        "segment_count": event["segment_count"],
        "watched_seconds": event["watched_seconds"],
    }


def build_evidence(row, mapping, seen):
    """Project one frozen window onto the v4 evidence shape, dropping duplicate imports."""
    window_id = row["window_id"]
    groups, dropped = {}, []
    for group in EVENT_GROUPS:
        events = row["observed_evidence"].get(group)
        if not isinstance(events, list):
            raise ValueError(f"{window_id}: missing {group}; a missing array is not an empty week")
        kept, drops = deduplicate(ordered(events), seen, window_id, group)
        groups[group] = kept
        dropped += drops
    usable = set(usable_text_ids(groups["text_events"]))
    evidence = {
        "text_events": [project_text(event, usable) for event in groups["text_events"]],
        "problem_attempt_events": [project_problem(event, mapping)
                                   for event in groups["problem_attempt_events"]],
        "video_view_events": [project_video(event) for event in groups["video_view_events"]],
    }
    return evidence, dropped


def build_statistics(evidence):
    """One window only. Spec 4.2: accuracy is correct events over events, null without attempts."""
    texts = evidence["text_events"]
    attempts = evidence["problem_attempt_events"]
    videos = evidence["video_view_events"]
    correct = sum(event["is_correct"] for event in attempts)
    counts = {"comment": 0, "reply": 0, "problem_attempt": len(attempts),
              "video_view": len(videos)}
    for event in texts:
        counts[event["event_type"]] += 1
    statistics = {
        "event_counts": counts,
        "text_event_count": len(texts),
        "text_character_count": sum(event["character_count"] for event in texts),
        "problem_attempt_count": len(attempts),
        "correct_problem_attempt_count": correct,
        "unique_problem_count": len({event["problem_id"] for event in attempts}),
        "problem_accuracy": None if not attempts else correct / len(attempts),
        "video_view_event_count": len(videos),
        "video_segment_count": sum(event["segment_count"] for event in videos),
        "watched_seconds": float(sum(event["watched_seconds"] for event in videos)),
    }
    statistics.update(text_statistics(evidence))
    return statistics


def observed_window(record):
    """The v4 `observedWindow` payload of a built window, used as the history ledger entry."""
    return {
        "window_id": record["window_id"],
        "window_start": record["window_start"],
        "window_end": record["window_end"],
        "as_of_time": record["as_of_time"],
        "observation_status": record["observation_status"],
        "observed_evidence": record["observed_evidence"],
        "deterministic_statistics": record["deterministic_statistics"],
    }


def window_record(point, source_row, evidence, statistics, dropped):
    attempts = evidence["problem_attempt_events"]
    per_problem = Counter(event["problem_id"] for event in attempts)
    return {
        "schema_version": "phase2_dynamic_window_observation_v1",
        "sequence_id": point["sequence_id"],
        "annotation_item": point["annotation_item"],
        "update_index": point["update_index"],
        "learner_id": point["learner_id"],
        "course_id": point["course_id"],
        "window_id": point["window_id"],
        "window_start": point["window_start"],
        "window_end": point["window_end"],
        "as_of_time": point["as_of_time"],
        "observation_status": point["observation_status"],
        "is_anchor": point["is_anchor"],
        "selection_direction": point["selection_direction"],
        "observed_evidence": evidence,
        "deterministic_statistics": statistics,
        "source": {
            "source_files": sorted({event["source_event_key"].split("#", 1)[0]
                                    for group in EVENT_GROUPS for event in evidence[group]}),
            "event_count": sum(len(evidence[group]) for group in EVENT_GROUPS),
            "duplicate_source_events_dropped": len(dropped),
        },
        "repeat_attempt_problem_ids": sorted(problem for problem, count in per_problem.items()
                                             if count > 1),
    }


def scope_of(record):
    return {"learner_id": record["learner_id"], "course_id": record["course_id"],
            "window_id": record["window_id"], "window_start": record["window_start"],
            "window_end": record["window_end"]}


def build_payload(record, catalogue, provenance, ledger):
    """The condition-independent request body; the slots stay unset on purpose."""
    payload = {
        "schema_version": "llm_profiler_input_v4",
        "sequence_id": record["sequence_id"],
        "annotation_item": record["annotation_item"],
        "update_index": record["update_index"],
        "as_of_time": record["as_of_time"],
        "observation_status": record["observation_status"],
        "profile_scope": scope_of(record),
        "observed_evidence": record["observed_evidence"],
        "deterministic_statistics": {"current_window": record["deterministic_statistics"]},
        "history_evidence": ledger,
        "upstream_failure": None,
        "concept_catalogue": catalogue,
        "provenance": provenance,
    }
    if record["update_index"] == 1:
        payload.update(update_mode="initial", previous_profile=None)
    return payload


def specialise(template, condition_id, previous_profile=None, upstream_failure=None):
    """Fill a template's slots for one condition; each condition keeps its own information edge."""
    if template["status"] != "ready":
        raise ValueError(f"{template['annotation_item']} is {template['status']}, not runnable")
    request = json.loads(json.dumps(template["payload"]))
    request["condition_id"] = condition_id
    if template["update_index"] == 1:
        if previous_profile is not None or upstream_failure is not None:
            raise ValueError("The first timepoint has no earlier state to inherit")
        return request
    mode = CONDITION_MODE[condition_id]
    if mode == "state_inheritance" and previous_profile is None:
        if upstream_failure is None:
            raise ValueError("dynamic_llm needs its own P1 or a recorded upstream failure")
        mode = "history_reconstruction"
    if previous_profile is not None and CONDITION_MODE[condition_id] != "state_inheritance":
        raise ValueError(f"{condition_id} may not receive a previous profile")
    request["update_mode"] = mode
    request["previous_profile"] = previous_profile
    request["upstream_failure"] = upstream_failure if mode == "history_reconstruction" else None
    if mode == "stateless":
        request["history_evidence"] = None
    return request


def timepoints(cohort, availability, sequences):
    """The planned timepoints with the identity and status frozen for the cohort."""
    status = {row["annotation_item"]: row for row in availability}
    points = []
    for row in cohort:
        for update_index in (1, 2):
            prefix = f"w{update_index}"
            item = f"{row['sequence_id']}_W{update_index}"
            available = status[item]
            points.append({
                "sequence_id": row["sequence_id"],
                "annotation_item": item,
                "update_index": update_index,
                "learner_id": row["learner_id"],
                "course_id": row["course_id"],
                "window_id": row[f"{prefix}_window_id"],
                "window_start": row[f"{prefix}_window_start"],
                "window_end": row[f"{prefix}_window_end"],
                "as_of_time": row[f"{prefix}_window_end"],
                "observation_status": available["observation_status"],
                "is_anchor": row[f"{prefix}_window_id"] == row["anchor_window_id"],
                "selection_direction": row["selection_direction"],
            })
    return points


def read_source(evidence_path, points):
    wanted = {point["window_id"] for point in points}
    rows = {}
    with Path(evidence_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["window_id"] in wanted:
                rows[row["window_id"]] = row
    missing = sorted(wanted - set(rows))
    if missing:
        raise ValueError(f"Frozen extraction is missing planned windows: {missing[:3]}")
    return rows


def check_window(point, record, source_row):
    """Identity, boundaries and the recorded status must survive the rebuild unchanged."""
    problems = []
    start, end = parse_utc(record["window_start"]), parse_utc(record["window_end"])
    if end - start != timedelta(days=WINDOW_DAYS):
        problems.append("window_is_not_seven_days")
    for group in EVENT_GROUPS:
        for event in record["observed_evidence"][group]:
            moment = parse_utc(event["event_time"])
            if moment is None or not start <= moment < end:
                problems.append("event_outside_the_frozen_window")
                break
    events = record["source"]["event_count"]
    if point["observation_status"] == "observed_empty" and events:
        problems.append("empty_week_carries_events")
    if point["observation_status"] == "observed_nonempty" and not events:
        problems.append("nonempty_week_lost_all_events")
    return problems


def build_inputs(cohort_dir=None, catalogue_dir=None, evidence_path=None, output=None):
    cohort_dir = Path(cohort_dir or COHORT_DIR)
    catalogue_dir = Path(catalogue_dir or CATALOGUE_DIR)
    evidence_path = Path(evidence_path or EVIDENCE)
    output = Path(output or cohort_dir)
    cohort = read_jsonl(cohort_dir / "cohort.jsonl")
    availability = read_jsonl(cohort_dir / "window_availability.jsonl")
    sequences = read_jsonl(cohort_dir / "sequence_manifest.jsonl")
    catalogues = {row["annotation_item"]: row for row
                  in read_jsonl(catalogue_dir / "catalogue_snapshots.jsonl")}
    mapping = {row["problem_id"]: row for row
               in read_jsonl(catalogue_dir / "problem_mapping.jsonl")}
    points = timepoints(cohort, availability, sequences)
    source = read_source(evidence_path, points)
    records, templates, dropped, blocked, faults = [], [], [], [], []
    by_sequence = defaultdict(dict)
    for point in points:
        if point["observation_status"] != "observed_empty" and \
                point["observation_status"] != "observed_nonempty":
            blocked.append({"annotation_item": point["annotation_item"],
                            "observation_status": point["observation_status"],
                            "reason": "coverage_unknown_blocks_input_construction"})
            templates.append(blocked_template(point))
            continue
        seen = by_sequence[point["sequence_id"]].setdefault("seen", {})
        row = source[point["window_id"]]
        evidence, drops = build_evidence(row, mapping, seen)
        statistics = build_statistics(evidence)
        record = window_record(point, row, evidence, statistics, drops)
        problems = check_window(point, record, row)
        faults += [{"annotation_item": point["annotation_item"], "problem": problem}
                   for problem in problems]
        dropped += drops
        records.append(record)
        by_sequence[point["sequence_id"]][point["update_index"]] = record
    if faults:
        raise ValueError(f"Rebuilt windows disagree with the frozen freeze: {faults[:3]}")
    for point in points:
        record = by_sequence[point["sequence_id"]].get(point["update_index"])
        if record is None:
            continue
        first = by_sequence[point["sequence_id"]].get(1)
        ledger = None
        if point["update_index"] == 2:
            if first is None:
                blocked.append({"annotation_item": point["annotation_item"],
                                "reason": "history_window_unavailable"})
                templates.append(blocked_template(point))
                continue
            ledger = {"windows": [observed_window(first)]}
        catalogue = catalogues[point["annotation_item"]]["catalogue"]
        provenance = {
            "builder_version": BUILDER_VERSION,
            "contains_human_reference": False,
        }
        payload = build_payload(record, catalogue, provenance, ledger)
        templates.append({
            "sequence_id": point["sequence_id"],
            "annotation_item": point["annotation_item"],
            "update_index": point["update_index"],
            "learner_id": point["learner_id"],
            "course_id": point["course_id"],
            "window_id": point["window_id"],
            "as_of_time": point["as_of_time"],
            "observation_status": point["observation_status"],
            "status": "ready",
            "slots": list(W1_SLOTS if point["update_index"] == 1 else W2_SLOTS),
            "history_window_ids": [window["window_id"] for window in (ledger or {}).get("windows", [])],
            "catalogue_version": catalogue["catalogue_version"],
            "payload": payload,
        })
    verify_templates(templates)
    summary = summarize(points, records, templates, dropped, blocked, by_sequence, mapping,
                        {"cohort": {"path": str(cohort_dir)},
                         "catalogue": {"path": str(catalogue_dir)},
                         "extraction": {"path": str(evidence_path)}})
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "experimental_profile_inputs.jsonl", records)
    write_jsonl(output / "profiler_request_templates.jsonl", templates)
    write_jsonl(output / "duplicate_source_events.jsonl", dropped)
    write_jsonl(output / "blocked_timepoints.jsonl", blocked)
    write_json(output / "inputs_manifest.json", summary)
    return summary


def blocked_template(point):
    return {
        "sequence_id": point["sequence_id"],
        "annotation_item": point["annotation_item"],
        "update_index": point["update_index"],
        "learner_id": point["learner_id"],
        "course_id": point["course_id"],
        "window_id": point["window_id"],
        "as_of_time": point["as_of_time"],
        "observation_status": point["observation_status"],
        "status": "blocked_source_coverage",
        "slots": [],
        "history_window_ids": [],
        "catalogue_version": None,
        "payload": None,
    }


def verify_templates(templates):
    """Every deterministic specialisation must already satisfy the v4 request contract."""
    errors = []
    for template in templates:
        if template["status"] != "ready":
            continue
        conditions = (("dynamic_llm", None, None), ("stateless_llm", None, None),
                      ("history_rebuild_llm", None, None), ("stage1_rules", None, None))
        for condition_id, previous, failure in conditions:
            if template["update_index"] == 2 and CONDITION_MODE[condition_id] == "state_inheritance":
                continue
            request = specialise(template, condition_id, previous, failure)
            found = validate_record(request, "input") + check_request(request)
            errors += [{"annotation_item": template["annotation_item"],
                        "condition_id": condition_id, **error} for error in found]
    if errors:
        raise ValueError(f"Built requests are not contract-clean: {errors[:3]}")


def summarize(points, records, templates, dropped, blocked, by_sequence, mapping, sources):
    status = Counter(point["observation_status"] for point in points)
    ready = sum(1 for row in templates if row["status"] == "ready")
    repeats_in_week = sum(len(record["repeat_attempt_problem_ids"]) for record in records)
    cross_week, chapter_repeat = 0, 0
    for sequence_id, weeks in by_sequence.items():
        first, second = weeks.get(1), weeks.get(2)
        if not (first and second):
            continue
        ids = [{event["problem_id"] for event in week["observed_evidence"]["problem_attempt_events"]}
               for week in (first, second)]
        cross_week += len(ids[0] & ids[1])
        errors = []
        for week in (first, second):
            errors.append({chapter for event in week["observed_evidence"]["problem_attempt_events"]
                           if event["is_correct"] == 0
                           for chapter in [(mapping.get(event["problem_id"]) or {}).get("chapter_item_id")]
                           if chapter})
        chapter_repeat += 1 if errors[0] & errors[1] else 0
    return {
        "kind": "phase2_dynamic_inputs_v1",
        "ticket": 25,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "builder_version": BUILDER_VERSION,
        "planned_timepoints": len(points),
        "built_windows": len(records),
        "ready_templates": ready,
        "blocked_timepoints": len(blocked),
        "sequences_with_both_weeks": sum(1 for weeks in by_sequence.values()
                                         if weeks.get(1) and weeks.get(2)),
        "observation_status": dict(status),
        "total_events": sum(record["source"]["event_count"] for record in records),
        "duplicate_source_events_dropped": len(dropped),
        "problems_reattempted_within_one_week": repeats_in_week,
        "problems_attempted_in_both_weeks": cross_week,
        "sequences_with_a_chapter_erred_in_both_weeks": chapter_repeat,
        "empty_weeks": status.get("observed_empty", 0),
        "sources": sources,
        "limitations": [
            "Observation data only: no gold label, no model profile, no weakness judgement.",
            "A W2 template is not a runnable request. previous_profile stays an unfilled slot "
            "until the runner injects that condition's own verified P1.",
            "condition_id is part of the request body, so the W1 requests of two conditions are "
            "not byte identical and spec §9.1 W1 sharing does not apply as built.",
            "problem_attempt_events carry the frozen Ticket 24 catalogue identities in "
            "concept_ids; problem_metadata.location stays as extracted, and the two disagree for "
            "the problems Ticket 24 counted.",
            "An empty week keeps problem_accuracy null and empty arrays; it is not evidence that "
            "the learner did nothing.",
            "Cross-week repetition is scarce in this cohort: no problem is attempted in both "
            "weeks, so the spec §5.3 cross-week rule can only act at chapter granularity.",
        ],
    }
