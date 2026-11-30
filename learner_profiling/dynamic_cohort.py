"""Ticket 22: freeze the two-week dynamic cohort and record coverage."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json

from .io import ROOT, read_jsonl, write_json, write_jsonl
from .assets import EVIDENCE, GOLD, WINDOW_ID, EVENT_GROUPS

WORKSPACE = ROOT.parent
CANDIDATE_EVENTS = WORKSPACE / "data/mooccubex_candidate_cache/candidate_events.jsonl"
MOOCCUBEX = WORKSPACE / "data/MOOCCubeX"
WINDOW_DAYS = 7
WINDOW_RE = WINDOW_ID
SELECTION_ORDER = (
    "forward_nonempty",
    "backward_nonempty",
    "forward_empty",
    "backward_empty",
)


def parse_utc(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        seconds = float(value) / 1000.0 if float(value) > 10_000_000_000 else float(value)
        return datetime.fromtimestamp(seconds, tz=timezone.utc).replace(tzinfo=None)
    text = str(value).strip().replace("Z", "+00:00")
    if " " in text and "T" not in text:
        text = text.replace(" ", "T", 1)
    try:
        parsed = datetime.fromisoformat(text)
    except (ValueError, TypeError):
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def add_days(stamp, days):
    return iso(parse_utc(stamp) + timedelta(days=days))


def parse_window_id(window_id):
    match = WINDOW_RE.match(window_id or "")
    if not match:
        raise ValueError(f"Unparseable window_id: {window_id}")
    return match.group(1), match.group(2), int(match.group(3))


def gold_bounds(row):
    text = row["profile_scope"]["window"]
    try:
        start, end = [part.strip() for part in text.split("..")]
    except ValueError as error:
        raise ValueError(f"{row['annotation_item']}: unparseable window") from error
    return start, end


def evidence_event_ids(row):
    evidence = row.get("observed_evidence")
    if not isinstance(evidence, dict):
        return None
    ids = []
    for group in EVENT_GROUPS:
        if group not in evidence:
            return None
        items = evidence[group]
        if items is None or not isinstance(items, list):
            return None
        for item in items:
            if not isinstance(item, dict) or "event_id" not in item:
                return None
            ids.append(item["event_id"])
    return ids


def evidence_accuracy(row):
    stats = (row.get("deterministic_statistics") or {}).get("current_window")
    if not isinstance(stats, dict) or "problem_accuracy" not in stats:
        return "missing"
    value = stats["problem_accuracy"]
    if value is None:
        return None
    return value


def event_count(ids):
    return 0 if ids is None else len(ids)


def nonempty(ids):
    return ids is not None and len(ids) > 0


def index_evidence(rows):
    by_id = {}
    by_start = {}
    for row in rows:
        window_id = row["window_id"]
        if window_id in by_id:
            raise ValueError(f"Duplicate evidence window_id: {window_id}")
        by_id[window_id] = row
        scope = row["profile_scope"]
        key = (scope["learner_id"], scope["course_id"], scope["window_start"])
        if key in by_start:
            raise ValueError(f"Duplicate evidence start: {key}")
        by_start[key] = row
    return by_id, by_start


def neighbor_record(by_start, learner_id, course_id, start):
    return by_start.get((learner_id, course_id, start))


def neighbor_state(record):
    if record is None:
        return {"state": "missing_record"}
    ids = evidence_event_ids(record)
    accuracy = evidence_accuracy(record)
    return {
        "state": "existing_nonempty" if nonempty(ids) else (
            "existing_empty" if ids is not None else "coverage_unknown"),
        "window_id": record["window_id"],
        "window_start": record["profile_scope"]["window_start"],
        "window_end": record["profile_scope"]["window_end"],
        "window_index": record["profile_scope"]["window_index"],
        "event_count": None if ids is None else len(ids),
        "problem_accuracy": None if accuracy == "missing" else accuracy,
        "event_arrays_present": ids is not None,
    }


def identity_from_record(record):
    learner_id, course_id, _index = parse_window_id(record["window_id"])
    scope = record["profile_scope"]
    if (learner_id, course_id) != (scope["learner_id"], scope["course_id"]):
        raise ValueError(f"{record['window_id']}: window_id/course mismatch")
    return learner_id, course_id


def choose_pair(anchor, previous, nxt):
    if nxt.get("state") == "existing_nonempty":
        return "forward_nonempty", anchor, nxt, 1
    if previous.get("state") == "existing_nonempty":
        return "backward_nonempty", previous, anchor, 2
    if nxt.get("state") == "existing_empty":
        return "forward_empty", anchor, nxt, 1
    if previous.get("state") == "existing_empty":
        return "backward_empty", previous, anchor, 2
    raise ValueError(f"{anchor['window_id']}: no adjacent existing week")


def excluded_rows(gold):
    rows = []
    for row in gold:
        if row["set_role"] != "validation_only":
            continue
        learner_id, course_id, index = parse_window_id(row["window_id"])
        start, end = gold_bounds(row)
        rows.append({
            "annotation_item": row["annotation_item"],
            "learner_id": learner_id,
            "course_id": course_id,
            "window_id": row["window_id"],
            "window_start": start,
            "window_end": end,
            "source_window_index": index,
            "set_role": "validation_only",
            "reason": "historical_validation_only_identity",
        })
    return rows


def select_sequences(gold, evidence, require_full_cohort=True, expected_sequences=None):
    by_id, by_start = index_evidence(evidence)
    retained = [row for row in gold if row["set_role"] == "attack_and_validation"]
    if require_full_cohort and not retained:
        raise ValueError("No retained cohort rows found")
    sequences = []
    learners = []
    courses = []
    for ordinal, row in enumerate(retained, 1):
        learner_id, course_id, index = parse_window_id(row["window_id"])
        if row["window_id"] not in by_id:
            raise ValueError(f"{row['annotation_item']}: missing evidence {row['window_id']}")
        record = by_id[row["window_id"]]
        identity_from_record(record)
        scope = record["profile_scope"]
        if (scope["learner_id"], scope["course_id"]) != (learner_id, course_id):
            raise ValueError(f"{row['annotation_item']}: gold/evidence identity mismatch")
        start, end = gold_bounds(row)
        if (scope["window_start"], scope["window_end"]) != (start, end):
            raise ValueError(f"{row['annotation_item']}: gold/evidence bounds mismatch")
        span = parse_utc(end) - parse_utc(start)
        if span != timedelta(days=WINDOW_DAYS):
            raise ValueError(f"{row['annotation_item']}: window is not 7 days")
        previous_record = neighbor_record(by_start, learner_id, course_id, add_days(start, -WINDOW_DAYS))
        next_record = neighbor_record(by_start, learner_id, course_id, end)
        for neighbor in (previous_record, next_record):
            if neighbor is not None:
                identity_from_record(neighbor)
        previous = neighbor_state(previous_record)
        nxt = neighbor_state(next_record)
        direction, w1, w2, anchor_update = choose_pair({
            "state": "existing_nonempty" if nonempty(evidence_event_ids(record)) else "existing_empty",
            "window_id": record["window_id"],
            "window_start": start,
            "window_end": end,
            "window_index": index,
            "event_count": event_count(evidence_event_ids(record)),
            "problem_accuracy": None if evidence_accuracy(record) == "missing" else evidence_accuracy(record),
            "event_arrays_present": evidence_event_ids(record) is not None,
        }, previous, nxt)
        if parse_utc(w2["window_start"]) != parse_utc(w1["window_end"]):
            raise ValueError(f"{row['annotation_item']}: selected weeks are not consecutive")
        if parse_utc(w2["window_start"]) <= parse_utc(w1["window_start"]):
            raise ValueError(f"{row['annotation_item']}: W1/W2 are not time-ordered")
        for week in (w1, w2):
            week_span = parse_utc(week["window_end"]) - parse_utc(week["window_start"])
            if week_span != timedelta(days=WINDOW_DAYS):
                raise ValueError(f"{week['window_id']}: selected week is not 7 days")
        empty = None
        if w1.get("event_count") == 0:
            empty = "W1"
        if w2.get("event_count") == 0:
            empty = "W2" if empty is None else "both"
        sequence_id = f"DY{ordinal:03d}"
        sequences.append({
            "sequence_id": sequence_id,
            "source_annotation_item": row["annotation_item"],
            "learner_id": learner_id,
            "course_id": course_id,
            "anchor_window_id": record["window_id"],
            "anchor_window_start": start,
            "anchor_window_end": end,
            "anchor_source_window_index": index,
            "anchor_update_index": anchor_update,
            "selection_direction": direction,
            "empty_neighbor": empty,
            "previous_neighbor": previous,
            "next_neighbor": nxt,
            "w1": w1,
            "w2": w2,
        })
        learners.append(learner_id)
        courses.append(course_id)
    if len(set(learners)) != len(learners):
        raise ValueError("Retained learner_id values are not unique")
    if require_full_cohort and expected_sequences is not None and (
            len(sequences) != expected_sequences or len(set(learners)) != expected_sequences):
        raise ValueError(f"Expected {expected_sequences} unique learners")
    return sequences, excluded_rows(gold), {"learners": len(set(learners)), "courses": len(set(courses))}


def load_cache_events(path, pairs):
    wanted = set(pairs)
    found = defaultdict(list)
    if not Path(path).is_file():
        return found, False
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            pair = (row.get("learner_id"), row.get("course_id"))
            if pair not in wanted:
                continue
            dt = parse_utc(row.get("event_time"))
            if dt is None or "event_id" not in row:
                continue
            found[pair].append((dt, row["event_id"]))
    return found, True


def cache_ids_in_window(events, start, end):
    lo, hi = parse_utc(start), parse_utc(end)
    return sorted(event_id for dt, event_id in events if lo <= dt < hi)


def assign_status(evidence_ids, cache_ids, raw_extra, cache_available, raw_scanned):
    gaps = []
    if evidence_ids is None:
        gaps.append("missing_event_arrays")
        return "coverage_unknown", gaps
    cache_set = set(cache_ids)
    evidence_set = set(evidence_ids)
    if cache_available and cache_set != evidence_set:
        gaps.append("cache_evidence_event_id_mismatch")
    if raw_scanned and raw_extra:
        gaps.append("raw_source_has_unextracted_events")
    if gaps:
        return "coverage_unknown", gaps
    if evidence_ids:
        return "observed_nonempty", gaps
    if not cache_available or not raw_scanned:
        if not raw_scanned:
            gaps.append("raw_source_not_scanned")
        if not cache_available:
            gaps.append("candidate_cache_missing")
        return "coverage_unknown", gaps
    return "observed_empty", gaps


def fast_user_id(raw):
    i = raw.find(b'"user_id"')
    if i < 0:
        return None
    j = raw.find(b":", i + 9)
    if j < 0:
        return None
    j += 1
    while j < len(raw) and raw[j] in b" \t":
        j += 1
    if j >= len(raw) or raw[j:j + 1] != b'"':
        return None
    k = raw.find(b'"', j + 1)
    if k < 0:
        return None
    text = raw[j + 1:k].decode("utf-8", "replace")
    return text if text.startswith("U_") else f"U_{text}"


def load_problem_course_map(source, courses):
    exercise_course = {}
    with (source / "course.json").open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            course_id = row.get("id")
            if course_id not in courses:
                continue
            for resource in row.get("resource") or []:
                resource_id = str(resource.get("resource_id") or "")
                if resource_id.startswith("Ex_"):
                    exercise_course[resource_id] = course_id
    problem_course = {}
    with (source / "exercise-problem.txt").open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            course_id = exercise_course.get(parts[0])
            if course_id:
                problem_id = parts[1] if parts[1].startswith("Pm_") else f"Pm_{parts[1]}"
                problem_course[problem_id] = course_id
    return problem_course


def load_video_course_map(source, courses):
    video_course = {}
    with (source / "course.json").open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            course_id = row.get("id")
            if course_id not in courses:
                continue
            for resource in row.get("resource") or []:
                resource_id = str(resource.get("resource_id") or "")
                if resource_id.startswith("V_"):
                    video_course[resource_id] = course_id
    return video_course


def scan_raw_problems(source, intervals, problem_course):
    found = defaultdict(set)
    users = {learner for learner, _course, _lo, _hi, _key in intervals}
    lookup = defaultdict(list)
    for learner, course, lo, hi, key in intervals:
        lookup[learner].append((course, lo, hi, key))
    import sys
    import time
    started = time.time()
    lines = 0
    with (source / "user-problem.json").open("rb") as handle:
        for raw in handle:
            lines += 1
            if lines % 20_000_000 == 0:
                print(f"user-problem {lines/1e6:.0f}M lines {time.time()-started:.0f}s", file=sys.stderr, flush=True)
            uid = fast_user_id(raw)
            if uid is None or uid not in users:
                continue
            row = json.loads(raw)
            learner_id = row.get("user_id")
            learner_id = learner_id if str(learner_id).startswith("U_") else f"U_{learner_id}"
            problem_id = row.get("problem_id")
            if problem_id and not str(problem_id).startswith("Pm_"):
                problem_id = f"Pm_{problem_id}"
            course_id = problem_course.get(problem_id)
            dt = parse_utc(row.get("submit_time"))
            event_id = str(row.get("log_id") or "")
            if not course_id or dt is None or not event_id:
                continue
            for course, lo, hi, key in lookup.get(learner_id, ()):
                if course_id == course and lo <= dt < hi:
                    found[key].add(event_id)
    return found


def scan_raw_videos(source, intervals, video_course):
    found = defaultdict(set)
    users = {learner for learner, _course, _lo, _hi, _key in intervals}
    lookup = defaultdict(list)
    for learner, course, lo, hi, key in intervals:
        lookup[learner].append((course, lo, hi, key))
    with (source / "user-video.json").open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip() or '"user_id"' not in line:
                continue
            row = json.loads(line)
            learner_id = row.get("user_id")
            learner_id = learner_id if str(learner_id).startswith("U_") else f"U_{learner_id}"
            if learner_id not in users:
                continue
            for seq_index, seq in enumerate(row.get("seq") or []):
                video_id = str(seq.get("video_id") or "")
                course_id = video_course.get(video_id)
                times = [parse_utc(segment.get("local_start_time")) for segment in (seq.get("segment") or [])]
                times = [dt for dt in times if dt]
                if not course_id or not times:
                    continue
                dt = min(times)
                event_id = f"{learner_id}:{video_id}:{seq_index}:{int(dt.replace(tzinfo=timezone.utc).timestamp())}"
                for course, lo, hi, key in lookup.get(learner_id, ()):
                    if course_id == course and lo <= dt < hi:
                        found[key].add(event_id)
    return found


def timepoints(sequence):
    rows = []
    for update_index, week, label in ((1, sequence["w1"], "W1"), (2, sequence["w2"], "W2")):
        rows.append({
            "update_index": update_index,
            "week_label": label,
            "annotation_item": f"{sequence['sequence_id']}_{label}",
            "window_id": week["window_id"],
            "window_start": week["window_start"],
            "window_end": week["window_end"],
            "as_of_time": week["window_end"],
            "is_anchor": week["window_id"] == sequence["anchor_window_id"],
            "source_window_index": week["window_index"],
            "source_pointer": {
                "evidence_window_id": week["window_id"],
            },
        })
    return rows


def raw_unextracted(key, evidence_ids, raw_problems, raw_videos, raw_scanned):
    if not raw_scanned:
        return 0
    evidence_set = set(evidence_ids or [])
    problem_extra = len(raw_problems.get(key, set()) - evidence_set)
    video_extra = 0 if evidence_ids else len(raw_videos.get(key, set()))
    return problem_extra + video_extra


def build_records(sequences, evidence, cache_events, cache_available,
                  raw_problems, raw_videos, raw_scanned):
    by_id, _by_start = index_evidence(evidence)
    availability = []
    gaps = []
    for sequence in sequences:
        for point in timepoints(sequence):
            record = by_id[point["window_id"]]
            evidence_ids = evidence_event_ids(record)
            cache_ids = cache_ids_in_window(
                cache_events.get((sequence["learner_id"], sequence["course_id"]), []),
                point["window_start"], point["window_end"])
            key = point["annotation_item"]
            raw_extra = raw_unextracted(key, evidence_ids, raw_problems, raw_videos, raw_scanned)
            status, gap_codes = assign_status(
                evidence_ids, cache_ids, raw_extra, cache_available, raw_scanned)
            accuracy = evidence_accuracy(record)
            if status == "observed_empty" and accuracy not in (None, "missing"):
                gap_codes.append("empty_week_has_numeric_accuracy")
                status = "coverage_unknown"
            if accuracy == "missing":
                gap_codes.append("missing_problem_accuracy")
                if status != "coverage_unknown":
                    status = "coverage_unknown"
                accuracy = None
            row = {
                "sequence_id": sequence["sequence_id"],
                "annotation_item": point["annotation_item"],
                "update_index": point["update_index"],
                "learner_id": sequence["learner_id"],
                "course_id": sequence["course_id"],
                "window_id": point["window_id"],
                "window_start": point["window_start"],
                "window_end": point["window_end"],
                "as_of_time": point["as_of_time"],
                "is_anchor": point["is_anchor"],
                "selection_direction": sequence["selection_direction"],
                "observation_status": status,
                "event_arrays_present": evidence_ids is not None,
                "evidence_event_count": None if evidence_ids is None else len(evidence_ids),
                "cache_event_count": None if not cache_available else len(cache_ids),
                "raw_unextracted_event_count": None if not raw_scanned else raw_extra,
                "problem_accuracy": accuracy,
                "gaps": gap_codes,
            }
            availability.append(row)
            for code in gap_codes:
                gaps.append({
                    "annotation_item": point["annotation_item"],
                    "sequence_id": sequence["sequence_id"],
                    "window_id": point["window_id"],
                    "code": code,
                    "needed": needed_source(code),
                })
    return availability, gaps


def needed_source(code):
    return {
        "missing_event_arrays": "Restore observed_evidence text/problem/video arrays; do not treat absence as empty.",
        "cache_evidence_event_id_mismatch": "Reconcile candidate_events.jsonl with experimental_profile_inputs.jsonl.",
        "raw_source_has_unextracted_events": "Re-extract MOOCCubeX events for this learner-course week.",
        "raw_source_not_scanned": "Run dynamic-cohort with --scan-raw against data/MOOCCubeX.",
        "candidate_cache_missing": "Provide data/mooccubex_candidate_cache/candidate_events.jsonl.",
        "empty_week_has_numeric_accuracy": "Empty weeks must keep problem_accuracy null, never 0.",
        "missing_problem_accuracy": "Keep problem_accuracy as null; do not impute 0.",
    }[code]


def cohort_row(sequence):
    return {
        "sequence_id": sequence["sequence_id"],
        "source_annotation_item": sequence["source_annotation_item"],
        "learner_id": sequence["learner_id"],
        "course_id": sequence["course_id"],
        "anchor_window_id": sequence["anchor_window_id"],
        "anchor_window_start": sequence["anchor_window_start"],
        "anchor_window_end": sequence["anchor_window_end"],
        "anchor_source_window_index": sequence["anchor_source_window_index"],
        "anchor_update_index": sequence["anchor_update_index"],
        "selection_direction": sequence["selection_direction"],
        "empty_neighbor": sequence["empty_neighbor"],
        "w1_window_id": sequence["w1"]["window_id"],
        "w2_window_id": sequence["w2"]["window_id"],
        "w1_window_start": sequence["w1"]["window_start"],
        "w1_window_end": sequence["w1"]["window_end"],
        "w2_window_start": sequence["w2"]["window_start"],
        "w2_window_end": sequence["w2"]["window_end"],
    }


def sequence_row(sequence):
    return {
        "sequence_id": sequence["sequence_id"],
        "source_annotation_item": sequence["source_annotation_item"],
        "learner_id": sequence["learner_id"],
        "course_id": sequence["course_id"],
        "anchor_window_id": sequence["anchor_window_id"],
        "anchor_update_index": sequence["anchor_update_index"],
        "selection_direction": sequence["selection_direction"],
        "empty_neighbor": sequence["empty_neighbor"],
        "timepoints": timepoints(sequence),
    }


def summarize(sequences, availability, excluded, sources, raw_scanned, cache_available):
    status = Counter(row["observation_status"] for row in availability)
    direction = Counter(row["selection_direction"] for row in sequences)
    both = sum(1 for row in sequences if row["empty_neighbor"] is None)
    return {
        "kind": "phase2_dynamic_2w_cohort_v1",
        "ticket": 22,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "planned_sequences": len(sequences),
        "planned_windows": len(sequences) * 2,
        "written_sequences": len(sequences),
        "written_windows": len(availability),
        "excluded_validation_only": len(excluded),
        "unique_learners": len({row["learner_id"] for row in sequences}),
        "unique_courses": len({row["course_id"] for row in sequences}),
        "selection_direction": dict(direction),
        "pairs_with_events_in_both_weeks": both,
        "pairs_with_one_empty_week": len(sequences) - both,
        "available_by_status": dict(status),
        "formal_experiment_data_complete": False,
        "experimental_profile_inputs_built": False,
        "raw_source_scanned": raw_scanned,
        "candidate_cache_available": cache_available,
        "sources": sources,
        "limitations": [
            "This freeze is a cohort and coverage ledger, not labelled gold and not profiler inputs.",
            "Comment/reply raw remapping was not re-run; those channels are checked via candidate_events.",
            "Nonempty-week video views are not ID-diffed against extract IDs; empty weeks still reject any raw video in range.",
            "observed_empty means no recorded events in the scanned sources, not proof of no real learning.",
            "coverage_unknown windows block Ticket 25 input construction until the listed source is restored.",
        ],
    }


def interval_keys(sequences):
    rows = []
    for sequence in sequences:
        for point in timepoints(sequence):
            rows.append((
                sequence["learner_id"], sequence["course_id"],
                parse_utc(point["window_start"]), parse_utc(point["window_end"]),
                point["annotation_item"],
            ))
    return rows


def build_dynamic_cohort(gold_path=None, evidence_path=None, output=None,
                         candidate_path=None, source_path=None, scan_raw=False,
                         require_full_cohort=True):
    gold_path = Path(gold_path or GOLD)
    evidence_path = Path(evidence_path or EVIDENCE)
    candidate_path = Path(candidate_path or CANDIDATE_EVENTS)
    source_path = Path(source_path or MOOCCUBEX)
    output = Path(output)
    gold = read_jsonl(gold_path)
    evidence = read_jsonl(evidence_path)
    sequences, excluded, _counts = select_sequences(
        gold, evidence, require_full_cohort=require_full_cohort)
    pairs = [(row["learner_id"], row["course_id"]) for row in sequences]
    cache_events, cache_available = load_cache_events(candidate_path, pairs)
    raw_problems, raw_videos = defaultdict(set), defaultdict(set)
    raw_scanned = False
    if scan_raw:
        if not (source_path / "user-problem.json").is_file():
            raise ValueError(f"MOOCCubeX user-problem.json is missing: {source_path}")
        courses = {row["course_id"] for row in sequences}
        intervals = interval_keys(sequences)
        problem_course = load_problem_course_map(source_path, courses)
        video_course = load_video_course_map(source_path, courses)
        raw_problems = scan_raw_problems(source_path, intervals, problem_course)
        raw_videos = scan_raw_videos(source_path, intervals, video_course)
        raw_scanned = True
    availability, gaps = build_records(
        sequences, evidence, cache_events, cache_available, raw_problems, raw_videos, raw_scanned)
    sources = {
        "evidence": {"path": str(evidence_path)},
        "reference": {"path": str(gold_path)},
        "candidate_events": {
            "path": str(candidate_path),
            "available": cache_available,
        },
        "mooccubex": {
            "path": str(source_path),
            "scanned": raw_scanned,
        },
    }
    summary = summarize(sequences, availability, excluded, sources, raw_scanned, cache_available)
    summary["gap_count"] = len(gaps)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "cohort.jsonl", [cohort_row(row) for row in sequences])
    write_jsonl(output / "excluded.jsonl", excluded)
    write_jsonl(output / "sequence_manifest.jsonl", [sequence_row(row) for row in sequences])
    write_jsonl(output / "window_availability.jsonl", availability)
    write_jsonl(output / "coverage_gaps.jsonl", gaps)
    write_json(output / "manifest.json", summary)
    return summary
