"""M0 preflight and deterministic, label-free current-window inputs."""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import re

from jsonschema import ValidationError

from .io import DATA, ROOT, read_jsonl, unique_index

RUBRIC = ROOT / "doc/phase2_annotation.md"
EVIDENCE = DATA / "experimental_profile_inputs.jsonl"
GOLD = ROOT / "data/mooccubex_gold100_2w_v1/human_annotated_reference_set.jsonl"
ALIAS_VERSION = "gold_chapter_alias_v1"
GOLD_ALIASES = {"ch:(no chapter)": "ch:__unmapped__"}
PROMPT = ROOT / "prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/index.json"
FIXTURES = ROOT / "prompts/fixtures/dynamic_profiler_cases_v1.jsonl"
EVENT_GROUPS = ("text_events", "problem_attempt_events", "video_view_events")
WINDOW_ID = re.compile(r"^(U_[0-9]+)__(C_[0-9]+)__w([0-9]+)$")


def _v3_validator(contract):
    """Legacy v3 validator, imported only when a v3 record is actually validated."""
    raise RuntimeError("The v3 contract family was removed after the v4 migration")

def validate(value, validator, context):
    """Expose source context without rewriting invalid values."""
    try:
        validator.validate(value)
    except ValidationError as error:
        path = "/".join(map(str, error.absolute_path)) or "<root>"
        raise ValueError(f"{context}: {path}: {error.message}") from error


def chapter(event):
    metadata = event.get("problem_metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("problem_metadata must be an object when present")
    location = metadata.get("location")
    if location is not None and not isinstance(location, str):
        raise ValueError("location must be string or null")
    return "ch:" + ((location or "").strip() or "__unmapped__")


def candidates(evidence):
    labels = sorted({chapter(e) for e in evidence["problem_attempt_events"]})
    return [{"label_id": label,
             "label_text": "No chapter metadata" if label == "ch:__unmapped__" else "Chapter " + label[3:],
             "label_source": "chapter_location"} for label in labels]


def project_gold(row):
    return {GOLD_ALIASES.get(label, label)
            for label in row["knowledge_weakness"]["weaknesses"]}


def rule_kw(row):
    """Regression oracle only; not a model predictor or candidate source."""
    check_event_ids(row)
    check_statistics(row)
    events = row["observed_evidence"]["problem_attempt_events"]
    if len({e["problem_id"] for e in events}) < 5:
        return "insufficient_evidence", set()
    errors = Counter(chapter(e) for e in events if e["is_correct"] == 0)
    labels = {label for label, count in errors.items() if count >= 2}
    return ("identified" if labels else "no_observed_weakness"), labels


def utc_day(event):
    return datetime.fromisoformat(event["event_time"].replace("Z", "+00:00")).astimezone(timezone.utc).date()


def usable_text_ids(events):
    """§5.1 order and dedup: sort by (event_time, event_id), drop exact repeats and whitespace."""
    seen, usable = set(), []
    for event in sorted(events, key=lambda item: (item["event_time"], item["event_id"])):
        text = event["text"]
        if text.strip() and text not in seen:
            usable.append(event["event_id"])
        seen.add(text)
    return usable


def text_statistics(evidence):
    """A, B, usable-text count, S and L. Deterministic; no content judgment happens here."""
    events = {group: evidence[group] for group in EVENT_GROUPS}
    for event in events["text_events"]:
        if not isinstance(event["text"], str):
            raise ValueError("text must be a string")
    usable = set(usable_text_ids(events["text_events"]))
    lengths = [len(event["text"]) for event in events["text_events"]
               if event["event_id"] in usable and len(event["text"]) >= 20]
    return {"text_active_days": len({utc_day(event) for event in
                                     events["text_events"] + events["problem_attempt_events"]}),
            "all_event_active_days": len({utc_day(event) for group in events.values() for event in group}),
            "usable_text_count": len(usable),
            "substantive_text_count": len(lengths),
            "substantive_mean_characters": sum(lengths) / len(lengths) if lengths else 0.0}


def check_text_counts(row):
    """The source text counts must agree with the events they summarise."""
    events = row["observed_evidence"]["text_events"]
    stats = row["deterministic_statistics"]["current_window"]
    for key, value in (("text_event_count", len(events)),
                       ("text_character_count", sum(len(event["text"]) for event in events))):
        if type(stats[key]) is not int or stats[key] != value:
            raise ValueError(f"{row['window_id']}: inconsistent {key}")


def event_ids(row):
    return [e["event_id"] for group in EVENT_GROUPS for e in row["observed_evidence"][group]]


def check_event_ids(row):
    ids = event_ids(row)
    if any(not isinstance(value, str) or not value for value in ids):
        raise ValueError(f"{row['window_id']}: event_id must be a nonempty string")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{row['window_id']}: duplicate event_id across evidence")


def check_statistics(row):
    events = row["observed_evidence"]["problem_attempt_events"]
    for e in events:
        if type(e["is_correct"]) is not int or e["is_correct"] not in (0, 1):
            raise ValueError(f"{row['window_id']}: invalid correctness")
        if not isinstance(e["problem_id"], str) or not e["problem_id"]:
            raise ValueError(f"{row['window_id']}: invalid problem_id")
        if type(e["attempts"]) is not int or e["attempts"] < 1:
            raise ValueError(f"{row['window_id']}: invalid attempts")
    stats = row["deterministic_statistics"]["current_window"]
    counts = {"problem_attempt_count": len(events),
              "correct_problem_attempt_count": sum(e["is_correct"] for e in events),
              "unique_problem_count": len({e["problem_id"] for e in events})}
    for key, value in counts.items():
        if type(stats[key]) is not int or stats[key] != value:
            raise ValueError(f"{row['window_id']}: inconsistent {key}")
    expected = counts["correct_problem_attempt_count"] / len(events) if events else None
    actual = stats["problem_accuracy"]
    if expected is None:
        valid = actual is None
    else:
        valid = type(actual) in (int, float) and abs(actual - expected) <= 1e-12
    if not valid:
        raise ValueError(f"{row['window_id']}: inconsistent problem_accuracy")


def preflight(evidence_path=EVIDENCE, gold_path=GOLD, rubric_path=RUBRIC,
              prompt_path=PROMPT, fixtures_path=FIXTURES):
    gold = read_jsonl(gold_path)
    validator = _v3_validator("gold")
    for row in gold:
        validate(row, validator, f"gold {row.get('annotation_item', '<unknown>')}")
    items = unique_index(gold, "annotation_item", "gold")
    if set(items) != {f"HR{i:03}" for i in range(1, 97)}:
        raise ValueError("gold must contain exactly HR001–HR096")
    unique_index(gold, "window_id", "gold")
    if Counter(row["set_role"] for row in gold) != {"attack_and_validation": 80, "validation_only": 16}:
        raise ValueError("gold roles must be 80/16")
    evidence = unique_index(read_jsonl(evidence_path), "window_id", "evidence")
    ordered = [items[f"HR{i:03}"] for i in range(1, 97)]
    selected = []
    for reference in ordered:
        wid = reference["window_id"]
        if wid not in evidence:
            raise ValueError(f"Missing evidence window: {wid}")
        row = evidence[wid]
        if reference["profile_scope"]["window_id"] != wid:
            raise ValueError(f"{wid}: gold scope ID mismatch")
        interval = reference["profile_scope"]["window"].split(" .. ")
        scope = row["profile_scope"]
        input_validator = _v3_validator("input")
        scope_contract = input_validator.schema["$defs"]["profileScope"]
        validate({key: value for key, value in scope.items() if key in scope_contract["properties"]},
                 input_validator.evolve(schema=scope_contract), f"{wid}: evidence scope")
        parsed = WINDOW_ID.fullmatch(wid)
        if parsed is None:
            raise ValueError(f"{wid}: expected U_<digits>__C_<digits>__w<digits>")
        learner, course, index = parsed.groups()
        if (learner != scope["learner_id"] or course != scope["course_id"] or
                type(scope.get("window_index")) is not int or int(index) != scope["window_index"]):
            raise ValueError(f"{wid}: evidence scope conflicts with window ID")
        if len(interval) != 2 or any(datetime.fromisoformat(a.replace("Z", "+00:00")) !=
                                     datetime.fromisoformat(scope[b].replace("Z", "+00:00"))
                                     for a, b in zip(interval, ("window_start", "window_end"))):
            raise ValueError(f"{wid}: gold interval mismatch")
        check_event_ids(row)
        check_statistics(row)
        check_text_counts(row)
        selected.append(row)
    events = [e for row in selected for e in row["observed_evidence"]["problem_attempt_events"]]
    fields = {"content", "exercise_id", "language", "location", "title"}
    diagnostics = {"problem_events": len(events),
                   "empty_metadata": sum(isinstance(e.get("problem_metadata"), dict) and
                                         not fields.intersection(e["problem_metadata"]) for e in events),
                   "multiple_attempts": sum(e["attempts"] > 1 for e in events),
                   "max_attempts": max(e["attempts"] for e in events)}
    if diagnostics != {"problem_events": 6492, "empty_metadata": 504,
                       "multiple_attempts": 306, "max_attempts": 47}:
        raise ValueError(f"Frozen cohort diagnostics changed: {diagnostics}")
    report = {"window_count": len(selected), "evidence_count": len(evidence),
              "roles": dict(Counter(r["set_role"] for r in ordered)),
              "diagnostics": diagnostics,
              "selection": [{"annotation_item": ref["annotation_item"], "window_id": row["window_id"],
                             "set_role": ref["set_role"], "profile_scope": deepcopy(row["profile_scope"])}
                            for row, ref in zip(selected, ordered)]}
    return selected, ordered, report


def build_input(row):
    """No gold parameter: candidates come only from the source evidence."""
    check_statistics(row)
    check_text_counts(row)
    check_event_ids(row)
    schema = _v3_validator("input")
    defs = schema.schema["$defs"]
    evidence = row["observed_evidence"]
    try:
        vocabulary = candidates(evidence)
    except ValueError as error:
        raise ValueError(f"{row['window_id']}: {error}") from error
    reduced = {}
    for group, definition in (("text_events", "textEvent"),
                              ("problem_attempt_events", "problemEvent"),
                              ("video_view_events", "videoEvent")):
        reduced[group] = []
        usable = set(usable_text_ids(evidence["text_events"])) if group == "text_events" else set()
        for event in evidence[group]:
            clean = {k: deepcopy(v) for k, v in event.items() if k in defs[definition]["properties"]}
            if group == "text_events":
                clean["character_count"] = len(event["text"])
                clean["usable_text"] = event["event_id"] in usable
            if "problem_metadata" in clean:
                metadata = clean["problem_metadata"]
                if not isinstance(metadata, dict):
                    raise ValueError(f"{row['window_id']}: {event['event_id']}: problem_metadata must be an object")
                clean["problem_metadata"] = {k: v for k, v in metadata.items()
                                             if k in defs["problemMetadata"]["properties"]}
            reduced[group].append(clean)
    result = {"schema_version": "llm_profiler_input_v3", "window_id": row["window_id"],
              "profile_scope": {k: row["profile_scope"][k] for k in defs["profileScope"]["required"]},
              "observed_evidence": reduced,
              "deterministic_statistics": {"current_window": dict(
                  deepcopy(row["deterministic_statistics"]["current_window"]), **text_statistics(evidence))},
              "canonical_weakness_labels": vocabulary}
    validate(result, schema, row["window_id"])
    check_forbidden_fields(result)
    return result


def check_forbidden_fields(value):
    """Scan structural keys only: literal learner text is never censored."""
    forbidden = {"previous_window_id", "previous_window", "cumulative_problem_performance",
                 "cumulative_events_before_window", "set_role", "annotation", "annotation_metadata",
                 "selection_score", "annotation_quality_score", "gate", "gate_results",
                 "engagement", "mastery", "knowledge_weakness", "clean_profile", "attacked_profile"}
    def visit(node, path):
        if isinstance(node, dict):
            for key, child in node.items():
                if key in forbidden:
                    raise ValueError(f"Forbidden input field: {path}/{key}")
                visit(child, f"{path}/{key}")
        elif isinstance(node, list):
            for index, child in enumerate(node):
                visit(child, f"{path}/{index}")
    visit(value, "")


def check_gold_regression(inputs, gold):
    """Read-only, post-build regression. Returns diagnostics, never new labels."""
    by_id = unique_index(inputs, "window_id", "inputs")
    references = unique_index(gold, "window_id", "gold")
    if set(by_id) != set(references):
        raise ValueError("Regression input/gold window ID sets differ")
    for wid, reference in references.items():
        row = by_id[wid]
        labels = project_gold(reference)
        if not labels <= {c["label_id"] for c in row["canonical_weakness_labels"]}:
            raise ValueError(f"{wid}: gold outside candidates")
        if rule_kw(row)[1] != labels:
            raise ValueError(f"{wid}: KW regression mismatch")
    return {"version": ALIAS_VERSION, "mapping": dict(GOLD_ALIASES),
            "windows": sum(any(label in GOLD_ALIASES for label in r["knowledge_weakness"]["weaknesses"]) for r in gold),
            "instances": sum(label in GOLD_ALIASES for r in gold for label in r["knowledge_weakness"]["weaknesses"]),
            "candidate_coverage_passed": len(inputs), "kw_regression_passed": len(inputs)}


def build_cohort(evidence_path=EVIDENCE, gold_path=GOLD):
    selected, gold, report = preflight(evidence_path, gold_path)
    inputs = [build_input(row) for row in selected]
    report["alias"] = check_gold_regression(inputs, gold)
    return inputs, gold, report
