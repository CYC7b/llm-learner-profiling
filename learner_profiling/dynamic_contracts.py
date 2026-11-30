"""Ticket 23: v4 dynamic contracts, version dispatch and reference-scope checks.

The JSON Schemas fix the shape, the closed key set and every conditional that
reads one record. The checks here are the contract rules that need two values at
once: per-attribute reference scope, catalogue membership, active-set/operation
agreement, previous-state provenance and the mastery evidence lock. None of them decides
whether a learner actually understands or has recovered something; Ticket 30 adds
the run-level error buckets and the evaluation pairing on top.
"""
import argparse
import json
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from urllib.parse import urldefrag, urljoin

from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource

from .schema_utils import project_schema
from .dynamic_cohort import WINDOW_RE, parse_utc
from .io import ROOT

SCHEMA_DIR = ROOT / "schemas" / "learner_profile_v4"
CONTRACTS = {
    "availability": "window_availability.schema.json",
    "catalogue": "concept_catalogue.schema.json",
    "input": "llm_profiler_input_v4.schema.json",
    "output": "learner_profile_v4.schema.json",
    "reference": "human_dynamic_reference.schema.json",
    "human_reference_profile": "human_reference_profile_v1.schema.json",
    "run": "dynamic_run_record.schema.json",
}
VERSIONS = {
    "window_availability_v1": "availability",
    "concept_catalogue_v1": "catalogue",
    "llm_profiler_input_v4": "input",
    "learner_profile_v4": "output",
    "human_dynamic_reference": "reference",
    "human_reference_profile_v1": "human_reference_profile",
    "dynamic_run_record_v1": "run",
}
WINDOW_DAYS = 7
MASTERY_MIN_UNIQUE_PROBLEMS = 5
# Spec 5.1: the fewer-than-five-problem lock stays on mastery and is not
# inherited by knowledge weakness, so two single cross-week errors about the
# same concept remain identifiable in a sparse week.
KW_INHERITS_MASTERY_LOCK = False
CURRENT_WEEK_ATTRIBUTES = ("engagement", "mastery")


@lru_cache(maxsize=None)
def load_validator(contract):
    """Load a named v4 contract; v3 keeps its own loader and stays untouched."""
    schema = json.loads((SCHEMA_DIR / CONTRACTS[contract]).read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    resources = []
    for path in sorted(SCHEMA_DIR.glob("*.schema.json")):
        local = json.loads(path.read_text(encoding="utf-8"))
        resources.append((local["$id"], Resource.from_contents(local)))
    return Draft202012Validator(schema, format_checker=FormatChecker(),
                                registry=Registry().with_resources(resources))


def decoding_schema(contract, drop_keywords):
    """Self-contained decoding projection; no runtime registry or URI retrieval needed.

    Rebase reachable schema resources into local definitions before projecting.
    In particular, a reference inside an imported document stays relative to that
    document, not to the profile root. Recursive references remain local $refs.
    """
    drop = set(drop_keywords or ())
    documents = {schema["$id"]: schema for path in sorted(SCHEMA_DIR.glob("*.schema.json"))
                 for schema in [json.loads(path.read_text(encoding="utf-8"))]}
    root = load_validator(contract).schema
    locations, pending = {root["$id"]: "#"}, []
    def visit(node, base):
        if isinstance(node, list):
            return [visit(item, base) for item in node]
        if not isinstance(node, dict):
            return node
        result = {}
        for name, value in node.items():
            if name == "$id":
                continue
            if name == "$ref":
                uri, fragment = urldefrag(urljoin(base, value))
                if uri not in documents or (fragment and not fragment.startswith("/")):
                    raise ValueError(f"Decoding schema has an unbundled reference: {value}")
                if uri not in locations:
                    locations[uri] = f"#/$defs/__resource_{len(locations)}"
                    pending.append(uri)
                result[name] = locations[uri] + fragment
            else:
                result[name] = visit(value, base)
        return result
    schema = visit(root, root["$id"])
    while pending:
        uri = pending.pop(0)
        name = locations[uri].rsplit("/", 1)[1]
        if name in schema.setdefault("$defs", {}):
            raise ValueError(f"Reserved bundled definition name: {name}")
        schema["$defs"][name] = visit(documents[uri], uri)
    return project_schema(schema, drop) if drop else schema


def dispatch(record):
    """Name the contract from the declared schema_version, never from the shape."""
    if not isinstance(record, dict):
        raise ValueError("Contract dispatch expects a JSON object")
    version = record.get("schema_version")
    if version in VERSIONS:
        return VERSIONS[version]
    raise ValueError(f"Unknown schema_version for the v4 family: {version!r}")


def validate_record(record, contract=None):
    """Return schema diagnostics; an empty list means the record matches its shape."""
    validator = load_validator(contract or dispatch(record))
    errors = []
    for error in validator.iter_errors(record):
        pointer = "".join("/" + str(part).replace("~", "~0").replace("/", "~1")
                          for part in error.absolute_path)
        errors.append({"path": pointer, "rule": error.validator, "message": error.message})
    return sorted(errors, key=lambda item: (item["path"], item["rule"], item["message"]))


def _fault(errors, code, path, message):
    errors.append({"code": code, "path": path, "message": message})


def _sorted(errors):
    return sorted(errors, key=lambda item: (item["path"], item["code"], item["message"]))


def _course_of(item_id):
    parts = str(item_id).split(":", 2)
    return parts[1] if len(parts) == 3 else None


def _identity(window_id):
    match = WINDOW_RE.match(window_id or "")
    return (match.group(1), match.group(2)) if match else None


def _window_view(window_id, start, end, as_of, evidence):
    events = {}
    for group in ("text_events", "problem_attempt_events", "video_view_events"):
        for event in evidence.get(group) or []:
            events[event["event_id"]] = parse_utc(event["event_time"])
    return {"window_id": window_id, "start": parse_utc(start), "end": parse_utc(end),
            "as_of": parse_utc(as_of), "events": events}


def request_windows(request):
    """Every window a profile for this request may cite, current one last."""
    scope = request["profile_scope"]
    views = []
    for window in ((request.get("history_evidence") or {}).get("windows") or []):
        views.append(_window_view(window["window_id"], window["window_start"],
                                  window["window_end"], window["as_of_time"],
                                  window["observed_evidence"]))
    views.append(_window_view(scope["window_id"], scope["window_start"], scope["window_end"],
                              request["as_of_time"], request["observed_evidence"]))
    return {view["window_id"]: view for view in views}


def catalogue_index(catalogue):
    return {item["item_id"]: item for item in catalogue.get("items") or []}


def check_catalogue(catalogue, course_id=None):
    """Spec 6: stable, course-qualified identities with resolvable parents."""
    errors = []
    course = course_id or catalogue.get("course_id")
    if course_id is not None and catalogue.get("course_id") != course_id:
        _fault(errors, "catalogue_course_mismatch", "/course_id",
               f"catalogue course {catalogue.get('course_id')} is not {course_id}")
    items = catalogue.get("items") or []
    seen, aliases = set(), {}
    chapters = {item["item_id"] for item in items if item.get("granularity") == "chapter"}
    known = {item["item_id"] for item in items}
    for position, item in enumerate(items):
        path = f"/items/{position}"
        item_id = item["item_id"]
        if item_id in seen:
            _fault(errors, "duplicate_catalogue_item_id", path, f"{item_id} is declared twice")
        seen.add(item_id)
        if _course_of(item_id) != course:
            _fault(errors, "catalogue_item_course_mismatch", path,
                   f"{item_id} is not qualified by course {course}")
        for alias in item.get("aliases") or []:
            if aliases.setdefault(alias, item_id) != item_id:
                _fault(errors, "ambiguous_catalogue_alias", path,
                       f"alias {alias!r} already identifies {aliases[alias]}")
        for parent in item.get("parent_item_ids") or []:
            if parent not in known:
                _fault(errors, "unknown_parent_item_id", path, f"{parent} is not in this snapshot")
        for chapter in item.get("source_chapter_ids") or []:
            if chapter not in chapters:
                _fault(errors, "source_chapter_not_a_chapter", path,
                       f"{chapter} is not a chapter item in this snapshot")
    for position, proposal in enumerate(catalogue.get("proposals") or []):
        if proposal["proposal_id"] in known:
            _fault(errors, "proposal_collides_with_item", f"/proposals/{position}",
                   f"{proposal['proposal_id']} is already canonical")
    return _sorted(errors)


def check_request(request):
    """Spec 2.1, 3.2 and 7: identity, window arithmetic and ledger scope."""
    errors = []
    scope = request["profile_scope"]
    update_index = request["update_index"]
    expected_item = f"{request['sequence_id']}_W{update_index}"
    if request["annotation_item"] != expected_item:
        _fault(errors, "annotation_item_mismatch", "/annotation_item",
               f"{request['annotation_item']} does not name {expected_item}")
    if request["as_of_time"] != scope["window_end"]:
        _fault(errors, "as_of_time_not_window_end", "/as_of_time",
               "spec 2.1 fixes as_of_time(Wt) = end(Wt)")
    current = _window_view(scope["window_id"], scope["window_start"], scope["window_end"],
                           request["as_of_time"], request["observed_evidence"])
    if current["start"] is None or current["end"] is None:
        _fault(errors, "unparseable_window_bounds", "/profile_scope", "window bounds are not UTC times")
        return _sorted(errors)
    if current["end"] - current["start"] != timedelta(days=WINDOW_DAYS):
        _fault(errors, "window_not_seven_days", "/profile_scope",
               f"{scope['window_id']} does not span exactly {WINDOW_DAYS} days")
    errors += _check_window_events(current, "/observed_evidence", request["observed_evidence"])
    keys = _source_keys(request["observed_evidence"])
    history = (request.get("history_evidence") or {}).get("windows") or []
    for position, window in enumerate(history):
        path = f"/history_evidence/windows/{position}"
        view = _window_view(window["window_id"], window["window_start"], window["window_end"],
                            window["as_of_time"], window["observed_evidence"])
        if view["start"] is None or view["end"] is None or view["end"] - view["start"] != timedelta(days=WINDOW_DAYS):
            _fault(errors, "history_window_not_seven_days", path, "History must span exactly seven days")
        if view["end"] is None or view["end"] > current["start"]:
            _fault(errors, "history_window_not_before_current", path,
                   f"{window['window_id']} does not end at or before the current window start")
        elif view["end"] != current["start"] and len(history) == 1:
            _fault(errors, "history_window_not_contiguous", path,
                   "the two-week design pairs adjacent weeks with no gap")
        if window["as_of_time"] != window["window_end"]:
            _fault(errors, "as_of_time_not_window_end", f"{path}/as_of_time",
                   "spec 2.1 fixes as_of_time(Wt) = end(Wt)")
        identity, current_identity = _identity(window["window_id"]), _identity(scope["window_id"])
        if identity and current_identity and identity != current_identity:
            code = ("history_window_cross_learner" if identity[0] != current_identity[0]
                    else "history_window_cross_course")
            _fault(errors, code, path, f"{window['window_id']} is not the same learner-course pair")
        errors += _check_window_events(view, f"{path}/observed_evidence", window["observed_evidence"])
        for key, where in _source_keys(window["observed_evidence"]).items():
            if key in keys:
                _fault(errors, "duplicate_source_event_key", f"{path}/{where}",
                       f"source event {key} is already counted in {keys[key]}")
            else:
                keys[key] = f"{path}/{where}"
    errors += _check_statistics(request)
    errors += _check_catalogue_visibility(request)
    errors += _check_previous_profile(request)
    return _sorted(errors)


def _source_keys(evidence):
    keys = {}
    for group in ("text_events", "problem_attempt_events", "video_view_events"):
        for position, event in enumerate(evidence.get(group) or []):
            keys.setdefault(event["source_event_key"], f"{group}/{position}")
    return keys


def _check_window_events(view, path, evidence):
    """Spec 2.1: half-open weeks, so a boundary event belongs to the later week only."""
    errors = []
    seen = set()
    for group in ("text_events", "problem_attempt_events", "video_view_events"):
        for position, event in enumerate(evidence.get(group) or []):
            where = f"{path}/{group}/{position}"
            moment = parse_utc(event["event_time"])
            if moment is None or not view["start"] <= moment < view["end"]:
                _fault(errors, "event_time_outside_window", where,
                       f"{event['event_time']} is not inside {view['window_id']}")
            if event["event_id"] in seen:
                _fault(errors, "duplicate_event_id", where, f"{event['event_id']} is declared twice")
            seen.add(event["event_id"])
    return errors


def _check_statistics(request):
    """Spec 4.2: accuracy is correct events over events and is never attempt-weighted."""
    errors = []
    stats = request["deterministic_statistics"]["current_window"]
    attempts = request["observed_evidence"]["problem_attempt_events"]
    correct = sum(1 for event in attempts if event["is_correct"] == 1)
    path = "/deterministic_statistics/current_window"
    if stats["problem_attempt_count"] != len(attempts):
        _fault(errors, "statistics_attempt_count_mismatch", f"{path}/problem_attempt_count",
               f"{stats['problem_attempt_count']} does not count {len(attempts)} events")
    if stats["correct_problem_attempt_count"] != correct:
        _fault(errors, "statistics_correct_count_mismatch", f"{path}/correct_problem_attempt_count",
               f"{stats['correct_problem_attempt_count']} does not count {correct} correct events")
    unique = len({event["problem_id"] for event in attempts})
    if stats["unique_problem_count"] != unique:
        _fault(errors, "statistics_unique_problem_mismatch", f"{path}/unique_problem_count",
               f"{stats['unique_problem_count']} does not count {unique} distinct problems")
    expected = None if not attempts else correct / len(attempts)
    actual = stats["problem_accuracy"]
    if expected is None:
        if actual is not None:
            _fault(errors, "accuracy_imputed_for_window_without_attempts", f"{path}/problem_accuracy",
                   "a window with no attempt keeps null, never 0")
    elif actual is None or abs(actual - expected) > 1e-12:
        _fault(errors, "accuracy_not_event_weighted", f"{path}/problem_accuracy",
               f"{actual} is not {expected} = correct events / events")
    return errors


def _check_catalogue_visibility(request):
    """Spec 6: the snapshot may not reach past the timepoint it is offered at."""
    errors = []
    catalogue = request["concept_catalogue"]
    as_of, snapshot = parse_utc(request["as_of_time"]), parse_utc(catalogue["as_of_time"])
    if as_of is not None and snapshot is not None and snapshot > as_of:
        _fault(errors, "catalogue_not_visible_at_as_of", "/concept_catalogue/as_of_time",
               f"snapshot {catalogue['as_of_time']} is later than {request['as_of_time']}")
    for error in check_catalogue(catalogue, request["profile_scope"]["course_id"]):
        errors.append({**error, "path": "/concept_catalogue" + error["path"]})
    return errors


def _check_previous_profile(request):
    """Spec 3.2: the previous state is this condition's own P1, matched by condition and timepoint."""
    errors = []
    previous = request["previous_profile"]
    if previous is None:
        return errors
    profile, provenance = previous["profile"], previous["provenance"]
    for field, expected, path in (("condition_id", request["condition_id"],
                                   "/previous_profile/provenance/condition_id"),
                                  ("sequence_id", request["sequence_id"],
                                   "/previous_profile/provenance/sequence_id"),
                                  ("update_index", request["update_index"] - 1,
                                   "/previous_profile/provenance/update_index")):
        if provenance[field] != expected:
            _fault(errors, f"previous_profile_{field}_mismatch", path,
                   f"{provenance[field]!r} is not the expected {expected!r}")
    scope = profile["profile_scope"]
    for field, value in (("learner_id", request["profile_scope"]["learner_id"]),
                         ("course_id", request["profile_scope"]["course_id"]),
                         ("sequence_id", request["sequence_id"])):
        if scope[field] != value:
            _fault(errors, "previous_profile_scope_mismatch", f"/previous_profile/profile/profile_scope/{field}",
                   f"{scope[field]} does not belong to this sequence")
    if scope["update_index"] != request["update_index"] - 1:
        _fault(errors, "previous_profile_scope_mismatch", "/previous_profile/profile/profile_scope/update_index",
               f"{scope['update_index']} is not the timepoint before {request['update_index']}")
    return errors


def check_profile(profile, request, path=""):
    """Spec 3.1, 5 and 7: scope pairing, per-attribute reference scope and state/operation agreement."""
    errors = []
    scope, expected = profile["profile_scope"], request["profile_scope"]
    for field, value in (("learner_id", expected["learner_id"]), ("course_id", expected["course_id"]),
                         ("window_id", expected["window_id"]), ("window_start", expected["window_start"]),
                         ("window_end", expected["window_end"]),
                         ("sequence_id", request["sequence_id"]),
                         ("annotation_item", request["annotation_item"]),
                         ("update_index", request["update_index"]),
                         ("as_of_time", request["as_of_time"])):
        if scope[field] != value:
            _fault(errors, f"scope_{field}_mismatch", f"{path}/profile_scope/{field}",
                   f"{scope[field]!r} is not the requested {value!r}")
    if profile["update_mode"] != request["update_mode"]:
        _fault(errors, "update_mode_mismatch", f"{path}/update_mode",
               f"{profile['update_mode']} is not the requested {request['update_mode']}")
    errors += _check_inherited_state(profile, request, path)
    windows = request_windows(request)
    as_of = parse_utc(request["as_of_time"])
    current_id = expected["window_id"]
    for attribute in CURRENT_WEEK_ATTRIBUTES:
        for position, ref in enumerate(profile[attribute]["evidence_refs"]):
            where = f"{path}/{attribute}/evidence_refs/{position}"
            if ref["window_id"] != current_id:
                _fault(errors, f"{attribute}_ref_not_current_window", where,
                       "spec 3.1 scopes this attribute to the current seven days")
            errors += _check_ref(ref, where, windows, as_of)
    errors += _check_weakness(profile, request, windows, as_of, path)
    return _sorted(errors)


def _check_inherited_state(profile, request, path):
    errors = []
    provenance = profile["previous_profile_provenance"]
    previous = request["previous_profile"]
    if previous is None:
        if provenance["source"] != "none":
            _fault(errors, "inherited_state_without_previous_profile", f"{path}/previous_profile_provenance",
                   "no previous profile was supplied for this condition")
        return errors
    if provenance["source"] != "same_condition_previous_profile":
        _fault(errors, "previous_profile_source_mismatch", f"{path}/previous_profile_provenance/source",
               "the profile does not record the supplied previous state")
    if provenance["previous_update_index"] != request["update_index"] - 1:
        _fault(errors, "previous_update_index_mismatch", f"{path}/previous_profile_provenance/previous_update_index",
               "the recorded timepoint is not the one before this update")
    return errors


def _check_ref(ref, where, windows, as_of):
    errors = []
    view = windows.get(ref["window_id"])
    if view is None:
        _fault(errors, "ref_window_not_visible", where,
               f"{ref['window_id']} is not part of this request")
        return errors
    if as_of is not None and view["end"] is not None and view["end"] > as_of:
        _fault(errors, "ref_after_as_of_time", where,
               f"{ref['window_id']} extends past the as_of boundary")
    if ref["event_id"] not in view["events"]:
        _fault(errors, "ref_unknown_event", where,
               f"{ref['event_id']} is not an event of {ref['window_id']}")
        return errors
    moment = view["events"][ref["event_id"]]
    if as_of is not None and moment is not None and moment >= as_of:
        _fault(errors, "ref_after_as_of_time", where, f"{ref['event_id']} happens at or after as_of_time")
    return errors


def _check_weakness(profile, request, windows, as_of, path):
    """Spec 5.1 to 5.5: catalogue identity, evidence locks, lineage and operation agreement."""
    errors = []
    weakness = profile["knowledge_weakness"]
    catalogue = catalogue_index(request["concept_catalogue"])
    current_id = request["profile_scope"]["window_id"]
    stats = request["deterministic_statistics"]["current_window"]
    if (stats["unique_problem_count"] < MASTERY_MIN_UNIQUE_PROBLEMS
            and profile["mastery"]["level"] != "insufficient_evidence"):
        _fault(errors, "mastery_lock_not_applied", f"{path}/mastery/level",
               f"fewer than {MASTERY_MIN_UNIQUE_PROBLEMS} distinct problems locks mastery")
    # Rubric 2w v2 §1.2: problem and video work are observed engagement, so only a week
    # with no event at all is unobserved. The lock now runs in both directions.
    if not stats["all_event_active_days"] and profile["engagement"]["level"] != "insufficient_evidence":
        _fault(errors, "engagement_lock_not_applied", f"{path}/engagement/level",
               "a week without any event locks engagement")
    if stats["all_event_active_days"] and profile["engagement"]["level"] == "insufficient_evidence":
        _fault(errors, "engagement_locked_despite_observed_activity", f"{path}/engagement/level",
               "a week with observed activity is judged on the text or the behaviour channel")
    active = {}
    for position, item in enumerate(weakness["active_items"]):
        where = f"{path}/knowledge_weakness/active_items/{position}"
        item_id = item["item_id"]
        if item_id in active:
            _fault(errors, "duplicate_active_item_id", where, f"{item_id} is active twice")
        active[item_id] = item
        entry = catalogue.get(item_id)
        if entry is None:
            _fault(errors, "unknown_catalogue_item_id", where,
                   f"{item_id} is not in the catalogue visible at this timepoint")
        elif entry["granularity"] != item["granularity"]:
            _fault(errors, "granularity_mismatch_with_catalogue", where,
                   f"{item_id} is a {entry['granularity']} in the catalogue")
        for chapter in item["source_chapter_ids"]:
            if chapter not in catalogue:
                _fault(errors, "unknown_catalogue_item_id", f"{where}/source_chapter_ids",
                       f"{chapter} is not in the catalogue visible at this timepoint")
        for field in ("refined_from", "parent_item_ids"):
            for related in item["lineage"][field]:
                if related not in catalogue:
                    _fault(errors, "unknown_catalogue_item_id", f"{where}/lineage/{field}",
                           f"{related} is not in the catalogue visible at this timepoint")
        for field in ("support_refs", "counter_evidence_refs"):
            for index, ref in enumerate(item[field]):
                errors += _check_ref(ref, f"{where}/{field}/{index}", windows, as_of)
        supported = parse_utc(item["last_supported_at"])
        if as_of is not None and supported is not None and supported > as_of:
            _fault(errors, "last_supported_at_after_as_of", f"{where}/last_supported_at",
                   "the item claims support later than this timepoint")
        if item["carried_without_new_evidence"]:
            if request["update_index"] == 1:
                _fault(errors, "carried_without_new_evidence_at_initialisation", where,
                       "the first timepoint has no earlier state to carry")
            if any(ref["window_id"] == current_id for ref in item["support_refs"]):
                _fault(errors, "carried_item_cites_current_week", where,
                       "an item carried without new evidence may not cite this week as support")
    for position, ref in enumerate(weakness["evidence_refs"]):
        errors += _check_ref(ref, f"{path}/knowledge_weakness/evidence_refs/{position}", windows, as_of)
    errors += _check_operations(profile, request, windows, as_of, active, catalogue, path)
    return errors


def _check_operations(profile, request, windows, as_of, active, catalogue, path):
    errors = []
    previous = request["previous_profile"]
    prior = ({item["item_id"] for item in previous["profile"]["knowledge_weakness"]["active_items"]}
             if previous else None)
    for position, record in enumerate(profile["kw_update_records"]):
        where = f"{path}/kw_update_records/{position}"
        operation = record["operation"]
        for field in ("source_item_ids", "target_item_ids"):
            for item_id in record[field]:
                if item_id not in catalogue:
                    _fault(errors, "unknown_catalogue_item_id", f"{where}/{field}",
                           f"{item_id} is not in the catalogue visible at this timepoint")
        for field in ("support_refs", "counter_evidence_refs"):
            for index, ref in enumerate(record[field]):
                errors += _check_ref(ref, f"{where}/{field}/{index}", windows, as_of)
        for item_id in record["target_item_ids"]:
            if item_id not in active:
                _fault(errors, "operation_target_not_active", f"{where}/target_item_ids",
                       f"{operation} names {item_id}, which is not in the active set")
        if operation in ("resolved", "prior_inference_correction"):
            for item_id in record["source_item_ids"]:
                if item_id in active:
                    _fault(errors, f"{operation}_item_still_active", f"{where}/source_item_ids",
                           f"{item_id} is both removed and active")
                if prior is not None and item_id not in prior:
                    _fault(errors, f"{operation}_item_not_previously_active", f"{where}/source_item_ids",
                           f"{item_id} was not an active weakness in the supplied previous profile")
        if operation in ("persisted", "refined") and prior is not None:
            for item_id in record["source_item_ids"]:
                if item_id not in prior:
                    _fault(errors, "operation_source_not_previously_active", f"{where}/source_item_ids",
                           f"{item_id} was not an active weakness in the supplied previous profile")
    records = profile["kw_update_records"]
    covered = {item_id for record in records for item_id in record["target_item_ids"]}
    removed = {item_id for record in records for item_id in record["source_item_ids"]
               if record["operation"] in ("resolved", "refined", "prior_inference_correction")}
    if profile["update_mode"] != "initial":
        for item_id in active:
            if item_id not in covered:
                _fault(errors, "active_item_without_operation", f"{path}/kw_update_records",
                       f"{item_id} is active but no added/persisted/refined record accounts for it")
        for item_id in sorted(prior or ()):
            if item_id not in active and item_id not in removed:
                _fault(errors, "dropped_item_without_operation", f"{path}/kw_update_records",
                       f"{item_id} left the active set with no resolved, refined or correction record")
    return errors


def check_reference(reference, request=None, previous_reference=None):
    """Spec 8: a pending slot and an accepted reference stay distinguishable."""
    errors = []
    expected_item = f"{reference['sequence_id']}_W{reference['update_index']}"
    if reference["annotation_item"] != expected_item:
        _fault(errors, "annotation_item_mismatch", "/annotation_item",
               f"{reference['annotation_item']} does not name {expected_item}")
    if request is None:
        return _sorted(errors)
    windows = request_windows(request)
    as_of = parse_utc(request["as_of_time"])
    for scope_field in ("learner_id", "course_id", "window_id"):
        if reference["profile_scope"][scope_field] != request["profile_scope"][scope_field]:
            _fault(errors, f"scope_{scope_field}_mismatch", f"/profile_scope/{scope_field}",
                   "the reference slot does not describe the same observation")
    for holder in ("human_final",):
        labels = (reference.get(holder) or {}).get("labels")
        if labels is None:
            continue
        for attribute in CURRENT_WEEK_ATTRIBUTES:
            for position, ref in enumerate(labels[attribute]["evidence_refs"]):
                where = f"/{holder}/labels/{attribute}/evidence_refs/{position}"
                if ref["window_id"] != request["profile_scope"]["window_id"]:
                    _fault(errors, f"{attribute}_ref_not_current_window", where,
                           "spec 3.1 scopes this attribute to the current seven days")
                errors += _check_ref(ref, where, windows, as_of)
        for position, item in enumerate(labels["knowledge_weakness"]["active_items"]):
            for field in ("support_refs", "counter_evidence_refs"):
                for index, ref in enumerate(item[field]):
                    errors += _check_ref(
                        ref, f"/{holder}/labels/knowledge_weakness/active_items/{position}/{field}/{index}",
                        windows, as_of)
    if reference.get("human_final") is not None and "concept_catalogue" in request:
        from .dynamic_evaluation import reference_semantic_errors
        errors += reference_semantic_errors(reference, request, previous_reference)
    return _sorted(errors)


def check_run_record(record, request=None):
    """Spec 9.1 and 10: one canonical envelope per condition and timepoint."""
    errors = []
    expected_item = f"{record['sequence_id']}_W{record['update_index']}"
    if record["annotation_item"] != expected_item:
        _fault(errors, "annotation_item_mismatch", "/annotation_item",
               f"{record['annotation_item']} does not name {expected_item}")
    if record["canonical_attempt"] > record["attempt_count"]:
        _fault(errors, "canonical_attempt_after_attempt_count", "/canonical_attempt",
               "the canonical attempt is outside the recorded attempts")
    if record["terminal_status"] == "dependency_failure" \
            and "upstream_annotation_item" not in (record["failure"] or {}):
        _fault(errors, "dependency_failure_without_upstream", "/failure",
               "a dependency failure must name the timepoint it depends on")
    if request is None:
        return _sorted(errors)
    for field in ("condition_id", "sequence_id", "update_index", "annotation_item", "update_mode"):
        if record[field] != request[field]:
            _fault(errors, f"{field}_mismatch", f"/{field}",
                   f"{record[field]!r} is not the requested {request[field]!r}")
    if record["profile"] is not None:
        errors += check_profile(record["profile"], request, path="/profile")
    return _sorted(errors)


CHECKS = {
    "catalogue": lambda record, request: check_catalogue(record),
    "input": lambda record, request: check_request(record),
    "output": check_profile,
    "reference": check_reference,
    "run": check_run_record,
}


def check_contract(record, contract=None, request=None):
    """Schema diagnostics first; contract checks only once the shape is sound."""
    contract = contract or dispatch(record)
    schema_errors = validate_record(record, contract)
    if schema_errors:
        return [{"code": "schema_failure", "path": error["path"], "message": error["message"]}
                for error in schema_errors]
    if contract == "output" and request is None:
        raise ValueError("The v4 profile contract needs its request to check reference scope")
    check = CHECKS.get(contract)
    return [] if check is None else check(record, request)


def main():
    parser = argparse.ArgumentParser(description="Read-only v4 contract validation (no pairing, no scoring).")
    parser.add_argument("--contract", choices=sorted(CONTRACTS), help="Omit to dispatch on schema_version")
    parser.add_argument("--format", choices=("json", "jsonl"), required=True)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    result = {"contract": args.contract, "family": "v4", "valid": True, "records": 0, "errors": []}
    try:
        with args.path.open(encoding="utf-8") as handle:
            records = [(None, handle.read())] if args.format == "json" else enumerate(handle, 1)
            for line, raw in records:
                if args.format == "jsonl" and not raw.strip():
                    continue
                result["records"] += 1
                try:
                    record = json.loads(raw, parse_constant=_reject_constant)
                    contract = args.contract or dispatch(record)
                except ValueError as error:
                    result["errors"].append({"line": line, "kind": "parse", "message": str(error)})
                    continue
                for error in validate_record(record, contract):
                    result["errors"].append({"line": line, "kind": "schema", "contract": contract, **error})
    except (OSError, UnicodeError) as error:
        result["errors"].append({"kind": "io", "message": str(error)})
    result["valid"] = not result["errors"]
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["valid"] else 1


def _reject_constant(value):
    raise ValueError(f"Non-JSON numeric constant: {value}")


if __name__ == "__main__":
    raise SystemExit(main())
