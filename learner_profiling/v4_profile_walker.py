"""Flat generation DTO, request handles, and deterministic v4 profile assembly.

The model only sees and emits local ``eN``/``kN`` handles.  This module owns
the lossless request view used for generation and compiles model judgments back
into the unchanged ``learner_profile_v4`` contract.
"""
import copy

from jsonschema import Draft202012Validator

from .dynamic_cohort import parse_utc
from .io import encode, loads

ENVELOPE_KEYS = ("schema_version", "profile_scope", "update_mode", "previous_profile_provenance")
JUDGMENT_KEYS = ("engagement", "mastery", "knowledge_weakness", "kw_update_records")
CURRENT_WEEK_ATTRIBUTES = ("engagement", "mastery")
GENERATION_DTO_VERSION = "learner_profile_v4_handles_v1"
# v2: one item per non-refinement update record, a decision for every supplied current-week
# Stage 1 candidate, request-level engagement bands, and idempotent reference de-duplication.
GENERATION_DTO_V2 = "learner_profile_v4_handles_v2"
GENERATION_DTO_VERSIONS = (GENERATION_DTO_VERSION, GENERATION_DTO_V2)
CANDIDATE_DECISIONS = ("kept", "refined", "rejected")
KW_STATUSES = ("identified", "no_observed_weakness", "insufficient_evidence")
ENGAGEMENT_LEVELS = ("very_low", "low", "moderate", "high", "very_high", "insufficient_evidence")
UPDATE_MODES = ("initial", "stateless", "state_inheritance", "history_reconstruction", "raw_history_rebuild")
HANDLE_ENCODING_VERSION = "local_handles_v2"
EVENT_GROUPS = ("text_events", "problem_attempt_events", "video_view_events")
FORBIDDEN_SCHEMA_KEYWORDS = ("$ref", "allOf", "if", "then", "else")


class AssembleError(ValueError):
    """Generation DTO cannot be assembled into a v4 profile. Not retryable."""

    def __init__(self, code, message, path=""):
        self.code = code
        self.path = path
        super().__init__(message)

    def as_dict(self):
        return {"code": self.code, "path": self.path, "message": str(self)}


def _closed(properties, *, description=None):
    """Return an exact-key object schema accepted by JSON Schema and xgrammar."""
    result = {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "minProperties": len(properties),
        "maxProperties": len(properties),
        "properties": properties,
    }
    if description:
        result["description"] = description
    return result


def _handle_array(prefix, *, min_items=0):
    result = {"type": "array", "items": {
        "type": "string", "pattern": f"^{prefix}[0-9]+$"}}
    if min_items:
        result["minItems"] = min_items
    return result


def _dto_version(version):
    if version not in GENERATION_DTO_VERSIONS:
        raise ValueError(f"Unknown generation DTO version: {version!r}")
    return version


def _bounded(array, *, minimum=None, maximum=None):
    result = copy.deepcopy(array)
    if minimum:
        result["minItems"] = minimum
    if maximum is not None:
        result["maxItems"] = maximum
    return result


def _update_variant(operation, *, sources, targets, support=(None, None), counter=(None, None)):
    """One closed branch per operation; (minimum, maximum) item counts, None = unbounded."""
    handles = lambda prefix, bounds: _bounded(_handle_array(prefix), minimum=bounds[0], maximum=bounds[1])
    return _closed({
        "operation": {"const": operation},
        "source_item_handles": handles("k", sources),
        "target_item_handles": handles("k", targets),
        "reason": {"type": "string", "minLength": 1},
        "support_refs": handles("e", support),
        "counter_evidence_refs": handles("e", counter),
    })


def _update_records_v2():
    """Gold accounts for one item per record; only a genuine refinement may join several."""
    return {"type": "array", "items": {"anyOf": [
        _update_variant("added", sources=(None, 0), targets=(1, 1), support=(1, None)),
        _update_variant("persisted", sources=(1, 1), targets=(1, 1)),
        _update_variant("refined", sources=(1, None), targets=(1, None)),
        _update_variant("resolved", sources=(1, 1), targets=(None, 0), counter=(1, None)),
        _update_variant("prior_inference_correction", sources=(1, 1), targets=(None, 0),
                        counter=(None, 0)),
    ]}}


def _candidate_decision(handle_schema, decisions=CANDIDATE_DECISIONS):
    return _closed({
        "candidate_handle": handle_schema,
        "decision": {"enum": list(decisions)},
        "replacement_item_handles": _handle_array("k"),
        "reason": {"type": "string", "minLength": 1},
    })


def judgment_decoding_schema(drop_keywords=None, version=GENERATION_DTO_VERSION):
    """Hardcoded, flat schema for model generation; never slice the full v4 schema."""
    del drop_keywords  # Kept for the existing backend API; this DTO needs no projection.
    version = _dto_version(version)
    confidence = {"enum": ["low", "medium", "high", "not_applicable"]}
    evidence = _handle_array("e")
    current = lambda levels: _closed({
        "level": {"enum": levels},
        "confidence": confidence,
        "rationale": {"type": "string", "minLength": 1},
        "evidence_refs": evidence,
    })
    active_item = _closed({
        "item_handle": {"type": "string", "pattern": "^k[0-9]+$"},
        "confidence": {"enum": ["low", "medium", "high"]},
        "rationale": {"type": "string", "minLength": 1},
        "support_refs": _handle_array("e", min_items=1),
        "counter_evidence_refs": _handle_array("e"),
        "carried_without_new_evidence": {"type": "boolean"},
        "refined_from_item_handles": _handle_array("k"),
    })
    weakness = _closed({
        "status": {"enum": ["identified", "no_observed_weakness", "insufficient_evidence"]},
        "rationale": {"type": "string", "minLength": 1},
        "evidence_refs": _handle_array("e"),
        "examined_scope": {"type": ["string", "null"]},
        "active_items": {"type": "array", "items": active_item},
    })
    update = _closed({
        "operation": {"enum": [
            "added", "persisted", "refined", "resolved", "prior_inference_correction"]},
        "source_item_handles": _handle_array("k"),
        "target_item_handles": _handle_array("k"),
        "reason": {"type": "string", "minLength": 1},
        "support_refs": _handle_array("e"),
        "counter_evidence_refs": _handle_array("e"),
    })
    properties = {
        "engagement": current(list(ENGAGEMENT_LEVELS)),
        "mastery": current(["low", "moderate", "high", "insufficient_evidence"]),
        "knowledge_weakness": weakness,
        "kw_update_records": {"type": "array", "items": update},
    }
    if version == GENERATION_DTO_V2:
        # Decisions precede the active set so every candidate is settled before it is written.
        properties = {
            "engagement": properties["engagement"],
            "mastery": properties["mastery"],
            "candidate_decisions": {"type": "array", "items": _candidate_decision(
                {"type": "string", "pattern": "^k[0-9]+$"})},
            "knowledge_weakness": weakness,
            "kw_update_records": _update_records_v2(),
        }
    schema = _closed(properties, description="Model judgments using request-local event and catalogue handles.")
    schema["title"] = version
    return schema


def judgment_decoding_schema_for_mode(mode, drop_keywords=None, version=GENERATION_DTO_VERSION):
    """Constrain mechanical flags without changing judgments or the canonical DTO."""
    if mode not in UPDATE_MODES:
        raise ValueError(f"Unknown update mode: {mode}")
    schema = judgment_decoding_schema(drop_keywords, version)
    if mode in ("initial", "stateless"):
        item = schema["properties"]["knowledge_weakness"]["properties"]["active_items"]["items"]["properties"]
        item["carried_without_new_evidence"] = {"type": "boolean", "enum": [False]}
        item["refined_from_item_handles"]["maxItems"] = 0
    return schema


def decoding_constraints(payload):
    """Request-level DTO v2 constraints, read from the compact model payload only.

    The backend (from the user message) and the walker (from the generation context)
    both call this on the same payload, so grammar and assembly cannot disagree.
    """
    engagement = payload.get("stage1_engagement_mechanical")
    weakness = payload.get("stage1_kw_mechanical")
    if not isinstance(engagement, dict) or not isinstance(weakness, dict):
        raise ValueError("DTO v2 requires the Stage 1 engagement and KW protocol blocks")
    locked = engagement.get("locked_level")
    levels = [locked] if locked is not None else list(engagement.get("allowed_final_levels") or [])
    if not levels or any(level not in ENGAGEMENT_LEVELS for level in levels):
        raise ValueError("Stage 1 engagement block lacks admissible final levels")
    handles = [candidate["item_id"] for candidate in weakness.get("candidates") or []]
    if (any(not isinstance(handle, str) or not handle.startswith("k") for handle in handles)
            or len(set(handles)) != len(handles)):
        raise ValueError("Stage 1 candidates must be distinct catalogue handles")
    mode = payload.get("update_mode")
    if mode not in UPDATE_MODES:
        raise ValueError(f"Unknown update mode: {mode}")
    constraints = {"update_mode": mode, "engagement_levels": levels, "candidate_handles": handles}
    # Optional protocol narrowing; absent keys keep earlier protocols' constraint bytes.
    decisions = weakness.get("candidate_decision_options")
    if decisions is not None:
        if not decisions or any(option not in CANDIDATE_DECISIONS for option in decisions):
            raise ValueError("Unknown candidate decision option")
        constraints["candidate_decision_options"] = list(decisions)
    statuses = weakness.get("status_options")
    if statuses is not None:
        if not statuses or any(option not in KW_STATUSES for option in statuses):
            raise ValueError("Unknown knowledge-weakness status option")
        constraints["kw_status_options"] = list(statuses)
    return constraints


def request_decoding_schema(constraints, drop_keywords=None):
    """DTO v2 schema for one request: admissible engagement bands, one decision per candidate."""
    schema = judgment_decoding_schema_for_mode(
        constraints["update_mode"], drop_keywords, GENERATION_DTO_V2)
    schema["properties"]["engagement"]["properties"]["level"] = {
        "enum": list(constraints["engagement_levels"])}
    handles = constraints["candidate_handles"]
    options = constraints.get("candidate_decision_options", CANDIDATE_DECISIONS)
    decisions = {"type": "array", "minItems": len(handles), "maxItems": len(handles)}
    if handles:
        decisions["prefixItems"] = [_candidate_decision({"const": handle}, options) for handle in handles]
        decisions["items"] = False
    schema["properties"]["candidate_decisions"] = decisions
    statuses = constraints.get("kw_status_options")
    if statuses is not None:
        weakness = schema["properties"]["knowledge_weakness"]["properties"]
        weakness["status"] = {"enum": list(statuses)}
        if "identified" not in statuses:
            weakness["active_items"]["maxItems"] = 0
    return schema


def require_evidence_refs(schema, payload):
    """Opt-in: a current-week label Stage 1 cannot make insufficient_evidence cites >= 1 event.

    The v4 output schema already rejects such a label with empty evidence_refs; this moves the
    check into decoding. Admissible levels come from the request's own Stage 1 blocks.
    """
    blocks = {"engagement": payload.get("stage1_engagement_mechanical"),
              "mastery": payload.get("stage1_mastery_mechanical")}
    for attribute, block in blocks.items():
        if not isinstance(block, dict):
            raise ValueError(f"Required evidence references need the Stage 1 {attribute} block")
        locked = block.get("locked_level")
        levels = [locked] if locked is not None else list(block.get("allowed_final_levels") or [])
        if not levels:
            raise ValueError(f"Stage 1 {attribute} block lacks admissible final levels")
        if "insufficient_evidence" not in levels:
            # The generic schema shares one evidence array between attributes; copy before narrowing.
            properties = schema["properties"][attribute]["properties"]
            properties["evidence_refs"] = {**properties["evidence_refs"], "minItems": 1}
    return schema


def config_dto_version(config):
    """The frozen DTO version of a run; configs without the key keep the v1 bytes."""
    if not config.get("compile_known_fields"):
        return GENERATION_DTO_VERSION
    return _dto_version(config.get("generation_dto_version", GENERATION_DTO_VERSION))


def compile_envelope(request):
    """Identity fields the model must not emit. Matches rules_profile's envelope."""
    previous = request.get("previous_profile")
    if previous is None:
        provenance = {"source": "none", "previous_update_index": None}
    else:
        prior = previous["provenance"]
        provenance = {"source": "same_condition_previous_profile",
                      "previous_update_index": prior["update_index"]}
    return {
        "schema_version": "learner_profile_v4",
        "profile_scope": {**request["profile_scope"], **{field: request[field] for field in (
            "sequence_id", "annotation_item", "update_index", "as_of_time")}},
        "update_mode": request["update_mode"],
        "previous_profile_provenance": provenance,
    }


def _history_windows(request):
    history = request.get("history_evidence") or {}
    return history.get("windows") or []


def _window_evidence(request):
    for window in _history_windows(request):
        yield window["window_id"], window["observed_evidence"]
    yield request["profile_scope"]["window_id"], request["observed_evidence"]


def _continued_handles(prefix, ids, prior):
    """Keep a prior request's handle for every ID it named; number new IDs after them."""
    if prior is None:
        return {f"{prefix}{index}": value for index, value in enumerate(ids)}
    reuse = {value: handle for handle, value in prior.items()}
    handles, following = {}, len(prior)
    for value in ids:
        handle = reuse.get(value)
        if handle is None:
            handle, following = f"{prefix}{following}", following + 1
        handles[handle] = value
    return handles


def build_generation_context(request, version=GENERATION_DTO_VERSION, prior=None):
    """Assign deterministic handles in catalogue and chronological request order.

    `prior` is an earlier request's context shown before this one in the same prompt
    (the W1 prefix of a W2 turn): its handles keep their meaning here.
    """
    items = request["concept_catalogue"].get("items") or []
    proposals = request["concept_catalogue"].get("proposals") or []
    item_handles = _continued_handles("k", [item["item_id"] for item in items],
                                      prior and prior["item_handles"])
    proposal_handles = _continued_handles("p", [proposal["proposal_id"] for proposal in proposals],
                                          prior and prior["proposal_handles"])
    event_handles = {}
    seen = set()
    for window_id, evidence in _window_evidence(request):
        for group in EVENT_GROUPS:
            for event in evidence.get(group) or []:
                identity = (window_id, event["event_id"])
                if identity in seen:
                    raise AssembleError("duplicate_event_identity",
                                        f"event identity {identity!r} is repeated")
                seen.add(identity)
                event_handles[f"e{len(event_handles)}"] = {
                    "window_id": window_id,
                    "event_id": event["event_id"],
                    "event_time": event["event_time"],
                }
    if prior is not None:
        known = {handle: (row["window_id"], row["event_id"]) for handle, row in event_handles.items()}
        if any(known.get(handle) != (row["window_id"], row["event_id"])
               for handle, row in prior["event_handles"].items()):
            raise AssembleError("prior_event_handle_mismatch",
                                "an event of the prior request would change its handle")
    base = {
        "version": HANDLE_ENCODING_VERSION,
        "generation_dto_version": _dto_version(version),
        "event_handles": event_handles,
        "item_handles": item_handles,
        "proposal_handles": proposal_handles,
    }
    return base


def _reverse_context(context):
    event = {(row["window_id"], row["event_id"]): handle
             for handle, row in context["event_handles"].items()}
    item = {item_id: handle for handle, item_id in context["item_handles"].items()}
    proposal = {proposal_id: handle
                for handle, proposal_id in context["proposal_handles"].items()}
    return event, item, proposal


def _compress_tree(value, event_reverse, item_reverse, proposal_reverse, in_event=False):
    """Replace references anywhere in previous profile, stage-1 hints, and evidence.

    in_event marks the raw observation records under an EVENT_GROUPS array. Their
    concept_ids carry upstream MOOCCubeX concept tagging, a wider vocabulary than
    the frozen per-course catalogue projection, so inside an event that field is
    opaque data rather than a catalogue reference and is copied through verbatim.
    Every other item field stays strict even inside an event: no event record
    carries one today, and one that did would be a contract change to catch, not
    raw tagging to tolerate.
    """
    if isinstance(value, list):
        return [_compress_tree(row, event_reverse, item_reverse, proposal_reverse, in_event)
                for row in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"window_id", "event_id"}:
        identity = (value["window_id"], value["event_id"])
        if identity not in event_reverse:
            raise AssembleError("unknown_event_reference", f"unknown event {identity!r}")
        return event_reverse[identity]
    output = {}
    item_fields = {"item_id", "chapter_item_id"}
    item_array_fields = {
        "concept_ids", "source_chapter_ids", "parent_item_ids", "source_item_ids",
        "target_item_ids", "replaces_item_ids", "refined_from",
    }
    for key, child in value.items():
        nested = in_event or key in EVENT_GROUPS
        if key == "concept_ids" and nested:
            output[key] = child
        elif key in item_fields and isinstance(child, str):
            if child not in item_reverse:
                raise AssembleError("unknown_catalogue_item", f"unknown catalogue item {child!r}")
            output[key] = item_reverse[child]
        elif key in item_array_fields and isinstance(child, list):
            unknown = [item_id for item_id in child if item_id not in item_reverse]
            if unknown:
                raise AssembleError("unknown_catalogue_item", f"unknown catalogue items {unknown!r}")
            output[key] = [item_reverse[item_id] for item_id in child]
        elif key == "proposal_id" and isinstance(child, str):
            if child not in proposal_reverse:
                raise AssembleError("unknown_proposal", f"unknown proposal {child!r}")
            output[key] = proposal_reverse[child]
        else:
            output[key] = _compress_tree(child, event_reverse, item_reverse, proposal_reverse, nested)
    return output


def compact_generation_request(request, generation_context=None):
    """Build the model-only request without mutating the canonical validated request."""
    context = generation_context or build_generation_context(request)
    _validate_generation_context(context, constraints_required=False)
    event_reverse, item_reverse, proposal_reverse = _reverse_context(context)
    compact = _compress_tree(copy.deepcopy(request), event_reverse, item_reverse, proposal_reverse)

    # Event records contain event_time, so they are not confused with two-field refs above.
    original_windows = list(_window_evidence(request))
    compact_windows = list(_window_evidence(compact))
    for (window_id, original), (_, encoded) in zip(original_windows, compact_windows):
        for group in EVENT_GROUPS:
            for source, target in zip(original.get(group) or [], encoded.get(group) or []):
                handle = event_reverse[(window_id, source["event_id"])]
                target["event_id"] = handle
                if "source_event_key" in target:
                    target["source_event_key"] = f"local:{handle}"
    return compact, context


def with_decoding_constraints(context, payload):
    """Freeze the DTO v2 request constraints into the generation context."""
    base = {key: value for key, value in context.items() if key != "sha256"}  # drop a legacy hash
    base["decoding_constraints"] = decoding_constraints(payload)
    return base


def _validate_generation_context(context, *, constraints_required=True):
    """constraints_required=False only while compaction builds the v2 request view."""
    if not isinstance(context, dict):
        raise AssembleError("handle_context_type_error", "generation context must be an object")
    if context.get("version") != HANDLE_ENCODING_VERSION:
        raise AssembleError("handle_encoding_version_mismatch",
                            f"expected {HANDLE_ENCODING_VERSION!r}", "/version")
    if context.get("generation_dto_version") not in GENERATION_DTO_VERSIONS:
        raise AssembleError("generation_dto_version_mismatch",
                            f"expected one of {GENERATION_DTO_VERSIONS!r}", "/generation_dto_version")
    for key in ("event_handles", "item_handles", "proposal_handles"):
        if not isinstance(context.get(key), dict):
            raise AssembleError("handle_context_type_error", f"{key} must be an object", f"/{key}")
    if "decoding_constraints" in context and context["generation_dto_version"] != GENERATION_DTO_V2:
        raise AssembleError("decoding_constraints_unexpected", "only DTO v2 carries request constraints",
                            "/decoding_constraints")
    if (constraints_required and context["generation_dto_version"] == GENERATION_DTO_V2
            and not isinstance(context.get("decoding_constraints"), dict)):
        raise AssembleError("decoding_constraints_missing", "DTO v2 context lacks request constraints",
                            "/decoding_constraints")


def _validate_dto(judgments, context):
    if not isinstance(judgments, dict):
        raise AssembleError("judgment_type_error", "judgment block must be a JSON object")
    schema = (request_decoding_schema(context["decoding_constraints"])
              if context["generation_dto_version"] == GENERATION_DTO_V2 else judgment_decoding_schema())
    errors = sorted(Draft202012Validator(schema).iter_errors(judgments),
                    key=lambda error: list(error.absolute_path))
    if errors:
        error = errors[0]
        path = "".join(f"/{part}" for part in error.absolute_path)
        raise AssembleError("generation_dto_schema_failure", error.message, path)


def _event_ref(handle, context, path):
    if not isinstance(handle, str):
        raise AssembleError("event_handle_type_error", "event handle must be a string", path)
    row = context["event_handles"].get(handle)
    if row is None:
        code = "proposal_handle_not_event" if handle.startswith("p") else "unknown_event_handle"
        raise AssembleError(code, f"unknown or invalid event handle {handle!r}", path)
    return {"window_id": row["window_id"], "event_id": row["event_id"]}


def _event_refs(handles, context, path):
    return [_event_ref(handle, context, f"{path}/{index}") for index, handle in enumerate(handles)]


def _item_id(handle, context, path):
    if not isinstance(handle, str):
        raise AssembleError("item_handle_type_error", "item handle must be a string", path)
    item_id = context["item_handles"].get(handle)
    if item_id is None:
        code = "proposal_handle_not_canonical" if handle.startswith("p") else "unknown_item_handle"
        raise AssembleError(code, f"unknown or non-canonical item handle {handle!r}", path)
    return item_id


def _item_ids(handles, context, path):
    return [_item_id(handle, context, f"{path}/{index}") for index, handle in enumerate(handles)]


def _catalogue_index(request):
    return {item["item_id"]: item for item in request["concept_catalogue"].get("items") or []}


def _expand_current(block, context, path):
    return {
        "level": block["level"],
        "confidence": block["confidence"],
        "rationale": block["rationale"],
        "evidence_refs": _event_refs(block["evidence_refs"], context, f"{path}/evidence_refs"),
    }


def _expand_weakness(block, request, context):
    catalogue = _catalogue_index(request)
    active_items = []
    for index, item in enumerate(block["active_items"]):
        path = f"/knowledge_weakness/active_items/{index}"
        item_id = _item_id(item["item_handle"], context, f"{path}/item_handle")
        canonical = catalogue.get(item_id)
        if canonical is None:
            raise AssembleError("catalogue_projection_missing", f"catalogue lacks {item_id!r}", path)
        support_refs = _event_refs(item["support_refs"], context, f"{path}/support_refs")
        support_times = [context["event_handles"][handle]["event_time"]
                         for handle in item["support_refs"]]
        if not support_times:
            raise AssembleError("active_item_without_support", "active item requires support", path)
        invalid_times = [timestamp for timestamp in support_times if parse_utc(timestamp) is None]
        if invalid_times:
            raise AssembleError("unparseable_support_time", repr(invalid_times), path)
        last_supported_at = max(support_times, key=parse_utc)
        active_items.append({
            "item_id": item_id,
            "label_text": canonical["label_text"],
            "granularity": canonical["granularity"],
            "source_chapter_ids": ([item_id] if canonical["granularity"] == "chapter"
                                   else copy.deepcopy(canonical.get("source_chapter_ids") or [])),
            "confidence": item["confidence"],
            "rationale": item["rationale"],
            "support_refs": support_refs,
            "counter_evidence_refs": _event_refs(
                item["counter_evidence_refs"], context, f"{path}/counter_evidence_refs"),
            "last_supported_at": last_supported_at,
            "carried_without_new_evidence": item["carried_without_new_evidence"],
            "lineage": {
                "refined_from": _item_ids(
                    item["refined_from_item_handles"], context,
                    f"{path}/refined_from_item_handles"),
                "parent_item_ids": copy.deepcopy(canonical.get("parent_item_ids") or []),
            },
        })
    return {
        "status": block["status"],
        "rationale": block["rationale"],
        "evidence_refs": _event_refs(
            block["evidence_refs"], context, "/knowledge_weakness/evidence_refs"),
        "examined_scope": block["examined_scope"],
        "active_items": active_items,
    }


def _expand_updates(records, context):
    output = []
    for index, record in enumerate(records):
        path = f"/kw_update_records/{index}"
        output.append({
            "operation": record["operation"],
            "source_item_ids": _item_ids(
                record["source_item_handles"], context, f"{path}/source_item_handles"),
            "target_item_ids": _item_ids(
                record["target_item_handles"], context, f"{path}/target_item_handles"),
            "reason": record["reason"],
            "support_refs": _event_refs(record["support_refs"], context, f"{path}/support_refs"),
            "counter_evidence_refs": _event_refs(
                record["counter_evidence_refs"], context, f"{path}/counter_evidence_refs"),
        })
    return output


def _override(overrides, path, field, before, after):
    if before == after:
        return after
    overrides.append({"path": path, "field": field, "from": before, "to": after})
    return after


def _apply_locks(profile, overrides):
    """Control-flow locks deliberately compiled outside xgrammar."""
    for attribute in CURRENT_WEEK_ATTRIBUTES:
        block = profile[attribute]
        if block["level"] == "insufficient_evidence":
            block["confidence"] = _override(
                overrides, f"/{attribute}", "confidence", block["confidence"], "not_applicable")
    weakness = profile["knowledge_weakness"]
    items = weakness["active_items"]
    status = weakness["status"]
    if items and status != "identified":
        weakness["status"] = _override(
            overrides, "/knowledge_weakness", "status", status, "identified")
    elif not items and status == "identified":
        raise AssembleError("identified_without_active_items",
                            "identified requires a non-empty active_items array",
                            "/knowledge_weakness")
    if weakness["status"] == "no_observed_weakness":
        scope = weakness["examined_scope"]
        if not (isinstance(scope, str) and scope.strip()):
            raise AssembleError("no_observed_weakness_missing_examined_scope",
                                "no_observed_weakness requires a nonempty examined_scope string",
                                "/knowledge_weakness/examined_scope")
    return profile


REFERENCE_ARRAYS = ("evidence_refs", "support_refs", "counter_evidence_refs",
                    "refined_from_item_handles")


def _deduplicate_references(judgments, overrides):
    """DTO v2: repeated handles are idempotent; xgrammar cannot enforce uniqueItems."""
    def visit(value, path):
        if isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, f"{path}/{index}")
        elif isinstance(value, dict):
            for key, child in value.items():
                if key in REFERENCE_ARRAYS and isinstance(child, list):
                    unique = list(dict.fromkeys(child))
                    value[key] = _override(overrides, path, key, child, unique)
                else:
                    visit(child, f"{path}/{key}")
    visit(judgments, "")


def _check_candidate_decisions(judgments):
    """Every supplied current-week candidate is settled consistently with the active set."""
    active = [item["item_handle"] for item in judgments["knowledge_weakness"]["active_items"]]
    if len(set(active)) != len(active):
        raise AssembleError("duplicate_active_item", "an item handle is active more than once",
                            "/knowledge_weakness/active_items")
    for index, row in enumerate(judgments["candidate_decisions"]):
        path = f"/candidate_decisions/{index}"
        handle, decision, replacements = (
            row["candidate_handle"], row["decision"], row["replacement_item_handles"])
        if decision == "kept":
            consistent = handle in active and not replacements
        elif decision == "refined":
            # The candidate itself may stay active only as a justified residual chapter.
            consistent = (bool(replacements) and handle not in replacements
                          and set(replacements) <= set(active))
        else:
            consistent = handle not in active and not replacements
        if not consistent:
            raise AssembleError("candidate_decision_inconsistent",
                                f"{decision} candidate {handle!r} disagrees with the active set", path)


def assemble_profile(request, judgments, generation_context=None):
    """Expand a generation DTO and compile all deterministic v4 fields."""
    context = generation_context or build_generation_context(request)
    _validate_generation_context(context)
    _validate_dto(judgments, context)
    overrides = []
    if context["generation_dto_version"] == GENERATION_DTO_V2:
        judgments = copy.deepcopy(judgments)
        _deduplicate_references(judgments, overrides)
        _check_candidate_decisions(judgments)
    profile = {
        **compile_envelope(request),
        "engagement": _expand_current(judgments["engagement"], context, "/engagement"),
        "mastery": _expand_current(judgments["mastery"], context, "/mastery"),
        "knowledge_weakness": _expand_weakness(
            judgments["knowledge_weakness"], request, context),
        "kw_update_records": _expand_updates(judgments["kw_update_records"], context),
    }
    _apply_locks(profile, overrides)
    return profile, overrides


def request_from_messages(messages):
    """Compatibility reader for non-compiled backends and old test fixtures."""
    request = loads(messages[-1]["content"])
    if isinstance(request, dict):
        request.pop("stage1_kw_mechanical", None)
        request.pop("stage1_engagement_mechanical", None)
        request.pop("stage1_mastery_mechanical", None)
        if isinstance(request.get("concept_catalogue"), dict):
            request["concept_catalogue"].pop("course_name", None)
    return request


def attach_compiled_profile(packed, request, generation_context):
    """Attach raw DTO state and replace text with the assembled canonical profile."""
    packed = dict(packed)
    if packed.get("assembled"):
        return packed
    packed["judgments_text"] = packed.get("text")
    packed["walker_overrides"] = []
    packed["walker_error"] = None
    packed["assembled"] = False
    raw = packed.get("text") or ""
    stripped = raw.lstrip()
    if not stripped.startswith("{"):
        return packed
    try:
        judgments = loads(stripped)
    except ValueError:
        return packed
    try:
        profile, overrides = assemble_profile(request, judgments, generation_context)
    except AssembleError as error:
        packed["walker_error"] = error.as_dict()
        return packed
    packed["text"] = encode(profile)
    packed["walker_overrides"] = overrides
    packed["assembled"] = True
    return packed
