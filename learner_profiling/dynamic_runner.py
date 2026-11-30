"""Ticket 29: durable chronological replay. This module never loads a human label."""
from concurrent.futures import FIRST_COMPLETED, Future, wait
import copy
import fcntl
from pathlib import Path

from .annotation import (mechanical_attribute, mechanical_item, stage1_engagement, stage1_mastery,
                         stage1_weakness)
from .dynamic_contracts import check_request, decoding_schema
from .v4_profile_walker import (GENERATION_DTO_V2, GENERATION_DTO_VERSION, HANDLE_ENCODING_VERSION,
                                UPDATE_MODES, attach_compiled_profile, build_generation_context,
                                compact_generation_request, compile_envelope, config_dto_version,
                                judgment_decoding_schema,
                                judgment_decoding_schema_for_mode, with_decoding_constraints)
from .dynamic_evaluation import (assemble, classify, plan, require_valid, semantics,
                                 validate_envelope, validate_templates)
from .dynamic_inputs import CONDITION_MODE
from .evidence_encoding import (EVIDENCE_ENCODING_HEADING, EVIDENCE_ENCODINGS, EXERCISE_TABLE_V1,
                                encode_exercise_table)
from .w1_prefix import W1_PREFIX_MODES, W1_PREFIX_V1, W2_TURN_HEADING, check_prefix, w2_turn_messages
from .dynamic_synthetic import ENGAGEMENT_ORDER, MASTERY_ORDER, PROMPT, as_record, prompt_files, render_prompt
from .io import ROOT, encode, read_json, value_hash, write_json, write_jsonl
from .errors import InfrastructureFailure

VERSION = "dynamic_runner_v1"
CONDITIONS = tuple(CONDITION_MODE)
ATTEMPT_LIMIT = 3
STAGE1_INPUT_PROTOCOL_VERSION = "stage1_results_v1"
STAGE1_INPUT_PROTOCOL_HEADING = f"## Stage 1 input protocol: {STAGE1_INPUT_PROTOCOL_VERSION}"
STAGE1_HISTORY_PROTOCOL_VERSION = "stage1_results_v2_history_candidates"
STAGE1_HISTORY_PROTOCOL_HEADING = f"## Stage 1 input protocol: {STAGE1_HISTORY_PROTOCOL_VERSION}"
# v3 keeps the v2 history candidates; a unique engagement baseline may only stay or drop one
# band (rubric 2w v2 §3 defines downward grounds only), so no promotion signal is printed.
STAGE1_DEMOTION_PROTOCOL_VERSION = "stage1_results_v3_demotion_only"
STAGE1_DEMOTION_PROTOCOL_HEADING = f"## Stage 1 input protocol: {STAGE1_DEMOTION_PROTOCOL_VERSION}"
# Gold100 practice (2026-10-09): a unique text baseline never drops below low, a supplied
# chapter candidate is kept or refined (never dropped), and a week with no problem
# attempts and no history has nothing to judge for knowledge weakness.
STAGE1_LOW_FLOOR_PROTOCOL_VERSION = "stage1_results_v4_low_floor"
STAGE1_LOW_FLOOR_PROTOCOL_HEADING = f"## Stage 1 input protocol: {STAGE1_LOW_FLOOR_PROTOCOL_VERSION}"
RULE_POLICY = ("stage1_rules_v2: lowest admissible engagement band from the text or behaviour "
               "channel; chapter >=2 distinct source errors; current week only")
RUN_ORDER = ("Spec 9.2: every W1 across students first, persisted and verified, then each "
             "condition's actually assembled W2. Students are batchable inside a phase.")
PER_SEQUENCE_RUN_ORDER = ("Per-sequence: each student's W2 is assembled only after that student's "
                          "own W1 is terminal and durably persisted; students do not wait for each other.")
SCHEDULES = {"phase": RUN_ORDER, "per_sequence": PER_SEQUENCE_RUN_ORDER}
SHARING_POLICY = ("Spec 9.1: a frozen W1 generation is reused only for a byte-identical request, "
                  "recorded in the sharing ledger. Responses are never re-picked after the fact.")


def rules_profile(request):
    record = as_record(request)
    basis = stage1_engagement(record)
    levels = basis["baseline_levels"]
    order = (*ENGAGEMENT_ORDER, "insufficient_evidence")
    engagement = min(levels, key=order.index)
    mastery = stage1_mastery(record)["baseline_level"]
    candidates, _, _ = stage1_weakness(record, request["concept_catalogue"])
    observed = request["observed_evidence"]
    window = request["profile_scope"]["window_id"]
    def refs(group):
        return [{"window_id": window, "event_id": event["event_id"]} for event in observed[group]]
    items = [mechanical_item(candidate, {event["event_id"]: event["event_time"]
                                   for event in observed["problem_attempt_events"]}) for candidate in candidates]
    catalogue = {item["item_id"]: item for item in request["concept_catalogue"]["items"]}
    for item in items:
        entry = catalogue[item["item_id"]]
        item["lineage"]["parent_item_ids"] = entry["parent_item_ids"]
        item["source_chapter_ids"] = (
            [item["item_id"]] if entry["granularity"] == "chapter"
            else list(entry.get("source_chapter_ids") or []))
    status = "identified" if items else "no_observed_weakness" if observed["problem_attempt_events"] else "insufficient_evidence"
    profile = {
        **compile_envelope(request),
        # Rubric 2w v2 §1.2: a behaviour-channel week has no text to cite, so the band
        # is evidenced by the non-text events it was computed from.
        "engagement": mechanical_attribute(engagement, RULE_POLICY,
                                      refs("text_events") if basis["channel"] == "text"
                                      else refs("text_events") + refs("problem_attempt_events")
                                      + refs("video_view_events")),
        "mastery": mechanical_attribute(mastery, "Stage 1 accuracy band; fewer than five unique problems locked.",
                                   refs("problem_attempt_events")),
        "knowledge_weakness": {"status": status, "rationale": RULE_POLICY,
            "evidence_refs": refs("problem_attempt_events"),
            "examined_scope": "All current-week problem attempts; no semantic or history inference."
                              if status != "insufficient_evidence" else None,
            "active_items": items},
        "kw_update_records": []}
    if request["update_index"] == 2:
        profile["kw_update_records"] = [{"operation": "added", "source_item_ids": [],
            "target_item_ids": [item["item_id"]], "reason": "Current-week rule candidate; no previous state available.",
            "support_refs": item["support_refs"], "counter_evidence_refs": []} for item in items]
    return profile


class RulesBackend:
    """A declared rule baseline; never masquerades as a model or human label."""
    def count_tokens(self, messages):
        return 0

    def generate(self, messages, window_id, config):
        from .io import loads
        text = encode(rules_profile(loads(messages[-1]["content"])))
        return {"text": text, "raw_text": text, "reasoning": None, "finish_reason": "rules"}

    def generate_many(self, message_lists, window_ids, config):
        """Non-GPU baseline: one rule evaluation per item; never touches a model."""
        return [{"response": self.generate(messages, window_id, config)}
                for messages, window_id in zip(message_lists, window_ids)]


def freeze(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Immutable run artifact changed: {path}")
    else:
        write_json(path, value)


# The frozen plan is split by the Ticket 30 validator; the runner and the evaluator
# must agree on which sequences are replayable and which are declared source gaps.
partition = plan


def stage1_kw_mechanical(request, *, include_history_candidates=False):
    """Mechanical Stage-1 KW listing for the LLM user message only (not schema-validated).

    Never attach this to the durable/validated request object: llm_profiler_input_v4
    has additionalProperties:false. Current-week singles are evidence, not chapter items.
    """
    candidates, singles, unmapped = stage1_weakness(
        as_record(request), request["concept_catalogue"])
    payload = {
        "candidates": candidates,
        "singles": singles,
        "unmapped_error_event_refs": unmapped,
        "policy_note": (
            "Mechanical Stage-1 listing for THIS week: candidates need >=2 distinct "
            "source errors; singles alone are not Stage-1 chapter items. Empty "
            "candidates must not be invented into active items. W2 Add route 2 may "
            "combine one history_singles entry with one new independent error on the "
            "same concept (cite both weeks)."
        ),
    }
    history = request.get("history_evidence")
    windows = []
    if isinstance(history, list):
        windows = history
    elif isinstance(history, dict):
        windows = history.get("windows") or []
    if windows:
        history_singles = []
        history_candidates = []
        historical_unmapped = []
        for window in windows:
            record = {
                "window_id": window["window_id"],
                "observed_evidence": window["observed_evidence"],
                "deterministic_statistics": window["deterministic_statistics"],
            }
            earlier_candidates, earlier_singles, earlier_unmapped = stage1_weakness(
                record, request["concept_catalogue"])
            history_singles.extend(earlier_singles)
            history_candidates.extend({**candidate, "window_id": window["window_id"]}
                                      for candidate in earlier_candidates)
            historical_unmapped.extend(earlier_unmapped)
        payload["history_singles"] = history_singles
        if include_history_candidates:
            payload["history_candidates"] = history_candidates
            payload["history_unmapped_error_event_refs"] = historical_unmapped
    return payload


def stage1_engagement_mechanical(request):
    """Mechanical Stage-1 engagement basis for the LLM user message only (not schema-validated).

    Never attach this to the durable/validated request object: llm_profiler_input_v4
    has additionalProperties:false. This is the same basis the annotation sheet prints,
    so both interfaces enter Stage 2 from one baseline instead of each
    deriving the band table from A, S, B, P and W.
    """
    basis = dict(stage1_engagement(as_record(request)))
    basis["policy_note"] = (
        "Mechanical Stage-1 engagement basis for THIS week, recomputed from observed "
        "events by the annotation baseline function. Use it as the Stage-1 result; "
        "do not re-derive the band table. "
        "baseline_levels lists every level Stage 1 admits, which is not the final "
        "level: Stage 2 still decides under this rubric."
    )
    return basis


def _adjacent_levels(baseline, order, ceiling=None):
    position = order.index(baseline)
    maximum = order.index(ceiling) if ceiling is not None else len(order) - 1
    return [level for index, level in enumerate(order)
            if abs(index - position) <= 1 and index <= maximum]


def _demotion_levels(baseline, order, ceiling, floor=None):
    """A unique baseline and the band directly below it, never above the ceiling.

    With a floor, a demotion stops there; a baseline at or below the floor is kept.
    """
    position = order.index(baseline)
    lowest = position - 1 if floor is None else min(position, max(position - 1, order.index(floor)))
    return [level for index, level in enumerate(order)
            if lowest <= index <= position and index <= order.index(ceiling)]


def stage1_protocol_hints(request, *, include_history_candidates=False, demotion_only=False,
                          low_floor=False):
    """Script results and admissible decisions, with no qualitative/final labels.

    The compact protocol is opt-in, so historical prompt messages keep their
    existing bytes. Baseline computations reuse the annotation functions.
    """
    record = as_record(request)
    engagement = dict(stage1_engagement(record))
    levels = engagement["baseline_levels"]
    locked = (levels[0] if levels == ["insufficient_evidence"]
              or engagement["channel"] == "behaviour" else None)
    ceiling = "moderate" if engagement["B"] == 1 or engagement["channel"] == "behaviour" else "very_high"
    if locked is not None:
        allowed, decision = [locked], "locked"
    elif len(levels) > 1:
        allowed = [level for level in levels
                   if ENGAGEMENT_ORDER.index(level) <= ENGAGEMENT_ORDER.index(ceiling)]
        decision = "range_selection"
    elif demotion_only or low_floor:
        allowed = _demotion_levels(levels[0], ENGAGEMENT_ORDER, ceiling, "low" if low_floor else None)
        decision = "keep_or_demote"
    else:
        allowed = _adjacent_levels(levels[0], ENGAGEMENT_ORDER, ceiling)
        decision = "adjacent_adjustment"
    engagement.update(decision_mode=decision, locked_level=locked, maximum_level=ceiling,
                      allowed_final_levels=allowed)
    if not (demotion_only or low_floor):
        engagement["length_eligible_for_low_to_moderate"] = engagement["L"] >= 500

    mastery = dict(stage1_mastery(record))
    baseline = mastery["baseline_level"]
    mastery.update(locked_level=baseline if baseline == "insufficient_evidence" else None,
                  allowed_final_levels=([baseline] if baseline == "insufficient_evidence"
                                        else _adjacent_levels(baseline, MASTERY_ORDER)))
    weakness = stage1_kw_mechanical(request, include_history_candidates=include_history_candidates)
    weakness.pop("policy_note")
    if low_floor:
        weakness["candidate_decision_options"] = ["kept", "refined"]
        history = request.get("history_evidence") or {}
        windows = history if isinstance(history, list) else history.get("windows") or []
        if (not request["observed_evidence"]["problem_attempt_events"] and not windows
                and request.get("previous_profile") is None):
            weakness["status_options"] = ["insufficient_evidence"]
    return {"stage1_engagement_mechanical": engagement,
            "stage1_mastery_mechanical": mastery,
            "stage1_kw_mechanical": weakness}


def course_name_for(request, course_titles):
    """Resolve an explicitly enabled, frozen static title map; never read labels."""
    if not isinstance(course_titles, dict) or not course_titles or any(
            not isinstance(course, str) or not course.strip()
            or not isinstance(title, str) or not title.strip()
            for course, title in course_titles.items()):
        raise ValueError("course_titles must map course IDs to nonblank static names")
    course = request["profile_scope"]["course_id"]
    if request["concept_catalogue"]["course_id"] != course:
        raise ValueError("Course title scope differs from the request catalogue")
    if course not in course_titles:
        raise ValueError(f"Missing static course name: {course}")
    return course_titles[course]


def generation_material(request, prompt_path, mode=None, compile_known_fields=False, course_titles=None,
                        dto_version=GENERATION_DTO_VERSION, prefix=None):
    """Return model messages and their request-local handle context.

    `prefix` is the same sequence's frozen W1 material; only a W2 turn prompt uses it.
    """
    """stage1_rules is a declared rule baseline with no model call, so it carries no prompt."""
    if request["condition_id"] == "stage1_rules":
        # Prefer skip augmentation on the rules path so the baseline body stays unchanged.
        return {"messages": [{"role": "user", "content": encode(request)}],
                "generation_context": None}
    user_request = copy.deepcopy(request)
    if course_titles is not None:
        # Metadata belongs in the catalogue that the existing prompt already reads.
        # Keep it model-only: the frozen canonical catalogue contract is unchanged.
        user_request["concept_catalogue"]["course_name"] = course_name_for(request, course_titles)
    system_prompt = render_prompt(mode or request["update_mode"], prompt_path)
    w2_turn = W2_TURN_HEADING in system_prompt
    if w2_turn and (not compile_known_fields or prefix is None):
        raise ValueError("A W2 turn needs compile_known_fields and the sequence's frozen W1 messages")
    if w2_turn:
        check_prefix(prefix)
    floor_protocol = STAGE1_LOW_FLOOR_PROTOCOL_HEADING in system_prompt
    demotion_protocol = STAGE1_DEMOTION_PROTOCOL_HEADING in system_prompt
    history_protocol = (STAGE1_HISTORY_PROTOCOL_HEADING in system_prompt or demotion_protocol
                        or floor_protocol)
    if STAGE1_INPUT_PROTOCOL_HEADING in system_prompt or history_protocol:
        user_request.update(stage1_protocol_hints(
            request, include_history_candidates=history_protocol, demotion_only=demotion_protocol,
            low_floor=floor_protocol))
    else:
        # Preserve all original hints and policy-note bytes for legacy prompts.
        user_request["stage1_kw_mechanical"] = stage1_kw_mechanical(request)
        if "stage1_engagement_mechanical" in system_prompt:
            user_request["stage1_engagement_mechanical"] = stage1_engagement_mechanical(request)
    context = None
    if dto_version != GENERATION_DTO_VERSION and not compile_known_fields:
        raise ValueError("A generation DTO version applies only with compile_known_fields")
    if compile_known_fields:
        # A W2 turn keeps the W1 prefix's handles, so one handle never names two items.
        context = build_generation_context(
            request, dto_version, prior=prefix["generation_context"] if w2_turn else None)
        user_request, context = compact_generation_request(user_request, context)
        if dto_version == GENERATION_DTO_V2:
            context = with_decoding_constraints(context, user_request)
    if compile_known_fields and EVIDENCE_ENCODING_HEADING in system_prompt:
        # Model-only re-encoding of the compact view; handles and constraints are already fixed.
        user_request = encode_exercise_table(user_request)
    if w2_turn:
        return {"messages": w2_turn_messages(prefix, system_prompt, user_request),
                "generation_context": context}
    body = {"role": "user", "content": encode(user_request)}
    return {"messages": [
        {"role": "system", "content": system_prompt}, body],
        "generation_context": context}


def messages_for(request, prompt_path, mode=None, compile_known_fields=False, course_titles=None,
                 dto_version=GENERATION_DTO_VERSION, prefix=None):
    return generation_material(request, prompt_path, mode, compile_known_fields, course_titles,
                               dto_version, prefix)["messages"]


def w2_turn_condition(condition, prompt_path):
    """Whether this condition's W2 prompt reuses the W1 request as its prefix."""
    return (condition != "stage1_rules"
            and W2_TURN_HEADING in render_prompt(CONDITION_MODE[condition], prompt_path))


def w2_probe(payload, condition):
    """A W2 payload as it exists before P1: the condition's mode, stateless without history."""
    mode = CONDITION_MODE[condition]
    probe = copy.deepcopy(payload)
    probe["condition_id"], probe["update_mode"] = condition, mode
    if mode == "stateless":
        probe["history_evidence"] = None
    return probe


def planned_budget(template, condition, backend, config, prompt_path, prefix=None):
    """Plan the W2 length with the previous profile budgeted at its full output cap.

    Spec 9.2 forbids passing a W2 on the length of a request whose previous_profile is
    still empty. The probe below is deliberately never sent: it measures the W2 body as
    it exists before P1 is generated, and the reserve pays for the profile that will be
    inserted there. The actual assembled request is measured again at W2 time.
    """
    probe = w2_probe(template["payload"], condition)
    mode = probe["update_mode"]
    empty = backend.count_tokens(messages_for(
        probe, prompt_path, mode, bool(config.get("compile_known_fields")), config.get("course_titles"),
        config_dto_version(config), prefix))
    reserve = config["max_tokens"] if mode == "state_inheritance" else 0
    projected = empty + reserve
    return {"update_mode": mode, "empty_previous_profile_tokens": empty,
            "previous_profile_budget_tokens": reserve, "projected_input_tokens": projected,
            "empty_previous_profile_fits": empty + config["max_tokens"] <= config["max_model_len"],
            "fits_context": projected + config["max_tokens"] <= config["max_model_len"]}


def snapshot(request, prompt_path, backend, config, planned=None, projection=None, prefix=None):
    """`planned` is the projection this slot must be judged against; `projection` is the
    one a W1 slot produces at planning time for its own W2."""
    material = generation_material(
        request, prompt_path, compile_known_fields=bool(config.get("compile_known_fields")),
        course_titles=config.get("course_titles"), dto_version=config_dto_version(config), prefix=prefix)
    messages = material["messages"]
    context = material["generation_context"]
    tokens = backend.count_tokens(messages)
    if type(tokens) is not int or tokens < 0:
        raise ValueError("Backend returned an invalid token count")
    fits = tokens + config["max_tokens"] <= config["max_model_len"]
    return {"request": request, "messages": messages, "input_tokens": tokens,
            "generation_context": context,
            "max_tokens": config["max_tokens"], "max_model_len": config["max_model_len"],
            "fits_context": fits, "planned_budget": planned, "planned_w2_budget": projection,
            # The precise thing spec 9.2 forbids calling a pass.
            "budget_underestimated": bool(planned and planned["empty_previous_profile_fits"] and not fits),
            "length_check": "not_applicable_rules" if request["condition_id"] == "stage1_rules" else "actual_complete_request"}


def share_source(snapshots, saved, condition):
    """The earliest frozen W1 whose complete request is byte-identical to this one.

    A rule baseline and a model condition never share: one of them makes no model call.
    """
    for other, earlier in snapshots.items():
        if other[2] != 1 or (other[0] == "stage1_rules") != (condition == "stage1_rules"):
            continue
        if (earlier["request"] == saved["request"]
                and earlier["messages"] == saved["messages"]
                and earlier.get("generation_context") == saved.get("generation_context")):
            return other
    return None


def envelope(run_id, request, attempt, outcome):
    response, failure = outcome.get("response"), outcome.get("failure")
    if response and response.get("walker_error"):
        error = response["walker_error"]
        # Run-record failures admit only code/message at top level; the full walker error
        # (path, nested details) is preserved under details so the slot is kept as failed.
        classified = {"terminal_status": "schema_failure", "profile": None,
                      "failure": {"code": str(error.get("code") or "generation_dto_schema_failure"),
                                  "message": str(error.get("message") or "Generation DTO rejected"),
                                  "details": [error]}}
    else:
        classified = classify(response.get("text") if response else None, failure,
                              catalogue=request.get("concept_catalogue"))
    return {"schema_version": "dynamic_run_record_v1", "run_id": run_id,
            **{f: request[f] for f in ("condition_id", "sequence_id", "update_index", "annotation_item", "update_mode")},
            **classified, "canonical_attempt": attempt, "attempt_count": attempt,
            "raw_output": response.get("raw_text", response.get("text")) if response else None,
            "reasoning_text": response.get("reasoning") if response else None,
            "answer_channel_text": response.get("text") if response else None,
            "history_reconstruction": request["update_mode"] == "history_reconstruction"}


def blocked_envelope(run_id, condition, sequence, update_index, reason):
    """A slot that never became a request still occupies its place in the denominator."""
    return {"schema_version": "dynamic_run_record_v1", "run_id": run_id, "condition_id": condition,
            "sequence_id": sequence, "update_index": update_index,
            "annotation_item": f"{sequence}_W{update_index}",
            "update_mode": "initial" if update_index == 1 else CONDITION_MODE[condition],
            "terminal_status": "dependency_failure", "profile": None, "failure": reason,
            "canonical_attempt": 1, "attempt_count": 1,
            "raw_output": None, "reasoning_text": None, "answer_channel_text": None,
            "history_reconstruction": False}



def _invoke_batch(backend, message_lists, window_ids, config):
    """Prefer generate_many; fall back to per-item generate for stubs without it."""
    generate_many = getattr(backend, "generate_many", None)
    if generate_many is not None:
        return generate_many(message_lists, window_ids, config)
    outcomes = []
    for messages_row, window_id in zip(message_lists, window_ids):
        try:
            response = backend.generate(messages_row, window_id, config)
        except InfrastructureFailure as error:
            outcomes.append({"failure": {"code": error.code, "message": str(error)},
                             "retryable": error.retryable})
        else:
            outcomes.append({"response": response})
    return outcomes


def _prepare_outcome(outcome, request, saved):
    """Compile a raw generation DTO at the one durable runner boundary."""
    if "response" not in outcome or saved.get("generation_context") is None:
        return outcome
    prepared = dict(outcome)
    prepared["response"] = attach_compiled_profile(
        outcome["response"], request, saved["generation_context"])
    return prepared


def _finalize_attempt(run_id, request, saved, directory, attempt, outcome):
    """Persist one attempt outcome and, if terminal, write the canonical envelope."""
    outcome = _prepare_outcome(outcome, request, saved)
    path = directory / "attempts" / f"{attempt}.json"
    write_json(path, outcome)
    if "response" in outcome or not outcome.get("retryable") or attempt == ATTEMPT_LIMIT:
        result = envelope(run_id, request, attempt, outcome)
        validate_envelope(result, request)
        write_json(directory / "canonical.json", result)
        return result
    return None


def _persisted_outcome(path, started):
    """An attempt's durable outcome; a start with no saved outcome consumes the attempt."""
    if path.exists():
        return read_json(path)
    if started.exists():
        outcome = {"failure": {"code": "interrupted_before_persistence",
                               "message": "Generation started but no response was durably saved"},
                   "retryable": True}
        write_json(path, outcome)
        return outcome
    return None


def _overflow_outcome(saved):
    return {"failure": {
        "code": "context_length_exceeded",
        "message": ("Complete request plus output budget exceeds context; no truncation"
                    + (" (the empty previous_profile length passed and the real one did not)"
                       if saved["budget_underestimated"] else ""))},
            "retryable": False}


def _packed_outcome(outcome):
    """Normalize one backend outcome; a response must keep its answer string."""
    if "response" in outcome:
        response = outcome["response"]
        if not isinstance(response, dict) or not isinstance(response.get("text"), str):
            raise ValueError("Backend must preserve an answer string in response.text")
        return {"response": response, "retryable": False}
    return {"failure": outcome["failure"], "retryable": outcome.get("retryable", True)}


def execute_pending_batches(run_id, pending, backend, config):
    """Multi-pass generate_many over LLM slots already snapshotted for one phase.

    `pending` items are dicts with keys: request, saved, directory, shared (always None
    here — borrows are handled before enqueue). Schedule width is the phase ready-set;
    submit width is config batch_size. One overlong item fails in isolation.
    """
    if not pending:
        return {}
    group_size = int(config.get("batch_size") or 1)
    if group_size < 1:
        raise ValueError("batch_size must be a positive integer")
    results = {}
    active = list(pending)
    for attempt in range(1, ATTEMPT_LIMIT + 1):
        if not active:
            break
        still = []
        to_submit = []
        for item in active:
            directory = item["directory"]
            attempts = directory / "attempts"
            attempts.mkdir(exist_ok=True)
            outcome = _persisted_outcome(attempts / f"{attempt}.json",
                                         attempts / f"{attempt}.started.json")
            if outcome is None:
                to_submit.append(item)
                continue
            done = _finalize_attempt(run_id, item["request"], item["saved"], directory,
                                     attempt, outcome)
            if done is not None:
                results[item["slot"]] = done
            else:
                still.append(item)
        for offset in range(0, len(to_submit), group_size):
            chunk = to_submit[offset:offset + group_size]
            message_lists, window_ids, submit_items = [], [], []
            for item in chunk:
                directory = item["directory"]
                attempts = directory / "attempts"
                write_json(attempts / f"{attempt}.started.json",
                           {"attempt": attempt})
                if not item["saved"]["fits_context"]:
                    done = _finalize_attempt(run_id, item["request"], item["saved"], directory,
                                             attempt, _overflow_outcome(item["saved"]))
                    results[item["slot"]] = done
                    continue
                message_lists.append(copy.deepcopy(item["saved"]["messages"]))
                window_ids.append(item["request"]["annotation_item"])
                submit_items.append(item)
            if not submit_items:
                continue
            outcomes = _invoke_batch(backend, message_lists, window_ids, config)
            for item, outcome in zip(submit_items, outcomes):
                done = _finalize_attempt(run_id, item["request"], item["saved"], item["directory"],
                                         attempt, _packed_outcome(outcome))
                if done is not None:
                    results[item["slot"]] = done
                else:
                    still.append(item)
        active = still
    missing = [item["slot"] for item in pending if item["slot"] not in results]
    if missing:
        raise AssertionError(f"Unreachable attempt loop for slots: {missing[:3]}")
    return results


def execute_slot(run_id, request, saved, backend, config, directory, borrowed=None):
    """One canonical per slot; a borrowed outcome is a frozen identical generation."""
    completed = directory / "canonical.json"
    attempts = directory / "attempts"
    if completed.exists():
        result = read_json(completed)
        validate_envelope(result, request)
        if result["run_id"] != run_id:
            raise ValueError("Canonical belongs to another run")
        outcome = read_json(attempts / f"{result['canonical_attempt']}.json")
        if envelope(run_id, request, result["canonical_attempt"], outcome) != result:
            raise ValueError("Canonical was modified after its persisted attempt")
        return result
    attempts.mkdir(exist_ok=True)
    if borrowed is not None:
        freeze(attempts / "1.json", borrowed)
        result = envelope(run_id, request, 1, borrowed)
        validate_envelope(result, request)
        write_json(completed, result)
        return result
    for attempt in range(1, ATTEMPT_LIMIT + 1):
        path = attempts / f"{attempt}.json"
        started = attempts / f"{attempt}.started.json"
        outcome = _persisted_outcome(path, started)
        if outcome is None:
            write_json(started, {"attempt": attempt})
            if not saved["fits_context"]:
                outcome = _overflow_outcome(saved)
            else:
                try:
                    response = backend.generate(copy.deepcopy(saved["messages"]), request["annotation_item"],
                                                copy.deepcopy(config))
                    outcome = _packed_outcome({"response": response})
                except InfrastructureFailure as error:
                    outcome = {"failure": {"code": error.code, "message": str(error)}, "retryable": error.retryable}
            outcome = _prepare_outcome(outcome, request, saved)
            # Persist raw channels, judgment DTO, expansion state, and compiled text together.
            write_json(path, outcome)
        prepared = _prepare_outcome(outcome, request, saved)
        if prepared != outcome:
            outcome = prepared
            write_json(path, outcome)
        if "response" in outcome or not outcome.get("retryable") or attempt == ATTEMPT_LIMIT:
            result = envelope(run_id, request, attempt, outcome)
            validate_envelope(result, request)
            write_json(completed, result)
            return result
    raise AssertionError("Unreachable attempt loop")


def export(output, records, requests, audits):
    """Spec 10: clean profiles, every terminal state, failures and dependencies land apart."""
    ordered = [records[k] for k in sorted(records)]
    write_jsonl(output / "run_records.jsonl", ordered)
    write_jsonl(output / "requests.jsonl", [requests[k] for k in sorted(requests)])
    write_jsonl(output / "clean_profiles.jsonl", [r["profile"] for r in ordered if r["profile"] is not None])
    write_jsonl(output / "failures.jsonl", [{**{f: r[f] for f in (
        "condition_id", "sequence_id", "update_index", "annotation_item", "terminal_status")},
        **r["failure"]} for r in ordered if r["terminal_status"] != "success"])
    write_jsonl(output / "dependency_ledger.jsonl", [{**{f: r[f] for f in (
        "condition_id", "sequence_id", "update_index", "annotation_item", "update_mode", "terminal_status")},
        "history_reconstruction": r["history_reconstruction"],
        "upstream_failure": requests[(r["condition_id"], r["sequence_id"], r["update_index"])]["upstream_failure"]
                            if (r["condition_id"], r["sequence_id"], r["update_index"]) in requests else r["failure"]}
        for r in ordered if r["history_reconstruction"] or r["terminal_status"] == "dependency_failure"])
    write_jsonl(output / "human_audit_queue.jsonl", audits)
    return ordered


class _Replay:
    """One round's slot state, shared by the phase and the per-sequence schedules."""

    def __init__(self, run_id, backend, config, output, prompt_path, indexed):
        self.run_id, self.backend, self.config = run_id, backend, config
        self.output, self.prompt_path, self.indexed = output, prompt_path, indexed
        self.records, self.requests, self.snapshots = {}, {}, {}
        self.audits, self.sharing, self.lengths = [], [], []

    def prepare(self, condition, sequence, step):
        """Assemble and freeze one slot. Return (item, share_source) for model work, else record it.

        A share source names a byte-identical W1 donor still pending in this round."""
        config, records, requests, snapshots = self.config, self.records, self.requests, self.snapshots
        indexed, output, prompt_path = self.indexed, self.output, self.prompt_path
        selected = RulesBackend() if condition == "stage1_rules" else self.backend
        slot, prior = (condition, sequence, step), (condition, sequence, 1)
        request = assemble(indexed[(sequence, step)], condition,
                           records.get(prior), requests.get(prior))
        require_valid(request, "input")
        if check_request(request):
            raise ValueError(f"Invalid assembled request {slot}: {check_request(request)[:3]}")
        directory = output / "slots" / value_hash(slot)  # directory name only
        directory.mkdir(parents=True, exist_ok=True)
        saved_path = directory / "request.json"
        material_options = {"compile_known_fields": bool(config.get("compile_known_fields")),
                            "course_titles": config.get("course_titles"),
                            "dto_version": config_dto_version(config)}
        prefix = None
        if w2_turn_condition(condition, prompt_path):
            # The W2 turn begins with this sequence's W1 messages exactly as frozen (or, while
            # planning at W1, exactly as they are about to be frozen).
            source = (snapshots[prior] if step == 2 else
                      generation_material(request, prompt_path, **material_options))
            prefix = {"messages": source["messages"], "generation_context": source["generation_context"]}
        # Planned at W1; the same projection judges the W2 actually assembled later.
        projection = (planned_budget(indexed[(sequence, 2)], condition, selected, config, prompt_path,
                                     prefix) if step == 1 else None)
        planned = snapshots[prior]["planned_w2_budget"] if step == 2 else None
        prefix = prefix if step == 2 else None
        if saved_path.exists():
            saved = read_json(saved_path)
            if saved["request"] != request:
                raise ValueError(f"{slot}: resume would replace the original P1 or observation")
            material = generation_material(request, prompt_path, prefix=prefix, **material_options)
            if saved["messages"] != material["messages"]:
                raise ValueError(f"{slot}: complete request snapshot changed")
            context = material["generation_context"]
            if saved.get("generation_context") != context:
                raise ValueError(f"{slot}: generation handle mapping changed")
        else:
            saved = snapshot(request, prompt_path, selected, config, planned, projection, prefix)
            freeze(saved_path, saved)
        if saved.get("generation_context") is not None:
            freeze(directory / "generation_context.json", saved["generation_context"])
        borrowed, source = None, share_source(snapshots, saved, condition) if step == 1 else None
        if source is not None and source in records:
            borrowed = read_json(output / "slots" / value_hash(source) / "attempts"
                                 / f"{records[source]['canonical_attempt']}.json")
            self.sharing.append({"slot": list(slot), "reused_from": list(source)})
        snapshots[slot] = saved
        self.lengths.append({"condition_id": condition, "sequence_id": sequence, "update_index": step,
            **{f: saved[f] for f in ("input_tokens", "fits_context", "budget_underestimated",
                                     "length_check", "planned_budget", "planned_w2_budget")}})
        completed = directory / "canonical.json"
        use_batch = (condition != "stage1_rules" and borrowed is None
                     and not completed.exists() and self.backend is not None)
        # borrowed is None whenever the donor is still pending, so `source` is that donor.
        donor_pending = source is not None and source not in records
        if use_batch or donor_pending:
            return {"slot": slot, "request": request, "saved": saved, "directory": directory,
                    "shared": None}, source
        self.record(slot, request, directory,
                    execute_slot(self.run_id, request, saved, selected, config, directory, borrowed))
        return None, None

    def record(self, slot, request, directory, result):
        checked = semantics(result["profile"], request) if result["profile"] else None
        freeze(directory / "semantics.json", checked)
        self.audits.extend({"condition_id": slot[0], "sequence_id": slot[1], "update_index": slot[2],
                            **item} for item in (checked or {}).get("human_audit_required", []))
        self.records[slot], self.requests[slot] = result, request

    def borrow(self, item, source):
        """Copy a deferred byte-identical W1 from its now-terminal donor."""
        if source not in self.records:
            raise ValueError(f"{item['slot']}: shared W1 donor {source} was not generated this phase")
        borrowed = read_json(self.output / "slots" / value_hash(source) / "attempts"
                             / f"{self.records[source]['canonical_attempt']}.json")
        self.sharing.append({"slot": list(item["slot"]), "reused_from": list(source)})
        result = execute_slot(self.run_id, item["request"], item["saved"], self.backend, self.config,
                              item["directory"], borrowed)
        self.record(item["slot"], item["request"], item["directory"], result)


def _run_phases(state, conditions, sequences):
    for step in (1, 2):
        # Phase schedule: assemble every ready slot for this update_index, then submit
        # LLM work in generate_many slices. Rules / resume / byte-identical W1 shares
        # stay off the GPU queue. Spec 9.2 barrier is the export() after the phase.
        # Share donors are generated once; their identical requests copy them afterwards.
        generate_queue, deferred_shares = {}, []
        for condition in conditions:
            for sequence in sequences:
                item, source = state.prepare(condition, sequence, step)
                if item is None:
                    continue
                if source is None:
                    generate_queue[item["slot"]] = item
                else:
                    deferred_shares.append((item, source))
        batched = (execute_pending_batches(state.run_id, list(generate_queue.values()), state.backend,
                                           state.config) if generate_queue else {})
        for slot, result in batched.items():
            state.record(slot, generate_queue[slot]["request"], generate_queue[slot]["directory"], result)
        for item, source in deferred_shares:
            state.borrow(item, source)
        # Spec 9.2: W1 lands and is verified before any W2 request is assembled.
        export(state.output, state.records, state.requests, state.audits)


def _submit(backend, messages, window_id, config):
    """A future for one generation; synchronous backends resolve it before returning."""
    submit = getattr(backend, "submit", None)
    if submit is not None:
        return submit(messages, window_id, config)
    future = Future()
    try:
        future.set_result(_invoke_batch(backend, [messages], [window_id], config)[0])
    except BaseException as error:
        future.set_exception(error)
    return future


def _run_per_sequence(state, conditions, sequences):
    """Each sequence's W2 is assembled once its own W1 is terminal and durably persisted.

    Students no longer wait for one another; the dependency inside a sequence, the
    attempt files, retries and W1 sharing are the ones the phase schedule uses.
    """
    backend, config, records = state.backend, state.config, state.records
    collect = getattr(backend, "collect", lambda future, _config: future.result())
    report = getattr(backend, "w2_remaining", None)
    chains = [(condition, sequence) for condition in conditions for sequence in sequences]
    inflight, waiting = {}, {}

    def remaining():
        if report is not None:
            report(sum((condition, sequence, 2) not in records for condition, sequence in chains))

    def terminal(slot):
        if slot[2] == 2:
            remaining()
            return
        # canonical.json is already fsynced: only now may the same sequence's W2 be assembled.
        for item, source in waiting.pop(slot, []):
            state.borrow(item, source)
            terminal(item["slot"])
        stage(slot[0], slot[1], 2)

    def stage(condition, sequence, step):
        item, source = state.prepare(condition, sequence, step)
        if item is None:
            terminal((condition, sequence, step))
        elif source is not None:
            waiting.setdefault(source, []).append((item, source))
        else:
            advance(item, 1)

    def finalize(item, attempt, outcome):
        done = _finalize_attempt(state.run_id, item["request"], item["saved"], item["directory"],
                                 attempt, outcome)
        if done is None:
            return False
        state.record(item["slot"], item["request"], item["directory"], done)
        terminal(item["slot"])
        return True

    def advance(item, attempt):
        attempts = item["directory"] / "attempts"
        attempts.mkdir(exist_ok=True)
        for attempt in range(attempt, ATTEMPT_LIMIT + 1):
            started = attempts / f"{attempt}.started.json"
            outcome = _persisted_outcome(attempts / f"{attempt}.json", started)
            if outcome is None:
                write_json(started, {"attempt": attempt})
                if item["saved"]["fits_context"]:
                    future = _submit(backend, copy.deepcopy(item["saved"]["messages"]),
                                     item["request"]["annotation_item"], config)
                    inflight[future] = (item, attempt)
                    return
                outcome = _overflow_outcome(item["saved"])
            if finalize(item, attempt, outcome):
                return
        raise AssertionError(f"Unreachable attempt loop for slot: {item['slot']}")

    for condition in conditions:
        for sequence in sequences:
            stage(condition, sequence, 1)
    remaining()
    while inflight:
        done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
        for future in sorted(done, key=lambda f: inflight[f][0]["slot"]):
            item, attempt = inflight.pop(future)
            if not finalize(item, attempt, _packed_outcome(collect(future, config))):
                advance(item, attempt + 1)
    missing = [(c, s, n) for c, s in chains for n in (1, 2) if (c, s, n) not in records]
    if waiting or missing:
        raise AssertionError(f"Per-sequence schedule left slots unfinished: {missing[:3]}")
    # Completion order is engine-dependent; durable listings stay in plan order.
    order = {condition: index for index, condition in enumerate(conditions)}
    key = lambda row: (row["update_index"], order[row["condition_id"]], row["sequence_id"])
    state.lengths.sort(key=key)
    state.audits.sort(key=key)
    state.sharing.sort(key=lambda row: (order[row["slot"][0]], row["slot"][1]))


def run(templates, backend, config, output, conditions=CONDITIONS, prompt_path=None, run_id="dynamic_run",
        sequences=None, schedule="phase"):
    """Run/resume without re-generating a completed slot or changing its inherited P1.

    A backend may be injected for offline behavioural tests. Real GPU construction
    belongs to the CLI, with the v4 decoding schema explicitly supplied.
    `schedule="per_sequence"` replaces the cohort-wide W1 phase barrier with each
    sequence's own W1 -> W2 dependency; the default keeps the historical phase order.
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"Unknown schedule {schedule!r}")
    templates = copy.deepcopy(templates)
    if sequences is not None:
        wanted = set(sequences)
        if not wanted:
            raise ValueError("sequences filter is empty")
        templates = [row for row in templates if row.get("sequence_id") in wanted]
        if not templates:
            raise ValueError(f"No templates match sequences={sorted(wanted)}")
    runnable, blocked = plan(templates)
    indexed = validate_templates(runnable) if runnable else {}
    conditions = tuple(conditions)
    if not conditions or len(set(conditions)) != len(conditions) or set(conditions) - set(CONDITIONS):
        raise ValueError("Expected distinct supported conditions")
    if any(type(config.get(f)) is not int or config[f] < 1 for f in ("max_tokens", "max_model_len")):
        raise ValueError("Freeze positive max_tokens and max_model_len")
    if config.get("temperature", 0) != 0:
        raise ValueError("Dynamic replay uses deterministic temperature=0")
    if backend is None and set(conditions) != {"stage1_rules"}:
        raise ValueError("LLM conditions need an explicit backend")
    if config.get("course_titles") is not None and set(conditions) != {"stage1_rules"}:
        # Verify full coverage before generating any student's W1.
        for template in runnable:
            course_name_for(template["payload"], config["course_titles"])
    output = Path(output).resolve()
    if any(output == p or p in output.parents for p in (ROOT / "data", ROOT / "schemas")):
        raise ValueError("Run outputs may not overwrite frozen inputs or schemas")
    output.mkdir(parents=True, exist_ok=True)
    prompt_path = Path(prompt_path or PROMPT)
    frozen_prompt_files = prompt_files(prompt_path)
    declared = config.get("evidence_encoding")
    if declared is not None and declared not in EVIDENCE_ENCODINGS:
        raise ValueError(f"Unknown evidence_encoding {declared!r}")
    if declared is not None and not config.get("compile_known_fields"):
        raise ValueError("The exercise-table evidence encoding needs compile_known_fields")
    reuse = config.get("w1_prefix_reuse")
    if reuse is not None and reuse not in W1_PREFIX_MODES:
        raise ValueError(f"Unknown w1_prefix_reuse {reuse!r}")
    turns = []
    for key, path in frozen_prompt_files.items():
        if path.suffix == ".json":
            continue  # the index only names the per-mode prompt files
        text = path.read_text(encoding="utf-8")
        # The prompt selects the encoding; a compiled config must name the same one.
        if config.get("compile_known_fields") and (EVIDENCE_ENCODING_HEADING in text) != (declared == EXERCISE_TABLE_V1):
            raise ValueError(f"Prompt {key} and config evidence_encoding disagree")
        turns.append(W2_TURN_HEADING in text)
    if any(turns) != (reuse == W1_PREFIX_V1):
        raise ValueError("Prompt W2 turns and config w1_prefix_reuse disagree")
    sequences = sorted({sequence for sequence, _ in indexed})
    manifest = {"version": VERSION, "run_id": run_id, "conditions": list(conditions), "config": config,
        "prompt_text": prompt_path.read_text(encoding="utf-8"),
        "decoding_schema": decoding_schema("output", config.get("decoding_schema_drop_keywords", [])),
        "run_order": SCHEDULES[schedule], "attempt_limit": ATTEMPT_LIMIT,
        "sequences": len(sequences), "blocked_sequences": blocked,
        "slots_per_condition": 2 * (len(sequences) + len(blocked)),
        "rule_policy": RULE_POLICY, "w1_sharing_policy": SHARING_POLICY,
        "prompt_applies_to": [c for c in conditions if c != "stage1_rules"],
        "generation_kind": "rule_baseline" if set(conditions) == {"stage1_rules"} else
                           "simulated_offline" if config.get("backend") == "simulated" else "model_generation",
        "formal_acceptance": False}
    if schedule != "phase":
        # Historical phase manifests keep their exact bytes; only a new schedule is labelled.
        manifest["schedule"] = schedule
    if len(frozen_prompt_files) > 1:
        manifest["prompt_layout"] = "per_condition_files"
        manifest["prompt_files"] = {key: path.read_bytes().decode("utf-8")
                                    for key, path in frozen_prompt_files.items()}
    if config.get("compile_known_fields"):
        version = config_dto_version(config)
        manifest["judgment_decoding_schema"] = judgment_decoding_schema(
            config.get("decoding_schema_drop_keywords", []), version)
        manifest["generation_dto_version"] = version
        manifest["handle_encoding_version"] = HANDLE_ENCODING_VERSION
        if config.get("mode_specific_kw_constraints"):
            manifest["mode_judgment_decoding_schemas"] = {
                mode: judgment_decoding_schema_for_mode(mode, version=version) for mode in UPDATE_MODES}
        if version == GENERATION_DTO_V2:
            # Each slot's engagement bands and candidate handles are frozen in its generation context.
            manifest["request_decoding_constraints"] = "generation_context.decoding_constraints"
    with (output / ".runner.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (output / "manifest.json").exists() and any(p.name != ".runner.lock" for p in output.iterdir()):
            raise ValueError("Refusing to adopt a nonempty directory without a frozen run manifest")
        freeze(output / "manifest.json", manifest)
        freeze(output / "templates.json", [indexed[k] for k in sorted(indexed)])
        state = _Replay(run_id, backend, config, output, prompt_path, indexed)
        if schedule == "phase":
            _run_phases(state, conditions, sequences)
        else:
            _run_per_sequence(state, conditions, sequences)
        records, requests, audits = state.records, state.requests, state.audits
        for sequence, reason in sorted(blocked.items()):
            for condition in conditions:
                for step in (1, 2):
                    records[(condition, sequence, step)] = blocked_envelope(run_id, condition, sequence, step, reason)
                    require_valid(records[(condition, sequence, step)], "run")
        ordered = export(output, records, requests, audits)
        write_jsonl(output / "w1_sharing.jsonl", state.sharing)
        write_jsonl(output / "length_report.jsonl", state.lengths)
        write_json(output / "completion.json", {"complete": True, "records": len(records),
                   "planned_slots": len(conditions) * 2 * (len(sequences) + len(blocked)),
                   "shared_w1_slots": len(state.sharing), "blocked_slots": len(conditions) * 2 * len(blocked),
                   "clean_profiles": sum(r["profile"] is not None for r in ordered),
                   "human_audit_targets": len(audits)})
    return [records[k] for k in sorted(records)]
