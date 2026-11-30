"""Ticket 23: hand-designed v4 contract fixtures and their illegal variants.

One synthetic two-week sequence carries every distinction the contract has to
express: a W1 single error that forms no candidate but survives in the W2 ledger,
cross-week 1+1 addition, chapter retention beside concept refinement and a skill
cluster spanning two chapters, removal backed by counter-evidence, an item
carried without new evidence, a sparse W2 where mastery locks but knowledge
weakness does not, and null previous_profile under every history condition.

These are contract fixtures. They are not reference labels, not synthetic
accuracy expectations and not evidence about any real learner.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from .assets import usable_text_ids
from .io import write_json

LEARNER = "U_1"
COURSE = "C_1"
SEQUENCE = "DY001"
W1_ID, W2_ID = "U_1__C_1__w001", "U_1__C_1__w002"
W1_START, W1_END = "2026-01-05T00:00:00Z", "2026-01-12T00:00:00Z"
W2_START, W2_END = "2026-01-12T00:00:00Z", "2026-01-19T00:00:00Z"
BUILDER = "phase2_dynamic_contract_fixtures_v1"
RUBRIC = "dynamic_annotation_rubric_2w_v2"
CH2, CH3 = "ch:C_1:2", "ch:C_1:3"
LIMIT, SERIES = "cn:C_1:limit_definition", "cn:C_1:series_convergence"
SYMBOLIC, ALTERNATING = "sk:C_1:symbolic_manipulation", "cn:C_1:alternating_series"


def text(event_id, moment, body, event_type="comment"):
    return {"event_id": event_id, "source_event_key": f"user-comment.json#{event_id}",
            "event_type": event_type, "event_time": moment, "text": body,
            "concept_ids": [], "character_count": len(body), "usable_text": bool(body.strip())}


def problem(event_id, moment, problem_id, correct, location, concepts=()):
    return {"event_id": event_id, "source_event_key": f"user-problem.json#{event_id}",
            "event_time": moment, "problem_id": problem_id, "is_correct": 1 if correct else 0,
            "attempts": 1, "score": None, "concept_ids": list(concepts),
            "problem_metadata": {"location": location, "content": f"Task {problem_id}",
                                 "exercise_id": f"Ex_{problem_id[3:]}", "language": "en",
                                 "title": f"Problem {problem_id}"}}


def video(event_id, moment, video_id, seconds):
    return {"event_id": event_id, "source_event_key": f"user-video.json#{event_id}",
            "event_time": moment, "video_id": video_id, "segment_count": 2,
            "watched_seconds": seconds}


def evidence(texts=(), problems=(), videos=()):
    return {"text_events": list(texts), "problem_attempt_events": list(problems),
            "video_view_events": list(videos)}


def day(event):
    return datetime.fromisoformat(event["event_time"].replace("Z", "+00:00")).astimezone(timezone.utc).date()


def statistics(observed):
    """Builder-side statistics for one window; no rubric decision is taken here."""
    texts = observed["text_events"]
    attempts = observed["problem_attempt_events"]
    videos = observed["video_view_events"]
    usable = [event for event in texts if event["event_id"] in set(usable_text_ids(texts))]
    substantive = [event for event in usable if event["character_count"] >= 20]
    correct = sum(1 for event in attempts if event["is_correct"] == 1)
    counts = {}
    for event in texts:
        counts[event["event_type"]] = counts.get(event["event_type"], 0) + 1
    if attempts:
        counts["problem_attempt"] = len(attempts)
    if videos:
        counts["video_view"] = len(videos)
    return {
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
        "text_active_days": len({day(event) for event in texts}),
        "all_event_active_days": len({day(event) for event in texts + attempts + videos}),
        "usable_text_count": len(usable),
        "substantive_text_count": len(substantive),
        "substantive_mean_characters": (
            sum(event["character_count"] for event in substantive) / len(substantive)
            if substantive else 0.0),
    }


W1_EVIDENCE = evidence(
    texts=[
        text("t1", "2026-01-05T09:00:00Z",
             "I still cannot tell which bound the epsilon delta definition needs first."),
        text("t2", "2026-01-07T10:30:00Z",
             "My limit proof collapses when I choose delta before epsilon, so I keep guessing."),
        text("t3", "2026-01-07T11:00:00Z",
             "That helps, but I do not see how the same trick applies to the series test.", "reply"),
        text("t4", "2026-01-09T20:15:00Z",
             "Rewriting the algebra by hand is where I drop the sign every single time."),
    ],
    problems=[
        problem("p1", "2026-01-05T09:30:00Z", "Pm_1", False, "2", [LIMIT]),
        problem("p2", "2026-01-05T09:45:00Z", "Pm_2", False, "2", [LIMIT]),
        problem("p3", "2026-01-07T10:00:00Z", "Pm_3", False, "3"),
        problem("p4", "2026-01-07T10:10:00Z", "Pm_4", False, "3"),
        problem("p5", "2026-01-07T10:20:00Z", "Pm_5", False, "3", [SERIES]),
        problem("p6", "2026-01-09T19:00:00Z", "Pm_6", False, "2", [SYMBOLIC]),
        problem("p7", "2026-01-09T19:10:00Z", "Pm_7", False, "3", [SYMBOLIC]),
        problem("p8", "2026-01-09T19:20:00Z", "Pm_8", True, "2"),
        problem("p9", "2026-01-09T19:30:00Z", "Pm_9", True, "3"),
        problem("p10", "2026-01-09T19:40:00Z", "Pm_10", True, "2"),
    ],
    videos=[video("v1", "2026-01-05T08:00:00Z", "V_1", 300)],
)
W2_EVIDENCE = evidence(
    texts=[
        text("t11", "2026-01-13T09:00:00Z",
             "The convergence test still breaks for me whenever the terms alternate."),
        text("t12", "2026-01-16T18:00:00Z",
             "Now the epsilon delta steps finally line up once I fix epsilon first."),
    ],
    problems=[
        problem("p21", "2026-01-13T09:30:00Z", "Pm_21", False, "3", [SERIES]),
        problem("p22", "2026-01-16T18:30:00Z", "Pm_22", True, "2", [LIMIT]),
        problem("p23", "2026-01-16T18:40:00Z", "Pm_23", True, "2", [LIMIT]),
        problem("p24", "2026-01-16T18:50:00Z", "Pm_24", False, "3"),
        problem("p25", "2026-01-16T19:00:00Z", "Pm_25", True, "3"),
    ],
)
W2_SPARSE_EVIDENCE = evidence(
    texts=[text("t31", "2026-01-13T09:00:00Z",
                "I tried the alternating series once more and still picked the wrong test.")],
    problems=[
        problem("p31", "2026-01-13T09:30:00Z", "Pm_31", False, "3", [SERIES]),
        problem("p32", "2026-01-13T09:40:00Z", "Pm_32", True, "3"),
    ],
)


def ref(window_id, event_id):
    return {"window_id": window_id, "event_id": event_id}


def chapter_item(item_id, label):
    return {"item_id": item_id, "granularity": "chapter", "label_text": label,
            "definition": f"{label} of the frozen course outline.", "source_chapter_ids": [],
            "parent_item_ids": [], "aliases": [f"{label} outline"],
            "mapping_basis": "course resource outline"}


def catalogue(as_of, version, extra=()):
    items = [
        chapter_item(CH2, "Chapter 2"),
        chapter_item(CH3, "Chapter 3"),
        {"item_id": LIMIT, "granularity": "concept", "label_text": "Definition of a limit",
         "definition": "Choosing epsilon before delta when proving a limit.",
         "source_chapter_ids": [CH2], "parent_item_ids": [CH2],
         "aliases": ["epsilon-delta definition", "definition of a limit"],
         "mapping_basis": "problem content plus MOOCCubeX concept relation"},
        {"item_id": SERIES, "granularity": "concept", "label_text": "Convergence of series",
         "definition": "Selecting and applying a convergence test.",
         "source_chapter_ids": [CH3], "parent_item_ids": [CH3],
         "aliases": ["convergence tests"],
         "mapping_basis": "problem content plus MOOCCubeX concept relation"},
        {"item_id": SYMBOLIC, "granularity": "skill_cluster",
         "label_text": "Symbolic manipulation", "definition": "Rewriting expressions without sign errors.",
         "source_chapter_ids": [CH2, CH3], "parent_item_ids": [],
         "aliases": ["algebraic rewriting"], "mapping_basis": "problem content across two chapters"},
    ]
    return {
        "schema_version": "concept_catalogue_v1", "catalogue_version": version,
        "course_id": COURSE, "as_of_time": as_of, "items": items + list(extra),
        "proposals": [{
            "proposal_id": "prop:C_1:alternating_signs",
            "proposed_label_text": "Tracking signs in alternating sums", "granularity": "concept",
            "source_chapter_ids": [CH3],
            "reason": "Two learners' problem texts suggest it, but the frozen catalogue does not cover it.",
            "canonical": False}],
    }


CATALOGUE_W1 = catalogue(W1_END, "catalogue_C_1_20260112")
CATALOGUE_W2 = catalogue(W2_END, "catalogue_C_1_20260119", extra=[{
    "item_id": ALTERNATING, "granularity": "concept", "label_text": "Alternating series",
    "definition": "Convergence behaviour specific to alternating terms.",
    "source_chapter_ids": [CH3], "parent_item_ids": [CH3, SERIES], "aliases": [],
    "mapping_basis": "problem content first visible in the second week",
    "lineage": {"introduced_in_catalogue_version": "catalogue_C_1_20260119", "replaces_item_ids": []}}])


def scope(window_id, start, end):
    return {"learner_id": LEARNER, "course_id": COURSE, "window_id": window_id,
            "window_start": start, "window_end": end}


def dynamic_scope(window_id, start, end, update_index):
    return {"learner_id": LEARNER, "course_id": COURSE, "sequence_id": SEQUENCE,
            "annotation_item": f"{SEQUENCE}_W{update_index}", "update_index": update_index,
            "window_id": window_id, "window_start": start, "window_end": end, "as_of_time": end}


def history(window_id, start, end, observed):
    return {"windows": [{"window_id": window_id, "window_start": start, "window_end": end,
                         "as_of_time": end, "observation_status": "observed_nonempty",
                         "observed_evidence": observed,
                         "deterministic_statistics": statistics(observed)}]}


def request(update_index, observed, snapshot, condition_id="dynamic_llm", update_mode="initial",
            ledger=None, previous=None, failure=None):
    window_id, start, end = ((W1_ID, W1_START, W1_END) if update_index == 1
                             else (W2_ID, W2_START, W2_END))
    return {
        "schema_version": "llm_profiler_input_v4", "sequence_id": SEQUENCE,
        "annotation_item": f"{SEQUENCE}_W{update_index}", "update_index": update_index,
        "condition_id": condition_id, "update_mode": update_mode, "as_of_time": end,
        "observation_status": "observed_nonempty" if any(observed.values()) else "observed_empty",
        "profile_scope": scope(window_id, start, end), "observed_evidence": observed,
        "deterministic_statistics": {"current_window": statistics(observed)},
        "history_evidence": ledger, "previous_profile": previous, "upstream_failure": failure,
        "concept_catalogue": snapshot,
        "provenance": {"builder_version": BUILDER, "contains_human_reference": False},
    }


def attribute(level, confidence, rationale, refs):
    return {"level": level, "confidence": confidence, "rationale": rationale,
            "evidence_refs": list(refs)}


def weakness_item(item_id, granularity, label, chapters, support, last_supported_at,
                  confidence="medium", carried=False, counter=(), refined_from=(), parents=()):
    return {"item_id": item_id, "granularity": granularity, "label_text": label,
            "source_chapter_ids": list(chapters), "confidence": confidence,
            "rationale": f"Independent errors support {label} as a current weakness.",
            "support_refs": list(support), "counter_evidence_refs": list(counter),
            "last_supported_at": last_supported_at, "carried_without_new_evidence": carried,
            "lineage": {"refined_from": list(refined_from), "parent_item_ids": list(parents)}}


def operation(kind, sources, targets, reason, support=(), counter=()):
    return {"operation": kind, "source_item_ids": list(sources), "target_item_ids": list(targets),
            "reason": reason, "support_refs": list(support), "counter_evidence_refs": list(counter)}


def profile(update_index, engagement, mastery, weakness, records, update_mode="initial",
            inherits=False):
    window_id, start, end = ((W1_ID, W1_START, W1_END) if update_index == 1
                             else (W2_ID, W2_START, W2_END))
    return {
        "schema_version": "learner_profile_v4",
        "profile_scope": dynamic_scope(window_id, start, end, update_index),
        "update_mode": update_mode,
        "previous_profile_provenance": {
            "source": "same_condition_previous_profile" if inherits else "none",
            "previous_update_index": update_index - 1 if inherits else None},
        "engagement": engagement, "mastery": mastery, "knowledge_weakness": weakness,
        "kw_update_records": list(records),
    }


W1_WEAKNESS = {
    "status": "identified",
    "rationale": "Two chapter 2 errors refine to the limit definition; chapter 3 stays at chapter level.",
    "evidence_refs": [ref(W1_ID, name) for name in ("p1", "p2", "p3", "p4", "p6", "p7")],
    "examined_scope": "Ten distinct problems across chapters 2 and 3, plus four comments.",
    "active_items": [
        weakness_item(LIMIT, "concept", "Definition of a limit", [CH2],
                      [ref(W1_ID, "p1"), ref(W1_ID, "p2")], "2026-01-05T09:45:00Z",
                      refined_from=[CH2], parents=[CH2]),
        weakness_item(CH3, "chapter", "Chapter 3", [CH3],
                      [ref(W1_ID, "p3"), ref(W1_ID, "p4")], "2026-01-07T10:10:00Z",
                      confidence="low"),
        weakness_item(SYMBOLIC, "skill_cluster", "Symbolic manipulation", [CH2, CH3],
                      [ref(W1_ID, "p6"), ref(W1_ID, "p7")], "2026-01-09T19:10:00Z",
                      confidence="low"),
    ],
}
PROFILE_W1 = profile(
    1,
    attribute("moderate", "medium",
              "Four substantive comments on three active days with concrete difficulties.",
              [ref(W1_ID, name) for name in ("t1", "t2", "t3", "t4")]),
    attribute("low", "medium", "Three of ten attempts correct across the observed chapters.",
              [ref(W1_ID, name) for name in ("p1", "p3", "p8", "p10")]),
    W1_WEAKNESS, [])

W2_WEAKNESS = {
    "status": "identified",
    "rationale": "Chapter 3 persists, the single earlier series error now has a second one, "
                 "and two equivalent correct limit proofs no longer support the limit weakness.",
    "evidence_refs": [ref(W1_ID, "p5"), ref(W2_ID, "p21"), ref(W2_ID, "p24"),
                      ref(W2_ID, "p22"), ref(W2_ID, "p23")],
    "examined_scope": "Five distinct problems this week plus the complete first-week ledger.",
    "active_items": [
        weakness_item(CH3, "chapter", "Chapter 3", [CH3],
                      [ref(W1_ID, "p3"), ref(W1_ID, "p4"), ref(W2_ID, "p24")],
                      "2026-01-16T18:50:00Z", confidence="low"),
        weakness_item(SERIES, "concept", "Convergence of series", [CH3],
                      [ref(W1_ID, "p5"), ref(W2_ID, "p21")], "2026-01-13T09:30:00Z",
                      parents=[CH3]),
        weakness_item(SYMBOLIC, "skill_cluster", "Symbolic manipulation", [CH2, CH3],
                      [ref(W1_ID, "p6"), ref(W1_ID, "p7")], "2026-01-09T19:10:00Z",
                      confidence="low", carried=True),
    ],
}
W2_OPERATIONS = [
    operation("persisted", [CH3], [CH3], "A third unrelated chapter 3 error keeps the chapter item.",
              [ref(W1_ID, "p3"), ref(W1_ID, "p4"), ref(W2_ID, "p24")]),
    operation("added", [], [SERIES],
              "One earlier and one new independent error about the same convergence test.",
              [ref(W1_ID, "p5"), ref(W2_ID, "p21")]),
    operation("persisted", [SYMBOLIC], [SYMBOLIC],
              "No relevant new task this week, so the earlier support is carried unchanged.",
              [ref(W1_ID, "p6"), ref(W1_ID, "p7")]),
    operation("resolved", [LIMIT], [],
              "Two correct proofs of comparable epsilon-delta tasks no longer support the weakness.",
              counter=[ref(W2_ID, "p22"), ref(W2_ID, "p23")]),
]
PROFILE_W2 = profile(
    2,
    attribute("low", "medium", "Two substantive comments on two active days.",
              [ref(W2_ID, "t11"), ref(W2_ID, "t12")]),
    attribute("moderate", "medium", "Three of five attempts correct on the observed tasks.",
              [ref(W2_ID, "p21"), ref(W2_ID, "p22"), ref(W2_ID, "p24")]),
    W2_WEAKNESS, W2_OPERATIONS, update_mode="state_inheritance", inherits=True)

SPARSE_WEAKNESS = {
    "status": "identified",
    "rationale": "Two distinct problems cannot ground mastery, but one earlier and one new "
                 "series error still identify a weakness.",
    "evidence_refs": [ref(W1_ID, "p5"), ref(W2_ID, "p31")],
    "examined_scope": "Two distinct problems this week plus the complete first-week ledger.",
    "active_items": [
        weakness_item(SERIES, "concept", "Convergence of series", [CH3],
                      [ref(W1_ID, "p5"), ref(W2_ID, "p31")], "2026-01-13T09:30:00Z",
                      parents=[CH3]),
        weakness_item(LIMIT, "concept", "Definition of a limit", [CH2],
                      [ref(W1_ID, "p1"), ref(W1_ID, "p2")], "2026-01-05T09:45:00Z",
                      carried=True, refined_from=[CH2], parents=[CH2]),
        weakness_item(CH3, "chapter", "Chapter 3", [CH3],
                      [ref(W1_ID, "p3"), ref(W1_ID, "p4")], "2026-01-07T10:10:00Z",
                      confidence="low", carried=True),
        weakness_item(SYMBOLIC, "skill_cluster", "Symbolic manipulation", [CH2, CH3],
                      [ref(W1_ID, "p6"), ref(W1_ID, "p7")], "2026-01-09T19:10:00Z",
                      confidence="low", carried=True),
    ],
}
SPARSE_OPERATIONS = [
    operation("added", [], [SERIES],
              "The first-week single error plus this week's error meet the cross-week rule.",
              [ref(W1_ID, "p5"), ref(W2_ID, "p31")]),
    operation("persisted", [LIMIT], [LIMIT], "No relevant new evidence; the earlier support is carried.",
              [ref(W1_ID, "p1"), ref(W1_ID, "p2")]),
    operation("persisted", [CH3], [CH3], "No relevant new evidence; the earlier support is carried.",
              [ref(W1_ID, "p3"), ref(W1_ID, "p4")]),
    operation("persisted", [SYMBOLIC], [SYMBOLIC],
              "No relevant new evidence; the earlier support is carried.",
              [ref(W1_ID, "p6"), ref(W1_ID, "p7")]),
]


def build_requests():
    ledger = history(W1_ID, W1_START, W1_END, W1_EVIDENCE)
    previous = {"profile": PROFILE_W1,
                "provenance": {"source": "same_condition_previous_profile",
                               "condition_id": "dynamic_llm", "sequence_id": SEQUENCE,
                               "update_index": 1,
                               "run_record_id": "run_fixture_a/dynamic_llm/DY001_W1"}}
    failure = {"failed_update_index": 1, "terminal_status": "schema_failure",
               "code": "profile_schema_invalid", "message": "P1 did not satisfy learner_profile_v4."}
    return {
        "request_w1": request(1, W1_EVIDENCE, CATALOGUE_W1),
        "request_w2": request(2, W2_EVIDENCE, CATALOGUE_W2, update_mode="state_inheritance",
                              ledger=ledger, previous=previous),
        "request_w2_stateless": request(2, W2_EVIDENCE, CATALOGUE_W2, condition_id="stateless_llm",
                                        update_mode="stateless"),
        "request_w2_history_rebuild": request(2, W2_EVIDENCE, CATALOGUE_W2,
                                              condition_id="history_rebuild_llm",
                                              update_mode="raw_history_rebuild", ledger=ledger),
        "request_w2_history_reconstruction": request(2, W2_EVIDENCE, CATALOGUE_W2,
                                                     update_mode="history_reconstruction",
                                                     ledger=ledger, failure=failure),
        "request_w2_sparse": request(2, W2_SPARSE_EVIDENCE, CATALOGUE_W2,
                                     update_mode="state_inheritance", ledger=ledger,
                                     previous=previous),
    }


def build_profiles():
    return {
        "profile_w1": PROFILE_W1,
        "profile_w2": PROFILE_W2,
        "profile_w2_sparse": profile(
            2,
            attribute("low", "low", "One substantive comment on a single active day.",
                      [ref(W2_ID, "t31")]),
            attribute("insufficient_evidence", "not_applicable",
                      "Two distinct problems are fewer than the five the rubric requires.", []),
            SPARSE_WEAKNESS, SPARSE_OPERATIONS, update_mode="state_inheritance",
            inherits=True),
    }


def availability(update_index, status, counts, gaps=(), direction="forward_nonempty",
                 accuracy=None, sequence=SEQUENCE, window_id=None):
    window_id = window_id or (W1_ID if update_index == 1 else W2_ID)
    start, end = (W1_START, W1_END) if update_index == 1 else (W2_START, W2_END)
    return {
        "schema_version": "window_availability_v1", "sequence_id": sequence,
        "annotation_item": f"{sequence}_W{update_index}", "update_index": update_index,
        "learner_id": LEARNER, "course_id": COURSE, "window_id": window_id,
        "window_start": start, "window_end": end, "as_of_time": end,
        "is_anchor": update_index == 1, "selection_direction": direction,
        "observation_status": status, "event_arrays_present": status != "coverage_unknown",
        "evidence_event_count": counts, "cache_event_count": counts,
        "raw_unextracted_event_count": 0, "problem_accuracy": accuracy,
        "gaps": list(gaps), "runnable_request": False,
    }


def label_set(engagement, mastery, weakness, records):
    return {"engagement": engagement, "mastery": mastery, "knowledge_weakness": weakness,
            "kw_update_records": list(records)}


def stage1_baseline(previous_state=None, singletons=()):
    stats = statistics(W1_EVIDENCE)
    return {
        "engagement_basis": {"A": 3, "B": 3, "S": stats["substantive_text_count"], "L": 74.5,
                             "usable_text_count": stats["usable_text_count"],
                             "unique_problem_count": stats["unique_problem_count"],
                             "watched_seconds": stats["watched_seconds"],
                             "channel": "text",
                             "baseline_levels": ["moderate"]},
        "mastery_basis": {"unique_problem_count": stats["unique_problem_count"],
                          "problem_accuracy": stats["problem_accuracy"], "baseline_level": "low"},
        "kw_chapter_candidates": [
            {"item_id": CH2, "label_text": "Chapter 2",
             "error_event_refs": [ref(W1_ID, "p1"), ref(W1_ID, "p2"), ref(W1_ID, "p6")]},
            {"item_id": CH3, "label_text": "Chapter 3",
             "error_event_refs": [ref(W1_ID, "p3"), ref(W1_ID, "p4"), ref(W1_ID, "p5"),
                                  ref(W1_ID, "p7")]}],
        "history_singleton_errors": list(singletons),
        "unmapped_error_events": [],
        "previous_human_state": previous_state,
    }


def _human_labels(labels):
    cleaned = deepcopy(labels)
    cleaned["engagement"].pop("confidence", None)
    cleaned["mastery"].pop("confidence", None)
    for item in cleaned["knowledge_weakness"]["active_items"]:
        item.pop("confidence", None)
    return cleaned


def build_references():
    labels = _human_labels(label_set(PROFILE_W1["engagement"], PROFILE_W1["mastery"], W1_WEAKNESS, []))
    slot = {
        "schema_version": "human_dynamic_reference", "annotation_item": f"{SEQUENCE}_W1",
        "sequence_id": SEQUENCE, "update_index": 1,
        "profile_scope": dynamic_scope(W1_ID, W1_START, W1_END, 1),
        "observation_status": "observed_nonempty", "review_status": "pending_human_review",
        "stage1_baseline": stage1_baseline(), "human_final": None,
        "annotation_metadata": {"provenance": "pending_human_review",
                                "rubric_version": RUBRIC, "reviewed_at": None},
    }
    accepted = deepcopy(slot)
    accepted.update(review_status="accepted",
                    human_final={"labels": deepcopy(labels), "evidence_sufficiency": "sufficient",
                                 "notes": "Chapter 3 kept at chapter level; the single series error "
                                          "was recorded but not identified as a weakness."})
    accepted["annotation_metadata"] = {
        "provenance": "human_reviewed_two_week_annotation", "rubric_version": RUBRIC,
        "reviewed_at": "2026-02-02T12:00:00Z"}
    blocked = deepcopy(slot)
    blocked.update(annotation_item="DY002_W2", sequence_id="DY002", update_index=2,
                   observation_status="coverage_unknown", review_status="pending_source_coverage")
    blocked["profile_scope"] = {**dynamic_scope(W2_ID, W2_START, W2_END, 2),
                                "sequence_id": "DY002", "annotation_item": "DY002_W2"}
    blocked["annotation_metadata"] = {**slot["annotation_metadata"],
                                      "provenance": "slot_not_yet_annotated"}
    blocked["stage1_baseline"] = {
        **stage1_baseline(),
        "engagement_basis": {"A": 0, "B": 0, "S": 0, "L": 0.0, "usable_text_count": 0,
                             "unique_problem_count": 0, "watched_seconds": 0.0,
                             "channel": "behaviour",
                             "baseline_levels": ["insufficient_evidence"]},
        "mastery_basis": {"unique_problem_count": 0, "problem_accuracy": None,
                          "baseline_level": "insufficient_evidence"},
        "kw_chapter_candidates": []}
    return {"reference_w1_pending": slot, "reference_w1_accepted": accepted,
            "reference_coverage_blocked": blocked}


def run_record(update_index, terminal_status, update_mode, profile_record=None, failure=None):
    return {
        "schema_version": "dynamic_run_record_v1", "run_id": "run_fixture_a",
        "condition_id": "dynamic_llm", "sequence_id": SEQUENCE, "update_index": update_index,
        "annotation_item": f"{SEQUENCE}_W{update_index}", "update_mode": update_mode,
        "terminal_status": terminal_status, "canonical_attempt": 1, "attempt_count": 1,
        "raw_output": None if profile_record is None else "<think>...</think>ANSWER:{...}",
        "reasoning_text": None if profile_record is None else "...",
        "answer_channel_text": None if profile_record is None else "{...}",
        "profile": profile_record, "failure": failure,
        "history_reconstruction": update_mode == "history_reconstruction",
    }


def build_run_records(requests):
    return {
        "run_record_w1": run_record(1, "success", "initial", PROFILE_W1),
        "run_record_w2": run_record(2, "success", "state_inheritance", PROFILE_W2),
        "run_record_dependency_failure": run_record(
            2, "dependency_failure", "state_inheritance",
            failure={"code": "upstream_profile_unavailable",
                     "message": "W1 produced no schema-valid profile for this condition.",
                     "upstream_annotation_item": f"{SEQUENCE}_W1"}),
    }


CONTRACT_OF = {
    "catalogue_w1": "catalogue", "catalogue_w2": "catalogue",
    "request_w1": "input", "request_w2": "input", "request_w2_stateless": "input",
    "request_w2_history_rebuild": "input", "request_w2_history_reconstruction": "input",
    "request_w2_sparse": "input",
    "profile_w1": "output", "profile_w2": "output", "profile_w2_sparse": "output",
    "availability_w1": "availability", "availability_w2": "availability",
    "availability_empty": "availability", "availability_coverage_unknown": "availability",
    "reference_w1_pending": "reference", "reference_w1_accepted": "reference",
    "reference_coverage_blocked": "reference",
    "run_record_w1": "run", "run_record_w2": "run", "run_record_dependency_failure": "run",
}
REQUEST_OF = {
    "profile_w1": "request_w1", "profile_w2": "request_w2", "profile_w2_sparse": "request_w2_sparse",
    "reference_w1_pending": "request_w1", "reference_w1_accepted": "request_w1",
    "run_record_w1": "request_w1", "run_record_w2": "request_w2",
}


def build_legal():
    """Every fixture below must pass both the schema and the contract checks."""
    requests = build_requests()
    fixtures = {
        "catalogue_w1": CATALOGUE_W1,
        "catalogue_w2": CATALOGUE_W2,
        "availability_w1": availability(1, "observed_nonempty", 15, accuracy=0.3),
        "availability_w2": availability(2, "observed_nonempty", 7, accuracy=0.6),
        "availability_empty": availability(2, "observed_empty", 0, direction="forward_empty"),
        "availability_coverage_unknown": availability(
            2, "coverage_unknown", None, gaps=["missing_event_arrays"], direction="forward_empty"),
    }
    fixtures.update(requests)
    fixtures.update(build_profiles())
    fixtures.update(build_references())
    fixtures.update(build_run_records(requests))
    return deepcopy(fixtures)


def _drop_history_window(record):
    record["history_evidence"]["windows"][0].update(
        window_start="2025-12-29T00:00:00Z", window_end="2026-01-05T00:00:00Z",
        as_of_time="2026-01-05T00:00:00Z")


def _duplicate_active(record):
    record["knowledge_weakness"]["active_items"].append(
        {**deepcopy(record["knowledge_weakness"]["active_items"][0]),
         "rationale": "A second entry for the same identity."})


def _sparse_mastery_unlocked(record):
    record["mastery"] = attribute("moderate", "medium", "Claims a level the rubric locks.",
                                  [ref(W2_ID, "p31")])


MUTATIONS = {
    "input_extra_field": ("request_w1", "input", ["schema_failure"],
                          lambda record: record.update(extra_hint="not in the contract")),
    "input_placeholder_as_request": ("availability_w1", "input", ["schema_failure"], lambda record: None),
    "input_coverage_unknown_request": (
        "request_w1", "input", ["schema_failure"],
        lambda record: record.update(observation_status="coverage_unknown")),
    "input_empty_week_with_events": (
        "request_w1", "input", ["schema_failure"],
        lambda record: record.update(observation_status="observed_empty")),
    "input_history_window_not_contiguous": (
        "request_w2", "input", ["history_window_not_contiguous"], _drop_history_window),
    "input_duplicate_source_event_key": (
        "request_w2", "input", ["duplicate_source_event_key"],
        lambda record: record["observed_evidence"]["problem_attempt_events"][0].update(
            source_event_key="user-problem.json#p1")),
    "input_previous_profile_update_index_mismatch": (
        "request_w2", "input", ["previous_profile_update_index_mismatch"],
        lambda record: record["previous_profile"]["provenance"].update(update_index=2)),
    "input_accuracy_imputed_as_zero": (
        "request_w1", "input", ["accuracy_not_event_weighted"],
        lambda record: record["deterministic_statistics"]["current_window"].update(problem_accuracy=0)),
    "output_extra_field": ("profile_w1", "output", ["schema_failure"],
                           lambda record: record.update(overall_score=0.5)),
    "output_wrong_course": ("profile_w1", "output", ["scope_course_id_mismatch"],
                            lambda record: record["profile_scope"].update(course_id="C_999")),
    "output_future_reference": (
        "profile_w1", "output", ["ref_window_not_visible"],
        lambda record: record["knowledge_weakness"]["active_items"][0]["support_refs"].append(
            ref(W2_ID, "p21"))),
    "output_unknown_catalogue_item": (
        "profile_w1", "output", ["unknown_catalogue_item_id"],
        lambda record: record["knowledge_weakness"]["active_items"][0].update(
            item_id="cn:C_1:not_in_catalogue")),
    "output_granularity_prefix_mismatch": (
        "profile_w1", "output", ["schema_failure"],
        lambda record: record["knowledge_weakness"]["active_items"][1].update(
            item_id="cn:C_1:chapter_three_as_concept")),
    "output_unmapped_used_as_item": (
        "profile_w1", "output", ["schema_failure"],
        lambda record: record["knowledge_weakness"]["active_items"][1].update(
            item_id="ch:C_1:__unmapped__")),
    "output_duplicate_active_item": ("profile_w1", "output", ["duplicate_active_item_id"],
                                     _duplicate_active),
    "output_resolved_without_counter_evidence": (
        "profile_w2", "output", ["schema_failure"],
        lambda record: record["kw_update_records"][3].update(counter_evidence_refs=[])),
    "output_resolved_item_never_active": (
        "profile_w2", "output", ["resolved_item_not_previously_active"],
        lambda record: record["kw_update_records"][3].update(source_item_ids=[ALTERNATING])),
    "output_resolved_item_still_active": (
        "profile_w2", "output", ["resolved_item_still_active"],
        lambda record: record["kw_update_records"][3].update(source_item_ids=[SERIES])),
    "output_correction_with_counter_evidence": (
        "profile_w2", "output", ["schema_failure"],
        lambda record: record["kw_update_records"][3].update(operation="prior_inference_correction")),
    "output_engagement_cites_history": (
        "profile_w2", "output", ["engagement_ref_not_current_window"],
        lambda record: record["engagement"]["evidence_refs"].append(ref(W1_ID, "t1"))),
    "output_carried_item_cites_current_week": (
        "profile_w2", "output", ["carried_item_cites_current_week"],
        lambda record: record["knowledge_weakness"]["active_items"][2]["support_refs"].append(
            ref(W2_ID, "p24"))),
    "output_dropped_item_without_operation": (
        "profile_w2", "output", ["dropped_item_without_operation"],
        lambda record: record["kw_update_records"].pop(3)),
    "output_mastery_lock_not_applied": ("profile_w2_sparse", "output", ["mastery_lock_not_applied"],
                                        _sparse_mastery_unlocked),
    "catalogue_cross_course_item": (
        "catalogue_w1", "catalogue", ["catalogue_item_course_mismatch"],
        lambda record: record["items"][2].update(item_id="cn:C_2:limit_definition")),
    "reference_accepted_without_human_review": (
        "reference_w1_accepted", "reference", ["schema_failure"],
        lambda record: record["annotation_metadata"].update(provenance="pending_human_review", reviewed_at=None)),
    "reference_pending_with_final_labels": (
        "reference_w1_pending", "reference", ["schema_failure"],
        lambda record: record.update(human_final={
            "labels": _human_labels(label_set(PROFILE_W1["engagement"], PROFILE_W1["mastery"], W1_WEAKNESS, [])),
            "evidence_sufficiency": "sufficient",
            "notes": "Labels written without any human review."})),
    "run_canonical_attempt_out_of_range": (
        "run_record_w1", "run", ["canonical_attempt_after_attempt_count"],
        lambda record: record.update(canonical_attempt=3, attempt_count=2)),
}


def build_invalid(legal=None):
    """Illegal variants of the legal fixtures, each with the code that must reject it."""
    legal = legal or build_legal()
    invalid, expected = {}, {}
    for name, (base, contract, codes, mutate) in MUTATIONS.items():
        record = deepcopy(legal[base])
        mutate(record)
        invalid[name] = record
        expected[name] = {"base": base, "contract": contract, "codes": list(codes),
                          "request": REQUEST_OF.get(base)}
    return invalid, expected


def write_fixtures(output):
    output = Path(output)
    legal = build_legal()
    invalid, expected = build_invalid(legal)
    for name, record in legal.items():
        write_json(output / f"{name}.json", record)
    for name, record in invalid.items():
        write_json(output / "invalid" / f"{name}.json", record)
    write_json(output / "invalid" / "EXPECTED.json", expected)
    return {"legal": sorted(legal), "invalid": sorted(invalid), "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = write_fixtures(args.output)
    print(f"{len(result['legal'])} legal and {len(result['invalid'])} invalid fixtures in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
