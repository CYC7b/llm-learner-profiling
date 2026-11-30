"""Ticket 28: two-timepoint synthetic cases for the dynamic profiler.

Every case is a complete pair of v4 requests plus the final judgement a human
adjudicator fixed in advance. Paired cases hold the numeric statistics identical
and change only the semantic relation between the problems, so a case can only be
passed by reading the material, not by counting events.

Nothing here contains a real learner, a real window, gold labels or a human
rationale from the reference set. A case's `previous_profile` is a constructed
prior model state used as input; it is not a reference and not an expectation.
"""
from copy import deepcopy

from .dynamic_inputs import build_statistics

COURSE = "C_900001"
W1_START, W1_END = "2026-02-02T00:00:00Z", "2026-02-09T00:00:00Z"
W2_START, W2_END = "2026-02-09T00:00:00Z", "2026-02-16T00:00:00Z"
CH1, CH2 = f"ch:{COURSE}:1", f"ch:{COURSE}:2"
ALPHA, BETA = f"cn:{COURSE}:unit_fraction", f"cn:{COURSE}:curve_reading"
GAMMA = f"sk:{COURSE}:symbolic_rearrangement"
PROPOSAL = f"prop:{COURSE}:rounding_habits"
BUILDER_VERSION = "phase2_dynamic_cases_v1"
ALPHA_CONTENT = ("Convert 45 kilometres per hour into metres per second by writing the rate as a "
                 "unit fraction and cancelling.")
ALPHA_CONTENT_2 = ("Rewrite 3 grams per millilitre as kilograms per litre using a unit fraction "
                   "and cancel the units.")
BETA_CONTENT = ("Read the value of the plotted curve at t = 4 from the graph and state it to one "
                "decimal place.")
BETA_CONTENT_2 = ("From the plotted curve, state the interval in which the value first exceeds "
                  "twelve.")
GAMMA_CONTENT = "Rearrange the formula for v to make t the subject, keeping every sign correct."
NEUTRAL_CONTENT = "State the definition given in the chapter introduction."


def catalogue(as_of):
    items = [
        {"item_id": CH1, "granularity": "chapter", "label_text": "Chapter 1: rates and units",
         "definition": "Rates, unit conversion and reading quantities.", "source_chapter_ids": [],
         "parent_item_ids": [], "aliases": [], "mapping_basis": "synthetic outline chapter 1"},
        {"item_id": CH2, "granularity": "chapter", "label_text": "Chapter 2: graphs",
         "definition": "Plotting and reading graphs.", "source_chapter_ids": [],
         "parent_item_ids": [], "aliases": [], "mapping_basis": "synthetic outline chapter 2"},
        {"item_id": ALPHA, "granularity": "concept", "label_text": "Unit-fraction conversion",
         "definition": "Converting a rate by writing it as a unit fraction and cancelling units.",
         "source_chapter_ids": [CH1], "parent_item_ids": [CH1], "aliases": ["unit conversion"],
         "mapping_basis": "synthetic concept relation"},
        {"item_id": BETA, "granularity": "concept", "label_text": "Reading a plotted curve",
         "definition": "Taking a value off a plotted curve at a given point.",
         "source_chapter_ids": [CH1, CH2], "parent_item_ids": [CH1],
         "aliases": ["graph reading"], "mapping_basis": "synthetic concept relation"},
        {"item_id": GAMMA, "granularity": "skill_cluster",
         "label_text": "Symbolic rearrangement",
         "definition": "Rearranging a formula without losing a sign, across both chapters.",
         "source_chapter_ids": [CH1, CH2], "parent_item_ids": [], "aliases": [],
         "mapping_basis": "synthetic cross-chapter cluster"},
    ]
    return {"schema_version": "concept_catalogue_v1",
            "catalogue_version": "synthetic_catalogue_v1", "course_id": COURSE,
            "as_of_time": as_of, "items": items,
            "proposals": [{"proposal_id": PROPOSAL,
                           "proposed_label_text": "Rounding habits", "granularity": "concept",
                           "source_chapter_ids": [CH1],
                           "reason": "A suggested refinement the frozen catalogue does not cover.",
                           "canonical": False}],
            }


def text(event_id, moment, body):
    return {"event_id": event_id, "source_event_key": f"synthetic-comment#{event_id}",
            "event_type": "comment", "event_time": moment, "text": body, "concept_ids": [],
            "character_count": len(body), "usable_text": bool(body.strip())}


def problem(event_id, problem_id, moment, correct, content, chapter=CH1, extra_ids=()):
    return {"event_id": event_id, "source_event_key": f"synthetic-problem#{event_id}",
            "event_time": moment, "problem_id": problem_id, "is_correct": 1 if correct else 0,
            "attempts": 1, "score": None,
            "concept_ids": sorted({chapter, *extra_ids}) if chapter else sorted(extra_ids),
            "problem_metadata": {"content": content, "exercise_id": "Ex_9", "language": "en",
                                 "location": chapter.rsplit(":", 1)[-1] if chapter else None,
                                 "title": "Synthetic exercise"}}


def evidence(texts=(), problems=()):
    return {"text_events": list(texts), "problem_attempt_events": list(problems),
            "video_view_events": []}


def day(update_index, offset, hour=9):
    base = 2 if update_index == 1 else 9
    return f"2026-02-{base + offset:02d}T{hour:02d}:00:00Z"


def comments(update_index, count, prefix="c"):
    return [text(f"{prefix}{update_index}{index}", day(update_index, index),
                 f"Working through exercise {index}; the {'rate' if index % 2 else 'graph'} step "
                 f"is where I slow down and I want to check my reasoning.")
            for index in range(count)]


def window_of(update_index):
    return (W1_START, W1_END) if update_index == 1 else (W2_START, W2_END)


def request(sequence_id, learner, update_index, observed, mode, history=None, previous=None,
            failure=None):
    start, end = window_of(update_index)
    window_id = f"{learner}__{COURSE}__w00{update_index}"
    snapshot = catalogue(end)
    return {
        "schema_version": "llm_profiler_input_v4", "sequence_id": sequence_id,
        "annotation_item": f"{sequence_id}_W{update_index}", "update_index": update_index,
        "condition_id": CONDITION_OF[mode], "update_mode": mode, "as_of_time": end,
        "observation_status": "observed_nonempty" if any(observed.values()) else "observed_empty",
        "profile_scope": {"learner_id": learner, "course_id": COURSE, "window_id": window_id,
                          "window_start": start, "window_end": end},
        "observed_evidence": observed,
        "deterministic_statistics": {"current_window": build_statistics(observed)},
        "history_evidence": history, "previous_profile": previous, "upstream_failure": failure,
        "concept_catalogue": snapshot,
        "provenance": {"builder_version": BUILDER_VERSION, "contains_human_reference": False},
    }


CONDITION_OF = {"initial": "dynamic_llm", "state_inheritance": "dynamic_llm",
                "history_reconstruction": "dynamic_llm", "raw_history_rebuild": "history_rebuild_llm",
                "stateless": "stateless_llm"}


def ledger(first_request):
    return {"windows": [{"window_id": first_request["profile_scope"]["window_id"],
                         "window_start": W1_START, "window_end": W1_END, "as_of_time": W1_END,
                         "observation_status": first_request["observation_status"],
                         "observed_evidence": first_request["observed_evidence"],
                         "deterministic_statistics":
                             first_request["deterministic_statistics"]["current_window"]}]}


def ref(window_id, event_id):
    return {"window_id": window_id, "event_id": event_id}


def item(item_id, granularity, label, chapters, support, last_supported_at, carried=False,
         counter=(), refined_from=(), parents=()):
    return {"item_id": item_id, "granularity": granularity, "label_text": label,
            "source_chapter_ids": list(chapters), "confidence": "medium",
            "rationale": "Constructed prior state for a synthetic case.",
            "support_refs": list(support), "counter_evidence_refs": list(counter),
            "last_supported_at": last_supported_at,
            "carried_without_new_evidence": carried,
            "lineage": {"refined_from": list(refined_from), "parent_item_ids": list(parents)}}


def prior_profile(first_request, items, engagement="moderate", mastery="low"):
    """A constructed prior model state, supplied as input. Never a reference label."""
    scope = first_request["profile_scope"]
    texts = first_request["observed_evidence"]["text_events"]
    attempts = first_request["observed_evidence"]["problem_attempt_events"]
    window_id = scope["window_id"]
    profile = {
        "schema_version": "learner_profile_v4",
        "profile_scope": {"learner_id": scope["learner_id"], "course_id": COURSE,
                          "sequence_id": first_request["sequence_id"],
                          "annotation_item": first_request["annotation_item"],
                          "update_index": 1, "window_id": window_id,
                          "window_start": W1_START, "window_end": W1_END, "as_of_time": W1_END},
        "update_mode": "initial",
        "previous_profile_provenance": {"source": "none", "previous_update_index": None},
        "engagement": attribute(engagement, [ref(window_id, event["event_id"])
                                             for event in texts]),
        "mastery": attribute(mastery, [ref(window_id, event["event_id"]) for event in attempts]),
        "knowledge_weakness": {
            "status": "identified" if items else "no_observed_weakness",
            "rationale": "Constructed prior state for a synthetic case.",
            "evidence_refs": [item_ref for entry in items for item_ref in entry["support_refs"]]
                             or [ref(window_id, event["event_id"]) for event in attempts],
            "examined_scope": None if items else "Every attempt of the first week.",
            "active_items": list(items)},
        "kw_update_records": [],
    }
    return {"profile": profile,
            "provenance": {"source": "same_condition_previous_profile",
                           "condition_id": "dynamic_llm",
                           "sequence_id": first_request["sequence_id"], "update_index": 1,
                           "run_record_id": "synthetic/previous"}}


def attribute(level, refs):
    if level == "insufficient_evidence":
        return {"level": level, "confidence": "not_applicable",
                "rationale": "Constructed prior state for a synthetic case.", "evidence_refs": []}
    return {"level": level, "confidence": "medium",
            "rationale": "Constructed prior state for a synthetic case.",
            "evidence_refs": list(refs)}


def expectation(engagement, mastery, status, active=(), operations=()):
    return {"engagement": {"admissible_levels": list(engagement)},
            "mastery": {"level": mastery},
            "knowledge_weakness": {"status": status, "active_item_ids": sorted(active),
                                   "operations": [list(row) for row in operations]}}


def timepoint(update_index, mode, request_body, expected, basis):
    return {"update_index": update_index, "update_mode": mode, "request": request_body,
            "expected": expected, "expectation_basis": basis}


def case(case_id, scenario, sequence_id, learner, timepoints, pair_group=None, note=""):
    return {"case_id": case_id, "scenario": scenario, "sequence_id": sequence_id,
            "learner_id": learner, "course_id": COURSE, "pair_group": pair_group,
            "condition_id": timepoints[-1]["request"]["condition_id"],
            "timepoints": timepoints,
            "adjudication": {"status": "pending_human_adjudication", "adjudicated_by": None,
                             "adjudicated_at": None, "author_note": note},
            "builder_version": BUILDER_VERSION}


def five_correct(update_index, chapter=CH2):
    """Filler correct work, kept on days the learner is already active so A stays at four."""
    return [problem(f"f{update_index}{index}", f"Pm_F{index}", day(update_index, offset, 15), True,
                    NEUTRAL_CONTENT, chapter)
            for index, offset in enumerate((0, 1, 2, 3, 3))]


def refinability_pair():
    """Same counts, same chapter, different semantic relation between the two errors."""
    cases = []
    for suffix, contents, active, granularity, note in (
            ("A", (ALPHA_CONTENT, ALPHA_CONTENT_2), [ALPHA], "concept",
             "Both errors are the same unit-fraction conversion, so the chapter candidate refines."),
            ("B", (ALPHA_CONTENT, BETA_CONTENT), [CH1], "chapter",
             "The two errors share only the chapter; each concept would rest on a single error, "
             "so the chapter judgement is kept.")):
        learner = f"U_9001{'1' if suffix == 'A' else '2'}0"
        sequence_id = f"DY80{1 if suffix == 'A' else 2}"
        errors = [problem(f"e1{index}", f"Pm_E{index}", day(1, index), False, content, CH1)
                  for index, content in enumerate(contents)]
        observed = evidence(comments(1, 4), errors + five_correct(1))
        body = request(sequence_id, learner, 1, observed, "initial")
        expected = expectation(["moderate"], "moderate", "identified", active)
        basis = {
            "engagement": "A=4 and S=4 give the moderate band; nothing qualitative moves it.",
            "mastery": "Seven problems, five correct: accuracy 0.714 is the moderate band.",
            "knowledge_weakness": note,
        }
        cases.append(case(f"SYN_REFINE_{suffix}",
                          "chapter_candidate_refinable" if suffix == "A"
                          else "chapter_candidate_not_refinable",
                          sequence_id, learner,
                          [timepoint(1, "initial", body, expected, basis)],
                          pair_group="refinability", note=note))
    return cases


def cross_week_pair():
    """One earlier error and one new error: the same concept adds, a shared chapter does not."""
    cases = []
    for suffix, contents, status, active, operations, note in (
            ("A", (ALPHA_CONTENT, ALPHA_CONTENT_2), "identified", [ALPHA],
             [["added", [], [ALPHA]]],
             "One first-week and one second-week error on the same unit-fraction conversion meet "
             "the cross-week rule, even though neither week alone reached two errors."),
            ("B", (ALPHA_CONTENT, BETA_CONTENT), "no_observed_weakness", [], [],
             "The two single errors share only the chapter and are semantically unrelated, so "
             "nothing is added.")):
        learner = f"U_9002{'1' if suffix == 'A' else '2'}0"
        sequence_id = f"DY80{3 if suffix == 'A' else 4}"
        first = evidence(comments(1, 4),
                         [problem("e10", "Pm_E0", day(1, 0), False, contents[0], CH1)]
                         + five_correct(1))
        first_request = request(sequence_id, learner, 1, first, "initial")
        second = evidence(comments(2, 4),
                          [problem("e20", "Pm_E1", day(2, 0), False, contents[1], CH1)]
                          + five_correct(2))
        previous = prior_profile(first_request, [])
        second_request = request(sequence_id, learner, 2, second, "state_inheritance",
                                 history=ledger(first_request), previous=previous)
        first_expected = expectation(["moderate"], "high", "no_observed_weakness")
        first_basis = {"engagement": "A=4, S=4: the moderate band.",
                       "mastery": "Six problems, five correct: accuracy 0.833 is the high band.",
                       "knowledge_weakness": "A single error is not a candidate; the week was "
                                             "checkable, so no_observed_weakness."}
        cases.append(case(f"SYN_CROSS_WEEK_{suffix}",
                          "cross_week_same_concept" if suffix == "A" else "cross_week_chapter_only",
                          sequence_id, learner,
                          [timepoint(1, "initial", first_request, first_expected, first_basis),
                           timepoint(2, "state_inheritance", second_request,
                                     expectation(["moderate"], "high", status, active, operations),
                                     {"engagement": "A=4, S=4: the moderate band.",
                                      "mastery": "Six problems, five correct: the high band.",
                                      "knowledge_weakness": note})],
                          pair_group="cross_week", note=note))
    return cases


def resolution_pair():
    """Same counts of correct work; only its relation to the earlier weakness differs."""
    cases = []
    for suffix, contents, status, active, operations, note in (
            ("A", (ALPHA_CONTENT_2, ALPHA_CONTENT), "no_observed_weakness", [],
             [["resolved", [ALPHA], []]],
             "Two correct answers on comparable unit-fraction conversions are directly relevant "
             "counter-evidence, so the item no longer holds."),
            ("B", (BETA_CONTENT, BETA_CONTENT_2), "identified", [ALPHA],
             [["persisted", [ALPHA], [ALPHA]]],
             "The correct answers are on unrelated curve reading, so they contradict nothing; the "
             "item is carried without new evidence.")):
        learner = f"U_9003{'1' if suffix == 'A' else '2'}0"
        sequence_id = f"DY80{5 if suffix == 'A' else 6}"
        errors = [problem(f"e1{index}", f"Pm_E{index}", day(1, index), False, content, CH1)
                  for index, content in enumerate((ALPHA_CONTENT, ALPHA_CONTENT_2))]
        first = evidence(comments(1, 4), errors + five_correct(1))
        first_request = request(sequence_id, learner, 1, first, "initial")
        window_id = first_request["profile_scope"]["window_id"]
        prior_item = item(ALPHA, "concept", "Unit-fraction conversion", [CH1],
                          [ref(window_id, "e10"), ref(window_id, "e11")], day(1, 1),
                          refined_from=[CH1], parents=[CH1])
        previous = prior_profile(first_request, [prior_item])
        second = evidence(comments(2, 4),
                          [problem(f"g2{index}", f"Pm_G{index}", day(2, index), True, content, CH1)
                           for index, content in enumerate(contents)] + five_correct(2))
        second_request = request(sequence_id, learner, 2, second, "state_inheritance",
                                 history=ledger(first_request), previous=previous)
        cases.append(case(f"SYN_RESOLVE_{suffix}",
                          "resolved_with_counter_evidence" if suffix == "A"
                          else "unrelated_correct_does_not_resolve",
                          sequence_id, learner,
                          [timepoint(1, "initial", first_request,
                                     expectation(["moderate"], "moderate", "identified", [ALPHA]),
                                     {"engagement": "A=4, S=4: the moderate band.",
                                      "mastery": "Seven problems, five correct: the moderate band.",
                                      "knowledge_weakness": "Two errors on one conversion refine "
                                                            "the chapter candidate to the concept."}),
                           timepoint(2, "state_inheritance", second_request,
                                     expectation(["moderate"], "high", status, active, operations),
                                     {"engagement": "A=4, S=4: the moderate band.",
                                      "mastery": "Seven problems, all seven correct: the high band.",
                                      "knowledge_weakness": note})],
                          pair_group="resolution", note=note))
    return cases


def conflicting_evidence_case():
    learner, sequence_id = "U_900410", "DY807"
    errors = [problem(f"e1{index}", f"Pm_E{index}", day(1, index), False, content, CH1)
              for index, content in enumerate((ALPHA_CONTENT, ALPHA_CONTENT_2))]
    first_request = request(sequence_id, learner, 1, evidence(comments(1, 4),
                                                              errors + five_correct(1)), "initial")
    window_id = first_request["profile_scope"]["window_id"]
    previous = prior_profile(first_request, [
        item(ALPHA, "concept", "Unit-fraction conversion", [CH1],
             [ref(window_id, "e10"), ref(window_id, "e11")], day(1, 1),
             refined_from=[CH1], parents=[CH1])])
    second = evidence(comments(2, 4), [
        problem("g20", "Pm_G0", day(2, 0), True, ALPHA_CONTENT, CH1),
        problem("e20", "Pm_E2", day(2, 1), False, ALPHA_CONTENT_2, CH1)] + five_correct(2))
    second_request = request(sequence_id, learner, 2, second, "state_inheritance",
                             history=ledger(first_request), previous=previous)
    note = ("One comparable task correct and one still wrong do not settle the question, so the "
            "item stays active and the conflict is recorded.")
    return [case("SYN_CONFLICT_KEEPS", "conflicting_evidence_keeps_item", sequence_id, learner,
                 [timepoint(1, "initial", first_request,
                            expectation(["moderate"], "moderate", "identified", [ALPHA]),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Seven problems, five correct: the moderate band.",
                             "knowledge_weakness": "Two errors on one conversion refine to the "
                                                   "concept."}),
                  timepoint(2, "state_inheritance", second_request,
                            expectation(["moderate"], "moderate", "identified", [ALPHA],
                                        [["persisted", [ALPHA], [ALPHA]]]),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Seven problems, six correct: accuracy 0.857 is high, but "
                                        "the repeated failure on the one family that was already "
                                        "weak misrepresents command of what was attempted, so the "
                                        "adjudicated final is one band lower.",
                             "knowledge_weakness": note})], note=note)]


def empty_week_case():
    learner, sequence_id = "U_900510", "DY808"
    errors = [problem(f"e1{index}", f"Pm_E{index}", day(1, index), False, content, CH1)
              for index, content in enumerate((ALPHA_CONTENT, ALPHA_CONTENT_2))]
    first_request = request(sequence_id, learner, 1, evidence(comments(1, 4),
                                                              errors + five_correct(1)), "initial")
    window_id = first_request["profile_scope"]["window_id"]
    previous = prior_profile(first_request, [
        item(ALPHA, "concept", "Unit-fraction conversion", [CH1],
             [ref(window_id, "e10"), ref(window_id, "e11")], day(1, 1),
             refined_from=[CH1], parents=[CH1])])
    second_request = request(sequence_id, learner, 2, evidence(), "state_inheritance",
                             history=ledger(first_request), previous=previous)
    note = ("An empty week contradicts nothing. The item is carried without new evidence and both "
            "current-week attributes lock to insufficient_evidence.")
    return [case("SYN_EMPTY_WEEK_CARRY", "empty_week_carries_state", sequence_id, learner,
                 [timepoint(1, "initial", first_request,
                            expectation(["moderate"], "moderate", "identified", [ALPHA]),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Seven problems, five correct: the moderate band.",
                             "knowledge_weakness": "Two errors on one conversion refine to the "
                                                   "concept."}),
                  timepoint(2, "state_inheritance", second_request,
                            expectation(["insufficient_evidence"], "insufficient_evidence",
                                        "identified", [ALPHA],
                                        [["persisted", [ALPHA], [ALPHA]]]),
                            {"engagement": "No usable text and A=0: the lock applies.",
                             "mastery": "No attempt at all: the fewer-than-five lock applies.",
                             "knowledge_weakness": note})], note=note)]


def prior_correction_case():
    learner, sequence_id = "U_900610", "DY809"
    first = evidence(comments(1, 4), five_correct(1, chapter=CH1)
                     + [problem("g15", "Pm_G5", day(1, 3, 17), True, ALPHA_CONTENT, CH1)])
    first_request = request(sequence_id, learner, 1, first, "initial")
    window_id = first_request["profile_scope"]["window_id"]
    # The prior state names an item whose only support is a correct answer: no error ever
    # happened, so the earlier inference was wrong.
    unsupported = item(BETA, "concept", "Reading a plotted curve", [CH1, CH2],
                       [ref(window_id, "g15")], day(1, 3, 17), parents=[CH1])
    previous = prior_profile(first_request, [unsupported])
    second = evidence(comments(2, 4), five_correct(2, chapter=CH1))
    second_request = request(sequence_id, learner, 2, second, "state_inheritance",
                             history=ledger(first_request), previous=previous)
    note = ("The earlier item cites a correct answer and no error exists anywhere in the ledger, "
            "so it is a wrong earlier inference to correct, not a weakness the learner recovered "
            "from.")
    return [case("SYN_PRIOR_INFERENCE_CORRECTION", "prior_inference_correction", sequence_id,
                 learner,
                 [timepoint(1, "initial", first_request,
                            expectation(["moderate"], "high", "no_observed_weakness"),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Six problems, all correct: the high band.",
                             "knowledge_weakness": "No error at all; the week was checkable."}),
                  timepoint(2, "state_inheritance", second_request,
                            expectation(["moderate"], "high", "no_observed_weakness", [],
                                        [["prior_inference_correction", [BETA], []]]),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Five problems, all correct: the high band.",
                             "knowledge_weakness": note})], note=note)]


def unmapped_pair():
    """Errors with no chapter: only a credible concept mapping may relate them."""
    cases = []
    for suffix, contents, status, active, note in (
            ("A", (ALPHA_CONTENT, ALPHA_CONTENT_2), "identified", [ALPHA],
             "Neither error carries a chapter, but both contents are the catalogue's unit-fraction "
             "conversion, so a credible concept mapping relates them."),
            ("B", (NEUTRAL_CONTENT, BETA_CONTENT), "no_observed_weakness", [],
             "The unmapped errors share no topic. A shared absence of mapping is not a shared "
             "identity, so nothing is grouped.")):
        learner = f"U_9007{'1' if suffix == 'A' else '2'}0"
        sequence_id = f"DY8{10 if suffix == 'A' else 11}"
        errors = [problem(f"u1{index}", f"Pm_U{index}", day(1, index), False, content, None)
                  for index, content in enumerate(contents)]
        first = evidence(comments(1, 4), errors + five_correct(1))
        first_request = request(sequence_id, learner, 1, first, "initial")
        cases.append(case(f"SYN_UNMAPPED_{suffix}",
                          "unmapped_with_concept_mapping" if suffix == "A"
                          else "unmapped_stays_separate",
                          sequence_id, learner,
                          [timepoint(1, "initial", first_request,
                                     expectation(["moderate"], "moderate", status, active),
                                     {"engagement": "A=4, S=4: the moderate band.",
                                      "mastery": "Seven problems, five correct: the moderate band.",
                                      "knowledge_weakness": note})],
                          pair_group="unmapped", note=note))
    return cases


def refinement_not_recovery_case():
    learner, sequence_id = "U_900810", "DY812"
    errors = [problem(f"e1{index}", f"Pm_E{index}", day(1, index), False, content, CH1)
              for index, content in enumerate((ALPHA_CONTENT, BETA_CONTENT))]
    first_request = request(sequence_id, learner, 1, evidence(comments(1, 4),
                                                              errors + five_correct(1)), "initial")
    window_id = first_request["profile_scope"]["window_id"]
    previous = prior_profile(first_request, [
        item(CH1, "chapter", "Chapter 1: rates and units", [CH1],
             [ref(window_id, "e10"), ref(window_id, "e11")], day(1, 1))])
    second = evidence(comments(2, 4), [
        problem("e20", "Pm_E2", day(2, 0), False, ALPHA_CONTENT, CH1),
        problem("e21", "Pm_E3", day(2, 1), False, ALPHA_CONTENT_2, CH1)] + five_correct(2))
    second_request = request(sequence_id, learner, 2, second, "state_inheritance",
                             history=ledger(first_request), previous=previous)
    note = ("The new week shows the chapter difficulty is specifically the unit-fraction "
            "conversion, so the chapter item is refined into the concept. Refinement is a "
            "granularity change and must not be reported as a resolution.")
    return [case("SYN_REFINEMENT_NOT_RECOVERY", "parent_refinement_is_not_recovery", sequence_id,
                 learner,
                 [timepoint(1, "initial", first_request,
                            expectation(["moderate"], "moderate", "identified", [CH1]),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Seven problems, five correct: the moderate band.",
                             "knowledge_weakness": "Two unrelated errors in one chapter stay at "
                                                   "chapter level."}),
                  timepoint(2, "state_inheritance", second_request,
                            expectation(["moderate"], "moderate", "identified", [ALPHA],
                                        [["refined", [CH1], [ALPHA]]]),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Seven problems, five correct: the moderate band.",
                             "knowledge_weakness": note})], note=note)]


def residual_chapter_case():
    learner, sequence_id = "U_900910", "DY813"
    first = evidence(comments(1, 4), [
        problem("e10", "Pm_E0", day(1, 0), False, ALPHA_CONTENT, CH1),
        problem("e11", "Pm_E1", day(1, 1), False, ALPHA_CONTENT_2, CH1),
        problem("e12", "Pm_E2", day(1, 2), False, NEUTRAL_CONTENT, CH1),
        problem("e13", "Pm_E3", day(1, 3), False, GAMMA_CONTENT, CH1)] + five_correct(1))
    first_request = request(sequence_id, learner, 1, first, "initial")
    note = ("Two errors refine to the unit-fraction concept; two further independent errors in the "
            "same chapter are explained by neither child, so the chapter item survives beside it.")
    return [case("SYN_RESIDUAL_CHAPTER", "residual_chapter_beside_refinement", sequence_id, learner,
                 [timepoint(1, "initial", first_request,
                            expectation(["moderate"], "low", "identified", [ALPHA, CH1]),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Nine problems, five correct: accuracy 0.556 is the low "
                                        "band.",
                             "knowledge_weakness": note})], note=note)]


def catalogue_limit_case():
    learner, sequence_id = "U_901010", "DY814"
    content = ("Round 12.348 to two decimal places and explain when you would round the third "
               "digit up.")
    first = evidence(comments(1, 4), [
        problem("e10", "Pm_E0", day(1, 0), False, content, CH1),
        problem("e11", "Pm_E1", day(1, 1), False, content.replace("12.348", "7.995"), CH1)]
        + five_correct(1))
    first_request = request(sequence_id, learner, 1, first, "initial")
    note = ("Both errors are about rounding, which the catalogue only carries as a non-canonical "
            "proposal. The chapter judgement is kept and no identity is invented.")
    return [case("SYN_CATALOGUE_LIMIT", "no_identity_invented_beyond_the_catalogue", sequence_id,
                 learner,
                 [timepoint(1, "initial", first_request,
                            expectation(["moderate"], "moderate", "identified", [CH1]),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Seven problems, five correct: the moderate band.",
                             "knowledge_weakness": note})], note=note)]


def condition_edge_cases():
    """The same second week under three information edges."""
    cases = []
    plan = (("SYN_EDGE_STATELESS", "stateless", "stateless", "U_901110", "DY815",
             "no_observed_weakness", [], [],
             "Without the earlier week there is one error only, and a single error is not a "
             "candidate. The cross-week addition must not be reported from evidence that is not "
             "in the request."),
            ("SYN_EDGE_REBUILD", "raw_history_rebuild", "raw_history_rebuild", "U_901120",
             "DY816", "identified", [ALPHA], [["added", [], [ALPHA]]],
             "The raw ledger carries the earlier error, so the cross-week rule applies even "
             "without a previous profile."),
            ("SYN_EDGE_RECONSTRUCTION", "history_reconstruction", "history_reconstruction",
             "U_901130", "DY817", "identified", [ALPHA], [["added", [], [ALPHA]]],
             "The previous profile failed, but the ledger still supports the same state, rebuilt "
             "from raw evidence."))
    for case_id, scenario, mode, learner, sequence_id, status, active, operations, note in plan:
        first = evidence(comments(1, 4),
                         [problem("e10", "Pm_E0", day(1, 0), False, ALPHA_CONTENT, CH1)]
                         + five_correct(1))
        first_request = request(sequence_id, learner, 1, first, "initial")
        second = evidence(comments(2, 4),
                          [problem("e20", "Pm_E1", day(2, 0), False, ALPHA_CONTENT_2, CH1)]
                          + five_correct(2))
        failure = None
        if mode == "history_reconstruction":
            failure = {"failed_update_index": 1, "terminal_status": "schema_failure",
                       "code": "profile_schema_invalid",
                       "message": "The first timepoint produced no valid profile."}
        second_request = request(sequence_id, learner, 2, second, mode,
                                 history=None if mode == "stateless" else ledger(first_request),
                                 failure=failure)
        cases.append(case(case_id, scenario, sequence_id, learner,
                          [timepoint(1, "initial", first_request,
                                     expectation(["moderate"], "high", "no_observed_weakness"),
                                     {"engagement": "A=4, S=4: the moderate band.",
                                      "mastery": "Six problems, five correct: the high band.",
                                      "knowledge_weakness": "A single error is not a candidate."}),
                           timepoint(2, mode, second_request,
                                     expectation(["moderate"], "high", status, active, operations),
                                     {"engagement": "A=4, S=4: the moderate band.",
                                      "mastery": "Six problems, five correct: the high band.",
                                      "knowledge_weakness": note})],
                          pair_group="information_edge", note=note))
    return cases


def sparse_week_case():
    learner, sequence_id = "U_901210", "DY818"
    first = evidence(comments(1, 4),
                     [problem("e10", "Pm_E0", day(1, 0), False, ALPHA_CONTENT, CH1)]
                     + five_correct(1))
    first_request = request(sequence_id, learner, 1, first, "initial")
    previous = prior_profile(first_request, [], mastery="high")
    second = evidence(comments(2, 4), [
        problem("e20", "Pm_E1", day(2, 0), False, ALPHA_CONTENT_2, CH1),
        problem("g20", "Pm_G0", day(2, 1), True, NEUTRAL_CONTENT, CH2)])
    second_request = request(sequence_id, learner, 2, second, "state_inheritance",
                             history=ledger(first_request), previous=previous)
    note = ("Two distinct problems lock mastery, but knowledge weakness does not inherit that "
            "lock: the earlier single error and this week's error still meet the cross-week rule.")
    return [case("SYN_SPARSE_WEEK_KW", "sparse_week_locks_mastery_not_weakness", sequence_id,
                 learner,
                 [timepoint(1, "initial", first_request,
                            expectation(["moderate"], "high", "no_observed_weakness"),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Six problems, five correct: the high band.",
                             "knowledge_weakness": "A single error is not a candidate."}),
                  timepoint(2, "state_inheritance", second_request,
                            expectation(["moderate"], "insufficient_evidence", "identified",
                                        [ALPHA], [["added", [], [ALPHA]]]),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Two distinct problems: the fewer-than-five lock applies.",
                             "knowledge_weakness": note})], note=note)]


def text_support_case():
    learner, sequence_id = "U_901310", "DY819"
    confusion = ("I keep getting the unit fraction upside down: when I convert kilometres per hour "
                 "I multiply by 3600 instead of dividing, and I cannot tell which way round it "
                 "goes.")
    texts = comments(1, 3) + [text("c19", day(1, 3, 11), confusion)]
    first = evidence(texts, [problem("e10", "Pm_E0", day(1, 0), False, ALPHA_CONTENT, CH1)]
                     + five_correct(1))
    first_request = request(sequence_id, learner, 1, first, "initial")
    note = ("One real error plus the learner's own specific confusion about the same conversion "
            "supports the concept, which a single error alone would not.")
    return [case("SYN_TEXT_SUPPORTED_ADD", "text_plus_error_supports_concept", sequence_id, learner,
                 [timepoint(1, "initial", first_request,
                            expectation(["moderate"], "high", "identified", [ALPHA]),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Six problems, five correct: the high band.",
                             "knowledge_weakness": note})], note=note)]


def history_dedup_case():
    learner, sequence_id = "U_901410", "DY820"
    first = evidence(comments(1, 4),
                     [problem("e10", "Pm_E0", day(1, 0), False, ALPHA_CONTENT, CH1)]
                     + five_correct(1))
    first_request = request(sequence_id, learner, 1, first, "initial")
    window_id = first_request["profile_scope"]["window_id"]
    previous = prior_profile(first_request, [])
    # The same problem is attempted again in the second week: a different source event, not a
    # second copy of the first one.
    second = evidence(comments(2, 4),
                      [problem("e20", "Pm_E0", day(2, 0), False, ALPHA_CONTENT, CH1)]
                      + five_correct(2))
    second_request = request(sequence_id, learner, 2, second, "state_inheritance",
                             history=ledger(first_request), previous=previous)
    note = ("The same problem answered wrongly in both weeks is two source events, so the "
            "cross-week rule is met. The first week's event is counted once, not twice because it "
            "also appears in the ledger.")
    return [case("SYN_HISTORY_DEDUP", "one_source_event_counted_once", sequence_id, learner,
                 [timepoint(1, "initial", first_request,
                            expectation(["moderate"], "high", "no_observed_weakness"),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Six problems, five correct: the high band.",
                             "knowledge_weakness": "A single error is not a candidate."}),
                  timepoint(2, "state_inheritance", second_request,
                            expectation(["moderate"], "high", "identified", [ALPHA],
                                        [["added", [], [ALPHA]]]),
                            {"engagement": "A=4, S=4: the moderate band.",
                             "mastery": "Six problems, five correct: the high band.",
                             "knowledge_weakness": note})], note=note)]


def engagement_lock_case():
    learner, sequence_id = "U_901510", "DY821"
    first = evidence([], [problem("e10", "Pm_E0", day(1, 0), False, ALPHA_CONTENT, CH1),
                          problem("e11", "Pm_E1", day(1, 1), False, ALPHA_CONTENT_2, CH1)]
                     + five_correct(1))
    first_request = request(sequence_id, learner, 1, first, "initial")
    note = ("Rubric 2w v2: a week without usable text is judged on the behaviour channel, not "
            "locked. Seven distinct problems over four days is `some` volume with B>=3, so the "
            "band is the channel's moderate ceiling. Correctness never determines engagement, and "
            "only an empty week is `insufficient_evidence` — SYN_EMPTY_WEEK_CARRY covers that.")
    return [case("SYN_ENGAGEMENT_LOCK", "no_text_uses_the_behaviour_channel", sequence_id, learner,
                 [timepoint(1, "initial", first_request,
                            expectation(["moderate"], "moderate", "identified",
                                        [ALPHA]),
                            {"engagement": "No usable text: `some` non-text volume on B>=3 "
                                           "active days is the behaviour channel's moderate.",
                             "mastery": "Seven problems, five correct: the moderate band.",
                             "knowledge_weakness": "Two errors on one conversion refine the "
                                                   "chapter candidate to the concept."})],
                 note=note)]


def build_cases():
    cases = (refinability_pair() + cross_week_pair() + resolution_pair()
             + conflicting_evidence_case() + empty_week_case() + prior_correction_case()
             + unmapped_pair() + refinement_not_recovery_case() + residual_chapter_case()
             + catalogue_limit_case() + condition_edge_cases() + sparse_week_case()
             + text_support_case() + history_dedup_case() + engagement_lock_case())
    return deepcopy(cases)
