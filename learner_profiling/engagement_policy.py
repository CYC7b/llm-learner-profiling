"""Engagement contract anchors; qualitative decisions are not replaced by an oracle.

The single-window rubric.py remains the oracle for archived v1 synthetic cases.
Here, admissible levels describe synthetic contract checks and Stage 1 mechanical
admissible sets. Membership is not a human judgement of rationale/content quality
and is not reference accuracy.
"""
from .rubric import counts, expected

POLICY_VERSION = "engagement_rubric_v2"

TWO_WEEK_POLICY_VERSION = "dynamic_annotation_rubric_2w_v2"
TWO_WEEK_POLICY_REVISION = "stage1_rules_2w_v2"
BEHAVIOUR_CEILING = "moderate"
SUBSTANTIAL_PROBLEMS, SUBSTANTIAL_SECONDS = 20, 1200
SOME_PROBLEMS, SOME_SECONDS = 5, 300


def admissible_levels(row, trivial_ids, *, monotonic_text=False):
    """Compute admissible engagement levels for single-window or two-week rules."""
    f = counts(row, trivial_ids)
    a, b, s, length = f["A"], f["B"], f["S"], f["L"]
    if not f["usable_text_count"] or a == 0:
        return ["insufficient_evidence"]
    if a == 2 and s >= 4:
        if monotonic_text and s >= 11:
            # A two-day window with >=11 qualifying texts permits either band;
            # the annotator still selects the final level from the evidence.
            return ["moderate", "high"]
        return ["moderate"]
    if f["content_class"] == "non_contributory":
        return ["low" if a <= 2 else "moderate"]
    if a >= 5 and s >= 12:
        levels = {"very_high"}
    elif (a >= 3 and s >= 6) or (a >= 5 and s >= 4):
        levels = {"high"}
    elif a >= 3 and 3 <= s <= 11 and (monotonic_text or a <= 4):
        # Under two-week monotonic text rules, at S>=3 more active days keep moderate
        # rather than reopening low.
        levels = {"moderate"}
    elif a == 1 and s <= 2:
        levels = {"very_low", "low"}
    elif a <= 2 and s <= 2:
        levels = {"low"}
    elif s <= 2:
        levels = {"low", "moderate"}
    else:
        # The statistical table deliberately leaves these combinations to
        # evidence-based judgement instead of equating S>=3 with moderate.
        levels = {"low", "moderate"}
    if "low" in levels and s >= 1 and length >= 500:
        levels.add("moderate")
    ev = row["observed_evidence"]
    trivial = set(trivial_ids)
    interaction = any(e["event_type"] == "reply" and e["event_id"] not in trivial
                      for e in ev["text_events"]) or any(e["watched_seconds"] > 0 for e in ev["video_view_events"])
    if interaction:
        if "moderate" in levels and ((a >= 3 and s == 5) or (a >= 5 and s == 3)):
            levels.add("high")
        if "high" in levels and a >= 5 and s == 11:
            levels.add("very_high")
    order = ["very_low", "low", "moderate", "high", "very_high"]
    if (a >= 3 and f["content_class"] == "shallow") or b == 1:
        levels = {order[min(order.index(level), 2)] for level in levels}
    return [level for level in order if level in levels]


def behaviour_counts(row):
    """The two non-text channels the week can still be observed through."""
    evidence = row["observed_evidence"]
    return {
        "unique_problem_count": len({event["problem_id"] for event
                                     in evidence["problem_attempt_events"]}),
        "watched_seconds": sum(event["watched_seconds"] for event
                               in evidence["video_view_events"]),
    }


def behaviour_volume(unique_problem_count, watched_seconds):
    """`some` reuses the five-problem floor that already gates mastery."""
    if unique_problem_count >= SUBSTANTIAL_PROBLEMS or watched_seconds >= SUBSTANTIAL_SECONDS:
        return "substantial"
    if unique_problem_count >= SOME_PROBLEMS or watched_seconds >= SOME_SECONDS:
        return "some"
    return "minimal"


def behaviour_levels(row, trivial_ids=()):
    """Rubric 2w v2 §1.2: with no substantive text, days carry the band and volume lifts it.

    Only an empty week is `insufficient_evidence`. Problem and video work are
    observed engagement, so they can no longer read as unobserved. The ceiling stays
    at `moderate` because the bands above it are defined by text that bears content,
    which this channel cannot show.
    """
    features = counts(row, trivial_ids)
    if not features["B"]:
        return ["insufficient_evidence"]
    stats = behaviour_counts(row)
    volume = behaviour_volume(stats["unique_problem_count"], stats["watched_seconds"])
    if volume == "minimal":
        return ["very_low"]
    if features["B"] >= 3 or (features["B"] == 2 and volume == "substantial"):
        return [BEHAVIOUR_CEILING]
    return ["low"]


def two_week_levels(row, trivial_ids=()):
    """Rubric 2w v2 §1: the text channel only speaks for a week that has substantive text."""
    if counts(row, trivial_ids)["S"] == 0:
        return behaviour_levels(row, trivial_ids)
    return admissible_levels(row, trivial_ids, monotonic_text=True)


def validate_case_expectation(case):
    """Keep all non-engagement expectations exact; validate declared discretion.

This accepts archived v1 cases too, without interpreting them under v2 rules.
"""
    baseline = expected(case["input"], case["trivial_ids"])
    if case.get("engagement_policy_version") is None:
        return baseline == case["expected"]
    if case["engagement_policy_version"] != POLICY_VERSION:
        return False
    options = admissible_levels(case["input"], case["trivial_ids"])
    actual = case["expected"]
    return (set(actual) == set(baseline)
            and all(actual[k] == baseline[k] for k in baseline if k != "engagement")
            and actual["engagement"] in options
            and case.get("admissible_engagement_levels") == options)


def reference_provenance(rows):
    del rows
    return "Gold provenance: human annotation. 人工逐项审核后接受。"
