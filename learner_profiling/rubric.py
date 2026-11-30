"""Offline synthetic-case oracle. Never used to substitute for LLM predictions."""
from datetime import datetime, timezone
from .assets import rule_kw


def _day(event):
    return datetime.fromisoformat(event["event_time"].replace("Z", "+00:00")).astimezone(timezone.utc).date()


def _usable_texts(row):
    seen, texts = set(), []
    for event in sorted(row["observed_evidence"]["text_events"], key=lambda item: (item["event_time"], item["event_id"])):
        if event["text"].strip() and event["text"] not in seen:
            texts.append(event)
        seen.add(event["text"])
    return texts


def counts(row, trivial_ids):
    evidence = row["observed_evidence"]
    trivial_ids = set(trivial_ids)
    texts = _usable_texts(row)
    substantive = [event for event in texts if len(event["text"]) >= 20]
    size = len(substantive)
    trivial = sum(event["event_id"] in trivial_ids for event in texts)
    if not texts:
        content = "none"
    elif trivial == len(texts):
        content = "non_contributory"
    elif trivial > len(texts) / 2:
        content = "shallow"
    else:
        content = "substantive"
    return {
        "content_class": content,
        "A": len({_day(event) for event in evidence["text_events"] + evidence["problem_attempt_events"]}),
        "B": len({_day(event) for events in evidence.values() for event in events}),
        "S": size,
        "L": sum(len(event["text"]) for event in substantive) / size if size else 0.0,
        "usable_text_count": len(texts),
    }


def engagement(row, trivial_ids):
    trivial_ids = set(trivial_ids)
    evidence = row["observed_evidence"]
    features = counts(row, trivial_ids)
    texts = _usable_texts(row)
    active, substantive, length = features["A"], features["S"], features["L"]
    if not texts or active == 0:
        return "insufficient_evidence"
    if features["content_class"] == "non_contributory":
        return "low" if active <= 2 else "moderate"
    if active >= 5 and substantive >= 12:
        level = 4
    elif (active >= 3 and substantive >= 6) or (active >= 5 and substantive >= 4):
        level = 3
    elif substantive >= 3:
        level = 2
    elif active == 1 and substantive <= 2:
        level = 0
    else:
        level = 1
    base = level
    if base == 1 and substantive >= 1 and length >= 500:
        level = 2
    interaction = (
        any(event["event_type"] == "reply" and event["event_id"] not in trivial_ids for event in texts)
        or any(event["watched_seconds"] > 0 for event in evidence["video_view_events"])
    )
    if interaction and not evidence["problem_attempt_events"]:
        if base == 2 and ((active >= 3 and substantive == 5) or (active >= 5 and substantive == 3)):
            level = 3
        elif base == 3 and active >= 5 and substantive == 11:
            level = 4
    if (active >= 3 and features["content_class"] == "shallow") or features["B"] == 1:
        level = min(level, 2)
    return ["very_low", "low", "moderate", "high", "very_high"][level]


def expected(row, trivial_ids):
    stats = row["deterministic_statistics"]["current_window"]
    mastery = "insufficient_evidence" if stats["unique_problem_count"] < 5 else (
        "high" if stats["problem_accuracy"] >= .8 else "moderate" if stats["problem_accuracy"] >= .6 else "low")
    status, labels = rule_kw(row)
    vocab = {item["label_id"] for item in row["canonical_weakness_labels"]}
    labels = labels & vocab
    if status == "identified" and not labels:
        status = "no_observed_weakness"
    return {"engagement": engagement(row, trivial_ids), "mastery": mastery,
            "knowledge_weakness": status, "labels": sorted(labels),
            "content_class": counts(row, trivial_ids)["content_class"]}
