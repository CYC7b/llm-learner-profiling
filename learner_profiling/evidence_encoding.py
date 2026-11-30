"""Model-only evidence encodings for the compact generation request.

The canonical request, its handles, the walker and every durable record are unchanged;
only the user message the model reads is re-encoded. A prompt opts in with its heading,
and `expand_exercise_table` restores the exact compact payload, so no information is lost.
"""
import copy

EXERCISE_TABLE_V1 = "exercise_table_v1"
EVIDENCE_ENCODINGS = (EXERCISE_TABLE_V1,)
EVIDENCE_ENCODING_HEADING = f"## Evidence encoding: {EXERCISE_TABLE_V1}"
EVENT_GROUPS = ("text_events", "problem_attempt_events", "video_view_events")
# Per-exercise metadata repeated on every one of its problems; content stays per problem.
SHARED_EXERCISE_FIELDS = ("language", "location", "title")


def _evidence_windows(payload):
    yield payload["observed_evidence"]
    for window in (payload.get("history_evidence") or {}).get("windows") or []:
        yield window["observed_evidence"]


def encode_exercise_table(payload):
    """Drop handle-copy source keys and list shared exercise metadata once per window."""
    payload = copy.deepcopy(payload)
    for evidence in _evidence_windows(payload):
        if "exercises" in evidence:
            raise ValueError("observed_evidence already has an exercises key")
        for group in EVENT_GROUPS:
            for event in evidence.get(group) or []:
                # Compact requests set source_event_key to local:<handle>; nothing else is dropped.
                if event.get("source_event_key") != f"local:{event['event_id']}":
                    raise ValueError(f"{event['event_id']}: source_event_key is not its local handle")
                del event["source_event_key"]
        exercises = {}
        for event in evidence.get("problem_attempt_events") or []:
            metadata = event.get("problem_metadata")
            if metadata is None:
                continue
            if "exercise_id" not in metadata:
                raise ValueError(f"{event['event_id']}: problem_metadata has no exercise_id")
            shared = {field: metadata.pop(field) for field in SHARED_EXERCISE_FIELDS if field in metadata}
            if exercises.setdefault(metadata["exercise_id"], shared) != shared:
                raise ValueError(f"{metadata['exercise_id']}: exercise metadata differs within a window")
        evidence["exercises"] = exercises
    return payload


def expand_exercise_table(payload):
    """Inverse of encode_exercise_table, for audits and the lossless round-trip check."""
    payload = copy.deepcopy(payload)
    for evidence in _evidence_windows(payload):
        exercises = evidence.pop("exercises")
        for group in EVENT_GROUPS:
            for event in evidence.get(group) or []:
                event["source_event_key"] = f"local:{event['event_id']}"
        for event in evidence.get("problem_attempt_events") or []:
            metadata = event.get("problem_metadata")
            if metadata is not None:
                metadata.update(exercises[metadata["exercise_id"]])
    return payload
