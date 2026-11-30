"""W2 messages that begin with the byte-identical W1 request, for prefix-cache reuse.

A W2 prompt file opts in with W2_TURN_HEADING. Its messages are then
[W1 system, W1 user, W2 instructions, W2 payload]: the first two are the frozen W1
messages, so the W2 token sequence begins with the W1 prompt and can hit the same
round's prefix cache. The W2 payload omits the history window's observed_evidence,
which is byte-identical to the W1 payload's and is read from the prefix instead.
"""
import copy

from .io import encode, loads

W1_PREFIX_V1 = "w1_prefix_v1"
W1_PREFIX_MODES = (W1_PREFIX_V1,)
W2_TURN_HEADING = f"## Week-2 turn: {W1_PREFIX_V1}"


def check_prefix(prefix):
    messages = prefix.get("messages") if isinstance(prefix, dict) else None
    if (not isinstance(messages, list) or [m.get("role") for m in messages] != ["system", "user"]
            or not isinstance(prefix.get("generation_context"), dict)):
        raise ValueError("A W2 turn needs the frozen W1 system/user messages and their generation context")
    return messages


def omit_shared_history(payload, w1_payload):
    """Drop the history window evidence the W1 prefix already carries, after proving it is identical."""
    payload = copy.deepcopy(payload)
    window_id = w1_payload["profile_scope"]["window_id"]
    shared = [window for window in (payload.get("history_evidence") or {}).get("windows") or []
              if window["window_id"] == window_id]
    if len(shared) != 1 or shared[0].get("observed_evidence") != w1_payload["observed_evidence"]:
        raise ValueError(f"{window_id}: W2 history evidence is not the W1 request's observed_evidence")
    del shared[0]["observed_evidence"]
    return payload


def w2_turn_messages(prefix, instructions, payload):
    messages = check_prefix(prefix)
    payload = omit_shared_history(payload, loads(messages[1]["content"]))
    return [*copy.deepcopy(messages), {"role": "user", "content": instructions},
            {"role": "user", "content": encode(payload)}]
