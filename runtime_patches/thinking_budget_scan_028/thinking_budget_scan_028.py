"""Incremental end-of-thinking scans for vLLM 0.28's ThinkingBudgetStateHolder (speed only).

The pinned holder rescans every request's whole output, as a fresh Python list slice, at every
decode step until the end marker appears: quadratic in the thinking length. Nemotron 3.5
Lightning thinks ~17k tokens per request, and job 486323 decoded ~300 tokens/s at 64 sequences
against ~2,660 tokens/s without a thinking budget (benchmark 486830). After each update this
moves ``scan_offset`` - used only by these scans, and reset to the output length whenever a
thinking section ends - past tokens already scanned without a match, keeping one marker length of
overlap. Any later match must include a new token, so detected positions, counts and forcing are
unchanged; only already-scanned tokens are skipped.
"""
from functools import wraps
from importlib.metadata import version

EXPECTED_VERSION = "0.28.0+cu129"


def adapt_scan(implementation):
    original = implementation._update_think_state
    if getattr(original, "_incremental_scan_028", False):
        return

    @wraps(original)
    def update(self, state):
        original(self, state)
        if state.get("thinking_token_budget", -1) == -1:
            return
        if state["start_thinking"] == -1 or state["end_thinking"] == -1:
            overlap = max(len(self.think_start_token_ids), len(self.think_end_token_ids)) - 1
            scanned = len(state.get("output_tok_ids", [])) - overlap
            state["scan_offset"] = max(state.get("scan_offset", 0), scanned)

    update._incremental_scan_028 = True
    implementation._update_think_state = update


def activate():
    if version("vllm") != EXPECTED_VERSION:
        raise ValueError("Installed vLLM differs from the version this patch was written for")
    from vllm.v1.sample import thinking_budget_state
    adapt_scan(thinking_budget_state.ThinkingBudgetStateHolder)
