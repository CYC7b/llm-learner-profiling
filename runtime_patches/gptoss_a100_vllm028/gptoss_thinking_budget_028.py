"""Correct native Harmony prefilled-analysis offsets in the pinned v0.28 holder."""
from functools import wraps

START_IDS = [200005, 35644, 200008]
END_IDS = [200007, 200006, 173781, 200005, 17196, 220, 200003, 4108, 200008]


def adapt_holder(implementation):
    original = implementation._init_state_entry
    if getattr(original, "_gptoss_harmony_prefill", False):
        return

    @wraps(original)
    def initialize(self, prompt_tok_ids, thinking_token_budget):
        state = original(self, prompt_tok_ids, thinking_token_budget)
        if (self.think_start_token_ids == START_IDS and self.think_end_token_ids == END_IDS
                and state["continue_thinking"]):
            # Upstream stores the last token of the start marker, while the
            # counting code subtracts the complete marker from this position.
            state["start_thinking"] -= len(START_IDS) - 1
        return state

    initialize._gptoss_harmony_prefill = True
    implementation._init_state_entry = initialize
