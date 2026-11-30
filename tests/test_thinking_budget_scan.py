"""The incremental-scan patch leaves every thinking-budget decision of the pinned holder unchanged."""
import random
import unittest

from runtime_patches.thinking_budget_scan_028.thinking_budget_scan_028 import adapt_scan


def holder_class():
    try:
        from vllm.v1.sample.thinking_budget_state import ThinkingBudgetStateHolder
    except ImportError:  # local checkouts without vLLM; the DICC venv runs this test
        return None
    return ThinkingBudgetStateHolder


def trace(cls, start, end, budget, prompt, stream):
    holder = object.__new__(cls)
    holder.think_start_token_ids, holder.think_end_token_ids = start, end
    holder.in_spec_mode, holder.num_spec_tokens, holder.is_enabled = False, 0, True
    state = holder._init_state_entry(prompt, budget)
    output, steps = [], []
    for token in stream:
        output.append(token)
        state.update(output_tok_ids=output, spec_token_ids=[], in_spec_mode=False, force_index=[])
        holder._update_think_state(state)
        steps.append({k: v for k, v in state.items()
                      if k not in ("scan_offset", "output_tok_ids", "prompt_tok_ids")} | {"n": len(output)})
    return steps


def random_case(rng):
    start, end = rng.choice([([3], [4]), ([7, 8], [9, 10, 11]), ([5, 6], [6, 5])])
    vocab = list(range(1, 13))
    prompt = [rng.choice(vocab) for _ in range(rng.randint(0, 6))] + (start if rng.random() < 0.6 else [])
    stream = []
    while len(stream) < rng.randint(20, 300):
        r = rng.random()
        stream += start if r < 0.03 else end if r < 0.06 else [rng.choice(vocab)]
    return start, end, rng.choice([0, 1, 3, 8, 25, 60]), prompt, stream


class IncrementalScanTest(unittest.TestCase):
    def test_states_match_the_pinned_holder_step_by_step(self):
        original = holder_class()
        if original is None:
            self.skipTest("vLLM 0.28 is not installed here")

        class Patched(original):
            pass
        adapt_scan(Patched)
        self.assertTrue(getattr(Patched._update_think_state, "_incremental_scan_028", False))
        self.assertFalse(getattr(original._update_think_state, "_incremental_scan_028", False))
        rng = random.Random(20261015)
        for case in range(3000):
            start, end, budget, prompt, stream = random_case(rng)
            with self.subTest(case=case):
                self.assertEqual(trace(original, start, end, budget, prompt, stream),
                                 trace(Patched, start, end, budget, prompt, stream))


if __name__ == "__main__":
    unittest.main()
