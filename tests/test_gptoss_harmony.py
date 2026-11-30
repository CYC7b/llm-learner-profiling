"""Native budget/grammar/parser integration in the pinned environment, CPU only."""
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from learner_profiling import gptoss_harmony as harmony
from learner_profiling.backends import VLLMBackend
from learner_profiling.synthetic import runtime_settings


class ConfigurationTests(unittest.TestCase):
    def config(self):
        return harmony.configure({"model_identity": {"model_type": "gpt_oss"},
                                  "vllm_version": "0.28.0+cu129"})

    def test_native_config_and_incompatible_legacy_boundaries(self):
        config = self.config()
        harmony.validate(config)
        for key, value in (("reasoning_start_str", "<think>"),
                           ("reasoning_end_str", "assistantfinal"),
                           ("skip_special_tokens", True), ("vllm_version", "0.21.0+cu129"),
                           ("model_identity", {"model_type": "qwen3_5"})):
            changed = deepcopy(config)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                harmony.validate(changed)
            self.assertNotEqual(runtime_settings(changed), runtime_settings(config))

    def test_analysis_json_cannot_be_scored_as_final(self):
        tokenizer = SimpleNamespace(encode=lambda text, **kw: [8, 9])
        output = SimpleNamespace(text='{"status":"ready"}', token_ids=[4, 5, 6])
        with patch.object(harmony, "parser_for", side_effect=AssertionError("must not parse")), \
                patch.dict("sys.modules", {"openai_harmony": SimpleNamespace(HarmonyError=RuntimeError)}):
            self.assertEqual(harmony.channels(tokenizer, output)["text"], "")


def pinned_environment():
    try:
        return version("vllm") == "0.28.0+cu129"
    except PackageNotFoundError:
        return False


@unittest.skipUnless(pinned_environment(), "Requires pinned DICC vLLM 0.28 runtime")
class NativeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        model = Path(os.environ.get("GPTOSS_TOKENIZER", "/scr/user/caoyichen/models/gpt-oss-20b"))
        if not model.is_dir():
            raise unittest.SkipTest("Local GPT-OSS tokenizer required")
        cls.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)

    def setUp(self):
        from vllm.v1.sample import thinking_budget_state
        import importlib.util
        from learner_profiling.io import ROOT
        spec = importlib.util.spec_from_file_location("budget_fix", ROOT / "runtime_patches/gptoss_a100_vllm028/gptoss_thinking_budget_028.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.original_init = thinking_budget_state.ThinkingBudgetStateHolder._init_state_entry
        module.adapt_holder(thinking_budget_state.ThinkingBudgetStateHolder)
        self.addCleanup(setattr, thinking_budget_state.ThinkingBudgetStateHolder, "_init_state_entry", self.original_init)
        # Pinned-memory allocation needs a CUDA device even for CPU logits.
        # Disable only this CPU test's transfer optimization, not its logic.
        transfer = patch("vllm.utils.torch_utils.PIN_MEMORY", False)
        transfer.start()
        self.addCleanup(transfer.stop)

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def holder(self, budget, start=harmony.START, end=harmony.END, prompt=None):
        import torch
        from vllm.v1.sample.thinking_budget_state import ThinkingBudgetStateHolder
        reason = SimpleNamespace(reasoning_start_token_ids=self.ids(start), reasoning_end_token_ids=self.ids(end))
        holder = ThinkingBudgetStateHolder(reason, 1, 0, torch.device("cpu"), False)
        state = holder._init_state_entry(prompt or self.ids("<|start|>assistant"), budget)
        holder._state[0] = state
        return holder, state

    def test_structural_tag_and_native_answer_parsing(self):
        schema = {"type": "object", "properties": {"status": {"const": "ready"}},
                  "required": ["status"], "additionalProperties": False}
        params = harmony.structured_outputs(self.tokenizer, schema)
        tag = json.loads(params.structural_tag)
        self.assertIsNone(params.json)
        self.assertEqual(tag["format"]["elements"][-1]["begin"], harmony.END.split("assistant", 1)[1])
        self.assertEqual(tag["format"]["elements"][-1]["content"]["json_schema"], schema)
        for thought in ("Thoughts", 'A literal assistantfinal and {"fake":true}'):
            raw = harmony.START + thought + harmony.END + '{"status":"ready"}<|return|>'
            output = SimpleNamespace(text=raw, token_ids=self.ids(raw), finish_reason="stop")
            backend = VLLMBackend.__new__(VLLMBackend)
            backend.tokenizer = self.tokenizer
            packed = backend._pack_output(output, {"reasoning_output_mode": "harmony", "reasoning_delimiter": None})
            self.assertEqual(json.loads(packed["text"]), {"status": "ready"})
            self.assertEqual(packed["reasoning"], thought)
            self.assertEqual(packed["raw_text"], raw)

    def test_truncated_analysis_and_direct_final(self):
        for raw, answer in ((harmony.START + '{"status":"ready"}', ""),
                            (harmony.END.split("assistant", 1)[1] + '{"status":"ready"}<|return|>', '{"status":"ready"}')):
            with self.subTest(raw=raw):
                output = SimpleNamespace(text=raw, token_ids=self.ids(raw))
                self.assertEqual(harmony.channels(self.tokenizer, output)["text"], answer)

    def test_budget_forces_complete_transition_then_releases_answer(self):
        import torch
        holder, state = self.holder(3)
        output = self.ids(harmony.START) + [1000] * 3
        forced = []
        for expected in self.ids(harmony.END):
            holder.update_state([output], None)
            self.assertTrue(state["in_end"], state)
            logits = torch.zeros((1, len(self.tokenizer)))
            holder.apply_to_logits(logits, False, None)
            actual = logits[0].argmax().item()
            self.assertEqual(actual, expected)
            output.append(actual)
            forced.append(actual)
        holder.update_state([output], None)
        self.assertFalse(state["in_end"], state)
        logits = torch.zeros((1, len(self.tokenizer)))
        self.assertTrue(torch.equal(holder.apply_to_logits(logits, False, None), torch.zeros_like(logits)))
        self.assertEqual(forced, self.ids(harmony.END))

    def test_old_budget_misses_harmony_and_natural_end_is_unforced(self):
        old, old_state = self.holder(3, "<think>", "assistantfinal")
        old.update_state([self.ids(harmony.START) + [1000] * 20], None)
        self.assertEqual(old_state["check_count_down"], 3)
        self.assertEqual(old_state["force_index"], [])
        holder, state = self.holder(30)
        output = self.ids(harmony.START) + [1000] + self.ids(harmony.END)
        holder.update_state([output], None)
        self.assertFalse(state["in_end"])
        self.assertEqual(state["force_index"], [])

    def test_budget_when_prompt_already_contains_analysis(self):
        holder, state = self.holder(3, prompt=self.ids("<|start|>assistant" + harmony.START))
        holder.update_state([[1000] * 3], None)
        self.assertTrue(state["in_end"], state)
        self.assertEqual(state["force_index"], [0])

    def test_prefill_offset_exception_preserves_other_reasoning_models(self):
        holder, state = self.holder(3, "<think>", "</think>", self.ids("<think>"))
        original = self.original_init(holder, self.ids("<think>"), 3)
        self.assertEqual(state, original)


if __name__ == "__main__":
    unittest.main()
