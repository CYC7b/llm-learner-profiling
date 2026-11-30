"""vLLM parser plugin: constrain Muse's to=user answer as JSON.

The upstream Muse parser ends reasoning for tool handoff only. The profiling
pipeline has no tools: its schema must activate when to=user opens. The native
parser still owns extraction of the reasoning and answer channels.
"""
from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.muse_glimmer_reasoning_parser import MuseGlimmerReasoningParser


@ReasoningParserManager.register_module("muse_glimmer_json")
class MuseJSONReasoningParser(MuseGlimmerReasoningParser):
    @property
    def reasoning_start_str(self):
        return " to=self<|message|>"

    @property
    def reasoning_end_str(self):
        return " to=user<|message|>"

    def is_reasoning_end(self, input_ids):
        text = self.model_tokenizer.decode(input_ids, skip_special_tokens=False)
        # Scope to the current assistant turn and remove complete/open thoughts,
        # so a quoted header in a thought or older prompt cannot unlock JSON.
        remainder = self._scoped_turn(text)
        return "to=user<|message|>" in remainder

    def is_reasoning_end_streaming(self, input_ids, delta_ids):
        return self.is_reasoning_end(input_ids)
