"""Real vLLM 0.21/xgrammar matcher integration for the flat generation DTO.

Local developer environments may skip this module. DICC sets
REQUIRE_XGRAMMAR_INTEGRATION=1 and DICC_XGRAMMAR_RUNTIME_CONFIG to the pinned
target-model runtime JSON; in that mode a missing stack or tokenizer is fatal.
"""
import copy
import importlib.metadata
import json
import os
import types
import unittest
from pathlib import Path

from learner_profiling.io import read_json
from learner_profiling.v4_profile_walker import judgment_decoding_schema


def _valid_dto():
    attribute = {"level": "moderate", "confidence": "medium",
                 "rationale": "Observed evidence.", "evidence_refs": ["e0"]}
    return {
        "engagement": copy.deepcopy(attribute),
        "mastery": copy.deepcopy(attribute),
        "knowledge_weakness": {"status": "no_observed_weakness",
                               "rationale": "Examined all attempts.",
                               "evidence_refs": ["e0"],
                               "examined_scope": "All current attempts.",
                               "active_items": []},
        "kw_update_records": [],
    }


def _in_schema_order(value, schema):
    """Serialise the DTO in the schema's declared property order.

    Every DTO object is all-required with additionalProperties:false and
    minProperties == maxProperties, and xgrammar compiles that into a fixed key
    order. io.encode sorts keys, which produces an order the grammar refuses at
    the first nested object, so the fixture order is driven from the schema
    itself and stays correct if a block is ever reordered.
    """
    if isinstance(value, dict) and "properties" in schema:
        return {key: _in_schema_order(value[key], schema["properties"][key])
                for key in schema["properties"] if key in value}
    if isinstance(value, list) and "items" in schema:
        return [_in_schema_order(row, schema["items"]) for row in value]
    return value


class XgrammarIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        required = os.environ.get("REQUIRE_XGRAMMAR_INTEGRATION") == "1"
        try:
            import xgrammar  # noqa: F401
            from transformers import AutoTokenizer
            from vllm.sampling_params import SamplingParams, StructuredOutputsParams
            from vllm.v1.structured_output.backend_types import StructuredOutputOptions
            from vllm.v1.structured_output.backend_xgrammar import (
                XgrammarBackend, validate_xgrammar_grammar)
        except (ImportError, ModuleNotFoundError) as error:
            if required:
                raise AssertionError(f"required xgrammar integration stack is missing: {error}")
            raise unittest.SkipTest(f"xgrammar integration stack unavailable: {error}")

        versions = {"vllm": "0.21.0+cu129", "xgrammar": "0.2.5.post1"}
        actual = {name: importlib.metadata.version(name) for name in versions}
        if actual != versions:
            message = f"xgrammar integration needs {versions}, found {actual}"
            if required:
                raise AssertionError(message)
            raise unittest.SkipTest(message)

        config_path = os.environ.get("DICC_XGRAMMAR_RUNTIME_CONFIG")
        if not config_path or not Path(config_path).is_file():
            message = "DICC_XGRAMMAR_RUNTIME_CONFIG must name the pinned target runtime JSON"
            if required:
                raise AssertionError(message)
            raise unittest.SkipTest(message)
        runtime = read_json(config_path)
        tokenizer = AutoTokenizer.from_pretrained(
            runtime["tokenizer"], local_files_only=True,
            revision=runtime["tokenizer_revision"], trust_remote_code=False)
        tokenizer.chat_template = runtime["chat_template"]
        schema = judgment_decoding_schema()

        # Exercise the same request validation and XgrammarBackend.compile_grammar
        # path used by vLLM 0.21 production structured outputs.
        sampling = SamplingParams(
            temperature=0, structured_outputs=StructuredOutputsParams(json=schema))
        validate_xgrammar_grammar(sampling)
        structured_config = types.SimpleNamespace(disable_any_whitespace=False)
        vllm_config = types.SimpleNamespace(
            structured_outputs_config=structured_config, speculative_config=None)
        backend = XgrammarBackend(vllm_config, tokenizer, len(tokenizer))
        cls.backend = backend
        cls.option = StructuredOutputOptions.JSON
        cls.schema = schema
        cls.schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        cls.tokenizer = tokenizer

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "backend"):
            cls.backend.destroy()

    def _matcher(self):
        return self.backend.compile_grammar(self.option, self.schema_text)

    def _tokens(self, text):
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def test_valid_dto_reaches_matcher_eof_token_by_token(self):
        grammar = self._matcher()
        text = json.dumps(_in_schema_order(_valid_dto(), self.schema), ensure_ascii=False)
        for index, token in enumerate(self._tokens(text)):
            self.assertTrue(grammar.accept_tokens("valid", [token]), f"token {index} rejected")
        # A complete DTO is not EOF on its own: the grammar still admits trailing
        # whitespace until the stop token arrives, exactly as in generation.
        self.assertFalse(grammar.is_terminated(), "grammar terminated before the stop token")
        self.assertTrue(grammar.accept_tokens("valid", [self.tokenizer.eos_token_id]),
                        "stop token rejected after a complete DTO")
        self.assertTrue(grammar.is_terminated(), "valid DTO did not reach grammar EOF")

    def test_nested_kw_update_records_is_rejected_at_that_key(self):
        invalid = _in_schema_order(_valid_dto(), self.schema)
        # An extra key is appended last, after knowledge_weakness' own properties.
        invalid["knowledge_weakness"]["kw_update_records"] = []
        text = json.dumps(invalid, ensure_ascii=False)
        grammar = self._matcher()
        accepted = []
        rejected = None
        for index, token in enumerate(self._tokens(text)):
            if not grammar.accept_tokens("nested", [token]):
                rejected = index
                break
            accepted.append(token)
        self.assertIsNotNone(rejected, "nested kw_update_records was unexpectedly accepted")
        prefix = self.tokenizer.decode(accepted, skip_special_tokens=False)
        # Asserting a byte window would pin tokenizer boundaries rather than the
        # contract: minProperties == maxProperties means the only legal continuation
        # after the last declared property is "}", so this tokenizer refuses the
        # comma that would admit a sixth key before the key itself is reached. The
        # invariant is that the forbidden key never enters the accepted prefix,
        # while everything valid ahead of it does.
        self.assertIn('"knowledge_weakness"', prefix)
        self.assertNotIn('"kw_update_records"', prefix)
