"""PR2: flat handle DTO, compact model requests, and deterministic v4 assembly."""
import copy
import json
import unittest

from jsonschema import Draft202012Validator

from learner_profiling.backends import output_json_schema, validate_runtime_config
from learner_profiling.dynamic_contracts import check_profile, decoding_schema, validate_record
from learner_profiling.dynamic_evaluation import assemble as assemble_request
from learner_profiling.dynamic_runner import generation_material, rules_profile, stage1_kw_mechanical
from learner_profiling.dynamic_synthetic import PROMPT, render_prompt
from learner_profiling.io import ROOT, encode, read_json, read_jsonl
from learner_profiling.synthetic import runtime_settings
from learner_profiling.v4_profile_walker import (AssembleError, FORBIDDEN_SCHEMA_KEYWORDS, GENERATION_DTO_VERSION, JUDGMENT_KEYS, assemble_profile, attach_compiled_profile, build_generation_context, compact_generation_request, compile_envelope, judgment_decoding_schema)

FIXTURES = ROOT / "tests/fixtures/phase2_dynamic"


def _dto(request, profile):
    context = build_generation_context(request)
    events = {(row["window_id"], row["event_id"]): handle
              for handle, row in context["event_handles"].items()}
    items = {item_id: handle for handle, item_id in context["item_handles"].items()}

    def refs(rows):
        return [events[(row["window_id"], row["event_id"])] for row in rows]

    def current(block):
        return {"level": block["level"], "confidence": block["confidence"],
                "rationale": block["rationale"], "evidence_refs": refs(block["evidence_refs"])}

    weakness = profile["knowledge_weakness"]
    return {
        "engagement": current(profile["engagement"]),
        "mastery": current(profile["mastery"]),
        "knowledge_weakness": {
            "status": weakness["status"], "rationale": weakness["rationale"],
            "evidence_refs": refs(weakness["evidence_refs"]),
            "examined_scope": weakness["examined_scope"],
            "active_items": [{
                "item_handle": items[item["item_id"]],
                "confidence": item["confidence"], "rationale": item["rationale"],
                "support_refs": refs(item["support_refs"]),
                "counter_evidence_refs": refs(item["counter_evidence_refs"]),
                "carried_without_new_evidence": item["carried_without_new_evidence"],
                "refined_from_item_handles": [items[value]
                                               for value in item["lineage"]["refined_from"]],
            } for item in weakness["active_items"]],
        },
        "kw_update_records": [{
            "operation": row["operation"],
            "source_item_handles": [items[value] for value in row["source_item_ids"]],
            "target_item_handles": [items[value] for value in row["target_item_ids"]],
            "reason": row["reason"], "support_refs": refs(row["support_refs"]),
            "counter_evidence_refs": refs(row["counter_evidence_refs"]),
        } for row in profile["kw_update_records"]],
    }, context


class CompileEnvelopeTest(unittest.TestCase):
    def test_envelope_is_still_canonical_v4(self):
        request = read_json(FIXTURES / "request_w1.json")
        envelope = compile_envelope(request)
        self.assertEqual(envelope["schema_version"], "learner_profile_v4")
        self.assertEqual(envelope["update_mode"], "initial")
        self.assertEqual(envelope["previous_profile_provenance"], {
            "source": "none", "previous_update_index": None})
        self.assertEqual(envelope["profile_scope"]["annotation_item"], "DY001_W1")
        self.assertEqual(rules_profile(request)["profile_scope"], envelope["profile_scope"])

    def test_state_inheritance_compiles_previous_provenance(self):
        request = read_json(FIXTURES / "request_w2.json")
        provenance = compile_envelope(request)["previous_profile_provenance"]
        self.assertEqual(provenance["source"], "same_condition_previous_profile")
        self.assertEqual(provenance["previous_update_index"],
                         request["previous_profile"]["provenance"]["update_index"])


class GenerationSchemaTest(unittest.TestCase):
    def test_schema_is_flat_and_every_object_has_an_exact_key_count(self):
        schema = judgment_decoding_schema(["uniqueItems"])
        self.assertEqual(schema["title"], GENERATION_DTO_VERSION)
        self.assertEqual(schema["required"], list(JUDGMENT_KEYS))

        def visit(value):
            if isinstance(value, dict):
                self.assertFalse(set(value) & set(FORBIDDEN_SCHEMA_KEYWORDS))
                if value.get("type") == "object":
                    count = len(value["properties"])
                    self.assertEqual(set(value["required"]), set(value["properties"]))
                    self.assertEqual(value["minProperties"], count)
                    self.assertEqual(value["maxProperties"], count)
                    self.assertIs(value["additionalProperties"], False)
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)
        visit(schema)
        self.assertNotIn("uniqueItems", json.dumps(schema))

    def test_nested_kw_update_records_is_rejected_by_plain_json_schema(self):
        request = read_json(FIXTURES / "request_w1.json")
        dto, _ = _dto(request, read_json(FIXTURES / "profile_w1.json"))
        validator = Draft202012Validator(judgment_decoding_schema())
        self.assertEqual(list(validator.iter_errors(dto)), [])
        dto["knowledge_weakness"]["kw_update_records"] = []
        errors = list(validator.iter_errors(dto))
        self.assertTrue(errors)
        self.assertTrue(any(error.validator in ("additionalProperties", "maxProperties")
                            for error in errors))

    def test_backend_switches_only_compile_known_fields_to_dto(self):
        config = {"decoding_schema_drop_keywords": ["uniqueItems"], "guided_backend": "xgrammar"}
        baseline = decoding_schema("output", ["uniqueItems"])
        self.assertEqual(output_json_schema(config, fallback=baseline), baseline)
        compiled = output_json_schema(dict(config, compile_known_fields=True), fallback=baseline)
        self.assertEqual(compiled["title"], GENERATION_DTO_VERSION)
        self.assertNotEqual(runtime_settings(config),
                            runtime_settings(dict(config, compile_known_fields=True)))


class HandleMappingTest(unittest.TestCase):
    def test_w1_and_w2_mapping_is_stable_ordered_and_does_not_mutate_input(self):
        for name in ("request_w1.json", "request_w2.json"):
            request = read_json(FIXTURES / name)
            frozen = copy.deepcopy(request)
            first = build_generation_context(request)
            second = build_generation_context(request)
            compact, context = compact_generation_request(request, first)
            self.assertEqual(first, second)
            self.assertEqual(context, first)
            self.assertEqual(request, frozen)
            self.assertEqual(len(set(context["event_handles"])), len(context["event_handles"]))
            self.assertEqual(len(set(context["item_handles"].values())), len(context["item_handles"]))
            self.assertEqual(context["item_handles"]["k0"],
                             request["concept_catalogue"]["items"][0]["item_id"])
            self.assertRegex(compact["concept_catalogue"]["items"][0]["item_id"], r"^k0$")
        w1 = read_json(FIXTURES / "request_w1.json")
        compact, _ = compact_generation_request(w1)
        self.assertEqual(compact["observed_evidence"]["text_events"][0]["event_id"], "e0")
        self.assertEqual(compact["observed_evidence"]["problem_attempt_events"][0]["event_id"], "e4")
        self.assertEqual(compact["observed_evidence"]["video_view_events"][0]["event_id"], "e14")
        self.assertEqual(compact["concept_catalogue"]["proposals"][0]["proposal_id"], "p0")

    def test_previous_profile_and_stage1_references_are_compressed(self):
        request = read_json(FIXTURES / "request_w2.json")
        augmented = copy.deepcopy(request)
        augmented["stage1_kw_mechanical"] = stage1_kw_mechanical(request)
        compact, _ = compact_generation_request(augmented)
        # Event concept_ids are deliberately left verbatim, so catalogue IDs survive
        # there; everywhere else a catalogue ID must have become a handle.
        outside_events = copy.deepcopy(compact)
        for evidence in [outside_events["observed_evidence"],
                         *[w["observed_evidence"]
                           for w in outside_events["history_evidence"]["windows"]]]:
            for group in ("text_events", "problem_attempt_events", "video_view_events"):
                for event in evidence[group]:
                    event.pop("concept_ids", None)
        text = encode(outside_events)
        for item in request["concept_catalogue"]["items"]:
            self.assertNotIn(item["item_id"], text)
        text = encode(compact)
        for _, evidence in [(request["profile_scope"]["window_id"], request["observed_evidence"]),
                            *[(w["window_id"], w["observed_evidence"])
                              for w in request["history_evidence"]["windows"]]]:
            for group in ("text_events", "problem_attempt_events", "video_view_events"):
                for event in evidence[group]:
                    self.assertNotIn(f'"event_id":"{event["event_id"]}"', text)
        material = generation_material(request, PROMPT, compile_known_fields=True)
        self.assertEqual(material["generation_context"], build_generation_context(request))

    def test_event_concept_tags_outside_the_catalogue_stay_verbatim(self):
        # Upstream MOOCCubeX tags events from a wider concept vocabulary than the
        # frozen per-course catalogue projection: DY069 carries K_时间复杂度_数学 on a
        # text event, which failed job 457214. Inside an event that field is raw
        # data and is copied through; elsewhere an unknown item is still fatal.
        request = read_json(FIXTURES / "request_w1.json")
        raw_tag = "K_时间复杂度_数学"
        tagged = copy.deepcopy(request)
        tagged["observed_evidence"]["text_events"][0]["concept_ids"] = [raw_tag]
        compact, _ = compact_generation_request(tagged)
        self.assertEqual(compact["observed_evidence"]["text_events"][0]["concept_ids"], [raw_tag])

        # Event concept_ids are opaque by position, not by whether the value happens
        # to be catalogued, so a catalogue ID on an event also stays verbatim. That
        # is the cost of the rule: the compression is given up for the whole field.
        catalogued = copy.deepcopy(request)
        known = request["concept_catalogue"]["items"][0]["item_id"]
        catalogued["observed_evidence"]["problem_attempt_events"][0]["concept_ids"] = [known]
        compact, _ = compact_generation_request(catalogued)
        self.assertEqual(
            compact["observed_evidence"]["problem_attempt_events"][0]["concept_ids"], [known])

        outside = copy.deepcopy(request)
        outside["concept_catalogue"]["items"][0]["source_chapter_ids"] = [raw_tag]
        with self.assertRaises(AssembleError) as caught:
            compact_generation_request(outside)
        self.assertEqual(caught.exception.code, "unknown_catalogue_item")

    def test_unknown_wrong_type_and_proposal_handles_are_auditable_failures(self):
        request = read_json(FIXTURES / "request_w1.json")
        dto, context = _dto(request, read_json(FIXTURES / "profile_w1.json"))
        cases = (("e999", "unknown_event_handle"),
                 ("p0", "generation_dto_schema_failure"))
        for handle, code in cases:
            damaged = copy.deepcopy(dto)
            damaged["engagement"]["evidence_refs"] = [handle]
            packed = attach_compiled_profile({"text": encode(damaged)}, request, context)
            self.assertFalse(packed["assembled"])
            self.assertEqual(packed["walker_error"]["code"], code)
        damaged = copy.deepcopy(dto)
        damaged["knowledge_weakness"]["active_items"][0]["item_handle"] = "p0"
        packed = attach_compiled_profile({"text": encode(damaged)}, request, context)
        self.assertEqual(packed["walker_error"]["code"], "generation_dto_schema_failure")
        damaged = copy.deepcopy(dto)
        damaged["engagement"]["evidence_refs"] = [7]
        with self.assertRaises(AssembleError):
            assemble_profile(request, damaged, context)


class DeterministicAssemblyTest(unittest.TestCase):
    def test_round_trip_projects_catalogue_and_computes_max_support_time(self):
        request = read_json(FIXTURES / "request_w1.json")
        source = read_json(FIXTURES / "profile_w1.json")
        dto, context = _dto(request, source)
        item = dto["knowledge_weakness"]["active_items"][0]
        item["support_refs"] = ["e4", "e5"]
        assembled, _ = assemble_profile(request, dto, context)
        active = assembled["knowledge_weakness"]["active_items"][0]
        canonical = {row["item_id"]: row for row in request["concept_catalogue"]["items"]}[
            active["item_id"]]
        self.assertEqual(active["label_text"], canonical["label_text"])
        self.assertEqual(active["granularity"], canonical["granularity"])
        self.assertEqual(active["lineage"]["parent_item_ids"], canonical["parent_item_ids"])
        self.assertEqual(active["last_supported_at"], "2026-01-05T09:45:00Z")
        self.assertEqual(validate_record(assembled, "output"), [])
        self.assertFalse(any(row["code"] == "last_supported_at_mismatch"
                             for row in check_profile(assembled, request)))

    def test_attach_preserves_raw_dto_and_reports_expansion_state(self):
        request = read_json(FIXTURES / "request_w1.json")
        dto, context = _dto(request, read_json(FIXTURES / "profile_w1.json"))
        packed = attach_compiled_profile({"text": "\n" + encode(dto), "raw_text": "raw",
                                          "token_ids": [1, 2]}, request, context)
        self.assertTrue(packed["assembled"])
        self.assertIsNone(packed["walker_error"])
        self.assertEqual(packed["raw_text"], "raw")
        self.assertEqual(json.loads(packed["judgments_text"]), dto)
        self.assertEqual(json.loads(packed["text"])["profile_scope"]["annotation_item"], "DY001_W1")
        truncated = attach_compiled_profile({"text": "{truncated"}, request, context)
        self.assertFalse(truncated["assembled"])
        self.assertIsNone(truncated["walker_error"])

class RuntimeFlagTest(unittest.TestCase):
    def test_non_boolean_flag_is_rejected(self):
        with tempfile_checkpoint() as config:
            config["compile_known_fields"] = "yes"
            with self.assertRaisesRegex(ValueError, "must be a boolean"):
                validate_runtime_config(config)

    def test_runtime_identity_rejects_stale_dto_metadata(self):
        with tempfile_checkpoint() as config:
            config.update({"compile_known_fields": True,
                           "generation_dto_version": GENERATION_DTO_VERSION,
                           "handle_encoding_version": "stale_handles"})
            with self.assertRaisesRegex(ValueError, "handle_encoding_version"):
                validate_runtime_config(config)


def tempfile_checkpoint():
    import json as json_lib
    import tempfile
    from contextlib import contextmanager
    from pathlib import Path

    @contextmanager
    def ctx():
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, tokenizer = root / "model", root / "tok"
            model.mkdir(); tokenizer.mkdir()
            payload = {"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"],
                       "quantization_config": {"bits": 8, "quant_method": "gptq"},
                       "text_config": {"hidden_size": 5120, "num_hidden_layers": 64,
                                       "intermediate_size": 17408}}
            (model / "config.json").write_text(json_lib.dumps(payload), encoding="utf-8")
            shard = model / "model.safetensors"; shard.write_bytes(b"fake")
            (tokenizer / "tokenizer.json").write_text("{}", encoding="utf-8")
            (tokenizer / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            yield {
                "model": str(model), "revision": "x", "tokenizer": str(tokenizer),
                "tokenizer_revision": "x", "chat_template": "x", "vllm_version": "x",
                "cuda_version": "x", "torch_version": "x", "guided_backend": "xgrammar",
                "quantization": "x", "dtype": "x",
                "batch_size": 1, "temperature": 0, "top_p": 1.0, "seed": 0,
                "max_tokens": 1, "max_model_len": 1, "tensor_parallel_size": 1,
                "model_family": "Qwen3.6-27B GPTQ 8-bit", "reasoning_parser": "qwen3",
                "reasoning_delimiter": "</think>", "engine_options": {},
                "chat_template_kwargs": {}, "decoding_schema_drop_keywords": ["uniqueItems"],
            }
    return ctx()


class JudgmentsPromptTest(unittest.TestCase):
    def test_prompt_describes_only_handles_and_dy058_operation_rule(self):
        text = render_prompt("state_inheritance", PROMPT)
        self.assertIn("source_item_handles=[]", text)
        self.assertIn('target_item_handles=["k13"]', text)
        self.assertIn("Only previous_profile.active_items may supply", text)
        self.assertIn("pN", text)
        self.assertIn("maximum event_time", text)
