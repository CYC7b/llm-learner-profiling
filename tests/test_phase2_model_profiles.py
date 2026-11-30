"""Model-swap guards and vLLM plumbing; these tests never load a GPU model."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from learner_profiling.backends import VLLMBackend, validate_runtime_config
from learner_profiling.io import ROOT, read_json, write_json
from learner_profiling.model_profiles import (
    ACTIVE_COMPARISON_PROFILES, MUSE_PLUGIN, PROFILES, QWEN_GGUF_PROFILE,
    QWEN38_AWQ_PROFILE, quantization_bits)
from learner_profiling.synthetic import runtime_settings
from learner_profiling.v4_profile_walker import (
    GENERATION_DTO_VERSION, HANDLE_ENCODING_VERSION)
from scripts.build_model_profile_config import derive
from scripts.smoke_model_profile import probe_config


# Actual upstream architecture values, independent of the deployment presets.
CHECKPOINTS = {
    "gemma4-31b-it-int8": {
        "model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {"hidden_size": 5376, "num_hidden_layers": 60, "intermediate_size": 21504},
        "quantization_config": {"quant_method": "compressed-tensors", "config_groups": {
            "group_0": {"weights": {"num_bits": 8, "type": "int", "group_size": 32}}}, "ignore": ["lm_head"]},
    },
    "muse-glimmer-30b-int8": {
        "model_type": "muse_glimmer", "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": {"hidden_size": 6656, "num_hidden_layers": 52, "intermediate_size": 19968},
        "quantization_config": {"quant_method": "auto-round", "bits": 8, "group_size": -1,
            "sym": True, "packing_format": "auto_round:auto_gptq", "data_type": "int",
            "autoround_version": "0.15.0", "extra_config": {".*self_attn\\.q_proj.*": {"bits": 16}}},
    },
    "granite4.2-30b-fp8": {
        "model_type": "granite", "architectures": ["GraniteForCausalLM"],
        "hidden_size": 4096, "num_hidden_layers": 64, "intermediate_size": 32768,
        "quantization_config": {"quant_method": "compressed-tensors", "config_groups": {
            "group_0": {"weights": {"num_bits": 8, "type": "float", "strategy": "channel"},
                        "input_activations": {"num_bits": 8, "type": "float", "dynamic": True}}}},
    },
}
FOUR_BIT_CHECKPOINTS = {
    # cyankiwi e5cc0400: AWQ algorithm, asymmetric packed INT4 CT storage.
    "qwen3.6-27b-awq-int4": {
        "model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {"hidden_size": 5120, "num_hidden_layers": 64, "intermediate_size": 17408},
        "quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized",
            "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "int",
                "group_size": 32, "strategy": "group", "symmetric": False}}}},
    },
    # Upstream configs checked at 52f3f65 (Gemma) and 7da0cde2 (Muse).
    "gemma4-31b-it-qat-int4": {
        "model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {"hidden_size": 5376, "num_hidden_layers": 60, "intermediate_size": 21504},
        "quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized",
            "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "int",
                "group_size": 32, "strategy": "group", "symmetric": True}}}},
    },
    "muse-glimmer-30b-int4": {
        "model_type": "muse_glimmer", "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": {"hidden_size": 6656, "num_hidden_layers": 52, "intermediate_size": 19968},
        "quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized",
            "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "int",
                "group_size": 128, "strategy": "group", "symmetric": True}}}},
    },
}
VERSIONS = {"vllm_version": "0.28.0+cu129", "torch_version": "2.13.0+cu129", "cuda_version": "12.9"}
# Mirror the current PR6/FP8 run's settings without depending on ignored results/
# artifacts or on a DICC installation to run these tests in a fresh checkout.
SOURCE = {
    "model_family": "Qwen3.6-27B GPTQ 8-bit", "model": "/fixture/source-qwen",
    "revision": "source-commit", "quantization": "gptq_marlin", "dtype": "bfloat16",
    "tensor_parallel_size": 1, "vllm_version": "0.21.0+cu129",
    "torch_version": "2.11.0+cu129", "cuda_version": "12.9", "guided_backend": "xgrammar",
    "transformers_version": "source-runtime-version", "lm_format_enforcer_version": "source-runtime-version",
    "temperature": 0, "top_p": 1.0, "seed": 20261004,
    "max_tokens": 49152, "max_model_len": 131072, "batch_size": 80,
    "thinking_token_budget": 16384, "reasoning_parser": "qwen3",
    "reasoning_delimiter": "</think>", "chat_template_kwargs": {"enable_thinking": True},
    "engine_options": {"kv_cache_dtype": "fp8_e5m2", "max_num_seqs": 16,
                       "max_num_batched_tokens": 8192, "gpu_memory_utilization": 0.95,
                       "enable_chunked_prefill": True, "enable_prefix_caching": True,
                       "trust_remote_code": False, "limit_mm_per_prompt": {"image": 0, "video": 0}},
    "decoding_schema_drop_keywords": ["uniqueItems"], "compile_known_fields": True,
    "generation_dto_version": GENERATION_DTO_VERSION,
    "handle_encoding_version": HANDLE_ENCODING_VERSION,
    "prompt_path": "prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/index.json",
    "templates_path": "fixture-requests.jsonl",
    "conditions": ["dynamic_llm"], "planned_sequences": 100, "planned_slots": 200,
    "authorization": {"source_model_only": True}, "run_id": "source_fp8_run",
}


class ModelProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = deepcopy(SOURCE)

    def checkpoint(self, name, payload=None):
        root = self.root / name
        root.mkdir()
        write_json(root / "config.json", payload or CHECKPOINTS[name])
        write_json(root / "tokenizer.json", {})
        write_json(root / "tokenizer_config.json", {})
        (root / "chat_template.jinja").write_text("{{ messages | tojson }}", encoding="utf-8")
        (root / "model.safetensors").write_bytes(b"fixture-weight-shard")
        return root

    def config(self, name):
        return derive(self.source, self.checkpoint(name), name, "pinned-commit", VERSIONS)

    def test_three_swaps_preserve_current_experiment_and_leave_source_unchanged(self):
        before = deepcopy(self.source)
        for name in CHECKPOINTS:
            with self.subTest(name=name):
                config = self.config(name)
                validate_runtime_config(config)
                for key in ("max_tokens", "max_model_len", "seed", "temperature", "top_p", "batch_size",
                            "thinking_token_budget", "compile_known_fields",
                            "prompt_path", "templates_path", "planned_slots", "conditions"):
                    self.assertEqual(config.get(key), self.source.get(key), key)
                self.assertEqual(config["engine_options"]["kv_cache_dtype"], "fp8_e5m2")
                self.assertEqual(config["engine_options"]["max_num_seqs"], 1)
                self.assertEqual(config["model_identity"]["quantization_bits"], 8)
                self.assertIsNone(config["authorization"])
                self.assertNotIn("transformers_version", config)
                self.assertNotIn("lm_format_enforcer_version", config)
                self.assertNotEqual(runtime_settings(config), runtime_settings(self.source))
        self.assertEqual(self.source, before)

    def test_muse_override_changes_loader_metadata_only_and_preserves_mixed_precision(self):
        config = self.config("muse-glimmer-30b-int8")
        original = read_json(Path(config["model"]) / "config.json")["quantization_config"]
        override = config["engine_options"]["hf_overrides"]["quantization_config"]
        self.assertEqual(original["quant_method"], "auto-round")
        self.assertEqual(override, {**original, "quant_method": "gptq", "desc_act": False})
        self.assertEqual(config["quantization"], "gptq")
        self.assertTrue(config["engine_options"]["language_model_only"])
        self.assertEqual(config["reasoning_parser"], "muse_glimmer_json")
        self.assertEqual(config["reasoning_start_str"], " to=self<|message|>")
        self.assertEqual(config["reasoning_parser_plugin"], str(MUSE_PLUGIN.relative_to(ROOT)))
        self.assertIn("current_date", config["chat_template_kwargs"])

    def test_explicit_int4_candidates_preserve_fp8_and_experiment_budgets(self):
        for name, payload in FOUR_BIT_CHECKPOINTS.items():
            with self.subTest(profile=name):
                model = self.checkpoint(name, payload)
                config = derive(self.source, model, name, "pinned-int4-commit", VERSIONS)
                validate_runtime_config(config)
                self.assertEqual(config["model_identity"]["quantization_bits"], 4)
                self.assertEqual(config["quantization"], "compressed-tensors")
                self.assertEqual(config["engine_options"]["kv_cache_dtype"], "fp8_e5m2")
                self.assertNotIn("hf_overrides", config["engine_options"])
                for key in ("seed", "max_tokens", "max_model_len", "thinking_token_budget",
                            "prompt_path", "templates_path"):
                    self.assertEqual(config[key], self.source[key])
                if name.startswith("muse"):
                    self.assertEqual(config["reasoning_parser"], "muse_glimmer_json")
                    self.assertEqual(config["reasoning_parser_plugin"], str(MUSE_PLUGIN.relative_to(ROOT)))
                    self.assertEqual(config["chat_template_kwargs"]["current_date"], "2026-10-04")

    def test_int8_weights_cannot_be_relabelled_as_int4(self):
        for name, payload in FOUR_BIT_CHECKPOINTS.items():
            with self.subTest(profile=name):
                wrong = deepcopy(payload)
                wrong["quantization_config"]["config_groups"]["group_0"]["weights"]["num_bits"] = 8
                model = self.checkpoint(name, wrong)
                with self.assertRaisesRegex(ValueError, "declared 4-bit"):
                    derive(self.source, model, name, "commit", VERSIONS)

    def test_qwen_awq_rejects_other_packing_and_group_parameters(self):
        name = "qwen3.6-27b-awq-int4"
        for field, value in (("format", "gptq"), ("group_size", 128), ("symmetric", True)):
            with self.subTest(field=field):
                payload = deepcopy(FOUR_BIT_CHECKPOINTS[name])
                quant = payload["quantization_config"]
                if field == "format":
                    quant[field] = value
                else:
                    quant["config_groups"]["group_0"]["weights"][field] = value
                model = self.checkpoint(name + "-" + field, payload)
                with self.assertRaisesRegex(ValueError, "incorrect"):
                    derive(self.source, model, name, "commit", VERSIONS)

    def test_qwen_awq_accepts_only_native_mtp_one_or_two_tokens(self):
        from learner_profiling.model_profiles import validate_model_profile
        name = "qwen3.6-27b-awq-int4"
        model = self.checkpoint(name + "-mtp", FOUR_BIT_CHECKPOINTS[name])
        config = derive(self.source, model, name, "commit", VERSIONS)
        model_config = read_json(model / "config.json")
        validate_model_profile(config, model_config)
        for tokens in (1, 2):
            accepted = deepcopy(config)
            accepted["engine_options"]["speculative_config"] = {"method": "mtp", "num_speculative_tokens": tokens}
            validate_model_profile(accepted, model_config)
        for spec in ({"method": "ngram", "num_speculative_tokens": 1, "prompt_lookup_max": 4},
                     {"method": "ngram_gpu", "num_speculative_tokens": 2},
                     {"method": "eagle", "num_speculative_tokens": 1},
                     {"method": "mtp", "num_speculative_tokens": 3},
                     {"method": "mtp", "num_speculative_tokens": 0},
                     {"method": "mtp", "num_speculative_tokens": True},
                     {"method": "mtp", "num_speculative_tokens": 1, "model": "old-qwen-draft"},
                     {"model": "old-qwen-draft"}, {"method": "mtp"}, "mtp", None):
            rejected = deepcopy(config)
            rejected["engine_options"]["speculative_config"] = spec
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                validate_model_profile(rejected, model_config)
        other = self.config("muse-glimmer-30b-int8")
        other["engine_options"]["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 1}
        with self.assertRaisesRegex(ValueError, "native MTP"):
            validate_model_profile(other, read_json(Path(other["model"]) / "config.json"))

    def test_primary_qwen_selection_names_new_weights_and_retires_int8(self):
        selection = read_json(ROOT / "configs/comparison_models.json")
        primary = selection["primary_baseline"]
        self.assertEqual(primary["profile"], "qwen3.6-27b-awq-int4")
        self.assertEqual(primary["repository"], "cyankiwi/Qwen3.6-27B-AWQ-INT4")
        self.assertEqual(primary["revision"], "e5cc0400fb2403c437c2c40a7c52fb5ae93fda18")
        self.assertIn(primary["replaces_profile"], selection["retired_checkpoint_profiles"])
        self.assertEqual(PROFILES[primary["profile"]]["quantization"], "compressed-tensors")

    def test_unified_checkpoint_swap_replaces_model_identity_and_clears_gpu_gates(self):
        source = deepcopy(self.source)
        source["unified_runtime"] = {
            "model_key": "qwen3.6-27b-w8a16-gptq",
            "gpu_validated": True, "context_capacity_validated": True,
            "gptoss_a100": {"source_only": True}}
        name = "qwen3.6-27b-awq-int4"
        model = self.checkpoint(name, FOUR_BIT_CHECKPOINTS[name])
        config = derive(source, model, name, "pinned-commit", VERSIONS)
        validate_runtime_config(config)
        self.assertEqual(source["unified_runtime"]["model_key"], "qwen3.6-27b-w8a16-gptq")
        self.assertEqual(config["unified_runtime"]["model_key"], name)
        self.assertFalse(config["unified_runtime"]["gpu_validated"])
        self.assertFalse(config["unified_runtime"]["context_capacity_validated"])
        self.assertNotIn("gptoss_a100", config["unified_runtime"])
        self.assertEqual(config["engine_options"]["attention_config"], {
            "backend": "FLASHINFER", "disable_flashinfer_q_quantization": True})

    def test_bad_models_formats_and_runtimes_cannot_be_declared_as_supported(self):
        for name in CHECKPOINTS:
            for mutation in ("size", "bits", "format"):
                with self.subTest(name=name, mutation=mutation):
                    payload = deepcopy(CHECKPOINTS[name])
                    if mutation == "size":
                        payload.get("text_config", payload)["num_hidden_layers"] = 1
                    elif mutation == "bits":
                        quant = payload["quantization_config"]
                        if "config_groups" in quant:
                            quant["config_groups"]["group_0"]["weights"]["num_bits"] = 4
                        else:
                            quant["bits"] = 4
                    else:
                        payload["quantization_config"]["quant_method"] = "fp8"
                    model = self.checkpoint(name + "-" + mutation, payload)
                    with self.assertRaises(ValueError):
                        derive(self.source, model, name, "commit", VERSIONS)
        model = self.checkpoint("gemma4-31b-it-int8")
        with self.assertRaisesRegex(ValueError, "0.28"):
            derive(self.source, model, "gemma4-31b-it-int8", "commit", {**VERSIONS, "vllm_version": "0.21.0+cu129"})
        source = deepcopy(self.source)
        source["engine_options"]["kv_cache_dtype"] = "auto"
        with self.assertRaisesRegex(ValueError, "FP8 KV"):
            derive(source, model, "gemma4-31b-it-int8", "commit", VERSIONS)

    def test_quantization_groups_are_checked_instead_of_trusting_a_bits_label(self):
        self.assertEqual(quantization_bits(CHECKPOINTS["granite4.2-30b-fp8"]["quantization_config"]), 8)
        quant = deepcopy(CHECKPOINTS["gemma4-31b-it-int8"]["quantization_config"])
        quant["bits"] = 8
        quant["config_groups"]["another"] = {"weights": {"num_bits": 4}}
        self.assertIsNone(quantization_bits(quant))
        self.assertIsNone(quantization_bits({"quant_method": "compressed-tensors"}))
        for malformed in (None, {}, {"num_bits": True}):
            self.assertIsNone(quantization_bits({"quant_method": "compressed-tensors",
                                                "config_groups": {"g": {"weights": malformed}}}))

    def test_missing_reasoning_plugin_is_rejected(self):
        muse = self.config("muse-glimmer-30b-int8")
        muse["reasoning_parser_plugin"] = "runtime_patches/missing_plugin.py"
        with self.assertRaisesRegex(ValueError, "plugin not found"):
            validate_runtime_config(muse)

    def test_fp8_guidance_and_loader_settings_cannot_be_silently_overridden(self):
        config = self.config("muse-glimmer-30b-int8")
        mutations = [dict(config, skip_special_tokens=True), dict(config, reasoning_output_mode="delimiter"),
                     dict(config, quantization="compressed-tensors")]
        for key, value in (("kv_cache_dtype", "bfloat16"), ("language_model_only", False),
                           ("hf_overrides", {"quantization_config": {"bits": 4}}),
                           ("speculative_config", {"model": "old-qwen-draft"})):
            changed = deepcopy(config)
            changed["engine_options"][key] = value
            mutations.append(changed)
        for changed in mutations:
            with self.subTest(changed=changed["engine_options"]), self.assertRaises(ValueError):
                validate_runtime_config(changed)

    def test_new_reasoning_semantics_invalidate_receipts(self):
        config = self.config("gemma4-31b-it-int8")
        settings = runtime_settings(config)
        for key, value in (("reasoning_start_str", "<think>"), ("reasoning_end_str", "</think>"),
                           ("skip_special_tokens", True), ("reasoning_output_mode", "delimiter"),
                           ("reasoning_parser_plugin", "edited.py")):
            self.assertNotEqual(settings, runtime_settings({**config, key: value}), key)

    def test_unified_profile_allows_only_pinned_flashinfer_bf16_queries(self):
        name = "gemma4-31b-it-qat-int4"
        config = derive(self.source, self.checkpoint(name, FOUR_BIT_CHECKPOINTS[name]), name, "commit", VERSIONS)
        config["vllm_version"] = "0.28.0+cu129"
        config["unified_runtime"] = {"model_key": config["model_profile"]}
        config["engine_options"]["attention_config"] = {"backend": "FLASHINFER", "disable_flashinfer_q_quantization": True}
        validate_runtime_config(config)
        for field, value in (("attention_config", {"backend": "TRITON_ATTN"}),
                             ("kv_cache_dtype", "fp8_e4m3"),
                             ("hf_overrides", {"quantization_config": {"bits": 8}})):
            changed = deepcopy(config)
            changed["engine_options"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_runtime_config(changed)

    def test_stage1_revision_pins_code_and_invalidates_old_runtime_receipts(self):
        from learner_profiling.engagement_policy import TWO_WEEK_POLICY_REVISION
        from scripts.prepare_unified_model_configs import fresh_runtime
        name = "gemma4-31b-it-qat-int4"
        config = derive(self.source, self.checkpoint(name, FOUR_BIT_CHECKPOINTS[name]),
                        name, "commit", VERSIONS)
        config["vllm_version"] = "0.28.0+cu129"
        config["unified_runtime"] = {"model_key": name}
        config["engine_options"]["attention_config"] = {
            "backend": "FLASHINFER", "disable_flashinfer_q_quantization": True}
        old_settings = runtime_settings(config)
        frozen = fresh_runtime(config, name, {})
        config["unified_runtime"]["stage1_rule_revision"] = frozen["unified_runtime"]["stage1_rule_revision"]
        self.assertEqual(config["unified_runtime"]["stage1_rule_revision"], TWO_WEEK_POLICY_REVISION)
        validate_runtime_config(config)
        self.assertNotEqual(runtime_settings(config), old_settings)
        for field, value in (("stage1_rule_revision", "old_rule"),):
            changed = deepcopy(config)
            changed["unified_runtime"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Stage 1"):
                validate_runtime_config(changed)

    def test_engine_and_sampling_use_correct_boundaries_and_worker_plugin(self):
        for name in CHECKPOINTS:
            with self.subTest(name=name):
                config = self.config(name)
                backend = VLLMBackend.__new__(VLLMBackend)
                backend.engine = None
                backend.tokenizer = object()
                backend.template_kwargs = config["chat_template_kwargs"]
                backend._sampling_params = None
                backend.output_schema = None
                backend._reasoning_parser = None
                calls = {}
                def llm(**kwargs):
                    calls["engine"] = kwargs
                    return object()
                def sampling(**kwargs):
                    calls["sampling"] = kwargs
                    return object()
                parser_class = lambda *args, **kwargs: SimpleNamespace(extract_reasoning=lambda text, request: ("thought", '{"status":"ready"}'))
                manager = SimpleNamespace(import_reasoning_parser=lambda path: calls.update(plugin=path),
                                          get_reasoning_parser=lambda name: parser_class)
                modules = {"vllm": SimpleNamespace(LLM=llm, SamplingParams=sampling),
                           "vllm.config": SimpleNamespace(ReasoningConfig=lambda **kw: kw),
                           "vllm.sampling_params": SimpleNamespace(StructuredOutputsParams=lambda **kw: kw),
                           "vllm.reasoning": SimpleNamespace(ReasoningParserManager=manager)}
                with patch.dict(sys.modules, modules):
                    backend._ensure_engine(config)
                    backend._sampling_params_for(config)
                    output = SimpleNamespace(text="raw framing and thought", finish_reason="stop", token_ids=[1, 2])
                    packed = backend._pack_output(output, config)
                self.assertEqual(calls["engine"]["reasoning_config"]["reasoning_start_str"], config["reasoning_start_str"])
                self.assertEqual(calls["engine"]["reasoning_config"]["reasoning_end_str"], config["reasoning_end_str"])
                self.assertEqual(calls["engine"]["kv_cache_dtype"], "fp8_e5m2")
                self.assertFalse(calls["sampling"]["skip_special_tokens"])
                self.assertEqual(packed["text"], '{"status":"ready"}')
                self.assertEqual(packed["raw_text"], output.text)
                self.assertEqual(packed["reasoning"], "thought")
                if name.startswith("muse"):
                    self.assertEqual(calls["engine"]["structured_outputs_config"]["reasoning_parser_plugin"], str(MUSE_PLUGIN))

    def test_truncated_reasoning_has_no_answer(self):
        config = self.config("muse-glimmer-30b-int8")
        backend = VLLMBackend.__new__(VLLMBackend)
        backend._reasoning_parser = SimpleNamespace(extract_reasoning=lambda text, request: (text, None))
        output = SimpleNamespace(text="to=self<|message|>unfinished", finish_reason="length", token_ids=[1])
        self.assertEqual(backend._pack_output(output, config)["text"], "")

    def test_short_probe_keeps_fp8_and_cannot_be_mistaken_for_formal_config(self):
        config = self.config("granite4.2-30b-fp8")
        before = deepcopy(config)
        probe = probe_config(config)
        self.assertEqual(config, before)
        self.assertFalse(probe["compile_known_fields"])
        self.assertEqual((probe["max_model_len"], probe["max_tokens"], probe["thinking_token_budget"]), (8192, 512, 256))
        self.assertEqual(probe["engine_options"]["kv_cache_dtype"], "fp8_e5m2")
        self.assertNotEqual(runtime_settings(probe), runtime_settings(config))
        validate_runtime_config(probe)

    def test_cli_builds_a_config_and_refuses_overwrite(self):
        model = self.checkpoint("granite4.2-30b-fp8")
        output = self.root / "prepared.json"
        source_path = self.root / "source_config.json"
        write_json(source_path, self.source)
        command = [sys.executable, str(ROOT / "scripts/build_model_profile_config.py"),
                   "--profile", "granite4.2-30b-fp8", "--source-config", str(source_path),
                   "--model-dir", str(model), "--revision", "commit", "--output", str(output)]
        for key, value in VERSIONS.items():
            command += ["--" + key.replace("_", "-"), value]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        config = read_json(output)
        self.assertFalse(config["cross_model_provenance"]["target_model_validated"])
        before = output.read_bytes()
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Refusing to overwrite", result.stderr)
        self.assertEqual(before, output.read_bytes())


class GGUFProfileTests(unittest.TestCase):
    """Guard the file-based loader separately from the safetensors profiles.

    Fixture hashes replace only the large pinned files during tests. The model
    selection test independently checks the real upstream pins.
    """
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = deepcopy(SOURCE)
        self.native = self.root / "tokenizer"
        self.native.mkdir()
        write_json(self.native / "config.json", {
            "model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {"model_type": "qwen3_5_text", "hidden_size": 5120,
                            "num_hidden_layers": 64, "intermediate_size": 17408},
            "vision_config": {"hidden_size": 1152},
        })
        write_json(self.native / "tokenizer.json", {})
        write_json(self.native / "tokenizer_config.json", {})
        (self.native / "chat_template.jinja").write_text("{{ messages | tojson }}", encoding="utf-8")
        self.real_profile = deepcopy(PROFILES[QWEN_GGUF_PROFILE])
        profile = deepcopy(self.real_profile)
        self.weight = self.root / profile["filename"]
        self.projector = self.root / profile["projector_filename"]
        self.weight.write_bytes(b"GGUF fixture IQ3_S mixed tensor types")
        self.projector.write_bytes(b"GGUF fixture BF16 vision projector")
        profile.update(bytes=self.weight.stat().st_size, projector_bytes=self.projector.stat().st_size)
        mocked = patch.dict(PROFILES, {QWEN_GGUF_PROFILE: profile})
        mocked.start()
        self.addCleanup(mocked.stop)
        self.profile = profile
        self.versions = {**VERSIONS, "gguf_plugin_version": "0.0.5"}

    def config(self, versions=None, source=None):
        return derive(source or self.source, self.root, QWEN_GGUF_PROFILE,
                      self.profile["revision"], versions or self.versions)

    def test_active_roster_selects_awq_and_keeps_historical_iq3s_identity(self):
        selection = read_json(ROOT / "configs/comparison_models.json")
        self.assertEqual(tuple(item["profile"] for item in selection["additional_baselines"]),
                         ACTIVE_COMPARISON_PROFILES)
        self.assertNotIn("granite4.2-30b-fp8", ACTIVE_COMPARISON_PROFILES)
        self.assertIn("granite4.2-30b-fp8", PROFILES)
        qwen = selection["additional_baselines"][2]
        self.assertEqual(qwen["profile"], QWEN38_AWQ_PROFILE)
        self.assertEqual(qwen["replaces_profile"], QWEN_GGUF_PROFILE)
        for key in ("repository", "revision"):
            self.assertEqual(qwen[key], PROFILES[QWEN38_AWQ_PROFILE][key])
        self.assertTrue(qwen["keep_replaced_checkpoint"])
        qwen = next(s for s in selection["historical_baselines"] if s["profile"] == QWEN_GGUF_PROFILE)
        self.assertEqual(qwen["repository"], "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF")
        self.assertEqual(qwen["filename"], "Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf")
        self.assertEqual(qwen["bytes"], 11771546784)
        for key in ("repository", "revision", "filename", "bytes", "tokenizer_revision",
                    "projector_filename", "projector_bytes"):
            self.assertEqual(qwen[key], self.real_profile[key])

    def test_file_loader_native_tokenizer_and_fp8_preserve_the_experiment(self):
        original = deepcopy(self.source)
        config = self.config()
        validate_runtime_config(config)
        self.assertEqual(self.source, original)
        self.assertEqual(config["model"], str(self.weight))
        self.assertEqual(config["tokenizer"], str(self.native))
        self.assertEqual(config["hf_config_path"], str(self.native))
        self.assertEqual(config["tokenizer_revision"], self.profile["tokenizer_revision"])
        self.assertEqual(config["quantization"], "gguf")
        self.assertIsNone(config["model_identity"]["quantization_bits"])
        self.assertEqual(config["model_identity"]["gguf_quantization"], "IQ3_S")
        self.assertEqual(config["model_identity"]["average_bits_per_weight"], 3.5)
        self.assertEqual(config["engine_options"]["model_loader_extra_config"], {"mm_proj": str(self.projector)})
        self.assertTrue(config["engine_options"]["language_model_only"])
        self.assertEqual(config["engine_options"]["kv_cache_dtype"], "fp8_e5m2")
        self.assertIsNone(config["authorization"])
        for key in ("seed", "max_tokens", "max_model_len", "thinking_token_budget", "temperature",
                    "prompt_path", "templates_path"):
            self.assertEqual(config[key], self.source[key])
        validate_runtime_config(probe_config(config))

    def test_gguf_requires_the_plugin_version_and_stable_vllm(self):
        with self.assertRaisesRegex(ValueError, "gguf-plugin version"):
            self.config(VERSIONS)
        with self.assertRaisesRegex(ValueError, "0.28"):
            self.config({**self.versions, "vllm_version": "0.21.0+cu129"})

    def test_missing_projector_cannot_be_declared_ready(self):
        self.projector.unlink()
        with self.assertRaises(FileNotFoundError):
            self.config()

    def test_another_gguf_cannot_reuse_the_pinned_weight_identity(self):
        config = self.config()
        self.weight.write_bytes(b"GGUF different quantization or checkpoint of another size")
        with self.assertRaisesRegex(ValueError, "size differs"):
            validate_runtime_config(config)

    def test_native_config_tampering_and_loader_bypasses_are_rejected(self):
        config = self.config()
        for key, value in (("model_profile", None), ("hf_config_path", str(self.root)),
                           ("gguf_plugin_version", None), ("revision", "another-commit"),
                           ("tokenizer_revision", "source-tokenizer-commit"),
                           ("quantization", "gptq")):
            with self.subTest(key=key), self.assertRaises((ValueError, FileNotFoundError)):
                validate_runtime_config({**config, key: value})
        for key, value in (("hf_config_path", "another-config"),
                           ("model_weights", str(self.projector)),
                           ("model_loader_extra_config", {"mm_proj": "unhashed-projector"}),
                           ("kv_cache_dtype", "bfloat16")):
            changed = deepcopy(config)
            changed["engine_options"][key] = value
            with self.subTest(engine_key=key), self.assertRaises(ValueError):
                validate_runtime_config(changed)
        native_config = self.native / "config.json"
        payload = read_json(native_config)
        payload["text_config"]["num_hidden_layers"] = 32
        write_json(native_config, payload)
        with self.assertRaisesRegex(ValueError, "num_hidden_layers"):
            validate_runtime_config(config)

    def test_plugin_and_config_paths_are_fingerprinted(self):
        config = self.config()
        fingerprint = runtime_settings(config)
        for key, value in (("gguf_plugin_version", "0.0.6"), ("hf_config_path", "/another-native-config")):
            self.assertNotEqual(fingerprint, runtime_settings({**config, key: value}))

    def test_engine_receives_gguf_files_native_config_fp8_and_json_guidance(self):
        config = self.config()
        backend = VLLMBackend.__new__(VLLMBackend)
        backend.engine = None
        backend._sampling_params = None
        backend.output_schema = None
        calls = {}
        def capture(kind, kwargs):
            calls[kind] = kwargs
            return object()
        modules = {"vllm": SimpleNamespace(LLM=lambda **kw: capture("engine", kw),
                                          SamplingParams=lambda **kw: capture("sampling", kw)),
                   "vllm.config": SimpleNamespace(ReasoningConfig=lambda **kw: kw),
                   "vllm.sampling_params": SimpleNamespace(StructuredOutputsParams=lambda **kw: kw)}
        with patch.dict(sys.modules, modules):
            backend._ensure_engine(config)
            backend._sampling_params_for(config)
        engine, sampling = calls["engine"], calls["sampling"]
        self.assertEqual(engine["model"], str(self.weight))
        self.assertEqual(engine["hf_config_path"], str(self.native))
        self.assertEqual(engine["quantization"], "gguf")
        self.assertEqual(engine["model_loader_extra_config"]["mm_proj"], str(self.projector))
        self.assertEqual(engine["kv_cache_dtype"], "fp8_e5m2")
        self.assertEqual(engine["structured_outputs_config"], {"backend": "xgrammar", "reasoning_parser": "qwen3"})
        self.assertEqual(engine["reasoning_config"]["reasoning_end_str"], "</think>")
        self.assertEqual(sampling["thinking_token_budget"], 16384)
        self.assertIn("json", sampling["structured_outputs"])

    def test_backend_rejects_an_installed_plugin_that_differs_from_the_freeze(self):
        config = self.config()
        modules = {"torch": SimpleNamespace(__version__=config["torch_version"],
                                            version=SimpleNamespace(cuda=config["cuda_version"])),
                   "transformers": SimpleNamespace(AutoTokenizer=object())}
        def installed(package):
            return config["vllm_version"] if package == "vllm" else "different-plugin-version"
        with patch.dict(sys.modules, modules), patch("learner_profiling.backends.version", installed):
            with self.assertRaisesRegex(ValueError, "gguf-plugin version differs"):
                VLLMBackend(config)


class MuseJSONGateTests(unittest.TestCase):
    def test_final_channel_unlocks_grammar_but_old_turns_thoughts_and_tools_do_not(self):
        class NativeMuseStub:
            def __init__(self, tokenizer):
                self.model_tokenizer = tokenizer

            @classmethod
            def _scoped_turn(cls, text):
                text = text.rsplit("<|start|>assistant", 1)[-1]
                text = re.sub(r"to=self<\|message\|>.*?<\|eom\|>", "", text, flags=re.DOTALL)
                return re.sub(r"to=self<\|message\|>.*$", "", text, flags=re.DOTALL)

        modules = {"vllm.reasoning": SimpleNamespace(ReasoningParserManager=SimpleNamespace(
                       register_module=lambda name: lambda cls: cls)),
                   "vllm.reasoning.muse_glimmer_reasoning_parser": SimpleNamespace(
                       MuseGlimmerReasoningParser=NativeMuseStub)}
        spec = importlib.util.spec_from_file_location("muse_json_under_test", MUSE_PLUGIN)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(module)
        parser = module.MuseJSONReasoningParser(SimpleNamespace(decode=lambda ids, **kw: ids))
        self.assertEqual(parser.reasoning_start_str, " to=self<|message|>")
        self.assertEqual(parser.reasoning_end_str, " to=user<|message|>")
        cases = [
            ("to=user<|message|>", True),
            ("to=self<|message|>reason<|eom|> to=user<|message|>", True),
            ("to=self<|message|>unfinished", False),
            ("to=self<|message|>quote to=user<|message|> in thought<|eom|>", False),
            ("to=tool<|message|><atem:function_calls>", False),
            ("<|start|>assistant to=user<|message|>old<|eot|><|start|>assistant to=self<|message|>new", False),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(parser.is_reasoning_end(text), expected)
                self.assertEqual(parser.is_reasoning_end_streaming(text, []), expected)


if __name__ == "__main__":
    unittest.main()
