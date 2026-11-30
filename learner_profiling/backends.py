"""Local vLLM adapter. Importing this module never allocates a GPU."""
from importlib.metadata import version
import copy
from pathlib import Path

from .io import read_json, value_hash
from .model_profiles import quantization_bits, validate_model_profile
from .errors import InfrastructureFailure

MODEL_FAMILY = "Qwen3.6-27B GPTQ 8-bit"
MODEL_IDENTITY = {
    "model_type": "qwen3_5",
    "architectures": ("Qwen3_5ForConditionalGeneration",),
    "hidden_size": 5120,
    "num_hidden_layers": 64,
    "intermediate_size": 17408,
    "model_family": MODEL_FAMILY,
    "quantization_bits": 8,
    "quant_method": "gptq",
}
# Identity keys a config may redeclare for a second target model. The check itself never
# weakens: it still checks model_type, architecture, shape, quantisation and local shards,
# only against the model the frozen config declares instead of a module constant. A config
# without model_identity keeps the original single-model behaviour byte for byte.
IDENTITY_SHAPE_FIELDS = ("hidden_size", "num_hidden_layers", "intermediate_size")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "vocab.json", "merges.txt", "tokenizer.model", "added_tokens.json")
# vLLM v1 reports "maximum model length"; keep legacy "maximum context" too.
CONTEXT_MARKERS = ("context length", "context_length", "max_model_len", "maximum context",
                   "maximum model length", "prompt is too long", "longer than the model's context",
                   "exceeds the model's maximum", "kv cache", "seq_len")
# Engine arguments that come from the frozen top-level settings, never from engine_options.
RESERVED_ENGINE_KEYS = ("model", "revision", "tokenizer", "tokenizer_revision", "dtype", "quantization",
                        "tensor_parallel_size", "max_model_len", "seed", "generation_config",
                        "structured_outputs_config", "reasoning_config", "hf_config_path")


def _require_local_files(root, pattern_files, label):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"{label} path is not a directory: {root}")
    if not any((root / name).is_file() for name in pattern_files):
        raise ValueError(f"No {label} files found in {root}")


def _text_config(model_config):
    text = model_config.get("text_config")
    return text if isinstance(text, dict) else model_config


def declared_identity(config):
    """The checkpoint identity this run pins, defaulting to the original single model.

    Cross-model replication is a framework claim, so the second model is declared in the
    frozen config and recorded with it, never inferred from the checkpoint it is
    supposed to be checking. Omitting model_identity reproduces the previous behaviour.
    """
    declared = config.get("model_identity")
    if declared is None:
        return MODEL_IDENTITY
    if not isinstance(declared, dict):
        raise ValueError("model_identity must be an object or null")
    missing = [key for key in MODEL_IDENTITY if key not in declared]
    if missing:
        raise ValueError(f"model_identity is incomplete: {missing}")
    identity = dict(declared, architectures=tuple(declared["architectures"]))
    if not identity["architectures"] or not identity["model_family"]:
        raise ValueError("model_identity needs a model_family and at least one architecture")
    return identity


def validate_runtime_config(config):
    unified = config.get("unified_runtime") or {}
    if "stage1_rule_revision" in unified:
        from .engagement_policy import TWO_WEEK_POLICY_REVISION
        if unified.get("stage1_rule_revision") != TWO_WEEK_POLICY_REVISION:
            raise ValueError("Stage 1 rule revision differs from frozen config")
    required = ("model", "revision", "tokenizer", "tokenizer_revision", "chat_template", "vllm_version", "cuda_version", "torch_version",
                "guided_backend", "quantization", "dtype", "tensor_parallel_size", "temperature",
                "top_p", "seed", "max_tokens", "max_model_len", "batch_size", "model_family")
    for key in required:
        if key not in config or config[key] is None or config[key] == "":
            raise ValueError(f"Missing frozen runtime setting: {key}")
    # Reasoning-channel and engine settings must be stated explicitly; null means "not used".
    for key in ("reasoning_parser", "reasoning_delimiter"):
        if key not in config:
            raise ValueError(f"Missing frozen runtime setting: {key}")
        if config[key] is not None and not (isinstance(config[key], str) and config[key]):
            raise ValueError(f"{key} must be a nonempty string or null")
    for key in ("engine_options", "chat_template_kwargs"):
        if not isinstance(config.get(key), dict):
            raise ValueError(f"Missing frozen runtime setting: {key}")
    for key in ("reasoning_start_str", "reasoning_end_str"):
        if key in config and not (isinstance(config[key], str) and config[key]):
            raise ValueError(f"{key} must be a nonempty string")
    output_mode = config.get("reasoning_output_mode", "delimiter")
    if output_mode not in ("delimiter", "parser", "harmony"):
        raise ValueError("reasoning_output_mode must be delimiter, parser or harmony")
    if output_mode == "harmony":
        from .gptoss_harmony import validate
        validate(config)
    elif unified.get("model_key") == "gpt-oss-20b":
        raise ValueError("Unified GPT-OSS requires native Harmony output mode; rebuild the config")
    if "skip_special_tokens" in config and type(config["skip_special_tokens"]) is not bool:
        raise ValueError("skip_special_tokens must be a boolean")
    if output_mode == "parser" and (not config["reasoning_parser"] or config.get("skip_special_tokens") is not False):
        raise ValueError("Parser output mode requires reasoning_parser and skip_special_tokens=false")
    plugin = reasoning_parser_plugin_path(config)
    if plugin and not Path(plugin).is_file():
        raise ValueError(f"Reasoning parser plugin not found: {plugin}")
    dropped = config.get("decoding_schema_drop_keywords")
    if not isinstance(dropped, list) or any(not isinstance(value, str) or not value for value in dropped):
        raise ValueError("Missing frozen runtime setting: decoding_schema_drop_keywords")
    # Optional vLLM thinking budget: int>0 caps reasoning tokens; null/omit means engine default.
    # vLLM 0.21+ requires engine-level reasoning_config when the budget is set.
    if "thinking_token_budget" in config:
        budget = config["thinking_token_budget"]
        if budget is not None and (type(budget) is not int or budget < 1):
            raise ValueError("thinking_token_budget must be a positive integer or null")
        if budget is not None and not config.get("reasoning_parser"):
            raise ValueError("thinking_token_budget requires reasoning_parser")
    if "compile_known_fields" in config:
        if type(config["compile_known_fields"]) is not bool:
            raise ValueError("compile_known_fields must be a boolean")
    if config.get("compile_known_fields"):
        from .v4_profile_walker import GENERATION_DTO_V2, HANDLE_ENCODING_VERSION, config_dto_version
        version = config_dto_version(config)
        expected = {
            "generation_dto_version": version,
            "handle_encoding_version": HANDLE_ENCODING_VERSION,
        }
        for key, value in expected.items():
            if key in config and config[key] != value:
                raise ValueError(f"{key} differs from the compile-known-fields implementation")
        if version == GENERATION_DTO_V2 and config.get("mode_specific_kw_constraints") is not True:
            raise ValueError("DTO v2 request constraints require mode_specific_kw_constraints")
    if "mode_specific_kw_constraints" in config:
        if type(config["mode_specific_kw_constraints"]) is not bool:
            raise ValueError("mode_specific_kw_constraints must be boolean")
        if config["mode_specific_kw_constraints"] and not config.get("compile_known_fields"):
            # Harmony models get the same per-mode schema, wrapped as a native structural tag.
            raise ValueError("Mode-specific KW constraints require the flat compile-known-fields DTO")
    if "require_evidence_refs" in config:
        from .v4_profile_walker import GENERATION_DTO_V2, config_dto_version
        if type(config["require_evidence_refs"]) is not bool:
            raise ValueError("require_evidence_refs must be boolean")
        if config["require_evidence_refs"] and config_dto_version(config) != GENERATION_DTO_V2:
            raise ValueError("Required evidence references apply to DTO v2 request grammars only")
    overridden = sorted(set(config["engine_options"]) & set(RESERVED_ENGINE_KEYS))
    if overridden:
        raise ValueError(f"engine_options must not override frozen settings: {overridden[0]}")
    identity = declared_identity(config)
    if config["model_family"] != identity["model_family"]:
        raise ValueError("Phase 2 requires the specified model family")
    # Deterministic decoding only; batch_size is the submission width (unlocked for A100 batching).
    if config["temperature"] != 0:
        raise ValueError("Runner supports deterministic decoding only (temperature=0)")
    if type(config["batch_size"]) is not int or config["batch_size"] < 1:
        raise ValueError("batch_size must be a positive integer")
    max_num_seqs = config["engine_options"].get("max_num_seqs")
    if max_num_seqs is not None:
        if type(max_num_seqs) is not int or max_num_seqs < 1:
            raise ValueError("engine_options.max_num_seqs must be a positive integer when set")
        if config["batch_size"] < max_num_seqs:
            raise ValueError("batch_size must be >= engine_options.max_num_seqs")
    if not 0 < config["top_p"] <= 1 or any(type(config[k]) is not int or config[k] < 1 for k in ("max_tokens", "max_model_len", "tensor_parallel_size")):
        raise ValueError("Invalid inference limits")
    if type(config["seed"]) is not int:
        raise ValueError("seed must be integer")
    model = Path(config["model"])
    is_gguf = config["quantization"] == "gguf"
    if is_gguf and (not config.get("model_profile") or not config.get("hf_config_path")):
        raise ValueError("GGUF requires a declared model_profile and native hf_config_path")
    if not is_gguf and config.get("hf_config_path"):
        raise ValueError("A separate hf_config_path is only supported for pinned GGUF profiles")
    config_dir = Path(config["hf_config_path"]) if is_gguf else model
    model_config = read_json(config_dir / "config.json")
    named = identity["model_family"]
    if model_config.get("model_type") != identity["model_type"]:
        raise ValueError(f"Checkpoint model_type is not {named}")
    architectures = model_config.get("architectures") or []
    if not set(identity["architectures"]) <= set(architectures):
        raise ValueError(f"Checkpoint architecture is not {named}")
    text = _text_config(model_config)
    for field in IDENTITY_SHAPE_FIELDS:
        if text.get(field) != identity[field]:
            raise ValueError(f"Checkpoint {field} is not {named}")
    quant = model_config.get("quantization_config", {})
    bits, method = identity["quantization_bits"], identity["quant_method"]
    if bits is not None and quantization_bits(quant) != bits:
        raise ValueError(f"Checkpoint is not {bits}-bit")
    if method and not is_gguf and method not in str(quant.get("quant_method", "")).lower():
        raise ValueError(f"Checkpoint quant_method is not {method}")
    if config.get("model_profile"):
        validate_model_profile(config, model_config)
    shards = [model] if is_gguf else list(model.glob("*.safetensors")) + list(model.glob("pytorch_model*.bin"))
    if not shards:
        raise ValueError(f"No local checkpoint shards found in {model}")
    _require_local_files(config["tokenizer"], TOKENIZER_FILES, "tokenizer")


def reasoning_parser_plugin_path(config):
    """Absolute plugin path; package-relative paths resolve against this deployment's root."""
    plugin = config.get("reasoning_parser_plugin")
    if not plugin:
        return None
    from .io import ROOT
    return str(Path(plugin) if Path(plugin).is_absolute() else ROOT / plugin)


def message_decoding_schema(messages, config):
    """Per-request guided-decoding schema for mode-specific (and DTO v2 request-level) runs."""
    from .io import loads
    from .v4_profile_walker import (GENERATION_DTO_V2, config_dto_version, decoding_constraints,
                                    judgment_decoding_schema_for_mode, request_decoding_schema,
                                    require_evidence_refs)
    payload = loads(messages[-1]["content"])
    drop = config.get("decoding_schema_drop_keywords")
    version = config_dto_version(config)
    if version == GENERATION_DTO_V2:
        schema = request_decoding_schema(decoding_constraints(payload), drop)
        return require_evidence_refs(schema, payload) if config.get("require_evidence_refs") else schema
    return judgment_decoding_schema_for_mode(payload["update_mode"], drop, version)


def output_json_schema(config, fallback=None):
    """JSON schema handed to guided decoding for this run.

    compile_known_fields switches the root to the v4 judgment block. Omit the
    key to keep the baseline full-profile schema.
    """
    drop = config.get("decoding_schema_drop_keywords", [])
    if config.get("compile_known_fields"):
        from .v4_profile_walker import config_dto_version, judgment_decoding_schema
        return judgment_decoding_schema(drop, config_dto_version(config))
    if fallback is not None:
        return fallback
    from .v4_profile_walker import config_dto_version, judgment_decoding_schema
    return judgment_decoding_schema(drop, config_dto_version(config))


def flat_token_ids(encoded):
    """Chat-template encodings differ across transformers versions; require a flat ID list.

    transformers 5.x returns a BatchEncoding; older releases return a plain list.
    A wrong shape would silently mis-measure the request length, so reject it.
    """
    ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    if ids and not isinstance(ids[0], int):
        ids = ids[0]
    if not ids or not all(isinstance(value, int) for value in ids):
        raise ValueError("Chat template did not produce a flat token ID list")
    return list(ids)


def translate_engine_error(error):
    """Map a raw engine exception to a terminal infrastructure failure, if recognized."""
    name = type(error).__name__
    if name == "OutOfMemoryError":
        return InfrastructureFailure("gpu_oom", str(error))
    text = str(error).lower()
    if any(marker in text for marker in CONTEXT_MARKERS):
        return InfrastructureFailure("context_length_exceeded", str(error), False)
    return None


def run_engine_generate(generate_fn):
    try:
        return generate_fn()
    except Exception as error:
        translated = translate_engine_error(error)
        if translated is not None:
            raise translated from error
        raise


def _failure_dict(error):
    return {"failure": {"code": error.code, "message": str(error)}, "retryable": error.retryable}


class VLLMBackend:
    def __init__(self, config, output_schema=None):
        validate_runtime_config(config)
        import torch
        from transformers import AutoTokenizer
        if version("vllm") != config["vllm_version"] or torch.__version__ != config["torch_version"] or torch.version.cuda != config["cuda_version"]:
            raise ValueError("Runtime versions differ from frozen config")
        if config.get("transformers_version") and version("transformers") != config["transformers_version"]:
            raise ValueError("Transformers version differs from frozen config")
        if config["quantization"] == "gguf" and version("vllm-gguf-plugin") != config["gguf_plugin_version"]:
            raise ValueError("vllm-gguf-plugin version differs from frozen config")
        self.config = config
        self.output_schema = output_schema
        self.tokenizer = AutoTokenizer.from_pretrained(config["tokenizer"], local_files_only=True,
                                                      revision=config["tokenizer_revision"], trust_remote_code=False)
        self.tokenizer.chat_template = config["chat_template"]
        self.template_kwargs = dict(config["chat_template_kwargs"])
        self.engine = None
        self._token_memo = {}
        self._sampling_params = None
        self._reasoning_parser = None

    def _output_reasoning_parser(self, config):
        if getattr(self, "_reasoning_parser", None) is None:
            from vllm.reasoning import ReasoningParserManager
            if config.get("reasoning_parser_plugin"):
                ReasoningParserManager.import_reasoning_parser(reasoning_parser_plugin_path(config))
            parser_class = ReasoningParserManager.get_reasoning_parser(config["reasoning_parser"])
            self._reasoning_parser = parser_class(
                self.tokenizer, chat_template_kwargs=self.template_kwargs)
        return self._reasoning_parser

    def tokens(self, messages):
        key = value_hash(messages)  # in-memory cache key only
        cached = self._token_memo.get(key)
        if cached is not None:
            return cached
        ids = flat_token_ids(self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, **self.template_kwargs))
        self._token_memo[key] = ids
        return ids

    @staticmethod
    def channels(text, delimiter):
        """Split a reasoning model's generation into reasoning and answer channels.

        The complete generation is preserved verbatim; only the answer channel is
        parsed and scored. A generation truncated before the delimiter yields an
        empty answer, which stays an ordinary parse failure and is never resampled.
        """
        if not delimiter:
            return {"text": text, "reasoning": None}
        head, found, tail = text.partition(delimiter)
        if found:
            return {"text": tail, "reasoning": head}
        # Thinking-off runs may emit bare JSON with no delimiter.
        stripped = (text or "").lstrip()
        if stripped.startswith("{"):
            return {"text": text, "reasoning": None}
        return {"text": "", "reasoning": text}

    def count_tokens(self, messages):
        return len(self.tokens(messages))

    def engine_kwargs(self, config):
        """Identical model/decoding arguments for synchronous and asynchronous engines."""
        structured = {"backend": config["guided_backend"]}
        if config["reasoning_parser"]:
            # Grammar applies only after the reasoning block ends.
            structured["reasoning_parser"] = config["reasoning_parser"]
        if config.get("reasoning_parser_plugin"):
            # Engine-core subprocesses also need the plugin; parent-only registration
            # would fail with VLLM_WORKER_MULTIPROC_METHOD=spawn on DICC.
            structured["reasoning_parser_plugin"] = reasoning_parser_plugin_path(config)
            self._output_reasoning_parser(config)
        llm_kwargs = dict(model=config["model"], revision=config["revision"],
                          tokenizer=config["tokenizer"], tokenizer_revision=config["tokenizer_revision"],
                          dtype=config["dtype"], quantization=config["quantization"],
                          tensor_parallel_size=config["tensor_parallel_size"], max_model_len=config["max_model_len"],
                          seed=config["seed"], generation_config="vllm",
                          structured_outputs_config=structured, **config["engine_options"])
        if config.get("hf_config_path"):
            llm_kwargs["hf_config_path"] = config["hf_config_path"]
        # vLLM 0.21+: SamplingParams.thinking_token_budget needs engine reasoning_config
        # (boundary token IDs). structured_outputs_config.reasoning_parser alone is insufficient.
        if config.get("thinking_token_budget") is not None:
            from vllm.config import ReasoningConfig
            end = config.get("reasoning_end_str") or config.get("reasoning_delimiter") or "</think>"
            llm_kwargs["reasoning_config"] = ReasoningConfig(
                reasoning_parser=config["reasoning_parser"],
                reasoning_start_str=config.get("reasoning_start_str", "<think>"),
                reasoning_end_str=end,
            )
        # Construction errors are setup failures, not per-window model failures.
        return llm_kwargs

    def _ensure_engine(self, config):
        if self.engine is not None:
            return
        from vllm import LLM
        self.engine = LLM(**self.engine_kwargs(config))

    def _sampling_params_for(self, config):
        """One shared SamplingParams object per backend; safe under temperature=0."""
        if self._sampling_params is not None:
            return self._sampling_params
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        schema = self._output_json_schema(config)
        if config.get("reasoning_output_mode") == "harmony":
            from .gptoss_harmony import structured_outputs
            constraints = structured_outputs(self.tokenizer, schema)
        else:
            constraints = StructuredOutputsParams(json=schema)
        sampling_kwargs = dict(
            temperature=0, top_p=config["top_p"], seed=config["seed"],
            max_tokens=config["max_tokens"],
            structured_outputs=constraints)
        # Pass through when present (int or null); omit when absent so older configs keep
        # the engine default until the key is introduced.
        if "thinking_token_budget" in config:
            sampling_kwargs["thinking_token_budget"] = config["thinking_token_budget"]
        if "skip_special_tokens" in config:
            sampling_kwargs["skip_special_tokens"] = config["skip_special_tokens"]
        self._sampling_params = SamplingParams(**sampling_kwargs)
        return self._sampling_params

    def _output_json_schema(self, config):
        return output_json_schema(config, getattr(self, "output_schema", None))

    def _sampling_params_for_messages(self, messages, config):
        base = self._sampling_params_for(config)
        if not config.get("mode_specific_kw_constraints"):
            return base
        from vllm.sampling_params import StructuredOutputsParams
        params = copy.deepcopy(base)
        schema = message_decoding_schema(messages, config)
        if config.get("reasoning_output_mode") == "harmony":
            from .gptoss_harmony import structured_outputs
            params.structured_outputs = structured_outputs(self.tokenizer, schema)
        else:
            params.structured_outputs = StructuredOutputsParams(json=schema)
        return params

    def _pack_output(self, output, config):
        if config.get("reasoning_output_mode") == "harmony":
            from .gptoss_harmony import channels
            split = channels(self.tokenizer, output)
        elif config.get("reasoning_output_mode") == "parser":
            reasoning, answer = self._output_reasoning_parser(config).extract_reasoning(output.text, None)
            split = {"text": answer or "", "reasoning": reasoning}
        else:
            split = self.channels(output.text, config["reasoning_delimiter"])
        return {**split, "raw_text": output.text,
                "reasoning_delimiter": config["reasoning_delimiter"],
                "finish_reason": output.finish_reason, "token_ids": list(output.token_ids)}

    def generate_many(self, message_lists, window_ids, config):
        """Submit a batch. Per-item length precheck: one overlong item does not abort the rest.

        Returns a list aligned with inputs; each entry is {"response": ...} or
        {"failure": {"code", "message"}, "retryable": bool}.
        """
        if len(message_lists) != len(window_ids):
            raise ValueError("message_lists and window_ids must have the same length")
        if not message_lists:
            return []
        results = [None] * len(message_lists)
        prompts = []
        submit_index = []
        for index, messages in enumerate(message_lists):
            try:
                tokens = self.tokens(messages)
                if len(tokens) + config["max_tokens"] > config["max_model_len"]:
                    raise InfrastructureFailure(
                        "context_length_exceeded", "Actual request exceeds context limit", False)
            except InfrastructureFailure as error:
                results[index] = _failure_dict(error)
                continue
            prompts.append({"prompt_token_ids": tokens})
            submit_index.append(index)
        if not prompts:
            return results
        self._ensure_engine(config)
        params = self._sampling_params_for(config)
        if config.get("mode_specific_kw_constraints"):
            params = [self._sampling_params_for_messages(message_lists[index], config)
                      for index in submit_index]

        def _call():
            return self.engine.generate(prompts, params, use_tqdm=False)

        try:
            outputs = run_engine_generate(_call)
        except InfrastructureFailure as error:
            # Batch-wide engine failure (e.g. OOM): mark every submitted item the same way.
            packed = _failure_dict(error)
            for index in submit_index:
                results[index] = packed
            return results
        if len(outputs) != len(submit_index):
            raise ValueError("Engine returned a different number of outputs than prompts")
        for local, index in enumerate(submit_index):
            packed = self._pack_output(outputs[local].outputs[0], config)
            results[index] = {"response": packed}
        return results

    def generate(self, messages, window_id, config):
        """Thin wrapper around generate_many for single-window callers."""
        outcome = self.generate_many([messages], [window_id], config)[0]
        if "failure" in outcome:
            raise InfrastructureFailure(outcome["failure"]["code"], outcome["failure"]["message"],
                                        outcome.get("retryable", True))
        return outcome["response"]
