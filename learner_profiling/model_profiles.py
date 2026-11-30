"""Checkpoint and reasoning presets for additional A100 baselines and history.

These are deployment declarations, not GPU validation receipts. Importing this
module needs neither transformers nor vLLM.
"""
from copy import deepcopy
import re

from .io import ROOT


PROFILES = {
    "gemma4-31b-it-int8": {
        "repository": "cyankiwi/gemma-4-31B-it-AWQ-8bit",
        "family": "Gemma 4 31B IT INT8",
        "model_type": "gemma4",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "hidden_size": 5376, "num_hidden_layers": 60, "intermediate_size": 21504,
        "checkpoint_quant_method": "compressed-tensors", "weight_type": "int",
        "quantization": "compressed-tensors", "multimodal": True,
        "reasoning_parser": "gemma4", "reasoning_delimiter": "<channel|>",
        "reasoning_start_str": "<|channel>thought\n", "reasoning_end_str": "<channel|>",
        "chat_template_kwargs": {"enable_thinking": True},
    },
    "muse-glimmer-30b-int8": {
        "repository": "Minachist/Muse-Glimmer-30B-INT8-AutoRound",
        "family": "Muse Glimmer 30B mixed INT8 AutoRound",
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "hidden_size": 6656, "num_hidden_layers": 52, "intermediate_size": 19968,
        "checkpoint_quant_method": "auto-round", "weight_type": "int",
        "quantization": "gptq", "multimodal": True,
        "reasoning_parser": "muse_glimmer_json", "reasoning_delimiter": None,
        # Native assistant headers start with a space after the bare assistant
        # generation prefix; preserve it for thinking-budget token matching.
        "reasoning_start_str": " to=self<|message|>",
        "reasoning_end_str": "<|eom|> to=user<|message|>",
        # Date must be fixed: the upstream template otherwise calls strftime_now.
        "chat_template_kwargs": {"reasoning_strength": "high", "current_date": "2026-10-04"},
    },
    "granite4.2-30b-fp8": {
        "repository": "ibm-granite/granite-4.2-30b-fp8",
        "family": "Granite 4.2 30B FP8",
        "model_type": "granite", "architectures": ["GraniteForCausalLM"],
        "hidden_size": 4096, "num_hidden_layers": 64, "intermediate_size": 32768,
        "checkpoint_quant_method": "compressed-tensors", "weight_type": "float",
        "quantization": "compressed-tensors", "multimodal": False,
        # Granite 4.2 uses <think>; vLLM's "granite" parser targets older prose markers.
        "reasoning_parser": "qwen3", "reasoning_delimiter": "</think>",
        "reasoning_start_str": "<think>", "reasoning_end_str": "</think>",
        "chat_template_kwargs": {"enable_thinking": True},
    },
}
# Quantized checkpoints are explicit profiles: choosing INT4 must change the
# identity and runtime settings, never relabel an already downloaded INT8 model.
PROFILES["gemma4-31b-it-qat-int4"] = {
    **deepcopy(PROFILES["gemma4-31b-it-int8"]),
    "repository": "google/gemma-4-31B-it-qat-w4a16-ct",
    "family": "Gemma 4 31B IT QAT INT4", "weight_bits": 4,
}
PROFILES["muse-glimmer-30b-int4"] = {
    **deepcopy(PROFILES["muse-glimmer-30b-int8"]),
    "repository": "dbirks/Muse-Glimmer-30B-int4-AutoRound",
    "family": "Muse Glimmer 30B INT4 AutoRound compressed-tensors", "weight_bits": 4,
    "checkpoint_quant_method": "compressed-tensors", "quantization": "compressed-tensors",
}
QWEN_GGUF_PROFILE = "qwen3.8-27b-gsq-rco-iq3_s"
PROFILES[QWEN_GGUF_PROFILE] = {
    "repository": "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF",
    "revision": "d562806dbafae37109975e970aae91b43e73b440",
    "family": "Qwen3.8-27B GSQ-RCO IQ3_S GGUF",
    "model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"],
    "hidden_size": 5120, "num_hidden_layers": 64, "intermediate_size": 17408,
    "checkpoint_quant_method": "gguf", "quantization": "gguf", "multimodal": True,
    # This GGUF mixes tensor types. A uniform 3-bit declaration would be wrong.
    "weight_bits": None, "gguf_quantization": "IQ3_S", "average_bits_per_weight": 3.50,
    "filename": "Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf", "bytes": 11771546784,
    "projector_filename": "mmproj-Qwen3.8-27B-BF16.gguf", "projector_bytes": 931146528,
    "tokenizer_revision": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    "reasoning_parser": "qwen3", "reasoning_delimiter": "</think>",
    "reasoning_start_str": "<think>", "reasoning_end_str": "</think>",
    "chat_template_kwargs": {"enable_thinking": True},
}
# Replaced profiles remain available to interpret historical configurations;
# their downloaded weights are removed when the user retires the checkpoints.
MIN_VLLM_VERSION = (0, 28, 0)
MUSE_PLUGIN = ROOT / "learner_profiling/muse_json_reasoning.py"

QWEN_AWQ_PROFILE = "qwen3.6-27b-awq-int4"
PROFILES[QWEN_AWQ_PROFILE] = {
    "repository": "cyankiwi/Qwen3.6-27B-AWQ-INT4",
    "revision": "e5cc0400fb2403c437c2c40a7c52fb5ae93fda18",
    "family": "Qwen3.6-27B AWQ INT4 compressed-tensors",
    "model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"],
    "hidden_size": 5120, "num_hidden_layers": 64, "intermediate_size": 17408,
    "checkpoint_quant_method": "compressed-tensors", "weight_type": "int",
    "quantization": "compressed-tensors", "weight_bits": 4, "multimodal": True,
    "weight_group_size": 32, "weight_symmetric": False,
    "checkpoint_format": "pack-quantized",
    "reasoning_parser": "qwen3", "reasoning_delimiter": "</think>",
    "reasoning_start_str": "<think>", "reasoning_end_str": "</think>",
    "chat_template_kwargs": {"enable_thinking": True},
}

QWEN38_AWQ_PROFILE = "qwen3.8-27b-awq-int4"
PROFILES[QWEN38_AWQ_PROFILE] = {
    **deepcopy(PROFILES[QWEN_AWQ_PROFILE]),
    "repository": "cyankiwi/Qwen3.8-27B-AWQ-INT4",
    "revision": "6e134bae811fb5adac50ee042ae5f029ac6779aa",
    "family": "Qwen3.8-27B AWQ INT4 compressed-tensors",
}
NEMOTRON_NVFP4_PROFILE = "nemotron3.5-lightning-30b-a3b-nvfp4"
PROFILES[NEMOTRON_NVFP4_PROFILE] = {
    "repository": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
    "revision": "bee7596271d1495f6992ae224aefde4410e816b8",
    "family": "Nemotron 3.5 Lightning 30B-A3B NVFP4 (ModelOpt mixed: W4A16 NVFP4 experts, FP8 Mamba projections)",
    "model_type": "nemotron_h", "architectures": ["NemotronHForCausalLM"],
    "hidden_size": 2688, "num_hidden_layers": 52, "intermediate_size": 1856,
    # Mixed widths: NVFP4 experts and FP8 Mamba projections. The identity pins the per-layer
    # algorithms instead of a single bit width.
    "checkpoint_quant_method": "modelopt", "modelopt_quant_algo": "MIXED_PRECISION",
    "modelopt_layer_algos": ["FP8", "W4A16_NVFP4"], "weight_bits": None,
    # vLLM 0.28 detects MIXED_PRECISION as modelopt_mixed; on SM80 the NVFP4 layers run W4A16 (Marlin).
    "quantization": "modelopt_mixed", "multimodal": False,
    # The checkpoint declares a calibrated FP8 (E4M3) KV scheme: vLLM 0.28 rejects fp8_e5m2 for it,
    # and "auto" resolves to fp8_e4m3 (job 485890), which is also what NVIDIA's A100 recipe runs.
    # FlashInfer started and captured CUDA graphs with it on SM80; pinned explicitly (2026-10-14).
    "kv_cache_dtype": "fp8_e4m3",
    # The official parser (nemotron_v3) subclasses vLLM's Qwen3 parser and behaves identically with
    # thinking enabled; the template opens <think> in the generation prompt, as Qwen3.6's does.
    "reasoning_parser": "qwen3", "reasoning_delimiter": "</think>",
    "reasoning_start_str": "<think>", "reasoning_end_str": "</think>",
    "chat_template_kwargs": {"enable_thinking": True},
}
ACTIVE_COMPARISON_PROFILES = (
    "gemma4-31b-it-qat-int4", "muse-glimmer-30b-int4", QWEN38_AWQ_PROFILE)


def profile_of(name):
    try:
        return deepcopy(PROFILES[name])
    except KeyError as error:
        raise ValueError(f"Unknown model profile: {name}") from error


def require_profile_runtime(version):
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:\+.*)?$", version or "")
    if not match or tuple(map(int, match.groups())) < MIN_VLLM_VERSION:
        raise ValueError("Model profiles require a stable vLLM >= 0.28.0; use a separate cu129 environment")


def quantization_bits(quant):
    """Read the actual weight bit widths, including compressed-tensors groups."""
    if quant.get("quant_method") == "compressed-tensors":
        groups = quant.get("config_groups")
        if not isinstance(groups, dict) or not groups:
            return None
        widths = set()
        for group in groups.values():
            weights = group.get("weights") if isinstance(group, dict) else None
            if not isinstance(weights, dict) or type(weights.get("num_bits")) is not int:
                return None
            widths.add(weights["num_bits"])
        return next(iter(widths)) if len(widths) == 1 else None
    return quant.get("bits")


def checkpoint_identity(model_config, name):
    profile = profile_of(name)
    text = model_config.get("text_config", model_config)
    for key in ("model_type", "architectures"):
        if model_config.get(key) != profile[key]:
            raise ValueError(f"{name}: checkpoint {key} does not match the selected model")
    for key in ("hidden_size", "num_hidden_layers", "intermediate_size"):
        if text.get(key) != profile[key]:
            raise ValueError(f"{name}: checkpoint {key} does not match the selected model")
    quant = model_config.get("quantization_config") or {}
    bits = profile.get("weight_bits", 8)
    if profile["quantization"] == "gguf":
        if quant:
            raise ValueError(f"{name}: use the native BF16 config with the GGUF weights")
        return {key: deepcopy(profile[key]) for key in (
            "model_type", "architectures", "hidden_size", "num_hidden_layers", "intermediate_size")
        } | {"model_family": profile["family"], "quantization_bits": None, "quant_method": "gguf",
             "gguf_quantization": profile["gguf_quantization"],
             "average_bits_per_weight": profile["average_bits_per_weight"]}
    if profile["checkpoint_quant_method"] == "modelopt":
        algos = sorted({layer.get("quant_algo") for layer in (quant.get("quantized_layers") or {}).values()})
        if (quant.get("quant_method") != "modelopt" or quant.get("quant_algo") != profile["modelopt_quant_algo"]
                or algos != profile["modelopt_layer_algos"]):
            raise ValueError(f"{name}: expected the declared ModelOpt mixed-precision checkpoint")
        return {key: deepcopy(profile[key]) for key in (
            "model_type", "architectures", "hidden_size", "num_hidden_layers", "intermediate_size")
        } | {"model_family": profile["family"], "quantization_bits": None, "quant_method": "modelopt",
             "modelopt_layer_algos": algos}
    if quant.get("quant_method") != profile["checkpoint_quant_method"] or quantization_bits(quant) != bits:
        raise ValueError(f"{name}: expected the declared {bits}-bit checkpoint format")
    if quant.get("quant_method") == "compressed-tensors":
        if "checkpoint_format" in profile and quant.get("format") != profile["checkpoint_format"]:
            raise ValueError(f"{name}: incorrect compressed-tensors packing format")
        for group in quant["config_groups"].values():
            if group["weights"].get("type") != profile["weight_type"]:
                raise ValueError(f"{name}: incorrect INT8/FP8 weight type")
            for preset, field in (("weight_group_size", "group_size"),
                                  ("weight_symmetric", "symmetric")):
                if preset in profile and group["weights"].get(field) != profile[preset]:
                    raise ValueError(f"{name}: incorrect {field} in quantized weights")
    elif (quant.get("packing_format") != "auto_round:auto_gptq"
          or quant.get("data_type") != "int" or quant.get("sym") is not True):
        raise ValueError(f"{name}: only symmetric INT8 AutoRound/GPTQ packing is supported")
    return {key: deepcopy(profile[key]) for key in (
        "model_type", "architectures", "hidden_size", "num_hidden_layers", "intermediate_size")
    } | {"model_family": profile["family"], "quantization_bits": bits,
         "quant_method": profile["checkpoint_quant_method"]}


def profile_engine_options(model_config, name, source_options, max_num_seqs=1, *, model_dir=None):
    profile = profile_of(name)
    options = deepcopy(source_options)
    # A source-model kernel or speculative drafter cannot follow a model swap.
    for key in ("speculative_config", "hf_overrides", "attention_backend", "attention_config",
                "linear_backend", "kernel_config", "limit_mm_per_prompt", "language_model_only",
                "load_format", "config_format", "model_loader_extra_config", "model_weights"):
        options.pop(key, None)
    options.update(max_num_seqs=max_num_seqs, trust_remote_code=False)
    if "kv_cache_dtype" in profile:
        options["kv_cache_dtype"] = profile["kv_cache_dtype"]
    if profile["multimodal"]:
        options["language_model_only"] = True
    if profile["checkpoint_quant_method"] == "auto-round":
        # The published config says auto-round, but vLLM 0.28 loads this packing
        # with AutoGPTQ. Keep the source checkpoint untouched and freeze the
        # loader-only override. vLLM detects the unquantized layers from shard metadata.
        quant = deepcopy(model_config["quantization_config"])
        quant.update(quant_method="gptq", desc_act=quant.get("desc_act", False))
        options["hf_overrides"] = {"quantization_config": quant}
    if profile["quantization"] == "gguf":
        if model_dir is None:
            raise ValueError("GGUF engine options require the local checkpoint directory")
        from pathlib import Path
        options.update(load_format="gguf", config_format="hf",
                       model_loader_extra_config={"mm_proj": str(
                           Path(model_dir).resolve() / profile["projector_filename"])})
    return options


def reasoning_settings(name):
    profile = profile_of(name)
    result = {key: deepcopy(profile[key]) for key in (
        "reasoning_parser", "reasoning_delimiter", "reasoning_start_str",
        "reasoning_end_str", "chat_template_kwargs")}
    result.update(reasoning_output_mode="parser", skip_special_tokens=False,
                  reasoning_parser_plugin=None)
    if profile["model_type"] == "muse_glimmer":
        result.update(reasoning_parser_plugin=str(MUSE_PLUGIN.relative_to(ROOT)))
    return result


NATIVE_MTP_PROFILES = (QWEN_AWQ_PROFILE,)
NATIVE_MTP_TOKENS = (1, 2)


def native_mtp_speculative_config(name, spec):
    """Return the only accepted speculative_config: native MTP with 1 or 2 tokens."""
    if (name not in NATIVE_MTP_PROFILES or not isinstance(spec, dict)
            or set(spec) != {"method", "num_speculative_tokens"} or spec["method"] != "mtp"
            or type(spec["num_speculative_tokens"]) is not int
            or spec["num_speculative_tokens"] not in NATIVE_MTP_TOKENS):
        raise ValueError("speculative_config must be native MTP with 1 or 2 tokens on the Qwen3.6 AWQ profile")
    return {"method": "mtp", "num_speculative_tokens": spec["num_speculative_tokens"]}


def validate_model_profile(config, model_config):
    """Reject incompatible formats and stale overrides before any GPU allocation."""
    name = config["model_profile"]
    profile = profile_of(name)
    require_profile_runtime(config["vllm_version"])
    if config["model_identity"] != checkpoint_identity(model_config, name):
        raise ValueError("model_profile identity differs from the pinned checkpoint")
    if config["quantization"] != profile["quantization"]:
        raise ValueError("model_profile quantization loader differs from the preset")
    if config["dtype"] != "bfloat16" or config["tensor_parallel_size"] != 1:
        raise ValueError("A100 profiles require BF16 computation and tensor_parallel_size=1")
    if config["max_model_len"] > 131072:
        raise ValueError("A100 comparison profiles support at most 131072 total tokens")
    options = config["engine_options"]
    allowed_kv = (profile["kv_cache_dtype"],) if "kv_cache_dtype" in profile else ("fp8", "fp8_e4m3", "fp8_e5m2")
    if options.get("kv_cache_dtype") not in allowed_kv:
        raise ValueError("A100 comparison profiles require an FP8 KV cache unless the profile pins another")
    from pathlib import Path
    model_dir = Path(config["model"]).parent if profile["quantization"] == "gguf" else None
    expected = profile_engine_options(model_config, name, options, options.get("max_num_seqs", 1),
                                      model_dir=model_dir)
    if config.get("unified_runtime"):
        # A fresh common-environment freeze explicitly selects the checked
        # FlashInfer/BF16-query path. Model swaps still discard inherited
        # backends, and every other loader/identity guard remains unchanged.
        unified = config["unified_runtime"]
        if (unified.get("model_key") != name
                or config["vllm_version"] != "0.28.0+cu129"
                or options.get("kv_cache_dtype") != profile.get("kv_cache_dtype", "fp8_e5m2")):
            raise ValueError("Unified model profile requires vLLM 0.28 cu129 and E5M2 KV")
        expected["attention_config"] = {"backend": "FLASHINFER", "disable_flashinfer_q_quantization": True}
        if "gemma_a100" in unified:
            from runtime_patches.gemma_a100_vllm028.gemma_ampere_fp8_028 import validate_config
            validate_config(config)
            expected["attention_config"] = {"backend": "TRITON_ATTN"}
    if "speculative_config" in options:
        # Only the checkpoint's own MTP head may be enabled; drafter models,
        # n-gram and other methods remain rejected.
        expected["speculative_config"] = native_mtp_speculative_config(name, options["speculative_config"])
    if options != expected:
        raise ValueError("model_profile engine options contain incompatible model overrides")
    if profile["quantization"] == "gguf":
        if config["revision"] != profile["revision"] or config["tokenizer_revision"] != profile["tokenizer_revision"]:
            raise ValueError("GGUF comparison requires the pinned weight and native tokenizer revisions")
        if config.get("hf_config_path") != config["tokenizer"]:
            raise ValueError("GGUF requires the frozen native tokenizer directory as hf_config_path")
        if not isinstance(config.get("gguf_plugin_version"), str) or not config["gguf_plugin_version"]:
            raise ValueError("GGUF requires an explicit vllm-gguf-plugin version")
        paths = {str((model_dir / profile["filename"]).resolve()): profile["bytes"],
                 str((model_dir / profile["projector_filename"]).resolve()): profile["projector_bytes"]}
        if str(Path(config["model"]).resolve()) != str((model_dir / profile["filename"]).resolve()):
            raise ValueError("GGUF model path must select the pinned non-MTP IQ3_S file")
        if any(Path(path).stat().st_size != size for path, size in paths.items()):
            raise ValueError("GGUF weight size differs from the pinned checkpoint")
    for key, value in reasoning_settings(name).items():
        if key != "chat_template_kwargs" and config.get(key) != value:
            raise ValueError(f"model_profile {key} differs from the preset")
    kwargs = config["chat_template_kwargs"]
    if profile["model_type"] == "muse_glimmer":
        if kwargs.get("reasoning_strength") not in ("low", "medium", "high") or not kwargs.get("current_date"):
            raise ValueError("Muse needs an explicit reasoning_strength and frozen current_date")
    elif kwargs.get("enable_thinking") is not True:
        raise ValueError("Comparison profiles require enable_thinking=true")
