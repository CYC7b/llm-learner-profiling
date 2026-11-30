#!/usr/bin/env python3
"""Check the installed five-model runtime and native tokenizer/parser/loader APIs.

No GPU is requested and no model tensors are materialized. This report cannot
certify GPU kernels, numerical accuracy, throughput, or full-context capacity.
"""
import argparse
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite preflight report")
    if os.environ.get("GPTOSS_A100_FP8_COMPAT_028"):
        raise ValueError("Run CPU preflight outside the GPU bootstrap")
    import torch
    from vllm.plugins import load_general_plugins
    load_general_plugins()
    from vllm.config import AttentionConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.reasoning import ReasoningParserManager
    from vllm.transformers_utils.config import get_config
    from learner_profiling.backends import VLLMBackend
    from scripts.build_model_profile_config import installed_versions
    report = {"passed": False, "scope": "CPU/native API preparation only; no GPU execution",
              "gpu_allocation": False, "versions": installed_versions(), "models": []}
    manifest = read_json(ROOT / "configs/unified_runtime.json")
    report["pinned_packages"] = {name: version(name) for name in manifest["pins"]}
    if report["pinned_packages"] != manifest["pins"]:
        raise ValueError("Installed packages differ from the unified manifest")
    write_json(args.output, report)
    from vllm_gguf_plugin import _C_gguf
    from vllm_gguf_plugin.weights_adapter.qwen3_5 import QWEN35_MODEL_TYPES
    elf = subprocess.run(["readelf", "-d", _C_gguf.__file__], check=True, capture_output=True, text=True).stdout
    if "libcudart.so.12" not in elf or "libcudart.so.13" in elf:
        raise ValueError("GGUF binary was not linked against the CUDA 12 runtime")
    report["gguf_extension"] = {"path": _C_gguf.__file__,
                               "cuda_runtime": "libcudart.so.12", "qwen35_adapter": "qwen3_5" in QWEN35_MODEL_TYPES,
                               "native_import_passed": True}
    for item in read_json(args.index)["models"]:
        config = read_json(item["config"])
        key = item["key"]
        print(f"CPU preflight {key}", flush=True)
        native_dir = config.get("hf_config_path") or config["model"]
        native = get_config(native_dir, trust_remote_code=False, revision=config["revision"], config_format="hf")
        arches = list(native.architectures)
        for architecture in arches:
            if architecture not in ModelRegistry.get_supported_archs():
                raise ValueError(f"Unregistered native model: {architecture}")
        # Only the architecture selector runs here; full ModelConfig creation
        # and create_engine_config include hardware gates left to the GPU probe.
        registry_context = SimpleNamespace(model_impl="vllm", convert_type="none", runner_type="generate", hf_config=native)
        model_cls, resolved_arch = ModelRegistry.resolve_model_cls(arches, registry_context)
        # Backend initialization verifies local checkpoint files, dtype,
        # versions, profile identity and tokenizer; it leaves engine=None.
        backend = VLLMBackend(config)
        if backend.engine is not None:
            raise RuntimeError("CPU preflight unexpectedly constructed an engine")
        messages = [{"role": "system", "content": "Return JSON in your final answer."},
                    {"role": "user", "content": 'Return {"status":"ready"}.'}]
        tokens = backend.tokens(messages)
        text = backend.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **config["chat_template_kwargs"])
        if not tokens:
            raise ValueError("Empty native chat prompt")
        if config.get("reasoning_parser_plugin"):
            ReasoningParserManager.import_reasoning_parser(config["reasoning_parser_plugin"])
        parser_cls = ReasoningParserManager.get_reasoning_parser(config["reasoning_parser"])
        reasoning_parser = parser_cls(backend.tokenizer, chat_template_kwargs=config["chat_template_kwargs"])
        attention = AttentionConfig(**config["engine_options"]["attention_config"])
        # This verifies EngineArgs keyword compatibility without driver/device
        # discovery or memory planning (create_engine_config is a GPU gate).
        engine_args = EngineArgs(
            model=config["model"], tokenizer=config["tokenizer"], revision=config["revision"],
            tokenizer_revision=config["tokenizer_revision"], quantization=config["quantization"],
            dtype=config["dtype"], max_model_len=config["max_model_len"],
            tensor_parallel_size=config["tensor_parallel_size"], seed=config["seed"],
            **({"hf_config_path": config["hf_config_path"]} if config.get("hf_config_path") else {}),
            **config["engine_options"])
        quant_cls = get_quantization_config(config["quantization"])
        quant_config = quant_cls.from_config(read_json(Path(native_dir) / "config.json").get("quantization_config") or {})
        if quant_config.get_min_capability() > 80 or torch.bfloat16 not in quant_config.get_supported_act_dtypes():
            raise ValueError(f"Quantization {config['quantization']} excludes SM80/BF16")
        row = {"key": key, "architecture": resolved_arch, "model_class": model_cls.__name__,
               "native_config_class": type(native).__name__, "native_prompt_tokens": len(tokens),
               "native_prompt_chars": len(text),
               "parser_class": type(reasoning_parser).__name__, "quantization_class": quant_cls.__name__,
               "attention_backend": str(attention.backend), "kv_cache_dtype": config["engine_options"]["kv_cache_dtype"],
               "checkpoint_and_tokenizer_verified": True, "engine_args_accepted": True, "passed": True,
               "full_engine_config_built": False,
               "full_128k_capacity_validated": False}
        if config["quantization"] == "gguf":
            import gguf
            reader = gguf.GGUFReader(config["model"])
            row["gguf_tensor_types"] = dict(Counter(t.tensor_type.name for t in reader.tensors))
            row["gguf_tensor_count"] = len(reader.tensors)
            if not row["gguf_tensor_types"].get("IQ3_S"):
                raise ValueError("The selected mixed GGUF does not contain IQ3_S tensors")
            del reader
        report["models"].append(row)
        write_json(args.output, report)
    report["passed"] = len(report["models"]) == 5 and all(row["passed"] for row in report["models"])
    write_json(args.output, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
