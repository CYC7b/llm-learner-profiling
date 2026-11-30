#!/usr/bin/env python3
"""Prepare one additional model under the existing prompt/data/FP8-KV setup.

Run in the new vLLM environment, after downloading a local checkpoint. Explicit
version arguments allow offline preparation, but are still checked by the
backend against the installed runtime before inference.
"""
import argparse
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learner_profiling.backends import validate_runtime_config
from learner_profiling.io import read_json, write_json
from learner_profiling.model_profiles import (
    PROFILES, checkpoint_identity, profile_engine_options, profile_of,
    reasoning_settings, require_profile_runtime)
from scripts.build_cross_model_config import context_budget, derive as derive_generic


def installed_versions():
    """Report installed identities, importing torch without allocating a GPU."""
    import torch
    versions = {"vllm_version": version("vllm"), "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda}
    for package in ("transformers", "xgrammar", "compressed-tensors", "triton"):
        try:
            versions[package.replace("-", "_") + "_version"] = version(package)
        except PackageNotFoundError:
            pass
    try:
        versions["gguf_plugin_version"] = version("vllm-gguf-plugin")
    except PackageNotFoundError:
        pass
    return versions


def derive(source, model_dir, profile_name, revision, runtime_versions, *,
           max_num_seqs=1, thinking_token_budget=None):
    model_dir = Path(model_dir).resolve()
    profile = profile_of(profile_name)
    require_profile_runtime(runtime_versions.get("vllm_version"))
    for key in ("vllm_version", "torch_version", "cuda_version"):
        if not isinstance(runtime_versions.get(key), str) or not runtime_versions[key]:
            raise ValueError(f"Missing target runtime version: {key}")
    if source["engine_options"].get("kv_cache_dtype") not in ("fp8", "fp8_e4m3", "fp8_e5m2"):
        raise ValueError("The source setup must explicitly use FP8 KV; refusing a silent BF16 conversion")
    if type(max_num_seqs) is not int or not 1 <= max_num_seqs <= source["batch_size"]:
        raise ValueError("max_num_seqs must be in 1..batch_size")
    is_gguf = profile["quantization"] == "gguf"
    tokenizer_dir = model_dir / "tokenizer" if is_gguf else model_dir
    if is_gguf and not runtime_versions.get("gguf_plugin_version"):
        raise ValueError("GGUF requires an explicit vllm-gguf-plugin version")
    model_config = read_json(tokenizer_dir / "config.json")
    identity = checkpoint_identity(model_config, profile_name)
    run_id = f"{source.get('run_id', 'crossmodel')}_{profile_name}"
    args = SimpleNamespace(
        chat_template_file=None, model_family=profile["family"], revision=revision,
        quantization=profile["quantization"], dtype="bfloat16",
        reasoning_parser=profile["reasoning_parser"], reasoning_delimiter=profile["reasoning_delimiter"],
        chat_template_kwargs="{}", run_id=run_id, revision_label=f"crossmodel_{profile_name}",
        max_num_seqs=max_num_seqs,
    )
    source_copy = deepcopy(source)
    # Receipts and source-only generation settings cannot certify a new model.
    for key in ("model_profile", "cross_model_precheck", "cross_model_provenance",
                "reasoning_parser_plugin", "reasoning_parser_plugin_sha256",
                "synthetic_receipt", "smoke_receipt", "target_model_receipt",
                "transformers_version", "lm_format_enforcer_version", "xgrammar_version",
                "compressed_tensors_version", "triton_version", "hf_config_path", "gguf_plugin_version"):
        source_copy.pop(key, None)
    if is_gguf:
        config = derive_generic(source_copy, model_dir, args,
                                model_file=model_dir / profile["filename"],
                                tokenizer_dir=tokenizer_dir,
                                tokenizer_revision=profile["tokenizer_revision"])
    else:
        config = derive_generic(source_copy, model_dir, args)
    config.update(runtime_versions)
    if not is_gguf:
        config.pop("gguf_plugin_version", None)
    config.update(reasoning_settings(profile_name))
    config.update(model_profile=profile_name, model_identity=identity, tensor_parallel_size=1,
                  engine_options=profile_engine_options(model_config, profile_name,
                                                        source["engine_options"], max_num_seqs,
                                                        model_dir=model_dir if is_gguf else None))
    if config.get("unified_runtime"):
        # A checkpoint swap must replace the source model's common-environment
        # identity and GPU gates before validating the newly frozen profile.
        unified = config["unified_runtime"]
        unified.update(model_key=profile_name, gpu_validated=False,
                       context_capacity_validated=False)
        for key in ("gptoss_a100", "gemma_a100", "attention_experiment", "inference_sha256"):
            unified.pop(key, None)
        config["engine_options"]["attention_config"] = {
            "backend": "FLASHINFER", "disable_flashinfer_q_quantization": True}
    if thinking_token_budget is not None:
        if type(thinking_token_budget) is not int or thinking_token_budget < 0:
            raise ValueError("thinking_token_budget must be >= 0 (0 disables the cap)")
        config["thinking_token_budget"] = thinking_token_budget or None
    # Hash is final, after replacing the runtime, reasoning, and model identity.
    validate_runtime_config(config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="Downloaded repository commit SHA")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--length-report", type=Path,
                        help="Optional source-tokenizer estimate; target lengths must be measured again")
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument("--thinking-token-budget", type=int,
                        help="Omit to inherit the source budget; 0 disables the cap")
    for name in ("vllm", "torch", "cuda"):
        parser.add_argument(f"--{name}-version")
    parser.add_argument("--gguf-plugin-version", help="Required for offline GGUF config preparation")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    versions = {f"{name}_version": getattr(args, f"{name}_version") for name in ("vllm", "torch", "cuda")}
    if any(versions.values()) and not all(versions.values()):
        parser.error("Specify all three runtime versions, or omit all to inspect the installed environment")
    if not any(versions.values()):
        versions = installed_versions()
    if args.gguf_plugin_version:
        versions["gguf_plugin_version"] = args.gguf_plugin_version
    source = read_json(args.source_config)
    config = derive(source, args.model_dir, args.profile, args.revision, versions,
                    max_num_seqs=args.max_num_seqs, thinking_token_budget=args.thinking_token_budget)
    if args.length_report:
        config["cross_model_precheck"] = context_budget(config, args.length_report)
    config["cross_model_provenance"] = {
        "source_model_family": source["model_family"],
        "checkpoint_repository": profile_of(args.profile)["repository"],
        "target_model_validated": False,
        "note": "Infrastructure preparation only. Re-measure target-tokenizer lengths and GPU capacity; "
                "the source model's validation receipts and concurrency do not transfer.",
    }
    write_json(args.output, config)
    print(f"Wrote {args.output}: {args.profile}, {config['quantization']}, "
          f"KV={config['engine_options']['kv_cache_dtype']}, max_num_seqs={args.max_num_seqs}")


if __name__ == "__main__":
    main()
