#!/usr/bin/env python3
"""Freeze fresh configs for all five checkpoints in the installed common venv."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.backends import validate_runtime_config
from learner_profiling.engagement_policy import TWO_WEEK_POLICY_REVISION
from learner_profiling.io import ROOT, read_json, write_json
from scripts.build_model_profile_config import derive, installed_versions

PATCH = ROOT / "runtime_patches/gptoss_a100_vllm028"


def fresh_runtime(source, key, versions):
    config = deepcopy(source)
    for name in ("authorization", "config_value_sha256", "synthetic_receipt", "smoke_receipt",
                 "target_model_receipt", "a100_fp8_compatibility", "lm_format_enforcer_version",
                 "cross_model_precheck", "prior_run_job_id", "prior_runtime_config_value_sha256"):
        config.pop(name, None)
    config.update(versions)
    if config["quantization"] != "gguf":
        config.pop("gguf_plugin_version", None)
    config.update(authorization=None, run_id=f"unified028_{key}",
                  experiment_revision=f"unified028_{key}", tensor_parallel_size=1)
    engine = config["engine_options"]
    for name in ("attention_backend", "attention_config", "speculative_config"):
        engine.pop(name, None)
    engine.update(kv_cache_dtype="fp8_e5m2", max_num_seqs=1)
    backend = "TRITON_ATTN" if key == "gpt-oss-20b" else "FLASHINFER"
    engine["attention_config"] = {"backend": backend}
    if key != "gpt-oss-20b":
        engine["attention_config"]["disable_flashinfer_q_quantization"] = True
        engine["language_model_only"] = True
    else:
        engine.pop("limit_mm_per_prompt", None)
        engine.pop("language_model_only", None)
        from learner_profiling.gptoss_harmony import configure
        config = configure(config)
        # Including the bootstrap in unified_runtime also records it in runtime_settings.
    config["unified_runtime"] = {
        "model_key": key,
        "stage1_rule_revision": TWO_WEEK_POLICY_REVISION,
        "gpu_validated": False, "context_capacity_validated": False,
        "note": "CPU preparation only; new model/runtime requires a fresh GPU gate and receipts.",
    }
    if key == "gpt-oss-20b":
        config["unified_runtime"]["gptoss_a100"] = {
            "query_dtype": "bfloat16",
        }
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--gptoss-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError(f"Refusing to overwrite {args.output}")
    manifest = ROOT / "configs/unified_runtime.json"
    expected = read_json(manifest)
    versions = installed_versions()
    for name, value in expected["pins"].items():
        from importlib.metadata import version
        if version(name) != value:
            raise ValueError(f"Unexpected runtime {name}: {version(name)} != {value}")
    if versions.get("gguf_plugin_version") != expected["gguf"]["expected_version"]:
        raise ValueError("Build the pinned GGUF plugin before freezing the five configurations")
    source = read_json(args.source_config)
    if source["engine_options"]["kv_cache_dtype"] != "fp8_e5m2":
        raise ValueError("Expected an FP8 E5M2 KV source setup")
    selection = read_json(ROOT / "configs/comparison_models.json")
    primary = selection.get("primary_baseline")
    if primary:
        print(f"Hashing and preparing {primary['profile']}", flush=True)
        primary_config = derive(source, Path(primary["dicc_model_dir"]), primary["profile"],
                                primary["revision"], versions, max_num_seqs=1)
        configs = [(primary["profile"], primary_config)]
    else:
        configs = [("qwen3.6-27b-w8a16-gptq", source)]
    configs.append(("gpt-oss-20b", read_json(args.gptoss_config)))
    for model in selection["additional_baselines"]:
        print(f"Hashing and preparing {model['profile']}", flush=True)
        config = derive(source, Path(model["dicc_model_dir"]), model["profile"],
                        model["revision"], versions, max_num_seqs=1)
        configs.append((model["profile"], config))
    args.output.mkdir(parents=True)
    index = {"scope": "Preparation; no GPU/formal validation receipt", "versions": versions,
             "models": [],
             "gptoss_source": str(args.gptoss_config)}
    for key, original in configs:
        config = fresh_runtime(original, key, versions)
        print(f"Validating local checkpoint: {key}", flush=True)
        validate_runtime_config(config)
        path = args.output / f"{key}.json"
        write_json(path, config)
        index["models"].append({"key": key, "config": str(path.resolve()),
                                "attention_backend": config["engine_options"]["attention_config"]["backend"]})
    write_json(args.output / "index.json", index)
    print(f"Prepared {len(configs)} fresh model configs: {args.output}", flush=True)


if __name__ == "__main__":
    main()
