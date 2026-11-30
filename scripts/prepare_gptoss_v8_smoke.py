#!/usr/bin/env python3
"""GPT-OSS-20b on A100 under the current v8 task: a 64-sequence smoke sized for concurrency 64.

GPT-OSS last generated in 482208 (one sequence, v4-complete task, Harmony output, Triton
attention with the scoped SM80 E5M2 bootstrap and the Harmony thinking-budget fix). This smoke
keeps that model configuration (MXFP4 weights, Harmony boundaries, reasoning effort medium) and
replaces every task setting with 483785's (Stage 2 v8 restore, DTO v2, low-floor Stage 1
protocol, exercise-table encoding, seed and budgets), adding require_evidence_refs as in the
formal Gemma run 484681. Configuration decisions (2026-10-12): smoke first, max_num_seqs=64, medium.

DY001-DY064 (128 slots) run through the formal dynamic runner with the phase schedule at
max_num_seqs=64, recording KV capacity, live settings, throughput and preemptions, then the
Gold100 evaluation. language_model_only is dropped: GPT-OSS is text-only and 482208 ran without
it. Not a formal result.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.synthetic import runtime_settings
from learner_profiling.io import ROOT, read_json, write_json

PREP = Path("results/pr6_preparation/gptoss_v8_smoke_20261012")
RUN_ID = "gptoss_v8_smoke_20261012"
ARM = "gpt-oss-20b"
CONCURRENCY = 64
SEQUENCES = tuple(f"DY{n:03d}" for n in range(1, CONCURRENCY + 1))
TASK_SOURCE = ROOT / "results/pr6_preparation/qwen36_stage2_v8_restore_c32_source_20261011/runtime_config.json"
MODEL_SOURCE = ROOT / "results/pr6_preparation/gptoss20b_v8_c64_source_20261012/runtime_config.json"
PATCH_DIR = Path("runtime_patches/gptoss_a100_vllm028")
SCRIPTS = ("prepare_gptoss_v8_smoke.py", "smoke_gptoss_v8.py", "smoke_gptoss_v8.sbatch", "smoke_gemma_v8.py",
           "prepare_gemma_v8_smoke.py", "prepare_formal_async_repeats.py")


def derive(task, model):
    from scripts.prepare_gemma_v8_smoke import MODEL_KEYS
    config = deepcopy(task)
    for key in MODEL_KEYS:
        if key in model:
            config[key] = deepcopy(model[key])
        else:
            config.pop(key, None)
    unified = deepcopy(task["unified_runtime"])
    for key in ("model_key", "attention_experiment", "gemma_a100"):
        unified.pop(key, None)
    compatibility = deepcopy(model["unified_runtime"]["gptoss_a100"])
    # Package-relative; generation runs with cwd at the package root.
    compatibility["patch_files"] = sorted(str(PATCH_DIR / path.name) for path in (ROOT / PATCH_DIR).glob("*.py"))
    unified.update(model_key=model["unified_runtime"]["model_key"], gptoss_a100=compatibility,
                   gpu_validated=False, context_capacity_validated=False,
                   note=f"GPT-OSS-20b A100 smoke under the v8 task: {len(SEQUENCES)} sequences at max_num_seqs={CONCURRENCY}.")
    config["unified_runtime"] = unified
    options = deepcopy(task["engine_options"])
    options.pop("language_model_only", None)
    options["attention_config"] = deepcopy(model["engine_options"]["attention_config"])
    options.update(max_num_seqs=CONCURRENCY, max_cudagraph_capture_size=CONCURRENCY)
    config["engine_options"] = options
    config.update(run_id=f"{RUN_ID}_{ARM}", experiment_revision=f"{RUN_ID}_{ARM}", authorization=None,
                  require_evidence_refs=True, repeats=1, planned_sequences=len(SEQUENCES),
                  planned_slots=2 * len(SEQUENCES))
    config.pop("profiling_execution", None)
    return config


def prepare():
    if (ROOT / PREP / "frozen_inputs.json").exists():
        raise ValueError("Refusing to overwrite a frozen smoke")
    from learner_profiling.gptoss_harmony import validate as validate_harmony
    from runtime_patches.gptoss_a100_vllm028.gptoss_ampere_fp8_028 import validate_config
    config = derive(read_json(TASK_SOURCE), read_json(MODEL_SOURCE))
    validate_harmony(config)
    validate_config(config)
    write_json(ROOT / PREP / f"{ARM}.json", config)
    write_json(ROOT / PREP / "run_plan.json", {
        "run_id": RUN_ID, "arm": ARM, "config": str(PREP / f"{ARM}.json"),
        "runtime_settings": runtime_settings(config), "gpu_allocations": 1, "walltime": "01:30:00",
        "after_job": 484901, "sequences": list(SEQUENCES), "slots": 2 * len(SEQUENCES), "max_num_seqs": CONCURRENCY,
        "schedule": "phase (all W1, then all W2)", "isolated_cold_cache": True, "reuse_responses": False,
        "not_a_formal_result": True})
    data = (ROOT / config["templates_path"]).parent.parent
    paths = list((ROOT / PREP).glob("*.json"))
    paths += sorted((ROOT / "learner_profiling").glob("*.py"))
    paths += sorted((ROOT / PATCH_DIR).glob("*.py"))
    paths += [ROOT / "scripts" / name for name in SCRIPTS]
    paths += [ROOT / "configs/unified_runtime.json", TASK_SOURCE, MODEL_SOURCE]
    paths += sorted((ROOT / "schemas").rglob("*.json"))
    paths += sorted(p for p in (ROOT / Path(config["prompt_path"]).parent).iterdir() if p.is_file())
    paths += [ROOT / config["templates_path"], data / "accepted_reference.jsonl", data / "inputs/sequence_manifest.jsonl"]
    write_json(ROOT / PREP / "frozen_inputs.json", {"artifacts": [
        str(p.relative_to(ROOT)) for p in sorted(set(paths))]})
    return verify()


def verify():
    read_json(ROOT / PREP / "frozen_inputs.json")
    read_json(ROOT / PREP / f"{ARM}.json")
    return {"passed": True, "arm": ARM, "gpu_validated": False}


def check_environment():
    from importlib.metadata import version
    from scripts.prepare_gemma_v8_smoke import CORE
    if sys.version_info[:2] != (3, 11):
        raise ValueError("Smoke requires Python 3.11")
    for package, expected in CORE.items():
        if version(package) != expected:
            raise ValueError(f"Unexpected installed {package} version")
    return {package: version(package) for package in (*CORE, "flashinfer-python", "xgrammar")}


def preflight():
    verify()
    config = read_json(ROOT / PREP / f"{ARM}.json")
    environment = check_environment()
    import xgrammar as xgr
    from learner_profiling.backends import VLLMBackend
    from learner_profiling.gptoss_harmony import structured_outputs
    from scripts.prepare_formal_async_repeats import request_schemas
    from scripts.prepare_gemma_v8_smoke import length_report
    from vllm.engine.arg_utils import EngineArgs
    backend = VLLMBackend(config)  # checkpoint, tokenizer, Harmony and unified-runtime validation
    EngineArgs(**backend.engine_kwargs(config))
    params = backend._sampling_params_for(config)
    if params.seed != config["seed"] or params.thinking_token_budget != config["thinking_token_budget"]:
        raise ValueError("Seed or thinking budget did not reach SamplingParams")
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(backend.tokenizer))
    schemas = request_schemas(config)
    distinct = sorted({json.dumps(schema, sort_keys=True) for schema in schemas.values()})
    for text in distinct:
        compiler.compile_json_schema(text)
        structured_outputs(backend.tokenizer, json.loads(text))  # native Harmony structural tag
    for path in config["unified_runtime"]["gptoss_a100"]["patch_files"]:
        if Path(path).is_absolute() or not (ROOT / path).is_file():
            raise ValueError(f"Bootstrap pin must be package-relative: {path}")
    result = {"passed": True, "arm": ARM, "environment": environment, "lengths": length_report(config, backend),
              "request_grammars_compiled": {"slots": len(schemas), "distinct": len(distinct),
                                            "harmony_structural_tags": len(distinct)},
              "seed": params.seed, "max_tokens": params.max_tokens, "thinking_token_budget": params.thinking_token_budget,
              "reasoning_effort": config["chat_template_kwargs"].get("reasoning_effort"),
              "max_num_seqs": config["engine_options"]["max_num_seqs"], "cwd": os.getcwd(),
              "gpu_validated": False}
    write_json(ROOT / PREP / f"cpu_preflight_{ARM}.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    print(preflight() if args.preflight else verify() if args.verify else prepare(), flush=True)
