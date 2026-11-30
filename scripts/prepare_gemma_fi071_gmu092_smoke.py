#!/usr/bin/env python3
"""Gemma FlashInfer 0.7.1 FP8 smoke (wrapper-built JIT) at gpu_memory_utilization 0.92.

Smoke 485122 (2026-10-13) passed its kernel probe and started the engine on FLASHINFER with
full CUDA graphs and the same 43,633 KV blocks as the Triton arm, then ran out of memory in its
first generation batch: an inductor buffer of 672 MiB with 655 MiB free at 0.95. FlashInfer's
runtime memory is evidently not fully covered by vLLM's start-up profiling. Configuration decision
(2026-10-13): rerun with gpu_memory_utilization 0.92 (about 2.4 GB more headroom,
a few percent fewer KV blocks; 483972's Triton arm had no preemptions at this concurrency).
Everything else is 485122's arm. Runs after the GPT-OSS formal run 485390. Not a formal result.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, value_hash, write_json
from scripts.prepare_gemma_fi071_nvcc_smoke import WRAPPER, check_environment

PREP = Path("results/pr6_preparation/gemma_fi071_gmu092_smoke_20261013")
RUN_ID = "gemma_fi071_gmu092_smoke_20261013"
ARM = "gemma_flashinfer_071_gmu092"
SEQUENCES = tuple(f"DY{n:03d}" for n in range(1, 33))
SOURCE = ROOT / "results/pr6_preparation/gemma_fi071_nvcc_smoke_20261012/gemma_flashinfer_071_nvcc.json"
GPU_MEMORY_UTILIZATION = 0.92
SCRIPTS = ("prepare_gemma_fi071_gmu092_smoke.py", "prepare_gemma_fi071_nvcc_smoke.py", "prepare_gemma_fi071_smoke.py",
           "smoke_gemma_fi071.py", "smoke_gemma_fi071_gmu092.sbatch", "probe_flashinfer_gemma_sm80.py",
           "smoke_gemma_v8.py", "prepare_gemma_v8_smoke.py", "prepare_formal_async_repeats.py")


def derive(source):
    config = deepcopy(source)
    config["engine_options"]["gpu_memory_utilization"] = GPU_MEMORY_UTILIZATION
    experiment = config["unified_runtime"]["attention_experiment"]
    experiment.update(arm=ARM, memory_retry={"after_job": 485122, "gpu_memory_utilization": [0.95, GPU_MEMORY_UTILIZATION],
                                             "reason": "CUDA OOM, 672 MiB short in the first generation batch"})
    config["unified_runtime"]["note"] = ("Gemma FlashInfer 0.7.1 FP8 A100 smoke, wrapper-built JIT, gpu_memory_utilization "
                                         f"{GPU_MEMORY_UTILIZATION}: {len(SEQUENCES)} sequences at max_num_seqs="
                                         f"{config['engine_options']['max_num_seqs']}.")
    config.update(run_id=f"{RUN_ID}_{ARM}", experiment_revision=f"{RUN_ID}_{ARM}")
    return config


def prepare():
    if (ROOT / PREP / "frozen_inputs.json").exists():
        raise ValueError("Refusing to overwrite a frozen smoke")
    config = derive(read_json(SOURCE))
    write_json(ROOT / PREP / f"{ARM}.json", config)
    write_json(ROOT / PREP / "run_plan.json", {
        "run_id": RUN_ID, "arm": ARM, "config": str(PREP / f"{ARM}.json"), "gpu_allocations": 1,
        "walltime": "02:30:00", "after_job": 485390, "sequences": list(SEQUENCES), "slots": 2 * len(SEQUENCES),
        "max_num_seqs": config["engine_options"]["max_num_seqs"], "schedule": "phase (all W1, then all W2)",
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION, "kernel_probe_first": True, "isolated_cold_cache": True,
        "reuse_responses": False,
        "comparison": {"throughput": "483972 gemma_triton_compat (same slots, schedule and concurrency; 0.95)",
                       "accuracy": "484681 round 1, DY001-DY032 (same task incl. require_evidence_refs)"},
        "not_a_formal_result": True})
    data = (ROOT / config["templates_path"]).parent.parent
    paths = list((ROOT / PREP).glob("*.json"))
    paths += sorted((ROOT / "learner_profiling").glob("*.py"))
    paths += [ROOT / "scripts" / name for name in SCRIPTS]
    paths += [ROOT / WRAPPER, ROOT / "configs/unified_runtime.json", SOURCE]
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


def preflight():
    verify()
    config = read_json(ROOT / PREP / f"{ARM}.json")
    environment = check_environment(config)
    import xgrammar as xgr
    from learner_profiling.backends import VLLMBackend
    from scripts.prepare_formal_async_repeats import request_schemas
    from scripts.prepare_gemma_v8_smoke import length_report
    from vllm.engine.arg_utils import EngineArgs
    backend = VLLMBackend(config)  # checkpoint, tokenizer, profile and unified-runtime validation
    EngineArgs(**backend.engine_kwargs(config))
    params = backend._sampling_params_for(config)
    if params.seed != config["seed"] or params.thinking_token_budget != config["thinking_token_budget"]:
        raise ValueError("Seed or thinking budget did not reach SamplingParams")
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(backend.tokenizer))
    schemas = request_schemas(config)
    for text in sorted({json.dumps(schema, sort_keys=True) for schema in schemas.values()}):
        compiler.compile_json_schema(text)
    result = {"passed": True, "arm": ARM, "environment": environment, "lengths": length_report(config, backend),
              "request_grammars_compiled": {"slots": len(schemas), "distinct": len({value_hash(s) for s in schemas.values()})},
              "seed": params.seed, "max_tokens": params.max_tokens, "thinking_token_budget": params.thinking_token_budget,
              "max_num_seqs": config["engine_options"]["max_num_seqs"],
              "gpu_memory_utilization": config["engine_options"]["gpu_memory_utilization"],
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
