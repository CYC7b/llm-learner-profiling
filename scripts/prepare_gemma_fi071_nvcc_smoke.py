#!/usr/bin/env python3
"""Gemma 4 31B with FlashInfer 0.7.1 FP8 KV on A100, JIT built without --compress-mode=size.

Diagnosis 484901: DICC A100 nodes run driver 535.216.03 (CUDA 12.2), which cannot load fatbins
built with --compress-mode=size; FlashInfer 0.7 adds that flag to every JIT module, so smokes
483972 and 484781 failed with "device kernel image is invalid". Dropping only that flag, all six
FlashInfer 0.7.1 FP8 E5M2 cases at Gemma 4 shapes matched a float32 reference.

This smoke reruns 484781's arm unchanged (separate vllm028-cu129-fi071 venv, DY001-DY032 at
max_num_seqs=32, phase schedule, require_evidence_refs) with FLASHINFER_NVCC set to the pinned
wrapper runtime_patches/flashinfer_sm80_nvcc/nvcc; the installed FlashInfer is unchanged. The
kernel probe runs first. Throughput compares with 483972's Triton arm; accuracy with 484681's
round 1. Not a formal result.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, value_hash, write_json

PREP = Path("results/pr6_preparation/gemma_fi071_nvcc_smoke_20261012")
RUN_ID = "gemma_fi071_nvcc_smoke_20261012"
ARM = "gemma_flashinfer_071_nvcc"
SEQUENCES = tuple(f"DY{n:03d}" for n in range(1, 33))
SOURCE = ROOT / "results/pr6_preparation/gemma_fi071_smoke_20261012/gemma_flashinfer_071.json"
WRAPPER = Path("runtime_patches/flashinfer_sm80_nvcc/nvcc")
SCRIPTS = ("prepare_gemma_fi071_nvcc_smoke.py", "prepare_gemma_fi071_smoke.py", "smoke_gemma_fi071.py",
           "smoke_gemma_fi071_nvcc.sbatch", "probe_flashinfer_gemma_sm80.py", "smoke_gemma_v8.py",
           "prepare_gemma_v8_smoke.py", "prepare_formal_async_repeats.py")


def derive(source):
    config = deepcopy(source)
    experiment = config["unified_runtime"]["attention_experiment"]
    experiment.update(arm=ARM, nvcc_wrapper={"path": str(WRAPPER),
                                             "drops": ["--compress-mode=size"], "diagnosis_job": 484901,
                                             "driver": "535.216.03 (CUDA 12.2)"})
    config["unified_runtime"]["note"] = ("Gemma FlashInfer 0.7.1 FP8 A100 smoke, JIT without --compress-mode=size: "
                                         f"{len(SEQUENCES)} sequences at max_num_seqs={config['engine_options']['max_num_seqs']}.")
    config.update(run_id=f"{RUN_ID}_{ARM}", experiment_revision=f"{RUN_ID}_{ARM}")
    return config


def prepare():
    if (ROOT / PREP / "frozen_inputs.json").exists():
        raise ValueError("Refusing to overwrite a frozen smoke")
    config = derive(read_json(SOURCE))
    write_json(ROOT / PREP / f"{ARM}.json", config)
    write_json(ROOT / PREP / "run_plan.json", {
        "run_id": RUN_ID, "arm": ARM, "config": str(PREP / f"{ARM}.json"), "gpu_allocations": 1,
        "walltime": "02:30:00", "after_job": 484914, "sequences": list(SEQUENCES), "slots": 2 * len(SEQUENCES),
        "max_num_seqs": config["engine_options"]["max_num_seqs"], "schedule": "phase (all W1, then all W2)",
        "kernel_probe_first": True, "isolated_cold_cache": True, "reuse_responses": False,
        "comparison": {"throughput": "483972 gemma_triton_compat (same slots, schedule and concurrency)",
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


def check_environment(config):
    """484781's checks (FlashInfer 0.7.1 and vLLM from the fi071 venv, SM80 gate) plus the pinned wrapper."""
    from scripts.prepare_gemma_fi071_smoke import check_environment as fi071_environment
    report = fi071_environment(config)
    wrapper = Path(os.environ.get("FLASHINFER_NVCC", "")).resolve()
    report.update(flashinfer_nvcc=str(wrapper))
    return report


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
