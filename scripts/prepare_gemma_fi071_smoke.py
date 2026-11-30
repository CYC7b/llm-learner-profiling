#!/usr/bin/env python3
"""Gemma 4 31B on A100 with FlashInfer 0.7.1 FP8 KV: one smoke arm in a separate venv.

FlashInfer 0.7.1 (2026-10-09) is the first release containing upstream commit 51dfe7ad, which
admits FP8 KV with head_dim > 256 on SM80+. No vLLM release pins it: vLLM 0.28.0 declares
flashinfer-python==0.6.16.post3 (no SM80 FP8/head-512) and 0.31.0 pins 0.7.0.post1 (no fix). The
venv /scr/user/caoyichen/apps/vllm028-cu129-fi071/venv therefore reinstalls the shared venv's
uv freeze with flashinfer-python overridden to 0.7.1, which adds only nccl-extensions 0.1.0. The
shared vllm028-cu129 venv is untouched. A static check found every FlashInfer symbol and keyword
vLLM 0.28 uses present in 0.7.1; only the GPU can show the kernels load.

Smoke 483972's FlashInfer arm (0.7.0.post1 plus a two-file backport) failed its first prefill plan
with "device kernel image is invalid". This smoke first runs scripts/probe_flashinfer_gemma_sm80.py
(sliding 256 and global 512 heads, prefill and tensor-core decode, against a float32 reference),
then the 483972 FlashInfer arm unchanged except for the FlashInfer build and
require_evidence_refs=True (as in formal run 484681): DY001-DY032 W1/W2 at max_num_seqs=32 with
the phase schedule, so throughput is comparable with 483972's Triton arm. Not a formal result.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, value_hash, write_json

PREP = Path("results/pr6_preparation/gemma_fi071_smoke_20261012")
RUN_ID = "gemma_fi071_smoke_20261012"
ARM = "gemma_flashinfer_071"
SEQUENCES = tuple(f"DY{n:03d}" for n in range(1, 33))
SOURCE = ROOT / "results/pr6_preparation/gemma_v8_smoke_20261011/gemma_flashinfer_updated.json"
VENV = "/scr/user/caoyichen/apps/vllm028-cu129-fi071/venv"
FLASHINFER = {"version": "0.7.1",
              "wheel": "flashinfer_python-0.7.1-py3-none-any.whl",
              "upstream_fix_commit": "51dfe7ad5bd7ffad0e68567462b3ea8c4bdcd14b",
              "vllm_declared_pin": "flashinfer-python==0.6.16.post3 (overridden)",
              "added_dependencies": {"nccl-extensions": "0.1.0"}}
SCRIPTS = ("prepare_gemma_fi071_smoke.py", "smoke_gemma_fi071.py", "smoke_gemma_fi071.sbatch",
           "probe_flashinfer_gemma_sm80.py", "smoke_gemma_v8.py", "prepare_gemma_v8_smoke.py",
           "prepare_formal_async_repeats.py")


def derive(source):
    config = deepcopy(source)
    unified = config["unified_runtime"]
    unified["attention_experiment"] = {"arm": ARM, "flashinfer_version": FLASHINFER["version"], "venv": VENV,
                                       "flashinfer_release": FLASHINFER, "query_dtype": "bfloat16",
                                       "gpu_validated": False}
    unified["note"] = ("Gemma FlashInfer 0.7.1 FP8 A100 smoke under the v8 task: "
                       f"{len(SEQUENCES)} sequences at max_num_seqs={config['engine_options']['max_num_seqs']}.")
    config.update(run_id=f"{RUN_ID}_{ARM}", experiment_revision=f"{RUN_ID}_{ARM}", require_evidence_refs=True)
    return config


def prepare():
    if (ROOT / PREP / "frozen_inputs.json").exists():
        raise ValueError("Refusing to overwrite a frozen smoke")
    config = derive(read_json(SOURCE))
    write_json(ROOT / PREP / f"{ARM}.json", config)
    write_json(ROOT / PREP / "run_plan.json", {
        "run_id": RUN_ID, "arm": ARM, "config": str(PREP / f"{ARM}.json"), "gpu_allocations": 1,
        "walltime": "02:30:00", "after_job": 484681, "sequences": list(SEQUENCES), "slots": 2 * len(SEQUENCES),
        "max_num_seqs": config["engine_options"]["max_num_seqs"], "schedule": "phase (all W1, then all W2)",
        "kernel_probe_first": True, "isolated_cold_cache": True, "reuse_responses": False,
        "comparison": {"throughput": "483972 gemma_triton_compat (same slots, schedule and concurrency)",
                       "accuracy": "484681 round 1, DY001-DY032 (same task incl. require_evidence_refs)"},
        "venv": VENV, "flashinfer": FLASHINFER, "not_a_formal_result": True})
    data = (ROOT / config["templates_path"]).parent.parent
    paths = list((ROOT / PREP).glob("*.json"))
    paths += sorted((ROOT / "learner_profiling").glob("*.py"))
    paths += [ROOT / "scripts" / name for name in SCRIPTS]
    paths += [ROOT / "configs/unified_runtime.json", SOURCE]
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
    """Pinned core packages, FlashInfer 0.7.1 and vLLM loaded from the separate venv, SM80 arch gate open."""
    from scripts.prepare_gemma_v8_smoke import check_environment as core_environment
    report = core_environment(config)
    import flashinfer
    import vllm
    for module in (flashinfer, vllm):
        if not Path(module.__file__).resolve().is_relative_to(Path(VENV).resolve()):
            raise ValueError(f"{module.__name__} did not load from {VENV}")
    import torch
    from unittest.mock import patch
    from flashinfer.jit.attention import modules

    class Context:
        @staticmethod
        def get_nvcc_flags_list(supported_major_versions):
            return supported_major_versions
    with patch.object(modules, "current_compilation_context", Context):
        for fn in (modules._fa2_head_dim_nvcc_flags, modules._fa2_prefill_head_dim_nvcc_flags):
            if 8 not in fn(512, 512, torch.float8_e5m2):
                raise ValueError("FlashInfer still excludes SM80 FP8/head512")
    report.update(vllm_origin=vllm.__file__, large_head_fp8_sm80_arch_gate_passed=True)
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
