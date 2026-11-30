#!/usr/bin/env python3
"""Gemma 4 31B on A100: two attention arms under the current v8 task, sized to choose concurrency.

Gemma has never generated on an A100: in 482208 the pinned FlashInfer rejected FP8 KV with its
512-dim global heads on SM80. The 2026-10-08 three-arm preparation froze two candidates but was
never submitted. This smoke reuses those two model configurations and replaces every task
setting with 483785's (Stage 2 v8 restore, DTO v2, low-floor Stage 1 protocol, exercise-table
encoding, seed and budgets), so a formal Gemma run differs from 483785 only in the model.

Each arm runs DY001-DY032 (64 slots) through the formal dynamic runner at max_num_seqs=32 in a
fresh process, recording the engine's KV capacity, live CUDA-graph and attention settings,
per-phase throughput and vLLM preemptions, then evaluates against Gold100. CPU preflight
counts every Gold100 slot with the Gemma tokenizer. Not a formal result.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, read_jsonl, value_hash, write_json

PREP = Path("results/pr6_preparation/gemma_v8_smoke_20261011")
RUN_ID = "gemma_v8_smoke_20261011"
CORE = {"vllm": "0.28.0+cu129", "torch": "2.13.0+cu129", "transformers": "5.15.0"}
ARMS = ("gemma_flashinfer_updated", "gemma_triton_compat")
CONCURRENCY = 32
SEQUENCES = tuple(f"DY{n:03d}" for n in range(1, CONCURRENCY + 1))
TASK_SOURCE = ROOT / "results/pr6_preparation/qwen36_stage2_v8_restore_c32_source_20261011/runtime_config.json"
MODEL_SOURCES = {arm: ROOT / PREP / f"{arm}.json" for arm in ARMS}
MODEL_KEYS = ("model", "revision", "tokenizer", "tokenizer_revision",
              "chat_template", "model_family", "model_identity", "model_profile",
              "reasoning_parser", "reasoning_delimiter", "reasoning_start_str",
              "reasoning_end_str", "reasoning_output_mode", "skip_special_tokens", "chat_template_kwargs",
              "quantization", "compressed_tensors_version")
MODEL_RUNTIME_KEYS = ("model_key", "attention_experiment", "gemma_a100")
SCRIPTS = ("prepare_gemma_v8_smoke.py", "run_gemma_v8_smoke.py", "smoke_gemma_v8.py",
           "smoke_gemma_v8.sbatch", "prepare_formal_async_repeats.py")


def derive_arm(arm, task, model):
    config = deepcopy(task)
    for key in MODEL_KEYS:
        if key in model:
            config[key] = deepcopy(model[key])
        else:
            config.pop(key, None)
    unified = deepcopy(task["unified_runtime"])
    for key in MODEL_RUNTIME_KEYS:
        unified.pop(key, None)
        if key in model["unified_runtime"]:
            unified[key] = deepcopy(model["unified_runtime"][key])
    unified.update(gpu_validated=False, context_capacity_validated=False,
                   note=f"Gemma {arm} A100 smoke under the v8 task: {CONCURRENCY} sequences at max_num_seqs={CONCURRENCY}.")
    config["unified_runtime"] = unified
    options = deepcopy(task["engine_options"])
    options["attention_config"] = deepcopy(model["engine_options"]["attention_config"])
    options.update(max_num_seqs=CONCURRENCY, max_cudagraph_capture_size=CONCURRENCY)
    config["engine_options"] = options
    config.update(run_id=f"{RUN_ID}_{arm}", experiment_revision=f"{RUN_ID}_{arm}", authorization=None,
                  repeats=1, planned_sequences=len(SEQUENCES), planned_slots=2 * len(SEQUENCES))
    config.pop("profiling_execution", None)
    return config


def prepare():
    if (ROOT / PREP / "frozen_inputs.json").exists():
        raise ValueError("Refusing to overwrite a frozen smoke")
    task = read_json(TASK_SOURCE)
    index = []
    for arm in ARMS:
        config = derive_arm(arm, task, read_json(MODEL_SOURCES[arm]))
        path = ROOT / PREP / f"{arm}.json"
        write_json(path, config)
        index.append({"arm": arm, "config": str(path.relative_to(ROOT))})
    write_json(ROOT / PREP / "run_plan.json", {
        "run_id": RUN_ID, "arms": index, "gpu_allocations": 1, "walltime": "04:00:00",
        "per_arm_timeout_seconds": 6000, "sequences": list(SEQUENCES), "slots_per_arm": 2 * len(SEQUENCES),
        "max_num_seqs": CONCURRENCY, "schedule": "phase (all W1, then all W2)", "fresh_process_per_arm": True,
        "isolated_cold_cache_per_arm": True, "reuse_responses": False, "gpu_job_submitted": False, "not_a_formal_result": True})
    config = read_json(ROOT / PREP / f"{ARMS[0]}.json")
    from runtime_patches.gemma_a100_vllm028.gemma_ampere_fp8_028 import PATCH_FILES
    data = (ROOT / config["templates_path"]).parent.parent
    paths = list((ROOT / PREP).glob("*.json"))
    paths += sorted((ROOT / "learner_profiling").glob("*.py"))
    paths += [ROOT / name for name in PATCH_FILES]
    paths += [ROOT / "scripts" / name for name in SCRIPTS]
    paths += [ROOT / "configs/unified_runtime.json", TASK_SOURCE, *MODEL_SOURCES.values()]
    paths += sorted((ROOT / "schemas").rglob("*.json"))
    paths += sorted(p for p in (ROOT / Path(config["prompt_path"]).parent).iterdir() if p.is_file())
    paths += [ROOT / config["templates_path"], data / "accepted_reference.jsonl", data / "inputs/sequence_manifest.jsonl"]
    write_json(ROOT / PREP / "frozen_inputs.json", {"artifacts": [
        str(p.relative_to(ROOT)) for p in sorted(set(paths))]})
    return verify()


def verify():
    read_json(ROOT / PREP / "frozen_inputs.json")
    for arm in ARMS:
        read_json(ROOT / PREP / f"{arm}.json")
    return {"passed": True, "arms": list(ARMS), "gpu_validated": False}


def length_report(config, backend):
    """Gemma-tokenizer lengths of every Gold100 slot; W2 is measured before P1 exists."""
    from learner_profiling.dynamic_runner import generation_material, w2_probe
    from learner_profiling.v4_profile_walker import config_dto_version
    options = {"compile_known_fields": True, "course_titles": config["course_titles"],
               "dto_version": config_dto_version(config)}
    rows = {1: [], 2: []}
    for template in read_jsonl(ROOT / config["templates_path"]):
        if template["status"] != "ready":
            continue
        probe = (w2_probe(template["payload"], "dynamic_llm") if template["update_index"] == 2
                 else {**deepcopy(template["payload"]), "condition_id": "dynamic_llm"})
        material = generation_material(probe, ROOT / config["prompt_path"], **options)
        tokens = backend.count_tokens(material["messages"])
        if tokens + config["max_tokens"] > config["max_model_len"]:
            raise ValueError(f"{template['annotation_item']}: input plus output budget exceeds the context")
        rows[template["update_index"]].append(tokens)
    summary = lambda xs: {"slots": len(xs), "mean": round(statistics.mean(xs)), "p95": sorted(xs)[int(0.95 * len(xs)) - 1],
                          "max": max(xs)}
    return {"w1_input_tokens": summary(rows[1]), "w2_input_tokens_without_previous_profile": summary(rows[2])}


def check_environment(config):
    from importlib.metadata import version
    if sys.version_info[:2] != (3, 11):
        raise ValueError("Smoke requires Python 3.11")
    for package, expected in CORE.items():
        if version(package) != expected:
            raise ValueError(f"Unexpected installed {package} version")
    experiment = config["unified_runtime"]["attention_experiment"]
    if version("flashinfer-python") != experiment["flashinfer_version"]:
        raise ValueError("FlashInfer version differs from the selected smoke arm")
    import flashinfer
    report = {"flashinfer_version": version("flashinfer-python"), "flashinfer_origin": flashinfer.__file__}
    if experiment["arm"] == "gemma_flashinfer_updated":
        candidate = experiment["flashinfer_candidate"]
        overlay = Path(candidate["overlay"]).resolve()
        if not Path(flashinfer.__file__).resolve().is_relative_to(overlay):
            raise ValueError("Updated FlashInfer did not load from its isolated overlay")
        from flashinfer.jit.attention import modules
        from unittest.mock import patch
        import torch
        class Context:
            @staticmethod
            def get_nvcc_flags_list(supported_major_versions):
                return supported_major_versions
        with patch.object(modules, "current_compilation_context", Context):
            for fn in (modules._fa2_head_dim_nvcc_flags, modules._fa2_prefill_head_dim_nvcc_flags):
                if 8 not in fn(512, 512, torch.float8_e5m2):
                    raise ValueError("Candidate still excludes SM80 FP8/head512")
        report["large_head_fp8_sm80_arch_gate_passed"] = True
    return report


def preflight(arm):
    verify()
    config = read_json(ROOT / PREP / f"{arm}.json")
    environment = check_environment(config)
    import xgrammar as xgr
    from learner_profiling.backends import VLLMBackend
    from scripts.prepare_formal_async_repeats import request_schemas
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
    if arm == "gemma_triton_compat":
        # Import the installed implementations so a missing API fails before taking a GPU.
        from vllm.v1.attention.backends import triton_attn  # noqa: F401
        from vllm.v1.attention.ops import triton_reshape_and_cache_flash  # noqa: F401
    result = {"passed": True, "arm": arm, "environment": environment, "lengths": length_report(config, backend),
              "request_grammars_compiled": {"slots": len(schemas), "distinct": len({value_hash(s) for s in schemas.values()})},
              "seed": params.seed, "max_tokens": params.max_tokens, "thinking_token_budget": params.thinking_token_budget,
              "max_num_seqs": config["engine_options"]["max_num_seqs"],
              "gpu_validated": False}
    write_json(ROOT / PREP / f"cpu_preflight_{arm}.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--preflight", choices=ARMS)
    args = parser.parse_args()
    print(preflight(args.preflight) if args.preflight else verify() if args.verify else prepare(), flush=True)
