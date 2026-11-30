#!/usr/bin/env python3
"""Freeze the native Qwen3.8 AWQ replacement and check real W1/W2 inputs on CPU."""
import argparse
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, read_jsonl, write_json
from learner_profiling.model_profiles import PROFILES, QWEN38_AWQ_PROFILE
from learner_profiling.synthetic import runtime_settings
from scripts.build_model_profile_config import derive, installed_versions

DATA = Path("data/mooccubex_gold100_2w_v1")
SEQUENCE = "DY001"
TASK_KEYS = ("prompt_path", "prompt_provenance",
             "course_titles", "course_titles_provenance", "mode_specific_kw_constraints",
             "stage1_input_protocol_version")
SHARED_KEYS = ("compile_known_fields", "conditions", "decoding_schema_drop_keywords",
               "engagement_instruction_version", "generation_dto_version",
               "guided_backend", "handle_encoding_version", "max_model_len", "max_tokens", "message_basis",
               "seed", "temperature", "templates_path", "thinking_token_budget",
               "top_p", "vllm_version", "torch_version", "transformers_version", "xgrammar_version")

PREP = Path("results/pr6_preparation/qwen38_awq_unified_20261008")
SOURCE = PREP / "sources/iq3s_runtime_config.json"
RUN_ID = "qwen38_awq_unified_20261008"
CONFIG = PREP / "runtime_config.json"
CORE_VERSIONS = {"vllm": "0.28.0+cu129", "torch": "2.13.0+cu129", "transformers": "5.15.0"}
SCRIPTS = ("prepare_qwen38_awq_unified.py", "smoke_qwen38_awq_unified.py",
           "smoke_qwen38_awq_unified.sbatch", "build_model_profile_config.py",
           "build_cross_model_config.py")


def replacement(source, model_dir, versions):
    """A model swap may change loader identities, never the profiling task or budgets."""
    profile = PROFILES[QWEN38_AWQ_PROFILE]
    config = derive(source, model_dir, QWEN38_AWQ_PROFILE, profile["revision"], versions,
                    max_num_seqs=source["engine_options"]["max_num_seqs"])
    for name in (*TASK_KEYS, *SHARED_KEYS, "batch_size", "planned_sequences", "planned_slots"):
        if config.get(name) != source.get(name):
            raise ValueError(f"Replacement altered shared task setting: {name}")
    config.update(run_id=RUN_ID, experiment_revision=RUN_ID, authorization=None)
    config["unified_runtime"].update( gpu_validated=False,
        context_capacity_validated=False,
        note="Native AWQ replacement of IQ3_S; CPU preparation only, same task and token budgets.")
    return config


def prepare():
    if (ROOT / CONFIG).exists() or (ROOT / PREP / "frozen_inputs.json").exists():
        raise ValueError("Refusing to overwrite a frozen replacement preparation")
    for package, expected in CORE_VERSIONS.items():
        if version(package) != expected:
            raise ValueError(f"Unexpected installed {package} version")
    selection = next(s for s in read_json(ROOT / "configs/comparison_models.json")["additional_baselines"]
                     if s["profile"] == QWEN38_AWQ_PROFILE)
    if selection["revision"] != PROFILES[QWEN38_AWQ_PROFILE]["revision"]:
        raise ValueError("Selection revision differs from pinned AWQ profile")
    model_dir = Path(selection["dicc_model_dir"])
    if (model_dir / "HF_COMMIT.txt").read_text().strip() != selection["revision"]:
        raise ValueError("Downloaded checkpoint revision differs from the selection")
    source = read_json(ROOT / SOURCE)
    if source["unified_runtime"]["model_key"] != "qwen3.8-27b-gsq-rco-iq3_s":
        raise ValueError("Replacement source must be the historical Qwen3.8 IQ3_S config")
    config = replacement(source, model_dir, installed_versions())
    write_json(ROOT / CONFIG, config)
    prompt_dir = ROOT / Path(config["prompt_path"]).parent
    paths = [ROOT / CONFIG, ROOT / SOURCE, ROOT / "configs/comparison_models.json",
             ROOT / "configs/unified_runtime.json"]
    paths += sorted((ROOT / "learner_profiling").glob("*.py"))
    paths += [ROOT / "scripts" / name for name in SCRIPTS]
    paths += sorted(p for p in prompt_dir.iterdir() if p.is_file())
    paths += sorted((ROOT / "schemas").rglob("*.json"))
    paths += [ROOT / DATA / name for name in ("accepted_reference.jsonl",
              "inputs/profiler_request_templates.jsonl", "inputs/sequence_manifest.jsonl")]
    write_json(ROOT / PREP / "frozen_inputs.json", {
        "artifacts": [str(p.relative_to(ROOT)) for p in paths],
        "runtime_settings": runtime_settings(config), "replacement": selection,
        "gpu_job_submitted": False, "gpu_validated": False})
    write_json(ROOT / PREP / "index.json", {"models": [{"key": QWEN38_AWQ_PROFILE,
        "config": str((ROOT / CONFIG).resolve()),
        "runtime_settings": runtime_settings(config)}], "gpu_validated": False})
    return verify()


def verify():
    read_json(ROOT / PREP / "frozen_inputs.json")
    read_json(ROOT / CONFIG)
    return {"passed": True, "model": QWEN38_AWQ_PROFILE, "gpu_validated": False}


def preflight():
    verify()
    for package, expected in CORE_VERSIONS.items():
        if version(package) != expected:
            raise ValueError(f"Unexpected installed {package} version")
    import json
    import xgrammar as xgr
    from learner_profiling.backends import VLLMBackend
    from learner_profiling.dynamic_runner import CONDITION_MODE, generation_material
    from learner_profiling.v4_profile_walker import judgment_decoding_schema_for_mode
    from vllm.config import ReasoningConfig
    from vllm.engine.arg_utils import EngineArgs
    config = read_json(ROOT / CONFIG)
    backend = VLLMBackend(config)
    args = EngineArgs(model=config["model"], tokenizer=config["tokenizer"],
        revision=config["revision"], tokenizer_revision=config["tokenizer_revision"],
        quantization=config["quantization"], dtype=config["dtype"],
        max_model_len=config["max_model_len"], tensor_parallel_size=1, seed=config["seed"],
        reasoning_config=ReasoningConfig(reasoning_parser=config["reasoning_parser"],
            reasoning_start_str=config["reasoning_start_str"], reasoning_end_str=config["reasoning_end_str"]),
        **config["engine_options"])
    params = backend._sampling_params_for(config)
    if params.thinking_token_budget != config["thinking_token_budget"]:
        raise ValueError("Thinking budget was not passed into SamplingParams")
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(backend.tokenizer))
    for mode in ("initial", CONDITION_MODE["dynamic_llm"]):
        compiler.compile_json_schema(json.dumps(judgment_decoding_schema_for_mode(mode)))
    rows = []
    for template in read_jsonl(ROOT / config["templates_path"]):
        if template["sequence_id"] != SEQUENCE:
            continue
        request = deepcopy(template["payload"])
        request.update(condition_id="dynamic_llm",
            update_mode="initial" if template["update_index"] == 1 else CONDITION_MODE["dynamic_llm"])
        material = generation_material(request, ROOT / config["prompt_path"], compile_known_fields=True,
                                       course_titles=config["course_titles"])
        tokens = backend.count_tokens(material["messages"])
        if tokens + config["max_tokens"] > config["max_model_len"]:
            raise ValueError(f"Smoke context exceeded: {template['annotation_item']}")
        rows.append({"slot": template["annotation_item"], "input_tokens": tokens})
    if len(rows) != 2:
        raise ValueError("Smoke needs one W1/W2 pair")
    report = {"passed": True, "model": QWEN38_AWQ_PROFILE, "rows": rows,
        "quantization": args.quantization, "kv_cache_dtype": args.kv_cache_dtype,
        "max_num_seqs": args.max_num_seqs, "max_num_batched_tokens": args.max_num_batched_tokens,
        "thinking_token_budget": params.thinking_token_budget, "max_tokens": params.max_tokens,
        "mode_grammars_compiled": True, "gpu_validated": False}
    write_json(ROOT / PREP / "cpu_preflight.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    print(preflight() if args.preflight else verify() if args.verify else prepare(), flush=True)
