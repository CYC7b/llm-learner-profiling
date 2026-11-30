#!/usr/bin/env python3
"""Source configuration for the formal Muse Glimmer 30B INT4 five-round run under the v8 task.

Muse last generated in 482208 (one sequence, v4-complete task, max_num_seqs=1, FLASHINFER with
FP8 E5M2 KV, the muse_glimmer_json reasoning-parser plugin, reasoning_strength high). Its model
settings are kept; every task setting comes from 483785 (Stage 2 v8 restore, DTO v2, low-floor
Stage 1 protocol, exercise-table encoding, seed and budgets), plus require_evidence_refs as in
Gemma 484681 and GPT-OSS 485390. Configuration decisions (2026-10-13): no smoke, max_num_seqs=64,
reasoning_strength high. The plugin is pinned package-relative (482208 used an absolute path
into an older DICC deployment). Input of scripts/prepare_formal_async_repeats.py.
"""
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, write_json
from learner_profiling.model_profiles import MUSE_PLUGIN

TASK_SOURCE = ROOT / "results/pr6_preparation/qwen36_stage2_v8_restore_c32_source_20261011/runtime_config.json"
MODEL_SOURCE = ROOT / "results/pr6_preparation/muse30b_v8_c64_source_20261013/runtime_config.json"
OUTPUT = ROOT / "results/pr6_preparation/muse30b_v8_c64_source_20261013"
CONCURRENCY = 64


def derive(task, model):
    from scripts.prepare_gemma_v8_smoke import MODEL_KEYS
    config = deepcopy(task)
    for key in MODEL_KEYS:
        if key in model:
            config[key] = deepcopy(model[key])
        else:
            config.pop(key, None)
    config.update(reasoning_parser_plugin=str(MUSE_PLUGIN.relative_to(ROOT)))
    unified = deepcopy(task["unified_runtime"])
    for key in ("model_key", "attention_experiment", "gemma_a100", "gptoss_a100"):
        unified.pop(key, None)
    unified.update(model_key=model["unified_runtime"]["model_key"], gpu_validated=False, context_capacity_validated=False,
                   note="Formal Muse Glimmer 30B INT4 five-round run under the v8 task; FlashInfer, FP8 E5M2 KV.",
                   model_source_job=482208)
    config["unified_runtime"] = unified
    options = deepcopy(task["engine_options"])
    options["attention_config"] = deepcopy(model["engine_options"]["attention_config"])
    options.update(max_num_seqs=CONCURRENCY, max_cudagraph_capture_size=CONCURRENCY)
    config["engine_options"] = options
    config.update(run_id=f"muse30b_int4_gold100_v8_source_20261013_c{CONCURRENCY}",
                  experiment_revision="muse30b_v8_formal_20261013", authorization=None, require_evidence_refs=True)
    for key in ("repeats", "planned_sequences", "planned_slots", "profiling_execution"):
        config.pop(key, None)
    return config


def source_config(output=OUTPUT):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    config = derive(read_json(TASK_SOURCE), read_json(MODEL_SOURCE))
    write_json(output / "runtime_config.json", config)
    return {"source_config": str((output / "runtime_config.json").relative_to(ROOT))}


if __name__ == "__main__":
    print(source_config(), flush=True)
