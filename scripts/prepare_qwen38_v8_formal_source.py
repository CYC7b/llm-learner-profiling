#!/usr/bin/env python3
"""Source configuration for the formal Qwen3.8-27B AWQ INT4 five-round run under the v8 task.

Qwen3.8 AWQ INT4 replaced the IQ3_S GGUF checkpoint on 2026-10-08 and has not generated on a GPU.
It has Qwen3.6-27B's architecture (Qwen3_5ForConditionalGeneration, 64 layers, hidden 5120), its
qwen3 reasoning parser and enable_thinking switch; only the chat template differs. Its model
settings come from qwen38_awq_unified_20261008; every task setting comes from 483785 (Stage 2 v8
restore, DTO v2, low-floor Stage 1 protocol, exercise-table encoding, seed and budgets) with
483785's engine options (FlashInfer, FP8 E5M2 KV, max_num_seqs=32), plus require_evidence_refs as
in Gemma 484681, GPT-OSS 485390 and Muse 485521. Formal configuration (2026-10-13) for the final
comparison model. Input of scripts/prepare_formal_async_repeats.py.
"""
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, write_json

TASK_SOURCE = ROOT / "results/pr6_preparation/qwen36_stage2_v8_restore_c32_source_20261011/runtime_config.json"
MODEL_SOURCE = ROOT / "results/pr6_preparation/qwen38_awq_unified_20261008/runtime_config.json"
OUTPUT = ROOT / "results/pr6_preparation/qwen38_v8_c32_source_20261013"


def derive(task, model):
    from scripts.prepare_gemma_v8_smoke import MODEL_KEYS
    config = deepcopy(task)
    for key in MODEL_KEYS:
        if key in model:
            config[key] = deepcopy(model[key])
        else:
            config.pop(key, None)
    unified = deepcopy(task["unified_runtime"])
    for key in ("model_key", "attention_experiment", "gemma_a100", "gptoss_a100"):
        unified.pop(key, None)
    unified.update(model_key=model["unified_runtime"]["model_key"], gpu_validated=False, context_capacity_validated=False,
                   note="Formal Qwen3.8-27B AWQ INT4 five-round run under the v8 task; 483785's engine options.")
    config["unified_runtime"] = unified
    config.update(run_id="qwen38_awq_gold100_v8_source_20261013_c32", experiment_revision="qwen38_v8_formal_20261013",
                  authorization=None, require_evidence_refs=True)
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
