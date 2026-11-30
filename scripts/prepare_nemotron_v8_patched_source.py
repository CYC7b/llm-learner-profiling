#!/usr/bin/env python3
"""Nemotron formal source with the incremental thinking-budget scan patch.

486323 decoded ~299 tokens/s because vLLM 0.28's thinking-budget holder rescans each request's
whole output at every step until </think>. runtime_patches/thinking_budget_scan_028 removes the
rescans without changing any budget decision (step-by-step CPU equivalence test against the
installed holder); benchmark 487019 measured 2,918 tokens/s patched vs 1,441 unpatched and 2,919
without a budget. Input of scripts/prepare_formal_async_repeats.py.
"""
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, write_json
from scripts.prepare_nemotron_v8_formal_source import MODEL_SOURCE, TASK_SOURCE, derive

PATCH_DIR = Path("runtime_patches/thinking_budget_scan_028")
OUTPUT = ROOT / "results/pr6_preparation/nemotron35_v8_c64_source_20261015_scan"


def source_config(output=OUTPUT):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    config = deepcopy(derive(read_json(MODEL_SOURCE), read_json(TASK_SOURCE)))
    config["unified_runtime"]["thinking_budget_scan"] = {
        "patch_files": [str(p) for p in sorted(PATCH_DIR.glob("*.py"))], "benchmark_job": 487019,
        "effect": "speed only: skips already-scanned output tokens; budget decisions unchanged"}
    config["unified_runtime"]["note"] = ("Formal Nemotron 3.5 Lightning 30B-A3B NVFP4 five-round run under the v8 task; "
                                         "FlashInfer, FP8 E4M3 KV, modelopt_mixed, incremental thinking-budget scans.")
    config.update(run_id="nemotron35_nvfp4_gold100_v8_source_20261015_c64_scan", experiment_revision="nemotron35_v8_formal_20261015")
    write_json(output / "runtime_config.json", config)
    return {"source_config": str((output / "runtime_config.json").relative_to(ROOT))}


if __name__ == "__main__":
    print(source_config(), flush=True)
