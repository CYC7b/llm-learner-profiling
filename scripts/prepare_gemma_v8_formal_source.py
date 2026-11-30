#!/usr/bin/env python3
"""Source configuration for the formal Gemma 4 31B five-round run under the v8 task.

Smoke 483972 (2026-10-11): the FlashInfer 0.7 overlay failed engine start on SM80 ("device kernel
image is invalid"); Triton attention with the scoped SM80 E5M2 patch ran DY001-DY032 at
max_num_seqs=32 with FULL_AND_PIECEWISE graphs, no preemptions and ~122 output tokens/s, but
3 of 64 slots emitted a Mastery level with empty evidence_refs (schema failures).

Configuration decisions (2026-10-12): Triton arm; concurrency 48 (capture size 48), not measured;
require_evidence_refs on. Everything else is the smoke's Triton configuration, whose task
settings equal 483785's (v8 restore prompt, DTO v2, low-floor Stage 1 protocol, exercise
table, seed and budgets). Input of scripts/prepare_formal_async_repeats.py.
"""
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, write_json

SMOKE_CONFIG = ROOT / "results/pr6_preparation/gemma_v8_smoke_20261011/gemma_triton_compat.json"
OUTPUT = ROOT / "results/pr6_preparation/gemma4_v8_c48_source_20261012"
CONCURRENCY = 48


def source_config(output=OUTPUT):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    config = deepcopy(read_json(SMOKE_CONFIG))
    for key in ("repeats", "planned_sequences", "planned_slots"):
        config.pop(key, None)
    config["engine_options"].update(max_num_seqs=CONCURRENCY, max_cudagraph_capture_size=CONCURRENCY)
    config["unified_runtime"].update(note="Formal Gemma 4 31B five-round run under the v8 task; Triton SM80 arm.",
                                     smoke_job=483972)
    config.update(run_id="gemma4_31b_qat_int4_gold100_v8_source_20261012_c48",
                  experiment_revision="gemma4_v8_formal_20261012", authorization=None,
                  require_evidence_refs=True)
    write_json(output / "runtime_config.json", config)
    return {"source_config": str((output / "runtime_config.json").relative_to(ROOT))}


if __name__ == "__main__":
    print(source_config(), flush=True)
