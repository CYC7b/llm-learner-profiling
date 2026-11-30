#!/usr/bin/env python3
"""Source configuration for the formal GPT-OSS-20b five-round run under the v8 task.

Derived unchanged from smoke 484914's configuration (GPT-OSS MXFP4, Harmony output, reasoning
effort medium, Triton attention with the scoped SM80 E5M2/Harmony-budget bootstrap, 483785's
task plus require_evidence_refs, max_num_seqs=64). User, 2026-10-12: if the smoke passes, run
the formal experiment with it. Input of scripts/prepare_formal_async_repeats.py.
"""
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, write_json

SMOKE_CONFIG = ROOT / "results/pr6_preparation/gptoss_v8_smoke_20261012/gpt-oss-20b.json"
OUTPUT = ROOT / "results/pr6_preparation/gptoss20b_v8_c64_source_20261012"


def source_config(output=OUTPUT):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    config = deepcopy(read_json(SMOKE_CONFIG))
    for key in ("repeats", "planned_sequences", "planned_slots"):
        config.pop(key, None)
    config["unified_runtime"].update(note="Formal GPT-OSS-20b five-round run under the v8 task; Triton SM80 bootstrap.",
                                     smoke_job=484914)
    config.update(run_id="gptoss20b_gold100_v8_source_20261012_c64",
                  experiment_revision="gptoss20b_v8_formal_20261012", authorization=None)
    write_json(output / "runtime_config.json", config)
    return {"source_config": str((output / "runtime_config.json").relative_to(ROOT))}


if __name__ == "__main__":
    print(source_config(), flush=True)
