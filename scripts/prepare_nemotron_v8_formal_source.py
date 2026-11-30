#!/usr/bin/env python3
"""Source configuration for the formal Nemotron 3.5 Lightning 30B-A3B NVFP4 five-round run (v8 task).

The checkpoint (nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 @ bee75962, ModelOpt mixed:
W4A16 NVFP4 experts, FP8 Mamba projections) was downloaded to DICC on 2026-10-13 and checked file by
file against the pinned HF tree. nemotron35_model_20261013 was built on DICC by
scripts/build_model_profile_config.py from 483785's task source (v8 restore prompt, DTO v2,
low-floor Stage 1 protocol, exercise-table encoding, seed and budgets) with max_num_seqs=64; its
runtime validation hashed every shard. Engine: FLASHINFER, FP8 E4M3 KV with the checkpoint's calibrated
scales (the model was built with "auto", which vLLM 0.28 resolved to fp8_e4m3 in job 485890; pinned
explicitly on 2026-10-14), modelopt_mixed (W4A16 Marlin on SM80).
Configuration decisions (2026-10-13): official NVFP4, no smoke, max_num_seqs=64, after Qwen3.8 485789.
This adds CUDA-graph capture up to 64 and require_evidence_refs, as in 484681/485390/485521.
"""
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, write_json

MODEL_SOURCE = ROOT / "results/pr6_preparation/nemotron35_model_20261013/runtime_config.json"
TASK_SOURCE = ROOT / "results/pr6_preparation/qwen36_stage2_v8_restore_c32_source_20261011/runtime_config.json"
OUTPUT = ROOT / "results/pr6_preparation/nemotron35_v8_c64_source_20261015_scan"


def derive(model, task):
    from tests.test_gemma_v8_smoke import TASK_ONLY
    for key in TASK_ONLY:
        if key not in ("batch_size",) and model.get(key) != task.get(key) and key != "conditions":
            raise ValueError(f"Built config changed the task setting {key}")
    config = deepcopy(model)
    config["engine_options"]["max_cudagraph_capture_size"] = config["engine_options"]["max_num_seqs"]
    from learner_profiling.model_profiles import profile_of
    config["engine_options"]["kv_cache_dtype"] = profile_of(config["model_profile"])["kv_cache_dtype"]
    config["unified_runtime"]["note"] = ("Formal Nemotron 3.5 Lightning 30B-A3B NVFP4 five-round run under the v8 task; "
                                         "FlashInfer, FP8 E4M3 KV, modelopt_mixed.")
    config.update(run_id="nemotron35_nvfp4_gold100_v8_source_20261014_c64_e4m3", experiment_revision="nemotron35_v8_formal_20261014",
                  authorization=None, require_evidence_refs=True)
    for key in ("repeats", "planned_sequences", "planned_slots", "profiling_execution"):
        config.pop(key, None)
    return config


def source_config(output=OUTPUT):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    config = derive(read_json(MODEL_SOURCE), read_json(TASK_SOURCE))
    write_json(output / "runtime_config.json", config)
    return {"source_config": str((output / "runtime_config.json").relative_to(ROOT))}


if __name__ == "__main__":
    print(source_config(), flush=True)
