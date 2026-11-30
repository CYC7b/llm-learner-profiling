#!/usr/bin/env python3
"""Select only this model's frozen bootstrap/overlay for the generation process."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json

# A generation process that has durably finished five rounds and shut its engine down gets this
# long to exit before its process group is ended (smoke 485392 never exited after finishing).
EXIT_GRACE_SECONDS = 300


def generation_environment(config, preparation, parent=None):
    env = dict(os.environ if parent is None else parent)
    for name in list(env):
        if name.startswith(("GPTOSS_A100_FP8_", "GEMMA_A100_FP8_", "THINKING_BUDGET_SCAN_028")) or name=="CUDA_LAUNCH_BLOCKING":
            env.pop(name)
    env.update(PYTHONPATH=str(ROOT),VLLM_WORKER_MULTIPROC_METHOD="spawn",HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false")
    unified = config.get("unified_runtime",{})
    if unified.get("gptoss_a100"):
        env.update(GPTOSS_A100_FP8_COMPAT_028="1",
                   GPTOSS_A100_FP8_CONFIG_028=str(Path(preparation).resolve()/"runtime_config.json"),
                   PYTHONPATH=str(ROOT/"runtime_patches/gptoss_a100_vllm028")+os.pathsep+str(ROOT))
    elif unified.get("gemma_a100"):
        env.update(GEMMA_A100_FP8_COMPAT_028="1",
                   GEMMA_A100_FP8_CONFIG_028=str(Path(preparation).resolve()/"runtime_config.json"),
                   PYTHONPATH=str(ROOT/"runtime_patches/gemma_a100_vllm028")+os.pathsep+str(ROOT))
    candidate = unified.get("attention_experiment",{}).get("flashinfer_candidate")
    if candidate:
        if unified.get("gptoss_a100") or unified.get("gemma_a100"):
            raise ValueError("FlashInfer overlay and Triton bootstrap cannot be combined")
        env["PYTHONPATH"] = candidate["overlay"]+os.pathsep+str(ROOT)
    if unified.get("thinking_budget_scan"):
        # Its sitecustomize would shadow (or be shadowed by) another bootstrap's; none is combined yet.
        if unified.get("gptoss_a100") or unified.get("gemma_a100") or candidate:
            raise ValueError("The thinking-budget scan bootstrap cannot be combined with another bootstrap or overlay")
        env.update(THINKING_BUDGET_SCAN_028="1",
                   PYTHONPATH=str(ROOT/"runtime_patches/thinking_budget_scan_028")+os.pathsep+str(ROOT))
    return env


def generation_finished(summary):
    try:
        report = json.loads(Path(summary).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return report.get("complete") is True and report.get("engine_shutdown") is True


def run_generation(command, env, summary, grace=EXIT_GRACE_SECONDS, poll=10):
    """Run generation in its own process group; failures propagate, a post-completion hang does not."""
    process = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True)
    finished_at = None
    while True:
        try:
            code = process.wait(timeout=poll)
        except subprocess.TimeoutExpired:
            if finished_at is None and generation_finished(summary):
                finished_at = time.monotonic()
            if finished_at is not None and time.monotonic() - finished_at > grace:
                break
            continue
        if code != 0:
            raise subprocess.CalledProcessError(code, command)
        return {"forced_exit_after_complete": False}
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    print({"forced_exit_after_complete": True, "grace_seconds": grace, "summary": str(summary)}, flush=True)
    return {"forced_exit_after_complete": True}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation",type=Path,required=True)
    args=parser.parse_args()
    config=read_json(args.preparation/"runtime_config.json")
    summary=ROOT/read_json(args.preparation/"run_plan.json")["output"]/"generation_summary.json"
    command = [sys.executable,str(ROOT/"scripts/run_formal_async_repeats.py"),
               "--preparation",str(args.preparation.resolve())]
    if os.environ.get("FORMAL_RESUME") == "1":
        command.append("--resume")
    run_generation(command,
                   generation_environment(config,args.preparation),summary)
