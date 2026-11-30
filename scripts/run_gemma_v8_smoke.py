#!/usr/bin/env python3
"""Both Gemma arms in fresh process groups on one allocation; failures propagate."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, write_json
from scripts.prepare_gemma_v8_smoke import ARMS, PREP, RUN_ID, verify


def stop_group(pid):
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    time.sleep(1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_process(command, env, timeout_seconds, stdout, stderr):
    process = subprocess.Popen(command, env=env, start_new_session=True, stdout=stdout, stderr=stderr)
    try:
        try:
            return process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            stop_group(process.pid)
            process.wait(timeout=30)
            return 124
    finally:
        stop_group(process.pid)
        if process.poll() is None:
            process.wait(timeout=30)


def arm_environment(arm, config, cache, parent=None):
    env = dict(os.environ if parent is None else parent)
    for name in list(env):
        if name.startswith(("GPTOSS_A100_FP8_", "GEMMA_A100_FP8_")) or name == "CUDA_LAUNCH_BLOCKING":
            env.pop(name)
    env.update(PYTHONPATH=str(ROOT), VLLM_WORKER_MULTIPROC_METHOD="spawn", HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", VLLM_CACHE_ROOT=str(cache / "vllm"),
               TRITON_CACHE_DIR=str(cache / "triton"), TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
               FLASHINFER_WORKSPACE_BASE=str(cache / "flashinfer"))
    if arm == "gemma_flashinfer_updated":
        overlay = config["unified_runtime"]["attention_experiment"]["flashinfer_candidate"]["overlay"]
        env["PYTHONPATH"] = overlay + os.pathsep + str(ROOT)
    elif arm == "gemma_triton_compat":
        env.update(GEMMA_A100_FP8_COMPAT_028="1", GEMMA_A100_FP8_CONFIG_028=str(ROOT / PREP / f"{arm}.json"),
                   PYTHONPATH=str(ROOT / "runtime_patches/gemma_a100_vllm028") + os.pathsep + str(ROOT))
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args()
    verify()
    if args.output.exists():
        raise ValueError("Refusing to reuse an existing allocation output")
    for arm in ARMS:
        checked = read_json(ROOT / PREP / f"cpu_preflight_{arm}.json")
        if not checked["passed"]:
            raise ValueError(f"Missing frozen CPU gate: {arm}")
    args.output.mkdir(parents=True)
    plan = read_json(ROOT / PREP / "run_plan.json")
    summary = {"run_id": RUN_ID, "job_id": os.environ.get("SLURM_JOB_ID"), "arms": [], "passed": False,
               "not_a_formal_result": True}
    try:
        for arm in ARMS:
            config = read_json(ROOT / PREP / f"{arm}.json")
            env = arm_environment(arm, config, args.cache_root / arm)
            started = time.monotonic()
            print(f"Starting {arm}", flush=True)
            with (args.output / f"{arm}.out").open("w") as out, (args.output / f"{arm}.err").open("w") as err:
                code = run_process([sys.executable, str(ROOT / "scripts/smoke_gemma_v8.py"), "--arm", arm,
                                    "--output", str(args.output / arm)], env, plan["per_arm_timeout_seconds"], out, err)
            report_path = args.output / arm / "smoke_report.json"
            result = read_json(report_path) if report_path.exists() else {}
            live = result.get("live_engine") or {}
            summary["arms"].append({
                "arm": arm, "exit_code": code, "seconds": time.monotonic() - started,
                "passed": code == 0 and result.get("passed") is True,
                "engine_setup_seconds": live.get("engine_setup_seconds"), "cudagraph_mode": live.get("cudagraph_mode"),
                "attention_backend": live.get("attention_backend"), "num_gpu_blocks": live.get("num_gpu_blocks"),
                "block_size": live.get("block_size"), "generation_seconds": result.get("generation_seconds"),
                "output_tokens": result.get("output_tokens"),
                "output_tokens_per_second": result.get("output_tokens_per_second"),
                "terminal_status": result.get("terminal_status"), "exact": result.get("exact"),
                "kw_joint": result.get("kw_joint"), "slots": result.get("slots"),
                "vllm_metrics": result.get("vllm_metrics"), "error": (result.get("error") or {}).get("message")})
            write_json(args.output / "summary.json", summary)
            print(f"Finished {arm}, exit={code}", flush=True)
        summary["passed"] = len(summary["arms"]) == len(ARMS) and all(r["passed"] for r in summary["arms"])
    finally:
        write_json(args.output / "summary.json", summary)
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
