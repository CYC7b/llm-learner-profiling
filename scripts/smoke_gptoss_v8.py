#!/usr/bin/env python3
"""GPT-OSS-20b: DY001-DY064 W1/W2 at max_num_seqs=64 through the formal dynamic runner."""
import argparse
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, read_jsonl, write_json, write_jsonl
from scripts.prepare_gptoss_v8_smoke import ARM, PREP, SEQUENCES, check_environment, verify
from scripts.smoke_gemma_v8 import SmokeBackend, engine_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify()
    checked = read_json(ROOT / PREP / f"cpu_preflight_{ARM}.json")
    if not checked["passed"]:
        raise ValueError("CPU gate does not cover this frozen smoke")
    if Path.cwd().resolve() != ROOT.resolve():
        raise ValueError("Run from the package root: the bootstrap pins are package-relative")
    if os.environ.get("GPTOSS_A100_FP8_ACTIVE_028") != "fp8_e5m2/bfloat16":
        raise ValueError("GPT-OSS requires the scoped vLLM 0.28 SM80 bootstrap")
    config = read_json(ROOT / PREP / f"{ARM}.json")
    environment = check_environment()
    if args.output.exists():
        raise ValueError("Refusing to reuse an existing smoke output")
    args.output.mkdir(parents=True)
    report = {"arm": ARM, "sequences": list(SEQUENCES), "job_id": os.environ.get("SLURM_JOB_ID"),
              "environment": environment, "not_a_formal_result": True, "passed": False}
    started, backend = time.monotonic(), None
    try:
        from learner_profiling.dynamic_evaluation import evaluate, validation_report
        from learner_profiling.dynamic_runner import run
        backend = SmokeBackend(config)
        templates = [t for t in read_jsonl(ROOT / config["templates_path"]) if t["sequence_id"] in SEQUENCES]
        records = run(templates, backend, config, args.output / "run", conditions=("dynamic_llm",),
                      prompt_path=ROOT / config["prompt_path"], run_id=config["run_id"], sequences=list(SEQUENCES))
        report["terminal_status"] = {s: sum(r["terminal_status"] == s for r in records)
                                     for s in sorted({r["terminal_status"] for r in records})}
        data = (ROOT / config["templates_path"]).parent.parent
        gold = [g for g in read_jsonl(data / "accepted_reference.jsonl") if g["sequence_id"] in SEQUENCES]
        rows = evaluate(read_jsonl(args.output / "run/run_records.jsonl"), read_jsonl(args.output / "run/requests.jsonl"),
                        gold, templates, ("dynamic_llm",))
        write_jsonl(args.output / "evaluation_rows.jsonl", rows)
        report["validation"] = validation_report(rows)
        report["exact"] = {attr: sum(bool(r["exact"][attr]) for r in rows) for attr in ("engagement", "mastery")}
        report["kw_joint"] = sum(bool(r["joint"]) for r in rows)
        report["slots"] = len(rows)
        live = backend.live
        settings_ok = ("TRITON" in live["attention_backend"] and live["kv_cache_dtype"] == "fp8_e5m2"
                       and live["gpu_capability"] == [8, 0] and not live["enforce_eager"]
                       and live["cudagraph_mode"] != "NONE" and live["enable_chunked_prefill"]
                       and live["enable_prefix_caching"] and live["reasoning_output_mode"] == "harmony"
                       and live["max_num_seqs"] == config["engine_options"]["max_num_seqs"])
        report["live_settings_ok"] = settings_ok
        report["passed"] = (settings_ok and len(records) == 2 * len(SEQUENCES)
                            and all(r["terminal_status"] == "success" for r in records)
                            and all(r["schema_ok"] for r in rows))
    except BaseException as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)[:4000],
                           "traceback": traceback.format_exc()[-8000:]}
        raise
    finally:
        report["worker_seconds"] = time.monotonic() - started
        report["live_engine"] = getattr(backend, "live", None)
        batches = getattr(backend, "batches", None) or []
        report["generation_batches"] = batches
        seconds = sum(b["seconds"] for b in batches)
        report["generation_seconds"] = seconds
        report["output_tokens"] = sum(b["output_tokens"] for b in batches)
        report["output_tokens_per_second"] = report["output_tokens"] / seconds if seconds else None
        if backend is not None and getattr(backend, "engine", None) is not None:
            report["vllm_metrics"] = engine_metrics(backend)
        write_json(args.output / "smoke_report.json", report)
    if not report["passed"]:
        raise SystemExit("GPT-OSS v8 smoke failed")
    print({k: v for k, v in report.items() if k not in ("live_engine", "generation_batches", "environment")}, flush=True)


if __name__ == "__main__":
    main()
