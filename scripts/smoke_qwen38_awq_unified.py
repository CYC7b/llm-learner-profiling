#!/usr/bin/env python3
"""Run the frozen AWQ candidate through real DY001 W1/W2; requires an A100 allocation."""
import argparse
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, read_jsonl, write_json, write_jsonl
from scripts.prepare_qwen38_awq_unified import CONFIG, DATA, PREP, RUN_ID, SEQUENCE, verify
from scripts.smoke_gemma_v8 import SmokeBackend


def execute(config, backend, root, report):
    from learner_profiling.dynamic_evaluation import evaluate, validation_report
    from learner_profiling.dynamic_runner import run
    templates = [t for t in read_jsonl(ROOT / config["templates_path"]) if t["sequence_id"] == SEQUENCE]
    records = run(templates, backend, config, root / "run", conditions=("dynamic_llm",),
                  prompt_path=ROOT / config["prompt_path"], run_id=config["run_id"], sequences=[SEQUENCE])
    report["slots"] = [{"update_index": r["update_index"], "update_mode": r["update_mode"],
                        "terminal_status": r["terminal_status"]} for r in records]
    report["generation_success"] = len(records) == 2 and all(r["terminal_status"] == "success" for r in records)
    rows = evaluate(read_jsonl(root / "run" / "run_records.jsonl"), read_jsonl(root / "run" / "requests.jsonl"),
                    [g for g in read_jsonl(ROOT / DATA / "accepted_reference.jsonl")
                     if g["annotation_item"].startswith(SEQUENCE + "_")], templates, ("dynamic_llm",))
    write_jsonl(root / "evaluation_rows.jsonl", rows)
    report["validation"] = validation_report(rows)
    report["schema_ok"] = [bool(r["schema_ok"]) for r in rows]
    report["passed"] = report["generation_success"] and len(rows) == 2 and all(report["schema_ok"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify()
    checked = read_json(ROOT / PREP / "cpu_preflight.json")
    if not checked["passed"]:
        raise ValueError("CPU preflight does not cover the frozen AWQ inputs")
    if args.output.exists():
        raise ValueError("Refusing to overwrite previous smoke results")
    args.output.mkdir(parents=True)
    config = read_json(ROOT / CONFIG)
    report = {"run_id": RUN_ID, "model": config["model_profile"], "sequence": SEQUENCE,
              "job_id": os.environ.get("SLURM_JOB_ID"), "not_a_formal_result": True, "passed": False}
    started, backend = time.monotonic(), None
    try:
        backend = SmokeBackend(config)
        execute(config, backend, args.output, report)
    except BaseException as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)[:4000],
                           "traceback": traceback.format_exc()[-8000:]}
        raise
    finally:
        report["worker_seconds"] = time.monotonic() - started
        report["live_engine"] = getattr(backend, "live", None)
        report["generation_batches"] = getattr(backend, "batches", None)
        write_json(args.output / "smoke_report.json", report)
    if not report["passed"]:
        raise SystemExit("Qwen3.8 AWQ W1/W2 smoke failed")
    print({k: v for k, v in report.items() if k != "live_engine"}, flush=True)


if __name__ == "__main__":
    main()
