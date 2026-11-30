#!/usr/bin/env python3
"""CPU-only formal evaluation, after five-round generation and engine shutdown."""
import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json
from scripts.prepare_formal_async_repeats import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    args = parser.parse_args()
    verify(args.preparation)
    plan = read_json(args.preparation/"run_plan.json")
    output = ROOT/plan["output"]
    report = read_json(output/"generation_summary.json")
    config = read_json(args.preparation/"runtime_config.json")
    if config.get("workload") == "rq3_w1":
        from learner_profiling.rq3_evaluation import evaluate_run
        print(evaluate_run(args.preparation), flush=True)
        return
    if not report.get("complete") or not report.get("engine_shutdown"):
        raise ValueError("Evaluation requires all five rounds complete and the engine shut down")
    if report.get("runtime_settings")!=plan["runtime_settings"] or len(report["rounds"])!=5:
        raise ValueError("Generation report does not cover this frozen experiment")
    for repeat in range(1,6):
        run_dir, eval_dir = output/f"repeat_{repeat:02d}", output/f"eval_repeat_{repeat:02d}"
        subprocess.run([sys.executable,"-m","learner_profiling","dynamic-validate",
            "--run-dir",str(run_dir),"--templates",str(ROOT/config["templates_path"]),
            "--gold",str(ROOT/plan["gold_path"]),"--conditions",*config["conditions"],
            "--output",str(eval_dir)],check=True,cwd=ROOT)
        subprocess.run([sys.executable,"-m","learner_profiling","dynamic-metrics",
            "--rows",str(eval_dir/"evaluation_rows.jsonl"),"--sequences",str(ROOT/plan["sequence_manifest"]),
            "--output",str(eval_dir/"metrics.json")],check=True,cwd=ROOT)


if __name__ == "__main__":
    main()
