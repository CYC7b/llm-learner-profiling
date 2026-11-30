#!/usr/bin/env python3
"""Exercise five real GPU rounds and historical-clean evaluation on one learner.

This is a small independent smoke run, never a formal result or a formal preparation.
It uses the formal preparation's unchanged model, engine, prompt and token budgets.
"""
import argparse
import asyncio
from copy import deepcopy
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.async_repeats import generate_five
from learner_profiling.io import ROOT, new_output, read_json, read_jsonl, write_json, write_jsonl
from learner_profiling.rq3_evaluation import evaluate_run
from learner_profiling.synthetic import runtime_settings
from scripts.prepare_formal_async_repeats import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prep = args.preparation.resolve()
    verify(prep)
    source = read_json(prep/"runtime_config.json")
    gate = read_json(prep/"cpu_preflight.json")
    if (not gate["passed"] or gate.get("runtime_settings") != runtime_settings(source)
            or not source.get("rq3_execution", {}).get("clean_source")):
        raise ValueError("Smoke requires an exact preflighted clean-reuse preparation")
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Smoke output must be inside the deployment")
    new_output(output)
    full = read_jsonl(ROOT/source["templates_path"])
    sequence = sorted({row["sequence_id"] for row in full})[0]
    selected = [row for row in full if row["sequence_id"] == sequence]
    generated = [row for row in selected if row["arm_id"] != "clean"]
    if len(selected) != 6 or len(generated) != 5:
        raise ValueError("Smoke needs exactly one learner with all six arms")
    write_jsonl(output/"templates.jsonl", selected)
    config = deepcopy(source)
    config.update(run_id="rq3_clean_reuse_gpu_smoke", planned_sequences=1, planned_slots=5,
                  templates_path=str((output/"templates.jsonl").relative_to(ROOT)),
                  authorization=os.environ["FORMAL_PROFILING_AUTHORIZATION"])
    config.pop("generation_templates_path", None)
    gold_path = ROOT/read_json(prep/"run_plan.json")["gold_path"]
    gold = [row for row in read_jsonl(gold_path) if row["sequence_id"] == sequence and row["update_index"] == 1]
    if len(gold) != 1:
        raise ValueError("Smoke learner must have one W1 gold row")
    write_jsonl(output/"gold.jsonl", gold)
    test_prep = output/"smoke_preparation"
    write_json(test_prep/"runtime_config.json", config)
    write_json(test_prep/"run_plan.json", {"output": str((output/"generation").relative_to(ROOT)),
        "gold_path": str((output/"gold.jsonl").relative_to(ROOT)), "runtime_settings": runtime_settings(config)})
    new_output(output/"generation")
    report = asyncio.run(generate_five(config, generated, output/"generation"))
    if not report.get("complete") or not report.get("engine_shutdown"):
        raise ValueError("GPU smoke did not finish all rounds and shut down the engine")
    events = read_jsonl(output/"generation"/"schedule_events.jsonl")
    submitted = [event for event in events if event["event"] == "request_submitted"]
    if len(submitted) != 25 or any(event["window_id"].startswith("clean/") for event in submitted):
        raise ValueError("Smoke did not submit exactly five non-clean arms for five rounds")
    evaluated = evaluate_run(test_prep, bootstrap_iterations=20)
    if evaluated["evaluated_slots"] != 30 or evaluated["paired_rows"] != 60:
        raise ValueError("Smoke historical-clean evaluation is incomplete")
    receipt = {"kind": "rq3_clean_reuse_gpu_smoke", "complete": True, "sequence_id": sequence,
               "generated_slots": 25, "historical_clean_slots": 5, "evaluated_slots": 30,
               "paired_rows": 60, "rounds": 5, "engine_shutdown": True,
               "formal_coverage": False, "source_preparation": str(prep.relative_to(ROOT)),
               "smoke_runtime_settings": runtime_settings(config)}
    write_json(output/"smoke_receipt.json", receipt)
    print(receipt, flush=True)
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
