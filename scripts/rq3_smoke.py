#!/usr/bin/env python3
"""GPU smoke for an RQ3 preparation: one engine, a few requests, a receipt, then exit.

The smoke never writes into the preparation directory and never claims formal coverage. It builds
the same engine arguments as the formal runner, submits a small batch from the frozen templates,
records what came back, and exits with os._exit(0) after the receipt is fsynced, because the
formal runner documents that a clean interpreter shutdown can block on engine hooks.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.async_repeats import check_attention_environment
from learner_profiling.backends import VLLMBackend
from learner_profiling.io import ROOT, read_json, read_jsonl, write_json
from learner_profiling.rq3_inputs import material_for, validate_w1_templates


def jsonable(value):
    """Engine kwargs contain config objects; keep the receipt strictly JSON."""
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--sequences", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--thinking-budget", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    prep = args.preparation.resolve()
    config = read_json(prep/"runtime_config.json")
    rows = read_jsonl(ROOT/config["templates_path"])
    validate_w1_templates(rows)
    sequences = sorted({row["sequence_id"] for row in rows})[:args.sequences]
    chosen = [row for row in rows if row["sequence_id"] in set(sequences)]
    if not chosen:
        raise ValueError("No template rows selected for smoke")

    smoke = dict(config, max_tokens=args.max_tokens)
    if "thinking_token_budget" in smoke:
        smoke["thinking_token_budget"] = args.thinking_budget
    backend = VLLMBackend(smoke)
    attention = check_attention_environment(config)
    material = [material_for(row, config) for row in chosen]
    messages = [item["messages"] for item in material]
    ids = [f"{row['sequence_id']}/{row['arm_id']}" for row in chosen]

    started = time.monotonic()
    outcomes = backend.generate_many(messages, ids, smoke)
    elapsed = time.monotonic() - started

    items, ok, parsed = [], 0, 0
    for row, outcome in zip(chosen, outcomes):
        entry = {"window": f"{row['sequence_id']}/{row['arm_id']}"}
        if "failure" in outcome:
            entry["failure"] = outcome["failure"]
            items.append(entry)
            continue
        response = outcome["response"]
        text = response.get("text") or ""
        ok += 1
        try:
            json.loads(text)
            parsed += 1
            entry["json"] = "ok"
        except Exception:
            entry["json"] = "unparsed"
        entry.update(finish_reason=response.get("finish_reason"),
                     answer_chars=len(text), raw_chars=len(response.get("raw_text") or ""),
                     completion_tokens=len(response.get("token_ids") or []))
        items.append(entry)

    receipt = {"kind": "rq3_w1_gpu_smoke", "preparation": str(prep.relative_to(ROOT)),
               "run_id": config["run_id"], "strategy_id": config["rq3_execution"]["strategy_id"],
               "dataset": config["rq3_execution"]["dataset"],
               "templates_path": config["templates_path"],
               "engine_kwargs": {k: jsonable(v) for k, v in backend.engine_kwargs(smoke).items()},
               "attention_environment": attention,
               "budget_override": {"max_tokens": args.max_tokens,
                                   "thinking_token_budget": args.thinking_budget,
                                   "note": "reduced for smoke only; the formal run uses the frozen budgets"},
               "requests": len(chosen), "returned": ok, "answer_json_parsed": parsed,
               "wall_seconds": round(elapsed, 2), "items": items,
               "formal_coverage": False, "gpu_validated": True}
    write_json(args.output, receipt)
    print(json.dumps({k: receipt[k] for k in ("run_id", "requests", "returned", "answer_json_parsed",
                                              "wall_seconds")}, indent=1), flush=True)
    print({"smoke": "complete", "receipt": str(args.output)}, flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
