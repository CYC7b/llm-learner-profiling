#!/usr/bin/env python3
"""Generate five full profiling rounds on one AsyncLLM, then exit and release its GPU."""
import argparse
import asyncio
import os
import fcntl
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.async_repeats import generate_five
from learner_profiling.io import ROOT, new_output, read_json, read_jsonl
from scripts.prepare_formal_async_repeats import verify


def parse_rounds(text):
    text = text.replace(" ", "")
    if "-" in text:
        start, end = text.split("-", 1)
        values = list(range(int(start), int(end) + 1))
    else:
        values = [int(part) for part in text.split(",") if part]
    if not values or any(n < 1 or n > 5 for n in values) or len(set(values)) != len(values):
        raise ValueError("Rounds must be a non-empty subset of 1..5 without repeats")
    return tuple(sorted(values))


def completed_rounds(output):
    rounds = set()
    for repeat in range(1, 6):
        if (output/f"repeat_{repeat:02d}"/"completion.json").is_file():
            rounds.add(repeat)
    return rounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--rounds", default="1-5",
                        help="rounds this batch generates, e.g. 1-5 or 3 or 2,4")
    parser.add_argument("--resume", action="store_true",
                        help="continue an existing output directory instead of creating a new one")
    args = parser.parse_args()
    prep = args.preparation.resolve()
    verify(prep)
    config = read_json(prep/"runtime_config.json")
    if config.get("workload") == "rq3_w1" and not config["rq3_execution"]["formal_ready"]:
        raise ValueError("Draft RQ3 preparation cannot generate; review and tokenizer matching are required")
    gate = read_json(prep/"cpu_preflight.json")
    from learner_profiling.synthetic import runtime_settings
    if not gate["passed"] or gate.get("runtime_settings")!=runtime_settings(config):
        raise ValueError("CPU gate does not cover this exact async configuration")
    if (config.get("unified_runtime",{}).get("thinking_budget_scan")
            and os.environ.get("THINKING_BUDGET_SCAN_028_ACTIVE") != "1"):
        raise ValueError("This configuration requires the thinking-budget scan bootstrap; use the launcher")
    config["authorization"] = os.environ["FORMAL_PROFILING_AUTHORIZATION"]
    rounds = parse_rounds(args.rounds)
    output = ROOT/read_json(prep/"run_plan.json")["output"]
    if config.get("workload") == "rq3_w1" and rounds != (1, 2, 3, 4, 5):
        raise ValueError("RQ3 requires all five rounds in each invocation")
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = (output.parent/(output.name+".lock")).open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError("Another process already owns this experiment") from None
    if args.resume:
        if not output.is_dir():
            raise ValueError("Resume needs an existing output directory")
        if config.get("workload") != "rq3_w1":
            raise ValueError("Slot resume is supported for RQ3 only")
        if (output/"generation_summary.json").is_file() and read_json(output/"generation_summary.json").get("complete"):
            raise ValueError("This experiment is already complete")
    else:
        if output.exists():
            raise ValueError("A new batch must not reuse an existing output directory; pass --resume")
        new_output(output)
    templates = read_jsonl(ROOT / (config.get("generation_templates_path") or config["templates_path"]))
    report = asyncio.run(generate_five(config, templates, output, rounds=rounds, resume=args.resume))
    print({"rounds": list(rounds), "complete": report["complete"], "engine_shutdown": True,
           "output": str(output)}, flush=True)
    if report.get("complete") and report.get("engine_shutdown"):
        # Every artifact is fsync'd and the engine is shut down. Skip interpreter finalization:
        # smoke 485392 (FlashInfer 0.7.1 venv) finished, then blocked before any vLLM shutdown
        # hook ran until its time limit. Name what would have been joined, for diagnosis.
        import threading
        alive = [t.name for t in threading.enumerate() if t is not threading.main_thread() and not t.daemon]
        print({"exit": "os._exit(0) after complete generation", "non_daemon_threads": alive}, flush=True)
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
