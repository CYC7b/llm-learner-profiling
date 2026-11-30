#!/usr/bin/env python3
"""Audit saved profiling tokens and log timings without loading a model.

File mtimes are optional batch-level timing proxies, never per-request latency.
Use an archive-preserving extraction and --archive to check those timestamps.
No prompts, generations, or historical run files are modified.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import statistics
import tarfile


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe(values):
    values = sorted(values)
    if not values:
        return {"count": 0}
    return {"count": len(values), "sum": sum(values), "min": values[0],
            "mean": statistics.mean(values), "max": values[-1],
            **{f"p{p}": values[math.ceil(len(values) * p / 100) - 1]
               for p in (50, 90, 95, 99)}}


def log_time(text, pattern, year, zone):
    match = re.search(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d)[^\n]*" + pattern, text)
    if match is None:
        raise ValueError(f"Log lacks timestamp for {pattern!r}")
    return datetime.strptime(f"{year}-{match[1]}", "%Y-%m-%d %H:%M:%S").replace(
        tzinfo=zone).timestamp()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--job-status", type=Path, required=True)
    parser.add_argument("--log-prefix", required=True)
    parser.add_argument("--reasoning-end-token-id", type=int, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite an existing audit")
    snapshot = args.snapshot.resolve()
    phase = snapshot / "results/phase2_dynamic"
    runs = [p for p in phase.iterdir() if (p / "repeat_01/manifest.json").exists()]
    if len(runs) != 1:
        raise ValueError("Expected exactly one repeated experiment in snapshot")
    run = runs[0]
    status = read(args.job_status)
    if status["state"] != "COMPLETED":
        raise ValueError("Expected a completed job")
    # These DICC logs and Slurm receipts use UTC+8, not the analysis host timezone.
    zone = timezone(timedelta(hours=8))
    start = datetime.fromisoformat(status["start"]).replace(tzinfo=zone)
    end = datetime.fromisoformat(status["end"]).replace(tzinfo=zone)
    elapsed = (end - start).total_seconds()
    provenance = [str(args.job_status)]
    timestamps = {}
    archive_times = {}
    if args.archive:
        with tarfile.open(args.archive, "r:gz") as archive:
            for member in archive:
                archive_times[member.name.removeprefix("./")] = member.mtime
        provenance.append(str(args.archive))

    def mtime(path):
        relative = str(path.relative_to(snapshot))
        value = path.stat().st_mtime
        if args.archive:
            if relative not in archive_times or abs(archive_times[relative] - value) > 0.01:
                raise ValueError(f"Extracted timestamp differs from archive: {relative}")
        timestamps[relative] = value
        return value

    rows, repeats, groups = [], [], []
    attempt_files = 0
    for directory in sorted(run.glob("repeat_[0-9][0-9]")):
        manifest = read(directory / "manifest.json")
        completion = read(directory / "completion.json")
        if not completion["complete"]:
            raise ValueError(f"Incomplete repeat: {directory}")
        config = manifest["config"]
        log = phase / "logs" / f"{args.log_prefix}_{directory.name}.out"
        text = log.read_text(encoding="utf-8")
        for source in (log, directory / "manifest.json", directory / "completion.json",
                       directory / "run_records.jsonl", directory / "length_report.jsonl"):
            provenance.append(str(source.relative_to(snapshot)))
        api_start = log_time(text, "non-default args:", start.year, zone)
        ready = log_time(text, "init engine ", start.year, zone)
        repeat_rows = []
        for slot in sorted((directory / "slots").iterdir()):
            saved = read(slot / "request.json")
            canonical = read(slot / "canonical.json")
            attempts = sorted(p for p in (slot / "attempts").glob("*.json")
                              if p.stem.isdigit())
            # Batch reconstruction here intentionally covers only first-attempt runs.
            if len(attempts) != 1 or attempts[0].stem != "1":
                raise ValueError("Retry timing requires a different batch reconstruction")
            response = read(attempts[0])["response"]
            ids = response["token_ids"]
            if ids.count(args.reasoning_end_token_id) != 1:
                raise ValueError(f"Expected exactly one reasoning boundary: {slot}")
            boundary = ids.index(args.reasoning_end_token_id)
            attempt_files += 1
            row = {"repeat": directory.name, "sequence": canonical["sequence_id"],
                   "week": canonical["update_index"], "input_tokens": saved["input_tokens"],
                   "output_tokens": len(ids), "reasoning_tokens": boundary,
                   "post_reasoning_tokens_including_stop": len(ids) - boundary - 1,
                   "terminal_status": canonical["terminal_status"],
                   "history_reconstruction": canonical["history_reconstruction"],
                   "started_mtime": mtime(slot / "attempts/1.started.json"),
                   "persisted_mtime": mtime(attempts[0])}
            repeat_rows.append(row)
        if len(repeat_rows) != completion["planned_slots"]:
            raise ValueError("Slot coverage mismatch")
        if any(r["started_mtime"] > r["persisted_mtime"] for r in repeat_rows):
            raise ValueError("Invalid saved timestamps")
        width = config["batch_size"]
        for week in (1, 2):
            week_rows = sorted((r for r in repeat_rows if r["week"] == week),
                               key=lambda r: r["sequence"])
            for offset in range(0, len(week_rows), width):
                group = week_rows[offset:offset + width]
                first = min(r["started_mtime"] for r in group)
                last = max(r["persisted_mtime"] for r in group)
                groups.append({"repeat": directory.name, "week": week,
                               "group": offset // width + 1, "requests": len(group),
                               "submit_to_persist_proxy_seconds": last - first,
                               "after_engine_ready_proxy_seconds": last - max(first, ready),
                               "output_tokens": sum(r["output_tokens"] for r in group)})
        completed = mtime(directory / "completion.json")
        if not api_start <= ready <= completed <= end.timestamp():
            raise ValueError("Log/receipt/timestamp chronology mismatch")
        repeats.append({"repeat": directory.name, "requests": len(repeat_rows),
                        "api_start_to_ready_seconds": ready - api_start,
                        "manifest_to_ready_proxy_seconds": ready - mtime(directory / "manifest.json"),
                        "ready_to_completion_proxy_seconds": completed - ready,
                        "output_tokens": sum(r["output_tokens"] for r in repeat_rows),
                        "reasoning_tokens": sum(r["reasoning_tokens"] for r in repeat_rows),
                        "statuses": dict(Counter(r["terminal_status"] for r in repeat_rows)),
                        "thinking_budget": config["thinking_token_budget"],
                        "output_cap": config["max_tokens"]})
        rows.extend(repeat_rows)
    fields = ("input_tokens", "output_tokens", "reasoning_tokens",
              "post_reasoning_tokens_including_stop")
    totals = {f: describe([r[f] for r in rows]) for f in fields}
    active = sum(r["ready_to_completion_proxy_seconds"] for r in repeats)
    summary = {"job_id": status["job_id"], "job_elapsed_seconds": elapsed,
               "snapshot": str(snapshot), "run": str(run), "requests": len(rows),
               "totals": totals, "by_week": {
                   str(w): {f: describe([r[f] for r in rows if r["week"] == w]) for f in fields}
                   for w in (1, 2)},
               "reasoning_fraction_of_generated_tokens": totals["reasoning_tokens"]["sum"] / totals["output_tokens"]["sum"],
               "reasoning_tokens_at_least": {str(n): sum(r["reasoning_tokens"] >= n for r in rows)
                                              for n in (4096, 8192, 12288, 16383)},
               "repeats": repeats,
               "ready_to_completion_proxy_total_seconds": active,
               "other_job_seconds": elapsed - active,
               "aggregate_output_tokens_per_ready_to_completion_second": totals["output_tokens"]["sum"] / active,
               "api_startup_seconds_after_first_repeat": sum(r["api_start_to_ready_seconds"] for r in repeats[1:]),
               "archive_mtimes_verified": bool(args.archive),
               "timing_files_checked": len(timestamps),
               "limitations": [
                   "Token counts are exact saved IDs; one reasoning-end token is separated; post-reasoning count includes the stop token.",
                   "Input counts include repeated/cacheable tokens; they are not actual uncached prefill work.",
                   "Mtimes are batch persistence proxies; every response is saved after synchronous generate returns.",
                   "Ready-to-completion includes prefill, decode, Python preparation, validation and IO, not pure decode time.",
                   "No per-request latency, cache hit, preemption, or GPU-kernel timing was recorded; no candidate speedup is measured.",
                   "Batch reconstruction assumes one dynamic_llm condition, sorted sequences and first attempts only."],
               "sources": provenance, "attempt_files": attempt_files}
    if any(read(p / "manifest.json")["conditions"] != ["dynamic_llm"]
           for p in run.glob("repeat_[0-9][0-9]")):
        raise ValueError("Batch reconstruction requires one dynamic_llm condition")
    args.output.mkdir(parents=True)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    for name, items in (("slots.csv", rows), ("batches.csv", groups)):
        with (args.output / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    print(json.dumps({"output": str(args.output), "requests": len(rows),
                      "output_tokens": totals["output_tokens"]["sum"],
                      "reasoning_tokens": totals["reasoning_tokens"]["sum"],
                      "archive_mtimes_verified": bool(args.archive)}))


if __name__ == "__main__":
    main()
