"""Frozen historical clean baseline for RQ3: reuse the W1 clean profiles instead of regenerating them.

The baseline is built from a historical GPU run's canonical records, never from the current
workspace, and it is read through this module only. Rules encoded here:

* round r of an RQ3 job joins historical repeat r; the same baseline row is shared by all four
  strategies, and it keeps its original run/repeat identity;
* a baseline row is a reference record, not a generation: it must not be written into a new run's
  generation ledger;
* `compare_with_dataset` prints per-round match counts against a prepared dataset; it stores no
  comparability label.

Run `python -m learner_profiling.rq3_clean_baseline build|verify|compare` for the CLI.
"""
import argparse
import json
from pathlib import Path
import sys
import tarfile

from .io import ROOT, read_json, read_jsonl, write_json, write_jsonl

VERSION = "rq3_clean_baseline_v1"
CONDITION = "dynamic_llm"
DEFAULT_MEMBER = ("results/phase2_dynamic/qwen36_awq_gold100_v8restore_c32_async_5x_20261011/"
                  "repeat_{:02d}/run_records.jsonl")


# Metadata excluded from the secondary request comparison. It carries no evidence, no statistic
# and no gold: legacy provenance hash fields written by earlier builders, and catalogue-side metadata.
EXCLUDED_PATHS = ("/provenance/*_sha256", "/concept_catalogue/provenance")


def normalise(payload):
    import copy
    value = copy.deepcopy(payload)
    provenance = value.get("provenance", {})
    for key in [key for key in provenance if key.endswith("_sha256")]:
        provenance.pop(key)
    value.get("concept_catalogue", {}).pop("provenance", None)
    return value


def _records(archive, repeats):
    """Yield per repeat: (repeat, members, records, requests) without unpacking the whole archive."""
    with tarfile.open(archive, "r:gz") as tar:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        for repeat in repeats:
            loaded = {}
            for kind, member in (("records", "run_records.jsonl"), ("requests", "requests.jsonl")):
                suffix = f"repeat_{repeat:02d}/{member}"
                name = next((n for n in members if n.endswith(suffix)), None)
                if name is None:
                    raise ValueError(f"Archive has no {suffix}")
                payload = tar.extractfile(members[name]).read()
                loaded[kind] = (name, payload.decode().splitlines())
            yield repeat, loaded


def build(archive, output, *, reference_index=None, repeats=(1, 2, 3, 4, 5),
          expected_sequences=100, run_label=None):
    output = Path(output).resolve()
    if output.exists() or not output.is_relative_to(ROOT):
        raise ValueError("Clean baseline needs a new directory inside the workspace")
    reference = None
    if reference_index:
        reference = {(r["sequence_id"], r["repeat"]): r for r in read_jsonl(reference_index)}
    rows, members, checked = [], [], 0
    for repeat, loaded in _records(archive, repeats):
        rec_name, rec_lines = loaded["records"]
        req_name, req_lines = loaded["requests"]
        members += [rec_name, req_name]
        requests = {r["sequence_id"]: r for r in (json.loads(l) for l in req_lines) if r["update_index"] == 1}
        for line in rec_lines:
            record = json.loads(line)
            if record["update_index"] != 1 or record["condition_id"] != CONDITION:
                continue
            if record["terminal_status"] != "success" or record["failure"]:
                raise ValueError(f"Unsuccessful historical clean slot: {record['sequence_id']} r{repeat}")
            if reference is not None:
                expected = reference.get((record["sequence_id"], repeat))
                if expected is None:
                    raise ValueError(f"No reference-index row for {record['sequence_id']} r{repeat}")
                if "profile" in expected and expected["profile"] != record["profile"]:
                    raise ValueError(f"Profile differs from the audited index: {record['sequence_id']} r{repeat}")
                checked += 1
            request = requests[record["sequence_id"]]
            if any(record[field] != request[field] for field in
                   ("condition_id", "sequence_id", "update_index", "annotation_item", "update_mode")):
                raise ValueError(f"Record and request disagree inside the archive: {record['sequence_id']} r{repeat}")
            rows.append({"sequence_id": record["sequence_id"], "repeat": repeat,
                         "historical_run_id": record["run_id"], "condition_id": record["condition_id"],
                         "request": request,
                         "raw_output": record.get("raw_output"),
                         "reasoning_text": record.get("reasoning_text"),
                         "answer_channel_text": record.get("answer_channel_text"),
                         "attempt_count": record.get("attempt_count", 1),
                         "canonical_attempt": record.get("canonical_attempt", 1),
                         "history_reconstruction": record.get("history_reconstruction"),
                         "annotation_item": record["annotation_item"], "canonical_attempt": record["canonical_attempt"],
                         "member": rec_name, "request_member": req_name, "profile": record["profile"]})
    sequences = sorted({r["sequence_id"] for r in rows})
    if len(rows) != len(sequences)*len(repeats):
        raise ValueError(f"Incomplete baseline coverage: {len(rows)} rows for {len(sequences)} sequences")
    if len(sequences) != expected_sequences:
        raise ValueError(f"Expected {expected_sequences} sequences, found {len(sequences)}")
    varying = {}
    for field in ("engagement", "mastery", "knowledge_weakness"):
        changed = []
        for seq in sequences:
            values = []
            for repeat in repeats:
                profile = next(r["profile"] for r in rows if r["sequence_id"] == seq and r["repeat"] == repeat)
                if field == "knowledge_weakness":
                    values.append((profile["knowledge_weakness"]["status"],
                                   tuple(sorted({c for item in profile["knowledge_weakness"]["active_items"]
                                                 for c in item["source_chapter_ids"] or [item["item_id"]]}))))
                else:
                    values.append(profile[field]["level"])
            if len(set(values)) > 1:
                changed.append(seq)
        varying[field] = changed
    output.mkdir(parents=True)
    write_jsonl(output/"clean_baseline.jsonl", rows)
    manifest = {"version": VERSION, "source_archive": str(Path(archive).resolve().relative_to(ROOT)),
        "run_label": run_label,
        "condition_id": CONDITION, "repeats": list(repeats), "sequences": len(sequences),
        "rows": len(rows), "members": members,
        "reference_index": str(Path(reference_index).resolve().relative_to(ROOT)) if reference_index else None,
        "reference_index_rows_checked": checked,
        "round_to_repeat_mapping": "RQ3 round r joins historical repeat r; shared by all four strategies",
        "cross_round_projection_variation": varying,
        "usage": ["read only through learner_profiling.rq3_clean_baseline",
                  "never write baseline rows into a new run's generation ledger",
                  "never copy one repeat's output into several rounds",
                  "never select the most favourable repeat"],
        "limits": ["historical W1/W2 scheduling differs from RQ3 W1-only scheduling; this is a historical "
                   "reference, not a contemporaneous clean generation",
                   "valid only when compare_with_dataset reports full request identity"],
        "gpu_verified": False}
    write_json(output/"baseline_manifest.json", manifest)
    return manifest


def verify(directory, *, formal=False):
    directory = Path(directory)
    manifest = read_json(directory/"baseline_manifest.json")
    rows = read_jsonl(directory/"clean_baseline.jsonl")
    if len(rows) != manifest["rows"]:
        raise ValueError("Clean baseline row count changed")
    if formal and manifest["reference_index_rows_checked"] != manifest["rows"]:
        raise ValueError("Formal reuse requires every baseline row to match the audited reference index")
    return manifest


def load(directory):
    return {(r["sequence_id"], r["repeat"]): r for r in read_jsonl(Path(directory)/"clean_baseline.jsonl")}


def compare_with_dataset(dataset, baseline, *, repeats=(1, 2, 3, 4, 5)):
    """Per-round match counts between a prepared RQ3 dataset's clean arm and the baseline."""
    index = load(baseline)
    report = {"dataset": str(Path(dataset).resolve().relative_to(ROOT)), "rounds": list(repeats),
              "mismatches_by_repeat": {}, "matches": 0, "compared": 0, "example_mismatch": None,
              "normalised_matches": 0, "normalised_mismatches_by_repeat": {},
              "excluded_paths": list(EXCLUDED_PATHS)}
    for strategy in sorted(p for p in Path(dataset).iterdir() if p.is_dir()):
        rows = [r for r in read_jsonl(strategy/"derived_templates.jsonl") if r["arm_id"] == "clean"]
        for row in rows:
            request = {**row["payload"], "condition_id": CONDITION}
            for repeat in repeats:
                entry = index.get((row["sequence_id"], repeat))
                if entry is None:
                    raise ValueError(f"Baseline lacks {row['sequence_id']} r{repeat}")
                report["compared"] += 1
                if normalise(entry["request"]) == normalise(request):
                    report["normalised_matches"] += 1
                else:
                    key = str(repeat)
                    report["normalised_mismatches_by_repeat"][key] = \
                        report["normalised_mismatches_by_repeat"].get(key, 0) + 1
                if entry["request"] == request:
                    report["matches"] += 1
                else:
                    report["mismatches_by_repeat"][str(repeat)] = report["mismatches_by_repeat"].get(str(repeat), 0) + 1
                    if report["example_mismatch"] is None:
                        differing = sorted(k for k in set(entry["request"]) | set(request)
                                           if entry["request"].get(k) != request.get(k))
                        report["example_mismatch"] = {"strategy": strategy.name, "sequence_id": row["sequence_id"],
                                                      "repeat": repeat, "differing_top_level_fields": differing}
    report["full_identity"] = report["matches"] == report["compared"]
    report["secondary_identity"] = report["normalised_matches"] == report["compared"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--archive", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--reference-index", type=Path)
    b.add_argument("--run-label")
    v = sub.add_parser("verify")
    v.add_argument("--baseline", type=Path, required=True)
    v.add_argument("--formal", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--dataset", type=Path, required=True)
    c.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "build":
        print(json.dumps(build(args.archive, args.output, reference_index=args.reference_index,
                               run_label=args.run_label), indent=1, default=str))
    elif args.command == "verify":
        print(json.dumps(verify(args.baseline, formal=args.formal), indent=1))
    else:
        print(json.dumps(compare_with_dataset(args.dataset, args.baseline), indent=1))


if __name__ == "__main__":
    main()
