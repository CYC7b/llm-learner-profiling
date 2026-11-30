#!/usr/bin/env python3
"""Read DICC repeats and print statistics and anonymous label differences only.

No model is loaded, no experiment file is modified, and no raw evidence,
generated prose, reasoning, or learner identifiers are included in the report.
"""
import argparse
import copy
import itertools
import json
import re
import statistics
import subprocess
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

FIELDS = ("engagement", "mastery", "knowledge_weakness")


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def value_hash(value):
    """Slot directory name (value_hash of the slot key), as the runner writes it."""
    import hashlib
    return hashlib.sha256(encode(value).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def key(row):
    return row["sequence_id"], row["update_index"]


def index(values):
    result = {key(row): row for row in values}
    if len(result) != len(values):
        raise ValueError("Duplicate result slot")
    return result


def operations(profile):
    return sorted((op["operation"], sorted(op["source_item_ids"]),
                   sorted(op["target_item_ids"])) for op in profile["kw_update_records"])


def projection(profile):
    return {
        "engagement": profile["engagement"]["level"],
        "mastery": profile["mastery"]["level"],
        "kw_status": profile["knowledge_weakness"]["status"],
        "kw_items": sorted(i["item_id"] for i in profile["knowledge_weakness"]["active_items"]),
        "operations": operations(profile),
    }


def summary(values):
    return {"values": values, "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values), "min": min(values), "max": max(values)}


def log_times(path):
    text = path.read_text()
    found = {}
    for line in text.splitlines():
        for name, marker in (("generation_start", "Asynchronous scheduling is enabled"),
                             ("generation_end", "Shutdown initiated")):
            if marker in line:
                match = re.search(r"INFO (\d{2})-(\d{2}) (\d{2}:\d{2}:\d{2})", line)
                if match:
                    found[name] = f"2026-{match[1]}-{match[2]}T{match[3]}+08:00"
    if len(found) == 2:
        found["generation_seconds_approx"] = int((
            datetime.fromisoformat(found["generation_end"]) -
            datetime.fromisoformat(found["generation_start"])).total_seconds())
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--log-pattern", required=True,
                        help="Filename format with {job_id} and {repeat:02d}")
    args = parser.parse_args()
    root = args.project / "results/phase2_dynamic" / args.experiment
    expected = {(f"DY{i:03d}", week) for i in range(1, 101) for week in (1, 2)}
    runs, evals, projections, manifests, metrics = [], [], [], [], []
    report = {"experiment": args.experiment, "job_id": args.job_id, "analysis_time":
              datetime.now(timezone(timedelta(hours=8))).isoformat(),
              "source": "Read-only analysis executed on DICC; no raw data export",
              "rounds": [], "verification": {}, "consistency": {}, "differences": {}}
    request_bodies, w1_requests = [], []
    for n in range(1, 6):
        run = root / f"repeat_{n:02d}"
        ev = root / f"eval_repeat_{n:02d}"
        manifest, completion, metric = read(run / "manifest.json"), read(run / "completion.json"), read(ev / "metrics.json")
        rr, er, req = index(rows(run / "run_records.jsonl")), index(rows(ev / "evaluation_rows.jsonl")), index(rows(run / "requests.jsonl"))
        if set(rr) != expected or set(er) != expected or set(req) != expected:
            raise ValueError(f"Round {n}: unexpected cohort or missing slots")
        if not completion["complete"] or completion["records"] != 200 or completion["planned_slots"] != 200:
            raise ValueError(f"Round {n}: incomplete run")
        lineage_mismatches, route_mismatches, reconstruction_slots, inherited_slots, human_reference_requests = [], [], [], [], 0
        for slot, request in req.items():
            human_reference_requests += int(bool(request["provenance"].get("contains_human_reference")))
            if slot[1] == 2:
                if request["update_mode"] == "history_reconstruction":
                    predecessor_checks = read(run / "slots" / value_hash((request["condition_id"], slot[0], 1)) / "semantics.json")
                    checks_failed = (not predecessor_checks["global_ok"]
                                     or not all(predecessor_checks["semantic_ok"].values()))
                    upstream = request.get("upstream_failure") or {}
                    valid_route = (checks_failed and request["previous_profile"] is None
                                   and upstream.get("code") == "upstream_semantic_invalid"
                                   and rr[slot]["history_reconstruction"])
                    if not valid_route:
                        route_mismatches.append(f"{slot[0]}_W2")
                    reconstruction_slots.append({"slot": f"{slot[0]}_W2", "upstream_failure": upstream,
                        "predecessor_semantic_reasons": predecessor_checks["semantic_reasons"]})
                    continue
                inherited_slots.append(f"{slot[0]}_W2")
                predecessor = rr[(slot[0], 1)]["profile"]
                provenance = rr[slot]["profile"]["previous_profile_provenance"]
                inherited = request["previous_profile"]
                if (inherited is None or inherited["profile"] != predecessor
                        or inherited["provenance"]["run_record_id"] != f"{manifest['run_id']}/dynamic_llm/{slot[0]}_W1"
                        or provenance["source"] != "same_condition_previous_profile"):
                    lineage_mismatches.append(f"{slot[0]}_W2")
        bodies = {}
        for slot, request in req.items():
            body = copy.deepcopy(request)
            body.pop("previous_profile", None)
            body["provenance"].pop("previous_profile_sha256", None)  # legacy field
            bodies[slot] = body
        request_bodies.append(bodies)
        w1_requests.append({slot: request for slot, request in req.items() if slot[1] == 1})
        lengths = rows(run / "length_report.jsonl")
        statuses = Counter(row["terminal_status"] for row in rr.values())
        audit = metric["human_evidence_audit"]
        report["rounds"].append({
            "repeat": n, "sequences": manifest["sequences"], "slots": len(rr),
            "terminal_status": dict(statuses), "attempt_counts": dict(Counter(row["attempt_count"] for row in rr.values())),
            "clean_profiles": completion["clean_profiles"], "blocked_slots": completion["blocked_slots"],
            "shared_w1_slots": completion["shared_w1_slots"], "lineage_mismatches": lineage_mismatches,
            "w2_inherited_slots": len(inherited_slots), "history_reconstruction_slots": reconstruction_slots,
            "w2_route_mismatches": route_mismatches,
            "human_reference_requests": human_reference_requests,
            "field_evaluable": {field:sum(bool(row["conditional"][field]) for row in er.values()) for field in FIELDS},
            "schema_ok":sum(row["schema_ok"] for row in er.values()), "global_ok":sum(row["global_ok"] for row in er.values()),
            "source_gaps":sum(row["source_gap"] is not None for row in er.values()),
            "length": {"checked":len(lengths), "all_fit":all(row["fits_context"] for row in lengths),
                       "max_actual_input_tokens":max(row["input_tokens"] for row in lengths),
                       "max_w2_input_tokens":max(row["input_tokens"] for row in lengths if row["update_index"] == 2)},
            "sources": {"metrics": str(ev/"metrics.json"), "evaluation_rows": str(ev/"evaluation_rows.jsonl")},
            "timing":log_times(args.project/"results/phase2_dynamic/logs"/
                               args.log_pattern.format(job_id=args.job_id, repeat=n)),
            "audit": {k:audit[k] for k in ("required_targets", "reviewed_targets", "pending_targets")},
        })
        runs.append(rr); evals.append(er); projections.append({slot:projection(row["profile"]) for slot,row in rr.items()})
        manifests.append(manifest); metrics.append(metric["conditions"]["dynamic_llm"]["metrics"])
    fixed_configs = [{k:v for k,v in m["config"].items() if k not in ("run_id","authorization","config_value_sha256")} for m in manifests]
    same = lambda values: len({encode(v) for v in values}) == 1
    report["verification"] = {
        "all_fixed_configs_identical":same(fixed_configs),
        "all_prompts_identical":same(m["prompt_text"] for m in manifests),
        "all_w1_requests_identical":all(w1_requests[0] == req for req in w1_requests[1:]),
        "all_observed_input_bodies_identical":all(request_bodies[0] == body for body in request_bodies[1:]),
        "all_w2_use_own_w1":all(not r["lineage_mismatches"] and not r["history_reconstruction_slots"] for r in report["rounds"]),
        "all_inherited_w2_use_own_w1":all(not r["lineage_mismatches"] for r in report["rounds"]),
        "all_w2_routes_valid":all(not r["w2_route_mismatches"] for r in report["rounds"]),
        "w2_history_reconstruction_count":sum(len(r["history_reconstruction_slots"]) for r in report["rounds"]),
        "no_human_reference_in_requests":all(r["human_reference_requests"] == 0 for r in report["rounds"]),
        "setup": {k:fixed_configs[0][k] for k in ("seed","temperature","top_p","batch_size","max_tokens","max_model_len","thinking_token_budget","compile_known_fields","engine_options","gpu","vllm_version","torch_version","cuda_version")},
    }
    selected = [name for name in metrics[0] if (name.startswith(("W1.","W2.","all.","sequence.")) and
                (name.endswith(".end_to_end.exact") or name.endswith(".end_to_end.joint_exact") or
                 name.endswith(".end_to_end.strict_exact") or name.endswith(".end_to_end.self_consistent") or
                 name.endswith(".end_to_end.direction_exact") or name in ("all.kw.canonical.end_to_end.f1","W1.kw.canonical.end_to_end.f1","W2.kw.canonical.end_to_end.f1")))]
    report["metrics"] = {name:{**summary([m[name]["value"] for m in metrics]),
                               "ci95_by_repeat":[m[name]["ci95"] for m in metrics]} for name in selected}
    groups = {name:lambda p,f=name:p[f] for name in ("engagement","mastery","kw_status","kw_items","operations")}
    groups["kw_joint"] = lambda p:(p["kw_status"],p["kw_items"])
    groups["primary_labels"] = lambda p:(p["engagement"],p["mastery"],p["kw_status"],p["kw_items"])
    groups["labels_and_operations"] = lambda p:p
    for name,getter in groups.items():
        stable = {slot for slot in expected if len({encode(getter(p[slot])) for p in projections}) == 1}
        report["consistency"][name] = {"stable_slots":len(stable), "variable_slots":len(expected-stable),
                "stable_w1":sum(s[1]==1 for s in stable), "stable_w2":sum(s[1]==2 for s in stable),
                "stable_sequences":sum((s,1) in stable and (s,2) in stable for s,_ in sorted(expected) if _==1),
                "pairwise_agreement":{f"{a+1}_{b+1}":sum(getter(projections[a][s])==getter(projections[b][s]) for s in expected)/200
                                      for a,b in itertools.combinations(range(5),2)}}
    for name,getter in (("full_profile",lambda r:r["profile"]), ("answer_text",lambda r:r["answer_channel_text"]),
                        ("raw_output",lambda r:r["raw_output"]), ("reasoning",lambda r:r["reasoning_text"])):
        stable = sum(same(getter(run[slot]) for run in runs) for slot in expected)
        report["consistency"][name] = {"stable_slots":stable,"variable_slots":200-stable}
    differing = []
    for slot in sorted(expected):
        values = [p[slot] for p in projections]
        if len({encode(p) for p in values}) > 1:
            differing.append({"slot":f"{slot[0]}_W{slot[1]}", "gold_levels":evals[0][slot]["gold"],
                "changed_fields":{name:[getter(p) for p in values] for name,getter in groups.items()
                                  if name in ("engagement","mastery","kw_status","kw_items","operations") and len({encode(getter(p)) for p in values}) > 1}})
    report["differences"]["variable_label_slots"] = differing
    report["differences"]["errors_by_repeat"] = []
    for n,ev in enumerate(evals):
        report["differences"]["errors_by_repeat"].append({"repeat":n+1,
            "engagement":[f"{s[0]}_W{s[1]}" for s in sorted(expected) if not ev[s]["exact"]["engagement"]],
            "mastery":[f"{s[0]}_W{s[1]}" for s in sorted(expected) if not ev[s]["exact"]["mastery"]],
            "kw_joint":[f"{s[0]}_W{s[1]}" for s in sorted(expected) if not ev[s]["joint"]],
            "kw_items":[{"slot":f"{s[0]}_W{s[1]}", "missing":sorted(set(ev[s]["gold_labels"])-set(ev[s]["pred_labels"])),
                         "extra":sorted(set(ev[s]["pred_labels"])-set(ev[s]["gold_labels"]))}
                        for s in sorted(expected) if set(ev[s]["gold_labels"]) != set(ev[s]["pred_labels"])]})
    report["slurm"] = subprocess.check_output(["sacct","-j",args.job_id,"--format=JobID,State,Elapsed,Start,End,ExitCode","-n","-P"],text=True).strip().splitlines()
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
