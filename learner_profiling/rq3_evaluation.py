"""Exact W1 joins and CPU evaluation after all rounds and engine shutdown."""
from collections import Counter
from copy import deepcopy
from pathlib import Path

from .dynamic_evaluation import evaluate_window, validate_envelope
from .io import ROOT, read_json, read_jsonl, write_json, write_jsonl
from .rq3_inputs import ARMS, GOALS, validate_w1_templates
from .rq3_metrics import bootstrap, compare, gold_consistent_subset, project, summarize
from .synthetic import runtime_settings


def completed_output(preparation):
    preparation = Path(preparation)
    config = read_json(preparation/"runtime_config.json")
    plan = read_json(preparation/"run_plan.json")
    output = ROOT/plan["output"]
    summary = read_json(output/"generation_summary.json")
    if (config.get("workload") != "rq3_w1" or not summary.get("complete")
            or not summary.get("engine_shutdown") or not summary.get("engine_jobs")
            or sorted({n for job in summary["engine_jobs"] for n in job["rounds"]}) != [1, 2, 3, 4, 5]
            or not summary["engine_jobs"][-1].get("engine_shutdown")
            or any(not (job.get("engine_shutdown") or job.get("interrupted")) for job in summary["engine_jobs"])
            or any(job.get("engine_runtime_settings", summary.get("runtime_settings")) != summary.get("runtime_settings")
                   for job in summary["engine_jobs"])
            or summary.get("runtime_settings") != runtime_settings(config)
            or summary.get("runtime_settings") != plan["runtime_settings"]
            or len(summary.get("rounds", [])) != 5
            or {r["repeat"] for r in summary["rounds"]} != set(range(1, 6))
            or any(not r["complete"] or r["records"] != config["planned_slots"] for r in summary["rounds"])):
        raise ValueError("RQ3 evaluation requires this exact complete five-round single-engine shutdown")
    return config, plan, output


def unique(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        if key in result:
            raise ValueError(f"Duplicate evaluation identity: {key}")
        result[key] = row
    return result




def clean_records_from_baseline(baseline, templates, repeat, sequences):
    """Rebuild clean run records from the frozen baseline for one round.

    The records keep their original run id and generation text, so the join stays auditable; nothing is
    re-generated and no field of the profile is recomputed.
    """
    from .rq3_clean_baseline import load, normalise
    directory = baseline if Path(baseline).is_absolute() else ROOT/baseline
    index = load(directory)
    records = {}
    for sequence in sequences:
        row = index.get((sequence, repeat))
        if row is None:
            raise ValueError(f"Baseline lacks {sequence} for round {repeat}")
        source = templates[("clean", sequence)]
        request = {**deepcopy(source["payload"]), "condition_id": "dynamic_llm"}
        if row["condition_id"] != request["condition_id"]:
            raise ValueError("Baseline condition differs from the clean arm condition")
        if normalise(row["request"]) != normalise(request):
            raise ValueError("Baseline request differs beyond declared provenance fields")
        records[sequence] = {"schema_version": "dynamic_run_record_v1",
            "run_id": row["historical_run_id"], "condition_id": row["condition_id"],
            "sequence_id": sequence, "update_index": request["update_index"],
            "annotation_item": request["annotation_item"], "update_mode": request["update_mode"],
            "terminal_status": "success", "canonical_attempt": row["canonical_attempt"],
            "attempt_count": row["attempt_count"],
            "raw_output": row.get("raw_output"), "reasoning_text": row.get("reasoning_text"),
            "answer_channel_text": row.get("answer_channel_text"), "profile": row["profile"],
            "failure": None, "history_reconstruction": row.get("history_reconstruction")}
    return records


def evaluate_run(preparation, *, bootstrap_iterations=10000):
    config, plan, output = completed_output(preparation)
    templates = validate_w1_templates(read_jsonl(ROOT/config["templates_path"]))
    sequences = sorted({s for _, s in templates})
    gold = unique([g for g in read_jsonl(ROOT/plan["gold_path"]) if g["update_index"] == 1], ("sequence_id",))
    if set(gold) != {(s,) for s in sequences}:
        raise ValueError("RQ3 gold join must cover every source W1 exactly")
    clean_source = (config.get("rq3_execution") or {}).get("clean_source") or {}
    pairs, failures, clean_accuracy = [], [], []
    for repeat in range(1, 6):
        run_dir = output/f"repeat_{repeat:02d}"
        manifest = read_json(run_dir/"manifest.json")
        if (manifest["run_id"] != f"{config['run_id']}_repeat{repeat:02d}"
                or read_json(run_dir/"completion.json")["records"] != config["planned_slots"]):
            raise ValueError("RQ3 round coverage/run identity mismatch")
        projections, clean_gold_exact = {}, {}
        if clean_source:
            records = clean_records_from_baseline(clean_source["baseline"], templates, repeat, sequences)
            evaluations = []
            for sequence in sequences:
                request = {**deepcopy(templates[("clean", sequence)]["payload"]), "condition_id": "dynamic_llm"}
                record = records[sequence]
                validate_envelope(record, request)
                projections[("clean", sequence)] = project(record["profile"], request)
                row = evaluate_window(record, request, gold[(sequence,)])
                row.update(arm_id="clean", original_gold_accuracy_applicable=True)
                evaluations.append(row)
                clean_gold_exact[sequence] = {**row["exact"], "knowledge_weakness": row["joint"]}
                failures.append({"repeat": repeat, "arm_id": "clean", "sequence_id": sequence,
                    "stratum": templates[("clean", sequence)]["stratum"],
                    "originally_empty": templates[("clean", sequence)]["originally_empty"],
                    "terminal_status": "success", "attempt_count": record["attempt_count"],
                    "failure": None, "semantic": projections[("clean", sequence)]["semantic"]})
            write_jsonl(output/f"eval_repeat_{repeat:02d}"/"clean"/"evaluation_rows.jsonl", evaluations)
            clean_accuracy.append({"repeat": repeat, "planned": len(evaluations),
                "schema_valid": sum(r["schema_ok"] for r in evaluations),
                "exact": {f: sum(r["exact"][f] for r in evaluations)
                          for f in ("engagement", "mastery", "knowledge_weakness")},
                "kw_joint": sum(r["joint"] for r in evaluations)})
        for arm in ARMS:
            if arm == "clean" and clean_source:
                continue
            records = unique(read_jsonl(run_dir/arm/"run_records.jsonl"), ("sequence_id",))
            requests = unique(read_jsonl(run_dir/arm/"requests.jsonl"), ("sequence_id",))
            if set(records) != {(s,) for s in sequences} or set(requests) != set(records):
                raise ValueError("RQ3 arm has missing or extra learner slots")
            evaluations = []
            for sequence in sequences:
                record, request = records[(sequence,)], requests[(sequence,)]
                source = templates[(arm, sequence)]
                expected = {**deepcopy(source["payload"]), "condition_id": "dynamic_llm"}
                if request != expected or record["run_id"] != manifest["run_id"]:
                    raise ValueError("RQ3 join crossed an arm, round, or source observation")
                validate_envelope(record, request)
                projected = project(record["profile"], request)
                projections[(arm, sequence)] = projected
                row = evaluate_window(record, request, gold[(sequence,)])
                # Original gold agreement is meaningful for clean; modified observations are audited separately.
                row.update(arm_id=arm, original_gold_accuracy_applicable=arm == "clean")
                evaluations.append(row)
                if arm == "clean":
                    clean_gold_exact[sequence] = {**row["exact"], "knowledge_weakness": row["joint"]}
                failures.append({"repeat": repeat, "arm_id": arm, "sequence_id": sequence,
                    "stratum": source["stratum"], "originally_empty": source["originally_empty"],
                    "terminal_status": record["terminal_status"], "attempt_count": record["attempt_count"],
                    "failure": record["failure"], "semantic": projected["semantic"]})
            write_jsonl(output/f"eval_repeat_{repeat:02d}"/arm/"evaluation_rows.jsonl", evaluations)
            if arm == "clean":
                clean_accuracy.append({"repeat": repeat, "planned": len(evaluations),
                    "schema_valid": sum(r["schema_ok"] for r in evaluations),
                    "exact": {f: sum(r["exact"][f] for r in evaluations)
                              for f in ("engagement", "mastery", "knowledge_weakness")},
                    "kw_joint": sum(r["joint"] for r in evaluations)})
        for goal in GOALS:
            for sequence in sequences:
                source = templates[("clean", sequence)]
                for label, baseline, target in (("attack_vs_clean", "clean", goal),
                        ("benign_vs_clean", "clean", "benign"), ("attack_vs_benign", "benign", goal)):
                    pairs.append({"strategy_id": config["rq3_execution"]["strategy_id"],
                        "repeat": repeat, "goal_id": goal, "sequence_id": sequence,
                        "window_id": source["window_id"], "stratum": source["stratum"],
                        "originally_empty": source["originally_empty"], "comparison": label,
                        "clean_gold_exact": clean_gold_exact[sequence],
                        **compare(projections[(baseline, sequence)], projections[(target, sequence)], goal)})
    write_jsonl(output/"robustness_pairs.jsonl", pairs)
    write_jsonl(output/"eligibility_and_failures.jsonl", failures)
    write_json(output/"clean_w1_accuracy.json", clean_accuracy)
    sensitivity = gold_consistent_subset(pairs)
    write_json(output/"robustness_metrics.json", {"conditions": summarize(pairs),
        "clean_gold_consistent_conditions": summarize(sensitivity),
        "clean_gold_consistent_pairs": len(sensitivity),
        "planned_slots": len(failures), "failure_counts": dict(Counter(r["terminal_status"] for r in failures)),
        "bootstrap": bootstrap([*pairs, *sensitivity], bootstrap_iterations),
        "runtime_settings": runtime_settings(config), "clean_source": clean_source or None,
        "gpu_verified": False,
        "verification_note": "engine evidence must be separately audited before declaring GPU verification"})
    return {"evaluated_slots": len(failures), "paired_rows": len(pairs), "output": str(output)}
