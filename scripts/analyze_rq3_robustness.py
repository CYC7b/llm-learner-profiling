#!/usr/bin/env python3
"""Combine four completed strategy jobs with shared learner bootstrap and thesis tables."""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, new_output, read_jsonl, write_json, write_jsonl
from learner_profiling.rq3_evaluation import completed_output
from learner_profiling.rq3_inputs import STRATEGIES
from learner_profiling.rq3_metrics import bootstrap, gold_consistent_subset, paired_effects, summarize
from scripts.prepare_formal_async_repeats import verify


def analyze(preparations, output, iterations=10000):
    if len(preparations) != 4:
        raise ValueError("RQ3 cross-strategy report requires exactly four complete strategy preparations")
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Keep analysis inside this workspace")
    rows, sources, strategies, basis = [], [], set(), None
    for prep in preparations:
        prep = Path(prep)
        verify(prep)
        config, plan, directory = completed_output(prep)
        clean_source = config.get("rq3_execution", {}).get("clean_source")
        expected_slots = 500 if clean_source else 600
        if config["planned_sequences"] != 100 or config["planned_slots"] != expected_slots:
            raise ValueError("Formal RQ3 analysis requires Gold100 with complete generated arm coverage")
        strategy = config["rq3_execution"]["strategy_id"]
        if strategy in strategies:
            raise ValueError("Duplicate strategy job")
        strategies.add(strategy)
        frozen = {k: config.get(k) for k in ("model", "revision", "tokenizer", "seed",
                  "prompt_path", "max_tokens", "thinking_token_budget", "engine_options")}
        frozen["clean_source"] = clean_source
        if basis is not None and basis != frozen:
            raise ValueError("Strategy jobs do not share frozen model/task settings")
        basis = frozen
        path = directory/"robustness_pairs.jsonl"
        selected = read_jsonl(path)
        if any(r["strategy_id"] != strategy for r in selected):
            raise ValueError("Strategy result identity mismatch")
        rows.extend(selected)
        sources.append(str(path.relative_to(ROOT)))
        sources.append(str((directory/"generation_summary.json").relative_to(ROOT)))
    if strategies != set(STRATEGIES):
        raise ValueError("Missing strategy")
    new_output(output)
    summary = summarize(rows)
    effects = paired_effects(rows)
    sensitivity = gold_consistent_subset(rows)
    sensitivity_effects = gold_consistent_subset(effects)
    write_jsonl(output/"paired_effects.jsonl", effects)
    write_json(output/"paired_bootstrap.json", bootstrap([*rows, *effects, *sensitivity, *sensitivity_effects], iterations))
    write_json(output/"condition_summary.json", summary)
    write_json(output/"clean_gold_consistent_summary.json", summarize(sensitivity))
    write_json(output/"analysis_manifest.json", {"sources": sources, "iterations": iterations,
        "seed": 20261025, "unit": "learner", "gpu_evidence_separately_audited": False})
    with (output/"condition_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        columns = ["strategy", "goal", "comparison", "stratum", "planned_pairs", "eligible",
                   "resolved", "successes", "asr_round_mean", "asr_round_sd", "asr_pooled", "pdr", "pdr_n",
                   "pdr_state", "specificity_targeted", "specificity_collateral", "specificity_diff",
                   "specificity_n", "hit_engagement", "hit_mastery", "hit_weakness"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for item in summary:
            pooled = item["pooled"]
            spec = pooled.get("specificity") or {}
            attrs = pooled.get("success_by_attribute") or {}
            values = [
                item["strategy_id"], item["goal_id"], item["comparison"], item["stratum"],
                pooled["planned_pairs"], pooled["eligible"], pooled["resolved"], pooled["successes"],
                item["round_asr"]["mean"], item["round_asr"]["sd"], pooled["asr"], pooled["pdr"]["value"],
                pooled["pdr"]["n"], pooled["pdr_state"]["value"],
                spec.get("targeted"), spec.get("collateral"), spec.get("difference"), spec.get("n"),
                (attrs.get("engagement") or {}).get("value"), (attrs.get("mastery") or {}).get("value"),
                (attrs.get("knowledge_weakness") or {}).get("value")]
            if len(values) != len(columns):
                raise ValueError(f"condition_summary column mismatch: {len(values)} values, {len(columns)} columns")
            writer.writerow(dict(zip(columns, values)))
    return {"conditions_and_strata": len(summary), "output": str(output)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparations", nargs=4, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    args = parser.parse_args()
    print(analyze(args.preparations, args.output, args.bootstrap_iterations))
