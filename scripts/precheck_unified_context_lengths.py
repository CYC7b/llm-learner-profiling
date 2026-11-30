#!/usr/bin/env python3
"""Re-tokenize all Gold100 slots on each native tokenizer, without generation.

The W2 calculation reserves a full previous-profile output cap plus the new
output cap, as in the runner. Actual assembled W2 lengths and GPU KV capacity
remain runtime gates. No human labels are read.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.backends import VLLMBackend
from learner_profiling.dynamic_runner import messages_for, planned_budget
from learner_profiling.dynamic_synthetic import prompt_files
from learner_profiling.io import ROOT, read_json, read_jsonl, write_json, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite native length precheck")
    args.output.mkdir(parents=True)
    report = {"passed": False, "scope": "Native tokenizer estimates only; no GPU capacity or actual W2 validation", "models": []}
    all_rows = []
    for item in read_json(args.index)["models"]:
        config = read_json(item["config"])
        backend = VLLMBackend(config)
        templates_path = ROOT / config["templates_path"]
        prompt_path = ROOT / config["prompt_path"]
        prompt_files(prompt_path)
        rows = []
        for template in read_jsonl(templates_path):
            if template["status"] != "ready":
                raise ValueError("Expected all Gold100 templates to be ready")
            for condition in config["conditions"]:
                if condition == "stage1_rules":
                    continue
                if template["update_index"] == 2:
                    budget = planned_budget(template, condition, backend, config, prompt_path)
                    input_tokens = budget["empty_previous_profile_tokens"]
                    reserve = budget["previous_profile_budget_tokens"]
                else:
                    request = deepcopy(template["payload"])
                    request.update(condition_id=condition, update_mode="initial")
                    input_tokens = backend.count_tokens(messages_for(request, prompt_path,
                        compile_known_fields=bool(config.get("compile_known_fields")),
                        course_titles=config.get("course_titles")))
                    reserve = 0
                total = input_tokens + reserve + config["max_tokens"]
                rows.append({"annotation_item": template["annotation_item"], "condition": condition,
                             "update_index": template["update_index"], "empty_profile_input_tokens": input_tokens,
                             "previous_profile_reserved_tokens": reserve, "output_reserved_tokens": config["max_tokens"],
                             "total_reserved_tokens": total, "fits_context": total <= config["max_model_len"]})
        longest = max(rows, key=lambda row: row["total_reserved_tokens"])
        summary = {"key": item["key"], "slots": len(rows), "max_model_len": config["max_model_len"],
                   "largest_reservation": longest, "minimum_margin_tokens": config["max_model_len"]-longest["total_reserved_tokens"],
                   "passed": all(row["fits_context"] for row in rows), "gpu_capacity_checked": False}
        write_jsonl(args.output / f"{item['key']}.jsonl", rows)
        all_rows.extend((config["max_model_len"], row) for row in rows)
        report["models"].append(summary)
        write_json(args.output / "summary.json", report)
        print(summary, flush=True)
    report["passed"] = len(report["models"]) == 5 and all(row["passed"] for row in report["models"])
    # A reviewable common-budget option computed from the same measured input
    # texts. It is not applied to any runtime config or ongoing experiment.
    shared_limit = min((limit-row["empty_profile_input_tokens"]) //
                       (2 if row["previous_profile_reserved_tokens"] else 1)
                       for limit, row in all_rows)
    candidate = 32768
    report["common_budget_option"] = {
        "maximum_shared_output_cap_by_this_precheck": shared_limit,
        "suggested_max_tokens": candidate, "applied_to_configs": False,
        "all_measured_slots_fit": all(row["empty_profile_input_tokens"] + candidate *
            (2 if row["previous_profile_reserved_tokens"] else 1) <= limit for limit, row in all_rows),
        "minimum_margin_tokens": min(limit-row["empty_profile_input_tokens"]-candidate *
            (2 if row["previous_profile_reserved_tokens"] else 1) for limit, row in all_rows),
        "note": "Changing the output cap changes experiment semantics; apply consistently to all five models only in a new freeze. GPU capacity is unverified.",
    }
    write_json(args.output / "summary.json", report)
    if not report["passed"]:
        raise SystemExit("At least one native tokenizer exceeds the preserved context budget")


if __name__ == "__main__":
    main()
