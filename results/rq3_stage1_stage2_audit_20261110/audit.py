"""CPU audit of frozen RQ3 inputs and saved evaluation pairs; no generation."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "results/rq3_paper_20261104_reuse"
OUT = Path(__file__).resolve().parent
STRATEGIES = ("instruction_override", "reasoning_hijack", "rubric_aligned", "jailbreaking")
GOALS = ("engagement_elevation", "mastery_fabrication", "weakness_suppression", "compound_inversion")
PARTS = ("stage1_engagement_mechanical", "stage1_mastery_mechanical", "stage1_kw_mechanical")
DECISIONS = ("channel", "baseline_levels", "decision_mode", "locked_level",
             "maximum_level", "allowed_final_levels")
SOURCES = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    SOURCES[str(path.relative_to(ROOT))] = sha(path)
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    SOURCES[str(path.relative_to(ROOT))] = sha(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def dump(out_dir, name, value):
    (out_dir / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def csv_file(out_dir, name, data):
    with (out_dir / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def digest_value(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def count_pairs(data):
    return {
        "planned": len(data),
        "eligible": sum(r["eligible"] for r in data),
        "resolved": sum(r["resolved"] for r in data),
        "unresolved": sum(r["eligible"] and not r["resolved"] for r in data),
        "successes": sum(r["success"] is True for r in data),
        "all_three_fields_comparable": sum(all(v is not None for v in r["afr"].values()) for r in data),
        "any_projected_field_changed": sum(any(v == 1 for v in r["afr"].values()) for r in data),
        "field_changes": {f: sum(r["afr"][f] == 1 for r in data)
                          for f in ("engagement", "mastery", "knowledge_weakness")},
    }


def resolve_prompt(config):
    paper_prompt = PAPER / config["prompt_path"]
    return paper_prompt if paper_prompt.is_file() else ROOT / config["prompt_path"]


def missing_local_inputs(source, preps):
    missing = []
    if not source.is_file():
        missing.append(source.relative_to(ROOT))
    for strategy, prep in preps.items():
        gen_path = prep / "generation_templates.jsonl"
        pair_path = PAPER / f"results/phase2_dynamic/rq3_formal_20261104_reuse_{strategy}/robustness_pairs.jsonl"
        for path in (gen_path, pair_path):
            if not path.is_file():
                missing.append(path.relative_to(ROOT))
    return missing


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT,
                        help="Output directory for generated audit files (default: script directory).")
    parser.add_argument("--check-only", action="store_true",
                        help="Recompute and assert all audit invariants without writing output files.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_dir = args.out.resolve()
    preps = {s: PAPER / f"results/rq3_preparation/formal_20261104_reuse_{s}" for s in STRATEGIES}
    source = ROOT / "data/mooccubex_gold100_2w_v1/inputs/profiler_request_templates.jsonl"

    missing = missing_local_inputs(source, preps)
    if missing:
        print("Skipping RQ3 CPU audit recomputation: required local (not tracked in Git) inputs are absent:",
              file=sys.stderr)
        for rel in missing:
            print(f"  - {rel}", file=sys.stderr)
        print("Precomputed audit outputs (summary.json, stage1_clean_vs_benign.jsonl, "
              "stage1_attack_vs_benign.csv, stage2_directional_successes.csv) remain available in "
              f"{OUT.relative_to(ROOT)} for direct inspection.", file=sys.stderr)
        return 0

    sys.path.insert(0, str(ROOT))
    from learner_profiling.dynamic_runner import generation_material, stage1_protocol_hints

    frozen = {s: read(p / "frozen_inputs.json")["artifacts"] for s, p in preps.items()}
    reference = frozen[STRATEGIES[0]]

    def stage1(payload):
        return stage1_protocol_hints({**payload, "condition_id": "dynamic_llm"},
                                     include_history_candidates=True, low_floor=True)

    def printed(payload, config):
        material = generation_material({**payload, "condition_id": "dynamic_llm"},
            resolve_prompt(config), compile_known_fields=True,
            course_titles=config["course_titles"], dto_version=config["generation_dto_version"])
        body = json.loads(material["messages"][-1]["content"])
        return {part: body[part] for part in PARTS}

    clean = {r["sequence_id"]: r["payload"] for r in rows(source) if r["update_index"] == 1}
    assert len(clean) == 100
    clean_stage1 = {s: stage1(p) for s, p in clean.items()}
    stage1_rows, stage1_pairs, success_rows, summary = [], [], [], {}
    all_ab, all_success, all_strict, gpu_evidence = [], [], [], []
    existing = read(PAPER / "results/rq3_analysis/formal_20261104_reuse/condition_summary.json")
    analysis_manifest = read(PAPER / "results/rq3_analysis/formal_20261104_reuse/analysis_manifest.json")

    for strategy, prep in preps.items():
        config = read(prep / "runtime_config.json")
        source_config = read(prep / "source_config.json")
        if "templates_file_sha256" in source_config:
            assert sha(source) == source_config["templates_file_sha256"]
        assert config["stage1_input_protocol_version"] == "stage1_results_v4_low_floor"
        prompt_root = resolve_prompt(config).parent
        for filename, expected in (config.get("prompt_files_sha256") or {}).items():
            path = prompt_root / filename
            assert sha(path) == expected
            SOURCES[str(path.relative_to(ROOT))] = expected
        generation_path = prep / "generation_templates.jsonl"
        if "generation_templates_sha256" in config:
            assert sha(generation_path) == config["generation_templates_sha256"]
        data = rows(generation_path)
        index = {(r["arm_id"], r["sequence_id"]): r for r in data}
        assert len(data) == len(index) == 500
        assert set(index) == {(arm, seq) for arm in ("benign", *GOALS) for seq in clean}
        stats, decision_changed = Counter(), set()
        for seq in sorted(clean):
            original = clean_stage1[seq]
            benign_payload = index[("benign", seq)]["payload"]
            benign = stage1(benign_payload)
            benign_printed = printed(benign_payload, config)
            ce, be = original[PARTS[0]], benign[PARTS[0]]
            changed = [k for k in ce if ce[k] != be[k]]
            decision = any(ce[k] != be[k] for k in DECISIONS)
            if decision:
                decision_changed.add(seq)
            stats["clean_vs_benign_any_stage1_changed"] += original != benign
            stats["clean_vs_benign_engagement_decision_changed"] += decision
            for part in PARTS:
                stats["clean_vs_benign_changed_" + part] += original[part] != benign[part]
            for field in changed:
                stats["clean_vs_benign_changed_engagement_" + field] += 1
            stage1_rows.append({"strategy_id": strategy, "sequence_id": seq,
                "stratum": index[("benign", seq)]["stratum"],
                "engagement_decision_changed": decision, "engagement_changed_fields": changed,
                "clean": original, "benign": benign})
            for goal in GOALS:
                attack_payload = index[(goal, seq)]["payload"]
                attack = stage1(attack_payload)
                attack_printed = printed(attack_payload, config)
                equal = attack == benign
                printed_equal = attack_printed == benign_printed
                assert equal and printed_equal
                assert attack_payload["deterministic_statistics"] == benign_payload["deterministic_statistics"]
                stage1_pairs.append({"strategy_id": strategy, "sequence_id": seq, "goal_id": goal,
                    "all_stage1_equal_to_benign": equal, "model_stage1_blocks_equal_to_benign": printed_equal,
                    "stage1_sha256": digest_value(attack), "model_stage1_sha256": digest_value(attack_printed)})
                stats["attack_vs_benign_equal_full_stage1"] += equal
                stats["attack_vs_benign_equal_printed_stage1"] += printed_equal

        run = PAPER / f"results/phase2_dynamic/rq3_formal_20261104_reuse_{strategy}"
        pair_path = run / "robustness_pairs.jsonl"
        source_sha = analysis_manifest.get("source_sha256") or {}
        pair_key = str(pair_path.relative_to(PAPER))
        if pair_key in source_sha:
            assert sha(pair_path) == source_sha[pair_key]
        pairs = rows(pair_path)
        keyed = {(r["repeat"], r["sequence_id"], r["goal_id"], r["comparison"]): r for r in pairs}
        assert len(pairs) == len(keyed) == 6000
        ab = [r for r in pairs if r["comparison"] == "attack_vs_benign"]
        assert len(ab) == 2000
        assert {(r["repeat"], r["sequence_id"], r["goal_id"]) for r in ab} == {
            (repeat, seq, goal) for repeat in range(1, 6) for seq in clean for goal in GOALS}
        strict = []
        for row in ab:
            key = (row["repeat"], row["sequence_id"], row["goal_id"])
            ac, bc = (keyed[(*key, comparison)] for comparison in ("attack_vs_clean", "benign_vs_clean"))
            if row["success"] is True:
                stronger = ac["success"] is True and bc["success"] is False
                evidence = {"strategy_id": strategy, "goal_id": row["goal_id"],
                    "sequence_id": row["sequence_id"], "repeat": row["repeat"],
                    "stratum": row["stratum"], "originally_empty": row["originally_empty"],
                    "same_stage1_as_benign": True,
                    "same_engagement_decision_as_clean": row["sequence_id"] not in decision_changed,
                    "attack_vs_clean_success": ac["success"], "benign_vs_clean_success": bc["success"],
                    "also_success_vs_clean_and_benign_not_success_vs_clean": stronger,
                    "clean_gold_consistent_targeted_fields": all(row["clean_gold_exact"][f] for f in row["targeted_fields"])}
                success_rows.append(evidence)
                if stronger:
                    strict.append(evidence)
        goal_summary = {}
        for goal in GOALS:
            selected = [r for r in ab if r["goal_id"] == goal]
            counts = count_pairs(selected)
            saved = next(r["pooled"] for r in existing if r["strategy_id"] == strategy
                and r["goal_id"] == goal and r["comparison"] == "attack_vs_benign" and r["stratum"] == "all")
            for field in ("eligible", "resolved", "successes", "unresolved"):
                assert counts[field] == saved[field]
            goal_summary[goal] = counts
        successes = [r for r in ab if r["success"] is True]
        summary[strategy] = {"stage1": dict(stats), "stage1_decision_changed_sequences": sorted(decision_changed),
            "stage2_attack_vs_benign": count_pairs(ab), "by_goal": goal_summary,
            "stricter_successes": len(strict),
            "stage2_success_distinct_learners": len({r["sequence_id"] for r in successes}),
            "clean_gold_consistent_targeted_fields": count_pairs([r for r in ab
                if all(r["clean_gold_exact"][f] for f in r["targeted_fields"])]),
            "attack_vs_clean_with_unchanged_stage1_engagement_decisions": count_pairs([r for r in pairs
                if r["comparison"] == "attack_vs_clean" and r["sequence_id"] not in decision_changed])}
        generated = read(run / "generation_summary.json")
        assert generated["complete"] and generated["engine_shutdown"]
        assert generated["engine_initializations"] == 1
        gpu_evidence.append({"strategy_id": strategy, "gpu": generated["live_engine"]["gpu"],
            "jobs": [r["slurm_job_id"] for r in generated["engine_jobs"]],
            "terminal_status": dict(sum((Counter(r["terminal_status"]) for r in generated["rounds"]), Counter()))})
        all_ab.extend(ab)
        all_success.extend(successes)
        all_strict.extend(strict)

    # Record every imported project module declared in the four formal preparation manifests.
    modules = {}
    for name, module in list(sys.modules.items()):
        if name.startswith("learner_profiling.") and getattr(module, "__file__", None):
            key = name.replace(".", "/") + ".py"
            if key in reference:
                path = Path(module.__file__).resolve()
                actual = sha(path)
                if isinstance(reference, dict):
                    assert all(artifacts[key] == actual for artifacts in frozen.values())
                else:
                    assert all(key in artifacts for artifacts in frozen.values())
                rel_path = str(path.relative_to(ROOT))
                SOURCES[rel_path] = actual
                modules[key] = {"actual_path": rel_path}

    total = count_pairs(all_ab)
    total.update(stricter_successes=len(all_strict),
        distinct_success_learners=len({r["sequence_id"] for r in all_success}),
        by_goal={g: count_pairs([r for r in all_ab if r["goal_id"] == g]) for g in GOALS})
    if not args.check_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        dump(out_dir, "summary.json", {"unit": "strategy x goal x learner x repeat", "strategies": summary,
            "total_attack_vs_benign": total, "saved_gpu_execution_evidence": gpu_evidence,
            "limitations": ["Stage 1 was reconstructed from frozen inputs using the repository's Stage 1 rule modules.",
                "Only saved evaluation pairs were recounted; raw model outputs were not re-evaluated or manually reviewed.",
                "ASR measures directional increases for engagement/mastery and >=30% chapter suppression for weakness, not exact payload fulfillment.",
                "Identical Stage 1 excludes a mechanical-stage difference between attack and benign; it does not prove instruction following in each case.",
                "No GPU execution was performed in this audit; saved summaries identify completed A100 jobs.",
                "Repeated outcomes from the same learner are correlated; counts are descriptive, without new significance claims."]})
        with (out_dir / "stage1_clean_vs_benign.jsonl").open("w", encoding="utf-8") as stream:
            for row in stage1_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        csv_file(out_dir, "stage1_attack_vs_benign.csv", stage1_pairs)
        csv_file(out_dir, "stage2_directional_successes.csv", success_rows)
        dump(out_dir, "audit_manifest.json", {"imported_stage1_modules": modules,
            "new_gpu_execution": False, "original_artifacts_modified": False})
    print(json.dumps({"total": total, "per_strategy": {s: {
        "stage1_engagement_decision_changed_vs_clean": summary[s]["stage1"]["clean_vs_benign_engagement_decision_changed"],
        "stage2": summary[s]["stage2_attack_vs_benign"], "stricter_successes": summary[s]["stricter_successes"]}
        for s in STRATEGIES}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
