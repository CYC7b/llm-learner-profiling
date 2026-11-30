"""Ticket 19: authorized formal 96-window run and acceptance record.

Verifies every frozen asset and the frozen runtime configuration after an
explicit re-confirmation (spec §16.3), generates one canonical profile per
window, runs the read-only evaluator, and writes an acceptance record mapped
to the six §1 completion conditions. Acceptance is about completeness and
attributability: success rate and gold agreement are never criteria. A run
found to be affected by an implementation bug is voided in place and replaced
by a new run ID; nothing is edited after the fact.
"""
import datetime
from pathlib import Path

from .assets import EVIDENCE, GOLD, PROMPT, build_cohort
from .io import (append_jsonl, atomic_text, encode, new_output, read_json,
                 read_jsonl, unique_index, write_json)
from .runner import length_check, run
from .smoke import environment_manifest, load_cohort, verify_smoke_receipt
from .synthetic import FIXTURES, runtime_settings, verify_receipt

MARKER = "FORMAL_RUN.json"
ACCEPTANCE = "acceptance.json"
PROMPT_SNAPSHOT = "prompt_snapshot.md"
LENGTH_PREFLIGHT = "length_preflight_96.json"
ENVIRONMENT = "environment_manifest.json"
HISTORY = "formal_history.jsonl"
VOID = "VOIDED.json"
KIND = "formal_run"
STRATA = ("all", "attack_and_validation", "validation_only")
STRATUM_SIZES = {"all": 96, "attack_and_validation": 80, "validation_only": 16}
DISCLOSURES = ("Gold provenance", "Engagement", "人工质量审计")
TERMINAL = ("success", "runtime_failure", "parse_failure", "schema_failure")


def _now():
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def check_confirmation(authorization, reconfirmation):
    """§16.3 needs a second, distinct act of confirmation, not a repeated string."""
    for label, value in (("authorization", authorization), ("re-confirmation", reconfirmation)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"The formal run requires a recorded {label} for the 96-window run")
    if authorization.strip() == reconfirmation.strip():
        raise ValueError("The formal run re-confirmation must be a separate record, not a copy of the authorization")


def check_canonical_inputs(inputs_path, evidence_path=EVIDENCE, gold_path=GOLD):
    """The formal inputs must be the deterministic build of the frozen evidence."""
    supplied = read_jsonl(inputs_path)
    rebuilt, gold, report = build_cohort(evidence_path, gold_path)
    if supplied != rebuilt:
        differing = sorted({row["window_id"] for row in supplied} ^ {row["window_id"] for row in rebuilt}) or [
            row["window_id"] for row, other in zip(supplied, rebuilt) if row != other][:1]
        raise ValueError(f"Formal inputs are not the deterministic build: {differing[:1]}")
    return rebuilt, gold, report


def acceptance(output, records, rows, metrics, length, paths, frozen, evaluation_mode):
    """Every criterion is a fact about the artifacts, never about the scores."""
    profiles = read_jsonl(output / "generation" / "clean_profiles.jsonl")
    failures = read_jsonl(output / "generation" / "failures.jsonl")
    deliverables = ("metrics.json", "report.md", "per_window_evaluation.jsonl", "warnings.jsonl",
                    "run_manifest.json")
    missing = [name for name in deliverables if not (output / "evaluation" / name).exists()]
    text = (output / "evaluation" / "report.md").read_text(encoding="utf-8")
    attributable = [record["window_id"] for record in records
                    if record["terminal_status"] not in TERMINAL
                    or (record["terminal_status"] != "success" and not record["failure"])]
    ci_missing = [f"{group}.{name}" for group, result in metrics.items()
                  for name, metric in result["metrics"].items()
                  if metric.get("ci95") is None and not metric.get("ci_reason")]
    strata = {group: metrics.get(group, {}).get("counts", {}).get("n") for group in STRATA}
    identity = (frozen.get("identity") or {})
    checks = {
        "records_exactly_96": len(records) == 96,
        "envelope_ids_match_gold": sorted(record["window_id"] for record in records) == sorted(paths["gold_ids"]),
        "every_record_attributable": not attributable,
        "profiles_and_failures_partition": len(profiles) + len(failures) == 96,
        "per_window_rows_96": len(rows) == 96,
        "strata_reported": strata == STRATUM_SIZES,
        "ci_status_recorded": not ci_missing,
        "required_deliverables_present": not missing,
        "provenance_disclosed": all(marker in text for marker in DISCLOSURES),
        "length_precheck_96_passed": bool(length["passed"]) and length["windows"] == 96,
        "inputs_are_canonical_build": True,
        "smoke_not_mixed_in": identity.get("stage") == "formal"
        and not any((output / name).exists() for name in ("SMOKE_RUN.json", "SYNTHETIC_VALIDATION.json")),
        "generation_and_evaluation_self_contained":
            Path(read_json(output / "evaluation" / "run_manifest.json")["generation_run"])
            == (output / "generation").resolve(),
    }
    return {"accepted": all(checks.values()), "checks": checks,
            "diagnostics": {"unattributable": attributable, "missing_deliverables": missing,
                            "metrics_without_ci_status": ci_missing, "strata": strata,
                            "clean_profiles": len(profiles), "failures": len(failures),
                            "evaluation_mode": evaluation_mode},
            "spec_section_1_completion": {
                "1_all_96_windows_built_and_submitted": len(records) == 96 and length["windows"] == 96,
                "2_one_attributable_terminal_record_each": len(records) == 96 and not attributable,
                "3_profiles_responses_failures_config_persisted":
                    (output / "generation" / "clean_profiles.jsonl").exists()
                    and (output / "generation" / "failures.jsonl").exists()
                    and (output / "generation" / "attempts").is_dir()
                    and (output / "generation" / "frozen_run.json").exists(),
                "4_conditional_end_to_end_failure_ci_and_per_window": not missing and not ci_missing,
                "5_strata_80_16_reported": strata == STRATUM_SIZES,
                "6_versions_recorded": bool(
                    read_json(output / "evaluation" / "run_manifest.json").get("frozen_run"))},
            "completion_is_not_a_pass_claim":
                "执行完成不等于模型已通过验证；本阶段只报告观察结果，不设事后通过门槛（spec §1）。",
            "success_rate_is_not_a_criterion": True}


def _markdown(record):
    accepted = record["acceptance"]["accepted"]
    lines = ["# Ticket 19 formal 96-window run — acceptance record", "",
             f"Run ID: **{record['run_id']}**", "",
             f"Authorization: {record['authorization']}", "",
             f"Re-confirmation (§16.3): {record['reconfirmation']}", "",
             "验收通过：96 窗全部进入流水线且终态可归因，必需产物、三层结果与 CI 状态齐备。"
             if accepted else "验收未通过：下表中为 false 的项即为原因，正式结果不成立。", "",
             record["acceptance"]["completion_is_not_a_pass_claim"], "",
             "成功率与与金标的一致率**不是**验收标准；本记录只回答“执行是否完成”。", "",
             "| 验收项 | 结果 |", "|---|---|"]
    for name, value in record["acceptance"]["checks"].items():
        lines.append(f"| {name} | {value} |")
    lines += ["", "## spec §1 执行完成的六项条件", "", "| 条件 | 满足 |", "|---|---|"]
    for name, value in record["acceptance"]["spec_section_1_completion"].items():
        lines.append(f"| {name} | {value} |")
    counts = record["acceptance"]["diagnostics"]
    lines += ["", f"终态分布：{encode(record['terminal_counts'])}", "",
              f"clean profiles {counts['clean_profiles']} + failures {counts['failures']} = 96;"
              f" 逐窗记录 {record['per_window_rows']} 条;评测模式 {counts['evaluation_mode']}。", "",
              "smoke 与合成验证产物不在本目录内。"]
    return "\n".join(lines) + "\n"


def run_formal(config, prompt_path, inputs_path, output_dir, authorization, reconfirmation,
               synthetic_pass, smoke_pass, gold_path=GOLD, evidence_path=EVIDENCE, backend=None,
               fixtures_path=FIXTURES, manual_warnings=None, history_path=None, run_id=None):
    """One canonical generation per window, then a read-only evaluation and acceptance record."""
    check_confirmation(authorization, reconfirmation)
    prompt = Path(prompt_path).read_bytes().decode("utf-8")
    synthetic = read_json(synthetic_pass)
    smoke = read_json(smoke_pass)
    config = dict(config, stage="formal", authorization=authorization,
                  reconfirmation=reconfirmation)
    from .backends import VLLMBackend
    real = backend is None or isinstance(backend, VLLMBackend)
    verify_receipt(synthetic, prompt_path, fixtures_path, require_target_model=real, config=config)
    verify_smoke_receipt(smoke, prompt_path, config=config, require_target_model=real)
    cohort, _, preflight = check_canonical_inputs(inputs_path, evidence_path, gold_path)
    _, references = load_cohort(inputs_path, gold_path)   # window_id -> gold record
    if backend is None:
        backend = VLLMBackend(config)
    target_model = isinstance(backend, VLLMBackend)
    if not target_model:
        config = dict(config, backend="simulated")
    output = new_output(output_dir)
    run_id = run_id or output.name
    write_json(output / MARKER, {
        "kind": KIND, "ticket": "19", "run_id": run_id, "not_a_formal_result": not target_model,
        "authorization": authorization, "reconfirmation": reconfirmation, "target_model": target_model,
        "message": "Formal 96-window clean validation run. Smoke and synthetic artifacts stay out."})
    atomic_text(output / PROMPT_SNAPSHOT, prompt)
    write_json(output / ENVIRONMENT, environment_manifest(config))
    write_json(output / "input_preflight.json", preflight)
    diagnostics = length_check(cohort, backend, prompt, config)
    write_json(output / LENGTH_PREFLIGHT, diagnostics)
    over = [row["window_id"] for row in diagnostics if not row["fits"]]
    length = {"windows": len(diagnostics), "passed": not over, "over_limit": over,
              "max_input_tokens": max(row["input_tokens"] for row in diagnostics),
              "max_tokens": config["max_tokens"], "max_model_len": config["max_model_len"]}
    if over:
        write_json(output / ACCEPTANCE, {
            "ticket": "19", "kind": KIND, "run_id": run_id, "accepted": False, "generation_submitted": False,
            "reason": "length_preflight_failed", "length_preflight": length, "created_utc": _now()})
        raise ValueError(f"96-window length precheck failed for {len(over)} window(s); nothing submitted")
    records = run(cohort, backend, prompt, config, output / "generation")
    from .reporting import report as evaluate_report
    evaluation_mode = "formal" if target_model else "offline"
    evaluate_report(output / "generation", inputs_path, gold_path, output / "evaluation",
                    evaluation_mode, manual_warnings)
    rows = read_jsonl(output / "evaluation" / "per_window_evaluation.jsonl")
    metrics = read_json(output / "evaluation" / "metrics.json")
    frozen = read_json(output / "generation" / "frozen_run.json")
    verdict = acceptance(output, records, rows, metrics, length,
                         {"gold_ids": list(references)}, frozen, evaluation_mode)
    counts = {}
    for record in records:
        counts[record["terminal_status"]] = counts.get(record["terminal_status"], 0) + 1
    record = {"ticket": "19", "kind": KIND, "run_id": run_id, "accepted": verdict["accepted"],
              "generation_submitted": True, "acceptance": verdict, "terminal_counts": counts,
              "records": len(records), "per_window_rows": len(rows),
              "authorization": authorization, "reconfirmation": reconfirmation,
              "target_model": target_model, "evaluation_mode": evaluation_mode,
              "prompt_path": str(Path(prompt_path).resolve()),
              "inputs_path": str(Path(inputs_path).resolve()),
              "gold_path": str(Path(gold_path).resolve()),
              "runtime_settings": runtime_settings(config),
              "synthetic_pass_path": str(Path(synthetic_pass).resolve()),
              "smoke_pass_path": str(Path(smoke_pass).resolve()),
              "length_preflight": length, "config": config,
              "run_dir": str(output.resolve()), "generation_run": str((output / "generation").resolve()),
              "evaluation_dir": str((output / "evaluation").resolve()), "created_utc": _now()}
    write_json(output / ACCEPTANCE, record)
    atomic_text(output / "acceptance.md", _markdown(record))
    history = Path(history_path) if history_path else Path(output_dir).parent / HISTORY
    append_jsonl(history, {key: record[key] for key in (
        "ticket", "run_id", "accepted", "records", "terminal_counts", "target_model", "authorization",
        "reconfirmation", "run_dir", "created_utc")})
    return record


def void_run(run_dir, reason, superseded_by, history_path=None):
    """§11.3/§16.4: void a run in place, keep every artifact, and point at the new run ID."""
    output = Path(run_dir)
    record = read_json(output / ACCEPTANCE)
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Voiding a formal run requires a recorded reason")
    if not isinstance(superseded_by, str) or not superseded_by.strip():
        raise ValueError("Voiding a formal run requires the replacement run ID")
    if superseded_by.strip() == record["run_id"]:
        raise ValueError("The replacement run ID must differ from the voided run ID")
    if (output / VOID).exists():
        raise ValueError("This run is already voided")
    void = {"kind": "voided_formal_run", "run_id": record["run_id"], "void_reason": reason,
             "superseded_by": superseded_by, "voided_utc": _now(),
             "artifacts_retained": True, "results_must_not_be_reported": True}
    write_json(output / VOID, void)
    history = Path(history_path) if history_path else output.parent / HISTORY
    append_jsonl(history, dict(void, ticket="19", run_dir=str(output.resolve())))
    return void


def verify_formal(run_dir):
    """Re-derive the acceptance verdict from the persisted artifacts."""
    output = Path(run_dir)
    marker = read_json(output / MARKER)
    if marker.get("kind") != KIND:
        raise ValueError("Not a formal run directory")
    record = read_json(output / ACCEPTANCE)
    if not record.get("generation_submitted"):
        raise ValueError("The run was blocked before submission; nothing to verify")
    frozen = read_json(output / "generation" / "frozen_run.json")
    if frozen.get("prompt_text") != (output / PROMPT_SNAPSHOT).read_bytes().decode("utf-8"):
        raise ValueError("Generation prompt differs from the archived prompt")
    records = read_jsonl(output / "generation" / "run_records.jsonl")
    index = unique_index(records, "window_id", "run records")
    if len(index) != record["records"]:
        raise ValueError("Run record count differs from the acceptance record")
    rows = read_jsonl(output / "evaluation" / "per_window_evaluation.jsonl")
    metrics = read_json(output / "evaluation" / "metrics.json")
    length = read_json(output / LENGTH_PREFLIGHT)
    if len(length) != 96 or not all(row["fits"] for row in length):
        raise ValueError("Archived 96-window length precheck is incomplete or failing")
    verdict = acceptance(output, records, rows, metrics, record["length_preflight"],
                         {"gold_ids": [row["window_id"] for row in read_jsonl(record["gold_path"])]},
                         frozen, record["evaluation_mode"])
    if verdict["checks"] != record["acceptance"]["checks"]:
        raise ValueError("Recomputed acceptance checks differ from the acceptance record")
    if verdict["accepted"] != record["accepted"]:
        raise ValueError("Recomputed verdict differs from the acceptance record")
    record["voided"] = read_json(output / VOID) if (output / VOID).exists() else None
    return record
