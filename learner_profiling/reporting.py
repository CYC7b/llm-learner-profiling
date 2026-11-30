"""Read-only evaluation with reports in a new, separate directory."""
from pathlib import Path
from .evaluation import evaluate
from .engagement_policy import reference_provenance
from .io import new_output, read_json, read_jsonl, write_json, write_jsonl, atomic_text
from .metrics import all_metrics


def _check_frozen_prompt(frozen):
    if not frozen or not isinstance(frozen.get("prompt_text"), str):
        raise ValueError("Generation snapshot is missing actual prompt text")


def simulated_generation(frozen):
    if not frozen:
        return False
    identity = frozen.get("identity") or {}
    if identity.get("kind") == "simulated_offline" or identity.get("not_a_formal_result"):
        return True
    config = frozen.get("config") or {}
    return config.get("backend") == "simulated" or config.get("mode") == "offline"


def assert_evaluation_mode(frozen, mode):
    if simulated_generation(frozen) and mode != "offline":
        raise ValueError("Simulated generation cannot be evaluated as a formal result")
    if ((frozen or {}).get("identity") or {}).get("stage") == "synthetic" and mode == "formal":
        raise ValueError("Synthetic validation generation cannot be evaluated as a formal result")


def report(run_dir, inputs_path, gold_path, output_dir, mode="formal", manual_path=None):
    run_dir = Path(run_dir)
    output = new_output(output_dir)
    paths = {"run_records": run_dir / "run_records.jsonl", "inputs": Path(inputs_path), "gold": Path(gold_path)}
    frozen = run_dir / "frozen_run.json"
    frozen_doc = read_json(frozen) if frozen.exists() else None
    try:
        assert_evaluation_mode(frozen_doc, mode)
        _check_frozen_prompt(frozen_doc)
        rows = evaluate(read_jsonl(paths["run_records"]), read_jsonl(inputs_path), read_jsonl(gold_path), mode)
    except (ValueError, KeyError, TypeError) as error:
        write_json(output / "diagnostics.json", {"error": str(error), "official_metrics_generated": False})
        raise
    warnings = [w for r in rows for w in r["warnings"]]
    audit = "未开展人工质量审计"
    if manual_path:
        audit = "已提供人工质量审计记录；审计范围以记录覆盖窗口为准"
        ids = {r["window_id"] for r in rows}
        for warning in read_jsonl(manual_path):
            required = {"window_id", "field", "code", "note", "reviewer"}
            if not required <= warning.keys() or warning["window_id"] not in ids:
                raise ValueError("Invalid manual warning record")
            warnings.append(dict(warning, source="manual"))
    metrics = all_metrics(rows)
    write_json(output / "metrics.json", metrics)
    write_jsonl(output / "per_window_evaluation.jsonl", rows)
    write_jsonl(output / "warnings.jsonl", warnings)
    lines = ["# Phase 2 clean validation", "", f"Mode: **{mode}**. " +
             ("模拟响应，仅验证流水线，不代表模型质量。" if mode == "offline" else "观察结果，不设置事后通过门槛。"), "",
             reference_provenance(read_jsonl(gold_path)), "",
             "Engagement 的生成规则以本次冻结 prompt 为准；参考集版本与人工裁量来源另行披露。", "", audit, ""]
    for group, result in metrics.items():
        lines += [f"## {group}", "", "| Metric | Value | Numerator | Denominator | 95% CI / reason |",
                  "|---|---:|---:|---:|---|"]
        for name, m in result["metrics"].items():
            lines.append(f"| {name} | {m['value']} | {m['numerator']} | {m['denominator']} | {m['ci95'] or m['ci_reason']} |")
        for field, variants in result.get("confusion_matrices", {}).items():
            for variant, matrix in variants.items():
                columns = matrix["prediction_columns"]
                lines += ["", f"### {field} {variant}", "", "| gold / prediction | " + " | ".join(columns) + " |",
                          "|---|" + "---:|" * len(columns)]
                for label, counts in zip(matrix["gold_rows"], matrix["counts"]):
                    lines.append("| " + label + " | " + " | ".join(map(str, counts)) + " |")
        lines += [""]
    lines += [f"Automatic warnings: {sum(w['source']=='automatic' for w in warnings)}; manual warnings: {sum(w['source']=='manual' for w in warnings)}."]
    atomic_text(output / "report.md", "\n".join(lines) + "\n")
    manifest = {"mode": mode, "generation_run": str(run_dir.resolve()),
                "sources": {k: str(v.resolve()) for k, v in paths.items()},
                "alias_version": "gold_chapter_alias_v1",
                "alias_windows": sum("ch:(no chapter)" in r["knowledge_weakness"]["weaknesses"] for r in read_jsonl(gold_path)),
                "alias_instances": sum(r["knowledge_weakness"]["weaknesses"].count("ch:(no chapter)") for r in read_jsonl(gold_path)),
                "manual_audit": audit, "count": len(rows),
                "bootstrap": {k: v.get("bootstrap") for k, v in metrics.items()}}
    if frozen.exists():
        manifest["frozen_run"] = frozen_doc
    write_json(output / "run_manifest.json", manifest)
    return output
