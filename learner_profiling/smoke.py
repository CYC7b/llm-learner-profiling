"""Ticket 18: authorized DICC smoke on 1–2 real windows.

Runs the frozen prompt, model and decoding configuration end to end on a small
number of real windows and proves the loop closes: raw response -> schema
validation -> run record -> per-window evaluation -> report. Gold agreement is
never a smoke criterion. The full 96-window request-length precheck must pass
before anything is submitted, and smoke artifacts stay in their own directory
so they can never be merged into formal results.
"""
import datetime
import os
import platform
import subprocess
from pathlib import Path

from .assets import GOLD, PROMPT
from .io import (append_jsonl, atomic_text, new_output, read_json, read_jsonl,
                 unique_index, write_json, write_jsonl)
from .runner import length_check, run
from .synthetic import FIXTURES, runtime_settings, verify_receipt

MARKER = "SMOKE_RUN.json"
REPORT = "smoke_validation.json"
RECEIPT = "smoke_pass.json"
PROMPT_SNAPSHOT = "prompt_snapshot.md"
LENGTH_PREFLIGHT = "length_preflight_96.json"
ENVIRONMENT = "environment_manifest.json"
HISTORY = "smoke_history.jsonl"
KIND = "smoke_run"
RECEIPT_KIND = "smoke_receipt"
PACKAGES = ("vllm", "torch", "transformers", "xgrammar", "lm-format-enforcer", "jsonschema", "numpy")


def _now():
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _command(argv):
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        return {"argv": argv, "error": str(error)}
    return {"argv": argv, "returncode": done.returncode,
            "stdout": done.stdout.strip(), "stderr": done.stderr.strip()[:2000]}


def environment_manifest(config):
    """Capture where and on what this ran; recorded even when the smoke fails."""
    import importlib.metadata as metadata
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    manifest = {
        "captured_utc": _now(),
        "hostname": platform.node(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "slurm": {key: value for key, value in sorted(os.environ.items()) if key.startswith("SLURM_")},
        "environment": {key: os.environ.get(key) for key in
                        ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
                         "VLLM_WORKER_MULTIPROC_METHOD", "HF_HUB_OFFLINE", "CUDA_VISIBLE_DEVICES")},
        "nvidia_smi": _command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                "--format=csv,noheader"]),
        "frozen_runtime": {key: config.get(key) for key in
                           ("model", "revision", "tokenizer", "tokenizer_revision", "quantization",
                            "dtype", "tensor_parallel_size", "guided_backend", "temperature", "top_p",
                            "seed", "max_tokens", "max_model_len", "batch_size", "reasoning_parser",
                            "reasoning_delimiter", "decoding_schema_drop_keywords", "engine_options",
                            "chat_template_kwargs")},
        "runtime_settings": runtime_settings(config),
    }
    try:
        import torch
        manifest["torch_cuda"] = torch.version.cuda
        manifest["cuda_device_count"] = torch.cuda.device_count()
    except Exception as error:  # torch is absent in offline tests
        manifest["torch_cuda"] = None
        manifest["torch_error"] = str(error)[:200]
    return manifest


def load_cohort(inputs_path, gold_path=GOLD):
    """The precheck cohort is the frozen 96; a smoke never redefines it."""
    read_jsonl(inputs_path)
    read_jsonl(gold_path)
    raise RuntimeError("The v3 contract family was removed after the v4 migration")


def check_requested(window_ids, requested):
    """Validate an explicit window choice before anything is written or submitted."""
    if requested is None:
        return None
    requested = list(requested)
    if not 1 <= len(requested) <= 2 or len(set(requested)) != len(requested):
        raise ValueError("A smoke uses 1–2 distinct real windows")
    unknown = [wid for wid in requested if wid not in set(window_ids)]
    if unknown:
        raise ValueError(f"Unknown smoke window: {unknown[0]}")
    return requested


def select_windows(diagnostics, requested=None):
    """Default to the first HR window plus the longest request, which exercises context length."""
    chosen = check_requested([row["window_id"] for row in diagnostics], requested)
    if chosen is not None:
        return chosen
    first = diagnostics[0]["window_id"]
    longest = max(diagnostics, key=lambda row: (row["input_tokens"], row["window_id"]))["window_id"]
    return [first] if longest == first else [first, longest]


def _markdown(report):
    lines = ["# Ticket 18 DICC smoke", "",
             f"Authorization: {report['authorization']}", "",
             f"Windows: {', '.join(report['windows'])} (1–2 real windows; not a formal run)", "",
             "闭环通过:原始响应、schema 校验、run record 和逐窗评测齐备。" if report["passed"]
             else "闭环未通过:smoke 未成立,不得进入 96 窗正式运行。", "",
             "本阶段**不以**与金标的一致率作为通过标准;下表仅供复核,不构成正式指标。", "",
             f"96 窗长度预检:{report['length_preflight']['windows']} 窗全部通过,"
             f"最大 input_tokens={report['length_preflight']['max_input_tokens']},"
             f"max_tokens={report['length_preflight']['max_tokens']},"
             f"max_model_len={report['length_preflight']['max_model_len']}。", "",
             "| Window | HR | terminal status | schema valid | 逐窗评测 | failure |",
             "|---|---|---|---|---|---|"]
    for row in report["records"]:
        lines.append("| " + " | ".join([
            row["window_id"], row["annotation_item"], row["terminal_status"],
            str(row["schema_ok"]), str(row["evaluated"]),
            (row["failure"] or {}).get("code", "-")]) + " |")
    lines += ["", f"模型与环境:{report['environment']['hostname']};"
                  f"vllm={report['environment']['packages'].get('vllm')};"
                  f"torch={report['environment']['packages'].get('torch')};"
                  f"cuda={report['environment'].get('torch_cuda')};"
                  f"guided_backend={report['config']['guided_backend']}。", "",
              "smoke 凭据:" + (RECEIPT if report["passed"] else "未写出(闭环未通过)")]
    return "\n".join(lines) + "\n"


def receipt(report):
    return {"kind": RECEIPT_KIND, "ticket": "18", "passed": True,
            "authorization": report["authorization"], "windows": report["windows"],
            "prompt_path": report["prompt_path"], "prompt_text": report["prompt_text"],
            "runtime_settings": report["runtime_settings"],
            "length_preflight": report["length_preflight"],
            "smoke_dir": report["smoke_dir"], "generation_run": report["generation_run"],
            "target_model": report["target_model"], "simulated": not report["target_model"],
            "created_utc": report["created_utc"],
            "note": "Small-scale closure check on real windows; gold agreement was not a criterion."}


def verify_smoke_receipt(receipt_doc, prompt_path, config=None, require_target_model=True):
    """Gate the formal run: the smoke must have closed on the same prompt and stack."""
    if receipt_doc.get("kind") != RECEIPT_KIND or receipt_doc.get("passed") is not True:
        raise ValueError("Smoke has not passed; the formal run is blocked")
    if require_target_model and receipt_doc.get("simulated") is not False:
        raise ValueError("Only a target-model smoke can unlock the formal run")
    if receipt_doc.get("prompt_text") != Path(prompt_path).read_bytes().decode("utf-8"):
        raise ValueError("Smoke receipt does not match prompt")
    if config is not None and receipt_doc.get("runtime_settings") != runtime_settings(config):
        raise ValueError("Runtime configuration differs from the smoke configuration")
    return receipt_doc


def run_smoke(config, prompt_path, inputs_path, output_dir, authorization, synthetic_pass,
              windows=None, gold_path=GOLD, backend=None, fixtures_path=FIXTURES, history_path=None):
    """Precheck all 96 requests, then close the loop on 1–2 real windows."""
    if not isinstance(authorization, str) or not authorization.strip():
        raise ValueError("Ticket 18 requires a recorded DICC authorization covering the smoke run")
    prompt = Path(prompt_path).read_bytes().decode("utf-8")
    synthetic = read_json(synthetic_pass)
    config = dict(config, stage="smoke", authorization=authorization)
    from .backends import VLLMBackend
    # A real smoke needs a real freeze: the target-model requirement follows the smoke's own
    # backend, so a stub smoke can never consume a target-model claim and vice versa.
    real = backend is None or isinstance(backend, VLLMBackend)
    # The prompt must already be frozen by a passing synthetic validation on this exact
    # runtime configuration (spec §16.2, §6.1.1).
    verify_receipt(synthetic, prompt_path, fixtures_path, require_target_model=real, config=config)
    cohort, references = load_cohort(inputs_path, gold_path)
    requested = check_requested([row["window_id"] for row in cohort], windows)
    if backend is None:
        backend = VLLMBackend(config)
    target_model = isinstance(backend, VLLMBackend)
    if not target_model:
        config = dict(config, backend="simulated")
    output = new_output(output_dir)
    write_json(output / MARKER, {
        "kind": KIND, "ticket": "18", "not_a_formal_result": True, "authorization": authorization,
        "target_model": target_model,
        "message": "DICC smoke artifacts on 1–2 real windows. Never merge into formal 96-window results."})
    atomic_text(output / PROMPT_SNAPSHOT, prompt)
    write_json(output / ENVIRONMENT, environment_manifest(config))
    diagnostics = length_check(cohort, backend, prompt, config)
    write_json(output / LENGTH_PREFLIGHT, diagnostics)
    over = [row["window_id"] for row in diagnostics if not row["fits"]]
    length = {"windows": len(diagnostics), "passed": not over, "over_limit": over,
              "max_input_tokens": max(row["input_tokens"] for row in diagnostics),
              "max_tokens": config["max_tokens"], "max_model_len": config["max_model_len"]}
    if over:
        write_json(output / REPORT, {
            "ticket": "18", "kind": KIND, "passed": False, "smoke_submitted": False,
            "reason": "length_preflight_failed", "length_preflight": length,
            "authorization": authorization, "created_utc": _now()})
        raise ValueError(f"96-window length precheck failed for {len(over)} window(s); nothing submitted")
    selected = select_windows(diagnostics, requested)
    by_id = {row["window_id"]: row for row in cohort}
    subset = [by_id[wid] for wid in selected]
    write_jsonl(output / "smoke_inputs.jsonl", subset)
    write_jsonl(output / "smoke_gold.jsonl", [references[wid] for wid in selected])
    records = run(subset, backend, prompt, config, output / "generation")
    from .reporting import report as evaluate_report
    evaluation_mode = "smoke" if target_model else "offline"
    evaluate_report(output / "generation", output / "smoke_inputs.jsonl", output / "smoke_gold.jsonl",
                    output / "evaluation", evaluation_mode)
    rows = {row["window_id"]: row for row in read_jsonl(output / "evaluation" / "per_window_evaluation.jsonl")}
    summary = []
    for record in records:
        window = record["window_id"]
        summary.append({"window_id": window, "annotation_item": references[window]["annotation_item"],
                        "terminal_status": record["terminal_status"],
                        "schema_ok": record["profile"] is not None,
                        "evaluated": window in rows, "failure": record["failure"],
                        "canonical_attempt": record["canonical_attempt"],
                        "attempt_count": record["attempt_count"]})
    closed = (len(records) == len(selected) and all(row["evaluated"] for row in summary)
              and all((output / "evaluation" / name).exists() for name in
                      ("metrics.json", "report.md", "per_window_evaluation.jsonl",
                       "warnings.jsonl", "run_manifest.json")))
    schema_ok = all(row["schema_ok"] for row in summary)
    report = {"ticket": "18", "kind": KIND, "passed": bool(closed and schema_ok),
              "loop_closed": bool(closed), "schema_valid_windows": sum(row["schema_ok"] for row in summary),
              "smoke_submitted": True, "windows": selected, "records": summary,
              "evaluation_mode": evaluation_mode,
              "authorization": authorization, "target_model": target_model,
              "prompt_path": str(Path(prompt_path).resolve()), "prompt_text": prompt,
              "inputs_path": str(Path(inputs_path).resolve()),
              "gold_path": str(Path(gold_path).resolve()),
              "synthetic_pass_path": str(Path(synthetic_pass).resolve()),
              "runtime_settings": runtime_settings(config),
              "length_preflight": length, "config": config,
              "environment": read_json(output / ENVIRONMENT),
              "smoke_dir": str(output.resolve()), "generation_run": str((output / "generation").resolve()),
              "evaluation_dir": str((output / "evaluation").resolve()),
              "created_utc": _now(),
              "note": "Gold agreement is not a smoke criterion; smoke results stay out of formal results."}
    write_json(output / REPORT, report)
    atomic_text(output / "report.md", _markdown(report))
    if report["passed"]:
        write_json(output / RECEIPT, receipt(report))
    history = Path(history_path) if history_path else Path(output_dir).parent / HISTORY
    append_jsonl(history, {key: report[key] for key in (
        "ticket", "passed", "loop_closed", "schema_valid_windows", "windows", "authorization",
        "target_model", "smoke_dir", "generation_run", "created_utc")})
    return report


def verify_smoke(output_dir):
    """Re-derive the smoke verdict from the persisted artifacts."""
    output = Path(output_dir)
    marker = read_json(output / MARKER)
    if marker.get("kind") != KIND:
        raise ValueError("Not a smoke directory")
    report = read_json(output / REPORT)
    if not report.get("smoke_submitted"):
        raise ValueError("Smoke was blocked before submission; nothing to verify")
    if report.get("prompt_text") != (output / PROMPT_SNAPSHOT).read_bytes().decode("utf-8"):
        raise ValueError("Archived prompt does not match the recorded prompt")
    frozen = read_json(output / "generation" / "frozen_run.json")
    if frozen.get("prompt_text") != (output / PROMPT_SNAPSHOT).read_bytes().decode("utf-8"):
        raise ValueError("Generation prompt differs from the archived prompt")
    if (frozen.get("identity") or {}).get("stage") != "smoke":
        raise ValueError("Generation snapshot is not a smoke stage")
    records = unique_index(read_jsonl(output / "generation" / "run_records.jsonl"),
                           "window_id", "run records")
    if sorted(records) != sorted(report["windows"]):
        raise ValueError("Run records do not match the recorded smoke windows")
    rows = unique_index(read_jsonl(output / "evaluation" / "per_window_evaluation.jsonl"),
                        "window_id", "per-window evaluation")
    if sorted(rows) != sorted(report["windows"]):
        raise ValueError("Per-window evaluation does not cover the smoke windows")
    length = read_json(output / LENGTH_PREFLIGHT)
    if len(length) != 96 or not all(row["fits"] for row in length):
        raise ValueError("Archived 96-window length precheck is incomplete or failing")
    present = (output / RECEIPT).exists()
    if present != report["passed"]:
        raise ValueError("Smoke receipt presence does not match the verdict")
    if present:
        verify_smoke_receipt(read_json(output / RECEIPT), output / PROMPT_SNAPSHOT,
                             require_target_model=False)
    return report
