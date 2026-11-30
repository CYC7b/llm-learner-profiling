"""Ticket 17: authorized target-model synthetic validation and prompt freeze.

Runs the whole frozen synthetic fixture set through one backend, records each
case's raw response, structural validity, contract legality and expected-label
hit, and only writes a freeze receipt when every case passes. Expected labels
come from the frozen fixtures; nothing here reads gold, real windows or
per-window human rationales, and a failing run keeps its artifacts.
"""
import datetime
from copy import deepcopy
import re
from pathlib import Path

from .assets import FIXTURES
from .evaluation import FIELDS, classify, semantics
from .io import (ROOT, append_jsonl, atomic_text, encode, new_output, read_json,
                 read_jsonl, unique_index, write_json, write_jsonl)
from .engagement_policy import validate_case_expectation
from .runner import generation_identity, run

MANIFEST = ROOT / "prompts/MANIFEST.json"
MARKER = "SYNTHETIC_VALIDATION.json"
REPORT = "synthetic_validation.json"
RECEIPT = "synthetic_pass.json"
PROMPT_SNAPSHOT = "prompt_snapshot.md"
FIXTURES_SNAPSHOT = "fixtures_snapshot.jsonl"
HISTORY = "synthetic_history.jsonl"
KIND = "synthetic_validation"
RECEIPT_KIND = "synthetic_validation_receipt"
LEAKAGE = re.compile(r"HR0\d{2}|annotation_item|set_role")
RUNTIME_KEYS = ("model_family", "model", "revision", "tokenizer", "tokenizer_revision",
                "chat_template", "vllm_version", "cuda_version", "torch_version",
                "guided_backend", "quantization", "dtype", "tensor_parallel_size", "temperature",
                "top_p", "seed", "max_tokens", "max_model_len", "batch_size",
                # Reasoning channel, engine and decoding-projection settings change what the
                # model may emit, so a freeze receipt must not survive a change to any of them.
                "reasoning_parser", "reasoning_delimiter", "chat_template_kwargs", "engine_options",
                "decoding_schema_drop_keywords", "thinking_token_budget",
                "compile_known_fields", "generation_dto_version",
                # The declared checkpoint identity is part of generation semantics: a second
                # target model must not inherit the first model's freeze receipt.
                "model_identity",
                "model_profile", "reasoning_output_mode", "reasoning_start_str", "reasoning_end_str",
                "skip_special_tokens", "reasoning_parser_plugin",
                "hf_config_path", "gguf_plugin_version", "unified_runtime",
                "handle_encoding_version",
                "course_titles", "stage1_input_protocol_version", "mode_specific_kw_constraints",
                "profiling_execution", "evidence_encoding", "w1_prefix_reuse", "require_evidence_refs",
                "workload", "arms", "rq3_execution")


def _now():
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def runtime_settings(config):
    """Generation-semantics subset only; stage, authorization and revision labels are excluded.

    Recorded and compared as plain settings, so a mismatch names the setting that changed.
    """
    payload = {key: deepcopy(config[key]) for key in RUNTIME_KEYS if key in config}
    if config.get("compile_known_fields"):
        from .v4_profile_walker import HANDLE_ENCODING_VERSION, config_dto_version
        payload.setdefault("generation_dto_version", config_dto_version(config))
        payload.setdefault("handle_encoding_version", HANDLE_ENCODING_VERSION)
    return payload


def _relative_key(path):
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.name


def check_fixtures_frozen(fixtures_path=FIXTURES, manifest_path=MANIFEST):
    """The fixture set must be a registered asset of this stage, never tuned to the model."""
    assets = read_json(manifest_path).get("assets") or []
    key = _relative_key(fixtures_path)
    if key not in assets:
        raise ValueError(f"{key} is not a frozen synthetic fixture asset")


def load_cases(fixtures_path=FIXTURES):
    """Read the whole fixture set; subsets cannot be validated or frozen."""
    cases = read_jsonl(fixtures_path)
    if not cases:
        raise ValueError("Synthetic fixture set is empty")
    raise RuntimeError("The v3 contract family was removed after the v4 migration")


def check_expectations(cases):
    """Expected labels follow the §5.1–§5.3 rules; they are never edited to fit the model."""
    mismatched = sorted(case["case_id"] for case in cases
                        if not validate_case_expectation(case))
    if mismatched:
        raise ValueError("Expected labels do not match the offline rule oracle: " + ",".join(mismatched))


def check_prompt(prompt):
    if not prompt.strip():
        raise ValueError("Prompt is empty")
    if LEAKAGE.search(prompt):
        raise ValueError("Prompt must not contain gold answers, HR IDs or set roles")


def verify_case(case, record):
    """Re-derive one case's verdict from its persisted response. Never repairs output."""
    classified = classify(record["raw_output"], record["failure"]
                          if record["terminal_status"] == "runtime_failure" else None)
    if (classified["terminal_status"] != record["terminal_status"]
            or classified["profile"] != record["profile"]):
        raise ValueError(f"{case['case_id']}: run record inconsistent with the persisted response")
    profile = classified["profile"]
    structural_ok = classified["terminal_status"] == "success" and profile is not None
    checked = semantics(profile, case["input"]) if structural_ok else {
        "global_ok": False, "global_reasons": [],
        "semantic_ok": {field: None for field in FIELDS},
        "semantic_reasons": {field: [] for field in FIELDS}, "warnings": []}
    legal = {field: checked["global_ok"] and checked["semantic_ok"][field] is True for field in FIELDS}
    predicted = {"engagement": None, "mastery": None, "knowledge_weakness": None,
                 "labels": None, "items": None}
    if structural_ok:
        items = profile["knowledge_weakness"]["weaknesses"]
        predicted = {"engagement": profile["engagement"]["level"],
                     "mastery": profile["mastery"]["level"],
                     "knowledge_weakness": profile["knowledge_weakness"]["status"],
                     "labels": sorted(item["label_id"] for item in items),
                     "items": sorted(({key: item[key] for key in ("label_id", "label_text", "label_source")}
                                      for item in items), key=lambda item: item["label_id"])}
    expected = case["expected"]
    hits = {field: bool(legal[field] and predicted[field] == expected[field]) for field in FIELDS}
    if case.get("engagement_policy_version"):
        if not validate_case_expectation(case):
            raise ValueError("Invalid revised engagement fixture contract")
        hits["engagement"] = bool(legal["engagement"] and predicted["engagement"] in case["admissible_engagement_levels"])
    hits["labels"] = bool(legal["knowledge_weakness"] and predicted["labels"] == sorted(expected["labels"]))
    items = case.get("expected_items")
    if items is not None:
        hits["item_copy"] = bool(legal["knowledge_weakness"] and predicted["items"] ==
                                 sorted(items, key=lambda item: item["label_id"]))
    contract_ok = structural_ok and checked["global_ok"] and all(legal.values())
    return {"case_id": case["case_id"], "window_id": record["window_id"],
            "terminal_status": classified["terminal_status"], "structural_ok": structural_ok,
            "global_ok": checked["global_ok"], "global_reasons": checked["global_reasons"],
            "semantic_ok": checked["semantic_ok"], "semantic_reasons": checked["semantic_reasons"],
            "contract_ok": contract_ok, "expected": expected, "expected_items": items,
            **({"engagement_check": "admissible_contract_levels",
                "admissible_engagement_levels": case["admissible_engagement_levels"]}
               if case.get("engagement_policy_version") else {}),
            "predicted": predicted, "hits": hits, "passed": contract_ok and all(hits.values()),
            "warnings": checked["warnings"], "failure": classified["failure"],
            "raw_output": record["raw_output"], "canonical_attempt": record["canonical_attempt"],
            "attempt_count": record["attempt_count"]}


def verify(cases, records):
    """Every fixture case needs exactly one record; missing or unknown IDs abort."""
    index = unique_index(records, "window_id", "run records")
    ids = [case["case_id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("synthetic pairing: duplicate case_id")
    missing = sorted(set(ids) - set(index))
    unknown = sorted(set(index) - set(ids))
    if missing or unknown:
        errors = (["missing " + ",".join(missing)] if missing else []) + \
                 (["unknown " + ",".join(unknown)] if unknown else [])
        raise ValueError("synthetic pairing: " + "; ".join(errors))
    results = [verify_case(case, index[case["case_id"]]) for case in cases]
    failed = [row["case_id"] for row in results if not row["passed"]]
    return {"cases": len(results), "passed_cases": len(results) - len(failed),
            "failed_cases": failed, "passed": not failed,
            "warnings": sum(len(row["warnings"]) for row in results), "results": results}


def receipt(report):
    """Written only for an all-pass run; a stub backend can never unlock later stages."""
    return {"kind": RECEIPT_KIND, "ticket": "17", "passed": True,
            "revision": report["revision"], "authorization": report["authorization"],
            "prompt_path": report["prompt_path"], "prompt_text": report["prompt_text"],
            "fixtures_path": report["fixtures_path"], "runtime_settings": report["runtime_settings"],
            "cases": report["cases"],
            "passed_cases": report["passed_cases"], "target_model": report["target_model"],
            "simulated": not report["target_model"], "backend": report["identity"]["backend"],
            "generation_run": report["generation_run"], "validation_dir": report["validation_dir"],
            "created_utc": report["created_utc"],
            "note": "Development contract test for the target model; not a 96-window validation gate."}


def verify_receipt(receipt_doc, prompt_path, fixtures_path=FIXTURES, require_target_model=True, config=None):
    """Gate later stages on a matching, passing, target-model freeze receipt."""
    if receipt_doc.get("kind") != RECEIPT_KIND or receipt_doc.get("passed") is not True:
        raise ValueError("Synthetic validation has not passed; the prompt is not frozen")
    if require_target_model and receipt_doc.get("simulated") is not False:
        raise ValueError("Only a target-model synthetic validation can freeze the prompt")
    if receipt_doc.get("prompt_text") != Path(prompt_path).read_bytes().decode("utf-8"):
        raise ValueError("Synthetic validation receipt does not match prompt")
    if config is not None and receipt_doc.get("runtime_settings") != runtime_settings(config):
        raise ValueError("Runtime configuration differs from the frozen synthetic validation configuration")
    return receipt_doc


def _markdown(report, results):
    revised = any(row.get("engagement_check") == "admissible_contract_levels" for row in results)
    passed_message = ("全部合成案例满足结构、契约及声明的标签约束；prompt 与运行配置已冻结。"
                      if revised else "全部合成案例结构合法、契约合法且命中预期标签；prompt 与运行配置已冻结。")
    lines = ["# Ticket 17 target-model synthetic validation", "",
             f"Revision: **{report['revision']}**; target model backend: **{report['target_model']}**; "
             f"authorization: {report['authorization']}", "",
             passed_message
             if report["passed"] else "未全部通过：prompt 未冻结，失败产物与原始响应保留。", ""]
    if revised:
        lines += ["Engagement v2：硬性分支检验唯一等级；裁量案例检验预先声明的可接受等级集合。"
                  "集合命中不等于金标 exact accuracy，也不代表 rationale 已经人工质量审计。", ""]
    if not report["target_model"]:
        lines += ["非目标模型后端（开发用桩），不能冻结 prompt，也不得计入 Ticket 17 验收。", ""]
    lines += ["验证数据仅为合成案例，不含真实窗口、金标或人工 rationale；本开发门槛不是 96 窗验证门槛。", "",
              f"Cases: {report['cases']}; passed: {report['passed_cases']}; "
              f"failed: {len(report['failed_cases'])}; warnings: {report['warnings']}.", "",
              "| Case | Terminal status | Structural | Contract | Engagement | Mastery | KW status | Labels | Item copy | Passed |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for row in results:
        hits = row["hits"]
        lines.append("| " + " | ".join([
            row["case_id"], row["terminal_status"], str(row["structural_ok"]), str(row["contract_ok"]),
            str(hits["engagement"]), str(hits["mastery"]), str(hits["knowledge_weakness"]),
            str(hits["labels"]), "n/a" if "item_copy" not in hits else str(hits["item_copy"]),
            str(row["passed"])]) + " |")
    failures = [row for row in results if not row["passed"]]
    if failures:
        lines += ["", "## Failed cases", ""]
        for row in failures:
            reasons = [f"{field}:{','.join(codes)}" for field, codes in row["semantic_reasons"].items() if codes]
            lines += [f"### {row['case_id']}", "",
                      f"- terminal status: {row['terminal_status']}; failure: {encode(row['failure'])}",
                      f"- expected: {encode(row['expected'])}",
                      f"- engagement constraint: {encode(row.get('admissible_engagement_levels'))}",
                      f"- predicted: {encode(row['predicted'])}",
                      f"- global reasons: {','.join(row['global_reasons']) or 'none'}",
                      f"- semantic reasons: {'; '.join(reasons) or 'none'}", ""]
    if report["passed"]:
        lines += ["", "- freeze receipt: synthetic_pass.json"]
    else:
        lines += ["", "- freeze receipt: not written; prompt 未冻结，需仅依据合成案例修订 prompt 表达后重跑整套夹具。"]
    return "\n".join(lines) + "\n"


def _history_conflict(history_path, revision, prompt):
    path = Path(history_path)
    if not path.exists():
        return
    for entry in read_jsonl(path):
        if entry.get("revision") != revision:
            continue
        snapshot = Path(entry.get("validation_dir") or "") / PROMPT_SNAPSHOT
        if not snapshot.is_file() or snapshot.read_bytes().decode("utf-8") != prompt:
            raise ValueError(f"Revision label {revision} is already recorded for a different prompt")


def run_synthetic(config, prompt_path, output_dir, revision, authorization, backend=None,
                  fixtures_path=FIXTURES, manifest_path=MANIFEST, history_path=None):
    """Run the whole fixture set once, then freeze only on an all-pass verdict."""
    if not isinstance(authorization, str) or not authorization.strip():
        raise ValueError("Ticket 17 requires a recorded DICC authorization covering target-model synthetic validation")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("Each synthetic validation needs a traceable prompt revision label")
    check_fixtures_frozen(fixtures_path, manifest_path)
    cases = load_cases(fixtures_path)
    check_expectations(cases)
    prompt = Path(prompt_path).read_bytes().decode("utf-8")
    check_prompt(prompt)
    history = Path(history_path) if history_path else Path(output_dir).parent / HISTORY
    _history_conflict(history, revision, prompt)
    config = dict(config, stage="synthetic", authorization=authorization, synthetic_revision=revision)
    from .backends import VLLMBackend
    if backend is None:
        backend = VLLMBackend(config)
    target_model = isinstance(backend, VLLMBackend)
    if not target_model:
        config = dict(config, backend="simulated")
    identity = dict(generation_identity(config), backend=type(backend).__name__, target_model=target_model)
    output = new_output(output_dir)
    write_json(output / MARKER, {
        "kind": KIND, "ticket": "17", "not_a_formal_result": True, "revision": revision,
        "authorization": authorization, "target_model": target_model, "identity": identity,
        "message": "Synthetic contract validation artifacts. Not a smoke run and not a formal Phase 2 result."})
    atomic_text(output / PROMPT_SNAPSHOT, prompt)
    atomic_text(output / FIXTURES_SNAPSHOT, Path(fixtures_path).read_bytes().decode("utf-8"))
    records = run([case["input"] for case in cases], backend, prompt, config, output / "generation")
    summary = verify(cases, records)
    write_jsonl(output / "cases.jsonl", summary["results"])
    report = {"ticket": "17", "kind": KIND, "revision": revision, "authorization": authorization,
              "target_model": target_model, "identity": identity, "passed": summary["passed"],
              "prompt_frozen": summary["passed"], "cases": summary["cases"],
              "passed_cases": summary["passed_cases"], "failed_cases": summary["failed_cases"],
              "warnings": summary["warnings"], "case_ids": [case["case_id"] for case in cases],
              "prompt_path": str(Path(prompt_path).resolve()), "prompt_text": prompt,
              "fixtures_path": str(Path(fixtures_path).resolve()), "runtime_settings": runtime_settings(config),
              "config": config,
              "validation_dir": str(output.resolve()),
              "generation_run": str((output / "generation").resolve()),
              "created_utc": _now(),
              "note": "Development contract test for the target model; not a 96-window validation gate."}
    write_json(output / REPORT, report)
    atomic_text(output / "report.md", _markdown(report, summary["results"]))
    if summary["passed"]:
        write_json(output / RECEIPT, receipt(report))
    append_jsonl(history, {key: report[key] for key in (
        "ticket", "revision", "authorization", "target_model", "passed", "prompt_frozen", "cases",
        "passed_cases", "failed_cases", "warnings", "prompt_path", "validation_dir", "generation_run", "created_utc")})
    return report


def verify_synthetic(output_dir):
    """Re-derive the recorded verdict from the persisted artifacts."""
    output = Path(output_dir)
    marker = read_json(output / MARKER)
    if marker.get("kind") != KIND:
        raise ValueError("Not a synthetic validation directory")
    report = read_json(output / REPORT)
    prompt = output / PROMPT_SNAPSHOT
    fixtures = output / FIXTURES_SNAPSHOT
    if report.get("prompt_text") != prompt.read_bytes().decode("utf-8"):
        raise ValueError("Archived prompt does not match the recorded prompt")
    frozen = read_json(output / "generation" / "frozen_run.json")
    if frozen.get("prompt_text") != prompt.read_bytes().decode("utf-8"):
        raise ValueError("Generation prompt differs from the archived prompt")
    cases = load_cases(fixtures)
    check_expectations(cases)
    summary = verify(cases, read_jsonl(output / "generation" / "run_records.jsonl"))
    if summary["results"] != read_jsonl(output / "cases.jsonl"):
        raise ValueError("Recorded per-case results do not match the persisted responses")
    if (summary["passed"], summary["failed_cases"], summary["cases"]) != (
            report["passed"], report["failed_cases"], report["cases"]):
        raise ValueError("Recorded verdict does not match the persisted responses")
    present = (output / RECEIPT).exists()
    if present != summary["passed"]:
        raise ValueError("Freeze receipt presence does not match the verdict")
    if present:
        verify_receipt(read_json(output / RECEIPT), prompt, fixtures, require_target_model=False)
    return report
