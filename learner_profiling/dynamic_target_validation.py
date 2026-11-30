"""Ticket 33: target-model synthetic validation and dynamic smoke receipts for v4.

Runs the adjudicated dynamic synthetic suite through the real checkpoint, scores
with the Ticket 28 oracle, and only writes a dynamic_synthetic_receipt when every
case passes structurally and educationally. Old v3/v6/v8 receipts cannot unlock
this contract (see dynamic_offline.check_receipt).

Smoke is a separate W1→P1→W2 chain on real sequences via dynamic_runner; this
module only mints the smoke receipt after a structure/runtime pass.
"""
import datetime
from pathlib import Path

from .backends import VLLMBackend, validate_runtime_config
from .dynamic_contracts import SCHEMA_DIR, CONTRACTS, decoding_schema
from .dynamic_evaluation import classify
from .dynamic_offline import CONTRACT_FAMILY, check_receipt
from .dynamic_runner import generation_material
from .v4_profile_walker import (GENERATION_DTO_VERSION, HANDLE_ENCODING_VERSION,
                                attach_compiled_profile, config_dto_version,
                                judgment_decoding_schema)
from .dynamic_synthetic import (CASES, PROMPT, check_adjudication, evaluate_cases, prompt_texts,
                                snapshot_prompt, suite_summary)
from .io import (ROOT, append_jsonl, atomic_text, encode, new_output, read_json,
                 read_jsonl, write_json, write_jsonl)
from .synthetic import runtime_settings

MARKER = "DYNAMIC_SYNTHETIC_VALIDATION.json"
REPORT = "synthetic_validation.json"
RECEIPT = "synthetic_pass.json"
PROMPT_SNAPSHOT = "prompt_snapshot.md"
FIXTURES_SNAPSHOT = "fixtures_snapshot.jsonl"
HISTORY = "synthetic_history.jsonl"
KIND = "dynamic_synthetic_validation"
RECEIPT_KIND = "dynamic_synthetic_receipt"
SMOKE_RECEIPT_KIND = "dynamic_smoke_receipt"
SMOKE_MARKER = "DYNAMIC_SMOKE.json"
SMOKE_REPORT = "smoke_validation.json"
SMOKE_RECEIPT = "smoke_pass.json"


def _now():
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def guided_projection_record(drop_keywords, compile_known_fields=False, dto_version=GENERATION_DTO_VERSION):
    """Spec §9.2: record the original schema and the decoding projection for v4 output."""
    original_path = SCHEMA_DIR / CONTRACTS["output"]
    original = read_json(original_path)
    canonical_projection = decoding_schema("output", drop_keywords)
    projected = (judgment_decoding_schema(drop_keywords, dto_version) if compile_known_fields
                 else canonical_projection)
    return {
        "contract": "output",
        "schema_path": original_path.relative_to(ROOT).as_posix(),
        "drop_keywords": list(drop_keywords),
        "generation_schema": dto_version if compile_known_fields else "learner_profile_v4",
        "handle_encoding_version": HANDLE_ENCODING_VERSION if compile_known_fields else None,
        "uniqueItems_in_original": "uniqueItems" in encode(original),
        "uniqueItems_in_projected": "uniqueItems" in encode(projected),
        "note": "Final validation always uses the unmodified v4 schema; projection is decoding-only.",
    }


def load_suite(fixtures_path=CASES):
    cases = read_jsonl(fixtures_path)
    if not cases:
        raise ValueError("Dynamic synthetic suite is empty")
    faults = check_adjudication(cases)
    if faults:
        raise ValueError(f"Synthetic suite adjudication is not intact: {faults[:3]}")
    pending = [c["case_id"] for c in cases if c["adjudication"]["status"] != "human_adjudicated"]
    if pending:
        raise ValueError(f"Synthetic suite still pending adjudication: {pending[:5]}")
    return cases


def _timepoints(cases):
    rows = []
    for case in cases:
        for point in case["timepoints"]:
            rows.append({
                "case_id": case["case_id"],
                "condition_id": case["condition_id"],
                "annotation_item": point["request"]["annotation_item"],
                "update_index": point["update_index"],
                "update_mode": point["update_mode"],
                "request": point["request"],
            })
    return rows


def run_synthetic(config, prompt_path, output_dir, revision, authorization,
                  fixtures_path=CASES, history_path=None, backend=None):
    """Authorized target-model run of the full dynamic synthetic suite."""
    prompt_path = Path(prompt_path or PROMPT)
    fixtures_path = Path(fixtures_path)
    output = new_output(Path(output_dir))
    cases = load_suite(fixtures_path)
    drop = list(config.get("decoding_schema_drop_keywords") or [])
    projection = guided_projection_record(drop, bool(config.get("compile_known_fields")),
                                          config_dto_version(config))
    validate_runtime_config(config)
    if backend is None:
        backend = VLLMBackend(config, decoding_schema("output", drop))
    target_model = isinstance(backend, VLLMBackend)
    identity = {
        "backend": type(backend).__name__,
        "target_model": target_model,
        "model": config.get("model"),
        "revision": config.get("revision"),
        "vllm_version": config.get("vllm_version"),
        "guided_backend": config.get("guided_backend"),
    }
    write_json(output / MARKER, {
        "kind": KIND, "ticket": "33", "contract_family": CONTRACT_FAMILY,
        "not_a_formal_result": True, "revision": revision,
        "authorization": authorization, "created_utc": _now(),
        "message": "Dynamic synthetic validation artifacts; formal results live elsewhere.",
    })
    snapshot_prompt(prompt_path, output / PROMPT_SNAPSHOT)
    atomic_text(output / FIXTURES_SNAPSHOT, fixtures_path.read_bytes().decode("utf-8"))
    write_json(output / "guided_decoding_projection.json", projection)
    write_json(output / "runtime_config.json", config)

    points = _timepoints(cases)
    message_lists, window_ids, meta, contexts = [], [], [], []
    for row in points:
        material = generation_material(
            row["request"], prompt_path,
            compile_known_fields=bool(config.get("compile_known_fields")),
            dto_version=config_dto_version(config))
        message_lists.append(material["messages"])
        contexts.append(material["generation_context"])
        window_ids.append(row["annotation_item"])
        meta.append(row)

    # Length precheck for every synthetic request (no truncation).
    length_rows = []
    for msgs, row in zip(message_lists, meta):
        n = backend.count_tokens(msgs)
        fits = n + config["max_tokens"] <= config["max_model_len"]
        length_rows.append({
            "annotation_item": row["annotation_item"], "case_id": row["case_id"],
            "input_tokens": n, "max_tokens": config["max_tokens"],
            "max_model_len": config["max_model_len"], "fits": fits,
        })
        if not fits:
            raise ValueError(
                f"{row['annotation_item']}: synthetic request length {n}+{config['max_tokens']} "
                f"exceeds max_model_len {config['max_model_len']}; no truncation allowed")
    write_jsonl(output / "length_report.jsonl", length_rows)

    batch_size = int(config.get("batch_size") or 1)
    outcomes = []
    for start in range(0, len(message_lists), batch_size):
        chunk_m = message_lists[start:start + batch_size]
        chunk_w = window_ids[start:start + batch_size]
        outcomes.extend(backend.generate_many(chunk_m, chunk_w, config))

    profiles = {}
    generation_rows = []
    for row, context, outcome in zip(meta, contexts, outcomes):
        failure = outcome.get("failure")
        response = outcome.get("response")
        if response is not None and context is not None:
            response = attach_compiled_profile(response, row["request"], context)
        answer = None if response is None else response.get("text")
        if response is not None and response.get("walker_error"):
            error = response["walker_error"]
            # Same record contract as dynamic_runner.envelope: code/message on top, full error in details.
            classified = {"terminal_status": "schema_failure", "profile": None,
                          "failure": {"code": str(error.get("code") or "generation_dto_schema_failure"),
                                      "message": str(error.get("message") or "Generation DTO rejected"),
                                      "details": [error]}}
        else:
            classified = classify(answer, failure, catalogue=row["request"].get("concept_catalogue"))
        item = row["annotation_item"]
        profiles[item] = classified["profile"]
        record = {
            "case_id": row["case_id"],
            "annotation_item": item,
            "condition_id": row["condition_id"],
            "update_index": row["update_index"],
            "update_mode": row["update_mode"],
            "terminal_status": classified["terminal_status"],
            "profile": classified["profile"],
            "failure": classified["failure"],
            "raw_output": None if response is None else response.get("raw_text"),
            "reasoning_text": None if response is None else response.get("reasoning"),
            "answer_channel_text": answer,
            "finish_reason": None if response is None else response.get("finish_reason"),
            "judgments_text": None if response is None else response.get("judgments_text"),
            "assembled": False if response is None else bool(response.get("assembled")),
            "walker_error": None if response is None else response.get("walker_error"),
            "input_tokens": next(r["input_tokens"] for r in length_rows if r["annotation_item"] == item),
        }
        generation_rows.append(record)
        write_json(output / "slots" / f"{item}.json", record)
    write_jsonl(output / "generation_records.jsonl", generation_rows)

    evaluation = evaluate_cases(cases, profiles)
    write_json(output / "case_results.json", evaluation)

    prompt_files_text = prompt_texts(prompt_path)
    runtime = runtime_settings(config)
    report = {
        "kind": KIND,
        "ticket": "33",
        "contract_family": CONTRACT_FAMILY,
        "revision": revision,
        "authorization": authorization,
        "passed": bool(evaluation["passed"]) and target_model,
        "cases": evaluation["cases"],
        "passed_cases": evaluation["passed_cases"],
        "failed_cases": evaluation["failed_cases"],
        "structurally_legal": evaluation["structurally_legal"],
        "educationally_correct": evaluation["educationally_correct"],
        "timepoints": len(points),
        "target_model": target_model,
        "simulated": not target_model,
        "prompt_path": prompt_path.relative_to(ROOT).as_posix() if prompt_path.is_relative_to(ROOT) else str(prompt_path),
        "prompt_files": prompt_files_text,
        "fixtures_path": fixtures_path.relative_to(ROOT).as_posix() if fixtures_path.is_relative_to(ROOT) else str(fixtures_path),
        "runtime_settings": runtime,
        "guided_decoding": projection,
        "suite": suite_summary(cases),
        "identity": identity,
        "validation_dir": str(output.resolve()),
        "created_utc": _now(),
        "note": ("Target-model development contract test for the dynamic v4 suite; "
                 "not a formal cohort validation and not evidence against the human gold."),
    }
    # Structural/educational breakdown is always written; receipt only on full pass.
    write_json(output / REPORT, {**report, "results": evaluation["results"]})
    history = Path(history_path) if history_path else output.parent / HISTORY
    append_jsonl(history, {
        "created_utc": report["created_utc"], "revision": revision,
        "passed": report["passed"], "passed_cases": report["passed_cases"],
        "failed_cases": report["failed_cases"], "prompt_path": report["prompt_path"],
        "validation_dir": str(output.resolve()), "authorization": authorization,
    })

    if evaluation["passed"] and target_model:
        receipt = {
            "kind": RECEIPT_KIND,
            "ticket": "33",
            "contract_family": CONTRACT_FAMILY,
            "passed": True,
            "simulated": False,
            "target_model": True,
            "revision": revision,
            "authorization": authorization,
            "prompt_path": report["prompt_path"],
            "prompt_files": prompt_files_text,
            "fixtures_path": report["fixtures_path"],
            "runtime_settings": runtime,
            "guided_decoding": projection,
            "cases": report["cases"],
            "passed_cases": report["passed_cases"],
            "timepoints": report["timepoints"],
            "validation_dir": report["validation_dir"],
            "created_utc": report["created_utc"],
            "note": report["note"],
        }
        check_receipt(receipt, prompt_path)
        write_json(output / RECEIPT, receipt)
        report["receipt_path"] = str((output / RECEIPT).resolve())
    else:
        report["receipt_path"] = None
        report["passed"] = False
    write_json(output / REPORT, {**report, "results": evaluation["results"]})
    return report


def verify_synthetic(output_dir):
    output = Path(output_dir)
    report = read_json(output / REPORT)
    receipt_path = output / RECEIPT
    if report.get("passed") is True:
        if not receipt_path.is_file():
            raise ValueError("Passing report without synthetic_pass.json")
        check_receipt(read_json(receipt_path), output / PROMPT_SNAPSHOT)
    return report


def write_smoke_receipt(run_dir, config, prompt_path, authorization, sequences,
                        synthetic_pass, history_path=None):
    """Mint a dynamic smoke receipt after a real-sequence W1→P1→W2 chain.

    Structure/runtime success is required; gold agreement is not.
    """
    run_dir = Path(run_dir)
    prompt_path = Path(prompt_path or PROMPT)
    completion = read_json(run_dir / "completion.json")
    records = read_jsonl(run_dir / "run_records.jsonl")
    length_report = read_jsonl(run_dir / "length_report.jsonl") if (run_dir / "length_report.jsonl").is_file() else []
    synthetic = read_json(synthetic_pass)
    check_receipt(synthetic, prompt_path)
    if synthetic.get("runtime_settings") != runtime_settings(config):
        raise ValueError("Smoke runtime configuration differs from the synthetic validation configuration")

    wanted = set(sequences)
    scoped = [r for r in records if r.get("sequence_id") in wanted]
    if not scoped:
        raise ValueError("Smoke run contains none of the requested sequences")
    # Every sequence must show both update indices under at least dynamic_llm.
    by_seq = {}
    for row in scoped:
        by_seq.setdefault(row["sequence_id"], set()).add(row.get("update_index"))
    missing = sorted(s for s in wanted if by_seq.get(s) != {1, 2})
    if missing:
        raise ValueError(f"Smoke sequences missing a full W1→W2 chain: {missing}")

    failures = [r for r in scoped if r.get("terminal_status") != "success"]
    length_ok = all(row.get("fits_context") is True for row in length_report
                    if row.get("sequence_id") in wanted)
    # budget_underestimated is allowed only if the slot still failed as runtime; for pass we need fits.
    structure_pass = not failures and length_ok and completion.get("complete") is True
    drop = list(config.get("decoding_schema_drop_keywords") or [])
    projection = guided_projection_record(drop, bool(config.get("compile_known_fields")),
                                          config_dto_version(config))
    report = {
        "kind": "dynamic_smoke_validation",
        "ticket": "33",
        "contract_family": CONTRACT_FAMILY,
        "authorization": authorization,
        "passed": bool(structure_pass),
        "loop_closed": bool(structure_pass),
        "gold_agreement_required": False,
        "sequences": sorted(wanted),
        "slots": len(scoped),
        "success_slots": sum(1 for r in scoped if r["terminal_status"] == "success"),
        "terminal_status": {
            status: sum(r.get("terminal_status") == status for r in scoped)
            for status in sorted({r.get("terminal_status") for r in scoped})
        },
        "length_preflight_ok": length_ok,
        "length_rows": [row for row in length_report if row.get("sequence_id") in wanted],
        "target_model": True,
        "simulated": False,
        "prompt_files": prompt_texts(prompt_path),
        "runtime_settings": runtime_settings(config),
        "synthetic_pass_path": str(Path(synthetic_pass).resolve()),
        "run_dir": str(run_dir.resolve()),
        "completion": completion,
        "guided_decoding": projection,
        "created_utc": _now(),
        "note": ("Dynamic smoke checks structure, sequencing and request lengths on real "
                 "history. Gold agreement is not a smoke criterion."),
    }
    write_json(run_dir / SMOKE_MARKER, {
        "kind": "dynamic_smoke", "ticket": "33", "contract_family": CONTRACT_FAMILY,
        "not_a_formal_result": True, "created_utc": _now(),
    })
    write_json(run_dir / SMOKE_REPORT, report)
    if not structure_pass:
        report["receipt_path"] = None
        return report
    receipt = {
        "kind": SMOKE_RECEIPT_KIND,
        "ticket": "33",
        "contract_family": CONTRACT_FAMILY,
        "passed": True,
        "simulated": False,
        "target_model": True,
        "authorization": authorization,
        "prompt_files": report["prompt_files"],
        "runtime_settings": report["runtime_settings"],
        "synthetic_pass_path": report["synthetic_pass_path"],
        "sequences": report["sequences"],
        "slots": report["slots"],
        "success_slots": report["success_slots"],
        "run_dir": report["run_dir"],
        "guided_decoding": projection,
        "created_utc": report["created_utc"],
        "note": report["note"],
    }
    check_receipt(receipt, prompt_path)
    write_json(run_dir / SMOKE_RECEIPT, receipt)
    report["receipt_path"] = str((run_dir / SMOKE_RECEIPT).resolve())
    write_json(run_dir / SMOKE_REPORT, report)
    if history_path:
        append_jsonl(Path(history_path), {
            "created_utc": report["created_utc"], "passed": True,
            "sequences": report["sequences"], "run_dir": report["run_dir"],
            "authorization": authorization,
        })
    return report
