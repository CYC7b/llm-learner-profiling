"""Durable per-window attempts. A response is persisted before classification."""
import fcntl
import shutil
from pathlib import Path

from .evaluation import classify
from .errors import InfrastructureFailure
from .io import new_output, read_json, write_json, write_jsonl




def messages(row, prompt):
    from .io import encode
    return [{"role": "system", "content": prompt}, {"role": "user", "content": encode(row)}]


def generation_identity(config):
    simulated = config.get("backend") == "simulated" or config.get("mode") == "offline"
    return {"kind": "simulated_offline" if simulated else "model_run",
            "not_a_formal_result": simulated, "stage": config.get("stage")}


def length_check(inputs, backend, prompt, config):
    diagnostics = []
    for row in inputs:
        n = backend.count_tokens(messages(row, prompt))
        diagnostics.append({"window_id": row["window_id"], "input_tokens": n,
                            "max_tokens": config["max_tokens"], "max_model_len": config["max_model_len"],
                            "fits": n + config["max_tokens"] <= config["max_model_len"]})
    return diagnostics


def run(inputs, backend, prompt, config, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".runner.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another runner owns this directory") from error
        return _run(inputs, backend, prompt, config, directory)


def _invoke_batch(backend, message_lists, window_ids, config):
    """Prefer generate_many; fall back to per-item generate for stubs."""
    generate_many = getattr(backend, "generate_many", None)
    if generate_many is not None:
        return generate_many(message_lists, window_ids, config)
    outcomes = []
    for messages_row, window_id in zip(message_lists, window_ids):
        try:
            response = backend.generate(messages_row, window_id, config)
        except InfrastructureFailure as error:
            outcomes.append({"failure": {"code": error.code, "message": str(error)},
                             "retryable": error.retryable})
        else:
            outcomes.append({"response": response})
    return outcomes


def _run(inputs, backend, prompt, config, directory):
    if len({r["window_id"] for r in inputs}) != len(inputs):
        raise ValueError("Duplicate requested window")
    raise RuntimeError("The v3 contract family was removed after the v4 migration")


def _record_from_attempt_dir(window_id, attempts_dir):
    terminal = None
    for number in range(1, 4):
        path = attempts_dir / f"{number}.json"
        if not path.exists():
            break
        attempt = read_json(path)
        if attempt["state"] == "started":
            attempt = dict(attempt, state="infrastructure_failure", retryable=True,
                           failure={"code": "interrupted_before_persistence",
                                    "message": "Response not preserved; generation may have occurred"})
        if attempt["state"] == "response":
            text = attempt["response"]["text"]
            terminal = {"raw_output": text, **classify(text), "canonical_attempt": number, "attempt_count": number}
            break
        if not attempt.get("retryable", True) or number == 3:
            terminal = {"raw_output": None, **classify(None, attempt["failure"]),
                        "canonical_attempt": number, "attempt_count": number}
            break
    if terminal is None:
        raise ValueError(f"{window_id}: no canonical attempt")
    return {"schema_version": "clean_profiler_run_record_v1", "window_id": window_id, **terminal}


def export_from_attempts(source_dir, dest_dir, reason):
    """Rebuild terminal records from persisted attempts. Never calls a model."""
    source = Path(source_dir)
    dest = new_output(dest_dir)
    frozen = read_json(source / "frozen_run.json")
    write_json(dest / "frozen_run.json", frozen)
    identity = frozen.get("identity") or {}
    if identity.get("kind") == "simulated_offline" or identity.get("not_a_formal_result") or (frozen.get("config") or {}).get("backend") == "simulated":
        write_json(dest / "SIMULATED_OFFLINE.json", {
            "kind": "simulated_offline", "not_a_formal_result": True,
            "message": "Simulated plumbing artifacts. Not a formal Phase 2 result.",
            "original_generation_run": str(source.resolve())})
    if (source / "length_preflight.json").exists():
        write_json(dest / "length_preflight.json", read_json(source / "length_preflight.json"))
    shutil.copytree(source / "attempts", dest / "attempts")
    records = []
    for directory in sorted((dest / "attempts").iterdir()):
        first = directory / "1.json"
        if not first.exists():
            raise ValueError(f"incomplete attempts: {directory}")
        records.append(_record_from_attempt_dir(read_json(first)["window_id"], directory))
    write_jsonl(dest / "run_records.jsonl", records)
    write_jsonl(dest / "clean_profiles.jsonl", [row["profile"] for row in records if row["profile"] is not None])
    write_jsonl(dest / "failures.jsonl", [row for row in records if row["terminal_status"] != "success"])
    write_json(dest / "export_provenance.json", {
        "original_generation_run": str(source.resolve()),
        "original_attempts": str((source / "attempts").resolve()),
        "void_reason": reason,
        "model_called": False,
        "windows": len(records),
    })
    return records
