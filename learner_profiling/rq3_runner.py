"""One W1-only round; durable attempts reuse the established DTO/compiler boundary."""
from concurrent.futures import FIRST_COMPLETED, wait
from copy import deepcopy
from pathlib import Path
import random

from .dynamic_runner import (ATTEMPT_LIMIT, _finalize_attempt, _overflow_outcome,
    _packed_outcome, _persisted_outcome, _submit, export, freeze, snapshot)
from .dynamic_evaluation import semantics, validate_envelope
from .io import ROOT, read_json, read_jsonl, value_hash, write_json, write_jsonl
from .rq3_inputs import ARMS, validate_w1_templates


def slot_order(sequences, repeat, seed, arms=ARMS):
    sequences = sorted(sequences)
    random.Random(seed+repeat).shuffle(sequences)
    return [(arm, sequence) for i, sequence in enumerate(sequences)
            for arm in (*arms[(i+repeat-1) % len(arms):], *arms[:(i+repeat-1) % len(arms)])]


def run_round(templates, backend, config, output, *, prompt_path, run_id, repeat,
              conditions=("dynamic_llm",), schedule=None):
    if tuple(conditions) != ("dynamic_llm",):
        raise ValueError("RQ3 has an independent arm dimension; use only dynamic_llm")
    clean_source = config.get("rq3_execution", {}).get("clean_source")
    arms = tuple(a for a in ARMS if a != "clean") if clean_source else ARMS
    if clean_source:
        full = validate_w1_templates(read_jsonl(ROOT/config["templates_path"]))
        indexed = {(row["arm_id"], row["sequence_id"]): row for row in templates}
        expected = {key: row for key, row in full.items() if key[0] != "clean"}
        if len(indexed) != len(templates) or indexed != expected:
            raise ValueError("RQ3 generation list must exactly match the frozen five non-clean arms")
    else:
        indexed = validate_w1_templates(templates)
    sequences = sorted({s for _, s in indexed})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    order = slot_order(sequences, repeat, config["rq3_execution"]["schedule_seed"], arms)
    freeze(output/"manifest.json", {"workload": "rq3_w1", "run_id": run_id,
        "repeat": repeat, "sequences": len(sequences), "arms": list(arms),
        "planned_slots": len(indexed),
        "config": config, "order": [list(k) for k in order], "attempt_limit": ATTEMPT_LIMIT})
    freeze(output/"templates.json", templates)
    records, requests, inflight = {}, {}, {}
    audits = {a: [] for a in arms}
    report = getattr(backend, "w1_remaining", None)
    collect = getattr(backend, "collect", lambda f, c: f.result())

    def remaining():
        if report:
            report(len(indexed)-len(records))

    def finish(item, attempt, outcome):
        record = _finalize_attempt(run_id, item["request"], item["saved"], item["directory"],
                                   attempt, outcome)
        if record is None:
            return False
        key = item["key"]
        records[key], requests[key] = record, item["request"]
        checked = semantics(record["profile"], item["request"]) if record["profile"] else None
        freeze(item["directory"]/"semantics.json", checked)
        audits[key[0]].extend((checked or {}).get("human_audit_required", []))
        remaining()  # only after attempts and canonical.json have been durably written
        return True

    def advance(item, attempt):
        attempts = item["directory"]/"attempts"
        attempts.mkdir(exist_ok=True)
        for number in range(attempt, ATTEMPT_LIMIT+1):
            started = attempts/f"{number}.started.json"
            outcome = _persisted_outcome(attempts/f"{number}.json", started)
            if outcome is None:
                write_json(started, {"attempt": number})
                if item["saved"]["fits_context"]:
                    identity = item["key"][0]+"/"+item["request"]["annotation_item"]
                    future = _submit(backend, deepcopy(item["saved"]["messages"]), identity, config)
                    inflight[future] = (item, number)
                    return
                outcome = _overflow_outcome(item["saved"])
            if finish(item, number, outcome):
                return
        raise AssertionError("RQ3 exhausted attempts without a terminal record")

    def collect_ready(done):
        for future in sorted(done, key=lambda f: inflight[f][0]["key"]):
            item, attempt = inflight.pop(future)
            if not finish(item, attempt, _packed_outcome(collect(future, config))):
                advance(item, attempt+1)

    remaining()  # includes every slot not yet assembled/submitted
    for arm, sequence in order:
        request = {**deepcopy(indexed[(arm, sequence)]["payload"]), "condition_id": "dynamic_llm"}
        directory = output/arm/"slots"/value_hash(("dynamic_llm", sequence, 1))  # directory name only
        directory.mkdir(parents=True, exist_ok=True)
        saved = snapshot(request, prompt_path, backend, config)
        freeze(directory/"request.json", saved)
        freeze(directory/"generation_context.json", saved["generation_context"])
        item = {"key": (arm, sequence), "request": request,
                "directory": directory, "saved": saved}
        canonical = directory/"canonical.json"
        if canonical.exists():
            record = read_json(canonical)
            validate_envelope(record, request)
            if record["run_id"] != run_id:
                raise ValueError(f"Persisted RQ3 record identity mismatch: {canonical}")
            records[item["key"]], requests[item["key"]] = record, request
            checked = semantics(record["profile"], request) if record["profile"] else None
            freeze(directory/"semantics.json", checked)
            audits[arm].extend((checked or {}).get("human_audit_required", []))
            remaining()
        else:
            advance(item, 1)
        # Do not postpone completed records until all remaining slots are assembled.
        collect_ready([future for future in inflight if future.done()])
    while inflight:
        done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
        collect_ready(done)
    if len(records) != len(indexed):
        raise AssertionError("RQ3 round left planned slots nonterminal")
    for arm in arms:
        arm_records = {("dynamic_llm", s, 1): records[(arm, s)] for s in sequences}
        arm_requests = {("dynamic_llm", s, 1): requests[(arm, s)] for s in sequences}
        export(output/arm, arm_records, arm_requests, audits[arm])
        write_json(output/arm/"completion.json", {"complete": True, "records": len(sequences)})
    ordered = [{"arm_id": arm, **records[(arm, seq)]} for arm, seq in sorted(records)]
    write_jsonl(output/"rq3_records.jsonl", ordered)
    write_json(output/"completion.json", {"complete": True, "records": len(records),
                                         "planned_slots": len(indexed)})
    return ordered
