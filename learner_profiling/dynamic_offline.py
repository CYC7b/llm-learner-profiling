"""Ticket 32: the whole two-week loop on a simulated backend, plus the pre-release checks.

Nothing produced here is a model result. The simulated backend is declared in every
artifact it touches, and a simulated pass is never expressible as a target-model pass.
"""
import copy
import os
from pathlib import Path

from .annotation import MIN_CANDIDATE_ERRORS
from .dynamic_contracts import (CONTRACTS, KW_INHERITS_MASTERY_LOCK, MASTERY_MIN_UNIQUE_PROBLEMS,
                                SCHEMA_DIR, WINDOW_DAYS, catalogue_index, validate_record)
from .dynamic_evaluation import evaluate, index, plan, validation_report
from .dynamic_inputs import CATALOGUE_DIR, COHORT_DIR, CONDITION_MODE
from .dynamic_metrics import (MIN_VALID, NO_CHANGE_CONTROLS, OPERATIONS, REPEATS, SCENES, SEED,
                              all_metrics)
from .dynamic_runner import ATTEMPT_LIMIT, CONDITIONS, RULE_POLICY, rules_profile
from .dynamic_runner import run as replay
from .dynamic_synthetic import (CASES, PROMPT, UPDATE_MODES, prompt_files, prompt_sections, prompt_texts,
                                render_prompt)
from .gold_freeze import GOLD_DIR
from .io import (ROOT, encode, loads, new_output, read_json, read_jsonl,
                 write_json, write_jsonl)
from .errors import InfrastructureFailure

VERSION = "dynamic_offline_v1"
MARKER = "SIMULATED_OFFLINE.json"
CONTRACT_FAMILY = "learner_profile_v4"
FORMAL_ROOT = ROOT / "results" / "phase2_dynamic"
LEGACY_RECEIPT_KINDS = ("synthetic_validation_receipt", "smoke_receipt")
LEGACY_PROMPTS = tuple(sorted((ROOT / "prompts").glob("clean_profiler_calibration_v*.md")))
LEGACY_ASSETS = ()
GOLD_INPUTS_DIR = GOLD_DIR / "inputs"
GOLD_CATALOGUE_DIR = GOLD_DIR / "catalogue"
LEGACY_MIRROR = ()
IMPLEMENTATION = ("learner_profiling/dynamic_contracts.py", "learner_profiling/dynamic_inputs.py",
                  "learner_profiling/dynamic_runner.py", "learner_profiling/dynamic_evaluation.py",
                  "learner_profiling/dynamic_metrics.py", "learner_profiling/dynamic_offline.py",
                  "tests/test_phase2_dynamic_contracts.py", "tests/test_phase2_dynamic_runner.py",
                  "tests/test_phase2_dynamic_evaluation.py", "tests/test_phase2_dynamic_metrics.py")
NON_ASSETS = frozenset({
    "__pycache__", "data", "doc", "results", ".git", ".pytest_cache", ".DS_Store", ".runner.lock",
})
FAULT_CYCLE = 17
FAULTS = {0: "runtime_failure", 1: "parse_failure", 2: "schema_failure", 3: "semantic_failure"}


def offline_profile(request):
    """The rule baseline plus the bookkeeping a stateful week needs; no gold is consulted.

    The condition is written into the rationale so an inherited profile is traceable to
    the condition that produced it.
    """
    profile = rules_profile(request)
    profile["engagement"]["rationale"] = f"{profile['engagement']['rationale']} [{request['condition_id']}]"
    previous = request["previous_profile"]
    if previous is None:
        return profile
    profile["previous_profile_provenance"] = {
        "source": "same_condition_previous_profile",
        "previous_update_index": previous["provenance"]["update_index"]}
    catalogue = catalogue_index(request["concept_catalogue"])
    fresh = {item["item_id"]: item for item in profile["knowledge_weakness"]["active_items"]}
    prior = {item["item_id"] for item in previous["profile"]["knowledge_weakness"]["active_items"]}
    carried, operations = [], []
    for item in previous["profile"]["knowledge_weakness"]["active_items"]:
        if item["item_id"] in fresh:
            continue
        entry = catalogue[item["item_id"]]
        carried.append({**copy.deepcopy(item), "carried_without_new_evidence": True,
                        "source_chapter_ids": ([item["item_id"]] if entry["granularity"] == "chapter"
                                               else list(entry["source_chapter_ids"])),
                        "lineage": {**item["lineage"], "parent_item_ids": list(entry["parent_item_ids"])}})
        operations.append({"operation": "persisted", "source_item_ids": [item["item_id"]],
                           "target_item_ids": [item["item_id"]],
                           "reason": "No relevant new evidence this week; kept rather than reconfirmed.",
                           "support_refs": item["support_refs"], "counter_evidence_refs": []})
    for item in fresh.values():
        inherited = item["item_id"] in prior
        operations.append({"operation": "persisted" if inherited else "added",
                           "source_item_ids": [item["item_id"]] if inherited else [],
                           "target_item_ids": [item["item_id"]],
                           "reason": "Further errors this week." if inherited else "Two distinct source errors.",
                           "support_refs": item["support_refs"], "counter_evidence_refs": []})
    weakness = profile["knowledge_weakness"]
    weakness["active_items"] = list(fresh.values()) + carried
    if weakness["active_items"]:
        weakness["status"] = "identified"
    profile["kw_update_records"] = operations
    return profile


class SimulatedBackend:
    """Explicitly simulated v4 generation. It never reads a gold label or a human file.

    Faults are a pure function of the frozen slot, so the recovery path is exercised
    rather than asserted and the whole closure reproduces byte for byte.
    """

    def __init__(self, sequences, mixed=True):
        self.positions = {sequence: n for n, sequence in enumerate(sorted(sequences))}
        self.mixed, self.calls = mixed, []

    def count_tokens(self, messages):
        return max(1, len(encode(messages)) // 4)  # Deliberately not a real tokenizer.

    def fault(self, request):
        if not self.mixed:
            return None
        position = self.positions[request["sequence_id"]] % FAULT_CYCLE
        if request["update_index"] == 1:
            return FAULTS.get(position)
        return "parse_failure" if position == 4 else None

    def generate(self, messages, window_id, config):
        request = loads(messages[-1]["content"])
        self.calls.append(window_id)
        fault = self.fault(request)
        if fault == "runtime_failure":
            raise InfrastructureFailure("simulated_node_failure", "Offline closure fault injection", True)
        if fault == "parse_failure":
            return {"text": "{truncated", "raw_text": "{truncated", "reasoning": None,
                    "finish_reason": "length"}
        profile = offline_profile(request)
        if fault == "schema_failure":
            profile["knowledge_weakness"]["status"] = "not_a_declared_status"
        if fault == "semantic_failure":
            # Structurally valid, but it cites a window this request cannot see.
            profile["engagement"]["evidence_refs"] = [{"window_id": "U_0__C_0__w000", "event_id": "x"}]
        text = encode(profile)
        return {"text": text, "raw_text": f"<think>simulated</think>{text}", "reasoning": "simulated",
                "finish_reason": "stop"}


class RefusingBackend:
    """Any call proves the resume regenerated something it should have reused."""

    def count_tokens(self, messages):
        return 1

    def generate(self, messages, window_id, config):
        raise AssertionError(f"Resume regenerated {window_id}")


def slots(rows):
    return {(row["sequence_id"], row["update_index"]) for row in rows}


def check_assets(cohort_dir=GOLD_INPUTS_DIR, catalogue_dir=GOLD_CATALOGUE_DIR, gold_dir=GOLD_DIR):
    """Spec 13: gold, inputs, catalogue and expected scope must line up one to one.

    A real coverage gap keeps `formal_data_ready` false however clean everything else is.
    """
    cohort_dir, catalogue_dir, gold_dir = Path(cohort_dir), Path(catalogue_dir), Path(gold_dir)
    templates = read_jsonl(cohort_dir / "profiler_request_templates.jsonl")
    inputs = read_jsonl(cohort_dir / "experimental_profile_inputs.jsonl")
    availability = read_jsonl(cohort_dir / "window_availability.jsonl")
    sequences = read_jsonl(cohort_dir / "sequence_manifest.jsonl")
    gold = read_jsonl(gold_dir / "accepted_reference.jsonl")
    snapshots = read_jsonl(catalogue_dir / "catalogue_snapshots.jsonl")
    blocking, expected = [], slots(templates)
    for name, rows in (("inputs", inputs), ("availability", availability), ("gold", gold)):
        if slots(rows) != expected or len(rows) != len(templates):
            blocking.append(f"{name}: does not cover the frozen timepoints exactly")
    declared = sorted({row["sequence_id"] for row in sequences})
    if declared != sorted({row["sequence_id"] for row in templates}):
        blocking.append("sequence manifest: does not name the frozen sequences")
    indexed = {name: index(rows, name, False) for name, rows in
               (("templates", templates), ("inputs", inputs), ("gold", gold),
                ("availability", availability), ("snapshots", snapshots))}
    if slots(snapshots) != expected:
        blocking.append("catalogue snapshots: do not cover the frozen timepoints exactly")
    for key in sorted(expected):
        template, record = indexed["templates"][key], indexed["inputs"].get(key)
        reference, window = indexed["gold"].get(key), indexed["availability"].get(key)
        if record is None or reference is None or window is None:
            continue  # The coverage mismatch above already named this slot.
        payload = template["payload"]
        scope = {**payload["profile_scope"], **{f: payload[f] for f in (
            "sequence_id", "annotation_item", "update_index", "as_of_time")}}
        if reference["profile_scope"] != scope:
            blocking.append(f"{key}: the accepted gold does not describe the frozen observation")
        if reference["review_status"] != "accepted" or reference["human_final"] is None:
            blocking.append(f"{key}: the reference is not an accepted human label")
        else:
            from .dynamic_contracts import check_reference, validate_record
            errors = validate_record(reference, "reference")
            if not errors:
                previous = indexed["gold"].get((key[0], 1)) if key[1] == 2 else None
                errors = check_reference(reference, payload, previous)
            if errors:
                blocking.append(f"{key}: gold contract invalid: {errors[:3]}")
        if any(record[field] != payload["profile_scope"][field] for field in
               ("learner_id", "course_id", "window_id", "window_start", "window_end")):
            blocking.append(f"{key}: the observation record and the request template disagree")
        if record["observed_evidence"] != payload["observed_evidence"]:
            blocking.append(f"{key}: the template does not carry the frozen observation")
        if payload["observation_status"] != window["observation_status"]:
            blocking.append(f"{key}: the availability status and the template disagree")
        snapshot = indexed["snapshots"].get(key)
        if snapshot is None or snapshot["catalogue"] != payload["concept_catalogue"]:
            blocking.append(f"{key}: the request does not carry this timepoint's frozen catalogue")
    gaps = {name: (len(read_jsonl(cohort_dir / f"{name}.jsonl"))
                   if (cohort_dir / f"{name}.jsonl").is_file() else 0)
            for name in ("blocked_timepoints", "coverage_gaps", "duplicate_source_events")}
    for name in ("blocked_timepoints", "coverage_gaps"):
        if gaps[name]:
            blocking.append(f"{name}: {gaps[name]} real coverage gaps remain")
    unknown = [row["annotation_item"] for row in availability if row["observation_status"] == "coverage_unknown"]
    if unknown:
        blocking.append(f"availability: {len(unknown)} timepoints are still coverage_unknown")
    runnable, blocked = plan(templates)
    if blocked:
        blocking.append(f"templates: {len(blocked)} sequences are not runnable, first {sorted(blocked)[0]}")
    return {"timepoints": len(templates), "sequences": len(declared), "accepted_gold": len(gold),
            "catalogue_snapshots": len(snapshots), "runnable_timepoints": len(runnable),
            "blocked_sequences": sorted(blocked), "gaps": gaps,
            "blocking": sorted(set(blocking)), "formal_data_ready": not blocking,
            "note": "Scope pairing is machine-checkable; whether the gold labels are correct is not."}


def _ignored_root_entries(root):
    """Root-anchored entries declared in .gitignore, kept outside the tracked package manifest."""
    gitignore = Path(root) / ".gitignore"
    if not gitignore.is_file():
        return frozenset()
    ignored = set()
    for raw in gitignore.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        if line.startswith("/"):
            entry = line[1:].rstrip("/")
            if entry and "/" not in entry and not any(ch in entry for ch in "*?["):
                ignored.add(entry)
    return frozenset(ignored)


def _package_files(root):
    """Asset paths under root; excluded directories and lock/temp files are skipped."""
    root_path = Path(root)
    root_excluded = NON_ASSETS | _ignored_root_entries(root_path)
    for directory, subdirectories, files in os.walk(root_path):
        excluded = root_excluded if Path(directory) == root_path else NON_ASSETS
        subdirectories[:] = sorted(
            name for name in subdirectories
            if name not in excluded and not name.startswith("."))
        for name in files:
            if name in excluded or name.startswith("~$") or name.endswith((".pyc", ".swp", ".bak", ".orig")):
                continue
            yield Path(directory, name).relative_to(root_path)


def check_package(root=ROOT, mirror_root=None):
    """Spec 13: the implementation, the legacy assets and the root mirror, checked together.

    Documentation alone cannot make the package ready: the implementation must be present
    before `package_ready` can be true.
    """
    root = Path(root)
    manifest = read_json(root / "PACKAGE_MANIFEST.json")
    recorded, blocking = set(manifest.get("files") or []), []
    if "PACKAGE_MANIFEST.json" in recorded:
        blocking.append("the package manifest lists itself")
    missing = sorted(name for name in recorded if not (root / name).is_file())
    # Historical run artifacts and the manifest itself are deliberately outside the manifest.
    present = {relative.as_posix() for relative in _package_files(root)
               if relative.name != "PACKAGE_MANIFEST.json" and (root / relative).is_file()}
    unlisted = sorted(present - recorded)
    for name, rows in (("missing", missing), ("unlisted", unlisted)):
        if rows:
            blocking.append(f"manifest {name}: {len(rows)} files, first {rows[0]}")
    absent = [name for name in IMPLEMENTATION if name not in recorded or not (root / name).is_file()]
    if absent:
        blocking.append(f"implementation not delivered: {absent[0]}")
    legacy = {}
    for name in LEGACY_ASSETS:
        target = root / name
        files = sorted(target.rglob("*")) if target.is_dir() else ([target] if target.is_file() else [])
        legacy[name] = [path for path in files if path.is_file()]
        if not legacy[name]:
            blocking.append(f"legacy asset missing: {name}")
    # When an explicit parent mirror root is supplied, doc/ and data/ files must match.
    drift, legacy_drift, mirrored = [], [], 0
    if mirror_root is not None:
        mirror = Path(mirror_root)
        for relative in _package_files(root):
            name = relative.as_posix()
            if not name.startswith(("doc/", "data/")):
                continue
            twin = mirror / name
            if not twin.is_file():
                continue
            mirrored += 1
            if twin.read_bytes() != (root / name).read_bytes():
                (legacy_drift if name.startswith(LEGACY_MIRROR) else drift).append(name)
    if drift:
        blocking.append(f"root mirror drift: {len(drift)} files, first {drift[0]}")
    return {"manifest_entries": len(recorded), "present": len(recorded) - len(missing),
            "unlisted": unlisted, "mirrored_paths": mirrored, "mirror_drift": drift,
            "legacy_mirror_drift": legacy_drift,
            "legacy_assets": {name: len(files) for name, files in legacy.items()},
            "implementation_present": not absent, "design_status": manifest.get("design_status"),
            "blocking": sorted(set(blocking)), "package_ready": not blocking,
            "note": "Legacy mirror differences predate this design and are left as they are; a "
                    "dynamic-design difference blocks release. Documentation alone never sets ready."}


def legacy_prompt_texts():
    return [prompt_texts(path) for path in LEGACY_PROMPTS if path.is_file()]


def check_receipt(receipt, prompt_path=None, require_target_model=True):
    """Spec 14: a v6/v8 synthetic or smoke receipt can never unlock the v4 contract."""
    if not isinstance(receipt, dict):
        raise ValueError("A receipt must be a JSON object")
    if receipt.get("kind") in LEGACY_RECEIPT_KINDS:
        raise ValueError(f"{receipt['kind']} belongs to the v3 contract family; the dynamic "
                         "contract needs its own validation")
    if receipt.get("contract_family") != CONTRACT_FAMILY:
        raise ValueError(f"Receipt does not declare the {CONTRACT_FAMILY} contract family")
    if receipt.get("passed") is not True:
        raise ValueError("Receipt does not record a pass")
    if require_target_model and receipt.get("simulated") is not False:
        raise ValueError("A simulated pass cannot stand in for a target-model pass")
    frozen = Path(prompt_path or PROMPT)
    if receipt.get("prompt_files") in legacy_prompt_texts():
        raise ValueError("Receipt freezes a historical calibration prompt, not the dynamic prompt")
    if receipt.get("prompt_files") != prompt_texts(frozen):
        raise ValueError("Receipt does not match the dynamic prompt or one of its condition files")
    return receipt


def freeze_record(cohort_dir=GOLD_INPUTS_DIR, catalogue_dir=GOLD_CATALOGUE_DIR, gold_dir=GOLD_DIR,
                  prompt_path=None):
    """Spec 12–13: the inputs, rules and metric constants the run is judged against."""
    prompt_path = Path(prompt_path or PROMPT)
    files = prompt_files(prompt_path)
    prompt_freeze = {"path": (prompt_path.relative_to(ROOT).as_posix()
                              if prompt_path.is_relative_to(ROOT) else str(prompt_path))}
    if len(files) > 1:
        prompt_freeze.update(layout="per_condition_files", files=sorted(files),
                             conditions={mode: render_prompt(mode, prompt_path) for mode in UPDATE_MODES})
    else:
        base, sections = prompt_sections(prompt_path.read_text(encoding="utf-8"))
        prompt_freeze.update(base=base, conditions=dict(sorted(sections.items())))
    data = []
    for directory in (Path(cohort_dir), Path(catalogue_dir), Path(gold_dir)):
        for path in sorted(directory.glob("*")):
            if path.is_file():
                data.append(path.relative_to(ROOT).as_posix())
    return {"version": VERSION, "contract_family": CONTRACT_FAMILY,
            "data_files": data,
            "schemas": {name: (SCHEMA_DIR / filename).relative_to(ROOT).as_posix()
                        for name, filename in CONTRACTS.items()},
            "prompt": prompt_freeze,
            "synthetic_suite": (Path(CASES).relative_to(ROOT).as_posix()
                                if Path(CASES).is_file() and Path(CASES).is_relative_to(ROOT) else None),
            "rules": {"window_days": WINDOW_DAYS, "attempt_limit": ATTEMPT_LIMIT,
                      "mastery_min_unique_problems": MASTERY_MIN_UNIQUE_PROBLEMS,
                      "kw_inherits_mastery_lock": KW_INHERITS_MASTERY_LOCK,
                      "min_candidate_errors": MIN_CANDIDATE_ERRORS,
                      "conditions": {condition: CONDITION_MODE[condition] for condition in CONDITIONS},
                      "rule_policy": RULE_POLICY},
            "metrics": {"bootstrap_seed": SEED, "bootstrap_repeats": REPEATS,
                        "minimum_valid_replicates": MIN_VALID, "no_change_controls": NO_CHANGE_CONTROLS,
                        "operations": list(OPERATIONS), "scenes": list(SCENES),
                        "zero_division": "evaluable records with an empty class score 0 and are flagged; "
                                         "no evaluable record is null; both sides empty produce no counts",
                        "invalid_prediction": "__invalid__ forces exact/joint to 0 and is never a target class"}}


def closure(output, conditions=CONDITIONS, mixed=True, cohort_dir=GOLD_INPUTS_DIR, gold_dir=GOLD_DIR,
            catalogue_dir=GOLD_CATALOGUE_DIR, prompt_path=None, sequences=None, run_id="offline_closure"):
    """Replay, validate, measure and prove a resume, entirely offline."""
    output = Path(output).resolve()
    if output == FORMAL_ROOT or FORMAL_ROOT in output.parents:
        raise ValueError("Simulated artifacts may not be written into the formal result tree")
    output = new_output(output)
    templates = read_jsonl(Path(cohort_dir) / "profiler_request_templates.jsonl")
    if sequences is not None:
        templates = [row for row in templates if row["sequence_id"] in set(sequences)]
    gold = [row for row in read_jsonl(Path(gold_dir) / "accepted_reference.jsonl")
            if row["sequence_id"] in {t["sequence_id"] for t in templates}]
    manifest = [row for row in read_jsonl(Path(cohort_dir) / "sequence_manifest.jsonl")
                if row["sequence_id"] in {t["sequence_id"] for t in templates}]
    conditions = tuple(conditions)
    write_json(output / MARKER, {
        "kind": "simulated_offline", "not_a_formal_result": True, "target_model": False,
        "contract_family": CONTRACT_FAMILY, "version": VERSION,
        "message": "Simulated dynamic closure. Not a Phase 2 model result and not a target-model pass."})
    backend = SimulatedBackend({row["sequence_id"] for row in templates}, mixed)
    config = {"max_tokens": 4096, "max_model_len": 200000, "temperature": 0,
              "backend": "simulated", "mode": "offline", "seed": 0}
    generation = output / "generation"
    records = replay(templates, backend, config, generation, conditions=conditions,
                     prompt_path=prompt_path, run_id=run_id)
    generated = list(backend.calls)
    replayed = replay(templates, RefusingBackend(), config, generation, conditions=conditions,
                      prompt_path=prompt_path, run_id=run_id)
    if replayed != records:
        raise ValueError("Resume did not reproduce the frozen canonical records")
    requests = read_jsonl(generation / "requests.jsonl")
    rows = evaluate(records, requests, gold, templates, conditions)
    result = all_metrics(rows, manifest=manifest)
    write_jsonl(output / "evaluation_rows.jsonl", rows)
    write_json(output / "validation_report.json", validation_report(rows))
    write_json(output / "metrics.json", result)
    write_json(output / "frozen_inputs.json",
               freeze_record(cohort_dir, catalogue_dir, gold_dir, prompt_path))
    assets, package = check_assets(cohort_dir, catalogue_dir, gold_dir), check_package()
    write_json(output / "asset_check.json", assets)
    write_json(output / "package_check.json", package)
    buckets, reconstruction = {}, sum(row["history_reconstruction"] for row in records)
    for record in records:
        buckets[record["terminal_status"]] = buckets.get(record["terminal_status"], 0) + 1
    report = {
        "version": VERSION, "run_id": run_id, "simulated": True, "target_model": False,
        "not_a_formal_result": True, "contract_family": CONTRACT_FAMILY,
        "conditions": list(conditions), "sequences": len(manifest),
        "planned_slots": len(conditions) * len(templates), "records": len(records),
        "terminal_status": dict(sorted(buckets.items())), "history_reconstruction": reconstruction,
        "model_calls": len(generated), "resume_model_calls": 0,
        "clean_profiles": sum(record["profile"] is not None for record in records),
        "population": result["population"], "buckets": validation_report(rows)["buckets"],
        "human_audit_targets": result["human_evidence_audit"]["required_targets"],
        "formal_data_ready": assets["formal_data_ready"], "package_ready": package["package_ready"],
        "message": "A simulated closure proves the pipeline, never the model or the labels."}
    write_json(output / "closure_report.json", report)
    return report
