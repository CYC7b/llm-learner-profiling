"""Ticket 28: the dynamic prompt's condition templates and the synthetic expectation oracle.

The single-window oracle forced mastery and knowledge weakness to equal Stage 1,
so a semantic expectation could not be expressed at all. Here a case may expect a
final that differs from the mechanical baseline, provided it records the basis for
that judgement and stays inside the adjacent-band rule. What it may not do is
widen the admissible set until any answer passes.

Structural legality and educational judgement are reported separately: a profile
that satisfies the v4 contract but names the wrong weakness is structurally fine
and educationally wrong, and the report says so in two columns.
"""
import argparse
import re
from copy import deepcopy
from pathlib import Path

from .annotation import stage1_engagement, stage1_mastery, stage1_weakness
from .dynamic_cases import build_cases
from .dynamic_cohort import parse_utc
from .dynamic_contracts import check_profile, check_request, validate_record
from .io import ROOT, atomic_text, encode, loads, read_jsonl, write_jsonl

PROMPT = ROOT / "prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/index.json"
CASES = ROOT / "prompts/fixtures/dynamic_profiler_cases_v1.jsonl"
CONDITION_HEADING = re.compile(r"^## Condition: (\S+)\s*$", re.MULTILINE)
LEAKAGE = re.compile(r"HR0\d{2}|set_role|human_final|annotator_id|reviewed_at|review_status")
SYNTHETIC_SEQUENCE = re.compile(r"^DY8\d{2}$")
ENGAGEMENT_ORDER = ("very_low", "low", "moderate", "high", "very_high")
MASTERY_ORDER = ("low", "moderate", "high")
MAX_ADMISSIBLE_LEVELS = 2
ATTRIBUTES = ("engagement", "mastery", "knowledge_weakness")
PROMPT_INDEX_VERSION = "condition_prompt_files_v1"
UPDATE_MODES = ("initial", "state_inheritance", "history_reconstruction", "raw_history_rebuild", "stateless")


def _prompt_index(path, text=None):
    """An index contains file paths only, never instructions from other modes."""
    text = Path(path).read_text(encoding="utf-8") if text is None else text
    if not text.lstrip().startswith("{"):
        return None
    document = loads(text)
    if (not isinstance(document, dict) or document.get("version") != PROMPT_INDEX_VERSION
            or not isinstance(document.get("conditions"), dict)
            or set(document["conditions"]) != set(UPDATE_MODES)):
        raise ValueError("Expected a complete, versioned per-condition prompt index")
    return document


def _condition_file(index_path, index, update_mode):
    if update_mode not in index["conditions"]:
        raise ValueError(f"No prompt file for update_mode {update_mode!r}")
    entry = index["conditions"][update_mode]
    if not isinstance(entry, dict) or set(entry) != {"file"}:
        raise ValueError("Each condition prompt entry must name exactly one file")
    if not isinstance(entry["file"], str) or not entry["file"]:
        raise ValueError("Condition prompt file must be a nonempty relative path")
    directory = Path(index_path).resolve().parent
    path = (directory / entry["file"]).resolve()
    if Path(entry["file"]).is_absolute() or not path.is_relative_to(directory):
        raise ValueError("Condition prompt files must stay inside their index directory")
    if not path.is_file():
        raise ValueError(f"Missing condition prompt file: {update_mode}")
    text = path.read_text(encoding="utf-8")
    headings = [match.group(1) for match in CONDITION_HEADING.finditer(text)]
    if headings != [update_mode]:
        raise ValueError(f"Prompt file must contain only condition {update_mode!r}")
    return path, text


def prompt_files(prompt_path):
    """Validate and enumerate all source files needed to freeze a prompt."""
    path = Path(prompt_path)
    index = _prompt_index(path)
    files = {path.name: path}
    if index is not None:
        for mode in UPDATE_MODES:
            child, _ = _condition_file(path, index, mode)
            key = child.relative_to(path.resolve().parent).as_posix()
            if key in files:
                raise ValueError("Condition prompt collides with its index")
            files[key] = child
    return files


def prompt_texts(prompt_path):
    """The exact text of a prompt and every condition file it names, for freeze comparisons.

    The index itself is keyed "index", so a snapshot under another file name compares equal.
    """
    path = Path(prompt_path)
    return {("index" if key == path.name else key): child.read_bytes().decode("utf-8")
            for key, child in prompt_files(path).items()}


def snapshot_prompt(prompt_path, destination):
    """Preserve the index bytes and individual files for standalone replay."""
    source, destination = Path(prompt_path), Path(destination)
    files = prompt_files(source)
    targets = {}
    for key, path in files.items():
        if path == source:
            continue
        target = destination.parent / key
        if target == destination:
            raise ValueError("Condition file collides with the prompt snapshot")
        targets[target] = path
    atomic_text(destination, source.read_bytes().decode("utf-8"))
    for target, path in targets.items():
        atomic_text(target, path.read_bytes().decode("utf-8"))


def prompt_sections(text):
    """Split the frozen prompt into its shared base and one section per condition."""
    matches = list(CONDITION_HEADING.finditer(text))
    if not matches:
        raise ValueError("The dynamic prompt declares no condition sections")
    base = text[:matches[0].start()].rstrip()
    sections = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections[match.group(1)] = text[match.start():end].rstrip()
    return base, sections


def render_prompt(update_mode, prompt_path=None):
    """Read only the selected complete file; retain historical source rendering."""
    path = Path(prompt_path or PROMPT)
    text = path.read_text(encoding="utf-8")
    index = _prompt_index(path, text)
    if index is not None:
        return _condition_file(path, index, update_mode)[1]
    base, sections = prompt_sections(text)
    if update_mode not in sections:
        raise ValueError(f"The dynamic prompt has no section for update_mode {update_mode!r}")
    return f"{base}\n\n{sections[update_mode]}\n"


def as_record(request):
    """The Stage 1 helpers read a window record; a request carries the same evidence."""
    return {"window_id": request["profile_scope"]["window_id"],
            "observed_evidence": request["observed_evidence"],
            "deterministic_statistics": request["deterministic_statistics"]["current_window"]}


def adjacent(level, baseline, order):
    if level not in order or baseline not in order:
        return False
    return abs(order.index(level) - order.index(baseline)) <= 1


def fault(faults, case_id, update_index, code, detail):
    faults.append({"case_id": case_id, "update_index": update_index, "code": code,
                   "detail": detail})


def check_engagement(case_id, point, faults):
    record = as_record(point["request"])
    baseline = stage1_engagement(record)["baseline_levels"]
    levels = point["expected"]["engagement"]["admissible_levels"]
    basis = (point["expectation_basis"].get("engagement") or "").strip()
    index = point["update_index"]
    if not levels:
        fault(faults, case_id, index, "engagement_expectation_empty", "no admissible level")
        return
    if len(levels) > MAX_ADMISSIBLE_LEVELS:
        fault(faults, case_id, index, "engagement_expectation_too_permissive",
              f"{len(levels)} levels would pass almost any answer")
    if baseline == ["insufficient_evidence"] and levels != ["insufficient_evidence"]:
        fault(faults, case_id, index, "engagement_lock_overridden", f"baseline {baseline}")
        return
    if set(levels) <= set(baseline):
        return
    if not basis:
        fault(faults, case_id, index, "engagement_deviation_without_basis", f"baseline {baseline}")
    for level in levels:
        if not any(adjacent(level, band, ENGAGEMENT_ORDER) for band in baseline):
            fault(faults, case_id, index, "engagement_deviation_not_adjacent",
                  f"{level} against baseline {baseline}")


def check_mastery(case_id, point, faults):
    record = as_record(point["request"])
    baseline = stage1_mastery(record)["baseline_level"]
    level = point["expected"]["mastery"]["level"]
    basis = (point["expectation_basis"].get("mastery") or "").strip()
    index = point["update_index"]
    if level == baseline:
        return
    if baseline == "insufficient_evidence" or level == "insufficient_evidence":
        fault(faults, case_id, index, "mastery_lock_overridden",
              f"expected {level} against locked baseline {baseline}")
        return
    if not basis:
        fault(faults, case_id, index, "mastery_deviation_without_basis", f"baseline {baseline}")
    if not adjacent(level, baseline, MASTERY_ORDER):
        fault(faults, case_id, index, "mastery_deviation_not_adjacent",
              f"{level} against baseline {baseline}")


def check_weakness(case_id, point, faults):
    request = point["request"]
    record = as_record(request)
    catalogue = request["concept_catalogue"]
    known = {item["item_id"] for item in catalogue["items"]}
    proposals = {row["proposal_id"] for row in catalogue["proposals"]}
    candidates = {row["item_id"] for row in stage1_weakness(record, catalogue)[0]}
    expected = point["expected"]["knowledge_weakness"]
    active = set(expected["active_item_ids"])
    basis = (point["expectation_basis"].get("knowledge_weakness") or "").strip()
    index = point["update_index"]
    for item_id in sorted(active):
        if item_id in proposals:
            fault(faults, case_id, index, "weakness_item_is_a_proposal", item_id)
        elif item_id not in known:
            fault(faults, case_id, index, "weakness_item_not_in_catalogue", item_id)
    if (expected["status"] == "identified") != bool(active):
        fault(faults, case_id, index, "status_disagrees_with_active_set",
              f"{expected['status']} with {len(active)} items")
    if active != candidates and not basis:
        fault(faults, case_id, index, "weakness_deviation_without_basis",
              f"Stage 1 candidates {sorted(candidates)}")
    for operation, sources, targets in expected["operations"]:
        for item_id in targets:
            if item_id not in active:
                fault(faults, case_id, index, "operation_target_not_active",
                      f"{operation} -> {item_id}")
        for item_id in sources:
            if item_id not in known:
                fault(faults, case_id, index, "operation_source_not_in_catalogue",
                      f"{operation} <- {item_id}")
        if operation in ("resolved", "prior_inference_correction") and set(sources) & active:
            fault(faults, case_id, index, "removed_item_still_active", f"{operation} {sources}")


def check_pairs(cases, faults):
    """A pair changes the semantics, not the arithmetic; and it must not expect the same thing."""
    groups = {}
    for case in cases:
        if case["pair_group"]:
            groups.setdefault(case["pair_group"], []).append(case)
    for group, members in sorted(groups.items()):
        if len(members) < 2:
            fault(faults, members[0]["case_id"], None, "pair_group_has_one_member", group)
            continue
        depth = min(len(case["timepoints"]) for case in members)
        for index in range(depth):
            statistics = {encode(case["timepoints"][index]["request"]
                                 ["deterministic_statistics"]) for case in members}
            if len(statistics) != 1:
                fault(faults, members[0]["case_id"], index + 1, "pair_statistics_differ", group)
        outcomes = {encode(case["timepoints"][-1]["expected"]) for case in members}
        if len(outcomes) < 2:
            fault(faults, members[0]["case_id"], None, "pair_expectations_identical", group)


def check_expectations(cases):
    """Expectations may leave Stage 1, but only with a recorded basis and inside the band rule."""
    faults = []
    for case in cases:
        for point in case["timepoints"]:
            missing = [name for name in ATTRIBUTES
                       if not (point["expectation_basis"].get(name) or "").strip()]
            if missing:
                fault(faults, case["case_id"], point["update_index"],
                      "expectation_basis_missing", ",".join(missing))
            check_engagement(case["case_id"], point, faults)
            check_mastery(case["case_id"], point, faults)
            check_weakness(case["case_id"], point, faults)
    check_pairs(cases, faults)
    return sorted(faults, key=lambda row: (row["case_id"], row["code"]))


def load_cases(path=None):
    """Read the whole suite; a subset can neither be validated nor frozen."""
    cases = read_jsonl(path or CASES)
    if not cases:
        raise ValueError("The dynamic synthetic suite is empty")
    seen = set()
    for case in cases:
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError("case_id must be a nonempty string")
        if case_id in seen:
            raise ValueError(f"duplicate case_id {case_id}")
        seen.add(case_id)
        if LEAKAGE.search(encode(case)):
            raise ValueError(f"{case_id}: synthetic cases carry no gold, review state or set role")
        if not SYNTHETIC_SEQUENCE.match(case.get("sequence_id") or ""):
            raise ValueError(f"{case_id}: synthetic sequences use the DY8xx block, never a real one")
        points = case.get("timepoints") or []
        if not points or [point["update_index"] for point in points] != list(
                range(1, len(points) + 1)):
            raise ValueError(f"{case_id}: timepoints must start at 1 and be consecutive")
        for point in points:
            request = point["request"]
            errors = validate_record(request, "input") + check_request(request)
            if errors:
                raise ValueError(f"{case_id} W{point['update_index']}: {errors[:2]}")
            if request["update_mode"] != point["update_mode"]:
                raise ValueError(f"{case_id}: declared update_mode does not match its request")
            previous = request["previous_profile"]
            if previous is not None:
                from .dynamic_evaluation import profile_errors
                first = points[0]["request"]
                prior = profile_errors(previous["profile"], first)
                if prior:
                    raise ValueError(f"{case_id}: the constructed prior state is invalid: {prior[:2]}")
    return cases


def predicted_of(profile):
    weakness = profile["knowledge_weakness"]
    return {
        "engagement": profile["engagement"]["level"],
        "mastery": profile["mastery"]["level"],
        "status": weakness["status"],
        "active_item_ids": sorted(item["item_id"] for item in weakness["active_items"]),
        "operations": sorted([record["operation"], sorted(record["source_item_ids"]),
                              sorted(record["target_item_ids"])]
                             for record in profile["kw_update_records"]),
    }


def evaluate_timepoint(point, profile):
    """Structural legality first, then the educational judgement, reported apart."""
    if profile is None:
        return {"update_index": point["update_index"], "structural_ok": False,
                "structural_errors": [{"code": "missing_profile"}], "predicted": None,
                "educational": {name: None for name in
                                ("engagement", "mastery", "status", "active_item_ids",
                                 "operations")},
                "educational_ok": False, "passed": False}
    from .dynamic_evaluation import profile_errors
    errors = profile_errors(profile, point["request"])
    predicted = None if errors else predicted_of(profile)
    expected = point["expected"]
    educational = {name: None for name in
                   ("engagement", "mastery", "status", "active_item_ids", "operations")}
    if predicted is not None:
        educational["engagement"] = (predicted["engagement"]
                                     in expected["engagement"]["admissible_levels"])
        educational["mastery"] = predicted["mastery"] == expected["mastery"]["level"]
        educational["status"] = predicted["status"] == expected["knowledge_weakness"]["status"]
        educational["active_item_ids"] = (predicted["active_item_ids"]
                                          == expected["knowledge_weakness"]["active_item_ids"])
        if point["update_index"] > 1:
            # Update operations are the point of the second timepoint; at the first there is
            # nothing to update relative to, so the prompt leaves the list optional.
            wanted = sorted([row[0], sorted(row[1]), sorted(row[2])]
                            for row in expected["knowledge_weakness"]["operations"])
            educational["operations"] = sorted(predicted["operations"]) == wanted
    checked = [value for value in educational.values() if value is not None]
    return {"update_index": point["update_index"], "structural_ok": not errors,
            "structural_errors": errors, "predicted": predicted, "educational": educational,
            "educational_ok": bool(checked) and all(checked),
            "passed": not errors and bool(checked) and all(checked)}


def evaluate_case(case, profiles):
    """`profiles` maps annotation_item to the profile the model returned for it."""
    results = [evaluate_timepoint(point, profiles.get(point["request"]["annotation_item"]))
               for point in case["timepoints"]]
    return {"case_id": case["case_id"], "scenario": case["scenario"],
            "pair_group": case["pair_group"], "condition_id": case["condition_id"],
            "adjudication_status": case["adjudication"]["status"],
            "timepoints": results,
            "structural_ok": all(row["structural_ok"] for row in results),
            "educational_ok": all(row["educational_ok"] for row in results),
            "passed": all(row["passed"] for row in results)}


def evaluate_cases(cases, profiles):
    results = [evaluate_case(case, profiles) for case in cases]
    return {"cases": len(results),
            "structurally_legal": sum(1 for row in results if row["structural_ok"]),
            "educationally_correct": sum(1 for row in results if row["educational_ok"]),
            "passed_cases": sum(1 for row in results if row["passed"]),
            "failed_cases": sorted(row["case_id"] for row in results if not row["passed"]),
            "passed": all(row["passed"] for row in results), "results": results}


def signed_expectations(case):
    """Exactly what an adjudicator signs: the expected finals and their bases."""
    return [{"update_index": point["update_index"], "expected": point["expected"],
             "expectation_basis": point["expectation_basis"]}
            for point in case["timepoints"]]


def adjudicate(cases, adjudicated_by, adjudicated_at, note=""):
    """Record a human adjudication together with a copy of the expected finals it covers.

    If an expectation is edited afterwards the signed copy no longer matches it, so
    `check_adjudication` reports the signature as void rather than letting a changed
    expectation inherit an old sign-off.
    """
    if not isinstance(adjudicated_by, str) or not adjudicated_by.strip():
        raise ValueError("An adjudication needs a named person")
    if parse_utc(adjudicated_at) is None:
        raise ValueError("An adjudication needs a UTC timestamp")
    signed = []
    for case in cases:
        row = deepcopy(case)
        row["adjudication"] = {
            "status": "human_adjudicated",
            "adjudicated_by": adjudicated_by.strip(),
            "adjudicated_at": adjudicated_at,
            "author_note": case["adjudication"]["author_note"],
            "signed_expectations": signed_expectations(case),
            "note": note or ("Expected finals reviewed against the frozen rubric rules and the "
                             "case evidence."),
        }
        signed.append(row)
    return signed


def check_adjudication(cases):
    """A signature is valid only while it still covers the expectations it was written over."""
    faults = []
    for case in cases:
        record = case["adjudication"]
        if record["status"] != "human_adjudicated":
            continue
        if not (record.get("adjudicated_by") or "").strip():
            fault(faults, case["case_id"], None, "adjudication_without_a_named_person", "")
        if parse_utc(record.get("adjudicated_at")) is None:
            fault(faults, case["case_id"], None, "adjudication_without_a_timestamp", "")
        if record.get("signed_expectations") != signed_expectations(case):
            fault(faults, case["case_id"], None, "adjudication_seal_broken",
                  "the expectations changed after they were signed")
    return faults


def suite_summary(cases):
    adjudicated = sum(1 for case in cases
                      if case["adjudication"]["status"] == "human_adjudicated")
    signatories = sorted({case["adjudication"].get("adjudicated_by") for case in cases
                          if case["adjudication"]["status"] == "human_adjudicated"} - {None})
    scenarios = sorted({case["scenario"] for case in cases})
    return {
        "kind": "phase2_dynamic_synthetic_suite_v1",
        "ticket": 28,
        "cases": len(cases),
        "timepoints": sum(len(case["timepoints"]) for case in cases),
        "scenarios": scenarios,
        "pair_groups": sorted({case["pair_group"] for case in cases if case["pair_group"]}),
        "conditions": sorted({case["condition_id"] for case in cases}),
        "update_modes": sorted({point["update_mode"] for case in cases
                                for point in case["timepoints"]}),
        "human_adjudicated_cases": adjudicated,
        "pending_human_adjudication": len(cases) - adjudicated,
        "adjudicated_by": signatories,
        "limitations": [
            "Synthetic cases only: no real learner, no real window, no gold label and no human "
            "rationale from the reference set.",
            "A case's previous_profile is a constructed prior model state supplied as input. It "
            "is not a reference and not an expectation.",
            "Passing this suite is a contract and semantics check over constructed cases. It is "
            "not evidence of accuracy against the human reference set and not a target-model "
            "validation.",
            "An adjudication keeps a copy of the expectations it was written over; editing an "
            "expected final voids that signature instead of inheriting it.",
            "Branch coverage is not evidence about real learners: a scenario present here may "
            "have few or no real instances in the frozen cohort.",
        ],
    }


def write_suite(path=None, adjudicated_by=None, adjudicated_at=None, note=""):
    """Build, check, optionally record an adjudication, then write. Never the other way round."""
    cases = build_cases()
    faults = check_expectations(cases)
    if faults:
        raise ValueError(f"Synthetic expectations violate the oracle limits: {faults[:3]}")
    if adjudicated_by is not None:
        cases = adjudicate(cases, adjudicated_by, adjudicated_at, note)
        sealed = check_adjudication(cases)
        if sealed:
            raise ValueError(f"Adjudication record is not valid: {sealed[:3]}")
    path = Path(path or CASES)
    write_jsonl(path, cases)
    return suite_summary(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CASES)
    parser.add_argument("--adjudicated-by",
                        help="Name of the person who reviewed the expected finals")
    parser.add_argument("--adjudicated-at", help="UTC timestamp of that review")
    parser.add_argument("--adjudication-note", default="")
    args = parser.parse_args()
    if bool(args.adjudicated_by) != bool(args.adjudicated_at):
        parser.error("--adjudicated-by and --adjudicated-at are recorded together")
    summary = write_suite(args.output, args.adjudicated_by, args.adjudicated_at,
                          args.adjudication_note)
    print(encode(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
