"""Explicit subcommands; offline checks never allocate a GPU."""
import argparse
from pathlib import Path

from .assets import EVIDENCE, FIXTURES, GOLD, PROMPT, build_cohort, preflight
from .io import ROOT, encode, new_output, read_json, read_jsonl, write_json, write_jsonl
from .dynamic_cohort import CANDIDATE_EVENTS, MOOCCUBEX, build_dynamic_cohort
from .concept_catalogue import COHORT, build_catalogue
from .dynamic_inputs import CATALOGUE_DIR, COHORT_DIR, build_inputs
from .annotation import ANNOTATION_DIR, build_annotation
from .gold_freeze import GOLD_DIR, accept_judgements, agreement, reliability_sequences, write_accepted, write_freeze, write_status
from .dynamic_runner import CONDITIONS as DYNAMIC_CONDITIONS
from .dynamic_synthetic import PROMPT as DYNAMIC_PROMPT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "build"):
        p = sub.add_parser(name)
        p.add_argument("--evidence", type=Path, default=EVIDENCE)
        p.add_argument("--gold", type=Path, default=GOLD)
        if name != "preflight":
            p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--gold", type=Path, default=GOLD)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    p.add_argument("--manual-warnings", type=Path)
    p = sub.add_parser("synthetic")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prompt", type=Path, default=PROMPT)
    p.add_argument("--fixtures", type=Path, default=FIXTURES)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--revision", required=True, help="Traceable prompt revision label")
    p.add_argument("--authorization", required=True,
                   help="Record of the DICC authorization covering target-model synthetic validation")
    p.add_argument("--history", type=Path)
    p = sub.add_parser("synthetic-verify")
    p.add_argument("--dir", dest="directory", type=Path, required=True)
    p = sub.add_parser("dynamic-synthetic")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prompt", type=Path, default=DYNAMIC_PROMPT)
    p.add_argument("--fixtures", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--revision", required=True, help="Traceable dynamic synthetic revision label")
    p.add_argument("--authorization", required=True,
                   help="Record of the DICC authorization covering Ticket 33 dynamic synthetic")
    p.add_argument("--history", type=Path)
    p = sub.add_parser("smoke")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prompt", type=Path, default=PROMPT)
    p.add_argument("--inputs", type=Path, required=True, help="All 96 frozen window inputs (length precheck)")
    p.add_argument("--gold", type=Path, default=GOLD)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--authorization", required=True,
                   help="Record of the DICC authorization covering the smoke run")
    p.add_argument("--synthetic-pass", type=Path, required=True)
    p.add_argument("--windows", nargs="+", help="1–2 real window IDs; default HR001 plus the longest request")
    p.add_argument("--history", type=Path)
    p = sub.add_parser("smoke-verify")
    p.add_argument("--dir", dest="directory", type=Path, required=True)
    p = sub.add_parser("formal")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prompt", type=Path, default=PROMPT)
    p.add_argument("--inputs", type=Path, required=True, help="All 96 frozen window inputs")
    p.add_argument("--gold", type=Path, default=GOLD)
    p.add_argument("--evidence", type=Path, default=EVIDENCE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run-id")
    p.add_argument("--authorization", required=True, help="DICC authorization record for the formal run")
    p.add_argument("--reconfirm", required=True,
                   help="Separate §16.3 re-confirmation record for the 96-window run")
    p.add_argument("--synthetic-pass", type=Path, required=True)
    p.add_argument("--smoke-pass", type=Path, required=True)
    p.add_argument("--manual-warnings", type=Path)
    p.add_argument("--history", type=Path)
    p = sub.add_parser("formal-verify")
    p.add_argument("--dir", dest="directory", type=Path, required=True)
    p = sub.add_parser("formal-void")
    p.add_argument("--dir", dest="directory", type=Path, required=True)
    p.add_argument("--reason", required=True)
    p.add_argument("--superseded-by", required=True, help="Run ID that replaces the voided run")
    p = sub.add_parser("dynamic-cohort")
    p.add_argument("--evidence", type=Path, default=EVIDENCE)
    p.add_argument("--gold", type=Path, default=GOLD)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--candidate-events", type=Path, default=CANDIDATE_EVENTS)
    p.add_argument("--source", type=Path, default=MOOCCUBEX)
    p.add_argument("--scan-raw", action="store_true",
                   help="Rescan MOOCCubeX user-problem.json and user-video.json for the 80 pairs")
    p = sub.add_parser("concept-catalogue")
    p.add_argument("--cohort", type=Path, default=COHORT)
    p.add_argument("--evidence", type=Path, default=EVIDENCE)
    p.add_argument("--source", type=Path, default=MOOCCUBEX)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("dynamic-inputs")
    p.add_argument("--cohort-dir", type=Path, default=COHORT_DIR)
    p.add_argument("--catalogue-dir", type=Path, default=CATALOGUE_DIR)
    p.add_argument("--evidence", type=Path, default=EVIDENCE)
    p.add_argument("--output", type=Path, help="Defaults to the cohort directory")
    p = sub.add_parser("annotation")
    p.add_argument("--inputs-dir", type=Path, default=COHORT_DIR)
    p.add_argument("--catalogue-dir", type=Path, default=CATALOGUE_DIR)
    p.add_argument("--output", type=Path, default=ANNOTATION_DIR)
    p.add_argument("--stage", choices=("w1", "w2"), default="w1")
    p.add_argument("--accepted", type=Path,
                   help="Frozen W1 reference slots; required to open the second week")
    p = sub.add_parser("gold-freeze")
    p.add_argument("action", choices=("status", "sample", "accept", "reliability", "freeze"))
    p.add_argument("--slots", type=Path, default=ANNOTATION_DIR / "reference_slots.jsonl")
    p.add_argument("--judgements", type=Path, help="Human judgement JSONL for accept")
    p.add_argument("--observations", type=Path,
                   default=COHORT_DIR / "experimental_profile_inputs.jsonl")
    p.add_argument("--catalogue-snapshots", type=Path,
                   default=CATALOGUE_DIR / "catalogue_snapshots.jsonl")
    p.add_argument("--primary", type=Path, help="Primary accepted slots for reliability")
    p.add_argument("--secondary", type=Path, help="Second annotator accepted slots for reliability")
    p.add_argument("--accepted", type=Path, help="Already-accepted slots to merge or freeze")
    p.add_argument("--reliability", type=Path, help="reliability_report.json for freeze")
    p.add_argument("--disclose-single-annotator", action="store_true")
    p.add_argument("--output", type=Path, default=GOLD_DIR)
    p = sub.add_parser("run")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--prompt", type=Path, default=PROMPT)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=("smoke", "formal"), required=True)
    p.add_argument("--authorization", required=True, help="Record of explicit user authorization for this stage")
    p.add_argument("--synthetic-pass", type=Path)
    p.add_argument("--smoke-pass", type=Path)
    p = sub.add_parser("dynamic-run")
    p.add_argument("--templates", type=Path,
                   default=COHORT_DIR / "profiler_request_templates.jsonl")
    p.add_argument("--prompt", type=Path,
                   help="Prompt source or condition index; defaults to config.prompt_path")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--conditions", nargs="+", default=list(DYNAMIC_CONDITIONS),
                   choices=DYNAMIC_CONDITIONS)
    p.add_argument("--sequences", nargs="+",
                   help="Optional sequence_id filter for smoke (e.g. DY002 DY029)")
    p.add_argument("--run-id", default="dynamic_run")
    p.add_argument("--authorization", required=True,
                   help="Record of explicit user authorization for this run")
    p = sub.add_parser("dynamic-smoke-receipt")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prompt", type=Path, default=DYNAMIC_PROMPT)
    p.add_argument("--authorization", required=True)
    p.add_argument("--sequences", nargs="+", required=True)
    p.add_argument("--synthetic-pass", type=Path, required=True)
    p.add_argument("--history", type=Path)
    p = sub.add_parser("dynamic-validate")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--templates", type=Path,
                   default=COHORT_DIR / "profiler_request_templates.jsonl")
    p.add_argument("--gold", type=Path, default=GOLD_DIR / "accepted_reference.jsonl")
    p.add_argument("--conditions", nargs="+", required=True, choices=DYNAMIC_CONDITIONS)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("dynamic-metrics")
    p.add_argument("--rows", type=Path, required=True,
                   help="evaluation_rows.jsonl written by dynamic-validate")
    p.add_argument("--sequences", type=Path, default=COHORT_DIR / "sequence_manifest.jsonl")
    p.add_argument("--scenes", type=Path,
                   help="Human evidence-scene manifest, fixed before any model output was seen")
    p.add_argument("--evidence-audit", type=Path, help="Completed human evidence audit")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("dynamic-offline")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--conditions", nargs="+", default=list(DYNAMIC_CONDITIONS),
                   choices=DYNAMIC_CONDITIONS)
    p.add_argument("--sequences", nargs="+", help="Restrict the closure to named sequences")
    p.add_argument("--clean", action="store_true",
                   help="Inject no faults; the default exercises failure and recovery")
    p = sub.add_parser("dynamic-freeze")
    p.add_argument("--output", type=Path, help="Write the freeze record instead of printing it")
    p = sub.add_parser("export")
    p.add_argument("--from", dest="source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reason", required=True)
    args = parser.parse_args()
    try:
        if args.command == "preflight":
            _, _, result = preflight(args.evidence, args.gold)
            print(encode(result))
        elif args.command == "build":
            inputs, gold, result = build_cohort(args.evidence, args.gold)
            output = new_output(args.output)
            write_jsonl(output / "inputs.jsonl", inputs)
            write_jsonl(output / "selection.jsonl", result["selection"])
            write_json(output / "preflight.json", result)
            print(str(output))
        elif args.command == "dynamic-cohort":
            result = build_dynamic_cohort(
                gold_path=args.gold, evidence_path=args.evidence, output=args.output,
                candidate_path=args.candidate_events, source_path=args.source,
                scan_raw=args.scan_raw)
            print(encode(result))
        elif args.command == "concept-catalogue":
            print(encode(build_catalogue(
                cohort_path=args.cohort, evidence_path=args.evidence, source_path=args.source,
                output=args.output)))
        elif args.command == "dynamic-inputs":
            print(encode(build_inputs(
                cohort_dir=args.cohort_dir, catalogue_dir=args.catalogue_dir,
                evidence_path=args.evidence, output=args.output)))
        elif args.command == "annotation":
            print(encode(build_annotation(
                inputs_dir=args.inputs_dir, catalogue_dir=args.catalogue_dir,
                output=args.output, stage=args.stage, accepted_path=args.accepted)))
        elif args.command == "gold-freeze":
            slots = read_jsonl(args.slots) if args.action != "sample" else []
            if args.action == "status":
                print(encode(write_status(slots, args.output)))
            elif args.action == "sample":
                sequences = sorted({row["sequence_id"] for row in read_jsonl(args.slots)})
                print(encode({"seed": 20260911, "n": 20, "sequences": reliability_sequences(sequences)}))
            elif args.action == "accept":
                if args.judgements is None:
                    raise ValueError("accept needs --judgements")
                observations = read_jsonl(args.observations)
                already = {row["annotation_item"]: row for row in read_jsonl(args.accepted)} \
                    if args.accepted else {}
                updated = accept_judgements(slots, read_jsonl(args.judgements), observations, already,
                                            catalogue_path=args.catalogue_snapshots)
                print(encode(write_accepted(updated, args.output)))
            elif args.action == "reliability":
                if args.primary is None or args.secondary is None:
                    raise ValueError("reliability needs --primary and --secondary")
                primary, secondary = read_jsonl(args.primary), read_jsonl(args.secondary)
                sequences = sorted({row["sequence_id"] for row in primary} |
                                   {row["sequence_id"] for row in secondary})
                report = agreement(primary, secondary, reliability_sequences(sequences))
                args.output.mkdir(parents=True, exist_ok=True)
                write_json(args.output / "reliability_report.json", report)
                print(encode(report))
            elif args.action == "freeze":
                observations = read_jsonl(args.observations)
                reliability = read_json(args.reliability) if args.reliability else None
                print(encode(write_freeze(
                    slots, observations, args.output, reliability,
                    disclose_single_annotator=args.disclose_single_annotator,
                    catalogue_path=args.catalogue_snapshots,
                    sources={"slots": {"path": str(args.slots)}})))
        elif args.command == "evaluate":
            from .reporting import report
            print(report(args.run_dir, args.inputs, args.gold, args.output, args.mode, args.manual_warnings))
        elif args.command == "run":
            from .backends import VLLMBackend
            from .runner import run
            from .synthetic import verify_receipt
            config = read_json(args.config)
            config.update(stage=args.stage, authorization=args.authorization)
            inputs = read_jsonl(args.inputs)
            prompt = args.prompt.read_bytes().decode("utf-8")
            if args.synthetic_pass is None:
                raise ValueError("Synthetic pass receipt required before prompt freeze")
            verify_receipt(read_json(args.synthetic_pass), args.prompt, config=config)
            if args.stage == "formal":
                from .smoke import verify_smoke_receipt
                if len(inputs) != 96 or args.smoke_pass is None:
                    raise ValueError("Formal run requires 96 windows and smoke receipt")
                verify_smoke_receipt(read_json(args.smoke_pass), args.prompt, config=config)
            if args.stage == "smoke" and not 1 <= len(inputs) <= 2:
                raise ValueError("Smoke uses 1–2 windows")
            backend = VLLMBackend(config)
            records = run(inputs, backend, prompt, config, args.output)
            print(encode({"records": len(records), "stage": args.stage, "output": str(args.output)}))
        elif args.command == "dynamic-run":
            from .dynamic_contracts import decoding_schema
            from .dynamic_runner import run as dynamic_run
            config = read_json(args.config)
            prompt_path = args.prompt or (ROOT / config["prompt_path"]
                                          if config.get("prompt_path") else DYNAMIC_PROMPT)
            config.update(authorization=args.authorization)
            backend = None
            if set(args.conditions) - {"stage1_rules"}:
                # Spec 9.2 re-verifies the checkpoint, tokenizer and guided decoding for v4;
                # a previous successful run is not evidence that this one is runnable.
                from .backends import VLLMBackend
                backend = VLLMBackend(config, decoding_schema(
                    "output", config.get("decoding_schema_drop_keywords", [])))
            records = dynamic_run(read_jsonl(args.templates), backend, config, args.output,
                                  conditions=tuple(args.conditions), prompt_path=prompt_path,
                                  run_id=args.run_id, sequences=args.sequences)
            print(encode({**read_json(Path(args.output) / "completion.json"),
                          "conditions": list(args.conditions), "output": str(args.output),
                          "terminal_status": {status: sum(r["terminal_status"] == status for r in records)
                                              for status in sorted({r["terminal_status"] for r in records})}}))
        elif args.command == "dynamic-smoke-receipt":
            from .dynamic_target_validation import write_smoke_receipt
            result = write_smoke_receipt(
                args.run_dir, read_json(args.config), args.prompt, args.authorization,
                args.sequences, args.synthetic_pass, history_path=args.history)
            print(encode({key: result[key] for key in (
                "passed", "loop_closed", "sequences", "slots", "success_slots",
                "run_dir", "receipt_path") if key in result}))
            if not result.get("passed"):
                parser.exit(1, "Dynamic smoke validation did not pass; artifacts kept.\n")
        elif args.command == "dynamic-validate":
            from .dynamic_evaluation import evaluate, validation_report
            rows = evaluate(read_jsonl(args.run_dir / "run_records.jsonl"),
                            read_jsonl(args.run_dir / "requests.jsonl"),
                            read_jsonl(args.gold), read_jsonl(args.templates),
                            tuple(args.conditions))
            report = {**validation_report(rows), "run_dir": str(args.run_dir),
                      "templates_path": str(args.templates), "gold_path": str(args.gold)}
            output = Path(args.output)
            output.mkdir(parents=True, exist_ok=True)
            write_jsonl(output / "evaluation_rows.jsonl", rows)
            write_jsonl(output / "human_audit_queue.jsonl",
                        [{**{f: row[f] for f in ("condition_id", "sequence_id", "update_index",
                                                 "annotation_item")}, **item}
                         for row in rows for item in row["human_audit_required"]])
            write_json(output / "validation_report.json", report)
            print(encode(report))
        elif args.command == "dynamic-metrics":
            from .dynamic_metrics import all_metrics
            result = all_metrics(read_jsonl(args.rows),
                                 scenes=read_jsonl(args.scenes) if args.scenes else None,
                                 evidence_audit=read_jsonl(args.evidence_audit) if args.evidence_audit else None,
                                 manifest=read_jsonl(args.sequences))
            result["sources"] = {"rows": str(args.rows), "sequences": str(args.sequences),
                                 "scenes": str(args.scenes) if args.scenes else None,
                                 "evidence_audit": str(args.evidence_audit) if args.evidence_audit else None}
            write_json(args.output, result)
            print(encode({"output": str(args.output), "population": result["population"],
                          "bootstrap": {k: result["bootstrap"][k] for k in (
                              "seed", "repeats", "numpy_version")},
                          "scenes": {k: v for k, v in result["scenes"].items() if k != "note"},
                          "human_evidence_audit": {k: v for k, v in result["human_evidence_audit"].items()
                                                   if k not in ("queue", "selection")}}))
        elif args.command == "dynamic-offline":
            from .dynamic_offline import closure
            print(encode(closure(args.output, conditions=tuple(args.conditions),
                                 mixed=not args.clean, sequences=args.sequences)))
        elif args.command == "dynamic-freeze":
            from .dynamic_offline import check_assets, check_package, freeze_record
            record = {**freeze_record(), "assets": check_assets(), "package": check_package()}
            if args.output:
                write_json(args.output, record)
            print(encode({"assets": {k: v for k, v in record["assets"].items() if k != "note"},
                          "package": {k: v for k, v in record["package"].items()
                                      if k not in ("design_status", "note")},
                          "output": str(args.output) if args.output else None}))
        elif args.command == "synthetic":
            from .synthetic import run_synthetic
            result = run_synthetic(read_json(args.config), args.prompt, args.output, args.revision,
                                   args.authorization, fixtures_path=args.fixtures, history_path=args.history)
            print(encode({key: result[key] for key in (
                "revision", "passed", "prompt_frozen", "cases", "passed_cases", "failed_cases",
                "target_model", "validation_dir")}))
            if not result["passed"]:
                parser.exit(1, "Synthetic validation did not pass; prompt not frozen. Artifacts kept.\n")
        elif args.command == "synthetic-verify":
            from .synthetic import verify_synthetic
            result = verify_synthetic(args.directory)
            print(encode({key: result[key] for key in (
                "revision", "passed", "prompt_frozen", "cases", "passed_cases", "failed_cases",
                "target_model", "validation_dir")}))
        elif args.command == "dynamic-synthetic":
            from .dynamic_target_validation import run_synthetic as run_dynamic_synthetic
            kwargs = dict(config=read_json(args.config), prompt_path=args.prompt,
                          output_dir=args.output, revision=args.revision,
                          authorization=args.authorization, history_path=args.history)
            if args.fixtures is not None:
                kwargs["fixtures_path"] = args.fixtures
            result = run_dynamic_synthetic(**kwargs)
            keys = ("revision", "passed", "prompt_frozen", "cases", "passed_cases",
                    "failed_cases", "target_model", "validation_dir")
            print(encode({key: result[key] for key in keys if key in result}))
            if not result.get("passed", False):
                parser.exit(1, "Dynamic synthetic validation did not pass; artifacts kept.\n")
        elif args.command == "smoke":
            from .smoke import run_smoke
            result = run_smoke(read_json(args.config), args.prompt, args.inputs, args.output,
                               args.authorization, args.synthetic_pass, windows=args.windows,
                               gold_path=args.gold, history_path=args.history)
            print(encode({key: result[key] for key in (
                "passed", "loop_closed", "schema_valid_windows", "windows", "target_model",
                "length_preflight", "smoke_dir")}))
            if not result["passed"]:
                parser.exit(1, "Smoke did not close the loop; formal run stays blocked. Artifacts kept.\n")
        elif args.command == "smoke-verify":
            from .smoke import verify_smoke
            result = verify_smoke(args.directory)
            print(encode({key: result[key] for key in (
                "passed", "loop_closed", "schema_valid_windows", "windows", "target_model",
                "smoke_dir")}))
        elif args.command == "formal":
            from .formal import run_formal
            result = run_formal(read_json(args.config), args.prompt, args.inputs, args.output,
                                args.authorization, args.reconfirm, args.synthetic_pass, args.smoke_pass,
                                gold_path=args.gold, evidence_path=args.evidence,
                                manual_warnings=args.manual_warnings, history_path=args.history,
                                run_id=args.run_id)
            print(encode({key: result[key] for key in (
                "run_id", "accepted", "records", "terminal_counts", "target_model", "run_dir")}))
            if not result["accepted"]:
                parser.exit(1, "Formal run acceptance failed; see acceptance.json. Artifacts kept.\n")
        elif args.command == "formal-verify":
            from .formal import verify_formal
            result = verify_formal(args.directory)
            print(encode({key: result[key] for key in (
                "run_id", "accepted", "records", "terminal_counts", "target_model", "voided")}))
        elif args.command == "formal-void":
            from .formal import void_run
            print(encode(void_run(args.directory, args.reason, args.superseded_by)))
        elif args.command == "export":
            from .runner import export_from_attempts
            records = export_from_attempts(args.source, args.output, args.reason)
            print(encode({"records": len(records), "output": str(args.output), "model_called": False}))
    except (ValueError, KeyError, OSError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")
    return 0
