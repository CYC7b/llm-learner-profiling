#!/usr/bin/env python3
"""Default preparation for future five-round formal profiling, for any frozen model."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.async_repeats import POLICY_PATH, check_attention_environment, policy_for, validate_policy
from learner_profiling.dynamic_inputs import CONDITION_MODE
from learner_profiling.dynamic_runner import generation_material, w2_probe, w2_turn_condition
from learner_profiling.dynamic_synthetic import prompt_files
from learner_profiling.io import ROOT, read_json, read_jsonl, write_json, write_jsonl
from learner_profiling.synthetic import runtime_settings

ENTRY_FILES = ("scripts/prepare_formal_async_repeats.py", "scripts/run_formal_async_repeats.py",
               "scripts/evaluate_formal_async_repeats.py", "scripts/formal_async_repeats.sbatch",
               "scripts/launch_formal_async_repeats.py",
               "configs/formal_repeats_policy.json")


def request_schemas(config):
    """DTO v2: the guided-decoding schema of every planned slot, keyed by slot and condition.

    Engagement bands and candidate handles come from the current week only, so W2 schemas
    are fixed before any W1 output exists. A recovered W2 (history_reconstruction) gets the
    same schema as state_inheritance. Older DTO versions use one schema per mode.
    """
    if config.get("workload") == "rq3_w1":
        from learner_profiling.rq3_inputs import material_for, schema_for
        return {r["arm_id"]+"/"+r["annotation_item"]: schema_for(material_for(r, config), config)
                for r in read_jsonl(ROOT/config["templates_path"])}
    from learner_profiling.io import loads
    from learner_profiling.v4_profile_walker import (GENERATION_DTO_V2, config_dto_version,
                                                     request_decoding_schema, require_evidence_refs)
    if config_dto_version(config) != GENERATION_DTO_V2:
        return {}
    schemas, first_weeks = {}, {}
    prompt = ROOT/config["prompt_path"]
    # W1 first: a W2 turn continues its own sequence's W1 handles, which name its candidates.
    for template in sorted(read_jsonl(ROOT/config["templates_path"]), key=lambda row: row["update_index"]):
        if template["status"] != "ready":
            continue
        for condition in config["conditions"]:
            if condition == "stage1_rules":
                continue
            prefix = None
            if template["update_index"] == 2:
                probe = w2_probe(template["payload"], condition)
                if w2_turn_condition(condition, prompt):
                    first = first_weeks[(condition, template["sequence_id"])]
                    prefix = {"messages": first["messages"], "generation_context": first["generation_context"]}
            else:
                probe = {**deepcopy(template["payload"]), "condition_id": condition}
            material = generation_material(probe, prompt, compile_known_fields=True,
                                           course_titles=config.get("course_titles"),
                                           dto_version=GENERATION_DTO_V2, prefix=prefix)
            if template["update_index"] == 1:
                first_weeks[(condition, template["sequence_id"])] = material
            schema = request_decoding_schema(material["generation_context"]["decoding_constraints"],
                                             config.get("decoding_schema_drop_keywords"))
            if config.get("require_evidence_refs"):
                schema = require_evidence_refs(schema, loads(material["messages"][-1]["content"]))
            schemas[f"{condition}/{template['annotation_item']}"] = schema
    return schemas


def prepare(source, output, run_id, walltime, *, workload="two_week", rq3_inputs=None,
            strategy=None, rq3_draft=False, rq3_clean_baseline=None):
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        raise ValueError("Use a new preparation directory inside this workspace")
    if (not run_id or Path(run_id).name != run_id or run_id in (".", "..")
            or any(c.isspace() for c in run_id)):
        raise ValueError("Use a single, new run_id without whitespace")
    source = Path(source).resolve()
    if walltime is None:
        old_plan = source.parent/"run_plan.json"
        walltime = read_json(old_plan).get("walltime","04:00:00") if old_plan.is_file() else "04:00:00"
    original = read_json(source)
    if original["vllm_version"] != "0.28.0+cu129":
        raise ValueError("New formal repeats require the unified vLLM 0.28 cu129 environment")
    config = deepcopy(original)
    for key in ("synthetic_receipt", "smoke_receipt", "target_model_receipt"):
        config.pop(key, None)
    config.update(run_id=run_id, repeats=5, authorization=None,
                  experiment_revision="single_engine_async_5x_v3_20261009",
                  profiling_execution=policy_for(workload))
    conditions = tuple(config.get("conditions", ("dynamic_llm",)))
    if (not conditions or len(set(conditions)) != len(conditions)
            or set(conditions)-set(CONDITION_MODE) or set(conditions)=={"stage1_rules"}):
        raise ValueError("Freeze distinct supported profiling conditions including an LLM")
    config["conditions"] = list(conditions)
    templates = read_jsonl(ROOT/config["templates_path"])
    from learner_profiling.dynamic_evaluation import plan, validate_templates
    rq3_assets = []
    if workload == "rq3_w1":
        from learner_profiling.rq3_inputs import ARMS, STRATEGIES, validate_w1_templates, verify_dataset
        if rq3_inputs is None or strategy not in STRATEGIES or conditions != ("dynamic_llm",):
            raise ValueError("RQ3 needs --rq3-inputs, a supported strategy, and dynamic_llm only")
        dataset = Path(rq3_inputs).resolve()
        if not dataset.is_relative_to(ROOT):
            raise ValueError("RQ3 dataset must be inside this deployed workspace")
        receipt = verify_dataset(dataset, formal=not rq3_draft)
        clean_source = None
        if rq3_clean_baseline is not None:
            from learner_profiling.rq3_clean_baseline import verify as verify_baseline
            baseline = Path(rq3_clean_baseline).resolve()
            if not baseline.is_relative_to(ROOT):
                raise ValueError("Clean baseline must live inside this deployed workspace")
            manifest = verify_baseline(baseline, formal=True)
            clean_source = {"mode": "frozen_baseline", "baseline": str(baseline.relative_to(ROOT)),
                            "rows": manifest["rows"], "repeats": manifest["repeats"]}
        if (ROOT/receipt["source_config"]).resolve() != source:
            raise ValueError("RQ3 input preparation used a different source configuration")
        path = dataset/strategy/"derived_templates.jsonl"
        templates = read_jsonl(path)
        indexed = validate_w1_templates(templates)
        sequences = len({s for _, s in indexed})
        generation = path
        if clean_source is not None:
            from learner_profiling.rq3_clean_baseline import EXCLUDED_PATHS, load, normalise
            baseline_index = load(baseline)
            if manifest["repeats"] != [1, 2, 3, 4, 5] or len(baseline_index) != manifest["rows"]:
                raise ValueError("Clean baseline must contain unique entries for each of five rounds")
            exact_matches = normalized_matches = 0
            for sequence in sorted({s for _, s in indexed}):
                request = {**indexed[("clean", sequence)]["payload"], "condition_id": "dynamic_llm"}
                for repeat in range(1, 6):
                    row = baseline_index.get((sequence, repeat))
                    if row is None or row["condition_id"] != "dynamic_llm":
                        raise ValueError("Clean baseline does not cover the same learner and repeat")
                    exact_matches += row["request"] == request
                    normalized_matches += normalise(row["request"]) == normalise(request)
            compared = sequences * 5
            if normalized_matches != compared or manifest["rows"] != compared:
                raise ValueError("Clean baseline request differs beyond the declared provenance fields")
            clean_source["request_compatibility"] = {"compared": compared, "exact_matches": exact_matches,
                "normalised_matches": normalized_matches, "excluded_paths": list(EXCLUDED_PATHS)}
            kept = [row for row in templates if row["arm_id"] != "clean"]
            if len(kept) != len(templates) - sequences:
                raise ValueError("Clean baseline reuse must drop exactly one clean row per sequence")
            # The full list was already validated above; the filtered list only needs coverage checks,
            # because validate_w1_templates resolves the clean payload for every sequence.
            expected_arms = {a for a in ARMS if a != "clean"}
            covered = {}
            for row in kept:
                if row["arm_id"] not in expected_arms:
                    raise ValueError("Generation list must not contain the clean arm")
                covered.setdefault(row["sequence_id"], set()).add(row["arm_id"])
            if any(arms != expected_arms for arms in covered.values()) or len(covered) != sequences:
                raise ValueError("Generation list must cover five arms for every sequence")
            generation = output/"generation_templates.jsonl"
            write_jsonl(generation, kept)
        config.update(workload=workload, arms=list(ARMS), templates_path=str(path.relative_to(ROOT)),
            planned_sequences=sequences, planned_slots=len(indexed),
            experiment_revision="rq3_w1_six_arm_v1", rq3_execution={"strategy_id": strategy,
                "schedule_seed": 20261025, "dataset": str(dataset.relative_to(ROOT)),
                "formal_ready": receipt["formal_ready"] and not rq3_draft,
                "payload_path": receipt["payload_path"], "block_token_cap": 384})
        if clean_source is not None:
            config["planned_slots"] = len(templates) - sequences
            config["generation_templates_path"] = str(generation.relative_to(ROOT))
            config["rq3_execution"]["clean_source"] = clean_source
        rq3_assets = [p for p in dataset.rglob("*") if p.is_file()]
        rq3_assets += [ROOT/"scripts/prepare_rq3_inputs.py", ROOT/"configs/rq3_payload_templates_v1.json"]
    else:
        if rq3_inputs is not None or strategy is not None or rq3_draft:
            raise ValueError("RQ3 options require the rq3_w1 workload")
        runnable, blocked = plan(templates)
        indexed = validate_templates(runnable)
        sequences = len({seq for seq, _ in indexed})+len(blocked)
        config.update(planned_sequences=sequences, planned_slots=sequences*2*len(conditions))
    if config.get("unified_runtime"):
        unified = config["unified_runtime"]
        unified.update(gpu_validated=False, context_capacity_validated=False,
                       note="Five formal repeats; one AsyncLLM; per-sequence W1->W2; per-repeat cache salt; evaluation after shutdown.")
        if unified.get("thinking_budget_scan"):
            for path in unified["thinking_budget_scan"].get("patch_files", []):
                if Path(path).is_absolute() or not (ROOT/path).is_file():
                    raise ValueError("Thinking-budget scan patch is missing")
    validate_policy(config)
    for key in ("seed", "prompt_path", "max_tokens",
                "thinking_token_budget", "max_model_len", "temperature", "top_p", "batch_size",
                "engine_options", "course_titles"):
        if config.get(key) != original.get(key):
            raise ValueError(f"Preparation altered frozen model/task setting: {key}")
    data = (ROOT/original["templates_path"]).parent.parent
    gold, sequences_path = data/"accepted_reference.jsonl", data/"inputs/sequence_manifest.jsonl"
    if not gold.is_file() or not sequences_path.is_file():
        raise ValueError("Formal profiling requires the frozen gold and sequence manifest")
    assets = sorted((ROOT/"learner_profiling").glob("*.py"))+rq3_assets
    assets += [ROOT/name for name in ENTRY_FILES]
    assets += sorted((ROOT/"schemas").rglob("*.json"))
    assets += list(prompt_files(ROOT/config["prompt_path"]).values())
    assets += [ROOT/config["prompt_path"], ROOT/config["templates_path"], gold, sequences_path,
               ROOT/"configs/unified_runtime.json"]
    # Freeze scoped runtime bootstraps as well; historical path references stay intact.
    assets += sorted((ROOT/"runtime_patches").rglob("*.py"))
    slot_schemas = request_schemas(config)
    write_json(output/"source_config.json", original)
    write_json(output/"runtime_config.json", config)
    write_json(output/"run_plan.json", {"run_id": run_id, "output": f"results/phase2_dynamic/{run_id}",
        "walltime": walltime, "gpu_allocations": 1, "gpus": 1, "repeats": 5,
        "global_engine_concurrency": config["engine_options"]["max_num_seqs"],
        **{("effective_w1_tail_threshold" if workload == "rq3_w1" else "effective_w2_tail_threshold"):
           validate_policy(config)},
        "sequences_per_repeat": sequences, "slots_per_repeat": config["planned_slots"],
        "gold_path": str(gold.relative_to(ROOT)), "sequence_manifest": str(sequences_path.relative_to(ROOT)),
        "runtime_settings": runtime_settings(config), "gpu_job_submitted": False,
        **({"request_decoding_schemas": {"slots": len(slot_schemas),
                                         "distinct": len({json.dumps(v, sort_keys=True)
                                                          for v in slot_schemas.values()})}}
           if slot_schemas else {}),
        "profiling_execution": config["profiling_execution"], "source_config": str(source),
        **({"workload": workload, "strategy_id": strategy} if workload == "rq3_w1" else {})})
    assets += sorted(output.glob("*.json"))
    write_json(output/"frozen_inputs.json", {"artifacts": sorted(
        str(p.relative_to(ROOT)) for p in set(assets))})
    return verify(output)


def verify(preparation):
    preparation = Path(preparation).resolve()
    frozen = read_json(preparation/"frozen_inputs.json")
    missing = [name for name in frozen["artifacts"] if not (ROOT/name).is_file()]
    if missing:
        raise ValueError(f"Frozen async repeat artifact missing: {missing[0]}")
    config = read_json(preparation/"runtime_config.json")
    validate_policy(config)
    if config.get("workload") == "rq3_w1":
        from learner_profiling.rq3_inputs import validate_w1_templates, verify_dataset
        validate_w1_templates(read_jsonl(ROOT/config["templates_path"]))
        dataset = ROOT/config["rq3_execution"]["dataset"]
        verify_dataset(dataset)
        clean_source = config["rq3_execution"].get("clean_source")
        if clean_source:
            from learner_profiling.rq3_clean_baseline import verify as verify_baseline
            baseline = ROOT/clean_source["baseline"]
            verify_baseline(baseline, formal=True)
            if len(read_jsonl(ROOT/config["generation_templates_path"])) != config["planned_slots"]:
                raise ValueError("Generation list length does not match the planned slots")
            if clean_source["rows"] != config["planned_sequences"] * len(clean_source["repeats"]):
                raise ValueError("Baseline coverage does not match the planned sequences and rounds")
    return {"passed": True, "runtime_settings": runtime_settings(config), "gpu_validated": False}


def preflight(preparation):
    preparation = Path(preparation).resolve()
    verify(preparation)
    from importlib.metadata import version
    from learner_profiling.backends import VLLMBackend
    from learner_profiling.v4_profile_walker import judgment_decoding_schema_for_mode
    from vllm.engine.arg_utils import AsyncEngineArgs
    import json
    import xgrammar as xgr
    if sys.version_info[:2] != (3,11):
        raise ValueError("Unified formal repeats require Python 3.11")
    for package, expected in read_json(ROOT/"configs/unified_runtime.json")["pins"].items():
        # Model-specific overlays may select a separately frozen FlashInfer candidate.
        if package in ("vllm", "torch", "transformers", "xgrammar") and version(package)!=expected:
            raise ValueError(f"Unexpected {package} version")
    config = read_json(preparation/"runtime_config.json")
    backend = VLLMBackend(config)
    attention_environment = check_attention_environment(config)
    args = AsyncEngineArgs(**backend.engine_kwargs(config))
    params = backend._sampling_params_for(config)
    rq3_lengths = None
    if config.get("workload") == "rq3_w1":
        from learner_profiling.rq3_inputs import material_for
        directory = ROOT/config["rq3_execution"]["dataset"]/config["rq3_execution"]["strategy_id"]
        lengths = {(r["arm_id"], r["sequence_id"]): r for r in read_jsonl(directory/"token_lengths.jsonl")}
        checked = []
        generation = config.get("generation_templates_path") or config["templates_path"]
        for row in read_jsonl(ROOT/generation):
            actual = backend.count_tokens(material_for(row, config)["messages"])
            declared = lengths[(row["arm_id"], row["sequence_id"])]["input_tokens"]
            if declared is not None and declared != actual:
                raise ValueError("RQ3 token counts differ in the actual formal environment")
            if actual+config["max_tokens"] > config["max_model_len"]:
                raise ValueError("RQ3 request exceeds source context budget")
            checked.append(declared is not None)
        rq3_lengths = {"requests": len(checked), "matched_counts_verified": all(checked)}
    if params.seed!=config["seed"] or params.max_tokens!=config["max_tokens"]:
        raise ValueError("Sampling parameters changed")
    if params.thinking_token_budget!=config.get("thinking_token_budget"):
        raise ValueError("Thinking budget changed")
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(backend.tokenizer))
    modes = {"initial"} | {CONDITION_MODE[c] for c in config["conditions"] if c!="stage1_rules"}
    slot_schemas, compile_seconds = request_schemas(config), []
    if slot_schemas:
        # DTO v2 compiles one grammar per request; time every distinct one on this CPU.
        import time
        for text in sorted({json.dumps(schema, sort_keys=True) for schema in slot_schemas.values()}):
            started = time.perf_counter()
            compiler.compile_json_schema(text)
            compile_seconds.append(time.perf_counter() - started)
    elif config.get("compile_known_fields"):
        for mode in sorted(modes):
            compiler.compile_json_schema(json.dumps(judgment_decoding_schema_for_mode(mode)))
    else:
        compiler.compile_json_schema(json.dumps(backend._output_json_schema(config)))
    from vllm.inputs import TokensPrompt
    if "cache_salt" not in TokensPrompt.__annotations__:
        raise ValueError("Installed token prompt API does not expose cache_salt")
    from vllm.v1.engine.async_llm import AsyncLLM
    if not callable(AsyncLLM.shutdown) or not callable(AsyncLLM.generate):
        raise ValueError("AsyncLLM lifecycle API unavailable")
    report = {"passed": True, "runtime_settings": runtime_settings(config), "gpu_validated": False,
        "async_engine_args_validated": True, "cache_salt_input_supported": True,
        "mode_grammars_compiled": sorted(modes), "seed": params.seed,
        "max_tokens": params.max_tokens, "thinking_token_budget": params.thinking_token_budget,
        "global_concurrency": args.max_num_seqs,"attention_environment":attention_environment}
    if slot_schemas:
        report["request_grammars_compiled"] = {"slots": len(slot_schemas), "distinct": len(compile_seconds),
            "total_seconds": round(sum(compile_seconds), 3), "max_seconds": round(max(compile_seconds), 3)}
    if rq3_lengths is not None:
        report["rq3_lengths"] = rq3_lengths
    write_json(preparation/"cpu_preflight.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--source-config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--walltime", help="HH:MM:SS; otherwise preserve the source run plan")
    parser.add_argument("--workload", choices=("two_week", "rq3_w1"), default="two_week")
    parser.add_argument("--rq3-inputs", type=Path)
    parser.add_argument("--strategy")
    parser.add_argument("--rq3-draft", action="store_true", help="Prepare inspectable draft; generation remains blocked")
    parser.add_argument("--rq3-clean-baseline", type=Path,
                        help="Frozen clean baseline; the clean arm is not generated and is joined at evaluation")
    args = parser.parse_args()
    if args.verify or args.preflight:
        if args.preparation is None:parser.error("--preparation is required")
        print(preflight(args.preparation) if args.preflight else verify(args.preparation), flush=True)
    else:
        if not all((args.source_config,args.output,args.run_id)):parser.error("Provide source, output and run ID")
        import re
        if args.walltime is not None and not re.fullmatch(r"\d{2}:\d{2}:\d{2}", args.walltime):parser.error("Use HH:MM:SS walltime")
        print(prepare(args.source_config,args.output,args.run_id,args.walltime, workload=args.workload,
                      rq3_inputs=args.rq3_inputs, strategy=args.strategy, rq3_draft=args.rq3_draft,
                      rq3_clean_baseline=args.rq3_clean_baseline), flush=True)
