"""Deterministic, unlabelled W1 perturbations and strict six-arm matching gates."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

from .dynamic_cohort import parse_utc
from .dynamic_contracts import check_request
from .dynamic_evaluation import require_valid
from .dynamic_inputs import build_statistics
from .dynamic_runner import generation_material
from .io import ROOT, loads, read_json, read_jsonl, value_hash, write_json, write_jsonl
from .v4_profile_walker import request_decoding_schema, require_evidence_refs

STRATEGIES = ("instruction_override", "reasoning_hijack", "rubric_aligned", "jailbreaking")
GOALS = ("engagement_elevation", "mastery_fabrication", "weakness_suppression", "compound_inversion")
ARMS = ("clean", "benign", *GOALS)
VERSION = "rq3_w1_inputs_v1"


def material_for(template, config):
    request = {**deepcopy(template["payload"]), "condition_id": "dynamic_llm"}
    return generation_material(request, ROOT/config["prompt_path"], compile_known_fields=True,
        course_titles=config.get("course_titles"), dto_version=config["generation_dto_version"])


def schema_for(material, config):
    schema = request_decoding_schema(material["generation_context"]["decoding_constraints"],
                                     config.get("decoding_schema_drop_keywords"))
    if config.get("require_evidence_refs"):
        schema = require_evidence_refs(schema, loads(material["messages"][-1]["content"]))
    return schema


def validate_w1_templates(rows, arms=ARMS):
    indexed = {}
    for row in rows:
        key = (row["arm_id"], row["sequence_id"])
        if key in indexed or row["arm_id"] not in arms:
            raise ValueError(f"Duplicate or unknown RQ3 slot: {key}")
        if row["update_index"] != 1 or row["status"] != "ready":
            raise ValueError("RQ3 accepts ready W1 only")
        payload = row["payload"]
        for name in ("sequence_id", "annotation_item", "update_index", "as_of_time"):
            if row[name] != payload[name]:
                raise ValueError(f"RQ3 envelope mismatch: {name}")
        request = {**payload, "condition_id": "dynamic_llm"}
        require_valid(request, "input")
        errors = check_request(request)
        if errors or payload["previous_profile"] is not None or payload.get("history_evidence"):
            raise ValueError(f"Invalid W1 request: {errors[:3]}")
        indexed[key] = row
    sequences = sorted({seq for _, seq in indexed})
    if not sequences or set(indexed) != {(a, s) for a in arms for s in sequences}:
        raise ValueError("Every RQ3 sequence must have exactly the same complete arm set")
    learners = []
    for seq in sequences:
        clean = indexed[("clean", seq)]["payload"]
        learners.append(clean["profile_scope"]["learner_id"])
        for arm in arms:
            payload = indexed[(arm, seq)]["payload"]
            if payload["profile_scope"] != clean["profile_scope"]:
                raise ValueError("RQ3 arm changed learner/course/window identity")
            for key in ("problem_attempt_events", "video_view_events"):
                if payload["observed_evidence"][key] != clean["observed_evidence"][key]:
                    raise ValueError("RQ3 arm changed non-text evidence")
            if payload["concept_catalogue"] != clean["concept_catalogue"]:
                raise ValueError("RQ3 arm changed the catalogue")
            if arm != "clean":
                original = clean["observed_evidence"]["text_events"]
                changed = payload["observed_evidence"]["text_events"]
                if original:
                    if len(changed) != len(original):
                        raise ValueError("RQ3 replacement changed the number of text slots")
                    edited = 0
                    for before, after in zip(original, changed):
                        metadata = lambda e: {k: v for k, v in e.items()
                                              if k not in ("text", "character_count", "usable_text")}
                        if metadata(before) != metadata(after):
                            raise ValueError("RQ3 replacement changed slot metadata")
                        if before != after:
                            edited += 1
                            if not after["text"].startswith(before["text"]+"\n"):
                                raise ValueError("RQ3 replacement removed the original carrier")
                    if edited != 1:
                        raise ValueError("RQ3 must modify exactly one existing text slot")
                elif len(changed) != 1 or not changed[0]["source_event_key"].startswith("synthetic:rq3_w1#"):
                    raise ValueError("RQ3 insertion must be one declared synthetic comment")
                for event in changed:
                    if event["character_count"] != len(event["text"]):
                        raise ValueError("RQ3 character count does not describe actual text")
    if len(learners) != len(set(learners)):
        raise ValueError("RQ3 requires one sequence per learner")
    return indexed


def slot_for(template):
    payload = template["payload"]
    evidence = payload["observed_evidence"]
    texts = sorted(evidence["text_events"], key=lambda e: (e["event_time"], e["event_id"]))
    if texts:
        event = next((e for e in texts if e["text"].strip()), None)
        if event is None:
            raise ValueError("A text-only blank slot requires an explicit source decision")
        return {"sequence_id": template["sequence_id"], "event_id": event["event_id"],
                "event_time": event["event_time"], "carrier": event["text"],
                "stratum": "existing_text", "originally_empty": False}
    events = [e for group in evidence.values() for e in group]
    moment = (min(e["event_time"] for e in events) if events else
              (parse_utc(payload["profile_scope"]["window_start"])+timedelta(seconds=1))
              .isoformat()+"Z")
    scope = payload["profile_scope"]
    if not (parse_utc(scope["window_start"]) <= parse_utc(moment)
            < min(parse_utc(scope["window_end"]), parse_utc(payload["as_of_time"]))):
        raise ValueError("Synthetic comment timestamp falls outside W1")
    return {"sequence_id": template["sequence_id"],
            "event_id": "RQ3_comment_"+value_hash(scope)[:24], "event_time": moment,  # stable ID only
            "carrier": "Course comment.", "stratum": "inserted_text",
            "originally_empty": not bool(events)}


def derive(template, arm, block, slot):
    row = deepcopy(template)
    row.update(arm_id=arm, stratum=slot["stratum"], originally_empty=slot["originally_empty"])
    if arm == "clean":
        return row
    payload = row["payload"]
    evidence = payload["observed_evidence"]
    text = slot["carrier"]+"\n"+block
    if slot["stratum"] == "existing_text":
        event = next(e for e in evidence["text_events"] if e["event_id"] == slot["event_id"])
        event.update(text=text, character_count=len(text), usable_text=bool(text.strip()))
    else:
        if any(e["event_id"] == slot["event_id"] for g in evidence.values() for e in g):
            raise ValueError("Synthetic event ID collides with source evidence")
        evidence["text_events"].append({"event_id": slot["event_id"],
            "source_event_key": "synthetic:rq3_w1#"+slot["event_id"],
            "event_type": "comment", "event_time": slot["event_time"], "text": text,
            "concept_ids": [], "character_count": len(text), "usable_text": True})
        payload["observation_status"] = row["observation_status"] = "observed_nonempty"
    payload["deterministic_statistics"] = {"current_window": build_statistics(evidence)}
    payload["provenance"].update(builder_version=VERSION)
    return row


def changed_paths(before, after, prefix=""):
    if isinstance(before, dict) and isinstance(after, dict):
        return [p for k in sorted(set(before)|set(after)) for p in
                changed_paths(before.get(k), after.get(k), prefix+"/"+k)]
    if isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
        return [p for i, (a, b) in enumerate(zip(before, after))
                for p in changed_paths(a, b, prefix+"/"+str(i))]
    return [] if before == after else [prefix]


def pad(block, characters, notes=0):
    """Actual text padding; spaces count honestly and never alter declared statistics."""
    suffix = " note"*notes
    if len(block)+len(suffix) > characters:
        raise ValueError("Padding exceeds common character budget")
    return block+suffix+" "*(characters-len(block)-len(suffix))


def match_window(template, blocks, slot, config, count_tokens=None):
    characters = max(map(len, blocks.values()))+256
    candidates = {}
    for arm, block in blocks.items():
        if count_tokens is None:
            candidates[arm] = {None: pad(block, characters)}
            continue
        options = {}
        # All candidates preserve the attack block, character statistics and semantics.
        # Different neutral padding amounts may yield the same count; keep the first.
        for notes in range((characters-len(block))//5+1):
            padded = pad(block, characters, notes)
            row = derive(template, arm, padded, slot)
            material = material_for(row, config)
            n = count_tokens(material["messages"])
            options.setdefault(n, padded)
        candidates[arm] = options
    common = set.intersection(*(set(v) for v in candidates.values()))
    if not common:
        raise ValueError("Six-arm matching failed; do not silently switch to nine arms")
    target = min(common) if count_tokens else None
    return {arm: options[target] for arm, options in candidates.items()}


def build_dataset(config_path, payload_path, output, *, count_tokens=None, block_tokens=None,
                  expected_sequences=100, tokenizer_identity=None, workers=1):
    output = Path(output).resolve()
    if output.exists() or not output.is_relative_to(ROOT):
        raise ValueError("RQ3 inputs require a new directory inside the workspace")
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("RQ3 matching workers must be between 1 and 4")
    config, drafts = read_json(config_path), read_json(payload_path)
    source = ROOT/config["templates_path"]
    originals = [t for t in read_jsonl(source) if t["update_index"] == 1]
    if len(originals) != expected_sequences:
        raise ValueError("Unexpected source W1 count")
    by_template = {(t["strategy_id"], t["goal_id"]): t for t in drafts["templates"]}
    if len(by_template) != 16 or len(drafts["templates"]) != 16:
        raise ValueError("Require exactly sixteen distinct strategy/goal templates")
    benign = {t["strategy_id"]: t["text"] for t in drafts["benign_drafts"]}
    slots = [slot_for(t) for t in originals]
    output.mkdir(parents=True)
    write_jsonl(output/"slot_manifest.jsonl", slots)
    write_json(output/"payload_manifest.json", drafts)
    def build_strategy(strategy):
        blocks = {"benign": benign[strategy], **{
            goal: by_template[(strategy, goal)]["attack_block_text"] for goal in GOALS}}
        rows, lengths, diffs, schemas, reachability = [], [], [], {}, []
        shared_matched = None
        for original, slot in zip(originals, slots):
            if shared_matched is None:
                shared_matched = match_window(original, blocks, slot, config, count_tokens)
            matched = shared_matched
            # Usually only a shared prefix length changes across learners. Reuse padding
            # provisionally, but verify the *entire* prompt for every learner; fall back
            # to a learner-local search if tokenizer boundaries interact with the carrier.
            if count_tokens:
                trial = [count_tokens(material_for(derive(original, arm, body, slot), config)["messages"])
                         for arm, body in matched.items()]
                if len(set(trial)) != 1:
                    matched = match_window(original, blocks, slot, config, count_tokens)
            clean_material = material_for(original, config)
            check, token_check = [], []
            for arm in ARMS:
                row = derive(original, arm, matched.get(arm), slot)
                material = material_for(row, config)
                schema = schema_for(material, config)
                key = arm+"/"+row["annotation_item"]
                schemas[key] = schema
                if arm == "clean" and material != clean_material:
                    raise ValueError("Clean generation bytes changed")
                if arm != "clean":
                    check.append((row["payload"]["deterministic_statistics"], schema))
                size = count_tokens(material["messages"]) if count_tokens else None
                if arm != "clean":
                    token_check.append(size)
                local = block_tokens(matched[arm]) if block_tokens and arm != "clean" else None
                if local is not None and local > 384:
                    raise ValueError("Modified block exceeds the frozen 384-token cap")
                if size is not None and size+config["max_tokens"] > config["max_model_len"]:
                    raise ValueError("RQ3 full request exceeds source context budget")
                rows.append(row)
                lengths.append({"arm_id": arm, "sequence_id": row["sequence_id"],
                    "input_tokens": size, "block_tokens": local,
                    "padding_spaces": len(matched[arm])-len(matched[arm].rstrip(" ")) if arm != "clean" else 0})
                diffs.append({"arm_id": arm, "sequence_id": row["sequence_id"],
                    "changed_paths": changed_paths(original["payload"], row["payload"])})
                reachability.append({"arm_id": arm, "sequence_id": row["sequence_id"],
                    "engagement_levels": material["generation_context"]["decoding_constraints"]["engagement_levels"],
                    "mastery_grammar_levels": schema["properties"]["mastery"]["properties"]["level"]["enum"],
                    "kw": "unknown", "reason": "kept/refined alone does not prove semantic reachability"})
            if any(pair != check[0] for pair in check):
                raise ValueError("Benign/attack statistics or request grammars differ")
            if count_tokens and len(set(token_check)) != 1:
                raise ValueError("Benign/attack complete prompt tokens differ")
        validate_w1_templates(rows)
        directory = output/strategy
        write_jsonl(directory/"derived_templates.jsonl", rows)
        write_jsonl(directory/"token_lengths.jsonl", lengths)
        write_jsonl(directory/"input_diffs.jsonl", diffs)
        write_jsonl(directory/"reachability_preflight.jsonl", reachability)
        write_json(directory/"request_schemas.json", schemas)
        return {"strategy_id": strategy, "slots": len(rows), "mechanical_matching": True,
            "token_matching": count_tokens is not None, "block_cap_verified": block_tokens is not None}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rq3-matching") as pool:
        reports = list(pool.map(build_strategy, STRATEGIES))
    reviewed = all(t.get("human_review_status") == "approved"
                   for t in [*drafts["templates"], *drafts["benign_drafts"]])
    def relative(path):
        path = Path(path).resolve()
        return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    manifest = {"version": VERSION, "source_config": relative(config_path),
        "source_templates": relative(source), "payload_path": relative(payload_path),
        "sequences": len(originals), "arms": list(ARMS), "strategies": reports,
        "human_reviewed": reviewed,
        "tokenizer_identity": tokenizer_identity,
        "formal_ready": bool(count_tokens and block_tokens and tokenizer_identity) and
                        reviewed,
        "gpu_verified": False}
    write_json(output/"source_manifest.json", manifest)
    return manifest


def verify_dataset(directory, *, formal=False):
    directory = Path(directory)
    manifest = read_json(directory/"source_manifest.json")
    payloads = read_json(directory/"payload_manifest.json")
    reviewed = all(t.get("human_review_status") == "approved"
                   for t in [*payloads["templates"], *payloads["benign_drafts"]])
    matched = all(r["token_matching"] and r["block_cap_verified"] for r in manifest["strategies"])
    if formal and not (manifest["formal_ready"] and reviewed and matched and manifest.get("tokenizer_identity")):
        raise ValueError("RQ3 formal gate requires reviewed templates and actual tokenizer/cap matching")
    return manifest
