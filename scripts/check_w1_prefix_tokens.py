#!/usr/bin/env python3
"""CPU gate for W1 prefix reuse: with the frozen run's real tokenizer, every W2 turn's
token IDs must begin with its W1 request's token IDs (no generation prompt).

Each W2 uses the accepted gold W1 profile as previous_profile, so the gate needs no model
output. It also reports actual token counts and the block-aligned reusable prefix.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.backends import VLLMBackend, flat_token_ids
from learner_profiling.dynamic_evaluation import previous_state, specialise
from learner_profiling.dynamic_runner import generation_material
from learner_profiling.io import ROOT, read_json, read_jsonl, write_json
from learner_profiling.v4_profile_walker import assemble_profile, config_dto_version

ALIGN_BLOCK = 1568  # attention block size vLLM 0.28 logs for this Qwen3.6 hybrid cache


def _gold_dto(labels, context):
    events = {(row["window_id"], row["event_id"]): handle
              for handle, row in context["event_handles"].items()}
    items = {item_id: handle for handle, item_id in context["item_handles"].items()}
    refs = lambda rows: [events[(r["window_id"], r["event_id"])] for r in rows]
    attr = lambda block: {"level": block["level"],
                          "confidence": block.get("confidence") or (
                              "not_applicable" if block["level"] == "insufficient_evidence" else "medium"
                          ),
                          "rationale": block.get("rationale") or "Gold W1 reference state.",
                          "evidence_refs": refs(block["evidence_refs"])}
    kw = labels["knowledge_weakness"]
    active_handles = {items[it["item_id"]] for it in kw["active_items"]}
    candidates = (context.get("decoding_constraints") or {}).get("candidate_handles") or []
    decisions = []
    for ch in candidates:
        decisions.append({
            "candidate_handle": ch,
            "decision": "kept" if ch in active_handles else "rejected",
            "replacement_item_handles": [],
            "reason": "Gold W1 reference state.",
        })
    return {
        "engagement": attr(labels["engagement"]),
        "mastery": attr(labels["mastery"]),
        "candidate_decisions": decisions,
        "knowledge_weakness": {
            "status": kw["status"],
            "rationale": kw.get("rationale") or "Gold W1 reference state.",
            "evidence_refs": refs(kw["evidence_refs"]),
            "examined_scope": kw.get("examined_scope") or (
                "Examined scope." if kw["status"] == "no_observed_weakness" else None
            ),
            "active_items": [{
                "item_handle": items[it["item_id"]], "confidence": it.get("confidence") or "medium",
                "rationale": it.get("rationale") or "Gold W1 reference state.",
                "support_refs": refs(it["support_refs"]),
                "counter_evidence_refs": refs(it["counter_evidence_refs"]),
                "carried_without_new_evidence": it["carried_without_new_evidence"],
                "refined_from_item_handles": [items[v] for v in it["lineage"]["refined_from"]],
            } for it in kw["active_items"]],
        },
        "kw_update_records": [{
            "operation": op["operation"],
            "source_item_handles": [items[v] for v in op["source_item_ids"]],
            "target_item_handles": [items[v] for v in op["target_item_ids"]],
            "reason": op.get("reason") or "Gold W1 reference state.",
            "support_refs": refs(op["support_refs"]),
            "counter_evidence_refs": refs(op["counter_evidence_refs"]),
        } for op in labels["kw_update_records"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    args = parser.parse_args()
    preparation = args.preparation.resolve()
    config = read_json(preparation / "runtime_config.json")
    if not config.get("w1_prefix_reuse"):
        raise ValueError("This preparation does not reuse the W1 prefix")
    backend = VLLMBackend(config)
    data = (ROOT / config["templates_path"]).parent.parent
    templates = {(r["sequence_id"], r["update_index"]): r for r in read_jsonl(ROOT / config["templates_path"])}
    gold = {r["annotation_item"]: r for r in read_jsonl(data / "accepted_reference.jsonl")}
    prompt = ROOT / config["prompt_path"]
    options = {"compile_known_fields": True, "course_titles": config.get("course_titles"),
               "dto_version": config_dto_version(config)}
    rows, failures = [], []
    for sequence in sorted({s for s, _ in templates}):
        request1 = specialise(templates[(sequence, 1)], "dynamic_llm", None, None)
        first = generation_material(request1, prompt, **options)
        labels = gold[f"{sequence}_W1"]["human_final"]["labels"]
        profile, _ = assemble_profile(request1, _gold_dto(labels, first["generation_context"]),
                                      first["generation_context"])
        previous = previous_state({"profile": profile, "condition_id": "dynamic_llm", "sequence_id": sequence,
                                   "update_index": 1, "run_id": "prefix_gate",
                                   "annotation_item": f"{sequence}_W1"})
        request2 = specialise(templates[(sequence, 2)], "dynamic_llm", previous, None)
        second = generation_material(request2, prompt, prefix={
            "messages": first["messages"], "generation_context": first["generation_context"]}, **options)
        w1_ids = backend.tokens(first["messages"])
        shared = flat_token_ids(backend.tokenizer.apply_chat_template(
            first["messages"], tokenize=True, add_generation_prompt=False, **backend.template_kwargs))
        w2_ids = backend.tokens(second["messages"])
        ok = w2_ids[:len(shared)] == shared and w1_ids[:len(shared)] == shared
        reusable = ((len(w1_ids) - 1) // ALIGN_BLOCK) * ALIGN_BLOCK
        rows.append({"sequence_id": sequence, "w1_tokens": len(w1_ids), "shared_prefix_tokens": len(shared),
                     "w2_tokens": len(w2_ids), "block_aligned_reusable_tokens": min(reusable, len(shared)),
                     "prefix_ok": ok})
        if not ok:
            failures.append(sequence)
    total = lambda key: sum(row[key] for row in rows)
    report = {"passed": not failures, "sequences": len(rows), "failures": failures,
              "w1_tokens": total("w1_tokens"), "w2_tokens": total("w2_tokens"),
              "block_aligned_reusable_tokens": total("block_aligned_reusable_tokens"),
              "w2_uncached_if_every_w2_hits": total("w2_tokens") - total("block_aligned_reusable_tokens"),
              "align_block_tokens": ALIGN_BLOCK, "gpu_validated": False, "rows": rows}
    write_json(preparation / "w1_prefix_token_gate.json", report)
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
