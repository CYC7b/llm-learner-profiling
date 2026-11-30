"""Opt-in require_evidence_refs: decodable gold, enforced minItems, historical bytes unchanged."""
import copy
import unittest

from jsonschema import Draft202012Validator

from learner_profiling.backends import message_decoding_schema
from learner_profiling.dynamic_evaluation import specialise
from learner_profiling.dynamic_runner import generation_material
from learner_profiling.io import ROOT, loads, read_json, read_jsonl
from learner_profiling.v4_profile_walker import (
    GENERATION_DTO_V2, _reverse_context, compile_envelope, request_decoding_schema, require_evidence_refs)

TARGET = ROOT / "prompts/clean_profiler_dynamic_pr6_stage2_v8_restore"
V8 = TARGET / "index.json"
SOURCE_CONFIG = ROOT / "results/pr6_preparation/qwen36_stage2_v8_restore_c32_source_20261011/runtime_config.json"
CONFIG = {"compile_known_fields": True, "generation_dto_version": GENERATION_DTO_V2,
          "decoding_schema_drop_keywords": ["uniqueItems"]}


def gold_dto(labels, context):
    event_rev, item_rev, _ = _reverse_context(context)
    ev = lambda refs: [event_rev[(r["window_id"], r["event_id"])] for r in refs]
    it = lambda ids: [item_rev[i] for i in ids]
    active_ids = {item["item_id"] for item in labels["knowledge_weakness"]["active_items"]}
    refined_sources = {
        src for rec in labels["kw_update_records"] if rec["operation"] == "refined"
        for src in rec["source_item_ids"]
    }
    decisions = []
    for handle in context["decoding_constraints"]["candidate_handles"]:
        cid = context["item_handles"][handle]
        if cid in active_ids:
            decisions.append({"candidate_handle": handle, "decision": "kept",
                              "replacement_item_handles": [], "reason": "Gold active item."})
        else:
            repl = [item_rev[a] for a in sorted(active_ids) if a != cid] or [handle]
            decisions.append({"candidate_handle": handle, "decision": "refined",
                              "replacement_item_handles": repl, "reason": "Refined to concept."})
    updates = []
    for rec in labels["kw_update_records"]:
        op = rec["operation"]
        srcs, tgts = it(rec["source_item_ids"]), it(rec["target_item_ids"])
        sup, ctr = ev(rec["support_refs"]), ev(rec["counter_evidence_refs"])
        reason = rec.get("reason") or "Gold reference."
        if op == "refined":
            updates.append({"operation": op, "source_item_handles": srcs, "target_item_handles": tgts,
                            "reason": reason, "support_refs": sup, "counter_evidence_refs": ctr})
        elif op == "added":
            for t in tgts:
                updates.append({"operation": op, "source_item_handles": [], "target_item_handles": [t],
                                "reason": reason, "support_refs": sup, "counter_evidence_refs": ctr})
        elif op == "persisted":
            for s, t in zip(srcs, tgts):
                updates.append({"operation": op, "source_item_handles": [s], "target_item_handles": [t],
                                "reason": reason, "support_refs": sup, "counter_evidence_refs": ctr})
        else:
            for s in srcs:
                updates.append({"operation": op, "source_item_handles": [s], "target_item_handles": [],
                                "reason": reason, "support_refs": sup,
                                "counter_evidence_refs": [] if op == "prior_inference_correction" else ctr})
    kw_status = labels["knowledge_weakness"]["status"]
    return {
        "engagement": {
            "level": labels["engagement"]["level"],
            "confidence": labels["engagement"].get("confidence") or (
                "not_applicable" if labels["engagement"]["level"] == "insufficient_evidence" else "medium"
            ),
            "rationale": labels["engagement"].get("rationale") or "Gold reference.",
            "evidence_refs": ev(labels["engagement"]["evidence_refs"]),
        },
        "mastery": {
            "level": labels["mastery"]["level"],
            "confidence": labels["mastery"].get("confidence") or (
                "not_applicable" if labels["mastery"]["level"] == "insufficient_evidence" else "medium"
            ),
            "rationale": labels["mastery"].get("rationale") or "Gold reference.",
            "evidence_refs": ev(labels["mastery"]["evidence_refs"]),
        },
        "candidate_decisions": decisions,
        "knowledge_weakness": {
            "status": kw_status,
            "rationale": labels["knowledge_weakness"].get("rationale") or "Gold reference.",
            "evidence_refs": ev(labels["knowledge_weakness"]["evidence_refs"]),
            "examined_scope": labels["knowledge_weakness"].get("examined_scope") or (
                "Examined scope." if kw_status == "no_observed_weakness" else None
            ),
            "active_items": [{
                "item_handle": item_rev[item["item_id"]],
                "confidence": item.get("confidence") or "medium",
                "rationale": item.get("rationale") or "Gold reference.",
                "support_refs": ev(item["support_refs"]),
                "counter_evidence_refs": ev(item["counter_evidence_refs"]),
                "carried_without_new_evidence": bool(item["carried_without_new_evidence"]),
                "refined_from_item_handles": it(
                    item["lineage"].get("refined_from_item_ids", item["lineage"].get("refined_from", []))
                ),
            } for item in labels["knowledge_weakness"]["active_items"]],
        },
        "kw_update_records": updates,
    }


def replay(prompt_path):
    cfg = read_json(SOURCE_CONFIG)
    titles = cfg["course_titles"]
    gold = {r["annotation_item"]: r for r in read_jsonl(ROOT / "data/mooccubex_gold100_2w_v1/accepted_reference.jsonl")}
    templates = [t for t in read_jsonl(ROOT / cfg["templates_path"]) if t["status"] == "ready"]
    w1_profiles = {}
    for template in templates:
        item = template["annotation_item"]
        labels = gold[item]["human_final"]["labels"]
        prior = w1_profiles.get(template["sequence_id"]) if template["update_index"] == 2 else None
        request = specialise(template, "dynamic_llm", prior, None)
        built = generation_material(request, prompt_path, compile_known_fields=True,
                                    course_titles=titles, dto_version=GENERATION_DTO_V2)
        if template["update_index"] == 1:
            profile = {**compile_envelope(request), **copy.deepcopy(labels)}
            w1_profiles[template["sequence_id"]] = {
                "provenance": {"update_index": 1, "window_id": request["profile_scope"]["window_id"],
                               "as_of_time": request["as_of_time"]},
                "profile": profile,
            }
        yield template, request, built, labels


GOLD = ROOT / "data/mooccubex_gold100_2w_v1/accepted_reference.jsonl"
TEMPLATES = ROOT / "data/mooccubex_gold100_2w_v1/inputs/profiler_request_templates.jsonl"


@unittest.skipUnless(GOLD.is_file() and TEMPLATES.is_file(), "local Gold100 dataset unavailable")
class RequireEvidenceRefsTest(unittest.TestCase):
    def test_every_gold_slot_stays_decodable_and_most_slots_are_constrained(self):
        constrained = {"engagement": 0, "mastery": 0}
        slots = 0
        for template, _, built, labels in replay(V8):
            payload = loads(built["messages"][-1]["content"])
            schema = require_evidence_refs(request_decoding_schema(built["generation_context"]["decoding_constraints"]),
                                           payload)
            dto = gold_dto(labels, built["generation_context"])
            with self.subTest(slot=template["annotation_item"]):
                self.assertFalse(list(Draft202012Validator(schema).iter_errors(dto)))
            for attribute in constrained:
                constrained[attribute] += schema["properties"][attribute]["properties"]["evidence_refs"].get("minItems") == 1
            slots += 1
        self.assertEqual(slots, 200)
        self.assertGreater(constrained["engagement"], 150)
        self.assertGreater(constrained["mastery"], 100)

    def test_empty_refs_with_a_level_are_rejected_only_when_enabled(self):
        for template, _, built, labels in replay(V8):
            payload = loads(built["messages"][-1]["content"])
            if payload["stage1_mastery_mechanical"].get("locked_level") is None:
                break
        dto = gold_dto(labels, built["generation_context"])
        dto["mastery"]["evidence_refs"] = []
        enabled = message_decoding_schema(built["messages"], {**CONFIG, "require_evidence_refs": True})
        disabled = message_decoding_schema(built["messages"], CONFIG)
        self.assertTrue(list(Draft202012Validator(enabled).iter_errors(dto)))
        self.assertFalse(list(Draft202012Validator(disabled).iter_errors(dto)))
        self.assertEqual(disabled, request_decoding_schema(built["generation_context"]["decoding_constraints"],
                                                           ["uniqueItems"]))

    def test_locked_insufficient_evidence_keeps_empty_refs_allowed(self):
        for template, _, built, _ in replay(V8):
            payload = loads(built["messages"][-1]["content"])
            if payload["stage1_mastery_mechanical"].get("locked_level") == "insufficient_evidence":
                schema = require_evidence_refs(
                    request_decoding_schema(built["generation_context"]["decoding_constraints"]), copy.deepcopy(payload))
                self.assertNotIn("minItems", schema["properties"]["mastery"]["properties"]["evidence_refs"])
                return
        self.fail("No locked insufficient_evidence mastery slot in Gold100")


if __name__ == "__main__":
    unittest.main()
