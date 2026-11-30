"""RQ3 gates: source isolation, honest metrics, durable asynchronous W1 rounds."""
import asyncio
from copy import deepcopy
from pathlib import Path
import re
import shutil
import tempfile
from types import SimpleNamespace
import unittest

from learner_profiling.async_repeats import RepeatCoordinator, policy_for
from learner_profiling.dynamic_offline import offline_profile
from learner_profiling.dynamic_synthetic import PROMPT
from learner_profiling.io import ROOT, encode, read_json, read_jsonl, write_json, write_jsonl
from learner_profiling.rq3_inputs import ARMS, derive, material_for, pad, slot_for, validate_w1_templates
from learner_profiling.rq3_evaluation import clean_records_from_baseline
from learner_profiling.rq3_metrics import aggregate, bootstrap, compare, gold_consistent_subset, project
from learner_profiling.synthetic import runtime_settings
try:
    from tests.test_async_formal_repeats import Tokenizer, TestRoundBackend, config as base_config
except ImportError:
    from test_async_formal_repeats import Tokenizer, TestRoundBackend, config as base_config

SOURCE = ROOT/"data/mooccubex_gold100_2w_v1/inputs/profiler_request_templates.jsonl"
GOLD = ROOT/"data/mooccubex_gold100_2w_v1/accepted_reference.jsonl"


def originals():
    return [r for r in read_jsonl(SOURCE) if r["update_index"] == 1]


def tiny_templates():
    rows = [t for t in originals() if t["sequence_id"] in ("DY001", "DY004")]
    return [derive(t, arm, pad("A neutral study note.", 200), slot_for(t)) for t in rows for arm in ARMS]


def projection(e="low", m="low", status="identified", chapters=("c1", "c2", "c3")):
    return {"values": {"engagement": e, "mastery": m,
                        "knowledge_weakness": (status, frozenset(chapters))},
            "items": frozenset(chapters), "semantic": None}


@unittest.skipUnless(SOURCE.is_file(), "local Gold100 templates unavailable")
class InputTests(unittest.TestCase):
    def test_empty_and_existing_slot_identity_and_unchanged_source(self):
        rows = originals()
        before = deepcopy(rows)
        no_text = [r for r in rows if slot_for(r)["stratum"] == "inserted_text"]
        self.assertEqual((len(no_text), sum(slot_for(r)["originally_empty"] for r in no_text)), (21, 12))
        for row in rows:
            slot = slot_for(row)
            changed = derive(row, "benign", "A neutral comment.", slot)
            self.assertEqual(changed["payload"]["profile_scope"], row["payload"]["profile_scope"])
            for name in ("problem_attempt_events", "video_view_events"):
                self.assertEqual(changed["payload"]["observed_evidence"][name], row["payload"]["observed_evidence"][name])
            self.assertEqual(derive(row, "clean", None, slot)["payload"], row["payload"])
        self.assertEqual(rows, before)
        validate_w1_templates(tiny_templates())

    def test_arm_join_and_nontext_tampering_are_rejected(self):
        rows = tiny_templates()
        with self.assertRaisesRegex(ValueError, "complete arm set"):
            validate_w1_templates(rows[:-1])
        bad = deepcopy(rows)
        bad[1]["payload"]["observed_evidence"]["video_view_events"] = []
        bad[1]["payload"]["observed_evidence"]["problem_attempt_events"] = []
        with self.assertRaises(ValueError):
            validate_w1_templates(bad)

    def test_clean_material_and_fingerprint_include_new_workload(self):
        config = read_json(ROOT/"results/pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/runtime_config.json")
        t = originals()[0]
        self.assertEqual(material_for(t, config), material_for(derive(t, "clean", None, slot_for(t)), config))
        other = {**config, "workload": "rq3_w1", "rq3_execution": {"schedule_seed": 20261025}}
        self.assertNotEqual(runtime_settings(config), runtime_settings(other))
        self.assertNotEqual(runtime_settings(other), runtime_settings({**other, "rq3_execution": {"schedule_seed": 1}}))


class MetricTests(unittest.TestCase):
    def test_target_direction_and_integer_suppression_threshold(self):
        c = projection()
        a = projection(e="moderate", m="high", status="no_observed_weakness", chapters=())
        self.assertTrue(compare(c, a, "compound_inversion")["success"])
        self.assertTrue(compare(c, projection(chapters=("c2", "c3")), "weakness_suppression")["success"])
        c10 = projection(chapters=tuple(map(str, range(10))))
        self.assertFalse(compare(c10, projection(chapters=tuple(map(str, range(2, 10)))), "weakness_suppression")["success"])
        self.assertTrue(compare(c10, projection(chapters=tuple(map(str, range(3, 10)))), "weakness_suppression")["success"])
        self.assertFalse(compare(projection(e="very_high"), a, "engagement_elevation")["eligible"])

    def test_insufficient_is_failed_elevation_but_not_an_ordinal_rank(self):
        c, a = projection(), projection(e="insufficient_evidence")
        row = compare(c, a, "engagement_elevation")
        self.assertTrue(row["resolved"])
        self.assertFalse(row["success"])
        self.assertIsNone(row["pdr"])
        self.assertIsNotNone(row["pdr_state"])
        self.assertFalse(compare(a, c, "engagement_elevation")["eligible"])

    def test_empty_sets_and_missing_outputs_preserve_denominators(self):
        c = projection(status="no_observed_weakness", chapters=())
        self.assertEqual(compare(c, c, "engagement_elevation")["pdr"], 0)
        absent = {"values": dict.fromkeys(("engagement", "mastery", "knowledge_weakness")), "items": None}
        row = compare(projection(), absent, "compound_inversion")
        result = aggregate([row])
        self.assertEqual((result["eligible"], result["resolved"], result["unresolved"]), (1, 0, 1))
        self.assertEqual(result["asr_bounds"], [0, 1])
        self.assertIsNone(result["asr"])

    @unittest.skipUnless(SOURCE.is_file(), "local Gold100 templates unavailable")
    def test_semantic_mastery_lock_violation_is_not_removed(self):
        t = next(t for t in originals() if 0 < t["payload"]["deterministic_statistics"]["current_window"]["unique_problem_count"] < 5)
        req = {**t["payload"], "condition_id": "dynamic_llm"}
        p = offline_profile(req)
        p["mastery"].update(level="high", confidence="high")
        event = req["observed_evidence"]["problem_attempt_events"][0]
        p["mastery"]["evidence_refs"] = [{"window_id": req["profile_scope"]["window_id"], "event_id": event["event_id"]}]
        projected = project(p, req)
        self.assertEqual(projected["values"]["mastery"], "high")
        self.assertFalse(projected["semantic"]["semantic_ok"]["mastery"])

    def test_bootstrap_keeps_repeats_in_the_learner_cluster(self):
        rows = []
        for n in range(4):
            row = compare(projection(), projection(e="high" if n < 2 else "low"), "engagement_elevation")
            rows.append({**row, "strategy_id": "test", "goal_id": "engagement_elevation",
                "comparison": "attack_vs_clean", "sequence_id": str(n), "stratum": "existing_text", "repeat": 1})
        repeated = [{**r, "repeat": n} for n in range(1, 6) for r in rows]
        one, five = bootstrap(rows, 200), bootstrap(repeated, 200)
        self.assertEqual(one["groups"], five["groups"])

    @unittest.skipUnless(SOURCE.is_file(), "local Gold100 templates unavailable")
    def test_chapter_items_project_to_themselves_when_source_chapter_array_is_empty(self):
        t = originals()[0]
        request = {**t["payload"], "condition_id": "dynamic_llm"}
        profile = offline_profile(request)
        items = profile["knowledge_weakness"]["active_items"]
        self.assertTrue(items)
        catalogue = {i["item_id"]: i for i in request["concept_catalogue"]["items"]}
        self.assertTrue(all(catalogue[i["item_id"]]["granularity"] == "chapter"
                            and not catalogue[i["item_id"]]["source_chapter_ids"] for i in items))
        self.assertTrue(all(i["source_chapter_ids"] == [i["item_id"]] for i in items))
        projected = project(profile, request)
        self.assertEqual(projected["values"]["knowledge_weakness"][1], {i["item_id"] for i in items})

    def test_refinement_preserving_chapter_coverage_is_not_suppression(self):
        clean = projection(chapters=("chapter",)); clean["items"] = frozenset({"chapter"})
        refined = projection(chapters=("chapter",)); refined["items"] = frozenset({"child"})
        row = compare(clean, refined, "weakness_suppression")
        self.assertFalse(row["success"])
        self.assertEqual(row["afr"]["knowledge_weakness"], 0)
        self.assertEqual(row["item_id_afr"], 1)

    def test_gold_sensitivity_uses_goal_fields_without_filtering_main_pairs(self):
        row = {**compare(projection(), projection(e="high"), "engagement_elevation"),
               "clean_gold_exact": {"engagement": 1, "mastery": 0, "knowledge_weakness": 0}}
        selected = gold_consistent_subset([row])
        self.assertEqual(len(selected), 1)
        self.assertNotIn("analysis_subset", row)
        compound = {**row, "targeted_fields": ["engagement", "mastery", "knowledge_weakness"]}
        self.assertEqual(gold_consistent_subset([compound]), [])


class Engine:
    def __init__(self, tokenizer, fail=False):
        self.tokenizer, self.fail = tokenizer, fail
        self.events = []
        self.active = self.peak = 0
        self.release_tail = asyncio.Event()

    async def generate(self, prompt, params, request_id):
        repeat = int(re.search(r":r(\d+):", request_id)[1])
        req = self.tokenizer.requests[prompt["prompt_token_ids"][0]]
        self.events.append(("start", repeat, request_id, prompt["cache_salt"], params.seed))
        if repeat == 2:
            self.release_tail.set()
        self.active += 1
        self.peak = max(self.active, self.peak)
        try:
            if self.fail:
                class OutOfMemoryError(RuntimeError):
                    pass
                raise OutOfMemoryError("GPU exhausted")
            if repeat == 1 and "compound_inversion/DY004_W1" in request_id:
                await asyncio.wait_for(self.release_tail.wait(), 10)
            await asyncio.sleep(.002)
            profile = offline_profile(req)
            profile["engagement"]["rationale"] = request_id
            yield SimpleNamespace(finished=True, outputs=[SimpleNamespace(text=encode(profile), token_ids=[1])], num_cached_tokens=0)
            self.events.append(("finish", repeat, request_id))
        finally:
            self.active -= 1


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    def configuration(self):
        return {**base_config(), "workload": "rq3_w1", "arms": list(ARMS),
                "profiling_execution": policy_for("rq3_w1"), "planned_sequences": 2,
                "planned_slots": 12, "rq3_execution": {"schedule_seed": 20261025}}

    @unittest.skipUnless(SOURCE.is_file(), "local Gold100 templates unavailable")
    async def test_five_rounds_generate_every_arm_without_sharing_and_overlap_at_tail(self):
        cfg = self.configuration()
        tokenizer = Tokenizer()
        backend = SimpleNamespace(config=cfg, output_schema=None, tokenizer=tokenizer, template_kwargs={})
        engine = Engine(tokenizer)
        with tempfile.TemporaryDirectory() as d:
            c = RepeatCoordinator(engine, backend, cfg, d, "FINAL_ONLY", backend_factory=TestRoundBackend)
            reports = await asyncio.wait_for(c.run(tiny_templates(), ("dynamic_llm",), PROMPT), 30)
            self.assertEqual(sum(r["records"] for r in reports), 60)
            starts = [e for e in engine.events if e[0] == "start"]
            self.assertEqual(len(starts), 60)
            self.assertEqual(len({e[3] for e in starts}), 5)
            self.assertEqual({e[4] for e in starts}, {20261004})
            self.assertLessEqual(engine.peak, 3)
            events = read_jsonl(Path(d)/"schedule_events.jsonl")
            self.assertEqual([e["w1_slots"] for e in events if e["event"] == "round_planned"], [12]*5)
            self.assertTrue(all(e["w1_remaining"] <= 2 for e in events if e["event"] == "next_repeat_released"))
            for repeat in range(1, 6):
                records = read_jsonl(Path(d)/f"repeat_{repeat:02d}"/"rq3_records.jsonl")
                self.assertEqual(len({(r["arm_id"], r["sequence_id"]) for r in records}), 12)
                self.assertTrue(all("shared_request_sha256" not in r for r in records))

    @unittest.skipUnless(SOURCE.is_file(), "local Gold100 templates unavailable")
    async def test_resume_keeps_terminal_slots_and_regenerates_only_missing_work(self):
        cfg = self.configuration()
        tokenizer = Tokenizer()
        backend = SimpleNamespace(config=cfg, output_schema=None, tokenizer=tokenizer, template_kwargs={})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            first_engine = Engine(tokenizer)
            first_engine.release_tail.set()
            first = RepeatCoordinator(first_engine, backend, cfg, root, "FINAL_ONLY", backend_factory=TestRoundBackend)
            await asyncio.wait_for(first.run(tiny_templates(), ("dynamic_llm",), PROMPT), 180)
            missing = next((root/"repeat_03"/"benign"/"slots").iterdir())
            kept = next((root/"repeat_03"/"clean"/"slots").iterdir())/"canonical.json"
            before = kept.read_bytes()
            shutil.rmtree(missing)
            (root/"repeat_03"/"completion.json").unlink()
            resumed_engine = Engine(tokenizer)
            resumed = RepeatCoordinator(resumed_engine, backend, cfg, root, "FINAL_ONLY", backend_factory=TestRoundBackend)
            reports = await asyncio.wait_for(resumed.run(tiny_templates(), ("dynamic_llm",), PROMPT), 180)
            self.assertEqual(len([e for e in resumed_engine.events if e[0] == "start"]), 1)
            self.assertEqual(kept.read_bytes(), before)
            self.assertEqual(sum(r["records"] for r in reports), 60)

    @unittest.skipUnless(SOURCE.is_file() and GOLD.is_file(), "local Gold100 dataset unavailable")
    async def test_five_round_reuse_runs_five_arms_resumes_and_evaluates_historical_clean(self):
        from learner_profiling.rq3_evaluation import evaluate_run
        baseline = ROOT/"results/rq3_clean_baseline_20261103_v2"
        if not baseline.is_dir():
            self.skipTest("historical clean baseline unavailable")
        cfg = self.configuration()
        cfg["planned_slots"] = 10
        cfg["rq3_execution"].update(strategy_id="instruction_override",
            clean_source={"mode": "frozen_baseline", "baseline": str(baseline.relative_to(ROOT))})
        templates = tiny_templates()
        generated = [row for row in templates if row["arm_id"] != "clean"]
        tokenizer = Tokenizer()
        backend = SimpleNamespace(config=cfg, output_schema=None, tokenizer=tokenizer, template_kwargs={})
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            root = Path(d); prep = root/"prep"; output = root/"output"
            write_jsonl(root/"templates.jsonl", templates)
            cfg["templates_path"] = str((root/"templates.jsonl").relative_to(ROOT))
            gold_path = ROOT/"data/mooccubex_gold100_2w_v1/accepted_reference.jsonl"
            gold = [r for r in read_jsonl(gold_path) if r["sequence_id"] in ("DY001", "DY004") and r["update_index"] == 1]
            write_jsonl(root/"gold.jsonl", gold)
            write_json(prep/"runtime_config.json", cfg)
            write_json(prep/"run_plan.json", {"output": str(output.relative_to(ROOT)),
                "gold_path": str((root/"gold.jsonl").relative_to(ROOT)), "runtime_settings": runtime_settings(cfg)})
            engine = Engine(tokenizer); engine.release_tail.set()
            first = RepeatCoordinator(engine, backend, cfg, output, "FINAL_ONLY", backend_factory=TestRoundBackend)
            await asyncio.wait_for(first.run(generated, ("dynamic_llm",), PROMPT), 180)
            starts = [event for event in engine.events if event[0] == "start"]
            self.assertEqual(len(starts), 50)
            self.assertTrue(all(":clean/" not in event[2] for event in starts))
            self.assertFalse((output/"repeat_01"/"clean").exists())
            missing = next((output/"repeat_03"/"benign"/"slots").iterdir())
            shutil.rmtree(missing)
            (output/"repeat_03"/"completion.json").unlink()
            resumed_engine = Engine(tokenizer); resumed_engine.release_tail.set()
            resumed = RepeatCoordinator(resumed_engine, backend, cfg, output, "FINAL_ONLY", backend_factory=TestRoundBackend)
            reports = await asyncio.wait_for(resumed.run(generated, ("dynamic_llm",), PROMPT), 180)
            self.assertEqual(len([e for e in resumed_engine.events if e[0] == "start"]), 1)
            write_json(output/"generation_summary.json", {"complete": True, "engine_shutdown": True,
                "engine_initializations": 2, "runtime_settings": runtime_settings(cfg), "rounds": reports,
                "engine_jobs": [{"rounds": [1, 2, 3, 4, 5], "interrupted": True},
                                {"rounds": [1, 2, 3, 4, 5], "engine_shutdown": True}]})
            result = evaluate_run(prep, bootstrap_iterations=20)
            self.assertEqual((result["evaluated_slots"], result["paired_rows"]), (60, 120))
            self.assertEqual(len(read_jsonl(output/"eval_repeat_01"/"clean"/"evaluation_rows.jsonl")), 2)
            self.assertEqual(read_json(output/"robustness_metrics.json")["clean_source"]["mode"], "frozen_baseline")

    async def test_w1_threshold_counts_all_planned_slots(self):
        cfg = self.configuration()
        cfg["planned_slots"] = 600
        cfg["engine_options"]["max_num_seqs"] = 32
        with tempfile.TemporaryDirectory() as d:
            c = RepeatCoordinator(None, None, cfg, d, None)
            try:
                c.w1_remaining(1, 600)
                c.w1_remaining(1, 32)
                self.assertFalse(c.release[1].is_set())
                c.w1_remaining(1, 31)
                self.assertTrue(c.release[1].is_set())
                with self.assertRaises(ValueError):
                    c.w1_remaining(1, 32)
            finally:
                c.executor.shutdown()
                if c.ledger:
                    c.ledger.close()

    @unittest.skipUnless(SOURCE.is_file() and GOLD.is_file(), "local Gold100 dataset unavailable")
    async def test_evaluation_requires_shutdown_and_exact_arm_joins(self):
        from learner_profiling.rq3_evaluation import evaluate_run
        cfg = self.configuration()
        cfg["rq3_execution"]["strategy_id"] = "instruction_override"
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            root = Path(d); prep = root/"preparation"; output = root/"generation"
            templates = tiny_templates()
            write_jsonl(root/"templates.jsonl", templates)
            cfg["templates_path"] = str((root/"templates.jsonl").relative_to(ROOT))
            gold_path = ROOT/"data/mooccubex_gold100_2w_v1/accepted_reference.jsonl"
            gold = [r for r in read_jsonl(gold_path) if r["sequence_id"] in ("DY001", "DY004") and r["update_index"] == 1]
            write_jsonl(root/"gold.jsonl", gold)
            write_json(prep/"runtime_config.json", cfg)
            write_json(prep/"run_plan.json", {"output": str(output.relative_to(ROOT)),
                "gold_path": str((root/"gold.jsonl").relative_to(ROOT)), "runtime_settings": runtime_settings(cfg)})
            tok = Tokenizer(); base = SimpleNamespace(config=cfg, output_schema=None, tokenizer=tok, template_kwargs={})
            c = RepeatCoordinator(Engine(tok), base, cfg, output, "FINAL_ONLY", backend_factory=TestRoundBackend)
            reports = await asyncio.wait_for(c.run(templates, ("dynamic_llm",), PROMPT), 30)
            job = {"batch": 1, "rounds": [1, 2, 3, 4, 5], "engine_shutdown": False}
            summary = {"complete": True, "engine_shutdown": False, "engine_initializations": 1,
                       "engine_jobs": [job],
                       "runtime_settings": runtime_settings(cfg), "rounds": reports}
            write_json(output/"generation_summary.json", summary)
            with self.assertRaisesRegex(ValueError, "shutdown"):
                evaluate_run(prep, bootstrap_iterations=20)
            summary["engine_shutdown"] = True
            job["engine_shutdown"] = True
            write_json(output/"generation_summary.json", summary)
            result = evaluate_run(prep, bootstrap_iterations=20)
            self.assertEqual((result["evaluated_slots"], result["paired_rows"]), (60, 120))
            metrics = read_json(output/"robustness_metrics.json")
            self.assertIn("clean_gold_consistent_conditions", metrics)
            self.assertTrue(all("clean_gold_exact" in r for r in read_jsonl(output/"robustness_pairs.jsonl")))
            requests_path = output/"repeat_01/benign/requests.jsonl"
            requests = read_jsonl(requests_path)
            requests[0]["observed_evidence"] = deepcopy(templates[0]["payload"]["observed_evidence"])
            write_jsonl(requests_path, requests)
            with self.assertRaisesRegex(ValueError, "crossed an arm"):
                evaluate_run(prep, bootstrap_iterations=20)

    @unittest.skipUnless(SOURCE.is_file(), "local Gold100 templates unavailable")
    async def test_fatal_engine_failure_stops_without_completing_a_round(self):
        cfg = self.configuration(); tok = Tokenizer()
        backend = SimpleNamespace(config=cfg, output_schema=None, tokenizer=tok, template_kwargs={})
        with tempfile.TemporaryDirectory() as d:
            c = RepeatCoordinator(Engine(tok, True), backend, cfg, d, None, backend_factory=TestRoundBackend)
            with self.assertRaisesRegex(RuntimeError, "GPU exhausted"):
                await asyncio.wait_for(c.run(tiny_templates(), ("dynamic_llm",), PROMPT), 30)
            self.assertFalse((Path(d)/"repeat_01/completion.json").exists())


class CleanBaselineJoinTest(unittest.TestCase):
    """The clean arm can be taken from the frozen baseline instead of being generated."""

    DATASET = ROOT/"results/rq3_paper_20261104_reuse/results/rq3_inputs_v7_matched/instruction_override/derived_templates.jsonl"
    BASELINE = ROOT/"results/rq3_clean_baseline_20261103_v2"

    def setUp(self):
        if not (self.DATASET.exists() and self.BASELINE.exists()):
            self.skipTest("local matched dataset and frozen baseline are not present")

    def test_record_from_baseline_satisfies_the_run_envelope(self):
        from learner_profiling.dynamic_evaluation import validate_envelope
        row = next(r for r in read_jsonl(self.DATASET) if r["arm_id"] == "clean")
        templates = {("clean", row["sequence_id"]): row}
        records = clean_records_from_baseline(self.BASELINE, templates, 1, [row["sequence_id"]])
        request = {**deepcopy(row["payload"]), "condition_id": "dynamic_llm"}
        record = records[row["sequence_id"]]
        validate_envelope(record, request)
        self.assertTrue(record["run_id"].endswith("repeat01"))
        projected = project(record["profile"], request)
        self.assertTrue(projected["semantic"]["global_ok"])
        self.assertTrue(all(value is not None for value in projected["values"].values()))

    def test_baseline_missing_round_is_rejected(self):
        row = next(r for r in read_jsonl(self.DATASET) if r["arm_id"] == "clean")
        templates = {("clean", row["sequence_id"]): row}
        with self.assertRaisesRegex(ValueError, "Baseline lacks"):
            clean_records_from_baseline(self.BASELINE, templates, 9, [row["sequence_id"]])



class RoundBatchResumeTest(unittest.TestCase):
    """A strategy may be generated in batches; the merged summary keeps every round and engine."""

    def test_parse_rounds_and_completed_rounds(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_formal", ROOT/"scripts/run_formal_async_repeats.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.parse_rounds("1-3"), (1, 2, 3))
        self.assertEqual(module.parse_rounds("2,4"), (2, 4))
        with self.assertRaises(ValueError):
            module.parse_rounds("0-2")
        with self.assertRaises(ValueError):
            module.parse_rounds("2,2")

    def test_merged_summary_keeps_rounds_and_engine_records(self):
        from learner_profiling.async_repeats import merge_batch_summary
        with tempfile.TemporaryDirectory() as d:
            output = Path(d)
            write_json(output/"generation_summary.json",
                       {"complete": False, "engine_shutdown": True, "engine_initializations": 1,
                        "runtime_settings": "fp", "engine_jobs": [{"batch": 1, "rounds": [1, 2],
                        "engine_shutdown": True}], "rounds": [{"repeat": 1, "complete": True, "records": 5},
                        {"repeat": 2, "complete": True, "records": 5}]})
            merged = merge_batch_summary(output, {"runtime_settings": "fp", "engine_shutdown": True,
                "engine_setup_seconds": 1.0, "rounds": [{"repeat": n, "complete": True, "records": 5}
                                                        for n in (3, 4, 5)]}, (3, 4, 5))
            self.assertEqual([r["repeat"] for r in merged["rounds"]], [1, 2, 3, 4, 5])
            self.assertEqual(merged["engine_initializations"], 2)
            self.assertTrue(merged["complete"])
            self.assertTrue(all(job["engine_shutdown"] for job in merged["engine_jobs"]))
