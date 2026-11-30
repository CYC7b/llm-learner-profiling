"""Run real durable W1/W2 replays with controlled asynchronous engine outputs."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import re
from types import SimpleNamespace
import tempfile
import threading
import unittest

from learner_profiling.async_repeats import POLICY_PATH, RepeatCoordinator, RoundBackend, validate_policy
from learner_profiling.dynamic_offline import offline_profile
from learner_profiling.dynamic_synthetic import PROMPT
from learner_profiling.io import ROOT, encode, read_json, read_jsonl
from learner_profiling.synthetic import runtime_settings


def config():
    return {"run_id": "async_test", "repeats": 5, "seed": 20261004, "temperature": 0,
            "top_p": 1, "max_tokens": 4096, "max_model_len": 200000, "batch_size": 2,
            "planned_sequences": 5, "planned_slots": 10, "conditions": ["dynamic_llm"],
            "profiling_execution": read_json(POLICY_PATH), "engine_options": {"max_num_seqs": 3,
                "enable_prefix_caching":True,"enable_chunked_prefill":True}}


class Tokenizer:
    def __init__(self):
        self.requests = {}
    def apply_chat_template(self, messages, **kwargs):
        request = json.loads(messages[-1]["content"])
        for key in ("stage1_engagement_mechanical", "stage1_mastery_mechanical", "stage1_kw_mechanical"):
            request.pop(key, None)
        key = len(self.requests)+1
        self.requests[key] = request
        return [key]


class TestRoundBackend(RoundBackend):
    def _sampling_params_for_messages(self, messages, config):
        return SimpleNamespace(seed=config["seed"], max_tokens=config["max_tokens"], output_kind=None)
    def _pack_output(self, output, config):
        return {"text": output.text, "raw_text": output.text, "reasoning": None, "finish_reason": "stop"}


class FakeEngine:
    def __init__(self, tokenizer, *, fail=False):
        self.tokenizer, self.fail = tokenizer, fail
        self.tail_release = asyncio.Event()
        self.capacity = asyncio.Semaphore(3)
        self.events, self.salts, self.seeds, self.windows = [], {}, [], {}
        # A held request finishes only once another student's W2 is on the engine.
        self.second_week_started = asyncio.Event()
        self.active, self.peak, self.cancelled = 0, 0, 0
    async def generate(self, prompt, params, request_id):
        repeat = int(re.search(r":r(\d+):", request_id)[1])
        request = self.tokenizer.requests[prompt["prompt_token_ids"][0]]
        window = request["annotation_item"]
        self.events.append(("submitted", repeat, window))
        self.salts.setdefault(repeat, set()).add(prompt["cache_salt"])
        self.seeds.append(params.seed)
        if repeat==2 and request["update_index"]==1:
            self.tail_release.set()
        if repeat==1 and window=="DY001_W2":
            self.second_week_started.set()
        async with self.capacity:
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                if self.fail:
                    class OutOfMemoryError(RuntimeError):pass
                    raise OutOfMemoryError("GPU exhausted")
                if repeat==1 and window=="DY005_W2":
                    await asyncio.wait_for(self.tail_release.wait(),10)
                if repeat==1 and window=="DY004_W1":
                    await asyncio.wait_for(self.second_week_started.wait(),10)
                await asyncio.sleep(0.005)
                if request["update_index"]==2:
                    self.windows.setdefault(repeat,[]).append(request)
                    inherited = request["previous_profile"]["profile"]["engagement"]["rationale"]
                    if not inherited.startswith(f"repeat {repeat}:"):
                        raise AssertionError("Cross-round previous profile")
                profile = offline_profile(request)
                profile["engagement"]["rationale"] = f"repeat {repeat}: independent profile"
                self.events.append(("finished", repeat, window))
                yield SimpleNamespace(finished=True,outputs=[SimpleNamespace(text=encode(profile),token_ids=[1,2,3])],
                                      num_cached_tokens=request["update_index"]-1)
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
            finally:
                self.active -= 1


TEMPLATES = ROOT/"data/mooccubex_gold100_2w_v1/inputs/profiler_request_templates.jsonl"
GOLD = ROOT/"data/mooccubex_gold100_2w_v1/accepted_reference.jsonl"


@unittest.skipUnless(TEMPLATES.is_file(), "local Gold100 templates unavailable")
class AsyncFormalRepeatTests(unittest.IsolatedAsyncioTestCase):
    def templates(self):
        return [row for row in read_jsonl(TEMPLATES)
                if row["sequence_id"] in {f"DY{n:03d}" for n in range(1,6)}]

    async def exercise(self, root, *, fail=False):
        cfg = config()
        tokenizer = Tokenizer()
        base = SimpleNamespace(config=cfg,output_schema=None,tokenizer=tokenizer,template_kwargs={})
        engine = FakeEngine(tokenizer,fail=fail)
        coordinator = RepeatCoordinator(engine,base,cfg,root,"FINAL_ONLY",backend_factory=TestRoundBackend)
        result = await asyncio.wait_for(coordinator.run(self.templates(),("dynamic_llm",),
                                                       PROMPT),30)
        return engine,coordinator,result

    async def test_five_real_replays_pipeline_students_without_cross_round_history_or_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            engine,coordinator,reports = await self.exercise(root)
            self.assertEqual(len(reports),5)
            self.assertLessEqual(engine.peak,3)
            self.assertEqual(engine.active,0)
            self.assertEqual(set(engine.seeds),{20261004})
            self.assertEqual(len({next(iter(s)) for s in engine.salts.values()}),5)
            self.assertTrue(all(len(s)==1 for s in engine.salts.values()))
            next_w1 = min(i for i,e in enumerate(engine.events) if e[0]=="submitted" and e[1]==2 and e[2].endswith("_W1"))
            old_tail = engine.events.index(("finished",1,"DY005_W2"))
            self.assertLess(next_w1,old_tail)
            # No cohort-wide barrier: DY001's W2 ran while DY004's W1 was still generating.
            self.assertLess(engine.events.index(("submitted",1,"DY001_W2")),
                            engine.events.index(("finished",1,"DY004_W1")))
            for repeat in range(1,6):
                for sequence in (f"DY{n:03d}" for n in range(1,6)):
                    self.assertLess(engine.events.index(("finished",repeat,f"{sequence}_W1")),
                                    engine.events.index(("submitted",repeat,f"{sequence}_W2")))
                records = read_jsonl(root/f"repeat_{repeat:02d}/run_records.jsonl")
                requests = read_jsonl(root/f"repeat_{repeat:02d}/requests.jsonl")
                self.assertEqual(len(records),10)
                self.assertTrue(all(r["terminal_status"]=="success" for r in records))
                by_slot = {(r["sequence_id"],r["update_index"]):r for r in records}
                for request in requests:
                    if request["update_index"]==2:
                        first = by_slot[(request["sequence_id"],1)]
                        self.assertEqual(request["previous_profile"]["profile"],first["profile"])
                        self.assertIn(f"_repeat{repeat:02d}",first["run_id"])
                self.assertFalse((root/f"eval_repeat_{repeat:02d}").exists())
            self.assertFalse(coordinator.requests)
            events=read_jsonl(root/"schedule_events.jsonl")
            for event in events:
                if event["event"]=="next_repeat_released" and event["reason"]=="w2_tail":
                    self.assertLessEqual(event["w2_remaining"],2)
            self.assertEqual([e["w2_slots"] for e in events if e["event"]=="round_planned"],[5]*5)
            finished = [e for e in events if e["event"]=="request_finished"]
            self.assertTrue(all(e["prompt_tokens"]==1 for e in finished))
            self.assertEqual(sorted(e["cached_prompt_tokens"] for e in finished),[0]*25+[1]*25)
            timing = read_json(root/"timing_repeat_01.json")
            self.assertEqual((timing["prompt_tokens"],timing["cached_prompt_tokens"]),(10,5))
            self.assertTrue((root/"repeat_01/manifest.json").exists())
            self.assertEqual(read_json(root/"repeat_01/manifest.json")["schedule"],"per_sequence")

    async def test_fatal_engine_error_stops_pipeline_without_completed_round(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError,"GPU exhausted"):
                await self.exercise(root,fail=True)
            self.assertFalse((root/"repeat_01/completion.json").exists())
            self.assertFalse((root/"repeat_02").exists())

    async def test_next_round_is_released_once_unfinished_w2_reach_the_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = config()
            base = SimpleNamespace(config=cfg,output_schema=None,tokenizer=Tokenizer(),template_kwargs={})
            coordinator = RepeatCoordinator(None,base,cfg,directory,"FINAL_ONLY",
                                            backend_factory=TestRoundBackend)
            for count in (5,4,3):
                coordinator.w2_remaining(1,count)
                self.assertFalse(coordinator.release[1].is_set())
            coordinator.w2_remaining(1,2)
            self.assertTrue(coordinator.release[1].is_set())
            coordinator.w2_remaining(1,1)
            coordinator.executor.shutdown()
            coordinator.ledger.close()
            events = read_jsonl(Path(directory)/"schedule_events.jsonl")
            self.assertEqual([(e["event"],e.get("w2_slots"),e.get("w2_remaining")) for e in events],
                             [("round_planned",5,None),("next_repeat_released",None,2)])

    async def test_terminal_engine_failures_count_toward_the_w2_tail(self):
        class ContextEngine:
            async def generate(self, prompt, params, request_id):
                raise ValueError("Prompt is longer than the model's context length")
                yield
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = config()
            tokenizer = Tokenizer()
            base = SimpleNamespace(config=cfg,output_schema=None,tokenizer=tokenizer,template_kwargs={})
            coordinator = RepeatCoordinator(ContextEngine(),base,cfg,root,"FINAL_ONLY",
                                            backend_factory=TestRoundBackend)
            reports = await asyncio.wait_for(coordinator.run(self.templates(),("dynamic_llm",),
                                                             PROMPT),30)
            self.assertEqual([r["terminal_status"] for r in reports],[{"runtime_failure":10}]*5)
            self.assertEqual(coordinator.remaining,{n:0 for n in range(1,6)})

    async def test_event_ledger_fsyncs_at_schedule_points_not_per_request(self):
        from unittest.mock import Mock, patch
        with tempfile.TemporaryDirectory() as directory, \
                patch("learner_profiling.async_repeats.os", SimpleNamespace(fsync=Mock())) as os_stub:
            root = Path(directory)
            await self.exercise(root)
            events = read_jsonl(root/"schedule_events.jsonl")
            per_request = sum(e["event"].startswith("request_") for e in events)
            durable = sum(e["event"] in ("round_planned","next_repeat_released","repeat_completed") for e in events)
            self.assertGreater(per_request, durable)
            # Schedule points plus the final sync at shutdown; never one per request.
            self.assertEqual(os_stub.fsync.call_count, durable+1)


class EngineMetricsTests(unittest.TestCase):
    def test_snapshot_is_recorded_and_a_reader_failure_never_raises(self):
        import sys
        from unittest.mock import patch
        from learner_profiling.async_repeats import engine_metrics
        metric = SimpleNamespace(name="vllm:num_preemptions", labels={"engine": "0"}, value=3)
        reader = SimpleNamespace(get_metrics_snapshot=lambda: [metric])
        with patch.dict(sys.modules, {"vllm": SimpleNamespace(), "vllm.v1": SimpleNamespace(),
                                      "vllm.v1.metrics": SimpleNamespace(), "vllm.v1.metrics.reader": reader}):
            self.assertEqual(engine_metrics(), [{"name": "vllm:num_preemptions", "labels": {"engine": "0"},
                                                 "value": "3"}])
        def broken():
            raise RuntimeError("no registry")
        with patch.dict(sys.modules, {"vllm.v1.metrics.reader": SimpleNamespace(get_metrics_snapshot=broken)}):
            self.assertIn("no registry", engine_metrics()[0]["error"])


class PolicyTests(unittest.TestCase):
    def test_cpu_evaluation_is_blocked_before_complete_generation_and_shutdown(self):
        from unittest.mock import patch
        from scripts import evaluate_formal_async_repeats as evaluate
        for report in ({"complete":False,"engine_shutdown":True},
                       {"complete":True,"engine_shutdown":False}):
            with patch.object(evaluate,"verify"),patch.object(evaluate,"read_json",
                    side_effect=[{"output":"dummy"},report,{}]),patch.object(evaluate.subprocess,"run") as invoke,\
                    patch("sys.argv",["evaluate","--preparation","dummy"]):
                with self.assertRaisesRegex(ValueError,"all five rounds"):
                    evaluate.main()
                invoke.assert_not_called()
    @unittest.skipUnless(TEMPLATES.is_file() and GOLD.is_file(), "local Gold100 dataset unavailable")
    def test_new_preparation_preserves_model_task_and_concurrency(self):
        from scripts.prepare_formal_async_repeats import prepare,verify
        # The current source-identical c32 Gold100 input configuration.
        source=ROOT/"results/pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/runtime_config.json"
        original=read_json(source)
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            prep=Path(directory)/"preparation"
            result=prepare(source,prep,"test_future_async",None)
            self.assertTrue(result["passed"])
            config_new=read_json(prep/"runtime_config.json")
            for key in ("seed","prompt_path","max_tokens","thinking_token_budget",
                        "max_model_len","engine_options","batch_size","templates_path"):
                self.assertEqual(config_new[key],original[key])
            self.assertEqual(read_json(prep/"run_plan.json")["walltime"],
                             read_json(source.parent/"run_plan.json")["walltime"])
            self.assertEqual(config_new["templates_path"],
                             "data/mooccubex_gold100_2w_v1/inputs/profiler_request_templates.jsonl")
            self.assertEqual((config_new["planned_sequences"], config_new["planned_slots"]), (100, 200))
            plan = read_json(prep/"run_plan.json")
            self.assertEqual((plan["sequences_per_repeat"], plan["slots_per_repeat"]), (100, 200))
            self.assertEqual(plan["gold_path"], "data/mooccubex_gold100_2w_v1/accepted_reference.jsonl")
            from learner_profiling.async_repeats import policy_for
            self.assertEqual(config_new["profiling_execution"], policy_for("two_week"))
            if original.get("profiling_execution") != policy_for("two_week"):
                self.assertNotEqual(runtime_settings(config_new),runtime_settings(original))
            else:
                self.assertEqual(runtime_settings(config_new),runtime_settings(original))
            self.assertTrue(verify(prep)["passed"])
            with self.assertRaises(ValueError):prepare(source,prep,"test_future_async",None)

    def test_model_bootstrap_and_overlay_are_scoped_to_generation(self):
        from scripts.launch_formal_async_repeats import generation_environment
        parent={"GPTOSS_A100_FP8_COMPAT_028":"1","GEMMA_A100_FP8_COMPAT_028":"1",
                "CUDA_LAUNCH_BLOCKING":"1","PYTHONPATH":"/old/overlay"}
        plain=generation_environment({"unified_runtime":{}},ROOT/"prep",parent)
        self.assertEqual(plain["PYTHONPATH"],str(ROOT))
        self.assertNotIn("GPTOSS_A100_FP8_COMPAT_028",plain)
        self.assertNotIn("GEMMA_A100_FP8_COMPAT_028",plain)
        self.assertNotIn("CUDA_LAUNCH_BLOCKING",plain)
        for key,var in (("gptoss_a100","GPTOSS_A100_FP8_COMPAT_028"),("gemma_a100","GEMMA_A100_FP8_COMPAT_028")):
            env=generation_environment({"unified_runtime":{key:{"pinned":True}}},ROOT/"prep",parent)
            self.assertEqual(env[var],"1")
        env=generation_environment({"unified_runtime":{"attention_experiment":{
            "flashinfer_candidate":{"overlay":"/new/flashinfer"}}}},ROOT/"prep",parent)
        self.assertTrue(env["PYTHONPATH"].startswith("/new/flashinfer:"))
        scan=generation_environment({"unified_runtime":{"thinking_budget_scan":{"pinned":True}}},ROOT/"prep",
                                    {**parent,"THINKING_BUDGET_SCAN_028_ACTIVE":"1"})
        self.assertEqual(scan["THINKING_BUDGET_SCAN_028"],"1")
        self.assertTrue(scan["PYTHONPATH"].startswith(str(ROOT/"runtime_patches/thinking_budget_scan_028")))
        self.assertNotIn("THINKING_BUDGET_SCAN_028",plain)
        self.assertNotIn("THINKING_BUDGET_SCAN_028_ACTIVE",scan)  # set only by the bootstrap itself
        with self.assertRaises(ValueError):
            generation_environment({"unified_runtime":{"thinking_budget_scan":{"pinned":True},"gemma_a100":{"pinned":True}}},ROOT/"prep",parent)

    def test_policy_is_part_of_runtime_settings_and_cannot_be_silently_disabled(self):
        cfg = config()
        old = deepcopy(cfg); old.pop("profiling_execution")
        self.assertNotEqual(runtime_settings(cfg),runtime_settings(old))
        for change in ({"prefix_cache_isolation":"none"},{"engine_initializations":5},
                       {"within_repeat_order":"all_w1_persisted_before_w2"},
                       {"next_repeat_w2_remaining_threshold":23}):
            bad = deepcopy(cfg);bad["profiling_execution"].update(change)
            with self.assertRaises(ValueError):validate_policy(bad)
    def test_overlap_threshold_respects_experiments_global_concurrency(self):
        cfg = config()
        for concurrency, threshold in ((1,0),(3,2),(16,15),(24,23),(32,31),(48,47),(64,63)):
            cfg["engine_options"]["max_num_seqs"] = concurrency
            self.assertEqual(validate_policy(cfg),threshold)


if __name__=="__main__":
    unittest.main()
