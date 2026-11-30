"""One asynchronous engine for five durable profiling replays.

The existing synchronous runner owns per-round state and files. Each round runs
in its own CPU thread, bridging generation to one event loop/AsyncLLM. We never
invoke LLM.generate concurrently or transfer a previous profile across rounds.
Inside a round each student's W2 waits only for that student's own persisted W1.
"""
import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
import os
from pathlib import Path
import threading
import time

from .backends import VLLMBackend, flat_token_ids, translate_engine_error
from .dynamic_runner import run
from .io import ROOT, encode, read_json, read_jsonl, write_json

POLICY_PATH = ROOT / "configs/formal_repeats_policy.json"
# Policy v3 (2026-10-09): release the next round once this round can no longer fill the engine.
RELEASE_RULE = "max_num_seqs_minus_1"
# The runner schedule this module implements; the frozen policy must name the same one.
WITHIN_REPEAT_ORDER = "own_w1_persisted_before_own_w2"
# vLLM 0.28 reports the method it resolved, which can differ from the requested name.
# Job 485384: GPT-OSS requested "mxfp4" and vLLM reported "gpt_oss_mxfp4" for the same weights.
QUANTIZATION_ALIASES = {"gpt_oss_mxfp4": "mxfp4"}


def check_attention_environment(config):
    from importlib.metadata import version
    experiment = config.get("unified_runtime",{}).get("attention_experiment",{})
    expected = experiment.get("flashinfer_version",read_json(ROOT/"configs/unified_runtime.json")["pins"]["flashinfer-python"])
    if version("flashinfer-python")!=expected:
        raise ValueError("Installed FlashInfer differs from the frozen model variant")
    candidate = experiment.get("flashinfer_candidate")
    if candidate:
        import flashinfer
        overlay = Path(candidate["overlay"]).resolve()
        if not Path(flashinfer.__file__).resolve().is_relative_to(overlay):
            raise ValueError("FlashInfer candidate did not load from its isolated overlay")
    return {"flashinfer_version":expected,"candidate_verified":bool(candidate)}


def policy_for(workload="two_week"):
    catalog = read_json(POLICY_PATH)
    if workload == "two_week":
        return {k: v for k, v in catalog.items() if k != "workloads"}
    if workload != "rq3_w1":
        raise ValueError(f"Unknown formal workload: {workload}")
    return catalog["workloads"][workload]


def validate_policy(config):
    workload = config.get("workload", "two_week")
    policy = policy_for(workload)
    frozen = config.get("profiling_execution", {})
    # The catalog's capability metadata is not part of the historical v3 schedule.
    frozen = {k: v for k, v in frozen.items() if k != "workloads"}
    if frozen != policy or config.get("repeats") != 5:
        raise ValueError("Future five-round profiling requires the frozen asynchronous policy")
    if workload == "two_week" and policy["within_repeat_order"] != WITHIN_REPEAT_ORDER:
        raise ValueError("Frozen policy names a round schedule this code does not run")
    if policy.get("next_repeat_w2_remaining_threshold", policy.get("next_repeat_w1_remaining_threshold")) != RELEASE_RULE:
        raise ValueError("Frozen policy names a release rule this code does not run")
    if config.get("temperature", 0) != 0:
        raise ValueError("Five-round replay requires temperature=0 and the same explicit seed")
    concurrency = config["engine_options"]["max_num_seqs"]
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("Freeze positive global engine concurrency")
    options = config["engine_options"]
    if (options.get("enable_prefix_caching") is not True or options.get("enable_chunked_prefill") is not True
            or options.get("enforce_eager",False)):
        raise ValueError("Future formal profiling retains prefix caching, chunked prefill and CUDA graphs")
    # Each unfinished sequence holds at most one request, so below max_num_seqs unfinished
    # W2 slots this round alone leaves engine capacity idle.
    return concurrency - 1


class RoundBackend(VLLMBackend):
    """Local tokenizer/parser/parameter caches; the shared engine lives on the event loop."""
    def __init__(self, coordinator, repeat):
        # Validation and tokenizer loading happened exactly once in the shared backend.
        base = coordinator.backend
        self.config, self.output_schema = base.config, base.output_schema
        self.tokenizer, self.template_kwargs = base.tokenizer, dict(base.template_kwargs)
        self._token_memo, self._sampling_params, self._reasoning_parser = {}, None, None
        self.coordinator, self.repeat = coordinator, repeat
        # Deliberately no self.engine: the synchronous LLM path must stay unreachable here.

    # The fast tokenizer is shared by every round thread; Harmony constraints and
    # output channel splitting also use it, so all of its users take the same lock.
    def tokens(self, messages):
        with self.coordinator.tokenizer_lock:
            return super().tokens(messages)

    def _sampling_params_for_messages(self, messages, config):
        with self.coordinator.tokenizer_lock:
            return super()._sampling_params_for_messages(messages, config)

    def _pack_output(self, output, config):
        with self.coordinator.tokenizer_lock:
            return super()._pack_output(output, config)

    def w2_remaining(self, count):
        self.coordinator.loop.call_soon_threadsafe(self.coordinator.w2_remaining, self.repeat, count)

    def w1_remaining(self, count):
        self.coordinator.loop.call_soon_threadsafe(self.coordinator.w1_remaining, self.repeat, count)

    def prefix_tokens(self, messages):
        """The tokens of messages already in the conversation, without a generation prompt."""
        with self.coordinator.tokenizer_lock:
            return flat_token_ids(self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False, **self.template_kwargs))

    def submit(self, messages, window_id, config):
        """Hand one request to the shared engine; the round thread collects it later."""
        ids = self.tokens(messages)
        if config.get("w1_prefix_reuse") and len(messages) == 4:
            # A W2 turn is only worth its extra length if its tokens extend the W1 prompt's.
            prefix = self.prefix_tokens(messages[:2])
            if ids[:len(prefix)] != prefix:
                raise ValueError(f"{window_id}: W2 tokens do not begin with the W1 request tokens")
        if len(ids) + config["max_tokens"] > config["max_model_len"]:
            future = Future()
            future.set_result({"failure": {"code": "context_length_exceeded",
                "message": "Actual request exceeds context limit"}, "retryable": False})
            return future
        params = deepcopy(self._sampling_params_for_messages(messages, config))
        # FINAL_ONLY preserves the complete token list/reasoning, not just a delta.
        params.output_kind = self.coordinator.final_output_kind
        if params.seed != config["seed"]:
            raise ValueError("Every request must carry the unchanged frozen seed")
        return asyncio.run_coroutine_threadsafe(
            self.coordinator.generate_one(self.repeat, window_id, ids, params), self.coordinator.loop)

    def collect(self, future, config):
        # Output decoding stays on the round thread, never on the loop feeding the engine.
        outcome = future.result()
        return {"response": self._pack_output(outcome["output"], config)} if "output" in outcome else outcome


class RepeatCoordinator:
    def __init__(self, engine, backend, config, output, final_output_kind, *, runner=run,
                 backend_factory=RoundBackend, start_round=1, session_id=None):
        self.engine, self.backend, self.config = engine, backend, config
        self.output = Path(output)
        self.final_output_kind, self.runner, self.backend_factory = final_output_kind, runner, backend_factory
        self.session_id = session_id
        self.loop = asyncio.get_running_loop()
        self.tokenizer_lock = threading.RLock()
        self.threshold = validate_policy(config)
        self.release = [asyncio.Event() for _ in range(5)]
        self.release[start_round-1].set()
        self.remaining = {}
        self.serial, self.stopping = 0, False
        self.fatal_error = None
        self.requests = set()
        self.cpu_jobs = []
        self.executor = ThreadPoolExecutor(max_workers=5, thread_name_prefix="profiling-round")
        self.capacity = asyncio.Semaphore(config["engine_options"]["max_num_seqs"])
        self.event_path = self.output / "schedule_events.jsonl"
        self.ledger = None
        self.timings = {n: {"requests": 0, "output_tokens": 0, "request_seconds_sum": 0.0,
                            "prompt_tokens": 0, "cached_prompt_tokens": 0} for n in range(1, 6)}

    def event(self, kind, *, durable=False, **fields):
        # Only called on the coordinator's event loop; never concurrent ledger writes.
        # Per-request rows are flushed only: an fsync per request would stall the loop
        # that feeds the engine. Timestamps are taken here, not when bytes reach disk.
        if self.ledger is None:
            self.event_path.parent.mkdir(parents=True, exist_ok=True)
            self.ledger = self.event_path.open("a", encoding="utf-8")
        self.ledger.write(encode({"event": kind, "session_id": self.session_id,
                                  "monotonic_seconds": time.monotonic(), **fields}) + "\n")
        self.ledger.flush()
        if durable:
            self.sync_events()

    def sync_events(self):
        if self.ledger is not None:
            self.ledger.flush()
            os.fsync(self.ledger.fileno())

    def release_next(self, repeat, reason):
        if repeat < 5 and not self.stopping and not self.release[repeat].is_set():
            self.event("next_repeat_released", repeat=repeat, next_repeat=repeat+1, reason=reason,
                       **{("w1_remaining" if self.config.get("workload") == "rq3_w1" else "w2_remaining"):
                          self.remaining.get(repeat)}, durable=True)
            self.release[repeat].set()

    def w2_remaining(self, repeat, count):
        """The round runner's count of W2 slots not yet terminal, submitted or not.

        Each unfinished sequence holds at most one request, so at or below the
        threshold this round alone can no longer fill the engine's concurrency.
        """
        if self.stopping:
            return
        if repeat not in self.remaining:
            self.event("round_planned", repeat=repeat, w2_slots=count, durable=True)
        self.remaining[repeat] = count
        if count <= self.threshold:
            self.release_next(repeat, "w2_tail")

    def w1_remaining(self, repeat, count):
        if self.stopping:
            return
        if self.config.get("workload") != "rq3_w1":
            raise ValueError("W1 tail reporting belongs to rq3_w1 only")
        previous = self.remaining.get(repeat)
        if type(count) is not int or count < 0 or (previous is not None and count > previous):
            raise ValueError("Invalid W1 nonterminal slot count")
        if previous is None:
            if count != self.config["planned_slots"]:
                raise ValueError("W1 counter must include every planned arm slot")
            self.event("round_planned", repeat=repeat, w1_slots=count, durable=True)
        self.remaining[repeat] = count
        if count <= self.threshold:
            self.release_next(repeat, "w1_tail")

    async def limited_request(self, *args):
        async with self.capacity:
            if self.stopping:
                raise RuntimeError(f"Profiling stopped after a fatal error: {self.fatal_error}") from self.fatal_error
            return await self.one_request(*args)

    async def one_request(self, repeat, window, ids, params):
        self.serial += 1
        request_id = f"{self.config['run_id']}:r{repeat:02d}:{window}:a{self.serial}"
        salt = f"{self.config['run_id']}:repeat_{repeat:02d}"
        started, final = time.monotonic(), None
        self.event("request_submitted", repeat=repeat, request_id=request_id, window_id=window,
                   cache_salt=salt, seed=params.seed)
        try:
            async for result in self.engine.generate({"prompt_token_ids": ids, "cache_salt": salt},
                                                     params, request_id):
                if result.finished:
                    final = result
            if final is None or len(final.outputs) != 1:
                raise RuntimeError("Async engine returned no single complete output")
            row = self.timings[repeat]
            row["requests"] += 1
            row["output_tokens"] += len(final.outputs[0].token_ids)
            row["request_seconds_sum"] += time.monotonic() - started
            # Prefix-cache reuse per request (e.g. a W2 turn hitting its W1 prompt); None if unreported.
            cached = getattr(final, "num_cached_tokens", None)
            row["prompt_tokens"] += len(ids)
            if cached is not None:
                row["cached_prompt_tokens"] += cached
            self.event("request_finished", repeat=repeat, request_id=request_id,
                       seconds=time.monotonic()-started, output_tokens=len(final.outputs[0].token_ids),
                       prompt_tokens=len(ids), cached_prompt_tokens=cached)
            return {"output": final.outputs[0]}
        except Exception as error:
            # Never recover a dead/failed engine by constructing another one.
            translated = translate_engine_error(error)
            if translated is None or translated.code == "gpu_oom":
                if self.config.get("workload") == "rq3_w1":
                    self.fatal_error = self.fatal_error or error
                    self.stopping = True
                raise
            self.event("request_failure", repeat=repeat, request_id=request_id, code=translated.code)
            return {"failure": {"code": translated.code, "message": str(translated)},
                    "retryable": translated.retryable}

    async def generate_one(self, repeat, window, ids, params):
        if self.stopping:
            raise RuntimeError(f"Profiling stopped after a fatal error: {self.fatal_error}") from self.fatal_error
        generate = self.limited_request if self.config.get("workload") == "rq3_w1" else self.one_request
        task = asyncio.create_task(generate(repeat, window, ids, params))
        self.requests.add(task)
        try:
            return await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            self.requests.discard(task)

    async def run_repeat(self, repeat, templates, conditions, prompt):
        await self.release[repeat-1].wait()
        if self.stopping:
            return
        started = time.monotonic()
        self.event("repeat_started", repeat=repeat)
        backend = self.backend_factory(self, repeat)
        target = self.output / f"repeat_{repeat:02d}"
        if self.config.get("workload") == "rq3_w1" and (target/"completion.json").is_file():
            completion = read_json(target/"completion.json")
            manifest = read_json(target/"manifest.json")
            records = read_jsonl(target/"rq3_records.jsonl")
            if (not completion.get("complete") or completion.get("records") != self.config["planned_slots"]
                    or len(records) != self.config["planned_slots"]
                    or manifest.get("run_id") != f"{self.config['run_id']}_repeat{repeat:02d}"
                    or manifest.get("config") != self.config):
                raise ValueError("Completed RQ3 round does not match the frozen run")
            report = read_json(self.output/f"timing_repeat_{repeat:02d}.json") if (self.output/f"timing_repeat_{repeat:02d}.json").is_file() else {
                "repeat": repeat, "complete": True, "records": len(records), "recovered_after_completion": True}
            self.remaining[repeat] = 0
            self.event("repeat_recovered", repeat=repeat, durable=True)
            self.release_next(repeat, "round_complete")
            return report
        options = dict(conditions=conditions, prompt_path=prompt,
                       run_id=f"{self.config['run_id']}_repeat{repeat:02d}", schedule="per_sequence")
        runner = self.runner
        if self.config.get("workload") == "rq3_w1":
            from .rq3_runner import run_round
            runner = run_round
            options["repeat"] = repeat
        job = self.executor.submit(runner, templates, backend, deepcopy(self.config), target, **options)
        self.cpu_jobs.append(job)
        # Own these threads rather than delegating long-lived runners to asyncio's
        # default executor; wrap_future only bridges completion back to the loop.
        records = await asyncio.wrap_future(job)
        completion, manifest = read_json(target/"completion.json"), read_json(target/"manifest.json")
        expected = self.config["planned_slots"]
        manifest_slots = (manifest["planned_slots"] if self.config.get("workload") == "rq3_w1"
                          else manifest["slots_per_condition"]*len(conditions))
        if (not completion["complete"] or len(records) != expected or completion["records"] != expected
                or manifest["sequences"]+len(manifest.get("blocked_sequences",{})) != self.config["planned_sequences"]
                or manifest_slots != expected):
            raise ValueError("Round does not cover its frozen full input")
        report = {"repeat": repeat, "complete": True, "records": len(records),
                  "repeat_wall_seconds": time.monotonic()-started, **self.timings[repeat],
                  "engine_reused": repeat > 1,
                  "terminal_status": {s: sum(r["terminal_status"] == s for r in records)
                                      for s in sorted({r["terminal_status"] for r in records})}}
        write_json(self.output/f"timing_repeat_{repeat:02d}.json", report)
        self.event("repeat_completed", repeat=repeat, durable=True)
        self.release_next(repeat, "round_complete")
        return report

    async def run(self, templates, conditions, prompt, repeats=(1, 2, 3, 4, 5)):
        workers = [asyncio.create_task(self.run_repeat(n, templates, conditions, prompt)) for n in repeats]
        try:
            return await asyncio.gather(*workers)
        finally:
            self.stopping = True
            for request in list(self.requests):
                request.cancel()
            await asyncio.gather(*list(self.requests), return_exceptions=True)
            for worker in workers:
                if not worker.done():
                    worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            await asyncio.gather(*(asyncio.wrap_future(job) for job in self.cpu_jobs),
                                 return_exceptions=True)
            self.executor.shutdown(wait=True, cancel_futures=True)
            if self.ledger is not None:
                self.sync_events()
                self.ledger.close()
                self.ledger = None


def engine_metrics():
    """Read-only snapshot of vLLM's Prometheus metrics (preemptions, KV usage, prefix hits).

    A failure is recorded, never raised: measurement must not cost a generated run.
    """
    try:
        from vllm.v1.metrics.reader import get_metrics_snapshot
        return [{"name": metric.name, "labels": dict(getattr(metric, "labels", None) or {}),
                 "value": str(getattr(metric, "value", getattr(metric, "values", "")))}
                for metric in get_metrics_snapshot()]
    except Exception as error:  # noqa: BLE001 - any reader failure is only recorded
        return [{"error": repr(error)}]


async def generate_five(config, templates, output, *, rounds=(1, 2, 3, 4, 5), resume=False):
    """Construct exactly one engine, generate the requested rounds, then shut it down.

    RQ3 resumes persisted slots only after an interrupted invocation. Each engine session is recorded.
    """
    if config.get("workload") == "rq3_w1" and not config.get("rq3_execution", {}).get("formal_ready"):
        raise ValueError("Draft RQ3 inputs cannot start a model engine")
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.sampling_params import RequestOutputKind
    validate_policy(config)
    if config.get("workload") == "rq3_w1" and tuple(rounds) != (1, 2, 3, 4, 5):
        raise ValueError("RQ3 always schedules all five rounds in one job")
    attention_environment = check_attention_environment(config)
    backend = VLLMBackend(config)
    args = AsyncEngineArgs(**backend.engine_kwargs(config))
    started = time.monotonic()
    session_path = None
    if config.get("workload") == "rq3_w1":
        import uuid
        from .synthetic import runtime_settings
        session_path = Path(output)/"engine_sessions"/(uuid.uuid4().hex+".json")
        write_json(session_path, {"session_id": session_path.stem, "state": "starting",
            "runtime_settings": runtime_settings(config), "rounds": list(rounds),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "resume": resume,
            "started_unix_seconds": time.time()})
    engine = AsyncLLM.from_engine_args(args)
    setup_seconds = time.monotonic()-started
    report = {"complete": False, "engine_initializations": 1, "engine_setup_seconds": setup_seconds,
              "runtime_settings": None, "profiling_execution": config["profiling_execution"],
              "attention_environment": attention_environment}
    try:
        import torch
        from .synthetic import runtime_settings
        actual = engine.vllm_config
        scheduler, cache, model, compile_config = (actual.scheduler_config, actual.cache_config,
                                                 actual.model_config, actual.compilation_config)
        live = {"max_num_seqs": scheduler.max_num_seqs, "max_num_batched_tokens": scheduler.max_num_batched_tokens,
                "kv_cache_dtype": cache.cache_dtype, "enable_prefix_caching": cache.enable_prefix_caching,
                "enable_chunked_prefill": scheduler.enable_chunked_prefill,
                "enforce_eager": model.enforce_eager, "cudagraph_mode": compile_config.cudagraph_mode.name,
                "max_cudagraph_capture_size": compile_config.max_cudagraph_capture_size,
                "attention_backend": getattr(actual.attention_config.backend, "name",
                                             str(actual.attention_config.backend)),
                "quantization": model.quantization, "dtype": str(model.dtype), "max_model_len": model.max_model_len,
                "language_model_only": model.multimodal_config is None or bool(model.multimodal_config.language_model_only),
                "tensor_parallel_size": actual.parallel_config.tensor_parallel_size,
                "gpu": torch.cuda.get_device_name(), "visible_gpu_count": torch.cuda.device_count(),
                "gpu_capability": list(torch.cuda.get_device_capability())}
        opts = config["engine_options"]
        expected = {k: opts[k] for k in ("max_num_seqs", "max_num_batched_tokens", "kv_cache_dtype",
                                      "enable_prefix_caching", "enable_chunked_prefill")}
        expected.update(max_model_len=config["max_model_len"], tensor_parallel_size=1,
                        quantization=config["quantization"],
                        enforce_eager=False, visible_gpu_count=1, gpu_capability=[8, 0])
        frozen_dtype = {"half": "float16", "float": "float32"}.get(config["dtype"], config["dtype"])
        if frozen_dtype != "auto":
            expected["dtype"] = f"torch.{frozen_dtype}"
        if opts.get("language_model_only") is not None:
            expected["language_model_only"] = opts["language_model_only"]
        if opts.get("max_cudagraph_capture_size") is not None:
            expected["max_cudagraph_capture_size"] = opts["max_cudagraph_capture_size"]
        # A silent downgrade (e.g. FULL_AND_PIECEWISE -> PIECEWISE) or another attention
        # backend would change the timing condition while still looking "CUDA graphs on".
        if (opts.get("compilation_config") or {}).get("cudagraph_mode") is not None:
            expected["cudagraph_mode"] = str(opts["compilation_config"]["cudagraph_mode"]).upper()
        if (opts.get("attention_config") or {}).get("backend") is not None:
            expected["attention_backend"] = str(opts["attention_config"]["backend"]).upper()
        live_checked = {**live, "quantization": QUANTIZATION_ALIASES.get(live["quantization"], live["quantization"])}
        if (any(live_checked[k] != v for k, v in expected.items()) or live["cudagraph_mode"] == "NONE"
                or "A100" not in live["gpu"]):
            raise ValueError(f"Actual async engine settings differ from frozen setup: {live}")
        report.update(live_engine=live, runtime_settings=runtime_settings(config))
        if session_path:
            session = read_json(session_path)
            session.update(state="running", live_engine=live)
            write_json(session_path, session)
        write_json(Path(output)/"engine.json", report)
        coordinator = RepeatCoordinator(engine, backend, config, output, RequestOutputKind.FINAL_ONLY,
                                        start_round=min(rounds), session_id=session_path.stem if session_path else None)
        generation_started = time.monotonic()
        report["rounds"] = await coordinator.run(templates, tuple(config["conditions"]),
                                                ROOT/config["prompt_path"], repeats=tuple(rounds))
        report["generation_wall_seconds"] = time.monotonic()-generation_started
        report["vllm_metrics"] = engine_metrics()
        report["complete"] = True
    finally:
        report["engine_shutdown"] = False
        try:
            engine.shutdown()
            report["engine_shutdown"] = True
        finally:
            if session_path:
                session = read_json(session_path)
                session.update(state="shutdown" if report["engine_shutdown"] else "shutdown_failed",
                               engine_shutdown=report["engine_shutdown"], ended_unix_seconds=time.time())
                write_json(session_path, session)
            write_json(Path(output)/"generation_summary.json",
                       merge_batch_summary(Path(output), report, rounds))
    return report


def merge_batch_summary(output, report, rounds):
    """Fold this batch's rounds into the strategy summary without hiding earlier batches.

    A strategy may be generated in several batches. The merged summary keeps one entry per completed round
    and one engine record per batch, so evaluation can require full five-round coverage while still naming
    the engine that produced each round.
    """
    path = Path(output)/"generation_summary.json"
    previous = read_json(path) if path.is_file() else None
    rounds_by_id = {}
    if previous:
        for entry in previous.get("rounds", []):
            rounds_by_id[entry["repeat"]] = entry
    for entry in report.get("rounds", []):
        rounds_by_id[entry["repeat"]] = entry
    jobs = list((previous or {}).get("engine_jobs", []))
    jobs.append({"batch": len(jobs)+1, "rounds": sorted(rounds), "engine_runtime_settings": report.get("runtime_settings"),
                 "engine_setup_seconds": report.get("engine_setup_seconds"),
                 "engine_shutdown": report.get("engine_shutdown"),
                 "attention_environment": report.get("attention_environment")})
    sessions = sorted((Path(output)/"engine_sessions").glob("*.json"))
    if sessions:
        jobs = sorted((read_json(path) for path in sessions), key=lambda j: j["started_unix_seconds"])
        for job in jobs:
            job["engine_shutdown"] = job.get("state") == "shutdown"
            job["interrupted"] = job.get("state") in ("starting", "running")
    merged = dict(previous or {})
    merged.update({k: v for k, v in report.items() if k != "rounds"})
    merged["rounds"] = [rounds_by_id[n] for n in sorted(rounds_by_id)]
    merged["engine_jobs"] = jobs
    merged["engine_initializations"] = len(jobs)
    merged["complete"] = set(rounds_by_id) == {1, 2, 3, 4, 5}
    return merged
