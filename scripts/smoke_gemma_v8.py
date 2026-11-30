#!/usr/bin/env python3
"""One Gemma arm: DY001-DY032 W1/W2 at max_num_seqs=32 through the formal dynamic runner."""
import argparse
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.backends import VLLMBackend
from learner_profiling.io import ROOT, read_json, read_jsonl, write_json, write_jsonl
from scripts.prepare_gemma_v8_smoke import ARMS, PREP, SEQUENCES, check_environment, verify


class SmokeBackend(VLLMBackend):
    def _ensure_engine(self, config):
        if self.engine is not None:
            return super()._ensure_engine(config)
        started = time.monotonic()
        super()._ensure_engine(config)
        self.engine_setup_seconds = time.monotonic() - started
        import torch
        actual = self.engine.llm_engine.vllm_config
        scheduler, cache, model = actual.scheduler_config, actual.cache_config, actual.model_config
        compilation = actual.compilation_config
        attention = getattr(actual, "attention_config", None)
        self.live = {"job_id": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME"),
            "gpu": torch.cuda.get_device_name(), "gpu_capability": list(torch.cuda.get_device_capability()),
            "attention_backend": str(getattr(attention, "backend", None)),
            "quantization": model.quantization, "dtype": str(model.dtype), "kv_cache_dtype": cache.cache_dtype,
            "cudagraph_mode": getattr(compilation.cudagraph_mode, "name", str(compilation.cudagraph_mode)),
            "compilation_mode": str(getattr(compilation, "mode", None)),
            "max_cudagraph_capture_size": compilation.max_cudagraph_capture_size,
            "enforce_eager": model.enforce_eager, "max_model_len": model.max_model_len,
            "max_num_seqs": scheduler.max_num_seqs, "max_num_batched_tokens": scheduler.max_num_batched_tokens,
            "enable_prefix_caching": cache.enable_prefix_caching, "enable_chunked_prefill": scheduler.enable_chunked_prefill,
            "block_size": cache.block_size, "num_gpu_blocks": getattr(cache, "num_gpu_blocks", None),
            "reasoning_output_mode": config["reasoning_output_mode"], "engine_setup_seconds": self.engine_setup_seconds,
            "cuda_launch_blocking": os.environ.get("CUDA_LAUNCH_BLOCKING"),
            "compile_cache_root": os.environ.get("VLLM_CACHE_ROOT")}
        print(f"Live engine settings: {self.live}", flush=True)
        generate = self.engine.generate
        self.batches = []
        def timed(*args, **kwargs):
            t = time.monotonic()
            outputs = generate(*args, **kwargs)
            self.batches.append({"seconds": time.monotonic() - t, "requests": len(outputs),
                "input_tokens": sum(len(o.prompt_token_ids or []) for o in outputs),
                "output_tokens": sum(len(r.token_ids) for o in outputs for r in o.outputs)})
            return outputs
        self.engine.generate = timed

METRICS = ("vllm:num_preemptions", "vllm:kv_cache_usage_perc", "vllm:prefix_cache_queries",
           "vllm:prefix_cache_hits", "vllm:prompt_tokens", "vllm:generation_tokens", "vllm:request_success")


def engine_metrics(backend):
    try:
        return [{"name": m.name, "labels": dict(getattr(m, "labels", None) or {}),
                 "value": str(getattr(m, "value", getattr(m, "values", "")))}
                for m in backend.engine.get_metrics() if m.name in METRICS]
    except Exception as error:  # noqa: BLE001 - measurement never fails the smoke
        return [{"error": repr(error)}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify()
    checked = read_json(ROOT / PREP / f"cpu_preflight_{args.arm}.json")
    if not checked["passed"]:
        raise ValueError("CPU gate does not cover this frozen arm")
    config = read_json(ROOT / PREP / f"{args.arm}.json")
    environment = check_environment(config)
    if args.arm == "gemma_triton_compat" and os.environ.get("GEMMA_A100_FP8_ACTIVE_028") != "fp8_e5m2/bfloat16":
        raise ValueError("Gemma Triton requires the scoped SM80 bootstrap")
    if args.output.exists():
        raise ValueError("Refusing to reuse an existing smoke output")
    args.output.mkdir(parents=True)
    report = {"arm": args.arm, "sequences": list(SEQUENCES), "job_id": os.environ.get("SLURM_JOB_ID"),
              "environment": environment, "not_a_formal_result": True, "passed": False}
    started, backend = time.monotonic(), None
    try:
        from learner_profiling.dynamic_evaluation import evaluate, validation_report
        from learner_profiling.dynamic_runner import run
        backend = SmokeBackend(config)
        templates = [t for t in read_jsonl(ROOT / config["templates_path"]) if t["sequence_id"] in SEQUENCES]
        records = run(templates, backend, config, args.output / "run", conditions=("dynamic_llm",),
                      prompt_path=ROOT / config["prompt_path"], run_id=config["run_id"], sequences=list(SEQUENCES))
        report["terminal_status"] = {s: sum(r["terminal_status"] == s for r in records)
                                     for s in sorted({r["terminal_status"] for r in records})}
        data = (ROOT / config["templates_path"]).parent.parent
        gold = [g for g in read_jsonl(data / "accepted_reference.jsonl") if g["sequence_id"] in SEQUENCES]
        rows = evaluate(read_jsonl(args.output / "run/run_records.jsonl"), read_jsonl(args.output / "run/requests.jsonl"),
                        gold, templates, ("dynamic_llm",))
        write_jsonl(args.output / "evaluation_rows.jsonl", rows)
        report["validation"] = validation_report(rows)
        report["exact"] = {attr: sum(bool(r["exact"][attr]) for r in rows) for attr in ("engagement", "mastery")}
        report["kw_joint"] = sum(bool(r["joint"]) for r in rows)
        report["slots"] = len(rows)
        live = backend.live
        expected = config["engine_options"]["attention_config"]["backend"]
        settings_ok = (expected in live["attention_backend"] and live["kv_cache_dtype"] == "fp8_e5m2"
                       and live["gpu_capability"] == [8, 0] and not live["enforce_eager"]
                       and live["cudagraph_mode"] != "NONE" and live["enable_chunked_prefill"]
                       and live["enable_prefix_caching"] and live["max_num_seqs"] == config["engine_options"]["max_num_seqs"])
        report["live_settings_ok"] = settings_ok
        report["passed"] = (settings_ok and len(records) == 2 * len(SEQUENCES)
                            and all(r["terminal_status"] == "success" for r in records)
                            and all(r["schema_ok"] for r in rows))
    except BaseException as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)[:4000],
                           "traceback": traceback.format_exc()[-8000:]}
        raise
    finally:
        report["worker_seconds"] = time.monotonic() - started
        report["live_engine"] = getattr(backend, "live", None)
        batches = getattr(backend, "batches", None) or []
        report["generation_batches"] = batches
        seconds = sum(b["seconds"] for b in batches)
        report["generation_seconds"] = seconds
        report["output_tokens"] = sum(b["output_tokens"] for b in batches)
        report["output_tokens_per_second"] = report["output_tokens"] / seconds if seconds else None
        if backend is not None and getattr(backend, "engine", None) is not None:
            report["vllm_metrics"] = engine_metrics(backend)
        write_json(args.output / "smoke_report.json", report)
    if not report["passed"]:
        raise SystemExit("Gemma v8 smoke failed")
    print({k: v for k, v in report.items() if k not in ("live_engine", "generation_batches", "environment")}, flush=True)


if __name__ == "__main__":
    main()
