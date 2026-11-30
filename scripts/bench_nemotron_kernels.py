#!/usr/bin/env python3
"""Throughput of Nemotron 3.5 Lightning NVFP4 engine variants on one A100 (not a profiling result).

486323 decoded ~299 output tokens/s at max_num_seqs=64 with vLLM's default kernels on SM80 (Marlin
weight-only FP4/FP8, Triton Mamba SSU, FP8 E4M3 KV). Each variant here starts a fresh engine from
the frozen formal configuration, changes only its listed engine options/environment, and runs the
same real W1 prompts twice: prefill only (max_tokens=1, cold prefix cache), then fixed-length
decode (DECODE_TOKENS forced tokens, no grammar, temperature 0). Decoded token ids are hashed so
variants can be compared with the baseline's numerics.

Benchmark 486830 found the default kernels decode ~2,660 tokens/s without a thinking budget, ~9x the
formal run. The budget variants isolate vLLM 0.28's thinking-budget holder (8,192 forced tokens
under a 16,384-token budget, with and without runtime_patches/thinking_budget_scan_028); the
formal variant runs the real per-request sampling parameters (grammar, budget, max_tokens) with
the patch, as the formal run would.
"""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json, read_jsonl, write_json

DECODE_TOKENS = 2048
LONG_DECODE_TOKENS = 8192
HUMMING = {"moe_backend": "humming", "linear_backend": "humming"}
FI_MAMBA = {"mamba_backend": "flashinfer", "mamba_ssu_algorithm": "simple"}
VARIANTS = {
    "baseline": {"options": {}, "env": {}, "prompts": 64},
    "humming": {"options": HUMMING, "env": {"VLLM_HUMMING_MOE_GEMM_TYPE": "indexed"}, "prompts": 64},
    "humming_fimamba": {"options": {**HUMMING, **FI_MAMBA}, "env": {"VLLM_HUMMING_MOE_GEMM_TYPE": "indexed"},
                        "prompts": 64},
    "bf16kv": {"options": {"kv_cache_dtype": "bfloat16"}, "env": {}, "prompts": 64},
    "humming_fimamba_c128": {"options": {**HUMMING, **FI_MAMBA, "max_num_seqs": 128, "max_cudagraph_capture_size": 128},
                             "env": {"VLLM_HUMMING_MOE_GEMM_TYPE": "indexed"}, "prompts": 128},
    # Thinking-budget isolation: identical engine and prompts, LONG_DECODE_TOKENS forced tokens.
    "nobudget": {"options": {}, "env": {}, "prompts": 64, "decode": LONG_DECODE_TOKENS},
    "budget": {"options": {}, "env": {}, "prompts": 64, "decode": LONG_DECODE_TOKENS, "budget": True},
    "budget_patched": {"options": {}, "env": {"THINKING_BUDGET_SCAN_028": "1"}, "prompts": 64,
                       "decode": LONG_DECODE_TOKENS, "budget": True},
    "formal_patched": {"options": {}, "env": {"THINKING_BUDGET_SCAN_028": "1"}, "prompts": 64, "formal": True},
}


def prompts(config, backend, count):
    """Real W1 requests (and, beyond 100, W2 probes) as token ids, in sequence order."""
    from learner_profiling.dynamic_runner import generation_material, w2_probe
    from learner_profiling.v4_profile_walker import config_dto_version
    options = {"compile_known_fields": True, "course_titles": config["course_titles"],
               "dto_version": config_dto_version(config)}
    templates = [t for t in read_jsonl(ROOT / config["templates_path"]) if t["status"] == "ready"]
    ordered = sorted(templates, key=lambda t: (t["update_index"], t["sequence_id"]))
    rows = []
    for template in ordered[:count]:
        probe = (w2_probe(template["payload"], "dynamic_llm") if template["update_index"] == 2
                 else {**deepcopy(template["payload"]), "condition_id": "dynamic_llm"})
        material = generation_material(probe, ROOT / config["prompt_path"], **options)
        rows.append((template["annotation_item"], backend.tokens(material["messages"]), material["messages"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from scripts.prepare_formal_async_repeats import verify
    verify(args.preparation)
    variant = VARIANTS[args.variant]
    if variant["env"].get("THINKING_BUDGET_SCAN_028") == "1" and os.environ.get("THINKING_BUDGET_SCAN_028_ACTIVE") != "1":
        raise ValueError(f"{args.variant} requires the thinking-budget scan bootstrap on PYTHONPATH")
    for name, value in variant["env"].items():
        if os.environ.get(name) != value:
            raise ValueError(f"{args.variant} must run with {name}={value}")
    config = read_json(args.preparation / "runtime_config.json")
    report = {"variant": args.variant, "engine_option_overrides": variant["options"], "env": variant["env"],
              "decode_tokens": variant.get("decode", DECODE_TOKENS), "job_id": os.environ.get("SLURM_JOB_ID"), "passed": False}
    try:
        from learner_profiling.backends import VLLMBackend
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        backend = VLLMBackend(config)  # the frozen, validated formal configuration
        variant_config = deepcopy(config)
        variant_config["engine_options"].update(variant["options"])
        rows = prompts(config, backend, variant["prompts"])
        report["prompts"] = {"count": len(rows), "input_tokens": sum(len(ids) for _, ids, _ in rows)}
        started = time.monotonic()
        llm = LLM(**backend.engine_kwargs(variant_config))
        report["engine_setup_seconds"] = time.monotonic() - started
        actual = llm.llm_engine.vllm_config
        report["live"] = {"kv_cache_dtype": actual.cache_config.cache_dtype,
                          "max_num_seqs": actual.scheduler_config.max_num_seqs,
                          "num_gpu_blocks": getattr(actual.cache_config, "num_gpu_blocks", None),
                          "kernel_config": str(getattr(actual, "kernel_config", None))[:600],
                          "mamba_config": str(getattr(actual, "mamba_config", None))[:400]}
        inputs = [TokensPrompt(prompt_token_ids=ids) for _, ids, _ in rows]
        t = time.monotonic()
        llm.generate(inputs, SamplingParams(max_tokens=1, temperature=0, seed=config["seed"]), use_tqdm=False)
        report["prefill_seconds"] = time.monotonic() - t
        report["prefill_tokens_per_second"] = report["prompts"]["input_tokens"] / report["prefill_seconds"]
        length = variant.get("decode", DECODE_TOKENS)
        if variant.get("formal"):
            # The formal run's own per-request parameters: grammar, thinking budget, max_tokens, seed.
            decode = [backend._sampling_params_for_messages(messages, config) for _, _, messages in rows]
        else:
            decode = SamplingParams(max_tokens=length, min_tokens=length, ignore_eos=True, temperature=0,
                                    seed=config["seed"],
                                    thinking_token_budget=config["thinking_token_budget"] if variant.get("budget") else None)
        t = time.monotonic()
        outputs = llm.generate(inputs, decode, use_tqdm=False)
        report["decode_seconds"] = time.monotonic() - t
        lengths = [len(o.outputs[0].token_ids) for o in outputs]
        generated = sum(lengths)
        report["decode_output_tokens"] = generated
        report["decode_tokens_per_second"] = generated / report["decode_seconds"]
        report["output_length"] = {"median": sorted(lengths)[len(lengths) // 2], "max": max(lengths)}
        # Token-ID prefixes, so arms can be compared for identical greedy output.
        report["token_prefixes"] = {item: {"64": list(o.outputs[0].token_ids[:64]),
                                           "256": list(o.outputs[0].token_ids[:256]),
                                           "length": len(o.outputs[0].token_ids)}
                                    for (item, _, _), o in zip(rows, outputs)}
        report["passed"] = variant.get("formal") or generated == length * len(rows)
        try:
            llm.llm_engine.engine_core.shutdown()  # release the GPU before the next variant (486830)
            report["engine_shutdown"] = True
        except Exception as error:  # noqa: BLE001 - the sbatch also ends the process group
            report["engine_shutdown"] = repr(error)
    except BaseException as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)[:3000],
                           "traceback": traceback.format_exc()[-6000:]}
        raise
    finally:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / f"{args.variant}.json", report)
        print({k: v for k, v in report.items() if k not in ("token_prefixes", "live")}, flush=True)
    os._exit(0)  # skip interpreter finalization (see 485392); the report is written


if __name__ == "__main__":
    main()
