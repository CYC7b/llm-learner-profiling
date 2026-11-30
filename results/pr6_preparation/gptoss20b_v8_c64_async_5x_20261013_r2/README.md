**English** | [简体中文](README.zh-CN.md)

# GPT-OSS-20B MXFP4, v8 Task, Concurrency 64: Five-Round Single-Engine Async Preparation (r2)

Derived from source `gptoss20b_v8_c64_source_20261012` (based on smoke job 484914, unchanged except run ID). Task settings match job 483785 (Qwen3.6 v8): v8 restore prompt bank, DTO v2, Stage 1 protocol `stage1_results_v4_low_floor`, exercise-table encoding, seed `20261004`, thinking budget `16384`, max output `49152`, submission width `100`, policy v3, plus `require_evidence_refs: true` (matching Gemma job 484681).

Model settings follow the unified runtime config: MXFP4 weights, Harmony output (`openai_gptoss` parser), reasoning effort `medium`, and `TRITON_ATTN` with SM80 FP8 E5M2 and Harmony thinking-budget patches (GPT-OSS uses attention sinks, which only Triton supports on SM80 in vLLM 0.28). Patches are pinned by repository-relative paths.

Smoke job 484914 did not pass cleanly: out of 128 slots, 11 W2 candidate decisions were self-contradictory (a `kept` candidate absent from `active_items`) and 5 exhausted the full 49,152-token output limit in JSON generation (3 whitespace loops, 2 evidence-ID enumerations). Experimental decision (2026-10-13): run the formal five-round comparison under the exact same config and retain all failed slots transparently in end-to-end denominators. Smoke throughput was ~291 tokens/s (concurrency 64, zero preemptions) with ~4,800 output tokens per slot; estimated runtime is 4–5 hours with an 8-hour walltime.

The initial submission (job 485384) stopped at post-startup engine verification because vLLM reported the pinned quantization `mxfp4` as `gpt_oss_mxfp4` (identical weights). `learner_profiling/async_repeats.py` now accepts this alias while leaving all experimental settings unchanged (runtime fingerprint `d1a59d86...` matches r1).
