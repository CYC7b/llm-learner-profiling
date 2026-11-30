**English** | [简体中文](README.zh-CN.md)

# Gemma 4 31B IT QAT INT4, v8 Task, Concurrency 48: Five-Round Single-Engine Async Preparation

Derived from source `gemma4_v8_c48_source_20261012` (based on the Triton arm of smoke job 483972). Task settings match job 483785 (Qwen3.6 v8): v8 restore prompt bank, DTO v2, Stage 1 protocol `stage1_results_v4_low_floor`, exercise-table encoding, seed `20261004`, thinking budget `16384`, max output `49152`, submission width `100`, and policy v3.

Differences from job 483785: model (`Gemma 4 31B IT QAT INT4`, `gemma4` reasoning parser); attention uses `TRITON_ATTN` with the SM80 FP8 E5M2 compatibility patch (the FlashInfer 0.7 candidate failed at startup during smoke); concurrency `48` (smoke verified `32` with zero preemptions); and `require_evidence_refs: true` (requiring at least 1 evidence reference for Engagement/Mastery when Stage 1 rules out `insufficient_evidence`, which caused 3/64 schema failures during smoke).

Smoke throughput at concurrency 32 was ~122 tokens/s with ~4,600 output tokens per request on average; estimated five-round generation time is 9–10.5 hours with a 12-hour walltime. Preemptions may occur at concurrency 48 and are logged alongside KV utilization in `generation_summary.json`.
