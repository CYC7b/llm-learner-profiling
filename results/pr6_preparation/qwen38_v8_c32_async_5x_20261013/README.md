**English** | [简体中文](README.zh-CN.md)

# Qwen3.8-27B AWQ INT4, v8 Task, Concurrency 32: Five-Round Single-Engine Async Preparation

Derived from source `qwen38_v8_c32_source_20261013`, taking model settings from `qwen38_awq_unified_20261008` (native AWQ INT4 replacing IQ3_S GGUF on 2026-10-08). Task and engine settings are identical to job 483785 (Qwen3.6 v8)—v8 restore prompt bank, DTO v2, Stage 1 protocol `stage1_results_v4_low_floor`, exercise-table encoding, seed `20261004`, thinking budget `16384`, max output `49152`, submission width `100`, `FLASHINFER` + FP8 E5M2 KV cache, concurrency `32`, policy v3—with `require_evidence_refs: true` added (matching Gemma job 484681, GPT-OSS job 485390, and Muse job 485521).

Qwen3.8 shares the same architecture as Qwen3.6 (`Qwen3_5ForConditionalGeneration`, 64 layers, hidden size 5120), uses the `qwen3` reasoning parser with `enable_thinking=true`, and differs only in its chat template. Proceeds directly to formal execution without a separate smoke job. Walltime: 8 hours (job 483785 completed in 4.6 hours).
