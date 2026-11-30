**English** | [简体中文](README.zh-CN.md)

# Muse Glimmer 30B INT4, v8 Task, Concurrency 64: Five-Round Single-Engine Async Preparation

Derived from source `muse30b_v8_c64_source_20261013` via `scripts/prepare_muse_v8_formal_source.py`. Task settings match job 483785 (Qwen3.6 v8): v8 restore prompt bank, DTO v2, Stage 1 protocol `stage1_results_v4_low_floor`, exercise-table encoding, seed `20261004`, thinking budget `16384`, max output `49152`, submission width `100`, policy v3, plus `require_evidence_refs: true` (matching Gemma job 484681 and GPT-OSS job 485390).

Model settings follow the unified-runtime-validated Muse preset: INT4 AutoRound `compressed-tensors`, `muse_glimmer_json` reasoning parser plugin (pinned via repository-relative path `learner_profiling/muse_json_reasoning.py` with unchanged digest), `reasoning_strength: high`, and `FLASHINFER` (FlashInfer 0.6.16.post3, `head_dim=128`) with FP8 E5M2 KV cache. The dense 52-layer architecture uses a 3:1 ratio of 2048-token sliding-window to global attention with 2 KV heads per layer, resulting in a very small KV footprint.

Execution notes (2026-10-13): proceeded directly to formal five-round execution without a separate smoke job at concurrency 64 and `reasoning_strength: high`. Because high-concurrency throughput and output length had not been benchmarked previously, walltime was set to 12 hours (`long` QoS). The generation worker exits via `os._exit` upon completion, backed by a 300-second exit watchdog in the launcher.
