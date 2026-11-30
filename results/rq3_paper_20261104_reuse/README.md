**English** | [简体中文](README.zh-CN.md)

# RQ3 Paper Results Bundle (2026-11-04 Clean-Baseline Reuse)

Copied from `/scr/user/caoyichen/rq3_clean_reuse_verify_20261104` on DICC, this directory retains paper-level summaries, per-round metrics and execution summaries, formal run configs, per-strategy input matching/diff manifests, and a pointer to the Stage 2 prompt bank used.

- [results/rq3_analysis/formal_20261104_reuse/](results/rq3_analysis/formal_20261104_reuse/): cross-strategy summaries (`condition_summary.{json,csv}`, `clean_gold_consistent_summary.json`), paired bootstrap (`paired_bootstrap.json`), and analysis manifest (`analysis_manifest.json`).
- `results/phase2_dynamic/rq3_formal_20261104_reuse_<strategy>/`: per-strategy robustness metrics (`robustness_metrics.json`), clean W1 accuracy, engine/generation summaries, per-round timing, and round manifests.
- `results/rq3_preparation/formal_20261104_reuse_<strategy>/`: formal run preparations (`runtime_config.json`, `source_config.json`, `run_plan.json`, `frozen_inputs.json`, `cpu_preflight.json`).
- [results/rq3_inputs_v7_matched/payload_manifest.json](results/rq3_inputs_v7_matched/payload_manifest.json): injected payload texts and construction metadata; sibling `source_manifest.json`, `slot_manifest.jsonl`, and per-strategy `input_diffs.jsonl`, `reachability_preflight.jsonl`, and `token_lengths.jsonl` record provenance and equal-length matching checks.
- Stage 2 profiler prompts actually used: [prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/](../../prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/).
- [results/rq3_clean_baseline_20261103_v2/baseline_manifest.json](results/rq3_clean_baseline_20261103_v2/baseline_manifest.json): provenance manifest for the reused clean baseline.

This repository does not distribute raw model outputs, reasoning traces, per-request checkpoints, full clean profile records, or large per-sample detail files (derived templates, paired evaluation rows, and failure details); those remain in the original DICC run directory, so re-evaluation from raw outputs cannot be run solely from this archive. Across four strategies × five rounds × 500 generated records per round, there were 4 schema failures in total. The frozen clean baseline is matched by learner and round across all 500 requests after excluding provenance metadata fields (raw request files are not byte-identical).
