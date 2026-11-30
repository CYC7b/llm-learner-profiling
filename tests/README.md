**English** | [简体中文](README.zh-CN.md)

# Test Entry Points & Tiers

The active formal dataset is **Gold100: 100 learners, 200 W1/W2 slots** (raw data files are provided in the local runtime environment and are not distributed in this repository; when local data are absent, tests that depend on Gold100 files are skipped automatically, while all contract, metric, and configuration regressions run directly).
Routine behavioral tests for the runner, evaluation pairing, and five-round async scheduler select a small subset of learners from Gold100; metric tests use small hand-verifiable fixtures.

```bash
# Full standard unit test suite (excludes slow integration checks)
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -t .

# Core dynamic pipeline and five-round async regressions
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest \
  tests.test_phase2_dynamic_runner \
  tests.test_phase2_dynamic_evaluation \
  tests.test_phase2_dynamic_metrics \
  tests.test_phase2_dynamic_offline \
  tests.test_async_formal_repeats \
  tests.test_rq3

# Full Gold100 CPU integration: simulated generation, per-learner W1→W2, evaluation, and metrics
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests.integration.check_gold100_pipeline -v
```

The full 100-learner integration check uses a `check_*.py` filename so it must be invoked explicitly; `pytest` and `unittest discover` collect `test_*.py` only.
These simulated CPU checks do not substitute for GPU verification. New five-round formal experiments use `configs/formal_repeats_policy.json` and `scripts/prepare_formal_async_repeats.py` / `scripts/formal_async_repeats.sbatch`.

## Test Module Overview

- `test_phase2_dynamic_cohort.py`: 7-day window boundary splits, preservation of observed empty weeks, cross-course isolation, and cohort selection checks (`learner_profiling/dynamic_cohort.py`).
- `test_phase2_dynamic_contracts.py`: Legal and illegal fixtures for `schemas/learner_profile_v4/`, covering W1 initialization, W2 state inheritance, cross-week addition, counter-evidence resolution, carry-over without new evidence, and rejections of unknown catalogue items, out-of-scope references, and unreviewed slots (`schemas/learner_profile_v4/README.md`, `learner_profiling/dynamic_contracts.py`).
- `test_phase2_concept_catalogue.py`: Concept catalogue `material_view` blinding, cross-outline merging, cross-course isolation, monotonic timepoint snapshots, and v4 catalogue contract checks (`learner_profiling/concept_catalogue.py`).
- `test_phase2_dynamic_inputs.py`: Per-week statistics recomputation, empty-week handling, duplicate ingestion detection, W2 history ledger completeness, and request-template isolation (`learner_profiling/dynamic_inputs.py`).
- `test_phase2_annotation.py` & `test_engagement_behaviour_channel.py`: Stage 1 deterministic rule baseline intervals (both text and non-text behaviour channels), chapter error-candidate thresholds, W1→W2 review gate, and blinding checks (`learner_profiling/annotation.py`, `learner_profiling/engagement_policy.py`).
- `test_phase2_gold_freeze.py` & `test_phase2_human_reference_contract.py`: Stage 2 item-level human review metadata checks, rejection of unreviewed Stage 1 baselines or model outputs masquerading as gold, W1-before-W2 ordering, and unified human reference vs. strict model output contracts (`learner_profiling/gold_freeze.py`).
- `test_phase2_dynamic_synthetic.py`: Per-`update_mode` prompt template rendering, structural validity of two-timepoint semantic cases, and educational oracle checks (`prompts/README.md`, `learner_profiling/dynamic_synthetic.py`).
- `test_phase2_dynamic_runner.py`: W1→W2 state inheritance, fallback to `history_reconstruction` on structural/semantic failure, double length prechecks, explicit infrastructure retries, and zero-regeneration resume (`learner_profiling/dynamic_runner.py`).
- `test_phase2_dynamic_evaluation.py`: Temporal reference bounds, distinction among refinement, resolution, and prior-inference correction, state/operation consistency, and 1-to-1 compound-key slot pairing (`learner_profiling/dynamic_evaluation.py`).
- `test_phase2_dynamic_metrics.py`: Conditional and end-to-end dual denominators, refinement scoring, and learner-clustered PCG64 bootstrap on a four-sequence hand-computed fixture (`learner_profiling/dynamic_metrics.py`).
- `test_phase2_dynamic_offline.py`: `PACKAGE_MANIFEST.json` integrity check and v4 validation receipt gates (`learner_profiling/dynamic_offline.py`).
- `test_phase2_v4_profile_walker.py`, `test_lineage_wire_normalize.py`, `test_catalogue_projection_fill.py`, `test_require_evidence_refs.py`, `test_stage1_kw_message_print.py`: Compact handle (`eN`/`kN`) DTO encoding, deterministic v4 profile assembly, and structured decoding constraints.
- `test_async_formal_repeats.py` & `test_formal_generation_exit.py`: Single-engine five-round async scheduling, per-learner W1→W2 progression, `max_num_seqs - 1` cross-round release threshold, per-round `cache_salt` isolation, and fatal-error halt.
- `test_rq3.py`: Six-arm RQ3 robustness input construction, 384-token cap and full-prompt equal-length matching, clean baseline reuse, ASR/AFR/PDR metrics, and stratified cluster bootstrap.
- `test_phase2_model_profiles.py`, `test_qwen38_awq_replacement.py`, `test_gemma_*.py`, `test_gptoss_*.py`, `test_harmony_mode_kw_and_dto_failure.py`, `test_nemotron_profile.py`, `test_unified_gptoss_vllm028.py`, `test_phase2_xgrammar_integration.py`, `test_thinking_budget_scan.py`: Multi-model runtime configs, Harmony/Gemma/Muse/Nemotron reasoning parsers, and unified runtime compatibility regressions.
