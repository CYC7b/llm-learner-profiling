**English** | [简体中文](README_DICC.zh-CN.md)

# Phase 2 DICC Work Package

The primary model is `cyankiwi/Qwen3.6-27B-AWQ-INT4` (BF16 compute + FP8 E5M2 KV cache); see [Qwen3.6 AWQ Setup & Tuning](README_QWEN36_AWQ_DICC.md). For comparison models and the unified runtime environment, see the [Unified Runtime Guide](README_UNIFIED_RUNTIME_DICC.md) and [Config Index](configs/README.md). For five-round formal asynchronous execution, see the [Single-Engine Async Repeats Guide](README_FORMAL_ASYNC_REPEATS_DICC.md).

## Core Modules & Implementation Index

- [Two-Week Dynamic Profiling Spec & v4 Schemas](schemas/learner_profile_v4/README.md): Generates and updates a learner profile across two consecutive 7-day windows, each paired with frozen human reference labels; knowledge weakness (KW) supports concept refinement, cross-week addition, and counter-evidence resolution.
- [v4 Contract Validation](learner_profiling/dynamic_contracts.py): [schemas/learner_profile_v4/](schemas/learner_profile_v4/) defines availability placeholders, runnable inputs, model profiles, human reference slots, and run envelopes, enforcing per-attribute temporal reference scope.
- [Two-Week Observation & Template Builder](learner_profiling/dynamic_inputs.py): Builds 100-learner, 200-timepoint observation records and request templates (evaluation data files are provided locally); templates retain an unfilled `previous_profile` slot and are not runnable requests until injected.
- [Annotation Rules & Two-Stage Mechanism](learner_profiling/annotation.py) (engagement policy in [engagement_policy.py](learner_profiling/engagement_policy.py)): Two-stage annotation workflow—Stage 1 deterministic rules compute admissible baseline bands, and Stage 2 finalizes each slot via item-level human review.
- [Gold Freeze & Validation](learner_profiling/gold_freeze.py): All 200 two-week reference slots are frozen after Stage 1 deterministic rule baselines and Stage 2 item-level human review by Yichen Cao (gold files are stored locally and not distributed with the repository).
- [Dynamic Prompts & Synthetic Suite](prompts/README.md) (implemented in [dynamic_synthetic.py](learner_profiling/dynamic_synthetic.py)): [prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/index.json](prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/index.json) splits Stage 2 system prompts across five `update_mode` conditions, paired with the two-timepoint semantic cases in [prompts/fixtures/dynamic_profiler_cases_v1.jsonl](prompts/fixtures/dynamic_profiler_cases_v1.jsonl).
- [Concept Catalogue Builder & Snapshots](learner_profiling/concept_catalogue.py) (schema: [concept_catalogue.schema.json](schemas/learner_profile_v4/concept_catalogue.schema.json)): Freezes per-course catalogues and timepoint snapshots; concept-granularity metrics disclose actual catalogue mapping coverage.
- [Sequential Runner](learner_profiling/dynamic_runner.py): `python3 -m learner_profiling dynamic-run` supports phased and per-student (`per_sequence`) scheduling; P1 is inherited strictly within the same condition, falling back to raw-history reconstruction on upstream failure, with double length prechecks and zero truncation.
- [Temporal Validation & Pairing](learner_profiling/dynamic_evaluation.py): `python3 -m learner_profiling dynamic-validate` verifies reference time bounds, catalogue membership, lineage, and state/operation consistency, pairing every slot 1-to-1 by compound key against frozen observations, same-condition P1, and human gold. Refinement, resolution, and prior-inference correction are kept strictly distinct.
- [Per-Week & Sequence Metrics](learner_profiling/dynamic_metrics.py): `python3 -m learner_profiling dynamic-metrics` computes per-condition W1, W2, combined, and sequence metrics under both conditional and end-to-end denominators, with 10,000-iteration student-clustered PCG64 bootstrap (shared indices across conditions).
- [Offline Loop & Package Audit](learner_profiling/dynamic_offline.py): `python3 -m learner_profiling dynamic-offline` verifies the end-to-end two-week loop on a declared simulated backend, including four failure injections, history reconstruction, and zero-regeneration resume; simulated artifacts cannot enter formal result trees or stand in for target-model validation.

## Package Manifest Verification

`PACKAGE_MANIFEST.json` lists all tracked source code, configs, schemas, prompts, and tests in this repository (excluding locally gitignored directories and the manifest itself). Run a read-only check from the repository root:

```bash
python3 - <<'PYVERIFY'
from learner_profiling import dynamic_offline
report = dynamic_offline.check_package()
assert report["package_ready"], report["blocking"]
print("Package manifest OK:", report["manifest_entries"], "files")
PYVERIFY
```
