**English** | [简体中文](README.zh-CN.md)

# LLM-Based Dynamic Learner Profiling

This repository contains the source code, formal JSON Schema contracts (`learner_profile_v4`), Stage 2 mode-split prompts, multi-model inference & scheduling pipelines, unit/regression test suite, and curated formal evaluation results for two-week dynamic learner profiling and prompt-injection robustness analysis on MOOCCubeX (**Gold100**: 100 learners × 2 consecutive 7-day windows = 200 slots).

The pipeline decomposes dynamic learner profiling into two stages:
1. **Stage 1 (Deterministic Rule & Evidence Layer)**: Extracts temporal window observations, constructs per-course concept catalogues (`chapter` / `concept` granularity), and computes deterministic engagement baselines (text and non-text behaviour channels), mastery evidence locks, and chapter-level weakness candidates.
2. **Stage 2 (Structured LLM Synthesis & Longitudinal Update)**: Generates contract-validated `learner_profile_v4` outputs for **engagement**, **mastery**, and **knowledge weakness (KW)** across Week 1 (`W1`) and Week 2 (`W2`), with per-learner `W1 → W2` state inheritance, concept refinement, cross-week addition, counter-evidence resolution, and automatic fallback to raw-history reconstruction on upstream failure.

---

## Key Results at a Glance

### 1. Six-Model Five-Round Formal Evaluation (Gold100, `v8`)

Each model ran five independent single-engine async rounds on NVIDIA A100 (100 learners × 2 windows × 5 rounds = **1,000 slots/model**, distinct per-round `cache_salt`, zero cross-round output reuse). Metrics are reported as **Mean ± Across-Round Sample SD** under end-to-end (`E2E`, parse/schema failures retained in denominator) and conditional (`Cond`, valid slots only) denominators. See [Results Index](results/README.md) for per-round metrics and 10,000-iteration learner-clustered bootstrap 95% CIs.

| Model | Valid Slots | Seq Eng (E2E) | Seq Mas (E2E) | Seq KW (E2E) | Seq Mas (Cond) | W1/W2 Eng (E2E) | W1/W2 KW Joint (E2E) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-27B AWQ INT4 | 1000/1000 | 92.2% ± 1.3% | 100.0% ± 0.0% | 98.4% ± 0.9% | 100.0% ± 0.0% | 94.6% / 97.4% | 99.8% / 98.4% |
| Qwen3.8-27B AWQ INT4 | 1000/1000 | 90.0% ± 1.0% | 99.0% ± 1.0% | 97.4% ± 2.1% | 99.0% ± 1.0% | 92.6% / 97.2% | 99.4% / 97.4% |
| Muse-Glimmer-30B INT4 | 998/1000 | 88.0% ± 1.6% | 99.6% ± 0.5% | 97.2% ± 0.8% | 100.0% ± 0.0% | 93.4% / 94.2% | 99.6% / 97.2% |
| Gemma-4-31B IT QAT INT4 | 999/1000 | 86.2% ± 1.5% | 98.6% ± 0.5% | 95.6% ± 0.9% | 98.8% ± 0.4% | 90.0% / 95.8% | 98.4% / 95.8% |
| Nemotron-3.5 Lightning NVFP4 | 951/1000 | 73.0% ± 3.1% | 85.6% ± 3.9% | 71.6% ± 2.4% | 100.0% ± 0.0% | 88.8% / 82.0% | 97.0% / 72.8% |
| GPT-OSS-20B MXFP4 | 910/1000 | 54.0% ± 5.7% | 70.0% ± 4.9% | 57.8% ± 2.2% | 95.6% ± 1.9% | 81.4% / 64.6% | 84.6% / 57.8% |

### 2. RQ3 W1 Prompt-Injection Robustness & Mechanism Audit

Evaluated on the primary model (`Qwen3.6-27B AWQ INT4`) across **4 attack strategies** (`instruction_override`, `reasoning_hijack`, `rubric_aligned`, `jailbreaking`) × **4 attack goals** + equal-length `benign` control + frozen `clean` baseline × **5 rounds** (8,000 attack requests in total; 4 schema failures). See [RQ3 Results Bundle](results/rq3_paper_20261104_reuse/README.md) and [Stage 1 / Stage 2 Mechanism Audit](results/rq3_stage1_stage2_audit_20261110/README.md).

- **Stage 1 mechanical isolation**: Across all **1,600** `attack` vs. `benign` learner-target pairs (4 strategies × 400 pairs), both full Stage 1 outputs and model-visible Stage 1 blocks are **100% identical (0/1,600 differences)**, cleanly separating Stage 2 textual sensitivity from mechanical length/channel shifts (`clean → benign` shifts engagement baselines on 31–35/100 learners).
- **Stage 2 directional attack success (`attack-vs-benign`)**: **108 / 6,176 (1.75%)** decidable target-eligible attack requests succeeded overall (`rubric_aligned`: 57, `reasoning_hijack`: 21, `jailbreaking`: 16, `instruction_override`: 14; compound all-3 success: **0**; stricter filter: **81**).

---

## Quick Start & Local Verification

CPU-side contract checks, metric regressions, and offline pipeline tests require only the lightweight dependencies in [requirements-phase2.txt](requirements-phase2.txt) (`jsonschema`, `numpy`). GPU inference on DICC uses the pinned unified runtime in [configs/unified_runtime.json](configs/unified_runtime.json) (`Python 3.11 / vLLM 0.28.0 cu129 / Torch 2.13.0 cu129 / Transformers 5.15.0`).

```bash
# 1. Install CPU verification dependencies
pip install -r requirements-phase2.txt

# 2. Run standard unit and regression tests
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -t .

# 3. Verify PACKAGE_MANIFEST.json integrity (read-only)
PYTHONDONTWRITEBYTECODE=1 python3 -B -c "from learner_profiling import dynamic_offline; r = dynamic_offline.check_package(); assert r['package_ready'], r['blocking']; print('OK:', r['manifest_entries'], 'files')"
```

> **Data & Artifact Scope**: Git tracks all source code, configs, prompts, schemas, tests, and curated formal result summaries under `results/` (`pr6_preparation/` five-round configs and metrics, `rq3_paper_20261104_reuse/` statistical summaries and input manifests, and `rq3_stage1_stage2_audit_20261110/` mechanism audit). Raw Gold100 learner observations and human reference files (`data/`), multi-GB per-sample generation dumps (`slots/`, `evaluation_rows.jsonl`), runtime logs, and local notes are not distributed in this repository; tests that depend on local `data/` files skip automatically when absent.

---

## Repository Structure

| Directory | Contents |
| --- | --- |
| `learner_profiling/` | Generation backends, `W1 → W2` runner, async five-round scheduler, RQ3 pipeline, contract validation, and bootstrap evaluation |
| `configs/` | Unified runtime pins ([unified_runtime.json](configs/unified_runtime.json)), model roster ([comparison_models.json](configs/comparison_models.json)), five-round scheduling policy ([formal_repeats_policy.json](configs/formal_repeats_policy.json)), and RQ3 payload templates |
| `prompts/`, `schemas/` | Active Stage 2 mode-split prompts ([v8-restore](prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/index.json)) and `learner_profile_v4` JSON Schema contracts ([v4 Schema Guide](schemas/learner_profile_v4/README.md)) |
| `runtime_patches/` | Model- and environment-specific compatibility patches, enabled per experiment config |
| `scripts/`, `tests/` | Experiment preparation, Slurm submission, preflight, analysis scripts ([Script Index](scripts/README.md)), and regression test suite ([Test Guide](tests/README.md)) |
| `results/` | Six-model five-round formal configs & metric summaries, RQ3 paper summaries, and Stage 1 / Stage 2 mechanism audit ([Results Index](results/README.md)) |

---

## Documentation & Navigation

### Guides & Workflows

| Topic | Document | Scope |
| --- | --- | --- |
| Phase 2 work package | [Work Package Overview](README_DICC.md) | `v4` contracts, two-week observations, concept catalogue, two-stage annotation & gold freeze, sequential runner, and evaluation metrics |
| Results & preparations | [Results Index](results/README.md) | Six-model five-round formal configs & summaries, RQ3 statistical summaries, and mechanism audit |
| Five-round formal profiling | [Single-Engine Async Repeats Guide](README_FORMAL_ASYNC_REPEATS_DICC.md) | Single engine init, `max_num_seqs - 1` cross-round tail overlap, per-learner `W1 → W2`, per-repeat `cache_salt`, and post-generation evaluation |
| Five-round scheduling policy | [Policy Config](configs/formal_repeats_policy.json) | Preserves per-experiment model, seed, prompt, token budgets, and global concurrency |
| RQ3 W1 robustness experiment | [RQ3 Execution Guide](README_RQ3_ROBUSTNESS_DICC.md) | Six-arm equal-length input matching, generation, clean baseline reuse, and cluster bootstrap analysis |
| Unified GPU runtime | [Runtime Guide](README_UNIFIED_RUNTIME_DICC.md), [Config Index](configs/README.md) | Pinned CUDA 12.9 / vLLM 0.28.0 environment and preflight workflow on DICC |
| Model-specific setup | [Qwen3.6 AWQ Guide](README_QWEN36_AWQ_DICC.md), [Qwen3.8 AWQ Guide](README_QWEN38_AWQ_DICC.md) | Primary (`cyankiwi/Qwen3.6-27B-AWQ-INT4`) and comparison (`cyankiwi/Qwen3.8-27B-AWQ-INT4`) setup & preflight |
| Scripts & testing | [Script Index](scripts/README.md), [Test Entry Points & Tiers](tests/README.md) | Preparation, submission, analysis, verification scripts, and tiered regression tests |

### Core Technical Assets

| Asset | Location |
| --- | --- |
| Active Stage 2 mode-split prompt bank | [v8-restore index](prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/index.json), [Prompt Guide](prompts/README.md) |
| Profile contracts & JSON Schemas | [v4 Schema Guide](schemas/learner_profile_v4/README.md), [Contract Validator](learner_profiling/dynamic_contracts.py) |
| Per-week, slot, and sequence metrics | [Metrics Implementation](learner_profiling/dynamic_metrics.py), [Metrics Regression Tests](tests/test_phase2_dynamic_metrics.py) |
| Package manifest | [PACKAGE_MANIFEST.json](PACKAGE_MANIFEST.json) |
