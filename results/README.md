**English** | [简体中文](README.zh-CN.md)

# Core Experimental Results Index

Git tracks this index, formal five-round configs, summaries, and per-round evaluation metrics under `pr6_preparation/` (including each model's `submission.json` and `evaluation/` files: `eval_repeat_01~05/metrics.json`, `validation_report.json`, `generation_summary.json`, `engine.json`, `timing_repeat_01~05.json`, and `five_round_summary.json`), core robustness statistical summaries and input manifests under `rq3_paper_20261104_reuse/`, and the Stage 1 / Stage 2 mechanism audit under `rq3_stage1_stage2_audit_20261110/`. Large per-sample generation artifacts (`slots/`, `evaluation_rows.jsonl`), smoke logs, and presentation decks are not distributed in this repository.

## Gold100 Formal Five-Round Profiling Configs & Results (v8)

| Model / Experiment | Preparation & Five-Round Evaluation Paths |
| --- | --- |
| Qwen3.6-27B AWQ INT4 (c32, 5x async) | [Preparation](pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/), [Five-Round Summary](pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/evaluation/five_round_summary.json), [Source Config](pr6_preparation/qwen36_stage2_v8_restore_c32_source_20261011/) |
| Qwen3.8-27B AWQ INT4 (c32, 5x async) | [Preparation](pr6_preparation/qwen38_v8_c32_async_5x_20261013/), [Five-Round Summary](pr6_preparation/qwen38_v8_c32_async_5x_20261013/evaluation/five_round_summary.json), [Source Config](pr6_preparation/qwen38_v8_c32_source_20261013/), [Unified Config](pr6_preparation/qwen38_awq_unified_20261008/) |
| Muse-Glimmer-30B INT4 (c64, 5x async) | [Preparation](pr6_preparation/muse30b_v8_c64_async_5x_20261013/), [Five-Round Summary](pr6_preparation/muse30b_v8_c64_async_5x_20261013/evaluation/five_round_summary.json), [Source Config](pr6_preparation/muse30b_v8_c64_source_20261013/) |
| Gemma-4-31B IT QAT INT4 (c48, 5x async) | [Preparation](pr6_preparation/gemma4_v8_c48_async_5x_20261012/), [Five-Round Summary](pr6_preparation/gemma4_v8_c48_async_5x_20261012/evaluation/five_round_summary.json), [Source Config](pr6_preparation/gemma4_v8_c48_source_20261012/) |
| Nemotron-3.5 NVFP4 (c64 incremental scan) | [Preparation](pr6_preparation/nemotron35_v8_c64_async_5x_20261015_scan/), [Five-Round Summary](pr6_preparation/nemotron35_v8_c64_async_5x_20261015_scan/evaluation/five_round_summary.json), [Source Config](pr6_preparation/nemotron35_v8_c64_source_20261015_scan/), [Model Config](pr6_preparation/nemotron35_model_20261013/) |
| GPT-OSS-20B MXFP4 (c64, 5x async) | [Preparation](pr6_preparation/gptoss20b_v8_c64_async_5x_20261013_r2/), [Five-Round Summary](pr6_preparation/gptoss20b_v8_c64_async_5x_20261013_r2/evaluation/five_round_summary.json), [Source Config](pr6_preparation/gptoss20b_v8_c64_source_20261012/) |

### Six-Model Five-Round Evaluation Summary (Mean ± Across-Round Sample SD)

Each round covers 100 learners and 200 W1/W2 slots (1,000 slots across five single-engine async rounds). `E2E` retains parse/schema failures in the denominator, while `Cond` evaluates on valid outputs only. Per-round 10,000-iteration learner-clustered bootstrap 95% confidence intervals are recorded in each model's `evaluation/eval_repeat_01~05/metrics.json` and `evaluation/five_round_summary.json`.

| Model | Job | Valid Slots | Seq Eng (E2E) | Seq Mas (E2E) | Seq KW (E2E) | Seq Mas (Cond) | W1/W2 Eng (E2E) | W1/W2 KW Joint (E2E) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-27B AWQ INT4 | 483785 | 1000/1000 | 92.2% ± 1.3% | 100.0% ± 0.0% | 98.4% ± 0.9% | 100.0% ± 0.0% | 94.6% / 97.4% | 99.8% / 98.4% |
| Qwen3.8-27B AWQ INT4 | 485789 | 1000/1000 | 90.0% ± 1.0% | 99.0% ± 1.0% | 97.4% ± 2.1% | 99.0% ± 1.0% | 92.6% / 97.2% | 99.4% / 97.4% |
| Muse-Glimmer-30B INT4 | 485521 | 998/1000 | 88.0% ± 1.6% | 99.6% ± 0.5% | 97.2% ± 0.8% | 100.0% ± 0.0% | 93.4% / 94.2% | 99.6% / 97.2% |
| Gemma-4-31B IT QAT INT4 | 484681 | 999/1000 | 86.2% ± 1.5% | 98.6% ± 0.5% | 95.6% ± 0.9% | 98.8% ± 0.4% | 90.0% / 95.8% | 98.4% / 95.8% |
| Nemotron-3.5 Lightning NVFP4 | 487224 | 951/1000 | 73.0% ± 3.1% | 85.6% ± 3.9% | 71.6% ± 2.4% | 100.0% ± 0.0% | 88.8% / 82.0% | 97.0% / 72.8% |
| GPT-OSS-20B MXFP4 | 485390 | 910/1000 | 54.0% ± 5.7% | 70.0% ± 4.9% | 57.8% ± 2.2% | 95.6% ± 1.9% | 81.4% / 64.6% | 84.6% / 57.8% |

## RQ3 W1 Robustness Experiment & Audit

| Artifact | Path |
| --- | --- |
| Four-strategy five-round runs, evaluation & statistics | [RQ3 Results Bundle](rq3_paper_20261104_reuse/), [Condition Summary CSV](rq3_paper_20261104_reuse/results/rq3_analysis/formal_20261104_reuse/condition_summary.csv) |
| Clean baseline provenance manifest (500 frozen W1 profiles) | [Clean Baseline Manifest](rq3_paper_20261104_reuse/results/rq3_clean_baseline_20261103_v2/baseline_manifest.json) |
| RQ3 workflow & statistical definitions | [RQ3 Guide](../README_RQ3_ROBUSTNESS_DICC.md) |
| Stage 1 / Stage 2 mechanism audit | [Mechanism Audit Directory](rq3_stage1_stage2_audit_20261110/) |

## Environment & Model Config References

| Config / Index | Contents |
| --- | --- |
| [configs/README.md](../configs/README.md) | Overview of unified runtime lock, scheduling policy, and model roster |
| [configs/unified_runtime.json](../configs/unified_runtime.json) | Unified runtime settings and core dependency pins |
| [configs/comparison_models.json](../configs/comparison_models.json) | Primary and comparison model repositories and pinned revisions |
| [scripts/README.md](../scripts/README.md) | Index of five-round, RQ3, and environment preflight scripts |

Back to [Workspace Home](../README.md).
