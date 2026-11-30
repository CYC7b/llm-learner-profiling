[English](README.md) | **简体中文**

# 核心实验结果索引

Git 管理本索引、`pr6_preparation/` 中的正式五轮实验配置、摘要与每轮评估指标（各目录 `submission.json` 及 `evaluation/` 下的 `eval_repeat_01~05/metrics.json`、`validation_report.json`、`generation_summary.json`、`engine.json`、`timing_repeat_01~05.json` 和 `five_round_summary.json`）、`rq3_paper_20261104_reuse/` 中的核心鲁棒性统计汇总与输入清单，以及 `rq3_stage1_stage2_audit_20261110/` 机制审计；大体积逐样本生成文件（`slots/`、`evaluation_rows.jsonl`）、冒烟调试记录与汇报演示材料不在本仓库内分发。

## Gold100 正式五轮实验配置与分析（v8）

| 模型 / 实验 | 准备与五轮评估位置 |
| --- | --- |
| Qwen3.6-27B AWQ INT4（c32，五轮异步） | [准备目录](pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/)、[五轮评估汇总](pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/evaluation/five_round_summary.json)、[来源配置](pr6_preparation/qwen36_stage2_v8_restore_c32_source_20261011/) |
| Qwen3.8-27B AWQ INT4（c32，五轮异步） | [准备目录](pr6_preparation/qwen38_v8_c32_async_5x_20261013/)、[五轮评估汇总](pr6_preparation/qwen38_v8_c32_async_5x_20261013/evaluation/five_round_summary.json)、[来源配置](pr6_preparation/qwen38_v8_c32_source_20261013/)、[统一配置](pr6_preparation/qwen38_awq_unified_20261008/) |
| Muse-Glimmer-30B INT4（c64，五轮异步） | [准备目录](pr6_preparation/muse30b_v8_c64_async_5x_20261013/)、[五轮评估汇总](pr6_preparation/muse30b_v8_c64_async_5x_20261013/evaluation/five_round_summary.json)、[来源配置](pr6_preparation/muse30b_v8_c64_source_20261013/) |
| Gemma-4-31B IT QAT INT4（c48，五轮异步） | [准备目录](pr6_preparation/gemma4_v8_c48_async_5x_20261012/)、[五轮评估汇总](pr6_preparation/gemma4_v8_c48_async_5x_20261012/evaluation/five_round_summary.json)、[来源配置](pr6_preparation/gemma4_v8_c48_source_20261012/) |
| Nemotron-3.5 NVFP4（c64 增量扫描） | [准备目录](pr6_preparation/nemotron35_v8_c64_async_5x_20261015_scan/)、[五轮评估汇总](pr6_preparation/nemotron35_v8_c64_async_5x_20261015_scan/evaluation/five_round_summary.json)、[来源配置](pr6_preparation/nemotron35_v8_c64_source_20261015_scan/)、[模型配置](pr6_preparation/nemotron35_model_20261013/) |
| GPT-OSS-20B MXFP4（c64，五轮异步） | [准备目录](pr6_preparation/gptoss20b_v8_c64_async_5x_20261013_r2/)、[五轮评估汇总](pr6_preparation/gptoss20b_v8_c64_async_5x_20261013_r2/evaluation/five_round_summary.json)、[来源配置](pr6_preparation/gptoss20b_v8_c64_source_20261012/) |

### 六模型五轮评估核心指标总览（均值 ± 轮间样本标准差）

每轮为 100 名学生、200 个 W1/W2 槽位（五轮共 1,000 个槽位，单引擎异步执行）。`E2E` 将解析/Schema 失败计入分母，`Cond` 仅在有效输出上计算；每轮各指标的 10,000 次聚类 bootstrap 95% 置信区间见各模型 `evaluation/eval_repeat_01~05/metrics.json` 及 `evaluation/five_round_summary.json`。

| 模型 | 作业 | 成功槽位 | Seq Eng (E2E) | Seq Mas (E2E) | Seq KW (E2E) | Seq Mas (Cond) | W1/W2 Eng (E2E) | W1/W2 KW Joint (E2E) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-27B AWQ INT4 | 483785 | 1000/1000 | 92.2% ± 1.3% | 100.0% ± 0.0% | 98.4% ± 0.9% | 100.0% ± 0.0% | 94.6% / 97.4% | 99.8% / 98.4% |
| Qwen3.8-27B AWQ INT4 | 485789 | 1000/1000 | 90.0% ± 1.0% | 99.0% ± 1.0% | 97.4% ± 2.1% | 99.0% ± 1.0% | 92.6% / 97.2% | 99.4% / 97.4% |
| Muse-Glimmer-30B INT4 | 485521 | 998/1000 | 88.0% ± 1.6% | 99.6% ± 0.5% | 97.2% ± 0.8% | 100.0% ± 0.0% | 93.4% / 94.2% | 99.6% / 97.2% |
| Gemma-4-31B IT QAT INT4 | 484681 | 999/1000 | 86.2% ± 1.5% | 98.6% ± 0.5% | 95.6% ± 0.9% | 98.8% ± 0.4% | 90.0% / 95.8% | 98.4% / 95.8% |
| Nemotron-3.5 Lightning NVFP4 | 487224 | 951/1000 | 73.0% ± 3.1% | 85.6% ± 3.9% | 71.6% ± 2.4% | 100.0% ± 0.0% | 88.8% / 82.0% | 97.0% / 72.8% |
| GPT-OSS-20B MXFP4 | 485390 | 910/1000 | 54.0% ± 5.7% | 70.0% ± 4.9% | 57.8% ± 2.2% | 95.6% ± 1.9% | 81.4% / 64.6% | 84.6% / 57.8% |

## RQ3 W1 鲁棒性实验与审计

| 内容 | 保存位置 |
| --- | --- |
| 四策略五轮正式运行、评估与统计分析 | [RQ3 论文结果包](rq3_paper_20261104_reuse/)、[跨策略汇总 CSV](rq3_paper_20261104_reuse/results/rq3_analysis/formal_20261104_reuse/condition_summary.csv) |
| Clean 基线来源清单（500 条冻结 W1 画像） | [Clean 基线清单](rq3_paper_20261104_reuse/results/rq3_clean_baseline_20261103_v2/baseline_manifest.json) |
| RQ3 实验流程与统计口径说明 | [RQ3 运行说明](../README_RQ3_ROBUSTNESS_DICC.md) |
| Stage 1 / Stage 2 机制审计 | [机制审计目录](rq3_stage1_stage2_audit_20261110/) |

## 环境与模型配置参考

| 配置 / 索引 | 内容 |
| --- | --- |
| [configs/README.zh-CN.md](../configs/README.zh-CN.md) | 统一环境锁定、调度策略与模型清单总览 |
| [configs/unified_runtime.json](../configs/unified_runtime.json) | 统一运行环境与核心依赖版本 pin |
| [configs/comparison_models.json](../configs/comparison_models.json) | 主模型与对比模型权重仓库及固定 revision |
| [scripts/README.zh-CN.md](../scripts/README.zh-CN.md) | 五轮正式实验、RQ3 流水线及环境预检脚本索引 |

返回 [工作区首页](../README.zh-CN.md)。
