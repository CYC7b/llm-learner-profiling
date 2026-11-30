[English](README.md) | **简体中文**

# RQ3 论文用结果（2026-11-04 复用 clean）

该目录从 DICC 的 `/scr/user/caoyichen/rq3_clean_reuse_verify_20261104` 复制，在仓库中保留论文汇总、分轮指标与执行摘要、正式实验配置、各策略输入匹配/差异清单以及实际使用的 prompt 位置说明。

- [results/rq3_analysis/formal_20261104_reuse/](results/rq3_analysis/formal_20261104_reuse/)：跨策略汇总（`condition_summary.{json,csv}`、`clean_gold_consistent_summary.json`）、bootstrap（`paired_bootstrap.json`）与分析清单（`analysis_manifest.json`）。
- `results/phase2_dynamic/rq3_formal_20261104_reuse_<策略>/`：各策略的鲁棒性指标（`robustness_metrics.json`）、clean W1 准确率、引擎与执行摘要、分轮耗时及各轮清单。
- `results/rq3_preparation/formal_20261104_reuse_<策略>/`：各策略的正式运行配置（`runtime_config.json`、`source_config.json`、`run_plan.json`、`frozen_inputs.json`、`cpu_preflight.json`）。
- [results/rq3_inputs_v7_matched/payload_manifest.json](results/rq3_inputs_v7_matched/payload_manifest.json)：注入文本和构造信息；同目录的 `source_manifest.json`、`slot_manifest.jsonl` 及各策略下的 `input_diffs.jsonl`、`reachability_preflight.jsonl`、`token_lengths.jsonl` 记录来源与等长匹配核验。
- 实际使用的 Stage 2 profiler prompt 见仓库根目录 [prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/](../../prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/)。
- [results/rq3_clean_baseline_20261103_v2/baseline_manifest.json](results/rq3_clean_baseline_20261103_v2/baseline_manifest.json)：复用 clean 基线的来源清单。

本仓库不含原始模型输出、推理文本、逐请求检查点、clean profile 完整记录，也不包含大体积逐样本明细文件（生成模板、逐对结果与失败明细）；这些保存在 DICC 原实验目录，不能仅凭本目录从原始输出重新评估。四个策略各五轮、每轮 500 条生成记录；共有 4 条 schema failure。已冻结的 clean 基线按同一学生和轮次复用，500 条请求经排除 provenance 字段后匹配，原始请求并非逐字节一致。
