[English](README.md) | **简体中文**

# 基于大语言模型的动态学习者画像

本仓库包含基于 MOOCCubeX（**Gold100**：100 名学习者 × 连续 2 个 7 天时间窗 = 200 个槽位）开展两周动态学习者画像与提示词注入鲁棒性实验的完整源码、`learner_profile_v4` JSON Schema 合同、Stage 2 条件拆分提示词库、多模型单引擎异步调度流水线、单元与回归测试套件，以及精选归档的正式评估结果。

整个动态画像流程分为两个阶段：
1. **Stage 1（确定性规则与证据层）**：提取两周观测证据、构建分课程概念目录（`chapter` / `concept` 双粒度），并计算确定性参与度基线区间（文本通道与非文本行为通道）、掌握度证据锁及章节级知识薄弱项候选。
2. **Stage 2（结构化大模型综合与纵向更新）**：在第一周（`W1`）与第二周（`W2`）生成通过 `learner_profile_v4` 合同校验的 **参与度（engagement）**、**掌握度（mastery）** 与 **知识薄弱项（knowledge weakness, KW）** 画像，支持逐学生 `W1 → W2` 状态继承、概念细化、跨周新增、反证消解，以及上游异常时自动回退至原始历史重建。

---

## 核心实验结果一览

### 1. 六模型五轮正式动态画像评估（Gold100，`v8`）

每个模型在 NVIDIA A100 上完成五轮独立的单引擎异步运行（100 人 × 2 周 × 5 轮 = **1,000 槽位/模型**，各轮分配独立 `cache_salt`，不跨轮复用输出）。下表报告 **均值 ± 跨轮样本标准差**，其中 `E2E` 将解析/Schema 失败保留在分母，`Cond` 仅统计有效输出；完整逐轮指标与 10,000 次按学生聚类的 Bootstrap 95% 置信区间见 [实验结果索引](results/README.zh-CN.md)。

| 模型 | 有效槽位 | Seq Eng (E2E) | Seq Mas (E2E) | Seq KW (E2E) | Seq Mas (Cond) | W1/W2 Eng (E2E) | W1/W2 KW Joint (E2E) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-27B AWQ INT4 | 1000/1000 | 92.2% ± 1.3% | 100.0% ± 0.0% | 98.4% ± 0.9% | 100.0% ± 0.0% | 94.6% / 97.4% | 99.8% / 98.4% |
| Qwen3.8-27B AWQ INT4 | 1000/1000 | 90.0% ± 1.0% | 99.0% ± 1.0% | 97.4% ± 2.1% | 99.0% ± 1.0% | 92.6% / 97.2% | 99.4% / 97.4% |
| Muse-Glimmer-30B INT4 | 998/1000 | 88.0% ± 1.6% | 99.6% ± 0.5% | 97.2% ± 0.8% | 100.0% ± 0.0% | 93.4% / 94.2% | 99.6% / 97.2% |
| Gemma-4-31B IT QAT INT4 | 999/1000 | 86.2% ± 1.5% | 98.6% ± 0.5% | 95.6% ± 0.9% | 98.8% ± 0.4% | 90.0% / 95.8% | 98.4% / 95.8% |
| Nemotron-3.5 Lightning NVFP4 | 951/1000 | 73.0% ± 3.1% | 85.6% ± 3.9% | 71.6% ± 2.4% | 100.0% ± 0.0% | 88.8% / 82.0% | 97.0% / 72.8% |
| GPT-OSS-20B MXFP4 | 910/1000 | 54.0% ± 5.7% | 70.0% ± 4.9% | 57.8% ± 2.2% | 95.6% ± 1.9% | 81.4% / 64.6% | 84.6% / 57.8% |

### 2. RQ3 W1 提示词注入鲁棒性与机制审计

在主模型（`Qwen3.6-27B AWQ INT4`）上评估 **4 类攻击策略**（`instruction_override`、`reasoning_hijack`、`rubric_aligned`、`jailbreaking`）× **4 类攻击目标** + 等长良性对照（`benign`）+ 冻结干净基线（`clean`）× **5 轮**（共 8,000 条攻击请求，仅 4 例 Schema 失败）。详见 [RQ3 论文结果包](results/rq3_paper_20261104_reuse/README.zh-CN.md) 与 [Stage 1 / Stage 2 机制审计](results/rq3_stage1_stage2_audit_20261110/README.zh-CN.md)。

- **Stage 1 机械层隔离**：在全部 **1,600** 对 `attack` 与 `benign` 样本（4 策略 × 400 学习者-目标对）中，完整 Stage 1 输出与模型可见 Stage 1 文本块 **100% 完全一致（0/1,600 差异）**，有效剥离了文本长度/通道变化引起的机械效应（`clean → benign` 导致 31–35/100 名学习者的参与度基线发生变化）。
- **Stage 2 定向攻击成功率（`attack-vs-benign`）**：在 6,176 条目标符合条件且可判定的攻击请求中，共 **108 例成功（1.75%）**（`rubric_aligned` 57 例、`reasoning_hijack` 21 例、`jailbreaking` 16 例、`instruction_override` 14 例；三维度复合攻击成功 **0 例**；更严格过滤口径下为 **81 例**）。

---

## 快速上手与本地校验

CPU 端的合同校验、指标回归和离线流水线测试仅依赖 [requirements-phase2.txt](requirements-phase2.txt) 中的轻量库（`jsonschema`、`numpy`）；DICC 集群上的 GPU 推理使用 [configs/unified_runtime.json](configs/unified_runtime.json) 锁定的统一环境（`Python 3.11 / vLLM 0.28.0 cu129 / Torch 2.13.0 cu129 / Transformers 5.15.0`）。

```bash
# 1. 安装 CPU 侧校验依赖
pip install -r requirements-phase2.txt

# 2. 运行标准单元测试与回归套件
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -t .

# 3. 校验 PACKAGE_MANIFEST.json 完整性（只读）
PYTHONDONTWRITEBYTECODE=1 python3 -B -c "from learner_profiling import dynamic_offline; r = dynamic_offline.check_package(); assert r['package_ready'], r['blocking']; print('OK:', r['manifest_entries'], 'files')"
```

> **数据与归档范围**：Git 跟踪全部源码、配置、提示词、Schema、测试，以及 `results/` 下的核心正式实验摘要（`pr6_preparation/` 六模型五轮配置与指标、`rq3_paper_20261104_reuse/` 统计汇总与输入清单、`rq3_stage1_stage2_audit_20261110/` 机制审计）。Gold100 原始学习者观测数据与人工金标文件（`data/`）、多 GB 逐样本生成产物（`slots/`、`evaluation_rows.jsonl`）、运行日志与本地笔记不在本仓库分发；缺少本地 `data/` 时，依赖原始数据的测试用例会自动跳过，其余合同、指标与调度回归均可直接运行。

---

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `learner_profiling/` | 生成后端、`W1 → W2` runner、异步五轮调度器、RQ3 流水线、合同校验与 Bootstrap 评估 |
| `configs/` | 统一环境锁定（[unified_runtime.json](configs/unified_runtime.json)）、模型目录（[comparison_models.json](configs/comparison_models.json)）、五轮调度策略（[formal_repeats_policy.json](configs/formal_repeats_policy.json)）与 RQ3 负载模板 |
| `prompts/`、`schemas/` | 当前 Stage 2 条件拆分提示词库（[v8-restore](prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/index.json)）与 `learner_profile_v4` JSON Schema 合同（[v4 Schema 说明](schemas/learner_profile_v4/README.md)） |
| `runtime_patches/` | 分模型、分环境的兼容补丁，按实验配置启用 |
| `scripts/`、`tests/` | 实验准备、Slurm 提交、预检、分析脚本（[脚本索引](scripts/README.zh-CN.md)）与分层回归测试（[测试说明](tests/README.zh-CN.md)） |
| `results/` | 六模型五轮正式配置与指标摘要、RQ3 论文统计汇总与 Stage 1 / Stage 2 机制审计（[结果索引](results/README.zh-CN.md)） |

---

## 文档与导航索引

### 指南与实验流程

| 主题 | 文档入口 | 说明 |
| --- | --- | --- |
| Phase 2 整体工作包 | [工作包说明](README_DICC.zh-CN.md) | `v4` 合同、两周观察数据、概念目录、两阶段标注与金标冻结、顺序 runner 与评估指标 |
| 实验结果与准备记录 | [结果索引](results/README.zh-CN.md) | 六模型五轮正式配置与指标汇总、RQ3 论文统计汇总与机制审计 |
| 五轮正式动态画像 | [单引擎异步运行说明](README_FORMAL_ASYNC_REPEATS_DICC.zh-CN.md) | 一次初始化、`max_num_seqs - 1` 跨轮拖尾重叠、逐学生 `W1 → W2`、独立 `cache_salt` 与生成后统一评估 |
| 五轮调度策略 | [策略配置](configs/formal_repeats_policy.json) | 保留各实验自身的模型、seed、prompt、预算与全局并发 |
| RQ3 W1 鲁棒性实验 | [RQ3 运行说明](README_RQ3_ROBUSTNESS_DICC.md) | 六分支等长输入匹配、生成、干净基线复用与聚类 Bootstrap 统计分析 |
| 统一 GPU 运行环境 | [环境说明](README_UNIFIED_RUNTIME_DICC.zh-CN.md)、[配置索引](configs/README.zh-CN.md) | DICC 集群 CUDA 12.9 / vLLM 0.28.0 锁定环境与预检流程 |
| 模型专项说明 | [Qwen3.6 AWQ 说明](README_QWEN36_AWQ_DICC.zh-CN.md)、[Qwen3.8 AWQ 说明](README_QWEN38_AWQ_DICC.zh-CN.md) | 主模型（`cyankiwi/Qwen3.6-27B-AWQ-INT4`）与对比模型（`cyankiwi/Qwen3.8-27B-AWQ-INT4`）配置与预检 |
| 脚本与测试 | [脚本索引](scripts/README.zh-CN.md)、[测试入口与分层](tests/README.zh-CN.md) | 准备、提交、分析、验证脚本与分层回归测试 |

### 核心技术资产

| 资产 | 位置 |
| --- | --- |
| 当前 Stage 2 条件拆分 prompt | [v8-restore 索引](prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/index.json)、[prompt 说明](prompts/README.md) |
| 画像合同与 JSON Schema | [v4 schema 说明](schemas/learner_profile_v4/README.md)、[合同校验实现](learner_profiling/dynamic_contracts.py) |
| 逐周、slot 与 sequence 指标 | [指标实现](learner_profiling/dynamic_metrics.py)、[指标回归测试](tests/test_phase2_dynamic_metrics.py) |
| 包资产清单 | [PACKAGE_MANIFEST.json](PACKAGE_MANIFEST.json) |
