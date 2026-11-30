[English](README.md) | **简体中文**

# 当前测试入口

当前正式输入是 **Gold100：100 位学生、200 个 W1/W2 slot**（原始数据文件由本地运行环境提供，不在仓库内分发；未提供本地数据时，依赖 Gold100 数据的测试用例会自动跳过，其余合同、指标与配置回归测试可直接运行）。
runner、评估配对和异步五轮的日常行为测试从 Gold100 中选取少量学生；
指标测试使用可手算的小型 fixture。

```bash
# 全套常规单元测试（不扫描集成慢测试）
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -t .

# 核心动态流水线与五轮异步回归
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest \
  tests.test_phase2_dynamic_runner \
  tests.test_phase2_dynamic_evaluation \
  tests.test_phase2_dynamic_metrics \
  tests.test_phase2_dynamic_offline \
  tests.test_async_formal_repeats \
  tests.test_rq3

# 完整 Gold100 CPU 集成：一次模拟生成、逐学生 W1→W2、评估和统计
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests.integration.check_gold100_pipeline -v
```

完整 100 人集成检查使用 `check_*.py` 文件名，需显式选择；`pytest` 与 `unittest discover` 默认只收集 `test_*.py`。
这些 CPU 模拟检查不替代 GPU 验证。新五轮正式实验统一使用 `configs/formal_repeats_policy.json` 和 `scripts/prepare_formal_async_repeats.py` / `scripts/formal_async_repeats.sbatch` 入口。

## 主要测试模块说明

- `test_phase2_dynamic_cohort.py`：7 天窗口边界划分、已有空周保留、跨课程窗口隔离与队列选择校验（对应 `learner_profiling/dynamic_cohort.py`）。
- `test_phase2_dynamic_contracts.py`：`schemas/learner_profile_v4/` 合法/非法夹具验证，覆盖 W1 初始化、W2 状态继承、跨周新增、反证消除、无新证据延续，以及未知目录项、越界引用、未审核槽位等拒绝条件（对应 `schemas/learner_profile_v4/README.md` 与 `learner_profiling/dynamic_contracts.py`）。
- `test_phase2_concept_catalogue.py`：概念目录 `material_view` 盲化、跨大纲同主题合并、跨课程同名隔离、时点快照单调性与 v4 目录合同校验（对应 `learner_profiling/concept_catalogue.py`）。
- `test_phase2_dynamic_inputs.py`：单周事件统计重算、空周处理、重复导入识别、W2 历史账本完整性与请求模板隔离校验（对应 `learner_profiling/dynamic_inputs.py`）。
- `test_phase2_annotation.py` & `test_engagement_behaviour_channel.py`：Stage 1 确定性规则有效区间基线（含文本通道与无文本行为通道）、章节错题候选门槛、W1→W2 审核闸门及盲化检查（对应 `learner_profiling/annotation.py` 与 `learner_profiling/engagement_policy.py`）。
- `test_phase2_gold_freeze.py` & `test_phase2_human_reference_contract.py`：Stage 2 人工逐项审核元数据校验、拒绝未审核 Stage 1 规则基线或模型输出冒充金标、W1 先于 W2 顺序，以及统一人工参考合同与严格模型输出合同校验（对应 `learner_profiling/gold_freeze.py`）。
- `test_phase2_dynamic_synthetic.py`：动态提示词按 `update_mode` 条件拆分渲染、两时点语义案例结构合法性与教学判据校验（对应 `prompts/README.md` 与 `learner_profiling/dynamic_synthetic.py`）。
- `test_phase2_dynamic_runner.py`：W1→W2 状态继承、结构/语义失败触发 `history_reconstruction`、请求长度双预检、显式基础设施重试与断点零重生成恢复（对应 `learner_profiling/dynamic_runner.py`）。
- `test_phase2_dynamic_evaluation.py`：引用时点边界、细化/消除/模型自纠区分、操作与状态互洽，以及按 compound key 进行槽位配对（对应 `learner_profiling/dynamic_evaluation.py`）。
- `test_phase2_dynamic_metrics.py`：四序列手算夹具上的 conditional / end-to-end 双分母指标、细化计分与按学生聚类的 PCG64 bootstrap（对应 `learner_profiling/dynamic_metrics.py`）。
- `test_phase2_dynamic_offline.py`：`PACKAGE_MANIFEST.json` 清单完整性检查与 v4 验证回执闸门校验（对应 `learner_profiling/dynamic_offline.py`）。
- `test_phase2_v4_profile_walker.py`、`test_lineage_wire_normalize.py`、`test_catalogue_projection_fill.py`、`test_require_evidence_refs.py`、`test_stage1_kw_message_print.py`：紧凑句柄（`eN`/`kN`）DTO 编码、确定性 v4 画像组装与解码约束校验。
- `test_async_formal_repeats.py` & `test_formal_generation_exit.py`：单引擎五轮异步调度、逐学生 W1→W2 推进、`max_num_seqs - 1` 跨轮放行阈值、轮间 `cache_salt` 隔离与致命错误停机。
- `test_rq3.py`：RQ3 六分支鲁棒性输入构造、384-token 上限与全提示等长匹配、Clean 基线复用、ASR/AFR/PDR 指标与分层聚类 bootstrap。
- `test_phase2_model_profiles.py`、`test_qwen38_awq_replacement.py`、`test_gemma_*.py`、`test_gptoss_*.py`、`test_harmony_mode_kw_and_dto_failure.py`、`test_nemotron_profile.py`、`test_unified_gptoss_vllm028.py`、`test_phase2_xgrammar_integration.py`、`test_thinking_budget_scan.py`：多模型运行配置、Harmony/Gemma/Muse/Nemotron 推理解析与统一环境兼容性回归。
