[English](README_DICC.md) | **简体中文**

# Phase 2 DICC 工作包

当前主模型使用 `cyankiwi/Qwen3.6-27B-AWQ-INT4`（BF16 计算＋FP8 E5M2 KV），见 [Qwen3.6 AWQ 替换及调优说明](README_QWEN36_AWQ_DICC.zh-CN.md)。对比模型与统一运行环境见 [统一运行环境说明](README_UNIFIED_RUNTIME_DICC.zh-CN.md) 及 [配置索引](configs/README.zh-CN.md)；五轮正式异步运行见 [单引擎异步运行说明](README_FORMAL_ASYNC_REPEATS_DICC.zh-CN.md)。

## 核心模块与实现索引

- [两周动态画像规格与 v4 Schema](schemas/learner_profile_v4/README.md)：连续两周、每 7 天生成/更新一次学习者画像，两端时点分别配有人工作出的冻结金标；KW 支持概念细化、跨周新增与反证消除。
- [v4 合同校验](learner_profiling/dynamic_contracts.py)：[schemas/learner_profile_v4/](schemas/learner_profile_v4/) 定义 availability 占位、可运行输入、模型画像、人工参考槽位和 run envelope，并按属性限定引用时点。
- [两周观察数据构造](learner_profiling/dynamic_inputs.py)：构建 100 名学生、200 个时点的观察记录与请求模板（评测数据文件由本地运行环境提供）；模板留 `previous_profile` 槽位，未注入前不是可运行请求。
- [标注规则与机制](learner_profiling/annotation.py)（投入度策略见 [engagement_policy.py](learner_profiling/engagement_policy.py)）：两阶段标注机制——Stage 1 确定性规则脚本计算合法允许区间基线，Stage 2 由人工逐项审核定稿。
- [金标冻结与校验](learner_profiling/gold_freeze.py)：200 条两周参考槽位经 Stage 1 确定性规则有效区间基线 + Stage 2 由 Yichen Cao 人工逐项审核定稿后冻结（金标文件由本地独立保存，不随仓库分发）。
- [动态 prompt 与合成套件](prompts/README.md)（实现见 [dynamic_synthetic.py](learner_profiling/dynamic_synthetic.py)）：[prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/index.json](prompts/clean_profiler_dynamic_pr6_stage2_v8_restore/index.json) 按五个 `update_mode` 条件拆分系统提示词，配套 [prompts/fixtures/dynamic_profiler_cases_v1.jsonl](prompts/fixtures/dynamic_profiler_cases_v1.jsonl) 两时点语义案例。
- [概念目录构建与快照](learner_profiling/concept_catalogue.py)（schema 见 [concept_catalogue.schema.json](schemas/learner_profile_v4/concept_catalogue.schema.json)）：冻结课程目录与时点快照；概念粒度指标按目录实际映射覆盖度披露。
- [顺序 runner](learner_profiling/dynamic_runner.py)：`python3 -m learner_profiling dynamic-run` 支持阶段调度与逐学生 `per_sequence` 调度；P1 只在本条件内继承，失败退到原始历史重建；长度预检两次、绝不裁剪。
- [时序校验与配对](learner_profiling/dynamic_evaluation.py)：`python3 -m learner_profiling dynamic-validate` 判定引用时点、目录与 lineage、操作与状态互洽，并按 compound key 把槽位与冻结观察、本条件原始 P1、人工金标一对一配对。细化、消除与模型状态纠错三者互不顶替。
- [逐周与动态指标](learner_profiling/dynamic_metrics.py)：`python3 -m learner_profiling dynamic-metrics` 给出每条件 W1/W2/合并与序列指标、conditional 与 end-to-end 两套分母、按学生聚类的 10000 次 PCG64 bootstrap（各条件共用索引）。
- [离线闭环与包检查](learner_profiling/dynamic_offline.py)：`python3 -m learner_profiling dynamic-offline` 用声明为模拟的后端验证完整两周闭环、四类失败注入、历史重建与恢复零重生成；模拟产物不能落进正式结果树，模拟通过在合同上无法冒充目标模型通过。

## 包内清单核验

`PACKAGE_MANIFEST.json` 记录当前仓库内源码、配置、schema、提示词与测试文件清单（不包含本地忽略目录与清单自身）。在本目录执行只读核验：

```bash
python3 - <<'PYVERIFY'
from learner_profiling import dynamic_offline
report = dynamic_offline.check_package()
assert report["package_ready"], report["blocking"]
print("Package manifest OK:", report["manifest_entries"], "files")
PYVERIFY
```
