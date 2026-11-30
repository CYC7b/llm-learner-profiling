[English](README.md) | **简体中文**

# 配置索引

| 文件 | 用途 |
| --- | --- |
| [formal_repeats_policy.json](formal_repeats_policy.json) | 后续五轮正式实验的单引擎异步调度策略 |
| [unified_runtime.json](unified_runtime.json) | 统一环境安装与版本要求 |
| [unified_requirements.lock](unified_requirements.lock) | 统一环境依赖锁 |
| [comparison_models.json](comparison_models.json) | 模型权重及固定 revision；包含保留的历史模型信息 |

每次实验的完整参数不放在这里：见 `results/pr6_preparation/<实验名>/runtime_config.json`、`run_plan.json` 和冻结清单。新配置须重新准备、预检；不要覆盖历史实验配置。

运行入口见 [工作区首页](../README.zh-CN.md) 和 [五轮正式流程](../README_FORMAL_ASYNC_REPEATS_DICC.zh-CN.md)。
