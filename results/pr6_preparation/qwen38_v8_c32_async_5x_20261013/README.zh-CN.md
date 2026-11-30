[English](README.md) | **简体中文**

# Qwen3.8-27B AWQ INT4，v8 任务，并发 32：五轮单引擎异步准备

来源 `qwen38_v8_c32_source_20261013`，模型设置取自 `qwen38_awq_unified_20261008`（2026-10-08 以原生 AWQ INT4 替换 IQ3_S GGUF）；任务设置与引擎参数与
483785（Qwen3.6 v8）完全相同（v8 restore prompt、DTO v2、Stage 1 协议 `stage1_results_v4_low_floor`、习题表编码、
seed `20261004`、思考预算 16384、输出上限 49152、提交宽度 100、FLASHINFER + FP8 E5M2 KV、并发 32、policy v3），
另加 `require_evidence_refs: true`（与 Gemma 484681、GPT-OSS 485390、Muse 485521 相同）。

Qwen3.8 与 Qwen3.6 架构相同（Qwen3_5ForConditionalGeneration，64 层，hidden 5120），推理解析器 qwen3、
enable_thinking 开启，仅聊天模板不同。此前未在 GPU 上生成过；不冒烟，直接正式。walltime 8 小时（483785 用时 4.6 小时）。
