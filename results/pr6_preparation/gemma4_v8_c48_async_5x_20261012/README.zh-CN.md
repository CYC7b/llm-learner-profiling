[English](README.md) | **简体中文**

# Gemma 4 31B IT QAT INT4，v8 任务，并发 48：五轮单引擎异步准备

来源 `gemma4_v8_c48_source_20261012`，从冒烟 483972 的 Triton 分支配置派生。任务设置与 483785（Qwen3.6 v8）相同：v8 restore prompt、DTO v2、Stage 1 协议
`stage1_results_v4_low_floor`、习题表编码、seed `20261004`、思考预算 16384、输出上限 49152、提交宽度 100、policy v3。

与 483785 的差别：模型（Gemma 4 31B IT QAT INT4，gemma4 推理解析器）；attention 为 TRITON_ATTN 加 SM80 E5M2 补丁
（冒烟中 FlashInfer 0.7 候选启动失败）；并发 48（冒烟只验证了 32，无抢占）；`require_evidence_refs: true`
（Stage 1 已排除 insufficient_evidence 时，Engagement/Mastery 的 evidence_refs 至少 1 个；冒烟中 3/64 槽位因此 schema 失败）。

冒烟（并发 32）吞吐约 122 token/s，平均每请求输出约 4,600 token；五轮预计生成 9–10.5 小时，walltime 12 小时。
并发 48 可能出现抢占；`generation_summary.json` 记录抢占次数与 KV 使用率。
