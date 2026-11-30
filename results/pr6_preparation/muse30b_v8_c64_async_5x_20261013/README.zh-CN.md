[English](README.md) | **简体中文**

# Muse Glimmer 30B INT4，v8 任务，并发 64：五轮单引擎异步准备

来源 `muse30b_v8_c64_source_20261013`，由 `scripts/prepare_muse_v8_formal_source.py` 派生：
任务设置与 483785（Qwen3.6 v8）相同（v8 restore prompt、DTO v2、Stage 1 协议 `stage1_results_v4_low_floor`、习题表编码、
seed `20261004`、思考预算 16384、输出上限 49152、提交宽度 100、policy v3），另加 `require_evidence_refs: true`
（与 Gemma 484681、GPT-OSS 485390 相同）。

模型设置沿用统一运行时验证过的 Muse 配置：INT4 AutoRound compressed-tensors，`muse_glimmer_json` 推理解析插件
（按包内相对路径 `learner_profiling/muse_json_reasoning.py` 固定，哈希不变），reasoning_strength high；
FLASHINFER（FlashInfer 0.6.16.post3，head_dim 128）加 FP8 E5M2 KV。架构为稠密 52 层，3:1 滑动窗口 2048 / 全局注意力，
每层 2 个 KV head，KV 占用很小。

实验设置（2026-10-13）：跳过单独冒烟直接运行正式五轮实验，并发 64，推理强度 high。Muse 此前在大并发正式任务下的吞吐与输出长度均未实测，因此 walltime 取 12 小时（long QoS）。生成进程在完成后用 os._exit 退出，启动器另有 300 秒的退出看门狗。
