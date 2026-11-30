[English](README.md) | **简体中文**

# GPT-OSS-20b MXFP4，v8 任务，并发 64：五轮单引擎异步准备（r2）

来源 `gptoss20b_v8_c64_source_20261012`，从冒烟 484914 的配置派生，除运行编号外不变。任务设置与 483785（Qwen3.6 v8）相同：v8 restore prompt、DTO v2、Stage 1 协议
`stage1_results_v4_low_floor`、习题表编码、seed `20261004`、思考预算 16384、输出上限 49152、提交宽度 100、policy v3；
另加 `require_evidence_refs: true`（与 Gemma 484681 相同）。

模型设置沿用统一运行时配置：MXFP4 权重、Harmony 输出（openai_gptoss 解析器）、reasoning effort medium；TRITON_ATTN 加 SM80
E5M2 与 Harmony 思考预算补丁（GPT-OSS 使用 attention sink，vLLM 0.28 在 SM80 上只有 Triton 支持）。补丁按包内相对路径固定。

冒烟 484914 未通过：128 个槽位中 11 个 W2 候选决策自相矛盾（kept 的候选不在活动集合中），5 个在 JSON 答案中用满
49152 token（3 个空白失控，2 个证据编号枚举）。实验决策（2026-10-13）：保持原配置运行正式实验作为模型对比数据点，
失败槽位如实计入。冒烟吞吐约 291 token/s（并发 64，无抢占），每槽位平均输出约 4,800 token；五轮预计 4–5 小时，walltime 8 小时。

第一次提交 485384 在引擎启动后的设置核对处停止：vLLM 把冻结的量化 `mxfp4` 报告为 `gpt_oss_mxfp4`（同一权重）。
`learner_profiling/async_repeats.py` 现在接受这一同义名；实验设置不变（运行指纹 d1a59d86… 与 r1 相同）。
