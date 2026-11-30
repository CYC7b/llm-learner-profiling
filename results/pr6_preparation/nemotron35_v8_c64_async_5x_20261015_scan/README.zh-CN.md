[English](README.md) | **简体中文**

# Nemotron 3.5 Lightning 30B-A3B NVFP4，v8 任务，并发 64：五轮单引擎异步准备（r4，E4M3 KV，思考预算增量扫描补丁）

检查点：nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 @ bee75962（ModelOpt 混合精度：
专家 W4A16 NVFP4，Mamba 投影 FP8），下载到 `/scr/user/caoyichen/models/nemotron3.5-lightning-30b-a3b-nvfp4`，
62 个文件逐一核对大小与 LFS sha256。模型配置 `nemotron35_model_20261013` 由 `scripts/build_model_profile_config.py`
在 DICC 上生成（对每个权重分片计算哈希），来源为 483785 的任务配置；正式来源 `nemotron35_v8_c64_source_20261013`
由 `scripts/prepare_nemotron_v8_formal_source.py` 加上 CUDA graph 捕获上限 64 与 `require_evidence_refs`。

架构：NemotronH 混合（23 层 Mamba2、23 层 MoE（128 专家，每 token 激活 6 个，约 3B）、6 层注意力，2 个 KV head）。
引擎：FLASHINFER，KV 为 FP8 E4M3（使用检查点自带的校准缩放系数）。第一次提交 485890 的配置写的是 `auto`，
误以为会保持 BF16；实际 vLLM 0.28 在 `auto` 下沿用检查点的 FP8 KV 方案得到 fp8_e4m3（NVIDIA 的 A100 方案同样如此），
启动后核对因此停止。引擎在 A100 上已用 E4M3 KV 完成启动与 CUDA graph 捕获，自 2026-10-14 起显式固定 `fp8_e4m3`。量化 `modelopt_mixed`（SM80 上 NVFP4 层走 Marlin W4A16，未启用 humming）。
推理：qwen3 解析器（官方 nemotron_v3 是其子类，开启思考时行为相同），enable_thinking 开启，思考预算 16384，输出上限 49152。

初始实验设置（2026-10-13）：采用官方 NVFP4 权重、直接运行正式五轮实验、并发 64、排在 Qwen3.8 485789 之后运行；因吞吐未实测，walltime 设为 12 小时（long QoS）。

486323（12 小时）在第 4 轮中途预计超时：输出中位数约 17,400 token，66% 的请求用满 16,384 的思考预算，吞吐约 299 token/s。
随后准备了除 walltime 放宽至 24 小时（long QoS 上限 3 天）外其余配置完全相同的重跑方案，计划在 486323 结束后执行。

r4（2026-10-15）：慢的原因是 vLLM 0.28 的思考预算状态在每一步对每个请求重新复制并扫描全部已生成 token（随思考长度平方增长）。
`runtime_patches/thinking_budget_scan_028` 只跳过已扫描过的 token，不改变任何预算判断（在 DICC 上对已安装的 vLLM 0.28 做了 3,000 组
逐步状态等价测试）。基准 487019：8,192 个强制 token，无预算 2,919、原版预算 1,441、打补丁 2,918 token/s。启动器按配置中的
`unified_runtime.thinking_budget_scan` 加载该补丁，生成进程会确认补丁已激活。walltime 12 小时（预计 3–6 小时）。
