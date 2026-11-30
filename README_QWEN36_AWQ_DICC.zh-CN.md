[English](README_QWEN36_AWQ_DICC.md) | **简体中文**

# DICC Qwen3.6 AWQ INT4 替换与推理设置

当前主模型选用 `cyankiwi/Qwen3.6-27B-AWQ-INT4`，固定提交
`e5cc0400fb2403c437c2c40a7c52fb5ae93fda18`。权重目录为
`/scr/user/caoyichen/models/qwen3.6-27b-awq-int4`。
四个权重分片共 20,443,989,280 字节，即 20.44 GB / 19.04 GiB；包括 tokenizer、
配置和说明在内的仓库文件共 20,467,236,253 字节。文件大小不等于 GPU 总显存占用。
所有 LFS 文件逐个核对发布者 SHA-256，普通文件核对 Git blob ID。

## 统一环境

| 设置 | 当前选择 |
| --- | --- |
| Python 环境 | `/scr/user/caoyichen/apps/vllm028-cu129/venv` |
| vLLM / Torch / CUDA | `0.28.0+cu129` / `2.13.0+cu129` / `12.9` |
| Transformers / compressed-tensors | `5.15.0` / `0.17.0` |
| 加载器 | `compressed-tensors` |
| 量化格式 | `pack-quantized`，非对称 INT4，group size 32 |
| 计算 / KV cache | BF16 / FP8 E5M2 |
| 注意力 / 推理解析器 | FlashInfer，关闭 query FP8 量化 / `qwen3` |
| GPU / TP | 单张 A100 SM80 / 1 |
| 统一环境正式来源配置 | [runtime_config.json](results/pr6_preparation/qwen36_stage2_v8_restore_c32_source_20261011/runtime_config.json) |

AWQ 是量化算法名称，这个仓库使用 compressed-tensors 存储，不能沿用
GPTQ INT8 的 `gptq_marlin` 加载器，也不要强制旧 AutoAWQ 的 `awq` 格式。
已安装的 WNA16 路径支持非对称 INT4；Marlin 接受 group size 32，SM80 满足其
硬件条件。原生 CPU 检查验证 checkpoint/tokenizer、架构、解析器、BF16/SM80
格式条件和 EngineArgs 接口；GPU 执行、完整 128K 容量和实际吞吐另行核验。

Stage 1 规则策略为 `stage1_rules_2w_v2`。seed、提示词、数据、131,072 上下文、
49,152 输出上限和 16,384 思考预算保留。

## 提高吞吐

- 使用 `language_model_only=true` 跳过视觉模型，保持 BF16 计算与 E5M2 KV。
- 保留 chunked prefill、prefix caching、GPU 驻留和 CUDA graphs。
- 单模型单卡时，从当前 `gpu_memory_utilization=0.95` 起测；若峰值工作区不足，
  下调至 0.90–0.92，再比较有效输出吞吐。
- 比较并发 8、16、32；`max_num_batched_tokens` 比较 8192、16384。
  `max_cudagraph_capture_size` 与测试并发匹配，避免捕获远大于实际使用量的图。
- 以成功 JSON 的有效输出 token/s、长请求完成时间和抢占/重算日志共同选档。
  显存占满和调度并发最高都不直接代表吞吐最优。
- 保持输出、思考预算和证据完整性。缩短预算、关闭 thinking 或启用 MTP 应另行
  测试并固定配置。

Qwen3.6 有 16 层 full attention，4 个 KV heads，head dim 256；FP8 的 full-attention
KV 理论值为 `16 × 2 × 4 × 256 = 32,768` 字节/token。
单个满 128K 请求仅这部分就是 4 GiB；另有 DeltaNet 状态、权重、图和工作区。
因此不能把并发 16 或 32 解释为所有请求都能同时占满 128K。长短请求混合时，
vLLM 的共享缓存池和调度状态决定实际并发，需要检查抢占和重算。

吞吐扫描入口为 [scripts/benchmark_qwen36_awq.py](scripts/benchmark_qwen36_awq.py)：

```bash
cd /scr/user/caoyichen/unified_runtime_20261005/support_code
source /scr/user/caoyichen/apps/vllm028-cu129/venv/bin/activate
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python scripts/benchmark_qwen36_awq.py \
  --config results/pr6_preparation/qwen36_stage2_v8_restore_c32_source_20261011/runtime_config.json \
  --output /scr/user/caoyichen/unified_runtime_20261005/qwen36_awq_int4_20261005/gpu_throughput_new \
  --concurrencies 8 16 32 --batched-tokens 8192 16384
```

单张 A100、45 分钟上限的提交入口见
[scripts/benchmark_qwen36_awq_a100.sbatch](scripts/benchmark_qwen36_awq_a100.sbatch)。

该入口需要在已申请 A100 的 allocation 中运行；六组参数使用各自新进程，
分别记录冷/暖 prefix、启动耗时和有效输出吞吐。默认 8K 合成输入、256 输出
用于比较引擎参数，不能直接称为真实画像任务的最优设置。采用前应追加真实
长请求及最终预算的检查。

正式五轮配置见 [qwen36_stage2_v8_restore_c32_async_5x_20261011/](results/pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/)，模型权重仓库与固定 revision 清单见 [configs/comparison_models.json](configs/comparison_models.json)。

来源：[量化 checkpoint](https://huggingface.co/cyankiwi/Qwen3.6-27B-AWQ-INT4)、
[vLLM Qwen3.6 recipe](https://recipes.vllm.ai/Qwen/Qwen3.6-27B)、
[vLLM 优化说明](https://docs.vllm.ai/en/latest/configuration/optimization/)。
