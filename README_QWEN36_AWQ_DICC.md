**English** | [简体中文](README_QWEN36_AWQ_DICC.zh-CN.md)

# DICC Qwen3.6 AWQ INT4 Setup & Inference Configuration

The primary model is `cyankiwi/Qwen3.6-27B-AWQ-INT4`, pinned to revision
`e5cc0400fb2403c437c2c40a7c52fb5ae93fda18`, stored at
`/scr/user/caoyichen/models/qwen3.6-27b-awq-int4`.
The four weight shards total 20,443,989,280 bytes (20.44 GB / 19.04 GiB); all
repository files including tokenizer, configs, and metadata total 20,467,236,253 bytes.
Disk footprint does not equal total GPU memory usage. Every LFS file was verified
against publisher SHA-256 digests and non-LFS files against Git blob IDs.

## Unified Environment

| Setting | Current Selection |
| --- | --- |
| Python environment | `/scr/user/caoyichen/apps/vllm028-cu129/venv` |
| vLLM / Torch / CUDA | `0.28.0+cu129` / `2.13.0+cu129` / `12.9` |
| Transformers / compressed-tensors | `5.15.0` / `0.17.0` |
| Loader | `compressed-tensors` |
| Quantization format | `pack-quantized`, asymmetric INT4, group size 32 |
| Compute / KV cache | BF16 / FP8 E5M2 |
| Attention / reasoning parser | FlashInfer (query FP8 quantization disabled) / `qwen3` |
| GPU / TP | Single A100 SM80 / 1 |
| Formal unified source config | [runtime_config.json](results/pr6_preparation/qwen36_stage2_v8_restore_c32_source_20261011/runtime_config.json) |

AWQ names the quantization algorithm, whereas this checkpoint is serialized in
`compressed-tensors` format: do not reuse the GPTQ INT8 `gptq_marlin` loader or
force legacy AutoAWQ's `awq` format. The installed WNA16 path supports asymmetric
INT4; Marlin accepts group size 32, and SM80 meets its hardware requirements.
Native CPU preflight verifies checkpoint/tokenizer integrity, architecture,
reasoning parser, BF16/SM80 format constraints, and the `EngineArgs` interface;
GPU execution, full 128K capacity, and realized throughput are verified separately.

The Stage 1 rule policy is `stage1_rules_2w_v2`. Seed, prompts, datasets,
131,072 context length, 49,152 max output tokens, and 16,384 thinking budget are
preserved.

## Throughput Tuning

- Use `language_model_only=true` to skip the vision tower while keeping BF16 compute and FP8 E5M2 KV cache.
- Retain chunked prefill, prefix caching, GPU weight residency, and CUDA graphs.
- On a single GPU, start from `gpu_memory_utilization=0.95`; if peak workspace memory is tight, step down to 0.90–0.92 and compare effective output throughput.
- Sweep concurrencies 8, 16, 32 and `max_num_batched_tokens` 8192, 16384. Match `max_cudagraph_capture_size` to the tested concurrency so oversized graphs are not captured.
- Select operating points jointly by valid-JSON effective output tokens/s, long-request completion time, and preemption/recomputation logs. Peak VRAM occupancy or maximum concurrency does not directly imply peak throughput.
- Keep output/thinking budgets and evidence completeness intact. Tightening budgets, disabling thinking, or enabling MTP must be evaluated and pinned separately.

Qwen3.6 has 16 full-attention layers, 4 KV heads, and head dim 256; theoretical
FP8 full-attention KV usage is `16 × 2 × 4 × 256 = 32,768` bytes/token. A single
full 128K request requires 4 GiB for this alone, excluding DeltaNet state, weights,
CUDA graphs, and workspace. Concurrency 16 or 32 therefore does not mean every
concurrent request can fill 128K simultaneously; under mixed request lengths, vLLM's
shared KV pool and scheduler govern realized concurrency, and preemptions/recomputations
must be monitored.

Throughput sweep entry point: [scripts/benchmark_qwen36_awq.py](scripts/benchmark_qwen36_awq.py):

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

Single-A100, 45-minute Slurm submission wrapper:
[scripts/benchmark_qwen36_awq_a100.sbatch](scripts/benchmark_qwen36_awq_a100.sbatch).

This benchmark runs inside an allocated A100 job; the six parameter combinations
launch in separate fresh processes, recording cold/warm prefix latency, startup
overhead, and effective output throughput. Its default 8K synthetic prompt / 256
output tokens compare engine settings only and do not establish optimality on real
profiling workloads without follow-up checks on real long requests and final budgets.

Formal five-round configuration: [qwen36_stage2_v8_restore_c32_async_5x_20261011/](results/pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/). Model repositories and pinned revisions: [configs/comparison_models.json](configs/comparison_models.json).

References: [Quantized Checkpoint](https://huggingface.co/cyankiwi/Qwen3.6-27B-AWQ-INT4),
[vLLM Qwen3.6 Recipe](https://recipes.vllm.ai/Qwen/Qwen3.6-27B),
[vLLM Optimization Guide](https://docs.vllm.ai/en/latest/configuration/optimization/).
