#!/usr/bin/env bash
#SBATCH --job-name=qwen36_awq_throughput
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=00:45:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
set -euo pipefail
PREP_ROOT=/scr/user/caoyichen/unified_runtime_20261005
cd "$PREP_ROOT/support_code"
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
export PATH="$CUDA_HOME/bin:/scr/user/caoyichen/apps/vllm028-cu129/venv/bin:$PATH"
export PYTHONPATH="$PWD"
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
TASK_CACHE="$PREP_ROOT/qwen36_awq_int4/cache/gpu_throughput"
export VLLM_CACHE_ROOT="$TASK_CACHE/vllm" TRITON_CACHE_DIR="$TASK_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$TASK_CACHE/inductor" FLASHINFER_WORKSPACE_BASE="$TASK_CACHE/flashinfer"
python scripts/benchmark_qwen36_awq.py \
  --config "$PREP_ROOT/model_configs/qwen3.6-27b-awq-int4.json" \
  --output "$PREP_ROOT/qwen36_awq_int4/gpu_throughput_${SLURM_JOB_ID:?}" \
  --concurrencies 8 16 32 --batched-tokens 8192 16384
