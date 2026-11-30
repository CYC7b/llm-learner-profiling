#!/usr/bin/env bash
#SBATCH --job-name=profiling_async_5x
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=results/phase2_dynamic/logs/%x_%j.out
#SBATCH --error=results/phase2_dynamic/logs/%x_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${FORMAL_PREPARATION:?New async preparation directory required}"
: "${FORMAL_PROFILING_AUTHORIZATION:?Formal profiling authorization required}"
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
TARGET_VENV=/scr/user/caoyichen/apps/vllm028-cu129/venv
export PATH="$CUDA_HOME/bin:$TARGET_VENV/bin:$PATH"
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset CUDA_LAUNCH_BLOCKING
unset GPTOSS_A100_FP8_COMPAT GPTOSS_A100_FP8_COMPAT_028 GPTOSS_A100_FP8_CONFIG GPTOSS_A100_FP8_CONFIG_028
unset GEMMA_A100_FP8_COMPAT_028 GEMMA_A100_FP8_CONFIG_028 GEMMA_A100_FP8_ACTIVE_028 GPTOSS_A100_FP8_ACTIVE_028
export PYTHONPATH="$PWD"
RUN_CACHE="$(mktemp -d "${TMPDIR:-/tmp}/profiling-async-${SLURM_JOB_ID:?}-XXXXXX")"
trap 'rm -rf -- "$RUN_CACHE"' EXIT
export VLLM_CACHE_ROOT="$RUN_CACHE/vllm" TRITON_CACHE_DIR="$RUN_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$RUN_CACHE/inductor" FLASHINFER_WORKSPACE_BASE="$RUN_CACHE/flashinfer"
python scripts/launch_formal_async_repeats.py --preparation "$FORMAL_PREPARATION"
# The generation process has exited, including its only AsyncLLM and CUDA context.
# Keep evaluation out of all round boundaries. It can also be run separately on CPU.
CUDA_VISIBLE_DEVICES="" python scripts/evaluate_formal_async_repeats.py --preparation "$FORMAL_PREPARATION"
