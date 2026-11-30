#!/usr/bin/env bash
#SBATCH --job-name=gemma_v8_smoke
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=results/phase2_dynamic/logs/%x_%j.out
#SBATCH --error=results/phase2_dynamic/logs/%x_%j.err
# Two Gemma attention arms under the v8 task; each arm runs in its own process group and cache.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
TARGET_VENV=/scr/user/caoyichen/apps/vllm028-cu129/venv
export PATH="$CUDA_HOME/bin:$TARGET_VENV/bin:$PATH"
export PYTHONPATH="$PWD" VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset CUDA_LAUNCH_BLOCKING GPTOSS_A100_FP8_COMPAT GPTOSS_A100_FP8_COMPAT_028 GEMMA_A100_FP8_COMPAT_028
CACHE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/gemma-v8-${SLURM_JOB_ID:?}-XXXXXX")"
trap 'rm -rf -- "$CACHE_ROOT"' EXIT
python scripts/run_gemma_v8_smoke.py \
  --output "results/phase2_dynamic/gemma_v8_smoke_20261011/job_${SLURM_JOB_ID}" \
  --cache-root "$CACHE_ROOT"
