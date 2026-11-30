#!/usr/bin/env bash
#SBATCH --job-name=rq3_clean_reuse_smoke
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=results/rq3_clean_reuse_smoke_%j.out
#SBATCH --error=results/rq3_clean_reuse_smoke_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${FORMAL_PREPARATION:?}"
export FORMAL_PROFILING_AUTHORIZATION=rq3_clean_reuse_gpu_smoke
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
export PATH="$CUDA_HOME/bin:/scr/user/caoyichen/apps/vllm028-cu129/venv/bin:$PATH"
export PYTHONPATH="$PWD" VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset CUDA_LAUNCH_BLOCKING
unset GPTOSS_A100_FP8_COMPAT GPTOSS_A100_FP8_COMPAT_028 GPTOSS_A100_FP8_CONFIG GPTOSS_A100_FP8_CONFIG_028
unset GEMMA_A100_FP8_COMPAT_028 GEMMA_A100_FP8_CONFIG_028 GEMMA_A100_FP8_ACTIVE_028 GPTOSS_A100_FP8_ACTIVE_028
run_cache="$(mktemp -d "${TMPDIR:-/tmp}/rq3-clean-reuse-${SLURM_JOB_ID:?}-XXXXXX")"
trap 'rm -rf -- "$run_cache"' EXIT
export VLLM_CACHE_ROOT="$run_cache/vllm" TRITON_CACHE_DIR="$run_cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$run_cache/inductor" FLASHINFER_WORKSPACE_BASE="$run_cache/flashinfer"
python scripts/rq3_clean_reuse_gpu_smoke.py --preparation "$FORMAL_PREPARATION" \
  --output "results/rq3_clean_reuse_gpu_smoke_${SLURM_JOB_ID}"
