#!/usr/bin/env bash
#SBATCH --job-name=gptoss_v8_smoke
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=results/phase2_dynamic/logs/%x_%j.out
#SBATCH --error=results/phase2_dynamic/logs/%x_%j.err
# GPT-OSS-20b under the v8 task at max_num_seqs=64, with the scoped SM80 E5M2/Harmony-budget bootstrap.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
TARGET_VENV=/scr/user/caoyichen/apps/vllm028-cu129/venv
export PATH="$CUDA_HOME/bin:$TARGET_VENV/bin:$PATH"
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset CUDA_LAUNCH_BLOCKING GPTOSS_A100_FP8_COMPAT GPTOSS_A100_FP8_CONFIG GEMMA_A100_FP8_COMPAT_028 GEMMA_A100_FP8_CONFIG_028
PREP=results/pr6_preparation/gptoss_v8_smoke_20261012
export GPTOSS_A100_FP8_COMPAT_028=1 GPTOSS_A100_FP8_CONFIG_028="$PWD/$PREP/gpt-oss-20b.json"
export PYTHONPATH="$PWD/runtime_patches/gptoss_a100_vllm028:$PWD"
CACHE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/gptoss-v8-${SLURM_JOB_ID:?}-XXXXXX")"
trap 'rm -rf -- "$CACHE_ROOT"' EXIT
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor" FLASHINFER_WORKSPACE_BASE="$CACHE_ROOT/flashinfer"
python scripts/smoke_gptoss_v8.py --output "results/phase2_dynamic/gptoss_v8_smoke_20261012/job_${SLURM_JOB_ID}"
