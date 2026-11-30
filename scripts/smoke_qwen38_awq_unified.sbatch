#!/usr/bin/env bash
#SBATCH --job-name=qwen38_awq_unified_smoke
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=01:15:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=results/phase2_dynamic/logs/%x_%j.out
#SBATCH --error=results/phase2_dynamic/logs/%x_%j.err
# Prepared entry point; replacing weights does not automatically submit a GPU experiment.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
[ "$PWD" = /scr/user/caoyichen/unified_runtime_20261008/support_code_qwen38_awq ] || { echo "Wrong submit dir" >&2; exit 2; }
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
TARGET_VENV=/scr/user/caoyichen/apps/vllm028-cu129/venv
export PATH="$CUDA_HOME/bin:$TARGET_VENV/bin:$PATH"
export PYTHONPATH="$PWD" VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset CUDA_LAUNCH_BLOCKING GPTOSS_A100_FP8_COMPAT GPTOSS_A100_FP8_COMPAT_028 GPTOSS_A100_FP8_CONFIG GPTOSS_A100_FP8_CONFIG_028
python scripts/prepare_qwen38_awq_unified.py --verify
CACHE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/qwen38-awq-${SLURM_JOB_ID:?}-XXXXXX")"
trap 'rm -rf -- "$CACHE_ROOT"' EXIT
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor" FLASHINFER_WORKSPACE_BASE="$CACHE_ROOT/flashinfer"
# All initialization and both windows share this process budget. Return timeout/failure to Slurm.
timeout --signal=TERM --kill-after=60 60m python scripts/smoke_qwen38_awq_unified.py \
  --output "results/phase2_dynamic/qwen38_awq_unified_20261008/job_${SLURM_JOB_ID}"
