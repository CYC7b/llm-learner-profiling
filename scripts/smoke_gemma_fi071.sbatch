#!/usr/bin/env bash
#SBATCH --job-name=gemma_fi071_smoke
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=02:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=results/phase2_dynamic/logs/%x_%j.out
#SBATCH --error=results/phase2_dynamic/logs/%x_%j.err
# FlashInfer 0.7.1 kernel probe, then the Gemma FP8 smoke, from the separate fi071 venv.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
TARGET_VENV=/scr/user/caoyichen/apps/vllm028-cu129-fi071/venv
export PATH="$CUDA_HOME/bin:$TARGET_VENV/bin:$PATH"
export PYTHONPATH="$PWD" VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset CUDA_LAUNCH_BLOCKING GPTOSS_A100_FP8_COMPAT GPTOSS_A100_FP8_COMPAT_028 GEMMA_A100_FP8_COMPAT_028
CACHE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/gemma-fi071-${SLURM_JOB_ID:?}-XXXXXX")"
trap 'rm -rf -- "$CACHE_ROOT"' EXIT
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor" FLASHINFER_WORKSPACE_BASE="$CACHE_ROOT/flashinfer"
OUT="results/phase2_dynamic/gemma_fi071_smoke_20261012/job_${SLURM_JOB_ID}"
mkdir -p "$OUT"
python scripts/probe_flashinfer_gemma_sm80.py --expected-flashinfer 0.7.1 \
  --output "$OUT/flashinfer_probe.json" --jit-cache "$FLASHINFER_WORKSPACE_BASE"
python scripts/smoke_gemma_fi071.py --output "$OUT/gemma_flashinfer_071"
