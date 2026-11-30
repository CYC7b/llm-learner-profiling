#!/usr/bin/env bash
#SBATCH --job-name=gemma_fi071_gmu092
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=02:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=results/phase2_dynamic/logs/%x_%j.out
#SBATCH --error=results/phase2_dynamic/logs/%x_%j.err
# FlashInfer 0.7.1 kernel probe, then the Gemma FP8 smoke, JIT-built through the pinned nvcc wrapper
# that drops only --compress-mode=size (driver 535 cannot load those fatbins; diagnosis 484901). gpu_memory_utilization 0.92 after
# the out-of-memory stop of 485122.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
TARGET_VENV=/scr/user/caoyichen/apps/vllm028-cu129-fi071/venv
export PATH="$CUDA_HOME/bin:$TARGET_VENV/bin:$PATH"
export PYTHONPATH="$PWD" VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset CUDA_LAUNCH_BLOCKING GPTOSS_A100_FP8_COMPAT GPTOSS_A100_FP8_COMPAT_028 GEMMA_A100_FP8_COMPAT_028
CACHE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/gemma-fi071-gmu092-${SLURM_JOB_ID:?}-XXXXXX")"
trap 'rm -rf -- "$CACHE_ROOT"' EXIT
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor" FLASHINFER_WORKSPACE_BASE="$CACHE_ROOT/flashinfer"
OUT="$PWD/results/phase2_dynamic/gemma_fi071_gmu092_smoke_20261013/job_${SLURM_JOB_ID}"
mkdir -p "$OUT"
export FLASHINFER_NVCC="$PWD/runtime_patches/flashinfer_sm80_nvcc/nvcc" FLASHINFER_NVCC_STRIP_LOG="$OUT/nvcc_strip.log"
python scripts/probe_flashinfer_gemma_sm80.py --expected-flashinfer 0.7.1 \
  --output "$OUT/flashinfer_probe.json" --jit-cache "$FLASHINFER_WORKSPACE_BASE"
python scripts/smoke_gemma_fi071.py --prep prepare_gemma_fi071_gmu092_smoke --output "$OUT/gemma_flashinfer_071_gmu092"
echo "nvcc wrapper dropped --compress-mode=size $(wc -l < "$OUT/nvcc_strip.log") times"
