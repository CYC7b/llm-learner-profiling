#!/usr/bin/env bash
#SBATCH --job-name=nemotron_budget_bench
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=results/phase2_dynamic/logs/%x_%j.out
#SBATCH --error=results/phase2_dynamic/logs/%x_%j.err
# Thinking-budget isolation for Nemotron: one fresh session per variant; each session is ended and
# the GPU is confirmed free before the next starts (486830 lost four variants to a leftover engine).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
TARGET_VENV=/scr/user/caoyichen/apps/vllm028-cu129/venv
export PATH="$CUDA_HOME/bin:$TARGET_VENV/bin:$PATH"
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset CUDA_LAUNCH_BLOCKING VLLM_HUMMING_MOE_GEMM_TYPE THINKING_BUDGET_SCAN_028 THINKING_BUDGET_SCAN_028_ACTIVE
PREP=results/pr6_preparation/nemotron35_v8_c64_async_5x_20261015_scan
OUT="results/phase2_dynamic/nemotron35_budget_bench_20261015/job_${SLURM_JOB_ID}"
mkdir -p "$OUT"
status=0
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
for variant in nobudget budget_patched formal_patched budget; do
  CACHE="$(mktemp -d "${TMPDIR:-/tmp}/nemotron-budget-${SLURM_JOB_ID}-${variant}-XXXXXX")"
  pythonpath="$PWD" patch=()
  case "$variant" in *_patched)
    pythonpath="$PWD/runtime_patches/thinking_budget_scan_028:$PWD"; patch=(THINKING_BUDGET_SCAN_028=1);; esac
  echo "=== $variant $(date -Is) gpu_used_mib=$(gpu_used)"
  setsid env ${patch[@]+"${patch[@]}"} PYTHONPATH="$pythonpath" VLLM_CACHE_ROOT="$CACHE/vllm" TRITON_CACHE_DIR="$CACHE/triton" \
      TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor" FLASHINFER_WORKSPACE_BASE="$CACHE/flashinfer" timeout 2400 \
      python scripts/bench_nemotron_kernels.py --preparation "$PREP" --variant "$variant" --output "$OUT" \
      > "$OUT/$variant.log" 2>&1 &
  session=$!
  wait "$session" || { echo "variant $variant failed"; status=1; }
  pkill -9 -s "$session" 2>/dev/null || true
  for _ in $(seq 1 60); do [ "$(gpu_used)" -lt 2000 ] && break; sleep 5; done
  echo "--- $variant done $(date -Is) gpu_used_mib=$(gpu_used)"
  rm -rf -- "$CACHE"
done
exit $status
