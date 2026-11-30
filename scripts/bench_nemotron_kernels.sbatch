#!/usr/bin/env bash
#SBATCH --job-name=nemotron_kernel_bench
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=02:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=results/phase2_dynamic/logs/%x_%j.out
#SBATCH --error=results/phase2_dynamic/logs/%x_%j.err
# Nemotron engine variants, one fresh process and cold cache each; a failing variant does not stop the rest.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
TARGET_VENV=/scr/user/caoyichen/apps/vllm028-cu129/venv
export PATH="$CUDA_HOME/bin:$TARGET_VENV/bin:$PATH"
export PYTHONPATH="$PWD" VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset CUDA_LAUNCH_BLOCKING VLLM_HUMMING_MOE_GEMM_TYPE
PREP=results/pr6_preparation/nemotron35_v8_c64_async_5x_20261015_scan
OUT="results/phase2_dynamic/nemotron35_kernel_bench_20261014/job_${SLURM_JOB_ID}"
mkdir -p "$OUT"
status=0
for variant in baseline humming humming_fimamba bf16kv humming_fimamba_c128; do
  CACHE="$(mktemp -d "${TMPDIR:-/tmp}/nemotron-bench-${SLURM_JOB_ID}-${variant}-XXXXXX")"
  extra=()
  case "$variant" in humming*) extra=(VLLM_HUMMING_MOE_GEMM_TYPE=indexed);; esac
  echo "=== $variant $(date -Is)"
  env ${extra[@]+"${extra[@]}"} VLLM_CACHE_ROOT="$CACHE/vllm" TRITON_CACHE_DIR="$CACHE/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor" \
      FLASHINFER_WORKSPACE_BASE="$CACHE/flashinfer" timeout 1800 \
      python scripts/bench_nemotron_kernels.py --preparation "$PREP" --variant "$variant" --output "$OUT" \
      > "$OUT/$variant.log" 2>&1 || { echo "variant $variant failed"; status=1; }
  rm -rf -- "$CACHE"
done
exit $status
