#!/usr/bin/env bash
#SBATCH --job-name=unified_5model_probe
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
# Submit explicitly after the CPU preparation; one model per fresh process.
set -euo pipefail
PREPARATION_ROOT=/scr/user/caoyichen/unified_runtime_20261005
MODEL_CONFIG_ROOT="${MODEL_CONFIG_ROOT:-$PREPARATION_ROOT/model_configs}"
cd "$PREPARATION_ROOT/support_code"
TARGET_VENV=/scr/user/caoyichen/apps/vllm028-cu129/venv
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
export PATH="$CUDA_HOME/bin:$TARGET_VENV/bin:$PATH"
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
OUTPUT_ROOT="$PREPARATION_ROOT/gpu_probes/${SLURM_JOB_ID:?}"
mkdir -p "$OUTPUT_ROOT"
GPU_PROBE_CACHE="$(mktemp -d "${TMPDIR:-/tmp}/unified-probe-${SLURM_JOB_ID}-XXXXXX")"
trap 'rm -rf -- "$GPU_PROBE_CACHE"' EXIT
for MODEL_KEY in qwen3.6-27b-awq-int4 gpt-oss-20b gemma4-31b-it-qat-int4 muse-glimmer-30b-int4 qwen3.8-27b-gsq-rco-iq3_s; do
  export VLLM_CACHE_ROOT="$GPU_PROBE_CACHE/$MODEL_KEY/vllm" TRITON_CACHE_DIR="$GPU_PROBE_CACHE/$MODEL_KEY/triton"
  export TORCHINDUCTOR_CACHE_DIR="$GPU_PROBE_CACHE/$MODEL_KEY/inductor"
  export FLASHINFER_WORKSPACE_BASE="$GPU_PROBE_CACHE/$MODEL_KEY/flashinfer"
  MODEL_CONFIG="$MODEL_CONFIG_ROOT/$MODEL_KEY.json"
  if [ "$MODEL_KEY" = gpt-oss-20b ]; then
    GPTOSS_A100_FP8_COMPAT_028=1 GPTOSS_A100_FP8_CONFIG_028="$MODEL_CONFIG" \
      PYTHONPATH="$PWD/runtime_patches/gptoss_a100_vllm028:$PYTHONPATH" \
      python scripts/smoke_unified_model.py --config "$MODEL_CONFIG" --output "$OUTPUT_ROOT/$MODEL_KEY"
  else
    python scripts/smoke_unified_model.py --config "$MODEL_CONFIG" --output "$OUTPUT_ROOT/$MODEL_KEY"
  fi
done
