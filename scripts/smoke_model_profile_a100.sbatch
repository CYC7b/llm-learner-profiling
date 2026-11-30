#!/usr/bin/env bash
#SBATCH --job-name=crossmodel_interface
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=crossmodel_interface_%j.out
#SBATCH --error=crossmodel_interface_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the package root}"
: "${MODEL_PROFILE_VENV:?Set the separate vLLM >=0.28 cu129 environment path}"
: "${MODEL_PROFILE_CONFIG:?Set the prepared model profile config path}"
: "${MODEL_PROFILE_OUTPUT:?Set a new interface-probe output directory}"
source "$MODEL_PROFILE_VENV/bin/activate"
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
MODEL_PROFILE_CACHE="$(mktemp -d "${TMPDIR:-/tmp}/crossmodel-interface-${SLURM_JOB_ID}-XXXXXX")"
trap 'rm -rf -- "$MODEL_PROFILE_CACHE"' EXIT
export VLLM_CACHE_ROOT="$MODEL_PROFILE_CACHE/vllm" TRITON_CACHE_DIR="$MODEL_PROFILE_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$MODEL_PROFILE_CACHE/inductor"
export FLASHINFER_WORKSPACE_BASE="$MODEL_PROFILE_CACHE/flashinfer"
python scripts/smoke_model_profile.py --config "$MODEL_PROFILE_CONFIG" --output "$MODEL_PROFILE_OUTPUT"
