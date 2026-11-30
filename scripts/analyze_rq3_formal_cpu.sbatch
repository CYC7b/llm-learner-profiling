#!/usr/bin/env bash
#SBATCH --job-name=rq3_formal_analysis
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=results/rq3_formal_analysis_%j.out
#SBATCH --error=results/rq3_formal_analysis_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PATH="/scr/user/caoyichen/apps/vllm028-cu129/venv/bin:$PATH" PYTHONPATH="$PWD"
python scripts/analyze_rq3_robustness.py --preparations \
  results/rq3_preparation/formal_20261103_instruction_override \
  results/rq3_preparation/formal_20261103_reasoning_hijack \
  results/rq3_preparation/formal_20261103_rubric_aligned \
  results/rq3_preparation/formal_20261103_jailbreaking \
  --output results/rq3_analysis/formal_20261103
