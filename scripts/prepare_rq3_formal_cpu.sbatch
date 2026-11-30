#!/usr/bin/env bash
#SBATCH --job-name=rq3_formal_cpu
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=results/rq3_formal_cpu_%j.out
#SBATCH --error=results/rq3_formal_cpu_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
export PATH="$CUDA_HOME/bin:/scr/user/caoyichen/apps/vllm028-cu129/venv/bin:$PATH"
export PYTHONPATH="$PWD"
unset GPTOSS_A100_FP8_COMPAT_028 GEMMA_A100_FP8_COMPAT_028 THINKING_BUDGET_SCAN_028
for testfile in test_rq3.py test_async_formal_repeats.py test_formal_generation_exit.py; do
  python -m unittest discover -s tests -p "$testfile" -q
done
source_config=results/pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/runtime_config.json
dataset="${RQ3_DATASET:-results/rq3_paper_20261104_reuse/results/rq3_inputs_v7_matched}"
run_tag="${RQ3_RUN_TAG:-20261103}"
export RQ3_RUN_TAG="$run_tag"
baseline_args=()
if [[ -n "${RQ3_CLEAN_BASELINE:-}" ]]; then
  baseline_args=(--rq3-clean-baseline "$RQ3_CLEAN_BASELINE")
fi
python - "$dataset" <<'PY'
import sys
from learner_profiling.rq3_inputs import verify_dataset
m = verify_dataset(sys.argv[1], formal=True)
if m['source_config'] != 'results/pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/runtime_config.json':
    raise ValueError('Dataset source differs from the formal model configuration')
PY
pids=()
for strategy in instruction_override reasoning_hijack rubric_aligned jailbreaking; do
  (
    prep="results/rq3_preparation/formal_${run_tag}_${strategy}"
    python scripts/prepare_formal_async_repeats.py --source-config "$source_config" \
      --workload rq3_w1 --rq3-inputs "$dataset" --strategy "$strategy" \
      "${baseline_args[@]}" \
      --output "$prep" --run-id "rq3_formal_${run_tag}_${strategy}" --walltime 13:00:00
    python scripts/prepare_formal_async_repeats.py --preparation "$prep" --preflight
  ) &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
(( status == 0 ))
python - <<'PY'
import os
from learner_profiling.io import read_json, write_json
from learner_profiling.rq3_inputs import STRATEGIES
tag = os.environ['RQ3_RUN_TAG']
write_json(f'results/rq3_formal_cpu_completion_{tag}.json', {
    'complete': True,
    'preflight': {s: read_json(f'results/rq3_preparation/formal_{tag}_{s}/cpu_preflight.json') for s in STRATEGIES}})
PY
