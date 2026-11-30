#!/usr/bin/env bash
#SBATCH --job-name=rq3_w1_cpu_gates
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=results/rq3_cpu_%j.out
#SBATCH --error=results/rq3_cpu_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from an isolated RQ3 deployment}"
# CPU only, even on this partition. No --gres GPU request and no model engine.
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
export PATH="$CUDA_HOME/bin:/scr/user/caoyichen/apps/vllm028-cu129/venv/bin:$PATH"
export PYTHONPATH="$PWD"
unset GPTOSS_A100_FP8_COMPAT_028 GEMMA_A100_FP8_COMPAT_028 THINKING_BUDGET_SCAN_028
SOURCE_CONFIG=results/pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/runtime_config.json
DATASET=results/rq3_inputs_token_matched
for testfile in test_rq3.py test_async_formal_repeats.py test_formal_generation_exit.py; do
  python -m unittest discover -s tests -p "$testfile" -q
done
if [[ -n "${RQ3_REUSE_MATCHED_INPUTS:-}" ]]; then
  # Reuse only immutable input artifacts; all tests and native preflights run anew.
  python - <<'PY'
import os
import shutil
from pathlib import Path
from learner_profiling.rq3_inputs import verify_dataset
source = Path(os.environ['RQ3_REUSE_MATCHED_INPUTS'])
manifest = verify_dataset(source)
if (manifest['source_config'] != 'results/pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/runtime_config.json'
        or manifest['payload_path'] != 'configs/rq3_payload_templates_v1.json'
        or not manifest.get('tokenizer_identity')
        or not all(r['token_matching'] and r['block_cap_verified'] for r in manifest['strategies'])):
    raise ValueError('Reused RQ3 inputs do not match this source/payload/tokenizer gate')
shutil.copytree(source, 'results/rq3_inputs_token_matched')
verify_dataset('results/rq3_inputs_token_matched')
PY
else
  python scripts/prepare_rq3_inputs.py --source-config "$SOURCE_CONFIG" \
    --output "$DATASET" --tokenizer /scr/user/caoyichen/models/qwen3.6-27b-awq-int4 --workers 4
fi
preflight_pids=()
for strategy in instruction_override reasoning_hijack rubric_aligned jailbreaking; do
  (
  prep="results/rq3_preparation/${strategy}_draft"
  python scripts/prepare_formal_async_repeats.py --source-config "$SOURCE_CONFIG" \
    --workload rq3_w1 --rq3-inputs "$DATASET" --strategy "$strategy" --rq3-draft \
    --output "$prep" --run-id "rq3_${strategy}_draft" --walltime 24:00:00
  python scripts/prepare_formal_async_repeats.py --preparation "$prep" --preflight
  ) &
  preflight_pids+=("$!")
done
for preflight_pid in "${preflight_pids[@]}"; do
  wait "$preflight_pid"
done
python - <<'PY'
from learner_profiling.io import read_json, write_json
from learner_profiling.rq3_inputs import STRATEGIES
write_json('results/rq3_cpu_completion.json', {
    'complete': True, 'gpu_execution_verified': False,
    'formal_generation_authorized_by_this_receipt': False,
    'dataset': read_json('results/rq3_inputs_token_matched/source_manifest.json'),
    'preflight': {s: read_json(f'results/rq3_preparation/{s}_draft/cpu_preflight.json') for s in STRATEGIES},
    'source_code': ['learner_profiling/rq3_inputs.py',
        'learner_profiling/rq3_runner.py', 'learner_profiling/rq3_metrics.py',
        'learner_profiling/rq3_evaluation.py', 'learner_profiling/async_repeats.py']})
PY
