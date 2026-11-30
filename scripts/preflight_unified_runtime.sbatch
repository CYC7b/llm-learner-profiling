#!/usr/bin/env bash
#SBATCH --job-name=unified_cpu_preflight
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
# CPU-only job. No GPU allocation or model inference.
set -euo pipefail
PREPARATION_ROOT=/scr/user/caoyichen/unified_runtime_20261005
cd "$PREPARATION_ROOT/support_code"
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
export PATH="$CUDA_HOME/bin:/scr/user/caoyichen/apps/vllm028-cu129/venv/bin:$PATH"
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="$PREPARATION_ROOT/cache/triton_aot" VLLM_CACHE_ROOT="$PREPARATION_ROOT/cache/vllm_cpu"
test -f "$PREPARATION_ROOT/receipts/gguf_build_complete"
python -m unittest tests.test_unified_gptoss_vllm028 tests.test_phase2_model_profiles -v
python scripts/check_unified_native_libraries.py --output "$PREPARATION_ROOT/receipts/native_libraries.json"
python scripts/validate_unified_sm80_compile.py --output "$PREPARATION_ROOT/receipts/sm80_compile.json"
python scripts/prepare_unified_model_configs.py \
  --source-config results/pr6_preparation/qwen36_stage2_v8_restore_c32_source_20261011/runtime_config.json \
  --gptoss-config results/pr6_preparation/gptoss20b_v8_c64_source_20261012/runtime_config.json \
  --output "$PREPARATION_ROOT/model_configs"
python scripts/preflight_unified_runtime.py --index "$PREPARATION_ROOT/model_configs/index.json" \
  --output "$PREPARATION_ROOT/receipts/cpu_preflight.json"
touch "$PREPARATION_ROOT/receipts/cpu_preflight_complete"
python scripts/precheck_unified_context_lengths.py --index "$PREPARATION_ROOT/model_configs/index.json" \
  --output "$PREPARATION_ROOT/native_lengths"
touch "$PREPARATION_ROOT/receipts/native_context_budget_passed"
