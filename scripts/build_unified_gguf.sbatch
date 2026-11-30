#!/usr/bin/env bash
#SBATCH --job-name=unified_gguf_build
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
# CPU compilation only: no GPU is requested.
set -euo pipefail
PREPARATION_ROOT=/scr/user/caoyichen/unified_runtime_20261005
TARGET_VENV=/scr/user/caoyichen/apps/vllm028-cu129/venv
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
export PATH="$CUDA_HOME/bin:$TARGET_VENV/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 CUDA_VISIBLE_DEVICES=''
export VLLM_GGUF_PLUGIN_LOCAL_VERSION_SUFFIX=cu129.sm80.e2b8ad5
export UV_CACHE_DIR="$PREPARATION_ROOT/cache/uv"
test -f "$PREPARATION_ROOT/receipts/core_install_complete"
cd "$PREPARATION_ROOT/src/vllm-gguf-plugin"
test "$(git rev-parse HEAD)" = e2b8ad532b8b5ea175100202c30430c1d2b5e6a8
python setup.py bdist_wheel --dist-dir "$PREPARATION_ROOT/wheels"
/home/user/caoyichen/.local/bin/uv pip install --python "$TARGET_VENV/bin/python" --no-deps \
  "$PREPARATION_ROOT"/wheels/vllm_gguf_plugin-0.0.5+cu129.sm80.e2b8ad5-*.whl
/home/user/caoyichen/.local/bin/uv pip check --python "$TARGET_VENV/bin/python"
/home/user/caoyichen/.local/bin/uv pip freeze --python "$TARGET_VENV/bin/python" > "$PREPARATION_ROOT/receipts/requirements.lock"
ls -l "$PREPARATION_ROOT"/wheels/*.whl > "$PREPARATION_ROOT/receipts/gguf_wheels.txt"
touch "$PREPARATION_ROOT/receipts/gguf_build_complete"
