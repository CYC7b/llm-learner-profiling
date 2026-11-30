#!/usr/bin/env bash
# Install only into the independent target prefix specified by the manifest.
set -euo pipefail
cd "${1:?Provide the staged support-code directory}"
MANIFEST=configs/unified_runtime.json
field() { /scr/user/caoyichen/apps/vllm/venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$MANIFEST" "$1"; }
TARGET_VENV="$(field environment)"
PREPARATION_ROOT="$(field preparation_root)"
CUDA_PREFIX="$(field cuda_home)"
UV_BIN="$(field uv)"
SOURCE_PYTHON="$(field python_source)"
WHEEL_URL="$(field vllm_wheel)"
TORCHCODEC_WHEEL="$(field torchcodec_wheel)"
mkdir -p "$PREPARATION_ROOT/logs" "$PREPARATION_ROOT/cache/uv" "$PREPARATION_ROOT/receipts"
export UV_CACHE_DIR="$PREPARATION_ROOT/cache/uv" UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=1
"$SOURCE_PYTHON" scripts/prepare_unified_cuda_toolchain.py --prefix "$CUDA_PREFIX" --cache "$PREPARATION_ROOT/cache/cuda"
if [ ! -x "$TARGET_VENV/bin/python" ]; then
  "$UV_BIN" venv --python "$SOURCE_PYTHON" "$TARGET_VENV"
fi
"$UV_BIN" pip install --python "$TARGET_VENV/bin/python" \
  --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match \
  "$WHEEL_URL" "$TORCHCODEC_WHEEL" torch==2.13.0+cu129 transformers==5.15.0 \
  compressed-tensors==0.17.0 flashinfer-python==0.6.16.post3 \
  triton==3.7.1 xgrammar==0.2.8 gguf==0.19.0 'jsonschema[format]==4.26.0' 'numpy>=1.22,<3' \
  setuptools==80.9.0 wheel==0.45.1 ninja==1.13.0
"$UV_BIN" pip check --python "$TARGET_VENV/bin/python"
"$UV_BIN" pip freeze --python "$TARGET_VENV/bin/python" > "$PREPARATION_ROOT/receipts/core_requirements.lock"
PLUGIN_SOURCE="$PREPARATION_ROOT/src/vllm-gguf-plugin"
if [ ! -d "$PLUGIN_SOURCE/.git" ]; then
  mkdir -p "$PREPARATION_ROOT/src"
  git clone https://github.com/vllm-project/vllm-gguf-plugin.git "$PLUGIN_SOURCE"
  git -C "$PLUGIN_SOURCE" checkout --detach e2b8ad532b8b5ea175100202c30430c1d2b5e6a8
fi
test "$(git -C "$PLUGIN_SOURCE" rev-parse HEAD)" = e2b8ad532b8b5ea175100202c30430c1d2b5e6a8
touch "$PREPARATION_ROOT/receipts/core_install_complete"
