**English** | [简体中文](README_UNIFIED_RUNTIME_DICC.zh-CN.md)

# Unified Runtime Environment & Smoke Entry Points (DICC)

See [configs/unified_runtime.json](configs/unified_runtime.json) and [configs/unified_requirements.lock](configs/unified_requirements.lock) for environment pins and locked dependencies.

## Activate Environment

```bash
source /scr/user/caoyichen/apps/vllm028-cu129/venv/bin/activate
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
export PATH="$CUDA_HOME/bin:$PATH"
```

## Multi-Model GPU Interface Smoke Probe

```bash
cd /scr/user/caoyichen/unified_runtime_20261005/support_code
sbatch --output=/scr/user/caoyichen/unified_runtime_20261005/logs/gpu_probe_%j.out \
  --error=/scr/user/caoyichen/unified_runtime_20261005/logs/gpu_probe_%j.err \
  scripts/smoke_unified_models_a100.sbatch
```

## Five-Round Formal Profiling

For preparation, preflight, and single-engine asynchronous five-round submission, see [README_FORMAL_ASYNC_REPEATS_DICC.md](README_FORMAL_ASYNC_REPEATS_DICC.md).
