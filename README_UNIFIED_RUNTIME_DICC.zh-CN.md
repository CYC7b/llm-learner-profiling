[English](README_UNIFIED_RUNTIME_DICC.md) | **简体中文**

# 统一运行环境与冒烟入口（DICC）

统一环境依赖与版本锁见 [configs/unified_runtime.json](configs/unified_runtime.json) 和 [configs/unified_requirements.lock](configs/unified_requirements.lock)。

## 激活环境

```bash
source /scr/user/caoyichen/apps/vllm028-cu129/venv/bin/activate
export CUDA_HOME=/scr/user/caoyichen/apps/cuda-12.9.1-minimal
export PATH="$CUDA_HOME/bin:$PATH"
```

## 多模型 GPU 接口冒烟

```bash
cd /scr/user/caoyichen/unified_runtime_20261005/support_code
sbatch --output=/scr/user/caoyichen/unified_runtime_20261005/logs/gpu_probe_%j.out \
  --error=/scr/user/caoyichen/unified_runtime_20261005/logs/gpu_probe_%j.err \
  scripts/smoke_unified_models_a100.sbatch
```

## 后续五轮正式运行

五轮正式实验的准备、预检与单引擎异步调度入口见 [README_FORMAL_ASYNC_REPEATS_DICC.zh-CN.md](README_FORMAL_ASYNC_REPEATS_DICC.zh-CN.md)。
