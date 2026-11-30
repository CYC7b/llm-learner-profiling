**English** | [简体中文](README_QWEN38_AWQ_DICC.zh-CN.md)

# Qwen3.8-27B AWQ INT4 Checkpoint Preparation & Preflight (DICC)

See [configs/comparison_models.json](configs/comparison_models.json) for the pinned repository and revision, and [results/pr6_preparation/qwen38_v8_c32_async_5x_20261013/](results/pr6_preparation/qwen38_v8_c32_async_5x_20261013/) for the formal five-round configuration and evaluation summaries.

```bash
cd /scr/user/caoyichen/unified_runtime_20261008/support_code_qwen38_awq
python3 scripts/download_qwen38_awq.py --manifest configs/comparison_models.json \
  --receipt-dir /scr/user/caoyichen/unified_runtime_20261008/qwen38_awq_replacement/download_receipts
/scr/user/caoyichen/apps/vllm028-cu129/venv/bin/python scripts/prepare_qwen38_awq_unified.py
/scr/user/caoyichen/apps/vllm028-cu129/venv/bin/python scripts/prepare_qwen38_awq_unified.py --preflight
```
