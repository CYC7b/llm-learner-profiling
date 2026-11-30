"""Opt-in Gemma W4A16 E5M2-KV/BF16-query adaptation; never applies Harmony patches."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

from runtime_patches.gptoss_a100_vllm028.gptoss_ampere_fp8_028 import (
    EXPECTED_VERSION, select_dtype, adapt_cache_writer, adapt_triton)

PATCH_FILES = (
    "runtime_patches/gemma_a100_vllm028/gemma_ampere_fp8_028.py",
    "runtime_patches/gemma_a100_vllm028/sitecustomize.py",
    "runtime_patches/gptoss_a100_vllm028/gptoss_ampere_fp8_028.py",
)
ROOT = Path(__file__).resolve().parents[2]


def validate_config(config):
    identity = config.get("model_identity", {})
    compatibility = config.get("unified_runtime", {}).get("gemma_a100", {})
    options = config.get("engine_options", {})
    if (config.get("model_profile") != "gemma4-31b-it-qat-int4"
            or identity.get("model_type") != "gemma4" or identity.get("quantization_bits") != 4
            or config.get("quantization") != "compressed-tensors"
            or config.get("dtype") != "bfloat16" or config.get("tensor_parallel_size") != 1
            or config.get("vllm_version") != EXPECTED_VERSION
            or options.get("kv_cache_dtype") != "fp8_e5m2"
            or options.get("attention_config") != {"backend": "TRITON_ATTN"}
            or options.get("language_model_only") is not True
            or compatibility.get("query_dtype") != "bfloat16"):
        raise ValueError("Gemma adaptation requires pinned vLLM 0.28, native INT4, Triton, E5M2 KV, BF16 queries and one SM80 GPU")


def activate():
    if os.environ.get("GPTOSS_A100_FP8_COMPAT_028"):
        raise ValueError("Gemma and GPT-OSS bootstraps cannot be combined")
    config = json.loads(Path(os.environ["GEMMA_A100_FP8_CONFIG_028"]).read_text())
    validate_config(config)
    if sys.version_info[:2] != (3, 11):
        raise ValueError("Gemma adaptation requires Python 3.11")
    for name, expected in (("vllm", EXPECTED_VERSION), ("torch", "2.13.0+cu129"), ("transformers", "5.15.0")):
        if version(name) != expected:
            raise ValueError(f"Gemma adaptation requires pinned {name}")
    import torch
    from vllm.platforms import current_platform
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Gemma adaptation must run inside a single-GPU allocation")
    select_dtype(current_platform, torch, torch.cuda.get_device_capability())
    from vllm.v1.attention.backends import triton_attn
    from vllm.v1.attention.ops import triton_reshape_and_cache_flash as writer
    adapt_cache_writer(writer)
    adapt_triton(triton_attn.TritonAttentionImpl)
    os.environ["GEMMA_A100_FP8_ACTIVE_028"] = "fp8_e5m2/bfloat16"
