#!/usr/bin/env python3
"""Compile installed GPT-OSS attention/cache kernels for SM80 without a GPU."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite compiler validation")
    if os.environ.get("GPTOSS_A100_FP8_COMPAT_028"):
        raise ValueError("Run AOT compilation outside the GPU bootstrap")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from vllm.platforms import current_platform
    from runtime_patches.gptoss_a100_vllm028.gptoss_ampere_fp8_028 import EXPECTED_VERSION
    if version("vllm") != EXPECTED_VERSION:
        raise ValueError("This compile probe requires the pinned unified environment")
    type(current_platform).fp8_dtype = classmethod(lambda cls: torch.float8_e5m2)
    from vllm.v1.attention.ops.triton_unified_attention import kernel_unified_attention
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import reshape_and_cache_kernel_flash
    target = GPUTarget("cuda", 80, 32)
    results = []

    def compile_variant(kernel, constants, pointers, floats, label, options):
        required = {kernel.arg_names[index] for index in kernel.constexprs}
        if set(constants) != required:
            raise ValueError(f"{label}: constexprs changed: missing={required-set(constants)}, extra={set(constants)-required}")
        unknown_pointers = [name for name in kernel.arg_names if name.endswith("_ptr") and name not in pointers]
        if unknown_pointers:
            raise ValueError(f"{label}: pointer signature changed: {unknown_pointers}")
        signatures = {name: "constexpr" if name in constants else pointers.get(name,
                      "fp32" if name in floats else "i32" if name == "num_seqs" else "i64")
                      for name in kernel.arg_names}
        compiled = triton.compile(ASTSource(kernel, signatures, constants), target=target, options=options)
        results.append({"variant": label, "passed": True,
                        "cubin_bytes": len(compiled.asm["cubin"])})

    constants = {
        "num_query_heads": 64, "num_queries_per_kv": 8, "BLOCK_SIZE": 16, "TILE_SIZE": 32,
        "HEAD_SIZE": 64, "HEAD_SIZE_PADDED": 64, "USE_ALIBI_SLOPES": False, "USE_ALIBI_SQRT": False,
        "USE_QQ_BIAS": False, "USE_SOFTCAP": False, "USE_SINKS": True, "SLIDING_WINDOW": 0,
        "USE_CAUSAL": True, "USE_PER_SEQ_CAUSAL": False, "USE_MM_PREFIX": False, "MAX_MM_RANGES": 0,
        "R_SWA_WINDOW": 0, "USE_R_SWA": False, "stride_k_cache_3": 1, "stride_v_cache_3": 1,
        "BLOCK_Q": 2, "BLOCK_M": 16, "NUM_SEGMENTS_PER_SEQ": 1, "USE_FP8": False, "IS_3D": False,
        "KV_QUANT_MODE": 1, "FP8_MIN": -57344.0, "FP8_MAX": 57344.0, "CHUNK_LOOKBACK": -1,
        "CHUNK_SIZE": -1, "USE_TD": False, "USE_TD_QO": False, "Q_IS_FP8": False,
        "MM_PREFIX_CLAMP_SW": False,
    }
    pointers = {
        "output_ptr": "*bf16", "segm_output_ptr": "*fp32", "segm_max_ptr": "*fp32",
        "segm_expsum_ptr": "*fp32", "query_ptr": "*bf16", "key_cache_ptr": "*fp8e5",
        "value_cache_ptr": "*fp8e5", "sink_ptr": "*bf16", "block_tables_ptr": "*i32",
        "seq_lens_ptr": "*i32", "alibi_slopes_ptr": "*fp32", "qq_bias_ptr": "*fp32",
        "k_scale_cache_ptr": "*fp32", "v_scale_cache_ptr": "*fp32", "k_scale": "*fp32",
        "v_scale": "*fp32", "q_scale": "*fp32", "out_scale": "*fp32", "per_seq_causal_ptr": "*i32",
        "mm_prefix_range_ptr": "*i32", "rswa_prefix_lens_ptr": "*i32", "query_start_len_ptr": "*i32",
    }
    for is_3d in (False, True):
        for window in (0, 128):
            print(f"Compiling GPT-OSS attention: 3D={is_3d}, sliding_window={window}", flush=True)
            settings = {**constants, "IS_3D": is_3d, "SLIDING_WINDOW": window,
                        "NUM_SEGMENTS_PER_SEQ": 16 if is_3d else 1}
            compile_variant(kernel_unified_attention, settings, pointers, {"scale", "softcap"},
                            f"attention_{'decode3d' if is_3d else 'prefill2d'}_window{window}", {"num_warps": 4})
    for head_major in (False, True):
        cache_constants = dict(num_heads=8, head_size=64, block_size=16, x=8 if head_major else 1,
                               USE_HEAD_MAJOR_LAYOUT=head_major, FP8_KV_CACHE=True, TILE_SIZE=512)
        cache_pointers = {"key_ptr": "*bf16", "value_ptr": "*bf16", "key_cache_ptr": "*fp8e5",
                          "value_cache_ptr": "*fp8e5", "slot_mapping_ptr": "*i64",
                          "k_scale": "*fp32", "v_scale": "*fp32"}
        compile_variant(reshape_and_cache_kernel_flash, cache_constants, cache_pointers, set(),
                        f"cache_write_{'head_major' if head_major else 'slot_major'}",
                        {"num_warps": 16, "num_stages": 10})
    report = {"passed": True, "scope": "AOT compile only; no GPU execution or numerical validation",
              "vllm_version": version("vllm"), "triton_version": triton.__version__,
              "target": "cuda sm80", "query_dtype": "bfloat16", "kv_cache_dtype": "fp8_e5m2",
              "attention_sinks": True, "variants": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
