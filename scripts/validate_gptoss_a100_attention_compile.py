#!/usr/bin/env python3
"""Compile the installed attention kernel for SM80 without acquiring a GPU.

This checks compilation, not GPU execution or numerical correctness. It is a
separate diagnostic process; the formal job must still pass its GPU gate.
"""
import argparse
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): raise ValueError("Refusing to overwrite compiler validation")
    if os.environ.get("GPTOSS_A100_FP8_COMPAT"): raise ValueError("Run outside the GPU bootstrap")
    # vLLM permits its real Triton imports with an empty distributed GPU mask.
    # The explicit AOT target below supplies the architecture; no driver runs.
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from vllm.platforms import current_platform
    type(current_platform).fp8_dtype=classmethod(lambda cls:torch.float8_e5m2)
    from vllm.v1.attention.ops.triton_unified_attention import kernel_unified_attention
    kernel=kernel_unified_attention
    constants={
        "num_query_heads":64,"num_queries_per_kv":8,"BLOCK_SIZE":16,"TILE_SIZE":32,
        "HEAD_SIZE":64,"HEAD_SIZE_PADDED":64,"USE_ALIBI_SLOPES":False,"USE_ALIBI_SQRT":False,
        "USE_QQ_BIAS":False,"USE_SOFTCAP":False,"USE_SINKS":True,"SLIDING_WINDOW":0,
        "USE_MM_PREFIX":False,"MAX_MM_RANGES":0,"stride_k_cache_3":1,"stride_v_cache_3":1,
        "BLOCK_Q":2,"BLOCK_M":16,"NUM_SEGMENTS_PER_SEQ":1,"USE_FP8":False,"IS_3D":False,
        "KV_QUANT_MODE":1,"FP8_MIN":-57344.0,"FP8_MAX":57344.0,"CHUNK_LOOKBACK":-1,"CHUNK_SIZE":-1,
    }
    pointers={
        "output_ptr":"*bf16","segm_output_ptr":"*fp32","segm_max_ptr":"*fp32",
        "segm_expsum_ptr":"*fp32","query_ptr":"*bf16","key_cache_ptr":"*fp8e5",
        "value_cache_ptr":"*fp8e5","sink_ptr":"*bf16","block_tables_ptr":"*i32",
        "seq_lens_ptr":"*i32","alibi_slopes_ptr":"*fp32","qq_bias_ptr":"*fp32",
        "k_scale_cache_ptr":"*fp32","v_scale_cache_ptr":"*fp32","k_scale":"*fp32",
        "v_scale":"*fp32","mm_prefix_range_ptr":"*i32","query_start_len_ptr":"*i32",
    }
    signatures={name:("constexpr" if name in constants else pointers.get(name,
                     "fp32" if name in {"scale","out_scale","softcap"} else
                     "i32" if name=="num_seqs" else "i64")) for name in kernel.arg_names}
    results=[]
    for is_3d in (False,True):
        for window in (0,128):
            settings={**constants,"IS_3D":is_3d,"SLIDING_WINDOW":window,
                      "NUM_SEGMENTS_PER_SEQ":16 if is_3d else 1}
            compiled=triton.compile(ASTSource(kernel,signatures,settings),
                                    target=GPUTarget("cuda",80,32),options={"num_warps":4})
            results.append({"mode":"decode_3d" if is_3d else "prefill_2d","sliding_window":window,
                            "passed":True,"ptx_bytes":len(compiled.asm['ptx'].encode())})
    report={"passed":True,"scope":"AOT compile only; no GPU execution",
            "kernel":"installed vLLM kernel_unified_attention","target":"cuda sm80",
            "query_dtype":"bfloat16","kv_cache_dtype":"fp8_e5m2","sinks":True,
            "triton_version":triton.__version__,"variants":results}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":main()
