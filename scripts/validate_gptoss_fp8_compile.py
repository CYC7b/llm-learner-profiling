#!/usr/bin/env python3
"""Compile the failing FP8 conversion for SM80 without allocating a GPU."""
import json
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def quantize_fp8(input_ptr, output_ptr, count: tl.constexpr, block: tl.constexpr):
    offsets = tl.arange(0, block)
    values = tl.load(input_ptr + offsets, offsets < count, other=0).to(tl.float32)
    values = tl.maximum(tl.minimum(values, 100.0), -100.0)
    tl.store(output_ptr + offsets, values, offsets < count)


def main():
    result = {"target": "CUDA SM80", "gpu_allocation": False, "triton_version": triton.__version__}
    for name, dtype in (("e4m3", "fp8e4nv"), ("e5m2", "fp8e5")):
        try:
            kernel = triton.compile(ASTSource(
                quantize_fp8, signature={"input_ptr": "*bf16", "output_ptr": "*" + dtype},
                constexprs={"count": 32, "block": 32}), target=GPUTarget("cuda", 80, 32))
            result[name] = {"compiled": True, "ptx_bytes": len(kernel.asm["ptx"].encode())}
        except Exception as error:
            result[name] = {"compiled": False, "error": str(error)}
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if result["e4m3"]["compiled"] or not result["e5m2"]["compiled"]:
        raise SystemExit("SM80 conversion did not reproduce the expected failure and repair")


if __name__ == "__main__": main()
