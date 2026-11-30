#!/usr/bin/env python3
"""Load CUDA-12 native operator libraries without launching GPU kernels."""
import argparse
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite native-library check")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    libraries = [Path(distribution("vllm").locate_file(f"vllm/{name}")) for name in (
        "_C_stable_libtorch.abi3.so", "_moe_C_stable_libtorch.abi3.so")]
    libraries.append(Path(distribution("vllm-gguf-plugin").locate_file("vllm_gguf_plugin/_C_gguf.abi3.so")))
    rows = []
    for path in libraries:
        elf = subprocess.run(["readelf", "-d", str(path)], check=True, capture_output=True, text=True).stdout
        needed = [line.strip() for line in elf.splitlines() if "NEEDED" in line]
        if "libcudart.so.12" not in elf or "libcudart.so.13" in elf:
            raise ValueError(f"Unexpected CUDA linkage: {path}")
        torch.ops.load_library(str(path))
        rows.append({"path": str(path), "bytes": path.stat().st_size, "needed": needed, "loaded": True})
    report = {"passed": True, "vllm": version("vllm"), "torch": torch.__version__,
              "scope": "Native library import/linkage only; no GPU execution", "libraries": rows}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
