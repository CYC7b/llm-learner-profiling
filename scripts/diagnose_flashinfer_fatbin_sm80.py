#!/usr/bin/env python3
"""Diagnose "device kernel image is invalid" from FlashInfer 0.7 JIT modules on DICC A100s.

FlashInfer 0.7 adds `--compress-mode=size` (zstd fatbin compression) to its JIT nvcc flags; 0.6.16,
which works for Qwen on the same nodes, does not. `fatbin` builds one trivial sm_80 kernel with
nvcc 12.9 under FlashInfer 0.6.16's and 0.7's fatbin flags (and controls) and runs each on the GPU;
`elf` lists the SASS targets in the JIT-built FlashInfer modules.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

KERNEL = r"""
#include <cstdio>
__global__ void twice(int* x) { x[threadIdx.x] = 2 * threadIdx.x; }
int main() {
  int* d = nullptr; int h[32];
  cudaError_t e = cudaMalloc(&d, sizeof h);
  if (e == cudaSuccess) { twice<<<1, 32>>>(d); e = cudaGetLastError(); }
  if (e == cudaSuccess) e = cudaDeviceSynchronize();
  if (e == cudaSuccess) e = cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  printf("%s\n", cudaGetErrorString(e));
  if (e != cudaSuccess) return 1;
  for (int i = 0; i < 32; ++i) if (h[i] != 2 * i) return 2;
  return 0;
}
"""
ARCH = ["-gencode=arch=compute_80,code=sm_80"]
VARIANTS = {"plain": [],
            "flashinfer_0_6_16": ["-Xfatbin=-compress-all"],
            "flashinfer_0_7": ["-Xfatbin=-compress-all", "--compress-mode=size"],
            "compress_mode_size_only": ["--compress-mode=size"],
            "compress_mode_default": ["-Xfatbin=-compress-all", "--compress-mode=default"]}


def fatbin(output, work):
    work.mkdir(parents=True, exist_ok=True)
    source = work / "twice.cu"
    source.write_text(KERNEL)
    report = {"nvcc": subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1:],
              "variants": {}}
    for name, flags in VARIANTS.items():
        binary = work / name
        build = subprocess.run(["nvcc", "-O2", *ARCH, *flags, str(source), "-o", str(binary)], capture_output=True, text=True)
        row = {"flags": flags, "build_returncode": build.returncode, "build_stderr": build.stderr[-1500:]}
        if build.returncode == 0:
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=120)
            row.update(run_returncode=run.returncode, cuda_status=run.stdout.strip(), loads=run.returncode == 0)
        report["variants"][name] = row
        print(name, {k: v for k, v in row.items() if k != "build_stderr"}, flush=True)
    output.write_text(json.dumps(report, indent=1))


def elf(root, output):
    tool = shutil.which("cuobjdump")
    report = {"cuobjdump": tool, "modules": {}}
    for library in sorted(Path(root).rglob("*.so")):
        listing = subprocess.run([tool, "--list-elf", str(library)], capture_output=True, text=True) if tool else None
        text = (listing.stdout + listing.stderr) if listing else ""
        report["modules"][library.name] = {"targets": sorted(set(re.findall(r"\.(sm_\d+[af]?)\.cubin", text))),
                                           "raw": text[-1500:]}
    output.write_text(json.dumps(report, indent=1))
    print({name: row["targets"] for name, row in report["modules"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("fatbin")
    one.add_argument("--output", type=Path, required=True)
    one.add_argument("--work", type=Path, required=True)
    two = sub.add_parser("elf")
    two.add_argument("--root", type=Path, required=True)
    two.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fatbin(args.output, args.work) if args.command == "fatbin" else elf(args.root, args.output)
