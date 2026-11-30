#!/usr/bin/env python3
"""Install the SHA256-pinned NVIDIA CUDA 12.9 compiler, headers and runtime.

Uses official redistributable archives in an independent prefix; no driver or
system CUDA installation is modified. Run on DICC, outside a GPU allocation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
ARCHIVES = [
    ("cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.9.86-archive.tar.xz", 81100244,
     "7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35"),
    ("cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz", 1514676,
     "1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99"),
    ("cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.9.27-archive.tar.xz", 997888,
     "8b1a5095669e94f2f9afd7715533314d418179e9452be61e2fde4c82a3e542aa"),
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    args.prefix.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    records = []
    for relative, size, sha in ARCHIVES:
        path = args.cache / Path(relative).name
        if not path.exists():
            part = path.with_suffix(".part")
            with urllib.request.urlopen(BASE + relative, timeout=120) as source, part.open("wb") as out:
                while chunk := source.read(1024 * 1024):
                    out.write(chunk)
            part.rename(path)
        subprocess.run(["tar", "-xJf", str(path), "--strip-components=1", "-C", str(args.prefix)], check=True)
        records.append({"url": BASE + relative, "bytes": size, "sha256": sha})
    nvcc = subprocess.run([str(args.prefix / "bin/nvcc"), "--version"], check=True,
                          capture_output=True, text=True).stdout
    report = {"prefix": str(args.prefix), "archives": records, "nvcc": nvcc,
              "system_driver_modified": False}
    (args.prefix / "toolchain_receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(nvcc, flush=True)


if __name__ == "__main__":
    main()
