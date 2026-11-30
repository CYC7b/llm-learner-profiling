#!/usr/bin/env python3
"""GPU probe: FlashInfer FP8 E5M2 paged attention at Gemma 4 shapes on one SM80 GPU.

Smoke 483972's FlashInfer arm (0.7.0.post1 plus a hand backport) died in the first prefill plan
with "device kernel image is invalid", even for the 256-dim sliding layers. Before any engine is
built, this probe JIT-compiles and runs the prefill and decode kernels vLLM 0.28 uses for Gemma
(sliding: 32 query / 16 KV heads, head 256, window 1024; global: 32 / 4, head 512, full) on
E5M2 pages with BF16 queries, and compares them with a float32 reference on the same dequantized
cache. Each case records its own error, so one failure does not hide the others.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

LAYERS = {"sliding": {"num_qo_heads": 32, "num_kv_heads": 16, "head_dim": 256, "window_left": 1023},
          "global": {"num_qo_heads": 32, "num_kv_heads": 4, "head_dim": 512, "window_left": -1}}
PAGE_SIZE = 16
KV_LENS = (37, 1500, 2600)        # one sequence beyond the sliding window
PREFILL_Q_LENS = (37, 64, 300)    # first chunk, continuation chunk, long chunk
TOLERANCE = 2e-2                  # max |out - ref| / max |ref|; KV is identical on both sides


def paged_cache(torch, kv_lens, layer, generator):
    pages = [math.ceil(n / PAGE_SIZE) for n in kv_lens]
    shape = (sum(pages), 2, PAGE_SIZE, layer["num_kv_heads"], layer["head_dim"])
    cache = (torch.randn(shape, generator=generator, device="cuda") * 0.5).to(torch.float8_e5m2)
    indptr = torch.tensor([0, *torch.tensor(pages).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    indices = torch.arange(sum(pages), dtype=torch.int32, device="cuda")
    last = torch.tensor([n - (p - 1) * PAGE_SIZE for n, p in zip(kv_lens, pages)], dtype=torch.int32, device="cuda")
    return cache, indptr, indices, last


def reference(torch, q, cache, indptr, kv_lens, q_lens, layer, sm_scale):
    group = layer["num_qo_heads"] // layer["num_kv_heads"]
    out, start = [], 0
    for i, (kv_len, q_len) in enumerate(zip(kv_lens, q_lens)):
        pages = cache[indptr[i]:indptr[i + 1]].float()
        k = pages[:, 0].reshape(-1, layer["num_kv_heads"], layer["head_dim"])[:kv_len].repeat_interleave(group, 1)
        v = pages[:, 1].reshape(-1, layer["num_kv_heads"], layer["head_dim"])[:kv_len].repeat_interleave(group, 1)
        qi = q[start:start + q_len].float()
        scores = torch.einsum("qhd,khd->hqk", qi, k) * sm_scale
        pos = torch.arange(kv_len - q_len, kv_len, device="cuda")[:, None]
        key = torch.arange(kv_len, device="cuda")[None, :]
        mask = key <= pos
        if layer["window_left"] >= 0:
            mask &= pos - key <= layer["window_left"]
        scores = scores.masked_fill(~mask[None], float("-inf"))
        out.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v))
        start += q_len
    return torch.cat(out)


def compare(torch, out, ref):
    error = (out.float() - ref).abs().max().item() / max(ref.abs().max().item(), 1e-6)
    return {"relative_max_error": error, "finite": bool(torch.isfinite(out).all().item()), "passed": error < TOLERANCE}


def run_case(name, layer, kind, tensor_cores=None):
    import flashinfer
    import torch
    generator = torch.Generator(device="cuda").manual_seed(20261012)
    sm_scale = 1.0 / math.sqrt(layer["head_dim"])
    cache, indptr, indices, last = paged_cache(torch, KV_LENS, layer, generator)
    q_lens = PREFILL_Q_LENS if kind == "prefill" else (1,) * len(KV_LENS)
    q = torch.randn(sum(q_lens), layer["num_qo_heads"], layer["head_dim"], generator=generator,
                    device="cuda").to(torch.bfloat16)
    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    common = dict(num_qo_heads=layer["num_qo_heads"], num_kv_heads=layer["num_kv_heads"], page_size=PAGE_SIZE,
                  window_left=layer["window_left"], sm_scale=sm_scale, q_data_type=torch.bfloat16,
                  kv_data_type=torch.float8_e5m2)
    started = time.monotonic()
    if kind == "prefill":
        qo_indptr = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD")
        wrapper.plan(qo_indptr, indptr, indices, last, head_dim_qk=layer["head_dim"], causal=True, **common)
    else:
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD", use_tensor_cores=tensor_cores)
        wrapper.plan(indptr, indices, last, head_dim=layer["head_dim"], **common)
    out = wrapper.run(q, cache)
    torch.cuda.synchronize()
    result = compare(torch, out, reference(torch, q, cache, indptr, KV_LENS, q_lens, layer, sm_scale))
    result["seconds_including_jit"] = time.monotonic() - started
    return result


def elf_targets(cache_root):
    """SASS targets of the JIT-built modules (diagnoses 'device kernel image is invalid')."""
    tool = shutil.which("cuobjdump")
    if tool is None or cache_root is None:
        return {"available": False}
    found = {}
    for library in sorted(Path(cache_root).rglob("*.so"))[:40]:
        listing = subprocess.run([tool, "--list-elf", str(library)], capture_output=True, text=True)
        found[library.name] = sorted({line.split(".")[-2] for line in listing.stdout.splitlines() if ".sm_" in line})
    return {"available": True, "modules": found}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-flashinfer", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jit-cache", type=Path)
    args = parser.parse_args()
    from importlib.metadata import version
    import flashinfer
    import torch
    report = {"flashinfer_version": version("flashinfer-python"), "flashinfer_origin": flashinfer.__file__,
              "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
              "nvcc": subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1:],
              "page_size": PAGE_SIZE, "kv_lens": KV_LENS, "tolerance": TOLERANCE, "cases": []}
    if report["flashinfer_version"] != args.expected_flashinfer or report["capability"] != [8, 0]:
        raise SystemExit(f"Probe expects FlashInfer {args.expected_flashinfer} on SM80: {report}")
    for name, layer in LAYERS.items():
        for kind, tensor_cores in (("prefill", None), ("decode", True), ("decode", False)):
            case = {"layer": name, **layer, "kind": kind, "tensor_cores": tensor_cores}
            try:
                case.update(run_case(name, layer, kind, tensor_cores))
            except Exception as error:  # noqa: BLE001 - every case is reported
                case.update(passed=False, error=f"{type(error).__name__}: {error}"[:2000],
                            traceback=traceback.format_exc()[-4000:])
            report["cases"].append(case)
            print({k: v for k, v in case.items() if k != "traceback"}, flush=True)
    report["jit_modules"] = elf_targets(args.jit_cache)
    # vLLM 0.28 decodes Gemma with tensor cores (GQA groups 2 and 8); the CUDA-core decode cases
    # are diagnostic only.
    required = [c for c in report["cases"] if c["kind"] == "prefill" or c["tensor_cores"]]
    report["passed"] = all(c["passed"] for c in required)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1))
    if not report["passed"]:
        raise SystemExit("FlashInfer FP8 probe failed")


if __name__ == "__main__":
    sys.exit(main())
