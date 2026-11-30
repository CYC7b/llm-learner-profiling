#!/usr/bin/env python3
"""Download the pinned native AWQ checkpoint with upstream size/hash checks."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.download_qwen38_gsq_rco import download, metadata_for, now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--receipt-dir", type=Path, required=True)
    args = parser.parse_args()
    selection = next(s for s in json.loads(args.manifest.read_text())["additional_baselines"]
                     if s["profile"] == "qwen3.8-27b-awq-int4")
    root = Path(selection["dicc_model_dir"])
    receipt = args.receipt_dir.resolve()
    receipt.mkdir(parents=True, exist_ok=True)
    with (receipt / "download.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root.mkdir(parents=True, exist_ok=True)
        repository, revision = selection["repository"], selection["revision"]
        with urlopen(f"https://huggingface.co/api/models/{repository}/revision/{revision}?blobs=true",
                     timeout=60) as response:
            upstream = json.load(response)
        names = sorted(s["rfilename"] for s in upstream["siblings"]
                       if "/" not in s["rfilename"] and
                       (s["rfilename"].endswith((".safetensors", ".json", ".jinja", ".txt"))
                        or s["rfilename"] in ("README.md", "LICENSE")))
        required = {"config.json", "tokenizer.json", "tokenizer_config.json",
                    "chat_template.jinja", "model.safetensors.index.json"}
        if not required.issubset(names) or not any(n.endswith(".safetensors") for n in names):
            raise ValueError("Native AWQ repository lacks required checkpoint/tokenizer files")
        metadata = metadata_for(repository, revision, names)
        if shutil.disk_usage(root).free < sum(m["size"] for m in metadata) + 1024 ** 3:
            raise ValueError("Insufficient free space for AWQ checkpoint")
        write_json(receipt / "download_plan.json", {"selection": selection, "files": metadata})
        started = now()
        status = receipt / "status.json"
        try:
            files = [download(root / m["rfilename"], m, status) for m in metadata]
            index = json.loads((root / "model.safetensors.index.json").read_text())
            if not set(index["weight_map"].values()).issubset(names):
                raise ValueError("Checkpoint shard index references missing files")
            (root / "HF_COMMIT.txt").write_text(revision + "\n")
            summary = {"state": "complete", "selection": selection, "model_dir": str(root),
                       "started_at": started, "completed_at": now(), "files": files,
                       "all_upstream_verified": True, "gpu_validated": False,
                       "total_bytes": sum(f["bytes"] for f in files)}
            write_json(receipt / "download_summary.json", summary)
            write_json(status, {k: v for k, v in summary.items() if k != "files"})
            print(json.dumps({"state": "complete", "total_bytes": summary["total_bytes"]}), flush=True)
        except Exception as error:
            write_json(status, {"state": "failed", "error": str(error), "updated_at": now()})
            raise


if __name__ == "__main__":
    main()
