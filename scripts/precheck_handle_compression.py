#!/usr/bin/env python3
"""Compress every canonical request through the handle encoder, without a GPU.

Job 457214 died 82 seconds in because DY069 carries an upstream MOOCCubeX concept
tag on a text event that the frozen per-course catalogue does not contain. Nothing
about that needed an A100: the whole corpus compresses in seconds on a login node.
Run this against the requests of any completed run before spending an allocation,
since the canonical requests are identical across revisions of the encoder.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learner_profiling.v4_profile_walker import (  # noqa: E402
    HANDLE_ENCODING_VERSION, compact_generation_request)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", required=True, type=Path,
                        help="requests.jsonl from a completed dynamic run")
    parser.add_argument("--expect", type=int, default=None,
                        help="fail unless exactly this many requests are present")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.requests.read_text(encoding="utf-8").splitlines() if line]
    if args.expect is not None and len(rows) != args.expect:
        print(f"expected {args.expect} requests, found {len(rows)}", file=sys.stderr)
        return 2

    failures, codes = [], collections.Counter()
    for request in rows:
        try:
            compact_generation_request(request)
        except Exception as error:  # noqa: BLE001 - report every shape of failure
            code = getattr(error, "code", type(error).__name__)
            codes[code] += 1
            failures.append({"annotation_item": request.get("annotation_item"),
                             "code": code, "message": str(error)[:200]})

    print(json.dumps({"handle_encoding_version": HANDLE_ENCODING_VERSION,
                      "requests": len(rows), "compressed": len(rows) - len(failures),
                      "failed": len(failures), "codes": dict(codes),
                      "failures": failures[:20]}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
