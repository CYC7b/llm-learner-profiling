#!/usr/bin/env python3
"""Cold/warm JSON probes for any of the five unified configs; no formal run."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.backends import VLLMBackend
from learner_profiling.io import loads, new_output, read_json, write_json
from scripts.smoke_model_profile import PROBE_SCHEMA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = deepcopy(read_json(args.config))
    key = config["unified_runtime"]["model_key"]
    if key == "gpt-oss-20b" and os.environ.get("GPTOSS_A100_FP8_ACTIVE_028") != "fp8_e5m2/bfloat16":
        raise ValueError("GPT-OSS must start with the pinned vLLM 0.28 SM80 bootstrap")
    config.update(compile_known_fields=False, max_model_len=8192, max_tokens=1024, batch_size=1)
    if config.get("thinking_token_budget") is not None:
        config["thinking_token_budget"] = min(config["thinking_token_budget"], 256)
    config["engine_options"].update(max_num_seqs=1, enforce_eager=True)
    output = new_output(args.output)
    write_json(output / "runtime_config.json", config)
    report = {"kind": "unified_model_interface_probe", "model": key,
              "not_a_formal_result": True, "not_a_validation_receipt": True,
              "probe_context": 8192, "full_128k_capacity_checked": False, "variants": []}
    write_json(output / "report.json", report)
    try:
        backend = VLLMBackend(config, PROBE_SCHEMA)
        for mode in ("cold_prefix", "warm_prefix"):
            response = backend.generate([
                {"role": "system", "content": "Return only the requested JSON object in your final answer."},
                {"role": "user", "content": 'Return exactly {"status":"ready"}.'},
            ], mode, config)
            write_json(output / f"{mode}.json", response)
            passed = loads(response["text"]) == {"status": "ready"}
            report["variants"].append({"mode": mode, "passed": passed})
        report["passed"] = all(row["passed"] for row in report["variants"])
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        write_json(output / "report.json", report)
        raise
    write_json(output / "report.json", report)
    if not report["passed"]:
        raise SystemExit(f"JSON interface probe failed: {key}")
    print(f"Cold/warm JSON interface probes passed: {key}", flush=True)


if __name__ == "__main__":
    main()
