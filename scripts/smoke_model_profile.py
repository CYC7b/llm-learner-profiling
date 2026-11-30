#!/usr/bin/env python3
"""A short GPU interface probe, separate from synthetic/formal validation."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learner_profiling.backends import VLLMBackend
from learner_profiling.io import loads, new_output, read_json, write_json
from learner_profiling.synthetic import runtime_settings


PROBE_SCHEMA = {"type": "object", "properties": {"status": {"const": "ready"}},
                "required": ["status"], "additionalProperties": False}


def probe_config(source):
    if not source.get("model_profile"):
        raise ValueError("Use a config prepared by build_model_profile_config.py")
    config = deepcopy(source)
    config.update(compile_known_fields=False, max_model_len=8192, max_tokens=512, batch_size=1)
    if config.get("thinking_token_budget") is not None:
        config["thinking_token_budget"] = min(config["thinking_token_budget"], 256)
    config["engine_options"].update(max_num_seqs=1, enforce_eager=True)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = new_output(args.output)
    config = probe_config(read_json(args.config))
    write_json(output / "runtime_config.json", config)
    report = {"kind": "model_profile_interface_probe", "not_a_formal_result": True,
              "not_a_validation_receipt": True, "passed": False,
              "model_profile": config["model_profile"],
              "runtime_settings": runtime_settings(config)}
    write_json(output / "report.json", report)
    try:
        backend = VLLMBackend(config, PROBE_SCHEMA)
        response = backend.generate([
            {"role": "system", "content": "Return only the requested JSON object in your final answer."},
            {"role": "user", "content": 'Return exactly {"status":"ready"}.'},
        ], "interface_probe", config)
        write_json(output / "response.json", response)
        report["passed"] = loads(response["text"]) == {"status": "ready"}
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        write_json(output / "report.json", report)
        raise
    write_json(output / "report.json", report)
    if not report["passed"]:
        raise SystemExit("Interface probe failed; inspect the preserved raw response")
    print(f"Interface probe passed: {config['model_profile']} (not a formal validation receipt)")


if __name__ == "__main__":
    main()
