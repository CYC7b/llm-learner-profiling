#!/usr/bin/env python3
"""Derive an engine-tuning variant of a frozen config: same model, same prompt, new throughput settings.

Efficiency work must stay separable from the judgement it measures. Everything that decides
what the model sees or emits is inherited byte for byte; only engine_options (and optionally
max_tokens) move, and runtime_settings covers both so a variant can never reuse the
source run's freeze receipt.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learner_profiling.io import ROOT, read_json, read_jsonl, write_json

# Moving any of these would change what the model sees or how it decodes, so a variant
# that touches them is no longer an engine-only change and must not claim to be one.
JUDGEMENT_KEYS = ("model", "tokenizer", "chat_template",
                  "chat_template_kwargs", "quantization", "dtype", "temperature", "top_p", "seed",
                  "guided_backend", "decoding_schema_drop_keywords", "reasoning_parser",
                  "reasoning_delimiter", "thinking_token_budget", "compile_known_fields",
                  "generation_dto_version", "handle_encoding_version", "prompt_path",
                  "templates_path", "max_model_len")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--revision-label", required=True)
    p.add_argument("--engine-options", default="{}",
                   help='JSON merged into engine_options, e.g. \'{"max_num_seqs": 10}\'')
    p.add_argument("--max-tokens", type=int,
                   help="Lower the output budget; the runner still refuses to truncate evidence")
    p.add_argument("--length-report", type=Path,
                   help="length_report.jsonl of the source run, to re-check the context budget")
    p.add_argument("--note", default="", help="Why this variant exists; kept with the config")
    args = p.parse_args()
    if args.output.exists():
        raise ValueError(f"Refusing to overwrite {args.output}")

    source = read_json(args.source_config)
    config = {k: v for k, v in source.items()
              if k not in ("authorization", "config_value_sha256", "run_id", "experiment_revision")}
    overrides = json.loads(args.engine_options)
    if not isinstance(overrides, dict):
        raise ValueError("--engine-options must be a JSON object")
    config["engine_options"] = {**config["engine_options"], **overrides}
    if args.max_tokens is not None:
        config["max_tokens"] = args.max_tokens
    config.update(run_id=args.run_id, experiment_revision=args.revision_label, authorization=None)

    seqs = config["engine_options"].get("max_num_seqs")
    if seqs is not None and config["batch_size"] < seqs:
        raise ValueError(f"batch_size {config['batch_size']} < max_num_seqs {seqs}")
    moved = [k for k in JUDGEMENT_KEYS if k in source and config.get(k) != source[k]]
    if moved:
        raise ValueError(f"Not an engine-only variant; these decide the judgement: {moved}")

    if args.length_report:
        rows = [r for r in read_jsonl(args.length_report) if r.get("condition_id") != "stage1_rules"]
        longest = max(rows, key=lambda r: r["input_tokens"])
        total = longest["input_tokens"] + config["max_tokens"]
        if total > config["max_model_len"]:
            raise ValueError(f"Context budget unsafe: {total} > {config['max_model_len']}")
        produced = [r for r in rows if r.get("output_tokens")]
        config["engine_variant_precheck"] = {
            "max_input_tokens": longest["input_tokens"],
            "max_total_tokens": total, "margin_tokens": config["max_model_len"] - total,
            "note": "Output budget must stay above the source run's observed maximum; the runner "
                    "fails the slot rather than truncating, so a too-small budget shows up as a "
                    "failure, never as a silently shortened answer.",
        }
    config["engine_variant"] = {
        "source_run_id": source.get("run_id"),
        "engine_options_changed": overrides,
        "max_tokens": {"from": source["max_tokens"], "to": config["max_tokens"]},
        "note": args.note,
        "limitation": "Engine settings do not change the prompt, evidence or sampling, but batch "
                      "composition can still flip individual borderline tokens under greedy "
                      "decoding. Treat a variant as a new run, not as the source run made faster.",
    }
    write_json(args.output, config)
    print(f"Wrote {args.output}")
    print(f"  run_id: {config['run_id']}")
    print(f"  engine_options: {json.dumps(config['engine_options'], ensure_ascii=False)}")
    print(f"  max_tokens: {config['max_tokens']}")


if __name__ == "__main__":
    main()
