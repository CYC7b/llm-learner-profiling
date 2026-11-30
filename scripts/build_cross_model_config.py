#!/usr/bin/env python3
"""Derive a cross-model base runtime config from a frozen single-model one.

Framework generalisation needs a second target model under the same contract. Every
generation-semantics key is pinned by runtime_settings, so a model swap cannot reuse
an existing freeze: this script rebuilds the model identity from the downloaded weights
and leaves everything else (templates, gold, DTO, decoding schema, sampling) untouched.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learner_profiling.model_profiles import quantization_bits
from learner_profiling.io import ROOT, read_json, read_jsonl, write_json

# Keys that name the model and must be rebuilt; anything else is inherited verbatim.
MODEL_IDENTITY = ("model", "model_family", "tokenizer", "revision", "tokenizer_revision",
                  "quantization", "dtype", "chat_template",
                  "reasoning_parser", "reasoning_delimiter", "chat_template_kwargs")
# TOKENIZER_FILES comes from backends: the runner rejects any tokenizer file that is on
# disk but unhashed, so the two lists must not drift apart.


def chat_template_of(directory):
    """vLLM reads chat_template.jinja when present, else tokenizer_config.json."""
    jinja = directory / "chat_template.jinja"
    if jinja.exists():
        return jinja.read_text(encoding="utf-8")
    config = read_json(directory / "tokenizer_config.json")
    template = config.get("chat_template")
    if not template:
        raise ValueError(f"No chat template in {directory}; pass --chat-template-file")
    if isinstance(template, list):  # Some repos ship a list of named templates.
        template = next(t["template"] for t in template if t.get("name") == "default")
    return template


def identity_of(model_dir, args):
    """What the runner's checkpoint guard will be held to for this model.

    Read from config.json so the declaration matches the weights that were downloaded,
    then frozen: the guard compares the checkpoint against this, and runtime_settings
    covers it, so a swapped checkpoint cannot pass under another model's receipt.
    """
    config = read_json(model_dir / "config.json")
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    quant = config.get("quantization_config") or {}
    return {
        "model_type": config.get("model_type"),
        "architectures": list(config.get("architectures") or []),
        "hidden_size": text.get("hidden_size"),
        "num_hidden_layers": text.get("num_hidden_layers"),
        "intermediate_size": text.get("intermediate_size"),
        "model_family": args.model_family,
        "quantization_bits": quantization_bits(quant),
        "quant_method": str(quant.get("quant_method") or "").lower() or None,
    }


def derive(source, model_dir, args, *, model_file=None, tokenizer_dir=None, tokenizer_revision=None):
    tokenizer_dir = tokenizer_dir or model_dir
    config_dir = tokenizer_dir if model_file else model_dir
    config = {key: value for key, value in source.items() if key not in
              ("authorization", "config_value_sha256", "run_id", "experiment_revision")}
    template = (Path(args.chat_template_file).read_text(encoding="utf-8")
                if args.chat_template_file else chat_template_of(tokenizer_dir))
    config.update({
        "model": (model_file or model_dir).as_posix(),
        "tokenizer": tokenizer_dir.as_posix(),
        "model_family": args.model_family,
        "revision": args.revision,
        "tokenizer_revision": tokenizer_revision or args.revision,
        "quantization": args.quantization,
        "dtype": args.dtype,
        "chat_template": template,
        "reasoning_parser": args.reasoning_parser,
        "reasoning_delimiter": args.reasoning_delimiter,
        "chat_template_kwargs": json.loads(args.chat_template_kwargs),
        "model_identity": identity_of(config_dir, args),
        "authorization": None,
        "run_id": args.run_id,
        "experiment_revision": args.revision_label,
    })
    if model_file:
        config["hf_config_path"] = config_dir.as_posix()
    if args.max_num_seqs is not None:
        if args.max_num_seqs < 1 or args.max_num_seqs > config["batch_size"]:
            raise ValueError(f"max_num_seqs must be in 1..batch_size ({config['batch_size']})")
        config["engine_options"] = dict(config["engine_options"], max_num_seqs=args.max_num_seqs)
    missing = [key for key in MODEL_IDENTITY if key not in config]
    if missing:
        raise ValueError(f"Model identity incomplete: {missing}")
    if config["quantization"] == source["quantization"] and config["model"] == source["model"]:
        raise ValueError("Source and target model are identical; nothing to compare")
    return config


def context_budget(config, length_report):
    """A smaller context on the new model must not silently truncate evidence."""
    rows = [row for row in read_jsonl(length_report) if row.get("condition_id") != "stage1_rules"]
    longest = max(rows, key=lambda row: row["input_tokens"])
    total = longest["input_tokens"] + config["max_tokens"]
    if total > config["max_model_len"]:
        raise ValueError(
            f"Context budget unsafe on the new model: {longest['input_tokens']} input + "
            f"{config['max_tokens']} output = {total} > max_model_len {config['max_model_len']}. "
            "Tokenisation differs per model, so re-measure before lowering max_tokens.")
    return {"requests": len(rows),
            "max_annotation_item": f"{longest['sequence_id']}_W{longest['update_index']}",
            "source_max_input_tokens": longest["input_tokens"], "max_total_tokens": total,
            "margin_tokens": config["max_model_len"] - total,
            "note": "Input tokens are the source model's tokenisation; the new model must be "
                    "re-measured by the runner's own length precheck before the formal run."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-config", type=Path, required=True,
                   help="Frozen base_runtime_config.json of the single-model line")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--length-report", type=Path, required=True,
                   help="length_report.jsonl of the source-model formal run")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-family", required=True)
    p.add_argument("--revision", required=True, help="Weight provenance label")
    p.add_argument("--revision-label", required=True, help="experiment_revision for this line")
    p.add_argument("--run-id", required=True)
    p.add_argument("--quantization", required=True)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--reasoning-parser", required=True)
    p.add_argument("--reasoning-delimiter", default=None,
                   help="Omit for models whose reasoning is a separate channel, not a delimiter")
    p.add_argument("--chat-template-kwargs", default="{}")
    p.add_argument("--chat-template-file", type=Path)
    p.add_argument("--max-num-seqs", type=int,
                   help="Override engine_options.max_num_seqs; the second model's weights and "
                        "KV layout differ, so the source model's concurrency is not a given")
    args = p.parse_args()
    if args.output.exists():
        raise ValueError(f"Refusing to overwrite {args.output}")
    source = read_json(args.source_config)
    config = derive(source, args.model_dir, args)
    config["cross_model_precheck"] = context_budget(config, args.length_report)
    config["cross_model_provenance"] = {
        "source_model_family": source["model_family"],
        "unchanged": "templates, gold, prompt, decoding schema, DTO and handle encoding",
        "limitation": "A second model tests whether the framework transfers; it is not a "
                      "controlled size comparison and carries no target-model receipt.",
    }
    write_json(args.output, config)
    print(f"Wrote {args.output}")
    for key in ("model_family", "quantization", "reasoning_parser", "max_model_len", "max_tokens"):
        print(f"  {key}: {config[key]}")
    print(f"  context margin: {config['cross_model_precheck']['margin_tokens']} tokens")


if __name__ == "__main__":
    main()
