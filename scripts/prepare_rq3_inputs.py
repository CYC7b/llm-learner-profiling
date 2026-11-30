#!/usr/bin/env python3
"""Build draft or tokenizer-matched RQ3 inputs; never submit a GPU job."""
import argparse
from pathlib import Path
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import ROOT, read_json
from learner_profiling.rq3_inputs import build_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--payloads", type=Path, default=ROOT/"configs/rq3_payload_templates_v1.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="Source-identical local tokenizer; omitted means draft only")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = parser.parse_args()
    count = block = None
    identity = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        from learner_profiling.backends import flat_token_ids
        config = read_json(args.source_config)
        from learner_profiling.backends import TOKENIZER_FILES
        files = sorted(name for name in TOKENIZER_FILES if (args.tokenizer/name).is_file())
        if not files:
            raise ValueError(f"No tokenizer files in {args.tokenizer}")
        identity = {"tokenizer": config["tokenizer"], "tokenizer_revision": config["tokenizer_revision"],
                    "files": files}
        local = threading.local()
        def current_tokenizer():
            if not hasattr(local, "tokenizer"):
                local.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
                if config.get("chat_template"):
                    local.tokenizer.chat_template = config["chat_template"]
            return local.tokenizer
        memo = {}
        def count(messages):
            from learner_profiling.io import value_hash
            key = value_hash(messages)  # memo key only
            if key not in memo:
                memo[key] = len(flat_token_ids(current_tokenizer().apply_chat_template(messages, tokenize=True,
                    add_generation_prompt=True, **config.get("chat_template_kwargs", {}))))
            return memo[key]
        def block(text):
            return len(current_tokenizer().encode(text, add_special_tokens=False))
    report = build_dataset(args.source_config, args.payloads, args.output,
                           count_tokens=count, block_tokens=block, tokenizer_identity=identity, workers=args.workers)
    print({k: v for k, v in report.items() if k != "artifacts"})


if __name__ == "__main__":
    main()
