"""Opt-in bootstrap inherited by vLLM's spawned EngineCore processes."""
import os
import sys

if os.environ.get("GPTOSS_A100_FP8_COMPAT_028") == "1":
    try:
        from gptoss_ampere_fp8_028 import activate
        activate()
    except Exception as error:
        sys.stderr.write(f"GPT-OSS vLLM 0.28 A100 adaptation startup failed: {error}\n")
        sys.stderr.flush()
        os._exit(78)
