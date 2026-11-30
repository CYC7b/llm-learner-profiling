"""Inherited by the Gemma parent and every spawned worker; disabled by default."""
import os
import sys

if os.environ.get("GEMMA_A100_FP8_COMPAT_028") == "1":
    try:
        from gemma_ampere_fp8_028 import activate
        activate()
    except BaseException as error:
        print(f"Gemma SM80 bootstrap failed: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        os._exit(78)
