"""Opt-in bootstrap inherited by vLLM's spawned EngineCore processes."""
import os
import sys

if os.environ.get("THINKING_BUDGET_SCAN_028") == "1":
    try:
        from thinking_budget_scan_028 import activate
        activate()
        os.environ["THINKING_BUDGET_SCAN_028_ACTIVE"] = "1"
    except Exception as error:
        sys.stderr.write(f"Thinking-budget incremental scan startup failed: {error}\n")
        sys.stderr.flush()
        os._exit(78)
