**English** | [简体中文](README.zh-CN.md)

# Configuration Index

| File | Purpose |
| --- | --- |
| [formal_repeats_policy.json](formal_repeats_policy.json) | Single-engine asynchronous scheduling policy for five-round formal experiments |
| [unified_runtime.json](unified_runtime.json) | Unified runtime installation settings and version pins |
| [unified_requirements.lock](unified_requirements.lock) | Locked Python dependency manifest for the unified runtime |
| [comparison_models.json](comparison_models.json) | Model checkpoints and pinned revisions, including retained historical model metadata |

Full per-experiment parameters are not stored here; see `results/pr6_preparation/<experiment>/runtime_config.json`, `run_plan.json`, and `frozen_inputs.json`. Prepare and preflight new configurations in a fresh directory instead of overwriting historical experiment configs.

See the [Workspace Home](../README.md) and [Five-Round Async Guide](../README_FORMAL_ASYNC_REPEATS_DICC.md) for execution entry points.
