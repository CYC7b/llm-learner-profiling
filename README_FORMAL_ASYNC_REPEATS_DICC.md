**English** | [简体中文](README_FORMAL_ASYNC_REPEATS_DICC.zh-CN.md)

# Default Entry Point for Five-Round Formal Profiling

The active scheduling policy is `single_engine_async_5x_v3`: per-learner W1→W2 dependency within each round, and cross-round tail overlap triggered at `max_num_seqs - 1`.
Model, weights, seed, prompts, thinking/output budgets, submission width, and global concurrency are all preserved from the source configuration.
Historical dated scripts are not reused for new five-round runs; all new five-round experiments are prepared and submitted through this entry point.

## How Five-Round Execution Works

- A single `AsyncLLM` instance is initialized and shared across all five rounds, retaining weights, compilation artifacts, and CUDA graphs.
- Requests are submitted and received independently via `AsyncLLM.generate()`. Each round's runner still assembles, validates, and persists records on its own CPU thread without concurrently calling legacy `LLM.generate()`.
- Within each round, execution advances per learner (`schedule="per_sequence"`): as soon as a learner's W1 reaches a terminal state and its `canonical.json` is fsynced to disk, that learner's W2 is assembled and submitted immediately without waiting for other learners. W2 uses only the same round's, same condition's, same learner's W1—never cross-round outputs. Retries, resume, W1 sharing, and length prechecks match phased scheduling.
- The next round's W1 requests are released as soon as the current round's non-terminal W2 count (including not-yet-assembled W2s) drops to `max_num_seqs - 1` (23 for c24, 31 for c32, 47 for c48, 63 for c64). Since each unfinished learner occupies at most one active request, the current round alone can no longer saturate concurrency. Global concurrency stays at its source value and is never multiplied across overlapping rounds.
- vLLM continues FCFS queueing: once released, newly assembled W2s from the previous round's remaining learners queue behind already-submitted W1s of the next round. This affects completion ordering only, not request contents; per-round wall times lengthen while overlap increases.
- All requests within a round share that round's `cache_salt`, and distinct rounds receive distinct salts. This preserves within-round prefix caching while isolating prefix caches across rounds, without calling global prefix-cache reset APIs.
- Outputs are collected with `FINAL_ONLY` (full output plus token lists), preserving reasoning channels, DTO compilation, failure envelopes, and history reconstruction.
- Any engine OOM or fatal error halts the entire batch while keeping already-persisted records; the engine is never silently reinitialized under the same run configuration.
- Only after all five rounds complete, the engine shuts down, and the generation process exits does CPU evaluation and statistical analysis begin.

Parsing, input assembly, W1/W2 contract validation, and durable persistence still occur during generation. Only formal `dynamic-validate` and `dynamic-metrics` scoring/bootstrap are deferred until after shutdown.

The default Slurm entry point runs CPU evaluation within the same job after the generation process exits; at that point the model process and CUDA context are released, though the Slurm GPU allocation remains held until the job terminates. To release the GPU before CPU statistics, run the generation launcher alone, let the GPU job exit, and then run the same evaluation entry point on a CPU allocation. Do not equate engine exit with Slurm GPU release.

## Preparation and Submission

Each experiment uses a fresh preparation directory and run ID:

```bash
python scripts/prepare_formal_async_repeats.py \
  --source-config <model-formal-source-config.json> \
  --output results/pr6_preparation/<new-experiment-name> \
  --run-id <new-experiment-name>

CUDA_VISIBLE_DEVICES="" python scripts/prepare_formal_async_repeats.py \
  --preparation results/pr6_preparation/<new-experiment-name> --preflight
```

Preparation records paths to inputs, prompts, policy, code, and source configuration, embedding the policy into runtime settings.
CPU preflight checks checkpoint/tokenizer file existence, unified package versions, complete `AsyncEngineArgs`, token budgets, per-mode constraints, and the `cache_salt` input interface.
Walltime defaults to the source `run_plan.json` (or 4 hours if absent), overridable via `--walltime HH:MM:SS`; pass the matching `--time` on submission.

Pure CPU preflight does not activate SM80 GPU bootstraps. Isolated FlashInfer candidate configs require prepending their declared overlay to `PYTHONPATH` during preflight. During actual generation, the launcher automatically selects the GPT-OSS / Gemma scoped bootstrap or FlashInfer overlay declared by the config and clears stale environment variables from other models. CPU evaluation processes do not inherit these bootstraps.

After CPU preflight passes, submit an authorized experiment with:

```bash
export FORMAL_PREPARATION=results/pr6_preparation/<new-experiment-name>
export FORMAL_PROFILING_AUTHORIZATION='<recorded-authorization-for-this-experiment>'
sbatch --time=<walltime-from-run_plan.json> scripts/formal_async_repeats.sbatch
```

Ensure the log directory exists before submission: `mkdir -p results/phase2_dynamic/logs`.

Standalone generation and CPU evaluation entry points:

```bash
python scripts/launch_formal_async_repeats.py --preparation "$FORMAL_PREPARATION"
CUDA_VISIBLE_DEVICES="" python scripts/evaluate_formal_async_repeats.py --preparation "$FORMAL_PREPARATION"
```

## Outputs and Timing

The output root is `results/phase2_dynamic/<run_id>/`:

- `repeat_01` through `repeat_05`: isolated requests, per-attempt logs, profiles, failure records, `completion.json`, and `manifest.json`.
- `eval_repeat_01` through `eval_repeat_05`: formal evaluation rows and metrics written only after all five rounds finish generating.
- `engine.json`, `generation_summary.json`: live engine parameters, setup time, total generation wall time, and shutdown flag for the single engine.
- `schedule_events.jsonl`: planned W2 count per round (`round_planned`), request submissions/completions, per-round cache salt, next-round release trigger, and remaining W2 count at release.
- `timing_repeat_*.json`: per-round wall time, actual generations, output tokens, and terminal status counts.

With cross-round overlap, per-round wall times cannot be summed to obtain total five-round duration. `request_seconds_sum` sums concurrent request latencies (including queue wait) and must not be interpreted as exclusive engine generation time. Compare total runtime using engine setup time plus `generation_wall_seconds`, reporting CPU evaluation time separately.

## Verification Scope & Reference Preparation

Tests exercise the real runner, two-week inputs, and controllable async outputs to verify per-learner W1→W2 progression, same-round profile inheritance, per-round cache-salt isolation, early next-round release at `max_num_seqs - 1`, concurrency limits, crash resume, and fatal-error halt, as well as preservation of source model/task parameters and prohibition of premature evaluation.

Primary-model reference five-round preparation: `results/pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/` (concurrency 32, seed `20261004`, thinking budget `16384`, max output `49152`).

Default entry-point rules are fixed in [configs/formal_repeats_policy.json](configs/formal_repeats_policy.json) so all new five-round experiments use single-engine async scheduling.
