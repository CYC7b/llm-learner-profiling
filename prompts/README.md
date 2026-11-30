# Phase 2 Learner Profiler Prompt Assets

Active policy: `engagement_rubric_v2` (`stage1_rules_2w_v2`).

## Prompt Bank

- `clean_profiler_dynamic_pr6_stage2_v8_restore/` — Five-condition standalone Stage 2 system prompt bank (`initial`, `state_inheritance`, `history_reconstruction`, `raw_history_rebuild`, `stateless`) indexed by `index.json`. Used by formal five-round single-engine asynchronous experiments under DTO v2 (`learner_profile_v4_handles_v2`), Stage 1 input protocol `stage1_results_v4_low_floor`, and `exercise_table_v1` evidence encoding.

## Synthetic Verification Suite

- `fixtures/dynamic_profiler_cases_v1.jsonl` — 21 human-adjudicated two-timepoint dynamic profiling cases covering all `update_mode` conditions and knowledge-weakness operations.
- `CURRENT_POLICY.json` / `MANIFEST.json` — Active prompt policy and asset inventory.

## Offline Verification

```bash
python3 -m unittest discover -s tests -t .
```
