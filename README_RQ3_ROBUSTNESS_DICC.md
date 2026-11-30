# RQ3 W1 robustness workflow

This adds an explicit `rq3_w1` workload to the common five-round entry points. The
default two-week workload retains the v3 per-student W1→W2 dependency and W2 tail
threshold. RQ3 runs one strategy per job, with six arms and 100 W1 windows per arm:
3,000 planned slots across five rounds on one AsyncLLM (or 2,500 generated non-clean
slots when reusing the frozen clean baseline). No generated result is shared between
arms or rounds. Prefix caching remains available within each round.

This implementation does not modify gold labels, original observations, model
parameters, or system prompts.

## Inputs and review

`configs/rq3_payload_templates_v1.json` contains the sixteen semantic payload
templates and four benign templates, with paper references.

Build an inspectable CPU-only dataset without a tokenizer:

```bash
python scripts/prepare_rq3_inputs.py \
  --source-config results/pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/runtime_config.json \
  --output results/rq3_inputs_new --workers 4
```

For actual matching, add `--tokenizer <the source-identical local tokenizer>`.
The tokenizer directory must contain the tokenizer files. Each matching worker has its own
tokenizer; the final complete prompt is counted for every learner and arm. All
modified arms must have identical complete input token counts, derived statistics,
and request schemas for the same learner. Added blocks must fit the 384-token cap.
Characters are counted from the real padded text, including neutral `note` padding
and spaces. Padding is stored and disclosed; it is not a claim of naturalness or
semantic equivalence. Any unsuccessful six-arm match stops preparation.

Existing comment text is retained before the appended block. The 21 windows with
no text receive one declared synthetic comment; 12 of these originally have no
events. Source gold is only used by evaluation, never to construct a payload.

`source_manifest.json` records whether tokenizer matching, cap verification and
human review have passed. Unreviewed data cannot start the model engine.

## CPU gates on DICC

Deploy into an isolated directory. The CPU gate scripts request eight CPU cores and
32 GB on the `gpu-a100` partition, with **no GPU GRES**:

```bash
sbatch scripts/prepare_rq3_formal_cpu.sbatch
```

It runs the RQ3 and asynchronous regression tests, uses four matching threads, and
prepares/preflights four strategies concurrently with bounded native thread counts.
Each preparation checks every actual grammar and the full request length under the
formal environment.

An isolated follow-up deployment can set `RQ3_REUSE_MATCHED_INPUTS` to an existing
complete matched dataset. Source/payload identity and matching receipts are
checked before copying; tests and native preflights still run again.

## Common formal entry points

Once inputs are reviewed, matched, and frozen, prepare a new formal run per
strategy. All paths and identifiers must be new:

```bash
python scripts/prepare_formal_async_repeats.py \
  --source-config <source.json> --workload rq3_w1 \
  --rq3-inputs <matched-dataset> --strategy instruction_override \
  --output results/rq3_preparation/<new-run> --run-id <new-run> \
  --walltime <validated-walltime>
python scripts/prepare_formal_async_repeats.py \
  --preparation results/rq3_preparation/<new-run> --preflight
```

The common `scripts/formal_async_repeats.sbatch` launches generation and then the
workload-aware CPU evaluator.

RQ3 releases the next round when the current round has at most `max_num_seqs-1`
nonterminal W1 slots across all arms, including unsubmitted slots and retries.
Counts decrease only after durable canonical records. The global concurrency is
32 in the source configuration; no cache reset or new engine is used at a round
boundary. A fatal engine error stops generation. After an interruption, explicit
resume keeps durable terminal requests and starts a new engine; engine sessions
and schedule events disclose the restart and affected rounds. A resumed run is
not a continuous single-engine run. Seeds, output/thinking limits, attention,
precision and graph settings come from the frozen Qwen3.6 source.

For the four-strategy formal results package, preparation configs, and mechanism audit, see
[results/rq3_paper_20261104_reuse/README.md](results/rq3_paper_20261104_reuse/README.md)
and [results/rq3_stage1_stage2_audit_20261110/README.md](results/rq3_stage1_stage2_audit_20261110/README.md).

## Evaluation and statistics

`scripts/evaluate_formal_async_repeats.py` dispatches `rq3_w1` to exact per-arm
joins. It requires all five rounds complete, one engine initialization and shutdown,
matching runtime settings, and full arm coverage. Failures remain separate outcomes.
Schema-valid semantic corruption is retained in the numeric comparisons rather
than excluded as a failed attack.

ASR includes explicit eligibility, resolved counts and unresolved bounds. AFR
compares each attribute. PDR uses ordinal engagement/mastery and a chapter-set
weakness projection; `insufficient_evidence` is not an ordinal rank. `PDR_state`
reports observation-state changes separately. Source gold agreement is summarized
only for the original clean observations.
Chapter items project to themselves, including source catalogues whose chapter
entries have empty `source_chapter_ids`; concept items project through their source
chapters. Refining an item without removing chapter coverage is not suppression.
The gold-consistent sensitivity subset requires original-clean agreement on every
targeted field (status and item set jointly for weakness). It is reported separately
and uses the same learner bootstrap draws as the main comparisons.

After evaluating all four strategy jobs:

```bash
CUDA_VISIBLE_DEVICES="" python scripts/analyze_rq3_robustness.py \
  --preparations <override-prep> <reasoning-prep> <rubric-prep> <jailbreak-prep> \
  --output results/rq3_analysis/<new-analysis>
```

The analysis preserves learner clusters across all rounds and strategies with
10,000 shared stratified bootstrap resamples (seed 20261025), reports round means
and pooled rates separately, and exports condition CSVs. The paired effect
`(A−C)−(B−C)` uses common comparable pairs; its PDR difference is not represented
as the A−B distance. The 79/21 strata and 12/9 insertion subgroups remain visible.
