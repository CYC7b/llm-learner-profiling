# Learner Profile Schema v4 (Ticket 23)

The dynamic two-week contracts for `phase2_dynamic_2w_v1`. Every contract is
selected explicitly from a record's declared `schema_version` and validates the
two-week dynamic schema family without implicit version coercion.

## Contracts

| Contract | File | `schema_version` |
|---|---|---|
| availability placeholder | `window_availability.schema.json` | `window_availability_v1` |
| concept catalogue snapshot | `concept_catalogue.schema.json` | `concept_catalogue_v1` |
| runnable request | `llm_profiler_input_v4.schema.json` | `llm_profiler_input_v4` |
| model profile | `learner_profile_v4.schema.json` | `learner_profile_v4` |
| human reference | `human_dynamic_reference.schema.json` | `human_dynamic_reference` |
| evaluator-only human label projection | `human_reference_profile_v1.schema.json` | `human_reference_profile_v1` |
| run envelope | `dynamic_run_record.schema.json` | `dynamic_run_record_v1` |

`observation_evidence.schema.json` holds the shared sequence identity, source
keys, one-week evidence and statistics definitions. It declares no root type and
is never validated on its own.

`learner_profiling/dynamic_contracts.py` selects a contract from the declared
`schema_version` and never infers one from a record's shape. A v3 version string
raises instead of being absorbed into this family.

## Five states that must not be confused

1. **Availability placeholder** — a planned timepoint, including
   `coverage_unknown`. It carries no evidence and `runnable_request` is
   permanently `false`.
2. **Runnable request** — `observation_status` is `observed_nonempty` or
   `observed_empty` only, so a coverage gap cannot be dressed up as a runnable
   empty week. Planned slots and runnable requests are counted separately.
3. **Pending** — a reference slot whose `human_final` is `null` and whose
   `review_status` is not `accepted`.
4. **Accepted human reference** — `review_status: accepted` requires recorded
   human review provenance, a `reviewed_at` timestamp and a filled `human_final`.
   A completion flag alone cannot become accepted.
5. **Run envelope** — exactly one terminal record per
   `(condition_id, sequence_id, update_index)`, including failures that must not
   appear among the strict profiles.

## Reference scope by attribute

The evaluator-only projection applies the same evidence, level, state and
operation checks to accepted human reference labels while keeping the model
output contract (`learner_profile_v4.schema.json`) separate. Material prepared
before W2 is not proof of a blind W1 review.

References are `(window_id, event_id)` pairs, not bare event IDs, so each one can
be scoped in time:

- `engagement` and `mastery` may cite the current seven days only.
- knowledge weakness may cite any window supplied in the request, that is W1 at
  the first timepoint and W1 plus W2 at the second, for the same learner and
  course.
- A window or event the request does not contain, or an event at or after
  `as_of_time`, is rejected.

## Evidence locks

Mastery keeps the fewer-than-five-distinct-problems lock: below that it must be
`insufficient_evidence`. Knowledge weakness no longer inherits that lock, so one
earlier and one new error about the same concept stay identifiable in a sparse
week (spec §5.1). `KW_INHERITS_MASTERY_LOCK` records this in code.

## Identity

Catalogue identities are `prefix:course_id:local_name` with `ch:` for a chapter,
`cn:` for a concept and `sk:` for a skill cluster. The prefix must agree with the
declared granularity, the course segment must match the record's course, and
`__unmapped__` cannot be an identity: unmapped errors stay in their own evidence
set instead of becoming a shared candidate.

## What JSON Schema cannot enforce

The schemas fix the shape, the closed key set and every conditional that reads a
single record. `dynamic_contracts.py` adds the checks that need two values at
once: scope pairing, per-attribute reference scope, catalogue membership,
source-event-key deduplication, the mastery lock, and
agreement between the active set and the update records.

Neither layer decides whether a rationale is educationally right, whether a
concept link holds or whether counter-evidence really cancels a weakness. Those
remain human judgements (spec §10, §11.1). Run-level error buckets and evaluation
pairing belong to Ticket 30.

## Fixtures

`tests/fixtures/phase2_dynamic/` holds the legal fixtures; `invalid/` holds one
illegal variant per rejection with `EXPECTED.json` naming the code that must
reject it. Regenerate with:

```bash
python3 -m learner_profiling.dynamic_fixtures --output tests/fixtures/phase2_dynamic
```

They are contract fixtures only: not reference labels, not synthetic accuracy
expectations and not evidence about any real learner.
