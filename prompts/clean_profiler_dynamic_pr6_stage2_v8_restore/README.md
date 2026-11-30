**English** | [简体中文](README.zh-CN.md)

# Stage 2 Dynamic Learner Profiler Prompt Bank

Five standalone per-condition Stage 2 system prompts routed by `index.json` according to `update_mode` (`initial`, `state_inheritance`, `history_reconstruction`, `raw_history_rebuild`, `stateless`):

- **Two-Stage Boundary**: Stage 1 deterministic rules compute admissible level bands, evidence locks, and chapter-level weakness candidates (protocol `stage1_results_v4_low_floor`); Stage 2 combines those bounds with qualitative in-window evidence to emit final ratings and evidence references.
- **Text Engagement Boundary**: On-topic course engagement defaults to the unique Stage 1 baseline; language-practice demotion applies only to greetings, apologies, small talk, and course-unrelated generic practice sentences. Slogans, catchphrases, commemorative notes, and keyword notes mentioning course concepts count as shallow but on-topic course engagement.
- **Structured Decoding Constraints**: Used together with per-request `learner_profile_v4_handles_v2` (DTO v2) decoding grammars and lossless compact `exercise_table_v1` problem encoding.
