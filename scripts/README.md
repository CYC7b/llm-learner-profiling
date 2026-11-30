**English** | [简体中文](README.zh-CN.md)

# Script Index

## Five-Round Formal Profiling (Shared Async Entry Point)

| Step | Entry Point | Purpose |
| --- | --- | --- |
| 1 | [prepare_formal_async_repeats.py](prepare_formal_async_repeats.py) | Prepare a new five-round run from a source config, embed policy, and run CPU preflight |
| 2 | [formal_async_repeats.sbatch](formal_async_repeats.sbatch) | Single-A100, single-engine five-round generation followed by CPU evaluation |
| Generation worker | [launch_formal_async_repeats.py](launch_formal_async_repeats.py), [run_formal_async_repeats.py](run_formal_async_repeats.py) | Select model compatibility overlay/bootstrap, submit asynchronously, and persist per-round outputs |
| Evaluation | [evaluate_formal_async_repeats.py](evaluate_formal_async_repeats.py) | Run formal evaluation and bootstrap statistics after all five rounds and engine shutdown |

See the [Full Execution Guide](../README_FORMAL_ASYNC_REPEATS_DICC.md) for flags, CPU gates, walltimes, and submission steps.

## RQ3 W1 Robustness Experiment

| Task | Entry Point |
| --- | --- |
| Input construction & review | [prepare_rq3_inputs.py](prepare_rq3_inputs.py), [rq3_payload_review.py](rq3_payload_review.py) |
| CPU preflight gates | [prepare_rq3_cpu.sbatch](prepare_rq3_cpu.sbatch), [prepare_rq3_formal_cpu.sbatch](prepare_rq3_formal_cpu.sbatch) |
| GPU smoke checks | [rq3_smoke.py](rq3_smoke.py), [rq3_clean_reuse_gpu_smoke.py](rq3_clean_reuse_gpu_smoke.py), [rq3_clean_reuse_gpu_smoke.sbatch](rq3_clean_reuse_gpu_smoke.sbatch) |
| Four-strategy statistical analysis | [analyze_rq3_robustness.py](analyze_rq3_robustness.py), [analyze_rq3_formal_cpu.sbatch](analyze_rq3_formal_cpu.sbatch) |

See the [RQ3 Robustness Guide](../README_RQ3_ROBUSTNESS_DICC.md) for details.

## Per-Model Formal Source Configs & Smoke Verification

| Model / Task | Entry Point |
| --- | --- |
| Qwen3.8 AWQ unified config & smoke | [prepare_qwen38_awq_unified.py](prepare_qwen38_awq_unified.py), [prepare_qwen38_v8_formal_source.py](prepare_qwen38_v8_formal_source.py), [smoke_qwen38_awq_unified.py](smoke_qwen38_awq_unified.py), [smoke_qwen38_awq_unified.sbatch](smoke_qwen38_awq_unified.sbatch) |
| Gemma-4 formal config & FlashInfer smokes | [prepare_gemma_v8_formal_source.py](prepare_gemma_v8_formal_source.py), [prepare_gemma_v8_smoke.py](prepare_gemma_v8_smoke.py), [run_gemma_v8_smoke.py](run_gemma_v8_smoke.py), [smoke_gemma_v8.py](smoke_gemma_v8.py), [smoke_gemma_v8.sbatch](smoke_gemma_v8.sbatch), [prepare_gemma_fi071_smoke.py](prepare_gemma_fi071_smoke.py), [prepare_gemma_fi071_nvcc_smoke.py](prepare_gemma_fi071_nvcc_smoke.py), [prepare_gemma_fi071_gmu092_smoke.py](prepare_gemma_fi071_gmu092_smoke.py) |
| GPT-OSS 20B formal config & smoke | [prepare_gptoss_v8_formal_source.py](prepare_gptoss_v8_formal_source.py), [prepare_gptoss_v8_smoke.py](prepare_gptoss_v8_smoke.py), [smoke_gptoss_v8.py](smoke_gptoss_v8.py), [smoke_gptoss_v8.sbatch](smoke_gptoss_v8.sbatch) |
| Muse 30B / Nemotron 35B formal configs & benchmarks | [prepare_muse_v8_formal_source.py](prepare_muse_v8_formal_source.py), [prepare_nemotron_v8_formal_source.py](prepare_nemotron_v8_formal_source.py), [prepare_nemotron_v8_patched_source.py](prepare_nemotron_v8_patched_source.py), [bench_nemotron_kernels.py](bench_nemotron_kernels.py), [bench_nemotron_kernels.sbatch](bench_nemotron_kernels.sbatch), [bench_nemotron_budget.sbatch](bench_nemotron_budget.sbatch) |
| Generic model smoke probes | [smoke_model_profile.py](smoke_model_profile.py), [smoke_model_profile_a100.sbatch](smoke_model_profile_a100.sbatch), [smoke_unified_model.py](smoke_unified_model.py), [smoke_unified_models_a100.sbatch](smoke_unified_models_a100.sbatch) |

## Environment, Config, and Analysis Utilities

| Task | Entry Point |
| --- | --- |
| Unified runtime installation & toolchain | [bootstrap_unified_runtime.sh](bootstrap_unified_runtime.sh), [prepare_unified_cuda_toolchain.py](prepare_unified_cuda_toolchain.py), [build_unified_gguf.sbatch](build_unified_gguf.sbatch) |
| Environment, native library & SM80 compile checks | [preflight_unified_runtime.py](preflight_unified_runtime.py), [preflight_unified_runtime.sbatch](preflight_unified_runtime.sbatch), [preflight_qwen36_awq.py](preflight_qwen36_awq.py), [check_unified_native_libraries.py](check_unified_native_libraries.py), [validate_unified_sm80_compile.py](validate_unified_sm80_compile.py), [validate_gptoss_fp8_compile.py](validate_gptoss_fp8_compile.py), [validate_gptoss_a100_attention_compile.py](validate_gptoss_a100_attention_compile.py), [diagnose_flashinfer_fatbin_sm80.py](diagnose_flashinfer_fatbin_sm80.py), [probe_flashinfer_gemma_sm80.py](probe_flashinfer_gemma_sm80.py) |
| Model config generation & checkpoint download | [build_model_profile_config.py](build_model_profile_config.py), [build_cross_model_config.py](build_cross_model_config.py), [build_engine_variant_config.py](build_engine_variant_config.py), [prepare_unified_model_configs.py](prepare_unified_model_configs.py), [download_qwen38_awq.py](download_qwen38_awq.py) |
| Context length, compression & prefix checks | [precheck_unified_context_lengths.py](precheck_unified_context_lengths.py), [precheck_handle_compression.py](precheck_handle_compression.py), [check_w1_prefix_tokens.py](check_w1_prefix_tokens.py) |
| Throughput benchmarks & experiment analysis | [benchmark_qwen36_awq.py](benchmark_qwen36_awq.py), [benchmark_qwen36_awq_a100.sbatch](benchmark_qwen36_awq_a100.sbatch), [analyze_gold100_experiment.py](analyze_gold100_experiment.py), [analyze_inference_workload.py](analyze_inference_workload.py) |

See the [Results Index](../results/README.md) for experiment outputs and the [Workspace Home](../README.md) for overall navigation.
