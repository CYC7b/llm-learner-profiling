[English](README.md) | **简体中文**

# 脚本索引

## 后续五轮正式实验（通用异步入口）

| 顺序 | 入口 | 用途 |
| --- | --- | --- |
| 1 | [prepare_formal_async_repeats.py](prepare_formal_async_repeats.py) | 从来源配置准备新五轮实验；记录策略并运行 CPU 预检 |
| 2 | [formal_async_repeats.sbatch](formal_async_repeats.sbatch) | 单张 A100、单引擎五轮生成，结束后执行 CPU 评估 |
| 生成子进程 | [launch_formal_async_repeats.py](launch_formal_async_repeats.py)、[run_formal_async_repeats.py](run_formal_async_repeats.py) | 选择模型兼容环境，异步提交并按轮保存结果 |
| 评估 | [evaluate_formal_async_repeats.py](evaluate_formal_async_repeats.py) | 全部五轮生成及引擎关闭后执行正式评估与统计 |

参数、CPU 闸门、时长与提交方法见 [完整运行说明](../README_FORMAL_ASYNC_REPEATS_DICC.zh-CN.md)。

## RQ3 W1 鲁棒性实验

| 工作 | 入口 |
| --- | --- |
| 输入生成与审核 | [prepare_rq3_inputs.py](prepare_rq3_inputs.py)、[rq3_payload_review.py](rq3_payload_review.py) |
| CPU 预检闸门 | [prepare_rq3_cpu.sbatch](prepare_rq3_cpu.sbatch)、[prepare_rq3_formal_cpu.sbatch](prepare_rq3_formal_cpu.sbatch) |
| GPU 冒烟 | [rq3_smoke.py](rq3_smoke.py)、[rq3_clean_reuse_gpu_smoke.py](rq3_clean_reuse_gpu_smoke.py)、[rq3_clean_reuse_gpu_smoke.sbatch](rq3_clean_reuse_gpu_smoke.sbatch) |
| 四策略统计分析 | [analyze_rq3_robustness.py](analyze_rq3_robustness.py)、[analyze_rq3_formal_cpu.sbatch](analyze_rq3_formal_cpu.sbatch) |

详见 [RQ3 鲁棒性说明](../README_RQ3_ROBUSTNESS_DICC.md)。

## 各模型正式来源配置与冒烟验证

| 模型 / 工作 | 入口 |
| --- | --- |
| Qwen3.8 AWQ 统一配置与冒烟 | [prepare_qwen38_awq_unified.py](prepare_qwen38_awq_unified.py)、[prepare_qwen38_v8_formal_source.py](prepare_qwen38_v8_formal_source.py)、[smoke_qwen38_awq_unified.py](smoke_qwen38_awq_unified.py)、[smoke_qwen38_awq_unified.sbatch](smoke_qwen38_awq_unified.sbatch) |
| Gemma-4 正式配置与 FlashInfer 冒烟 | [prepare_gemma_v8_formal_source.py](prepare_gemma_v8_formal_source.py)、[prepare_gemma_v8_smoke.py](prepare_gemma_v8_smoke.py)、[run_gemma_v8_smoke.py](run_gemma_v8_smoke.py)、[smoke_gemma_v8.py](smoke_gemma_v8.py)、[smoke_gemma_v8.sbatch](smoke_gemma_v8.sbatch)、[prepare_gemma_fi071_smoke.py](prepare_gemma_fi071_smoke.py)、[prepare_gemma_fi071_nvcc_smoke.py](prepare_gemma_fi071_nvcc_smoke.py)、[prepare_gemma_fi071_gmu092_smoke.py](prepare_gemma_fi071_gmu092_smoke.py) |
| GPT-OSS 20B 正式配置与冒烟 | [prepare_gptoss_v8_formal_source.py](prepare_gptoss_v8_formal_source.py)、[prepare_gptoss_v8_smoke.py](prepare_gptoss_v8_smoke.py)、[smoke_gptoss_v8.py](smoke_gptoss_v8.py)、[smoke_gptoss_v8.sbatch](smoke_gptoss_v8.sbatch) |
| Muse 30B / Nemotron 35B 正式配置与基准 | [prepare_muse_v8_formal_source.py](prepare_muse_v8_formal_source.py)、[prepare_nemotron_v8_formal_source.py](prepare_nemotron_v8_formal_source.py)、[prepare_nemotron_v8_patched_source.py](prepare_nemotron_v8_patched_source.py)、[bench_nemotron_kernels.py](bench_nemotron_kernels.py)、[bench_nemotron_kernels.sbatch](bench_nemotron_kernels.sbatch)、[bench_nemotron_budget.sbatch](bench_nemotron_budget.sbatch) |
| 通用模型冒烟 | [smoke_model_profile.py](smoke_model_profile.py)、[smoke_model_profile_a100.sbatch](smoke_model_profile_a100.sbatch)、[smoke_unified_model.py](smoke_unified_model.py)、[smoke_unified_models_a100.sbatch](smoke_unified_models_a100.sbatch) |

## 环境、配置与分析工具

| 工作 | 入口 |
| --- | --- |
| 统一环境安装与工具链 | [bootstrap_unified_runtime.sh](bootstrap_unified_runtime.sh)、[prepare_unified_cuda_toolchain.py](prepare_unified_cuda_toolchain.py)、[build_unified_gguf.sbatch](build_unified_gguf.sbatch) |
| 环境、原生库与 SM80 编译检查 | [preflight_unified_runtime.py](preflight_unified_runtime.py)、[preflight_unified_runtime.sbatch](preflight_unified_runtime.sbatch)、[preflight_qwen36_awq.py](preflight_qwen36_awq.py)、[check_unified_native_libraries.py](check_unified_native_libraries.py)、[validate_unified_sm80_compile.py](validate_unified_sm80_compile.py)、[validate_gptoss_fp8_compile.py](validate_gptoss_fp8_compile.py)、[validate_gptoss_a100_attention_compile.py](validate_gptoss_a100_attention_compile.py)、[diagnose_flashinfer_fatbin_sm80.py](diagnose_flashinfer_fatbin_sm80.py)、[probe_flashinfer_gemma_sm80.py](probe_flashinfer_gemma_sm80.py) |
| 模型配置生成与权重下载 | [build_model_profile_config.py](build_model_profile_config.py)、[build_cross_model_config.py](build_cross_model_config.py)、[build_engine_variant_config.py](build_engine_variant_config.py)、[prepare_unified_model_configs.py](prepare_unified_model_configs.py)、[download_qwen38_awq.py](download_qwen38_awq.py) |
| 长度、压缩与前缀检查 | [precheck_unified_context_lengths.py](precheck_unified_context_lengths.py)、[precheck_handle_compression.py](precheck_handle_compression.py)、[check_w1_prefix_tokens.py](check_w1_prefix_tokens.py) |
| 吞吐基准与实验统计分析 | [benchmark_qwen36_awq.py](benchmark_qwen36_awq.py)、[benchmark_qwen36_awq_a100.sbatch](benchmark_qwen36_awq_a100.sbatch)、[analyze_gold100_experiment.py](analyze_gold100_experiment.py)、[analyze_inference_workload.py](analyze_inference_workload.py) |

实验结果目录见 [结果索引](../results/README.zh-CN.md)，整体导航见 [工作区首页](../README.zh-CN.md)。
