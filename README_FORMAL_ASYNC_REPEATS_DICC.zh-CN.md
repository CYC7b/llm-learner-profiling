[English](README_FORMAL_ASYNC_REPEATS_DICC.md) | **简体中文**

# 后续五轮正式 profiling 的统一默认入口

当前调度策略为 `single_engine_async_5x_v3`：每个学生自己的 W1→W2 依赖；跨轮放行阈值为全局并发减一。
模型、权重、seed、prompt、思考/输出预算、提交宽度及全局并发从来源配置保留。
历史日期脚本不用于新五轮实验；所有新五轮实验均通过本入口准备与提交。

## 五轮如何运行

- 只构造一个 `AsyncLLM`，五轮共用权重、编译结果与 CUDA graphs。
- 请求通过 `AsyncLLM.generate()` 独立异步提交和接收。runner 仍在每轮自己的 CPU 线程中组装、校验和保存结果，不并发调用旧的 `LLM.generate()`。
- 轮内按学生推进（runner `schedule="per_sequence"`）：某学生的 W1 达到终态、`canonical.json` 已 fsync 落盘后，立即组装并提交该学生的 W2，不等其他学生。W2 仅使用本轮、同一条件、同一学生的 W1；没有跨轮输出复用。重试、续跑、W1 共享和长度预检与阶段调度相同。
- 本轮尚未终态的 W2（含尚未组装的）降到 `全局并发-1` 以内时放行下一轮 W1（c24 为 23，c32 为 31，c48 为 47，c64 为 63）。每个未完成学生最多占一个请求，因此此时本轮已无法填满并发。全局并发保持来源值，不会按重叠轮数翻倍。
- vLLM 仍按 FCFS 排队：放行后，上一轮剩余学生新组装的 W2 会排在下一轮已提交的 W1 之后。这只改变各轮完成先后，不改变请求内容；各轮墙钟时间会更长、重叠更多。
- 每轮的所有请求使用相同的本轮 `cache_salt`，不同轮的 salt 不同。允许轮内前缀复用，隔离轮间前缀缓存；不调用全局缓存清空接口。
- 使用 `FINAL_ONLY` 接收完整输出和 token 列表，保留原有的推理通道、DTO 编译、失败记录和历史重建处理。
- 引擎发生 OOM 或其他致命错误时整批停止，保留已落盘记录，不通过重新建引擎继续冒充同一配置。
- 五轮全部完成后关闭引擎，生成进程退出，然后才执行 CPU 评估与统计。

解析、输入组装、W1/W2 必需的合同校验和落盘仍在生成期间执行。后移的是 `dynamic-validate` 与 `dynamic-metrics` 的正式评估、统计，而非构造 W2 所需的处理。

该默认 Slurm 入口在同一作业内、生成进程退出后执行 CPU 统计；此时模型进程和 CUDA context 已释放，但 Slurm GPU 配额仍保留到作业退出。若要在统计期间归还 GPU，可先仅执行生成入口并结束 GPU 作业，再在 CPU 环境执行同一个评估入口。不要把引擎退出等同于 Slurm 已归还 GPU。

## 准备与提交

每个实验使用新的 preparation 路径和 run ID：

```bash
python scripts/prepare_formal_async_repeats.py \
  --source-config <模型正式来源配置.json> \
  --output results/pr6_preparation/<新实验名> \
  --run-id <新实验名>

CUDA_VISIBLE_DEVICES="" python scripts/prepare_formal_async_repeats.py \
  --preparation results/pr6_preparation/<新实验名> --preflight
```

准备程序记录输入、prompt、策略、代码及来源配置的路径，并把策略写入 runtime settings。
CPU 预检检查权重/tokenizer 文件存在、统一版本、完整 AsyncEngineArgs、预算、各 mode 的约束与 `cache_salt` 输入接口。
墙钟时长默认沿用来源 `run_plan.json`，没有该文件时为 4 小时，也可通过 `--walltime HH:MM:SS` 指定；提交时显式设置相同的 `--time`。

纯 CPU 预检不启用 SM80 GPU bootstrap。FlashInfer 隔离候选配置需要在预检的 `PYTHONPATH` 中优先加入配置声明的 overlay。真正生成时，launcher 自动按配置选择 GPT-OSS / Gemma 的 scoped bootstrap 或 FlashInfer overlay，清理其他模型的旧环境变量。CPU 评估进程不继承这些 bootstrap。

CPU 预检通过后，授权提交该具体实验时使用：

```bash
export FORMAL_PREPARATION=results/pr6_preparation/<新实验名>
export FORMAL_PROFILING_AUTHORIZATION='<该实验已有授权记录>'
sbatch --time=<run_plan.json中的walltime> scripts/formal_async_repeats.sbatch
```

脚本日志目录须在提交前建立：`mkdir -p results/phase2_dynamic/logs`。

独立生成与 CPU 评估入口分别为：

```bash
python scripts/launch_formal_async_repeats.py --preparation "$FORMAL_PREPARATION"
CUDA_VISIBLE_DEVICES="" python scripts/evaluate_formal_async_repeats.py --preparation "$FORMAL_PREPARATION"
```

## 结果与耗时

输出根目录为 `results/phase2_dynamic/<run_id>/`：

- `repeat_01` 到 `repeat_05`：独立请求、每次尝试、画像、失败记录、completion 和 manifest。
- `eval_repeat_01` 到 `eval_repeat_05`：全部生成完成后才写入的正式评估行和指标。
- `engine.json`、`generation_summary.json`：唯一引擎的真实参数、启动时间、总生成墙钟时间和 shutdown 标记。
- `schedule_events.jsonl`：每轮计划 W2 数（`round_planned`）、请求提交/完成、每轮 cache salt、下一轮放行点及当时的未完成 W2 数。
- `timing_repeat_*.json`：各轮时间、实际生成次数、输出 token 数和成功/失败状态。

重叠后各轮墙钟时间不能相加作为五轮总时间。`request_seconds_sum` 是并发请求的延迟之和，含等待，不能解释为引擎独占生成耗时。比较总耗时应使用唯一引擎的启动时间与 `generation_wall_seconds`，另列 CPU 统计耗时。

## 验证范围与参考配置

测试使用真实 runner 和两周输入、可控异步输出，验证按学生 W1→W2 推进、本轮画像继承、跨轮盐隔离、拖尾期间提前放行下一轮、并发上限、崩溃续跑与致命错误停止；另验证新配置保留原模型/任务参数及评估不能提前启动。

主模型正式五轮参考准备目录：`results/pr6_preparation/qwen36_stage2_v8_restore_c32_async_5x_20261011/`（并发 32、seed `20261004`、思考预算 `16384`、输出上限 `49152`）。

后续默认入口规则固定在 [configs/formal_repeats_policy.json](configs/formal_repeats_policy.json)，确保新五轮实验统一采用单引擎异步调度。
