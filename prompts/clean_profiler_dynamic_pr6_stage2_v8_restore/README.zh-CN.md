[English](README.md) | **简体中文**

# Stage 2 Dynamic Learner Profiler Prompt Bank

独立五条件 Stage 2 系统提示词组（由 `index.json` 按 `update_mode` 路由：`initial`、`state_inheritance`、`history_reconstruction`、`raw_history_rebuild`、`stateless`）：

- **两阶段职责边界**：Stage 1 由确定性规则脚本计算合法等级区间、锁定条件与候选薄弱点（协议 `stage1_results_v4_low_floor`）；Stage 2 由模型结合窗口内定性证据输出最终评定与证据引用。
- **文本参与度边界**：切题的课程参与默认保持 Stage 1 唯一基线；语言练习类下调仅适用于问候、道歉、闲聊及与课程无关的泛化练习句，提及本课程概念的口号、标语、纪念性短句与关键词笔记属于浅层但切题的课程参与。
- **结构化输出约束**：配合 `learner_profile_v4_handles_v2`（DTO v2）请求级解码语法与 `exercise_table_v1` 习题表无损紧凑编码使用。
