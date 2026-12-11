# workflows/scripts 使用说明

本目录下的 `scripts/` 存放算子开发工作流的两个入口脚本，对应 CANNBot Kernel 直调算子开发流程的第一阶段（工程初始化 + 环境检查）。两个脚本按顺序配合使用：先初始化算子工程，再验证开发环境。

## 背景与前置说明

这两个脚本是 **as_strided 算子开发实践教程**的配套工具，服务于教程「Step 1：环境检查与 CANNJudge 模板下载」一节。

建议按以下顺序阅读，再动手运行脚本：

1. **教程主文档**：[`skills/examples/as_strided/docs/TUTORIAL.md`](../skills/examples/as_strided/docs/TUTORIAL.md) —— 完整的算子开发实践教程，其「Step 1：环境检查与 CANNJudge 模板下载」（§1.1 初始化、§1.2 验证环境）演示了这两个脚本的真实用法与预期输出
2. **运行结果样例**：`skills/examples/as_strided/docs/environment.json` —— 一次真实环境检查产出的 JSON 报告，可对照确认自己环境的关键字段（CANN 版本、编译器路径、NPU 可用性、芯片架构等）
3. **后续文档参考**：`skills/examples/as_strided/docs/` 下的 DESIGN.md、PLAN.md、REVIEW.md、WALKTHROUGH.md —— 环境检查通过后，开发流程中每一阶段产出的文档样例

### 在整个开发流程中的位置

```
Step 1  环境准备          ← 本目录两个脚本（init → verify）
Step 2+ 设计 / 开发 / 测试 / 审查（参考 as_strided 教程后续章节）
```

> **重要**：`init_operator_project.sh` 只创建文档与测试目录骨架，**不创建代码目录**。按照教程要求，代码工程模板必须从 CANNJudge 下载（见 TUTORIAL.md §1.3），否则工程结构与评测环境不一致，会导致编译失败。

## init_operator_project.sh — 初始化算子工程

**用途**：为指定算子创建标准目录结构和 README。

**用法**：

```bash
bash workflows/scripts/init_operator_project.sh <operator_name>
# 示例
bash workflows/scripts/init_operator_project.sh softmax_demo
```

**产出**：

```
operators/softmax_demo/
├── docs/           # 设计、计划、环境、审查等文档
├── build/          # 编译输出
├── test/           # 测试数据
└── README.md       # 含目录说明与开发进度清单
```

**说明**：

- 目录已存在时会给出警告；交互模式下询问是否继续，非交互模式（如 Agent 调用）自动继续
- 只创建骨架，不生成任何代码文件

## verify_environment.sh — 开发环境检查

**用途**：对当前环境做全面检查，并把结果保存为机器可读的 JSON 报告 `operators/<operator_name>/docs/environment.json`。

**用法**：

```bash
bash workflows/scripts/verify_environment.sh <operator_name>
# 示例
bash workflows/scripts/verify_environment.sh softmax_demo
```

前提：先运行 `init_operator_project.sh` 完成工程初始化，否则脚本会直接退出并提示。

**检查项**（共 7 项）：

| # | 检查项 | 内容 |
|---|--------|------|
| 1 | 环境变量 | `ASCEND_HOME` 系列变量，支持自动探测与纠正 |
| 2 | CANN 安装 | 安装目录与版本 |
| 3 | 编译器 | bisheng 是否存在、是否可执行 |
| 4 | 头文件 | `kernel_operator.h` |
| 5 | 库文件 | `libregister.so`、`libascendcl.so` 等 |
| 6 | Simulator | 支持的平台列表 |
| 7 | asc-devkit | 目录发现、API 文档、CMake 配置、示例数量 |

**输出**：

- 控制台：彩色逐项输出（✓ / ⚠ / ❌），并统计错误数与警告数
- JSON 报告：所有检查结果写入 `environment.json`，其中 `validation.all_passed` 表示整体是否通过，`error_count` / `warning_count` 为错误与警告计数

**退出码**：

- `0`：全部检查通过（警告不影响退出码）
- `1`：存在错误项。此时 JSON 报告仍然完整生成且可解析，`validation.all_passed` 为 `false`，可根据报告中各字段定位缺失的依赖

## 典型工作流

```bash
# 1. 初始化算子工程
bash workflows/scripts/init_operator_project.sh softmax_demo

# 2. 检查开发环境（通过后再进入设计与开发阶段）
bash workflows/scripts/verify_environment.sh softmax_demo

# 3. 查看 JSON 报告
python3 -m json.tool operators/softmax_demo/docs/environment.json
```
