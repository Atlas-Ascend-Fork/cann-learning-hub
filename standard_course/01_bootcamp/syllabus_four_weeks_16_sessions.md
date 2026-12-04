# 《CANN 算子开发四周课（16 次）》课程大纲

---

## 一、课程基本信息

| 项目 | 内容 |
|------|------|
| **课程名称** | CANN 算子开发四周课（16 次）：大模型推理 + Ascend C 算子编程 + 极致性能优化 |
| **课程类型** | 短期培训课（高校选修 / 企业培训 / 竞赛集训） |
| **学时安排** | **4 周 × 2 次 × 2 学时 = 16 学时**（每周第一次理论、第二次实践，理论 : 实践 = 1 : 1） |
| **授课对象** | 有一定编程基础、希望快速入门 CANN 大模型推理与 Ascend C 算子开发的工程师或高校学生 |
| **先修要求** | Python / C/C++ 基础；了解 Makefile / GIT 操作等 |
| **配套讲义** | 复用 [01_bootcamp](./) 四周营 17 份 PPT 中对应讲次（详见第四章教材列） |
| **实践平台** | CANNLab 云端环境 ＋ cann-learning-hub（教程型跟练 Notebook）＋ CANNJudge（判题型自动评测） |
| **结业标准** | 独立完成 `add_rms_norm` 算子开发：第一部分功能跑通（CANNJudge 判题通过，[判题入口](https://cannjudge.cn/public/vector/addrmsnormqwen3)），第二部分接入网络持续性能优化 |

---

## 二、课程目标与课程内容规划

### 2.1 三维目标

| 目标维度 | 达成要求 |
|---------|---------|
| **知识目标** | ① 掌握基于 CANN 的大模型部署与推理全链路；② 掌握推理优化手段（量化 / 融合 / 图模式 / KV Cache / Profiling）；③ 系统掌握 Ascend C SIMD 编程模型与矢量算子开发；④ 掌握功能 / 性能调试方法与最佳实践；⑤ 掌握算子从功能实现到极致性能优化的完整方法论 |
| **能力目标** | ① 独立完成大模型部署推理与优化验证；② 独立开发矢量算子并通过 CANNJudge 判题；③ 借鉴案例方法逐步优化算子性能并产出优化数据报告；④ 完成 `add_rms_norm` 开发 → 网络集成 → 持续优化的完整闭环 |
| **素养目标** | 建立「部署推理 → 算子实现 → 性能优化 → 网络集成」的全栈工程思维，培养「测量 → 分析 → 优化 → 验证」的性能闭环习惯 |

### 2.2 课程内容规划

| 周次 | 模块 | 核心内容 | 关键产出 |
|------|------|---------|---------|
| W1 | 大模型部署推理 | 基于 CANN 部署推理大模型 + 推理优化与最佳实践 | Qwen3 推理跑通 + 优化验证报告 |
| W2 | 推理优化深入 + 算子编程入门 | 推理优化实践 + 异构计算与 Ascend C SIMD 编程模型 | Add 算子入门 + 编程模型掌握 |
| W3 | 矢量算子编程 + 极致性能 | 矢量算子（Softmax）编程 + 逐步实现极致性能 | Softmax 算子独立实现 + 优化数据报告 |
| W4 | 结业项目 | `add_rms_norm` 算子开发：功能跑通 + 网络集成持续优化 | 结业大作业 |

---

## 三、前置内容

| 类别 | 要求 |
|------|------|
| 编程基础 | Python / C / C++ 较熟练（指针与内存管理、结构体、模板基础） |
| 系统操作 | Linux 命令行（目录 / 文件 / 环境变量）；Makefile / CMake 基本规则；GIT 基本操作 |
| 领域建议 | 课前预习 [cann_basics](../../quick_start/cann_basics/)（NPU 架构与 CANN 软件栈，约 30 分钟）；了解 PyTorch 张量操作与模型 forward 流程 |
| 环境 | CANNLab 云端环境（推荐）；或本地已部署 CANN ≥ 9.0.0 的昇腾开发环境 |

---

## 四、教学安排与理论讲义（PPT）（4 周 × 2 次，每次 2 学时）

### 第 1 周：基于 CANN 如何部署和推理大模型（理论 + 实践）

| 时段 | 讲次 | 主题 | 内容要点 | 教材 PPT |
|------|------|------|---------|---------|
| **第 1 次课**<br>（理论 2h） | 第 1 讲 | 基于 CANN 如何部署和推理大模型（理论） | 昇腾 AI 产业生态与 CANN 架构基础；CANN 推理工具链概述；ATC 模型转换；Qwen3-1.7B 基线推理流程；部署关键参数与环境配置 | 2h, [04_llm_deployment](./two_weeks_course/04_llm_deployment_and_inference_with_cann_2h.pptx) |
| **第 2 次课**<br>（实践 2h） | 第 2 讲 | 基于 CANN 如何部署和推理大模型（实践） | 环境验证 → Qwen3-1.7B 部署跑通 → 基线推理 → 推理结果验证 → 判题（CANNJudge） | 2h, 共用第 1 讲 PPT |

### 第 2 周：基于 CANN 的大模型推理优化与最佳实践（理论 + 实践）

| 时段 | 讲次 | 主题 | 内容要点 | 教材 PPT |
|------|------|------|---------|---------|
| **第 3 次课**<br>（理论 2h） | 第 3 讲 | 基于 CANN 的大模型推理优化与最佳实践（理论） | 推理性能评价指标（TTFT / TPOT / TPS）；主要优化路线（融合算子 / 图模式 / KV Cache / 量化 / 多卡并行）；Profiling 定位瓶颈方法；最佳实践案例 | 2h, [05_llm_inference_optimization](./two_weeks_course/05_llm_training_and_inference_optimization_overview_with_cann_2h.pptx) |
| **第 4 次课**<br>（实践 2h） | 第 4 讲 | 基于 CANN 的大模型推理优化与最佳实践（实践） | Profiling 数据采集 → 瓶颈定位 → 优化手段逐一验证（融合 / 图模式 / KV Cache / 量化）→ 性能对比报告 → 判题 | 2h, 共用第 3 讲 PPT |

### 第 3 周：异构计算与 Ascend C 算子编程导论 + SIMD 编程模型（理论 + 实践）

| 时段 | 讲次 | 主题 | 内容要点 | 教材 PPT |
|------|------|------|---------|---------|
| **第 5 次课**<br>（理论 2h） | 第 5 讲 | 异构计算与 Ascend C 算子编程导论 ＋ Ascend C(A2/A3) SIMD 编程模型介绍（理论） | Host / Device 异构架构与 NPU 硬件概览；SPMD 编程模型与核函数定义；`__global__` / `__vector__` 执行限定符；多级内存层级（GM / UB / L1 / L0）；同步机制（SetFlag / WaitFlag / SyncAll）；`<<<>>>` 核函数启动与 Stream | 2h, [01_异构导论](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/01_a2a3_heterogeneous_computing_and_ascend_c_operator_programming_introduction.pptx) ＋ [02_SIMD 编程模型](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/02_a2a3_ascend_c_simd_programming_model.pptx) |
| **第 6 次课**<br>（实践 2h） | 第 6 讲 | Ascend C 算子编程入门实践 | Add 矢量算子跟练跑通（Hello World）→ 代码结构解读（Host 侧 / Device 侧 / Tiling）→ 编译执行与结果验证 → 判题 | 2h, 共用第 5 讲 PPT |

### 第 4 周：矢量算子 Softmax 如何逐步实现极致性能（理论 + 实践）

| 时段 | 讲次 | 主题 | 内容要点 | 教材 PPT |
|------|------|------|---------|---------|
| **第 7 次课**<br>（理论 2h） | 第 7 讲 | 矢量算子 Softmax 如何逐步实现极致性能（理论） | Softmax 基础实现与瓶颈分析；优化路径案例剖析（多核并行 / TilingKey 分支 / Double Buffering / 流水重叠 / UB 复用 / OnlineSoftmax）；短 / 中 / 长行三种场景的性能差异分析；profiling 数据驱动的迭代方法论 | 2h, [a2a3_softmax_membase_optimization](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/a2a3_softmax_membase_optimization_2h.pptx) |
| **第 8 次课**<br>（实践 2h） | 第 8 讲 | Softmax 极致性能优化实践 | Softmax 基线实现 → 逐版本优化（V00→V06）→ 短 / 中 / 长行性能对比 → profiling 剖析 → CANNJudge 判题（[SoftmaxRowFP32](https://cannjudge.cn/public/vector/softmaxrowfp32)）→ **结业作业布置**：`add_rms_norm` 算子开发 | 2h, 共用第 7 讲 PPT ＋ [cann-samples Softmax 样例](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/softmax_membase_story) |

> **关键节点：** 第 8 次课结束时布置课后作业 `add_rms_norm`（详见第六章），学生课后独立完成。

---

## 五、每次课的实践内容

> 每次实践课与理论课配对，由 [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/) 跟练 Notebook 与 CANNJudge 承载。

| 讲次 | 实践主题 | 实践内容 | 实践路径 |
|------|---------|---------|---------|
| 第 2 讲 | 大模型基线推理 | 环境验证 → Qwen3-1.7B 部署 → 基线推理 → 结果验证 → 判题 | `tutorials/llm_inference/qwen3_1.7B` |
| 第 4 讲 | 推理优化实践 | Profiling 采集 → 瓶颈定位 → 融合 / 图模式 / KV Cache / 量化逐一验证 → 性能对比报告 → 判题 | `tutorials/llm_inference/qwen3_1.7B` |
| 第 6 讲 | Ascend C 编程入门 | Add 算子跟练 → 代码结构解读 → 编译执行 → 判题 | `tutorials/ascendc_operator_development_light/01_basic_overview` ＋ `02_simd_basics_and_vector_operator` |
| 第 8 讲 | Softmax 极致性能 | 基线实现 → 逐版本优化（V00→V06）→ 性能对比 → 判题 + 结业作业布置 | [cann-samples Softmax 样例](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/softmax_membase_story) ＋ [SoftmaxRowFP32 判题](https://cannjudge.cn/public/vector/softmaxrowfp32) |

---

## 六、课后作业（结业大作业）

> **课后作业 `add_rms_norm` 分为两部分**：第一部分功能跑通（CANNJudge 判题通过，[判题入口](https://cannjudge.cn/public/vector/addrmsnormqwen3)），第二部分接入网络持续性能优化。作业在第 8 次课（第 4 周）布置，学生课后完成。

| 部分 | 内容 | 考核点 |
|------|------|--------|
| **第一部分 · 功能跑通** | 开发矢量算子 `add_rms_norm`（只需支持 QWen3-1.7B 场景），实现正确功能 | CANNJudge 判题通过（正确性）→ [AddRmsNorm 判题入口](https://cannjudge.cn/public/vector/addrmsnormqwen3) |
| **第二部分 · 接入网络持续优化** | 将 `add_rms_norm` 算子接入 PyTorch QWen3-1.7B 模型，替换原有实现，持续优化推理性能 | 整网端到端跑通 + 推理结果正确 + 性能提升数据 + 优化路径剖析（profiling 证据 + 改动说明） |

---

## 七、学习建议

- **W1「建立系统视角」**：第 1~2 次课的关键是跑通 Qwen3 推理全链路——先看清"大模型在 NPU 上怎么跑起来"，后续优化才有靶心；
- **W2「知其所以然」**：第 3~4 次课的优化手段（融合 / 图模式 / KV Cache / 量化）不要求全部精通，但要理解各自解决什么瓶颈——Profiling 数据是唯一裁判；
- **W3「从推理到算子」**：第 5~6 次课从"用算子"转向"写算子"——编程模型（核函数 / 内存 / 同步）是后续一切的基础，Add 算子虽简单但务必吃透每一行代码；
- **W4「从功能到极致」**：第 7~8 次课的 Softmax 优化案例是本课程的高潮——不要只看懂，要亲手复现每一步优化并记录 profiling 数据；
- **课后作业要"两条腿走路"**：第一部分功能跑通是入门门槛，第二部分接入网络持续优化才是真正能力——前者靠编程模型掌握，后者靠优化方法论迁移；
- **性能闭环习惯**：每次优化前先测量、优化后验证、数据说话——「测量 → 分析 → 优化 → 验证」的闭环习惯比任何单点技巧都重要。

---

## 八、进一步学习参考

| 资源 | 链接 | 用途 |
|------|------|------|
| Ascend C API 实现与样例 | <https://gitcode.com/cann/asc-devkit> | API 源码与算子参考实现 |
| Ascend C 编程指南 | <https://asc.gitcode.com> | 编程模型、API 用法与最佳实践 |
| CANN 算子样例仓库 | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | 各领域算子实现样例（含 Softmax / Matmul+LeakyReLU 极致性能案例） |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | 全栈教程与 Notebook 练习（实践作业载体） |
| CANNJudge | <https://cannjudge.cn> | 在线判题与竞赛平台 |
| 教材《Ascend C 异构并行程序设计》 | <https://gitcode.com/HIT1920/AscendCBook> | 异构并行程序设计教材 |
| Softmax 极致性能练习仓 | <https://gitcode.com/xujiachen8/softmax-demo-dav2201-practise> | 第 8 讲配套全版本练习 |
