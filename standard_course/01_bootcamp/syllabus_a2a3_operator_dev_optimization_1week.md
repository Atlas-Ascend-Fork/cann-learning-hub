# 《Ascend C A2/A3 算子开发与优化》专题培训课程大纲

---

## 一、课程基本信息

| 项目 | 内容 |
|------|------|
| **课程名称** | Ascend C A2/A3 算子开发与优化（一周专题培训） |
| **课程类型** | 专题类培训（高校暑期学校 / 算子校园赛赛前集训 / 企业脱产培训） |
| **学时安排** | **5 个工作日 × 上下午各 3h ≈ 30h**（前 5 天每天上午理论 + 下午实践，每次 3h）＋ 第 6~7 天算子校园赛与交流 |
| **授课对象** | 有 C/C++ 基础、希望系统掌握 Ascend C (A2/A3) 矢量 / 矩阵算子开发与极致性能优化的工程师或高校学生 |
| **先修要求** | C/C++ 较熟练（指针与内存管理）；Linux 命令行基本操作；了解 Makefile / GIT |
| **配套讲义** | 复用 [01_ascendc/a2a3](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/) 6 份教学 PPT ＋ 3 份极致性能案例 PPT（含 2 份优化实战样例），详见第四章教材列 |
| **实践平台** | CANNLab 云端环境 ＋ cann-learning-hub（跟练 Notebook）＋ CANNJudge（判题型自动评测） |
| **结业标准** | 第 6~7 天算子校园赛中提交至少一个可运行的优化算子并通过判题 |

---

## 二、课程目标与课程内容规划

### 2.1 三维目标

| 目标维度 | 达成要求 |
|---------|---------|
| **知识目标** | ① 掌握昇腾异构计算模型与 Ascend C SIMD 编程体系；② 掌握矢量（Memory）与矩阵（Cube）算子的编程模型、数据搬运与 Tiling 设计；③ 掌握功能 / 性能调试工具链（msprof / Profile / 仿真）与最佳实践；④ 掌握算子极致性能优化的完整方法论 |
| **能力目标** | ① 独立开发矢量（Add / Softmax）与矩阵（Matmul）算子并通过 CANNJudge 判题；② 运用 Profiling 工具定位性能瓶颈并产出优化数据报告；③ 借鉴极致性能案例方法逐步优化算子到高利用率 |
| **素养目标** | 建立「测量 → 分析 → 优化 → 验证」的性能闭环习惯，具备算子校园赛参赛能力与团队协作意识 |

### 2.2 课程内容规划

| 天次 | 模块 | 核心内容 | 关键产出 |
|------|------|---------|---------|
| D1 | 编程模型入门 | 异构计算 + SIMD 编程模型 + Memory 矢量算子编程 | Add 算子跑通 |
| D2 | 矩阵算子 | 矩阵算子编程模型 + Matmul 编程实践 | Matmul 算子判题通过 |
| D3 | 调试调优与最佳实践 | 功能 / 性能调试工具链 + 最佳实践案例 | Profiling 报告 |
| D4 | 矢量极致性能 | Softmax 逐步极致优化（案例 + 实战） | Softmax 优化数据报告 |
| D5 | 矩阵极致性能 | Matmul 逐步极致优化（案例 + 实战） | Matmul 优化数据报告 |
| D6~D7 | 算子校园赛 | 赛题开发 → 判题 → 答辩交流 | 参赛作品 |

---

## 三、前置内容

| 类别 | 要求 |
|------|------|
| 编程基础 | C/C++ 较熟练（指针、结构体、模板基础） |
| 系统操作 | Linux 命令行、Makefile / CMake 基本规则、GIT 基本操作 |
| 课前建议 | 预习 [quick_start/cann_basics](../../quick_start/cann_basics/)（NPU 架构与 CANN 软件栈，约 30 分钟） |
| 环境 | CANNLab 云端环境（推荐）；或本地 Atlas A2/A3 系列 + CANN ≥ 9.0.0 |

---

## 四、教学安排与理论讲义（PPT）（5 天 × 上午理论 + 下午实践）

### 第 1 天（D1）：编程模型入门 + 矢量算子

| 时段 | 讲次 | 主题 | 内容要点 | 教材 PPT |
|------|------|------|---------|---------|
| **D1 上午**<br>第 1 讲 | 1a | 异构计算与 Ascend C 算子编程导论（理论 + 实践） | 昇腾生态与 NPU 硬件概览；Host / Device 异构架构；SPMD 编程模型与核函数定义（`__global__` / `__vector__`）；多级内存层级（GM / UB / L1 / L0）；同步机制（SetFlag / WaitFlag / SyncAll）；`<<<>>>` 核函数启动与 Stream；**Add 算子跟练**（理论讲完后现场跑通） | 3h, [01_异构导论](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/01_a2a3_heterogeneous_computing_and_ascend_c_operator_programming_introduction.pptx) |
| | 1b | Ascend C(A2/A3) SIMD 编程模型介绍（理论 + 实践） | 核函数定义与执行限定符；TPipe / TQue 内存管理；DataCopy 数据搬运接口；Repeat / Mask 矢量计算接口；算子编译流程与 Stream 调度；**Add 算子变体改造**（支持任意 data_len） | 3h, [02_SIMD 编程模型](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/02_a2a3_ascend_c_simd_programming_model.pptx) |
| **D1 下午**<br>第 2 讲 | 2 | Ascend C(A2/A3) Memory 矢量算子编程模型（理论 + 实践） | Memory 矢量数据流（GM→UB→矢量计算→UB→GM）；矢量计算接口（Add / Exp / Max / Sum 等 11 大类）；掩码矢量计算（Mask 寄存器）；循环迭代与 Repeat Time 配置；Tiling 设计与分块传输；**Softmax 算子实现剖析与跟练** | 3h, [03_Memory 矢量算子](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/03_a2a3_ascend_c_simd_memory_vector_operator_programming.pptx) |

### 第 2 天（D2）：矩阵算子

| 时段 | 讲次 | 主题 | 内容要点 | 教材 PPT |
|------|------|------|---------|---------|
| **D2 上午**<br>第 3 讲 | 3 | Ascend C(A2/A3) 矩阵算子编程模型（理论） | Cube 单元与 Mmad 指令；矩阵分形布局（Nd/Nz/Zz/Zn）；高阶 Matmul API 调用流程；Tiling 分块与 L1 缓冲；Matmul 高阶 API 完整示例 | 3h, [04_矩阵算子](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/04_a2a3_ascend_c_simd_matrix_operator_programming.pptx) |
| **D2 下午**<br>第 4 讲 | 4 | 矩阵算子（Matmul）编程实践 | Matmul 高阶 API 跟练 → 独立实现 → 泛化 shape 支持 → CANNJudge 判题 | 3h, 共用第 3 讲 PPT |

### 第 3 天（D3）：调试调优与最佳实践

| 时段 | 讲次 | 主题 | 内容要点 | 教材 PPT |
|------|------|------|---------|---------|
| **D3 上午**<br>第 5 讲 | 5 | Ascend C 调试与调优、最佳实践（理论） | CPU 仿真调试（无板环境）；NPU 板上调试；msprof 性能剖析工具（算子级 Cycle / 带宽 / 利用率采集）；Profile 使用方法与仿真性能统计；常见问题定位（精度 / 段错误 / 死锁）；UB Bank 冲突案例剖析；数据搬运 DataCopy 最佳实践案例 | 3h, [06_调试调优与最佳实践](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/06_a2a3_ascend_c_operator_debugging_tuning_and_best_practices.pptx) |
| **D3 下午**<br>第 6 讲 | 6 | Ascend C 调试与调优、最佳实践（实践） | 精度调试实战（仿真对比）；msprof 采集与解读 Softmax / Matmul 算子的性能数据；瓶颈定位（带宽型 / 算力型 / 同步型）；Bank 冲突检测与消除练习 | 3h, 共用第 5 讲 PPT |

### 第 4 天（D4）：矢量算子极致性能

| 时段 | 讲次 | 主题 | 内容要点 | 教材 PPT |
|------|------|------|---------|---------|
| **D4 上午**<br>第 7 讲 | 7 | 案例分析与实践：矢量算子 Softmax 如何逐步实现极致性能（理论） | 基线实现（单核 / 单缓冲）→ 瓶颈分析；优化路径 V00→V06 逐版本剖析：多核并行 → TilingKey 分支 → Double Buffering → 流水重叠 → UB 复用 → OnlineSoftmax；短 / 中 / 长行三种 shape 的性能差异分析；profiling 数据驱动的迭代方法论 | 3h, [Softmax 极致性能案例](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/a2a3_softmax_membase_optimization_2h.pptx) |
| **D4 下午**<br>第 8 讲 | 8 | 案例分析与实践：矢量算子 Softmax 如何逐步实现极致性能（实践） | Softmax 基线复现 → V00→V06 逐版本实现与验证 → 短 / 中 / 长行性能对比 → CANNJudge 判题（[SoftmaxRowFP32](https://cannjudge.cn/public/vector/softmaxrowfp32)）→ 提交优化数据报告 | 3h, 共用第 7 讲 PPT ＋ [全版本练习仓](https://gitcode.com/xujiachen8/softmax-demo-dav2201-practise) |

### 第 5 天（D5）：矩阵算子极致性能

| 时段 | 讲次 | 主题 | 内容要点 | 教材 PPT |
|------|------|------|---------|---------|
| **D5 上午**<br>第 9 讲 | 9 | 案例分析与实践：Matmul 算子如何逐步实现极致性能（理论） | 基线实现（高阶 API）→ 瓶颈分析；优化路径逐版本剖析：Cube 多核切分 → 蛇形窗口喂数 → 错位分核 → 低阶 API 流水编排 → L1 四级缓冲 → shape 泛化；L1 Bank 冲突规避；GEMM 算力利用率分析 | 3h, [Matmul 极致性能案例](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/a2a3_matmul_optimization.pptx) |
| **D5 下午**<br>第 10 讲 | 10 | 案例分析与实践：Matmul 算子如何逐步实现极致性能（实践） | Matmul 基线复现 → 逐版本优化实现与验证 → CANNJudge 判题（[Matmul](https://cannjudge.cn/public/cube/matmul)、[QuantBatchMatmulV3PerToken](https://cannjudge.cn/public/cube/quantbatchmatmulv3pertoken)、[Mul](https://cannjudge.cn/public/vector/mul)）→ 提交优化数据报告 | 3h, [Matmul 极致性能案例 PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/a2a3_matmul_optimization.pptx) ＋ [官方样例](https://gitcode.com/cann/asc-devkit) `01_simd_cpp_api/05_best_practices/01_matrix_compute/matmul_basic_api_high_performance` |

### 第 6~7 天（D6~D7）：算子校园赛与交流

| 时段 | 主题 | 内容 |
|------|------|------|
| **D6 全天** | 算子校园赛 · 开发冲刺 | 学生从 CANNJudge 题库选题（矢量 / 矩阵 / 融合类），独立或组队开发优化算子；导师现场答疑；CANNJudge 实时判题排名 |
| **D7 全天** | 算子校园赛 · 答辩交流 | 参赛选手展示优化路径与性能数据（含 profiling 证据）；评选颁奖；优秀作品推荐提交社区 PR / 参加更高级别算子竞赛 |

---

## 五、每次课的实践内容

| 讲次 | 实践主题 | 实践内容 | 实践路径 |
|------|---------|---------|---------|
| 第 1 讲 | Add 算子快速入门 | Add 算子跟练跑通 + 泛化 data_len | `tutorials/ascendc_operator_development_light/01_basic_overview` |
| 第 2 讲 | 矢量算子编程 | Softmax 实现剖析 → 跟练 → 判题 | `tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator` |
| 第 4 讲 | 矩阵算子编程 | Matmul 跟练 → GEMM 独立实现 → 判题 | `tutorials/ascendc_operator_development_light/03_simd_cube_operator` |
| 第 6 讲 | 调试调优实战 | msprof 采集 → 瓶颈定位 → Bank 冲突消除 | `tutorials/ascendc_operator_development_light/05_debug_and_profile` |
| 第 8 讲 | Softmax 极致性能 | V00→V06 逐版本优化 → 性能对比报告 → 判题 | [全版本练习仓](https://gitcode.com/xujiachen8/softmax-demo-dav2201-practise) ＋ [SoftmaxRowFP32 判题](https://cannjudge.cn/public/vector/softmaxrowfp32) |
| 第 10 讲 | Matmul 极致性能 | 逐版本优化 → 判题 → 优化数据报告 | [cann-samples 官方样例](https://gitcode.com/cann/asc-devkit) `05_best_practices` ＋ [Matmul 极致性能案例 PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/a2a3_matmul_optimization.pptx) ＋ CANNJudge 判题：[Matmul](https://cannjudge.cn/public/cube/matmul) / [QuantBatchMatmulV3PerToken](https://cannjudge.cn/public/cube/quantbatchmatmulv3pertoken) / [Mul](https://cannjudge.cn/public/vector/mul) |

---

## 六、学习建议

- **D1「打地基」**：编程模型（核函数 / 内存 / 同步）是后续一切的基础，Add 算子虽简单但务必吃透每一行代码；
- **D2「从矢量到矩阵」**：矩阵算子的 Tiling 分块思想与分形布局（Nd/Nz）是新增的核心概念，理论听懂后下午实践立即动手验证；
- **D3「工具先行」**：msprof / Profile / 仿真是性能优化的前提，D3 的调试调优课为 D4~D5 的极致性能实战提供方法论支撑；
- **D4~D5「从功能到极致」**：两个极致性能日是课程高潮——Softmax 侧重矢量优化（多核 / Double Buffering / UB 复用），Matmul 侧重矩阵优化（Cube 多核 / L1 缓冲 / 流水），不要只看懂，要亲手复现每一步优化并记录 profiling 数据；
- **D6~D7「学以致用」**：算子校园赛将 5 天所学集中检验——选题时优先选自己已掌握的算子类型（矢量 / 矩阵），利用 CANNJudge 实时判题反复迭代；
- **性能闭环习惯**：优化前先测量、优化后必验证、数据说话——「测量 → 分析 → 优化 → 验证」的闭环是贯穿全课程的核心素养。

---

## 七、进一步学习参考

| 资源 | 链接 | 用途 |
|------|------|------|
| Ascend C API 实现与样例 | <https://gitcode.com/cann/asc-devkit> | API 源码、使用示例与算子参考实现 |
| Ascend C 编程指南 | <https://asc.gitcode.com> | 编程模型、API 用法与最佳实践 |
| CANN 算子样例仓库 | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | 各领域算子实现样例（含 Softmax / Matmul 极致性能官方样例） |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | 全栈教程与 Notebook 练习（本课程实践作业载体） |
| CANNJudge | <https://cannjudge.cn> | 在线判题与算子竞赛平台 |
| 教材《Ascend C 异构并行程序设计》 | <https://gitcode.com/HIT1920/AscendCBook> | 异构并行程序设计教材 |
| Softmax 极致性能练习仓 | <https://gitcode.com/xujiachen8/softmax-demo-dav2201-practise> | 第 8 讲配套全版本练习 |
| cann-samples Matmul+LeakyReLU 融合样例 | <https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/matmul_leakyrelu_fusion_story> | 后续融合算子进阶学习 |
