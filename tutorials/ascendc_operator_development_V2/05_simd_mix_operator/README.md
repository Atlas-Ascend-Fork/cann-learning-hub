# 第 5 章 SIMD 融合算子编程

## 章节概述

本章使用静态 Tensor 实现 MMAD + LeakyReLU 融合算子。先分别运行矩阵乘加和激活算子，再结合流水图分析 Cube 与 Vector 之间的数据搬运和核间同步，验证融合结果并对比执行耗时。最后动手加入残差输入，完成融合算子实践。

## 在线体验

| Notebook | Link | 状态 |
| --- | --- | --- |
| [05.01 章节导读](05.01_chapter_intro.ipynb) | 暂无 | 🚧 开发中 |
| [05.02 基于基础 API 的 CV 融合算子开发](05.02_basic_api_cv_fusion.ipynb) | 暂无 | 🚧 开发中 |
| [05.03 CV 融合算子实践](05.03_cv_fused_operator_practice.ipynb) | 暂无 | 🚧 开发中 |
