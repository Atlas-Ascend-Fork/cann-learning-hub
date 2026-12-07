# 第4章 SIMD Cube（矩阵）算子编程

用 MatMul 建立 GM、L1、L0 数据通路，结合 Tensor、Layout、copy 和矩阵乘加讲解分块，沿单核 → 多核 → Double Buffer → 大包搬运优化，再以 BatchMatmul 练习 batch 维分核。

[章节导读](04.01_chapter_intro.ipynb)

## 课节

- [基于 Tensor 的 C++ SIMD 编程](04.02_simd_c++_programming_base_on_tensor.ipynb)
- [Tensor API 矩阵算子优化实践](04.03_tensor_api_matmul.ipynb)

## 全章综合练习

[第4章 SIMD Cube（矩阵）算子编程：全章综合练习](04.04_comprehensive_exercise.ipynb)

完成全章综合练习后，进阶的 Cube 优化案例见：[第8章 SIMD 最佳实践](../08_simd_best_practices/08.01_chapter_intro.ipynb)。 

本目录包含本章 Notebook 使用的配图、源码和参考答案。
