# 快速入门 Tensor API MatMul

配合 [01.04 SIMD 矩阵乘](../../01.04_simd_matrix_tensor_api.ipynb) 学习。源码沿用 Ascend C asc-devkit 的 `examples/01_simd_cpp_api/07_tensor_api/matmul_tensor_api` 样例，保留版权声明及 [LICENSE](LICENSE)。

本章使用 `dav-3510`，输入 A 为 512×512、B 为 512×1024，16 核按输出 M/N 两维分块。输入输出为 half，L0C 为 float 累加。生成脚本、二进制读写与验证脚本的形状和类型相互对应。

Notebook 使用这里的构建文件、头文件和数据脚本。按顺序执行课件中的 C++ 单元格，会在 `Sources/01.04/` 生成并编译完整的 `matmul.asc`。

在已加载 CANN 环境的终端中，也可从本目录执行：

```bash
cmake -S . -B build -DCMAKE_ASC_ARCHITECTURES=dav-3510
cmake --build build -j 4
cd build
python3 ../scripts/gen_data.py
# 有 NPU 时运行 ./demo；否则使用配套仿真器：
cannsim record ./demo -s Ascend950 -o sim_out --timeout 120
python3 ../scripts/verify_result.py output/output.bin output/golden.bin
```

检查生成、编译与运行命令均成功后再校验，正确结果输出 `test pass!`。
