# 04.04 全章综合练习（BatchMatmul）参考答案

## 课后实践参考答案

以下给出 `batch_matmul_practice_kernel.h` 中各 TODO 的参考填法（与官方 `batch_matmul_tensor_api` 样例的推荐写法一致）；完整可运行参考实现对应课程工程中的 `batch_matmul_answer_kernel.h`。

### TODO(1)：batch 维多核切分索引

```cpp
uint32_t single_core_b = B / block_num;
uint32_t single_core_res_b = B % block_num;
uint32_t actual_single_core_b = single_core_b + (single_core_res_b > block_index ? 1 : 0);
uint32_t batch_index_start = single_core_b * block_index + min(block_index, single_core_res_b);
uint32_t batch_index_end = actual_single_core_b + batch_index_start;
```

B 个 batch 均分给所有核心，余数 `B % 核数` 逐个分给编号靠前的核（前 `single_core_res_b` 个核多算一个）。编号相邻的核心访问相邻 GM 地址，对 L2Cache 友好。本节规格 B=128、32 核，恰好每核 4 个 batch，余数为 0。

### TODO(2)：GM Tensor 的 3D 布局

```cpp
auto gm_a = make_tensor(make_mem_ptr(a), make_frame_layout<nd_ext_layout_ptn>(B, M, K));
auto gm_b = make_tensor(make_mem_ptr(b), make_frame_layout<nd_ext_layout_ptn>(B, K, N));
auto gm_c = make_tensor(make_mem_ptr(c), make_frame_layout<nd_ext_layout_ptn>(B, M, N));
auto gm_bias = make_tensor(make_mem_ptr(bias), make_frame_layout<nd_ext_layout_ptn>(B, 1, N));
```

batch 维作为 Layout 的第一维，由 Layout 统一管理行列寻址——相比手工做 `x + b_core_idx * M * K` 基址偏移，3D 布局的写法让后续 slice/copy 与单矩阵完全一致，这是官方样例的推荐写法。A/B 均为 ND 存储、不做转置。

### TODO(3)：L1/L0 缓冲 Tensor（脚手架，无需修改）

L1A/L0A 用 `nz_layout_ptn`、L1B 用 `nz_layout_ptn`、L0B 用 `zn_layout_ptn`（Cube 核各级存储的分形格式要求，由 `copy_gm_to_l1`/`copy_l1_to_l0a`/`copy_l1_to_l0b` 搬运时自动完成格式转换）；L0C 为 float 类型（FP32 累加）；Bias 在 L1 与 BiasTable（`__biasbuf__`）均为 `nd_ext_layout_ptn`。各级张量第一维均为 batch 维。

### TODO(4)：GM→L1 批量搬运

```cpp
copy(
    copy_gm_to_l1_atom, l1_a_tensor,
    gm_a.slice(make_coord(l1_batch_index, make_coord(0, 0)), make_shape(l1_batch_size, make_shape(M, K))));
copy(
    copy_gm_to_l1_atom, l1_b_tensor,
    gm_b.slice(make_coord(l1_batch_index, make_coord(0, 0)), make_shape(l1_batch_size, make_shape(K, N))));
copy(
    copy_gm_to_l1_atom, l1_bias_tensor,
    gm_bias.slice(make_coord(l1_batch_index, make_coord(0, 0)), make_shape(l1_batch_size, make_shape(1, N))));
```

3D slice 的 `coord` 第一维是本批 batch 的起始索引（内层 `make_coord(0, 0)` 为矩阵内坐标），`shape` 第一维是本批 batch 数（内层为单个矩阵的行列）。一次 copy 搬入整批 `L1_BATCH_SIZE` 个 batch。

### TODO(5)：L1→L0A/L0B/BiasTable 搬运

```cpp
copy(
    copy_l1_to_l0a_atom, l0_a_tensor,
    l1_a_tensor.slice(make_coord(l0_batch_index, make_coord(0, 0)), make_shape(l0_batch_size, make_shape(M, K))));
copy(
    copy_l1_to_l0b_atom, l0_b_tensor,
    l1_b_tensor.slice(make_coord(l0_batch_index, make_coord(0, 0)), make_shape(l0_batch_size, make_shape(K, N))));
copy(
    copy_l1_to_bt_atom, l0_bias_tensor,
    l1_bias_tensor.slice(make_coord(l0_batch_index, make_coord(0, 0)), make_shape(l0_batch_size, make_shape(1, N))));
```

从 L1 批量张量中按 `l0_batch_index` 切出 L0 批次。Bias 走专用的 `copy_l1_to_biastable` 通路，搬运到 `__biasbuf__` 的 BiasTable 中供 mmad 使用。

### TODO(6)：逐 batch 的 5 参数 mmad

```cpp
for (uint32_t l0c_batch_index = 0; l0c_batch_index < l0_batch_size; l0c_batch_index++) {
    mmad(
        mmad_atom.with(mmad_params{
            static_cast<uint16_t>(M), static_cast<uint16_t>(N), static_cast<uint16_t>(K),
            unit_flag_mode::disable, true}),
        l0_c_tensor.slice(make_coord(l0c_batch_index, make_coord(0, 0)), make_shape(1, make_shape(M, N))),
        l0_a_tensor.slice(make_coord(l0c_batch_index, make_coord(0, 0)), make_shape(1, make_shape(M, K))),
        l0_b_tensor.slice(make_coord(l0c_batch_index, make_coord(0, 0)), make_shape(1, make_shape(K, N))),
        l0_bias_tensor.slice(make_coord(l0c_batch_index, make_coord(0, 0)), make_shape(1, make_shape(1, N))));
}
```

三个要点：一是硬件 mmad 指令不支持 batch 维运算，必须逐 batch 循环；二是第 5 个参数传入 Bias 张量，硬件在矩阵乘的同时随路累加 Bias（C = A × B + Bias）；三是 `init_with_zero = true`——每个 batch 的输出独立计算（单次 mmad 内部完成全部 K 累加），不存在 04.03 中跨 K block 的累加语义。

### TODO(7)：L0C→GM 批量搬出

```cpp
copy(
    copy_l0c_to_gm_atom,
    gm_c.slice(
        make_coord(l1_batch_index + l0_batch_index, make_coord(0, 0)),
        make_shape(l0_batch_size, make_shape(M, N))),
    l0_c_tensor);
```

GM 目标 batch 起点 = L1 批起点 + L0 批内偏移。一次 copy 搬出整批 `L0_BATCH_SIZE` 个结果矩阵，`copy_l0c_to_gm`（Fixpipe）在搬出过程中同时完成 FP32 → half 的类型转换。

### 运行参考实现

```bash
bash run.sh --case=answer
```

当 `verify_result.py` 输出 `test pass!` 时，说明参考实现正确。

## 章节回顾参考答案

1. GM 上的 A/B/C 常用 `nd_ext_layout_ptn`（四维 ND 排布，B 也可按 `dn/dn_ext_layout_ptn` 转置存储）；L1 上的 A/B 与 L0A 使用 `nz_layout_ptn`（内层 Z 形、外层 N 形分形），L0B 使用 `zn_layout_ptn`（内层 N 形、外层 Z 形），L0C 使用 `nz_layout_ptn`。NZ 与 ZN 的区别在于内层分形按行优先还是列优先组织，分别匹配 Cube 单元对 A、B 操作数的要求。Layout 转换不需要手工完成，由 `copy_gm_to_l1`、`copy_l1_to_l0a` / `copy_l1_to_l0b` 等 copy 操作在搬运时自动完成。
2. Operation（如 `copy_gm_to_l1`）决定「从哪里搬到哪里」这一操作类别，Trait（如 `gm_to_l1_trait_default`）决定「用什么搬运配置」，编译期据此选择硬件指令路径。`mmad_atom.with(params)` 绑定的是运行时参数 `mmad_params`（m/n/k、unit_flag、init_with_zero）。`with()` 返回携带参数的新对象，不修改原 Atom。
3. notify 在生产者流水（MTE2）发出 GM→L1 copy 指令后调用，wait 在消费者流水（MTE1）读取 L1 之前调用，保护的是「GM→L1 的数据搬完后才能被 L1→L0 读取」这一依赖。缺少反向事件 `MTE1_MTE2` 时，下一轮 GM→L1 可能在 L1→L0 尚未读完时就覆盖 L1，导致读到错误数据。
4. 单核→多核：让 32 个 Cube Core 同时工作，解决整体并行度，Task Duration 下降一个数量级（04.03 实测 220714 → 7559 μs）；多核→Double Buffer：用两份 L1/L0 输入缓冲让搬运与计算重叠，主要减少 MTE2 的等待（`aic_mte2_time` 6390 → 4618 μs），是端到端加速的主要来源；stepK 大包搬运：减少 GM→L1 指令数，主要降低 MTE2 与 Scalar 开销。提升 Cube Core 整体利用率的是多核切分与 Double Buffer 的组合。
5. stepK=4 时 L1A = 4 × 128 × 64 × 2 B = 64 KB，L1B = 4 × 64 × 256 × 2 B = 128 KB，合计 192 KB；stepK=8 时分别为 128 KB 与 256 KB，合计 384 KB。L1 容量有限，还需为其他数据留出空间，stepK 过大可能超出 L1 容量或迫使缩小 baseM/baseN，需要结合硬件 L1 容量核算。
6. 按 M/N 切分适合单个大矩阵（batch 少、M/N 大）的算子，多个核共享同一 batch 的输入；按 batch 切分适合 batch 多、单 batch 矩阵小的算子，核间无数据依赖、实现简单。batch 数少于核数时，部分核分不到 batch（`batch_index_start == batch_index_end`）而空闲，并行度上限为 batch 数，此时应在 M/N 维同时切分。

## 思考题参考要点

1. 为 L1A/L1B/L1Bias 各准备两份缓冲，并为 L1 增加独立的 `MTE1_MTE2` / `MTE2_MTE1` 事件（如单独的 EVENT_ID）：GM→L1 写入第 `i+1` 批时，L1→L0 仍可读取第 `i` 批。当前单份 L1 缓冲按 `L1_BATCH_SIZE=32` 计：A 32 × 2 KB = 64 KB，B 64 KB，Bias 32 × 64 B = 2 KB，合计约 130 KB；双份约 260 KB，需核算是否超出 L1 容量，必要时减小 `L1_BATCH_SIZE`。
2. `L1_BATCH_SIZE` 限制 L1 中 A/B/Bias 缓冲的大小，`L0_BATCH_SIZE` 限制 L0A/L0B/L0C/BiasTable 的大小。`L0_BATCH_SIZE=8` 时 L0 各缓冲翻倍（受 L0A/L0B/L0C 容量限制），每个 L1 批次的 L1→L0 加载次数与 L0C→GM 搬出次数减半；`L0_BATCH_SIZE=1` 时 L0 占用最小，但加载与搬出指令数等于 batch 数，Scalar 与同步开销上升。
3. `B=130`、核数 32：`single_core_b = 4`，`single_core_res_b = 2`，编号 0、1 的核各处理 5 个 batch，其余核各处理 4 个。相邻核访问相邻 GM 地址，在 L2Cache 中表现为连续的缓存行，更容易命中已缓存的 Cache Line，减少 cache miss。
4. 04.03 中每个输出块沿 K 方向多次 mmad 累加到同一 L0C，仅首轮清零、后续叠加；本练习每个 batch 只做一次 mmad（K 在一次 mmad 内完成）并带 Bias，各 batch 输出彼此独立，因此每次都 `init_with_zero=true`。
