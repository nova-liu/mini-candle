# mini-candle 学习项目 Handoff

最后更新：2026-12-20

## 项目目标

通过从零实现一个简化版 Hugging Face candle，同时学习 Rust 和张量/Transformer 推理框架。

- 不照抄 candle 源码；用自己的设计实现 mini-candle，把 candle 当参考实现。
- 用户正在学 Rust，希望所有命令和代码都自己手敲；助手负责给步骤、讲解和 review，不直接替用户改 `src/`（除非用户明确要求）。
- 讲解用中文，优先讲直觉和例子；用户会随时问 Rust 基础语法问题，可以先暂停主线把这些讲清楚。

## 当前环境与状态

- 工作目录：`/Users/nova/code/nova/rapi`
- Git 分支：`master`
- Rust：`rustc 1.97.1`，Apple M4 / arm64，macOS
- crate：`mini-candle`（library，`src/lib.rs` 当前约 466 行）
- 测试：`cargo test` 当前 **12 个测试全部通过**
- 当前没有第三方依赖，`Cargo.toml` 使用 edition 2024

## 总体规划与进度

### 阶段 0：Rust 基础 + Shape / DType / Device（✅ 已完成）

涉及：struct、enum、impl、derive、trait、借用与所有权、关联函数、方法、闭包、`Option`、`Result`、测试等。用户已经能读写当前项目里的基本 Rust 代码，但仍会追问基础概念。

### 阶段 1：CPU 张量核心（🟡 进行中，基础部分已完成）

已完成：

- `DType`：`F32/F16/U32/I64`，带 `size_in_bytes`
- `Device`：`Cpu/Metal`（目前只是元数据）
- `Shape`：`new/dims/rank/elem_count/strides/broadcast_shape`
- `Layout`：`contiguous/shape/strides/start_offset/index_to_offset`，以及私有的 `broadcast_strides`
- `CpuStorage`：目前只有 `F32(Vec<f32>)`
- `Tensor`：`from_vec/shape/dtype/device/to_vec/get`
- 逐元素运算：`add/mul/sub/div`，通过私有/公开的 `elementwise` 实现
- 标量运算：`add_scalar/mul_scalar`
- 广播：`Shape::broadcast_shape` + `Layout::broadcast_strides` + `elementwise` 中的坐标展开
- 错误类型：`BroadcastMismatch`、`DTypeMismatch`、`DeviceMismatch`
- 图解资料：`docs/shape-explained.png`（生成脚本 `docs/make_shape_infographic.py`）

当前测试（12 个）：

- `shape_basics`
- `dtype_sizes`
- `shape_strides`
- `layout_contiguous`
- `tensor_basics`
- `tensor_get`
- `tensor_add`
- `tensor_mul`
- `tensor_sub_div`
- `tensor_scalar_ops`
- `shape_broadcast`
- `tensor_add_broadcast`

阶段 1 还未完成：

- `reshape` / `transpose` / 非连续视图（同一份 storage 的不同 layout）
- 矩阵乘法 `matmul`（至少 2D 基础版，之后可扩展批量/broadcast 版）
- `sum` / `mean` 等按轴归约
- `softmax` 等常用数值函数
- 更多 dtype 存储（U32、I64 等）；当前只有 F32
- 错误处理与 API 打磨（见下方“已知限制与注意点”）

### 阶段 2：后端抽象（⬜ 未开始）

目标：把 CPU 存储和计算抽成 trait/泛型结构，参考 candle 的 Backend/Storage 设计，为后续换设备或加后端做准备。计划在基础运算和 matmul 跑通后再做，避免一开始就陷入复杂 trait。

### 阶段 3：自动微分（⬜ 未开始）

目标：计算图、`backward()`、add/mul/matmul 等求导、数值梯度校验。需要先补齐矩阵乘法和归约。

### 阶段 4：神经网络层与训练（⬜ 未开始）

目标：`Var`/参数、`Linear`、`LayerNorm`、激活函数、loss、优化器（SGD/AdamW），训练一个小 MLP 或 toy language model，确认 loss 下降。

### 阶段 5：Transformer 推理（⬜ 未开始）

目标：加载 safetensors、tokenizer（BPE）、attention、RoPE、KV cache，跑第一个小模型，对比 candle 或 PyTorch 的输出，做 greedy decoding。

### 阶段 6：性能与贡献（⬜ 未开始）

可选：性能优化、Metal 后端、阅读 candle 的 benchmark/issue，尝试给 candle 提 PR。

> 粗略估算：按“能跑一个小 Transformer”的完整工作量看，目前大约完成 15%–20%；基础数据结构、shape/stride 和逐元素运算已经通了，但还没有 matmul、自动微分和模型。

## 当前代码结构（`src/lib.rs`）

- `DType`：带 `size_in_bytes(&self) -> usize`
- `Device`：`Cpu`、`Metal`
- `Shape(Vec<usize>)`：形状和维度计算
- `Layout { shape, strides, offset }`：数据布局
  - `contiguous(shape)`：行优先连续布局，offset 为 0
  - `index_to_offset(index)`：检查 rank/边界，返回扁平偏移；非法返回 `None`
  - `broadcast_strides(target)`：把输入 stride 对齐到目标形状；缺失前导轴和长度为 1 的广播轴填 0
- `CpuStorage`：`F32(Vec<f32>)`
- `Tensor { storage, layout, dtype, device }`
  - `from_vec(data, shape)`：当前用 `assert_eq!` 校验长度
  - `get(index)`：返回 `Option<f32>`，通过 layout 计算偏移
  - `to_vec()`：当前直接克隆底层 F32 数据（目前所有布局都是连续的）
  - `elementwise(other, op)`：检查 dtype/device，计算广播后的 shape，按输出坐标展开并读取两个输入
  - `add/mul/sub/div`：复用 `elementwise`
  - `add_scalar/mul_scalar`：复用 `map_elements`
- `TensorError`：当前有 `BroadcastMismatch`、`DTypeMismatch`、`DeviceMismatch`

## 已知限制与注意点

1. 只支持 `F32` 存储和 CPU；`Device::Metal` 目前没有对应存储实现。
2. 所有张量都通过 `Layout::contiguous` 创建，尚未支持非连续布局（转置/切片/视图）。
3. `to_vec()` 只是克隆 storage 顺序；以后实现非连续 layout 后，必须改成按逻辑（行优先）顺序读取。
4. `from_vec` 长度不匹配时直接 panic，后续应改成返回 `Result<Tensor, TensorError>`。
5. `elementwise` 当前是 `pub`（最初写成公开的，后续可以按设计决定是否收窄为私有）。
6. `TensorError` 还没有实现 `Display` 和 `std::error::Error`，测试里主要用 `Debug`。
7. 标量运算 `add_scalar/mul_scalar` 目前直接返回 `Tensor`，没有 `Result`。
8. 广播算法按每个输出元素做除法/取模，优先保证易懂；后续可优化为嵌套循环或 stride 迭代。
9. 代码格式比较随用户手敲，尚未强制 `cargo fmt`。

## 下一步建议（从当前状态继续）

### 推荐：先做 `matmul`

实现 `Tensor::matmul(&self, other: &Tensor) -> Result<Tensor, TensorError>`：

- 先只支持 2D 连续 F32：`[m, k] × [k, n] -> [m, n]`
- 校验 dtype、device、rank 和内维 `k` 是否一致；错误类型可新增 `MatmulShapeMismatch` 或复用/新增合适的 `TensorError`
- 按 `i, j` 输出坐标累加 `Σ a[i,t] * b[t,j]`
- 增加 `[2,2]×[2,2]`、`[2,3]×[3,2]` 成功用例和内维不匹配的错误用例
- 跑通 2D 后，再研究批量矩阵乘和 broadcast 版 matmul

### 之后的顺序

1. `reshape` / `transpose`（需要考虑是否复用 storage 做视图；可能需要 `Rc`/共享存储，或先克隆实现再优化）
2. `sum` / `mean`、`softmax`、指数/幂等逐元素函数
3. 阶段 2 后端抽象
4. 阶段 3 自动微分
5. 阶段 4 NN 层与训练
6. 阶段 5 Transformer 推理

## 常用命令

```bash
cd /Users/nova/code/nova/rapi
cargo test
cargo fmt          # 如用户同意，可统一格式
```

## Git 信息

- 分支：`master`
- remote：`origin` 指向 GitHub 的 `nova-liu/rapi`（当前配置了 gh-proxy 地址）
- 工作区需求：用户要求代码自己手敲；助手不要自动修改 `src/`，除非明确被要求。

## 教学方式约定

- 主线每一步只引入 1–2 个新概念，避免一次性堆太多 Rust 语法。
- 先给最小代码和测试，再解释每个新符号/关键字/方法。
- 用户说“看不懂”时，先用具体数字表格或图解释，再回主线。
- 每次完成后运行 `cargo test`，确认测试数量变化。
