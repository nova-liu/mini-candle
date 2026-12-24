# mini-candle learning project: Handoff

Last updated: 2026-12-24

## Goal

Learn Rust and the internals of a tensor / Transformer inference framework by building a simplified version of Hugging Face candle from scratch.

- Do not copy candle's source. Use our own design and treat candle as a reference implementation.
- The user is learning Rust and types all commands and code by hand. The assistant explains, gives steps, writes tests and reviews. The assistant does **not** edit `src/` on its own unless the user explicitly asks (adding tests is allowed).
- **Language: teach in Chinese; keep repository docs, code comments, and animations in English.** Prefer intuition and concrete examples. The user may ask basic Rust questions at any time; pause the main line and answer them first.

## Overall plan and progress

### Stage 0: Rust basics + Shape / DType / Device (done)

Covered: struct, enum, impl, derive, traits, borrowing and ownership, associated functions, methods, closures, `Option`, `Result`, tests.

### Stage 1: CPU tensor core (in progress, about 80% done)

Done:

- `DType`: `F32/F16/U32/I64`, with `size_in_bytes`
- `Device`: `Cpu/Metal` (metadata only for now)
- `Shape`: `new/dims/rank/elem_count/strides/unravel_index/broadcast_shape`
- `Layout`: `contiguous/shape/strides/start_offset/is_contiguous/index_to_offset/transpose`, plus the private `broadcast_strides`
- `CpuStorage`: only `F32(Vec<f32>)` for now
- `Tensor { storage: Rc<CpuStorage>, layout, dtype, device }`: views share storage through `Rc`
  - `from_vec / shape / dtype / device / to_vec / get`
  - `to_vec` reads in **logical row-major order** using the real strides (works on non-contiguous views)
  - Elementwise ops `add/mul/sub/div` built on `elementwise` (with broadcasting); scalar ops `add_scalar/mul_scalar` built on `map_elements`
  - `matmul` (2D only): `[m,k] x [k,n] -> [m,n]`, reads through strides so transposed views work
  - `transpose(dim1, dim2)`: O(1) view, swaps dims and strides, shares storage
  - `reshape(&Vec<usize>)`: shares storage when contiguous, otherwise copies through `to_vec`
  - `sum_dim(dim, keep_dim)`: reduction along one axis, reads through strides
- Errors (`TensorError`): `BroadcastMismatch`, `DTypeMismatch`, `DeviceMismatch`, `MatmulShapeMismatch`, `InvalidDim`, `ReshapeMismatch`, `DimOutOfRange`
- Interactive explanations: `docs/algorithms.html` (see "Teaching conventions")

Tests: **25 passing** (`cargo test`):
`shape_basics`, `dtype_sizes`, `shape_strides`, `layout_contiguous`, `tensor_basics`, `tensor_get`, `tensor_add`, `tensor_mul`, `tensor_sub_div`, `tensor_scalar_ops`, `shape_broadcast`, `tensor_add_broadcast`, `tensor_matmul`, `tensor_matmul_mismatch`, `shape_unravel_index`, `layout_transpose`, `tensor_transpose`, `tensor_transpose_ops`, `layout_is_contiguous`, `tensor_reshape_contiguous`, `tensor_reshape_non_contiguous`, `tensor_reshape_mismatch`, `tensor_sum_dim`, `tensor_sum_dim_3d_and_view`, `tensor_sum_dim_errors_and_broadcast`.

Still to do in stage 1:

- Unary math: `exp`, `sqrt` (reuse `map_elements`)
- `mean_dim` (= `sum_dim` / `dims[dim]`)
- `max_dim`, and a shared `reduce_dim(dim, keep_dim, init, f)` that `sum_dim`/`max_dim` both call (same idea as `elementwise` serving `add/mul/sub/div`)
- `softmax` along an axis (subtract the max, `exp`, divide by the sum)
- Batched matmul (`[b,m,k] x [b,k,n]`), needed by attention
- More dtypes (U32, I64, F16); only F32 exists today
- API polish (see "Known limitations")

### Stage 2: Backend abstraction (not started)

Turn CPU storage and compute into traits / generics, following candle's Backend/Storage design. Do it after the basic ops and matmul are solid, to avoid complex traits too early.

### Stage 3: Automatic differentiation (not started)

Computation graph, `backward()`, gradients for add/mul/matmul, numerical gradient checks. Needs matmul and reductions first.

### Stage 4: Neural network layers and training (not started)

`Var`/parameters, `Linear`, `LayerNorm`, activations, losses, optimizers (SGD/AdamW); train a small MLP or toy language model and confirm the loss goes down.

### Stage 5: Transformer inference (not started)

Load safetensors, BPE tokenizer, attention, RoPE, KV cache; run a small model, compare against candle or PyTorch, do greedy decoding.

### Stage 6: Performance and contribution (optional)

Performance work, a Metal backend, reading candle's benchmarks/issues, maybe a PR to candle.

> Rough estimate: about 25-30% of the way to "runs a small Transformer". Tensor views, broadcasting, matmul, transpose, reshape and reductions work; softmax, batched matmul, autograd and the model are still ahead.

## Code structure (`src/lib.rs`)

- `Shape(Vec<usize>)`: dimension math
  - `strides()` computes the **contiguous** strides from the dims
  - `unravel_index(flat)` turns a row-major serial number into per-axis indices; it does not check `flat < elem_count` (an out-of-range value silently wraps)
- `Layout { shape, strides, offset }`: how a storage is read
  - the stored `strides` are the **real** strides; `shape.strides()` are the contiguous ones; `is_contiguous` compares them
  - `broadcast_strides(target)`: strides to read this layout as `target`; missing leading axes and length-1 axes get stride 0
- `Tensor`: shares storage via `Rc<CpuStorage>`; match with `&*self.storage`

## Known limitations

1. Only `F32` and CPU; `Device::Metal` has no storage implementation.
2. `from_vec` panics (via `assert_eq!`) on a length mismatch; it should return `Result<Tensor, TensorError>` later.
3. `TensorError` does not implement `Display` / `std::error::Error` yet.
4. Scalar ops `add_scalar/mul_scalar` return `Tensor` directly (no `Result`).
5. `unravel_index` allocates a `Vec` and recomputes `strides()` on every call; fine for learning, optimize later (reuse a buffer, or iterate with carry).
6. `is_contiguous` treats a length-1 axis with an unusual stride as non-contiguous (extra copy, still correct).
7. `reshape` takes `&Vec<usize>`; `&[usize]` would be more idiomatic and consistent with the rest of the API.
8. `elementwise` is `pub`; decide later whether to make it private.
9. The code is not `cargo fmt`-formatted.
10. `TensorError::InvalidDim` is used for `transpose`; `DimOutOfRange` is used for `sum_dim` (could be unified).

## Next steps

1. Add `exp`/`sqrt` (unary) and `mean_dim`.
2. Refactor `sum_dim` into a shared `reduce_dim`, then add `max_dim`.
3. Add `softmax`.
4. Batched matmul.
5. Then stage 2 (backend abstraction), stage 3 (autograd), and so on.

## Common commands

```bash
cd /Users/solar/projects/nova/mini-candle
cargo test
cargo fmt          # only if the user agrees
```

## Git

- Branch: `master`
- Remote: `origin` -> `https://github.com/nova-liu/rapi.git`

## Teaching conventions

- Introduce only 1-2 new concepts per step; avoid piling on Rust syntax.
- Give a minimal example and tests first, then explain each new symbol, keyword or method.
- When the user says "I don't get it", explain with a concrete numeric table or a diagram first, then return to the main line.
- Run `cargo test` after each change and report how the test count changed.
- At the start of every new chapter or feature, first explain **what it is, why it is needed, and where it is used** in the final goal (Transformer inference). Only after the user understands the purpose do we go through the code, and then the user types it.
- Every explanation of an algorithm starts with its **input and output**, and only then walks through the computation.
- Complex algorithms and math (strides, broadcasting, matmul, reshape/transpose, reductions, softmax, backprop, ...) must come with an animation:
  - All animations live in one file, `docs/algorithms.html`, one tab per method. Do not create separate HTML files.
  - Show the **complete source** of the method being explained (with line numbers), highlight the lines executed in each step (highlight numbers match the displayed numbers, 1-based), and show variable values and a picture next to it.
  - Each tab starts with an Input / Output / Core idea section (`Dn.intro`), then the line-by-line execution.
  - The animation's source must match the user's version in `src/lib.rs` **line by line** (the user's code wins over any reference implementation). When the user changes the code, update the animation.
  - Highlight only lines that really execute in that step: never a lone `}`, never a branch that is not taken; loops show their `for` header; an if/else highlights only the branch taken. Re-check mechanically after every change (line numbers in range, no meaningless lines, source identical to `lib.rs`).
  - Provide interactive controls (sliders, toggles) where useful, and include counter-examples (out of range, shape mismatch, ...).
  - Covered so far (12): `Shape::strides`, `Layout::index_to_offset`, `Shape::broadcast_shape`, `Layout::broadcast_strides`, `Tensor::elementwise`, `Shape::unravel_index`, `Tensor::matmul`, `Layout::transpose`, `Tensor::to_vec`, `Layout::is_contiguous`, `Tensor::reshape`, `Tensor::sum_dim`.
