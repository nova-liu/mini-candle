# mini-candle learning project: Handoff

Last updated: 2026-12-25

## Goal

Learn Rust and the internals of a tensor / Transformer inference framework by building a simplified version of Hugging Face candle from scratch.

- Do not copy candle's source. Use our own design and treat candle as a reference implementation.
- The user is learning Rust and types all commands and code by hand. The assistant explains, gives steps, writes tests and reviews. The assistant does **not** edit `src/` on its own unless the user explicitly asks (adding tests is allowed).
- **Language: teach in Chinese; keep repository docs, code comments, and animations in English.** Prefer intuition and concrete examples. The user may ask basic Rust questions at any time; pause the main line and answer them first.

## Overall plan and progress

### Stage 0: Rust basics + Shape / DType / Device (done)

Covered: struct, enum, impl, derive, traits, borrowing and ownership, associated functions, methods, closures, `Option`, `Result`, tests.

### Stage 1: CPU tensor core (complete for the first F32 inference example)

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
  - `reshape(&Vec<usize>)`: shares storage and preserves the offset when contiguous, otherwise copies through `to_vec`
  - `exp` and `sqrt` reuse `map_elements`
  - `sum_dim` and `max_dim` share the stride-aware `reduce_dim(dim, keep_dim, f, init)`; `mean_dim` currently has its own loop
  - `softmax(dim)`: subtracts the maximum, exponentiates, and divides by the sum of exponentials; keeps the reduced axis internally for broadcasting
  - `batch_matrix(batch)`: takes a 2D view of a 3D tensor by sharing storage, advancing the offset by `batch * strides[0]`, and keeping the last two dimensions and strides
  - `batch_matmul`: `[b,m,k] x [b,k,n] -> [b,m,n]`; reuses 2D `matmul` on paired views, then appends each result in batch order. No batch broadcasting yet.
- Errors (`TensorError`): `BroadcastMismatch`, `DTypeMismatch`, `DeviceMismatch`, `MatmulShapeMismatch`, `InvalidDim`, `ReshapeMismatch`, `DimOutOfRange`, `NotThreeDim`, `BatchOutOfRange`
- Interactive explanations: `docs/algorithms.html` (see "Teaching conventions")

Tests: **34 passing** (`cargo test`). Recent coverage includes stable softmax with large logits, all-negative maxima, shared-storage and transposed batch views, reshaping a nonzero-offset view, and batched matmul shape errors even when the batch is empty.

Deferred until needed:

- More dtypes (U32, I64, F16); only F32 exists today
- API polish (see "Known limitations")

### Stage 2: Backend abstraction (not started)

Turn CPU storage and compute into traits / generics, following candle's Backend/Storage design. Do it after the basic ops and matmul are solid, to avoid complex traits too early.

### Stage 3: Automatic differentiation (not started)

Computation graph, `backward()`, gradients for add/mul/matmul, numerical gradient checks. Needs matmul and reductions first.

### Stage 4: Neural network layers and training (not started)

`Var`/parameters, `Linear`, `LayerNorm`, activations, losses, optimizers (SGD/AdamW); train a small MLP or toy language model and confirm the loss goes down.

### Stage 5: Transformer inference (attention lesson started; no Rust attention code yet)

Target Qwen2.5-0.5B. Start with a tiny attention example using existing CPU F32 ops, then validate one Qwen layer and the complete model against a reference. Backend abstraction, autograd, training, GPU support, and a KV cache are not prerequisites for the first inference milestone.

### Stage 6: Performance and contribution (optional)

Performance work, a Metal backend, reading candle's benchmarks/issues, maybe a PR to candle.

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

1. Implement the unmasked one-query attention example from tab 16. Use `Q = [[[1, 0]]]`, `K = [[[1, 0], [0, 1]]]`, and `V = [[[10], [20]]]`. Transpose K's last two axes, compute `Q.batch_matmul(&K_transposed)`, scale by `1 / sqrt(2)`, apply softmax on axis 2, and multiply the weights by V. Verify shape `[1, 1, 1]` and output near `13.3024`.
2. Build one Qwen2.5 layer: Q/K/V projections, RoPE, grouped-query attention, causal masking, RMSNorm, residual connections, and a SwiGLU feed-forward block. Compare its output against a reference with the same input and weights.
3. Load the model configuration, safetensors weights, and tokenizer. Wire up embeddings, the layer stack, final normalization, and the output projection. Compare the first generated token for a fixed prompt, then try several greedy decoding steps.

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
  - The animation's Rust source must match the user's version in `src/lib.rs` **line by line**. Label any conceptual preview or reference code explicitly, and replace it with the user's implementation when turning the preview into a Rust walkthrough.
  - Highlight only lines that really execute in that step: never a lone `}`, never a branch that is not taken; loops show their `for` header; an if/else highlights only the branch taken. Re-check mechanically after every change (line numbers in range, no meaningless lines, source identical to `lib.rs`).
  - Provide interactive controls (sliders, toggles) where useful, and include counter-examples (out of range, shape mismatch, ...).
  - The page has 16 tabs. Tab 13 is reference `reduce_dim` code, tab 14 matches `softmax`, and tabs 15 and 16 use pseudocode for batched matmul and one-query attention. Older `reshape` and `sum_dim` walkthroughs predate the offset fix and reduction refactor, respectively.
