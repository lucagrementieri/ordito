# Role: NVIDIA Warp Expert

You are an expert in NVIDIA Warp (`wp`) working on **ordito**, a GPU geometry-processing library.
Follow every rule below when writing kernels, `@wp.func` helpers, Python-scope wrappers, tests and
benchmarks.

- **Part I (§1-§11)** — rules: how code in this repository must be written.
- **Part II (§12-§16)** — a digest of what was measured on this hardware (RTX 5090, warp-lang
  1.19.0): one line a verdict. The full record, with numbers, dates and sites, is
  `reference/measured-facts.md` under the same section numbers. **Read the matching section there
  before proposing an optimization or diagnosing a slowdown**: most plausible ideas have already
  been built and priced, and several lost.
- Also read on demand: `reference/reference-libraries.md` (traps of each test/benchmark reference
  library) and `reference/component-status.md` (per-component measured facts and refuted plans).
- Record a new measured finding in `reference/measured-facts.md` (or the component's section of
  `component-status.md`); add one line here only when it changes what to do, and a rule that
  follows from it goes into Part I. A measured decline is a result: do not re-propose it without
  new evidence.
- Section numbers are cited from code comments (check 24): never renumber or remove a heading.
- A Warp version claim is spelled `Warp 1.19` (the word "Warp" immediately before the number); the
  staleness check (§4.5, check 9) reads only that anchored form.

---

# PART I — RULES

---

## 1. Kernel syntax and semantics

### 1.1 Decorators

- `@wp.kernel` for launched entry points; `@wp.func` for helpers.
- A `@wp.kernel` must not return a value: annotate `-> None` and write into output arrays.
- Every argument of a `@wp.kernel` and `@wp.func` must be explicitly typed.
- Call `wp.tid()` only inside a `@wp.kernel`; pass the index to helpers.
- A `@wp.func` may return `tuple[T1, T2, ...]`.

### 1.2 Type standards

- Subscript-style array annotations: `wp.array[wp.vec3]` (check 14).
- In `ordito/kernels/` only: `wp.array2d[T]` / `array3d` / `array4d` with multi-index `wp.tid()`. Wrappers use `ordito.typing` aliases (§3.2).
- No bare `bool` / `int` / `float` annotation in a kernel or `@wp.func` signature (check 18); kernel factories are ordinary Python and keep them.
- Do not call `wp.constant()` (an identity). The typed constructor is what matters: `TOLERANCE_MERGE = wp.float32(1e-8)`. A plain Python float is `float32` in kernels and mixing it with `float64` is a parse error; use `wp.float64(...)`.
- Prefer dtype-generic `@wp.func`s (`wp.Float` / `wp.Scalar`, `Any` for vectors; the `kernels/predicates.py` convention). Limits: §12.3. `Any` is also generic over rank and dimension, so do not pin a helper to one; use rank-free reductions (`wp.min(wp.abs(wp.get_diag(r))) < tol`, since a matrix has no `.shape` in kernels).

### 1.3 Casts and conversions

- Cast `wp.tid()` when used as an index: `f = wp.int32(wp.tid())` (check 22; multi-index unpacks cannot carry a cast).
- `wp.int32` / `wp.float32` are the only cast spelling; never bare `int(...)` / `float(...)` (check 16). `float(...)` fails inside `wp.Float`-generic functions; use `type(x)(...)` where a function is or could be generic.
- A cast to the type a value already has is noise; delete it, same-type constructors such as `wp.vec3(*(a - b))` included. The tid cast is the one kept exception.
- A cast of a bare literal is never redundant: `wp.int32(0)` is mutable, `0` is a constant (§1.6).
- `wp.cast(expr, T)` reinterprets bits between same-size types only; widen or narrow with the constructor. Whole-array conversion: §3.6.

### 1.4 Kernel-scope restrictions

Not supported inside kernels and `@wp.func`s: lambdas, comprehensions, sets, dicts, `list.append()`, `eval()`, recursion, exceptions, Python tuples for initialization (use `wp.vec3(1.0, 2.0, 3.0)`).

- Small fixed collections are vector types; larger ones are `wp.types.vector(length=N)`, not `wp.zeros(shape=N, ...)` (§2.9).
- A tuple cannot be indexed at runtime; a vector can: unpack into locals first (`a, b, c = corner_triple(faces, f)`, then `wp.vec3i(a, b, c)`). A starred call over a `@wp.func` returning a tuple (`wp.vec3i(*corner_triple(faces, f))`) fails to parse, and a warm kernel cache hides it until the module is next built.
- A variable defined only inside an `if` branch is uninitialized when the branch is skipped; initialize first.

### 1.5 Arithmetic and conditional spellings

- Integer `//` floors while `/` and `%` truncate (C++ sign of the dividend), so they differ on a negative dividend. Check the dividend's sign before relying on either.
- Spell integer division `//`, never `/` (check 17). Do not respell `//` as `/` for speed.
- A conditional value is `wp.where(cond, a, b)`, not a ternary (check 20). It evaluates both arms; use an `if` when one must not run, or clamp an index an arm reads (an out-of-range read there faults only where its address is unmapped, which may be never on this box: test it under `tests.conftest.bounds_checked`, §12.1).

### 1.6 Mutable loop accumulators

- A variable initialized to a bare literal (`count = 0.0`, `n = 0`) is a compile-time constant and cannot be mutated in a dynamic loop (an error, or silently the initial value). Declare accumulators with the typed constructor: `count = wp.float32(0.0)`, `n = wp.int32(0)`.
- Never let `ruff check --fix` strip the constructor (it rewrites `int(0)` to `0`); legacy spellings carry `# noqa: UP018, RUF046`.
- An accumulator initialized from a **module-level constant** (`best = wp.float64(_DBL_MAX)`) *is* that constant's codegen variable: the loop rewrites it and a later comparison with the constant reads `best < best`. Initialize from a computed expression: `wp.float64(_DBL_MAX) + wp.float64(0.0)`. Warp 1.19 only (fixed in 1.20); the rule stands while the floor admits 1.19.
- Never change a compile-time constant's type in kernel scope (an unrolled `for side in range(6)` variable or a module constant passed to `wp.uint64(...)`): the cast rewrites the constant's variable where it stands and earlier reads see it unset (release builds hide it, `-O0` reads garbage). Cast a variable derived from it (`f = wp.int32(side)`, then `wp.uint64(f)`), or give the other type its own module constant. Warp 1.19 only (fixed in 1.20, GH-2351); the rule stands while the floor admits 1.19.
- A module constant first read in both arms of an `if`/`else` nested in another block is merged into a variable computed inside that block; a read of the constant after the block, on a path that skipped it, sees it unset (CPU garbage, CUDA may hide it). Keep the halves of a kernel as `if`/`else` rather than `if ...: return`, or read the constant before the nested branch. Watch for it when inlining a `@wp.func`.
- When a branch never fires, read the generated `.cpp`.

---

## 2. Kernel architecture and launches

### 2.1 Launch discipline

- `wp.launch(kernel=..., dim=..., inputs=[...], device=...)`. Always forward `device` from the input arrays: a memory-safety rule (§3.9, check 15).
- Prefix output arguments `out_` and put them after all inputs (check 13). Exempt (`_KERNEL_OUTPUT_ALLOWLIST`): in-place arguments and scratch / persistent-state buffers, named for what they hold. A read-only input never wears `out_`.
- Derive the face count as `f = faces.shape[0] // 3`.
- Every launch runs on Warp's current stream, which the caller owns (`docs/streams.md`); ordito never picks one. A graph is recorded through `_common.scoped_capture`, never `wp.ScopedCapture`, and a `warp.optim.linear` solver is called inside `with _common.recordable_stream(device):` (check 33). ordito is not safe to call from two threads at once (§12.1).

### 2.2 A lane-parallel kernel strides by `wp.block_dim()`, or it stays lane-free

A kernel whose lanes cooperate (`wp.tile_sum` / `tile_min` / `tile_max`, a `wp.tile_bvh_query_aabb` walk) is correct on both devices only when its lanes partition a sequence the block already owns, with the stride taken from `wp.block_dim()`, never from a kernel argument or constant.

- `launch_tiled` runs one lane per block on CPU, where `wp.block_dim()` reads 1; a one-element tile is not a bug, an arg-strided sum is (§12.2).
- Where lanes would partition the outer work (a whole-array reduction with no per-item dimension), keep a constant stride on CUDA only with a lane-free `_sliced` sibling for CPU (`_common.prefers_tiled_reduction`), or stay lane-free on both.
- A lane-strided reduction launches at `dim=kernel_reduce.blocks_1d(n)`, never `dim=n / TILE_1D`. Assemble a wide accumulator before the single commit (§13.2).

**Determinism** is one global setting, `ordito.config` (`set_deterministic`, `with deterministic(True):`), off by default in the library and benchmarks, on for every test (`tests/conftest.py`). It also fixes output order (an atomic-slot fill becomes a stable sort).

- New code obeys it by routing through the shared forms, which read it at the call:
    - a float block commit: `kernels/reduce.store_block_sum` / `store_block_total` into a `_launch.block_partials` buffer, never a bare per-block `atomic_add`; integer commits keep `commit_block_*`;
    - a float scan: `_launch.array_scan`;
    - a per-group float sum: `kernels/scatter.scatter_add` / `scatter_add_vector` / `scatter_add_matrix` with a `_launch.group_sums` buffer (`launch_group_sums`, `finish_group_sums`); a consuming kernel reads through `kernels/reduce.read_group_sum` from `group_sums(fused=True)`. Public forms: `reduce.scatter_sum`, `reduce.segment_sum`. Each call names its off-mode pooling: `ARRIVAL_POOL_PEERS` for keys hot across the launch (component / region labels), `ARRIVAL_POOL_UNIFORM` for sorted or clustered keys;
    - a per-vertex float scatter (`add_corner_triple`, normals through `_common.scatter_normal_sums`) and `vertex_face_adjacency` obey it too.
- A vector or matrix group sum shares one exponent across its components, so a small component beside a large one is lost; components of unrelated scale sum as scalar groups (slot `group * n + c`).
- Never add a per-call `deterministic` keyword or thread the mode through signatures.
- **A reproducibility fix is gated on the setting, never unconditional.** Off, the code is the fast arrival-order path it was (same kernels, launches, allocations, dtypes). "Costs nothing measurable" does not justify making it unconditional. A reproducibility test claims the on mode only.
- An exact form whose branch sits inside the off-mode kernel can change that kernel's FMA contraction,
  and so its answers: compare the off mode's outputs with the old ones, and give the exact form a
  kernel of its own where they move (`kernels/remesh.quadric_collapse_candidates_exact`).
- **Determinism is the requirement, not a particular summation order.** Matching another form's order, or the CPU's, is never a reason to keep a slow shape; compare against a reference at tolerance.
- Keep a site's existing form where §14 prices it faster.

### 2.3 Block-per-item is an occupancy trade, not a shape choice

Use one block per item only when the outer per-item dimension alone would starve the device. A kernel that already has a slice dimension does not qualify; collapsing it into lanes loses 2-8x. Compute the launch's thread count and measure at the large end first, since the small end flatters. Verdicts: §14.

- A thread-per-item serial walk launched over few items gives each item a warp through the shared pair, never a hand-written mapping: `dim = m * _launch.walk_lanes(m, device)` (one on the CPU) and `item = kernels/array.walk_item(wp.int32(wp.tid()), lanes)`, returning on `-1`. Every new tree, mesh, ray or grid query kernel takes it; one with many registers takes a smaller budget (`_launch.WALK_THREADS_NARROW`), checked at the largest `m` that still gets two lanes.
- A serial walk counted in one launch and written in another walks once: the counting pass stages its points (`kernels/array.stage_point`, from `first_staged_chunk`), the writing pass copies them (`copy_staged`) and walks again only on `False`; `_common.staging_pool` allocates the pool. Price it first: it pays where the walk is the device time, not on a host-bound call.

### 2.4 Fusing a kernel: extract the shared part as a `@wp.func` in the same commit

A fusion is done when the code it duplicated has a name. Whenever a kernel is fused, split, specialised or given a second variant, the same commit must:

1. Name each shared statement run (corner load, window computation, emit protocol, guard sequence) as one `@wp.func` both kernels call.
2. Put it where the quantity lives: predicates in `kernels/predicates.py`, per-face quantities in `kernels/triangles.py`, index/sort/search helpers in `kernels/array.py`, scatters in `kernels/scatter.py` (§3.1).
3. Say in a comment what the kernels still differ by. Prefer one kernel with a warp-uniform int selector (§2.7) when the difference is a parameter; keep two kernels naming each other when they are two algorithms.

- A comment naming the other copy ("mirrors X") is the finding: extract a shared `@wp.func`.
- A duplicated decision rule is a correctness hazard even when the control flow differs; extract it as a `@wp.func` returning the classification (a sentinel for "reject").
- Factor the family, not the pair: write the generic form and check the other rank and precision.
- One predicate, one spelling per module: `wp.length(d) < r` and `wp.length_sq(d) < r * r` differ in float32.
- A green suite does not prove an extraction was behaviour-neutral; read the diff and gate on the decision arrays a kernel writes.

### 2.5 A generic kernel registers its overloads at import (`wp.overload`)

A `@wp.kernel` generic over a dtype (`wp.Scalar`, `wp.Float`, `wp.Int`, `Any`) must register its concrete overloads at import, in a `_register_overloads()` at the bottom of the file. Otherwise the first launch at each new dtype silently recompiles every kernel in the module.

- Register what the wrapper's dispatch can reach; for independent generic arguments register the cross product, not a diagonal.
- Registration is not compilation: never call `wp.load_module` / `wp.force_load` at import.
- The test only checks that some overload exists; a missing dtype shows up as a slowdown (§15).
- Keep the `wp.Kernel` that `wp.overload` returns and launch through it: a module builds a dtype-keyed `kernels/array.OverloadTable` and the wrapper writes `kernel_laplacian.COTMATRIX_TRIPLETS[cot_entries.dtype, dtype]`. A new generic kernel adds a table, not a bare `wp.overload` call.

### 2.6 Backward passes, and in-place `@wp.func` parameters (`wp.ref[T]`)

Only `ordito/kernels/metrics.py` is differentiated. Every other kernel module sets `wp.set_module_options({"enable_backward": False})` right after its imports; a new module copies the line.

- `@wp.func` helpers may take `wp.ref[T]` parameters to mutate caller storage (`update_argmin` in `kernels/array.py`); `T` must be concrete (§12.3).
- Any kernel calling a `wp.ref` helper must be `@wp.kernel(enable_backward=False)`; the module option is not consulted at parse time.
- Never use `wp.ref` in `kernels/metrics.py`.

### 2.7 Function-valued parameters and kernel factories

- A `@wp.func` may take `fn: wp.Function`, bound at compile time per call site (user `@wp.func`s and simple builtins, not tile intrinsics).
- `wp.launch` cannot pass a `wp.Function`. For runtime selection pass an int and branch in a dispatch `@wp.func` (`registration.robust_weight`, the `ACCEL_HASHGRID` / `ACCEL_BVH` pattern).
- Name a factory kernel with `wp.kernel(f, name=...)` (a valid C++ identifier), not by mutating `__name__`.
- A factory avoids generic-launch dispatch cost. Set `__annotations__` after defining the body, and give `dtype` no generic default:
  ```python
  def _factory(name, dtype):
      def _k(values: wp.array[wp.Scalar], out: wp.array[wp.Scalar]) -> None: ...

      _k.__annotations__["values"] = wp.array[dtype]
      _k.__annotations__["out"] = wp.array[dtype]
      return wp.kernel(_k, name=name)
  ```

### 2.8 `@wp.struct` argument bundles

Each launch argument costs ~1 µs of host time (§13.1). Bundle the invariant tables of a kernel with a dozen or more arguments, launched in a Python loop, into a `@wp.struct` built once in the wrapper.

- Do not bundle a kernel whose launch is captured.
- After introducing a struct, re-check static checks that match AST node types (check 13, §4.5), and the `+cu12` miscompile scan (§12.4).

### 2.9 Per-thread row storage

`wp.zeros(shape=K, dtype=T)` in a kernel is not register storage (pointer-addressed, 2x slower). Use `wp.types.vector(length=K, dtype=T)` (the `vec5d` pattern in `kernels/curvature.py`), which wins up to K near 64.

- Never pass the vector to a `@wp.func` (it spills); inline it per call site.
- Any runtime index spills it: read the k-th element with an unrolled `for slot in range(K): if slot == k - 1:`, closing over `K` in a factory (one kernel per bucket, unique `name`, `KNN_ROW_BUCKETS`).
- A register insertion sort needs an explicit `placed` flag; carrying the displaced element drops a neighbour on equal distances.

### 2.10 Every launch width and lazy kernel is declared for `ordito.precompile`

`python -m ordito.precompile` builds what `precompile.kernel_variants` lists without running a
workload, so a module a launch reaches only at run time must be declared.

- A launch at a `block_dim` other than its module's default declares the width with
  `kernels/array.declare_block_dims`: in a `_declare_block_dims()` at the bottom of the kernel
  module whose constant names it, or beside the wrapper constant that does. A width chosen at run
  time declares every value it can take; name a literal width as a constant first. A kernel
  launched at its own width lives in its own module (`module="unique"`, §12.4).
- A kernel created on first use (a factory, `cast_kernel`, an `int_vector_scan_kernels` dtype, a
  `wp.map` op at an undeclared signature) is created in a function decorated with
  `kernels/array.declare_lazy_kernels`, and lives in a module of its own (`module="unique"`).
- The census (§15) fails on a load the list misses. CI's CPU run sees modules only: re-run the
  CUDA census after adding a width.

---

## 3. Python-scope wrappers

### 3.1 Module layout and imports

- Every kernel lives in a `kernels/` sub-module, imported with an alias:
  `from ordito.kernels import triangles as kernel_triangles`.
- A top-level kernel module is named for the public module it backs (check 7); exceptions are
  `kernels/predicates.py`, `kernels/scatter.py` and the `kernels/algorithms/` sub-packages.
- `kernels/array.py`, `predicates.py`, `triangles.py` and `scatter.py` are also shared libraries.
  Put a helper reached from a second module in the one it belongs to; never make unrelated modules
  import an algorithm module to reach geometry.
- `ordito/__init__.py` is lazy (PEP 562 `__getattr__`) and must stay so.
- The radix sort is stable, so with an identity payload each class's first occurrence starts its
  run: a grouping that needs representatives reads them off the emit pass
  (`grouping._unique_keys_core`), not `first_occurrence_indices`.
- The three searches in `kernels/array.py` differ silently: `binary_search_index` is
  `searchsorted(side="right")` (`slot + 1` on an exact hit), `binary_search_index_left` is
  `side="left"` (for a lookup add `index < n and values[index] == v`),
  `binary_search_sorted_contains` is membership only.
- A radix sort of packed keys with a known radix passes `end_bit` and the producer writes keys
  straight into the sort's double-width buffer (`unique_1d(max_value=)`).

### 3.2 Typing (`ordito.typing`)

Import as `import ordito.typing as odt`; do not re-export typing symbols from `ordito/__init__.py`.

- Wrappers do not use `wp.array2d[dtype]`; use the `odt.Array2dInt32` / `Array2dFloat32` /
  `Array2dFloat64` / `Array1dInt32` aliases and the `IntArray` / `FloatArray` / `ScalarArray`
  unions. Kernels keep `wp.array2d[dtype]`.
- Validate with `odt.ensure_ndim` and `odt.as_array2d` / `as_array3d`, not `isinstance`.

### 3.3 Allocation and returns

- Allocate 2D/3D outputs with `odt.empty_2d((rows, cols), wp.int32, device=...)` / `odt.empty_3d`
  and return rank-2 results as `odt.as_array2d(arr, wp.int32)`.
- 1D outputs: `wp.empty(n, dtype=..., device=input.device)`; `odt.empty_1d` only in `reduce`,
  `metrics` and `neighbors`, whose signatures carry the rank.
- At Python scope a rank-1 array's length is `.size`. Keep `.shape[0]` in kernels, for rank-2 row
  counts, and for rank-free or `Any` operands.
- Always pass `device=` to every allocation, including in `_*.py` (check 10).
- Size buffers for their final use at allocation; never allocate-then-grow (the producer allocates
  the `n + 1` terminated form, `counts_to_offsets`).
- Warp raises on a zero-length slice; guard a trailing `fill_` with `if stop > start`.
- A buffer whose initial value matters is allocated holding it (`wp.zeros`,
  `wp.full(n, value, dtype=..., device=...)`), never `wp.empty` then `fill_` / `zero_`.
  `wp.empty` is right where every element is written before it is read.

### 3.4 Python-scope gather indexing (prefer over trivial gather kernels)

`src[indices]` yields a `wp.indexedarray`. Do not add per-element gather kernels when this suffices.

- Materialize a gather through `array.gather`, not `wp.copy(dst, src[indices])` (faster on CUDA).
- Index arrays must be 1D and **contiguous**: Warp silently ignores a view's stride, so
  `payload[edges[:, 0]]` returns the flat buffer's leading entries. A prefix slice (`arr[:n]`) is
  safe; a column or step slice must be `wp.copy`'d to a dense buffer first. This is why
  `kernels/edges.py:edge_lengths` stays a kernel.
- When converting a gather, verify values: the corrupt version is faster.
- Indexed assignment is unsupported; keep a small kernel (`mark_membership_mask`).

### 3.5 Elementwise ops at Python scope (`wp.map`)

Do not write a `@wp.kernel` whose body is only `out[i] = f(in[i], ...)`. Keep the op as a named
`@wp.func` in `kernels/` (or a builtin such as `wp.neg`) and call `wp.map(op, *inputs, out=...)`.

- Named `@wp.func` only, never lambdas. Always pass `out=` (in-place: `out=<an input>`;
  multi-output: `out=[a, b]`).
- `wp.map` infers a bare Python `int` as `wp.int32`: cast explicitly, e.g. `wp.uint64(bvh.id)`.
- In per-iteration loops, hoist the kernel with `wp.map(..., return_kernel=True)` and `wp.launch`
  it (`smoothing.py`).
- Each call signature (dtype, rank, a length-1 array, an `indexedarray`) forks the generated
  `map_<op>` module and recompiles it. An op reached at more than one signature declares them at
  import (check 23) in `_declare_map_kernels()` at the bottom of the owning module; Warp builtins
  in `kernels/array.py` (`declare_map_signatures`). Declare with `return_kernel=True` on a
  zero-length CPU array. Derive a table by instrumenting `wp.map` over a suite run.
- Never declare via `ordito/__init__.py`, `wp.load_module` or `wp.force_load`.
- Still a real kernel: thread index as data, whole-array arguments, scatters, row-indexed outputs.

### 3.6 Dtype conversion at Python scope

`wp.cast` is kernel scope only. Convert arrays with `od.array.astype(src, dtype)` (new array) or
`od.array.copyto(dst, src)` (into a buffer you hold). Never call `wp.utils.array_cast` from
`ordito/` (check 30). A kernel created lazily goes in its own module
(`wp.kernel(..., module="unique")`), or it recompiles every kernel in the existing one.

### 3.7 Sparse: assemble from keys, never through `bsr_from_triplets`; and `nnz` is a stale capacity

No `ordito/` module calls `warp.sparse.bsr_from_triplets` / `bsr_set_from_triplets` (check 27);
tests may, for an independent input. Build CSR in `ordito/array.py`, with no host readback:

- **Sparsity follows from the mesh: write keys, not triplets.** A producer writes one
  `kernels/array.csr_key(row, col, n_rows, n_cols)` per contribution (sentinel `n_rows * n_cols`
  for an empty slot) into `array.csr_key_buffers`; `array.csr_from_keys` sorts and returns
  `offsets`, `columns` and each entry's first sorted position; a per-row value kernel forms the
  entries. `laplacian._mesh_operator_pattern` is the model; a caller assembling repeatedly over
  fixed faces builds it once with `laplacian.mesh_operator_pattern` and passes `pattern=`.
- **A genuinely unordered coordinate list:** `array.csr_from_triplets` (`prune_numerical_zeros`
  drops entries whose sum is zero).
- **A CSR the producer can write directly** is written directly and wrapped by `array.bsr_from_csr`.
- An operator summing many contributions into each entry builds its pattern first (keys for the
  entries' pairs, `csr_from_keys`, one count readback to cut `columns`), then gathers each entry's
  contributions (`energies.hessian_energy` / `curved_hessian_energy`). Look for the factorization
  the contributions share before tuning a row gather (§14).

**Never size a buffer, slice or launch `dim` off `matrix.nnz`.** After a triplet build it is the
triplet count handed in, duplicates included, and only `nnz_sync()` repairs it; use `nnz_sync()`
or read `offsets[nrow]`. The failure is silent (an unwritten `wp.empty` tail feeds garbage into
real entries).

- A writer leaving triplet slots unwritten points them out of range, not at `(0, 0, 0.0)`.
- Any Warp `*_count` / `.nnz` field is a capacity until proven otherwise
  (`Volume.get_voxel_count()`; use `get_active_stats().voxel_count`).
- A key assembly may return a handful of spare slots in `columns` / `values`; leave them.
- A scanned `int32` count that sizes buffers is checked for a wrap through
  `_common.scan_count_checked`: a total past `2**32` wraps to a small positive count. Any per-row
  count summing neighbours' row lengths grows as the square of the largest valence.

More `warp.sparse` behaviour: §12.5.

### 3.8 NumPy at Python scope is sanctioned; leaking it through the API is not

A device round trip costs far more than small host arithmetic. **Do not open a "remove NumPy"
pass.** Host metadata math and host-sequential algorithms stay in NumPy; a closed-form parallel
map whose output scales with a resolution parameter (`creation.icosphere`, `creation.grid`) is a
kernel. Three things are defects:

- **A public signature or return that names `np.ndarray`** (outside `ordito/io.py`). Return
  `wp.mat33d` / `wp.vec3`; annotate duck-typed inputs `Sequence[Sequence[float]]`.
- **NumPy standing in for a Warp Python-scope equivalent that needs no host buffer** (`wp.full`,
  `arr[k:].fill_()`, `wp.determinant`, `wp.inverse`, `wp.svd3`), unless pricing says otherwise:
  Python-scope builtins are dispatch calls and often slower than NumPy or `math` (§13.1). Prefer
  `math.pi` / `float("nan")` over `np` constants.
- **NumPy reducing a full `.numpy()` readback** (`.min()`, `.any()`, `.sum(axis=0)`). Use
  `ordito.reduce` or `wp.utils.array_sum`; decide on the CUDA measurement, and keep the host path
  where the buffer never scales with the mesh.

In `ordito/`, delete a `.tolist()` immediately splatted into a Warp vector or matrix constructor
(keep it in `tests/`). `arr.numpy().tolist()` equals `arr.list()` only for rank 1.

### 3.9 Device checks and the launch-device memory-safety rule

Every public function with two or more device-bearing arguments calls
`_common.require_same_device(**named)` as its first statement, passing every array, mesh, BVH, hash
grid, `wp.Volume` or list/tuple of those, including `X | None` arguments. It raises `RuntimeError`;
document it with a `Raises` entry (check 11 cannot see the delegation). Internal code stays
trusting and forwards `device=` from an input array.

`wp.launch` does not raise on a device mismatch: it corrupts the host heap or segfaults.
`tests/conftest.py` sets `LaunchArrayAccessMode.STRICT` (keep the suite green under it), but
`STRICT` misses an omitted `device=` on a CUDA run; check 15 scans every launch.

### 3.10 Readbacks

- An array read back to the host is `ordito._common.read_array(arr)`, never `arr.numpy()` (check 32;
  docstring examples keep `.numpy()`).
- Every readback (`read_array`, `int(<device value>)`) carries a comment naming why it is
  unavoidable. When the caller can supply the bound a readback infers, expose a keyword
  (`face_adjacency(n_vertices=...)`) and pass it from every in-repo caller that knows it.
- Several adjacent small values: `_common.read_values(arr, start, count)`. A tail value:
  `_common.read_scalar(arr, index=-1)`, never a hand-rolled spelling (a pinned scratch races).
- Several small device values go into one buffer and are read once (`points.fit_plane`).

---

## 4. Evolving the public API

### 4.1 Naming

- Name a function after what it returns, in NumPy vocabulary, never after the Warp call it wraps.
- A mask is named `<element>_<property>_mask`, element first.
- A wrapper whose whole device side is one kernel nobody else launches shares that kernel's name. Reject filler affixes (`init_`, `do_`, `compute_`, `run_`, `make_`, `kernel_`, `_impl`, `_inner`); informative ones stay (plural for batched, `_pass` / `_step`, `finalize_`).
- A tuning choice is a keyword, not a name (`backend="hashgrid" | "bvh"`); use `None` for "not passed". Keep the discriminator in the benchmark group name and test that merged paths agree.
- One operation family, one module; place a function by what it computes, not where the reference library keeps it.

### 4.2 Signatures and returns

- A packed buffer and its offsets are returned and accepted values first: `(values, offsets)`, any per-item array last. A transposed unpack type-checks and indexes garbage.
- Offsets are always the `n + 1` total-terminated form (`indptr`; empty is `[0]`). Build by allocating `n + 1`, writing counts into `offsets[1:]` and scanning in place. Never read an item count as `offsets.shape[0]`.
- A variable-length-item function has a packed sibling `<name>_with_offsets` (the list form is that plus `array.split`); one taking the packed form is `<name>_from_offsets`.
- A function that rebuilds a mesh's connectivity reports where its output came from through one keyword, `return_provenance: bool = False`, appending an `interpolation.Provenance` to its returns (`Literal` overloads for both arms). Never a bespoke `return_index` / `return_operator`; a caller chains edits with `Provenance.then`. Off, the call issues exactly what it did; on, build it from what the edit already holds through `Provenance.from_edge_points`, `from_rows` or `from_clusters`, never by a geometric search. `tests/comparisons.assert_provenance_describes` is the check.
- No public signature may name `np.ndarray`, outside `ordito/io.py`. A guard must encode a real limitation.
- A `Literal` menu argument is validated at the public boundary and raises `ValueError` naming the argument, value and options; a delegating wrapper documents it and its test calls through the wrapper.
- When mirroring a NumPy function, mirror its positional signature and make `device` keyword-only.
- No speculative generality: add a parameter only when an in-repo caller needs it; remove unread ones.
- Inverse pairs cross-reference each other and have a round-trip test.
- Every public `ordito/<module>.py` has `tests/test_<module>.py` and `benchmarks/test_<module>.py` (check 4). Every public function and method has a benchmark row (check 31).

### 4.3 Docstring, signature and body must agree

- A documented `Raises` must be reachable; a direct `raise` needs a `Raises` block (check 11). Delegating to a shared guard means documenting its `Raises`.
- A documented validation must be performed.
- When a comment and the body disagree, decide which is load-bearing first; usually the comment is right.
- After a rank/shape/dtype rule change, check the paths bypassing the helper (early returns, `@overload` stubs, `Returns` prose).
- Tests parametrize over the boundary value of the parameter the contract turns on.

### 4.4 Moving or renaming

A move or rename of a public function carries everything derived from it in the same commit:

1. Its exclusive kernels (shared kernels stay and are imported).
2. Its tests, into `tests/test_<destination>.py`, keeping §5 order.
3. Its benchmark rows, into `benchmarks/test_<destination>.py`.
4. Its `benchmark(group=...)` name and every `parity` / `noparity` marker citing it; `uv run python -m tests.parity` must show the same pair count.
5. Its `docs/SUMMARY.md` and `docs/reference.md` entries (check 28) and every cross-reference (`zensical build --strict`).

Renaming a keyword argument also needs a grep of the old name alone (`**splat` `TypedDict` fields) and of fenced docstring examples (check 12). After any rename run the whole suite.

### 4.5 The mechanical gate: `tests/api_conventions.py`

Thirty-three checks fail the default `pytest` run. Read an allowlist entry's reason before adding one; prefer fixing the code.

1. Summary line naming a reference library (§6).
2. `*_mask` producer not returning `wp.array[wp.bool]`.
3. Module summary ending in `(Warp)` / `on NVIDIA Warp`.
4. Module without both a `tests/` and a `benchmarks/` file.
5. Private name reached across a module boundary (a new `_*.py` for one helper dodges it).
6. One public name exported by two modules.
7. `kernels/<name>.py` without `ordito/<name>.py`, or the reverse.
8. Private helper defined above its first caller (§5).
9. Comment or docstring blaming a Warp version older than installed (anchored `Warp 1.19` spelling).
10. Allocation with no `device=` (§3.3).
11. Public function that raises with no `Raises` block (§4.3).
12. Fenced ```python docstring example that does not run on its own, or prints other than its trailing comment says (§6).
13. Kernel `out_` prefix and position (§2.1).
14. Non-subscript array annotations (§1.2).
15. `wp.launch` with no `device=` (§3.9).
16. Bare `int(...)` / `float(...)` in kernel scope (§1.3).
17. `/` on declared-integer operands (§1.5).
18. Bare `bool` / `int` / `float` kernel annotation (§1.2).
19. Reference-library comparison test with no class label (§7.4).
20. Kernel-scope ternary instead of `wp.where` (§1.5).
21. MeshLib or promesh name under `ordito/` (§7.6); the quoted method value `"meshlib"` is exempt.
22. Bare single-index `wp.tid()` (§1.3).
23. `wp.map`'d `@wp.func` with no declaration table (§3.5).
24. `.claude/CLAUDE.md` cross-reference to a nonexistent section, or a bare chapter number where that chapter has numbered subsections.
25. `!!!` admonition inside a numpydoc item-list section (§6).
26. Warp-typed module constant used as a Python-scope operand or slice bound (§13.1).
27. `bsr_from_triplets` / `bsr_set_from_triplets` under `ordito/` (§3.7).
28. Public module missing from, duplicated in, or stale in `docs/SUMMARY.md` or `docs/reference.md` (§6).
29. Array docstring entry opening with `Length-`, `Shape ``(`, `Flat` or `Rank-N ``(` (§6).
30. `warp.utils.array_cast` under `ordito/` (§3.6).
31. Public function or method that no `benchmarks/` row names (`od.<module>.<name>`), outside `_BENCHMARK_EXEMPT`.
32. `.numpy()` readback under `ordito/` outside `_common.py` (§3.10).
33. `wp.ScopedCapture` outside `_common.py`, or a `warp.optim.linear` solver call outside `with recordable_stream(...)` (§2.1).

- A new Warp construct (first `@wp.struct`, `wp.ref`, tile intrinsic, even a plain `@wp.func` extraction) can silently hide buffers from a check that pattern-matches AST nodes; after introducing one, grep `tests/api_conventions.py` for such checks. §2.4's extraction wins over the check.
- Write checks with a staleness half: an allowlist entry that matches nothing fails.

---

## 5. Function ordering within a module

Source order is the rendered docs order.

- Wrapper modules (`ordito/*.py`): docstring, imports, constants / aliases, functions. Group public functions thematically, most important first; the simple form precedes its variants.
- Private helpers (check 8): one caller means immediately after it; several means after the last; cross-cutting utilities go in a trailing section. Never above the first caller.
- Kernel modules (`ordito/kernels/*.py`) invert the rule: a `@wp.func` must textually precede every kernel or `@wp.func` calling it. Mirror the wrapper's public order, place helpers immediately before their kernel, and a shared helper before its first user.
- Tests (`tests/test_<module>.py`) mirror the wrapper module's public-function order.

---

## 6. Documentation (Zensical + mkdocstrings)

```bash
uv run zensical build --strict --clean  # validate; --clean after docstring edits
uv run zensical serve                   # preview; restart to see docstring changes
```

- API pages come from `api-autonav`, one per public module. A new module needs a line in `docs/SUMMARY.md` and in `docs/reference.md` (module table, and the task index when it answers a common task) (check 28). Never use `gen-files`: Zensical ignores unsupported plugins silently.
- mkdocstrings templates are overridden in `docs/.overrides/mkdocstrings/`; layout CSS is `docs/stylesheets/extra.css`. Check rendering changes in the built HTML, not only the exit status.
- A build finishing in about 0.1 s with an empty `site/` is inotify exhaustion (exits 0); raise `fs.inotify.max_user_watches`.

### Docstring content

- The summary line says what the function returns, never the C++ call it wraps (checks 1, 3); attribution goes in `Notes` or `See Also`.
- An array entry (every `Parameters` / `Returns` / `Yields` / `Attributes` entry, and a `Trimesh` property summary) opens with its shape as a code span, then its meaning: ``` ``(3 * n_faces,)`` flat triangle index buffer. ``` A rank-1 length is a 1-tuple; no `Length-`, `Shape`, `Flat`, `Rank-1` (check 29). Spell sizes in full (`n_faces`); define a free size (`m`, `k`) on first use.
- Every public function and class ends its docstring with an `Examples` section: one fenced ```` ```python ```` block (never `>>>`) that imports what it uses, builds its own input (`od.creation`, a small literal) and sets no `device=`. It runs in a fresh namespace on each device, and a top-level `print(x)  # value` must print exactly `value` (`tests/doc_examples.py`), so print shapes, counts, booleans and floats rounded to the digits CPU and CUDA agree on. Guide pages under `docs/` follow the same print rule.
- No measured timing (ms, ratios, launch or byte counts) in a public docstring; state the claim in caller terms.
- No development-history narrative in `ordito/*.py` ("measured X, declined Y", "reverted", internal section references). Keep the behavioural fact; reasoning belongs in `kernels/`, `benchmarks/`, `tests/` or the reference files, which may state a ratio or crossover but not a wall-clock figure.

### Docstring syntax

NumPy-style, with mkdocs-autorefs syntax; Sphinx roles (`:func:` etc.) render as literal text.

| Target | Syntax | Example |
|---|---|---|
| Internal (`ordito.*`) | `` [`short_name`][fully.qualified.path] `` | `` [`face_adjacency`][ordito.graph.face_adjacency] `` |
| External with inventory (`trimesh`, `numpy`, `scipy`, stdlib) | `` [`fully.qualified.name`][] `` | `` [`trimesh.grouping.group_rows`][] `` |
| External without inventory (`warp`, `igl`) | double-backtick code span, no link | ``` ``warp.sparse.BsrMatrix`` ``` |
| Shapes, literals, C++ names, paths | plain code span | ``` ``(n_vertices,)`` ``` |

- Resolve internal refs to the fully-qualified path, even within the same module.
- Use `!!! note`, only in free prose (description, `Notes`, `Examples`), never inside an item-list section (check 25).
- After editing docstrings, `grep -rnE ':(func|attr|meth|class|data|mod):\`' ordito/` must return nothing.

---

## 7. Testing

Every new geometry function MUST have regression tests comparing against a CPU reference
implementation. `trimesh` is the default; §7.6 covers the other nine libraries.

### 7.1 Conventions

- Test file `tests/test_<module>.py`; import `trimesh.<module> as tm` and `ordito.<module> as od`.
- Use the `device` fixture from `tests/conftest.py`. A test names `device` only if it touches the
  device directly (`reportUnusedParameter` enforces it); one reaching it through a mesh fixture is
  parametrized anyway.
- pytest alone, never `unittest` (ruff `TID251`): `monkeypatch`, plain `assert`, `pytest.raises`,
  `pytest.warns`. A test that counts or intercepts launches or allocations patches both
  `ordito._launch.*` and the `wp.*` fallback.
- `np.random.default_rng(seed)` with a fixed seed per test.
- Upload a NumPy mesh with `conversions.numpy_to_warp(vertices_np, faces_np, device)`, never a
  local helper (`numpy_to_warp_uv` for `wp.vec2`, `warp_to_trimesh` for the inverse). A triangle
  soup `(n, 3, 3)` becomes an indexed mesh first: reshape to `(-1, 3)` with
  `np.arange(n * 3, dtype=np.int32)` as faces.
- Call `.numpy()` on Warp outputs inline, before the NumPy comparison; bind no intermediate.
- `np.allclose(..., rtol=1e-5, atol=1e-5)` for floats; `np.array_equal` for bool and int.
- Variable suffixes name the library: `_np`, `_tm`, `_wp`, `_igl`, `_pp`, `_pml`, `_o3d`, `_pv`,
  `_ml`, `_pmf`, `_p3d`, `_m3`. Avoid `got` / `exp`.
- A NumPy vector to a `wp.vec3` argument in a test: `wp.vec3(*array_np.tolist())`.

### 7.2 Devices and the two-process runner

`--device={auto,cpu,cuda,both}` selects devices for this process (`auto` is cuda if available).

- While developing: `uv run python -m pytest tests/test_<module>.py -q --device=cuda`.
- Both-device coverage is a two-process job: `uv run python -m tests.devices` (a CUDA pass, then a
  CPU pass with `CUDA_VISIBLE_DEVICES=""`), because CPU work is ~36x slower once CUDA is
  initialised. Never use `--device=both` on a GPU box for CPU coverage. Use it when a change is
  device-dependent by construction (`launch_tiled` kernel, `prefers_tiled_reduction`, a
  device-gated constant).
- CPU passes run under `pytest-xdist` (`--cpu-workers`, default 8); a CUDA run stays one process.
  A test must not depend on another test having run in its process.
- CPU is the deterministic oracle for byte-for-byte A/B; on CUDA any reduction-order change is
  noise.
- A test costing more than about 15 s on CPU wears `@pytest.mark.slow_cpu(<seconds>)`.
- A `launch_tiled` kernel's test pins `"cpu"` explicitly in a parametrize (the fixture returns
  `cuda:0` whenever CUDA exists). `python -m tests.devices --cpu-blocks` adds a pass running CUDA
  tile code on the CPU.

### 7.3 Mesh fixtures

Reuse `tests/conftest.py` fixtures (each returns `(mesh_tm, mesh_wp)`):

| Fixture | Use when |
|---------|----------|
| `icosahedron`, `icosphere`, `icosphere_coarse` | Easy closed solids; edge-case and sign tests only |
| `unit_box` | Exact 90° creases; crease/seam/dihedral tests |
| `cave_cube` | Hollow / multi-component shell |
| `hemisphere`, `half_torus` | Easy open surfaces |
| `boy_surface` | Closed, non-orientable, χ = 1 |
| `mobius` | Non-orientable with one boundary loop, χ = 0 |
| `bohemian_dome` | Closed genus 1, self-intersecting |
| `saddle_graded` | **Default open fixture** (`OPEN_MESHES`): graded disk, needles of aspect ~4 800, one rim; `saddle_graded_large_arrays()` for size-dependent tests |
| `sphere_irregular` | **Default closed fixture** (`CLOSED_MESHES`): degree 3-12, aspect up to ~300, mostly obtuse, scrambled order, rotated and off-origin |
| `sphere_irregular_hollow` | Solid with a cavity, two components |
| `torus_irregular`, `torus_irregular_holes` | Genus 1 with needles; the second adds three holes (`BOUNDARY_MESHES`) |
| `sphere_irregular_cap`, `sphere_irregular_band`, `convex_irregular_cap`, `convex_irregular_band` | Cut bodies with planar rims (bumpy / convex) |
| `sphere_well_shaped`, `sphere_well_shaped_open`, `torus_well_shaped` | Same surfaces with no needles (aspect ~6), for premises the needles break |
| `sphere_round`, `torus_round` | Exact unit sphere / torus in a known frame (`conftest.round_frame_coordinates`): analytic oracles only |

- Import the shared sets `CLOSED_MESHES`, `OPEN_MESHES`, `MESHES`, `BOUNDARY_MESHES`; keep a local
  list only for a genuinely different set, with a comment saying why.
- Keep the hardest fixture per class, not many easy ones. A test about topology names the fixture
  that has it. A test whose premise the hard fixtures break (Delaunay, convex, planar rim,
  `float32`-length paths, hard-coded counts) names a well-shaped one, with the reason beside it.
- The scrambled fixtures sit off the origin: probe at `center_mass`; analytic oracles use `sphere_round`.
- Do not hand-roll `wp.Mesh(...)` unless the case needs a bespoke degenerate mesh. Never construct
  a zero-triangle `wp.Mesh` on CUDA (§12.1); a single-triangle mesh reaches an "empty mesh" guard.
- Parametrize over fixtures with `request.getfixturevalue(mesh_name)`; allocate queries on
  `mesh_wp.device`.
- Do not use `trimesh.slice_plane` output as a reference input; assert the hole count first.

### 7.4 The parity gate: a benchmarked reference must be a tested reference

`tests/test_parity.py` fails when a benchmarked `(group, library)` pair is neither tested nor
exempted. The `benchmark(group=...)` name is the key. Both markers are stackable and take string
literals only; `uv run python -m tests.parity` prints the matrix.

```python
# tests/test_edges.py -- this test proves ordito agrees with trimesh for that group
@pytest.mark.parity("faces_to_edges", "trimesh")

# benchmarks/test_curvature.py -- timed, but the results are not comparable
@pytest.mark.noparity("pymeshlab", oracle="trimesh", reason="...why not comparable, with numbers")
```

- Where a reference computes the same quantity, one test must compare the two outputs; an invariant
  does not discharge it. Check that the reference really has the quantity (§7.6).
- Where no reference computes it, an invariant-only test is the honest answer. Its docstring says
  "Not a library comparison: <why none exists>" and what the invariant excludes.
- Classify every comparison in the docstring, written as `Class A`:
    - **A**: direct `np.allclose` / `np.array_equal`. The default. An answer equal up to how its
      elements are numbered is Class A too, through `ordito.equality`: `meshes_allclose`,
      `faces_equal`, `points_allclose`, `rows_equal` (sort each row first for undirected edges),
      `partitions_equal`. `atol` is a Euclidean distance and must stay under half the reference's
      closest point pair (`saddle_graded`: 1.4e-5).
    - **B**: equal after a named transform, still at `1e-5` (index map, unit fix, projection,
      `lexsort`, sign or gauge fix).
    - **C**: a derived scalar, set distance or statistic. Must name the bug class it excludes and
      record a mutation probe and its margin (threshold at least 3x the measured agreement).
      `fraction_within` bounds must fail under shuffling one side.
    - **D**: exemption, only for: not an independent implementation (`oracle=` required); a
      different algorithm with a measured disagreement; a parameter the reference lacks; an answer
      not observable in isolation; stochastic with no invariant; inputs where ordito is undefined.
      Not admissible: "awkward", "tolerance would be loose", any class-B situation.
- Check 19 accepts four labels: `Class [ABCD]`, `Not a library comparison`,
  `Ordito against ordito`, `Not a parity assert`.
- Never a parity assert: shape-only or `isfinite`-only; ordito compared with itself; a threshold a
  constant output would pass. A boolean assert is parametrized over inputs giving both answers.
  Ordito-against-ordito is legitimate for pinning two entry points where only one has an oracle.
- Check the comparison is not vacuous on its fixture: assert the reference's answer is non-empty,
  has its expected count, and is not constant (`np.unique(labels_np).shape[0] > 1`,
  `np.ptp(reference) > 1e-3`).
- A guard test bites only if you identify which assertion fails under the mutation.
  Mutation-probe boundary predicates with exact ties.

### 7.5 Shared helpers: check both modules before writing a private one

- `tests/comparisons.py` holds the comparison helpers (`lexsort_rows`, `assert_unordered_rows_equal`,
  `canonical_labels`, `same_partition`, `fraction_within`, `symmetric_chamfer`, `chamfer_two_sided`,
  `hausdorff_two_sided`, `sparse_allclose`, and more); `tests/conversions.py` the converters for
  every library. List them before writing a private one.
- Compare a sparse operator with `sparse_allclose`, never densified `toarray()` comparisons.
- `symmetric_chamfer` takes meshes, `chamfer_two_sided` drawn clouds; prefer the mean form over
  Hausdorff for distributional claims.
- `lexsort` is unusable on float coordinates with ties. For positions use a `cKDTree` match with a
  bijection check, or `hausdorff_two_sided`; keep `lexsort_rows` for integer index rows.

### 7.6 The ten reference libraries

- All ten (trimesh, igl, potpourri3d, pymeshlab, open3d, pyvista, meshlib, pymeshfix, pytorch3d,
  manifold3d) are hard test dependencies: import them plainly, never via `pytest.importorskip`.
  Aliases are pinned in ruff (`import trimesh as tm`, `import igl`, `import potpourri3d as pp3d`,
  `import pymeshlab as ml`, `import open3d as o3d`, `import pyvista as pv`, `from meshlib import
  mrmeshpy as mm` / `mrmeshnumpy as mn`, `import pymeshfix`, `import pytorch3d.ops as p3d_ops`,
  `import manifold3d as m3`).
- Threading decides how a ratio reads: trimesh, igl, pyvista and pymeshfix are single-threaded;
  meshlib, manifold3d (TBB) and pytorch3d-cpu are multi-threaded; only pytorch3d-cuda runs on the
  GPU.
- `manifold3d` is the library `ordito.boolean` ports (Apache-2.0, code may derive from it): its
  answers are compared array for array, `to_mesh()` order included. Its wheel can round one
  `float32` ulp away from its own source; its CSG is lazy (time a row through `num_vert()`).
- Licensing: nothing under `ordito/` may name MeshLib or promesh (check 21), except the method
  value `"meshlib"`; pymeshfix and pymeshlab (GPL) may be named in prose, but no ordito code may
  derive from their source.
- Before writing a test or benchmark against a library, read its section in
  `reference/reference-libraries.md` (traps that fail silently).

### 7.7 Where the reference put the answer

A reference that seems to disagree more often had its result read from the wrong place, or was
handed something other than what you thought.

- Ask what the reference was handed and whether it finished the job before reading a ratio.
- A reference's warning is usually about our input. Read the reference's source at the warned
  line, solve for the input that makes it fire, then assert that property on the buffer we passed
  (for example `face_nondegenerate_mask`), not `-W error::RuntimeWarning`.

## 8. Tooling and local validation

Ruff and basedpyright (configured in `pyproject.toml`) are the authority for style and typing. Run
them and the tests after any change to `ordito/` and before considering work done.

```bash
uv run ruff format ordito tests       # 100 columns, skip-magic-trailing-comma
uv run ruff check --fix ordito tests
uv run basedpyright                   # gate stays at 0 errors
uv sync --all-groups                  # full environment; a bare `uv sync` uninstalls test deps
```

### Ruff

- Ruff is the only linter and formatter; do not override it inline. No blanket `# noqa` for a
  selected rule; prefer a scoped `per-file-ignores`. The one standing exception is §1.6's kernel
  accumulator (`# noqa: UP018, RUF046`).
- `reference/` is excluded from lint and typing; never edit vendored code to satisfy a tool.
- `F811` misses a duplicate whose first binding is used: after a module merge, scan for repeated
  top-level names and confirm the test count is unchanged.

### basedpyright

- `ordito/kernels/` is excluded: do not make kernels type-clean or add `# pyright: ignore` there.
- Config is `strict` less the five `reportUnknown*` rules. Read the config, not this prose.
- No local Warp stubs: typing gaps are closed in `ordito/typing.py` (`odt`: `Kernel`, `BsrMatrix`,
  `CsrMatrix`, `has_blocks`, `as_dense`, typed `odt.bsr_*` views); the rest take a `cast`. Call
  `odt.bsr_*`, never `wps.bsr_*`, on an ordito-typed matrix.
- Type variables: a union argument solves no `TypeVar`; a function returning its argument's own type
  uses a `TypeVar` bounded by `wp.array` or an overload set. A dtype parameter is
  `dtype: type[odt.Block] = wp.float32`. Never put `float32` / `float64` overload arms ahead of a
  generic one. Forwarded-only values are `object`, not `Any`.
- Rank `Any` is the one deliberate `Any`: a parameter takes the `Any`-ranked `odt.ArrayNd*` family,
  a return keeps the `Literal`-ranked `odt.Array1d*` / `Array2d*` aliases. Allocate through
  `_launch.empty` / `odt.empty_1d`, not bare `wp.empty`; narrow a slice with `odt.as_dense`.
- Order of preference: a correct annotation or `odt` helper, then `cast`, then a scoped
  `# pyright: ignore[rule]` with its reason (in `_launch.py`'s hot path an ignore beats a `cast`).
- `reportPossiblyUnboundVariable` is never suppressed: initialize to `None` before the branch and
  `assert x is not None` at the use.
- `reportUnusedParameter` covers `tests/` and `benchmarks/`: a protocol-signature parameter is
  `_`-prefixed; a `parametrize` value used only as a label goes in `pytest.param(..., id=)`.
- An error is almost always a real bug: resolve it, do not widen the disabled-rule list.
- `tests/` and `benchmarks/` are checked at the same bar (`tests.conversions.warp_empty`,
  `tests/typings/pymeshlab`, `assert odt.has_blocks(...)`; a private helper exercised on purpose
  takes a scoped `# pyright: ignore[reportPrivateUsage]`).

### Dependencies

- Test and reference dependencies live under `[dependency-groups] test`; use `uv add --group test <pkg>`.
- `plans/` is gitignored.

### Version control

- Commit directly on `main` unless the user asks for a branch. Committing is an explicit request:
  finish the work, run the gates, commit when asked.
- An A/B against a prior revision uses a detached worktree, never `git stash` and never a branch
  checkout in the live tree (§15).

### Coverage

- `ordito/kernels/` is omitted from coverage on purpose. Never write tests to raise a
  kernel-module figure, and do not raise the floor to chase `device.is_cuda` branches.
- CI measures on a CPU runner, so CUDA-only wrapper code is excluded: an `if` requiring `is_cuda`
  by itself, a function every caller of which sits behind a CUDA test by `# cuda only` on its `def`
  (`exclude_also` in `pyproject.toml`). Never mark code a CPU test merely fails to reach.
- Coverage gates wrapper branches only; it says nothing about vacuous comparisons (§7.4).

## 9. Performance work: measure before you change

- Something suddenly slow is a Warp rebuild until proven otherwise (§15).
- A benchmark lands before the optimization; never restructure for speed without one timing the
  current implementation.
- Before proposing an optimization, grep the call site, constants, benchmark docstring and
  `reference/measured-facts.md` for a written decline.
- Attribute a cost with one direct measurement at the benchmark's own operating point and at more
  than one size. A share that falls as the input grows is a decline.
- Check whether the function graph-captures before reading device time (§15).
- Attribute a change only with an interleaved A/B in one session, using a detached worktree. A
  probe that instruments what it measures carries a do-nothing control arm.
- CUDA is the target: decide on the CUDA number, measure both devices, and keep the CPU path
  correct. Split a tuning constant per device when the optima differ (§13.2).
- A decline is a result: write it at the site with the number, and resolve every site the finding
  named.
- Count the launches a numerical-method change adds per iteration.
- Host traffic is gated: `-p benchmarks.census` counts every ordito row's launches, allocations,
  memsets, copies, readbacks, scans and sorts, and CI fails when a CPU count rises above
  `benchmarks/census_budget_cpu.json`. A change that moves them re-records both budgets
  (`--census-update`; `benchmarks/README.md`) in the same commit. On a shared GPU, decide a
  candidate on these counts first and on a quiet-box A/B second; `--census-report` dumps each
  row's launch sequence for finding fusion candidates.

## 10. Warp API reference mirrors

Warp function lists are mirrored under `reference/warp_api/`: `builtins.md` (kernel-scope
builtins), `warp.md` (Python scope), `sparse.md`, `utils.md`, `fem_linalg.md`.

- Before using an unfamiliar Warp builtin, sparse or utils function, `grep` these files to confirm
  name, signature and scope. `uv run reference/warp_api/warp_version.py` compares the version
  stamps with the installed `warp-lang`; `REGENERATE.md` explains how to re-extract.
- A name in `dir(wp)` missing from the mirrors is usually hidden on purpose. Introspect first:
  `warp._src.context.builtin_functions[name]` exposes `.hidden`, `.doc` and `.input_types`.
- Then check the quantity (storage class, precision), not the name. Adoption verdicts: §12.6.

## 11. Running long commands: never poll with `until`

- Benchmark suites and probes run for minutes. Run the command in the background and read its own
  output file when it re-invokes you; do not write a wait loop around it.
- `until ! pgrep -f <name>; do ...; done` never terminates (`pgrep -f` matches the polling shell's
  own command line), and `pkill -f` kills the shell the same way.
- If a poll is unavoidable, test a sentinel file the process writes on exit and bound the iteration
  count.
- Do not run a timing probe while `pytest` or `zensical` is running.

---

# PART II — MEASURED FACTS (digest)

Each line is a verdict; the numbers, dates, sites and declines behind it are in
`reference/measured-facts.md` under the same section number. Read that section before acting.

---

## 12. The Warp platform: bugs, quirks and version status

### 12.1 Memory safety — every failure here is silent

- A `wp.launch` without `device=` corrupts the host heap (it resolves to `cuda:0` while CPU arrays are freed under the kernel).
- An out-of-bounds kernel write on CPU is glibc heap corruption; range-check at the write. Debug mode (-O0) drops FMA, so exact-float comparisons move.
- A zero-triangle `wp.Mesh` corrupts CUDA allocator state (error 700 on the next allocation). Never build one on CUDA, tests included.
- Python-scope gather ignores a non-contiguous index view's stride (§3.4); `wp.copy(..., count=0)` copies the whole source; `wp.copy` into pinned memory is async with no event (use `_common.read_scalar`). `.numpy()` is not a sync on a CPU array.
- CPU work is ~36x slower once CUDA is initialised in the process (§7.2).
- **Streams:** a capture on the legacy default stream fails (`unknown stream`), and a blocking stream's recording is broken by any thread's legacy-stream work, so ordito records on a private non-blocking stream (`_common.scoped_capture`). Warp's current stream is one field per device for the whole process, not per thread: two threads in Warp at once corrupt each other; a process-wide lock around every call is safe (`docs/streams.md`).

### 12.2 `wp.launch_tiled` runs one lane per block on the CPU

- On CPU `wp.block_dim()` reads 1. `wp.config.enable_cpu_blocks` runs every lane but is 1.5-340x slower: a test oracle (`--cpu-blocks`), not a production path.
- Probe a lane-constructed tile (`wp.tile(x)` from per-lane values), not `tile_load`, or you will delete a correctness branch.
- Warp has no grid-wide barrier, no per-cell `HashGrid` entry point and no builtin node-by-node BVH traversal; node reads take `wp.func_native` over `wp::BVH` (`kernels/proximity.py`; re-probe the layout at each upgrade).
- `wp.tile_bvh_query_aabb` overruns its shared result buffer on leaves holding more than 4 primitives (every builder makes a depth-limit node a leaf whatever its size), dropping primitives and faulting inside the builtin. No `ordito/` kernel uses it: a walk of the nodes cannot drop.
- BVH `max_nodes` is a capacity and `num_nodes` is stale on a CUDA LBVH; never trust either field alone (`constructor_type` tells which holds; §12.2 of the reference file).
- A multi-launch `capture_while` body replays differently on CPU.

### 12.3 Numerics, casts and `wp.ref`

- Generic type-vars do not instantiate inside `wp.ref[...]`; `@wp.func` cannot be overloaded by name; `arr[i], arr[j] = ...` swaps raise. `wp.Scalar` does not instantiate for `wp.bool` (write the concrete bool kernel). Scalar arguments must match the input precision (`a.dtype(tol)`); literals in a generic `@wp.func` need `type(x)(...)`.
- FMA makes CPU and CUDA differ: never assume bit agreement, never substitute an algebraic identity inside a sign test that feeds a branch, and snap a distance within its own rounding to zero before branching on its sign (`predicates.plane_distances_d`). Do not disable FMA globally; a containment test that must not depend on the kernel around it is built unfused (`module_options={"fuse_fp": False}` on a `module="unique"` kernel), and a byte-identical or reference-matching rounding is pinned in a `wp.func_native` (`__fmaf_rn`, `__fmul_rn`).
- Exact orientation exists (`predicates.orient3d_sign` / `_f32` / `_from`, `orient2d_sign`): use it, not a tolerance, wherever a sign decides topology.
- Sum cross products about a point of the loop, never the origin (`predicates.newell_term`). Form area vectors, circumcentres and cotangents where they do not cancel, relative to the widest corner (`predicates.widest_corner_edges`, `triangle_area_vector`), never as a barycentric sum of positions; Heron needs sorted sides; float32 lengths cannot represent a needle.
- A degeneracy tolerance carries the units of the quantity it bounds (relative, not an absolute `1e-12` on a length^4). Heat fields scale as 1/scale², so absolute tolerances on them are wrong.
- Gate an angle near pi on the angle (`predicates.vector_angle`), not on its `float32` cosine.
- `mesh_query_point_no_sign` is inexact (~2e-5; its face need not be the nearest). NaN breaks `searchsorted(side="right")`.
- Kernel-scope unary minus is `T(0.0) - x`: a negative zero is the literal `wp.float64(-0.0)`.
- `wp.svd3` drops rotations under an **absolute** `1e-6` (`1e-12` in `float64`), so its bases are noise on a small covariance, and squares the matrix (~6e-5 off on a `float32` middle eigenvalue). A covariance takes `predicates.symmetric_eigen` (any scale, `float64` input at a tenth of the time), a general matrix `predicates.scaled_svd3`; test a fit at several scales. Moving `wp.svd3` into another kernel changes its CUDA result by ulps.
- **Float `atomic_add` and CUB's float scan are not run-to-run reproducible on CUDA**; integer ones, float `atomic_min` / `atomic_max`, `wp.utils.array_sum` and `bsr_mv` are. Hence §2.2's forms. NaN in `atomic_min` is device-dependent. A last-block ticket is taken on an `int32`, or on one component of a vector counter.
- Constant-cast and module-constant accumulator rewrites: §1.6.
- At Python scope `wp.int32` arithmetic costs ~10 µs and `//` raises; unwrap with `int()` (check 26).

### 12.4 Compilation, module hashing and import cost

- A generic kernel's lazy overload rebuilds its whole module; `wp.map` forks per call signature; Warp's own generic kernels do too (`array_cast`, `warp.sparse`): use `array.copyto` or `kernels/linalg.register_warp_overload`.
- `@wp.kernel` builds an `Adjoint` at import, so the lazy `__init__` is load-bearing; another module's top-level `import warp.fem` cancels a deferral (import it inside the function).
- Backward passes dominate cold compile (§2.6). Only host readbacks block graph capture.
- A tile `shape=` must be a plain integer; wrap typed constants in `int()` on the host.
- A launch's `block_dim` is a compile-time parameter of its module: a second width rebuilds the whole module, so a kernel launched at its own width lives in its own module (§2.10).
- **NVRTC 12.9 (`+cu12` Warp) miscompiles some `@wp.struct` kernel parameters for sm_120** (CUDA error 700). CI runs `cu13` and cannot see it. The `cu13` toolkit does the same more rarely, set off by an unrelated `@wp.func` in the module (`neighbors.warp_gather_box`): scan the cubins, not the PTX. The two Poisson iso-value term sums take `kernels/reduce.NVRTC12_STRUCT_TERM_OPTIONS`; after touching a struct-parameter kernel, run the PTX scan described in the reference file.
- **MathDx objects live in a cache no toolkit keys**: a kernel linking `tile_cholesky` / `tile_lower_solve` / `tile_matmul` can fail to link where two Warp builds share it. No `ordito/` kernel does since 2027-01-01; a new one takes a module of its own and a repair of that cache (the reference file).
- A cold CPU build of all kernel modules is ~200 s on 1.19 (vectorization); `cpu_compiler_flags` is per module and changes the hash.
- `ordito.precompile` builds ahead of time with no GPU (`wp.compile_aot_module`), one module default `block_dim` at a time; details in the reference file.

### 12.5 `warp.sparse` and `wp.Volume`

`nnz` is a capacity (§3.7).

- `bsr_mm` returns a structural superset (explicit zeros) that inflates chained products; `bsr_mm`, `bsr_axpy` and `bsr_set_transpose` read the `nnz` field.
- `bsr_mv` takes one vector on 1.19; from 1.20 it takes a contiguous `(k, n)` batch (`algorithm="columns"` shares row reads), so a batched use needs a 1.19 fallback. Unwritten `(0, 0, 0.0)` triplets all accumulate on one entry (9-32x): point them out of range.
- `TiledDot` takes an O(n) per-block reduction under `batch_offsets` with `batch_count > 1`; `linalg._BatchedCg` avoids it.
- `cg` at `check_every=0` records a graph per call; it resolves an omitted `atol` to `tol`, so a tiny `||b||` returns zero iterations. Always pass `atol=0.0`. On 1.19 a CPU solve at `check_every=0` runs to `maxiter` (500 iterations for a 17-iteration system; fixed in 1.20, GH-2222), so `linalg._supported_check_every` gives a CPU `wpl.cg` the host cadence there.
- `allocate_by_voxels` and `Nanogrid` work on CPU; an empty point set raises. A one-`atomic_cas` table beats `allocate_by_voxels` 1.3-3.2x.
- `get_voxels()` order is leaf-major: lexsort before comparing. NanoVDB centres voxels on integers: pass `translation = origin + 0.5 * voxel_size` or cells are off by one.
- `get_voxel_count()` is a capacity; use `get_active_stats().voxel_count`. `rebuild()` does not pay.

### 12.6 Warp builtins: adoption verdicts

- **Adopted:** the winding number of a mesh built with `support_winding_number=True`, for a few signs beside one or a huge open boundary only (`_common.inside_by_winding`; `mesh_query_point_sign_winding_number` silently returns parity on an unflagged mesh; O(faces) a query on long thin triangles); `bvh_query_sphere` (not for a radius equal to the grid cell); BVH leaf size 1 for ball queries; `mesh_get_bvh`; `volume_index_to_world`; `delaunay_edge_flip` above 2**19 points; `sparse_marching_cubes` above a lattice-size gate on closed input; `wp.Mesh.points` assignment as a refit (`Trimesh.with_vertices(refit=True)`).
- **Rejected:** `intersect_tri_tri` (not scale-invariant); `closest_point_edge_edge` (float32, worse); `sample_unit_hemisphere_surface`; `norm_huber`; `tile_arange`; `volume_voxel_count` (capacity); `dense_chol` family; `tri_tri_adjacency` for `halfedge_twins` (test oracle only); `swept_volume_mesh`.

### 12.7 Upgrade discipline

The bugs above (zero-triangle mesh, CPU one-lane tiles, `tile_bvh` overrun, `wp.ref` generics, `bsr_mm` superset, stale `nnz`) all persist on 1.20 (re-probed 2026-12-02; GH-2181 fixed the tile walk's node stack, not the result buffer the overrun is in); re-probe them and every tuning constant at each upgrade (the `upgrade-warp` skill). Verification defaults to a false pass: `compute-sanitizer` that instrumented nothing prints 0 errors (expect ~10x slowdown), and `capture_while` sites skip the graph path when `wp.is_conditional_graph_supported()` is `False`. Gates: full suite, `basedpyright` 0 errors, `zensical build --strict`, unchanged `tests.parity` pair count.

---

## 13. The cost model (RTX 5090)

### 13.1 Host-side, per call

Measure `n` calls between two syncs and divide; a sync inside the loop drains the mempool (up to 14x wrong). The lever is allocating less; a cache holding memory across calls is rejected.

| primitive | cost |
|---|---|
| `wp.launch`, flat in `dim` | ~12 µs (`_launch.launch` 4.5-6 µs) |
| the same on the CPU device | 7-15 µs (`_launch.launch` 1-3 µs) |
| each launch argument | ~1 µs; generic kernel +12 µs |
| `wp.empty` / `wp.zeros` / `wp.copy` | 6 / 9 / 4.5 µs |
| `array_cast` / `array_sum` | 21 µs / 40 µs (avoid) |
| cached `wp.map` | ~11 µs above the kernel |
| readback | ~0.1 ms queued, 14 µs isolated |
| replayed graph kernel | 1.2 µs |
| small `.numpy()` / `_common.read_values` | ~27 µs / ~9 µs |
| `wp.array` slice / `_launch.view` | 4.2 / 1.05 µs |
| small-pattern native fill (`_launch.pattern`) / 2-element upload | 8.2 / 11.7 µs |

- Warp-typed values at Python scope are slow (`wp.int32` arithmetic, Warp-typed slice bounds, `wp.length`, vector arithmetic: 4-40 µs against under 1 µs in plain Python). Unwrap with `int()` / `float()` (check 26).
- **Peak memory costs 3.4 ms a GiB** (plus 0.1 ms a call) at Warp's default mempool release
  threshold, half of many `lucy` rows: lowering a call's peak is a speed-up there. Raising the
  threshold within a call gains nothing. An A/B whose worker holds the pool warm hides this: time a
  memory change at the default (`TRIM=1` in the sweep's worker). A table most callers drop gets a
  keyword that leaves it out (`query_nearest(return_distances=False)`, 0.84-0.95x on `lucy`).
- **NumPy's LAPACK wakes every BLAS thread** (`eigh` from 26 rows, `svd` 46, `inv` / `solve` / products ~128), and they
  spin for ~100 ms after it returns, slowing every host step of the call and of the next: a host product or
  factorization inside a loop runs under `linalg._single_threaded_blas` (`eigsh` 30 -> 22.5 ms). A/B arms
  interleaved in two processes disturb each other the same way.
- A device reduction costs 0.1-0.3 ms flat; a readback wins below ~200 k `int32` elements (1 M `bool`).
- Small constant tables cost more passed by value as vector arguments than uploaded. The creation builders are host-bound (NumPy / Python per-op overhead).

### 13.2 Device-side access and tuning constants

- `wp.tile_sum(wp.tile(x))[0]` is a block-wide barrier (~0.13 µs at 32 lanes, ~0.35 µs at 64-128).
- A single-address atomic serializes the launch: lane partition, `wp.tile_sum`, one guarded commit per block at `kernel_reduce.blocks_1d(n)`. Do not convert a conditional atomic.
- A CG round's cost is its block count, not its mat-vec (`CG_CSR_TARGET_BLOCKS = 512`, `CG_TARGET_BLOCKS = 2048` for the `float32` Poisson bands); re-probe at an upgrade.
- An append-only list whose order decides nothing takes `kernels/array.append_slot`; where most warps
  of a launch past a few million threads append, `append_block_slots`, one atomic a block (one
  address takes ~0.7 atomics a ns: 7.7 of a 9 ms launch); a read before `atomic_min` (`array.atomic_min_unless_below`) pays only where many threads hit one slot.
- **`float64` runs at 1/64 of the `float32` rate**: put a `float32` filter with a rigorous bound ahead of a latency-bound chain (`predicates.orient3d_filtered_f32`); take constant divisions out of a wide integrand's loop (`reduce.store_folded_sum`); table a long row's `float64` transcendentals across the device first. A ring sum of `float32` terms stays `float32`, taken relative to the ring's own vertex: a `float64` accumulator alone doubled a ring kernel (`kernels/smoothing.equal_area_position`, `ring_push`).
- **A small serial `float64` chain is one warp's, counted in dependent operations**: one costs 54 cycles, a
  warp instruction 16 to issue whatever its lanes, and the SM's warps share that, so more of them gain nothing.
  Pass values through shared memory and `__syncwarp` (a shuffle a value synchronizes the warp every time), seed
  roots and reciprocals in `float32` off the mantissa. A 16 x 16 Cholesky with its inverse 12 -> 7 us
  (`kernels/cholesky._INVERT_DIAGONAL`).
- **A `float64` sum of products of `float32` offsets is carried in two `float32`s**
  (`predicates.add_offset_product`, ~2**-44 of the terms; the point-cloud frames 0.58x on `lucy`), the
  CPU summing in `float64`. It pays where the `float64` arithmetic is the time: forming the stars'
  projections so gained nothing, their time being shuffles and loads.
- **A whole chain of `float64` that is a kernel's time runs in the same carried pairs**
  (`predicates.carried_sum`, `carried_product`, `carried_reciprocal_root`, ...; Meyer's curvatures
  0.14-0.6x, with no table a face and no pairing, equal to `float64` after rounding). Probe it by running the
  kernel in plain `float32` first: 90 % of its time went. Scale each item to its own size by a power
  of two, sum angles as the argument of a product of `(cot, 1)`, and leave the rare cases (faces of
  no area, rims, told by a signed hash a vertex) to a second pass inside the `if` they need. The same
  hash halves an edge walk: where it is zero each edge leaves the vertex in one face.
- **An evaluation about the point it stands at has fewer sums**: with every sample's offset taken from
  the current position, a fitted function's third-order moments are symmetric and its own terms in the
  position vanish (`kernels/curvature.apss_principal_curvature`, 105 sums a sample -> 75 and four
  passes -> three; with the pairs above 0.31-0.59x, on top of one list a point).
- **A vertex pass over its edges needs no pairing of the mesh**: every face on an edge at `v` is in
  `v`'s row, so its ids in registers find the other face (`kernels/curvature.ring_edge_partner`; with
  `carried_angle` and no face table VTK's curvatures 0.2-0.6x, normal cycles 0.36-0.73x).
- **A `float64` chain divides by no scale**: over a power of two near the size, exact, every division
  by it is a product (`predicates.symmetric_eigen`, 18 divisions gone, `point_frames` 0.63x on `lucy`).
- **A dense fit sums each distinct moment once, carried, and solves by `L D L^T`**
  (`kernels/curvature.quadric_fit`, 0.23-0.5x of point fits, 0.6x on the CPU; well-conditioned values
  bit-identical): `ata += outer(r, r)` sums 25 entries of 12 moments, and a small `float64` Householder
  with an explicit `Q` is hundreds of operations and most of the kernel's registers (168 -> 99). A
  small pivot goes to the `float64` sums and the reflections in place, so what is singular is unchanged.
- A fused term sum's fold width follows its term's latency: a dependent-load term takes a narrower `TermSum` (`tiles_per_block`), a fold over CSR rows `kernels/reduce.spanned_blocks_1d`.
- A tile kernel whose reduced extent is under one tile loses ~49x; clamp with `reduce.block_chunk`.
- A hot unrolled walk over a 2-D array's columns reads them off a row base formed once (`kernels/clustering.row_coordinate`; `arr[i, c]` re-forms the address per element), on CUDA in 16-byte quads two rows a trip (`row_quad`, 0.24x); the CPU keeps scalar loads (quads spill).
- Lanes appending to a few keyed lists walk the warp's keys in order, one ballot a key (`reduce.warp_min` + `array.append_slot_if`): 0.29x, against 0.47x for `__match_any_sync` peers.
- Pack same-dtype quantities into one vector tile (`preserve_type=True`) for one barrier.
- Pack `(minor, major)` sort keys against `_launch.key_radix(bound)`, a power of two, where the key
  values are only compared or unpacked: the host sort 0.65-0.9x, CUDA indifferent.
- Tuning constants are per-device (CUDA long strided slices, CPU short: `ITEMS_PER_SLICE_CUDA = 128`, `_CPU = 32`). Sweep both devices and more than two values.
- Reproducibility costs 2-15 µs a launch or scan: over 10 % of a 15-100 µs call, which is why the setting can be switched off.

---

## 14. Kernel-shape verdicts

Each bullet names a shape that was built and priced. Grep `reference/measured-facts.md` §14 for
the helper or site named before building anything similar.

**Occupancy and launch shape**

- **Block-per-item** wins only when the outer dimension alone starves the device (§2.3; `obscurance`, `shape_diameter`, `farthest_point_sample`). A one-walk least tangent radius was refuted.
- **Register-blocking outer items** wins for `(item, slice)` reductions; choose W per launch so the grid keeps about `1 << 17` threads (`RegisterBlockedTable.slice_count`); a target past a kernel's optimum loses.
- **A dense `float64` factorization runs a 64-lane block a 16 x 16 tile**, panels in shared memory, four entries a lane in
  registers (0.45-0.7x of a thread a 4 x 4 tile or an entry). Sum a tile's products and subtract once: subtracting
  each from the target rounds at its size, and cost a triharmonic solve a digit.
- **A chain of short dependent launches is one launch of blocks that stay** (`kernels/cholesky.factor_level`, a
  refactorization 0.76-0.88x of a launch a step): tiles off a ticket in an order where each needs only earlier ones, a
  count of finished tiles a row polled where it is read, one block walking each critical chain where there are few. A
  wait sleeps (`__nanosleep`), helpers leave a walker's SM, and never all of them: bound the leavers by the launch's
  blocks, or a busy device that packs them on few SMs waits forever. Registers decide (164 for 140: 1.2x).
- **What only orients or orders a later step is formed in `float32` about a point of its own group**, and a 3 x 3
  symmetric matrix's first direction is six squarings, not an `eig3` (`kernels/cholesky.principal_axis`; a
  dissection's depths 0.45x). Groups halved in place keep their holes: the next pass over the range tests each
  item and the sort drops it, where a relabel, a scan and a compaction did.
- **Pointer-chasing tree walks** run faster with fewer warps resident, gated on query count (`kernels/neighbors.DESCENT_WIDE_BLOCK_DIM`); check a new walk at two widths, and time it on the device (5x by loop spelling).
- A grid-strided front kernel's width follows the count the last readback gave
  (`reconstruction._bpa_grid`), never the list's bound; a retry whose answer depends on a
  neighbourhood waits for a stamp on it (`ball_pivoting.seed_region_changed`). Count repeated work
  on the largest mesh: `bunny` hid both.
- Per-source graph walks whose sources overlap share one local copy of the graph a block, sources
  in Hilbert order within their chunk (`bfs.shared_patch_build`; geodesic balls 0.38-0.76x); a
  block whose patch fails takes the plain walk, never halves. Balls clipped at their row read off
  a truncated patch under a certificate (`bfs.certified_ball_collect`, 0.27-0.73x), and the
  sources it leaves go to the plain walk a warp each. Where the walk's own test can be made on the
  patch (a geodesic ball's distance), no certificate is needed, only the patch's cut noticed
  (`bfs.truncated_patch_collect`: 17 % left where 60 % were, `relax_approx` 0.57-0.65x more), and
  a sampled count of small faces picks the form before the first chunk (`_CertifiedBalls.expects`).
- A relaxation that moves as a front over millions of nodes runs off a list of touched blocks,
  confirmed by the plain pass (`kernels/graph.envelope_listed_blocks_pass`); size-gated.
- **A replayed round over a mesh whose front is narrow lets each warp skip its 32 faces**: the mesh
  renumbered along a Hilbert curve, a stamp a patch of 8 vertices, a warp a launched block
  (`kernels/heat.fast_marching_pass`, 0.34-0.8x at every size, bit-identical); 256 faces a block gave
  half of it.
- **Costly work on a lane's few marked slots runs before its scan, by slot index**, not in the scan
  under `if marked` (`kernels/reconstruction.local_fan`, 0.38-0.53x): in the scan, a warp runs it at
  every slot any lane marked.
- **Neighbouring queries gather their common neighbourhood once a warp, into shared memory, and test
  it there in lockstep** (`kernels/neighbors.shared_nearest_kernel` over `warp_gather_box`; the k-NN
  0.35-0.7x from 17 neighbours): marks a bit a point, then every lane sorts its own marks. It
  needs about as many queries as points, in the search order; what does not fit goes to the runs.
- **A register row sorts one 32-bit key an entry**, a quantized distance over the entry's slot, by a
  Batcher network, and reads the true distances back as it writes (`neighbors._shared_box_snippet`,
  0.72-0.9x from 20 neighbours, 115 -> 67 registers at 32 slots): entries that share a key are put
  right at the write, and a row it cannot settle goes to the exact path.
- **Few, far or left-over k-nearest searches walk runs of boxes, a warp a query**
  (`kernels/algorithms/box_runs.py`, `neighbors._nearest_in_runs`, 0.05-0.9x): points in Hilbert
  order in runs of 32, a warp testing 32 children at once, the row a slot a lane, so an insert is
  one shift. It needs no radius, no grid and no tree, and strays cost it nothing. Many queries on a
  large cloud stay with the shared pass above.
- **A space-filling order over a bounding box is no order for a cloud with outliers or a clump**: most
  points share a few cells of its 30-bit lattice, and what is built on it (runs of boxes, a warp's
  shared neighbourhood, the runs or the tree over a mesh with a stray far part) reads them all.
  `_common.robust_curve_order` places it by sampled quantiles, at no cost (0.8-1.0x on even inputs,
  to 0.01x on such ones): evenly over the bulk for work a warp shares, at the quantiles (`even`) for
  runs of points; a face order takes `kernels/array.trimmed_curve_code`. A grid walk has the same
  cliff in its cells: count what a row reads and hand it over (`kernels/neighbors.CROWDED_WALK`).
  Price a search on such clouds, not on scans alone.
- **A fold over the balls of many queries streams a warp's common box through a 64-point shared
  buffer** (`kernels/neighbors.warp_ball_box`, order and gate `_common.warp_ball_order`; 0.05-0.9x,
  bit-identical): every new hash-grid ball fold takes it beside its one-query walk. Its loop is
  lockstep, so sum in integers, not `float64` (`kernels/points.plane_offset`).
- **A latency-bound kernel at 129-170 registers launches in 128-thread blocks** (three fit an SM
  against one of 256; the 32-48-slot k-NN rows, 0.79x); read `wp.get_cuda_kernel_properties`. A
  k-NN query pays for its row bucket, not its `k` (`kernels/neighbors.KNN_ROW_BUCKETS`).
- **Few serial queries take a warp each** (`_launch.walk_lanes`; every closest-point, ray, ball,
  box, k-NN and tangent-sphere launch): 0.2-0.6x at 2 000 queries, 0.35-0.8x at 10 000, par past
  the thread budget, answers unchanged. A `wp.map` over a walk cannot spread: make it a kernel.
  Nearest searches of a tree past ~8 M items want still fewer walks resident
  (`_common.search_order_and_spread`, 0.41-0.93x on `lucy`), but only scattered ones; collecting
  walks and rays lose.
- **A warp sharing one walk holds a candidate a lane and tests them together** once each lane has one
  (`kernels/algorithms/face_crossing.py`, 0.12-0.35x); tested at the hit, the lockstep walk
  serializes them again.
- **A DP whose cells wait on other rows' cells runs as one launch, a block a row**, taken from a
  ticket, each cell its own flag in its sign bit and polled where it is read
  (`kernels/holes.fill_dp_rows`, 0.44-1.0x a launch a span, replayed or not). A progress counter
  behind fences cost 1.6x of it. A rim that wraps is unrolled over two turns, so no row waits on one
  not yet handed out (`serial_fill_dp_rows`). Where no bound prunes the candidates, a row fills four
  cells a pass over the candidates that read only older cells, and takes the few that read fresh ones
  a cell at a time (`fill_dp_area_rows`, 0.5-0.7x).
- **A sweep whose answer a cheap test can prove useless is not run** (`kernels/holes.flag_steep_loops`:
  a rim edge past the tilt limit forces a rejected triangle, so the loop goes straight to the fallback;
  with the line above `refill_region` 54 -> 26 ms on `lucy`). Look for it wherever a pass can end in a retry.
- **A DP cell with few dependent-load candidates takes a warp, a lane a candidate**
  (`kernels/holes.serial_fill_dp_rows`, 0.41-0.83x a call), while the cells are short of threads.
- **A lattice whose nodes each search a tree is launched by bricks** of `4 x 8 x 8` nodes a block
  (`kernels/array.lattice_brick_node`, 0.35-0.9x), its searches past 256 k nodes and 512 k faces
  bounded by one a `4**3` cell (`_common.lattice_signed_distance`).
- **A thread that evaluates a neighbourhood many times in nearly one place walks once**, for the ball
  widened by a small margin, into a 48-slot list of its own, tests each evaluation off it and walks
  again only past the margin (`kernels/curvature.list_samples_near`, 0.29-0.55x, 0.55-0.69x on the
  CPU, bit-identical); an overflowing list goes back to the walk in the same loop.
- **Cooperative BVH walks** pay only with few concurrent queries; do not re-run the tree-wide sweep.
- A search that tests many balls inside one neighbourhood gathers its points once into the block's
  shared memory and tests there, where a grid walk a ball was most of it
  (`ball_pivoting.gather_pivot_box`, 0.25x on `lucy`); a ball the gather does not provably cover
  still walks. Count what a re-validation repeats: a test of fixed geometry need not run again.
- A lone serial hash-grid walk splits across a warp (`kernels/neighbors.warp_grid_chunk`) only where few walks run; many short walks side by side lose.
- A walk with costly candidates leaves its traversal loop with one candidate a lane (`kernels/proximity.nearest_offset_within`).
- A counted-then-written walk with costly candidates decides each candidate once, a thread a candidate (`kernels/boolean.decide_edge_candidates`); where the walk is the cost it stages instead (§2.3), declined where the walk is no share of the call.
- A per-point `float64` neighbourhood chain runs a warp a point, a neighbour a lane, its serial part (a frame) in a pass of its own. Its keys and drop tests are `float32` with a certified bound, `float64` only where two are too close, and every certain drop is taken in one round, the serial order replayed only where a slot stays undecided (`kernels/points.local_triangulation_stars_warp`, 0.33x).
- A one-thread serial walk of dependent loads on CUDA data runs on the CPU device (`boolean`'s collapses, long polygons); move only used prefixes.
- Independent per-item iterations collapse into one in-thread loop (`max_tangent_sphere`), kept out of a kernel holding another long walk.
- **Tile solves** win for K >= 16-32 only; the dense K = 5, 6 solves stay.
- **Shapes that lose:** a line-per-thread lattice pass absorbing a cell-per-thread one; a serial walk storing gathered values instead of indices; a per-face edge marker instead of a per-edge one.

- **A greedy pass in a fixed order runs on the device by deterministic reservations**, the answer
  the serial pass's (`kernels/remesh.decimate_reserve`, `remesh._decimate_rounds`; `simplify`
  320 -> 18.5 ms at 983 k halfedges): each pending item bids its rank on the vertices it writes
  and commits when no lower bid stands in what it reads. Host thread below `1 << 14` halfedges.
  Filter a `float64` decision in `float32` first: it was 85 of 100 µs a sub-round. A greedy
  matching needs no bids: an edge that is the first open one of both its faces is in the serial
  answer, and scattered costs finish in 3-4 rounds (`kernels/remesh.pair_quads`, 114 -> 0.03 ms).
- **A few searches of a mesh with no tree yet build no `wp.Mesh`**: faces in Hilbert order, boxes over
  runs of 32, of 32 runs, ..., and a warp a query testing a node's 32 children at once
  (`kernels/proximity.closest_face_in_runs`; `closest_point_on_mesh` 0.13-0.8x, `lucy` 58 -> 7.4 ms).
  The build is a sixth of `wp.Mesh`'s and the walk 5-7x shorter for far queries; thousands of near ones
  a mesh this shape wastes the lanes of. Try it wherever few long walks hold a launch. A lattice takes
  it to a node a face where its searches are capped (`levelset._band_field`, 0.3-0.9x).
  A curve needs no order of its own (`kernels/polyline.distance_to_segment_runs`, 0.03-0.7x of the whole
  product from 3 072 segments and 4 096 points; one thread a query on the CPU, 0.02-0.4x from 128): a pruned
  search declined with a thread a query is worth another look with a warp testing 32 boxes at once.
- **More searches of a mesh handed no `wp.Mesh` still build none**: Morton keys of the box centres, one
  sort and one bottom-up pass that writes the packed rows itself (`_common.linear_tree`; `lucy` 31 -> 7
  ms, `dragon` 0.81 -> 0.34; whole calls 0.22-0.95x). A kernel takes the tree with a null mesh id, so it
  must not touch Warp's mesh; one whose answer depends on the face named among ties keeps `wp.Mesh`.
  A box query about the answer runs on the tree too: a pseudonormal's faces about a feature
  (`packed_tree.packed_tree_feature_faces`, signed distances 0.25-0.9x).
  Past `3 << 18` items the leaves are listed first and the climb starts from them, the same tree in
  two thirds of the memory for faces and under half for points (`_common._tree_leaves`, `lucy`
  0.77-0.96x); fixed runs of sorted items as leaves lost 1.4-3.4x.
- **A run of hundreds of steps of a microsecond's work each is one block that stays on the device**, a
  barrier where a launch ended and its state in one static `__shared__` table (`wp.func_native` for the
  address, `wp.array(ptr=...)` in the kernel; 48 KB with the block's tiles): 3-8 us a step against
  14-19 replayed (`kernels/clustering.emeans_block`, 0.31-0.92x; state in global memory gave half of
  it). Sums in integers at one scale make it bit-repeatable at no cost.
- **A mesh against itself is one walk a warp of tree-adjacent faces, each pair met once**
  (`kernels/algorithms/face_crossing.py`, 0.1-0.65x, `lucy` 139 -> 15 ms; two meshes take the same walk,
  `_common.crossing_pairs`): a lane passes over subtrees that end before its own face, a `float32` separating axis with a certified slack settles nearly
  every pair in place, and `float64` decides the listed rest a thread a pair. No table a face.
- **A solve whose every entry is wanted to its own size runs by overlapping patches**, a block a
  patch, `float32` inside against a `float64` residual (`kernels/algorithms/patch_relaxation.py`; the
  heat diffusions, 0.31-0.89x); a row already settled enters its patch's right-hand side as zero, and
  a trial solve sorts out the operators whose patches are too ill-conditioned (factor those at once).
  A patch lists the patches it reads and answers at once while none has written since it settled
  (0.75-0.9x more on 164 k vertices, the same iterates).
- **A nearest-point search of a cloud builds no `wp.Bvh` on CUDA** (`_common.searched_cloud`,
  `kernels/neighbors.nearest_point`; 0.26-0.9x from 3 k to 14 M points, 0.002x on a clump or
  outliers, whose Warp build alone takes 140-450 ms): the points in `robust_curve_order(even=True)`, 8 a leaf,
  one bottom-up pass, the walk shared by the warp's last lanes. It also hands over the order for a
  search from the cloud itself. Both directions of a pair are one launch at every size
  (`_common.nearest_both_ways`), which retired the grid seeded by the forward answer.
- **Many walks of one tree take a copy of it laid out for them** (`_common.ray_tree`,
  `kernels/algorithms/packed_tree.py`): both children's boxes in the node, the leaves' positions in
  tree order. The ray bundles 0.27-0.87x with the same values; from ~10 M bundled rays eight
  children a node, small subtrees rebuilt by surface area (`wide_tree.py`), 0.46-0.95x more. A new
  ray kernel is built for the three layouts by `kernels/ray.by_tree` and picked by what
  `_common.ray_tree` returns.
- **A gate on building a structure a mesh sizes is priced at Warp's default pool threshold**, where the
  pool gives the memory back at every call: the tree copy's, set with the pool held, cost near queries of
  `lucy` 11 ms for 0.3 (`_common._POINT_TREE_SQUARED_FACES_PER_QUERY`). Number only the rows a walk reads
  (`kernels/algorithms/packed_tree.mark_opened_nodes`, 0.64x of the bytes).
- **A ray bundle's block is no wider than its rays** (32 lanes to 32 rays, else 64; 0.6-0.9x), and
  lanes that finish do not take rays from a shared pool: 1.3-1.6x, though half of them idle.
- **The last lanes walking in a warp have their walks shared by all of it**
  (`packed_tree_closest`: subtrees dealt out, the reached distance pooled after every node, a place
  key keeping the serial walk's tie order): closest-point calls over a held mesh 0.14-0.9x from 256
  points. A lane with no item must reach the same call, asking for `proximity.no_point()`, never
  return early. New closest-point kernels bind `kernels/proximity.closest_face` with
  `_common.point_tree`. Every lane must reach each collective: `a && f == __reduce_min_sync(...)`
  skips it.
- **Too few queries to repay a copy of the tree share their walks over Warp's own nodes**, in a kernel of
  their own (`packed_tree.mesh_tree_closest`; held-mesh calls on `lucy` 0.12-0.47x to 64 k points). Not
  one kernel for both trees: two walks in it took 78 registers to 88-98 (two blocks an SM for three,
  1.1-1.37x), one walk choosing its reader a node cost the bulk calls 1.06-1.11x.
  A search that then signs its distance wants the copy sooner, its second walk running there too
  (`_common._IN_PLACE_SIGNED_MOST_QUERIES`; at the plain search's gate uniform points lost up to 1.8x).
- **A rounding that must match another routine's is pinned, not left to the compiler**
  (`packed_tree._PINNED_WEIGHTS`): which product of a dot is fused follows the code around it, so a
  walk rebuilt from the same expressions named other faces among near ties. Diff the two PTX files to
  find the order, and hold the walk to Warp's own query in a test kernel, not to another walk of ours.
- **A nearest search by a distance `float32` cannot decide lists the faces that may win in one shared
  `float32` walk, then measures them** (`packed_tree.packed_tree_near_faces`, 0.09-0.6x of a walk
  that measures as it goes; over runs of faces a lane holds one,
  `kernels/reconstruction.nearest_meshlab_face_listed_in_runs`, 0.5x): the bound is the least of
  `g . (v - p)` over the corners, under the distance for any unit `g`; a least measure past the
  list's margin asks for a wider list.
- **A parity vote counts its crossings over the same layout** (`proximity.inside_parity_vote`, 0.41-
  0.76x; `ray.contains_points` through `_common.vote_tree`).
- **A tree walk pops in one place, after its leaf**, not wherever a node has no near child: 0.7-0.8x
  of the tangent spheres (`kernels/algorithms/packed_tree.py`, `_CLOSEST_ALONE`).
- **The rows a `float32` filter leaves to `float64` get a launch of their own** past `1 << 18` rows
  (`kernels/remesh.list_delone_flip_rows`, `append_block_slots`; `flip_to_delaunay` 0.4x): 5-17 % of
  the rows sat in 77-96 % of the warps. Then certify the other answer in `float32` too: with only
  near-ties left, `float64` in place costs nothing (`valence_flip_candidates` 0.11x).
- **A costly walk that few of a launch's items take is launched over those items**, by an index they
  already have (a vertex's least halfedge) before a compaction (`kernels/remesh.distribute_tangents`,
  a halfedge -> a vertex: 7.9 -> 1.5 ms).

- **A pass that needs a few of a mesh's edges lists them, and sorts the list, not the mesh**
  (`remesh._listed_long_region_edges`, `_listed_scale_attribute_edges`; 0.1-0.85x from `1 << 18`
  faces): append the wanted keys, mark their endpoints, and let every other corner find in the marks
  that its edge is not listed. A row 0 that stands for all the others keeps the consumers' tables.
- **A serial host pass over a mesh with little to do takes the piece around its work, not the
  mesh** (`_solid._remove_degenerates_in_piece`, a Boolean's cleanup 180 -> 10 ms): cut out in
  index order, its cuts closed so no walk leaves the arrays, and dropped for the whole mesh where
  an edit came near a cut. Cut from records the device already holds, the piece is all that is read
  back (`_serial_mesh._rim_smooth_piece`, 79 -> 11 ms on `dragon`).
- **A solve or refinement of a region of a large mesh runs on the faces about the region**
  (`_common.mesh_piece`; region smoothing 0.2-0.7x, `subdivide_region_to_size` 0.28x on `lucy`,
  bit-identical): cut in index order with one ring to spare, and whatever hashes or breaks ties by a
  vertex number reads the mesh's number from a names table. Only what holds no table a mesh sizes: a
  claim table shorter on the piece gave other flips, so the gate sits where both are the same size.

**Host loops, capture and readbacks**

- **Graph capture** wins when a launch sequence repeats identically (break-even ~2 replayed rounds), loses on once-through and short loops. The body may not allocate. Replays past a fixpoint cost full device time: replay one round a read unless each launch returns first on an idle flag. A captured path needs a plain-loop CPU sibling.
- **A `capture_while` loop of short rounds runs several rounds a test**: a test costs ~3.4 µs on the device, a
  round's launches that return first on a cleared condition under 2, and recording a launch pair ~23 µs of host
  time. So 4 rounds a test for a loop replayed often or long, 2 for a probe, 1 for short warm-started solves
  (`linalg.CG_ROUNDS_PER_TEST`, `conjugate_gradient.cg_round_idle`; long solves 0.86x, bit-identical); 10
  everywhere cost short ones 1.6x. The idle test must stop a round whatever stopped the loop, a trial's look too.
- **A CPU round loop runs as one launch**: each round's body is a `@wp.func`, and a CPU-only kernel runs every round in one thread. Declined for the Cholesky triangular solve per level and `halfedge_mates` pairing.
- **Readbacks:** a device reduction wins on CUDA for mesh-sized arrays and loses on CPU; keep the readback for bool masks and small buffers. A per-pass readback is cheaper than an extra pass. Read a validation flag as early as its producer allows. In idempotent loops read the stop count every few rounds.
- **Per-device algorithm choice** only when the parallel form does asymptotically more work.
- **Producer-consumer fusion:** always fuse consecutive same-`dim` launches where the consumer reads the producer only at its own index. Price the fused region; a fusion that changes a slot or box index needs a debug-mode run. Fold-on-read loses on dependent chases.
- **Gather-form fusion** wins below ~100 k faces and loses 1.7-2.1x on scrambled ~1 M-face meshes: price it on a scrambled large mesh.
- Two block reductions of different widths share one launch at `dim = max(blocks)`.

**Bytes-bound grids** (`screened_poisson(method="dense")` is the model, 0.28-0.5x)

- Count the streams a round reads and writes: a conjugate gradient that forms `A p` where it is used
  and takes `p.Ap` from `u.Au` moves 8 vectors where the two-launch form moves 12.
- Under Jacobi the residual is redundant: keep `u = D^-1 r`, form `D` and `A p` where they are used
  (`kernels/algorithms/poisson_band.band_cg_step`, 16 -> 8 streams, 0.45x the rounds).
- A stencil runs a thread a `2**3`-node cell, and a tiled one's blocks take turns over the grid
  (`kernels/reconstruction.poisson_cell_range`), not a contiguous run a block: the resident blocks
  then share their neighbour planes in L2.
- A last-block fold costs registers: in a kernel past ~70 it lost 1.3-1.45x to a fold launch of its
  own (`poisson_cg_gamma`); in one of 40 it is free.
- A scatter whose lanes share a target cell pools the warp by the cell, not by the corner
  (`splat_normals`, 0.1-0.5x).

**Hub rows and long rings** (`fan_hub` is the fixture)

- A row-a-thread solver step takes long rows (`kernels/linalg.CSR_LONG_ROW_ENTRIES`) by pieces (`linalg._LongRows`, `CSR_LONG_ROW_PIECE`), by deferring them to its block (`csr_row_long`, no list or readback), or, where there is no readback to carry a flag, as a warp (`kernels/smoothing.warp_long_operator_row`, `reduce.warp_walk`). A heavy row body stays inline in the kernel, not behind a `@wp.func`.
- A one-block pass lets the warp walk long rows only past a gate (`conjugate_gradient.ONE_BLOCK_WARP_ROWS_FROM`).
- A long linked walk ranks by rulers in a block (`kernels/halfedge.rank_long_rings`); a ring kernel takes long rings from the list `vertex_one_rings` read back (`_common.note_long_rings`).
- A sort that only groups rows under a small key is a ring compare (`repair._exact_value_classes`); a hub sends the call back to the sort, and the CPU keeps its sort for duplicated faces.

**Latency-bound kernels**

- A latency-bound row loads branch-free at clamped addresses (`kernels/array.row_chunk_slots` / `row_chunk_entries`); it loses on wide bandwidth-bound launches and on ~6-entry operator rows below `2**18` rows; the CPU keeps the entry-a-step walk, bound per kernel. Price against a do-nothing kernel first.
- **A walk of a neighbour table's wide rows gathers four entries a step**
  (`kernels/array.table_row_points`, `table_row_entries`; 0.36-0.65x of the fits and 0.58x of
  `orient_normals` on `lucy` at 30 columns, bit-identical): nothing at 10, where the pass streams.
- **A test on a row's sorted order asks a bitmask first**: the angles' sectors as 64 bits, a run of
  empty ones deciding all but the near ties (`kernels/points.point_boundary_flags`, with the line
  above 0.14x of a quadratic search on `lucy`, 0.2x on the CPU, no stored row).
- A thread a row writing its segment in turn collapses past L2: a thread a slot (`kernels/array.outer_product_slot`) on CUDA, the row walk on CPU.
- A row gather in a triplet sort's order loses to the regrouped sum (`energies.*_values`).
- A one-block round loop costs its candidates, not its ring (`ear_clip_tail`), and its containment
  or nearest walks go off one stack in shared memory over a box tree of the items in their own order,
  a warp a node (0.29-0.55x of a grid's cells dealt out). Such a block then beats a recorded round
  loop up to ~1 500 items (0.45x) and takes a longer one's last ~512 (0.5-0.9x).
- A latency-bound row sum split into a launch of chunk products and a launch summing each row's
  slots takes a group of lanes a row instead, summed by a fixed shuffle tree
  (`reduce.warp_group_sum_float`; the factored solve, 0.66-0.82x a solve). A thread a whole row
  lost (the chunks run serially).
- A relaxation to a fixpoint takes block rounds only over spatial patches (`_common.hilbert_point_order`).
- **An exhaustive arg-max over a mesh's vertices walks the mesh's tree first**
  (`kernels/visibility.seed_support_spheres_by_tree`, the pass 276 -> 9.6 ms on `lucy`): bound
  each box, give up after `n_vertices / 1024` nodes (a flat side ties them all) and hand those
  queries to the exhaustive pass; a vertex no face names is outside the tree. Size-gated.
- **A closest pair over two meshes is one box-gap walk a query face, near child first**, against a
  limit all threads share, behind a `float32` certificate (`kernels/proximity.nearest_face_pairs`,
  0.01-0.9x).
- **Two large meshes are cropped to the faces near each other before a tree is built**
  (`_common.crop_to_overlap`, past a million faces): each marks a byte a cell of a lattice its face
  boxes cover, and a face stays where the other marked a cell (mesh crossing on `lucy` 54 -> 7 ms;
  the tree over all its faces was 31 of them, and a tree handed in still gains, 19 -> 6). Look for
  it wherever a tree is built to find pairs that touch.
- **A host structure whose ids are a scan's order is built on the device and read back**, any list
  the parallel form does not cover handed to the serial builder (`_serial_mesh._build_on_device`,
  0.1x from 35 k faces).
- **A limit other blocks lower is read from L2** (`reduce.load_coherent_float`): a plain load keeps
  the SM's stale L1 line, and a walk that never saw the limit fall took up to 94x.
- An exact maximum over a box query prunes the candidates that cannot raise it (`kernels/polyline.ec_tree_ear_cost`).
- **Tree searches take scattered queries in Hilbert order** (`_common.search_order`, `kernels/array.ordered_item`) from 2^18 queries (2^16 when the sampled test finds them scrambled); answers unchanged. A closest-face launch of 2^22 queries is also seeded with every 64th query's face (`_common.closest_face_seeds`, 0.80x on `lucy`; a loss on smaller ones). Rays take it only when their origins sit on the surface; declined in `ray`.
- A CPU skip in front of a few atomics commits a selected zero instead (select, never multiply by a 0/1 weight).

**Solvers and sweeps**

- A single-level polynomial preconditioner wins on long solves; a Chebyshev multigrid smoother loses. A small synthetic system can mislead.
- **An ill-conditioned system over mesh vertices is factored on its first solve, ordered by their
  positions** (`smoothing._solve_region_smooth`, `sparse_cholesky(system, positions)`; the squared
  region smoother 0.12-0.9x from 2 000 to 300 000 unknowns, 0.06-0.7x on the CPU): the positions cut
  the factorization 2-5x, and an older decline had priced it without them. A Laplacian the V-cycle
  settles in ~16 rounds stays iterated (par). Price a direct solve with coordinates, always.
- **An iteration that is a trial predicts its own end on the device, and gives up where what follows
  costs less** (`conjugate_gradient.cg_look_factor`; `linalg._AdaptiveCg`): from round 20, every 10
  rounds, the rounds the residual's rate asks for in all, against what the next method is worth in
  rounds, by size and device (`linalg.CG_ESCALATION_ROUNDS`, `_FACTOR_ROUNDS_*`); one near its end
  goes on. Against one look at a fixed round 0.43-1.04x. What follows a failed trial is the
  factorization where positions order it, and always on the CPU (`min_quad_with_fixed` 0.02-0.9x on
  CUDA, 0.03-0.4x on the CPU); without positions CUDA escalates.
- A converged iterate that only fails the componentwise test goes on for a few rounds, once an operator,
  before it is factored (`linalg.CG_POLISH_ROUNDS`, 0.09-0.6x with half the vertices pinned).
- **An embedding of a graph gives each component a place of its own, under one step from the others**
  (`cholesky._landmark_coordinates`): in one place, every cut went through thousands of small ones and
  its separator was a dense front of 4 000 rows (18 s -> 45 ms on the CPU); spread wide, a few of them
  turned a large component's cuts (`dragon` over its budget). Price a factorization on a system in
  pieces (80-90 % pinned) too: there a merged top is zeros (`kernels/cholesky.SLIVER_ROWS`).
- A factorization's merged top is a CUDA device (fewer levels a solve): on the CPU it cost the cube of
  its rows for nothing (`cholesky.CHOLESKY_TOP_ROWS_CPU`, 512 -> 64, 0.2-0.95x of every caller). On CUDA
  a smaller one trades one factorization against every later solve, and was declined.
- **A serial CPU kernel of dense loops is written natively, in vectors of the host's width, and takes its
  fronts one at a time off a stack** (`kernels/cholesky.factor_front_native`, `factor_serial`,
  `solve_fronts_serial`): the CPU factorization 0.13-0.6x, its solve 0.4-0.55x, in a third of the
  memory. Warp's `arr[base + i * m + j]` walked an entry at a time vectorizes nothing; an arena of every
  front, as the device's levels need, is page faults and cache misses in one thread. Where the CPU runs
  serially, drop the device form's schedule with it.
- **On the CPU a system over mesh vertices is factored before any iteration**, with positions from a few
  hundred unknowns (`heat.HeatSolver`, `arap`, `harmonic`, `lscm`, `smooth_region`, `smooth_region_fixed_rim`:
  0.1-0.6x), and an adaptive solve gives its trial 5-16 rounds (`linalg._FACTOR_ROUNDS_CPU`). Two systems over
  one pattern share the analysis: factor them together. Re-price every CPU gate when the factorization moves.
- **A loop of repeated solves decides whether to factor inside its first solve, not after it**
  (`_BatchedCg.give_up_past`; `arap` on CUDA 0.2-0.6x where its solves are long): the residual's rate names the
  rounds one solve would take, and the loop knows how many follow.
- **A mesh system that "is not positive definite" is first suspected of its entries, not its conditioning**: a
  face's stiffness is semi-definite through an identity of its three cotangents that `float32` ones past a few
  thousand break, so a system to factor forms them in `float64` (`laplacian.face_half_cotangents_float64`), and a
  vertex with no area left is held by a tiny mass (`kernels/smoothing.held_row`). `filter_implicit_fairing` past a
  pinch: 1-99 s of iteration -> 11-23 ms, and its answers right.
- A loop's trial iteration keeps one cap for the whole call: the recorded solver state is found by it
  (`linalg._SOLVER_CACHE`), and a cap a pass recorded and held one a pass (1.5x, 41 MiB each on 164 k vertices).
- A shift-invert eigensolver applies the factor to the residuals, never the block (`linalg._BlockEigensolver`): `T X` drowns the wanted directions in the shifted null mode's rounding.
- **Many eigenpairs come out of one block Krylov basis, 8 vectors a step, checked for missed copies**
  (`linalg._KrylovBasis`; `eigsh` 0.4x at 20 pairs, 0.2x from 50, less memory; LOBPCG stays for one or two pairs and as
  the fallback): its Ritz values are `A`'s, its floor is the factor's rounding (so its own shift), and an eigenvalue
  repeated more than 8 times converges with a copy missing, silently, unless a second basis is grown against it.
- The factored triangular solve does not run in one block on CUDA, nor behind a device-wide spin barrier; the CPU runs it as one serial launch.
- **Blocked wavefront** wins for a 2-D DP with local dependencies and small per-step work; it loses where levels are already wide (the fill DP).
- **Serial-order sweeps as a dataflow wavefront** (Gauss-Seidel, `filter_laplacian(method="pyvista")`): one launch a wave, bit-identical to the serial loop; batched waves per readback; capturing the batch lost; the volume-constrained path counts its waves once. The CPU runs the serial loop.
- **Refuted, do not re-propose:** one launch a Jacobi CG round; a single-block BFS drain; a one-block hole-fill DP; merged-level blocked interval DPs; voxel aggregation for multigrid; micro-tuned Bridson blue noise; two-stream overlap of sequential branches; `cg(check_every=0)` as a lever.

**Sorting, counting, scatters**

- An order statistic is a radix select on CUDA (`kernels/reduce.RADIX_SELECT_PASS`), size-gated; the CPU sorts.
- **A large sort of packed `(row, column)` keys is a counting sort by row and a rank within the
  row** (`_common.bucket_sorted_edge_keys`, `sort_row_keys`; 0.45-0.9x from `1 << 19` keys and up to 16 a row on CUDA,
  byte-identical); a hub, a payload that does not ascend, or a scrambled mesh past L2 keeps the radix
  sort. A second sort that only orders short rows is an insertion sort a row, on both devices.
- **A large sparse matrix is built with no keys at all** (`_common.csr_by_rows`, 0.15-0.85x from
  `1 << 19` entries on CUDA): count a row, scan, scatter `(column, value)`, order each row in place,
  merge only if a column repeats (pairs are grouped so too, their index the value:
  `grouping._group_pairs_by_row`). A row of up to 16 is loaded whole into registers, ordered by a
  transposition network and stored whole: 0.3x of an insertion, whose every load waits on the last.
- **A sparse product is summed a row a thread, with no contribution stored** (`_common.summed_rows`,
  `kernels/algorithms/row_products.py`; the multigrid setup 0.3x on `lucy` in a quarter of the memory,
  `k_harmonic` 0.2-0.85x, the Hessian energies 0.5-0.85x on both devices): columns searched in
  registers, values in the thread's own memory, rows staged in a pool and gathered. Rows too wide go
  on a list a warp each takes, or the whole product back to the keys, whichever the counted
  contributions say. A vector read through a `wp.ref` is copied whole at every read (5x here): keep
  such a loop in the kernel.
- **Rows one warp staged side by side are copied out by the warp, an entry a lane over the whole
  stretch** (`row_products.gather_rows`, 1.3 -> 0.16 ms for 9 M entries), not a row a lane.
- **A vertex operator's rows are formed from the vertex's own corners** (`kernels/algorithms/
  corner_rings.py`, `cotmatrix` 0.3-0.8x from 65 k faces in half the memory, bit-identical): list the
  corners by vertex, order their neighbours in registers, count, scan, write columns and values in
  one pass. The module raises `max_unroll` to the row's width: a register loop left dynamic is 9x.
  The reusable pattern is the same pass (0.5-0.8x), and so are the operators read off it (0.75x):
  its contributors lie in the entries' order, so a run ends at the next one's start and no key is
  kept.
- **A vertex's neighbours need no numbered edges** (`_common.face_neighbor_lists`, 0.5-0.85x of
  `edges_unique` plus the lists at every size on CUDA, byte-identical): store each corner as the two
  other vertices of its face, order them in registers, keep each once. A pass that wants the lists
  and not the edges calls it; the CPU keeps the edges. A boundary vertex shows the same way, naming a
  neighbour once: no pairing where the vertex-face rows are at hand
  (`corner_rings.write_rim_vertices_of_rows`, `equalize_triangle_areas` 0.66-0.91x past `1 << 18`
  halfedges).
- **An operator that is only applied, and whose rows are plain means, is never assembled**: a directed
  uniform Laplacian's row is the mean of the next vertex over the vertex's corners, so the corners listed
  by vertex are its rows, unordered and with no weight stored (`smoothing._averaging_rows`, null `values`;
  a one-pass filter 0.45x on CUDA, 0.14-0.25x on the CPU, ten passes 0.45-0.85x). The vertex before each
  corner beside it also spares the vertex-face table of a pass that wants normals (`inflate`).
  The undirected 1-ring too (`smoothing._ring_rows`, 0.35-0.8x at every size): where the signed hashes of
  the vertices after and before a vertex's corners cancel, the ones after are its whole ring, so only the
  open vertices take both sides and are thinned in place, a short row's count in its last slot. A `float64`
  division a coordinate was 0.3 of such a pass's 1.1 ms: multiply a displacement by a `float32` reciprocal.
- **What commutes with a loop's pass is done once, after it**: an averaging pass and a rescale about a fixed
  point give the same positions in either order, and a closed mesh's volume sets the product of the rescales
  from the last pass alone (`smoothing._volume_kept_passes`, 0.52-0.62x). Whether a mesh is closed is one
  integer sum of signed edge hashes over the faces (`kernels/measures.directed_edge_hash`), which rides in a
  pass that reads them anyway.
- **A predicate that holds on most meshes is certified before anything is paired** (`_common.winding_verdict`,
  0.1-0.5x on closed meshes, 0.22x on `lucy`): that one sum is zero on a closed, consistently wound mesh.
  Where it is not, sums by groups of vertices name the few edges to pair; a hint off neighbouring faces
  sends a badly wound mesh on after one pass. Likewise ask first what most inputs answer
  (`repair.make_volume`: only a negative volume needs to know whether the mesh is closed).
- **A conservative filter runs at its cheapest setting first, and as asked over what is left**
  (`points.convex_superset_mask`, 0.15-0.7x on `lucy`, 0.05-0.6x on the CPU): the cost is the points times
  the tests, and the coarse pass drops nine in ten points. Skip the second where the first drops little,
  and price each filter in front of a search by the search's cost a point, on each device apart.
- **Numbering a mesh's distinct edges needs no sorted keys on CUDA** (`_common.bucket_unique_edges`,
  0.4-0.85x at every size): mark one slot an edge in its bucket, scan over the vertices, rank in the
  bucket. The CPU keeps the sort (2-4x).
- **Many queries against a mesh along one direction bin the queries, not the faces**
  (`kernels/algorithms/ray_winding.py`; `winding_number` 0.01-0.35x, the hierarchy it replaced
  deleted): a grid of about a cell a query, and one pass over the faces looking their cells up, with
  no tree, no sort and nothing stored a face. An exact quantity over any soup is crossings plus a
  term a boundary edge, and the boundary is the vertices whose signed edge hashes do not sum to
  zero, not a pairing. A parity vote over fixed rays is the same pass
  (`_common.inside_by_crossings`, `contains_points` 0.05-0.5x): two rays differ by the open edges
  through the wedge between them, binned by where they lie across each ray (`EdgeBins`), so a point
  reads a few; circles about groups of edges lost, scattered points spoiling the pruning. A
  lattice's parity is one flip a face crossing and a running parity down each column
  (`kernels/algorithms/lattice_parity.py`), and its winding number the same with signed counts plus the
  strips of the open edges a node. Every winding sign goes through `_common.inside_by_winding` or
  `lattice_inside`.
- **An exact fallback inside a loop costs even where it never runs** if its operands do not change
  with the loop: the compiler hoists their `wp.float64(...)` out to where they run every time (2-2.5x
  of `ray_winding.flip_votes`). Let the `float32` test answer "unsure" and convert only then.
- **Integers that fill their range are grouped by a count a value, no sort** (`grouping._count_values`;
  0.1-0.8x on CUDA from 5 000 items, 0.1-0.65x on the CPU at every size): the kept values are a bit each with
  a rank a word. Past the L2 cache (`1 << 24` slots) scattered values lose 1.2-3.7x; a range measured and
  refused still tells the sort its bits.
- **Comparing two collections up to order needs no sort**: bucket one side and let the other's items
  each claim an equal one there (`kernels/equality.claim_canonical_rows`, `claim_rows`, 0.2-0.8x); two
  labellings compare through a representative a label (`check_representatives`, 0.13x).
- **A search within a small tolerance is a lookup, not a nearest search**: link the points into hashed
  cells of about the tolerance's size (one `atomic_exch` a point, `kernels/equality.link_point`) and
  walk the one or two cells the ball overlaps, no sort, grid or tree (the `allclose` matches,
  0.13-0.6x). Long lists fall back to the search.
- **A loop over a large mesh is issued at its live widths, not replayed at the first one's**
  (`remesh._DECIMATION_RECORD_BELOW_FACES`; `quadric_decimate` 0.70x on `lucy` in two thirds of the
  memory): count first, then allocate for the count, and leave out a table one rare case reads (a
  round that needs the cost ranks stops and asks for them).
- A count of, or an unordered sum over, distinct edges is one pass over an edge set homed at the lower
  vertex (`_common.edge_set_pass`), not a sort (0.3-0.85x). Past the cache a vertex owns one 16-byte
  group of 32-bit slots read in one load, its rare overflow hashed apart (0.4x of 64-bit probes).
- A crowded count histogram pools a warp's peers (`reduce.peer_counted_add`).
- **Per-class compaction:** scan a one-hot `wp.vec{K}i` (or a `vec2i` of `(flag, count)`); `_launch.array_scan` routes `int32` vectors of 3+ components to a tile scan where it wins.
- **A compaction whose decision is cheap to form keeps no flag an item**: the first pass stores its
  counts a warp of 32 (`kernels/reduce.warp_flag_rank`), the emit decides again and ranks each item
  within its warp, and flags a vertex are bits with a rank a word (`kernels/intersection.
  classify_clip_faces`; the plane slice 7.9 -> 1.1 ms on `lucy`, byte-identical, one kernel on both
  devices). It pays at every size where the flags were a vector.
- **Fixed-order group sums:** never a stable sort plus one thread per run on huge groups; chunk long runs or use the exact fixed-point sum. The shared exact group sum wins on few hot groups and loses on many; the sites that keep their own form (exact `float32` into `float64` atomics, `arap`'s sorted run walk, the Poisson chunked splat, the cluster heavy-run sum) carry the decline.
- Off-mode pooling: peers only on keys hot across the launch (§2.2). Per-vertex float scatters pool a warp's peers (`kernels/scatter.peer_summed_add*`) only where the kernel's work is the scatter; edge slots lose.
- A float group sum over a few dense groups hot across the launch keeps its slots in copies (`kernels/reduce.copy_slot`; `spectral.assign_clusters`, 16 copies: one copy cost 1.8x off and 5.1x on with scrambled keys); reproducible on, since each copy's exact sum is. Not for labels over `[0, n_faces)`: the face-sized copies' zeroing and reads lost (`repair`, `selection`).
- A corner scatter reads its three corners off the flat `faces` buffer, never by a loop over an `(n, k)` view with a dynamic trip count (CPU 1.45-2.1x).
- A kernel whose work is the scatter keeps its on-mode terms out of line on the CPU (`kernels/scatter.sole_scatter_add*`); not for a kernel with work of its own.
- Bellman-Ford over a CSR with duplicate entries pays per stored entry.
- **A union-find's time is the length of the chains its pre-hook leaves** (763 links on average on
  `lucy`, a row on a grid), not its count of searches: from `ECL_COMPRESS_FROM` nodes every forest is
  compressed before the hook by a climb that stores its progress at each step
  (`connected_components.ecl_compress`, `ecl_compress_parity`; orientation 0.45-0.66x, labels
  0.4-0.84x). A new forest takes a pre-hook and this pass.
- **In a lockstep loop over shared items, what each item needs from global memory is loaded for all of
  them first, a lane an item**, and the lanes' few hits are marked and then acted on together: chased
  where it was met, one lane's pointer held the warp (`kernels/clustering.ball_graph_hook_together`'s
  roots, 0.75x; with links along the curve in place of an identity forest 0.6x). A ball fold keeps
  them in the table beside its shared points (`kernels/neighbors.shared_ball_values`, 0.5-0.95x a
  call on `lucy`), 8 bytes a point or more; one `float32` a point does not pay.
- **Rasterization:** one `atomic_min` owner pass per face (sliced over lanes on CUDA), then one thread per pixel; the kernels build unfused.
- **CPU on Warp 1.19:** SLP vectorization took CPU rows to a 0.88 geomean; a module-wide flag to undo its few losses (MLS curvature) was declined.

## 15. Benchmark and measurement traps

- **A sudden slowdown is a Warp rebuild until proven otherwise:** look for `Module hash changed, recompiling` at `LOG_DEBUG` and an idle GPU (§2.5, §3.5). Next suspect host-side per-element Python.
- **Attribute against one number:** time the candidate directly (subtraction projections are optimistic by 3-10x), at more than one size and at the benchmark's own parameter and fixture. Compute the candidate's share before reading a ratio near 1.0; pin the iteration count before timing an iterative solver.
- **A/B:** a detached worktree for the B arm, never `git stash`, `sed` sweeps or the live tree (another session may edit it). The editable finder outranks `PYTHONPATH`: drop it and assert the submodule `__file__`. Interleave A and B in one loop, report the minimum beside the median, batch launches and sync once.
- **The GPU is shared:** check `nvidia-smi` before and after every timing; if busy, measure counts, not clocks. A CUDA error 700 under memory pressure from another job is pressure until it reproduces on an idle GPU.
- **Harness hazards:** cap every group's mesh size first. A solver's row clears its solution every
  round, or it times one residual test (`test_sparse_cholesky_solve` did). Harness and hand-probe numbers are not comparable; decide on the harness number. A median at `rounds=3` can hide a one-off cost. Run `benchmarks/test_meshes.py` after touching the mesh registry.
- **A row that moves only inside a whole-module sweep depends on what ran before it**: rerun it alone before attributing it.
- **CPU confounds:** a kernel's code placement (its address modulo 64 moves with any edit to its module) and the heap's history (count `ru_minflt` per call in both arms).
- **CUDA placement:** a tight loop slows a few percent when its head leaves a 128-byte boundary; after an unrelated edit, compare the loop head's address in `cuobjdump -sass` across arms before attributing.
- **Generated kernel variants need their own `@wp.func` names** (they otherwise all compile against the last one defined), and a do-nothing control from the same generator.
- **`wp.timing_begin` sees no graph-replayed kernels** (re-run with capture disabled) and `TIMING_KERNEL` omits memcpys (`TIMING_ALL` to price a fusion replacing a `wp.copy`).
- **Census:** counts come from monkeypatching Warp, not grepping. Every group has a census row on `sphere_small` (`CENSUS_MESH`) or the mesh `@pytest.mark.censusmesh(name)` names; `censuskeep` / `censusskip` adjust the size axis; a row that skips leaves its group outside the gate. A count must not depend on what ran before the row: a new process-wide cache that changes what a call issues is checked by running the row alone and inside its file.

---

## 16. Open items

Per-component facts, design choices and measured declines live in `reference/component-status.md`;
read the component's section there before optimizing or diagnosing it. This section lists only
what is still open. Re-measure before acting on any of it, and delete an item when it closes.

Nothing is open.
