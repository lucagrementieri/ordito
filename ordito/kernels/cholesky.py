"""
Kernels for ``ordito/cholesky.py``: a multifrontal sparse Cholesky and its triangular solves.

**Numeric factorization.** The fronts are dense ``float64`` matrices, one per supernode of the
nested-dissection tree, stored row-major in one arena and factored level by level from the leaves:
``scatter_entries`` writes the operator's lower entries into their fronts, ``factor_level`` factors
each front's own columns (one launch a level: blocks that take 16 x 16 tiles and wait for the tiles
each needs), and ``extend_add`` folds the Schur complement left in the front's trailing block into
its parent. The CPU device takes the fronts one after another instead, on a stack
(``factor_serial``), each factored natively and in vectors. Alongside the factor each front writes
its **solve block** ``[L11^-1; -L21 L11^-1]`` (column-major, leading dimension the front's size), so
the triangular solves are matrix-vector products rather than substitutions: the *partitioned
inverse* of Alvarado, Pothen and Schreiber (1993).

**Triangular solves.** Level by level as well: ``forward_gather`` forms a supernode's right-hand
side from the original one and every descendant's contribution, then ``forward_rows`` multiplies
each row of a solve block by the gathered entries, a group of lanes a row: each lane a ``CHUNK``
of the row at a time, the group summing its lanes by a fixed shuffle tree.
``backward_columns`` runs the transposed product from the root down the same way. Every sum has a
fixed order (no float atomics), so a solve is bit-reproducible on each device. On the CPU device
one thread runs both sweeps a front at a time (``solve_fronts_serial``), natively and in vectors.
The group replaced a launch of ``CHUNK`` products a thread, each into its own slot, and a launch
summing each row's slots, a level (2026-12-01, CUDA, replayed one-column solves: 0.66-0.82x on
2.5 k-330 k rows).

``ordito.cholesky`` refines every solve against the operator itself (``residual_test``, one more
solve, whose last level adds the correction) until the residual passes its test.

Every kernel that cooperates strides its lanes by ``wp.block_dim()``, so the CPU device's
one-lane blocks run the same code.
"""

import warp as wp

from ordito.kernels.array import (
    UINT32_ALL_BITS,
    binary_search_index_left,
    csr_row_long,
    declare_block_dims,
    lower_triangle_pair,
    offset_owner,
    ordered_float_bits,
    row_chunk_entries,
    scanned_count,
)
from ordito.kernels.linalg import residual_and_scale
from ordito.kernels.reduce import (
    block_barrier,
    block_sum,
    last_ticket,
    take_ticket,
    warp_group_sum_float,
)
from ordito.kernels.scatter import EXTREMUM_MAX, peer_commit_extremum

wp.set_module_options({"enable_backward": False})

# Entries of a solve-block row (forward) or column (backward) one lane takes at a time.
CHUNK = wp.int32(8)
# The triangular solve forms each solve-block row (column) of a level by a group of lanes
# (``forward_rows``, ``backward_columns``): the next power of two at or above the level's longest
# row in ``CHUNK``s, at most this many, the lanes striding a longer row. Read on the host when the
# analysis plans its solve.
SOLVE_GROUP_LANES = 32
# Columns factored a panel.
PANEL = 16

# Declined (2026-11-15): a dense factorization for small CUDA operators (up to 1 536 rows) behind
# ``sparse_cholesky`` -- 16-wide ``float64`` tiles, a launch a panel, both substitutions in one
# launch a block a row panel waiting on device flags, the sparse refinement, pins and null-space
# projection kept. Its factorization beats the sparse analysis only when no coordinates
# are given (0.44-0.65x from 162 to 954 rows); with the geometric ordering every in-repo caller
# passes it is at par or slower from 642 rows, and its solve is 3-8x this one's (a three-column
# solve 0.5-0.75 against 0.08-0.12 ms: a substitution pass is ~60 dependent panel steps, and
# refinement runs two) and its refactor 1.5x. Callers that factor once and solve many times (the
# heat solvers, fixed-vertex parametrization) lost 1.25-1.6x end to end; no benchmark row reaches
# the size.

# ``refine_state`` slots: loop condition, "some entry has not converged", round counter.
REFINE_CONDITION = wp.int32(0)
REFINE_PENDING = wp.int32(1)
REFINE_ROUND = wp.int32(2)


# --------------------------------------------------------------------------------------
# Singular components
# --------------------------------------------------------------------------------------


@wp.func
def mark_component_row(
    i: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    labels: wp.array[wp.int32],
    tolerance: wp.float64,
    out_singular: wp.array[wp.int32],
    out_pinned: wp.array[wp.int32],
    out_dropped: wp.array[wp.int32],
) -> None:
    # Row ``i``'s flags (``mark_components_and_seed_blocks``, ``factor_serial``).
    out_pinned[i] = 0
    out_dropped[i] = 0
    total = wp.float64(0.0)
    diagonal = wp.float64(0.0)
    for e in range(offsets[i], offsets[i + 1]):
        total += values[e]
        if columns[e] == i:
            diagonal = values[e]
    if wp.abs(total) > tolerance * wp.abs(diagonal):
        out_singular[labels[i]] = 0


@wp.kernel
def mark_components_and_seed_blocks(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    labels: wp.array[wp.int32],
    tolerance: wp.float64,
    block_offset: wp.array[wp.int64],
    front_size: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    out_blocks: wp.array[wp.float64],
    out_singular: wp.array[wp.int32],
    out_pinned: wp.array[wp.int32],
    out_dropped: wp.array[wp.int32],
) -> None:
    # A component is singular when every one of its rows sums to zero (a Laplacian's constant null
    # space); ``out_singular`` is seeded with ones and any row that does not sum to zero clears its
    # component. An empty row (an unreferenced vertex) sums to zero: a component of one. Row ``i``
    # also clears its two pin flags, which ``pin_singular_components`` then sets.
    #
    # Every solve block starts as ``[I; 0]``: thread ``i`` also sets the diagonal of elimination
    # position ``i`` in the zeroed ``out_blocks`` arena.
    i = wp.int32(wp.tid())
    k = owner[i]
    local = wp.int64(i - c0[k])
    out_blocks[block_offset[k] + local * wp.int64(front_size[k]) + local] = wp.float64(1.0)
    mark_component_row(i, offsets, columns, values, labels, tolerance, out_singular, out_pinned,
                       out_dropped)  # fmt: skip


@wp.func
def leading_diagonal_total(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    n_rows: wp.int32,
) -> wp.float64:
    # The diagonal of the first ``n_rows`` rows, summed in row order.
    total = wp.float64(0.0)
    for i in range(n_rows):
        for e in range(offsets[i], offsets[i + 1]):
            if columns[e] == i:
                total += values[e]
    return total


@wp.kernel
def leading_diagonal_sum(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    n_rows: wp.int32,
    out_sum: wp.array[wp.float64],
) -> None:
    # The diagonal of the first ``n_rows`` rows summed by one thread: its sign is the definite
    # operator's, which ``sparse_cholesky`` tries first when either sign is acceptable. The
    # analysis forms the same sum for the operator it analyses (``schedule_levels``).
    out_sum[0] = leading_diagonal_total(offsets, columns, values, n_rows)


@wp.func
def pin_component(
    c: wp.int32,
    component_label: wp.array[wp.int32],
    component_last: wp.array[wp.int32],
    perm: wp.array[wp.int32],
    singular: wp.array[wp.int32],
    out_pinned: wp.array[wp.int32],
    out_dropped: wp.array[wp.int32],
    out_status: wp.array[wp.int32],
) -> wp.int32:
    # Component ``c``'s pin flags (``pin_singular_components``, ``factor_serial``): whether it is
    # singular.
    pin = singular[component_label[c]]
    out_pinned[component_last[c]] = pin
    out_dropped[perm[component_last[c]]] = pin
    if pin != 0:
        # Some component is singular: the solves project its null space (``status[1]``).
        out_status[1] = 1
    return pin


@wp.kernel
def pin_singular_components(
    component_label: wp.array[wp.int32],
    component_last: wp.array[wp.int32],
    perm: wp.array[wp.int32],
    singular: wp.array[wp.int32],
    component_diagonal: wp.array[wp.int64],
    out_pinned: wp.array[wp.int32],
    out_dropped: wp.array[wp.int32],
    out_fronts: wp.array[wp.float64],
    out_status: wp.array[wp.int32],
) -> None:
    # One pin per singular component, at its last-eliminated row: that row's equation is dropped
    # and its unknown held at zero, which leaves a consistent system solvable. ``out_pinned`` is
    # indexed in elimination order, ``out_dropped`` in the operator's own. A pinned row's diagonal
    # is the identity's even where the operator stores none (an unreferenced vertex's empty row),
    # so it is set here in the zeroed fronts; ``scatter_entries``, which runs after, writes the
    # same one wherever the operator does store it.
    c = wp.int32(wp.tid())
    if pin_component(c, component_label, component_last, perm, singular, out_pinned, out_dropped,
                     out_status) != 0:  # fmt: skip
        out_fronts[component_diagonal[c]] = wp.float64(1.0)


# --------------------------------------------------------------------------------------
# Numeric factorization
# --------------------------------------------------------------------------------------


@wp.func
def front_entry_value(
    e: wp.int32,
    values: wp.array[wp.float64],
    entry_source: wp.array[wp.int32],
    entry_row: wp.array[wp.int32],
    entry_column: wp.array[wp.int32],
    pinned: wp.array[wp.int32],
    sign: wp.float64,
) -> wp.float64:
    # Entry ``e``'s value in its front (``scatter_entries``, ``factor_serial``).
    r = entry_row[e]
    c = entry_column[e]
    value = sign * values[entry_source[e]]
    if pinned[r] != 0 or pinned[c] != 0:
        value = wp.where(r == c, wp.float64(1.0), wp.float64(0.0))
    return value


@wp.kernel
def scatter_entries(
    values: wp.array[wp.float64],
    entry_source: wp.array[wp.int32],
    entry_target: wp.array[wp.int64],
    entry_row: wp.array[wp.int32],
    entry_column: wp.array[wp.int32],
    pinned: wp.array[wp.int32],
    sign: wp.float64,
    out_fronts: wp.array[wp.float64],
) -> None:
    # One stored lower entry into its front, times ``sign`` (``-1`` factors a negative
    # semi-definite operator's negation). A pinned row or column becomes the identity's.
    e = wp.int32(wp.tid())
    out_fronts[entry_target[e]] = front_entry_value(
        e, values, entry_source, entry_row, entry_column, pinned, sign
    )


@wp.func
def front_index(base: wp.int64, size: wp.int64, row: wp.int32, column: wp.int32) -> wp.int64:
    return base + wp.int64(row) * size + wp.int64(column)


@wp.kernel
def extend_add(
    children: wp.array[wp.int32],
    parent: wp.array[wp.int32],
    front_offset: wp.array[wp.int64],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    row_offsets: wp.array[wp.int32],
    parent_local: wp.array[wp.int32],
    fronts: wp.array[wp.float64],
) -> None:
    # A child's lower Schur complement (its front's trailing block) into its parent's front, a
    # thread an entry of its lower triangle. The launch holds at most one child per parent, so no
    # two threads add into one entry. ``factor_serial`` takes ``extend_add_native``.
    c, t = wp.tid()
    k = children[c]
    a, b = lower_triangle_pair(t)
    if a >= front_size[k] - ncol[k]:
        return
    p = parent[k]
    rows = row_offsets[k]
    source = front_index(front_offset[k], wp.int64(front_size[k]), ncol[k] + a, ncol[k] + b)
    target = front_index(
        front_offset[p], wp.int64(front_size[p]), parent_local[rows + a], parent_local[rows + b]
    )
    fronts[target] = fronts[target] + fronts[source]


# A panel's ``PANEL``-square diagonal block by one warp, and its factor's inverse out: ``[A | I]`` a
# column a lane (``c``, the lower triangle of ``A`` in shared memory in ``held``), its sixteen
# entries in registers, eliminated a row at a time. Row ``j`` over the root of its pivot is the
# factor's column ``j`` in lanes ``j`` to 15 (``A`` is symmetric) and the inverse's row ``j`` in
# lanes 16 to ``16 + j``; the rows below subtract it times the factor's entry, which the warp reads
# off the row in shared memory (a shuffle an entry synchronized the warp 120 times, 9.0 against 7.1
# us a launch). Warp's ``tile_cholesky`` and ``tile_lower_solve`` took 12 us. The time is a chain of
# dependent ``float64`` operations, 54 cycles each, so the root is a ``float32`` one corrected to
# third order (the pivot's even power of two set aside, for its range), five of them where ``rsqrt``
# takes more. Past the panel's ``width`` the block is the identity. A pivot that is not positive
# flags ``status``: the factorization is refused, and runs on to its end on what it has. The factor
# itself is not stored: nothing reads it again.
_INVERT_DIAGONAL = """
const int c = lane & 15;
double column[16];
#pragma unroll
for (int i = 0; i < 16; ++i) {
    column[i] = i == c ? 1.0 : 0.0;
    if (lane < 16 && c < width && i < width)
        column[i] = i < c ? held[c][i] : held[i][c];
}
#pragma unroll
for (int j = 0; j < 16; ++j) {
    if (lane == j) {
        const double pivot = column[j];
        if (!(pivot > 0.0))
            status.data[0] = 1;
        const int high = __double2hiint(pivot);
        const int power = ((high >> 20) - 1023) & ~1;
        const double seed = (double)rsqrtf(
            (float)__hiloint2double(high - (power << 20), __double2loint(pivot)));
        const double root = __hiloint2double(
            __double2hiint(seed) - ((power / 2) << 20), __double2loint(seed));
        const double error = fma(-(pivot * root), root, 1.0);
        pivot_scale = fma(root * error, fma(0.375, error, 0.5), root);
    }
    __syncwarp();
    const double entry = column[j] * pivot_scale;
    column[j] = entry;
    if (lane < 16)
        pivot_row[lane] = entry;
    __syncwarp();
    #pragma unroll
    for (int i = j + 1; i < 16; ++i)
        column[i] = fma(-pivot_row[i], entry, column[i]);
}
"""
# ``sum += left right^T`` over a panel's ``width`` columns, entry ``(k, l)`` of a tile four rows a
# lane, every fourth so that a tile of few rows (``quads`` fours) costs as few.
_ADD_PRODUCT = """
for (int q = 0; q < width; ++q) {
    const double x = RIGHT[l][q];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        if (i < quads)
            sum[i] = fma(x, LEFT[4 * i + row][q], sum[i]);
}
"""
# The same over the next diagonal block's one product, a whole panel by itself: unrolled, since the
# walk waits for it.
_ADD_SQUARE = """
#pragma unroll
for (int q = 0; q < 16; ++q) {
    const double x = held[l][q];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        sum[i] = fma(x, held[4 * i + row][q], sum[i]);
}
"""
# ``held = other inverse^T`` with ``inverse`` lower triangular: column ``v`` has ``v + 1`` terms, so
# a lane takes columns ``v`` and ``15 - v`` of a row one after the other, 17 terms, for two rows.
_MULTIPLY_INVERSE = """
{
    const int v = lane & 7;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int u = (lane >> 3) + 8 * i;
        if ((lane >> 5) * 4 + 8 * i < ROWS) {
            double total = 0.0;
            #pragma unroll
            for (int s = 0; s < 17; ++s) {
                const bool second = s > v;
                if (s == v + 1) {
                    held[u][v] = total;
                    total = 0.0;
                }
                const int q = second ? s - v - 1 : s;
                total = fma(inverse[second ? 15 - v : v][q], other[u][q], total);
            }
            held[u][15 - v] = total;
        }
    }
}
"""
# A wait's step: blocks asleep leave their SM's instruction slots to the ones at work (20 to 400 ns
# alike; none before sm_70).
_PAUSE = """
{
#if __CUDA_ARCH__ >= 700
    __nanosleep(400);
#endif
}
"""
# The leading slots of a level's progress table (``factor_level``): the tiles handed out, the
# diagonals handed out, the blocks that left a diagonal's SM, and those SMs.
LEVEL_PROGRESS_HEADER = 16
# Fronts a level has at most for each diagonal to be walked by a block of its own. At 16 fronts that
# was 0.94-0.98x of handing its tiles out with the others, at 32 1.1-1.16x and at 64 1.9x.
WALKED_FRONTS = 8
# Lanes of ``factor_level``'s blocks, two warps a 16 x 16 tile: 32 were 1.0-1.1x a wide update and
# 1.4x the narrowest, 128 1.0-1.08x and 0.9x.
LEVEL_LANES = 64
# Blocks it launches: about what the device holds at once, since each takes tiles until none is
# left. A level that has fewer than ``NARROW_LEVEL_TILES`` a panel gains nothing from them all, and
# waits on diagonals that share their SM's ``float64`` units with more of the rest (a lone front of
# 512 columns 1.1x).
LEVEL_BLOCKS = 1024
NARROW_LEVEL_BLOCKS = 256
NARROW_LEVEL_TILES = 64
# Blocks that may leave the SMs of walked diagonals, and at most half of those that do not walk.
LEVEL_LEAVERS = 64

# The tiles are ``16 x 16``, in rows ``a`` and columns ``b``. A front's rows are its panels (``0``
# to ``panels - 1``), then the rows below its columns in sixteens; row ``rows + c`` is the solve
# block's panel ``c`` of columns, transposed, so that ``[A; I]`` is one matrix and every tile the
# same: ``A[a, b] - sum_k L[a, k] L[b, k]^T`` over the panels ``k`` before ``b``, times
# ``L[b, b]^-T`` where ``b`` is a panel. ``progress[a]`` counts the panels of row ``a`` that are
# done, always in order since each needs the last, so one read tells a tile how far it can sum.
_FACTOR_LEVEL = """
#if defined(__CUDA_ARCH__)
static __shared__ double held[16][16];
static __shared__ double other[16][16];
static __shared__ double inverse[16][16];
static __shared__ double ahead[16][16];
static __shared__ double pivot_row[16];
static __shared__ double pivot_scale;
static __shared__ int drawn;
static __shared__ int ready;
int sm;
asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
volatile int* const table = progress.data;
const int counters = rows_most + panels_most;
const int stride = counters + panels_most;
const int l = lane & 15;
const int row = lane >> 4;
double sum[4];

// The walked diagonals, a block a front: each panel's inverse, then the tile under it and the next
// diagonal block's last product, with nothing of them read back from the device's memory.
while (walked > 0) {
    if (lane == 0)
        drawn = atomicAdd((int*)table + 1, 1);
    __syncthreads();
    const int f = drawn;
    if (f >= walked)
        break;
    if (lane == 0)
        table[3 + f] = sm + 1;
    const int node = level.data[f];
    const int columns = ncol.data[node];
    const int64_t m = front_size.data[node];
    const int panels = (columns + 15) >> 4;
    const int rows = panels + (((int)m - columns + 15) >> 4);
    double* const front = fronts.data + front_offset.data[node];
    double* const block = blocks.data + block_offset.data[node];
    volatile int* const done = table + HEADER + f * stride;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = 4 * i + row;
        held[k][l] = (k < columns && l <= k) ? front[k * m + l] : 0.0;
    }
    __syncthreads();
    for (int p = 0; p < panels; ++p) {
        const int start = 16 * p;
        const int width = min(16, columns - start);
        const int next = min(16, columns - start - 16);
        if (lane < 32) {
            INVERT_DIAGONAL
            if (lane >= 16) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    inverse[i][c] = column[i];
                    if (c < width && i < width)
                        block[(start + c) * m + start + i] = column[i];
                }
            }
            __threadfence();
            __syncwarp();
            if (lane == 0) {
                done[rows + p] = p + 1;
                done[p] = p + 1;
            }
        } else if (next > 0) {
            // Meanwhile the next row's two tiles, less the products of the panels before this one.
            if (lane == 32)
                while (done[counters + p] < 2) {}
            __syncwarp();
            __threadfence();
            const double* const under = front + (start + 16) * m + start;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k = 2 * i + (lane >> 4) - 2;
                other[k][l] = k < next ? __ldcg(under + k * m + l) : 0.0;
                ahead[k][l] = (k < next && l <= k) ? __ldcg(under + k * m + 16 + l) : 0.0;
            }
        }
        __syncthreads();
        if (next <= 0)
            break;
        MULTIPLY_INVERSE_NEXT
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = 4 * i + row;
            if (k < next)
                front[(start + 16 + k) * m + start + l] = held[k][l];
            sum[i] = 0.0;
        }
        __threadfence();
        __syncthreads();
        if (lane == 0)
            done[p + 1] = p + 1;
        ADD_HELD_HELD
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            held[4 * i + row][l] = ahead[4 * i + row][l] - sum[i];
        __syncthreads();
    }
}

// Every other tile, in an order in which each needs only tiles before it: a panel at a time, its
// diagonal first, a front after another within a row; then the tiles below the panels.
const int panel_tiles = fronts_count * rows_most;
const int first_tail = panels_most * panel_tiles;
const int tiles = first_tail + fronts_count * tail_most;
for (;;) {
    if (lane == 0) {
        bool leaves = false;
        for (int f = 0; f < walked; ++f)
            leaves = leaves || table[3 + f] == sm + 1;
        if (leaves)
            leaves = atomicAdd((int*)table + 2, 1) < leavers;
        drawn = leaves ? tiles : atomicAdd((int*)table, 1);
    }
    __syncthreads();
    const int tile = drawn;
    if (tile >= tiles)
        break;
    const int rest = tile < first_tail ? tile % panel_tiles : tile - first_tail;
    const int f = rest % fronts_count;
    int a = rest / fronts_count;
    int b = tile / panel_tiles;
    const int node = level.data[f];
    const int columns = ncol.data[node];
    const int size = front_size.data[node];
    const int64_t m = size;
    const int panels = (columns + 15) >> 4;
    const int below = (size - columns + 15) >> 4;
    const int rows = panels + below;
    const int triangle = below * (below + 1) / 2;
    // The tiles a walked diagonal needs next: this panel's row after it, short of this panel.
    bool early = false;
    bool valid;
    int summed;
    if (tile < first_tail) {
        valid = b < panels && a < rows;
        summed = b;
        early = walked > 0 && a < 2 && b + 1 < panels;
        if (early) {
            b += 1 - a;
            a = summed + 1;
        } else {
            valid = valid && (walked == 0 || a > 0);
            a += b;
        }
    } else if (a < triangle) {
        valid = true;
        summed = panels;
        int r = (int)((sqrtf(8.0f * (float)a + 1.0f) - 1.0f) * 0.5f);
        while (r * (r + 1) / 2 > a)
            --r;
        while ((r + 1) * (r + 2) / 2 <= a)
            ++r;
        b = panels + a - r * (r + 1) / 2;
        a = panels + r;
    } else {
        a -= triangle;
        valid = a < below * panels;
        summed = panels;
        if (valid) {
            b = panels + a % below;
            a = rows + a / below;
        }
    }
    if (!valid) {
        __syncthreads();
        continue;
    }
    const bool solve = a >= rows;
    const int a_start = solve ? 16 * (a - rows) : a < panels ? 16 * a : columns + 16 * (a - panels);
    const int b_start = b < panels ? 16 * b : columns + 16 * (b - panels);
    const int a_count = min(16, (solve || a < panels ? columns : size) - a_start);
    const int b_count = min(16, (b < panels ? columns : size) - b_start);
    const double* const front = fronts.data + front_offset.data[node];
    double* const block = blocks.data + block_offset.data[node];
    double* const left = (solve ? block : (double*)front) + a_start * m;
    const double* const right = front + b_start * m;
    double* const target = left + b_start;
    volatile int* const done = table + HEADER + f * stride;
    double entry[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = 4 * i + row;
        entry[i] = (k < a_count && l < b_count && (a != b || l <= k)) ? target[k * m + l] : 0.0;
        sum[i] = 0.0;
    }
    const int quads = (a_count + 3) >> 2;
    // A solve block's column is zero above its own panel.
    int k = solve ? a - rows : 0;
    while (k < summed) {
        __syncthreads();
        if (lane == 0) {
            int both;
            while ((both = min(done[a], done[b])) <= k)
                PAUSE
            ready = min(both, summed);
        }
        __syncthreads();
        const int end = ready;
        __threadfence();
        for (; k < end; ++k) {
            const int start = 16 * k;
            const int width = min(16, columns - start);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = 4 * i + row;
                held[r][l] = (l < width && r < a_count) ? __ldcg(left + r * m + start + l) : 0.0;
                other[r][l] = (l < width && r < b_count) ? __ldcg(right + r * m + start + l) : 0.0;
            }
            __syncthreads();
            ADD_HELD_OTHER
            __syncthreads();
        }
    }
    if (b >= panels || early) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = 4 * i + row;
            if (r < a_count && l < b_count && (a != b || l <= r))
                target[r * m + l] = entry[i] - sum[i];
        }
        __threadfence();
        __syncthreads();
        if (early && lane == 0)
            atomicAdd((int*)done + counters + summed, 1);
        continue;
    }
    if (a == b) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            held[4 * i + row][l] = entry[i] - sum[i];
        __syncthreads();
        if (lane < 32) {
            const int width = b_count;
            INVERT_DIAGONAL
            if (lane >= 16 && c < width) {
                #pragma unroll
                for (int i = 0; i < 16; ++i)
                    if (i < width)
                        block[(b_start + c) * m + b_start + i] = column[i];
            }
        }
        __threadfence();
        __syncthreads();
        if (lane == 0) {
            done[rows + b] = b + 1;
            done[b] = b + 1;
        }
        continue;
    }
    if (lane == 0)
        while (done[b] <= b)
            PAUSE
    __syncthreads();
    __threadfence();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = 4 * i + row;
        other[q][l] = entry[i] - sum[i];
        inverse[l][q] = (q <= l && l < b_count) ? __ldcg(block + (b_start + q) * m + b_start + l)
                                                : 0.0;
    }
    __syncthreads();
    MULTIPLY_INVERSE_TILE
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = 4 * i + row;
        if (r < a_count && l < b_count)
            target[r * m + l] = held[r][l];
    }
    __threadfence();
    __syncthreads();
    if (lane == 0)
        done[a] = b + 1;
}
#endif
"""
for _name, _snippet in (
    ("INVERT_DIAGONAL", _INVERT_DIAGONAL),
    ("MULTIPLY_INVERSE_NEXT", _MULTIPLY_INVERSE.replace("ROWS", "next")),
    ("MULTIPLY_INVERSE_TILE", _MULTIPLY_INVERSE.replace("ROWS", "a_count")),
    ("ADD_HELD_HELD", _ADD_SQUARE),
    ("ADD_HELD_OTHER", _ADD_PRODUCT.replace("LEFT", "held").replace("RIGHT", "other")),
    ("PAUSE", _PAUSE),
    ("HEADER", str(LEVEL_PROGRESS_HEADER)),
):
    _FACTOR_LEVEL = _FACTOR_LEVEL.replace(_name, _snippet)


@wp.func_native(_FACTOR_LEVEL)
def factor_level_native(
    lane: wp.int32,
    level: wp.array[wp.int32],
    front_offset: wp.array[wp.int64],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    fronts_count: wp.int32,
    rows_most: wp.int32,
    panels_most: wp.int32,
    tail_most: wp.int32,
    walked: wp.int32,
    leavers: wp.int32,
    progress: wp.array[wp.int32],
    fronts: wp.array[wp.float64],
    blocks: wp.array[wp.float64],
    status: wp.array[wp.int32],
) -> None: ...


# A module of its own: launched at ``LEVEL_LANES``, and a second ``block_dim`` rebuilds the whole
# module.
@wp.kernel(enable_backward=False, module="unique")
def factor_level(
    level: wp.array[wp.int32],
    front_offset: wp.array[wp.int64],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    rows_most: wp.int32,
    panels_most: wp.int32,
    tail_most: wp.int32,
    walked: wp.int32,
    leavers: wp.int32,
    progress: wp.array[wp.int32],
    fronts: wp.array[wp.float64],
    blocks: wp.array[wp.float64],
    status: wp.array[wp.int32],
) -> None:
    # Every front of a level factored in one launch, on CUDA: blocks that stay on the device take
    # the fronts' tiles one after another off ``progress`` (zeroed) and wait for the tiles each
    # needs, which are all before it in that order, so some block can always go on. A tile sums its
    # products over every panel before it in registers and subtracts them once. A launch a step (a
    # panel's inverse and its rows, then its update of what is left) cost a front of ``c`` columns
    # ``c / 8`` launches, each waiting for the last tile of the one before.
    #
    # A diagonal block needs the one before it, 7 us of dependent operations, and on a level of few
    # fronts those chains are the time. There (``walked`` is the level's front count, else 0) one
    # block walks each diagonal, the others form the two tiles it needs next as far as they can, and
    # blocks that find themselves on a walked diagonal's SM leave it: at most ``leavers``, under the
    # launch's blocks less the walking ones, or a launch the device packs on a few SMs would leave
    # the walks waiting for tiles nobody takes.
    _, lane = wp.tid()
    factor_level_native(lane, level, front_offset, ncol, front_size, block_offset, level.shape[0],
                        rows_most, panels_most, tail_most, walked, leavers, progress, fronts,
                        blocks, status)  # fmt: skip


# A front and its solve block on the CPU device before anything is added: the front zero through the
# 16 entries past its diagonal ``_FACTOR_FRONT``'s strips reach (the rest of its upper triangle is
# never read), the block ``[I; 0]``.
_CLEAR_FRONT = """
#if !defined(__CUDA_ARCH__)
const int64_t m = size, n = ncol;
double* F = fronts.data + base;
double* B = blocks.data + block;
for (int64_t i = 0; i < m; ++i)
    memset(F + i * m, 0, sizeof(double) * (i + 16 < m ? i + 16 : m));
memset(B, 0, sizeof(double) * m * n);
for (int64_t c = 0; c < n; ++c)
    B[c * m + c] = 1.0;
#endif
"""


@wp.func_native(_CLEAR_FRONT)
def clear_front_native(
    fronts: wp.array[wp.float64],
    base: wp.int64,
    blocks: wp.array[wp.float64],
    block: wp.int64,
    size: wp.int32,
    ncol: wp.int32,
) -> None: ...


# A child's Schur complement, ``n_rows`` square at ``child``, into its parent's front, by runs of
# columns that stay together there, which most are (``extend_add``'s entries).
_EXTEND_ADD = """
#if !defined(__CUDA_ARCH__)
const int64_t m = n_rows, pm = parent_size;
const int* __restrict__ local = parent_local.data + rows;
const double* __restrict__ S = fronts.data + child;
double* __restrict__ T = fronts.data + parent;
for (int64_t first = 0; first < m;) {
    int64_t last = first + 1;
    while (last < m && local[last] == local[last - 1] + 1)
        ++last;
    for (int64_t a = first; a < m; ++a) {
        const double* __restrict__ s = S + a * m + first;
        double* __restrict__ t = T + local[a] * pm + local[first];
        const int64_t count = (a + 1 < last ? a + 1 : last) - first;
        for (int64_t b = 0; b < count; ++b)
            t[b] += s[b];
    }
    first = last;
}
#endif
"""


@wp.func_native(_EXTEND_ADD)
def extend_add_native(
    fronts: wp.array[wp.float64],
    child: wp.int64,
    n_rows: wp.int32,
    parent: wp.int64,
    parent_size: wp.int32,
    parent_local: wp.array[wp.int32],
    rows: wp.int32,
) -> None: ...


# A factored front's Schur complement (the lower triangle) moved down the stack to ``target``, at or
# before the front's own start: a row never lands on one still to be moved.
_STORE_COMPLEMENT = """
#if !defined(__CUDA_ARCH__)
const int64_t m = size, n = ncol, rows = size - ncol;
const double* S = fronts.data + base + n * m + n;
double* T = fronts.data + target;
for (int64_t a = 0; a < rows; ++a)
    for (int64_t b = 0; b <= a; ++b)
        T[a * rows + b] = S[a * m + b];
#endif
"""


@wp.func_native(_STORE_COMPLEMENT)
def store_complement_native(
    fronts: wp.array[wp.float64], base: wp.int64, size: wp.int32, ncol: wp.int32, target: wp.int64
) -> None: ...


# A front's whole partial factorization on the CPU device, natively and in vectors of the host's
# width: Warp's strided accesses walked an entry at a time took 5-10x of it, most of a factorization
# there. The front's rows from the panel down and the solve block's rows (the columns of
# ``L11^-1``) take the same steps, so both are "rows" here: over outer panels of 64 columns, inner
# ones of 8 are factored (the 8 x 8 diagonal block by its inverse, as the CUDA path's panels are)
# and subtracted from the rest of the outer panel, which is then subtracted from everything past it.
# A subtraction goes by strips of columns, the strip's rows of ``L`` packed first and read by tiles
# of six rows, held in registers over the panel's depth. Strips run past the diagonal: a front's
# upper triangle is scratch. The result is the pivots' status.
_FACTOR_FRONT = """
#if defined(__CUDA_ARCH__)
return 0;
#else
#if defined(__AVX512F__)
constexpr int W = 8;
#else
constexpr int W = 4;
#endif
typedef double vec __attribute__((vector_size(W * 8), aligned(8)));
constexpr int64_t OUTER = 64, INNER = 8, WIDE = 2 * W, TALL = 6;
double* __restrict__ F = fronts.data + base;
double* __restrict__ B = blocks.data + block;
const int64_t m = size, n = ncol;
int bad = 0;
double packed[OUTER * WIDE] __attribute__((aligned(64)));

// rows[r][0:WIDE) -= rows[r][panel columns] * packed, ``depth`` columns, R rows held at once.
auto tile = [&](auto count, double* const* target, const double* const* source, int64_t depth,
                int64_t width) __attribute__((always_inline)) {
    constexpr int R = decltype(count)::R;
    vec a[R][2];
    double edge[R][WIDE];
    if (width == WIDE) {
        for (int r = 0; r < R; ++r) {
            a[r][0] = *(const vec*)(target[r]);
            a[r][1] = *(const vec*)(target[r] + W);
        }
    } else {
        for (int r = 0; r < R; ++r) {
            for (int64_t q = 0; q < WIDE; ++q)
                edge[r][q] = q < width ? target[r][q] : 0.0;
            a[r][0] = *(const vec*)(edge[r]);
            a[r][1] = *(const vec*)(edge[r] + W);
        }
    }
    const double* p = packed;
    for (int64_t k = 0; k < depth; ++k, p += WIDE) {
        const vec p0 = *(const vec*)p, p1 = *(const vec*)(p + W);
        for (int r = 0; r < R; ++r) {
            const vec x = source[r][k] - vec{};
            a[r][0] -= x * p0;
            a[r][1] -= x * p1;
        }
    }
    if (width == WIDE) {
        for (int r = 0; r < R; ++r) {
            *(vec*)(target[r]) = a[r][0];
            *(vec*)(target[r] + W) = a[r][1];
        }
    } else {
        for (int r = 0; r < R; ++r) {
            *(vec*)(edge[r]) = a[r][0];
            *(vec*)(edge[r] + W) = a[r][1];
            for (int64_t q = 0; q < width; ++q)
                target[r][q] = edge[r][q];
        }
    }
};
struct Tall { enum { R = 6 }; };
struct One { enum { R = 1 }; };

// Columns [j0, j1) of every row past them, and of the solve block's first ``p1``, less the panel
// [p0, p1)'s product.
auto subtract = [&](int64_t p0, int64_t p1, int64_t j0, int64_t j1) {
    const int64_t depth = p1 - p0;
    for (int64_t j = j0; j < j1; j += WIDE) {
        const int64_t width = j1 - j < WIDE ? j1 - j : WIDE;
        for (int64_t k = 0; k < depth; ++k)
            for (int64_t q = 0; q < WIDE; ++q)
                packed[k * WIDE + q] = q < width ? F[(j + q) * m + p0 + k] : 0.0;
        for (int part = 0; part < 2; ++part) {
            double* rows = part ? B : F;
            const int64_t end = part ? p1 : m;
            int64_t i = part ? 0 : j;
            double* target[TALL];
            const double* source[TALL];
            for (; i + TALL <= end; i += TALL) {
                for (int r = 0; r < TALL; ++r) {
                    target[r] = rows + (i + r) * m + j;
                    source[r] = rows + (i + r) * m + p0;
                }
                tile(Tall{}, target, source, depth, width);
            }
            for (; i < end; ++i) {
                target[0] = rows + i * m + j;
                source[0] = rows + i * m + p0;
                tile(One{}, target, source, depth, width);
            }
        }
    }
};

for (int64_t p0 = 0; p0 < n; p0 += OUTER) {
    const int64_t p1 = p0 + OUTER < n ? p0 + OUTER : n;
    for (int64_t f = p0; f < p1; f += INNER) {
        const int64_t l = f + INNER < p1 ? f + INNER : p1;
        const int64_t w = l - f;
        // The inverse of the factored diagonal block, by columns: ``inverse[p][q]``, q >= p.
        double inverse[INNER][INNER] __attribute__((aligned(64))) = {};
        for (int64_t j = f; j < l; ++j) {
            double pivot = F[j * m + j];
            for (int64_t k = f; k < j; ++k)
                pivot -= F[j * m + k] * F[j * m + k];
            if (!(pivot > 0.0)) {
                bad = 1;
                pivot = 1.0;
            }
            const double diagonal = __builtin_sqrt(pivot), reciprocal = 1.0 / diagonal;
            F[j * m + j] = diagonal;
            for (int64_t i = j + 1; i < l; ++i) {
                double total = F[i * m + j];
                for (int64_t k = f; k < j; ++k)
                    total -= F[i * m + k] * F[j * m + k];
                F[i * m + j] = total * reciprocal;
            }
            inverse[j - f][j - f] = reciprocal;
            for (int64_t p = f; p < j; ++p) {
                double total = 0.0;
                for (int64_t k = p; k < j; ++k)
                    total -= F[j * m + k] * inverse[p - f][k - f];
                inverse[p - f][j - f] = total * reciprocal;
            }
        }
        for (int part = 0; part < 2; ++part) {
            double* rows = part ? B : F;
            const int64_t end = part ? l : m;
            for (int64_t i = part ? 0 : l; i < end; ++i) {
                double* x = rows + i * m + f;
                double solved[INNER] = {};
                for (int64_t p = 0; p < w; ++p)
                    for (int64_t q = 0; q < INNER; ++q)
                        solved[q] += x[p] * inverse[p][q];
                for (int64_t q = 0; q < w; ++q)
                    x[q] = solved[q];
            }
        }
        subtract(f, l, l, p1);
    }
    subtract(p0, p1, p1, m);
}
return bad;
#endif
"""


@wp.func_native(_FACTOR_FRONT)
def factor_front_native(
    fronts: wp.array[wp.float64],
    base: wp.int64,
    blocks: wp.array[wp.float64],
    block: wp.int64,
    size: wp.int32,
    ncol: wp.int32,
) -> wp.int32: ...


@wp.kernel
def factor_serial(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    labels: wp.array[wp.int32],
    tolerance: wp.float64,
    component_label: wp.array[wp.int32],
    component_last: wp.array[wp.int32],
    perm: wp.array[wp.int32],
    entry_source: wp.array[wp.int32],
    entry_target: wp.array[wp.int64],
    entry_row: wp.array[wp.int32],
    entry_column: wp.array[wp.int32],
    entry_order: wp.array[wp.int32],
    entry_offsets: wp.array[wp.int32],
    sign: wp.float64,
    order: wp.array[wp.int32],
    child_first: wp.array[wp.int32],
    child_next: wp.array[wp.int32],
    front_offset: wp.array[wp.int64],
    complement_offset: wp.array[wp.int64],
    c0: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    row_offsets: wp.array[wp.int32],
    parent_local: wp.array[wp.int32],
    out_singular: wp.array[wp.int32],
    out_pinned: wp.array[wp.int32],
    out_dropped: wp.array[wp.int32],
    out_fronts: wp.array[wp.float64],
    out_blocks: wp.array[wp.float64],
    out_status: wp.array[wp.int32],
) -> None:
    # The CPU device's whole numeric factorization, one thread: the singular components pinned
    # (``mark_components_and_seed_blocks``, ``pin_singular_components``), then the fronts in
    # postorder (``serial_fronts``). A front is formed on a stack, above its children's Schur
    # complements, from its entries of the operator and those complements, factored, and its own
    # complement stored where the first of theirs lay. Only one branch's fronts are held at a time
    # (6 % of all on ``bunny``, 5 % on ``sphere_large``), so they stay in the cache; an arena of
    # all of them, as CUDA factors a level at once, cost a fifth of the time in page faults alone.
    out_status[0] = 0
    out_status[1] = 0
    for i in range(out_singular.shape[0]):
        out_singular[i] = 1
    for i in range(out_singular.shape[0]):
        mark_component_row(i, offsets, columns, values, labels, tolerance, out_singular,
                           out_pinned, out_dropped)  # fmt: skip
    for c in range(component_label.shape[0]):
        pin_component(c, component_label, component_last, perm, out_singular, out_pinned,
                      out_dropped, out_status)  # fmt: skip
    for p in range(order.shape[0]):
        k = order[p]
        base = front_offset[k]
        size = front_size[k]
        width = ncol[k]
        clear_front_native(out_fronts, base, out_blocks, block_offset[k], size, width)
        # A pinned row's diagonal is the identity's even where the operator stores none; its
        # stored entry, if any, is written after.
        for i in range(width):
            if out_pinned[c0[k] + i] != 0:
                out_fronts[front_index(base, wp.int64(size), i, i)] = wp.float64(1.0)
        for q in range(entry_offsets[k], entry_offsets[k + 1]):
            e = entry_order[q]
            out_fronts[base + entry_target[e]] = front_entry_value(
                e, values, entry_source, entry_row, entry_column, out_pinned, sign
            )
        child = child_first[k]
        while child >= 0:
            extend_add_native(out_fronts, complement_offset[child],
                              front_size[child] - ncol[child], base, size, parent_local,
                              row_offsets[child])  # fmt: skip
            child = child_next[child]
        if factor_front_native(out_fronts, base, out_blocks, block_offset[k], size, width) != 0:
            out_status[0] = 1
        store_complement_native(out_fronts, base, size, width, complement_offset[k])


# --------------------------------------------------------------------------------------
# Triangular solves
# --------------------------------------------------------------------------------------


@wp.func
def chunk_dot(
    blocks: wp.array[wp.float64],
    block: wp.int64,
    stride: wp.int64,
    values: wp.array[wp.float64],
    source: wp.int32,
    count: wp.int32,
) -> wp.float64:
    # ``sum_j blocks[block + j stride] values[source + j]`` over ``j < count <= CHUNK``, in four
    # independent accumulators: a dependent ``float64`` FMA is slow on consumer parts.
    acc = wp.vec4d()
    for jj in range(CHUNK):
        j = wp.int32(jj)
        if j < count:
            acc[j % 4] += blocks[block + wp.int64(j) * stride] * values[source + j]
    return (acc[0] + acc[1]) + (acc[2] + acc[3])


@wp.func
def forward_gather_row(
    level_rows: wp.array[wp.int32],
    rhs: wp.array[wp.float64],
    perm: wp.array[wp.int32],
    pinned: wp.array[wp.int32],
    contribution_offsets: wp.array[wp.int32],
    contribution_pair: wp.array[wp.int32],
    pair_values: wp.array[wp.float64],
    n: wp.int32,
    n_pairs: wp.int32,
    t: wp.int32,
    column: wp.int32,
    out_gathered: wp.array[wp.float64],
) -> None:
    # Entry ``t`` of the level-major rows of the forward right-hand side: the original entry plus
    # every descendant's contribution (their solve blocks' lower rows carry the sign), summed in a
    # fixed order.
    i = level_rows[t]
    value = rhs[column * n + perm[i]]
    pairs = wp.int64(column) * wp.int64(n_pairs)
    for e in range(contribution_offsets[t], contribution_offsets[t + 1]):
        value += pair_values[pairs + wp.int64(contribution_pair[e])]
    if pinned[i] != 0:
        value = wp.float64(0.0)
    out_gathered[column * n + i] = value


# The forward sweep's gather a level at a time: one level's rows (``[start, start + count)`` of
# the level-major maps), the per-entry body above. Declined (2026-12-27): folding it into
# ``forward_rows``, whose every row would gather its whole front again; at the leaves, where a fold
# is two loads an entry, not issuing this launch at all saves 2 us of a 72-125 us solve.
@wp.kernel
def forward_gather(
    level_rows: wp.array[wp.int32],
    rhs: wp.array[wp.float64],
    perm: wp.array[wp.int32],
    pinned: wp.array[wp.int32],
    contribution_offsets: wp.array[wp.int32],
    contribution_pair: wp.array[wp.int32],
    pair_values: wp.array[wp.float64],
    n: wp.int32,
    n_pairs: wp.int32,
    start: wp.int32,
    out_gathered: wp.array[wp.float64],
) -> None:
    t0, column = wp.tid()
    forward_gather_row(
        level_rows, rhs, perm, pinned, contribution_offsets, contribution_pair, pair_values, n,
        n_pairs, start + t0, column, out_gathered,
    )  # fmt: skip


@wp.func
def group_entry(
    idx: wp.int32, padded: wp.int32, lanes: wp.int32, count: wp.int32
) -> tuple[wp.int32, wp.int32, wp.int32, wp.int32]:
    # A grouped solve launch's thread ``idx``: its column (``padded`` threads a column, a whole
    # number of warps), its row of the level (clamped to the last, so a padding lane reads a real
    # row), its lane in the row's group of ``lanes``, and ``1`` when the row is real.
    column = idx // padded
    local = idx - column * padded
    row = local // lanes
    return column, wp.min(row, count - 1), local - row * lanes, wp.where(row < count, 1, 0)


@wp.func
def forward_row(
    t: wp.int32,
    column: wp.int32,
    lane: wp.int32,
    lanes: wp.int32,
    live: wp.int32,
    row_count: wp.array[wp.int32],
    row_target: wp.array[wp.int32],
    row_node: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    row_offsets: wp.array[wp.int32],
    blocks: wp.array[wp.float64],
    gathered: wp.array[wp.float64],
    n: wp.int32,
    n_pairs: wp.int32,
    out_forward: wp.array[wp.float64],
    out_pair_values: wp.array[wp.float64],
) -> None:
    # Solve-block row ``t`` of the forward product, by a group of ``lanes`` lanes: lane ``l``
    # forms chunks ``l``, ``l + lanes``, ..., the group sums them by a fixed butterfly
    # (``reduce.warp_group_sum_float``) and its first lane stores the row. ``live`` is 0 on a
    # padding lane, which only takes part in the sum. The CPU device takes ``forward_front_native``.
    k = row_node[t]
    size = front_size[k]
    width = ncol[k]
    first = c0[k]
    target = row_target[t]
    # The row's index in its block, from its target: a column's forward entry ``first + r``, or
    # a lower row's contribution ``-1 - pair`` with ``pair = row_offset + r - width``.
    row = wp.where(target >= 0, target - first, width + (-1 - target) - row_offsets[k])
    base = block_offset[k]
    offset = column * n + first
    value = wp.float64(0.0)
    for c in range(lane, row_count[t] * live, lanes):
        value += chunk_dot(
            blocks, base + wp.int64(c * CHUNK) * wp.int64(size) + wp.int64(row), wp.int64(size),
            gathered,
            offset + c * CHUNK, wp.min(CHUNK, width - c * CHUNK),
        )  # fmt: skip
    value = warp_group_sum_float(lanes, value)
    if live == 1 and lane == 0:
        # A diagonal-block row is the forward solution's entry; a lower row is a contribution to
        # an ancestor (``-1 - pair``).
        if target >= 0:
            out_forward[column * n + target] = value
        else:
            out_pair_values[wp.int64(column) * wp.int64(n_pairs) + wp.int64(-1 - target)] = value


@wp.func
def backward_column(
    t: wp.int32,
    column: wp.int32,
    lane: wp.int32,
    lanes: wp.int32,
    live: wp.int32,
    row_first: wp.array[wp.int32],
    row_count: wp.array[wp.int32],
    row_target: wp.array[wp.int32],
    row_node: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    row_offsets: wp.array[wp.int32],
    rows: wp.array[wp.int32],
    pinned: wp.array[wp.int32],
    blocks: wp.array[wp.float64],
    forward: wp.array[wp.float64],
    perm: wp.array[wp.int32],
    refined: wp.array[wp.float64],
    n: wp.int32,
    out_correction: wp.array[wp.float64],
) -> None:
    # Column ``t`` of the backward product, by a group of lanes as ``forward_row`` takes a row.
    # Its ancestors' entries of ``out_correction`` were finished by an earlier level; it writes
    # only its own.
    k = row_node[t]
    i = row_target[t]
    first = c0[k]
    width = ncol[k]
    size = front_size[k]
    # Column ``i - first`` of the solve block, column-major with ``size`` rows.
    block = block_offset[k] + wp.int64(i - first) * wp.int64(size)
    offset = column * n
    value = wp.float64(0.0)
    for c in range(row_first[t] + lane, row_count[t] * live, lanes):
        # ``CHUNK`` entries of the solve-block column, transposed, against the supernode's
        # forward entries and its ancestors' finished solution entries, in four independent
        # accumulators.
        chunk_first = c * CHUNK
        acc = wp.vec4d()
        for kk in range(CHUNK):
            kc = chunk_first + wp.int32(kk)
            if kc < width:
                acc[wp.int32(kk) % 4] += blocks[block + wp.int64(kc)] * forward[offset + first + kc]
            elif kc < size:
                acc[wp.int32(kk) % 4] += (
                    blocks[block + wp.int64(kc)]
                    * out_correction[offset + rows[row_offsets[k] + kc - width]]
                )
        value += (acc[0] + acc[1]) + (acc[2] + acc[3])
    value = warp_group_sum_float(lanes, value)
    if live == 1 and lane == 0:
        # Entry ``i`` of the correction (in elimination order, which the next level's backward
        # tasks read), also added to the refined solution at its operator row: every row is
        # finished by exactly one level, so this is the whole correction's scatter.
        if pinned[i] != 0:
            value = wp.float64(0.0)
        out_correction[offset + i] = value
        target = offset + perm[i]
        refined[target] = refined[target] + value


# The triangular solve a level at a time on CUDA: each launch runs one level's rows of one sweep
# (``[start, start + count)`` of the level-major maps), a group of ``lanes`` threads a row, over a
# whole number of warps a column (the groups' shuffles need every lane).
@wp.kernel
def forward_rows(
    row_count: wp.array[wp.int32],
    row_target: wp.array[wp.int32],
    row_node: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    row_offsets: wp.array[wp.int32],
    blocks: wp.array[wp.float64],
    gathered: wp.array[wp.float64],
    n: wp.int32,
    n_pairs: wp.int32,
    start: wp.int32,
    count: wp.int32,
    lanes: wp.int32,
    padded: wp.int32,
    out_forward: wp.array[wp.float64],
    out_pair_values: wp.array[wp.float64],
) -> None:
    column, r, lane, live = group_entry(wp.int32(wp.tid()), padded, lanes, count)
    forward_row(
        start + r, column, lane, lanes, live, row_count, row_target, row_node, ncol, front_size,
        c0, block_offset, row_offsets, blocks, gathered, n, n_pairs, out_forward, out_pair_values,
    )  # fmt: skip


@wp.kernel
def backward_columns(
    row_first: wp.array[wp.int32],
    row_count: wp.array[wp.int32],
    row_target: wp.array[wp.int32],
    row_node: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    row_offsets: wp.array[wp.int32],
    rows: wp.array[wp.int32],
    pinned: wp.array[wp.int32],
    blocks: wp.array[wp.float64],
    forward: wp.array[wp.float64],
    perm: wp.array[wp.int32],
    refined: wp.array[wp.float64],
    n: wp.int32,
    start: wp.int32,
    count: wp.int32,
    lanes: wp.int32,
    padded: wp.int32,
    out_correction: wp.array[wp.float64],
) -> None:
    column, r, lane, live = group_entry(wp.int32(wp.tid()), padded, lanes, count)
    backward_column(
        start + r, column, lane, lanes, live, row_first, row_count, row_target, row_node, ncol,
        front_size, c0, block_offset, row_offsets, rows, pinned, blocks, forward, perm, refined,
        n, out_correction,
    )  # fmt: skip


# A front's part of the CPU device's triangular solve, natively, ``n_columns`` right-hand sides at
# a time over its solve block: forward, the block's columns by the front's gathered entries into
# its own forward entries and its rows' stretch of ``pairs``, which is then added into the entries
# its ancestors gather.
_FORWARD_FRONT = """
#if !defined(__CUDA_ARCH__)
const int64_t m = size, w = ncol, below = size - ncol;
const int* __restrict__ target = rows.data + row_offset;
for (int64_t q = 0; q < n_columns; ++q) {
    double* x = gathered.data + q * n;
    const double* __restrict__ source = x + first;
    double* __restrict__ own = forward.data + q * n + first;
    double* __restrict__ lower = pairs.data + q * n_pairs + row_offset;
    for (int64_t r = 0; r < w; ++r)
        own[r] = 0.0;
    for (int64_t r = 0; r < below; ++r)
        lower[r] = 0.0;
    int64_t c = 0;
    for (; c + 4 <= w; c += 4) {
        const double *__restrict__ b0 = blocks.data + block + c * m, *__restrict__ b1 = b0 + m,
                     *__restrict__ b2 = b1 + m, *__restrict__ b3 = b2 + m;
        const double x0 = source[c], x1 = source[c + 1], x2 = source[c + 2], x3 = source[c + 3];
        for (int64_t r = c; r < w; ++r)
            own[r] += b0[r] * x0 + b1[r] * x1 + b2[r] * x2 + b3[r] * x3;
        b0 += w, b1 += w, b2 += w, b3 += w;
        for (int64_t r = 0; r < below; ++r)
            lower[r] += b0[r] * x0 + b1[r] * x1 + b2[r] * x2 + b3[r] * x3;
    }
    for (; c < w; ++c) {
        const double* __restrict__ b0 = blocks.data + block + c * m;
        const double x0 = source[c];
        for (int64_t r = c; r < w; ++r)
            own[r] += b0[r] * x0;
        b0 += w;
        for (int64_t r = 0; r < below; ++r)
            lower[r] += b0[r] * x0;
    }
    for (int64_t r = 0; r < below; ++r)
        x[target[r]] += lower[r];
}
#endif
"""


@wp.func_native(_FORWARD_FRONT)
def forward_front_native(
    blocks: wp.array[wp.float64],
    block: wp.int64,
    size: wp.int32,
    ncol: wp.int32,
    first: wp.int32,
    rows: wp.array[wp.int32],
    row_offset: wp.int32,
    n: wp.int64,
    n_columns: wp.int32,
    n_pairs: wp.int64,
    gathered: wp.array[wp.float64],
    forward: wp.array[wp.float64],
    pairs: wp.array[wp.float64],
) -> None: ...


# Backward: the transposed block by the front's forward entries and its ancestors' finished ones,
# gathered into its rows' stretch of ``pairs`` first.
_BACKWARD_FRONT = """
#if !defined(__CUDA_ARCH__)
#if defined(__AVX512F__)
constexpr int W = 8;
#else
constexpr int W = 4;
#endif
typedef double vec __attribute__((vector_size(W * 8), aligned(8)));
const int64_t m = size, w = ncol, below = size - ncol;
const int* __restrict__ source = rows.data + row_offset;
// ``total[k] += sum_r b[k m + r] x[r]`` of four columns (or one) at once.
auto dot = [&](auto count, const double* b, const double* x, int64_t length,
               double* total) __attribute__((always_inline)) {
    constexpr int R = decltype(count)::R;
    vec sum[R] = {};
    int64_t r = 0;
    for (; r + W <= length; r += W)
        for (int k = 0; k < R; ++k)
            sum[k] += *(const vec*)(b + k * m + r) * *(const vec*)(x + r);
    for (int k = 0; k < R; ++k) {
        for (int l = 0; l < W; ++l)
            total[k] += sum[k][l];
        for (int64_t t = r; t < length; ++t)
            total[k] += b[k * m + t] * x[t];
    }
};
struct Four { enum { R = 4 }; };
struct One { enum { R = 1 }; };
for (int64_t q = 0; q < n_columns; ++q) {
    double* x = correction.data + q * n;
    const double* own = forward.data + q * n + first;
    double* __restrict__ lower = pairs.data + q * n_pairs + row_offset;
    for (int64_t r = 0; r < below; ++r)
        lower[r] = x[source[r]];
    int64_t c = 0;
    for (; c + 4 <= w; c += 4) {
        const double* b = blocks.data + block + c * m;
        double total[4] = {};
        dot(Four{}, b + c, own + c, w - c, total);
        dot(Four{}, b + w, lower, below, total);
        for (int k = 0; k < 4; ++k)
            x[first + c + k] = total[k];
    }
    for (; c < w; ++c) {
        const double* b = blocks.data + block + c * m;
        double total[1] = {};
        dot(One{}, b + c, own + c, w - c, total);
        dot(One{}, b + w, lower, below, total);
        x[first + c] = total[0];
    }
}
#endif
"""


@wp.func_native(_BACKWARD_FRONT)
def backward_front_native(
    blocks: wp.array[wp.float64],
    block: wp.int64,
    size: wp.int32,
    ncol: wp.int32,
    first: wp.int32,
    rows: wp.array[wp.int32],
    row_offset: wp.int32,
    n: wp.int64,
    n_columns: wp.int32,
    n_pairs: wp.int64,
    forward: wp.array[wp.float64],
    correction: wp.array[wp.float64],
    pairs: wp.array[wp.float64],
) -> None: ...


# The CPU device's triangular solve, one thread: the CPU runs a launch's threads one after
# another, so a level's launches buy it nothing. The fronts are taken in elimination order, in
# which a front comes after its children, so each block is read once a sweep and no map of the
# levels' rows is needed. Declined on CUDA, as one block over the levels from
# the root down: the top of a nested dissection is no chain of narrow levels (every level, the
# root's dense front included, holds 5 000-15 000 entries on the patch meshes), so the block ran
# at one SM's ``float64`` rate, 5-7x the launches on 2.5 k-20 k rows and 50x at 82 k. Declined
# too: one launch of resident blocks (at most one an SM) crossing phases at a device-wide spin
# barrier (an atomic counter, lane 0 a block spinning): bit-identical, but 1.02-1.09x the replayed
# launches on the patch meshes and 1.30x at 82 k rows with two columns, at every grid from 8 to
# 170 blocks. In a replayed graph a dependent launch's gap is ~0.6 us (30 empty launches in
# 18.5 us) and the barrier costs ~0.7-0.9 us, so the gaps are ~18 of ``saddle_small``'s ~98 us a
# solve and the rest is each phase's own latency.
@wp.kernel
def solve_fronts_serial(
    n_columns: wp.int32,
    rhs: wp.array[wp.float64],
    perm: wp.array[wp.int32],
    pinned: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    row_offsets: wp.array[wp.int32],
    rows: wp.array[wp.int32],
    blocks: wp.array[wp.float64],
    n: wp.int32,
    n_pairs: wp.int32,
    refined: wp.array[wp.float64],
    gathered: wp.array[wp.float64],
    forward: wp.array[wp.float64],
    pair_values: wp.array[wp.float64],
    out_correction: wp.array[wp.float64],
) -> None:
    # ``out_correction = A^{-1} rhs`` in elimination order, added into ``refined`` at the operator's
    # rows. A pinned row's gathered entry and correction are zero.
    n64 = wp.int64(n)
    pairs = wp.int64(n_pairs)
    for column in range(n_columns):
        for i in range(n):
            gathered[column * n + i] = rhs[column * n + perm[i]]
    n_sn = ncol.shape[0]
    for k in range(n_sn):
        first = c0[k]
        for i in range(first, first + ncol[k]):
            if pinned[i] != 0:
                for column in range(n_columns):
                    gathered[column * n + i] = wp.float64(0.0)
        forward_front_native(blocks, block_offset[k], front_size[k], ncol[k], first, rows,
                             row_offsets[k], n64, n_columns, pairs, gathered, forward,
                             pair_values)  # fmt: skip
    for up in range(n_sn):
        k = n_sn - 1 - up
        first = c0[k]
        backward_front_native(blocks, block_offset[k], front_size[k], ncol[k], first, rows,
                              row_offsets[k], n64, n_columns, pairs, forward, out_correction,
                              pair_values)  # fmt: skip
        for i in range(first, first + ncol[k]):
            for column in range(n_columns):
                if pinned[i] != 0:
                    out_correction[column * n + i] = wp.float64(0.0)
                target = column * n + perm[i]
                refined[target] = refined[target] + out_correction[column * n + i]


# --------------------------------------------------------------------------------------
# Iterative refinement
# --------------------------------------------------------------------------------------


@wp.kernel
def refine_start(
    rhs: wp.array[wp.float64],
    n: wp.int32,
    state: wp.array[wp.int32],
    rhs_scale: wp.array[wp.float64],
    componentwise: wp.int32,
    initial: wp.array[wp.float64],
    keep_initial: wp.int32,
    out_solution: wp.array[wp.float64],
    out_initial: wp.array[wp.float64],
) -> None:
    # Arm the refinement loop, record each column's largest right-hand-side entry (the normwise
    # test's scale; the componentwise one never reads it), and start the solution from the
    # caller's initial guess -- which may be ``out_solution`` itself, each entry read and written
    # by its own thread -- keeping a copy in ``out_initial`` with ``keep_initial`` set.
    i, column = wp.tid()
    guess = initial[column * n + i]
    out_solution[column * n + i] = guess
    if keep_initial != 0:
        out_initial[column * n + i] = guess
    if i == 0 and column == 0:
        state[REFINE_CONDITION] = 0
        state[REFINE_PENDING] = 0
        state[REFINE_ROUND] = 0
    if componentwise == 0:
        # The lanes of a warp sharing a column reduce in registers and the lowest commits once
        # (``peer_commit_extremum``), the same maximum bit for bit: a ``float64`` maximum is a
        # compare-and-swap loop, which a lane-per-row commit serialized on a long column even
        # reading first.
        peer_commit_extremum(rhs_scale, column, wp.abs(rhs[column * n + i]), EXTREMUM_MAX)


@wp.kernel
def unrefined_start(
    rhs: wp.array[wp.float64],
    sign: wp.float64,
    n: wp.int32,
    keep_initial: wp.int32,
    out_residual: wp.array[wp.float64],
    out_solution: wp.array[wp.float64],
    out_initial: wp.array[wp.float64],
) -> None:
    # An unrefined solve's start: the refinement's first round from a zero guess with no test,
    # so the factored operator's right-hand side is ``residual_test``'s from that guess, ``rhs``
    # times ``sign``, and the solution the backward sweep adds into starts at zero (kept in
    # ``out_initial`` with ``keep_initial`` set, for the null space's constant). ``rhs`` may be
    # ``out_solution`` itself, each entry read and written by its own thread.
    i, column = wp.tid()
    k = column * n + i
    out_residual[k] = sign * rhs[k]
    out_solution[k] = wp.float64(0.0)
    if keep_initial != 0:
        out_initial[k] = wp.float64(0.0)


@wp.func
def refine_close(cap: wp.int32, state: wp.array[wp.int32]) -> None:
    # Close a refinement round: continue while some row is above tolerance, up to ``cap`` solves.
    state[REFINE_CONDITION] = wp.where(
        state[REFINE_PENDING] != 0 and state[REFINE_ROUND] < cap, 1, 0
    )
    state[REFINE_PENDING] = 0
    state[REFINE_ROUND] = state[REFINE_ROUND] + 1


@wp.kernel
def residual_test(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    solution: wp.array[wp.float64],
    rhs: wp.array[wp.float64],
    rhs_scale: wp.array[wp.float64],
    dropped: wp.array[wp.int32],
    sign: wp.float64,
    n: wp.int32,
    tolerance: wp.float64,
    componentwise: wp.int32,
    close_cap: wp.int32,
    state: wp.array[wp.int32],
    out_residual: wp.array[wp.float64],
) -> None:
    # ``rhs - A x`` in ``float64``, and whether it is still above ``tolerance``: against each
    # row's own scale ``(|A| |x| + |b|)_i`` (componentwise, the Oettli-Prager backward error; for
    # a solution spanning many orders of magnitude) or against the larger of that and the column's
    # largest ``|b|`` (normwise; the row scale keeps a row the residual's own rounding dominates
    # from never passing). Stored times ``sign``: the factored operator's right-hand side.
    i, column = wp.tid()
    offset = column * n
    total, scale = residual_and_scale(offsets, columns, values, solution, rhs, offset, i)
    out_residual[offset + i] = sign * total
    if componentwise == 0:
        scale = wp.max(scale, rhs_scale[column])
    # A dropped row (a singular component's pin) holds whatever the right-hand side's own
    # inconsistency left there, which no refinement removes. Spelled as "not within": a NaN
    # residual or scale fails the test rather than passing it.
    if dropped[i] == 0 and not (wp.abs(total) <= tolerance * scale):
        state[REFINE_PENDING] = 1
    # A non-negative ``close_cap`` (the CPU device only, whose launch runs its threads in turn)
    # has the last thread close the round, ``refine_advance``'s launch.
    if close_cap >= 0 and i == n - 1 and column == out_residual.shape[0] // n - 1:
        refine_close(close_cap, state)


@wp.kernel
def refine_advance(cap: wp.int32, state: wp.array[wp.int32]) -> None:
    refine_close(cap, state)


# Positions of a component's rows one block of ``null_space_partials`` sums.
NULL_SPACE_CHUNK = 1024


@wp.func
def null_space_partial(
    b: wp.int32,
    lane: wp.int32,
    component_offsets: wp.array[wp.int32],
    component_rows: wp.array[wp.int32],
    component_label: wp.array[wp.int32],
    chunk_offsets: wp.array[wp.int32],
    chunk_bound: wp.int32,
    singular: wp.array[wp.int32],
    initial: wp.array[wp.float64],
    solution: wp.array[wp.float64],
    n: wp.int32,
    out_partials: wp.array[wp.float64],
) -> None:
    # Block ``b`` of ``null_space_partials``, lane ``lane``. Block-collective.
    chunk = b % chunk_bound
    column = b // chunk_bound
    if chunk >= chunk_offsets[chunk_offsets.shape[0] - 1]:
        return
    component = offset_owner(chunk_offsets, chunk)
    if singular[component_label[component]] == 0:
        return
    offset = column * n
    start = component_offsets[component] + (chunk - chunk_offsets[component]) * NULL_SPACE_CHUNK
    stop = wp.min(start + NULL_SPACE_CHUNK, component_offsets[component + 1])
    local = wp.float64(0.0)
    k = start + lane
    while k < stop:
        r = component_rows[k]
        local += solution[offset + r] - initial[offset + r]
        k += wp.block_dim()
    total = block_sum(local)
    if lane == 0:
        out_partials[column * chunk_bound + chunk] = total


@wp.kernel
def null_space_partials(
    component_offsets: wp.array[wp.int32],
    component_rows: wp.array[wp.int32],
    component_label: wp.array[wp.int32],
    chunk_offsets: wp.array[wp.int32],
    chunk_bound: wp.int32,
    singular: wp.array[wp.int32],
    initial: wp.array[wp.float64],
    solution: wp.array[wp.float64],
    n: wp.int32,
    out_partials: wp.array[wp.float64],
) -> None:
    # A singular component's constant offset, first half: the solve held one row at zero, so the
    # component is shifted to the initial guess's mean, the answer conjugate gradient returns from
    # it. One block per ``NULL_SPACE_CHUNK`` of a component's rows sums its ``solution - initial``;
    # ``null_space_means`` adds a component's chunks in order, so the shift is reproducible.
    b, lane = wp.tid()
    null_space_partial(
        b,
        lane,
        component_offsets,
        component_rows,
        component_label,
        chunk_offsets,
        chunk_bound,
        singular,
        initial,
        solution,
        n,
        out_partials,
    )


@wp.func
def null_space_mean(
    component: wp.int32,
    column: wp.int32,
    component_offsets: wp.array[wp.int32],
    component_label: wp.array[wp.int32],
    chunk_offsets: wp.array[wp.int32],
    chunk_bound: wp.int32,
    singular: wp.array[wp.int32],
    partials: wp.array[wp.float64],
    out_means: wp.array[wp.float64],
) -> None:
    # Thread ``(component, column)`` of ``null_space_means``.
    if singular[component_label[component]] == 0:
        return
    total = wp.float64(0.0)
    for k in range(chunk_offsets[component], chunk_offsets[component + 1]):
        total += partials[column * chunk_bound + k]
    count = component_offsets[component + 1] - component_offsets[component]
    out_means[column * component_label.shape[0] + component] = total / wp.float64(count)


@wp.kernel
def null_space_means(
    component_offsets: wp.array[wp.int32],
    component_label: wp.array[wp.int32],
    chunk_offsets: wp.array[wp.int32],
    chunk_bound: wp.int32,
    singular: wp.array[wp.int32],
    partials: wp.array[wp.float64],
    out_means: wp.array[wp.float64],
) -> None:
    # Second step: a singular component's mean offset, its chunk partials summed in chunk order by
    # one thread a component and column (a non-singular component's is never read).
    component, column = wp.tid()
    null_space_mean(component, column, component_offsets, component_label, chunk_offsets,
                    chunk_bound, singular, partials, out_means)  # fmt: skip


@wp.func
def null_space_shift_entry(
    p: wp.int32,
    column: wp.int32,
    component_offsets: wp.array[wp.int32],
    component_rows: wp.array[wp.int32],
    component_label: wp.array[wp.int32],
    singular: wp.array[wp.int32],
    means: wp.array[wp.float64],
    n: wp.int32,
    solution: wp.array[wp.float64],
) -> None:
    # Thread ``(p, column)`` of ``null_space_shift``.
    component = offset_owner(component_offsets, p)
    if singular[component_label[component]] == 0:
        return
    r = column * n + component_rows[p]
    solution[r] = solution[r] - means[column * component_label.shape[0] + component]


@wp.kernel
def null_space_shift(
    component_offsets: wp.array[wp.int32],
    component_rows: wp.array[wp.int32],
    component_label: wp.array[wp.int32],
    singular: wp.array[wp.int32],
    means: wp.array[wp.float64],
    n: wp.int32,
    solution: wp.array[wp.float64],
) -> None:
    # Last step: each row of a singular component subtracts its component's mean offset.
    p, column = wp.tid()
    null_space_shift_entry(p, column, component_offsets, component_rows, component_label,
                           singular, means, n, solution)  # fmt: skip


@wp.kernel
def null_space_serial(
    component_offsets: wp.array[wp.int32],
    component_rows: wp.array[wp.int32],
    component_label: wp.array[wp.int32],
    chunk_offsets: wp.array[wp.int32],
    chunk_bound: wp.int32,
    n_columns: wp.int32,
    singular: wp.array[wp.int32],
    initial: wp.array[wp.float64],
    n: wp.int32,
    partials: wp.array[wp.float64],
    means: wp.array[wp.float64],
    solution: wp.array[wp.float64],
) -> None:
    # The CPU device's null-space projection in one one-lane block: ``null_space_partials``'
    # blocks, ``null_space_means``' threads and ``null_space_shift``'s, each launch's in its order,
    # which that device runs one after another anyway; so the shift is theirs to the bit.
    # ``partials`` and ``means`` are the launches' scratch, ``solution`` shifted in place.
    for b in range(chunk_bound * n_columns):
        null_space_partial(b, 0, component_offsets, component_rows, component_label,
                           chunk_offsets, chunk_bound, singular, initial, solution, n,
                           partials)  # fmt: skip
    for component in range(component_label.shape[0]):
        for column in range(n_columns):
            null_space_mean(component, column, component_offsets, component_label,
                            chunk_offsets, chunk_bound, singular, partials, means)  # fmt: skip
    for p in range(n):
        for column in range(n_columns):
            null_space_shift_entry(p, column, component_offsets, component_rows,
                                   component_label, singular, means, n, solution)  # fmt: skip


# --------------------------------------------------------------------------------------
# Symbolic analysis: nested dissection
# --------------------------------------------------------------------------------------
#
# ``ordito.cholesky`` bisects every subset of one depth at once. The live vertices sit in
# ``vertices``, grouped by subset (a *segment*, numbered within its depth); per depth the device
# forms each segment's principal axis, sorts the segment along it, marks the pattern edges that
# cross the median and splits off the separator, the last block to mark keeping the tree's
# bookkeeping (node ids, sizes, intervals of the elimination order), a few entries per segment.
#
# The halves of a split lie in place in the sorted order, the separator's rows and the leaves among
# them: a segment of the next depth is a *range* of that order with holes, which its moments pass
# over and its sort moves past the live vertices. Nothing compacts them in between (a relabelling
# pass, a scan of its flags and a compaction a depth, a third of a small analysis).

# Positions of ``order`` one ``dissection_partials`` block sums, its lanes striding them. CUDA takes
# 2048 a block: a thread summing a 256-position chunk serially left a 41 k-row depth on 160
# threads, latency-bound (half of it costs 400 000 rows more than it gains on fewer, twice of it a
# few per cent everywhere). The CPU's one-lane blocks keep the 256-position serial sums.
DISSECTION_CHUNK_CUDA = 2048
DISSECTION_CHUNK_CPU = 256
moment_vector = wp.types.vector(length=9, dtype=wp.float32)


@wp.func
def segment_reference(
    vertices: wp.array[wp.int32], coordinates: wp.array[wp.vec3], start: wp.int32
) -> wp.vec3:
    # The point the segment's moments are taken about: its range's first vertex, so the second
    # moments carry the segment's own extent rather than its distance from the origin.
    return coordinates[vertices[start]]


@wp.func
def principal_axis(covariance: wp.mat33) -> wp.vec3:
    # The direction of the widest spread, not of unit length: the covariance squared six times over,
    # to a power that leaves a second direction under a thousandth of the first from a tenth's
    # difference in their variances, where either splits as well. An ``eig3`` was most of a deep
    # depth, whose segments are as many as its blocks.
    power = covariance
    for _ in range(6):
        trace = wp.trace(power)
        power = power / wp.where(trace > 0.0, trace, 1.0)
        power = power @ power
    widest = wp.int32(0)
    for axis in range(1, 3):
        if power[axis, axis] > power[widest, widest]:
            widest = wp.int32(axis)
    return power[widest]


@wp.func
def sorted_segment(keys: wp.array[wp.uint64], p: wp.int32) -> wp.int32:
    return wp.int32(keys[p] >> wp.uint64(32))


@wp.func
def live_count(segment_start: wp.array[wp.int32]) -> wp.int32:
    # The depth's live vertices: its segment starts end in their total, every slot past its
    # segments being an empty one.
    return segment_start[segment_start.shape[0] - 1]


# ``dissection_state`` slots: the tree's node count, the depth being split, and the blocks of
# ``dissection_crossings`` done with it.
DISSECTION_NODES = wp.int32(0)
DISSECTION_DEPTH = wp.int32(1)
DISSECTION_TICKET = wp.int32(2)
DISSECTION_STATE_SLOTS = 3

# A segment's rows in the segment table: its first position in the elimination order, its parent
# node, that node's depth and root, then its range of the last depth's sorted order, as a start and
# a length, and the side its separator was taken from there.
SEGMENT_RANGE = wp.int32(4)
SEGMENT_LENGTH = wp.int32(5)
SEGMENT_SIDE = wp.int32(6)
SEGMENT_ROWS = 7


@wp.func
def in_separator(
    side: wp.int32,
    upper: wp.int32,
    v: wp.int32,
    lower_mark: wp.array[wp.int32],
    upper_mark: wp.array[wp.int32],
    stamp: wp.int32,
) -> wp.bool:
    # Whether vertex ``v`` of a split segment's lower (``0``) or upper (``1``) half is in its
    # separator: the crossing endpoints, marked with the split's ``stamp``, of side ``1`` (the lower
    # half) or ``2`` (the upper), or of neither.
    if side != upper + 1:
        return False
    if upper == 0:
        return lower_mark[v] == stamp
    return upper_mark[v] == stamp


# ``dissection_sides``' tag of a long row: negative, so no side's tag (``base + 2 s + upper``)
# equals it and the crossing pass skips it.
DISSECTION_DENSE_TAG = wp.int32(-2)


@wp.kernel
def dissection_partials(
    vertices: wp.array[wp.int32],
    coordinates: wp.array[wp.vec3],
    segment_start: wp.array[wp.int32],
    segments: wp.array2d[wp.int32],
    tasks: wp.array[wp.int32],
    chunk: wp.int32,
    lower_mark: wp.array[wp.int32],
    upper_mark: wp.array[wp.int32],
    state: wp.array[wp.int32],
    tickets: wp.array[wp.int32],
    out_partials: wp.array[moment_vector],
    out_centre: wp.array[wp.vec3],
    out_axis: wp.array[wp.vec3],
) -> None:
    # One chunk of one segment's range, one block: the first and second moments of its points about
    # the segment's reference point, the rows its last split took passed over, each lane summing a
    # strided share and the block reducing them (the block reduction and the segment's sum in task
    # order are both fixed, so the axis is the same on every run). Launched over a bound on the
    # depth's task count; a block past the depth's tasks returns whole.
    #
    # The block storing a segment's last partial (``take_ticket`` on the segment's slot of the
    # zeroed ``tickets``, which it clears again for the next depth) forms the segment's centre and
    # axis from them in task order, so the axes need no launch of their own. An
    # empty segment slot has no task, so its centre and axis are not written.
    t, lane = wp.tid()
    live = live_count(segment_start)
    shifted = t + live
    if shifted >= tasks[tasks.shape[0] - 1]:
        return
    # Task ``t``'s segment and its ``[begin, end)`` positions: each segment's range in
    # ``chunk``-sized tasks, numbered segment by segment. ``tasks`` is the second half of the
    # depth's table, scanned with the starts, so each entry carries the live count in front.
    s = offset_owner(tasks, shifted)
    first = segments[SEGMENT_RANGE, s]
    begin = first + chunk * (shifted - tasks[s])
    end = wp.min(begin + chunk, first + segments[SEGMENT_LENGTH, s])
    # A range is one half of a split, so only the marks of its own side can take a row from it.
    side = segments[SEGMENT_SIDE, s]
    stamp = state[DISSECTION_DEPTH]
    reference = segment_reference(vertices, coordinates, first)
    m = moment_vector()
    p = begin + lane
    while p < end:
        v = vertices[p]
        if side == 0 or not in_separator(side, side - 1, v, lower_mark, upper_mark, stamp):
            d = coordinates[v] - reference
            m[0] += d[0]
            m[1] += d[1]
            m[2] += d[2]
            m[3] += d[0] * d[0]
            m[4] += d[0] * d[1]
            m[5] += d[0] * d[2]
            m[6] += d[1] * d[1]
            m[7] += d[1] * d[2]
            m[8] += d[2] * d[2]
        p += wp.block_dim()
    total = block_sum(m)
    if lane != 0:
        return
    out_partials[t] = total
    ticket = take_ticket(tickets, s, wp.int32(0))
    if last_ticket(ticket, tasks[s + 1] - tasks[s]) == 0:
        return
    tickets[s] = 0
    if segment_start[s + 1] > segment_start[s]:
        # The non-empty segment's centroid and the principal axis of its covariance, from its
        # tasks' partial moments summed in task order. In ``float32``, as all a split's geometry:
        # the axis only orients the cut, and the offsets are from a point of the segment.
        sums = moment_vector()
        for task in range(tasks[s], tasks[s + 1]):
            sums += out_partials[task - live]
        count = wp.float32(segment_start[s + 1] - segment_start[s])
        mean = wp.vec3(sums[0], sums[1], sums[2]) / count
        out_centre[s] = reference + mean
        out_axis[s] = principal_axis(
            wp.mat33(
                sums[3], sums[4], sums[5],
                sums[4], sums[6], sums[7],
                sums[5], sums[7], sums[8],
            ) / count - wp.outer(mean, mean)
        )  # fmt: skip


@wp.func
def lower_half_rows(count: wp.int32) -> wp.int32:
    # The rows of a ``count``-row segment below its median: the first half of its sorted order.
    return count // 2


@wp.func
def median_side(p: wp.int32, start: wp.int32, count: wp.int32) -> wp.int32:
    # Which half of its segment (``count`` rows from ``start``) sorted position ``p`` falls in:
    # ``0`` the lower, ``1`` the upper. ``dissection_sides``, ``dissection_keys`` and
    # ``dissection_children`` split by this one rule.
    return wp.where(p - start >= lower_half_rows(count), 1, 0)


@wp.kernel
def dissection_keys(
    coordinates: wp.array[wp.vec3],
    last_start: wp.array[wp.int32],
    separator_side: wp.array[wp.int32],
    separator_node: wp.array[wp.int32],
    child_next: wp.array[wp.int32],
    child_leaf: wp.array[wp.int32],
    lower_mark: wp.array[wp.int32],
    upper_mark: wp.array[wp.int32],
    state: wp.array[wp.int32],
    centre: wp.array[wp.vec3],
    axis: wp.array[wp.vec3],
    keys: wp.array[wp.uint64],
    vertices: wp.array[wp.int32],
    out_node: wp.array[wp.int32],
) -> None:
    # What the last depth's split made of the vertex at a sorted position, and its key for this
    # depth's sort, in place. It leaves the live set as its segment's separator (the side with fewer
    # marked endpoints) or as a leaf's row, which name its node, or goes on in the segment of its
    # half, keyed by that segment, then by its projection on the segment's axis. A position that
    # leaves, or was past the live vertices already, takes a key above every segment's
    # (``last_start``'s slot count), so the sort over the whole buffer moves it past the live ones.
    # After the last depth nothing goes on, and the pass names the last nodes.
    p = wp.int32(wp.tid())
    dead = (wp.uint64(last_start.shape[0]) << wp.uint64(32)) | wp.uint64(0xFFFFFFFF)
    if p >= live_count(last_start):
        keys[p] = dead
        return
    s = sorted_segment(keys, p)
    v = vertices[p]
    start = last_start[s]
    upper = median_side(p, start, last_start[s + 1] - start)
    stamp = state[DISSECTION_DEPTH]
    if in_separator(separator_side[s], upper, v, lower_mark, upper_mark, stamp):
        out_node[v] = separator_node[s]
        keys[p] = dead
        return
    child = 2 * s + upper
    leaf = child_leaf[child]
    if leaf >= 0:
        out_node[v] = leaf
        keys[p] = dead
        return
    t = child_next[child]
    bits = ordered_float_bits(wp.dot(coordinates[v] - centre[t], axis[t]))
    keys[p] = (wp.uint64(t) << wp.uint64(32)) | wp.uint64(bits)


@wp.kernel
def dissection_sides(
    keys: wp.array[wp.uint64],
    vertices: wp.array[wp.int32],
    segment_start: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    state: wp.array[wp.int32],
    out_tag: wp.array[wp.int32],
) -> None:
    # Each sorted vertex's side of its segment's median, as ``base + 2 segment + upper`` with
    # ``base`` the depth times twice the segment slots: tags of earlier depths are all below it, so
    # the array needs no reset between depths. A long row (``array.csr_row_long``, a fan's hub)
    # takes ``DISSECTION_DENSE_TAG`` instead, which no side's tag equals: its edges cross no split
    # and it is never a separator's, so it rides its half to a leaf, from which
    # ``dissection_long_rows`` moves it into the dense root.
    p = wp.int32(wp.tid())
    if p >= live_count(segment_start):
        return
    v = vertices[p]
    if csr_row_long(offsets, v):
        out_tag[v] = DISSECTION_DENSE_TAG
        return
    base = 2 * (segment_start.shape[0] - 1) * state[DISSECTION_DEPTH]
    s = sorted_segment(keys, p)
    start = segment_start[s]
    upper = median_side(p, start, segment_start[s + 1] - start)
    out_tag[v] = base + 2 * s + upper


@wp.func
def mark_crossings(
    p: wp.int32,
    keys: wp.array[wp.uint64],
    vertices: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    tag: wp.array[wp.int32],
    stamp: wp.int32,
    lower_mark: wp.array[wp.int32],
    upper_mark: wp.array[wp.int32],
    counts: wp.array[wp.int32],
) -> None:
    # The pattern edges from a segment's lower half to its upper half: both endpoints marked with
    # this depth's ``stamp``, and each segment's count of marked endpoints per side (an upper
    # endpoint counted by the first thread to mark it). Declined (2026-11-13): the lower count
    # pooled over a warp's peers (``reduce.peer_counted_add``) read 0.98-1.03x on sphere_med and
    # bunny; only separator vertices count, too few to contend.
    u = vertices[p]
    t = tag[u]
    if t < 0 or (t & 1) != 0:
        return
    s = sorted_segment(keys, p)
    crossing = wp.int32(0)
    for e in range(offsets[u], offsets[u + 1]):
        v = columns[e]
        if tag[v] == t + 1:
            crossing = 1
            if wp.atomic_max(upper_mark, v, stamp) < stamp:
                wp.atomic_add(counts, 2 * s + 1, 1)
    if crossing != 0:
        lower_mark[u] = stamp
        wp.atomic_add(counts, 2 * s, 1)


@wp.kernel
def seed_dissection(
    n: wp.int32,
    chunk: wp.int32,
    out_last_start: wp.array[wp.int32],
    out_table: wp.array[wp.int32],
    out_segments: wp.array2d[wp.int32],
    out_keys: wp.array[wp.uint64],
    out_vertices: wp.array[wp.int32],
    out_tag: wp.array[wp.int32],
    out_child_leaf: wp.array[wp.int32],
) -> None:
    # The first depth's one segment: every row, at the start of the order, with no parent node, as
    # the two halves of a split before it with no separator, both of which go on in segment 0 (the
    # zeroed tables' ``child_next`` and keys). ``out_table`` holds the depth's segment starts then
    # its live-shifted task offsets -- the inclusive scan ``split_depth`` leaves for every later
    # depth -- a thread an entry, ``out_last_start`` the starts of the split before. A thread a row
    # too: the order starts as the identity and no row has a median side yet.
    p = wp.int32(wp.tid())
    if p < n:
        out_vertices[p] = p
        out_keys[p] = wp.uint64(0)
        out_tag[p] = -1
    slots = out_table.shape[0] // 2 - 1
    if p > 0 and p < out_table.shape[0]:
        out_table[p] = wp.where(p <= slots + 1, n, n + (n + chunk - 1) // chunk)
        if p <= slots:
            out_last_start[p] = n
    if p == 0:
        out_segments[0, 0] = 0
        out_segments[1, 0] = -1
        out_segments[2, 0] = -1
        out_segments[3, 0] = -1
        out_segments[SEGMENT_RANGE, 0] = 0
        out_segments[SEGMENT_LENGTH, 0] = n
        out_segments[SEGMENT_SIDE, 0] = 0
        out_child_leaf[0] = -1
        out_child_leaf[1] = -1


@wp.func
def dissection_children(
    segment_start: wp.array[wp.int32], counts: wp.array[wp.int32], s: wp.int32
) -> tuple[wp.int32, wp.int32, wp.int32, wp.int32]:
    # Segment ``s``'s split: its separator side (``0`` none, ``1`` the lower half's crossing
    # endpoints, ``2`` the upper's, whichever set is smaller), the separator's size, and the two
    # halves' remaining sizes.
    count = segment_start[s + 1] - segment_start[s]
    lower_ends = counts[2 * s]
    upper_ends = counts[2 * s + 1]
    take_lower = lower_ends <= upper_ends
    separator = wp.where(take_lower, lower_ends, upper_ends)
    half = lower_half_rows(count)
    lower = half - wp.where(take_lower, separator, 0)
    upper = count - half - wp.where(take_lower, 0, separator)
    side = wp.where(separator > 0, wp.where(take_lower, 1, 2), 0)
    return side, separator, lower, upper


@wp.func
def write_tree_node(
    node: wp.int32,
    start: wp.int32,
    size: wp.int32,
    parent: wp.int32,
    depth: wp.int32,
    root: wp.int32,
    tree: wp.array2d[wp.int32],
) -> None:
    # One node of the dissection tree, a row of ``tree``: its first position, rows, parent, depth
    # and root (its own id when it roots its tree). Row-major by node, so the nodes the
    # dissection made are one contiguous prefix to read back.
    tree[node, 0] = start
    tree[node, 1] = size
    tree[node, 2] = parent
    tree[node, 3] = depth
    tree[node, 4] = wp.where(root >= 0, root, node)


# ``segment_tallies`` packs a slot's separator, leaf and next-segment counts into one ``uint32``
# (bits 0-9, 10-20, 21-31): summed over a block-wide chunk of at most 512 slots no field
# overflows, so a chunk ranks its slots by one scan of them, and two of the next segments' rows
# and tasks.
TALLY_LEAF = wp.uint32(1 << 10)
TALLY_NEXT = wp.uint32(1 << 21)


@wp.func
def segment_tallies(
    segment_start: wp.array[wp.int32],
    counts: wp.array[wp.int32],
    leaf_rows: wp.int32,
    chunk: wp.int32,
    s: wp.int32,
    live: wp.int32,
) -> tuple[wp.uint32, wp.int32, wp.int32]:
    # What segment slot ``s`` adds to its depth: a separator node (``0`` or ``1``), leaf nodes and
    # next-depth segments (``0`` to ``2`` each), packed, and its next segments' rows and task
    # counts (a task a ``chunk`` of the half the segment lies in). A slot past ``live`` adds
    # nothing.
    nodes = wp.uint32(0)
    rows_on = wp.int32(0)
    tasks_on = wp.int32(0)
    if s < live:
        side, _separator, lower, upper = dissection_children(segment_start, counts, s)
        nodes = wp.where(side != 0, wp.uint32(1), wp.uint32(0))
        count = segment_start[s + 1] - segment_start[s]
        half = lower_half_rows(count)
        for k in range(2):
            rows = wp.where(k == 0, lower, upper)
            length = wp.where(k == 0, half, count - half)
            leaf = rows > 0 and rows <= leaf_rows
            goes_on = rows > leaf_rows
            nodes += wp.where(leaf, TALLY_LEAF, wp.uint32(0))
            nodes += wp.where(goes_on, TALLY_NEXT, wp.uint32(0))
            rows_on += wp.where(goes_on, rows, 0)
            tasks_on += wp.where(goes_on, (length + chunk - 1) // chunk, 0)
    return nodes, rows_on, tasks_on


@wp.func
def tally_counts(packed: wp.uint32) -> wp.vec3i:
    # The separator, leaf and next-segment counts a ``segment_tallies`` sum packs.
    return wp.vec3i(
        wp.int32(packed & wp.uint32(0x3FF)),
        wp.int32((packed >> wp.uint32(10)) & wp.uint32(0x7FF)),
        wp.int32(packed >> wp.uint32(21)),
    )


@wp.func
def dissection_link(
    segment_start: wp.array[wp.int32],
    segments: wp.array2d[wp.int32],
    state: wp.array[wp.int32],
    leaf_rows: wp.int32,
    chunk: wp.int32,
    counts: wp.array[wp.int32],
    s: wp.int32,
    nodes_before: wp.vec3i,
    rows_before: wp.int32,
    tasks_before: wp.int32,
    n_separators: wp.int32,
    total_rows: wp.int32,
    out_tree: wp.array2d[wp.int32],
    out_separator_side: wp.array[wp.int32],
    out_separator_node: wp.array[wp.int32],
    out_child_next: wp.array[wp.int32],
    out_child_leaf: wp.array[wp.int32],
    out_next_table: wp.array[wp.int32],
    out_next_segments: wp.array2d[wp.int32],
) -> None:
    # Segment ``s``'s nodes and next-depth segments: its separator node, each half that is a leaf
    # as a leaf node, and each half that goes on as a next-depth segment (its start and task
    # offset into the next depth's table, already scanned). ``nodes_before``, ``rows_before``
    # and ``tasks_before`` are the ``segment_tallies`` of the slots before ``s``, and
    # ``n_separators`` / ``total_rows`` the depth's totals, so the nodes are numbered as the
    # host-side tree numbered them: the depth's separators in segment order, then its leaves in
    # child order. ``segments``' rows are described at ``SEGMENT_RANGE``; ``out_tree`` holds
    # ``write_tree_node``'s. The crossing counts are cleared
    # once read, for the next depth.
    if segment_start[s + 1] == segment_start[s]:
        return
    side, separator, lower, upper = dissection_children(segment_start, counts, s)
    counts[2 * s] = 0
    counts[2 * s + 1] = 0
    slots = segment_start.shape[0] - 1
    first = segments[0, s]
    parent = segments[1, s]
    parent_depth = segments[2, s]
    root = segments[3, s]
    base = state[DISSECTION_NODES]
    separator_node = wp.int32(-1)
    me = parent
    me_depth = parent_depth
    me_root = root
    count = segment_start[s + 1] - segment_start[s]
    half = lower_half_rows(count)
    if side != 0:
        separator_node = base + nodes_before[0]
        write_tree_node(
            separator_node, first + count - separator, separator, parent, parent_depth + 1, root,
            out_tree,
        )  # fmt: skip
        me = separator_node
        me_depth = parent_depth + 1
        me_root = wp.where(root >= 0, root, separator_node)
    out_separator_side[s] = side
    out_separator_node[s] = separator_node
    leaves = nodes_before[1]
    nexts = nodes_before[2]
    rows_through = rows_before
    tasks_through = total_rows + tasks_before
    for k in range(2):
        c = 2 * s + k
        rows = wp.where(k == 0, lower, upper)
        child_first = first + wp.where(k == 0, 0, lower)
        leaf = wp.int32(-1)
        next_segment = wp.int32(-1)
        if rows > 0 and rows <= leaf_rows:
            leaf = base + n_separators + leaves
            leaves += 1
            write_tree_node(leaf, child_first, rows, me, me_depth + 1, me_root, out_tree)
        elif rows > leaf_rows:
            next_segment = nexts
            nexts += 1
            rows_through += rows
            length = wp.where(k == 0, half, count - half)
            tasks_through += (length + chunk - 1) // chunk
            out_next_table[next_segment + 1] = rows_through
            out_next_table[slots + 2 + next_segment] = tasks_through
            out_next_segments[0, next_segment] = child_first
            out_next_segments[1, next_segment] = me
            out_next_segments[2, next_segment] = me_depth
            out_next_segments[3, next_segment] = me_root
            out_next_segments[SEGMENT_RANGE, next_segment] = segment_start[s] + wp.where(
                k == 0, 0, half
            )
            out_next_segments[SEGMENT_LENGTH, next_segment] = length
            out_next_segments[SEGMENT_SIDE, next_segment] = wp.where(side == k + 1, side, 0)
        out_child_leaf[c] = leaf
        out_child_next[c] = next_segment


@wp.func
def split_depth(
    lane: wp.int32,
    segment_start: wp.array[wp.int32],
    segments: wp.array2d[wp.int32],
    live: wp.int32,
    leaf_rows: wp.int32,
    chunk: wp.int32,
    counts: wp.array[wp.int32],
    state: wp.array[wp.int32],
    out_tree: wp.array2d[wp.int32],
    out_separator_side: wp.array[wp.int32],
    out_separator_node: wp.array[wp.int32],
    out_child_next: wp.array[wp.int32],
    out_child_leaf: wp.array[wp.int32],
    out_next_table: wp.array[wp.int32],
    out_next_segments: wp.array2d[wp.int32],
) -> None:
    # A depth's per-segment bookkeeping in one block, over its ``live`` first segment slots (a
    # depth has at most ``2^depth`` segments): the depth's totals, then the slots a block-wide
    # chunk at a time, each ranked by an exclusive scan of ``segment_tallies`` carried across
    # chunks and linked (``dissection_link``), then the next depth's table past its last segment
    # filled with the totals -- the inclusive scan its readers expect -- and the node count and the
    # depth advanced. The tables are a few entries a segment, so one block walks them in less time
    # than separate flag, scan and link launches took to issue.
    lanes = wp.block_dim()
    slots = segment_start.shape[0] - 1
    nodes_total = wp.vec3i(0, 0, 0)
    rows_total = wp.int32(0)
    tasks_total = wp.int32(0)
    for start in range(0, live, lanes):
        nodes, rows, tasks = segment_tallies(segment_start, counts, leaf_rows, chunk,
                                             start + lane, live)  # fmt: skip
        nodes_total += tally_counts(block_sum(nodes))
        rows_total += block_sum(rows)
        tasks_total += block_sum(tasks)
    nodes_carry = wp.vec3i(0, 0, 0)
    rows_carry = wp.int32(0)
    tasks_carry = wp.int32(0)
    for start in range(0, live, lanes):
        s = start + lane
        nodes, rows, tasks = segment_tallies(segment_start, counts, leaf_rows, chunk, s, live)
        nodes_before = nodes_carry + tally_counts(wp.untile(wp.tile_scan_exclusive(wp.tile(nodes))))
        rows_before = rows_carry + wp.untile(wp.tile_scan_exclusive(wp.tile(rows)))
        tasks_before = tasks_carry + wp.untile(wp.tile_scan_exclusive(wp.tile(tasks)))
        nodes_carry += tally_counts(block_sum(nodes))
        rows_carry += block_sum(rows)
        tasks_carry += block_sum(tasks)
        if s < live:
            dissection_link(segment_start, segments, state, leaf_rows, chunk, counts, s,
                            nodes_before, rows_before, tasks_before, nodes_total[0], rows_total,
                            out_tree, out_separator_side, out_separator_node, out_child_next,
                            out_child_leaf, out_next_table, out_next_segments)  # fmt: skip
    for j in range(nodes_total[2] + lane, slots, lanes):
        out_next_table[j + 1] = rows_total
        out_next_table[slots + 2 + j] = rows_total + tasks_total
    block_barrier()
    if lane == 0:
        out_next_table[slots + 1] = rows_total
        state[DISSECTION_NODES] = state[DISSECTION_NODES] + nodes_total[0] + nodes_total[1]
        state[DISSECTION_DEPTH] = state[DISSECTION_DEPTH] + 1


@wp.kernel
def dissection_crossings(
    keys: wp.array[wp.uint64],
    vertices: wp.array[wp.int32],
    segment_start: wp.array[wp.int32],
    segments: wp.array2d[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    tag: wp.array[wp.int32],
    live: wp.int32,
    leaf_rows: wp.int32,
    chunk: wp.int32,
    span: wp.int32,
    lower_mark: wp.array[wp.int32],
    upper_mark: wp.array[wp.int32],
    counts: wp.array[wp.int32],
    state: wp.array[wp.int32],
    out_tree: wp.array2d[wp.int32],
    out_separator_side: wp.array[wp.int32],
    out_separator_node: wp.array[wp.int32],
    out_child_next: wp.array[wp.int32],
    out_child_leaf: wp.array[wp.int32],
    out_next_table: wp.array[wp.int32],
    out_next_segments: wp.array2d[wp.int32],
) -> None:
    # Every segment's crossing edges marked and counted (``mark_crossings``), a block ``span``
    # positions of the sorted order, and the depth closed by the block that is done last
    # (``split_depth``), which finds every count in place.
    block, lane = wp.tid()
    live_rows = live_count(segment_start)
    stamp = state[DISSECTION_DEPTH] + 1
    begin = block * span
    for p in range(begin + lane, wp.min(begin + span, live_rows), wp.block_dim()):
        mark_crossings(p, keys, vertices, offsets, columns, tag, stamp, lower_mark, upper_mark,
                       counts)  # fmt: skip
    block_barrier()
    last = wp.int32(0)
    if lane == 0:
        n_blocks = (vertices.shape[0] // 2 + span - 1) // span
        last = last_ticket(take_ticket(state, DISSECTION_TICKET, wp.int32(0)), n_blocks)
    if block_sum(last) == 0:
        return
    if lane == 0:
        state[DISSECTION_TICKET] = 0
    split_depth(lane, segment_start, segments, live, leaf_rows, chunk, counts, state, out_tree,
                out_separator_side, out_separator_node, out_child_next, out_child_leaf,
                out_next_table, out_next_segments)  # fmt: skip


# --------------------------------------------------------------------------------------
# Symbolic analysis: elimination order and row structure
# --------------------------------------------------------------------------------------


# ``analysis_header`` slots, read back together at the analysis' first sync: the supernode and
# level counts, the structure pairs, the operator's lower entries, the components, the stored
# entries (``offsets[n]``) and whether some stored entry's transpose is not stored.
HEADER_SUPERNODES = wp.int32(0)
HEADER_LEVELS = wp.int32(1)
HEADER_PAIRS = wp.int32(2)
HEADER_ENTRIES = wp.int32(3)
HEADER_COMPONENTS = wp.int32(4)
HEADER_STORED = wp.int32(5)
HEADER_ASYMMETRIC = wp.int32(6)
HEADER_SLOTS = 7


@wp.kernel
def dissection_long_rows(
    offsets: wp.array[wp.int32],
    state: wp.array[wp.int32],
    out_node: wp.array[wp.int32],
    out_tree: wp.array2d[wp.int32],
    out_dense_root: wp.array[wp.int32],
) -> None:
    # A long row (``dissection_sides``' dense tag) leaves the leaf it rode into for the dense root,
    # node ``state[DISSECTION_NODES]`` (past every node the dissection made), each node's row count
    # moving with it. ``out_dense_root[0]`` (zeroed) records the root plus one for
    # ``dissection_dense_root``. Elimination last is what keeps a hub's neighbours from becoming
    # a dense front: on ``fan_hub`` the hubs' edges crossed every split, and its separators held
    # ~20 k rows each.
    v = wp.int32(wp.tid())
    if not csr_row_long(offsets, v):
        return
    root = state[DISSECTION_NODES]
    wp.atomic_add(out_tree, out_node[v], 1, -1)
    wp.atomic_add(out_tree, root, 1, 1)
    out_node[v] = root
    out_dense_root[0] = root + 1


@wp.kernel
def dissection_dense_root(
    n: wp.int32,
    dense_root: wp.array[wp.int32],
    out_tree: wp.array2d[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # With a dense root (``dissection_long_rows``), the tree one level deeper under it: every
    # node's root is it and every former root its child, and its interval sorts after every other
    # node's (first position ``n``), so its rows are eliminated last. A node a thread; the root's
    # own thread writes its row and counts it.
    t = wp.int32(wp.tid())
    if dense_root[0] == 0:
        return
    root = dense_root[0] - 1
    if t > root:
        return
    if t == root:
        out_tree[t, 0] = n
        out_tree[t, 2] = -1
        out_tree[t, 3] = 0
        out_tree[t, 4] = t
        out_state[DISSECTION_NODES] = root + 1
        return
    if out_tree[t, 2] < 0:
        out_tree[t, 2] = root
    out_tree[t, 3] = out_tree[t, 3] + 1
    out_tree[t, 4] = root


# A separator of under so many rows, and each node hanging from one, counts so many rows more
# against the merged top's limit. The splits of a system in thousands of pieces cut one or two of
# them each, so whole depths of such separators, or of leaves under one, fitted the limit and merged
# into a front of 512 rows, nearly all zeros: 1.5-2.9x of the solve that leaves them apart (80 to
# 90 % of a scan's vertices pinned). A mesh's own separators are wider.
SLIVER_ROWS = wp.int32(8)
SLIVER_COST = wp.int32(32)


@wp.kernel
def top_depth_rows(
    tree: wp.array2d[wp.int32],
    state: wp.array[wp.int32],
    width: wp.int32,
    out_rows: wp.array[wp.int32],
) -> None:
    # Each tree's rows at each depth, ``root * width + depth``: the top merge's cumulative counts,
    # with ``SLIVER_COST`` on top for a sliver and for each node under one.
    t = wp.int32(wp.tid())
    if t >= state[DISSECTION_NODES]:
        return
    rows = tree[t, 1]
    parent_rows = tree[wp.where(tree[t, 2] < 0, t, tree[t, 2]), 1]
    if wp.min(rows, parent_rows) < SLIVER_ROWS:
        rows += SLIVER_COST
    wp.atomic_add(out_rows, tree[t, 4] * width + tree[t, 3], rows)


@wp.kernel
def supernode_keys(
    tree: wp.array2d[wp.int32],
    state: wp.array[wp.int32],
    depth_rows: wp.array[wp.int32],
    width: wp.int32,
    top_rows: wp.int32,
    n: wp.int32,
    sentinel: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_values: wp.array[wp.int32],
) -> None:
    # Each node keyed by its group's first position, then its own: a tree's top -- its depths
    # while their cumulative rows stay within ``top_rows``, the root's at least -- is merged into
    # the root and takes the root's place, every other node is a group of its own. Sorted, the
    # nodes run in elimination order (a node's first position orders its subtree in postorder)
    # and each group is one run. A slot past the tree's nodes sorts last.
    t = wp.int32(wp.tid())
    out_values[t] = t
    if t >= state[DISSECTION_NODES]:
        out_keys[t] = sentinel
        return
    root = tree[t, 4]
    depth = tree[t, 3]
    rows = wp.int32(0)
    for d in range(depth + 1):
        rows += depth_rows[root * width + d]
    group_start = tree[t, 0]
    if depth == 0 or rows <= top_rows:
        group_start = tree[root, 0]
    out_keys[t] = wp.uint64(group_start) * wp.uint64(n + 1) + wp.uint64(tree[t, 0])


@wp.func
def key_group(keys: wp.array[wp.uint64], p: wp.int32, n: wp.int32) -> wp.int64:
    return wp.int64(keys[p] // wp.uint64(n + 1))


@wp.kernel
def supernode_flags(
    keys: wp.array[wp.uint64],
    nodes: wp.array[wp.int32],
    tree: wp.array2d[wp.int32],
    state: wp.array[wp.int32],
    n: wp.int32,
    out_counts: wp.array[wp.vec2i],
) -> None:
    # Per sorted node: whether it starts a group, and its rows -- scanned together into each
    # node's supernode and first position.
    p = wp.int32(wp.tid())
    if p >= state[DISSECTION_NODES]:
        out_counts[p] = wp.vec2i(0, 0)
        return
    first = p == 0 or key_group(keys, p, n) != key_group(keys, wp.max(p - 1, 0), n)
    out_counts[p] = wp.vec2i(wp.where(first, 1, 0), tree[nodes[p], 1])


@wp.kernel
def supernode_tables(
    keys: wp.array[wp.uint64],
    nodes: wp.array[wp.int32],
    ends: wp.array[wp.vec2i],
    tree: wp.array2d[wp.int32],
    state: wp.array[wp.int32],
    n: wp.int32,
    out_node_start: wp.array[wp.int32],
    out_node_supernode: wp.array[wp.int32],
    out_c0: wp.array[wp.int32],
    out_ncol: wp.array[wp.int32],
    out_kept: wp.array[wp.int32],
    out_header: wp.array[wp.int32],
) -> None:
    # Every node's first position and supernode; each supernode's first column, column count and
    # the node it keeps (its group's last: a merged top's root, whose interval ends the tree's).
    p = wp.int32(wp.tid())
    count = state[DISSECTION_NODES]
    if p >= count:
        return
    node = nodes[p]
    size = tree[node, 1]
    sn = ends[p][0] - 1
    start = ends[p][1] - size
    out_node_start[node] = start
    out_node_supernode[node] = sn
    group = key_group(keys, p, n)
    if p == 0 or key_group(keys, wp.max(p - 1, 0), n) != group:
        out_c0[sn] = start
    wp.atomic_add(out_ncol, sn, size)
    if p == count - 1 or key_group(keys, wp.min(p + 1, count - 1), n) != group:
        out_kept[sn] = node
    if p == count - 1:
        out_header[HEADER_SUPERNODES] = sn + 1


@wp.kernel
def supernode_links(
    kept: wp.array[wp.int32],
    tree: wp.array2d[wp.int32],
    node_supernode: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    header: wp.array[wp.int32],
    node: wp.array[wp.int32],
    node_start: wp.array[wp.int32],
    out_parent: wp.array[wp.int32],
    out_column_end: wp.array[wp.int32],
    out_keys: wp.array[wp.int32],
    out_vertices: wp.array[wp.int32],
    out_ancestor: wp.array[wp.int32],
    out_parent_up: wp.array[wp.int32],
) -> None:
    # A supernode's parent (its kept node's parent's supernode, ``-1`` for a root) and the end of
    # its columns. Thread ``v`` also keys vertex ``v`` by its node's first position: a stable sort
    # of the vertices in index order is the elimination order, every node's rows in ascending
    # vertex index; and seeds the elimination tree's rounds: every supernode its own ancestor,
    # with no parent yet.
    sn = wp.int32(wp.tid())
    out_keys[sn] = node_start[node[sn]]
    out_vertices[sn] = sn
    out_ancestor[sn] = sn
    out_parent_up[sn] = -1
    if sn >= header[HEADER_SUPERNODES]:
        return
    parent = tree[kept[sn], 2]
    out_parent[sn] = wp.where(parent >= 0, node_supernode[wp.max(parent, 0)], -1)
    out_column_end[sn] = c0[sn] + ncol[sn]


@wp.func
def elimination_tree_row(
    i: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    pos: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    dissection_height: wp.array[wp.int32],
    level: wp.int32,
    ancestor: wp.array[wp.int32],
    out_parent: wp.array[wp.int32],
) -> None:
    # Operator row ``i``'s share of an ``elimination_tree_hook`` round.
    r = pos[i]
    sn = owner[r]
    if dissection_height[sn] != level:
        return
    first = c0[sn]
    for e in range(offsets[i], offsets[i + 1]):
        j = pos[columns[e]]
        if j < first:
            x = owner[j]
            a = ancestor[x]
            while a != x:
                grand = ancestor[a]
                ancestor[x] = grand
                x = a
                a = grand
            if x != sn:
                out_parent[x] = sn
                ancestor[x] = sn


@wp.kernel
def elimination_tree_hook(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    pos: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    dissection_height: wp.array[wp.int32],
    level: wp.int32,
    ancestor: wp.array[wp.int32],
    out_parent: wp.array[wp.int32],
) -> None:
    # One round of the supernodal elimination tree (Liu's algorithm on supernodes): every operator
    # row of a supernode at dissection height ``level`` finds, for each entry in an earlier
    # supernode, the root of that supernode's set and, unless it is its own, makes itself that
    # root's parent. The dissection tree is not the elimination tree: a dissection child not
    # connected to its tree parent hangs, in the elimination tree, from the owner of its first row
    # higher up, and walking rows up the dissection tree gave its parent rows its columns never
    # fill (+1.5 % factor entries and +6 % update flops on ``dragon``).
    #
    # Rounds go up the dissection heights, so a supernode's lower neighbours -- all inside its
    # dissection subtree, a separator being eliminated after both halves -- are hooked before it,
    # which is the sequential order's invariant, and the supernodes of one round have disjoint
    # subtrees, so their finds touch disjoint sets. Rows of one supernode may find the same root
    # and write the same parent; path halving only ever moves a pointer up its own set.
    elimination_tree_row(wp.int32(wp.tid()), offsets, columns, pos, owner, c0,
                         dissection_height, level, ancestor, out_parent)  # fmt: skip


@wp.kernel
def elimination_tree_serial(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    pos: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    dissection_height: wp.array[wp.int32],
    n: wp.int32,
    levels: wp.int32,
    ancestor: wp.array[wp.int32],
    out_parent: wp.array[wp.int32],
) -> None:
    # The CPU device's every ``elimination_tree_hook`` round, ``levels`` of them, in one thread:
    # each round's ``n`` rows in turn, as that device runs the round's launch.
    for level in range(levels):
        for i in range(n):
            elimination_tree_row(i, offsets, columns, pos, owner, c0, dissection_height, level,
                                 ancestor, out_parent)  # fmt: skip


@wp.kernel
def supernode_heights(
    parent: wp.array[wp.int32], out_height: wp.array[wp.int32], out_header: wp.array[wp.int32]
) -> None:
    # Each supernode's height -- its longest path down to a leaf -- by every supernode walking up
    # to its root and raising each ancestor's to its distance; the walks' longest is the number
    # of levels.
    sn = wp.int32(wp.tid())
    if sn >= out_header[HEADER_SUPERNODES]:
        return
    a = sn
    k = wp.int32(0)
    while a >= 0:
        wp.atomic_max(out_height, a, k)
        a = parent[a]
        k += 1
    wp.atomic_max(out_header, HEADER_LEVELS, k)


# One supernode's prefix-summed quantities in supernode order: front entries, solve-block entries,
# forward and backward chunk slots, forward and backward tasks; then, in level order, the
# level-major counts the solve maps are laid out by (``level_terms``), so one scan forms both.
front_terms = wp.types.vector(length=10, dtype=wp.int64)
# The first of ``front_terms``' level-major counts.
LEVEL_TERMS = wp.int32(6)
# ``schedule_levels``' layout: a header (``SCHEDULE_ROWS``, ``SCHEDULE_GROUPS``, the terms' totals
# from ``SCHEDULE_TERMS``), one row of ``LEVEL_FIELDS`` per level and a closing row, then the four
# entries per extend-add group ``extend_group_tables`` writes.
SCHEDULE_ROWS = wp.int32(0)
SCHEDULE_GROUPS = wp.int32(1)
# The supernode-order ``front_terms`` totals, each as two ``int32`` digits in base ``2^31`` (high,
# then low).
SCHEDULE_TERMS = wp.int32(3)
# Whether the analysed operator's leading diagonal sums below zero (``leading_diagonal_total``).
SCHEDULE_LEADING_NEGATIVE = wp.int32(15)
SCHEDULE_HEADER = 16
LEVEL_FIELDS = 11
# A level's statistics (``front_terms_and_keys``): its fronts, and over them the most columns, the
# most rows below a first panel, the most tile rows and the most tiles below the panels.
LEVEL_STATS = 5


@wp.func
def solve_task_counts(
    ncol: wp.int64, size: wp.int64
) -> tuple[wp.int64, wp.int64, wp.int64, wp.int64]:
    # A supernode's forward and backward chunk counts and task counts: a forward task is a solve
    # block row times ``CHUNK`` of its columns, a backward one ``CHUNK`` of a column's rows; a
    # chunk skips the rows (forward) or columns (backward) where ``L11^-1`` is zero. The task
    # counts are the chunk-start rules at the chunk counts, so the maps and the totals agree.
    one = wp.int64(1)
    chunk = wp.int64(CHUNK)
    half = chunk // wp.int64(2)
    f_chunks = (ncol + chunk - one) // chunk
    b_chunks = (size + chunk - one) // chunk
    # Forward: chunk ``c`` keeps its rows from ``CHUNK c`` (the diagonal block's rows above it are
    # zero in ``L11^-1``).
    f_count = f_chunks * size - half * f_chunks * (f_chunks - one)
    # Backward: chunk ``c`` keeps the columns below ``CHUNK (c + 1)``.
    full = ncol // chunk
    b_count = half * b_chunks * (b_chunks + one)
    if b_chunks > full:
        b_count = half * full * (full + one) + (b_chunks - full) * ncol
    return f_chunks, b_chunks, f_count, b_count


@wp.kernel
def front_terms_and_keys(
    ncol: wp.array[wp.int32],
    nrow: wp.array[wp.int32],
    height: wp.array[wp.int32],
    parent: wp.array[wp.int32],
    sentinel: wp.uint64,
    out_front_size: wp.array[wp.int32],
    out_parent: wp.array[wp.int32],
    out_terms: wp.array[front_terms],
    out_level_keys: wp.array[wp.uint64],
    out_level_values: wp.array[wp.int32],
    out_child_keys: wp.array[wp.uint64],
    out_child_values: wp.array[wp.int32],
    out_level_stats: wp.array2d[wp.int32],
) -> None:
    # A supernode's front size, its clamped parent and its prefix-summed terms (after a zero slot),
    # its key in the
    # level order (height, then supernode), its key among its parent's children when it extends
    # a parent (parent, then supernode; otherwise last), and its level's ``LEVEL_STATS``.
    sn = wp.int32(wp.tid())
    n_sn = ncol.shape[0]
    c = ncol[sn]
    size = c + nrow[sn]
    out_front_size[sn] = size
    # The parent as the extend-add reads it: a root's own ``-1`` as ``0``, never read.
    out_parent[sn] = wp.max(parent[sn], 0)
    c64 = wp.int64(c)
    s64 = wp.int64(size)
    f_chunks, b_chunks, f_count, b_count = solve_task_counts(c64, s64)
    terms = front_terms()
    terms[0] = s64 * s64
    terms[1] = s64 * c64
    terms[2] = f_chunks * s64
    terms[3] = b_chunks * c64
    terms[4] = f_count
    terms[5] = b_count
    out_terms[sn + 1] = terms
    if sn == 0:
        out_terms[0] = front_terms()
    h = height[sn]
    out_level_keys[sn] = wp.uint64(h) * wp.uint64(n_sn) + wp.uint64(sn)
    out_level_values[sn] = sn
    out_child_values[sn] = sn
    out_child_keys[sn] = sentinel
    if parent[sn] >= 0 and nrow[sn] > 0:
        out_child_keys[sn] = wp.uint64(parent[sn]) * wp.uint64(n_sn) + wp.uint64(sn)
    wp.atomic_add(out_level_stats, h, 0, 1)
    wp.atomic_max(out_level_stats, h, 1, c)
    wp.atomic_max(out_level_stats, h, 2, size - wp.min(PANEL, c))
    panels = (c + PANEL - 1) // PANEL
    below = (size - c + PANEL - 1) // PANEL
    wp.atomic_max(out_level_stats, h, 3, panels + below)
    wp.atomic_max(out_level_stats, h, 4, below * (below + 1) // 2 + below * panels)


@wp.kernel
def level_terms(
    level_nodes: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    out_terms: wp.array[front_terms],
) -> None:
    # The level-major counts the solve maps are laid out by -- forward tasks, front rows, backward
    # tasks, columns -- in level order, after the zero slot, into the terms' last four components
    # (``front_terms_and_keys`` wrote the first six and zeroed them all). Each count is an
    # ``int32`` term, so the ``int64`` scan's low half is the ``int32`` scan of the terms.
    r = wp.int32(wp.tid())
    sn = level_nodes[r]
    _f_chunks, _b_chunks, f_count, b_count = solve_task_counts(
        wp.int64(ncol[sn]), wp.int64(front_size[sn])
    )
    terms = out_terms[r + 1]
    terms[LEVEL_TERMS] = wp.int64(wp.int32(f_count))
    terms[LEVEL_TERMS + 1] = wp.int64(front_size[sn])
    terms[LEVEL_TERMS + 2] = wp.int64(wp.int32(b_count))
    terms[LEVEL_TERMS + 3] = wp.int64(ncol[sn])
    out_terms[r + 1] = terms


@wp.kernel
def split_terms(
    terms: wp.array[front_terms],
    level_nodes: wp.array[wp.int32],
    child_keys: wp.array[wp.uint64],
    child_values: wp.array[wp.int32],
    height: wp.array[wp.int32],
    sentinel: wp.uint64,
    out_front_offset: wp.array[wp.int64],
    out_block_offset: wp.array[wp.int64],
    out_f_base: wp.array[wp.int32],
    out_b_base: wp.array[wp.int32],
    out_level_offsets: wp.array2d[wp.int32],
    out_column_base: wp.array[wp.int32],
    out_sibling_keys: wp.array[wp.uint64],
    out_members: wp.array[wp.int32],
) -> None:
    # The scanned terms as the tables the maps read: every supernode's front and solve-block
    # offsets and chunk bases, the four level-major prefixes, and each supernode's first column in
    # level order. Thread ``i < n_sn`` also writes child ``i``'s extend-add key, which reads none
    # of it: the two share the supernode grid.
    i = wp.int32(wp.tid())
    n_sn = child_keys.shape[0]
    if i < n_sn:
        # The child's height, then its slot among its parent's children (in child order), then
        # the child -- one launch per ``(height, slot)`` group keeps two children of a launch from
        # sharing a parent.
        key = child_keys[i]
        out_members[i] = child_values[i]
        if key == sentinel:
            out_sibling_keys[i] = sentinel
        else:
            parent = key // wp.uint64(n_sn)
            slot = i - binary_search_index_left(child_keys, parent * wp.uint64(n_sn))
            child = child_values[i]
            group = wp.uint64(height[child]) * wp.uint64(n_sn + 1) + wp.uint64(slot)
            out_sibling_keys[i] = group * wp.uint64(n_sn) + wp.uint64(child)
    t = terms[i]
    out_front_offset[i] = t[0]
    out_block_offset[i] = t[1]
    out_f_base[i] = wp.int32(t[2])
    out_b_base[i] = wp.int32(t[3])
    for k in range(4):
        out_level_offsets[k, i] = wp.int32(t[LEVEL_TERMS + k])
    if i < level_nodes.shape[0]:
        out_column_base[level_nodes[i]] = wp.int32(t[LEVEL_TERMS + 3])


@wp.func
def extend_group_key(keys: wp.array[wp.uint64], p: wp.int32) -> wp.uint64:
    return keys[p] // wp.uint64(keys.shape[0])


@wp.kernel
def extend_group_flags(
    keys: wp.array[wp.uint64], sentinel: wp.uint64, out_ends: wp.array[wp.int32]
) -> None:
    # Whether a sorted child starts an extend-add group, scanned in place into the group ranks.
    p = wp.int32(wp.tid())
    first = keys[p] != sentinel and (
        p == 0 or extend_group_key(keys, p) != extend_group_key(keys, wp.max(p - 1, 0))
    )
    out_ends[p] = wp.where(first, 1, 0)


@wp.kernel
def extend_group_tables(
    keys: wp.array[wp.uint64],
    children: wp.array[wp.int32],
    ends: wp.array[wp.int32],
    nrow: wp.array[wp.int32],
    sentinel: wp.uint64,
    out_groups: wp.array2d[wp.int32],
) -> None:
    # Each extend-add group's first and end position among the sorted children, its key's level
    # and its widest member's rows (``out_groups`` rows: level, start, end, width; zeroed).
    p = wp.int32(wp.tid())
    if keys[p] == sentinel:
        return
    g = ends[p] - 1
    group = extend_group_key(keys, p)
    count = keys.shape[0]
    if p == 0 or extend_group_key(keys, wp.max(p - 1, 0)) != group:
        out_groups[g, 0] = wp.int32(group // wp.uint64(count + 1))
        out_groups[g, 1] = p
    last = p == count - 1
    if not last:
        nxt = keys[wp.min(p + 1, count - 1)]
        last = nxt == sentinel or nxt // wp.uint64(count) != group
    if last:
        out_groups[g, 2] = p + 1
    wp.atomic_max(out_groups, g, 3, nrow[children[p]])


@wp.kernel
def schedule_levels(
    level_stats: wp.array2d[wp.int32],
    level_offsets: wp.array2d[wp.int32],
    row_ends: wp.array[wp.int32],
    group_ends: wp.array[wp.int32],
    terms: wp.array[front_terms],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    probe_rows: wp.int32,
    out_schedule: wp.array[wp.int32],
) -> None:
    # One thread: each level's row of the schedule -- its first supernode in level order, its
    # front count, panel count, most rows below a first panel, widest column count, the four
    # level-major starts, its most tile rows and its most tiles below the panels -- then a closing
    # row with the totals. The header also carries the scanned terms' totals, split
    # into base-``2^31`` digits, so the header's one read returns them too, and the sign of the
    # operator's first ``probe_rows`` diagonal entries, which ``sparse_cholesky`` factors first.
    out_schedule[SCHEDULE_LEADING_NEGATIVE] = wp.where(
        leading_diagonal_total(offsets, columns, values, probe_rows) < wp.float64(0.0), 1, 0
    )
    totals = terms[terms.shape[0] - 1]
    radix = wp.int64(1) << wp.int64(31)
    for k in range(6):
        out_schedule[SCHEDULE_TERMS + 2 * k] = wp.int32(totals[k] // radix)
        out_schedule[SCHEDULE_TERMS + 2 * k + 1] = wp.int32(totals[k] % radix)
    n_levels = level_stats.shape[0]
    start = wp.int32(0)
    for h in range(n_levels + 1):
        row = SCHEDULE_HEADER + h * LEVEL_FIELDS
        out_schedule[row] = start
        for k in range(4):
            out_schedule[row + 5 + k] = level_offsets[k, start]
        if h < n_levels:
            count = level_stats[h, 0]
            out_schedule[row + 1] = count
            out_schedule[row + 2] = (level_stats[h, 1] + PANEL - 1) // PANEL
            out_schedule[row + 3] = level_stats[h, 2]
            out_schedule[row + 4] = level_stats[h, 1]
            out_schedule[row + 9] = level_stats[h, 3]
            out_schedule[row + 10] = level_stats[h, 4]
            start += count
    out_schedule[SCHEDULE_ROWS] = row_ends[row_ends.shape[0] - 1]
    out_schedule[SCHEDULE_GROUPS] = group_ends[group_ends.shape[0] - 1]


@wp.kernel
def scatter_positions(
    perm: wp.array[wp.int32],
    node: wp.array[wp.int32],
    node_supernode: wp.array[wp.int32],
    out_pos: wp.array[wp.int32],
    out_owner: wp.array[wp.int32],
) -> None:
    # The inverse permutation, and each position's supernode.
    i = wp.int32(wp.tid())
    v = perm[i]
    out_pos[v] = i
    out_owner[i] = node_supernode[node[v]]


@wp.func
def owns_entry(
    pos: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    column_end: wp.array[wp.int32],
    row: wp.int32,
    column: wp.int32,
) -> wp.int32:
    # The supernode an operator entry adds to the row structure of (``-1`` for none): the
    # supernode of its column, when its row lies past that supernode's columns.
    r = pos[row]
    k = owner[pos[column]]
    return wp.where(r >= column_end[k], k, -1)


@wp.func
def structure_parent(
    parent: wp.array[wp.int32], column_end: wp.array[wp.int32], k: wp.int32, row: wp.int32
) -> wp.int32:
    # The supernode a row of ``k``'s structure is passed up to (``-1`` for none): ``k``'s parent,
    # unless the row is one of the parent's own columns -- there the path ends at its owner.
    q = parent[k]
    return wp.where(q >= 0 and row >= column_end[q], q, -1)


@wp.kernel
def write_structure_paths(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    pos: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    column_end: wp.array[wp.int32],
    parent: wp.array[wp.int32],
    height: wp.array[wp.int32],
    n: wp.int32,
    shift: wp.int32,
    ends: wp.array[wp.vec2i],
    out_keys: wp.array[wp.uint64],
    out_values: wp.array[wp.int32],
) -> None:
    # ``count_row_entries``' structure pairs, each packed as ``(height, supernode, row)`` for one
    # sort and deduplication: the rows come out level-major, each supernode's ascending, at the
    # slots the counts' inclusive scan ``ends`` gives row ``i``.
    i = wp.int32(wp.tid())
    q = wp.where(i > 0, ends[wp.max(i - 1, 0)][1], 0)
    r = pos[i]
    for e in range(offsets[i], offsets[i + 1]):
        k = owns_entry(pos, owner, column_end, i, columns[e])
        while k >= 0:
            out_keys[q] = (wp.uint64(height[k]) << wp.uint64(shift)) | (
                wp.uint64(k) * wp.uint64(n) + wp.uint64(r)
            )
            out_values[q] = q
            q += 1
            k = structure_parent(parent, column_end, k, r)


@wp.kernel
def emit_structure_rows(
    keys: wp.array[wp.uint64],
    run_ends: wp.array[wp.int32],
    key_mask: wp.uint64,
    n: wp.int32,
    out_rows: wp.array[wp.int32],
    out_row_node: wp.array[wp.int32],
    out_row_start: wp.array[wp.int32],
    out_nrow: wp.array[wp.int32],
) -> None:
    # Each distinct sorted pair once (``run_ends`` the in-place inclusive scan of the run starts):
    # its row and supernode stored at its rank, each supernode's first rank and its row count.
    p = wp.int32(wp.tid())
    i, starts = scanned_count(run_ends, p)
    if starts == 0:
        return
    key = keys[p] & key_mask
    k = wp.int32(key // wp.uint64(n))
    out_rows[i] = wp.int32(key % wp.uint64(n))
    out_row_node[i] = k
    if p == 0 or wp.int32((keys[wp.max(p - 1, 0)] & key_mask) // wp.uint64(n)) != k:
        out_row_start[k] = i
    wp.atomic_add(out_nrow, k, 1)


# --------------------------------------------------------------------------------------
# Symbolic analysis: factorization and solve maps
# --------------------------------------------------------------------------------------


@wp.func
def front_local(
    k: wp.int32,
    p: wp.int32,
    c0: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    row_offsets: wp.array[wp.int32],
    rows: wp.array[wp.int32],
) -> wp.int32:
    # Position ``p``'s index in supernode ``k``'s front: a column, or a row of its (ascending) row
    # structure.
    first = c0[k]
    width = ncol[k]
    if p < first + width:
        return p - first
    low = row_offsets[k]
    high = low + front_size[k] - width
    while low < high:
        mid = (low + high) // 2
        if rows[mid] < p:
            low = mid + 1
        else:
            high = mid
    return width + low - row_offsets[k]


@wp.func
def permuted_lower(pos: wp.array[wp.int32], r: wp.int32, column: wp.int32) -> wp.int32:
    # The permuted column of an operator entry of permuted row ``r`` when the entry lies in the
    # permuted lower triangle (diagonal included), ``-1`` otherwise: the one rule that picks the
    # entries the factorization scatters.
    c = pos[column]
    return wp.where(r >= c, c, -1)


@wp.func
def stores_entry(
    offsets: wp.array[wp.int32], columns: wp.array[wp.int32], row: wp.int32, column: wp.int32
) -> wp.int32:
    # Whether row ``row`` stores column ``column`` (``1`` or ``0``): a binary search of the row's
    # columns, sorted in every ``warp.sparse`` matrix, then a scan of the row should it not be.
    begin = offsets[row]
    end = offsets[row + 1]
    if begin >= end:
        return 0
    if columns[wp.lower_bound(columns, begin, end, column)] == column:
        return 1
    for e in range(begin, end):
        if columns[e] == column:
            return 1
    return 0


@wp.kernel
def count_row_entries(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    pos: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    column_end: wp.array[wp.int32],
    parent: wp.array[wp.int32],
    out_counts: wp.array[wp.vec2i],
    out_header: wp.array[wp.int32],
) -> None:
    # Row ``i``'s entries in the permuted lower triangle, and its row-structure pairs, for one
    # scan of both. The row structure as paths: an operator entry's row belongs to the structure
    # of the supernode of its column and of every ancestor up to the row's owner (exclusive); row
    # ``i``'s count of those ``(supernode, row)`` pairs over its entries. And the pattern's
    # structural symmetry: every stored ``(i, j)`` must have its ``(j, i)`` stored too. The
    # ordering, the row structure and the entry maps read one triangle each, so a one-sided entry
    # would leave the factor's fill short of it and its extend-add out of its parent's front.
    i = wp.int32(wp.tid())
    lower = wp.int32(0)
    paths = wp.int32(0)
    r = pos[i]
    for e in range(offsets[i], offsets[i + 1]):
        j = columns[e]
        if permuted_lower(pos, r, j) >= 0:
            lower += 1
        if j != i and stores_entry(offsets, columns, j, i) == 0:
            out_header[HEADER_ASYMMETRIC] = 1
        k = owns_entry(pos, owner, column_end, i, j)
        while k >= 0:
            paths += 1
            k = structure_parent(parent, column_end, k, r)
    out_counts[i] = wp.vec2i(lower, paths)


@wp.kernel
def structure_counts(
    ends: wp.array[wp.vec2i],
    component_ends: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    out_header: wp.array[wp.int32],
) -> None:
    # One thread: the scanned totals into the analysis header, for its one read.
    n = ends.shape[0]
    out_header[HEADER_PAIRS] = ends[n - 1][1]
    out_header[HEADER_ENTRIES] = ends[n - 1][0]
    out_header[HEADER_COMPONENTS] = component_ends[n - 1]
    out_header[HEADER_STORED] = offsets[n]


@wp.kernel
def write_lower_entries(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    pos: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    front_offset: wp.array[wp.int64],
    row_offsets: wp.array[wp.int32],
    rows: wp.array[wp.int32],
    ends: wp.array[wp.vec2i],
    components: wp.int32,
    sorted_labels: wp.array[wp.int32],
    flags: wp.array[wp.int32],
    component_ends: wp.array[wp.int32],
    vertices: wp.array[wp.int32],
    out_source: wp.array[wp.int32],
    out_target: wp.array[wp.int64],
    out_row: wp.array[wp.int32],
    out_column: wp.array[wp.int32],
    out_label: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
    out_last: wp.array[wp.int32],
) -> None:
    # The lower triangle of the permuted operator, in stored order: each entry's front slot, at the
    # slots the lower counts' inclusive scan (``ends``' first component) gives row ``i``.
    #
    # With ``components`` set, thread ``i`` also writes the component tables from the rows in
    # label order (labels ascending): each component's label, where its rows start (the last
    # thread closing the offsets with the row count) and its last-eliminated position, a maximum
    # into the zeroed ``out_last``.
    i = wp.int32(wp.tid())
    if components != 0:
        c = component_ends[i] - 1
        if flags[i] != 0:
            out_label[c] = sorted_labels[i]
            out_offsets[c] = i
        if i == flags.shape[0] - 1:
            out_offsets[c + 1] = i + 1
        wp.atomic_max(out_last, c, pos[vertices[i]])
    q = wp.where(i > 0, ends[wp.max(i - 1, 0)][0], 0)
    r = pos[i]
    for e in range(offsets[i], offsets[i + 1]):
        c = permuted_lower(pos, r, columns[e])
        if c >= 0:
            k = owner[c]
            local = front_local(k, r, c0, ncol, front_size, row_offsets, rows)
            out_source[q] = e
            out_target[q] = front_index(front_offset[k], wp.int64(front_size[k]), local, c - c0[k])
            out_row[q] = r
            out_column[q] = c
            q += 1


@wp.kernel
def parent_locals(
    rows: wp.array[wp.int32],
    row_node: wp.array[wp.int32],
    parent: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    row_offsets: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    column_base: wp.array[wp.int32],
    out_parent_local: wp.array[wp.int32],
    out_keys: wp.array[wp.int32],
    out_pairs: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # Each row-structure entry's index in the parent's front: where ``extend_add`` adds it. And
    # the entry keyed by its row's level-major column index, so one stable sort lists every
    # column's contributions, level by level, in pair order (the forward gather's).
    e = wp.int32(wp.tid())
    v = rows[e]
    k = owner[v]
    key = column_base[k] + v - c0[k]
    out_keys[e] = key
    out_pairs[e] = e
    wp.atomic_add(out_counts, key, 1)
    p = parent[row_node[e]]
    if p < 0:
        out_parent_local[e] = 0
        return
    out_parent_local[e] = front_local(p, v, c0, ncol, front_size, row_offsets, rows)


@wp.kernel
def solve_row_maps(
    level_node: wp.array[wp.int32],
    forward_row_offsets: wp.array[wp.int32],
    backward_column_offsets: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    row_offsets: wp.array[wp.int32],
    n_rows: wp.int32,
    out_r_count: wp.array[wp.int32],
    out_r_target: wp.array[wp.int32],
    out_r_node: wp.array[wp.int32],
    out_c_first: wp.array[wp.int32],
    out_c_count: wp.array[wp.int32],
    out_c_target: wp.array[wp.int32],
    out_c_node: wp.array[wp.int32],
) -> None:
    # Both per-level solve maps of every level in one launch, one item a thread: the forward rows,
    # then the backward columns (the launch's remainder).
    t = wp.int32(wp.tid())
    if t < n_rows:
        # Every solve-block row of every level, level-major: its chunk count (a diagonal-block row
        # stops at its own column's chunk: ``L11^-1`` is lower triangular), where its sum goes (a
        # column's forward entry, or ``-1 - pair`` for a lower row's contribution; ``forward_row``
        # recovers the row from it) and its supernode.
        j = offset_owner(forward_row_offsets, t)
        k = level_node[j]
        r = t - forward_row_offsets[j]
        width = ncol[k]
        out_r_node[t] = k
        if r >= width:
            out_r_count[t] = (width + CHUNK - 1) // CHUNK
            out_r_target[t] = -1 - (row_offsets[k] + r - width)
        else:
            out_r_count[t] = r // CHUNK + 1
            out_r_target[t] = c0[k] + r
    else:
        # Every column of every level, level-major: its backward chunks (from its own: the
        # transposed ``L11^-1`` is zero above it), its position (also the forward solve's gather
        # rows, in the same order) and its supernode.
        u = t - n_rows
        jc = offset_owner(backward_column_offsets, u)
        kc = level_node[jc]
        i = u - backward_column_offsets[jc]
        out_c_node[u] = kc
        out_c_first[u] = i // CHUNK
        out_c_count[u] = (front_size[kc] + CHUNK - 1) // CHUNK
        out_c_target[u] = c0[kc] + i


# --------------------------------------------------------------------------------------
# Symbolic analysis: components
# --------------------------------------------------------------------------------------


@wp.kernel
def component_chunks_and_diagonals(
    component_offsets: wp.array[wp.int32],
    last: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    front_offset: wp.array[wp.int64],
    c0: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    out_chunk_offsets: wp.array[wp.int32],
    out_diagonal: wp.array[wp.int64],
) -> None:
    # A component's ``NULL_SPACE_CHUNK`` count, into the tail of its chunk offsets (scanned after;
    # component 0 writes the leading zero), and where its last-eliminated row's diagonal sits in
    # the fronts arena.
    c = wp.int32(wp.tid())
    if c == 0:
        out_chunk_offsets[0] = 0
    count = component_offsets[c + 1] - component_offsets[c]
    out_chunk_offsets[c + 1] = (count + NULL_SPACE_CHUNK - 1) // NULL_SPACE_CHUNK
    i = last[c]
    k = owner[i]
    local = i - c0[k]
    out_diagonal[c] = front_index(front_offset[k], wp.int64(front_size[k]), local, local)


# ``serial_fronts``' totals: the fronts stack's peak, the solve blocks' entries, the distinct rows,
# and whether the operator's leading diagonal is negative.
SERIAL_TOTALS = 4


@wp.kernel
def serial_fronts(
    ncol: wp.array[wp.int32],
    nrow: wp.array[wp.int32],
    parent: wp.array[wp.int32],
    row_ends: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    probe_rows: wp.int32,
    stack: wp.array[wp.int32],
    out_front_size: wp.array[wp.int32],
    out_parent: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
    out_child_first: wp.array[wp.int32],
    out_child_next: wp.array[wp.int32],
    out_front_offset: wp.array[wp.int64],
    out_complement_offset: wp.array[wp.int64],
    out_block_offset: wp.array[wp.int64],
    out_totals: wp.array[wp.int64],
) -> None:
    # The CPU device's schedule, one thread: the supernodes in postorder and where ``factor_serial``
    # forms each front and leaves its Schur complement on the stack, each supernode's children, its
    # front size and its solve block. The elimination order is mostly a postorder already, but was
    # not one on ``bunny``, in many components.
    n_sn = ncol.shape[0]
    block = wp.int64(0)
    for k in range(n_sn):
        out_child_first[k] = -1
        out_front_size[k] = ncol[k] + nrow[k]
        out_block_offset[k] = block
        block += wp.int64(out_front_size[k]) * wp.int64(ncol[k])
        # As the extend-add reads it: a root's own ``-1`` as ``0``, never read.
        out_parent[k] = wp.max(parent[k], 0)
    depth = wp.int32(0)
    for back in range(n_sn):
        # From the last, so that a parent's list ascends.
        k = n_sn - 1 - back
        out_child_next[k] = -1
        if parent[k] >= 0:
            out_child_next[k] = out_child_first[parent[k]]
            out_child_first[parent[k]] = k
    for k in range(n_sn):
        if parent[k] < 0:
            stack[depth] = k
            depth += 1
    # The last supernode visited first, each before its children: a postorder read backwards.
    at = n_sn
    while depth > 0:
        depth -= 1
        k = stack[depth]
        at -= 1
        out_order[at] = k
        child = out_child_first[k]
        while child >= 0:
            stack[depth] = child
            depth += 1
            child = out_child_next[child]
    top = wp.int64(0)
    peak = wp.int64(0)
    for p in range(n_sn):
        k = out_order[p]
        size = wp.int64(out_front_size[k])
        rows = wp.int64(nrow[k])
        out_front_offset[k] = top
        peak = wp.max(peak, top + size * size)
        if out_child_first[k] >= 0:
            top = out_complement_offset[out_child_first[k]]
        out_complement_offset[k] = top
        top += rows * rows
    out_totals[0] = peak
    out_totals[1] = block
    out_totals[2] = wp.int64(row_ends[row_ends.shape[0] - 1])
    out_totals[3] = wp.where(
        leading_diagonal_total(offsets, columns, values, probe_rows) < wp.float64(0.0),
        wp.int64(1),
        wp.int64(0),
    )


@wp.kernel
def serial_front_maps(
    rows: wp.array[wp.int32],
    row_node: wp.array[wp.int32],
    parent: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    row_offsets: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    entry_column: wp.array[wp.int32],
    n_rows: wp.int32,
    out_parent_local: wp.array[wp.int32],
    out_entry_order: wp.array[wp.int32],
    out_entry_offsets: wp.array[wp.int32],
) -> None:
    # The CPU device's maps, one thread: each row-structure entry's index in the parent's front, and
    # the operator's lower entries by front, ascending (a counting sort; ``out_entry_offsets``
    # zeroed).
    for e in range(n_rows):
        # An entry of a row structure has an ancestor's row, so its supernode has a parent.
        out_parent_local[e] = front_local(
            parent[row_node[e]], rows[e], c0, ncol, front_size, row_offsets, rows
        )
    n_sn = c0.shape[0]
    n_entries = entry_column.shape[0]
    for e in range(n_entries):
        out_entry_offsets[owner[entry_column[e]]] += 1
    total = wp.int32(0)
    for k in range(n_sn):
        count = out_entry_offsets[k]
        out_entry_offsets[k] = total
        total += count
    for e in range(n_entries):
        k = owner[entry_column[e]]
        out_entry_order[out_entry_offsets[k]] = e
        out_entry_offsets[k] += 1
    # Each start is now its end: moved up by one.
    for back in range(n_sn):
        k = n_sn - back
        out_entry_offsets[k] = out_entry_offsets[k - 1]
    out_entry_offsets[0] = 0


# --------------------------------------------------------------------------------------
# Symbolic analysis: a 2 x 2 block expansion, from the scalar pattern's analysis
# --------------------------------------------------------------------------------------
#
# Unknown ``v`` of the scalar pattern becomes the expansion's ``2 v`` and ``2 v + 1``, eliminated
# one after the other where ``v`` was. The expansion's graph is the scalar one with every vertex
# doubled into a clique, so this order's supernodal elimination tree is the scalar tree, each
# supernode with twice the columns and every structure row ``r`` as the pair ``2 r``, ``2 r + 1``:
# the scalar structure doubled, with no ordering, sort or deduplication of its own. So are the
# components, but for an empty scalar row (an unreferenced vertex), whose two rows are two
# components: each scalar component becomes two, the second empty unless it is such a row's.


@wp.func
def lone_empty_row(offsets: wp.array[wp.int32], v: wp.int32) -> wp.int32:
    # ``1`` when scalar row ``v`` stores nothing, read off the expansion's row ``2 v``: its two
    # rows are then components of their own; ``0`` otherwise.
    return wp.where(offsets[2 * v] == offsets[2 * v + 1], 1, 0)


@wp.kernel
def expanded_rows(
    offsets: wp.array[wp.int32],
    perm: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    labels: wp.array[wp.int32],
    component_rows: wp.array[wp.int32],
    out_perm: wp.array[wp.int32],
    out_pos: wp.array[wp.int32],
    out_owner: wp.array[wp.int32],
    out_labels: wp.array[wp.int32],
    out_component_rows: wp.array[wp.int32],
) -> None:
    # Index ``i`` of each per-row table -- position ``i``, vertex ``i``, ``i``-th row in label
    # order -- as the expansion's two: the permutation and its inverse, the owners, the component
    # labels (doubled, so they stay rows of their component and keep its order; an empty row's
    # second its own) and the rows in label order.
    i = wp.int32(wp.tid())
    v = perm[i]
    lone = lone_empty_row(offsets, i)
    for a in range(2):
        out_perm[2 * i + a] = 2 * v + a
        out_pos[2 * v + a] = 2 * i + a
        out_owner[2 * i + a] = owner[i]
        out_labels[2 * i + a] = 2 * labels[i] + a * lone
        out_component_rows[2 * i + a] = 2 * component_rows[i] + a


@wp.kernel
def expanded_supernodes(
    ncol: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    parent: wp.array[wp.int32],
    row_offsets: wp.array[wp.int32],
    rows: wp.array[wp.int32],
    n_rows: wp.int32,
    out_ncol: wp.array[wp.int32],
    out_c0: wp.array[wp.int32],
    out_nrow: wp.array[wp.int32],
    out_parent: wp.array[wp.int32],
    out_column_end: wp.array[wp.int32],
    out_row_offsets: wp.array[wp.int32],
    out_rows: wp.array[wp.int32],
    out_row_node: wp.array[wp.int32],
    out_header: wp.array[wp.int32],
    out_row_ends: wp.array[wp.int32],
) -> None:
    # Supernode ``k`` doubled: its columns, first column, row count and column end, its parent
    # (the clamped scalar one, ``-1`` again for a root: exactly the supernodes with no row), and
    # its structure rows, each as its pair at twice its slot. Thread 0 also writes the supernode
    # count ``supernode_heights`` reads and the distinct row count the schedule reads.
    k = wp.int32(wp.tid())
    width = ncol[k]
    below = front_size[k] - width
    out_ncol[k] = 2 * width
    out_c0[k] = 2 * c0[k]
    out_nrow[k] = 2 * below
    out_parent[k] = wp.where(below > 0, parent[k], -1)
    out_column_end[k] = 2 * (c0[k] + width)
    first = row_offsets[k]
    out_row_offsets[k] = 2 * first
    for t in range(first, first + below):
        for a in range(2):
            out_rows[2 * t + a] = 2 * rows[t] + a
            out_row_node[2 * t + a] = k
    if k == 0:
        out_header[HEADER_SUPERNODES] = ncol.shape[0]
        out_row_ends[0] = 2 * n_rows


@wp.kernel
def expanded_component_tables(
    offsets: wp.array[wp.int32],
    label: wp.array[wp.int32],
    component_offsets: wp.array[wp.int32],
    component_rows: wp.array[wp.int32],
    last: wp.array[wp.int32],
    out_label: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
    out_last: wp.array[wp.int32],
) -> None:
    # Scalar component ``c`` as the expansion's ``2 c`` and ``2 c + 1``: each one's label, its
    # rows' start in label order and its last-eliminated position. An empty row's two rows are
    # one each; any other component is all ``2 c``'s, and ``2 c + 1`` holds no row, its label and
    # last position ``2 c``'s, so its pin repeats ``2 c``'s and no row's search lands on it.
    c = wp.int32(wp.tid())
    start = component_offsets[c]
    count = component_offsets[c + 1] - start
    lone = wp.where(count == 1, lone_empty_row(offsets, component_rows[start]), 0)
    out_label[2 * c] = 2 * label[c]
    out_offsets[2 * c] = 2 * start
    out_last[2 * c] = 2 * last[c] + 1 - lone
    out_label[2 * c + 1] = 2 * label[c] + lone
    out_offsets[2 * c + 1] = 2 * start + wp.where(lone != 0, 1, 2 * count)
    out_last[2 * c + 1] = 2 * last[c] + 1
    if c == label.shape[0] - 1:
        out_offsets[2 * c + 2] = 2 * component_offsets[c + 1]


# --------------------------------------------------------------------------------------
# Symbolic analysis: landmark coordinates (an ordering from the pattern alone)
# --------------------------------------------------------------------------------------

# ``breadth_first_level`` launches per recorded round of the breadth-first loop.
BFS_LEVELS_PER_ROUND = 16
# ``bfs_state`` slots: loop condition, the round's first level, the last level that reached a row.
BFS_CONDITION = wp.int32(0)
BFS_LEVEL = wp.int32(1)
BFS_REACHED = wp.int32(2)


@wp.kernel
def seed_breadth_first(
    labels: wp.array[wp.int32],
    seeds: wp.array[wp.int32],
    out_distance: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # Distance zero at each component's seed (``-1`` for a component without one), and the
    # breadth-first loop armed at level one.
    v = wp.int32(wp.tid())
    out_distance[v] = wp.where(seeds[labels[v]] == v, 0, -1)
    if v == 0:
        out_state[BFS_CONDITION] = 1
        out_state[BFS_LEVEL] = 1
        out_state[BFS_REACHED] = 0


@wp.kernel
def breadth_first_level(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    step: wp.int32,
    state: wp.array[wp.int32],
    distance: wp.array[wp.int32],
) -> None:
    # One level of every component's search at once: an unreached row next to a row of the
    # previous level is at this one. A row reached in this launch reads as neither, so the levels
    # stay exact whatever the thread order. The row is read four entries a step
    # (``array.row_chunk_entries``), a step's column and distance loads in flight together: any
    # neighbour of the previous level reaches the row, so which one the step finds decides
    # nothing. CUDA only: the CPU device searches on the host.
    v = wp.int32(wp.tid())
    if distance[v] >= 0:
        return
    previous = state[BFS_LEVEL] + step - 1
    end = offsets[v + 1]
    for e in range(offsets[v], end, 4):
        ring = row_chunk_entries(columns, e, end)
        if (
            distance[ring[0]] == previous
            or distance[ring[1]] == previous
            or distance[ring[2]] == previous
            or distance[ring[3]] == previous
        ):
            distance[v] = previous + 1
            state[BFS_REACHED] = previous + 1
            return


@wp.kernel
def breadth_first_advance(state: wp.array[wp.int32]) -> None:
    # Continue while the round's last level still reached a row.
    last = state[BFS_LEVEL] + BFS_LEVELS_PER_ROUND - 1
    state[BFS_CONDITION] = wp.where(state[BFS_REACHED] == last, 1, 0)
    state[BFS_LEVEL] = last + 1


@wp.kernel
def farthest_rows(
    labels: wp.array[wp.int32],
    distance: wp.array[wp.int32],
    first: wp.array[wp.float32],
    second: wp.array[wp.float32],
    store: wp.int32,
    search: wp.int32,
    out_coordinate: wp.array[wp.float32],
    out_key: wp.array[wp.uint64],
) -> None:
    # With ``store`` set, the last search's ``distance`` as a landmark coordinate (zero off the
    # searched components), plus the row's label over ``n`` where no search follows; with
    # ``search`` set, per component the row farthest by ``min(first, second)``, the lowest such row
    # on a tie: the larger distance in the high word, the complemented row in the low one.
    # ``first`` or ``second`` may be ``out_coordinate`` itself: row ``v`` reads it only at ``v``,
    # after its own store. An array a flag leaves off may be ``None``.
    v = wp.int32(wp.tid())
    if search == 0:
        # The last axis also sets the components apart. Left in one place, thousands of small ones
        # were all cut by one split, and its separator was a front of a row or two from each.
        # Under a hop apart: spread over the rows' count, a few of them turned a large component's
        # first cuts to this axis, and its factor grew 2x and more.
        shift = wp.float32(labels[v]) / wp.float32(labels.shape[0])
        out_coordinate[v] = wp.float32(wp.max(distance[v], 0)) + shift
        return
    if store != 0:
        out_coordinate[v] = wp.float32(wp.max(distance[v], 0))
    value = wp.min(first[v], second[v])
    if value < wp.float32(0.0):
        return
    key = (wp.uint64(value) << wp.uint64(32)) | wp.uint64(UINT32_ALL_BITS - wp.uint32(v))
    wp.atomic_max(out_key, labels[v], key)


@wp.kernel
def farthest_seeds(
    key: wp.array[wp.uint64],
    size: wp.array[wp.int32],
    min_size: wp.int32,
    use_first: wp.int32,
    out_seed: wp.array[wp.int32],
) -> None:
    # Each label slot's next seed: its lowest row on the first search, else its farthest row;
    # ``-1`` for a component of at most ``min_size`` rows (its rows all share one place). A slot
    # holding rows is a label, the smallest row of its component (the labels counted by
    # ``scatter.count_occurrences``), so that lowest row is ``c`` itself.
    c = wp.int32(wp.tid())
    seed = wp.int32(-1)
    if size[c] > min_size:
        if use_first != 0:
            seed = c
        else:
            seed = wp.int32(UINT32_ALL_BITS - wp.uint32(key[c] & wp.uint64(0xFFFFFFFF)))
    out_seed[c] = seed


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(factor_level, (LEVEL_LANES,))


_declare_block_dims()
