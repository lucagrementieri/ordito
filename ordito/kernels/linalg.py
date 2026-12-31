"""
Kernels for the shared sparse linear-algebra layer (``ordito/linalg.py``).

The **reduced-system assembly** used by every fixed-value quadratic solve (``harmonic`` / ``tutte``
/ ``lscm`` / ``arap``). It is a **CSR-to-CSR** extraction in two passes -- count the surviving
entries per free row, then fill them -- rather than a COO emission handed to
``warp.sparse.bsr_from_triplets``. The input rows come out of a CSR, so they are already row-major,
already column-sorted and already duplicate-free, and ``free_map`` is monotone, so the extracted
row is sorted by construction: the sort and duplicate-accumulation a triplet build performs are pure
waste here, and that build was the overwhelming majority of ``min_quad_with_fixed``'s device time.

The module's other half, the batched conjugate-gradient iteration that solves the system this
assembles, lives in ``ordito.kernels.algorithms.conjugate_gradient``.

!!! note
    ``smoothing``'s region assembly (``dirichlet_system_values`` / ``least_squares_rows`` /
    ``normal_equations_*``) is deliberately *not* merged in here. It looks similar but solves a
    different problem: it **builds** the operator from per-edge weights over a region's own
    pattern, whereas these kernels **extract** the free-free block of an operator that already
    exists. Routing it through here would force an extra full matrix build.
"""

from typing import Any

import warp as wp
from warp._src.sparse import make_bsr_mv_kernel, make_bsr_mv_tiled_kernel
from warp._src.types import array as array_type
from warp._src.types import type_is_generic

from ordito.constants import TILE_1D
from ordito.kernels.array import (
    OverloadTable,
    append_slot_if,
    csr_row_long,
    declare_block_dims,
    device_is_cpu,
    inverse_or_one,
    row_chunk_slots,
)
from ordito.kernels.reduce import (
    block_chunk,
    block_max,
    block_sum,
    thread_fence,
    warp_group_sum_float,
)

wp.set_module_options({"enable_backward": False})


# The ``float64`` types of the small dense systems a kernel solves a row: the quadric fits' five
# (``curvature``) and six (``smoothing``) coefficients.
vec5d = wp.types.vector(length=5, dtype=wp.float64)
mat55d = wp.types.matrix(shape=(5, 5), dtype=wp.float64)
vec6d = wp.types.vector(length=6, dtype=wp.float64)
mat66d = wp.types.matrix(shape=(6, 6), dtype=wp.float64)
# The pivot of a system whose entries are about one under which ``solve_by_pivots_*`` leaves it to
# ``solve_by_reflections_*``. Any value from 1e-10 up times the same on the quadric fits.
LEAST_FIT_PIVOT = wp.float64(1e-6)
# What ``solve_by_reflections_*`` calls singular.
SINGULAR_COLUMN = wp.float64(1e-14)


def _dense_solvers(
    size: int, matrix_type: type, vector_type: type
) -> tuple[wp.Function, wp.Function]:
    # The two solvers of a ``size`` by ``size`` symmetric system ``A x = b``: a matrix has no
    # readable rank in kernel scope, and their loops unroll on it. Each returns ``(x, ok)``.
    #
    # **The thresholds are absolute, so the caller owns the system's scale.** A relative test is not
    # available: the normal matrix of a polynomial fit is scaled *inhomogeneously* by its design row
    # (``[u^2, u v, v^2, u, v]`` spreads a mesh scale ``h`` over ``h^8`` to ``h^2`` on the diagonal
    # alone). A caller divides its local coordinates by its neighbourhood's radius first, which
    # makes the entries about one; one that skips it is told that a perfectly good system is
    # singular.
    def _by_pivots(matrix: matrix_type, rhs: vector_type) -> tuple[vector_type, wp.bool]:
        # ``L D L^T``, the pivots on the diagonal and ``L`` below it. Not ``ok`` where a pivot is
        # small: the caller then forms the system again as exactly as it can and hands it to
        # ``_by_reflections``, which says whether it is singular.
        least = wp.float64(1.0)
        for j in range(size):
            pivot = matrix[j, j]
            for m in range(j):
                pivot -= matrix[j, m] * matrix[j, m] * matrix[m, m]
            least = wp.min(least, pivot)
            pivot = wp.max(pivot, LEAST_FIT_PIVOT)
            matrix[j, j] = pivot
            for row in range(j + 1, size):
                entry = matrix[row, j]
                for m in range(j):
                    entry -= matrix[row, m] * matrix[j, m] * matrix[m, m]
                matrix[row, j] = entry / pivot
        for row in range(size):
            for m in range(row):
                rhs[row] = rhs[row] - matrix[row, m] * rhs[m]
        for row in range(size):
            rhs[row] = rhs[row] / matrix[row, row]
        for step in range(size):
            row = size - 1 - step
            for m in range(row + 1, size):
                rhs[row] = rhs[row] - matrix[m, row] * rhs[m]
        return rhs, least >= LEAST_FIT_PIVOT

    def _by_reflections(matrix: matrix_type, rhs: vector_type) -> tuple[vector_type, wp.bool]:
        # Householder's reduction. Not ``ok``, and ``rhs`` as it then stands, where a column's norm
        # after the reflections before it, ``|R[k, k]|``, is under ``SINGULAR_COLUMN``: that is the
        # pivot a Gaussian elimination would test to within a ``sqrt(size)`` factor. The
        # reflections are applied to the matrix and the right-hand side in place, as an explicit
        # ``Q`` nearly doubled the registers of the quadric fits' kernels.
        for k in range(size):
            norm = wp.float64(0.0)
            for row in range(k, size):
                norm += matrix[row, k] * matrix[row, k]
            norm = wp.sqrt(norm)
            if norm < SINGULAR_COLUMN:
                return rhs, False
            head = matrix[k, k] + wp.where(matrix[k, k] < wp.float64(0.0), -norm, norm)
            # ``2 / |h|^2`` of the reflection's vector ``h``, whose head is ``head``.
            scale = wp.float64(1.0) / (norm * wp.abs(head))
            for column in range(k + 1, size):
                along = head * matrix[k, column]
                for row in range(k + 1, size):
                    along += matrix[row, k] * matrix[row, column]
                along = along * scale
                matrix[k, column] = matrix[k, column] - along * head
                for row in range(k + 1, size):
                    matrix[row, column] = matrix[row, column] - along * matrix[row, k]
            along = head * rhs[k]
            for row in range(k + 1, size):
                along += matrix[row, k] * rhs[row]
            along = along * scale
            rhs[k] = rhs[k] - along * head
            for row in range(k + 1, size):
                rhs[row] = rhs[row] - along * matrix[row, k]
            matrix[k, k] = matrix[k, k] - head
        for step in range(size):
            k = size - 1 - step
            entry = rhs[k]
            for column in range(k + 1, size):
                entry -= matrix[k, column] * rhs[column]
            rhs[k] = entry / matrix[k, k]
        return rhs, True

    return (
        wp.func(_by_pivots, name=f"solve_by_pivots_{size}"),
        wp.func(_by_reflections, name=f"solve_by_reflections_{size}"),
    )


solve_by_pivots_5, solve_by_reflections_5 = _dense_solvers(5, mat55d, vec5d)
solve_by_pivots_6, solve_by_reflections_6 = _dense_solvers(6, mat66d, vec6d)


@wp.func
def free_row(fixed_mask: wp.array[wp.bool], free_map: wp.array[wp.int32], i: wp.int32) -> wp.int32:
    # The compact row index degree of freedom ``i`` occupies in the reduced system, or ``-1`` when
    # it is pinned and has no row at all. The sentinel rather than an early return, because a
    # ``@wp.func`` cannot return for its caller.
    #
    # This does not shorten the three lines it replaces -- ``if ri < 0: return`` costs what
    # ``if fixed_mask[i]: return`` cost. What it buys is that the mask/compact-index convention is
    # written down *once*, in the module that owns the elimination, instead of being re-inferred at
    # every site: ``free_map`` is defined only where ``fixed_mask`` is False, it is monotone
    # non-decreasing over the free indices (which is what lets ``interior_row_entries`` skip a
    # triplet sort), and reading it at a pinned index gives a stale or out-of-range value rather
    # than an error.
    #
    # **The mask's polarity is the argument's name and nothing else**, which is why ``selected_row``
    # below exists: both ask the identical question of a (mask, index map) pair, this one of a mask
    # marking what is *excluded* and that one of a mask marking what is *kept*. Two polarities are
    # in the tree because two families of caller legitimately hold different masks -- the Dirichlet
    # eliminations pin a boundary (``linalg``, ``parametrization``, ``heat/signed`` and three
    # kernels in ``smoothing``), while the region solves take "which vertices may move" straight
    # from their public signature -- and inverting one to reach the other costs a ``wp.map`` and an
    # ``(n,)`` buffer per call. What must not happen again is a *third* site inferring the
    # convention from scratch: ``smoothing.gather_free_positions`` was written that way, six lines
    # from a kernel of the opposite sense in a file that already imported this function.
    if fixed_mask[i]:
        return wp.int32(-1)
    return free_map[i]


@wp.func
def selected_row(
    selected_mask: wp.array[wp.bool], index_map: wp.array[wp.int32], i: wp.int32
) -> wp.int32:
    # ``free_row`` for a mask of the opposite sense: the compact row index element ``i`` occupies in
    # the reduced system, or ``-1`` when the mask does not keep it. See ``free_row`` for why there
    # are two and for the contract on ``index_map`` (which is ``array.mask_to_compact_ranks``'s
    # output, exactly as ``free_map`` is ``linalg.free_partition``'s -- the same array, built from
    # the two complementary masks).
    #
    # Two of ``smoothing``'s region-solve kernels ask this of *two different* partitions at once --
    # the free vertices and the wider set of rows the least-squares system carries -- so having one
    # name for the question is what keeps those readable; and asking it once per neighbour replaces
    # a mask test followed by a separate map read.
    if not selected_mask[i]:
        return wp.int32(-1)
    return index_map[i]


@wp.func
def interior_kept(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    fixed_mask: wp.array[wp.bool],
    i: wp.int32,
) -> wp.int32:
    # How many of row ``i``'s entries survive the elimination: those whose column is free. Shared
    # by the two extractions' counting passes (``interior_row_counts``,
    # ``interior_partition_counts``).
    kept = wp.int32(0)
    for e in range(offsets[i], offsets[i + 1]):
        if not fixed_mask[columns[e]]:
            kept += 1
    return kept


@wp.func
def interior_rhs_row(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    fixed_mask: wp.array[wp.bool],
    fixed_values: wp.array2d[wp.float64],
    scale: wp.float64,
    load: wp.array2d[wp.float64],
    i: wp.int32,
    ri: wp.int32,
    out_rhs: wp.array2d[wp.float64],
) -> None:
    # Column ``ri`` of the reduced right-hand side, from free row ``i`` of ``Q``: the load's entry
    # less the pinned columns' ``scale * Q_ij bc_j``, for every right-hand-side row. A row past
    # ``load``'s or ``fixed_values``' own row count reads that array as zero. Shared by both
    # extractions (``interior_row_counts``, ``interior_partition_system``).
    for c in range(out_rhs.shape[0]):
        acc = wp.float64(0.0)
        if c < load.shape[0]:
            acc = load[c, i]
        if c < fixed_values.shape[0]:
            for e in range(offsets[i], offsets[i + 1]):
                j = columns[e]
                if fixed_mask[j]:
                    acc -= scale * values[e] * fixed_values[c, j]
        out_rhs[c, ri] = acc


# Rows a block of the free-free extraction's kernels holds, a row a lane on CUDA.
INTERIOR_ROWS_PER_BLOCK = 256


@wp.func
def interior_kept_block(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    fixed_mask: wp.array[wp.bool],
    i: wp.int32,
    lane: wp.int32,
) -> wp.int32:
    # ``interior_kept`` by a whole block, its lanes striding the row (every lane must call it).
    kept = wp.int32(0)
    for e in range(offsets[i] + lane, offsets[i + 1], wp.block_dim()):
        if not fixed_mask[columns[e]]:
            kept += 1
    return block_sum(kept)


@wp.func
def interior_rhs_row_block(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    fixed_mask: wp.array[wp.bool],
    fixed_values: wp.array2d[wp.float64],
    scale: wp.float64,
    load: wp.array2d[wp.float64],
    i: wp.int32,
    ri: wp.int32,
    lane: wp.int32,
    out_rhs: wp.array2d[wp.float64],
) -> None:
    # ``interior_rhs_row`` by a whole block, its lanes striding the row and the block summing the
    # pinned columns in a fixed tree, lane 0 writing (every lane must call it).
    for c in range(out_rhs.shape[0]):
        acc = wp.float64(0.0)
        if c < fixed_values.shape[0]:
            for e in range(offsets[i] + lane, offsets[i + 1], wp.block_dim()):
                j = columns[e]
                if fixed_mask[j]:
                    acc -= scale * values[e] * fixed_values[c, j]
        acc = block_sum(acc)
        if lane == 0:
            seed = wp.float64(0.0)
            if c < load.shape[0]:
                seed = load[c, i]
            out_rhs[c, ri] = seed + acc


@wp.func
def emit_interior_row_block(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    fixed_mask: wp.array[wp.bool],
    scale: wp.float64,
    i: wp.int32,
    slot: wp.int32,
    rank_table: wp.array[Any],
    rank_of: wp.Function,
    lane: wp.int32,
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
):
    # ``emit_interior_row`` by a whole block (every lane must call it): the row a chunk of
    # ``block_dim`` entries at a time, each kept entry's slot its rank among the chunk's kept
    # entries (an exclusive scan) past those of the chunks before, so the row keeps its order.
    lanes = wp.block_dim()
    end = offsets[i + 1]
    for chunk in range(offsets[i], end, lanes):
        e = chunk + lane
        kept = wp.int32(0)
        if e < end:
            if not fixed_mask[columns[e]]:
                kept = 1
        before = wp.untile(wp.tile_scan_exclusive(wp.tile(kept)))
        if kept != 0:
            out_columns[slot + before] = rank_of(rank_table, columns[e])
            out_values[slot + before] = scale * values[e]
        slot += block_sum(kept)


@wp.kernel
def interior_row_counts(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    fixed_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    fixed_values: wp.array2d[wp.float64],
    scale: wp.float64,
    load: wp.array2d[wp.float64],
    out_counts: wp.array[wp.int32],
    out_rhs: wp.array2d[wp.float64],
) -> None:
    # Pass 1 of the free-free extraction: one thread per row ``i`` of the operator ``Q`` (positive
    # semi-definite), counting the entries of that row whose column also survives. The right-hand
    # side rides along in the same launch because it needs the identical row scan and depends on
    # nothing this pass produces: fixed-column contributions move to the right-hand side as
    # ``Q_uu x_u = -Q_ub bc``, generalized to ``n_rhs`` columns (``fixed_values`` is
    # ``(n_rhs, n_dofs)``, ``out_rhs`` is ``(n_rhs, n_free)``). Assembled in float64: the biharmonic
    # (k > 1) operator squares the Laplacian condition number, beyond float32 CG's reach; LSCM's
    # coupled u/v system is likewise ill-conditioned.
    #
    # Launch tiled over ``INTERIOR_ROWS_PER_BLOCK`` rows a block: a lane takes its rows in order; a
    # long row (``csr_row_long``) is left to the whole block after, so a block without one pays
    # one reduction.
    blk, lane = wp.tid()
    first, rows = block_chunk(fixed_mask.shape[0], blk, INTERIOR_ROWS_PER_BLOCK)
    if rows <= 0:
        return
    found = wp.int32(0)
    for r in range(lane, rows, wp.block_dim()):
        i = first + r
        ri = free_row(fixed_mask, free_map, i)
        if ri < 0:
            continue
        if csr_row_long(offsets, i):
            found = 1
            continue
        # A free row every one of whose columns is pinned counts 0 and becomes an *empty* CSR row,
        # not a dropped one -- the scan of these counts is what keeps the row offsets in step.
        out_counts[ri] = interior_kept(offsets, columns, fixed_mask, i)
        # The thread owns row ``ri`` of ``out_rhs`` exclusively, so a single register accumulator
        # and write suffice per right-hand-side column.
        #
        # The nest re-reads the row once per right-hand side, which looks like an ``n_rhs``-fold
        # read amplification worth inverting (scan the row once into an ``n_rhs``-wide register
        # vector). Measured before building it, and it is not: this kernel is launched **once**
        # per ``min_quad_with_fixed``, one of fifteen launches in the solve, and ``n_rhs`` is **1**
        # for the default call -- so the inner loop runs a single iteration and there is nothing
        # to invert. The callers that pass more are ``lscm`` (2) and a vector-valued ``harmonic``
        # (3), where the whole pass is still one launch against a conjugate-gradient solve whose
        # iteration count dominates. A register vector would also need a compile-time ``MAX_RHS``
        # cap, which is a new documented limitation bought for nothing.
        #
        # ``scale`` multiplies ``Q`` as it is read (``-1`` extracts ``-L`` from a Laplacian with no
        # negated copy; ``scale * q`` is exact for that), and an optional full-length ``load`` row
        # -- ``None`` reads as zero rows -- seeds the accumulator, so a linear term ``b_u`` is
        # compacted in this launch rather than a scatter of its own. A right-hand-side row past
        # either array's own row count reads that array as zero.
        interior_rhs_row(
            offsets, columns, values, fixed_mask, fixed_values, scale, load, i, ri, out_rhs
        )
    if block_sum(found) == 0:
        return
    for r in range(rows):
        i = first + r
        ri = free_row(fixed_mask, free_map, i)
        if ri >= 0 and csr_row_long(offsets, i):
            kept = interior_kept_block(offsets, columns, fixed_mask, i, lane)
            if lane == 0:
                out_counts[ri] = kept
            interior_rhs_row_block(
                offsets, columns, values, fixed_mask, fixed_values, scale, load, i, ri, lane,
                out_rhs,
            )  # fmt: skip


@wp.func
def mapped_rank(free_map: wp.array[wp.int32], j: wp.int32) -> wp.int32:
    # ``emit_interior_row``'s ``rank_of`` from a free map handed in (``interior_system_csr``).
    return free_map[j]


@wp.func
def scanned_rank(ranks: wp.array[wp.vec2i], j: wp.int32) -> wp.int32:
    # ``emit_interior_row``'s ``rank_of`` from the scanned ``(free, kept)`` pairs
    # (``interior_partition_system``).
    return ranks[j][0]


@wp.func
def emit_interior_row(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    fixed_mask: wp.array[wp.bool],
    scale: wp.float64,
    i: wp.int32,
    slot: wp.int32,
    rank_table: wp.array[Any],
    rank_of: wp.Function,
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
):
    # Row ``i``'s surviving (unpinned-column) entries of ``Q``, scaled, from ``slot`` on, each
    # column renumbered to ``rank_of(rank_table, j)``: the emit both extractions share.
    for e in range(offsets[i], offsets[i + 1]):
        j = columns[e]
        if not fixed_mask[j]:
            out_columns[slot] = rank_of(rank_table, j)
            out_values[slot] = scale * values[e]
            slot += 1


@wp.kernel
def interior_system_csr(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    fixed_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    row_offsets: wp.array[wp.int32],
    scale: wp.float64,
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
) -> None:
    # Pass 2: one thread per row ``i`` of ``Q``, writing that row's surviving entries into the slots
    # ``row_offsets`` reserved for it. ``row_offsets`` is read-only here -- it is the exclusive scan
    # of ``interior_row_counts``' output, produced by ``counts_to_offsets`` in the wrapper -- so the
    # destination range is exactly the right size and no two threads overlap. Column order is
    # inherited from ``Q``'s row and ``free_map`` is monotone non-decreasing, so the emitted row is
    # column-sorted by construction -- which is the whole reason this can skip a triplet sort.
    #
    # Launch tiled over ``INTERIOR_ROWS_PER_BLOCK`` rows a block: a lane takes its rows in order; a
    # long row (``csr_row_long``) is left to the whole block after, so a block without one pays
    # one reduction.
    blk, lane = wp.tid()
    first, rows = block_chunk(fixed_mask.shape[0], blk, INTERIOR_ROWS_PER_BLOCK)
    if rows <= 0:
        return
    found = wp.int32(0)
    for r in range(lane, rows, wp.block_dim()):
        i = first + r
        ri = free_row(fixed_mask, free_map, i)
        if ri < 0:
            continue
        if csr_row_long(offsets, i):
            found = 1
            continue
        emit_interior_row(
            offsets, columns, values, fixed_mask, scale, i, row_offsets[ri], free_map,
            mapped_rank, out_columns, out_values,
        )  # fmt: skip
    if block_sum(found) == 0:
        return
    for r in range(rows):
        i = first + r
        ri = free_row(fixed_mask, free_map, i)
        if ri >= 0 and csr_row_long(offsets, i):
            emit_interior_row_block(
                offsets, columns, values, fixed_mask, scale, i, row_offsets[ri], free_map,
                mapped_rank, lane, out_columns, out_values,
            )  # fmt: skip


@wp.kernel
def interior_partition_counts(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    fixed_mask: wp.array[wp.bool],
    out_ranks: wp.array[wp.vec2i],
) -> None:
    # The partitioned extraction's one counting pass (``linalg.partitioned_interior_system``): row
    # ``i``'s ``(free, kept entries)`` at ``i + 1`` of an ``n + 1`` buffer, ``(0, 0)`` for a pinned
    # row, and the leading zero by thread 0, so one inclusive scan of it holds every row's free
    # rank and output offset at once, and its last element both totals for one read.
    #
    # Launch tiled over ``INTERIOR_ROWS_PER_BLOCK`` rows a block: a lane takes its rows in order; a
    # long row (``csr_row_long``) is left to the whole block after, so a block without one pays
    # one reduction.
    blk, lane = wp.tid()
    first, rows = block_chunk(fixed_mask.shape[0], blk, INTERIOR_ROWS_PER_BLOCK)
    if rows <= 0:
        return
    found = wp.int32(0)
    for r in range(lane, rows, wp.block_dim()):
        i = first + r
        if i == 0:
            out_ranks[0] = wp.vec2i(0, 0)
        if fixed_mask[i]:
            out_ranks[i + 1] = wp.vec2i(0, 0)
        elif csr_row_long(offsets, i):
            found = 1
        else:
            out_ranks[i + 1] = wp.vec2i(1, interior_kept(offsets, columns, fixed_mask, i))
    if block_sum(found) == 0:
        return
    for r in range(rows):
        i = first + r
        if not fixed_mask[i] and csr_row_long(offsets, i):
            kept = interior_kept_block(offsets, columns, fixed_mask, i, lane)
            if lane == 0:
                out_ranks[i + 1] = wp.vec2i(1, kept)


@wp.kernel
def interior_partition_system(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    fixed_mask: wp.array[wp.bool],
    ranks: wp.array[wp.vec2i],
    fixed_values: wp.array2d[wp.float64],
    scale: wp.float64,
    load: wp.array2d[wp.float64],
    out_free_map: wp.array[wp.int32],
    out_row_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
    out_rhs: wp.array2d[wp.float64],
) -> None:
    # Everything the extraction writes, from the scanned ``(free, kept)`` pairs: row ``i``'s free
    # rank (``free_partition``'s map, defined at pinned rows too), and for a free row its CSR
    # offset, its surviving entries -- columns renumbered by the scan, so no map is read back --
    # and its right-hand-side column (``interior_rhs_row``). ``interior_system_csr`` emits the same
    # entries from a map it is handed; the two differ only in where a column's rank comes from
    # (``emit_interior_row``'s ``rank_of``).
    #
    # Launch tiled over ``INTERIOR_ROWS_PER_BLOCK`` rows a block: a lane takes its rows in order; a
    # long row (``csr_row_long``) is left to the whole block after, so a block without one pays
    # one reduction.
    blk, lane = wp.tid()
    n = fixed_mask.shape[0]
    first, rows = block_chunk(n, blk, INTERIOR_ROWS_PER_BLOCK)
    if rows <= 0:
        return
    found = wp.int32(0)
    for r in range(lane, rows, wp.block_dim()):
        i = first + r
        rank = ranks[i][0]
        out_free_map[i] = rank
        if i == 0:
            out_row_offsets[ranks[n][0]] = ranks[n][1]
        if fixed_mask[i]:
            continue
        out_row_offsets[rank] = ranks[i][1]
        if csr_row_long(offsets, i):
            found = 1
            continue
        emit_interior_row(
            offsets, columns, values, fixed_mask, scale, i, ranks[i][1], ranks, scanned_rank,
            out_columns, out_values,
        )  # fmt: skip
        interior_rhs_row(
            offsets, columns, values, fixed_mask, fixed_values, scale, load, i, rank, out_rhs
        )
    if block_sum(found) == 0:
        return
    for r in range(rows):
        i = first + r
        if not fixed_mask[i] and csr_row_long(offsets, i):
            emit_interior_row_block(
                offsets, columns, values, fixed_mask, scale, i, ranks[i][1], ranks, scanned_rank,
                lane, out_columns, out_values,
            )  # fmt: skip
            interior_rhs_row_block(
                offsets, columns, values, fixed_mask, fixed_values, scale, load, i, ranks[i][0],
                lane, out_rhs,
            )  # fmt: skip


@wp.kernel
def masks_differ(
    first: wp.array[wp.bool],
    second: wp.array[wp.bool],
    base: wp.int32,
    out_flag: wp.array[wp.int32],
) -> None:
    # Whether a call pins the degrees of freedom a precomputed factorization was built for: the
    # reduced operator depends on the pinned *set*, so two masks are compared, not index lists.
    # A difference writes ``base + 1``, every writer the same value; a word left at or below
    # ``base`` reads as equal, so the caller reuses it above a fresh base instead of clearing it
    # (``linalg._StampedFlag``).
    i = wp.int32(wp.tid())
    if first[i] != second[i]:
        out_flag[0] = base + 1


@wp.kernel
def free_coordinates(
    fixed_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    coordinates: wp.array[wp.vec3],
    out_coordinates: wp.array[wp.vec3],
) -> None:
    # The reduced system's row positions, for its factorization's geometric ordering: degree of
    # freedom ``i`` sits at point ``i mod n_points``, so stacked components (``lscm``'s ``[u; v]``)
    # share their vertex's position with no stacked copy of the coordinates.
    i = wp.int32(wp.tid())
    ri = free_row(fixed_mask, free_map, i)
    if ri < 0:
        return
    out_coordinates[ri] = coordinates[i % coordinates.shape[0]]


@wp.kernel
def stacked_positions(
    vertices: wp.array[wp.vec3], n_scalars: wp.int32, out_positions: wp.array[wp.vec3]
) -> None:
    # The vertex of every row of a ``[vector system; scalar system x n_scalars]`` stack, for a
    # factorization's geometric ordering: the vector system's interleaved two rows (a
    # ``wp.mat22d`` operator's scalar expansion), then one row per scalar system.
    v = wp.int32(wp.tid())
    n = vertices.shape[0]
    position = vertices[v]
    out_positions[2 * v] = position
    out_positions[2 * v + 1] = position
    for k in range(n_scalars):
        out_positions[2 * n + k * n + v] = position


# Entries of a long row one block sums: its piece. A row a block put a 41 k-entry hub row's
# 820 KB of values, columns and gathers through one SM, which held a launch at 49-55 us (the
# thread-a-row step beside it: 5.5 us), and four interleaved accumulators a lane took it only to
# 37 us; pieces spread the row over SMs and a ticket folds them.
CSR_LONG_ROW_PIECE = wp.int32(1024)


@wp.func
def long_row_piece_count(offsets: wp.array[wp.int32], row: wp.int32) -> wp.int32:
    return (offsets[row + 1] - offsets[row] + CSR_LONG_ROW_PIECE - 1) // CSR_LONG_ROW_PIECE


@wp.kernel
def list_long_rows(
    offsets: wp.array[wp.int32], out_pieces: wp.array[wp.vec3i], out_count: wp.array[wp.int32]
) -> None:
    # The pieces of the rows ``csr_row_long`` names, a row's pieces in consecutive slots taken in
    # arrival order: ``(row, its first piece's slot, piece index)``. A row's sum does not depend
    # on its slots. Launch over the row count; ``out_pieces`` holds ``columns.size //
    # CSR_LONG_ROW_PIECE + columns.size // CSR_LONG_ROW_ENTRIES``, which bounds their number, so a
    # row is listed whole or (past that, never) not at all.
    row = wp.int32(wp.tid())
    if csr_row_long(offsets, row):
        n_pieces = long_row_piece_count(offsets, row)
        first = wp.atomic_add(out_count, 0, n_pieces)
        if first + n_pieces <= out_pieces.shape[0]:
            for k in range(n_pieces):
                out_pieces[first + k] = wp.vec3i(row, first, k)


@wp.func
def listed_long_pieces(pieces: wp.array[wp.vec3i], count: wp.array[wp.int32]) -> wp.int32:
    # How many of ``list_long_rows``' slots hold a piece.
    return wp.min(count[0], pieces.shape[0])


@wp.func
def long_row_piece_total(
    piece: wp.vec3i,
    x_offset: wp.int32,
    slot_offset: wp.int32,
    lane: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: Any,
    x: Any,
    partials: wp.array[wp.float64],
    tickets: wp.array[wp.int32],
) -> tuple[wp.int32, Any]:
    # A block's piece of a long row against one column of ``x`` (every lane must call it): its
    # lanes stride the piece and the block sums them, lane 0 stores the sum in its slot of
    # ``partials`` (``slot_offset`` past the column's) and takes a ticket on the row's counter.
    # The block drawing the row's last ticket folds its pieces in a fixed tree and resets the
    # counter: returns 1 and the row's sum in that block's lane 0, 0 elsewhere. A fixed order, so
    # the result repeats; it differs from the one-thread order in its last bits. Block-collective:
    # every lane of every block reaches it.
    row = piece[0]
    first = slot_offset + piece[1]
    start = offsets[row] + piece[2] * CSR_LONG_ROW_PIECE
    end = wp.min(start + CSR_LONG_ROW_PIECE, offsets[row + 1])
    partial = x.dtype(0.0)
    for k in range(start + lane, end, wp.block_dim()):
        partial += x.dtype(values[k]) * x[x_offset + columns[k]]
    total = block_sum(partial)
    n_pieces = long_row_piece_count(offsets, row)
    last = wp.int32(0)
    if lane == 0:
        partials[first + piece[2]] = wp.float64(total)
        thread_fence()
        if wp.atomic_add(tickets, first, 1) == n_pieces - 1:
            last = 1
    # Every lane of the last block folds: its lanes load the pieces at once (one lane walking them
    # waited on each load in turn, 9.5 us a launch at 41 pieces) and the block sums them in a fixed
    # tree.
    last = block_sum(last)
    if last != 0:
        thread_fence()
        folded = wp.float64(0.0)
        for k in range(lane, n_pieces, wp.block_dim()):
            folded += partials[first + k]
        total = x.dtype(block_sum(folded))
        if lane == 0:
            tickets[first] = 0
    return last, total


# Launched at its own width (``linalg._LONG_ROW_LANES``), so in a module of its own: a second
# ``block_dim`` rebuilds the whole module.
@wp.kernel(module="unique")
def csr_long_rows_matvec(
    stride: wp.int32,
    launch_blocks: wp.int32,
    pieces: wp.array[wp.vec3i],
    count: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.Float],
    u: wp.array[wp.Float],
    partials: wp.array[wp.float64],
    tickets: wp.array[wp.int32],
    out_w: wp.array[wp.Float],
) -> None:
    # ``w = A u`` at the long rows ``list_long_rows`` listed, a block a piece and column
    # (``long_row_piece_total``). Launch tiled over ``(n_columns, launch_blocks)``; the blocks
    # stride the listed pieces, so a launch with none listed returns at once (block uniform).
    c, blk, lane = wp.tid()
    base = c * stride
    slots = c * pieces.shape[0]
    for b in range(blk, listed_long_pieces(pieces, count), launch_blocks):
        piece = pieces[b]
        last, total = long_row_piece_total(
            piece, base, slots, lane, offsets, columns, values, u, partials, tickets
        )
        if last != 0:
            out_w[base + piece[0]] = total


@wp.func
def csr_row_dot(
    row: wp.int32,
    x_offset: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.Float],
    x: wp.array[wp.Float],
) -> wp.Float:
    # One CSR row against one column of ``x``: the multigrid cycle's mat-vec and power iteration,
    # the conjugate-gradient rounds and ``smoothing.diffused_scalar``, which differ only in what
    # they do with the result -- and the row bound comes from ``offsets`` alone, so none depends on
    # the matrix's ``nnz`` field being fresh.
    #
    # Generic over the storage precision, and accumulated at ``x``'s: the conjugate-gradient
    # mat-vec also runs on ``float32`` systems, whose rows ``warp.fem`` assembles a hundred entries
    # long, where a ``float64`` accumulator measured well behind ``warp.sparse.bsr_mv``'s own. The
    # values may be narrower than ``x`` -- the heat diffusions' ``float32`` copy of their operator
    # (``linalg._BatchedCg``'s ``narrow_values``) -- and are widened as they are read; at one
    # precision the cast is the identity and the arithmetic is unchanged.
    #
    # Four entries a step on CUDA (``array.row_chunk_slots``): the column, value and gathered ``x``
    # loads of a step are in flight together, where an entry a step waited on each gather before
    # the next column's load (``solve_spd`` 0.91x on dragon, ``min_quad_with_fixed`` 0.93-0.97x
    # on bunny and dragon, bit-identical). The CPU device, with no load latency to hide, keeps an
    # entry a step (chunked 1.01-1.06x there). Either sum adds in row order.
    total = x.dtype(0.0)
    end = offsets[row + 1]
    if device_is_cpu() != 0:
        for k in range(offsets[row], end):
            total += x.dtype(values[k]) * x[x_offset + columns[k]]
        return total
    for k in range(offsets[row], end, 4):
        slots = row_chunk_slots(k, end)
        x0 = x[x_offset + columns[slots[0]]]
        x1 = x[x_offset + columns[slots[1]]]
        x2 = x[x_offset + columns[slots[2]]]
        x3 = x[x_offset + columns[slots[3]]]
        v0 = x.dtype(values[slots[0]])
        v1 = x.dtype(values[slots[1]])
        v2 = x.dtype(values[slots[2]])
        v3 = x.dtype(values[slots[3]])
        total += v0 * x0
        if k + 1 < end:
            total += v1 * x1
        if k + 2 < end:
            total += v2 * x2
        if k + 3 < end:
            total += v3 * x3
    return total


@wp.func
def csr_row_diagonal(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.Float],
    i: wp.int32,
) -> tuple[wp.Float, wp.Float]:
    # Row ``i`` of a CSR operator split into its diagonal entry (0 where the row has none) and
    # ``sum_{j != i} |A_ij|``: what a Jacobi scaling and a Gershgorin disc both read off a row, so a
    # launch that wants both walks the row once.
    diagonal = values.dtype(0.0)
    off_sum = values.dtype(0.0)
    for e in range(offsets[i], offsets[i + 1]):
        if columns[e] == i:
            diagonal += values[e]
        else:
            off_sum += wp.abs(values[e])
    return diagonal, off_sum


@wp.func
def dominance_ratio(diagonal: wp.Float, off_sum: wp.Float) -> wp.Float:
    # A row's Gershgorin ratio ``sum_{j != i} |A_ij| / |A_ii|``, 0 for a zero diagonal -- see
    # ``jacobi_dominance_bound`` for why both halves of that are load-bearing.
    magnitude = wp.abs(diagonal)
    if magnitude == type(magnitude)(0.0):
        return type(magnitude)(0.0)
    return off_sum / magnitude


@wp.func
def jacobi_row(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.Float],
    i: wp.int32,
) -> tuple[wp.Float, wp.Float]:
    # Row ``i``'s Jacobi inverse diagonal (``array.inverse_or_one``, so an empty row scales by 1)
    # and its Gershgorin ratio, from one walk of the row: every kernel that scales by the Jacobi
    # diagonal or fits an interval to the discs reads them here, so the diagonal's convention is
    # written once. A caller wanting one of the two leaves the other dead, and it compiles away.
    diagonal, off_sum = csr_row_diagonal(offsets, columns, values, i)
    return inverse_or_one(diagonal), dominance_ratio(diagonal, off_sum)


@wp.func
def csr_row_diagonal_block(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.Float],
    i: wp.int32,
    lane: wp.int32,
) -> tuple[wp.Float, wp.Float]:
    # ``csr_row_diagonal`` by a whole block, its lanes striding the row and the block summing the
    # diagonal and the off-diagonal magnitudes in a fixed tree (every lane must call it; every lane
    # gets the sums).
    diagonal = values.dtype(0.0)
    off_sum = values.dtype(0.0)
    for e in range(offsets[i] + lane, offsets[i + 1], wp.block_dim()):
        if columns[e] == i:
            diagonal += values[e]
        else:
            off_sum += wp.abs(values[e])
    return block_sum(diagonal), block_sum(off_sum)


@wp.kernel
def jacobi_dominance_bound(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.Float],
    write_inverse: wp.int32,
    rows_per_block: wp.int32,
    out_inverse_diagonal: wp.array[wp.Float],
    out_bound: wp.array[wp.Float],
) -> None:
    # The maximum over the rows of a CSR operator of the Gershgorin ratio
    # ``sum_{j != i} |A_ij| / A_ii``, and with ``write_inverse`` set each row's Jacobi inverse
    # diagonal (``array.inverse_or_one``), from one walk of each row (``jacobi_row``); unset,
    # ``out_inverse_diagonal`` is never touched and may be ``None``, and with a zero-length
    # ``out_bound`` (``None``) no maximum is formed or committed. The maximum is what
    # ``linalg._offdiagonal_dominance`` reads to decide whether a system reaches a multigrid
    # hierarchy -- see ``linalg.CG_PROBE_ITERATIONS`` for the 29 systems behind that gate -- and
    # what the Jacobi-Chebyshev interval is fitted to, which also wants the scaling. The inverse
    # diagonal alone is the Jacobi conjugate gradient's scaling (``linalg._BatchedCg``), in one
    # launch where ``wps.bsr_get_diag`` followed by a ``wp.map`` of ``array.inverse_or_one`` is
    # two and an intermediate buffer; there the ratio is dead code and compiles away.
    #
    # Lanes stride the block's ``rows_per_block`` rows by ``wp.block_dim()`` (right on the CPU
    # device too, where a block is one lane): the caller picks the layout -- the bound's launch
    # spans rows over ``TILE_1D`` lanes (``reduce.spanned_blocks_1d``: a row is a walk, so on CUDA
    # a block spans as few as fill the device), the Jacobi scaling's takes
    # ``INTERIOR_ROWS_PER_BLOCK`` rows at as many lanes. Lane 0 commits the block's maximum with
    # one ``atomic_max`` into ``out_bound[0]``, which the caller seeds below any ratio. A maximum
    # is exact in any order, so the bound repeats bit for bit, and no per-row ratio is stored.
    #
    # A row whose diagonal is *absent or zero* is a free vertex no face refers to: the least-squares
    # system does not constrain it, so it contributes no row to the operator's *conditioning* and
    # ratio 0 keeps it out of the maximum. Dividing by it instead would make the reduction read
    # ``inf`` on every scan mesh, which is what a first version of this did.
    #
    # The magnitude is taken on **both** sides, which is not cosmetic: a Laplacian written in the
    # negative-semi-definite convention has a negative diagonal, and a second version of this
    # rejected every such row as "zero or negative" and reduced to a flat **0.000** -- a number
    # that reads like a well-conditioned operator and silently declines the gate. Caught on
    # ``min_quad_with_fixed`` driven with a raw ``cotmatrix``.
    #
    # A long row (``csr_row_long``, a fan's hub) is left to the whole block after the lanes' pass
    # (``jacobi_row`` with the row's sums by ``csr_row_diagonal_block``, every lane calling it), so
    # a block without one pays one reduction.
    block, lane = wp.tid()
    base, count = block_chunk(offsets.shape[0] - 1, block, rows_per_block)
    if count <= 0:
        return
    # Below any ratio (they are never negative) and finite at both precisions.
    local = values.dtype(-1.0e38)
    found = wp.int32(0)
    for k in range(lane, count, wp.block_dim()):
        i = base + k
        if csr_row_long(offsets, i):
            found = 1
            continue
        inverse, ratio = jacobi_row(offsets, columns, values, i)
        if write_inverse != 0:
            out_inverse_diagonal[i] = inverse
        local = wp.max(local, ratio)
    if block_sum(found) != 0:
        for k in range(count):
            i = base + k
            if csr_row_long(offsets, i):
                diagonal, off_sum = csr_row_diagonal_block(offsets, columns, values, i, lane)
                inverse = inverse_or_one(diagonal)
                ratio = dominance_ratio(diagonal, off_sum)
                if lane == 0:
                    if write_inverse != 0:
                        out_inverse_diagonal[i] = inverse
                    local = wp.max(local, ratio)
    if out_bound.shape[0] == 0:
        return
    bound = block_max(local)
    if lane == 0:
        wp.atomic_max(out_bound, 0, bound)


@wp.func
def refresh_pooled_entries(
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    narrow: wp.int32,
    i: wp.int32,
    start: wp.int32,
    end: wp.int32,
    step: wp.int32,
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
    out_narrowed: wp.array[wp.float32],
) -> wp.vec2d:
    # Entries ``start``, ``start + step``, ... below ``end`` of row ``i`` of a pooled
    # conjugate-gradient state's refresh (``linalg._cached_solver``): copied into the state's own
    # storage, with the ``float32`` copy the rounds read (``narrow``). Returns their share of the
    # row's diagonal and ``sum_{j != i} |A_ij|`` (``csr_row_diagonal``), for ``refresh_pooled_row``.
    sums = wp.vec2d()
    for e in range(start, end, step):
        value = values[e]
        column = columns[e]
        out_columns[e] = column
        out_values[e] = value
        if narrow != 0:
            out_narrowed[e] = wp.float32(value)
        if column == i:
            sums[0] = sums[0] + value
        else:
            sums[1] = sums[1] + wp.abs(value)
    return sums


@wp.func
def refresh_pooled_row(
    derive: wp.int32, i: wp.int32, sums: wp.vec2d, out_inverse_diagonal: wp.array[wp.float64]
) -> wp.float64:
    # Row ``i``'s refresh from its whole sums (``refresh_pooled_entries``): what the state derived
    # from its operator when it was built -- the Jacobi inverse diagonal (``derive >= 1``) -- and
    # the row's Gershgorin ratio, which the Jacobi-Chebyshev interval is refitted to
    # (``derive == 2``; ``0`` otherwise). Each is the arithmetic of the kernel that built it
    # (``jacobi_dominance_bound``), so a refreshed state holds what a
    # new one would.
    ratio = wp.float64(0.0)
    if derive != 0:
        out_inverse_diagonal[i] = inverse_or_one(sums[0])
        ratio = dominance_ratio(sums[0], sums[1])
    return ratio


@wp.kernel
def refresh_pooled_operator(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    narrow: wp.int32,
    derive: wp.int32,
    width: wp.int32,
    out_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
    out_narrowed: wp.array[wp.float32],
    out_inverse_diagonal: wp.array[wp.float64],
    out_bound: wp.array[wp.float64],
) -> None:
    # A pooled state's refresh, ``width`` rows a block (the arrays a flag leaves off may be
    # ``None``). With a non-empty ``out_bound`` (``derive == 2``) the rows' largest Gershgorin
    # ratio is committed into ``out_bound[0]``, which the caller holds at ``-inf``
    # (``chebyshev_steps`` leaves it there), so the refit needs no reduction launch of its own: the
    # ``atomic_max`` commit of ``jacobi_dominance_bound``, a maximum being exact in any order.
    # A lane refreshes its rows in order; a long row (``csr_row_long``) is left to the whole block
    # after, its lanes striding the entries and the block summing them in a fixed tree, so a block
    # without one pays one reduction. Launch tiled.
    block, lane = wp.tid()
    n = offsets.shape[0] - 1
    base, rows = block_chunk(n, block, width)
    if rows <= 0:
        return
    local = wp.float64(-1.0e308)
    found = wp.int32(0)
    for k in range(lane, rows, wp.block_dim()):
        i = base + k
        start = offsets[i]
        end = offsets[i + 1]
        out_offsets[i] = start
        if i == n - 1:
            out_offsets[n] = end
        if csr_row_long(offsets, i):
            found = 1
            continue
        sums = refresh_pooled_entries(
            columns, values, narrow, i, start, end, 1, out_columns, out_values, out_narrowed
        )
        local = wp.max(local, refresh_pooled_row(derive, i, sums, out_inverse_diagonal))
    if block_sum(found) != 0:
        for k in range(rows):
            i = base + k
            if csr_row_long(offsets, i):
                sums = refresh_pooled_entries(
                    columns, values, narrow, i, offsets[i] + lane, offsets[i + 1],
                    wp.block_dim(), out_columns, out_values, out_narrowed,
                )  # fmt: skip
                sums = block_sum(sums)
                if lane == 0:
                    local = wp.max(local, refresh_pooled_row(derive, i, sums, out_inverse_diagonal))
    if out_bound.shape[0] > 0:
        bound = block_max(local)
        if lane == 0:
            wp.atomic_max(out_bound, 0, bound)


@wp.func
def scaled_row_entries(
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    weight_sums: wp.array[wp.float64],
    scale: wp.float64,
    start: wp.int32,
    end: wp.int32,
    step: wp.int32,
    out_scaled: wp.array[wp.float64],
    out_scaled_t: wp.array[wp.float64],
) -> wp.float64:
    # ``scaled_rows_and_bound``'s walk of a row's entries ``start``, ``start + step``, ... below
    # ``end``: writes both scaled values and returns the entries' absolute sum. A lane walks a row
    # at step 1; a block's lanes walk a long one at the block width.
    total = wp.float64(0.0)
    for e in range(start, end, step):
        value = values[e]
        total += wp.abs(value)
        out_scaled[e] = value * scale
        out_scaled_t[e] = value * inverse_or_one(weight_sums[columns[e]])
    return total


@wp.kernel
def scaled_rows_and_bound(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    weight_sums: wp.array[wp.float64],
    rows_per_block: wp.int32,
    out_scaled: wp.array[wp.float64],
    out_scaled_t: wp.array[wp.float64],
    out_bound: wp.array[wp.float64],
) -> None:
    # In one walk of each row of a symmetric CSR ``L``: the values of ``D^-1 L`` (each row scaled
    # by ``array.inverse_or_one`` of ``D_i``, so a zero weight scales by 1), those of its transpose
    # ``L D^-1`` over the same pattern (each entry scaled by its column's weight: ``L_ij = L_ji``),
    # and the maximum over the rows of ``sum_j |L_ij| / D_i``, the Gershgorin radius plus centre of
    # row ``i`` of ``D^-1 L``, which bounds that operator's spectrum from above.
    # ``linalg.SquaredLaplacianPreconditioner`` fits its polynomial to that bound. With ``D`` the
    # diagonal of ``L`` it is ``1 +`` the ``jacobi_dominance_bound`` ratio; with any other positive
    # ``D`` -- ``sqrt(M)`` for the k = 2 harmonic operator ``L M^-1 L`` -- it is the bound that
    # ratio is not, and an interval fitted short of the spectrum amplifies what it should invert.
    # The block shape (``rows_per_block``), the long-row deferral to the whole block and the
    # ``atomic_max`` commit into the seeded ``out_bound[0]`` are ``jacobi_dominance_bound``'s.
    block, lane = wp.tid()
    base, count = block_chunk(offsets.shape[0] - 1, block, rows_per_block)
    if count <= 0:
        return
    local = wp.float64(-1.0e308)
    found = wp.int32(0)
    for k in range(lane, count, wp.block_dim()):
        i = base + k
        if csr_row_long(offsets, i):
            found = 1
            continue
        weight = weight_sums[i]
        total = scaled_row_entries(
            columns, values, weight_sums, inverse_or_one(weight), offsets[i], offsets[i + 1], 1,
            out_scaled, out_scaled_t,
        )  # fmt: skip
        local = wp.max(local, total / weight)
    if block_sum(found) != 0:
        for k in range(count):
            i = base + k
            if csr_row_long(offsets, i):
                weight = weight_sums[i]
                total = scaled_row_entries(
                    columns, values, weight_sums, inverse_or_one(weight), offsets[i] + lane,
                    offsets[i + 1], wp.block_dim(), out_scaled, out_scaled_t,
                )  # fmt: skip
                total = block_sum(total)
                if lane == 0:
                    local = wp.max(local, total / weight)
    bound = block_max(local)
    if lane == 0:
        wp.atomic_max(out_bound, 0, bound)


@wp.func
def residual_and_scale(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    solution: wp.array[wp.float64],
    rhs: wp.array[wp.float64],
    offset: wp.int32,
    i: wp.int32,
) -> tuple[wp.float64, wp.float64]:
    # Row ``i`` of ``b - A x`` in ``float64`` and its Oettli-Prager scale ``(|A| |x| + |b|)_i``,
    # for the column starting at ``offset``: the componentwise backward error is their ratio.
    b = rhs[offset + i]
    total = b
    scale = wp.abs(b)
    for e in range(offsets[i], offsets[i + 1]):
        term = values[e] * solution[offset + columns[e]]
        total -= term
        scale += wp.abs(term)
    return total, scale


# ``backward_error_exceeds``' verdicts, past ``0`` (verified).
BACKWARD_ERROR_FAILED = wp.int32(1)
BACKWARD_ERROR_UNCONVERGED = wp.int32(2)

# Rows a block of ``backward_error_exceeds`` holds, a row a lane on CUDA.
BACKWARD_ERROR_ROWS = 256


@wp.func
def raise_backward_error_flag(out_flag: wp.array[wp.int32], verdict: wp.int32) -> None:
    # Raise ``backward_error_exceeds``' flag to ``verdict``, the plain read first sparing the atomic
    # once it is set.
    if out_flag[0] < verdict:
        wp.atomic_max(out_flag, 0, verdict)


@wp.kernel
def backward_error_exceeds(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    solution: wp.array[wp.float64],
    rhs: wp.array[wp.float64],
    n: wp.int32,
    tolerance: wp.float64,
    residual: wp.array[wp.float64],
    threshold: wp.array[wp.float64],
    base: wp.int32,
    out_flag: wp.array[wp.int32],
) -> None:
    # The componentwise backward error of a solution (Oettli and Prager): ``|b - A x|_i`` against
    # ``(|A| |x| + |b|)_i``. Above ``tolerance`` anywhere, the solution is not the system's to
    # within its own entries' size, whatever its residual norm says. Given a conjugate-gradient
    # result's per-column ``residual`` and ``threshold`` (or ``None``), row 0 of each column also
    # flags a column that did not converge, so one four-byte read answers both questions. Both
    # tests are spelled "not within", so a NaN anywhere flags. The flag is raised to ``base`` plus
    # the worst verdict: ``BACKWARD_ERROR_FAILED`` for an entry over the bar,
    # ``BACKWARD_ERROR_UNCONVERGED`` for a column outside its threshold, which takes precedence (a
    # maximum, so the read is the same whatever order the rows land in; the plain read first
    # spares the atomic once it is set). A word left at or below ``base`` reads as verified, so the
    # caller reuses it with a higher ``base`` instead of clearing it (``linalg._StampedFlag``).
    #
    # Launch tiled over ``(blocks of BACKWARD_ERROR_ROWS rows, columns)``: a lane tests its rows in
    # order; a long row (``csr_row_long``) is left to the whole block after, its lanes striding the
    # entries and the block summing them in a fixed tree, so a block without one pays one
    # reduction.
    blk, column, lane = wp.tid()
    offset = column * n
    first, rows = block_chunk(offsets.shape[0] - 1, blk, BACKWARD_ERROR_ROWS)
    if rows <= 0:
        return
    found = wp.int32(0)
    for k in range(lane, rows, wp.block_dim()):
        i = first + k
        if i == 0 and residual.shape[0] > 0:
            if not (residual[column] <= threshold[column]):
                raise_backward_error_flag(out_flag, base + BACKWARD_ERROR_UNCONVERGED)
        if csr_row_long(offsets, i):
            found = 1
            continue
        total, scale = residual_and_scale(offsets, columns, values, solution, rhs, offset, i)
        if not (wp.abs(total) <= tolerance * scale):
            raise_backward_error_flag(out_flag, base + BACKWARD_ERROR_FAILED)
    if block_sum(found) == 0:
        return
    for k in range(rows):
        i = first + k
        if csr_row_long(offsets, i):
            sums = wp.vec2d()
            for e in range(offsets[i] + lane, offsets[i + 1], wp.block_dim()):
                term = values[e] * solution[offset + columns[e]]
                sums += wp.vec2d(term, wp.abs(term))
            sums = block_sum(sums)
            b = rhs[offset + i]
            if lane == 0 and not (wp.abs(b - sums[0]) <= tolerance * (wp.abs(b) + sums[1])):
                raise_backward_error_flag(out_flag, base + BACKWARD_ERROR_FAILED)


# --------------------------------------------------------------------------------------
# The marched settled solve (``linalg._march_settled``)
#
# A settled iterate that fails its backward-error check on an operator too large to factor: its
# far field sits below conjugate gradient's round-off, and a direct solve, which reaches every
# entry with its own precision, is refused. The march solves the same system a band at a time,
# outward from the right-hand side's support. A band is the rows not yet finished within ``hops``
# hops of the finished ones (of the support, at first), grown breadth first a hop a launch; its
# system is the operator's band-by-band block, the finished neighbours' values moved to its
# right-hand side (Dirichlet data), zero beyond it, the whole divided by the largest datum so the
# front is ``O(1)`` and the band resolves the next few tens of e-folds whatever the scale. Entries
# both resolved (above a fraction of the band's peak) and clear of the truncation (above a multiple
# of the band's outer layer, where the zero stands in for the field) are finished; the rest seed
# the next band's guess (``tentative``).
#
# Priced 2026-11-20 on the heat systems at ``heat_geodesic(method="meshlab")``'s default time,
# whose fields span ~450 e-folds (``dragon``: ``float64`` underflows at its far end; ``lucy``:
# 2e-179). A band solve's error is ~1e-15 of its peak, so an entry ``e^-14`` below it is right to
# ~1e-9 of itself, and the zero the outer layer stands on moves an entry ``e^16`` above it by
# ~1e-7. Against ``dragon``'s factored solve: 6.7e-7 worst, 1.4e-9 median, 34 bands; 18 resolved
# e-folds let the worst reach 4e-5, a band tolerance of 1e-12 1.6e-4. Each band starting from the
# last band's values (``tentative``) halved the rounds (35.6 k -> 19.4 k on ``dragon``, 83 k -> 38 k
# on ``lucy``), and rescaling the hops from the last band's span made ``lucy``'s bands span the
# 30 e-folds they are meant to (a mean-edge guess gave ~26, as its decay a hop varies): its march
# 15.6 -> 7.6 s, its distance unchanged. A heat system decays by ~0.1 e-fold a hop on ``lucy``
# (``sqrt(t)`` is ten mean edges) and ~0.7 on ``dragon``, so no fixed hop count serves both. A
# band's rounds (~1 000 on ``lucy``) are its Jacobi-scaled conditioning, 7 500 on ``dragon``'s
# first band where a sliver-free mesh gives ~20, not its width. A row finished on a neighbour's
# magnitude alone (a vector's near-zero component, a sign change) must stand ``e^4`` past the
# threshold: at the threshold itself that rule finished the ring just under it all along the
# front, those rows became the next band's data, and ``dragon``'s worst grew to 2e-5 (4 000 rows
# over 1e-6, the median 17x).
#
# A band's preconditioner, priced 2026-11-20 over every band of three marches, each band solved once
# (setup included), totals Jacobi / multigrid / ``solve_spd_columns(preconditioner="adaptive")``:
# ``lucy``'s heat 6.18 / 3.01 / 3.46 s (from ~150 k rows the V-cycle wins every band, 0.35-0.55x on
# the 1-2.7 M-row ones: 40-70 rounds against 1 100-1 800); ``dragon``'s heat 0.39 / 0.45 / 0.57 s
# (36-75 k-row bands, where the V-cycle's ~10 ms setup is most of a band and the adaptive solve
# escalates below 50 k rows to the Chebyshev polynomial); ``icosphere(9)``'s vector system 0.23 /
# 1.90 / 0.24 s (bands of ~70 Jacobi rounds, which no escalation earns back). The Jacobi-Chebyshev
# polynomial wins most small bands (0.6-0.7x) and loses the hard ones up to 2x (``dragon`` overall
# 0.38 against 0.39 s) and every large one up to 2.5x (bandwidth-bound: more mat-vecs). So a CUDA
# band from ``_MARCH_MULTIGRID_FROM`` rows takes the adaptive probe, and once one escalates the
# march's later large bands start under the V-cycle (the probes were ~0.45 s of ``lucy``'s
# 3.46 s): ``lucy``'s march 6.56 -> 3.12 s. A ``wp.mat22d`` operator's expansion keeps Jacobi: the
# smoothed aggregation does not see its 2 x 2 rotation blocks, and on ``dragon``'s vector system
# (indefinite) the V-cycle cut a band's rounds by under 2x at 10-20x their cost (2 330 against
# 2 277 rounds on one band), the march 1.03 -> 4-7 s. Against factored bands every preconditioner
# keeps rows to 1e-7 or better.
#
# A block-aware coarse space for those vector bands was priced and declined (2026-11-20). Its best
# case, every vertex rotated into a transport gauge so the expansion's blocks read ``-c I`` and the
# scalar aggregation sees two decoupled Laplacians: the gauge needs each edge's weight sign (the
# block's polar factor gives ``-R`` on a negative cotangent weight, ~10 % of ``dragon``'s edges,
# which left a residual rotation of pi on 27-30 % of a band's edges), and with the heat weights'
# signs only the holonomy seams remain (4-8 % of edges past 0.1 rad). The V-cycle then takes
# 150-470 rounds against Jacobi's 740-2 200, at ~11x a Jacobi round's cost: 47-183 ms against
# 14-59 ms a band on ``dragon`` and ``happy_buddha``, 3x on the hardest. Even scalar bands of that
# size lose to Jacobi under the V-cycle (``dragon``'s heat 0.45 against 0.39 s), the meshes whose
# bands are large enough either converge in ~70 Jacobi rounds (icospheres) or have no vector heat
# system (``lucy`` is not edge-manifold), so no march would take it.


@wp.kernel
def march_seed_support(
    rhs: wp.array[wp.float64],
    out_local: wp.array[wp.int32],
    out_band: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
) -> None:
    # The first band's first hop: the right-hand side's support, a row a thread.
    v = wp.int32(wp.tid())
    slot = append_slot_if(out_count, 0, wp.where(rhs[v] != wp.float64(0.0), 1, 0))
    if slot >= 0:
        out_local[v] = slot
        out_band[slot] = v


@wp.kernel
def march_seed_front(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    finished: wp.array[wp.int32],
    out_local: wp.array[wp.int32],
    out_band: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
) -> None:
    # A later band's first hop: every unfinished row with a finished neighbour, a row a thread.
    v = wp.int32(wp.tid())
    front = wp.int32(0)
    if finished[v] == 0:
        for k in range(offsets[v], offsets[v + 1]):
            if finished[columns[k]] != 0:
                front = wp.int32(1)
    slot = append_slot_if(out_count, 0, front)
    if slot >= 0:
        out_local[v] = slot
        out_band[slot] = v


@wp.kernel
def march_close_hop(
    count: wp.array[wp.int32], hop: wp.int32, out_bounds: wp.array[wp.int32]
) -> None:
    # The band's length once hop ``hop - 1`` is in: hop ``hop`` grows from the entries between the
    # last two bounds.
    out_bounds[hop] = count[0]


@wp.kernel
def march_expand_band(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    finished: wp.array[wp.int32],
    bounds: wp.array[wp.int32],
    hop: wp.int32,
    stride: wp.int32,
    out_local: wp.array[wp.int32],
    out_band: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
) -> None:
    # Hop ``hop`` of the band's breadth-first growth: each unfinished neighbour of the last hop's
    # entries not yet in the band joins it, claimed by a compare-and-swap so it is appended once.
    # A lane walks the hop's entries by ``stride``, the launch's width, which the device does not
    # know at launch: the hop's length is on the device only.
    i = bounds[hop - 1] + wp.int32(wp.tid())
    end = bounds[hop]
    while i < end:
        v = out_band[i]
        for k in range(offsets[v], offsets[v + 1]):
            j = columns[k]
            if finished[j] == 0 and out_local[j] == -1:
                if wp.atomic_cas(out_local, j, -1, -2) == -1:
                    slot = wp.atomic_add(out_count, 0, 1)
                    out_local[j] = slot
                    out_band[slot] = j
        i += stride


@wp.func
def raise_to(out_words: wp.array[wp.float64], index: wp.int32, value: wp.float64) -> None:
    # ``atomic_max`` onto one word every thread of a launch offers to, the plain read first sparing
    # the atomic once the word is past ``value``. A float maximum is reproducible as it stands.
    if value > out_words[index]:
        wp.atomic_max(out_words, index, value)


# ``march_band_rows``' and ``march_band_extremes``' words: the band's scale, its solution's peak
# magnitude, its outer layer's, and one where the band has an outer layer at all (a band holding
# every unfinished row it reaches has none; one whose outer layer the solve left at zero has one).
MARCH_SCALE = wp.int32(0)
MARCH_PEAK = wp.int32(1)
MARCH_OUTER = wp.int32(2)
MARCH_HAS_OUTER = wp.int32(3)
MARCH_WORDS = 4


@wp.kernel
def march_band_rows(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    band: wp.array[wp.int32],
    local: wp.array[wp.int32],
    finished: wp.array[wp.int32],
    solution: wp.array[wp.float64],
    rhs: wp.array[wp.float64],
    out_counts: wp.array[wp.int32],
    out_words: wp.array[wp.float64],
) -> None:
    # A band row's entries inside the band, into ``out_counts[i + 1]`` (scanned to the band
    # system's offsets), and the band's scale: the largest datum it reads, a right-hand side entry
    # or a finished neighbour's value.
    i = wp.int32(wp.tid())
    v = band[i]
    count = wp.int32(0)
    top = wp.abs(rhs[v])
    for k in range(offsets[v], offsets[v + 1]):
        j = columns[k]
        if local[j] >= 0:
            count += 1
        elif finished[j] != 0:
            top = wp.max(top, wp.abs(solution[j]))
    out_counts[i + 1] = count
    raise_to(out_words, MARCH_SCALE, top)


@wp.kernel
def march_band_system(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    band: wp.array[wp.int32],
    local: wp.array[wp.int32],
    finished: wp.array[wp.int32],
    solution: wp.array[wp.float64],
    rhs: wp.array[wp.float64],
    tentative: wp.array[wp.float64],
    words: wp.array[wp.float64],
    band_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
    out_rhs: wp.array[wp.float64],
    out_guess: wp.array[wp.float64],
) -> None:
    # A band row of the band system: its in-band entries renumbered, its finished neighbours'
    # terms moved to the right-hand side, the row divided by the band's scale (zero for a band
    # whose data are all zero, whose solution is then zero), and its guess the last band's value
    # where one reached it.
    i = wp.int32(wp.tid())
    v = band[i]
    slot = band_offsets[i]
    r = rhs[v]
    for k in range(offsets[v], offsets[v + 1]):
        j = columns[k]
        lj = local[j]
        if lj >= 0:
            out_columns[slot] = lj
            out_values[slot] = values[k]
            slot += 1
        elif finished[j] != 0:
            r -= values[k] * solution[j]
    scale = words[MARCH_SCALE]
    inverse = wp.where(scale > wp.float64(0.0), wp.float64(1.0) / scale, wp.float64(0.0))
    out_rhs[i] = r * inverse
    out_guess[i] = tentative[v] * inverse


@wp.kernel
def march_band_extremes(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    band: wp.array[wp.int32],
    local: wp.array[wp.int32],
    finished: wp.array[wp.int32],
    x: wp.array[wp.float64],
    out_words: wp.array[wp.float64],
) -> None:
    # The band solution's peak magnitude, and its peak over the outer layer: the rows with an
    # unfinished neighbour outside the band, where the zero beyond stands in for the field.
    i = wp.int32(wp.tid())
    v = band[i]
    magnitude = wp.abs(x[i])
    raise_to(out_words, MARCH_PEAK, magnitude)
    outer = wp.int32(0)
    for k in range(offsets[v], offsets[v + 1]):
        j = columns[k]
        if local[j] < 0 and finished[j] == 0:
            outer = wp.int32(1)
    if outer != 0:
        raise_to(out_words, MARCH_OUTER, magnitude)
        raise_to(out_words, MARCH_HAS_OUTER, wp.float64(1.0))


@wp.kernel
def march_band_commit(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    band: wp.array[wp.int32],
    local: wp.array[wp.int32],
    finished: wp.array[wp.int32],
    x: wp.array[wp.float64],
    words: wp.array[wp.float64],
    threshold: wp.float64,
    dominated: wp.float64,
    out_solution: wp.array[wp.float64],
    out_tentative: wp.array[wp.float64],
    out_keep: wp.array[wp.int32],
) -> None:
    # Finish the band's rows at ``threshold`` or above (resolved, and clear of the zero beyond the
    # band), and a row far smaller than a neighbour -- in the band or finished, at the band's scale
    # -- at ``dominated`` or above: a vector component near zero beside its vertex's other one, or
    # a scalar field's sign change, is right to within the band's errors of the field around it,
    # and would otherwise wait behind the front for a band scaled to itself. ``dominated`` stands
    # well above ``threshold`` so the rule finishes no row of a smoothly decaying front a hop early:
    # a row finished at the threshold's edge is the next band's datum, and its error spreads. Every
    # row's value seeds the next band's guess.
    i = wp.int32(wp.tid())
    v = band[i]
    keep = wp.where(wp.abs(x[i]) >= threshold, 1, 0)
    if keep == 0:
        scale = words[MARCH_SCALE]
        inverse = wp.where(scale > wp.float64(0.0), wp.float64(1.0) / scale, wp.float64(0.0))
        for k in range(offsets[v], offsets[v + 1]):
            j = columns[k]
            lj = local[j]
            if lj >= 0:
                if wp.abs(x[lj]) >= dominated:
                    keep = wp.int32(1)
            elif finished[j] != 0:
                if wp.abs(out_solution[j]) * inverse >= dominated:
                    keep = wp.int32(1)
    value = x[i] * words[MARCH_SCALE]
    out_tentative[v] = value
    if keep != 0:
        out_solution[v] = value
    out_keep[i] = keep


@wp.kernel
def march_band_release(
    band: wp.array[wp.int32],
    keep: wp.array[wp.int32],
    out_local: wp.array[wp.int32],
    out_finished: wp.array[wp.int32],
) -> None:
    # Close the band: its rows leave the local numbering and its kept rows are finished.
    i = wp.int32(wp.tid())
    v = band[i]
    out_local[v] = -1
    if keep[i] != 0:
        out_finished[v] = 1


@wp.kernel
def chebyshev_steps(
    bound: wp.array[wp.float64],
    n: wp.int32,
    squared: wp.int32,
    interval: wp.float64,
    cap: wp.float64,
    out_steps: wp.array[wp.vec4d],
) -> None:
    # ``(scale, previous_scale, momentum, step)`` for each launch of a Chebyshev semi-iteration, one
    # thread, from a Gershgorin bound left on the device -- so a preconditioner is built without
    # reading its interval back, which would drain everything queued ahead of it. ``bound[0]`` is
    # ``max_i sum_j |L_ij| / D_i`` for the squared-Laplacian polynomial (``squared`` set) and the
    # largest off-diagonal ratio for the Jacobi-Chebyshev one; ``-inf`` for an empty operator.
    # Every scalar is the host arithmetic ``linalg`` documents at each preconditioner, in the same
    # order, and the steps are ``linalg._chebyshev_steps``': the degree is one more than the
    # length of ``out_steps``, and the first iterate ``source / theta`` is folded into the first
    # two steps' scales (see ``multigrid.chebyshev_step``).
    #
    # The bound is consumed: it is left at ``-inf``, the seed a pooled state's next refresh commits
    # its maximum into (``refresh_pooled_operator_bound``), so a refit clears nothing.
    maximum = bound[0]
    bound[0] = wp.float64(-wp.inf)
    relative = wp.min(interval / wp.float64(wp.max(n, 1)), cap)
    lower = wp.float64(0.0)
    upper = wp.float64(0.0)
    if squared != 0:
        upper = wp.max(maximum, wp.float64(2.0))
        lower = relative * (upper / wp.float64(2.0))
    else:
        dominance = wp.max(maximum, wp.float64(1e-3))
        lower = wp.max(relative, wp.float64(1.0) - dominance)
        upper = wp.float64(1.0) + dominance
    theta = wp.float64(0.5) * (upper + lower)
    delta = wp.float64(0.5) * (upper - lower)
    sigma = theta / delta
    rho = wp.float64(1.0) / sigma
    for index in range(out_steps.shape[0]):
        rho_next = wp.float64(1.0) / (wp.float64(2.0) * sigma - rho)
        scale = wp.float64(1.0)
        previous_scale = wp.float64(1.0)
        if index == 0:
            scale = wp.float64(1.0) / theta
            previous_scale = wp.float64(0.0)
        elif index == 1:
            previous_scale = wp.float64(1.0) / theta
        out_steps[index] = wp.vec4d(
            scale, previous_scale, rho_next * rho, wp.float64(2.0) * rho_next / delta
        )
        rho = rho_next


@wp.func
def shift_factor(
    scale: wp.float64, edge_sum_and_count: wp.array[wp.float64], from_edges: wp.int32
) -> wp.float64:
    # The factor ``s`` of a shifted system ``s A + M``: ``scale`` itself, or with ``from_edges`` set
    # ``scale`` times the default timestep ``h ** 2``, ``h`` the mean unique-edge length from
    # ``heat.upper_edge_length_sum_and_count``'s two sums (``0`` for no edges), formed on the device
    # so the host never waits for them; ``scale`` is then the sign. Unset, ``edge_sum_and_count``
    # is never read and may be ``None``. Shared by ``shifted_system_values`` and the heat systems'
    # row kernels (``kernels/heat.heat_system_rows`` / ``vector_heat_system_rows``), which form
    # ``A``'s row in the same thread instead of reading it.
    factor = scale
    if from_edges != 0:
        h = wp.float64(0.0)
        if edge_sum_and_count[1] > wp.float64(0.0):
            h = edge_sum_and_count[0] / edge_sum_and_count[1]
        factor = scale * (h * h)
    return factor


@wp.func
def shifted_scalar_entry(
    value: wp.float64, factor: wp.float64, diagonal: wp.bool, mass: wp.float64
) -> wp.float64:
    # One entry of ``factor * A + M`` for scalar blocks: the mass joins the diagonal entry.
    shifted = factor * value
    if diagonal:
        shifted = shifted + mass
    return shifted


@wp.func
def shifted_block_entry(
    value: wp.mat22d, factor: wp.float64, diagonal: wp.bool, mass: wp.float64
) -> wp.mat22d:
    # ``shifted_scalar_entry`` for ``wp.mat22d`` blocks: a vertex's two tangent unknowns share its
    # area weight, so its diagonal block gains ``mass * I``, formed here as the mass is read.
    shifted = factor * value
    if diagonal:
        shifted = shifted + wp.mat22d(mass, wp.float64(0.0), wp.float64(0.0), mass)
    return shifted


def _shifted_system_values_kernel(dtype: Any) -> Any:
    """``shifted_system_values`` for one block dtype: ``wp.float64`` or ``wp.mat22d``."""
    entry = shifted_block_entry if dtype == wp.mat22d else shifted_scalar_entry

    def shifted_system_values(
        offsets: wp.array[wp.int32],
        columns: wp.array[wp.int32],
        values: wp.array[Any],
        mass: wp.array[wp.float64],
        scale: wp.float64,
        edge_sum_and_count: wp.array[wp.float64],
        from_edges: wp.int32,
        negate: wp.int32,
        out_values: wp.array[Any],
        out_negated: wp.array[Any],
    ) -> None:
        # One row of ``scale * A + M``, written over ``A``'s own pattern -- implicit fairing's
        # ``M - lamb L`` -- where ``warp.sparse.bsr_axpy`` against a ``bsr_diag`` would merge two
        # patterns, sorting both, for a result whose pattern is ``A``'s: every vertex a face
        # references has a diagonal entry (``cotmatrix`` and ``connection_laplacian`` keep every
        # triplet), and one no face references has no mass. The heat systems ``M - t L`` and
        # ``M + t L_connection`` take the same entries from ``kernels/heat.heat_system_rows`` and
        # ``vector_heat_system_rows``, which form ``A``'s row in the same thread instead.
        # With ``negate`` set, ``-A`` rides along into ``out_negated`` in the same pass;
        # unset, ``out_negated`` is never touched and may be ``None``. Scalar ``float64`` or
        # ``wp.mat22d`` blocks; ``M`` is the scalar lumped mass at either (``shifted_block_entry``).
        # The factor is ``shift_factor``'s.
        row = wp.int32(wp.tid())
        factor = shift_factor(scale, edge_sum_and_count, from_edges)
        m = mass[row]
        for e in range(offsets[row], offsets[row + 1]):
            value = values[e]
            out_values[e] = entry(value, factor, columns[e] == row, m)
            if negate != 0:
                out_negated[e] = -value

    for name in ("values", "out_values", "out_negated"):
        shifted_system_values.__annotations__[name] = wp.array[dtype]
    return wp.kernel(shifted_system_values, name=f"shifted_system_values_{dtype.__name__}")


# Keyed by the block dtype: the scalar heat system and the vector one's ``wp.mat22d`` blocks. A
# factory rather than one generic kernel because the diagonal block is formed from the scalar mass
# differently at the two dtypes.
SHIFTED_SYSTEM_VALUES = {d: _shifted_system_values_kernel(d) for d in (wp.float64, wp.mat22d)}


# --- Block eigensolver (``linalg.eigsh``) -------------------------------------------------------
#
# A block holds one ``float64`` vector a row, ``(columns, n)``: the layout
# ``SparseCholesky.solve`` takes its columns in, so the shift-invert solve reads and writes a block
# in place. Every dense product here is a fixed-order sum with no atomic, so the iteration is
# reproducible on both devices without consulting ``ordito.config``.


@wp.kernel
def mass_weighted_diagonal(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    mass: wp.array[wp.float64],
    out_ratio: wp.array[wp.float64],
) -> None:
    # ``A_ii / m_i``, whose sum is the trace of ``M^-1 A``: ``n`` times the mean eigenvalue of the
    # pencil, which tells ``eigsh`` which side of the spectrum its shift sits on and its scale.
    row = wp.int32(wp.tid())
    diagonal, _off_sum = csr_row_diagonal(offsets, columns, values, row)
    out_ratio[row] = diagonal / mass[row]


@wp.kernel
def random_block(seed: wp.int32, out_block: wp.array2d[wp.float64]) -> None:
    # Uniform entries in ``[-0.5, 0.5)``, one stream per entry: the start block and the sign probe.
    column, row = wp.tid()
    state = wp.rand_init(seed, column * out_block.shape[1] + row)
    out_block[column, row] = wp.float64(wp.randf(state) - 0.5)


@wp.kernel
def csr_block_product(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    block: wp.array2d[wp.float64],
    rows: wp.array[wp.int32],
    out_product: wp.array2d[wp.float64],
) -> None:
    # ``A X`` for the listed vectors of a block ``X``, each into its own row: a thread an entry,
    # each row of ``A`` against one vector.
    k, row = wp.tid()
    column = rows[k]
    total = wp.float64(0.0)
    for e in range(offsets[row], offsets[row + 1]):
        total += values[e] * block[column, columns[e]]
    out_product[column, row] = total


@wp.func
def ritz_residual(
    images: wp.array2d[wp.float64],
    block: wp.array2d[wp.float64],
    mass: wp.array[wp.float64],
    ritz_value: wp.float64,
    column: wp.int32,
    row: wp.int32,
) -> wp.vec3d:
    # Entry ``row`` of ``A x``, ``M x`` and ``A x - theta M x`` for one Ritz pair, ``images``
    # holding ``A X``.
    image = images[column, row]
    weighted = mass[row] * block[column, row]
    return wp.vec3d(image, weighted, image - ritz_value * weighted)


@wp.kernel
def ritz_residual_norm_partials(
    images: wp.array2d[wp.float64],
    block: wp.array2d[wp.float64],
    mass: wp.array[wp.float64],
    ritz_values: wp.array[wp.float64],
    rows_per_chunk: wp.int32,
    out_partials: wp.array2d[wp.vec3d],
) -> None:
    # One chunk of rows' share of each Ritz pair's squared ``||A x||``, ``||M x||`` and residual
    # norm (``sum_chunks`` adds the chunks).
    chunk, column = wp.tid()
    start = chunk * rows_per_chunk
    total = wp.vec3d()
    for row in range(start, wp.min(start + rows_per_chunk, images.shape[1])):
        entry = ritz_residual(images, block, mass, ritz_values[column], column, row)
        total += wp.cw_mul(entry, entry)
    out_partials[chunk, column] = total


@wp.kernel
def ritz_residuals(
    images: wp.array2d[wp.float64],
    block: wp.array2d[wp.float64],
    mass: wp.array[wp.float64],
    ritz_values: wp.array[wp.float64],
    active: wp.array[wp.int32],
    out_residuals: wp.array2d[wp.float64],
) -> None:
    # The residuals of the listed Ritz pairs, end to end.
    k, row = wp.tid()
    column = active[k]
    out_residuals[k, row] = ritz_residual(images, block, mass, ritz_values[column], column, row)[2]


@wp.func
def block_entries(
    block: wp.array2d[wp.float64], rows: wp.array[wp.int32], tile: wp.int32, r: wp.int32
) -> wp.vec4d:
    # Entry ``r`` of the four vectors of a block that ``rows`` lists from ``4 tile``. The dense
    # products of the eigensolver go by such tiles: four vectors against four take eight loads for
    # sixteen products, where a thread a pair loads two for one.
    first = 4 * tile
    return wp.vec4d(
        block[rows[first], r],
        block[rows[first + 1], r],
        block[rows[first + 2], r],
        block[rows[first + 3], r],
    )


@wp.kernel
def pencil_gram_partials(
    basis: wp.array2d[wp.float64],
    images: wp.array2d[wp.float64],
    mass: wp.array[wp.float64],
    rows: wp.array[wp.int32],
    rows_per_chunk: wp.int32,
    out_partials: wp.array3d[wp.mat44d],
) -> None:
    # One chunk of rows' share of ``S A S^T`` and ``S M S^T`` over the vectors ``S`` that ``rows``
    # lists, ``images`` holding ``A S``: a thread a pair of tiles ``i <= j``, numbered by columns of
    # the upper triangle, the lower one its mirror.
    chunk, pair = wp.tid()
    j = wp.int32(wp.sqrt(wp.float32(2 * pair) + 0.25) - 0.5)
    if (j + 1) * (j + 2) // 2 <= pair:
        j += 1
    elif j * (j + 1) // 2 > pair:
        j -= 1
    i = pair - j * (j + 1) // 2
    start = chunk * rows_per_chunk
    stiffness = wp.mat44d()
    weight = wp.mat44d()
    for r in range(start, wp.min(start + rows_per_chunk, basis.shape[1])):
        left = block_entries(basis, rows, i, r)
        stiffness += wp.outer(left, block_entries(images, rows, j, r))
        weight += wp.outer(left, mass[r] * block_entries(basis, rows, j, r))
    out_partials[chunk, 0, pair] = stiffness
    out_partials[chunk, 1, pair] = weight


@wp.kernel
def weighted_gram_partials(
    left: wp.array2d[wp.float64],
    left_rows: wp.array[wp.int32],
    right: wp.array2d[wp.float64],
    right_rows: wp.array[wp.int32],
    mass: wp.array[wp.float64],
    rows_per_chunk: wp.int32,
    out_partials: wp.array3d[wp.mat44d],
) -> None:
    # One chunk of rows' share of ``L M R^T`` over the listed vectors, a thread a pair of tiles.
    chunk, i, j = wp.tid()
    start = chunk * rows_per_chunk
    total = wp.mat44d()
    for r in range(start, wp.min(start + rows_per_chunk, left.shape[1])):
        weighted = mass[r] * block_entries(right, right_rows, j, r)
        total += wp.outer(block_entries(left, left_rows, i, r), weighted)
    out_partials[chunk, i, j] = total


@wp.func
def basis_entries(basis: wp.array2d[wp.float64], first: wp.int32, r: wp.int32) -> wp.vec4d:
    # ``block_entries`` of the four consecutive rows from ``first``.
    return wp.vec4d(basis[first, r], basis[first + 1, r], basis[first + 2, r], basis[first + 3, r])


@wp.func
def warp_gram_sum(lanes: wp.int32, gram: wp.mat44d) -> wp.mat44d:
    # The sum of a tile over the ``lanes`` threads of a warp (``reduce.warp_group_sum_float``).
    total = wp.mat44d()
    for a in range(4):
        for b in range(4):
            total[a, b] = warp_group_sum_float(lanes, gram[a, b])
    return total


# Vectors the eigensolver's Krylov basis grows by a step, in tiles of four. More find a repeated
# eigenvalue's copies sooner and take a larger basis: at 4 / 8 / 12 / 16, 20 pairs of a 17.7
# k-vertex patch take a basis of 88 / 128 / 156 / 192, where the solves cost about a fixed 0.13 ms
# and 0.016 a vector.
KRYLOV_TILES = 2


@wp.kernel
def krylov_gram_partials(
    basis: wp.array2d[wp.float64],
    images: wp.array2d[wp.float64],
    mass: wp.array[wp.float64],
    first_new: wp.int32,
    lanes: wp.int32,
    rows_per_lane: wp.int32,
    out_partials: wp.array3d[wp.mat44d],
) -> None:
    # One warp's share of ``S M W^T``, and of ``S Z^T`` where ``images`` holds a ``Z``, for the new
    # rows ``W`` of ``basis`` from ``first_new`` against all of its rows ``S`` up to and with them.
    # The lanes take a run of the ``n`` columns each and the warp adds theirs up, so one thread is
    # left a few partials to sum: over a thread a run, those sums took twice the products' time.
    group, pair, lane = wp.tid()
    start = (group * lanes + lane) * rows_per_lane
    left_row = 4 * (pair // KRYLOV_TILES)
    right = 4 * (pair % KRYLOV_TILES)
    weight = wp.mat44d()
    stiffness = wp.mat44d()
    with_images = images.shape[0] > 0
    for r in range(start, wp.min(start + rows_per_lane, basis.shape[1])):
        left = basis_entries(basis, left_row, r)
        weight += wp.outer(left, mass[r] * basis_entries(basis, first_new + right, r))
        if with_images:
            stiffness += wp.outer(left, basis_entries(images, right, r))
    weight = warp_gram_sum(lanes, weight)
    if with_images:
        stiffness = warp_gram_sum(lanes, stiffness)
    if lane == 0:
        out_partials[group, 0, pair] = weight
        if with_images:
            out_partials[group, 1, pair] = stiffness


@wp.kernel
def krylov_recombine(
    coefficients: wp.array2d[wp.mat44d],
    first_new: wp.int32,
    mass: wp.array[wp.float64],
    basis: wp.array2d[wp.float64],
    out_weighted: wp.array2d[wp.float64],
) -> None:
    # The new rows ``W`` of ``basis`` from ``first_new``, in place, as ``coefficients^T S`` over all
    # rows ``S`` up to and with them: a Gram-Schmidt pass and the orthonormalization in one.
    # ``out_weighted`` takes ``M W``, the right-hand sides of the next step's solve.
    r = wp.int32(wp.tid())
    first = wp.vec4d()
    second = wp.vec4d()
    for s in range(first_new // 4 + KRYLOV_TILES):
        entries = basis_entries(basis, 4 * s, r)
        first += entries @ coefficients[s, 0]
        second += entries @ coefficients[s, 1]
    for c in range(4):
        basis[first_new + c, r] = first[c]
        basis[first_new + 4 + c, r] = second[c]
        out_weighted[c, r] = mass[r] * first[c]
        out_weighted[4 + c, r] = mass[r] * second[c]


@wp.kernel
def sum_gram_chunks(partials: wp.array3d[wp.mat44d], out_gram: wp.array2d[wp.mat44d]) -> None:
    # Sum each tile's chunk partials in chunk order: a fixed order, so the result is reproducible
    # whatever the launch's scheduling. Declined (2026-12-01): this sum in the last block of the
    # partials' launch, 1.02-1.61x on full Grams (the one block folds every entry's chunks).
    i, j = wp.tid()
    total = wp.mat44d()
    for chunk in range(partials.shape[0]):
        total += partials[chunk, i, j]
    out_gram[i, j] = total


@wp.kernel
def sum_norm_chunks(partials: wp.array2d[wp.vec3d], out_norms: wp.array[wp.vec3d]) -> None:
    # ``sum_gram_chunks`` for the residual norms.
    column = wp.int32(wp.tid())
    total = wp.vec3d()
    for chunk in range(partials.shape[0]):
        total += partials[chunk, column]
    out_norms[column] = total


@wp.func
def combined_entries(
    sources: wp.array2d[wp.float64],
    rows: wp.array[wp.int32],
    coefficients: wp.array2d[wp.mat44d],
    first: wp.int32,
    last: wp.int32,
    tile: wp.int32,
    r: wp.int32,
) -> wp.vec4d:
    # Entry ``r`` of four combinations ``sum_s coefficients[s, tile]^T sources[s]`` over the source
    # tiles ``[first, last)``.
    total = wp.vec4d()
    for s in range(first, last):
        total += block_entries(sources, rows, s, r) @ coefficients[s, tile]
    return total


@wp.func
def write_tile(
    values: wp.vec4d,
    first_row: wp.int32,
    count: wp.int32,
    tile: wp.int32,
    r: wp.int32,
    out_block: wp.array2d[wp.float64],
) -> None:
    # Four vectors' entry ``r``, those of the tile below ``count``, into the rows from
    # ``first_row``.
    for c in range(4):
        column = 4 * tile + c
        if column < count:
            out_block[first_row + column, r] = values[c]


@wp.kernel
def ritz_vectors(
    basis: wp.array2d[wp.float64],
    rows: wp.array[wp.int32],
    coefficients: wp.array2d[wp.mat44d],
    n_block_tiles: wp.int32,
    count: wp.int32,
    direction_row: wp.int32,
    out_block: wp.array2d[wp.float64],
) -> None:
    # The Ritz vectors ``coefficients^T S`` into the first ``count`` rows, and the part of each
    # outside the old block -- its first ``n_block_tiles`` source tiles -- into the rows from
    # ``direction_row``, unless that is negative.
    tile, r = wp.tid()
    direction = combined_entries(
        basis, rows, coefficients, n_block_tiles, coefficients.shape[0], tile, r
    )
    if direction_row >= 0:
        write_tile(direction, direction_row, count, tile, r, out_block)
    vector = direction + combined_entries(basis, rows, coefficients, 0, n_block_tiles, tile, r)
    write_tile(vector, 0, count, tile, r, out_block)


@wp.kernel
def subtract_block_projection(
    block_rows: wp.array[wp.int32],
    weights: wp.array2d[wp.mat44d],
    first_row: wp.int32,
    count: wp.int32,
    basis: wp.array2d[wp.float64],
) -> None:
    # ``D - (X M D^T)^T X`` in place, for the ``count`` directions ``D`` from ``first_row``: one
    # Gram-Schmidt pass against the block ``X``, its weights ``weighted_gram_partials``' sums.
    tile, r = wp.tid()
    projection = combined_entries(basis, block_rows, weights, 0, weights.shape[0], tile, r)
    for c in range(4):
        column = 4 * tile + c
        if column < count:
            basis[first_row + column, r] = basis[first_row + column, r] - projection[c]


def _register_overloads() -> None:
    """Instantiate the generic solver kernels at the precisions ``_BatchedCg`` solves in."""
    global JACOBI_DOMINANCE_BOUND, CSR_LONG_ROWS_MATVEC
    # Keyed ``(vector dtype, value dtype)`` like ``conjugate_gradient.CG_MATVEC_DOTS``.
    CSR_LONG_ROWS_MATVEC = OverloadTable(
        csr_long_rows_matvec,
        {
            (d, v): [wp.int32, wp.int32, wp.array[wp.vec3i]]
            + [wp.array[wp.int32]] * 3
            + [wp.array[v], wp.array[d], wp.array[wp.float64], wp.array[wp.int32], wp.array[d]]
            for d, v in (
                (wp.float32, wp.float32),
                (wp.float64, wp.float64),
                (wp.float64, wp.float32),
            )
        },
    )
    JACOBI_DOMINANCE_BOUND = OverloadTable(
        jacobi_dominance_bound,
        {
            d: [wp.array[wp.int32], wp.array[wp.int32], wp.array[d], wp.int32, wp.int32]
            + [wp.array[d]] * 2
            for d in (wp.float32, wp.float64)
        },
    )


def register_warp_overload(kernel: Any, scalar: Any, **arguments: Any) -> None:
    """
    Register ``kernel``'s overload with every generic argument at ``scalar``.

    For Warp's *own* generic kernels, whose modules ordito cannot give a ``_register_overloads``:
    each new dtype a launch meets adds an overload, changes the module's hash and recompiles it,
    exactly as for ordito's. Registered before the module first loads, all
    of them compile together once. A generic scalar argument becomes ``scalar``, a generic array
    an array of ``scalar`` at its own rank; ``arguments`` overrides a named argument's scalar
    (a copy between precisions). The concrete signature is derived from the kernel's own
    template, so an argument added or renamed upstream is followed rather than guessed.
    """
    concrete = {}
    for name, template in kernel.adj.arg_types.items():
        dtype = arguments.get(name, scalar)
        if template is Any:
            concrete[name] = dtype
        elif isinstance(template, array_type) and type_is_generic(template.dtype):
            concrete[name] = array_type(dtype=dtype, ndim=template.ndim)
        else:
            concrete[name] = template
    wp.overload(kernel, concrete)


def register_bsr_mv_overloads(tile_size: int) -> None:
    """
    Register the ``warp.sparse.bsr_mv`` kernels a heavy-row CG round launches, at both precisions.

    The lane-per-row kernel for scalar blocks and the block-per-row one at ``tile_size``. Warp
    builds each from a cached factory, so the arguments are spelled as ``bsr_mv`` spells them
    (``block_cols=`` as a keyword, the tile positionally) to reach the kernel it launches.
    """
    for scalar in (wp.float32, wp.float64):
        register_warp_overload(make_bsr_mv_kernel(block_cols=1), scalar)
        register_warp_overload(make_bsr_mv_tiled_kernel(tile_size), scalar)


JACOBI_DOMINANCE_BOUND: OverloadTable
CSR_LONG_ROWS_MATVEC: OverloadTable
_register_overloads()


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (TILE_1D,))


_declare_block_dims()
