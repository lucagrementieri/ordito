"""
Kernels for ``ordito/cholesky.py``: a multifrontal sparse Cholesky and its triangular solves.

**Numeric factorization.** The fronts are dense ``float64`` matrices, one per supernode of the
nested-dissection tree, stored row-major in one arena and factored level by level from the leaves:
``scatter_entries`` writes the operator's lower entries into their fronts, ``factor_panel_tiled``,
``panel_rows_inverse`` and ``update_panel_entries`` or ``update_panel_tiles`` (three launches per
``PANEL`` columns, every front of the level at once, the rows and the update spread over the
device; on the CPU device ``factor_level_panels``, one launch a level) factor each front's own
columns, and ``extend_add`` folds the Schur complement left in the front's trailing block into its
parent. Alongside the factor
each front writes its **solve block** ``[L11^-1; -L21 L11^-1]`` (column-major, leading dimension
the front's size), so the triangular solves are matrix-vector products rather than substitutions:
the *partitioned inverse* of Alvarado, Pothen and Schreiber (1993).

**Triangular solves.** Level by level as well: ``forward_gather`` forms a supernode's right-hand
side from the original one and every descendant's contribution, then ``forward_rows`` multiplies
each row of a solve block by the gathered entries, a group of lanes a row: each lane a ``CHUNK``
of the row at a time, the group summing its lanes by a fixed shuffle tree.
``backward_columns`` runs the transposed product from the root down the same way. Every sum has a
fixed order (no float atomics), so a solve is bit-reproducible on each device. On the CPU device
one thread runs every level of both sweeps (``solve_levels_serial``), a row's chunks in order.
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
    identity_entry,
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

wp.set_module_options({"enable_backward": False})

# Entries of a solve-block row (forward) or column (backward) one lane takes at a time.
CHUNK = wp.int32(8)
# The triangular solve forms each solve-block row (column) of a level by a group of lanes
# (``forward_rows``, ``backward_columns``): the next power of two at or above the level's longest
# row in ``CHUNK``s, at most this many, the lanes striding a longer row. Read on the host when the
# analysis plans its solve.
SOLVE_GROUP_LANES = 32
# Columns factored per panel launch pair in the multi-block path.
PANEL = 16
panel_vector = wp.types.vector(length=PANEL, dtype=wp.float64)

# Declined (2026-11-15): a dense factorization for small CUDA operators (up to 1 536 rows) behind
# ``sparse_cholesky`` -- 16-wide ``float64`` tiles, a launch a panel, both substitutions in one
# launch a block a row panel waiting on device flags, the sparse refinement, pins and null-space
# projection kept (the kernels ``ordito/kernels/holes.serial_dense_*`` run for the serial
# hole-patching smoothing). Its factorization beats the sparse analysis only when no coordinates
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
    block_offset: wp.array[wp.int64],
    front_size: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    blocks: wp.array[wp.float64],
    out_singular: wp.array[wp.int32],
    out_pinned: wp.array[wp.int32],
    out_dropped: wp.array[wp.int32],
) -> None:
    # Row ``i`` of ``mark_components_and_seed_blocks``.
    k = owner[i]
    local = wp.int64(i - c0[k])
    blocks[block_offset[k] + local * wp.int64(front_size[k]) + local] = wp.float64(1.0)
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
    blocks: wp.array[wp.float64],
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
    # position ``i`` in the zeroed ``blocks`` arena.
    mark_component_row(wp.int32(wp.tid()), offsets, columns, values, labels, tolerance,
                       block_offset, front_size, owner, c0, blocks, out_singular, out_pinned,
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
    component_diagonal: wp.array[wp.int64],
    out_pinned: wp.array[wp.int32],
    out_dropped: wp.array[wp.int32],
    out_fronts: wp.array[wp.float64],
    out_status: wp.array[wp.int32],
) -> None:
    # Component ``c``'s thread of ``pin_singular_components``.
    pin = singular[component_label[c]]
    out_pinned[component_last[c]] = pin
    out_dropped[perm[component_last[c]]] = pin
    if pin != 0:
        out_fronts[component_diagonal[c]] = wp.float64(1.0)
        # Some component is singular: the solves project its null space (``status[1]``).
        out_status[1] = 1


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
    pin_component(wp.int32(wp.tid()), component_label, component_last, perm, singular,
                  component_diagonal, out_pinned, out_dropped, out_fronts, out_status)  # fmt: skip


# --------------------------------------------------------------------------------------
# Numeric factorization
# --------------------------------------------------------------------------------------


@wp.func
def scatter_entry(
    e: wp.int32,
    values: wp.array[wp.float64],
    entry_source: wp.array[wp.int32],
    entry_target: wp.array[wp.int64],
    entry_row: wp.array[wp.int32],
    entry_column: wp.array[wp.int32],
    pinned: wp.array[wp.int32],
    sign: wp.float64,
    out_fronts: wp.array[wp.float64],
) -> None:
    # Entry ``e``'s thread of ``scatter_entries``.
    r = entry_row[e]
    c = entry_column[e]
    value = sign * values[entry_source[e]]
    if pinned[r] != 0 or pinned[c] != 0:
        value = wp.where(r == c, wp.float64(1.0), wp.float64(0.0))
    out_fronts[entry_target[e]] = value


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
    scatter_entry(wp.int32(wp.tid()), values, entry_source, entry_target, entry_row,
                  entry_column, pinned, sign, out_fronts)  # fmt: skip


@wp.func
def front_index(base: wp.int64, size: wp.int64, row: wp.int32, column: wp.int32) -> wp.int64:
    return base + wp.int64(row) * size + wp.int64(column)


@wp.func
def extend_add_entry(
    k: wp.int32,
    a: wp.int32,
    b: wp.int32,
    parent: wp.array[wp.int32],
    front_offset: wp.array[wp.int64],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    row_offsets: wp.array[wp.int32],
    parent_local: wp.array[wp.int32],
    fronts: wp.array[wp.float64],
) -> None:
    # Entry ``(a, b)``, ``b <= a``, of child ``k``'s lower Schur complement into its parent's
    # front (``extend_add``, ``factor_serial``).
    p = parent[k]
    size = wp.int64(front_size[k])
    psize = wp.int64(front_size[p])
    rows = row_offsets[k]
    source = front_index(front_offset[k], size, ncol[k] + a, ncol[k] + b)
    target = front_index(front_offset[p], psize, parent_local[rows + a], parent_local[rows + b])
    fronts[target] = fronts[target] + fronts[source]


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
    # two threads add into one entry.
    c, t = wp.tid()
    k = children[c]
    a, b = lower_triangle_pair(t)
    if a >= front_size[k] - ncol[k]:
        return
    extend_add_entry(k, a, b, parent, front_offset, ncol, front_size, row_offsets, parent_local,
                     fronts)  # fmt: skip


@wp.func
def factor_columns(
    base: wp.int64,
    size: wp.int32,
    rows: wp.int32,
    first: wp.int32,
    last: wp.int32,
    lane: wp.int32,
    width: wp.int32,
    fronts: wp.array[wp.float64],
    status: wp.array[wp.int32],
) -> None:
    # Right-looking Cholesky of columns ``[first, last)`` of a row-major front of ``size``,
    # through its first ``rows`` rows, updating only the columns of that panel; a pivot that is
    # not positive flags ``status`` and is replaced by one.
    m64 = wp.int64(size)
    for j in range(first, last):
        pivot = fronts[front_index(base, m64, j, j)]
        if not (pivot > wp.float64(0.0)):
            if lane == 0:
                status[0] = 1
            pivot = wp.float64(1.0)
        diagonal = wp.sqrt(pivot)
        inverse = wp.float64(1.0) / diagonal
        i = j + 1 + lane
        while i < rows:
            fronts[front_index(base, m64, i, j)] = fronts[front_index(base, m64, i, j)] * inverse
            i += width
        block_barrier()
        if lane == 0:
            fronts[front_index(base, m64, j, j)] = diagonal
        span = last - j - 1
        t = lane
        while t < (rows - j - 1) * span:
            row = j + 1 + t // span
            column = j + 1 + t % span
            if column <= row:
                target = front_index(base, m64, row, column)
                fronts[target] = (
                    fronts[target]
                    - fronts[front_index(base, m64, row, j)]
                    * fronts[front_index(base, m64, column, j)]
                )
            t += width
        block_barrier()


@wp.func
def panel_span(ncol: wp.int32, panel: wp.int32) -> tuple[wp.int32, wp.int32]:
    # Columns ``[first, last)`` of a front's panel ``panel``; empty (``last <= first``) once the
    # front's ``ncol`` columns are exhausted, which a level's narrower fronts reach first.
    first = panel * PANEL
    return first, wp.min(first + PANEL, ncol)


@wp.func
def substitute_panel(
    base: wp.int64,
    m64: wp.int64,
    first: wp.int32,
    last: wp.int32,
    start: wp.int32,
    fronts: wp.array[wp.float64],
    target: wp.array[wp.float64],
    target_base: wp.int64,
) -> None:
    # Forward substitution of ``target[target_base + j]``, ``j`` in ``[first, last)``, against the
    # factored panel's own lower triangle, in place, the solved entries held in registers. Entries
    # below ``start`` are left alone and enter the later rows as zero: a solve-block column ``c``
    # of ``L11^-1`` is zero above its diagonal. ``panel_row`` calls it for a row of the front
    # below the panel (``target`` the front itself) and for a column of the solve block.
    values = panel_vector()
    for q1 in range(PANEL):
        j = first + wp.int32(q1)
        if j < last and j >= start:
            total = target[target_base + wp.int64(j)]
            for q2 in range(PANEL):
                if wp.int32(q2) < wp.int32(q1):
                    total -= values[q2] * fronts[front_index(base, m64, j, first + wp.int32(q2))]
            values[q1] = total / fronts[front_index(base, m64, j, j)]
            target[target_base + wp.int64(j)] = values[q1]


@wp.func
def panel_row(
    k: wp.int32,
    panel: wp.int32,
    rows_below: wp.int32,
    t: wp.int32,
    front_offset: wp.array[wp.int64],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    fronts: wp.array[wp.float64],
    blocks: wp.array[wp.float64],
) -> None:
    # After front ``k``'s panel ``panel`` is factored, its entry ``t``: a row below the panel's
    # diagonal block (``L[i, panel] = A[i, panel] L_pp^-T``, forward substitution against the
    # factored block) and, past ``rows_below``, a solve-block column (the panel rows' own
    # triangle). Both are ``substitute_panel``; no entry reads another's.
    first, last = panel_span(ncol[k], panel)
    if last <= first:
        return
    size = front_size[k]
    base = front_offset[k]
    m64 = wp.int64(size)
    if t >= rows_below:
        c = t - rows_below
        if c < last:
            substitute_panel(base, m64, first, last, c, fronts, blocks,
                             block_offset[k] + wp.int64(c) * m64)  # fmt: skip
        return
    row = last + t
    if row >= size:
        return
    substitute_panel(base, m64, first, last, first, fronts, fronts, front_index(base, m64, row, 0))


# In a module of its own: its tile solves link MathDx objects from Warp's link-time cache, which
# no other kernel here needs, so the rest of the module builds at every width without them and
# a stale cache fails this launch alone (``_common.load_mathdx_kernel`` repairs it).
@wp.kernel(enable_backward=False, module="unique")
def factor_panel_tiled(
    level: wp.array[wp.int32],
    front_offset: wp.array[wp.int64],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    panel: wp.int32,
    fronts: wp.array[wp.float64],
    status: wp.array[wp.int32],
    scratch: wp.array2d[wp.float64],
    out_inverse: wp.array2d[wp.float64],
) -> None:
    # A panel's ``PANEL``-square diagonal block on CUDA, staged in ``scratch`` (a tile a
    # front of the level, padded with the identity past the panel's width) and factored as one
    # shared-memory tile. Its Cholesky goes back to the front and its inverse to
    # ``out_inverse``, which ``panel_rows_inverse`` multiplies by instead of substituting, so
    # every row forms its entries independently. A pivot that is not positive flags ``status``
    # (the factorization is refused; the rest of the front is not used).
    b, lane = wp.tid()
    k = level[b]
    first, last = panel_span(ncol[k], panel)
    if last <= first:
        return
    base = front_offset[k]
    m64 = wp.int64(front_size[k])
    width = last - first
    row0 = b * PANEL
    for e in range(lane, PANEL * PANEL, wp.block_dim()):
        i = e // PANEL
        j = e % PANEL
        value = identity_entry(i, j)
        if i < width and j < width:
            # The lower triangle, mirrored: a front's strict upper one is not kept current.
            value = fronts[front_index(base, m64, first + wp.max(i, j), first + wp.min(i, j))]
        scratch[row0 + i, j] = value
    block_barrier()
    factor = wp.tile_cholesky(wp.tile_load(scratch, shape=(PANEL, PANEL), offset=(row0, 0)))
    identity = wp.tile_diag_add(
        wp.tile_zeros(shape=(PANEL, PANEL), dtype=wp.float64),
        wp.tile_ones(shape=(PANEL,), dtype=wp.float64),
    )
    wp.tile_store(out_inverse, wp.tile_lower_solve(factor, identity), offset=(row0, 0))
    wp.tile_store(scratch, factor, offset=(row0, 0))
    block_barrier()
    for e in range(lane, PANEL * PANEL, wp.block_dim()):
        i = e // PANEL
        j = e % PANEL
        if i < width and j <= i:
            entry = scratch[row0 + i, j]
            if i == j and not (entry > wp.float64(0.0)):
                status[0] = 1
            fronts[front_index(base, m64, first + i, first + j)] = entry


@wp.kernel
def panel_rows_inverse(
    level: wp.array[wp.int32],
    front_offset: wp.array[wp.int64],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    panel: wp.int32,
    rows_below: wp.int32,
    inverse: wp.array[wp.float64],
    fronts: wp.array[wp.float64],
    blocks: wp.array[wp.float64],
) -> None:
    # ``panel_row`` after ``factor_panel_tiled``: a row below the panel is ``A[i, panel]
    # L_pp^-T`` and a solve-block column's panel rows ``L_pp^-1 x``, both products with the
    # panel's inverse (its upper triangle zero). One lane an entry, ``PANEL`` rows a block of
    # ``PANEL * PANEL`` lanes (launched over ``(front, row group)``): every lane reads its row
    # and forms its dot, the block synchronizes, then each writes its entry back in place -- a
    # row's entries are read by all its lanes before any is overwritten.
    b, g, lane = wp.tid()
    k = level[b]
    first, last = panel_span(ncol[k], panel)
    if last <= first:
        return
    width = last - first
    size = front_size[k]
    base = front_offset[k]
    m64 = wp.int64(size)
    q1 = lane % PANEL
    t = g * PANEL + lane // PANEL
    target = blocks
    target_base = wp.int64(0)
    valid = q1 < width
    if t >= rows_below:
        c = t - rows_below
        valid = valid and c < last
        target_base = block_offset[k] + wp.int64(wp.min(c, last - 1)) * m64
    else:
        row = last + t
        valid = valid and row < size
        target = fronts
        target_base = front_index(base, m64, wp.min(row, size - 1), 0)
    total = wp.float64(0.0)
    if valid:
        tile_row = b * PANEL * PANEL + q1 * PANEL
        for q2 in range(PANEL):
            if wp.int32(q2) <= q1:
                total += inverse[tile_row + q2] * target[target_base + wp.int64(first + q2)]
    block_barrier()
    if valid:
        target[target_base + wp.int64(first + q1)] = total


@wp.func
def panel_front_product(
    base: wp.int64,
    m64: wp.int64,
    first: wp.int32,
    last: wp.int32,
    row: wp.int32,
    column: wp.int32,
    fronts: wp.array[wp.float64],
) -> wp.float64:
    # The panel's rank-sixteen product at a front's trailing entry ``(row, column)``: the two
    # rows' dot over the panel's columns ``[first, last)``.
    row_base = front_index(base, m64, row, first)
    column_base = front_index(base, m64, column, first)
    total = wp.float64(0.0)
    for q1 in range(PANEL):
        # Widened from a variable, never from ``q1`` itself: a cast of the unrolled constant to
        # another type rewrites its variable in place, so the bound test above would read it
        # unset (see ``kernels/algorithms/poisson_octree.cell_segments``).
        q = wp.int32(q1)
        if first + q < last:
            total += fronts[row_base + wp.int64(q)] * fronts[column_base + wp.int64(q)]
    return total


@wp.func
def panel_block_product(
    base: wp.int64,
    m64: wp.int64,
    block: wp.int64,
    first: wp.int32,
    last: wp.int32,
    row: wp.int32,
    column: wp.int32,
    fronts: wp.array[wp.float64],
    blocks: wp.array[wp.float64],
) -> wp.float64:
    # The panel's product at a solve-block entry ``(row, column)`` below it: the front's row
    # against the solve-block column's panel rows.
    row_base = front_index(base, m64, row, first)
    column_base = block + wp.int64(column) * m64 + wp.int64(first)
    total = wp.float64(0.0)
    for q2 in range(PANEL):
        # Widened from a variable, as in ``panel_front_product``.
        q = wp.int32(q2)
        if first + q < last:
            total += fronts[row_base + wp.int64(q)] * blocks[column_base + wp.int64(q)]
    return total


@wp.kernel
def update_panel_entries(
    level: wp.array[wp.int32],
    front_offset: wp.array[wp.int64],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    panel: wp.int32,
    fronts: wp.array[wp.float64],
    blocks: wp.array[wp.float64],
) -> None:
    # The rank-sixteen update after ``factor_panel_tiled``: one thread per updated entry, of the
    # front's trailing lower triangle and of the solve block's rows below the panel. No entry
    # reads what another writes: each reads only the panel's columns. ``update_panel_tiles``
    # forms the same entries a tile a thread, for a launch wide enough to fill the device with
    # tiles; this form keeps narrow launches (small fronts, the root's last panels) spread.
    b, t = wp.tid()
    k = level[b]
    first, last = panel_span(ncol[k], panel)
    if last <= first:
        return
    base = front_offset[k]
    size = front_size[k]
    m64 = wp.int64(size)
    span = size - last
    if t < span * span:
        row = last + t // span
        column = last + t % span
        if column <= row:
            target = front_index(base, m64, row, column)
            fronts[target] = fronts[target] - panel_front_product(
                base, m64, first, last, row, column, fronts
            )
        return
    t2 = t - span * span
    if t2 < span * last:
        block = block_offset[k]
        row = last + t2 % span
        column = t2 // span
        target = block + wp.int64(column) * m64 + wp.int64(row)
        blocks[target] = blocks[target] - panel_block_product(
            base, m64, block, first, last, row, column, fronts, blocks
        )


# Rows and columns of the update one ``update_panel_tiles`` thread forms: a ``UPDATE_TILE``-square
# tile, its sixteen sums held in registers.
UPDATE_TILE = 4
# ``update_panel_tiles`` takes a panel's update when the level's widest front updates at least
# ``UPDATE_TILES_MIN_FRONT`` tiles and the launch holds at least ``UPDATE_TILES_MIN_THREADS``;
# ``update_panel_entries`` takes the rest. A tile thread issues sixteen times the ``float64``
# multiply-adds of an entry's, and ``float64`` issue is per SM, so a narrow launch of tiles waits
# on few SMs: ``UPDATE_TILES_BLOCK_DIM`` lanes a block spread them over the most (a narrow
# launch's tiles 1.8-2.0x a thread an entry's time at 32 lanes, 3.6-3.9x at 256; wide launches
# best at 32 too). A level of many small fronts (the leaves, launched at their widest) stays a
# thread an entry. Fitted on every update launch timed both ways, icospheres of 4-7 subdivisions,
# scalar and 2 x 2 expanded (2026-11-09). Declined: a 2 x 2 tile form chosen between the two
# (the update 0.95x against 0.98x at 41 k rows, about 1 % of the factor, for a third kernel).
UPDATE_TILES_MIN_FRONT = 512
UPDATE_TILES_MIN_THREADS = 32768
UPDATE_TILES_BLOCK_DIM = 32


@wp.func
def update_tiles(span: wp.int32, last: wp.int32) -> wp.int32:
    # ``update_panel_tiles``' threads for a front with ``span`` rows below a panel ending at column
    # ``last``: the tiles of the trailing lower triangle, then the solve block's rows below the
    # panel by its ``last`` columns (``schedule_work`` sizes a level's launch with it).
    rows = (span + UPDATE_TILE - 1) // UPDATE_TILE
    return rows * (rows + 1) // 2 + rows * ((last + UPDATE_TILE - 1) // UPDATE_TILE)


@wp.func
def panel_tile_product(
    a_source: wp.array[wp.float64],
    a_start: wp.int64,
    a_count: wp.int32,
    b_source: wp.array[wp.float64],
    b_start: wp.int64,
    b_count: wp.int32,
    stride: wp.int64,
    width: wp.int32,
) -> wp.mat44d:
    # Entry ``(i, j)``: the dot over a panel's ``width`` columns of vector ``i`` of ``a_source``
    # (at ``a_start + i * stride``) and vector ``j`` of ``b_source``, each summed in column order
    # (``panel_front_product``'s and ``panel_block_product``'s sums, four by four). A vector past
    # ``a_count`` (``b_count``) reads the last one instead, so every load issues unconditionally;
    # its entries are not to be written. A full-width panel takes its own unguarded loop, whose
    # loads the compiler hoists (the guarded one cost the update 1.06-1.3x on wide launches).
    a0 = a_start
    a1 = a_start + stride * wp.int64(wp.min(1, a_count - 1))
    a2 = a_start + stride * wp.int64(wp.min(2, a_count - 1))
    a3 = a_start + stride * wp.int64(wp.min(3, a_count - 1))
    b0 = b_start
    b1 = b_start + stride * wp.int64(wp.min(1, b_count - 1))
    b2 = b_start + stride * wp.int64(wp.min(2, b_count - 1))
    b3 = b_start + stride * wp.int64(wp.min(3, b_count - 1))
    total = wp.mat44d()
    if width == PANEL:
        for q1 in range(PANEL):
            q = wp.int64(q1)
            a = wp.vec4d(a_source[a0 + q], a_source[a1 + q], a_source[a2 + q], a_source[a3 + q])
            b = wp.vec4d(b_source[b0 + q], b_source[b1 + q], b_source[b2 + q], b_source[b3 + q])
            for i in range(4):
                for j in range(4):
                    total[i, j] = total[i, j] + a[i] * b[j]
        return total
    for q1 in range(PANEL):
        q = wp.int64(q1)
        if wp.int32(q1) < width:
            a = wp.vec4d(a_source[a0 + q], a_source[a1 + q], a_source[a2 + q], a_source[a3 + q])
            b = wp.vec4d(b_source[b0 + q], b_source[b1 + q], b_source[b2 + q], b_source[b3 + q])
            for i in range(4):
                for j in range(4):
                    total[i, j] = total[i, j] + a[i] * b[j]
    return total


# A module of its own: launched at ``UPDATE_TILES_BLOCK_DIM`` lanes, and a second ``block_dim``
# rebuilds the whole module.
@wp.kernel(enable_backward=False, module="unique")
def update_panel_tiles(
    level: wp.array[wp.int32],
    front_offset: wp.array[wp.int64],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    panel: wp.int32,
    fronts: wp.array[wp.float64],
    blocks: wp.array[wp.float64],
) -> None:
    # ``update_panel_entries``' update, one thread per ``UPDATE_TILE``-square tile of the front's
    # trailing lower triangle (tiles above it are not launched; a diagonal tile skips its upper
    # entries) and of the solve block's rows below the panel: four times the multiply-adds a
    # load, which pays once the launch fills the device with tiles. Every entry subtracts the
    # sum ``update_panel_entries`` subtracts, summed in the same order, so the two are
    # interchangeable launch by launch.
    b, t = wp.tid()
    k = level[b]
    first, last = panel_span(ncol[k], panel)
    if last <= first:
        return
    base = front_offset[k]
    size = front_size[k]
    m64 = wp.int64(size)
    span = size - last
    width = last - first
    rows = (span + UPDATE_TILE - 1) // UPDATE_TILE
    triangle = rows * (rows + 1) // 2
    if t < triangle:
        tile_row, tile_column = lower_triangle_pair(t)
        row = last + tile_row * UPDATE_TILE
        column = last + tile_column * UPDATE_TILE
        total = panel_tile_product(fronts, front_index(base, m64, row, first), size - row,
                                   fronts, front_index(base, m64, column, first), size - column,
                                   m64, width)  # fmt: skip
        for i in range(UPDATE_TILE):
            for j in range(UPDATE_TILE):
                r = row + i
                c = column + j
                if r < size and c <= r:
                    target = front_index(base, m64, r, c)
                    fronts[target] = fronts[target] - total[i, j]
        return
    t2 = t - triangle
    if t2 < rows * ((last + UPDATE_TILE - 1) // UPDATE_TILE):
        block = block_offset[k]
        row = last + (t2 % rows) * UPDATE_TILE
        column = (t2 // rows) * UPDATE_TILE
        total = panel_tile_product(fronts, front_index(base, m64, row, first), size - row,
                                   blocks, block + wp.int64(column) * m64 + wp.int64(first),
                                   last - column, m64, width)  # fmt: skip
        for i in range(UPDATE_TILE):
            for j in range(UPDATE_TILE):
                r = row + i
                c = column + j
                if r < size and c < last:
                    target = block + wp.int64(c) * m64 + wp.int64(r)
                    blocks[target] = blocks[target] - total[i, j]


@wp.func
def factor_front_panels(
    k: wp.int32,
    n_panels: wp.int32,
    rows_below: wp.int32,
    lane: wp.int32,
    front_offset: wp.array[wp.int64],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    out_fronts: wp.array[wp.float64],
    out_blocks: wp.array[wp.float64],
    out_status: wp.array[wp.int32],
) -> None:
    # Front ``k``'s every panel, in turn (``factor_level_panels``' block, ``factor_serial``).
    size = front_size[k]
    base = front_offset[k]
    block = block_offset[k]
    m64 = wp.int64(size)
    for p in range(n_panels):
        panel = wp.int32(p)
        first, last = panel_span(ncol[k], panel)
        if last > first:
            factor_columns(base, size, last, first, last, lane, wp.block_dim(), out_fronts,
                           out_status)  # fmt: skip
            for t in range(rows_below + last):
                panel_row(k, panel, rows_below, t, front_offset, ncol, front_size, block_offset,
                          out_fronts, out_blocks)  # fmt: skip
            for row in range(last, size):
                for column in range(last, row + 1):
                    target = front_index(base, m64, row, column)
                    out_fronts[target] = out_fronts[target] - panel_front_product(
                        base, m64, first, last, row, column, out_fronts
                    )
            for column in range(last):
                for row in range(last, size):
                    target = block + wp.int64(column) * m64 + wp.int64(row)
                    out_blocks[target] = out_blocks[target] - panel_block_product(
                        base, m64, block, first, last, row, column, out_fronts, out_blocks
                    )


@wp.kernel
def factor_level_panels(
    level: wp.array[wp.int32],
    front_offset: wp.array[wp.int64],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    block_offset: wp.array[wp.int64],
    n_panels: wp.int32,
    rows_below: wp.int32,
    out_fronts: wp.array[wp.float64],
    out_blocks: wp.array[wp.float64],
    out_status: wp.array[wp.int32],
) -> None:
    # A level's every panel on the CPU device, one block (of one lane there) a front: each panel's
    # diagonal block (``factor_columns``), its rows (``panel_row``) and its update (the products
    # ``update_panel_entries`` subtracts, over the trailing lower triangle alone) in turn. A front's
    # entries of one step neither read nor write another front's, nor read what another entry of
    # the step writes, so walking them in turn is the CUDA path's step launches
    # (``factor_panel_tiled``, ``panel_rows_inverse``, ``update_panel_*``) at one launch a level.
    # ``out_fronts`` and ``out_blocks`` are factored in place.
    b, lane = wp.tid()
    factor_front_panels(level[b], n_panels, rows_below, lane, front_offset, ncol, front_size,
                        block_offset, out_fronts, out_blocks, out_status)  # fmt: skip


@wp.kernel
def factor_serial(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    labels: wp.array[wp.int32],
    tolerance: wp.float64,
    owner: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    component_label: wp.array[wp.int32],
    component_last: wp.array[wp.int32],
    perm: wp.array[wp.int32],
    component_diagonal: wp.array[wp.int64],
    entry_source: wp.array[wp.int32],
    entry_target: wp.array[wp.int64],
    entry_row: wp.array[wp.int32],
    entry_column: wp.array[wp.int32],
    sign: wp.float64,
    level_nodes: wp.array[wp.int32],
    schedule: wp.array[wp.int32],
    n_levels: wp.int32,
    members: wp.array[wp.int32],
    parent: wp.array[wp.int32],
    front_offset: wp.array[wp.int64],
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
    # The CPU device's whole numeric factorization, one one-lane block: the arenas cleared and the
    # flags seeded (the memsets), ``mark_components_and_seed_blocks``' rows,
    # ``pin_singular_components``' components and ``scatter_entries``' entries, then each level's
    # ``factor_level_panels`` blocks and its extend-add groups (``extend_add``) in turn.
    # The levels and groups are ``schedule``'s (``schedule_levels``, ``schedule_work``): a level's
    # row holds its first front in ``level_nodes``, its front count, its panels and the most rows
    # below a first panel, and a group's its level and the ``[start, end)`` of its children in
    # ``members``, the groups in level order (their keys lead with it). That device runs
    # a launch's blocks one after another, and every launch of the sequence reads only what
    # earlier ones wrote, so this is the sequence's factor to the bit. Within a group no two
    # children add into one entry, so its entries' order is free.
    out_status[0] = 0
    out_status[1] = 0
    for i in range(out_singular.shape[0]):
        out_singular[i] = 1
    for k in range(out_blocks.shape[0]):
        out_blocks[k] = wp.float64(0.0)
    for i in range(out_singular.shape[0]):
        mark_component_row(i, offsets, columns, values, labels, tolerance, block_offset,
                           front_size, owner, c0, out_blocks, out_singular, out_pinned,
                           out_dropped)  # fmt: skip
    for k in range(out_fronts.shape[0]):
        out_fronts[k] = wp.float64(0.0)
    for c in range(component_label.shape[0]):
        pin_component(c, component_label, component_last, perm, out_singular,
                      component_diagonal, out_pinned, out_dropped, out_fronts,
                      out_status)  # fmt: skip
    for e in range(entry_source.shape[0]):
        scatter_entry(e, values, entry_source, entry_target, entry_row, entry_column,
                      out_pinned, sign, out_fronts)  # fmt: skip
    groups = (
        SCHEDULE_HEADER
        + (n_levels + 1) * LEVEL_FIELDS
        + PANEL_WORK_FIELDS * schedule[SCHEDULE_PANELS]
    )
    n_groups = schedule[SCHEDULE_GROUPS]
    g = wp.int32(0)
    for h in range(n_levels):
        row = SCHEDULE_HEADER + h * LEVEL_FIELDS
        start = schedule[row]
        for f in range(schedule[row + 1]):
            factor_front_panels(level_nodes[start + f], schedule[row + 2],
                                wp.max(schedule[row + 3], 1), 0, front_offset, ncol, front_size,
                                block_offset, out_fronts, out_blocks, out_status)  # fmt: skip
        while g < n_groups:
            if schedule[groups + 4 * g] != h:
                break
            for c in range(schedule[groups + 4 * g + 1], schedule[groups + 4 * g + 2]):
                k = members[c]
                nrow = front_size[k] - ncol[k]
                for a in range(nrow):
                    for b in range(a + 1):
                        extend_add_entry(k, a, b, parent, front_offset, ncol, front_size,
                                         row_offsets, parent_local, out_fronts)  # fmt: skip
            g += 1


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
def forward_row_local(
    target: wp.int32, first: wp.int32, width: wp.int32, row_offset: wp.int32
) -> wp.int32:
    # A solve-block row's index in its block, from the target ``forward_row_entry`` wrote: a
    # column's forward entry ``first + r``, or a lower row's contribution ``-1 - pair`` with
    # ``pair = row_offset + r - width``.
    return wp.where(target >= 0, target - first, width + (-1 - target) - row_offset)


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


@wp.func
def store_forward_row(
    value: wp.float64,
    target: wp.int32,
    n: wp.int32,
    n_pairs: wp.int32,
    column: wp.int32,
    out_forward: wp.array[wp.float64],
    out_pair_values: wp.array[wp.float64],
) -> None:
    # A solve-block row's sum: a diagonal-block row is the forward solution's entry; a lower row
    # is a contribution to an ancestor (``-1 - pair``).
    if target >= 0:
        out_forward[column * n + target] = value
    else:
        out_pair_values[wp.int64(column) * wp.int64(n_pairs) + wp.int64(-1 - target)] = value


@wp.func
def backward_chunk(
    blocks: wp.array[wp.float64],
    block: wp.int64,
    first: wp.int32,
    ncol: wp.int32,
    size: wp.int32,
    start: wp.int32,
    row_start: wp.int32,
    rows: wp.array[wp.int32],
    forward: wp.array[wp.float64],
    solution: wp.array[wp.float64],
    offset: wp.int32,
) -> wp.float64:
    # ``CHUNK`` entries from ``first`` of one solve-block column, transposed, against its
    # supernode's forward entries and its ancestors' finished solution entries, in four
    # independent accumulators.
    acc = wp.vec4d()
    for kk in range(CHUNK):
        k = first + wp.int32(kk)
        if k < ncol:
            acc[wp.int32(kk) % 4] += blocks[block + wp.int64(k)] * forward[offset + start + k]
        elif k < size:
            acc[wp.int32(kk) % 4] += (
                blocks[block + wp.int64(k)] * solution[offset + rows[row_start + k - ncol]]
            )
    return (acc[0] + acc[1]) + (acc[2] + acc[3])


@wp.func
def store_backward_entry(
    value: wp.float64,
    i: wp.int32,
    pinned: wp.array[wp.int32],
    perm: wp.array[wp.int32],
    refined: wp.array[wp.float64],
    n: wp.int32,
    column: wp.int32,
    out_correction: wp.array[wp.float64],
) -> None:
    # Entry ``i`` of the correction (in elimination order, which the next level's backward tasks
    # read), also added to the refined solution at its operator row: every row is finished by
    # exactly one level, so this is the whole correction's scatter.
    if pinned[i] != 0:
        value = wp.float64(0.0)
    out_correction[column * n + i] = value
    target = column * n + perm[i]
    refined[target] = refined[target] + value


# The forward sweep's gather a level at a time: one level's rows (``[start, start + count)`` of
# the level-major maps), the per-entry body above.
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
    # padding lane, which only takes part in the sum. One lane (the CPU's serial solve) sums the
    # chunks in order.
    k = row_node[t]
    size = front_size[k]
    width = ncol[k]
    first = c0[k]
    target = row_target[t]
    row = forward_row_local(target, first, width, row_offsets[k])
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
        store_forward_row(value, target, n, n_pairs, column, out_forward, out_pair_values)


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
    value = wp.float64(0.0)
    for c in range(row_first[t] + lane, row_count[t] * live, lanes):
        value += backward_chunk(
            blocks, block, c * CHUNK, width, size, first, row_offsets[k], rows, forward,
            out_correction, column * n,
        )  # fmt: skip
    value = warp_group_sum_float(lanes, value)
    if live == 1 and lane == 0:
        store_backward_entry(value, i, pinned, perm, refined, n, column, out_correction)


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


# A level row's solve-map offsets in ``analysis_schedule`` (fields 5 to 8: forward tasks, forward
# rows, backward tasks, then the level-major rows both sweeps gather and finish): the level's
# entries of each are ``[offset, next level's offset)``. The solve reads the rows; the task fields
# count a partial-product layout it no longer stores.
LEVEL_FORWARD_ROWS = 6
LEVEL_ROWS = 8


@wp.func
def level_range(schedule: wp.array[wp.int32], level: wp.int32, field: wp.int32) -> wp.vec2i:
    # ``[start, stop)`` of one solve map's entries at ``level``, from the schedule's level rows.
    row = SCHEDULE_HEADER + level * LEVEL_FIELDS + field
    return wp.vec2i(schedule[row], schedule[row + LEVEL_FIELDS])


# The CPU device's triangular solve, one thread: the CPU runs a launch's threads one after
# another, so a level's launches buy it nothing. Every level of both sweeps runs here in the
# launches' order, each row through the same body, as a group of one lane (2026-11-20, against
# the launches then: solves 0.72x ``sphere_small``, 0.76x ``saddle_small``, 0.89x
# ``saddle_graded``, 0.91x ``hemisphere``). Declined on CUDA, as one block over the levels from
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
def solve_levels_serial(
    schedule: wp.array[wp.int32],
    n_levels: wp.int32,
    n_columns: wp.int32,
    rhs: wp.array[wp.float64],
    perm: wp.array[wp.int32],
    pinned: wp.array[wp.int32],
    level_rows: wp.array[wp.int32],
    contribution_offsets: wp.array[wp.int32],
    contribution_pair: wp.array[wp.int32],
    r_count: wp.array[wp.int32],
    r_target: wp.array[wp.int32],
    r_node: wp.array[wp.int32],
    c_first: wp.array[wp.int32],
    c_count: wp.array[wp.int32],
    c_node: wp.array[wp.int32],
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
    correction: wp.array[wp.float64],
) -> None:
    # The CPU device's solve: every level of both sweeps in one thread, in the CUDA launches'
    # order, each row by one lane (its chunks summed in order).
    for h in range(n_levels):
        c = level_range(schedule, h, LEVEL_ROWS)
        r = level_range(schedule, h, LEVEL_FORWARD_ROWS)
        for t in range(c[0], c[1]):
            for column in range(n_columns):
                forward_gather_row(
                    level_rows, rhs, perm, pinned, contribution_offsets, contribution_pair,
                    pair_values, n, n_pairs, t, column, gathered,
                )  # fmt: skip
        for t in range(r[0], r[1]):
            for column in range(n_columns):
                forward_row(
                    t, column, 0, 1, 1, r_count, r_target, r_node, ncol, front_size, c0,
                    block_offset, row_offsets, blocks, gathered, n, n_pairs, forward, pair_values,
                )  # fmt: skip
    for down in range(n_levels):
        h = n_levels - 1 - down
        c = level_range(schedule, h, LEVEL_ROWS)
        for t in range(c[0], c[1]):
            for column in range(n_columns):
                backward_column(
                    t, column, 0, 1, 1, c_first, c_count, level_rows, c_node, ncol, front_size,
                    c0, block_offset, row_offsets, rows, pinned, blocks, forward, perm, refined,
                    n, correction,
                )  # fmt: skip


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
        magnitude = wp.abs(rhs[column * n + i])
        # Read first: the column's maximum only grows, so most rows skip the contended atomic.
        if magnitude > rhs_scale[column]:
            wp.atomic_max(rhs_scale, column, magnitude)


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
# ``order``, grouped by subset (a *segment*, numbered within its depth); per depth the device
# forms each segment's principal axis, sorts the segment along it, marks the pattern edges that
# cross the median and splits off the separator, while the host keeps the tree's bookkeeping
# (node ids, sizes, intervals of the elimination order), one small array per segment.

# Positions of ``order`` one ``dissection_partials`` block sums, its lanes striding them. CUDA takes
# 4096 a block: a thread summing a 256-position chunk serially left a 41 k-row depth on 160
# threads, latency-bound. The CPU's one-lane blocks keep the 256-position serial sums, so its
# orderings are the ones they always were.
DISSECTION_CHUNK_CUDA = 4096
DISSECTION_CHUNK_CPU = 256
moment_vector = wp.types.vector(length=9, dtype=wp.float64)


@wp.func
def shifted_point(
    coordinates: wp.array[wp.vec3], vertex: wp.int32, reference: wp.vec3d
) -> wp.vec3d:
    p = coordinates[vertex]
    return wp.vec3d(wp.float64(p[0]), wp.float64(p[1]), wp.float64(p[2])) - reference


@wp.func
def segment_reference(
    order: wp.array[wp.int32], coordinates: wp.array[wp.vec3], start: wp.int32
) -> wp.vec3d:
    # The point the segment's moments are taken about: its first vertex, so the second moments
    # carry the segment's own extent rather than its distance from the origin.
    p = coordinates[order[start]]
    return wp.vec3d(wp.float64(p[0]), wp.float64(p[1]), wp.float64(p[2]))


@wp.func
def sorted_segment(keys: wp.array[wp.uint64], p: wp.int32) -> wp.int32:
    return wp.int32(keys[p] >> wp.uint64(32))


@wp.func
def live_count(segment_start: wp.array[wp.int32]) -> wp.int32:
    # The depth's live vertices: its segment starts end in their total, every slot past its
    # segments being an empty one.
    return segment_start[segment_start.shape[0] - 1]


# ``dissection_state`` slots: the tree's node count, and the depth being split.
DISSECTION_NODES = wp.int32(0)
DISSECTION_DEPTH = wp.int32(1)

# ``dissection_sides``' tag of a long row: negative, so no side's tag (``base + 2 s + upper``)
# equals it and the crossing pass skips it.
DISSECTION_DENSE_TAG = wp.int32(-2)


@wp.func
def dissection_task(
    segment_start: wp.array[wp.int32], tasks: wp.array[wp.int32], chunk: wp.int32, t: wp.int32
) -> tuple[wp.int32, wp.int32, wp.int32]:
    # Task ``t``'s segment and its ``[begin, end)`` positions: each segment's positions in
    # ``chunk``-sized tasks, numbered segment by segment. ``tasks`` is the second half of the
    # depth's table, scanned with the starts, so each entry carries the live count in front.
    shifted = t + live_count(segment_start)
    s = offset_owner(tasks, shifted)
    begin = segment_start[s] + chunk * (shifted - tasks[s])
    return s, begin, wp.min(begin + chunk, segment_start[s + 1])


@wp.func
def segment_axis(
    order: wp.array[wp.int32],
    coordinates: wp.array[wp.vec3],
    segment_start: wp.array[wp.int32],
    tasks: wp.array[wp.int32],
    partials: wp.array[moment_vector],
    s: wp.int32,
) -> tuple[wp.vec3d, wp.vec3d]:
    # A non-empty segment's centroid and the principal axis of its covariance (the eigenvector of
    # the largest eigenvalue), from its tasks' partial moments summed in task order.
    live = live_count(segment_start)
    m = moment_vector()
    for t in range(tasks[s], tasks[s + 1]):
        m += partials[t - live]
    count = wp.float64(segment_start[s + 1] - segment_start[s])
    mean = wp.vec3d(m[0], m[1], m[2]) / count
    covariance = wp.mat33d(
        m[3], m[4], m[5],
        m[4], m[6], m[7],
        m[5], m[7], m[8],
    ) / count - wp.outer(mean, mean)  # fmt: skip
    # The eigenvectors in ``float32`` from the ``float64`` covariance: the axis only orients the
    # split, and a ``float64`` ``eig3`` -- an iteration of square roots and divisions at a
    # sixty-fourth of the ``float32`` rate on this class of device -- was most of a depth.
    scale = wp.max(wp.max(covariance[0, 0], covariance[1, 1]), covariance[2, 2])
    reduced = wp.mat33(covariance / wp.where(scale > wp.float64(0.0), scale, wp.float64(1.0)))
    vectors, values = wp.eig3(reduced)
    best = wp.int32(0)
    for q in range(1, 3):
        if values[q] > values[best]:
            best = wp.int32(q)
    centre = segment_reference(order, coordinates, segment_start[s]) + mean
    axis = wp.vec3d(
        wp.float64(vectors[0, best]), wp.float64(vectors[1, best]), wp.float64(vectors[2, best])
    )
    return centre, axis


@wp.kernel
def dissection_partials(
    order: wp.array[wp.int32],
    coordinates: wp.array[wp.vec3],
    segment_start: wp.array[wp.int32],
    tasks: wp.array[wp.int32],
    chunk: wp.int32,
    tickets: wp.array[wp.int32],
    out_partials: wp.array[moment_vector],
    out_centre: wp.array[wp.vec3d],
    out_axis: wp.array[wp.vec3d],
) -> None:
    # One chunk of one segment, one block: the first and second moments of its points about the
    # segment's reference point, each lane summing a strided share and the block reducing them
    # (the block reduction and the segment's sum in task order are both fixed, so the axis is the
    # same on every run). Launched over a bound on the depth's task count; a block past the depth's
    # tasks returns whole.
    #
    # The block storing a segment's last partial (``take_ticket`` on the segment's slot of the
    # zeroed ``tickets``, which it clears again for the next depth) forms the segment's centre and
    # axis from them in task order (``segment_axis``), so the axes need no launch of their own. An
    # empty segment slot has no task, so its centre and axis are not written.
    t, lane = wp.tid()
    if t + live_count(segment_start) >= tasks[tasks.shape[0] - 1]:
        return
    s, begin, end = dissection_task(segment_start, tasks, chunk, t)
    reference = segment_reference(order, coordinates, segment_start[s])
    m = moment_vector()
    p = begin + lane
    while p < end:
        d = shifted_point(coordinates, order[p], reference)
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
        centre, axis = segment_axis(order, coordinates, segment_start, tasks, out_partials, s)
        out_centre[s] = centre
        out_axis[s] = axis


@wp.kernel
def dissection_keys(
    order: wp.array[wp.int32],
    order_segment: wp.array[wp.int32],
    coordinates: wp.array[wp.vec3],
    centre: wp.array[wp.vec3d],
    axis: wp.array[wp.vec3d],
    segment_start: wp.array[wp.int32],
    out_keys: wp.array[wp.uint64],
    out_vertices: wp.array[wp.int32],
) -> None:
    # The sort key of a live vertex: its segment, then its projection on the segment's axis. A
    # position past the depth's live vertices takes a key above every segment's
    # (``segment_start``'s slot count), so the sort over the whole buffer leaves it last.
    p = wp.int32(wp.tid())
    if p >= live_count(segment_start):
        out_keys[p] = (wp.uint64(segment_start.shape[0]) << wp.uint64(32)) | wp.uint64(0xFFFFFFFF)
        out_vertices[p] = 0
        return
    s = order_segment[p]
    v = order[p]
    projection = wp.dot(shifted_point(coordinates, v, centre[s]), axis[s])
    bits = ordered_float_bits(wp.float32(projection))
    out_keys[p] = (wp.uint64(s) << wp.uint64(32)) | wp.uint64(bits)
    out_vertices[p] = v


@wp.func
def lower_half_rows(count: wp.int32) -> wp.int32:
    # The rows of a ``count``-row segment below its median: the first half of its sorted order.
    return count // 2


@wp.func
def median_side(p: wp.int32, start: wp.int32, count: wp.int32) -> wp.int32:
    # Which half of its segment (``count`` rows from ``start``) sorted position ``p`` falls in:
    # ``0`` the lower, ``1`` the upper. ``dissection_sides``, ``dissection_relabel`` and
    # ``dissection_children`` split by this one rule.
    return wp.where(p - start >= lower_half_rows(count), 1, 0)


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


@wp.kernel
def dissection_crossings(
    keys: wp.array[wp.uint64],
    vertices: wp.array[wp.int32],
    segment_start: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    tag: wp.array[wp.int32],
    state: wp.array[wp.int32],
    out_lower_mark: wp.array[wp.int32],
    out_upper_mark: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # The pattern edges from a segment's lower half to its upper half: both endpoints marked with
    # this depth's ``stamp``, and each segment's count of marked endpoints per side (an upper
    # endpoint counted by the first thread to mark it). Declined (2026-11-13): the lower count
    # pooled over a warp's peers (``reduce.peer_counted_add``) read 0.98-1.03x on sphere_med and
    # bunny; only separator vertices count, too few to contend.
    p = wp.int32(wp.tid())
    if p >= live_count(segment_start):
        return
    stamp = state[DISSECTION_DEPTH] + 1
    u = vertices[p]
    t = tag[u]
    s = sorted_segment(keys, p)
    if t < 0 or (t & 1) != 0:
        return
    crossing = wp.int32(0)
    for e in range(offsets[u], offsets[u + 1]):
        v = columns[e]
        if tag[v] == t + 1:
            crossing = 1
            if wp.atomic_max(out_upper_mark, v, stamp) < stamp:
                wp.atomic_add(out_counts, 2 * s + 1, 1)
    if crossing != 0:
        out_lower_mark[u] = stamp
        wp.atomic_add(out_counts, 2 * s, 1)


@wp.kernel
def dissection_relabel(
    keys: wp.array[wp.uint64],
    vertices: wp.array[wp.int32],
    segment_start: wp.array[wp.int32],
    separator_side: wp.array[wp.int32],
    separator_node: wp.array[wp.int32],
    child_next: wp.array[wp.int32],
    child_leaf: wp.array[wp.int32],
    lower_mark: wp.array[wp.int32],
    upper_mark: wp.array[wp.int32],
    state: wp.array[wp.int32],
    out_node: wp.array[wp.int32],
    out_keep: wp.array[wp.int32],
    out_next_segment: wp.array[wp.int32],
) -> None:
    # A sorted vertex leaves the live set as its segment's separator (the side with fewer marked
    # endpoints) or as a leaf's row, or stays, in the next depth's segment of its half. The halves
    # of a segment are consecutive in the sort and the host numbers the next segments in child
    # order, so the survivors, compacted in place, are grouped by next segment. A position past the
    # live vertices keeps nothing, so the scan over the whole buffer counts only survivors.
    p = wp.int32(wp.tid())
    if p >= live_count(segment_start):
        out_keep[p] = 0
        return
    stamp = state[DISSECTION_DEPTH] + 1
    s = sorted_segment(keys, p)
    v = vertices[p]
    start = segment_start[s]
    upper = median_side(p, start, segment_start[s + 1] - start)
    side = separator_side[s]
    separator = (side == 1 and upper == 0 and lower_mark[v] == stamp) or (
        side == 2 and upper == 1 and upper_mark[v] == stamp
    )
    keep = wp.int32(0)
    next_segment = wp.int32(-1)
    if separator:
        out_node[v] = separator_node[s]
    else:
        child = 2 * s + upper
        leaf = child_leaf[child]
        if leaf >= 0:
            out_node[v] = leaf
        else:
            keep = 1
            next_segment = child_next[child]
    out_keep[p] = keep
    out_next_segment[p] = next_segment


@wp.kernel
def seed_dissection(
    n: wp.int32,
    chunk: wp.int32,
    out_table: wp.array[wp.int32],
    out_segments: wp.array2d[wp.int32],
    out_order: wp.array[wp.int32],
    out_tag: wp.array[wp.int32],
) -> None:
    # The first depth's one segment: every row, at the start of the order, with no parent node.
    # ``out_table`` holds the depth's segment starts then its live-shifted task offsets -- the
    # inclusive scan ``dissection_bookkeeping`` leaves for every later depth -- a thread an entry.
    # A thread a row too: the order starts as the identity and no row has a median side yet.
    p = wp.int32(wp.tid())
    if p < n:
        out_order[p] = p
        out_tag[p] = -1
    slots = out_table.shape[0] // 2 - 1
    if p > 0 and p < out_table.shape[0]:
        out_table[p] = wp.where(p <= slots + 1, n, n + (n + chunk - 1) // chunk)
    if p == 0:
        out_segments[0, 0] = 0
        out_segments[1, 0] = -1
        out_segments[2, 0] = -1
        out_segments[3, 0] = -1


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
    # counts. A slot past ``live`` adds nothing.
    nodes = wp.uint32(0)
    rows_on = wp.int32(0)
    tasks_on = wp.int32(0)
    if s < live:
        side, _separator, lower, upper = dissection_children(segment_start, counts, s)
        nodes = wp.where(side != 0, wp.uint32(1), wp.uint32(0))
        for k in range(2):
            rows = wp.where(k == 0, lower, upper)
            leaf = rows > 0 and rows <= leaf_rows
            goes_on = rows > leaf_rows
            nodes += wp.where(leaf, TALLY_LEAF, wp.uint32(0))
            nodes += wp.where(goes_on, TALLY_NEXT, wp.uint32(0))
            rows_on += wp.where(goes_on, rows, 0)
            tasks_on += wp.where(goes_on, (rows + chunk - 1) // chunk, 0)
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
    # child order. ``segments`` rows are each segment's first position, parent node, that node's
    # depth and root; ``out_tree`` holds ``write_tree_node``'s. The crossing counts are cleared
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
    if side != 0:
        separator_node = base + nodes_before[0]
        count = segment_start[s + 1] - segment_start[s]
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
            tasks_through += (rows + chunk - 1) // chunk
            out_next_table[next_segment + 1] = rows_through
            out_next_table[slots + 2 + next_segment] = tasks_through
            out_next_segments[0, next_segment] = child_first
            out_next_segments[1, next_segment] = me
            out_next_segments[2, next_segment] = me_depth
            out_next_segments[3, next_segment] = me_root
        out_child_leaf[c] = leaf
        out_child_next[c] = next_segment


@wp.kernel
def dissection_bookkeeping(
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
    # filled with the totals -- the inclusive scan its readers expect -- and the node count
    # advanced. The tables are a few entries a segment, so one block walks them in less time
    # than separate flag, scan and link launches took to issue.
    _block, lane = wp.tid()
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


@wp.kernel
def dissection_compact(
    vertices: wp.array[wp.int32],
    kept_through: wp.array[wp.int32],
    next_segment: wp.array[wp.int32],
    state: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
    out_order_segment: wp.array[wp.int32],
) -> None:
    # The survivors in sorted order: ``kept_through`` is the keep flags' inclusive scan, done in
    # place, from which each position recovers its own flag. The depth closes here: it advances.
    p = wp.int32(wp.tid())
    if p == 0:
        state[DISSECTION_DEPTH] = state[DISSECTION_DEPTH] + 1
    q, kept = scanned_count(kept_through, p)
    if kept != 0:
        out_order[q] = vertices[p]
        out_order_segment[q] = next_segment[p]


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


@wp.kernel
def top_depth_rows(
    tree: wp.array2d[wp.int32],
    state: wp.array[wp.int32],
    width: wp.int32,
    out_rows: wp.array[wp.int32],
) -> None:
    # Each tree's rows at each depth, ``root * width + depth``: the top merge's cumulative counts.
    t = wp.int32(wp.tid())
    if t >= state[DISSECTION_NODES]:
        return
    wp.atomic_add(out_rows, tree[t, 4] * width + tree[t, 3], tree[t, 1])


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
# ``analysis_schedule`` layout: a header (``SCHEDULE_ROWS``, ``SCHEDULE_GROUPS``,
# ``SCHEDULE_PANELS``, the terms' totals from ``SCHEDULE_TERMS``), one row of ``LEVEL_FIELDS`` per
# level and a closing row, every level's panel work (``PANEL_WORK_FIELDS`` a panel), then four
# entries per extend-add group.
SCHEDULE_ROWS = wp.int32(0)
SCHEDULE_GROUPS = wp.int32(1)
SCHEDULE_PANELS = wp.int32(2)
# The supernode-order ``front_terms`` totals, each as two ``int32`` digits in base ``2^31`` (high,
# then low).
SCHEDULE_TERMS = wp.int32(3)
# Whether the analysed operator's leading diagonal sums below zero (``leading_diagonal_total``).
SCHEDULE_LEADING_NEGATIVE = wp.int32(15)
SCHEDULE_HEADER = 16
LEVEL_FIELDS = 10
# A panel's work slots: ``update_panel_entries``' entries, then ``update_panel_tiles``' tiles.
PANEL_WORK_FIELDS = 2


@wp.func
def forward_chunk_start(c: wp.Int, size: wp.Int) -> wp.Int:
    # Tasks before chunk ``c`` of a supernode's forward product: chunk ``c'`` keeps its rows from
    # ``CHUNK c'`` (the diagonal block's rows above it are zero in ``L11^-1``). Generic: the task
    # maps index in ``int32``, the totals ``solve_task_counts`` forms (its value at the chunk
    # count) in ``int64``.
    one = type(c)(1)
    half = type(c)(CHUNK) // type(c)(2)
    return c * size - half * c * (c - one)


@wp.func
def backward_chunk_start(c: wp.Int, width: wp.Int) -> wp.Int:
    # Tasks before chunk ``c`` of a supernode's backward product: chunk ``c'`` keeps the columns
    # below ``CHUNK (c' + 1)``. Generic as ``forward_chunk_start`` is.
    one = type(c)(1)
    chunk = type(c)(CHUNK)
    half = chunk // type(c)(2)
    full = width // chunk
    if c <= full:
        return half * c * (c + one)
    return half * full * (full + one) + (c - full) * width


@wp.func
def solve_task_counts(
    ncol: wp.int64, size: wp.int64
) -> tuple[wp.int64, wp.int64, wp.int64, wp.int64]:
    # A supernode's forward and backward chunk counts and task counts: a forward task is a solve
    # block row times ``CHUNK`` of its columns, a backward one ``CHUNK`` of a column's rows; a
    # chunk skips the rows (forward) or columns (backward) where ``L11^-1`` is zero. The task
    # counts are the chunk-start rules at the chunk counts, so the maps and the totals agree.
    chunk = wp.int64(CHUNK)
    f_chunks = (ncol + chunk - wp.int64(1)) // chunk
    b_chunks = (size + chunk - wp.int64(1)) // chunk
    f_count = forward_chunk_start(f_chunks, size)
    b_count = backward_chunk_start(b_chunks, ncol)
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
    # a parent (parent, then supernode; otherwise last), and its level's front count, widest
    # column count and most rows below a first panel.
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


@wp.func
def sibling_key(
    p: wp.int32,
    child_keys: wp.array[wp.uint64],
    child_values: wp.array[wp.int32],
    height: wp.array[wp.int32],
    sentinel: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_values: wp.array[wp.int32],
) -> None:
    # A child's extend-add key: its height, then its slot among its parent's children (in child
    # order), then the child -- one launch per ``(height, slot)`` group keeps two children of a
    # launch from sharing a parent.
    n_sn = child_keys.shape[0]
    key = child_keys[p]
    out_values[p] = child_values[p]
    if key == sentinel:
        out_keys[p] = sentinel
        return
    parent = key // wp.uint64(n_sn)
    slot = p - binary_search_index_left(child_keys, parent * wp.uint64(n_sn))
    child = child_values[p]
    group = wp.uint64(height[child]) * wp.uint64(n_sn + 1) + wp.uint64(slot)
    out_keys[p] = group * wp.uint64(n_sn) + wp.uint64(child)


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
    # level order. Thread ``i < n_sn`` also writes child ``i``'s extend-add key (``sibling_key``),
    # which reads none of it: the two share the supernode grid.
    i = wp.int32(wp.tid())
    if i < child_keys.shape[0]:
        sibling_key(i, child_keys, child_values, height, sentinel, out_sibling_keys, out_members)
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
    # level-major starts and its first panel's slot -- then a closing row with the totals, and
    # every panel's work seeded at one. The header also carries the scanned terms' totals, split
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
    panels = wp.int32(0)
    for h in range(n_levels + 1):
        row = SCHEDULE_HEADER + h * LEVEL_FIELDS
        out_schedule[row] = start
        for k in range(4):
            out_schedule[row + 5 + k] = level_offsets[k, start]
        out_schedule[row + 9] = panels
        if h < n_levels:
            count = level_stats[h, 0]
            level_panels = (level_stats[h, 1] + PANEL - 1) // PANEL
            out_schedule[row + 1] = count
            out_schedule[row + 2] = level_panels
            out_schedule[row + 3] = level_stats[h, 2]
            out_schedule[row + 4] = level_stats[h, 1]
            start += count
            panels += level_panels
    out_schedule[SCHEDULE_ROWS] = row_ends[row_ends.shape[0] - 1]
    out_schedule[SCHEDULE_GROUPS] = group_ends[group_ends.shape[0] - 1]
    out_schedule[SCHEDULE_PANELS] = panels
    work = SCHEDULE_HEADER + (n_levels + 1) * LEVEL_FIELDS
    for p in range(PANEL_WORK_FIELDS * panels):
        out_schedule[work + p] = 1


@wp.kernel
def schedule_work(
    level_nodes: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    height: wp.array[wp.int32],
    groups: wp.array2d[wp.int32],
    n_levels: wp.int32,
    out_schedule: wp.array[wp.int32],
) -> None:
    # Every panel's update work, as ``update_panel_entries``' entries and ``update_panel_tiles``'
    # tiles: the most of either any front of the level updates after it, a panel past a narrower
    # front's columns counting that front's last. Thread ``r`` also copies extend-add group ``r``
    # after the panel work, four entries each: both read only the header ``schedule_levels``
    # wrote and write disjoint ranges, over the same supernode-count grid, so they share one
    # launch.
    r = wp.int32(wp.tid())
    tail = SCHEDULE_HEADER + (n_levels + 1) * LEVEL_FIELDS
    if r < out_schedule[SCHEDULE_GROUPS]:
        base = tail + PANEL_WORK_FIELDS * out_schedule[SCHEDULE_PANELS] + 4 * r
        for k in range(4):
            out_schedule[base + k] = groups[r, k]
    sn = level_nodes[r]
    row = SCHEDULE_HEADER + height[sn] * LEVEL_FIELDS
    work = tail + PANEL_WORK_FIELDS * out_schedule[row + 9]
    c = ncol[sn]
    size = front_size[sn]
    for p in range(out_schedule[row + 2]):
        last = wp.min((p + 1) * PANEL, c)
        span = size - last
        slot = work + PANEL_WORK_FIELDS * p
        wp.atomic_max(out_schedule, slot, span * span + span * last)
        wp.atomic_max(out_schedule, slot + 1, update_tiles(span, last))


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


@wp.func
def forward_row_entry(
    t: wp.int32,
    level_node: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    ncol: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    row_offsets: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
    out_target: wp.array[wp.int32],
    out_node: wp.array[wp.int32],
) -> None:
    # Every solve-block row of every level, level-major: its chunk count (a diagonal-block row
    # stops at its own column's chunk: ``L11^-1`` is lower triangular), where its sum goes (a
    # column's forward entry, or ``-1 - pair`` for a lower row's contribution; ``forward_row_local``
    # recovers the row from it) and its supernode.
    j = offset_owner(offsets, t)
    k = level_node[j]
    r = t - offsets[j]
    width = ncol[k]
    out_node[t] = k
    if r >= width:
        out_count[t] = (width + CHUNK - 1) // CHUNK
        out_target[t] = -1 - (row_offsets[k] + r - width)
    else:
        out_count[t] = r // CHUNK + 1
        out_target[t] = c0[k] + r


@wp.func
def backward_row_entry(
    t: wp.int32,
    level_node: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    front_size: wp.array[wp.int32],
    c0: wp.array[wp.int32],
    out_first: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
    out_target: wp.array[wp.int32],
    out_node: wp.array[wp.int32],
) -> None:
    # Every column of every level, level-major: its backward chunks (from its own: the transposed
    # ``L11^-1`` is zero above it), its position (also the forward solve's gather rows, in the same
    # order) and its supernode.
    j = offset_owner(offsets, t)
    k = level_node[j]
    i = t - offsets[j]
    out_node[t] = k
    out_first[t] = i // CHUNK
    out_count[t] = (front_size[k] + CHUNK - 1) // CHUNK
    out_target[t] = c0[k] + i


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
    # then the backward columns (the launch's remainder). Each ``*_entry`` writes its own item.
    t = wp.int32(wp.tid())
    if t < n_rows:
        forward_row_entry(
            t, level_node, forward_row_offsets, ncol, c0, row_offsets, out_r_count, out_r_target,
            out_r_node,
        )  # fmt: skip
        return
    backward_row_entry(
        t - n_rows, level_node, backward_column_offsets, front_size, c0, out_c_first,
        out_c_count, out_c_target, out_c_node,
    )  # fmt: skip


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
    # searched components); with ``search`` set, per component the row farthest by
    # ``min(first, second)``, the lowest such row on a tie: the larger distance in the high word,
    # the complemented row in the low one. ``first`` or ``second`` may be ``out_coordinate``
    # itself: row ``v`` reads it only at ``v``, after its own store. An array a flag leaves off may
    # be ``None``.
    v = wp.int32(wp.tid())
    if store != 0:
        out_coordinate[v] = wp.float32(wp.max(distance[v], 0))
    if search == 0:
        return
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
    # ``-1`` for a component of at most ``min_size`` rows (it keeps zero coordinates). A slot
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
    declare_block_dims(update_panel_tiles, (UPDATE_TILES_BLOCK_DIM,))


_declare_block_dims()
