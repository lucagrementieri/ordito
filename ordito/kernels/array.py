from collections.abc import Callable, Mapping, Sequence
from typing import Any

import warp as wp

from ordito.constants import INT32_MAX_CONSTANT, TILE_1D, UINT64_MAX_CONSTANT

wp.set_module_options({"enable_backward": False})

# Slot table for the **device-side round loop**: one zero-initialized ``wp.array[wp.int32]`` that a
# ``dim=1`` kernel updates at the end of each round, so ``wp.capture_while`` can drive the rounds
# with no host readback. Slot 0 counts rounds -- read against a cap, which is what bounds a loop
# whose progress test could otherwise stall -- and slot 1 is the condition; the wrapper hands
# ``wp.capture_while`` the view ``state[LOOP_CONDITION_VIEW]``.
#
# The condition is written by a **plain store**, never an atomic: it is one address taking one
# value, so there is nothing to serialize even where every thread of a wide launch may write it
# (``polyline.rdp_split_spans``, ``homology.forest_link``). **It must be seeded non-zero before the
# loop starts**: ``wp.capture_while`` evaluates it *before* the first round, so a plain
# ``wp.zeros`` state runs zero rounds. Seed with ``wp.array([0, 1])`` / ``assign([0, 1])``, or from
# the kernel that resets the rest of the pass (``remesh.begin_decimation_pass``).
#
# Six loops share this, in two shapes. **Arm-at-the-front**: a round's first kernel clears the
# condition and a later one raises it, so two slots are enough -- the level-synchronous
# Ramer-Douglas-Peucker and the ear-clipping rounds in ``kernels/polyline.py``, the conjugate
# gradient's iteration test, and ``kernels/remesh.py``'s collapse rounds, which needs a third slot
# for the previous round's commit count and **appends** it so the shared two keep their numbers.
# **Publish-at-the-back**: the round raises ``LOOP_PROGRESS`` and a closing ``loop_advance`` turns
# it into the condition, which is what a loop with a *round cap* needs, since the cap is only known
# once the round index has been stepped -- ``graph.shortest_path_envelope``'s relaxation passes and
# both of ``kernels/homology.py``'s (the breadth-first level loop and the Boruvka forest rounds).
# ``kernels/algorithms/bfs.py`` deliberately shares neither: its seven slots are a frontier window
# (``start``, ``tail``) rather than a round counter, so slot 0 does not mean the same thing.
LOOP_ROUND = wp.int32(0)
LOOP_CONDITION = wp.int32(1)
LOOP_STATE_SIZE = 2
# Appended by the publish-at-the-back shape, so the shared two keep their numbers.
LOOP_PROGRESS = wp.int32(2)
LOOP_ADVANCE_STATE_SIZE = 3

# The length-1 slot views the wrappers take, as **plain** slices, which is a measured cost rather
# than tidiness: slicing a ``wp.array`` with the ``wp.int32`` constants above routes the bound
# arithmetic through Warp's Python-scope builtin dispatch, an order of magnitude dearer than the
# identical view taken with plain ints, and every round loop in the package took one or two per
# call. Both bounds have to be unwrapped -- ``__getitem__`` forms ``stop - start`` and
# ``strides * start`` itself, so one Warp-typed bound is three dispatches. Derived from the
# constants rather than written out, so the two cannot drift.
LOOP_CONDITION_VIEW = slice(int(LOOP_CONDITION), int(LOOP_CONDITION) + 1)
LOOP_ROUND_VIEW = slice(int(LOOP_ROUND), int(LOOP_ROUND) + 1)
LOOP_PROGRESS_VIEW = slice(int(LOOP_PROGRESS), int(LOOP_PROGRESS) + 1)


@wp.func
def advance_round_loop_by(
    step: wp.int32, max_rounds: wp.int32, out_state: wp.array[wp.int32]
) -> None:
    # ``advance_round_loop`` for a replayed body issuing ``step`` rounds (``loop_advance_by``).
    out_state[LOOP_ROUND] = out_state[LOOP_ROUND] + step
    keep_going = out_state[LOOP_PROGRESS] != 0 and out_state[LOOP_ROUND] < max_rounds
    out_state[LOOP_CONDITION] = wp.where(keep_going, wp.int32(1), wp.int32(0))
    out_state[LOOP_PROGRESS] = 0


@wp.func
def advance_round_loop(max_rounds: wp.int32, out_state: wp.array[wp.int32]) -> None:
    # ``loop_advance``'s body, for a CPU kernel running a whole round loop in one thread.
    advance_round_loop_by(wp.int32(1), max_rounds, out_state)


@wp.kernel
def loop_advance(max_rounds: wp.int32, out_state: wp.array[wp.int32]) -> None:
    # dim=1. Close a device-side round: step the round index, publish whether another round should
    # run, and re-arm the progress flag for the next one. Host-side bookkeeping moved onto the
    # device so the whole loop is one ``wp.capture_while`` graph with no per-round readback.
    #
    # The progress flag has to be *cleared here* rather than by the round's own first kernel,
    # because ``wp.capture_while`` reads the condition after the body -- so a round's claim and the
    # test of that claim must sit in the same body, which is what makes this the closing kernel and
    # not the opening one. Seed ``LOOP_CONDITION`` non-zero, since the condition is read before the
    # first round as well.
    #
    # ``max_rounds`` bounds a loop whose progress test is already a sound termination argument on
    # its own; it is cheap insurance, because a captured loop that fails that argument hangs the
    # device rather than returning a wrong answer.
    #
    # **This is not free.** It replaced three bespoke ``dim=1`` advance kernels and runs inside the
    # *replayed* body of every captured round loop, so its one extra compare and select over the
    # three-statement form each of those had costs a fraction of a percent of a whole call. The
    # merge was taken with that known -- three near-identical bookkeeping kernels drifting apart is
    # the more expensive failure -- but a caller adding a *hot* round loop should price this against
    # a bespoke advance first. Carrying the stepped round index in a local rather than re-reading
    # ``out_state[LOOP_ROUND]`` for the cap test was tried and measured flat, so the plainer
    # spelling stays; nvcc forwards the store.
    advance_round_loop(max_rounds, out_state)


@wp.kernel
def loop_advance_by(step: wp.int32, max_rounds: wp.int32, out_state: wp.array[wp.int32]) -> None:
    # dim=1. ``loop_advance`` closing a replayed body that issued ``step`` rounds, each reading its
    # round as ``LOOP_ROUND`` plus its place in the body. A round past the fixpoint finds nothing to
    # do, so a body of several rounds trades an idle tail of at most ``step - 1`` launches for one
    # conditional-graph iteration a round, which costs about what a launch does
    # (``kernels/homology.bfs_push_level``).
    advance_round_loop_by(step, max_rounds, out_state)


@wp.func
def sort3(a: wp.Scalar, b: wp.Scalar, c: wp.Scalar) -> tuple[wp.Scalar, wp.Scalar, wp.Scalar]:
    if a > b:
        a, b = b, a
    if b > c:
        b, c = c, b
    if a > b:
        a, b = b, a
    return a, b, c


@wp.func
def rotate_min_first(
    a: wp.Scalar, b: wp.Scalar, c: wp.Scalar
) -> tuple[wp.Scalar, wp.Scalar, wp.Scalar]:
    # The cyclic rotation of ``(a, b, c)`` that starts at its smallest entry: ``sort3``'s
    # counterpart that keeps the winding, so a triangle and its reversed twin stay distinct.
    if b < a and b < c:
        return b, c, a
    if c < a and c < b:
        return c, a, b
    return a, b, c


@wp.func
def sign_with_tolerance(value: wp.Float, tolerance: wp.Float) -> wp.int32:
    # Sign of ``value`` with a dead zone of half-width ``tolerance`` around zero, which reads 0.
    #
    # **The dead zone is an argument and not a constant on purpose, and every pipeline that uses
    # this twice must use the same one both times.** A plane cut asks the question in two places --
    # which side is each *vertex* on, and does the plane cross each *edge*'s interior -- and the two
    # answers have to agree or the classifier flags a face the edge pass does not split. Splitting
    # it into a fixed-tolerance variant for the classifiers and this one for the edge mask puts that
    # coupling beyond the reach of a reader of either.
    #
    # The classifiers pass ``TOLERANCE_MERGE_CONSTANT`` because their public entry points
    # (``slice_mesh_with_plane``, ``clip_mesh_with_field``, ``split_faces_along_field``) expose no
    # tolerance and should not grow one until a caller needs it;
    # ``split_mesh_with_plane`` documents a ``tolerance=`` and passes it through. Both spellings are
    # visible at the call site, which is the whole point.
    if value < -tolerance:
        return wp.int32(-1)
    if value > tolerance:
        return wp.int32(1)
    return wp.int32(0)


@wp.func
def wrap_index(i: wp.int32, n: wp.int32) -> wp.int32:
    # Positive modulo: ``%`` follows C++11 semantics (sign of the dividend).
    return ((i % n) + n) % n


@wp.func
def merge_window_minimum(
    lowest: wp.int32,
    offset: wp.int32,
    window_lowest: wp.int32,
    window_offset: wp.int32,
    window_start: wp.int32,
) -> tuple[wp.int32, wp.int32]:
    # The merge rule of every multi-hop pointer-jumping ranking (``graph.closed_cycle_jump``,
    # ``intersection.link_rank_round``): fold a later window, which begins ``window_start`` hops
    # into the merged one, into the running ``(lowest, offset)``. The strict ``<`` keeps the
    # *first* occurrence of the minimum, which is what makes ``offset`` the hop count to it -- a
    # ``<=`` would move every tied cycle's start to its last occurrence.
    if window_lowest < lowest:
        return window_lowest, window_start + window_offset
    return lowest, offset


@wp.func
def indexed_heap_before(dist: wp.array[wp.float32], a: wp.int32, b: wp.int32) -> wp.bool:
    """Heap order: nearer first, the earlier slot on a tie, so the search is deterministic."""
    return dist[a] < dist[b] or (dist[a] == dist[b] and a < b)


@wp.func
def indexed_heap_sift_up(
    heap: wp.array[wp.int32], position: wp.array[wp.int32], dist: wp.array[wp.float32], k: wp.int32
) -> None:
    """Move heap entry ``k`` toward the top until its parent comes first."""
    # A one-thread binary min-heap of slots keyed by ``dist[slot]``, with each slot's place in
    # ``position`` for a decrease-key: lower ``dist[slot]``, then sift ``position[slot]`` up. A
    # popped slot's ``position`` reads ``-1`` (settled). ``repair``'s tunnel search and the CPU
    # form of ``graph.shortest_path_envelope`` run their Dijkstra over it.
    slot = heap[k]
    while k > 0:
        parent = (k - 1) // 2
        above = heap[parent]
        if not indexed_heap_before(dist, slot, above):
            break
        heap[k] = above
        position[above] = k
        k = parent
    heap[k] = slot
    position[slot] = k


@wp.func
def indexed_heap_pop(
    heap: wp.array[wp.int32],
    position: wp.array[wp.int32],
    dist: wp.array[wp.float32],
    size: wp.int32,
) -> wp.int32:
    """Remove and return the top slot of a heap of ``size >= 1``, marking it settled (``-1``)."""
    top = heap[0]
    position[top] = wp.int32(-1)
    last = size - 1
    if last == 0:
        return top
    slot = heap[last]
    k = wp.int32(0)
    while True:
        child = 2 * k + 1
        if child >= last:
            break
        if child + 1 < last and indexed_heap_before(dist, heap[child + 1], heap[child]):
            child += 1
        if not indexed_heap_before(dist, heap[child], slot):
            break
        heap[k] = heap[child]
        position[heap[k]] = k
        k = child
    heap[k] = slot
    position[slot] = k
    return top


@wp.func
def loop_point(k: wp.int32, n: wp.int32) -> wp.int32:
    # Point index of entry ``k`` in ``[0, n]`` of a closed loop's ``n + 1`` entries, the last being
    # the first point again -- ``wrap_index`` for an index known to be at most ``n``, as a select
    # rather than two modulos (an integer division each). ``k + 1`` for ``k`` in ``[0, n)`` is the
    # usual caller.
    return wp.where(k < n, k, wp.int32(0))


@wp.func
def ravel_index(i: wp.int32, j: wp.int32, k: wp.int32, ny: wp.int32, nz: wp.int32) -> wp.int32:
    # Row-major flat index into an (nx, ny, nz) box, ``nx`` implicit in ``i``'s own range. Shared by
    # ``voxels.flat_cell_index`` (a box) and ``reconstruction.poisson_grid_index`` (the cube
    # specialization ``ny == nz == res``) -- one formula, two domain names for readability at each
    # call site.
    return (i * ny + j) * nz + k


@wp.func
def unravel_index(
    flat: wp.int32, ny: wp.int32, nz: wp.int32
) -> tuple[wp.int32, wp.int32, wp.int32]:
    # ``ravel_index``' inverse: the ``(i, j, k)`` of row-major flat index ``flat``.
    row = flat // nz
    return row // ny, row % ny, flat % nz


@wp.func
def ravel_cube(c: wp.vec3i, n: wp.int32) -> wp.int32:
    # ``ravel_index`` over an ``n**3`` cube lattice, the cell given as one vector.
    return ravel_index(c[0], c[1], c[2], n, n)


@wp.func
def unravel_cube(flat: wp.int32, n: wp.int32) -> wp.vec3i:
    # ``ravel_cube``'s inverse: row-major, the last axis fastest.
    i, j, k = unravel_index(flat, n, n)
    return wp.vec3i(i, j, k)


@wp.func
def cube_corner_offset(corner: wp.int32) -> wp.vec3i:
    # The 0/1 offsets of a cell's ``corner``-th corner, ``corner = 4 di + 2 dj + dk``: the order
    # three nested 0/1 loops over ``(di, dj, dk)`` visit the corners in (not marching cubes'
    # Lorensen order).
    return wp.vec3i(corner >> 2, (corner >> 1) & 1, corner & 1)


@wp.func
def atomic_min_packed_box(
    out_corners: wp.array[wp.float32], box: wp.int32, lower: wp.vec3, upper: wp.vec3
) -> None:
    # Reduce one axis-aligned box into the six ``float32`` slots at ``box``, packed
    # ``[min_x, min_y, min_z, -max_x, -max_y, -max_z]``: *negating* the upper half is what lets a
    # single ``wp.full(inf)`` seed both ends and makes every update one ``wp.atomic_min``.
    #
    # A layout convention rather than an arithmetic run, which is why it is named here in the leaf
    # library and not at any one of its writers -- ``bounds.oriented_box_extents`` (one box per
    # candidate frame), ``reduce.minmax_vec3_chunked`` (the whole cloud into box 0) and
    # ``scatter.scatter_group_bounds`` (one box per face group, which passes a single point as both
    # corners). Three writers of one packing that several readers then decode is exactly the shape
    # that goes silently wrong when one copy drifts: a transposed or un-negated half still runs and
    # still returns a plausible box. Same reason ``ravel_index`` above is shared.
    #
    # The reader is [`packed_box_sides`][ordito.kernels.bounds.packed_box_sides], which stays with
    # the module that scores boxes; a slot nothing reduced into keeps its ``+inf`` seed in both
    # halves and so decodes to a negative extent.
    base = box * wp.int32(6)
    for c in range(3):
        wp.atomic_min(out_corners, base + c, lower[c])
        wp.atomic_min(out_corners, base + 3 + c, -upper[c])


@wp.func
def scanned_count(inclusive: wp.array[wp.int32], i: wp.int32) -> tuple[wp.int32, wp.int32]:
    # Exclusive offset and own count of entry ``i``, recovered from the in-place inclusive scan of
    # the counts that overwrote them. A branch, not ``wp.where``: that evaluates both arms, and
    # ``inclusive[-1]`` is out of bounds.
    start = wp.int32(0)
    if i > 0:
        start = inclusive[i - 1]
    return start, inclusive[i] - start


@wp.kernel
def pack_padded_rows(
    rows: wp.array3d[wp.int32], inclusive_counts: wp.array[wp.int32], out_rows: wp.array2d[wp.int32]
) -> None:
    # Launched over ``(n, k)``: item ``v``'s padded row ``j`` below its count copied to packed row
    # ``start + j``, ``inclusive_counts`` the in-place inclusive scan of the counts. An item's rows
    # stay contiguous and in order. Packs ``reconstruction``'s local fans and ``points``' local
    # Delaunay stars, each built ``k`` slots a point and filling a few.
    v, j = wp.tid()
    start, count = scanned_count(inclusive_counts, v)
    if j >= count:
        return
    for c in range(rows.shape[2]):
        out_rows[start + j, c] = rows[v, j, c]


@wp.func
def row_chunk_slots(k: wp.int32, end: wp.int32) -> wp.vec4i:
    # Entries ``k`` to ``k + 3`` of a row ending at ``end``, each clamped to the row's last entry:
    # a thread walking a row four entries a step issues every load of a step (and the gathers
    # through them) together, where an entry a step waited on each in turn, and masks the slots
    # past ``end`` (``k + s < end``). The Poisson-disk elimination's neighbour walks ran 0.29-0.94x
    # this way (``kernels/sample``), eight a step no faster; a sum over the slots in order adds in
    # row order, so the result is the entry-a-step one bit for bit.
    last = end - 1
    return wp.vec4i(k, wp.min(k + 1, last), wp.min(k + 2, last), wp.min(k + 3, last))


@wp.func
def row_chunk_entries(entries: wp.array[wp.int32], k: wp.int32, end: wp.int32) -> wp.vec4i:
    # ``entries`` at the four ``row_chunk_slots`` from ``k``.
    slots = row_chunk_slots(k, end)
    return wp.vec4i(entries[slots[0]], entries[slots[1]], entries[slots[2]], entries[slots[3]])


# Four of a row's points, a row each.
mat43 = wp.types.matrix(shape=(4, 3), dtype=wp.float32)


@wp.func
def row_chunk_points(
    points: wp.array[wp.vec3], entries: wp.array[wp.int32], k: wp.int32, end: wp.int32
) -> mat43:
    # The points named by a packed row's ``row_chunk_entries`` from ``k``, whose gathers are in
    # flight together too; past ``end`` the row's last point again, for the caller to mask.
    names = row_chunk_entries(entries, k, end)
    return wp.matrix_from_rows(
        points[names[0]], points[names[1]], points[names[2]], points[names[3]]
    )


@wp.func
def table_row_entries(rows: wp.array2d[wp.int32], row: wp.int32, step: wp.int32) -> wp.vec4i:
    # Entries ``4 * step`` to ``4 * step + 3`` of row ``row`` of an index table padded with ``-1``
    # (``neighbors.query_nearest``'s), for a walk of the row in ``(rows.shape[1] + 3) // 4`` steps:
    # ``row_chunk_slots``' loads in flight together, a slot past the row's end read as ``-1``.
    k = rows.shape[1]
    first = 4 * step
    slots = row_chunk_slots(first, k)
    return wp.vec4i(
        rows[row, slots[0]],
        wp.where(first + 1 < k, rows[row, slots[1]], -1),
        wp.where(first + 2 < k, rows[row, slots[2]], -1),
        wp.where(first + 3 < k, rows[row, slots[3]], -1),
    )


@wp.func
def table_row_points(
    points: wp.array[wp.vec3], rows: wp.array2d[wp.int32], row: wp.int32, step: wp.int32
) -> tuple[wp.vec4i, mat43]:
    # ``table_row_entries`` and the points they name, whose gathers are in flight together too. An
    # entry of ``-1`` comes with a point that is not to be read.
    entries = table_row_entries(rows, row, step)
    return entries, wp.matrix_from_rows(
        points[wp.max(entries[0], 0)],
        points[wp.max(entries[1], 0)],
        points[wp.max(entries[2], 0)],
        points[wp.max(entries[3], 0)],
    )


@wp.kernel
def flag_wrapped_scan(inclusive: wp.array[wp.int32], out_flag: wp.array[wp.int32]) -> None:
    # Set ``out_flag[0]`` when an ``int32`` inclusive scan of non-negative counts wrapped. The
    # first partial sum past ``2**31 - 1`` is negative, so the scan steps down there, even where
    # the total wraps all the way round to a positive value -- which a test of the total alone
    # misses, and which sized ``energies.hessian_energy``'s buffers short on ``lucy``. A producer
    # that knows a count of its own cannot be represented writes it negative, which flags the same.
    i = wp.int32(wp.tid())
    if inclusive[i] < 0 or (i > 0 and inclusive[i] < inclusive[i - 1]):
        out_flag[0] = 1


@wp.func
def scanned_slot(offsets: wp.array[wp.int32], i: wp.int32) -> tuple[wp.int32, wp.bool]:
    # ``scanned_count``'s sibling for the *exclusive* scan that ends in its total -- the
    # total-terminated offsets of 0/1 marks: element ``i``'s compacted slot, and whether it is kept,
    # which is exactly where the scan steps. The slot is taken relative to ``offsets[0]`` because
    # the scan may be the tail of a longer one (``remesh``'s vertex marks scanned after its face
    # flags), whose leading entry is then the count of everything before it.
    slot = offsets[i]
    return slot - offsets[0], offsets[i + 1] != slot


@wp.func
def loop_owner(
    loop_id: wp.array[wp.int32], offsets: wp.array[wp.int32], slot: wp.int32
) -> wp.int32:
    # The loop owning flat slot ``slot`` of a packed array: ``loop_id[slot]`` where the caller holds
    # the per-slot table, else a search of the total-terminated ``offsets`` (``loop_id`` empty) --
    # the last loop starting at or before the slot, which skips the empty ones. ``slot + 1`` is at
    # most the total, so ``wp.lower_bound`` never clamps here (see ``binary_search_index_left``).
    if loop_id.shape[0] > 0:
        return loop_id[slot]
    return wp.lower_bound(offsets, slot + 1) - 1


@wp.func
def loop_next_slot(
    loop_id: wp.array[wp.int32], offsets: wp.array[wp.int32], slot: wp.int32
) -> wp.int32:
    # Given a flat slot in a packed array of *closed* loops, the slot of the next element around
    # **its own** loop -- so the last element of a loop wraps to that loop's first and not into the
    # next loop's. ``offsets`` is the total-terminated ``n + 1`` form.
    #
    # Named because five kernels across ``boundary`` and ``holes`` had written this arithmetic out,
    # in three spellings a duplicate scan keying on statement text cannot connect. Every one of them
    # is one edge of a rim, and getting the wrap wrong silently joins two different holes.
    ell = loop_owner(loop_id, offsets, slot)
    begin = offsets[ell]
    return begin + loop_point(slot - begin + 1, offsets[ell + 1] - begin)


@wp.func
def loop_rim_edge_vertices(
    flat_loops: wp.array[wp.int32],
    loop_id: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    slot: wp.int32,
) -> tuple[wp.int32, wp.int32]:
    # The two vertex ids of the rim edge leaving packed slot ``slot`` -- the far one found through
    # ``loop_next_slot`` above, so it wraps inside its own loop rather than into the next one's.
    # ``holes.loop_rim_metrics`` reads the ids to key the edge;
    # ``loop_rim_edge`` below reads per-vertex values at them.
    return (flat_loops[slot], flat_loops[loop_next_slot(loop_id, offsets, slot)])


@wp.func
def loop_rim_edge(
    flat_loops: wp.array[wp.int32],
    loop_id: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    values: wp.array[Any],
    slot: wp.int32,
) -> tuple[wp.int32, Any, Any]:
    # The rim edge leaving packed slot ``slot``: which loop owns it, and the two per-vertex values
    # at its ends (``loop_rim_edge_vertices``).
    #
    # The per-segment prologue of the segmented loop reductions ``boundary.loop_perimeters`` and
    # ``boundary.loop_directed_areas``, which differ only in what they fold the edge into. Generic
    # over the value dtype the way ``triangles.face_vertices`` is, so a float64 rim reduction needs
    # no second spelling.
    u, v = loop_rim_edge_vertices(flat_loops, loop_id, offsets, slot)
    return loop_owner(loop_id, offsets, slot), values[u], values[v]


@wp.func
def update_argmin(
    best_value: wp.ref[wp.float32], best_index: wp.ref[wp.int32], value: wp.float32, index: wp.int32
):
    # Running min-with-index update in place. Callers must be compiled with
    # ``enable_backward=False`` (``wp.ref`` helpers have no adjoint). Concrete ``float32``:
    # ``wp.ref[wp.Scalar]`` generics do not instantiate through Warp 1.20 (a ``WarpCodegenError`` at
    # kernel parse), so float64 sites keep a hand-written loop; the index/tag stays ``int32``.
    if value < best_value:
        best_value = value
        best_index = index  # noqa: F841 — writes through the wp.ref parameter


@wp.func
def update_argmax(
    best_value: wp.ref[wp.float32], best_index: wp.ref[wp.int32], value: wp.float32, index: wp.int32
):
    # Running max-with-index mirror of ``update_argmin`` (same ``enable_backward=False`` rule).
    if value > best_value:
        best_value = value
        best_index = index  # noqa: F841 — writes through the wp.ref parameter


@wp.func
def update_argmax_lowest_index(
    best_value: wp.ref[wp.float32], best_index: wp.ref[wp.int32], value: wp.float32, index: wp.int32
):
    # argmax with a lowest-index tie-break (matches the label-vote rule in ``rasterize_labels``).
    if value > best_value or (value == best_value and index < best_index):
        best_value = value
        best_index = index


@wp.func
def update_argmin_pair(
    best_value: wp.ref[wp.float32],
    first: wp.ref[wp.int32],
    second: wp.ref[wp.int32],
    value: wp.float32,
    a: wp.int32,
    b: wp.int32,
):
    # Running argmin carrying a pair of associated indices (shortest-edge endpoints).
    if value < best_value:
        best_value = value
        first = a  # noqa: F841 — writes through the wp.ref parameter
        second = b  # noqa: F841 — writes through the wp.ref parameter


@wp.func
def cross2(a: Any, b: Any) -> wp.Float:
    # 2D cross product (signed parallelogram area). Generic so float32 and float64 call sites share
    # one definition.
    return a[0] * b[1] - a[1] * b[0]


@wp.func
def edge_twin(h: wp.int32) -> wp.int32:
    # The other halfedge of an edge whose two halfedges are stored side by side (``2 e`` and
    # ``2 e + 1``), as quad-edge and edge-pair layouts number them.
    return h + 1 - 2 * (h % 2)


@wp.func
def identity_entry(i: wp.int32, j: wp.int32) -> wp.float64:
    # Entry ``(i, j)`` of the identity in ``float64``: a pinned row's values, a unit block's.
    return wp.where(i == j, wp.float64(1.0), wp.float64(0.0))


@wp.func
def leading_point(packed: wp.array[wp.vec4]) -> wp.vec3:
    # The point a one-word ``wp.vec4`` result packs into its first three components, the fourth a
    # radius or a weight: ``points.shell_bounds``' centroid, ``sample.surface_centroid_apex``'s
    # fan apex.
    word = packed[0]
    return wp.vec3(word[0], word[1], word[2])


@wp.func
def mat33_column(m: wp.mat33, col: wp.int32) -> wp.vec3:
    # A `wp.mat33`'s column as a `wp.vec3`, so extracting a basis vector (an SVD or an eigensolve
    # returns them as matrix columns) doesn't need three `m[row, col]` reads spelled out at every
    # call site.
    return wp.vec3(m[0, col], m[1, col], m[2, col])


@wp.func
def mat33d_column(m: wp.mat33d, col: wp.int32) -> wp.vec3d:
    # ``mat33_column`` in ``float64``.
    return wp.vec3d(m[0, col], m[1, col], m[2, col])


@wp.func
def to_vec3d(v: wp.vec3) -> wp.vec3d:
    return wp.vec3d(wp.float64(v[0]), wp.float64(v[1]), wp.float64(v[2]))


@wp.func
def to_vec3(v: wp.vec3d) -> wp.vec3:
    return wp.vec3(wp.float32(v[0]), wp.float32(v[1]), wp.float32(v[2]))


@wp.func
def next_up(x: wp.float32) -> wp.float32:
    # The next ``float32`` above a finite non-negative ``x`` (``std::nextafter(x, FLT_MAX)``): one
    # step of the bit pattern, which orders like the value for non-negative floats.
    return wp.cast(wp.cast(x, wp.int32) + 1, wp.float32)


# 32-bit constants above ``INT32_MAX``, typed at module scope: an inline ``wp.uint32(0x80000000)``
# is generated as an ``int32`` temporary first, which the C++ compilers warn narrows the value.
UINT32_SIGN_BIT = wp.uint32(0x80000000)
UINT32_ALL_BITS = wp.uint32(0xFFFFFFFF)
# ``ordered_float_bits``' key of the positive quiet ``NaN`` (``0x7fc00000`` with the sign bit set).
UINT32_QUIET_NAN_KEY = wp.uint32(0xFFC00000)
# The second multiplier of the ``lowbias32`` integer hash (``index_hash``).
LOWBIAS32_MULTIPLIER = wp.uint32(0x846CA68B)
# Knuth's multiplicative hash, ``floor(2**32 / phi)``.
KNUTH_MULTIPLIER = wp.uint32(2654435761)


@wp.func
def ordered_float_bits(x: wp.float32) -> wp.uint32:
    """
    ``x``'s bits as an unsigned key ordered like the float, for a radix sort.

    Positive floats get the sign bit set, negative ones are inverted, so key order is float order.
    ``-0.0`` maps onto ``+0.0`` and every ``NaN`` onto the one quiet ``NaN``, above ``+inf``: the
    order ``numpy.sort`` gives, with equal values tying.
    """
    # A NaN takes the key of the positive quiet NaN directly: ``wp.nan`` carries the sign bit on
    # CUDA (``0xffc00000``) and not on the CPU (``0x7fc00000``), so a key formed from it ranked
    # every NaN below ``-inf`` on CUDA alone.
    if wp.isnan(x):
        return UINT32_QUIET_NAN_KEY
    value = x
    if value == wp.float32(0.0):
        value = wp.float32(0.0)
    bits = wp.cast(value, wp.uint32)
    if (bits & UINT32_SIGN_BIT) != wp.uint32(0):
        return ~bits
    return bits | UINT32_SIGN_BIT


@wp.func
def ordered_double_bits(x: wp.float64) -> wp.uint64:
    # ``ordered_float_bits`` for a ``float64``: ``-0.0`` onto ``+0.0``, every ``NaN`` onto the
    # positive quiet one above ``+inf`` (taken directly, as there: ``wp.nan``'s sign is per device).
    if wp.isnan(x):
        return wp.uint64(0xFFF8000000000000)
    value = x
    if value == wp.float64(0.0):
        value = wp.float64(0.0)
    bits = wp.cast(value, wp.uint64)
    sign = wp.uint64(1) << wp.uint64(63)
    if (bits & sign) != wp.uint64(0):
        return ~bits
    return bits | sign


@wp.func
def float_from_ordered_bits(key: wp.uint32) -> wp.float32:
    # The float ``ordered_float_bits`` maps onto ``key`` (``+0.0`` for a zero, the quiet ``NaN``).
    bits = ~key
    if (key & UINT32_SIGN_BIT) != wp.uint32(0):
        bits = key & wp.uint32(0x7FFFFFFF)
    return wp.cast(bits, wp.float32)


@wp.func
def to_vec2d(v: wp.vec2) -> wp.vec2d:
    return wp.vec2d(wp.float64(v[0]), wp.float64(v[1]))


@wp.func
def to_vec2(v: wp.vec2d) -> wp.vec2:
    return wp.vec2(wp.float32(v[0]), wp.float32(v[1]))


@wp.func
def lift_vec2(p: wp.vec2, z: wp.float32) -> wp.vec3:
    # 2D point -> 3D at a fixed height: trimesh's ``util.stack_3D`` plus a z offset.
    #
    # The fifth of the vec-conversion family above, and one definition rather than two on purpose:
    # ``wp.map``'s cache is keyed by the *unqualified* function name plus the input dtypes
    # so two same-named ops in two kernel modules fork one
    # generated module and load it at two hashes.
    #
    # ``z`` stays a parameter because ``creation.extrude_triangulation`` genuinely lifts to a
    # height; the zero-lifting call sites pass ``wp.float32(0.0)`` explicitly.
    return wp.vec3(p[0], p[1], z)


@wp.func
def square_scalar(value: wp.Scalar) -> wp.Scalar:
    return value * value


@wp.func
def sqrt_abs(value: wp.Float) -> wp.Float:
    # ``sqrt(|x|)``, the per-row scaling the algebraic-multigrid strength test takes its geometric
    # mean from: ``|A_ij| >= theta sqrt(A_ii) sqrt(A_jj)`` is then a product and no square root runs
    # per edge. The magnitude is taken because a Laplacian written negative-semi-definite has a
    # negative diagonal.
    return wp.sqrt(wp.abs(value))


@wp.func
def inverse_or_one(value: wp.Float) -> wp.Float:
    # The Jacobi preconditioner's reciprocal, with a **zero diagonal mapped to 1 rather than to
    # infinity** -- what ``warp.optim.linear.preconditioner(m, "diag")`` does, and necessary because
    # such a row contributes nothing and must not poison the whole vector with a NaN.
    return wp.where(value != type(value)(0.0), type(value)(1.0) / value, type(value)(1.0))


@wp.func
def divide_if_positive(value: wp.Float, divisor: wp.Float) -> wp.Float:
    # Guarded division: leave ``value`` unchanged when ``divisor <= 0``.
    if divisor > type(divisor)(0.0):
        return value / divisor
    return value


@wp.kernel
def arange(out_indices: wp.array[wp.Int]) -> None:
    # The ``start == 0, step == 1`` fast path of ``array.arange``, kept beside the general affine
    # form because it is the only one any in-repo caller reaches and it marshals two fewer
    # arguments.
    #
    # ``wp.tile_arange`` was measured here and **declined**, on two counts. It cannot express this
    # kernel at all: its bounds are read at *codegen*, so a runtime ``block * TILE`` start is a
    # parse error and the only expressible form is a constant tile shifted by a ``tile_map`` over a
    # broadcast scalar. Measured that way, values identical, it is a loss below the bandwidth limit
    # and a wash at it, because writing ``out[i] = i`` is a pure streaming store with no reuse for a
    # tile to exploit.
    i = wp.int32(wp.tid())
    out_indices[i] = i


@wp.kernel
def arange_affine(start: wp.Int, step: wp.Int, out_indices: wp.array[wp.Int]) -> None:
    i = wp.int32(wp.tid())
    out_indices[i] = start + type(start)(i) * step


@wp.kernel
def sort_pair_indices(n: wp.Int, fill_value: wp.Int, out_indices: wp.array[wp.Int]) -> None:
    i = wp.int32(wp.tid())
    if i < n:
        out_indices[i] = i
    else:
        out_indices[i] = fill_value


@wp.kernel
def keys_and_identity(
    data: wp.array[wp.Scalar], out_keys: wp.array[wp.Scalar], out_order: wp.array[wp.int32]
) -> None:
    # The leading halves of a radix sort's double-width key and payload buffers: the keys as given
    # and the identity permutation the sort carries. The upper halves are sort scratch, which
    # Warp's radix sort writes before it reads on both devices, so nothing pads them.
    i = wp.int32(wp.tid())
    out_keys[i] = data[i]
    out_order[i] = i


@wp.kernel
def round_trip_flags(
    forward: wp.array[wp.int32], backward: wp.array[wp.int32], out_flags: wp.array[wp.int32]
) -> None:
    # 1 where ``i`` maps back to itself, ``backward[forward[i]] == i``, else 0: an inclusive scan
    # of the flags ranks the round trips. ``neighbors.mutual_nearest``'s pairs (``forward`` the
    # nearest in ``b``, ``backward`` the nearest in ``a``), and ``repair``'s first occurrence of
    # each class (``forward`` the class, ``backward`` its first member), whose scan is the class's
    # rank by first occurrence plus one (``repair.renumber_classes_by_first_occurrence``).
    i = wp.int32(wp.tid())
    out_flags[i] = wp.where(backward[forward[i]] == i, 1, 0)


@wp.kernel
def arange_repeat(repeats: wp.Int, out_indices: wp.array[wp.Int]) -> None:
    i = wp.int32(wp.tid())
    out_indices[i] = i // repeats


@wp.func
def element_priority(seed: wp.int32, index: wp.int32) -> wp.uint32:
    # Element ``index``'s draw of the priority order ``random_priorities`` below writes. Named so a
    # kernel drawing into another index space (``blue_noise.dart_point_setup``) gives each
    # element exactly the priority the plain draw would.
    return wp.randu(wp.rand_init(seed, index))


@wp.kernel
def random_priorities(seed: wp.int32, out_priority: wp.array[wp.uint32]) -> None:
    # A total order on the elements, drawn once for the whole run rather than per round. Every
    # multi-round selection that breaks ties by priority -- blue-noise dart throwing, the
    # maximal-independent-set aggregation -- reads the same order in every round, which is what
    # makes the loop a deterministic function of ``seed`` alone. Drawing per round would make the
    # answer depend on how many rounds the input happened to need.
    i = wp.int32(wp.tid())
    out_priority[i] = element_priority(seed, i)


@wp.kernel
def gather_1d_skip_negative(
    indices: wp.array[wp.int32], table: wp.array[wp.int32], out_gathered: wp.array[wp.int32]
) -> None:
    tid = wp.int32(wp.tid())
    index = indices[tid]
    if index < wp.int32(0):
        out_gathered[tid] = index
    else:
        out_gathered[tid] = table[index]


@wp.kernel
def sort_rows_insertion(data: wp.array2d[wp.Scalar]) -> None:
    # One thread per row, in-place insertion sort across the row. For the narrow rows this library
    # actually sorts (vertex pairs, triangle corners) that is 1-3 register comparisons, versus a
    # segmented radix sort whose fixed per-segment cost dominates completely at these widths.
    row = wp.int32(wp.tid())
    width = data.shape[1]
    for i in range(1, width):
        value = data[row, i]
        j = i - 1
        while j >= 0 and data[row, j] > value:
            data[row, j + 1] = data[row, j]
            j = j - 1
        data[row, j + 1] = value


_DEVICE_IS_CPU = """
#if defined(__CUDA_ARCH__)
return 0;
#else
return 1;
#endif
"""


@wp.func_native(_DEVICE_IS_CPU)
def device_is_cpu() -> wp.int32:
    # 1 when compiled for the CPU device: a constant the compiler folds, so a branch on it costs
    # neither device anything and the other device's arm is dropped.
    ...


# Entries of a row that ``sorted_register_row`` orders at once. A mesh's rows hold 6 to 8, and 16
# wide was as fast as 8, 10 and 12 or faster at every size: the loads are the cost, not the network.
SORT_NETWORK_WIDTH = 16
register_row_int32 = wp.types.vector(length=SORT_NETWORK_WIDTH, dtype=wp.int32)
register_row_uint64 = wp.types.vector(length=SORT_NETWORK_WIDTH, dtype=wp.uint64)


@wp.func
def sorted_register_row(row: Any) -> Any:
    # ``row`` ascending, by an odd-even transposition network. A short row of an array is loaded
    # whole into one, padded with the largest value, and stored whole, where an insertion in place
    # is a chain of loads that each wait on the last: about 0.3x of it past the cache on CUDA.
    ordered = row
    for pass_index in range(len(row)):
        for pair in range(len(row) // 2):
            i = 2 * pair + pass_index % 2
            if i + 1 < len(row):
                low = wp.min(ordered[i], ordered[i + 1])
                high = wp.max(ordered[i], ordered[i + 1])
                ordered[i] = low
                ordered[i + 1] = high
    return ordered


@wp.func
def sort_short_segment(data: wp.array[wp.int32], start: wp.int32, width: wp.int32) -> None:
    # ``data[start : start + width]`` ascending, for ``2 <= width <= SORT_NETWORK_WIDTH``.
    row = register_row_int32()
    for i in range(SORT_NETWORK_WIDTH):
        row[i] = wp.where(i < width, data[start + wp.min(i, width - 1)], INT32_MAX_CONSTANT)
    ordered = sorted_register_row(row)
    for i in range(SORT_NETWORK_WIDTH):
        if i < width:
            data[start + i] = ordered[i]


@wp.func
def sort_segment(offsets: wp.array[wp.int32], data: wp.array[wp.int32], segment: wp.int32) -> None:
    # In-place ascending sort of ``data[offsets[segment] : offsets[segment + 1]]`` by one thread.
    # ``sort_segments`` below is the kernel and says why a shell sort; a kernel that also reads the
    # sorted segment back (``smoothing.free_pattern_counts``) calls this first. On CUDA a short one
    # is sorted in registers (``sort_short_segment``).
    start = offsets[segment]
    width = offsets[segment + 1] - start
    if width < 2:
        return
    if width <= SORT_NETWORK_WIDTH and device_is_cpu() == 0:
        sort_short_segment(data, start, width)
        return
    gap = wp.int32(1)
    while gap < width // 3:
        gap = 3 * gap + 1
    while gap >= 1:
        for i in range(gap, width):
            value = data[start + i]
            j = i
            while j >= gap and data[start + j - gap] > value:
                data[start + j] = data[start + j - gap]
                j = j - gap
            data[start + j] = value
        gap = gap // 3


@wp.func
def next_row_entry(
    values: wp.array[wp.int32],
    begin: wp.int32,
    end: wp.int32,
    previous_value: wp.int32,
    previous_slot: wp.int32,
) -> tuple[wp.int32, wp.int32]:
    # The entry of ``values[begin:end]`` that follows ``(previous_value, previous_slot)`` in
    # ``(value, slot)`` order -- a row visited in ascending value order whatever order it is
    # stored in, a repeated value once per occurrence. Start from ``(-1, -1)``; an O(row) scan, for
    # rows of a few entries: what makes a ``float`` sum over an unordered CSR row (a vertex-face
    # row filled in atomic arrival order) the same bits run to run
    # (``remesh.gather_vertex_quadrics``).
    best_value = wp.int32(INT32_MAX_CONSTANT)
    best_slot = wp.int32(-1)
    for slot in range(begin, end):
        value = values[slot]
        after = value > previous_value or (value == previous_value and slot > previous_slot)
        if after and (value < best_value or (value == best_value and slot < best_slot)):
            best_value = value
            best_slot = slot
    return best_value, best_slot


@wp.kernel
def sort_segments(offsets: wp.array[wp.int32], data: wp.array[wp.int32]) -> None:
    # One thread per segment, in-place ascending sort of ``data[offsets[s] : offsets[s + 1]]``.
    # The ragged sibling of ``sort_rows_insertion``, and the two differ in exactly one thing: a
    # rank-2 row's width is a *shape*, so that kernel can be a plain insertion sort and the wide
    # case escapes to ``segmented_sort_pairs`` on a host-side branch (``array.sort_rows``). A
    # segment's width is *data*, known only per thread, so there is no host branch to make -- which
    # is why this one is a shell sort rather than the insertion sort it degenerates into. For the
    # vertex valences its caller sorts the gap loop runs twice and costs a couple of comparisons;
    # what it buys is that a single high-degree segment cannot take the whole launch quadratic,
    # since the launch waits for its slowest thread. It beats ``edges_to_csr`` up to a few hundred
    # neighbours in one row and loses badly above that, which is why the caller chooses.
    sort_segment(offsets, data, wp.int32(wp.tid()))


@wp.func
def masked_at(mask: wp.array[wp.bool], index: wp.int32) -> wp.bool:
    # The mask's value at ``index``, reading ``False`` for an index outside it rather than off the
    # end of the buffer. The guard is what lets a *membership* mask stand in for an ``isin`` over
    # the equivalent index list: ``isin`` answers ``False`` for a value it has never seen, so a
    # malformed buffer carrying an out-of-range index keeps the answer it had instead of turning
    # into an out-of-bounds read. Two compares on a memory-bound lookup.
    if index < 0 or index >= mask.shape[0]:
        return False
    return mask[index]


@wp.func
def mark_at(out_mask: wp.array[wp.bool], index: wp.int32) -> None:
    # The write side of ``masked_at``: set the mask at ``index``, dropping an index outside it
    # rather than writing off the end of the buffer -- which on the CPU device is host-heap
    # corruption. Every writer stores ``True``, so racing threads agree.
    if index >= 0 and index < out_mask.shape[0]:
        out_mask[index] = True


@wp.func
def mark_first(marks: wp.array[wp.int32], index: wp.int32) -> wp.int32:
    # 1 for the one call that sets ``marks[index]`` from 0, else 0: a set's first arrival, which
    # counts distinct indices in the pass that marks them. The plain read first skips the atomic
    # for an index already marked, the usual case for a vertex shared by several faces. An index
    # outside ``marks`` counts nothing and writes nothing (``mark_at``'s guard).
    if index < 0 or index >= marks.shape[0]:
        return 0
    if marks[index] != 0:
        return 0
    return wp.where(wp.atomic_max(marks, index, 1) == 0, 1, 0)


@wp.func
def shifted_index(value: wp.Scalar, offset: wp.Scalar, last: wp.Scalar) -> wp.int32:
    # Position of ``value`` in a table anchored at ``offset`` and holding values up to ``last``
    # inclusive, or ``-1`` for a value outside ``[offset, last]``.
    #
    # The range test runs in the value's **own** dtype and the narrowing to ``int32`` runs after
    # it, and that order is the whole reason ``last`` is an argument. Narrowing first is exact only
    # while the difference is known to fit, and the caller that establishes that -- ``array.isin``
    # inferring the span with two ``reduce.minmax`` reductions -- is precisely the caller a supplied
    # ``max_index`` exists to skip; on that path a 64-bit value far above the table wraps into a
    # valid slot and reads as *present*. Testing ``value`` rather than the difference cannot
    # overflow, and it leaves ``value - offset`` bounded by the table's own length, so the cast
    # below is exact by construction rather than by precondition.
    #
    # ``last`` rather than a span: ``offset + span`` is not always representable at the top of a
    # dtype, where ``offset + span - 1`` is the largest value the table holds and therefore always
    # is.
    if value < offset or value > last:
        return wp.int32(-1)
    return wp.int32(value - offset)


@wp.kernel
def isin_mark_table(
    test_elements: wp.array[wp.Scalar],
    anchor: wp.Scalar,
    last: wp.Scalar,
    out_membership: wp.array[wp.bool],
) -> None:
    # The test side of ``array.isin``'s direct-index strategy: shift into the table anchored at
    # ``anchor`` and mark the slot, in one launch. It replaces ``wp.map(shifted_index, ...)`` into
    # a ``(k,)`` int32 slot buffer followed by ``scatter.mark_membership_mask`` over it -- one
    # launch and one allocation fewer, the same slots written. ``isin_lookup_mask`` below is the
    # element side and reads the table this writes; both shift through ``shifted_index``.
    mark_at(out_membership, shifted_index(test_elements[wp.int32(wp.tid())], anchor, last))


@wp.kernel
def isin_lookup_mask(
    elements: wp.array[wp.Scalar],
    anchor: wp.Scalar,
    last: wp.Scalar,
    membership: wp.array[wp.bool],
    out_mask: wp.array[wp.bool],
) -> None:
    # The element side of ``array.isin``'s direct-index strategy: shift into the table anchored at
    # ``anchor`` and read the flag there, in one launch. Written as a kernel rather than as
    # ``wp.map(shifted_index, ...)`` followed by a Python-scope gather for two reasons. It halves
    # the element-side work -- one launch instead of a launch, an ``(n,)`` int32 slot buffer and
    # the gather's own ``wp.copy``. And the range guard is what makes ``isin``'s ``max_index``
    # escape hatch *safe*: a caller-supplied bound the values exceed reads ``False`` here, where an
    # unguarded gather would read past the end of ``membership`` -- silent memory unsafety rather
    # than a  wrong answer.
    #
    # The guard is ``masked_at``, which reads the *buffer's* own length. ``shifted_index`` already
    # rejects an out-of-range value, so this is a second, independent bound rather than the only
    # one -- and reading ``membership.shape[0]`` means the two cannot disagree, where a separate
    # ``span`` argument beside ``last`` would be one launch argument encoding the same limit twice.
    i = wp.int32(wp.tid())
    out_mask[i] = masked_at(membership, shifted_index(elements[i], anchor, last))


@wp.kernel
def isin_lookup_sorted(
    elements: wp.array[wp.Scalar], sorted_test: wp.array[wp.Scalar], out_mask: wp.array[wp.bool]
) -> None:
    tid = wp.int32(wp.tid())
    out_mask[tid] = binary_search_sorted_contains(sorted_test, elements[tid])


@wp.func
def mask_and_not(a: wp.bool, b: wp.bool) -> wp.bool:
    return a and not b


@wp.kernel
def mask_rank_flags(
    mask: wp.array[wp.bool], invert: wp.bool, out_offsets: wp.array[wp.int32]
) -> None:
    # The scan input of ``mask_to_compact_ranks``, written into its ``n + 1`` offsets buffer: ``1``
    # at ``i + 1`` per selected entry (``True``, or ``False`` under ``invert``), and the leading
    # exclusive offset ``0`` by thread 0, so the buffer needs no zeroing.
    i = wp.int32(wp.tid())
    if i == 0:
        out_offsets[0] = 0
    out_offsets[i + 1] = wp.where(mask[i] != invert, 1, 0)


@wp.kernel
def bool_flags(mask: wp.array[wp.bool], out_flags: wp.array[wp.int32]) -> None:
    # ``1`` / ``0`` per mask entry: the ``int32`` a ``wp.utils.array_scan`` needs from a ``wp.bool``
    # buffer, which it cannot read directly.
    #
    # A plain kernel rather than ``wp.utils.array_cast``, which produces the identical bytes but
    # resolves a generic cast kernel per call and measures about twice as slow, flat in the element
    # count -- so the difference is its host-side resolution and not the copy. ``wp.map`` is not the
    # spelling either: ``wp.Scalar`` does not instantiate for ``wp.bool``,
    # which is why ``nonzero_flag`` below covers every dtype except this one.
    i = wp.int32(wp.tid())
    out_flags[i] = wp.where(mask[i], 1, 0)


def _astype_kernel(name: str, source: type, target: type, *, own_module: bool = False) -> wp.Kernel:
    """Build one concrete ``out[i] = target(values[i])`` kernel: ``wp.utils.array_cast``'s body."""

    # ``wp.utils.array_cast`` launches its own ``Any``-generic ``_array_cast_kernel``, so every
    # ``array.astype`` paid Warp's host-side overload resolution on top of the launch -- about
    # twice a concrete launch, flat in the element count (the reason ``bool_flags`` above exists).
    # The body is that kernel's, so the bytes are identical; only the dispatch changes.
    def _k(values: wp.array[wp.Scalar], out_values: wp.array[wp.Scalar]) -> None:
        i = wp.int32(wp.tid())
        out_values[i] = out_values.dtype(values[i])

    _k.__annotations__["values"] = wp.array[source]
    _k.__annotations__["out_values"] = wp.array[target]
    if own_module:
        return wp.kernel(_k, name=name, enable_backward=False, module="unique")
    return wp.kernel(_k, name=name)


@wp.func
def nonzero_flag(value: wp.Scalar) -> wp.int32:
    # ``1`` for any non-zero value, ``0`` otherwise: the scan input that lets ``flatnonzero``
    # accept integer and float arrays as well as masks. A bool array does not need this -- Warp's
    # ``wp.Scalar`` does not instantiate for ``wp.bool``, and ``wp.utils.array_cast`` already
    # produces exactly 0/1 for one, which is why the wrapper keeps that path separate.
    return wp.where(value != type(value)(0), wp.int32(1), wp.int32(0))


# The comparison family below is the tree's spelling for a thresholding ``wp.map``, and it is worth
# saying so here because it kept being re-spelled under domain names. What such a private predicate
# carries that is worth keeping is never the comparison -- it is *which quantity* and *which
# threshold* its caller chose, and that argument belongs in the wrapper that chooses it, where a
# user of the public function reads it. Reach for a named predicate when it computes something
# (``is_positive_finite``, ``is_close_scalar``); reach for these when it is a comparison.
@wp.func
def greater(a: wp.Scalar, b: wp.Scalar) -> wp.bool:
    return a > b


@wp.func
def is_positive_finite(value: wp.Float) -> wp.bool:
    return value > type(value)(0) and wp.isfinite(value)


@wp.func
def is_close_scalar(a: wp.Float, b: wp.Float, rtol: wp.Float, atol: wp.Float) -> wp.bool:
    # Generic over the caller's float precision, so ``allclose`` works on float16/32/64 from one
    # definition. The tolerances must arrive at that same precision -- see the wrapper.
    return wp.abs(a - b) <= atol + rtol * wp.abs(b)


@wp.func
def is_close_vec3(a: wp.vec3, b: wp.vec3, rtol: wp.float32, atol: wp.float32) -> wp.bool:
    close = True
    for k in range(3):
        if wp.abs(a[k] - b[k]) > atol + rtol * wp.abs(b[k]):
            close = False
    return close


@wp.func
def array_shift_insert(array: wp.array[wp.Scalar], value: wp.Scalar, index: wp.int32) -> None:
    for i in range(array.shape[0] - 1, index, -1):
        array[i] = array[i - 1]
    array[index] = value


@wp.func
def binary_search_index(values: wp.array[wp.Scalar], value: wp.Scalar) -> wp.int32:
    """First index i with values[i] > value, or len(values) (numpy searchsorted side='right')."""
    n = values.shape[0]
    left = wp.int32(0)
    right = n - 1
    result = n
    while left <= right:
        mid = (left + right) // 2
        if values[mid] > value:
            result = mid
            right = mid - 1
        else:
            left = mid + 1
    return result


@wp.func
def inclusive_scan_serial(values: wp.array[wp.int32], n: wp.int32, out_scan: wp.array[wp.int32]):
    # ``_launch.array_scan(values[:n], out_scan[:n], inclusive=True)`` by one thread (``out_scan``
    # may be ``values``), for a CPU one-launch round: an integer scan is exact in any order.
    running = wp.int32(0)
    for i in range(n):
        running += values[i]
        out_scan[i] = running


@wp.func
def offset_owner(offsets: wp.array[wp.Scalar], t: wp.Scalar) -> wp.int32:
    # The item of a packed buffer holding slot ``t``, from its offsets: the last ``j`` with
    # ``offsets[j] <= t``, so an empty item (equal neighbouring offsets) is never the answer.
    # ``loop_owner`` is the same search through ``wp.lower_bound``, beside a per-slot table.
    return binary_search_index(offsets, t) - 1


@wp.func
def outer_product_slot(
    segment_offsets: wp.array[wp.int32],
    a_offsets: wp.array[wp.int32],
    b_offsets: wp.array[wp.int32],
    slot: wp.int32,
) -> tuple[wp.int32, wp.int32, wp.int32]:
    # Row ``t``, ``a`` and ``b`` of ``slot`` in a buffer holding, row after row, each row's outer
    # product of two CSR rows row-major: entry ``a`` of ``a_offsets``' row ``t`` against entry
    # ``b`` of ``b_offsets``' row ``t``, at ``segment_offsets[t] + (a - a_start) * n_b +
    # (b - b_start)``, with ``segment_offsets`` the ``n_rows + 1`` scanned products (an empty
    # row's segment holds no slot). A thread a slot writes such a buffer with contiguous stores,
    # which a thread a row, writing its segment in turn, does not.
    t = offset_owner(segment_offsets, slot)
    local = slot - segment_offsets[t]
    b_start = b_offsets[t]
    n_b = b_offsets[t + 1] - b_start
    return t, a_offsets[t] + local // n_b, b_start + local % n_b


@wp.func
def lower_triangle_pair(t: wp.int32) -> tuple[wp.int32, wp.int32]:
    # Row ``i`` and column ``j <= i`` of entry ``t`` of a lower triangle enumerated row after row
    # (``t = i (i + 1) / 2 + j``), so a launch over a triangle's entries spends no thread above
    # it. The ``float32`` root is corrected by one step either way: exact for ``t`` below
    # ``2**29`` (past it the correction's ``int32`` products wrap).
    i = wp.int32((wp.sqrt(wp.float32(8) * wp.float32(t) + wp.float32(1)) - wp.float32(1)) * 0.5)
    if (i + 1) * (i + 2) // 2 <= t:
        i += 1
    if i * (i + 1) // 2 > t:
        i -= 1
    return i, t - i * (i + 1) // 2


@wp.func
def binary_search_index_left(values: wp.array[wp.Scalar], value: wp.Scalar) -> wp.int32:
    """First index i with values[i] >= value, or len(values) (numpy searchsorted side='left')."""
    # ``wp.lower_bound`` is the same search, but it clamps its result to ``n - 1``
    # (``warp/native/array.h``), so a value past the last element reads back as the last index
    # instead of ``n``. Its caller (``holes.probe_rim_edges``, which probes edges absent
    # from the table) does query past the end, so the fix-up is mandatory, not defensive.
    n = values.shape[0]
    index = wp.lower_bound(values, value)
    if index == n - 1 and values[n - 1] < value:
        index = n
    return index


@wp.func
def binary_search_sorted_contains(values: wp.array[wp.Scalar], value: wp.Scalar) -> wp.bool:
    # ``wp.lower_bound``'s clamp to ``n - 1`` is harmless here: a value past the end lands on the
    # last element, which then compares unequal. ``and`` short-circuits in kernel scope, so the
    # element read is skipped on an empty array.
    n = values.shape[0]
    index = wp.lower_bound(values, value)
    return index < n and values[index] == value


@wp.func
def csr_key(row: wp.int32, col: wp.int32, n_rows: wp.int32, n_cols: wp.int32) -> wp.uint64:
    """Row-major sort key of entry ``(row, col)``; the sentinel ``n_rows * n_cols`` if outside."""
    if row < 0 or row >= n_rows or col < 0 or col >= n_cols:
        return wp.uint64(n_rows) * wp.uint64(n_cols)
    return wp.uint64(row) * wp.uint64(n_cols) + wp.uint64(col)


@wp.func
def csr_key_nonzero(
    row: wp.int32, col: wp.int32, value: Any, zero: Any, n_rows: wp.int32, n_cols: wp.int32
) -> wp.uint64:
    # ``csr_key`` for a pruning build: a contribution whose value is exactly ``zero`` gets the
    # sentinel, so it is never summed. That cannot change any entry's sum (``x + 0 == x``), so it is
    # purely a saving; ``csr_nonzero_run_flags`` then drops the entries whose remaining
    # contributions cancel. Shared by ``coo_keys_nonzero`` and every producer that writes its keys
    # for ``array.csr_from_coo_keys(prune_numerical_zeros=True)`` itself.
    if value == zero:
        return wp.uint64(n_rows) * wp.uint64(n_cols)
    return csr_key(row, col, n_rows, n_cols)


# Entries from which a CSR row is *long*: on CUDA the row-a-thread solver kernels (Chebyshev steps,
# the conjugate-gradient mat-vec) skip it under a nonzero ``skip_long`` and blocks sum it instead, a
# piece of ``linalg.CSR_LONG_ROW_PIECE`` entries each (``linalg.long_row_piece_total``). A row a
# thread is one thread's chain of dependent loads, so a hub row (a fan's apex, 41 k entries) held
# every step for as long as the rest of the step by a factor of ~1 000. Mesh and ``warp.fem`` rows
# stay far below it, so the threshold was not swept. ``ordito/linalg._LongRows`` decides on the
# host, from one count read per listing, whether a round launches the long-row kernels; launching
# them every step with no read instead (their blocks returning at once with none listed) cost
# 1.0-1.31x where no row is long (geomean 1.09-1.12 over 13 meshes and the solver rows of six
# benchmark files) against the read's 0.98-1.13x (geomean 1.01-1.02; the worst a 1.7 ms call on
# 1 024 components): a small solve is mostly steps, and the read is once a solve.
# ``heat_geodesic`` on ``fan_hub``: 0.009x, the same 1 005 rounds. It lives here, not in
# ``kernels/linalg``, because the operator builders (``kernels/laplacian``) take long rows too.
CSR_LONG_ROW_ENTRIES = wp.int32(1024)


@wp.func
def csr_row_long(offsets: wp.array[wp.int32], row: wp.int32) -> wp.bool:
    return offsets[row + 1] - offsets[row] >= CSR_LONG_ROW_ENTRIES


@wp.func
def store_coo_key(
    slot: wp.int32,
    row: wp.int32,
    col: wp.int32,
    n_rows: wp.int32,
    n_cols: wp.int32,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # Entry ``(row, col)`` of a coordinate build at ``slot``, as ``array.csr_from_coo_keys`` reads
    # it: its ``csr_key`` (the sentinel outside the matrix, so it is dropped) and the identity
    # payload, in the first half of ``array.csr_key_buffers``. A producer writing these in place of
    # ``rows`` / ``cols`` triplets saves ``coo_keys``' launch and builds the same matrix.
    out_keys[slot] = csr_key(row, col, n_rows, n_cols)
    out_order[slot] = slot


@wp.kernel
def coo_keys(
    rows: wp.array[wp.int32],
    cols: wp.array[wp.int32],
    n_rows: wp.int32,
    n_cols: wp.int32,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # One key and the identity payload per triplet, into the first half of the sort's double-width
    # buffers. An index outside the matrix gets the sentinel and is dropped, as
    # ``bsr_from_triplets`` drops it.
    i = wp.int32(wp.tid())
    store_coo_key(i, rows[i], cols[i], n_rows, n_cols, out_keys, out_order)


@wp.kernel
def index_sparse_keys(
    indices: wp.array[wp.int32],
    n_repeats: wp.int32,
    n_rows: wp.int32,
    n_cols: wp.int32,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # ``coo_keys`` of ``array.index_sparse``'s triplets: row ``indices[i]``, column the index row
    # ``i // n_repeats`` it came from, so the column buffer is never written.
    i = wp.int32(wp.tid())
    out_keys[i] = csr_key(indices[i], i // n_repeats, n_rows, n_cols)
    out_order[i] = i


@wp.kernel
def csr_transposed_keys(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    n_rows: wp.int32,
    n_cols: wp.int32,
    key_cols: wp.int32,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # ``coo_keys`` of the transpose, read straight off a CSR: one thread per row writes the key
    # ``(col, row)`` of the ``(n_cols, n_rows)`` result and the identity payload for each of its
    # entries, the key's column field ``key_cols`` wide (``n_rows`` or a power of two above it).
    # The slots past ``offsets[n_rows]`` -- a capacity tail the ``nnz`` field may still count -- are
    # marked as sentinels, an equal share a thread. A mesh operator's tail is as long as its
    # entries, and one thread marking it was 5.1 of the call's 5.3 ms at 124 k faces.
    r = wp.int32(wp.tid())
    count = out_keys.shape[0] // 2
    share = (count - offsets[n_rows] + n_rows - 1) // n_rows
    spare = offsets[n_rows] + r * share
    for e in range(spare, wp.min(spare + share, count)):
        out_keys[e] = wp.uint64(n_cols) * wp.uint64(key_cols)
        out_order[e] = e
    for e in range(offsets[r], offsets[r + 1]):
        out_keys[e] = csr_key(columns[e], r, n_cols, key_cols)
        out_order[e] = e


@wp.kernel
def coo_keys_nonzero(
    rows: wp.array[wp.int32],
    cols: wp.array[wp.int32],
    values: wp.array[Any],
    n_rows: wp.int32,
    n_cols: wp.int32,
    zero: Any,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # ``coo_keys`` for a pruning build (``csr_key_nonzero``).
    i = wp.int32(wp.tid())
    out_keys[i] = csr_key_nonzero(rows[i], cols[i], values[i], zero, n_rows, n_cols)
    out_order[i] = i


@wp.func
def sorted_run_start(sorted_values: wp.array[wp.Int], i: wp.int32) -> wp.bool:
    # Does position ``i`` begin a run of equal values? The one test every run-length grouping in
    # the package shares, and its callers add their own conditions on top: ``mark_group_starts``
    # requires the run to be exactly ``length`` long, ``remesh``'s ``mark_edge_pair_starts``
    # specialises that to two, and the plain run-start markers want every run whatever its length.
    # Bounding the *data* is the caller's job too -- the buffer is usually over-allocated
    # radix-sort scratch.
    if i == 0:
        return True
    return sorted_values[i] != sorted_values[i - 1]


@wp.func
def csr_run_start(keys: wp.array[wp.Int], i: wp.int32, sentinel: wp.Int) -> wp.bool:
    """Whether sorted position ``i`` opens a run of equal keys below ``sentinel``."""
    # ``sorted_run_start`` over a sort whose tail holds out-of-range keys at or above
    # ``sentinel`` (a hole, not a value): the CSR entries, and ``intersection``'s crossed edges.
    return keys[i] < sentinel and sorted_run_start(keys, i)


@wp.func
def sorted_run_end(keys: wp.array[wp.uint64], i: wp.int32, count: wp.int32) -> wp.int32:
    """One past the last sorted position of the run of equal keys that starts at ``i``."""
    key = keys[i]
    p = i + 1
    while p < count and keys[p] == key:
        p += 1
    return p


@wp.func
def sorted_run_end_galloping(values: wp.array[wp.Int], i: wp.int32, count: wp.int32) -> wp.int32:
    """``sorted_run_end`` in ``O(log length)`` loads, for a caller that only needs the end."""
    # Doubles a step from ``i`` until it leaves the run, then bisects the last step: one load for a
    # run of one, where the linear walk suits a caller that visits every entry anyway. Steps stay
    # below ``2 * count``, inside ``int32`` for any count below ``2**30``.
    value = values[i]
    inside = i
    step = wp.int32(1)
    outside = i + step
    while outside < count and values[outside] == value:
        inside = outside
        step = step * 2
        outside = i + step
    outside = wp.min(outside, count)
    while outside - inside > 1:
        mid = inside + (outside - inside) // 2
        if values[mid] == value:
            inside = mid
        else:
            outside = mid
    return outside


@wp.func
def csr_run_sum(
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    values: wp.array[Any],
    i: wp.int32,
    count: wp.int32,
) -> Any:
    # The summed value of the entry whose run starts at sorted position ``i``: its contributors in
    # sorted -- that is, triplet -- order. The one summation both of ``csr_from_triplets``' passes
    # form, so the pruning test and the placed value are the same number bit for bit.
    acc = values[order[i]]
    for p in range(i + 1, sorted_run_end(keys, i, count)):
        acc += values[order[p]]
    return acc


@wp.func
def csr_row_offsets(
    keys: wp.array[wp.uint64],
    inclusive: wp.array[wp.int32],
    i: wp.int32,
    before: wp.int32,
    sentinel: wp.uint64,
    n_rows: wp.int32,
    n_cols: wp.uint64,
    out_offsets: wp.array[wp.int32],
) -> None:
    # The row bounds sorted in-range position ``i`` owns, ``before`` being the number of entries
    # ranked ahead of it (``scanned_count``'s start): a run start that opens a new row writes the
    # bound of every row from the previous run's row up to its own -- so an empty row gets the right
    # value -- and the last in-range position writes the rest. The rule both CSR placements share;
    # ``csr_out_of_range`` writes the bounds when nothing is in range.
    key = keys[i]
    row = wp.int32(key // n_cols)
    if i == 0 or keys[i - 1] != key:
        previous = wp.int32(-1)
        if i > 0:
            previous = wp.int32(keys[i - 1] // n_cols)
        for r in range(previous + 1, row + 1):
            out_offsets[r] = before
    if i + 1 == inclusive.shape[0] or keys[i + 1] >= sentinel:
        for r in range(row + 1, n_rows + 1):
            out_offsets[r] = inclusive[i]


@wp.func
def csr_out_of_range(
    keys: wp.array[wp.uint64], i: wp.int32, sentinel: wp.uint64, out_offsets: wp.array[wp.int32]
) -> wp.bool:
    """Whether sorted position ``i`` holds a dropped key; position 0 then zeroes every bound."""
    # The keys ascend, so a sentinel at position 0 means no entry at all: ``out_offsets`` arrives
    # uninitialized, and the one thread that sees this writes the empty matrix's bounds.
    if keys[i] < sentinel:
        return False
    if i == 0:
        for r in range(out_offsets.shape[0]):
            out_offsets[r] = 0
    return True


# The most keys of a row ``sort_rows_of_keys`` ranks, each against all of its row: a longer one
# keeps the radix sort.
KEY_ROW_LIMIT = 128
# Keys a sampled one of ``count_keys_by_row``'s test of the rows' order.
KEY_ROW_STRIDE = 1024


@wp.kernel
def count_keys_by_row(
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    count: wp.int32,
    n_rows: wp.int32,
    n_cols: wp.uint64,
    out_counts: wp.array[wp.int32],
    out_findings: wp.array[wp.int32],
) -> None:
    # The keys (``csr_key``) of every row, and of the sentinel as a row of its own, counted a slot
    # late so that an inclusive scan from the second leaves the rows' starts. ``out_findings[0]``
    # is set where ``sort_rows_of_keys`` would not give the radix sort's order: a row over
    # ``KEY_ROW_LIMIT``, or a payload lower than the one before it. ``out_findings[1]`` counts
    # the sampled keys whose next one is of a far row.
    i = wp.int32(wp.tid())
    row = wp.int32(keys[i] // n_cols)
    before = wp.atomic_add(out_counts, wp.min(row, n_rows) + 1, 1)
    if row < n_rows and before >= KEY_ROW_LIMIT:
        out_findings[0] = 1
    if i + 1 < count:
        if order[i + 1] < order[i]:
            out_findings[0] = 1
        if i % KEY_ROW_STRIDE == 0:
            if wp.abs(wp.int32(keys[i + 1] // n_cols) - row) > n_rows // 16:
                wp.atomic_add(out_findings, 1, 1)


@wp.kernel
def scatter_keys_by_row(
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    n_rows: wp.int32,
    n_cols: wp.uint64,
    cursors: wp.array[wp.int32],
    out_entries: wp.array[wp.vec2i],
) -> None:
    # Each key as ``(column, payload)`` among its row's, in any order. ``cursors`` holds the rows'
    # starts and is advanced in place to their ends.
    i = wp.int32(wp.tid())
    row = wp.int32(keys[i] // n_cols)
    column = wp.int32(keys[i] - wp.uint64(row) * n_cols)
    out_entries[wp.atomic_add(cursors, wp.min(row, n_rows), 1)] = wp.vec2i(column, order[i])


@wp.kernel
def sort_rows_of_keys(
    ends: wp.array[wp.int32],
    entries: wp.array[wp.vec2i],
    n_rows: wp.int32,
    n_cols: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # Row ``t`` in the order a radix sort of the keys leaves it, by ``(column, payload)``: a short
    # one through registers, a longer one each entry at its rank, equal ones apart by slot; and past
    # the last row the sentinels, a thread each.
    t = wp.int32(wp.tid())
    if t >= ends[n_rows - 1]:
        out_keys[t] = wp.uint64(n_rows) * n_cols
        out_order[t] = entries[t][1]
    if t >= n_rows:
        return
    start = wp.int32(0)
    if t > 0:
        start = ends[t - 1]
    width = ends[t] - start
    if width <= SORT_NETWORK_WIDTH:
        if width == 0:
            return
        row = register_row_uint64()
        for i in range(SORT_NETWORK_WIDTH):
            entry = entries[start + wp.min(i, width - 1)]
            word = (wp.uint64(entry[0]) << wp.uint64(32)) | wp.uint64(entry[1])
            row[i] = wp.where(i < width, word, UINT64_MAX_CONSTANT)
        ordered = sorted_register_row(row)
        for i in range(SORT_NETWORK_WIDTH):
            if i < width:
                out_keys[start + i] = wp.uint64(t) * n_cols + (ordered[i] >> wp.uint64(32))
                out_order[start + i] = wp.int32(ordered[i] & wp.uint64(0xFFFFFFFF))
        return
    for slot in range(start, ends[t]):
        entry = entries[slot]
        place = start + 0
        for other_slot in range(start, ends[t]):
            other = entries[other_slot]
            if other[0] != entry[0]:
                place += wp.where(other[0] < entry[0], 1, 0)
            elif other[1] < entry[1] or (other[1] == entry[1] and other_slot < slot):
                place += 1
        out_keys[place] = wp.uint64(t) * n_cols + wp.uint64(entry[0])
        out_order[place] = entry[1]


@wp.kernel
def csr_run_flags(
    keys: wp.array[wp.uint64], sentinel: wp.uint64, out_flags: wp.array[wp.int32]
) -> None:
    i = wp.int32(wp.tid())
    out_flags[i] = wp.where(csr_run_start(keys, i, sentinel), 1, 0)


@wp.func
def csr_place_run(
    keys: wp.array[wp.uint64],
    inclusive: wp.array[wp.int32],
    i: wp.int32,
    sentinel: wp.uint64,
    n_rows: wp.int32,
    n_cols: wp.uint64,
    out_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_starts: wp.array[wp.int32],
) -> None:
    # Sorted position ``i``'s share of the pattern; ``inclusive`` is the inclusive scan of
    # ``csr_run_flags``, so an entry's index is its run start's exclusive scan value. A run start
    # writes its column and first sorted position, the last in-range position closes
    # ``out_starts``, and ``csr_row_offsets`` fills the row bounds. ``csr_from_runs`` runs it a
    # thread a position, ``csr_from_sorted_keys_serial`` every position in one thread.
    if csr_out_of_range(keys, i, sentinel, out_offsets):
        return
    key = keys[i]
    entry, opens = scanned_count(inclusive, i)
    if opens != 0:
        out_columns[entry] = wp.int32(key % n_cols)
        out_starts[entry] = i
    if i + 1 == inclusive.shape[0] or keys[i + 1] >= sentinel:
        out_starts[inclusive[i]] = i + 1
    csr_row_offsets(keys, inclusive, i, entry, sentinel, n_rows, n_cols, out_offsets)


@wp.kernel
def csr_from_runs(
    keys: wp.array[wp.uint64],
    inclusive: wp.array[wp.int32],
    sentinel: wp.uint64,
    n_rows: wp.int32,
    n_cols: wp.uint64,
    out_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_starts: wp.array[wp.int32],
) -> None:
    # Launched over the sorted positions, after ``csr_run_flags`` and their scan.
    i = wp.int32(wp.tid())
    csr_place_run(
        keys, inclusive, i, sentinel, n_rows, n_cols, out_offsets, out_columns, out_starts
    )


@wp.kernel
def csr_from_sorted_keys_serial(
    keys: wp.array[wp.uint64],
    sentinel: wp.uint64,
    n_rows: wp.int32,
    n_cols: wp.uint64,
    inclusive: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_starts: wp.array[wp.int32],
) -> None:
    # The CPU form of ``csr_run_flags``, their scan and ``csr_from_runs``, launched at ``dim=1``:
    # the CPU runs a launch's threads one after another, so one thread takes the flags' running
    # count into ``inclusive`` and then places every position as ``csr_from_runs``' threads do,
    # with the same writes in the same order. ``inclusive`` is scratch.
    total = wp.int32(0)
    for i in range(inclusive.shape[0]):
        if csr_run_start(keys, i, sentinel):
            total += 1
        inclusive[i] = total
    for i in range(inclusive.shape[0]):
        csr_place_run(
            keys, inclusive, i, sentinel, n_rows, n_cols, out_offsets, out_columns, out_starts
        )


@wp.func
def csr_run_flag(
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    values: wp.array[Any],
    i: wp.int32,
    sentinel: wp.uint64,
    zero: Any,
    prune: wp.int32,
    count: wp.int32,
) -> wp.int32:
    # ``1`` where sorted position ``i`` opens an entry: a run start, and with ``prune`` only one
    # whose summed value is not exactly ``zero``. Pruning therefore acts on the *assembled* entry --
    # one whose triplets cancel is dropped, which is where the value a caller sees is zero. The
    # flags' inclusive scan numbers the kept entries; ``csr_place_flagged_run`` forms the same sum
    # again rather than reading a table-sized buffer of them.
    flag = wp.int32(0)
    if csr_run_start(keys, i, sentinel):
        flag = wp.int32(1)
        if prune != 0:
            if csr_run_sum(keys, order, values, i, count) == zero:
                flag = wp.int32(0)
    return flag


@wp.kernel
def csr_nonzero_run_flags(
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    values: wp.array[Any],
    sentinel: wp.uint64,
    zero: Any,
    out_flags: wp.array[wp.int32],
) -> None:
    # ``csr_run_flags`` for a pruning build.
    i = wp.int32(wp.tid())
    out_flags[i] = csr_run_flag(
        keys, order, values, i, sentinel, zero, wp.int32(1), out_flags.shape[0]
    )


@wp.func
def csr_place_flagged_run(
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    values: wp.array[Any],
    inclusive: wp.array[wp.int32],
    i: wp.int32,
    sentinel: wp.uint64,
    n_rows: wp.int32,
    n_cols: wp.uint64,
    out_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[Any],
) -> None:
    # ``csr_place_run`` for a triplet build: ``inclusive`` is the scan of ``csr_run_flag``. A kept
    # run start sums its run (``csr_run_sum``) and writes its column and value at its rank; a row's
    # offset is the number of kept entries before its first run start, pruned or not, so a row left
    # empty by pruning still gets its bound.
    if csr_out_of_range(keys, i, sentinel, out_offsets):
        return
    key = keys[i]
    before, kept = scanned_count(inclusive, i)
    if kept != 0:
        out_columns[before] = wp.int32(key % n_cols)
        out_values[before] = csr_run_sum(keys, order, values, i, inclusive.shape[0])
    csr_row_offsets(keys, inclusive, i, before, sentinel, n_rows, n_cols, out_offsets)


@wp.kernel
def csr_from_flagged_runs(
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    values: wp.array[Any],
    inclusive: wp.array[wp.int32],
    sentinel: wp.uint64,
    n_rows: wp.int32,
    n_cols: wp.uint64,
    out_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[Any],
) -> None:
    # Launched over the sorted positions, after the flags and their scan.
    i = wp.int32(wp.tid())
    csr_place_flagged_run(
        keys,
        order,
        values,
        inclusive,
        i,
        sentinel,
        n_rows,
        n_cols,
        out_offsets,
        out_columns,
        out_values,
    )


@wp.kernel
def csr_from_coo_keys_serial(
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    values: wp.array[Any],
    sentinel: wp.uint64,
    zero: Any,
    prune: wp.int32,
    n_rows: wp.int32,
    n_cols: wp.uint64,
    inclusive: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[Any],
) -> None:
    # The CPU form of the flags, their scan and ``csr_from_flagged_runs``, launched at ``dim=1``
    # as ``csr_from_sorted_keys_serial`` is: the same writes in the same order, so the same bits.
    count = inclusive.shape[0]
    total = wp.int32(0)
    for i in range(count):
        total += csr_run_flag(keys, order, values, i, sentinel, zero, prune, count)
        inclusive[i] = total
    for i in range(count):
        csr_place_flagged_run(
            keys,
            order,
            values,
            inclusive,
            i,
            sentinel,
            n_rows,
            n_cols,
            out_offsets,
            out_columns,
            out_values,
        )


@wp.kernel
def expand_block_csr_2x2(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.mat22d],
    out_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
) -> None:
    # One thread per block row ``i`` of a compact ``wp.mat22d`` CSR, writing scalar rows ``2 i`` and
    # ``2 i + 1`` of the same operator over interleaved unknowns (``2 j + b`` is component ``b`` of
    # block unknown ``j``), the memory layout of a ``wp.vec2d`` array viewed as ``float64``.
    # Each scalar row holds ``2 * count`` entries, so its start is a closed form of the block
    # offsets and needs no scan; columns stay sorted because the block row's are. The last thread
    # also writes the terminating offset.
    i = wp.int32(wp.tid())
    start = offsets[i]
    count = offsets[i + 1] - start
    for a in range(2):
        row_start = 4 * start + a * 2 * count
        out_offsets[2 * i + a] = row_start
        for e in range(count):
            block = values[start + e]
            j = columns[start + e]
            for b in range(2):
                out_columns[row_start + 2 * e + b] = 2 * j + b
                out_values[row_start + 2 * e + b] = block[a, b]
    if i == offsets.shape[0] - 2:
        out_offsets[2 * i + 2] = 4 * offsets[i + 1]


@wp.func
def claim_row_slot(out_offsets: wp.array[wp.int32], row: wp.int32) -> wp.int32:
    # The next free slot of CSR row ``row``, in a counting-sort fill with no cursor buffer:
    # ``out_offsets[row + 1]`` holds the row's start (the caller counted the rows into
    # ``out_offsets[2:]`` of an ``(n_rows + 2,)`` buffer whose first two entries are zero and
    # scanned them there in place, or scanned counts it holds exclusively into ``out_offsets[1:]``),
    # and each claim advances it by one; a full row has advanced it to its end, row ``row + 1``'s
    # start. So ``out_offsets[: n_rows + 1]`` ends as the CSR offsets, its leading entry never
    # claimed, and the slots go to the claims in arrival order, from the front.
    return wp.atomic_add(out_offsets, row + 1, 1)


# Where ``csr_entry`` finds entry ``i`` of a table, ``rows`` its flat indices: rows and columns
# side by side, the index rows of ``array.index_sparse`` (``width`` wide, each a column), or the
# edge rows of ``graph.edges_to_csr`` (each both ways round).
CSR_FROM_COLUMNS = 0
CSR_FROM_INDEX_ROWS = 1
CSR_FROM_EDGES = 2

# The most entries of a row ``sort_csr_rows`` orders: a longer one keeps the radix sort.
CSR_ROW_SORT_LIMIT = 128


@wp.func
def csr_entry(
    layout: wp.int32,
    i: wp.int32,
    rows: wp.array[wp.int32],
    cols: wp.array[wp.int32],
    width: wp.int32,
    n_rows: wp.int32,
    n_cols: wp.int32,
) -> wp.vec2i:
    # Entry ``i``'s ``(row, column)``, or ``(-1, -1)`` for one outside the matrix, which is dropped.
    row = rows[i]
    col = wp.int32(0)
    if layout == CSR_FROM_COLUMNS:
        col = cols[i]
    elif layout == CSR_FROM_INDEX_ROWS:
        col = i // width
    else:
        col = rows[i ^ 1]
    if row < 0 or row >= n_rows or col < 0 or col >= n_cols:
        return wp.vec2i(-1, -1)
    return wp.vec2i(row, col)


@wp.func
def tally_csr_entry(
    row: wp.int32,
    next_row: wp.int32,
    i: wp.int32,
    n_rows: wp.int32,
    out_offsets: wp.array[wp.int32],
    out_findings: wp.array[wp.int32],
) -> None:
    # One entry of ``row`` counted for ``claim_row_slot``; ``out_findings[0]`` is set by a row over
    # ``CSR_ROW_SORT_LIMIT``, and ``out_findings[1]`` counts the sampled entries whose next one is
    # of a far row (``count_keys_by_row``'s test).
    if wp.atomic_add(out_offsets, row + 2, 1) >= CSR_ROW_SORT_LIMIT:
        out_findings[0] = 1
    if i % KEY_ROW_STRIDE == 0 and wp.abs(next_row - row) > n_rows // 16:
        wp.atomic_add(out_findings, 1, 1)


@wp.kernel
def count_csr_entries(
    layout: wp.int32,
    rows: wp.array[wp.int32],
    cols: wp.array[wp.int32],
    width: wp.int32,
    n_rows: wp.int32,
    n_cols: wp.int32,
    out_offsets: wp.array[wp.int32],
    out_findings: wp.array[wp.int32],
) -> None:
    # The first pass of ``array._csr_by_rows`` over a table of entries (``csr_entry``).
    i = wp.int32(wp.tid())
    row = csr_entry(layout, i, rows, cols, width, n_rows, n_cols)[0]
    if row >= 0:
        next_row = rows[wp.min(i + 1, rows.shape[0] - 1)]
        tally_csr_entry(row, next_row, i, n_rows, out_offsets, out_findings)


@wp.kernel
def scatter_csr_entries(
    layout: wp.int32,
    rows: wp.array[wp.int32],
    cols: wp.array[wp.int32],
    width: wp.int32,
    n_rows: wp.int32,
    n_cols: wp.int32,
    values: wp.array[Any],
    unit: Any,
    out_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[Any],
) -> None:
    # Its second: each entry's column and value into its row, in any order. An edge gives both its
    # entries its one value, and with no ``values`` every entry is ``unit``.
    i = wp.int32(wp.tid())
    entry = csr_entry(layout, i, rows, cols, width, n_rows, n_cols)
    if entry[0] < 0:
        return
    slot = claim_row_slot(out_offsets, entry[0])
    out_columns[slot] = entry[1]
    if values.shape[0] == 0:
        out_values[slot] = unit
    else:
        out_values[slot] = values[wp.where(layout == CSR_FROM_EDGES, i // 2, i)]


@wp.kernel
def count_transposed_entries(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    n_cols: wp.int32,
    out_offsets: wp.array[wp.int32],
    out_findings: wp.array[wp.int32],
) -> None:
    # ``count_csr_entries`` of a CSR's transpose, a thread a row.
    r = wp.int32(wp.tid())
    for e in range(offsets[r], offsets[r + 1]):
        next_row = columns[wp.min(e + 1, offsets[r + 1] - 1)]
        tally_csr_entry(columns[e], next_row, e, n_cols, out_offsets, out_findings)


@wp.kernel
def scatter_transposed_entries(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[Any],
    out_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[Any],
) -> None:
    # ``scatter_csr_entries`` of a CSR's transpose, a thread a row.
    r = wp.int32(wp.tid())
    end = offsets[r + 1]
    for k in range(offsets[r], end, 4):
        rows = row_chunk_entries(columns, k, end)
        for s in range(4):
            if k + s < end:
                slot = claim_row_slot(out_offsets, rows[s])
                out_columns[slot] = r
                out_values[slot] = values[k + s]


def _sort_csr_rows(dtype: type) -> wp.Kernel:
    """Build ``sort_csr_rows`` for rows of ``dtype`` values, whose register rows need the type."""
    column_row = wp.types.vector(length=SORT_NETWORK_WIDTH, dtype=wp.int32)
    value_row = wp.types.vector(length=SORT_NETWORK_WIDTH, dtype=dtype)

    def sort_csr_rows(
        offsets: wp.array[wp.int32],
        columns: wp.array[wp.int32],
        values: wp.array[dtype],
        out_repeated: wp.array[wp.int32],
    ) -> None:
        # Each row in place by ``(column, value)``, so that the arrival order it was filled in
        # leaves no trace even where a column repeats, which ``out_repeated[0]`` reports. A row of
        # up to ``SORT_NETWORK_WIDTH`` entries is loaded at once, ordered by an odd-even
        # transposition network and stored at once: 0.3x of the insertion the longer rows take,
        # whose every load waits on the last (98 M entries on ``lucy`` 5.3 -> 1.6 ms), and 16 wide
        # was as fast as 8, 10 and 12 or faster at every size.
        r = wp.int32(wp.tid())
        start = offsets[r]
        n = offsets[r + 1] - start
        repeated = wp.int32(0)
        if n <= SORT_NETWORK_WIDTH:
            if n < 2:
                return
            column = column_row()
            value = value_row()
            for i in range(SORT_NETWORK_WIDTH):
                slot = start + wp.min(i, n - 1)
                column[i] = wp.where(i < n, columns[slot], INT32_MAX_CONSTANT)
                value[i] = values[slot]
            for pass_index in range(SORT_NETWORK_WIDTH):
                for pair in range(SORT_NETWORK_WIDTH // 2):
                    i = 2 * pair + pass_index % 2
                    if i + 1 < SORT_NETWORK_WIDTH:
                        low = column[i]
                        high = column[i + 1]
                        first = value[i]
                        second = value[i + 1]
                        swap = high < low or (high == low and second < first)
                        column[i] = wp.where(swap, high, low)
                        column[i + 1] = wp.where(swap, low, high)
                        value[i] = wp.where(swap, second, first)
                        value[i + 1] = wp.where(swap, first, second)
            for i in range(SORT_NETWORK_WIDTH):
                if i < n:
                    columns[start + i] = column[i]
                    values[start + i] = value[i]
                    if i > 0 and column[i] == column[wp.max(i - 1, 0)]:
                        repeated = 1
        else:
            for e in range(start + 1, start + n):
                moving = columns[e]
                moving_value = values[e]
                place = e + 0
                while place > start:
                    before = columns[place - 1]
                    if before < moving:
                        break
                    held = values[place - 1]
                    if before == moving:
                        repeated = 1
                        if held <= moving_value:
                            break
                    columns[place] = before
                    values[place] = held
                    place -= 1
                if place != e:
                    columns[place] = moving
                    values[place] = moving_value
        if repeated != 0:
            out_repeated[0] = 1

    sort_csr_rows.__annotations__["values"] = wp.array[dtype]
    return wp.kernel(sort_csr_rows, name=f"sort_csr_rows_{dtype.__name__}")


@wp.kernel
def count_distinct_columns(
    offsets: wp.array[wp.int32], columns: wp.array[wp.int32], out_offsets: wp.array[wp.int32]
) -> None:
    # The distinct columns of each sorted row, a slot late for the scan into offsets.
    r = wp.int32(wp.tid())
    count = wp.int32(0)
    for e in range(offsets[r], offsets[r + 1]):
        if e == offsets[r] or columns[e] != columns[e - 1]:
            count += 1
    out_offsets[r + 1] = count


@wp.kernel
def merge_csr_rows(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[Any],
    merged_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[Any],
) -> None:
    # Each row of ``sort_csr_rows`` with its repeated columns summed, in ascending value order.
    r = wp.int32(wp.tid())
    place = merged_offsets[r] - 1
    for e in range(offsets[r], offsets[r + 1]):
        if e == offsets[r] or columns[e] != columns[e - 1]:
            place += 1
            out_columns[place] = columns[e]
            out_values[place] = values[e]
        else:
            out_values[place] = out_values[place] + values[e]


@wp.struct
class CsrBlock:
    """One diagonal block of ``stack_block_diagonal``: a square scalar ``float64`` CSR."""

    offsets: wp.array[wp.int32]
    columns: wp.array[wp.int32]
    values: wp.array[wp.float64]
    n_rows: wp.int32


@wp.kernel
def stack_block_diagonal(
    blocks: wp.array[CsrBlock],
    out_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
) -> None:
    # One thread per row of the block-diagonal stack of ``blocks``, copying its block's row with
    # the columns shifted by the rows above it. Each block's stored count is its own last offset,
    # read here rather than off ``nnz`` (a capacity), so a row's start needs no
    # scan and no readback: a handful of blocks, a handful of reads. The last thread also writes
    # the terminating offset.
    r = wp.int32(wp.tid())
    row_base = wp.int32(0)
    entry_base = wp.int32(0)
    b = wp.int32(0)
    while r - row_base >= blocks[b].n_rows:
        entry_base += blocks[b].offsets[blocks[b].n_rows]
        row_base += blocks[b].n_rows
        b += 1
    block = blocks[b]
    i = r - row_base
    start = block.offsets[i]
    end = block.offsets[i + 1]
    destination = entry_base + start
    out_offsets[r] = destination
    for e in range(end - start):
        out_columns[destination + e] = block.columns[start + e] + row_base
        out_values[destination + e] = block.values[start + e]
    if r == out_offsets.shape[0] - 2:
        out_offsets[r + 1] = entry_base + end


# Concrete overloads, registered at import -- rationale in ``ordito/kernels/reduce.py``. This module
# is imported by 25 kernel modules and 15 wrappers, so its rebuilds are felt widely.
#
# The index-buffer kernels fill a buffer every caller in the package allocates ``wp.int32``;
# ``wp.Int`` in their annotation is the template, not a menu. Their three wrappers
# (``array.arange``, ``arange_repeat``, ``sort_pair_indices``) expose no ``dtype=`` keyword, so this
# tuple is an exact statement of the public surface rather than a restriction of it: a second width
# belongs here only alongside a wrapper that offers one (sections 2.5 and 4.2).
#
# The two search kernels take the caller's *key* dtype, whose surface is the one
# ``sortable_dtype`` maps onto.
_INDEX_DTYPES = (wp.int32,)

# Every block type a CSR build sums over.
_CSR_VALUE_DTYPES = (wp.float32, wp.float64, wp.int32, wp.mat22d)
# Those whose rows ``sort_csr_rows`` orders by value too.
CSR_SCALAR_DTYPES = (wp.float32, wp.float64, wp.int32)
# ``isin_lookup_sorted``'s only caller is ``array.isin``, which raises on a non-integer dtype, so
# its key surface stops at the integers.
_KEY_DTYPES = (wp.int32, wp.int64, wp.uint32, wp.uint64)
# Every key dtype Warp's radix sort orders directly.
_SORT_KEY_DTYPES = (*_KEY_DTYPES, wp.float32, wp.float64)


class KernelTable(dict[Any, wp.Kernel]):
    """
    Concrete kernels by dtype key, so a wrapper hands ``wp.launch`` the kernel it already resolved.

    The base of [`OverloadTable`][ordito.kernels.array.OverloadTable], and used directly by
    ``kernels/reduce.py``, whose kernels are factory instantiations rather than ``wp.overload``
    results. The whole content of the class is what a *missing* key means: a dtype the module's
    dispatch can reach but never registered, which is a registration gap and not a slow path -- see
    [`OverloadTable`][ordito.kernels.array.OverloadTable] for what that silently costs.
    """

    def __init__(self, owner: str, entries: Mapping[Any, wp.Kernel]) -> None:
        """Key ``entries`` by dtype, naming ``owner`` in the error a missing key raises."""
        super().__init__(entries)
        self._owner = owner

    def __missing__(self, key: Any) -> wp.Kernel:
        raise KeyError(
            f"{self._owner} has no kernel registered for {key!r}; add the dtype to the owning "
            "kernel module's registration rather than launching a generic kernel, which would "
            "rebuild the whole module on first use."
        )


class OverloadTable(KernelTable):
    """
    Concrete kernel handles by dtype key, so a launch never re-infers the overload.

    ``wp.launch`` on a generic kernel runs ``infer_argument_types`` over the whole argument list
    and *then* looks the overload up, on **every** call -- and that inference is the cost, not the
    lookup. A generic launch is roughly *twice* the host cost of a concrete one, and more again
    when several parameters are generic.

    Nothing new is compiled. ``_register_overloads`` was already creating these overloads at import
    (a lazily instantiated overload rebuilds the whole module); this only keeps the ``wp.Kernel``
    that ``wp.overload`` returns instead of discarding it. The kernel source stays
    dtype-generic, so the preference for generic ``@wp.func``/kernel bodies is untouched -- what
    changes is only which object the wrapper hands ``wp.launch``.

    A missing key raises rather than falling back to the generic kernel. Falling back would work and
    would be *slow in the way registering overloads at import exists to prevent* -- the first launch
    at an unregistered dtype rebuilds the whole module, which can take a minute -- so an
    unregistered dtype is a registration gap to fix, and this turns it from a clock reading into an
    error naming the kernel.
    """

    def __init__(self, kernel: wp.Kernel, signatures: Mapping[Any, Sequence[Any]]) -> None:
        """Instantiate ``kernel``'s overloads, keyed by whatever ``signatures`` keys them by."""
        super().__init__(
            kernel.key, {key: wp.overload(kernel, list(types)) for key, types in signatures.items()}
        )


# The space-filling curves ``curve_index`` orders cells along (``voxels.space_filling_codes``,
# ``points.space_filling_order``): a warp-uniform selector, as ``ACCEL_HASHGRID`` / ``ACCEL_BVH``.
CURVE_HILBERT = wp.int32(0)
CURVE_MORTON = wp.int32(1)


@wp.func
def morton_index(cell: wp.vec3i, bits: wp.int32) -> wp.int64:
    # The Morton (Z-order) index of ``cell`` on a ``2**bits`` lattice, ``bits <= 21``: the low
    # ``bits`` bits of the three coordinates interleaved, ``x`` lowest (bit ``3 * b + axis`` holds
    # bit ``b`` of coordinate ``axis``).
    code = wp.int64(0)
    for axis in range(3):
        coordinate = wp.int64(cell[axis])
        for bit in range(bits):
            code = code | (
                ((coordinate >> wp.int64(bit)) & wp.int64(1)) << wp.int64(3 * bit + axis)
            )
    return code


@wp.func
def morton_cell(code: wp.int64, bits: wp.int32) -> wp.vec3i:
    # ``morton_index``'s inverse: the cell whose interleaved bits are ``code``.
    cell = wp.vec3i(0, 0, 0)
    for axis in range(3):
        coordinate = wp.int32(0)
        for bit in range(bits):
            if ((code >> wp.int64(3 * bit + axis)) & wp.int64(1)) != wp.int64(0):
                coordinate = coordinate | (1 << bit)
        cell[axis] = coordinate
    return cell


@wp.func
def hilbert_index(cell: wp.vec3i, bits: wp.int32) -> wp.int64:
    # The Hilbert index of ``cell`` on a ``2**bits`` lattice, ``bits <= 21``: consecutive indices
    # are face-adjacent cells, where Z-order jumps at every power-of-two boundary, so a run of
    # indices is a more compact region. Skilling's transform (2004, "Programming the Hilbert
    # curve") of the coordinates into the curve's transposed index, then its bits interleaved from
    # the top, ``x`` highest: the index ``hilbertcurve.HilbertCurve(bits, 3)`` gives.
    x = cell
    top = 1 << (bits - 1)
    # Undo excess work: from the top bit's mask down to the second lowest.
    mask = top
    while mask > 1:
        low = mask - 1
        for axis in range(3):
            if (x[axis] & mask) != 0:
                x[0] = x[0] ^ low
            else:
                swap = (x[0] ^ x[axis]) & low
                x[0] = x[0] ^ swap
                x[axis] = x[axis] ^ swap
        mask = mask >> 1
    # Gray encode.
    x[1] = x[1] ^ x[0]
    x[2] = x[2] ^ x[1]
    flip = wp.int32(0)
    mask = top
    while mask > 1:
        if (x[2] & mask) != 0:
            flip = flip ^ (mask - 1)
        mask = mask >> 1
    code = wp.int64(0)
    for level in range(bits):
        bit = bits - 1 - level
        for axis in range(3):
            code = (code << wp.int64(1)) | wp.int64(((x[axis] ^ flip) >> bit) & 1)
    return code


@wp.func
def hilbert_cell(code: wp.int64, bits: wp.int32) -> wp.vec3i:
    # ``hilbert_index``'s inverse: Skilling's transposed index read off ``code``'s interleaved bits,
    # Gray decoded, then the excess work redone from the second lowest bit up.
    x = wp.vec3i(0, 0, 0)
    for level in range(bits):
        bit = bits - 1 - level
        for axis in range(3):
            if ((code >> wp.int64(3 * bit + 2 - axis)) & wp.int64(1)) != wp.int64(0):
                x[axis] = x[axis] | (1 << bit)
    # Gray decode.
    flip = x[2] >> 1
    x[2] = x[2] ^ x[1]
    x[1] = x[1] ^ x[0]
    x[0] = x[0] ^ flip
    # Redo the excess work.
    mask = wp.int32(2)
    while mask < (1 << bits):
        low = mask - 1
        for step in range(3):
            axis = 2 - step
            if (x[axis] & mask) != 0:
                x[0] = x[0] ^ low
            else:
                swap = (x[0] ^ x[axis]) & low
                x[0] = x[0] ^ swap
                x[axis] = x[axis] ^ swap
        mask = mask << 1
    return x


@wp.func
def curve_index(cell: wp.vec3i, bits: wp.int32, curve: wp.int32) -> wp.int64:
    # ``cell``'s index along ``curve`` (``CURVE_HILBERT`` / ``CURVE_MORTON``).
    if curve == CURVE_MORTON:
        return morton_index(cell, bits)
    return hilbert_index(cell, bits)


@wp.func
def curve_cell(code: wp.int64, bits: wp.int32, curve: wp.int32) -> wp.vec3i:
    # ``curve_index``'s inverse.
    if curve == CURVE_MORTON:
        return morton_cell(code, bits)
    return hilbert_cell(code, bits)


@wp.func
def point_curve_code(
    point: wp.vec3, lower: wp.vec3, inv_extent: wp.vec3, curve: wp.int32
) -> wp.int32:
    # The 30-bit index along ``curve`` (``curve_index``) of ``point``'s cell of the 1024^3 lattice
    # over the box from ``lower`` with ``inv_extent = 1023 / (upper - lower)`` per axis (framed by
    # ``morton_frame``); a point outside the box clamps onto its face. Sorting points by it puts
    # spatial neighbours next to each other; a Hilbert run is a more compact patch than a Morton
    # one. Every point key goes through it: ``point_curve_keys`` (``_common.space_filling_order``)
    # and the kernels keying a point they form in the thread.
    q = wp.cw_mul(point - lower, inv_extent)
    cell = wp.vec3i(
        wp.int32(wp.clamp(q[0], 0.0, 1023.0)),
        wp.int32(wp.clamp(q[1], 0.0, 1023.0)),
        wp.int32(wp.clamp(q[2], 0.0, 1023.0)),
    )
    return wp.int32(curve_index(cell, 10, curve))


@wp.func
def morton_frame(corners: wp.array[wp.float32]) -> tuple[wp.vec3, wp.vec3]:
    # ``point_curve_code``'s ``(lower, inv_extent)`` from a packed box left on the device by
    # ``kernels/reduce.minmax_vec3_chunked`` (``[lower, -upper]``), so no readback sits between the
    # box reduction and the key kernel. A flat axis maps to ``0``.
    lower = wp.vec3(corners[0], corners[1], corners[2])
    extent = wp.vec3(-corners[3], -corners[4], -corners[5]) - lower
    inv_extent = wp.vec3()
    for axis in range(3):
        if extent[axis] > 0.0:
            inv_extent[axis] = 1023.0 / extent[axis]
    return lower, inv_extent


@wp.kernel
def point_curve_keys(
    points: wp.array[wp.vec3],
    corners: wp.array[wp.float32],
    curve: wp.int32,
    out_keys: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # Each point's ``point_curve_code`` over the box ``corners``, with its index, into the radix
    # sort's double-width buffers (``_common.space_filling_order``): consecutive points of the
    # sorted order are a compact patch.
    i = wp.int32(wp.tid())
    lower, inv_extent = morton_frame(corners)
    out_keys[i] = point_curve_code(points[i], lower, inv_extent, curve)
    out_order[i] = i


# The quantiles of a cloud's coordinates a lattice is placed by (``_common.robust_curve_order``),
# read off this many strided points, a power of two. A lattice over the bounding box is as fine as
# the cloud is even: a few outliers a thousand radii off, or a clump, leave most of the points in
# a handful of its cells and so in no order, and a search over runs of them reads every one.
CURVE_QUANTILES = 128


@wp.func
def strided_coordinate(points: wp.array[wp.vec3], s: wp.int32, axis: wp.int32) -> wp.float32:
    n = wp.int64(points.shape[0])
    x = points[wp.int32((wp.int64(s) * n) // wp.int64(CURVE_QUANTILES))][axis]
    return wp.where(wp.isfinite(x), x, wp.float32(0.0))


@wp.kernel
def axis_quantiles(points: wp.array[wp.vec3], out_quantiles: wp.array2d[wp.float32]) -> None:
    # Each axis's ``CURVE_QUANTILES`` strided coordinates in ascending order, a thread an entry
    # that counts its rank.
    axis, s = wp.tid()
    x = strided_coordinate(points, s, axis)
    rank = wp.int32(0)
    for t in range(CURVE_QUANTILES):
        y = strided_coordinate(points, t, axis)
        rank += wp.where(y < x or (y == x and t < s), 1, 0)
    out_quantiles[axis, rank] = x


@wp.func
def tail_share(beyond: wp.float32, spacing: wp.float32) -> wp.float32:
    # The half-line past the outermost plane, squashed into one share: half of it a ``spacing`` off.
    return wp.where(beyond > 0.0, beyond / (beyond + spacing), wp.float32(0.0))


@wp.func
def quantile_cell(quantiles: wp.array2d[wp.float32], axis: wp.int32, x: wp.float32) -> wp.int32:
    # The layer of ``x`` among ``2**10``, an equal number of them between two quantiles.
    first = wp.float32(quantiles[axis, 0])
    last = wp.float32(quantiles[axis, CURVE_QUANTILES - 1])
    spacing = (
        quantiles[axis, 3 * CURVE_QUANTILES // 4] - quantiles[axis, CURVE_QUANTILES // 4]
    ) * (wp.float32(2.0) / wp.float32(CURVE_QUANTILES))
    place = wp.float32(0.0)
    if x < first:
        place = wp.float32(1.0) - tail_share(first - x, spacing)
    elif x >= last:
        place = wp.float32(CURVE_QUANTILES) + tail_share(x - last, spacing)
    else:
        low = wp.int32(0)
        step = wp.int32(CURVE_QUANTILES // 2)
        while step > 0:
            low = wp.where(quantiles[axis, low + step] <= x, low + step, low)
            step = step // 2
        below = wp.float32(quantiles[axis, low])
        place = wp.float32(low + 1) + (x - below) / (quantiles[axis, low + 1] - below)
    return wp.int32(
        wp.clamp(
            place * (wp.float32(1024.0) / wp.float32(CURVE_QUANTILES + 1)),
            wp.float32(0.0),
            wp.float32(1023.0),
        )
    )


# Interquartile ranges past the quartiles that a trimmed lattice may reach.
CURVE_TRIM_RANGES = wp.float32(4.0)


@wp.func
def trimmed_cell(quantiles: wp.array2d[wp.float32], axis: wp.int32, x: wp.float32) -> wp.int32:
    # The layer of ``x`` among ``2**10`` of one width between the outermost quantiles that lie
    # within ``CURVE_TRIM_RANGES`` of the quartiles, but for eight a side for what is past them.
    low = wp.float32(quantiles[axis, CURVE_QUANTILES // 4])
    high = wp.float32(quantiles[axis, 3 * CURVE_QUANTILES // 4])
    reach = CURVE_TRIM_RANGES * (high - low)
    first = wp.float32(quantiles[axis, 0])
    last = wp.float32(quantiles[axis, CURVE_QUANTILES - 1])
    if reach > 0.0:
        first = wp.max(first, low - reach)
        last = wp.min(last, high + reach)
    width = (last - first) / wp.float32(1008.0)
    place = wp.float32(0.0)
    if x < first:
        place = wp.float32(8.0) * (wp.float32(1.0) - tail_share(first - x, wp.float32(8.0) * width))
    elif x > last:
        place = wp.float32(1016.0) + wp.float32(8.0) * tail_share(x - last, wp.float32(8.0) * width)
    elif width > 0.0:
        place = wp.float32(8.0) + (x - first) / width
    return wp.int32(wp.clamp(place, wp.float32(0.0), wp.float32(1023.0)))


@wp.func
def trimmed_curve_code(
    point: wp.vec3, quantiles: wp.array2d[wp.float32], curve: wp.int32
) -> wp.int32:
    # ``point_curve_code`` over the trimmed lattice (``_common.axis_quantiles``).
    cell = wp.vec3i(
        trimmed_cell(quantiles, 0, point[0]),
        trimmed_cell(quantiles, 1, point[1]),
        trimmed_cell(quantiles, 2, point[2]),
    )
    return wp.int32(curve_index(cell, 10, curve))


@wp.kernel
def point_quantile_curve_keys(
    points: wp.array[wp.vec3],
    quantiles: wp.array2d[wp.float32],
    even: wp.int32,
    out_keys: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # ``point_curve_keys`` along the Hilbert curve of the quantiles' lattice, or of the trimmed one.
    i = wp.int32(wp.tid())
    p = points[i]
    if even != 0:
        cell = wp.vec3i(
            quantile_cell(quantiles, 0, p[0]),
            quantile_cell(quantiles, 1, p[1]),
            quantile_cell(quantiles, 2, p[2]),
        )
        out_keys[i] = wp.int32(hilbert_index(cell, 10))
    else:
        out_keys[i] = trimmed_curve_code(p, quantiles, CURVE_HILBERT)
    out_order[i] = i


@wp.kernel(enable_backward=False)
def count_long_steps(
    points: wp.array[wp.vec3], samples: wp.int32, out_count: wp.array[wp.float32]
) -> None:
    # How scattered the order of ``points`` is, for ``_common.search_order``: one block takes
    # ``samples`` points spread over the array and counts those whose step to the next point is
    # longer than an eighth of the way to the point half the array away (a stand-in for a random
    # partner). A scan or a mesh's vertices step to a neighbour and count a few in ten (the jumps
    # between scan lines); a scrambled order counts nearly all. Lanes stride the samples by
    # ``wp.block_dim()`` (the CPU's one lane takes them all); ``points`` has at least two entries.
    # The count is stored as a ``float32`` (exact below 2^24) so it can share a buffer with a
    # cloud's box (``_common.bounds_and_search_order``).
    _block, lane = wp.tid()
    n = points.shape[0]
    count = wp.int32(0)
    for s in range(lane, samples, wp.block_dim()):
        i = wp.int32((wp.int64(s) * wp.int64(n - 1)) // wp.int64(samples))
        here = points[i]
        step = wp.length_sq(points[i + 1] - here)
        reach = wp.length_sq(points[(i + n // 2) % n] - here)
        count += wp.where(step * wp.float32(64.0) > reach, 1, 0)
    total = wp.tile_sum(wp.tile(count))[0]
    if lane == 0:
        out_count[0] = wp.float32(total)


@wp.func
def ordered_item(order: wp.array[wp.int32], tid: wp.int32) -> wp.int32:
    # The item thread ``tid`` takes: ``order[tid]``, or ``tid`` itself when ``order`` is empty
    # (``None`` at the launch), so one kernel serves an ordered and an index-order launch.
    if order.shape[0] == 0:
        return tid
    return order[tid]


# Threads a register-blocked ``(item, slice)`` reduction must still launch after grouping its outer
# items (``RegisterBlockedTable.launch_shape``). Grouping ``width`` items per thread divides the
# grid by ``width``, so past this floor a wider group trades occupancy for traffic it no longer
# needs to save (a fixed ``width = 8`` cost a 36 k-point cloud 0.82x).
REGISTER_BLOCK_MIN_THREADS = 1 << 17


class RegisterBlockedTable(KernelTable):
    """
    Register-blocked instantiations of one ``(item, slice)`` reduction, keyed by items per thread.

    The four strided slice reductions that reduce several outer items per thread from registers
    (``points.hull_support_extremes``, ``bounds.oriented_box_extents``,
    ``proximity.winding_number_tiled``, ``visibility.support_argmax_sliced``) launch thread ``(b,
    j)`` over items ``b * width ..`` and slice ``j``. Which width a launch takes is one rule for all
    four, held here: the widest that still leaves ``REGISTER_BLOCK_MIN_THREADS`` threads, else the
    narrowest.
    """

    def __init__(
        self, owner: str, factory: Callable[[int], wp.Kernel], widths: Sequence[int]
    ) -> None:
        """Build ``factory(width)`` for every entry of ``widths``, kept widest first."""
        super().__init__(owner, {w: factory(w) for w in sorted(widths, reverse=True)})

    def launch_shape(self, n_items: int, n_slices: int) -> tuple[wp.Kernel, tuple[int, int]]:
        """Return the kernel and ``(n_groups, n_slices)`` grid for ``n_items`` items."""
        widths = list(self)
        for width in widths:
            n_groups = -(-n_items // width)
            if n_groups * n_slices >= REGISTER_BLOCK_MIN_THREADS or width == widths[-1]:
                return self[width], (n_groups, n_slices)
        raise KeyError(f"{self._owner} has no register-blocked kernel")

    @staticmethod
    def slice_count(
        n_elements: int,
        n_items: int,
        items_per_slice: int,
        *,
        min_slice: int,
        fill_threads: int,
        device: wp.Device,
    ) -> int:
        """
        Return the slice count for reducing ``n_elements`` once per each of ``n_items`` items.

        ``items_per_slice`` elements a slice, unless that leaves a CUDA grid of ``n_items x
        n_slices`` short of ``fill_threads`` threads: then more slices, none shorter than
        ``min_slice`` elements. Few outer items (a refinement round's frames, a handful of
        winding-number queries or escaped rays) otherwise launch a few thousand threads that each
        walk a long slice. The CPU device runs threads one after another, so it keeps the plain
        slice. The target and floor are each kernel's own optimum: a target past it re-slices a
        grid that was already full and costs up to 2x (the support arg-max over 437 k points at
        eight rays, ``1 << 17`` threads).
        """
        n_slices = max(1, -(-n_elements // items_per_slice))
        if device.is_cuda:
            starved = min(-(-fill_threads // n_items), -(-n_elements // min_slice))
            n_slices = max(n_slices, starved)
        return n_slices


# The conversions ``array.copyto`` launches from this module, keyed ``(source, target)``: the pairs
# the package reaches most (the masks every compaction widens, the ``float32`` areas an energy or
# mass assembly promotes, the narrowing back to a mask, the ``float64`` smoothing seams). They are
# built at import with the module; every other pair is ``cast_kernel``'s, below.
# ``(wp.bool, wp.int32)`` is ``bool_flags`` itself -- identical bytes, one kernel.
ASTYPE = KernelTable(
    "astype",
    {
        (wp.bool, wp.int32): bool_flags,
        (wp.int32, wp.bool): _astype_kernel("astype_int32_bool", wp.int32, wp.bool),
        (wp.int32, wp.float32): _astype_kernel("astype_int32_float32", wp.int32, wp.float32),
        (wp.float32, wp.float64): _astype_kernel("astype_float32_float64", wp.float32, wp.float64),
        # The widening and narrowing seams around every ``float64`` smoothing solve
        # (``smoothing._as_vec3d`` / ``_as_vec3``), each called once or twice per smoothing call.
        (wp.vec3, wp.vec3d): _astype_kernel("astype_vec3_vec3d", wp.vec3, wp.vec3d),
        (wp.vec3d, wp.vec3): _astype_kernel("astype_vec3d_vec3", wp.vec3d, wp.vec3),
    },
)

_CAST_KERNELS: dict[tuple[Any, Any], wp.Kernel] = {}


def cast_kernel(source: Any, target: Any) -> wp.Kernel:
    """
    Return the concrete ``out[i] = target(values[i])`` kernel for one dtype pair.

    A pair in ``ASTYPE`` is that table's kernel. Any other is built on first use, once per process,
    in a module of its own (``module="unique"``). The own module is the point: adding a kernel to a
    module after it has loaded changes its hash and rebuilds every kernel in it, so a pair built
    lazily into this module would recompile ``kernels/array``, and launching
    ``wp.utils.array_cast``'s ``Any``-generic kernel at a new pair recompiles all of
    ``warp.utils`` for the same reason. A one-kernel module compiles in
    isolation and is cached on disk like any other.
    """
    kernel = ASTYPE.get((source, target)) or _CAST_KERNELS.get((source, target))
    if kernel is None:
        name = f"cast_{wp.types.type_repr(source)}_{wp.types.type_repr(target)}"
        kernel = _astype_kernel(name, source, target, own_module=True)
        _CAST_KERNELS[source, target] = kernel
    return kernel


# The concrete handles ``wp.overload`` hands back, keyed by the caller's dtype -- see
# [`OverloadTable`][ordito.kernels.array.OverloadTable] for why a wrapper launches through these
# rather than through the generic kernel above it. Declared here so a type checker sees them at
# module scope; ``_register_overloads`` fills them in at import.
ARANGE: OverloadTable
ARANGE_AFFINE: OverloadTable
ARANGE_REPEAT: OverloadTable
SORT_PAIR_INDICES: OverloadTable
KEYS_AND_IDENTITY: OverloadTable
ISIN_MARK_TABLE: OverloadTable
ISIN_LOOKUP_MASK: OverloadTable
ISIN_LOOKUP_SORTED: OverloadTable
SORT_ROWS_INSERTION: OverloadTable
COO_KEYS_NONZERO: OverloadTable
CSR_NONZERO_RUN_FLAGS: OverloadTable
CSR_FROM_FLAGGED_RUNS: OverloadTable
CSR_FROM_COO_KEYS_SERIAL: OverloadTable
SCATTER_CSR_ENTRIES: OverloadTable
SCATTER_TRANSPOSED_ENTRIES: OverloadTable
SORT_CSR_ROWS: dict[type, wp.Kernel]
MERGE_CSR_ROWS: OverloadTable


def _register_overloads() -> None:
    """Instantiate every concrete overload of this module's generic kernels."""
    global ARANGE, ARANGE_AFFINE, ARANGE_REPEAT, SORT_PAIR_INDICES, KEYS_AND_IDENTITY
    global ISIN_MARK_TABLE, ISIN_LOOKUP_MASK, ISIN_LOOKUP_SORTED, SORT_ROWS_INSERTION
    global COO_KEYS_NONZERO, CSR_NONZERO_RUN_FLAGS, CSR_FROM_FLAGGED_RUNS, CSR_FROM_COO_KEYS_SERIAL
    global SCATTER_CSR_ENTRIES, SCATTER_TRANSPOSED_ENTRIES, SORT_CSR_ROWS, MERGE_CSR_ROWS
    ARANGE = OverloadTable(arange, {d: [wp.array[d]] for d in _INDEX_DTYPES})
    ARANGE_AFFINE = OverloadTable(arange_affine, {d: [d, d, wp.array[d]] for d in _INDEX_DTYPES})
    ARANGE_REPEAT = OverloadTable(arange_repeat, {d: [d, wp.array[d]] for d in _INDEX_DTYPES})
    SORT_PAIR_INDICES = OverloadTable(
        sort_pair_indices, {d: [d, d, wp.array[d]] for d in _INDEX_DTYPES}
    )
    # Every key dtype Warp's radix sort orders directly: ``sort_and_argsort``'s keys, and the
    # sorted ``grouping.unique_1d``'s.
    KEYS_AND_IDENTITY = OverloadTable(
        keys_and_identity,
        {d: [wp.array[d], wp.array[d], wp.array[wp.int32]] for d in _SORT_KEY_DTYPES},
    )
    ISIN_MARK_TABLE = OverloadTable(
        isin_mark_table, {d: [wp.array[d], d, d, wp.array[wp.bool]] for d in _KEY_DTYPES}
    )
    ISIN_LOOKUP_MASK = OverloadTable(
        isin_lookup_mask,
        {d: [wp.array[d], d, d, wp.array[wp.bool], wp.array[wp.bool]] for d in _KEY_DTYPES},
    )
    ISIN_LOOKUP_SORTED = OverloadTable(
        isin_lookup_sorted, {d: [wp.array[d], wp.array[d], wp.array[wp.bool]] for d in _KEY_DTYPES}
    )
    # ``sort_rows_insertion`` sorts a rank-2 table in place. Its only caller is ``array.sort_rows``,
    # so the set is that wrapper's annotation, ``Array2dInt32 | Array2dFloat32``. A ``wp.float64``
    # entry here would make the accepted dtypes depend on the row width: this kernel is generic, so
    # a float64 table would sort silently while the wide-row fallback (``segmented_sort_pairs``,
    # int32/float32 keys only) raised from inside Warp. ``sort_rows`` rejects the dtype up front and
    # this set matches it.
    SORT_ROWS_INSERTION = OverloadTable(
        sort_rows_insertion, {d: [wp.array2d[d]] for d in (wp.int32, wp.float32)}
    )
    # The value types a CSR assembly reaches: the scalar operators in either precision, the
    # connection Laplacian's ``mat22d`` blocks, and ``index_sparse``'s documented integer data.
    COO_KEYS_NONZERO = OverloadTable(
        coo_keys_nonzero,
        {
            d: [
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[d],
                wp.int32,
                wp.int32,
                d,
                wp.array[wp.uint64],
                wp.array[wp.int32],
            ]
            for d in _CSR_VALUE_DTYPES
        },
    )
    CSR_NONZERO_RUN_FLAGS = OverloadTable(
        csr_nonzero_run_flags,
        {
            d: [
                wp.array[wp.uint64],
                wp.array[wp.int32],
                wp.array[d],
                wp.uint64,
                d,
                wp.array[wp.int32],
            ]
            for d in _CSR_VALUE_DTYPES
        },
    )
    CSR_FROM_FLAGGED_RUNS = OverloadTable(
        csr_from_flagged_runs,
        {
            d: [
                wp.array[wp.uint64],
                wp.array[wp.int32],
                wp.array[d],
                wp.array[wp.int32],
                wp.uint64,
                wp.int32,
                wp.uint64,
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[d],
            ]
            for d in _CSR_VALUE_DTYPES
        },
    )
    SCATTER_CSR_ENTRIES = OverloadTable(
        scatter_csr_entries,
        {
            d: [
                wp.int32,
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.int32,
                wp.int32,
                wp.int32,
                wp.array[d],
                d,
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[d],
            ]
            for d in CSR_SCALAR_DTYPES
        },
    )
    SCATTER_TRANSPOSED_ENTRIES = OverloadTable(
        scatter_transposed_entries,
        {
            d: [
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[d],
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[d],
            ]
            for d in CSR_SCALAR_DTYPES
        },
    )
    SORT_CSR_ROWS = {d: _sort_csr_rows(d) for d in CSR_SCALAR_DTYPES}
    MERGE_CSR_ROWS = OverloadTable(
        merge_csr_rows,
        {
            d: [
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[d],
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[d],
            ]
            for d in CSR_SCALAR_DTYPES
        },
    )
    CSR_FROM_COO_KEYS_SERIAL = OverloadTable(
        csr_from_coo_keys_serial,
        {
            d: [
                wp.array[wp.uint64],
                wp.array[wp.int32],
                wp.array[d],
                wp.uint64,
                d,
                wp.int32,
                wp.int32,
                wp.uint64,
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[d],
            ]
            for d in _CSR_VALUE_DTYPES
        },
    )


_register_overloads()


# The set bits of a word in one instruction: the SWAR sequence it replaced cost the octree sweeps,
# which rank eight cells a row. This native predates Warp 1.19 becoming the floor; ``wp.bit_count``
# arrived in Warp 1.19 and could replace it now, once priced.
_NATIVE_POPCOUNT = """
#if defined(__CUDA_ARCH__)
return __popc(x);
#else
return __builtin_popcount(x);
#endif
"""


@wp.func_native(_NATIVE_POPCOUNT)
def native_popcount32(x: wp.uint32) -> wp.int32: ...


@wp.func
def popcount32(x: wp.uint32) -> wp.int32:
    # Set bits of ``x``: a ``wp.func`` over the native, so ``wp.map`` and ``wp.tile_map`` take it.
    return native_popcount32(x)


# The lowest and highest set bit of a non-zero ``uint64`` word, one instruction each.
_LOWEST_BIT64 = """
#if defined(__CUDA_ARCH__)
return __ffsll((long long)x) - 1;
#else
return __builtin_ctzll(x);
#endif
"""

_HIGHEST_BIT64 = """
#if defined(__CUDA_ARCH__)
return 63 - __clzll((long long)x);
#else
return 63 - __builtin_clzll(x);
#endif
"""


@wp.func_native(_LOWEST_BIT64)
def lowest_bit64(x: wp.uint64) -> wp.int32: ...


@wp.func_native(_HIGHEST_BIT64)
def highest_bit64(x: wp.uint64) -> wp.int32: ...


@wp.func
def popcount_below(word: wp.uint32, bit: wp.int32) -> wp.int32:
    # Set bits of ``word`` below bit ``bit`` (0-31): a position's rank within its word, the step
    # every ranked-bitmask lookup adds to its word's rank.
    return native_popcount32(word & ((wp.uint32(1) << wp.uint32(bit)) - wp.uint32(1)))


@wp.func
def bit_is_set(words: wp.array[wp.uint32], p: wp.int32) -> wp.bool:
    # Bit ``p`` of a bitmask, 32 bits to a ``uint32`` word.
    return (words[p >> 5] >> wp.uint32(p & 31)) & wp.uint32(1) != wp.uint32(0)


@wp.func
def set_bit(words: wp.array[wp.uint32], p: wp.int32):
    # Set bit ``p`` of a bitmask by one ``atomic_or``, for scattered bits mostly on distinct words;
    # ``store_counted_ballot_bit`` where thread ``p`` owns bit ``p``.
    wp.atomic_or(words, p >> 5, wp.uint32(1) << wp.uint32(p & 31))


@wp.func
def bit_rank(words: wp.array[wp.uint32], word_ranks: wp.array[wp.int32], p: wp.int32) -> wp.int32:
    # Set bits ahead of bit ``p``: ``word_ranks`` is the inclusive scan of the words' set-bit
    # counts (``popcount32`` mapped over ``words``), so this is the exclusive scan of the bits a
    # 0/1 ``int32`` table would hold, at a 32nd of its memory.
    word = words[p >> 5]
    return word_ranks[p >> 5] - native_popcount32(word) + popcount_below(word, p & 31)


@wp.func
def bit_slot(
    words: wp.array[wp.uint32], word_ranks: wp.array[wp.int32], p: wp.int32
) -> tuple[wp.int32, wp.bool]:
    # ``scanned_count`` over a ranked bitmask: bit ``p``'s compacted slot (``bit_rank``) and whether
    # it is set, from one load of its word.
    word = words[p >> 5]
    below = word_ranks[p >> 5] - native_popcount32(word) + popcount_below(word, p & 31)
    return below, (word >> wp.uint32(p & 31)) & wp.uint32(1) != wp.uint32(0)


# ``wp.map`` has the same lazy-instantiation property ``_register_overloads`` exists for, and the
# same fix: a ``wp.map(op, ...)`` call generates a module named ``map_<unqualified op name>``, each
# distinct *call signature* forks its hash, and a module's hash covers the kernels instantiated in
# it. Declaring the signatures up front with ``return_kernel=True`` reaches the final module
# directly for milliseconds of import. The chain is order-dependent, so this is a developer-loop
# tax rather than a one-time install cost.
#
# **The fork axis is not only the dtype, and that is the part that is not guessable.**
# ``warp._src.utils.map`` keys its cache on ``(is_array, type(input).__name__, dtype, ndim,
# broadcast_mask)`` per input, where ``broadcast_mask`` is ``tuple(d == 1 for d in shape)``. Three
# things fork a module that a dtype census cannot see: a **length-1** array (the commonest axis in
# the tree -- it is how every reduction-into-a-scalar wrapper calls ``wp.map``); an
# **``indexedarray``**, i.e. a Python-scope gather view; and the **rank**.
#
# **The table is what the wrappers' dispatch reaches, not what the ops admit** (no speculative
# generality). Generate it by monkeypatching ``wp.map`` over a full ``tests/`` run and recording
# Warp's own cache key, so a new signature is a measurement rather than a guess; only ops that
# actually fork are listed. **The gate is the load count**: distinct
# ``(map_* module, hash, device, block_dim)`` loads against distinct ``(module, device, block_dim)``
# pairs, whose floor is one module per op per device. A non-zero excess names the op that reopened
# a chain.
#
# **Placement is decided by the shape of the imports.** Several of the longest chains are Warp
# *builtins*, so one generated module is shared across several wrapper modules and every
# declaration for it must run before the *first* launch from any of them; those live here, because
# this module is reached first. Ops belonging to a single kernel module are declared at that
# module's own bottom — they *cannot* be declared here, since those modules import this one.
#
# One cost that looks like a regression and is not: the first ``wp.zeros`` below forces
# ``wp.init()``, so ``import ordito.kernels.array`` alone gets much slower. A process that imports
# a wrapper *and does one call* is unchanged, and ``import ordito`` is untouched because PEP 562
# keeps it from importing any of this.


def map_probe(dtype: type) -> wp.array:
    """Build a zero-length host array: the cheapest stand-in for a dense ``wp.map`` input."""
    # The generated module is keyed by dtype, rank and broadcast mask, not by device or by length,
    # so nothing needs allocating on an accelerator to declare a signature.
    return wp.zeros(0, dtype=dtype, device="cpu")


def map_probe_single(dtype: type) -> wp.array:
    """Build a length-1 host array, whose broadcast mask is its own ``wp.map`` cache key."""
    return wp.zeros(1, dtype=dtype, device="cpu")


def map_probe_gathered(dtype: type) -> wp.indexedarray:
    """Build a Python-scope gather view, whose array *kind* is part of the ``wp.map`` key."""
    return map_probe(dtype)[wp.zeros(0, dtype=wp.int32, device="cpu")]


def declare_map_signatures(
    signatures: Sequence[tuple[Any, tuple[Any, ...], Any | Sequence[Any]]],
) -> None:
    """
    Pre-declare ``wp.map`` call signatures so their generated module is built once, not per fork.

    Each entry is ``(op, inputs, out_dtype)``, where ``out_dtype`` is one dtype or a sequence of
    them for a multi-output ``@wp.func``. See the comment above for why a kernel module needs this
    at all, how the table is derived, and what forks a ``map_*`` module; call it from a
    ``_declare_map_kernels()`` at the bottom of the module that owns the ops.

    The output *dtype* is declared rather than an output array because ``wp.map`` validates the
    destination's shape against the broadcast result of the inputs, so a row built from
    [`map_probe_single`][ordito.kernels.array.map_probe_single] inputs needs a length-1
    destination and one built from [`map_probe`][ordito.kernels.array.map_probe] needs a
    zero-length one -- a distinction with no bearing on the signature being declared, and one that
    raises ``TypeError`` at import if a table row gets it wrong. Deriving it here removes the trap.
    """
    for op, inputs, out_dtype in signatures:
        # ``wp.indexedarray`` (a Python-scope gather view, from ``map_probe_gathered``) is not a
        # ``wp.array`` subclass -- checked directly, both derive from a common ``Array`` base but
        # neither from the other -- so a length check against ``wp.array`` alone silently drops a
        # gathered operand. Every row declared here today pairs a gathered operand with a bare
        # scalar, so the omission has never mattered (an all-gathered or gathered-plus-single row
        # would infer length 0 regardless of the gathered view's real length); include both kinds so
        # the next such row is not the one that finds it.
        arrays = [value for value in inputs if isinstance(value, (wp.array, wp.indexedarray))]
        length = 1 if arrays and all(value.shape[0] == 1 for value in arrays) else 0
        dtypes = out_dtype if isinstance(out_dtype, (list, tuple)) else [out_dtype]
        outputs = [wp.zeros(length, dtype=dtype, device="cpu") for dtype in dtypes]
        wp.map(op, *inputs, out=outputs if len(outputs) > 1 else outputs[0], return_kernel=True)


# ``ordito.precompile`` compiles every module ordito launches into Warp's kernel cache without
# running a workload, so it has to know what a run would load. Importing ``ordito.kernels`` creates
# most of it: every kernel module, the overloads each ``_register_overloads`` registers and the
# ``wp.map`` signatures each ``_declare_map_kernels`` declares. Two things only a launch reveals are
# declared through the pair below instead.
#
# * **Launch widths.** Warp builds a module once per ``block_dim`` it is launched at
#   (``Module.load(device, block_dim)``), and the width is part of the module hash: a module
#   launched tiled at ``TILE_1D`` and plainly at its default 256 is two CUDA builds.
#   ``declare_block_dims`` records every width besides the module's default (a ``module="unique"``
#   kernel is keyed by itself, being its own module). A kernel module declares the widths its own
#   constants name, in a ``_declare_block_dims()`` at its bottom; a wrapper declares a width it
#   owns, or takes from a kernel module other than the launched kernel's, beside that constant. A
#   width chosen at run time declares every value it can take. The CPU device loads every module
#   at width 1, so this is CUDA's alone.
# * **Kernels made on first use** (``cast_kernel``'s pairs, ``int_vector_scan_kernels``, a
#   ``wp.map`` op reached at one signature, which no import-time table declares because it never
#   forks a module): ``declare_lazy_kernels`` records a function creating the ones ordito itself
#   reaches. ``ordito.precompile`` calls them; a plain import does not, so they cost it nothing. A
#   lazy kernel must live in a module of its own (or be a ``wp.map``, whose module is its op's):
#   added to a module that already exists, it would change that module's hash in the precompiling
#   process and not in the one that launches.
#
# The gate is the census (``benchmarks/census.py``): it records the identifier of every module a run
# loads and fails on one ``ordito.precompile.kernel_variants`` does not produce.
LAUNCH_BLOCK_DIMS: dict[str, set[int]] = {}
LAZY_KERNEL_BUILDS: list[Callable[[], object]] = []
# Modules compiled for a caller's own ``@wp.func`` (a level set's signed distance function):
# ``ordito.precompile`` cannot know them, so the census's precompile check skips their names.
USER_FUNCTION_MODULES: set[str] = set()


def declare_block_dims(owner: object, block_dims: Sequence[int]) -> None:
    """Record the CUDA launch widths a module is loaded at besides its default, for precompiling."""
    # ``owner`` is a Warp module's name, or a kernel, which names its module.
    name = owner if isinstance(owner, str) else owner.module.name
    LAUNCH_BLOCK_DIMS.setdefault(name, set()).update(int(block_dim) for block_dim in block_dims)


def declare_lazy_kernels(build: Callable[[], object]) -> Callable[[], object]:
    """Record a function creating kernels ordito makes on first use, for precompiling."""
    LAZY_KERNEL_BUILDS.append(build)
    return build


def _declare_map_kernels() -> None:
    """Declare the Warp builtins the tree forks, plus this module's own mapped ``@wp.func``s."""
    dense, single = map_probe, map_probe_single
    declare_map_signatures(
        [
            # --- Warp builtins: one generated module each, shared across every wrapper that
            # maps them, which is why they are declared here and not per wrapper.
            (wp.add, (dense(wp.int32), dense(wp.int32)), wp.int32),
            (wp.add, (dense(wp.int32), wp.int32(1)), wp.int32),
            (wp.add, (single(wp.int32), single(wp.int32)), wp.int32),
            (wp.div, (dense(wp.float32), dense(wp.float32)), wp.float32),
            (wp.div, (dense(wp.float32), wp.float32(1)), wp.float32),
            (wp.div, (dense(wp.mat33), wp.float32(1)), wp.mat33),
            (wp.div, (single(wp.mat33), wp.float32(1)), wp.mat33),
            (wp.div, (dense(wp.vec3), dense(wp.float32)), wp.vec3),
            (wp.div, (dense(wp.vec3), wp.float32(1)), wp.vec3),
            (wp.div, (single(wp.vec3), wp.float32(1)), wp.vec3),
            (wp.length, (dense(wp.vec2d),), wp.float64),
            (wp.length, (single(wp.vec2d),), wp.float64),
            (wp.length, (dense(wp.vec3),), wp.float32),
            (wp.mul, (dense(wp.float32), wp.float32(1)), wp.float32),
            (wp.neg, (dense(wp.float32),), wp.float32),
            (wp.neg, (dense(wp.float64),), wp.float64),
            (wp.neg, (dense(wp.vec3),), wp.vec3),
            (wp.normalize, (dense(wp.vec3),), wp.vec3),
            (wp.normalize, (single(wp.vec3),), wp.vec3),
            (wp.sub, (dense(wp.float32), wp.float32(1)), wp.float32),
            (wp.sub, (dense(wp.float64), wp.float64(1)), wp.float64),
            (wp.sub, (dense(wp.int32), dense(wp.int32)), wp.int32),
            # --- This module's own mapped ``@wp.func``s. Every scalar argument is spelled
            # with an explicit constructor because a bare Python int at a ``wp.map`` scalar
            # infers ``wp.int32`` whatever the mapped function's own dtype is.
            (
                is_close_scalar,
                (dense(wp.float32), dense(wp.float32), wp.float32(1), wp.float32(1)),
                wp.bool,
            ),
            (
                is_close_scalar,
                (dense(wp.float64), dense(wp.float64), wp.float64(1), wp.float64(1)),
                wp.bool,
            ),
            (
                is_close_vec3,
                (dense(wp.vec3), dense(wp.vec3), wp.float32(1), wp.float32(1)),
                wp.bool,
            ),
            (
                is_close_vec3,
                (single(wp.vec3), single(wp.vec3), wp.float32(1), wp.float32(1)),
                wp.bool,
            ),
            (nonzero_flag, (dense(wp.float32),), wp.int32),
            (nonzero_flag, (dense(wp.int32),), wp.int32),
            (nonzero_flag, (dense(wp.int8),), wp.int32),
            (popcount32, (dense(wp.uint32),), wp.int32),
        ]
    )


_declare_map_kernels()


@wp.func
def lowbias32(x: wp.uint32) -> wp.uint32:
    # The ``lowbias32`` finalizer: a **bijection** on uint32 whose output is decorrelated from its
    # input. Two properties, and the tree needs both.
    #
    # *Bijective*, so distinct inputs never collide: a priority drawn as ``lowbias32(index)`` is a
    # strict total order on the indices with no tie to break, which is what
    # ``polyline.ear_outranks`` relies on (its index tiebreak is dead code kept only in case the
    # mixer is ever swapped).
    #
    # *Decorrelating*, and this is load-bearing for any parallel independent-set pass.
    # ``edges_unique`` orders edges lexicographically by endpoint index, which on a structured mesh
    # is spatially *monotone*, and a monotone key field has essentially one local minimum -- so a
    # min-key lock commits a single winner per pass however many candidates there are. Hashing the
    # index restores the expected ~candidates/valence. Locking by a smoothly graded *cost* field
    # instead has the same defect, for the same reason.
    #
    # For a random order that a caller can *vary*, use ``random_priorities`` instead: it takes a
    # seed. This one is a pure function of the index, so it needs no state and is reproducible
    # across runs and across launches -- which is why the collapse pass can recompute a lock key in
    # a later kernel instead of storing it.
    x = (x ^ (x >> wp.uint32(16))) * wp.uint32(0x7FEB352D)
    x = (x ^ (x >> wp.uint32(15))) * LOWBIAS32_MULTIPLIER
    return x ^ (x >> wp.uint32(16))


@wp.func
def splitmix64_finalize(x: wp.uint64) -> wp.uint64:
    # The ``splitmix64`` finalizer: a bijection of 64-bit words that spreads every input bit over
    # the output, for hash slots and words that must look independent.
    x = (x ^ (x >> wp.uint64(30))) * wp.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> wp.uint64(27))) * wp.uint64(0x94D049BB133111EB)
    return x ^ (x >> wp.uint64(31))


@wp.func
def pack_directed_key(a: wp.int32, b: wp.int32, base: wp.uint64) -> wp.uint64:
    """Key of directed pair ``(a, b)``; ``(a, b)`` and ``(b, a)`` get different keys."""
    return wp.uint64(wp.uint32(a)) + wp.uint64(wp.uint32(b)) * base


@wp.func
def pack_edge_key(u: wp.int32, v: wp.int32, base: wp.uint64) -> wp.uint64:
    """Key of undirected edge (u, v); matches ``pack_indices`` for a sorted 2-index row."""
    return pack_directed_key(wp.min(u, v), wp.max(u, v), base)


@wp.func
def pack_index_triple(a: wp.int32, b: wp.int32, c: wp.int32, base: wp.uint64) -> wp.uint64:
    """Key ``grouping.pack_indices`` gives the three-column row ``(a, b, c)``, from registers."""
    # For a caller holding the row in registers -- ``pack_triangle_key`` below, and
    # ``kernels/remesh.py``'s cluster cell and face keys -- which would otherwise write an
    # ``(n, 3)`` table only for the packing to read. The digits are those of
    # ``grouping.pack_index_digit``; modular arithmetic makes the two groupings bit-identical.
    return pack_directed_key(a, b, base) + wp.uint64(wp.uint32(c)) * base * base


@wp.func
def pack_triangle_key(a: wp.int32, b: wp.int32, c: wp.int32, base: wp.uint64) -> wp.uint64:
    """Key of unoriented triangle ``(a, b, c)``: ``pack_indices`` of its sorted 3-index row."""
    s0, s1, s2 = sort3(a, b, c)
    return pack_index_triple(s0, s1, s2, base)


@wp.func
def unpack_edge_key(key: wp.uint64, base: wp.uint64) -> tuple[wp.int32, wp.int32]:
    """Endpoints ``(lo, hi)`` of a ``pack_edge_key`` key, min first as it was packed."""
    # Beside its inverse rather than at the one call site, because the packing is a *convention*
    # shared by ``face_edge_keys``, ``begin_decimation_pass`` and ``grouping.hash_indices_rows``: a
    # caller that recovers the endpoints by open-coding the divmod is one that can drift from it
    # silently.
    return wp.int32(key % base), wp.int32(key // base)


@wp.func
def complement_rank_index(index: wp.int32) -> wp.uint32:
    # ``index`` complemented within int32 so that a *smaller* index compares *larger* once packed
    # into the low half of a rank key. Shared by ``pack_farthest_key`` and ``pack_ranked_key``'s low
    # half, and by ``unpack_ranked_index``'s inverse -- the complement is its own inverse (comparing
    # ``INT32_MAX_CONSTANT`` on both sides), so one function serves both directions rather than the
    # same expression appearing three times.
    return wp.uint32(INT32_MAX_CONSTANT - index)


# ``wp.atomic_min`` / ``wp.atomic_max`` behind a plain read: a value the slot already beats
# strictly cannot change it, so it takes no atomic. Many threads lowering one address otherwise
# serialize on it even when nearly every bid loses. Within a launch whose only writes to the slot
# are these atomics the slot moves one way, so a stale read holds a value the slot has since
# beaten or met, and costs at most an atomic that loses; the result is the bare atomic's. The test
# is "already strictly better", not "the value improves": a float atomic is an ``fmin`` / ``fmax``,
# which replaces a stored NaN and may swap ``+0.0`` and ``-0.0``, and neither passes a strict
# comparison, so those still take the atomic and keep its bits. Returns whether the atomic was
# taken, for a caller whose follow-up work is gated on the same test.
@wp.func
def atomic_min_unless_below(values: wp.array[Any], index: wp.int32, value: Any) -> wp.bool:
    if values[index] < value:
        return False
    wp.atomic_min(values, index, value)
    return True


@wp.func
def atomic_max_unless_above(values: wp.array[Any], index: wp.int32, value: Any) -> wp.bool:
    # ``atomic_min_unless_below`` mirrored.
    if values[index] > value:
        return False
    wp.atomic_max(values, index, value)
    return True


# A slot in an append-only list whose length is ``counter[index]``: on CUDA one ``atomicAdd`` per
# warp reserves every converged lane's slot (the lowest active lane adds the lane count, and each
# lane takes its rank among the active ones), the CPU device takes one atomic per call. Slots come
# in arrival order, so only a list whose order decides nothing may use it. Every lane of a warp
# appending to one counter is the case it exists for: the convex hull's first pass keeps most of a
# 14 M-point cloud and appended through a single address.
_APPEND_SLOT = """
#if defined(__CUDA_ARCH__)
const unsigned active = __activemask();
const unsigned lane = threadIdx.x & 31u;
const int leader = __ffs(active) - 1;
int base = 0;
if ((int)lane == leader) {
    base = wp::atomic_add(
        wp::data_at_byte_offset(counter, wp::byte_offset(counter, index)), (int)__popc(active));
}
base = __shfl_sync(active, base, leader);
return base + (int)__popc(active & ((1u << lane) - 1u));
#else
return wp::atomic_add(wp::data_at_byte_offset(counter, wp::byte_offset(counter, index)), 1);
#endif
"""


@wp.func_native(_APPEND_SLOT)
def append_slot(counter: wp.array[wp.int32], index: wp.int32) -> wp.int32: ...


# ``append_slot`` for the lanes whose ``flag`` is set, ``-1`` for the others, called by every lane
# without a branch: the warp's flags are one ballot, so the reservation need not wait on a branch
# taken first, and two appends in a row overlap.
_APPEND_SLOT_IF = """
#if defined(__CUDA_ARCH__)
const unsigned active = __activemask();
const unsigned wanted = __ballot_sync(active, flag != 0);
const unsigned lane = threadIdx.x & 31u;
const int leader = __ffs(active) - 1;
int base = 0;
if ((int)lane == leader && wanted != 0u) {
    base = wp::atomic_add(
        wp::data_at_byte_offset(counter, wp::byte_offset(counter, index)), (int)__popc(wanted));
}
base = __shfl_sync(active, base, leader);
return flag != 0 ? base + (int)__popc(wanted & ((1u << lane) - 1u)) : -1;
#else
return flag != 0
    ? wp::atomic_add(wp::data_at_byte_offset(counter, wp::byte_offset(counter, index)), 1)
    : -1;
#endif
"""


@wp.func_native(_APPEND_SLOT_IF)
def append_slot_if(counter: wp.array[wp.int32], index: wp.int32, flag: wp.int32) -> wp.int32: ...


# ``append_slot`` for a whole block: the first of ``count`` (0-3) consecutive slots for each thread,
# with one ``atomicAdd`` a block. **Every thread of the block must call it**, those with nothing to
# append too: it holds barriers, so a caller decides first and appends in one place. One address
# takes ~0.7 atomics a ns whatever asks, so a launch of tens of millions of threads that appends
# from most warps is bound by them (``remesh.intrinsic_delaunay_candidates``). The last block of a
# launch may be short, its missing threads never started: the first barrier counts the others.
_APPEND_BLOCK_SLOTS = """
#if defined(__CUDA_ARCH__)
static __shared__ int warp_slots[32];
static __shared__ int base;
const unsigned below = (1u << (threadIdx.x & 31u)) - 1u;
const int warp = threadIdx.x >> 5;
const unsigned ones = __ballot_sync(0xffffffffu, count & 1);
const unsigned twos = __ballot_sync(0xffffffffu, count & 2);
if ((threadIdx.x & 31u) == 0u)
    warp_slots[warp] = __popc(ones) + 2 * __popc(twos);
const int n_warps = (__syncthreads_count(1) + 31) >> 5;
if (threadIdx.x == 0u) {
    int total = 0;
    for (int w = 0; w < n_warps; ++w) {
        const int slots = warp_slots[w];
        warp_slots[w] = total;
        total += slots;
    }
    if (total > 0)
        base = wp::atomic_add(
            wp::data_at_byte_offset(counter, wp::byte_offset(counter, index)), total);
}
__syncthreads();
return base + warp_slots[warp] + __popc(ones & below) + 2 * __popc(twos & below);
#else
return count > 0
    ? wp::atomic_add(wp::data_at_byte_offset(counter, wp::byte_offset(counter, index)), count)
    : 0;
#endif
"""


@wp.func_native(_APPEND_BLOCK_SLOTS)
def append_block_slots(
    counter: wp.array[wp.int32], index: wp.int32, count: wp.int32
) -> wp.int32: ...


@wp.func
def walk_item(thread: wp.int32, lanes: wp.int32) -> wp.int32:
    # The item a thread of a launch of ``lanes`` threads an item works on, ``-1`` for the idle
    # lanes: the first lane of each group of ``lanes`` walks it alone. Few serial walks of
    # different lengths then each own a warp rather than wait on each other's branches in a
    # shared one (``_launch.walk_lanes`` picks ``lanes``, one on the CPU, where the two divisions
    # would cost a short walk 1-3 %).
    if lanes == 1:
        return thread
    item = wp.int32(-1)
    if thread % lanes == 0:
        item = thread // lanes
    return item


# What a lane without a query of its own asks a nearest search for: a point near nothing, so that it
# is in the call to help with the other lanes' walks (``packed_tree.packed_tree_closest``).
# A function, since a vector constant cannot hold an infinity.
@wp.func
def no_point() -> wp.vec3:
    return wp.vec3(wp.inf, wp.inf, wp.inf)


@wp.func
def walk_row(order: wp.array[wp.int32], item: wp.int32) -> wp.int32:
    # ``ordered_item`` of a walk's item (``walk_item``), an idle lane's ``-1`` as it is.
    if item < 0:
        return item
    return ordered_item(order, item)


@wp.func
def query_point(
    points: wp.array[wp.vec3], order: wp.array[wp.int32], item: wp.int32
) -> tuple[wp.vec3, wp.int32]:
    # The point searched for by walk ``item`` (``walk_item``) and its row, in ``order`` (index order
    # for ``None``); ``no_point`` and ``-1`` for an idle lane.
    row = walk_row(order, item)
    if row < 0:
        return no_point(), row
    return points[row], row


# Points a staged chunk holds.
STAGED_CHUNK = wp.int32(16)


# A counting pass of a serial walk (a ray trace, a descent) stages each walk's points as it counts
# them, for the writing pass to copy back (``copy_staged``) instead of walking again. The pool is
# ``staged_points``, ``STAGED_CHUNK``-point chunks, and ``staged_next`` (``n_chunks + 1``) links
# them a walk at a time: walk ``w``'s first chunk is chunk ``w`` (none when ``w >= n_chunks``),
# ``staged_next[c]`` is the chunk after ``c``, ``-1`` where the pool ran out (the walk is then
# walked again), and the last slot counts the chunks handed out, from ``min(n_walks, n_chunks)``.
# A ``staged_next`` of one slot stages nothing. ``_common.staging_pool`` allocates both.


@wp.func
def first_staged_chunk(staged_next: wp.array[wp.int32], walk: wp.int32) -> wp.int32:
    # Walk ``walk``'s first chunk, or -1 when it stages nothing.
    return wp.where(walk < staged_next.shape[0] - 1, walk, wp.int32(-1))


@wp.func
def stage_point(
    staged_points: wp.array[wp.vec3],
    staged_next: wp.array[wp.int32],
    chunk: wp.ref[wp.int32],
    index: wp.int32,
    point: wp.vec3,
):
    # Stage a walk's point ``index`` from its current chunk ``chunk`` (-1 stages nothing), points
    # coming in order. A chunk is taken when its first slot is written, so a slot written again
    # (``index`` one below the next) is always in the current one. Callers are compiled with
    # ``enable_backward=False`` (``wp.ref``).
    if chunk >= wp.int32(0):
        slot = index % STAGED_CHUNK
        if slot == 0 and index > 0:
            # A fresh chunk of the pool, or -1 once it is spent.
            n_chunks = staged_next.shape[0] - 1
            taken = wp.atomic_add(staged_next, n_chunks, wp.int32(1))
            following = wp.where(taken < n_chunks, taken, wp.int32(-1))
            staged_next[chunk] = following
            chunk = following
        if chunk >= wp.int32(0):
            staged_points[chunk * STAGED_CHUNK + slot] = point


@wp.func
def copy_staged(
    staged_points: wp.array[wp.vec3],
    staged_next: wp.array[wp.int32],
    walk: wp.int32,
    out_points: wp.array[wp.vec3],
    write_begin: wp.int32,
    step: wp.int32,
    count: wp.int32,
) -> wp.bool:
    # Copy walk ``walk``'s first ``count`` staged points to ``out_points[write_begin + step * j]``;
    # ``False`` when its chunks do not hold them all, and the walk has to be walked again.
    chunk = first_staged_chunk(staged_next, walk)
    for j in range(count):
        slot = j % STAGED_CHUNK
        if slot == 0 and j > 0:
            chunk = staged_next[chunk]
        if chunk < 0:
            return False
        out_points[write_begin + step * j] = staged_points[chunk * STAGED_CHUNK + slot]
    return True


# Bit ``index`` of a ``uint32`` bitmask (zeroed by the caller) set from ``bit``, for a launch whose
# thread ``index`` is slot ``index`` of a dense 1-D domain: on CUDA the converged lanes of a warp
# hold consecutive slots of one word (lane ``index & 31``, a launch's threads coming in warps of
# 32), so their bits are one ballot and the lowest lane ors the word in with one atomic; the CPU
# device, which runs a launch's threads one after another, ors every bit in, set or not, with no
# branch (an ``if (bit)`` over a random mask cost ``selection.region_boundary_edges``' flagging
# 1.8x on the CPU). A 0/1 ``int32`` verdict a slot is 32 times the bytes for the same scan.
# It also adds the ballot's population into ``word_counts[index >> 5]`` (zeroed by
# the caller), so an inclusive scan of the counts in place is ``array.bit_ranks``' table with no
# ``popcount32`` pass; lanes that diverged ballot separately and both add.
_BALLOT_BIT_TEMPLATE = """
#if defined(__CUDA_ARCH__)
const unsigned active = __activemask();
const unsigned word = __ballot_sync(active, bit);
if ((int)(threadIdx.x & 31u) == __ffs(active) - 1 && word != 0u) {
    atomicOr(
        (unsigned int*)wp::data_at_byte_offset(words, wp::byte_offset(words, index >> 5)), word);
    COUNT_CUDA
}
#else
wp::atomic_or(
    wp::data_at_byte_offset(words, wp::byte_offset(words, index >> 5)),
    (wp::uint32)((unsigned)bit << (index & 31)));
COUNT_CPU
#endif
"""
_STORE_COUNTED_BALLOT_BIT = _BALLOT_BIT_TEMPLATE.replace(
    "COUNT_CUDA",
    "atomicAdd((int*)wp::data_at_byte_offset(word_counts, "
    "wp::byte_offset(word_counts, index >> 5)), __popc(word));",
).replace(
    "COUNT_CPU",
    "wp::atomic_add(wp::data_at_byte_offset(word_counts, "
    "wp::byte_offset(word_counts, index >> 5)), (int)bit);",
)


@wp.func_native(_STORE_COUNTED_BALLOT_BIT)
def store_counted_ballot_bit(
    words: wp.array[wp.uint32], word_counts: wp.array[wp.int32], index: wp.int32, bit: wp.bool
): ...


# ``store_counted_ballot_bit`` for a launch whose threads do not hold their slots lane by lane (a
# pass over sorted items, where the ``index`` of a run's item is the run's): on CUDA the converged
# lanes holding one word (``__match_any_sync``) or their bits into it with one ``atomicOr`` and add
# their population to its count with one ``atomicAdd``; the CPU device takes the two atomics a set
# bit. Each bit is set by one lane at most (a run's first item), so every set bit counts; the
# ``or_counted_bit`` form takes a bit set more than once. Before ``sm_80`` (no
# ``__reduce_or_sync``) every lane takes its own atomics. Every lane passes its ``index``, ``bit``
# false where it sets none, so that a warp's lanes stay converged.
_COUNTED_BIT_TEMPLATE = """
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
const unsigned active = __activemask();
const unsigned peers = __match_any_sync(active, (unsigned)(index >> 5));
const unsigned word = __reduce_or_sync(peers, bit ? (1u << (index & 31)) : 0u);
if ((int)(threadIdx.x & 31u) == __ffs(peers) - 1 && word != 0u) {
    const unsigned old = atomicOr(
        (unsigned int*)wp::data_at_byte_offset(words, wp::byte_offset(words, index >> 5)), word);
    const unsigned added = ADDED_CUDA;
    if (added != 0u) {
        atomicAdd((int*)wp::data_at_byte_offset(word_counts,
            wp::byte_offset(word_counts, index >> 5)), __popc(added));
    }
}
#else
if (bit) {
    const wp::uint32 mine = (wp::uint32)(1u << (index & 31));
    const wp::uint32 old = wp::atomic_or(
        wp::data_at_byte_offset(words, wp::byte_offset(words, index >> 5)), mine);
    if (ADDED_CPU) {
        wp::atomic_add(
            wp::data_at_byte_offset(word_counts, wp::byte_offset(word_counts, index >> 5)), 1);
    }
}
#endif
"""
# The count of a bit set once does not wait for the ``atomicOr``'s old value; a repeated bit's does.
_STORE_COUNTED_BIT = (
    _COUNTED_BIT_TEMPLATE.replace("ADDED_CUDA", "word")
    .replace("ADDED_CPU", "true")
    .replace("const unsigned old = atomicOr", "atomicOr")
    .replace("const wp::uint32 old = wp::atomic_or", "wp::atomic_or")
)
_OR_COUNTED_BIT = _COUNTED_BIT_TEMPLATE.replace("ADDED_CUDA", "word & ~old").replace(
    "ADDED_CPU", "(old & mine) == 0u"
)


@wp.func_native(_STORE_COUNTED_BIT)
def store_counted_bit(
    words: wp.array[wp.uint32], word_counts: wp.array[wp.int32], index: wp.int32, bit: wp.bool
): ...


@wp.func_native(_OR_COUNTED_BIT)
def or_counted_bit(
    words: wp.array[wp.uint32], word_counts: wp.array[wp.int32], index: wp.int32, bit: wp.bool
): ...


@wp.func
def nth_bit_position(
    words: wp.array[wp.uint32], word_ranks: wp.array[wp.int32], n: wp.int32
) -> wp.int32:
    # The position of the ``n``-th set bit of a bitmask (from 0, in position order): the first word
    # whose inclusive rank (``word_ranks``, ``bit_rank``'s) passes ``n``, then the bit within it.
    w = wp.lower_bound(word_ranks, n + 1)
    word = words[w]
    # Then the position of ``word``'s ``remaining``-th set bit (from 0, lowest first).
    remaining = n - (word_ranks[w] - native_popcount32(word))
    position = wp.int32(0)
    for b in range(32):
        if (word >> wp.uint32(b)) & wp.uint32(1) != wp.uint32(0):
            if remaining == 0:
                position = b
            remaining -= 1
    return (w << 5) + position


@wp.func
def launched_set_bit(
    words: wp.array[wp.uint32], word_ranks: wp.array[wp.int32], t: wp.int32, by_rank: wp.bool
) -> tuple[wp.int32, wp.int32, wp.bool]:
    # Thread ``t`` of a launch over a ranked bitmask's set bits, as ``_launch.set_bit_launch``
    # shapes it: the bit's position, its rank, and whether it is set. ``by_rank``: one thread per
    # set bit, ``t`` its rank and its position found by a search of the ranks
    # (``nth_bit_position``), so a sparse mask launches for its set bits only. Otherwise one thread
    # per position (``bit_slot``), always on the CPU device, whose launch runs its threads one
    # after another (``device_is_cpu`` folds the rank branch away there).
    if by_rank and device_is_cpu() == 0:
        return nth_bit_position(words, word_ranks, t), t, True
    rank, flagged = bit_slot(words, word_ranks, t)
    return t, rank, flagged


# A sparse flag a position stored in one of two forms, chosen by the caller on size
# (``intersection._cut_flags``): a 0 / 1 ``int32`` flag (``flags`` non-empty), scanned in place,
# whose ``empty`` allocation and one scan are the cheapest while the call is host-bound; or a
# counted ballot bit (``flags`` empty, ``words`` and ``word_counts`` zeroed), a 32nd of the bytes
# written and scanned and a compaction launched over the set bits alone, which pays once the
# flags' traffic is the call's device time. The test is warp-uniform, so the ballot's lanes stay
# converged.
@wp.func
def store_flag_or_counted_bit(
    flags: wp.array[wp.int32],
    words: wp.array[wp.uint32],
    word_counts: wp.array[wp.int32],
    index: wp.int32,
    flag: wp.bool,
):
    if flags.shape[0] > 0:
        flags[index] = wp.where(flag, 1, 0)
    else:
        store_counted_ballot_bit(words, word_counts, index, flag)


@wp.func
def launched_flag_or_bit(
    inclusive: wp.array[wp.int32],
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    by_rank: wp.bool,
    t: wp.int32,
) -> tuple[wp.int32, wp.int32, wp.bool]:
    # Thread ``t`` of a compaction over ``store_flag_or_counted_bit``'s flags once ranked: the
    # position, its compacted slot and whether it is flagged, from the flags' in-place inclusive
    # scan (a thread a position) or from the ranked bits (``launched_set_bit``).
    if inclusive.shape[0] > 0:
        slot, count = scanned_count(inclusive, t)
        return t, slot, count != 0
    return launched_set_bit(words, word_ranks, t, by_rank)


@wp.kernel
def mask_ballot_bits(
    mask: wp.array[wp.bool], out_words: wp.array[wp.uint32], out_word_counts: wp.array[wp.int32]
) -> None:
    # ``bool_flags`` as a counted ballot bit (``store_counted_ballot_bit``): a 32nd of the bytes
    # written and scanned, for ``array.flatnonzero`` once the flags' traffic is the call's time.
    i = wp.int32(wp.tid())
    store_counted_ballot_bit(out_words, out_word_counts, i, mask[i])


@wp.kernel
def set_bit_positions(
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    by_rank: wp.bool,
    out_positions: wp.array[wp.int32],
) -> None:
    # ``scatter.scatter_index_where_scanned`` over a ranked bitmask: each set bit's position at its
    # rank, launched over the set bits or the positions (``launched_set_bit``).
    p, slot, flagged = launched_set_bit(words, word_ranks, wp.int32(wp.tid()), by_rank)
    if flagged:
        out_positions[slot] = p


@wp.func
def float_order_bits(value: wp.float32) -> wp.uint64:
    # A **non-negative** float reinterpreted as the high half of a sortable integer key. The
    # IEEE-754 bits of a non-negative float increase monotonically with the value, so comparing
    # these bits as an unsigned integer is comparing the floats -- which is the whole trick behind
    # ``pack_farthest_key`` and ``pack_nearest_key`` below, and it is *only* valid because both
    # take a distance. A negative input orders backwards and silently.
    #
    # Named for the same reason ``complement_rank_index`` is: the convention is what a second
    # packer has to get right, and an expression repeated once per packer is one that can drift
    # from its precondition.
    return wp.uint64(wp.uint32(wp.cast(value, wp.int32)))


@wp.func
def pack_farthest_key(distance_sq: wp.float32, index: wp.int32) -> wp.int64:
    # One int64 whose ``wp.atomic_max`` is "largest distance, lowest index on a tie". The IEEE-754
    # bits of a non-negative float increase monotonically with the value, so the high half orders
    # by distance; the low half stores ``index`` complemented within int32 so that a *smaller*
    # index compares *larger*. Both halves are non-negative, so the whole key is, which is what
    # makes ``-1`` a sentinel below every real candidate. ``unpack_ranked_index`` inverts the
    # low half.
    distance_bits = float_order_bits(distance_sq)
    rank = wp.uint64(complement_rank_index(index))
    return wp.int64((distance_bits << wp.uint64(32)) | rank)


@wp.func
def pack_ranked_key(value: wp.int32, index: wp.int32) -> wp.int64:
    # The integer sibling of ``pack_farthest_key``: one int64 whose ``wp.atomic_max`` is "largest
    # value, lowest index on a tie". ``value`` must be non-negative (a count, a size, a degree), so
    # the high half orders by it directly with no bit trick; the low half stores ``index``
    # complemented within int32 so that a *smaller* index compares *larger*. Both halves are
    # non-negative, so ``-1`` is a sentinel below every real candidate.
    #
    # Comparing this key is also how a caller applies the result without a readback: recomputing
    # ``pack_ranked_key(value, index)`` in a second kernel and testing it against the reduced
    # maximum identifies the winner on the device. Where the host does need the index,
    # ``unpack_ranked_index`` inverts the low half.
    return wp.int64(
        (wp.uint64(wp.uint32(value)) << wp.uint64(32)) | wp.uint64(complement_rank_index(index))
    )


@wp.func
def unpack_ranked_index(key: wp.int64) -> wp.int32:
    # The index out of a ``pack_farthest_key`` / ``pack_ranked_key`` key -- the inverse of the
    # complement both use in their low half, so one decoder serves both. It lives here, beside its
    # packers, because a pack/unpack pair in two modules is a pair that cannot be read.
    #
    # Note the alternative a caller may prefer: ``repair.component_kept`` never unpacks at
    # all, it *recomputes* the key and tests it against the reduced maximum, keeping the winner on
    # the device instead of pulling it back to pick a row. Unpack when the host needs the index (a
    # greedy loop's next seed); recompute when only the device does.
    low = wp.int32(wp.uint32(wp.uint64(key) & wp.uint64(4294967295)))
    return wp.int32(complement_rank_index(low))


@wp.func
def pack_nearest_key(distance: wp.float32, index: wp.int32) -> wp.int64:
    # The ``min``-ordered twin of ``pack_farthest_key``: one int64 whose minimum is "smallest
    # distance, lowest index on a tie". Same ``float_order_bits`` high half (valid because a
    # distance is non-negative), but the index is stored plainly rather than complemented, because a
    # *smaller* index must now compare *smaller*. The key stays non-negative, so it needs no
    # sentinel.
    distance_bits = float_order_bits(distance)
    return wp.int64((distance_bits << wp.uint64(32)) | wp.uint64(wp.uint32(index)))


@wp.func
def unpack_nearest_index(key: wp.int64) -> wp.int32:
    # ``pack_nearest_key``'s index: its low word.
    return wp.int32(key & wp.int64(0xFFFFFFFF))


@wp.func
def lattice_position(lower: Any, step: Any, i: wp.int32, j: wp.int32, k: wp.int32) -> Any:
    # World position of node ``(i, j, k)`` of a dense lattice whose node 0 sits at ``lower``.
    #
    # A **node** lattice, not a cell-centre one: there is no half-step shift, so a lattice of
    # ``dims`` nodes with ``step = extent / (dims - 1)`` spans its box inclusively at both ends.
    # Both callers want that -- ``reconstruction``'s signed-distance sample grid, in the row-major
    # order ``levelset.marching_cubes`` expects, and ``voxels.lattice`` -- and neither is a
    # candidate for ``wp.volume_index_to_world``, the spelling ``kernels/voxels.py``'s module
    # docstring records as preferred: both run *before* any ``wp.Volume`` exists, so there is no
    # volume id to pass. That is the same un-convertible half of the split that docstring names.
    # Getting this wrong is a rigid half-diagonal offset, which is exactly the failure mode a
    # half-step convention has.
    #
    # It differs from the two kernels that share it only in the *destination's rank* -- a flat
    # row-major buffer against a ``wp.array3d`` -- so each keeps its own indexing and shares the
    # arithmetic. Generic over the precision: ``wp.vec3d`` corners give a ``float64`` position.
    x = step[0]
    return lower + wp.cw_mul(step, type(step)(type(x)(i), type(x)(j), type(x)(k)))


# A dense lattice whose nodes each search a tree is launched brick by brick, ``(bricks along x, y,
# z, LATTICE_BRICK_NODES)``: a block takes one brick of nodes and a warp a 2 x 4 x 4 corner of it,
# so the lanes walk one part of the tree where a launch over the nodes gives a warp a line of 32.
# The lattice's far sides are padded to whole bricks. ``proximity.signed_distance_grid`` on CUDA,
# 2026-12-28: 0.47-0.80x a launch over the nodes past 2 M of them, 0.91-1.06x at 300 k.
LATTICE_BRICK = (4, 8, 8)
LATTICE_BRICK_NODES = 256


@wp.func
def lattice_brick_node(bi: wp.int32, bj: wp.int32, bk: wp.int32, slot: wp.int32) -> wp.vec3i:
    # The lattice node at ``slot`` of brick ``(bi, bj, bk)``, past the lattice in the padding.
    return wp.vec3i(
        4 * bi + ((slot >> 4) & 1) + 2 * ((slot >> 7) & 1),
        8 * bj + ((slot >> 2) & 3) + 4 * ((slot >> 6) & 1),
        8 * bk + (slot & 3) + 4 * ((slot >> 5) & 1),
    )


@wp.func
def lattice_holds(lattice: Any, node: wp.vec3i) -> wp.bool:
    # Whether ``node`` is a node of ``lattice`` rather than a brick's padding past its far sides.
    return node[0] < lattice.shape[0] and node[1] < lattice.shape[1] and node[2] < lattice.shape[2]


@wp.func
def lattice_bit(words: wp.array3d[wp.uint32], node: wp.vec3i) -> wp.bool:
    # A node's bit in a lattice of bits, 32 nodes of the last axis a word.
    word = words[node[0], node[1], node[2] >> 5]
    return ((word >> wp.uint32(node[2] & 31)) & wp.uint32(1)) != wp.uint32(0)


def lattice_brick_dims(shape: tuple[int, int, int], lanes: int = 1) -> tuple[int, int, int, int]:
    """Return the ``dim`` of a launch over a lattice by bricks, ``lanes`` threads a node."""
    bricks = [-(-n // b) for n, b in zip(shape, LATTICE_BRICK, strict=True)]
    return bricks[0], bricks[1], bricks[2], LATTICE_BRICK_NODES * lanes


def lattice_lower_and_step(
    dims: tuple[int, int, int], bounds: tuple[wp.vec3, wp.vec3] | None
) -> tuple[wp.vec3, wp.vec3]:
    """
    Node 0 and the node spacing of a ``dims`` lattice spanning ``bounds`` inclusively.

    The ``(lower, step)`` pair ``lattice_position`` takes, formed on the host: shared by
    ``voxels.grid_points``, ``voxels.revoxelize`` and ``proximity.signed_distance_grid``, so the
    three lattices cannot drift apart. A single-sample axis has no spacing and steps by 0.
    ``bounds=None`` is index space.
    """
    if bounds is None:
        return wp.vec3(0.0, 0.0, 0.0), wp.vec3(1.0, 1.0, 1.0)
    lower, upper = bounds
    # Indexing a Python-scope ``wp.vec3`` returns a native ``float``.
    step = wp.vec3(
        *(
            (float(upper[axis]) - float(lower[axis])) / float(dims[axis] - 1)
            if dims[axis] > 1
            else 0.0
            for axis in range(3)
        )
    )
    return lower, step


@wp.func
def trilinear_cell(coordinate: wp.vec3, shape: wp.vec3i) -> tuple[wp.vec3i, wp.vec3i, wp.vec3]:
    # Decompose a continuous lattice coordinate into the two corners of its cell and the three
    # fractional offsets. Exact integer and subtraction work, which is why the three callers share
    # it safely: extracting it reorders nothing and a float32 result cannot drift.
    #
    # **It returns the far corner rather than leaving the caller to write ``base + 1``, and that is
    # the whole point of the second return value.** Clamping the base into ``[0, shape - 2]`` bounds
    # the base and says nothing about the stencil, so on a degenerate axis (``shape[k] == 1``) the
    # base is 0 and ``base + 1`` is one slice past the end -- an out-of-bounds access at every one
    # of the four stencil corners on that axis. The fraction there is 0, so the *weight* is 0 and no
    # number is ever wrong; the address is computed and dereferenced regardless, which on the CPU
    # device is host-heap corruption and in release mode is silent on both.
    # Handing back ``next_corner`` is what makes that unwriteable rather than merely documented.
    #
    # For any axis with two or more samples ``base <= shape - 2``, so ``next_corner`` is exactly
    # ``base + 1`` and every currently-legal lattice indexes bit-identically to before.
    #
    # ``shape[k] == 0`` is a distinct precondition this function does not guard: with a zero-size
    # axis there is no valid index at all, ``base`` clamps to 0 and ``next_corner`` clamps to -1, so
    # every one of the four callers below must keep rejecting it before this is ever reached (as
    # ``voxels.splat_onto_grid`` / ``sample_grid_trilinear`` already do with a `shape` validation,
    # and as every ``res`` this module's own callers derive is bounded well above zero). Unlike
    # the ``shape[k] == 1`` case above, there is no in-range corner to hand back for a zero-size
    # axis, so the fix there does not generalize here.
    limit = wp.vec3i(wp.max(shape[0] - 2, 0), wp.max(shape[1] - 2, 0), wp.max(shape[2] - 2, 0))
    base = wp.vec3i(
        wp.clamp(wp.int32(wp.floor(coordinate[0])), 0, limit[0]),
        wp.clamp(wp.int32(wp.floor(coordinate[1])), 0, limit[1]),
        wp.clamp(wp.int32(wp.floor(coordinate[2])), 0, limit[2]),
    )
    next_corner = wp.vec3i(
        wp.min(base[0] + 1, shape[0] - 1),
        wp.min(base[1] + 1, shape[1] - 1),
        wp.min(base[2] + 1, shape[2] - 1),
    )
    return (
        base,
        next_corner,
        wp.vec3(
            wp.clamp(coordinate[0] - wp.float32(base[0]), 0.0, 1.0),
            wp.clamp(coordinate[1] - wp.float32(base[1]), 0.0, 1.0),
            wp.clamp(coordinate[2] - wp.float32(base[2]), 0.0, 1.0),
        ),
    )


@wp.func
def trilinear_corner(base: wp.vec3i, next_corner: wp.vec3i, offset: wp.vec3i) -> wp.vec3i:
    # Pick one of the eight corners a ``trilinear_cell`` decomposition addresses, given the 0/1
    # offset per axis. Paired with ``trilinear_weight``, which takes the same three offsets and
    # returns that corner's weight, so the two cannot disagree about which corner is being named.
    return wp.vec3i(
        wp.where(offset[0] == 0, base[0], next_corner[0]),
        wp.where(offset[1] == 0, base[1], next_corner[1]),
        wp.where(offset[2] == 0, base[2], next_corner[2]),
    )


@wp.func
def trilinear_weight(
    fractions: wp.vec3, offset_x: wp.int32, offset_y: wp.int32, offset_z: wp.int32
) -> wp.float32:
    # Weight of one of the eight corners a ``trilinear_cell`` decomposition addresses. The eight
    # sum to exactly 1, which is what makes ``scatter.splat_grid_trilinear`` and
    # ``interpolation.sample_grid_trilinear`` transposes of each other -- and, measured, what makes
    # a splatted density sum to the point count exactly.
    return (
        wp.where(offset_x == 0, 1.0 - fractions[0], fractions[0])
        * wp.where(offset_y == 0, 1.0 - fractions[1], fractions[1])
        * wp.where(offset_z == 0, 1.0 - fractions[2], fractions[2])
    )


# ---------------------------------------------------------------------------
# Segmented copy: many separate arrays into one buffer, in a single launch.
#
# ``array._pack_segments`` issues one ``wp.copy`` per segment on the small-segment path, a host
# cost linear in the segment count and independent of the data volume. **Warp does have an
# array-of-arrays**, contrary to a long-standing comment there: a ``@wp.struct`` may carry a
# ``wp.array`` field, and a ``wp.array`` of that struct is exactly a descriptor table, which
# ``segments[s].data`` indexes from kernel scope.
#
# On CUDA the kernel form is **flat in both the segment count and the data volume**, where the copy
# loop is linear in the segment count, so the two cross at a couple of dozen segments and the kernel
# wins by orders of magnitude above that: a segment-count threshold. The CPU copies a word at a time
# where ``wp.copy`` is a memcpy, so there large segments still copy faster one by one and the
# threshold also weighs their mean size; see ``_launch.segments_in_one_launch``.
#
# **One kernel serves every dtype**, rather than a table of them. The descriptor's array field is
# declared ``wp.array[wp.int32]`` and pointed at the segment's storage with a length in 4-byte
# *words*, and the destination is aliased the same way, so this is a byte copy that never names the
# caller's dtype -- verified byte-identical for ``int32``, ``float32``, ``float64``, ``vec3`` and
# ``uint64``. A dtype whose itemsize is not a multiple of 4 (``bool``, ``int8``, ``int16``) cannot
# be addressed this way and keeps the copy loop.
# ---------------------------------------------------------------------------


@wp.struct
class WordSegment:
    """One source segment of a packed copy, addressed as 4-byte words."""

    data: wp.array[wp.int32]
    offset: wp.int32
    count: wp.int32


@wp.func
def copy_shifted_words(
    source: wp.array[wp.int32],
    offset: wp.int32,
    count: wp.int32,
    shift: wp.int32,
    t: wp.int32,
    width: wp.int32,
    target: wp.array[wp.int32],
):
    # Thread ``t``'s share of one segment of a word-addressed packed copy: words ``t``,
    # ``t + width``, ... of ``source`` land at ``offset`` onwards in ``target``, each plus
    # ``shift``. The packing kernels pass a shift of 0, an identity on any word's bits;
    # ``combine.pack_mesh_pieces`` passes a piece's vertex offset to renumber its faces as it packs.
    for k in range(t, count, width):
        target[offset + k] = source[k] + shift


@wp.kernel
def pack_segment_words(
    segments: wp.array[WordSegment], width: wp.int32, out_flat: wp.array[wp.int32]
) -> None:
    # Copy every segment into its slot of ``out_flat``, one launch for all of them.
    #
    # Launched ``dim=(n_segments, width)`` with ``width`` the host's ``min(longest, cap)``, and each
    # thread strides its own segment by ``width``. **The stride is what bounds the grid**: a plain
    # ``dim=(n_segments, longest)`` is mostly threads that exit immediately whenever the split is
    # uneven -- 670 M of them for a 256-way split whose first piece holds nearly all of a 2.6 M
    # buffer. This is an ordinary grid stride and not the ``wp.block_dim()`` case: these
    # lanes do not cooperate, there is no tile here, and every thread of a plain ``wp.launch``
    # grid runs on both devices, so taking the stride from the grid's own second dimension is
    # correct on CPU as well.
    s, t = wp.tid()
    segment = segments[s]
    copy_shifted_words(segment.data, segment.offset, segment.count, wp.int32(0), t, width, out_flat)


@wp.kernel
def unpack_segment_words(
    flat: wp.array[wp.int32], width: wp.int32, out_segments: wp.array[WordSegment]
) -> None:
    # The inverse of ``pack_segment_words``: copy each slot of ``flat`` out into its own segment,
    # which is how ``array.split(copy=True)`` fills its independent allocations in one launch.
    # Same grid and stride as the packing direction; ``out_segments`` is the descriptor table of the
    # destinations, so the writes land in the storage its ``data`` fields point at.
    s, t = wp.tid()
    segment = out_segments[s]
    for k in range(t, segment.count, width):
        segment.data[k] = flat[segment.offset + k]


@wp.kernel
def gather_words(
    src: wp.array[wp.int32],
    indices: wp.array[wp.int32],
    words: wp.int32,
    out_words: wp.array[wp.int32],
) -> None:
    # ``array.gather`` on CUDA for any dtype and rank whose row is ``words`` 4-byte words: thread
    # ``t`` copies word ``t % words`` of row ``indices[t // words]``, so the stores are coalesced
    # and one concrete kernel serves every dtype. Against Warp's copy out of an ``indexedarray``
    # (2026-11-13, calls new/old): ``vec3`` rows 0.60-0.64x from 1 k to 220 k, 0.48x at 7 M;
    # ``int32`` triples 0.61-0.63x to 290 k, par at 9 M. The CPU keeps the indexed copy, a memcpy a
    # row there (this kernel 1.3-3.4x).
    t = wp.int32(wp.tid())
    i = t // words
    out_words[t] = src[indices[i] * words + t - i * words]


# The fixed-order float inclusive scan behind ``_launch.array_scan`` on CUDA.
#
# Warp's float scan is CUB's decoupled look-back: a block adds whichever of its predecessors'
# aggregates or inclusive prefixes happen to be published when it looks, so the summation tree, and
# with it the last bits of every entry past the first block, changes from call to call (10 of 300
# scans of the same 82k-element ``float32`` buffer differed; every scan at 1.3M). A seeded sampler
# drawing against such a CDF is then not reproducible. Integer scans are exact and unaffected.
#
# This scan fixes the tree. Each block owns one ``FLOAT_SCAN_CHUNK`` and scans it as a loaded tile
# (``wp.tile_scan_inclusive`` is one fixed in-block schedule). ``float_scan_chunk_totals`` publishes
# each chunk's total -- the last entry of that same tile scan, so a chunk's end and its total are
# one number. ``float_scan_chunks`` then scans the chunk again and adds its offset: the exclusive
# scan of the totals, which every block recomputes identically from the same table in the same
# lane-run order, so no block depends on when another finished and no third launch walks the
# output. The redundant totals scan is O(n_chunks) a block, a few reads a lane at the sizes ordito
# scans (5M elements are ~1.2k chunks).
#
# Only the CUDA device takes this path: the CPU scan is a sequential loop and already
# deterministic, and a tiled launch there runs one lane per block (``wp.block_dim()`` reads 1, so
# the lane runs below would still be correct). ``float32`` only: ``wp.tile_scan_*`` takes
# ``float32``, ``int32`` and ``uint32`` tiles, and no ordito ``float64`` scan exists to need one.
FLOAT_SCAN_CHUNK = 2048
FLOAT_SCAN_BLOCK_DIM = 256


@wp.kernel
def float_scan_single_chunk(values: wp.array[wp.float32], out_scan: wp.array[wp.float32]) -> None:
    # The whole scan when the input fits one chunk: ``float_scan_chunks`` with a zero offset, and
    # neither the totals launch nor its buffer.
    _chunk, _lane = wp.tid()
    wp.tile_store(
        out_scan, wp.tile_scan_inclusive(wp.tile_load(values, shape=FLOAT_SCAN_CHUNK, offset=0))
    )


@wp.kernel
def float_scan_chunk_totals(values: wp.array[wp.float32], out_totals: wp.array[wp.float32]) -> None:
    chunk, lane = wp.tid()
    scanned = wp.tile_scan_inclusive(
        wp.tile_load(values, shape=FLOAT_SCAN_CHUNK, offset=chunk * FLOAT_SCAN_CHUNK)
    )
    # The chunk's last element, within its tile.
    last = wp.min(values.shape[0] - chunk * FLOAT_SCAN_CHUNK, FLOAT_SCAN_CHUNK) - 1
    total = wp.tile_extract(scanned, last)
    if lane == 0:
        out_totals[chunk] = total


@wp.kernel
def float_scan_chunks(
    values: wp.array[wp.float32], totals: wp.array[wp.float32], out_scan: wp.array[wp.float32]
) -> None:
    chunk, lane = wp.tid()
    # The exclusive scan of the chunk totals, in the one order every block shares: each lane sums a
    # contiguous run sized by ``wp.block_dim()``, a tile scan offsets the runs, and the run owning
    # ``chunk`` is walked up to it.
    lanes = wp.block_dim()
    n_chunks = totals.shape[0]
    per = (n_chunks + lanes - 1) // lanes
    lo = wp.min(lane * per, n_chunks)
    hi = wp.min(lo + per, n_chunks)
    run = wp.float32(0.0)
    for c in range(lo, hi):
        run += totals[c]
    run_offsets = wp.tile_scan_exclusive(wp.tile(run))
    owner = chunk // per
    offset = wp.tile_extract(run_offsets, owner)
    for c in range(owner * per, chunk):
        offset += totals[c]
    scanned = wp.tile_scan_inclusive(
        wp.tile_load(values, shape=FLOAT_SCAN_CHUNK, offset=chunk * FLOAT_SCAN_CHUNK)
    )
    wp.tile_store(
        out_scan,
        scanned + wp.tile_ones(shape=FLOAT_SCAN_CHUNK, dtype=wp.float32) * offset,
        offset=chunk * FLOAT_SCAN_CHUNK,
    )


# The integer vector inclusive scan behind ``_launch.array_scan`` on CUDA, where it beats Warp's.
#
# Warp scans a vector array as one CUB scan per component through a strided iterator, so a
# ``K``-vector reads the whole array ``K`` times with uncoalesced loads: ``K`` times an ``int32``
# scan while the array sits in L2 and far worse once it does not (a 5-vector over 28 M entries took
# 5.8 ms, 39x the ``int32`` scan of the same count). ``wp.tile_scan_*`` takes no vector tile, so
# each block loads its ``INT_VECTOR_SCAN_CHUNK`` entries as one shared tile (coalesced), every lane
# sums a run of them, one ``int32`` tile scan a component offsets the runs, and each lane walks its
# run again writing the prefix. The chunk's offset is the sum of the earlier chunks' totals
# (``int_vector_scan_kernels``' first kernel), which every block recomputes from the totals table
# as ``float_scan_chunks`` does, so there is no third launch. Integer sums are exact, so the order
# changes nothing. Where it pays is in ``_launch.INT_VECTOR_SCAN_*``.
INT_VECTOR_SCAN_CHUNK = 2048
INT_VECTOR_SCAN_BLOCK_DIM = 256

_int_vector_scans: dict[Any, tuple[wp.Kernel, wp.Kernel]] = {}


def int_vector_scan_kernels(dtype: Any) -> tuple[wp.Kernel, wp.Kernel]:
    """
    Return the ``(chunk totals, chunk scan)`` kernels of an ``int32`` vector ``dtype``'s scan.

    Built on first use for each dtype, each in a module of its own, so that a new vector type
    compiles two kernels and rebuilds nothing else. A single-chunk input launches the scan alone,
    with ``None`` for its totals.
    """
    kernels = _int_vector_scans.get(dtype)
    if kernels is not None:
        return kernels
    length = dtype._length_
    chunk_size = INT_VECTOR_SCAN_CHUNK

    def _totals(values: wp.array[Any], out_totals: wp.array[Any]) -> None:
        chunk, lane = wp.tid()
        total = wp.tile_sum(wp.tile_load(values, shape=chunk_size, offset=chunk * chunk_size))
        if lane == 0:
            out_totals[chunk] = total[0]

    def _scan(values: wp.array[Any], totals: wp.array[Any], out_scan: wp.array[Any]) -> None:
        chunk, lane = wp.tid()
        lanes = wp.block_dim()
        # The earlier chunks' totals, a contiguous run a lane, summed over the block.
        per_lane = (chunk + lanes - 1) // lanes
        first = wp.min(lane * per_lane, chunk)
        stop = wp.min(first + per_lane, chunk)
        before = dtype()
        for c in range(first, stop):
            before += totals[c]
        running = wp.tile_sum(wp.tile(before, preserve_type=True))[0]
        tile = wp.tile_load(values, shape=chunk_size, offset=chunk * chunk_size, storage="shared")
        count = wp.min(values.shape[0] - chunk * chunk_size, chunk_size)
        per_lane = chunk_size // lanes
        first = wp.min(lane * per_lane, count)
        stop = wp.min(first + per_lane, count)
        run = dtype()
        for i in range(first, stop):
            run += tile[i]
        for k in range(length):
            running[k] += wp.tile_extract(wp.tile_scan_exclusive(wp.tile(run[k])), lane)
        for i in range(first, stop):
            running += tile[i]
            out_scan[chunk * chunk_size + i] = running

    _totals.__annotations__["values"] = wp.array[dtype]
    _totals.__annotations__["out_totals"] = wp.array[dtype]
    for name in ("values", "totals", "out_scan"):
        _scan.__annotations__[name] = wp.array[dtype]
    kernels = (
        wp.kernel(
            _totals, name=f"int_vector_scan_totals_{length}", enable_backward=False, module="unique"
        ),
        wp.kernel(_scan, name=f"int_vector_scan_{length}", enable_backward=False, module="unique"),
    )
    _int_vector_scans[dtype] = kernels
    return kernels


@wp.func
def unique_edge_row(
    unique_edges: wp.array2d[wp.int32], n_edges: wp.int32, u: wp.int32, v: wp.int32, base: wp.uint64
) -> wp.int32:
    # The row of undirected edge ``(u, v)`` among the first ``n_edges`` rows of ``unique_edges``,
    # which ascend by ``pack_edge_key`` (``edges.edges_unique``' order); ``-1`` when it is not
    # there. ``base`` is at least the vertex count.
    key = pack_edge_key(u, v, base)
    lo = wp.int32(0)
    hi = n_edges
    while lo < hi:
        mid = (lo + hi) // 2
        if pack_edge_key(unique_edges[mid, 0], unique_edges[mid, 1], base) < key:
            lo = mid + 1
        else:
            hi = mid
    if lo < n_edges:
        if pack_edge_key(unique_edges[lo, 0], unique_edges[lo, 1], base) == key:
            return lo
    return wp.int32(-1)


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (TILE_1D,))


_declare_block_dims()


@declare_lazy_kernels
def _declare_lazy_kernels() -> None:
    """Create the conversions, vector scans and ``wp.map`` kernels ordito makes on first use."""
    cast_kernel(wp.float64, wp.float32)
    int_vector_scan_kernels(wp.vec3i)
    int_vector_scan_kernels(wp.vec4i)
    declare_map_signatures(
        [(divide_if_positive, (map_probe(wp.float32), map_probe(wp.float32)), wp.float32)]
    )
