"""
Per-source breadth-first collection over a CSR adjacency graph.

``per_source_bfs_collect`` -- one thread per source over caller-provided global-memory scratch rows
(a FIFO queue whose emitted prefix is the discovery order, an open-addressing visited hash set, and
a small nearest-fallback pool). With a finite ``radius`` it enqueues only neighbors within
``radius`` of the center (and backfills the nearest out-of-ball vertices up to ``min_count``) -- the
geodesic-ball query behind [`ordito.neighbors.geodesic_ball`][ordito.neighbors.geodesic_ball].
Its nearest-fallback pool scans with the shared ``wp.ref`` argmin/argmax helpers, so any kernel
calling it must be decorated ``@wp.kernel(enable_backward=False)`` (see ``ordito.kernels.array``).

**This module used to carry two whole-graph engines besides**: a level-synchronous frontier loop
that reproduced ``scipy.sparse.csgraph.breadth_first_order``'s FIFO order without a sort, and a
one-thread serial drain it handed off to once the frontier went narrow. Both existed for a public
``graph.bfs``, whose only in-tree consumer was the homology decomposition -- which reads a spanning
tree's ``parents`` and depths and never a discovery order. Reproducing scipy's order cost a tiled
block scan and a serial advance per level, more than a third of the level, so the decomposition now
carries its own two-kernel level loop in ``ordito.kernels.homology`` and the order-exact engines
are gone. Anything needing scipy's exact visit order should call scipy.
"""

import warp as wp

from ordito.kernels import grouping as kernel_grouping
from ordito.kernels.array import device_is_cpu, row_chunk_entries, update_argmax, update_argmin
from ordito.kernels.reduce import block_barrier, block_max, block_min, block_sum

wp.set_module_options({"enable_backward": False})

# Per-source scratch capacities (rows of the wrapper-allocated global-memory pools).
# ``PER_SOURCE_MAX_NEIGHBORS`` caps the queue — and therefore the collected set — as before;
# the visited hash row is power-of-two sized with a 3/4 load-factor fill bound; the extras pool
# only needs to hold the nearest out-of-ball frontier for the ``min_count`` backfill.
PER_SOURCE_MAX_NEIGHBORS = 512
VISITED_HASH_CAPACITY = 1024
_VISITED_MAX_FILL = 768
EXTRAS_CAPACITY = 64

# The patch a block of sources shares (``shared_patch_build``): its vertices, their row entries,
# its table's slots (a power of two) and the most its sources' box may span, in radii.
# ``GeodesicBallWalk``'s kernels on ``lucy`` / ``dragon`` at five mean edges (2026-12-27, 32
# sources a block, plain walk 582 / 28.0 ms): 768 vertices over 2 048 slots and a span of 3 ran
# 202 / 20.4 ms, 512 vertices 240 / 21.2, 640 213 / 20.9, 896 at a span of 3.5 211 / 20.8, 1 024 at
# 4 226 / 19.6; spans of 2.5 and 6 213 / 20.7 and 284 / 21.3. Splitting a block whose patch fails
# into halves, down to 4 or 8 sources, lost (343-394 / 38-44 ms): the failed builds are spent and
# the halves run in turn.
PATCH_SOURCES = 32
PATCH_VERTICES = 768
PATCH_ENTRIES = 7 * PATCH_VERTICES
PATCH_SLOTS = 2048
_PATCH_SPAN = wp.float32(3.0)
_PatchBits = wp.types.vector(length=PATCH_VERTICES // 32, dtype=wp.uint32)

# The same for the truncated patches of ``certified_ball_collect`` and ``truncated_patch_collect``,
# whose balls fill their rows (the latter's walk at 1 280 / 1 536 / 2 048 vertices, 8-20 mean edges:
# ``lucy`` 607-996 / 611-927 / 612-921 ms, ``dragon`` 33-39 / 31-36 / 30-35; 32 sources lost). The
# local index and a path length in ``2 ** CERTIFIED_LEVEL_BITS``-ths of the radius share a queue
# word, so there are at most ``2 ** CERTIFIED_LOCAL_BITS`` vertices.
CERTIFIED_SOURCES = 64
CERTIFIED_VERTICES = 1536
CERTIFIED_ENTRIES = 7 * CERTIFIED_VERTICES
CERTIFIED_SLOTS = 4096
CERTIFIED_LOCAL_BITS = 11
CERTIFIED_LEVEL_BITS = 20
PATCH_OUTSIDE = wp.int32(-2)
_CERTIFIED_LEVELS = wp.int32(1 << CERTIFIED_LEVEL_BITS)
_CertifiedBits = wp.types.vector(length=CERTIFIED_VERTICES // 32, dtype=wp.uint32)


@wp.func
def bfs_visited_insert(
    visited: wp.array[wp.int32],
    mask: wp.int32,
    value: wp.int32,
    count: wp.int32,
    tag: wp.int32,
    tag_mask: wp.int32,
) -> tuple[wp.bool, wp.int32]:
    """
    Insert ``value`` into the open-addressing ``visited`` row, stored as ``value | tag``.

    A slot is empty when it holds ``-1`` or when its ``tag_mask`` bits are not ``tag``: an entry an
    earlier walk left under another tag. Every entry of this walk carries its tag, so to this walk
    the row reads exactly as a fresh one, and a pool needs refilling with ``-1`` only when the tags
    run out (``neighbors.GeodesicBallWalk``). ``tag = tag_mask = 0`` is the untagged table.

    Returns ``(is_new, new_count)``: ``is_new`` is ``False`` when the value was already present.
    Beyond the load-factor fill bound the insert is dropped and the value reads as new, so dropped
    nodes can be revisited; the drop returns ``new_count == _VISITED_MAX_FILL + 1``, which the bound
    test still reads as full, so a caller learns whether anything was dropped from the final count
    alone rather than comparing counts around every insert.
    """
    key = value | tag
    slot = kernel_grouping.hash_slot(value, mask)
    while True:
        stored = visited[slot]
        if stored == key:
            return False, count
        if stored == wp.int32(-1) or (stored & tag_mask) != tag:
            if count >= _VISITED_MAX_FILL:
                return True, _VISITED_MAX_FILL + wp.int32(1)
            visited[slot] = key
            return True, count + 1
        slot = kernel_grouping.next_slot(slot, mask)


@wp.func
def bfs_extras_push_nearest(
    ext_dist: wp.array[wp.float32],
    ext_idx: wp.array[wp.int32],
    distance: wp.float32,
    neighbor: wp.int32,
    count: wp.int32,
) -> wp.int32:
    """Keep the ``cap`` nearest candidates: append, or replace the farthest kept one."""
    cap = ext_dist.shape[0]
    if count < cap:
        ext_dist[count] = distance
        ext_idx[count] = neighbor
        return count + 1
    farthest = wp.int32(0)
    farthest_distance = ext_dist[0]
    for k in range(1, cap):
        update_argmax(farthest_distance, farthest, ext_dist[k], k)
    if distance < farthest_distance:
        ext_dist[farthest] = distance
        ext_idx[farthest] = neighbor
    return count


@wp.func
def bfs_neighbor_position(
    vertices: wp.array[wp.vec3], use_geometry: wp.bool, neighbor: wp.int32
) -> wp.vec3:
    # A neighbour's position, read only when the traversal is geodesic: with ``use_geometry`` false
    # ``vertices`` is a length-1 placeholder and is never read.
    position = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    if use_geometry:
        position = vertices[neighbor]
    return position


@wp.func
def bfs_center_distance(use_geometry: wp.bool, center: wp.vec3, position: wp.vec3) -> wp.float32:
    # A newly visited neighbour's Euclidean distance to the source, the geodesic ball's predicate
    # and the nearest fallback's key; ``0`` when the traversal is purely topological
    # (``use_geometry`` false). One definition for the BFS phase and the fallback drain of
    # ``per_source_bfs_collect``.
    distance = wp.float32(0.0)
    if use_geometry:
        distance = wp.length(position - center)
    return distance


@wp.func
def bfs_visit_neighbor(
    neighbor: wp.int32,
    vertices: wp.array[wp.vec3],
    loaded: wp.bool,
    position: wp.vec3,
    use_geometry: wp.bool,
    center: wp.vec3,
    radius: wp.float32,
    min_count: wp.int32,
    collected: wp.int32,
    queue: wp.array[wp.int32],
    visited: wp.array[wp.int32],
    mask: wp.int32,
    ext_dist: wp.array[wp.float32],
    ext_idx: wp.array[wp.int32],
    visited_tag: wp.int32,
    visited_tag_mask: wp.int32,
    visited_n: wp.int32,
    q_tail: wp.int32,
    ext_n: wp.int32,
    clipped: wp.bool,
) -> tuple[wp.int32, wp.int32, wp.int32, wp.bool, wp.bool]:
    # One neighbour of the BFS phase of ``per_source_bfs_collect``: mark it visited, then queue it
    # when inside the ball, or offer it to the nearest fallback. Returns the updated
    # ``(visited_n, q_tail, ext_n, clipped, full)``, ``full`` meaning the walk stops here. Both
    # row walks (an entry a step, four a step) call it once per entry in row order; the chunked one
    # hands in the ``position`` it loaded with the step (``loaded``), the other has it read here,
    # only for a new neighbour.
    is_new = wp.bool(True)
    is_new, visited_n = bfs_visited_insert(
        visited, mask, neighbor, visited_n, visited_tag, visited_tag_mask
    )
    full = wp.bool(False)
    if is_new:
        if not loaded:
            position = bfs_neighbor_position(vertices, use_geometry, neighbor)
        distance = bfs_center_distance(use_geometry, center, position)
        if distance < radius:
            if q_tail < queue.shape[0]:
                queue[q_tail] = neighbor
                q_tail += wp.int32(1)
            else:
                clipped = wp.bool(True)
                full = min_count <= queue.shape[0]
        elif collected < min_count:
            ext_n = bfs_extras_push_nearest(ext_dist, ext_idx, distance, neighbor, ext_n)
    return visited_n, q_tail, ext_n, clipped, full


@wp.func
def per_source_bfs_collect(
    i: wp.int32,
    vertices: wp.array[wp.vec3],
    adj_offsets: wp.array[wp.int32],
    adj_columns: wp.array[wp.int32],
    radius: wp.float32,
    min_count: wp.int32,
    queue: wp.array[wp.int32],
    visited: wp.array[wp.int32],
    ext_dist: wp.array[wp.float32],
    ext_idx: wp.array[wp.int32],
    visited_tag: wp.int32,
    visited_tag_mask: wp.int32,
    out_overflow: wp.array[wp.int32],
) -> wp.int32:
    """
    BFS over the CSR edge graph from source ``i``; returns the collected count.

    Traverses ``adj_offsets``/``adj_columns`` with a FIFO ``queue`` and an O(1) open-addressing
    ``visited`` hash row — power-of-two length, holding ``-1`` or only entries of other tags
    (``bfs_visited_insert``) when the launch starts. When ``radius`` is finite the traversal is
    *geodesic* (libigl ``getSphere``): a neighbor is enqueued only when within Euclidean
    ``radius`` of the center, and out-of-ball neighbors feed a nearest fallback
    (``ext_dist``/``ext_idx``) drained to ``min_count``. When ``radius`` is ``+inf`` the geometric
    predicate is disabled (``vertices`` is never read, so a length-1 placeholder is fine); pass
    ``min_count = 0`` so the fallback never engages.

    On return the collected set *is* ``queue[:count]`` in BFS-then-backfill order (drained
    fallback candidates are appended to the queue), so ``count == q_tail <= queue capacity``
    always and the caller gathers results straight from its queue row — no second traversal.
    Exceeding the queue or visited capacity drops the surplus, and a source that dropped anything
    adds exactly one to ``out_overflow``, so the counter is the number of clipped sources.
    """
    use_geometry = not wp.isinf(radius)

    queue_cap = queue.shape[0]
    mask = visited.shape[0] - 1

    center = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    if use_geometry:
        center = vertices[i]

    visited_n = wp.int32(0)
    is_new = wp.bool(True)
    is_new, visited_n = bfs_visited_insert(
        visited, mask, i, visited_n, visited_tag, visited_tag_mask
    )
    queue[0] = i
    q_head = wp.int32(0)
    q_tail = wp.int32(1)
    ext_n = wp.int32(0)
    collected = wp.int32(0)
    # Once an in-ball neighbour finds the queue full, nothing more can be enqueued: the remaining
    # dequeues would only count further drops, and -- with ``min_count`` within the capacity -- the
    # nearest fallback can no longer engage, since every queued vertex counts as collected. So the
    # traversal stops there with the identical queue. That is why the overflow counter counts
    # clipped *sources* (``clipped``, committed once at the end): the number of dropped neighbours
    # is only known by walking the tail this skips, which on a radius several times the cap's reach
    # was nearly all of the walk.
    full = wp.bool(False)
    clipped = wp.bool(False)

    while q_head < q_tail and not full:
        current = queue[q_head]
        q_head += wp.int32(1)
        collected += wp.int32(1)

        start = adj_offsets[current]
        end = adj_offsets[current + 1]
        if device_is_cpu() != 0:
            for k in range(start, end):
                neighbor = adj_columns[k]
                visited_n, q_tail, ext_n, clipped, full = bfs_visit_neighbor(
                    neighbor,
                    vertices,
                    wp.bool(False),
                    center,
                    use_geometry,
                    center,
                    radius,
                    min_count,
                    collected,
                    queue,
                    visited,
                    mask,
                    ext_dist,
                    ext_idx,
                    visited_tag,
                    visited_tag_mask,
                    visited_n,
                    q_tail,
                    ext_n,
                    clipped,
                )
                if full:
                    break
            continue
        # Four entries a step on CUDA (``array.row_chunk_entries``): a step's column and position
        # loads are in flight together, where an entry a step waited on each column, then its
        # position, before the next. The visits stay in row order, so the queue is the entry-a-step
        # one entry for entry.
        for k in range(start, end, 4):
            ring = row_chunk_entries(adj_columns, k, end)
            p0 = bfs_neighbor_position(vertices, use_geometry, ring[0])
            p1 = bfs_neighbor_position(vertices, use_geometry, ring[1])
            p2 = bfs_neighbor_position(vertices, use_geometry, ring[2])
            p3 = bfs_neighbor_position(vertices, use_geometry, ring[3])
            visited_n, q_tail, ext_n, clipped, full = bfs_visit_neighbor(
                ring[0],
                vertices,
                wp.bool(True),
                p0,
                use_geometry,
                center,
                radius,
                min_count,
                collected,
                queue,
                visited,
                mask,
                ext_dist,
                ext_idx,
                visited_tag,
                visited_tag_mask,
                visited_n,
                q_tail,
                ext_n,
                clipped,
            )
            if not full and k + 1 < end:
                visited_n, q_tail, ext_n, clipped, full = bfs_visit_neighbor(
                    ring[1],
                    vertices,
                    wp.bool(True),
                    p1,
                    use_geometry,
                    center,
                    radius,
                    min_count,
                    collected,
                    queue,
                    visited,
                    mask,
                    ext_dist,
                    ext_idx,
                    visited_tag,
                    visited_tag_mask,
                    visited_n,
                    q_tail,
                    ext_n,
                    clipped,
                )
            if not full and k + 2 < end:
                visited_n, q_tail, ext_n, clipped, full = bfs_visit_neighbor(
                    ring[2],
                    vertices,
                    wp.bool(True),
                    p2,
                    use_geometry,
                    center,
                    radius,
                    min_count,
                    collected,
                    queue,
                    visited,
                    mask,
                    ext_dist,
                    ext_idx,
                    visited_tag,
                    visited_tag_mask,
                    visited_n,
                    q_tail,
                    ext_n,
                    clipped,
                )
            if not full and k + 3 < end:
                visited_n, q_tail, ext_n, clipped, full = bfs_visit_neighbor(
                    ring[3],
                    vertices,
                    wp.bool(True),
                    p3,
                    use_geometry,
                    center,
                    radius,
                    min_count,
                    collected,
                    queue,
                    visited,
                    mask,
                    ext_dist,
                    ext_idx,
                    visited_tag,
                    visited_tag_mask,
                    visited_n,
                    q_tail,
                    ext_n,
                    clipped,
                )
            if full:
                break
    if full:
        # What the skipped dequeues would have counted.
        collected = q_tail

    # Drained candidates are appended to the queue (not re-expanded from it) so the queue prefix
    # stays the complete collected set. The main loop exits with collected == q_tail, so with the
    # default min_count << queue capacity the drain never sees a full queue; only a pathological
    # min_count > capacity can overflow here, dropping the surplus like the main phase does.
    while ext_n > wp.int32(0) and collected < min_count:
        # Remove the nearest candidate (swap-remove); the loop guard ensures ``ext_n > 0``.
        best = wp.int32(0)
        best_distance = ext_dist[0]
        for slot in range(1, ext_n):
            update_argmin(best_distance, best, ext_dist[slot], slot)
        cand = ext_idx[best]
        ext_n = ext_n - wp.int32(1)
        ext_dist[best] = ext_dist[ext_n]
        ext_idx[best] = ext_idx[ext_n]

        if q_tail < queue_cap:
            queue[q_tail] = cand
            q_tail += wp.int32(1)
            collected += wp.int32(1)
        else:
            clipped = wp.bool(True)
            continue

        start = adj_offsets[cand]
        end = adj_offsets[cand + 1]
        for k in range(start, end):
            neighbor = adj_columns[k]
            is_new, visited_n = bfs_visited_insert(
                visited, mask, neighbor, visited_n, visited_tag, visited_tag_mask
            )
            if not is_new:
                continue
            distance = bfs_center_distance(
                use_geometry, center, bfs_neighbor_position(vertices, use_geometry, neighbor)
            )
            ext_n = bfs_extras_push_nearest(ext_dist, ext_idx, distance, neighbor, ext_n)

    # A visited-table drop leaves ``visited_n`` one past the fill bound (``bfs_visited_insert``).
    if clipped or visited_n > _VISITED_MAX_FILL:
        wp.atomic_add(out_overflow, 0, 1)
    return collected


@wp.func
def patch_slot(vertex: wp.int32, table: wp.array[wp.int32]) -> wp.int32:
    # The slot of ``table`` that holds ``vertex``, or the empty one its probe ends at. A slot is a
    # (vertex, local index) pair of entries, the vertex ``-1`` where it is empty.
    mask = table.shape[0] // 2 - 1
    slot = kernel_grouping.hash_slot(vertex, mask)
    while table[2 * slot] != vertex and table[2 * slot] != wp.int32(-1):
        slot = kernel_grouping.next_slot(slot, mask)
    return slot


@wp.func
def beyond_box(p: wp.vec3, lower: wp.vec3, upper: wp.vec3, radius: wp.float32) -> wp.bool:
    # Whether ``p`` lies ``radius`` or more from the box, and so in no ball about a point of it.
    outside = wp.max(wp.max(lower - p, p - upper), wp.vec3(0.0, 0.0, 0.0))
    return wp.length(outside) >= radius


@wp.func
def patch_insert(
    vertex: wp.int32,
    vertices: wp.array[wp.vec3],
    adj_offsets: wp.array[wp.int32],
    lower: wp.vec3,
    upper: wp.vec3,
    radius: wp.float32,
    table: wp.array[wp.int32],
    members: wp.array[wp.int32],
    row_starts: wp.array[wp.int32],
    n_entries: wp.int32,
    cursors: wp.array[wp.int32],
) -> wp.bool:
    # Add ``vertex`` to the block's patch when it lies within ``radius`` of the sources' box and is
    # not there yet. ``False`` when the patch has no room for it, or for its row: it then reads as
    # outside the patch, or as a member whose row start is ``-1``.
    p = vertices[vertex]
    if beyond_box(p, lower, upper, radius):
        return wp.bool(True)
    slot = patch_slot(vertex, table)
    while table[2 * slot] != vertex:
        if wp.atomic_cas(table, 2 * slot, wp.int32(-1), vertex) == wp.int32(-1):
            degree = adj_offsets[vertex + 1] - adj_offsets[vertex]
            local = wp.atomic_add(cursors, 0, 1)
            entry = wp.atomic_add(cursors, 1, degree)
            if local >= members.shape[0]:
                table[2 * slot + 1] = wp.int32(-1)
                return wp.bool(False)
            row_fits = entry + degree <= n_entries
            table[2 * slot + 1] = local
            members[local] = vertex
            row_starts[local] = wp.where(row_fits, entry, wp.int32(-1))
            return row_fits
        # Another lane took the slot: this vertex, or one its probe walks past.
        slot = patch_slot(vertex, table)
    return wp.bool(True)


@wp.func
def shared_patch_build(
    source: wp.int32,
    lane: wp.int32,
    truncate: wp.bool,
    vertices: wp.array[wp.vec3],
    adj_offsets: wp.array[wp.int32],
    adj_columns: wp.array[wp.int32],
    radius: wp.float32,
    table: wp.array[wp.int32],
    members: wp.array[wp.int32],
    row_starts: wp.array[wp.int32],
    entries: wp.array[wp.int32],
    cursors: wp.array[wp.int32],
) -> wp.int32:
    """
    Gather the piece of the graph a block's sources can reach, cooperatively; return its size.

    ``source`` is the lane's own, ``-1`` for none. The patch holds every vertex reachable from a
    source through vertices within ``radius`` of the sources' bounding box, so it holds each
    source's whole ball. Vertex ``local`` of the patch is ``members[local]``, and its row is
    ``entries[start : start + degree]`` with ``row_starts[local] = start | degree << 16``: the
    neighbours in the graph's row order, as local indices, ``-1`` for one outside the patch. The
    numbering is arrival order, so only what does not depend on it may be read off the patch.

    Returns ``-1`` where the sources spread too far apart to share a patch or it outgrows its
    capacities; with ``truncate`` a patch that outgrows them ends there instead, some rings of
    neighbours out from the sources: a row then lists a vertex in no source's ball as
    ``PATCH_OUTSIDE`` and any other the patch does not hold as ``-1``, and a row start of ``-1`` is
    a row it does not hold. Every lane of the block must call it, and it returns past
    a barrier.
    """
    width = wp.block_dim()
    here = wp.vec3(0.0, 0.0, 0.0)
    if source >= 0:
        here = vertices[source]
    lower = wp.vec3(0.0, 0.0, 0.0)
    upper = wp.vec3(0.0, 0.0, 0.0)
    for axis in range(3):
        lower[axis] = block_min(wp.where(source >= 0, here[axis], wp.inf))
        upper[axis] = block_max(wp.where(source >= 0, here[axis], -wp.inf))
    # Negated, so a NaN position declines too.
    if not (wp.length(upper - lower) < _PATCH_SPAN * radius):
        return wp.int32(-1)
    for slot in range(lane, table.shape[0] // 2, width):
        table[2 * slot] = wp.int32(-1)
    if lane < 2:
        cursors[lane] = wp.int32(0)
    if width == 1:
        cursors[1] = wp.int32(0)
    block_barrier()

    fits = wp.bool(True)
    if source >= 0:
        fits = patch_insert(
            source,
            vertices,
            adj_offsets,
            lower,
            upper,
            radius,
            table,
            members,
            row_starts,
            entries.shape[0],
            cursors,
        )
    head = wp.int32(0)
    size = wp.int32(0)
    while True:
        # Its two reductions are the barrier between a round's inserts and the next one's reads.
        full = block_sum(wp.where(fits, wp.int32(0), wp.int32(1))) != 0
        if full and not truncate:
            return wp.int32(-1)
        size = wp.min(cursors[0], members.shape[0])
        block_barrier()
        if size == head or full:
            break
        for local in range(head + lane, size, width):
            vertex = members[local]
            for k in range(adj_offsets[vertex], adj_offsets[vertex + 1]):
                fits = patch_insert(
                    adj_columns[k],
                    vertices,
                    adj_offsets,
                    lower,
                    upper,
                    radius,
                    table,
                    members,
                    row_starts,
                    entries.shape[0],
                    cursors,
                )
                if not fits:
                    break
            if not fits:
                break
        head = size

    for local in range(lane, size, width):
        vertex = members[local]
        begin = adj_offsets[vertex]
        degree = adj_offsets[vertex + 1] - begin
        start = row_starts[local]
        if start < 0:
            continue
        row_starts[local] = start | (degree << 16)
        for k in range(degree):
            neighbor = adj_columns[begin + k]
            slot = patch_slot(neighbor, table)
            entry = wp.where(table[2 * slot] == wp.int32(-1), wp.int32(-1), table[2 * slot + 1])
            if truncate and entry < 0 and beyond_box(vertices[neighbor], lower, upper, radius):
                entry = PATCH_OUTSIDE
            entries[start + k] = entry
    block_barrier()
    return size


@wp.func
def shared_patch_collect(
    source: wp.int32,
    vertices: wp.array[wp.vec3],
    radius: wp.float32,
    size: wp.int32,
    members: wp.array[wp.int32],
    row_starts: wp.array[wp.int32],
    entries: wp.array[wp.int32],
    queue: wp.array[wp.int32],
) -> tuple[wp.int32, wp.bool]:
    """
    ``per_source_bfs_collect``'s geodesic walk over a ``shared_patch_build`` patch.

    The rows keep the graph's order, so ``queue`` receives the same vertices in the same order.
    Whether a vertex is in the ball and not queued yet is one bit, so an entry costs no probe and no
    distance. Returns ``(count, clipped)``. There is no nearest fallback: a caller with ``count``
    under its ``min_count`` walks the source again with the plain form.
    """
    center = vertices[source]
    waiting = _PatchBits()
    word = wp.uint32(0)
    own = wp.int32(0)
    for local in range(size):
        vertex = members[local]
        if vertex == source:
            own = local
        elif wp.length(vertices[vertex] - center) < radius:
            word |= wp.uint32(1) << wp.uint32(local & 31)
        if (local & 31) == 31 or local == size - 1:
            waiting[local >> 5] = word
            word = wp.uint32(0)

    # Local indices while it is walked, the vertices once it is done.
    queue[0] = own
    q_head = wp.int32(0)
    q_tail = wp.int32(1)
    clipped = wp.bool(False)
    while q_head < q_tail and not clipped:
        row = row_starts[queue[q_head]]
        q_head += wp.int32(1)
        start = row & wp.int32(0xFFFF)
        for k in range(start, start + (row >> 16)):
            local = entries[k]
            if local < 0:
                continue
            word = waiting[local >> 5]
            bit = wp.uint32(1) << wp.uint32(local & 31)
            if (word & bit) == wp.uint32(0):
                continue
            if q_tail == queue.shape[0]:
                clipped = wp.bool(True)
                break
            waiting[local >> 5] = word ^ bit
            queue[q_tail] = local
            q_tail += wp.int32(1)
    for k in range(q_tail):
        queue[k] = members[queue[k]]
    return q_tail, clipped


@wp.func
def truncated_patch_collect(
    source: wp.int32,
    radius: wp.float32,
    table: wp.array[wp.int32],
    members: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
    row_starts: wp.array[wp.int32],
    entries: wp.array[wp.int32],
    queue: wp.array[wp.int32],
) -> tuple[wp.int32, wp.bool]:
    """
    ``shared_patch_collect`` over a truncated patch; a count of ``-1`` where it meets the cut.

    Every vertex the walk reaches is tested by its own distance to the source, so the ball is the
    plain walk's, vertex for vertex in its order, unless a row it needs is missing or lists a
    vertex the patch has no room for. A vertex is tested when first seen, not in a pass over the
    patch ahead of the walk, which would read ``CERTIFIED_VERTICES`` positions for a ball of a third
    as many. ``positions`` are the patch's own. ``certified_ball_collect`` is the edge-path form.
    """
    seen = _CertifiedBits()
    own = table[2 * patch_slot(source, table) + 1]
    if own < 0:
        return wp.int32(-1), wp.bool(False)
    center = positions[own]
    seen[own >> 5] = wp.uint32(1) << wp.uint32(own & 31)
    queue[0] = own
    q_head = wp.int32(0)
    q_tail = wp.int32(1)
    clipped = wp.bool(False)
    cut = wp.bool(False)
    while q_head < q_tail and not clipped and not cut:
        row = row_starts[queue[q_head]]
        q_head += wp.int32(1)
        if row < 0:
            return wp.int32(-1), wp.bool(False)
        start = row & wp.int32(0xFFFF)
        end = start + (row >> 16)
        for k in range(start, end, 4):
            ring = row_chunk_entries(entries, k, end)
            for c in range(4):
                local = ring[c]
                if k + c >= end or clipped or cut or local == PATCH_OUTSIDE:
                    continue
                if local < 0:
                    cut = wp.bool(True)
                    continue
                word = seen[local >> 5]
                bit = wp.uint32(1) << wp.uint32(local & 31)
                if (word & bit) != wp.uint32(0):
                    continue
                seen[local >> 5] = word | bit
                if wp.length(positions[local] - center) < radius:
                    if q_tail == queue.shape[0]:
                        clipped = wp.bool(True)
                    else:
                        queue[q_tail] = local
                        q_tail += wp.int32(1)
            if clipped or cut:
                break
    if cut:
        return wp.int32(-1), wp.bool(False)
    for k in range(q_tail):
        queue[k] = members[queue[k]]
    return q_tail, clipped


@wp.func
def certified_ball_collect(
    source: wp.int32,
    radius: wp.float32,
    table: wp.array[wp.int32],
    members: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
    row_starts: wp.array[wp.int32],
    entries: wp.array[wp.int32],
    queue: wp.array[wp.int32],
) -> tuple[wp.int32, wp.bool]:
    """
    Read an edge-path ball off a truncated ``shared_patch_build`` patch, ``-1`` where it cannot.

    A plain breadth-first walk, no distance test: every vertex is queued when first seen, with the
    length of the tree path that found it, and the walk gives up when one of these is not under
    ``radius`` or a row it needs is cut. Where it does not, the walk
    (``neighbors.query_edge_path_ball_collect``) lists exactly its queue: labels start at the tree's
    lengths and only fall, so no relaxation of a new vertex is refused, and a vertex queued again
    finds all its neighbours known: new vertices come in breadth-first order. That is most balls
    that fill their row, whose radius is well past the vertices it holds.

    A length is held in ``2 ** CERTIFIED_LEVEL_BITS``-ths of the radius, each edge rounded up by at
    least one, which covers the rounding of a ``float32`` path sum and of a straight line's length.
    ``positions`` are the patch's own. Returns ``(count, clipped)``, as ``shared_patch_collect``.
    """
    local_mask = wp.int32((1 << CERTIFIED_LOCAL_BITS) - 1)
    scale = wp.float32(_CERTIFIED_LEVELS) / radius
    seen = _CertifiedBits()
    own = table[2 * patch_slot(source, table) + 1]
    if own < 0:
        return wp.int32(-1), wp.bool(False)
    seen[own >> 5] = wp.uint32(1) << wp.uint32(own & 31)
    queue[0] = own
    q_head = wp.int32(0)
    q_tail = wp.int32(1)
    clipped = wp.bool(False)
    cut = wp.bool(False)
    while q_head < q_tail and not clipped and not cut:
        item = queue[q_head]
        q_head += wp.int32(1)
        current = item & local_mask
        row = row_starts[current]
        if row < 0:
            return wp.int32(-1), wp.bool(False)
        origin = positions[current]
        start = row & wp.int32(0xFFFF)
        end = start + (row >> 16)
        # Four entries a step, as in ``per_source_bfs_collect``: 0.8x an entry a step on ``lucy``.
        for k in range(start, end, 4):
            ring = row_chunk_entries(entries, k, end)
            for c in range(4):
                if k + c >= end or clipped or cut:
                    continue
                local = ring[c]
                if local < 0:
                    cut = wp.bool(True)
                    continue
                word = seen[local >> 5]
                bit = wp.uint32(1) << wp.uint32(local & 31)
                if (word & bit) != wp.uint32(0):
                    continue
                step = wp.length(positions[local] - origin) * scale
                level = wp.int32(_CERTIFIED_LEVELS)
                # A step past the radius, or a NaN position's, keeps the level that gives up.
                if step < wp.float32(_CERTIFIED_LEVELS):
                    level = (item >> wp.int32(CERTIFIED_LOCAL_BITS)) + wp.int32(step) + wp.int32(2)
                if level >= _CERTIFIED_LEVELS:
                    cut = wp.bool(True)
                elif q_tail == queue.shape[0]:
                    clipped = wp.bool(True)
                else:
                    seen[local >> 5] = word | bit
                    queue[q_tail] = local | (level << wp.int32(CERTIFIED_LOCAL_BITS))
                    q_tail += wp.int32(1)
            if clipped or cut:
                break
    if cut:
        return wp.int32(-1), wp.bool(False)
    for k in range(q_tail):
        queue[k] = members[queue[k] & local_mask]
    return q_tail, clipped


@wp.func
def ball_row_bounds(
    neighbor_offsets: wp.array[wp.int32], row_stride: wp.int32, vertex: wp.int32, t: wp.int32
) -> tuple[wp.int32, wp.int32]:
    """
    ``(begin, end)`` of ``vertex``'s geodesic ball in either layout ``neighbors`` hands out.

    At ``row_stride == 0`` the packed list of ``neighbors.geodesic_ball``: ``neighbor_offsets`` are
    its terminated ``(n + 1)`` CSR row bounds. Otherwise one chunk of ``per_source_bfs_collect``'s
    queue rows, flattened: thread ``t`` of the chunk owns row ``t`` of ``row_stride`` slots and
    ``neighbor_offsets`` are the per-vertex counts. Both list the same entries in the same order.
    """
    begin = t * row_stride
    end = begin + neighbor_offsets[vertex]
    if row_stride == wp.int32(0):
        begin = neighbor_offsets[vertex]
        end = neighbor_offsets[vertex + 1]
    return begin, end
