"""
Vertex operators built from each vertex's own corners, with no sort of keys (CUDA).

The entries of a mesh's vertex operator -- a cotangent, umbrella or graph Laplacian -- are a
vertex's neighbours, and those are named by its own corners: each gives the vertex after it and the
vertex before it in its face. So the corners are listed by vertex, a thread a row loads its
corners' neighbours into registers and orders them there (``array.sorted_register_row``), and a run
of equal neighbours is one entry, its length the faces on that edge. One launch counts the entries
and one, after a scan, writes columns and values together. The rows that keep more corners than the
registers hold are a launch of their own (``*_long_rows``), run only where there are any, and a hub
past ``RING_LONG_CORNERS`` sends the mesh back to the build from sorted keys
(``laplacian._mesh_operator_pattern``), whose matrices these are bit for bit.

The neighbours alone (``_common.face_neighbor_lists``) are listed a step earlier: a corner is stored
as its two neighbours rather than as its index, so ordering a row chases nothing.
"""

import warp as wp

from ordito.constants import INT32_MAX_CONSTANT, UINT64_MAX_CONSTANT
from ordito.kernels.array import OverloadTable, claim_row_slot, sort_segment, sorted_register_row
from ordito.kernels.laplacian import edge_weight

# Corners of a vertex whose neighbours the registers hold, two a corner: a scanned mesh's valences
# pass 8 at 3 % of the vertices and 12 at one in ten thousand, and 8, 10 and 12 were equally fast.
RING_CORNERS = 12
# Corners from which a row is not walked by one thread, whose walk is quadratic in them.
RING_LONG_CORNERS = 64
ring_row = wp.types.vector(length=2 * RING_CORNERS, dtype=wp.uint64)
link_row = wp.types.vector(length=2 * RING_CORNERS, dtype=wp.int32)

# Every loop over a row's registers is unrolled: one indexed at run time spills them, 9x the time.
wp.set_module_options({"enable_backward": False, "max_unroll": 2 * RING_CORNERS + 1})

# The operators: those up to ``RING_LAST_WITH_DIAGONAL`` store every vertex's diagonal (a vertex
# without a face only the graph Laplacian's), where a degenerate face's self-edge lands too; the
# umbrellas store one only for such an edge. (The kernels take it as ``kind``: ``operator`` is a
# C++ keyword.)
RING_COTMATRIX = 0
RING_GRAPH = 1
RING_FACE_WEIGHTED = 2
RING_LAST_WITH_DIAGONAL = 2
RING_UMBRELLA = 3
RING_UMBRELLA_DIRECTED = 4


@wp.kernel
def scatter_corners(
    faces: wp.array[wp.int32], out_offsets: wp.array[wp.int32], out_corners: wp.array[wp.int32]
) -> None:
    # Each vertex's corners, in arrival order: the row kernels put what they read in order.
    corner = wp.int32(wp.tid())
    out_corners[claim_row_slot(out_offsets, faces[corner])] = corner


# One face in this many is read by ``count_far_faces``.
FAR_FACE_STRIDE = 1024


@wp.kernel
def count_far_faces(
    faces: wp.array[wp.int32], n_vertices: wp.int32, out_far: wp.array[wp.int32]
) -> None:
    # The sampled faces whose next one lies far off in the vertices' order, one in
    # ``FAR_FACE_STRIDE`` (``adjacency.count_edge_buckets_by_end``'s test).
    f = wp.int32(wp.tid()) * FAR_FACE_STRIDE
    if wp.abs(faces[3 * f + 3] - faces[3 * f]) > n_vertices // 16:
        wp.atomic_add(out_far, 0, 1)


@wp.func
def ring_neighbor(
    faces: wp.array[wp.int32], corner: wp.int32, side: wp.int32
) -> tuple[wp.int32, wp.int32]:
    # The vertex after (``side == 0``) or before ``corner`` in its face, and the third corner, whose
    # angle weights the edge to it.
    e = corner % 3
    first = corner - e
    return faces[first + (e + 1 + side) % 3], first + (e + 2 - side) % 3


@wp.func
def ring_side_counts(neighbor: wp.int32, i: wp.int32, side: wp.int32, kind: wp.int32) -> wp.bool:
    # Whether a neighbour is an entry of row ``i``'s ring: the directed umbrella takes one side, and
    # a self-edge is not one where the row has a diagonal of its own.
    return (kind != RING_UMBRELLA_DIRECTED or side == 0) and (
        kind > RING_LAST_WITH_DIAGONAL or neighbor != i
    )


@wp.func
def ring_words(
    faces: wp.array[wp.int32],
    corners: wp.array[wp.int32],
    start: wp.int32,
    n: wp.int32,
    i: wp.int32,
    kind: wp.int32,
) -> ring_row:
    # Row ``i``'s ``1 <= n <= RING_CORNERS`` corners as ``(neighbour, third corner)`` words in
    # ascending order, the unused ones ``UINT64_MAX``.
    row = ring_row()
    for k in range(RING_CORNERS):
        corner = corners[start + wp.min(k, n - 1)]
        for side in range(2):
            neighbor, third = ring_neighbor(faces, corner, side)
            word = (wp.uint64(neighbor) << wp.uint64(32)) | wp.uint64(third)
            row[2 * k + side] = wp.where(
                k < n and ring_side_counts(neighbor, i, side, kind), word, UINT64_MAX_CONSTANT
            )
    return sorted_register_row(row)


@wp.func
def ring_column(word: wp.uint64) -> wp.int32:
    # A word's neighbour, past every vertex for an unused one.
    return wp.where(
        word == UINT64_MAX_CONSTANT, INT32_MAX_CONSTANT, wp.int32(word >> wp.uint64(32))
    )


@wp.func
def next_ring_column(
    faces: wp.array[wp.int32],
    corners: wp.array[wp.int32],
    start: wp.int32,
    n: wp.int32,
    i: wp.int32,
    kind: wp.int32,
    after: wp.int32,
) -> wp.int32:
    # The least neighbour of a long row past ``after``, or ``INT32_MAX``.
    least = wp.int32(INT32_MAX_CONSTANT)
    for k in range(start, start + n):
        for side in range(2):
            neighbor, _third = ring_neighbor(faces, corners[k], side)
            if neighbor > after and ring_side_counts(neighbor, i, side, kind):
                least = wp.min(least, neighbor)
    return least


@wp.func
def ring_multiplicity_and_next(
    faces: wp.array[wp.int32],
    corners: wp.array[wp.int32],
    start: wp.int32,
    n: wp.int32,
    i: wp.int32,
    kind: wp.int32,
    column: wp.int32,
) -> tuple[wp.int32, wp.int32]:
    # The corners of a long row that name ``column``, and ``next_ring_column`` after it.
    found = wp.int32(0)
    least = wp.int32(INT32_MAX_CONSTANT)
    for k in range(start, start + n):
        for side in range(2):
            neighbor, _third = ring_neighbor(faces, corners[k], side)
            if neighbor >= column and ring_side_counts(neighbor, i, side, kind):
                if neighbor == column:
                    found += 1
                else:
                    least = wp.min(least, neighbor)
    return found, least


@wp.kernel
def count_ring_entries(
    corner_offsets: wp.array[wp.int32],
    corners: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    kind: wp.int32,
    out_counts: wp.array[wp.int32],
    out_long: wp.array[wp.int32],
) -> None:
    # Row ``i``'s entries into ``out_counts[i]``. ``out_long[0]`` is set by a row the registers do
    # not hold, ``out_long[1]`` by one too long for a thread, whose count is then not taken.
    i = wp.int32(wp.tid())
    start = corner_offsets[i]
    n = corner_offsets[i + 1] - start
    found = wp.int32(0)
    if n > RING_LONG_CORNERS:
        out_long[1] = 1
        return
    if n > RING_CORNERS:
        out_long[0] = 1
        column = next_ring_column(faces, corners, start, n, i, kind, -1)
        while column != INT32_MAX_CONSTANT:
            found += 1
            column = next_ring_column(faces, corners, start, n, i, kind, column)
    elif n > 0:
        words = ring_words(faces, corners, start, n, i, kind)
        last = wp.int32(-1)
        for k in range(2 * RING_CORNERS):
            column = ring_column(words[k])
            if column != INT32_MAX_CONSTANT and column != last:
                found += 1
            last = column
    if kind == RING_GRAPH or (kind <= RING_LAST_WITH_DIAGONAL and n > 0):
        found += 1
    out_counts[i] = found


@wp.kernel
def ring_cotmatrix_rows(
    corner_offsets: wp.array[wp.int32],
    corners: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    cot_entries: wp.array2d[wp.Float],
    offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.Float],
) -> None:
    # The cotangent Laplacian's rows (``laplacian.signed_cotmatrix_row``): an off-diagonal entry is
    # the sum of its half-cotangents in the order of their corners, each cast once, the diagonal
    # minus the row's sum in column order.
    i = wp.int32(wp.tid())
    start = corner_offsets[i]
    n = corner_offsets[i + 1] - start
    if n == 0 or n > RING_CORNERS:
        return
    words = ring_words(faces, corners, start, n, i, RING_COTMATRIX)
    at = offsets[i]
    zero = type(out_values[0])(0.0)
    diagonal = wp.int32(-1)
    column = wp.int32(-1)
    value = type(zero)(0.0)
    total = type(zero)(0.0)
    for k in range(2 * RING_CORNERS + 1):
        word = words[wp.min(k, 2 * RING_CORNERS - 1)]
        following = wp.where(k < 2 * RING_CORNERS, ring_column(word), INT32_MAX_CONSTANT)
        if following != column:
            if column >= 0 and column != INT32_MAX_CONSTANT:
                out_columns[at] = column
                out_values[at] = value
                total += value
                at += 1
            if diagonal < 0 and following > i:
                diagonal = at
                at += 1
            column = following
            value = type(zero)(0.0)
        if following != INT32_MAX_CONSTANT:
            third = wp.int32(word & wp.uint64(0xFFFFFFFF))
            value += type(zero)(cot_entries[third // 3, third % 3])
    out_columns[diagonal] = i
    out_values[diagonal] = -total


@wp.kernel
def ring_cotmatrix_long_rows(
    corner_offsets: wp.array[wp.int32],
    corners: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    cot_entries: wp.array2d[wp.Float],
    offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.Float],
) -> None:
    # ``ring_cotmatrix_rows`` for the rows its registers do not hold: the corners are put in order
    # first, and each column sums its half-cotangents in that order, in the pass over them that
    # finds the next column above it too.
    i = wp.int32(wp.tid())
    start = corner_offsets[i]
    n = corner_offsets[i + 1] - start
    if n <= RING_CORNERS:
        return
    sort_segment(corner_offsets, corners, i)
    zero = type(out_values[0])(0.0)
    diagonal = wp.int32(-1)
    column = next_ring_column(faces, corners, start, n, i, RING_COTMATRIX, -1)
    total = type(zero)(0.0)
    for at in range(offsets[i], offsets[i + 1]):
        if diagonal < 0 and column > i:
            diagonal = at
            continue
        value = type(zero)(0.0)
        following = wp.int32(INT32_MAX_CONSTANT)
        for k in range(start, start + n):
            for side in range(2):
                neighbor, third = ring_neighbor(faces, corners[k], side)
                if neighbor == column:
                    value += type(zero)(cot_entries[third // 3, third % 3])
                elif neighbor > column and neighbor != i:
                    following = wp.min(following, neighbor)
        out_columns[at] = column
        out_values[at] = value
        total += value
        column = following
    out_columns[diagonal] = i
    out_values[diagonal] = -total


@wp.func
def ring_umbrella_entry(
    one: wp.Float,
    i: wp.int32,
    column: wp.int32,
    multiplicity: wp.int32,
    rim: wp.bool,
    vertices: wp.array[wp.vec3],
    equal_weight: wp.int32,
    kind: wp.int32,
) -> wp.Float:
    # An off-diagonal entry before its row is normalized, from the corners naming its column
    # (``laplacian.laplacian_rows`` and ``face_weighted_laplacian_rows`` say what each operator
    # takes).
    if kind == RING_GRAPH:
        return one
    if kind == RING_FACE_WEIGHTED:
        return wp.where(rim, type(one)(wp.where(multiplicity == 1, 1, 0)), type(one)(multiplicity))
    weight = type(one)(edge_weight(i, column, vertices, equal_weight))
    value = type(one)(0.0)
    if kind == RING_UMBRELLA_DIRECTED:
        for _face in range(multiplicity):
            value += weight
    else:
        value = weight
        if column == i:
            value += weight
    return value


@wp.func
def ring_umbrella_diagonal(
    one: wp.Float, entries: wp.int32, rim: wp.bool, total: wp.Float, kind: wp.int32
) -> tuple[wp.Float, wp.Float]:
    # The diagonal of a row of ``entries``, where the operator has one, and what the row is divided
    # by: its sum in column order, or one for the graph Laplacian and a row that sums to nothing.
    if kind == RING_GRAPH:
        return -type(one)(entries - 1), one
    diagonal = type(one)(0.0)
    if kind == RING_FACE_WEIGHTED:
        diagonal = wp.where(rim, type(one)(2.0), one)
    whole = total + diagonal
    return diagonal, wp.where(whole > type(one)(0.0), whole, one)


@wp.kernel
def ring_umbrella_rows(
    corner_offsets: wp.array[wp.int32],
    corners: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    equal_weight: wp.int32,
    kind: wp.int32,
    offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.Float],
) -> None:
    # The rows of the operators whose weights are no cotangents, by ``kind``.
    i = wp.int32(wp.tid())
    start = corner_offsets[i]
    n = corner_offsets[i + 1] - start
    if n > RING_CORNERS or offsets[i] == offsets[i + 1]:
        return
    one = type(out_values[0])(1.0)
    if n == 0:
        out_columns[offsets[i]] = i
        out_values[offsets[i]] = -type(one)(0.0)
        return
    words = ring_words(faces, corners, start, n, i, kind)
    rim = wp.bool(False)
    if kind == RING_FACE_WEIGHTED:
        for k in range(2 * RING_CORNERS):
            column = ring_column(words[k])
            before = ring_column(words[wp.max(k - 1, 0)])
            after = ring_column(words[wp.min(k + 1, 2 * RING_CORNERS - 1)])
            if (
                column != INT32_MAX_CONSTANT
                and (k == 0 or before != column)
                and (k == 2 * RING_CORNERS - 1 or after != column)
            ):
                rim = True
    # Once over the entries for their sum, which divides them, and once to write them divided.
    total = type(one)(0.0)
    diagonal = type(one)(0.0)
    divisor = type(one)(1.0)
    for write in range(2):
        if write == 1:
            diagonal, divisor = ring_umbrella_diagonal(
                one, offsets[i + 1] - offsets[i], rim, total, kind
            )
        at = offsets[i]
        placed = wp.bool(kind > RING_LAST_WITH_DIAGONAL)
        column = wp.int32(-1)
        multiplicity = wp.int32(0)
        for k in range(2 * RING_CORNERS + 1):
            word = words[wp.min(k, 2 * RING_CORNERS - 1)]
            following = wp.where(k < 2 * RING_CORNERS, ring_column(word), INT32_MAX_CONSTANT)
            if following != column:
                if column >= 0 and column != INT32_MAX_CONSTANT:
                    value = ring_umbrella_entry(
                        one, i, column, multiplicity, rim, vertices, equal_weight, kind
                    )
                    if write == 1:
                        out_columns[at] = column
                        out_values[at] = value / divisor
                    else:
                        total += value
                    at += 1
                if not placed and following > i:
                    if write == 1:
                        out_columns[at] = i
                        out_values[at] = diagonal / divisor
                    placed = True
                    at += 1
                column = following
                multiplicity = 0
            multiplicity += 1


@wp.kernel
def ring_umbrella_long_rows(
    corner_offsets: wp.array[wp.int32],
    corners: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    equal_weight: wp.int32,
    kind: wp.int32,
    offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.Float],
) -> None:
    # ``ring_umbrella_rows`` for the rows its registers do not hold.
    i = wp.int32(wp.tid())
    start = corner_offsets[i]
    n = corner_offsets[i + 1] - start
    if n <= RING_CORNERS:
        return
    one = type(out_values[0])(1.0)
    rim = wp.bool(False)
    diagonal = wp.int32(-1)
    column = next_ring_column(faces, corners, start, n, i, kind, -1)
    for at in range(offsets[i], offsets[i + 1]):
        if kind <= RING_LAST_WITH_DIAGONAL and diagonal < 0 and column > i:
            diagonal = at
            out_columns[at] = i
            continue
        out_columns[at] = column
        multiplicity, column = ring_multiplicity_and_next(faces, corners, start, n, i, kind, column)
        rim = rim or multiplicity == 1
        # Until the rim is known, which the entries are formed by.
        out_values[at] = type(one)(multiplicity)
    total = type(one)(0.0)
    for at in range(offsets[i], offsets[i + 1]):
        if at != diagonal:
            value = ring_umbrella_entry(
                one, i, out_columns[at], wp.int32(out_values[at]), rim, vertices, equal_weight, kind
            )
            out_values[at] = value
            total += value
    own, divisor = ring_umbrella_diagonal(one, offsets[i + 1] - offsets[i], rim, total, kind)
    if diagonal >= 0:
        out_values[diagonal] = own
    for at in range(offsets[i], offsets[i + 1]):
        out_values[at] = out_values[at] / divisor


@wp.func
def ring_first_slot(corner_start: wp.int32, kind: wp.int32) -> wp.int32:
    # Where a row's contributors start in the pattern's table: a slot a corner and side its operator
    # takes.
    return wp.where(kind == RING_UMBRELLA_DIRECTED, corner_start, 2 * corner_start)


@wp.func
def ring_contributor(third: wp.int32, kind: wp.int32) -> wp.int32:
    # What the pattern's table holds for a word: the corner opposite the edge or, for the directed
    # umbrella, the halfedge itself.
    return wp.where(kind == RING_UMBRELLA_DIRECTED, third - third % 3 + (third % 3 + 1) % 3, third)


@wp.func
def ring_pattern_kind(kind: wp.int32) -> wp.int32:
    # The operator whose words a pattern's row takes: a self-edge's are the diagonal's run, so that
    # the entries' runs tile the table.
    return wp.where(kind == RING_UMBRELLA_DIRECTED, RING_UMBRELLA_DIRECTED, RING_UMBRELLA)


@wp.kernel
def ring_pattern_rows(
    corner_offsets: wp.array[wp.int32],
    corners: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    kind: wp.int32,
    offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_run_start: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # The rows of a reusable pattern (``laplacian.MeshOperatorPattern``): each entry's column, where
    # its run of contributors starts in ``out_order``, and the runs, a row's sorted words. An
    # entry's run ends where the next one's starts, the last one's at the table's end.
    i = wp.int32(wp.tid())
    start = corner_offsets[i]
    n = corner_offsets[i + 1] - start
    at = offsets[i]
    first = ring_first_slot(start, kind)
    if i + 2 == offsets.shape[0]:
        out_run_start[offsets[i + 1]] = first + ring_first_slot(n, kind)
    if n > RING_CORNERS:
        return
    if n == 0:
        if at < offsets[i + 1]:
            out_columns[at] = i
            out_run_start[at] = first
        return
    words = ring_words(faces, corners, start, n, i, ring_pattern_kind(kind))
    placed = wp.bool(kind > RING_LAST_WITH_DIAGONAL)
    column = wp.int32(-1)
    for k in range(2 * RING_CORNERS + 1):
        word = words[wp.min(k, 2 * RING_CORNERS - 1)]
        following = wp.where(k < 2 * RING_CORNERS, ring_column(word), INT32_MAX_CONSTANT)
        if following != column:
            if not placed and following >= i:
                placed = True
                if following > i:
                    out_columns[at] = i
                    out_run_start[at] = first + wp.min(k, ring_first_slot(n, kind))
                    at += 1
            if following != INT32_MAX_CONSTANT:
                out_columns[at] = following
                out_run_start[at] = first + k
                at += 1
            column = following
        if following != INT32_MAX_CONSTANT:
            out_order[first + k] = ring_contributor(wp.int32(word & wp.uint64(0xFFFFFFFF)), kind)


@wp.kernel
def ring_pattern_long_rows(
    corner_offsets: wp.array[wp.int32],
    corners: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    kind: wp.int32,
    offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_run_start: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # ``ring_pattern_rows`` for the rows its registers do not hold.
    i = wp.int32(wp.tid())
    start = corner_offsets[i]
    n = corner_offsets[i + 1] - start
    if n <= RING_CORNERS:
        return
    sort_segment(corner_offsets, corners, i)
    words = ring_pattern_kind(kind)
    p = ring_first_slot(start, kind)
    placed = wp.bool(kind > RING_LAST_WITH_DIAGONAL)
    column = next_ring_column(faces, corners, start, n, i, words, -1)
    for at in range(offsets[i], offsets[i + 1]):
        out_run_start[at] = p
        if not placed and column >= i:
            placed = True
            if column > i:
                out_columns[at] = i
                continue
        out_columns[at] = column
        following = wp.int32(INT32_MAX_CONSTANT)
        for k in range(start, start + n):
            for side in range(2):
                neighbor, third = ring_neighbor(faces, corners[k], side)
                if neighbor >= column and ring_side_counts(neighbor, i, side, words):
                    if neighbor == column:
                        out_order[p] = ring_contributor(third, kind)
                        p += 1
                    else:
                        following = wp.min(following, neighbor)
        column = following


@wp.kernel
def scatter_corner_links(
    faces: wp.array[wp.int32], out_offsets: wp.array[wp.int32], out_links: wp.array[wp.vec2i]
) -> None:
    # Each vertex's corners in arrival order, a corner as the two other vertices of its face.
    corner = wp.int32(wp.tid())
    e = corner % 3
    first = corner - e
    link = wp.vec2i(faces[first + (e + 1) % 3], faces[first + (e + 2) % 3])
    out_links[claim_row_slot(out_offsets, faces[corner])] = link


@wp.func
def neighbor_entries(neighbor: wp.int32, i: wp.int32) -> wp.int32:
    # The entries a neighbour takes in vertex ``i``'s row: a degenerate face's self-edge has both
    # its ends there.
    return wp.where(neighbor == i, 2, 1)


@wp.kernel
def order_corner_links(
    corner_offsets: wp.array[wp.int32],
    links: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    out_long: wp.array[wp.int32],
) -> None:
    # Vertex ``i``'s row of neighbours, ascending and each distinct one once, over the front of its
    # links (two ``int32`` a corner), and its length. ``out_long[0]`` is set by a vertex of too many
    # corners. CUDA only: on the CPU, whose rows would take the insertion instead of the registers,
    # the lists were 0.71x of numbering the edges on ``dragon`` and 1.26x on ``bunny`` (2026-12-31).
    i = wp.int32(wp.tid())
    start = 2 * corner_offsets[i]
    n = 2 * corner_offsets[i + 1] - start
    slot = start + wp.int32(0)
    last = wp.int32(-1)
    if n > 2 * RING_LONG_CORNERS:
        out_long[0] = 1
    elif n > 2 * RING_CORNERS:
        for k in range(start + 1, start + n):
            value = links[k]
            hole = k + wp.int32(0)
            while hole > start and links[hole - 1] > value:
                links[hole] = links[hole - 1]
                hole -= 1
            links[hole] = value
        for k in range(start, start + n):
            neighbor = links[k]
            if neighbor != last:
                for _ in range(neighbor_entries(neighbor, i)):
                    links[slot] = neighbor
                    slot += 1
            last = neighbor
    elif n > 0:
        row = link_row()
        for k in range(2 * RING_CORNERS):
            row[k] = wp.where(k < n, links[start + wp.min(k, n - 1)], INT32_MAX_CONSTANT)
        row = sorted_register_row(row)
        for k in range(2 * RING_CORNERS):
            neighbor = row[k]
            if neighbor != INT32_MAX_CONSTANT and neighbor != last:
                links[slot] = neighbor
                slot += 1
                if neighbor == i:
                    links[slot] = neighbor
                    slot += 1
            last = neighbor
    out_counts[i] = slot - start


@wp.kernel
def emit_neighbor_rows(
    corner_offsets: wp.array[wp.int32],
    links: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
) -> None:
    # Each vertex's row off the front of its links.
    i = wp.int32(wp.tid())
    source = 2 * corner_offsets[i] - offsets[i]
    for k in range(offsets[i], offsets[i + 1]):
        out_columns[k] = links[source + k]


@wp.func
def lone_run(neighbor: wp.int32, length: wp.int32, i: wp.int32) -> wp.bool:
    # Whether ``length`` mentions of ``neighbor`` among vertex ``i``'s links are one halfedge on the
    # edge between them, a rim edge. A degenerate face's self-edge is mentioned from both its ends.
    return length == wp.where(neighbor == i, 2, 1)


@wp.func
def on_rim(row: link_row, i: wp.int32) -> wp.bool:
    # Whether an edge of vertex ``i``, its links in ``row`` ascending, lies on one halfedge.
    found = wp.bool(False)
    length = wp.int32(0)
    for k in range(2 * RING_CORNERS):
        neighbor = row[k]
        length += 1
        ends = wp.bool(True)
        if k < 2 * RING_CORNERS - 1:
            ends = row[wp.min(k + 1, 2 * RING_CORNERS - 1)] != neighbor
        if ends:
            if neighbor != INT32_MAX_CONSTANT and lone_run(neighbor, length, i):
                found = wp.bool(True)
            length = 0
    return found


@wp.func
def face_link(
    faces: wp.array[wp.int32], vertex_faces: wp.array[wp.int32], slot: wp.int32, i: wp.int32
) -> wp.vec2i:
    # The two other vertices of the face at ``slot`` of vertex ``i``'s row, which names a face once
    # a corner it has there: over the row, ``scatter_corner_links``' links.
    f = vertex_faces[slot]
    a = faces[3 * f]
    b = faces[3 * f + 1]
    c = faces[3 * f + 2]
    return wp.vec2i(wp.where(a == i, b, a), wp.where(a == i or b == i, c, b))


@wp.kernel
def write_rim_vertices_of_rows(
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    value: wp.bool,
    out_mask: wp.array[wp.bool],
    out_long: wp.array[wp.int32],
) -> None:
    # ``value`` into ``out_mask`` at every vertex with an edge on one halfedge, off its faces.
    # ``out_long[0]`` is set by a vertex of too many corners, which is then not decided.
    i = wp.int32(wp.tid())
    start = offsets[i]
    n = offsets[i + 1] - start
    found = wp.bool(False)
    if n > RING_LONG_CORNERS:
        out_long[0] = 1
    elif n > RING_CORNERS:
        for k in range(2 * n):
            neighbor = face_link(faces, vertex_faces, start + k // 2, i)[k % 2]
            length = wp.int32(0)
            for other in range(start, start + n):
                link = face_link(faces, vertex_faces, other, i)
                length += wp.where(link[0] == neighbor, 1, 0) + wp.where(link[1] == neighbor, 1, 0)
            if lone_run(neighbor, length, i):
                found = wp.bool(True)
                break
    elif n > 0:
        row = link_row()
        for k in range(RING_CORNERS):
            link = face_link(faces, vertex_faces, start + wp.min(k, n - 1), i)
            row[2 * k] = wp.where(k < n, link[0], INT32_MAX_CONSTANT)
            row[2 * k + 1] = wp.where(k < n, link[1], INT32_MAX_CONSTANT)
        row = sorted_register_row(row)
        found = on_rim(row, i)
    if found:
        out_mask[i] = value


RING_COTMATRIX_ROWS: OverloadTable
RING_COTMATRIX_LONG_ROWS: OverloadTable
RING_UMBRELLA_ROWS: OverloadTable
RING_UMBRELLA_LONG_ROWS: OverloadTable


def _register_overloads() -> None:
    """Instantiate the generic row kernels at import (``kernels/array._register_overloads``)."""
    global RING_COTMATRIX_ROWS, RING_COTMATRIX_LONG_ROWS
    global RING_UMBRELLA_ROWS, RING_UMBRELLA_LONG_ROWS
    dtypes = (wp.float32, wp.float64)
    index = wp.array[wp.int32]
    cotmatrix = {
        (entry_dtype, dtype): [
            index, index, index, wp.array2d[entry_dtype], index, index, wp.array[dtype]
        ]
        for entry_dtype in dtypes
        for dtype in dtypes
    }  # fmt: skip
    umbrella = {
        d: [
            index, index, index, wp.array[wp.vec3], wp.int32, wp.int32, index, index, wp.array[d]
        ]
        for d in dtypes
    }  # fmt: skip
    RING_COTMATRIX_ROWS = OverloadTable(ring_cotmatrix_rows, cotmatrix)
    RING_COTMATRIX_LONG_ROWS = OverloadTable(ring_cotmatrix_long_rows, cotmatrix)
    RING_UMBRELLA_ROWS = OverloadTable(ring_umbrella_rows, umbrella)
    RING_UMBRELLA_LONG_ROWS = OverloadTable(ring_umbrella_long_rows, umbrella)


_register_overloads()
