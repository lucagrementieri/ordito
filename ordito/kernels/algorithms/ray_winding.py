"""
The exact winding number of many points by rays: one pass over the faces, no tree and no sort.

Close a set of triangles ``S`` by a strip a halfedge, from the halfedge to infinity against a
direction ``d``. The strips of two halfedges that run an edge both ways cancel, so only the *open*
halfedges, those with no such partner, keep one, and ``S`` with its strips is a closed chain, whose
winding number about ``q`` is the signed number of times the ray ``q + t d`` crosses it. The ray
meets no strip (they run the other way), so

    ``w_S(q) = crossings(q) + sum over the open halfedges a -> b of Omega(a, b, -d) / 4 pi``

exactly, for any triangle soup: an integer on a closed mesh, and on an open one that plus a solid
angle a boundary edge. It costs a face pass and the queries times the boundary, where a sum over
the triangles costs the queries times the faces.

- **The rays are parallel to ``z``**, each query's to the nearer side of the mesh's box. The
  queries are binned by ``x, y`` in a grid of about one cell a query, and every face looks its cells
  up: a scanned mesh's faces cover one or two.
- **An edge has one side.** A crossing is three signs of 2-D cross products (``edge_side``), each
  exact and the opposite of the same edge's run the other way, and ties are broken as if the query
  had moved by ``(e, e^2)``. So a ray through an edge or a vertex crosses the faces about it as a
  whole number of times, and a strip's angle, which jumps by a turn where the ray passes its edge,
  jumps with the count. Queries on a lattice the vertices lie on are nothing special.
- **The open halfedges are found without pairing.** Every halfedge adds a 64-bit hash of its higher
  vertex, signed by its direction, to its lower vertex's slot, in the same pass over the faces. A
  slot whose edges all cancel ends at zero, and only the halfedges of the others are listed. A
  small table of the listed ones, keyed by their ends' *positions*, then drops those that cancel
  there: neighbours that do not cancel, a seam, and every edge of a mesh never welded. Open edges
  whose hashes sum to zero (one set in ``2**64``) are the one thing this could lose.
- **A query on a vertex** takes no angle from the faces about it, as in the sum over triangles,
  where such a face spans none: each of them contributes the strip of its far edge, negated, which
  is what cutting it out of the mesh leaves.

**A parity vote** (``kernels/proximity.inside_parity_vote``) is read off the same crossings
(``_common.inside_by_crossings``). A ray along ``d`` and the upright one span a planar wedge, and
their crossings are as odd as each other but for the open edges that pass through the wedge
(``between_rays``), "open" here an edge with an odd number of faces. Its flags are the vote's at
every point off the surface tried, on 17 closed, open, one-sided and unwelded meshes.

Everything is added in ``int64`` units, so a result is the same bits on every run.

Against the hierarchy of patches with closing fans it replaced (Jacobson, Kavan and Sorkine-Hornung
2013), whole calls at 10 000 and 100 000 queries (2026-12-30): 0.09 and 0.05x on ``lucy``, 0.14 and
0.04x on ``dragon``, 0.34 and 0.28x on ``saddle_graded``, whose 528 open edges are most of it, and
0.15-0.24x on the CPU at 1 000. The hierarchy visits part of a long boundary where this visits all
of it, and won only on meshes with a tenth of their faces missing at random, 1.5x from 100 000
queries. Its errors against a ``float64`` sum were up to 1e-2 at ``dragon``'s own vertices, these
5e-6.
"""

import math

import warp as wp

from ordito.kernels.array import append_slot, popcount32, splitmix64_finalize
from ordito.kernels.predicates import determinant_and_permanent, is_strictly_inside_aabb
from ordito.kernels.proximity import parity_direction
from ordito.kernels.triangles import corner_triple, face_vertices

wp.set_module_options({"enable_backward": False})

# An angle's unit is ``2**-36`` radians, finer than ``float32`` resolves an angle above ``2**-12``,
# and ``2**25`` terms of at most ``pi`` fit an ``int64``.
_UNIT_BITS = 36
_UNITS_PER_RADIAN = wp.float32(2.0**_UNIT_BITS)
_TURN = wp.int64(round(2.0 * math.pi * 2.0**_UNIT_BITS))
_TURNS_PER_UNIT = wp.float64(1.0 / round(2.0 * math.pi * 2.0**_UNIT_BITS))

# Cells of the query grid past which a face is left to ``cross_wide_faces``, whose threads share
# its queries: one thread would test them all in turn. The list holds ``WIDE_FACES_MAX``; the
# faces past it are many enough to share the launch among themselves.
WIDE_FACE_CELLS = 1 << 12
WIDE_FACES_MAX = 1 << 12
# Halfedges the list holds at first; a mesh with more is listed again.
OPEN_EDGES_FIRST = 1 << 17
# ``counts``' slots.
OPEN_COUNT = wp.int32(0)
WIDE_COUNT = wp.int32(1)

_TINY = wp.float32(2.0**-126)
_NAN = wp.float32(math.nan)


@wp.func
def edge_side(a: wp.vec3, b: wp.vec3) -> wp.float32:
    # ``cross(a, b)`` in the xy plane, of which the sign is exact and never 0 but for an edge that
    # is a point there: ties are broken as if the origin had moved by ``(e, e^2)``.
    # ``edge_side(b, a) == -edge_side(a, b)``.
    ab = a[0] * b[1]
    ba = a[1] * b[0]
    side = ab - ba
    # Three roundings of ``2**-24``, and what may have underflowed.
    if wp.abs(side) > wp.float32(1.8e-7) * (wp.abs(ab) + wp.abs(ba)) + wp.float32(1.0e-30):
        return side
    exact = wp.float64(a[0]) * wp.float64(b[1]) - wp.float64(a[1]) * wp.float64(b[0])
    side = wp.float32(exact)
    if side == 0.0:
        moved = wp.where(a[1] != b[1], a[1] - b[1], b[0] - a[0])
        moved = wp.where(exact != wp.float64(0.0), wp.float32(wp.sign(exact)), moved)
        side = wp.where(
            moved > 0.0, _TINY, wp.where(moved < 0.0, wp.float32(0.0) - _TINY, wp.float32(0.0))
        )
    return side


@wp.func
def outward_sign(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.int32:
    # The sign of ``det(a, b, c)``: which side of the triangle the origin is on.
    det, permanent = determinant_and_permanent(a, b, c)
    if not (wp.abs(det) > wp.float32(1.0e-6) * permanent + wp.float32(1.0e-30)):
        exact, _ = determinant_and_permanent(wp.vec3d(a), wp.vec3d(b), wp.vec3d(c))
        return wp.where(
            exact > wp.float64(0.0),
            wp.int32(1),
            wp.where(exact < wp.float64(0.0), wp.int32(-1), wp.int32(0)),
        )
    return wp.where(det > 0.0, wp.int32(1), wp.int32(-1))


@wp.func
def is_origin(a: wp.vec3) -> wp.bool:
    return a[0] == 0.0 and a[1] == 0.0 and a[2] == 0.0


@wp.func
def length_beyond(a: wp.vec3, ray: wp.float32) -> wp.float32:
    # ``|a| - ray * a.z``, with no cancellation for an ``a`` near the ray.
    flat = a[0] * a[0] + a[1] * a[1]
    length = wp.sqrt(flat + a[2] * a[2])
    along = ray * a[2]
    return wp.where(along > 0.0, flat / (length + along), length - along)


@wp.func
def strip_units(a: wp.vec3, b: wp.vec3, ray: wp.float32) -> wp.int64:
    # Half the solid angle of ``(a, b, -ray * z)`` at the origin, a point none of whose edges ends
    # at: ``atan2`` of the triple product, which is a multiple of ``edge_side``, and the
    # denominator of Van Oosterom and Strackee (1983), which factors for a unit third corner.
    if is_origin(a) or is_origin(b):
        return wp.int64(0)
    side = edge_side(a, b)
    if side == 0.0:
        return wp.int64(0)
    y = -ray * side
    x = length_beyond(a, ray) * length_beyond(b, ray) + a[0] * b[0] + a[1] * b[1]
    # An end on the ray is seen where the tie moved the origin away from it, along ``-x``: the
    # angle is that between the strip's two planes.
    if a[0] == 0.0 and a[1] == 0.0 and ray * a[2] > 0.0:
        y = ray * wp.where(b[1] == 0.0, -side, b[1])
        x = -b[0]
    elif b[0] == 0.0 and b[1] == 0.0 and ray * b[2] > 0.0:
        y = -ray * wp.where(a[1] == 0.0, side, a[1])
        x = -a[0]
    return wp.int64(wp.round(wp.atan2(y, x) * _UNITS_PER_RADIAN))


@wp.func
def face_units(a: wp.vec3, b: wp.vec3, c: wp.vec3, ray: wp.float32) -> wp.int64:
    # A face's share: a turn, signed, where the ray crosses it.
    if is_origin(a):
        return -strip_units(b, c, ray)
    if is_origin(b):
        return -strip_units(c, a, ray)
    if is_origin(c):
        return -strip_units(a, b, ray)
    ab = edge_side(a, b)
    bc = edge_side(b, c)
    if ab == 0.0 or bc == 0.0 or (ab > 0.0) != (bc > 0.0):
        return wp.int64(0)
    ca = edge_side(c, a)
    if ca == 0.0 or (ab > 0.0) != (ca > 0.0):
        return wp.int64(0)
    leaving = wp.where((ab > 0.0) == (ray > 0.0), wp.int32(1), wp.int32(-1))
    # The plane lies ahead when the origin is on the side the ray leaves from.
    if outward_sign(a, b, c) != leaving:
        return wp.int64(0)
    return wp.int64(leaving) * _TURN


@wp.func
def query_grid(boxes: wp.array[wp.float32], cells: wp.int32) -> tuple[wp.vec2, wp.vec2, wp.vec2]:
    # Where the two boxes of ``reduce.minmax_vec3_pair_chunked``, the mesh's and the queries',
    # overlap in xy, and its cells an unit length.
    lower = wp.vec2(wp.max(boxes[0], boxes[6]), wp.max(boxes[1], boxes[7]))
    upper = wp.vec2(wp.min(-boxes[3], -boxes[9]), wp.min(-boxes[4], -boxes[10]))
    extent = wp.max(upper - lower, wp.vec2(wp.float32(1.0e-30)))
    return lower, upper, wp.cw_div(wp.vec2(wp.float32(cells)), extent)


@wp.func
def grid_cell(x: wp.float32, lower: wp.float32, scale: wp.float32, cells: wp.int32) -> wp.int32:
    # Monotone in ``x``, so a face's cells hold every query between its ends.
    return wp.int32(wp.clamp((x - lower) * scale, wp.float32(0.0), wp.float32(cells - 1)))


@wp.func
def ray_direction(q: wp.vec3, boxes: wp.array[wp.float32]) -> wp.float32:
    # The nearer side of the mesh's box along z, up or down.
    return wp.where(-boxes[5] - q[2] < q[2] - boxes[2], wp.float32(1.0), wp.float32(-1.0))


@wp.kernel
def count_ray_cells(
    points: wp.array[wp.vec3],
    boxes: wp.array[wp.float32],
    cells: wp.int32,
    out_cell: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
) -> None:
    # dim == n_queries: each query's cell, -1 outside the mesh's box, where its ray meets nothing,
    # and the queries of cell ``c`` counted in ``out_offsets[c + 2]``.
    i = wp.int32(wp.tid())
    q = points[i]
    lower, upper, scale = query_grid(boxes, cells)
    cell = wp.int32(-1)
    if (
        q[0] >= lower[0]
        and q[0] <= upper[0]
        and q[1] >= lower[1]
        and q[1] <= upper[1]
        and q[2] >= boxes[2]
        and q[2] <= -boxes[5]
    ):
        cell = grid_cell(q[1], lower[1], scale[1], cells) * cells + grid_cell(
            q[0], lower[0], scale[0], cells
        )
        wp.atomic_add(out_offsets, cell + 2, 1)
    out_cell[i] = cell


@wp.kernel
def fill_ray_cells(
    points: wp.array[wp.vec3],
    boxes: wp.array[wp.float32],
    cell: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    out_queries: wp.array[wp.vec4],
) -> None:
    # dim == n_queries: the queries by cell, each with its index in the last component's bits,
    # inverted for a ray that runs down. ``offsets[c + 1]`` moves from cell ``c``'s start to its
    # end. The order within a cell is arrival order, and decides nothing.
    i = wp.int32(wp.tid())
    if cell[i] < 0:
        return
    q = points[i]
    tag = wp.where(ray_direction(q, boxes) > 0.0, i, ~i)
    slot = wp.atomic_add(offsets, cell[i] + 1, 1)
    out_queries[slot] = wp.vec4(q[0], q[1], q[2], wp.cast(tag, wp.float32))


@wp.func
def cross_query(
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    lower: wp.vec3,
    upper: wp.vec3,
    query: wp.vec4,
    out_units: wp.array[wp.int64],
) -> None:
    # Add a face's share to one query of ``fill_ray_cells``, the face's box deciding first.
    tag = wp.cast(query[3], wp.int32)
    q = wp.vec3(query[0], query[1], query[2])
    ahead = wp.where(tag >= 0, upper[2] >= q[2], lower[2] <= q[2])
    if ahead and lower[0] <= q[0] and q[0] <= upper[0] and lower[1] <= q[1] and q[1] <= upper[1]:
        # Every face about a vertex rounds it alike, so what rounds moves the mesh, unbroken.
        ray = wp.where(tag >= 0, wp.float32(1.0), wp.float32(-1.0))
        units = face_units(a - q, b - q, c - q, ray)
        if units != wp.int64(0):
            wp.atomic_add(out_units, wp.where(tag >= 0, tag, ~tag), units)


@wp.func
def add_edge_hash(a: wp.int32, b: wp.int32, out_hashes: wp.array[wp.int64]) -> None:
    if a == b:
        return
    word = wp.int64(splitmix64_finalize(wp.uint64(wp.max(a, b)) + wp.uint64(1)))
    wp.atomic_add(out_hashes, wp.min(a, b), wp.where(a < b, word, -word))


@wp.kernel
def cross_faces(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    boxes: wp.array[wp.float32],
    cells: wp.int32,
    offsets: wp.array[wp.int32],
    queries: wp.array[wp.vec4],
    wide_cells: wp.int32,
    out_hashes: wp.array[wp.int64],
    out_units: wp.array[wp.int64],
    out_counts: wp.array[wp.int32],
    out_wide_faces: wp.array[wp.int32],
) -> None:
    # dim == n_faces: every face's edges hashed at their lower vertices, and its share added to the
    # queries whose rays may cross it. A face of more than ``wide_cells`` cells is listed instead.
    f = wp.int32(wp.tid())
    i0, i1, i2 = corner_triple(faces, f)
    add_edge_hash(i0, i1, out_hashes)
    add_edge_hash(i1, i2, out_hashes)
    add_edge_hash(i2, i0, out_hashes)
    a = vertices[i0]
    b = vertices[i1]
    c = vertices[i2]
    face_lower = wp.min(a, wp.min(b, c))
    face_upper = wp.max(a, wp.max(b, c))
    lower, upper, scale = query_grid(boxes, cells)
    if not (
        face_lower[0] <= upper[0]
        and face_upper[0] >= lower[0]
        and face_lower[1] <= upper[1]
        and face_upper[1] >= lower[1]
    ):
        return
    x0 = grid_cell(face_lower[0], lower[0], scale[0], cells)
    x1 = grid_cell(face_upper[0], lower[0], scale[0], cells)
    y0 = grid_cell(face_lower[1], lower[1], scale[1], cells)
    y1 = grid_cell(face_upper[1], lower[1], scale[1], cells)
    if (x1 - x0 + 1) * (y1 - y0 + 1) > wide_cells:
        slot = append_slot(out_counts, WIDE_COUNT)
        if slot < out_wide_faces.shape[0]:
            out_wide_faces[slot] = f
            return
    for y in range(y0, y1 + 1):
        for j in range(offsets[y * cells + x0], offsets[y * cells + x1 + 1]):
            cross_query(a, b, c, face_lower, face_upper, queries[j], out_units)


@wp.kernel
def cross_wide_faces(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    wide_faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    queries: wp.array[wp.vec4],
    slices: wp.int32,
    out_units: wp.array[wp.int64],
) -> None:
    # dim == (n_wide_faces, slices): ``cross_faces`` for a listed face, over every binned query.
    w, s = wp.tid()
    a, b, c = face_vertices(vertices, faces, wide_faces[w])
    face_lower = wp.min(a, wp.min(b, c))
    face_upper = wp.max(a, wp.max(b, c))
    for j in range(s, offsets[offsets.shape[0] - 1], slices):
        cross_query(a, b, c, face_lower, face_upper, queries[j], out_units)


@wp.func
def list_open_edge(
    a: wp.int32,
    b: wp.int32,
    hashes: wp.array[wp.int64],
    out_counts: wp.array[wp.int32],
    out_edges: wp.array[wp.vec2i],
) -> None:
    if a != b and hashes[wp.min(a, b)] != wp.int64(0):
        slot = append_slot(out_counts, OPEN_COUNT)
        if slot < out_edges.shape[0]:
            out_edges[slot] = wp.vec2i(a, b)


@wp.kernel
def list_open_edges(
    faces: wp.array[wp.int32],
    hashes: wp.array[wp.int64],
    out_counts: wp.array[wp.int32],
    out_edges: wp.array[wp.vec2i],
) -> None:
    # dim == n_faces: the halfedges homed at a vertex whose edges do not all cancel.
    a, b, c = corner_triple(faces, wp.int32(wp.tid()))
    list_open_edge(a, b, hashes, out_counts, out_edges)
    list_open_edge(b, c, hashes, out_counts, out_edges)
    list_open_edge(c, a, hashes, out_counts, out_edges)


@wp.func
def position_word(p: wp.vec3) -> wp.uint64:
    # Equal positions share a word, the two zeros too.
    q = p + wp.vec3(wp.float32(0.0))
    xy = (wp.uint64(wp.cast(q[0], wp.uint32)) << wp.uint64(32)) | wp.uint64(
        wp.cast(q[1], wp.uint32)
    )
    return splitmix64_finalize(
        splitmix64_finalize(xy + wp.uint64(1)) + wp.uint64(wp.cast(q[2], wp.uint32))
    )


@wp.func
def edge_word(start: wp.uint64, end: wp.uint64) -> wp.uint64:
    # The word of an edge, whichever way it runs, from its ends'.
    return splitmix64_finalize(
        wp.max(start, end) + wp.uint64(3) * splitmix64_finalize(wp.min(start, end))
    )


@wp.func
def positioned_edge(
    vertices: wp.array[wp.vec3], edge: wp.vec2i, slots: wp.int32
) -> tuple[wp.int64, wp.int32]:
    # An edge's word by its ends' positions, negated for the way back and 0 for an edge of no
    # length, and its slot in a table of a power of two of them.
    start = position_word(vertices[edge[0]])
    end = position_word(vertices[edge[1]])
    if start == end:
        return wp.int64(0), wp.int32(0)
    word = edge_word(start, end)
    slot = wp.int32(word & wp.uint64(slots - 1))
    return wp.where(start < end, wp.int64(word), -wp.int64(word)), slot


@wp.kernel
def tally_open_edges(
    vertices: wp.array[wp.vec3], edges: wp.array[wp.vec2i], out_table: wp.array[wp.int64]
) -> None:
    # dim == n_listed: an edge's two directions cancel in its slot of a table of a power of two.
    word, slot = positioned_edge(vertices, edges[wp.int32(wp.tid())], out_table.shape[0])
    if word != wp.int64(0):
        wp.atomic_add(out_table, slot, word)


@wp.kernel
def pair_open_edges(
    vertices: wp.array[wp.vec3], edges: wp.array[wp.vec2i], out_table: wp.array[wp.int64]
) -> None:
    # dim == n_listed: ``tally_open_edges`` where any two of an edge cancel, whichever way they run.
    word, slot = positioned_edge(vertices, edges[wp.int32(wp.tid())], out_table.shape[0])
    if word != wp.int64(0):
        wp.atomic_xor(out_table, slot, wp.where(word < wp.int64(0), -word, word))


@wp.kernel
def keep_open_edges(
    vertices: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    table: wp.array[wp.int64],
    out_count: wp.array[wp.int32],
    out_start: wp.array[wp.vec3],
    out_end: wp.array[wp.vec3],
) -> None:
    # dim == n_listed: the ends of the edges in slots that did not cancel. Edges kept beside one
    # that shares their slot cost their strips, which cancel.
    edge = edges[wp.int32(wp.tid())]
    word, home = positioned_edge(vertices, edge, table.shape[0])
    if word != wp.int64(0) and table[home] != wp.int64(0):
        slot = append_slot(out_count, 0)
        out_start[slot] = vertices[edge[0]]
        out_end[slot] = vertices[edge[1]]


@wp.func
def turns(units: wp.int64, q: wp.vec3) -> wp.float32:
    # NaN at a query that is not finite, as the sum over the triangles is.
    winding = wp.float32(wp.float64(units) * _TURNS_PER_UNIT)
    return wp.where(wp.isfinite(q), winding, _NAN)


@wp.kernel
def sum_open_strips(
    start: wp.array[wp.vec3],
    end: wp.array[wp.vec3],
    count: wp.array[wp.int32],
    slices: wp.int32,
    points: wp.array[wp.vec3],
    boxes: wp.array[wp.float32],
    units: wp.array[wp.int64],
    out_winding: wp.array[wp.float32],
) -> None:
    # dim == (n_queries, slices): the strips of the open edges, added to the crossings; the answer
    # itself where one thread has them all, ``winding_turns``' work otherwise.
    i, s = wp.tid()
    q = points[i]
    ray = ray_direction(q, boxes)
    total = wp.int64(0)
    for e in range(s, count[0], slices):
        total += strip_units(start[e] - q, end[e] - q, ray)
    if slices == 1:
        out_winding[i] = turns(units[i] + total, q)
    else:
        wp.atomic_add(units, i, total)


@wp.kernel
def winding_turns(
    units: wp.array[wp.int64], points: wp.array[wp.vec3], out_winding: wp.array[wp.float32]
) -> None:
    i = wp.int32(wp.tid())
    out_winding[i] = turns(units[i], points[i])


@wp.kernel
def vote_directions(perturbation_scale: wp.float32, out_directions: wp.array[wp.vec3]) -> None:
    # dim == n_sample: the rays of ``kernels/proximity.inside_parity_vote``.
    sample = wp.int32(wp.tid())
    out_directions[sample] = parity_direction(sample, perturbation_scale)


@wp.func
def side_of_direction(d: wp.vec3, a: wp.vec3) -> wp.bool:
    # Which side of ``d`` the point is on in the xy plane, with ``edge_side``'s ties.
    da = d[0] * a[1]
    ad = d[1] * a[0]
    side = da - ad
    if wp.abs(side) > wp.float32(1.8e-7) * (wp.abs(da) + wp.abs(ad)) + wp.float32(1.0e-30):
        return side > 0.0
    exact = wp.float64(d[0]) * wp.float64(a[1]) - wp.float64(d[1]) * wp.float64(a[0])
    if exact == wp.float64(0.0):
        return d[1] > 0.0 or (d[1] == 0.0 and d[0] < 0.0)
    return exact > wp.float64(0.0)


@wp.func
def between_rays(a: wp.vec3, b: wp.vec3, ray: wp.float32, d: wp.vec3) -> wp.bool:
    # Whether an edge crosses the planar wedge from ``ray * z`` to ``d`` at the origin.
    a_left = side_of_direction(d, a)
    b_left = side_of_direction(d, b)
    if a_left == b_left:
        return wp.bool(False)
    # On ``d``'s side of the axis, then on the axis' side of ``d``.
    if (edge_side(a, b) > 0.0) != b_left:
        return wp.bool(False)
    return (wp.float32(outward_sign(d, a, b)) * ray < 0.0) == b_left


@wp.func
def majority_odd(
    units: wp.int64, flips: wp.uint32, n_sample: wp.int32, q: wp.vec3, boxes: wp.array[wp.float32]
) -> wp.bool:
    # ``inside_parity_vote`` from the crossings of the upright ray and, a bit a voting ray, whether
    # that ray's are as odd; ``False`` at a point not strictly inside the mesh's box.
    lower = wp.vec3(boxes[0], boxes[1], boxes[2])
    upper = wp.vec3(-boxes[3], -boxes[4], -boxes[5])
    votes = popcount32(flips)
    votes = wp.where((units // _TURN) % wp.int64(2) != wp.int64(0), n_sample - votes, votes)
    return 2 * votes >= n_sample and is_strictly_inside_aabb(q, lower, upper)


@wp.func
def vote_cone(directions: wp.array[wp.vec3]) -> tuple[wp.vec2, wp.float32, wp.float32]:
    # The cone every ray of the vote runs in, in the xy plane: an axis, and the least and the
    # greatest slope about it. The whole plane, by an axis of 0, where rays lie more than a right
    # angle off their mean.
    axis = wp.vec2(wp.float32(0.0))
    for sample in range(directions.shape[0]):
        d = directions[sample]
        axis += wp.vec2(d[0], d[1])
    low = wp.float32(math.inf)
    high = wp.float32(-math.inf)
    for sample in range(directions.shape[0]):
        d = directions[sample]
        along = axis[0] * d[0] + axis[1] * d[1]
        if along <= 0.0:
            return wp.vec2(wp.float32(0.0)), wp.float32(0.0), wp.float32(0.0)
        slope = (axis[0] * d[1] - axis[1] * d[0]) / along
        low = wp.min(low, slope)
        high = wp.max(high, slope)
    return axis, low, high


@wp.func
def beside_cone(
    a: wp.vec3, b: wp.vec3, axis: wp.vec2, low: wp.float32, high: wp.float32
) -> wp.bool:
    # Whether an edge is surely off the cone: both ends behind it, or both past one of its sides.
    a_along = axis[0] * a[0] + axis[1] * a[1]
    b_along = axis[0] * b[0] + axis[1] * b[1]
    a_across = axis[0] * a[1] - axis[1] * a[0]
    b_across = axis[0] * b[1] - axis[1] * b[0]
    a_slack = wp.float32(1.0e-6) * (wp.abs(a_along) + wp.abs(a_across))
    b_slack = wp.float32(1.0e-6) * (wp.abs(b_along) + wp.abs(b_across))
    return (
        (a_along < -a_slack and b_along < -b_slack)
        or (a_across - high * a_along > a_slack and b_across - high * b_along > b_slack)
        or (a_across - low * a_along < -a_slack and b_across - low * b_along < -b_slack)
    )


@wp.kernel
def flip_votes(
    start: wp.array[wp.vec3],
    end: wp.array[wp.vec3],
    count: wp.array[wp.int32],
    slices: wp.int32,
    points: wp.array[wp.vec3],
    boxes: wp.array[wp.float32],
    directions: wp.array[wp.vec3],
    units: wp.array[wp.int64],
    flips: wp.array[wp.uint32],
    out_inside: wp.array[wp.bool],
) -> None:
    # dim == (n_queries, slices): the open edges between each query's upright ray and the rays of
    # its vote; the vote itself where one thread has them all, ``count_votes``' work otherwise.
    i, s = wp.tid()
    q = points[i]
    ray = ray_direction(q, boxes)
    axis, low, high = vote_cone(directions)
    flipped = wp.uint32(0)
    for e in range(s, count[0], slices):
        a = start[e] - q
        b = end[e] - q
        if beside_cone(a, b, axis, low, high):
            continue
        for sample in range(directions.shape[0]):
            if between_rays(a, b, ray, directions[sample]):
                flipped ^= wp.uint32(1) << wp.uint32(sample)
    if slices == 1:
        out_inside[i] = majority_odd(units[i], flipped, directions.shape[0], q, boxes)
    else:
        wp.atomic_xor(flips, i, flipped)


@wp.kernel
def count_votes(
    units: wp.array[wp.int64],
    flips: wp.array[wp.uint32],
    n_sample: wp.int32,
    points: wp.array[wp.vec3],
    boxes: wp.array[wp.float32],
    out_inside: wp.array[wp.bool],
) -> None:
    # ``flips`` is null where every voting ray agrees with the upright one.
    i = wp.int32(wp.tid())
    flipped = wp.uint32(0)
    if flips.shape[0] > 0:
        flipped = flips[i]
    out_inside[i] = majority_odd(units[i], flipped, n_sample, points[i], boxes)
