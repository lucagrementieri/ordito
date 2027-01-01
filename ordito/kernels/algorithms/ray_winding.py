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

from ordito.kernels.array import append_slot, cross2, popcount32, splitmix64_finalize
from ordito.kernels.predicates import determinant_and_permanent, is_strictly_inside_aabb
from ordito.kernels.proximity import parity_direction
from ordito.kernels.triangles import corner_triple, face_vertices

wp.set_module_options({"enable_backward": False})

# An angle's unit is ``2**-36`` radians, finer than ``float32`` resolves an angle above ``2**-12``,
# and ``2**25`` terms of at most ``pi`` fit an ``int64``.
_UNIT_BITS = 36
_UNITS_PER_RADIAN = wp.float32(2.0**_UNIT_BITS)
TURN = wp.int64(round(2.0 * math.pi * 2.0**_UNIT_BITS))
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
def difference_is_sure(ab: wp.float32, ba: wp.float32) -> wp.bool:
    # Whether ``ab - ba``, of two rounded products, has the sign of the exact difference: three
    # roundings of ``2**-24``, and what may have underflowed.
    return wp.abs(ab - ba) > wp.float32(1.8e-7) * (wp.abs(ab) + wp.abs(ba)) + wp.float32(1.0e-30)


@wp.func
def edge_side(a: wp.vec3, b: wp.vec3) -> wp.float32:
    # ``cross(a, b)`` in the xy plane, of which the sign is exact and never 0 but for an edge that
    # is a point there: ties are broken as if the origin had moved by ``(e, e^2)``.
    # ``edge_side(b, a) == -edge_side(a, b)``.
    ab = a[0] * b[1]
    ba = a[1] * b[0]
    side = ab - ba
    if difference_is_sure(ab, ba):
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
    return wp.int64(leaving) * TURN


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


@wp.func
def add_face_edge_hashes(
    i0: wp.int32, i1: wp.int32, i2: wp.int32, out_hashes: wp.array[wp.int64]
) -> None:
    add_edge_hash(i0, i1, out_hashes)
    add_edge_hash(i1, i2, out_hashes)
    add_edge_hash(i2, i0, out_hashes)


@wp.kernel
def cross_faces(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    boxes: wp.array[wp.float32],
    cells: wp.int32,
    offsets: wp.array[wp.int32],
    queries: wp.array[wp.vec4],
    wide_cells: wp.int32,
    slices: wp.int32,
    out_hashes: wp.array[wp.int64],
    out_units: wp.array[wp.int64],
    out_counts: wp.array[wp.int32],
    out_wide_faces: wp.array[wp.int32],
) -> None:
    # dim == (n_faces, slices): every face's edges hashed at their lower vertices, and its share
    # added to the queries whose rays may cross it, a thread every ``slices``-th row of its cells. A
    # face of more than ``wide_cells`` cells is listed instead, by its first thread, which walks all
    # its rows where the list is full.
    f, s = wp.tid()
    i0, i1, i2 = corner_triple(faces, f)
    if s == 0:
        add_face_edge_hashes(i0, i1, i2, out_hashes)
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
    step = slices + 0
    if (x1 - x0 + 1) * (y1 - y0 + 1) > wide_cells:
        if s > 0:
            return
        step = wp.int32(1)
        slot = append_slot(out_counts, WIDE_COUNT)
        if slot < out_wide_faces.shape[0]:
            out_wide_faces[slot] = f
            return
    for y in range(y0 + s, y1 + 1, step):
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


# The angles of the strips from the ``first``-th on, 16 of them at a time, in units and with where
# it stopped: short of 16 or at a strip whose side ``float32`` is not sure of (``edge_side``), for
# ``strip_units``. A lane multiplies its strips' ``x + iy`` and counts the turns its product takes,
# so the arc tangents are one a lane: 3.1 ns a strip for ``strip_units``' 16.8 on one thread, its
# sums within 7e-7 radians. CPU only.
_STRIPS_ABREAST = """
#if !defined(__CUDA_ARCH__)
typedef float vec __attribute__((vector_size(64), aligned(4)));
typedef int veci __attribute__((vector_size(64), aligned(4)));
const auto magnitude = [](vec v) { return (vec)((veci)v & 0x7fffffff); };
const auto beyond = [&](vec x, vec y, vec z) {
    const vec flat = x * x + y * y, along = ray * z;
    const vec length = __builtin_elementwise_sqrt(flat + z * z);
    const veci ahead = along > 0.0f;
    const vec far = length + magnitude(along);
    return ahead ? flat / far : far;
};
const vec none = {}, one = 1.0f - none;
vec re = one, im = none;
veci turns = {};
const int n = count.data[0];
for (; first + 16 <= n; first += 16) {
    vec c[6];
    for (int side = 0; side < 2; ++side) {
        const float* p = (const float*)((side ? end : start).data + first);
        const vec u = *(const vec*)p, v = *(const vec*)(p + 16), w = *(const vec*)(p + 32);
        const vec x = __builtin_shufflevector(
            u, v, 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 0, 0, 0, 0, 0);
        const vec y = __builtin_shufflevector(
            u, v, 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 0, 0, 0, 0, 0);
        const vec z = __builtin_shufflevector(
            u, v, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 0, 0, 0, 0, 0, 0);
        c[3 * side] = __builtin_shufflevector(
            x, w, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 20, 23, 26, 29) - q[0];
        c[3 * side + 1] = __builtin_shufflevector(
            y, w, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18, 21, 24, 27, 30) - q[1];
        c[3 * side + 2] = __builtin_shufflevector(
            z, w, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 19, 22, 25, 28, 31) - q[2];
    }
    const vec ab = c[0] * c[4], ba = c[1] * c[3], side = ab - ba;
    if (__builtin_reduce_or(
            magnitude(side) <= 1.8e-7f * (magnitude(ab) + magnitude(ba)) + 1.0e-30f))
        break;
    vec y = -ray * side;
    vec x = beyond(c[0], c[1], c[2]) * beyond(c[3], c[4], c[5]) + c[0] * c[3] + c[1] * c[4];
    const vec scale = 1.0f / (magnitude(x) + magnitude(y));
    x *= scale;
    y *= scale;
    const vec next_re = re * x - im * y, next_im = re * y + im * x;
    turns -= (veci)((y > 0.0f) & (im >= 0.0f) & (next_im < 0.0f));
    turns += (veci)((y < 0.0f) & (im < 0.0f) & (next_im >= 0.0f));
    const vec size = 1.0f / (magnitude(next_re) + magnitude(next_im));
    re = next_re * size;
    im = next_im * size;
}
im += 0.0f;
double radians = 0.0;
for (int k = 0; k < 16; ++k)
    radians += (double)atan2f(im[k], re[k]) + 6.283185307179586 * turns[k];
return wp::vec_t<2, wp::int64>(wp::int64(radians * units_per_radian), wp::int64(first));
#else
return wp::vec_t<2, wp::int64>();
#endif
"""


@wp.func_native(_STRIPS_ABREAST)
def strips_abreast(
    start: wp.array[wp.vec3],
    end: wp.array[wp.vec3],
    count: wp.array[wp.int32],
    q: wp.vec3,
    ray: wp.float32,
    units_per_radian: wp.float64,
    first: wp.int32,
) -> wp.vec2l: ...


@wp.func
def strips_serial(
    start: wp.array[wp.vec3],
    end: wp.array[wp.vec3],
    count: wp.array[wp.int32],
    q: wp.vec3,
    ray: wp.float32,
) -> wp.int64:
    # The sum of every strip's ``strip_units`` on the CPU, most of them by 16.
    total = wp.int64(0)
    e = wp.int32(0)
    while e < count[0]:
        summed = strips_abreast(start, end, count, q, ray, wp.float64(_UNITS_PER_RADIAN), e)
        total += summed[0]
        e = wp.int32(summed[1])
        past = wp.min(e + 16, count[0])
        while e < past:
            total += strip_units(start[e] - q, end[e] - q, ray)
            e += 1
    return total


@wp.kernel
def sum_open_strips_serial(
    start: wp.array[wp.vec3],
    end: wp.array[wp.vec3],
    count: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    boxes: wp.array[wp.float32],
    units: wp.array[wp.int64],
    out_winding: wp.array[wp.float32],
) -> None:
    # ``sum_open_strips`` on the CPU.
    i = wp.int32(wp.tid())
    q = points[i]
    strips = strips_serial(start, end, count, q, ray_direction(q, boxes))
    out_winding[i] = turns(units[i] + strips, q)


@wp.kernel
def winding_turns(
    units: wp.array[wp.int64], points: wp.array[wp.vec3], out_winding: wp.array[wp.float32]
) -> None:
    i = wp.int32(wp.tid())
    out_winding[i] = turns(units[i], points[i])


@wp.func
def side_of_direction(d: wp.vec3, a: wp.vec3) -> wp.bool:
    # Which side of ``d`` the point is on in the xy plane, with ``edge_side``'s ties.
    da = d[0] * a[1]
    ad = d[1] * a[0]
    side = da - ad
    if difference_is_sure(da, ad):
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
def between_rays_f32(a: wp.vec3, b: wp.vec3, ray: wp.float32, d: wp.vec3) -> wp.int32:
    # ``between_rays`` where ``float32`` is sure of every sign it takes, and -1 where it is not.
    da, ad = d[0] * a[1], d[1] * a[0]
    db, bd = d[0] * b[1], d[1] * b[0]
    a_side = da - ad
    b_side = db - bd
    if not (difference_is_sure(da, ad) and difference_is_sure(db, bd)):
        return wp.int32(-1)
    b_left = b_side > 0.0
    if (a_side > 0.0) == b_left:
        return wp.int32(0)
    # From a point far off a short edge ``a`` and ``b`` are nearly one, so the last two signs are
    # taken with ``b - a``, which is exact there, in place of ``b``.
    along = b - a
    ab, ba = a[0] * along[1], a[1] * along[0]
    side = ab - ba
    if not (wp.abs(side) > wp.float32(3.0e-7) * (wp.abs(ab) + wp.abs(ba)) + wp.float32(1.0e-30)):
        return wp.int32(-1)
    if (side > 0.0) != b_left:
        return wp.int32(0)
    det, permanent = determinant_and_permanent(d, a, along)
    if not (wp.abs(det) > wp.float32(1.0e-6) * permanent + wp.float32(1.0e-30)):
        return wp.int32(-1)
    return wp.where((det * ray < 0.0) == b_left, wp.int32(1), wp.int32(0))


@wp.func
def majority_odd(
    units: wp.int64,
    flips: wp.uint32,
    n_sample: wp.int32,
    q: wp.vec3,
    boxes: wp.array[wp.float32],
    within_box: wp.bool,
) -> wp.bool:
    # ``inside_parity_vote`` from the crossings of the upright ray and, a bit a voting ray, whether
    # that ray's are as odd. ``within_box`` answers ``False`` off the inside of the mesh's box.
    lower = wp.vec3(boxes[0], boxes[1], boxes[2])
    upper = wp.vec3(-boxes[3], -boxes[4], -boxes[5])
    votes = popcount32(flips)
    votes = wp.where((units // TURN) % wp.int64(2) != wp.int64(0), n_sample - votes, votes)
    kept = not within_box or is_strictly_inside_aabb(q, lower, upper)
    return 2 * votes >= n_sample and kept


# The open edges between a point's upright ray and one voting ray lie across that ray's direction as
# the point does, seen from above: an edge's ends are on either side of it. So the edges are listed
# by where they lie across each of the rays, in ``EdgeBins.n`` bins, and a point reads one a ray.


@wp.struct
class EdgeBins:
    """The open edges a point may have between two rays (``flips_between_rays``)."""

    # The first bin's edge across each ray, and the bins a unit, ``(base, scale)`` a ray.
    ranges: wp.array[wp.vec2]
    # ``n * sample + bin``'s edges lie at ``edges[offsets[...]:offsets[... + 1]]``.
    offsets: wp.array[wp.int32]
    edges: wp.array[wp.int32]
    start: wp.array[wp.vec3]
    end: wp.array[wp.vec3]
    directions: wp.array[wp.vec3]
    n: wp.int32


@wp.kernel
def range_edge_bins(
    perturbation_scale: wp.float32,
    boxes: wp.array[wp.float32],
    lower: wp.vec3,
    upper: wp.vec3,
    n_bins: wp.int32,
    out_directions: wp.array[wp.vec3],
    out_ranges: wp.array[wp.vec2],
) -> None:
    # dim == n_sample: a ray of ``kernels/proximity.inside_parity_vote`` and the bins across it,
    # over the mesh's box, or ``lower`` to ``upper`` where ``boxes`` is null.
    sample = wp.int32(wp.tid())
    d = parity_direction(sample, perturbation_scale)
    out_directions[sample] = d
    low = lower
    high = upper
    if boxes.shape[0] > 0:
        low = wp.vec3(boxes[0], boxes[1], boxes[2])
        high = wp.vec3(-boxes[3], -boxes[4], -boxes[5])
    middle = cross2(d, wp.float32(0.5) * (low + high))
    half = wp.float32(0.5) * (high - low)
    reach = wp.abs(d[0]) * half[1] + wp.abs(d[1]) * half[0]
    scale = wp.float32(0.0)
    if reach > 0.0:
        scale = wp.float32(n_bins) / (wp.float32(2.0) * reach)
    out_ranges[sample] = wp.vec2(middle - reach, scale)


@wp.func
def edge_bins(a: wp.vec3, b: wp.vec3, d: wp.vec3, span: wp.vec2, n: wp.int32) -> wp.vec2i:
    # The bins a point may be in that has the edge's ends on either side of its ray; the slack is
    # for the rounding of either's place across it.
    from_a = cross2(d, a)
    from_b = cross2(d, b)
    size = wp.abs(d[0]) * (wp.abs(a[1]) + wp.abs(b[1])) + wp.abs(d[1]) * (
        wp.abs(a[0]) + wp.abs(b[0])
    )
    slack = wp.float32(1.0e-6) * (size + wp.abs(span[0]))
    last = wp.float32(n)
    low = (wp.min(from_a, from_b) - slack - span[0]) * span[1]
    high = (wp.max(from_a, from_b) + slack - span[0]) * span[1]
    # A place past the last bin is its upper end, to the rounding.
    first = wp.int32(wp.clamp(wp.floor(low - wp.float32(1.0e-3)), 0.0, last))
    past = wp.int32(wp.clamp(wp.floor(high + wp.float32(1.0e-3)), -1.0, last - 1.0))
    if low <= last + wp.float32(1.0e-2) and first == n:
        first = n - 1
    if high >= -wp.float32(1.0e-2) and past == -1:
        past = 0
    return wp.vec2i(first, past)


# The most entries one edge is taken to have in ``count_edge_bins``' running count, which every
# thread the device holds may still pass its limit by: well under ``2**31`` of them.
_EDGE_ENTRIES_NOTED = wp.int32(1 << 12)


@wp.kernel
def count_edge_bins(
    start: wp.array[wp.vec3],
    end: wp.array[wp.vec3],
    count: wp.array[wp.int32],
    directions: wp.array[wp.vec3],
    ranges: wp.array[wp.vec2],
    n_bins: wp.int32,
    limit: wp.int32,
    entries: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # dim == (n_listed, n_sample). ``entries`` is about how many are counted so far, and the edges
    # left once it is past ``limit`` are not: a soup of large faces has no end of them.
    e, sample = wp.tid()
    if e >= count[0] or entries[0] > limit:
        return
    span = edge_bins(start[e], end[e], directions[sample], ranges[sample], n_bins)
    wp.atomic_add(entries, 0, wp.clamp(span[1] + 1 - span[0], 0, _EDGE_ENTRIES_NOTED))
    for slot in range(span[0], span[1] + 1):
        wp.atomic_add(out_counts, sample * n_bins + slot, 1)


@wp.kernel
def fill_edge_bins(
    bins: EdgeBins,
    count: wp.array[wp.int32],
    cursor: wp.array[wp.int32],
    out_edges: wp.array[wp.int32],
) -> None:
    # dim == (n_listed, n_sample): ``cursor`` holds each bin's edges yet to come, and ends at 0.
    # The order within a bin is arrival order, and decides nothing.
    e, sample = wp.tid()
    if e >= count[0]:
        return
    span = edge_bins(
        bins.start[e], bins.end[e], bins.directions[sample], bins.ranges[sample], bins.n
    )
    for slot in range(span[0], span[1] + 1):
        k = sample * bins.n + slot
        out_edges[bins.offsets[k] + wp.atomic_sub(cursor, k, 1) - 1] = e


@wp.func
def flips_between_rays(
    bins: EdgeBins, q: wp.vec3, ray: wp.float32, first: wp.int32, step: wp.int32
) -> wp.uint32:
    # A bit a voting ray, of every ``step``-th: whether an odd number of the open edges cross the
    # wedge between it and the upright ray.
    flipped = wp.uint32(0)
    for sample in range(first, bins.directions.shape[0], step):
        d = bins.directions[sample]
        span = bins.ranges[sample]
        place = (cross2(d, q) - span[0]) * span[1]
        # Past every edge, or not finite.
        if not (place >= -wp.float32(1.0e-2) and place <= wp.float32(bins.n) + wp.float32(1.0e-2)):
            continue
        k = sample * bins.n + wp.clamp(wp.int32(place), 0, bins.n - 1)
        odd = wp.uint32(0)
        for j in range(bins.offsets[k], bins.offsets[k + 1]):
            e = bins.edges[j]
            a = bins.start[e] - q
            b = bins.end[e] - q
            crosses = between_rays_f32(a, b, ray, d)
            if crosses < 0:
                crosses = wp.where(between_rays(a, b, ray, d), wp.int32(1), wp.int32(0))
            odd ^= wp.uint32(crosses)
        flipped |= odd << wp.uint32(sample)
    return flipped


@wp.kernel
def flip_votes(
    bins: EdgeBins,
    slices: wp.int32,
    points: wp.array[wp.vec3],
    boxes: wp.array[wp.float32],
    within_box: wp.bool,
    units: wp.array[wp.int64],
    flips: wp.array[wp.uint32],
    out_inside: wp.array[wp.bool],
) -> None:
    # dim == (n_queries, slices): the open edges between each query's upright ray and the rays of
    # its vote; the vote itself where one thread has them all, ``count_votes``' work otherwise.
    i, s = wp.tid()
    q = points[i]
    flipped = flips_between_rays(bins, q, ray_direction(q, boxes), s, slices)
    if slices == 1:
        out_inside[i] = majority_odd(
            units[i], flipped, bins.directions.shape[0], q, boxes, within_box
        )
    else:
        wp.atomic_xor(flips, i, flipped)


@wp.kernel
def count_votes(
    units: wp.array[wp.int64],
    flips: wp.array[wp.uint32],
    n_sample: wp.int32,
    points: wp.array[wp.vec3],
    boxes: wp.array[wp.float32],
    within_box: wp.bool,
    out_inside: wp.array[wp.bool],
) -> None:
    # ``flips`` is null where every voting ray agrees with the upright one.
    i = wp.int32(wp.tid())
    flipped = wp.uint32(0)
    if flips.shape[0] > 0:
        flipped = flips[i]
    out_inside[i] = majority_odd(units[i], flipped, n_sample, points[i], boxes, within_box)
