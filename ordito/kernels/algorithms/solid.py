"""
Closed solids in halfedge form: built from a mesh, and written back as one.

A solid is a closed, edge-manifold mesh as ``ordito._solid`` carries it: ``float64`` positions
renumbered in Morton order, faces sorted by their centres' Morton codes, each face's normal and
coplanar group and each vertex's pseudo-normal. The Booleans, ``remesh.simplify`` and
``subdivide_smooth``, ``levelset.function_level_set`` and ``ray.segment_hits`` share it. A port of
the Manifold library's ``SortGeometry`` and ``SetFaceAndVertNormals`` (Apache-2.0,
https://github.com/elalish/manifold, v4.0.0; Copyright 2021 The Manifold Authors), so every tie
Manifold breaks by index falls the same way. Since v4.0.0 Manifold forms no coplanar groups:
each face is its own.

The whole module builds unfused (``fuse_fp``): the ports compare their results with Manifold's bit
for bit, and a contraction nvcc chooses by the code around it would round differently from the CPU
and from Manifold's own unfused arithmetic.
"""

import warp as wp

from ordito.kernels.algorithms.portable_trigonometry import portable_acos
from ordito.kernels.array import binary_search_index_left
from ordito.kernels.halfedge import halfedge_endpoints, halfedge_next
from ordito.kernels.reduce import block_chunk, block_max, block_min
from ordito.kernels.triangles import corner_triple, write_corner_triple

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


# Manifold v3.5.5's ``kPrecision`` (v4.0.0 has none: a solid's ``epsilon`` is its relative
# precision times its box's scale, ``ordito._solid.RELATIVE_PRECISION``); read by ``levelset``.
PRECISION = 1e-12


# -- per-mesh preparation --------------------------------------------------------------------------


# ``morton_axis``'s ``SpreadBits3`` masks above ``INT32_MAX``, typed at module scope: an inline
# ``wp.uint32(...)`` of such a literal is generated as an ``int32`` temporary first, which the C++
# compilers warn narrows the value.
SPREAD_BITS3_MASK_8 = wp.uint32(0xFF0000FF)
SPREAD_BITS3_MASK_2 = wp.uint32(0xC30C30C3)


@wp.func
def morton_axis(x: wp.float64, low: wp.float64, high: wp.float64) -> wp.uint32:
    t = wp.float64(1024.0) * ((x - low) / (high - low))
    if not (t > wp.float64(0.0)):
        t = wp.float64(0.0)
    if not (t < wp.float64(1023.0)):
        t = wp.float64(1023.0)
    # ``collider_internal::SpreadBits3``: ten bits spread to every third bit.
    v = wp.uint32(t)
    v = SPREAD_BITS3_MASK_8 & (v * wp.uint32(0x00010001))
    v = wp.uint32(0x0F00F00F) & (v * wp.uint32(0x00000101))
    v = SPREAD_BITS3_MASK_2 & (v * wp.uint32(0x00000011))
    v = wp.uint32(0x49249249) & (v * wp.uint32(0x00000005))
    return v


@wp.func
def morton_code(p: wp.vec3d, low: wp.vec3d, high: wp.vec3d) -> wp.uint32:
    # ``Collider::MortonCode``: the 30-bit Morton code of ``p`` in the box.
    x = morton_axis(p[0], low[0], high[0])
    y = morton_axis(p[1], low[1], high[1])
    z = morton_axis(p[2], low[2], high[2])
    return x * wp.uint32(4) + y * wp.uint32(2) + z


@wp.kernel
def vertex_morton_keys(
    positions: wp.array[wp.vec3d],
    low: wp.vec3d,
    high: wp.vec3d,
    out_keys: wp.array[wp.uint32],
    out_order: wp.array[wp.int32],
) -> None:
    # ``SortVerts``: each vertex's Morton code in the box, for a stable sort.
    v = wp.int32(wp.tid())
    out_keys[v] = morton_code(positions[v], low, high)
    out_order[v] = v


@wp.kernel
def renumber_vertices(
    positions: wp.array[wp.vec3d],
    normals: wp.array[wp.vec3d],
    new_to_old: wp.array[wp.int32],
    with_normals: wp.int32,
    out_positions: wp.array[wp.vec3d],
    out_normals: wp.array[wp.vec3d],
    out_old_to_new: wp.array[wp.int32],
) -> None:
    v = wp.int32(wp.tid())
    old = new_to_old[v]
    out_positions[v] = positions[old]
    if with_normals != 0:
        out_normals[v] = normals[old]
    out_old_to_new[old] = v


@wp.kernel
def face_morton_keys(
    positions: wp.array[wp.vec3d],
    faces: wp.array[wp.int32],
    low: wp.vec3d,
    high: wp.vec3d,
    out_keys: wp.array[wp.uint32],
    out_order: wp.array[wp.int32],
) -> None:
    # ``GetFaceBoxMorton``: each face's centroid's Morton code, for ``SortFaces``' stable sort.
    f = wp.int32(wp.tid())
    center = positions[faces[3 * f]]
    center = center + positions[faces[3 * f + 1]]
    center = center + positions[faces[3 * f + 2]]
    center = center / wp.float64(3.0)
    out_keys[f] = morton_code(center, low, high)
    out_order[f] = f


@wp.kernel
def renumber_faces(
    faces: wp.array[wp.int32],
    face_normals: wp.array[wp.vec3d],
    face_mesh: wp.array[wp.int32],
    face_coplanar: wp.array[wp.int32],
    new_to_old: wp.array[wp.int32],
    old_to_new: wp.array[wp.int32],
    with_attributes: wp.int32,
    out_faces: wp.array[wp.int32],
    out_face_normals: wp.array[wp.vec3d],
    out_face_mesh: wp.array[wp.int32],
    out_face_coplanar: wp.array[wp.int32],
) -> None:
    # ``GatherFaces`` with ``ReindexVerts``: each face moved to its sorted slot, its corners
    # renamed, its rotation and its references kept.
    f = wp.int32(wp.tid())
    old = new_to_old[f]
    for i in range(3):
        out_faces[3 * f + i] = old_to_new[faces[3 * old + i]]
    if with_attributes != 0:
        out_face_normals[f] = face_normals[old]
        out_face_mesh[f] = face_mesh[old]
        out_face_coplanar[f] = face_coplanar[old]


@wp.kernel
def distinct_corner_flags(faces: wp.array[wp.int32], out_flags: wp.array[wp.int32]) -> None:
    # Whether face ``f`` names three different vertices: the ``MeshGL`` constructor drops one that
    # names a vertex twice before pairing halfedges.
    f = wp.int32(wp.tid())
    a, b, c = corner_triple(faces, f)
    out_flags[f] = wp.where(a != b and b != c and c != a, wp.int32(1), wp.int32(0))


@wp.kernel
def compact_distinct_faces(
    faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_source: wp.array[wp.int32],
) -> None:
    # The kept faces in order, each with its index in ``faces``.
    f = wp.int32(wp.tid())
    r = offsets[f]
    if offsets[f + 1] == r:
        return
    a, b, c = corner_triple(faces, f)
    write_corner_triple(out_faces, r, a, b, c)
    out_source[r] = f


@wp.kernel
def directed_edge_keys(
    faces: wp.array[wp.int32],
    n_vertices: wp.int32,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # Each halfedge's undirected edge above the way it runs along it (1 for backward).
    h = wp.int32(wp.tid())
    a, b = halfedge_endpoints(faces, h)
    edge = wp.uint64(wp.min(a, b)) * wp.uint64(n_vertices) + wp.uint64(wp.max(a, b))
    out_keys[h] = wp.uint64(2) * edge + wp.where(a < b, wp.uint64(0), wp.uint64(1))
    out_order[h] = h


@wp.kernel
def pair_crowded_halfedges(
    sorted_keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    out_pairs: wp.array[wp.int32],
    out_unpaired: wp.array[wp.int32],
) -> None:
    # ``CreateHalfedges``' pairing on edges of any number of faces: the k-th halfedge one way, in
    # index order (the sort is stable), with the k-th the other way.
    s = wp.int32(wp.tid())
    key = sorted_keys[s]
    opposite = key ^ wp.uint64(1)
    first = binary_search_index_left(sorted_keys, key)
    p = binary_search_index_left(sorted_keys, opposite) + s - first
    if p >= sorted_keys.shape[0] or sorted_keys[p] != opposite:
        out_unpaired[0] = 1
        out_pairs[order[s]] = -1
        return
    out_pairs[order[s]] = order[p]


@wp.kernel
def widen_positions(vertices: wp.array[wp.vec3], out_positions: wp.array[wp.vec3d]) -> None:
    # A ``float32`` mesh's exact ``float64`` positions.
    v = wp.int32(wp.tid())
    out_positions[v] = wp.vec3d(vertices[v])


@wp.func
def safe_normalize(v: wp.vec3d) -> wp.vec3d:
    # ``SafeNormalize``: ``v / length(v)``, zero where that is not finite.
    n = v / wp.length(v)
    if not wp.isfinite(n[0]):
        return wp.vec3d()
    return n


@wp.kernel
def mesh_face_normals(
    positions: wp.array[wp.vec3d], faces: wp.array[wp.int32], out_face_normals: wp.array[wp.vec3d]
) -> None:
    # Each face's ``float64`` normal (``SetFaceAndVertNormals``): ``SafeNormalize`` of the corners'
    # cross product, zero for a degenerate face.
    f = wp.int32(wp.tid())
    a = positions[faces[3 * f]]
    n = wp.cross(positions[faces[3 * f + 1]] - a, positions[faces[3 * f + 2]] - a)
    out_face_normals[f] = safe_normalize(n)


@wp.kernel
def operand_boxes(
    positions: wp.array[wp.vec3d],
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    pad: wp.float32,
    out_lowers: wp.array[wp.vec3],
    out_uppers: wp.array[wp.vec3],
    out_first_halfedge: wp.array[wp.int32],
    out_boundary: wp.array[wp.int32],
) -> None:
    # Each face's box for the broad phase (``float32``, widened by ``pad``), its
    # corners' bids for the least halfedge leaving each vertex, and a count of unpaired halfedges.
    f = wp.int32(wp.tid())
    a = wp.vec3(positions[faces[3 * f]])
    b = wp.vec3(positions[faces[3 * f + 1]])
    c = wp.vec3(positions[faces[3 * f + 2]])
    for i in range(3):
        wp.atomic_min(out_first_halfedge, faces[3 * f + i], 3 * f + i)
        if twins[3 * f + i] < 0:
            wp.atomic_add(out_boundary, 0, 1)
    padding = wp.vec3(pad, pad, pad)
    out_lowers[f] = wp.min(wp.min(a, b), c) - padding
    out_uppers[f] = wp.max(wp.max(a, b), c) + padding


# Positions one block of ``positions_box`` owns: its module's launch width times the standard fold.
POSITIONS_BOX_BLOCK_DIM = 256
POSITIONS_BOX_ITEMS = POSITIONS_BOX_BLOCK_DIM * 16


@wp.kernel
def positions_box(
    positions: wp.array[wp.vec3d], infinity: wp.float64, out_box: wp.array[wp.float64]
) -> None:
    # ``CalculateBBox``: the box of the vertices, into ``(min x, y, z, max x, y, z)`` (filled with
    # +-inf); a removed (NaN) vertex is skipped. A block folds its ``POSITIONS_BOX_ITEMS`` lanes
    # strided by ``wp.block_dim()`` and commits once a slot: one atomic a vertex a slot onto the
    # same six addresses serialized the launch (2026-11-21: 157 us a call at 164 k vertices).
    # Extrema are exact in any order, so the box is the same bits.
    block, lane = wp.tid()
    offset, count = block_chunk(positions.shape[0], block, POSITIONS_BOX_ITEMS)
    low = wp.vec3d(infinity, infinity, infinity)
    high = -low
    for k in range(lane, count, wp.block_dim()):
        p = positions[offset + k]
        if wp.isfinite(p[0]):
            # A tie keeps the value seen first, as the CPU's ``atomic_min`` / ``atomic_max`` do.
            for i in range(3):
                low[i] = wp.where(p[i] < low[i], p[i], low[i])
                high[i] = wp.where(p[i] > high[i], p[i], high[i])
    for i in range(3):
        block_low = block_min(low[i])
        block_high = block_max(high[i])
        if lane == 0:
            wp.atomic_min(out_box, i, block_low)
            wp.atomic_max(out_box, 3 + i, block_high)


@wp.func
def pseudo_normal(
    starts: wp.array[wp.int32],
    pairs: wp.array[wp.int32],
    positions: wp.array[wp.vec3d],
    face_normals: wp.array[wp.vec3d],
    first: wp.int32,
    n_halfedges: wp.int32,
) -> wp.vec3d:
    # ``CalculateVertNormals``: the angle-weighted pseudo-normal around the vertex from its least
    # outgoing halfedge in ``ForVert``'s order; zero for an unreferenced vertex. A halfedge with no
    # pair (removed by the topology passes) ends the walk.
    # Declined (2026-11-21): each corner's angle formed a corner a thread into a table the walk
    # reads (in ``mesh_face_normals`` and ``least_outgoing_halfedges``, no extra launch). The
    # ``acos`` chain is the walk's latency, and the two pseudo-normal launches of a union went from
    # 156 + 118 us to the table's 83 us on 5 k-face icospheres (device 1.69 -> 1.53 ms a call,
    # byte-identical), but union, simplify and smoothing calls stayed at par (0.99-1.02x at 5 k to
    # 328 k faces): the host issue of the calls hides these launches.
    normal = wp.vec3d()
    if first >= n_halfedges:
        return normal
    current = first
    steps = wp.int32(0)
    while steps < n_halfedges:
        steps += 1
        p = pairs[current]
        if p < 0:
            break
        current = halfedge_next(p)
        a = starts[current]
        b = starts[halfedge_next(current)]
        c = starts[halfedge_next(halfedge_next(current))]
        curr_edge = wp.normalize(positions[b] - positions[a])
        prev_edge = wp.normalize(positions[a] - positions[c])
        if wp.isfinite(curr_edge[0]) and wp.isfinite(prev_edge[0]):
            d = wp.float64(0.0) - wp.dot(prev_edge, curr_edge)
            phi = wp.float64(0.0)
            if d <= wp.float64(-1.0):
                phi = wp.float64(3.141592653589793)
            elif d < wp.float64(1.0):
                phi = portable_acos(d)
            normal = normal + phi * face_normals[current // 3]
        if current == first:
            break
    length = wp.length(normal)
    if length > wp.float64(0.0) and wp.isfinite(length):
        return normal / length
    return wp.vec3d()


@wp.kernel
def vertex_pseudo_normals(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    positions: wp.array[wp.vec3d],
    face_normals: wp.array[wp.vec3d],
    first_halfedge: wp.array[wp.int32],
    out_vertex_normals: wp.array[wp.vec3d],
) -> None:
    # Each vertex's pseudo-normal, on a solid's faces and twins.
    v = wp.int32(wp.tid())
    out_vertex_normals[v] = pseudo_normal(
        faces, twins, positions, face_normals, first_halfedge[v], faces.shape[0]
    )


# Two face normals within this of parallel (``1 - dot``) are one plane of ``Displacements``, and
# three planes whose determinant is within it meet in a line (``kPlaneTolerance``).
TIE_PLANE_TOLERANCE = wp.float64(1e-9)


@wp.kernel
def tie_displacements(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    face_normals: wp.array[wp.vec3d],
    vertex_normals: wp.array[wp.vec3d],
    first_halfedge: wp.array[wp.int32],
    out_directions: wp.array[wp.vec3d],
) -> None:
    # ``Displacements``: the direction each vertex moves to decide a Boolean's ties. Where the
    # vertex's faces, taken in index order, span at most three distinct planes, the move that
    # offsets each of them outward by the same distance; elsewhere its pseudo-normal; at most
    # twice a normal's length. The faces come in index order by a scan of the fan for the next
    # larger index: fans are short, and the scan stops at the fourth plane.
    v = wp.int32(wp.tid())
    direction = vertex_normals[v]
    first = first_halfedge[v]
    n_halfedges = faces.shape[0]
    if first < n_halfedges:
        n0 = wp.vec3d()
        n1 = wp.vec3d()
        n2 = wp.vec3d()
        n_planes = wp.int32(0)
        last = wp.int32(-1)
        threshold = wp.float64(1.0) - TIE_PLANE_TOLERANCE
        rounds = wp.int32(0)
        while rounds < n_halfedges:
            rounds += 1
            best = wp.int32(2147483647)
            current = first
            steps = wp.int32(0)
            while steps < n_halfedges:
                steps += 1
                tri = current // 3
                if tri > last and tri < best:
                    best = tri
                p = twins[current]
                if p < 0:
                    break
                current = halfedge_next(p)
                if current == first:
                    break
            if best == 2147483647:
                break
            last = best
            n = face_normals[best]
            seen = False
            if n_planes > 0 and wp.dot(n0, n) > threshold:
                seen = True
            if n_planes > 1 and wp.dot(n1, n) > threshold:
                seen = True
            if n_planes > 2 and wp.dot(n2, n) > threshold:
                seen = True
            if not seen:
                if n_planes == 3:
                    n_planes = -1
                    break
                if n_planes == 0:
                    n0 = n
                elif n_planes == 1:
                    n1 = n
                else:
                    n2 = n
                n_planes += 1
        if n_planes == 1:
            direction = n0
        elif n_planes == 2:
            direction = (n0 + n1) / (wp.float64(1.0) + wp.dot(n0, n1))
        elif n_planes == 3:
            det = wp.dot(n0, wp.cross(n1, n2))
            if wp.abs(det) > TIE_PLANE_TOLERANCE:
                direction = (wp.cross(n1, n2) + wp.cross(n2, n0) + wp.cross(n0, n1)) / det
    if wp.length(direction) > wp.float64(2.0):
        direction = wp.float64(2.0) * wp.normalize(direction)
    out_directions[v] = direction


@wp.func
def same_face(
    mesh: wp.array[wp.int32], coplanar: wp.array[wp.int32], a: wp.int32, b: wp.int32
) -> wp.bool:
    # ``TriRef::SameFace`` (no face ids on an imported mesh).
    return mesh[a] == mesh[b] and coplanar[a] == coplanar[b]


@wp.kernel
def least_outgoing_halfedges(starts: wp.array[wp.int32], out_first: wp.array[wp.int32]) -> None:
    # ``VertHalfedge`` / ``CalculateVertNormals``: each vertex's least live outgoing halfedge.
    h = wp.int32(wp.tid())
    v = starts[h]
    if v >= 0:
        wp.atomic_min(out_first, v, h)


@wp.kernel
def narrow_positions(positions: wp.array[wp.vec3d], out_vertices: wp.array[wp.vec3]) -> None:
    i = wp.int32(wp.tid())
    out_vertices[i] = wp.vec3(positions[i])


@wp.kernel
def gather_faces(
    faces: wp.array[wp.int32], order: wp.array[wp.int32], out_faces: wp.array[wp.int32]
) -> None:
    f = wp.int32(wp.tid())
    old = order[f]
    for i in range(3):
        out_faces[3 * f + i] = faces[3 * old + i]
