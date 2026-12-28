from typing import Any

import warp as wp

from ordito.constants import (
    INT32_MAX_CONSTANT,
    PI,
    TOLERANCE_MERGE_CONSTANT,
    TOLERANCE_ZERO_CONSTANT,
)
from ordito.kernels.array import (
    OverloadTable,
    binary_search_sorted_contains,
    pack_edge_key,
    scanned_count,
    to_vec3d,
)
from ordito.kernels.halfedge import halfedge_next, halfedge_prev
from ordito.kernels.predicates import (
    aabbs_meet,
    segment_coordinate,
    side_lengths,
    stable_normalize,
    triangle_aabb,
    triangle_area_vector,
    triangle_aspect_ratio,
    triangle_double_area,
    triangle_normal,
    vector_angle,
)
from ordito.kernels.reduce import GroupSumPass, block_chunk_1d, block_sum, read_group_sum_vector

wp.set_module_options({"enable_backward": False})

# ``face_quality`` metric selectors. Passed as a warp-uniform kernel argument so all four share one
# compiled module (a ``wp.Function`` cannot be a kernel argument).
QUALITY_ASPECT_RATIO = wp.int32(0)  # circumradius / (2 * inradius), 1 .. +inf
QUALITY_RADIUS_RATIO = wp.int32(1)  # VCG QualityRadii, 0 .. 1
QUALITY_AREA_MAX_SIDE = wp.int32(2)  # 2 * area / longest_side^2, 0 .. sqrt(3)/2
QUALITY_MEAN_RATIO = wp.int32(3)  # 4 * sqrt(3) * area / (a^2 + b^2 + c^2), 0 .. 1
QUALITY_AREA = wp.int32(4)  # plain triangle area


@wp.func
def corner_triple(buffer: wp.array[Any], row: wp.int32) -> tuple[Any, Any, Any]:
    """
    Load the three entries of row ``row`` of a flat 3-stride buffer.

    Generic over the element type, because what this names is the *row layout* and not the payload:
    the corner indices of a face out of ``faces``, the unique-edge ids of its three corners out of
    an ``inverse`` map, a per-corner scalar out of a ``(3F,)`` field. Where the three loaded values
    are then used to gather from a per-vertex array,
    [`face_vertices`][ordito.kernels.triangles.face_vertices] does both steps in one call; this
    is the half for callers that need the indices themselves as well.

    [`row_triple`][ordito.kernels.triangles.row_triple] is the rank-2 form, for the tables this
    package stores as ``(n_faces, 3)`` rather than flat.
    """
    base = row * wp.int32(3)
    return buffer[base], buffer[base + wp.int32(1)], buffer[base + wp.int32(2)]


@wp.func
def row_triple(buffer: wp.array2d[Any], row: wp.int32) -> tuple[Any, Any, Any]:
    """
    Load the three entries of row ``row`` of a rank-2 buffer.

    The rank-2 form of [`corner_triple`][ordito.kernels.triangles.corner_triple], and generic for
    the same reason: what both name is a *row layout* and not a payload -- a face's corner indices
    out of an ``(n_faces, 3)`` table, its three edge lengths, its three half-cotangents, its three
    plane signs. The two live together because a reader meeting one of the tree's two face layouts
    should be shown the other.
    """
    return buffer[row, 0], buffer[row, 1], buffer[row, 2]


@wp.func
def write_row_triple(out: wp.array2d[Any], row: wp.int32, a: Any, b: Any, c: Any) -> None:
    """
    Write ``(a, b, c)`` into row ``row`` of a rank-2 buffer.

    The write-side counterpart of [`row_triple`][ordito.kernels.triangles.row_triple], for the
    rank-2 tables this package stores as ``(n, 3)`` -- the sibling gap
    [`write_corner_triple`][ordito.kernels.triangles.write_corner_triple] leaves for the flat
    3-stride layout. Reached from ``kernels/voxels.py``, which had the identical three-assignment
    write spelled out at four sites before this existed.
    """
    out[row, 0] = a
    out[row, 1] = b
    out[row, 2] = c


@wp.func
def local_corner(faces: wp.array[wp.int32], f: wp.int32, vertex: wp.int32) -> wp.int32:
    """
    Which corner (0, 1, 2) of face ``f`` holds ``vertex``, or ``-1`` if none does.

    The inverse of [`corner_triple`][ordito.kernels.triangles.corner_triple]: that reads a face's
    three vertex indices by corner, this looks up a vertex's corner within a named face. First-match
    wins on a degenerate face with a repeated vertex index, matching every other by-index lookup in
    this module (e.g. [`corner_triple`][ordito.kernels.triangles.corner_triple]'s own row order).
    """
    for k in range(3):
        if faces[f * 3 + k] == vertex:
            return k
    return wp.int32(-1)


@wp.func
def known_local_corner(faces: wp.array[wp.int32], f: wp.int32, vertex: wp.int32) -> wp.int32:
    """
    Which corner (0, 1, 2) of face ``f`` holds ``vertex``, for a caller that knows one does.

    [`local_corner`][ordito.kernels.triangles.local_corner] without the miss: corners 0 and 1 are
    tested and corner 2 is taken otherwise, so a vertex the face does not hold reads ``2``.
    First-match wins on a degenerate face, as there.
    """
    base = f * wp.int32(3)
    if faces[base] == vertex:
        return wp.int32(0)
    if faces[base + wp.int32(1)] == vertex:
        return wp.int32(1)
    return wp.int32(2)


@wp.func
def write_corner_triple(
    out: wp.array[wp.int32], row: wp.int32, a: wp.int32, b: wp.int32, c: wp.int32
) -> None:
    """
    Write ``(a, b, c)`` into row ``row`` of a flat 3-stride buffer.

    The write-side counterpart of [`corner_triple`][ordito.kernels.triangles.corner_triple], and
    only for the sites that permute or relocate an existing triple -- an edge flip's two rewritten
    faces (``remesh.write_flipped_quad``), a compaction moving a survivor to a new row
    (``remesh.compact_decimation_pass``, which is exactly where naming the row pays: it reads one
    row base and writes another). Most triangle-emitting kernels in the tree instead synthesize a
    face from local context (a fan, a cut, a bridge) rather than reorder one, and those stay as they
    are -- there is no shared decision to extract from a one-off construction. No
    separate "reversed" sibling: a full ``np.fliplr``-style reversal is this same function called
    ``write_corner_triple(out, row, c, b, a)`` -- callers pass their own arguments in the order they
    want written, the way ``repair.reverse_face_winding`` does, rather than naming a second
    ``@wp.func`` whose body would be this one's with its parameters permuted (identical code once
    inlined, so the only thing a "reversed" sibling would add is a second name for the same three
    atomics).
    ``levelset.shell_face`` swaps corners 0 and 1 instead -- a *different* reversal, and not an
    adopter of this function.
    """
    out[row * wp.int32(3) + wp.int32(0)] = a
    out[row * wp.int32(3) + wp.int32(1)] = b
    out[row * wp.int32(3) + wp.int32(2)] = c


@wp.func
def write_corner_triple_reversible(
    out: wp.array[wp.int32], row: wp.int32, a: wp.int32, b: wp.int32, c: wp.int32, reverse: wp.bool
) -> None:
    """
    [`write_corner_triple`][ordito.kernels.triangles.write_corner_triple], reversed by ``reverse``.

    The one decision several face-emitting kernels share -- write a triple forward, or with its
    first and last corners swapped (trimesh's ``np.fliplr``) -- factored once rather than repeated
    at every call site that computes a per-face orientation flag
    (``creation.revolve_cap_faces``/``offset_cap_faces_both``/``truncated_prism_geometry``,
    ``repair.write_face_winding``). Still just
    ``write_corner_triple`` under either branch, so this is not the permuted "reversed" sibling that
    function's own docstring declines to add: the swap happens once here, at the one place a
    *runtime* flag decides which of the two a caller wanted, not as a second three-atomic body.
    """
    if reverse:
        write_corner_triple(out, row, c, b, a)
    else:
        write_corner_triple(out, row, a, b, c)


@wp.func
def face_vertices(
    vertices: wp.array[Any], faces: wp.array[wp.int32], face_index: wp.int32
) -> tuple[Any, Any, Any]:
    """
    Load the three per-corner values of face ``face_index`` from a flat index buffer.

    Generic over the value dtype: works for positions (``wp.vec3``/``wp.vec3d``/``wp.vec2``)
    as well as per-vertex scalar fields.
    """
    i0, i1, i2 = corner_triple(faces, face_index)
    return vertices[i0], vertices[i1], vertices[i2]


@wp.func
def face_normal(vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], face_index: wp.int32):
    """
    Compute the unit normal of face ``face_index``; the zero vector when the face is degenerate.

    The by-index form of [`triangle_normal`][ordito.kernels.predicates.triangle_normal], which is
    how most callers want it. Identical to the normal
    [`face_normals_and_area`][ordito.kernels.triangles.face_normals_and_area] returns -- both
    normalize whenever the cross product is non-zero and hand back exactly the zero vector when it
    is not -- so reach for that one when the area is wanted too, and for this one when it is not.
    """
    v0, v1, v2 = face_vertices(vertices, faces, face_index)
    return triangle_normal(v0, v1, v2)


@wp.func
def store_face_edge_lengths(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    f: wp.int32,
    out_lengths: wp.array2d[wp.float32],
) -> tuple[wp.float32, wp.float32, wp.float32]:
    """
    Write face ``f``'s three side lengths into row ``f`` of ``out_lengths``, and return them.

    Column ``e`` is the edge *opposite* corner ``e``, the igl intrinsic convention that
    ``laplacian.cotmatrix_entries_intrinsic`` reads.
    """
    v0, v1, v2 = face_vertices(vertices, faces, f)
    l0, l1, l2 = side_lengths(v0, v1, v2)
    out_lengths[f, 0] = l0
    out_lengths[f, 1] = l1
    out_lengths[f, 2] = l2
    return l0, l1, l2


@wp.func
def face_vertices_vec3d(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], face_index: wp.int32
) -> tuple[wp.vec3d, wp.vec3d, wp.vec3d]:
    """Load the three corners of face ``face_index`` promoted to ``wp.vec3d``."""
    v0, v1, v2 = face_vertices(vertices, faces, face_index)
    return to_vec3d(v0), to_vec3d(v1), to_vec3d(v2)


@wp.func
def face_signed_volume(
    vertices: wp.array[Any], faces: wp.array[wp.int32], face_index: wp.int32, center: Any
):
    """Signed volume of the tetrahedron ``(center, v0, v1, v2)`` of face ``face_index``."""
    # The sum over faces is the mesh volume, in the vertices' scalar type.
    p0, p1, p2 = face_vertices(vertices, faces, face_index)
    d = wp.dot(p0 - center, wp.cross(p1 - center, p2 - center))
    return d / type(d)(6.0)


@wp.kernel
def face_signed_volumes(
    vertices: wp.array[Any], faces: wp.array[wp.int32], center: Any, out_volumes: wp.array[wp.Float]
) -> None:
    fi = wp.int32(wp.tid())
    out_volumes[fi] = face_signed_volume(vertices, faces, fi, center)


@wp.func
def triangle_cross(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], face_index: wp.int32
) -> wp.vec3:
    """
    Unnormalized normal of face ``face_index``: ``cross(v1 - v0, v2 - v0)``, twice its area.

    Formed by [`triangle_area_vector`][ordito.kernels.predicates.triangle_area_vector] at the
    corner of the largest angle, the well-conditioned one.
    """
    v0, v1, v2 = face_vertices(vertices, faces, face_index)
    return triangle_area_vector(v0, v1, v2)


@wp.func
def triangle_edges(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], face_index: wp.int32
) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
    """Return the three edge vectors of face ``face_index``: ``(v1 - v0, v2 - v0, v2 - v1)``."""
    v0, v1, v2 = face_vertices(vertices, faces, face_index)
    return v1 - v0, v2 - v0, v2 - v1


@wp.func
def face_voronoi_areas(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], face_index: wp.int32
) -> tuple[wp.float32, wp.float32, wp.float32]:
    """
    Return each corner's share of face ``face_index``'s area under the Voronoi mass lumping.

    Meyer et al.'s mixed areas as ``igl::massmatrix`` forms them at ``MASSMATRIX_TYPE_VORONOI``:
    a non-obtuse face splits by its circumcentre (each corner the mean of the two circumcentric
    partials beside it), and an obtuse face gives half its area to the obtuse corner and a quarter
    to each other. Formed in ``float64`` from the ``float32`` corners, since a needle's cosines lose
    every digit in ``float32``, and rounded once to ``float32``, so the three always sum to the
    face's area up to that rounding. A degenerate face (a zero-length edge, or circumcentre weights
    summing to zero) splits evenly, where igl would divide by zero. The Hessian energy's mass
    (``energies.hessian_face_terms``) is the same lumping in different arithmetic, kept apart.
    """
    p0, p1, p2 = face_vertices_vec3d(vertices, faces, face_index)
    l0 = wp.length(p1 - p2)
    l1 = wp.length(p2 - p0)
    l2 = wp.length(p0 - p1)
    area = wp.float64(0.5) * wp.length(wp.cross(p1 - p0, p2 - p0))
    even = area / wp.float64(3.0)
    q0 = even
    q1 = even
    q2 = even
    if l0 > wp.float64(0.0) and l1 > wp.float64(0.0) and l2 > wp.float64(0.0):
        c0 = (l2 * l2 + l1 * l1 - l0 * l0) / (wp.float64(2.0) * l1 * l2)
        c1 = (l0 * l0 + l2 * l2 - l1 * l1) / (wp.float64(2.0) * l2 * l0)
        c2 = (l1 * l1 + l0 * l0 - l2 * l2) / (wp.float64(2.0) * l0 * l1)
        b0 = c0 * l0
        b1 = c1 * l1
        b2 = c2 * l2
        weight = b0 + b1 + b2
        if weight != wp.float64(0.0):
            partial0 = b0 / weight * area
            partial1 = b1 / weight * area
            partial2 = b2 / weight * area
            q0 = wp.float64(0.5) * (partial1 + partial2)
            q1 = wp.float64(0.5) * (partial2 + partial0)
            q2 = wp.float64(0.5) * (partial0 + partial1)
        half = wp.float64(0.5) * area
        quarter = wp.float64(0.25) * area
        if c0 < wp.float64(0.0):
            q0 = half
            q1 = quarter
            q2 = quarter
        elif c1 < wp.float64(0.0):
            q0 = quarter
            q1 = half
            q2 = quarter
        elif c2 < wp.float64(0.0):
            q0 = quarter
            q1 = quarter
            q2 = half
    return wp.float32(q0), wp.float32(q1), wp.float32(q2)


@wp.func
def face_normals_and_area(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], face_index: wp.int32
) -> tuple[wp.vec3, wp.float32]:
    """
    Return the unit normal and the area of face ``face_index``, in one pass over its corners.

    The normal is [`face_normal`][ordito.kernels.triangles.face_normal]'s exactly -- unit, or the
    zero vector for an exactly degenerate face -- and this one returns the area alongside it.

    **The zero test is against zero and not against a tolerance, and that is load-bearing at small
    mesh scale.** ``|cross|`` scales as ``h^2``, so an absolute floor of
    ``TOLERANCE_ZERO_CONSTANT`` (which this used to carry) puts *every* face of a small enough mesh
    below it and hands back the raw cross product as a "unit" normal of magnitude ``2 * area``.
    Nothing downstream reads that as an error: ``normals.vertex_normals`` then area-weights those,
    squaring the smallness, and ``wp.normalize`` sees a vector whose ``length_sq`` has underflowed
    ``float32`` to exactly zero -- so every vertex normal on the mesh comes back zero, and with them
    every curvature, every smoothing normal and every sign test built on one. Dividing by ``norm``
    is well conditioned for *any* positive ``norm``; at ``norm == 0`` the cross product is already
    the zero vector, so the two branches agree there and the tolerance was never protecting the
    division.
    """
    normal = triangle_cross(vertices, faces, face_index)
    norm = wp.length(normal)
    if norm > wp.float32(0.0):
        normal = normal / norm
    area = 0.5 * norm
    return normal, area


@wp.func
def ordered_normal_angle(
    f0: wp.int32, normal_0: wp.vec3, f1: wp.int32, normal_1: wp.vec3
) -> wp.float32:
    """
    Return the angle between two faces' unit normals, the lower-indexed face's normal first.

    ``predicates.vector_angle`` is not bit-symmetric on CUDA (nvcc contracts its cross and dot
    products into FMAs by operand position), so an angle that feeds a threshold reads its pair in
    one order whatever order the caller holds it in: an edge-face table filled in atomic arrival
    order, a mate, an adjacency row. Every face-pair angle in the tree goes through here.
    """
    if f0 <= f1:
        return vector_angle(normal_0, normal_1)
    return vector_angle(normal_1, normal_0)


@wp.func
def face_pair_angle(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], f0: wp.int32, f1: wp.int32
) -> wp.float32:
    """
    Return the angle between faces ``f0`` and ``f1``'s unit normals, formed from the positions.

    [`ordered_normal_angle`][ordito.kernels.triangles.ordered_normal_angle] of the normals
    [`face_normals_and_area`][ordito.kernels.triangles.face_normals_and_area] forms (the ones
    ``triangles.face_normals_and_areas`` stores), so it equals ``adjacency.face_adjacency_angles``
    on the stored table bit for bit, whichever face comes first.
    """
    normal_0, _area_0 = face_normals_and_area(vertices, faces, f0)
    normal_1, _area_1 = face_normals_and_area(vertices, faces, f1)
    return ordered_normal_angle(f0, normal_0, f1, normal_1)


@wp.kernel
def face_normals_and_areas(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    out_normals: wp.array[wp.vec3],
    out_areas: wp.array[wp.float32],
) -> None:
    f = wp.int32(wp.tid())
    normal, area = face_normals_and_area(vertices, faces, f)
    out_normals[f] = normal
    out_areas[f] = area


@wp.func
def face_area(vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], f: wp.int32) -> wp.float32:
    # ``face_normals_and_areas``' area alone -- ``0.5 * |triangle_cross|``, the same expression
    # ``face_normals_and_area`` forms, so the two agree bit for bit.
    return 0.5 * wp.length(triangle_cross(vertices, faces, f))


@wp.kernel
def face_areas(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], out_areas: wp.array[wp.float32]
) -> None:
    # ``face_area`` per face, for a consumer that never reads the normal: ``sample.sample_surface``
    # writes it straight into its CDF buffer and scans in place.
    f = wp.int32(wp.tid())
    out_areas[f] = face_area(vertices, faces, f)


@wp.func
def corner_angles_of_edges(e01: Any, e02: Any, e12: Any) -> tuple[Any, Any, Any]:
    # The three interior angles of the triangle with edges ``v1 - v0``, ``v2 - v0`` and
    # ``v2 - v1``, in their precision: two ``vector_angle``s and the third as ``pi`` less both,
    # all three zero when any falls below ``TOLERANCE_MERGE`` (a degenerate face). The rule of
    # ``face_corner_angles`` (``float32``) and ``face_corner_angles_d`` (``float64``, the tangent
    # angles of the vector heat method).
    a0 = vector_angle(e01, e02)
    a1 = vector_angle(-e01, e12)
    a2 = type(a0)(PI) - a0 - a1
    tolerance = type(a0)(TOLERANCE_MERGE_CONSTANT)
    if (a0 < tolerance) or (a1 < tolerance) or (a2 < tolerance):
        return type(a0)(0.0), type(a0)(0.0), type(a0)(0.0)
    return a0, a1, a2


@wp.func
def face_corner_angles(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], face_index: wp.int32
) -> tuple[wp.float32, wp.float32, wp.float32]:
    """
    Interior angles at the three corners of face ``face_index``; all zero for a degenerate face.

    The body of the ``angles`` kernel, named so a kernel that weights by corner angle can take them
    in registers rather than through an ``(n_faces, 3)`` table -- ``normals.vertex_normals``'
    ``"angle"`` path is the one that does.
    """
    edges = triangle_edges(vertices, faces, face_index)

    # ``vector_angle`` is atan2(|a x b|, a . b) and is scale-free, so the edges go in unnormalized
    # (three ``wp.normalize`` calls fewer) -- and a sliver, whose angles sit near 0 and pi, is
    # precisely where the ``acos(a . b)`` this replaces amplified the round-off already in the dot
    # product. Against a float64 reference on the same float32 vertex buffer the gain grows with
    # sliverness, and on a finely sectioned cylinder the old form was closing on the 1e-5 the parity
    # tests compare at.
    #
    # It also removes the spurious pi/2 that ``acos`` of a zeroed ``normalize`` returned for a
    # zero-length edge; the degeneracy guard below now fires on the angle itself rather than on
    # the third angle's residue. Both spellings end at (0, 0, 0) there, by different routes.
    #
    # The other corner-angle formulation in the tree is ``energies.internal_angles_and_sums``, which
    # is the law of cosines on squared edge lengths in float64 and additionally accumulates the
    # per-vertex angle sums its curvature correction needs. It is not this kernel at a wider dtype:
    # there each angle is derived independently (so the three sum to pi only up to round-off) and a
    # sliver reads 0 or pi through the acos clamp, where this one takes the third angle as
    # ``PI - a0 - a1`` and zeroes all three of a degenerate face.
    return corner_angles_of_edges(edges[0], edges[1], edges[2])


@wp.func
def face_corner_angles_d(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], face_index: wp.int32
) -> tuple[wp.float64, wp.float64, wp.float64]:
    # ``face_corner_angles`` from the corners promoted to ``float64``: the same rule
    # (``corner_angles_of_edges``) without the ``float32`` rounding of the edges and angles.
    v0, v1, v2 = face_vertices_vec3d(vertices, faces, face_index)
    return corner_angles_of_edges(v1 - v0, v2 - v0, v2 - v1)


@wp.func
def halfedge_corner_angle(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], h: wp.int32
) -> wp.float32:
    # Interior angle at the corner halfedge ``h`` leaves: entry ``(h // 3, h % 3)`` of the
    # ``angles`` table, formed on demand by the same ``face_corner_angles`` for a kernel that reads
    # a few rings rather than every face.
    a0, a1, a2 = face_corner_angles(vertices, faces, h // wp.int32(3))
    return wp.vec3(a0, a1, a2)[h % wp.int32(3)]


@wp.kernel
def angles(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], out_angles: wp.array2d[wp.float32]
) -> None:
    f = wp.int32(wp.tid())
    a0, a1, a2 = face_corner_angles(vertices, faces, f)
    write_row_triple(out_angles, f, a0, a1, a2)


@wp.kernel
def face_normals_and_corner_angles(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    out_normals: wp.array[wp.vec3],
    out_angles: wp.array2d[wp.float32],
) -> None:
    # ``face_normals_and_areas``' normal and ``angles``' row in one pass over the corners, for
    # ``triangles.corner_normals`` at ``weighting="angle"``, which needs both and never the area.
    # The two bodies are the shared ``face_normals_and_area`` / ``face_corner_angles``.
    f = wp.int32(wp.tid())
    normal, _area = face_normals_and_area(vertices, faces, f)
    out_normals[f] = normal
    a0, a1, a2 = face_corner_angles(vertices, faces, f)
    write_row_triple(out_angles, f, a0, a1, a2)


@wp.func
def triangle_radius_ratio(a: Any, b: Any, c: Any) -> wp.Float:
    # VCG ``QualityRadii`` ("inradius/circumradius"): the ratio of the two radii, rescaled so an
    # equilateral triangle reads 1 (the bare geometric ratio is 1/2 there). Symmetric in the three
    # side lengths; zero for a degenerate triangle.
    #
    # ``(ab + ca - bc)(bc + ab - ca)(ca + bc - ab)`` is ``8 (s - a)(s - b)(s - c)``, which is
    # ``2 |cross|^2 / s``: formed from the area vector rather than from the differences, which
    # cancel on a needle (the reasoning of ``predicates.triangle_aspect_ratio``, whose reciprocal
    # this is).
    bc, ca, ab = side_lengths(a, b, c)
    product = ab * ca * bc
    if product <= type(product)(0.0):
        return type(product)(0.0)
    half_perimeter = (ab + ca + bc) / type(product)(2.0)
    double_area_sq = wp.length_sq(triangle_area_vector(a, b, c))
    return type(product)(2.0) * double_area_sq / (half_perimeter * product)


@wp.func
def triangle_area_max_side(a: Any, b: Any, c: Any) -> wp.Float:
    # VCG ``Quality`` ("area/max side"): twice the area over the longest side squared, so it is
    # scale-invariant despite the name. ``sqrt(3)/2`` for an equilateral triangle, 0 for a
    # degenerate one.
    ab = b - a
    ac = c - a
    longest_sq = wp.max(wp.max(wp.length_sq(ab), wp.length_sq(ac)), wp.length_sq(wp.sub(c, b)))
    if longest_sq <= type(longest_sq)(0.0):
        return type(longest_sq)(0.0)
    return triangle_double_area(a, b, c) / longest_sq


@wp.func
def triangle_mean_ratio(a: Any, b: Any, c: Any) -> wp.Float:
    # VCG ``QualityMeanRatio``: ``4 * sqrt(3) * area / (a^2 + b^2 + c^2)`` -- 1 for an equilateral
    # triangle, 0 for a degenerate one.
    ab = b - a
    ac = c - a
    sum_sq = wp.length_sq(ab) + wp.length_sq(ac) + wp.length_sq(wp.sub(c, b))
    if sum_sq <= type(sum_sq)(0.0):
        return type(sum_sq)(0.0)
    return type(sum_sq)(2.0) * wp.sqrt(type(sum_sq)(3.0)) * triangle_double_area(a, b, c) / sum_sq


@wp.func
def triangle_quality(a: Any, b: Any, c: Any, metric: wp.int32) -> wp.Float:
    # Warp-uniform dispatch over the ``QUALITY_*`` selectors: one compiled module for all five
    # metrics, since a ``wp.Function`` cannot cross the ``wp.launch`` boundary.
    if metric == QUALITY_ASPECT_RATIO:
        return triangle_aspect_ratio(a, b, c)
    if metric == QUALITY_RADIUS_RATIO:
        return triangle_radius_ratio(a, b, c)
    if metric == QUALITY_AREA_MAX_SIDE:
        return triangle_area_max_side(a, b, c)
    if metric == QUALITY_MEAN_RATIO:
        return triangle_mean_ratio(a, b, c)
    return type(a[0])(0.5) * triangle_double_area(a, b, c)


@wp.kernel
def face_quality(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    metric: wp.int32,
    out_quality: wp.array[wp.float32],
) -> None:
    f = wp.int32(wp.tid())
    v0, v1, v2 = face_vertices(vertices, faces, f)
    out_quality[f] = triangle_quality(v0, v1, v2, metric)


@wp.func
def triangle_nondegenerate(v0: wp.vec3, v1: wp.vec3, v2: wp.vec3) -> wp.bool:
    """
    Whether triangle ``(v0, v1, v2)`` is not degenerate, trimesh's ``nondegenerate`` test.

    The two edges leaving ``v0`` and the heights over them must all exceed
    ``TOLERANCE_MERGE_CONSTANT``. The area is ``face_normals_and_area``'s: half the length of the
    area vector [`triangle_area_vector`][ordito.kernels.predicates.triangle_area_vector] forms at
    the largest angle. Shared by ``face_nondegenerate_mask`` and ``repair``'s collapse pass, which
    tests corners it has just remapped.
    """
    e0 = v1 - v0
    e1 = v2 - v0
    area = 0.5 * wp.length(triangle_area_vector(v0, v1, v2))
    length_e0 = wp.length(e0)
    length_e1 = wp.length(e1)
    height_e0 = 2.0 * area / length_e0
    height_e1 = 2.0 * area / length_e1
    return (
        (height_e0 > TOLERANCE_MERGE_CONSTANT)
        and (height_e1 > TOLERANCE_MERGE_CONSTANT)
        and (length_e0 > TOLERANCE_MERGE_CONSTANT)
        and (length_e1 > TOLERANCE_MERGE_CONSTANT)
    )


@wp.kernel
def face_nondegenerate_mask(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], out_nondegenerate: wp.array[wp.bool]
) -> None:
    f = wp.int32(wp.tid())
    v0, v1, v2 = face_vertices(vertices, faces, f)
    out_nondegenerate[f] = triangle_nondegenerate(v0, v1, v2)


@wp.kernel
def barycentric_to_points(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    barycentric: wp.array[wp.vec3],
    out_points: wp.array[wp.vec3],
) -> None:
    f = wp.int32(wp.tid())
    v0, v1, v2 = face_vertices(vertices, faces, f)
    face_barycentric = barycentric[f]
    s = face_barycentric[0] + face_barycentric[1] + face_barycentric[2]
    face_barycentric = face_barycentric / s
    out_points[f] = v0 * face_barycentric[0] + v1 * face_barycentric[1] + v2 * face_barycentric[2]


@wp.func
def point_barycentric(v0: wp.vec3, v1: wp.vec3, v2: wp.vec3, point: wp.vec3) -> wp.vec3:
    """
    Barycentric coordinates of ``point`` projected into the plane of triangle ``(v0, v1, v2)``.

    The denominator is written ``|e0 x e1|^2``, from products that never cancel. **The obvious
    alternative -- Cramer's rule on the Gram system, whose denominator is the algebraically equal
    ``|e0|^2 |e1|^2 - (e0 . e1)^2`` -- was a second public ``method`` here and was removed, because
    it is worse at every triangle shape and scale and better at none.** Its two terms agree to more
    digits as the corner angle closes, so the subtraction loses them.

    Measured against a ``float128`` oracle over a wide sweep of base scales and triangle heights,
    this form sits at ``float32`` eps in every cell, flat in the scale, where Cramer degrades
    monotonically with sliverness: at a height around ``1e-4`` of the base it returns values that
    are *finite and wholly wrong*, which is worse than the ``nan`` it gives below that because
    nothing downstream can detect it. The breakdown is not a ``float32`` artifact -- the same sweep
    shows ``float128`` Cramer departing from the exact answer too -- so no widening rescues it. The
    two cost the same, both at the launch floor.

    Zero area -- a triangle that really is a segment or a point, not merely a thin one -- is
    answered rather than forwarded as an infinity: the coordinates are then taken along the longest
    edge, which is not an approximation but the triangle itself.
    """
    e0 = v1 - v0
    e1 = v2 - v0
    w = point - v0
    n = wp.cross(e0, e1)
    denom = wp.length_sq(n)
    if denom > 0.0:
        inverse_denominator = 1.0 / denom
        b1 = wp.dot(wp.cross(w, e1), n) * inverse_denominator
        b2 = wp.dot(wp.cross(e0, w), n) * inverse_denominator
        return wp.vec3(1.0 - b1 - b2, b1, b2)

    d01 = wp.length_sq(e0)
    d12 = wp.length_sq(v2 - v1)
    d20 = wp.length_sq(e1)
    if d01 >= d12 and d01 >= d20:
        t = segment_coordinate(v0, v1, point)
        return wp.vec3(1.0 - t, t, 0.0)
    if d12 >= d20:
        t = segment_coordinate(v1, v2, point)
        return wp.vec3(0.0, 1.0 - t, t)
    t = segment_coordinate(v2, v0, point)
    return wp.vec3(t, 0.0, 1.0 - t)


@wp.kernel
def points_to_barycentric(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    out_barycentric: wp.array[wp.vec3],
) -> None:
    f = wp.int32(wp.tid())
    v0, v1, v2 = face_vertices(vertices, faces, f)
    out_barycentric[f] = point_barycentric(v0, v1, v2, points[f])


@wp.kernel
def closest_point(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    out_closest: wp.array[wp.vec3],
) -> None:
    f = wp.int32(wp.tid())
    corner_a, corner_b, corner_c = face_vertices(vertices, faces, f)
    ab, ac, bc = triangle_edges(vertices, faces, f)

    # check if P is in vertex region outside A
    ap = points[f] - corner_a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    is_a = d1 < 0.0 and d2 < 0.0
    if is_a:
        out_closest[f] = corner_a
        return

    # check if P in vertex region outside B
    bp = points[f] - corner_b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    is_b = d3 > -TOLERANCE_ZERO_CONSTANT and d4 <= d3
    if is_b:
        out_closest[f] = corner_b
        return

    # check if P in edge region of AB, if so return projection of P onto A
    vc = (d1 * d4) - (d3 * d2)
    is_ab = (
        vc < TOLERANCE_ZERO_CONSTANT
        and d1 > -TOLERANCE_ZERO_CONSTANT
        and d3 < TOLERANCE_ZERO_CONSTANT
    )
    if is_ab:
        v = d1 / (d1 - d3)
        out_closest[f] = corner_a + v * ab
        return

    # check if P in vertex region outside C
    cp = points[f] - corner_c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    is_c = d6 > -TOLERANCE_ZERO_CONSTANT and d5 <= d6
    if is_c:
        out_closest[f] = corner_c
        return

    # check if P in edge region of AC, if so return projection of P onto AC
    vb = (d5 * d2) - (d1 * d6)
    is_ac = (
        vb < TOLERANCE_ZERO_CONSTANT
        and d2 > -TOLERANCE_ZERO_CONSTANT
        and d6 < TOLERANCE_ZERO_CONSTANT
    )
    if is_ac:
        w = d2 / (d2 - d6)
        out_closest[f] = corner_a + w * ac
        return

    # check if P in edge region of BC, if so return projection of P onto BC
    va = (d3 * d6) - (d5 * d4)
    is_bc = (
        va < TOLERANCE_ZERO_CONSTANT
        and (d4 - d3) > -TOLERANCE_ZERO_CONSTANT
        and (d5 - d6) > -TOLERANCE_ZERO_CONSTANT
    )
    if is_bc:
        d43 = d4 - d3
        w = d43 / (d43 + (d5 - d6))
        out_closest[f] = corner_b + w * bc
        return

    # any remaining points must be inside face region
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    out_closest[f] = corner_a + ab * v + ac * w


@wp.func
def block_area_weighted_centroid_sum(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], block: wp.int32, lane: wp.int32
) -> wp.vec4:
    # The block's sum of each face's contribution to a *surface* centroid over the faces
    # ``block_chunk_1d`` gives it: its barycentre scaled by its area (components 0-2) and that area
    # (3), in every lane. Summing the pair over the mesh and dividing gives the area-weighted mean.
    # Lanes stride the chunk by ``wp.block_dim()`` (the one CPU lane walks it all) and
    # ``block_sum`` combines them. The block half of ``measures.surface_centroid`` and of
    # ``sample.sample_volume``'s fan apex, which differ only in how they commit the block sums.
    #
    # ``triangle_double_area`` over the corners already loaded rather than
    # ``face_normals_and_area``, which re-enters ``face_vertices`` through ``triangle_cross`` and
    # normalizes a normal a centroid reduction then discards; the expression is the same one either
    # way (``0.5 * |cross(v1 - v0, v2 - v0)|``), so the areas are bit-identical.
    offset, count = block_chunk_1d(faces.shape[0] // 3, block)
    total = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for k in range(lane, count, wp.block_dim()):
        v0, v1, v2 = face_vertices(vertices, faces, offset + k)
        area = 0.5 * triangle_double_area(v0, v1, v2)
        contrib = (v0 + v1 + v2) * (area / 3.0)
        total += wp.vec4(contrib[0], contrib[1], contrib[2], area)
    return block_sum(total)


@wp.kernel
def face_centroids(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], out_centroids: wp.array[wp.vec3]
) -> None:
    # Each face's barycentre: the mean of its three corners.
    f = wp.int32(wp.tid())
    v0, v1, v2 = face_vertices(vertices, faces, f)
    out_centroids[f] = (v0 + v1 + v2) / 3.0


@wp.func
def face_gradient_given(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    normal: wp.vec3,
    face_area: wp.float32,
    values: wp.array[wp.float64],
    f: wp.int32,
) -> wp.vec3d:
    # Gradient of a per-vertex scalar field inside face ``f``, in the face's plane:
    #   grad = 1/(2A) * sum_k values_k * (n x e_k^opp),   e_k^opp the CCW edge opposite corner k.
    #
    # Accumulated in float64. The fields this serves (diffused heat, geodesic distance) decay
    # exponentially and a float32 sum of the cross products loses the far field, so the geometry is
    # promoted rather than the result being widened after the fact.
    #
    # A degenerate face contributes nothing and returns the zero vector. The face's unit normal and
    # area are passed in: read from caller tables (``face_gradient``) or formed in the thread by
    # ``face_normals_and_area`` (``face_gradients_from_positions``), the same values either way.
    i0, i1, i2 = corner_triple(faces, f)
    v0, v1, v2 = face_vertices_vec3d(vertices, faces, f)
    n = to_vec3d(normal)
    area = wp.float64(face_area)

    grad = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    if area > wp.float64(0.0):
        grad = (
            values[i0] * wp.cross(n, v2 - v1)
            + values[i1] * wp.cross(n, v0 - v2)
            + values[i2] * wp.cross(n, v1 - v0)
        ) / (wp.float64(2.0) * area)
    return grad


@wp.func
def face_gradient(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    normals: wp.array[wp.vec3],
    areas: wp.array[wp.float32],
    values: wp.array[wp.float64],
    f: wp.int32,
) -> wp.vec3d:
    # ``face_gradient_given`` with face ``f``'s normal and area read from per-face tables.
    return face_gradient_given(vertices, faces, normals[f], areas[f], values, f)


@wp.func
def face_unit_gradient(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    normals: wp.array[wp.vec3],
    areas: wp.array[wp.float32],
    values: wp.array[wp.float64],
    f: wp.int32,
) -> wp.vec3d:
    # The direction of ``face_gradient``, zero for a zero gradient (a degenerate face, a constant
    # field). Scaled by its largest component before ``normalize``: far from a heat source the
    # gradient is as small as ``1e-300``, whose squared length underflows ``float64`` and would
    # read as zero -- ``igl::heat_geodesics_solve`` normalizes the same way, for the same reason.
    return stable_normalize(face_gradient(vertices, faces, normals, areas, values, f))


@wp.kernel
def face_gradients(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    normals: wp.array[wp.vec3],
    areas: wp.array[wp.float32],
    values: wp.array[wp.float64],
    out_gradients: wp.array[wp.vec3d],
) -> None:
    f = wp.int32(wp.tid())
    out_gradients[f] = face_gradient(vertices, faces, normals, areas, values, f)


@wp.kernel
def face_gradients_from_positions(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    values: wp.array[wp.float64],
    out_gradients: wp.array[wp.vec3d],
) -> None:
    # ``face_gradients`` with the normal and area formed in the thread by ``face_normals_and_area``
    # (the body of ``face_normals_and_areas``), so the result is bit for bit the two-kernel one
    # and no per-face normal or area table is written. The kernels differ only in where the normal
    # and area come from.
    f = wp.int32(wp.tid())
    normal, area = face_normals_and_area(vertices, faces, f)
    out_gradients[f] = face_gradient_given(vertices, faces, normal, area, values, f)


# Concrete overloads, registered at import -- rationale in ``ordito/kernels/reduce.py``.
# This module backs 15 kernel modules and 2 wrappers, so each rebuild is
# widely felt.
#
# The vertex precision and the volume precision move together: ``face_signed_volumes`` reads a
# ``wp.vec3`` cloud into ``wp.float32`` volumes or a ``wp.vec3d`` one into ``wp.float64``, never a
# mixture, because the wrapper derives the output dtype from the vertex dtype.
# The concrete handle keyed by the vertex dtype -- see
# [`OverloadTable`][ordito.kernels.array.OverloadTable]. This kernel is the tree's clearest case:
# it is generic in *three* parameters (the vertex array, the apex vector and the output scalar), and
# resolution cost scales with that count, so launching through the handle roughly halves its host
# cost with the output bit-identical.
FACE_SIGNED_VOLUMES: OverloadTable


def _register_overloads() -> None:
    """Instantiate every concrete overload of this module's generic kernels."""
    global FACE_SIGNED_VOLUMES
    FACE_SIGNED_VOLUMES = OverloadTable(
        face_signed_volumes,
        {
            vector: [wp.array[vector], wp.array[wp.int32], vector, wp.array[scalar]]
            for vector, scalar in ((wp.vec3, wp.float32), (wp.vec3d, wp.float64))
        },
    )


_register_overloads()


@wp.func
def is_crease_edge(
    faces: wp.array[wp.int32],
    crease_keys_sorted: wp.array[wp.uint64],
    base: wp.uint64,
    halfedge: wp.int32,
) -> wp.bool:
    # Whether the undirected edge a halfedge lies on is in the crease set. An empty set answers
    # ``False`` for every edge without a special case: ``binary_search_sorted_contains`` short-
    # circuits before reading, so the no-crease path costs one compare per rotation step.
    return binary_search_sorted_contains(
        crease_keys_sorted, pack_edge_key(faces[halfedge], faces[halfedge_next(halfedge)], base)
    )


@wp.func
def corner_weight(
    weights: wp.array[wp.float32], per_corner: wp.bool, halfedge: wp.int32
) -> wp.float32:
    """
    Weight of corner ``halfedge``, from a per-corner table or a per-face one.

    ``weighting="area"`` has one weight per *face*, and broadcasting it to the face's three corners
    on the host cost an ``arange_repeat`` launch and a gather -- two launches and two buffers to
    restate ``halfedge // 3``, which this kernel already computes. The branch is warp-uniform.
    """
    if per_corner:
        return weights[halfedge]
    return weights[halfedge // 3]


# Smooth-group sizes past which a corner leaves its group to the ring pass (``triangles.
# _sum_long_corner_groups``): on CUDA with no crease set and with one, and on the CPU. A group of
# ``k`` corners costs ``corner_normals`` ``k`` walks of ``k`` steps, so a corner whose walk passes
# the cap (its ``group_cap`` argument) stops there and marks itself ``CORNER_PENDING``; a group no
# larger walks whole, as it always did, so a mesh with none is untouched bit for bit. The ring
# pass costs a call a fixed ~0.15-0.2 ms on CUDA (``halfedge.vertex_one_rings`` and its readback;
# ~0.25 ms on the CPU), a CUDA step searching the crease set ~4x a plain one, and the CPU walks
# its corners in turn, so the caps sit near the crossovers measured on cones (2026-11-13, old
# walk against the ring pass): CUDA smooth ~1 000-1 600 corners, creased ~300, CPU ~150-200
# either way. Any cap leaves a band above it where the pass's fixed cost loses, worst just past
# the cap (1.5-2x a 0.2-0.6 ms call) and at par by about twice the cap.
CORNER_GROUP_LONG_SMOOTH = 1024
CORNER_GROUP_LONG_CREASED = 192
CORNER_GROUP_LONG_CPU = 128
# The x component a pending corner's normal holds until a long pass writes it: a unit or zero
# normal never reaches it.
CORNER_PENDING = wp.float32(4.0)


@wp.func
def corner_group_sum(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    face_normals: wp.array[wp.vec3],
    corner_weights: wp.array[wp.float32],
    weights_per_corner: wp.bool,
    crease_keys_sorted: wp.array[wp.uint64],
    base: wp.uint64,
    corner: wp.int32,
    cap: wp.int32,
) -> tuple[wp.vec3, wp.bool]:
    # The weighted sum over corner ``corner``'s smooth group -- the faces reachable by rotating
    # about its vertex without crossing a crease -- by one walk from the corner, and whether the
    # walk finished: ``False`` once the group holds more than ``cap`` corners, the sum then partial.
    total = face_normals[corner // 3] * corner_weight(corner_weights, weights_per_corner, corner)

    # Counter-clockwise about the vertex: ``h -> twins[prev(h)]``, the rotation
    # ``halfedge.vertex_one_rings`` walks. The edge crossed is the one ``prev(h)`` lies on.
    #
    # ``closed_loop`` is tracked separately from ``halfedge == corner`` rather than read off it:
    # the very first step can break on a crease *before* ``halfedge`` is ever reassigned, which
    # leaves it sitting at its initial value of ``corner`` -- indistinguishable from a genuine full
    # rotation back to the start if the two were conflated, and that collision silently skipped the
    # clockwise half whenever a corner's own ``prev`` edge happened to be a crease.
    #
    # The cap bounds the two loops' trip counts, so a walk that runs out of steps has more than
    # ``cap`` corners: a count tested in the loop body instead changed how nvcc contracts the sum
    # (an ulp on 8 % of a sphere's corners).
    halfedge = corner
    closed_loop = wp.bool(False)
    ended = wp.bool(False)
    steps = wp.int32(0)
    for _ in range(cap):
        crossing = halfedge_prev(halfedge)
        if is_crease_edge(faces, crease_keys_sorted, base, crossing):
            ended = wp.bool(True)
            break
        halfedge = twins[crossing]
        if halfedge < 0:
            ended = wp.bool(True)
            break  # a boundary edge ends the fan
        if halfedge == corner:
            closed_loop = wp.bool(True)
            ended = wp.bool(True)
            break  # back at the start: the fan closed and every face is already counted
        steps += 1
        total += face_normals[halfedge // 3] * corner_weight(
            corner_weights, weights_per_corner, halfedge
        )
    if not ended:
        return total, wp.bool(False)

    # Clockwise, the inverse rotation ``h -> next(twins[h])``, crossing ``h``'s own edge. Skipped
    # entirely when the fan already closed, since every face is then already counted.
    if not closed_loop:
        ended = wp.bool(False)
        halfedge = corner
        for _ in range(cap - steps):
            if is_crease_edge(faces, crease_keys_sorted, base, halfedge):
                ended = wp.bool(True)
                break
            twin = twins[halfedge]
            if twin < 0:
                ended = wp.bool(True)
                break
            halfedge = halfedge_next(twin)
            if halfedge == corner:
                ended = wp.bool(True)
                break
            total += face_normals[halfedge // 3] * corner_weight(
                corner_weights, weights_per_corner, halfedge
            )
    return total, ended


# A smooth group sum's length, its CUDA rounding pinned to ``fma(z, z, fma(y, y, x * x))``:
# ``wp.length`` leaves nvcc to choose which square the first fused multiply-add takes, and it
# chose by the code around it -- the capped walk moved it to ``fma(x, x, y * y)``, an ulp on 8 %
# of a sphere's corners. The CPU's ``wp::length`` did not move.
_CORNER_GROUP_LENGTH = """
#if defined(__CUDA_ARCH__)
return sqrtf(__fmaf_rn(v.c[2], v.c[2], __fmaf_rn(v.c[1], v.c[1], __fmul_rn(v.c[0], v.c[0]))));
#else
return wp::length(v);
#endif
"""


@wp.func_native(_CORNER_GROUP_LENGTH)
def corner_group_length(v: wp.vec3) -> wp.float32: ...


@wp.func
def corner_group_normal(total: wp.vec3) -> wp.vec3:
    # A smooth group's sum normalized, or the zero vector where it cancels.
    length = corner_group_length(total)
    if length > TOLERANCE_ZERO_CONSTANT:
        return total / length
    return total


@wp.kernel
def corner_normals(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    face_normals: wp.array[wp.vec3],
    corner_weights: wp.array[wp.float32],
    weights_per_corner: wp.bool,
    crease_keys_sorted: wp.array[wp.uint64],
    base: wp.uint64,
    group_cap: wp.int32,
    out_corner_normals: wp.array2d[wp.vec3],
    out_long: wp.array[wp.int32],
) -> None:
    # One thread per corner, which is one thread per halfedge: corner ``k`` of face ``f`` sits at
    # ``faces[3f + k]``, and halfedge ``3f + k`` is the one leaving that vertex inside that face.
    #
    # The corner's normal averages the *smooth group* around its vertex (``corner_group_sum``),
    # weighted by corner angle, then normalized. So with no creases every corner of a vertex gets
    # that vertex's angle-weighted normal, and with every edge a crease each corner gets its own
    # face's normal. Those two are exact identities and are what the test pins.
    #
    # Every corner walks its whole group, so a hub's corners would cost the square of its valence
    # (``fan_hub`` 14 ms against ~0.1 ms on a uniform mesh of its size). A corner whose group
    # passes ``group_cap`` stops there, marks its normal ``CORNER_PENDING`` and raises
    # ``out_long[0]`` for the wrapper's read; the ring pass then sums its group along the ranked
    # ring (``long_corner_group_ends`` to ``write_long_corner_groups``). Two other forms lost
    # (2026-11-12, CUDA new/old):
    # - each visited face's normal and weight formed in the thread from positions (no table
    #   launch): sphere_small 0.76-0.88x, par on bunny, 1.1-1.45x from 327 k faces, 1.6-1.75x
    #   scrambled, and 2.7-3.6x on cones of 2-8 k faces, where the hub walk recomputes a table
    #   read; a face-count gate cannot see valence;
    # - a group over 64 faces summed once by its lowest corner (found by walking both ways to the
    #   nearest lower corner, ``O(k log k)``) and written to every member: hubs 3.1-4.2x, since one
    #   thread's chain of dependent loads over 40 k faces is slower than 40 k threads re-walking
    #   it from cache, and the restructured loop cost dragon 1.19-1.29x.
    corner = wp.int32(wp.tid())
    face = corner // 3
    total, complete = corner_group_sum(
        faces,
        twins,
        face_normals,
        corner_weights,
        weights_per_corner,
        crease_keys_sorted,
        base,
        corner,
        group_cap,
    )
    if complete:
        out_corner_normals[face, corner - face * 3] = corner_group_normal(total)
    else:
        out_corner_normals[face, corner - face * 3] = wp.vec3(CORNER_PENDING, 0.0, 0.0)
        out_long[0] = wp.int32(1)


@wp.func
def corner_pending(out_corner_normals: wp.array2d[wp.vec3], halfedge: wp.int32) -> wp.bool:
    # Whether ``corner_normals`` left corner ``halfedge`` to a long pass.
    face = halfedge // 3
    return out_corner_normals[face, halfedge - face * 3][0] == CORNER_PENDING


@wp.func
def long_corner_row(
    faces: wp.array[wp.int32],
    ring_halfedges: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    group_cap: wp.int32,
    slot: wp.int32,
) -> tuple[wp.int32, wp.int32]:
    # The bounds of the ring row holding ``slot`` when it is a long one the ring pass sums -- more
    # than ``group_cap`` corners, walked whole -- else ``(-1, -1)``. A pinched vertex's row
    # (a ``-1`` tail, one fan of several) is left to ``corner_normals_pending``.
    h = ring_halfedges[slot]
    if h < 0:
        return wp.int32(-1), wp.int32(-1)
    v = faces[h]
    begin = ring_offsets[v]
    end = ring_offsets[v + 1]
    if end - begin <= group_cap or ring_halfedges[end - 1] < 0:
        return wp.int32(-1), wp.int32(-1)
    return begin, end


@wp.func
def ring_group_break(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    crease_keys_sorted: wp.array[wp.uint64],
    base: wp.uint64,
    halfedge: wp.int32,
    following: wp.int32,
) -> wp.bool:
    # Whether a smooth group ends between ring entry ``halfedge`` and the row's next entry
    # ``following``: the edge ``corner_group_sum``'s counter-clockwise step crosses (``prev(h)``)
    # is a crease, or the step does not reach ``following`` (a boundary ends an open fan's row).
    crossing = halfedge_prev(halfedge)
    if is_crease_edge(faces, crease_keys_sorted, base, crossing):
        return wp.bool(True)
    return twins[crossing] != following


@wp.kernel
def long_corner_group_ends(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    face_normals: wp.array[wp.vec3],
    corner_weights: wp.array[wp.float32],
    weights_per_corner: wp.bool,
    crease_keys_sorted: wp.array[wp.uint64],
    base: wp.uint64,
    group_cap: wp.int32,
    ring_halfedges: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    out_ends: wp.array[wp.int32],
) -> None:
    # One thread per ring slot (``halfedge.vertex_one_rings``' counter-clockwise rows, ranked by
    # rulers in a block on CUDA): 1 where a smooth group ends after the slot, so an exclusive scan
    # numbers the groups of every long row (``long_corner_group``). A long row's last slot ends
    # one whatever its crossing, so no group runs into the next row, and every slot outside a long
    # row is a group of its own that nothing sums. ``face_normals`` and the weights are
    # ``corner_normals``' arguments, carried for one argument list; unread here.
    slot = wp.int32(wp.tid())
    begin, end = long_corner_row(faces, ring_halfedges, ring_offsets, group_cap, slot)
    ends = wp.int32(1)
    if begin >= 0 and slot != end - 1:
        if not ring_group_break(
            faces, twins, crease_keys_sorted, base, ring_halfedges[slot], ring_halfedges[slot + 1]
        ):
            ends = wp.int32(0)
    out_ends[slot] = ends


@wp.func
def long_corner_group(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    crease_keys_sorted: wp.array[wp.uint64],
    base: wp.uint64,
    ring_halfedges: wp.array[wp.int32],
    group_starts: wp.array[wp.int32],
    begin: wp.int32,
    end: wp.int32,
    slot: wp.int32,
) -> wp.int32:
    # The smooth group of slot ``slot`` of the long row ``[begin, end)``: the exclusive scan of
    # ``long_corner_group_ends`` there, except that the slots before the row's first end belong to
    # its last group when the fan is closed through the row's last crossing (the group wraps).
    group = group_starts[slot]
    if group == group_starts[begin]:
        if not ring_group_break(
            faces, twins, crease_keys_sorted, base, ring_halfedges[end - 1], ring_halfedges[begin]
        ):
            group = group_starts[end - 1]
    return group


@wp.kernel
def write_long_corner_groups(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    face_normals: wp.array[wp.vec3],
    corner_weights: wp.array[wp.float32],
    weights_per_corner: wp.bool,
    crease_keys_sorted: wp.array[wp.uint64],
    base: wp.uint64,
    group_cap: wp.int32,
    ring_halfedges: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    group_starts: wp.array[wp.int32],
    sums: GroupSumPass,
    group_sums: wp.array[wp.vec3],
    out_corner_normals: wp.array2d[wp.vec3],
) -> None:
    # One thread per ring slot of a long row: the normal of its smooth group's sum
    # (``scatter.scatter_long_corner_groups``) into its corner, where ``corner_normals``' walk left
    # it pending. A corner of a group no larger than ``group_cap`` keeps its walk's normal,
    # so only the long groups' sums differ from the walk's, in their last bits.
    slot = wp.int32(wp.tid())
    begin, end = long_corner_row(faces, ring_halfedges, ring_offsets, group_cap, slot)
    if begin < 0:
        return
    h = ring_halfedges[slot]
    if not corner_pending(out_corner_normals, h):
        return
    group = long_corner_group(
        faces, twins, crease_keys_sorted, base, ring_halfedges, group_starts, begin, end, slot
    )
    face = h // 3
    out_corner_normals[face, h - face * 3] = corner_group_normal(
        read_group_sum_vector(group_sums, sums, group)
    )


@wp.kernel
def corner_normals_pending(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    face_normals: wp.array[wp.vec3],
    corner_weights: wp.array[wp.float32],
    weights_per_corner: wp.bool,
    crease_keys_sorted: wp.array[wp.uint64],
    base: wp.uint64,
    group_cap: wp.int32,
    out_corner_normals: wp.array2d[wp.vec3],
) -> None:
    # One thread per corner: a corner the ring pass left pending (one on a pinched
    # vertex's other fans) walks its whole group, ``corner_normals``' walk with no cap.
    corner = wp.int32(wp.tid())
    if not corner_pending(out_corner_normals, corner):
        return
    face = corner // 3
    total, _complete = corner_group_sum(
        faces,
        twins,
        face_normals,
        corner_weights,
        weights_per_corner,
        crease_keys_sorted,
        base,
        corner,
        INT32_MAX_CONSTANT,
    )
    out_corner_normals[face, corner - face * 3] = corner_group_normal(total)


@wp.func
def write_face_aabb(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    f: wp.int32,
    out_lower: wp.array[wp.vec3],
    out_upper: wp.array[wp.vec3],
) -> None:
    # Face ``f``'s axis-aligned box into ``out_lower[f]`` / ``out_upper[f]``: ``face_aabb_bounds``
    # per thread, and the trailing threads of ``proximity.sampled_corner_distance_min``.
    v0, v1, v2 = face_vertices(vertices, faces, f)
    lower, upper = triangle_aabb(v0, v1, v2)
    out_lower[f] = lower
    out_upper[f] = upper


@wp.kernel
def face_aabb_bounds(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    out_lower: wp.array[wp.vec3],
    out_upper: wp.array[wp.vec3],
) -> None:
    f = wp.int32(wp.tid())
    write_face_aabb(vertices, faces, f, out_lower, out_upper)


# Most lattice cells a face's box may cover in ``mark_face_cells``; a larger face turns the lattice
# off for the call.
FACE_CELLS_MAX = 4096


@wp.struct
class OverlapCells:
    """The two meshes ``mark_face_cells`` and ``flag_faces_near_cells`` read, and their lattice."""

    vertices_a: wp.array[wp.vec3]
    faces_a: wp.array[wp.int32]
    vertices_b: wp.array[wp.vec3]
    faces_b: wp.array[wp.int32]
    # The box a face of each mesh has to meet to be near the other mesh.
    lower_a: wp.vec3
    upper_a: wp.vec3
    lower_b: wp.vec3
    upper_b: wp.vec3
    # The lattice: its corner, the cells per unit length and the cells along each axis.
    origin: wp.vec3
    inverse_size: wp.vec3
    shape: wp.vec3i
    # How near counts as meeting, added to the box of the face that is asked about.
    margin: wp.float32


@wp.func
def overlap_face_box(pair: OverlapCells, t: wp.int32) -> tuple[wp.vec3, wp.vec3, wp.int32, wp.bool]:
    # The box of face ``t`` (mesh a's faces first, then mesh b's), its mesh, and whether the box
    # meets the mesh's test box. The comparisons are a tree walk's own (``predicates.aabbs_meet``)
    # over the corners it compares, so with the other mesh's box as the test box no pair of faces
    # whose boxes meet is lost.
    n_a = pair.faces_a.shape[0] // 3
    if t < n_a:
        a, b, c = face_vertices(pair.vertices_a, pair.faces_a, t)
        lower, upper = triangle_aabb(a, b, c)
        return lower, upper, wp.int32(0), aabbs_meet(lower, upper, pair.lower_a, pair.upper_a)
    a, b, c = face_vertices(pair.vertices_b, pair.faces_b, t - n_a)
    lower, upper = triangle_aabb(a, b, c)
    return lower, upper, wp.int32(1), aabbs_meet(lower, upper, pair.lower_b, pair.upper_b)


@wp.kernel
def flag_faces_near_box(pair: OverlapCells, out_flags: wp.array[wp.int32]) -> None:
    # 1 for every face whose box meets its mesh's test box, for a call with no lattice.
    # A mesh a branch rather than ``overlap_face_box``, whose merged results cost the CPU 1.1x.
    t = wp.int32(wp.tid())
    n_a = pair.faces_a.shape[0] // 3
    if t < n_a:
        a, b, c = face_vertices(pair.vertices_a, pair.faces_a, t)
        lower, upper = triangle_aabb(a, b, c)
        out_flags[t] = wp.int32(aabbs_meet(lower, upper, pair.lower_a, pair.upper_a))
    else:
        a, b, c = face_vertices(pair.vertices_b, pair.faces_b, t - n_a)
        lower, upper = triangle_aabb(a, b, c)
        out_flags[t] = wp.int32(aabbs_meet(lower, upper, pair.lower_b, pair.upper_b))


@wp.func
def overlap_cell(pair: OverlapCells, p: wp.vec3) -> wp.vec3i:
    # The lattice cell of ``p``, clamped into the lattice. Every step is monotone in each coordinate
    # whatever its rounding, so two boxes sharing a point cover a common cell.
    cell = wp.cw_mul(p - pair.origin, pair.inverse_size)
    return wp.vec3i(
        wp.int32(wp.clamp(cell[0], 0.0, wp.float32(pair.shape[0] - 1))),
        wp.int32(wp.clamp(cell[1], 0.0, wp.float32(pair.shape[1] - 1))),
        wp.int32(wp.clamp(cell[2], 0.0, wp.float32(pair.shape[2] - 1))),
    )


@wp.kernel
def mark_face_cells(
    pair: OverlapCells, first: wp.int32, cells: wp.array2d[wp.uint8], oversized: wp.array[wp.int32]
) -> None:
    # In place: 1 in row ``mesh`` of ``cells`` for every lattice cell the box of a face near the
    # other mesh covers. A box covering too many, or not finite, sets ``oversized`` instead. Faces
    # from ``first`` on; every store of a cell is the same byte, so none is atomic.
    lower, upper, mesh, near = overlap_face_box(pair, first + wp.int32(wp.tid()))
    if not near:
        return
    low = overlap_cell(pair, lower)
    high = overlap_cell(pair, upper)
    n_covered = (high[0] - low[0] + 1) * (high[1] - low[1] + 1)
    if (
        n_covered > FACE_CELLS_MAX
        or n_covered * (high[2] - low[2] + 1) > FACE_CELLS_MAX
        or not (wp.isfinite(lower) and wp.isfinite(upper))
    ):
        oversized[0] = 1
        return
    for i in range(low[0], high[0] + 1):
        for j in range(low[1], high[1] + 1):
            row = (i * pair.shape[1] + j) * pair.shape[2]
            for k in range(low[2], high[2] + 1):
                if cells[mesh, row + k] == wp.uint8(0):
                    cells[mesh, row + k] = wp.uint8(1)


@wp.kernel
def flag_faces_near_cells(
    pair: OverlapCells,
    cells: wp.array2d[wp.uint8],
    oversized: wp.array[wp.int32],
    out_flags: wp.array[wp.int32],
) -> None:
    # 1 for every face whose box, grown by the margin, covers a cell the other mesh marked; for
    # every face near the other mesh's box when a face was ``oversized``.
    t = wp.int32(wp.tid())
    lower, upper, mesh, near = overlap_face_box(pair, t)
    flag = wp.int32(near)
    if near and oversized[0] == 0 and wp.isfinite(lower) and wp.isfinite(upper):
        flag = wp.int32(0)
        grown = wp.vec3(pair.margin, pair.margin, pair.margin)
        low = overlap_cell(pair, lower - grown)
        high = overlap_cell(pair, upper + grown)
        for i in range(low[0], high[0] + 1):
            for j in range(low[1], high[1] + 1):
                row = (i * pair.shape[1] + j) * pair.shape[2]
                for k in range(low[2], high[2] + 1):
                    if cells[1 - mesh, row + k] != wp.uint8(0):
                        flag = wp.int32(1)
    out_flags[t] = flag


@wp.kernel
def compact_flagged_faces(
    faces: wp.array[wp.int32],
    inclusive: wp.array[wp.int32],
    first: wp.int32,
    out_faces: wp.array[wp.int32],
    out_face_index: wp.array[wp.int32],
) -> None:
    # One mesh's faces that ``flag_faces_near_box`` or ``flag_faces_near_cells`` flagged, in index
    # order, and the face each row came from. ``inclusive`` is both meshes' flags scanned in place,
    # this mesh's from ``first``.
    f = wp.int32(wp.tid())
    start, count = scanned_count(inclusive, first + f)
    if count != 0:
        base = wp.int32(0)
        if first > 0:
            base = inclusive[first - 1]
        a, b, c = corner_triple(faces, f)
        write_corner_triple(out_faces, start - base, a, b, c)
        out_face_index[start - base] = f


@wp.kernel
def mark_mapped_faces(
    mask: wp.array[wp.bool], face_index: wp.array[wp.int32], out_mask: wp.array[wp.bool]
) -> None:
    # A mask over ``compact_flagged_faces``' rows, marked on the faces they came from.
    k = wp.int32(wp.tid())
    if mask[k]:
        out_mask[face_index[k]] = True
