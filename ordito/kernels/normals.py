import warp as wp

from ordito.kernels.array import OverloadTable
from ordito.kernels.reduce import GroupSumPass, group_sum_value
from ordito.kernels.scatter import scatter_add_vec3_row
from ordito.kernels.triangles import (
    corner_triple,
    face_area,
    face_corner_angles,
    face_normals_and_area,
    halfedge_corner_angle,
    local_corner,
    triangle_cross,
)

wp.set_module_options({"enable_backward": False})


@wp.func
def max_corner_inverse_edge_length_sq(
    vertices: wp.array[wp.vec3], i0: wp.int32, i1: wp.int32, i2: wp.int32
) -> wp.float32:
    """
    Per-corner MWSELR factor ``1 / (||e1||^2 * ||e2||^2)``.

    **The zero test is against zero and not against a tolerance**, for the same reason
    [`face_normals_and_area`][ordito.kernels.triangles.face_normals_and_area] states at length:
    this denominator scales as ``h^4``, so an absolute floor of ``TOLERANCE_ZERO_CONSTANT``
    (which this used to carry) rejects *every* corner of a small enough mesh and hands back a
    weight of zero for all of them -- so ``vertex_normals(weighting="mwselr")`` returned an
    all-zero table on a cleanly scaled sphere while ``"area"`` and ``"angle"`` returned correct
    unit normals from the same buffers, and the zero-row contract those callers document covers an
    unreferenced vertex or a cancelling fan, not a clean sphere. ``1 / denom`` is well conditioned
    for any positive ``denom``, so the tolerance was never protecting the division; at
    ``denom == 0`` the corner is exactly degenerate and both branches want zero.

    The remaining range is ``float32``'s, not this test's, and the single test covers both ends:
    ``denom`` underflows to zero below a very short edge, which this branch reads as degenerate,
    and overflows to infinity above a very long one, where ``1 / inf`` is the same zero the other
    branch returns. Position storage is ``float32``, so the small end sits below the scale at which
    the corner coordinates carry any digits at all.
    """
    e1 = vertices[i1] - vertices[i0]
    e2 = vertices[i2] - vertices[i0]
    denom = wp.length_sq(e1) * wp.length_sq(e2)
    if denom > wp.float32(0.0):
        return wp.float32(1.0) / denom
    return wp.float32(0.0)


@wp.func
def normalized_narrowed(x: wp.Float, y: wp.Float, z: wp.Float) -> wp.vec3:
    """
    Return the accumulated vector ``(x, y, z)`` unit-normalized and narrowed to ``wp.vec3``.

    The zero vector comes back as the zero vector. The normalization every normal accumulator in
    the module ends with, whether it was scattered into rows or gathered in registers.
    """
    length = wp.sqrt(x * x + y * y + z * z)
    if length > type(x)(0.0):
        x = x / length
        y = y / length
        z = z / length
    return wp.vec3(wp.float32(x), wp.float32(y), wp.float32(z))


@wp.func
def normalized_accumulated_row(sums: wp.array2d[wp.Float], i: wp.int32) -> wp.vec3:
    """
    Row ``i`` of an ``(n, 3)`` normal accumulator, unit-normalized and narrowed to ``wp.vec3``.

    The zero row comes back as the zero vector. Shared by ``normalize_accumulated_rows``.
    """
    return normalized_narrowed(sums[i, 0], sums[i, 1], sums[i, 2])


@wp.func
def gathered_area_weighted_normal(
    positions: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vertex: wp.int32,
) -> wp.vec3:
    """
    Vertex ``vertex``'s area-weighted unit normal, gathered over its incident faces.

    The gather form of ``scatter_area_weighted_normals`` followed by ``normalized_accumulated_row``
    at ``float64``: the same per-face ``normal * area`` widened into a ``float64`` sum and
    normalized, in the vertex-face table's order (so equal to the scatter up to summation order).
    A consumer that reads each vertex's normal once
    (``smoothing.inflate_displace``, ``smoothing.equalize_area_step``) needs no accumulator, zero
    fill or atomic scatter per pass.
    """
    total = wp.vec3d()
    for slot in range(offsets[vertex], offsets[vertex + 1]):
        normal, area = face_normals_and_area(positions, faces, vertex_faces[slot])
        total += wp.vec3d(normal * area)
    return normalized_narrowed(total[0], total[1], total[2])


@wp.func
def halfedge_angle_weighted_term(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], h: wp.int32
) -> tuple[wp.vec3d, wp.float32]:
    # One ring entry of ``gathered_angle_weighted_sums``: the ``float32`` product of face
    # ``h // 3``'s unit normal and its corner angle at the origin of ``h`` (corner ``h % 3``),
    # widened, and that angle. Shared with ``tangent_space.long_ring_frame``, which sums the same
    # terms a hub's ring at a time by the whole block.
    normal, _area = face_normals_and_area(vertices, faces, h // wp.int32(3))
    angle = halfedge_corner_angle(vertices, faces, h)
    return wp.vec3d(normal * angle), angle


@wp.func
def gathered_angle_weighted_normal(
    positions: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vertex: wp.int32,
) -> wp.vec3:
    """
    Vertex ``vertex``'s angle-weighted unit normal, gathered over its incident faces.

    The gather form of ``scatter_angle_weighted_normals`` followed by
    ``normalized_accumulated_row`` at ``float64``, over a vertex-face table as
    ``gathered_area_weighted_normal`` is the area-weighted one: the same ``float32`` product of the
    unit face normal and the corner angle at ``vertex``, widened into a ``float64`` sum in the
    table's order (equal to the scatter up to summation order). A face listing ``vertex`` twice is
    degenerate, so its angles, and both its terms, are zero either way. The 1-ring tensors of
    ``curvature`` read it, sparing the accumulator, its fill, the scatter and the normalization.
    """
    total = wp.vec3d()
    for slot in range(offsets[vertex], offsets[vertex + 1]):
        f = vertex_faces[slot]
        term, _angle = halfedge_angle_weighted_term(
            positions, faces, wp.int32(3) * f + local_corner(faces, f, vertex)
        )
        total += term
    return normalized_narrowed(total[0], total[1], total[2])


@wp.func
def gathered_angle_weighted_sums(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    ring_halfedges: wp.array[wp.int32],
    vertex: wp.int32,
) -> tuple[wp.vec3d, wp.float32]:
    """
    Vertex ``vertex``'s angle-weighted normal sum and its total corner angle, over its ring.

    The gather form of ``scatter_angle_weighted_normals``: the same ``float32`` product of the unit
    face normal and the corner angle at ``vertex`` (corner ``h % 3`` of face ``h // 3``, since a
    halfedge leaves its own corner), widened into a ``float64`` sum in ring order, so
    ``normalized_narrowed`` of it is ``normalized_accumulated_row``'s normal up to summation order.
    The ``float32`` angle total is summed in ring order too, the sum a ring walk over
    ``triangles.halfedge_corner_angle`` forms, bit for bit. ``gathered_area_weighted_normal`` is
    the area-weighted sibling over a vertex-face table.
    """
    total = wp.vec3d()
    angle_total = wp.float32(0.0)
    for slot in range(ring_offsets[vertex], ring_offsets[vertex + 1]):
        term, angle = halfedge_angle_weighted_term(vertices, faces, ring_halfedges[slot])
        total += term
        angle_total += angle
    return total, angle_total


@wp.func
def group_sum_row_normal(sums: GroupSumPass, i: wp.int32) -> wp.vec3:
    # Vertex ``i``'s unit normal from its three exact group sums (``scatter.scatter_add_vec3_row``
    # with the setting on), read as ``reduce.read_group_sum_vector`` reads a vector group: the
    # consumer-fused finish, so no finish launch and no result buffer.
    return normalized_narrowed(
        group_sum_value(sums, i, 3 * i),
        group_sum_value(sums, i, 3 * i + 1),
        group_sum_value(sums, i, 3 * i + 2),
    )


@wp.func
def accumulated_row_normal(
    out_sums: wp.array2d[wp.Float], sums: GroupSumPass, i: wp.int32
) -> wp.vec3:
    # Row ``i``'s unit normal, read where ``scatter.scatter_add_vec3_row`` summed it: the
    # ``(n, 3)`` accumulator with the setting off, the exact group sums with it on. For a kernel
    # that reads the normal as part of its own work; the branch is uniform over a launch.
    if sums.words.shape[0] == 0:
        return normalized_accumulated_row(out_sums, i)
    return group_sum_row_normal(sums, i)


@wp.kernel
def normalize_accumulated_rows(sums: wp.array2d[wp.Float], out_normals: wp.array[wp.vec3]) -> None:
    """
    Unit-normalize each row of an ``(n, 3)`` accumulator into a ``wp.vec3``.

    The tail of ``normals._accumulate_and_normalize``, and the reason its accumulator can be
    ``float64`` while its answer is ``float32``: it narrows and normalizes in one pass, where the
    ``float32`` accumulator it replaced could reach the same answer with a zero-copy
    ``wp.utils.array_cast`` reinterpretation plus a ``wp.map(wp.normalize, ...)``. One launch
    instead of two, so the wider accumulator costs nothing here.

    Generic over the accumulator's precision, and paired with
    ``kernels.scatter.scatter_sum_vec`` / ``scatter_weighted_sum_vec``, which are generic over the
    same thing -- so the pair takes a second precision as a registration row rather than as a
    second copy of either kernel. The three components are carried as scalars rather than assembled
    into a vector because there is no rank-3 vector type to name generically in kernel scope, and
    the length is the same arithmetic either way.

    A zero row -- an unreferenced vertex, or a fan whose contributions cancel -- comes back as the
    zero vector, which is ``wp.normalize``'s own answer for one (its ``kEps`` is 0) and is the
    contract the callers document.
    """
    i = wp.int32(wp.tid())
    out_normals[i] = normalized_accumulated_row(sums, i)


@wp.kernel
def normalize_group_sum_rows(sums: GroupSumPass, out_normals: wp.array[wp.vec3]) -> None:
    # ``normalize_accumulated_rows`` with the setting on, over each vertex's exact group sums. Its
    # own kernel so that the setting-off launch passes no group-sum pass.
    i = wp.int32(wp.tid())
    out_normals[i] = group_sum_row_normal(sums, i)


@wp.func
def add_to_face_corners(
    out_sums: wp.array2d[wp.Float],
    sums: GroupSumPass,
    faces: wp.array[wp.int32],
    f: wp.int32,
    v0: wp.vec3,
    v1: wp.vec3,
    v2: wp.vec3,
) -> None:
    # Accumulate one vector per corner of face ``f`` into the rows of its three vertices, corner 0
    # first -- the order ``kernels.scatter.scatter_sum_vec`` / ``scatter_weighted_sum_vec`` add in,
    # which is what keeps the fused kernels below byte-identical to the scatter they replace on the
    # CPU device, where the atomics serialize.
    i0, i1, i2 = corner_triple(faces, f)
    scatter_add_vec3_row(out_sums, sums, i0, v0)
    scatter_add_vec3_row(out_sums, sums, i1, v1)
    scatter_add_vec3_row(out_sums, sums, i2, v2)


@wp.kernel
def scatter_unit_normals(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    sums: GroupSumPass,
    out_sums: wp.array2d[wp.Float],
) -> None:
    # ``normals.mean_vertex_normals`` of the derived face normals: the unit normal
    # ``face_normals_and_areas`` writes, scattered onto the corners as ``scatter_sum_vec`` adds it,
    # with no ``(n_faces,)`` normal or area table in between. Differs from the area-weighted
    # scatter (``_area_weighted_scatter``) only in not scaling by the area.
    f = wp.int32(wp.tid())
    normal, _area = face_normals_and_area(vertices, faces, f)
    add_to_face_corners(out_sums, sums, faces, f, normal, normal, normal)


def _area_weighted_scatter(normals_supplied: bool, areas_supplied: bool) -> wp.Kernel:
    # ``vertex_normals(weighting="area")``: each face's unit normal scaled by its area, scattered
    # onto the corners. A supplied table is read and a missing one (launched as ``None``) formed in
    # the thread, bit for bit the table ``face_normals_and_areas`` would have written for it, and
    # the product formed here rather than by a ``wp.map(wp.mul)``; with nothing supplied this is
    # ``face_normals_and_areas``, ``wp.map(wp.mul)``, ``scatter_sum_vec`` in one launch and no
    # ``(n_faces,)`` table. The kernels differ only in which quantities they read; ``wp.static``
    # drops the other branch, because a runtime test on an empty table made a kernel the CPU device
    # ran 1.06-1.16x slower (no longer inlined into its per-thread loop), where these run the
    # areas-only case 0.89-0.92x the two launches it replaced.
    def _kernel(
        vertices: wp.array[wp.vec3],
        faces: wp.array[wp.int32],
        face_normals: wp.array[wp.vec3],
        face_areas: wp.array[wp.float32],
        sums: GroupSumPass,
        out_sums: wp.array2d[wp.Float],
    ) -> None:
        f = wp.int32(wp.tid())
        if wp.static(normals_supplied):
            normal = face_normals[f]
            if wp.static(areas_supplied):
                area = face_areas[f]
            else:
                area = face_area(vertices, faces, f)
        else:
            # The derived normal's own area, from the same cross product.
            normal, derived_area = face_normals_and_area(vertices, faces, f)
            if wp.static(areas_supplied):
                area = face_areas[f]
            else:
                area = derived_area
        value = normal * area
        add_to_face_corners(out_sums, sums, faces, f, value, value, value)

    name = f"scatter_area_weighted_normals_{int(normals_supplied)}{int(areas_supplied)}"
    return wp.kernel(_kernel, name=name)


def _angle_weighted_scatter(normals_supplied: bool, angles_supplied: bool) -> wp.Kernel:
    # ``vertex_normals(weighting="angle")``: the unit face normal times each corner's interior
    # angle, a supplied table read and a missing one formed in the thread, as
    # ``_area_weighted_scatter`` is the area weighting's. With nothing supplied this is
    # ``face_normals_and_areas``, ``triangles.angles``, ``scatter_weighted_sum_vec`` in one launch
    # and no per-face table; the corner angles are ``triangles.face_corner_angles``, the ``angles``
    # kernel's own body, so the two cannot drift. With both supplied this is
    # ``scatter.scatter_weighted_sum_vec`` over them, product for product.
    def _kernel(
        vertices: wp.array[wp.vec3],
        faces: wp.array[wp.int32],
        face_normals: wp.array[wp.vec3],
        face_angles: wp.array2d[wp.float32],
        sums: GroupSumPass,
        out_sums: wp.array2d[wp.Float],
    ) -> None:
        f = wp.int32(wp.tid())
        if wp.static(normals_supplied):
            normal = face_normals[f]
        else:
            normal, _area = face_normals_and_area(vertices, faces, f)
        if wp.static(angles_supplied):
            a0 = face_angles[f, 0]
            a1 = face_angles[f, 1]
            a2 = face_angles[f, 2]
        else:
            a0, a1, a2 = face_corner_angles(vertices, faces, f)
        add_to_face_corners(out_sums, sums, faces, f, normal * a0, normal * a1, normal * a2)

    name = f"scatter_angle_weighted_normals_{int(normals_supplied)}{int(angles_supplied)}"
    return wp.kernel(_kernel, name=name)


def _max_weighted_scatter(normals_supplied: bool) -> wp.Kernel:
    # ``vertex_normals(weighting="mwselr")``. With nothing supplied the raw cross product is the
    # normal, so no scale is needed and neither a normal nor a weight table is written; with
    # caller-supplied unit normals (``face_normals``, else launched as ``None``) the normal comes
    # from the table and the cross-product magnitude is restored as the scale. The two differ only
    # in that, a ``wp.static`` choice.
    def _kernel(
        vertices: wp.array[wp.vec3],
        faces: wp.array[wp.int32],
        face_normals: wp.array[wp.vec3],
        sums: GroupSumPass,
        out_sums: wp.array2d[wp.Float],
    ) -> None:
        f = wp.int32(wp.tid())
        if wp.static(normals_supplied):
            normal = face_normals[f]
            scale = wp.length(triangle_cross(vertices, faces, f))
        else:
            normal = triangle_cross(vertices, faces, f)
            scale = wp.float32(1.0)
        # The face normal times the MWSELR corner weight times ``scale``, added corner 0 first. The
        # scale is the face's cross product magnitude when the normal is *unit* (the sine the
        # weight divides out is then not already in the normal) and 1 when the normal is the raw
        # cross. Forming ``scale * weight`` in float32 before the product is what the
        # ``(n_faces, 3)`` weight table this replaced stored, so the sum is byte-identical to
        # ``scatter_weighted_sum_vec`` over that table.
        a, b, c = corner_triple(faces, f)
        w0 = scale * max_corner_inverse_edge_length_sq(vertices, a, b, c)
        w1 = scale * max_corner_inverse_edge_length_sq(vertices, b, c, a)
        w2 = scale * max_corner_inverse_edge_length_sq(vertices, c, a, b)
        add_to_face_corners(out_sums, sums, faces, f, normal * w0, normal * w1, normal * w2)

    return wp.kernel(_kernel, name=f"scatter_max_weighted_normals_{int(normals_supplied)}")


# The accumulator precision ``normals._accumulate_and_normalize`` allocates, and the only one
# registered: float64, so that the order the scatter's atomics pick cannot reach the answer
# (``kernels.scatter.atomic_add_vec3`` carries the measurement). Mirrors
# ``kernels/scatter._VECTOR_ACCUMULATOR_DTYPES``, which must list the same set -- the two kernels
# are launched back to back on one buffer.
_ACCUMULATOR_DTYPES = (wp.float64,)

NORMALIZE_ACCUMULATED_ROWS: OverloadTable
SCATTER_UNIT_NORMALS: OverloadTable
# Keyed by ``(normals supplied, weights supplied)``; ``(False, False)`` derives both.
SCATTER_AREA_WEIGHTED_NORMALS: dict[tuple[bool, bool], OverloadTable]
SCATTER_ANGLE_WEIGHTED_NORMALS: dict[tuple[bool, bool], OverloadTable]
# Keyed by whether unit normals are supplied.
SCATTER_MAX_WEIGHTED_NORMALS: dict[bool, OverloadTable]


def _register_overloads() -> None:
    """Instantiate every concrete overload of this module's generic kernels."""
    global NORMALIZE_ACCUMULATED_ROWS, SCATTER_UNIT_NORMALS
    global SCATTER_AREA_WEIGHTED_NORMALS, SCATTER_ANGLE_WEIGHTED_NORMALS
    global SCATTER_MAX_WEIGHTED_NORMALS
    NORMALIZE_ACCUMULATED_ROWS = OverloadTable(
        normalize_accumulated_rows,
        {d: [wp.array2d[d], wp.array[wp.vec3]] for d in _ACCUMULATOR_DTYPES},
    )
    geometry = [wp.array[wp.vec3], wp.array[wp.int32]]
    SCATTER_UNIT_NORMALS = OverloadTable(
        scatter_unit_normals,
        {d: [*geometry, GroupSumPass, wp.array2d[d]] for d in _ACCUMULATOR_DTYPES},
    )
    SCATTER_MAX_WEIGHTED_NORMALS = {
        supplied: OverloadTable(
            _max_weighted_scatter(supplied),
            {
                d: [*geometry, wp.array[wp.vec3], GroupSumPass, wp.array2d[d]]
                for d in _ACCUMULATOR_DTYPES
            },
        )
        for supplied in (False, True)
    }
    keys = ((False, False), (True, False), (False, True), (True, True))
    SCATTER_AREA_WEIGHTED_NORMALS = {
        key: OverloadTable(
            _area_weighted_scatter(*key),
            {
                d: [*geometry, wp.array[wp.vec3], wp.array[wp.float32], GroupSumPass, wp.array2d[d]]
                for d in _ACCUMULATOR_DTYPES
            },
        )
        for key in keys
    }
    SCATTER_ANGLE_WEIGHTED_NORMALS = {
        key: OverloadTable(
            _angle_weighted_scatter(*key),
            {
                d: [
                    *geometry,
                    wp.array[wp.vec3],
                    wp.array2d[wp.float32],
                    GroupSumPass,
                    wp.array2d[d],
                ]
                for d in _ACCUMULATOR_DTYPES
            },
        )
        for key in keys
    }


_register_overloads()
