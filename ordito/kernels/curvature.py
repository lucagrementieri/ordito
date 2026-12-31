import warp as wp

from ordito.constants import TOLERANCE_MERGE_CONSTANT, TOLERANCE_ZERO_CONSTANT
from ordito.kernels.adjacency import unshared_projection, unshared_vertex
from ordito.kernels.algorithms.bfs import ball_row_bounds
from ordito.kernels.algorithms.portable_trigonometry import cos_polynomial, sin_polynomial
from ordito.kernels.array import (
    declare_block_dims,
    declare_map_signatures,
    map_probe,
    splitmix64_finalize,
)
from ordito.kernels.halfedge import halfedge_destination, halfedge_prev, vertex_face_halfedge_mate
from ordito.kernels.linalg import mat55d, solve_by_pivots_5, solve_by_reflections_5, vec5d
from ordito.kernels.neighbors import (
    WARP_BALL_BLOCK_DIM,
    WARP_BALL_POINTS,
    ball_cell_box,
    ball_cell_probe,
    ball_sub_box,
    ball_sub_box_index,
    in_ball,
    shared_ball_point,
    shared_ball_values,
    warp_ball_box,
    warp_ball_fill,
    warp_ball_item,
)
from ordito.kernels.normals import gathered_angle_weighted_normal
from ordito.kernels.predicates import (
    add_carried_product,
    add_carried_products,
    add_carried_vectors,
    add_scaled_carried,
    add_scaled_carrieds,
    angle_defect,
    any_perpendicular,
    carried,
    carried_angle,
    carried_cross,
    carried_decay,
    carried_difference,
    carried_dot,
    carried_high,
    carried_product,
    carried_quotient,
    carried_reciprocal_root,
    carried_scaled,
    carried_sum,
    carried_vector,
    exact_product,
    power_of_two_below,
    product_sum_value,
    product_sum_values,
    reference_tangent,
    segment_aabb,
    symmetric_eigen,
)
from ordito.kernels.reduce import sync_block
from ordito.kernels.scatter import peer_summed_add_corner_triple
from ordito.kernels.triangles import (
    face_corner_angles,
    face_normals_and_area,
    face_vertices_vec3d,
    local_corner,
    ordered_normal_angle,
)

wp.set_module_options({"enable_backward": False})

# A radius more than ``2**12`` times the first neighbour's distance (here squared) sends a quadric
# fit to ``ill_conditioned_quadric_fit``.
LARGEST_FIT_SPREAD = wp.float32(16777216.0)

# ---------------------------------------------------------------------------
# principal_curvature helpers
# ---------------------------------------------------------------------------


@wp.func
def _eigvec_2x2(
    m00: wp.float32, m01: wp.float32, m10: wp.float32, m11: wp.float32, lam: wp.float32
) -> wp.vec2:
    """
    Return the unit eigenvector of a 2x2 matrix for the eigenvalue ``lam``.

    The matrix is ``[[m00, m01], [m10, m11]]`` and the result is expressed in the (t1, t2)
    tangent-frame basis. ``m - lam*I`` is singular, so its two rows are proportional and each
    gives the eigenvector as its own perpendicular: row 0 gives ``[m01, lam - m00]`` and row 1
    gives ``[lam - m11, m10]``. Both forms are valid for any 2x2 (symmetric or the non-symmetric
    Weingarten map), but either row can vanish on its own, so the longer of the two is taken.

    Picking by *length* rather than against an absolute threshold is what makes a diagonal matrix
    come out right. There, ``m01 = 0`` and the eigenvalue equals one of the diagonal entries, so
    for that eigenvalue row 0 is the zero row up to rounding -- a few ULP of ``m00``, far above any
    fixed epsilon -- and normalizing it returns an arbitrarily-signed ``(0, +-1)`` instead of the
    correct ``(1, 0)``. Reading row 1 instead recovers it.

    ``(1, 0)`` is returned when both rows vanish, i.e. ``m == lam*I`` (an umbilic point, where
    every direction is a principal direction and there is nothing to find). That test is taken
    *relative* to the matrix's own magnitude, because these entries are curvatures and so scale as
    one over the mesh's: an absolute epsilon would call a large mesh's whole shape operator
    umbilic. Which arbitrary direction comes back does not matter, because the caller derives the
    second principal direction from this one rather than solving for it again.
    """
    row0 = wp.vec2(m01, lam - m00)
    row1 = wp.vec2(lam - m11, m10)
    v = wp.where(wp.length_sq(row0) >= wp.length_sq(row1), row0, row1)
    magnitude = wp.max(wp.abs(m00) + wp.abs(m01), wp.abs(m10) + wp.abs(m11))
    floor = TOLERANCE_ZERO_CONSTANT * magnitude
    if wp.length_sq(v) <= floor * floor:
        return wp.vec2(1.0, 0.0)
    return wp.normalize(v)


# ---------------------------------------------------------------------------
# principal curvature kernel
# ---------------------------------------------------------------------------


@wp.func
def ill_conditioned_quadric_fit(
    vertices: wp.array[wp.vec3],
    vertex_normals: wp.array[wp.vec3],
    neighbor_indices: wp.array[wp.int32],
    start: wp.int32,
    end: wp.int32,
    i: wp.int32,
    filtered: wp.bool,
    normal: wp.vec3,
    t1: wp.vec3,
    t2: wp.vec3,
    inv_radius: wp.float64,
) -> tuple[vec5d, wp.bool]:
    # ``quadric_fit`` where the system is close to singular, or is (every neighbour on two lines
    # through the point, say): its sums in ``float64``, and ``linalg.solve_normal_equations``'
    # Householder reduction and singularity test. It is applied to the matrix and the right-hand
    # side in place, as an explicit ``Q`` nearly doubled the registers of the whole kernel.
    ata = mat55d()
    atb = vec5d()
    vertex = vertices[i]
    for k in range(start, end):
        j = neighbor_indices[k]
        if j < 0 or j == i:
            continue
        if filtered and wp.dot(vertex_normals[j], normal) <= wp.float32(0.0):
            continue
        diff = vertices[j] - vertex
        u = wp.float64(wp.dot(diff, t1)) * inv_radius
        v_c = wp.float64(wp.dot(diff, t2)) * inv_radius
        w = wp.float64(wp.dot(diff, normal)) * inv_radius
        r = vec5d(u * u, u * v_c, v_c * v_c, u, v_c)
        ata += wp.outer(r, r)
        atb += r * w
    solution, ok = solve_by_reflections_5(ata, atb)
    return solution, ok


@wp.func
def quadric_fit(
    vertices: wp.array[wp.vec3],
    vertex_normals: wp.array[wp.vec3],
    neighbor_indices: wp.array[wp.int32],
    start: wp.int32,
    end: wp.int32,
    i: wp.int32,
    normal: wp.vec3,
    t1: wp.vec3,
    t2: wp.vec3,
) -> tuple[vec5d, wp.float64, wp.bool]:
    # The least-squares quadric ``w = a u^2 + b u v + c v^2 + d u + e v`` over a neighbourhood, in
    # the frame ``(t1, t2, normal)`` of its point ``i``: its coefficients in units of the
    # neighbourhood's radius, one over that radius, and whether there is a fit.
    #
    # The units are not a tolerance choice, they are what makes the fit scale-free: the design row
    # is ``[u^2, u v, v^2, u, v]``, so at mesh scale ``h`` the normal matrix's diagonal spans
    # ``h^8`` to ``h^2`` and the singularity test -- absolute, and necessarily so, since it cannot
    # see the caller's units -- starts rejecting well-conditioned fits outright. Without them a
    # small enough mesh returns zero curvature everywhere, silently.
    #
    # The normal equations' entries are the moments ``t_ab = sum u^a v^b`` and
    # ``h_ab = sum w u^a v^b``, each summed once, as ``predicates``' carried numbers: summing the
    # matrix in ``float64`` and reducing it with an explicit ``Q`` was three quarters of the CUDA
    # kernel. One sweep takes the count, the radius and the sums, in units of a power of two near
    # the first neighbour's distance, which is exact; the rest of the division by the radius is
    # taken on the sums. A first neighbour far nearer than the farthest would leave ``float32``'s
    # range by the fourth power, and goes to ``ill_conditioned_quadric_fit``.
    #
    # A neighbour whose normal turns away is left out, as in libigl's ``applyProjOnPlane``, but
    # only if that leaves six entries, the point included (its normal always passes): otherwise the
    # sums start again with them all. The neighbour's normal is not normalized, as only the sign of
    # the product is read.
    vertex = vertices[i]
    present = wp.int32(0)
    farthest = wp.float32(0.0)
    inv_unit = wp.float32(0.0)
    filtered = wp.bool(True)
    while True:
        present = wp.int32(0)
        n_valid = wp.int32(0)
        t40 = wp.float64(0.0)
        t31 = wp.float64(0.0)
        t22 = wp.float64(0.0)
        t13 = wp.float64(0.0)
        t04 = wp.float64(0.0)
        t30 = wp.float64(0.0)
        t21 = wp.float64(0.0)
        t12 = wp.float64(0.0)
        t03 = wp.float64(0.0)
        t20 = wp.float64(0.0)
        t11 = wp.float64(0.0)
        t02 = wp.float64(0.0)
        h20 = wp.float64(0.0)
        h11 = wp.float64(0.0)
        h02 = wp.float64(0.0)
        h10 = wp.float64(0.0)
        h01 = wp.float64(0.0)
        for k in range(start, end):
            j = neighbor_indices[k]
            if j < 0:
                continue
            present += 1
            if j == i:
                n_valid += 1  # the point's own normal always passes
                continue
            diff = vertices[j] - vertex
            reach = wp.dot(diff, diff)
            farthest = wp.max(farthest, reach)
            if inv_unit == wp.float32(0.0) and reach > wp.float32(0.0):
                inv_unit = wp.float32(1.0) / power_of_two_below(wp.sqrt(reach))
            if not filtered or wp.dot(vertex_normals[j], normal) > wp.float32(0.0):
                n_valid += 1
                u = wp.dot(diff, t1) * inv_unit
                v_c = wp.dot(diff, t2) * inv_unit
                w = wp.dot(diff, normal) * inv_unit
                uu = exact_product(u, u)
                uv = exact_product(u, v_c)
                vv = exact_product(v_c, v_c)
                t40 = add_carried_product(t40, uu, uu)
                t31 = add_carried_product(t31, uu, uv)
                t22 = add_carried_product(t22, uu, vv)
                t13 = add_carried_product(t13, uv, vv)
                t04 = add_carried_product(t04, vv, vv)
                t30 = add_scaled_carried(t30, uu, u)
                t21 = add_scaled_carried(t21, uu, v_c)
                t12 = add_scaled_carried(t12, vv, u)
                t03 = add_scaled_carried(t03, vv, v_c)
                t20 = carried_sum(t20, uu)
                t11 = carried_sum(t11, uv)
                t02 = carried_sum(t02, vv)
                h20 = add_scaled_carried(h20, uu, w)
                h11 = add_scaled_carried(h11, uv, w)
                h02 = add_scaled_carried(h02, vv, w)
                h10 = carried_sum(h10, exact_product(u, w))
                h01 = carried_sum(h01, exact_product(v_c, w))
        if not filtered or n_valid >= 6 or n_valid == present:
            break
        filtered = False
    # The neighbourhood includes the point itself, so a determined five-parameter fit needs six
    # entries. Every neighbour coinciding with the point leaves no frame and a singular system.
    if present < 6 or farthest <= wp.float32(0.0):
        return vec5d(), wp.float64(0.0), False
    inv_radius = wp.float64(1.0) / wp.float64(wp.sqrt(farthest))
    ratio = inv_radius / wp.float64(inv_unit)
    square = ratio * ratio
    cube = square * ratio
    fourth = square * square
    t40 = product_sum_value(t40) * fourth
    t31 = product_sum_value(t31) * fourth
    t22 = product_sum_value(t22) * fourth
    t13 = product_sum_value(t13) * fourth
    t04 = product_sum_value(t04) * fourth
    t30 = product_sum_value(t30) * cube
    t21 = product_sum_value(t21) * cube
    t12 = product_sum_value(t12) * cube
    t03 = product_sum_value(t03) * cube
    t20 = product_sum_value(t20) * square
    t11 = product_sum_value(t11) * square
    t02 = product_sum_value(t02) * square
    # fmt: off
    ata = mat55d(
        t40, t31, t22, t30, t21,
        t31, t22, t13, t21, t12,
        t22, t13, t04, t12, t03,
        t30, t21, t12, t20, t11,
        t21, t12, t03, t11, t02,
    )
    # fmt: on
    x = vec5d(
        product_sum_value(h20) * cube,
        product_sum_value(h11) * cube,
        product_sum_value(h02) * cube,
        product_sum_value(h10) * square,
        product_sum_value(h01) * square,
    )
    x, ok = solve_by_pivots_5(ata, x)
    if not ok or farthest * inv_unit * inv_unit > LARGEST_FIT_SPREAD:
        solution, ok = ill_conditioned_quadric_fit(
            vertices,
            vertex_normals,
            neighbor_indices,
            start,
            end,
            i,
            filtered,
            normal,
            t1,
            t2,
            inv_radius,
        )
        return solution, inv_radius, ok
    return x, inv_radius, True


@wp.func
def monge_principal_curvature(
    vertices: wp.array[wp.vec3],
    vertex_normals: wp.array[wp.vec3],
    neighbor_indices: wp.array[wp.int32],
    start: wp.int32,
    end: wp.int32,
    i: wp.int32,
    reference: wp.int32,
    frame_independent: wp.bool,
) -> tuple[wp.vec3, wp.vec3, wp.float32, wp.float32]:
    """
    ``(PD1, PD2, PV1, PV2)`` of point ``i``, a quadric fitted over ``neighbor_indices[start:end]``.

    The fit of ``igl::principal_curvature``: a Monge patch through the point in the tangent frame
    of its normal, the first axis toward point ``reference`` (any perpendicular when that projects
    to nothing, ``reference == i`` included). Entries equal to ``i`` are the point itself and
    negative entries are padding; neither enters the fit. A declined fit -- too few neighbours, a
    neighbourhood of coincident points, or a singular normal matrix -- returns all zeros, one
    answer for every exit, because a caller reads a zero ``PV1`` as "no fit here".
    """
    zero = wp.vec3()
    vertex = vertices[i]
    normal = wp.normalize(vertex_normals[i])
    if normal == zero:
        # An unreferenced vertex, say. Its frame has no second axis, so its system is singular.
        return zero, zero, wp.float32(0.0), wp.float32(0.0)

    # Build the tangent frame from the reference neighbour (the lowest-indexed mesh-adjacency
    # neighbor on a mesh, matching libigl's computeReferenceFrame, adjacency_list[i][0]). When
    # frame_independent is False, libigl extracts curvature from a *symmetrized* shape operator
    # whose eigenvalues depend on the chosen frame, so the principal values only agree with
    # igl::principal_curvature when this exact reference direction is used. When frame_independent
    # is True the eigenvalues are surface invariants, so the exact frame is irrelevant (any
    # orthonormal tangent basis yields the same result).
    #
    # The reference direction is the neighbour projected into the tangent plane, falling back to an
    # arbitrary perpendicular when that projection vanishes (the neighbour sits on the normal line
    # through the vertex). The ``normalize`` of ``t2`` is *not* redundant, though the arithmetic
    # says it is: ``normal`` is unit and ``t1`` is orthogonal to it, so the cross product is unit in
    # exact arithmetic and 1 +- an ULP or so in float32. Dropping it was measured and reverted --
    # that residual is enough to flip which of two nearly equal principal curvatures is the larger,
    # which moves ``PV1`` visibly at exactly the vertices where the pair is close. With it, the
    # whole family is bit-identical on the CPU device across every fixture, both
    # ``frame_independent`` modes and both fit radii.
    t1, _reference_length = reference_tangent(
        vertices[reference] - vertex, normal, TOLERANCE_ZERO_CONSTANT
    )
    t2 = wp.normalize(wp.cross(normal, t1))

    solution, inv_radius, ok = quadric_fit(
        vertices, vertex_normals, neighbor_indices, start, end, i, normal, t1, t2
    )
    if not ok:
        return zero, zero, wp.float32(0.0), wp.float32(0.0)

    # Cast the float64 solution back to float32 for the rest of the kernel, undoing the ring-radius
    # scaling as it goes. With ``u' = u / R`` and ``w' = w / R``, matching ``w = a u^2 + ... + e v``
    # against ``w' = a' u'^2 + ... + e' v'`` gives the quadratic coefficients a factor ``1 / R`` and
    # leaves the linear ones alone -- so the Monge form below is in the caller's own units.
    a = wp.float32(solution[0] * inv_radius)
    b = wp.float32(solution[1] * inv_radius)
    c = wp.float32(solution[2] * inv_radius)
    d = wp.float32(solution[3])
    e = wp.float32(solution[4])

    # First fundamental form coefficients. Its determinant needs no degeneracy guard: it expands
    # to (1 + d*d)(1 + e*e) - (d*e)^2 = 1 + d*d + e*e, which is >= 1 for every finite fit, so the
    # shape operator below can divide by it unconditionally.
    E_ff = wp.float32(1.0) + d * d  # noqa: N806
    F_ff = d * e  # noqa: N806
    G_ff = wp.float32(1.0) + e * e  # noqa: N806

    # Normal z-component in local frame
    nz = wp.float32(1.0) / wp.sqrt(d * d + e * e + wp.float32(1.0))

    # Second fundamental form
    L_ff = wp.float32(2.0) * a * nz  # noqa: N806
    M_ff = b * nz  # noqa: N806
    N_ff = wp.float32(2.0) * c * nz  # noqa: N806

    # The shape operator (Weingarten map) as a 2x2 matrix whose (real) eigenvalues are the
    # principal curvatures. The two formulations share ``m00``, ``m10`` and ``m11`` and differ only
    # in the upper-right entry:
    #
    #     m = [[L*G - M*F,  m01      ],
    #          [M*E - L*F,  N*E - M*F]] / (E*G - F*F)
    #
    # * ``frame_independent=True`` (textbook): ``m01 = (M*G - N*F) / (E*G - F*F)`` -- the true
    #   generalized eigenvalue problem ``II*v = lam*I*v``. The eigenvalues are surface invariants
    #   and do not depend on the chosen tangent frame.
    # * ``frame_independent=False``: ``m01 = M*E - L*F`` (reuses the lower-left term), reproducing
    #   ``igl::principal_curvature``'s ``finalEigenStuff`` verbatim. libigl forces this symmetry,
    #   which keeps the trace (mean curvature) exact but alters the determinant (eigenvalue spread)
    #   and makes the result depend on the reference frame.
    inv_denom = wp.float32(1.0) / (E_ff * G_ff - F_ff * F_ff)
    m00 = (L_ff * G_ff - M_ff * F_ff) * inv_denom
    m10 = (M_ff * E_ff - L_ff * F_ff) * inv_denom
    m11 = (N_ff * E_ff - M_ff * F_ff) * inv_denom
    if frame_independent:
        m01 = (M_ff * G_ff - N_ff * F_ff) * inv_denom
    else:
        m01 = m10

    # Eigenvalues of [[m00, m01], [m10, m11]] (ascending). The discriminant argument is
    # mathematically >= 0 for the Weingarten map; wp.max guards numerical dips near umbilics.
    half_trace = (m00 + m11) * wp.float32(0.5)
    half_diff = (m00 - m11) * wp.float32(0.5)
    disc = wp.sqrt(wp.max(half_diff * half_diff + m01 * m10, wp.float32(0.0)))
    lam0 = half_trace - disc
    lam1 = half_trace + disc
    # ``lam0``'s unit eigenvector in the (t1, t2) basis. Only the first eigenvector is solved for,
    # deliberately: see the quarter turn below.
    ev0 = _eigvec_2x2(m00, m01, m10, m11, lam0)

    # Negate: the Monge patch height function curves downward for convex surfaces,
    # giving negative eigenvalues; convention is positive curvature for convex.
    k0 = -lam0
    k1 = -lam1

    # Reconstruct the global direction from the local eigenvector, and take the second as its
    # quarter turn in the tangent plane. (t1, t2, normal) is orthonormal, so the cross product is
    # already unit; it is also what guarantees the pair is a *frame* rather than two independently
    # solved vectors that can coincide. Principal directions are orthogonal -- the shape operator
    # is self-adjoint with respect to the first fundamental form -- but solving for the second
    # separately sees the same numerically degenerate matrix at an umbilic point and can land on
    # the *same* direction: on a sphere, umbilic everywhere, that returns exactly parallel
    # principal directions at a handful of vertices. The non-symmetric ``frame_independent=True``
    # matrix is worse, its eigenvectors orthogonal under the first fundamental form rather than in
    # the frame's own coordinates: on a torus it puts half the pairs visibly off perpendicular at
    # eigenvalue gaps where nothing is degenerate at all.
    dir0 = wp.normalize(t1 * ev0[0] + t2 * ev0[1])
    dir1 = wp.cross(normal, dir0)

    # Assign so that PV1 >= PV2
    if k0 >= k1:
        return dir0, dir1, k0, k1
    return dir1, dir0, k1, k0


# The two kernels below differ only in where a point's neighbourhood lies: a geodesic ball in
# either of ``ball_row_bounds``' layouts on a mesh, a fixed-width ``-1``-padded row on a cloud.


@wp.kernel
def fit_principal_curvature(
    vertices: wp.array[wp.vec3],
    vertex_normals: wp.array[wp.vec3],
    neighbor_indices: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    row_stride: wp.int32,
    chunk_start: wp.int32,
    reference_neighbors: wp.array[wp.int32],
    frame_independent: wp.bool,
    out_pd1: wp.array[wp.vec3],
    out_pd2: wp.array[wp.vec3],
    out_pv1: wp.array[wp.float32],
    out_pv2: wp.array[wp.float32],
) -> None:
    """
    Fit a quadric surface in a local tangent frame per vertex.

    Extract principal curvature directions and magnitudes. Matches igl::principal_curvature.
    """
    # The neighborhoods arrive in either of ``ball_row_bounds``' layouts; thread ``t`` fits vertex
    # ``chunk_start + t``.
    t = wp.int32(wp.tid())
    i = chunk_start + t
    start, end = ball_row_bounds(offsets, row_stride, i, t)
    pd1, pd2, pv1, pv2 = monge_principal_curvature(
        vertices,
        vertex_normals,
        neighbor_indices,
        start,
        end,
        i,
        reference_neighbors[i],
        frame_independent,
    )
    out_pd1[i] = pd1
    out_pd2[i] = pd2
    out_pv1[i] = pv1
    out_pv2[i] = pv2


@wp.kernel
def fit_point_principal_curvature(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    neighbor_indices: wp.array[wp.int32],
    row_stride: wp.int32,
    out_pd1: wp.array[wp.vec3],
    out_pd2: wp.array[wp.vec3],
    out_pv1: wp.array[wp.float32],
    out_pv2: wp.array[wp.float32],
) -> None:
    # One point a thread over its ``row_stride``-wide row of the flattened neighbour table. A
    # cloud has no adjacency to pick a reference neighbour from, so the frame takes the point
    # itself, i.e. any perpendicular: the fit is always the frame-independent one.
    i = wp.int32(wp.tid())
    start = i * row_stride
    pd1, pd2, pv1, pv2 = monge_principal_curvature(
        points, normals, neighbor_indices, start, start + row_stride, i, i, True
    )
    out_pd1[i] = pd1
    out_pd2[i] = pd2
    out_pv1[i] = pv1
    out_pv2[i] = pv2


# The 1-ring estimators below load a face's corners in ``float64``
# (``triangles.face_vertices_vec3d``): their cotangents and dihedrals lose every digit of a needle
# in ``float32``. Declined (2026-11-06): the Meyer table and walk in ``float32`` ran 0.35x on
# sphere_small and 0.08x on dragon, but moved 48 % of dragon's values (20 % of saddle_small's) by
# more than 1e-3 of the median curvature, up to 3.5e5 times it; even the median error, 5e-4, is
# far above ``float32`` rounding, since the mean curvature cancels large Laplacian terms. A
# ``float32`` filter ahead of the ``float64`` form would therefore pass almost nothing.


@wp.func
def corner_at(p0: wp.vec3d, p1: wp.vec3d, p2: wp.vec3d, i: wp.int32) -> wp.vec3d:
    # Corner ``i`` (taken mod 3) of a face's three positions, for a walk that rotates the corners.
    j = i % 3
    if j == 0:
        return p0
    if j == 1:
        return p1
    return p2


@wp.func
def unsigned_angle_d(u: wp.vec3d, w: wp.vec3d) -> wp.float64:
    # ``vcg::Angle`` / ``vtkMath::AngleBetweenVectors`` as the 1-ring estimators read it: the
    # clamped arccosine of the normalized dot product, and ``1`` where an edge has no length (vcg
    # returns ``-1`` there and every caller takes its absolute value).
    w2 = wp.length(u) * wp.length(w)
    if w2 == wp.float64(0.0):
        return wp.float64(1.0)
    return wp.acos(wp.clamp(wp.dot(u, w) / w2, wp.float64(-1.0), wp.float64(1.0)))


@wp.func
def extreme_curvatures(mean: wp.float64, gaussian: wp.float64) -> tuple[wp.float64, wp.float64]:
    # The principal curvatures a mean and a Gaussian curvature imply, ``H +- sqrt(H^2 - K)``, and
    # ``H`` twice where ``H^2 < K`` (no real pair): VTK's rule and Meyer et al.'s clamp alike.
    spread = mean * mean - gaussian
    first = mean
    second = mean
    if spread >= wp.float64(0.0):
        first = mean + wp.sqrt(spread)
        second = mean - wp.sqrt(spread)
    return first, second


@wp.func
def write_directionless_principal_curvature(
    v: wp.int32,
    first: wp.float64,
    second: wp.float64,
    out_pd1: wp.array[wp.vec3],
    out_pd2: wp.array[wp.vec3],
    out_pv1: wp.array[wp.float32],
    out_pv2: wp.array[wp.float32],
) -> None:
    # The answer of a 1-ring method that forms no directions (VTK's, Meyer et al.'s): its extreme
    # curvatures rounded once, and zero ``PD1`` and ``PD2``.
    out_pd1[v] = wp.vec3()
    out_pd2[v] = wp.vec3()
    out_pv1[v] = wp.float32(first)
    out_pv2[v] = wp.float32(second)


@wp.func
def carried_offset(p: wp.vec3, origin: wp.vec3, scale: wp.float32) -> wp.vec3d:
    # ``(p - origin) * scale``, ``scale`` a power of two.
    return wp.vec3d(
        carried_scaled(carried_difference(p[0], origin[0]), scale),
        carried_scaled(carried_difference(p[1], origin[1]), scale),
        carried_scaled(carried_difference(p[2], origin[2]), scale),
    )


@wp.func
def carried_corner(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], f: wp.int32, k: wp.int32
) -> tuple[wp.float32, wp.vec3d, wp.vec3d, wp.vec3d]:
    # Face ``f`` seen from its corner ``k``, in ``predicates``' carried form: a power of two its
    # lengths are divided by (zero for a face that is a point), the edges to the next and to the
    # previous corner, and their cross product.
    here = vertices[faces[3 * f + k]]
    ahead = vertices[faces[3 * f + (k + 1) % 3]]
    behind = vertices[faces[3 * f + (k + 2) % 3]]
    unit = power_of_two_below(wp.max(wp.max(wp.abs(ahead - here)), wp.max(wp.abs(behind - here))))
    inverse = wp.where(unit > wp.float32(0.0), wp.float32(1.0) / unit, wp.float32(0.0))
    to_next = carried_offset(ahead, here, inverse)
    to_prev = carried_offset(behind, here, inverse)
    cross = carried_cross(to_next, to_prev)
    return unit, to_next, to_prev, cross


@wp.func
def carried_turn(
    turn: wp.vec2d, turns: wp.int32, c: wp.float64, s: wp.float64
) -> tuple[wp.vec2d, wp.int32]:
    # The direction ``turn`` of a sum of angles, and its count of whole turns, turned on by the
    # angle in ``[0, pi]`` of ``(c, s)``, of any length: the product of the two as complex numbers,
    # kept near unit length, which a ring of factors would leave. A turn of at most ``pi`` completes
    # one where it leads from the lower half plane to the upper.
    x = carried_sum(carried_product(turn[0], c), carried_scaled(carried_product(turn[1], s), -1.0))
    y = carried_sum(carried_product(turn[1], c), carried_product(turn[0], s))
    shrink = wp.float32(1.0) / power_of_two_below(
        wp.max(wp.abs(carried_high(x)), wp.abs(carried_high(y)))
    )
    lower = carried_high(turn[1]) < wp.float32(0.0) or (
        carried_high(turn[1]) == wp.float32(0.0) and carried_high(turn[0]) < wp.float32(0.0)
    )
    upper = carried_high(y) > wp.float32(0.0) or (
        carried_high(y) == wp.float32(0.0) and carried_high(x) > wp.float32(0.0)
    )
    return (
        wp.vec2d(carried_scaled(x, shrink), carried_scaled(y, shrink)),
        turns + wp.int32(lower and upper),
    )


@wp.func
def turned_defect(turn: wp.vec2d, turns: wp.int32) -> wp.float64:
    # A full turn less the angles ``carried_turn`` summed from ``(1, 0)``, as a ``float64``.
    angle = product_sum_value(carried_angle(turn[1], turn[0]))
    whole = turns + wp.where(angle < wp.float64(0.0), 1, 0)
    return wp.float64(2.0) * wp.float64(wp.pi) * wp.float64(1 - whole) - angle


# The cotangent (``2**26.5``) from which vcg's arccosine rounds an angle to exactly zero.
ZERO_ANGLE_COTANGENT = wp.float32(94906264.0)
# The cosine to the vertex normal within which the Laplacian's projection on it is rounding.
LEAST_PROJECTION = wp.float32(1e-11)


@wp.func
def meyer_corner(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], f: wp.int32, k: wp.int32
) -> tuple[wp.float32, wp.vec3d, wp.vec3d, wp.vec3d, wp.float64, wp.vec3d, wp.bool]:
    # ``carried_corner`` with the cross product's length, the cotangents of the corner's own angle,
    # the next one's and the previous one's, and whether the face is degenerate, an angle of zero as
    # vcg rounds it. The cotangents are dot products over the shared double area, so no angle is
    # formed; a face of no area reads degenerate, its cotangents zero (``meyer_rare_terms``).
    unit, to_next, to_prev, cross = carried_corner(vertices, faces, f, k)
    squared = carried_dot(cross, cross)
    double_area = wp.float64(0.0)
    cotangents = wp.vec3d()
    degenerate = wp.bool(True)
    if carried_high(squared) > wp.float32(0.0):
        scale = carried_reciprocal_root(squared)
        double_area = carried_product(squared, scale)
        along = carried_dot(to_next, to_prev)
        less = carried_scaled(along, -1.0)
        cotangents = wp.vec3d(
            carried_product(scale, along),
            carried_product(scale, carried_sum(carried_dot(to_next, to_next), less)),
            carried_product(scale, carried_sum(carried_dot(to_prev, to_prev), less)),
        )
        largest = wp.max(
            carried_high(cotangents[0]),
            wp.max(carried_high(cotangents[1]), carried_high(cotangents[2])),
        )
        degenerate = largest >= ZERO_ANGLE_COTANGENT
    return unit, to_next, to_prev, cross, double_area, cotangents, degenerate


@wp.func
def carried_add(a: wp.vec3d, b: wp.vec3d, factor: wp.float32) -> wp.vec3d:
    # ``a + factor * b`` by component, ``factor`` a power of two or its negative.
    return wp.vec3d(
        carried_sum(a[0], carried_scaled(b[0], factor)),
        carried_sum(a[1], carried_scaled(b[1], factor)),
        carried_sum(a[2], carried_scaled(b[2], factor)),
    )


@wp.func
def carried_combination(a: wp.vec3d, s: wp.float64, b: wp.vec3d, t: wp.float64) -> wp.vec3d:
    # ``s * a + t * b``.
    return wp.vec3d(
        carried_sum(carried_product(a[0], s), carried_product(b[0], t)),
        carried_sum(carried_product(a[1], s), carried_product(b[1], t)),
        carried_sum(carried_product(a[2], s), carried_product(b[2], t)),
    )


@wp.func
def bounded_cotangent(angle: wp.float64) -> wp.float64:
    # ``1 / tan(angle)`` of an angle in ``(0, pi)``, from its quarter by two doublings:
    # ``wp.tan``'s reduction of large arguments cost a CUDA kernel registers and a local array.
    quarter = wp.float64(0.25) * angle
    s = sin_polynomial(quarter, wp.float64(0.0), 0)
    c = cos_polynomial(quarter, wp.float64(0.0))
    half_s = wp.float64(2.0) * s * c
    half_c = wp.float64(1.0) - wp.float64(2.0) * s * s
    return (wp.float64(0.5) * (half_c - half_s) * (half_c + half_s)) / (half_s * half_c)


@wp.func
def meyer_rare_terms(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    rim: wp.bool,
    v: wp.int32,
) -> tuple[wp.float64, wp.vec3d, wp.float64]:
    # What ``meyer_curvatures`` leaves to a second pass over the few vertices that have it: eight
    # times a mixed area, minus four times a Laplacian, and an angle.
    #
    # - The faces of no area. vcg's angles of one are its first two corners' clamped arccosines,
    #   one radian where an edge has no length, and ``pi`` less their sum: only a zero among them
    #   makes the face degenerate, so the others add their terms.
    # - Where ``rim``, vcg's rim angle: at a vertex with one outgoing and one incoming rim edge,
    #   each on a face that is not degenerate, the angle between them.
    area = wp.float64(0.0)
    laplacian = wp.vec3d()
    angle = wp.float64(0.0)
    rim_out = wp.int32(-1)
    rim_in = wp.int32(-1)
    rim_outs = wp.int32(0)
    for slot in range(vf_offsets[v], vf_offsets[v + 1]):
        f = vertex_faces[slot]
        k = local_corner(faces, f, v)
        _unit, _next, _prev, _cross, double_area, _cotangents, degenerate = meyer_corner(
            vertices, faces, f, k
        )
        if carried_high(double_area) == wp.float32(0.0):
            p0, p1, p2 = face_vertices_vec3d(vertices, faces, f)
            a0 = unsigned_angle_d(p1 - p0, p2 - p0)
            a1 = unsigned_angle_d(p0 - p1, p2 - p1)
            a2 = wp.float64(wp.pi) - (a0 + a1)
            degenerate = wp.min(a0, wp.min(a1, a2)) == wp.float64(0.0)
            if not degenerate:
                here = corner_at(p0, p1, p2, k)
                to_next = corner_at(p0, p1, p2, k + 1) - here
                to_prev = corner_at(p0, p1, p2, k + 2) - here
                after = bounded_cotangent(wp.where(k == 0, a1, wp.where(k == 1, a2, a0)))
                before = bounded_cotangent(wp.where(k == 0, a2, wp.where(k == 1, a0, a1)))
                if wp.max(a0, wp.max(a1, a2)) < wp.float64(wp.pi) * wp.float64(0.5):
                    area += wp.dot(to_prev, to_prev) * after + wp.dot(to_next, to_next) * before
                laplacian -= to_prev * after + to_next * before
                angle += wp.where(k == 0, a0, wp.where(k == 1, a1, a2))
        if rim and not degenerate:
            h = 3 * f + k
            enters = halfedge_prev(h)
            if vertex_face_halfedge_mate(faces, vertex_faces, vf_offsets, h) == -1:
                rim_out = halfedge_destination(faces, h)
                rim_outs += 1
            if vertex_face_halfedge_mate(faces, vertex_faces, vf_offsets, enters) == -1:
                rim_in = faces[enters]
    if rim_outs == 1 and rim_in >= 0:
        here = wp.vec3d(vertices[v])
        angle += unsigned_angle_d(
            wp.vec3d(vertices[rim_out]) - here, wp.vec3d(vertices[rim_in]) - here
        )
    return area, laplacian, angle


@wp.func
def meyer_curvatures(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    v: wp.int32,
) -> tuple[wp.float64, wp.float64]:
    # The pointwise curvatures of Meyer et al. as vcg's ``UpdateCurvature::MeanAndGaussian`` forms
    # them, gathered per vertex over its face row in ``float64``:
    # ``K = (2 pi - sum of angles - rim angle) / A`` and ``H = +-|sum of Laplacian terms| / A``,
    # ``A`` the mixed area, the sign that of the terms' projection on the area-weighted vertex
    # normal (``-`` where it is not positive). A face adds to ``A`` its circumcentric part at the
    # vertex, ``(|e_prev|^2 cot a_next + |e_next|^2 cot a_prev) / 8``, or where it is obtuse a
    # quarter of its area at the obtuse corner and an eighth at the others; to the Laplacian
    # ``(e_prev cot a_next - e_next cot a_prev) / 4``; and its angle. A degenerate face adds its
    # area alone. A vertex whose mixed area is at most ``DBL_EPSILON`` reads zero for both.
    #
    # The angles are not formed one by one: ``cot a + i`` is the corner's turn as a complex number,
    # the ring's product has the sum for its argument (``carried_turn``).
    # Nor is the mesh paired: a rim edge of ``v`` leaves its neighbours' signed hashes unbalanced
    # (a chance balance is one in ``2**64``), and only then are the halfedges looked up.
    #
    # The faces' terms and their sums are ``predicates``' carried numbers: ``float64`` arithmetic
    # was nine tenths of the kernel on CUDA. Lengths are in units of the first face's (``unit``).
    unit = wp.float32(0.0)
    area = wp.float64(0.0)
    laplacian = wp.vec3d()
    normal = wp.vec3d()
    turn = wp.vec2d(carried(wp.float64(1.0)), wp.float64(0.0))
    turns = wp.int32(0)
    balance = wp.uint64(0)
    flat = wp.bool(False)
    for slot in range(vf_offsets[v], vf_offsets[v + 1]):
        f = vertex_faces[slot]
        k = local_corner(faces, f, v)
        balance += splitmix64_finalize(wp.uint64(faces[3 * f + (k + 1) % 3] + 1))
        balance -= splitmix64_finalize(wp.uint64(faces[3 * f + (k + 2) % 3] + 1))
        face_unit, to_next, to_prev, cross, double_area, cotangents, degenerate = meyer_corner(
            vertices, faces, f, k
        )
        if unit == wp.float32(0.0):
            unit = face_unit
        ratio = wp.where(unit > wp.float32(0.0), face_unit / unit, wp.float32(0.0))
        normal = carried_add(normal, cross, ratio * ratio)
        here = cotangents[0]
        after = cotangents[1]
        before = cotangents[2]
        flat = flat or carried_high(double_area) == wp.float32(0.0)
        # Eight times the corner's share of the mixed area.
        share = carried_scaled(
            double_area,
            wp.where(carried_high(here) > wp.float32(0.0), wp.float32(1.0), wp.float32(2.0)),
        )
        if (
            carried_high(here) > wp.float32(0.0)
            and carried_high(after) > wp.float32(0.0)
            and carried_high(before) > wp.float32(0.0)
        ):
            share = carried_sum(
                carried_product(carried_dot(to_prev, to_prev), after),
                carried_product(carried_dot(to_next, to_next), before),
            )
        area = carried_sum(area, carried_scaled(share, ratio * ratio))
        if not degenerate:
            laplacian = carried_add(
                laplacian, carried_combination(to_prev, after, to_next, before), -ratio
            )
            turn, turns = carried_turn(turn, turns, here, carried(wp.float64(1.0)))
    gaussian = turned_defect(turn, turns)
    mean = wp.float64(0.0)
    length = wp.float64(unit)
    mixed = length * length * product_sum_value(area) * wp.float64(0.125)
    if (flat or balance != wp.uint64(0)) and unit > wp.float32(0.0):
        rare_area, rare_laplacian, rare_angle = meyer_rare_terms(
            vertices, faces, vertex_faces, vf_offsets, balance != wp.uint64(0), v
        )
        mixed += rare_area * wp.float64(0.125)
        gaussian -= rare_angle
        laplacian = wp.vec3d(
            carried_sum(laplacian[0], carried(rare_laplacian[0] / length)),
            carried_sum(laplacian[1], carried(rare_laplacian[1] / length)),
            carried_sum(laplacian[2], carried(rare_laplacian[2] / length)),
        )
    if mixed > wp.float64(2.220446049250313e-16):
        size_sq = carried_dot(laplacian, laplacian)
        mean = length * wp.sqrt(product_sum_value(size_sq)) / (wp.float64(4.0) * mixed)
        # On a flat rim the Laplacian lies in the surface and its projection is rounding: within
        # that it is not positive.
        across = carried_high(carried_dot(laplacian, normal))
        least = LEAST_PROJECTION * wp.sqrt(carried_high(size_sq))
        least *= wp.sqrt(carried_high(carried_dot(normal, normal)))
        if across <= least:
            mean = wp.float64(0.0) - mean
        gaussian = gaussian / mixed
    else:
        gaussian = wp.float64(0.0)
    return mean, gaussian


@wp.kernel
def meyer_vertex_curvatures(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    out_mean: wp.array[wp.float32],
    out_gaussian: wp.array[wp.float32],
) -> None:
    # ``curvature.vertex_curvatures``: ``meyer_curvatures`` as they are.
    # ``meyer_principal_curvatures`` is the same per-vertex walk writing the principal pair instead.
    v = wp.int32(wp.tid())
    mean, gaussian = meyer_curvatures(vertices, faces, vertex_faces, vf_offsets, v)
    out_mean[v] = wp.float32(mean)
    out_gaussian[v] = wp.float32(gaussian)


@wp.kernel
def meyer_principal_curvatures(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    out_pd1: wp.array[wp.vec3],
    out_pd2: wp.array[wp.vec3],
    out_pv1: wp.array[wp.float32],
    out_pv2: wp.array[wp.float32],
) -> None:
    # ``principal_curvature(method="meyer")``: the extremes of ``meyer_curvatures``, rounded once,
    # and zero directions (Meyer et al. form none).
    v = wp.int32(wp.tid())
    mean, gaussian = meyer_curvatures(vertices, faces, vertex_faces, vf_offsets, v)
    first, second = extreme_curvatures(mean, gaussian)
    write_directionless_principal_curvature(v, first, second, out_pd1, out_pd2, out_pv1, out_pv2)


# The faces of a ring an edge's other face is looked for among without a second walk of the mesh.
RING_FACES = 8
RingRow = wp.types.vector(length=RING_FACES, dtype=wp.int32)


@wp.func
def ring_edge_partner(
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    ring: RingRow,
    ring_next: RingRow,
    ring_prev: RingRow,
    v: wp.int32,
    slot: wp.int32,
    side: wp.int32,
) -> tuple[wp.bool, wp.int32, wp.int32, wp.bool]:
    # Whether an edge of vertex ``v`` is shared by exactly two halfedges, and of the other one the
    # face (``-1`` where both are one face's), its corner off the edge, and whether it leaves ``v``.
    # The edge is the halfedge leaving ``v`` in the face at ``slot`` of its row (``side`` 0) or the
    # one entering it (1). Every face on the edge is in ``v``'s row, so a row of up to
    # ``RING_FACES`` answers from its ids alone (``ring``, and the corners after and before ``v``);
    # a longer one asks ``vertex_face_halfedge_mate``, which walks the shorter end's.
    start = vf_offsets[v]
    f = vertex_faces[slot]
    k = local_corner(faces, f, v)
    h = 3 * f + wp.where(side == 0, k, (k + 2) % 3)
    partner = wp.int32(-1)
    corner = wp.int32(-1)
    leaves = wp.bool(False)
    if vf_offsets[v + 1] - start > RING_FACES:
        mate = vertex_face_halfedge_mate(faces, vertex_faces, vf_offsets, h)
        if mate >= 0:
            partner = mate // 3
            corner = faces[halfedge_prev(mate)]
            leaves = faces[mate] == v
        return mate >= 0, partner, corner, leaves
    other = faces[3 * f + wp.where(side == 0, (k + 1) % 3, (k + 2) % 3)]
    count = wp.int32(0)
    for s in range(RING_FACES):
        ahead = ring_next[s] == other
        behind = ring_prev[s] == other
        count += wp.int32(ahead) + wp.int32(behind)
        if (ahead or behind) and start + s != slot:
            partner = ring[s]
            corner = wp.where(ahead, ring_prev[s], ring_next[s])
            leaves = ahead
    return count == 2, partner, corner, leaves


@wp.func
def carried_bend(
    own: wp.vec3d, offset: wp.vec3d, cross: wp.vec3d, other: wp.vec3d, length: wp.float64
) -> wp.float64:
    # The bending angle at an edge shared by two faces with normals ``cross`` and ``other``, neither
    # zero: ``atan2((n_f x n_g) . e, n_f . n_g)``, ``e`` the edge's unit direction as the first face
    # walks it, positive where the surface bends away from the normals (a convex edge of an
    # outward-wound solid). With ``own`` that face's corner off the edge the triple product is
    # ``-length own . other``, whichever way the edge points, and nothing need be normalized. The
    # rule of VTK's mean curvature and of the normal-cycle tensor alike.
    #
    # Where the other face's corner ``offset`` is ``own``, two faces back to back, the product is
    # zero and the angle ``pi``, as plain ``float64`` has it: its rounding here would pick the sign.
    s = wp.float64(0.0)
    if not (own == offset):
        s = carried_scaled(carried_product(length, carried_dot(own, other)), -1.0)
    c = carried_dot(cross, other)
    if carried_high(s) == wp.float32(0.0) and carried_high(c) == wp.float32(0.0):
        return wp.float64(0.0)
    return carried_angle(s, c)


@wp.func
def carried_length(a: wp.vec3d) -> wp.float64:
    # ``|a|``; zero where its square is.
    squared = carried_dot(a, a)
    if carried_high(squared) > wp.float32(0.0):
        return carried_product(squared, carried_reciprocal_root(squared))
    return wp.float64(0.0)


@wp.kernel
def vtk_principal_curvatures(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    out_pd1: wp.array[wp.vec3],
    out_pd2: wp.array[wp.vec3],
    out_pv1: wp.array[wp.float32],
    out_pv2: wp.array[wp.float32],
) -> None:
    # ``vtkCurvatures``' extreme curvatures, ``H +- sqrt(H^2 - K)`` (``H`` alone where that is
    # negative), over its 1-ring ``K`` and ``H``, gathered per vertex over its face row:
    # - ``K``: three times the angle defect over the summed incident face areas (no rim term), an
    #   angle at an edge with no length one radian (``vtkMath::AngleBetweenVectors``);
    # - ``H``: every edge shared by exactly two faces adds ``3 |e| theta / (A_f + A_g)`` to both
    #   ends, ``theta`` its ``carried_bend``, and a vertex takes half the mean over those edges.
    #   VTK walks an edge as its lower face does, which two faces wound alike agree on.
    # VTK forms no directions, so ``PD1`` and ``PD2`` are written zero here, sparing their fill.
    #
    # Formed as ``meyer_curvatures`` forms its own, in carried numbers and with no table a face and
    # no pairing of the mesh. Lengths are in units of the first face's (``unit``).
    v = wp.int32(wp.tid())
    start = vf_offsets[v]
    end = vf_offsets[v + 1]
    ring = RingRow()
    ring_next = RingRow()
    ring_prev = RingRow()
    # Zero where every neighbour is left for as often as it is come from: each edge of two faces
    # then leaves ``v`` in one of them, and only those halfedges are looked at. Elsewhere (a rim,
    # faces wound against each other, a row too long to tell) so are the entering ones, for an edge
    # entering ``v`` in both.
    balance = wp.uint64(wp.where(end - start > RING_FACES, 1, 0))
    if end > start:
        for s in range(RING_FACES):
            face = vertex_faces[wp.min(start + s, end - 1)]
            corner = local_corner(faces, face, v)
            ring[s] = face
            ring_next[s] = wp.where(start + s < end, faces[3 * face + (corner + 1) % 3], -1)
            ring_prev[s] = wp.where(start + s < end, faces[3 * face + (corner + 2) % 3], -1)
            balance += splitmix64_finalize(wp.uint64(ring_next[s] + 1))
            balance -= splitmix64_finalize(wp.uint64(ring_prev[s] + 1))
    unit = wp.float32(0.0)
    turn = wp.vec2d(carried(wp.float64(1.0)), wp.float64(0.0))
    turns = wp.int32(0)
    unknown = wp.int32(0)
    area = wp.float64(0.0)
    bend = wp.float64(0.0)
    edges = wp.int32(0)
    for slot in range(start, end):
        f = vertex_faces[slot]
        k = local_corner(faces, f, v)
        face_unit, to_next, to_prev, cross = carried_corner(vertices, faces, f, k)
        if unit == wp.float32(0.0):
            unit = face_unit
        ratio = wp.where(unit > wp.float32(0.0), face_unit / unit, wp.float32(0.0))
        double_area = carried_length(cross)
        area = carried_sum(area, carried_scaled(double_area, ratio * ratio))
        squares = wp.vec2d(carried_dot(to_next, to_next), carried_dot(to_prev, to_prev))
        if wp.min(carried_high(squares[0]), carried_high(squares[1])) > wp.float32(0.0):
            turn, turns = carried_turn(turn, turns, carried_dot(to_next, to_prev), double_area)
        else:
            unknown += 1
        for side in range(wp.where(balance == wp.uint64(0), 1, 2)):
            paired, partner, corner, leaves = ring_edge_partner(
                faces, vertex_faces, vf_offsets, ring, ring_next, ring_prev, v, slot, side
            )
            if not paired or partner < 0 or partner == f:
                continue
            # Met again from the other face where both leave ``v`` or both enter it.
            if leaves == (side == 0) and partner < f:
                continue
            if side == 1 and leaves:
                continue
            edges += 1
            if carried_high(double_area) == wp.float32(0.0):
                continue
            edge = wp.where(side == 0, to_next, to_prev)
            own = wp.where(side == 0, to_prev, to_next)
            offset = carried_offset(vertices[corner], vertices[v], wp.float32(1.0) / face_unit)
            other = carried_cross(wp.where(leaves, edge, offset), wp.where(leaves, offset, edge))
            other_area = carried_length(other)
            if carried_high(other_area) > wp.float32(0.0):
                square = wp.where(side == 0, squares[0], squares[1])
                length = carried_product(square, carried_reciprocal_root(square))
                term = carried_quotient(
                    carried_product(length, carried_bend(own, offset, cross, other, length)),
                    carried_sum(double_area, other_area),
                )
                bend = carried_sum(bend, carried_scaled(term, unit / face_unit))
    gaussian = wp.float64(0.0)
    mean = wp.float64(0.0)
    if carried_high(area) > wp.float32(0.0):
        length = wp.float64(unit)
        defect = turned_defect(turn, turns) - wp.float64(unknown)
        gaussian = wp.float64(6.0) * defect / (length * length * product_sum_value(area))
        if edges > 0:
            mean = wp.float64(3.0) * product_sum_value(bend) / (length * wp.float64(edges))
    first, second = extreme_curvatures(mean, gaussian)
    write_directionless_principal_curvature(v, first, second, out_pd1, out_pd2, out_pv1, out_pv2)


@wp.func
def write_no_principal_curvature(
    i: wp.int32,
    out_pd1: wp.array[wp.vec3],
    out_pd2: wp.array[wp.vec3],
    out_pv1: wp.array[wp.float32],
    out_pv2: wp.array[wp.float32],
) -> None:
    # The answer a 1-ring tensor or an MLS kernel writes where it has none -- a ring of no area, no
    # interior edge, an MLS surface undefined at the point: zero directions and zero values, all
    # four written, so a caller reads a zero ``PD1`` as "nothing here".
    out_pd1[i] = wp.vec3()
    out_pd2[i] = wp.vec3()
    out_pv1[i] = wp.float32(0.0)
    out_pv2[i] = wp.float32(0.0)


@wp.func
def ring_angle_weighted_normal(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    vertex_normals: wp.array[wp.vec3],
    gather: wp.int32,
    v: wp.int32,
) -> wp.vec3:
    # The angle-weighted vertex normal the 1-ring tensors orient by: ``vertex_normals[v]`` as
    # ``normals.vertex_normals(weighting="angle")`` scattered it, or, where ``gather`` is set,
    # ``normals.gathered_angle_weighted_normal`` over the face row the tensor walks (equal up to
    # summation order), sparing the accumulator, its fill, the scatter and the normalization. CUDA
    # gathers (Taubin 0.76-0.90x wall, normal cycles 0.90-1.00x, scrambled dragon included); the CPU
    # reads the scattered table, since the gather forms each face's angles at all three of its
    # corners (1.2-1.6x and 1.13-1.16x there).
    if gather != 0:
        return gathered_angle_weighted_normal(vertices, faces, vf_offsets, vertex_faces, v)
    return vertex_normals[v]


@wp.kernel
def taubin_principal_curvatures(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    vertex_normals: wp.array[wp.vec3],
    gather_normals: wp.int32,
    out_pd1: wp.array[wp.vec3],
    out_pd2: wp.array[wp.vec3],
    out_pv1: wp.array[wp.float32],
    out_pv2: wp.array[wp.float32],
) -> None:
    # ``principal_curvature(method="taubin")``: Taubin's 1-ring tensor
    # ``M = sum_j w_j k_j T_j T_j^T`` over the edges at ``v``, gathered per vertex over its face
    # row. ``k_j = 2 n . (v - v_j) / |v - v_j|^2`` is the edge's normal curvature, ``T_j`` its
    # unit projection on the tangent plane, and ``w_j`` the area of the faces sharing the edge
    # over twice the ring's: each face adds its area to both its edges at ``v``, so a face pass
    # forms the edge weights without the edge list. ``M``'s eigenvectors in the tangent plane are
    # the principal directions and its eigenvalues ``m1 >= m2`` give ``k1 = 3 m1 - m2`` and
    # ``k2 = 3 m2 - m1``. An edge along the normal has no tangent and is skipped; a ring of no
    # area writes the zero answer. ``n`` is ``ring_angle_weighted_normal``.
    v = wp.int32(wp.tid())
    normal = wp.normalize(
        ring_angle_weighted_normal(
            vertices, faces, vertex_faces, vf_offsets, vertex_normals, gather_normals, v
        )
    )
    here = vertices[v]
    tensor = wp.mat33()
    ring_area = wp.float32(0.0)
    for slot in range(vf_offsets[v], vf_offsets[v + 1]):
        f = vertex_faces[slot]
        _, area = face_normals_and_area(vertices, faces, f)
        ring_area += area
        k = local_corner(faces, f, v)
        for side in range(1, 3):
            edge = here - vertices[faces[3 * f + (k + side) % 3]]
            length_sq = wp.dot(edge, edge)
            tangential = edge - wp.dot(edge, normal) * normal
            tangent_length = wp.length(tangential)
            if length_sq > wp.float32(0.0) and tangent_length > wp.float32(0.0):
                unit = tangential / tangent_length
                curvature = wp.float32(2.0) * wp.dot(normal, edge) / length_sq
                tensor += (area * curvature) * wp.outer(unit, unit)
    if ring_area <= wp.float32(0.0):
        write_no_principal_curvature(v, out_pd1, out_pd2, out_pv1, out_pv2)
        return
    tensor = tensor * (wp.float32(0.5) / ring_area)
    t1 = any_perpendicular(normal)
    t2 = wp.cross(normal, t1)
    m00 = wp.dot(t1, tensor * t1)
    m01 = wp.dot(t1, tensor * t2)
    m11 = wp.dot(t2, tensor * t2)
    half_trace = (m00 + m11) * wp.float32(0.5)
    half_diff = (m00 - m11) * wp.float32(0.5)
    spread = wp.sqrt(half_diff * half_diff + m01 * m01)
    larger = half_trace + spread
    smaller = half_trace - spread
    first = _eigvec_2x2(m00, m01, m01, m11, larger)
    pd1 = wp.normalize(t1 * first[0] + t2 * first[1])
    out_pd1[v] = pd1
    out_pd2[v] = wp.cross(normal, pd1)
    out_pv1[v] = wp.float32(3.0) * larger - smaller
    out_pv2[v] = wp.float32(3.0) * smaller - larger


@wp.kernel
def normal_cycle_principal_curvatures(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    vertex_normals: wp.array[wp.vec3],
    gather_normals: wp.int32,
    out_pd1: wp.array[wp.vec3],
    out_pd2: wp.array[wp.vec3],
    out_pv1: wp.array[wp.float32],
    out_pv2: wp.array[wp.float32],
) -> None:
    # ``principal_curvature(method="normal_cycles")``: Cohen-Steiner and Morvan's tensor over the
    # vertex's barycentric cell, ``T = sum_e beta_e |e| e e^T / (2 A)``, gathered per vertex over
    # its face row in carried numbers, as ``vtk_principal_curvatures`` is. Each interior edge at
    # ``v`` is the halfedge leaving ``v`` in exactly one face, so it is met once; ``beta_e`` is its
    # ``carried_bend``, half of it lies in the cell, and ``A`` is a third of the ring's area.
    # A rim edge bends nothing and adds nothing. vcg's ``PrincipalDirectionsNormalCycle`` sums the
    # same ``beta_e |e| e e^T`` (its ``beta_e`` an arcsine, equal below a right-angle fold) and
    # divides by nothing. Of ``T``'s three eigenvectors the one nearest the vertex normal is the
    # normal; the other two carry the principal curvatures crosswise: the larger eigenvalue is the
    # curvature *across* its eigenvector (a cylinder's ridge edges run along the axis), so ``PD1``
    # is the smaller eigenvalue's eigenvector.
    v = wp.int32(wp.tid())
    start = vf_offsets[v]
    end = vf_offsets[v + 1]
    ring = RingRow()
    ring_next = RingRow()
    ring_prev = RingRow()
    if end > start:
        for s in range(RING_FACES):
            face = vertex_faces[wp.min(start + s, end - 1)]
            corner = local_corner(faces, face, v)
            ring[s] = face
            ring_next[s] = wp.where(start + s < end, faces[3 * face + (corner + 1) % 3], -1)
            ring_prev[s] = wp.where(start + s < end, faces[3 * face + (corner + 2) % 3], -1)
    unit = wp.float32(0.0)
    diagonal = wp.vec3d()
    mixed = wp.vec3d()
    area = wp.float64(0.0)
    edges = wp.int32(0)
    for slot in range(start, end):
        f = vertex_faces[slot]
        k = local_corner(faces, f, v)
        face_unit, edge, own, cross = carried_corner(vertices, faces, f, k)
        if unit == wp.float32(0.0):
            unit = face_unit
        ratio = wp.where(unit > wp.float32(0.0), face_unit / unit, wp.float32(0.0))
        double_area = carried_length(cross)
        area = carried_sum(area, carried_scaled(double_area, ratio * ratio))
        paired, partner, corner, leaves = ring_edge_partner(
            faces, vertex_faces, vf_offsets, ring, ring_next, ring_prev, v, slot, 0
        )
        length = carried_length(edge)
        if not paired or carried_high(length) == wp.float32(0.0):
            continue
        edges += 1
        if partner < 0 or carried_high(double_area) == wp.float32(0.0):
            continue
        offset = carried_offset(vertices[corner], vertices[v], wp.float32(1.0) / face_unit)
        other = carried_cross(wp.where(leaves, edge, offset), wp.where(leaves, offset, edge))
        weight = carried_scaled(
            carried_quotient(carried_bend(own, offset, cross, other, length), length), ratio
        )
        along = wp.vec3d(
            carried_product(weight, edge[0]),
            carried_product(weight, edge[1]),
            carried_product(weight, edge[2]),
        )
        diagonal = wp.vec3d(
            add_carried_product(diagonal[0], along[0], edge[0]),
            add_carried_product(diagonal[1], along[1], edge[1]),
            add_carried_product(diagonal[2], along[2], edge[2]),
        )
        mixed = wp.vec3d(
            add_carried_product(mixed[0], along[1], edge[2]),
            add_carried_product(mixed[1], along[2], edge[0]),
            add_carried_product(mixed[2], along[0], edge[1]),
        )
    if edges == 0 or carried_high(area) <= wp.float32(0.0):
        write_no_principal_curvature(v, out_pd1, out_pd2, out_pv1, out_pv2)
        return
    scale = wp.float64(3.0) / (wp.float64(unit) * product_sum_value(area))
    xx = product_sum_value(diagonal[0])
    yy = product_sum_value(diagonal[1])
    zz = product_sum_value(diagonal[2])
    yz = product_sum_value(mixed[0])
    zx = product_sum_value(mixed[1])
    xy = product_sum_value(mixed[2])
    tensor = scale * wp.mat33d(xx, xy, zx, xy, yy, yz, zx, yz, zz)
    vectors, values = symmetric_eigen(tensor)
    vertex_normal = ring_angle_weighted_normal(
        vertices, faces, vertex_faces, vf_offsets, vertex_normals, gather_normals, v
    )
    normal = wp.vec3d(vertex_normal)
    across = wp.int32(0)
    best = wp.float64(-1.0)
    for i in range(3):
        alignment = wp.abs(wp.dot(wp.vec3d(vectors[0, i], vectors[1, i], vectors[2, i]), normal))
        if alignment > best:
            best = alignment
            across = i
    a = (across + 1) % 3
    b = (across + 2) % 3
    larger = wp.max(values[a], values[b])
    smaller = wp.min(values[a], values[b])
    small = wp.where(values[a] < values[b], a, b)
    pd1 = wp.vec3(wp.vec3d(vectors[0, small], vectors[1, small], vectors[2, small]))
    axis = wp.vec3(wp.vec3d(vectors[0, across], vectors[1, across], vectors[2, across]))
    if wp.dot(axis, vertex_normal) < wp.float32(0.0):
        axis = -axis
    out_pd1[v] = pd1
    out_pd2[v] = wp.cross(axis, pd1)
    out_pv1[v] = wp.float32(larger)
    out_pv2[v] = wp.float32(smaller)


# ---------------------------------------------------------------------------
# vertex_defects: a full turn less the corner angles incident to each vertex
# ---------------------------------------------------------------------------


@wp.func
def angle_defect_rounded(angle_sum: wp.float64) -> wp.float32:
    """``angle_defect`` of a ``float64`` angle sum, formed in ``float64`` and rounded once."""
    return wp.float32(angle_defect(angle_sum))


@wp.kernel
def scatter_corner_angles(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], out_angle_sums: wp.array[wp.float32]
) -> None:
    # Each vertex's sum of incident corner angles, the angles formed in the thread
    # (``triangles.face_corner_angles``, the ``angles`` kernel's body) and added corner by corner in
    # ``scatter.scatter_sum_scalar``'s order, so no ``(n_faces, 3)`` angle table is written. The
    # defect's angle sums from positions, for a caller holding no angle table
    # (``smoothing.filter_spikes``, which tests the defect against its threshold).
    f = wp.int32(wp.tid())
    a0, a1, a2 = face_corner_angles(vertices, faces, f)
    peer_summed_add_corner_triple(out_angle_sums, faces, f, a0, a1, a2)


# ---------------------------------------------------------------------------
# discrete_gaussian_curvature: the defects summed over a ball
# ---------------------------------------------------------------------------


# ``ball_angle_defect_sum_tiled`` walks few queries (``neighbors.TILED_BALL_WALK_MAX_QUERIES``) a
# block a query, a lane a hash-grid cell. Device time against the one-thread walk (over cells of
# the radius, or of twice it below 16 k queries, the faster of the two), byte-identical:
# 0.18-0.40x at 2.5 k queries, 0.19-0.24x at 10 k, 0.45-0.56x at 40 k scrambled, 0.70-0.75x at
# 160 k and 437 k scrambled, but 1.6-2.3x on ordered dragon, whose one-thread walks already share
# cache lines. Cells of half the radius or 64 lanes were within 10-20 % either way; 8 lanes over
# cells of twice it lost 1.3-2x. The one-thread walk once took cells of twice the radius below
# 16 k queries (0.64-0.98x); this path supersedes it.


@wp.func
def ball_defect_sum(
    vertices: wp.array[wp.vec3],
    angle_sum: wp.array[wp.float64],
    p: wp.vec3,
    grid_id: wp.uint64,
    radius: wp.float32,
) -> wp.float64:
    # The angle defects of the vertices in the ball about ``p``, summed in the hash grid's order.
    total = wp.float64(0.0)
    v = wp.int32(0)
    query = wp.hash_grid_query(grid_id, p, radius)
    while wp.hash_grid_query_next(query, v):
        if in_ball(vertices[v] - p, radius):
            total = total + angle_defect(angle_sum[v])
    return total


@wp.kernel
def ball_angle_defect_sum(
    vertices: wp.array[wp.vec3],
    angle_sum: wp.array[wp.float64],
    points: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    out_curvature: wp.array[wp.float32],
) -> None:
    # The Cohen-Steiner/Morvan Gaussian measure of the ball around one query: the angle defect of
    # every vertex inside it, formed from its incident-angle sum as it is read and summed during the
    # hash-grid walk. The walk and predicate are ``kernels.neighbors.ball_collect``'s hash-grid
    # branch, so a query folds exactly the vertices a ball-query CSR would list, in its order --
    # with no defect pass, count pass, scan, readback or neighbour-sized buffers in between, and one
    # sequential sum per query where a scatter over that CSR added the same terms by atomics. The
    # defect is ``predicates.angle_defect``, the rule ``curvature.vertex_defects`` applies.
    #
    # In ``float64``, angle sums and ball total alike: a defect is a full turn less an angle sum
    # close to it, so in ``float32`` each carries an absolute error of a few ulp of 2 pi, and a
    # ball of hundreds of vertices added those up -- 7.4e-5 off trimesh at 375 vertices.
    q = wp.int32(wp.tid())
    out_curvature[q] = wp.float32(ball_defect_sum(vertices, angle_sum, points[q], grid_id, radius))


# A defect as an integer, for a sum taken in lockstep: steps of ``2**-36`` rad, which lose under
# ``1e-8`` over a ball of a thousand vertices, and room for ``2**26`` rad, twenty million corners at
# one vertex. A defect past that or not finite is ``DEFECT_UNFIXED``: its balls take the plain walk.
DEFECT_FIXED_ONE = wp.float64(2.0**36)
DEFECT_FIXED_LIMIT = wp.float64(2.0**26)
DEFECT_UNFIXED = wp.int64(-(2**63) + 1)


@wp.func
def defect_as_fixed(defect: wp.float64) -> wp.int64:
    if wp.abs(defect) < DEFECT_FIXED_LIMIT:
        return wp.int64(wp.round(defect * DEFECT_FIXED_ONE))
    return DEFECT_UNFIXED


@wp.kernel(enable_backward=False, module="unique")
def ball_angle_defect_sum_together(
    vertices: wp.array[wp.vec3],
    angle_sum: wp.array[wp.float64],
    points: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    order: wp.array[wp.int32],
    out_curvature: wp.array[wp.float32],
) -> None:
    # ``ball_angle_defect_sum`` for many queries, the balls of a warp's together
    # (``neighbors.warp_ball_box``): the same vertices. The defects are formed once a warp and added
    # as integers: in ``float64`` the lockstep loop's additions were most of the kernel.
    lane, asks, i = warp_ball_item(wp.int32(wp.tid()), points.shape[0], order)
    q = points[i]
    box = warp_ball_box(grid_id, q, radius, asks)
    total = wp.float64(0.0)
    fits = box.together
    if box.together:
        fixed = wp.int64(0)
        terms = wp.array(ptr=shared_ball_values(), shape=(WARP_BALL_POINTS,), dtype=wp.int64)
        base = wp.int32(0)
        head = wp.int32(0)
        while base < box.cells:
            held, base, head = warp_ball_fill(lane, grid_id, vertices, box, base, head)
            for at in range(lane, held, WARP_BALL_BLOCK_DIM):
                _p, v = shared_ball_point(at)
                terms[at] = defect_as_fixed(angle_defect(angle_sum[v]))
            sync_block()
            for t in range(held):
                p, _v = shared_ball_point(t)
                if in_ball(p - q, radius):
                    term = terms[t]
                    fits = fits and term != DEFECT_UNFIXED
                    fixed += term
            sync_block()
        total = wp.float64(fixed) / DEFECT_FIXED_ONE
    if asks and not fits:
        total = ball_defect_sum(vertices, angle_sum, q, grid_id, radius)
    if asks:
        out_curvature[i] = wp.float32(total)


@wp.kernel(enable_backward=False, module="unique")
def ball_angle_defect_sum_tiled(
    vertices: wp.array[wp.vec3],
    angle_sum: wp.array[wp.float64],
    points: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    cell_width: wp.float32,
    cell_width_inv: wp.float32,
    resolution: wp.int32,
    out_curvature: wp.array[wp.float32],
) -> None:
    # ``ball_angle_defect_sum`` a block a query: each lane walks its share of the query's cells
    # (``kernels.neighbors.ball_cell_box`` / ``ball_cell_probe``, strided by ``wp.block_dim()``)
    # under the same predicate and defect, and ``wp.tile_sum`` adds the lanes' ``float64`` partials
    # in a fixed tree. Its own module: launched at ``TILED_BALL_WALK_BLOCK_DIM`` lanes, which would
    # rebuild this one. On the CPU a block is one lane, which walks every cell.
    q, lane = wp.tid()
    p = points[q]
    first, counts = ball_cell_box(p, radius, cell_width_inv, resolution)
    partial = wp.float64(0.0)
    for c in range(lane, counts[0] * counts[1] * counts[2], wp.block_dim()):
        probe = ball_cell_probe(first, counts, c, cell_width)
        v = wp.int32(0)
        query = wp.hash_grid_query(grid_id, probe, cell_width * wp.float32(0.25))
        while wp.hash_grid_query_next(query, v):
            if in_ball(vertices[v] - p, radius):
                partial = partial + angle_defect(angle_sum[v])
    total = wp.tile_sum(wp.tile(partial))
    if lane == 0:
        out_curvature[q] = wp.float32(total[0])


@wp.func
def segment_ball_params(
    start_point: wp.vec3, end_point: wp.vec3, center: wp.vec3, radius: wp.float32
) -> tuple[wp.float32, wp.float32]:
    # The parameters ``0 <= d1 <= d2 <= 1`` of the part of the segment inside the ball, both zero
    # where the segment's line misses it.
    segment = end_point - start_point
    oc = start_point - center
    r = radius
    ldotl = wp.length_sq(segment)
    ldotoc = wp.dot(segment, oc)
    ocdotoc = wp.length_sq(oc)
    discrim = ldotoc * ldotoc - ldotl * (ocdotoc - r * r)

    d1 = wp.float32(0.0)
    d2 = wp.float32(0.0)
    if discrim > wp.float32(0.0):
        sqrt_discrim = wp.sqrt(discrim)
        d1 = wp.clamp((-ldotoc - sqrt_discrim) / ldotl, wp.float32(0.0), wp.float32(1.0))
        d2 = wp.clamp((-ldotoc + sqrt_discrim) / ldotl, wp.float32(0.0), wp.float32(1.0))
    return d1, d2


@wp.kernel
def face_pair_dihedrals(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_adjacency: wp.array2d[wp.int32],
    face_adjacency_edges: wp.array2d[wp.int32],
    out_signed_angles: wp.array[wp.float32],
    out_lower: wp.array[wp.vec3],
    out_upper: wp.array[wp.vec3],
) -> None:
    # Everything the mean-curvature measure needs per adjacent face pair, in one pass: the dihedral
    # angle signed by convexity, and the shared edge's AABB for the segment BVH. Each is also a
    # public per-pair table of its own, one launch apiece; every one of them is read here only at
    # its own pair, so taking them together writes no intermediate table.
    #
    # Each quantity is the public one exactly, spelled with the same helpers: the angle is
    # ``triangles.ordered_normal_angle`` of the two face normals
    # (``adjacency.face_adjacency_angles``); convexity is ``unshared_projection`` against
    # ``TOLERANCE_MERGE`` (``adjacency.face_adjacency_convex``);
    # the bounds are ``segment_aabb`` (``edges.edge_aabb_bounds``).
    #
    # Folding the sign in is exact: ``ball_mean_curvature`` multiplies ``length * angle *
    # sign``, and scaling by ``-1`` commutes with rounding, so the product is bit-identical.
    #
    # The two face normals are derived here rather than read from a ``(n_faces,)`` table: with
    # ``face_normals_and_area`` -- the body of ``triangles.face_normals_and_areas`` -- they are that
    # table's entries bit for bit, and the wrapper then launches no normal pass and allocates no
    # normal or (unused) area table.
    k = wp.int32(wp.tid())
    face_a = face_adjacency[k, 0]
    face_b = face_adjacency[k, 1]
    normal_a, _area_a = face_normals_and_area(vertices, faces, face_a)
    normal_b, _area_b = face_normals_and_area(vertices, faces, face_b)
    angle = ordered_normal_angle(face_a, normal_a, face_b, normal_b)

    e0 = face_adjacency_edges[k, 0]
    e1 = face_adjacency_edges[k, 1]
    base = face_adjacency[k, 1] * 3
    other = unshared_vertex(faces[base], faces[base + 1], faces[base + 2], e0, e1)
    convex = unshared_projection(vertices, normal_a, e0, other) < TOLERANCE_MERGE_CONSTANT
    out_signed_angles[k] = wp.where(convex, angle, -angle)

    lower, upper = segment_aabb(vertices[e0], vertices[e1])
    out_lower[k] = lower
    out_upper[k] = upper


# Leaf size of ``ball_mean_curvature``'s edge BVH. A walk to a leaf is a chain of dependent node
# loads, and with few queries the launch is that chain's latency; wider leaves shorten it and the
# build, for more candidates a leaf. Walk plus build over leaf 4 (the ``bvh_from_bounds`` default),
# CUDA: 12-16 best at every size and radius (0.83-0.91x on sphere_small and dragon, 0.89-0.95x on
# sphere_large); 24-32 give some of it back.
MEAN_CURVATURE_BVH_LEAF_SIZE = 16


# Below this many queries on CUDA ``ball_mean_curvature_tiled`` takes the walk: a block a query,
# its lanes over ``MEAN_CURVATURE_SUB_BOXES`` cubed sub-boxes of the ball's bounding cube. Each
# lane's walk starts at the BVH's root, so the split multiplies node visits and pays only while one
# thread's walk is the launch. Device time against the one-thread sphere walk: 0.36-0.60x at 500 to
# 2 500 queries (sphere_med, dragon, sphere_small; radii 2 and 4 edges), 0.64-1.15x at 8 k, 1.2-4x
# from 10 k. Two per axis over 8 lanes was within 15 % of three over 32.
MEAN_CURVATURE_TILED_MAX_QUERIES = 1 << 12
MEAN_CURVATURE_SUB_BOXES = 3
MEAN_CURVATURE_TILED_BLOCK_DIM = 32


@wp.kernel
def ball_mean_curvature(
    queries: wp.array[wp.vec3],
    vertices: wp.array[wp.vec3],
    face_adjacency_edges: wp.array2d[wp.int32],
    signed_angles: wp.array[wp.float32],
    bvh_id: wp.uint64,
    radius: wp.float32,
    out_mean_curvature: wp.array[wp.float32],
) -> None:
    # The Cohen-Steiner/Morvan mean-curvature measure of the ball around one query: half the signed
    # dihedral angle of every adjacent face pair, weighted by the length of their shared edge inside
    # the ball, summed during the BVH walk over the edges' bounds. One sequential sum per query,
    # with no candidate list, count pass, scan, readback or per-candidate binary search and atomic.
    #
    # The ball query, not the circumscribed cube: re-timed after Warp 1.18 slowed the sphere walk
    # on point-like bounds, the cube walk (whose extra edges add exact zeros here) is still the
    # slower ``discrete_mean_curvature`` by 1.2-1.4x across the benchmark spheres and radii.
    q = wp.int32(wp.tid())
    center = queries[q]
    total = wp.float32(0.0)
    k = wp.int32(0)
    query = wp.bvh_query_sphere(bvh_id, center, radius)
    while wp.bvh_query_next(query, k):
        start_point = vertices[face_adjacency_edges[k, 0]]
        end_point = vertices[face_adjacency_edges[k, 1]]
        # The length of the edge's segment inside the ball.
        d1, d2 = segment_ball_params(start_point, end_point, center, radius)
        length = (d2 - d1) * wp.length(end_point - start_point)
        # Positive across a convex edge, negative across a concave one; see ``face_pair_dihedrals``.
        total = total + length * signed_angles[k] * wp.float32(0.5)
    out_mean_curvature[q] = total


@wp.kernel(enable_backward=False, module="unique")
def ball_mean_curvature_tiled(
    queries: wp.array[wp.vec3],
    vertices: wp.array[wp.vec3],
    face_adjacency_edges: wp.array2d[wp.int32],
    signed_angles: wp.array[wp.float32],
    bvh_id: wp.uint64,
    radius: wp.float32,
    sub_boxes: wp.int32,
    out_mean_curvature: wp.array[wp.float32],
) -> None:
    # ``ball_mean_curvature`` a block a query: each lane walks the BVH over its share of the
    # ball's sub-boxes (``kernels.neighbors.ball_sub_box``, strided by ``wp.block_dim()``) and
    # keeps an edge only where its sub-box owns the midpoint of the edge's part inside the ball
    # (``ball_sub_box_index``), which lies on the edge and in the ball, so every edge that meets
    # the ball is kept by exactly one lane. ``wp.tile_sum`` adds the lanes' terms in a fixed tree,
    # a different order from the one-thread walk's. Its own module: launched at
    # ``MEAN_CURVATURE_TILED_BLOCK_DIM`` lanes. On the CPU a block is one lane, which walks every
    # sub-box.
    q, lane = wp.tid()
    center = queries[q]
    partial = wp.float32(0.0)
    for b in range(lane, sub_boxes * sub_boxes * sub_boxes, wp.block_dim()):
        lower, upper = ball_sub_box(center, radius, sub_boxes, b)
        k = wp.int32(0)
        query = wp.bvh_query_aabb(bvh_id, lower, upper)
        while wp.bvh_query_next(query, k):
            start_point = vertices[face_adjacency_edges[k, 0]]
            end_point = vertices[face_adjacency_edges[k, 1]]
            d1, d2 = segment_ball_params(start_point, end_point, center, radius)
            middle = start_point + (end_point - start_point) * ((d1 + d2) * wp.float32(0.5))
            if ball_sub_box_index(center, radius, sub_boxes, middle) == b:
                length = (d2 - d1) * wp.length(end_point - start_point)
                partial = partial + length * signed_angles[k] * wp.float32(0.5)
    total = wp.tile_sum(wp.tile(partial))
    if lane == 0:
        out_mean_curvature[q] = total[0]


# ---------------------------------------------------------------------------
# mls_principal_curvature: the MLS surfaces of Guennebaud and Gross (APSS) and of Oztireli,
# Guennebaud and Gross (RIMLS), as MeshLab's ``filter_mls`` (Gael Guennebaud's ``GaelMls``) forms
# them, to ``float64``'s accuracy. A point's neighbourhood is every sample whose own ball covers it
# (a sample's ball radius is ``filter_scale`` times its spacing), weighted by
# ``(1 - d^2 / r^2)^4``; the BVH holds those balls' boxes, so one point query walks exactly the
# candidates. A point evaluates its surface up to twenty times, moving by a small part of its reach
# in all, so it walks once for the samples any of those places can need and evaluates off that list.
# The sums over samples are carried (``predicates.carried_sum``), what is formed from them once a
# point ``float64``: 0.31-0.59x of ``float64`` throughout on CUDA, 99.6 % of the curvatures or more
# equal to its own after rounding, and par on the CPU. Blocks of 64 or 128 threads: 0.95-1.05x.
# ---------------------------------------------------------------------------

# How many steps a projection onto the MLS surface takes at most (MeshLab's default), and the step
# below which it stops, as a fraction of the point's reach. MeshLab's stopping distance is its
# ``ProjectionAccuracy`` times a point spacing it never sets (zero in a fresh process, so it runs
# every step), and the curvature is sensitive to where the projection lands: stopping at 1e-4 of
# the spacing (its documented intent) moved ``sphere_irregular``'s fields by 8e-06. At 1e-10 the
# answer is MeshLab's to ``float32`` rounding and most points stop after a few steps (15 steps
# cost 2.5x three on a 2 562-point sphere).
# Leaf size of the BVH over the samples' ball boxes. Leaves of one end each walk at the boxes that
# hold the point: leaves of 2 and 4 take 1.04-1.13x of the call on CUDA (bunny to dragon). Values
# move by summation order alone, less than a one-ulp move of the points moves them. The CPU keeps 4
# (leaf 1 1.03-1.08x there).
MLS_BVH_LEAF_SIZE_CUDA = 1
MLS_BVH_LEAF_SIZE_CPU = 4

MLS_PROJECTION_ITERATIONS = 15
MLS_PROJECTION_TOLERANCE = wp.float64(1e-10)
# APSS's spherical parameter: 1 fits pure spheres (MeshLab's default).
APSS_SPHERICAL_PARAMETER = wp.float64(1.0)
# RIMLS's normal sharpness ``sigma_n`` (MeshLab's default) and its refitting rounds.
RIMLS_SIGMA_N = 0.75
RIMLS_INVERSE_SIGMA2 = wp.float64(1.0 / RIMLS_SIGMA_N**2)
RIMLS_MAX_REFITS = 3
RIMLS_REFIT_THRESHOLD = wp.float64(1e-3)
# vcg's APSS status: a sphere, a plane, or a sphere too flat to place.
APSS_SPHERE = 0
APSS_PLANE = 1
APSS_UNDETERMINED = 2


@wp.kernel
def mls_sample_balls(
    points: wp.array[wp.vec3],
    neighbor_indices: wp.array2d[wp.int32],
    filter_scale: wp.float64,
    out_reaches: wp.array[wp.float32],
    out_inverse_radii: wp.array[wp.float64],
    out_lower: wp.array[wp.vec3],
    out_upper: wp.array[wp.vec3],
) -> None:
    # Each sample's ball: ``filter_scale`` times its spacing ``2 sqrt(d_k^2 / k)``, ``d_k`` the
    # distance to the farthest of its ``k`` nearest samples (itself included), as vcg's
    # ``computeVertexRadius`` sets it; the distance re-formed in ``float64``. ``out_reaches`` is a
    # little over that radius, for the ``float32`` tests that list candidates, and
    # ``out_inverse_radii`` one over it, carried, for the test that decides (a ball of no radius
    # covers nothing).
    i = wp.int32(wp.tid())
    here = wp.vec3d(points[i])
    count = wp.int32(0)
    farthest = wp.float64(0.0)
    for slot in range(neighbor_indices.shape[1]):
        j = neighbor_indices[i, slot]
        if j >= 0:
            count += 1
            farthest = wp.max(farthest, wp.length_sq(wp.vec3d(points[j]) - here))
    radius = wp.float64(0.0)
    if count > 0:
        radius = filter_scale * (wp.float64(2.0) * wp.sqrt(farthest / wp.float64(count)))
    out_inverse_radii[i] = carried(wp.float64(1.0) / radius)
    reach = wp.float32(radius) * wp.float32(1.0001) + wp.float32(1e-30)
    out_reaches[i] = reach
    margin = wp.vec3(reach, reach, reach)
    out_lower[i] = points[i] - margin
    out_upper[i] = points[i] + margin


# How many samples a point lists, and how far it may move from where it listed them, over its reach.
# At ``filter_scale`` 2 some 15 samples cover a point (34 at most on ``dragon``) and 99 % of the
# projections move by under 0.045. The list took APSS to 0.40-0.55x and RIMLS to 0.29-0.33x of a
# walk an evaluation on CUDA (0.55-0.69x on the CPU), bit for bit the same answers. Margins of
# 0.0625, 0.125 and 0.25 list more to test: 1.02x, 1.08x and 1.2x of this one. 32 or 64 slots: par.
MLS_LISTED_SAMPLES = 48
MLS_LIST_MARGIN = wp.float32(0.03125)


@wp.func
def list_samples(
    points: wp.array[wp.vec3],
    reaches: wp.array[wp.float32],
    bvh_id: wp.uint64,
    start: wp.vec3,
    moved: wp.vec3,
    margin: wp.float32,
    out_samples: wp.array[wp.int32],
) -> tuple[wp.int32, wp.float32]:
    # The samples whose balls come within ``margin`` of ``start + moved``, in the walk's order,
    # their count and their largest reach: past ``MLS_LISTED_SAMPLES`` the list is cut and the
    # evaluations walk instead. ``float32``: ``reaches`` stand a ten-thousandth over the radii.
    probe = start + moved
    width = margin * wp.float32(1.01)
    offset = wp.vec3(width, width, width)
    count = wp.int32(0)
    largest = wp.float32(0.0)
    query = wp.bvh_query_aabb(bvh_id, probe - offset, probe + offset)
    i = wp.int32(0)
    while wp.bvh_query_next(query, i):
        reach = reaches[i]
        bound = reach + margin
        if wp.length_sq((points[i] - start) - moved) < bound * bound:
            if count < MLS_LISTED_SAMPLES:
                out_samples[count] = i
            count += 1
            largest = wp.max(largest, reach)
    return count, largest


@wp.func
def list_samples_near(
    points: wp.array[wp.vec3],
    reaches: wp.array[wp.float32],
    bvh_id: wp.uint64,
    start: wp.vec3,
    moved: wp.vec3,
    margin: wp.float32,
    count: wp.int32,
    center: wp.vec3,
    samples: wp.array[wp.int32],
) -> tuple[wp.int32, wp.vec3]:
    # The count and centre of a list that holds every sample covering ``start + moved``: the one at
    # hand while that is within ``margin`` of where it was listed, else a new one about it.
    if wp.length_sq(moved - center) <= margin * margin:
        return count, center
    listed, _largest = list_samples(points, reaches, bvh_id, start, moved, margin, samples)
    return listed, moved


@wp.func
def next_listed_sample(
    samples: wp.array[wp.int32], count: wp.int32, slot: wp.ref[wp.int32], sample: wp.ref[wp.int32]
) -> wp.bool:
    # Step to the list's next sample; ``False`` at its end, and at once for a list that overflowed,
    # whose evaluation then steps through the walk.
    if slot >= count or count > MLS_LISTED_SAMPLES:
        return False
    sample = samples[slot]  # noqa: F841 — writes through the wp.ref parameter
    slot += 1
    return True


@wp.func
def mls_sample(
    point: wp.vec3,
    inverse_radius: wp.float64,
    start: wp.vec3,
    back: wp.vec3d,
    unit: wp.float32,
    inverse_unit: wp.float32,
) -> tuple[wp.vec3d, wp.float64, wp.float64, wp.float64]:
    # A sample seen from the position an evaluation stands at, all carried: its offset from there
    # and that offset's squared length ``d^2``, ``s = 1 / r^2``, and the root ``1 - d^2 s`` of its
    # weight, positive where its ball covers the position. ``back`` is the way from the position to
    # ``start``. The weight is the root to the fourth, its gradient in the position
    # ``offset * 8 s root^3`` and its Hessian
    # ``offset offset^T 48 s^2 root^2 - I 8 s root^3``.
    offset = wp.vec3d(
        carried_sum(carried_scaled(carried_difference(point[0], start[0]), inverse_unit), back[0]),
        carried_sum(carried_scaled(carried_difference(point[1], start[1]), inverse_unit), back[1]),
        carried_sum(carried_scaled(carried_difference(point[2], start[2]), inverse_unit), back[2]),
    )
    square = carried_dot(offset, offset)
    inverse = carried_scaled(inverse_radius, unit)
    s = carried_product(inverse, inverse)
    root = carried_sum(
        carried(wp.float64(1.0)), carried_scaled(carried_product(square, s), wp.float32(-1.0))
    )
    return offset, square, s, root


@wp.func
def offset_along(offset: wp.vec3d, normal: wp.vec3) -> wp.float64:
    # ``offset . normal``, carried.
    total = add_scaled_carried(wp.float64(0.0), offset[0], normal[0])
    total = add_scaled_carried(total, offset[1], normal[1])
    return carried_sum(add_scaled_carried(total, offset[2], normal[2]), wp.float64(0.0))


@wp.func
def scaled_products(offset: wp.vec3d, factor: wp.float64) -> tuple[wp.vec3d, wp.vec3d]:
    # ``factor offset offset^T``, carried: its diagonal and the entries ``symmetric_matrix`` names.
    x = carried_product(factor, offset[0])
    y = carried_product(factor, offset[1])
    z = carried_product(factor, offset[2])
    return (
        wp.vec3d(
            carried_product(x, offset[0]),
            carried_product(y, offset[1]),
            carried_product(z, offset[2]),
        ),
        wp.vec3d(
            carried_product(y, offset[2]),
            carried_product(z, offset[0]),
            carried_product(x, offset[1]),
        ),
    )


@wp.func
def apss_moments(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    inverse_radii: wp.array[wp.float64],
    bvh_id: wp.uint64,
    samples: wp.array[wp.int32],
    count: wp.int32,
    start: wp.vec3,
    position: wp.vec3d,
    unit: wp.float32,
    inverse_unit: wp.float32,
) -> tuple[wp.int32, wp.int32, wp.vec3d, wp.vec3d, wp.float64, wp.float64, wp.float64]:
    # The weighted moments APSS fits at ``position``, about it: how many samples' balls cover it
    # (and one of them), ``sum w p``, ``sum w n``, ``sum w n . p``, ``sum w p . p`` and ``sum w``.
    # Lengths are in ``unit``s and ``position`` is relative to ``start``.
    covered = wp.int32(0)
    first = wp.int32(-1)
    sum_p = wp.vec3d()
    sum_n = wp.vec3d()
    sum_pn = wp.float64(0.0)
    sum_pp = wp.float64(0.0)
    sum_w = wp.float64(0.0)
    back = carried_vector(-position)
    probe = start + wp.vec3(position) * unit
    query = wp.bvh_query_aabb(bvh_id, probe, probe)
    i = wp.int32(0)
    slot = wp.int32(0)
    while next_listed_sample(samples, count, slot, i) or (
        count > MLS_LISTED_SAMPLES and wp.bvh_query_next(query, i)
    ):
        p, square, _s, root = mls_sample(
            points[i], inverse_radii[i], start, back, unit, inverse_unit
        )
        if carried_high(root) > wp.float32(0.0):
            n = normals[i]
            w = carried_product(root, root)
            w = carried_product(w, w)
            covered += 1
            first = i
            sum_p = add_carried_products(sum_p, p, w)
            sum_n = add_scaled_carrieds(sum_n, w, n)
            sum_pn = add_carried_product(sum_pn, w, offset_along(p, n))
            sum_pp = add_carried_product(sum_pp, w, square)
            sum_w = add_scaled_carried(sum_w, w, wp.float32(1.0))
    return (
        covered,
        first,
        product_sum_values(sum_p),
        product_sum_values(sum_n),
        product_sum_value(sum_pn),
        product_sum_value(sum_pp),
        product_sum_value(sum_w),
    )


@wp.func
def apss_sphere(
    sum_p: wp.vec3d,
    sum_n: wp.vec3d,
    sum_pn: wp.float64,
    sum_pp: wp.float64,
    sum_w: wp.float64,
    flat: wp.float64,
) -> tuple[wp.vec3d, wp.float64, wp.float64, wp.int32, wp.vec3d, wp.float64]:
    # vcg's ``APSS::fit`` from two or more samples' moments: the algebraic sphere
    # ``u0 + u13 . x + u4 |x|^2`` and its status, normalized as vcg normalizes a plane or a sphere
    # too flat to place (``u4`` within ``flat``), and the centre and radius of a placed one.
    inv = wp.float64(1.0) / sum_w
    quad = (
        APSS_SPHERICAL_PARAMETER
        * wp.float64(0.5)
        * (sum_pn - inv * wp.dot(sum_p, sum_n))
        / (sum_pp - inv * wp.dot(sum_p, sum_p))
    )
    linear = (sum_n - sum_p * (wp.float64(2.0) * quad)) * inv
    constant = -inv * (wp.dot(linear, sum_p) + sum_pp * quad)
    status = APSS_UNDETERMINED
    center = wp.vec3d()
    radius = wp.float64(0.0)
    if wp.abs(quad) > flat:
        status = APSS_SPHERE
        b = wp.float64(1.0) / quad
        center = linear * (wp.float64(-0.5) * b)
        radius = wp.sqrt(wp.dot(center, center) - b * constant)
    elif quad == wp.float64(0.0):
        status = APSS_PLANE
        s = wp.float64(1.0) / wp.length(linear)
        linear = linear * s
        constant = constant * s
    else:
        f = wp.float64(1.0) / wp.sqrt(wp.dot(linear, linear) - wp.float64(4.0) * constant * quad)
        constant = constant * f
        linear = linear * f
        quad = quad * f
    return linear, constant, quad, status, center, radius


@wp.func
def apss_step(
    x: wp.vec3d,
    linear: wp.vec3d,
    constant: wp.float64,
    quad: wp.float64,
    status: wp.int32,
    center: wp.vec3d,
    radius: wp.float64,
) -> wp.vec3d:
    # ``x`` moved onto a fitted sphere or plane, or by three Newton steps onto a sphere too flat to
    # place.
    if status == APSS_SPHERE:
        return center + wp.normalize(x - center) * radius
    if status == APSS_PLANE:
        return x - linear * (wp.dot(x, linear) + constant)
    direction = linear + x * (wp.float64(2.0) * quad)
    inverse_length = wp.float64(1.0) / wp.length(direction)
    direction = direction * inverse_length
    value = constant + wp.dot(linear, x) + quad * wp.dot(x, x)
    step = x + direction * (-value * wp.min(inverse_length, wp.float64(1.0)))
    for _newton in range(2):
        inverse_length = wp.float64(1.0) / wp.length(linear + step * (wp.float64(2.0) * quad))
        value = constant + wp.dot(linear, step) + quad * wp.dot(step, step)
        step = step + direction * (-value * wp.min(inverse_length, wp.float64(1.0)))
    return step


@wp.func
def implicit_principal_curvatures(
    gradient: wp.vec3d, hessian: wp.mat33d, inverse_unit: wp.float32
) -> tuple[wp.vec3, wp.vec3, wp.float32, wp.float32]:
    # The principal pair of the level set through a point of an implicit function, from its
    # gradient and symmetric Hessian there: the shape operator is the Hessian projected on the
    # tangent plane over the gradient's length, a symmetric 2x2 in any tangent frame, and its
    # eigenpairs are the curvatures (positive where the level set bends away from the gradient) and
    # their directions. vcg's ``implicits::WeingartenMap`` forms the same operator as
    # ``(I - n n^T) H / |g|``; its trace and determinant give the same pair, which it orders by
    # magnitude. ``inverse_unit`` is one over the length the derivatives are taken in.
    inverse_length = wp.float64(1.0) / wp.length(gradient)
    normal = gradient * inverse_length
    t1 = any_perpendicular(normal)
    t2 = wp.cross(normal, t1)
    bent1 = hessian * t1
    m00 = wp.dot(t1, bent1) * inverse_length
    m01 = wp.dot(t2, bent1) * inverse_length
    m11 = wp.dot(t2, hessian * t2) * inverse_length
    half_trace = (m00 + m11) * wp.float64(0.5)
    half_diff = (m00 - m11) * wp.float64(0.5)
    spread = wp.sqrt(half_diff * half_diff + m01 * m01)
    larger = half_trace + spread
    first = _eigvec_2x2(
        wp.float32(m00), wp.float32(m01), wp.float32(m01), wp.float32(m11), wp.float32(larger)
    )
    pd1 = wp.normalize(t1 * wp.float64(first[0]) + t2 * wp.float64(first[1]))
    pd2 = wp.cross(normal, pd1)
    return (
        wp.vec3(pd1),
        wp.vec3(pd2),
        wp.float32(larger) * inverse_unit,
        wp.float32(half_trace - spread) * inverse_unit,
    )


@wp.func
def symmetric_matrix(diagonal: wp.vec3d, off: wp.vec3d) -> wp.mat33d:
    # The symmetric matrix of a diagonal and the entries ``(1, 2)``, ``(2, 0)`` and ``(0, 1)``.
    return wp.mat33d(
        diagonal[0], off[2], off[1], off[2], diagonal[1], off[0], off[1], off[0], diagonal[2]
    )


@wp.kernel(enable_backward=False)
def apss_principal_curvature(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    reaches: wp.array[wp.float32],
    inverse_radii: wp.array[wp.float64],
    bvh_id: wp.uint64,
    out_pd1: wp.array[wp.vec3],
    out_pd2: wp.array[wp.vec3],
    out_pv1: wp.array[wp.float32],
    out_pv2: wp.array[wp.float32],
) -> None:
    # ``mls_principal_curvature(method="apss")``: project the point onto the APSS surface as vcg's
    # ``APSS::project`` does, refit there, and take the fitted sphere's value's gradient and
    # Hessian, the fit's own dependence on the point carried through every moment (vcg's
    # ``mlsGradient`` and ``mlsHessian``), to ``implicit_principal_curvatures``.
    #
    # Everything is taken about the position the point has moved to, where the sphere's own terms in
    # the position vanish, and in a power of two near the samples' reach.
    i = wp.int32(wp.tid())
    start = points[i]
    samples = wp.zeros(shape=MLS_LISTED_SAMPLES, dtype=wp.int32)
    margin = MLS_LIST_MARGIN * reaches[i]
    listed, largest = list_samples(points, reaches, bvh_id, start, wp.vec3(), margin, samples)
    listed_at = wp.vec3()
    unit = power_of_two_below(wp.max(largest, reaches[i]))
    inverse_unit = wp.float32(1.0) / unit
    flat = wp.float64(1e-7) * wp.float64(unit)
    tolerance = MLS_PROJECTION_TOLERANCE * wp.float64(reaches[i] * inverse_unit)

    # Refit at the moving position and move ``start``, every round, onto that sphere or plane, until
    # a round moves the position by at most the tolerance. A point no sample covers stays.
    position = wp.vec3d()
    for _ in range(MLS_PROJECTION_ITERATIONS):
        listed, listed_at = list_samples_near(
            points,
            reaches,
            bvh_id,
            start,
            wp.vec3(position) * unit,
            margin,
            listed,
            listed_at,
            samples,
        )
        count, one, sum_p, sum_n, sum_pn, sum_pp, sum_w = apss_moments(
            points,
            normals,
            inverse_radii,
            bvh_id,
            samples,
            listed,
            start,
            position,
            unit,
            inverse_unit,
        )
        if count == 0:
            position = wp.vec3d()
            break
        step = wp.vec3d()
        if count == 1:
            axis = wp.vec3d(normals[one])
            across = (wp.vec3d(start) - wp.vec3d(points[one])) * wp.float64(inverse_unit)
            step = -position - axis * wp.dot(across, axis)
        else:
            linear, constant, quad, status, center, radius = apss_sphere(
                sum_p, sum_n, sum_pn, sum_pp, sum_w, flat
            )
            step = apss_step(-position, linear, constant, quad, status, center, radius)
        position = position + step
        if wp.length_sq(step) <= tolerance * tolerance:
            break
    listed, listed_at = list_samples_near(
        points, reaches, bvh_id, start, wp.vec3(position) * unit, margin, listed, listed_at, samples
    )
    count, _one, sum_p, sum_n, sum_pn, sum_pp, sum_w = apss_moments(
        points, normals, inverse_radii, bvh_id, samples, listed, start, position, unit, inverse_unit
    )
    if count < 2:
        write_no_principal_curvature(i, out_pd1, out_pd2, out_pv1, out_pv2)
        return
    linear, constant, quad, _status, _center, _radius = apss_sphere(
        sum_p, sum_n, sum_pn, sum_pp, sum_w, flat
    )

    # The moments' first derivatives, ``g = 8 s root^3`` the weight's slope: ``sum g p``,
    # ``sum g p p^T`` (its diagonal, and the entries ``symmetric_matrix`` names), ``sum g p_k n``,
    # ``sum g (n . p) p`` and ``sum g |p|^2 p``. The second derivatives' part on the diagonal takes
    # ``sum g``, ``sum g n`` and ``sum g n . p`` besides.
    d_w = wp.vec3d()
    d_p_diagonal = wp.vec3d()
    d_p_off = wp.vec3d()
    d_n0 = wp.vec3d()
    d_n1 = wp.vec3d()
    d_n2 = wp.vec3d()
    d_pn = wp.vec3d()
    d_pp = wp.vec3d()
    slope_w = wp.float64(0.0)
    slope_n = wp.vec3d()
    slope_pn = wp.float64(0.0)
    back = carried_vector(-position)
    probe = start + wp.vec3(position) * unit
    query = wp.bvh_query_aabb(bvh_id, probe, probe)
    j = wp.int32(0)
    slot = wp.int32(0)
    while next_listed_sample(samples, listed, slot, j) or (
        listed > MLS_LISTED_SAMPLES and wp.bvh_query_next(query, j)
    ):
        p, square, s, root = mls_sample(
            points[j], inverse_radii[j], start, back, unit, inverse_unit
        )
        if carried_high(root) > wp.float32(0.0):
            n = normals[j]
            g = carried_scaled(
                carried_product(s, carried_product(root, carried_product(root, root))),
                wp.float32(8.0),
            )
            along = offset_along(p, n)
            gp = wp.vec3d(
                carried_product(g, p[0]), carried_product(g, p[1]), carried_product(g, p[2])
            )
            d_w = add_carried_vectors(d_w, gp)
            d_p_diagonal = wp.vec3d(
                add_carried_product(d_p_diagonal[0], gp[0], p[0]),
                add_carried_product(d_p_diagonal[1], gp[1], p[1]),
                add_carried_product(d_p_diagonal[2], gp[2], p[2]),
            )
            d_p_off = wp.vec3d(
                add_carried_product(d_p_off[0], gp[1], p[2]),
                add_carried_product(d_p_off[1], gp[2], p[0]),
                add_carried_product(d_p_off[2], gp[0], p[1]),
            )
            d_n0 = add_scaled_carrieds(d_n0, gp[0], n)
            d_n1 = add_scaled_carrieds(d_n1, gp[1], n)
            d_n2 = add_scaled_carrieds(d_n2, gp[2], n)
            d_pn = add_carried_products(d_pn, gp, along)
            d_pp = add_carried_products(d_pp, gp, square)
            slope_w = add_scaled_carried(slope_w, g, wp.float32(1.0))
            slope_n = add_scaled_carrieds(slope_n, g, n)
            slope_pn = add_carried_product(slope_pn, g, along)
    d_w = product_sum_values(d_w)
    d_p = symmetric_matrix(product_sum_values(d_p_diagonal), product_sum_values(d_p_off))
    d_n = wp.matrix_from_rows(
        product_sum_values(d_n0), product_sum_values(d_n1), product_sum_values(d_n2)
    )
    d_pn = product_sum_values(d_pn)
    d_pp = product_sum_values(d_pp)
    slope_w = product_sum_value(slope_w)
    slope_n = product_sum_values(slope_n)
    slope_pn = product_sum_value(slope_pn)
    slope_pp = d_p[0, 0] + d_p[1, 1] + d_p[2, 2]

    # The fit's first derivatives, off ``W q = half a / W b``, ``W u13 = sum w n - 2 q sum w p`` and
    # ``W u0 = -(u13 . sum w p + q sum w |p|^2)`` with ``a = W sum w n . p - sum w p . sum w n`` and
    # ``b = W sum w |p|^2 - |sum w p|^2``. As in vcg, ``q``'s derivatives are the raw quotient's and
    # the rest take the normalized sphere's coefficients.
    half = APSS_SPHERICAL_PARAMETER * wp.float64(0.5)
    inv = wp.float64(1.0) / sum_w
    inverse_b = wp.float64(1.0) / (sum_w * sum_pp - wp.dot(sum_p, sum_p))
    raw = half * (sum_w * sum_pn - wp.dot(sum_p, sum_n)) * inverse_b
    two = wp.float64(2.0)
    b_1 = d_w * sum_pp + d_pp * sum_w - (d_p * sum_p) * two
    q_1 = ((d_w * sum_pn + d_pn * sum_w - d_p * sum_n - d_n * sum_p) * half - b_1 * raw) * inverse_b
    linear_1 = (d_n - (wp.outer(q_1, sum_p) + d_p * quad) * two - wp.outer(d_w, linear)) * inv
    constant_1 = (linear_1 * sum_p + d_p * linear + q_1 * sum_pp + d_pp * quad + d_w * constant) * (
        -inv
    )
    gradient = constant_1 + linear
    if wp.length_sq(gradient) <= wp.float64(1e-16):
        write_no_principal_curvature(i, out_pd1, out_pd2, out_pv1, out_pv2)
        return

    # The moments' second derivatives, ``h = 48 s^2 root^2`` the weight's bend: ``sum h p p^T``, it
    # with ``n . p`` and with ``|p|^2``, ``sum h p_k^2 p`` and ``sum h p_0 p_1 p_2`` (every entry of
    # ``sum h p p p``), and in a pass of its own ``sum h (p p^T)_m n``.
    w_diagonal = wp.vec3d()
    w_off = wp.vec3d()
    pn_diagonal = wp.vec3d()
    pn_off = wp.vec3d()
    pp_diagonal = wp.vec3d()
    pp_off = wp.vec3d()
    p_0 = wp.vec3d()
    p_1 = wp.vec3d()
    p_2 = wp.vec3d()
    p_012 = wp.float64(0.0)
    query = wp.bvh_query_aabb(bvh_id, probe, probe)
    slot = wp.int32(0)
    while next_listed_sample(samples, listed, slot, j) or (
        listed > MLS_LISTED_SAMPLES and wp.bvh_query_next(query, j)
    ):
        p, square, s, root = mls_sample(
            points[j], inverse_radii[j], start, back, unit, inverse_unit
        )
        if carried_high(root) > wp.float32(0.0):
            bent = carried_product(s, root)
            h = carried_product(carried(wp.float64(48.0)), carried_product(bent, bent))
            along = offset_along(p, normals[j])
            diagonal, off = scaled_products(p, h)
            w_diagonal = add_carried_vectors(w_diagonal, diagonal)
            w_off = add_carried_vectors(w_off, off)
            pn_diagonal = add_carried_products(pn_diagonal, diagonal, along)
            pn_off = add_carried_products(pn_off, off, along)
            pp_diagonal = add_carried_products(pp_diagonal, diagonal, square)
            pp_off = add_carried_products(pp_off, off, square)
            p_0 = add_carried_products(p_0, p, diagonal[0])
            p_1 = add_carried_products(p_1, p, diagonal[1])
            p_2 = add_carried_products(p_2, p, diagonal[2])
            p_012 = add_carried_product(p_012, off[0], p[0])
    w_diagonal = product_sum_values(w_diagonal)
    w_off = product_sum_values(w_off)
    pn_diagonal = product_sum_values(pn_diagonal)
    pn_off = product_sum_values(pn_off)
    pp_diagonal = product_sum_values(pp_diagonal)
    pp_off = product_sum_values(pp_off)
    p_0 = product_sum_values(p_0)
    p_1 = product_sum_values(p_1)
    p_2 = product_sum_values(p_2)
    p_012 = product_sum_value(p_012)

    n_00 = wp.vec3d()
    n_11 = wp.vec3d()
    n_22 = wp.vec3d()
    n_12 = wp.vec3d()
    n_20 = wp.vec3d()
    n_01 = wp.vec3d()
    query = wp.bvh_query_aabb(bvh_id, probe, probe)
    slot = wp.int32(0)
    while next_listed_sample(samples, listed, slot, j) or (
        listed > MLS_LISTED_SAMPLES and wp.bvh_query_next(query, j)
    ):
        p, _square, s, root = mls_sample(
            points[j], inverse_radii[j], start, back, unit, inverse_unit
        )
        if carried_high(root) > wp.float32(0.0):
            n = normals[j]
            bent = carried_product(s, root)
            h = carried_product(carried(wp.float64(48.0)), carried_product(bent, bent))
            diagonal, off = scaled_products(p, h)
            n_00 = add_scaled_carrieds(n_00, diagonal[0], n)
            n_11 = add_scaled_carrieds(n_11, diagonal[1], n)
            n_22 = add_scaled_carrieds(n_22, diagonal[2], n)
            n_12 = add_scaled_carrieds(n_12, off[0], n)
            n_20 = add_scaled_carrieds(n_20, off[1], n)
            n_01 = add_scaled_carrieds(n_01, off[2], n)

    # The Hessian, an entry ``(r, k)`` at a time: the same three products differentiated once more.
    hessian_diagonal = wp.vec3d()
    hessian_off = wp.vec3d()
    for entry in range(6):
        c = wp.int32(entry) % 3
        r = c
        k = c
        w_rk = w_diagonal[c] - slope_w
        pn_rk = pn_diagonal[c] - slope_pn
        pp_rk = pp_diagonal[c] - slope_pp
        p_rk = p_0
        n_rk = n_00
        if entry == 1:
            p_rk = p_1
            n_rk = n_11
        if entry == 2:
            p_rk = p_2
            n_rk = n_22
        p_rk = p_rk - d_w
        n_rk = product_sum_values(n_rk) - slope_n
        if entry >= 3:
            r = (c + 1) % 3
            k = (c + 2) % 3
            w_rk = w_off[c]
            pn_rk = pn_off[c]
            pp_rk = pp_off[c]
            p_rk = wp.vec3d(p_012, p_1[2], p_2[1])
            n_rk = n_12
            if entry == 4:
                p_rk = wp.vec3d(p_0[2], p_012, p_2[0])
                n_rk = n_20
            if entry == 5:
                p_rk = wp.vec3d(p_0[1], p_1[0], p_012)
                n_rk = n_01
            n_rk = product_sum_values(n_rk)
        p_r = d_p[r]
        p_k = d_p[k]
        a_2 = (
            w_rk * sum_pn
            + d_w[r] * d_pn[k]
            + d_w[k] * d_pn[r]
            + sum_w * pn_rk
            - wp.dot(p_rk, sum_n)
            - wp.dot(p_k, d_n[r])
            - wp.dot(p_r, d_n[k])
            - wp.dot(sum_p, n_rk)
        )
        b_2 = (
            w_rk * sum_pp
            + d_w[r] * d_pp[k]
            + d_w[k] * d_pp[r]
            + sum_w * pp_rk
            - two * (wp.dot(p_rk, sum_p) + wp.dot(p_k, p_r))
        )
        q_2 = (half * a_2 - q_1[r] * b_1[k] - q_1[k] * b_1[r] - raw * b_2) * inverse_b
        linear_2 = (
            n_rk
            - (sum_p * q_2 + p_r * q_1[k] + p_k * q_1[r] + p_rk * quad) * two
            - linear * w_rk
            - linear_1[r] * d_w[k]
            - linear_1[k] * d_w[r]
        ) * inv
        constant_2 = -inv * (
            wp.dot(linear_2, sum_p)
            + wp.dot(linear_1[k], p_r)
            + wp.dot(linear_1[r], p_k)
            + wp.dot(linear, p_rk)
            + q_2 * sum_pp
            + q_1[k] * d_pp[r]
            + q_1[r] * d_pp[k]
            + quad * pp_rk
            + w_rk * constant
            + d_w[k] * constant_1[r]
            + d_w[r] * constant_1[k]
        )
        value = constant_2 + linear_1[r, k] + linear_1[k, r]
        if entry < 3:
            hessian_diagonal[c] = value + two * quad
        else:
            hessian_off[c] = value
    pd1, pd2, pv1, pv2 = implicit_principal_curvatures(
        gradient, symmetric_matrix(hessian_diagonal, hessian_off), inverse_unit
    )
    out_pd1[i] = pd1
    out_pd2[i] = pd2
    out_pv1[i] = pv1
    out_pv2[i] = pv2


@wp.func
def rimls_refit(normal: wp.vec3, back: wp.vec3d) -> wp.float64:
    # RIMLS's refitting weight ``exp(-|n - g|^2 / sigma_n^2)``, ``back`` the last gradient ``-g``.
    x = carried_sum(exact_product(normal[0], wp.float32(1.0)), back[0])
    y = carried_sum(exact_product(normal[1], wp.float32(1.0)), back[1])
    z = carried_sum(exact_product(normal[2], wp.float32(1.0)), back[2])
    offset = wp.vec3d(x, y, z)
    return carried_decay(
        carried_product(carried_dot(offset, offset), carried(RIMLS_INVERSE_SIGMA2))
    )


@wp.func
def rimls_potential(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    inverse_radii: wp.array[wp.float64],
    bvh_id: wp.uint64,
    samples: wp.array[wp.int32],
    count: wp.int32,
    start: wp.vec3,
    position: wp.vec3d,
    unit: wp.float32,
    inverse_unit: wp.float32,
) -> tuple[wp.bool, wp.float64, wp.vec3d, wp.vec3d, wp.float64, wp.vec3d, wp.bool]:
    # vcg's ``RIMLS::computePotentialAndGradient``: the robust implicit MLS value and gradient at
    # ``position``, refitted while the gradient moves (at least once, at most ``RIMLS_MAX_REFITS``
    # times), each refit weighing the samples by ``rimls_refit``. Returns whether any sample weighs,
    # the value, the gradient, ``sum grad w`` and ``sum w`` of the last round, and the gradient that
    # round weighed by, negated (``refitted`` false when the last round was the unweighted first).
    # Lengths are in ``unit``s and ``position`` is relative to ``start``.
    gradient = wp.vec3d()
    against = wp.vec3d()
    potential = wp.float64(0.0)
    sum_gw = wp.vec3d()
    sum_w = wp.float64(0.0)
    refitted = wp.bool(False)
    back = carried_vector(-position)
    probe = start + wp.vec3(position) * unit
    for refit_round in range(RIMLS_MAX_REFITS):
        previous = gradient
        against = carried_vector(-previous)
        refitted = refit_round > 0
        sum_gw = wp.vec3d()
        sum_gwf = wp.vec3d()
        sum_n = wp.vec3d()
        potential = wp.float64(0.0)
        sum_w = wp.float64(0.0)
        query = wp.bvh_query_aabb(bvh_id, probe, probe)
        i = wp.int32(0)
        slot = wp.int32(0)
        while next_listed_sample(samples, count, slot, i) or (
            count > MLS_LISTED_SAMPLES and wp.bvh_query_next(query, i)
        ):
            p, _square, s, root = mls_sample(
                points[i], inverse_radii[i], start, back, unit, inverse_unit
            )
            if carried_high(root) > wp.float32(0.0):
                n = normals[i]
                cube = carried_product(root, carried_product(root, root))
                if refitted:
                    cube = carried_product(cube, rimls_refit(n, against))
                w = carried_product(cube, root)
                g = carried_scaled(carried_product(cube, s), wp.float32(8.0))
                # How far the position stands over the sample's plane.
                f = carried_scaled(offset_along(p, n), wp.float32(-1.0))
                sum_gw = add_carried_products(sum_gw, p, g)
                sum_gwf = add_carried_products(sum_gwf, p, carried_product(g, f))
                sum_n = add_scaled_carrieds(sum_n, w, n)
                potential = add_carried_product(potential, w, f)
                sum_w = add_scaled_carried(sum_w, w, wp.float32(1.0))
        sum_gw = product_sum_values(sum_gw)
        sum_w = product_sum_value(sum_w)
        if sum_w == wp.float64(0.0):
            return False, potential, gradient, sum_gw, sum_w, against, refitted
        inverse = wp.float64(1.0) / sum_w
        potential = product_sum_value(potential) * inverse
        gradient = (
            product_sum_values(sum_gwf) - sum_gw * potential + product_sum_values(sum_n)
        ) * inverse
        if wp.length_sq(gradient - previous) <= RIMLS_REFIT_THRESHOLD:
            break
    return True, potential, gradient, sum_gw, sum_w, against, refitted


@wp.kernel(enable_backward=False)
def rimls_principal_curvature(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    reaches: wp.array[wp.float32],
    inverse_radii: wp.array[wp.float64],
    bvh_id: wp.uint64,
    out_pd1: wp.array[wp.vec3],
    out_pd2: wp.array[wp.vec3],
    out_pv1: wp.array[wp.float32],
    out_pv2: wp.array[wp.float32],
) -> None:
    # ``mls_principal_curvature(method="rimls")``: vcg's ``RIMLS::project`` (step along the
    # normalized gradient by the value until the value is within tolerance), the value and gradient
    # refitted at the projection, and ``RIMLS::mlsHessian`` -- the gradient's derivative with the
    # last round's refitting weights held fixed -- to ``implicit_principal_curvatures``. vcg leaves
    # the refitting weight off the weight's own second-derivative term on the diagonal; it is
    # applied to every term here, so the Hessian is the derivative of the gradient it pairs with.
    i = wp.int32(wp.tid())
    start = points[i]
    samples = wp.zeros(shape=MLS_LISTED_SAMPLES, dtype=wp.int32)
    margin = MLS_LIST_MARGIN * reaches[i]
    listed, largest = list_samples(points, reaches, bvh_id, start, wp.vec3(), margin, samples)
    listed_at = wp.vec3()
    unit = power_of_two_below(wp.max(largest, reaches[i]))
    inverse_unit = wp.float32(1.0) / unit
    tolerance = MLS_PROJECTION_TOLERANCE * wp.float64(reaches[i] * inverse_unit)
    position = wp.vec3d()
    for _ in range(MLS_PROJECTION_ITERATIONS):
        listed, listed_at = list_samples_near(
            points,
            reaches,
            bvh_id,
            start,
            wp.vec3(position) * unit,
            margin,
            listed,
            listed_at,
            samples,
        )
        ok, potential, gradient, _sum_gw, _sum_w, _against, _refitted = rimls_potential(
            points,
            normals,
            inverse_radii,
            bvh_id,
            samples,
            listed,
            start,
            position,
            unit,
            inverse_unit,
        )
        if not ok:
            position = wp.vec3d()
            break
        position = position - wp.normalize(gradient) * potential
        if wp.abs(potential) <= tolerance:
            break
    listed, listed_at = list_samples_near(
        points, reaches, bvh_id, start, wp.vec3(position) * unit, margin, listed, listed_at, samples
    )
    ok, potential, gradient, sum_gw, sum_w, against, refitted = rimls_potential(
        points, normals, inverse_radii, bvh_id, samples, listed, start, position, unit, inverse_unit
    )
    if not ok or wp.length_sq(gradient) <= wp.float64(1e-16):
        write_no_principal_curvature(i, out_pd1, out_pd2, out_pv1, out_pv2)
        return
    # With ``g`` and ``h`` the weight's slope and bend and ``f`` the sample's plane at the position,
    # ``sum (f - value) (h p p^T - g I)`` and ``sum g n p^T``.
    diagonal = wp.vec3d()
    off = wp.vec3d()
    level = wp.float64(0.0)
    turn_0 = wp.vec3d()
    turn_1 = wp.vec3d()
    turn_2 = wp.vec3d()
    back = carried_vector(-position)
    lowered = carried(-potential)
    probe = start + wp.vec3(position) * unit
    query = wp.bvh_query_aabb(bvh_id, probe, probe)
    j = wp.int32(0)
    slot = wp.int32(0)
    while next_listed_sample(samples, listed, slot, j) or (
        listed > MLS_LISTED_SAMPLES and wp.bvh_query_next(query, j)
    ):
        p, _square, s, root = mls_sample(
            points[j], inverse_radii[j], start, back, unit, inverse_unit
        )
        if carried_high(root) > wp.float32(0.0):
            n = normals[j]
            bend = carried_product(s, carried_product(root, root))
            if refitted:
                bend = carried_product(bend, rimls_refit(n, against))
            g = carried_scaled(carried_product(bend, root), wp.float32(8.0))
            above = carried_sum(carried_scaled(offset_along(p, n), wp.float32(-1.0)), lowered)
            h = carried_product(
                carried(wp.float64(48.0)), carried_product(carried_product(bend, s), above)
            )
            p_diagonal, p_off = scaled_products(p, h)
            diagonal = add_carried_vectors(diagonal, p_diagonal)
            off = add_carried_vectors(off, p_off)
            level = add_carried_product(level, g, above)
            turn_0 = add_scaled_carrieds(turn_0, carried_product(g, p[0]), n)
            turn_1 = add_scaled_carrieds(turn_1, carried_product(g, p[1]), n)
            turn_2 = add_scaled_carrieds(turn_2, carried_product(g, p[2]), n)
    level = product_sum_value(level)
    turn = wp.matrix_from_rows(
        product_sum_values(turn_0), product_sum_values(turn_1), product_sum_values(turn_2)
    ) - wp.outer(sum_gw, gradient)
    hessian = (
        symmetric_matrix(
            product_sum_values(diagonal) - wp.vec3d(level, level, level), product_sum_values(off)
        )
        + turn
        + wp.transpose(turn)
    ) * (wp.float64(1.0) / sum_w)
    pd1, pd2, pv1, pv2 = implicit_principal_curvatures(gradient, hessian, inverse_unit)
    out_pd1[i] = pd1
    out_pd2[i] = pd2
    out_pv1[i] = pv1
    out_pv2[i] = pv2


def _declare_map_kernels() -> None:
    """
    Pre-declare this module's forking ``wp.map`` signatures so each builds one module, not three.

    See ``kernels/array.py::declare_map_signatures`` for why this exists, how the table was
    derived and what forks a ``wp.map`` module; only this module's *own* forking ops belong
    here (the shared builtins are declared there).
    """
    dense = map_probe
    declare_map_signatures([(angle_defect_rounded, (dense(wp.float64),), wp.float32)])


_declare_map_kernels()


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(ball_mean_curvature_tiled, (MEAN_CURVATURE_TILED_BLOCK_DIM,))
    declare_block_dims(ball_angle_defect_sum_together, (WARP_BALL_BLOCK_DIM,))


_declare_block_dims()
