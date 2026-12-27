import math
from typing import Any

import warp as wp

from ordito.constants import FLOAT32_INF_CONSTANT, TILE_1D, TOLERANCE_PLANAR_CONSTANT
from ordito.kernels.array import (
    UINT32_SIGN_BIT,
    RegisterBlockedTable,
    append_slot,
    declare_block_dims,
    ordered_item,
    to_vec3d,
    walk_item,
)
from ordito.kernels.predicates import any_perpendicular
from ordito.kernels.proximity import (
    box_diagonal_d,
    bvh_node_bound,
    bvh_node_index,
    bvh_node_is_leaf,
    bvh_primitive,
    bvh_root,
    closest_face_normal,
    closest_point_query_within,
    face_offset_d,
)
from ordito.kernels.ray import longest_ray_distance
from ordito.kernels.reduce import block_sum, minmax_vec3_chunk
from ordito.kernels.sample import GOLDEN_ANGLE, fibonacci_direction

wp.set_module_options({"enable_backward": False})

# Weighting of a ray inside the bundle. Passed as a warp-uniform kernel argument so both schemes
# share one compiled module.
WEIGHT_COSINE = wp.int32(0)  # Lambert's cosine law: the physical ambient integral
WEIGHT_UNIFORM = wp.int32(1)  # every direction counts once (libigl's convention)

# The Fibonacci lattice's step in azimuth, in turns (``sample.GOLDEN_ANGLE``).
GOLDEN_TURN = wp.float64(math.modf(float(GOLDEN_ANGLE) / math.tau)[0])

# Lanes per point for the bundle kernels below, which are launched with ``wp.launch_tiled`` -- one
# *block* per point, its lanes striding the ray bundle. One *thread* per point was the natural
# spelling and it starves the device: ``dim = n_points`` is a few thousand threads on a feature
# mesh, a small fraction of what an RTX-class GPU can hold, each walking 64-256 BVH queries in
# sequence. The block form measures several-fold faster with results bit-identical, by more the
# longer the ray bundle.
#
# 32 lanes measures the same as 64 to within noise; 256 loses on a short bundle, where most lanes
# then sit idle. The stride below is ``wp.block_dim()``, not this constant, so the same kernel is
# correct on the CPU device, where ``wp.launch_tiled`` runs one lane per block and
# ``wp.block_dim()`` reads 1: that lane covers every ray and the tile reductions return its own sum
# (the ``kernels/holes.py::fill_dp_span_tiled`` convention).
BUNDLE_BLOCK = 64


@wp.func
def bundle_limits(
    corners: wp.array[wp.float32], caller_max_t: wp.float32, offset_scale: wp.float64
) -> tuple[wp.float32, wp.float32]:
    # A ray bundle's ``(max_t, offset)``: the diagonal of the box enclosing the mesh and the
    # queries (``corners``, one packed box, upper corner negated), which bounds every hit and is
    # the ray length unless the caller gave a cap (``caller_max_t`` is NaN when not), and the
    # ray-origin offset, ``offset_scale`` of it. Formed in every block from the device buffer, so
    # neither is read back.
    diagonal = wp.float32(box_diagonal_d(corners, wp.int32(0)))
    max_t = wp.where(wp.isnan(caller_max_t), diagonal, caller_max_t)
    offset = wp.float32(offset_scale * wp.max(wp.float64(diagonal), wp.float64(1e-12)))
    return max_t, offset


@wp.func
def bundle_direction(
    local: wp.vec3, normal: wp.vec3, basis_x: wp.vec3, basis_y: wp.vec3
) -> wp.vec3:
    # Lift a direction given in the ``+z``-axis frame of a Fibonacci lattice into the frame whose
    # ``z`` is ``normal``. Keeping the lattice in one canonical frame and rotating it per point is
    # what lets every point share a single direction array while staying low-discrepancy -- folding
    # a whole-sphere lattice onto the normal's side (libigl's approach) would not.
    return basis_x * local[0] + basis_y * local[1] + normal * local[2]


@wp.func
def azimuth_rank(i: wp.int32, count: wp.int32) -> wp.int32:
    # The rank of direction ``i`` of a ``count``-point Fibonacci lattice by azimuth. Consecutive
    # lattice points lie a golden angle apart, so a warp taking 32 of them traces rays in every
    # direction; 32 consecutive by azimuth share a sector and most of their BVH walks: 0.89-0.92x
    # the bundle kernels at 256 rays on the scan meshes, 0.93-1.0x at 64. A quadratic count, over a
    # few hundred directions. A k-d split of the disc into patches of 32 was no faster.
    turn = wp.frac(wp.float64(i) * GOLDEN_TURN)
    rank = wp.int32(0)
    for j in range(count):
        other = wp.frac(wp.float64(j) * GOLDEN_TURN)
        if other < turn or (other == turn and j < i):
            rank += wp.int32(1)
    return rank


@wp.kernel
def bundle_setup(
    mesh_points: wp.array[wp.vec3],
    points: wp.array[wp.vec3],
    z_span: wp.float32,
    out_corners: wp.array[wp.float32],
    out_directions: wp.array[wp.vec3],
) -> None:
    # The two inputs every ray-bundle kernel takes, in one launch: the box of the mesh and the
    # query points (``reduce.minmax_vec3_pair_chunked``'s union form: its leading
    # ``chunks_1d(n_mesh) + chunks_1d(n_points)`` threads, folding into ``out_corners`` seeded
    # ``inf``), and the bundle's Fibonacci lattice over a band of height ``z_span``
    # (``sample.fibonacci_lattice``'s directions, bit for bit, in order of azimuth), one direction
    # a trailing thread.
    t = wp.int32(wp.tid())
    chunks_a = (mesh_points.shape[0] + TILE_1D - 1) // TILE_1D
    chunks = chunks_a + (points.shape[0] + TILE_1D - 1) // TILE_1D
    if t < chunks_a:
        minmax_vec3_chunk(mesh_points, t, out_corners, wp.int32(0))
    elif t < chunks:
        minmax_vec3_chunk(points, t - chunks_a, out_corners, wp.int32(0))
    else:
        r = t - chunks
        count = out_directions.shape[0]
        out_directions[azimuth_rank(r, count)] = fibonacci_direction(r, count, z_span)


@wp.kernel
def tangent_sphere_setup(
    mesh_id: wp.uint64,
    mesh_points: wp.array[wp.vec3],
    mesh_faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    out_corners: wp.array[wp.float32],
    out_normals: wp.array[wp.vec3],
) -> None:
    # The tangent-sphere passes' two boxes and, when ``out_normals`` is not length-zero, the query
    # normals in one launch: ``reduce.minmax_vec3_pair_chunked``'s side-by-side form (the mesh's
    # box 0, the points' box 1) from the leading ``chunks_1d(n_mesh) + chunks_1d(n_points)``
    # threads, then ``proximity.normals_at_closest_faces_computed``'s normal, unbounded, one
    # trailing thread a point.
    t = wp.int32(wp.tid())
    chunks_a = (mesh_points.shape[0] + TILE_1D - 1) // TILE_1D
    chunks = chunks_a + (points.shape[0] + TILE_1D - 1) // TILE_1D
    if t < chunks_a:
        minmax_vec3_chunk(mesh_points, t, out_corners, wp.int32(0))
    elif t < chunks:
        minmax_vec3_chunk(points, t - chunks_a, out_corners, wp.int32(1))
    else:
        i = t - chunks
        out_normals[i] = closest_face_normal(
            mesh_id, points[i], wp.float32(FLOAT32_INF_CONSTANT), mesh_points, mesh_faces
        )


@wp.func
def hemisphere_frame(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    i: wp.int32,
    offset: wp.float32,
    sign: wp.float32,
) -> tuple[wp.vec3, wp.vec3, wp.vec3, wp.vec3]:
    # The ray bundle's frame at point ``i``: ``(axis, basis_x, basis_y, origin)``, ready for
    # ``bundle_direction``. ``sign`` is ``+1`` for an outward hemisphere (occlusion, which asks what
    # the sky sees) and ``-1`` for an inward one (shape diameter, which asks how thick the solid
    # is); it flips the axis and steps the origin to the matching side of the surface.
    #
    # The *tangent* pair is built from the outward normal at both signs, deliberately. Crossing with
    # ``axis`` instead would flip ``basis_y``, mirroring the lattice about the ``x`` axis and
    # sending every ray somewhere else -- a change the parity tests would see and no reader would
    # have intended. Only the axis and the origin depend on ``sign``.
    normal = wp.normalize(normals[i])
    basis_x = any_perpendicular(normal)
    basis_y = wp.cross(normal, basis_x)
    axis = sign * normal
    return axis, basis_x, basis_y, points[i] + axis * offset


@wp.func
def bundle_ray(
    directions: wp.array[wp.vec3],
    r: wp.int32,
    weight_mode: wp.int32,
    axis: wp.vec3,
    basis_x: wp.vec3,
    basis_y: wp.vec3,
) -> tuple[wp.vec3, wp.float32]:
    # Ray ``r`` of a point's hemisphere bundle: its direction and weight. A hemisphere lattice has
    # ``local[2] == dot(direction, normal)`` by construction, so the cosine weight is already there
    # and needs no dot product. Shared by ``occlusion`` and ``obscurance``.
    local = directions[r]
    weight = wp.where(weight_mode == WEIGHT_COSINE, local[2], wp.float32(1.0))
    return bundle_direction(local, axis, basis_x, basis_y), weight


@wp.func
def any_hit_share(
    mesh_id: wp.uint64, origin: wp.vec3, direction: wp.vec3, max_t: wp.float32, tau: wp.float32
) -> wp.float32:
    # The share of a ray's weight that is blocked under binary occlusion, where a hit at any
    # distance blocks fully (``tau`` is unread). Only whether the ray is blocked matters, so this
    # is an any-hit query, which stops at the first hit rather than searching for the nearest:
    # 1.10-1.17x on the scan meshes, values identical.
    return wp.where(wp.mesh_query_ray_anyhit(mesh_id, origin, direction, max_t), 1.0, 0.0)


@wp.func
def attenuated_hit_share(
    mesh_id: wp.uint64, origin: wp.vec3, direction: wp.vec3, max_t: wp.float32, tau: wp.float32
) -> wp.float32:
    # The blocked share under Iones et al.'s volumetric obscurance (``tau > 0``): an occluder at
    # distance ``t`` contributes ``exp(-tau t)``, so a distant wall barely darkens the point.
    # Binary occlusion is the ``tau -> 0`` limit; this needs the nearest hit's distance.
    query = wp.mesh_query_ray(mesh_id, origin, direction, max_t)
    share = wp.float32(0.0)
    if query.result:
        share = wp.exp(-tau * query.t)
    return share


@wp.func
def blocked_fraction(
    share: wp.Function,
    i: wp.int32,
    t: wp.int32,
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    tau: wp.float32,
    weight_mode: wp.int32,
    corners: wp.array[wp.float32],
    caller_max_t: wp.float32,
    offset_scale: wp.float64,
    out_occlusion: wp.array[wp.float32],
) -> None:
    # Weighted fraction of point ``i``'s outward hemisphere bundle that is blocked, ``share`` (one
    # of the two above) saying how much of a ray's weight its hit blocks. Two kernels bind it, since
    # both queries behind a branch in one body lost 0.90x.
    #
    # One block per point, lanes striding the bundle (see ``BUNDLE_BLOCK``); each lane accumulates
    # its rays and one ``block_sum`` (a barrier, so every lane runs it) combines them.
    max_t, offset = bundle_limits(corners, caller_max_t, offset_scale)
    axis, basis_x, basis_y, origin = hemisphere_frame(points, normals, i, offset, wp.float32(1.0))
    total_weight = wp.float32(0.0)
    total_blocked = wp.float32(0.0)
    for r in range(t, directions.shape[0], wp.block_dim()):
        direction, weight = bundle_ray(directions, r, weight_mode, axis, basis_x, basis_y)
        total_weight += weight
        total_blocked += weight * share(mesh_id, origin, direction, max_t, tau)
    block = block_sum(wp.vec2(total_weight, total_blocked))
    if t == 0:
        out_occlusion[i] = wp.where(block[0] <= 0.0, wp.float32(0.0), block[1] / block[0])


@wp.kernel
def occlusion(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    tau: wp.float32,
    weight_mode: wp.int32,
    corners: wp.array[wp.float32],
    caller_max_t: wp.float32,
    offset_scale: wp.float64,
    out_occlusion: wp.array[wp.float32],
) -> None:
    # Binary ambient occlusion (``blocked_fraction``).
    i, t = wp.tid()
    blocked_fraction(
        any_hit_share, i, t, mesh_id, points, normals, directions, tau, weight_mode, corners,
        caller_max_t, offset_scale, out_occlusion,
    )  # fmt: skip


@wp.kernel
def obscurance(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    tau: wp.float32,
    weight_mode: wp.int32,
    corners: wp.array[wp.float32],
    caller_max_t: wp.float32,
    offset_scale: wp.float64,
    out_occlusion: wp.array[wp.float32],
) -> None:
    # Volumetric obscurance (``blocked_fraction``).
    i, t = wp.tid()
    blocked_fraction(
        attenuated_hit_share, i, t, mesh_id, points, normals, directions, tau, weight_mode, corners,
        caller_max_t, offset_scale, out_occlusion,
    )  # fmt: skip


# The point-major layout of the bundle kernels for large clouds: a block of ``POINT_MAJOR_BLOCK``
# lanes takes ``POINT_MAJOR_POINTS`` points that are consecutive in Morton order
# (``_common.space_filling_order``), lane ``t`` tracing point ``t % POINT_MAJOR_POINTS`` along ray
# group ``t // POINT_MAJOR_POINTS``, so a warp traces 32 neighbouring points along one lattice
# direction and their BVH walks share nodes. Per-point sums over the groups are one ``block_sum`` of
# a vector holding each lane's sums in its own point's slot (reading them off a lane-sized
# ``(groups, points)`` tile instead measured 0.89x / 0.87x at 64 / 256 rays on a 14 M-point scan).
# It pays only once the cloud is dense enough for 32 Morton neighbours to be close
# (``_OCCLUSION_POINT_MAJOR_FROM`` in ``ordito/visibility.py``); below that one block per point
# wins. Outward bundles only (occlusion, and obscurance at 0.86x / 0.96x a block per point at 64 /
# 256 rays on that scan): the same layout for ``shape_diameter``'s inward closest-hit bundle
# measured 0.65x the speed (a row of scratch per point, scattered stores) and 0.98x with the
# scratch ray-major; inward rays all cross the volume. CUDA only: the CPU device runs one lane per
# block, which this partition cannot cover.
POINT_MAJOR_POINTS = 32
POINT_MAJOR_BLOCK = 128
PointMajorSums = wp.types.vector(length=POINT_MAJOR_POINTS, dtype=wp.float32)


@wp.func
def blocked_fraction_point_major(
    share: wp.Function,
    block: wp.int32,
    t: wp.int32,
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    order: wp.array[wp.int32],
    directions: wp.array[wp.vec3],
    tau: wp.float32,
    weight_mode: wp.int32,
    corners: wp.array[wp.float32],
    caller_max_t: wp.float32,
    offset_scale: wp.float64,
    out_occlusion: wp.array[wp.float32],
) -> None:
    # ``blocked_fraction`` in the point-major layout (see ``POINT_MAJOR_POINTS``): the same rays and
    # the same ``share``, summed over a different lane partition, so a value can differ from
    # ``blocked_fraction``'s in its last bits. Launched ``dim=(ceil(n / POINT_MAJOR_POINTS),)`` at
    # ``POINT_MAJOR_BLOCK`` lanes; ``order`` is the Morton permutation.
    max_t, offset = bundle_limits(corners, caller_max_t, offset_scale)
    p = t % POINT_MAJOR_POINTS
    group = t // POINT_MAJOR_POINTS
    slot = block * POINT_MAJOR_POINTS + p
    total_weight = wp.float32(0.0)
    total_blocked = wp.float32(0.0)
    i = wp.int32(0)
    if slot < points.shape[0]:
        i = order[slot]
        axis, basis_x, basis_y, origin = hemisphere_frame(
            points, normals, i, offset, wp.float32(1.0)
        )
        groups = wp.block_dim() // POINT_MAJOR_POINTS
        for r in range(group, directions.shape[0], groups):
            direction, weight = bundle_ray(directions, r, weight_mode, axis, basis_x, basis_y)
            total_weight += weight
            total_blocked += weight * share(mesh_id, origin, direction, max_t, tau)
    weights = PointMajorSums()
    blocked = PointMajorSums()
    for k in range(POINT_MAJOR_POINTS):
        if k == p:
            weights[k] = total_weight
            blocked[k] = total_blocked
    weights = block_sum(weights)
    blocked = block_sum(blocked)
    if group == 0 and slot < points.shape[0]:
        out_occlusion[i] = wp.where(weights[p] <= 0.0, wp.float32(0.0), blocked[p] / weights[p])


@wp.kernel
def occlusion_point_major(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    order: wp.array[wp.int32],
    directions: wp.array[wp.vec3],
    tau: wp.float32,
    weight_mode: wp.int32,
    corners: wp.array[wp.float32],
    caller_max_t: wp.float32,
    offset_scale: wp.float64,
    out_occlusion: wp.array[wp.float32],
) -> None:
    # Binary ambient occlusion (``blocked_fraction_point_major``).
    i, t = wp.tid()
    blocked_fraction_point_major(
        any_hit_share, i, t, mesh_id, points, normals, order, directions, tau, weight_mode, corners,
        caller_max_t, offset_scale, out_occlusion,
    )  # fmt: skip


@wp.kernel
def obscurance_point_major(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    order: wp.array[wp.int32],
    directions: wp.array[wp.vec3],
    tau: wp.float32,
    weight_mode: wp.int32,
    corners: wp.array[wp.float32],
    caller_max_t: wp.float32,
    offset_scale: wp.float64,
    out_occlusion: wp.array[wp.float32],
) -> None:
    # Volumetric obscurance (``blocked_fraction_point_major``).
    i, t = wp.tid()
    blocked_fraction_point_major(
        attenuated_hit_share, i, t, mesh_id, points, normals, order, directions, tau, weight_mode,
        corners, caller_max_t, offset_scale, out_occlusion,
    )  # fmt: skip


@wp.kernel
def shape_diameter(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    corners: wp.array[wp.float32],
    caller_max_t: wp.float32,
    offset_scale: wp.float64,
    trim: wp.float32,
    first: wp.int32,
    scratch: wp.array2d[wp.float32],
    out_diameter: wp.array[wp.float32],
) -> None:
    # Shapira et al.'s shape diameter function: a cone of rays *into* the volume, and the
    # outlier-trimmed cosine-weighted mean of the distances they travel before leaving it.
    #
    # The trimming is what makes this robust rather than just a mean: near a concavity a handful of
    # rays escape through the opening or cross the whole model, and those few dominate an untrimmed
    # average. The pass structure is dictated by that -- distances go into ``scratch`` first,
    # because the second pass must revisit them against a mean and deviation the first pass had not
    # finished computing yet, and re-casting the rays instead would double the only expensive part.
    #
    # One block per point, lanes striding the bundle in both passes (see ``BUNDLE_BLOCK``); the
    # per-lane sums are combined block-wide, so every lane holds the same mean and deviation.
    #
    # The ``(n_points, n_rays)`` scratch is not the cost, though it is gigabytes on a large mesh
    # (15 GB at 14 M points and 256 rays): holding each lane's few distances in a register vector
    # instead (one unrolled kernel per rays-per-lane bucket) measured 0.97-0.98x on bunny, dragon
    # and lucy at 64 and 256 rays. Each lane writes and rereads its own contiguous slots, which
    # the cache absorbs; the traced rays are the cost. Its footprint is bounded by launching over
    # chunks of points from ``first``, ``scratch`` holding the chunk's rows (row ``c`` is point
    # ``first + c``); a point's result depends on its own rays alone, so the chunking changes no
    # value.
    c, t = wp.tid()
    i = first + c
    max_t, offset = bundle_limits(corners, caller_max_t, offset_scale)
    # Inward, so the bundle's axis is ``-normal`` and the origin steps *below* the surface.
    axis, basis_x, basis_y, origin = hemisphere_frame(points, normals, i, offset, wp.float32(-1.0))

    n_rays = directions.shape[0]
    total = wp.float32(0.0)
    total_sq = wp.float32(0.0)
    hits = wp.float32(0.0)
    for r in range(t, n_rays, wp.block_dim()):
        # How far the inward ray travels before leaving the volume, ``inf`` when it never does; the
        # ray started ``offset`` inside the surface, which the distance adds back.
        query = wp.mesh_query_ray(
            mesh_id, origin, bundle_direction(directions[r], axis, basis_x, basis_y), max_t
        )
        distance = wp.float32(wp.inf)
        if query.result:
            distance = offset + query.t
        if not wp.isinf(distance):
            total += distance
            total_sq += distance * distance
            hits += 1.0
        scratch[c, r] = distance
    # One block reduction of the three sums, so every lane holds the same mean and deviation.
    moments = block_sum(wp.vec3(total, total_sq, hits))
    total = moments[0]
    total_sq = moments[1]
    hits = moments[2]

    if hits == 0.0:
        if t == 0:
            out_diameter[i] = wp.inf  # an open surface with nothing on the other side
        return
    # The mean distance of the point's hits and their deviation.
    mean = total / hits
    deviation = wp.sqrt(wp.max(0.0, total_sq / hits - mean * mean))

    kept = wp.float32(0.0)
    weighted = wp.float32(0.0)
    for r in range(t, n_rays, wp.block_dim()):
        distance = scratch[c, r]
        # The trimming rule: a hit within ``trim`` deviations of the mean is kept.
        if not wp.isinf(distance) and wp.abs(distance - mean) <= trim * deviation:
            weight = directions[r][2]  # cosine of the angle from the cone axis
            kept += weight
            weighted += weight * distance
    trimmed = block_sum(wp.vec2(kept, weighted))
    kept = trimmed[0]
    weighted = trimmed[1]
    if t == 0:
        # ``kept <= 0``: every ray trimmed away (only possible at trim = 0), fall back to the mean.
        out_diameter[i] = wp.where(kept <= 0.0, mean, weighted / kept)


@wp.kernel
def longest_ray_along_normals(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    inward: wp.bool,
    max_t: wp.float32,
    planar_tol: wp.float32,
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_thickness: wp.array[wp.float32],
) -> None:
    # ``thickness(method="ray")``: the direction (the normal, negated when ``inward``) and
    # ``longest_ray``'s walk along it in one pass, so no direction buffer is written. The negation
    # is the value ``wp.neg`` gave and ``longest_ray_distance`` normalizes it as ``longest_ray``
    # does, so the hits are its own bit for bit on both devices. Forming the closest-face normal
    # in this thread too (``normals_at_closest_faces_computed``'s body, even behind a uniform
    # branch) moved 2-4 % of CUDA hits by an ulp or two, a code-generation effect the CPU device
    # does not show, so that stays its own launch. ``order`` is the queries' search order
    # (``_common.search_order``; empty for index order), which leaves every answer as it was.
    item = walk_item(wp.int32(wp.tid()), lanes)
    if item < 0:
        return
    i = ordered_item(order, item)
    normal = normals[i]
    direction = wp.where(inward, -normal, normal)
    out_thickness[i] = longest_ray_distance(mesh_id, points[i], direction, max_t, planar_tol)


@wp.func
def sphere_center(point: wp.vec3, normal: wp.vec3, radius: wp.float32) -> wp.vec3:
    if wp.isinf(radius) or wp.isnan(radius):
        return wp.vec3(wp.nan, wp.nan, wp.nan)
    return point + normal * radius


@wp.func
def tangent_sphere_radius(point: Any, normal: Any, touch: Any) -> tuple[Any, wp.bool]:
    # Radius of the sphere tangent at ``point`` (centre along ``normal``) that passes through
    # ``touch``, and whether it exists: the shared rule of the support seed and the shrink step,
    # which reject a vanishing denominator identically and differ only in what they keep instead.
    # Generic over the precision: the seed forms it in ``float32``, the shrink step in ``float64``.
    diff = touch - point
    denom = wp.dot(diff, normal) * type(diff[0])(2.0)
    if wp.abs(denom) < type(denom)(TOLERANCE_PLANAR_CONSTANT):
        return type(denom)(0.0), False
    return wp.length_sq(diff) / denom, True


@wp.func
def tangent_sphere_limits(
    corners: wp.array[wp.float32], threshold: wp.float64
) -> tuple[wp.float32, wp.float32]:
    # ``max_tangent_sphere``'s two scalars from its twelve-slot corner buffer (box 0 the mesh,
    # box 1 the queries): the query cap ``max_t``, the diagonal of the union of both boxes, and the
    # convergence threshold, ``threshold`` of the mesh's own diagonal. Formed in every thread from
    # the device buffer, so neither is read back; in ``float64`` and rounded once, as the host's
    # ``math.dist`` formed them.
    union_total = wp.float64(0.0)
    for axis in range(3):
        lower = wp.min(corners[axis], corners[6 + axis])
        upper = wp.max(-corners[3 + axis], -corners[9 + axis])
        extent = wp.float64(upper) - wp.float64(lower)
        union_total += extent * extent
    max_t = wp.float32(wp.sqrt(union_total))
    return max_t, wp.float32(threshold * box_diagonal_d(corners, wp.int32(0)))


@wp.func
def shrink_tangent_sphere(
    mesh_id: wp.uint64,
    p: wp.vec3,
    normal: wp.vec3,
    radius: wp.float32,
    center: wp.vec3,
    max_t: wp.float32,
    convergence_threshold: wp.float32,
    max_iter: wp.int32,
) -> tuple[wp.float32, wp.vec3]:
    # The shrinking-sphere iteration of one seeded sphere, to convergence or ``max_iter`` steps.
    # Every sphere shrinks independently of every other, so the whole loop runs in the query's
    # thread: no launch, convergence count or readback per round, and the state stays in
    # registers. A step that stops leaves the sphere as it returned it, which is where a round
    # launched over a converged lane left it.
    #
    # Declined (2026-11-12): one BVH walk shrinking the sphere in place against every face that
    # reaches into it (the spheres tangent at ``p`` are nested, so pruning stays sound). It finds
    # the least tangent radius over the faces, which is not this iteration's answer: where a face
    # incident to ``p`` rises above the tangent plane (a saddle or concave vertex) that least radius
    # tends to zero towards ``p``, and the iteration, whose closest-point query from a distant
    # centre never lands beside ``p``, stops at the gap tolerance well above it; the reference
    # implementations iterate as this does. Measured on 10 k queries: 35-45 % of radii moved, up
    # to 80 % relative, both ways; and the walk cost 1.4-2.4x the iteration on bunny and dragon (a
    # ``float64`` face test for every face the sphere's box meets; a ``float32`` plane prefilter
    # brought it to 1.04-1.8x, shells_8 0.3x).
    r = radius
    c = center
    for _step in range(max_iter):
        # One shrink: the closest point of the centre on the mesh, and the sphere tangent at ``p``
        # through it. A sphere that stops -- touching the surface, or with no tangent sphere --
        # keeps its radius and centre. The query and its miss convention are
        # ``proximity.closest_point_query``'s.
        #
        # ``p`` lies on the surface, so the centre's closest point is within ``r`` of it: the query
        # is asked within that first (``closest_point_query_within``), and again at ``max_t`` on a
        # miss (``p`` off the surface, or only sliver faces near it, which Warp skips).
        # Byte-identical, CUDA 0.87-0.91x a call on bunny and dragon, 0.96-0.99x on spheres whose
        # centre sees every face within the radius; CPU 0.92-1.00x.
        bound = r * wp.float32(1.001) + wp.float32(1e-5) * (max_t + wp.length(p))
        _nearest, distance, face = closest_point_query_within(mesh_id, c, bound, max_t)
        # Warp's query picks the face; everything after is ``float64``. The point Warp places on
        # the face is up to ~2e-5 off, above the tolerance the gap is tested against, and the
        # tangent radius divides by a dot product that cancels as the sphere closes in, so
        # ``float32`` there moved the answer by more than the convergence threshold. A miss (the
        # centre past ``max_t``) keeps the query's convention: the touch point is the centre
        # itself, which halves the radius.
        point_d = to_vec3d(p)
        normal_d = to_vec3d(normal)
        center_d = point_d + normal_d * wp.float64(r)
        touch = center_d
        gap = wp.abs(wp.float64(distance) - wp.length(center_d - point_d))
        if face >= 0:
            offset = face_offset_d(mesh_id, face, center_d)
            touch = center_d - offset
            gap = wp.abs(wp.length(offset) - wp.length(center_d - point_d))
        if gap < wp.float64(TOLERANCE_PLANAR_CONSTANT):
            break
        new_r, found = tangent_sphere_radius(point_d, normal_d, touch)
        if not found:
            break
        still_shrinking = wp.float64(r) - new_r >= wp.float64(convergence_threshold)
        r = wp.float32(new_r)
        c = sphere_center(p, normal, r)
        if not still_shrinking:
            break
    return r, c


@wp.kernel
def seed_tangent_spheres(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    sign: wp.float32,
    corners: wp.array[wp.float32],
    threshold: wp.float64,
    planar_tol: wp.float32,
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_ray_dirs: wp.array[wp.vec3],
    out_radii: wp.array[wp.float32],
    out_centers: wp.array[wp.vec3],
    out_not_converged: wp.array[wp.bool],
    out_support_indices: wp.array[wp.int32],
    out_n_support: wp.array[wp.int32],
) -> None:
    # ``max_tangent_sphere``'s seed, one thread per query: the ray direction, the longest ray along
    # it (``ray.longest_ray``'s ``longest_ray_distance``) and the sphere it seeds, each read only
    # at this thread's own index. A deferred query (its ray escapes) takes a slot of
    # ``out_support_indices`` from ``out_n_support[0]`` (``append_slot``, one atomic a warp):
    # arrival order, which nothing observes, since the support passes resolve each query on its
    # own and scatter by its index.
    #
    # The shrink is ``shrink_tangent_spheres``, not this thread's continuation: run in one kernel
    # with the ray walk it cost 1.1-1.6x device time on 10 k-160 k queries (the two walks' register
    # demand is the kernel's), against this split. ``order`` as ``longest_ray_along_normals``'s.
    item = walk_item(wp.int32(wp.tid()), lanes)
    if item < 0:
        return
    i = ordered_item(order, item)
    max_t, _convergence_threshold = tangent_sphere_limits(corners, threshold)
    point = points[i]
    # The unit ray direction ``sign * normalize(normal)``: scaling by ``+-1`` is exact, so the sign
    # costs no rounding.
    direction = sign * wp.normalize(normals[i])
    distance = longest_ray_distance(mesh_id, point, direction, max_t, planar_tol)
    # A finite longest-ray hit seeds the sphere directly; an escaped ray (inf distance) is deferred
    # to the support-point passes, which seed it from the vertex cloud's support point.
    radius = wp.float32(wp.inf)
    needs_support = wp.bool(True)
    if not wp.isinf(distance):
        radius = distance * wp.float32(0.5)
        needs_support = False
    center = sphere_center(point, direction, radius)
    out_ray_dirs[i] = direction
    out_radii[i] = radius
    out_centers[i] = center
    out_not_converged[i] = not needs_support
    if needs_support:
        out_support_indices[append_slot(out_n_support, 0)] = i


@wp.kernel
def shrink_tangent_spheres(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    corners: wp.array[wp.float32],
    threshold: wp.float64,
    max_iter: wp.int32,
    radius_scale: wp.float32,
    order: wp.array[wp.int32],
    lanes: wp.int32,
    not_converged: wp.array[wp.bool],
    radii: wp.array[wp.float32],
    centers: wp.array[wp.vec3],
) -> None:
    # Every seeded sphere's shrink to convergence or ``max_iter`` steps (``shrink_tangent_sphere``),
    # one thread per query and in place. ``radius_scale`` multiplies the radius as it is stored
    # (``2`` for a thickness, exact). ``order`` as ``longest_ray_along_normals``'s.
    item = walk_item(wp.int32(wp.tid()), lanes)
    if item < 0:
        return
    i = ordered_item(order, item)
    radius = radii[i]
    center = centers[i]
    if not_converged[i]:
        max_t, convergence_threshold = tangent_sphere_limits(corners, threshold)
        radius, center = shrink_tangent_sphere(
            mesh_id, points[i], normals[i], radius, center, max_t, convergence_threshold, max_iter
        )
        centers[i] = center
    radii[i] = radius * radius_scale


# Deferred queries one ``support_argmax_sliced`` thread may reduce together; a launch takes the
# widest ``RegisterBlockedTable.launch_shape`` allows, as ``kernels/points.hull_support_extremes``
# does.
SUPPORT_ARGMAX_WIDTHS = (4, 2, 1)


def _support_argmax_sliced_kernel(width: int) -> wp.Kernel:
    """Build ``support_argmax_sliced`` over ``width`` deferred queries per thread."""
    normals_t = wp.types.matrix(shape=(width, 3), dtype=wp.float32)
    best_t = wp.types.vector(length=width, dtype=wp.float32)
    index_t = wp.types.vector(length=width, dtype=wp.int32)

    def support_argmax_sliced(
        mesh_vertices: wp.array[wp.vec3],
        n_vertices: wp.int32,
        n_slices: wp.int32,
        normals: wp.array[wp.vec3],
        support_indices: wp.array[wp.int32],
        out_packed: wp.array[wp.uint64],
    ) -> None:
        # Support point of the vertex cloud per deferred query: argmax of dot(v, n). One thread per
        # (query, vertex slice) strides over the vertices, reduces its own running best into a
        # packed (projection, index) key, and commits one atomic; the packed key's ordering makes
        # atomic_max the global argmax with the lowest index as tie-break.
        #
        # `_sliced`, not `_tiled`, and the name is the contract: this is launched with a plain
        # `wp.launch` and must stay lane-free, because the threads partition the **outer** work --
        # the vertex cloud -- rather than a sequence one block owns, so there is no `wp.block_dim()`
        # to stride by. On the CPU device, where `wp.launch_tiled` runs one lane per block through
        # Warp 1.20, that lane would cover `1/block_dim` of the slice. See
        # `obscurance` above for the other side of the rule -- one block per point,
        # striding by `wp.block_dim()`, `wp.tile_sum` on both devices.
        #
        # Converting this to one block per deferred query is the same trade
        # `kernels/points.py::hull_support_extremes` records and it is **declined for the same
        # measured reason**: the slice dimension is what fills the device here, so the block form
        # leaves one block per query and loses badly once the cloud is large. `obscurance` above
        # qualified because it had no slice dimension at all.
        #
        # Thread ``(b, j)`` takes queries ``b * width ..`` over vertex slice ``j``: each vertex it
        # loads is projected onto every one of their normals from registers, so the cloud is
        # streamed once per ``width`` queries. Each query keeps its own running best in the same
        # vertex order, so the keys it commits are the one-query form's.
        b, j = wp.tid()
        n_queries = support_indices.shape[0]
        q0 = b * width
        # A slot past the last query repeats it; only the commit below skips it.
        query_normals = normals_t()
        for d in range(width):
            query_normals[d] = normals[support_indices[wp.min(q0 + d, n_queries - 1)]]
        best = best_t(-wp.inf)
        best_index = index_t()
        # A strict `>` already resolves a tie to the lowest index, because `idx` ascends: the first
        # occurrence of a repeated projection is the one that takes `best`, and every later equal
        # one fails the test. An explicit `idx < best_index` arm would be unreachable.
        for idx in range(j, n_vertices, n_slices):
            vertex = mesh_vertices[idx]
            for d in range(width):
                projection = wp.dot(vertex, query_normals[d])
                if projection > best[d]:
                    best[d] = projection
                    best_index[d] = idx
        # Each best is committed as an order-preserving float32 -> uint32 mapping of its
        # projection (sign bit set for non-negatives, all bits inverted for negatives) packed above
        # its bit-inverted index, so a single atomic_max selects the greatest projection with the
        # LOWEST index as the tie-break. Zero never occurs as a real packed value, so it doubles as
        # the "no candidate" sentinel.
        for d in range(width):
            if q0 + d < n_queries and not wp.isinf(best[d]):
                bits = wp.cast(best[d], wp.uint32)
                if bits & UINT32_SIGN_BIT != wp.uint32(0):
                    key = ~bits
                else:
                    key = bits | UINT32_SIGN_BIT
                packed = (wp.uint64(key) << wp.uint64(32)) | wp.uint64(~wp.uint32(best_index[d]))
                wp.atomic_max(out_packed, q0 + d, packed)

    return wp.kernel(support_argmax_sliced, name=f"support_argmax_sliced_{width}")


SUPPORT_ARGMAX_SLICED = RegisterBlockedTable(
    "support_argmax_sliced", _support_argmax_sliced_kernel, SUPPORT_ARGMAX_WIDTHS
)


@wp.func
def support_sphere(p: wp.vec3, n: wp.vec3, support: wp.vec3) -> tuple[wp.float32, wp.bool]:
    # The tangent sphere through a query's support point, as ``(radius, found)``. A support point
    # not above the tangent plane leaves no finite sphere, and nothing to shrink.
    radius = wp.float32(wp.inf)
    found = wp.bool(False)
    max_proj = wp.dot(support, n) - wp.dot(p, n)
    # `denom` is algebraically `2 * max_proj` (both are `2 * dot(support - p, n)`), so
    # ``tangent_sphere_radius``'s own guard looks redundant against this one -- it is not, on
    # float32: the two are computed by differently-associated expressions
    # (`dot(a, n) - dot(b, n)` here, `dot(a - b, n)` there), so they can disagree by a rounding
    # error this check already cleared. Keep both; do not "simplify" by reusing `max_proj` in
    # place of `denom`.
    if not (max_proj < TOLERANCE_PLANAR_CONSTANT):
        radius, found = tangent_sphere_radius(p, n, support)
        radius = wp.where(found, radius, wp.float32(wp.inf))
    return radius, found


@wp.kernel
def seed_support_spheres(
    mesh_vertices: wp.array[wp.vec3],
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    support_indices: wp.array[wp.int32],
    packed_support: wp.array[wp.uint64],
    out_radii: wp.array[wp.float32],
    out_centers: wp.array[wp.vec3],
    out_not_converged: wp.array[wp.bool],
) -> None:
    # Tail pass over the deferred subset: the support-point seed in place of the longest ray's,
    # scattered back into the full arrays by the query's index. The seed is the tangent sphere
    # (``support_sphere``) through the support point ``packed_support[q]`` names
    # (``support_argmax_sliced``'s key), if any.
    q = wp.int32(wp.tid())
    tid = support_indices[q]
    p = points[tid]
    n = normals[tid]
    packed = packed_support[q]
    radius = wp.float32(wp.inf)
    found = wp.bool(False)
    if packed != wp.uint64(0):
        best = wp.int32(~wp.uint32(packed & wp.uint64(0xFFFFFFFF)))
        radius, found = support_sphere(p, n, mesh_vertices[best])
    out_radii[tid] = radius
    out_not_converged[tid] = found
    out_centers[tid] = sphere_center(p, n, radius)


# Entries of the support walk's node stack: a depth-first walk holds one node a level, and no
# builder places a node below depth 32.
_SUPPORT_STACK = 64
_SupportStack = wp.types.vector(length=_SUPPORT_STACK, dtype=wp.int32)
_SupportBounds = wp.types.vector(length=_SUPPORT_STACK, dtype=wp.float32)

# The support walk's prune margin, relative to the magnitude of the terms: over the ``float32``
# rounding of a box's bound and of a vertex's projection together (three products and two sums).
_SUPPORT_SLACK = wp.float32(1e-6)


@wp.func
def support_bound(lower: wp.vec3, upper: wp.vec3, direction: wp.vec3) -> wp.float32:
    # An upper bound of the ``float32`` projection of every point of the box on ``direction``.
    at_lower = wp.cw_mul(lower, direction)
    at_upper = wp.cw_mul(upper, direction)
    top = wp.max(at_lower, at_upper)
    size = wp.max(wp.abs(at_lower), wp.abs(at_upper))
    return top[0] + top[1] + top[2] + _SUPPORT_SLACK * (size[0] + size[1] + size[2])


@wp.kernel
def seed_support_spheres_by_tree(
    mesh_id: wp.uint64,
    mesh_vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    support_indices: wp.array[wp.int32],
    max_visits: wp.int32,
    lanes: wp.int32,
    out_radii: wp.array[wp.float32],
    out_centers: wp.array[wp.vec3],
    out_not_converged: wp.array[wp.bool],
    out_left_indices: wp.array[wp.int32],
    out_n_left: wp.array[wp.int32],
) -> None:
    # ``support_argmax_sliced`` and ``seed_support_spheres`` for a deferred query, its support
    # point found by a branch-and-bound walk of the mesh's tree, the nearer-to-extreme child
    # first: the same vertex, the lowest index among equal projections, since a node is dropped
    # only when its bound is strictly below the best. The mesh must reference every vertex, or the
    # tree misses some the exhaustive pass sees. A query past ``max_visits`` nodes is listed
    # in ``out_left_indices`` (arrival order, which nothing observes) for that pass: a direction a
    # flat side of the mesh faces, where every vertex of the side ties and none can be dropped.
    q = walk_item(wp.int32(wp.tid()), lanes)
    if q < 0:
        return
    tid = support_indices[q]
    n = normals[tid]
    bvh = wp.mesh_get_bvh(mesh_id)
    stack = _SupportStack()
    bounds = _SupportBounds()
    root = bvh_root(bvh)
    stack[0] = root
    bounds[0] = support_bound(bvh_node_bound(bvh, root, 0), bvh_node_bound(bvh, root, 1), n)
    top = wp.int32(1)
    visits = wp.int32(0)
    best = wp.float32(-wp.inf)
    best_index = wp.int32(-1)
    while top > 0 and visits <= max_visits:
        top -= 1
        if bounds[top] < best:
            continue
        visits += 1
        node = stack[top]
        first = bvh_node_index(bvh, node, 0)
        second = bvh_node_index(bvh, node, 1)
        if bvh_node_is_leaf(bvh, node) != 0:
            for position in range(first, second):
                f = bvh_primitive(bvh, position)
                for corner in range(3):
                    v = faces[3 * f + corner]
                    projection = wp.dot(mesh_vertices[v], n)
                    if projection > best or (projection == best and v < best_index):
                        best = projection
                        best_index = v
            continue
        first_bound = support_bound(bvh_node_bound(bvh, first, 0), bvh_node_bound(bvh, first, 1), n)
        second_bound = support_bound(
            bvh_node_bound(bvh, second, 0), bvh_node_bound(bvh, second, 1), n
        )
        # The child reaching further is popped first.
        swap = first_bound > second_bound
        stack[top] = wp.where(swap, second, first)
        bounds[top] = wp.where(swap, second_bound, first_bound)
        stack[top + 1] = wp.where(swap, first, second)
        bounds[top + 1] = wp.where(swap, first_bound, second_bound)
        top += 2
    if visits > max_visits:
        out_left_indices[append_slot(out_n_left, 0)] = tid
        return
    p = points[tid]
    radius = wp.float32(wp.inf)
    found = wp.bool(False)
    if best_index >= 0 and not wp.isinf(best):
        radius, found = support_sphere(p, n, mesh_vertices[best_index])
    out_radii[tid] = radius
    out_not_converged[tid] = found
    out_centers[tid] = sphere_center(p, n, radius)


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (BUNDLE_BLOCK, POINT_MAJOR_BLOCK))


_declare_block_dims()
