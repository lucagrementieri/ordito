import math
from typing import Any

import warp as wp

from ordito.constants import FLOAT32_INF_CONSTANT, TILE_1D, UINT64_MAX_CONSTANT
from ordito.kernels.algorithms.connected_components import (
    boruvka_hook_parent,
    ecl_hook_pair_parity,
    forest_root,
)
from ordito.kernels.array import (
    LOOP_PROGRESS,
    LOOP_ROUND,
    RegisterBlockedTable,
    atomic_max_unless_above,
    atomic_min_unless_below,
    declare_block_dims,
    declare_lazy_kernels,
    declare_map_signatures,
    device_is_cpu,
    highest_bit64,
    leading_point,
    lowest_bit64,
    map_probe,
    map_probe_single,
    mat33_column,
    mat33d_column,
    ordered_double_bits,
    ordered_float_bits,
    pack_farthest_key,
    popcount32,
    popcount_below,
    scanned_count,
    table_row_entries,
    table_row_points,
    to_vec3,
    to_vec3d,
    unpack_ranked_index,
)
from ordito.kernels.grouping import hash_slot_words3, next_slot
from ordito.kernels.neighbors import (
    ACCEL_HASHGRID,
    WARP_BALL_BLOCK_DIM,
    WARP_BALL_POINTS,
    ball_cell_box,
    ball_cell_probe,
    ball_count_in_cells,
    ball_count_in_radius,
    in_ball,
    shared_ball_point,
    shared_ball_values,
    warp_ball_box,
    warp_ball_fill,
    warp_ball_item,
)
from ordito.kernels.predicates import (
    add_offset_product,
    plane_basis,
    point_plane_dot,
    product_sum_value,
    scaled_svd3,
    symmetric_eigen,
    triangle_normal,
)
from ordito.kernels.reduce import (
    ITEMS_PER_BLOCK_1D,
    block_chunk,
    block_chunk_1d,
    block_max,
    block_sum,
    fold_block_totals,
    last_atomic_block,
    last_ticket,
    last_ticket_matrix,
    last_ticket_vector,
    outer_sum_chunk,
    stage_block_total,
    store_block_total,
    store_block_total_divided,
    store_sum_and_count,
    sum_strided_rows,
    sync_block,
    warp_ballot,
    warp_broadcast,
    warp_broadcast_float,
    warp_broadcast_uint64,
    warp_broadcast_vec3,
    warp_lanes_max_nonnegative,
    warp_lowest_lane,
    write_block_value,
)

wp.set_module_options({"enable_backward": False})


@wp.func
def point_plane_distance(
    point: wp.vec3, plane_normal: wp.vec3, plane_origin: wp.vec3
) -> wp.float32:
    # Signed perpendicular distance: the shared unnormalized plane dot divided by the normal
    # length, so a non-unit ``plane_normal`` behaves like trimesh's reference. This is the only
    # caller that needs the division, so the dot stays the primitive.
    return point_plane_dot(point, plane_normal, plane_origin) / wp.length(plane_normal)


@wp.func
def is_in_half_space(point: wp.vec3, plane_normal: wp.vec3, plane_origin: wp.vec3) -> wp.bool:
    # Strictly on the normal's side, so a point exactly on the plane is excluded. Only the sign of
    # the dot matters, which is why this reads the unnormalized primitive rather than
    # ``point_plane_distance``: a non-unit normal cannot change the answer and the division cannot
    # change the sign, but it can turn a large dot into an infinity.
    return point_plane_dot(point, plane_normal, plane_origin) > 0.0


@wp.func
def centroid_from_sum(point_sum: wp.array[wp.vec3], n: wp.float32) -> wp.vec3:
    # ``point_sum[0] / n`` -- the same ``wp.div`` ``points.centroid``'s reproducible commit
    # applies, so a consumer reading the raw sum gets the centroid's exact bits -- and the zero
    # vector for a length-zero array, which is how the uncentred Gram matrix asks for no center.
    if point_sum.shape[0] == 0:
        return wp.vec3(0.0, 0.0, 0.0)
    return point_sum[0] / n


@wp.func
def chunk_point_sums(
    points: wp.array[wp.vec3],
    shift: wp.vec3,
    offset: wp.int32,
    remaining: wp.int32,
    lane: wp.int32,
    step: wp.int32,
) -> wp.spatial_vector:
    # One lane's share of a block chunk's point sum, and of the sum of the points less ``shift``:
    # points ``offset + lane``, ``+ step``, ... below ``offset + remaining``, packed in one vector
    # so a block folds both behind one barrier. ``point_sum`` reads the first half (the second
    # folds away) and ``centered_scatter`` both, so the centroid ``centered_scatter``'s fits
    # report is bit for bit the one ``point_sum`` gives.
    total = wp.vec3()
    shifted = wp.vec3()
    for k in range(lane, remaining, step):
        p = points[offset + k]
        total += p
        shifted += p - shift
    return wp.spatial_vector(total, shifted)


@wp.func
def spatial_head(v: wp.spatial_vector) -> wp.vec3:
    # The first three components of a packed pair of ``wp.vec3``s.
    return wp.vec3(v[0], v[1], v[2])


@wp.func
def spatial_tail(v: wp.spatial_vector) -> wp.vec3:
    # The last three components of a packed pair of ``wp.vec3``s.
    return wp.vec3(v[3], v[4], v[5])


@wp.kernel
def point_sum(
    points: wp.array[wp.vec3], divisor: wp.float32, stride: wp.int32, out_sum: wp.array[wp.vec3]
) -> None:
    # ``sum(points) / divisor`` for ``points.centroid`` (``divisor = n``) and the normals'
    # centroid orientation, as a reproducible block commit (``store_block_total_divided``): one
    # block per ``ITEMS_PER_BLOCK_1D`` points, lanes striding the block's own chunk by
    # ``wp.block_dim()``, so the one CPU lane walks it all.
    chunk, lane = wp.tid()
    offset, remaining = block_chunk_1d(points.shape[0], chunk)
    total = spatial_head(
        chunk_point_sums(points, wp.vec3(), offset, remaining, lane, wp.block_dim())
    )
    store_block_total_divided(chunk, lane, total, out_sum, 0, stride, last_ticket_vector, divisor)


# What ``centered_covariance``'s last block does with the summed matrix: nothing (the matrix is the
# answer), or one of the three fits, whose ``wp.svd3`` used to be a ``dim=1`` launch of its own.
SCATTER_ONLY = wp.int32(0)
SCATTER_FIT_LINE = wp.int32(1)
SCATTER_FIT_PLANE = wp.int32(2)
SCATTER_PRINCIPAL_AXES = wp.int32(3)


@wp.func
def write_scatter_fit(
    finish: wp.int32, m: wp.mat33, centroid: wp.vec3, out_frame: wp.array[wp.vec3]
) -> None:
    # The fit ``finish`` names, from the summed scatter matrix ``m`` about ``centroid``.
    if finish == SCATTER_FIT_LINE:
        # gram matrix of the (uncentred) points: M = sum_j outer(x_j, x_j)
        # the singular values / right singular vectors of M match the squared
        # singular values / right singular vectors of the (n, 3) point matrix.
        u, sigma, _v = scaled_svd3(m)
        # axis = sum_i S_i * rsv_i, where S_i = sqrt(sigma_i) are the point singular values and
        # the right singular vectors are the columns of u -- i.e. exactly the matrix-vector product
        # u * (S_0, S_1, S_2). ``wp.sqrt`` is scalar-only, so the weight vector is built
        # explicitly. A singular value that should be zero, two of three for points on one line, can
        # round to a negative one, whose root is no number.
        sigma = wp.max(sigma, wp.vec3(0.0, 0.0, 0.0))
        axis = u * wp.vec3(wp.sqrt(sigma[0]), wp.sqrt(sigma[1]), wp.sqrt(sigma[2]))
        out_frame[0] = wp.normalize(axis)
    elif finish == SCATTER_FIT_PLANE:
        # One output buffer rather than two, because both entries cross to the host together and a
        # readback costs far more than the row of it that is read: slot 0 is the normal, slot 1
        # the centroid, in the order ``fit_plane`` returns them.
        #
        # plane origin is the centroid of the point set; the covariance matrix of
        # the centred points was accumulated into m.
        u, _sigma, _v = scaled_svd3(m)
        # normal is the singular vector with the smallest singular value
        # (svd3 returns singular values in descending order: last column of u).
        out_frame[0] = wp.normalize(mat33_column(u, 2))
        out_frame[1] = centroid
    elif finish == SCATTER_PRINCIPAL_AXES:
        # One ``(5,)`` output buffer rather than three, because all three results cross to the
        # host together: rows 0-2 are the rotation's rows, row 3 the eigenvalues, row 4 the
        # centroid -- the order ``principal_axes`` returns them in. One readback of five rows is
        # several times cheaper than three readbacks of one.
        # ``wp.svd3`` returns singular values in descending order, so the columns of ``u`` are the
        # principal axes from widest to narrowest. The rows of the result are those axes, which is
        # the convention that makes ``rotation * p`` the coordinates of ``p`` in the principal
        # frame.
        u, sigma, _v = scaled_svd3(m)
        axis0 = wp.normalize(mat33_column(u, 0))
        axis1 = wp.normalize(mat33_column(u, 1))
        # Take the third axis from the cross product rather than from ``u``: that forces a proper
        # rotation (determinant +1) whatever sign convention the SVD chose, so the frame is always
        # right-handed and only the first two signs are free.
        axis2 = wp.cross(axis0, axis1)
        out_frame[0] = axis0
        out_frame[1] = axis1
        out_frame[2] = axis2
        out_frame[3] = sigma
        out_frame[4] = centroid


@wp.kernel
def scatter_fit(
    finish: wp.int32,
    scatter: wp.array[wp.mat33],
    point_sum: wp.array[wp.vec3],
    n: wp.float32,
    out_frame: wp.array[wp.vec3],
) -> None:
    # ``write_scatter_fit`` on a summed scatter matrix, one thread: the fit of a large
    # arrival-order scatter, whose blocks elect no last one (``centered_covariance``'s note).
    write_scatter_fit(finish, scatter[0], centroid_from_sum(point_sum, n), out_frame)


@wp.kernel
def centered_covariance(
    points: wp.array[wp.vec3],
    center: wp.array[wp.vec3],
    center_divisor: wp.float32,
    divisor: wp.float32,
    stride: wp.int32,
    finish: wp.int32,
    n_blocks: wp.int32,
    ticket: wp.array[wp.int32],
    out_cov: wp.array[wp.mat33],
    out_frame: wp.array[wp.vec3],
) -> None:
    # Scatter matrix C = sum_k outer(x_k - c, x_k - c) with ``c = center[0] / center_divisor``, so
    # a caller holding the point *sum* passes it with ``n`` and pays no division launch of its own
    # (``centroid_from_sum``), and a caller holding a centroid passes ``1.0``, which divides
    # exactly. A length-zero ``center`` is the zero center, i.e. the uncentred Gram matrix
    # G = sum_k outer(x_k, x_k).
    #
    # Stays in ``points`` rather than moving to ``reduce`` with the rest of the chunked-accumulate
    # family: the reusable half -- the tile skeleton and ``outer_sum_chunk`` -- is already in
    # ``reduce`` and imported from there, and what is left is a point-cloud statistic whose only
    # callers are ``points``' own ``gram_matrix`` / ``fit_line`` / ``centered_covariance`` about a
    # given centre (about the cloud's own centroid it is ``centered_scatter``). ``ordito.reduce``
    # is axis-parametrized array reductions in NumPy's vocabulary; a mat33 of second moments is not
    # one of those (the machinery half outranks the subject half).
    #
    # Launched ``wp.launch_tiled(dim=blocks_1d(n), block_dim=TILE_1D)``: one block per
    # ``ITEMS_PER_BLOCK_1D`` points, lanes striding that block's own chunk, nine ``wp.tile_sum``
    # tree reductions, one ``wp.mat33`` row per block that the last block adds in a fixed order
    # (``store_block_total_divided``; one atomic per block made the answer's last bits move on
    # CUDA).
    #
    # **The redundant lane arithmetic is not the cost -- the block count is**, the same finding as
    # ``registration.accumulate_procrustes_moments``: what costs is one add per block on each of
    # nine hot addresses, so the lever is the fold width. Flat at small ``n``, an order of magnitude
    # at a million points. Nine reductions is the cheapest accumulator in this family to amortize,
    # which is why it turns over sooner than the 25- and 43-slot ``registration`` pair. The tree is
    # also the more accurate of the two, by about an order of magnitude at large ``n``.
    #
    # No ``prefers_tiled_reduction`` branch, for this reason:
    # the lanes partition a chunk the block already owns and stride by ``wp.block_dim()``, which
    # reads 1 on CPU. ``metrics.chamfer_nn_term_tiled`` needs a device pair because *its* lanes
    # partition the outer work at a constant stride; this is the other form.
    #
    # ``finish`` other than ``SCATTER_ONLY`` has the block that completes the sum also run the fit
    # on it (``write_scatter_fit``), so a fit is this launch and its centre's. The reproducible
    # commit already has that block (the one that folds the rows); the arrival-order one, which
    # passes a one-slot zeroed ``ticket``, gets it from that: each block adds its fold, fences and
    # draws one integer ticket, and the last reads the total the other blocks' atomics have
    # finished. A matrix-valued ticket (``take_ticket`` on ``out_cov``) would be nine more atomics
    # a block on one address, which at a million points cost more than the launch it saves.
    chunk, lane = wp.tid()
    offset, remaining = block_chunk_1d(points.shape[0], chunk)
    if remaining <= 0:
        return

    m = outer_sum_chunk(
        points, centroid_from_sum(center, center_divisor), offset, remaining, lane, wp.block_dim()
    )

    # Block-collective, so it runs outside the ``lane == 0`` guard. ``divisor`` scales the result
    # (``covariance``'s ``n - ddof``; ``1.0``, which divides exactly, for the scatter and Gram
    # matrices).
    if finish == SCATTER_ONLY:
        store_block_total_divided(chunk, lane, m, out_cov, 0, stride, last_ticket_matrix, divisor)
        return
    folded = block_sum(m)
    zero = wp.mat33()
    if ticket.shape[0] > 0:
        if lane == 0:
            wp.atomic_add(out_cov, 0, folded)
        if last_atomic_block(lane, ticket, n_blocks) != 0:
            if lane == 0:
                write_scatter_fit(
                    finish, out_cov[0], centroid_from_sum(center, center_divisor), out_frame
                )
        return
    if (
        stage_block_total(chunk, lane, folded, out_cov, 0, stride, n_blocks, last_ticket_matrix)
        != 0
    ):
        grand = fold_block_totals(lane, out_cov, 0, stride, n_blocks, zero) / divisor
        write_block_value(lane, out_cov, 0, stride, grand)
        if lane == 0:
            write_scatter_fit(finish, grand, centroid_from_sum(center, center_divisor), out_frame)


@wp.kernel
def centered_scatter(
    points: wp.array[wp.vec3],
    divisor: wp.float32,
    finish: wp.int32,
    ticket: wp.array[wp.int32],
    block_sums: wp.array[wp.spatial_vector],
    block_scatters: wp.array[wp.mat33],
    out_cov: wp.array[wp.mat33],
    out_frame: wp.array[wp.vec3],
) -> None:
    # The scatter matrix about the cloud's own centroid in one launch: ``centered_covariance``
    # needs its centre before it starts, a ``point_sum`` launch of its own. Here each block centres
    # its chunk on the chunk's own mean (``chunk_point_sums`` then ``outer_sum_chunk``, two block
    # folds) and stores its sums and scatter in its rows; the block drawing the last ``int32``
    # ticket merges them and writes ``scatter / divisor`` to
    # ``out_cov[0]`` (``finish == SCATTER_ONLY``) or the fit ``finish`` names to ``out_frame``.
    # The rows are added in a fixed order under either ``ordito.config`` setting: the merge is not
    # a sum an ``atomic_add`` could form. The shared shift is the first point. ``ticket`` arrives
    # zeroed. Launched like ``centered_covariance`` (``launch_tiled``, ``blocks_1d(n)`` blocks of
    # ``TILE_1D`` lanes).
    chunk, lane = wp.tid()
    n = points.shape[0]
    offset, remaining = block_chunk_1d(n, chunk)
    step = wp.block_dim()
    shift = points[0]
    sums = block_sum(chunk_point_sums(points, shift, offset, remaining, lane, step))
    chunk_mean = shift + spatial_tail(sums) / wp.float32(remaining)
    scatter = block_sum(outer_sum_chunk(points, chunk_mean, offset, remaining, lane, step))
    if lane == 0:
        block_sums[chunk] = sums
        block_scatters[chunk] = scatter
    if last_atomic_block(lane, ticket, block_sums.shape[0]) == 0:
        return
    # The last block's merge of the rows (Chan, Golub and LeVeque's pairwise update, all pairs at
    # once): the point sum ``S``, and the scatter about the mean ``m`` as
    # ``sum_b M_b + n_b (m_b - m)(m_b - m)^T``, block ``b`` holding ``n_b`` points with mean
    # ``m_b`` and scatter ``M_b`` about it. Every term is positive semi-definite, so nothing
    # cancels: as accurate as centring every point on ``m``, without the pass that finds ``m``
    # first. ``m_b - m`` is formed from the sums of the points less the shared shift (each row's
    # second half), whose rounding is relative to the cloud's extent: from the raw sums it is
    # relative to the cloud's distance from the origin, and cost a cloud centred at 1e3 six times
    # the error. The raw sums are added as ``fold_block_totals`` adds ``point_sum``'s, in the same
    # fixed order, so ``S`` repeats ``point_sum``'s bits.
    n_blocks = block_sums.shape[0]
    all_sums = block_sum(sum_strided_rows(lane, block_sums, 0, 1, n_blocks, wp.spatial_vector()))
    mean = spatial_tail(all_sums) / wp.float32(n)
    between = wp.mat33()
    for b in range(lane, n_blocks, wp.block_dim()):
        count = wp.float32(wp.min(n - b * ITEMS_PER_BLOCK_1D, ITEMS_PER_BLOCK_1D))
        d = spatial_tail(block_sums[b]) / count - mean
        between += count * wp.outer(d, d)
    within = sum_strided_rows(lane, block_scatters, 0, 1, n_blocks, wp.mat33())
    total = spatial_head(all_sums)
    m = block_sum(within) + block_sum(between)
    if lane == 0:
        if finish == SCATTER_ONLY:
            out_cov[0] = m / divisor
        else:
            write_scatter_fit(finish, m, total / wp.float32(n), out_frame)


# Orientation modes for estimate_point_normals (mirror Open3D's orient methods).
@wp.func
def neighborhood_mean_and_scatter(
    points: wp.array[wp.vec3], neighbor_idx: wp.array2d[wp.int32], v: wp.int32
) -> tuple[wp.vec3, wp.mat33, wp.float32]:
    # Mean, scatter ``sum (p - mean) (p - mean)^T`` and count of row ``v``'s valid entries (``-1``
    # slots skipped), two passes so the scatter is centred before it is summed. A self-query row
    # holds the point itself once, which counts like any neighbour. Shared by every per-point
    # neighbourhood fit: ``estimate_point_normals``, ``point_covariances``, ``point_frames``.
    steps = (neighbor_idx.shape[1] + 3) // 4
    mean = wp.vec3(0.0, 0.0, 0.0)
    count = wp.float32(0.0)
    for step in range(steps):
        nbs, near = table_row_points(points, neighbor_idx, v, step)
        for i in range(4):
            if nbs[i] >= 0:
                mean += near[i]
                count += 1.0
    scatter = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if count > 0.0:
        mean = mean / count
        for step in range(steps):
            nbs, near = table_row_points(points, neighbor_idx, v, step)
            for i in range(4):
                if nbs[i] >= 0:
                    e = near[i] - mean
                    scatter += wp.outer(e, e)
    return mean, scatter, count


@wp.func
def positive_offset_counts(
    points: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    v: wp.int32,
    first: wp.vec3,
    second: wp.vec3,
) -> tuple[wp.float32, wp.float32]:
    # How many of row ``v``'s offsets from the point project strictly positively onto each of two
    # directions, in one walk of the row.
    p = points[v]
    on_first = wp.float32(0.0)
    on_second = wp.float32(0.0)
    for step in range((neighbor_idx.shape[1] + 3) // 4):
        nbs, near = table_row_points(points, neighbor_idx, v, step)
        for i in range(4):
            if nbs[i] >= 0:
                offset = near[i] - p
                on_first += wp.where(wp.dot(first, offset) > 0.0, 1.0, 0.0)
                on_second += wp.where(wp.dot(second, offset) > 0.0, 1.0, 0.0)
    return on_first, on_second


@wp.func
def shot_oriented(
    points: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    v: wp.int32,
    direction: wp.vec3,
    count: wp.float32,
) -> wp.vec3:
    # Tombari, Salti and Di Stefano's SHOT rule, as pytorch3d's ``disambiguate_directions``
    # applies it: keep ``direction`` when at least half of row ``v``'s ``count`` valid offsets from
    # the point project strictly positively onto it, flip it otherwise, so it points to the side the
    # neighbours bulge toward. The point itself, in a self-query row, counts toward the half and
    # never as positive. Shared by the normal (``estimate_point_normals``) and both signed axes of
    # ``point_frames``.
    positive, _same = positive_offset_counts(points, neighbor_idx, v, direction, direction)
    return wp.where(positive < 0.5 * count, -direction, direction)


ORIENT_CENTROID = wp.int32(0)  # outward from the cloud centroid (the default)
ORIENT_DIRECTION = wp.int32(1)  # align with a fixed direction
ORIENT_CAMERA = wp.int32(2)  # point toward a camera location
ORIENT_NEIGHBORS = wp.int32(3)  # toward at least half the neighbours (SHOT)


@wp.kernel
def estimate_point_normals(
    points: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    point_sum: wp.array[wp.vec3],
    n_points: wp.float32,
    orient_mode: wp.int32,
    orient_reference: wp.vec3,
    out_normals: wp.array[wp.vec3],
) -> None:
    # Per-point normal = eigenvector of the smallest eigenvalue of the neighbourhood
    # covariance (the same choice Open3D's FastEigen3x3 makes).
    #
    # ``neighbor_idx``'s shape is validated by the caller, but a value ``>= points.shape[0]`` is
    # not -- indexing ``points[nb]`` below then reads out of bounds with no exception on CUDA and
    # corrupts the host heap on CPU. Every in-repo caller
    # (``points.estimate_normals``) builds this table from a *self*-query
    # (``query_nearest(points, points, k)``), which can only ever produce an in-range index or the
    # documented ``-1`` sentinel already handled below, so the gap is latent rather than
    # demonstrated. A guard would cost an unconditional device-wide min/max reduction over the
    # whole table on every call, to protect against an input shape nothing currently constructs --
    # a speculative generality best left unbuilt. Revisit if a
    # caller ever builds an asymmetric ``neighbor_idx`` (e.g. from
    # ``query_nearest(other_cloud, points, k)``) for this kernel.
    v = wp.int32(wp.tid())

    # Local neighbourhood mean over the valid entries of the table. A self-query table
    # contains the point itself once, so it is naturally included (matching Open3D KNN).
    _mean, cov, count = neighborhood_mean_and_scatter(points, neighbor_idx, v)
    if count < 2.0:
        out_normals[v] = wp.vec3(0.0, 0.0, 1.0)  # too few neighbours (Open3D fallback)
        return

    if wp.ddot(cov, cov) <= 0.0:
        out_normals[v] = wp.vec3(0.0, 0.0, 1.0)  # coincident neighbours (zero covariance)
        return

    axes, _spread = symmetric_eigen(cov)
    normal = wp.normalize(mat33_column(axes, 2))

    if orient_mode == ORIENT_NEIGHBORS:
        out_normals[v] = shot_oriented(points, neighbor_idx, v, normal, count)
        return

    # Orientation: flip so the normal points along a per-point reference vector.
    ref = wp.vec3(0.0, 0.0, 0.0)
    if orient_mode == ORIENT_CENTROID:
        # Outward from the cloud centroid (star-shaped assumption). ``point_sum`` is only read in
        # this mode; the others pass a null array.
        ref = points[v] - centroid_from_sum(point_sum, n_points)
    elif orient_mode == ORIENT_DIRECTION:
        ref = orient_reference
    else:
        ref = orient_reference - points[v]  # toward the camera location
    if wp.dot(normal, ref) < 0.0:
        normal = -normal
    out_normals[v] = normal


# Fewer valid entries than this and a row's covariance is the identity, as Open3D's
# ``EstimatePerPointCovariances`` gives it: two points span no plane.
MIN_COVARIANCE_NEIGHBORS = 3


@wp.kernel
def point_covariances(
    points: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    out_covariances: wp.array[wp.mat33],
) -> None:
    # Each row's population covariance (the scatter over the count, Open3D's ``ComputeCovariance``
    # and pytorch3d's ``get_point_covariances``), or the identity below the floor.
    v = wp.int32(wp.tid())
    _mean, scatter, count = neighborhood_mean_and_scatter(points, neighbor_idx, v)
    if count < wp.float32(MIN_COVARIANCE_NEIGHBORS):
        out_covariances[v] = wp.identity(n=3, dtype=wp.float32)
        return
    out_covariances[v] = scatter / count


@wp.kernel
def point_frames(
    points: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    out_frames: wp.array[wp.mat33],
    out_eigenvalues: wp.array[wp.vec3],
) -> None:
    # The covariance's eigenvectors as rows, widest first (``points.principal_axes``' layout), the
    # first and last signed by the SHOT rule and the middle their cross product, so the frame is a
    # proper rotation; the eigenvalues descending. pytorch3d's
    # ``estimate_pointcloud_local_coord_frames(disambiguate_directions=True)`` signs the same two
    # axes the same way and takes the middle as ``normal x major``, which is this middle row.
    v = wp.int32(wp.tid())
    _mean, scatter, count = neighborhood_mean_and_scatter(points, neighbor_idx, v)
    if count < wp.float32(MIN_COVARIANCE_NEIGHBORS):
        out_frames[v] = wp.identity(n=3, dtype=wp.float32)
        out_eigenvalues[v] = wp.vec3(0.0, 0.0, 0.0)
        return
    # The matrix in ``float64``: in ``float32`` the congruence of ``symmetric_eigen`` rounds as much
    # as the covariance did, and the eigenvalues are compared at ``1e-5``.
    axes, spread = symmetric_eigen(wp.mat33d(scatter / count))
    major = wp.normalize(to_vec3(mat33d_column(axes, 0)))
    normal = wp.normalize(to_vec3(mat33d_column(axes, 2)))
    on_major, on_normal = positive_offset_counts(points, neighbor_idx, v, major, normal)
    major = wp.where(on_major < 0.5 * count, -major, major)
    normal = wp.where(on_normal < 0.5 * count, -normal, normal)
    out_frames[v] = wp.matrix_from_rows(major, wp.cross(normal, major), normal)
    out_eigenvalues[v] = to_vec3(spread)


# --- Local Delaunay stars: geometry-central's point-cloud triangulation ---
#
# ``points.local_triangulation`` and ``heat.PointCloudHeatSolver`` port geometry-central's
# ``PointPositionGeometry`` (``potpourri3d.PointCloudLocalTriangulation`` and
# ``PointCloudHeatSolver``): each point's ``k`` nearest others, a normal from their offsets, a
# tangent frame from the normal, and the point's star in its local Delaunay triangulation of the
# offsets projected onto that frame. Everything is formed in ``float64``, as the reference does;
# the drop loop's tests are decided in ``float32`` only where a bound proves the ``float64`` sign
# (``star_drop_filtered``).

# The neighbours a star's scratch rows hold: ``points.local_triangulation`` refuses a wider
# table. geometry-central takes 30.
LOCAL_TRIANGULATION_MAX_NEIGHBORS = 64
# geometry-central's ``DEGENERATE_THRESH``, in units of the neighbourhood's radius: a neighbour
# this close to the point is pushed out to ten times it, and of two neighbours this close to one
# direction the farther is dropped.
STAR_DEGENERATE = wp.float64(1e-7)
# The angle a neighbour on the point itself sorts at, ahead of every real angle, and is dropped.
STAR_BAD_ANGLE = wp.float64(-777.0)
STAR_TWO_PI = wp.float64(2.0 * math.pi)


@wp.func
def cloud_neighbor(
    neighbor_idx: wp.array2d[wp.int32], row: wp.int32, p: wp.int32, j: wp.int32, kept: wp.int32
) -> wp.int32:
    # Entry ``j`` of ``row``, point ``p``'s self-query row, as geometry-central's
    # ``kNearestNeighbors`` keeps it, ``kept`` entries already kept: the point itself is skipped
    # wherever it sits, and with it absent (a duplicate took its slot) the row's last neighbour is
    # dropped, so a row of ``m`` slots keeps at most ``m - 1``. ``-1`` for a slot not kept. The
    # stars read row ``p`` of the cloud's table; the log map's seed (``heat.seed_cloud_log_map``)
    # the one row it queried for its source.
    q = neighbor_idx[row, j]
    if q < 0 or q == p or kept >= neighbor_idx.shape[1] - 1:
        return wp.int32(-1)
    return q


@wp.func
def cloud_frame(
    points: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    normals: wp.array[wp.vec3],
    p: wp.int32,
) -> tuple[wp.vec3d, wp.vec3d, wp.vec3d]:
    # Point ``p``'s tangent frame ``(basis_x, basis_y, normal)``: its unit normal and
    # geometry-central's ``buildTangentBasis`` of it (``predicates.plane_basis``, ``basis_y``
    # normalized as the reference normalizes it). Shared by the stars and the heat solver's frames
    # (``heat.point_cloud_frames``), so the stars are built in the frames the solver reports.
    #
    # The normal is the caller's, when ``normals`` is not empty, else geometry-central's -- the
    # smallest left singular vector of the neighbours' offsets from the point, uncentred -- signed
    # by the SHOT rule (``shot_oriented``), where the reference's sign is whatever its SVD returns.
    normal = wp.vec3d()
    if normals.shape[0] > 0:
        normal = wp.normalize(wp.vec3d(normals[p]))
    else:
        # The scatter's upper triangle, six products a neighbour (``add_offset_product``), over the
        # entries ``cloud_neighbor`` keeps.
        here = points[p]
        xx = wp.float64(0.0)
        xy = wp.float64(0.0)
        xz = wp.float64(0.0)
        yy = wp.float64(0.0)
        yz = wp.float64(0.0)
        zz = wp.float64(0.0)
        kept = wp.int32(0)
        valid = wp.float32(0.0)
        for step in range((neighbor_idx.shape[1] + 3) // 4):
            nbs, near = table_row_points(points, neighbor_idx, p, step)
            for i in range(4):
                valid += wp.where(nbs[i] >= 0, 1.0, 0.0)
                if nbs[i] >= 0 and nbs[i] != p and kept < neighbor_idx.shape[1] - 1:
                    kept += 1
                    there = near[i]
                    xx = add_offset_product(xx, there[0], here[0], there[0], here[0])
                    xy = add_offset_product(xy, there[0], here[0], there[1], here[1])
                    xz = add_offset_product(xz, there[0], here[0], there[2], here[2])
                    yy = add_offset_product(yy, there[1], here[1], there[1], here[1])
                    yz = add_offset_product(yz, there[1], here[1], there[2], here[2])
                    zz = add_offset_product(zz, there[2], here[2], there[2], here[2])
        sxy = product_sum_value(xy)
        sxz = product_sum_value(xz)
        syz = product_sum_value(yz)
        axes, _spread = symmetric_eigen(
            wp.mat33d(
                product_sum_value(xx), sxy, sxz,
                sxy, product_sum_value(yy), syz,
                sxz, syz, product_sum_value(zz),
            )
        )  # fmt: skip
        unsigned = wp.normalize(mat33d_column(axes, 2))
        signed = shot_oriented(points, neighbor_idx, p, to_vec3(unsigned), valid)
        normal = wp.where(wp.dot(to_vec3d(signed), unsigned) < wp.float64(0.0), -unsigned, unsigned)
    basis_x, basis_y = plane_basis(normal)
    return basis_x, wp.normalize(basis_y), normal


@wp.kernel(enable_backward=False)
def cloud_frames(
    points: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    normals: wp.array[wp.vec3],
    out_frames: wp.array2d[wp.vec3d],
) -> None:
    # Each point's tangent frame (``cloud_frame``) as ``float64`` rows ``(basis_x, basis_y,
    # normal)``, the frames the stars are built in. A pass of its own: the frame is
    # one long ``float64`` chain a point, which a warp-a-point star kernel would run on every lane
    # (masked lanes still issue it: twice the thread-a-point pass on 2 562 points).
    p = wp.int32(wp.tid())
    basis_x, basis_y, normal = cloud_frame(points, neighbor_idx, normals, p)
    out_frames[p, 0] = basis_x
    out_frames[p, 1] = basis_y
    out_frames[p, 2] = normal


@wp.func
def star_offset(
    points: wp.array[wp.vec3], frames: wp.array2d[wp.vec3d], p: wp.int32, q: wp.int32
) -> tuple[wp.float64, wp.float64]:
    # Neighbour ``q``'s offset from point ``p`` projected onto the normal's plane, in ``p``'s
    # tangent frame.
    normal = frames[p, 2]
    offset = wp.vec3d(points[q]) - wp.vec3d(points[p])
    offset = offset - wp.dot(offset, normal) * normal
    return wp.dot(frames[p, 0], offset), wp.dot(frames[p, 1], offset)


@wp.func
def star_slot(
    x: wp.float64, y: wp.float64, slot: wp.int32, m: wp.int32, near: wp.float64
) -> tuple[wp.float64, wp.float64, wp.float64, wp.uint64]:
    # Slot ``slot`` of ``m`` kept neighbours at tangent offset ``(x, y)``: the offset, pushed out
    # along its direction (or one spread by the slot) to its own radius when within ``near`` of
    # the point, so neighbours on the point are not cocircular; its length; and its polar angle
    # as an ``ordered_double_bits`` key (``STAR_BAD_ANGLE`` when not finite), which orders and ties
    # as the angles do and compares on the integer units, not the ``float64`` pipe.
    length = wp.sqrt(x * x + y * y)
    px = x
    py = y
    if length < near:
        dx = x / length
        dy = y / length
        if not (wp.isfinite(dx) and wp.isfinite(dy)):
            theta = STAR_TWO_PI * wp.float64(slot) / wp.float64(m)
            dx = wp.cos(theta)
            dy = wp.sin(theta)
        radius = (wp.float64(1.0) + wp.float64(slot) / wp.float64(m)) * near * wp.float64(10.0)
        px = radius * dx
        py = radius * dy
        length = wp.sqrt(px * px + py * py)
    angle = wp.atan2(py / length, px / length)
    key = ordered_double_bits(wp.where(wp.isfinite(angle), angle, STAR_BAD_ANGLE))
    return px, py, length, key


# ``a * b - c * d`` and ``a * b + c * d`` with both products rounded, as the CPU forms them: nvcc
# otherwise fuses one product into the sum, and which one it picks follows the code around it,
# so a duplicated neighbour's cross product with its twin (exactly zero, rounded or not) came out
# a rounding error of either sign by kernel shape and the star kept or dropped the sliver between
# them by it.
_ROUNDED_PRODUCT_DIFFERENCE = """
#if defined(__CUDA_ARCH__)
return __dsub_rn(__dmul_rn(a, b), __dmul_rn(c, d));
#else
const double left = a * b;
const double right = c * d;
return left - right;
#endif
"""

_ROUNDED_PRODUCT_SUM = """
#if defined(__CUDA_ARCH__)
return __dadd_rn(__dmul_rn(a, b), __dmul_rn(c, d));
#else
const double left = a * b;
const double right = c * d;
return left + right;
#endif
"""


@wp.func_native(_ROUNDED_PRODUCT_DIFFERENCE)
def rounded_product_difference(
    a: wp.float64, b: wp.float64, c: wp.float64, d: wp.float64
) -> wp.float64: ...


@wp.func_native(_ROUNDED_PRODUCT_SUM)
def rounded_product_sum(
    a: wp.float64, b: wp.float64, c: wp.float64, d: wp.float64
) -> wp.float64: ...


@wp.func
def star_gap(xa: wp.float64, ya: wp.float64, xb: wp.float64, yb: wp.float64) -> wp.bool:
    # Whether no triangle spans neighbours ``a`` then ``b`` of the angular order: they are half a
    # turn or more apart (geometry-central's ``isBoundary``).
    return rounded_product_difference(xa, yb, ya, xb) <= wp.float64(0.0)


@wp.func
def star_collinear(
    xa: wp.float64, ya: wp.float64, la: wp.float64, xb: wp.float64, yb: wp.float64, lb: wp.float64
) -> wp.bool:
    # Whether neighbours ``a`` and ``b``, of lengths ``la`` and ``lb``, lie on one ray from the
    # point, to the degeneracy heuristic's tolerance.
    cross = rounded_product_difference(xa, yb, ya, xb)
    dot = rounded_product_sum(xa, xb, ya, yb)
    return wp.abs(cross) < la * lb * STAR_DEGENERATE and dot > wp.float64(0.0)


@wp.func
def star_drop(
    prev_x: wp.float64,
    prev_y: wp.float64,
    prev_length: wp.float64,
    curr_x: wp.float64,
    curr_y: wp.float64,
    curr_length: wp.float64,
    next_x: wp.float64,
    next_y: wp.float64,
    next_length: wp.float64,
) -> wp.int32:
    # ``1`` when ``curr`` leaves the star between its kept neighbours ``prev`` and ``next``, else
    # ``0``: of neighbours on one ray from the point only the nearest stays; a neighbour half a
    # turn or more from either stays; otherwise it stays only strictly inside the circle through
    # the point, ``prev`` and ``next`` (geometry-central's ``inCircleTest`` with the point at the
    # origin, whose 4 x 4 determinant is minus this 3 x 3 one). ``star_drop_filtered`` decides the
    # same rule in ``float32`` wherever it can.
    if star_collinear(curr_x, curr_y, curr_length, next_x, next_y, next_length):
        if curr_length > next_length:
            return 1
    if star_collinear(curr_x, curr_y, curr_length, prev_x, prev_y, prev_length):
        if curr_length > prev_length:
            return 1
    if star_gap(prev_x, prev_y, curr_x, curr_y) or star_gap(curr_x, curr_y, next_x, next_y):
        return 0
    ax = prev_x
    ay = prev_y
    az = ax * ax + ay * ay
    bx = next_x
    by = next_y
    bz = bx * bx + by * by
    cx = curr_x
    cy = curr_y
    cz = cx * cx + cy * cy
    det = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    return wp.where(-det > wp.float64(0.0), 0, 1)


# ``star_drop``'s rule in ``float32`` with rigorous error bounds (``star_drop_filtered``): the
# ``float64`` pipe runs at 1/64 of the ``float32`` rate here, and the drop loop's in-circle,
# collinear and gap tests were its largest share. Each slot carries its offset and length scaled
# by the neighbourhood's radius into ``float32`` (``|x| <= 1``, so nothing overflows, and an
# underflow costs at most ``STAR_FILTER_FLOOR``), and a test decides only where its ``float32``
# value clears a bound on its distance from the exact value of the ``float64`` inputs, which
# bounds the ``float64`` evaluation's distance too: the decided sign is the one ``star_drop``
# computes, so the stars are its stars bit for bit. A cross product of rounded inputs is within
# ``~4 u`` of its two products' magnitude and the in-circle determinant within ``~12 u`` of its
# permanent (``u = 2**-24``); the bounds take twice to three times that. Anything closer is
# ``STAR_UNDECIDED`` and takes ``star_drop``.
STAR_FILTER_CROSS = wp.float32(8.0 * 2.0**-24)
STAR_FILTER_CIRCLE = wp.float32(32.0 * 2.0**-24)
STAR_FILTER_FLOOR = wp.float32(1e-30)
# Twice ``STAR_DEGENERATE``: a pair whose ``float32`` cross product clears this is certainly not
# collinear.
STAR_FILTER_COLLINEAR = wp.float32(2e-7)
STAR_FILTER_LONGER = wp.float32(1.0 + 8.0 * 2.0**-24)
STAR_UNDECIDED = wp.int32(2)


@wp.func
def star_cross_sign(ax: wp.float32, ay: wp.float32, bx: wp.float32, by: wp.float32) -> wp.int32:
    # The sign of ``a x b`` for the scaled ``float32`` offsets, ``0`` when within the filter's
    # bound of zero.
    left = ax * by
    right = ay * bx
    cross = left - right
    bound = (wp.abs(left) + wp.abs(right)) * STAR_FILTER_CROSS + STAR_FILTER_FLOOR
    if cross > bound:
        return 1
    if cross < -bound:
        return -1
    return 0


@wp.func
def star_not_collinear(
    ax: wp.float32, ay: wp.float32, la: wp.float32, bx: wp.float32, by: wp.float32, lb: wp.float32
) -> wp.bool:
    # Whether scaled neighbours ``a`` and ``b`` are certainly not ``star_collinear``.
    left = ax * by
    right = ay * bx
    bound = (wp.abs(left) + wp.abs(right)) * STAR_FILTER_CROSS + STAR_FILTER_FLOOR
    return wp.abs(left - right) - bound > la * lb * STAR_FILTER_COLLINEAR


@wp.func
def star_drop_filtered(
    prev_x: wp.float32,
    prev_y: wp.float32,
    prev_length: wp.float32,
    curr_x: wp.float32,
    curr_y: wp.float32,
    curr_length: wp.float32,
    next_x: wp.float32,
    next_y: wp.float32,
    next_length: wp.float32,
) -> wp.int32:
    # ``star_drop`` on the scaled ``float32`` offsets and lengths, or ``STAR_UNDECIDED``. A
    # ``float32`` length is within ``~2 u`` of the ``float64`` one, so ``curr_length`` shorter than
    # ``next_length`` by more here means it is not longer there and the collinear rule cannot drop
    # it.
    longest = curr_length * STAR_FILTER_LONGER
    if longest >= next_length:
        if not star_not_collinear(curr_x, curr_y, curr_length, next_x, next_y, next_length):
            return STAR_UNDECIDED
    if longest >= prev_length:
        if not star_not_collinear(curr_x, curr_y, curr_length, prev_x, prev_y, prev_length):
            return STAR_UNDECIDED
    before = star_cross_sign(prev_x, prev_y, curr_x, curr_y)
    after = star_cross_sign(curr_x, curr_y, next_x, next_y)
    if before < 0 or after < 0:
        return 0
    if before == 0 or after == 0:
        return STAR_UNDECIDED
    ax = prev_x
    ay = prev_y
    az = ax * ax + ay * ay
    bx = next_x
    by = next_y
    bz = bx * bx + by * by
    cx = curr_x
    cy = curr_y
    cz = cx * cx + cy * cy
    det = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    permanent = (
        wp.abs(ax) * (wp.abs(by * cz) + wp.abs(bz * cy))
        + wp.abs(ay) * (wp.abs(bx * cz) + wp.abs(bz * cx))
        + az * (wp.abs(bx * cy) + wp.abs(by * cx))
    )
    bound = permanent * STAR_FILTER_CIRCLE + STAR_FILTER_FLOOR
    if det < -bound:
        return 0
    if det > bound:
        return 1
    return STAR_UNDECIDED


@wp.func
def star_prev_slot(kept: wp.uint64, slot: wp.int32) -> wp.int32:
    # The kept slot before ``slot`` in the cyclic angular order (``slot`` itself when alone).
    below = kept & ((wp.uint64(1) << wp.uint64(slot)) - wp.uint64(1))
    return highest_bit64(wp.where(below != wp.uint64(0), below, kept))


@wp.func
def star_next_slot(kept: wp.uint64, slot: wp.int32) -> wp.int32:
    # The kept slot after ``slot`` in the cyclic angular order (``slot`` itself when alone).
    above = (kept >> wp.uint64(slot)) >> wp.uint64(1)
    if above != wp.uint64(0):
        return slot + 1 + lowest_bit64(above)
    return lowest_bit64(kept)


# ``star_filtered``'s inputs: the largest offset must leave room for its square and for a
# neighbour a millionth as far, a slot this near the point (over the neighbourhood's radius) may be
# within ``STAR_DEGENERATE`` of it, and two angles this close, eight times the error of one, may
# stand in the other order.
STAR_REACH_MIN = wp.float32(1e-12)
STAR_REACH_MAX = wp.float32(1e18)
STAR_FILTER_NEAR = wp.float32(1e-6)
STAR_FILTER_ANGLE = wp.float32(8e-6)


@wp.func
def star_filtered(x: wp.float64, y: wp.float64, unit: wp.float32) -> wp.vec3:
    # ``star_scaled`` over ``unit``, a power of two within a factor of two of the largest offset
    # coordinate, with the length formed in ``float32``: within ``~2 u`` of the true one.
    scaled_x = wp.float32(x) / unit
    scaled_y = wp.float32(y) / unit
    return wp.vec3(scaled_x, scaled_y, wp.sqrt(scaled_x * scaled_x + scaled_y * scaled_y))


@wp.func
def star_scaled(x: wp.float64, y: wp.float64, length: wp.float64, inverse: wp.float64) -> wp.vec3:
    # A slot's offset and length scaled by the neighbourhood's inverse radius into ``float32``,
    # the filter's inputs.
    return wp.vec3(wp.float32(x * inverse), wp.float32(y * inverse), wp.float32(length * inverse))


def _local_triangulation_kernel(rows: int, name: str) -> wp.Kernel:
    # Point ``p``'s star in the local Delaunay triangulation of its neighbours, as
    # geometry-central's ``buildLocalTriangulations`` (with its degeneracy heuristic) builds it,
    # one thread a point, in ``p``'s frame (``cloud_frames``): triangles ``(p, a, b)`` into
    # ``out_stars[p, :count]`` as the columns of ``a`` and ``b`` in the row's neighbours, two bytes
    # a slot (three ``int32`` were 5 GB on ``lucy``), counter-clockwise about the normal, in the
    # angular order from the smallest polar angle. The neighbours are sorted by angle in the
    # tangent plane, and a neighbour is dropped (``star_drop``) while the diamond it closes with its
    # kept predecessor and successor is not Delaunay, visiting the slots in angular order and
    # repeating until a pass drops none. The kept slots of the angular order are bits of a register
    # mask, so a slot's kept neighbours are two bit scans.
    #
    # The CPU device and CUDA tables of more than ``WARP_STAR_COLUMNS`` columns take it; CUDA's
    # narrower tables take ``local_triangulation_stars_warp``, which forms the same stars a warp a
    # point. Kernel-scope ``wp.zeros`` rows of ``rows`` slots, every access a runtime index; they
    # are zero-filled, so a table of at most 33 columns takes the 32-slot kernel
    # (``LOCAL_TRIANGULATION_KERNELS``). The CPU decides every test in ``float64``
    # (``star_drop``), where the ``float32`` filter cost it 1.02-1.09x.
    def _kernel(
        points: wp.array[wp.vec3],
        neighbor_idx: wp.array2d[wp.int32],
        frames: wp.array2d[wp.vec3d],
        out_stars: wp.array2d[wp.vec2ub],
        out_counts: wp.array[wp.int32],
    ) -> None:
        p = wp.int32(wp.tid())
        columns = wp.zeros(shape=rows, dtype=wp.uint8)
        xs = wp.zeros(shape=rows, dtype=wp.float64)
        ys = wp.zeros(shape=rows, dtype=wp.float64)
        lengths = wp.zeros(shape=rows, dtype=wp.float64)
        keys = wp.zeros(shape=rows, dtype=wp.uint64)
        scaled = wp.zeros(shape=rows, dtype=wp.vec3)
        order = wp.zeros(shape=rows, dtype=wp.int32)
        m = wp.int32(0)
        scale_sq = wp.float64(0.0)
        for j in range(neighbor_idx.shape[1]):
            q = cloud_neighbor(neighbor_idx, p, p, j, m)
            if q >= 0:
                x, y = star_offset(points, frames, p, q)
                columns[m] = wp.uint8(j)
                xs[m] = x
                ys[m] = y
                scale_sq = wp.max(scale_sq, x * x + y * y)
                m += 1
        out_counts[p] = 0
        scale = wp.sqrt(scale_sq)
        if not (wp.isfinite(scale) and scale > wp.float64(0.0)):
            # Hopelessly degenerate (every neighbour on the point): no triangles, as the reference.
            return
        near = scale * STAR_DEGENERATE
        inverse = wp.float64(1.0) / scale
        for i in range(m):
            x, y, length, key = star_slot(xs[i], ys[i], i, m, near)
            xs[i] = x
            ys[i] = y
            lengths[i] = length
            keys[i] = key
            scaled[i] = star_scaled(x, y, length, inverse)
            # Insertion sort by angle, stable among ties.
            slot = i
            while slot > 0:
                if keys[order[slot - 1]] <= key:
                    break
                order[slot] = order[slot - 1]
                slot -= 1
            order[slot] = i
        # Every bad angle sorts first and is dropped.
        bad = ordered_double_bits(STAR_BAD_ANGLE)
        kept = wp.uint64(0)
        for i in range(m):
            if keys[order[i]] != bad:
                kept = kept | (wp.uint64(1) << wp.uint64(i))

        changed = wp.int32(1)
        while changed != 0:
            changed = wp.int32(0)
            for middle in range(m):
                if (kept >> wp.uint64(middle)) & wp.uint64(1) == wp.uint64(0):
                    continue
                before = star_prev_slot(kept, middle)
                after = star_next_slot(kept, middle)
                if before == middle or after == middle or before == after:
                    continue
                prev = order[before]
                curr = order[middle]
                nxt = order[after]
                drop = STAR_UNDECIDED + wp.int32(0)
                if device_is_cpu() == 0:
                    sp = scaled[prev]
                    sc = scaled[curr]
                    sn = scaled[nxt]
                    drop = star_drop_filtered(
                        sp[0], sp[1], sp[2], sc[0], sc[1], sc[2], sn[0], sn[1], sn[2]
                    )
                if drop == STAR_UNDECIDED:
                    drop = star_drop(
                        xs[prev],
                        ys[prev],
                        lengths[prev],
                        xs[curr],
                        ys[curr],
                        lengths[curr],
                        xs[nxt],
                        ys[nxt],
                        lengths[nxt],
                    )
                if drop != 0:
                    kept = kept & ~(wp.uint64(1) << wp.uint64(middle))
                    changed = wp.int32(1)

        count = wp.int32(0)
        for i in range(m):
            if (kept >> wp.uint64(i)) & wp.uint64(1) == wp.uint64(0):
                continue
            after = star_next_slot(kept, i)
            if after == i:
                continue
            a = order[i]
            b = order[after]
            sign = wp.int32(0)
            if device_is_cpu() == 0:
                sign = star_cross_sign(scaled[a][0], scaled[a][1], scaled[b][0], scaled[b][1])
            if sign == 0:
                sign = wp.where(star_gap(xs[a], ys[a], xs[b], ys[b]), -1, 1)
            if sign > 0:
                out_stars[p, count] = wp.vec2ub(columns[a], columns[b])
                count += 1
        out_counts[p] = count

    return wp.kernel(_kernel, name=name)


LOCAL_TRIANGULATION_KERNELS = {
    rows: _local_triangulation_kernel(rows, f"local_triangulation_stars_row{rows}")
    for rows in (32, LOCAL_TRIANGULATION_MAX_NEIGHBORS)
}

# The widest table ``local_triangulation_stars_warp`` takes: a column a lane.
WARP_STAR_COLUMNS = 32


@wp.kernel(enable_backward=False)
def local_triangulation_stars_warp(
    points: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    frames: wp.array2d[wp.vec3d],
    out_stars: wp.array2d[wp.vec2ub],
    out_counts: wp.array[wp.int32],
) -> None:
    # ``LOCAL_TRIANGULATION_KERNELS``' stars a warp a point, column ``lane`` of a table of at most
    # ``WARP_STAR_COLUMNS`` columns a lane, CUDA only (``dim = 32 n``). Each lane projects its own
    # neighbour, ranks it by counting the smaller angles (lower lanes first among ties, the
    # insertion sort's stable order) and takes the slot of that rank by shuffle, so lane ``r`` holds
    # angular slot ``r`` in registers. Bit for bit the thread kernel's stars.
    #
    # Inverted about the point, a star's neighbours are kept exactly when they are vertices of the
    # hull of the point and them: a slot leaves when it lies under the chord of two others, and it
    # does whichever others have left. So every slot whose drop is certain (``star_drop_filtered``)
    # leaves in the same round, against the slots now beside it, until none is certain to: 4 rounds
    # a star on ``lucy``, where the serial order takes 27. A star left with a test too close to call
    # (1 in 100 there, every one on a flat grid) starts over in the serial order: a pass visits the
    # kept slots in order, each against its kept neighbours of the moment, so with every slot's
    # decision formed against the current mask, every slot from the cursor up to the first that
    # drops decides as the serial visit would, and the first drop is the serial pass's next one. A
    # round takes that drop by ballot and moves the cursor past it; a slot re-forms its decision
    # only when its neighbours changed (a decision depends on the three slots alone, so it holds
    # across passes too). A pass ends with no drop past the cursor and the loop with a pass that
    # dropped none. Decisions there are ``star_drop_filtered``, the undecided ones ``star_drop``
    # after one more shuffle round.
    #
    # ``lucy``, 30 neighbours: 79 ms with ``float64`` keys and a drop a round, 58 with ``float32``
    # angles, 26 so. Projecting the neighbours without ``float64`` either (sums carried in pairs,
    # ``predicates.add_offset_product``, under a wider bound) was still 26 with its exact fallback
    # left out and 29 with it: the time left is the shuffles' and the loads'.
    t = wp.int32(wp.tid())
    p = t >> 5
    lane = t & 31
    width = neighbor_idx.shape[1]
    # Column ``lane`` is kept as ``cloud_neighbor`` keeps it: valid, and fewer than ``width - 1``
    # valid columns before it.
    q = wp.int32(-1)
    if lane < width:
        q = neighbor_idx[p, lane]
    valid = q >= 0 and q != p
    valid_lanes = wp.uint32(warp_ballot(-1, wp.where(valid, 1, 0)))
    slot = popcount_below(valid_lanes, lane)
    holds = valid and slot < width - 1
    held = wp.uint32(warp_ballot(-1, wp.where(holds, 1, 0)))
    m = popcount32(held)
    x = wp.float64(0.0)
    y = wp.float64(0.0)
    if holds:
        x, y = star_offset(points, frames, p, q)
    # The slots' ``float32`` offsets over a power of two near the neighbourhood's radius, which
    # rounds nothing, and their polar angles. Where every slot is well clear of the point and of
    # every other angle, those angles order the slots as the ``float64`` keys would, and the keys
    # -- a square root, two divisions and an ``atan2`` a slot -- are not formed.
    reach = wp.max(wp.abs(wp.float32(x)), wp.abs(wp.float32(y)))
    reach = warp_lanes_max_nonnegative(-1, reach)
    keyed = reach > STAR_REACH_MIN and reach < STAR_REACH_MAX
    unit = wp.cast(wp.cast(reach, wp.int32) & 0x7F800000, wp.float32)
    own = wp.vec3(0.0, 0.0, 0.0)
    angle = wp.float32(0.0)
    if keyed:
        own = star_filtered(x, y, unit)
        angle = wp.atan2(own[1], own[0])
    rank = wp.int32(0)
    tied = keyed and holds and not own[2] > STAR_FILTER_NEAR
    for k in range(32):
        other_angle = warp_broadcast_vec3(-1, wp.vec3(angle, 0.0, 0.0), k)[0]
        if k != lane and (held >> wp.uint32(k)) & wp.uint32(1) != wp.uint32(0):
            if wp.abs(other_angle - angle) < STAR_FILTER_ANGLE:
                tied = keyed and holds
            if other_angle < angle:
                rank += 1
    if warp_ballot(-1, wp.where(tied, 1, 0)) != 0:
        keyed = False
    # The ``float64`` lengths wait for the first test that needs them.
    length = wp.float64(0.0)
    real = holds
    scale = wp.float64(0.0)
    if not keyed:
        scale_sq = x * x + y * y
        for step in range(5):
            scale_sq = wp.max(scale_sq, warp_broadcast_float(-1, scale_sq, lane ^ (1 << step)))
        scale = wp.sqrt(scale_sq)
        if not (wp.isfinite(scale) and scale > wp.float64(0.0)):
            # Hopelessly degenerate (every neighbour on the point): no triangles, as the reference.
            if lane == 0:
                out_counts[p] = 0
            return
        key = ~wp.uint64(0)
        if holds:
            x, y, length, key = star_slot(x, y, slot, m, scale * STAR_DEGENERATE)
        own = star_scaled(x, y, length, wp.float64(1.0) / scale)
        # Every bad angle sorts first and is dropped.
        real = holds and key != ordered_double_bits(STAR_BAD_ANGLE)
        rank = wp.int32(0)
        for k in range(32):
            other_key = warp_broadcast_uint64(-1, key, k)
            if (held >> wp.uint32(k)) & wp.uint32(1) != wp.uint32(0):
                if other_key < key or (other_key == key and k < lane):
                    rank += 1
    source = wp.int32(0)
    for k in range(32):
        if (held >> wp.uint32(k)) & wp.uint32(1) != wp.uint32(0):
            if warp_broadcast(-1, rank, k) == lane:
                source = k
    # Lane ``r`` from here on holds angular slot ``r``.
    x = warp_broadcast_float(-1, x, source)
    y = warp_broadcast_float(-1, y, source)
    own = warp_broadcast_vec3(-1, own, source)
    # Every lane takes part in the broadcast, so it stands outside the ``and``.
    sorts = warp_broadcast(-1, wp.where(real, 1, 0), source)
    real = lane < m and sorts != 0
    kept = wp.uint32(warp_ballot(-1, wp.where(real, 1, 0)))
    measured = not keyed
    if measured:
        length = warp_broadcast_float(-1, length, source)

    # Every slot certain to leave leaves at once, until none is.
    started = kept + wp.uint32(0)
    decision = wp.int32(0)
    drops = wp.int32(1)
    while drops != 0:
        mine = (kept >> wp.uint32(lane)) & wp.uint32(1) != wp.uint32(0)
        before = lane
        after = lane
        if mine:
            before = star_prev_slot(wp.uint64(kept), lane)
            after = star_next_slot(wp.uint64(kept), lane)
        a = warp_broadcast_vec3(-1, own, before)
        c = warp_broadcast_vec3(-1, own, after)
        decision = wp.int32(0)
        if mine and before != lane and after != lane and before != after:
            decision = star_drop_filtered(
                a[0], a[1], a[2], own[0], own[1], own[2], c[0], c[1], c[2]
            )
        drops = warp_ballot(-1, wp.where(decision == 1, 1, 0))
        kept = kept & ~wp.uint32(drops)

    changed = wp.int32(0)
    if warp_ballot(-1, wp.where(decision == STAR_UNDECIDED, 1, 0)) != 0:
        kept = started
        changed = wp.int32(1)
    formed_prev = wp.int32(-1)
    formed_next = wp.int32(-1)
    decision = wp.int32(0)
    while changed != 0:
        changed = wp.int32(0)
        cursor = wp.int32(0)
        while cursor < m:
            mine = (kept >> wp.uint32(lane)) & wp.uint32(1) != wp.uint32(0) and lane >= cursor
            before = lane
            after = lane
            if mine:
                before = star_prev_slot(wp.uint64(kept), lane)
                after = star_next_slot(wp.uint64(kept), lane)
            fresh = mine and (before != formed_prev or after != formed_next)
            if warp_ballot(-1, wp.where(fresh, 1, 0)) != 0:
                a = warp_broadcast_vec3(-1, own, before)
                c = warp_broadcast_vec3(-1, own, after)
                if fresh:
                    formed_prev = before
                    formed_next = after
                    decision = wp.int32(0)
                    if before != lane and after != lane and before != after:
                        decision = star_drop_filtered(
                            a[0], a[1], a[2], own[0], own[1], own[2], c[0], c[1], c[2]
                        )
                hard = fresh and decision == STAR_UNDECIDED
                if warp_ballot(-1, wp.where(hard, 1, 0)) != 0:
                    if not measured:
                        measured = True
                        length = wp.sqrt(x * x + y * y)
                    prev_x = warp_broadcast_float(-1, x, before)
                    prev_y = warp_broadcast_float(-1, y, before)
                    prev_length = warp_broadcast_float(-1, length, before)
                    next_x = warp_broadcast_float(-1, x, after)
                    next_y = warp_broadcast_float(-1, y, after)
                    next_length = warp_broadcast_float(-1, length, after)
                    if hard:
                        decision = star_drop(
                            prev_x, prev_y, prev_length, x, y, length, next_x, next_y, next_length
                        )
            drops = warp_ballot(-1, wp.where(mine and decision == 1, 1, 0))
            if drops == 0:
                cursor = m
            else:
                first = warp_lowest_lane(drops)
                kept = kept & ~(wp.uint32(1) << wp.uint32(first))
                cursor = first + 1
                changed = wp.int32(1)

    mine = (kept >> wp.uint32(lane)) & wp.uint32(1) != wp.uint32(0)
    after = lane
    if mine:
        after = star_next_slot(wp.uint64(kept), lane)
    c = warp_broadcast_vec3(-1, own, after)
    other = warp_broadcast(-1, source, after)
    writes = mine and after != lane
    sign = wp.int32(0)
    if writes:
        sign = star_cross_sign(own[0], own[1], c[0], c[1])
    hard = writes and sign == 0
    if warp_ballot(-1, wp.where(hard, 1, 0)) != 0:
        next_x = warp_broadcast_float(-1, x, after)
        next_y = warp_broadcast_float(-1, y, after)
        if hard:
            sign = wp.where(star_gap(x, y, next_x, next_y), -1, 1)
    emits = writes and sign > 0
    emitting = wp.uint32(warp_ballot(-1, wp.where(emits, 1, 0)))
    if emits:
        index = popcount_below(emitting, lane)
        out_stars[p, index] = wp.vec2ub(wp.uint8(source), wp.uint8(other))
    if lane == 0:
        out_counts[p] = popcount32(emitting)


@wp.kernel
def pack_stars(
    neighbor_idx: wp.array2d[wp.int32],
    stars: wp.array2d[wp.vec2ub],
    inclusive_counts: wp.array[wp.int32],
    out_faces: wp.array2d[wp.int32],
) -> None:
    # ``array.pack_padded_rows`` for the stars' column pairs, launched over ``stars``' shape: slot
    # ``j`` below point ``p``'s count becomes the packed triangle ``(p, a, b)``.
    p, j = wp.tid()
    start, count = scanned_count(inclusive_counts, p)
    if j < count:
        pair = stars[p, j]
        out_faces[start + j, 0] = p
        out_faces[start + j, 1] = neighbor_idx[p, wp.int32(pair[0])]
        out_faces[start + j, 2] = neighbor_idx[p, wp.int32(pair[1])]


@wp.kernel
def smooth_normals_pass(
    normals: wp.array[wp.vec3], neighbor_idx: wp.array2d[wp.int32], out_normals: wp.array[wp.vec3]
) -> None:
    # One pass of MeshLab's point-cloud normal smoothing (``apply_normal_point_cloud_smoothing``):
    # the row's normals summed, each turned to the side of the point's own (strictly positive dot
    # adds, anything else subtracts), then normalized. A row whose sum vanishes keeps its normal.
    v = wp.int32(wp.tid())
    own = normals[v]
    total = wp.vec3(0.0, 0.0, 0.0)
    for i in range(neighbor_idx.shape[1]):
        nb = neighbor_idx[v, i]
        if nb >= 0:
            other = normals[nb]
            total += wp.where(wp.dot(other, own) > 0.0, other, -other)
    length = wp.length(total)
    out_normals[v] = wp.where(length > 0.0, total / length, own)


@wp.kernel
def laplacian_point_pass(
    points: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    factor: wp.float32,
    out_points: wp.array[wp.vec3],
) -> None:
    # One umbrella step over the neighbour table, Open3D's ``ApplyIndexedLaplacianUpdate`` with
    # uniform weights: ``p + factor * (mean - p)`` over the row's entries other than the point
    # itself and the ``-1`` slots; a row with none keeps its point. The pass streams the table
    # (bandwidth-bound): loading every entry at a clamped address and selecting after, as
    # latency-bound rows do, cost 1.10x on ``dragon`` and 1.01x on ``lucy`` (2026-11-22), and four
    # entries a step (``array.table_row_points``) 1.06x and 0.99x at 11 columns (2026-12-31).
    v = wp.int32(wp.tid())
    p = points[v]
    total = wp.vec3(0.0, 0.0, 0.0)
    count = wp.float32(0.0)
    for i in range(neighbor_idx.shape[1]):
        nb = neighbor_idx[v, i]
        if nb >= 0 and nb != v:
            total += points[nb]
            count += 1.0
    if count > 0.0:
        out_points[v] = p + factor * (total / count - p)
    else:
        out_points[v] = p


@wp.kernel
def mls_projection(
    points: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    inverse_squared_scale: wp.float32,
    out_points: wp.array[wp.vec3],
    out_normals: wp.array[wp.vec3],
) -> None:
    # Open3D's ``SmoothMLS``: the point projected onto the plane through its row's weighted
    # centroid, normal to the weighted scatter's weakest axis, and that axis as its normal (signed
    # by the SHOT rule). A row of fewer than three entries keeps its point, with the ``(0, 0, 1)``
    # fallback normal ``estimate_point_normals`` gives. The decomposition is ``float64``, as in
    # ``point_frames``.
    #
    # The row's statistics are ``neighborhood_mean_and_scatter``'s with each entry weighted by
    # ``exp(-|p_nb - p_v|^2 * inverse_squared_scale)``, the ``SmoothMLS`` Gaussian: the weighted
    # mean, the weighted (unnormalized) scatter about it and the count of valid entries. A zero
    # scale weighs every entry ``1``. Kept apart from the unweighted helper, which every other
    # per-point fit calls, so those pay no ``exp`` per entry; that is all the two differ by.
    v = wp.int32(wp.tid())
    p = points[v]
    steps = (neighbor_idx.shape[1] + 3) // 4
    mean = wp.vec3(0.0, 0.0, 0.0)
    total = wp.float32(0.0)
    count = wp.float32(0.0)
    for step in range(steps):
        nbs, near = table_row_points(points, neighbor_idx, v, step)
        for i in range(4):
            if nbs[i] >= 0:
                w = wp.exp(-wp.length_sq(near[i] - p) * inverse_squared_scale)
                mean += w * near[i]
                total += w
                count += 1.0
    scatter = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if total > 0.0:
        mean = mean / total
        for step in range(steps):
            nbs, near = table_row_points(points, neighbor_idx, v, step)
            for i in range(4):
                if nbs[i] >= 0:
                    w = wp.exp(-wp.length_sq(near[i] - p) * inverse_squared_scale)
                    e = near[i] - mean
                    scatter += w * wp.outer(e, e)
    if count < wp.float32(MIN_COVARIANCE_NEIGHBORS):
        out_points[v] = p
        out_normals[v] = wp.vec3(0.0, 0.0, 1.0)
        return
    axes, _spread = symmetric_eigen(wp.mat33d(scatter))
    normal = wp.normalize(to_vec3(mat33d_column(axes, 2)))
    normal = shot_oriented(points, neighbor_idx, v, normal, count)
    out_points[v] = p - normal * wp.dot(p - mean, normal)
    out_normals[v] = normal


@wp.kernel
def bilateral_point_pass(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    inverse_spatial: wp.float32,
    inverse_range: wp.float32,
    out_points: wp.array[wp.vec3],
) -> None:
    # Open3D's ``SmoothBilateral``: the row's weighted centroid, each entry weighted by
    # ``exp(-d^2 / (2 sigma_s^2)) * exp(-h^2 / (2 sigma_r^2))`` for its distance ``d`` and its
    # height ``h`` above the point's tangent plane, so neighbours across a crease or sheet count
    # little. A row of at most one entry, or a zero normal, keeps its point; so does a row whose
    # weights all underflow (Open3D would return the origin there).
    v = wp.int32(wp.tid())
    p = points[v]
    n = normals[v]
    length = wp.length(n)
    total = wp.float32(0.0)
    count = wp.float32(0.0)
    weighted = wp.vec3(0.0, 0.0, 0.0)
    if length > 0.0:
        n = n / length
        for step in range((neighbor_idx.shape[1] + 3) // 4):
            nbs, near = table_row_points(points, neighbor_idx, v, step)
            for i in range(4):
                if nbs[i] >= 0:
                    offset = p - near[i]
                    height = wp.dot(offset, n)
                    w = wp.exp(-wp.length_sq(offset) * inverse_spatial) * wp.exp(
                        -height * height * inverse_range
                    )
                    weighted += w * near[i]
                    total += w
                    count += 1.0
    if count > 1.0 and total > 0.0:
        out_points[v] = weighted / total
    else:
        out_points[v] = p


# The sectors ``point_boundary_flags`` marks its neighbours' directions in, a bit each.
BOUNDARY_SECTORS = 64
BOUNDARY_SECTOR = wp.float32(2.0 * math.pi / BOUNDARY_SECTORS)
# What the sector an angle is put in, and a gap between two sectors, may be off by: far above
# ``float32``'s rounding of an angle, far below a sector.
BOUNDARY_SECTOR_SLACK = wp.float32(1e-4)


@wp.func
def tangent_angle(offset: wp.vec3, axis_u: wp.vec3, axis_v: wp.vec3) -> wp.float32:
    # The offset's angle in the plane of the two axes; ``0`` for one with none there, whatever the
    # signs of its zeros (``atan2`` would put it at ``pi`` or ``-pi`` for some).
    x = wp.dot(offset, axis_u)
    y = wp.dot(offset, axis_v)
    return wp.where(x == 0.0 and y == 0.0, 0.0, wp.atan2(y, x))


@wp.func
def next_tangent_angle(
    points: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    v: wp.int32,
    axis_u: wp.vec3,
    axis_v: wp.vec3,
    after: wp.float32,
) -> wp.float32:
    # The least of row ``v``'s ``tangent_angle``s above ``after``, infinity where there is none.
    p = points[v]
    least = wp.float32(wp.inf)
    for step in range((neighbor_idx.shape[1] + 3) // 4):
        nbs, near = table_row_points(points, neighbor_idx, v, step)
        for i in range(4):
            angle = tangent_angle(near[i] - p, axis_u, axis_v)
            if nbs[i] >= 0 and nbs[i] != v and angle > after and angle < least:
                least = angle
    return least


@wp.func
def empty_sector_runs(sectors: wp.uint64, length: wp.int32) -> wp.uint64:
    # A bit for every sector that begins a run of at least ``length`` empty ones, the sectors a
    # circle: ``length`` in ``[0, 64]``, every bit set for ``0``. Runs of twice the length are two
    # runs side by side, so six steps reach any.
    runs = ~wp.uint64(0)
    run = wp.int32(0)
    if length > 0:
        runs = ~sectors
        run = wp.int32(1)
    for _step in range(6):
        shift = wp.min(run, length - run)
        if shift > 0:
            runs = runs & ((runs >> wp.uint64(shift)) | (runs << wp.uint64(64 - shift)))
            run += shift
    return runs


@wp.kernel
def point_boundary_flags(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    threshold: wp.float32,
    undecided_run: wp.int32,
    certain_run: wp.int32,
    out_mask: wp.array[wp.bool],
) -> None:
    # PCL's ``BoundaryEstimation`` as Open3D's ``compute_boundary_points`` runs it: the row's
    # offsets, the point itself and ``-1`` slots left out, projected into the plane of the point's
    # normal; the point is on the boundary when the widest angular gap between consecutive offsets,
    # the wrap-around included, exceeds ``threshold``. A row with no other entry is not a boundary
    # point, as Open3D leaves it.
    #
    # Open3D sorts each row's angles. Here one pass marks the sectors they fall in, and two
    # consecutive ones ``d`` sectors apart are ``(d - 1, d + 1)`` sectors of angle apart: a run of
    # ``certain_run`` empty sectors is a gap past the threshold, and where no run reaches
    # ``undecided_run`` there is none (``points.point_boundary_mask`` forms the two). Only the
    # angles before a run between the two are walked in order, a pass over the row a step.
    v = wp.int32(wp.tid())
    # An orthonormal basis of the plane of the unit normal: its cross product with the axis
    # least aligned with it. Any basis gives the same gaps.
    normal = wp.normalize(normals[v])
    a = wp.abs(normal)
    helper = wp.vec3(1.0, 0.0, 0.0)
    if a[1] <= a[0] and a[1] <= a[2]:
        helper = wp.vec3(0.0, 1.0, 0.0)
    elif a[2] < a[0]:
        helper = wp.vec3(0.0, 0.0, 1.0)
    axis_u = wp.normalize(wp.cross(normal, helper))
    axis_v = wp.cross(normal, axis_u)
    p = points[v]
    sectors = wp.uint64(0)
    for step in range((neighbor_idx.shape[1] + 3) // 4):
        nbs, near = table_row_points(points, neighbor_idx, v, step)
        for i in range(4):
            angle = tangent_angle(near[i] - p, axis_u, axis_v)
            if nbs[i] >= 0 and nbs[i] != v and angle == angle:
                sector = wp.int32((angle + wp.float32(wp.pi)) / BOUNDARY_SECTOR)
                sectors = sectors | (wp.uint64(1) << wp.uint64(wp.clamp(sector, 0, 63)))
    if sectors == wp.uint64(0):
        out_mask[v] = False
        return
    if empty_sector_runs(sectors, certain_run) != wp.uint64(0):
        out_mask[v] = True
        return
    # The marked sectors a run of ``undecided_run`` follows.
    runs = empty_sector_runs(sectors, undecided_run)
    undecided = sectors & ((runs >> wp.uint64(1)) | (runs << wp.uint64(63)))
    exceeds = wp.bool(False)
    while undecided != wp.uint64(0) and not exceeds:
        sector = lowest_bit64(undecided)
        undecided = undecided & (undecided - wp.uint64(1))
        start = wp.float32(sector) * BOUNDARY_SECTOR - wp.float32(wp.pi)
        end = start + BOUNDARY_SECTOR + BOUNDARY_SECTOR_SLACK
        # Every gap measured is one of the row's, so an angle of the sector next door does no harm.
        angle = next_tangent_angle(
            points, neighbor_idx, v, axis_u, axis_v, start - BOUNDARY_SECTOR_SLACK
        )
        while angle < end and not exceeds:
            following = next_tangent_angle(points, neighbor_idx, v, axis_u, axis_v, angle)
            gap = following - angle
            if following == wp.float32(wp.inf):
                first = next_tangent_angle(
                    points, neighbor_idx, v, axis_u, axis_v, wp.float32(-4.0)
                )
                gap = wp.float32(2.0 * wp.pi) - angle + first
            exceeds = gap > threshold
            angle = following
    out_mask[v] = exceeds


# Hoppe et al.'s Riemannian graph over a neighbour table and its minimum spanning forest. Slot
# ``s`` of the ``(n, k)`` table is the edge ``(s // k, table[s])``, weighing ``1 - |n_i . n_j|``
# (Open3D's ``NormalWeight``); a ``-1`` slot or the point itself is no edge. Its key packs the
# weight's ordered bits over the slot, so keys are distinct and order as a stable sort of the
# weights ranks the slots: the unique minimum spanning forest under these keys is Kruskal's over
# the weights, and Boruvka's rounds (``connected_components.forest_root`` /
# ``boruvka_hook_parent``) find it off the table, no edge list sorted or stored.


@wp.func
def normal_graph_edge(
    neighbor_idx: wp.array2d[wp.int32], slot: wp.int32
) -> tuple[wp.int32, wp.int32]:
    # Slot ``slot``'s endpoints ``(v, nb)``; ``nb == v`` for a ``-1`` slot, a self-loop like the
    # point itself.
    k = neighbor_idx.shape[1]
    v = slot // k
    nb = neighbor_idx[v, slot - v * k]
    return v, wp.where(nb < 0, v, nb)


@wp.kernel
def normal_forest_init(
    out_parents: wp.array[wp.int32],
    out_labels: wp.array[wp.int32],
    out_best: wp.array[wp.uint64],
    out_hooked: wp.array[wp.int32],
) -> None:
    # The forest before its first round: every point its own tree, its slot cleared.
    v = wp.int32(wp.tid())
    out_parents[v] = v
    out_labels[v] = v
    out_best[v] = UINT64_MAX_CONSTANT
    if v == 0:
        out_hooked[0] = wp.int32(0)


@wp.kernel
def normal_forest_flatten(
    parents: wp.array[wp.int32],
    out_labels: wp.array[wp.int32],
    out_best: wp.array[wp.uint64],
    out_hooked: wp.array[wp.int32],
) -> None:
    # ``validation.forest_flatten`` over ``uint64`` keys: each point's root, its slot cleared, and
    # the round's hook flag cleared (the host has read it).
    v = wp.int32(wp.tid())
    out_labels[v] = forest_root(parents, v)
    out_best[v] = UINT64_MAX_CONSTANT
    if v == 0:
        out_hooked[0] = wp.int32(0)


@wp.func
def normal_edge_key(
    normals: wp.array[wp.vec3], v: wp.int32, nb: wp.int32, slot: wp.int32
) -> wp.uint64:
    # Slot ``slot``'s Boruvka key: ``ordered_float_bits`` of its edge's weight over the slot.
    weight = wp.float32(1.0) - wp.abs(wp.dot(normals[v], normals[nb]))
    return (wp.uint64(ordered_float_bits(weight)) << wp.uint64(32)) | wp.uint64(slot)


@wp.kernel
def normal_forest_candidates(
    normals: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    labels: wp.array[wp.int32],
    best: wp.array[wp.uint64],
    row_internal: wp.array[wp.int32],
) -> None:
    # One thread a row: each edge joining two trees offers its key to the far tree, and the row's
    # lightest such edge to the row's own. Trees only merge, so a row whose every edge is internal
    # stays so: it is marked in ``row_internal`` and skipped by later rounds, which then read the
    # table only where the forest still grows.
    v = wp.int32(wp.tid())
    if row_internal[v] != 0:
        return
    k = neighbor_idx.shape[1]
    c0 = labels[v]
    own = wp.uint64(UINT64_MAX_CONSTANT) + wp.uint64(0)
    # CUDA loads the table and the labels four entries a step, waiting on each otherwise, and reads
    # a tree's slot before it bids (a call at 30 neighbours 0.6x); either costs the CPU 1.1x.
    if device_is_cpu() != 0:
        for j in range(k):
            nb = neighbor_idx[v, j]
            if nb >= 0 and nb != v:
                c1 = labels[nb]
                if c1 != c0:
                    key = normal_edge_key(normals, v, nb, v * k + j)
                    own = wp.min(own, key)
                    wp.atomic_min(best, c1, key)
    else:
        for step in range((k + 3) // 4):
            nbs = table_row_entries(neighbor_idx, v, step)
            # An absent entry reads as the point itself, an edge of its own tree.
            nbs = wp.vec4i(
                wp.where(nbs[0] < 0, v, nbs[0]),
                wp.where(nbs[1] < 0, v, nbs[1]),
                wp.where(nbs[2] < 0, v, nbs[2]),
                wp.where(nbs[3] < 0, v, nbs[3]),
            )
            trees = wp.vec4i(labels[nbs[0]], labels[nbs[1]], labels[nbs[2]], labels[nbs[3]])
            for i in range(4):
                if trees[i] != c0:
                    key = normal_edge_key(normals, v, nbs[i], v * k + 4 * step + i)
                    own = wp.min(own, key)
                    atomic_min_unless_below(best, trees[i], key)
    if own == UINT64_MAX_CONSTANT:
        row_internal[v] = wp.int32(1)
    else:
        wp.atomic_min(best, c0, own)


@wp.kernel
def normal_forest_hook(
    neighbor_idx: wp.array2d[wp.int32],
    labels: wp.array[wp.int32],
    best: wp.array[wp.uint64],
    parents: wp.array[wp.int32],
    tree_slot: wp.array[wp.int32],
    hooked: wp.array[wp.int32],
) -> None:
    # One thread a point; a tree root with an outgoing edge hooks across it and records the edge
    # as its tree edge, ``slot + 1`` in a zeroed ``tree_slot``. A root hooks once at most (it is no
    # root after), and every forest edge is the tree edge of the root that hooked across it, so
    # ``tree_slot`` lists the forest.
    r = wp.int32(wp.tid())
    if labels[r] != r:
        return
    key = best[r]
    if key == UINT64_MAX_CONSTANT:
        return
    slot = wp.int32(key & wp.uint64(0xFFFFFFFF))
    v, nb = normal_graph_edge(neighbor_idx, slot)
    other = labels[v]
    if other == r:
        other = labels[nb]
    parent = boruvka_hook_parent(r, other, best[other], key)
    if parent < 0:
        return
    parents[r] = parent
    tree_slot[r] = slot + 1
    hooked[0] = wp.int32(1)


@wp.kernel
def normal_forest_hook_parity(
    normals: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    tree_slot: wp.array[wp.int32],
    words: wp.array[wp.int32],
) -> None:
    # The parity hook over the forest's edges, one a hooked point: sign ``1`` where the two normals
    # disagree (a negative dot, the flip Open3D's ``TestAndOrientNormal`` applies across a tree
    # edge).
    slot = tree_slot[wp.int32(wp.tid())] - 1
    if slot >= 0:
        v, nb = normal_graph_edge(neighbor_idx, slot)
        sign = wp.where(wp.dot(normals[v], normals[nb]) < 0.0, wp.int32(1), wp.int32(0))
        ecl_hook_pair_parity(words, v, nb, sign)


@wp.kernel
def component_lowest_point(
    points: wp.array[wp.vec3], labels: wp.array[wp.int32], out_lowest: wp.array[wp.uint64]
) -> None:
    # Each tree's first point at its smallest ``z``, Open3D's traversal start (its strict ``<``
    # scan keeps the lowest index of a tie), into a zeroed ``out_lowest``: the smallest key of the
    # ``z``'s ordered bits over the index, complemented so an ``atomic_max`` takes it from zero, and
    # skipped once beaten (a cloud of one tree bids on one address).
    v = wp.int32(wp.tid())
    key = (wp.uint64(ordered_float_bits(points[v][2])) << wp.uint64(32)) | wp.uint64(v)
    atomic_max_unless_above(out_lowest, labels[v], ~key)


@wp.kernel
def orient_from_forest(
    normals: wp.array[wp.vec3],
    labels: wp.array[wp.int32],
    parity: wp.array[wp.int32],
    lowest: wp.array[wp.uint64],
    out_normals: wp.array[wp.vec3],
) -> None:
    # Each normal flipped by its parity along the spanning tree, and the whole tree flipped once
    # more if that leaves its lowest point's normal with a positive ``z``: Open3D orients the start
    # of its traversal toward ``(0, 0, -1)`` and propagates across tree edges, which is this
    # parity.
    v = wp.int32(wp.tid())
    start = wp.int32(~lowest[labels[v]] & wp.uint64(0xFFFFFFFF))
    start_z = normals[start][2]
    start_z = wp.where(parity[start] != 0, -start_z, start_z)
    flip = (parity[v] != 0) != (start_z > 0.0)
    n = normals[v]
    out_normals[v] = wp.where(flip, -n, n)


# Rows per block of ``neighbor_distance_moments``: four tiles, so a block of ``TILE_1D`` lanes walks
# four rows each. One row per lane (64) keeps the grid widest but puts one float64 commit per 64
# rows on the two accumulator slots, and at a million rows that contention made the fused kernel
# 1.4x the unfused pair it replaced; 1024 starves the grid below ~100 k rows (2.6x slower at 41 k).
# 256 measured at or below the unfused pair at both ends (0.54x at 41 k rows, 0.93x at 1 M, k = 16).
MOMENT_ROWS_PER_BLOCK = 256


@wp.kernel
def neighbor_distance_moments(
    neighbor_distance: wp.array2d[wp.float32],
    stride: wp.int32,
    out_mean: wp.array[wp.float32],
    out_rms: wp.array[wp.float32],
    out_count: wp.array[wp.int32],
    out_totals: wp.array[wp.float64],
) -> None:
    # First and second moments of each point's neighbour distances, over the *filled* slots only:
    # ``query_nearest`` leaves unused slots at ``inf`` (index -1), and a row can be short when
    # ``max_radius`` bites or the cloud is smaller than ``k``. An empty row reports zeros with a
    # zero count, which is how both callers detect it.
    #
    # The mean feeds Open3D's statistical criterion and the RMS is the LoOP "standard distance".
    # Each caller wants only its own moments, so a length-zero output is skipped: the statistical
    # mask passes no ``out_rms`` and ``outlier_probability`` only ``out_rms``.
    #
    # The statistical mask also passes ``out_totals``, a ``store_sum_and_count`` partials buffer,
    # and gets ``(rows with at least one neighbour, sum of their mean distances)`` folded into its
    # first two slots here: a separate fold over this launch's own
    # outputs would re-read them for one more launch. ``MOMENT_ROWS_PER_BLOCK`` rows per block, a
    # narrower fold than the reduce module's, because the kernel writes per row and the wide fold
    # would collapse the grid; lane-strided by ``wp.block_dim()`` so the
    # CPU device's single lane covers the block's rows. ``float64`` slots: slot 0 is a *count*,
    # which a float32 stops representing exactly at 2 ** 24.
    #
    # An empty row contributes zero to both sums, which is what lets the cloud mean be a plain
    # reduction.
    chunk, lane = wp.tid()
    k = neighbor_distance.shape[1]
    offset, remaining = block_chunk(neighbor_distance.shape[0], chunk, MOMENT_ROWS_PER_BLOCK)
    if remaining <= 0:
        return
    counted = wp.float64(0.0)
    distance_total = wp.float64(0.0)
    for r in range(lane, remaining, wp.block_dim()):
        i = offset + r
        total = wp.float32(0.0)
        total_sq = wp.float32(0.0)
        count = wp.int32(0)
        for s in range(k):
            d = neighbor_distance[i, s]
            if not wp.isinf(d):
                total += d
                total_sq += d * d
                count += 1
        mean = wp.float32(0.0)
        rms = wp.float32(0.0)
        if count > 0:
            inverse = 1.0 / wp.float32(count)
            mean = total * inverse
            rms = wp.sqrt(total_sq * inverse)
            counted = counted + wp.float64(1.0)
            distance_total = distance_total + wp.float64(mean)
        if out_mean.shape[0] > 0:
            out_mean[i] = mean
        if out_rms.shape[0] > 0:
            out_rms[i] = rms
        if out_count.shape[0] > 0:
            out_count[i] = count
    # Launch-uniform, so the block-collective commit stays on one side of it for every lane. The
    # count goes in the *sum* slot of ``reduce.store_sum_and_count``'s pair: this buffer's order
    # is ``(count, total)``.
    if out_totals.shape[0] > 0:
        store_sum_and_count(chunk, lane, counted, distance_total, out_totals, stride)


@wp.kernel
def local_outlier_factors(
    standard_distance: wp.array[wp.float32],
    neighbor_idx: wp.array2d[wp.int32],
    stride: wp.int32,
    out_plof: wp.array[wp.float32],
    out_sum_squares: wp.array[wp.float32],
) -> None:
    # Every point's LoOP probabilistic local outlier factor, and the cloud-wide sum of their
    # squares the LoOP normalizer needs, folded as they are written. One tile of points per block
    # (the grid keeps its per-point width, since every point is written), lanes striding it by
    # ``wp.block_dim()`` so the one CPU lane walks it all, and one partial per block
    # (``store_block_total``).
    #
    # The factor is how far the point's standard distance sits above the mean standard distance of
    # its own neighbourhood. Zero when the neighbourhood is empty or collapsed, so such a point
    # never reads as an outlier on this term alone. The LoOP normalization factor lambda cancels
    # here (it scales numerator and denominator alike); it only enters through the cloud-wide
    # nplof the caller divides by.
    #
    # Same latent gap as ``estimate_point_normals`` above: ``neighbor_idx[i, s]`` is trusted to be
    # either ``-1`` or a valid row of ``standard_distance``, and nothing here bounds-checks it. The
    # one in-repo caller (``points.outlier_probability``) only ever builds this table from a
    # self-query, so this stays a documented, unguarded assumption rather than a demonstrated bug —
    # see the longer note there for why a guard is not added speculatively.
    block, lane = wp.tid()
    offset, count = block_chunk(neighbor_idx.shape[0], block, TILE_1D)
    squares = wp.float32(0.0)
    for k in range(lane, count, wp.block_dim()):
        i = offset + k
        row_total = wp.float32(0.0)
        row_count = wp.int32(0)
        for step in range((neighbor_idx.shape[1] + 3) // 4):
            nbs = table_row_entries(neighbor_idx, i, step)
            near = wp.vec4(
                standard_distance[wp.max(nbs[0], 0)],
                standard_distance[wp.max(nbs[1], 0)],
                standard_distance[wp.max(nbs[2], 0)],
                standard_distance[wp.max(nbs[3], 0)],
            )
            for s in range(4):
                if nbs[s] >= 0:
                    row_total += near[s]
                    row_count += 1
        plof = wp.float32(0.0)
        if row_count > 0 and row_total > 0.0:
            plof = standard_distance[i] * wp.float32(row_count) / row_total - 1.0
        out_plof[i] = plof
        squares += plof * plof
    store_block_total(block, lane, squares, out_sum_squares, 0, stride, last_ticket)


@wp.func
def outlier_probability(plof: wp.float32, inverse_normalizer: wp.float32) -> wp.float32:
    # LoOP score: the error function of the normalized factor, clamped at zero so an
    # inlier-or-better point reads exactly 0 rather than a negative "probability".
    return wp.max(wp.float32(0.0), wp.erf(plof * inverse_normalizer))


SQRT2_F64 = wp.float64(1.4142135623730951)


@wp.kernel
def outlier_probabilities(
    plof: wp.array[wp.float32],
    plof_sum_squares: wp.array[wp.float32],
    scale: wp.float64,
    n: wp.float32,
    out_probability: wp.array[wp.float32],
) -> None:
    # ``outlier_probability`` with the cloud-wide normalizer ``nplof = scale * sqrt(E[plof^2])``
    # formed here from the device sum rather than on the host, so no readback sits between the two
    # passes. Each thread repeats the host form's arithmetic operation for operation -- the mean in
    # ``float32``, then square root, product and reciprocal in ``float64``, each correctly rounded
    # on both devices -- so the scale it narrows to ``float32`` is the host's to the bit. A cloud
    # with no spread (every plof zero) scores zero.
    i = wp.int32(wp.tid())
    normalizer = scale * wp.sqrt(wp.float64(plof_sum_squares[0] / n))
    probability = wp.float32(0.0)
    if normalizer > wp.float64(0.0):
        inverse = wp.float32(wp.float64(1.0) / (normalizer * SQRT2_F64))
        probability = outlier_probability(plof[i], inverse)
    out_probability[i] = probability


@wp.func
def is_statistical_outlier(
    mean_distance: wp.float32, count: wp.int32, threshold: wp.float32
) -> wp.bool:
    # Open3D's ``remove_statistical_outlier`` keeps a point when its mean neighbour distance is
    # strictly positive and strictly below the cloud threshold; everything else -- an empty
    # neighbourhood, a coincident one, or a far one -- is an outlier.
    return count == 0 or mean_distance <= 0.0 or mean_distance >= threshold


@wp.func
def counted_cloud_mean(totals: wp.array[wp.float64]) -> wp.float64:
    # The cloud mean over the counted rows, off ``neighbor_distance_moments``' ``(count, total)``
    # slots -- the division the host used to do after reading them back, in the same ``float64``.
    return totals[1] / totals[0]


@wp.func
def has_cloud_deviation(totals: wp.array[wp.float64]) -> wp.bool:
    # A (ddof = 1) cloud deviation needs two counted rows. The one rule both the deviation pass and
    # the mask launch branch on: below it the first adds nothing and the second disables the
    # threshold, so the two must never disagree about which side a cloud is on.
    return totals[0] >= wp.float64(2.0)


@wp.kernel
def accumulate_counted_deviation(
    count: wp.array[wp.int32],
    mean_distance: wp.array[wp.float32],
    totals: wp.array[wp.float64],
    stride: wp.int32,
    out_deviation: wp.array[wp.float64],
) -> None:
    # The squared-deviation sum behind ``statistical_outlier_mask``'s cloud deviation, into the
    # ``out_deviation`` partials, centred on the mean of the ``(count, total)`` pair
    # ``neighbor_distance_moments`` has already folded into ``totals`` -- so the mean never leaves
    # the device. Each term is the ``float32`` ``(value - center)^2`` around the ``float32`` cloud
    # mean for a counted row, 0 for an empty one, so empty rows neither shift the mean nor inflate
    # the deviation; the terms are summed in ``float64``, which is also what the
    # Open3D reference accumulates in. A cloud with fewer than two counted rows has no deviation
    # and adds nothing (the mask kernel disables the threshold there).
    chunk, lane = wp.tid()
    offset, n_rows = block_chunk_1d(count.shape[0], chunk)
    if n_rows <= 0:
        return
    total = wp.float64(0.0)
    # Launch-uniform; a block with no deviation to form still stores its zero row.
    if has_cloud_deviation(totals):
        center = wp.float32(counted_cloud_mean(totals))
        for k in range(lane, n_rows, wp.block_dim()):
            term = wp.float32(0.0)
            if count[offset + k] != 0:
                d = mean_distance[offset + k] - center
                term = d * d
            total = total + wp.float64(term)
    store_block_total(chunk, lane, total, out_deviation, 0, stride, last_ticket)


@wp.kernel
def statistical_outlier_from_totals(
    mean_distance: wp.array[wp.float32],
    count: wp.array[wp.int32],
    totals: wp.array[wp.float64],
    deviation: wp.array[wp.float64],
    std_ratio: wp.float64,
    out_mask: wp.array[wp.bool],
) -> None:
    # ``is_statistical_outlier`` at the cloud threshold ``mean + std_ratio * std`` (ddof = 1), with
    # the threshold formed from the ``(count, total)`` slots and the deviation in ``float64`` and
    # rounded once to ``float32``. Fewer than two counted rows give no deviation: the threshold is
    # then ``inf``, which disables only the distance third of the predicate and keeps the empty- and
    # coincident-neighbourhood halves.
    i = wp.int32(wp.tid())
    threshold = wp.float32(FLOAT32_INF_CONSTANT)
    if has_cloud_deviation(totals):
        cloud_std = wp.sqrt(deviation[0] / (totals[0] - wp.float64(1.0)))
        threshold = wp.float32(counted_cloud_mean(totals) + std_ratio * cloud_std)
    out_mask[i] = is_statistical_outlier(mean_distance[i], count[i], threshold)


@wp.kernel
def radius_outlier_flags(
    points: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    min_neighbors: wp.int32,
    out_mask: wp.array[wp.bool],
) -> None:
    # A point is a radius outlier when its ball holds at most ``min_neighbors`` points, itself
    # included: ``neighbors.query_ball_count``'s count, compared in the launch that forms it.
    i = wp.int32(wp.tid())
    count = ball_count_in_radius(points, ACCEL_HASHGRID, grid_id, points[i], radius)
    out_mask[i] = count <= min_neighbors


@wp.kernel(enable_backward=False, module="unique")
def radius_outlier_flags_tiled(
    points: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    cell_width: wp.float32,
    cell_width_inv: wp.float32,
    resolution: wp.int32,
    min_neighbors: wp.int32,
    out_mask: wp.array[wp.bool],
) -> None:
    # ``radius_outlier_flags`` a block a point, its lanes counting the ball's hash-grid cells side
    # by side (``neighbors.ball_count_in_cells``) for few points; the same count, so the same mask.
    i, lane = wp.tid()
    c = ball_count_in_cells(
        points, grid_id, points[i], radius, cell_width, cell_width_inv, resolution, lane
    )
    total = wp.tile_sum(wp.tile(c))
    if lane == 0:
        out_mask[i] = total[0] <= min_neighbors


@wp.kernel(enable_backward=False, module="unique")
def radius_outlier_flags_together(
    points: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    min_neighbors: wp.int32,
    order: wp.array[wp.int32],
    out_mask: wp.array[wp.bool],
) -> None:
    # ``radius_outlier_flags``, the balls of a warp's points together (``neighbors.warp_ball_box``):
    # the same count, so the same mask.
    lane, asks, i = warp_ball_item(wp.int32(wp.tid()), points.shape[0], order)
    q = points[i]
    box = warp_ball_box(grid_id, q, radius, asks)
    count = wp.int32(0)
    if box.together:
        base = wp.int32(0)
        head = wp.int32(0)
        while base < box.cells:
            held, base, head = warp_ball_fill(lane, grid_id, points, box, base, head)
            for t in range(held):
                p, _ = shared_ball_point(t)
                count += wp.where(in_ball(p - q, radius), 1, 0)
            sync_block()
    elif asks:
        count = ball_count_in_radius(points, ACCEL_HASHGRID, grid_id, q, radius)
    if asks:
        out_mask[i] = count <= min_neighbors


@wp.kernel
def small_component_flags(
    labels: wp.array[wp.int32],
    sizes: wp.array[wp.int32],
    max_cluster_size: wp.int32,
    out_mask: wp.array[wp.bool],
) -> None:
    # A point is a cluster outlier when its component holds at most ``max_cluster_size`` points.
    i = wp.int32(wp.tid())
    out_mask[i] = sizes[labels[i]] <= max_cluster_size


@wp.func
def symmetric_eigenvector(m: wp.mat33d, eigenvalue: wp.float64) -> wp.vec3d:
    # A (not unit) eigenvector of the symmetric ``m`` for a non-repeating ``eigenvalue``: the
    # largest cross product of two rows of ``m - eigenvalue I``, first of ``(0, 1)``, ``(1, 2)``,
    # ``(2, 0)`` on a tie. The choice of row pair fixes the vector's sign, which a one-sided
    # distance to the plane it spans reads.
    row0 = wp.vec3d(m[0, 0] - eigenvalue, m[0, 1], m[0, 2])
    row1 = wp.vec3d(m[0, 1], m[1, 1] - eigenvalue, m[1, 2])
    row2 = wp.vec3d(m[0, 2], m[1, 2], m[2, 2] - eigenvalue)
    crs01 = wp.cross(row0, row1)
    crs12 = wp.cross(row1, row2)
    crs20 = wp.cross(row2, row0)
    lsq01 = wp.length_sq(crs01)
    lsq12 = wp.length_sq(crs12)
    lsq20 = wp.length_sq(crs20)
    result = crs20
    if lsq01 > lsq12:
        if lsq01 > lsq20:
            result = crs01
    elif lsq12 > lsq20:
        result = crs12
    return result


@wp.func
def smallest_eigenvector_closed_form(m: wp.mat33d) -> wp.vec3d:
    # The unit eigenvector of the symmetric ``m``'s smallest eigenvalue by the closed-form
    # trigonometric solution (Smith's), with its two repeated-root branches: a matrix proportional
    # to the identity gives ``x``; a repeated largest root gives the distinct smallest one's
    # eigenvector; a repeated smallest root gives a vector perpendicular to the largest one's.
    q = (m[0, 0] + m[1, 1] + m[2, 2]) / wp.float64(3.0)
    b = m - wp.diag(wp.vec3d(q, q, q))
    p2 = wp.ddot(b, b)
    p = wp.sqrt(p2 / wp.float64(6.0))
    result = wp.vec3d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0))
    if p > wp.abs(q) * wp.float64(2.220446049250313e-16):
        r = wp.determinant(b) / (wp.float64(2.0) * p * p * p)
        if r <= wp.float64(-1.0):
            result = wp.normalize(symmetric_eigenvector(m, q - wp.float64(2.0) * p))
        elif r >= wp.float64(1.0):
            z = wp.normalize(symmetric_eigenvector(m, q + wp.float64(2.0) * p))
            # ``z`` crossed with the basis vector furthest from it (along its smallest-magnitude
            # coordinate; ``z`` on the ties the comparisons below leave), normalized.
            ax = wp.abs(z[0])
            ay = wp.abs(z[1])
            az = wp.abs(z[2])
            basis = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(1.0))
            if ax < ay:
                if ax < az:
                    basis = wp.vec3d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0))
            elif ay < az:
                basis = wp.vec3d(wp.float64(0.0), wp.float64(1.0), wp.float64(0.0))
            result = wp.normalize(wp.cross(z, basis))
        else:
            phi = wp.acos(r) / wp.float64(3.0)
            smallest = q + wp.float64(2.0) * p * wp.cos(phi + wp.float64(2.0943951023931957))
            result = wp.normalize(symmetric_eigenvector(m, smallest))
    return result


# Steps a ball's radius is cut into for the plane test's moments. An offset is at most this many
# steps an axis, a product of two 40 bits, so an ``int64`` sum holds eight million points exactly;
# a step, a millionth of the radius, is far below the rounding of the positions themselves.
PLANE_OFFSET_STEPS = wp.float32(1048576.0)


@wp.func
def plane_offset(offset: wp.vec3, scale: wp.float32) -> wp.vec3l:
    # A neighbour's offset from the ball's centre in whole steps.
    return wp.vec3l(
        wp.int64(wp.int32(wp.round(offset[0] * scale))),
        wp.int64(wp.int32(wp.round(offset[1] * scale))),
        wp.int64(wp.int32(wp.round(offset[2] * scale))),
    )


@wp.func
def add_plane_offset(
    offset: wp.vec3, scale: wp.float32, first: wp.vec3l, squares: wp.vec3l, products: wp.vec3l
) -> tuple[wp.vec3l, wp.vec3l, wp.vec3l]:
    # ``plane_outlier_distance``'s sums with one neighbour's offset added.
    o = plane_offset(offset, scale)
    return (
        first + o,
        squares + wp.cw_mul(o, o),
        products + wp.vec3l(o[0] * o[1], o[0] * o[2], o[1] * o[2]),
    )


@wp.func
def plane_outlier_distance(
    q: wp.vec3,
    count: wp.int32,
    first: wp.vec3l,
    squares: wp.vec3l,
    products: wp.vec3l,
    scale: wp.float32,
) -> wp.float32:
    # Signed distance of ``q`` to the least-squares plane of ``count`` points from the sums of
    # their ``plane_offset``s from ``q``, of the squares and of the products ``xy``, ``xz``,
    # ``yz``; ``0`` with fewer than three. The plane is the centred covariance's
    # smallest-eigenvalue eigenvector through the centroid (``smallest_eigenvector_closed_form``),
    # narrowed to ``float32`` with its offset before the distance is formed, as the reference
    # forms it.
    distance = wp.float32(0.0)
    if count >= 3:
        step = wp.float64(1.0) / wp.float64(scale)
        weight = wp.float64(1.0) / wp.float64(count)
        mean = weight * step * wp.vec3d(first)
        area = weight * step * step
        xx = area * wp.float64(squares[0]) - mean[0] * mean[0]
        yy = area * wp.float64(squares[1]) - mean[1] * mean[1]
        zz = area * wp.float64(squares[2]) - mean[2] * mean[2]
        xy = area * wp.float64(products[0]) - mean[0] * mean[1]
        xz = area * wp.float64(products[1]) - mean[0] * mean[2]
        yz = area * wp.float64(products[2]) - mean[1] * mean[2]
        normal = smallest_eigenvector_closed_form(wp.mat33d(xx, xy, xz, xy, yy, yz, xz, yz, zz))
        offset = wp.float32(wp.dot(normal, wp.vec3d(q) + mean))
        distance = wp.dot(wp.vec3(normal), q) - offset
    return distance


@wp.func
def ball_plane_moments(
    points: wp.array[wp.vec3],
    grid_id: wp.uint64,
    i: wp.int32,
    radius: wp.float32,
    scale: wp.float32,
) -> tuple[wp.int32, wp.vec3l, wp.vec3l, wp.vec3l]:
    # ``plane_outlier_distance``'s count and sums over the other points in point ``i``'s ball.
    q = points[i]
    count = wp.int32(0)
    first = wp.vec3l()
    squares = wp.vec3l()
    products = wp.vec3l()
    query = wp.hash_grid_query(grid_id, q, radius)
    j = wp.int32(0)
    while wp.hash_grid_query_next(query, j):
        offset = points[j] - q
        if j != i and in_ball(offset, radius):
            count += 1
            first, squares, products = add_plane_offset(offset, scale, first, squares, products)
    return count, first, squares, products


@wp.kernel
def plane_outlier_flags(
    points: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    height: wp.float32,
    one_sided: wp.int32,
    out_mask: wp.array[wp.bool],
) -> None:
    # A point is a plane outlier when its signed distance to the least-squares plane of the
    # *other* points in its ball (``plane_outlier_distance``) exceeds ``height`` (its magnitude
    # does, unless ``one_sided``).
    i = wp.int32(wp.tid())
    scale = PLANE_OFFSET_STEPS / radius
    count, first, squares, products = ball_plane_moments(points, grid_id, i, radius, scale)
    distance = plane_outlier_distance(points[i], count, first, squares, products, scale)
    out_mask[i] = wp.where(one_sided != 0, distance, wp.abs(distance)) > height


@wp.kernel(enable_backward=False, module="unique")
def plane_outlier_flags_together(
    points: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    height: wp.float32,
    one_sided: wp.int32,
    order: wp.array[wp.int32],
    out_mask: wp.array[wp.bool],
) -> None:
    # ``plane_outlier_flags``, the balls of a warp's points together
    # (``neighbors.warp_ball_box``): the same integer sums, so the same mask.
    lane, asks, i = warp_ball_item(wp.int32(wp.tid()), points.shape[0], order)
    q = points[i]
    scale = PLANE_OFFSET_STEPS / radius
    box = warp_ball_box(grid_id, q, radius, asks)
    count = wp.int32(0)
    first = wp.vec3l()
    squares = wp.vec3l()
    products = wp.vec3l()
    if box.together:
        base = wp.int32(0)
        head = wp.int32(0)
        while base < box.cells:
            held, base, head = warp_ball_fill(lane, grid_id, points, box, base, head)
            for t in range(held):
                p, j = shared_ball_point(t)
                offset = p - q
                if j != i and in_ball(offset, radius):
                    count += 1
                    first, squares, products = add_plane_offset(
                        offset, scale, first, squares, products
                    )
            sync_block()
    elif asks:
        count, first, squares, products = ball_plane_moments(points, grid_id, i, radius, scale)
    if asks:
        distance = plane_outlier_distance(q, count, first, squares, products, scale)
        out_mask[i] = wp.where(one_sided != 0, distance, wp.abs(distance)) > height


@wp.func
def normal_outlier_angle(normal: wp.vec3, total: wp.vec3) -> wp.float32:
    # The angle in radians from ``normal`` to the mean direction ``total`` of the other normals in
    # the ball, ``atan2(|n x s|, n . s)``, or ``180`` when ``total`` is shorter than ``0.3``, too
    # little agreement to define a direction.
    angle = wp.float32(180.0)
    if wp.length_sq(total) >= wp.float32(0.09):
        direction = wp.normalize(total)
        angle = wp.atan2(wp.length(wp.cross(normal, direction)), wp.dot(normal, direction))
    return angle


@wp.func
def ball_normal_sum(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    grid_id: wp.uint64,
    i: wp.int32,
    radius: wp.float32,
) -> wp.vec3:
    # The sum of the normals of the other points in point ``i``'s ball.
    q = points[i]
    total = wp.vec3()
    query = wp.hash_grid_query(grid_id, q, radius)
    j = wp.int32(0)
    while wp.hash_grid_query_next(query, j):
        if j != i and in_ball(points[j] - q, radius):
            total += normals[j]
    return total


@wp.kernel
def normal_outlier_flags(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    max_angle: wp.float32,
    out_mask: wp.array[wp.bool],
) -> None:
    # A point is a normal outlier when ``normal_outlier_angle`` of its normal against the *other*
    # points' normals in its ball exceeds ``max_angle``. ``normal_outlier_flags_tiled`` is the same
    # test with the ball's cells walked by a block's lanes, for few points, and
    # ``normal_outlier_flags_together`` with a warp's balls gathered at once, for many.
    i = wp.int32(wp.tid())
    total = ball_normal_sum(points, normals, grid_id, i, radius)
    out_mask[i] = normal_outlier_angle(normals[i], total) > max_angle


@wp.kernel(enable_backward=False, module="unique")
def normal_outlier_flags_together(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    max_angle: wp.float32,
    order: wp.array[wp.int32],
    out_mask: wp.array[wp.bool],
) -> None:
    # ``normal_outlier_flags``, the balls of a warp's points together
    # (``neighbors.warp_ball_box``): the same normals in the same order, so the same mask.
    lane, asks, i = warp_ball_item(wp.int32(wp.tid()), points.shape[0], order)
    q = points[i]
    box = warp_ball_box(grid_id, q, radius, asks)
    total = wp.vec3()
    if box.together:
        held_normals = wp.array(ptr=shared_ball_values(), shape=(WARP_BALL_POINTS,), dtype=wp.vec3)
        base = wp.int32(0)
        head = wp.int32(0)
        while base < box.cells:
            held, base, head = warp_ball_fill(lane, grid_id, points, box, base, head)
            for at in range(lane, held, WARP_BALL_BLOCK_DIM):
                _p, j = shared_ball_point(at)
                held_normals[at] = normals[j]
            sync_block()
            for t in range(held):
                p, j = shared_ball_point(t)
                if j != i and in_ball(p - q, radius):
                    total += held_normals[t]
            sync_block()
    elif asks:
        total = ball_normal_sum(points, normals, grid_id, i, radius)
    if asks:
        out_mask[i] = normal_outlier_angle(normals[i], total) > max_angle


@wp.kernel(enable_backward=False, module="unique")
def normal_outlier_flags_tiled(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    cell_width: wp.float32,
    cell_width_inv: wp.float32,
    resolution: wp.int32,
    max_angle: wp.float32,
    out_mask: wp.array[wp.bool],
) -> None:
    # ``normal_outlier_flags`` a block a point, its lanes summing the normals of the ball's cells
    # side by side (``neighbors.ball_cell_box`` / ``ball_cell_probe``) and ``wp.tile_sum`` adding
    # the lanes in a fixed tree. The ``float32`` sum takes another order than the one-thread walk's,
    # so a point at the threshold may read the other way, the same way on every run; against a
    # ``float64`` sum over the same balls neither form misjudged a point (noisy normals on 2.5 k to
    # 41 k points, radii of 2 and 4 edges, threshold at the median angle). Call 0.32-0.78x the
    # one-thread walk over cells of twice the radius.
    i, lane = wp.tid()
    q = points[i]
    first, counts = ball_cell_box(q, radius, cell_width_inv, resolution)
    total = wp.vec3()
    for c in range(lane, counts[0] * counts[1] * counts[2], wp.block_dim()):
        probe = ball_cell_probe(first, counts, c, cell_width)
        j = wp.int32(0)
        query = wp.hash_grid_query(grid_id, probe, cell_width * wp.float32(0.25))
        while wp.hash_grid_query_next(query, j):
            if j != i and in_ball(points[j] - q, radius):
                total += normals[j]
    summed = wp.tile_sum(wp.tile(total, preserve_type=True))[0]
    if lane == 0:
        out_mask[i] = normal_outlier_angle(normals[i], summed) > max_angle


@wp.func
def is_finite_point(point: wp.vec3) -> wp.bool:
    # All three coordinates finite -- the row predicate behind ``point_finite_mask``. Any one NaN
    # or infinity condemns the point, which is what a downstream tree build or covariance fit
    # needs: a single non-finite coordinate poisons every reduction the point enters.
    return wp.isfinite(point[0]) and wp.isfinite(point[1]) and wp.isfinite(point[2])


@wp.func
def zero_normalized_bits(value: wp.float32) -> wp.int32:
    # The coordinate's ``float32`` bit pattern, with ``-0.0`` folded onto ``+0.0``. ``wp.cast`` is a
    # bit reinterpretation, so it separates the two zeros -- and IEEE-754 equality does not, which
    # is the rule an exact-equality dedup has to reproduce. Every other value is its own bits.
    if value == 0.0:
        return wp.int32(0)
    return wp.cast(value, wp.int32)


@wp.func
def position_hash_slot(point: wp.vec3, mask: wp.int32) -> wp.int32:
    # The home slot of a position's bit pattern. A colliding slot is resolved by
    # ``point_duplicate_first``'s exact comparison, never trusted.
    return hash_slot_words3(
        zero_normalized_bits(point[0]),
        zero_normalized_bits(point[1]),
        zero_normalized_bits(point[2]),
        mask,
    )


@wp.kernel
def point_duplicate_first(
    points: wp.array[wp.vec3],
    mask: wp.int32,
    out_first: wp.array[wp.int32],
    out_slot: wp.array[wp.int32],
) -> None:
    # One open-addressing table of point indices, ``-1`` empty. A point claims an empty slot with
    # ``atomic_cas``; an occupied slot holds *some* point of its class, which is enough to compare
    # against, because every member of a class has the same position. Once a point has found its
    # class slot it lowers the slot to its own index with ``atomic_min`` -- a member's index never
    # reads as empty, so the probe of a concurrent thread is unaffected -- and after the launch
    # every class slot holds its smallest index: the first occurrence, whatever the arrival order.
    # ``out_first`` must arrive filled with ``-1``; it leaves holding the minima.
    i = wp.int32(wp.tid())
    point = points[i]
    h = position_hash_slot(point, mask)
    while True:
        prev = wp.atomic_cas(out_first, h, wp.int32(-1), i)
        if prev == wp.int32(-1):
            break
        # Exact position equality under the dedup's rule: equal ``float32`` bit patterns with the
        # two zeros folded together, so two identical ``NaN`` rows are one position and ``-0.0``
        # is ``+0.0``.
        other = points[prev]
        if (
            zero_normalized_bits(other[0]) == zero_normalized_bits(point[0])
            and zero_normalized_bits(other[1]) == zero_normalized_bits(point[1])
            and zero_normalized_bits(other[2]) == zero_normalized_bits(point[2])
        ):
            wp.atomic_min(out_first, h, i)
            break
        h = next_slot(h, mask)
    out_slot[i] = h


@wp.kernel
def point_duplicate_from_first(
    first: wp.array[wp.int32], slot: wp.array[wp.int32], out_mask: wp.array[wp.bool]
) -> None:
    # A point is a duplicate unless it is its class's smallest index.
    i = wp.int32(wp.tid())
    out_mask[i] = first[slot[i]] != i


# Lanes per block for ``farthest_point_sample_block``, keyed on the cloud size. The kernel is one
# persistent block, so this is the whole launch's width and there is nothing else to tune.
#
# **Three brackets, and the middle one is what a Warp 1.17 re-probe added.** The original reading
# was taken on Warp 1.16 against the capture-and-replay loop this kernel replaced and sampled only
# two widths, which is why it read as two brackets. A finer sweep -- interleaved, with the selected
# index buffer **identical at every width in every row**, so this is a pure cost choice -- shows a
# third bracket in between that the coarse one straddled: a small cloud wants a narrow block, a
# large one wants the widest, and there is a real middle band that wants 512.
#
# The brackets are **not** an artefact of ``count``: re-run at a quarter of the sample count, the
# best width is the same at every size. Against the two-bracket dispatch this replaces the win is
# largest exactly at the old crossover, where a cloud that wants 512 lanes was handed 1 024. 2 048
# is where 256 and 512 measure a tie, which is what makes it a safe boundary in either direction.
#
# A constant whose sweep sampled only two values has not been shown to be a two-bracket problem.
FARTHEST_BLOCK_SMALL = 256
FARTHEST_BLOCK_MID = 512
FARTHEST_BLOCK_MID_FROM = 2048
FARTHEST_BLOCK_LARGE = 1024
FARTHEST_BLOCK_LARGE_FROM = 6144


@wp.func
def fold_farthest_distance(
    points: wp.array[wp.vec3],
    chosen: wp.vec3,
    i: wp.int32,
    first: wp.bool,
    min_distance_sq: wp.array[wp.float32],
) -> wp.int64:
    # One point's round of the greedy sweep: fold the newest sample into its running squared
    # distance to the chosen set (the distance itself on the ``first`` round, which is what
    # initializes the scratch) and return its ``pack_farthest_key``. Shared by the one-block sweep
    # and the multi-block rounds, whose arg-max over these keys is the same whatever the split.
    distance_sq = wp.length_sq(points[i] - chosen)
    if not first:
        distance_sq = wp.min(min_distance_sq[i], distance_sq)
    min_distance_sq[i] = distance_sq
    return pack_farthest_key(distance_sq, i)


@wp.kernel
def farthest_point_sample_block(
    points: wp.array[wp.vec3],
    start: wp.int32,
    count: wp.int32,
    min_distance_sq: wp.array[wp.float32],
    out_selected: wp.array[wp.int32],
) -> None:
    # The whole greedy sweep in one persistent block: ``count - 1`` rounds, each folding the point
    # just selected into every point's running distance to the chosen set and taking the global
    # arg-max, with ``wp.tile_max`` as both the reduction and the round barrier. Lane ``t`` owns
    # the points ``t, t + block_dim, ...`` throughout, so no other synchronization is needed --
    # including none between the initialization below and the first round.
    #
    # Why a single block wins here where it loses elsewhere (a block a loop lost in the hole-filling
    # DP): a round is ``n`` distance updates, which one SM
    # finishes in about a microsecond, and the alternative -- one launch per round, even replayed
    # from a captured graph -- paid more than that in launch cost with the device idle. So the
    # per-round cost is what moved. That holds while a round fits one SM; a large cloud on CUDA
    # takes ``farthest_point_round`` instead (see ``FARTHEST_ROUNDS_FROM``). The tie-break is the
    # shipped one: ``pack_farthest_key`` orders equal distances towards the lower index, and the
    # block max over those keys is the same maximum whatever lane holds it, so the selection is
    # reproducible and matches the reference's strict ``>`` arg-max.
    #
    # ``min_distance_sq`` is caller-allocated scratch, initialized here rather than by ``wp.full``
    # so the wrapper is one launch. The stride is ``wp.block_dim()`` rather than the constant so the
    # kernel is also correct on the CPU device, where ``wp.launch_tiled`` runs one lane per block
    # and ``wp.block_dim()`` reads 1: that lane walks the whole cloud each round and the tile max
    # returns its own key.
    _block, t = wp.tid()
    n = points.shape[0]
    stride = wp.block_dim()
    for i in range(t, n, stride):
        min_distance_sq[i] = wp.inf
    chosen_index = start
    if t == 0:
        out_selected[0] = start
    for step in range(1, count):
        chosen = points[chosen_index]
        best = wp.int64(-1)
        for i in range(t, n, stride):
            best = wp.max(best, fold_farthest_distance(points, chosen, i, False, min_distance_sq))
        chosen_index = unpack_ranked_index(block_max(best))
        if t == 0:
            out_selected[step] = chosen_index


# When ``farthest_point_sample`` runs on CUDA as one launch a round over many blocks
# (``farthest_point_round``, replayed ``FARTHEST_ROUNDS_PER_REPLAY`` rounds a body) instead of one
# persistent block: from ``FARTHEST_ROUNDS_FROM`` points and ``FARTHEST_ROUNDS_FROM_WORK`` points
# times samples. A round of the one block streams the whole cloud through one SM, ~0.23 ns a point
# (15 us a round at 64 k points, 90 ms for 1 024 samples of 437 k), where a replayed round costs
# ~3.3 us at any size to 437 k and the recording ~0.2 ms once (2026-11-10, CUDA): the rounds took
# 1 024 samples of 16 k random points 0.71x, 64 k 0.22x; 64 samples of 8 k lost 2.0x and of 32 k
# won 0.71x. One point a lane: 1 024 a block cost 1.7x, 4 096 4.2x; 16 rounds a body 0.94x at
# 64 k but 1.08x at 64 samples.
FARTHEST_ROUNDS_FROM = 1 << 14
FARTHEST_ROUNDS_FROM_WORK = 1 << 21
FARTHEST_ROUND_ITEMS_PER_BLOCK = TILE_1D
FARTHEST_ROUNDS_PER_REPLAY = 8


@wp.kernel
def farthest_point_round(
    points: wp.array[wp.vec3],
    start: wp.int32,
    count: wp.int32,
    n_blocks: wp.int32,
    step: wp.int32,
    state: wp.array[wp.int32],
    keys: wp.array[wp.int64],
    min_distance_sq: wp.array[wp.float32],
    out_selected: wp.array[wp.int32],
) -> None:
    # Round ``LOOP_ROUND + step`` of ``farthest_point_sample_block``'s sweep over the whole grid,
    # ``step`` its place in a replayed body of ``FARTHEST_ROUNDS_PER_REPLAY``: each block folds its
    # points (``fold_farthest_distance``) and commits its arg-max key by ``atomic_max`` into the
    # round's slot of ``keys`` (seeded ``-1``), which the next launch reads as its sample. The
    # maximum is the one block's key exactly, so the selection is the same. Round ``count`` only
    # writes the last sample, and a round past it returns: the idle tail of the last body. A bid
    # already beaten is skipped (``atomic_max_unless_above``): every block of a round bids on one
    # slot, 1 709 on ``dragon``, and the plain atomic cost 1.3x there and 1.4-1.5x on ``lucy``.
    block, lane = wp.tid()
    sample = state[LOOP_ROUND] + step
    if sample > count:
        return
    chosen_index = start
    if sample > 1:
        chosen_index = unpack_ranked_index(keys[sample - 1])
    if block == 0 and lane == 0:
        out_selected[sample - 1] = chosen_index
        state[LOOP_PROGRESS] = 1
    if sample == count:
        return
    chosen = points[chosen_index]
    first = sample == 1
    best = wp.int64(-1)
    stride = n_blocks * wp.block_dim()
    for i in range(block * wp.block_dim() + lane, points.shape[0], stride):
        best = wp.max(best, fold_farthest_distance(points, chosen, i, first, min_distance_sq))
    block_best = block_max(best)
    if lane == 0:
        atomic_max_unless_above(keys, sample, block_best)


# Directions one ``hull_support_extremes`` thread may reduce together: the point it loads is dotted
# with each of them from registers, so the cloud is streamed ``n_directions / width`` times rather
# than ``n_directions`` times -- the kernel is bound by that traffic, not by its arithmetic. Each
# launch takes the widest that still leaves ``REGISTER_BLOCK_MIN_THREADS`` threads
# (``RegisterBlockedTable.launch_shape``), since grouping directions divides the grid: 8 directions
# a thread is 2.7-3.1x on a 0.5 M-point cloud and 4.5-11x on 14 M against one, 16 is slower than 8,
# and a 36 k-point cloud has too few slices to group at all.
SUPPORT_DIRECTION_WIDTHS = (8, 4, 2, 1)


def _hull_support_extremes_kernel(width: int) -> wp.Kernel:
    """Build ``hull_support_extremes`` over ``width`` directions per thread."""
    extremes_t = wp.types.vector(length=width, dtype=wp.float32)
    directions_t = wp.types.matrix(shape=(width, 3), dtype=wp.float32)

    def hull_support_extremes(
        points: wp.array[wp.vec3],
        directions: wp.array[wp.vec3],
        n_slices: wp.int32,
        out_best_max: wp.array[wp.float32],
        out_best_neg_min: wp.array[wp.float32],
        out_slice_max: wp.array2d[wp.float32],
        out_slice_min: wp.array2d[wp.float32],
    ) -> None:
        # Thread ``(b, j)`` reduces directions ``b * width ..`` over slice ``j``. Max and min are
        # exact, so the grouping changes no extreme. The minimum is kept negated, as the maximum of
        # the negated values (negation is exact), so both start from ``-inf`` in one filled buffer.
        #
        # ``out_slice_max`` / ``out_slice_min`` keep a bound on each ``(direction, slice)`` extreme
        # for the filtered sweeps after this one (``support_indices``, ``mark_hull_support``): a
        # slice whose bound does not reach a direction's threshold holds no point that does, so
        # only the few that do are walked again. Both may be null descriptors (``None``).
        b, j = wp.tid()
        n_p = points.shape[0]
        n_dir = directions.shape[0]
        k0 = b * width
        # Strided slice, NOT a contiguous chunk: consecutive threads read consecutive points, so the
        # loads coalesce, and each thread contributes one atomic instead of one per point.
        #
        # Lane-free because the threads partition the **outer** work -- the cloud this reduction is
        # over -- rather than a sequence one block owns, so there is no `wp.block_dim()` for them to
        # stride by and a `wp.tile_max(wp.tile(...))` cannot be reached from here without changing
        # the launch. `wp.launch_tiled` runs one lane per block on the CPU device through Warp 1.20,
        # and that lane would then cover `1/block_dim` of the slice.
        # `farthest_point_sample_block` below is the other side of the rule, and reduces with
        # `wp.tile_max` on both devices because its stride *is* `wp.block_dim()`.
        #
        # **Converting this to one block per direction was measured and refuted**, which is worth
        # recording because the analogous rewrite of `kernels/visibility.py::obscurance` was a large
        # win and the shapes look alike. They are not: `obscurance` launched `dim = n_points` with
        # no second dimension, so the outer dimension alone was starving the device, while this
        # kernel's *slice* dimension is what fills it. Collapsing that into `block_dim` lanes leaves
        # one block per direction: measured with answers bit-identical, that is a win on a small
        # cloud -- where the call is already microseconds -- and a several-fold **loss** on a large
        # one, which is a decline. Do not re-propose it from the comment
        # above.
        dirs = directions_t()
        for d in range(width):
            if k0 + d < n_dir:
                dirs[d] = directions[k0 + d]
        local_max = extremes_t(-FLOAT32_INF_CONSTANT)
        local_min = extremes_t(FLOAT32_INF_CONSTANT)
        local_scale = extremes_t(0.0)
        tables = out_slice_max.shape[0] > 0
        for i in range(j, n_p, n_slices):
            point = points[i]
            for d in range(width):
                distance = wp.dot(dirs[d], point)
                local_max[d] = wp.max(local_max[d], distance)
                local_min[d] = wp.min(local_min[d], distance)
            if tables:
                magnitude = wp.abs(point)
                for d in range(width):
                    local_scale[d] = wp.max(local_scale[d], wp.dot(wp.abs(dirs[d]), magnitude))

        for d in range(width):
            k = k0 + d
            if k < n_dir:
                if tables:
                    # The sweeps that read these recompute each dot product in other code, where
                    # FMA contraction may round it differently (see ``SUPPORT_TIE_SLACK``), so a
                    # bare extreme could sit a ULP inside a point's recomputed value and skip it.
                    # Widened by a bound on that rounding difference -- a few units in the last
                    # place of ``sum |d_i p_i|``, the magnitude every term of the dot carries --
                    # the filter is conservative, never exact-only.
                    margin = wp.float32(1e-6) * local_scale[d]
                    out_slice_max[k, j] = local_max[d] + margin
                    out_slice_min[k, j] = local_min[d] - margin
                # A slice past the end of the cloud contributes nothing.
                if local_max[d] > -FLOAT32_INF_CONSTANT:
                    wp.atomic_max(out_best_max, k, local_max[d])
                    wp.atomic_max(out_best_neg_min, k, -local_min[d])

    return wp.kernel(hull_support_extremes, name=f"hull_support_extremes_{width}")


HULL_SUPPORT_EXTREMES = RegisterBlockedTable(
    "hull_support_extremes", _hull_support_extremes_kernel, SUPPORT_DIRECTION_WIDTHS
)


@wp.func
def support_thresholds(
    best_max: wp.array[wp.float32],
    best_neg_min: wp.array[wp.float32],
    tolerance: wp.float32,
    k: wp.int32,
) -> tuple[wp.float32, wp.float32]:
    """Direction ``k``'s ``(upper, lower)`` support thresholds, from its max and negated min."""
    # A point supports direction ``k`` when its support value reaches ``upper`` (along ``+n``) or
    # ``lower`` (along ``-n``). The slack scales with the per-direction support extent so the test
    # is scale-invariant and stays above the float32 dot-product noise floor. Shared by
    # `mark_hull_support` and `support_indices`, which both tie-break against it: a future change
    # to the formula (e.g. a different scale-invariance fix) has one definition to change rather
    # than two that can drift.
    best_min = -best_neg_min[k]
    slack = tolerance * (best_max[k] - best_min)
    return best_max[k] - slack, best_min + slack


@wp.func
def mark_support_slice(
    points: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    best_max: wp.array[wp.float32],
    best_neg_min: wp.array[wp.float32],
    tolerance: wp.float32,
    stride: wp.int32,
    slice_max: wp.array2d[wp.float32],
    slice_min: wp.array2d[wp.float32],
    k: wp.int32,
    j: wp.int32,
    out_marks: Any,
    mark: Any,
) -> None:
    """Write ``mark`` at every point of slice ``(k, j)`` that supports direction ``k``."""
    # Thread ``(k, j)`` tests points ``j, j + stride, ...`` against direction ``k``. Two launch
    # shapes, one rule: one thread per point (``stride`` the point count, the slice tables
    # ``None``), or one per ``(direction, slice)`` of ``hull_support_extremes``' launch with its
    # slice tables, walking a slice only if the slice's own extreme reaches one of the direction's
    # two thresholds -- every point the exhaustive test would mark lies in such a slice, since its
    # support value is the same ``wp.dot`` the slice extreme was folded from.
    # A hemisphere direction n covers both +n (max, supports the vertex farthest
    # along n) and -n (min, supports the vertex farthest along -n).
    direction = directions[k]
    upper, lower = support_thresholds(best_max, best_neg_min, tolerance, k)
    if slice_max.shape[0] > 0:
        if slice_max[k, j] < upper and slice_min[k, j] > lower:
            return
    for i in range(j, points.shape[0], stride):
        distance = wp.dot(direction, points[i])
        if distance >= upper or distance <= lower:
            out_marks[i] = mark


@wp.kernel
def mark_hull_support(
    points: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    best_max: wp.array[wp.float32],
    best_neg_min: wp.array[wp.float32],
    tolerance: wp.float32,
    stride: wp.int32,
    slice_max: wp.array2d[wp.float32],
    slice_min: wp.array2d[wp.float32],
    out_mask: wp.array[wp.bool],
) -> None:
    # ``convex_subset_mask``'s bool mask. ``flag_hull_support`` differs only in writing ``int32``
    # ``1`` flags that ``convex_subset`` scans in place.
    k, j = wp.tid()
    mark_support_slice(
        points,
        directions,
        best_max,
        best_neg_min,
        tolerance,
        stride,
        slice_max,
        slice_min,
        k,
        j,
        out_mask,
        True,
    )


@wp.kernel
def flag_hull_support(
    points: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    best_max: wp.array[wp.float32],
    best_neg_min: wp.array[wp.float32],
    tolerance: wp.float32,
    stride: wp.int32,
    slice_max: wp.array2d[wp.float32],
    slice_min: wp.array2d[wp.float32],
    out_flags: wp.array[wp.int32],
) -> None:
    # ``mark_hull_support`` writing ``int32`` ``1`` flags, the input of an in-place scan.
    k, j = wp.tid()
    mark_support_slice(
        points,
        directions,
        best_max,
        best_neg_min,
        tolerance,
        stride,
        slice_max,
        slice_min,
        k,
        j,
        out_flags,
        wp.int32(1),
    )


@wp.kernel
def support_indices(
    points: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    best_max: wp.array[wp.float32],
    best_neg_min: wp.array[wp.float32],
    tolerance: wp.float32,
    stride: wp.int32,
    slice_max: wp.array2d[wp.float32],
    out_support: wp.array[wp.int32],
) -> None:
    # ``mark_hull_support``'s two launch shapes, for the upper threshold alone, stopping at a
    # thread's first attaining point -- its points ascend, so that is its lowest.
    k, j = wp.tid()
    upper, _lower = support_thresholds(best_max, best_neg_min, tolerance, k)
    if slice_max.shape[0] > 0:
        if slice_max[k, j] < upper:
            return
    direction = directions[k]
    for i in range(j, points.shape[0], stride):
        if wp.dot(direction, points[i]) >= upper:
            # Lowest attaining index wins, so the shell is identical across launches even when
            # several points tie for the support along a direction. A read before the atomic
            # (``atomic_min_unless_below``) measured 0.99-1.00x on dragon ``convex_superset_mask``.
            wp.atomic_min(out_support, k, i)
            break


@wp.kernel
def shell_bounds(shell_vertices: wp.indexedarray[wp.vec3], out_shell: wp.array[wp.vec4]) -> None:
    # One block: the shell has a few hundred vertices at most, and reducing on device keeps the
    # support sweep and the tetrahedron build in one launch chain with no host readback between.
    # ``shell_vertices`` is the points gathered through the support indices as a Python-scope
    # ``wp.indexedarray`` view, so neither this kernel nor ``tetrahedron_planes`` needs a copy.
    #
    # Lane ``t`` sums the vertices ``t, t + block_dim, ...`` and the block adds the lanes' sums in
    # its fixed tree, so the centroid repeats run to run; on the CPU device the one lane sums in
    # index order. One thread walking the gathers in turn took ~75 us at subdivisions 3.
    #
    # Forming the centroid in every ``tetrahedron_planes`` thread instead (broadcast loads, thread 0
    # publishing the radius) was measured and declined: ``convex_superset_mask`` 1.00-1.05x from
    # ``bunny_decimated`` to ``lucy`` at subdivisions 2 and 3, flat at most cells.
    _block, lane = wp.tid()
    n = shell_vertices.shape[0]
    stride = wp.block_dim()
    total = wp.vec3(0.0, 0.0, 0.0)
    for i in range(lane, n, stride):
        total = total + shell_vertices[i]
    center = block_sum(total) / wp.float32(n)

    # The radius is the length scale the interior margin is measured against, so that the margin is
    # a fraction of the construction's own size rather than of a tetrahedron's aspect ratio.
    radius = wp.float32(0.0)
    for i in range(lane, n, stride):
        radius = wp.max(radius, wp.length(shell_vertices[i] - center))
    radius = block_max(radius)

    # Centroid and radius in one word, which the two kernels after this one read.
    if lane == 0:
        out_shell[0] = wp.vec4(center[0], center[1], center[2], radius)


@wp.func
def outward_plane(p0: wp.vec3, p1: wp.vec3, p2: wp.vec3, interior: wp.vec3) -> wp.vec4:
    """Unit-normal plane through the triangle, oriented so ``interior`` has negative offset."""
    # `predicates.triangle_normal` is exactly this triangle's normalize(cross(...)), including the
    # degenerate-triangle convention (the zero vector) this function's own early return needs.
    normal = triangle_normal(p0, p1, p2)
    if wp.length_sq(normal) <= 0.0:
        return wp.vec4(0.0, 0.0, 0.0, 0.0)
    offset = wp.dot(normal, p0)
    if wp.dot(normal, interior) > offset:
        return wp.vec4(-normal[0], -normal[1], -normal[2], -offset)
    return wp.vec4(normal[0], normal[1], normal[2], offset)


@wp.func
def centroid_offset(point: wp.vec3, centroid: wp.vec3) -> wp.vec3:
    # ``point - centroid``, subtracted in ``float64`` and rounded once, so its error is a few ulps
    # of the offset itself rather than of the coordinates.
    return to_vec3(to_vec3d(point) - to_vec3d(centroid))


@wp.kernel
def tetrahedron_planes(
    shell_vertices: wp.indexedarray[wp.vec3],
    shell_faces: wp.array[wp.int32],
    shell: wp.array[wp.vec4],
    flatness: wp.float32,
    out_planes: wp.array2d[wp.vec4],
    out_valid: wp.array[wp.bool],
) -> None:
    t = wp.int32(wp.tid())
    # Planes in the centroid's frame: ``mark_hull_superset`` tests points there too, so every
    # rounding is relative to the shell's size rather than to how far the cloud sits from the
    # origin (see there).
    apex = wp.vec3(0.0, 0.0, 0.0)
    centroid = leading_point(shell)
    a = centroid_offset(shell_vertices[shell_faces[t * 3 + 0]], centroid)
    b = centroid_offset(shell_vertices[shell_faces[t * 3 + 1]], centroid)
    c = centroid_offset(shell_vertices[shell_faces[t * 3 + 2]], centroid)

    # Scale-free flatness test: the determinant of the three apex edges against their length
    # product. A sliver's face normals are ill-conditioned cross products of nearly parallel edges,
    # and that error is the only one that can cost the superset guarantee, so reject generously --
    # neighbouring well-shaped tetrahedra cover the same region. A wholly degenerate shell (a
    # coplanar or collinear cloud) rejects every tetrahedron, and the filter then keeps all points.
    ea = a - apex
    eb = b - apex
    ec = c - apex
    m = wp.matrix_from_cols(ea, eb, ec)
    if wp.abs(wp.determinant(m)) <= flatness * wp.length(ea) * wp.length(eb) * wp.length(ec):
        out_valid[t] = False
        return

    # Half-space form with *unit* normals, so the interior test below is a true distance and its
    # margin can be a length. Barycentric coordinates would be the cheaper test but their margin is
    # meaningless as a distance: these tetrahedra run from the centroid out to the shell, so a fixed
    # barycentric slack cuts a thick layer off the base and nothing off the sides.
    inner = (apex + a + b + c) / 4.0
    out_planes[t, 0] = outward_plane(a, b, c, inner)
    out_planes[t, 1] = outward_plane(apex, a, b, inner)
    out_planes[t, 2] = outward_plane(apex, b, c, inner)
    out_planes[t, 3] = outward_plane(apex, c, a, inner)
    out_valid[t] = True


# The tetrahedron slices of ``mark_hull_superset`` on CUDA (``RegisterBlockedTable.slice_count``):
# enough to give the launch ``SUPERSET_FILL_THREADS`` threads, none shorter than
# ``SUPERSET_MIN_SLICE`` tetrahedra. A point on the hull clears every tetrahedron, so a cloud of
# few points that are mostly hull vertices is a few thousand threads each walking all of them.
SUPERSET_FILL_THREADS = 1 << 17
SUPERSET_MIN_SLICE = 32


@wp.kernel
def mark_hull_superset(
    points: wp.array[wp.vec3],
    planes: wp.array2d[wp.vec4],
    valid: wp.array[wp.bool],
    shell: wp.array[wp.vec4],
    margin: wp.float32,
    n_slices: wp.int32,
    out_mask: wp.array[wp.bool],
) -> None:
    # Thread ``(i, s)`` tests point ``i`` against the tetrahedra ``s, s + n_slices, ...``. With one
    # slice it writes the point's verdict; with several, ``out_mask`` arrives all ``True`` and a
    # slice holding the point stores ``False``: the same mask whichever slice finds it.
    i, s = wp.tid()
    # In the centroid's frame, as the planes are. Evaluated on raw coordinates the plane test's
    # float32 error grew with the cloud's distance from the origin while ``slack`` scales with its
    # size: a ball of radius 1 centred at 1e3 lost true hull vertices (3 of 1 976 at 200 k points).
    point = centroid_offset(points[i], leading_point(shell))
    # Strict interior only, by a real distance. A point on a tetrahedron's boundary can still be a
    # hull vertex, and requiring it to clear every face by `slack` means float32 error in the plane
    # evaluation can only keep a point that could have been dropped -- never drop a hull vertex.
    slack = margin * shell[0][3]
    n_tetra = valid.shape[0]
    keep = wp.int32(1)
    for t in range(s, n_tetra, n_slices):
        if valid[t]:
            inside = wp.int32(1)
            for f in range(4):
                plane = planes[t, f]
                normal = wp.vec3(plane[0], plane[1], plane[2])
                if wp.dot(normal, point) - plane[3] >= -slack:
                    inside = wp.int32(0)
                    break
            if inside != 0:
                keep = wp.int32(0)
                break
    if n_slices == 1:
        out_mask[i] = keep != 0
    elif keep == 0:
        out_mask[i] = False


@wp.kernel
def clear_rejected(
    indices: wp.array[wp.int32], keep: wp.array[wp.bool], mask: wp.array[wp.bool]
) -> None:
    # ``mask`` arrives ``True`` at every one of ``indices``; those ``keep`` rejects are cleared.
    i = wp.int32(wp.tid())
    if not keep[i]:
        mask[indices[i]] = False


@wp.kernel
def spherical_flip_with_origin(
    points: wp.array[wp.vec3],
    camera_location: wp.vec3,
    radius: wp.float64,
    out_flipped: wp.array[wp.vec3],
) -> None:
    # Katz, Tal and Basri's spherical flip about the camera, Open3D's ``HiddenPointRemoval``:
    # ``d + 2 (radius - |d|) d / |d|`` for ``d = p - camera``, formed in ``float64`` and rounded
    # once, and the camera itself (the origin of the flipped frame) in the trailing slot, launched
    # over ``n + 1`` threads. The visible points are the flipped cloud's hull vertices.
    i = wp.int32(wp.tid())
    if i == points.shape[0]:
        out_flipped[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    d = to_vec3d(points[i]) - to_vec3d(camera_location)
    norm = wp.length(d)
    out_flipped[i] = to_vec3(d + wp.float64(2.0) * (radius - norm) * d / norm)


@wp.kernel
def radial_sort_keys_and_identity(
    points: wp.array[wp.vec3],
    origin: wp.vec3,
    axis0: wp.vec3,
    axis1: wp.vec3,
    out_keys: wp.array[wp.float32],
    out_order: wp.array[wp.int32],
) -> None:
    # Each point's radial sort key and the identity payload (``array.keys_and_identity``) in one
    # launch, into the leading halves of the radix sort's double-width buffers. The key is the
    # negated angle: an ascending radix sort of these keys reproduces trimesh's descending-angle
    # order (`angles.argsort()[::-1]`).
    i = wp.int32(wp.tid())
    v = points[i] - origin
    out_keys[i] = -wp.atan2(wp.dot(v, axis0), wp.dot(v, axis1))
    out_order[i] = i


def _declare_map_kernels() -> None:
    """
    Pre-declare this module's forking ``wp.map`` signatures so each builds one module, not three.

    See ``kernels/array.py::declare_map_signatures`` for why this exists, how the table was
    derived and what forks a ``wp.map`` module; only this module's *own* forking ops belong
    here (the shared builtins are declared there).

    Two ops are ``wp.map``'d from ``points.py``; both are declared. ``is_finite_point``
    (``point_finite_mask``) is reachable from a length-1 point cloud exactly as
    ``is_in_half_space`` is, and each forks its own module the first time a call at the other
    length is seen.
    """
    dense, single = map_probe, map_probe_single
    declare_map_signatures(
        [
            (is_in_half_space, (dense(wp.vec3), wp.vec3(), wp.vec3()), wp.bool),
            (is_in_half_space, (single(wp.vec3), wp.vec3(), wp.vec3()), wp.bool),
            (is_finite_point, (dense(wp.vec3),), wp.bool),
            (is_finite_point, (single(wp.vec3),), wp.bool),
        ]
    )


_declare_map_kernels()


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (TILE_1D, FARTHEST_BLOCK_MID, FARTHEST_BLOCK_LARGE))
    for kernel in (
        radius_outlier_flags_together,
        plane_outlier_flags_together,
        normal_outlier_flags_together,
    ):
        declare_block_dims(kernel, (WARP_BALL_BLOCK_DIM,))


_declare_block_dims()


@declare_lazy_kernels
def _declare_lazy_map_kernels() -> None:
    """Declare the ``wp.map`` signatures this module's ops are reached at, each its own module."""
    dense = map_probe
    declare_map_signatures(
        [(point_plane_distance, (dense(wp.vec3), wp.vec3(), wp.vec3()), wp.float32)]
    )
