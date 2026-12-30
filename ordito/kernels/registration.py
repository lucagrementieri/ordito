from typing import Any

import warp as wp

from ordito.constants import (
    FLOAT32_INF_CONSTANT,
    FLOAT64_INF_CONSTANT,
    TILE_1D,
    UINT64_MAX_CONSTANT,
)
from ordito.kernels.array import (
    LOOP_CONDITION,
    LOOP_ROUND,
    binary_search_index_left,
    declare_block_dims,
    float_from_ordered_bits,
    ordered_item,
    walk_item,
)
from ordito.kernels.neighbors import bvh_nearest_point
from ordito.kernels.predicates import largest_entry, normalize_or_zero, scaled_svd3
from ordito.kernels.proximity import (
    closest_offset_d,
    closest_point_query,
    nearest_offset_listed,
    nearest_offset_within,
    no_point,
    walk_row,
)
from ordito.kernels.reduce import (
    ITEMS_PER_BLOCK_1D,
    SELECT_PREFIX,
    SELECT_RANK,
    SELECT_RUN,
    SELECT_SUCCESSOR,
    block_chunk_1d,
    block_min,
    block_sum,
    finish_block_total,
    last_atomic_block,
    last_ticket,
    stage_block_fold,
    store_block_sum,
    store_block_total,
    store_sum_and_count,
)
from ordito.kernels.transform import transform_point_mat44

wp.set_module_options({"enable_backward": False})

# ---------------------------------------------------------------------------
# Packed Procrustes accumulator
#
# Every moment the fit needs lives in one ``float32`` buffer, so the whole thing costs a single
# allocation and a single memset instead of six of each — which is most of the host-side latency
# at the sizes this is called at (``icp`` calls it once per iteration, and the cost was flat in
# ``n`` from 8k points upward).
#
# Slots 1..24 are the *shifted* moments: sums of ``a - p`` and ``b - q`` where ``p = a[0]`` and
# ``q = b[0]``. Shifting by a point *of the cloud* is what lets one pass do the work of two. The
# textbook single-pass identity shifts by the origin, which makes the cancellation in
# ``E[x^2] - E[x]^2`` scale as ``(|centroid| / spread)^2`` — unbounded for a cloud far from the
# origin. Shifting by a sample point bounds it at ``(diameter / spread)^2``, a handful of bits.
# ---------------------------------------------------------------------------
ACC_W_SUM = wp.int32(0)  # sum w
ACC_A_SUM = wp.int32(1)  # vec3, slots 1..3:   sum w (a - p)
ACC_B_SUM = wp.int32(4)  # vec3, slots 4..6:   sum w (b - q)
ACC_A_SQ = wp.int32(7)  # sum w |a - p|^2
ACC_B_SQ = wp.int32(8)  # sum w |b - q|^2
ACC_COV = wp.int32(9)  # mat33, slots 9..17: sum w outer(b - q, a - p), row-major
# The moment slots, ``ACC_W_SUM`` through ``ACC_COV``: what one block of
# ``accumulate_procrustes_moments`` folds. A plain constant, since a vector length must be one.
PROCRUSTES_MOMENT_SLOTS = 18
ACC_COST = wp.int32(18)  # weighted mean squared residual
PROCRUSTES_ACC_SIZE = 19
# ``icp``'s loop carries one slot more: the cost of the fit it has kept so far, which
# ``point_to_point_round`` writes and never zeroes (``inf`` if round 0 was weightless).
ACC_KEPT_COST = wp.int32(19)
ICP_POINT_ACC_SIZE = 20

# Point-to-plane accumulator, one ``float32`` buffer for the same reason the moments above share
# one: the normal matrix, its right-hand side and the two scalars ``accumulate_point_to_plane``
# folds as **one** packed block reduction and commits, then the previous kept cost the round's
# convergence test reads. One allocation and one zero-fill for the whole loop state.
ICP_JTJ = wp.int32(0)  # spatial_matrix, slots 0..35, row-major
ICP_JTR = wp.int32(36)  # spatial_vector, slots 36..41
ICP_COST = wp.int32(42)  # sum robust_loss(r); see ``robust_weight_and_loss``
ICP_WEIGHT_SUM = wp.int32(43)  # sum w
# What one block of ``accumulate_point_to_plane`` folds, ``ICP_JTJ`` through ``ICP_WEIGHT_SUM``.
ICP_MOMENT_SLOTS = 44
# The previous kept fit's cost, the ``float32`` it was read from. Never zeroed and never read before
# the first kept fit: ``point_to_plane_round`` reads ``inf`` while the round counter is 0.
ICP_OLD_COST = wp.int32(44)
ICP_ACC_SIZE = 45


@wp.func
def procrustes_shifts(
    a: wp.array[wp.vec3], b: wp.array[wp.vec3], use_translation: wp.bool
) -> tuple[wp.vec3, wp.vec3]:
    # Read the shift origins straight off the device (a broadcast load, no host round trip).
    # ``use_translation=False`` must shift by nothing at all, so the arithmetic stays bit-for-bit
    # the uncentered form the caller asked for.
    shift_a = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    shift_b = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    if use_translation and a.shape[0] > 0:
        shift_a = a[0]
        shift_b = b[0]
    return shift_a, shift_b


@wp.func
def sample_weight(weights: wp.array[wp.float32], i: wp.int32) -> wp.float32:
    # Sample ``i``'s weight, a zero-length ``weights`` meaning uniform -- which is what ``icp``
    # passes: the alternative is a ``wp.full(n, 1.0)`` allocation *and* fill on every iteration,
    # for a value the kernel can just assume.
    w = wp.float32(1.0)
    if weights.shape[0] > 0:
        w = weights[i]
    return w


@wp.func
def make_affine44(rotation: wp.mat33, translation: wp.vec3) -> wp.mat44:
    """Pack a 3x3 linear part and a translation into a homogeneous transform."""
    return wp.mat44(
        rotation[0, 0],
        rotation[0, 1],
        rotation[0, 2],
        translation[0],
        rotation[1, 0],
        rotation[1, 1],
        rotation[1, 2],
        translation[1],
        rotation[2, 0],
        rotation[2, 1],
        rotation[2, 2],
        translation[2],
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(1.0),
    )


@wp.func
def procrustes_moment_terms(
    w: wp.float32, av: wp.vec3, bv: wp.vec3
) -> tuple[wp.vec3, wp.vec3, wp.float32, wp.float32, wp.mat33]:
    # One point's share of every moment the fit needs, its shifted coordinates ``av`` and ``bv``
    # weighted by ``w``: the per-point step ``accumulate_procrustes_moments_block`` and
    # ``procrustes_sets`` both sum. The covariance is weighted like every other moment, so the
    # rotation is the one optimal for the weights (trimesh's convention since 5.2.1).
    return w * av, w * bv, w * wp.length_sq(av), w * wp.length_sq(bv), w * wp.outer(bv, av)


@wp.func
def pack_procrustes_moments(
    w_sum: wp.float32,
    a_sum: wp.vec3,
    b_sum: wp.vec3,
    a_sq: wp.float32,
    b_sq: wp.float32,
    cov: wp.mat33,
):
    # The moments in the accumulator's slot layout, for one block reduction of them all. The
    # default constructor, not a zero-fill: every slot is written below.
    packed = wp.vector(length=PROCRUSTES_MOMENT_SLOTS, dtype=wp.float32)
    packed[ACC_W_SUM] = w_sum
    packed[ACC_A_SQ] = a_sq
    packed[ACC_B_SQ] = b_sq
    for c in range(3):
        packed[ACC_A_SUM + c] = a_sum[c]
        packed[ACC_B_SUM + c] = b_sum[c]
        for r in range(3):
            packed[ACC_COV + c * 3 + r] = cov[c, r]
    return packed


@wp.func
def accumulate_procrustes_moments_block(
    chunk: wp.int32,
    lane: wp.int32,
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    weights: wp.array[wp.float32],
    use_translation: wp.bool,
    stride: wp.int32,
    out_acc: wp.array[wp.float32],
) -> None:
    # Every moment the fit needs, in one pass over ``a`` and ``b``. The two-pass form this replaces
    # could not be fused because the covariance needs the centroid the first pass computes; the
    # shifted-moment identity in ``build_procrustes_matrix`` removes that dependency.
    #
    # Launched ``wp.launch_tiled(dim=blocks_1d(n), block_dim=TILE_1D)``: one block per
    # ``ITEMS_PER_BLOCK_1D`` points, lanes striding that block's own chunk, and one packed
    # 25-slot tree reduction per block, stored in the block's ``stride``-slot row of ``out_acc``,
    # which the last block adds in a fixed order into the leading slots (``store_block_sum``: one
    # atomic set per block added the blocks in arrival order, so the fit's last bits moved from
    # call to call on CUDA).
    #
    # **The 64-fold redundant lane arithmetic is not the cost, and never was**: all lanes read the
    # same ``a[offset + k]`` and the loads broadcast out of one cache line, so giving each lane
    # exactly one element instead is worth a few percent at every size. What costs is the *atomic
    # contention* -- 25 hot addresses taking one add per block -- so the lever is the fold width.
    # Folding ``TILES_PER_BLOCK_1D`` tiles into each block cuts the block count sixteenfold: flat at
    # small ``n``, an order of magnitude at a million points.
    #
    # The tree is also *more* accurate than the serialized form, as in ``accumulate_cost``.
    #
    # No ``prefers_tiled_reduction`` branch: the lanes partition a chunk the block already owns and
    # stride by ``wp.block_dim()``, which reads 1 on CPU, so lane 0 walks the whole chunk and the
    # one-element tiles hold its true totals. The CPU clock is flat and the accuracy win holds
    # there too.
    #
    # A zero-length ``weights`` means uniform weights (``sample_weight``).
    offset, count = block_chunk_1d(a.shape[0], chunk)
    if count <= 0:
        return
    shift_a, shift_b = procrustes_shifts(a, b, use_translation)

    w_sum = wp.float32(0.0)
    a_sum = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    b_sum = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    a_sq = wp.float32(0.0)
    b_sq = wp.float32(0.0)
    cov = wp.mat33(wp.float32(0.0))

    for k in range(lane, count, wp.block_dim()):
        index = offset + k
        w = sample_weight(weights, index)
        a_term, b_term, a_sq_term, b_sq_term, cov_term = procrustes_moment_terms(
            w, a[index] - shift_a, b[index] - shift_b
        )
        w_sum += w
        a_sum += a_term
        b_sum += b_term
        a_sq += a_sq_term
        b_sq += b_sq_term
        cov += cov_term

    # Packed into the accumulator's own slot layout and folded by **one** block reduction, which
    # is block-collective, so it runs outside the ``lane == 0`` guard and only the commit is
    # guarded.
    packed = pack_procrustes_moments(w_sum, a_sum, b_sum, a_sq, b_sq, cov)
    store_block_sum(chunk, lane, packed, out_acc, 0, stride)


@wp.kernel
def accumulate_procrustes_moments(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    weights: wp.array[wp.float32],
    use_translation: wp.bool,
    stride: wp.int32,
    out_acc: wp.array[wp.float32],
) -> None:
    # ``accumulate_procrustes_moments_block`` at this thread.
    chunk, lane = wp.tid()
    accumulate_procrustes_moments_block(
        chunk, lane, a, b, weights, use_translation, stride, out_acc
    )


@wp.func
def acc_vec3(acc: wp.array[wp.float32], base: wp.int32) -> wp.vec3:
    """Read a three-slot vector out of the packed accumulator."""
    return wp.vec3(acc[base], acc[base + 1], acc[base + 2])


@wp.func
def rotation_from_covariance(cov: Any, use_reflection: wp.bool):
    # The orthogonal ``R`` maximizing ``trace(R^T cov)`` for a cross-covariance
    # ``cov = sum outer(b - b_centroid, a - a_centroid)``, at the precision of ``cov``: the
    # ``float32`` Procrustes fit and ``landmark_icp``'s ``float64`` one share it.
    U, sigma, V = scaled_svd3(cov)  # noqa: N806

    Vt = wp.transpose(V)  # noqa: N806

    # wp.svd3 may return negative singular values; absorb their signs into a
    # diagonal correction matrix so R = U @ D @ V^T matches the numpy convention
    # (all-positive sigma) and correctly handles reflective optimal solutions.
    # wp.sign is -1 for negative components and +1 otherwise (including at exactly 0).
    d = wp.sign(sigma)
    R = U * wp.diag(d) * Vt  # noqa: N806

    if not use_reflection:
        # Ensure det(R) = 1 by flipping the last correction factor when needed. Rebuilding ``R``
        # only on the branch that actually flips ``d`` -- the common, no-flip case reuses the
        # matrix just computed above instead of recomputing the identical product from the same,
        # unchanged ``d``.
        if wp.determinant(R) < type(sigma[0])(0.0):
            d[2] = -d[2]
            R = U * wp.diag(d) * Vt  # noqa: N806
    return R


# How a fit scales, an ``int32`` selector so the two Procrustes forms share one matrix builder:
# none, trimesh's ratio of the two clouds' spreads (``procrustes``), or the least-squares scale of
# Umeyama (``procrustes_from_offsets``, as pytorch3d's ``corresponding_points_alignment``). The two
# agree only on an exact fit.
SCALE_NONE = wp.int32(0)
SCALE_SPREAD = wp.int32(1)
SCALE_LEAST_SQUARES = wp.int32(2)


@wp.func
def similarity_from_moments(
    ws: wp.float32,
    a_sum: wp.vec3,
    b_sum: wp.vec3,
    a_sq: wp.float32,
    b_sq: wp.float32,
    raw_cov: wp.mat33,
    shift_a: wp.vec3,
    shift_b: wp.vec3,
    use_reflection: wp.bool,
    use_translation: wp.bool,
    scale_mode: wp.int32,
) -> wp.mat44:
    # The transform from the moments ``procrustes_moment_terms`` sums, shifted by ``shift_a`` and
    # ``shift_b`` (``procrustes_shifts``).
    # Centroids relative to the shift origins, then un-shifted back into world coordinates.
    a_rel = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    b_rel = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    if use_translation:
        a_rel = a_sum / ws
        b_rel = b_sum / ws
    acenter = shift_a + a_rel
    bcenter = shift_b + b_rel

    ascale = wp.float32(1.0)
    bscale = wp.float32(1.0)
    a_variance = wp.float32(0.0)
    if scale_mode != SCALE_NONE:
        # Shifted second-moment identity: sum w |a - centroid|^2 / S_w = sum w |a - p|^2 / S_w
        # minus |centroid - p|^2. Mathematically non-negative, but computed as a difference of two
        # independently tile-reduced sums (non-associative float32
        # accumulation), so a near-degenerate cloud (tightly clustered, or exactly duplicated
        # points) can land it at a tiny negative value from cancellation alone -- floored the same
        # way ``solve_spd6`` below floors its own Cholesky pivot for the identical reason, rather
        # than feeding ``wp.sqrt`` a negative argument and propagating NaN through the SVD.
        a_variance = a_sq / ws - wp.length_sq(a_rel)
        ascale = wp.sqrt(wp.max(a_variance, wp.float32(1e-20)))
        bscale = wp.sqrt(wp.max(b_sq / ws - wp.length_sq(b_rel), wp.float32(1e-20)))

    # Shifted weighted cross-moment identity:
    # H = sum w outer(b - bc, a - ac)
    #   = M - outer(S_b, ac') - outer(bc', S_a) + S_w outer(bc', ac')
    cov = raw_cov - wp.outer(b_sum, a_rel) - wp.outer(b_rel, a_sum) + ws * wp.outer(b_rel, a_rel)

    # Normalise cross-covariance by scale product
    inv_scales = wp.float32(1.0) / (bscale * ascale)
    target = cov * inv_scales

    R = rotation_from_covariance(target, use_reflection)  # noqa: N806

    s = wp.float32(1.0)
    if scale_mode == SCALE_SPREAD:
        s = bscale / ascale
    elif scale_mode == SCALE_LEAST_SQUARES and a_variance > wp.float32(0.0):
        # Umeyama's ``trace(R^T H) / sum w |a - ac|^2``, with ``H = target * ascale * bscale`` and
        # the denominator ``S_w ascale^2``. A cloud of coincident points (no spread to measure a
        # scale against) keeps scale one.
        s = wp.trace(wp.transpose(R) * target) * bscale / (ws * ascale)

    sR = s * R  # noqa: N806

    t = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    if use_translation:
        t = bcenter - sR * acenter

    return make_affine44(sR, t)


@wp.func
def procrustes_matrix(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    acc: wp.array[wp.float32],
    use_reflection: wp.bool,
    use_translation: wp.bool,
    use_scale: wp.bool,
) -> wp.mat44:
    # ``procrustes``' transform from its folded accumulator, scaled by the spread ratio.
    shift_a, shift_b = procrustes_shifts(a, b, use_translation)
    cov = wp.matrix_from_rows(
        acc_vec3(acc, ACC_COV + 0), acc_vec3(acc, ACC_COV + 3), acc_vec3(acc, ACC_COV + 6)
    )
    return similarity_from_moments(
        acc[ACC_W_SUM],
        acc_vec3(acc, ACC_A_SUM),
        acc_vec3(acc, ACC_B_SUM),
        acc[ACC_A_SQ],
        acc[ACC_B_SQ],
        cov,
        shift_a,
        shift_b,
        use_reflection,
        use_translation,
        wp.where(use_scale, SCALE_SPREAD, SCALE_NONE),
    )


@wp.kernel
def build_procrustes_matrix(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    acc: wp.array[wp.float32],
    use_reflection: wp.bool,
    use_translation: wp.bool,
    use_scale: wp.bool,
    out_matrix: wp.array[wp.mat44],
) -> None:
    out_matrix[0] = procrustes_matrix(a, b, acc, use_reflection, use_translation, use_scale)


@wp.func
def set_median(
    values: wp.array[wp.float32],
    start: wp.int32,
    count: wp.int32,
    lane: wp.int32,
    lower_median: wp.bool,
) -> wp.float32:
    # The median of a non-empty set as ``numpy.median`` forms it, or the lower middle value of an
    # even count. The upper middle value is the lower one when enough values tie with it, and
    # otherwise the least value above it: one count and one block minimum, not a second bisection.
    #
    # The lower middle value is the ``lower_rank``-th smallest (from 0) of the non-negative set,
    # the block's lanes striding it: a bisection over the values' bits, which order a non-negative
    # float as its value, one block count a step. 31 steps cover every finite float and ``inf``,
    # with no sort, scratch or ordering of the set, so the set's points can stay where they are.
    lower_rank = (count - 1) // 2
    lo = wp.uint32(0)
    hi = wp.uint32(0x7F800000)
    while lo < hi:
        mid = lo + (hi - lo) // wp.uint32(2)
        below = wp.int32(0)
        for k in range(lane, count, wp.block_dim()):
            if wp.cast(values[start + k], wp.uint32) <= mid:
                below += 1
        if block_sum(below) > lower_rank:
            hi = mid
        else:
            lo = mid + wp.uint32(1)
    lower = wp.cast(lo, wp.float32)
    if lower_median or count % 2 == 1:
        return lower
    at_most = wp.int32(0)
    # From an expression, not the constant itself, which the loop would otherwise rewrite in place.
    above = FLOAT32_INF_CONSTANT + wp.float32(0.0)
    for k in range(lane, count, wp.block_dim()):
        value = values[start + k]
        if value <= lower:
            at_most += 1
        else:
            above = wp.min(above, value)
    upper = lower
    if block_sum(at_most) <= lower_rank + 1:
        upper = block_min(above)
    return (lower + upper) * wp.float32(0.5)


@wp.kernel
def procrustes_sets(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    weights: wp.array[wp.float32],
    offsets: wp.array[wp.int32],
    use_reflection: wp.bool,
    use_translation: wp.bool,
    scale_mode: wp.int32,
    rounds: wp.int32,
    huber_scale: wp.float32,
    huber_floor: wp.float32,
    cumulative: wp.bool,
    lower_median: wp.bool,
    residuals: wp.array[wp.float32],
    out_matrices: wp.array[wp.mat44],
    out_weights: wp.array[wp.float32],
) -> None:
    # One Procrustes fit per set ``offsets[s]:offsets[s + 1]``, one block a set, then ``rounds``
    # Huber refits, all inside the block: a round reads the previous fit's residuals at the set's
    # median, reweights, refits, and the next residuals follow. The moments are
    # ``accumulate_procrustes_moments_block``'s (``procrustes_moment_terms``), shifted by the set's
    # first pair, and fold in one block reduction; what the two kernels still differ by is the
    # range (a set, not a chunk of one cloud), the weights a round forms, and the scale
    # (``scale_mode``). A lane reads and writes only its own entries of ``residuals`` and
    # ``out_weights``, so no barrier separates a round's writes from the next round's reads, and
    # every sum is a fixed tree: the fit repeats bit for bit with no atomics on either device.
    #
    # Lanes partition the set and stride by ``wp.block_dim()``, so the CPU's one lane a block walks
    # the whole set. One block a set fills the device only with many sets; a single large
    # cloud belongs to ``procrustes``, whose blocks split it.
    #
    # Zero-length ``weights`` means uniform; zero-length ``out_weights`` means the fit weights are
    # neither returned nor read back (non-cumulative rounds re-form them from ``weights``);
    # zero-length ``residuals`` means no rounds.
    s, lane = wp.tid()
    n = a.shape[0]
    start = wp.min(wp.max(offsets[s], 0), n)
    end = wp.min(wp.max(offsets[s + 1], start), n)
    count = end - start
    identity = make_affine44(wp.identity(3, dtype=wp.float32), wp.vec3())
    if count <= 0:
        if lane == 0:
            out_matrices[s] = identity
        return
    shift_a = wp.vec3()
    shift_b = wp.vec3()
    if use_translation:
        shift_a = a[start]
        shift_b = b[start]
    keep_weights = out_weights.shape[0] > 0

    transform = identity
    delta = wp.float32(0.0)
    for round_index in range(rounds + 1):
        w_sum = wp.float32(0.0)
        a_sum = wp.vec3()
        b_sum = wp.vec3()
        a_sq = wp.float32(0.0)
        b_sq = wp.float32(0.0)
        cov = wp.mat33()
        for k in range(lane, count, wp.block_dim()):
            index = start + k
            w = wp.float32(0.0)
            if round_index > 0 and cumulative:
                w = out_weights[index]
            else:
                w = sample_weight(weights, index)
            if round_index > 0:
                # Huber's reweighting factor ``min(1, delta / residual)``: one inside ``delta``,
                # including a zero residual at ``delta == 0``.
                residual = residuals[index]
                w *= wp.where(residual <= delta, wp.float32(1.0), delta / residual)
            if keep_weights:
                out_weights[index] = w
            a_term, b_term, a_sq_term, b_sq_term, cov_term = procrustes_moment_terms(
                w, a[index] - shift_a, b[index] - shift_b
            )
            w_sum += w
            a_sum += a_term
            b_sum += b_term
            a_sq += a_sq_term
            b_sq += b_sq_term
            cov += cov_term
        total = block_sum(pack_procrustes_moments(w_sum, a_sum, b_sum, a_sq, b_sq, cov))
        ws = total[ACC_W_SUM]
        if not (ws > wp.float32(0.0)):
            # No point carries weight: nothing to fit, and the rounds would only divide by zero.
            transform = identity
            break
        transform = similarity_from_moments(
            ws,
            wp.vec3(total[ACC_A_SUM], total[ACC_A_SUM + 1], total[ACC_A_SUM + 2]),
            wp.vec3(total[ACC_B_SUM], total[ACC_B_SUM + 1], total[ACC_B_SUM + 2]),
            total[ACC_A_SQ],
            total[ACC_B_SQ],
            wp.matrix_from_rows(
                wp.vec3(total[ACC_COV + 0], total[ACC_COV + 1], total[ACC_COV + 2]),
                wp.vec3(total[ACC_COV + 3], total[ACC_COV + 4], total[ACC_COV + 5]),
                wp.vec3(total[ACC_COV + 6], total[ACC_COV + 7], total[ACC_COV + 8]),
            ),
            shift_a,
            shift_b,
            use_reflection,
            use_translation,
            scale_mode,
        )
        if round_index < rounds:
            for k in range(lane, count, wp.block_dim()):
                index = start + k
                residuals[index] = wp.length(transform_point_mat44(a[index], transform) - b[index])
            median = set_median(residuals, start, count, lane, lower_median)
            delta = wp.max(huber_scale * median, huber_floor)
    if lane == 0:
        out_matrices[s] = transform


@wp.func
def continue_icp_loop(
    old_cost: wp.float64,
    cost: wp.float64,
    threshold: wp.float64,
    max_iterations: wp.int32,
    out_state: wp.array[wp.int32],
) -> None:
    # Both ICP loops' shared stopping rule, run once a round has kept a fit of cost ``cost``: count
    # the round, and continue while fewer than ``max_iterations`` have run and the cost fell from
    # ``old_cost`` by at least ``threshold``. ``old_cost`` is ``inf`` before the first kept fit,
    # which no finite threshold's test reads as convergence -- the ``float64`` test of two
    # ``float32`` values the host loops formed from their Python floats.
    iteration = out_state[LOOP_ROUND] + 1
    out_state[LOOP_ROUND] = iteration
    keep_going = not (old_cost - cost < threshold) and iteration < max_iterations
    out_state[LOOP_CONDITION] = wp.where(keep_going, wp.int32(1), wp.int32(0))


@wp.func
def close_point_to_point_round(
    threshold: wp.float64,
    max_iterations: wp.int32,
    fitted: wp.mat44,
    out_acc: wp.array[wp.float32],
    out_total: wp.array[wp.mat44],
    out_state: wp.array[wp.int32],
) -> None:
    """
    Close one ``icp`` iteration on the device and decide whether another runs.

    Run by one thread of the last block of ``fit_transform_and_accumulate_cost``, once the fit's
    cost is complete: the point-to-point sibling of ``close_point_to_plane_round``, the host loop's
    tail after its fit, so the loop body is one fixed sequence ``_common.run_device_loop`` records
    once.

    - **weightless** (the fit's weight sum is exactly zero -- every correspondence rejected by the
      distance gate): the fit ``fitted`` is a matrix of NaN and is *not* kept, and the loop stops.
      The host loop broke before rebinding its result, which is what this reproduces without a
      ping-pong of the fit's buffers: the fit lands in ``fitted`` and only an accepted one is
      copied into ``out_total``;
    - otherwise ``fitted`` becomes ``out_total``, its cost ``out_acc[ACC_KEPT_COST]``, and the loop
      continues while fewer than ``max_iterations`` have run and the cost fell by at least
      ``threshold``.

    ``ACC_KEPT_COST`` doubles as the previous iteration's cost. The round counter advances exactly
    when a fit is kept, so while it reads 0 there is no previous cost and the test reads ``inf``,
    the host loop's seed -- and a weightless round 0 writes ``inf`` there, the answer of a call
    that kept nothing. The moments are zeroed after every block has read them, by this one thread,
    so no memset precedes the next round's fit.
    """
    w_sum = out_acc[ACC_W_SUM]
    cost = out_acc[ACC_COST]
    for slot in range(PROCRUSTES_ACC_SIZE):
        out_acc[slot] = wp.float32(0.0)
    first = out_state[LOOP_ROUND] == 0
    if w_sum == wp.float32(0.0):
        if first:
            out_acc[ACC_KEPT_COST] = wp.float32(FLOAT32_INF_CONSTANT)
        out_state[LOOP_CONDITION] = 0
        return
    old_cost = wp.float64(FLOAT32_INF_CONSTANT)
    if not first:
        old_cost = wp.float64(out_acc[ACC_KEPT_COST])
    out_total[0] = fitted
    out_acc[ACC_KEPT_COST] = cost
    continue_icp_loop(old_cost, wp.float64(cost), threshold, max_iterations, out_state)


@wp.func
def fit_transform_and_accumulate_cost_block(
    chunk: wp.int32,
    lane: wp.int32,
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    weights: wp.array[wp.float32],
    acc: wp.array[wp.float32],
    use_reflection: wp.bool,
    use_translation: wp.bool,
    use_scale: wp.bool,
    stride: wp.int32,
    n_blocks: wp.int32,
    threshold: wp.float64,
    max_iterations: wp.int32,
    out_matrix: wp.array[wp.mat44],
    out_transformed: wp.array[wp.vec3],
    out_total: wp.array[wp.mat44],
    out_state: wp.array[wp.int32],
    out_ticket: wp.array[wp.int32],
) -> None:
    # Form the fit from the finished moments, apply it to ``a``, publish the moved points, and
    # reduce the weighted mean squared residual against ``b`` into the packed accumulator's cost
    # slot -- one pass, one launch. A zero-length ``weights`` means uniform (``sample_weight``), and
    # a zero-length ``out_transformed`` publishes nothing: ``icp``'s device loop wants only the cost
    # of a fit it may yet reject, and moves the points once, after the loop, by the transform it
    # kept.
    #
    # Declined (2026-11-11, CUDA, bit-identical): ``icp``'s ungated loop publishing every round's
    # image here, which keeps each fit, to drop the post-loop ``apply_transform_mat44`` launch:
    # 0.98-1.03x from 20 000 to 2^20 points (the early-stopping call 1.03-1.07x on sphere_small),
    # since that launch is issued while the replayed rounds still run and waits on nothing.
    # Nor is the loop's identity seed (``registration._identity_mat44``) cheaper as a native fill
    # for a ``wp.mat44``: per call an upload took 0.32x ``_launch.full`` and 0.66x a ``float32``
    # ``_launch.pattern`` viewed as one.
    #
    # Every lane forms the fit itself (``procrustes_matrix`` on the same ``acc``, so every lane
    # holds the one matrix, bit for bit) and the first lane of block 0 publishes it, which is what
    # ``build_procrustes_matrix`` writes when no cost is wanted. That replaced a ``dim=1`` fit
    # launch between the moments and this pass: 1.04-1.07x on ``procrustes(return_cost=True)``
    # from 16 k to 0.87 M points, level at 14 M, and 1.00-1.02x on ``icp``'s recorded rounds. The
    # cost slot the reduction commits is not one the fit reads: each block stores its share in its
    # own row's ``ACC_COST`` slot, added in a fixed order by the last block (``store_block_total``).
    #
    # The reduction is the lane-strided single-slot form, striding by
    # ``wp.block_dim()`` so it needs no ``prefers_tiled_reduction`` branch. The transform only
    # became worth fusing in once that reduction was flat: as one ``wp.atomic_add`` per thread to a
    # constant slot it dominated, and at a launch floor removing a launch is most of the pair.
    # ``apply_transform_mat44`` keeps its other callers; the shared arithmetic is its own
    # ``transform_point_mat44`` helper, called here rather than copied.
    transform = procrustes_matrix(a, b, acc, use_reflection, use_translation, use_scale)
    if chunk == 0 and lane == 0:
        out_matrix[0] = transform
    offset, count = block_chunk_1d(a.shape[0], chunk)
    if count <= 0:
        return
    publish = out_transformed.shape[0] > 0
    local = wp.float32(0.0)
    for k in range(lane, count, wp.block_dim()):
        i = offset + k
        moved = transform_point_mat44(a[i], transform)
        if publish:
            out_transformed[i] = moved
        w = sample_weight(weights, i)
        local += w * wp.length_sq(b[i] - moved)
    share = local / acc[ACC_W_SUM]
    if out_state.shape[0] == 0:
        store_block_total(chunk, lane, share, acc, ACC_COST, stride, last_ticket)
        return
    # ``icp``'s round: the block that completes the cost closes it (``close_point_to_point_round``)
    # in this launch, after every block has read the moments it zeroes. Its fit is the matrix every
    # lane formed, so the kept transform is ``out_matrix[0]``'s bits.
    folded = block_sum(share)
    last = stage_block_fold(chunk, lane, folded, acc, ACC_COST, stride, last_ticket)
    if acc.shape[0] == stride:
        last = last_atomic_block(lane, out_ticket, n_blocks)
    elif last != 0:
        finish_block_total(lane, acc, ACC_COST, stride, n_blocks, wp.float32(0.0))
    if last != 0 and lane == 0:
        close_point_to_point_round(threshold, max_iterations, transform, acc, out_total, out_state)


@wp.kernel
def fit_transform_and_accumulate_cost(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    weights: wp.array[wp.float32],
    acc: wp.array[wp.float32],
    use_reflection: wp.bool,
    use_translation: wp.bool,
    use_scale: wp.bool,
    stride: wp.int32,
    n_blocks: wp.int32,
    threshold: wp.float64,
    max_iterations: wp.int32,
    out_matrix: wp.array[wp.mat44],
    out_transformed: wp.array[wp.vec3],
    out_total: wp.array[wp.mat44],
    out_state: wp.array[wp.int32],
    out_ticket: wp.array[wp.int32],
) -> None:
    # ``fit_transform_and_accumulate_cost_block`` at this thread.
    chunk, lane = wp.tid()
    fit_transform_and_accumulate_cost_block(
        chunk,
        lane,
        a,
        b,
        weights,
        acc,
        use_reflection,
        use_translation,
        use_scale,
        stride,
        n_blocks,
        threshold,
        max_iterations,
        out_matrix,
        out_transformed,
        out_total,
        out_state,
        out_ticket,
    )


# --- Iterative closest point (ICP) -----------------------------------------


@wp.func
def point_to_plane_residual(current: wp.vec3, closest: wp.vec3, normal: wp.vec3) -> wp.float32:
    """Signed point-to-plane residual ``dot(current - closest, normal)``."""
    return wp.dot(current - closest, normal)


@wp.func
def residual_valid(
    triangle_id: wp.int32, distance: wp.float32, max_distance: wp.float32
) -> wp.bool:
    """Whether a correspondence is a valid, in-range hit."""
    return triangle_id >= wp.int32(0) and distance <= max_distance


@wp.func
def target_unit_normal(normals: wp.array[wp.vec3], index: wp.int32) -> wp.vec3:
    """
    Return the target's normal at correspondence ``index``, normalized, or zero for a zero entry.

    The one reading of the normal table both the point-to-plane fit and its robust scale use, so
    the two cannot measure residuals differently: a caller's ``target_normals`` need not be unit.
    A mesh target's normals come from ``face_normals_and_areas``, which writes an exact zero vector
    for a degenerate face -- a plain ``wp.normalize`` there is ``0/0``,
    and one poisoned lane's NaN would spread to a whole block through a tile reduction. Same guard,
    same zero tolerance, as ``transform.transform_normal_mat33``'s identical hazard.

    Declined (2026-11-11, CUDA, 20 000 points, ten rounds, bit-identical): with no caller face
    normals, forming the matched face's normal here from ``wp.mesh_get`` and
    ``triangles.face_normal`` instead of reading a ``face_normals_and_areas`` table. It saves that
    pass, its two allocations and the table (16 bytes a face) but lengthens each lane's chain of
    dependent loads in the accumulation's strided fold: 1.02-1.06x from sphere_small to dragon,
    0.99x on lucy (a caller-table control arm 1.00x).
    """
    return normalize_or_zero(normals[index], wp.float32(0.0))


@wp.func
def icp_match(
    index_id: wp.uint64,
    tree: wp.array[wp.vec4],
    target_points: wp.array[wp.vec3],
    cloud: wp.bool,
    q: wp.vec3,
    query_max: wp.float32,
) -> tuple[wp.vec3, wp.float32, wp.int32]:
    # One moved source point's match on an ICP target: the matched point, its distance and its
    # index (``-1`` for a miss). ``cloud`` selects the target, warp-uniformly, and with it what
    # ``index_id`` is: a point-cloud target's point ``wp.Bvh`` answers the nearest vertex
    # (unbounded, so it always hits), whose position is the match; a mesh target's ``wp.Mesh`` the
    # closest point on the surface within ``query_max``, whose index is the face, over ``tree``
    # where there is one (``proximity.closest_face``). The one target dispatch both ICP loops share.
    if cloud:
        index, distance = bvh_nearest_point(index_id, target_points, q, FLOAT32_INF_CONSTANT)
        return target_points[wp.max(index, wp.int32(0))], distance, index
    return closest_point_query(index_id, tree, q, query_max)


# Both ICP loops' correspondence searches take a large source in ``_common.search_order``'s Hilbert
# order (``registration._icp_order``, ``ordered_item``), chosen once a call: a rigid map keeps a
# patch of the source a patch in every round. CUDA calls new/old, ten rounds, answers
# bit-identical: scrambled sources of 2^18 points onto a point cloud 0.36-0.55x (sphere_large,
# dragon), of 2^20 points 0.21-0.56x onto a cloud and 0.30-0.64x onto a mesh (sphere_large,
# dragon, lucy); lucy's scan-order 2^20 prefix 0.66-0.91x. A mesh target loses at the sampled
# test's sizes (scrambled 2^16-2^18 points onto dragon and lucy 0.95-1.71x), so on CUDA it takes
# the order only from the always-gate (``sampled_on_cuda=False``), as ``proximity``'s normal and
# edge searches do. Below 2^18 points nothing is ordered (scrambled 20 000 points 0.97-1.44x when
# forced). CPU, 2^18 scrambled points: dragon 0.57-0.70x, mesh targets 0.86-0.92x from
# sphere_small up, a scan order at par (the test declines it); a point-cloud target under
# ``ORDER_MIN_CLOUD_TARGET_CPU`` points sits in the cache and only pays the sort (sphere_small's
# 2 562 points 1.07-1.13x, sphere_med's 40 962 0.91-0.94x), so the CPU orders none.
ORDER_MIN_CLOUD_TARGET_CPU = 1 << 14


@wp.func
def point_to_plane_correspondence_at(
    item: wp.int32,
    index_id: wp.uint64,
    tree: wp.array[wp.vec4],
    target_points: wp.array[wp.vec3],
    points: wp.array[wp.vec3],
    step: wp.array[wp.mat44],
    cloud: wp.bool,
    query_max: wp.float32,
    out_points: wp.array[wp.vec3],
    out_closest: wp.array[wp.vec3],
    out_distance: wp.array[wp.float32],
    out_index: wp.array[wp.int32],
) -> None:
    # One ``icp_point_to_plane`` iteration's whole correspondence step: the previous iteration's
    # rigid step applied to each source point and published, and its match (``icp_match``). The
    # target normal is not gathered here: the accumulation reads it at ``out_index``, and the index
    # is all a valid correspondence needs to find it.
    #
    # Differs from ``point_to_point_correspondence_pass`` by what it publishes: this loop moves
    # its points incrementally and reads the distance and index back in the accumulation, where
    # that one re-derives each point from the source and keeps only the match and a weight.
    #
    # The step is ``apply_transform_mat44``'s own ``transform_point_mat44`` on the same operands,
    # so ``out_points`` holds the bits that kernel wrote when it ran as its own launch at the tail
    # of the previous iteration; the loop now applies the last step once after it exits instead.
    #
    # A negative ``item`` is an idle lane, which only helps with the others' searches
    # (``proximity.closest_face``).
    q = no_point()
    if item >= 0:
        q = transform_point_mat44(points[item], step[0])
        out_points[item] = q
    elif cloud:
        return
    closest, distance, index = icp_match(index_id, tree, target_points, cloud, q, query_max)
    if item < 0:
        return
    out_closest[item] = closest
    out_distance[item] = distance
    out_index[item] = index


@wp.kernel
def point_to_plane_correspondence_pass(
    index_id: wp.uint64,
    tree: wp.array[wp.vec4],
    target_points: wp.array[wp.vec3],
    points: wp.array[wp.vec3],
    step: wp.array[wp.mat44],
    cloud: wp.bool,
    query_max: wp.float32,
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_points: wp.array[wp.vec3],
    out_closest: wp.array[wp.vec3],
    out_distance: wp.array[wp.float32],
    out_index: wp.array[wp.int32],
) -> None:
    # ``point_to_plane_correspondence_at`` at this thread's point (``walk_item``, in ``order``).
    point_to_plane_correspondence_at(
        walk_row(order, walk_item(wp.int32(wp.tid()), lanes)),
        index_id,
        tree,
        target_points,
        points,
        step,
        cloud,
        query_max,
        out_points,
        out_closest,
        out_distance,
        out_index,
    )


@wp.func
def point_to_point_correspondence_at(
    item: wp.int32,
    index_id: wp.uint64,
    tree: wp.array[wp.vec4],
    target_points: wp.array[wp.vec3],
    source: wp.array[wp.vec3],
    total: wp.array[wp.mat44],
    cloud: wp.bool,
    query_max: wp.float32,
    max_distance: wp.float32,
    out_closest: wp.array[wp.vec3],
    out_weights: wp.array[wp.float32],
) -> None:
    # ``registration.icp``'s whole correspondence step: the source point moved by the transform the
    # loop has kept so far, its match on the target (``icp_match``), and -- when ``out_weights`` is
    # not zero-length -- the binary distance gate its Procrustes fit weights by. The match, the
    # distance and the index stay in registers.
    #
    # The move is ``transform_point_mat44`` on the operands the host loop's fit applied when it
    # published the points this search then read, so the query sees the same bits.
    #
    # A negative ``item`` is an idle lane, as in ``point_to_plane_correspondence_at``.
    q = no_point()
    if item >= 0:
        q = transform_point_mat44(source[item], total[0])
    elif cloud:
        return
    closest, distance, index = icp_match(index_id, tree, target_points, cloud, q, query_max)
    if item < 0:
        return
    out_closest[item] = closest
    if out_weights.shape[0] > 0:
        # 1 for a valid, in-range hit, 0 otherwise: ``residual_valid``'s rule, called rather than
        # re-derived.
        out_weights[item] = wp.where(
            residual_valid(index, distance, max_distance), wp.float32(1.0), wp.float32(0.0)
        )


@wp.kernel
def point_to_point_correspondence_pass(
    index_id: wp.uint64,
    tree: wp.array[wp.vec4],
    target_points: wp.array[wp.vec3],
    source: wp.array[wp.vec3],
    total: wp.array[wp.mat44],
    cloud: wp.bool,
    query_max: wp.float32,
    max_distance: wp.float32,
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_closest: wp.array[wp.vec3],
    out_weights: wp.array[wp.float32],
) -> None:
    # ``point_to_point_correspondence_at`` at this thread's point (``walk_item``, in ``order``).
    point_to_point_correspondence_at(
        walk_row(order, walk_item(wp.int32(wp.tid()), lanes)),
        index_id,
        tree,
        target_points,
        source,
        total,
        cloud,
        query_max,
        max_distance,
        out_closest,
        out_weights,
    )


@wp.func
def point_to_point_round_serial(
    n_blocks: wp.int32,
    index_id: wp.uint64,
    tree: wp.array[wp.vec4],
    target_points: wp.array[wp.vec3],
    source: wp.array[wp.vec3],
    cloud: wp.bool,
    query_max: wp.float32,
    max_distance: wp.float32,
    order: wp.array[wp.int32],
    use_reflection: wp.bool,
    use_translation: wp.bool,
    use_scale: wp.bool,
    stride: wp.int32,
    threshold: wp.float64,
    max_iterations: wp.int32,
    no_points: wp.array[wp.vec3],
    closest: wp.array[wp.vec3],
    weights: wp.array[wp.float32],
    acc: wp.array[wp.float32],
    fitted: wp.array[wp.mat44],
    total: wp.array[wp.mat44],
    state: wp.array[wp.int32],
    ticket: wp.array[wp.int32],
) -> None:
    # One ``registration.icp`` round as its three launches run on the CPU device, every thread and
    # block in launch order on one lane: ``point_to_point_correspondence_pass``,
    # ``accumulate_procrustes_moments``, ``fit_transform_and_accumulate_cost``.
    for tid in range(source.shape[0]):
        point_to_point_correspondence_at(
            ordered_item(order, tid), index_id, tree, target_points, source, total, cloud,
            query_max, max_distance, closest, weights,
        )  # fmt: skip
    for chunk in range(n_blocks):
        accumulate_procrustes_moments_block(
            chunk, 0, source, closest, weights, use_translation, stride, acc
        )
    for chunk in range(n_blocks):
        fit_transform_and_accumulate_cost_block(
            chunk, 0, source, closest, weights, acc, use_reflection, use_translation, use_scale,
            stride, n_blocks, threshold, max_iterations, fitted, no_points, total, state, ticket,
        )  # fmt: skip


@wp.kernel
def icp_point_to_point_serial(
    loop: wp.int32,
    n_blocks: wp.int32,
    index_id: wp.uint64,
    tree: wp.array[wp.vec4],
    target_points: wp.array[wp.vec3],
    source: wp.array[wp.vec3],
    cloud: wp.bool,
    query_max: wp.float32,
    max_distance: wp.float32,
    order: wp.array[wp.int32],
    use_reflection: wp.bool,
    use_translation: wp.bool,
    use_scale: wp.bool,
    stride: wp.int32,
    threshold: wp.float64,
    max_iterations: wp.int32,
    no_points: wp.array[wp.vec3],
    closest: wp.array[wp.vec3],
    weights: wp.array[wp.float32],
    acc: wp.array[wp.float32],
    fitted: wp.array[wp.mat44],
    total: wp.array[wp.mat44],
    state: wp.array[wp.int32],
    ticket: wp.array[wp.int32],
) -> None:
    # ``registration.icp``'s whole loop on the CPU device in one launch of one one-lane block:
    # round 0, then, under ``loop``, a round while the state's condition holds, as
    # ``wp.capture_while`` tests it there before each replayed round. That device runs a launch's
    # threads and blocks one after another, so this is the launched loop to the bit. ``closest``,
    # ``weights``, ``acc``, ``fitted``, ``total``, ``state`` and ``ticket`` are the loop's state,
    # rewritten in place every round.
    point_to_point_round_serial(
        n_blocks, index_id, tree, target_points, source, cloud, query_max, max_distance, order,
        use_reflection, use_translation, use_scale, stride, threshold, max_iterations, no_points,
        closest, weights, acc, fitted, total, state, ticket,
    )  # fmt: skip
    if loop != 0:
        while state[LOOP_CONDITION] != 0:
            point_to_point_round_serial(
                n_blocks, index_id, tree, target_points, source, cloud, query_max, max_distance,
                order, use_reflection, use_translation, use_scale, stride, threshold,
                max_iterations, no_points, closest, weights, acc, fitted, total, state, ticket,
            )  # fmt: skip


# --- ``registration.icp(method="pyvista")``: VTK's landmark ICP in one block -----------------
#
# ``vtkIterativeClosestPointTransform`` as ``pyvista``'s ``align`` configures it: every
# ``landmark_step``-th source point is a landmark, the source is first translated onto the
# target's centroid (both centroids over *every* point), and each round matches the moved
# landmarks to the target, fits the rigid map of the landmarks onto their matches and composes it
# onto the transform kept so far. The loop stops after ``max_iterations`` fits, or once a fit
# moves the landmarks by an RMS of at most ``max_mean_distance``. Everything is ``float64``, as in
# VTK; only the search runs on the ``float32`` point, and a mesh match is re-formed in ``float64``
# on the face the search found.
#
# The landmarks are a few hundred points at most (``step = n // max_landmarks``, so fewer than
# ``2 * max_landmarks``), so the whole loop is one block: lanes stride the landmarks by
# ``wp.block_dim()`` and every reduction is a ``block_sum``, whose value every lane reads, so every
# lane forms the same fit and takes the same exit. A lane reads back only the matches it wrote. On
# the CPU device the block is one lane and walks every landmark in turn. Nothing is an atomic, so
# the result repeats bit for bit under either deterministic setting.
#
# The landmarks are re-formed each round from the source by the composed map, where VTK carries
# them from round to round; the two differ by rounding only.
vec6d = wp.types.vector(length=6, dtype=wp.float64)


@wp.func
def landmark_match(
    index_id: wp.uint64,
    tree: wp.array[wp.vec4],
    target_points: wp.array[wp.vec3],
    cloud: wp.bool,
    p: wp.vec3d,
) -> wp.vec3d:
    # ``p``'s match on the target in ``float64``: the nearest target point, or the exact closest
    # point on the surface. ``icp_match``'s ``float32`` mesh query is not exact (its face can be
    # one whose true distance is a few 1e-5 longer, on a needle), and one landmark sent to another
    # face moved a converging saddle by 1e-3 where VTK's exact locator did not, so its face only
    # seeds ``closest_offset_d``'s exact search.
    closest, _distance, index = icp_match(
        index_id, tree, target_points, cloud, wp.vec3(p), FLOAT32_INF_CONSTANT
    )
    if cloud or index < 0:
        return wp.vec3d(closest)
    return p - closest_offset_d(index_id, index, p)


@wp.func
def landmark_rematch(
    index_id: wp.uint64,
    tree: wp.array[wp.vec4],
    target_points: wp.array[wp.vec3],
    cloud: wp.bool,
    p: wp.vec3d,
    previous: wp.vec3d,
) -> wp.vec3d:
    # ``landmark_match(p)`` for a landmark whose previous round's match ``previous`` lies on the
    # mesh: no face is nearer than that point, so the ball it bounds holds the answer and one walk
    # finds it, where ``landmark_match`` walks twice (the ``float32`` query, then the ball of its
    # face). The same nearest offset, a tie aside; 0.54x a whole call on ``sphere_small``, 0.65x
    # on ``sphere_med`` (2026-11-10). A cloud target has no re-search to save. Declined: a
    # ``float32`` filter ahead of each candidate's ``float64`` test (1.04-1.27x), and a face list
    # a landmark scanned while its ball stays inside the one it was listed in (exact, 0.74-0.89x
    # on the spheres but 1.08-6x on bunny and dragon, whose balls meet few candidates). Over
    # ``tree`` the faces to measure come from one ``float32`` walk the warp shares, the same
    # match: whole calls 0.6x on the scans, 0.73x on ``saddle_graded``, 0.9-1.0x on the spheres
    # (2026-12-30; 256 lanes then lost 1.15-1.3x on bunny and ``saddle_graded``).
    if not cloud:
        radius = wp.length(p - previous)
        offset = wp.vec3d(FLOAT64_INF_CONSTANT)
        if tree:
            offset = nearest_offset_listed(index_id, tree, p, radius)
        else:
            offset = nearest_offset_within(index_id, p, radius, offset)
        if wp.length_sq(offset) < FLOAT64_INF_CONSTANT:
            return p - offset
    return landmark_match(index_id, tree, target_points, cloud, p)


@wp.func
def strided_centroid(points: wp.array[wp.vec3], lane: wp.int32) -> wp.vec3d:
    # The ``float64`` mean of every point, lanes striding the array by ``wp.block_dim()``.
    total = wp.vec3d()
    i = lane
    while i < points.shape[0]:
        total += wp.vec3d(points[i])
        i += wp.block_dim()
    return block_sum(total) / wp.float64(points.shape[0])


# ``rotation_from_covariance_d``'s Newton steps and the conditioning below which it hands the
# fit to the ``float64`` SVD: its Newton matrix's determinant against the cube of its trace.
ROTATION_NEWTON_STEPS = 2
ROTATION_NEWTON_CONDITION = wp.float64(1e-6)


@wp.func
def rotation_from_covariance_d(cov: wp.mat33d) -> wp.mat33d:
    # ``rotation_from_covariance(cov, False)`` for a ``float64`` covariance, from a ``float32`` SVD
    # of the scaled covariance made orthonormal in ``float64`` and then two Newton steps on
    # ``trace(R^T cov)`` over rotations ``R0 exp([w])``: the gradient is the axial part of
    # ``R0^T cov``, the Hessian ``trace(S) I - S`` for its symmetric part ``S``. Against NumPy's
    # ``float64`` SVD the rotation is within 3e-13 (``wp.svd3`` in ``float64``: also 3e-13) and
    # 4e-16 at the median, a quarter of the cost: the ``float64`` SVD is ~50 us of latency on one
    # thread. A covariance out of ``float32`` range after scaling, or a Newton matrix too close to
    # singular (planar or collinear landmarks, a rotation the data does not fix), takes the
    # ``float64`` SVD. Scaling first also keeps a covariance near 1e-30, where the ``float64``
    # ``wp.svd3`` returns a wrong rotation, in range (2026-11-09).
    scale = largest_entry(cov)
    if not (scale > wp.float64(0.0) and scale < wp.float64(1e300)):
        return rotation_from_covariance(cov, False)
    c = cov / scale
    eye = wp.identity(3, dtype=wp.float64)
    r = wp.mat33d(rotation_from_covariance(wp.mat33(c), False))
    for _ in range(2):
        r = r * (eye * wp.float64(1.5) - wp.transpose(r) * r * wp.float64(0.5))
    for _ in range(ROTATION_NEWTON_STEPS):
        q = wp.transpose(r) * c
        gradient = wp.vec3d(q[2, 1] - q[1, 2], q[0, 2] - q[2, 0], q[1, 0] - q[0, 1])
        s = (q + wp.transpose(q)) * wp.float64(0.5)
        h = eye * wp.trace(s) - s
        t = wp.trace(h)
        minor = h[0, 0] * h[1, 1] - h[0, 1] * h[1, 0]
        if not (h[0, 0] > wp.float64(0.0) and minor > wp.float64(0.0)):
            return rotation_from_covariance(cov, False)
        if not (wp.determinant(h) > ROTATION_NEWTON_CONDITION * t * t * t):
            return rotation_from_covariance(cov, False)
        w = wp.inverse(h) * gradient
        k = wp.skew(w)
        angle_sq = wp.dot(w, w)
        a = wp.float64(1.0) - angle_sq / wp.float64(6.0)
        b = wp.float64(0.5) - angle_sq / wp.float64(24.0)
        if angle_sq > wp.float64(1e-8):
            angle = wp.sqrt(angle_sq)
            a = wp.sin(angle) / angle
            b = (wp.float64(1.0) - wp.cos(angle)) / angle_sq
        r = r * (eye + k * a + k * k * b)
    return r


# Lanes of the one ``landmark_icp`` block: a lane a landmark for up to 128 of VTK's 100-199
# landmarks, each lane's match being a chain of dependent BVH loads. Against 64 lanes (two matches a
# lane), whole ``icp(method="pyvista")`` calls 0.72x on ``sphere_small`` (500 iterations), 0.67x
# on ``sphere_med`` and 0.62x on ``sphere_large``; 256 lanes 0.87x on ``sphere_small``
# (2026-11-09). The block sums change their order with the width. The kernel has a module of its
# own because a launch width builds the whole module it is launched from.
LANDMARK_ICP_BLOCK_DIM = 128


@wp.kernel(enable_backward=False, module="unique")
def landmark_icp(
    index_id: wp.uint64,
    tree: wp.array[wp.vec4],
    target_points: wp.array[wp.vec3],
    cloud: wp.bool,
    source: wp.array[wp.vec3],
    landmark_step: wp.int32,
    landmark_count: wp.int32,
    max_iterations: wp.int32,
    max_mean_distance: wp.float64,
    closest: wp.array[wp.vec3d],
    total: wp.array[wp.mat44],
    out_cost: wp.array[wp.float64],
) -> None:
    # ``total`` holds the seed on entry and the composed map on exit; ``closest`` holds each
    # landmark's latest match, which seeds the next round's. ``out_cost`` is the mean squared
    # distance from the last fit's landmarks to their matches.
    _block, lane = wp.tid()
    seed = total[0]
    linear = wp.mat33d(
        wp.mat33(
            seed[0, 0], seed[0, 1], seed[0, 2],
            seed[1, 0], seed[1, 1], seed[1, 2],
            seed[2, 0], seed[2, 1], seed[2, 2],
        )
    )  # fmt: skip
    # The seeded source's centroid moved onto the target's. The seed is affine, so it maps the
    # source's centroid onto the seeded one's, and its own translation cancels.
    shift = strided_centroid(target_points, lane) - linear * strided_centroid(source, lane)

    count = wp.float64(landmark_count)
    cost = wp.float64(0.0)
    iteration = wp.int32(0)
    while iteration < max_iterations:
        # Match the landmarks; their centroid and their matches' in one reduction.
        sums = vec6d()
        k = lane
        while k < landmark_count:
            p = linear * wp.vec3d(source[k * landmark_step]) + shift
            q = wp.vec3d()
            if iteration == 0:
                q = landmark_match(index_id, tree, target_points, cloud, p)
            else:
                q = landmark_rematch(index_id, tree, target_points, cloud, p, closest[k])
            closest[k] = q
            sums += vec6d(p[0], p[1], p[2], q[0], q[1], q[2])
            k += wp.block_dim()
        sums = block_sum(sums)
        p_centroid = wp.vec3d(sums[0], sums[1], sums[2]) / count
        q_centroid = wp.vec3d(sums[3], sums[4], sums[5]) / count

        # The centred cross-covariance, then the rigid fit of the landmarks onto their matches.
        cov = wp.mat33d()
        k = lane
        while k < landmark_count:
            p = linear * wp.vec3d(source[k * landmark_step]) + shift
            cov += wp.outer(closest[k] - q_centroid, p - p_centroid)
            k += wp.block_dim()
        rotation = rotation_from_covariance_d(block_sum(cov))
        translation = q_centroid - rotation * p_centroid

        # How far the fit moves the landmarks, and how far it leaves them from their matches.
        moments = wp.vec2d()
        k = lane
        while k < landmark_count:
            p = linear * wp.vec3d(source[k * landmark_step]) + shift
            moved = rotation * p + translation
            moments += wp.vec2d(wp.length_sq(moved - p), wp.length_sq(moved - closest[k]))
            k += wp.block_dim()
        moments = block_sum(moments)

        linear = rotation * linear
        shift = rotation * shift + translation
        cost = moments[1] / count
        iteration += 1
        if wp.sqrt(moments[0] / count) <= max_mean_distance:
            break

    if lane == 0:
        total[0] = make_affine44(wp.mat33(linear), wp.vec3(shift))
        out_cost[0] = cost


# --- The robust scale's median absolute deviation, on the device ------------------------------
#
# ``registration._robust_scale_from_residuals`` needs the median of the in-range point-to-plane
# residuals and the median of their absolute deviations from it: one radix sort of a ``2n`` key
# buffer whose first ``n`` keys ``robust_residual_keys`` writes, both medians read off it by
# ``robust_sigma`` (the deviations' without a second sort). An out-of-range correspondence
# writes ``+inf``, which sorts last, so the in-range values are the sorted prefix and its length
# is one search, where compacting them first took a scan, a count readback and a gather. The
# medians are formed in ``float64`` exactly as the host formed them from the ``float32`` values it
# read back -- the middle value, or the mean of the two middle values -- so the scale is the same
# double; ``MAD_STATS`` is ``(sigma, in-range count)``.
MAD_STATS_VALUE = wp.int32(0)
MAD_STATS_COUNT = wp.int32(1)
MAD_STATS_SIZE = 2


@wp.func
def in_range_residual(
    current: wp.array[wp.vec3],
    closest: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    triangle_id: wp.array[wp.int32],
    distance: wp.array[wp.float32],
    max_distance: wp.float32,
    i: wp.int32,
) -> wp.float32:
    """Correspondence ``i``'s point-to-plane residual where it is in range, ``+inf`` where not."""
    # ``normals`` is the target's normal table, read at the correspondence's index through
    # ``target_unit_normal`` exactly as ``accumulate_point_to_plane_block`` reads it -- behind the
    # range test, which is what keeps a miss's ``-1`` from indexing it (a ``wp.where`` evaluates
    # both arms).
    residual = wp.float32(FLOAT32_INF_CONSTANT)
    index = triangle_id[i]
    if residual_valid(index, distance[i], max_distance):
        residual = point_to_plane_residual(
            current[i], closest[i], target_unit_normal(normals, index)
        )
    return residual


@wp.kernel
def robust_residual_keys(
    current: wp.array[wp.vec3],
    closest: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    triangle_id: wp.array[wp.int32],
    distance: wp.array[wp.float32],
    max_distance: wp.float32,
    out_keys: wp.array[wp.float32],
) -> None:
    # The medians' sort keys: ``in_range_residual``, whose ``+inf`` sorts last.
    i = wp.int32(wp.tid())
    out_keys[i] = in_range_residual(
        current, closest, normals, triangle_id, distance, max_distance, i
    )


@wp.kernel
def residual_moment(
    current: wp.array[wp.vec3],
    closest: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    triangle_id: wp.array[wp.int32],
    distance: wp.array[wp.float32],
    max_distance: wp.float32,
    centered: wp.int32,
    stride: wp.int32,
    out_sums: wp.array[wp.float64],
) -> None:
    # One pass of the in-range residuals' two-pass standard deviation, folded as the residuals are
    # formed (``in_range_residual``; the out-of-range ``+inf`` is skipped). With ``centered == 0``
    # it commits their sum and count into ``out_sums[0:2]``; with ``centered == 1`` the sum of
    # squared deviations from that mean, ``out_sums[0] / out_sums[1]``, into ``out_sums[2]``. The
    # mean is read on the device, so the two passes need no readback between them. Each block
    # stores its share in its own ``stride``-slot row, which the pass's last block adds in a fixed
    # order.
    block, lane = wp.tid()
    offset, count = block_chunk_1d(current.shape[0], block)
    mean = wp.float64(0.0)
    if centered != 0:
        mean = out_sums[0] / out_sums[1]
    total = wp.float64(0.0)
    kept = wp.float64(0.0)
    for k in range(lane, count, wp.block_dim()):
        r = in_range_residual(
            current, closest, normals, triangle_id, distance, max_distance, offset + k
        )
        if r < wp.float32(FLOAT32_INF_CONSTANT):
            d = wp.float64(r) - mean
            total += wp.where(centered != 0, d * d, d)
            kept += wp.float64(1.0)
    if centered != 0:
        store_block_total(block, lane, total, out_sums, 2, stride, last_ticket)
    else:
        store_sum_and_count(block, lane, total, kept, out_sums, stride)


@wp.func
def residual_deviation(
    sorted_residuals: wp.array[wp.float32],
    split: wp.int32,
    center: wp.float32,
    side: wp.int32,
    k: wp.int32,
) -> wp.float32:
    # The ``k``-th absolute deviation from ``center`` of one side of the sorted residuals, in
    # ascending order: below ``split`` (``side == 0``) read backwards from it, from ``split`` on
    # read forwards. Rounding is monotone, so each side's absolute deviation is sorted.
    index = wp.where(side == 0, split - 1 - k, split + k)
    return wp.abs(sorted_residuals[index] - center)


@wp.func
def deviation_order_statistic(
    sorted_residuals: wp.array[wp.float32],
    split: wp.int32,
    count: wp.int32,
    center: wp.float32,
    k: wp.int32,
) -> wp.float32:
    # The ``k``-th smallest (0-based) absolute deviation from ``center`` of
    # ``sorted_residuals[:count]``: the two sorted sides of ``residual_deviation`` merged by a
    # binary search for how many of the ``k + 1`` smallest come from the lower one, the smallest
    # share ``a`` whose next lower value is no smaller than the upper side's last taken. The same
    # value a sort of every deviation puts at ``k``: the two sides hold exactly those deviations.
    lower_count = split
    upper_count = count - split
    lo = wp.max(wp.int32(0), k + 1 - upper_count)
    hi = wp.min(k + 1, lower_count)
    while lo < hi:
        a = (lo + hi) // 2
        if residual_deviation(sorted_residuals, split, center, 0, a) < residual_deviation(
            sorted_residuals, split, center, 1, k - a
        ):
            lo = a + 1
        else:
            hi = a
    taken = wp.float32(-FLOAT32_INF_CONSTANT)
    if lo > 0:
        taken = residual_deviation(sorted_residuals, split, center, 0, lo - 1)
    if k + 1 - lo > 0:
        taken = wp.max(taken, residual_deviation(sorted_residuals, split, center, 1, k - lo))
    return taken


@wp.kernel
def robust_sigma(
    sorted_residuals: wp.array[wp.float32], n: wp.int32, out_stats: wp.array[wp.float64]
) -> None:
    # ``dim=1``: the in-range count, and ``1.4826 * MAD`` -- the normal-consistent scale -- over the
    # value slot. The median of the absolute deviations is taken off the sorted residuals by
    # ``deviation_order_statistic``, not by sorting the deviations: the same middle values, so the
    # same double, in ``numpy.median``'s form, as the residuals' own median ``center`` is.
    count = binary_search_index_left(sorted_residuals[:n], FLOAT32_INF_CONSTANT)
    out_stats[MAD_STATS_COUNT] = wp.float64(count)
    if count > 0:
        median = wp.float64(sorted_residuals[count // 2])
        if count % 2 == 0:
            median = (wp.float64(sorted_residuals[count // 2 - 1]) + median) / wp.float64(2.0)
        center = wp.float32(median)
        split = binary_search_index_left(sorted_residuals[:count], center)
        mad = wp.float64(
            deviation_order_statistic(sorted_residuals, split, count, center, count // 2)
        )
        if count % 2 == 0:
            lower = deviation_order_statistic(
                sorted_residuals, split, count, center, count // 2 - 1
            )
            mad = (wp.float64(lower) + mad) / wp.float64(2.0)
        out_stats[MAD_STATS_VALUE] = wp.float64(1.4826) * mad


@wp.func
def robust_weight_and_loss(
    residual: wp.float32, scale: wp.float32, kind: wp.int32
) -> tuple[wp.float32, wp.float32]:
    """
    IRLS weight of a residual under an M-estimator, and its term of the objective.

    ``kind``: 0 = none (unit weight), 1 = Huber (``k = scale``),
    2 = Tukey biweight (``c = scale``). A non-positive ``scale`` yields unit weight. One dispatch
    for both halves, so the weight a residual is fitted with and the loss the loop stops on
    cannot disagree about which estimator is in force.

    The loss is ``weight * residual^2`` for no kernel and for Huber, where it grows with
    ``|residual|`` like the loss itself, and twice the Tukey biweight loss ``rho`` for Tukey:
    ``c^2 / 3 * (1 - (1 - u^2)^3)`` with ``u = |r| / c``, saturating at ``c^2 / 3`` once
    ``|r| >= c``. The factor two makes every kind read ``r^2`` for a small residual.

    **Tukey cannot use ``weight * residual^2``**, because the biweight redescends: a residual beyond
    ``c`` carries zero weight, so its term is zero, and as the fit pulls it inside the kernel the
    term *rises*. Registering from a start whose residuals mostly exceed ``c`` -- an explicit
    ``robust_scale`` below the initial misalignment, which is the normal way to pass one -- makes
    that sum climb for several iterations while the pose improves, and a decrease test reads the
    first climb as convergence. ``rho`` is nondecreasing in ``|r|`` and saturates rather than
    vanishing, so it falls as the fit improves. Measured on a 5-degree start with ``c`` at 1 % of
    the bounding-box diagonal: the weighted sum rose for five iterations and the loop stopped after
    two, 4.8 degrees from the answer; the loss falls monotonically and the loop runs to it.
    """
    if kind == wp.int32(0) or scale <= wp.float32(0.0):
        return wp.float32(1.0), residual * residual
    r = wp.abs(residual)
    if kind == wp.int32(1):
        # Huber
        w = wp.float32(1.0)
        if r > scale:
            w = scale / r
        return w, w * residual * residual
    # Tukey biweight: ``t * t * t`` is ``w * t``, the same product in the same order.
    if r >= scale:
        return wp.float32(0.0), scale * scale / wp.float32(3.0)
    u = r / scale
    t = wp.float32(1.0) - u * u
    w = t * t
    return w, scale * scale / wp.float32(3.0) * (wp.float32(1.0) - w * t)


@wp.func
def solve_spd6(a: wp.spatial_matrix, b: wp.spatial_vector) -> wp.spatial_vector:
    """
    Solve the SPD 6x6 system ``a x = b`` via Cholesky (``a = L L^T``).

    Hand-written rather than routed through ``wp.dense_chol`` / ``wp.dense_subs`` /
    ``wp.dense_solve``, which look like exactly this function and are not usable here. Three
    independent reasons, any one sufficient: they are ``hidden=True`` with ``doc="WIP"``, so they
    are undocumented and unannounced in the installed Warp; they take ``wp.array[wp.float32]``
    rather than a register value, so adopting them means per-thread global scratch for ``A``,
    ``L``, ``b`` and ``x``, which is the shape measured at a 2x loss against registers; and they
    are ``float32``-only, so ``linalg``'s ``float64`` systems could not use them either.

    The two zero ``wp.spatial_vector``s below are written out longhand although the
    ``wp.spatial_matrix`` one line up is the broadcast ``wp.spatial_matrix(wp.float32(0.0))``. That
    asymmetry is Warp's, not a style slip: a one-argument ``wp.spatial_vector(x)`` binds ``x`` to
    the *templated* ``vec_t``'s ``dtype`` parameter and fails to parse -- *"Remove the extraneous
    ``dtype`` parameter when calling the templated version of ``wp.vec_t()``"*, still true in Warp
    1.20. There is no broadcast-fill spelling for it, so do not collapse these.
    """
    lower = wp.spatial_matrix(wp.float32(0.0))
    for j in range(6):
        s = a[j, j]
        for k in range(j):
            s -= lower[j, k] * lower[j, k]
        if s < wp.float32(1e-20):
            s = wp.float32(1e-20)
        ljj = wp.sqrt(s)
        lower[j, j] = ljj
        for i in range(j + 1, 6):
            v = a[i, j]
            for k in range(j):
                v -= lower[i, k] * lower[j, k]
            lower[i, j] = v / ljj
    # Forward substitution: L y = b
    y = wp.spatial_vector(
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
    )
    for i in range(6):
        v = b[i]
        for k in range(i):
            v -= lower[i, k] * y[k]
        y[i] = v / lower[i, i]
    # Back substitution: L^T x = y
    x = wp.spatial_vector(
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
    )
    for ii in range(6):
        i = 5 - ii
        v = y[i]
        for k in range(i + 1, 6):
            v -= lower[k, i] * x[k]
        x[i] = v / lower[i, i]
    return x


@wp.func
def close_point_to_plane_round(
    damping: wp.float32,
    threshold: wp.float64,
    max_iterations: wp.int32,
    out_acc: wp.array[wp.float32],
    out_total: wp.array[wp.mat44],
    out_step: wp.array[wp.mat44],
    out_state: wp.array[wp.int32],
) -> None:
    """
    Close one ``icp_point_to_plane`` iteration on the device and decide whether another runs.

    Run by one thread of the last block of ``accumulate_point_to_plane``, once the moments are
    complete. The host loop's whole per-iteration tail -- the weightless test, the 6x6 solve, the
    composition into the running transform and the convergence test -- so that the loop body is a
    fixed sequence ``_common.run_device_loop`` can record once and replay, with no readback:

    - **weightless**: no correspondence carried weight, so nothing is solved; the step is set to
      the identity and the loop stops, and the host reports ``inf``;
    - otherwise the damped system is solved, ``out_step`` written, ``out_total`` composed in place
      (``step * total``, the product and order the host ping-pong formed) and the accumulated
      moments zeroed for the next iteration -- after they are read, by this one thread, so no
      memset;
    - the loop continues by ``continue_icp_loop``, the point-to-point loop's own rule, against the
      previous kept cost in ``ICP_OLD_COST`` -- ``inf`` while the round counter is 0, i.e. before
      the first kept fit, so the first round never reads as converged. The counter advances
      exactly when a fit is kept, so a zero-initialized slot needs no ``inf`` seed.

    Every ``out_`` argument but ``out_step`` is loop state, read *and* rewritten every round; they
    wear the prefix as ``kernels/array.loop_advance``'s ``out_state`` does.
    """
    if out_acc[ICP_WEIGHT_SUM] <= wp.float32(0.0):
        # The step becomes the identity so the host's closing correspondence pass, which applies
        # ``out_step`` like every other search, leaves the pose where the weightless search found
        # it; its accumulation then sums zero weight again and the host reports ``inf``. That is
        # what lets the host learn "weightless" from the one readback it takes anyway.
        out_step[0] = wp.identity(n=4, dtype=wp.float32)
        out_state[LOOP_CONDITION] = 0
        return
    cost = out_acc[ICP_COST]
    a = wp.spatial_matrix(wp.float32(0.0))
    # Longhand for the reason ``solve_spd6`` gives: ``wp.spatial_vector`` has no broadcast fill.
    b = wp.spatial_vector(
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
    )
    for r in range(6):
        b[r] = out_acc[ICP_JTR + r]
        for c in range(6):
            a[r, c] = out_acc[ICP_JTJ + r * 6 + c]

    # Levenberg-style diagonal damping, scaled by the mean diagonal magnitude,
    # keeps the system positive-definite for planar / rank-deficient targets.
    reg = damping * wp.trace(a) / wp.float32(6.0) + wp.float32(1e-12)
    for i in range(6):
        a[i, i] += reg

    delta = -solve_spd6(a, b)
    omega = wp.spatial_top(delta)
    tvec = wp.spatial_bottom(delta)

    angle = wp.length(omega)
    rot = wp.identity(n=3, dtype=wp.float32)
    if angle > wp.float32(1e-12):
        rot = wp.quat_to_matrix(wp.quat_from_axis_angle(wp.normalize(omega), angle))

    step = make_affine44(rot, tvec)
    out_step[0] = step
    out_total[0] = wp.mul(step, out_total[0])

    for slot in range(ICP_MOMENT_SLOTS):
        out_acc[slot] = wp.float32(0.0)

    old_cost = wp.float64(FLOAT32_INF_CONSTANT)
    if out_state[LOOP_ROUND] > 0:
        old_cost = wp.float64(out_acc[ICP_OLD_COST])
    out_acc[ICP_OLD_COST] = cost
    continue_icp_loop(old_cost, wp.float64(cost), threshold, max_iterations, out_state)


@wp.func
def accumulate_point_to_plane_block(
    i: wp.int32,
    lane: wp.int32,
    source: wp.array[wp.vec3],
    target: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    distance: wp.array[wp.float32],
    triangle_id: wp.array[wp.int32],
    max_distance: wp.float32,
    robust_kind: wp.int32,
    robust_scale: wp.float32,
    stride: wp.int32,
    n_blocks: wp.int32,
    damping: wp.float32,
    threshold: wp.float64,
    max_iterations: wp.int32,
    out_acc: wp.array[wp.float32],
    out_total: wp.array[wp.mat44],
    out_step: wp.array[wp.mat44],
    out_state: wp.array[wp.int32],
    out_ticket: wp.array[wp.int32],
) -> None:
    # Launched ``wp.launch_tiled(dim=blocks_1d(n), block_dim=TILE_1D)``: one block per
    # ``ITEMS_PER_BLOCK_1D`` correspondences, lanes striding that block's own chunk, and one packed
    # block reduction of all 44 moment slots (the normal matrix, the right-hand side, the two
    # scalars) stored in the block's ``stride``-slot row, which the last block adds in a fixed
    # order into the leading slots.
    #
    # It was every lane walking a ``TILE_1D`` chunk with lane 0 publishing, which put one add per
    # block on each of 44 hot addresses at ``n / TILE_1D`` blocks. Same finding as
    # ``accumulate_procrustes_moments``: the redundant lanes were nearly free and the atomic
    # contention was the cost, worth an order of magnitude at a million correspondences.
    #
    # One packed fold rather than three (matrix, vector, scalar pair): ``block_sum`` of a vector is
    # componentwise the per-quantity sums, bit for bit, so this is two barriers per block fewer and
    # the three accumulators are one buffer. The tree is the *more* accurate arm on every
    # component, which matters here because the normal matrix is what ``point_to_plane_round``
    # factorizes.
    #
    # ``target`` is the per-correspondence matched point, and ``normals`` the target's own normal
    # table -- per face for a mesh, per vertex for a cloud -- read at the correspondence's index,
    # which a valid correspondence has non-negative.
    offset, remaining = block_chunk_1d(source.shape[0], i)
    if remaining <= 0:
        return

    count = wp.min(remaining, ITEMS_PER_BLOCK_1D)
    jtj = wp.spatial_matrix(wp.float32(0.0))
    jtr = wp.spatial_vector(
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
    )
    cost = wp.float32(0.0)
    # Sum of the robust weight itself, not the "in-range hit" count ``residual_valid`` already
    # gates on: a Tukey kernel can drive *every* in-range correspondence's weight to exactly zero
    # (``r >= scale``, e.g. a ``robust_scale`` too tight for the residual distribution, or a
    # previous iteration's step overshooting far past what a first-iteration-derived scale
    # anticipated), which leaves ``jtj``/``jtr``/``cost`` all zero without a single rejection ever
    # firing. The caller uses this to tell that case apart from genuine convergence.
    weight_sum = wp.float32(0.0)
    for k in range(lane, count, wp.block_dim()):
        idx = offset + k
        if not residual_valid(triangle_id[idx], distance[idx], max_distance):
            continue
        nrm = target_unit_normal(normals, triangle_id[idx])
        x = source[idx]
        residual = point_to_plane_residual(x, target[idx], nrm)
        w, loss = robust_weight_and_loss(residual, robust_scale, robust_kind)
        # Jacobian of the point-to-plane residual: [x x n ; n]
        j = wp.spatial_vector(wp.cross(x, nrm), nrm)
        jtj += w * wp.outer(j, j)
        jtr += (w * residual) * j
        cost += loss
        weight_sum += w

    # The default constructor, not a zero-fill: every slot is written just below.
    packed = wp.vector(length=ICP_MOMENT_SLOTS, dtype=wp.float32)
    for r in range(6):
        packed[ICP_JTR + r] = jtr[r]
        for c in range(6):
            packed[ICP_JTJ + r * 6 + c] = jtj[r, c]
    packed[ICP_COST] = cost
    packed[ICP_WEIGHT_SUM] = weight_sum
    last = store_block_sum(i, lane, packed, out_acc, 0, stride)
    if out_state.shape[0] == 0:
        return
    # A loop round: the block that completes the moments closes it (``close_point_to_plane_round``)
    # in this launch. A zero-length ``out_state`` (the scoring pass after the loop) only sums.
    if out_acc.shape[0] == stride:
        last = last_atomic_block(lane, out_ticket, n_blocks)
    if last != 0 and lane == 0:
        close_point_to_plane_round(
            damping, threshold, max_iterations, out_acc, out_total, out_step, out_state
        )


@wp.kernel
def median_gate(
    state: wp.array[wp.uint64],
    pair: wp.int32,
    fraction: wp.float64,
    factor: wp.float64,
    out_gate: wp.array[wp.float32],
) -> None:
    # ``icp_point_to_plane``'s ``max_distance_factor`` gate on the device: ``factor`` times the
    # median of the ``float32`` distances whose radix select left ``state``
    # (``_common.launch_radix_select``), the lower order statistic and, with ``pair``, the next one
    # interpolated at ``fraction`` from the nearer end as ``reduce.quantile`` does, in ``float64``
    # and rounded once to ``float32``: the value the host-issued loop passes as ``max_distance``.
    # One thread.
    key = state[SELECT_PREFIX]
    next_key = key
    if pair != 0 and state[SELECT_RANK] + wp.uint64(1) >= state[SELECT_RUN]:
        next_key = UINT64_MAX_CONSTANT - state[SELECT_SUCCESSOR]
    low = wp.float64(float_from_ordered_bits(wp.uint32(key)))
    high = wp.float64(float_from_ordered_bits(wp.uint32(next_key)))
    median = low
    if fraction != wp.float64(0.0):
        if fraction < wp.float64(0.5):
            median = low + (high - low) * fraction
        else:
            median = high - (high - low) * (wp.float64(1.0) - fraction)
    out_gate[0] = wp.float32(factor * median)


@wp.kernel
def accumulate_point_to_plane(
    source: wp.array[wp.vec3],
    target: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    distance: wp.array[wp.float32],
    triangle_id: wp.array[wp.int32],
    max_distance: wp.float32,
    gate: wp.array[wp.float32],
    robust_kind: wp.int32,
    robust_scale: wp.float32,
    stride: wp.int32,
    n_blocks: wp.int32,
    damping: wp.float32,
    threshold: wp.float64,
    max_iterations: wp.int32,
    out_acc: wp.array[wp.float32],
    out_total: wp.array[wp.mat44],
    out_step: wp.array[wp.mat44],
    out_state: wp.array[wp.int32],
    out_ticket: wp.array[wp.int32],
) -> None:
    # ``accumulate_point_to_plane_block`` at this thread, gated at ``gate[0]`` (``median_gate``)
    # in place of ``max_distance`` when ``gate`` holds a value.
    i, lane = wp.tid()
    gated = max_distance
    if gate.shape[0] > 0:
        gated = gate[0]
    accumulate_point_to_plane_block(
        i,
        lane,
        source,
        target,
        normals,
        distance,
        triangle_id,
        gated,
        robust_kind,
        robust_scale,
        stride,
        n_blocks,
        damping,
        threshold,
        max_iterations,
        out_acc,
        out_total,
        out_step,
        out_state,
        out_ticket,
    )


@wp.kernel
def icp_point_to_plane_rounds_serial(
    n_blocks: wp.int32,
    index_id: wp.uint64,
    tree: wp.array[wp.vec4],
    target_points: wp.array[wp.vec3],
    cloud: wp.bool,
    query_max: wp.float32,
    order: wp.array[wp.int32],
    normals: wp.array[wp.vec3],
    max_distance: wp.float32,
    robust_kind: wp.int32,
    robust_scale: wp.float32,
    stride: wp.int32,
    damping: wp.float32,
    threshold: wp.float64,
    max_iterations: wp.int32,
    current: wp.array[wp.vec3],
    closest: wp.array[wp.vec3],
    distance: wp.array[wp.float32],
    triangle_id: wp.array[wp.int32],
    acc: wp.array[wp.float32],
    total: wp.array[wp.mat44],
    step: wp.array[wp.mat44],
    state: wp.array[wp.int32],
    ticket: wp.array[wp.int32],
) -> None:
    # ``registration.icp_point_to_plane``'s rounds after round 0 on the CPU device, in one launch
    # of one one-lane block: while the state's condition holds -- ``wp.capture_while``'s test
    # before each replayed round there -- ``point_to_plane_correspondence_pass`` moving
    # ``current`` by ``step`` in place, then ``accumulate_point_to_plane`` closing the round, every
    # thread and block in launch order. That device runs them one after another, so this is the
    # replayed loop to the bit. Every array is the loop's state, rewritten in place every round.
    while state[LOOP_CONDITION] != 0:
        for tid in range(current.shape[0]):
            point_to_plane_correspondence_at(
                ordered_item(order, tid), index_id, tree, target_points, current, step, cloud,
                query_max, current, closest, distance, triangle_id,
            )  # fmt: skip
        for block in range(n_blocks):
            accumulate_point_to_plane_block(
                block, 0, current, closest, normals, distance, triangle_id, max_distance,
                robust_kind, robust_scale, stride, n_blocks, damping, threshold, max_iterations,
                acc, total, step, state, ticket,
            )  # fmt: skip


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (TILE_1D,))
    declare_block_dims(landmark_icp, (LANDMARK_ICP_BLOCK_DIM,))


_declare_block_dims()
