from collections.abc import Callable
from typing import NamedTuple

import warp as wp

from ordito.constants import FLOAT32_INF_CONSTANT, INT64_MAX, TILE_1D
from ordito.kernels import array as kernel_array
from ordito.kernels import grouping as kernel_grouping
from ordito.kernels.algorithms import bfs as kernel_bfs
from ordito.kernels.algorithms.packed_tree import nearest_in_point_tree
from ordito.kernels.array import (
    append_slot,
    declare_block_dims,
    ordered_item,
    popcount32,
    query_point,
    row_chunk_entries,
    walk_item,
)
from ordito.kernels.halfedge import halfedge_endpoints
from ordito.kernels.reduce import (
    block_barrier,
    block_chunk_1d,
    block_min,
    sync_block,
    thread_fence,
    warp_ballot,
    warp_broadcast,
    warp_broadcast_vec3,
    warp_inclusive_sum,
    warp_lane_rank,
    warp_min_vec3,
)
from ordito.kernels.triangles import corner_triple

wp.set_module_options({"enable_backward": False})

# Iterative-deepening k-nearest search. A scan at radius ``r`` enumerates every point within
# Euclidean distance ``r``, so a row whose k-th distance is at most ``r`` is provably the exact
# k-NN and the loop can stop. Both accelerators enumerate the ball directly -- the BVH through
# ``wp.bvh_query_sphere`` and the grid through ``wp.hash_grid_query`` -- so the certificate is the
# same statement on both, and neither pays for the bounding cube's extra 6/pi ~ 1.91x of volume.
#
# The loop is a bounded ``for``, never a ``while``: with a NaN query every comparison is false and
# ``r * RADIUS_GROWTH`` stays NaN, which would hang the device. The last attempt is forced to the
# complete radius, which makes termination unconditional and the result exact regardless.
#
# The attempt budget is generous because growth is geometric: the doublings before the successful
# scan sum to less than that scan costs, so a spare attempt is nearly free — whereas running *out*
# of attempts forces the complete scan, which is the whole-cloud brute force this change exists to
# avoid. 16 doublings cover a query 3 x 10^4 spacings away from the cloud.
# A ball walk over a hash grid with fewer queries than this runs a block a query on CUDA, its lanes
# taking the query's cells side by side (``ball_count_in_cells``; ``_common.tiled_ball_walk``):
# with few queries the one-thread walk's chain of dependent loads is the launch. Counts, call time
# against the one-thread walk over cells of twice the radius (its own best below this): 0.60-0.76x
# at 2.5 k to 40 k queries (``radius_outlier_mask``); the Gaussian measure's sum 0.40-0.69x. At
# 437 k ordered queries the one-thread walk wins (1.6-2.3x), whose neighbouring threads share
# cache lines.
TILED_BALL_WALK_MAX_QUERIES = 1 << 16
TILED_BALL_WALK_BLOCK_DIM = 32

# Query counts below which a cell-local ball walk built here (the outlier masks of ``points``,
# ``interpolation.interpolate_from_points``) takes hash-grid cells of twice the radius
# (``_common.ball_grid_cell_width``). Call time against cells of the radius, at a radius of two
# mean edges, CUDA: 0.72-0.80x at 2.5 k points, 0.87-0.92x at 10 k, 0.85-0.95x at 40 k, and
# 1.0-1.25x at 160 k scrambled (``plane_outlier_mask`` gains nothing anywhere and keeps the radius).
# The CPU gains at every size, 0.63-0.95x up to 0.72-0.77x at 160 k, so it always takes them.
BALL_GRID_WIDE_CELL_QUERIES_CUDA = 1 << 16
BALL_GRID_WIDE_CELL_QUERIES_CPU = 1 << 31

MAX_SEARCH_ATTEMPTS = wp.int32(16)
RADIUS_GROWTH = wp.float32(2.0)

# Indices a grid k-NN row carries when its search was handed to a tree rather than finished by a
# linear scan; both are distinct from ``-1``, which is an answer (no point in range). The grid
# hands over every row its widest cell walk cannot certify, sorted by what the walk learned, and
# the tree's ball search starts from that rather than from ``initial_radius``:
#
# * ``DEFERRED_ROW``: the walk, of radius ``walked``, held a point. Fewer than ``k`` points lie
#   within ``walked``, so the ball starts there: at the walk's ``k``-th distance when the walk
#   filled the row (one ball then certifies it), else ``SEED_MARGIN`` initial radii past
#   ``walked``, the margin growing by ``SEED_GROWTH``. The grid leaves ``walked`` and the start in
#   the row's first two distance slots. Only above ``k = 1``, where a point inside the walk
#   certifies the row.
# * ``DEFERRED_FAR_ROW``: no point within the walk. ``nearest_point_via_bvh`` answers it at
#   ``k = 1``; above it the ball starts ``SEED_MARGIN`` initial radii past the nearest distance,
#   read off the point tree's nearest-point descent (``bvh_nearest_point``), whose cost does not
#   grow with the distance.
#
# Why every row and not only those on the cloud: an uncertified row's other finish is a serial scan
# of every point by one thread, so a single such row holds the whole launch for ``n`` point tests.
# It is a tail, not throughput, and the few rows beside a sparse patch of a scanned cloud are
# enough: three such rows in 20 000 queries eight spacings off a 100 k-point ``lucy`` subset made
# the call 10.8x slower than handing them over, and the ratio grows with ``n``. The earlier rule
# deferred only rows on the cloud, having measured the BVH's radius search lose to the scan off
# it; that search grew its ball from the query by doubling, which overshoots a distant surface and
# encloses a cap of it several times the answer's. The seeds remove that.
DEFERRED_ROW = wp.int32(-2)
DEFERRED_FAR_ROW = wp.int32(-3)

# A deferring grid search hands a row over as ``DEFERRED_FAR_ROW`` as soon as this many cell walks
# have all come back empty, rather than widening on to ``widest``: no point lies within twice the
# initial radius, and the walks still to come are the costly ones (cubic in the radius) that only
# the tree's nearest-point descent answers cheaply. After one empty walk is too early: a row one to
# two initial radii off still finishes in the grid in a walk or two, and handing it over cost a
# 0.6x at ``k = 7`` on a 1 M-point ``lucy`` subset queried 1 % of its diagonal off. After two it is
# neutral there and 1.3-2.1x on queries 10 % of the diagonal off. Above ``k = 1`` only: a ``k = 1``
# initial radius is several times smaller, so two empty walks come at a third of the distance, and
# the hand-off (whose tree build is the cost) lost 0.57-0.71x on 1-2 M-point ``lucy`` subsets
# queried 1 % of the diagonal off.
FAR_AFTER_EMPTY_WALKS = wp.int32(2)

# How a grid search hands rows over (its ``defer``; 0 never does). ``DEFER_LATE`` rows go once a
# wider walk would cost more than touching every point. ``DEFER_EARLY`` ones go after
# ``EARLY_AFTER_WALKS`` walks whatever those found: a tree of boxes answers a row anywhere in a few
# microseconds (``box_runs.nearest_in_runs_kernel``, CUDA), where a row beside a sparse patch held
# the launch for 21 ms on ``lucy``. After one walk is too early (``dragon`` and a 1 M cube
# 1.3-1.6x at small ``k``), after three gives a cloud with outliers up to 1.6x.
DEFER_LATE = wp.int32(1)
DEFER_EARLY = wp.int32(2)
EARLY_AFTER_WALKS = wp.int32(2)

# Points a ``DEFER_EARLY`` row reads before it goes too, whatever it found. The cells suit an
# even cloud: where half of one lies in a clump, or a few outliers stretch its box, a cell holds
# most of the points and each query beside it read them all (438 k points at ``k = 4``, half in a
# clump a hundredth as wide 106 -> 2.1 ms, ten outliers a thousand radii off 303 -> 4.2; the walks
# of an even cloud 1.02-1.04x for the count). At 1 024 ``dragon`` lists enough rows for 1.28x, at
# 4 096 a surface graded a hundredfold keeps 0.64x of the 0.49x. The CPU, whose finish is a ball
# search from the cut walk's loose ``k``-th distance, reads on: handing over took it 1.8-3.9x.
CROWDED_WALK = wp.int32(2048)

# The seeded finish of a deferred row (see ``DEFERRED_ROW``): an unfilled ball grows its margin
# past the seed by ``SEED_GROWTH`` rather than doubling its radius. The margin matters far off the
# cloud, where the ball's cap of the surface grows with it, and a margin too small costs only a
# few small balls: swept 1 / 0.5 / 0.25 / 0.125 / 0.0625 on ``lucy`` subsets, 0.125 was 1.6x faster
# than 1 on queries 10 % of the diagonal off and within 1.05x of the best in every cell. The growth
# is gentler than the plain search's because a deferred row is one thread's tail, priced by its
# last ball alone: doubling can land that ball anywhere up to twice the answer's radius. Simulated
# over the deferred rows of ``lucy`` subsets queried 8 spacings, 1 % and 10 % of the diagonal off
# (seeded at the nearest distance), ``sqrt(2)`` cut the worst row's candidates up to 6.5x against
# doubling, at a sum within 1.1x everywhere. Seeding a row the walk touched at the walk radius
# rather than at its nearest distance took the one deferred row of 20 000 queries eight spacings off
# a 2 M-point subset at ``k = 64`` from 0.77x to parity with the old rule.
SEED_MARGIN = wp.float32(0.125)
SEED_GROWTH = wp.float32(1.41421356)
# Twice the plain search's attempts, so the gentler growth reaches as far before the forced
# complete attempt.
SEED_ATTEMPTS = wp.int32(2 * int(MAX_SEARCH_ATTEMPTS))

# The radius a grid k-NN walk starts at, measured on the query set rather than modelled. The
# caller's estimate (``neighbors.knn_initial_radius``) inverts a uniform *volume* density, which is
# right for a solid cloud and too wide for a surface sample: on a 1 M-point ``lucy`` subset it is
# about 31 point spacings at ``k = 64``, seven times the answer's radius, and every point in that
# ball is inserted into the row (an unrolled ``K``-slot shift each), so the grid lost to the BVH
# (123 vs 73 ms). The cell width is not the lever: narrowing the cell alone bought 1.14x, and a cell
# at the ``extent / grid_bins`` floor is a cliff (a 1 M uniform cube at ``k = 7`` took 3 s instead
# of 3 ms), so the cell stays the estimate's and only the start radius moves.
#
# ``knn_start_sample`` walks ``START_SAMPLE_ROWS`` strided query rows once each, at the largest of
# ``start_fraction``'s fractions of the initial radius, counting the points within each, and adds
# one to the histogram slot of the smallest fraction holding ``k`` of them (slot ``START_BEYOND``
# when none does), with integer atomics, so the histogram is exact in any order. The main launch
# (``START_SCALED``) then starts every row at ``START_MARGIN`` times the fraction at the
# ``START_QUANTILE_TENTHS`` quantile, clamped to at most one initial radius. No readback: each
# thread reads the six slots. On a solid cloud, or queries off the cloud, the quantile is
# ``START_BEYOND`` and the walk starts where it did.
#
# Measured, not modelled. Over bunny to 2 M-point ``lucy`` and uniform cubes, self queries and 1 %
# of the diagonal, 8 spacings and 10 % of the diagonal off, ``k = 7`` and 64, a start of 1.25 times
# the 0.9 quantile of the exact ``k``-th distances (oracle-chosen per case) lost nowhere (>= 0.99x)
# and won up to 3.2x on surface clouds; 0.5 / 0.75 quantiles or a 1.5 margin each lost somewhere.
# The sample counts rather than runs the k-NN walk: a first version that ran the row kernel over
# the sample, starting small and deepening, cost a row's whole serial walk ahead of the main launch
# (0.22x on ``bunny_decimated``, 0.9x on queries 1 % of the diagonal off ``lucy``, where the scale
# stays 1). One walk at half the initial radius with no row to insert into is short.
START_OFF = wp.int32(0)
START_SCALED = wp.int32(1)
START_SAMPLE_ROWS = 1024
# The sample's fractions of the initial radius, ``start_fraction(slot)`` for ``slot`` below
# ``START_BEYOND``: 0.5, 0.35, 0.25, 0.18 and 0.125.
START_BEYOND = 5
START_QUANTILE_TENTHS = wp.int32(9)
START_MARGIN = wp.float32(1.25)
# Points a sampled row reads before it is taken to stand in or beside a crowd, whose neighbours are
# close: the smallest fraction. A cell holding most of a clumped cloud held the launch for 80-200 ms
# at one and two million points; the rows of scans and even clouds read up to 4 700.
CROWDED_SAMPLE = 1 << 13


@wp.func
def start_fraction(slot: wp.int32) -> wp.float32:
    # The sample's fraction ``slot`` of the initial radius, or ``1.0`` for ``START_BEYOND``: each is
    # half the one two slots before it, from one half down.
    return wp.where(
        slot >= START_BEYOND,
        wp.float32(1.0),
        wp.float32(0.5) * wp.pow(wp.float32(0.70710678), wp.float32(slot)),
    )


@wp.kernel
def knn_start_sample(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    grid_id: wp.uint64,
    k: wp.int32,
    initial_radius: wp.float32,
    row_stride: wp.int32,
    out_start_histogram: wp.array[wp.int32],
) -> None:
    # One sampled row (see ``START_SCALED``): thread ``t`` reads query ``t * row_stride``.
    q = queries[wp.int32(wp.tid()) * row_stride]
    reach0 = start_fraction(0) * initial_radius
    reach1 = start_fraction(1) * initial_radius
    reach2 = start_fraction(2) * initial_radius
    reach3 = start_fraction(3) * initial_radius
    reach4 = start_fraction(4) * initial_radius
    within0 = wp.int32(0)
    within1 = wp.int32(0)
    within2 = wp.int32(0)
    within3 = wp.int32(0)
    within4 = wp.int32(0)
    query = wp.hash_grid_query(grid_id, q, reach0)
    point_index = wp.int32(-1)
    # Full at the smallest fraction decides the row, and so does a crowd: see ``CROWDED_SAMPLE``.
    left = wp.int32(CROWDED_SAMPLE)
    while within4 < k and left > 0 and wp.hash_grid_query_next(query, point_index):
        left -= 1
        d = wp.length(points[point_index] - q)
        within0 += wp.where(d <= reach0, 1, 0)
        within1 += wp.where(d <= reach1, 1, 0)
        within2 += wp.where(d <= reach2, 1, 0)
        within3 += wp.where(d <= reach3, 1, 0)
        within4 += wp.where(d <= reach4, 1, 0)
    held = (
        wp.where(within0 >= k, 1, 0)
        + wp.where(within1 >= k, 1, 0)
        + wp.where(within2 >= k, 1, 0)
        + wp.where(within3 >= k, 1, 0)
        + wp.where(within4 >= k, 1, 0)
    )
    slot = wp.where(held == 0, START_BEYOND, held - 1)
    wp.atomic_add(out_start_histogram, wp.where(left == 0, START_BEYOND - 1, slot), 1)


@wp.func
def sampled_start_scale(start_histogram: wp.array[wp.int32]) -> wp.float32:
    # The start radius over the initial radius that ``START_SCALED`` reads off the sample's
    # histogram: ``START_MARGIN`` times the fraction at its ``START_QUANTILE_TENTHS`` quantile. A
    # walk of one query holds it to one. Slots run from the largest fraction down, so the walk is
    # from the last slot of a fraction to the first, then ``START_BEYOND``.
    total = wp.int32(0)
    for slot in range(START_BEYOND + 1):
        total += start_histogram[slot]
    target = (total * START_QUANTILE_TENTHS + 9) // 10
    cumulative = wp.int32(0)
    chosen = wp.int32(START_BEYOND)
    for step in range(START_BEYOND):
        slot = START_BEYOND - 1 - step
        cumulative += start_histogram[slot]
        if total > 0 and cumulative >= target and chosen == START_BEYOND:
            chosen = slot
    return START_MARGIN * start_fraction(chosen)


# Candidate-row sizes the register-resident k-NN kernels are generated for. The row is held in a
# ``wp.types.vector(length=K)`` value type, i.e. in registers, so ``K`` must be a compile-time
# constant and one kernel exists per bucket. A query takes the smallest bucket that fits its ``k``,
# keeps the ``K`` nearest (a superset of the ``k`` nearest) and writes out only the first ``k``
# slots; a ``k`` past the largest bucket falls back to the global-memory row kernels.
#
# The register row beats the global-memory one at every bucket, by more the wider the row.
# **64 is the last bucket because that is where the curve turns, not because the gain runs out**: a
# row costs ``2 * K`` registers, and ``wp.get_cuda_kernel_properties`` reports the grid's buckets
# at 52-201 registers with ``local_memory_size`` 0 up to 48 slots, and the 64-slot one at the
# 255-register-per-thread hardware limit with 144 bytes spilled (Warp 1.20). A 96-wide row must
# spill far more, which drops it back below the k=64 gain -- the bucket list ends where the
# register file does, not at an arbitrary cut, and no in-repo caller asks for more.
#
# **A query pays for its bucket, not its ``k``**, in the walk as well as the insert: the wider
# kernel's registers leave room for fewer blocks. So the buckets are close: at powers of two alone
# the usual "k and itself" (9, 17, 33) carried nearly twice the row it needed (2026-12-27, CUDA
# grid self-queries, with ``KNN_NARROW_ROW_BUCKETS``: k = 17 0.57x on lucy and 0.55x on dragon,
# 0.91x on bunny; k = 33 0.53x, 0.46x, 0.66x; k = 9 0.81x, 0.85x, 0.98x). A 20 and a 36 bucket
# would take another 5-8 % at their own sizes. Declined: a row holding exactly ``k`` in a wider
# bucket (its first ``K - k`` slots filled below any distance, so a candidate past the k-th is
# refused at once): 0.87-0.98x in the 64 bucket, but 1.5x at k = 24 of a 24 bucket on dragon.
#
# **``cuda_max_registers`` does not move that wall, and it was measured rather than assumed.**
# Capping below a kernel's natural register count does not make it leaner, it makes it *spill*:
# rebuilt under every cap, the shipped buckets report non-zero ``local_memory_size`` and run
# several times slower, with results identical. That is also the answer to the 96-bucket question
# above. The buckets stay uncapped.
#
# The buckets are not free: they cost ``4 x len(KNN_ROW_BUCKETS)`` generated kernels: going
# from 6 to 12 took this module's cold CPU build from 6.6 to 11.2 s.
KNN_ROW_BUCKETS = (1, 4, 8, 12, 16, 24, 32, 40, 48, 64)

# The buckets launched in blocks of ``KNN_NARROW_ROW_BLOCK_DIM`` threads on CUDA. An SM holds as
# many blocks as its register file has room for, and at 32 slots (147 registers) that is one block
# of 256 threads against three of 128: 0.78-0.80x on dragon and lucy, par on bunny. Under 32 slots
# two blocks of 256 fit already and 128 is at par; at 64 (255 registers and 144 bytes spilled) the
# narrow block is 0.98-1.01x on the grid and 1.04-1.18x on the tree, so it keeps 256.
KNN_NARROW_ROW_BUCKETS = (32, 40, 48)
KNN_NARROW_ROW_BLOCK_DIM = 128

# Which accelerator ``ball_count_in_radius`` / ``ball_collect`` traverse. The ball query is one
# algorithm -- same acceptance rule, same emit protocol -- over two broad phases whose query
# objects are different types with different ``_next`` builtins, so the enumeration cannot be
# abstracted behind a ``wp.Function`` parameter (``wp.launch`` cannot pass
# one as a kernel argument). An int selector can: the branch is warp-uniform, both traversals
# compile into this one module, and the merged kernels measure within noise of the two they replace
# on the BVH side and slightly faster on the hash-grid side, where the counting pass no longer
# allocates a throwaway per-thread distance slot.
ACCEL_HASHGRID = wp.int32(0)
ACCEL_BVH = wp.int32(1)


# The two BVH walk protocols, over a *query* rather than over a bvh id and bounds.
#
# Taking the query is what Warp 1.17 made possible and it is the whole point of these two: a
# ``wp.BvhQuery`` is the common type over the aabb / sphere / capsule query kinds, and a
# ``@wp.func`` may take one as a parameter and another may return one. Before that, a walk was
# pinned to the constructor that opened it, so every query kind carried its own copy of these four
# lines.
#
# ``@wp.func`` calls inline at codegen, so this is free -- confirmed rather than assumed, with
# ``wp.get_cuda_kernel_properties`` reporting identical register counts and zero local memory
# across the extraction. And the move is *provably* behaviour-neutral where a float32 extraction
# would not be (a green suite is not evidence): neither shared run
# contains a floating-point expression, so there is no evaluation order for it to disturb.


@wp.func
def bvh_walk_count(query: wp.BvhQuery) -> wp.int32:
    # Every primitive the query returns, counted, with no narrow phase.
    j = wp.int32(0)
    c = wp.int32(0)
    while wp.bvh_query_next(query, j):
        c = c + 1
    return c


@wp.func
def bvh_walk_emit(query: wp.BvhQuery, base: wp.int32, out_indices: wp.array[wp.int32]) -> wp.int32:
    # The same primitives ``bvh_walk_count`` counts, written contiguously from ``base``. Counting
    # and emitting are separate walks rather than one ``write``-flagged function: the counting pass
    # then needs no output array at all, and the emit loop carries no per-candidate branch.
    j = wp.int32(0)
    c = wp.int32(0)
    while wp.bvh_query_next(query, j):
        out_indices[base + c] = j
        c = c + 1
    return c


# The ball-shaped broad phase over bounds, and it is *not* a tighter spelling of the box one below.
# ``wp.bvh_query_sphere`` prunes on an exact sphere-AABB squared distance where
# ``wp.bvh_query_aabb`` prunes on a box overlap. On Warp 1.17 the box traversal was far the more
# expensive of the two per candidate returned. Warp 1.18's traversal rewrite made the sphere walk
# 1.7-2.2x slower on surface clouds and left the box walk where it was, so the verdict was
# re-taken through the public calls with every ball enumeration in this module (and the curvature
# and edge-distance ones) swapped for the circumscribed box plus the exact ``in_ball`` test: the
# sphere still wins at the benchmark points -- ball queries 1.00-1.02x at two mean edges and
# 1.10-1.14x at four, k-NN rows 1.00-1.45x, the weighted query 1.09-1.33x. So a caller whose
# predicate is a ball still wants this pair rather than the box pair plus a narrow phase. Both
# counts are exact against a brute-force oracle.
@wp.kernel
def query_bvh_ball_count(
    queries: wp.array[wp.vec3],
    bvh_id: wp.uint64,
    radius: wp.float32,
    lanes: wp.int32,
    out_counts: wp.array[wp.int32],
) -> None:
    # Broad-phase hits of each ball: every bound whose AABB comes within ``radius`` of the query.
    tid = walk_item(wp.int32(wp.tid()), lanes)
    if tid < 0:
        return
    out_counts[tid] = bvh_walk_count(wp.bvh_query_sphere(bvh_id, queries[tid], radius))


@wp.kernel
def query_bvh_ball_neighbors(
    queries: wp.array[wp.vec3],
    bvh_id: wp.uint64,
    radius: wp.float32,
    offsets: wp.array[wp.int32],
    lanes: wp.int32,
    out_indices: wp.array[wp.int32],
) -> None:
    tid = walk_item(wp.int32(wp.tid()), lanes)
    if tid < 0:
        return
    bvh_walk_emit(wp.bvh_query_sphere(bvh_id, queries[tid], radius), offsets[tid], out_indices)


# The per-query-box pair, in the order its wrapper appears. Same walk skeleton as the
# ball above and a different node test.
#
# There was a third pair here, for one warp-uniform half extent, and it is gone: it was exactly
# this one at ``q -+ h``, returned an identical set, and the corner buffers it saved measured flat
# against a query several milliseconds long. Do not reintroduce it without a number.
@wp.kernel
def query_bvh_box_count(
    query_lower: wp.array[wp.vec3],
    query_upper: wp.array[wp.vec3],
    bvh_id: wp.uint64,
    lanes: wp.int32,
    out_counts: wp.array[wp.int32],
) -> None:
    # Broad-phase hits of each box.
    tid = walk_item(wp.int32(wp.tid()), lanes)
    if tid < 0:
        return
    query = wp.bvh_query_aabb(bvh_id, query_lower[tid], query_upper[tid], root=-1)
    out_counts[tid] = bvh_walk_count(query)


@wp.kernel
def query_bvh_box_neighbors(
    query_lower: wp.array[wp.vec3],
    query_upper: wp.array[wp.vec3],
    bvh_id: wp.uint64,
    offsets: wp.array[wp.int32],
    lanes: wp.int32,
    out_indices: wp.array[wp.int32],
) -> None:
    # Emit the same hits ``query_bvh_box_count`` counted; the emit protocol is ``bvh_walk_emit``'s.
    tid = walk_item(wp.int32(wp.tid()), lanes)
    if tid < 0:
        return
    query = wp.bvh_query_aabb(bvh_id, query_lower[tid], query_upper[tid], root=-1)
    bvh_walk_emit(query, offsets[tid], out_indices)


@wp.func
def grid_cell_coord(v: wp.float32) -> wp.int32:
    # The hash-grid cell coordinate of a position already scaled by the inverse cell width, as
    # ``wp.hash_grid_query`` takes it (Warp's ``hash_grid_cell_coord``): the floor, saturated to
    # ``[INT_MIN, INT_MAX - 1]``, and 0 for NaN. A walk over these cells meets exactly the query's.
    c = wp.floor(v)
    if c != c:
        return wp.int32(0)
    if c >= wp.float32(2147483648.0):
        return wp.int32(2147483646)
    if c < wp.float32(-2147483648.0):
        return wp.int32(-2147483647) - wp.int32(1)
    return wp.int32(c)


@wp.func
def ball_cell_box(
    center: wp.vec3, radius: wp.float32, cell_width_inv: wp.float32, resolution: wp.int32
) -> tuple[wp.vec3i, wp.vec3i]:
    # The first cell and the cell count along each axis of the box ``wp.hash_grid_query(grid,
    # center, radius)`` walks, for a ball walk that hands its cells to several lanes
    # (``ball_cell_probe``). ``cell_width_inv`` is the grid's ``float32(1 / cell_width)`` and
    # ``resolution`` its cells along an axis: like the query, a box never spans more than that, so
    # no bucket is walked twice.
    first = wp.vec3i(
        grid_cell_coord((center[0] - radius) * cell_width_inv),
        grid_cell_coord((center[1] - radius) * cell_width_inv),
        grid_cell_coord((center[2] - radius) * cell_width_inv),
    )
    last = wp.vec3i(
        grid_cell_coord((center[0] + radius) * cell_width_inv),
        grid_cell_coord((center[1] + radius) * cell_width_inv),
        grid_cell_coord((center[2] + radius) * cell_width_inv),
    )
    counts = wp.vec3i()
    for axis in range(3):
        counts[axis] = wp.min(
            wp.int32(wp.int64(last[axis]) - wp.int64(first[axis]) + wp.int64(1)), resolution
        )
    return first, counts


@wp.func
def ball_cell_probe(
    first: wp.vec3i, counts: wp.vec3i, c: wp.int32, cell_width: wp.float32
) -> wp.vec3:
    # The centre of the box's ``c``-th cell (x fastest). Warp has no per-cell hash-grid entry point,
    # so a lane walks one cell as ``wp.hash_grid_query(grid, probe, cell_width / 4)``, whose box
    # lies inside that cell: the lanes' cells together are exactly the whole query's.
    i = first[0] + c % counts[0]
    j = first[1] + (c // counts[0]) % counts[1]
    k = first[2] + c // (counts[0] * counts[1])
    half = wp.float32(0.5)
    return wp.vec3(
        (wp.float32(i) + half) * cell_width,
        (wp.float32(j) + half) * cell_width,
        (wp.float32(k) + half) * cell_width,
    )


# A hash-grid query's cells and their points read off the grid itself, for a walk that hands a
# query's candidates to several lanes in the one-thread walk's order (``wp.hash_grid_query_next``):
# the cells from ``lower`` to ``upper`` along ``axis``, as the first and their count (Warp's own
# ``hash_grid_cell_coord`` and ``hash_grid_query_end``, so ``hash_grid_box_axis``'s cells are those
# of ``wp.hash_grid_query(grid, center, radius)`` on any grid); a cell's ``[start, end)`` slots, x
# fastest as the query walks them, empty on an unbuilt grid as the query is; and the point a slot
# holds.
_HASH_GRID_SPAN_AXIS = """
const wp::HashGrid& grid = *(const wp::HashGrid*)grid_id;
const float inv = grid.cell_width_inv;
const int dim = axis == 0 ? grid.dim_x : (axis == 1 ? grid.dim_y : grid.dim_z);
const int first = wp::hash_grid_cell_coord(lower * inv);
const int last = wp::hash_grid_query_end(
    first, wp::hash_grid_cell_coord(upper * inv), dim);
return wp::vec2i(first, last - first + 1);
"""

_HASH_GRID_CELL_SLOTS = """
const wp::HashGrid& grid = *(const wp::HashGrid*)grid_id;
if (!grid.point_cells)
    return wp::vec2i(0, 0);
const int cell = wp::hash_grid_index(grid, x, y, z);
return wp::vec2i(grid.cell_starts[cell], grid.cell_ends[cell]);
"""

_HASH_GRID_SLOT_POINT = "return ((const wp::HashGrid*)grid_id)->point_ids[slot];"


@wp.func_native(_HASH_GRID_SPAN_AXIS)
def hash_grid_span_axis(
    grid_id: wp.uint64, lower: wp.float32, upper: wp.float32, axis: wp.int32
) -> wp.vec2i: ...


@wp.func
def hash_grid_box_axis(
    grid_id: wp.uint64, center: wp.vec3, radius: wp.float32, axis: wp.int32
) -> wp.vec2i:
    return hash_grid_span_axis(grid_id, center[axis] - radius, center[axis] + radius, axis)


@wp.func_native(_HASH_GRID_CELL_SLOTS)
def hash_grid_cell_slots(grid_id: wp.uint64, x: wp.int32, y: wp.int32, z: wp.int32) -> wp.vec2i: ...


@wp.func_native(_HASH_GRID_SLOT_POINT)
def hash_grid_slot_point(grid_id: wp.uint64, slot: wp.int32) -> wp.int32: ...


@wp.func
def hash_grid_box(
    grid_id: wp.uint64, center: wp.vec3, radius: wp.float32
) -> tuple[wp.vec3i, wp.vec3i]:
    # The first cell and the cell count along each axis of the box
    # ``wp.hash_grid_query(grid, center, radius)`` walks (``hash_grid_box_axis``).
    x = hash_grid_box_axis(grid_id, center, radius, 0)
    y = hash_grid_box_axis(grid_id, center, radius, 1)
    z = hash_grid_box_axis(grid_id, center, radius, 2)
    return wp.vec3i(x[0], y[0], z[0]), wp.vec3i(x[1], y[1], z[1])


@wp.func
def hash_grid_box_span(
    grid_id: wp.uint64, first: wp.vec3i, counts: wp.vec3i, c: wp.int32
) -> wp.vec2i:
    # The first slot and the slot count of the box's ``c``-th cell (x fastest, the query's order),
    # none past the box's last cell.
    if c >= counts[0] * counts[1] * counts[2]:
        return wp.vec2i(0, 0)
    slots = hash_grid_cell_slots(
        grid_id,
        first[0] + c % counts[0],
        first[1] + (c // counts[0]) % counts[1],
        first[2] + c // (counts[0] * counts[1]),
    )
    return wp.vec2i(slots[0], slots[1] - slots[0])


# A hash-grid query walked by a whole warp in the one-thread walk's order, for a walk whose every
# step is a dependent load (a cell's bounds, then its points, then what a point decides): the
# lanes take the box's cells ``wp.block_dim()`` at a time, each lane's ``hash_grid_box_span``, and
# ``warp_grid_chunk`` scans their sizes; the chunk's candidates are then taken ``wp.block_dim()``
# at a time, candidate ``t`` read by ``warp_grid_point``. Every lane of the warp calls both, with
# the same box; cuda device only.
@wp.func
def warp_grid_chunk(span: wp.vec2i) -> tuple[wp.int32, wp.int32]:
    # The slots of the chunk's cells up to the lane's own (an inclusive warp scan), and the chunk's
    # total.
    through = warp_inclusive_sum(span[1])
    return through, warp_broadcast(-1, through, wp.block_dim() - 1)


@wp.func
def warp_grid_point(
    grid_id: wp.uint64, span: wp.vec2i, through: wp.int32, total: wp.int32, t: wp.int32
) -> wp.int32:
    # The point at the chunk's candidate ``t`` (``warp_grid_chunk``), -1 past its last: the lane
    # whose cell holds it is the number of lanes whose scan is at most ``t``, by binary search.
    owner = wp.int32(0)
    step = wp.block_dim() // 2
    while step > 0:
        if warp_broadcast(-1, through, owner + step - 1) <= t:
            owner += step
        step = step // 2
    owner = wp.min(owner, wp.block_dim() - 1)
    start = warp_broadcast(-1, span[0], owner)
    before = warp_broadcast(-1, through - span[1], owner)
    if t >= total:
        return wp.int32(-1)
    return hash_grid_slot_point(grid_id, start + t - before)


@wp.func
def box_holds_near(lower: wp.vec3, upper: wp.vec3, reach_sq: wp.float32, p: wp.vec3) -> wp.bool:
    # Whether ``p`` lies within the squared distance ``reach_sq`` of the box ``lower`` .. ``upper``.
    gap = wp.max(wp.max(lower - p, p - upper), wp.vec3(0.0))
    return wp.length_sq(gap) <= reach_sq


# Points in the cells of a warp's box, as a multiple of the points it holds, past which
# ``shared_nearest_kernel`` does not walk them (``CROWDED_WALK``, a warp at a time): the reaches it
# would try next read the same cells.
CROWDED_GATHER = wp.int32(16)


@wp.func
def warp_gather_box(
    lane: wp.int32,
    grid_id: wp.uint64,
    points: wp.array[wp.vec3],
    first: wp.vec3i,
    counts: wp.vec3i,
    lower: wp.vec3,
    upper: wp.vec3,
    reach_sq: wp.float32,
    capacity: wp.int32,
    most_read: wp.int32,
    store: wp.Function,
) -> wp.int32:
    # Hand the points of the cells ``first`` .. ``first + counts`` whose squared distance to the box
    # ``lower`` .. ``upper`` is at most ``reach_sq`` to ``store(slot, point, position)``, a slot
    # each, for a warp that reads a neighbourhood once and tests it in shared memory. Returns how
    # many there are, or, once they pass ``capacity``, some count past it with only the slots below
    # ``capacity`` stored, or ``-1`` for cells of more than ``most_read`` points. Every
    # lane of a one-warp block calls it, and may read the store after it.
    # ``warp_ball_fill`` is the gather a buffer at a time, for a fold that keeps no point. The two
    # write the step out rather than share a ``@wp.func`` of it: with one, the kernels of
    # ``ball_pivoting`` that take a ``@wp.struct`` are compiled to read it at a wrong address (CUDA
    # error 700), though their own code does not change.
    cells = counts[0] * counts[1] * counts[2]
    held = wp.int32(0)
    base = wp.int32(0)
    read = wp.int32(0)
    while base < cells and held <= capacity:
        span = hash_grid_box_span(grid_id, first, counts, base + lane)
        through, total = warp_grid_chunk(span)
        read += total
        if read > most_read:
            held = -1
            break
        head = wp.int32(0)
        while head < total and held <= capacity:
            j = warp_grid_point(grid_id, span, through, total, head + lane)
            near = wp.bool(False)
            p = wp.vec3(0.0)
            if j >= 0:
                p = points[j]
                near = box_holds_near(lower, upper, reach_sq, p)
            lanes = warp_ballot(-1, wp.int32(near))
            slot = held + warp_lane_rank(lanes)
            if near and slot < capacity:
                store(slot, j, p)
            held += popcount32(wp.uint32(lanes))
            head += wp.block_dim()
        base += wp.block_dim()
    sync_block()
    return held


# The balls of a warp's queries, answered from one walk of the grid. A query's own walk reads the
# bounds of its 27 cells and then every point of them through the grid's index, dependent loads all,
# and its neighbours in the warp read nearly the same ones. So the 32 queries of a warp, neighbours
# in a search order, walk the cells around their common box once: the points within the radius of
# the box fill a small buffer in shared memory (``warp_ball_fill``), every lane tests every point
# of it in lockstep, and the buffer is filled again until the box is walked. Nothing is kept, so
# no neighbourhood is too large, and the points a query accepts are its own walk's exactly
# (``in_ball``), in its order too: the box is walked x fastest as each query's own cells are, so
# a ``float32`` sum is the walk's to the bit (unless the cells are so fine that the box wraps the
# grid). A warp whose queries lie far apart for their radius
# (``WARP_BALL_SPREAD``) takes the walks.
#
# A fold launches at ``WARP_BALL_BLOCK_DIM`` threads a block over whole warps, in a module of its
# own, and reads:
#
#     lane, asks, tid = warp_ball_item(wp.int32(wp.tid()), queries.shape[0], order)
#     box = warp_ball_box(grid_id, q, radius, asks)
#     if box.together:
#         base, head = wp.int32(0), wp.int32(0)
#         while base < box.cells:
#             held, base, head = warp_ball_fill(lane, grid_id, points, box, base, head)
#             for t in range(held):  # each point ``shared_ball_point(t)``
#                 ...
#             sync_block()
#     else:
#         ...the query's own walk
#
# CUDA self queries, the count's launch, a walk a query -> together, less the order (0.12 ms, 1.1
# on ``lucy``): ``lucy`` at 1.5 / 3 / 8 point spacings 11.9 -> 3.2, 17.2 -> 3.0 and 52 -> 6.9 ms,
# ``dragon`` 0.42 -> 0.18, 0.64 -> 0.17 and 1.96 -> 0.46, a 1 M uniform cube 1.46 -> 0.23, 7.9 ->
# 0.51 and 129 -> 3.7. In the cloud's own order it is par with the walks. Buffers of 128 and 256
# points were up to 1.2x slower, 512 up to 1.8x: fewer blocks fit an SM.
WARP_BALL_BLOCK_DIM = 32
WARP_BALL_POINTS = 64
# Largest side of a warp's box, in radii. At 5 ``lucy`` took 6.0 ms at 1.5 spacings against 3.2;
# at 12 one query to 64 points of the cube lost 0.14-0.3 ms to the walks, at 10 up to 0.2, at 6
# nothing.
WARP_BALL_SPREAD = wp.float32(10.0)


@wp.struct
class WarpBallBox:
    """The grid cells around a warp's queries (``warp_ball_box``)."""

    together: wp.bool
    lower: wp.vec3
    upper: wp.vec3
    reach_sq: wp.float32
    first: wp.vec3i
    counts: wp.vec3i
    cells: wp.int32


@wp.func_native(f"""
#if defined(__CUDA_ARCH__)
__shared__ float held[{WARP_BALL_POINTS} * 4];
if (op == 0) {{
    held[4 * at] = p[0];
    held[4 * at + 1] = p[1];
    held[4 * at + 2] = p[2];
    held[4 * at + 3] = __int_as_float(j);
    return wp::vec4();
}}
return wp::vec4(held[4 * at], held[4 * at + 1], held[4 * at + 2], held[4 * at + 3]);
#endif
return wp::vec4();
""")
def shared_ball_buffer(op: wp.int32, at: wp.int32, j: wp.int32, p: wp.vec3) -> wp.vec4: ...


@wp.func
def shared_ball_store(at: wp.int32, j: wp.int32, p: wp.vec3) -> None:
    shared_ball_buffer(0, at, j, p)


@wp.func
def shared_ball_point(at: wp.int32) -> tuple[wp.vec3, wp.int32]:
    # The position and the index of the buffer's point ``at``.
    point = shared_ball_buffer(1, at, 0, wp.vec3(0.0))
    return wp.vec3(point[0], point[1], point[2]), wp.cast(point[3], wp.int32)


# The address of a table beside the shared buffer, for what a fold needs of each of its points
# besides the position: ``wp.array(ptr=shared_ball_values(), shape=(WARP_BALL_POINTS,), dtype=T)``,
# ``T`` of 16 bytes at most. A lane a point fills it for all of them at once
# (``for at in range(lane, held, WARP_BALL_BLOCK_DIM)``, then a barrier); read from its array where
# a lane meets the point, each load holds the whole warp. CUDA only, one table a kernel. Whole
# calls on ``lucy`` at 2 / 4 spacings: normals 0.90 / 0.79x, angle defects 0.75 / 0.51x, Gaussian
# weights 0.95 / 0.90x; a single ``float32`` a point does not pay (``query_ball_sum_together``).
@wp.func_native(f"""
#if defined(__CUDA_ARCH__)
static __shared__ long long words[{WARP_BALL_POINTS} * 2];
return (unsigned long long)words;
#else
return 0;
#endif
""")
def shared_ball_values() -> wp.uint64: ...


@wp.func
def warp_ball_item(
    thread: wp.int32, m: wp.int32, order: wp.array[wp.int32]
) -> tuple[wp.int32, wp.bool, wp.int32]:
    # The thread's lane, whether it has a query of the ``m`` (the lanes past the last only help
    # gather) and which, the last one where it has none.
    asks = thread < m
    return thread % WARP_BALL_BLOCK_DIM, asks, ordered_item(order, wp.min(thread, m - 1))


@wp.func
def warp_ball_box(grid_id: wp.uint64, q: wp.vec3, radius: wp.float32, asks: wp.bool) -> WarpBallBox:
    # The cells within ``radius`` of the box of the warp's queries ``q``, over the lanes that ask.
    # ``together`` is false for a warp to be walked a query a lane (a box too wide, or not finite).
    box = WarpBallBox()
    box.lower = warp_min_vec3(q, asks)
    box.upper = -warp_min_vec3(-q, asks)
    side = wp.max(box.upper - box.lower)
    box.together = side >= 0.0 and side <= WARP_BALL_SPREAD * radius
    # A hair past the radius, so that no rounding drops a point at it.
    reach = radius * wp.float32(1.00001)
    box.reach_sq = reach * reach
    x = hash_grid_span_axis(grid_id, box.lower[0] - reach, box.upper[0] + reach, 0)
    y = hash_grid_span_axis(grid_id, box.lower[1] - reach, box.upper[1] + reach, 1)
    z = hash_grid_span_axis(grid_id, box.lower[2] - reach, box.upper[2] + reach, 2)
    box.first = wp.vec3i(x[0], y[0], z[0])
    box.counts = wp.vec3i(x[1], y[1], z[1])
    box.cells = x[1] * y[1] * z[1]
    return box


@wp.func
def warp_ball_fill(
    lane: wp.int32,
    grid_id: wp.uint64,
    points: wp.array[wp.vec3],
    box: WarpBallBox,
    first_cell: wp.int32,
    first_candidate: wp.int32,
) -> tuple[wp.int32, wp.int32, wp.int32]:
    # Fill the shared buffer with the next points of ``box``, from where the last fill stopped
    # (``0, 0`` at first), and return how many it holds and where this one did: the first cell of
    # its chunk, ``box.cells`` or more once all are read, and the next candidate in it. Every lane
    # calls it, and may read the buffer after it.
    base = wp.int32(first_cell)
    head = wp.int32(first_candidate)
    held = wp.int32(0)
    room = WARP_BALL_POINTS - wp.block_dim()
    while base < box.cells and held <= room:
        span = hash_grid_box_span(grid_id, box.first, box.counts, base + lane)
        through, total = warp_grid_chunk(span)
        while head < total and held <= room:
            j = warp_grid_point(grid_id, span, through, total, head + lane)
            near = wp.bool(False)
            p = wp.vec3(0.0)
            if j >= 0:
                p = points[j]
                near = box_holds_near(box.lower, box.upper, box.reach_sq, p)
            lanes = warp_ballot(-1, wp.int32(near))
            slot = held + warp_lane_rank(lanes)
            if near and slot < WARP_BALL_POINTS:
                shared_ball_store(slot, j, p)
            held += popcount32(wp.uint32(lanes))
            head += wp.block_dim()
        if head >= total:
            base += wp.block_dim()
            head = 0
    sync_block()
    return held, base, head


@wp.func
def ball_sub_box(
    center: wp.vec3, radius: wp.float32, per_axis: wp.int32, b: wp.int32
) -> tuple[wp.vec3, wp.vec3]:
    # Sub-box ``b`` (x fastest) of the ball's bounding cube cut ``per_axis`` times along each axis,
    # grown by a thousandth of its side so a point ``ball_sub_box_index`` assigns to it lies inside
    # it whatever the rounding. A BVH walk over a ball split this way gives each lane a sub-box:
    # Warp's BVH walks start at the root, so the split pays only while queries are few.
    side = wp.float32(2.0) * radius / wp.float32(per_axis)
    i = b % per_axis
    j = (b // per_axis) % per_axis
    k = b // (per_axis * per_axis)
    margin = side * wp.float32(1.0e-3)
    lower = center + wp.vec3(
        wp.float32(i) * side - radius - margin,
        wp.float32(j) * side - radius - margin,
        wp.float32(k) * side - radius - margin,
    )
    upper = lower + wp.vec3(side + wp.float32(2.0) * margin)
    return lower, upper


@wp.func
def ball_sub_box_index(
    center: wp.vec3, radius: wp.float32, per_axis: wp.int32, point: wp.vec3
) -> wp.int32:
    # The ``ball_sub_box`` that owns ``point``, clamped into the cube: a lane keeps a candidate only
    # when its own sub-box owns the candidate's representative point, so a candidate whose box
    # meets several sub-boxes is counted once.
    side = wp.float32(2.0) * radius / wp.float32(per_axis)
    offset = point - center + wp.vec3(radius)
    top = per_axis - 1
    i = wp.clamp(wp.int32(wp.floor(offset[0] / side)), 0, top)
    j = wp.clamp(wp.int32(wp.floor(offset[1] / side)), 0, top)
    k = wp.clamp(wp.int32(wp.floor(offset[2] / side)), 0, top)
    return i + per_axis * (j + per_axis * k)


@wp.func
def in_ball(offset: wp.vec3, radius: wp.float32) -> wp.bool:
    # The ball predicate every hash-grid ball walk applies to a candidate ``points[j] - q``: the
    # squared form, for the reasons ``ball_count_in_radius`` gives. The count, the collect and
    # ``kernels.interpolation.interpolate_from_points_in_ball`` all call it, since a count that
    # accepts what the collect rejects leaves the CSR it sized with unwritten slots.
    return wp.length_sq(offset) <= radius * radius


@wp.func
def ball_count_in_radius(
    points: wp.array[wp.vec3], accel: wp.int32, accel_id: wp.uint64, q: wp.vec3, radius: wp.float32
) -> wp.int32:
    # Points within Euclidean ``radius`` of ``q``, over either accelerator (see ACCEL_* above).
    #
    # The two query objects are deliberately *differently named*: a Warp variable's type is fixed by
    # its first assignment, so binding one ``query`` name to a hash-grid query in one branch and a
    # BVH query in the other does not compile. Do not "tidy" them into a single name. Warp 1.17's
    # ``wp.BvhQuery`` common type lifted this *between BVH kinds* -- a box query and a sphere query
    # can share one variable -- but a hash-grid query is still not a ``BvhQuery``.
    #
    # **The predicate is the squared one, on both branches, and that is a decision rather than a
    # style.** ``wp.bvh_query_sphere`` prunes on an exact sphere-AABB squared-distance test, and on
    # this BVH -- built by ``neighbors.bvh_from_points`` as ``wp.Bvh(points, points)``, so every
    # leaf bound is a degenerate point -- that test *is* the point-in-ball test. There is no narrow
    # phase left to write, and it beats the cube-plus-``wp.length`` form it replaced by more the
    # denser the neighbourhood, on both devices.
    #
    # The hash-grid branch is spelled ``wp.length_sq`` to *match* it. ``wp.length(d) <= radius`` and
    # ``wp.length_sq(d) <= radius * radius`` are not the same predicate in float32 -- ``sqrt`` and
    # ``radius * radius`` round independently -- and the sphere query agrees with the squared form
    # on every row and with the sqrt form on all but a handful, identically on CPU and CUDA. So
    # leaving the grid on ``wp.length`` would make ``backend="hashgrid"`` and ``backend="bvh"``
    # answer differently at the boundary, which is the one-predicate-one-spelling defect;
    # ``test_the_two_backends_agree`` is the gate.
    #
    # The two spellings are speed-flat as a *narrow* phase, which is why an earlier pass kept the
    # sqrt form; what changed is that the squared form is now what the tighter broad phase speaks.
    c = wp.int32(0)
    j = wp.int32(0)
    if accel == ACCEL_HASHGRID:
        query = wp.hash_grid_query(accel_id, q, radius)
        while wp.hash_grid_query_next(query, j):
            if in_ball(points[j] - q, radius):
                c = c + 1
    else:
        # No narrow phase: on degenerate point bounds the sphere-AABB test is the ball test, so
        # this is the bare walk ``bvh_walk_count`` also serves the box query with.
        c = bvh_walk_count(wp.bvh_query_sphere(accel_id, q, radius))
    return c


@wp.kernel
def query_ball_count(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    accel: wp.int32,
    accel_id: wp.uint64,
    radius: wp.float32,
    lanes: wp.int32,
    out_neighbor_counts: wp.array[wp.int32],
) -> None:
    tid = walk_item(wp.int32(wp.tid()), lanes)
    if tid < 0:
        return
    out_neighbor_counts[tid] = ball_count_in_radius(points, accel, accel_id, queries[tid], radius)


@wp.func
def ball_count_in_cells(
    points: wp.array[wp.vec3],
    grid_id: wp.uint64,
    q: wp.vec3,
    radius: wp.float32,
    cell_width: wp.float32,
    cell_width_inv: wp.float32,
    resolution: wp.int32,
    lane: wp.int32,
) -> wp.int32:
    # The hash-grid branch of ``ball_count_in_radius`` over one lane's share of the query's cells
    # (``ball_cell_box``, strided by ``wp.block_dim()``): the lanes' counts add up to the
    # one-thread count exactly. A block a query; ``wp.tile_sum`` of the lanes' counts is the count.
    first, counts = ball_cell_box(q, radius, cell_width_inv, resolution)
    c = wp.int32(0)
    for cell in range(lane, counts[0] * counts[1] * counts[2], wp.block_dim()):
        probe = ball_cell_probe(first, counts, cell, cell_width)
        j = wp.int32(0)
        query = wp.hash_grid_query(grid_id, probe, cell_width * wp.float32(0.25))
        while wp.hash_grid_query_next(query, j):
            if in_ball(points[j] - q, radius):
                c = c + 1
    return c


@wp.kernel(enable_backward=False, module="unique")
def query_ball_count_tiled(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    cell_width: wp.float32,
    cell_width_inv: wp.float32,
    resolution: wp.int32,
    out_neighbor_counts: wp.array[wp.int32],
) -> None:
    # ``query_ball_count`` over a hash grid a block a query, a lane a share of its cells, for few
    # queries (``_common.tiled_ball_walk``); the counts are the one-thread kernel's exactly. Its
    # own module, being launched at its own width (``TILED_BALL_WALK_BLOCK_DIM``).
    t, lane = wp.tid()
    c = ball_count_in_cells(
        points, grid_id, queries[t], radius, cell_width, cell_width_inv, resolution, lane
    )
    total = wp.tile_sum(wp.tile(c))
    if lane == 0:
        out_neighbor_counts[t] = total[0]


# ``query_ball_sum``'s per-neighbour term, a warp-uniform selector: a value per data point, or the
# neighbour's offset from the query along the query's direction.
BALL_TERM_VALUES = wp.int32(0)
BALL_TERM_OFFSET = wp.int32(1)


@wp.func
def ball_term(
    offset: wp.vec3, j: wp.int32, term: wp.int32, values: wp.array[wp.float32], direction: wp.vec3
) -> wp.float32:
    # Neighbour ``j``'s contribution to ``query_ball_sum`` (``BALL_TERM_*``), ``offset`` from the
    # query.
    if term == BALL_TERM_VALUES:
        return values[j]
    return wp.dot(offset, direction)


@wp.func
def ball_sum_in_radius(
    points: wp.array[wp.vec3],
    accel: wp.int32,
    accel_id: wp.uint64,
    q: wp.vec3,
    radius: wp.float32,
    term: wp.int32,
    values: wp.array[wp.float32],
    direction: wp.vec3,
) -> tuple[wp.float32, wp.int32]:
    # ``ball_count_in_radius``'s walk, summing ``ball_term`` over the neighbours it counts, so the
    # count is ``query_ball_count``'s exactly and no pair is stored. It differs from that walk only
    # in carrying the sum, which the BVH branch takes from the sphere walk itself (no narrow
    # phase, for the reasons written there).
    total = wp.float32(0.0)
    c = wp.int32(0)
    j = wp.int32(0)
    if accel == ACCEL_HASHGRID:
        query = wp.hash_grid_query(accel_id, q, radius)
        while wp.hash_grid_query_next(query, j):
            offset = points[j] - q
            if in_ball(offset, radius):
                total += ball_term(offset, j, term, values, direction)
                c = c + 1
    else:
        query_sphere = wp.bvh_query_sphere(accel_id, q, radius)
        while wp.bvh_query_next(query_sphere, j):
            total += ball_term(points[j] - q, j, term, values, direction)
            c = c + 1
    return total, c


@wp.func
def ball_term_direction(term: wp.int32, directions: wp.array[wp.vec3], tid: wp.int32) -> wp.vec3:
    # Query ``tid``'s direction, read only by the term that has one.
    direction = wp.vec3()
    if term == BALL_TERM_OFFSET:
        direction = directions[tid]
    return direction


@wp.kernel
def query_ball_sum(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    accel: wp.int32,
    accel_id: wp.uint64,
    radius: wp.float32,
    term: wp.int32,
    values: wp.array[wp.float32],
    directions: wp.array[wp.vec3],
    out_sums: wp.array[wp.float32],
    out_neighbor_counts: wp.array[wp.int32],
) -> None:
    # A thread a query adds in the walk's order, so a sum repeats bit for bit over one accelerator;
    # the two backends add in different orders.
    tid = wp.int32(wp.tid())
    total, c = ball_sum_in_radius(
        points,
        accel,
        accel_id,
        queries[tid],
        radius,
        term,
        values,
        ball_term_direction(term, directions, tid),
    )
    out_sums[tid] = total
    out_neighbor_counts[tid] = c


@wp.kernel(enable_backward=False, module="unique")
def query_ball_count_together(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    order: wp.array[wp.int32],
    out_neighbor_counts: wp.array[wp.int32],
) -> None:
    # ``query_ball_count`` over a hash grid, the balls of a warp's queries together
    # (``warp_ball_box``); the counts are the one-query walk's exactly.
    lane, asks, tid = warp_ball_item(wp.int32(wp.tid()), queries.shape[0], order)
    q = queries[tid]
    box = warp_ball_box(grid_id, q, radius, asks)
    c = wp.int32(0)
    if box.together:
        base = wp.int32(0)
        head = wp.int32(0)
        while base < box.cells:
            held, base, head = warp_ball_fill(lane, grid_id, points, box, base, head)
            for t in range(held):
                p, _ = shared_ball_point(t)
                c += wp.where(in_ball(p - q, radius), 1, 0)
            sync_block()
    elif asks:
        c = ball_count_in_radius(points, ACCEL_HASHGRID, grid_id, q, radius)
    if asks:
        out_neighbor_counts[tid] = c


@wp.kernel(enable_backward=False, module="unique")
def query_ball_sum_together(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    term: wp.int32,
    values: wp.array[wp.float32],
    directions: wp.array[wp.vec3],
    order: wp.array[wp.int32],
    out_sums: wp.array[wp.float32],
    out_neighbor_counts: wp.array[wp.int32],
) -> None:
    # ``query_ball_sum`` over a hash grid, the balls of a warp's queries together
    # (``warp_ball_box``): the same neighbours in the same order. Holding ``values`` beside the
    # points (``shared_ball_values``) was 0.93-0.98x a call on ``lucy`` and 1.17x on a 1 M uniform
    # cube, four bytes a neighbour being cheap to load where it is met: declined.
    lane, asks, tid = warp_ball_item(wp.int32(wp.tid()), queries.shape[0], order)
    q = queries[tid]
    direction = ball_term_direction(term, directions, tid)
    box = warp_ball_box(grid_id, q, radius, asks)
    total = wp.float32(0.0)
    c = wp.int32(0)
    if box.together:
        base = wp.int32(0)
        head = wp.int32(0)
        while base < box.cells:
            held, base, head = warp_ball_fill(lane, grid_id, points, box, base, head)
            for t in range(held):
                p, j = shared_ball_point(t)
                offset = p - q
                if in_ball(offset, radius):
                    total += ball_term(offset, j, term, values, direction)
                    c += 1
            sync_block()
    elif asks:
        total, c = ball_sum_in_radius(
            points, ACCEL_HASHGRID, grid_id, q, radius, term, values, direction
        )
    if asks:
        out_sums[tid] = total
        out_neighbor_counts[tid] = c


@wp.func
def ball_collect(
    points: wp.array[wp.vec3],
    accel: wp.int32,
    accel_id: wp.uint64,
    q: wp.vec3,
    radius: wp.float32,
    base: wp.int32,
    out_indices: wp.array[wp.int32],
    out_distances: wp.array[wp.float32],
) -> None:
    # Emit the same neighbours ``ball_count_in_radius`` counted, contiguously from ``base``, with
    # the distance the caller wants alongside. Traversal order fixes the within-query order, which
    # is why the wrapper's ``return_sorted`` is a separate segmented sort.
    #
    # Both branches must accept exactly what ``ball_count_in_radius`` counts or the offsets it
    # produced would not fit -- so the predicate is the squared one here too, for the reasons
    # written there. The BVH branch needs no acceptance test at all (the sphere query already made
    # it), and the hash-grid branch tests squared and takes the square root only for the candidates
    # it keeps, where the sqrt form paid for one on every candidate it walked.
    c = wp.int32(0)
    j = wp.int32(0)
    if accel == ACCEL_HASHGRID:
        query = wp.hash_grid_query(accel_id, q, radius)
        while wp.hash_grid_query_next(query, j):
            offset = points[j] - q
            if in_ball(offset, radius):
                out_indices[base + c] = j
                out_distances[base + c] = wp.length(offset)
                c = c + 1
    else:
        query_sphere = wp.bvh_query_sphere(accel_id, q, radius)
        while wp.bvh_query_next(query_sphere, j):
            out_indices[base + c] = j
            out_distances[base + c] = wp.length(points[j] - q)
            c = c + 1


@wp.kernel
def query_ball_neighbors(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    accel: wp.int32,
    accel_id: wp.uint64,
    radius: wp.float32,
    offsets: wp.array[wp.int32],
    lanes: wp.int32,
    out_indices: wp.array[wp.int32],
    out_distances: wp.array[wp.float32],
) -> None:
    tid = walk_item(wp.int32(wp.tid()), lanes)
    if tid < 0:
        return
    ball_collect(
        points, accel, accel_id, queries[tid], radius, offsets[tid], out_indices, out_distances
    )


@wp.kernel(enable_backward=False, module="unique")
def query_ball_neighbors_together(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    grid_id: wp.uint64,
    radius: wp.float32,
    offsets: wp.array[wp.int32],
    order: wp.array[wp.int32],
    out_indices: wp.array[wp.int32],
    out_distances: wp.array[wp.float32],
) -> None:
    # ``query_ball_neighbors`` over a hash grid, the balls of a warp's queries together
    # (``warp_ball_box``): the same rows.
    lane, asks, tid = warp_ball_item(wp.int32(wp.tid()), queries.shape[0], order)
    q = queries[tid]
    slot = wp.where(asks, offsets[tid], -1)
    box = warp_ball_box(grid_id, q, radius, asks)
    if box.together:
        base = wp.int32(0)
        head = wp.int32(0)
        while base < box.cells:
            held, base, head = warp_ball_fill(lane, grid_id, points, box, base, head)
            for owner in range(WARP_BALL_BLOCK_DIM):
                # The warp writes one query's row at a time: its lanes' stores then share a cache
                # line, where a lane writing its own row a neighbour a step takes one each.
                center = warp_broadcast_vec3(-1, q, owner)
                start = warp_broadcast(-1, slot, owner)
                if start < 0:
                    continue
                for t in range(lane, WARP_BALL_POINTS, WARP_BALL_BLOCK_DIM):
                    p, j = shared_ball_point(t)
                    offset = p - center
                    lanes = warp_ballot(-1, wp.int32(t < held and in_ball(offset, radius)))
                    if (lanes >> lane) & 1 != 0:
                        rank = start + warp_lane_rank(lanes)
                        out_indices[rank] = j
                        out_distances[rank] = wp.length(offset)
                    start += popcount32(wp.uint32(lanes))
                if lane == owner:
                    slot = start
            sync_block()
    elif asks:
        ball_collect(points, ACCEL_HASHGRID, grid_id, q, radius, slot, out_indices, out_distances)


@wp.func
def knn_sorted_insert(
    point_index: wp.int32,
    d: wp.float32,
    k: wp.int32,
    max_radius: wp.float32,
    out_indices_row: wp.array[wp.int32],
    out_distances_row: wp.array[wp.float32],
) -> None:
    # Insert ``(point_index, d)`` into the ascending k-nearest rows, dropping the current worst.
    #
    # **The NaN rejection is a memory-safety guard, not tidiness.** Every comparison against a NaN
    # is false, so a NaN ``d`` passes both admission tests below (``NaN > max_radius`` and
    # ``NaN >= inf`` are each false) and then steers ``binary_search_index`` -- which is
    # ``searchsorted(side="right")``, so its ``values[mid] > value`` probe never fires -- all the
    # way to ``left = n``. It returns ``n``, and ``array_shift_insert`` writes ``row[n]``: one
    # element past the caller's ``k``-wide row, i.e. into the next query's row, or past the whole
    # ``(m, k)`` allocation for the last query. Confirmed on both devices with a canary row that no
    # thread was launched over: it comes back holding the NaN and the offending point index.
    #
    # It is reachable from the public surface at ``k > 64`` (below that the register-row kernels
    # bound their own loops): a NaN query point makes ``wp.hash_grid_query`` clamp into the guard
    # region and enumerate cell 0 (``warp/native/hashgrid.h`` asserts on it only in debug mode),
    # and ``knn_linear_scan`` enumerates the whole cloud unconditionally, so *every* candidate then
    # arrives here with ``d`` NaN. A NaN in ``points`` reaches it the same way. On the CPU device
    # an out-of-bounds kernel write is host-heap corruption rather than a fault.
    #
    # Spelled ``wp.isnan`` rather than folding the test into the two comparisons below (``if not
    # (d <= max_radius): return``): the negated form generates the same code but reads as a typo,
    # and this is the one line here a future edit must not "simplify".
    if wp.isnan(d):
        return
    if d > max_radius:
        return
    if d >= out_distances_row[k - 1]:
        return
    if k == 1:
        out_indices_row[0] = point_index
        out_distances_row[0] = d
        return
    slot = kernel_array.binary_search_index(out_distances_row, d)
    kernel_array.array_shift_insert(out_distances_row, d, slot)
    kernel_array.array_shift_insert(out_indices_row, point_index, slot)


@wp.func
def knn_reset_row(
    k: wp.int32, out_indices_row: wp.array[wp.int32], out_distances_row: wp.array[wp.float32]
) -> None:
    # Every scan starts from an empty row. ``knn_sorted_insert`` does not deduplicate, so a
    # re-scan over a wider radius would otherwise insert each already-found point a second time.
    for i in range(k):
        out_indices_row[i] = wp.int32(-1)
        out_distances_row[i] = FLOAT32_INF_CONSTANT


@wp.func
def complete_radius(q: wp.vec3, min_bound: wp.vec3, max_bound: wp.vec3) -> wp.float32:
    # Smallest **ball** radius about ``q`` that contains the whole point bounding box, i.e. the
    # radius at which a scan is provably complete: the distance from ``q`` to the box's farthest
    # corner. Per-query, so it is tighter than a global diagonal, and unbounded for a query far
    # outside the box (which is what keeps that case exact).
    #
    # This is a *ball* radius and not the cube half-extent it used to be, because every enumeration
    # it bounds is now a ``wp.bvh_query_sphere`` or a ``wp.hash_grid_query``, both of which take a
    # Euclidean radius. The two differ by up to sqrt(3), and the cube form was the smaller of the
    # two -- so as a ball radius it did *not* cover the box, which would have made a
    # forced-complete final attempt incomplete. Every caller therefore gets a radius at least as
    # large as before: exact where it was exact, and no longer under-covering on the hash-grid path,
    # whose ``wp.hash_grid_query`` has always read this as a Euclidean radius.
    #
    # Grown by a few ulps: squared, as the ball queries test it, the rounded length can fall short
    # of the squared distance to that corner, and a point there (the only one of a one-point cloud)
    # was then found by no scan.
    reach = wp.max(q - min_bound, max_bound - q)  # per-component farthest face distance
    return wp.length(reach) * wp.float32(1.000001)


@wp.func
def knn_bvh_scan(
    points: wp.array[wp.vec3],
    bvh_id: wp.uint64,
    q: wp.vec3,
    k: wp.int32,
    max_radius: wp.float32,
    r: wp.float32,
    out_indices_row: wp.array[wp.int32],
    out_distances_row: wp.array[wp.float32],
) -> wp.float32:
    # Refill the row from the **ball** of radius ``r`` about ``q`` and return the k-th best distance
    # (``inf`` when fewer than ``k`` points were accepted). Acceptance stays ``d <= max_radius``;
    # ``r`` bounds only the enumeration.
    #
    # The enumeration used to be the cube ``[q +/- r]``, whose certificate rested on Chebyshev
    # distance never exceeding Euclidean. ``wp.bvh_query_sphere`` enumerates the ball itself, so the
    # certificate is now direct -- every point outside the ball is farther than ``r``, hence a
    # ``worst <= r`` row is exact -- over a strictly smaller candidate set: the cube holds
    # 6/pi ~ 1.91x the ball's volume, and it is that ratio the caller's speedup comes out of.
    knn_reset_row(k, out_indices_row, out_distances_row)
    query = wp.bvh_query_sphere(bvh_id, q, r)
    point_index = wp.int32(0)
    while wp.bvh_query_next(query, point_index):
        d = wp.length(points[point_index] - q)
        knn_sorted_insert(point_index, d, k, max_radius, out_indices_row, out_distances_row)
    return out_distances_row[k - 1]


@wp.func
def next_search_radius_from(
    worst: wp.float32, r: wp.float32, r_hard: wp.float32, base: wp.float32, growth: wp.float32
) -> wp.float32:
    # The iterative-deepening decision every exact search in this package makes after a scan at
    # radius ``r``, one definition because it is a *rule*, not arithmetic: the row is final when
    # everything outside the ball is farther than ``worst`` (certified) or when ``r`` already
    # reached ``r_hard`` (the scan was complete); otherwise deepen. ``-1`` says final -- a real
    # radius is never negative -- and each caller maps it onto its own ``break`` / ``return``.
    if worst <= r:
        return wp.float32(-1.0)
    if r >= r_hard:
        return wp.float32(-1.0)
    # Deepen. A full row (finite ``worst``) reaching past the ball certifies at exactly ``worst``,
    # so jump there; an unfilled row has no bound to jump to and grows geometrically instead --
    # its margin past ``base``, a distance no point is closer than (the nearest point's, for a
    # seeded search; ``0`` otherwise, where the margin is the radius itself), by ``growth``.
    if worst < FLOAT32_INF_CONSTANT:
        return wp.min(worst, r_hard)
    return wp.min(base + (r - base) * growth, r_hard)


@wp.func
def next_search_radius(worst: wp.float32, r: wp.float32, r_hard: wp.float32) -> wp.float32:
    # ``next_search_radius_from`` for a search grown from the query itself. ``0 + (r - 0) * 2`` is
    # ``r * 2`` to the bit, fused or not, so the unseeded searches deepen exactly as before.
    return next_search_radius_from(worst, r, r_hard, wp.float32(0.0), RADIUS_GROWTH)


@wp.func
def row_max_radius(
    max_radius: wp.float32, row_radii: wp.array[wp.float32], row: wp.int32
) -> wp.float32:
    # Query ``row``'s search radius: ``max_radius``, or the row's own entry of ``row_radii`` when
    # the caller gave one a row (an empty array otherwise), whichever is smaller.
    radius = max_radius
    if row_radii.shape[0] > 0:
        radius = wp.min(max_radius, row_radii[row])
    return radius


@wp.func
def search_radius_bounds(
    q: wp.vec3,
    min_bound: wp.vec3,
    max_bound: wp.vec3,
    max_radius: wp.float32,
    initial_radius: wp.float32,
) -> tuple[wp.float32, wp.float32]:
    # The iterative deepening's two starting radii about query ``q``: the hard cap ``r_hard`` --
    # the caller's ``max_radius`` or the radius at which a scan is provably complete, whichever is
    # smaller -- and the first attempt's radius, the caller's seed held under that cap. A search
    # with no caller cap passes ``FLOAT32_INF_CONSTANT``.
    r_hard = wp.min(max_radius, complete_radius(q, min_bound, max_bound))
    return r_hard, wp.min(initial_radius, r_hard)


@wp.func
def attempt_radius(attempt: wp.int32, r: wp.float32, r_hard: wp.float32) -> wp.float32:
    # The radius attempt ``attempt`` of a BVH deepening scans at: ``r``, except that the last of
    # ``MAX_SEARCH_ATTEMPTS`` is forced complete, exact whatever the growth did. The hash-grid
    # searches have no such attempt -- they fall back to the linear scan instead.
    return wp.where(attempt == MAX_SEARCH_ATTEMPTS - 1, r_hard, r)


@wp.kernel
def query_bvh_nearest_neighbors(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    bvh_id: wp.uint64,
    k: wp.int32,
    query_max_radius: wp.float32,
    row_radii: wp.array[wp.float32],
    initial_radius: wp.float32,
    min_bound: wp.vec3,
    max_bound: wp.vec3,
    finish: wp.int32,
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_indices: wp.array2d[wp.int32],
    out_distances: wp.array2d[wp.float32],
) -> None:
    # ``finish`` is the register-row twins' switch for finishing the rows a grid search deferred;
    # this global-row form serves only ``k`` above the largest bucket, where the grid never
    # defers, so it takes the argument and ignores it. Thread ``t`` answers row ``order[t]``
    # (``_common.search_order``; row ``t`` without one), as in every k-NN kernel here.
    item = walk_item(wp.int32(wp.tid()), lanes)
    if item < 0:
        return
    tid = ordered_item(order, item)
    max_radius = row_max_radius(query_max_radius, row_radii, tid)
    q = queries[tid]
    out_indices_row = out_indices[tid]
    out_distances_row = out_distances[tid]

    r_hard, r = search_radius_bounds(q, min_bound, max_bound, max_radius, initial_radius)
    # This kernel may hold more than one ``wp.bvh_query_*`` call site. ``warp/native/bvh.h`` gives
    # the plain query a block-shared stack on CUDA (``__shared__ int
    # stack[BVH_QUERY_STACK_SIZE * WP_TILE_BLOCK_DIM]``), but it is declared once per kernel, not
    # per call site: one call site and four both report SHARED:33792 and LOCAL:0 at block_dim=256
    # on Warp 1.20, and four compile and run. The single call site here is just what the loop
    # needs, not a constraint -- so a future edit needing a second one may add it.
    for attempt in range(MAX_SEARCH_ATTEMPTS):
        r = attempt_radius(attempt, r, r_hard)
        worst = knn_bvh_scan(
            points, bvh_id, q, k, max_radius, r, out_indices_row, out_distances_row
        )
        r = next_search_radius(worst, r, r_hard)
        if r < 0.0:
            break  # certified exact, or the scan was already complete


# The nearest point to ``q`` in a ``wp.Bvh`` whose item ``i`` is the point ``points[i]``: Warp's
# own closest-point descent (``mesh_query_point_no_sign`` in ``native/mesh.h``, Warp 1.20) with the
# triangle test replaced by a point test, nearer child popped first and a subtree pruned once its
# box is no closer than the best point so far. Returns ``-1`` when no point lies within
# ``max_dist``. It reads the tree through Warp's private ``BVH`` layout, like
# ``kernels/proximity.py``'s node helpers (re-probe at every Warp upgrade), and tests the points
# themselves rather than the tree's item bounds, so a tree built over padded boxes still answers
# exactly. The stack is Warp's ``BVH_QUERY_STACK_SIZE``, as in the mesh query: no Warp builder
# puts an internal node below depth 31, and a pop pushes at most two children. The point ``skip``
# is never accepted: a self-query passes its own index and needs no second slot to step past
# itself, where a duplicate of it (another index, distance zero) is accepted like any point.
_BVH_NEAREST_POINT = """
const wp::BVH& bvh = *(const wp::BVH*)bvh_id;
int stack[BVH_QUERY_STACK_SIZE];
stack[0] = *bvh.root;
int count = 1;
float best_sq = max_dist * max_dist;
int best = -1;
while (count) {
    const int node = stack[--count];
    const wp::BVHPackedNodeHalf lower = wp::bvh_load_node(bvh.node_lowers, node);
    const wp::BVHPackedNodeHalf upper = wp::bvh_load_node(bvh.node_uppers, node);
    const wp::vec3 node_lower(lower.x, lower.y, lower.z);
    const wp::vec3 node_upper(upper.x, upper.y, upper.z);
    if (wp::distance_to_aabb_sq(q, node_lower, node_upper) > best_sq)
        continue;
    const int left = lower.i;
    const int right = upper.i;
    if (lower.b) {
        for (int slot = left; slot < right; slot++) {
            const int item = wp::bvh_load_int(bvh.primitive_indices, slot);
            const wp::vec3 p = *wp::data_at_byte_offset(points, wp::byte_offset(points, item));
            const float d = wp::length_sq(p - q);
            if (d < best_sq && item != skip) {
                best_sq = d;
                best = item;
            }
        }
    } else {
        const wp::BVHPackedNodeHalf left_lower = wp::bvh_load_node(bvh.node_lowers, left);
        const wp::BVHPackedNodeHalf left_upper = wp::bvh_load_node(bvh.node_uppers, left);
        const wp::BVHPackedNodeHalf right_lower = wp::bvh_load_node(bvh.node_lowers, right);
        const wp::BVHPackedNodeHalf right_upper = wp::bvh_load_node(bvh.node_uppers, right);
        const float left_sq = wp::distance_to_aabb_sq(
            q, wp::vec3(left_lower.x, left_lower.y, left_lower.z),
            wp::vec3(left_upper.x, left_upper.y, left_upper.z));
        const float right_sq = wp::distance_to_aabb_sq(
            q, wp::vec3(right_lower.x, right_lower.y, right_lower.z),
            wp::vec3(right_upper.x, right_upper.y, right_upper.z));
        // the farther child goes on the stack first, so the nearer one is searched next
        const bool left_nearer = left_sq < right_sq;
        const float far_sq = left_nearer ? right_sq : left_sq;
        const float near_sq = left_nearer ? left_sq : right_sq;
        if (far_sq < best_sq)
            stack[count++] = left_nearer ? right : left;
        if (near_sq < best_sq)
            stack[count++] = left_nearer ? left : right;
    }
}
return best;
"""


@wp.func_native(_BVH_NEAREST_POINT)
def bvh_nearest_index(
    bvh_id: wp.uint64, points: wp.array[wp.vec3], q: wp.vec3, skip: wp.int32, max_dist: wp.float32
) -> wp.int32: ...


@wp.func
def descent_limit(max_radius: wp.float32) -> wp.float32:
    # A descent keeps a point only below its limit, and a limit under ~1e-19 squares to zero: it
    # looks a hair past ``max_radius``, whose inclusive test is ``point_within``'s.
    return wp.float32(1.000001) * max_radius + wp.float32(1.0e-18)


@wp.func
def point_within(
    points: wp.array[wp.vec3], nearest: wp.int32, q: wp.vec3, max_radius: wp.float32
) -> tuple[wp.int32, wp.float32]:
    # A descent's answer and its distance, ``(-1, inf)`` where it is none or out of range. The
    # distance is recomputed with the ball searches' own ``wp.length``, so a row answers the same
    # whichever search decided it.
    index = wp.int32(-1)
    distance = wp.float32(FLOAT32_INF_CONSTANT)
    if nearest >= 0:
        d = wp.length(points[nearest] - q)
        if d <= max_radius:
            index = nearest
            distance = d
    return index, distance


@wp.func
def bvh_nearest_point(
    bvh_id: wp.uint64, points: wp.array[wp.vec3], q: wp.vec3, max_radius: wp.float32
) -> tuple[wp.int32, wp.float32]:
    # The nearest point to ``q`` within ``max_radius`` by ``bvh_nearest_index``'s descent over the
    # point tree ``bvh_id``: ``(-1, inf)`` when none is in range. Its cost follows the tree's depth
    # rather than the distance to the answer, which is what neither the grid's cell walk nor the
    # BVH's radius deepening does.
    nearest = bvh_nearest_index(bvh_id, points, q, -1, descent_limit(max_radius))
    return point_within(points, nearest, q, max_radius)


@wp.func
def nearest_point(
    bvh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    points: wp.array[wp.vec3],
    q: wp.vec3,
    skip: wp.int32,
    max_radius: wp.float32,
) -> tuple[wp.int32, wp.float32]:
    # ``bvh_nearest_point`` over whichever tree ``_common.searched_cloud`` holds, passing over the
    # point ``skip`` (``-1`` for none): ``tree`` on CUDA, Warp's where it is ``None``. The lanes of
    # a warp share their walks of ``tree``, so every one calls this, those with no query for
    # ``no_point``.
    nearest = wp.int32(-1)
    if tree:
        nearest = nearest_in_point_tree(tree, q, skip, descent_limit(max_radius))
    elif wp.isfinite(q):
        nearest = bvh_nearest_index(bvh_id, points, q, skip, descent_limit(max_radius))
    return point_within(points, nearest, q, max_radius)


@wp.kernel
def nearest_other_distances(
    bvh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    points: wp.array[wp.vec3],
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_distances: wp.array[wp.float32],
) -> None:
    # ``neighbors.nearest_neighbor_distance``: each point's distance to its nearest other point,
    # ``inf`` in a one-point cloud: a ``k = 2`` self-query's second column in one unbounded descent.
    q, i = query_point(points, order, walk_item(wp.int32(wp.tid()), lanes))
    _index, distance = nearest_point(bvh_id, tree, points, q, i, wp.float32(FLOAT32_INF_CONSTANT))
    if i >= 0:
        out_distances[i] = distance


# ---------------------------------------------------------------------------------------------
# Register-row k-NN kernel factories.
#
# ``query_bvh_nearest_neighbors`` above keeps its candidate row in the *output* arrays, so every
# accepted candidate pays a binary search plus two shift passes over global memory and the row is
# re-zeroed on every deepening attempt: at a wide ``k`` the row, not the geometry, is the call.
# Holding it in a ``wp.types.vector(length=K)`` puts it in registers, which is why these kernels
# exist and why ``K`` must be a compile-time constant. A ``wp.zeros(shape=K)`` stack array is a
# **2x loss** instead, because nothing promotes it to registers.
#
# Everything the row touches **once per query or per attempt** is factored into the generated
# ``@wp.func`` set below. The **per-candidate insert alone stays inline**, three times, and the
# split is measured: passing the row to a ``wp.ref`` helper is a large loss on **CPU** at the wide
# buckets, passing it by value a far larger loss on **CUDA**, and the once-per-attempt helpers are
# flat on both. Do not "finish" this dedup by moving the insert too.
#
# The contract the copies must hold is the *distance* row, not the tie-break. ``placed`` is **not**
# load-bearing: without it the carry skips a slot holding an equal distance and displaces further
# down, which permutes *which* of several equidistant points fills a slot and leaves every distance
# bit-identical — and ``query_nearest``'s docstring declares a tied neighbour's identity
# unspecified.
#
# So the guard on an edit here is a *tied* fixture, not a second implementation to diff against:
# ``tests/test_neighbors.py::test_query_nearest_ties`` runs every ``KNN_ROW_BUCKETS`` size against
# ``scipy.spatial.KDTree`` on an integer lattice, where a query has dozens of exactly tied
# neighbours. Verified live: shortening the shift chain by one slot fails every case.
# ---------------------------------------------------------------------------------------------


class _RowHelpers(NamedTuple):
    """One bucket's register-row vector types and the ``@wp.func``s that operate on a whole row."""

    distances: type
    indices: type
    reset: wp.Function
    kth: wp.Function
    write: wp.Function


def _row_helpers(row_size: int) -> _RowHelpers:
    """Generate the ``K = row_size`` row helper set; ``K`` must be a compile-time constant."""
    vec_distances = wp.types.vector(length=row_size, dtype=wp.float32)
    vec_indices = wp.types.vector(length=row_size, dtype=wp.int32)

    def _reset(row_distances: wp.ref[vec_distances], row_indices: wp.ref[vec_indices]) -> None:
        # Every scan starts from an empty row: the insert does not deduplicate, so a re-scan over a
        # wider radius would otherwise insert each already-found point a second time.
        for slot in range(row_size):
            row_indices[slot] = wp.int32(-1)
            row_distances[slot] = FLOAT32_INF_CONSTANT

    def _kth(row_distances: wp.ref[vec_distances], k: wp.int32) -> wp.float32:
        # The k-th distance certifies the scan (``inf`` while the row is unfilled). Read through an
        # unrolled compare rather than ``row_distances[k - 1]``: ``k`` is a runtime value and a
        # runtime index into a vector spills it to local memory.
        worst = FLOAT32_INF_CONSTANT
        for slot in range(row_size):
            if slot == k - 1:
                worst = row_distances[slot]
        return worst

    def _write(
        row_distances: wp.ref[vec_distances],
        row_indices: wp.ref[vec_indices],
        tid: wp.int32,
        k: wp.int32,
        out_indices: wp.array2d[wp.int32],
        out_distances: wp.array2d[wp.float32],
    ) -> None:
        # Only the first ``k`` slots are the caller's answer; the bucket's tail is padding.
        for slot in range(row_size):
            if slot < k:
                out_indices[tid, slot] = row_indices[slot]
                out_distances[tid, slot] = row_distances[slot]

    return _RowHelpers(
        vec_distances,
        vec_indices,
        wp.func(_reset, name=f"knn_row_reset{row_size}"),
        wp.func(_kth, name=f"knn_row_kth{row_size}"),
        wp.func(_write, name=f"knn_row_write{row_size}"),
    )


# One set per bucket: ``wp.ref`` needs a concrete dtype, so the helpers cannot be generic in ``K``.
_ROW_HELPERS = {row_size: _row_helpers(row_size) for row_size in KNN_ROW_BUCKETS}


def _row_kernel(kernel: Callable[..., None], row_size: int, name: str) -> wp.Kernel:
    """``wp.kernel`` of a ``K = row_size`` row kernel, in its own module when launched narrower."""
    # ``enable_backward=False`` is mandatory, not a choice: the row helpers take ``wp.ref``
    # parameters and a ``wp.ref`` helper has no adjoint, so the module fails to compile without it.
    # A launch's block width is a compile-time parameter of its module, so a kernel launched at
    # ``KNN_NARROW_ROW_BLOCK_DIM`` lives in one of its own.
    if row_size in KNN_NARROW_ROW_BUCKETS:
        return wp.kernel(kernel, name=name, enable_backward=False, module="unique")
    return wp.kernel(kernel, name=name, enable_backward=False)


def nearest_row_block_dim(k: int, device: wp.Device | None) -> int:
    """Block width of a register-row k-NN launch at ``k`` (``KNN_NARROW_ROW_BUCKETS``)."""
    row_size = next((size for size in KNN_ROW_BUCKETS if k <= size), 0)
    if device is not None and device.is_cuda and row_size in KNN_NARROW_ROW_BUCKETS:
        return KNN_NARROW_ROW_BLOCK_DIM
    return 256


def _bvh_nearest_row_kernel(row_size: int, name: str, deferred: bool, per_row: bool = True):
    """
    ``K = row_size`` register-row variant of ``query_bvh_nearest_neighbors``.

    ``per_row`` builds the variant that reads a per-row radius (``row_max_radius``); without it the
    radius stays the launch's parameter, as the walk's inner test reads it: a radius computed into
    a register for that test cost the 500 000-query ``k = 8`` walk 1.11x.

    ``deferred`` builds the variant that finishes a grid search's deferred rows (see ``finish``
    below). It is a separate kernel rather than a runtime branch because the closest-point query it
    carries spills the plain search: as one kernel, the ``K = 8`` bucket went from 56 registers and
    no local memory to 64 and 128 bytes (``wp.get_cuda_kernel_properties``).
    """
    vec_distances, vec_indices, row_reset, row_kth, row_write = _ROW_HELPERS[row_size]
    attempts = int(SEED_ATTEMPTS if deferred else MAX_SEARCH_ATTEMPTS)

    def _kernel(
        points: wp.array[wp.vec3],
        queries: wp.array[wp.vec3],
        tree_id: wp.uint64,
        k: wp.int32,
        query_max_radius: wp.float32,
        row_radii: wp.array[wp.float32],
        initial_radius: wp.float32,
        min_bound: wp.vec3,
        max_bound: wp.vec3,
        finish: wp.int32,
        order: wp.array[wp.int32],
        lanes: wp.int32,
        out_indices: wp.array2d[wp.int32],
        out_distances: wp.array2d[wp.float32],
    ) -> None:
        # The plain kernel answers every row from scratch over the BVH ``tree_id`` and ignores
        # ``finish``. The ``deferred`` one answers only the grid's rows carrying the marker
        # ``finish``, seeded as ``DEFERRED_ROW`` describes; for ``DEFERRED_FAR_ROW`` rows the
        # seed is the nearest-point descent over the same tree. Thread ``t`` answers row
        # ``order[t]`` (``_common.search_order``; row ``t`` without one).
        item = walk_item(wp.int32(wp.tid()), lanes)
        if item < 0:
            return
        tid = ordered_item(order, item)
        if wp.static(per_row):
            max_radius = row_max_radius(query_max_radius, row_radii, tid)
        else:
            max_radius = query_max_radius
        if wp.static(deferred):
            if out_indices[tid, 0] != finish:
                return  # the grid already certified this row
        q = queries[tid]
        row_indices = vec_indices()
        row_distances = vec_distances()

        r_hard, r = search_radius_bounds(q, min_bound, max_bound, max_radius, initial_radius)
        bvh_id = tree_id
        base = wp.float32(0.0)  # no point is closer than this; the ball grows its margin past it
        if wp.static(deferred):
            if finish == DEFERRED_ROW:
                base = out_distances[tid, 0]  # the walk radius
                r = wp.min(out_distances[tid, 1], r_hard)  # and the start the grid chose
            else:
                _nearest_index, base = bvh_nearest_point(bvh_id, points, q, r_hard)
                # An empty ``max_radius`` ball leaves ``base`` at ``inf``: one complete attempt at
                # ``r_hard`` then fills nothing and the row stays unfilled, which is its answer.
                r = wp.min(base + SEED_MARGIN * initial_radius, r_hard)
        # The ball enumeration and its certificate are ``knn_bvh_scan``'s, which this factory
        # cannot call because the row lives in registers rather than in the output arrays; the
        # traversal is the only part duplicated, and the reason it is duplicated is the row type.
        #
        # **The sphere query is a win at most buckets and a small loss at one, and which one moves
        # with the cloud** -- eight of ten measured cells win, every one byte-identical in the
        # index rows. The loss is *not* any of the three things it looks like, each checked: the
        # deepening sequence is unchanged (the certificate compares the k-th *distance*, which no
        # enumeration shape can move), the ball ``complete_radius`` is not implicated, and nothing
        # spills (``local_memory_size`` 0 at every bucket, and *fewer* registers for the sphere form
        # at five of six). What is left is the per-node arithmetic: the exact sphere-AABB test costs
        # more per node than a slab test, and at the bucket where row-insertion traffic and
        # traversal cost balance, the ~1.91x candidate saving stops covering it.
        for attempt in range(wp.static(attempts)):
            if wp.static(deferred):
                r = wp.where(attempt == SEED_ATTEMPTS - 1, r_hard, r)
            else:
                r = attempt_radius(attempt, r, r_hard)
            row_reset(row_distances, row_indices)
            query = wp.bvh_query_sphere(bvh_id, q, r)
            point_index = wp.int32(0)
            while wp.bvh_query_next(query, point_index):
                d = wp.length(points[point_index] - q)
                if d <= max_radius and d < row_distances[row_size - 1]:
                    carry_distance = d
                    carry_index = point_index
                    placed = wp.int32(0)
                    for slot in range(row_size):
                        if placed == 1 or carry_distance < row_distances[slot]:
                            placed = 1
                            held_distance = row_distances[slot]
                            held_index = row_indices[slot]
                            row_distances[slot] = carry_distance
                            row_indices[slot] = carry_index
                            carry_distance = held_distance
                            carry_index = held_index
            worst = row_kth(row_distances, k)
            if wp.static(deferred):
                r = next_search_radius_from(worst, r, r_hard, base, SEED_GROWTH)
            else:
                r = next_search_radius(worst, r, r_hard)
            if r < 0.0:
                break  # certified exact, or the scan was already complete

        row_write(row_distances, row_indices, tid, k, out_indices, out_distances)

    return _row_kernel(_kernel, row_size, name)


_BVH_NEAREST_ROW_KERNELS = {
    row_size: _bvh_nearest_row_kernel(
        row_size, f"query_bvh_nearest_neighbors_row{row_size}", deferred=False, per_row=False
    )
    for row_size in KNN_ROW_BUCKETS
}
_BVH_NEAREST_PER_ROW_KERNELS = {
    row_size: _bvh_nearest_row_kernel(
        row_size, f"query_bvh_nearest_neighbors_per_row{row_size}", deferred=False
    )
    for row_size in KNN_ROW_BUCKETS
}
_BVH_DEFERRED_ROW_KERNELS = {
    row_size: _bvh_nearest_row_kernel(
        row_size, f"finish_deferred_nearest_neighbors_row{row_size}", deferred=True
    )
    for row_size in KNN_ROW_BUCKETS
}


def bvh_nearest_kernel(k: int, per_row: bool = False) -> wp.Kernel:
    """
    Register-row BVH k-NN kernel for the smallest bucket fitting ``k``, else global-row.

    ``per_row`` picks the row variant that reads a per-row radius (``_bvh_nearest_row_kernel``).
    """
    table = _BVH_NEAREST_PER_ROW_KERNELS if per_row else _BVH_NEAREST_ROW_KERNELS
    for row_size in KNN_ROW_BUCKETS:
        if k <= row_size:
            return table[row_size]
    return query_bvh_nearest_neighbors


def bvh_deferred_kernel(k: int) -> wp.Kernel:
    """Register-row kernel finishing a grid search's deferred rows; ``k`` within the buckets."""
    return next(_BVH_DEFERRED_ROW_KERNELS[size] for size in KNN_ROW_BUCKETS if k <= size)


@wp.func
def knn_hashgrid_scan(
    points: wp.array[wp.vec3],
    grid_id: wp.uint64,
    q: wp.vec3,
    k: wp.int32,
    max_radius: wp.float32,
    r: wp.float32,
    out_indices_row: wp.array[wp.int32],
    out_distances_row: wp.array[wp.float32],
) -> wp.float32:
    # Hash-grid twin of ``knn_bvh_scan``; ``wp.hash_grid_query`` enumerates every cell overlapping
    # ``[q +/- r]``, so the same "k-th distance <= r certifies" argument applies.
    #
    # The two are NOT merged behind the ``ACCEL_*`` selector the ball queries use, and the reason
    # is the one that separates the two cases: there the two accelerators
    # ran the *same* algorithm and only the enumeration differed, so a warp-uniform int made them
    # one kernel. Here the enclosing searches have genuinely diverged -- the grid path takes a
    # ``widest`` bound and falls back to ``knn_linear_scan`` once the radius outgrows the cell
    # width (a cell walk is cubic in the radius, so past that it costs more than touching every
    # point), while the BVH path forces a final complete attempt instead. A merged kernel would
    # carry a parameter that is ignored on one path and a fallback branch that belongs to the
    # other. What the two genuinely share is already shared: ``knn_reset_row``,
    # ``knn_sorted_insert``, ``complete_radius`` and ``next_search_radius``; what is left is three
    # lines of traversal each, plus each one's own certification policy.
    knn_reset_row(k, out_indices_row, out_distances_row)
    query = wp.hash_grid_query(grid_id, q, r)
    point_index = wp.int32(-1)
    while wp.hash_grid_query_next(query, point_index):
        d = wp.length(points[point_index] - q)
        knn_sorted_insert(point_index, d, k, max_radius, out_indices_row, out_distances_row)
    return out_distances_row[k - 1]


@wp.func
def knn_linear_scan(
    points: wp.array[wp.vec3],
    q: wp.vec3,
    k: wp.int32,
    max_radius: wp.float32,
    out_indices_row: wp.array[wp.int32],
    out_distances_row: wp.array[wp.float32],
) -> None:
    # Exact fallback for the grid path once the radius outgrows the cell width. This is the same
    # per-row cost the diagonal-radius query used to pay for *every* row, so it is never a
    # regression against the previous behaviour.
    knn_reset_row(k, out_indices_row, out_distances_row)
    for point_index in range(points.shape[0]):
        d = wp.length(points[point_index] - q)
        knn_sorted_insert(point_index, d, k, max_radius, out_indices_row, out_distances_row)


@wp.kernel
def query_hashgrid_nearest_neighbors(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    grid_id: wp.uint64,
    k: wp.int32,
    query_max_radius: wp.float32,
    row_radii: wp.array[wp.float32],
    initial_radius: wp.float32,
    widest: wp.float32,
    min_bound: wp.vec3,
    max_bound: wp.vec3,
    defer: wp.int32,
    start_mode: wp.int32,
    start_histogram: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_deferred: wp.array[wp.int32],
    out_indices: wp.array2d[wp.int32],
    out_distances: wp.array2d[wp.float32],
) -> None:
    # ``defer`` and ``start_mode`` are the register-row twin's switches (see there); this
    # global-row form serves only ``k`` above the largest bucket, where no caller defers or samples
    # a start radius, so it takes the arguments and ignores them. It launches ``lanes`` threads a
    # query, the first doing the work: a few long walks then do not share a warp, where they
    # would run one after the other.
    item = walk_item(wp.int32(wp.tid()), lanes)
    if item < 0:
        return
    tid = ordered_item(order, item)  # row ``order[item]`` (``_common.search_order``)
    max_radius = row_max_radius(query_max_radius, row_radii, tid)
    q = queries[tid]
    out_indices_row = out_indices[tid]
    out_distances_row = out_distances[tid]

    r_hard, r = search_radius_bounds(q, min_bound, max_bound, max_radius, initial_radius)
    for _attempt in range(MAX_SEARCH_ATTEMPTS):
        if not r <= widest:
            # Past ``widest`` a cell walk costs more than touching every point (and a NaN query
            # lands here too, which is what bounds this loop). Finish exactly instead.
            break
        worst = knn_hashgrid_scan(
            points, grid_id, q, k, max_radius, r, out_indices_row, out_distances_row
        )
        r = next_search_radius(worst, r, r_hard)
        if r < 0.0:
            return  # certified exact, or the scan was already complete
    knn_linear_scan(points, q, k, max_radius, out_indices_row, out_distances_row)


def _hashgrid_nearest_row_kernel(row_size: int, name: str):
    """``K = row_size`` register-row variant of ``query_hashgrid_nearest_neighbors``."""
    vec_distances, vec_indices, row_reset, row_kth, row_write = _ROW_HELPERS[row_size]

    def _kernel(
        points: wp.array[wp.vec3],
        queries: wp.array[wp.vec3],
        grid_id: wp.uint64,
        k: wp.int32,
        query_max_radius: wp.float32,
        row_radii: wp.array[wp.float32],
        initial_radius: wp.float32,
        widest: wp.float32,
        min_bound: wp.vec3,
        max_bound: wp.vec3,
        defer: wp.int32,
        start_mode: wp.int32,
        start_histogram: wp.array[wp.int32],
        order: wp.array[wp.int32],
        lanes: wp.int32,
        out_deferred: wp.array[wp.int32],
        out_indices: wp.array2d[wp.int32],
        out_distances: wp.array2d[wp.float32],
    ) -> None:
        # Thread ``t`` answers row ``order[t]`` (``_common.search_order``; row ``t`` without
        # one): scattered queries in a warp walk cells far apart.
        item = walk_item(wp.int32(wp.tid()), lanes)
        if item < 0:
            return
        tid = ordered_item(order, item)
        max_radius = row_max_radius(query_max_radius, row_radii, tid)
        q = queries[tid]
        row_indices = vec_indices()
        row_distances = vec_distances()

        # The walk starts at the initial radius (``START_OFF``) or at the fraction of it
        # ``knn_start_sample`` measured (``START_SCALED``); the ``k = 1`` bucket compiles
        # without it.
        start = initial_radius
        if wp.static(row_size > 1):
            if start_mode == START_SCALED:
                start = (
                    wp.min(sampled_start_scale(start_histogram), wp.float32(1.0)) * initial_radius
                )
        r_hard, r = search_radius_bounds(q, min_bound, max_bound, max_radius, start)
        certified = wp.int32(0)
        nearest = FLOAT32_INF_CONSTANT  # the last cell walk's nearest distance
        walked = wp.float32(0.0)  # the last cell walk's radius
        walk_worst = FLOAT32_INF_CONSTANT  # and its k-th distance
        budget = wp.where(defer == DEFER_EARLY, CROWDED_WALK, wp.int32(2147483647))
        for attempt in range(MAX_SEARCH_ATTEMPTS):
            if not r <= widest:
                # Past ``widest`` a cell walk costs more than touching every point (and a NaN
                # query lands here too, which is what bounds this loop). Finish exactly instead.
                break
            if defer == DEFER_EARLY and attempt >= EARLY_AFTER_WALKS:
                break
            # Above ``k = 1`` only (see ``FAR_AFTER_EMPTY_WALKS``); the ``k = 1`` bucket compiles
            # without it, and without the ``DEFERRED_ROW`` branch below that only ``k > 1`` takes.
            if wp.static(row_size > 1):
                if (
                    defer != 0
                    and attempt >= FAR_AFTER_EMPTY_WALKS
                    and nearest == FLOAT32_INF_CONSTANT
                ):
                    break  # far from the cloud: hand it over before the widest walks
            row_reset(row_distances, row_indices)
            walked = r
            query = wp.hash_grid_query(grid_id, q, r)
            point_index = wp.int32(-1)
            while budget > 0 and wp.hash_grid_query_next(query, point_index):
                budget -= 1
                d = wp.length(points[point_index] - q)
                if d <= max_radius and d < row_distances[row_size - 1]:
                    carry_distance = d
                    carry_index = point_index
                    placed = wp.int32(0)
                    for slot in range(row_size):
                        if placed == 1 or carry_distance < row_distances[slot]:
                            placed = 1
                            held_distance = row_distances[slot]
                            held_index = row_indices[slot]
                            row_distances[slot] = carry_distance
                            row_indices[slot] = carry_index
                            carry_distance = held_distance
                            carry_index = held_index
            nearest = row_distances[0]
            if budget <= 0:
                break
            worst = row_kth(row_distances, k)
            walk_worst = worst
            r = next_search_radius(worst, r, r_hard)
            if r < 0.0:
                certified = 1  # certified exact, or the scan was already complete
                break

        if certified == 0 and defer != 0:
            # Hand the row to a tree instead of scanning, marked by what the walk learned and
            # seeded with it (see ``DEFERRED_ROW``), and counted per marker so the caller builds
            # only the trees it needs. A walk of radius ``walked`` sees every point within it.
            row_reset(row_distances, row_indices)
            row_write(row_distances, row_indices, tid, k, out_indices, out_distances)
            far = wp.int32(1)
            if wp.static(row_size > 1):
                if nearest <= walked:
                    far = 0
                    out_indices[tid, 0] = DEFERRED_ROW
                    out_distances[tid, 0] = walked
                    out_distances[tid, 1] = wp.where(
                        walk_worst < FLOAT32_INF_CONSTANT,
                        walk_worst,
                        walked + SEED_MARGIN * initial_radius,
                    )
                    append_slot(out_deferred, 1)
            if far == 1:
                out_indices[tid, 0] = DEFERRED_FAR_ROW
                append_slot(out_deferred, 0)
            return
        if certified == 0:
            # Exact fallback once the radius outgrows the cell width or the attempt budget runs
            # out — the register twin of ``knn_linear_scan``.
            row_reset(row_distances, row_indices)
            for point_index in range(points.shape[0]):
                d = wp.length(points[point_index] - q)
                if d <= max_radius and d < row_distances[row_size - 1]:
                    carry_distance = d
                    carry_index = point_index
                    placed = wp.int32(0)
                    for slot in range(row_size):
                        if placed == 1 or carry_distance < row_distances[slot]:
                            placed = 1
                            held_distance = row_distances[slot]
                            held_index = row_indices[slot]
                            row_distances[slot] = carry_distance
                            row_indices[slot] = carry_index
                            carry_distance = held_distance
                            carry_index = held_index

        row_write(row_distances, row_indices, tid, k, out_indices, out_distances)

    return _row_kernel(_kernel, row_size, name)


_HASHGRID_NEAREST_ROW_KERNELS = {
    row_size: _hashgrid_nearest_row_kernel(
        row_size, f"query_hashgrid_nearest_neighbors_row{row_size}"
    )
    for row_size in KNN_ROW_BUCKETS
}


def hashgrid_nearest_kernel(k: int) -> wp.Kernel:
    """Register-row grid k-NN kernel for the smallest bucket fitting ``k``, else global-row."""
    for row_size in KNN_ROW_BUCKETS:
        if k <= row_size:
            return _HASHGRID_NEAREST_ROW_KERNELS[row_size]
    return query_hashgrid_nearest_neighbors


# ---------------------------------------------------------------------------------------------
# A warp's grid k-NN rows answered together (CUDA). Queries next to each other in the search order
# want nearly the same points: a thread a query reads each of them through the grid's point ids
# once a query, and those dependent loads were the search. So a warp's 32 queries gather the points
# within reach of their common box once, into shared memory (``warp_gather_box``), and each lane
# tests them there: a count over ``SHARED_NEAREST_BINS`` nested balls picks the least one holding
# ``k``, a bit a point marks those inside it, and only the marked ones, a few more than ``k``, are
# sorted, by a 32-bit key each (``_shared_box_snippet``).
#
# The reach starts at the sampled scale, or at ``START_MARGIN`` initial radii without a sample, and
# shrinks by ``SHARED_NEAREST_SHRINK`` while the points outnumber the box. A row is certified as
# everywhere here, by its ``k``-th distance lying within the reach; one that is not (a sparse spot,
# a box no reach fits, a query off the cloud) is listed, and the list is answered by the search
# over runs of the points (``kernels/algorithms/box_runs``), or by the one-query kernels. The
# distances are theirs to the bit, and as with them a tied neighbour's identity is unspecified.
# A row its keys do not settle is listed too.
#
# CUDA self queries, call, one query a thread -> shared with the list left to the runs: k = 30
# lucy 147 -> 45 ms, dragon 5.1 -> 1.9, a 1 M uniform cube 8.3 -> 3.8; k = 64 lucy 485 -> 109,
# dragon 17.5 -> 4.2; at small ``k`` it pays only on the largest clouds
# (``neighbors._KNN_SHARED_FROM``). Built and dropped:
#
# * testing with a cursor a lane that stops at each accepted point: the pass 44 ms on lucy against
#   19, a lane's stops never lining up with its neighbours'; without the nested balls 25;
# * passes of 16, 8, 4 or 1 rows a warp over the rows left: at best par with walking them at once,
#   up to 1.7x;
# * a reach read off a histogram of the box's gaps, per warp: the pass 34-41 ms on lucy;
# * cells of 0.35-0.7 of the width: par;
# * the one-query kernels' row and insert, a distance and an index a slot: 115 registers at 32
#   slots against 67, and the call 1.13x on lucy and 1.1x on dragon at ``k = 30``, 1.4x on dragon
#   at 64, par up to 16;
# * the keys in shared memory: fewer registers still, but no faster than that insert.
SHARED_NEAREST_BLOCK_DIM = 32
SHARED_NEAREST_BINS = 8
SHARED_NEAREST_SHRINK = wp.float32(0.6)
# Reaches tried: a sampled start is near the answer, and a third there cost lucy more than the rows
# it kept; the estimate may be several times a surface sample's answer.
SHARED_NEAREST_REACHES = wp.int32(5)
SHARED_NEAREST_REACHES_SAMPLED = wp.int32(2)
# Cells an axis of the gathered box may span: a warp whose queries lie far apart is not gathered.
SHARED_NEAREST_MAX_CELLS = wp.int32(8)
# Points a warp holds, a multiple of 32, for rows of up to 32 slots and for wider ones. At 32 slots
# 384 costs a uniform cube 1.4x and 640 costs dragon 1.13x; at 48 and 64 slots 640 is 0.93x on
# dragon and lucy but 1.3-1.4x on a uniform cube, and 1 024 1.4x on dragon.
SHARED_NEAREST_POINTS = 512
SHARED_NEAREST_POINTS_WIDE = 768
# A row's sort key: a squared distance in this many steps over ten bits of slot.
SHARED_NEAREST_KEY_STEPS = 1 << 22


def _sort_network(size: int) -> list[tuple[int, int]]:
    """Batcher's odd-even merge sort of ``size`` slots, as its compare-exchange pairs in order."""
    pairs: list[tuple[int, int]] = []
    run = 1
    while run < size:
        step = run
        while step >= 1:
            pairs += [
                (first + i, first + i + step)
                for first in range(step % run, size - step, 2 * step)
                for i in range(min(step, size - first - step))
                if (first + i) // (2 * run) == (first + i + step) // (2 * run)
            ]
            step //= 2
        run *= 2
    return pairs


def _row_sorts(row_sizes: tuple[int, ...]) -> str:
    """Spell the network of each row size, behind a test of the compile-time ``slots``."""
    return "\n".join(
        f"if (slots == {size}) {{ "
        + " ".join(f"SORT_PAIR({a}, {b});" for a, b in _sort_network(size))
        + " }"
        for size in row_sizes
    )


# The points around a warp's queries, in the shared memory of a CUDA block, and a query's row read
# off them. One function holds every access, since a buffer declared in a native snippet belongs to
# it; by ``op``:
#
# * 0: store point ``j`` at ``p`` in slot ``at``;
# * 1: answer the query at ``p`` out of the ``count`` points held, all of those within
#   ``reach_sq``: its ``k`` nearest go to ``out_indices`` and ``out_distances``. Returns the
#   ``k``-th distance, ``inf`` where fewer are within ``max_radius``, and ``-1`` for a row the keys
#   below did not settle.
#
# An answer takes four steps, all but the last loop's length in lockstep:
#
# 1. mark, a bit a point, those inside the least of the nested balls (equal steps of the squared
#    radius up to ``reach_sq``) that holds ``k`` of them, or inside the whole reach when none does;
# 2. fill the ``slots >= k`` registers with a key a marked point, its squared distance in
#    ``KEY_STEPS``-ths of the ball's over its slot, and sort them by a network: a key a point and
#    two instructions an exchange, where a distance, an index and their selects took six;
# 3. push the few marked points left through the row;
# 4. write the points of the first ``k`` keys at their true distances. Two distances may share a
#    key, so one entry is held back and the nearer of two written first; a row still out of order,
#    or with a nearer point left outside it, is not settled.
def _shared_box_snippet(capacity: int, row_sizes: tuple[int, ...]) -> str:
    return f"""
#if defined(__CUDA_ARCH__)
__shared__ float held[{capacity} * 4];
__shared__ unsigned marks[{capacity}];
const int lane = threadIdx.x & 31;
if (op == 0) {{
    held[4 * at] = p[0];
    held[4 * at + 1] = p[1];
    held[4 * at + 2] = p[2];
    held[4 * at + 3] = __int_as_float(j);
    return 0.0f;
}}
#define HELD_OFFSET(t) wp::sub(wp::vec3(held[4 * (t)], held[4 * (t) + 1], held[4 * (t) + 2]), p)
#define NEXT_KEY(key) \\
    while (word == 0 && base + 32 < count) {{ base += 32; word = marks[base + lane]; }} \\
    if (word != 0) {{ \\
        const int t = base + __ffs(word) - 1; \\
        word &= word - 1; \\
        key = ((unsigned)(wp::length_sq(HELD_OFFSET(t)) * quantum) << 10) | t; \\
    }}
#define SORT_PAIR(a, b) \\
    {{ const unsigned x = row[a], y = row[b]; row[a] = min(x, y); row[b] = max(x, y); }}
// The balls' counts, 12 bits each: a count is at most the capacity.
const float scale = {SHARED_NEAREST_BINS}.0f / reach_sq;
unsigned long long inner = 0, outer = 0;
for (int t = 0; t < count; ++t) {{
    const int bin = (int)fminf(wp::length_sq(HELD_OFFSET(t)) * scale, 15.0f);
    const unsigned long long one = 1ull << (12 * (bin & 3));
    if (bin < 4)
        inner += one;
    else if (bin < {SHARED_NEAREST_BINS})
        outer += one;
}}
float limit = reach_sq;
int within = 0;
for (int bin = 0; bin < {SHARED_NEAREST_BINS}; ++bin) {{
    within += (int)(((bin < 4 ? inner : outer) >> (12 * (bin & 3))) & 4095ull);
    if (within >= k) {{
        limit = fminf(limit, (bin + 1) * (reach_sq / {SHARED_NEAREST_BINS}.0f) * 1.00001f);
        break;
    }}
}}
for (int first = 0; first < count; first += 32) {{
    const int stop = min(32, count - first);
    unsigned bits = 0;
    for (int s = 0; s < stop; ++s)
        bits |= (wp::length_sq(HELD_OFFSET(first + s)) <= limit ? 1u : 0u) << s;
    marks[first + lane] = bits;
}}

const unsigned none = 0xffffffffu;
const float quantum = {SHARED_NEAREST_KEY_STEPS - 1}.0f / limit;
unsigned row[{max(row_sizes)}];
int base = 0;
unsigned word = count > 0 ? marks[lane] : 0u;
#pragma unroll
for (int slot = 0; slot < slots; ++slot) {{
    unsigned key = none;
    NEXT_KEY(key)
    row[slot] = key;
}}
{_row_sorts(row_sizes)}
unsigned left_out = none;
while (true) {{
    unsigned key = none;
    NEXT_KEY(key)
    if (key == none)
        break;
    #pragma unroll
    for (int slot = 0; slot < slots; ++slot) {{
        const unsigned x = row[slot];
        row[slot] = min(x, key);
        key = max(x, key);
    }}
    left_out = min(left_out, key);
}}

int* indices = (int*)out_indices;
float* distances = (float*)out_distances;
float written = 0.0f, waiting = 0.0f;
int waiting_index = -1;
bool settled = true, shared_key = false;
unsigned last_key = none;
#pragma unroll
for (int slot = 0; slot <= slots; ++slot) {{
    const unsigned key = slot < slots ? row[min(slot, slots - 1)] : left_out;
    if (slot <= k) {{
        float d = INFINITY;
        int index = -1;
        if (key != none) {{
            d = wp::length(HELD_OFFSET(key & 1023u));
            index = __float_as_int(held[4 * (key & 1023u) + 3]);
            if (!(d <= max_radius)) {{
                d = INFINITY;
                index = -1;
            }}
        }}
        if (slot > 0) {{
            const bool swap = d < waiting;
            const float here = swap ? d : waiting;
            distances[slot - 1] = here;
            indices[slot - 1] = swap ? index : waiting_index;
            settled = settled && here >= written;
            written = here;
            d = swap ? waiting : d;
            index = swap ? waiting_index : index;
        }}
        waiting = d;
        waiting_index = index;
        if (slot == k)
            shared_key = key != none && (key >> 10) == (last_key >> 10);
        last_key = key;
    }}
}}
if (shared_key && written < INFINITY) {{
    int nearer = 0;
    for (int first = 0; first < count; first += 32) {{
        for (unsigned bits = marks[first + lane]; bits != 0; bits &= bits - 1)
            nearer += wp::length(HELD_OFFSET(first + __ffs(bits) - 1)) < written ? 1 : 0;
    }}
    for (int slot = 0; slot < k; ++slot)
        nearer -= distances[slot] < written ? 1 : 0;
    settled = settled && nearer == 0;
}}
return settled ? written : -1.0f;
#undef HELD_OFFSET
#undef NEXT_KEY
#undef SORT_PAIR
#else
return 0.0f;
#endif
"""


class _SharedBox(NamedTuple):
    """The shared-memory box of one capacity, as the ``@wp.func``s that fill and read it."""

    capacity: int
    store: wp.Function
    row: wp.Function


# Two stubs rather than a generated pair: Warp gives a native a return type only where it finds the
# decorator written on it.
@wp.func_native(
    _shared_box_snippet(SHARED_NEAREST_POINTS, tuple(k for k in KNN_ROW_BUCKETS if 1 < k <= 32))
)
def shared_nearest_box(
    op: wp.int32,
    at: wp.int32,
    j: wp.int32,
    p: wp.vec3,
    count: wp.int32,
    k: wp.int32,
    reach_sq: wp.float32,
    slots: wp.int32,
    max_radius: wp.float32,
    out_indices: wp.uint64,
    out_distances: wp.uint64,
) -> wp.float32: ...


@wp.func_native(
    _shared_box_snippet(SHARED_NEAREST_POINTS_WIDE, tuple(k for k in KNN_ROW_BUCKETS if k > 32))
)
def shared_nearest_box_wide(
    op: wp.int32,
    at: wp.int32,
    j: wp.int32,
    p: wp.vec3,
    count: wp.int32,
    k: wp.int32,
    reach_sq: wp.float32,
    slots: wp.int32,
    max_radius: wp.float32,
    out_indices: wp.uint64,
    out_distances: wp.uint64,
) -> wp.float32: ...


def _shared_box(access: wp.Function, capacity: int) -> _SharedBox:
    """Name the two uses of one box's native function."""

    def _store(at: wp.int32, j: wp.int32, p: wp.vec3) -> None:
        none = wp.uint64(0)
        access(0, at, j, p, 0, 0, wp.float32(0.0), 0, wp.float32(0.0), none, none)

    def _row(
        p: wp.vec3,
        count: wp.int32,
        k: wp.int32,
        reach_sq: wp.float32,
        slots: wp.int32,
        max_radius: wp.float32,
        out_indices: wp.uint64,
        out_distances: wp.uint64,
    ) -> wp.float32:
        return access(1, 0, 0, p, count, k, reach_sq, slots, max_radius, out_indices, out_distances)

    return _SharedBox(
        capacity,
        wp.func(_store, name=f"shared_nearest_store{capacity}"),
        wp.func(_row, name=f"shared_nearest_row{capacity}"),
    )


_SHARED_BOX = _shared_box(shared_nearest_box, SHARED_NEAREST_POINTS)
_SHARED_BOX_WIDE = _shared_box(shared_nearest_box_wide, SHARED_NEAREST_POINTS_WIDE)


def _shared_nearest_row_kernel(row_size: int):
    """Warp-shared ``K = row_size`` register-row k-NN kernel over a hash grid, CUDA only."""
    capacity, box_store, box_row = _SHARED_BOX if row_size <= 32 else _SHARED_BOX_WIDE

    def _kernel(
        points: wp.array[wp.vec3],
        queries: wp.array[wp.vec3],
        grid_id: wp.uint64,
        k: wp.int32,
        query_max_radius: wp.float32,
        row_radii: wp.array[wp.float32],
        initial_radius: wp.float32,
        min_bound: wp.vec3,
        max_bound: wp.vec3,
        start_mode: wp.int32,
        start_histogram: wp.array[wp.int32],
        order: wp.array[wp.int32],
        out_left_count: wp.array[wp.int32],
        out_left: wp.array[wp.int32],
        out_indices: wp.array2d[wp.int32],
        out_distances: wp.array2d[wp.float32],
    ) -> None:
        # Launched over whole warps: the lanes past the last query only help gather.
        item = wp.int32(wp.tid())
        lane = item % SHARED_NEAREST_BLOCK_DIM
        asks = item < queries.shape[0]
        tid = ordered_item(order, wp.min(item, queries.shape[0] - 1))
        q = queries[tid]
        max_radius = row_max_radius(query_max_radius, row_radii, tid)

        r_hard = wp.min(max_radius, complete_radius(q, min_bound, max_bound))

        lower = warp_min_vec3(q, asks)
        upper = -warp_min_vec3(-q, asks)
        widest = -warp_min_vec3(wp.vec3(-r_hard), asks)[0]
        reach = START_MARGIN * initial_radius
        attempts = SHARED_NEAREST_REACHES
        if start_mode == START_SCALED:
            reach = sampled_start_scale(start_histogram) * initial_radius
            attempts = SHARED_NEAREST_REACHES_SAMPLED
        reach = wp.min(reach, widest)
        held = wp.int32(capacity) + 1
        attempt = wp.int32(0)
        while held > capacity and attempt < attempts:
            if attempt > 0:
                reach *= SHARED_NEAREST_SHRINK
            attempt += 1
            # A hair past the reach, so that no rounding drops a point at it.
            margin = reach * wp.float32(1.00001)
            x = hash_grid_span_axis(grid_id, lower[0] - margin, upper[0] + margin, 0)
            y = hash_grid_span_axis(grid_id, lower[1] - margin, upper[1] + margin, 1)
            z = hash_grid_span_axis(grid_id, lower[2] - margin, upper[2] + margin, 2)
            if wp.max(x[1], wp.max(y[1], z[1])) > SHARED_NEAREST_MAX_CELLS:
                continue
            held = warp_gather_box(
                lane,
                grid_id,
                points,
                wp.vec3i(x[0], y[0], z[0]),
                wp.vec3i(x[1], y[1], z[1]),
                lower,
                upper,
                margin * margin,
                capacity,
                CROWDED_GATHER * capacity,
                box_store,
            )

        certified = wp.bool(False)
        if asks and held >= 0 and held <= capacity:
            r = wp.min(reach, r_hard)
            distance = box_row(
                q,
                held,
                k,
                r * r * wp.float32(1.00001),
                row_size,
                max_radius,
                out_indices[tid].ptr,
                out_distances[tid].ptr,
            )
            certified = distance >= 0.0 and next_search_radius(distance, r, r_hard) < 0.0
        if asks and not certified:
            out_left[append_slot(out_left_count, 0)] = tid
            if held < 0:
                append_slot(out_left_count, 1)

    # A block width of its own, so a module of its own.
    return wp.kernel(
        _kernel, name=f"shared_nearest_neighbors_row{row_size}", enable_backward=False,
        module="unique",
    )  # fmt: skip


# Reaches a warp tries for ``k = 1``, and the cells of a box past which it does not walk it: what is
# left goes to the list. At 512 / 1 024 / 2 048 cells a jittered ``lucy`` took 6.0 / 6.5 / 6.9 ms
# and a jittered cube of 4 M points, whose cells hold a point or none, 9.5 / 2.1 / 2.1; two or four
# reaches were par or slower.
SHARED_NEAREST_POINT_REACHES = wp.int32(3)
SHARED_NEAREST_POINT_GROWTH = wp.float32(2.0)
SHARED_NEAREST_POINT_MAX_CELLS = wp.int32(1 << 10)


@wp.kernel(enable_backward=False, module="unique")
def shared_nearest_point(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    grid_id: wp.uint64,
    _k: wp.int32,
    query_max_radius: wp.float32,
    row_radii: wp.array[wp.float32],
    initial_radius: wp.float32,
    min_bound: wp.vec3,
    max_bound: wp.vec3,
    start_mode: wp.int32,
    start_histogram: wp.array[wp.int32],
    order: wp.array[wp.int32],
    out_left_count: wp.array[wp.int32],
    out_left: wp.array[wp.int32],
    out_indices: wp.array2d[wp.int32],
    out_distances: wp.array2d[wp.float32],
) -> None:
    # ``_shared_nearest_row_kernel``'s ``k = 1``: a running least needs no marks and no second look
    # at a point, so the box streams through the small buffer of ``warp_ball_fill`` and holds any
    # number of points. A warp grows its reach while a lane is not certified, about those lanes'
    # queries only.
    lane, asks, tid = warp_ball_item(wp.int32(wp.tid()), queries.shape[0], order)
    q = queries[tid]
    max_radius = row_max_radius(query_max_radius, row_radii, tid)
    r_hard = wp.min(max_radius, complete_radius(q, min_bound, max_bound))
    widest = -warp_min_vec3(wp.vec3(-r_hard), asks)[0]
    reach = START_MARGIN * initial_radius
    if start_mode == START_SCALED:
        reach = sampled_start_scale(start_histogram) * initial_radius
    reach = wp.min(reach, widest)
    left = wp.bool(asks)
    least_sq = wp.float32(FLOAT32_INF_CONSTANT) + wp.float32(0.0)
    nearest = wp.int32(-1)
    for _attempt in range(SHARED_NEAREST_POINT_REACHES):
        if warp_ballot(-1, wp.int32(left)) == 0:
            break
        box = warp_ball_box(grid_id, q, reach, left)
        if box.cells <= SHARED_NEAREST_POINT_MAX_CELLS:
            base, head = wp.int32(0), wp.int32(0)
            while base < box.cells:
                held, base, head = warp_ball_fill(lane, grid_id, points, box, base, head)
                for t in range(held):
                    p, j = shared_ball_point(t)
                    d_sq = wp.length_sq(p - q)
                    nearest = wp.where(d_sq < least_sq, j, nearest)
                    least_sq = wp.min(least_sq, d_sq)
                sync_block()
            if left:
                distance = wp.sqrt(least_sq)
                if distance <= wp.min(reach, r_hard) or reach >= r_hard:
                    left = wp.bool(False)
        # Once each of them has met a point, the farthest one met is far enough for all.
        met = -warp_min_vec3(wp.vec3(-wp.sqrt(least_sq)), left)[0]
        grown = reach * SHARED_NEAREST_POINT_GROWTH
        reach = wp.min(
            wp.where(met < FLOAT32_INF_CONSTANT, met * wp.float32(1.00001), grown), widest
        )
    if asks:
        if left:
            out_left[append_slot(out_left_count, 0)] = tid
        else:
            distance = wp.sqrt(least_sq)
            inside = nearest >= 0 and distance <= max_radius
            out_indices[tid, 0] = wp.where(inside, nearest, -1)
            out_distances[tid, 0] = wp.where(inside, distance, FLOAT32_INF_CONSTANT)


_SHARED_NEAREST_ROW_KERNELS = {
    row_size: _shared_nearest_row_kernel(row_size) if row_size > 1 else shared_nearest_point
    for row_size in KNN_ROW_BUCKETS
}


def shared_nearest_kernel(k: int) -> wp.Kernel:
    """Warp-shared grid k-NN kernel for the smallest register bucket fitting ``k``."""
    return next(_SHARED_NEAREST_ROW_KERNELS[size] for size in KNN_ROW_BUCKETS if k <= size)


@wp.kernel
def list_deferred_rows(
    order: wp.array[wp.int32],
    indices: wp.array2d[wp.int32],
    out_count: wp.array[wp.int32],
    out_rows: wp.array[wp.int32],
) -> None:
    # The rows a grid search handed over (``DEFERRED_ROW``, ``DEFERRED_FAR_ROW``), about in the
    # order it took them.
    row = ordered_item(order, wp.int32(wp.tid()))
    if indices[row, 0] <= DEFERRED_ROW:
        out_rows[append_slot(out_count, 0)] = row


@wp.kernel
def nearest_point_via_bvh(
    bvh_id: wp.uint64,
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    query_max_radius: wp.float32,
    row_radii: wp.array[wp.float32],
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_indices: wp.array2d[wp.int32],
    out_distances: wp.array2d[wp.float32],
) -> None:
    # The ``k = 1`` rows the grid deferred, all ``DEFERRED_FAR_ROW`` (a nearest point inside the
    # walk certifies a ``k = 1`` row); ``query_nearest_by_descent`` answers every row instead.
    # Thread ``t`` takes row ``order[t]``, the grid's order.
    item = walk_item(wp.int32(wp.tid()), lanes)
    if item < 0:
        return
    tid = ordered_item(order, item)
    max_radius = row_max_radius(query_max_radius, row_radii, tid)
    if out_indices[tid, 0] != DEFERRED_FAR_ROW:
        return
    index, distance = bvh_nearest_point(bvh_id, points, queries[tid], max_radius)
    out_indices[tid, 0] = index
    out_distances[tid, 0] = distance


# ``query_nearest_by_descent``'s block width once a launch has ``DESCENT_WIDE_BLOCKS_PER_SM`` such
# blocks per SM, else the default 256. The descent chases nodes through L1, and fewer warps
# resident per SM (one 1024-thread block at its 40 registers, against six of 256) thrash it less:
# 0.75-0.87x the 256-wide kernel on queries a Chamfer cloud sends (a contiguous run of the scan, 1 %
# of the diagonal off) from 400 k queries on dragon and lucy, 0.93-1.00x at one block per SM and
# 1.04-1.67x below it, where too few blocks fill the device. Warp's own mesh query, which this
# search replaced, sat at that same lower occupancy through its 53 registers, and its
# point-to-point Chamfer rows lost 1.08-1.15x to the 256-wide descent on the large clouds.
DESCENT_WIDE_BLOCK_DIM = 1024
DESCENT_WIDE_BLOCKS_PER_SM = 2


def descent_block_dim(m: int, device: wp.Device | None) -> int:
    """
    Block width of a ``k = 1`` descent launch over ``m`` queries: wide once it fills the device.

    The CPU device takes the default, and so does ``_common.searched_cloud``'s own tree: the wide
    block is for Warp's.
    """
    wide = int(DESCENT_WIDE_BLOCK_DIM)
    if (
        device is not None
        and device.is_cuda
        and m >= int(DESCENT_WIDE_BLOCKS_PER_SM) * device.sm_count * wide
    ):
        return wide
    return 256


# Its own module (``module="unique"``): a launch's block width is a compile-time parameter of the
# module launched, so the wide launch builds this kernel alone at 1024 rather than all of this one.
@wp.kernel(module="unique")
def query_nearest_by_descent(
    bvh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    query_max_radius: wp.float32,
    row_radii: wp.array[wp.float32],
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_indices: wp.array2d[wp.int32],
    out_distances: wp.array2d[wp.float32],
) -> None:
    # ``query_nearest``'s ``k = 1`` search by the point tree's descent, every row, thread ``t``
    # answering row ``order[t]`` (``_common.search_order``; row ``t`` without one). Differs from
    # ``nearest_point_via_bvh`` only in answering every row rather than the grid's deferred ones,
    # which saves a ``DEFERRED_FAR_ROW`` pre-fill of the output.
    q, row = query_point(queries, order, walk_item(wp.int32(wp.tid()), lanes))
    max_radius = wp.float32(0.0)
    if row >= 0:
        max_radius = row_max_radius(query_max_radius, row_radii, row)
    index, distance = nearest_point(bvh_id, tree, points, q, -1, max_radius)
    if row >= 0:
        out_indices[row, 0] = index
        out_distances[row, 0] = distance


@wp.kernel
def nearest_points_both_ways(
    first_bvh: wp.uint64,
    first_tree: wp.array[wp.vec4],
    first_points: wp.array[wp.vec3],
    second_bvh: wp.uint64,
    second_tree: wp.array[wp.vec4],
    second_points: wp.array[wp.vec3],
    first_order: wp.array[wp.int32],
    second_order: wp.array[wp.int32],
    lanes: wp.int32,
    out_indices: wp.array[wp.int32],
    out_distances: wp.array[wp.float32],
) -> None:
    # Two unbounded ``query_nearest_by_descent`` searches in one launch, for a pair of clouds
    # measured against each other (``_common.nearest_both_ways``): thread ``t`` below
    # ``first_points``' length finds its point's nearest in ``second_points`` (the ``second`` tree
    # built over them), the rest find ``second_points``' nearest in ``first_points``, writing one
    # concatenated row; each side's rows are taken in its order. The mesh pair's counterpart is
    # ``proximity.closest_faces_both_ways``.
    thread = wp.int32(wp.tid())
    item = walk_item(thread, lanes)
    n_first = first_points.shape[0]
    index = wp.int32(-1)
    distance = wp.float32(0.0)
    row = wp.int32(-1)
    unbounded = wp.float32(FLOAT32_INF_CONSTANT)
    if thread // lanes < n_first:
        q, i = query_point(first_points, first_order, item)
        index, distance = nearest_point(second_bvh, second_tree, second_points, q, -1, unbounded)
        row = i
    else:
        q, i = query_point(second_points, second_order, wp.where(item < 0, item, item - n_first))
        index, distance = nearest_point(first_bvh, first_tree, first_points, q, -1, unbounded)
        row = wp.where(i < 0, i, n_first + i)
    if row >= 0:
        out_indices[row] = index
        out_distances[row] = distance


@wp.kernel
def query_weighted_nearest_neighbors(
    points: wp.array[wp.vec3],
    weights: wp.array[wp.float32],
    queries: wp.array[wp.vec3],
    bvh_id: wp.uint64,
    max_weight: wp.float32,
    initial_radius: wp.float32,
    min_bound: wp.vec3,
    max_bound: wp.vec3,
    out_indices: wp.array[wp.int32],
    out_distances: wp.array[wp.float32],
) -> None:
    # Nearest site under the *weighted* distance ``|p - q| - w(p)``, i.e. the Apollonius / power
    # nearest neighbour. One site, so no candidate row and no register bucket: the whole k-NN row
    # machinery above collapses to two scalars here.
    #
    # ``max_weight`` is what makes the search prunable, and it is the only thing that does. A site
    # outside the ball of radius ``r`` has ``|p - q| > r``, so its score exceeds
    # ``r - max_weight``; a best score at or below that bound is therefore certified, and the
    # deepening target is ``best + max_weight`` -- which is always past the current ``r``, since
    # failing the test means ``best + max_weight > r``. That is exactly ``deepen_radius``'s contract
    # with the bound shifted, so the helper is shared with the k-NN kernels rather than re-derived.
    #
    # The test is spelled ``best + max_weight <= r`` and **not** the algebraically identical
    # ``best <= r - max_weight``, because the deepening step sets ``r`` to ``best + max_weight``: in
    # float32 the subtracted form can then fail against the very radius it just asked for, when
    # ``best`` is large next to ``max_weight`` and the addition rounds. Measured with the queries
    # several spacings off the surface, the subtracted form stalled at a fixed radius for the whole
    # attempt budget on a fraction of a percent of queries, each of which then paid the
    # forced-complete scan over the entire cloud. Computing the same expression on both sides makes
    # the loop exact, and it is what keeps the worst case bounded.
    tid = wp.int32(wp.tid())
    q = queries[tid]

    r_hard, r = search_radius_bounds(q, min_bound, max_bound, FLOAT32_INF_CONSTANT, initial_radius)
    best = FLOAT32_INF_CONSTANT
    best_index = wp.int32(-1)
    for attempt in range(MAX_SEARCH_ATTEMPTS):
        r = attempt_radius(attempt, r, r_hard)
        query = wp.bvh_query_sphere(bvh_id, q, r)
        point_index = wp.int32(0)
        while wp.bvh_query_next(query, point_index):
            score = wp.length(points[point_index] - q) - weights[point_index]
            if score < best:
                best = score
                best_index = point_index
        r = next_search_radius(best + max_weight, r, r_hard)
        if r < 0.0:
            break  # certified exact, or the scan was already complete

    out_indices[tid] = best_index
    out_distances[tid] = best


# The empty ``pack_nearest_key`` (no element yet): above every real key, since ``pack_nearest_key``
# is non-negative for any non-negative distance. The seed of ``nearest_key_pair``'s slots.
NO_NEAREST_KEY = wp.int64(INT64_MAX)


@wp.func
def block_nearest_key(distances: wp.array[wp.float32], chunk: wp.int32, lane: wp.int32) -> wp.int64:
    # The smallest ``pack_nearest_key(distances[i], i)`` over block ``chunk``'s
    # ``ITEMS_PER_BLOCK_1D`` chunk, on every lane; ``NO_NEAREST_KEY`` for an empty chunk. Lanes
    # stride the chunk by ``wp.block_dim()``, so the CPU device's single lane covers it.
    # Block-collective. ``nearest_key_pair``'s fold.
    offset, count = block_chunk_1d(distances.shape[0], chunk)
    best = NO_NEAREST_KEY
    for k in range(lane, count, wp.block_dim()):
        i = offset + k
        best = wp.min(best, kernel_array.pack_nearest_key(distances[i], i))
    return block_min(best)


@wp.func
def commit_nearest_key(
    out_result: wp.array[wp.int64], block_best: wp.int64, n_blocks: wp.int32
) -> wp.int64:
    # One block's smallest key into ``out_result[0]`` and its ticket from ``out_result[2]``; the
    # block drawing the last ticket gets the winning key back, every other ``NO_NEAREST_KEY``.
    # The commit of ``nearest_key_pair`` and ``closest_pair_key``, run by lane 0.
    wp.atomic_min(out_result, 0, block_best)
    thread_fence()
    ticket = wp.atomic_add(out_result, 2, wp.int64(-1))
    key = NO_NEAREST_KEY
    if ticket == NO_NEAREST_KEY - wp.int64(n_blocks - 1):
        thread_fence()
        key = wp.atomic_min(out_result, 0, NO_NEAREST_KEY)
    return key


@wp.kernel
def nearest_key_pair(
    distances: wp.array[wp.float32],
    partners: wp.array[wp.int32],
    n_blocks: wp.int32,
    out_result: wp.array[wp.int64],
) -> None:
    # A "global argmin plus its partner" answer in one launch: the smallest
    # ``pack_nearest_key(distances[i], i)`` -- which element carries the smallest distance, lowest
    # index on a tie, with that distance's own float32 bits in the high half -- into
    # ``out_result[0]``, and ``partners`` of its winner into ``out_result[1]``, so the pair comes
    # back in one readback. Shared by ``neighbors.closest_pair`` past its descent's size (column 1
    # of a ``k=2`` self-query, both strided views, only ever indexed) and
    # ``proximity.mesh_to_mesh_distance`` (per-face squared distances and witnesses).
    #
    # The block that draws the last ticket (``out_result[2]``, counting down from ``INT64_MAX``;
    # all three slots arrive seeded at ``INT64_MAX``) has seen every block's ``atomic_min`` land, so
    # it reads the winner (atomically, past any cached copy) and writes its partner. The fence
    # publishes a block's minimum before its ticket. Integer atomics, so the answer is exact
    # whatever the arrival order. Launched ``wp.launch_tiled(dim=n_blocks, block_dim=TILE_1D)``
    # with ``n_blocks = blocks_1d(n)`` (``block_nearest_key``); an empty chunk's block commits
    # ``NO_NEAREST_KEY``, which changes nothing.
    chunk, lane = wp.tid()
    block_best = block_nearest_key(distances, chunk, lane)
    if lane == 0:
        key = commit_nearest_key(out_result, block_best, n_blocks)
        if key != NO_NEAREST_KEY:
            out_result[1] = wp.int64(partners[kernel_array.unpack_nearest_index(key)])


@wp.kernel
def closest_pair_key(
    bvh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    points: wp.array[wp.vec3],
    distances: wp.array[wp.float32],
    n_blocks: wp.int32,
    out_result: wp.array[wp.int64],
) -> None:
    # ``neighbors.closest_pair``'s reduction over ``nearest_other_distances``' answer:
    # ``nearest_key_pair`` with the partner recomputed by one more descent from the winner, in the
    # block drawing the last ticket, rather than read from a table of partners the descent would
    # have to write. Launched as ``nearest_key_pair``.
    chunk, lane = wp.tid()
    block_best = block_nearest_key(distances, chunk, lane)
    if lane == 0:
        key = commit_nearest_key(out_result, block_best, n_blocks)
        if key != NO_NEAREST_KEY:
            winner = kernel_array.unpack_nearest_index(key)
            partner, _distance = nearest_point(
                bvh_id, tree, points, points[winner], winner, wp.float32(FLOAT32_INF_CONSTANT)
            )
            out_result[1] = wp.int64(partner)


@wp.kernel
def emit_mutual_pairs(
    inclusive: wp.array[wp.int32],
    nearest_in_b: wp.array[wp.int32],
    distances: wp.array[wp.float32],
    out_a: wp.array[wp.int32],
    out_b: wp.array[wp.int32],
    out_distances: wp.array[wp.float32],
) -> None:
    # Each flagged point's pair into its compact slot, in ascending order of ``a``: the flags were
    # scanned in place, so a point is flagged where the scan steps (``array.scanned_count``). One
    # launch for the three outputs, where a selection and two gathers would take five.
    i = wp.int32(wp.tid())
    slot, count = kernel_array.scanned_count(inclusive, i)
    if count != 0:
        out_a[slot] = i
        out_b[slot] = nearest_in_b[i]
        out_distances[slot] = distances[i]


@wp.kernel
def directed_face_edge_keys(
    faces: wp.array[wp.int32], base: wp.uint64, out_keys: wp.array[wp.uint64]
) -> None:
    # Both directions of face ``f``'s three corner edges, ``source * base + target``, at
    # ``6f .. 6f + 5``: sorted, the keys are the rows of the vertex adjacency, each row's targets
    # ascending (``directed_neighbor_slots``, ``emit_directed_neighbor_lists``). Written into the
    # leading half of the sort's double-width buffer; the payload is never read.
    f = wp.int32(wp.tid())
    for k in range(3):
        u, v = halfedge_endpoints(faces, 3 * f + k)
        a = wp.uint64(u)
        b = wp.uint64(v)
        out_keys[6 * f + 2 * k] = a * base + b
        out_keys[6 * f + 2 * k + 1] = b * base + a


@wp.func
def directed_neighbor_slot_count(
    keys: wp.array[wp.uint64], base: wp.uint64, i: wp.int32
) -> wp.int32:
    # The neighbour-list slots sorted key ``i`` takes: none for a repeat of the key before it, two
    # for a self-loop -- ``graph.edges_to_neighbor_lists`` lists the far end of an ``(a, a)`` edge
    # once per endpoint -- and one otherwise. The one rule the count and the emit both apply.
    key = keys[i]
    if i > 0:
        if keys[i - 1] == key:
            return 0
    if key // base == key % base:
        return 2
    return 1


@wp.kernel
def directed_neighbor_slots(
    keys: wp.array[wp.uint64], base: wp.uint64, out_counts: wp.array[wp.int32]
) -> None:
    i = wp.int32(wp.tid())
    out_counts[i] = directed_neighbor_slot_count(keys, base, i)


@wp.kernel
def emit_directed_neighbor_lists(
    keys: wp.array[wp.uint64],
    ranks: wp.array[wp.int32],
    base: wp.uint64,
    n_vertices: wp.int32,
    out_columns: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
    out_reference: wp.array[wp.int32],
) -> None:
    # The CSR vertex adjacency of the sorted directed keys, ``ranks`` being the inclusive scan of
    # ``directed_neighbor_slots``: every first occurrence writes its target at its rank, which is
    # ``edges_unique`` + ``edges_to_neighbor_lists(sort_rows=True)``'s buffer entry for entry. A
    # row's first key also writes the row bounds of every vertex from the previous key's source up
    # to its own (isolated vertices own empty rows) and the row's reference neighbour, its lowest
    # target -- ``geodesic_ball_reference_neighbors``' answer, a vertex with no edge referencing
    # itself.
    i = wp.int32(wp.tid())
    key = keys[i]
    source = wp.int32(key // base)
    if i == keys.shape[0] - 1:
        # The last key, a repeat or not, closes every row after its source.
        for v in range(source + 1, n_vertices + 1):
            out_offsets[v] = ranks[i]
        for v in range(source + 1, n_vertices):
            out_reference[v] = v
    count = directed_neighbor_slot_count(keys, base, i)
    if count == 0:
        return
    slot = ranks[i] - count
    out_columns[slot] = wp.int32(key % base)
    if count == 2:
        out_columns[slot + 1] = source
    previous = wp.int32(-1)
    if i > 0:
        previous = wp.int32(keys[i - 1] // base)
    if previous != source:
        for v in range(previous + 1, source + 1):
            out_offsets[v] = slot
        for v in range(previous + 1, source):
            out_reference[v] = v
        out_reference[source] = wp.int32(key % base)


@wp.kernel
def geodesic_ball_reference_neighbors(
    adj_offsets: wp.array[wp.int32],
    adj_columns: wp.array[wp.int32],
    out_reference: wp.array[wp.int32],
) -> None:
    """Lowest-indexed edge neighbor per vertex (libigl ``adjacency_list[i][0]``); self if alone."""
    i = wp.int32(wp.tid())
    start = adj_offsets[i]
    end = adj_offsets[i + 1]
    if start == end:
        out_reference[i] = i
        return
    minimum = adj_columns[start]
    for k in range(start + 1, end):
        if adj_columns[k] < minimum:
            minimum = adj_columns[k]
    out_reference[i] = minimum


@wp.func
def chunk_source(
    thread: wp.int32, chunk_start: wp.int32, listed: wp.array[wp.int32], listed_lanes: wp.int32
) -> tuple[wp.int32, wp.int32]:
    # ``(source, scratch row)`` of a thread of a chunk's walk: the chunk's own sources in turn, or,
    # where a certified pass left a list (``query_certified_balls``), the listed ones, one to each
    # group of ``listed_lanes`` threads; ``-1`` for the idle lanes.
    if listed.shape[0] == 0:
        return chunk_start + thread, thread
    slot = walk_item(thread, listed_lanes)
    source = wp.int32(-1)
    if slot >= 0:
        source = listed[slot]
    return source, slot


@wp.kernel(enable_backward=False)
def count_small_faces(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    area: wp.float32,
    samples: wp.int32,
    out_count: wp.array[wp.int32],
) -> None:
    # Of ``samples`` faces spread over the mesh, how many are smaller than ``area``: one block, its
    # lanes striding the samples by ``wp.block_dim()``.
    _block, lane = wp.tid()
    n_faces = wp.int64(faces.shape[0] // 3)
    count = wp.int32(0)
    for s in range(lane, samples, wp.block_dim()):
        f = wp.int32((wp.int64(s) * n_faces) // wp.int64(samples))
        a, b, c = corner_triple(faces, f)
        origin = vertices[a]
        cross = wp.cross(vertices[b] - origin, vertices[c] - origin)
        count += wp.int32(wp.length(cross) < wp.float32(2.0) * area)
    total = wp.tile_sum(wp.tile(count))[0]
    if lane == 0:
        out_count[0] = total


@wp.func
def truncated_patch_source(
    lane: wp.int32,
    vertices: wp.array[wp.vec3],
    adj_offsets: wp.array[wp.int32],
    adj_columns: wp.array[wp.int32],
    radius: wp.float32,
    first: wp.int32,
    chunk_end: wp.int32,
    order: wp.array[wp.int32],
    table: wp.array[wp.int32],
    members: wp.array[wp.int32],
    row_starts: wp.array[wp.int32],
    entries: wp.array[wp.int32],
    cursors: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
) -> tuple[wp.int32, wp.int32]:
    # ``(source, size)``: the lane's source, ``order[first + lane]`` or ``-1`` past the chunk, and
    # the size of the patch the block gathers around its sources, as many rings of the graph as the
    # pools hold (``bfs.shared_patch_build``), the vertices' ``positions`` beside it.
    i = wp.int32(-1)
    if first + lane < chunk_end:
        i = order[first + lane]
    size = kernel_bfs.shared_patch_build(
        i,
        lane,
        wp.bool(True),
        vertices,
        adj_offsets,
        adj_columns,
        radius,
        table,
        members,
        row_starts,
        entries,
        cursors,
    )
    for local in range(lane, size, wp.block_dim()):
        positions[local] = vertices[members[local]]
    block_barrier()
    return i, size


@wp.func
def store_or_list_ball(
    i: wp.int32,
    count: wp.int32,
    clipped: wp.bool,
    counts: wp.array[wp.int32],
    overflow: wp.array[wp.int32],
    listed: wp.array[wp.int32],
    n_listed: wp.array[wp.int32],
) -> None:
    # A ball read off a truncated patch, or, at ``count < 0``, its source listed for the walk.
    if count < 0:
        listed[append_slot(n_listed, 0)] = i
        return
    counts[i] = count
    if clipped:
        wp.atomic_add(overflow, 0, 1)


# Its own module: a launch's block width is a compile-time parameter of the module launched.
@wp.kernel(module="unique", enable_backward=False)
def query_certified_balls(
    vertices: wp.array[wp.vec3],
    adj_offsets: wp.array[wp.int32],
    adj_columns: wp.array[wp.int32],
    radius: wp.float32,
    chunk_start: wp.int32,
    chunk_end: wp.int32,
    order: wp.array[wp.int32],
    patch_tables: wp.array2d[wp.int32],
    patch_members: wp.array2d[wp.int32],
    patch_rows: wp.array2d[wp.int32],
    patch_entries: wp.array2d[wp.int32],
    patch_cursors: wp.array2d[wp.int32],
    patch_positions: wp.array2d[wp.vec3],
    out_rows: wp.array2d[wp.int32],
    out_counts: wp.array[wp.int32],
    out_overflow: wp.array[wp.int32],
    out_listed: wp.array[wp.int32],
    out_n_listed: wp.array[wp.int32],
) -> None:
    # The first pass over a chunk of edge-path balls that mostly fill their rows, tiled: a block of
    # sources near each other shares a truncated patch, and each lane reads its ball off it breadth
    # first wherever that is provably the walk's answer (``bfs.certified_ball_collect``). The other
    # sources are listed for the walk itself. Correcting the labels of a ball on the patch instead,
    # in the same kernel, cost 2.4x this pass where 2 % of the sources needed it: a correcting lane
    # holds its warp (``lucy`` at 3 % of its diagonal, 2026-12-27).
    block, lane = wp.tid()
    i, size = truncated_patch_source(
        lane,
        vertices,
        adj_offsets,
        adj_columns,
        radius,
        chunk_start + block * wp.block_dim(),
        chunk_end,
        order,
        patch_tables[block],
        patch_members[block],
        patch_rows[block],
        patch_entries[block],
        patch_cursors[block],
        patch_positions[block],
    )
    if i < 0:
        return
    count = wp.int32(-1)
    clipped = wp.bool(False)
    if size >= 0:
        count, clipped = kernel_bfs.certified_ball_collect(
            i,
            radius,
            patch_tables[block],
            patch_members[block],
            patch_positions[block],
            patch_rows[block],
            patch_entries[block],
            out_rows[i - chunk_start],
        )
    store_or_list_ball(i, count, clipped, out_counts, out_overflow, out_listed, out_n_listed)


# Its own module: a launch's block width is a compile-time parameter of the module launched.
@wp.kernel(module="unique", enable_backward=False)
def query_truncated_balls(
    vertices: wp.array[wp.vec3],
    adj_offsets: wp.array[wp.int32],
    adj_columns: wp.array[wp.int32],
    radius: wp.float32,
    min_count: wp.int32,
    chunk_start: wp.int32,
    chunk_end: wp.int32,
    order: wp.array[wp.int32],
    patch_tables: wp.array2d[wp.int32],
    patch_members: wp.array2d[wp.int32],
    patch_rows: wp.array2d[wp.int32],
    patch_entries: wp.array2d[wp.int32],
    patch_cursors: wp.array2d[wp.int32],
    patch_positions: wp.array2d[wp.vec3],
    out_rows: wp.array2d[wp.int32],
    out_counts: wp.array[wp.int32],
    out_overflow: wp.array[wp.int32],
    out_listed: wp.array[wp.int32],
    out_n_listed: wp.array[wp.int32],
) -> None:
    # ``query_certified_balls`` for the geodesic walk, whose test is a vertex's own distance: a ball
    # is the walk's wherever it does not meet the patch's cut (``bfs.truncated_patch_collect``), so
    # 11-17 % of the sources of ``dragon`` and ``happy_buddha`` are left at 3 % of their diagonals
    # where the certificate of path lengths left 60 %. Those, and a source short of ``min_count``,
    # are listed. For smaller balls ``query_geodesic_ball_collect_patches`` is the faster form.
    block, lane = wp.tid()
    i, size = truncated_patch_source(
        lane,
        vertices,
        adj_offsets,
        adj_columns,
        radius,
        chunk_start + block * wp.block_dim(),
        chunk_end,
        order,
        patch_tables[block],
        patch_members[block],
        patch_rows[block],
        patch_entries[block],
        patch_cursors[block],
        patch_positions[block],
    )
    if i < 0:
        return
    count = wp.int32(-1)
    clipped = wp.bool(False)
    if size >= 0:
        count, clipped = kernel_bfs.truncated_patch_collect(
            i,
            radius,
            patch_tables[block],
            patch_members[block],
            patch_positions[block],
            patch_rows[block],
            patch_entries[block],
            out_rows[i - chunk_start],
        )
    if count < min_count:
        count = wp.int32(-1)
    store_or_list_ball(i, count, clipped, out_counts, out_overflow, out_listed, out_n_listed)


@wp.kernel(enable_backward=False)
def query_geodesic_ball_collect(
    vertices: wp.array[wp.vec3],
    adj_offsets: wp.array[wp.int32],
    adj_columns: wp.array[wp.int32],
    radius: wp.float32,
    min_count: wp.int32,
    chunk_start: wp.int32,
    listed: wp.array[wp.int32],
    listed_lanes: wp.int32,
    queue_pool: wp.array2d[wp.int32],
    visited_pool: wp.array2d[wp.int32],
    ext_dist_pool: wp.array2d[wp.float32],
    ext_idx_pool: wp.array2d[wp.int32],
    visited_tag: wp.int32,
    visited_tag_mask: wp.int32,
    out_counts: wp.array[wp.int32],
    out_overflow: wp.array[wp.int32],
) -> None:
    # Scratch lives in wrapper-allocated global-memory pools (one row per thread of the current
    # chunk) instead of kilobytes of per-thread local arrays; each launch tags its visited entries
    # anew, so the pool reads empty without a refill (``bfs.bfs_visited_insert``). Single pass:
    # after this kernel the thread's queue row holds the collected set
    # (``queue_pool[t][:out_counts[chunk_start + t]]``) ready to gather.
    i, t = chunk_source(wp.int32(wp.tid()), chunk_start, listed, listed_lanes)
    if i < 0:
        return
    out_counts[i] = kernel_bfs.per_source_bfs_collect(
        i,
        vertices,
        adj_offsets,
        adj_columns,
        radius,
        min_count,
        queue_pool[i - chunk_start],
        visited_pool[t],
        ext_dist_pool[t],
        ext_idx_pool[t],
        visited_tag,
        visited_tag_mask,
        out_overflow,
    )


# Its own module: a launch's block width is a compile-time parameter of the module launched.
@wp.kernel(module="unique", enable_backward=False)
def query_geodesic_ball_collect_patches(
    vertices: wp.array[wp.vec3],
    adj_offsets: wp.array[wp.int32],
    adj_columns: wp.array[wp.int32],
    radius: wp.float32,
    min_count: wp.int32,
    chunk_start: wp.int32,
    chunk_end: wp.int32,
    order: wp.array[wp.int32],
    patch_tables: wp.array2d[wp.int32],
    patch_members: wp.array2d[wp.int32],
    patch_rows: wp.array2d[wp.int32],
    patch_entries: wp.array2d[wp.int32],
    patch_cursors: wp.array2d[wp.int32],
    queue_pool: wp.array2d[wp.int32],
    visited_pool: wp.array2d[wp.int32],
    ext_dist_pool: wp.array2d[wp.float32],
    ext_idx_pool: wp.array2d[wp.int32],
    visited_tag: wp.int32,
    visited_tag_mask: wp.int32,
    out_counts: wp.array[wp.int32],
    out_overflow: wp.array[wp.int32],
) -> None:
    # ``query_geodesic_ball_collect`` for a block of sources near each other, tiled: the lanes
    # gather the graph around them once (``bfs.shared_patch_build``) and each walks its ball over
    # that copy, a bit a vertex in place of the visited row. The plain walk reads the graph and a
    # table row of 4 KB for every source, ~290 MB a chunk against an L2 of 96; here the 32 sources
    # read what one does. ``order`` lists each chunk's sources along a Hilbert curve, and every
    # source still fills its own row, entry for entry the plain walk's. A block whose sources share
    # no patch, or a source short of ``min_count``, takes the plain walk.
    block, lane = wp.tid()
    position = chunk_start + block * wp.block_dim() + lane
    i = wp.int32(-1)
    if position < chunk_end:
        i = order[position]
    size = kernel_bfs.shared_patch_build(
        i,
        lane,
        wp.bool(False),
        vertices,
        adj_offsets,
        adj_columns,
        radius,
        patch_tables[block],
        patch_members[block],
        patch_rows[block],
        patch_entries[block],
        patch_cursors[block],
    )
    if i < 0:
        return
    t = i - chunk_start
    count = wp.int32(-1)
    clipped = wp.bool(False)
    if size >= 0:
        count, clipped = kernel_bfs.shared_patch_collect(
            i,
            vertices,
            radius,
            size,
            patch_members[block],
            patch_rows[block],
            patch_entries[block],
            queue_pool[t],
        )
    if count < min_count or size < 0:
        count = kernel_bfs.per_source_bfs_collect(
            i,
            vertices,
            adj_offsets,
            adj_columns,
            radius,
            min_count,
            queue_pool[t],
            visited_pool[t],
            ext_dist_pool[t],
            ext_idx_pool[t],
            visited_tag,
            visited_tag_mask,
            out_overflow,
        )
    elif clipped:
        wp.atomic_add(out_overflow, 0, 1)
    out_counts[i] = count


@wp.kernel
def order_chunk_keys(
    chunk: wp.int32, order: wp.array[wp.int32], out_keys: wp.array[wp.int32]
) -> None:
    # The chunk of ``chunk`` consecutive indices each entry of ``order`` falls in, the key a stable
    # sort groups them by.
    i = wp.int32(wp.tid())
    out_keys[i] = order[i] // chunk


@wp.kernel
def gather_queue_rows(
    queue_pool: wp.array2d[wp.int32],
    counts: wp.array[wp.int32],
    local_offsets: wp.array[wp.int32],
    chunk_start: wp.int32,
    out_flat: wp.array[wp.int32],
) -> None:
    # Compact the chunk's queue rows into its flat CSR buffer. Adjacent j threads read one
    # queue row and write one out_flat segment contiguously (coalesced on both sides).
    # ``counts`` is the global per-source array (indexed at chunk_start + t); ``local_offsets``
    # is the chunk-local exclusive scan of this chunk's counts.
    t, j = wp.tid()
    if j >= counts[chunk_start + t]:
        return
    out_flat[local_offsets[t] + j] = queue_pool[t, j]


# Capacity of the open-addressing table that holds the edge-path ball's vertices and distances:
# twice the row's, so the table is at most half full.
EDGE_PATH_HASH_CAPACITY = 2 * kernel_bfs.PER_SOURCE_MAX_NEIGHBORS


@wp.func
def edge_path_queued_key(vertex: wp.int32) -> wp.int32:
    # The key a queued vertex's slot holds: ``-vertex - 2``, below the empty slot's ``-1``, so a
    # probe tells empty, settled and queued apart from the key alone. Its own inverse.
    return -vertex - wp.int32(2)


@wp.func
def edge_path_relax(
    neighbor: wp.int32,
    reach: wp.float32,
    radius: wp.float32,
    home: wp.int32,
    entry: wp.vec2i,
    head: wp.int32,
    row: wp.array[wp.int32],
    pending: wp.array[wp.int32],
    table: wp.array[wp.vec2i],
    queued: wp.int32,
    count: wp.int32,
) -> tuple[wp.int32, wp.int32, wp.bool]:
    # One edge of the walk of ``query_edge_path_ball_collect``: a path of length ``reach`` to
    # ``neighbor``, whose probe starts at slot ``home``, read as ``entry`` with the row's other
    # entries. Returns the updated ``(queued, count)`` and whether the row had no room for it.
    if reach > radius:
        return queued, count, wp.bool(False)
    mask = table.shape[0] - 1
    capacity = row.shape[0]
    waiting = edge_path_queued_key(neighbor)
    slot = home
    found = entry
    while found[0] != neighbor and found[0] != waiting:
        if found[0] == wp.int32(-1):
            # An edge relaxed since ``entry`` was read may have taken the empty slot.
            found = table[slot]
            if found[0] == wp.int32(-1):
                break
        else:
            slot = kernel_grouping.next_slot(slot, mask)
            found = table[slot]
    push = wp.bool(True)
    if found[0] != wp.int32(-1):
        if reach >= wp.cast(found[1], wp.float32):
            return queued, count, wp.bool(False)
        push = found[0] == neighbor
    elif count < capacity:
        row[count] = neighbor
        count += wp.int32(1)
    else:
        return queued, count, wp.bool(True)
    table[slot] = wp.vec2i(waiting, wp.cast(reach, wp.int32))
    if push:
        tail = head + queued
        pending[wp.where(tail >= capacity, tail - capacity, tail)] = slot
        queued += wp.int32(1)
    return queued, count, wp.bool(False)


@wp.kernel
def query_edge_path_ball_collect(
    positions: wp.array[wp.vec3],
    adj_offsets: wp.array[wp.int32],
    adj_columns: wp.array[wp.int32],
    radius: wp.float32,
    chunk_start: wp.int32,
    listed: wp.array[wp.int32],
    listed_lanes: wp.int32,
    rows: wp.array2d[wp.int32],
    pending_pool: wp.array2d[wp.int32],
    table_pool: wp.array2d[wp.vec2i],
    out_counts: wp.array[wp.int32],
    out_overflow: wp.array[wp.int32],
) -> None:
    # One chunk of edge-path balls, in ``query_geodesic_ball_collect``'s layout: thread ``t``'s row
    # of ``rows`` holds source ``chunk_start + t``'s ball, ``out_counts`` its size. The two differ
    # by the ball (a breadth-first walk inside a Euclidean ball there, shortest paths here).
    #
    # The ball is every vertex whose shortest path along edges from ``i`` -- edge lengths summed in
    # ``float32`` from the source outward -- is at most ``radius``, inclusive. Label correcting in
    # first-in first-out order: a vertex whose distance falls is queued again unless it is queued
    # already, so the walk ends at the distances no edge can lower, which are the shortest-path
    # ones (a rounded ``d + length`` is never below ``d`` and rises with it, so the float sums keep
    # the order a settle-by-distance walk relies on). Only a distance within the radius is recorded
    # and a recorded one only falls, so ``row[:count]`` is exactly the ball, in discovery order.
    #
    # ``table`` is an open-addressing table of ``(key, distance bits)`` pairs, so one read answers a
    # probe: the key is the vertex, or ``edge_path_queued_key`` of it while the vertex waits in
    # ``pending``, a ring of table slots (a vertex is queued at most once at a time, so the ring
    # never holds more than the row). Every relaxation probes, so the probe's dependent reads are
    # the walk's cost, and a row is taken four entries a step (``array.row_chunk_entries``) with
    # each entry's position and first probe read together: 0.77-0.95x an entry a step on CUDA, par
    # on the CPU. Homing 4, 8 or 16 consecutive vertices in one cache line lost up to 2.6x: the
    # runs of taken slots grow faster than the lines read fall.
    #
    # ``table`` arrives with every key ``-1``. A ball past the row's capacity keeps its
    # first-discovered vertices and adds one to ``out_overflow``. The walk stops at the first vertex
    # it has no room for, since the row is final from there on: on ``dragon`` at 3 % of its diagonal
    # nearly every ball is clipped, and correcting the distances of a full row was 30 % of the call.
    i, t = chunk_source(wp.int32(wp.tid()), chunk_start, listed, listed_lanes)
    if i < 0:
        return
    row = rows[i - chunk_start]
    pending = pending_pool[t]
    table = table_pool[t]
    capacity = row.shape[0]
    mask = table.shape[0] - 1
    home = kernel_grouping.hash_slot(i, mask)
    table[home] = wp.vec2i(edge_path_queued_key(i), wp.cast(wp.float32(0.0), wp.int32))
    row[0] = i
    pending[0] = home
    head = wp.int32(0)
    queued = wp.int32(1)
    count = wp.int32(1)
    clipped = wp.bool(False)
    while queued > 0 and not clipped:
        popped = pending[head]
        head = wp.where(head + 1 == capacity, wp.int32(0), head + 1)
        queued -= wp.int32(1)
        entry = table[popped]
        source = edge_path_queued_key(entry[0])
        table[popped] = wp.vec2i(source, entry[1])
        distance = wp.cast(entry[1], wp.float32)
        origin = positions[source]
        end = adj_offsets[source + 1]
        for k in range(adj_offsets[source], end, 4):
            ring = row_chunk_entries(adj_columns, k, end)
            p0 = positions[ring[0]]
            p1 = positions[ring[1]]
            p2 = positions[ring[2]]
            p3 = positions[ring[3]]
            homes = wp.vec4i(
                kernel_grouping.hash_slot(ring[0], mask),
                kernel_grouping.hash_slot(ring[1], mask),
                kernel_grouping.hash_slot(ring[2], mask),
                kernel_grouping.hash_slot(ring[3], mask),
            )
            e0 = table[homes[0]]
            e1 = table[homes[1]]
            e2 = table[homes[2]]
            e3 = table[homes[3]]
            queued, count, clipped = edge_path_relax(
                ring[0], distance + wp.length(p0 - origin), radius, homes[0], e0,
                head, row, pending, table, queued, count,
            )  # fmt: skip
            if k + 1 < end and not clipped:
                queued, count, clipped = edge_path_relax(
                    ring[1], distance + wp.length(p1 - origin), radius, homes[1], e1,
                    head, row, pending, table, queued, count,
                )  # fmt: skip
            if k + 2 < end and not clipped:
                queued, count, clipped = edge_path_relax(
                    ring[2], distance + wp.length(p2 - origin), radius, homes[2], e2,
                    head, row, pending, table, queued, count,
                )  # fmt: skip
            if k + 3 < end and not clipped:
                queued, count, clipped = edge_path_relax(
                    ring[3], distance + wp.length(p3 - origin), radius, homes[3], e3,
                    head, row, pending, table, queued, count,
                )  # fmt: skip
            if clipped:
                break
    if clipped:
        wp.atomic_add(out_overflow, 0, 1)
    out_counts[i] = count


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (TILE_1D,))
    for table in (
        _HASHGRID_NEAREST_ROW_KERNELS,
        _BVH_NEAREST_ROW_KERNELS,
        _BVH_NEAREST_PER_ROW_KERNELS,
        _BVH_DEFERRED_ROW_KERNELS,
    ):
        for row_size, kernel in table.items():
            if row_size in KNN_NARROW_ROW_BUCKETS:
                declare_block_dims(kernel, (KNN_NARROW_ROW_BLOCK_DIM,))
    for kernel in _SHARED_NEAREST_ROW_KERNELS.values():
        declare_block_dims(kernel, (SHARED_NEAREST_BLOCK_DIM,))
    declare_block_dims(query_ball_count_tiled, (TILED_BALL_WALK_BLOCK_DIM,))
    for kernel in (
        query_ball_count_together,
        query_ball_sum_together,
        query_ball_neighbors_together,
    ):
        declare_block_dims(kernel, (WARP_BALL_BLOCK_DIM,))
    declare_block_dims(query_geodesic_ball_collect_patches, (kernel_bfs.PATCH_SOURCES,))
    declare_block_dims(query_certified_balls, (kernel_bfs.CERTIFIED_SOURCES,))
    declare_block_dims(query_truncated_balls, (kernel_bfs.CERTIFIED_SOURCES,))
    declare_block_dims(query_nearest_by_descent, (DESCENT_WIDE_BLOCK_DIM,))


_declare_block_dims()
