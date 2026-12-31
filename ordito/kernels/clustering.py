"""
Kernels for clustering (``ordito/clustering.py``): k-means, k-means++ and DBSCAN.

k-means runs as e-means, o-means or Lloyd's iteration; its k-means++ seeding is ``draw_seed`` and
``seed_distances``, and DBSCAN is the last section.

Points are the rows of an ``(n, d)`` array (a ``wp.vec3`` cloud is viewed as ``(n, 3)``
``float32`` rows), centroids the rows of a ``(k, d)`` array of the same dtype. Every training
method is a sequence of **steps**, one batch of rows each, run as the same few launches:

1. an assignment of the batch's rows to their nearest centroid that scatters each row into its
   centroid's sums and member count in the same pass (``assign_batch``, exact; or the two-level
   ``probe_cells`` / ``scan_cells`` / ``scatter_batch`` of o-means);
2. an update of every centroid from those sums (``update_centroids``), which also adds them to the
   closing sums the final centroids are formed from;
3. every few steps, a split of busy centroids into the dead ones (``revival_candidates``, a sort of
   the donors' keys, ``split_centroids``).

Lloyd's iteration is the one-step schedule over every row in order with a step size of one; e-means
(Bessa et al. 2026, "E-Means: Scaling Laws for Mini-Batch K-Means") is mini-batches of shuffled rows
with an exponential moving average whose step follows a cosine schedule. A step reads its batch
(first position, row count, epoch) and its two weights (EMA step, closing weight) from row
``step`` of the step tables.

An epoch's shuffle is a keyed pseudo-random permutation computed where a row is read
(``shuffled_position``, a Feistel network cycle-walked into ``[0, n)``), so no permutation is
stored, sorted or uploaded. Spectral clustering is Lloyd's iteration from k-means++ seeds over the
eigenvectors read as a transposed ``(n, k)`` view, so it has no kernel of its own.
"""

from typing import NamedTuple

import warp as wp

from ordito.constants import INT32_MAX_CONSTANT
from ordito.kernels.algorithms.connected_components import ecl_hook_edge, find_representative
from ordito.kernels.array import (
    LOOP_CONDITION,
    LOOP_PROGRESS,
    LOOP_ROUND,
    OverloadTable,
    append_slot_if,
    binary_search_index,
    binary_search_index_left,
    declare_block_dims,
    popcount32,
)
from ordito.kernels.neighbors import (
    WARP_BALL_BLOCK_DIM,
    WARP_BALL_POINTS,
    in_ball,
    shared_ball_point,
    warp_ball_box,
    warp_ball_fill,
    warp_ball_item,
)
from ordito.kernels.predicates import float_inf
from ordito.kernels.reduce import (
    GroupSumPass,
    block_argmin,
    block_max,
    block_min,
    block_sum,
    copy_slot,
    group_sum_adding_pass,
    group_sum_power,
    peer_counted_add,
    sync_block,
    take_read_group_sum,
    warp_ballot,
    warp_min,
)
from ordito.kernels.scatter import ARRIVAL_POOL_PEERS, scatter_add

wp.set_module_options({"enable_backward": False})

# Columns of the ``(n_steps, STEP_COLUMNS)`` int32 step table: the batch is positions
# ``[start, start + count)`` of epoch ``epoch``'s permutation.
STEP_START = wp.int32(0)
STEP_COUNT = wp.int32(1)
STEP_EPOCH = wp.int32(2)
STEP_COLUMNS = 3
# Columns of the ``(n_steps, WEIGHT_COLUMNS)`` float64 weight table: the EMA step ``alpha`` (one
# for Lloyd's update) and the weight of the step's sums in the closing sums (zero for none).
WEIGHT_ALPHA = wp.int32(0)
WEIGHT_CLOSE = wp.int32(1)
WEIGHT_COLUMNS = 2

# The state word: ``kernels/array.py``'s loop slots (Lloyd's device-side loop), then the pair count
# of the last revival check, the progress of the last finished Lloyd round (which tells a loop
# that settled on its last allowed round from one that ran out of rounds, once ``loop_advance`` has
# re-armed the flag), and the step base: every kernel taking a ``step`` reads row ``step`` plus the
# base (``step_index``), zero but in e-means' replayed step groups (``advance_step_group``).
STATE_PAIRS = wp.int32(3)
STATE_LAST_PROGRESS = wp.int32(4)
STATE_STEP_BASE = wp.int32(5)
STATE_SIZE = 6

# Feistel rounds of the shuffle. Four make a balanced Feistel network a pseudo-random permutation
# (Luby-Rackoff); two more keep the hash's low bits from showing through on small domains.
FEISTEL_ROUNDS = 6


@wp.func
def shuffled_position(
    position: wp.int32, n: wp.int32, half_bits: wp.int32, key: wp.int32
) -> wp.int32:
    # Position ``position`` of the keyed permutation of ``[0, n)``: a balanced Feistel network on
    # ``2 * half_bits`` bits (``4**half_bits >= n``, so fewer than four walks are expected), its
    # output fed back in until it lands below ``n`` (cycle walking, which keeps it a bijection of
    # ``[0, n)``). A negative ``half_bits`` is the identity: Lloyd's rows in order. Integer
    # arithmetic only, so both devices permute alike.
    if half_bits < 0:
        return position
    mask = wp.uint32((1 << half_bits) - 1)
    shift = wp.uint32(half_bits)
    bound = wp.uint32(n)
    x = wp.uint32(position)
    walking = wp.int32(1)
    while walking != 0:
        left = x >> shift
        right = x & mask
        for r in range(FEISTEL_ROUNDS):
            mixed = wp.rand_init(key + r, wp.int32(right)) & mask
            carried = right
            right = left ^ mixed
            left = carried
        x = (left << shift) | right
        if x < bound:
            walking = 0
    return wp.int32(x)


@wp.func
def epoch_key(seed: wp.int32, epoch: wp.int32) -> wp.int32:
    # The permutation key of epoch ``epoch`` (``-1`` draws the initial centroids).
    return wp.int32(wp.rand_init(seed, epoch + 1) >> wp.uint32(1))


@wp.kernel
def initial_rows(
    points: wp.array2d[wp.Float],
    seed: wp.int32,
    half_bits: wp.int32,
    out_centroids: wp.array2d[wp.Float],
) -> None:
    # Centroid ``j`` starts at the row in position ``j`` of a permutation of the rows: ``k``
    # distinct rows drawn uniformly, every row when ``k == n``. One thread a coordinate.
    j, c = wp.tid()
    n = points.shape[0]
    row = shuffled_position(j, n, half_bits, epoch_key(seed, -1))
    out_centroids[j, c] = points[row, c]


@wp.func
def row_square_distance(
    points: wp.array2d[wp.Float], row: wp.int32, table: wp.array2d[wp.Float], entry: wp.int32
) -> wp.Float:
    # Squared Euclidean distance from point ``row`` to row ``entry`` of a centroid table, summed
    # over the coordinates in order: what every assignment rule here compares.
    total = points.dtype(0.0)
    for c in range(points.shape[1]):
        difference = points[row, c] - table[entry, c]
        total += difference * difference
    return total


@wp.func
def nearest_strided(
    points: wp.array2d[wp.Float],
    row: wp.int32,
    centroids: wp.array2d[wp.Float],
    first: wp.int32,
    stride: wp.int32,
) -> tuple[wp.int32, wp.Float]:
    # The centroid nearest point ``row`` among ``first, first + stride, ...`` and its squared
    # distance, the lowest index on a tie; ``(k, inf)`` when there is none. ``(0, 1)`` is the
    # exact assignment rule; a block's lanes take ``(lane, wp.block_dim())``, so a warp reads
    # consecutive centroids, and ``reduce.block_argmin`` keeps the lowest index of the block's
    # nearest.
    k = centroids.shape[0]
    best = k
    best_distance = float_inf(points[row, 0])
    if first < k:
        best = first
        best_distance = row_square_distance(points, row, centroids, first)
        for j in range(first + stride, k, stride):
            distance = row_square_distance(points, row, centroids, j)
            if distance < best_distance:
                best = j
                best_distance = distance
    return best, best_distance


@wp.kernel
def nearest_centroids(
    points: wp.array2d[wp.Float],
    centroids: wp.array2d[wp.Float],
    out_labels: wp.array[wp.int32],
    out_distances: wp.array[wp.Float],
) -> None:
    # ``cluster.nearest_centroid``: each point's nearest centroid and squared distance.
    i = wp.int32(wp.tid())
    label, distance = nearest_strided(points, i, centroids, 0, 1)
    out_labels[i] = label
    out_distances[i] = distance


@wp.kernel
def draw_seed(
    points: wp.array2d[wp.Float],
    cumulative: wp.array[wp.float32],
    fraction: wp.float32,
    first: wp.int32,
    seed_index: wp.int32,
    out_centroids: wp.array2d[wp.Float],
) -> None:
    # k-means++'s seed ``seed_index`` becomes a point: point ``first`` when it is not negative (the
    # uniform first draw, made on the host), else the point whose share of the inclusive weight
    # scan holds ``fraction`` of the total, a draw in proportion to the weights made on the device
    # so no seed is read back. A total of zero (every point on a seed already) draws the last
    # point. One thread: the draw and its coordinates.
    chosen = first
    if first < 0:
        n = cumulative.shape[0]
        chosen = wp.min(binary_search_index(cumulative, fraction * cumulative[n - 1]), n - 1)
    for c in range(points.shape[1]):
        out_centroids[seed_index, c] = points[chosen, c]


@wp.kernel
def seed_distances(
    points: wp.array2d[wp.Float],
    centroids: wp.array2d[wp.Float],
    seed_index: wp.int32,
    first: wp.int32,
    out_distance: wp.array[wp.float32],
) -> None:
    # k-means++'s weight: each point's squared distance to its nearest seed so far, lowered by seed
    # ``seed_index`` (set outright for the first). ``float32``: the weights only steer the draws,
    # and their scan is then reproducible (``_launch.array_scan``).
    v = wp.int32(wp.tid())
    distance = wp.float32(row_square_distance(points, v, centroids, seed_index))
    if first == 0:
        distance = wp.min(distance, out_distance[v])
    out_distance[v] = distance


# Lanes of ``plusplus_block``, keyed on the cloud's coordinates (``n d``): the widest above
# ``PLUSPLUS_BLOCK_LARGE_FROM``. Against 512 lanes (RTX 5090, 2026-11-29): 1 024 cost 1.06x at
# 2.5 k points, d = 3, and 1.27x at 500, and took 0.72-0.91x from 15 k coordinates; 256 lanes cost
# 1.2-1.4x and 64 lanes 1.5-3.7x.
PLUSPLUS_BLOCK_SMALL = 512
PLUSPLUS_BLOCK_LARGE = 1024
PLUSPLUS_BLOCK_LARGE_FROM = 1 << 13


@wp.kernel(module="unique")
def plusplus_block(
    points: wp.array2d[wp.Float],
    fractions: wp.array[wp.float32],
    first: wp.int32,
    distance: wp.array[wp.float32],
    out_centroids: wp.array2d[wp.Float],
) -> None:
    # Every k-means++ seed in one block: ``draw_seed`` and ``seed_distances`` round by round, with
    # the weights' scan folded in. Lane ``l`` owns the contiguous points ``[start, stop)``; a round
    # lowers each one's weight (``distance``, scratch) by the last seed and sums them in order, an
    # exclusive scan of the lanes' sums gives each lane its prefix, and the weight scan is
    # ``prefix + (the lane's running sum)``. The seed is the first point whose scan exceeds
    # ``fractions[s]`` of the total (``draw_seed``'s ``binary_search_index``, the last point when
    # none does): the lane whose prefix is already past the target offers its first point, the lane
    # whose run crosses it walks its points again, and ``block_min`` keeps the first offer, which
    # also broadcasts it. Every lane runs every round's reductions, which are its barriers. On the
    # CPU device one lane owns every point, so the scan is ``array_scan``'s sequential one and the
    # draws are the launch-a-round form's exactly; on CUDA it rounds by the lanes' split, the same
    # whatever the deterministic setting. Its own module (``module="unique"``), launched at the
    # ``PLUSPLUS_BLOCK_*`` widths.
    _, lane = wp.tid()
    n = points.shape[0]
    lanes = wp.block_dim()
    chunk = (n + lanes - 1) // lanes
    start = wp.min(lane * chunk, n)
    stop = wp.min(start + chunk, n)
    chosen = first
    for s in range(out_centroids.shape[0]):
        if s > 0:
            partial = wp.float32(0.0)
            for i in range(start, stop):
                weight = wp.float32(row_square_distance(points, i, points, chosen))
                if s > 1:
                    weight = wp.min(weight, distance[i])
                distance[i] = weight
                partial += weight
            prefix = wp.untile(wp.tile_scan_exclusive(wp.tile(partial)))
            target = fractions[s] * block_sum(partial)
            offer = n
            if start < stop:
                if prefix > target:
                    offer = start
                elif prefix + partial > target:
                    running = wp.float32(0.0)
                    for i in range(start, stop):
                        running += distance[i]
                        if prefix + running > target:
                            offer = i
                            break
            chosen = wp.min(block_min(offer), n - 1)
        if lane == 0:
            for c in range(points.shape[1]):
                out_centroids[s, c] = points[chosen, c]


@wp.func
def step_index(step: wp.int32, state: wp.array[wp.int32]) -> wp.int32:
    # The step a launch runs: its ``step`` argument past the state's step base. A step issued from
    # the host carries its index with a zero base; a launch replayed in e-means' step groups
    # carries its place in the group, the base counting the groups done.
    return state[STATE_STEP_BASE] + step


@wp.kernel
def advance_step_group(group: wp.int32, last: wp.int32, out_state: wp.array[wp.int32]) -> None:
    # dim=1. Close a replayed group of ``group`` e-means steps: move the step base past them, and
    # run another group while it ends by step ``last``.
    base = out_state[STATE_STEP_BASE] + group
    out_state[STATE_STEP_BASE] = base
    out_state[LOOP_CONDITION] = wp.where(base + group <= last, 1, 0)


@wp.func
def batch_row(
    steps: wp.array2d[wp.int32],
    step: wp.int32,
    t: wp.int32,
    n: wp.int32,
    seed: wp.int32,
    half_bits: wp.int32,
) -> wp.int32:
    # The row of a step's ``t``-th batch slot: its position in the epoch's permutation.
    epoch = steps[step, STEP_EPOCH]
    return shuffled_position(steps[step, STEP_START] + t, n, half_bits, epoch_key(seed, epoch))


@wp.func
def step_half(step: wp.int32, state: wp.array[wp.int32]) -> wp.int32:
    # Which half of the member counts and masses a step reads: they alternate by the step's parity
    # (an e-means step, its index; a Lloyd round, the loop's round), so a step's update reads one
    # half while it writes the other and clears the counts the step before read.
    return (step + state[LOOP_ROUND]) % 2


@wp.func
def commit_row(
    points: wp.array2d[wp.Float],
    row: wp.int32,
    label: wp.int32,
    k: wp.int32,
    item: wp.int32,
    half: wp.int32,
    capture: wp.int32,
    sums: GroupSumPass,
    out_sums: wp.array[wp.float64],
    out_counts: wp.array[wp.int32],
    out_labels: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
):
    # The scatter every assignment ends in: point ``row``'s coordinates added to its centroid's
    # sums (slot ``label * d + c``) and a 1 to its member count in half ``half``, and, in a
    # captured epoch, its label recorded, raising the progress flag when it moved (Lloyd's
    # stopping test). A centroid's slots are hot across the launch where the centroids are few, so
    # a warp's peers pool, and each slot and count is kept in the copies the buffers' sizes give
    # (``reduce.copy_slot``, a warp of items ``item`` adding into one): ``update_centroids`` adds a
    # centroid's copies in copy order. Declined, for spectral clustering's Lloyd rounds (eight
    # clusters, 2026-11-28): a centroid sum by chunks of points, then over the chunks in order
    # (reproducible whatever the setting, no atomic), which read ``K (K + 1) n`` labels a round in
    # two latency-bound serial launches; the scatter reads ``(K + 1) n`` terms in the pass that
    # assigns them, 0.39-0.52x off and 0.48-0.57x on (RTX 5090, 2.5 k-164 k vertices; 0.86x on
    # with the 164 k vertices scrambled), 0.56x / 0.74x on the CPU. Copies against 16, a round
    # off / on, 164 k scrambled vertices: one copy 1.81x / 5.10x (pooling peers leaves ~370 k
    # ``float64`` atomics on 72 addresses), 4 copies 1.18x / 1.58x, 32 at par.
    d = points.shape[1]
    copies = out_counts.shape[0] // (2 * k)
    for c in range(d):
        slot = copy_slot(label * d + c, k * d, copies, item)
        scatter_add(out_sums, sums, slot, wp.float64(points[row, c]), ARRIVAL_POOL_PEERS)
    if group_sum_adding_pass(sums) != 0:
        peer_counted_add(out_counts, half * copies * k + copy_slot(label, k, copies, item))
        if capture != 0 and out_labels[row] != label:
            out_labels[row] = label
            out_state[LOOP_PROGRESS] = 1


@wp.func
def commit_step_row(
    points: wp.array2d[wp.Float],
    steps: wp.array2d[wp.int32],
    step: wp.int32,
    capture_epoch: wp.int32,
    row: wp.int32,
    label: wp.int32,
    k: wp.int32,
    item: wp.int32,
    sums: GroupSumPass,
    out_sums: wp.array[wp.float64],
    out_counts: wp.array[wp.int32],
    out_labels: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
):
    # ``commit_row`` for a step's batch slot ``item``: into the step's half, the label recorded
    # when the step's epoch is the captured one.
    capture = wp.where(steps[step, STEP_EPOCH] == capture_epoch, 1, 0)
    half = step_half(step, out_state)
    commit_row(
        points,
        row,
        label,
        k,
        item,
        half,
        capture,
        sums,
        out_sums,
        out_counts,
        out_labels,
        out_state,
    )


@wp.kernel
def assign_batch(
    points: wp.array2d[wp.Float],
    centroids: wp.array2d[wp.Float],
    steps: wp.array2d[wp.int32],
    step: wp.int32,
    seed: wp.int32,
    half_bits: wp.int32,
    capture_epoch: wp.int32,
    sums: GroupSumPass,
    out_sums: wp.array[wp.float64],
    out_counts: wp.array[wp.int32],
    out_labels: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # One step's exact assignment, a thread a batch slot: the slot's row takes its nearest centroid
    # and is committed to it (``commit_row``). Launched at the largest batch; slots past this
    # step's row count return. ``assign_batch_lanes`` is the same step a warp a slot.
    t = wp.int32(wp.tid())
    current = step_index(step, out_state)
    if t >= steps[current, STEP_COUNT]:
        return
    row = batch_row(steps, current, t, points.shape[0], seed, half_bits)
    label, _ = nearest_strided(points, row, centroids, 0, 1)
    k = centroids.shape[0]
    commit_step_row(
        points, steps, current, capture_epoch, row, label, k, t,
        sums, out_sums, out_counts, out_labels, out_state,
    )  # fmt: skip


# Lanes of ``assign_batch_lanes``: a warp a batch slot, or a wider block (``ASSIGN_BATCH_LANES``,
# one kernel a width) where few slots walk many centroids (``clustering._assign_lanes``).
ASSIGN_LANES = 32
ASSIGN_LANE_WIDTHS = (32, 64, 128, 256)


@wp.kernel(module="unique")
def assign_batch_lanes(
    points: wp.array2d[wp.Float],
    centroids: wp.array2d[wp.Float],
    steps: wp.array2d[wp.int32],
    step: wp.int32,
    seed: wp.int32,
    half_bits: wp.int32,
    capture_epoch: wp.int32,
    sums: GroupSumPass,
    out_sums: wp.array[wp.float64],
    out_counts: wp.array[wp.int32],
    out_labels: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # ``assign_batch`` a block a batch slot, for a batch too small to fill the device: the lanes
    # take every ``wp.block_dim()``-th centroid, ``reduce.block_argmin`` keeps the nearest (the
    # lowest index on a tie, as the serial rule), and lane 0 commits. A slot past the step's row
    # count returns whole, so every lane of a working block reaches the reduction. Its own module
    # (``module="unique"``), launched at ``ASSIGN_LANES``; ``ASSIGN_LANE_KERNELS`` holds a copy a
    # wider width, each in a module of its own.
    # Device time (RTX 5090, ``float32``, 2026-11-29). Against the generic ``assign_batch``:
    # e-means' batches of 32-4 096 points 0.02-0.94x over d = 3-64 and k = 8-1 024, the thread a
    # point waiting on k d dependent loads with the device mostly idle; on 16 384-32 768-point
    # batches a win from 32 centroids (0.20-0.88x) and a loss below (k = 4: 3.0-4.8x). Against the
    # register-row ``ASSIGN_BATCH_ROWS`` (d = 3-64): from 32 centroids 0.19-0.72x up to 8 192
    # points (d = 3, k = 32 excepted: 1.43x at 8 192), 0.54-1.23x at 16 384, 0.98-2.43x at 32 768;
    # with 4 centroids 0.70-0.76x on batches of 32-256 points, 0.94-1.28x at 2 048 and 1.3-8.2x
    # from 4 096. Hence ``clustering._assigns_by_warp``'s thresholds.
    # Wider blocks (RTX 5090, 2026-11-29, one launch's device time replayed from a graph, another
    # job on the GPU): where few slots walk many centroids the walk is the cost, k = 1 024 on 32
    # points 10.2 -> 4.4 us at 256 lanes (d = 3), 30.2 -> 9.7 us (d = 16), k = 4 096 on 512 points
    # 49 -> 8.4 us; on 2 048-8 192 points the grid is already full and wider loses (d = 3,
    # k = 256 on 2 048: 5.6 us at 32 lanes, 6.5 at 64, 10.5 at 256), but for d = 3 64 lanes still
    # wins from k = 1 024 on 2 048 points (10.8 -> 9.2 us) and k = 4 096 on 8 192 (118 -> 86 us).
    # Hence ``clustering._assign_lanes``.
    t, lane = wp.tid()
    current = step_index(step, out_state)
    if t >= steps[current, STEP_COUNT]:
        return
    row = batch_row(steps, current, t, points.shape[0], seed, half_bits)
    label, distance = nearest_strided(points, row, centroids, lane, wp.block_dim())
    _, label = block_argmin(distance, label)
    if lane == 0:
        k = centroids.shape[0]
        commit_step_row(
            points, steps, current, capture_epoch, row, wp.min(label, k - 1), k, t,
            sums, out_sums, out_counts, out_labels, out_state,
        )  # fmt: skip


def _assign_batch_lanes_at(width: int) -> wp.Kernel:
    """``assign_batch_lanes`` launched at ``width`` lanes, in a module of its own."""
    if width == ASSIGN_LANES:
        return assign_batch_lanes
    return wp.kernel(
        assign_batch_lanes.func,
        name=f"assign_batch_lanes{width}",
        enable_backward=False,
        module="unique",
    )


ASSIGN_LANE_KERNELS = {width: _assign_batch_lanes_at(width) for width in ASSIGN_LANE_WIDTHS}


@wp.func
def update_coordinate(
    sums: GroupSumPass,
    cluster_sums: wp.array[wp.float64],
    alpha: wp.float64,
    close: wp.float64,
    half: wp.int32,
    j: wp.int32,
    c: wp.int32,
    out_counts: wp.array[wp.int32],
    out_usage: wp.array[wp.float64],
    out_centroids: wp.array2d[wp.Float],
    out_close_sums: wp.array[wp.float64],
    out_close_counts: wp.array[wp.float64],
):
    # Coordinate ``c`` of centroid ``j`` in a step's update (Algorithm 1, line 8, as faiss's
    # ``_apply_statistics`` spells it): with the batch's member count ``n_j`` and sum ``s_j``, the
    # mass decays to ``(1 - alpha) N_j`` and a centroid with members takes ``N_j + alpha n_j`` and
    # moves to the batch mean by ``alpha n_j / N_j``. A step of one replaces the mass of a centroid
    # with members outright and puts it on the batch mean: Lloyd's update, an empty centroid staying
    # put. The sum is taken (left zeroed for the next step) and added, times the step's closing
    # weight, to the closing sums. Every coordinate of a centroid forms its mass from the half of
    # the counts and masses the step reads (``step_half``); coordinate 0 writes the new mass into
    # the other half and clears the counts there, which the step before read. A centroid's sums and
    # counts in copies (``commit_row``) are added in copy order.
    k = out_centroids.shape[0]
    d = out_centroids.shape[1]
    copies = out_counts.shape[0] // (2 * k)
    members = wp.int32(0)
    total = wp.float64(0.0)
    for r in range(copies):
        members += out_counts[(half * copies + r) * k + j]
        total += take_read_group_sum(cluster_sums, sums, (r * k + j) * d + c)
    one = wp.float64(1.0)
    mass = out_usage[half * k + j]
    if alpha != one:
        mass = (one - alpha) * mass
    elif members > 0:
        mass = wp.float64(0.0)
    count = wp.float64(members)
    weight = wp.float64(0.0)
    if members > 0:
        mass = mass + alpha * count
        weight = alpha * count / mass
        mean = total / count
        position = wp.float64(out_centroids[j, c])
        moved = wp.where(weight == one, mean, position + weight * (mean - position))
        out_centroids[j, c] = out_centroids.dtype(moved)
    if close > wp.float64(0.0):
        out_close_sums[j * d + c] = out_close_sums[j * d + c] + close * total
    if c == 0:
        out_usage[(1 - half) * k + j] = mass
        for r in range(copies):
            out_counts[((1 - half) * copies + r) * k + j] = 0
        if close > wp.float64(0.0):
            out_close_counts[j] = out_close_counts[j] + close * count


@wp.kernel
def update_centroids(
    sums: GroupSumPass,
    cluster_sums: wp.array[wp.float64],
    weights: wp.array2d[wp.float64],
    step: wp.int32,
    out_counts: wp.array[wp.int32],
    out_usage: wp.array[wp.float64],
    out_centroids: wp.array2d[wp.Float],
    out_close_sums: wp.array[wp.float64],
    out_close_counts: wp.array[wp.float64],
    out_state: wp.array[wp.int32],
) -> None:
    # One step's update (``update_coordinate``), a thread a centroid coordinate. Thread ``(0, 0)``
    # records the round's progress for Lloyd's loop. A thread a centroid walking its coordinates
    # was a dependent ``float64`` chain on ``k`` threads: 0.28x device time at k = 256, d = 16
    # (2026-11-29).
    j, c = wp.tid()
    current = step_index(step, out_state)
    if j == 0 and c == 0:
        out_state[STATE_LAST_PROGRESS] = out_state[LOOP_PROGRESS]
    update_coordinate(
        sums, cluster_sums, weights[current, WEIGHT_ALPHA], weights[current, WEIGHT_CLOSE],
        step_half(current, out_state), j, c,
        out_counts, out_usage, out_centroids, out_close_sums, out_close_counts,
    )  # fmt: skip


@wp.func
def revival_key(mass: wp.float64, check_seed: wp.int32, j: wp.int32) -> wp.float32:
    # Centroid ``j``'s Gumbel key at a revival check, ``log N_j - log(-log u)``, stored negated for
    # an ascending sort: the donors with the largest keys are a draw without replacement in
    # proportion to their mass (faiss's sampling). The uniform comes from the check's seed and the
    # centroid, so a check draws alike on both devices.
    rng = wp.rand_init(check_seed, j)
    uniform = wp.max(wp.float64(wp.randf(rng)), wp.float64(1.0e-300))
    return wp.float32(-(wp.log(mass) - wp.log(-wp.log(uniform))))


@wp.func
def check_seed_of(seed: wp.int32, step: wp.int32) -> wp.int32:
    # The seed of the revival check after step ``step``.
    return wp.int32(wp.rand_init(seed, step) >> wp.uint32(1))


# A non-donor's key: the largest float, after every donor in the ascending sort.
NO_DONOR_KEY = wp.float32(3.0e38)


@wp.kernel
def revival_keys(
    usage: wp.array[wp.float64],
    seed: wp.int32,
    step: wp.int32,
    out_keys: wp.array[wp.float32],
    out_state: wp.array[wp.int32],
) -> None:
    # A revival check's keys, a thread a centroid, from ``REVIVAL_KEYED_FROM`` centroids: every
    # centroid with mass gets its Gumbel key (``revival_key``) and the rest ``NO_DONOR_KEY``,
    # before ``revival_candidates`` knows which are donors; it keeps the donors' keys and sets the
    # dead centroids' to ``NO_DONOR_KEY``. In the one block the keys' three ``float64`` logs ran
    # four a lane in series at ``k = 1 024``: 27.7 us a check against 6.8 + 5.2 us (RTX 5090,
    # 2026-11-29). With fewer the candidate pass forms them itself: the extra launch cost e-means
    # 1.02-1.03x at k = 64 and did not pay at k = 384-512.
    j = wp.int32(wp.tid())
    k = usage.shape[0] // 2
    current = step_index(step, out_state)
    mass = usage[(1 - step_half(current, out_state)) * k + j]
    key = NO_DONOR_KEY
    if mass > wp.float64(0.0):
        key = revival_key(mass, check_seed_of(seed, current), j)
    out_keys[j] = key


# Lanes of the one-block revival candidate pass, and the centroids from which ``revival_keys``
# forms their keys first.
REVIVAL_LANES = 256
REVIVAL_KEYED_FROM = 4 * REVIVAL_LANES


@wp.kernel(module="unique")
def revival_candidates(
    usage: wp.array[wp.float64],
    threshold: wp.float64,
    seed: wp.int32,
    step: wp.int32,
    keyed: wp.int32,
    out_keys: wp.array[wp.float32],
    out_order: wp.array[wp.int32],
    out_dead: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # A revival check's candidates (Algorithm 1, line 9; Appendix J), one block: a centroid whose
    # mass is below ``threshold`` times the mean mass is dead, one with mass above that a donor,
    # with its Gumbel key (``revival_key``; with ``keyed``, the one ``revival_keys`` already wrote),
    # every other centroid ``NO_DONOR_KEY``. The dead are listed in index order, and the pair count
    # ``min(dead, donors)`` goes to ``STATE_PAIRS``. Each lane owns a contiguous run of centroids,
    # so the list is in order after one exclusive scan of the lanes' dead counts; a CPU block is
    # one lane, which walks them all. The masses are the half the next step reads. Its own module
    # (``module="unique"``), launched at ``REVIVAL_LANES``.
    _, lane = wp.tid()
    k = usage.shape[0] // 2
    current = step_index(step, out_state)
    base = (1 - step_half(current, out_state)) * k
    lanes = wp.block_dim()
    chunk = (k + lanes - 1) // lanes
    first = wp.min(lane * chunk, k)
    last = wp.min(first + chunk, k)
    partial = wp.float64(0.0)
    for j in range(first, last):
        partial += usage[base + j]
    total = block_sum(partial)
    limit = threshold * total / wp.float64(k)
    check_seed = check_seed_of(seed, current)
    dead = wp.int32(0)
    donors = wp.int32(0)
    for j in range(first, last):
        mass = usage[base + j]
        if mass < limit:
            dead += 1
            out_keys[j] = NO_DONOR_KEY
        elif mass > wp.float64(0.0):
            donors += 1
            if keyed == 0:
                out_keys[j] = revival_key(mass, check_seed, j)
        elif keyed == 0:
            out_keys[j] = NO_DONOR_KEY
        out_order[j] = j
    slot = wp.untile(wp.tile_scan_exclusive(wp.tile(dead)))
    for j in range(first, last):
        if usage[base + j] < limit:
            out_dead[slot] = j
            slot += 1
    dead_total = block_sum(dead)
    donor_total = block_sum(donors)
    if lane == 0:
        out_state[STATE_PAIRS] = wp.min(dead_total, donor_total)


@wp.func
def split_pair(
    donor: wp.int32,
    child: wp.int32,
    base: wp.int32,
    epsilon: wp.float64,
    split_close: wp.int32,
    out_usage: wp.array[wp.float64],
    out_centroids: wp.array2d[wp.Float],
    out_close_sums: wp.array[wp.float64],
    out_close_counts: wp.array[wp.float64],
):
    # One pair of a revival check: ``donor`` splits into itself and the dead centroid ``child``,
    # the two moved apart by a relative ``epsilon`` with alternating signs over the coordinates
    # (o-means' split), and sharing the donor's mass (in the half at ``base``, which the next step
    # reads); with ``split_close``, its closing sums and count too (the recency-weighted closing
    # mean). Two that still coincide (a zero donor) have the child's first coordinate moved off it.
    d = out_centroids.shape[1]
    distinct = wp.int32(0)
    for c in range(d):
        value = out_centroids[donor, c]
        offset = out_centroids.dtype(wp.where(c % 2 == 0, epsilon, -epsilon))
        one = out_centroids.dtype(1.0)
        low = value * (one - offset)
        high = value * (one + offset)
        out_centroids[donor, c] = low
        out_centroids[child, c] = high
        if low != high:
            distinct = 1
        if split_close != 0:
            half = wp.float64(0.5) * out_close_sums[donor * d + c]
            out_close_sums[donor * d + c] = half
            out_close_sums[child * d + c] = half
    if distinct == 0:
        out_centroids[child, 0] = out_centroids[child, 0] + out_centroids.dtype(1.0e-30)
    half_mass = wp.float64(0.5) * out_usage[base + donor]
    out_usage[base + donor] = half_mass
    out_usage[base + child] = half_mass
    if split_close != 0:
        half_count = wp.float64(0.5) * out_close_counts[donor]
        out_close_counts[donor] = half_count
        out_close_counts[child] = half_count


@wp.kernel
def split_centroids(
    order: wp.array[wp.int32],
    dead: wp.array[wp.int32],
    epsilon: wp.float64,
    split_close: wp.int32,
    step: wp.int32,
    out_usage: wp.array[wp.float64],
    out_centroids: wp.array2d[wp.Float],
    out_close_sums: wp.array[wp.float64],
    out_close_counts: wp.array[wp.float64],
    out_state: wp.array[wp.int32],
) -> None:
    # Pair ``i`` of a revival check: the donor with the ``i``-th largest key and the ``i``-th dead
    # centroid (``split_pair``). The pairs are disjoint, so no two threads write one centroid.
    i = wp.int32(wp.tid())
    if i >= out_state[STATE_PAIRS]:
        return
    base = (1 - step_half(step_index(step, out_state), out_state)) * (out_usage.shape[0] // 2)
    split_pair(
        order[i], dead[i], base, epsilon, split_close,
        out_usage, out_centroids, out_close_sums, out_close_counts,
    )  # fmt: skip


# --- o-means: the two-level assignment ------------------------------------------------------------
#
# The centroids are grouped into cells by a small k-means over the centroids themselves (each cell
# centre the mean of its centroids), and each batch row is compared with the centroids of only its
# ``nprobe`` nearest cells. The cells are kept as a member list: the centroid indices sorted by cell
# (a stable radix sort, so in index order within a cell) and the ``nlist + 1`` offsets of each
# cell's run in it.


@wp.kernel
def seed_cells(
    centroids: wp.array2d[wp.Float],
    seed: wp.int32,
    half_bits: wp.int32,
    out_cells: wp.array2d[wp.Float],
) -> None:
    # The first build's cell centres: ``nlist`` distinct centroids drawn uniformly (positions of a
    # permutation of the centroids). One thread a coordinate.
    g, c = wp.tid()
    member = shuffled_position(g, centroids.shape[0], half_bits, epoch_key(seed, -2))
    out_cells[g, c] = centroids[member, c]


@wp.kernel
def nearest_cells(
    centroids: wp.array2d[wp.Float],
    cells: wp.array2d[wp.Float],
    out_keys: wp.array[wp.int32],
    out_members: wp.array[wp.int32],
) -> None:
    # Each centroid's nearest cell centre, written as the key of the radix sort that groups the
    # centroids by cell, the centroid its payload.
    j = wp.int32(wp.tid())
    cell, _ = nearest_strided(centroids, j, cells, 0, 1)
    out_keys[j] = cell
    out_members[j] = j


@wp.kernel
def cell_offsets(sorted_cells: wp.array[wp.int32], out_offsets: wp.array[wp.int32]) -> None:
    # Offset of cell ``g``'s run in the sorted member list (``nlist + 1`` threads, the last the
    # total): the first sorted key at or above ``g``.
    g = wp.int32(wp.tid())
    out_offsets[g] = binary_search_index_left(sorted_cells, g)


@wp.kernel
def cell_means(
    centroids: wp.array2d[wp.Float],
    members: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    out_cells: wp.array2d[wp.Float],
) -> None:
    # One Lloyd update of the cell centres: each the mean of its cell's centroids, added in member
    # order (reproducible whatever the setting), an empty cell keeping its centre. One thread a
    # coordinate.
    g, c = wp.tid()
    start = offsets[g]
    stop = offsets[g + 1]
    if stop == start:
        return
    total = wp.float64(0.0)
    for m in range(start, stop):
        total += wp.float64(centroids[members[m], c])
    out_cells[g, c] = out_cells.dtype(total / wp.float64(stop - start))


# The most cells a row probes: the length of the register list ``probe_cells`` keeps them in, fully
# unrolled (the module raises ``max_unroll`` to this) so no slot is indexed at run time.
NPROBE_MAX = 32
# The list of the register-row probes when a row probes exactly this many cells (o-means' ``nprobe``
# up to 16 384 centroids): no skipped slots past ``nprobe``, and the worst entry read from the last
# slot instead of a maximum over them. Half the insertion of ``NPROBE_MAX`` slots.
NPROBE_SHORT = 16
# The packed ``(distance, label)`` key of a row that has met no centroid yet.
NO_CANDIDATE = wp.uint64(0xFFFFFFFFFFFFFFFF)


class _ProbeList(NamedTuple):
    """A probe list of one length: its distance and cell vector types and its bucket appends."""

    distances: type
    cells: type
    append: wp.Function


def _probe_list(length: int) -> _ProbeList:
    """Generate the probe list of ``length`` slots, a compile-time constant."""
    distances_type = wp.types.vector(length=length, dtype=wp.float32)
    cells_type = wp.types.vector(length=length, dtype=wp.int32)

    def _append(
        top_cell: wp.ref[cells_type],
        t: wp.int32,
        out_bucket_counts: wp.array[wp.int32],
        out_buckets: wp.array[wp.int32],
    ) -> None:
        # Append batch slot ``t`` to the bucket of each cell of its list (bucket ``g`` is
        # ``out_buckets[g * capacity : (g + 1) * capacity]``, one slot a batch row; a ``-1`` slot
        # holds no cell), consuming the list. The warp walks the union of its lanes' cells in
        # increasing order (``warp_min``), and the lanes listing each cell take their slots with one
        # ballot and one atomic (``append_slot_if``); each thread walks its own cells on the CPU.
        # An atomic an append was 2 M a step on 32 counters at d = 3, n = 2 M, k = 4 096, 85 % of
        # the probe; this form takes that probe to 0.24x (32-slot list: 0.29x; ``__match_any_sync``
        # peers at each list slot: 0.47x, a lane's s-th cell seldom being its neighbours').
        capacity = out_buckets.shape[0] // out_bucket_counts.shape[0]
        for s in range(length):
            top_cell[s] = wp.where(top_cell[s] < 0, INT32_MAX_CONSTANT, top_cell[s])
        while True:
            mine = top_cell[0]
            for s in range(1, length):
                mine = wp.min(mine, top_cell[s])
            cell = warp_min(mine)
            if cell == INT32_MAX_CONSTANT:
                break
            listed = wp.int32(0)
            for s in range(length):
                if top_cell[s] == cell:
                    listed = wp.int32(1)
                    top_cell[s] = INT32_MAX_CONSTANT
            slot = append_slot_if(out_bucket_counts, cell, listed)
            if listed != 0:
                out_buckets[cell * capacity + slot] = t

    return _ProbeList(
        distances_type, cells_type, wp.func(_append, name=f"cluster_probe_append{length}")
    )


_PROBE_LISTS = {length: _probe_list(length) for length in (NPROBE_SHORT, NPROBE_MAX)}
_ProbeDistances = _PROBE_LISTS[NPROBE_MAX].distances
_ProbeCells = _PROBE_LISTS[NPROBE_MAX].cells
_probe_append = _PROBE_LISTS[NPROBE_MAX].append


@wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": NPROBE_MAX})
def probe_cells(
    points: wp.array2d[wp.Float],
    cells: wp.array2d[wp.Float],
    offsets: wp.array[wp.int32],
    steps: wp.array2d[wp.int32],
    step: wp.int32,
    seed: wp.int32,
    half_bits: wp.int32,
    nprobe: wp.int32,
    out_rows: wp.array[wp.int32],
    out_bucket_counts: wp.array[wp.int32],
    out_buckets: wp.array[wp.int32],
    out_best: wp.array[wp.uint64],
    out_state: wp.array[wp.int32],
) -> None:
    # The first level, a thread a batch slot: the slot's row is compared with every non-empty cell
    # centre and keeps its ``nprobe`` nearest in a sorted register list (insertion that carries the
    # displaced entry down, so an equal distance never drops one; the slots past ``nprobe`` hold -1,
    # which no distance displaces), then appends itself to each of those cells' buckets
    # (``_probe_list``'s append). Its row and an empty best key are left for ``scan_cells``. Its
    # own module (``module="unique"``), for the unroll.
    t = wp.int32(wp.tid())
    current = step_index(step, out_state)
    if t >= steps[current, STEP_COUNT]:
        return
    row = batch_row(steps, current, t, points.shape[0], seed, half_bits)
    out_rows[t] = row
    out_best[t] = NO_CANDIDATE
    top_distance = _ProbeDistances()
    top_cell = _ProbeCells()
    for s in range(NPROBE_MAX):
        top_distance[s] = wp.where(s < nprobe, wp.float32(3.0e38), wp.float32(-1.0))
        top_cell[s] = -1
    worst = wp.float32(3.0e38)
    for g in range(cells.shape[0]):
        if offsets[g + 1] > offsets[g]:
            distance = wp.float32(row_square_distance(points, row, cells, g))
            if distance < worst:
                carried_distance = distance
                carried_cell = g
                for s in range(NPROBE_MAX):
                    if carried_distance < top_distance[s]:
                        displaced_distance = top_distance[s]
                        displaced_cell = top_cell[s]
                        top_distance[s] = carried_distance
                        top_cell[s] = carried_cell
                        carried_distance = displaced_distance
                        carried_cell = displaced_cell
                worst = wp.float32(-1.0)
                for s in range(NPROBE_MAX):
                    worst = wp.max(worst, top_distance[s])
    _probe_append(top_cell, t, out_bucket_counts, out_buckets)


@wp.func
def candidate_key(distance: wp.Float, label: wp.int32) -> wp.uint64:
    # A ``(distance, label)`` pair packed so the unsigned order is the distance's, then the
    # label's: a nonnegative ``float32``'s bits above the label. The minimum over any arrival order
    # is the nearest centroid, the lowest index on a tie of the rounded distances.
    bits = wp.cast(wp.float32(distance), wp.uint32)
    return (wp.uint64(bits) << wp.uint64(32)) | wp.uint64(label)


@wp.kernel
def scan_cells(
    points: wp.array2d[wp.Float],
    centroids: wp.array2d[wp.Float],
    members: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    rows: wp.array[wp.int32],
    bucket_counts: wp.array[wp.int32],
    buckets: wp.array[wp.int32],
    out_best: wp.array[wp.uint64],
) -> None:
    # The second level, a thread a bucket slot (``nlist * capacity`` threads; the slots past a
    # bucket's count return): the slot's row is compared with every centroid of the bucket's cell
    # and folds its nearest into the row's best key with one ``atomic_min``. A warp's lanes hold
    # rows of one cell, so they walk the same centroids and their loads broadcast.
    index = wp.int32(wp.tid())
    capacity = buckets.shape[0] // bucket_counts.shape[0]
    cell = index // capacity
    if index - cell * capacity >= bucket_counts[cell]:
        return
    t = buckets[index]
    row = rows[t]
    start = offsets[cell]
    best = members[start]
    best_distance = row_square_distance(points, row, centroids, best)
    for m in range(start + 1, offsets[cell + 1]):
        member = members[m]
        distance = row_square_distance(points, row, centroids, member)
        if distance < best_distance or (distance == best_distance and member < best):
            best = member
            best_distance = distance
    wp.atomic_min(out_best, t, candidate_key(best_distance, best))


@wp.kernel
def scatter_batch(
    points: wp.array2d[wp.Float],
    steps: wp.array2d[wp.int32],
    step: wp.int32,
    capture_epoch: wp.int32,
    k: wp.int32,
    rows: wp.array[wp.int32],
    best: wp.array[wp.uint64],
    sums: GroupSumPass,
    out_sums: wp.array[wp.float64],
    out_counts: wp.array[wp.int32],
    out_labels: wp.array[wp.int32],
    out_bucket_counts: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # The two-level assignment's commit, a thread a batch slot: the label is the low half of the
    # row's best key, committed as the exact assignment commits (``commit_row``). The slots clear
    # the bucket counts for the next step, ``scan_cells`` having read them.
    t = wp.int32(wp.tid())
    for g in range(t, out_bucket_counts.shape[0], best.shape[0]):
        out_bucket_counts[g] = 0
    current = step_index(step, out_state)
    if t >= steps[current, STEP_COUNT]:
        return
    label = wp.int32(best[t] & wp.uint64(0xFFFFFFFF))
    commit_step_row(
        points, steps, current, capture_epoch, rows[t], label, k, t,
        sums, out_sums, out_counts, out_labels, out_state,
    )  # fmt: skip


@wp.kernel
def closing_centroids(
    close_sums: wp.array[wp.float64],
    close_counts: wp.array[wp.float64],
    min_count: wp.float64,
    out_centroids: wp.array2d[wp.Float],
) -> None:
    # The final centroids (Section 3.2): each centroid's closing sum over its closing count, the
    # mean of the rows the closing steps assigned it (weighted, for the recency closing); one whose
    # count is not above ``min_count`` keeps its moving position. One thread a coordinate.
    j, c = wp.tid()
    count = close_counts[j]
    if count > min_count:
        d = out_centroids.shape[1]
        out_centroids[j, c] = out_centroids.dtype(close_sums[j * d + c] / count)


# --- Register rows -------------------------------------------------------------------------------
#
# A thread that walks many centroids against one point holds the point in registers: a
# ``wp.types.vector`` of the smallest width in ``ROW_BUCKETS`` that fits the dimension, zero past
# it, read and compared through ``wp.ref`` helpers with every slot unrolled. The generic kernels
# re-read the point's coordinates for every centroid, from 32 different rows across a warp, which
# thrashed L1 once the warp's rows outgrew it. Device time against them (RTX 5090, ``float32``,
# 2026-11-29): ``nearest_centroids`` 0.29x at 164 k points, d = 3, k = 1 024, 0.40x at k = 64,
# 0.18x at d = 32, k = 256, 0.32x at d = 8, k = 4 096; ``scan_cells`` 0.22x / 0.05x / 0.23x at
# d = 32 / 3 / 8 (whole o-means calls 0.31x / 0.13x / 0.52x of their device time), labels
# identical. The distance sums the same terms in the same order, so it rounds as
# ``row_square_distance`` does.
# ``float64`` rows and wider points keep the generic kernels.
#
# The table side is read through ``row_coordinate`` / ``row_quad``, which form a row's address once:
# ``table[entry, c]`` re-forms it for every coordinate (the descriptor's strides reloaded, the
# negative-index wrap, a 64-bit multiply-add), nine integer instructions around each load under the
# coordinate guard, so the walk was issue-bound on address arithmetic. They need the table's
# coordinates contiguous (``strides[1]`` one ``float32``); ``row_quad`` also 16-byte rows (``d`` a
# multiple of 4) on a 16-byte aligned buffer.
ROW_BUCKETS = (4, 8, 16, 32, 64)


def row_width(d: int) -> int:
    """Return the register-row width holding a point of ``d`` coordinates, ``0`` above them all."""
    return next((width for width in ROW_BUCKETS if d <= width), 0)


_ROW_COORDINATE = """
return reinterpret_cast<const float*>(
    reinterpret_cast<const char*>(table.data) + (size_t)entry * (size_t)table.strides[0])[c];
"""

_ROW_QUAD = """
const char* row =
    reinterpret_cast<const char*>(table.data) + (size_t)entry * (size_t)table.strides[0];
#if defined(__CUDA_ARCH__)
const float4 quad = reinterpret_cast<const float4*>(row)[q];
return wp::vec4(quad.x, quad.y, quad.z, quad.w);
#else
const float* quad = reinterpret_cast<const float*>(row) + 4 * q;
return wp::vec4(quad[0], quad[1], quad[2], quad[3]);
#endif
"""


@wp.func_native(_ROW_COORDINATE)
def row_coordinate(table: wp.array2d[wp.float32], entry: wp.int32, c: wp.int32) -> wp.float32:
    # ``table[entry, c]`` of a table whose coordinates are contiguous.
    ...


@wp.func_native(_ROW_QUAD)
def row_quad(table: wp.array2d[wp.float32], entry: wp.int32, q: wp.int32) -> wp.vec4:
    # Coordinates ``4 q`` to ``4 q + 3`` of row ``entry``, one 16-byte load on CUDA.
    ...


class _RowHelpers(NamedTuple):
    """One width's register row: its vector type, the point load, the distances and the walks."""

    row: type
    load: wp.Function
    distance: wp.Function
    distance_pair: wp.Function
    nearest: wp.Function
    nearest_pairs: wp.Function


def _row_helpers(width: int) -> _RowHelpers:
    """Generate the register-row helpers of width ``width``, a compile-time constant."""
    row_type = wp.types.vector(length=width, dtype=wp.float32)

    def _load(points: wp.array2d[wp.float32], row: wp.int32, out_row: wp.ref[row_type]) -> None:
        # Point ``row``'s coordinates into the register row, its slots past the dimension zero.
        for c in range(width):
            out_row[c] = wp.float32(0.0)
            if c < points.shape[1]:
                out_row[c] = points[row, c]

    def _distance(
        point: wp.ref[row_type], table: wp.array2d[wp.float32], entry: wp.int32
    ) -> wp.float32:
        # ``row_square_distance`` from the register row: the same terms in the same order.
        total = wp.float32(0.0)
        for c in range(width):
            if c < table.shape[1]:
                difference = point[c] - row_coordinate(table, entry, c)
                total += difference * difference
        return total

    def _distance_pair(
        point: wp.ref[row_type], table: wp.array2d[wp.float32], first: wp.int32, second: wp.int32
    ) -> tuple[wp.float32, wp.float32]:
        # ``_distance`` to two entries at once, read a quad at a time (``row_quad``): two
        # independent sums, each of the same terms in the same order.
        first_total = wp.float32(0.0)
        second_total = wp.float32(0.0)
        for q in range(width // 4):
            if 4 * q < table.shape[1]:
                first_quad = row_quad(table, first, q)
                second_quad = row_quad(table, second, q)
                for e in range(4):
                    first_difference = point[4 * q + e] - first_quad[e]
                    second_difference = point[4 * q + e] - second_quad[e]
                    first_total += first_difference * first_difference
                    second_total += second_difference * second_difference
        return first_total, second_total

    distance = wp.func(_distance, name=f"cluster_row_distance{width}")
    distance_pair = wp.func(_distance_pair, name=f"cluster_row_distance_pair{width}")

    def _nearest(
        point: wp.ref[row_type], table: wp.array2d[wp.float32]
    ) -> tuple[wp.int32, wp.float32]:
        # The table's entry nearest the register row and its distance, the lowest index on a tie,
        # as ``nearest_strided`` from 0 finds it.
        best = wp.int32(0)
        best_distance = distance(point, table, 0)
        for j in range(1, table.shape[0]):
            candidate = distance(point, table, j)
            if candidate < best_distance:
                best = j
                best_distance = candidate
        return best, best_distance

    def _nearest_pairs(
        point: wp.ref[row_type], table: wp.array2d[wp.float32]
    ) -> tuple[wp.int32, wp.float32]:
        # ``_nearest`` two entries a trip, read a quad at a time (``_distance_pair``), compared in
        # index order; the second of an odd count's last trip is its first again, which cannot
        # displace itself. Device time against ``_nearest`` (``nearest_centroids``, RTX 5090,
        # 164 k points, 2026-12-01): 0.50x at d = 16, 0.62x at d = 32 (k = 256), 0.63x at d = 8,
        # 0.90x at d = 4 (k = 1 024).
        count = table.shape[0]
        best = wp.int32(0)
        best_distance = distance(point, table, 0)
        for j in range(1, count, 2):
            second = wp.min(j + 1, count - 1)
            first_distance, second_distance = distance_pair(point, table, j, second)
            if first_distance < best_distance:
                best = j
                best_distance = first_distance
            if second_distance < best_distance:
                best = second
                best_distance = second_distance
        return best, best_distance

    return _RowHelpers(
        row_type,
        wp.func(_load, name=f"cluster_row_load{width}"),
        distance,
        distance_pair,
        wp.func(_nearest, name=f"cluster_row_nearest{width}"),
        wp.func(_nearest_pairs, name=f"cluster_row_nearest_pairs{width}"),
    )


_ROW_HELPERS = {width: _row_helpers(width) for width in ROW_BUCKETS}
_ROW_OPTIONS = {"max_unroll": max(ROW_BUCKETS)}


def _nearest_centroids_row(width: int, quads: bool) -> wp.Kernel:
    """
    ``nearest_centroids`` with the point in a register row of ``width`` slots.

    With ``quads`` (a dimension that is a multiple of 4), two centroids a trip, read a quad at a
    time.
    """
    helpers = _ROW_HELPERS[width]
    row_type, load = helpers.row, helpers.load
    nearest = helpers.nearest_pairs if quads else helpers.nearest

    def _kernel(
        points: wp.array2d[wp.float32],
        centroids: wp.array2d[wp.float32],
        out_labels: wp.array[wp.int32],
        out_distances: wp.array[wp.float32],
    ) -> None:
        # ``nearest_centroids``: the lowest index on a tie, as ``nearest_strided`` from 0.
        i = wp.int32(wp.tid())
        point = row_type()
        load(points, i, point)
        best, best_distance = nearest(point, centroids)
        out_labels[i] = best
        out_distances[i] = best_distance

    return wp.kernel(
        _kernel,
        name=f"nearest_centroids_{'quads' if quads else 'row'}{width}",
        enable_backward=False,
        module="unique",
        module_options=_ROW_OPTIONS,
    )


def _assign_batch_row(width: int, quads: bool) -> wp.Kernel:
    """``assign_batch`` with the batch point in a register row, walking as ``nearest_centroids``."""
    helpers = _ROW_HELPERS[width]
    row_type, load = helpers.row, helpers.load
    nearest = helpers.nearest_pairs if quads else helpers.nearest

    def _kernel(
        points: wp.array2d[wp.float32],
        centroids: wp.array2d[wp.float32],
        steps: wp.array2d[wp.int32],
        step: wp.int32,
        seed: wp.int32,
        half_bits: wp.int32,
        capture_epoch: wp.int32,
        sums: GroupSumPass,
        out_sums: wp.array[wp.float64],
        out_counts: wp.array[wp.int32],
        out_labels: wp.array[wp.int32],
        out_state: wp.array[wp.int32],
    ) -> None:
        # ``assign_batch``: the same slot, row, rule and commit.
        t = wp.int32(wp.tid())
        current = step_index(step, out_state)
        if t >= steps[current, STEP_COUNT]:
            return
        row = batch_row(steps, current, t, points.shape[0], seed, half_bits)
        point = row_type()
        load(points, row, point)
        label, _ = nearest(point, centroids)
        commit_step_row(
            points, steps, current, capture_epoch, row, label, centroids.shape[0], t,
            sums, out_sums, out_counts, out_labels, out_state,
        )  # fmt: skip

    return wp.kernel(
        _kernel,
        name=f"assign_batch_{'quads' if quads else 'row'}{width}",
        enable_backward=False,
        module="unique",
        module_options=_ROW_OPTIONS,
    )


# Lanes of ``emeans_block`` (1 024 took 1.08-1.28x, 256 0.88-1.15x and 128 up to 1.8x, 2026-12-29),
# the register-row widths it is built at, and the centroid coordinates and centroids its shared
# memory holds: 12 bytes a coordinate and 4 a centroid.
EMEANS_BLOCK = 512
EMEANS_BLOCK_ROWS = (4, 8)
EMEANS_BLOCK_COORDINATES = 3072
EMEANS_BLOCK_CLUSTERS = 1024

# The least ``key`` over each aligned group of ``width`` lanes (a power of two up to 32), to every
# lane of the group: ``reduce.warp_group_sum_float``'s butterfly, which every lane of the warp must
# reach. Each thread is its own group on the CPU device.
_WARP_GROUP_MIN = """
#if defined(__CUDA_ARCH__)
unsigned long long least = key;
for (int offset = width >> 1; offset > 0; offset >>= 1) {
    const unsigned long long other = __shfl_xor_sync(0xffffffffu, least, offset, width);
    least = other < least ? other : least;
}
return least;
#else
return key;
#endif
"""

# The address of a block's own table, 8-byte aligned: one a kernel, whoever asks. CUDA only.
_EMEANS_SHARED_TABLE = f"""
#if defined(__CUDA_ARCH__)
static __shared__ long long words[
    ({EMEANS_BLOCK_COORDINATES} * 12 + {EMEANS_BLOCK_CLUSTERS} * 4) / 8];
return (unsigned long long)words;
#else
return 0;
#endif
"""

# ``value * 2**(shift + 149)`` as an integer, toward zero where that is not whole. ``shift`` must
# leave the result under ``2**63``.
_FIXED_POINT = """
#if defined(__CUDA_ARCH__)
const unsigned int word = __float_as_uint(value);
#else
unsigned int word;
memcpy(&word, &value, 4);
#endif
const int field = (word >> 23) & 255;
const long long mantissa = (word & 0x7fffff) | (field ? 0x800000 : 0);
const int left = (field ? field - 1 : 0) + shift;
const long long size = left >= 0 ? mantissa << left : left > -24 ? mantissa >> -left : 0;
return (word >> 31) ? -size : size;
"""


@wp.func_native(_WARP_GROUP_MIN)
def warp_group_min(width: wp.int32, key: wp.uint64) -> wp.uint64: ...


@wp.func_native(_EMEANS_SHARED_TABLE)
def emeans_shared_table() -> wp.uint64: ...


@wp.func_native(_FIXED_POINT)
def fixed_point(value: wp.float32, shift: wp.int32) -> wp.int64: ...


def _emeans_block(width: int) -> wp.Kernel:
    """Generate e-means' whole run in one block, the batch points in register rows of ``width``."""
    helpers = _ROW_HELPERS[width]
    row_type, load, distance = helpers.row, helpers.load, helpers.distance

    def _kernel(
        points: wp.array2d[wp.float32],
        steps: wp.array2d[wp.int32],
        weights: wp.array2d[wp.float64],
        seed: wp.int32,
        half_bits: wp.int32,
        row_bits: wp.int32,
        capture_epoch: wp.int32,
        share: wp.int32,
        check_every: wp.int32,
        split_close: wp.int32,
        threshold: wp.float64,
        epsilon: wp.float64,
        out_labels: wp.array[wp.int32],
        out_usage: wp.array[wp.float64],
        out_centroids: wp.array2d[wp.float32],
        out_close_sums: wp.array[wp.float64],
        out_close_counts: wp.array[wp.float64],
        out_keys: wp.array[wp.float32],
        out_order: wp.array[wp.int32],
        out_dead: wp.array[wp.int32],
    ) -> None:
        # Every step of an e-means run and its revival checks, in one block that stays on the
        # device: ``assign_batch``, ``update_centroids``, ``revival_candidates`` and
        # ``split_centroids`` step by step, a barrier where a launch ended. A step of a small run
        # is a microsecond of work, and a launch costs ten times that even replayed. What a step
        # reads of the step before stays in shared memory: the centroids, and the batch's sums,
        # added there as integers at one scale for the whole cloud, so they are exact in any order
        # and the run repeats bit for bit whatever the deterministic setting. ``share`` lanes of a
        # warp split one batch point's walk over the centroids (a power of two, one where the batch
        # fills the block). The donors are ranked by counting, not sorted, and only at a check that
        # revives a centroid. CUDA only. Its own module (``module="unique"``), launched at
        # ``EMEANS_BLOCK``.
        _, lane = wp.tid()
        lanes = wp.block_dim()
        k = out_centroids.shape[0]
        d = out_centroids.shape[1]
        n = points.shape[0]
        table = emeans_shared_table()
        sums = wp.array(ptr=table, shape=(k * d,), dtype=wp.int64)
        centroids = wp.array(ptr=table + wp.uint64(8 * k * d), shape=(k, d), dtype=wp.float32)
        counts = wp.array(ptr=table + wp.uint64(12 * k * d), shape=(k,), dtype=wp.int32)
        # The sums' scale: the largest coordinate times ``2**row_bits``, more than the rows, stays
        # under ``2**62``.
        reach = wp.float32(0.0)
        for i in range(lane, n * d, lanes):
            reach = wp.max(reach, wp.abs(points[i // d, i % d]))
        reach = block_max(reach)
        reach_bits = wp.int32(wp.cast(reach, wp.uint32) >> wp.uint32(23))
        shift = 38 - row_bits - wp.max(reach_bits - 1, 0)
        unit = group_sum_power(-(shift + 149))
        if reach_bits == 255:
            unit = wp.float64(wp.NAN)
        for i in range(lane, k * d, lanes):
            sums[i] = wp.int64(0)
            centroids[i // d, i % d] = out_centroids[i // d, i % d]
        for j in range(lane, k, lanes):
            counts[j] = 0
        sync_block()
        # A lane's run of centroids, for the revival checks.
        run = (k + lanes - 1) // lanes
        first = wp.min(lane * run, k)
        last = wp.min(first + run, k)
        point = row_type()
        for step in range(steps.shape[0]):
            count = steps[step, STEP_COUNT]
            for t in range(lane // share, wp.max(count, lanes // share), lanes // share):
                key = ~wp.uint64(0)
                row = wp.int32(0)
                if t < count:
                    row = batch_row(steps, step, t, n, seed, half_bits)
                    load(points, row, point)
                    best = k - 1
                    best_distance = wp.float32(wp.INF)
                    for j in range(lane % share, k, share):
                        candidate = distance(point, centroids, j)
                        if candidate < best_distance:
                            best = j
                            best_distance = candidate
                    key = (wp.uint64(wp.cast(best_distance, wp.uint32)) << wp.uint64(32)) | (
                        wp.uint64(best)
                    )
                if share > 1:
                    key = warp_group_min(share, key)
                if t < count and lane % share == 0:
                    label = wp.int32(key & wp.uint64(0xFFFFFFFF))
                    for c in range(d):
                        wp.atomic_add(sums, label * d + c, fixed_point(point[c], shift))
                    wp.atomic_add(counts, label, 1)
                    if steps[step, STEP_EPOCH] == capture_epoch:
                        out_labels[row] = label
            sync_block()
            alpha = weights[step, WEIGHT_ALPHA]
            close = weights[step, WEIGHT_CLOSE]
            for j in range(lane, k, lanes):
                # ``update_coordinate``'s rule, its divisions once a centroid.
                mass = (wp.float64(1.0) - alpha) * out_usage[j]
                members = counts[j]
                if members > 0:
                    size = wp.float64(members)
                    mass += alpha * size
                    pull = alpha / mass
                    keep = wp.float64(1.0) - pull * size
                    for c in range(d):
                        total = wp.float64(sums[j * d + c]) * unit
                        position = wp.float64(centroids[j, c])
                        centroids[j, c] = wp.float32(position * keep + pull * total)
                        sums[j * d + c] = wp.int64(0)
                        if close > wp.float64(0.0):
                            out_close_sums[j * d + c] += close * total
                    counts[j] = 0
                    if close > wp.float64(0.0):
                        out_close_counts[j] += close * size
                out_usage[j] = mass
            sync_block()
            if check_every == 0 or (step + 1) % check_every != 0:
                continue
            # The revival check: ``revival_candidates``' rules.
            partial = wp.float64(0.0)
            for j in range(first, last):
                partial += out_usage[j]
            limit = threshold * block_sum(partial) / wp.float64(k)
            found = wp.vec2i(0, 0)
            for j in range(first, last):
                mass = out_usage[j]
                if mass < limit:
                    found[0] += 1
                elif mass > wp.float64(0.0):
                    found[1] += 1
            totals = block_sum(found)
            pairs = wp.min(totals[0], totals[1])
            if pairs == 0:
                continue
            slot = wp.untile(wp.tile_scan_exclusive(wp.tile(found[0])))
            check_seed = check_seed_of(seed, step)
            for j in range(first, last):
                mass = out_usage[j]
                donor_key = NO_DONOR_KEY
                if mass < limit:
                    out_dead[slot] = j
                    slot += 1
                elif mass > wp.float64(0.0):
                    donor_key = revival_key(mass, check_seed, j)
                out_keys[j] = donor_key
            sync_block()
            for j in range(first, last):
                own = out_keys[j]
                if own < NO_DONOR_KEY:
                    rank = wp.int32(0)
                    for i in range(k):
                        other = out_keys[i]
                        rank += wp.where(other < own or (other == own and i < j), 1, 0)
                    if rank < pairs:
                        out_order[rank] = j
            sync_block()
            for i in range(lane, pairs, lanes):
                split_pair(
                    out_order[i], out_dead[i], 0, epsilon, split_close,
                    out_usage, centroids, out_close_sums, out_close_counts,
                )  # fmt: skip
            sync_block()
        for i in range(lane, k * d, lanes):
            out_centroids[i // d, i % d] = centroids[i // d, i % d]

    return wp.kernel(
        _kernel,
        name=f"emeans_block{width}",
        enable_backward=False,
        module="unique",
        module_options=_ROW_OPTIONS,
    )


def _scan_cells_row(width: int, quads: bool) -> wp.Kernel:
    """
    ``scan_cells`` with the bucket's point in a register row of ``width`` slots.

    With ``quads`` (a dimension that is a multiple of 4), two members a trip read a quad at a time.
    """
    helpers = _ROW_HELPERS[width]
    row_type, load, distance = helpers.row, helpers.load, helpers.distance
    distance_pair = helpers.distance_pair

    def _kernel(
        points: wp.array2d[wp.float32],
        centroids: wp.array2d[wp.float32],
        members: wp.array[wp.int32],
        offsets: wp.array[wp.int32],
        rows: wp.array[wp.int32],
        bucket_counts: wp.array[wp.int32],
        buckets: wp.array[wp.int32],
        out_best: wp.array[wp.uint64],
    ) -> None:
        # ``scan_cells``: the same slot, cell walk and key. The quad form compares the two members
        # of a trip in member order, so it keeps the same nearest; the second of an odd run's last
        # trip is its first again, which cannot displace itself. Device time against the one
        # member a trip of ``table[entry, c]`` loads (RTX 5090, k = 4 096, 2026-12-01): 0.24x at
        # d = 32, 0.28x at d = 16, 0.64x at d = 8; the one member a trip of ``row_coordinate``
        # 0.82x at d = 3, where two a trip ran 0.93x.
        index = wp.int32(wp.tid())
        capacity = buckets.shape[0] // bucket_counts.shape[0]
        cell = index // capacity
        if index - cell * capacity >= bucket_counts[cell]:
            return
        t = buckets[index]
        point = row_type()
        load(points, rows[t], point)
        start = offsets[cell]
        stop = offsets[cell + 1]
        best = members[start]
        best_distance = distance(point, centroids, best)
        if wp.static(quads):
            for m in range(start + 1, stop, 2):
                first = members[m]
                second = members[wp.min(m + 1, stop - 1)]
                first_distance, second_distance = distance_pair(point, centroids, first, second)
                if first_distance < best_distance or (
                    first_distance == best_distance and first < best
                ):
                    best = first
                    best_distance = first_distance
                if second_distance < best_distance or (
                    second_distance == best_distance and second < best
                ):
                    best = second
                    best_distance = second_distance
        else:
            for m in range(start + 1, stop):
                member = members[m]
                candidate = distance(point, centroids, member)
                if candidate < best_distance or (candidate == best_distance and member < best):
                    best = member
                    best_distance = candidate
        wp.atomic_min(out_best, t, candidate_key(best_distance, best))

    return wp.kernel(
        _kernel,
        name=f"scan_cells_{'quads' if quads else 'row'}{width}",
        enable_backward=False,
        module="unique",
        module_options=_ROW_OPTIONS,
    )


def _probe_cells_row(width: int, length: int) -> wp.Kernel:
    """
    ``probe_cells`` with the batch point in a register row of ``width`` slots.

    Its list has ``length`` slots: ``NPROBE_SHORT`` only for rows probing exactly that many cells.
    """
    helpers = _ROW_HELPERS[width]
    row_type, load, distance = helpers.row, helpers.load, helpers.distance
    probe_list = _PROBE_LISTS[length]
    distances_type, cells_type, append = probe_list.distances, probe_list.cells, probe_list.append

    def _kernel(
        points: wp.array2d[wp.float32],
        cells: wp.array2d[wp.float32],
        offsets: wp.array[wp.int32],
        steps: wp.array2d[wp.int32],
        step: wp.int32,
        seed: wp.int32,
        half_bits: wp.int32,
        nprobe: wp.int32,
        out_rows: wp.array[wp.int32],
        out_bucket_counts: wp.array[wp.int32],
        out_buckets: wp.array[wp.int32],
        out_best: wp.array[wp.uint64],
        out_state: wp.array[wp.int32],
    ) -> None:
        # ``probe_cells``: the same slot, row, ranking and buckets. A list of exactly ``nprobe``
        # slots holds its worst entry in its last.
        t = wp.int32(wp.tid())
        current = step_index(step, out_state)
        if t >= steps[current, STEP_COUNT]:
            return
        row = batch_row(steps, current, t, points.shape[0], seed, half_bits)
        out_rows[t] = row
        out_best[t] = NO_CANDIDATE
        point = row_type()
        load(points, row, point)
        top_distance = distances_type()
        top_cell = cells_type()
        for s in range(length):
            top_distance[s] = wp.where(s < nprobe, wp.float32(3.0e38), wp.float32(-1.0))
            top_cell[s] = -1
        worst = wp.float32(3.0e38)
        for g in range(cells.shape[0]):
            if offsets[g + 1] > offsets[g]:
                candidate = distance(point, cells, g)
                if candidate < worst:
                    carried_distance = candidate
                    carried_cell = g
                    for s in range(length):
                        if carried_distance < top_distance[s]:
                            displaced_distance = top_distance[s]
                            displaced_cell = top_cell[s]
                            top_distance[s] = carried_distance
                            top_cell[s] = carried_cell
                            carried_distance = displaced_distance
                            carried_cell = displaced_cell
                    if wp.static(length == NPROBE_SHORT):
                        worst = top_distance[length - 1]
                    else:
                        worst = wp.float32(-1.0)
                        for s in range(length):
                            worst = wp.max(worst, top_distance[s])
        append(top_cell, t, out_bucket_counts, out_buckets)

    return wp.kernel(
        _kernel,
        name=f"probe_cells_row{width}_list{length}",
        enable_backward=False,
        module="unique",
        module_options=_ROW_OPTIONS,
    )


# The walks of one point against a whole table, keyed ``(width, quads)``: ``quads`` where the
# dimension is a multiple of 4 and the table's rows are 16-byte aligned (``row_quad``).
_ROW_WALK_KEYS = [(width, quads) for width in ROW_BUCKETS for quads in (False, True)]
NEAREST_CENTROIDS_ROWS = {key: _nearest_centroids_row(*key) for key in _ROW_WALK_KEYS}
ASSIGN_BATCH_ROWS = {key: _assign_batch_row(*key) for key in _ROW_WALK_KEYS}
EMEANS_BLOCK_KERNELS = {width: _emeans_block(width) for width in EMEANS_BLOCK_ROWS}
SCAN_CELLS_ROWS = {key: _scan_cells_row(*key) for key in _ROW_WALK_KEYS}
PROBE_CELLS_ROWS = {
    (width, length): _probe_cells_row(width, length)
    for width in ROW_BUCKETS
    for length in (NPROBE_SHORT, NPROBE_MAX)
}


# --- DBSCAN: density-connected clusters of a radius graph ---------------------------------------
#
# ``clustering.dbscan`` hooks the core points' radius graph in the hash-grid walk that finds
# it, then numbers its components; ``points.cluster_outlier_mask`` hooks every point's
# (``ball_graph_hook`` with a null ``core``) and sizes the components. The grid holds each point's
# first three coordinates (``project_points``; a ``wp.vec3`` cloud is its own), whose distance is
# at most the points' own: every walk takes the grid's candidates and decides them with
# ``ball_neighbor``.


@wp.kernel
def project_points(rows: wp.array2d[wp.Float], out_positions: wp.array[wp.vec3]) -> None:
    # A point's position in the hash grid: its first three coordinates as ``float32``, zero past
    # its dimension.
    i = wp.int32(wp.tid())
    d = rows.shape[1]
    position = wp.vec3(0.0, 0.0, 0.0)
    for c in range(3):
        if c < d:
            position[c] = wp.float32(rows[i, c])
    out_positions[i] = position


@wp.func
def ball_neighbor(
    rows: wp.array2d[wp.Float],
    offset: wp.vec3,
    i: wp.int32,
    j: wp.int32,
    grid_radius: wp.float32,
    radius: wp.Float,
    exact_rows: wp.int32,
) -> wp.bool:
    # DBSCAN's neighbour test, the one spelling every walk applies to a grid candidate: where the
    # grid holds the points exactly (``exact_rows == 0``: a ``wp.vec3`` cloud, ``(n, 3)``
    # ``float32`` rows) the hash-grid walks' ``in_ball`` on their ``offset``, else the squared
    # distance of the rows in their own dimension and dtype, the positions only having found the
    # candidate. Uniform over a launch.
    if exact_rows == 0:
        return in_ball(offset, grid_radius)
    return row_square_distance(rows, i, rows, j) <= radius * radius


@wp.func
def ball_count_to(
    rows: wp.array2d[wp.Float],
    positions: wp.array[wp.vec3],
    i: wp.int32,
    grid_id: wp.uint64,
    grid_radius: wp.float32,
    radius: wp.Float,
    exact_rows: wp.int32,
    limit: wp.int32,
) -> wp.int32:
    # Point ``i``'s neighbours, itself counted, up to ``limit``.
    count = wp.int32(0)
    j = wp.int32(0)
    query = wp.hash_grid_query(grid_id, positions[i], grid_radius)
    while wp.hash_grid_query_next(query, j):
        offset = positions[j] - positions[i]
        if ball_neighbor(rows, offset, i, j, grid_radius, radius, exact_rows):
            count += 1
            if count >= limit:
                break
    return count


@wp.kernel
def ball_core_flags(
    rows: wp.array2d[wp.Float],
    positions: wp.array[wp.vec3],
    grid_id: wp.uint64,
    grid_radius: wp.float32,
    radius: wp.Float,
    exact_rows: wp.int32,
    min_points: wp.int32,
    out_core: wp.array[wp.bool],
) -> None:
    # DBSCAN's core points: at least ``min_points`` points within ``radius``, the point itself
    # counted (Open3D's ``ClusterDBSCAN`` counts its radius search, which holds it). The walk
    # leaves at the ``min_points``-th neighbour: the flag is decided.
    i = wp.int32(wp.tid())
    count = ball_count_to(rows, positions, i, grid_id, grid_radius, radius, exact_rows, min_points)
    out_core[i] = count >= min_points


@wp.kernel(enable_backward=False, module="unique")
def ball_core_flags_together(
    rows: wp.array2d[wp.Float],
    positions: wp.array[wp.vec3],
    grid_id: wp.uint64,
    grid_radius: wp.float32,
    radius: wp.Float,
    exact_rows: wp.int32,
    min_points: wp.int32,
    order: wp.array[wp.int32],
    out_core: wp.array[wp.bool],
) -> None:
    # ``ball_core_flags``, the balls of a warp's points together (``neighbors.warp_ball_box``),
    # until each lane has its ``min_points``. Launch, a walk a point -> together, at 1.5 / 3 point
    # spacings and ten points: ``lucy`` 6.6 -> 3.1 and 4.4 -> 2.4 ms, ``dragon`` 0.28 -> 0.18 and
    # 0.22 -> 0.15, a 1 M uniform cube 1.3 -> 0.23 and 2.3 -> 0.37.
    lane, asks, i = warp_ball_item(wp.int32(wp.tid()), positions.shape[0], order)
    q = positions[i]
    box = warp_ball_box(grid_id, q, grid_radius, asks)
    count = wp.int32(0)
    if box.together:
        base = wp.int32(0)
        head = wp.int32(0)
        while base < box.cells:
            held, base, head = warp_ball_fill(lane, grid_id, positions, box, base, head)
            for t in range(held):
                p, j = shared_ball_point(t)
                if ball_neighbor(rows, p - q, i, j, grid_radius, radius, exact_rows):
                    count += 1
            sync_block()
            if warp_ballot(-1, wp.int32(asks and count < min_points)) == 0:
                break
    elif asks:
        count = ball_count_to(
            rows, positions, i, grid_id, grid_radius, radius, exact_rows, min_points
        )
    if asks:
        out_core[i] = count >= min_points


@wp.func
def is_core(core: wp.array[wp.bool], i: wp.int32) -> wp.bool:
    # Whether point ``i`` may link: every point when ``core`` is a null descriptor (the radius
    # graph's components, ``cluster_outlier_mask``), else DBSCAN's core points alone.
    if core.shape[0] == 0:
        return True
    return core[i]


@wp.func
def hook_ball_neighbor(
    rows: wp.array2d[wp.Float],
    offset: wp.vec3,
    i: wp.int32,
    j: wp.int32,
    grid_radius: wp.float32,
    radius: wp.Float,
    exact_rows: wp.int32,
    core: wp.array[wp.bool],
    parents: wp.array[wp.int32],
    rep: wp.int32,
) -> wp.int32:
    # Hook the edge from core point ``i`` to the grid's candidate ``j`` where ``i`` owns it, and
    # return ``i``'s representative after it (``rep`` before).
    if j < i and ball_neighbor(rows, offset, i, j, grid_radius, radius, exact_rows):
        if is_core(core, j):
            return ecl_hook_edge(parents, rep, j)
    return rep


@wp.func
def hook_ball(
    rows: wp.array2d[wp.Float],
    positions: wp.array[wp.vec3],
    i: wp.int32,
    grid_id: wp.uint64,
    grid_radius: wp.float32,
    radius: wp.Float,
    exact_rows: wp.int32,
    core: wp.array[wp.bool],
    parents: wp.array[wp.int32],
) -> None:
    # Every edge core point ``i`` owns, hooked in the grid's order.
    q = positions[i]
    rep = find_representative(parents, i)
    j = wp.int32(0)
    query = wp.hash_grid_query(grid_id, q, grid_radius)
    while wp.hash_grid_query_next(query, j):
        rep = hook_ball_neighbor(
            rows, positions[j] - q, i, j, grid_radius, radius, exact_rows, core, parents, rep
        )


@wp.kernel
def ball_graph_hook(
    rows: wp.array2d[wp.Float],
    positions: wp.array[wp.vec3],
    grid_id: wp.uint64,
    grid_radius: wp.float32,
    radius: wp.Float,
    exact_rows: wp.int32,
    core: wp.array[wp.bool],
    parents: wp.array[wp.int32],
) -> None:
    # The hook of every radius-graph edge, owned by its larger end, from the walk that finds it
    # (``ecl_hook``'s row carry over a ball instead of a CSR row), over an identity ``parents``.
    # The ball predicate is symmetric (``in_ball`` squares the offset's components), so each edge
    # is met from both ends and hooked once, and every union points the larger root at the
    # smaller: the roots, and so the labels, are the edge list's exactly. Replaces a packed ball
    # query (a count walk, a scan, a readback and a collect walk), an edge list and its pre-hook
    # and hook passes: on ``lucy`` at two mean edges those held 228 M neighbour entries and twice
    # as many edge ends (call peak 4.2 -> 0.75 GB, 15.7 GB at four mean edges).
    #
    # With ``core`` given only edges between two core points hook (DBSCAN's density-connected
    # components, ``cluster_labels``); a null ``core`` hooks every edge (``cluster_outlier_mask``).
    # The test is warp-uniform for a null ``core``, which is all the two callers differ by.
    i = wp.int32(wp.tid())
    if is_core(core, i):
        hook_ball(rows, positions, i, grid_id, grid_radius, radius, exact_rows, core, parents)


# The points on each side of a point along the curve that ``curve_ball_links`` tries.
_CURVE_LINKS = 8


@wp.kernel
def curve_ball_links(
    rows: wp.array2d[wp.Float],
    positions: wp.array[wp.vec3],
    grid_radius: wp.float32,
    radius: wp.Float,
    exact_rows: wp.int32,
    core: wp.array[wp.bool],
    order: wp.array[wp.int32],
    out_parents: wp.array[wp.int32],
) -> None:
    # The forest ``ball_graph_hook_together`` starts from, in place of an identity one: each point
    # under the smallest of its neighbours within a few places along the curve ``order`` follows,
    # every link an edge that walk would hook. No grid is read. The walk 7.8 -> 6.2 ms on ``lucy``
    # for 0.35 more than the identity, 0.41 -> 0.34 on ``dragon``. Par with it: 12 and 16 places, a
    # warp solving the components of its 32 points. Declined, hooking those edges and compressing
    # before the walk: 1.05-1.1x.
    k = wp.int32(wp.tid())
    i = order[k]
    parent = i
    if is_core(core, i):
        q = positions[i]
        for step in range(1, _CURVE_LINKS + 1):
            for side in range(2):
                at = k + wp.where(side == 0, step, -step)
                if at >= 0 and at < order.shape[0]:
                    j = order[at]
                    if (
                        j < parent
                        and ball_neighbor(
                            rows, positions[j] - q, i, j, grid_radius, radius, exact_rows
                        )
                        and is_core(core, j)
                    ):
                        parent = j
    out_parents[i] = parent


# The root of each point in the shared buffer of ``neighbors.warp_ball_fill``: written with ``op``
# 0, read otherwise. CUDA only.
@wp.func_native(f"""
#if defined(__CUDA_ARCH__)
__shared__ int roots[{WARP_BALL_POINTS}];
if (op == 0) {{
    roots[at] = root;
    return root;
}}
return roots[at];
#endif
return -1;
""")
def shared_ball_root(op: wp.int32, at: wp.int32, root: wp.int32) -> wp.int32: ...


@wp.kernel(enable_backward=False, module="unique")
def ball_graph_hook_together(
    rows: wp.array2d[wp.Float],
    positions: wp.array[wp.vec3],
    grid_id: wp.uint64,
    grid_radius: wp.float32,
    radius: wp.Float,
    exact_rows: wp.int32,
    core: wp.array[wp.bool],
    order: wp.array[wp.int32],
    parents: wp.array[wp.int32],
) -> None:
    # ``ball_graph_hook``, the balls of a warp's points together (``neighbors.warp_ball_box``): the
    # same edges, and so the same roots. Launch, a walk a point -> together, at 1.5 / 3 point
    # spacings: ``lucy`` 14.9 -> 9.5 and 18.9 -> 11.3 ms, ``dragon`` 0.55 -> 0.39 and 0.72 -> 0.49,
    # a 1 M uniform cube 1.35 -> 0.72 and 5.9 -> 1.5, before the next paragraph's.
    #
    # The warp finds the root of every point it holds at once, a lane a point, and a lane then
    # marks the points it is joined to under another root than its own, a bit each, and hooks its
    # marks one after another, all lanes at their next one together. Hooked where it was met, a
    # point sent the whole warp to wait on one lane's walk to its root (``lucy`` 10.4 -> 7.8 ms).
    lane, asks, i = warp_ball_item(wp.int32(wp.tid()), positions.shape[0], order)
    q = positions[i]
    asks = asks and is_core(core, i)
    box = warp_ball_box(grid_id, q, grid_radius, asks)
    rep = find_representative(parents, i)
    if box.together:
        base = wp.int32(0)
        head = wp.int32(0)
        while base < box.cells:
            held, base, head = warp_ball_fill(lane, grid_id, positions, box, base, head)
            for word in range(WARP_BALL_POINTS // 32):
                at = 32 * word + lane
                if at < held:
                    _p, j = shared_ball_point(at)
                    root = wp.int32(-1)
                    if is_core(core, j):
                        root = find_representative(parents, j)
                    shared_ball_root(0, at, root)
            sync_block()
            for word in range(WARP_BALL_POINTS // 32):
                marks = wp.uint32(0)
                first = 32 * word
                for t in range(first, wp.min(held, first + 32)):
                    p, j = shared_ball_point(t)
                    root = shared_ball_root(1, t, 0)
                    if (
                        asks
                        and j < i
                        and root >= 0
                        and root != rep
                        and ball_neighbor(rows, p - q, i, j, grid_radius, radius, exact_rows)
                    ):
                        marks |= wp.uint32(1) << wp.uint32(t - first)
                while marks != wp.uint32(0):
                    lowest = popcount32(~marks & (marks - wp.uint32(1)))
                    marks &= marks - wp.uint32(1)
                    root = shared_ball_root(1, first + lowest, 0)
                    if root != rep:
                        rep = ecl_hook_edge(parents, rep, root)
            sync_block()
    elif asks:
        hook_ball(rows, positions, i, grid_id, grid_radius, radius, exact_rows, core, parents)


@wp.kernel
def core_root_flags(
    parents: wp.array[wp.int32],
    core: wp.array[wp.bool],
    out_roots: wp.array[wp.int32],
    out_flags: wp.array[wp.int32],
) -> None:
    # Each point's root, and a ``1`` on every cluster's root: a core point that is its own root,
    # the cluster's smallest core index, since every union points the larger root at the smaller.
    # An inclusive scan of the flags numbers the clusters in ascending smallest core index, the
    # order in which Open3D's ``ClusterDBSCAN`` seeds them.
    i = wp.int32(wp.tid())
    root = find_representative(parents, i)
    out_roots[i] = root
    out_flags[i] = wp.where(root == i and is_core(core, i), wp.int32(1), wp.int32(0))


@wp.kernel
def dbscan_labels(
    rows: wp.array2d[wp.Float],
    positions: wp.array[wp.vec3],
    grid_id: wp.uint64,
    grid_radius: wp.float32,
    radius: wp.Float,
    exact_rows: wp.int32,
    core: wp.array[wp.bool],
    roots: wp.array[wp.int32],
    cluster_ranks: wp.array[wp.int32],
    out_labels: wp.array[wp.int32],
) -> None:
    # A core point takes its cluster's number. A border point takes the cluster of the core point
    # within ``radius`` whose cluster has the smallest root: Open3D grows its clusters in seed order
    # and a border point keeps the first that reaches it, which is that one. A point with no core
    # point in reach is noise, ``-1``. The rank is read under an ``if``, not in a ``wp.where`` arm,
    # which reads ``cluster_ranks[INT32_MAX]`` for every noise point: CUDA error 700 on an L4,
    # silent on an RTX 5090 (``test_dbscan_reads_no_rank_for_noise``).
    #
    # Declined, the balls of a warp's points that are not core together (``warp_ball_box``): 1.29x
    # the call on Gaussian blobs, whose few border points make a warp's box over a crowded core,
    # for 0.8-0.95x where most points are border or noise.
    i = wp.int32(wp.tid())
    if is_core(core, i):
        out_labels[i] = cluster_ranks[roots[i]] - 1
        return
    best = INT32_MAX_CONSTANT
    j = wp.int32(0)
    query = wp.hash_grid_query(grid_id, positions[i], grid_radius)
    while wp.hash_grid_query_next(query, j):
        if core[j]:
            if ball_neighbor(
                rows, positions[j] - positions[i], i, j, grid_radius, radius, exact_rows
            ):
                best = wp.min(best, roots[j])
    label = wp.int32(-1)
    if best < INT32_MAX_CONSTANT:
        label = cluster_ranks[best] - 1
    out_labels[i] = label


_DTYPES = (wp.float32, wp.float64)


def _register_overloads() -> None:
    """Instantiate every concrete overload of this module's generic kernels."""
    global INITIAL_ROWS, DRAW_SEED, SEED_DISTANCES, PLUSPLUS_BLOCK, NEAREST_CENTROIDS
    global ASSIGN_BATCH, ASSIGN_BATCH_LANES, UPDATE_CENTROIDS, SPLIT_CENTROIDS
    global SEED_CELLS, NEAREST_CELLS, CELL_MEANS, PROBE_CELLS, SCAN_CELLS, SCATTER_BATCH
    global CLOSING_CENTROIDS, PROJECT_POINTS, BALL_CORE_FLAGS, BALL_GRAPH_HOOK, DBSCAN_LABELS
    global BALL_CORE_FLAGS_TOGETHER, BALL_GRAPH_HOOK_TOGETHER, CURVE_BALL_LINKS
    i32, f64 = wp.int32, wp.float64
    a1, a2 = wp.array, wp.array2d
    INITIAL_ROWS = OverloadTable(initial_rows, {d: [a2[d], i32, i32, a2[d]] for d in _DTYPES})
    DRAW_SEED = OverloadTable(
        draw_seed, {d: [a2[d], a1[wp.float32], wp.float32, i32, i32, a2[d]] for d in _DTYPES}
    )
    SEED_DISTANCES = OverloadTable(
        seed_distances, {d: [a2[d], a2[d], i32, i32, a1[wp.float32]] for d in _DTYPES}
    )
    PLUSPLUS_BLOCK = OverloadTable(
        plusplus_block, {d: [a2[d], a1[wp.float32], i32, a1[wp.float32], a2[d]] for d in _DTYPES}
    )
    NEAREST_CENTROIDS = OverloadTable(
        nearest_centroids, {d: [a2[d], a2[d], a1[i32], a1[d]] for d in _DTYPES}
    )
    assign_signatures = {
        d: [
            a2[d],
            a2[d],
            a2[i32],
            i32,
            i32,
            i32,
            i32,
            GroupSumPass,
            a1[f64],
            a1[i32],
            a1[i32],
            a1[i32],
        ]
        for d in _DTYPES
    }
    ASSIGN_BATCH = OverloadTable(assign_batch, assign_signatures)
    ASSIGN_BATCH_LANES = {
        width: OverloadTable(kernel, assign_signatures)
        for width, kernel in ASSIGN_LANE_KERNELS.items()
    }
    UPDATE_CENTROIDS = OverloadTable(
        update_centroids,
        {
            d: [
                GroupSumPass,
                a1[f64],
                a2[f64],
                i32,
                a1[i32],
                a1[f64],
                a2[d],
                a1[f64],
                a1[f64],
                a1[i32],
            ]
            for d in _DTYPES
        },
    )
    SPLIT_CENTROIDS = OverloadTable(
        split_centroids,
        {
            d: [a1[i32], a1[i32], f64, i32, i32, a1[f64], a2[d], a1[f64], a1[f64], a1[i32]]
            for d in _DTYPES
        },
    )
    SEED_CELLS = OverloadTable(seed_cells, {d: [a2[d], i32, i32, a2[d]] for d in _DTYPES})
    NEAREST_CELLS = OverloadTable(
        nearest_cells, {d: [a2[d], a2[d], a1[i32], a1[i32]] for d in _DTYPES}
    )
    CELL_MEANS = OverloadTable(cell_means, {d: [a2[d], a1[i32], a1[i32], a2[d]] for d in _DTYPES})
    PROBE_CELLS = OverloadTable(
        probe_cells,
        {
            d: [
                a2[d], a2[d], a1[i32], a2[i32], i32, i32, i32, i32,
                a1[i32], a1[i32], a1[i32], a1[wp.uint64], a1[i32],
            ]
            for d in _DTYPES
        },
    )  # fmt: skip
    SCAN_CELLS = OverloadTable(
        scan_cells,
        {
            d: [a2[d], a2[d], a1[i32], a1[i32], a1[i32], a1[i32], a1[i32], a1[wp.uint64]]
            for d in _DTYPES
        },
    )
    SCATTER_BATCH = OverloadTable(
        scatter_batch,
        {
            d: [
                a2[d], a2[i32], i32, i32, i32, a1[i32], a1[wp.uint64], GroupSumPass,
                a1[f64], a1[i32], a1[i32], a1[i32], a1[i32],
            ]
            for d in _DTYPES
        },
    )  # fmt: skip
    PROJECT_POINTS = OverloadTable(project_points, {d: [a2[d], a1[wp.vec3]] for d in _DTYPES})
    walk = [wp.uint64, wp.float32]
    BALL_CORE_FLAGS = OverloadTable(
        ball_core_flags, {d: [a2[d], a1[wp.vec3], *walk, d, i32, i32, a1[wp.bool]] for d in _DTYPES}
    )
    BALL_CORE_FLAGS_TOGETHER = OverloadTable(
        ball_core_flags_together,
        {d: [a2[d], a1[wp.vec3], *walk, d, i32, i32, a1[i32], a1[wp.bool]] for d in _DTYPES},
    )
    CURVE_BALL_LINKS = OverloadTable(
        curve_ball_links,
        {
            d: [a2[d], a1[wp.vec3], wp.float32, d, i32, a1[wp.bool], a1[i32], a1[i32]]
            for d in _DTYPES
        },
    )
    BALL_GRAPH_HOOK_TOGETHER = OverloadTable(
        ball_graph_hook_together,
        {d: [a2[d], a1[wp.vec3], *walk, d, i32, a1[wp.bool], a1[i32], a1[i32]] for d in _DTYPES},
    )
    BALL_GRAPH_HOOK = OverloadTable(
        ball_graph_hook,
        {d: [a2[d], a1[wp.vec3], *walk, d, i32, a1[wp.bool], a1[i32]] for d in _DTYPES},
    )
    DBSCAN_LABELS = OverloadTable(
        dbscan_labels,
        {
            d: [a2[d], a1[wp.vec3], *walk, d, i32, a1[wp.bool], a1[i32], a1[i32], a1[i32]]
            for d in _DTYPES
        },
    )
    CLOSING_CENTROIDS = OverloadTable(
        closing_centroids, {d: [a1[f64], a1[f64], f64, a2[d]] for d in _DTYPES}
    )


_register_overloads()


def _declare_block_dims() -> None:
    """Declare the launch widths of this module's tiled kernels (precompile)."""
    declare_block_dims(revival_candidates, (REVIVAL_LANES,))
    for kernel in (ball_core_flags_together, ball_graph_hook_together):
        declare_block_dims(kernel, (WARP_BALL_BLOCK_DIM,))
    for width, kernel in ASSIGN_LANE_KERNELS.items():
        declare_block_dims(kernel, (width,))
    declare_block_dims(plusplus_block, (PLUSPLUS_BLOCK_SMALL, PLUSPLUS_BLOCK_LARGE))
    for kernel in EMEANS_BLOCK_KERNELS.values():
        declare_block_dims(kernel, (EMEANS_BLOCK,))


_declare_block_dims()
