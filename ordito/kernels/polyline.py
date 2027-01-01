from typing import Any

import warp as wp

from ordito.constants import (
    ALLCLOSE_ATOL_CONSTANT,
    ALLCLOSE_RTOL_CONSTANT,
    FLOAT32_INF_CONSTANT,
    TILE_1D,
)
from ordito.kernels.algorithms.box_runs import (
    RUN_BOUND_MARGIN,
    RUN_BOUND_MAX,
    RUN_ITEMS,
    RunGaps,
    RunLevels,
    climb_run_boxes,
    run_gap_sq,
    run_levels,
    warp_lane_of_min,
)
from ordito.kernels.array import (
    LOOP_CONDITION,
    LOOP_ROUND,
    append_slot_if,
    binary_search_index,
    binary_search_index_left,
    cross2,
    declare_block_dims,
    is_close_vec3,
    lift_vec2,
    loop_point,
    lowbias32,
    offset_owner,
    scanned_count,
    to_vec3d,
)
from ordito.kernels.predicates import (
    newell_term,
    orient2d,
    plane_basis,
    point_to_segment_distance,
    project_out_normal,
    vector_angle,
)
from ordito.kernels.reduce import (
    block_barrier,
    block_chunk_1d,
    block_max,
    block_min,
    block_running_sum,
    block_sum,
    commit_block_sum,
    commit_block_total,
    last_ticket,
    store_block_sum,
    store_block_total,
    sync_block,
    warp_lane_leads,
    warp_lanes_max_nonnegative,
    warp_min,
    warp_uniform_lanes,
)

wp.set_module_options({"enable_backward": False})


@wp.func
def segment_displacement(polyline: wp.array[wp.vec3], i: wp.int32) -> wp.vec3:
    """Displacement vector ``polyline[i + 1] - polyline[i]`` of segment ``i``."""
    return polyline[i + 1] - polyline[i]


@wp.func
def project_point_to_plane(p: wp.vec3, origin: wp.vec3, unit_normal: wp.vec3) -> wp.vec3:
    """Orthogonal projection of ``p`` onto the plane through ``origin`` with ``unit_normal``."""
    return p - unit_normal * wp.dot(p - origin, unit_normal)


@wp.func
def segment_length(start: wp.vec3, end: wp.vec3) -> wp.float32:
    return wp.length(end - start)


@wp.func
def ring_closing_flag(first: wp.vec3, last: wp.vec3) -> wp.int32:
    # ``polyline.is_closed``'s predicate (``endpoints_coincide``'s, below), on the device: ``1``
    # when the last point repeats the first within ``allclose``'s tolerance. Every thread of a
    # kernel that needs the closure evaluates it on the same two points, so all of them agree, and
    # the decision costs neither a launch of its own nor a readback.
    return wp.where(
        is_close_vec3(first, last, ALLCLOSE_RTOL_CONSTANT, ALLCLOSE_ATOL_CONSTANT),
        wp.int32(1),
        wp.int32(0),
    )


@wp.func
def closing_segment_flag(polyline: wp.array[wp.vec3], wrap_open: wp.int32) -> wp.int32:
    # ``1`` when ``closed=True`` adds a segment: the caller asked for the loop (``wrap_open``) and
    # the last point does not already repeat the first. That segment runs from ``polyline[n - 1]``
    # back to ``polyline[0]`` and is reached by wrapping the index, which is what
    # ``polyline_close``'s copy with the first point appended held at its slot ``n``. Evaluated per
    # thread on the same two points (``ring_closing_flag``), so the closure costs no readback; and
    # not at all on an open call, whose threads never load the endpoints for it.
    if wrap_open == 0:
        return wp.int32(0)
    n = polyline.shape[0]
    return wp.int32(1) - ring_closing_flag(polyline[0], polyline[n - 1])


@wp.kernel
def vertex_turning_angles(
    polyline: wp.array[wp.vec3], wrap_open: wp.int32, out_angles: wp.array[wp.float32]
) -> None:
    # One angle per vertex, written in its final slot: the angle between the segment arriving at
    # vertex ``j`` and the one leaving it, with segment ``k`` running from ``polyline[k]`` to
    # ``polyline[(k + 1) % n]``.
    #
    # Whether the ends coincide is ``ring_closing_flag`` -- ``is_closed``'s predicate -- evaluated
    # by every thread on the same two points, so neither a closure readback nor a launch of its own
    # sits in front of this one. A loop has ``n - 1`` segments and its
    # two ends are one vertex, so both take the angle between the last segment and the first; an
    # open polyline's ends have no angle and get 0. ``wrap_open`` is the caller's ``closed=True``
    # on a polyline whose ends do *not* coincide: the closing segment is reached by wrapping the
    # index -- ``n`` segments, and only vertex 0 closes -- which reproduces bit for bit what the
    # same kernel would compute over a ``polyline_close`` copy, without making the copy.
    j = wp.int32(wp.tid())
    n = polyline.shape[0]
    loop = ring_closing_flag(polyline[0], polyline[n - 1]) != 0
    n_segments = n - 1 + closing_segment_flag(polyline, wrap_open)
    before = j - 1
    after = j
    angle = wp.float32(0.0)
    if j == 0 or (j == n - 1 and n_segments == n - 1):
        before = n_segments - 1
        after = 0
    if (j != 0 and j != n - 1) or n_segments == n or loop:
        # ``vector_angle`` is scale-free, so the segments go in unnormalized.
        angle = vector_angle(
            polyline[loop_point(before + 1, n)] - polyline[before],
            polyline[loop_point(after + 1, n)] - polyline[after],
        )
    out_angles[j] = angle


@wp.func
def segment_range_distance(
    polyline: wp.array[wp.vec3], p: wp.vec3, begin: wp.int32, end: wp.int32, best: wp.float32
) -> wp.float32:
    # ``best`` lowered by the distance from ``p`` to each open segment ``begin .. end - 1``, in
    # order. The one segment loop of ``distance_to_segments`` and its sliced sibling: a minimum is
    # order-free, so however the segments are split over threads the answer is the same float.
    for i in range(begin, end):
        best = wp.min(best, point_to_segment_distance(polyline[i], polyline[i + 1], p))
    return best


@wp.func
def closing_segment_distance(
    polyline: wp.array[wp.vec3], wrap_open: wp.int32, p: wp.vec3, best: wp.float32
) -> wp.float32:
    # ``best`` lowered by the distance from ``p`` to the closing segment ``closed=True`` adds, when
    # it adds one (``closing_segment_flag``); tested after the open segments, in the order the
    # ``polyline_close`` copy put it in -- last.
    n = polyline.shape[0]
    if closing_segment_flag(polyline, wrap_open) != 0:
        best = wp.min(best, point_to_segment_distance(polyline[n - 1], polyline[0], p))
    return best


@wp.kernel
def distance_to_segments(
    points: wp.array[wp.vec3],
    polyline: wp.array[wp.vec3],
    wrap_open: wp.int32,
    out_distances: wp.array[wp.float32],
) -> None:
    # One thread per query over every segment. The closing segment ``closed=True`` adds is tested
    # *after* the open ones rather than by wrapping the loop index, so the ``points x segments``
    # loop carries no modulo, and in the same order the ``polyline_close`` copy put it in -- last.
    # ``distance_to_segment_slices`` is the same test with the segments split over a second grid
    # dimension, for a query count too small to fill the device.
    tid = wp.int32(wp.tid())
    p = points[tid]
    n = polyline.shape[0]
    best = segment_range_distance(polyline, p, 0, n - 1, wp.float32(FLOAT32_INF_CONSTANT))
    out_distances[tid] = closing_segment_distance(polyline, wrap_open, p, best)


# ``polyline_point_distance``'s slicing on CUDA: enough ``(query, slice)`` threads to fill the
# device, and slices no shorter than this many segments. Swept on this box over 272 to 65 536
# segments and 1 to 65 536 queries, answers byte-identical: 24x at 4 096 queries against 65 536
# segments, 1.6x at 65 536 against 65 536, 2.4x on a 272-segment loop at 4 096 queries, never
# slower.
# The lanes of a warp are consecutive *queries* in one slice, so they read the same segment and
# its loads broadcast; ordered the other way, lanes on different slices, it was 2-6x slower.
# Large products go to ``distance_to_segment_runs`` (``POINT_DISTANCE_RUNS_FROM_SEGMENTS_CUDA``).
POINT_DISTANCE_THREADS = 1 << 22
POINT_DISTANCE_MIN_SLICE = 32


@wp.kernel
def distance_to_segment_slices(
    points: wp.array[wp.vec3],
    polyline: wp.array[wp.vec3],
    wrap_open: wp.int32,
    slice_length: wp.int32,
    out_distances: wp.array[wp.float32],
) -> None:
    # ``distance_to_segments`` with the open segments split into slices of ``slice_length``, one
    # thread per ``(query, slice)`` and an ``atomic_min`` into the query's slot, which the caller
    # seeds with ``inf``; the last slice also tests the closing segment. A query count below the
    # device's width leaves one thread walking every segment serially -- a few thousand threads on
    # a 170-SM part -- and the slices are what fill it. The minimum is order-free and every
    # distance is the same expression on the same operands, so the answer is the unsliced one bit
    # for bit.
    slice_index, tid = wp.tid()
    p = points[tid]
    n = polyline.shape[0]
    begin = slice_index * slice_length
    end = wp.min(begin + slice_length, n - 1)
    best = segment_range_distance(polyline, p, begin, end, wp.float32(FLOAT32_INF_CONSTANT))
    if end == n - 1:
        best = closing_segment_distance(polyline, wrap_open, p, best)
    wp.atomic_min(out_distances, tid, best)


@wp.kernel
def segment_run_boxes(
    polyline: wp.array[wp.vec3],
    tickets: wp.array[wp.int32],
    out_lowers: wp.array[wp.vec3],
    out_uppers: wp.array[wp.vec3],
) -> None:
    # The box of each run of ``RUN_ITEMS`` consecutive open segments, then of every run above it
    # (``box_runs.climb_run_boxes``): a curve's order is its own space-filling one.
    k = wp.int32(wp.tid())
    n_open = polyline.shape[0] - 1
    first = RUN_ITEMS * k
    # A vertex that is not a number is passed over by ``wp.min``, here as in the distances.
    lower = polyline[first]
    upper = polyline[first]
    for i in range(first + 1, wp.min(first + RUN_ITEMS, n_open) + 1):
        lower = wp.min(lower, polyline[i])
        upper = wp.max(upper, polyline[i])
    climb_run_boxes(k, n_open, lower, upper, tickets, out_lowers, out_uppers)


# What a distance to a segment can lose to rounding, of the largest coordinate there is.
SEGMENT_DISTANCE_SLACK = wp.float32(1e-6)

# From how many segments, queries and (query, segment) pairs ``polyline_point_distance`` walks runs
# of segments instead of measuring every one. Swept 2027-01-01 on circles, wavy loops, random walks
# and helices, answers bit-identical. CUDA: 0.03-0.08x at 65 536 queries against 65 536 segments,
# 0.46-0.66x at 8 192 against 8 192, 0.70-1.0x at 8 192 against 4 096, 1.4-1.6x against 1 024.
# CPU: 0.25-0.37x at 1 000 queries against 257 segments, 0.02-0.05x against 8 192.
# A query nearly equidistant from the whole curve (a circle's exact centre) or a curve that fills
# its box (random points joined) opens most runs: 1.3-2.3x on CUDA at the gate and above, up to 90x
# at 64 queries, hence the floor on them; 0.9-1.3x on the CPU. An earlier pruned search, a thread a
# query testing a box at a time, was declined (2026-11-10: 0.31-0.46x only from 65 536 queries,
# 1.3-50x slower elsewhere); here a warp tests 32 boxes, or 32 segments, at once.
POINT_DISTANCE_RUNS_FROM_SEGMENTS_CUDA = 3072
POINT_DISTANCE_RUNS_FROM_QUERIES_CUDA = 4096
POINT_DISTANCE_RUNS_FROM_PAIRS_CUDA = 1 << 26
POINT_DISTANCE_RUNS_FROM_SEGMENTS_CPU = 128
POINT_DISTANCE_RUNS_FROM_PAIRS_CPU = 1 << 15


@wp.func
def box_gap_reach(distance: wp.float32, slack: wp.float32) -> wp.float32:
    # The squared gap past which no segment of a box is nearer than ``distance``, all rounding
    # counted; under the infinite one of a box already visited.
    return wp.min((distance + slack) * (distance + slack) * RUN_BOUND_MARGIN, RUN_BOUND_MAX)


@wp.kernel(enable_backward=False)
def distance_to_segment_runs(
    points: wp.array[wp.vec3],
    polyline: wp.array[wp.vec3],
    wrap_open: wp.int32,
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    out_distances: wp.array[wp.float32],
) -> None:
    # ``distance_to_segments`` over ``segment_run_boxes``' tree, a warp a query (CUDA only), by
    # ``proximity.closest_face_in_runs``' walk. A box is passed over only where its gap is past the
    # least distance so far and all its rounding, so the answer is the exhaustive one's bit for bit.
    tid = wp.int32(wp.tid())
    lane = tid % RUN_ITEMS
    p = points[tid // RUN_ITEMS]
    n_open = polyline.shape[0] - 1
    firsts, counts, top = run_levels(n_open)
    gaps = RunGaps()
    nodes = RunLevels()
    level = top + 0
    node = wp.int32(0)
    gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
    largest = wp.max(wp.abs(p))
    if lane < counts[level]:
        box = firsts[level] + lane
        gap = run_gap_sq(lowers, uppers, box, p)
        largest = wp.max(largest, wp.max(wp.max(-lowers[box], uppers[box])))
    slack = SEGMENT_DISTANCE_SLACK * wp.cast(-warp_min(-wp.cast(largest, wp.int32)), wp.float32)
    best = closing_segment_distance(polyline, wrap_open, p, wp.float32(FLOAT32_INF_CONSTANT))
    reach = box_gap_reach(best, slack)
    while True:
        nearest, nearest_lane = warp_lane_of_min(gap)
        if not nearest <= reach:
            level += 1
            if level > top:
                break
            gap = gaps[level]
            node = nodes[level]
            continue
        if lane == nearest_lane:
            gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
        child = RUN_ITEMS * node + nearest_lane
        slot = RUN_ITEMS * child + lane
        if level == 0:
            distance = FLOAT32_INF_CONSTANT + wp.float32(0.0)
            if slot < n_open:
                distance = point_to_segment_distance(polyline[slot], polyline[slot + 1], p)
            nearest = wp.cast(warp_min(wp.cast(distance, wp.int32)), wp.float32)
            if nearest < best:
                best = nearest
                reach = box_gap_reach(best, slack)
        else:
            gaps[level] = gap
            nodes[level] = node
            level -= 1
            node = child
            gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
            if slot < counts[level]:
                gap = run_gap_sq(lowers, uppers, firsts[level] + slot, p)
    if lane == 0:
        if not wp.isfinite(p):
            best = FLOAT32_INF_CONSTANT
        out_distances[tid // RUN_ITEMS] = best


@wp.kernel(enable_backward=False)
def distance_to_segment_runs_serial(
    points: wp.array[wp.vec3],
    polyline: wp.array[wp.vec3],
    wrap_open: wp.int32,
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    out_distances: wp.array[wp.float32],
) -> None:
    # ``distance_to_segment_runs`` in one thread, for the CPU device: down to the nearest run by the
    # nearest box of each level for a first distance, then every box in the curve's order.
    i = wp.int32(wp.tid())
    p = points[i]
    n_open = polyline.shape[0] - 1
    firsts, counts, top = run_levels(n_open)
    best = closing_segment_distance(polyline, wrap_open, p, wp.float32(FLOAT32_INF_CONSTANT))
    largest = wp.max(wp.abs(p))
    k = wp.int32(0)
    for step in range(top + 1):
        level = top - step
        begin = RUN_ITEMS * k
        least = FLOAT32_INF_CONSTANT + wp.float32(0.0)
        k = begin + 0
        for child in range(begin, wp.min(begin + RUN_ITEMS, counts[level])):
            box = firsts[level] + child
            gap = run_gap_sq(lowers, uppers, box, p)
            if gap < least:
                least = gap
                k = child
            if step == 0:
                largest = wp.max(largest, wp.max(wp.max(-lowers[box], uppers[box])))
    nearest = k + 0
    begin = RUN_ITEMS * nearest
    best = segment_range_distance(polyline, p, begin, wp.min(begin + RUN_ITEMS, n_open), best)
    slack = SEGMENT_DISTANCE_SLACK * largest
    reach = box_gap_reach(best, slack)
    level = top + 0
    k = wp.int32(0)
    while k < counts[level]:
        if run_gap_sq(lowers, uppers, firsts[level] + k, p) <= reach:
            if level > 0:
                level -= 1
                k = RUN_ITEMS * k
                continue
            if k != nearest:
                begin = RUN_ITEMS * k
                end = wp.min(begin + RUN_ITEMS, n_open)
                best = segment_range_distance(polyline, p, begin, end, best)
                reach = box_gap_reach(best, slack)
        k += 1
        # Past the last child of a node, on to the one after that node.
        while level < top and (k % RUN_ITEMS == 0 or k == counts[level]):
            k = (k - 1) // RUN_ITEMS + 1
            level += 1
    if not wp.isfinite(p):
        best = FLOAT32_INF_CONSTANT
    out_distances[i] = best


@wp.kernel
def distance_to_first_point(
    points: wp.array[wp.vec3], polyline: wp.array[wp.vec3], out_distances: wp.array[wp.float32]
) -> None:
    tid = wp.int32(wp.tid())
    out_distances[tid] = wp.length(points[tid] - polyline[0])


# A segment's sample count is formed in ``int64`` and capped here, above any count an array can
# hold: ``2 ** 32`` pieces a segment, so the sum over the ``int32``-many segments of a polyline
# stays below ``2 ** 63``. The ``float32`` twin is the cap the floored quotient is compared with
# before its cast (a cast of a quotient past the integer range is undefined: the CPU read it as
# ``INT_MIN``, which ``max(..., 1)`` turned into one piece, and CUDA saturated it, wrapping the
# scan negative). ``INT32_LIMIT`` is the largest count the ``int32`` steps and offsets store.
SEGMENT_STEP_CAP = wp.int64(4294967296)
SEGMENT_STEP_CAP_FLOAT = wp.float32(4294967296.0)
INT32_LIMIT = wp.int64(2147483647)


@wp.func
def segment_steps(
    polyline: wp.array[wp.vec3],
    step_size: wp.float32,
    wrap_open: wp.int32,
    bisect: wp.int32,
    i: wp.int32,
) -> wp.int64:
    # Samples segment ``i`` is split into, over ``n - 1`` segments, or ``n`` for ``closed=True``.
    # Slot ``n - 1`` is then the closing segment when ``closing_segment_flag`` adds one, and a zero
    # count when the input already repeats its first point: a segment with no samples, which the
    # offsets search in ``segment_parameter`` never selects, so the output is the
    # ``n - 1``-segment one. That is what lets the host size the launch without asking whether
    # the ends coincide. At most ``SEGMENT_STEP_CAP``; a NaN length takes one piece, as a
    # zero-length segment does. Shared by ``segment_step_counts``, ``segment_step_offsets_block``
    # and ``polyline_upsample_count``.
    n = polyline.shape[0]
    if i == n - 1 and closing_segment_flag(polyline, wrap_open) == 0:
        return wp.int64(0)
    length = wp.length(polyline[loop_point(i + 1, n)] - polyline[i])
    if bisect == 0:
        quotient = wp.floor(length / step_size)
        if quotient >= SEGMENT_STEP_CAP_FLOAT:
            return SEGMENT_STEP_CAP
        if quotient >= wp.float32(1.0):
            return wp.int64(quotient)
        return wp.int64(1)
    # Halve every piece until it is no longer than the step: the smallest power of two whose
    # pieces fit, tested on the piece length itself so a segment exactly ``2 ** k`` steps long
    # stops at ``2 ** k``.
    pieces = wp.int64(1)
    while length > step_size * wp.float32(pieces) and pieces < SEGMENT_STEP_CAP:
        pieces = pieces * wp.int64(2)
    return pieces


@wp.func
def stored_step_count(count: wp.int64) -> wp.int32:
    # A count as the ``int32`` steps and offsets store it, or ``-1`` past ``INT32_LIMIT``: a count
    # that cannot be represented written negative, which ``array.flag_wrapped_scan`` and
    # ``segment_step_offsets_block`` flag as they do a wrapped scan.
    return wp.where(count > INT32_LIMIT, wp.int32(-1), wp.int32(count))


@wp.kernel
def segment_step_counts(
    polyline: wp.array[wp.vec3],
    step_size: wp.float32,
    wrap_open: wp.int32,
    bisect: wp.int32,
    out_steps: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # ``segment_steps`` of every segment, into the steps the gather reads and into the counts slot
    # of the offsets ``_common.scan_count_checked`` scans; a short polyline takes
    # ``segment_step_offsets_block`` instead.
    i = wp.int32(wp.tid())
    steps = stored_step_count(segment_steps(polyline, step_size, wrap_open, bisect, i))
    out_steps[i] = steps
    out_counts[i] = steps


@wp.kernel
def segment_step_offsets_block(
    polyline: wp.array[wp.vec3],
    step_size: wp.float32,
    wrap_open: wp.int32,
    bisect: wp.int32,
    out_steps: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
) -> None:
    # ``segment_step_counts`` and the scan of its counts as one block, for a short polyline: each
    # segment's count, and the ``n_segments + 1`` offsets (a leading zero, then the inclusive scan)
    # by ``arc_length_table_block``'s carried chunk scan (``reduce.block_running_sum``). An integer
    # sum is exact, so the offsets equal the device-wide scan's. ``out_offsets`` holds one slot
    # more, set when the output would pass ``INT32_LIMIT`` points: a count stored negative
    # (``stored_step_count``), or a negative partial sum, which the first wrapped one of counts no
    # larger than ``INT32_LIMIT`` always is (``array.flag_wrapped_scan``'s test, needing no
    # neighbour here). Warp's tile scan takes no ``int64``, so the scan stays ``int32``.
    _block, lane = wp.tid()
    n_segments = out_steps.shape[0]
    if lane == 0:
        out_offsets[0] = wp.int32(0)
        out_offsets[n_segments + 1] = wp.int32(0)
    carry = wp.int32(0)
    for start in range(0, n_segments, wp.block_dim()):
        i = start + lane
        steps = wp.int32(0)
        if i < n_segments:
            steps = stored_step_count(segment_steps(polyline, step_size, wrap_open, bisect, i))
            out_steps[i] = steps
        running, carry = block_running_sum(steps, carry)
        if i < n_segments:
            out_offsets[i + 1] = running
            if steps < 0 or running < 0:
                out_offsets[n_segments + 1] = wp.int32(1)


@wp.kernel
def polyline_upsample_count(
    polyline: wp.array[wp.vec3],
    step_size: wp.float32,
    wrap_open: wp.int32,
    bisect: wp.int32,
    out_total: wp.array[wp.int64],
) -> None:
    # The sum of ``segment_steps`` over every segment, lane-strided into ``out_total[0]`` (zeroed by
    # the caller), one integer atomic a block: exact and order-free, so it needs no deterministic
    # form. ``wrap_open`` adds the closing segment's slot, as in ``_upsample``.
    chunk, lane = wp.tid()
    n = polyline.shape[0]
    n_segments = wp.where(wrap_open != 0, n, n - 1)
    offset, count = block_chunk_1d(n_segments, chunk)
    if count <= 0:
        return
    local = wp.int64(0)
    for k in range(lane, count, wp.block_dim()):
        local += segment_steps(polyline, step_size, wrap_open, bisect, offset + k)
    commit_block_total(lane, local, out_total, 0)


@wp.func
def segment_parameter(
    offsets: wp.array[wp.int32], steps: wp.array[wp.int32], j: wp.int32
) -> tuple[wp.int32, wp.float32]:
    # Which segment output sample ``j`` belongs to, and its parameter in ``[0, 1)`` along that
    # segment. ``offsets`` is the exclusive scan of ``steps``, so the containing segment is the last
    # offset not past ``j`` -- ``binary_search_index`` returns the first strictly greater, hence the
    # ``- 1``.
    segment = offset_owner(offsets, j)
    k = j - offsets[segment]
    return segment, wp.float32(k) / wp.float32(steps[segment])


@wp.kernel
def upsample_gather(
    polyline: wp.array[wp.vec3],
    offsets: wp.array[wp.int32],
    steps: wp.array[wp.int32],
    out_points: wp.array[wp.vec3],
) -> None:
    # ``loop_point`` reaches the closing segment's end, the first point (``segment_step_counts``).
    j = wp.int32(wp.tid())
    segment, weight = segment_parameter(offsets, steps, j)
    n = polyline.shape[0]
    out_points[j] = wp.lerp(polyline[segment], polyline[loop_point(segment + 1, n)], weight)


CURVATURE_EPS = wp.float32(1.0e-6)


@wp.func
def plane_normal(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> tuple[wp.vec3, wp.bool]:
    """
    Return the plane normal of segment vectors ``a``, ``b``, ``c``, plus whether they are collinear.

    Returns whichever of ``b x (a + c)`` and ``b x (a - c)`` has the larger magnitude, which stays
    well-defined when ``a`` and ``c`` are nearly parallel or anti-parallel.

    The degeneracy test is scale-free: it reads ``sin^2`` of the angle between ``b`` and the chosen
    sum/difference (``length_sq(normal) / (length_sq(b) * length_sq(reference))``), not an absolute
    cross-product magnitude. ``length_sq(normal)`` scales as the *4th power* of the coordinate
    scale, so comparing it to a fixed absolute epsilon silently reclassifies an ordinary
    non-collinear bend as degenerate once the polyline's coordinates drop a couple of orders of
    magnitude below 1, collapsing a fitted arc to its straight chord.

    ``scale`` still needs a floor against a genuinely zero-length ``b`` or reference vector, which
    makes the ratio vacuously small regardless of angle -- but the floor has to be an *exact*-zero
    test and not another fixed epsilon, since ``scale`` is the same 4th-power quantity the ratio
    exists to stop comparing against a constant. A duplicated (bit-identical) point makes ``b`` or
    ``reference`` the exact zero vector at any coordinate scale, which is what the floor tests for.
    """
    n1 = wp.cross(b, a + c)
    n2 = wp.cross(b, a - c)
    if wp.length_sq(n1) >= wp.length_sq(n2):
        normal = n1
        reference = a + c
    else:
        normal = n2
        reference = a - c
    scale = wp.length_sq(b) * wp.length_sq(reference)
    degenerate = scale <= wp.float32(0.0) or wp.length_sq(normal) < CURVATURE_EPS * scale
    return normal, degenerate


@wp.func
def endpoint_normals(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> tuple[wp.vec3, wp.vec3]:
    """
    In-plane unit normals at the two ends of segment ``b`` bracketed by neighbours ``a``, ``c``.

    Rotate each segment 90 degrees within the fitted plane (``plane_normal``) and average the edge
    normal with each neighbour's normal. Returns two zero vectors when the segments are (nearly)
    collinear, signalling the caller to fall back to a
    straight chord.
    """
    normal, degenerate = plane_normal(a, b, c)
    if degenerate:
        return wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0)
    nod = wp.normalize(wp.cross(normal, b))
    no = wp.normalize(nod + wp.normalize(wp.cross(normal, a)))
    nd = wp.normalize(nod + wp.normalize(wp.cross(normal, c)))
    return no, nd


@wp.func
def arc_point(po: wp.vec3, pd: wp.vec3, no: wp.vec3, nd: wp.vec3, t: wp.float32) -> wp.vec3:
    """
    Point at parameter ``t`` in ``[0, 1]`` along the circular arc from ``po`` to ``pd``.

    The arc is the one whose unit end-normals are ``no`` and ``nd``; its midpoint offset from the
    chord is the ``(|chord| / 2) * tan(theta / 4)`` sagitta, generalised here to every ``t`` for
    multi-point subdivision. Degenerate inputs (zero-length chord, collinear neighbours
    signalled by zero normals, straight/near-straight arc, or a cusp) collapse to the straight
    chord ``po + t * (pd - po)``, so ``t == 0`` always returns ``po`` exactly.
    """
    b = pd - po
    chord = wp.length(b)
    linear = wp.lerp(po, pd, t)
    if chord < CURVATURE_EPS:
        # ``linear``, not a bare ``po``, to match the docstring's straight-chord contract and its
        # sibling degenerate branches below -- numerically indistinguishable here (``t * chord`` is
        # already under ``CURVATURE_EPS``), but ``linear`` is exactly ``po`` at ``t == 0`` too, so
        # the "t == 0 returns po exactly" guarantee is unaffected.
        return linear
    # Zero end-normals are the collinear sentinel from endpoint_normals; unit normals have norm 1.
    if wp.length_sq(no) < 0.5 or wp.length_sq(nd) < 0.5:
        return linear
    theta = vector_angle(no, nd)
    if theta < CURVATURE_EPS:
        return linear
    tangent = wp.normalize(b)
    # wp.sign is -1 below zero and +1 otherwise, matching the guard this replaces.
    bulge = wp.sign(wp.dot(b, nd - no)) * (no + nd)
    m = project_out_normal(bulge, tangent)  # bulge direction, orthogonalised against the chord
    if wp.length_sq(m) < CURVATURE_EPS:
        return linear
    m = wp.normalize(m)
    alpha = 0.5 * theta
    radius = chord / (2.0 * wp.sin(alpha))
    center = 0.5 * (po + pd) - radius * wp.cos(alpha) * m
    phi = (2.0 * t - 1.0) * alpha
    return center + radius * (wp.cos(phi) * m + wp.sin(phi) * tangent)


@wp.kernel
def smooth_upsample_gather(
    polyline: wp.array[wp.vec3],
    offsets: wp.array[wp.int32],
    steps: wp.array[wp.int32],
    closed: wp.int32,
    out_points: wp.array[wp.vec3],
) -> None:
    # A loop is ``closed=True`` *or* an input whose last point already repeats its first -- the
    # module's convention -- and which of the two decides the distinct-vertex count ``m``: the
    # repeated point is one vertex, the appended closing segment (``segment_step_counts``) is not
    # a new one. Both are evaluated per thread, so ``polyline_smooth_upsample`` asks the host
    # nothing about the closure.
    j = wp.int32(wp.tid())
    segment, t = segment_parameter(offsets, steps, j)
    n = polyline.shape[0]
    po = polyline[segment]
    pd = polyline[loop_point(segment + 1, n)]
    repeated = ring_closing_flag(polyline[0], polyline[n - 1])
    # Locate the vertices bracketing this segment; interior segments fit a curvature arc, boundary
    # segments of an open polyline (missing a neighbour) stay linear.
    has_neighbours = 0
    prev_index = 0
    next_index = 0
    if closed == 1 or repeated == 1:
        m = n - repeated  # distinct vertices: a repeated last point is the first one
        prev_index = (segment - 1 + m) % m
        next_index = (segment + 2) % m
        has_neighbours = 1
    elif segment >= 1 and segment + 2 <= n - 1:
        prev_index = segment - 1
        next_index = segment + 2
        has_neighbours = 1
    if has_neighbours == 0:
        out_points[j] = wp.lerp(po, pd, t)
        return
    no, nd = endpoint_normals(po - polyline[prev_index], pd - po, polyline[next_index] - pd)
    out_points[j] = arc_point(po, pd, no, nd, t)


@wp.func
def seam_repeats_first(polyline: wp.array[wp.vec3], wrap_open: wp.int32) -> wp.int32:
    # ``1`` when a ``closed=True`` arc-length table (``arc_segment_lengths``) ends in the
    # zero-length stand-in for a closing segment the input already had -- its last entry is then
    # no point of the loop, and a walk or a search over the table stops one entry short.
    return wrap_open - closing_segment_flag(polyline, wrap_open)


@wp.func
def arc_table_segment(polyline: wp.array[wp.vec3], wrap_open: wp.int32, i: wp.int32) -> wp.float32:
    # Segment ``i`` of an arc-length table, the entry ``arc_segment_lengths`` writes at slot
    # ``i + 1``: ``polyline[i] -> polyline[i + 1]``, or for ``i == n - 1`` the closing segment back
    # to the first point when ``closing_segment_flag`` adds one and an exact ``0`` otherwise.
    n = polyline.shape[0]
    length = wp.float32(0.0)
    if i < n - 1:
        length = segment_length(polyline[i], polyline[i + 1])
    elif closing_segment_flag(polyline, wrap_open) != 0:
        length = segment_length(polyline[n - 1], polyline[0])
    return length


# Five-point Gauss-Legendre rule on ``[-1, 1]`` (the centre node and the two symmetric pairs),
# applied on ``HERMITE_ARC_PIECES`` equal pieces of a span's parameter range by
# ``hermite_arc_length``. A Catmull-Rom span's speed is the square root of a quartic, smooth
# wherever the span does not stop, so the composite rule is exact to ``float32`` on every span the
# tests draw, and needs no table of the curve.
GAUSS_NODE_1 = wp.float32(0.5384693101056831)
GAUSS_NODE_2 = wp.float32(0.906179845938664)
GAUSS_WEIGHT_0 = wp.float32(0.5688888888888889)
GAUSS_WEIGHT_1 = wp.float32(0.4786286704993665)
GAUSS_WEIGHT_2 = wp.float32(0.2369268850561891)
HERMITE_ARC_PIECES = 4
# Safeguarded Newton steps ``hermite_parameter_at`` takes at most, and the residual, as a fraction
# of the span's length, at which it stops early: ``2 ** -20``, past what the ``float32`` table
# resolves.
HERMITE_NEWTON_STEPS = wp.int32(12)
HERMITE_NEWTON_TOLERANCE = wp.float32(9.5367431640625e-07)

# ``polyline_resample``'s ``interpolation`` selector, read by the arc-length table kernels
# (``arc_table_span``) and ``resample_interp``: chords between the points, or the centripetal
# Catmull-Rom curve through them.
INTERPOLATION_LINEAR = wp.int32(0)
INTERPOLATION_CATMULL_ROM = wp.int32(1)


@wp.func
def hermite_point(
    start: wp.vec3, end: wp.vec3, start_tangent: wp.vec3, end_tangent: wp.vec3, t: wp.float32
) -> wp.vec3:
    # The cubic Hermite span from ``start`` to ``end`` with the given end tangents, at ``t``.
    t2 = t * t
    t3 = t2 * t
    return (
        (wp.float32(2.0) * t3 - wp.float32(3.0) * t2 + wp.float32(1.0)) * start
        + (t3 - wp.float32(2.0) * t2 + t) * start_tangent
        + (wp.float32(3.0) * t2 - wp.float32(2.0) * t3) * end
        + (t3 - t2) * end_tangent
    )


@wp.func
def hermite_speed(
    start: wp.vec3, end: wp.vec3, start_tangent: wp.vec3, end_tangent: wp.vec3, t: wp.float32
) -> wp.float32:
    # ``|d hermite_point / dt|`` at ``t``.
    t2 = t * t
    chord = wp.float32(6.0) * (t - t2)
    return wp.length(
        chord * (end - start)
        + (wp.float32(3.0) * t2 - wp.float32(4.0) * t + wp.float32(1.0)) * start_tangent
        + (wp.float32(3.0) * t2 - wp.float32(2.0) * t) * end_tangent
    )


@wp.func
def hermite_arc_length(
    start: wp.vec3, end: wp.vec3, start_tangent: wp.vec3, end_tangent: wp.vec3, t: wp.float32
) -> wp.float32:
    # Arc length of the Hermite span over ``[0, t]``: the composite five-point Gauss-Legendre rule
    # on ``HERMITE_ARC_PIECES`` equal pieces. The piece bounds advance as a running sum, not as a
    # cast of the unrolled loop index (CLAUDE.md §1.6).
    half = t / wp.float32(2 * HERMITE_ARC_PIECES)
    middle = half
    total = wp.float32(0.0)
    for _piece in range(HERMITE_ARC_PIECES):
        offset1 = half * GAUSS_NODE_1
        offset2 = half * GAUSS_NODE_2
        total += (
            GAUSS_WEIGHT_0 * hermite_speed(start, end, start_tangent, end_tangent, middle)
            + GAUSS_WEIGHT_1
            * (
                hermite_speed(start, end, start_tangent, end_tangent, middle - offset1)
                + hermite_speed(start, end, start_tangent, end_tangent, middle + offset1)
            )
            + GAUSS_WEIGHT_2
            * (
                hermite_speed(start, end, start_tangent, end_tangent, middle - offset2)
                + hermite_speed(start, end, start_tangent, end_tangent, middle + offset2)
            )
        )
        middle = middle + wp.float32(2.0) * half
    return total * half


@wp.func
def hermite_parameter_at(
    start: wp.vec3,
    end: wp.vec3,
    start_tangent: wp.vec3,
    end_tangent: wp.vec3,
    target: wp.float32,
    span_length: wp.float32,
) -> wp.float32:
    # The parameter at which the span's arc length from ``start`` reaches ``target``, of a span
    # ``span_length`` long (positive): Newton's method on ``hermite_arc_length``, its step kept
    # inside a bracket that every evaluation narrows and replaced by the bracket's midpoint when it
    # leaves it or the span stops (zero speed), so it converges on any span. A ``while`` loop, so
    # the twenty-speed quadrature is not unrolled once a step.
    lower = wp.float32(0.0)
    upper = wp.float32(1.0)
    t = wp.clamp(target / span_length, wp.float32(0.0), wp.float32(1.0))
    tolerance = HERMITE_NEWTON_TOLERANCE * span_length
    step = wp.int32(0)
    while step < HERMITE_NEWTON_STEPS:
        excess = hermite_arc_length(start, end, start_tangent, end_tangent, t) - target
        if wp.abs(excess) <= tolerance:
            break
        if excess > wp.float32(0.0):
            upper = t
        else:
            lower = t
        speed = hermite_speed(start, end, start_tangent, end_tangent, t)
        candidate = wp.float32(0.5) * (lower + upper)
        if speed > wp.float32(0.0):
            newton = t - excess / speed
            if newton > lower and newton < upper:
                candidate = newton
        t = candidate
        step += 1
    return t


@wp.func
def catmull_rom_span(
    polyline: wp.array[wp.vec3], wrap_open: wp.int32, i: wp.int32
) -> tuple[wp.vec3, wp.vec3, wp.vec3, wp.vec3]:
    # Span ``i`` of the centripetal Catmull-Rom curve through the polyline, in Hermite form:
    # ``(start, end, start tangent, end tangent)``, three.js's ``CatmullRomCurve3`` with
    # ``"centripetal"`` knots. A closed curve runs through the ``m`` distinct points of the loop (a
    # repeated first point is dropped, ``seam_repeats_first``) and its neighbours wrap; an open
    # one takes the end neighbours mirrored through the end points, as three.js does. The knot
    # interval of two points is the square root of their distance. Where three.js substitutes a unit
    # interval for an interval under ``1e-4`` (an absolute length, so it depends on the units), only
    # an exactly repeated point is degenerate here: its interval is zero and nothing else divides
    # by zero. A zero-length span is that point with zero tangents (three.js gives it unit knots and
    # a small loop), and a repeated neighbour takes the span's own interval, as in three.js.
    n = polyline.shape[0]
    start = polyline[i]
    end = start
    previous = start
    following = start
    if wrap_open != 0:
        m = n - seam_repeats_first(polyline, wrap_open)
        end = polyline[(i + 1) % m]
        previous = polyline[(i + m - 1) % m]
        following = polyline[(i + 2) % m]
    else:
        end = polyline[i + 1]
        previous = wp.where(i > 0, polyline[wp.max(i - 1, 0)], wp.float32(2.0) * start - end)
        following = wp.where(
            i + 2 < n, polyline[wp.min(i + 2, n - 1)], wp.float32(2.0) * end - start
        )
    interval = wp.sqrt(wp.length(end - start))
    if interval == wp.float32(0.0):
        return start, end, wp.vec3(), wp.vec3()
    before = wp.sqrt(wp.length(start - previous))
    after = wp.sqrt(wp.length(following - end))
    before = wp.where(before == wp.float32(0.0), interval, before)
    after = wp.where(after == wp.float32(0.0), interval, after)
    start_tangent = (
        (start - previous) / before
        - (end - previous) / (before + interval)
        + (end - start) / interval
    ) * interval
    end_tangent = (
        (end - start) / interval
        - (following - start) / (interval + after)
        + (following - end) / after
    ) * interval
    return start, end, start_tangent, end_tangent


@wp.func
def arc_table_span(
    polyline: wp.array[wp.vec3], wrap_open: wp.int32, interpolation: wp.int32, i: wp.int32
) -> wp.float32:
    # Entry ``i`` of an arc-length table under ``interpolation``: ``arc_table_segment``'s chord, or
    # the Catmull-Rom span's arc length (``catmull_rom_span``), with the table's slots: ``n - 1``
    # spans open, ``n`` closed, and a zero in the closing slot when the input repeats its first
    # point (``seam_repeats_first``).
    if interpolation == INTERPOLATION_LINEAR:
        return arc_table_segment(polyline, wrap_open, i)
    n = polyline.shape[0]
    n_spans = wp.where(wrap_open != 0, n - seam_repeats_first(polyline, wrap_open), n - 1)
    if i >= n_spans:
        return wp.float32(0.0)
    start, end, start_tangent, end_tangent = catmull_rom_span(polyline, wrap_open, i)
    return hermite_arc_length(start, end, start_tangent, end_tangent, wp.float32(1.0))


@wp.kernel
def arc_segment_lengths(
    polyline: wp.array[wp.vec3],
    wrap_open: wp.int32,
    interpolation: wp.int32,
    out_cumulative: wp.array[wp.float32],
) -> None:
    # Segment lengths for an arc-length table, launched over ``n - 1`` segments or ``n`` for
    # ``closed=True``. The closing slot ``n - 1`` holds the segment back to the first point when
    # ``closing_segment_flag`` adds one and an exact ``0`` when the input already repeats it, so
    # the scan's prefix is the ``n - 1``-segment table and its last entry duplicates the one
    # before (``seam_repeats_first`` tells the consumers to ignore it). One kernel rather than a
    # ``wp.map`` of ``segment_length`` over ``polyline[:-1]`` / ``polyline[1:]``: a map cannot wrap
    # the index, and the same arithmetic without the map's host-side resolution.
    #
    # Written one slot along, into the table itself, with thread 0 writing its leading zero: the
    # caller then scans ``out_cumulative[1:]`` in place, the same values at the same positions a
    # separate lengths buffer held, so neither that buffer nor a zero-fill of the table is needed.
    i = wp.int32(wp.tid())
    if i == 0:
        out_cumulative[0] = wp.float32(0.0)
    out_cumulative[i + 1] = arc_table_span(polyline, wrap_open, interpolation, i)


@wp.kernel
def arc_length_table_block(
    polyline: wp.array[wp.vec3],
    wrap_open: wp.int32,
    interpolation: wp.int32,
    out_cumulative: wp.array[wp.float32],
) -> None:
    # ``arc_segment_lengths`` and the scan of its table as one block, for a short polyline: the
    # same segments (``arc_table_span``), summed a block-wide chunk at a time with the running
    # sum carried across chunks (``reduce.block_running_sum``), so the table is written whole in
    # one launch. The two forms differ in the scan's summation order alone; both are fixed. On the
    # CPU device the block is one lane, which sums in index order as the scan does.
    _block, lane = wp.tid()
    n_segments = out_cumulative.shape[0] - 1
    if lane == 0:
        out_cumulative[0] = wp.float32(0.0)
    carry = wp.float32(0.0)
    for start in range(0, n_segments, wp.block_dim()):
        i = start + lane
        length = wp.float32(0.0)
        if i < n_segments:
            length = arc_table_span(polyline, wrap_open, interpolation, i)
        running, carry = block_running_sum(length, carry)
        if i < n_segments:
            out_cumulative[i + 1] = running


@wp.kernel
def greedy_downsample_indices(
    cumulative_lengths: wp.array[wp.float32],
    step_size: wp.float32,
    polyline: wp.array[wp.vec3],
    wrap_open: wp.int32,
    out_indices: wp.array[wp.int32],
) -> None:
    # Single-thread greedy walk (dim == 1): the selection is sequential because each kept point
    # moves the reference the next one is measured from.
    #
    # **Kept for short polylines only**, and it is `polyline_downsample`'s
    # ``_DOWNSAMPLE_DOUBLING_FROM`` that decides. The walk is a few tens of nanoseconds a point, so
    # it is the cheapest thing available until the point count pays for the handful of launches
    # the parallel form below costs (``graph.pointer_jump_schedule``); the crossover is on that
    # constant, measured at 0.89x serial-over-jumped at 1 024 points and 1.15x at 2 048.
    #
    # Being serial, the walk knows each kept point's rank as it keeps it, so it writes the kept
    # entries' indices compacted from ``out_indices[1]`` and their count into ``out_indices[0]``
    # (``out_indices`` is one longer than the table): no flags to zero, no scan, and the gather
    # (``gather_walked_points``) reads the indices directly. Indices rather than the points
    # themselves: a point copy is a load the single thread would wait on per kept point, which
    # measured 1.5-3x slower in device time than the flag stores it replaced. ``polyline`` is read
    # for the closure (``seam_repeats_first``).
    #
    # With ``cumulative_lengths`` empty the walk forms the table itself, as a running sum of the
    # segments ``arc_segment_lengths`` would write (``arc_table_segment``) -- the one thread visits
    # every entry in order anyway, so the table's launch, buffer and scan buy it nothing. That is
    # the CPU device's scan bit for bit (a sequential sum in the same order); on CUDA it differs
    # from the tree scan the pointer-doubling branch reads by rounding only.
    from_table = cumulative_lengths.shape[0] > 0
    n_table = wp.where(from_table, cumulative_lengths.shape[0], polyline.shape[0] + wrap_open)
    n = n_table - seam_repeats_first(polyline, wrap_open)
    out_indices[1] = 0
    count = wp.int32(1)
    running = wp.float32(0.0)
    if from_table:
        running = cumulative_lengths[0]
    last = running
    for i in range(1, n):
        if from_table:
            running = cumulative_lengths[i]
        else:
            running = running + arc_table_segment(polyline, wrap_open, i - 1)
        if running - last >= step_size:
            count += 1
            out_indices[count] = i
            last = running
    out_indices[0] = count


@wp.kernel
def gather_walked_points(
    polyline: wp.array[wp.vec3], indices: wp.array[wp.int32], out_points: wp.array[wp.vec3]
) -> None:
    # The kept points of ``greedy_downsample_indices``, whose indices sit behind their count. Entry
    # ``n`` of a ``closed=True`` table is the first point again (``loop_point``).
    j = wp.int32(wp.tid())
    out_points[j] = polyline[loop_point(indices[j + 1], polyline.shape[0])]


@wp.kernel
def greedy_successors(
    cumulative_lengths: wp.array[wp.float32],
    step_size: wp.float32,
    polyline: wp.array[wp.vec3],
    wrap_open: wp.int32,
    out_successor: wp.array[wp.int32],
    out_keep: wp.array[wp.int32],
) -> None:
    # The greedy walk's step function, for every point at once: ``out_successor[i]`` is the point
    # the walk would keep next *if* it had just kept ``i``, or ``n`` when the polyline ends first.
    # The walk is then the orbit of 0 under this map, which ``double_greedy_orbit`` below
    # enumerates in a logarithmic number of rounds instead of ``n`` steps. Thread 0 also seeds that
    # orbit -- the walk always keeps the first point -- so the caller's zeroed mask needs no
    # separate write.
    #
    # A hand-written lower bound rather than ``array.binary_search_index_left`` because the
    # predicate has to be **the serial kernel's, character for character**: ``cum[mid] - base`` and
    # ``cum[mid] - step`` are not the same test in float32, so searching on a shifted key would
    # move the accepted set at the boundary. It is monotone in ``mid`` because ``cum`` is
    # non-decreasing, which is what makes the search valid at all.
    #
    # The search stops at ``n_walk``, one short of the table when its last entry is a closed
    # input's repeated first point (``seam_repeats_first``), and "no successor" is still the
    # table length ``n`` -- the absorbing state ``double_greedy_orbit`` reads off the buffer size.
    # So that entry is never reached, and every other successor is the one the table without it
    # gives: the same search over the same prefix.
    i = wp.int32(wp.tid())
    n = cumulative_lengths.shape[0]
    n_walk = n - seam_repeats_first(polyline, wrap_open)
    if i == 0:
        out_keep[0] = 1
    base = cumulative_lengths[i]
    lo = i + 1
    hi = n_walk
    while lo < hi:
        mid = (lo + hi) // 2
        if cumulative_lengths[mid] - base >= step_size:
            hi = mid
        else:
            lo = mid + 1
    out_successor[i] = wp.where(lo >= n_walk, n, lo)


@wp.kernel
def double_greedy_orbit(
    successor: wp.array[wp.int32],
    reached: wp.array[wp.int32],
    hops: wp.int32,
    out_squared: wp.array[wp.int32],
    out_keep: wp.array[wp.int32],
) -> None:
    # One pointer-jumping round, both halves in one launch. Given ``successor`` holding
    # ``succ^W`` and ``reached`` holding ``{succ^t(0) : t < W}``:
    #
    # **Spread.** Mark ``succ^(t + k W)(0)`` for each reached point and ``k < hops``, so the set
    # covers ``t < hops W``. Rounds with ``hops^rounds >= n + 1`` therefore cover the whole orbit,
    # whatever its length -- the walk advances by at least ``step_size`` each time, so the orbit is
    # at most ``n`` long. ``reached`` and ``out_keep`` are **the same buffer**, updated in place,
    # and that is safe *and* deliberate. Every write is ``1``, so a lost update is impossible; a
    # thread that happens to see a mark written this round propagates extra hops, which can only
    # mark other points of the same orbit (``succ`` of an orbit point is one). So intermediate
    # rounds are nondeterministic in *which* extra points they mark and the final answer is not,
    # because the round count alone guarantees completeness.
    #
    # **Power.** ``succ^(hops W)`` from ``succ^W``, for the next round: the same chase through the
    # old table. ``n`` is the absorbing state (the walk has run off the end) and stays absorbing,
    # and the chase stops there before it would index past the table. Ping-ponged rather than
    # written in place, and that is load-bearing: in place a thread could read a slot another
    # thread had already advanced, giving ``succ^(a + b)`` for uncontrolled ``a``, ``b`` -- which
    # breaks the round count's guarantee above.
    #
    # The two halves share a launch because neither reads what the other writes this round: the
    # spread reads ``successor``, which the power only reads too, and the power never touches the
    # mask.
    i = wp.int32(wp.tid())
    n = successor.shape[0]
    marking = reached[i] != 0
    j = successor[i]
    for _ in range(hops - 1):
        if j < n:
            if marking:
                out_keep[j] = 1
            j = successor[j]
    out_squared[i] = j


@wp.kernel
def gather_kept_points(
    inclusive: wp.array[wp.int32],
    polyline: wp.array[wp.vec3],
    out_points: wp.array[wp.vec3],
    out_indices: wp.array[wp.int32],
) -> None:
    # Compact the kept points of a downsample or a simplification from the in-place inclusive scan
    # of their 0/1 flags, in one launch: ``array.flatnonzero`` then ``array.gather`` is a scatter
    # of indices into their own buffer and a second pass through them. Entry ``n`` of a
    # ``closed=True`` table is the closing segment's end, the first point, hence the wrap.
    # ``out_indices`` -- the kept entries' own indices, which only the simplification returns --
    # may be ``None``, a null descriptor of length zero that no thread then writes.
    i = wp.int32(wp.tid())
    start, count = scanned_count(inclusive, i)
    if count != 0:
        out_points[start] = polyline[loop_point(i, polyline.shape[0])]
        if out_indices.shape[0] != 0:
            out_indices[start] = i


RDP_LINE_EPS = wp.float32(1.0e-7)  # libigl FLOAT_EPS: degenerate-segment threshold
RDP_SETTLED = wp.int32(-1)  # ``span_lo`` sentinel: this point's fate is decided


@wp.func
def rdp_loop_length(polyline: wp.array[wp.vec3], wrap_open: wp.int32) -> wp.int32:
    # Entries of the polyline the recursion runs over: ``n``, plus the closing point ``closed=True``
    # adds when the input does not already repeat its first (``closing_segment_flag``).
    # The caller's buffers are sized ``n + 1`` for ``closed=True`` whatever the answer, so entry
    # ``n`` of an input that already repeats its first point is a dead slot, settled and dropped.
    return polyline.shape[0] + closing_segment_flag(polyline, wrap_open)


@wp.func
def rdp_seed_point(
    span_lo: wp.array[wp.int32],
    span_hi: wp.array[wp.int32],
    keep: wp.array[wp.int32],
    i: wp.int32,
    n: wp.int32,
) -> None:
    # Ramer-Douglas-Peucker, level-synchronous: one round per level of the recursion tree instead
    # of one thread walking the whole tree. Round 0 puts every interior point in the single span
    # ``(0, n - 1)``; the two endpoints are kept unconditionally and never belong to a span.
    #
    # A span is identified by its **left endpoint**, and that is the whole reason there is no span
    # list to build or compact: the open spans at any level partition the polyline, so their left
    # endpoints are distinct and index a plain ``(n,)`` accumulator directly.
    #
    # Each per-point step of a round is one ``@wp.func`` here, shared by the four-launch round
    # (``rdp_seed_spans`` ... ``rdp_split_spans``) and the one-block loop (``rdp_simplify_block``).
    #
    # ``n`` is ``rdp_loop_length``; an index at or past it is the dead slot, settled and not kept.
    # ``keep`` holds ``0`` / ``1`` flags rather than a mask, so the caller scans it in place.
    if i == 0 or i >= n - 1:
        span_lo[i] = RDP_SETTLED
        span_hi[i] = RDP_SETTLED
        keep[i] = wp.where(i == n - 1 or i == 0, wp.int32(1), wp.int32(0))
    else:
        span_lo[i] = 0
        span_hi[i] = n - 1
        keep[i] = wp.int32(0)


@wp.kernel
def rdp_seed_spans(
    polyline: wp.array[wp.vec3],
    wrap_open: wp.int32,
    out_span_lo: wp.array[wp.int32],
    out_span_hi: wp.array[wp.int32],
    out_keep: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # Round 0 (``rdp_seed_point``). Thread 0 also seeds the round loop's ``state`` -- ``[levels
    # run, loop condition]`` -- so the loop needs no host upload of its own.
    i = wp.int32(wp.tid())
    if i == 0:
        out_state[LOOP_ROUND] = wp.int32(0)
        out_state[LOOP_CONDITION] = wp.int32(1)
    rdp_seed_point(out_span_lo, out_span_hi, out_keep, i, rdp_loop_length(polyline, wrap_open))


@wp.func
def rdp_arm_span(
    span_max: wp.array[wp.float32], span_argmax: wp.array[wp.int32], i: wp.int32
) -> None:
    # Arm span slot ``i``'s accumulators: no maximum yet, and an argmax past every valid index, so
    # ``atomic_min`` always wins.
    span_max[i] = -1.0
    span_argmax[i] = span_max.shape[0]


@wp.kernel
def rdp_begin_round(
    state: wp.array[wp.int32],
    out_span_max: wp.array[wp.float32],
    out_span_argmax: wp.array[wp.int32],
) -> None:
    # Round, pass 1 of 4: arm the per-span accumulators and clear the loop condition. Kept as its
    # own launch rather than folded into the split kernel (which knows each child span's slot)
    # because a ping-ponged pair of accumulators cannot be swapped inside a captured graph -- the
    # buffers are baked in at capture time. One extra ``dim=n`` launch per round buys the readback.
    #
    # ``state`` is read-and-incremented round-index/loop-condition scratch carried across launches
    # by the caller (the same buffer ``rdp_split_spans`` takes under this name), not a fresh
    # per-call answer -- it does not wear the ``out_`` prefix for that reason.
    i = wp.int32(wp.tid())
    if i == 0:
        state[LOOP_ROUND] = state[LOOP_ROUND] + 1
        state[LOOP_CONDITION] = 0
    rdp_arm_span(out_span_max, out_span_argmax, i)


@wp.func
def rdp_measure_point(
    polyline: wp.array[wp.vec3],
    span_lo: wp.array[wp.int32],
    span_hi: wp.array[wp.int32],
    squared_distances: wp.array[wp.float32],
    span_max: wp.array[wp.float32],
    i: wp.int32,
) -> None:
    # Every unsettled point measures itself against its span's chord and max-reduces into the
    # span's slot. One thread per *point* rather than per span, so a round costs the same whatever
    # shape the level has -- which is what makes the depth, and not the span sizes, the cost model.
    lo = span_lo[i]
    if lo >= 0:
        # Squared distance from ``polyline[i]`` to the chord ``polyline[lo] -> polyline[hi]``.
        # ``hi`` may be entry ``n`` of a ``closed=True`` loop, the first point again
        # (``loop_point``); ``lo`` and ``i`` lie strictly before it.
        start = polyline[lo]
        end = polyline[loop_point(span_hi[i], polyline.shape[0])]
        seg_sq_len = wp.length_sq(end - start)
        squared_distance = wp.float32(0.0)
        if seg_sq_len <= RDP_LINE_EPS:
            # Degenerate chord: distance to the shared point.
            squared_distance = wp.length_sq(polyline[i] - start)
        else:
            # ``igl::project_to_line`` with an unclamped parameter ``t``: the distance to the
            # line, not the segment.
            point = polyline[i]
            t = -wp.dot(end - start, start - point) / seg_sq_len
            squared_distance = wp.length_sq(point - wp.lerp(start, end, t))
        squared_distances[i] = squared_distance
        # A span's points are contiguous, so a warp mostly shares one: its lanes commit their
        # largest once (a NaN lane keys apart, and its warp commits lane by lane). On the first
        # levels a few spans hold every point, whose single addresses serialized the launch.
        lanes = warp_uniform_lanes(wp.where(squared_distance >= 0.0, lo, -2 - lo))
        if lanes != 0:
            largest = warp_lanes_max_nonnegative(lanes, squared_distance)
            if warp_lane_leads(lanes) != 0:
                wp.atomic_max(span_max, lo, largest)
        else:
            wp.atomic_max(span_max, lo, squared_distance)


@wp.kernel
def rdp_span_max(
    polyline: wp.array[wp.vec3],
    span_lo: wp.array[wp.int32],
    span_hi: wp.array[wp.int32],
    out_squared_distances: wp.array[wp.float32],
    out_span_max: wp.array[wp.float32],
) -> None:
    # Round, pass 2 of 4 (``rdp_measure_point``).
    i = wp.int32(wp.tid())
    rdp_measure_point(polyline, span_lo, span_hi, out_squared_distances, out_span_max, i)


@wp.func
def rdp_claim_argmax(
    span_lo: wp.array[wp.int32],
    squared_distances: wp.array[wp.float32],
    span_max: wp.array[wp.float32],
    span_argmax: wp.array[wp.int32],
    i: wp.int32,
) -> None:
    # Recover *which* point won. Reducing the index with ``atomic_min`` over every point holding
    # the span's maximum keeps the lowest such index, which is exactly what the strict '>' argmax
    # of the recursive form kept (Eigen maxCoeff, and libigl's tie convention).
    #
    # A packed ``(bits, ~index)`` int64 key would fold this into the measuring step --
    # ``wp.atomic_max`` on ``wp.int64`` works on both devices -- and is not used, because the float
    # comparison here is against a value this same expression produced, so it is exact without
    # reinterpreting bits.
    lo = span_lo[i]
    if lo >= 0 and squared_distances[i] >= span_max[lo]:
        wp.atomic_min(span_argmax, lo, i)


@wp.kernel
def rdp_span_argmax(
    span_lo: wp.array[wp.int32],
    squared_distances: wp.array[wp.float32],
    span_max: wp.array[wp.float32],
    out_span_argmax: wp.array[wp.int32],
) -> None:
    # Round, pass 3 of 4 (``rdp_claim_argmax``).
    i = wp.int32(wp.tid())
    rdp_claim_argmax(span_lo, squared_distances, span_max, out_span_argmax, i)


@wp.func
def rdp_split_point(
    squared_tolerance: wp.float32,
    span_max: wp.array[wp.float32],
    span_argmax: wp.array[wp.int32],
    span_lo: wp.array[wp.int32],
    span_hi: wp.array[wp.int32],
    keep: wp.array[wp.int32],
    i: wp.int32,
) -> wp.int32:
    # Split or settle point ``i``, returning ``1`` when it survives into the next level.
    # ``span_lo`` / ``span_hi`` are the point's span and are rewritten in place to its child span.
    #
    # The keep set is identical to the recursive form's by construction: there, everything starts
    # kept and a span within tolerance drops its interior; here, nothing starts kept and every
    # split point is kept. Both leave exactly the endpoints and the split points, because the
    # terminal spans partition the polyline. The loop terminates because a child span is strictly
    # narrower than its parent and a span two wide holds a single point, which settles either way.
    lo = span_lo[i]
    if lo < 0:
        return wp.int32(0)
    hi = span_hi[i]
    split = span_argmax[lo]
    # ``split <= lo or split >= hi`` catches an unresolved argmax -- ``split`` still at the sentinel
    # ``rdp_arm_span`` armed -- and settling the span turns what would be a read past the end of
    # the polyline on the next round into a dropped interior.
    #
    # It is **defensive and measured to be unreachable**, which is worth saying because the obvious
    # reason to expect otherwise is wrong: a non-finite coordinate does *not* produce it, because
    # ``wp.atomic_max`` does not propagate ``NaN`` (verified on both devices). So either some point
    # wrote a real maximum, and that same point then satisfies the ``>=`` in ``rdp_claim_argmax``
    # and resolves the index; or every interior distance was ``NaN``, the accumulator keeps the
    # ``-1.0`` it was armed with, and the tolerance test above settles the span first. Every
    # non-finite shape probed gives byte-identical answers with the two comparisons deleted.
    if span_max[lo] <= squared_tolerance or split <= lo or split >= hi:
        span_lo[i] = RDP_SETTLED  # the whole span is within tolerance, so its interior drops
        return wp.int32(0)
    if i == split:
        keep[i] = wp.int32(1)
        span_lo[i] = RDP_SETTLED
        return wp.int32(0)
    if i < split:
        span_hi[i] = split  # ``lo < i < split``, so the child span is never degenerate
    else:
        span_lo[i] = split
    return wp.int32(1)


@wp.kernel
def rdp_split_spans(
    squared_tolerance: wp.float32,
    span_max: wp.array[wp.float32],
    span_argmax: wp.array[wp.int32],
    span_lo: wp.array[wp.int32],
    span_hi: wp.array[wp.int32],
    state: wp.array[wp.int32],
    out_keep: wp.array[wp.int32],
) -> None:
    # Round, pass 4 of 4 (``rdp_split_point``). ``span_lo`` / ``span_hi`` are neither an input nor
    # the answer; ``state`` is the round loop's own condition, raised whenever a point survives
    # into the next level.
    i = wp.int32(wp.tid())
    if rdp_split_point(squared_tolerance, span_max, span_argmax, span_lo, span_hi, out_keep, i):
        # A plain store, not an atomic: one address, one value, nothing to serialize (the rule is
        # on ``array.LOOP_CONDITION``, which also says why the array must be zero-initialized).
        state[LOOP_CONDITION] = 1


# Polylines up to this many points are simplified by ``rdp_simplify_block`` -- the whole round loop
# as one block -- rather than by the captured four-launch round, on CUDA; the CPU device takes the
# block form at every size, where a launch grid is a serial loop anyway (1.5-5.4x from 64 to 8 192
# points, keep masks byte-identical). Measured on CUDA over a spiral and a random walk: 2.0-2.3x to
# 1 024 points, 1.6-1.7x at 2 048, 1.28-1.30x at 4 096, and 0.86-0.96x at 8 192, where each lane
# walks eight points a step and the device-wide form wins again. Past ``ear_clip_block``'s 1 024
# because a round here is four streaming passes, not an O(ring) ear test per corner.
RDP_ONE_BLOCK_MAX = 4096
RDP_BLOCK_DIM = 1024


@wp.kernel(enable_backward=False)
def rdp_simplify_block(
    polyline: wp.array[wp.vec3],
    wrap_open: wp.int32,
    squared_tolerance: wp.float32,
    out_spans: wp.array2d[wp.int32],
    out_span_values: wp.array2d[wp.float32],
    out_points: wp.array[wp.vec3],
) -> None:
    # ``rdp_seed_spans`` plus every round of ``rdp_begin_round`` -> ``rdp_span_max`` ->
    # ``rdp_span_argmax`` -> ``rdp_split_spans``, as one block whose lanes stride the polyline by
    # ``wp.block_dim()`` -- the same per-point steps, so on the CPU device, where a block is one
    # lane, it is the same serial walk the launches make and the keep mask is byte-identical. The
    # block barriers are ``block_sum`` calls (Warp exposes no other): one after each step, the
    # last of which also counts the survivors, so the loop condition is block-uniform. What it
    # removes is the conditional graph the launch form records on every call, which at a thousand
    # points is most of the call; ``ear_clip_block`` is the same trade.
    #
    # ``out_spans`` is ``(4, n_entries)``: rows ``span_lo``, ``span_hi``, ``span_argmax`` and the
    # kept flags; ``out_span_values`` is ``(2, n_entries)``: ``span_max`` and the squared
    # distances. Two allocations rather than six. After the last round the same block compacts the
    # kept entries: their indices into row 0, their points into ``out_points``, and the kept count
    # into row 1's first slot -- the scan, its readback and the gather launch a mask would need,
    # done by lanes that already hold the flags.
    _block, lane = wp.tid()
    span_lo = out_spans[0]
    span_hi = out_spans[1]
    span_argmax = out_spans[2]
    keep = out_spans[3]
    span_max = out_span_values[0]
    squared_distances = out_span_values[1]
    n_entries = out_spans.shape[1]
    n = rdp_loop_length(polyline, wrap_open)
    for i in range(lane, n_entries, wp.block_dim()):
        rdp_seed_point(span_lo, span_hi, keep, i, n)
    open_points = block_sum(wp.int32(1))
    while open_points > 0:
        for i in range(lane, n_entries, wp.block_dim()):
            rdp_arm_span(span_max, span_argmax, i)
        block_barrier()
        for i in range(lane, n_entries, wp.block_dim()):
            rdp_measure_point(polyline, span_lo, span_hi, squared_distances, span_max, i)
        block_barrier()
        for i in range(lane, n_entries, wp.block_dim()):
            rdp_claim_argmax(span_lo, squared_distances, span_max, span_argmax, i)
        block_barrier()
        survivors = wp.int32(0)
        for i in range(lane, n_entries, wp.block_dim()):
            survivors += rdp_split_point(
                squared_tolerance, span_max, span_argmax, span_lo, span_hi, keep, i
            )
        open_points = block_sum(survivors)
    # The last ``block_sum`` was a barrier, so every flag is final; ``span_lo`` and ``span_hi`` are
    # not read again and take the compacted indices and the count. ``gather_kept_points`` run by
    # the block over its own flags: a block-wide chunk at a time, each lane's flag ranked by an
    # exclusive tile scan carried across chunks, so the kept entries land in input order -- the
    # inclusive scan's order -- with no scan launch and no readback before the gather. Every lane
    # runs it (the scans are block barriers), so the kept count is block-uniform. Entry ``n`` of a
    # ``closed=True`` table is the first point again (``loop_point``).
    n_kept = wp.int32(0)
    for chunk_start in range(0, n_entries, wp.block_dim()):
        entry = chunk_start + lane
        flag = wp.int32(0)
        if entry < n_entries:
            flag = keep[entry]
        before = n_kept + wp.untile(wp.tile_scan_exclusive(wp.tile(flag)))
        if flag != 0:
            span_lo[before] = entry
            out_points[before] = polyline[loop_point(entry, polyline.shape[0])]
        n_kept += block_sum(flag)
    if lane == 0:
        span_hi[0] = n_kept


@wp.kernel
def broadcast_first_point(polyline: wp.array[wp.vec3], out_points: wp.array[wp.vec3]) -> None:
    j = wp.int32(wp.tid())
    out_points[j] = polyline[0]


@wp.kernel
def resample_interp(
    polyline: wp.array[wp.vec3],
    cumulative_lengths: wp.array[wp.float32],
    num_points: wp.int32,
    wrap_open: wp.int32,
    interpolation: wp.int32,
    out_points: wp.array[wp.vec3],
) -> None:
    # Interpolation at evenly spaced arc lengths, mimicking numpy.interp: constant (clamped)
    # extrapolation at the endpoints. Under ``INTERPOLATION_LINEAR`` a point is a lerp along the
    # chord the search found; under ``INTERPOLATION_CATMULL_ROM`` the table holds the curve's span
    # lengths (``arc_table_span``), and the point is the span evaluated at the parameter where its
    # arc length reaches the target (``hermite_parameter_at``), so it lies on the curve. The two
    # share the target, the search and the end points; the selector is uniform across the launch.
    #
    # ``num_points`` is the *spacing* count: ``closed=True`` launches ``num_points`` threads at a
    # spacing of ``num_points + 1`` samples, so its seam sample is never computed rather than
    # computed and sliced off. Table entry ``k`` is point ``loop_point(k, n)`` -- entry ``n`` of a
    # closed table is the closing segment's end, the first point -- and a table ending in a
    # repeated first point (``seam_repeats_first``) is read ``n_table`` long. The search runs over
    # the whole table: its last entry then equals the one before, so every in-range answer is the
    # shorter table's, and an out-of-range one lands on ``n_table``'s last point either way.
    j = wp.int32(wp.tid())
    n = polyline.shape[0]
    n_table = cumulative_lengths.shape[0] - seam_repeats_first(polyline, wrap_open)
    total = cumulative_lengths[n_table - 1]
    x = wp.float32(0.0)
    if num_points > 1:
        x = wp.float32(j) / wp.float32(num_points - 1) * total
    hi = binary_search_index(cumulative_lengths, x)
    if hi == 0:
        out_points[j] = polyline[0]
    elif hi >= n_table:
        out_points[j] = polyline[loop_point(n_table - 1, n)]
    else:
        denominator = cumulative_lengths[hi] - cumulative_lengths[hi - 1]
        if interpolation == INTERPOLATION_LINEAR:
            t = wp.float32(0.0)
            if denominator > 0.0:
                t = (x - cumulative_lengths[hi - 1]) / denominator
            out_points[j] = wp.lerp(polyline[hi - 1], polyline[loop_point(hi, n)], t)
        else:
            start, end, start_tangent, end_tangent = catmull_rom_span(polyline, wrap_open, hi - 1)
            t = wp.float32(0.0)
            if denominator > 0.0:
                t = hermite_parameter_at(
                    start,
                    end,
                    start_tangent,
                    end_tangent,
                    x - cumulative_lengths[hi - 1],
                    denominator,
                )
            out_points[j] = hermite_point(start, end, start_tangent, end_tangent, t)


@wp.func
def radius_segment_distances(
    start: wp.vec3, end: wp.vec3, center: wp.vec3, normal: wp.vec3
) -> wp.float32:
    # In-plane distance from ``center`` to one projected segment. ``normal`` need not be unit.
    unit_normal = wp.normalize(normal)
    a = project_point_to_plane(start, center, unit_normal)
    b = project_point_to_plane(end, center, unit_normal)
    return point_to_segment_distance(a, b, center)


# Slot layout of ``accumulate_radius_frame``'s buffer: the length-weighted midpoint sums
# ``polyline_centroid`` divides -- ``sum(midpoint * length)`` in slots 0..2, ``sum(length)`` in slot
# 3 -- then Newell's normal.
RADIUS_FRAME_LENGTH = wp.int32(3)
RADIUS_FRAME_NORMAL = wp.int32(4)
RADIUS_FRAME_SIZE = 7
RadiusFrame = wp.types.vector(length=RADIUS_FRAME_SIZE, dtype=wp.float32)


@wp.func
def radius_frame_terms(
    polyline: wp.array[wp.vec3],
    n_segments: wp.int32,
    wrap_open: wp.int32,
    with_normal: wp.int32,
    chunk: wp.int32,
    lane: wp.int32,
) -> RadiusFrame:
    # One lane's share of ``accumulate_radius_frame``'s seven sums over block ``chunk``'s chunk,
    # in ``RADIUS_FRAME_SIZE``'s slot order: shared with ``radius_reduce_block``, which folds them
    # in the same block, so the two frames are the same sums.
    n = polyline.shape[0]
    segments = n_segments + closing_segment_flag(polyline, wrap_open)
    n_pairs = wp.where(
        with_normal != 0, n - ring_closing_flag(polyline[0], polyline[n - 1]), wp.int32(0)
    )
    offset, count = block_chunk_1d(wp.max(segments, n_pairs), chunk)
    weighted = wp.vec3(0.0, 0.0, 0.0)
    total = wp.float32(0.0)
    normal = wp.vec3(0.0, 0.0, 0.0)
    for k in range(lane, count, wp.block_dim()):
        i = offset + k
        start = polyline[i]
        if i < segments:
            end = polyline[loop_point(i + 1, n)]
            length = wp.length(end - start)
            weighted += wp.lerp(start, end, 0.5) * length
            total += length
        if i < n_pairs:
            normal += newell_term(start, polyline[loop_point(i + 1, n)], polyline[0])
    return RadiusFrame(
        weighted[0], weighted[1], weighted[2], total, normal[0], normal[1], normal[2]
    )


@wp.kernel
def accumulate_radius_frame(
    polyline: wp.array[wp.vec3],
    n_segments: wp.int32,
    wrap_open: wp.int32,
    with_normal: wp.int32,
    stride: wp.int32,
    out_frame: wp.array[wp.float32],
) -> None:
    # A polyline's plane frame in one pass, for ``polyline_centroid``, ``polyline_normal`` and
    # ``polyline_radius``'s defaults: the length-weighted midpoint sums over ``n_segments`` segments
    # plus the closing one ``closing_segment_flag`` adds for ``wrap_open`` -- ``n - 1``, or ``n``
    # for a ``closed=True`` loop whose closing segment is reached by wrapping the index -- and, with
    # ``with_normal``, Newell's sum over the loop -- ``n - 1`` pairs when the last point repeats the
    # first (``ring_closing_flag``, decided here rather than by a launch of its own), ``n`` with the
    # index wrapped otherwise. The two ranges share their chunks and their lane stride, so each
    # lane accumulates every term in the order a kernel of either alone would, and one
    # ``block_sum`` over the packed seven is componentwise the two block sums: the sums are the
    # ones two separate kernels produce, bit for bit. ``polyline_centroid`` asks for the midpoint
    # sums alone and ``polyline_normal`` (``n_segments = 0``) for the Newell sum alone.
    #
    # Launch it over ``blocks_1d(n)``, which covers both ranges: neither exceeds ``n``.
    #
    # This kernel, ``accumulate_loop_frame`` and ``accumulate_turning_angle`` are the lane-strided
    # single-slot reduction: ``wp.launch_tiled(dim=blocks_1d(n),
    # block_dim=TILE_1D)``, lanes striding their own block's chunk by ``wp.block_dim()``, one
    # commit per block. Striding by ``wp.block_dim()`` is what makes it correct on both devices, so
    # there is no ``prefers_tiled_reduction`` branch. Only an *unconditional* commit belongs in
    # this shape. Here it is a row of ``store_block_sum`` partials (``stride`` 7), which every block
    # stores, a chunk past both ranges its zeros, and the last block adds in a fixed order.
    #
    # A ``closed=True`` loop is the one ``polyline_close`` would build, without the copy: its
    # Newell pairs are this input's ``n - ring_closing_flag`` either way, and its segments' ends
    # are ``loop_point``'s, so the sums are the copy's bit for bit.
    chunk, lane = wp.tid()
    store_block_sum(
        chunk,
        lane,
        radius_frame_terms(polyline, n_segments, wrap_open, with_normal, chunk, lane),
        out_frame,
        0,
        stride,
    )


@wp.func
def radius_plane(
    frame: Any, center: wp.vec3, normal: wp.vec3, frame_center: wp.int32, frame_normal: wp.int32
) -> tuple[wp.vec3, wp.vec3]:
    # ``polyline_radius``'s plane: the centre and the normal each taken either from the caller or,
    # where it left them to default, from ``accumulate_radius_frame``'s sums -- the centroid is the
    # sums' quotient and the normal the normalized Newell vector, the values ``polyline_centroid``
    # / ``polyline_normal`` return.
    plane_center = center
    if frame_center != 0:
        plane_center = wp.vec3(frame[0], frame[1], frame[2]) / frame[RADIUS_FRAME_LENGTH]
    plane_normal = normal
    if frame_normal != 0:
        plane_normal = wp.normalize(
            wp.vec3(
                frame[RADIUS_FRAME_NORMAL],
                frame[RADIUS_FRAME_NORMAL + 1],
                frame[RADIUS_FRAME_NORMAL + 2],
            )
        )
    return plane_center, plane_normal


@wp.kernel
def radius_distances(
    polyline: wp.array[wp.vec3],
    frame: wp.array[wp.float32],
    center: wp.vec3,
    normal: wp.vec3,
    frame_center: wp.int32,
    frame_normal: wp.int32,
    out_distances: wp.array[wp.float32],
) -> None:
    # dim == n_segments (``accumulate_radius_frame``'s, the closing one wrapping its index):
    # ``radius_segment_distances`` per segment about ``radius_plane``. ``polyline_radius``'s median,
    # which needs every distance; ``radius_reduce`` below folds the other reductions instead.
    i = wp.int32(wp.tid())
    plane_center, plane_normal = radius_plane(frame, center, normal, frame_center, frame_normal)
    out_distances[i] = radius_segment_distances(
        polyline[i], polyline[loop_point(i + 1, polyline.shape[0])], plane_center, plane_normal
    )


# ``radius_reduce``'s reductions.
RADIUS_MIN = wp.int32(0)
RADIUS_MAX = wp.int32(1)
RADIUS_SUM = wp.int32(2)


@wp.func
def radius_distance_terms(
    polyline: wp.array[wp.vec3],
    wrap_open: wp.int32,
    plane_center: wp.vec3,
    plane_normal: wp.vec3,
    chunk: wp.int32,
    lane: wp.int32,
) -> tuple[wp.float32, wp.float32, wp.float32, wp.int32]:
    # One lane's minimum, maximum and sum of ``radius_segment_distances`` over block ``chunk``'s
    # chunk of the segments (the closing one wrapping its index), and the chunk's segment count:
    # ``radius_reduce``'s and ``radius_reduce_block``'s shared pass.
    n = polyline.shape[0]
    n_segments = n - 1 + closing_segment_flag(polyline, wrap_open)
    offset, count = block_chunk_1d(n_segments, chunk)
    low = wp.float32(FLOAT32_INF_CONSTANT)
    high = -low
    total = wp.float32(0.0)
    for k in range(lane, count, wp.block_dim()):
        i = offset + k
        d = radius_segment_distances(
            polyline[i], polyline[loop_point(i + 1, n)], plane_center, plane_normal
        )
        low = wp.min(low, d)
        high = wp.max(high, d)
        total += d
    return low, high, total, count


@wp.kernel
def radius_reduce(
    polyline: wp.array[wp.vec3],
    frame: wp.array[wp.float32],
    center: wp.vec3,
    normal: wp.vec3,
    frame_center: wp.int32,
    frame_normal: wp.int32,
    wrap_open: wp.int32,
    kind: wp.int32,
    stride: wp.int32,
    out_result: wp.array[wp.float32],
) -> None:
    # ``radius_distances`` folded where it is computed, for ``polyline_radius``'s ``min`` / ``max``
    # / ``mean``: no ``(n_segments,)`` buffer, no reduction launch over it, and the segment count
    # decided per thread (``closing_segment_flag``, the closure ``is_closed`` would read back), so
    # a ``closed=True`` call asks the host nothing. ``kind`` is warp-uniform, which keeps each block
    # reduction below it block-uniform. Launched ``wp.launch_tiled(dim=blocks_1d(n),
    # block_dim=TILE_1D)``, the lane-strided single-slot shape of ``accumulate_radius_frame``.
    # A minimum or a maximum is order-free, so those answers are the reduction over the buffer's
    # exactly, committed by atomic into ``out_result[0]``, which the caller seeds with the
    # identity. The mean's sum and its segment count -- the divisor, which the host does not know
    # -- are each block's ``store_block_sum`` row of ``(sum, count)`` (``stride`` 2), every block
    # storing one, added in a fixed order by the last block; the counts are whole numbers below
    # ``2 ** 24`` and add exactly.
    chunk, lane = wp.tid()
    plane_center, plane_normal = radius_plane(frame, center, normal, frame_center, frame_normal)
    low, high, total, count = radius_distance_terms(
        polyline, wrap_open, plane_center, plane_normal, chunk, lane
    )
    if kind == RADIUS_MIN:
        block_low = block_min(low)
        if lane == 0:
            wp.atomic_min(out_result, 0, block_low)
    elif kind == RADIUS_MAX:
        block_high = block_max(high)
        if lane == 0:
            wp.atomic_max(out_result, 0, block_high)
    else:
        # The chunk's count enters once, from lane 0, not once a lane.
        lane_count = wp.where(lane == 0, wp.float32(wp.max(count, 0)), wp.float32(0.0))
        store_block_sum(chunk, lane, wp.vec2(total, lane_count), out_result, 0, stride)


@wp.kernel
def radius_reduce_block(
    polyline: wp.array[wp.vec3],
    n_frame_segments: wp.int32,
    frame_wrap_open: wp.int32,
    center: wp.vec3,
    normal: wp.vec3,
    frame_center: wp.int32,
    frame_normal: wp.int32,
    wrap_open: wp.int32,
    kind: wp.int32,
    out_result: wp.array[wp.float32],
) -> None:
    # ``accumulate_radius_frame`` and ``radius_reduce`` as one block, for a polyline whose segments
    # fit one block's chunk (``blocks_1d(n) == 1``), which is when both launches are a single
    # block anyway: the frame's seven sums are folded in registers and read by every lane, so
    # neither the frame buffer nor the second launch exists, and the result is written, not
    # committed. ``0 +`` each fold is what the one-block commit it replaces stores (an atomic or
    # fixed-order add into zeros), so the answers are the two launches' bit for bit, signed zeros
    # included. Launched ``wp.launch_tiled(dim=1, block_dim=TILE_1D)``; ``n_frame_segments``,
    # ``frame_wrap_open`` and the frame flags are ``_accumulate_frame``'s arguments.
    _block, lane = wp.tid()
    frame = RadiusFrame() + block_sum(
        radius_frame_terms(
            polyline, n_frame_segments, frame_wrap_open, frame_normal, wp.int32(0), lane
        )
    )
    plane_center, plane_normal = radius_plane(frame, center, normal, frame_center, frame_normal)
    low, high, total, count = radius_distance_terms(
        polyline, wrap_open, plane_center, plane_normal, wp.int32(0), lane
    )
    if kind == RADIUS_MIN:
        block_low = block_min(low)
        if lane == 0:
            out_result[0] = block_low
    elif kind == RADIUS_MAX:
        block_high = block_max(high)
        if lane == 0:
            out_result[0] = block_high
    else:
        lane_count = wp.where(lane == 0, wp.float32(wp.max(count, 0)), wp.float32(0.0))
        sums = wp.vec2(0.0, 0.0) + block_sum(wp.vec2(total, lane_count))
        if lane == 0:
            out_result[0] = sums[0]
            out_result[1] = sums[1]


# --- polygon triangulation (parallel ear clipping); port of libigl ear_clipping.cpp ---


@wp.func
def point_in_triangle(a: wp.vec2, b: wp.vec2, c: wp.vec2, p: wp.vec2) -> wp.bool:
    """
    Whether ``p`` lies inside or on the boundary of the CCW triangle ``(a, b, c)``.

    Boundary inclusion matters for the ear test: a (reflex) vertex lying exactly on a candidate
    ear's cutting diagonal must block that ear, otherwise a degenerate/overlapping triangle is
    emitted. The triangle's box is part of the test: on a sliver the three rounded areas also read
    zero for points on its line far beyond it, which would block an ear nothing is in. With it,
    every way of finding the points to test gives one answer (the ring, the grid, the tree).
    """
    lo = wp.min(a, wp.min(b, c))
    hi = wp.max(a, wp.max(b, c))
    if p[0] < lo[0] or p[0] > hi[0] or p[1] < lo[1] or p[1] > hi[1]:
        return False
    return orient2d(a, b, p) >= 0 and orient2d(b, c, p) >= 0 and orient2d(c, a, p) >= 0


@wp.func
def mirror_y(p: wp.vec2) -> wp.vec2:
    # The reflection that turns a clockwise loop counter-clockwise, shared so the reflex count taken
    # before the ear loop and the points the ear tests read (``ring_point``) are the same values.
    return wp.vec2(p[0], -p[1])


@wp.func
def ring_point(points2d: wp.array[wp.vec2], k: wp.int32, mirror: wp.int32) -> wp.vec2:
    # Ring point ``k`` as the ear tests read it: mirrored (``mirror_y``) when the ring runs
    # clockwise, so a clockwise ring is tested as the counter-clockwise loop the convex and ear
    # tests assume without a pass writing the mirrored loop first. The reflection is exact, so the
    # tests see the very values a mirrored copy would hold. ``mirror`` is warp-uniform.
    p = points2d[k]
    if mirror != 0:
        p = mirror_y(p)
    return p


# ``ear_grade``'s answers. ``EAR_THIN_ULPS`` is the height, in float32 ulps of the corner's 2D
# coordinates, at or below which an ear counts as thin: where a strictly convex corner's orientation
# stops being a property of the points and becomes one of their rounding. More than one ulp because
# the points were rounded at their 3D magnitude, which a centred ring's coordinates understate.
# Swept on planar sections of the scan meshes (slivers at most one ulp of the ring's scale, on
# ``dragon`` / ``happy_buddha`` / ``lucy``): 1 ulp left 8 / 6 / 91, **4 left 0 / 1 / 10**, 16 left
# 0 / 1 / 17 and 64 left 1 / 3 / 70 (deferring too much forces thin ears later); the min-weight
# fill leaves 1 / 2 / 40 on the same loops.
EAR_NONE = wp.int32(0)
EAR_THIN = wp.int32(1)
EAR_GOOD = wp.int32(2)
EAR_THIN_ULPS = wp.float32(4.0)
FLOAT32_EPS = wp.float32(1.1920929e-07)  # numpy.finfo(numpy.float32).eps


@wp.func
def corner_is_thin(pa: wp.vec2, pi: wp.vec2, pb: wp.vec2, twice_area: wp.float32) -> wp.bool:
    # Whether triangle (a, i, b), of signed doubled area ``twice_area``, is at most
    # ``EAR_THIN_ULPS`` float32 ulps of its coordinates' magnitude high over its longest side: its
    # orientation is the points' rounding, not their geometry. One rule for the ear test
    # (``ear_grade``) and the convex fast path (``accumulate_turning_angle``), whose fan would
    # emit exactly these triangles as slivers.
    # height <= bound  <=>  (2 * area)^2 <= bound^2 * longest^2, without a square root.
    longest_sq = wp.max(wp.length_sq(pi - pa), wp.max(wp.length_sq(pb - pi), wp.length_sq(pa - pb)))
    scale = wp.max(
        wp.max(wp.max(wp.abs(pa[0]), wp.abs(pa[1])), wp.max(wp.abs(pi[0]), wp.abs(pi[1]))),
        wp.max(wp.abs(pb[0]), wp.abs(pb[1])),
    )
    bound = EAR_THIN_ULPS * FLOAT32_EPS * scale
    return twice_area * twice_area <= bound * bound * longest_sq


# ``ear_corner``'s two answers that still need the containment test (``ear_grade`` /
# ``ear_grade_grid`` resolve them to ``EAR_GOOD`` / ``EAR_THIN`` or ``EAR_NONE``).
EAR_TEST_THIN = wp.int32(3)
EAR_TEST_GOOD = wp.int32(4)


@wp.func
def corner_class(
    points2d: wp.array[wp.vec2],
    a: wp.int32,
    i: wp.int32,
    b: wp.int32,
    mirror: wp.int32,
    check_thin: wp.int32,
) -> wp.int32:
    # Everything in corner (a, i, b)'s ear grade except the containment test: ``EAR_NONE`` /
    # ``EAR_THIN`` when the corner alone decides it, else ``EAR_TEST_GOOD`` / ``EAR_TEST_THIN``,
    # the grade it gets when no other active vertex lies inside triangle (a, i, b). Shared by the
    # ring walk (``ear_grade``) and the grid walk (``ear_grade_grid``), which differ only in how
    # they find the vertices to test.
    #
    # An ear is *thin* when its height over its longest side is within ``EAR_THIN_ULPS`` float32
    # ulps of its coordinates' magnitude: three points collinear to the input's rounding, whose
    # strict convexity is a rounding accident and whose triangle is a zero-area sliver with an
    # arbitrary normal. A round clips thin ears only when it has no good one (``ear_selected``),
    # so a sliver is emitted only where the ring leaves no other choice. Thinness is tested before
    # the containment walk, and a thin corner skips the walk (reads ``EAR_NONE``) unless
    # ``check_thin`` is set -- which the loop does only after a round that found no good ear, the
    # one kind of round that could clip it. A thin corner would otherwise pay the walk in every
    # round it sits deferred.
    pa = ring_point(points2d, a, mirror)
    pi = ring_point(points2d, i, mirror)
    pb = ring_point(points2d, b, mirror)
    if a == b or a == i or b == i:
        return EAR_NONE
    twice_area = orient2d(pa, pi, pb)
    if twice_area <= 0:
        # A corner on a neighbour (a zero-length side, so a zero area) is removable whatever
        # surrounds it: its triangle is a segment, so retiring it leaves the polygon's shape
        # unchanged. It is never strictly convex, so without this a ring holding such a pair
        # stalls once nothing else is clippable; as a thin ear it goes only when nothing better
        # is left.
        if pi == pa or pi == pb:
            return EAR_THIN
        return EAR_NONE
    if corner_is_thin(pa, pi, pb, twice_area):
        if check_thin == 0:
            return EAR_NONE
        return EAR_TEST_THIN
    return EAR_TEST_GOOD


@wp.func
def ear_corner(
    points2d: wp.array[wp.vec2],
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    i: wp.int32,
    mirror: wp.int32,
    check_thin: wp.int32,
) -> wp.int32:
    # ``corner_class`` of corner ``i`` between its neighbours as the ring is linked now.
    return corner_class(points2d, left[i], i, right[i], mirror, check_thin)


@wp.func
def unblocked_grade(corner: wp.int32) -> wp.int32:
    # The grade of a corner ``ear_corner`` sent to the containment test that found it empty.
    return wp.where(corner == EAR_TEST_THIN, EAR_THIN, EAR_GOOD)


@wp.func
def ear_grade(
    points2d: wp.array[wp.vec2],
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    active: wp.array[wp.int32],
    i: wp.int32,
    mirror: wp.int32,
    check_thin: wp.int32,
) -> wp.int32:
    # ``EAR_GOOD`` / ``EAR_THIN`` / ``EAR_NONE`` for corner (a, i, b). It is an ear iff it is
    # strictly convex (``ear_corner``) and no other active vertex lies inside triangle (a, i, b).
    corner = ear_corner(points2d, left, right, i, mirror, check_thin)
    if corner < EAR_TEST_THIN:
        return corner
    # Whether an active vertex other than the corner's own lies in triangle (a, i, b): a walk of
    # the remaining ring from R[b] up to a. Equivalent to libigl's edge-intersection walk for a
    # simple polygon, but simpler to evaluate in parallel per corner.
    #
    # O(active ring size) per convex candidate corner, so the round with the most active convex
    # candidates -- always round 0 on a ring that is not fully convex -- costs O(n) per thread
    # across up to n threads: O(n^2) total device work. ``ear_grade_grid`` replaces it with a walk
    # of the cells the triangle's box overlaps on the multi-launch path.
    a = left[i]
    b = right[i]
    pa = ring_point(points2d, a, mirror)
    pi = ring_point(points2d, i, mirror)
    pb = ring_point(points2d, b, mirror)
    j = right[b]
    while j != a:
        if (
            active[j] == 1
            and j != i
            and point_in_triangle(pa, pi, pb, ring_point(points2d, j, mirror))
        ):
            return EAR_NONE
        j = right[j]
    return unblocked_grade(corner)


# Slot layout of the one float32 buffer ``polyline_triangulate`` / ``triangulate_polygon`` read
# back once: the plane frame (``accumulate_loop_frame``: Newell normal, length-weighted centre and
# total length), then the ring's turning
# angle and two reflex counts (``accumulate_turning_angle``), then the closing flag -- ``1.0`` when
# the input's last point repeats its first and the ring is one point shorter, then the ring's box
# relative to its first point (``accumulate_turning_angle``), which sizes the ear grid. The flag
# rides in a float slot so the whole prologue is one readback; a 0/1 value is exact in float32.
FRAME_NORMAL = wp.int32(0)
FRAME_CENTER = wp.int32(3)
FRAME_LENGTH = wp.int32(6)
RING_TURNING = wp.int32(7)
RING_CLOSING = wp.int32(10)
RING_EXTENT = wp.int32(11)
RING_SUMS_SIZE = 15


# Lanes of the single block ``accumulate_loop_frame`` runs as, and the seven ``float64`` sums it
# reduces in one ``block_sum``.
LOOP_FRAME_BLOCK_DIM = 256
LoopFrameSums = wp.types.vector(length=7, dtype=wp.float64)


@wp.func
def loop_frame(
    polyline: wp.array[wp.vec3],
    start: wp.int32,
    n: wp.int32,
    lane: wp.int32,
    out_sums: wp.array[wp.float32],
    base: wp.int32,
) -> None:
    # Over the loop of ``n_ring`` distinct vertices: the input minus a repeated closing point, which
    # this kernel detects itself (``ring_closing_flag``) and publishes in ``RING_CLOSING`` for the
    # caller's one readback, so the ring length never costs a readback of its own.
    #
    # Newell's normal is cyclic -- element i takes the edge (i, (i + 1) % n_ring), so the
    # wrap-around edge is element n_ring - 1 and no closing vertex has to be appended first. The
    # length-weighted centroid deliberately is *not* cyclic: it runs over the n_ring - 1 open
    # segments, which is what ``polyline_centroid`` (``closed=False``) computes.
    #
    # The frame decides every ear the clipper takes, so it must be the same frame on every run and
    # accurate enough not to manufacture near-collinear corners. Hence three choices:
    # - **One block** (launched ``dim=(1,)``, ``LOOP_FRAME_BLOCK_DIM`` lanes striding the whole
    #   ring), reduced by one ``block_sum`` and stored, not committed: per-block partials committed
    #   by float atomics summed in arrival order, so the frame (and with it the triangulation,
    #   occasionally a partial one) moved from run to run.
    # - **Relative to the ring's first point.** Both sums are translation-invariant
    #   (``sum (p_i - o) x (p_{i+1} - o)`` is Newell's normal for any ``o``), and centring removes
    #   the cancellation of cross products of large absolute coordinates.
    # - **``float64`` accumulation**, narrowed to ``float32`` once at the store.
    #
    # The loop is ``polyline[start : start + n]`` and its sums go to ``out_sums[base:]``, one
    # ``RING_SUMS_SIZE`` row: ``accumulate_loop_frame`` passes the whole input and row 0,
    # ``accumulate_loop_frames`` one packed loop per block. Every lane of the block calls it.
    closing = ring_closing_flag(polyline[start], polyline[start + n - 1])
    n_ring = n - closing
    origin = to_vec3d(polyline[start])
    normal = wp.vec3d()
    weighted = wp.vec3d()
    length_total = wp.float64(0.0)
    for i in range(lane, n_ring, wp.block_dim()):
        p = to_vec3d(polyline[start + i]) - origin
        normal += wp.cross(p, to_vec3d(polyline[start + loop_point(i + 1, n_ring)]) - origin)
        if i + 1 < n_ring:
            end = to_vec3d(polyline[start + i + 1]) - origin
            length = wp.length(end - p)
            weighted += (p + end) * (wp.float64(0.5) * length)
            length_total += length
    sums = block_sum(
        LoopFrameSums(
            normal[0], normal[1], normal[2], weighted[0], weighted[1], weighted[2], length_total
        )
    )
    if lane == 0:
        out_sums[base + RING_CLOSING] = wp.float32(closing)
        for k in range(3):
            out_sums[base + FRAME_NORMAL + k] = wp.float32(sums[k])
        # A degenerate ring (no length) centres on its first point.
        offset = wp.vec3d()
        if sums[6] > wp.float64(0.0):
            offset = wp.vec3d(sums[3], sums[4], sums[5]) / sums[6]
        center = origin + offset
        for k in range(3):
            out_sums[base + FRAME_CENTER + k] = wp.float32(center[k])
        out_sums[base + FRAME_LENGTH] = wp.float32(sums[6])


@wp.kernel
def accumulate_loop_frame(polyline: wp.array[wp.vec3], out_sums: wp.array[wp.float32]) -> None:
    # ``loop_frame`` over the whole input, launched ``dim=(1,)`` at ``LOOP_FRAME_BLOCK_DIM``.
    _block, lane = wp.tid()
    loop_frame(polyline, 0, polyline.shape[0], lane, out_sums, 0)


@wp.kernel
def accumulate_loop_frames(
    polylines: wp.array[wp.vec3],
    offsets: wp.array[wp.int32],
    max_ring: wp.int32,
    out_sums: wp.array[wp.float32],
    out_bases: wp.array[wp.int32],
) -> None:
    # ``loop_frame`` of every packed loop ``polylines[offsets[r] : offsets[r + 1]]``, one block per
    # loop (``dim=(n_loops,)`` at ``LOOP_FRAME_BLOCK_DIM``), into row ``r`` of ``RING_SUMS_SIZE``
    # slots: each loop's frame is the one ``accumulate_loop_frame`` gives it alone, bit for bit.
    #
    # Lane 0 also writes the face rows ``triangulate_rings`` reserves for the loop (``n - 2`` for
    # an ``n``-point loop) into ``out_bases[r + 1]`` of the zeroed ``(n_loops + 2,)`` buffer, for an
    # in-place scan of its ``n_loops + 1`` prefix; the trailing slot counts the loops longer than
    # ``max_ring``, which ``triangulate_rings`` leaves to the round loop. Both totals sit side by
    # side for one readback. The frames do not need the reservation, so the two per-loop passes
    # share this launch.
    #
    # Folding this into ``triangulate_rings``' prologue (the frame over the first
    # ``LOOP_FRAME_BLOCK_DIM`` of its lanes, the rest contributing nothing, so the same triangle
    # sets) was measured and declined: ``polyline_triangulate_from_offsets`` 0.90-0.97x at 8 x 64,
    # 64 x 200 and 512 x 30 points. The frame's ``float64`` reduction weighs on the 1 024-lane ear
    # kernel more than the launch it saves.
    ring, lane = wp.tid()
    start = offsets[ring]
    n = offsets[ring + 1] - start
    if lane == 0:
        out_bases[ring + 1] = wp.max(n - 2, 0)
        if n > max_ring:
            wp.atomic_add(out_bases, out_bases.shape[0] - 1, 1)
    if n < 3:
        return
    loop_frame(polylines, start, n, lane, out_sums, ring * RING_SUMS_SIZE)


@wp.func
def stored_frame(sums: wp.array[wp.float32], base: wp.int32) -> wp.mat33d:
    # The plane frame ``loop_frame`` stored at ``sums[base:]`` as rows ``(centre, u, v)``, with
    # ``plane_basis``' ``(u, v)``, turned from the sums by every thread itself, so the frame never
    # crosses to the host and no single-thread launch has to build it first. Every thread
    # evaluates the same expressions on the same values, so all of them hold the one frame, bit
    # for bit. A thread projecting several points builds it once (``project_turning_angle``: built
    # per point, three points a corner, the kernel took 3.7x the projection and turning launches
    # it replaced).
    normal = wp.vec3(
        sums[base + FRAME_NORMAL], sums[base + FRAME_NORMAL + 1], sums[base + FRAME_NORMAL + 2]
    )
    center = wp.vec3(
        sums[base + FRAME_CENTER], sums[base + FRAME_CENTER + 1], sums[base + FRAME_CENTER + 2]
    )
    u, v = plane_basis(normal)
    return wp.matrix_from_rows(to_vec3d(center), to_vec3d(u), to_vec3d(v))


@wp.func
def project_to_stored_frame(p: wp.vec3, frame: wp.mat33d) -> wp.vec2:
    # ``p`` in the plane frame ``stored_frame`` returned. In ``float64``, rounded once: the offset
    # from the centre is exact there, so the only error in a 2D coordinate is its final rounding at
    # the ring's own scale, not a ``float32`` subtraction at the coordinates' absolute magnitude --
    # which moved near-collinear corners enough to stall the clipper on a long section ring.
    offset = to_vec3d(p) - frame[0]
    return wp.vec2(wp.float32(wp.dot(offset, frame[1])), wp.float32(wp.dot(offset, frame[2])))


@wp.func
def corner_turn_terms(current: wp.vec2, nxt: wp.vec2, after: wp.vec2) -> wp.vec3:
    # The corner at ``nxt``'s terms of ``accumulate_turning_angle``'s three sums, from its three
    # ring points: the signed exterior angle between segments ``current -> nxt`` and
    # ``nxt -> after``, and whether the turn at ``nxt`` is reflex in the loop as it stands and in
    # its mirror image (see ``accumulate_turning_angle``).
    d1 = nxt - current
    d2 = after - nxt
    # The turn at vertex ``i + 1``, whose ring neighbours are ``current`` and ``after``.
    turn = orient2d(current, nxt, after)
    thin = corner_is_thin(current, nxt, after, turn)
    reflex = wp.where(turn < 0 or thin, wp.float32(1.0), wp.float32(0.0))
    reflex_mirrored = wp.where(
        orient2d(mirror_y(current), mirror_y(nxt), mirror_y(after)) < 0 or thin,
        wp.float32(1.0),
        wp.float32(0.0),
    )
    return wp.vec3(wp.atan2(cross2(d1, d2), wp.dot(d1, d2)), reflex, reflex_mirrored)


@wp.func
def stored_ring_point(source: Any, frame: wp.mat33d, i: wp.int32) -> wp.vec2:
    # Ring point ``i`` of a 2D ring held in ``source``; ``frame`` is unread.
    return source[i]


@wp.func
def projected_ring_point(source: Any, frame: wp.mat33d, i: wp.int32) -> wp.vec2:
    # Ring point ``i`` of the 3D loop ``source``, in ``frame`` (``stored_frame``).
    return project_to_stored_frame(source[i], frame)


@wp.func
def block_ring_box(above: wp.vec2, below: wp.vec2) -> wp.vec4:
    # The block's ring box ``(above x, above y, below x, below y)`` from each lane's running
    # ``max(p - p0)`` / ``max(p0 - p)``, the ``RING_EXTENT`` layout. Shared by ``ring_turning_pass``
    # and ``seed_long_rings``, so a packed loop's grid is sized from the
    # very maxima its alone call reads back: a maximum is exact in any order.
    return wp.vec4(
        block_max(above[0]), block_max(above[1]), block_max(below[0]), block_max(below[1])
    )


@wp.func
def ring_turning_pass(
    chunk: wp.int32,
    lane: wp.int32,
    n_ring: wp.int32,
    source: Any,
    frame: wp.mat33d,
    out_sums: wp.array[wp.float32],
    point: wp.Function,
    out_points2d: wp.array[wp.vec2],
    store: wp.int32,
):
    # Block ``chunk``'s share of the turning sums of a ring of ``n_ring`` points, ring point ``i``
    # being ``point(source, frame, i)``, each stored to ``out_points2d[i]`` by its lane when
    # ``store``: the turning angle and both reflex counts into ``RING_TURNING``, the ring's box
    # relative to its first point into ``RING_EXTENT``.
    offset, count = block_chunk_1d(n_ring, chunk)
    if count <= 0:
        return
    local = wp.float32(0.0)
    reflex = wp.float32(0.0)
    reflex_mirrored = wp.float32(0.0)
    origin = point(source, frame, 0)
    above = wp.vec2()
    below = wp.vec2()
    for k in range(lane, count, wp.block_dim()):
        i = offset + k
        current = point(source, frame, i)
        if store != 0:
            out_points2d[i] = current
        above = wp.max(above, current - origin)
        below = wp.max(below, origin - current)
        i_next = loop_point(i + 1, n_ring)
        turn = corner_turn_terms(
            current,
            point(source, frame, i_next),
            point(source, frame, loop_point(i_next + 1, n_ring)),
        )
        local += turn[0]
        reflex += turn[1]
        reflex_mirrored += turn[2]
    commit_block_sum(lane, wp.vec3(local, reflex, reflex_mirrored), out_sums, RING_TURNING)
    # The ring's box relative to its first point, for the ear grid: ``max(p - p0)`` then
    # ``max(p0 - p)``, both non-negative, so the zeroed slots are a correct seed for the
    # ``atomic_max`` commit.
    extent = block_ring_box(above, below)
    if lane == 0:
        for c in range(4):
            wp.atomic_max(out_sums, RING_EXTENT + c, extent[c])


@wp.kernel
def accumulate_turning_angle(points2d: wp.array[wp.vec2], out_sums: wp.array[wp.float32]) -> None:
    # Cyclic signed exterior angle at each vertex into ``out_sums[RING_TURNING]``; the sum's sign
    # gives the loop orientation. Lane-strided single-slot reduction -- see
    # ``accumulate_radius_frame`` for the shape and why no device branch is needed.
    #
    # Over the ring of ``n_ring`` distinct vertices. The ring is the caller's own 2D input
    # (``triangulate_polygon``) and this kernel is the first to touch it, so it detects a repeated
    # closing point itself and publishes the flag in ``RING_CLOSING``; the predicate is
    # ``polyline_open``'s on the ``z = 0`` lift, which is what that function used to evaluate.
    #
    # The same pass counts the reflex vertices, so the convex test needs no launch of its own. A
    # corner too flat to orient (``corner_is_thin``, either sign) counts as reflex in both counts:
    # the convex fast path fans from vertex 0, and a flat corner on that vertex's sides would give
    # the fan zero-area triangles, which the ear loop defers instead. Counted twice, because which
    # loop gets tested is not known until the total is: ``orient_ccw`` mirrors a clockwise loop in
    # ``y`` afterwards. Slot ``RING_TURNING + 1`` counts the clockwise turns of the loop as it
    # stands and ``RING_TURNING + 2`` those of its mirror image, each evaluated on exactly the
    # operands ``orient_ccw`` would leave behind (a mirror is ``(x, -y)``, exact in float32), so the
    # caller's pick -- the first when the total is ``>= 0``, the test that decides whether
    # ``orient_ccw`` runs -- is the count of the oriented loop, bit for bit. ``-orient2d`` of the
    # unmirrored loop is *not* a substitute: with FMA contraction on CUDA the two roundings differ,
    # and near-collinear vertices of a fine convex ring then read as reflex. The counts are
    # ``float32`` so every slot shares one buffer and one readback, which is exact for the only
    # question asked of them: a sum of non-negative whole numbers is zero only when every term is.
    #
    # ``project_turning_angle`` is the same pass over a 3D loop it projects as it goes, whose
    # closing flag ``accumulate_loop_frame`` has already decided; the two differ only in where a
    # ring point comes from (``ring_turning_pass``' ``point``).
    chunk, lane = wp.tid()
    n = points2d.shape[0]
    zero = wp.float32(0.0)
    closing = ring_closing_flag(lift_vec2(points2d[0], zero), lift_vec2(points2d[n - 1], zero))
    if chunk == 0 and lane == 0:
        out_sums[RING_CLOSING] = wp.float32(closing)
    ring_turning_pass(
        chunk, lane, n - closing, points2d, wp.mat33d(), out_sums, stored_ring_point, points2d, 0
    )


@wp.func
def project_ring_turning(
    polyline: wp.array[wp.vec3],
    chunk: wp.int32,
    lane: wp.int32,
    sums: wp.array[wp.float32],
    out_points2d: wp.array[wp.vec2],
):
    # Block ``chunk``'s share of ``polyline_triangulate``'s projection and turning sums, in the
    # frame and with the closing flag ``loop_frame`` stored at ``sums[0:]``: each ring point
    # projected (``project_to_stored_frame``) where the turning sums need it, written to
    # ``out_points2d`` by the lane that owns it, and its corner's neighbours projected again in
    # place of a read, which is the same value bit for bit. A repeated closing point is projected
    # too, though nothing reads it. Shared by ``project_turning_angle`` and
    # ``loop_frame_and_turning``.
    n = polyline.shape[0]
    closing = wp.int32(sums[RING_CLOSING])
    frame = stored_frame(sums, 0)
    if closing != 0 and chunk == 0 and lane == 0:
        out_points2d[n - 1] = project_to_stored_frame(polyline[n - 1], frame)
    ring_turning_pass(
        chunk, lane, n - closing, polyline, frame, sums, projected_ring_point, out_points2d, 1
    )


@wp.kernel
def project_turning_angle(
    polyline: wp.array[wp.vec3], sums: wp.array[wp.float32], out_points2d: wp.array[wp.vec2]
) -> None:
    # ``project_ring_turning`` in the frame ``accumulate_loop_frame`` stored at ``sums[0:]``,
    # which has also decided ``RING_CLOSING``. A ring one turning block covers takes
    # ``loop_frame_and_turning`` instead.
    chunk, lane = wp.tid()
    project_ring_turning(polyline, chunk, lane, sums, out_points2d)


@wp.kernel
def loop_frame_and_turning(
    polyline: wp.array[wp.vec3], out_sums: wp.array[wp.float32], out_points2d: wp.array[wp.vec2]
) -> None:
    # ``accumulate_loop_frame`` then ``project_turning_angle`` as one block, for a ring the turning
    # pass's first block covers (``reduce.blocks_1d(n) == 1``), a block barrier between them in
    # place of the launch boundary: the projection reads the frame and closing flag lane 0 stored.
    # Taken on the CPU device only, where a launch buys nothing (``polyline_triangulate``).
    # Launched at ``LOOP_FRAME_BLOCK_DIM`` lanes, the frame's own width, so the frame is
    # ``accumulate_loop_frame``'s bit for bit; the turning sum is folded over that width rather
    # than ``TILE_1D``, which only its sign is read for. The reflex counts are whole numbers and the
    # box a maximum, the same in any order.
    _block, lane = wp.tid()
    loop_frame(polyline, 0, polyline.shape[0], lane, out_sums, 0)
    block_barrier()
    project_ring_turning(polyline, 0, lane, out_sums, out_points2d)


@wp.func
def fan_face(k: wp.int32) -> tuple[wp.int32, wp.int32, wp.int32]:
    # Face ``k`` of the convex fast path's fan from ring point 0. Shared by ``fan_triangulate``,
    # ``triangulate_rings`` (offset to its loop) and the cap writers of ``kernels/creation``, which
    # form a convex ring's fan where they read it rather than from a buffer.
    return wp.int32(0), k + 1, k + 2


@wp.kernel
def fan_triangulate(out_faces: wp.array2d[wp.int32]) -> None:
    # Convex fast-path: fan from vertex 0. dim == n - 2.
    k = wp.int32(wp.tid())
    a, b, c = fan_face(k)
    out_faces[k, 0] = a
    out_faces[k, 1] = b
    out_faces[k, 2] = c


# The ear loop's state buffer: ``array.LOOP_ROUND`` / ``LOOP_CONDITION``, then the running face
# count ``clip_selected`` appends through, then the round's "some ear is good" flag
# (``compute_ears`` raises it, ``select_independent`` reads it, ``clip_selected`` lowers it for
# the next round), then whether the next round walks thin corners (set by ``clip_selected``
# after a round with no good ear; see ``ear_grade``). One buffer, seeded by ``init_ear_clip``, so
# the loop needs no host upload and no zero-fill of its own and the final count is a read of one
# slot.
EAR_COUNT = wp.int32(2)
EAR_ANY_GOOD = wp.int32(3)
EAR_CHECK_THIN = wp.int32(4)
# Then the face count when the last round was graded (``compute_ears`` reads the last round's clips
# off it and hands the ring to ``ear_clip_tail``), and the first round at which it may hand the
# ring over again after the tail handed a round back (``EAR_TAIL_WIDEST``).
EAR_LAST_COUNT = wp.int32(5)
EAR_TAIL_HOLD = wp.int32(6)
EAR_STATE_SIZE = 7
# ``ear_clip_tail``'s lanes. It is launched in a module of its own, since a kernel launched at a
# second block width rebuilds its whole module at that width. 256 lanes ran its long rings
# 1.1-1.4x slower and 128 1.2-2.0x (2026-12-29); 1 024 need more registers than a block has.
EAR_TAIL_BLOCK_DIM = 512


@wp.func
def init_ring_slot(
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    active: wp.array[wp.int32],
    start: wp.int32,
    i: wp.int32,
    n: wp.int32,
) -> None:
    # Corner ``i`` of the ``n``-corner ring at ``start`` before any clip: linked to both neighbours
    # and active. Shared by ``init_ear_clip`` (one thread per corner) and ``ear_clip_ring`` (one
    # block).
    left[start + i] = start + wp.where(i == 0, n - 1, i - 1)
    right[start + i] = start + loop_point(i + 1, n)
    active[start + i] = wp.int32(1)


# The ear grid of the multi-launch clip: a uniform grid over the ring's 2D points, cells keyed in
# row-major order and the points sorted by cell (``ear_grid_cells``, a radix sort,
# ``init_ear_clip``), so a corner's containment test walks only the cells its triangle's box
# overlaps rather than the whole ring. The grid holds every ring vertex, not only the reflex ones
# (only a reflex vertex can lie inside an ear of a simple polygon, but which corners read as reflex
# is a property of their float32 rounding), so it tests exactly the vertices the ring walk would
# and every ear comes out the same. ``EAR_GRID_CELLS_PER_POINT`` sets the cell count against the
# ring length; ``EAR_GRID_PAD_ULPS`` pads a triangle's box by float32 ulps of its coordinates, the
# margin by which a rounded ``point_in_triangle`` can accept a point outside the exact triangle.
EAR_GRID_CELLS_PER_POINT = 2
EAR_GRID_PAD_ULPS = wp.float32(64.0)


@wp.func
def ear_grid_cell(p: wp.vec2, origin: wp.vec2, inv_cell: wp.float32, dims: wp.vec2i) -> wp.vec2i:
    # Grid cell of a raw (unmirrored) ring point, clamped into the grid.
    x = wp.int32(wp.floor((p[0] - origin[0]) * inv_cell))
    y = wp.int32(wp.floor((p[1] - origin[1]) * inv_cell))
    return wp.vec2i(wp.clamp(x, 0, dims[0] - 1), wp.clamp(y, 0, dims[1] - 1))


@wp.func
def ear_grid_origin(points2d: wp.array[wp.vec2], start: wp.int32, shift: wp.vec2) -> wp.vec2:
    # The grid's lower corner: the first point of the ring at ``start`` less its extent below it
    # (``accumulate_turning_angle``'s ``RING_EXTENT`` slots, which the host passes as ``shift``;
    # ``seed_long_rings`` stores it per loop for the packed round loop), formed on the device so
    # the first point never crosses to the host. Every thread evaluates the same expression, so all
    # hold the one origin.
    return points2d[start] - shift


@wp.kernel
def ear_grid_cells(
    points2d: wp.array[wp.vec2],
    shift: wp.vec2,
    inv_cell: wp.float32,
    dims: wp.vec2i,
    out_keys: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # dim == n_ring: each ring point's row-major cell key and its own index, written into the
    # radix sort's double-width buffers.
    i = wp.int32(wp.tid())
    cell = ear_grid_cell(points2d[i], ear_grid_origin(points2d, 0, shift), inv_cell, dims)
    out_keys[i] = cell[1] * dims[0] + cell[0]
    out_order[i] = i


@wp.kernel
def init_ear_clip(
    keys: wp.array[wp.int32],
    n_ring: wp.int32,
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    active: wp.array[wp.int32],
    out_starts: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # dim == n_ring, the multi-launch clip's set-up in one pass: the ear grid's cell starts over the
    # radix-sorted keys, the ring linked as before any clip
    # (``init_ring_slot``, ``left`` / ``right`` / ``active`` being ``n_ring`` long), and the loop
    # state seeded. The two halves touch disjoint buffers and are each own-index, so one launch
    # serves both.
    k = wp.int32(wp.tid())
    if k == 0:
        out_state[LOOP_ROUND] = wp.int32(0)
        out_state[LOOP_CONDITION] = wp.int32(1)
        out_state[EAR_COUNT] = wp.int32(0)
        out_state[EAR_ANY_GOOD] = wp.int32(0)
        out_state[EAR_CHECK_THIN] = wp.int32(0)
        out_state[EAR_LAST_COUNT] = wp.int32(0)
        out_state[EAR_TAIL_HOLD] = wp.int32(0)
    init_ring_slot(left, right, active, 0, k, n_ring)
    # Sorted position ``k``'s share of the cell starts over the sorted cell keys: ``out_starts[c]``
    # is the first sorted position of cell ``c`` (``n_cells + 1`` entries, the last ``n_ring``).
    # Position ``k`` writes every cell in ``(keys[k - 1], keys[k]]``, the first the cells up to its
    # key and the last the cells after its key, so each entry is written exactly once and empty
    # cells need no pass of their own.
    key = keys[k]
    previous = wp.where(k == 0, wp.int32(-1), keys[wp.max(k - 1, 0)])
    for c in range(previous + 1, key + 1):
        out_starts[c] = k
    if k == n_ring - 1:
        for c in range(key + 1, out_starts.shape[0]):
            out_starts[c] = n_ring


@wp.func
def edge_slab_x_range(
    p: wp.vec2, q: wp.vec2, y0: wp.float32, y1: wp.float32, x_range: wp.vec2
) -> wp.vec2:
    # ``x_range`` widened by the part of segment (p, q) inside the horizontal slab [y0, y1]: the
    # segment's ends clamped into the slab along the segment (an empty overlap leaves it alone).
    low = wp.max(y0, wp.min(p[1], q[1]))
    high = wp.min(y1, wp.max(p[1], q[1]))
    result = x_range
    if low <= high:
        dy = q[1] - p[1]
        x_low = p[0]
        x_high = q[0]
        if dy != wp.float32(0.0):
            slope = (q[0] - p[0]) / dy
            x_low = p[0] + (low - p[1]) * slope
            x_high = p[0] + (high - p[1]) * slope
        result = wp.vec2(
            wp.min(result[0], wp.min(x_low, x_high)), wp.max(result[1], wp.max(x_low, x_high))
        )
    return result


@wp.func
def grid_ear_blocker(
    points2d: wp.array[wp.vec2],
    active: wp.array[wp.int32],
    a: wp.int32,
    i: wp.int32,
    b: wp.int32,
    mirror: wp.int32,
    start: wp.int32,
    cell_starts: wp.array[wp.int32],
    cell_base: wp.int32,
    cell_points: wp.array[wp.int32],
    shift: wp.vec2,
    inv_cell: wp.float32,
    dims: wp.vec2i,
) -> wp.int32:
    # An active vertex other than a, i and b that lies in triangle (a, i, b), ``-1`` when none
    # does, walking the ear grid's cells the triangle crosses. Row by row it walks only the
    # cells the triangle crosses -- the triangle's x extent over the row's slab, grown by the
    # ``EAR_GRID_PAD_ULPS`` margin in both axes and by a hundredth of a cell in y against the
    # rounding of the slab's bounds -- so a long thin ear across the polygon costs its area in
    # cells, not its bounding box's. The ring starts at ``points2d[start]`` and its grid's cells at
    # ``cell_starts[cell_base]``. ``ear_clip_tail`` finds the same vertices through a box tree.
    pa = ring_point(points2d, a, mirror)
    pi = ring_point(points2d, i, mirror)
    pb = ring_point(points2d, b, mirror)
    # The grid holds the raw points, so the walk runs on the raw triangle; the containment test
    # reads the ring as the ear tests do.
    ra = points2d[a]
    ri = points2d[i]
    rb = points2d[b]
    lo = wp.min(ra, wp.min(ri, rb))
    hi = wp.max(ra, wp.max(ri, rb))
    scale = wp.max(wp.max(wp.abs(lo[0]), wp.abs(lo[1])), wp.max(wp.abs(hi[0]), wp.abs(hi[1])))
    pad = EAR_GRID_PAD_ULPS * FLOAT32_EPS * scale
    origin = ear_grid_origin(points2d, start, shift)
    cell_size = wp.float32(1.0) / inv_cell
    slack = pad + wp.float32(0.01) * cell_size
    row_lo = ear_grid_cell(lo - wp.vec2(pad, pad), origin, inv_cell, dims)[1]
    row_hi = ear_grid_cell(hi + wp.vec2(pad, pad), origin, inv_cell, dims)[1]
    for cy in range(row_lo, row_hi + 1):
        y0 = origin[1] + wp.float32(cy) * cell_size - slack
        y1 = origin[1] + wp.float32(cy + 1) * cell_size + slack
        empty = wp.vec2(hi[0], lo[0])
        x_range = edge_slab_x_range(ra, ri, y0, y1, empty)
        x_range = edge_slab_x_range(ri, rb, y0, y1, x_range)
        x_range = edge_slab_x_range(rb, ra, y0, y1, x_range)
        if x_range[0] <= x_range[1]:
            c0 = ear_grid_cell(wp.vec2(x_range[0] - pad, y0), origin, inv_cell, dims)[0]
            c1 = ear_grid_cell(wp.vec2(x_range[1] + pad, y0), origin, inv_cell, dims)[0]
            row = cell_base + cy * dims[0]
            for k in range(cell_starts[row + c0], cell_starts[row + c1 + 1]):
                j = cell_points[k]
                if (
                    j != i
                    and j != a
                    and j != b
                    and active[j] == 1
                    and point_in_triangle(pa, pi, pb, ring_point(points2d, j, mirror))
                ):
                    return j
    return wp.int32(-1)


@wp.func
def ear_grade_grid(
    points2d: wp.array[wp.vec2],
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    active: wp.array[wp.int32],
    i: wp.int32,
    mirror: wp.int32,
    check_thin: wp.int32,
    start: wp.int32,
    cell_starts: wp.array[wp.int32],
    cell_base: wp.int32,
    cell_points: wp.array[wp.int32],
    shift: wp.vec2,
    inv_cell: wp.float32,
    dims: wp.vec2i,
) -> wp.int32:
    # ``ear_grade`` with the containment test walking grid cells instead of the ring
    # (``grid_ear_blocker``). It tests the same vertices (every active one but a, i and
    # b) with the same predicate, so it returns the same grade. The ring starts at
    # ``points2d[start]`` and its grid's cells at ``cell_starts[cell_base]``: both are 0 for the
    # one ring of ``compute_ears``, a packed loop's own for ``ring_compute_ears``.
    corner = ear_corner(points2d, left, right, i, mirror, check_thin)
    if corner < EAR_TEST_THIN:
        return corner
    if (
        grid_ear_blocker(
            points2d,
            active,
            left[i],
            i,
            right[i],
            mirror,
            start,
            cell_starts,
            cell_base,
            cell_points,
            shift,
            inv_cell,
            dims,
        )
        >= 0
    ):
        return EAR_NONE
    return unblocked_grade(corner)


@wp.func
def ear_flag(
    points2d: wp.array[wp.vec2],
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    active: wp.array[wp.int32],
    i: wp.int32,
    mirror: wp.int32,
    check_thin: wp.int32,
) -> wp.int32:
    # Corner ``i``'s ``ear_grade``, ``EAR_NONE`` when it is inactive: one round's first step in
    # ``ear_clip_block`` (one block walks every corner).
    # Nested rather than ``and``-joined: an inactive corner's ``left`` / ``right`` are stale, so
    # its ring walk must never run.
    flag = EAR_NONE
    if active[i] != 0:
        flag = ear_grade(points2d, left, right, active, i, mirror, check_thin)
    return flag


@wp.func
def grade_ear_at(
    points2d: wp.array[wp.vec2],
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    active: wp.array[wp.int32],
    mirror: wp.int32,
    cell_starts: wp.array[wp.int32],
    cell_points: wp.array[wp.int32],
    shift: wp.vec2,
    inv_cell: wp.float32,
    dims: wp.vec2i,
    state: wp.array[wp.int32],
    i: wp.int32,
    out_is_ear: wp.array[wp.int32],
):
    # Corner ``i``'s grade with the grid's containment test (``ear_grade_grid``), the round loop's
    # grading step, shared by ``compute_ears`` (a thread a corner) and ``ear_clip_rounds`` (the
    # CPU's one thread). ``state`` is the loop's carried scratch (``EAR_ANY_GOOD`` is raised here,
    # every writer storing the same 1), not a fresh per-call answer.
    grade = EAR_NONE
    if active[i] != 0:
        grade = ear_grade_grid(
            points2d,
            left,
            right,
            active,
            i,
            mirror,
            state[EAR_CHECK_THIN],
            0,
            cell_starts,
            0,
            cell_points,
            shift,
            inv_cell,
            dims,
        )
    out_is_ear[i] = grade
    if grade == EAR_GOOD:
        state[EAR_ANY_GOOD] = wp.int32(1)


# When the round loop hands its ring to ``ear_clip_tail``: from a round whose predecessor clipped
# at least one ear but fewer than one in ``EAR_TAIL_RATIO`` of the faces still to come -- the
# zipper, where a ring of corners at the rounding level (``corner_is_thin``) lets each clip make
# just its neighbour a good ear, so a round clips one ear a front -- or once at most
# ``EAR_TAIL_FACES`` faces are left, where a round is too little work for the device. A round that
# clipped nothing (the round before thin corners are walked) says nothing either way. The host
# passes both to ``compute_ears`` as ``tail``; a ratio past the ring's length and no faces keep the
# tail out. Ratios from 16 to 256 timed within 2 % of each other on stars, unit circles and noisy
# circles of 4 096 to 65 536 points (2026-11-10). The last faces go to the tail because the rounds
# left are as many as the ring's first ones and each still costs three launches: over stars, noisy
# circles and wavy rings of 2 048 to 65 536 points, 256 to 2 048 faces took the call 0.55-0.88x of
# none, and nothing between them stood out (2026-12-29).
EAR_TAIL_RATIO = 64
EAR_TAIL_FACES = 512
# ``ear_clip_tail`` hands a round back to the loop once its open corners (the containment walks
# it must run) pass the most the host lets it take, and the loop then keeps the ring for
# ``EAR_TAIL_HOLD_ROUNDS`` rounds before it may hand it over again.
EAR_TAIL_HOLD_ROUNDS = wp.int32(8)


@wp.kernel
def compute_ears(
    points2d: wp.array[wp.vec2],
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    active: wp.array[wp.int32],
    mirror: wp.int32,
    cell_starts: wp.array[wp.int32],
    cell_points: wp.array[wp.int32],
    shift: wp.vec2,
    inv_cell: wp.float32,
    dims: wp.vec2i,
    target: wp.int32,
    tail: wp.vec2i,
    state: wp.array[wp.int32],
    out_is_ear: wp.array[wp.int32],
) -> None:
    # ``grade_ear_at`` a thread a corner: the multi-launch path's grading step. Thread 0 also
    # decides whether this is the loop's last round (``tail``, ``EAR_TAIL_RATIO``): lowering the
    # condition here still lets the round finish, so the tail starts at a round boundary. The face
    # count is settled here (the clips run in the round's last launch).
    i = wp.int32(wp.tid())
    if i == 0:
        count = state[EAR_COUNT]
        clipped = count - state[EAR_LAST_COUNT]
        state[EAR_LAST_COUNT] = count
        remaining = target - count
        held = state[LOOP_ROUND] < state[EAR_TAIL_HOLD]
        if not held and clipped > 0 and (clipped * tail[0] < remaining or remaining <= tail[1]):
            state[LOOP_CONDITION] = wp.int32(0)
    grade_ear_at(
        points2d,
        left,
        right,
        active,
        mirror,
        cell_starts,
        cell_points,
        shift,
        inv_cell,
        dims,
        state,
        i,
        out_is_ear,
    )


@wp.func
def ear_priority(i: wp.int32) -> wp.uint32:
    # An effectively random but perfectly deterministic order on the ring indices -- see
    # ``array.lowbias32`` for why a hash and not the index itself, and for the bijectivity
    # ``ear_outranks`` leans on.
    return lowbias32(wp.uint32(i))


@wp.func
def ear_outranks(a: wp.int32, b: wp.int32) -> wp.bool:
    # Strict total order on ring indices. The hash is injective, so the index tiebreak below never
    # fires; it is there so the order stays total if the mixer is ever changed.
    key_a = ear_priority(a)
    key_b = ear_priority(b)
    if key_a != key_b:
        return key_a < key_b
    return a < b


@wp.func
def ear_eligible(grade: wp.int32, any_good: wp.int32) -> wp.bool:
    # A good ear always competes; a thin one only in a round that has no good ear anywhere.
    return grade == EAR_GOOD or (grade == EAR_THIN and any_good == 0)


@wp.func
def ear_selected(
    is_ear: wp.array[wp.int32],
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    i: wp.int32,
    any_good: wp.int32,
    start: wp.int32,
) -> wp.int32:
    # Select ear i iff it outranks every ear within ring-distance 2. This keeps chosen ears >= 3
    # apart, so their clip footprints {L[i], i, R[i]} are disjoint and can be clipped concurrently.
    # The globally top-ranked ear is always selected, guaranteeing progress.
    #
    # Rank is a *hash* of the ring index rather than the index itself, which is what makes the
    # round count logarithmic. Under the raw index, a ring whose ears alternate (any star polygon)
    # lets the ear at i - 2 suppress the ear at i for every i, so exactly one ear is clipped per
    # round and the clipper runs its full ``n``-round cap. Comparing by an effectively random key
    # instead makes this the textbook maximal-independent-set rule, which retires a constant
    # fraction of the ears per round. Shared by ``select_independent`` and ``ear_clip_block``.
    #
    # Only ``ear_eligible`` ears compete: a thin ear neither is selected nor suppresses a
    # neighbour while the round has a good ear (``any_good``). Ranks are taken on the index within
    # the ring at ``start``, so a packed ring (``triangulate_rings``) picks the ears it would alone.
    if not ear_eligible(is_ear[i], any_good):
        return wp.int32(0)
    # The four grades are loaded together, not each behind the test of the one before.
    left_i = left[i]
    r = right[i]
    ll = left[left_i]
    rr = right[r]
    grade_ll = is_ear[ll]
    grade_l = is_ear[left_i]
    grade_r = is_ear[r]
    grade_rr = is_ear[rr]
    if ear_eligible(grade_ll, any_good) and ear_outranks(ll - start, i - start):
        return wp.int32(0)
    if ear_eligible(grade_l, any_good) and ear_outranks(left_i - start, i - start):
        return wp.int32(0)
    if ear_eligible(grade_r, any_good) and ear_outranks(r - start, i - start):
        return wp.int32(0)
    if ear_eligible(grade_rr, any_good) and ear_outranks(rr - start, i - start):
        return wp.int32(0)
    return wp.int32(1)


@wp.kernel
def select_independent(
    is_ear: wp.array[wp.int32],
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    state: wp.array[wp.int32],
    out_selected: wp.array[wp.int32],
) -> None:
    i = wp.int32(wp.tid())
    out_selected[i] = ear_selected(is_ear, left, right, i, state[EAR_ANY_GOOD], 0)


@wp.func
def clip_ear(
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    active: wp.array[wp.int32],
    i: wp.int32,
    count: wp.array[wp.int32],
    count_slot: wp.int32,
    faces: wp.array2d[wp.int32],
) -> wp.int32:
    # Clip the selected ear at corner ``i``: append its triangle at the slot ``count[count_slot]``
    # hands out, retire the corner and link its neighbours past it, and return the slot. Selected
    # ears are >= 3 apart (``ear_selected``), so concurrent clips touch disjoint slots. Shared by
    # ``clip_selected`` and ``ear_clip_block``.
    a = left[i]
    b = right[i]
    # The selected ears are a third of the corners at most, so few lanes of a warp claim here:
    # ``kernels/array.append_slot`` (one atomic a warp) measured 1.00x on 2 k to 200 k-corner
    # rings (2026-11-02), declined.
    slot = wp.atomic_add(count, count_slot, 1)
    faces[slot, 0] = a
    faces[slot, 1] = i
    faces[slot, 2] = b
    active[i] = wp.int32(0)
    right[a] = b
    left[b] = a
    return slot


@wp.func
def clip_selected_at(
    selected: wp.array[wp.int32],
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    active: wp.array[wp.int32],
    target: wp.int32,
    max_rounds: wp.int32,
    i: wp.int32,
    out_faces: wp.array2d[wp.int32],
    out_state: wp.array[wp.int32],
):
    # The round's clips, and the ear loop's control, kept on device so ``wp.capture_while`` can
    # drive the rounds without a readback each time (the slot table is ``array.LOOP_ROUND`` /
    # ``LOOP_CONDITION``). The control needs no launch of its own: thread 0 advances the round and
    # the thin flag (nothing a clip reads), and the condition, seeded ``1`` by ``init_ear_clip``,
    # is only ever lowered -- by thread 0 at the round cap, and by the clip whose slot reaches the
    # ``target`` face count, which the atomic's return names -- so the loop stops after the round
    # in which ``count < target and round < max_rounds`` first fails, as a separate pass reading
    # both after the clips would. The round cap is what stops a degenerate or self-intersecting
    # loop that never retires an ear -- the same bound the host-driven form got from iterating
    # ``range(n)``.
    # Shared by ``clip_selected`` (a thread a corner) and ``ear_clip_rounds``.
    if i == 0:
        round_next = out_state[LOOP_ROUND] + 1
        out_state[LOOP_ROUND] = round_next
        out_state[EAR_CHECK_THIN] = wp.where(out_state[EAR_ANY_GOOD] == 0, wp.int32(1), wp.int32(0))
        out_state[EAR_ANY_GOOD] = wp.int32(0)
        if round_next >= max_rounds:
            out_state[LOOP_CONDITION] = wp.int32(0)
    if selected[i] != 0:
        slot = clip_ear(left, right, active, i, out_state, EAR_COUNT, out_faces)
        if slot + 1 >= target:
            out_state[LOOP_CONDITION] = wp.int32(0)


@wp.kernel
def clip_selected(
    selected: wp.array[wp.int32],
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    active: wp.array[wp.int32],
    target: wp.int32,
    max_rounds: wp.int32,
    out_faces: wp.array2d[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # ``clip_selected_at`` a thread a corner: the round's clips and the loop control.
    i = wp.int32(wp.tid())
    clip_selected_at(selected, left, right, active, target, max_rounds, i, out_faces, out_state)


@wp.kernel
def ear_clip_rounds(
    points2d: wp.array[wp.vec2],
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    active: wp.array[wp.int32],
    mirror: wp.int32,
    cell_starts: wp.array[wp.int32],
    cell_points: wp.array[wp.int32],
    shift: wp.vec2,
    inv_cell: wp.float32,
    dims: wp.vec2i,
    is_ear: wp.array[wp.int32],
    selected: wp.array[wp.int32],
    target: wp.int32,
    max_rounds: wp.int32,
    out_faces: wp.array2d[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # dim=1. Every round of ``compute_ears`` -> ``select_independent`` -> ``clip_selected`` by one
    # thread, each step walking the corners in index order: the CPU engine. The CPU device runs a
    # launch's threads in turn, so the three launches a round (and the condition read before each)
    # bought it no parallelism; this is the same steps in the same order, in one launch, stopping
    # where the round loop's ``LOOP_CONDITION`` stops it.
    n = active.shape[0]
    while out_state[LOOP_CONDITION] != 0:
        for i in range(n):
            grade_ear_at(
                points2d,
                left,
                right,
                active,
                mirror,
                cell_starts,
                cell_points,
                shift,
                inv_cell,
                dims,
                out_state,
                i,
                is_ear,
            )
        any_good = out_state[EAR_ANY_GOOD]
        for i in range(n):
            selected[i] = ear_selected(is_ear, left, right, i, any_good, 0)
        for i in range(n):
            clip_selected_at(
                selected, left, right, active, target, max_rounds, i, out_faces, out_state
            )


# ``ear_clip_tail``'s corner words: the corner's ``ear_corner`` class with thin corners walked
# (``EAR_NONE``, ``EAR_THIN``, ``EAR_TEST_THIN`` or ``EAR_TEST_GOOD``) in the low bits, and a
# bit for each candidate list holding an entry for it. A corner the class sends to no walk and no
# grade (``EAR_NONE``) is in neither list; ``EAR_THIN`` and ``EAR_TEST_GOOD`` corners are in the
# good list, which every round grades; ``EAR_TEST_THIN`` corners are in the thin list, which only a
# round walking thin corners grades. ``EAR_UNBLOCKED`` marks a corner whose containment walk found
# its triangle empty: a clip only deactivates vertices, so the triangle stays empty until a clip
# beside the corner changes it, and that clip reclasses the corner (``tail_classify``), clearing
# the bit.
EAR_CLASS_MASK = wp.int32(7)
EAR_IN_GOOD = wp.int32(8)
EAR_IN_THIN = wp.int32(16)
EAR_UNBLOCKED = wp.int32(32)


@wp.func
def tail_entry_valid(
    corners: wp.array[wp.int32], active: wp.array[wp.int32], i: wp.int32, bit: wp.int32
) -> wp.bool:
    # Whether corner ``i``'s entry in the list ``bit`` names is current: the corner is active and
    # its class still belongs in that list. A list keeps an entry whose class has moved until it is
    # compacted (``tail_compact``); the list's bit says the entry exists, so a corner is never
    # listed twice in one list.
    corner = corners[i] & EAR_CLASS_MASK
    in_good = corner == EAR_THIN or corner == EAR_TEST_GOOD
    belongs = wp.where(bit == EAR_IN_GOOD, in_good, corner == EAR_TEST_THIN)
    return active[i] != 0 and belongs


@wp.func
def tail_classify(
    points2d: wp.array[wp.vec2],
    a: wp.int32,
    i: wp.int32,
    b: wp.int32,
    mirror: wp.int32,
    corners: wp.array[wp.int32],
    word: wp.int32,
) -> wp.vec2i:
    # Store the class of corner ``i``, between ``a`` and ``b``, in its word (``word``, its current
    # one) and return whether it now needs an entry in the good and in the thin list that it does
    # not have yet; the caller appends them. The class is ``corner_class`` with thin corners
    # walked; the word keeps only its list bits, so ``EAR_UNBLOCKED`` clears.
    corner = corner_class(points2d, a, i, b, mirror, wp.int32(1))
    to_good = wp.where(
        (corner == EAR_THIN or corner == EAR_TEST_GOOD) and (word & EAR_IN_GOOD) == 0, 1, 0
    )
    to_thin = wp.where(corner == EAR_TEST_THIN and (word & EAR_IN_THIN) == 0, 1, 0)
    corners[i] = (
        (word & (EAR_IN_GOOD | EAR_IN_THIN))
        | corner
        | wp.where(to_good != 0, EAR_IN_GOOD, 0)
        | wp.where(to_thin != 0, EAR_IN_THIN, 0)
    )
    return wp.vec2i(to_good, to_thin)


@wp.func
def tail_append(
    lists: wp.array[wp.int32],
    base: wp.int32,
    length: wp.int32,
    counter: wp.array[wp.int32],
    slot_index: wp.int32,
    i: wp.int32,
    flag: wp.int32,
) -> None:
    # Append corner ``i`` to the list at ``lists[base]`` of block-uniform ``length`` when ``flag``
    # is set, through ``counter[slot_index]`` (zeroed before the pass; one atomic a warp,
    # ``append_slot_if``, whose order decides nothing). Every lane of a warp calls it together.
    slot = append_slot_if(counter, slot_index, flag)
    if flag != 0:
        lists[base + length + slot] = i


@wp.func
def tail_compact(
    lists: wp.array[wp.int32],
    base: wp.int32,
    length: wp.int32,
    bit: wp.int32,
    corners: wp.array[wp.int32],
    active: wp.array[wp.int32],
    lane: wp.int32,
) -> wp.int32:
    # Drop the entries ``tail_entry_valid`` rejects from the list at ``lists[base]`` in place, a
    # block-wide chunk at a time ranked by an exclusive tile scan (an entry moves only down, and
    # each chunk's entries are read before its scan), clearing the dropped corners' ``bit``.
    # Every lane must call it; returns the new length, block-uniform.
    carry = wp.int32(0)
    for chunk in range(0, length, wp.block_dim()):
        k = chunk + lane
        i = wp.int32(-1)
        keep = wp.int32(0)
        if k < length:
            i = lists[base + k]
            if tail_entry_valid(corners, active, i, bit):
                keep = wp.int32(1)
            else:
                corners[i] = corners[i] - bit
        before = carry + wp.untile(wp.tile_scan_exclusive(wp.tile(keep)))
        if keep != 0:
            lists[base + before] = i
        carry += block_sum(keep)
    return carry


# Points a run of the tail's box tree holds, and the nodes a node of it does.
EAR_RUN = 32
# Levels of the tree at most: runs of ``EAR_RUN`` points, of ``EAR_RUN`` runs, up to at most
# ``EAR_RUN`` nodes.
EAR_TREE_LEVELS = 6
# Open corners the tail walks at once, and the widest round it takes of a ring from the round loop:
# a wider one is the loop's. At 128 the last ``EAR_TAIL_FACES`` faces of a noisy ring came back
# once, two launches more; 512 took rings of 2 048 to 16 384 points 0.79-0.98x of that (2026-12-29).
EAR_TAIL_OPEN_MAX = 128
EAR_TAIL_WIDEST = 512
# Nodes ``tail_mark_blocked`` may hold: at most ``EAR_TREE_LEVELS`` passes' worth, one a level.
EAR_TAIL_STACK = 3072

# ``ear_clip_tail``'s working state, in the block's shared memory, as 4-byte words: its counters,
# the tree's level bounds, the queue of open corners with a flag and a triangle each, the stack.
TAIL_OPEN = wp.int32(0)
TAIL_ANY_GOOD = wp.int32(1)
TAIL_CLIPS = wp.int32(2)
TAIL_GOOD_ADDS = wp.int32(3)
TAIL_THIN_ADDS = wp.int32(4)
TAIL_FACES = wp.int32(5)
TAIL_PUSHES = wp.int32(6)
TAIL_COUNTERS = 9
_TAIL_WORDS = TAIL_COUNTERS + EAR_TREE_LEVELS + 1 + EAR_TAIL_OPEN_MAX * (4 + 6) + EAR_TAIL_STACK

# The address of the block's table: one a kernel. CUDA only.
_TAIL_TABLE = f"""
#if defined(__CUDA_ARCH__)
static __shared__ int words[{_TAIL_WORDS}];
return (unsigned long long)words;
#else
return 0;
#endif
"""


@wp.func_native(_TAIL_TABLE)
def tail_table() -> wp.uint64: ...


def ear_tree_size(n_ring: int) -> int:
    """Nodes of the box tree ``ear_tree_boxes`` builds over ``n_ring`` points."""
    size = nodes = -(-n_ring // EAR_RUN)
    while nodes > EAR_RUN:
        nodes = -(-nodes // EAR_RUN)
        size += nodes
    return size


@wp.func
def ear_tree_boxes(
    points2d: wp.array[wp.vec2],
    n: wp.int32,
    mirror: wp.int32,
    lane: wp.int32,
    bases: wp.array[wp.int32],
    boxes: wp.array[wp.vec4],
) -> wp.int32:
    # The box tree over the ring's points in their own order, clipped ones too, built by the block:
    # ``boxes`` holds each level's nodes as (least corner, negated greatest), level ``l`` from
    # ``bases[l]`` to ``bases[l + 1]``. Consecutive points of a ring are close, so the boxes are
    # tight without a sort. Returns the top level, the first of at most ``EAR_RUN`` nodes.
    lanes = wp.block_dim()
    base = wp.int32(0)
    below = wp.int32(0)
    size = n
    level = wp.int32(0)
    while True:
        nodes = (size + EAR_RUN - 1) // EAR_RUN
        if lane == 0:
            bases[level] = base
            bases[level + 1] = base + nodes
        for node in range(lane, nodes, lanes):
            box = wp.vec4(FLOAT32_INF_CONSTANT)
            for k in range(node * EAR_RUN, wp.min((node + 1) * EAR_RUN, size)):
                item = wp.vec4(FLOAT32_INF_CONSTANT)
                if level == 0:
                    p = ring_point(points2d, k, mirror)
                    item = wp.vec4(p[0], p[1], -p[0], -p[1])
                else:
                    item = boxes[below + k]
                # A NaN never enters the box.
                for c in range(4):
                    if item[c] < box[c]:
                        box[c] = item[c]
            boxes[base + node] = box
        sync_block()
        if nodes <= EAR_RUN:
            break
        below = base
        base += nodes
        size = nodes
        level += 1
    return level


@wp.func
def outside_edge(p: wp.vec2, q: wp.vec2, box: wp.vec4, pad: wp.float32) -> wp.bool:
    # Whether the box's corner furthest to the left of (p, q) is still to its right by ``pad``.
    d = q - p
    x = wp.where(d[1] > 0.0, box[0], -box[2])
    y = wp.where(d[0] > 0.0, -box[3], box[1])
    return d[0] * (y - p[1]) - d[1] * (x - p[0]) < -pad * (wp.abs(d[0]) + wp.abs(d[1]))


@wp.func
def ear_misses_box(pa: wp.vec2, pi: wp.vec2, pb: wp.vec2, box: wp.vec4) -> wp.bool:
    # Whether no point of a box of the ear tree can pass ``point_in_triangle(pa, pi, pb, ...)``:
    # the box is off the triangle's own, or wholly outside one of its edges, by more than
    # ``EAR_GRID_PAD_ULPS`` ulps of the coordinates, which the rounding of either test cannot reach.
    lo = wp.min(pa, wp.min(pi, pb))
    hi = wp.max(pa, wp.max(pi, pb))
    scale = wp.max(wp.max(wp.abs(lo[0]), wp.abs(lo[1])), wp.max(wp.abs(hi[0]), wp.abs(hi[1])))
    pad = EAR_GRID_PAD_ULPS * FLOAT32_EPS * scale
    if box[0] > hi[0] + pad or box[1] > hi[1] + pad or -box[2] < lo[0] - pad:
        return True
    if -box[3] < lo[1] - pad:
        return True
    return (
        outside_edge(pa, pi, box, pad)
        or outside_edge(pi, pb, box, pad)
        or outside_edge(pb, pa, box, pad)
    )


@wp.func
def tail_test_box(triangles: wp.array2d[wp.float32], q: wp.int32, box: wp.vec4) -> wp.int32:
    # Whether queued corner ``q``'s triangle may reach into the box, as a flag.
    missed = ear_misses_box(
        wp.vec2(triangles[q, 0], triangles[q, 1]),
        wp.vec2(triangles[q, 2], triangles[q, 3]),
        wp.vec2(triangles[q, 4], triangles[q, 5]),
        box,
    )
    return wp.where(missed, 0, 1)


@wp.func
def tail_mark_blocked(
    points2d: wp.array[wp.vec2],
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    active: wp.array[wp.int32],
    mirror: wp.int32,
    boxes: wp.array[wp.vec4],
    bases: wp.array[wp.int32],
    top: wp.int32,
    lane: wp.int32,
    n_open: wp.int32,
    counters: wp.array[wp.int32],
    queue: wp.array[wp.int32],
    blocked: wp.array[wp.int32],
    triangles: wp.array2d[wp.float32],
    ends: wp.array2d[wp.int32],
    stack: wp.array[wp.int32],
) -> None:
    # Set ``blocked[q]`` for every queued corner whose triangle holds an active vertex other than
    # its own three: the vertices ``grid_ear_blocker`` tests, by the same predicate, found through
    # the box tree instead. The block walks every corner's tree together, a warp a node and a lane
    # a child, off one stack in shared memory of (node, corner) pairs. The nodes popped are the
    # last pushed, so the stack never holds more than a pass's pushes a level. Every lane must
    # call it, past a barrier; it ends in one.
    lanes = wp.block_dim()
    if lane < n_open:
        i = queue[lane]
        a = left[i]
        b = right[i]
        pa = ring_point(points2d, a, mirror)
        pi = ring_point(points2d, i, mirror)
        pb = ring_point(points2d, b, mirror)
        ends[lane, 0] = a
        ends[lane, 1] = b
        triangles[lane, 0] = pa[0]
        triangles[lane, 1] = pa[1]
        triangles[lane, 2] = pi[0]
        triangles[lane, 3] = pi[1]
        triangles[lane, 4] = pb[0]
        triangles[lane, 5] = pb[1]
        blocked[lane] = wp.int32(0)
    if lane == 0:
        for slot in range(3):
            counters[TAIL_PUSHES + slot] = wp.int32(0)
    sync_block()
    # Each corner starts at the lowest level whose nodes the lanes can all test at once.
    start = top
    while start > 0 and (bases[start] - bases[start - 1]) * n_open <= lanes:
        start -= 1
    first = bases[start]
    nodes = bases[start + 1] - first
    turn = wp.int32(0)
    for chunk in range(0, n_open * nodes, lanes):
        k = chunk + lane
        q = k // nodes
        node = first + k % nodes
        push = wp.int32(0)
        if q < n_open:
            push = tail_test_box(triangles, q, boxes[node])
        slot = append_slot_if(counters, TAIL_PUSHES + turn, push)
        if push != 0:
            stack[slot] = node * EAR_TAIL_OPEN_MAX + q
        sync_block()
        held = counters[TAIL_PUSHES + turn]
        while held > 0:
            popped = wp.min(held, lanes // EAR_RUN)
            held -= popped
            entry = wp.int32(-1)
            if lane // EAR_RUN < popped:
                entry = stack[held + lane // EAR_RUN]
            following = wp.where(turn == 2, 0, turn + 1)
            if lane == 0:
                # The count after next: the one just read may still be being read.
                counters[TAIL_PUSHES + wp.where(following == 2, 0, following + 1)] = wp.int32(0)
            sync_block()
            push = wp.int32(0)
            node = wp.int32(0)
            q = wp.int32(0)
            if entry >= 0:
                q = entry % EAR_TAIL_OPEN_MAX
                node = entry // EAR_TAIL_OPEN_MAX
                child = lane % EAR_RUN
                if blocked[q] == 0:
                    if node < bases[1]:
                        j = node * EAR_RUN + child
                        if j < active.shape[0]:
                            alive = active[j]
                            p = ring_point(points2d, j, mirror)
                            inside = point_in_triangle(
                                wp.vec2(triangles[q, 0], triangles[q, 1]),
                                wp.vec2(triangles[q, 2], triangles[q, 3]),
                                wp.vec2(triangles[q, 4], triangles[q, 5]),
                                p,
                            )
                            if inside and alive != 0:
                                if j != queue[q] and j != ends[q, 0] and j != ends[q, 1]:
                                    blocked[q] = wp.int32(1)
                    else:
                        level = wp.int32(1)
                        while node >= bases[level + 1]:
                            level += 1
                        node = bases[level - 1] + (node - bases[level]) * EAR_RUN + child
                        if node < bases[level]:
                            push = tail_test_box(triangles, q, boxes[node])
            slot = append_slot_if(counters, TAIL_PUSHES + following, push)
            if push != 0:
                stack[held + slot] = node * EAR_TAIL_OPEN_MAX + q
            sync_block()
            turn = following
            held += counters[TAIL_PUSHES + turn]
        # The next chunk counts from zero again: ``turn``'s own count is zero here.


@wp.kernel(enable_backward=False, module="unique")
def ear_clip_tail(
    points2d: wp.array[wp.vec2],
    left: wp.array[wp.int32],
    right: wp.array[wp.int32],
    active: wp.array[wp.int32],
    mirror: wp.int32,
    is_ear: wp.array[wp.int32],
    clips: wp.array[wp.int32],
    lists: wp.array[wp.int32],
    corners: wp.array[wp.int32],
    boxes: wp.array[wp.vec4],
    alive: wp.array[wp.int32],
    open_max: wp.int32,
    target: wp.int32,
    max_rounds: wp.int32,
    out_faces: wp.array2d[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # The rest of the round loop (``compute_ears`` -> ``select_independent`` -> ``clip_selected``)
    # by one block, from the round boundary ``compute_ears`` handed it at: the same grades, the
    # same selection and the same clips round by round, so the same faces. What differs is what a
    # round costs: it touches only the corners that can be ears. Every active corner is classed
    # once (``tail_classify``); a clip reclasses only its two neighbours, the only corners whose
    # class it changes. The good list (``EAR_THIN`` and ``EAR_TEST_GOOD`` classes) is graded every
    # round; the thin list (``EAR_TEST_THIN``) only in a round walking thin corners, the round
    # after one resetting its grades; every other corner's grade is ``EAR_NONE`` throughout. Only
    # a graded corner can be selected, so selection walks the same lists and queues the round's
    # clips (``clips``), and the clip pass walks that queue. A zipper round (``EAR_TAIL_RATIO``)
    # thus costs its few candidates and its barriers, where the round loop paid three launches over
    # the ring. The open corners' containment walks, a zipper round's candidate ears, are shared by
    # the whole block (``tail_mark_blocked``). A walk that finds its corner's triangle empty marks
    # it ``EAR_UNBLOCKED``, and the corner is graded without a walk until a clip beside it
    # reclasses it. That walk cannot be inferred: a reclassed corner's new triangle (la, a, b) is
    # not covered by its old one (la, a, i) and the clipped ear (a, i, b) even in exact arithmetic
    # (both lie on the same side of a-i), and walking only its part beyond la-i keeps 92 % of the
    # star's candidate points (2026-11-13).
    #
    # ``open_max`` is the widest round it takes, or at least the ring's length to clip a whole ring
    # that no loop started, seeding the links itself: then no grid, sort or recorded loop is
    # needed, which is most of a call on a ring of a few hundred points (``EAR_TREE_BLOCK_MAX``).
    #
    # ``lists`` holds the good list in its first ``n_ring`` entries and the thin list in its
    # second, each at most one entry a corner (``EAR_IN_GOOD`` / ``EAR_IN_THIN``) and compacted in
    # place once mostly stale; ``clips`` also queues the round's open corners, before its clips.
    # CUDA only: the CPU's ``ear_clip_rounds`` runs every round in one launch already.
    #
    # The counters, the queue and the walk's stack live in the block's shared memory and its steps
    # end in bare barriers. Against the same rounds with both in global memory and a tile sum a
    # barrier, and the walk dealt over the ear grid's rows, most of them empty along a triangle
    # across the ring: the 65 536-point star 0.54x, unit circles of 65 536 / 16 384 points 0.41x /
    # 0.25x, byte-identical faces (2026-12-29). Half a round is still the walk, about 2.5 passes of
    # the stack. Tried and dropped: a lane for each of a clip's two neighbours (1.04-1.18x, for
    # the barrier it needs).
    _block, lane = wp.tid()
    lanes = wp.block_dim()
    n = active.shape[0]
    rounds = wp.int32(0)
    clipped_total = wp.int32(0)
    check_thin = wp.int32(0)
    if open_max < n:
        rounds = out_state[LOOP_ROUND]
        clipped_total = out_state[EAR_COUNT]
        check_thin = out_state[EAR_CHECK_THIN]
    else:
        # A whole ring: no round has run.
        for i in range(lane, n, lanes):
            init_ring_slot(left, right, active, 0, i, n)
    table = tail_table()
    counters = wp.array(ptr=table, shape=(TAIL_COUNTERS,), dtype=wp.int32)
    table += wp.uint64(4 * TAIL_COUNTERS)
    bases = wp.array(ptr=table, shape=(EAR_TREE_LEVELS + 1,), dtype=wp.int32)
    table += wp.uint64(4 * (EAR_TREE_LEVELS + 1))
    queue = wp.array(ptr=table, shape=(EAR_TAIL_OPEN_MAX,), dtype=wp.int32)
    table += wp.uint64(4 * EAR_TAIL_OPEN_MAX)
    blocked = wp.array(ptr=table, shape=(EAR_TAIL_OPEN_MAX,), dtype=wp.int32)
    table += wp.uint64(4 * EAR_TAIL_OPEN_MAX)
    triangles = wp.array(ptr=table, shape=(EAR_TAIL_OPEN_MAX, 6), dtype=wp.float32)
    table += wp.uint64(24 * EAR_TAIL_OPEN_MAX)
    ends = wp.array(ptr=table, shape=(EAR_TAIL_OPEN_MAX, 2), dtype=wp.int32)
    table += wp.uint64(8 * EAR_TAIL_OPEN_MAX)
    stack = wp.array(ptr=table, shape=(EAR_TAIL_STACK,), dtype=wp.int32)
    if lane < TAIL_COUNTERS:
        counters[lane] = wp.where(lane == TAIL_FACES, clipped_total, 0)
    top = ear_tree_boxes(points2d, n, mirror, lane, bases, boxes)
    for run in range(lane, alive.shape[0], lanes):
        count = wp.int32(0)
        for i in range(run * EAR_RUN, wp.min((run + 1) * EAR_RUN, n)):
            count += active[i]
        alive[run] = count
        if count == 0:
            boxes[run] = wp.vec4(FLOAT32_INF_CONSTANT)
    # Class every active corner and list it; no grade carries over from the loop.
    for chunk in range(0, n, lanes):
        i = chunk + lane
        want = wp.vec2i(0, 0)
        if i < n:
            is_ear[i] = EAR_NONE
            if active[i] != 0:
                want = tail_classify(points2d, left[i], i, right[i], mirror, corners, wp.int32(0))
            else:
                corners[i] = EAR_NONE
        tail_append(lists, 0, 0, counters, TAIL_GOOD_ADDS, i, want[0])
        tail_append(lists, n, 0, counters, TAIL_THIN_ADDS, i, want[1])
    sync_block()
    good_length = counters[TAIL_GOOD_ADDS]
    thin_length = counters[TAIL_THIN_ADDS]
    good_stale = wp.int32(0)
    thin_stale = wp.int32(0)
    thin_graded = wp.int32(0)
    # A counter is zeroed by lane 0 in a step no lane reads or appends to it, a barrier before
    # the next that does.
    while clipped_total < target and rounds < max_rounds:
        # Grading: a class the corner alone decides is its grade; an open one waits in ``is_ear``
        # for its walk, queued in ``clips``. A thin list graded last round and not this one is reset
        # to ``EAR_NONE``.
        for k in range(lane, good_length, lanes):
            i = lists[k]
            corner = EAR_NONE
            if tail_entry_valid(corners, active, i, EAR_IN_GOOD):
                word = corners[i]
                corner = word & EAR_CLASS_MASK
                if corner == EAR_TEST_GOOD and (word & EAR_UNBLOCKED) != 0:
                    corner = EAR_GOOD
                    counters[TAIL_ANY_GOOD] = wp.int32(1)
                is_ear[i] = corner
            open_corner = wp.where(corner == EAR_TEST_GOOD, 1, 0)
            slot = append_slot_if(counters, TAIL_OPEN, open_corner)
            if open_corner != 0:
                clips[slot] = i
        if check_thin != 0 or thin_graded != 0:
            for k in range(lane, thin_length, lanes):
                i = lists[n + k]
                open_corner = wp.int32(0)
                if tail_entry_valid(corners, active, i, EAR_IN_THIN):
                    grade = wp.where(check_thin != 0, EAR_TEST_THIN, EAR_NONE)
                    if check_thin != 0 and (corners[i] & EAR_UNBLOCKED) != 0:
                        grade = EAR_THIN
                    open_corner = wp.where(grade == EAR_TEST_THIN, 1, 0)
                    is_ear[i] = grade
                slot = append_slot_if(counters, TAIL_OPEN, open_corner)
                if open_corner != 0:
                    clips[slot] = i
        thin_graded = check_thin
        sync_block()
        n_open = counters[TAIL_OPEN]
        if n_open > open_max:
            # A round with more walks than the block should take (thin corners walked
            # after a round without a good ear, and the bursts that follow) goes back to the round
            # loop, as from a round boundary: the grades just written are the loop's to redo.
            if lane == 0:
                out_state[LOOP_ROUND] = rounds
                out_state[EAR_COUNT] = clipped_total
                out_state[EAR_CHECK_THIN] = check_thin
                out_state[EAR_ANY_GOOD] = wp.int32(0)
                out_state[EAR_LAST_COUNT] = clipped_total
                out_state[LOOP_CONDITION] = wp.int32(1)
                out_state[EAR_TAIL_HOLD] = rounds + EAR_TAIL_HOLD_ROUNDS
            return
        for batch in range(0, n_open, EAR_TAIL_OPEN_MAX):
            n_batch = wp.min(n_open - batch, EAR_TAIL_OPEN_MAX)
            if lane < n_batch:
                queue[lane] = clips[batch + lane]
            tail_mark_blocked(
                points2d,
                left,
                right,
                active,
                mirror,
                boxes,
                bases,
                top,
                lane,
                n_batch,
                counters,
                queue,
                blocked,
                triangles,
                ends,
                stack,
            )
            if lane < n_batch:
                i = queue[lane]
                grade = EAR_NONE
                if blocked[lane] == 0:
                    grade = unblocked_grade(is_ear[i])
                    corners[i] = corners[i] | EAR_UNBLOCKED
                    if grade == EAR_GOOD:
                        counters[TAIL_ANY_GOOD] = wp.int32(1)
                is_ear[i] = grade
            sync_block()
        any_good = counters[TAIL_ANY_GOOD]
        # Selection over the graded lists; the selected ears are queued for the clip pass.
        if lane == 0:
            counters[TAIL_OPEN] = wp.int32(0)
            counters[TAIL_GOOD_ADDS] = wp.int32(0)
            counters[TAIL_THIN_ADDS] = wp.int32(0)
        for k in range(lane, good_length, lanes):
            i = lists[k]
            pick = wp.int32(0)
            if tail_entry_valid(corners, active, i, EAR_IN_GOOD):
                pick = ear_selected(is_ear, left, right, i, any_good, 0)
            tail_append(clips, 0, 0, counters, TAIL_CLIPS, i, pick)
        if check_thin != 0:
            for k in range(lane, thin_length, lanes):
                i = lists[n + k]
                pick = wp.int32(0)
                if tail_entry_valid(corners, active, i, EAR_IN_THIN):
                    pick = ear_selected(is_ear, left, right, i, any_good, 0)
                tail_append(clips, 0, 0, counters, TAIL_CLIPS, i, pick)
        sync_block()
        n_clips = counters[TAIL_CLIPS]
        # The clips; each reclasses its two neighbours, which no other clip of the round touches
        # (selected ears are at least three apart), so their new classes read settled links.
        if lane == 0:
            counters[TAIL_ANY_GOOD] = wp.int32(0)
        for k in range(lane, n_clips, lanes):
            i = clips[k]
            a = left[i]
            b = right[i]
            before = left[a]
            after = right[b]
            clip_ear(left, right, active, i, counters, TAIL_FACES, out_faces)
            is_ear[i] = EAR_NONE
            is_ear[a] = EAR_NONE
            is_ear[b] = EAR_NONE
            want_a = tail_classify(points2d, before, a, b, mirror, corners, corners[a])
            want_b = tail_classify(points2d, a, b, after, mirror, corners, corners[b])
            tail_append(lists, 0, good_length, counters, TAIL_GOOD_ADDS, a, want_a[0])
            tail_append(lists, 0, good_length, counters, TAIL_GOOD_ADDS, b, want_b[0])
            tail_append(lists, n, thin_length, counters, TAIL_THIN_ADDS, a, want_a[1])
            tail_append(lists, n, thin_length, counters, TAIL_THIN_ADDS, b, want_b[1])
            if wp.atomic_sub(alive, i // EAR_RUN, 1) == 1:
                boxes[i // EAR_RUN] = wp.vec4(FLOAT32_INF_CONSTANT)
        sync_block()
        if lane == 0:
            counters[TAIL_CLIPS] = wp.int32(0)
        good_length += counters[TAIL_GOOD_ADDS]
        thin_length += counters[TAIL_THIN_ADDS]
        clipped_total += n_clips
        rounds += 1
        check_thin = 1 - any_good
        # A clip leaves up to three stale entries (the clipped corner and a reclassed neighbour's
        # old entry, in either list); a list longer than one pass of the lanes is compacted once
        # that bound passes half its length (a shorter one costs a lane one entry either way).
        good_stale += 3 * n_clips
        thin_stale += 3 * n_clips
        if good_length > lanes and 2 * good_stale > good_length:
            good_length = tail_compact(lists, 0, good_length, EAR_IN_GOOD, corners, active, lane)
            good_stale = wp.int32(0)
        if thin_length > lanes and 2 * thin_stale > thin_length:
            thin_length = tail_compact(lists, n, thin_length, EAR_IN_THIN, corners, active, lane)
            thin_stale = wp.int32(0)
    if lane == 0:
        out_state[LOOP_ROUND] = rounds
        out_state[EAR_COUNT] = clipped_total


# Rings up to this length are clipped by ``ear_clip_block`` -- the whole round loop as one block --
# on the CPU device, and in the packed ``triangulate_rings`` on both. At this size a round is too
# little work to fill the device, so what the multi-launch form pays is recording and replaying its
# conditional graph, flat in ``n``; one block of ``EAR_BLOCK_DIM`` lanes trades that for three
# block barriers a round. But the block walks the ring for every corner's containment test (O(n)
# each), where the round loop walks the ear grid (``ear_grade_grid``): on the CPU device, where a
# block is one lane and a launch grid a serial loop, level at ~640 corners and 0.5x the loop's
# speed at 1 024, 0.1x at 4 096.
EAR_ONE_BLOCK_MAX = 512
# One ring on CUDA goes to ``ear_clip_block`` up to the first length, then whole to
# ``ear_clip_tail``, whose tree makes the walks O(log n), up to the second, then to the round loop.
# Against the quadratic block the tree one runs 1.05-1.25x at 8 to 32 corners, 0.95x at 64 and
# 0.38-0.48x at 512; against the loop and its tail 0.47-0.71x at 1 024 and level between 1 536
# (random radii) and 3 000 (stars, wavy rings), with 5x to 20x lost by 16 384 (2026-12-29).
EAR_ONE_BLOCK_MAX_CUDA = 48
EAR_TREE_BLOCK_MAX = 1536
EAR_BLOCK_DIM = 1024


@wp.func
def ear_clip_ring(
    points2d: wp.array[wp.vec2],
    start: wp.int32,
    n: wp.int32,
    mirror: wp.int32,
    lane: wp.int32,
    faces: wp.array2d[wp.int32],
    ring: wp.array2d[wp.int32],
    count: wp.array[wp.int32],
    count_slot: wp.int32,
) -> wp.int32:
    # ``init_ear_clip`` plus every round of ``compute_ears`` -> ``select_independent`` ->
    # ``clip_selected`` (and its loop control) on the ring ``points2d[start : start + n]``, by
    # one block whose lanes stride the ring by ``wp.block_dim()`` -- so on the CPU device, where a
    # block is one lane, it is the same serial walk the three launches make, corner by corner in
    # index order. The block barriers are ``block_sum`` calls (Warp exposes no other): one after
    # each step, the last of which also totals the round's clips, so the loop condition is
    # block-uniform. The ear rule, the selection rule, the ring's initial links and the clip are
    # the ``ear_flag`` / ``ear_selected`` / ``init_ring_slot`` / ``clip_ear`` the three launches
    # call too; the containment test is the ring walk (``ear_grade``), not the grid.
    #
    # ``ring`` is ``(5, *)`` scratch indexed like ``points2d``: rows ``left``, ``right``,
    # ``active``, ``is_ear``, ``selected``. Faces hold ``points2d`` indices and are appended at
    # the slot ``count[count_slot]`` hands out, which the caller seeds before a barrier. Returns the
    # faces clipped, the same on every lane.
    left = ring[0]
    right = ring[1]
    active = ring[2]
    is_ear = ring[3]
    selected = ring[4]
    for i in range(lane, n, wp.block_dim()):
        init_ring_slot(left, right, active, start, i, n)
    clipped_total = block_sum(wp.int32(0))
    rounds = wp.int32(0)
    check_thin = wp.int32(0)
    while clipped_total < n - 2 and rounds < n:
        good = wp.int32(0)
        for k in range(lane, n, wp.block_dim()):
            i = start + k
            grade = ear_flag(points2d, left, right, active, i, mirror, check_thin)
            is_ear[i] = grade
            if grade == EAR_GOOD:
                good = wp.int32(1)
        # The barrier after the grading, and the round's "some ear is good" for every lane.
        any_good = wp.where(block_sum(good) > 0, wp.int32(1), wp.int32(0))
        check_thin = 1 - any_good
        for k in range(lane, n, wp.block_dim()):
            selected[start + k] = ear_selected(is_ear, left, right, start + k, any_good, start)
        block_barrier()
        clipped = wp.int32(0)
        for k in range(lane, n, wp.block_dim()):
            if selected[start + k] != 0:
                clip_ear(left, right, active, start + k, count, count_slot, faces)
                clipped += 1
        clipped_total += block_sum(clipped)
        rounds += 1
    return clipped_total


@wp.kernel(enable_backward=False)
def ear_clip_block(
    points2d: wp.array[wp.vec2],
    mirror: wp.int32,
    out_faces: wp.array2d[wp.int32],
    out_ring: wp.array2d[wp.int32],
    out_count: wp.array[wp.int32],
) -> None:
    # ``ear_clip_ring`` over the whole ring, as one block: the faces come out byte-identical to the
    # round loop's. ``out_ring`` is its ``(5, n_ring)`` scratch, whose width is the ring length
    # (``points2d`` may exceed it by a repeated closing point). ``out_count`` is zeroed here and
    # ends holding the face count.
    _block, lane = wp.tid()
    if lane == 0:
        out_count[0] = wp.int32(0)
    ear_clip_ring(points2d, 0, out_ring.shape[1], mirror, lane, out_faces, out_ring, out_count, 0)


# The packed round loop (``ring_compute_ears`` and its siblings below), which clips every loop of a
# ``polyline_triangulate_from_offsets`` call longer than ``EAR_ONE_BLOCK_MAX`` together: one
# captured loop whose round runs each such loop's round of ``compute_ears`` ->
# ``select_independent`` -> ``clip_selected`` -> its loop control side by side, so the call
# waits for the most rounds any loop needs rather than for their sum. The two loops differ only in
# where a ring's parameters live: the one-ring kernels take them as launch arguments from the
# host's readback, the packed ones read each loop's from ``rounds`` (an int row per loop after the
# ``RINGS_HEADER`` slots, whose ``LOOP_CONDITION`` drives the capture) and ``grid`` (a float row
# per loop), both seeded on the device by ``seed_long_rings``. Every per-ring decision of the
# one-ring loop is taken per loop on the same values, and a loop's rounds stop where its own loop
# stops, so each loop gets the faces, in the order, that its alone call gives.
RINGS_HEADER = 2
RING_ROUND = wp.int32(0)
RING_ANY_GOOD = wp.int32(1)
RING_CHECK_THIN = wp.int32(2)
RING_LIVE = wp.int32(3)
RING_MIRROR = wp.int32(4)
RING_N_RING = wp.int32(5)
RING_DIMS = wp.int32(6)
RING_FACE_BASE = wp.int32(8)
RING_FACE_END = wp.int32(9)
RING_STATE_SIZE = 10
# The ``grid`` row: the grid's ``shift`` (two slots), then ``inv_cell``.
RING_GRID_SIZE = 3
# Row ``RING_LOOP_ROW`` of the ``(RING_SCRATCH_ROWS, n_points)`` ring scratch holds each point's
# round-loop loop (``-1`` for a point no round-loop loop owns); rows 0-4 are ``ear_clip_ring``'s.
RING_LOOP_ROW = wp.int32(5)
RING_SCRATCH_ROWS = 6
# Cells a loop's grid may take, per point and per loop: ``ear_grid_shape``'s two dimensions are
# each at most ``target = EAR_GRID_CELLS_PER_POINT * n_ring`` and multiply to at most
# ``3 * target + 1`` (their product exceeds ``target`` by at most their sum plus one), so loop
# ``r`` starting at packed point ``start`` owns the cells from ``ring_cell_base`` on and no two
# loops' cells overlap.
RING_CELLS_PER_POINT = 3 * EAR_GRID_CELLS_PER_POINT
RING_CELLS_PER_LOOP = 2


@wp.func
def ring_cell_base(start: wp.int32, ring_id: wp.int32) -> wp.int32:
    # The first cell of loop ``ring_id``'s grid in the packed round loop's shared cell table.
    return RING_CELLS_PER_POINT * start + RING_CELLS_PER_LOOP * ring_id


@wp.func
def ring_state_row(ring_id: wp.int32) -> wp.int32:
    # Loop ``ring_id``'s first slot in the packed round loop's ``rounds`` table.
    return RINGS_HEADER + ring_id * RING_STATE_SIZE


@wp.func
def host_max(a: wp.float64, b: wp.float64) -> wp.float64:
    # Python's ``max(a, b)``: ``b`` only when it is strictly greater, so a NaN first argument
    # survives where ``wp.max`` would drop it.
    return wp.where(b > a, b, a)


@wp.func
def ear_grid_shape(extent: wp.vec4, n_ring: wp.int32) -> tuple[wp.float32, wp.vec2i]:
    # ``(inv_cell, dims)`` of a ring's ear grid from its ``RING_EXTENT`` box: the device twin of
    # ``polyline._triangulate_ring``'s host sizing, operation for operation in ``float64`` (Python's
    # float), so a packed loop's grid is the one its alone call builds. No product here feeds a
    # sum, so FMA contraction cannot make the two differ, and the square root and divisions are
    # correctly rounded on both devices. A change to either sizing must change both.
    width = host_max(wp.float64(extent[0]) + wp.float64(extent[2]), wp.float64(0.0))
    height = host_max(wp.float64(extent[1]) + wp.float64(extent[3]), wp.float64(0.0))
    target_cells = EAR_GRID_CELLS_PER_POINT * n_ring
    target = wp.float64(target_cells)
    cell = host_max(wp.sqrt(width * height / target), host_max(width, height) / target)
    if not (cell > wp.float64(0.0)) or not wp.isfinite(cell):
        cell = wp.float64(1.0)
    dims = wp.vec2i(
        wp.min(wp.max(wp.int32(1), wp.int32(wp.ceil(width / cell))), target_cells),
        wp.min(wp.max(wp.int32(1), wp.int32(wp.ceil(height / cell))), target_cells),
    )
    return wp.float32(wp.float64(1.0) / cell), dims


@wp.func
def project_ring(
    polylines: wp.array[wp.vec3],
    sums: wp.array[wp.float32],
    base: wp.int32,
    start: wp.int32,
    n: wp.int32,
    lane: wp.int32,
    out_points2d: wp.array[wp.vec2],
) -> None:
    # Every point of the packed loop ``polylines[start : start + n]`` into its plane frame (the
    # ``accumulate_loop_frames`` row at ``sums[base:]``), then a block barrier. Shared by
    # ``triangulate_rings`` and ``seed_long_rings``, so a loop's 2D points are the same whichever
    # clips it.
    frame = stored_frame(sums, base)
    for k in range(lane, n, wp.block_dim()):
        out_points2d[start + k] = project_to_stored_frame(polylines[start + k], frame)
    block_barrier()


@wp.func
def ring_orientation(
    points2d: wp.array[wp.vec2], start: wp.int32, n_ring: wp.int32, lane: wp.int32
) -> tuple[wp.int32, wp.float32]:
    # ``(mirror, reflex count)`` of the projected ring at ``start``, block-reduced: mirror when it
    # turns clockwise, and the reflex count of the oriented ring, which is zero exactly when the
    # fan triangulates it. Shared by ``triangulate_rings`` and ``seed_long_rings``.
    local = wp.vec3()
    for k in range(lane, n_ring, wp.block_dim()):
        # Ring entry ``k``'s terms, the ring being ``points2d[start : start + n_ring]``: the turn
        # at vertex ``k + 1``.
        k_next = loop_point(k + 1, n_ring)
        local += corner_turn_terms(
            points2d[start + k],
            points2d[start + k_next],
            points2d[start + loop_point(k_next + 1, n_ring)],
        )
    turn = block_sum(local)
    mirror = wp.where(turn[0] < wp.float32(0.0), wp.int32(1), wp.int32(0))
    return mirror, wp.where(mirror != 0, turn[2], turn[1])


@wp.func
def write_ring_fan(
    face_base: wp.int32,
    start: wp.int32,
    n_ring: wp.int32,
    lane: wp.int32,
    out_faces: wp.array2d[wp.int32],
) -> None:
    # ``fan_triangulate``'s fan from the loop's first point, as packed indices from row
    # ``face_base``. Shared by ``triangulate_rings`` and ``seed_long_rings``.
    for k in range(lane, n_ring - 2, wp.block_dim()):
        a, b, c = fan_face(k)
        out_faces[face_base + k, 0] = start + a
        out_faces[face_base + k, 1] = start + b
        out_faces[face_base + k, 2] = start + c


@wp.kernel(enable_backward=False)
def triangulate_rings(
    polylines: wp.array[wp.vec3],
    offsets: wp.array[wp.int32],
    face_bases: wp.array[wp.int32],
    max_ring: wp.int32,
    sums: wp.array[wp.float32],
    out_points2d: wp.array[wp.vec2],
    out_faces: wp.array2d[wp.int32],
    out_ring: wp.array2d[wp.int32],
    out_count: wp.array[wp.int32],
    out_face_counts: wp.array[wp.int32],
) -> None:
    # ``polyline_triangulate`` of every packed loop ``polylines[offsets[r] : offsets[r + 1]]`` at
    # once, one block per loop (``dim=(n_loops,)`` at ``EAR_BLOCK_DIM``), each loop's
    # ``accumulate_loop_frames`` row read from ``sums``: the projection (``project_ring``), the
    # orientation and reflex count (``ring_orientation``), then the convex fan or
    # ``ear_clip_ring``, with the decisions the single-loop wrapper takes on the host taken here on
    # the same values. Each loop gets the triangles it would alone (as packed indices into
    # ``polylines``); only its reflex count and turning sum are reduced in another order, which no
    # decision reads beyond their sign and an exact zero test of whole numbers. Loop ``r``'s faces
    # go to ``out_faces[face_bases[r]:]`` (the caller reserves ``n - 2`` rows for an ``n``-point
    # loop) and ``out_count[r]`` ends holding that base plus its face count. A loop of fewer than
    # three points or more than ``max_ring`` (``seed_long_rings``' and the packed round loop's)
    # gets no faces here. ``out_points2d`` and ``out_ring`` (``(5, offsets[-1])``, or
    # ``(RING_SCRATCH_ROWS, offsets[-1])`` with a round loop) are scratch indexed like
    # ``polylines``. Unless null, the zeroed ``(n_loops + 1,)`` ``out_face_counts`` gets loop
    # ``r``'s face count in slot ``r + 1``, ready for an in-place scan into face offsets.
    ring_id, lane = wp.tid()
    start = offsets[ring_id]
    n = offsets[ring_id + 1] - start
    face_base = face_bases[ring_id]
    if lane == 0:
        out_count[ring_id] = face_base
    if n < 3 or n > max_ring:
        return
    base = ring_id * RING_SUMS_SIZE
    n_ring = n - wp.int32(sums[base + RING_CLOSING])
    project_ring(polylines, sums, base, start, n, lane, out_points2d)
    if n_ring < 3:
        return
    mirror, reflex = ring_orientation(out_points2d, start, n_ring, lane)
    n_clipped = n_ring - 2
    if reflex == wp.float32(0.0):
        write_ring_fan(face_base, start, n_ring, lane, out_faces)
        if lane == 0:
            out_count[ring_id] = face_base + n_ring - 2
    else:
        n_clipped = ear_clip_ring(
            out_points2d, start, n_ring, mirror, lane, out_faces, out_ring, out_count, ring_id
        )
    if lane == 0 and out_face_counts.shape[0] > 0:
        out_face_counts[ring_id + 1] = n_clipped


# Lanes of ``seed_long_rings``' blocks: ``EAR_BLOCK_DIM`` asks for more registers a block than the
# ``float64`` grid sizing leaves, and no decision there depends on the lane count (a sign, an exact
# zero test of whole numbers, and maxima).
LONG_RING_BLOCK_DIM = 256


@wp.kernel(enable_backward=False)
def seed_long_rings(
    polylines: wp.array[wp.vec3],
    offsets: wp.array[wp.int32],
    face_bases: wp.array[wp.int32],
    max_ring: wp.int32,
    sums: wp.array[wp.float32],
    out_points2d: wp.array[wp.vec2],
    out_faces: wp.array2d[wp.int32],
    out_count: wp.array[wp.int32],
    out_face_counts: wp.array[wp.int32],
    out_rounds: wp.array[wp.int32],
    out_grid: wp.array[wp.float32],
) -> None:
    # ``triangulate_rings``' prologue for the loops it leaves, those of more than ``max_ring``
    # points, launched after it one block per loop: each is projected and oriented as there and,
    # when convex, fanned with its face count written; any other is left to the packed round loop
    # (``ring_compute_ears``), its ring box (``block_ring_box``) sizing its grid
    # (``ear_grid_shape``) and its state and grid rows going to the zeroed ``out_rounds`` and to
    # ``out_grid``, raising the loop condition. The round loop writes its face count. A kernel of
    # its own, so the block launch's arguments and code stay those of a call with no long loop.
    ring_id, lane = wp.tid()
    start = offsets[ring_id]
    n = offsets[ring_id + 1] - start
    if n < 3 or n <= max_ring:
        return
    face_base = face_bases[ring_id]
    base = ring_id * RING_SUMS_SIZE
    n_ring = n - wp.int32(sums[base + RING_CLOSING])
    project_ring(polylines, sums, base, start, n, lane, out_points2d)
    if n_ring < 3:
        return
    mirror, reflex = ring_orientation(out_points2d, start, n_ring, lane)
    if reflex == wp.float32(0.0):
        write_ring_fan(face_base, start, n_ring, lane, out_faces)
        if lane == 0:
            out_count[ring_id] = face_base + n_ring - 2
            out_face_counts[ring_id + 1] = n_ring - 2
        return
    origin = out_points2d[start]
    above = wp.vec2()
    below = wp.vec2()
    for k in range(lane, n_ring, wp.block_dim()):
        current = out_points2d[start + k]
        above = wp.max(above, current - origin)
        below = wp.max(below, origin - current)
    extent = block_ring_box(above, below)
    if lane == 0:
        # Loop ``ring_id``'s state and grid rows for the packed round loop, raising the loop
        # condition: the zeroed ``out_rounds`` holds round 0 and no good ear yet, as
        # ``init_ear_clip`` seeds the one-ring loop. The grid's ``shift`` is the box below the first
        # point, as the host passes it to the one-ring kernels. The loop's clips append from its
        # face base through ``RING_FACE_END``, the counter beside the rest of its state.
        inv_cell, dims = ear_grid_shape(extent, n_ring)
        row = ring_state_row(ring_id)
        out_rounds[row + RING_LIVE] = wp.int32(1)
        out_rounds[row + RING_MIRROR] = mirror
        out_rounds[row + RING_N_RING] = n_ring
        out_rounds[row + RING_DIMS] = dims[0]
        out_rounds[row + RING_DIMS + 1] = dims[1]
        out_rounds[row + RING_FACE_BASE] = face_base
        out_rounds[row + RING_FACE_END] = face_base
        out_grid[RING_GRID_SIZE * ring_id] = extent[2]
        out_grid[RING_GRID_SIZE * ring_id + 1] = extent[3]
        out_grid[RING_GRID_SIZE * ring_id + 2] = inv_cell
        out_rounds[LOOP_CONDITION] = wp.int32(1)


@wp.func
def ring_grid(
    rounds: wp.array[wp.int32], grid: wp.array[wp.float32], ring_id: wp.int32
) -> tuple[wp.vec2, wp.float32, wp.vec2i]:
    # Loop ``ring_id``'s ``(shift, inv_cell, dims)``, as ``seed_long_rings`` stored them.
    g = RING_GRID_SIZE * ring_id
    row = ring_state_row(ring_id)
    return (
        wp.vec2(grid[g], grid[g + 1]),
        grid[g + 2],
        wp.vec2i(rounds[row + RING_DIMS], rounds[row + RING_DIMS + 1]),
    )


@wp.kernel
def ring_ear_grid_cells(
    points2d: wp.array[wp.vec2],
    offsets: wp.array[wp.int32],
    rounds: wp.array[wp.int32],
    grid: wp.array[wp.float32],
    n_cells: wp.int32,
    ring: wp.array2d[wp.int32],
    out_keys: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # ``ear_grid_cells`` of every round-loop loop at once, dim == the packed point count: each
    # ring point's cell key, offset by its loop's ``ring_cell_base``, and its own index, so one
    # radix sort orders every loop's points by cell as its alone sort does (a stable sort of the
    # same keys in the same index order). A point no round-loop loop owns (a shorter loop's, a
    # repeated closing point) takes the key ``n_cells``, past every cell, and ``-1`` in
    # ``ring[RING_LOOP_ROW]``, which the round kernels read for the point's loop. ``ring`` is
    # carried scratch, so it is not an ``out_`` argument.
    i = wp.int32(wp.tid())
    loop = wp.int32(-1)
    key = n_cells
    r = offset_owner(offsets, i)
    if r >= 0 and r < offsets.shape[0] - 1:
        start = offsets[r]
        row = ring_state_row(r)
        if rounds[row + RING_LIVE] != 0 and i - start < rounds[row + RING_N_RING]:
            loop = r
            shift, inv_cell, dims = ring_grid(rounds, grid, r)
            cell = ear_grid_cell(
                points2d[i], ear_grid_origin(points2d, start, shift), inv_cell, dims
            )
            key = ring_cell_base(start, r) + cell[1] * dims[0] + cell[0]
    ring[RING_LOOP_ROW, i] = loop
    out_keys[i] = key
    out_order[i] = i


@wp.kernel
def init_ring_ear_clips(
    sorted_keys: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    rounds: wp.array[wp.int32],
    ring: wp.array2d[wp.int32],
    out_starts: wp.array[wp.int32],
) -> None:
    # ``init_ear_clip`` of every round-loop loop at once, dim == the shared cell table's length
    # (``n_cells + 1``, more than the packed point count): cell ``c``'s start is the first sorted
    # position whose key reaches it, so a loop's cells are a range of the table and the cells
    # between two loops' ranges are empty; and each ring point (the first ``n_points`` threads) is
    # linked within its loop (``init_ring_slot``). ``seed_long_rings`` seeded the state rows.
    # The search, not ``init_ear_clip``'s fill from the sorted side: the bound leaves runs of
    # several thousand empty cells between loops, which that fill writes from one thread.
    c = wp.int32(wp.tid())
    out_starts[c] = binary_search_index_left(sorted_keys, c)
    if c < sorted_keys.shape[0]:
        r = ring[RING_LOOP_ROW, c]
        if r >= 0:
            start = offsets[r]
            init_ring_slot(
                ring[0], ring[1], ring[2], start, c - start, rounds[ring_state_row(r) + RING_N_RING]
            )


@wp.func
def ring_finish_loop(
    rounds: wp.array[wp.int32],
    row: wp.int32,
    r: wp.int32,
    end: wp.int32,
    out_ends: wp.array[wp.int32],
    out_face_counts: wp.array[wp.int32],
) -> None:
    # Stop round-loop loop ``r`` (state row ``row``) with its faces ending at ``end``: its face end
    # to ``out_ends[r]`` and its face count to ``out_face_counts[r + 1]`` (``triangulate_rings``'
    # outputs for every other loop). Shared by the round cap (``ring_compute_ears``) and the clip
    # that writes a loop's last face (``ring_clip_selected``).
    rounds[row + RING_LIVE] = wp.int32(0)
    out_ends[r] = end
    out_face_counts[r + 1] = end - rounds[row + RING_FACE_BASE]


@wp.kernel
def ring_compute_ears(
    points2d: wp.array[wp.vec2],
    offsets: wp.array[wp.int32],
    cell_starts: wp.array[wp.int32],
    cell_points: wp.array[wp.int32],
    grid: wp.array[wp.float32],
    ring: wp.array2d[wp.int32],
    rounds: wp.array[wp.int32],
    out_ends: wp.array[wp.int32],
    out_face_counts: wp.array[wp.int32],
) -> None:
    # ``compute_ears`` over every round-loop loop, each with its own mirror, grid and thin flag. It
    # also lowers the loop condition, which ``ring_clip_selected`` raises again while some loop is
    # live, and each live loop's first point counts its round: a loop that has run ``n_ring``
    # rounds stops here, before this round's clips, and writes its face end and count
    # (``ring_finish_loop``). ``ring`` rows and ``rounds`` are the loop's carried scratch, not
    # ``out_``.
    #
    # The rounds are latency-bound, so the loads that the one-ring kernel gets as launch arguments
    # are issued before any branch, side by side with the point's own (a point of no round-loop
    # loop reads loop 0's, unused), and only ``ring_clip_selected`` asks whether the loop is still
    # live: grading and selecting the ears of a finished loop changes nothing read again (its faces
    # are all clipped, or its round cap stops its clips).
    #
    # DECLINED (2026-11-09): carrying a grade across rounds. A triangle the containment walk found
    # empty stays empty until a neighbour is clipped (the points only retire), so a corner last
    # graded ``EAR_GOOD`` / ``EAR_THIN`` could skip the walk, ``ring_clip_selected`` resetting its
    # clipped ears' neighbours. Byte-identical, but 0.97-1.01x on wavy and noisy rings of 1 k to
    # 64 k points, 0.90x on a 4 k-point star, and 0.99-1.00x on the capped clip of bunny, dragon
    # and lucy: the rounds are not the ears' walks.
    i = wp.int32(wp.tid())
    if i == 0:
        rounds[LOOP_CONDITION] = wp.int32(0)
    r = ring[RING_LOOP_ROW, i]
    active = ring[2, i]
    if r < 0:
        return
    row = ring_state_row(r)
    start = offsets[r]
    if i == start and rounds[row + RING_LIVE] != 0:
        rounds_run = rounds[row + RING_ROUND]
        if rounds_run >= rounds[row + RING_N_RING]:
            ring_finish_loop(rounds, row, r, rounds[row + RING_FACE_END], out_ends, out_face_counts)
        else:
            rounds[row + RING_ROUND] = rounds_run + 1
    grade = EAR_NONE
    if active != 0:
        mirror = rounds[row + RING_MIRROR]
        check_thin = rounds[row + RING_CHECK_THIN]
        shift, inv_cell, dims = ring_grid(rounds, grid, r)
        grade = ear_grade_grid(
            points2d,
            ring[0],
            ring[1],
            ring[2],
            i,
            mirror,
            check_thin,
            start,
            cell_starts,
            ring_cell_base(start, r),
            cell_points,
            shift,
            inv_cell,
            dims,
        )
    ring[3, i] = grade
    if grade == EAR_GOOD:
        rounds[row + RING_ANY_GOOD] = wp.int32(1)


@wp.kernel
def ring_select_independent(
    offsets: wp.array[wp.int32], rounds: wp.array[wp.int32], ring: wp.array2d[wp.int32]
) -> None:
    # ``select_independent`` over every round-loop loop, ranking by the index within it, its
    # loads issued as in ``ring_compute_ears``.
    i = wp.int32(wp.tid())
    r = ring[RING_LOOP_ROW, i]
    loop = wp.max(r, 0)
    any_good = rounds[ring_state_row(loop) + RING_ANY_GOOD]
    start = offsets[loop]
    if r < 0:
        return
    ring[4, i] = ear_selected(ring[3], ring[0], ring[1], i, any_good, start)


@wp.kernel
def ring_clip_selected(
    rounds: wp.array[wp.int32],
    ring: wp.array2d[wp.int32],
    out_faces: wp.array2d[wp.int32],
    out_ends: wp.array[wp.int32],
    out_face_counts: wp.array[wp.int32],
) -> None:
    # ``clip_selected`` over every live round-loop loop, each appending through its own
    # ``RING_FACE_END`` counter, and the loops' control, with no launch of its own (as
    # ``clip_selected_at`` keeps the one-ring loop's): each live loop's first point advances its
    # thin flag (which no clip reads) and raises the loop condition, and the clip that writes a
    # loop's last face stops it (``ring_finish_loop``), the atomic's return naming it. A loop that
    # finishes in a round has raised the condition for one more round, which grades and selects
    # but clips nothing of it. The one round kernel that skips a finished loop: a loop stopped by
    # its round cap may still hold ears.
    i = wp.int32(wp.tid())
    r = ring[RING_LOOP_ROW, i]
    selected = ring[4, i]
    first = ring[RING_LOOP_ROW, wp.max(i - 1, 0)] != r or i == 0
    row = ring_state_row(wp.max(r, 0))
    live = rounds[row + RING_LIVE]
    if r < 0 or live == 0:
        return
    if first:
        any_good = rounds[row + RING_ANY_GOOD]
        rounds[row + RING_CHECK_THIN] = wp.where(any_good == 0, wp.int32(1), wp.int32(0))
        rounds[row + RING_ANY_GOOD] = wp.int32(0)
        rounds[LOOP_CONDITION] = wp.int32(1)
    if selected != 0:
        slot = clip_ear(ring[0], ring[1], ring[2], i, rounds, row + RING_FACE_END, out_faces)
        if slot + 1 - rounds[row + RING_FACE_BASE] == rounds[row + RING_N_RING] - 2:
            ring_finish_loop(rounds, row, r, slot + 1, out_ends, out_face_counts)


@wp.kernel
def compact_ring_faces(
    faces: wp.array2d[wp.int32],
    bases: wp.array[wp.int32],
    ends: wp.array[wp.int32],
    face_offsets: wp.array[wp.int32],
    out_faces: wp.array2d[wp.int32],
) -> None:
    # Reserved row ``i`` of ``triangulate_rings``' output, moved to its loop's packed position when
    # the loop wrote it. ``bases`` is the ``(n_loops + 1,)`` reservation scan: the owning loop is
    # the last whose base is at most ``i`` (a loop reserving no rows shares its base with the next).
    i = wp.int32(wp.tid())
    r = offset_owner(bases, i)
    if i < ends[r]:
        slot = face_offsets[r] + i - bases[r]
        out_faces[slot, 0] = faces[i, 0]
        out_faces[slot, 1] = faces[i, 1]
        out_faces[slot, 2] = faces[i, 2]


# ``polyline._faces_in_tip_order``: every corner is clipped at most once, so the clipped faces'
# tips -- their middle index, ``clip_ear``'s corner ``i`` and the fan's ``k + 1`` -- are distinct,
# and a face's rank among the flagged tips is its row in ascending tip order, fixing the row order
# the atomic face counter leaves to arrival with one scan of the tip flags.


@wp.kernel
def flag_face_tips(faces: wp.array2d[wp.int32], out_flags: wp.array[wp.int32]) -> None:
    # dim == n_faces, ``out_flags`` zeroed: a ``1`` at each face's tip, for the inclusive scan
    # that ranks the tips.
    s = wp.int32(wp.tid())
    out_flags[faces[s, 1]] = 1


@wp.kernel
def place_faces_by_tip(
    faces: wp.array2d[wp.int32], ranks: wp.array[wp.int32], out_faces: wp.array2d[wp.int32]
) -> None:
    # dim == n_faces: each face to the row its tip's inclusive rank names.
    s = wp.int32(wp.tid())
    row = ranks[faces[s, 1]] - 1
    out_faces[row, 0] = faces[s, 0]
    out_faces[row, 1] = faces[s, 1]
    out_faces[row, 2] = faces[s, 2]


@wp.kernel
def polyline_total_length(
    points: wp.array[wp.vec3],
    n_segments: wp.int32,
    stride: wp.int32,
    out_total: wp.array[wp.float32],
) -> None:
    # Arc length of an open polyline in one launch: the per-segment lengths are summed where they
    # are computed instead of being written to a buffer a separate reduction then reads back in.
    # That is a producer-consumer fusion applied to a reduction's producer
    # -- ``polyline_length`` ran a ``wp.map`` into an ``(n - 1,)`` scratch array and then
    # ``reduce.sum`` over it: two launches, two allocations and the map's own host-side resolution
    # for an answer that is one number.
    #
    # **This changes the summation order and therefore the last bits of the answer.** A lane-strided
    # fold plus a ``wp.tile_sum`` tree is not the left-to-right sum ``reduce.sum`` happens to
    # perform below ``TILE_1D`` elements, so the result no longer matches a sequential ``float32``
    # accumulation exactly. That is a deliberate trade, and it is why
    # ``tests/test_polyline.py::test_polyline_length_matches_meshlib`` compares with a tolerance
    # rather than with ``==``; a tree sum is in fact the *more* accurate of the two, since it
    # halves the depth over which rounding accumulates.
    #
    # Launched ``wp.launch_tiled(dim=kernel_reduce.blocks_1d(n_segments), block_dim=TILE_1D)``:
    # one block per ``ITEMS_PER_BLOCK_1D`` segments, lanes striding that block's own chunk by
    # ``wp.block_dim()`` (which is what keeps the single-lane CPU device correct), a
    # ``wp.tile_sum`` fold and one row per block that the last block adds in a fixed order
    # (``store_block_total``), so the length repeats bit for bit on CUDA.
    #
    # ``n_segments`` rather than ``points.shape[0] - 1``, because the closing segment of a *closed*
    # polyline is expressed by wrapping the index here rather than by handing this kernel a copy of
    # the buffer with its first point appended. That copy was an allocation and a full-buffer
    # ``wp.copy`` for one extra segment, and it dominated the closed form once the reduction itself
    # was fused.
    i, lane = wp.tid()
    offset, remaining = block_chunk_1d(n_segments, i)
    if remaining <= 0:
        return
    n_points = points.shape[0]
    total = wp.float32(0.0)
    for k in range(lane, remaining, wp.block_dim()):
        start = offset + k
        total += segment_length(points[start], points[loop_point(start + 1, n_points)])
    store_block_total(i, lane, total, out_total, 0, stride, last_ticket)


@wp.kernel
def packed_closed_loop_lengths(
    vertices: wp.array[wp.vec3],
    loops: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    out_lengths: wp.array[wp.float32],
) -> None:
    # ``polyline_total_length``'s closed form for many vertex-index loops at once, one block per
    # loop: the same lane stride over the same segments in the same order and the same
    # ``wp.tile_sum`` fold, so a loop of at most ``ITEMS_PER_BLOCK_1D`` segments -- one block there
    # too, committed onto a zero -- gets the bit-identical length on either device. The two
    # differ only in where a segment's points come from: gathered through the loop's indices
    # here, a dense buffer there. Launched ``wp.launch_tiled(dim=n_loops, block_dim=TILE_1D)``.
    loop, lane = wp.tid()
    base = offsets[loop]
    n = offsets[loop + 1] - base
    total = wp.float32(0.0)
    for k in range(lane, n, wp.block_dim()):
        total += segment_length(
            vertices[loops[base + k]], vertices[loops[base + loop_point(k + 1, n)]]
        )
    length = block_sum(total)
    if lane == 0:
        out_lengths[loop] = length


@wp.kernel
def endpoints_coincide(polyline: wp.array[wp.vec3], out_flag: wp.array[wp.int32]) -> None:
    # Whether a polyline's first and last points coincide, as one thread and one flag.
    #
    # ``polyline.is_closed`` asked this through ``array.allclose`` over two one-element slices,
    # which is a ``wp.map`` into a mask plus a whole reduction over it plus the readback -- more
    # expensive than cloning the entire buffer it is asked about, to compare six floats. The
    # readback stays (the answer decides a host-side branch, and the shape of what
    # ``polyline_close`` returns); everything around it does not.
    #
    # The same ``rtol``/``atol`` predicate ``array.allclose`` applies -- ``ring_closing_flag``, the
    # one every kernel deciding the closure on the device evaluates -- so none of them can disagree
    # about what "coincide" means.
    out_flag[0] = ring_closing_flag(polyline[0], polyline[polyline.shape[0] - 1])


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (TILE_1D, EAR_BLOCK_DIM, RDP_BLOCK_DIM))
    declare_block_dims(ear_clip_tail, (EAR_TAIL_BLOCK_DIM,))


_declare_block_dims()

# -- ear clipping of polygons with holes (Manifold's ``EarClip``, ``polygon.cpp``) -----------------
#
# A port of the Manifold library's triangulator (Apache-2.0, https://github.com/elalish/manifold,
# v4.0.0; Copyright 2021 The Manifold Authors): David Eberly's ear clipping, holes keyholed to
# their outer polygon first, the valid ear with the shortest open side clipped next (a folded one
# before any), every geometric test within an epsilon. ``ordito.boolean`` triangulates its cut
# faces with it. What differs from the C++: the ``std::multiset`` of ears is an indexed binary heap
# on the same ``(cost, insertion)`` key, the 2-d tree (and its rebuild once half a large one's
# vertices are clipped, which changes no answer) the polygon's vertices sorted by x, searched for
# the box's slab, and the recursion an explicit stack -- the same choices in the same order. A
# scan of every vertex for the least ear and for each ear's intruders made a clip linear in the
# polygon (2026-11-21: an 8 000-point wavy ring 0.5 s, 0.18 s after). A hashed 2-d grid of the
# vertices did not serve: a ring fills a box's cells along a line, and walking the empty ones cost
# what the scan did.
# Built in ``float64``; Manifold's ``CCW`` and friends compare near-zero areas against epsilon,
# so the arithmetic must not fuse (the callers' modules build unfused, and so does this one's
# functions where those modules inline them).


@wp.func
def ccw(p0: wp.vec2d, p1: wp.vec2d, p2: wp.vec2d, tol: wp.float64) -> wp.int32:
    # ``CCW``: the turn p0 -> p1 -> p2, zero within ``tol``.
    v1 = p1 - p0
    v2 = p2 - p0
    area = v1[0] * v2[1] - v1[1] * v2[0]
    base2 = wp.max(wp.dot(v1, v1), wp.dot(v2, v2))
    if area * area * wp.float64(4.0) <= base2 * tol * tol:
        return wp.int32(0)
    return wp.where(area > wp.float64(0.0), wp.int32(1), wp.int32(-1))


@wp.struct
class EarClipState:
    """One face's ear clipper: its circular list and the work lists, cut at the face's offset."""

    pos: wp.array[wp.vec2d]
    right_dir: wp.array[wp.vec2d]
    left: wp.array[wp.int32]
    right: wp.array[wp.int32]
    idx: wp.array[wp.int32]
    cost: wp.array[wp.float64]
    seq: wp.array[wp.int32]
    visit: wp.array[wp.int32]
    collider: wp.array[wp.int32]
    stack: wp.array[wp.int32]
    starts: wp.array[wp.int32]
    holes: wp.array[wp.int32]
    hole_box: wp.array[wp.vec4d]
    outers: wp.array[wp.int32]
    simples: wp.array[wp.int32]
    tris: wp.array[wp.vec3i]
    heap: wp.array[wp.int32]
    heap_pos: wp.array[wp.int32]
    by_x: wp.array[wp.int32]


@wp.func
def ec_link(ec: EarClipState, left: wp.int32, right: wp.int32):
    ec.right[left] = right
    ec.left[right] = left
    # The edge's unit direction, zero for a zero-length edge.
    edge = ec.pos[right] - ec.pos[left]
    unit = edge / wp.length(edge)
    ec.right_dir[left] = wp.where(wp.isfinite(unit[0]), unit, wp.vec2d())


@wp.func
def ec_clipped(ec: EarClipState, v: wp.int32) -> wp.bool:
    return ec.left[ec.right[v]] != v


@wp.func
def ec_is_short(ec: EarClipState, v: wp.int32, eps: wp.float64) -> wp.bool:
    edge = ec.pos[ec.right[v]] - ec.pos[v]
    return wp.dot(edge, edge) * wp.float64(4.0) < eps * eps


@wp.func
def ec_step(ec: EarClipState, v: wp.int32, to_left: wp.bool) -> wp.int32:
    return wp.where(to_left, ec.left[v], ec.right[v])


@wp.func
def ec_inside_edge(
    ec: EarClipState,
    this: wp.int32,
    tail: wp.int32,
    eps: wp.float64,
    to_left: wp.bool,
    limit: wp.int32,
) -> wp.bool:
    # ``Vert::InsideEdge``: whether ``this`` is on the inside of edge tail -> tail.right, walking
    # past edges shorter than epsilon until the answer is clear.
    p2 = eps * eps
    next_l = ec.right[ec.left[this]]
    next_r = ec.right[tail]
    center = tail
    last = center
    stop = wp.where(to_left, ec.right[this], ec.left[this])
    steps = wp.int32(0)
    while next_l != next_r and tail != next_r and next_l != stop and steps < limit:
        steps += 1
        edge_l = ec.pos[next_l] - ec.pos[center]
        l2 = wp.dot(edge_l, edge_l)
        if l2 <= p2:
            next_l = ec_step(ec, next_l, to_left)
            continue
        edge_r = ec.pos[next_r] - ec.pos[center]
        r2 = wp.dot(edge_r, edge_r)
        if r2 <= p2:
            next_r = ec.right[next_r]
            continue
        vec_lr = ec.pos[next_r] - ec.pos[next_l]
        lr2 = wp.dot(vec_lr, vec_lr)
        if lr2 <= p2:
            last = center
            center = next_l
            next_l = ec_step(ec, next_l, to_left)
            if next_l == next_r:
                break
            next_r = ec.right[next_r]
            continue
        convexity = ccw(ec.pos[next_l], ec.pos[center], ec.pos[next_r], eps)
        if center != last:
            convexity += ccw(ec.pos[last], ec.pos[center], ec.pos[next_l], eps) + ccw(
                ec.pos[next_r], ec.pos[center], ec.pos[last], eps
            )
        if convexity != 0:
            return convexity > 0
        if l2 < r2:
            center = next_l
            next_l = ec_step(ec, next_l, to_left)
        else:
            center = next_r
            next_r = ec.right[next_r]
        last = center
    return True


@wp.func
def ec_is_reflex(ec: EarClipState, v: wp.int32, eps: wp.float64, limit: wp.int32) -> wp.bool:
    left = ec.left[v]
    return not ec_inside_edge(ec, left, ec.right[left], eps, True, limit)


@wp.func
def ec_clip_ear(ec: EarClipState, ear: wp.int32, tri_base: wp.int32, n_tris: wp.int32) -> wp.int32:
    # ``ClipEar``: unlink the ear and emit its triangle unless two corners are copies of one
    # vertex (a keyhole's duplicates). Returns the new triangle count.
    left = ec.left[ear]
    right = ec.right[ear]
    ec_link(ec, left, right)
    a = ec.idx[left]
    b = ec.idx[ear]
    c = ec.idx[right]
    if a != b and b != c and c != a:
        ec.tris[tri_base + n_tris] = wp.vec3i(a, b, c)
        return n_tris + 1
    return n_tris


@wp.func
def ec_clip_if_degenerate(
    ec: EarClipState,
    ear: wp.int32,
    eps: wp.float64,
    base: wp.int32,
    cap: wp.int32,
    n_tris: wp.int32,
) -> wp.int32:
    # ``ClipIfDegenerate`` with its recursion on an explicit stack: the left neighbour's whole
    # cascade before the right's, as the recursion runs them.
    top = wp.int32(1)
    ec.stack[base] = ear
    count = n_tris
    while top > 0:
        top -= 1
        e = ec.stack[base + top]
        if ec_clipped(ec, e):
            continue
        left = ec.left[e]
        right = ec.right[e]
        if left == right:
            continue
        pl = ec.pos[left]
        pe = ec.pos[e]
        pr = ec.pos[right]
        if ec_is_short(ec, e, eps) or (
            ccw(pl, pe, pr, eps) == 0 and wp.dot(pl - pe, pr - pe) > wp.float64(0.0)
        ):
            count = ec_clip_ear(ec, e, base, count)
            if top + 2 <= cap:
                ec.stack[base + top] = right
                ec.stack[base + top + 1] = left
                top += 2
    return count


@wp.func
def ec_loop(
    ec: EarClipState, first: wp.int32, out: wp.array[wp.int32], base: wp.int32, limit: wp.int32
) -> wp.vec3i:
    # ``EarClip::Loop`` as a list: the un-clipped vertices it visits from ``first`` into
    # ``out[base:]``, as (count, whether it ran into a two-vertex remnant, the vertex it ended on).
    # The visitors never relink the list, so listing first is the same walk.
    v = first
    start = first
    count = wp.int32(0)
    ended = wp.int32(0)
    steps = wp.int32(0)
    while steps < limit:
        steps += 1
        if ec_clipped(ec, v):
            start = ec.left[ec.right[v]]
            if not ec_clipped(ec, start):
                v = start
                if ec.right[v] == ec.left[v]:
                    ended = wp.int32(1)
                    break
                out[base + count] = v
                count += 1
        else:
            if ec.right[v] == ec.left[v]:
                ended = wp.int32(1)
                break
            out[base + count] = v
            count += 1
        v = ec.right[v]
        if v == start:
            break
    return wp.vec3i(count, ended, v)


@wp.func
def ec_interp_y2x(
    ec: EarClipState, v: wp.int32, start: wp.vec2d, on_top: wp.int32, eps: wp.float64
) -> tuple[wp.float64, wp.bool]:
    # ``Vert::InterpY2X``: where edge v -> v.right crosses ``start.y`` going up, if it does.
    p = ec.pos[v]
    r = ec.pos[ec.right[v]]
    if wp.abs(p[1] - start[1]) <= eps:
        if r[1] <= start[1] + eps or on_top == 1:
            return wp.float64(0.0), False
        return p[0], True
    if p[1] < start[1] - eps:
        if r[1] > start[1] + eps:
            return p[0] + (start[1] - p[1]) * (r[0] - p[0]) / (r[1] - p[1]), True
        if r[1] < start[1] - eps or on_top == -1:
            return wp.float64(0.0), False
        return r[0], True
    return wp.float64(0.0), False


@wp.func
def ec_signed_dist(
    ec: EarClipState, this: wp.int32, v: wp.int32, unit: wp.vec2d, eps: wp.float64
) -> wp.float64:
    origin = ec.pos[this]
    d = cross2(unit, ec.pos[v] - origin)
    if wp.abs(d) < eps:
        d_right = cross2(unit, ec.pos[ec.right[v]] - origin)
        if wp.abs(d_right) > eps:
            return d_right
        d_left = cross2(unit, ec.pos[ec.left[v]] - origin)
        if wp.abs(d_left) > eps:
            return d_left
    return d


@wp.func
def ec_intrusion(
    ec: EarClipState,
    v: wp.int32,
    test: wp.int32,
    box_lo: wp.vec2d,
    box_hi: wp.vec2d,
    open_side: wp.vec2d,
    eps: wp.float64,
    total: wp.float64,
) -> wp.float64:
    # One vertex's part of ``Vert::EarCost``: ``total`` raised to its intrusion into the ear if it
    # lies in the ear's box, is not one of the ear's corners and intrudes (its cost at least
    # ``-eps``). A maximum, so the order the vertices come in (and a vertex coming twice) decides
    # nothing.
    p = ec.pos[test]
    if p[0] < box_lo[0] or p[1] < box_lo[1] or p[0] > box_hi[0] or p[1] > box_hi[1]:
        return total
    left = ec.left[v]
    tid = ec.idx[test]
    if (
        ec_clipped(ec, test)
        or tid == ec.idx[v]
        or tid == ec.idx[left]
        or tid == ec.idx[ec.right[v]]
    ):
        return total
    cost = wp.min(
        ec_signed_dist(ec, v, test, ec.right_dir[v], eps),
        ec_signed_dist(ec, v, test, ec.right_dir[left], eps),
    )
    cost = wp.min(cost, cross2(open_side, p - ec.pos[ec.right[v]]))
    if cost >= wp.float64(0.0) - eps and cost > total:
        return cost
    return total


# The intruder query over a kd-tree, for a polygon of ``EC_TREE_FROM`` vertices or more (a plane
# cut's cap), where an ear's slab of x can hold hundreds of live vertices. Only an intruder
# (``ec_intrusion``'s term at least ``-eps``) moves an ear's cost, and a vertex certainly beyond the
# ear's open side (its term there below ``-eps`` whatever the rounding) is none, so the walk skips a
# node whose box is outside the ear's box, holds no live vertex, or lies wholly beyond the side, and
# evaluates every other vertex through ``ec_intrusion``: the cost is the slab scan's bit for bit.
# Nodes are the polygon's vertices ordered by median splits on the wider axis (node ``[lo, hi)``
# at ``mid = (lo + hi) // 2``, its halves ``[lo, mid)`` and ``[mid + 1, hi)``), in ``by_x``; while
# ``ec_triangulate_poly`` runs, the keyhole stage's rows are free and hold each node's box
# (``hole_box``) and live count (``outers``), each vertex's node (``stack``) and the walk's stack
# (``holes``).
EC_TREE_FROM = wp.int32(256)
# The open-side margin against rounding, relative to the coordinates' magnitude.
EC_TREE_MARGIN = wp.float64(1e-12)
# A node of at most this many vertices is a leaf, its vertices scanned in turn.
EC_TREE_LEAF = wp.int32(8)
# An ear whose slab holds at most this many vertices scans it instead of walking the tree.
EC_TREE_SLAB = wp.int32(128)


@wp.func
def ec_tree_key(ec: EarClipState, base: wp.int32, k: wp.int32, axis: wp.int32) -> wp.float64:
    return ec.pos[ec.starts[base + k]][axis]


@wp.func
def ec_tree_build(ec: EarClipState, base: wp.int32, n: wp.int32) -> wp.bool:
    # The polygon's vertices (``ec.collider[base:]``) as a kd-tree in ``ec.starts[base:]``, or
    # ``False`` (nothing built) when a position is not finite.
    for c in range(n):
        u = ec.collider[base + c]
        q = ec.pos[u]
        if not (wp.isfinite(q[0]) and wp.isfinite(q[1])):
            return False
        ec.starts[base + c] = u
    ec.holes[base] = 0
    ec.holes[base + 1] = n
    top = wp.int32(2)
    while top > 0:
        top -= 2
        lo = ec.holes[base + top]
        hi = ec.holes[base + top + 1]
        if lo >= hi:
            continue
        first = ec.pos[ec.starts[base + lo]]
        box_lo = first
        box_hi = first
        for k in range(lo + 1, hi):
            q = ec.pos[ec.starts[base + k]]
            box_lo = wp.min(box_lo, q)
            box_hi = wp.max(box_hi, q)
        mid = (lo + hi) // 2
        ec.hole_box[base + mid] = wp.vec4d(box_lo[0], box_lo[1], box_hi[0], box_hi[1])
        ec.outers[base + mid] = hi - lo
        if hi - lo <= EC_TREE_LEAF:
            continue
        axis = wp.where(box_hi[0] - box_lo[0] >= box_hi[1] - box_lo[1], 0, 1)
        # Quickselect: the median along ``axis`` at ``mid``, smaller keys before it.
        left = lo
        right = hi - 1
        while left < right:
            pivot = ec_tree_key(ec, base, (left + right) // 2, axis)
            i = left
            j = right
            while i <= j:
                while ec_tree_key(ec, base, i, axis) < pivot:
                    i += 1
                while ec_tree_key(ec, base, j, axis) > pivot:
                    j -= 1
                if i <= j:
                    swap = ec.starts[base + i]
                    ec.starts[base + i] = ec.starts[base + j]
                    ec.starts[base + j] = swap
                    i += 1
                    j -= 1
            if mid <= j:
                right = j
            elif mid >= i:
                left = i
            else:
                break
        ec.holes[base + top] = lo
        ec.holes[base + top + 1] = mid
        ec.holes[base + top + 2] = mid + 1
        ec.holes[base + top + 3] = hi
        top += 4
    for c in range(n):
        ec.stack[ec.starts[base + c]] = c
    return True


@wp.func
def ec_tree_clip(ec: EarClipState, base: wp.int32, n: wp.int32, v: wp.int32):
    # Vertex ``v`` clipped: one live vertex fewer in each node from the root to its own.
    position = ec.stack[v]
    lo = wp.int32(0)
    hi = n
    while lo < hi:
        mid = (lo + hi) // 2
        ec.outers[base + mid] -= 1
        if position == mid or hi - lo <= EC_TREE_LEAF:
            break
        if position < mid:
            hi = mid
        else:
            lo = mid + 1


@wp.func
def ec_tree_beyond(q: wp.vec2d, open_side: wp.vec2d, right: wp.vec2d, eps: wp.float64) -> wp.bool:
    # Whether ``q`` is certainly beyond the ear's open side: its ``ec_intrusion`` term there
    # (``cross2(open_side, q - right)``) below ``-eps`` by more than either rounding.
    margin = EC_TREE_MARGIN * (wp.abs(q[0]) + wp.abs(q[1]) + wp.abs(right[0]) + wp.abs(right[1]))
    return cross2(open_side, q - right) < wp.float64(0.0) - eps - margin


@wp.func
def ec_tree_push(
    ec: EarClipState, base: wp.int32, top: wp.int32, lo: wp.int32, hi: wp.int32
) -> wp.int32:
    ec.holes[base + top] = lo
    ec.holes[base + top + 1] = hi
    return top + 2


@wp.func
def ec_tree_ear_cost(
    ec: EarClipState,
    v: wp.int32,
    base: wp.int32,
    n: wp.int32,
    box_lo: wp.vec2d,
    box_hi: wp.vec2d,
    open_side: wp.vec2d,
    eps: wp.float64,
    start: wp.float64,
) -> wp.float64:
    # ``ec_ear_cost``'s slab scan as a pruned walk of the tree (``EC_TREE_FROM``).
    total = start
    right = ec.pos[ec.right[v]]
    top = ec_tree_push(ec, base, wp.int32(0), wp.int32(0), n)
    while top > 0:
        top -= 2
        lo = ec.holes[base + top]
        hi = ec.holes[base + top + 1]
        if lo >= hi:
            continue
        mid = (lo + hi) // 2
        if ec.outers[base + mid] == 0:
            continue
        box = ec.hole_box[base + mid]
        if box[2] < box_lo[0] or box[0] > box_hi[0] or box[3] < box_lo[1] or box[1] > box_hi[1]:
            continue
        # Skip a node whose whole box is certainly beyond the open side (the term is linear).
        if (
            ec_tree_beyond(wp.vec2d(box[0], box[1]), open_side, right, eps)
            and ec_tree_beyond(wp.vec2d(box[2], box[1]), open_side, right, eps)
            and ec_tree_beyond(wp.vec2d(box[0], box[3]), open_side, right, eps)
            and ec_tree_beyond(wp.vec2d(box[2], box[3]), open_side, right, eps)
        ):
            continue
        # A leaf's vertices, or an inner node's own (its median).
        first = mid
        last = mid + 1
        leaf = hi - lo <= EC_TREE_LEAF
        if leaf:
            first = lo
            last = hi
        for k in range(first, last):
            total = ec_intrusion(ec, v, ec.starts[base + k], box_lo, box_hi, open_side, eps, total)
        if leaf:
            continue
        top = ec_tree_push(ec, base, top, lo, mid)
        top = ec_tree_push(ec, base, top, mid + 1, hi)
    return total


@wp.func
def ec_ear_cost(
    ec: EarClipState,
    v: wp.int32,
    eps: wp.float64,
    scale: wp.float64,
    collider_base: wp.int32,
    n_collider: wp.int32,
    tree: wp.bool,
) -> wp.float64:
    # ``Vert::EarCost``: a folded ear by its sharpness, first; any other by its open side's length,
    # shortest first (``scale`` is the polygons' bounding-box diagonal), raised to the worst
    # intrusion of a vertex in the ear's box. The box's vertices are those of the slab of x it
    # spans in the polygon's vertices sorted by x (``ec_sort_by_x``).
    left = ec.left[v]
    right = ec.right[v]
    open_side = ec.pos[left] - ec.pos[right]
    center = wp.float64(0.5) * (ec.pos[left] + ec.pos[right])
    open_length = wp.length(open_side)
    radius = open_length / wp.float64(2.0)
    open_side = open_side / wp.length(open_side)
    if ccw(ec.pos[v], ec.pos[left], ec.pos[right], eps) == 0:
        return wp.dot(ec.right_dir[left], ec.right_dir[v]) - wp.float64(1.0) - eps
    total = wp.float64(-1.0) - eps - scale / (scale + open_length)
    box_lo = wp.vec2d(center[0] - radius, center[1] - radius)
    box_hi = wp.vec2d(center[0] + radius, center[1] + radius)
    box_lo = wp.min(box_lo, ec.pos[v]) - wp.vec2d(eps, eps)
    box_hi = wp.max(box_hi, ec.pos[v]) + wp.vec2d(eps, eps)
    # The first vertex at or past the slab's left side; a NaN bound finds none, as the box test
    # would reject every vertex.
    lo = wp.int32(0)
    hi = n_collider
    while lo < hi:
        mid = (lo + hi) // 2
        if ec.pos[ec.by_x[collider_base + mid]][0] < box_lo[0]:
            lo = mid + 1
        else:
            hi = mid
    if tree:
        # A wide slab takes the tree; a narrow one is scanned, as cheap as the walk's descent.
        # One probe tells them apart: the slab is wider than ``EC_TREE_SLAB`` when the vertex that
        # many places on is still inside it.
        probe = lo + EC_TREE_SLAB
        if probe < n_collider:
            if ec.pos[ec.by_x[collider_base + probe]][0] <= box_hi[0]:
                return ec_tree_ear_cost(
                    ec, v, collider_base, n_collider, box_lo, box_hi, open_side, eps, total
                )
    k = lo
    while k < n_collider:
        test = ec.by_x[collider_base + k]
        if ec.pos[test][0] > box_hi[0]:
            break
        total = ec_intrusion(ec, v, test, box_lo, box_hi, open_side, eps, total)
        k += 1
    return total


@wp.func
def ec_sort_by_x(ec: EarClipState, base: wp.int32, n: wp.int32):
    # The polygon's vertices (``ec.collider[base:]``) into ``ec.by_x[base:]`` in increasing x, by
    # an in-place heapsort; ties fall anywhere, the queries reading a slab whole.
    for c in range(n):
        ec.by_x[base + c] = ec.collider[base + c]
    end = n
    k = n // 2
    while end > 1:
        if k > 0:
            k -= 1
        else:
            end -= 1
            top = ec.by_x[base]
            ec.by_x[base] = ec.by_x[base + end]
            ec.by_x[base + end] = top
        parent = k
        item = ec.by_x[base + parent]
        x = ec.pos[item][0]
        while True:
            child = 2 * parent + 1
            if child >= end:
                break
            if (
                child + 1 < end
                and ec.pos[ec.by_x[base + child + 1]][0] > ec.pos[ec.by_x[base + child]][0]
            ):
                child += 1
            below = ec.by_x[base + child]
            if not (ec.pos[below][0] > x):
                break
            ec.by_x[base + parent] = below
            parent = child
        ec.by_x[base + parent] = item


@wp.func
def ec_process_ear(
    ec: EarClipState,
    v: wp.int32,
    eps: wp.float64,
    scale: wp.float64,
    collider_base: wp.int32,
    n_collider: wp.int32,
    tree: wp.bool,
    next_seq: wp.int32,
) -> wp.int32:
    # ``ProcessEar``: requeue v at its new cost, or drop it while it is reflex. Queue order is
    # (cost, insertion), the ``std::multiset``'s. Returns the next insertion number.
    ec.seq[v] = -1
    if ec_is_short(ec, v, eps):
        ec.cost[v] = wp.float64(-1.0e308) * wp.float64(10.0)
        ec.seq[v] = next_seq
        return next_seq + 1
    if ccw(ec.pos[ec.left[v]], ec.pos[v], ec.pos[ec.right[v]], wp.float64(2.0) * eps) >= 0:
        ec.cost[v] = ec_ear_cost(ec, v, eps, scale, collider_base, n_collider, tree)
        ec.seq[v] = next_seq
        return next_seq + 1
    ec.cost[v] = wp.float64(1.0)
    return next_seq


@wp.func
def ec_heap_before(ec: EarClipState, a: wp.int32, b: wp.int32) -> wp.bool:
    # The ear queue's order: the cheaper ear first, the earlier insertion on a tie.
    return ec.cost[a] < ec.cost[b] or (ec.cost[a] == ec.cost[b] and ec.seq[a] < ec.seq[b])


@wp.func
def ec_heap_sift(ec: EarClipState, base: wp.int32, k: wp.int32, size: wp.int32):
    # Move heap entry ``k`` up while it comes before its parent, else down while a child comes
    # before it; each ear's place is kept in ``heap_pos`` for the updates.
    v = ec.heap[base + k]
    while k > 0:
        parent = (k - 1) // 2
        above = ec.heap[base + parent]
        if not ec_heap_before(ec, v, above):
            break
        ec.heap[base + k] = above
        ec.heap_pos[above] = k
        k = parent
    while True:
        child = 2 * k + 1
        if child >= size:
            break
        if child + 1 < size and ec_heap_before(
            ec, ec.heap[base + child + 1], ec.heap[base + child]
        ):
            child += 1
        below = ec.heap[base + child]
        if not ec_heap_before(ec, below, v):
            break
        ec.heap[base + k] = below
        ec.heap_pos[below] = k
        k = child
    ec.heap[base + k] = v
    ec.heap_pos[v] = k


@wp.func
def ec_heap_fix(ec: EarClipState, base: wp.int32, v: wp.int32, size: wp.int32) -> wp.int32:
    # Bring ear ``v``'s place in the queue in line with its key: queued (``seq >= 0``) at its
    # (cost, insertion), out of the heap otherwise. Returns the heap's new size.
    k = ec.heap_pos[v]
    if ec.seq[v] >= 0:
        if k < 0:
            ec.heap[base + size] = v
            ec_heap_sift(ec, base, size, size + 1)
            return size + 1
        ec_heap_sift(ec, base, k, size)
        return size
    if k < 0:
        return size
    ec.heap_pos[v] = -1
    last = size - 1
    if k < last:
        ec.heap[base + k] = ec.heap[base + last]
        ec_heap_sift(ec, base, k, last)
    return last


@wp.func
def ec_find_closer_bridge(
    ec: EarClipState,
    start: wp.int32,
    edge: wp.int32,
    eps: wp.float64,
    base: wp.int32,
    n_outers: wp.int32,
    limit: wp.int32,
) -> wp.int32:
    # ``FindCloserBridge``: the reflex vertex inside the triangle between the hole's start, the
    # first guess and the horizontal line, if any, closest in angle.
    s = ec.pos[start]
    e = ec.pos[edge]
    er = ec.pos[ec.right[edge]]
    connector = ec.right[edge]
    if e[0] < s[0]:
        connector = ec.right[edge]
    elif er[0] < s[0]:
        connector = edge
    elif er[1] - s[1] > s[1] - e[1]:
        connector = edge
    if wp.abs(ec.pos[connector][1] - s[1]) <= eps:
        return connector
    above = wp.where(ec.pos[connector][1] > s[1], wp.float64(1.0), wp.float64(-1.0))
    for o in range(n_outers):
        walk = ec_loop(ec, ec.outers[base + o], ec.visit, base, limit)
        for i in range(walk[0]):
            vert = ec.visit[base + i]
            p = ec.pos[vert]
            c = ec.pos[connector]
            inside = above * wp.float64(ccw(s, p, c, eps))
            if (
                p[0] > s[0] - eps
                and p[1] * above > s[1] * above - eps
                and (
                    inside > wp.float64(0.0)
                    or (inside == wp.float64(0.0) and p[0] < c[0] and p[1] * above < c[1] * above)
                )
                and ec_inside_edge(ec, vert, edge, eps, True, limit)
                and ec_is_reflex(ec, vert, eps, limit)
            ):
                connector = vert
    return connector


@wp.func
def ec_copy_vert(ec: EarClipState, src: wp.int32, dst: wp.int32):
    ec.pos[dst] = ec.pos[src]
    ec.right_dir[dst] = ec.right_dir[src]
    ec.left[dst] = ec.left[src]
    ec.right[dst] = ec.right[src]
    ec.idx[dst] = ec.idx[src]
    ec.cost[dst] = ec.cost[src]
    ec.seq[dst] = ec.seq[src]


@wp.func
def ec_triangulate_poly(
    ec: EarClipState,
    start: wp.int32,
    eps: wp.float64,
    scale: wp.float64,
    base: wp.int32,
    limit: wp.int32,
    n_tris: wp.int32,
) -> wp.int32:
    # ``TriangulatePoly``: clip the cheapest ear until the polygon is spent; an empty queue (a
    # geometrically invalid polygon) clips the backup vertex, so the result stays manifold. The
    # queue is a heap; a NaN cost, which the ``std::multiset`` orders by where it sits, sends the
    # rest of the polygon to a scan in insertion order, as the port before the heap ran it.
    collect = ec_loop(ec, start, ec.collider, base, limit)
    n_collider = collect[0]
    if n_collider == 0:
        return n_tris
    for c in range(n_collider):
        u = ec.collider[base + c]
        ec.seq[u] = -1
        ec.heap_pos[u] = -1
    ec_sort_by_x(ec, base, n_collider)
    tree = wp.bool(False)
    if n_collider >= EC_TREE_FROM:
        tree = ec_tree_build(ec, base, n_collider)
    num_tri = wp.int32(-2)
    next_seq = wp.int32(0)
    size = wp.int32(0)
    unordered = wp.bool(False)
    walk = ec_loop(ec, start, ec.visit, base, limit)
    for i in range(walk[0]):
        u = ec.visit[base + i]
        next_seq = ec_process_ear(ec, u, eps, scale, base, n_collider, tree, next_seq)
        unordered = unordered or (ec.seq[u] >= 0 and wp.isnan(ec.cost[u]))
        size = ec_heap_fix(ec, base, u, size)
        num_tri += 1
    if walk[1] != 0:
        return n_tris
    v = walk[2]
    count = n_tris
    while num_tri > 0:
        best = wp.int32(-1)
        if unordered:
            best_cost = wp.float64(0.0)
            best_seq = wp.int32(0)
            for c in range(n_collider):
                u = ec.collider[base + c]
                if ec.seq[u] >= 0:
                    if (
                        best < 0
                        or ec.cost[u] < best_cost
                        or (ec.cost[u] == best_cost and ec.seq[u] < best_seq)
                    ):
                        best = u
                        best_cost = ec.cost[u]
                        best_seq = ec.seq[u]
        elif size > 0:
            best = ec.heap[base]
        if best >= 0:
            v = best
            ec.seq[v] = -1
            if not unordered:
                size = ec_heap_fix(ec, base, v, size)
        count = ec_clip_ear(ec, v, base, count)
        if tree:
            ec_tree_clip(ec, base, n_collider, v)
        num_tri -= 1
        for side in range(2):
            u = ec.left[v]
            if side == 1:
                u = ec.right[v]
            next_seq = ec_process_ear(ec, u, eps, scale, base, n_collider, tree, next_seq)
            unordered = unordered or (ec.seq[u] >= 0 and wp.isnan(ec.cost[u]))
            if not unordered:
                size = ec_heap_fix(ec, base, u, size)
        v = ec.right[v]
    return count


@wp.func
def ear_clip(
    ec: EarClipState,
    base: wp.int32,
    cap: wp.int32,
    n_verts: wp.int32,
    n_loops: wp.int32,
    eps: wp.float64,
) -> wp.int32:
    # ``EarClip``'s constructor and ``Triangulate`` over the polygon ``assemble_loops`` laid out at
    # ``base``: ``n_verts`` vertices in loop order, loop ``l`` starting at ``ec.starts[base + l]``.
    # Returns the triangle count, the triangles in ``ec.tris[base:]``.
    limit = 4 * cap + 16
    # The polygons' bounding-box diagonal, which scales the ear costs (``bBox_``).
    bbox_lo = ec.pos[base]
    bbox_hi = bbox_lo
    for i in range(1, n_verts):
        bbox_lo = wp.min(bbox_lo, ec.pos[base + i])
        bbox_hi = wp.max(bbox_hi, ec.pos[base + i])
    scale = wp.length(bbox_hi - bbox_lo)
    n_tris = wp.int32(0)
    for i in range(n_verts):
        n_tris = ec_clip_if_degenerate(ec, base + i, eps, base, cap, n_tris)
    n_holes = wp.int32(0)
    n_outers = wp.int32(0)
    n_simples = wp.int32(0)
    for loop in range(n_loops):
        first = ec.starts[base + loop]
        # ``FindStart``.
        origin = ec.pos[first]
        start = first
        max_x = wp.float64(-1.0e308) * wp.float64(10.0)
        box_lo = wp.vec2d(
            wp.float64(1.0e308) * wp.float64(10.0), wp.float64(1.0e308) * wp.float64(10.0)
        )
        box_hi = wp.vec2d() - box_lo
        area = wp.float64(0.0)
        compensation = wp.float64(0.0)
        walk = ec_loop(ec, first, ec.visit, base, limit)
        if walk[1] != 0:
            continue
        for i in range(walk[0]):
            v = ec.visit[base + i]
            p = ec.pos[v]
            box_lo = wp.min(box_lo, p)
            box_hi = wp.max(box_hi, p)
            area1 = cross2(p - origin, ec.pos[ec.right[v]] - origin)
            t1 = area + area1
            compensation += (area - t1) + area1
            area = t1
            if p[0] > max_x and ec_is_reflex(ec, v, eps, limit):
                max_x = p[0]
                start = v
        area += compensation
        size = box_hi - box_lo
        min_area = eps * wp.max(size[0], size[1])
        if wp.isfinite(max_x) and area < wp.float64(0.0) - min_area:
            ec.holes[base + n_holes] = start
            ec.hole_box[base + n_holes] = wp.vec4d(box_lo[0], box_lo[1], box_hi[0], box_hi[1])
            n_holes += 1
        else:
            ec.simples[base + n_simples] = start
            n_simples += 1
            if area > min_area:
                ec.outers[base + n_outers] = start
                n_outers += 1
    # ``CutKeyhole`` for each hole, rightmost first (a ``std::multiset`` by x, ties in order).
    count = n_verts
    for _ in range(n_holes):
        pick = wp.int32(-1)
        for h in range(n_holes):
            hv = ec.holes[base + h]
            if hv < 0:
                continue
            if pick < 0 or ec.pos[hv][0] > ec.pos[ec.holes[base + pick]][0]:
                pick = h
        start = ec.holes[base + pick]
        box = ec.hole_box[base + pick]
        ec.holes[base + pick] = -1
        s = ec.pos[start]
        on_top = wp.int32(0)
        if s[1] >= box[3] - eps:
            on_top = wp.int32(1)
        elif s[1] <= box[1] + eps:
            on_top = wp.int32(-1)
        connector = wp.int32(-1)
        for o in range(n_outers):
            walk = ec_loop(ec, ec.outers[base + o], ec.visit, base, limit)
            for i in range(walk[0]):
                edge = ec.visit[base + i]
                x, ok = ec_interp_y2x(ec, edge, s, on_top, eps)
                if not ok:
                    continue
                if not ec_inside_edge(ec, start, edge, eps, True, limit):
                    continue
                take = connector < 0
                if not take:
                    take = (
                        ccw(wp.vec2d(x, s[1]), ec.pos[connector], ec.pos[ec.right[connector]], eps)
                        == 1
                    )
                if not take:
                    if ec.pos[connector][1] < ec.pos[edge][1]:
                        take = ec_inside_edge(ec, edge, connector, eps, False, limit)
                    else:
                        take = not ec_inside_edge(ec, connector, edge, eps, False, limit)
                if take:
                    connector = edge
        if connector < 0:
            ec.simples[base + n_simples] = start
            n_simples += 1
            continue
        connector = ec_find_closer_bridge(ec, start, connector, eps, base, n_outers, limit)
        # ``JoinPolygons``: duplicate both ends and splice the hole in.
        if count + 2 > cap:
            continue
        new_start = base + count
        new_connector = base + count + 1
        count += 2
        ec_copy_vert(ec, start, new_start)
        ec_copy_vert(ec, connector, new_connector)
        ec.left[ec.right[start]] = new_start
        ec.right[ec.left[connector]] = new_connector
        ec_link(ec, start, connector)
        ec_link(ec, new_connector, new_start)
        n_tris = ec_clip_if_degenerate(ec, start, eps, base, cap, n_tris)
        n_tris = ec_clip_if_degenerate(ec, new_start, eps, base, cap, n_tris)
        n_tris = ec_clip_if_degenerate(ec, connector, eps, base, cap, n_tris)
        n_tris = ec_clip_if_degenerate(ec, new_connector, eps, base, cap, n_tris)
    for i in range(n_simples):
        n_tris = ec_triangulate_poly(ec, ec.simples[base + i], eps, scale, base, limit, n_tris)
    return n_tris


@wp.func
def polygons_convex(
    ec: EarClipState, n_verts: wp.int32, n_loops: wp.int32, eps: wp.float64
) -> wp.bool:
    # ``IsConvex``: every loop turns left at every vertex (beyond epsilon where it folds back).
    for loop in range(n_loops):
        first = ec.starts[loop]
        last = n_verts
        if loop + 1 < n_loops:
            last = ec.starts[loop + 1]
        size = last - first
        first_edge = ec.pos[first] - ec.pos[last - 1]
        last_edge = first_edge / wp.length(first_edge)
        for v in range(size):
            edge = first_edge
            if v + 1 < size:
                edge = ec.pos[first + v + 1] - ec.pos[first + v]
            d = cross2(last_edge, edge)
            if d <= wp.float64(0.0) or (
                wp.abs(d) < eps and wp.dot(last_edge, edge) < wp.float64(0.0)
            ):
                return False
            last_edge = edge / wp.length(edge)
    return True


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def triangulate_polygon_set(
    points: wp.array[wp.vec2d],
    offsets: wp.array[wp.int32],
    epsilon: wp.float64,
    allow_convex: wp.int32,
    ec: EarClipState,
    out_count: wp.array[wp.int32],
) -> None:
    # ``TriangulateIdx`` of every loop at once (outer loops counter-clockwise, holes clockwise), one
    # thread: ``TriangulateConvex``'s ring halving when every loop is convex and that is
    # allowed, else ``EarClip``. Loops of fewer than three points are dropped. Triangles reference
    # ``points``; unbuilt Python-scope inputs are as in ``manifold::Triangulate``.
    n_loops_in = offsets.shape[0] - 1
    n_verts = wp.int32(0)
    n_loops = wp.int32(0)
    for loop in range(n_loops_in):
        head = offsets[loop]
        tail = offsets[loop + 1]
        if tail - head < 3:
            continue
        loop_first = n_verts
        for i in range(head, tail):
            v = n_verts
            ec.pos[v] = points[i]
            ec.idx[v] = i
            ec.seq[v] = -1
            ec.cost[v] = wp.float64(0.0)
            if i > head:
                ec_link(ec, v - 1, v)
            n_verts += 1
        ec_link(ec, n_verts - 1, loop_first)
        ec.starts[n_loops] = loop_first
        n_loops += 1
    if n_verts == 0:
        out_count[0] = 0
        return
    if allow_convex != 0 and polygons_convex(ec, n_verts, n_loops, epsilon):
        count = wp.int32(0)
        for loop in range(n_loops):
            first = ec.starts[loop]
            last = n_verts
            if loop + 1 < n_loops:
                last = ec.starts[loop + 1]
            # Each pass clips every other vertex of the ring, halving it in place in ``visit``
            # (a pass writes slot ``i // 2`` after reading slots ``i`` to ``i + 2``, and slot 0
            # keeps its vertex), until one triangle is left.
            size = last - first
            for i in range(size):
                ec.visit[i] = ec.idx[first + i]
            while size > 3:
                kept = wp.int32(0)
                i = wp.int32(0)
                while i + 1 < size:
                    ec.tris[count] = wp.vec3i(
                        ec.visit[i], ec.visit[i + 1], ec.visit[(i + 2) % size]
                    )
                    count += 1
                    ec.visit[kept] = ec.visit[i]
                    kept += 1
                    i += 2
                if i < size:
                    ec.visit[kept] = ec.visit[i]
                    kept += 1
                size = kept
            if size == 3:
                ec.tris[count] = wp.vec3i(ec.visit[0], ec.visit[1], ec.visit[2])
                count += 1
        out_count[0] = count
        return
    eps = epsilon
    if eps < wp.float64(0.0):
        # ``EarClip``'s own epsilon: the points' largest coordinate times ``kPrecision``.
        scale = wp.float64(0.0)
        for v in range(n_verts):
            p = ec.pos[v]
            scale = wp.max(scale, wp.max(wp.abs(p[0]), wp.abs(p[1])))
        eps = scale * wp.float64(1e-12)
    out_count[0] = ear_clip(ec, 0, ec.pos.shape[0], n_verts, n_loops, eps)
