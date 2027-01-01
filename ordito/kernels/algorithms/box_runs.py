"""
A tree of boxes over items in a space-filling order, for searches a warp each (CUDA).

The items in Hilbert order are cut into runs of ``RUN_ITEMS``, the runs into runs of as many, and
so on until no more are left than a warp tests at once, each run with its box. There is no
hierarchy to build, only boxes to take, and a node's children lie side by side, so a warp tests
them all at once: it visits a few nodes where a thread's walk of a binary tree visits hundreds one
after the other. It needs no radius to start from, so a query far from every item costs about what
one beside them does.

``kernels/proximity.closest_face_in_runs`` searches one over a mesh's faces and
``nearest_in_runs_kernel`` one over points.
"""

import warp as wp

from ordito.constants import FLOAT32_INF_CONSTANT
from ordito.kernels.array import ordered_item
from ordito.kernels.reduce import (
    load_coherent_vec3,
    thread_fence,
    warp_ballot,
    warp_broadcast,
    warp_lowest_lane,
    warp_min,
)

wp.set_module_options({"enable_backward": False})

# Items a run and runs a node: a warp's lanes.
RUN_ITEMS = 32

# Levels of the tree over an ``int32``'s worth of items, and one to spare.
RUN_LEVELS = 7
RunLevels = wp.types.vector(length=RUN_LEVELS, dtype=wp.int32)
RunGaps = wp.types.vector(length=RUN_LEVELS, dtype=wp.float32)


@wp.func
def run_levels(n_items: wp.int32) -> tuple[RunLevels, RunLevels, wp.int32]:
    # Each level's first box and its count, from the items' runs up, and the last level: the first
    # with no more boxes than a warp tests at once.
    firsts = RunLevels()
    counts = RunLevels()
    level = wp.int32(0)
    first = wp.int32(0)
    count = (n_items + RUN_ITEMS - 1) // RUN_ITEMS
    counts[0] = count
    while count > RUN_ITEMS:
        first += count
        count = (count + RUN_ITEMS - 1) // RUN_ITEMS
        level += 1
        firsts[level] = first
        counts[level] = count
    return firsts, counts, level


@wp.func
def climb_run_boxes(
    run: wp.int32,
    n_items: wp.int32,
    run_lower: wp.vec3,
    run_upper: wp.vec3,
    tickets: wp.array[wp.int32],
    out_lowers: wp.array[wp.vec3],
    out_uppers: wp.array[wp.vec3],
) -> None:
    # Write the box of ``run``, then of every run above it: the last of a node's children to draw
    # its ticket (``tickets`` is zeroed) takes the box of them all and climbs on.
    firsts, counts, top = run_levels(n_items)
    k = run + 0
    lower = run_lower + wp.vec3(0.0)
    upper = run_upper + wp.vec3(0.0)
    level = wp.int32(0)
    while True:
        out_lowers[firsts[level] + k] = lower
        out_uppers[firsts[level] + k] = upper
        if level == top:
            return
        parent = k // RUN_ITEMS
        n_children = wp.min(counts[level] - RUN_ITEMS * parent, RUN_ITEMS)
        first_child = firsts[level] + RUN_ITEMS * parent
        level += 1
        thread_fence()
        if wp.atomic_add(tickets, firsts[level] + parent, 1) != n_children - 1:
            return
        thread_fence()
        for child in range(first_child, first_child + n_children):
            lower = wp.min(lower, load_coherent_vec3(out_lowers, child))
            upper = wp.max(upper, load_coherent_vec3(out_uppers, child))
        k = parent


@wp.func
def run_gap_sq(
    lowers: wp.array[wp.vec3], uppers: wp.array[wp.vec3], box: wp.int32, p: wp.vec3
) -> wp.float32:
    gap = wp.max(wp.max(lowers[box] - p, p - uppers[box]), wp.vec3(0.0, 0.0, 0.0))
    return wp.length_sq(gap)


@wp.func
def warp_lane_of_min(value: wp.float32) -> tuple[wp.float32, wp.int32]:
    # The least of a whole warp's values, none negative, and the lowest lane that has it, to every
    # lane: such ``float32``s order as their bits do.
    bits = wp.cast(value, wp.int32)
    least = warp_min(bits)
    return wp.cast(least, wp.float32), warp_lowest_lane(
        warp_ballot(-1, wp.where(bits == least, 1, 0))
    )


@wp.func
def child_run_gap(
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    first: wp.int32,
    count: wp.int32,
    slot: wp.int32,
    q: wp.vec3,
) -> wp.float32:
    # ``run_gap_sq`` of box ``slot`` of a level of ``count``, infinite where there is none.
    gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
    if slot < count:
        gap = run_gap_sq(lowers, uppers, first + slot, q)
    return gap


# One entry of a walk's path. A vector read through a ``wp.ref`` by Warp's own indexing is copied
# whole first, a stack frame a walk.
@wp.func_native("return path[level];")
def path_entry(path: wp.ref[RunLevels], level: wp.int32) -> wp.int32: ...


@wp.func
def boxes_meet(a_lower: wp.vec3, a_upper: wp.vec3, lower: wp.vec3, upper: wp.vec3) -> wp.bool:
    return wp.min(a_upper - lower) >= wp.float32(0.0) and wp.min(upper - a_lower) >= wp.float32(0.0)


@wp.func
def run_box_ballot(
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    first: wp.int32,
    count: wp.int32,
    slot: wp.int32,
    meets: wp.Function,
    q0: wp.vec3,
    q1: wp.vec3,
) -> wp.int32:
    # The lanes whose box ``slot`` of a level of ``count`` is there and ``meets(q0, q1, box)``.
    hit = wp.bool(False)
    if slot < count:
        hit = meets(q0, q1, lowers[first + slot], uppers[first + slot])
    return warp_ballot(-1, wp.where(hit, 1, 0))


@wp.func
def next_run_met(
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    firsts: RunLevels,
    counts: RunLevels,
    lane: wp.int32,
    meets: wp.Function,
    q0: wp.vec3,
    q1: wp.vec3,
    top: wp.int32,
    level: wp.ref[wp.int32],
    masks: wp.ref[RunLevels],
    nodes: wp.ref[RunLevels],
) -> wp.int32:
    # The next run of items whose box ``meets`` the query ``(q0, q1)``, to every lane of a warp
    # walking a tree together, or -1 past the last. The walk is depth first, a node's children still
    # to visit a bit each in ``masks``; the caller starts it at ``level``
    # ``top`` with ``masks[top]`` that level's ``run_box_ballot`` and ``nodes[top]`` 0.
    while level <= top:
        mask = path_entry(masks, level)
        if mask == 0:
            level += 1
            continue
        child = RUN_ITEMS * path_entry(nodes, level) + warp_lowest_lane(mask)
        masks[level] = mask & (mask - 1)
        if level == 0:
            return child
        level -= 1
        nodes[level] = child
        masks[level] = run_box_ballot(
            lowers, uppers, firsts[level], counts[level], RUN_ITEMS * child + lane, meets, q0, q1
        )
    return wp.int32(-1)


@wp.kernel
def point_run_boxes(
    points: wp.array[wp.vec3],
    order: wp.array[wp.int32],
    tickets: wp.array[wp.int32],
    out_lowers: wp.array[wp.vec3],
    out_uppers: wp.array[wp.vec3],
    out_ordered: wp.array[wp.vec4],
) -> None:
    # The box of each run of points, then of every run above it. A point that is not finite is
    # near nothing and in no box.
    k = wp.int32(wp.tid())
    n_points = points.shape[0]
    lower = wp.vec3(FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT)
    upper = -lower
    for position in range(RUN_ITEMS * k, wp.min(RUN_ITEMS * (k + 1), n_points)):
        index = ordered_item(order, position)
        p = points[index]
        out_ordered[position] = wp.vec4(p[0], p[1], p[2], wp.cast(index, wp.float32))
        if wp.isfinite(p):
            lower = wp.min(lower, p)
            upper = wp.max(upper, p)
    climb_run_boxes(k, n_points, lower, upper, tickets, out_lowers, out_uppers)


# The squared radius a walk still searches is grown by this, so that no rounding of a box's gap
# hides a point inside it, and is held under the infinite gap that marks a visited child.
RUN_BOUND_MARGIN = wp.float32(1.000002)
RUN_BOUND_MAX = wp.float32(3.0e38)


def _nearest_in_runs_kernel(words: int) -> wp.Kernel:
    # The ``k`` points nearest to query ``rows[i]`` and no farther than its radius, a warp a query,
    # CUDA only. Depth first, the nearest box of a node first, as ``closest_face_in_runs``: a lane
    # holds the squared gap from the query to its own child of every node on the path.
    #
    # The row lives across the lanes, ``words`` slots each, entry ``lane + 32 * word`` of it in
    # increasing distance, so a run's 32 distances are formed at once and each one still nearer
    # than the ``k``-th is offered to all lanes by one broadcast and placed by one shift. The
    # distances are the grid's and the BVH's (``neighbors.query_nearest``) to the bit; which of
    # several points at the ``k``-th distance is named may differ.
    #
    # Built and dropped: 32 neighbouring queries walking together from their common box, each lane
    # testing every point of every run the warp visits. It visits 20-60 runs a warp and was at par
    # with the grid's shared pass (``neighbors.shared_nearest_kernel``) at best, 1.4x a 1 M cube's.
    distances_type = wp.types.vector(length=words, dtype=wp.float32)
    indices_type = wp.types.vector(length=words, dtype=wp.int32)

    def _kernel(
        ordered: wp.array[wp.vec4],
        lowers: wp.array[wp.vec3],
        uppers: wp.array[wp.vec3],
        queries: wp.array[wp.vec3],
        rows: wp.array[wp.int32],
        k: wp.int32,
        query_max_radius: wp.float32,
        row_radii: wp.array[wp.float32],
        out_indices: wp.array2d[wp.int32],
        out_distances: wp.array2d[wp.float32],
    ) -> None:
        tid = wp.int32(wp.tid())
        lane = tid % RUN_ITEMS
        row = ordered_item(rows, tid // RUN_ITEMS)
        q = queries[row]
        max_radius = query_max_radius
        if row_radii.shape[0] > 0:
            max_radius = wp.min(max_radius, row_radii[row])
        kept = distances_type()
        kept_index = indices_type()
        for word in range(words):
            kept[word] = FLOAT32_INF_CONSTANT
            kept_index[word] = -1
        n_points = ordered.shape[0]
        firsts, counts, top = run_levels(n_points)
        gaps = RunGaps()
        nodes = RunLevels()
        reach = max_radius * max_radius * RUN_BOUND_MARGIN
        worst = FLOAT32_INF_CONSTANT + wp.float32(0.0)
        best = wp.min(reach, RUN_BOUND_MAX)
        level = top + 0
        node = wp.int32(0)
        gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
        # A query that is not a number is near nothing; every box's gap to it would read zero.
        if lane < counts[level] and wp.isfinite(q):
            gap = run_gap_sq(lowers, uppers, firsts[level] + lane, q)
        while True:
            nearest, nearest_lane = warp_lane_of_min(gap)
            if not nearest <= best:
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
            if level > 0:
                gaps[level] = gap
                nodes[level] = node
                level -= 1
                node = child
                gap = child_run_gap(lowers, uppers, firsts[level], counts[level], slot, q)
                continue
            d = FLOAT32_INF_CONSTANT + wp.float32(0.0)
            index = wp.int32(-1)
            if slot < n_points:
                point = ordered[slot]
                index = wp.cast(point[3], wp.int32)
                d = wp.length(wp.vec3(point[0], point[1], point[2]) - q)
            offers = wp.uint32(warp_ballot(-1, wp.where(d <= max_radius and d < worst, 1, 0)))
            while offers != wp.uint32(0):
                source = warp_lowest_lane(wp.int32(offers))
                offers = offers & (offers - wp.uint32(1))
                offer = wp.cast(warp_broadcast(-1, wp.cast(d, wp.int32), source), wp.float32)
                if not offer < worst:
                    continue
                offer_index = warp_broadcast(-1, index, source)
                # Slots past the offer move up one: each reads its neighbour's.
                below = wp.float32(-1.0)
                below_index = wp.int32(-1)
                for word in range(words):
                    held = kept[word]
                    held_index = kept_index[word]
                    from_lane = (lane + RUN_ITEMS - 1) % RUN_ITEMS
                    moved = wp.cast(
                        warp_broadcast(-1, wp.cast(held, wp.int32), from_lane), wp.float32
                    )
                    moved_index = warp_broadcast(-1, held_index, from_lane)
                    previous = moved
                    previous_index = moved_index
                    if lane == 0:
                        previous = below
                        previous_index = below_index
                    below = moved
                    below_index = moved_index
                    if held > offer:
                        if previous > offer:
                            kept[word] = previous
                            kept_index[word] = previous_index
                        else:
                            kept[word] = offer
                            kept_index[word] = offer_index
                last = k - 1
                mine = kept[0]
                if wp.static(words > 1):
                    if last >= RUN_ITEMS:
                        mine = kept[1]
                worst = wp.cast(
                    warp_broadcast(-1, wp.cast(mine, wp.int32), last % RUN_ITEMS), wp.float32
                )
            if worst < FLOAT32_INF_CONSTANT:
                best = wp.min(reach, wp.min(worst * worst * RUN_BOUND_MARGIN, RUN_BOUND_MAX))
        for word in range(words):
            slot = lane + RUN_ITEMS * word
            if slot < k:
                out_indices[row, slot] = kept_index[word]
                if out_distances.shape[0] > 0:
                    out_distances[row, slot] = kept[word]

    return wp.kernel(
        _kernel, name=f"nearest_points_in_runs{RUN_ITEMS * words}", enable_backward=False,
        module="unique",
    )  # fmt: skip


_NEAREST_IN_RUNS = {words: _nearest_in_runs_kernel(words) for words in (1, 2)}


# The widest row ``nearest_in_runs_kernel`` has a kernel for.
MAX_NEIGHBORS = 2 * RUN_ITEMS


def nearest_in_runs_kernel(k: int) -> wp.Kernel:
    """K-nearest kernel over ``point_run_boxes``' tree, a warp a query (CUDA only)."""
    return _NEAREST_IN_RUNS[1 if k <= RUN_ITEMS else 2]
