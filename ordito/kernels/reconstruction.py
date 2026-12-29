"""
Kernels for point-cloud surface reconstruction.

The heart is
[`build_local_triangulations`][ordito.kernels.reconstruction.build_local_triangulations], a
per-point fan triangulation: each point orders its neighbours by angle in the tangent plane and
then improves the fan toward a Delaunay-like one. The geometry helpers below are the standard
triangle predicates, shared with ``kernels/predicates.py``.
"""

import warp as wp

from ordito.constants import FLOAT32_INF_CONSTANT, INT32_MAX_CONSTANT, PI, TILE_1D, TWO_PI
from ordito.kernels.algorithms.box_runs import (
    RunGaps,
    RunLevels,
    run_gap_sq,
    run_levels,
    warp_lane_of_min,
)
from ordito.kernels.algorithms.conjugate_gradient import cg_threshold
from ordito.kernels.algorithms.packed_tree import NEAR_FACES, packed_tree_near_faces
from ordito.kernels.array import (
    LOOP_CONDITION,
    LOOP_ROUND,
    append_slot,
    append_slot_if,
    cube_corner_offset,
    declare_block_dims,
    device_is_cpu,
    highest_bit64,
    is_positive_finite,
    lattice_brick_node,
    lattice_holds,
    lowest_bit64,
    next_up,
    ordered_float_bits,
    ordered_item,
    pack_triangle_key,
    popcount32,
    ravel_index,
    scanned_count,
    sort3,
    sorted_run_start,
    trilinear_cell,
    trilinear_corner,
    trilinear_weight,
    unravel_cube,
    update_argmax,
    walk_item,
)
from ordito.kernels.predicates import (
    circumcircle_center,
    circumcircle_diameter_sq,
    is_unfold_quadrangle_convex,
    orient2d_sign,
    orient3d_sign_f32,
    project_out_normal,
    triangle_aspect_ratio,
    vector_angle,
)
from ordito.kernels.proximity import (
    RUN_FACES,
    boxes_meet,
    bvh_node_bound,
    bvh_node_index,
    bvh_node_is_leaf,
    bvh_primitive,
    bvh_root,
    closest_point_weights,
    next_run_met,
    no_point,
    run_box_ballot,
)
from ordito.kernels.reduce import (
    block_chunk_1d,
    block_sum,
    fold_block_values,
    last_ticket,
    stage_block_value,
    store_sum_and_count,
    sync_block,
    term_sum_1d,
    warp_ballot,
    warp_deposit,
    warp_group_sum_float,
    warp_lane_leads,
    warp_lanes_sum_float32,
    warp_min,
    warp_min_at_lead,
    warp_peer_lanes,
    warp_whole_min_float,
)
from ordito.kernels.triangles import face_vertices, face_vertices_vec3d

wp.set_module_options({"enable_backward": False})

# Compile-time upper bound on the per-point fan size (neighbours kept for one center).
# Per-thread scratch arrays are sized to this; the runtime ``max_neighbours`` must not exceed it.
MAX_NEIGHBOURS = 64
# A fan whose search radius grows (``grown_radius``) is rebuilt from up to
# ``max(2 * k, GROWN_NEIGHBOURS_MIN)`` nearest neighbours inside its grown radius.
# ``GROWN_NEIGHBOURS`` sizes that rebuild's scratch rows and holds the largest such count
# ``MAX_NEIGHBOURS`` allows.
GROWN_NEIGHBOURS_MIN = 100
GROWN_NEIGHBOURS = 2 * MAX_NEIGHBOURS

# Faces with aspect ratio above this are treated as degenerate and removed first.
CRITICAL_ASPECT_RATIO = wp.float32(1e3)
# Neighbour filter: drop a neighbour whose oriented normal opposes the center normal.
NORMAL_FILTER_DOT = wp.float32(-0.3)

# ``local_fan``'s cached-weight marker for a slot that is not removed: stable, or gone already. A
# removal weight is a finite sum of bounded terms or ``+inf``, so it is never the lowest finite
# float.
FAN_WEIGHT_STABLE = wp.float32(-3.4028234663852886e38)

# ``build_local_triangulations``' selector: the normals are trusted (oriented) or carry an
# arbitrary sign per point (unoriented).
NORMALS_UNORIENTED = wp.int32(0)
NORMALS_ORIENTED = wp.int32(1)


# --------------------------------------------------------------------------------------
# Lexicographic incremental triangulation (the Delaunay seed)
# --------------------------------------------------------------------------------------


@wp.kernel
def positive_finite_sum_and_count(
    values: wp.array[wp.float32], stride: wp.int32, out_sum_and_count: wp.array[wp.float64]
) -> None:
    # Numerator and denominator of "the mean over the strictly positive finite entries" in one
    # pass, as one row per block (``store_sum_and_count``) added in a fixed order into the first
    # two slots, which the caller reads once. A neighbour-distance table carries a
    # zero per self-match and an ``inf`` per unfilled slot, and neither belongs in a spacing.
    #
    # ``reduce``'s mask-shaped block fold (``_reduce_bool_1d_tiled``): the lanes stride the block's
    # chunk by ``wp.block_dim()``, which is what keeps it right on the CPU device, and fold their
    # registers with one tile sum per quantity. Both accumulate in ``float64``, where a count is
    # exact at any cloud size.
    i, t = wp.tid()
    n = values.shape[0]
    base, remaining = block_chunk_1d(n, i)
    if remaining <= 0:
        return
    total = wp.float64(0.0)
    count = wp.float64(0.0)
    for k in range(t, remaining, wp.block_dim()):
        value = values[base + k]
        if is_positive_finite(value):
            total += wp.float64(value)
            count += wp.float64(1.0)
    store_sum_and_count(i, t, total, count, out_sum_and_count, stride)


@wp.kernel
def lexicographic_keys(
    points: wp.array[wp.vec2], out_keys: wp.array[wp.uint64], out_order: wp.array[wp.int32]
) -> None:
    # The ``(x, y)`` lexicographic order as one sortable ``uint64`` key per point, written with the
    # identity payload into a radix sort's double-width buffers: the stable sort is then
    # ``numpy.lexsort((y, x))`` exactly, ties included. ``array.ordered_float_bits`` folds ``-0.0``
    # onto ``+0.0`` and every ``NaN`` onto one key above ``+inf``, which is how ``lexsort`` compares
    # them.
    i = wp.int32(wp.tid())
    p = points[i]
    high = wp.uint64(ordered_float_bits(p[0]))
    out_keys[i] = (high << wp.uint64(32)) | wp.uint64(ordered_float_bits(p[1]))
    out_order[i] = i


@wp.func
def hull_slot(start: wp.int32, j: wp.int32, capacity: wp.int32) -> wp.int32:
    # Physical slot of logical hull position ``j`` in ``lexicographic_triangulation``'s ring.
    # ``start`` and ``j`` are both below ``capacity``.
    slot = start + j
    return wp.where(slot >= capacity, slot - capacity, slot)


@wp.func
def hull_side(points: wp.array[wp.vec2], a: wp.int32, b: wp.int32, c: wp.int32) -> wp.int32:
    # Exact sign of ``orient2d(points[a], points[b], points[c])``: positive when ``c`` is left of
    # ``a -> b``.
    pa = points[a]
    pb = points[b]
    pc = points[c]
    return orient2d_sign(
        wp.float64(pa[0]),
        wp.float64(pa[1]),
        wp.float64(pb[0]),
        wp.float64(pb[1]),
        wp.float64(pc[0]),
        wp.float64(pc[1]),
    )


@wp.func
def same_point(points: wp.array[wp.vec2], a: wp.int32, b: wp.int32) -> wp.bool:
    # Whether points ``a`` and ``b`` coincide exactly: ``lexicographic_triangulation`` keeps one of
    # each such run, as its insertions do.
    pa = points[a]
    pb = points[b]
    return pa[0] == pb[0] and pa[1] == pb[1]


@wp.func
def hull_edge_side(
    points: wp.array[wp.vec2],
    hull: wp.array[wp.int32],
    start: wp.int32,
    capacity: wp.int32,
    nb: wp.int32,
    j: wp.int32,
    c: wp.int32,
) -> wp.int32:
    # ``hull_side`` of point ``c`` against boundary edge ``j`` of ``lexicographic_triangulation``'s
    # ring of ``nb`` vertices: logical ``j`` to ``j + 1``, the last edge closing the ring. ``c``
    # sees the edge when negative.
    a = hull[hull_slot(start, j, capacity)]
    b = hull[hull_slot(start, wp.where(j + 1 == nb, 0, j + 1), capacity)]
    return hull_side(points, a, b, c)


@wp.kernel(enable_backward=False)
def lexicographic_triangulation(
    points: wp.array[wp.vec2],
    order: wp.array[wp.int32],
    max_faces: wp.int32,
    hull: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # One thread, deliberately: this is a hull sweep whose every step depends on the previous
    # boundary, so there is nothing to parallelise. It is launched on the **CPU** device for the
    # same reason -- the identical sweep is two orders of magnitude cheaper on one CPU thread than
    # on one CUDA thread, and cheaper again than the Python loop it replaces. A single GPU thread is
    # the wrong tool and the numbers say so. Orientations are exact (``orient2d_sign``).
    #
    # The boundary is a ring in ``hull`` (scratch, ``2 * (n + 1)`` slots): logical position ``j``
    # lives at ``hull_slot(start, j, capacity)``. Every boundary edge ``curr`` sees becomes a
    # triangle, wound so the new face agrees with the boundary's orientation, and the kept arc
    # ``right .. left`` then becomes the new boundary by moving ``start`` to ``right``; only when it
    # wraps past logical 0 is its head (``0 .. left``) copied after the tail.
    #
    # **The visible edges are found by walking out from the newest vertex, not by testing every
    # edge.** With exact signs every insertion keeps the boundary the convex hull of the points so
    # far, so the edges a new point sees strictly form one arc, and in a lex sweep that arc meets
    # the newest vertex (the lex-largest so far): an insertion tests the arc and the two edges
    # beyond it, where testing every edge made the sweep O(n h) in the hull size ``h``. The full
    # scan stays as the fallback for an insertion that sees neither edge at the newest vertex (a
    # duplicate point), and it is what the walk reproduces: the same visible edges, emitted in the
    # same logical order, the same ``left`` and ``right``. The sweep 0.42x at 200 k random points
    # (the float64 sign it replaced also tested every edge); faces byte-identical on random,
    # gridded, cocircular, collinear and duplicated sets.
    #
    # ``out_counts`` carries [faces written, faces wanted]. They differ only when a degenerate input
    # (duplicate or collinear points) drives the visible arc past the 2n bound a real triangulation
    # obeys; the wrapper raises on that rather than letting the writes wrap.
    if wp.tid() != 0:
        return
    n = order.shape[0]
    capacity = hull.shape[0]
    n_faces = wp.int32(0)
    n_boundary = wp.int32(0)
    start = wp.int32(0)
    # Logical position of the last vertex inserted.
    newest = wp.int32(0)
    # Sorted position of the first point apart from ``order[0]``, which with it spans the prefix's
    # line; -1 while every point so far coincides with ``order[0]``. Lex order puts coincident
    # points side by side, so the prefix's duplicates are each adjacent to their first copy, and
    # the fan and boundary below skip them: a zero-length line or edge has no side.
    distinct = wp.int32(-1)
    if not same_point(points, order[0], order[1]):
        distinct = wp.int32(1)

    for i in range(2, n):
        ci = order[i]

        if n_boundary == 0:
            # Every point so far is collinear; the first off-line point fans the whole prefix.
            if distinct < 0:
                if not same_point(points, order[0], ci):
                    distinct = wp.int32(i)
                continue
            side = hull_side(points, order[0], order[distinct], ci)
            if side != 0:
                # Each run of coincident points is represented by its first copy, in the fan and
                # the boundary alike, so the faces meet at one index a point and flip as one mesh.
                last_kept = order[0]
                for j in range(1, i):
                    v = order[j]
                    if not same_point(points, last_kept, v):
                        if n_faces < max_faces:
                            first = last_kept
                            second = v
                            if side < 0:
                                first, second = second, first
                            out_faces[3 * n_faces + 0] = first
                            out_faces[3 * n_faces + 1] = second
                            out_faces[3 * n_faces + 2] = ci
                        n_faces += 1
                        last_kept = v
                kept = wp.int32(0)
                for j in range(i + 1):
                    # The prefix in lex order, plus ``curr``; reversed when ``curr`` is right of it,
                    # so the boundary comes out counter-clockwise either way. The reversed walk
                    # meets a run's last copy first, so a later one of the run replaces it.
                    v = order[wp.where(side > 0, j, i - j)]
                    if kept > 0 and same_point(points, hull[kept - 1], v):
                        if side < 0:
                            hull[kept - 1] = v
                    else:
                        hull[kept] = v
                        kept += 1
                n_boundary = kept
                newest = wp.where(side > 0, kept - 1, 0)
            continue

        nb = n_boundary
        first_vertex = hull[hull_slot(start, 0, capacity)]
        # The visible edges form one contiguous arc: ``left`` starts it, ``right`` ends it (the
        # first kept vertex). Edge ``j`` runs from logical ``j`` to ``j + 1`` (the last one closes
        # the ring).
        left = wp.int32(-1)
        right = wp.int32(-1)
        before = wp.where(newest == 0, nb - 1, newest - 1)
        anchor = wp.int32(-1)
        if hull_edge_side(points, hull, start, capacity, nb, before, ci) < 0:
            anchor = before
        elif hull_edge_side(points, hull, start, capacity, nb, newest, ci) < 0:
            anchor = newest
        walked = anchor >= 0
        if walked:
            # The arc ``lo .. hi - 1`` of ``span`` edges, grown both ways from ``anchor``.
            lo = anchor
            span = wp.int32(1)
            while span < nb:
                e = wp.where(lo == 0, nb - 1, lo - 1)
                if hull_edge_side(points, hull, start, capacity, nb, e, ci) >= 0:
                    break
                lo = e
                span += 1
            hi = wp.where(anchor + 1 == nb, 0, anchor + 1)
            while span < nb:
                if hull_edge_side(points, hull, start, capacity, nb, hi, ci) >= 0:
                    break
                hi = wp.where(hi + 1 == nb, 0, hi + 1)
                span += 1
            if span < nb:
                left = lo
                right = hi
                # In logical order, as the full scan emits them: an arc past the closing edge
                # emits its ``wrapped`` edges from logical 0 first.
                wrapped = wp.max(lo + span - nb, 0)
                for k in range(span):
                    j = lo + k
                    if k < wrapped:
                        j = k
                    elif wrapped > 0:
                        j = lo + k - wrapped
                    a = hull[hull_slot(start, j, capacity)]
                    b = first_vertex
                    if j + 1 < nb:
                        b = hull[hull_slot(start, j + 1, capacity)]
                    if n_faces < max_faces:
                        out_faces[3 * n_faces + 0] = b
                        out_faces[3 * n_faces + 1] = a
                        out_faces[3 * n_faces + 2] = ci
                    n_faces += 1
            else:
                walked = wp.bool(False)
        if not walked:
            # Every edge's orientation once, its predecessor's deciding both ends of the arc, so
            # the closing edge is evaluated first as edge 0's predecessor.
            previous = hull_edge_side(points, hull, start, capacity, nb, nb - 1, ci)
            a = first_vertex
            for j in range(nb):
                b = first_vertex
                orientation = previous
                if j + 1 < nb:
                    b = hull[hull_slot(start, j + 1, capacity)]
                    orientation = hull_edge_side(points, hull, start, capacity, nb, j, ci)
                if orientation < 0:
                    if n_faces < max_faces:
                        out_faces[3 * n_faces + 0] = b
                        out_faces[3 * n_faces + 1] = a
                        out_faces[3 * n_faces + 2] = ci
                    n_faces += 1
                if orientation >= 0 and previous < 0:
                    right = j
                elif orientation < 0 and previous >= 0:
                    left = j
                previous = orientation
                a = b
        # No visible edge means ``curr`` duplicates a boundary vertex: a point that is not one is
        # lex-larger than every point so far, so it lies strictly outside their convex hull, which
        # is the boundary, and sees an edge with an exact sign. It is left out, unreferenced, and
        # the boundary stays as it was. (The Python original collapsed the boundary to its last
        # vertex and ``curr`` instead, so a third copy of a vertex dropped every later point.)
        if left < 0:
            continue

        # Keep the non-visible arc right..left going forward, then insert ``curr`` after it.
        if left < right:
            # The kept arc wraps past logical 0: move its head ``0 .. left`` after the tail.
            for j in range(left + 1):
                hull[hull_slot(start, nb + j, capacity)] = hull[hull_slot(start, j, capacity)]
            left += nb
        hull[hull_slot(start, left + 1, capacity)] = ci
        n_boundary = left - right + 2
        start = hull_slot(start, right, capacity)
        newest = n_boundary - 1

    out_counts[0] = wp.min(n_faces, max_faces)
    out_counts[1] = n_faces


# --------------------------------------------------------------------------------------
# Geometry primitives
# --------------------------------------------------------------------------------------


@wp.func
def circumcircle_diameter_sq_of(
    points: wp.array[wp.vec3], i: wp.int32, j: wp.int32, k: wp.int32
) -> wp.float32:
    # A triangle's squared circumdiameter, rounded the same way whichever fan asks: the corners go
    # in index order, not in the asking fan's ring order.
    lo, mid, hi = sort3(i, j, k)
    return circumcircle_diameter_sq(points[lo], points[mid], points[hi])


# A fan's live slots as a 128-bit mask (``live``: slots 0-63 in word 0, 64-127 in word 1), beside
# the ``-1`` its removed slots hold: the slot after or before ``i`` in the ring is a bit scan,
# where a walk over the dead slots made each step O(m). A linked ``prev`` / ``next`` pair was
# priced here first (2026-10-27, ``rebuild_grown_local_triangulations`` 6.7 -> 6.1 ms) and
# declined for its extra scratch row; the mask needs none.
@wp.func
def ring_after(live: wp.vec2ul, i: wp.int32) -> wp.int32:
    # The first live slot above ``i`` (``-1`` for the first of all), ``-1`` when none.
    if i < 64:
        above = wp.uint64(0)
        if i >= 0:
            above = (live[0] >> wp.uint64(i)) >> wp.uint64(1)
        else:
            above = live[0]
        if above != wp.uint64(0):
            return i + 1 + lowest_bit64(above)
        if live[1] != wp.uint64(0):
            return 64 + lowest_bit64(live[1])
        return wp.int32(-1)
    above = (live[1] >> wp.uint64(i - 64)) >> wp.uint64(1)
    if above != wp.uint64(0):
        return i + 1 + lowest_bit64(above)
    return wp.int32(-1)


@wp.func
def ring_before(live: wp.vec2ul, i: wp.int32) -> wp.int32:
    # The last live slot below ``i`` (``128`` for the last of all), ``-1`` when none.
    if i >= 64:
        below = live[1]
        if i < 128:
            below = live[1] & ((wp.uint64(1) << wp.uint64(i - 64)) - wp.uint64(1))
        if below != wp.uint64(0):
            return 64 + highest_bit64(below)
        if live[0] != wp.uint64(0):
            return highest_bit64(live[0])
        return wp.int32(-1)
    below = live[0] & ((wp.uint64(1) << wp.uint64(i)) - wp.uint64(1))
    if below != wp.uint64(0):
        return highest_bit64(below)
    return wp.int32(-1)


@wp.func
def cycle_next(live: wp.vec2ul, i: wp.int32) -> wp.int32:
    # The live slot after ``i`` in the ring, wrapping; ``i`` when no other is live.
    after = ring_after(live, i)
    if after < 0:
        after = ring_after(live, wp.int32(-1))
    return wp.where(after >= 0, after, i)


@wp.func
def cycle_prev(live: wp.vec2ul, i: wp.int32) -> wp.int32:
    # The live slot before ``i`` in the ring, wrapping; ``i`` when no other is live.
    before = ring_before(live, i)
    if before < 0:
        before = ring_before(live, wp.int32(128))
    return wp.where(before >= 0, before, i)


@wp.func
def ring_cleared(live: wp.vec2ul, i: wp.int32) -> wp.vec2ul:
    # ``live`` with slot ``i`` removed.
    if i < 64:
        return wp.vec2ul(live[0] & ~(wp.uint64(1) << wp.uint64(i)), live[1])
    return wp.vec2ul(live[0], live[1] & ~(wp.uint64(1) << wp.uint64(i - 64)))


@wp.func
def ring_of(m: wp.int32) -> wp.vec2ul:
    # Slots ``0 .. m - 1`` live (``m <= 128``).
    low = wp.min(m, 64)
    high = wp.max(m - 64, 0)
    word0 = ~wp.uint64(0)
    if low < 64:
        word0 = (wp.uint64(1) << wp.uint64(low)) - wp.uint64(1)
    word1 = ~wp.uint64(0)
    if high < 64:
        word1 = (wp.uint64(1) << wp.uint64(high)) - wp.uint64(1)
    return wp.vec2ul(word0, word1)


# --------------------------------------------------------------------------------------
# Fan edge-removal weight: the priority with which a fan edge is dropped
# --------------------------------------------------------------------------------------
@wp.func
def edge_removal_weight(
    center: wp.int32,
    i: wp.int32,
    live: wp.vec2ul,
    border: wp.int32,
    crit_angle: wp.float32,
    normalizer_sq: wp.float32,
    nbr: wp.array[wp.int32],
    ang: wp.array[wp.float32],
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    oriented: wp.int32,
) -> wp.vec2:
    # Returns (weight, stable) with stable encoded as result[1] > 0.5.
    stable = wp.vec2(0.0, 1.0)
    prev = cycle_prev(live, i)
    nxt = cycle_next(live, i)

    a = points[center]
    n_center = normals[center]

    # --- boundary-edge handling ---
    if border >= 0 and (nbr[i] == border or nbr[prev] == border):
        next_el = nbr[prev] == border
        if next_el:
            prev_ind = i
            next_ind = nxt
            other_id = nxt
        else:
            prev_ind = prev
            next_ind = i
            other_id = prev
        length_sq = wp.length_sq(a - points[nbr[i]])
        other_length_sq = wp.length_sq(a - points[nbr[other_id]])
        if length_sq < other_length_sq:
            return stable
        bb = points[nbr[prev_ind]]
        cc = points[nbr[next_ind]]
        if triangle_aspect_ratio(a, bb, cc) <= CRITICAL_ASPECT_RATIO:
            return stable
        return wp.vec2(FLOAT32_INF_CONSTANT, 0.0)

    # --- interior-edge handling ---
    dif_angle = ang[nxt] - ang[prev]
    if dif_angle < 0.0:
        dif_angle += TWO_PI
    if dif_angle > PI:
        return stable  # removing this edge would leave an angle > pi

    av = center
    bv = nbr[nxt]
    cv = nbr[i]
    dv = nbr[prev]
    b = points[bv]
    c = points[cv]
    d = points[dv]
    ab = b - a
    ac = c - a
    ad = d - a

    ac_length_sq = wp.length_sq(ac)
    if (
        ac_length_sq > wp.length_sq(ab) and triangle_aspect_ratio(a, b, c) > CRITICAL_ASPECT_RATIO
    ) or (
        ac_length_sq > wp.length_sq(ad) and triangle_aspect_ratio(a, c, d) > CRITICAL_ASPECT_RATIO
    ):
        # degenerate triangle, longest edge -> remove as fast as possible
        return wp.vec2(FLOAT32_INF_CONSTANT, 0.0)

    # flip possibility: trusted normals allow a flip across a fold, else require convexity.
    # An unoriented normal's sign is arbitrary, so a fan reads it on its center's side: within
    # one fan the normals then agree as trusted ones would, and the fans' windings, which may
    # disagree between centers, are made consistent on the assembled mesh.
    c_norm = normals[cv]
    if oriented == NORMALS_UNORIENTED and wp.dot(n_center, c_norm) < 0.0:
        c_norm = -c_norm
    flip = False
    if wp.dot(n_center, c_norm) < 0.0:
        flip = True
    else:
        flip = is_unfold_quadrangle_convex(a, b, c, d)
    if not flip:
        return stable

    # Empty-circumcircle (Delone) profit of flipping diagonal AC to BD: the metrics of
    # ``predicates.delone_metrics``, over vertex indices instead of positions, so that each triangle
    # is rounded by its vertex set. A quad grid's two diagonals tie exactly, and the rounded
    # profit's sign then picks one: in ring order that sign follows the center normal's (the ring
    # runs the other way round under a flipped one), so two fans differing in it chose different
    # diagonals and agreed on no triangle.
    metric_ac = wp.max(
        circumcircle_diameter_sq_of(points, av, cv, dv),
        circumcircle_diameter_sq_of(points, cv, av, bv),
    )
    metric_bd = wp.max(
        circumcircle_diameter_sq_of(points, bv, dv, av),
        circumcircle_diameter_sq_of(points, dv, bv, cv),
    )
    delone_prof = metric_ac - metric_bd
    if delone_prof == 0.0 and wp.min(av, cv) > wp.min(bv, dv):
        delone_prof = -1.0
    # Dihedral angle across edge AC minus the critical angle.
    angle_prof = vector_angle(wp.cross(ab, ac), wp.cross(ac, ad)) - crit_angle
    if delone_prof < 0.0 and angle_prof <= 0.0:
        return stable

    weight = 0.0
    if delone_prof > 0.0:
        weight += delone_prof / normalizer_sq
    if angle_prof > 0.0:
        weight += angle_prof

    # ``ac_length_sq`` is already the squared norm of ``ac`` (computed above for the aspect-ratio
    # guard), so its square root is ``norm_val`` -- no need for a second length computation.
    norm_val = wp.sqrt(ac_length_sq)
    if norm_val == 0.0:
        return wp.vec2(FLOAT32_INF_CONSTANT, 0.0)
    plane_dist = wp.abs(wp.dot(n_center, ac))
    weight += plane_dist / norm_val

    # trusted-normal agreement bonuses
    weight += 5.0 * (1.0 - wp.dot(n_center, c_norm))
    tri_norm = wp.normalize(wp.cross(ab, ac) + wp.cross(ac, ad))
    tri_norm_weight = wp.dot(tri_norm, c_norm)
    if tri_norm_weight < 0.0:
        return wp.vec2(FLOAT32_INF_CONSTANT, 0.0)
    weight += 5.0 * (1.0 - tri_norm_weight)

    return wp.vec2(weight, 0.0)


# --------------------------------------------------------------------------------------
# Local fan triangulation: a Boissonnat-style fan about each point, greedily optimized
# --------------------------------------------------------------------------------------
@wp.func
def search_radius(
    neighbor_dist: wp.array2d[wp.float32], row: wp.int32, radius: wp.float32
) -> wp.float32:
    # The radius a fan's neighbours were searched in: the given radius,
    # or the distance to the farthest neighbour found (the ``k``-th nearest).
    if radius > 0.0:
        return radius
    farthest = wp.float32(0.0)
    for i in range(neighbor_dist.shape[1]):
        d = neighbor_dist[row, i]
        if is_positive_finite(d):
            farthest = wp.max(farthest, d)
    return farthest


@wp.func
def grown_radius(
    a: wp.vec3,
    points: wp.array[wp.vec3],
    nbr: wp.array[wp.int32],
    m: wp.int32,
    ring: wp.vec2ul,
    live: wp.int32,
    border: wp.int32,
    base_radius: wp.float32,
) -> wp.float32:
    # The automatic radius increase of the local triangulation: the radius an optimized
    # fan centred at ``a`` searches its neighbours again in, zero when it keeps ``base_radius``. A
    # fan with a border, or fewer than two live neighbours, doubles it; any other grows to the
    # farthest reach of its triangles' circumcircles, since a point
    # inside one of them would make the fan not Delaunay, capped at the double.
    doubled_radius = base_radius + base_radius
    reach = doubled_radius
    if live >= 2 and border < 0:
        reach = wp.float32(0.0)
        for i in range(m):
            if nbr[i] < 0:
                continue
            nxt = cycle_next(ring, i)
            b = points[nbr[i]]
            c = points[nbr[nxt]]
            diameter_sq = circumcircle_diameter_sq(a, b, c)
            if reach * reach >= diameter_sq:
                continue
            center = circumcircle_center(b - a, c - a)
            reach = wp.max(reach, wp.length(center) + 0.5 * wp.sqrt(diameter_sq))
        reach = wp.min(reach, doubled_radius)
    return wp.where(reach > base_radius, reach, wp.float32(0.0))


@wp.func
def local_fan(
    v: wp.int32,
    row: wp.int32,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    neighbor_dist: wp.array2d[wp.float32],
    radius: wp.float32,
    crit_angle: wp.float32,
    boundary_angle: wp.float32,
    oriented: wp.int32,
    nbr: wp.array[wp.int32],
    ang: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    capacity: wp.int32,
    out_tris: wp.array3d[wp.int32],
) -> tuple[wp.int32, wp.float32]:
    # Point ``v``'s fan over the neighbours in row ``row`` of the neighbour table that lie within
    # ``radius`` (any distance when it is zero), into ``out_tris[v, 0 : count]``, with ``nbr``,
    # ``ang`` and ``weights`` the caller's ``capacity``-slot scratch rows. Returns the triangle
    # count and the radius the automatic radius increase grows this fan's search to
    # (``grown_radius``), or zero when it would not grow.
    k = neighbor_idx.shape[1]
    cap = out_tris.shape[1]
    base_radius = search_radius(neighbor_dist, row, radius)

    a = points[v]
    n_center = normals[v]

    # --- gather + filter neighbours ---
    # A constructor call -- wp.int32(...) / wp.float32(...) -- declares a mutable Warp dynamic
    # variable; a bare literal is a compile-time constant that freezes the enclosing loop
    # (the fan count stays zero -> no faces). The constructor is what matters, not which spelling
    # of it: the older int()/float() forms are the same builtins under a different name.
    m = wp.int32(0)
    for i in range(k):
        if m >= capacity:
            # Silent truncation, not a check: this file cannot itself raise
            # if the caller's ``max_neighbours`` violated the module-level invariant. The wrapper's
            # ``max_neighbours > MAX_NEIGHBOURS`` guard is what makes this branch unreachable at
            # the public entry point; a direct launch of the kernels bypasses it.
            break
        nb = neighbor_idx[row, i]
        if nb < 0 or nb == v:
            continue
        if radius > 0.0 and neighbor_dist[row, i] > radius:
            continue
        pn = points[nb]
        if pn[0] == a[0] and pn[1] == a[1] and pn[2] == a[2]:
            continue  # coincident with center
        # Only an oriented normal can oppose the center's: an unoriented one is read on its side.
        if oriented == NORMALS_ORIENTED and wp.dot(n_center, normals[nb]) < NORMAL_FILTER_DOT:
            continue
        nbr[m] = nb
        m += 1

    # A fan with a border, or with fewer than two neighbours, searches again in twice its radius.
    doubled_radius = base_radius + base_radius
    if m < 2:
        return wp.int32(0), doubled_radius

    # --- tangent-plane basis (project neighbours onto plane through center) ---
    base = wp.vec3(0.0, 0.0, 0.0)
    normalizer_sq = wp.float32(0.0)
    for i in range(m):
        d = points[nbr[i]] - a
        pv = project_out_normal(d, n_center)
        if normalizer_sq <= 0.0:
            base = pv
            normalizer_sq = wp.length_sq(pv)
    if normalizer_sq <= 0.0:
        normalizer_sq = 1.0
    base = wp.normalize(base)  # zero-length base normalizes to the zero vector (Warp kEps == 0)

    # --- polar angle of each neighbour around the center in the tangent plane ---
    for i in range(m):
        d = points[nbr[i]] - a
        pv = project_out_normal(d, n_center)
        if wp.length_sq(pv) > 0.0:
            vec = wp.normalize(pv)
        else:
            vec = base
        cp = wp.cross(vec, base)
        # wp.sign is -1 below zero and +1 otherwise, matching the guard this replaces.
        s = wp.sign(wp.dot(cp, n_center))
        ang[i] = wp.atan2(s * wp.length(cp), wp.dot(vec, base))

    # --- sort neighbours by angle (selection sort; m <= MAX_NEIGHBOURS) ---
    for i in range(m):
        mn = i
        for j in range(i + 1, m):
            if ang[j] < ang[mn]:
                mn = j
        if mn != i:
            ta = ang[i]
            ang[i] = ang[mn]
            ang[mn] = ta
            tn = nbr[i]
            nbr[i] = nbr[mn]
            nbr[mn] = tn

    # --- boundary detection: angular gaps wider than boundary_angle ---
    border = wp.int32(-1)
    gap_count = wp.int32(0)
    for i in range(m):
        if i + 1 < m:
            diff = ang[i + 1] - ang[i]
        else:
            diff = ang[0] + TWO_PI - ang[i]
        if diff > boundary_angle:
            gap_count += 1
            if border < 0:
                border = nbr[i]
    if gap_count > 1:
        # Two or more disjoint gaps: this point sits between separate regions of the cloud (a thin
        # bridge/peninsula, or a point equidistant from two disjoint holes). `border` can only ever
        # mark one gap, so the others would read as ordinary interior edges below, and a spurious
        # triangle could bridge the two disconnected regions across an unregistered gap. Rather than
        # guess which one to keep, this point's fan contributes no triangle this round -- a real fix
        # needs the fan to carry more than one boundary marker (or split into multiple arcs), which
        # is a redesign of the boundary representation this function does not attempt. Leaving a
        # point untriangulated is an accepted outcome elsewhere in the reconstruction pipeline (a
        # confirmed triangle needs two of its three vertices' fans to agree, so no single point's
        # fan is required to succeed), and `crit_hole_length` fills the small holes this leaves.
        # Its gaps are borders, so it searches again in twice its radius, as a one-gap fan does.
        return wp.int32(0), doubled_radius

    # --- greedy fan optimisation (linear-scan replacement of the priority queue) ---
    # A slot's weight reads only the slot, its live neighbours on either side and ``border``, so a
    # removal changes exactly the weights of the two slots beside it (``border`` moves only onto
    # the one before it): the weights are cached and those two formed again, which takes the loop
    # from ``m`` weights a step to two. They are formed ahead of the scan for the best slot, not in
    # it as the scan reaches them: a warp's fans hold their two slots at different places, so in
    # the scan the weight, which is most of the kernel, ran at nearly every slot for some lane.
    # One call site computes every weight, so a slot's value does not depend on when it was formed.
    current = m  # inherits m's dynamic-variable type (m is already mutable)
    live = ring_of(m)
    changed = wp.vec2i(0, 0)
    n_changed = m  # every slot on the first step, ``changed`` after it
    for step in range(m):
        for c in range(n_changed):
            i = c
            if step > 0:
                i = changed[c]
            res = edge_removal_weight(
                v, i, live, border, crit_angle, normalizer_sq, nbr, ang, points, normals, oriented
            )
            weights[i] = wp.where(res[1] > 0.5, FAN_WEIGHT_STABLE, res[0])
        best_w = wp.float32(-FLOAT32_INF_CONSTANT)  # the constructor keeps this mutable
        best_pos = wp.int32(-1)
        for i in range(m):
            if weights[i] == FAN_WEIGHT_STABLE:
                continue  # stable, or removed already
            update_argmax(best_w, best_pos, weights[i], i)
        if best_pos < 0:
            break
        old = nbr[best_pos]
        prv = cycle_prev(live, best_pos)
        nbr[best_pos] = -1
        weights[best_pos] = FAN_WEIGHT_STABLE
        live = ring_cleared(live, best_pos)
        current -= 1
        if old == border:
            border = nbr[prv]
        if current < 2:
            for i in range(m):
                nbr[i] = -1
            live = wp.vec2ul(wp.uint64(0), wp.uint64(0))
            break
        changed = wp.vec2i(prv, cycle_next(live, prv))
        n_changed = 2

    # --- emit fan triangles between consecutive surviving neighbours ---
    slot = wp.int32(0)
    for i in range(m):
        if nbr[i] < 0:
            continue
        if border >= 0 and nbr[i] == border:
            continue  # boundary gap: no triangle here
        nxt = cycle_next(live, i)
        if nxt == i:
            continue
        if border < 0 and nbr[i] > nbr[nxt] and cycle_prev(live, i) == nxt:
            # No boundary gap and exactly two live neighbours remain: the ring is a 2-cycle, so
            # ``prev(i) == next(i)`` and this wedge and (nxt, i)'s wedge describe the identical
            # triangle (there is no third live neighbour to make them distinct). Emit it once, from
            # the lower-indexed neighbour, rather than writing it twice.
            continue
        bidx = nbr[i]
        cidx = nbr[nxt]
        pb = points[bidx]
        pc = points[cidx]
        # orient so the face normal agrees with the center normal
        if wp.dot(wp.cross(pb - a, pc - a), n_center) < 0.0:
            bidx, cidx = cidx, bidx
        if slot < cap:
            out_tris[v, slot, 0] = v
            out_tris[v, slot, 1] = bidx
            out_tris[v, slot, 2] = cidx
            slot += 1
    return slot, grown_radius(a, points, nbr, m, live, current, border, base_radius)


@wp.kernel(enable_backward=False)
def build_local_triangulations(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    neighbor_dist: wp.array2d[wp.float32],
    radius: wp.float32,
    crit_angle: wp.float32,
    boundary_angle: wp.float32,
    oriented: wp.int32,
    out_tris: wp.array3d[wp.int32],
    out_counts: wp.array[wp.int32],
    out_grown_radius: wp.array[wp.float32],
    out_grown_flags: wp.array[wp.int32],
) -> None:
    # Point ``v``'s fan fills ``out_tris[v, 0 : out_counts[v]]`` contiguously, so the emitted
    # candidates are addressed by a scan of ``n`` counts rather than a compaction of an ``(n, k)``
    # mask. Every point reports a count, and the radius its fan grows to (zero when it does not),
    # which [`rebuild_grown_local_triangulations`] rebuilds it from, with its ``0`` / ``1`` flag
    # for the compaction of the grown points. The two kernels run one fan body, ``local_fan``, and
    # differ in their neighbour rows, their scratch size and their radius.
    v = wp.int32(wp.tid())

    # Both rows stay ``wp.zeros`` rather than becoming ``wp.types.vector(length=MAX_NEIGHBOURS)``
    # register rows: every access below is a *runtime* index (the gather cursor, the selection
    # sort's ``mn``, the fan scan's ``i``), which spills a vector to local memory anyway, and
    # ``edge_removal_weight`` / ``cycle_prev`` / ``cycle_next`` take them as ``wp.array``, so the
    # vector form would additionally need ``wp.ref`` variants of all three. Measured on the clean
    # case of the same class -- ``algorithms/ball_pivoting.seed_triangles``, one 64-wide row with no
    # helper passing -- the register row gives nothing end to end, so there is no gain to trade that
    # complexity for.
    #
    # And ``wp.fixedarray`` is not a third option: its own docstring says it is "only used during
    # codegen, and for type hints" -- it *is* the codegen type of a kernel-scope ``wp.zeros``.
    nbr = wp.zeros(shape=MAX_NEIGHBOURS, dtype=wp.int32)
    ang = wp.zeros(shape=MAX_NEIGHBOURS, dtype=wp.float32)
    weights = wp.zeros(shape=MAX_NEIGHBOURS, dtype=wp.float32)
    count, grown = local_fan(
        v,
        v,
        points,
        normals,
        neighbor_idx,
        neighbor_dist,
        radius,
        crit_angle,
        boundary_angle,
        oriented,
        nbr,
        ang,
        weights,
        wp.int32(MAX_NEIGHBOURS),
        out_tris,
    )
    out_counts[v] = count
    out_grown_radius[v] = grown
    out_grown_flags[v] = wp.where(grown != 0.0, wp.int32(1), wp.int32(0))


@wp.kernel
def grown_query_radii(
    grown_points: wp.array[wp.int32],
    grown_radii: wp.array[wp.float32],
    out_radii: wp.array[wp.float32],
) -> None:
    # Each grown fan's neighbour search stops one float above its own grown radius (whatever the
    # walk's boundary test): the rows agree inside the radius with any wider search's, and the
    # fan reads nothing past it.
    i = wp.int32(wp.tid())
    out_radii[i] = next_up(grown_radii[grown_points[i]])


@wp.kernel(enable_backward=False)
def rebuild_grown_local_triangulations(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    grown_points: wp.array[wp.int32],
    grown_radii: wp.array[wp.float32],
    neighbor_idx: wp.array2d[wp.int32],
    neighbor_dist: wp.array2d[wp.float32],
    crit_angle: wp.float32,
    boundary_angle: wp.float32,
    oriented: wp.int32,
    lanes: wp.int32,
    out_tris: wp.array3d[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # The second fan of a point whose first one grew its radius: the same ``local_fan`` over row
    # ``t`` of the grown neighbour table, cut at the grown radius, into the point's own slots.
    # Launched with ``lanes`` threads a fan, of which the first does the work: when the fans are
    # few their serial optimizations, which take different paths, would run one after the other
    # in a warp of fans.
    t = walk_item(wp.int32(wp.tid()), lanes)
    if t < 0:
        return
    v = grown_points[t]
    nbr = wp.zeros(shape=GROWN_NEIGHBOURS, dtype=wp.int32)
    ang = wp.zeros(shape=GROWN_NEIGHBOURS, dtype=wp.float32)
    weights = wp.zeros(shape=GROWN_NEIGHBOURS, dtype=wp.float32)
    count, _grown = local_fan(
        v,
        t,
        points,
        normals,
        neighbor_idx,
        neighbor_dist,
        grown_radii[v],
        crit_angle,
        boundary_angle,
        oriented,
        nbr,
        ang,
        weights,
        wp.int32(GROWN_NEIGHBOURS),
        out_tris,
    )
    out_counts[v] = count


@wp.func
def fan_row_index(
    inclusive_counts: wp.array[wp.int32], fan_width: wp.int32, slot: wp.int32
) -> wp.int32:
    # The packed row of fan slot ``slot`` (``v * fan_width + j``): its fan's first row plus ``j``.
    v = slot // fan_width
    start, _count = scanned_count(inclusive_counts, v)
    return start + slot - v * fan_width


@wp.func
def fan_row(
    rows: wp.array2d[wp.int32],
    inclusive_counts: wp.array[wp.int32],
    fan_width: wp.int32,
    slot: wp.int32,
) -> wp.vec3i:
    # Fan slot ``slot``'s triangle, read from the packed fans (``array.pack_padded_rows``).
    r = fan_row_index(inclusive_counts, fan_width, slot)
    return wp.vec3i(rows[r, 0], rows[r, 1], rows[r, 2])


@wp.kernel
def candidate_triangle_keys(
    rows: wp.array2d[wp.int32],
    inclusive_counts: wp.array[wp.int32],
    fan_width: wp.int32,
    radix: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_slots: wp.array[wp.int32],
) -> None:
    # Launched over ``(n, k)``: fan slot ``(v, j)`` below point ``v``'s count writes, at its packed
    # position, the unoriented key of its triangle (``array.pack_triangle_key``, the mixed radix
    # ``grouping.hash_indices_rows`` uses, so keys order and collide exactly as that function's
    # would) -- and its flat slot ``v * k + j`` as the sort payload. Slots ascend within
    # the packed order, so a stable sort keeps the lowest slot first in every run of equal keys.
    v, j = wp.tid()
    start, count = scanned_count(inclusive_counts, v)
    if j >= count:
        return
    r = start + j
    out_keys[r] = pack_triangle_key(rows[r, 0], rows[r, 1], rows[r, 2], radix)
    out_slots[r] = v * fan_width + j


# --------------------------------------------------------------------------------------
# Oriented candidate classes and the contested regions of the serial builder
# --------------------------------------------------------------------------------------
# A triangle three fans agree on in one winding, or two; ``classify_oriented_repeats``' codes.
REPEAT_NONE = wp.int32(0)
REPEAT_THREE = wp.int32(1)
REPEAT_TWO = wp.int32(2)
# A vertex no seed reaches within the rings grown so far.
FAR_FROM_SEEDS = wp.int32(2147483647)


@wp.func
def winding_flipped(a: wp.int32, b: wp.int32, c: wp.int32) -> wp.bool:
    # Whether sorting ``(a, b, c)`` takes an odd number of swaps, the
    # test of a fan triangle's winding against its sorted triple.
    flipped = wp.bool(False)
    if a > b:
        flipped = not flipped
        a, b = b, a
    if a > c:
        flipped = not flipped
        a, c = c, a
    if b > c:
        flipped = not flipped
    return flipped


# --------------------------------------------------------------------------------------
# Orienting unoriented fans: a flood from the farthest points, in rounds
#
# The reference visits the points one at a time, the next always the fan its visited neighbours
# decide by the widest margin. Where no two fans that share a triangle conflict, the result does
# not depend on that order: every fan of a component ends consistent with the component's first,
# and the first follows the same rule here (no positive margin: the largest touched fan, else the
# farthest point). Where fans conflict the order places the seams, and the rounds approach it by
# deciding only the fans the visited ones support by a margin of at least ``min(top, 3)``. A round
# is four launches: the votes, one thread a fan row (``count_flood_votes``); each fan's majority
# and margin, and the candidate seeds (``settle_flood_fans``); the visits
# (``choose_flood_visits``) and their neighbours, one thread a row (``spread_flood_visits``). Inert
# fans, which share no triangle, are seeded together: the reference visits them one at a time
# ahead of the next fan that shares one, and their windings decide nothing (their touches can, in
# principle, hand that fan's component a different first fan; no measured cloud showed it).
# --------------------------------------------------------------------------------------
@wp.func
def flood_code(
    sorted_slots: wp.array[wp.int32],
    rows: wp.array2d[wp.int32],
    inclusive_counts: wp.array[wp.int32],
    fan_width: wp.int32,
    i: wp.int32,
) -> wp.int32:
    # Sorted candidate ``i``'s code: twice its fan plus its row's winding against the sorted triple.
    slot = sorted_slots[i]
    packed = fan_row_index(inclusive_counts, fan_width, slot)
    wound = winding_flipped(rows[packed, 0], rows[packed, 1], rows[packed, 2])
    return 2 * (slot // fan_width) + wp.where(wound, 1, 0)


@wp.kernel
def pack_flood_candidates(
    sorted_keys: wp.array[wp.uint64],
    sorted_slots: wp.array[wp.int32],
    rows: wp.array2d[wp.int32],
    inclusive_counts: wp.array[wp.int32],
    fan_width: wp.int32,
    out_codes: wp.array[wp.vec3i],
) -> None:
    # The flood's candidate table, over sorted position ``i``, beside the packed fans ``rows`` (a
    # fan's triangles contiguous, its center in column 0): at each fan slot's packed position its
    # code (``flood_code``), then the codes of the other fans carrying the same triangle (at most
    # its two other corners', ``-1`` past them), read off the run of equal unoriented keys. A vote
    # then reads one vector, not the run or the partners' rows.
    i = wp.int32(wp.tid())
    packed = fan_row_index(inclusive_counts, fan_width, sorted_slots[i])
    codes = wp.vec3i(flood_code(sorted_slots, rows, inclusive_counts, fan_width, i), -1, -1)
    first = i
    while not sorted_run_start(sorted_keys, first):
        first -= 1
    found = wp.int32(1)
    j = first
    while j < sorted_slots.shape[0] and found < 3:
        if j != first and sorted_run_start(sorted_keys, j):
            break
        if j != i:
            codes[found] = flood_code(sorted_slots, rows, inclusive_counts, fan_width, j)
            found += 1
        j += 1
    out_codes[packed] = codes


# The flood decides in bulk every fan whose margin reaches ``min(top, FLOOD_BULK_MARGIN)``, ``top``
# the largest margin of the round: a fan decided on one neighbour's two votes copies that
# neighbour's errors, and waiting for a third vote keeps the seams near the serial flood's.
FLOOD_BULK_MARGIN = wp.int32(3)
# The flood's state words: the cursor into the farthest-first order, the going flag (``1`` until
# no fan is left, the condition of the round loop), the first unvisited position past the cursor
# (CUDA, arriving the order's length), then per round parity a slot of the round's largest margin,
# its largest touched fan that shares a triangle (the seed), its frontier's count and its largest
# touched inert fan (one that shares no triangle with any other).
FLOOD_CURSOR = 0
FLOOD_GOING = 1
FLOOD_FARTHEST = 2
FLOOD_SLOTS = 3
FLOOD_SLOT_WORDS = 4
# Past the two slots, the fans a round's visits turned stale (counted for ``flood_narrow_rounds``).
FLOOD_STALE_COUNT = 11
FLOOD_TOP = 0
FLOOD_SEED = 1
FLOOD_COUNT = 2
FLOOD_INERT = 3

# The seed priority of a point: its squared distance from ``center`` less ``limit``, each product
# and sum rounded on its own (no FMA contraction on CUDA), summed ``x``, ``y``, ``z``, so both
# devices order the points alike.
_UNFUSED_FARTHEST_PRIORITY = """
#if defined(__CUDA_ARCH__)
float x = __fsub_rn(p[0], center[0]);
float y = __fsub_rn(p[1], center[1]);
float z = __fsub_rn(p[2], center[2]);
return __fsub_rn(__fadd_rn(__fadd_rn(__fmul_rn(x, x), __fmul_rn(y, y)), __fmul_rn(z, z)), limit);
#else
float x = p[0] - center[0];
float y = p[1] - center[1];
float z = p[2] - center[2];
float xx = x * x;
float yy = y * y;
float zz = z * z;
float xy = xx + yy;
float sum = xy + zz;
return sum - limit;
#endif
"""


@wp.func_native(_UNFUSED_FARTHEST_PRIORITY)
def unfused_farthest_priority(p: wp.vec3, center: wp.vec3, limit: wp.float32) -> wp.float32: ...


@wp.kernel
def start_fan_flood(
    points: wp.array[wp.vec3],
    rows: wp.array2d[wp.int32],
    inclusive_counts: wp.array[wp.int32],
    codes: wp.array[wp.vec3i],
    center: wp.vec3,
    max_distance_sq: wp.float32,
    out_flipped: wp.array[wp.int32],
    out_visited: wp.array[wp.int32],
    out_touched: wp.array[wp.int32],
    out_inert: wp.array[wp.int32],
    out_margin: wp.array[wp.int32],
    out_far_keys: wp.array[wp.uint64],
    out_far_order: wp.array[wp.int32],
) -> None:
    # Fan ``v`` faces away from ``center`` by a majority of its triangles (the exact sign of each
    # triangle's normal against the direction from ``center``), is flagged inert when no other fan
    # carries any of its triangles (its winding then decides nothing), and gets its key in the
    # farthest-first seed order: the priority's ordered bits above the index, complemented so that
    # an ascending sort puts the largest first, an empty fan last. An empty fan starts visited,
    # and every fan unweighed (margin ``0``).
    v = wp.int32(wp.tid())
    start, count = scanned_count(inclusive_counts, v)
    pv = points[v]
    balance = wp.int32(0)
    inert = wp.int32(1)
    for j in range(count):
        row = start + j
        # ``dot(pv - center, (pb - pv) x (pc - pv))`` is ``-det(pb - pv, pc - pv, center - pv)``.
        balance -= orient3d_sign_f32(pv, points[rows[row, 1]], points[rows[row, 2]], center)
        if codes[row][1] >= 0:
            inert = 0
    out_inert[v] = inert
    out_margin[v] = 0
    out_flipped[v] = wp.where(balance < 0, 1, 0)
    out_visited[v] = wp.where(count == 0, 1, 0)
    out_touched[v] = 0
    key = ~wp.uint64(0)
    if count > 0:
        priority = unfused_farthest_priority(pv, center, max_distance_sq)
        key = ~((wp.uint64(ordered_float_bits(priority)) << wp.uint64(32)) | wp.uint64(v))
    out_far_keys[v] = key
    out_far_order[v] = v


@wp.func
def vote_fan_row(
    u: wp.int32,
    j: wp.int32,
    inclusive_counts: wp.array[wp.int32],
    codes: wp.array[wp.vec3i],
    visited: wp.array[wp.int32],
    flipped: wp.array[wp.int32],
    votes: wp.array[wp.int32],
):
    # Row ``j`` of fan ``u``'s vote counted into ``votes``; a slot past the fan's rows votes
    # nothing. The visited fans carrying the row's triangle vote ``0`` to keep the fan's winding,
    # ``1`` to flip it, and nothing when none carries it or they disagree.
    start, count = scanned_count(inclusive_counts, u)
    if j < count:
        row_codes = codes[start + j]
        same = wp.int32(0)
        opposite = wp.int32(0)
        for t in range(1, 3):
            code = row_codes[t]
            if code >= 0:
                w = code // 2
                if visited[w] != 0:
                    if (code % 2) != flipped[w]:
                        opposite += 1
                    else:
                        same += 1
        if (same > 0) != (opposite > 0):
            agreed = wp.where(same > 0, 0, 1)
            vote = wp.where(row_codes[0] % 2 == agreed, 0, 1)
            wp.atomic_add(votes, 2 * u + vote, 1)


@wp.func
def count_flood_votes_strided(
    first: wp.int32,
    inclusive_counts: wp.array[wp.int32],
    codes: wp.array[wp.vec3i],
    visited: wp.array[wp.int32],
    flipped: wp.array[wp.int32],
    stale: wp.array[wp.int32],
    frontier: wp.array[wp.int32],
    fan_width: wp.int32,
    far_order_length: wp.int32,
    slot: wp.int32,
    lanes: wp.int32,
    state: wp.array[wp.int32],
    votes: wp.array[wp.int32],
):
    # The votes on every stale frontier fan (one a visit has touched since it was last weighed),
    # one thread a row: the visited fans carrying a row's triangle, when they agree, vote to keep
    # the fan's winding (``votes[2 u]``) or to flip it (``votes[2 u + 1]``), arriving zero. The
    # ``lanes`` threads stride over the frontier's ``(fan, row)`` pairs, this one from ``first``.
    # As the round's first launch, thread 0 also resets the other parity's slot, which the
    # previous round alone read and this round's visits append to, and the farthest position,
    # which the previous round's visits alone read.
    base = FLOOD_SLOTS + FLOOD_SLOT_WORDS * slot
    if first == 0:
        other = FLOOD_SLOTS + FLOOD_SLOT_WORDS * (1 - slot)
        state[other + FLOOD_TOP] = 0
        state[other + FLOOD_SEED] = -1
        state[other + FLOOD_COUNT] = 0
        state[other + FLOOD_INERT] = -1
        state[FLOOD_FARTHEST] = far_order_length
        state[FLOOD_STALE_COUNT] = 0
    items = state[base + FLOOD_COUNT] * fan_width
    e = first
    while e < items:
        u = frontier[slot * visited.shape[0] + e // fan_width]
        j = e % fan_width
        e += lanes
        if visited[u] != 0 or stale[u] == 0:
            continue
        vote_fan_row(u, j, inclusive_counts, codes, visited, flipped, votes)


@wp.func
def reweigh_fan(
    u: wp.int32, flipped: wp.array[wp.int32], stale: wp.array[wp.int32], votes: wp.array[wp.int32]
) -> wp.int32:
    # Stale fan ``u`` turns to its votes' majority (a tie keeps its winding), its votes cleared and
    # its staleness with them; returns its margin, ``-1`` without votes.
    stale[u] = 0
    keep = votes[2 * u]
    flip = votes[2 * u + 1]
    votes[2 * u] = 0
    votes[2 * u + 1] = 0
    weight = wp.int32(-1)
    if keep + flip > 0:
        if flip > keep:
            flipped[u] = 1
        elif keep > flip:
            flipped[u] = 0
        weight = wp.abs(keep - flip)
    return weight


@wp.func
def find_farthest_unvisited(
    first: wp.int32,
    lanes: wp.int32,
    far_order: wp.array[wp.int32],
    visited: wp.array[wp.int32],
    state: wp.array[wp.int32],
):
    # CUDA: the first unvisited position of the farthest-first order past the cursor into the
    # state's ``FLOOD_FARTHEST`` (arriving the order's length), one ``atomic_min`` a warp, the
    # ``lanes`` threads striding from ``first``.
    position = state[FLOOD_CURSOR] + first
    while position < far_order.shape[0]:
        candidate = wp.int32(2147483647)
        if visited[far_order[position]] == 0:
            candidate = position
        found = warp_min_at_lead(candidate)
        if found < far_order.shape[0]:
            wp.atomic_min(state, FLOOD_FARTHEST, found)
        position += lanes
        # The found position only falls, so one below this thread's next ends its search.
        if position > state[FLOOD_FARTHEST]:
            break


@wp.func
def settle_flood_fans_strided(
    first: wp.int32,
    visited: wp.array[wp.int32],
    inert: wp.array[wp.int32],
    frontier: wp.array[wp.int32],
    far_order: wp.array[wp.int32],
    slot: wp.int32,
    lanes: wp.int32,
    flipped: wp.array[wp.int32],
    stale: wp.array[wp.int32],
    votes: wp.array[wp.int32],
    margin: wp.array[wp.int32],
    state: wp.array[wp.int32],
):
    # Every stale frontier fan turns to its votes' majority (a tie keeps its winding) and takes the
    # margin, ``-1`` without votes, its counts cleared; the others keep theirs, since only a visit
    # changes a fan's votes. The round's largest margin gathers in its state slot (arriving
    # ``0``), and its candidate seeds beside it, used only when no margin is positive: the largest
    # unvisited frontier fan (its votes, if any, tie) in the seed word, an inert one in the inert
    # word (both arriving ``-1``). Every frontier fan is unvisited when a round starts, so a round
    # touches none exactly when its frontier is empty; on CUDA such a round finds the first
    # unvisited position of the farthest-first order past the cursor (one ``atomic_min`` a warp),
    # which ``choose_flood_visits`` seeds from, and the CPU device walks the cursor there instead.
    # The ``lanes`` threads stride over the frontier, then over the order, this one from
    # ``first``.
    base = FLOOD_SLOTS + FLOOD_SLOT_WORDS * slot
    count = state[base + FLOOD_COUNT]
    i = first
    while i < count:
        u = frontier[slot * visited.shape[0] + i]
        i += lanes
        if visited[u] != 0:
            continue
        if stale[u] != 0:
            margin[u] = reweigh_fan(u, flipped, stale, votes)
        if margin[u] > 0:
            wp.atomic_max(state, base + FLOOD_TOP, margin[u])
        word = wp.where(inert[u] != 0, FLOOD_INERT, FLOOD_SEED)
        wp.atomic_max(state, base + word, u)
    if count > 0 or device_is_cpu() != 0:
        return
    find_farthest_unvisited(first, lanes, far_order, visited, state)


@wp.func
def append_frontier(
    state: wp.array[wp.int32],
    next_count: wp.int32,
    frontier: wp.array[wp.int32],
    at: wp.int32,
    u: wp.int32,
) -> None:
    frontier[at + append_slot(state, next_count)] = u


@wp.func
def touch_flood_neighbour(
    x: wp.int32,
    visited: wp.array[wp.int32],
    touched: wp.array[wp.int32],
    stale: wp.array[wp.int32],
    state: wp.array[wp.int32],
    next_count: wp.int32,
    frontier: wp.array[wp.int32],
    at: wp.int32,
) -> None:
    # A visited fan's neighbour ``x``: unvisited, it turns stale (counted in the state's
    # ``FLOOD_STALE_COUNT``), and joins the next frontier the first time any visit touches it.
    if visited[x] == 0:
        if wp.atomic_max(stale, x, 1) == 0:
            append_slot(state, FLOOD_STALE_COUNT)
        if wp.atomic_max(touched, x, 1) == 0:
            append_frontier(state, next_count, frontier, at, x)


@wp.func
def choose_flood_visits_strided(
    first: wp.int32,
    rows: wp.array2d[wp.int32],
    inclusive_counts: wp.array[wp.int32],
    margin: wp.array[wp.int32],
    inert: wp.array[wp.int32],
    far_order: wp.array[wp.int32],
    slot: wp.int32,
    lanes: wp.int32,
    state: wp.array[wp.int32],
    visited: wp.array[wp.int32],
    touched: wp.array[wp.int32],
    stale: wp.array[wp.int32],
    chosen: wp.array[wp.int32],
    frontier: wp.array[wp.int32],
):
    # The round's visits: every frontier fan whose margin reaches ``min(top, FLOOD_BULK_MARGIN)``;
    # with no positive margin, every inert frontier fan above the seed when there is one (the
    # reference visits them one by one before the seed, and their windings decide nothing), else
    # the seed, which a round no fan touches takes as the farthest unvisited fan: the first
    # unvisited position of the farthest-first order past the cursor, which
    # ``settle_flood_fans`` found on CUDA and the CPU device walks to. Thread 0 moves the cursor
    # there (visits only grow), and none left ends the flood. A visited fan's winding is final,
    # and ``chosen[i]`` marks frontier entry ``i``'s visit for ``spread_flood_visits``; an
    # undecided frontier fan carries over to the next frontier (``append_slot``, one atomic a
    # warp). Thread 0 visits a seed that is not on the frontier (the farthest point) and touches
    # its neighbours itself. The appends' order decides nothing: every decision is a fan's own, or
    # a maximum. The ``lanes`` threads stride over the frontier, this one from ``first``.
    n = visited.shape[0]
    base = FLOOD_SLOTS + FLOOD_SLOT_WORDS * slot
    next_count = FLOOD_SLOTS + FLOOD_SLOT_WORDS * (1 - slot) + FLOOD_COUNT
    at = (1 - slot) * n
    count = state[base + FLOOD_COUNT]
    top = state[base + FLOOD_TOP]
    seed = state[base + FLOOD_SEED]
    largest_inert = state[base + FLOOD_INERT]
    if top <= 0 and seed < 0 and largest_inert < 0:
        far = state[FLOOD_FARTHEST]
        if device_is_cpu() != 0:
            far = state[FLOOD_CURSOR]
            while far < far_order.shape[0]:
                if visited[far_order[far]] == 0:
                    break
                far += 1
        if far < far_order.shape[0]:
            seed = far_order[far]
        if first == 0:
            state[FLOOD_CURSOR] = far
            if far == far_order.shape[0]:
                state[FLOOD_GOING] = 0
    # The inert fans the reference would visit before the seed: every one above it at once.
    inert_batch = largest_inert > seed
    i = first
    if i == 0 and top <= 0 and not inert_batch and seed >= 0:
        if touched[seed] == 0:
            visited[seed] = 1
            start, fan_count = scanned_count(inclusive_counts, seed)
            for j in range(fan_count):
                for c in range(1, 3):
                    touch_flood_neighbour(
                        rows[start + j, c], visited, touched, stale, state, next_count, frontier, at
                    )
    while i < count:
        u = frontier[slot * n + i]
        visit = wp.bool(False)
        if visited[u] == 0:
            if top > 0:
                visit = margin[u] >= wp.min(top, FLOOD_BULK_MARGIN)
            elif inert_batch:
                visit = inert[u] != 0 and u > seed
            else:
                visit = u == seed
            if visit:
                visited[u] = 1
            else:
                append_frontier(state, next_count, frontier, at, u)
        chosen[i] = wp.where(visit, 1, 0)
        i += lanes


@wp.func
def spread_flood_visits_strided(
    first: wp.int32,
    rows: wp.array2d[wp.int32],
    inclusive_counts: wp.array[wp.int32],
    chosen: wp.array[wp.int32],
    fan_width: wp.int32,
    slot: wp.int32,
    lanes: wp.int32,
    state: wp.array[wp.int32],
    visited: wp.array[wp.int32],
    touched: wp.array[wp.int32],
    stale: wp.array[wp.int32],
    frontier: wp.array[wp.int32],
):
    # The neighbours of the round's visited frontier fans, one thread a row: each touched as
    # ``touch_flood_neighbour`` does. The ``lanes`` threads stride over the frontier's
    # ``(fan, row)`` pairs.
    n = visited.shape[0]
    base = FLOOD_SLOTS + FLOOD_SLOT_WORDS * slot
    next_count = FLOOD_SLOTS + FLOOD_SLOT_WORDS * (1 - slot) + FLOOD_COUNT
    at = (1 - slot) * n
    items = state[base + FLOOD_COUNT] * fan_width
    e = first
    while e < items:
        i = e // fan_width
        j = e % fan_width
        e += lanes
        if chosen[i] == 0:
            continue
        # The two other corners of row ``j`` of the visited fan; a slot past the fan's rows
        # touches nothing.
        row_start, row_count = scanned_count(inclusive_counts, frontier[slot * n + i])
        if j < row_count:
            for c in range(1, 3):
                touch_flood_neighbour(
                    rows[row_start + j, c], visited, touched, stale, state, next_count, frontier, at
                )


# The four flood kernels: each launch runs its ``@wp.func`` above in every lane, ``lanes`` of them
# striding from their thread index. ``flood_rounds_serial`` runs the same funcs, lane by lane, for
# the CPU device.
@wp.kernel
def count_flood_votes(
    inclusive_counts: wp.array[wp.int32],
    codes: wp.array[wp.vec3i],
    visited: wp.array[wp.int32],
    flipped: wp.array[wp.int32],
    stale: wp.array[wp.int32],
    frontier: wp.array[wp.int32],
    fan_width: wp.int32,
    far_order_length: wp.int32,
    slot: wp.int32,
    lanes: wp.int32,
    state: wp.array[wp.int32],
    votes: wp.array[wp.int32],
) -> None:
    count_flood_votes_strided(
        wp.int32(wp.tid()),
        inclusive_counts,
        codes,
        visited,
        flipped,
        stale,
        frontier,
        fan_width,
        far_order_length,
        slot,
        lanes,
        state,
        votes,
    )


@wp.kernel
def settle_flood_fans(
    visited: wp.array[wp.int32],
    inert: wp.array[wp.int32],
    frontier: wp.array[wp.int32],
    far_order: wp.array[wp.int32],
    slot: wp.int32,
    lanes: wp.int32,
    flipped: wp.array[wp.int32],
    stale: wp.array[wp.int32],
    votes: wp.array[wp.int32],
    margin: wp.array[wp.int32],
    state: wp.array[wp.int32],
) -> None:
    settle_flood_fans_strided(
        wp.int32(wp.tid()),
        visited,
        inert,
        frontier,
        far_order,
        slot,
        lanes,
        flipped,
        stale,
        votes,
        margin,
        state,
    )


@wp.kernel
def choose_flood_visits(
    rows: wp.array2d[wp.int32],
    inclusive_counts: wp.array[wp.int32],
    margin: wp.array[wp.int32],
    inert: wp.array[wp.int32],
    far_order: wp.array[wp.int32],
    slot: wp.int32,
    lanes: wp.int32,
    state: wp.array[wp.int32],
    visited: wp.array[wp.int32],
    touched: wp.array[wp.int32],
    stale: wp.array[wp.int32],
    chosen: wp.array[wp.int32],
    frontier: wp.array[wp.int32],
) -> None:
    choose_flood_visits_strided(
        wp.int32(wp.tid()),
        rows,
        inclusive_counts,
        margin,
        inert,
        far_order,
        slot,
        lanes,
        state,
        visited,
        touched,
        stale,
        chosen,
        frontier,
    )


@wp.kernel
def spread_flood_visits(
    rows: wp.array2d[wp.int32],
    inclusive_counts: wp.array[wp.int32],
    chosen: wp.array[wp.int32],
    fan_width: wp.int32,
    slot: wp.int32,
    lanes: wp.int32,
    state: wp.array[wp.int32],
    visited: wp.array[wp.int32],
    touched: wp.array[wp.int32],
    stale: wp.array[wp.int32],
    frontier: wp.array[wp.int32],
) -> None:
    spread_flood_visits_strided(
        wp.int32(wp.tid()),
        rows,
        inclusive_counts,
        chosen,
        fan_width,
        slot,
        lanes,
        state,
        visited,
        touched,
        stale,
        frontier,
    )


# ------------------------------------------------------------------------------------------
# The flood's narrow rounds, in one block (CUDA)
#
# Most rounds of a cloud whose fans conflict visit a few fans beside a wide frontier (dragon: 2 550
# of 3 226 rounds leave at most 128 fans to weigh), and the four launches cost such a round what
# they cost a wide one. ``flood_narrow_rounds`` runs them in one block, a barrier for each launch
# boundary, with work in the round's changes rather than its frontier:
#
# - the frontier is a list (``live``) that first touches append to and visits leave in place;
# - the stale fans are listed by the touches that turn them, two lists by round parity;
# - the positive margins of the unvisited live fans are counted by value (``hist``: the round's
#   largest is one warp's ballot) and listed by class (``margin_class``: 1, 2, or 3 and more).
#   The round that visits a class reads its list in full, visiting every fan in it whose margin
#   still reaches the round's threshold; a fan whose margin moves is listed again under its new
#   class, and the entry it leaves behind no longer matches;
# - a seeding round's largest touched and inert fans are the highest bits of two bitsets of the
#   unvisited live fans (``seeds``).
#
# The block enters at a pair's first round, from the slot-0 frontier, when the launches' last round
# left at most ``max_stale`` fans stale, and leaves at the first round that leaves more, compacting
# the unvisited live fans back into the slot-0 frontier: every decision is the launches' own, so
# the windings are theirs bit for bit. Measured against the launches alone (dragon, happy_buddha):
# the flood 0.68x and 0.63x; the steps, each against the one before: the lists and counts 0.85x
# (the frontier scanned twice a round in the block instead: 1.06x), the ballot 0.93x, the seed
# bitsets 0.92x and 0.84x (a scan of the live list compacting it), the touches' corners issued
# together 0.96x. Declined: a stale fan's votes counted by one thread in the weighing (1.10x),
# 512 lanes (1.02-1.13x), ``max_stale`` 64-256 within 2 % (512: 1.22x on bunny).
# ------------------------------------------------------------------------------------------
# The words of ``flood_narrow_rounds``' ``narrow`` table: the live list's length, its unvisited
# fans, the two stale lists' lengths (a round reads one, its touches fill the other), the visit
# list's length, the three class lists' lengths, a seeding round's largest touched and inert fan,
# and the highest word each seed set may hold.
NARROW_LIVE = 0
NARROW_UNVISITED = 1
NARROW_STALE = 2
NARROW_VISITS = 4
NARROW_CLASSES = 5
NARROW_SEED = 8
NARROW_INERT = 9
NARROW_SEED_HIGH = 10
NARROW_WORDS = 12

_WARP_HIGHEST_SET = """
#if defined(__CUDA_ARCH__)
const unsigned mask = __ballot_sync(0xffffffffu, flag != 0);
return mask == 0u ? -1 : 31 - __clz(mask);
#else
return flag != 0 ? 0 : -1;
#endif
"""


# The highest lane of a full, converged warp whose ``flag`` is set, ``-1`` for none.
@wp.func_native(_WARP_HIGHEST_SET)
def warp_highest_set(flag: wp.int32) -> wp.int32: ...


@wp.func
def largest_counted(hist: wp.array[wp.int32], lane: wp.int32) -> wp.int32:
    # The largest positive index of ``hist`` holding a positive count, ``0`` for none: a warp's
    # lanes read 32 counts at once from the top, every warp of the block alike.
    top = wp.int32(0)
    base = ((hist.shape[0] - 1) // 32) * 32
    while base >= 0:
        i = base + lane % 32
        count = hist[wp.min(i, hist.shape[0] - 1)]
        highest = warp_highest_set(wp.where(i < hist.shape[0] and i > 0 and count > 0, 1, 0))
        if highest >= 0:
            top = base + highest
            break
        base -= 32
    return top


@wp.func
def margin_class(weight: wp.int32) -> wp.int32:
    # The class list (``0``, ``1``, ``2``) of a positive margin: 1, 2, or ``FLOOD_BULK_MARGIN`` and
    # more, the classes a round's threshold ``min(top, FLOOD_BULK_MARGIN)`` tells apart.
    return wp.min(weight, FLOOD_BULK_MARGIN) - 1


@wp.func
def count_live_margin(
    u: wp.int32,
    weight: wp.int32,
    hist: wp.array[wp.int32],
    classes: wp.array[wp.int32],
    narrow: wp.array[wp.int32],
):
    # Unvisited live fan ``u``'s margin ``weight``, when positive, counted in ``hist`` and listed
    # under its class. One atomic a fan: ``append_slot`` would pool a warp's lanes into one class.
    # Declined (2026-11-13): the bins pooled over a warp's peers (``reduce.peer_counted_add``)
    # and each class's slots reserved by one atomic of the lanes sharing it (a ``__match_any_sync``
    # ``append_slot``) left unoriented ``triangulate_point_cloud`` at par (1.00-1.02x from
    # sphere_small to dragon, faces identical).
    if weight > 0:
        wp.atomic_add(hist, weight, 1)
        c = margin_class(weight)
        n = classes.shape[0] // 3
        classes[c * n + wp.atomic_add(narrow, NARROW_CLASSES + c, 1)] = u


_HIGHEST_BIT = """
#if defined(__CUDA_ARCH__)
return 31 - __clz(word);
#else
return 31 - __builtin_clz(word);
#endif
"""


# The highest set bit of a non-zero ``word``.
@wp.func_native(_HIGHEST_BIT)
def highest_bit(word: wp.uint32) -> wp.int32: ...


@wp.func
def add_seed(
    u: wp.int32, inert: wp.array[wp.int32], seeds: wp.array[wp.uint32], narrow: wp.array[wp.int32]
):
    # Unvisited live fan ``u`` into its seed set, ``seeds``' first half for a fan sharing a
    # triangle and its second for an inert one, raising that set's highest word.
    words = seeds.shape[0] // 2
    kind = wp.where(inert[u] != 0, 1, 0)
    wp.atomic_or(seeds, kind * words + (u >> 5), wp.uint32(1) << wp.uint32(u & 31))
    wp.atomic_max(narrow, NARROW_SEED_HIGH + kind, u >> 5)


@wp.func
def largest_seed(
    seeds: wp.array[wp.uint32], kind: wp.int32, narrow: wp.array[wp.int32], lane: wp.int32
) -> wp.int32:
    # The largest fan of seed set ``kind`` (``-1`` for none) into ``narrow``'s seed or inert word
    # (arriving ``-1``), every lane of the block calling: its words from the set's highest down, a
    # lane a word, a barrier a pass; lane 0 then lowers the highest word to the one found.
    words = seeds.shape[0] // 2
    out = NARROW_SEED + kind
    high = narrow[NARROW_SEED_HIGH + kind]
    found = wp.int32(-1)
    w = high - lane
    while high >= 0:
        if w >= 0:
            word = seeds[kind * words + w]
            if word != wp.uint32(0):
                wp.atomic_max(narrow, out, w * 32 + highest_bit(word))
        sync_block()
        found = narrow[out]
        sync_block()
        if found >= 0:
            break
        high -= wp.block_dim()
        w -= wp.block_dim()
    if lane == 0:
        narrow[NARROW_SEED_HIGH + kind] = wp.where(found >= 0, found >> 5, -1)
    return found


@wp.func
def touch_live_corners(
    x: wp.int32,
    y: wp.int32,
    visited: wp.array[wp.int32],
    touched: wp.array[wp.int32],
    stale: wp.array[wp.int32],
    stale_list: wp.array[wp.int32],
    stale_next: wp.int32,
    live: wp.array[wp.int32],
    inert: wp.array[wp.int32],
    seeds: wp.array[wp.uint32],
    narrow: wp.array[wp.int32],
):
    # ``touch_flood_neighbour`` in the block for a row's two other corners ``x`` and ``y``: each
    # unvisited one turns stale, listed in stale list ``stale_next`` the first time it does since
    # it was last weighed, and joins the live list and its seed set the first time any visit
    # touches it. A visited corner's flags take an ``atomic_max`` of ``0``, so the four atomics
    # and the appends issue without a branch to wait on (corner after corner, they chained).
    n = visited.shape[0]
    open_x = wp.where(visited[x] == 0, 1, 0)
    open_y = wp.where(visited[y] == 0, 1, 0)
    stale_x = wp.atomic_max(stale, x, open_x)
    stale_y = wp.atomic_max(stale, y, open_y)
    touched_x = wp.atomic_max(touched, x, open_x)
    touched_y = wp.atomic_max(touched, y, open_y)
    word = NARROW_STALE + stale_next
    at = append_slot_if(narrow, word, wp.where(open_x != 0 and stale_x == 0, 1, 0))
    if at >= 0:
        stale_list[stale_next * n + at] = x
    at = append_slot_if(narrow, word, wp.where(open_y != 0 and stale_y == 0, 1, 0))
    if at >= 0:
        stale_list[stale_next * n + at] = y
    at = append_slot_if(narrow, NARROW_LIVE, wp.where(open_x != 0 and touched_x == 0, 1, 0))
    if at >= 0:
        live[at] = x
        wp.atomic_add(narrow, NARROW_UNVISITED, 1)
        add_seed(x, inert, seeds, narrow)
    at = append_slot_if(narrow, NARROW_LIVE, wp.where(open_y != 0 and touched_y == 0, 1, 0))
    if at >= 0:
        live[at] = y
        wp.atomic_add(narrow, NARROW_UNVISITED, 1)
        add_seed(y, inert, seeds, narrow)


@wp.func
def visit_live(
    u: wp.int32,
    visited: wp.array[wp.int32],
    inert: wp.array[wp.int32],
    seeds: wp.array[wp.uint32],
    visit_list: wp.array[wp.int32],
    narrow: wp.array[wp.int32],
):
    # Live fan ``u`` visited once whatever lists name it, leaving its seed set and joining the
    # visit list; the touches take its margin out of ``hist`` (which the visits read).
    if wp.atomic_max(visited, u, 1) == 0:
        words = seeds.shape[0] // 2
        word = wp.where(inert[u] != 0, words, 0) + (u >> 5)
        wp.atomic_and(seeds, word, ~(wp.uint32(1) << wp.uint32(u & 31)))
        visit_list[append_slot(narrow, NARROW_VISITS)] = u


@wp.kernel(enable_backward=False, module="unique")
def flood_narrow_rounds(
    rows: wp.array2d[wp.int32],
    inclusive_counts: wp.array[wp.int32],
    codes: wp.array[wp.vec3i],
    inert: wp.array[wp.int32],
    far_order: wp.array[wp.int32],
    fan_width: wp.int32,
    max_stale: wp.int32,
    flipped: wp.array[wp.int32],
    visited: wp.array[wp.int32],
    touched: wp.array[wp.int32],
    stale: wp.array[wp.int32],
    votes: wp.array[wp.int32],
    margin: wp.array[wp.int32],
    frontier: wp.array[wp.int32],
    state: wp.array[wp.int32],
    live: wp.array[wp.int32],
    stale_list: wp.array[wp.int32],
    visit_list: wp.array[wp.int32],
    classes: wp.array[wp.int32],
    hist: wp.array[wp.int32],
    narrow: wp.array[wp.int32],
    seeds: wp.array[wp.uint32],
) -> None:
    # One block, launched ahead of each pair of the four launches in the recorded loop: the flood's
    # rounds from the slot-0 frontier while they weigh at most ``max_stale`` fans (see above),
    # returning at once when the launches' last round left more stale. ``seeds`` holds the
    # unvisited live fans as two bitsets (``add_seed``), cleared again on the way out.
    _block, lane = wp.tid()
    lanes = wp.block_dim()
    n = visited.shape[0]
    count = state[FLOOD_SLOTS + FLOOD_COUNT]
    if state[FLOOD_STALE_COUNT] > max_stale or state[FLOOD_GOING] == 0:
        return
    if lane < NARROW_WORDS:
        narrow[lane] = wp.where(lane >= NARROW_SEED_HIGH, -1, 0)
    m = lane
    while m < hist.shape[0]:
        hist[m] = 0
        m += lanes
    sync_block()
    if lane == 0:
        narrow[NARROW_LIVE] = count
        narrow[NARROW_UNVISITED] = count
    i = lane
    while i < count:
        u = frontier[i]
        live[i] = u
        if stale[u] != 0:
            stale_list[append_slot(narrow, NARROW_STALE)] = u
        count_live_margin(u, margin[u], hist, classes, narrow)
        add_seed(u, inert, seeds, narrow)
        i += lanes
    sync_block()
    parity = wp.int32(0)
    while True:
        weighed = narrow[NARROW_STALE + parity]
        crowded = wp.int32(0)
        for c in range(3):
            if narrow[NARROW_CLASSES + c] > n - max_stale:
                crowded = 1
        if state[FLOOD_GOING] == 0 or weighed > max_stale or crowded != 0:
            break
        # The votes, a thread a row, then the weighing, a thread a stale fan. Lane 0 resets the
        # words the round fills, whose last readers are past a barrier: the other stale list's,
        # read by the previous round.
        if lane == 0:
            narrow[NARROW_STALE + 1 - parity] = 0
            narrow[NARROW_VISITS] = 0
            narrow[NARROW_SEED] = -1
            narrow[NARROW_INERT] = -1
            state[FLOOD_FARTHEST] = far_order.shape[0]
        e = lane
        while e < weighed * fan_width:
            vote_fan_row(
                stale_list[parity * n + e // fan_width],
                e % fan_width,
                inclusive_counts,
                codes,
                visited,
                flipped,
                votes,
            )
            e += lanes
        sync_block()
        i = lane
        while i < weighed:
            u = stale_list[parity * n + i]
            old = margin[u]
            if old > 0:
                wp.atomic_add(hist, old, -1)
            weight = reweigh_fan(u, flipped, stale, votes)
            margin[u] = weight
            count_live_margin(u, weight, hist, classes, narrow)
            i += lanes
        sync_block()
        # The visits, as ``choose_flood_visits`` makes them; ``hist`` and the unvisited count stay
        # as the weighing left them until the touches.
        unvisited = narrow[NARROW_UNVISITED]
        top = largest_counted(hist, lane)
        threshold = wp.min(top, FLOOD_BULK_MARGIN)
        if top > 0:
            for c in range(margin_class(threshold), 3):
                length = narrow[NARROW_CLASSES + c]
                i = lane
                while i < length:
                    u = classes[c * n + i]
                    if visited[u] == 0 and margin[u] >= threshold:
                        visit_live(u, visited, inert, seeds, visit_list, narrow)
                    i += lanes
        elif unvisited > 0:
            # The seeds, from the seed sets.
            seed = largest_seed(seeds, 0, narrow, lane)
            largest_inert = largest_seed(seeds, 1, narrow, lane)
            if largest_inert > seed:
                # The inert fans the reference would visit before the seed: every one above it.
                words = seeds.shape[0] // 2
                low = wp.max(seed, 0) >> 5
                w = low + lane
                while w <= largest_inert >> 5:
                    word = seeds[words + w]
                    if w == low and seed >= 0:
                        word = word & ~((wp.uint32(2) << wp.uint32(seed & 31)) - wp.uint32(1))
                    while word != wp.uint32(0):
                        b = highest_bit(word)
                        word = word & ~(wp.uint32(1) << wp.uint32(b))
                        visit_live(w * 32 + b, visited, inert, seeds, visit_list, narrow)
                    w += lanes
            elif lane == 0:
                visit_live(seed, visited, inert, seeds, visit_list, narrow)
        else:
            find_farthest_unvisited(lane, lanes, far_order, visited, state)
            sync_block()
            if lane == 0:
                far = state[FLOOD_FARTHEST]
                state[FLOOD_CURSOR] = far
                if far == far_order.shape[0]:
                    state[FLOOD_GOING] = 0
                else:
                    seed = far_order[far]
                    visited[seed] = 1
                    start, fan_count = scanned_count(inclusive_counts, seed)
                    for j in range(fan_count):
                        touch_live_corners(
                            rows[start + j, 1],
                            rows[start + j, 2],
                            visited,
                            touched,
                            stale,
                            stale_list,
                            1 - parity,
                            live,
                            inert,
                            seeds,
                            narrow,
                        )
        sync_block()
        # The touches, over the visit list; each visit's first lane takes it out of ``hist`` and
        # the unvisited count, and lane 0 empties the class lists the visits read.
        if lane == 0 and top > 0:
            for c in range(margin_class(threshold), 3):
                narrow[NARROW_CLASSES + c] = 0
        e = lane
        while e < narrow[NARROW_VISITS] * fan_width:
            u = visit_list[e // fan_width]
            j = e % fan_width
            if j == 0:
                weight = margin[u]
                if weight > 0:
                    wp.atomic_add(hist, weight, -1)
                wp.atomic_add(narrow, NARROW_UNVISITED, -1)
            # The two other corners of row ``j`` of the visited fan, as the launches' spread
            # touches them; a slot past the fan's rows touches nothing.
            row_start, row_count = scanned_count(inclusive_counts, u)
            if j < row_count:
                touch_live_corners(
                    rows[row_start + j, 1],
                    rows[row_start + j, 2],
                    visited,
                    touched,
                    stale,
                    stale_list,
                    1 - parity,
                    live,
                    inert,
                    seeds,
                    narrow,
                )
            e += lanes
        sync_block()
        parity = 1 - parity
    # Back to the launches: the unvisited live fans become the slot-0 frontier, its words as a
    # round's arrive.
    if lane == 0:
        state[FLOOD_SLOTS + FLOOD_TOP] = 0
        state[FLOOD_SLOTS + FLOOD_SEED] = -1
        state[FLOOD_SLOTS + FLOOD_COUNT] = 0
        state[FLOOD_SLOTS + FLOOD_INERT] = -1
    sync_block()
    length = narrow[NARROW_LIVE]
    words = seeds.shape[0] // 2
    i = lane
    while i < length:
        u = live[i]
        seeds[u >> 5] = wp.uint32(0)
        seeds[words + (u >> 5)] = wp.uint32(0)
        if visited[u] == 0:
            frontier[append_slot(state, FLOOD_SLOTS + FLOOD_COUNT)] = u
        i += lanes


@wp.kernel
def flood_rounds_serial(
    rows: wp.array2d[wp.int32],
    inclusive_counts: wp.array[wp.int32],
    codes: wp.array[wp.vec3i],
    inert: wp.array[wp.int32],
    far_order: wp.array[wp.int32],
    fan_width: wp.int32,
    flipped: wp.array[wp.int32],
    visited: wp.array[wp.int32],
    touched: wp.array[wp.int32],
    stale: wp.array[wp.int32],
    votes: wp.array[wp.int32],
    margin: wp.array[wp.int32],
    chosen: wp.array[wp.int32],
    frontier: wp.array[wp.int32],
    state: wp.array[wp.int32],
) -> None:
    # ``dim=1``, the CPU device's whole flood: every round the four launches above would make at
    # the width a CPU round takes (its frontier's count, one lane at least), each lane in turn as
    # the CPU device runs a launch's threads, so the same arithmetic in the same order with no
    # launch or readback a round. Rounds alternate parity until the going flag clears.
    far_order_length = far_order.shape[0]
    slot = wp.int32(0)
    while state[FLOOD_GOING] != 0:
        lanes = wp.max(state[FLOOD_SLOTS + FLOOD_SLOT_WORDS * slot + FLOOD_COUNT], 1)
        for t in range(lanes):
            count_flood_votes_strided(
                t,
                inclusive_counts,
                codes,
                visited,
                flipped,
                stale,
                frontier,
                fan_width,
                far_order_length,
                slot,
                lanes,
                state,
                votes,
            )
        for t in range(lanes):
            settle_flood_fans_strided(
                t,
                visited,
                inert,
                frontier,
                far_order,
                slot,
                lanes,
                flipped,
                stale,
                votes,
                margin,
                state,
            )
        for t in range(lanes):
            choose_flood_visits_strided(
                t,
                rows,
                inclusive_counts,
                margin,
                inert,
                far_order,
                slot,
                lanes,
                state,
                visited,
                touched,
                stale,
                chosen,
                frontier,
            )
        for t in range(lanes):
            spread_flood_visits_strided(
                t,
                rows,
                inclusive_counts,
                chosen,
                fan_width,
                slot,
                lanes,
                state,
                visited,
                touched,
                stale,
                frontier,
            )
        slot = 1 - slot


@wp.kernel
def flip_fan_windings(
    flipped: wp.array[wp.int32], inclusive_counts: wp.array[wp.int32], rows: wp.array2d[wp.int32]
) -> None:
    # Reverse every triangle of a fan the flood flipped, in place in the packed fans.
    v, j = wp.tid()
    start, count = scanned_count(inclusive_counts, v)
    if j >= count or flipped[v] == 0:
        return
    r = start + j
    b = rows[r, 1]
    rows[r, 1] = rows[r, 2]
    rows[r, 2] = b


@wp.kernel
def classify_oriented_repeats(
    sorted_keys: wp.array[wp.uint64],
    sorted_slots: wp.array[wp.int32],
    rows: wp.array2d[wp.int32],
    inclusive_counts: wp.array[wp.int32],
    fan_width: wp.int32,
    n: wp.int32,
    out_flags: wp.array[wp.int32],
    out_codes: wp.array[wp.int32],
) -> None:
    # The classes at the start of each run of equal unoriented keys:
    # three fans in the sorted triple's winding, or three in the other, is a ``t3`` triangle in
    # that winding; else two in one winding a ``t2`` one. One fan, or two disagreeing, is neither.
    # ``out_codes`` holds the class times two plus the flip bit, ``out_flags`` the scan's ones.
    i = wp.int32(wp.tid())
    code = wp.int32(0)
    if sorted_run_start(sorted_keys, i):
        key = sorted_keys[i]
        same = wp.int32(0)
        opposite = wp.int32(0)
        for j in range(3):
            if i + j < n:
                if sorted_keys[i + j] == key:
                    tri = fan_row(rows, inclusive_counts, fan_width, sorted_slots[i + j])
                    if winding_flipped(tri[0], tri[1], tri[2]):
                        opposite += 1
                    else:
                        same += 1
        if same == 3:
            code = 2 * REPEAT_THREE
        elif opposite == 3:
            code = 2 * REPEAT_THREE + 1
        elif same == 2:
            code = 2 * REPEAT_TWO
        elif opposite == 2:
            code = 2 * REPEAT_TWO + 1
    out_codes[i] = code
    out_flags[i] = wp.where(code != 0, 1, 0)


@wp.kernel
def emit_oriented_repeats(
    inclusive_flags: wp.array[wp.int32],
    codes: wp.array[wp.int32],
    sorted_slots: wp.array[wp.int32],
    rows: wp.array2d[wp.int32],
    inclusive_counts: wp.array[wp.int32],
    fan_width: wp.int32,
    radix: wp.uint64,
    out_rows: wp.array2d[wp.int32],
    out_low_keys: wp.array[wp.uint64],
    out_high_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
    out_rep3: wp.array[wp.int32],
) -> None:
    # Each classified triangle stored lowest vertex first: ``(a, b, c)`` sorted,
    # or ``(a, c, b)`` in the other winding. Its keys order the rows as the builder adds them,
    # the ``t3`` triangles before the ``t2`` ones and each class lexicographically: the second and
    # third vertex in the low key, the class and the first vertex in the high one, for two stable
    # sorts. ``out_rep3`` (arriving zeroed) counts the ``t3`` rows.
    i = wp.int32(wp.tid())
    row, flag = scanned_count(inclusive_flags, i)
    if flag == 0:
        return
    code = codes[i]
    tri = fan_row(rows, inclusive_counts, fan_width, sorted_slots[i])
    a, b, c = sort3(tri[0], tri[1], tri[2])
    if code % 2 == 1:
        b, c = c, b
    out_rows[row, 0] = a
    out_rows[row, 1] = b
    out_rows[row, 2] = c
    group = code // 2 - REPEAT_THREE
    out_low_keys[row] = wp.uint64(b) * radix + wp.uint64(c)
    out_high_keys[row] = wp.uint64(group) * radix + wp.uint64(a)
    out_order[row] = row
    if group == 0:
        wp.atomic_add(out_rep3, 0, 1)


@wp.kernel
def directed_edge_keys(
    rows: wp.array2d[wp.int32],
    radix: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_rows: wp.array[wp.int32],
) -> None:
    # Launched over ``(n_rows, 3)``: corner ``k``'s directed edge to the next corner, keyed
    # ``tail * radix + head``, with its row as the payload.
    f, k = wp.tid()
    m = rows.shape[0]
    out_keys[k * m + f] = wp.uint64(rows[f, k]) * radix + wp.uint64(rows[f, (k + 1) % 3])
    out_rows[k * m + f] = f


@wp.kernel
def mark_shared_directed_edges(
    sorted_keys: wp.array[wp.uint64],
    sorted_rows: wp.array[wp.int32],
    n: wp.int32,
    out_conflict: wp.array[wp.int32],
) -> None:
    # A row with a directed edge another row has too: the builder keeps at most one of them.
    # ``out_conflict`` arrives zeroed; every writer writes 1.
    i = wp.int32(wp.tid())
    key = sorted_keys[i]
    shared = wp.bool(False)
    if i > 0:
        if sorted_keys[i - 1] == key:
            shared = True
    if i + 1 < n:
        if sorted_keys[i + 1] == key:
            shared = True
    if shared:
        out_conflict[sorted_rows[i]] = 1


@wp.func
def star_link(rows: wp.array2d[wp.int32], f: wp.int32, v: wp.int32) -> wp.vec2i:
    # The edge of row ``f`` opposite ``v``, in the row's winding seen from ``v``.
    k = wp.int32(0)
    if rows[f, 1] == v:
        k = 1
    elif rows[f, 2] == v:
        k = 2
    return wp.vec2i(rows[f, (k + 1) % 3], rows[f, (k + 2) % 3])


@wp.kernel
def classify_candidate_stars(
    rows: wp.array2d[wp.int32],
    vertex_rows: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    conflict: wp.array[wp.int32],
    out_distance: wp.array[wp.int32],
    out_hole_next: wp.array[wp.int32],
    out_vertex_flags: wp.array[wp.int32],
) -> None:
    # One thread per vertex. Its candidate rows are *clean* when none shares a directed edge and
    # their opposite edges chain into one path or one cycle: one fan, which the builder adds
    # whole whatever the order. Any other vertex seeds a contested region (distance 0). A clean
    # path's last vertex is where the hole leaves the vertex (its next hole vertex), and flags the
    # vertex for the builder, whose hole walks may pass through it. ``out_vertex_flags`` arrives
    # zeroed.
    v = wp.int32(wp.tid())
    start = offsets[v]
    degree = offsets[v + 1] - start
    out_hole_next[v] = -1
    out_distance[v] = FAR_FROM_SEEDS
    if degree == 0:
        return
    seed = wp.bool(False)
    for j in range(degree):
        if conflict[vertex_rows[start + j]] != 0:
            seed = True
    first = wp.int32(0)
    starts = wp.int32(0)
    tail = wp.int32(-1)
    if not seed:
        for j in range(degree):
            link = star_link(rows, vertex_rows[start + j], v)
            entered = wp.bool(False)
            left = wp.bool(False)
            for m in range(degree):
                other = star_link(rows, vertex_rows[start + m], v)
                if other[1] == link[0]:
                    entered = True
                if other[0] == link[1]:
                    left = True
            if not entered:
                starts += 1
                first = j
            if not left:
                tail = link[1]
        if starts > 1:
            seed = True
    if not seed:
        # Walk the chain from its start (or from any row of a cycle) and count the rows it meets.
        current = star_link(rows, vertex_rows[start + first], v)
        steps = wp.int32(1)
        for _ in range(degree):
            found = wp.int32(-1)
            for m in range(degree):
                other = star_link(rows, vertex_rows[start + m], v)
                if other[0] == current[1]:
                    found = m
            if found < 0 or found == first:
                break
            current = star_link(rows, vertex_rows[start + found], v)
            steps += 1
        if steps != degree:
            seed = True
    if seed:
        out_distance[v] = 0
    elif starts == 1:
        out_hole_next[v] = tail
        out_vertex_flags[v] = 1


@wp.kernel
def grow_seed_rings(
    rows: wp.array2d[wp.int32], ring: wp.int32, distance: wp.array[wp.int32]
) -> None:
    # One ring further from the seeds: a row touching ring ``ring - 1`` puts its other corners at
    # ``ring`` at most. In place; a corner is lowered by ``atomic_min`` only.
    f = wp.int32(wp.tid())
    nearest = wp.min(wp.min(distance[rows[f, 0]], distance[rows[f, 1]]), distance[rows[f, 2]])
    if nearest == ring - 1:
        for k in range(3):
            wp.atomic_min(distance, rows[f, k], ring)


@wp.kernel
def mark_contested_rows(
    rows: wp.array2d[wp.int32],
    distance: wp.array[wp.int32],
    rings: wp.int32,
    out_row_flags: wp.array[wp.int32],
    out_vertex_flags: wp.array[wp.int32],
) -> None:
    # The rows within ``rings`` of a seed, and every vertex they touch, flagged beside the clean
    # hole vertices of ``classify_candidate_stars``.
    f = wp.int32(wp.tid())
    nearest = wp.min(wp.min(distance[rows[f, 0]], distance[rows[f, 1]]), distance[rows[f, 2]])
    contested = nearest <= rings
    out_row_flags[f] = wp.where(contested, 1, 0)
    if contested:
        for k in range(3):
            out_vertex_flags[rows[f, k]] = 1


@wp.kernel
def localize_contested_vertices(
    used: wp.array[wp.int32],
    distance: wp.array[wp.int32],
    rings: wp.int32,
    out_global_to_local: wp.array[wp.int32],
    out_complete: wp.array[wp.int32],
) -> None:
    # Renumber the builder's vertices (the contested rows' and the clean hole ones) from 0 in
    # ascending order, and flag those whose whole star is among the rows (within ``rings`` of a
    # seed). ``out_global_to_local`` is written at ``used`` alone.
    i = wp.int32(wp.tid())
    v = used[i]
    out_global_to_local[v] = i
    out_complete[i] = wp.where(distance[v] <= rings, 1, 0)


@wp.kernel
def localize_hole_edges(
    used: wp.array[wp.int32],
    hole_next: wp.array[wp.int32],
    global_to_local: wp.array[wp.int32],
    out_hole_next: wp.array[wp.int32],
) -> None:
    # ``hole_next`` over the builder's vertices, in their numbers. The next vertex of a hole has a
    # hole edge itself or is contested, so it is one of them.
    i = wp.int32(wp.tid())
    following = hole_next[used[i]]
    if following >= 0:
        following = global_to_local[following]
    out_hole_next[i] = following


@wp.kernel
def localize_rows(
    contested: wp.array[wp.int32],
    rows: wp.array2d[wp.int32],
    global_to_local: wp.array[wp.int32],
    out_local_rows: wp.array2d[wp.int32],
) -> None:
    i = wp.int32(wp.tid())
    f = contested[i]
    for k in range(3):
        out_local_rows[i, k] = global_to_local[rows[f, k]]


@wp.kernel
def apply_builder_state(
    contested: wp.array[wp.int32],
    state: wp.array[wp.int32],
    added: wp.int32,
    out_keep: wp.array[wp.int32],
) -> None:
    # ``out_keep`` arrives all ones: a contested row stays only where the builder added it.
    i = wp.int32(wp.tid())
    out_keep[contested[i]] = wp.where(state[i] == added, 1, 0)


# ======================================================================================
# Screened-Poisson dense-grid kernels (Kazhdan PoissonRecon-style, index-space h = 1)
#
# A node-centered dense grid of ``res**3`` scalar nodes is stored flat (row-major
# ``(i * res + j) * res + k``). The pipeline: (1) trilinear-splat the oriented normals into
# a vector field ``V`` with a density weight ``W``; (2) normalize ``V /= max(W, eps)``;
# (3) build the RHS ``b = -div V`` by central differences; (4) solve
# ``(L_N + point_weight * W) x = b`` matrix-free (7-point homogeneous-Neumann Laplacian plus a
# lumped screening diagonal); (5) sample ``x`` at the input points for the iso-value. The screening
# diagonal is strictly positive at occupied nodes, so the operator is SPD (no constant null space).
# Everything is index-space (grid spacing 1); the world scale is reapplied by marching cubes.
# ======================================================================================
POISSON_WEIGHT_EPS = wp.float32(1e-8)


@wp.func
def poisson_grid_index(i: wp.int32, j: wp.int32, k: wp.int32, res: wp.int32) -> wp.int32:
    # Row-major flat index into a res**3 node grid (cube: ny = nz = res).
    return ravel_index(i, j, k, res, res)


# The narrow-band backend's storage (``kernels/algorithms/poisson_band``'s layout note): the dense
# lattice cut into ``8**3``-node bricks, as a shift, and nodes in a brick. Defined here so the
# kernels the dense grid and a band share can read either lattice (``lattice_node``).
BRICK_SHIFT = 3
BRICK_NODES = 512


@wp.func
def band_node(
    brick_map: wp.array[wp.int32], nbk: wp.int32, i: wp.int32, j: wp.int32, k: wp.int32
) -> wp.int32:
    # Band storage index of node ``(i, j, k)`` (all three non-negative), or ``-1`` when its brick
    # is not in the band.
    slot = brick_map[ravel_index(i >> BRICK_SHIFT, j >> BRICK_SHIFT, k >> BRICK_SHIFT, nbk, nbk)]
    if slot < 0:
        return wp.int32(-1)
    return slot * BRICK_NODES + ((((i & 7) << 3) + (j & 7)) << 3) + (k & 7)


@wp.func
def lattice_node(
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    res: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.int32:
    # Storage index of lattice node ``(i, j, k)``: in the dense ``res**3`` grid when ``brick_map``
    # is empty, else in the band (``-1`` off it), the rule ``poisson_band.restrict_target`` and
    # ``band_prolong`` follow too.
    if brick_map.shape[0] == 0:
        return poisson_grid_index(i, j, k, res)
    return band_node(brick_map, nbk, i, j, k)


@wp.func
def poisson_lerp_corners(low: wp.vec4, high: wp.vec4, fractions: wp.vec3) -> wp.float32:
    # The nested ``wp.lerp`` of a cell's eight corner values at ``fractions``: ``low`` holds the
    # corners at the cell's lower ``z`` in the order ``000, 100, 010, 110`` (``xyz``), ``high``
    # those at its upper ``z``. ``poisson_sample_grid``'s evaluation, shared with the octree
    # backend, which gathers its corners from a sparse layout.
    c00 = wp.lerp(low[0], low[1], fractions[0])
    c10 = wp.lerp(low[2], low[3], fractions[0])
    c01 = wp.lerp(high[0], high[1], fractions[0])
    c11 = wp.lerp(high[2], high[3], fractions[0])
    c0 = wp.lerp(c00, c10, fractions[1])
    c1 = wp.lerp(c01, c11, fractions[1])
    return wp.lerp(c0, c1, fractions[2])


@wp.func
def poisson_sample_grid(
    field: wp.array[wp.float32], res: wp.int32, gx: wp.float32, gy: wp.float32, gz: wp.float32
) -> wp.float32:
    # Trilinear interpolation of ``field`` at grid coordinate (gx, gy, gz) in [0, res - 1].
    #
    # The cell decomposition is shared with ``splat_normals`` below and with
    # ``kernels/interpolation.sample_grid_trilinear`` / ``kernels/scatter.splat_grid_trilinear``.
    # What is *not* shared is the evaluation: this reads a **flat** ``res**3`` float32 buffer and
    # nests ``wp.lerp`` (``poisson_lerp_corners``), where the public pair reads a rank-3 array of
    # any dtype and sums the eight corner weights. The two are the same function of the same inputs
    # and differ only in float32 summation order, so they are deliberately not merged: this one's
    # arithmetic is what the Poisson iso-value was measured against, and the storage differs anyway.
    base, next_corner, fractions = trilinear_cell(wp.vec3(gx, gy, gz), wp.vec3i(res, res, res))
    i0, j0, k0 = base[0], base[1], base[2]
    # The far corner comes from ``trilinear_cell`` rather than being written ``i0 + 1`` here, so a
    # ``res == 1`` grid cannot index past this flat ``res**3`` buffer. Identical to ``i0 + 1`` at
    # every ``res >= 2``, which is every resolution the Poisson solver builds.
    i1, j1, k1 = next_corner[0], next_corner[1], next_corner[2]
    low = wp.vec4(
        field[poisson_grid_index(i0, j0, k0, res)],
        field[poisson_grid_index(i1, j0, k0, res)],
        field[poisson_grid_index(i0, j1, k0, res)],
        field[poisson_grid_index(i1, j1, k0, res)],
    )
    high = wp.vec4(
        field[poisson_grid_index(i0, j0, k1, res)],
        field[poisson_grid_index(i1, j0, k1, res)],
        field[poisson_grid_index(i0, j1, k1, res)],
        field[poisson_grid_index(i1, j1, k1, res)],
    )
    return poisson_lerp_corners(low, high, fractions)


@wp.func
def splat_cell(
    points: wp.array[wp.vec3], lower: wp.vec3, inv_cell: wp.float32, res: wp.int32, s: wp.int32
) -> tuple[wp.vec3i, wp.vec3i, wp.vec3]:
    # Sample ``s``'s lattice cell (``trilinear_cell``): its two corners and the fractions.
    g = (points[s] - lower) * inv_cell
    return trilinear_cell(g, wp.vec3i(res, res, res))


@wp.func
def splat_sample(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    lower: wp.vec3,
    inv_cell: wp.float32,
    res: wp.int32,
    confidence: wp.int32,
    s: wp.int32,
) -> tuple[wp.vec3i, wp.vec3i, wp.vec3, wp.vec3, wp.float32]:
    # Everything sample ``s`` splats: its cell (``splat_cell``), its unit direction and its weight.
    # Shared by the arrival-order splat (``splat_normals``, dense grid or band) and the fixed-order
    # one (``sum_splat_chunks``), so the two forms add the same terms.
    n = normals[s]
    length = wp.length(n)
    # Confidence weighting scales the splat by the normal magnitude; otherwise unit weight.
    weight = wp.float32(1.0)
    if confidence != 0:
        weight = length
    # Unit direction, reusing ``length`` instead of ``wp.normalize``'s own redundant sqrt; a zero
    # vector's length is already zero, so it is left unchanged -- the same zero-vector result
    # ``wp.normalize`` gives that input (magnitude is carried separately by ``weight``).
    if length > 0.0:
        n = n / length
    base, next_corner, fractions = splat_cell(points, lower, inv_cell, res, s)
    return base, next_corner, fractions, n, weight


@wp.kernel(enable_backward=False)
def splat_normals(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    cube_lower: wp.vec3,
    inv_cell: wp.float32,
    res: wp.int32,
    confidence: wp.int32,
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    out_vx: wp.array[wp.float32],
    out_vy: wp.array[wp.float32],
    out_vz: wp.array[wp.float32],
    out_w: wp.array[wp.float32],
) -> None:
    # The oriented normals into the lattice's nodes, trilinearly, in arrival order: the dense
    # ``res**3`` grid when ``brick_map`` is empty, a band's storage otherwise (``lattice_node``;
    # every corner a sample reaches is in the band, ``poisson_band.mark_sample_bricks``). The
    # deterministic setting's form on CUDA is ``splat_corner_keys`` and ``sum_splat_chunks``.
    #
    # The lanes of a warp whose samples share a cell (``warp_peer_lanes``) sum their eight corners'
    # terms in registers and commit them once: a scan lists its samples in spatial runs, and a
    # dense cloud puts many in a cell, so each corner is an address hot across the launch. Keyed on
    # the cell, one match serves all 32 terms, which is what lets it pay where a match a term did
    # not (the octree's splats). Device time new/old: lucy 0.09x at depth 5, 0.30x at 7, 0.47x at 9,
    # dragon and happy_buddha 0.43-0.92x, bunny at par.
    s = wp.int32(wp.tid())
    base, next_corner, fractions, n, weight = splat_sample(
        points, normals, cube_lower, inv_cell, res, confidence, s
    )
    lanes = warp_peer_lanes(poisson_grid_index(base[0], base[1], base[2], res))
    commits = lanes == 0 or warp_lane_leads(lanes) != 0
    for di in range(2):
        for dj in range(2):
            for dk in range(2):
                w = trilinear_weight(fractions, di, dj, dk) * weight
                x = w * n[0]
                y = w * n[1]
                z = w * n[2]
                if lanes != 0:
                    x = warp_lanes_sum_float32(lanes, x)
                    y = warp_lanes_sum_float32(lanes, y)
                    z = warp_lanes_sum_float32(lanes, z)
                    w = warp_lanes_sum_float32(lanes, w)
                if commits:
                    corner = trilinear_corner(base, next_corner, wp.vec3i(di, dj, dk))
                    idx = lattice_node(brick_map, nbk, res, corner[0], corner[1], corner[2])
                    wp.atomic_add(out_vx, idx, x)
                    wp.atomic_add(out_vy, idx, y)
                    wp.atomic_add(out_vz, idx, z)
                    wp.atomic_add(out_w, idx, w)


@wp.kernel(enable_backward=False)
def splat_corner_keys(
    points: wp.array[wp.vec3],
    cube_lower: wp.vec3,
    inv_cell: wp.float32,
    res: wp.int32,
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    n_nodes: wp.int32,
    out_keys: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # ``splat_normals``' eight targets per sample as sort keys, the payload ``8 s + corner`` naming
    # the term, for ``sum_splat_chunks`` and ``sum_splat_runs`` to add each node's terms in the one
    # order a stable sort lists them in. A corner off a band (none, by
    # ``poisson_band.mark_sample_bricks``) takes the sentinel ``n_nodes``.
    s = wp.int32(wp.tid())
    base, next_corner, _fractions = splat_cell(points, cube_lower, inv_cell, res, s)
    for c in range(8):
        corner = trilinear_corner(base, next_corner, cube_corner_offset(c))
        idx = lattice_node(brick_map, nbk, res, corner[0], corner[1], corner[2])
        out_keys[8 * s + c] = wp.where(idx < 0, n_nodes, idx)
        out_order[8 * s + c] = 8 * s + c


@wp.func
def store_splat(
    key: wp.int32,
    total: wp.vec4,
    out_vx: wp.array[wp.float32],
    out_vy: wp.array[wp.float32],
    out_vz: wp.array[wp.float32],
    out_w: wp.array[wp.float32],
) -> None:
    # A node's finished sums; a key at or past the outputs' length is a sentinel and stores nothing.
    if key < out_w.shape[0]:
        out_vx[key] = total[0]
        out_vy[key] = total[1]
        out_vz[key] = total[2]
        out_w[key] = total[3]


@wp.kernel(enable_backward=False)
def sum_splat_chunks(
    sorted_keys: wp.array[wp.int32],
    order: wp.array[wp.int32],
    count: wp.int32,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    lower: wp.vec3,
    inv_cell: wp.float32,
    res: wp.int32,
    confidence: wp.int32,
    chunk: wp.int32,
    out_heads: wp.array[wp.vec4],
    out_tails: wp.array[wp.vec4],
    out_vx: wp.array[wp.float32],
    out_vy: wp.array[wp.float32],
    out_vz: wp.array[wp.float32],
    out_w: wp.array[wp.float32],
) -> None:
    # The fixed-order splat's first pass (dense grid or band), one thread per ``chunk``
    # consecutive stably sorted terms: it adds each node's piece of the chunk in sort order. A run
    # starting and ending inside the chunk is a node's whole sum and is stored; the chunk's first
    # piece is kept in ``out_heads`` and a run starting in it that continues past its end in
    # ``out_tails``, for ``sum_splat_runs`` to add up. Every sum has one fixed order, so the nodes
    # repeat bit for bit where ``splat_normals``' atomics commit in arrival order. A node no term
    # reaches keeps its zero. The chunks split a long run of one node's terms (a coarse level's
    # node sees thousands of samples) across threads: one thread a run serialised it, at 37x the
    # atomic splat's time on ``dragon`` at ``res = 9``. The exact group sum (``kernels/reduce.py``,
    # no sort) was priced against this: 0.5x the wall time at 100 k points (``res = 64``) and
    # 0.6x on a coarse ``res = 16`` lattice, but 1.5-1.8x at 2 M points on ``res = 256``, whose
    # ``int64`` words are twice the bytes to clear, scatter into and read back, so this form stays.
    k = wp.int32(wp.tid())
    start = k * chunk
    end = wp.min(start + chunk, count)
    key = sorted_keys[start]
    piece = start
    total = wp.vec4(0.0)
    for j in range(start, end):
        if sorted_keys[j] != key:
            if piece == start:
                out_heads[k] = total
            if sorted_run_start(sorted_keys, piece):
                store_splat(key, total, out_vx, out_vy, out_vz, out_w)
            key = sorted_keys[j]
            piece = j
            total = wp.vec4(0.0)
        # Term ``8 s + corner`` of the splat (``splat_corner_keys``): the ``V`` and ``W`` sample
        # ``s`` adds to its cell's ``corner``-th node, the values ``splat_normals`` adds.
        term = order[j]
        _base, _next, fractions, n, weight = splat_sample(
            points, normals, lower, inv_cell, res, confidence, term >> 3
        )
        offset = cube_corner_offset(term & 7)
        w = trilinear_weight(fractions, offset[0], offset[1], offset[2]) * weight
        total += wp.vec4(w * n[0], w * n[1], w * n[2], w)
    if piece == start:
        out_heads[k] = total
    if sorted_run_start(sorted_keys, piece):
        if end < count and sorted_keys[end] == key:
            out_tails[k] = total
        else:
            store_splat(key, total, out_vx, out_vy, out_vz, out_w)


@wp.kernel(enable_backward=False)
def sum_splat_runs(
    sorted_keys: wp.array[wp.int32],
    count: wp.int32,
    chunk: wp.int32,
    heads: wp.array[wp.vec4],
    tails: wp.array[wp.vec4],
    out_vx: wp.array[wp.float32],
    out_vy: wp.array[wp.float32],
    out_vz: wp.array[wp.float32],
    out_w: wp.array[wp.float32],
) -> None:
    # The second pass: the chunk where a run crossing a chunk boundary starts adds its tail and the
    # head piece of every later chunk the run reaches, in chunk order, and stores the node's sums.
    k = wp.int32(wp.tid())
    start = k * chunk
    end = start + chunk
    if end >= count:
        return
    key = sorted_keys[end - 1]
    if sorted_keys[end] != key or (start > 0 and sorted_keys[start - 1] == key):
        return
    total = tails[k]
    m = k + 1
    while m < heads.shape[0]:
        total += heads[m]
        m += 1
        if m * chunk >= count:
            break
        if sorted_keys[m * chunk] != key:
            break
    store_splat(key, total, out_vx, out_vy, out_vz, out_w)


@wp.func
def normalized_field_component(
    field: wp.array[wp.float32], weights: wp.array[wp.float32], idx: wp.int32
) -> wp.float32:
    # One splatted vector-field component divided by its own density weight -- the per-element
    # operation `normalize_vector_field` used to do as a separate pass. Kept as a `@wp.func` (not a
    # standalone kernel) so `poisson_rhs` can read a normalized value at each of its six
    # neighbour offsets directly, rather than reading back a value a prior launch wrote: see the
    # measurement in ``poisson_rhs`` below.
    inv = 1.0 / wp.max(weights[idx], POISSON_WEIGHT_EPS)
    return field[idx] * inv


@wp.func
def lattice_field_component(
    field: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    res: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.float32:
    # ``normalized_field_component`` at lattice node ``(i, j, k)`` (``lattice_node``), zero off a
    # band (no sample reaches there). The dense grid returns before the band's off-band test: with
    # that test in its path (``lattice_node``, then ``idx < 0``) the dense right-hand side moved by
    # an ulp on CUDA.
    if brick_map.shape[0] == 0:
        return normalized_field_component(field, weights, poisson_grid_index(i, j, k, res))
    idx = band_node(brick_map, nbk, i, j, k)
    if idx < 0:
        return wp.float32(0.0)
    return normalized_field_component(field, weights, idx)


@wp.func
def normalized_divergence(
    vx: wp.array[wp.float32],
    vy: wp.array[wp.float32],
    vz: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    res: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.float32:
    # The right-hand side ``-div V`` at lattice node ``(i, j, k)`` of the dense grid
    # (``brick_map`` empty, ``poisson_rhs``) or a band (``poisson_band.band_rhs``): central
    # differences of the normalized components in index space, one-sided at the grid boundary
    # (denominator 1 there). That denominator is 0, not 1, at res == 1 (every axis's clamp
    # collapses to ip == im), but reconstruction.screened_poisson validates
    # 3 <= full_depth <= depth <= 10, so the smallest reachable grid is res = 2**3 + 1 = 9 and no
    # caller reaches res == 1; not guarded (no speculative generality).
    #
    # The components are normalized here rather than by a separate `normalize_vector_field` pass
    # over the whole grid: that pass was a few percent of ``screened_poisson``'s device time,
    # almost all of it the extra launch plus a full res**3-element write-back of vx/vy/vz that this
    # immediately reads back at six neighbour offsets anyway. `normalized_field_component`
    # reproduces the deleted pass's exact `field[idx] * (1.0 / max(weight, eps))` operation (a
    # multiply by the reciprocal, not a divide), so the result is bit-identical to it.
    ip = wp.min(i + 1, res - 1)
    im = wp.max(i - 1, 0)
    jp = wp.min(j + 1, res - 1)
    jm = wp.max(j - 1, 0)
    kp = wp.min(k + 1, res - 1)
    km = wp.max(k - 1, 0)
    dx = (
        lattice_field_component(vx, weights, brick_map, nbk, res, ip, j, k)
        - lattice_field_component(vx, weights, brick_map, nbk, res, im, j, k)
    ) / wp.float32(ip - im)
    dy = (
        lattice_field_component(vy, weights, brick_map, nbk, res, i, jp, k)
        - lattice_field_component(vy, weights, brick_map, nbk, res, i, jm, k)
    ) / wp.float32(jp - jm)
    dz = (
        lattice_field_component(vz, weights, brick_map, nbk, res, i, j, kp)
        - lattice_field_component(vz, weights, brick_map, nbk, res, i, j, km)
    ) / wp.float32(kp - km)
    return -(dx + dy + dz)


@wp.func
def poisson_neighbor_degree(i: wp.int32, j: wp.int32, k: wp.int32, res: wp.int32) -> wp.float32:
    # Number of (i, j, k)'s up-to-6 axis-aligned grid neighbours that lie inside [0, res) -- the
    # diagonal degree of the homogeneous-Neumann 7-point Poisson stencil. Shared so
    # ``screened_laplacian_value``'s operator and the V-cycle's diagonals
    # (``screened_laplacian_diagonal``) can never disagree about which nodes are boundary nodes.
    missing = wp.where(i + 1 < res, 0, 1) + wp.where(i > 0, 0, 1)
    missing += wp.where(j + 1 < res, 0, 1) + wp.where(j > 0, 0, 1)
    missing += wp.where(k + 1 < res, 0, 1) + wp.where(k > 0, 0, 1)
    return wp.float32(6 - missing)


@wp.func
def screened_laplacian_diagonal(
    lap: wp.float32,
    weight: wp.float32,
    screen: wp.float32,
    res: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.float32:
    # ``A_ii`` of ``screened_laplacian_row``'s operator at a node of density ``weight``, taken as 1
    # where it is not positive. Shared by every V-cycle smoother and the band levels' Jacobi scaling
    # (``poisson_band.band_level_setup``).
    d = lap * poisson_neighbor_degree(i, j, k, res) + screen * weight
    return wp.where(d > 0.0, d, wp.float32(1.0))


@wp.func
def screened_row_value(
    lap: wp.float32,
    deg: wp.float32,
    acc: wp.float32,
    screen: wp.float32,
    weight: wp.float32,
    xc: wp.float32,
) -> wp.float32:
    # ``lap * (deg * xc - acc) + screen * weight * xc``: a row of the screened Laplacian from the
    # node's degree, its neighbours' sum and its own value. Shared by the dense grid's row
    # (``screened_laplacian_row``) and a band's (``poisson_band.band_row``), which gather ``acc``
    # from different storage.
    return lap * (deg * xc - acc) + screen * weight * xc


@wp.func
def poisson_neighbor_sum(
    x: wp.array[wp.float32], res: wp.int32, i: wp.int32, j: wp.int32, k: wp.int32
) -> wp.float32:
    # ``x`` summed over a node's neighbours inside the grid (``poisson_neighbor_degree``'s boundary
    # test). Read branch-free, a neighbour past a wall at the node's own address and then dropped:
    # behind a branch each of the six loads waits for the one before it.
    idx = poisson_grid_index(i, j, k, res)
    area = res * res
    a0 = x[idx + wp.where(i + 1 < res, area, 0)]
    a1 = x[idx - wp.where(i > 0, area, 0)]
    b0 = x[idx + wp.where(j + 1 < res, res, 0)]
    b1 = x[idx - wp.where(j > 0, res, 0)]
    c0 = x[idx + wp.where(k + 1 < res, 1, 0)]
    c1 = x[idx - wp.where(k > 0, 1, 0)]
    acc = wp.where(i + 1 < res, a0, 0.0) + wp.where(i > 0, a1, 0.0)
    acc += wp.where(j + 1 < res, b0, 0.0) + wp.where(j > 0, b1, 0.0)
    acc += wp.where(k + 1 < res, c0, 0.0) + wp.where(k > 0, c1, 0.0)
    return acc


@wp.func
def screened_laplacian_value(
    lap: wp.float32,
    x: wp.array[wp.float32],
    weight: wp.float32,
    screen: wp.float32,
    res: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.float32:
    # Row ``(i, j, k)`` of ``A x`` for ``A = L_N + screen * diag(W)``, the homogeneous-Neumann
    # 7-point stencil plus the screening term at a node of density ``weight``, with the stencil
    # scaled by ``lap``: 1 on the grid the solve is posed on, ``2 ** level`` on the multigrid
    # preconditioner's coarser grids. Shared by the solve's launches (``poisson_cg_initial``,
    # ``poisson_cg_direction``, ``poisson_cg_step``) and the V-cycle, so none of them can apply a
    # different operator.
    deg = poisson_neighbor_degree(i, j, k, res)
    acc = poisson_neighbor_sum(x, res, i, j, k)
    return screened_row_value(lap, deg, acc, screen, weight, x[poisson_grid_index(i, j, k, res)])


@wp.func
def screened_laplacian_row(
    lap: wp.float32,
    x: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    screen: wp.float32,
    res: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.float32:
    # ``screened_laplacian_value`` at the density stored for the node.
    weight = weights[poisson_grid_index(i, j, k, res)]
    return screened_laplacian_value(lap, x, weight, screen, res, i, j, k)


@wp.func
def poisson_mark_side(res: wp.int32) -> wp.int32:
    # Bricks along a side of the mark table (``reconstruction._PoissonMultigrid``).
    return (res + 7) >> 3


@wp.func
def poisson_near_sample(
    marks: wp.array[wp.int32], res: wp.int32, i: wp.int32, j: wp.int32, k: wp.int32
) -> wp.bool:
    # Whether a weight within two nodes of ``(i, j, k)`` can be nonzero: its brick's mark.
    side = poisson_mark_side(res)
    return marks[((i >> 3) * side + (j >> 3)) * side + (k >> 3)] != 0


@wp.func
def poisson_weight_at(
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    res: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.float32:
    # The finest grid's screening weight at a node, read only in a brick marked near a sample.
    if poisson_near_sample(marks, res, i, j, k):
        return weights[poisson_grid_index(i, j, k, res)]
    return wp.float32(0.0)


# The finest grid's stencils run a thread a ``2**3``-node cell, not a thread a node: its nodes share
# most of their neighbours, so a cell's reads are 4 a node where a node's are 7, and near the rate
# of a copy. At 513 nodes a side 0.84x (the V-cycle's residual) and 0.57x (its last sweep, which
# shares its coarse reads too). Bricks of nodes a block, for the same sharing in L1, lost
# (1.14-1.49x). A side is odd, so the cells of its last layer hold fewer nodes.
@wp.func
def poisson_cell_node(cell: wp.vec3i, corner: wp.int32) -> wp.vec3i:
    # The ``corner``-th node (``cube_corner_offset``) of the cell at ``cell``.
    return 2 * cell + cube_corner_offset(corner)


@wp.func
def poisson_in_grid(node: wp.vec3i, res: wp.int32) -> wp.bool:
    # Whether a node at or past the origin lies inside the ``res**3`` grid.
    return wp.max(node) < res


@wp.func
def poisson_cell_range(blk: wp.int32, t: wp.int32, blocks: wp.int32, cells: wp.int32) -> wp.vec3i:
    # Lane ``t`` of block ``blk``'s walk over its share of the cells, as a range's
    # ``(start, stop, step)``. On CUDA the blocks take turns, a block's width of cells at a time:
    # the blocks resident together then sweep the grid as one front a few planes thick, whose
    # neighbour planes stay in the L2, where a contiguous run a block spreads them over a quarter of
    # it (0.67x for ``poisson_mg_prolong_smooth`` on a ``513**3`` grid). One lane a block, the CPU
    # device's, takes the contiguous run.
    if device_is_cpu() != 0:
        span = (cells + blocks - 1) // blocks
        return wp.vec3i(blk * span + t, wp.min((blk + 1) * span, cells), 1)
    return wp.vec3i(blk * wp.block_dim() + t, cells, blocks * wp.block_dim())


# The dense solve's preconditioned conjugate gradient (``reconstruction._solve_screened_poisson``)
# keeps its scalars and its dots' stage in one ``float64`` buffer: the squared stopping threshold,
# the squared residual, ``gamma = r.u``, ``alpha``, ``beta``, the ticket of the launch summing a dot
# and a slot a block. Each launch stores its blocks' sums and the block drawing the last ticket adds
# them in one order and advances the recurrence, so the next launch reads settled scalars.
POISSON_CG_THRESHOLD = 0
POISSON_CG_RESIDUAL = 1
POISSON_CG_GAMMA = 2
POISSON_CG_ALPHA = 3
POISSON_CG_BETA = 4
POISSON_CG_TICKET = 5
POISSON_CG_HEAD = 6


@wp.func
def poisson_cg_stage(
    blk: wp.int32, t: wp.int32, blocks: wp.int32, value: wp.float32, dots: wp.array[wp.float64]
) -> wp.int32:
    # Store block ``blk``'s sum of ``value``; non-zero, in every lane, for the last block.
    total = wp.float64(block_sum(value))
    return stage_block_value(
        t, total, dots, POISSON_CG_HEAD + blk, POISSON_CG_TICKET, blocks, last_ticket
    )


@wp.func
def poisson_cg_total(t: wp.int32, blocks: wp.int32, dots: wp.array[wp.float64]) -> wp.float64:
    # The last block's sum of every block's, with the ticket reset for the next launch.
    total = fold_block_values(t, dots, POISSON_CG_HEAD, 1, blocks, wp.float64(0.0))
    if t == 0:
        dots[POISSON_CG_TICKET] = wp.float64(0.0)
    return total


@wp.func
def poisson_cg_seed(
    blk: wp.int32,
    t: wp.int32,
    blocks: wp.int32,
    b_sq: wp.float32,
    tol_sq: wp.float64,
    dots: wp.array[wp.float64],
    state: wp.array[wp.int32],
) -> None:
    # Close the launch that wrote the first residual, from its share ``b_sq`` of ``||b||^2``: the
    # threshold ``cg_seed`` sets, ``gamma = inf`` so that the first ``beta`` is zero, and the loop
    # state. Block-collective.
    if poisson_cg_stage(blk, t, blocks, b_sq, dots) != 0:
        total = poisson_cg_total(t, blocks, dots)
        if t == 0:
            dots[POISSON_CG_THRESHOLD] = cg_threshold(tol_sq, wp.float64(0.0), total)
            dots[POISSON_CG_RESIDUAL] = total
            dots[POISSON_CG_GAMMA] = wp.float64(wp.inf)
            dots[POISSON_CG_ALPHA] = wp.float64(1.0)
            state[LOOP_ROUND] = 0
            state[LOOP_CONDITION] = 1


@wp.kernel(enable_backward=False)
def poisson_cg_initial(
    blocks: wp.int32,
    res: wp.int32,
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    screen: wp.float32,
    b: wp.array[wp.float32],
    scale: wp.float32,
    warm: wp.int32,
    x: wp.array[wp.float32],
    tol_sq: wp.float64,
    out_r: wp.array[wp.float32],
    out_dots: wp.array[wp.float64],
    out_state: wp.array[wp.int32],
) -> None:
    # The first residual, ``scale * b - A x`` from a warm start and ``scale * b`` from zero, and the
    # recurrence's seeds (``poisson_cg_seed``). ``poisson_rhs`` does both for the dense grid's.
    blk, t = wp.tid()
    side = (res + 1) // 2
    walk = poisson_cell_range(blk, t, blocks, side * side * side)
    acc = wp.float32(0.0)
    for c in range(walk[0], walk[1], walk[2]):
        cell = unravel_cube(c, side)
        for corner in range(8):
            g = poisson_cell_node(cell, corner)
            if poisson_in_grid(g, res):
                idx = poisson_grid_index(g[0], g[1], g[2], res)
                value = scale * b[idx]
                acc += value * value
                if warm != 0:
                    weight = poisson_weight_at(weights, marks, res, g[0], g[1], g[2])
                    value -= screened_laplacian_value(
                        wp.float32(1.0), x, weight, screen, res, g[0], g[1], g[2]
                    )
                out_r[idx] = value
    poisson_cg_seed(blk, t, blocks, acc, tol_sq, out_dots, out_state)


@wp.func
def poisson_cg_gamma_block(t: wp.int32, blocks: wp.int32, dots: wp.array[wp.float64]) -> None:
    # The one block of ``poisson_cg_gamma``, lane ``t``.
    gamma = poisson_cg_total(t, blocks, dots)
    if t == 0:
        dots[POISSON_CG_BETA] = gamma / dots[POISSON_CG_GAMMA]
        dots[POISSON_CG_GAMMA] = gamma


@wp.kernel(enable_backward=False)
def poisson_cg_gamma(blocks: wp.int32, dots: wp.array[wp.float64]) -> None:
    # ``gamma = r.u`` from the shares the V-cycle's last launch stored, and ``beta``.
    _block, t = wp.tid()
    poisson_cg_gamma_block(t, blocks, dots)


@wp.func
def poisson_cg_direction_block(
    blk: wp.int32,
    t: wp.int32,
    blocks: wp.int32,
    res: wp.int32,
    maxiter: wp.int32,
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    screen: wp.float32,
    u: wp.array[wp.float32],
    state: wp.array[wp.int32],
    p: wp.array[wp.float32],
    dots: wp.array[wp.float64],
) -> None:
    # Block ``blk`` of ``poisson_cg_direction``, lane ``t``. Block-collective.
    beta = wp.float32(dots[POISSON_CG_BETA])
    side = (res + 1) // 2
    walk = poisson_cell_range(blk, t, blocks, side * side * side)
    acc = wp.float32(0.0)
    for c in range(walk[0], walk[1], walk[2]):
        cell = unravel_cube(c, side)
        for corner in range(8):
            g = poisson_cell_node(cell, corner)
            if poisson_in_grid(g, res):
                weight = poisson_weight_at(weights, marks, res, g[0], g[1], g[2])
                row = screened_laplacian_value(
                    wp.float32(1.0), u, weight, screen, res, g[0], g[1], g[2]
                )
                idx = poisson_grid_index(g[0], g[1], g[2], res)
                value = u[idx]
                acc += row * value
                # ``p`` holds nothing before the first round, whose ``beta`` is zero.
                p[idx] = wp.where(beta != 0.0, value + beta * p[idx], value)
    if poisson_cg_stage(blk, t, blocks, acc, dots) != 0:
        delta = poisson_cg_total(t, blocks, dots)
        if t == 0:
            gamma = dots[POISSON_CG_GAMMA]
            curvature = delta - dots[POISSON_CG_BETA] * gamma / dots[POISSON_CG_ALPHA]
            alpha = wp.float64(0.0)
            # ``cg_step_scalars``' test: past the cap or at the round-off floor no step is taken.
            if curvature != wp.float64(0.0) and state[LOOP_ROUND] < maxiter:
                alpha = gamma / curvature
            dots[POISSON_CG_ALPHA] = alpha


@wp.kernel(enable_backward=False)
def poisson_cg_direction(
    blocks: wp.int32,
    res: wp.int32,
    maxiter: wp.int32,
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    screen: wp.float32,
    u: wp.array[wp.float32],
    state: wp.array[wp.int32],
    p: wp.array[wp.float32],
    dots: wp.array[wp.float64],
) -> None:
    # A round's first half: ``p = u + beta p`` in place, and ``alpha = gamma / p.Ap`` from
    # ``p.Ap = u.Au - beta gamma / alpha_old`` (Chronopoulos and Gear's identity), so that the
    # launch's stencil reads the old iterate ``u`` rather than the ``p`` it is writing.
    blk, t = wp.tid()
    poisson_cg_direction_block(
        blk, t, blocks, res, maxiter, weights, marks, screen, u, state, p, dots
    )


@wp.func
def poisson_cg_step_block(
    blk: wp.int32,
    t: wp.int32,
    blocks: wp.int32,
    res: wp.int32,
    maxiter: wp.int32,
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    screen: wp.float32,
    warm: wp.int32,
    p: wp.array[wp.float32],
    x: wp.array[wp.float32],
    r: wp.array[wp.float32],
    dots: wp.array[wp.float64],
    state: wp.array[wp.int32],
) -> None:
    # Block ``blk`` of ``poisson_cg_step``, lane ``t``. Block-collective.
    alpha = wp.float32(dots[POISSON_CG_ALPHA])
    starting = warm == 0 and state[LOOP_ROUND] == 0
    side = (res + 1) // 2
    walk = poisson_cell_range(blk, t, blocks, side * side * side)
    acc = wp.float32(0.0)
    for c in range(walk[0], walk[1], walk[2]):
        cell = unravel_cube(c, side)
        for corner in range(8):
            g = poisson_cell_node(cell, corner)
            if poisson_in_grid(g, res):
                weight = poisson_weight_at(weights, marks, res, g[0], g[1], g[2])
                row = screened_laplacian_value(
                    wp.float32(1.0), p, weight, screen, res, g[0], g[1], g[2]
                )
                idx = poisson_grid_index(g[0], g[1], g[2], res)
                step = wp.where(alpha != 0.0, alpha * p[idx], 0.0)
                # A solve from zero never reads ``x`` before its first round has written it.
                if starting:
                    x[idx] = step
                else:
                    x[idx] += step
                value = r[idx] - wp.where(alpha != 0.0, alpha * row, 0.0)
                r[idx] = value
                acc += value * value
    if poisson_cg_stage(blk, t, blocks, acc, dots) != 0:
        residual = poisson_cg_total(t, blocks, dots)
        if t == 0:
            dots[POISSON_CG_RESIDUAL] = residual
            stepped = dots[POISSON_CG_ALPHA] != wp.float64(0.0)
            rounds = state[LOOP_ROUND] + wp.where(stepped, 1, 0)
            state[LOOP_ROUND] = rounds
            # A NaN residual fails the test and stops the loop, as ``cg_step_scalars`` has it.
            going = stepped and rounds < maxiter and residual > dots[POISSON_CG_THRESHOLD]
            state[LOOP_CONDITION] = wp.where(going, 1, 0)


@wp.kernel(enable_backward=False)
def poisson_cg_step(
    blocks: wp.int32,
    res: wp.int32,
    maxiter: wp.int32,
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    screen: wp.float32,
    warm: wp.int32,
    p: wp.array[wp.float32],
    x: wp.array[wp.float32],
    r: wp.array[wp.float32],
    dots: wp.array[wp.float64],
    state: wp.array[wp.int32],
) -> None:
    # A round's second half: ``x += alpha p`` and ``r -= alpha A p``, with ``A p`` formed where
    # it is used, then the residual's test.
    blk, t = wp.tid()
    poisson_cg_step_block(
        blk, t, blocks, res, maxiter, weights, marks, screen, warm, p, x, r, dots, state
    )


@wp.kernel(enable_backward=False)
def poisson_rhs(
    blocks: wp.int32,
    vx: wp.array[wp.float32],
    vy: wp.array[wp.float32],
    vz: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    res: wp.int32,
    tol_sq: wp.float64,
    out_b: wp.array[wp.float32],
    out_dots: wp.array[wp.float64],
    out_state: wp.array[wp.int32],
) -> None:
    # The dense solve's right-hand side, the negative divergence of the density-normalized field,
    # which is its first residual, and the recurrence's seeds (``poisson_cg_seed``).
    blk, t = wp.tid()
    # The empty brick map: a dense grid.
    dense = wp.array(ptr=wp.uint64(0), shape=(0,), dtype=wp.int32)
    side = (res + 1) // 2
    walk = poisson_cell_range(blk, t, blocks, side * side * side)
    acc = wp.float32(0.0)
    for c in range(walk[0], walk[1], walk[2]):
        cell = unravel_cube(c, side)
        for corner in range(8):
            g = poisson_cell_node(cell, corner)
            if poisson_in_grid(g, res):
                value = normalized_divergence(vx, vy, vz, weights, dense, 0, res, g[0], g[1], g[2])
                out_b[poisson_grid_index(g[0], g[1], g[2], res)] = value
                acc += value * value
    poisson_cg_seed(blk, t, blocks, acc, tol_sq, out_dots, out_state)


@wp.func
def poisson_prolong_node(
    coarse: wp.array[wp.float32], res_c: wp.int32, i: wp.int32, j: wp.int32, k: wp.int32
) -> wp.float32:
    # ``(P coarse)`` at fine node ``(i, j, k)``, trilinear factor-2 prolongation:
    # ``res_f - 1 == 2 * (res_c - 1)``, so fine node ``i`` sits at coarse coordinate ``i / 2``.
    # The V-cycle's own forms of it are ``poisson_stencil_prolong`` and
    # ``poisson_prolong_with_laplacian``.
    return poisson_sample_grid(
        coarse, res_c, wp.float32(i) * 0.5, wp.float32(j) * 0.5, wp.float32(k) * 0.5
    )


# ---------------------------------------------------------------------------
# Geometric multigrid V-cycle for the dense grid's screened Poisson solve
# ---------------------------------------------------------------------------
#
# The preconditioner ``reconstruction._PoissonMultigrid`` applies inside the conjugate gradient, on
# the nested node grids ``res_{l+1} = (res_l - 1) / 2 + 1``. Level ``l``'s operator is
# ``2 ** l * L_l + screen * W_l`` with ``W_{l+1} = P^T W_l``: the Galerkin product ``P^T A P`` of
# the 7-point index-space Laplacian under trilinear ``P`` is a 27-point stencil whose action on
# smooth modes tends to twice the coarse 7-point one (and ``P^T diag(W) P`` has row sums ``P^T W``),
# so this is that product rediscretized -- spectrally within a factor of four of it, which is all a
# preconditioner needs, and still matrix-free. Restriction is ``P^T``, and each level smooths after
# the correction in the reverse of the order it smoothed before it, which keeps the cycle symmetric.
#
# **The finest level's cost is the bytes it moves**, so of its one damped-Jacobi sweep a side it
# stores neither the sweep from zero (``omega D^-1 b``), formed from ``b`` where the residual reads
# it (``poisson_mg_start_residual_node``), nor the corrected start, formed where the last sweep
# reads it (``poisson_mg_prolong_smooth_cell``). The screening weights are zero away from the
# samples, so a node reads its weight only in a brick marked as near one (``poisson_mark_near``,
# ``poisson_weight_at``).
#
# **The coarser levels smooth harder**, by red-black Gauss-Seidel sweeps in place: that is where
# the preconditioner falls short, since a coarse level sees the screening of a dense cloud lumped on
# its diagonal. Rounds to ``1e-5`` at depth 8 (``lucy`` / ``dragon`` / ``bunny``): one Jacobi sweep
# at every level 25 / 20 / 14, two red-black sweeps more a side below the finest 15 / 12 / 9, and
# the same on the finest level too 13 / 11 / 9, not worth its launches over the whole lattice.
POISSON_MG_OMEGA = wp.float32(6.0 / 7.0)


@wp.func
def poisson_restrict_weight(di: wp.int32, dj: wp.int32, dk: wp.int32) -> wp.float32:
    # The restriction's weight of the fine node at offset ``(di, dj, dk)`` (each in ``-1..1``) from
    # a coarse node's: ``1`` per axis on the node itself, ``1/2`` either side. Powers of two, so
    # every product with it is exact and a sum of them takes the same bits in any kernel (the
    # octree backend restricts over a sparse layout in the same order).
    wi = wp.where(di == 0, wp.float32(1.0), wp.float32(0.5))
    wj = wp.where(dj == 0, wp.float32(1.0), wp.float32(0.5))
    wk = wp.where(dk == 0, wp.float32(1.0), wp.float32(0.5))
    return wi * wj * wk


@wp.func
def poisson_restrict_node(
    fine: wp.array[wp.float32], res_f: wp.int32, ci: wp.int32, cj: wp.int32, ck: wp.int32
) -> wp.float32:
    # ``(P^T fine)`` at coarse node ``(ci, cj, ck)``: the exact adjoint of
    # ``poisson_prolong_node``. The coarse node sits on fine node ``2 (ci, cj, ck)`` and gathers the
    # ``3^3`` fine nodes around it at weight ``1`` per axis on the node itself and ``1/2`` either
    # side, skipping those outside the grid -- exactly the fine nodes whose interpolation reads it.
    acc = wp.float32(0.0)
    for di in range(-1, 2):
        fi = 2 * ci + di
        if fi >= 0 and fi < res_f:
            for dj in range(-1, 2):
                fj = 2 * cj + dj
                if fj >= 0 and fj < res_f:
                    for dk in range(-1, 2):
                        fk = 2 * ck + dk
                        if fk >= 0 and fk < res_f:
                            acc += (
                                poisson_restrict_weight(di, dj, dk)
                                * fine[poisson_grid_index(fi, fj, fk, res_f)]
                            )
    return acc


@wp.func
def poisson_mark_near(
    marks: wp.array[wp.int32], res: wp.int32, reach: wp.int32, i: wp.int32, j: wp.int32, k: wp.int32
) -> None:
    # Mark every ``8**3``-node brick of the ``res**3`` grid holding a node within ``reach < 4`` of
    # node ``(i, j, k)`` along each axis: those of the box's eight corners.
    side = poisson_mark_side(res)
    for c in range(8):
        o = cube_corner_offset(c)
        a = wp.clamp(i + (2 * o[0] - 1) * reach, 0, res - 1) >> 3
        b = wp.clamp(j + (2 * o[1] - 1) * reach, 0, res - 1) >> 3
        d = wp.clamp(k + (2 * o[2] - 1) * reach, 0, res - 1) >> 3
        slot = (a * side + b) * side + d
        if marks[slot] == 0:
            marks[slot] = 1


@wp.func
def poisson_start_at(
    b: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    screen: wp.float32,
    res: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.float32:
    # The finest level's sweep from zero, ``omega D^-1 b``, at one node; zero outside the grid,
    # where the reads are clamped rather than skipped so that a caller's neighbours load together.
    ci = wp.clamp(i, 0, res - 1)
    cj = wp.clamp(j, 0, res - 1)
    ck = wp.clamp(k, 0, res - 1)
    idx = poisson_grid_index(ci, cj, ck, res)
    diagonal = poisson_neighbor_degree(ci, cj, ck, res) + screen * weights[idx]
    inside = ci == i and cj == j and ck == k
    return wp.where(inside, POISSON_MG_OMEGA, 0.0) * b[idx] / diagonal


@wp.func
def poisson_start_row(
    b: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    screen: wp.float32,
    res: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.vec4:
    # What the finest level's two launches read of its sweep from zero ``x = omega D^-1 b`` at a
    # node, with ``x`` formed from ``b`` and stored nowhere: the node's scaling ``omega / D``, the
    # sum of ``x`` over its neighbours, its degree and its weight. With no weight near and no wall
    # close the scaling is one constant.
    if wp.min(wp.min(i, j), k) >= 2 and wp.max(wp.max(i, j), k) < res - 2:
        if not poisson_near_sample(marks, res, i, j, k):
            scaling = POISSON_MG_OMEGA / 6.0
            around = scaling * poisson_neighbor_sum(b, res, i, j, k)
            return wp.vec4(scaling, around, 6.0, 0.0)
    weight = weights[poisson_grid_index(i, j, k, res)]
    degree = poisson_neighbor_degree(i, j, k, res)
    around = wp.float32(0.0)
    for side in range(2):
        step = 2 * side - 1
        around += poisson_start_at(b, weights, screen, res, i + step, j, k)
        around += poisson_start_at(b, weights, screen, res, i, j + step, k)
        around += poisson_start_at(b, weights, screen, res, i, j, k + step)
    return wp.vec4(POISSON_MG_OMEGA / (degree + screen * weight), around, degree, weight)


@wp.func
def poisson_mg_start_residual_node(
    b: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    screen: wp.float32,
    res: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.float32:
    # ``b - A x`` at one node for the finest level's sweep from zero (``poisson_start_row``).
    #
    # Declined: restricting it in the same launch, ``P^T (b - A x)`` as one 81-node stencil of ``b``
    # a coarse node, which stores nothing. 3x this launch and the restriction at 513 nodes a side:
    # each warp fetches 21 rows of ``b``, and it took 143 registers.
    row = poisson_start_row(b, weights, marks, screen, res, i, j, k)
    value = b[poisson_grid_index(i, j, k, res)]
    return value - screened_row_value(
        wp.float32(1.0), row[2], row[1], screen, row[3], row[0] * value
    )


@wp.func
def poisson_face_mean(
    coarse: wp.array[wp.float32], res_c: wp.int32, corner: wp.vec3i, u: wp.vec3i, v: wp.vec3i
) -> wp.float32:
    # The mean of ``coarse`` at ``corner``, ``corner + u``, ``corner + v`` and ``corner + u + v``.
    stride = wp.vec3i(res_c * res_c, res_c, 1)
    base = wp.dot(corner, stride)
    du = wp.dot(u, stride)
    dv = wp.dot(v, stride)
    return wp.float32(0.25) * (
        (coarse[base] + coarse[base + du]) + (coarse[base + dv] + coarse[base + du + dv])
    )


@wp.func
def poisson_prolong_with_laplacian(
    coarse: wp.array[wp.float32], res_c: wp.int32, i: wp.int32, j: wp.int32, k: wp.int32
) -> wp.vec2:
    # ``(P c, L P c)`` at a fine node: ``poisson_prolong_node``'s value and the 7-point Neumann
    # Laplacian of the prolonged field, whose neighbours are not evaluated. Along an axis the
    # field is linear between coarse nodes, so its second difference is zero at an odd coordinate
    # and half the coarse field's at an even one, interpolated across the other two; the coarse
    # neighbour past a wall is the wall's own value, which is the one-sided difference there.
    odd = wp.vec3i(i & 1, j & 1, k & 1)
    base = wp.vec3i(i >> 1, j >> 1, k >> 1)
    ei = wp.vec3i(odd[0], 0, 0)
    ej = wp.vec3i(0, odd[1], 0)
    ek = wp.vec3i(0, 0, odd[2])
    value = wp.float32(0.5) * (
        poisson_face_mean(coarse, res_c, base, ej, ek)
        + poisson_face_mean(coarse, res_c, base + ei, ej, ek)
    )
    lap = wp.float32(0.0)
    if odd[0] == 0:
        low = wp.vec3i(wp.max(base[0] - 1, 0), base[1], base[2])
        high = wp.vec3i(wp.min(base[0] + 1, res_c - 1), base[1], base[2])
        lap += value - wp.float32(0.5) * (
            poisson_face_mean(coarse, res_c, low, ej, ek)
            + poisson_face_mean(coarse, res_c, high, ej, ek)
        )
    if odd[1] == 0:
        low = wp.vec3i(base[0], wp.max(base[1] - 1, 0), base[2])
        high = wp.vec3i(base[0], wp.min(base[1] + 1, res_c - 1), base[2])
        lap += value - wp.float32(0.5) * (
            poisson_face_mean(coarse, res_c, low, ei, ek)
            + poisson_face_mean(coarse, res_c, high, ei, ek)
        )
    if odd[2] == 0:
        low = wp.vec3i(base[0], base[1], wp.max(base[2] - 1, 0))
        high = wp.vec3i(base[0], base[1], wp.min(base[2] + 1, res_c - 1))
        lap += value - wp.float32(0.5) * (
            poisson_face_mean(coarse, res_c, low, ei, ej)
            + poisson_face_mean(coarse, res_c, high, ei, ej)
        )
    return wp.vec2(value, lap)


PoissonStencil = wp.types.vector(length=27, dtype=wp.float32)


@wp.func
def poisson_axis_value(center: wp.float32, above: wp.float32, odd: wp.int32) -> wp.float32:
    # A linear field's value along one axis: at a coarse node, or half way to the one above.
    return wp.where(odd == 0, center, wp.float32(0.5) * (center + above))


@wp.func
def poisson_axis_difference(
    below: wp.float32, center: wp.float32, above: wp.float32, odd: wp.int32
) -> wp.float32:
    # Minus that field's second difference there: zero half way, where it is linear.
    return wp.where(odd == 0, center - wp.float32(0.5) * (below + above), wp.float32(0.0))


@wp.func
def poisson_stencil_prolong(coarse: PoissonStencil, corner: wp.vec3i) -> wp.vec2:
    # ``poisson_prolong_with_laplacian`` at fine offset ``corner`` (0 or 1 an axis) from the coarse
    # node whose ``3**3`` neighbourhood is ``coarse``, row-major: the value and minus the second
    # difference of a product of linear functions, an axis at a time.
    oi = corner[0]
    oj = corner[1]
    ok = corner[2]
    v1 = poisson_axis_value(coarse[4], coarse[5], ok)
    v2 = poisson_axis_value(coarse[7], coarse[8], ok)
    v3 = poisson_axis_value(coarse[10], coarse[11], ok)
    v4 = poisson_axis_value(coarse[13], coarse[14], ok)
    v5 = poisson_axis_value(coarse[16], coarse[17], ok)
    v6 = poisson_axis_value(coarse[19], coarse[20], ok)
    v7 = poisson_axis_value(coarse[22], coarse[23], ok)
    v8 = poisson_axis_value(coarse[25], coarse[26], ok)
    d4 = poisson_axis_difference(coarse[12], coarse[13], coarse[14], ok)
    d5 = poisson_axis_difference(coarse[15], coarse[16], coarse[17], ok)
    d7 = poisson_axis_difference(coarse[21], coarse[22], coarse[23], ok)
    d8 = poisson_axis_difference(coarse[24], coarse[25], coarse[26], ok)
    w0 = poisson_axis_value(v1, v2, oj)
    w1 = poisson_axis_value(v4, v5, oj)
    w2 = poisson_axis_value(v7, v8, oj)
    lap = (
        poisson_axis_difference(w0, w1, w2, oi)
        + poisson_axis_value(
            poisson_axis_difference(v3, v4, v5, oj), poisson_axis_difference(v6, v7, v8, oj), oi
        )
        + poisson_axis_value(poisson_axis_value(d4, d5, oj), poisson_axis_value(d7, d8, oj), oi)
    )
    return wp.vec2(poisson_axis_value(w1, w2, oi), lap)


@wp.func
def poisson_mg_prolong_smooth_cell(
    coarse: wp.array[wp.float32],
    res_c: wp.int32,
    b: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    screen: wp.float32,
    res: wp.int32,
    cell: wp.vec3i,
    out_x: wp.array[wp.float32],
) -> wp.float32:
    # The finest level's way up over one cell (``poisson_cell_node``), whose first node is the
    # coarse node of the same index: at each node the sweep from zero corrected by the coarse
    # solution, ``y = omega D^-1 b + P c``, and the second damped-Jacobi sweep
    # ``x = y + omega D^-1 (b - A y)``, with ``y`` never stored -- ``A y``'s neighbours are the
    # start's, read off ``b`` (``poisson_start_row``), and ``L P c``. Returns the cell's ``b.x``.
    base = poisson_grid_index(cell[0], cell[1], cell[2], res_c)
    stencil = PoissonStencil()
    # A coarse neighbour past a wall is the wall's own value (``poisson_prolong_with_laplacian``).
    for di in range(3):
        si = wp.clamp(cell[0] + di - 1, 0, res_c - 1) - cell[0]
        for dj in range(3):
            sj = wp.clamp(cell[1] + dj - 1, 0, res_c - 1) - cell[1]
            for dk in range(3):
                sk = wp.clamp(cell[2] + dk - 1, 0, res_c - 1) - cell[2]
                stencil[9 * di + 3 * dj + dk] = coarse[base + (si * res_c + sj) * res_c + sk]
    dot = wp.float32(0.0)
    for corner in range(8):
        g = poisson_cell_node(cell, corner)
        if poisson_in_grid(g, res):
            prolonged = poisson_stencil_prolong(stencil, cube_corner_offset(corner))
            row = poisson_start_row(b, weights, marks, screen, res, g[0], g[1], g[2])
            idx = poisson_grid_index(g[0], g[1], g[2], res)
            value = b[idx]
            start = row[0] * value
            corrected = start + prolonged[0]
            applied = (row[2] * start - row[1]) + prolonged[1] + screen * row[3] * corrected
            x = corrected + row[0] * (value - applied)
            out_x[idx] = x
            dot += value * x
    return dot


@wp.func
def poisson_mg_prolong_smooth_block(
    blk: wp.int32,
    t: wp.int32,
    blocks: wp.int32,
    coarse: wp.array[wp.float32],
    res_c: wp.int32,
    b: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    screen: wp.float32,
    res: wp.int32,
    out_x: wp.array[wp.float32],
    dots: wp.array[wp.float64],
) -> None:
    # Block ``blk`` of ``poisson_mg_prolong_smooth``, lane ``t``. Block-collective.
    walk = poisson_cell_range(blk, t, blocks, res_c * res_c * res_c)
    acc = wp.float32(0.0)
    for c in range(walk[0], walk[1], walk[2]):
        acc += poisson_mg_prolong_smooth_cell(
            coarse, res_c, b, weights, marks, screen, res, unravel_cube(c, res_c), out_x
        )
    total = block_sum(acc)
    if t == 0:
        dots[POISSON_CG_HEAD + blk] = wp.float64(total)


@wp.kernel(enable_backward=False)
def poisson_mg_start_residual(
    b: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    screen: wp.float32,
    res: wp.int32,
    out_residual: wp.array[wp.float32],
) -> None:
    # The finest level's sweep from zero and its residual, a thread a cell (``poisson_cell_node``).
    ci, cj, ck = wp.tid()
    for corner in range(8):
        g = poisson_cell_node(wp.vec3i(ci, cj, ck), corner)
        if poisson_in_grid(g, res):
            out_residual[poisson_grid_index(g[0], g[1], g[2], res)] = (
                poisson_mg_start_residual_node(b, weights, marks, screen, res, g[0], g[1], g[2])
            )


@wp.kernel(enable_backward=False)
def poisson_mg_restrict(
    fine: wp.array[wp.float32], res: wp.int32, res_c: wp.int32, out_coarse: wp.array[wp.float32]
) -> None:
    # ``P^T fine``, one thread a coarse node.
    ci, cj, ck = wp.tid()
    out_coarse[poisson_grid_index(ci, cj, ck, res_c)] = poisson_restrict_node(fine, res, ci, cj, ck)


@wp.kernel(enable_backward=False)
def poisson_mg_prolong_smooth(
    blocks: wp.int32,
    coarse: wp.array[wp.float32],
    res_c: wp.int32,
    b: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    screen: wp.float32,
    res: wp.int32,
    out_x: wp.array[wp.float32],
    out_dots: wp.array[wp.float64],
) -> None:
    # The finest level's way up, a lane a cell, and a share of ``gamma = b.x`` a block, which
    # ``poisson_cg_gamma`` adds: the last block's fold (``poisson_cg_stage``) took this kernel from
    # 76 registers to 86, and two blocks an SM where three fit (1.3-1.45x).
    blk, t = wp.tid()
    poisson_mg_prolong_smooth_block(
        blk, t, blocks, coarse, res_c, b, weights, marks, screen, res, out_x, out_dots
    )


# The coarser levels. A side is odd, so a node's colour -- the parity of ``i + j + k`` -- is its
# flat index's, and a pass over one colour is ``flat = 2 h + colour``. A red-black sweep is red then
# black before the correction and black then red after it.
POISSON_RED = 0
POISSON_BLACK = 1


@wp.func
def poisson_relax_node(
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    res: wp.int32,
    b: wp.array[wp.float32],
    x: wp.array[wp.float32],
    flat: wp.int32,
) -> None:
    # One node's Gauss-Seidel update in place: the value its row takes from its neighbours, which
    # are all of the other colour.
    g = unravel_cube(flat, res)
    diagonal = screened_laplacian_diagonal(lap, weights[flat], screen, res, g[0], g[1], g[2])
    x[flat] = (b[flat] + lap * poisson_neighbor_sum(x, res, g[0], g[1], g[2])) / diagonal


@wp.func
def poisson_relax_start_node(
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    res: wp.int32,
    b: wp.array[wp.float32],
    x: wp.array[wp.float32],
    flat: wp.int32,
) -> None:
    # The first red pass from a zero guess, which reads no neighbour.
    g = unravel_cube(flat, res)
    x[flat] = b[flat] / screened_laplacian_diagonal(
        lap, weights[flat], screen, res, g[0], g[1], g[2]
    )


@wp.func
def poisson_relax_corrected_node(
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    res: wp.int32,
    b: wp.array[wp.float32],
    coarse: wp.array[wp.float32],
    res_c: wp.int32,
    x: wp.array[wp.float32],
    flat: wp.int32,
) -> None:
    # The coarse-grid correction and the first black pass after it: ``x + P c`` is formed only at
    # the red neighbours a black node reads (their sum is ``deg P c - L P c`` more than ``x``'s),
    # and stored nowhere, since the red pass that follows overwrites every red node from the black
    # ones.
    g = unravel_cube(flat, res)
    prolonged = poisson_prolong_with_laplacian(coarse, res_c, g[0], g[1], g[2])
    degree = poisson_neighbor_degree(g[0], g[1], g[2], res)
    around = poisson_neighbor_sum(x, res, g[0], g[1], g[2]) + (degree * prolonged[0] - prolonged[1])
    diagonal = screened_laplacian_diagonal(lap, weights[flat], screen, res, g[0], g[1], g[2])
    x[flat] = (b[flat] + lap * around) / diagonal


@wp.func
def poisson_mg_restrict_red_node(
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    res: wp.int32,
    b: wp.array[wp.float32],
    x: wp.array[wp.float32],
    ci: wp.int32,
    cj: wp.int32,
    ck: wp.int32,
) -> wp.float32:
    # ``P^T (b - A x)`` at one coarse node after a black pass, which left every black residual zero:
    # the coarse node's own fine node and the twelve red ones at two steps are all it reads.
    acc = wp.float32(0.0)
    for di in range(-1, 2):
        for dj in range(-1, 2):
            for dk in range(-1, 2):
                if (di + dj + dk) % 2 == 0:
                    i = 2 * ci + di
                    j = 2 * cj + dj
                    k = 2 * ck + dk
                    if wp.min(wp.min(i, j), k) >= 0 and wp.max(wp.max(i, j), k) < res:
                        acc += poisson_restrict_weight(di, dj, dk) * (
                            b[poisson_grid_index(i, j, k, res)]
                            - screened_laplacian_row(lap, x, weights, screen, res, i, j, k)
                        )
    return acc


# Red-black sweeps a side at the first coarser level and at every one below it. The first is an
# eighth of the lattice, where a sweep is still bytes: a second one there took no round off. The
# ones below cost their launches, and a third sweep paid at depth 8 and up (``lucy``, depth 9:
# 22, 17, 15 and 15 rounds with 1 to 4, the solve's device time 1.39, 1.11, 1 and 1.01x).
POISSON_MG_SWEEPS_FIRST = 1
POISSON_MG_SWEEPS = 3


@wp.func
def poisson_mg_sweeps(level: wp.int32) -> wp.int32:
    return wp.where(level == 1, POISSON_MG_SWEEPS_FIRST, POISSON_MG_SWEEPS)


@wp.kernel(enable_backward=False)
def poisson_mg_relax(
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    res: wp.int32,
    b: wp.array[wp.float32],
    color: wp.int32,
    zero: wp.int32,
    coarse: wp.array[wp.float32],
    res_c: wp.int32,
    x: wp.array[wp.float32],
) -> None:
    # One colour's pass over a coarser level, a thread a node: from a zero guess with ``zero`` set,
    # after the correction by ``coarse`` when that is given, plain otherwise.
    flat = 2 * wp.int32(wp.tid()) + color
    if zero != 0:
        poisson_relax_start_node(lap, weights, screen, res, b, x, flat)
    elif res_c != 0:
        poisson_relax_corrected_node(lap, weights, screen, res, b, coarse, res_c, x, flat)
    else:
        poisson_relax_node(lap, weights, screen, res, b, x, flat)


@wp.kernel(enable_backward=False)
def poisson_mg_restrict_red(
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    res: wp.int32,
    b: wp.array[wp.float32],
    x: wp.array[wp.float32],
    res_c: wp.int32,
    out_coarse: wp.array[wp.float32],
) -> None:
    ci, cj, ck = wp.tid()
    out_coarse[poisson_grid_index(ci, cj, ck, res_c)] = poisson_mg_restrict_red_node(
        lap, weights, screen, res, b, x, ci, cj, ck
    )


@wp.kernel(enable_backward=False)
def poisson_mg_coarsen(
    weights: wp.array[wp.float32],
    res_f: wp.int32,
    res_c: wp.int32,
    marks: wp.array[wp.int32],
    out_weights: wp.array[wp.float32],
) -> None:
    # One V-cycle level's screening from the level above, ``W_c = P^T W_f``; with ``marks`` (the
    # finest level's), the bricks within two nodes of a weight too.
    ci, cj, ck = wp.tid()
    poisson_mg_coarsen_node(weights, res_f, res_c, marks, out_weights, ci, cj, ck)


@wp.func
def poisson_mg_coarsen_node(
    weights: wp.array[wp.float32],
    res_f: wp.int32,
    res_c: wp.int32,
    marks: wp.array[wp.int32],
    out_weights: wp.array[wp.float32],
    ci: wp.int32,
    cj: wp.int32,
    ck: wp.int32,
) -> None:
    # ``poisson_mg_coarsen`` at one coarse node. A positive coarse weight has a fine one within a
    # node of its own fine node, hence the reach of three.
    weight = poisson_restrict_node(weights, res_f, ci, cj, ck)
    out_weights[poisson_grid_index(ci, cj, ck, res_c)] = weight
    if marks.shape[0] != 0 and weight > 0.0:
        poisson_mark_near(marks, res_f, 3, 2 * ci, 2 * cj, 2 * ck)


# Each V-cycle vector starts on a multiple of this many elements, as ``_launch.carve`` places a
# table (``reconstruction._PoissonMultigrid`` cuts its views at the same starts).
POISSON_MG_ALIGN = 32


@wp.func
def poisson_mg_stride(res: wp.int32) -> wp.int32:
    # A ``res**3`` vector's footprint, rounded up to ``POISSON_MG_ALIGN``.
    return (res * res * res + POISSON_MG_ALIGN - 1) // POISSON_MG_ALIGN * POISSON_MG_ALIGN


@wp.struct
class PoissonLevel:
    """One coarser V-cycle level: its grid, operator scale and vectors."""

    res: wp.int32
    lap: wp.float32
    weights: wp.array[wp.float32]
    x: wp.array[wp.float32]
    b: wp.array[wp.float32]


@wp.func
def poisson_mg_level(
    res0: wp.int32, level: wp.int32, storage: wp.array[wp.float32]
) -> PoissonLevel:
    # Level ``level >= 1`` below a ``res0`` grid, in the one-buffer layout
    # ``reconstruction._PoissonMultigrid`` cuts: per level its weights, ``x`` and ``b``, each
    # ``res**3`` long at a ``poisson_mg_stride`` stride.
    res = (res0 - 1) // 2 + 1
    offset = wp.int32(0)
    for _ in range(1, level):
        offset += 3 * poisson_mg_stride(res)
        res = (res - 1) // 2 + 1
    stride = poisson_mg_stride(res)
    n = res * res * res
    out = PoissonLevel()
    out.res = res
    out.lap = wp.float32(1 << level)
    out.weights = storage[offset : offset + n]
    out.x = storage[offset + stride : offset + stride + n]
    out.b = storage[offset + 2 * stride : offset + 2 * stride + n]
    return out


@wp.func
def poisson_relax_pass(
    t: wp.int32, level: PoissonLevel, screen: wp.float32, color: wp.int32, zero: wp.bool
) -> None:
    # Lane ``t`` of one colour's pass over ``level``. Block-collective.
    for flat in range(2 * t + color, level.res * level.res * level.res, 2 * wp.block_dim()):
        if zero:
            poisson_relax_start_node(
                level.lap, level.weights, screen, level.res, level.b, level.x, flat
            )
        else:
            poisson_relax_node(level.lap, level.weights, screen, level.res, level.b, level.x, flat)
    sync_block()


@wp.func
def poisson_mg_block_cycle(
    t: wp.int32,
    res0: wp.int32,
    first: wp.int32,
    last: wp.int32,
    screen: wp.float32,
    storage: wp.array[wp.float32],
) -> None:
    # Lane ``t`` of the V-cycle over levels ``first`` to ``last``, from ``first``'s ``b`` into its
    # ``x``, every pass strided over the block's lanes with a barrier after it. On CUDA the levels
    # too small to be worth a launch each run here in one block; the CPU device, where a block is
    # one lane, runs every coarser level here.
    for level in range(first, last + 1):
        fine = poisson_mg_level(res0, level, storage)
        if level > first:
            above = poisson_mg_level(res0, level - 1, storage)
            for flat in range(t, fine.res * fine.res * fine.res, wp.block_dim()):
                g = unravel_cube(flat, fine.res)
                fine.b[flat] = poisson_mg_restrict_red_node(
                    above.lap, above.weights, screen, above.res, above.b, above.x, g[0], g[1], g[2]
                )
            sync_block()
        for sweep in range(poisson_mg_sweeps(level)):
            poisson_relax_pass(t, fine, screen, POISSON_RED, sweep == 0)
            poisson_relax_pass(t, fine, screen, POISSON_BLACK, False)
    for step in range(last - first + 1):
        level = last - step
        fine = poisson_mg_level(res0, level, storage)
        for sweep in range(poisson_mg_sweeps(level)):
            if sweep == 0 and level < last:
                below = poisson_mg_level(res0, level + 1, storage)
                n = fine.res * fine.res * fine.res
                for flat in range(2 * t + POISSON_BLACK, n, 2 * wp.block_dim()):
                    poisson_relax_corrected_node(
                        fine.lap, fine.weights, screen, fine.res, fine.b, below.x, below.res,
                        fine.x, flat,
                    )  # fmt: skip
                sync_block()
            elif sweep > 0:
                # The coarsest level's black pass would repeat the one before it.
                poisson_relax_pass(t, fine, screen, POISSON_BLACK, False)
            poisson_relax_pass(t, fine, screen, POISSON_RED, False)


@wp.func
def poisson_mg_block_coarsen(
    t: wp.int32, res0: wp.int32, first: wp.int32, last: wp.int32, storage: wp.array[wp.float32]
) -> None:
    # Lane ``t`` of the weights of levels ``first >= 2`` to ``last``, each from the level above.
    no_marks = wp.array(ptr=wp.uint64(0), shape=(0,), dtype=wp.int32)
    for level in range(first, last + 1):
        above = poisson_mg_level(res0, level - 1, storage)
        below = poisson_mg_level(res0, level, storage)
        for flat in range(t, below.res * below.res * below.res, wp.block_dim()):
            g = unravel_cube(flat, below.res)
            poisson_mg_coarsen_node(
                above.weights, above.res, below.res, no_marks, below.weights, g[0], g[1], g[2]
            )
        sync_block()


# Lanes of the one block that runs every small level on CUDA: 0.8x the time of 256 a cycle, and 1024
# gains nothing more.
POISSON_MG_TAIL_BLOCK_DIM = 512


@wp.kernel(enable_backward=False, module="unique")
def poisson_mg_tail_coarsen(
    res0: wp.int32, first: wp.int32, last: wp.int32, storage: wp.array[wp.float32]
) -> None:
    # One block: ``poisson_mg_block_coarsen``.
    _block, t = wp.tid()
    poisson_mg_block_coarsen(t, res0, first, last, storage)


@wp.kernel(enable_backward=False, module="unique")
def poisson_mg_tail(
    res0: wp.int32,
    first: wp.int32,
    last: wp.int32,
    screen: wp.float32,
    storage: wp.array[wp.float32],
) -> None:
    # One block: ``poisson_mg_block_cycle``.
    _block, t = wp.tid()
    poisson_mg_block_cycle(t, res0, first, last, screen, storage)


@wp.kernel(enable_backward=False)
def poisson_mg_coarsen_serial(
    res0: wp.int32,
    last: wp.int32,
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    storage: wp.array[wp.float32],
) -> None:
    # ``dim=1``, the CPU device's: every level's weights and the finest level's marks in one thread.
    below = poisson_mg_level(res0, 1, storage)
    for ci in range(below.res):
        for cj in range(below.res):
            for ck in range(below.res):
                poisson_mg_coarsen_node(weights, res0, below.res, marks, below.weights, ci, cj, ck)
    poisson_mg_block_coarsen(0, res0, 2, last, storage)


@wp.func
def poisson_mg_vcycle(
    res0: wp.int32,
    last: wp.int32,
    screen: wp.float32,
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    source: wp.array[wp.float32],
    storage: wp.array[wp.float32],
    scratch: wp.array[wp.float32],
    destination: wp.array[wp.float32],
    blocks: wp.int32,
    dots: wp.array[wp.float64],
) -> None:
    # The whole V-cycle in one thread, for the CPU device, in the launches' order. Every pass is out
    # of place or reads only the other colour, so the node order decides nothing.
    below = poisson_mg_level(res0, 1, storage)
    for i in range(res0):
        for j in range(res0):
            for k in range(res0):
                scratch[poisson_grid_index(i, j, k, res0)] = poisson_mg_start_residual_node(
                    source, weights, marks, screen, res0, i, j, k
                )
    for ci in range(below.res):
        for cj in range(below.res):
            for ck in range(below.res):
                below.b[poisson_grid_index(ci, cj, ck, below.res)] = poisson_restrict_node(
                    scratch, res0, ci, cj, ck
                )
    poisson_mg_block_cycle(0, res0, 1, last, screen, storage)
    for blk in range(blocks):
        poisson_mg_prolong_smooth_block(
            blk, 0, blocks, below.x, below.res, source, weights, marks, screen, res0, destination,
            dots,
        )  # fmt: skip


@wp.kernel
def poisson_cg_rounds_serial(
    blocks: wp.int32,
    res: wp.int32,
    maxiter: wp.int32,
    weights: wp.array[wp.float32],
    marks: wp.array[wp.int32],
    screen: wp.float32,
    last: wp.int32,
    storage: wp.array[wp.float32],
    warm: wp.int32,
    r: wp.array[wp.float32],
    u: wp.array[wp.float32],
    p: wp.array[wp.float32],
    scratch: wp.array[wp.float32],
    dots: wp.array[wp.float64],
    state: wp.array[wp.int32],
    x: wp.array[wp.float32],
) -> None:
    # Every round of ``reconstruction._solve_screened_poisson`` on the CPU device, in one launch of
    # one one-lane block: that device runs a launch's blocks one after another and
    # ``wp.capture_while`` there tests the same condition word before each round, so this is the
    # launched loop to the bit (``conjugate_gradient.cg_round_serial``'s argument, for the whole
    # loop).
    while state[LOOP_CONDITION] != 0:
        poisson_mg_vcycle(res, last, screen, weights, marks, r, storage, scratch, u, blocks, dots)
        poisson_cg_gamma_block(0, blocks, dots)
        for blk in range(blocks):
            poisson_cg_direction_block(
                blk, 0, blocks, res, maxiter, weights, marks, screen, u, state, p, dots
            )
        for blk in range(blocks):
            poisson_cg_step_block(
                blk, 0, blocks, res, maxiter, weights, marks, screen, warm, p, x, r, dots, state
            )


@wp.func
def sample_field_at_point(
    field: wp.array[wp.float32],
    res: wp.int32,
    cube_lower: wp.vec3,
    inv_cell: wp.float32,
    point: wp.vec3,
) -> wp.float32:
    # The ``res**3`` node field at a world-space point: its grid coordinate, trilinearly.
    g = (point - cube_lower) * inv_cell
    return poisson_sample_grid(field, res, g[0], g[1], g[2])


@wp.kernel(enable_backward=False)
def sample_field_trilinear(
    field: wp.array[wp.float32],
    res: wp.int32,
    cube_lower: wp.vec3,
    inv_cell: wp.float32,
    points: wp.array[wp.vec3],
    out_values: wp.array[wp.float32],
) -> None:
    # The field at every sample, for the confidence-weighted iso-value; the uniform one sums
    # ``sample_field_at_point`` without storing it (``FIELD_SAMPLE_SUM``).
    s = wp.int32(wp.tid())
    out_values[s] = sample_field_at_point(field, res, cube_lower, inv_cell, points[s])


@wp.struct
class FieldSampleTerms:
    """The samples and the node field ``FIELD_SAMPLE_SUM`` sums ``sample_field_at_point`` over."""

    n: wp.int32
    field: wp.array[wp.float32]
    res: wp.int32
    cube_lower: wp.vec3
    inv_cell: wp.float32
    points: wp.array[wp.vec3]


@wp.func
def field_sample_term(local: wp.int32, offset: wp.int32, terms: FieldSampleTerms) -> wp.float32:
    # The field at sample ``offset + local``, the term of the Poisson iso-value's mean.
    return sample_field_at_point(
        terms.field, terms.res, terms.cube_lower, terms.inv_cell, terms.points[offset + local]
    )


# The uniform iso-value's sum, bit for bit ``reduce.sum`` of what ``sample_field_trilinear`` writes.
FIELD_SAMPLE_SUM = term_sum_1d(field_sample_term, FieldSampleTerms, "poisson_field_sample_sum")


# --------------------------------------------------------------------------------------
# ``resample_uniform(method="meshlab")``: MeshLab's signed distance on its lattice
# --------------------------------------------------------------------------------------
# MeshLab's uniform resampler takes, at each lattice node, the face of least distance under its
# point-face distance, and signs it by that face's normal or, near the face's rim, by the vertex
# normals interpolated there. Its point-face distance is not the Euclidean one: it projects the
# point onto the face's plane, and at the first of the three edges whose inner side the projection
# misses it returns the distance to that edge's segment, which overstates the distance where the
# nearest point is on another edge, so a face can lose the minimum to one farther away. Each such
# distance is still at least the Euclidean distance to its face, which bounds the search below.


@wp.func
def unit_or_zero_d(v: wp.vec3d) -> wp.vec3d:
    # ``v`` over its length, each component divided; the zero vector stays zero.
    length = wp.length(v)
    if length > wp.float64(0.0):
        return wp.vec3d(v[0] / length, v[1] / length, v[2] / length)
    return v


@wp.func
def normal_and_corner_angles(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d) -> tuple[wp.vec3d, wp.vec3d]:
    # A face's unit normal and its angles at ``a``, ``b`` and ``c``.
    e0 = unit_or_zero_d(b - a)
    e1 = unit_or_zero_d(c - b)
    e2 = unit_or_zero_d(a - c)
    one = wp.float64(1.0)
    angles = wp.vec3d(
        wp.acos(wp.clamp(wp.dot(e0, -e2), -one, one)),
        wp.acos(wp.clamp(wp.dot(-e0, e1), -one, one)),
        wp.acos(wp.clamp(wp.dot(-e1, e2), -one, one)),
    )
    return unit_or_zero_d(wp.cross(b - a, c - a)), angles


@wp.kernel
def corner_angle_face_terms(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], out_face_terms: wp.array2d[wp.float64]
) -> None:
    # Face ``f``'s unit normal (columns 0-2) and its angles at corners 0, 1 and 2 (columns 3-5), in
    # ``float64``, for ``corner_angle_weighted_normals``: each vertex walking its row formed the
    # face's normal, three unit edges and arccosine afresh, so a face paid them at all three of its
    # corners. Bit-identical to forming them in the walk; table and walk 0.29-0.30x the walk's
    # device time (sphere_small, dragon), for 48 bytes a face released before the lattice.
    f = wp.int32(wp.tid())
    a, b, c = face_vertices_vec3d(vertices, faces, f)
    normal, angles = normal_and_corner_angles(a, b, c)
    for k in range(3):
        out_face_terms[f, k] = normal[k]
        out_face_terms[f, 3 + k] = angles[k]


@wp.kernel
def corner_angle_weighted_normals(
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    face_terms: wp.array2d[wp.float64],
    out_normals: wp.array[wp.vec3d],
) -> None:
    """
    Each vertex's sum of its faces' unit normals weighted by the face's angle there, unnormalized.

    In ``float64``, over the vertex's row of ``vertex_faces`` in row order (ascending face order
    when the rows are sorted), each face's normal and corner angles read off its
    ``corner_angle_face_terms`` row. A face listed once per corner at the vertex adds each such
    corner; a zero-area face adds nothing, its normal being zero.
    """
    v = wp.int32(wp.tid())
    total = wp.vec3d()
    for slot in range(offsets[v], offsets[v + 1]):
        f = vertex_faces[slot]
        normal = wp.vec3d(face_terms[f, 0], face_terms[f, 1], face_terms[f, 2])
        for k in range(3):
            if faces[3 * f + k] == v:
                total += normal * face_terms[f, 3 + k]
    out_normals[v] = total


@wp.func
def segment_closest_point_d(q: wp.vec3d, v1: wp.vec3d, v2: wp.vec3d) -> wp.vec3d:
    # ``q``'s closest point on the segment ``v1 v2``, by its clamped parameter.
    e = v2 - v1
    t = wp.dot(q - v1, e) / wp.dot(e, e)
    if t < wp.float64(0.0):
        t = wp.float64(0.0)
    elif t > wp.float64(1.0):
        t = wp.float64(1.0)
    return v1 + e * t


@wp.func
def dominant_axis_d(n: wp.vec3d) -> wp.int32:
    # The axis of ``n``'s largest magnitude, the first of two equal ones that wins by ``>`` alone.
    if wp.abs(n[0]) > wp.abs(n[1]):
        if wp.abs(n[0]) > wp.abs(n[2]):
            return 0
        return 2
    if wp.abs(n[1]) > wp.abs(n[2]):
        return 1
    return 2


@wp.func
def edge_test_closest_point(
    q: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, n: wp.vec3d
) -> tuple[wp.vec3d, wp.float64]:
    # MeshLab's point-face distance (the section's comment) and the point it is taken to. ``n`` is
    # the unit normal, zero on a zero-area face, which is measured as the segment across its box.
    # The plane is ``n`` normalized again with its offset at ``a``, as MeshLab forms it. The
    # projection's three edge tests drop ``n``'s dominant axis, scaled by that component so inside
    # is positive whichever way the face points; a projection inside but within ``1e-6`` of twice
    # the area of an edge goes to that edge.
    zero = wp.float64(0.0)
    if n[0] == zero and n[1] == zero and n[2] == zero:
        low = wp.min(a, wp.min(b, c))
        high = wp.max(a, wp.max(b, c))
        point = low
        if wp.length(high - low) > zero:
            point = segment_closest_point_d(q, low, high)
        return point, wp.length(q - point)
    direction = unit_or_zero_d(n)
    d = wp.dot(direction, q) - wp.dot(a, direction)
    p = q - direction * d
    axis = dominant_axis_d(n)
    u = (axis + 1) % 3
    w = (axis + 2) % 3
    s = wp.float64(1.0) / direction[axis]
    e0 = (b - a) * s
    e1 = (c - b) * s
    e2 = (a - c) * s
    b0 = e1[u] * (p[w] - b[w]) - e1[w] * (p[u] - b[u])
    if b0 <= zero:
        point = segment_closest_point_d(q, b, c)
        return point, wp.length(q - point)
    b1 = e2[u] * (p[w] - c[w]) - e2[w] * (p[u] - c[u])
    if b1 <= zero:
        point = segment_closest_point_d(q, c, a)
        return point, wp.length(q - point)
    b2 = e0[u] * (p[w] - a[w]) - e0[w] * (p[u] - a[u])
    if b2 <= zero:
        point = segment_closest_point_d(q, a, b)
        return point, wp.length(q - point)
    least = wp.min(b0, wp.min(b1, b2))
    if least < wp.float64(1e-6) * wp.length(wp.cross(b - a, c - a)):
        point = segment_closest_point_d(q, a, b)
        if least == b0:
            point = segment_closest_point_d(q, b, c)
        elif least == b1:
            point = segment_closest_point_d(q, c, a)
        return point, wp.length(q - point)
    return p, wp.abs(d)


@wp.func
def side_weights(
    a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, p: wp.vec3d
) -> tuple[wp.vec3d, wp.vec3d, wp.bool]:
    # What signs a node whose distance is taken to ``p`` on the face ``(a, b, c)``: the face's unit
    # normal, or, where the last value is set -- one of ``p``'s barycentric coordinates, the second,
    # is under ``1e-5`` (``float32``) -- the vertex normals weighted by those.
    normal = unit_or_zero_d(wp.cross(b - a, c - a))
    # ``p``'s barycentric coordinates in the face, in the plane that drops ``normal``'s dominant
    # axis. A NaN coordinate (a face that projects to a segment) makes all three a third.
    axis = dominant_axis_d(normal)
    u = wp.int32(1)
    w = wp.int32(2)
    if axis == 1:
        u = 0
    elif axis == 2:
        u = 0
        w = 1
    x1 = a[u]
    y1 = a[w]
    x2 = b[u]
    y2 = b[w]
    x3 = c[u]
    y3 = c[w]
    x = p[u]
    y = p[w]
    l1 = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / (
        (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    )
    l2 = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / (
        (y3 - y1) * (x2 - x3) + (x1 - x3) * (y2 - y3)
    )
    l3 = wp.float64(1.0) - l1 - l2
    weights = wp.vec3d(l1, l2, l3)
    if wp.isnan(l1) or wp.isnan(l2) or wp.isnan(l3):
        third = wp.float64(1.0) / wp.float64(3.0)
        weights = wp.vec3d(third, third, third)
    return normal, weights, wp.min(weights) < wp.float64(wp.float32(1e-5))


@wp.func
def side_normal(
    mesh: wp.uint64, vertex_normals: wp.array[wp.vec3d], face: wp.int32, p: wp.vec3d
) -> wp.vec3d:
    # The normal that signs a node whose distance is taken to ``p`` on ``face`` (``side_weights``).
    corner = face * 3
    a = wp.vec3d(wp.mesh_get_point(mesh, corner))
    b = wp.vec3d(wp.mesh_get_point(mesh, corner + 1))
    c = wp.vec3d(wp.mesh_get_point(mesh, corner + 2))
    normal, weights, on_rim = side_weights(a, b, c, p)
    if on_rim:
        normal = (
            vertex_normals[wp.mesh_get_index(mesh, corner)] * weights[0]
            + vertex_normals[wp.mesh_get_index(mesh, corner + 1)] * weights[1]
            + vertex_normals[wp.mesh_get_index(mesh, corner + 2)] * weights[2]
        )
    return normal


# The walk's node stack. Warp's builders make every node at depth 32 a leaf, and the walk pushes
# two children for each node it pops, so it never holds more than 33 entries.
_WALK_STACK = 64
_WalkStack = wp.types.vector(length=_WALK_STACK, dtype=wp.int32)


@wp.func
def box_offset(p: wp.vec3, lower: wp.vec3, upper: wp.vec3) -> wp.vec3:
    # How far ``p`` lies outside the box ``[lower, upper]`` along each axis.
    return wp.max(wp.max(lower - p, p - upper), wp.vec3(0.0, 0.0, 0.0))


@wp.func
def rounding_slack(q: wp.vec3, reach: wp.float32) -> wp.float32:
    # What a ``float32`` test may be off by for rounding the ``float64`` point it is about to ``q``
    # (half a unit in the last place a coordinate) and a distance under ``reach``.
    return wp.float32(2e-7) * wp.max(wp.abs(q)) + wp.float32(1e-6) * reach


@wp.func
def box_gap_exceeds(
    p: wp.vec3, lower: wp.vec3, upper: wp.vec3, bound: wp.float32, slack: wp.float32
) -> wp.bool:
    # Whether the box ``[lower, upper]`` is certainly farther than ``bound`` from the ``float64``
    # point ``p`` was rounded from: its ``float32`` distance from ``p`` (zero inside) less
    # ``slack``, which covers ``p``'s rounding and the distance's own, a lower bound on the
    # distance to anything in it, MeshLab's point-face distance included. A ``float32`` test
    # ahead of the ``float64`` work, which runs at a small fraction of its rate.
    return wp.length(box_offset(p, lower, upper)) - slack > bound


@wp.func
def triangle_gap(
    q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, slack: wp.float32
) -> tuple[wp.float32, wp.float32]:
    # What MeshLab's distance (``edge_test_closest_point``) from the ``float64`` point ``q`` was
    # rounded from to face ``(a, b, c)`` is certainly no less than, and, second, what it is seldom
    # more than: the Euclidean distance with the same room for rounding. It measures to a point
    # of the face, so it is never under the least of ``g . (v - q)`` over the corners for any unit
    # ``g``, and with ``g`` toward the face's nearest point that least is the distance itself: a
    # badly found nearest point only weakens the test. ``slack`` covers ``q``'s rounding, as in
    # ``box_gap_exceeds``, and the last term that of the three products.
    #
    # A face of zero ``float64`` area is measured across its box instead, so a face thin enough
    # for its ``float32`` area to be rounding alone has only its box to go by.
    ra = a - q
    rb = b - q
    rc = c - q
    e1 = b - a
    e2 = c - a
    if not (wp.length(wp.cross(e1, e2)) > wp.float32(1e-5) * wp.length(e1) * wp.length(e2)):
        gap = wp.length(box_offset(q, wp.min(a, wp.min(b, c)), wp.max(a, wp.max(b, c))))
        return gap - slack, gap + slack
    w = closest_point_weights(ra, rb, rc, wp.vec3(0.0, 0.0, 0.0))
    g = wp.normalize(ra * w[0] + rb * w[1] + rc * (wp.float32(1.0) - w[0] - w[1]))
    least = wp.min(wp.dot(g, ra), wp.min(wp.dot(g, rb), wp.dot(g, rc)))
    size = wp.max(wp.length(ra), wp.max(wp.length(rb), wp.length(rc)))
    room = wp.float32(1e-6) * size + slack
    return least - room, least + room


@wp.func
def triangle_gap_exceeds(
    q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, bound: wp.float32, slack: wp.float32
) -> wp.bool:
    # Whether MeshLab's distance to face ``(a, b, c)`` is certainly more than ``bound``.
    least, _most = triangle_gap(q, a, b, c, slack)
    return least > bound


@wp.func
def corners_distance(
    a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, p: wp.vec3d
) -> tuple[wp.vec3d, wp.float64]:
    # ``edge_test_closest_point`` of the face ``(a, b, c)``.
    return edge_test_closest_point(p, a, b, c, unit_or_zero_d(wp.cross(b - a, c - a)))


@wp.func
def meshlab_face_distance(
    mesh: wp.uint64, face: wp.int32, p: wp.vec3d
) -> tuple[wp.vec3d, wp.float64]:
    # ``edge_test_closest_point`` of the mesh's face.
    a = wp.vec3d(wp.mesh_get_point(mesh, face * 3))
    b = wp.vec3d(wp.mesh_get_point(mesh, face * 3 + 1))
    c = wp.vec3d(wp.mesh_get_point(mesh, face * 3 + 2))
    return corners_distance(a, b, c, p)


@wp.func
def nearest_meshlab_face(
    mesh: wp.uint64, p: wp.vec3d, reach: wp.float64, start: wp.int32, start_closest: wp.vec3d
) -> tuple[wp.int32, wp.float64, wp.vec3d]:
    # The face of least ``edge_test_closest_point`` distance from ``p`` (the lower index on a tie),
    # that distance and the point measured to, among ``start``, at the distance ``reach``, and the
    # faces nearer; ``start`` is ``-1`` for the faces strictly under ``reach`` alone. A depth-first
    # walk of the mesh's BVH, nearer child first, that skips a node or a face certainly farther than
    # the best distance found.
    bvh = wp.mesh_get_bvh(mesh)
    best = reach + wp.float64(0.0)
    face = wp.int32(start)
    closest = start_closest
    q = wp.vec3(p)
    slack = rounding_slack(q, wp.float32(reach))
    stack = _WalkStack()
    stack[0] = bvh_root(bvh)
    top = wp.int32(1)
    while top > 0:
        top -= 1
        node = stack[top]
        if box_gap_exceeds(
            q, bvh_node_bound(bvh, node, 0), bvh_node_bound(bvh, node, 1), wp.float32(best), slack
        ):
            continue
        if bvh_node_is_leaf(bvh, node) != 0:
            for position in range(bvh_node_index(bvh, node, 0), bvh_node_index(bvh, node, 1)):
                candidate = bvh_primitive(bvh, position)
                corner = candidate * 3
                a32 = wp.mesh_get_point(mesh, corner)
                b32 = wp.mesh_get_point(mesh, corner + 1)
                c32 = wp.mesh_get_point(mesh, corner + 2)
                if triangle_gap_exceeds(q, a32, b32, c32, wp.float32(best), slack):
                    continue
                point, distance = meshlab_face_distance(mesh, candidate, p)
                if distance < best or (distance == best and face >= 0 and candidate < face):
                    best = distance
                    face = candidate
                    closest = point
            continue
        first = bvh_node_index(bvh, node, 0)
        second = bvh_node_index(bvh, node, 1)
        gap_first = wp.length(
            box_offset(q, bvh_node_bound(bvh, first, 0), bvh_node_bound(bvh, first, 1))
        )
        gap_second = wp.length(
            box_offset(q, bvh_node_bound(bvh, second, 0), bvh_node_bound(bvh, second, 1))
        )
        if gap_first <= gap_second:
            stack[top] = second
            stack[top + 1] = first
        else:
            stack[top] = first
            stack[top + 1] = second
        top += 2
    return face, best, closest


@wp.func
def nearest_meshlab_face_packed(
    mesh: wp.uint64, tree: wp.array[wp.vec4], p: wp.vec3d, reach: wp.float64
) -> tuple[wp.int32, wp.float64, wp.vec3d]:
    # ``nearest_meshlab_face`` over ``tree`` (``_common.point_tree``), the same answer: the faces
    # that may be nearest come from one ``float32`` walk that a warp's lanes share
    # (``packed_tree_near_faces``), and only they are measured in ``float64``, 0.1-0.5 of a face a
    # node where the walk above measures as it goes. Where the least so measured is past the list's
    # margin, which MeshLab's distance to a needle can be, a second list goes as far as that; where
    # a list is full (a point nearest a vertex of many faces), the walk above decides.
    #
    # CUDA new/old over that walk, the kernel at 128 cells a diagonal and an offset of 0.02 of it:
    # ``sphere_small`` 0.15x, ``saddle_graded`` 0.5x, ``bunny`` 0.17x, ``dragon`` 0.18x, ``lucy``
    # 0.33x.
    q = wp.vec3(p)
    best = reach
    face = wp.int32(-1)
    closest = p
    slack = rounding_slack(q, wp.float32(reach))
    margin = wp.float32(2.0) * slack
    for _attempt in range(2):
        near = packed_tree_near_faces(tree, q, wp.float32(reach) + slack, margin)
        if not wp.isfinite(q):
            # A lane with no node, in the call to help the others' walks.
            return face, best, closest
        for k in range(NEAR_FACES):
            candidate = near[k]
            if candidate < 0:
                break
            point, distance = meshlab_face_distance(mesh, candidate, p)
            if distance < best or (distance == best and face >= 0 and candidate < face):
                best = distance
                face = candidate
                closest = point
        over = wp.float32(best) - wp.cast(near[NEAR_FACES + 1], wp.float32)
        if near[NEAR_FACES] >= 0 and over <= margin - slack:
            return face, best, closest
        margin = over + wp.float32(2.0) * slack
    return nearest_meshlab_face(mesh, p, best, face, closest)


@wp.func
def meshlab_lattice_point(
    lower: wp.vec3d, spacing: wp.vec3d, i: wp.int32, j: wp.int32, k: wp.int32
) -> wp.vec3d:
    return wp.vec3d(
        wp.float64(i) * spacing[0] + lower[0],
        wp.float64(j) * spacing[1] + lower[1],
        wp.float64(k) * spacing[2] + lower[2],
    )


@wp.kernel
def meshlab_signed_distance(
    mesh: wp.uint64,
    tree: wp.array[wp.vec4],
    vertex_normals: wp.array[wp.vec3d],
    lower: wp.vec3d,
    spacing: wp.vec3d,
    reach: wp.float64,
    level: wp.float64,
    out_field: wp.array3d[wp.float64],
) -> None:
    """
    MeshLab's signed distance at each lattice node, plus ``level``; NaN where no face is in reach.

    Node ``(i, j, k)`` sits at ``lower + (i, j, k) * spacing``. Its face is
    ``nearest_meshlab_face``'s, and the distance is negative where the node is behind
    ``side_normal``. Two places can sign a node otherwise than MeshLab: an exact tie between faces
    signed apart, which MeshLab gives to the face its kd-tree reaches first and this to the lower
    index, and a sign test at rounding level (vertex normals that cancel), formed here in another
    order of operations. The nodes come by bricks (``array.lattice_brick_node``), as each searches
    the tree: ``tree`` where there is one, the mesh's own where it is ``None``.
    """
    bi, bj, bk, slot = wp.tid()
    node = lattice_brick_node(bi, bj, bk, slot)
    holds = lattice_holds(out_field, node)
    p = meshlab_lattice_point(lower, spacing, node[0], node[1], node[2])
    if tree:
        if not holds:
            p = wp.vec3d(no_point())
        face, best, closest = nearest_meshlab_face_packed(mesh, tree, p, reach)
    else:
        if not holds:
            return
        face, best, closest = nearest_meshlab_face(mesh, p, reach, wp.int32(-1), p)
    if not holds:
        return
    if face < 0:
        out_field[node[0], node[1], node[2]] = wp.float64(wp.nan)
        return
    if wp.dot(p - closest, side_normal(mesh, vertex_normals, face, closest)) < wp.float64(0.0):
        best = -best
    out_field[node[0], node[1], node[2]] = best + level


@wp.func
def least_measured_face(distance: wp.float64, candidate: wp.int32) -> tuple[wp.float64, wp.int32]:
    # The least of a whole warp's distances and the lowest face at it, to every lane.
    least = warp_whole_min_float(distance)
    return least, warp_min(wp.where(distance == least, candidate, INT32_MAX_CONSTANT))


@wp.func
def nearest_meshlab_face_in_runs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    lane: wp.int32,
    p: wp.vec3d,
    reach: wp.float64,
    start: wp.int32,
    slack: wp.float32,
) -> tuple[wp.int32, wp.float64]:
    # ``nearest_meshlab_face`` over ``proximity.face_run_boxes``' tree, to every lane of a whole
    # warp that calls it for one ``p`` (CUDA only): ``closest_face_in_runs``' walk, its lanes
    # measuring in ``float64`` whichever faces of a run ``triangle_gap_exceeds`` leaves.
    n_faces = faces.shape[0] // 3
    firsts, counts, top = run_levels(n_faces)
    gaps = RunGaps()
    nodes = RunLevels()
    best = reach + wp.float64(0.0)
    winner = wp.int32(start)
    q = wp.vec3(p)
    level = top + 0
    node = wp.int32(0)
    gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
    if lane < counts[level]:
        gap = run_gap_sq(lowers, uppers, firsts[level] + lane, q)
    while True:
        nearest, nearest_lane = warp_lane_of_min(gap)
        if wp.sqrt(nearest) - slack > wp.float32(best):
            level += 1
            if level > top:
                break
            gap = gaps[level]
            node = nodes[level]
            continue
        if lane == nearest_lane:
            gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
        child = RUN_FACES * node + nearest_lane
        slot = RUN_FACES * child + lane
        if level == 0:
            distance = wp.float64(wp.inf)
            candidate = wp.int32(INT32_MAX_CONSTANT)
            if slot < n_faces:
                face = ordered_item(order, slot)
                a, b, c = face_vertices(vertices, faces, face)
                if not triangle_gap_exceeds(q, a, b, c, wp.float32(best), slack):
                    candidate = face
                    _point, distance = corners_distance(wp.vec3d(a), wp.vec3d(b), wp.vec3d(c), p)
            least, first = least_measured_face(distance, candidate)
            if least < best or (least == best and winner >= 0 and first < winner):
                best = least
                winner = first
        else:
            gaps[level] = gap
            nodes[level] = node
            level -= 1
            node = child
            gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
            if slot < counts[level]:
                gap = run_gap_sq(lowers, uppers, firsts[level] + slot, q)
    return winner, best


@wp.func
def nearest_meshlab_face_listed_in_runs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    lane: wp.int32,
    p: wp.vec3d,
    reach: wp.float64,
) -> tuple[wp.int32, wp.float64]:
    # ``nearest_meshlab_face_in_runs`` from no face, the same answer with one ``float64`` step where
    # that takes one a run it opens: the walk goes by ``float32`` alone, each lane holding one of
    # the faces that may be nearest, and they are measured together at its end. Where the least so
    # measured is past what the list was cut at, which MeshLab's distance to a needle can be, or
    # the list is past a warp, the walk above decides.
    n_faces = faces.shape[0] // 3
    firsts, counts, top = run_levels(n_faces)
    gaps = RunGaps()
    nodes = RunLevels()
    q = wp.vec3(p)
    slack = rounding_slack(q, wp.float32(reach))
    cut = wp.float32(reach) + slack
    held = wp.int32(-1)
    held_least = wp.float32(0.0)
    filled = wp.int32(0)
    level = top + 0
    node = wp.int32(0)
    gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
    if lane < counts[level]:
        gap = run_gap_sq(lowers, uppers, firsts[level] + lane, q)
    while True:
        nearest, nearest_lane = warp_lane_of_min(gap)
        if wp.sqrt(nearest) - slack > cut:
            level += 1
            if level > top:
                break
            gap = gaps[level]
            node = nodes[level]
            continue
        if lane == nearest_lane:
            gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
        child = RUN_FACES * node + nearest_lane
        slot = RUN_FACES * child + lane
        if level == 0:
            least = FLOAT32_INF_CONSTANT + wp.float32(0.0)
            most = FLOAT32_INF_CONSTANT + wp.float32(0.0)
            if slot < n_faces:
                a, b, c = face_vertices(vertices, faces, ordered_item(order, slot))
                least, most = triangle_gap(q, a, b, c, slack)
            lowest, _lane = warp_lane_of_min(wp.max(most, wp.float32(0.0)))
            cut = wp.min(cut, lowest)
            passing = warp_ballot(-1, wp.where(least <= cut, 1, 0))
            if passing == 0:
                continue
            if filled + popcount32(wp.uint32(passing)) > RUN_FACES:
                keep = warp_ballot(-1, wp.where(lane < filled and held_least <= cut, 1, 0))
                held = warp_deposit(keep, 0, held, -1)
                held_least = wp.cast(
                    warp_deposit(keep, 0, wp.cast(held_least, wp.int32), 0), wp.float32
                )
                filled = popcount32(wp.uint32(keep))
                if filled + popcount32(wp.uint32(passing)) > RUN_FACES:
                    return nearest_meshlab_face_in_runs(
                        vertices, faces, order, lowers, uppers, lane, p, reach, -1, slack
                    )
            held = warp_deposit(passing, filled, slot, held)
            held_least = wp.cast(
                warp_deposit(
                    passing, filled, wp.cast(least, wp.int32), wp.cast(held_least, wp.int32)
                ),
                wp.float32,
            )
            filled += popcount32(wp.uint32(passing))
        else:
            gaps[level] = gap
            nodes[level] = node
            level -= 1
            node = child
            gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
            if slot < counts[level]:
                gap = run_gap_sq(lowers, uppers, firsts[level] + slot, q)
    if filled == 0:
        return wp.int32(-1), reach
    distance = wp.float64(wp.inf)
    candidate = wp.int32(INT32_MAX_CONSTANT)
    if lane < filled and held_least <= cut:
        candidate = ordered_item(order, held)
        ad, bd, cd = face_vertices_vec3d(vertices, faces, candidate)
        _point, distance = corners_distance(ad, bd, cd, p)
    best, winner = least_measured_face(distance, candidate)
    if not best < reach:
        best = reach
        winner = -1
    if wp.float32(best) > cut:
        return nearest_meshlab_face_in_runs(
            vertices, faces, order, lowers, uppers, lane, p, best, winner, slack
        )
    return winner, best


# A corner's weight at which its normal cannot turn the sum ``corners_normal_in_runs`` signs by.
NO_CORNER_WEIGHT = wp.float64(1e-12)


@wp.func
def shared_corner_weights(
    faces: wp.array[wp.int32], face: wp.int32, corners: wp.vec3i, weights: wp.vec3d
) -> wp.vec3d:
    # The weight of each of ``face``'s corners: that of the entry of ``corners`` it is, or zero.
    shares = wp.vec3d()
    for k in range(3):
        vertex = faces[3 * face + k]
        for m in range(3):
            if vertex == corners[m]:
                shares[k] = weights[m]
    return shares


@wp.func
def held_corner_normals(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    held: wp.int32,
    corners: wp.vec3i,
    weights: wp.vec3d,
) -> wp.vec3d:
    # The term of the face at slot ``held`` in ``corners_normal_in_runs``' sum; zero for ``-1``.
    if held < 0:
        return wp.vec3d()
    face = ordered_item(order, held)
    a, b, c = face_vertices_vec3d(vertices, faces, face)
    normal, angles = normal_and_corner_angles(a, b, c)
    return normal * wp.dot(shared_corner_weights(faces, face, corners, weights), angles)


@wp.func
def corners_normal_in_runs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    lane: wp.int32,
    face: wp.int32,
    weights: wp.vec3d,
) -> wp.vec3d:
    # The ``corner_angle_weighted_normals`` of ``face``'s three vertices, weighted by ``weights``,
    # to every lane of a warp: the faces that name one of them, found by the boxes of
    # ``proximity.face_run_boxes``' tree that its position meets, are held a lane each and formed
    # together, in one ``float64`` step for up to a warp of them.
    n_faces = faces.shape[0] // 3
    corners = wp.vec3i(-1, -1, -1)
    lower = wp.vec3(FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT)
    upper = -lower
    for m in range(3):
        if wp.abs(weights[m]) > NO_CORNER_WEIGHT:
            corners[m] = faces[3 * face + m]
            lower = wp.min(lower, vertices[corners[m]])
            upper = wp.max(upper, vertices[corners[m]])
    firsts, counts, top = run_levels(n_faces)
    masks = RunLevels()
    nodes = RunLevels()
    level = top + 0
    masks[level] = run_box_ballot(
        lowers, uppers, firsts[level], counts[level], lane, boxes_meet, lower, upper
    )
    total = wp.vec3d()
    held = wp.int32(-1)
    filled = wp.int32(0)
    while True:
        run = next_run_met(
            lowers, uppers, firsts, counts, lane, boxes_meet, lower, upper, top, level, masks, nodes
        )
        if run < 0:
            break
        slot = RUN_FACES * run + lane
        names_corner = wp.bool(False)
        if slot < n_faces:
            other = ordered_item(order, slot)
            for k in range(3):
                vertex = faces[3 * other + k]
                if vertex == corners[0] or vertex == corners[1] or vertex == corners[2]:
                    names_corner = True
        passing = warp_ballot(-1, wp.where(names_corner, 1, 0))
        if passing == 0:
            continue
        if filled + popcount32(wp.uint32(passing)) > RUN_FACES:
            total += held_corner_normals(vertices, faces, order, held, corners, weights)
            held = -1
            filled = 0
        held = warp_deposit(passing, filled, slot, held)
        filled += popcount32(wp.uint32(passing))
    total += held_corner_normals(vertices, faces, order, held, corners, weights)
    return wp.vec3d(
        warp_group_sum_float(RUN_FACES, total[0]),
        warp_group_sum_float(RUN_FACES, total[1]),
        warp_group_sum_float(RUN_FACES, total[2]),
    )


# Threads of a block of ``meshlab_signed_distance_in_runs``: at its ~130 registers 256 leave an SM
# room for fewer warps. 0.85-0.9x of 256 on ``dragon`` and ``lucy``, 64 and 32 no better.
MESHLAB_RUNS_BLOCK_DIM = 128


@wp.kernel(enable_backward=False, module="unique")
def meshlab_signed_distance_in_runs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    lower: wp.vec3d,
    spacing: wp.vec3d,
    reach: wp.float64,
    level: wp.float64,
    out_field: wp.array3d[wp.float64],
) -> None:
    # ``meshlab_signed_distance`` over ``proximity.face_run_boxes``' tree, a warp a node (CUDA
    # only): no ``wp.Mesh``, and a vertex normal is summed only at a node it signs.
    i, j, k_lane = wp.tid()
    k = k_lane // RUN_FACES
    lane = k_lane % RUN_FACES
    p = meshlab_lattice_point(lower, spacing, i, j, k)
    face, best = nearest_meshlab_face_listed_in_runs(
        vertices, faces, order, lowers, uppers, lane, p, reach
    )
    value = wp.float64(wp.nan)
    if face >= 0:
        a, b, c = face_vertices_vec3d(vertices, faces, face)
        closest, _distance = corners_distance(a, b, c, p)
        normal, weights, on_rim = side_weights(a, b, c, closest)
        if on_rim:
            normal = corners_normal_in_runs(
                vertices, faces, order, lowers, uppers, lane, face, weights
            )
        value = wp.where(wp.dot(p - closest, normal) < wp.float64(0.0), -best, best) + level
    if lane == 0:
        out_field[i, j, k] = value


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (TILE_1D,))
    declare_block_dims(poisson_mg_tail, (POISSON_MG_TAIL_BLOCK_DIM,))
    declare_block_dims(meshlab_signed_distance_in_runs, (MESHLAB_RUNS_BLOCK_DIM,))
    declare_block_dims(poisson_mg_tail_coarsen, (POISSON_MG_TAIL_BLOCK_DIM,))


_declare_block_dims()
