"""Kernels for closing boundary holes and stitching two rims (``ordito.holes``)."""

from typing import Any

import warp as wp

from ordito.constants import FLOAT32_INF_CONSTANT, INT32_MAX_CONSTANT, INT64_MAX
from ordito.kernels import array as kernel_array
from ordito.kernels.array import (
    declare_block_dims,
    loop_next_slot,
    loop_owner,
    loop_point,
    loop_rim_edge_vertices,
    pack_nearest_key,
    update_argmin,
)
from ordito.kernels.array import wrap_index as _wrap
from ordito.kernels.boundary import add_rim_edge_length, loop_newell_lanes, loop_perimeter_lanes
from ordito.kernels.halfedge import (
    HalfEdges,
    find_edge,
    halfedge_endpoints,
    halfedge_next,
    halfedge_prev,
    make_edge,
    set_left,
    set_left_ring,
    set_org,
    splice,
)
from ordito.kernels.predicates import (
    circumcircle_diameter,
    dihedral_angle,
    newell_term,
    ordered_dot,
    ordered_length_sq,
    project_out_normal,
    side_lengths,
    triangle_aspect_ratio,
    triangle_double_area,
    triangle_double_area_selected,
)
from ordito.kernels.reduce import (
    block_argmin,
    block_barrier,
    block_max,
    block_sum,
    last_ticket,
    load_coherent_float_2d,
    load_coherent_int_2d,
    load_volatile_float,
    load_volatile_int,
    sync_block,
    take_ticket,
    thread_fence,
    warp_ballot,
    warp_broadcast,
    warp_lowest_lane,
    warp_shuffle_up_float,
    warp_shuffle_up_int,
    warp_whole_min_float,
)
from ordito.kernels.triangles import corner_triple

wp.set_module_options({"enable_backward": False})

# Big-but-finite penalty for a triangulation the metric rejects: lets the DP keep a bad
# triangulation rather than break entirely, while staying below ``float`` precision limits
# when summed.
BAD_METRIC = wp.float32(1e10)

# Fill-metric selectors for ``triangle_fill_metric`` / ``fill_edge_term`` / ``fill_dp_rows``.
METRIC_PLANE_NORMALIZED = wp.int32(0)
METRIC_MIN_AREA = wp.int32(1)
METRIC_CIRCUMSCRIBED = wp.int32(2)
METRIC_PLANE = wp.int32(3)
METRIC_MIN_TRI_ANGLE = wp.int32(4)
METRIC_EDGE_LENGTH = wp.int32(5)
METRIC_UNIVERSAL = wp.int32(6)
METRIC_MAX_DIHEDRAL = wp.int32(7)
METRIC_COMPLEX_FILL = wp.int32(8)

# How per-triangle / per-edge terms accumulate across the triangulation.
COMBINE_SUM = wp.int32(0)
COMBINE_MAX = wp.int32(1)

# sin of 60 degrees = sqrt(3)/2, the maximal possible minimal-angle sine (equilateral triangle).
MAX_MIN_ANGLE_SIN = wp.float32(0.86602540378443864676)


# One convention for a loop's extent, and this is it: the package's total-terminated
# ``loop_offsets``, uploaded once by ``holes._PackedLoops`` -- loop ``ell`` is
# ``[loop_offsets[ell], loop_offsets[ell + 1])``. Kernels here must not re-derive the size from a
# ``total`` and an ``n_loops``, or the file answers one question two ways and a new kernel picks a
# third.


@wp.kernel
def fan_faces(
    flat_loops: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    loop_id: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
) -> None:
    # One thread per rim entry, its loop found by ``loop_owner``: entry ``k`` of a loop of ``s``
    # (``1 <= k <= s - 2``) writes fan triangle ``k``. A thread per loop wrote a long rim alone,
    # its whole call on ``rim_long``'s 65 536-vertex rims.
    p = wp.int32(wp.tid())
    ell = loop_owner(loop_id, loop_offsets, p)
    o = loop_offsets[ell]
    s = loop_offsets[ell + 1] - o
    k = p - o
    if k < 1 or k > s - 2:
        return
    # This loop contributes s - 2 fan triangles; earlier loops occupy o - 2 * ell of them.
    t = o - 2 * ell + (k - 1)
    out_faces[3 * t + 0] = flat_loops[o]
    out_faces[3 * t + 1] = flat_loops[o + k + 1]
    out_faces[3 * t + 2] = flat_loops[o + k]


@wp.kernel
def kept_then_sources(
    n_kept: wp.int32, rotation: wp.int32, tail: wp.array[wp.int32], out_index: wp.array[wp.int32]
) -> None:
    # The source map of an edit that keeps its input's first ``n_kept`` elements and appends the
    # rest behind them (every filler, extension and bridge here): a kept element is its own source,
    # rotated by ``rotation`` in ``[0, n_kept)`` (a greedy stitch that put B's mesh ahead of A's),
    # an appended one has ``tail``'s entry where ``tail`` lists one (an extension's rim vertex) and
    # none, ``-1``, past it (a patch face, a strip's sample).
    i = wp.int32(wp.tid())
    j = i - n_kept
    if j < 0:
        k = i + rotation
        out_index[i] = wp.where(k < n_kept, k, k - n_kept)
    elif j < tail.shape[0]:
        out_index[i] = tail[j]
    else:
        out_index[i] = -1


# Longest loop whose centroid ``cone_fill`` sums in the thread of the loop's first entry on CUDA;
# past it ``cone_centroids`` sums each loop a block. A thread costs about a dependent add a vertex.
CONE_THREAD_CENTROID_MAX = 64


@wp.kernel
def cone_centroids(
    vertices: wp.array[wp.vec3],
    flat_loops: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    out_centroids: wp.array[wp.vec3],
) -> None:
    # Each loop's apex at its centroid, a block a loop: the lanes stride its rim and one block sum
    # in a fixed tree adds their partials. For CUDA loops past ``CONE_THREAD_CENTROID_MAX``: one
    # thread summing ``rim_long``'s 65 536-vertex rims in turn was the whole cone call.
    ell, lane = wp.tid()
    o = loop_offsets[ell]
    s = loop_offsets[ell + 1] - o
    acc = wp.vec3(0.0, 0.0, 0.0)
    for i in range(lane, s, wp.block_dim()):
        acc = acc + vertices[flat_loops[o + i]]
    acc = block_sum(acc)
    if lane == 0:
        out_centroids[ell] = acc * (1.0 / wp.float32(s))


@wp.kernel
def cone_fill(
    vertices: wp.array[wp.vec3],
    flat_loops: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    loop_id: wp.array[wp.int32],
    n_vertices: wp.int32,
    sum_centroids: wp.bool,
    out_centroids: wp.array[wp.vec3],
    out_faces: wp.array[wp.int32],
) -> None:
    # One thread per rim entry, its loop found by ``loop_owner``: entry ``j`` writes the cone
    # triangle on its rim edge. Under ``sum_centroids`` a loop's first entry also places its apex
    # at the centroid, summed in rim order; otherwise ``cone_centroids`` places it. A thread a
    # loop wrote a long rim's triangles alone: half of the cone call on ``rim_long``. The fan does
    # not read the centroid (the apex is an *index*, ``n_vertices + ell``).
    p = wp.int32(wp.tid())
    ell = loop_owner(loop_id, loop_offsets, p)
    o = loop_offsets[ell]
    s = loop_offsets[ell + 1] - o
    j = p - o
    if sum_centroids and j == 0:
        acc = wp.vec3(0.0, 0.0, 0.0)
        for i in range(s):
            acc = acc + vertices[flat_loops[o + i]]
        out_centroids[ell] = acc * (1.0 / wp.float32(s))
    # This loop contributes s cone triangles; the cone base equals o (scan of the loop sizes).
    out_faces[3 * p + 0] = n_vertices + ell
    out_faces[3 * p + 1] = flat_loops[o + (j + 1) % s]
    out_faces[3 * p + 2] = flat_loops[p]


@wp.kernel
def cone_operator_rows(
    n_vertices: wp.int32,
    flat_loops: wp.array[wp.int32],
    loop_id: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_weights: wp.array[wp.float32],
) -> None:
    # The interpolation operator of ``cone_fill``'s output, one entry a thread over
    # ``n_vertices + total``: an identity row for every input vertex, then each apex's row over its
    # loop at the weight ``cone_fill`` forms the centroid with. Every loop holds a vertex, so each
    # apex row's start is written by the thread of its loop's first slot.
    t = wp.int32(wp.tid())
    n_loops = loop_offsets.shape[0] - 1
    if t == 0:
        out_offsets[n_vertices + n_loops] = n_vertices + loop_offsets[n_loops]
    if t < n_vertices:
        out_offsets[t] = t
        out_columns[t] = t
        out_weights[t] = 1.0
        return
    j = t - n_vertices
    ell = kernel_array.loop_owner(loop_id, loop_offsets, j)
    o = loop_offsets[ell]
    if j == o:
        out_offsets[n_vertices + ell] = t
    out_columns[t] = flat_loops[j]
    out_weights[t] = 1.0 / wp.float32(loop_offsets[ell + 1] - o)


@wp.func
def min_triangle_angle_sin(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.float32:
    # sin of the smallest angle = shortest edge / circumcircle diameter.
    bc, ca, ab = side_lengths(a, b, c)
    if ab <= 0.0 or ca <= 0.0 or bc <= 0.0:
        return 0.0
    f = triangle_double_area(a, b, c)
    return f * wp.min(wp.vec3(ab, ca, bc)) / (ab * ca * bc)


@wp.func
def triangle_fill_metric(
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    plane_normal: wp.vec3,
    char_area: wp.float32,
    metric_id: wp.int32,
) -> wp.float32:
    # Per-triangle term of each fill metric (0 for the purely edge-based metrics).
    if metric_id == METRIC_MIN_AREA:
        return triangle_double_area(a, b, c)
    if metric_id == METRIC_CIRCUMSCRIBED:
        return circumcircle_diameter(a, b, c)
    if metric_id == METRIC_MIN_TRI_ANGLE:
        return wp.exp(25.0 * (MAX_MIN_ANGLE_SIN - min_triangle_angle_sin(a, b, c)))
    if metric_id == METRIC_EDGE_LENGTH or metric_id == METRIC_MAX_DIHEDRAL:
        return 0.0
    if metric_id == METRIC_UNIVERSAL:
        return circumcircle_diameter(a, b, c)
    if metric_id == METRIC_COMPLEX_FILL:
        aspect_ratio = triangle_aspect_ratio(a, b, c)
        if aspect_ratio > BAD_METRIC:
            return BAD_METRIC
        # 1e2 is the empirical area weight; char_area == 1 / maxEdgeLengthSq.
        return aspect_ratio + 100.0 * triangle_double_area(a, b, c) * char_area
    if metric_id == METRIC_PLANE:
        if wp.dot(plane_normal, wp.cross(b - a, c - a)) < 0.0:
            return BAD_METRIC
        return circumcircle_diameter(a, b, c)
    # METRIC_PLANE_NORMALIZED (the default): penalize triangles
    # flipped or tilted > 60 degrees off the hole plane, and thin slivers.
    #
    # At source level the three calls below form the same three edge differences twice, take the
    # same three dot products twice and the same cross product twice -- roughly 38 of ~90 flops in
    # the innermost function of an ``O(B^3)`` loop. **nvcc already removes all but three of them**,
    # which is worth knowing because the duplicates sit in *different basic blocks*
    # (``circumcircle_diameter_sq`` and ``triangle_aspect_ratio`` each carry early returns), so
    # their elimination needs partial-redundancy elimination rather than local CSE and there was no
    # reason to assume it. Confirmed by hand-fusing this branch and diffing the regenerated PTX:
    # three subtractions out of ~1 100 arithmetic instructions, which is not a speed change, and
    # the fused form is a twenty-line block where this is three named calls. Do not re-propose the
    # fusion without a PTX diff that says something different.
    face_norm = wp.cross(b - a, c - a)
    face_dbl_area_sq = wp.length_sq(face_norm)
    if face_dbl_area_sq == 0.0:
        return BAD_METRIC
    dot_res = wp.dot(plane_normal, face_norm)
    if dot_res < 0.0 or dot_res * dot_res * 4.0 < face_dbl_area_sq:
        return BAD_METRIC
    aspect_ratio = triangle_aspect_ratio(a, b, c)
    if aspect_ratio > BAD_METRIC:
        return BAD_METRIC
    return circumcircle_diameter(a, b, c) * aspect_ratio


@wp.func
def fill_edge_term(
    a: wp.vec3, b: wp.vec3, lft: wp.vec3, rgt: wp.vec3, metric_id: wp.int32
) -> wp.float32:
    # Per-edge term for edge a->b, with opposite apexes lft (left) and rgt (right); 0 for the
    # triangle-only metrics.
    if metric_id == METRIC_EDGE_LENGTH:
        return wp.length(b - a)
    ab = b - a
    if metric_id == METRIC_UNIVERSAL:
        norm_l = wp.cross(lft - a, ab)
        norm_r = wp.cross(ab, rgt - a)
        dbl_area = wp.length(norm_l) + wp.length(norm_r)
        return wp.sqrt(dbl_area) * wp.exp(5.0 * wp.abs(dihedral_angle(norm_l, norm_r, ab)))
    if metric_id == METRIC_MAX_DIHEDRAL:
        norm_l = wp.cross(lft - a, ab)
        norm_r = wp.cross(ab, rgt - a)
        return wp.abs(dihedral_angle(norm_l, norm_r, ab))
    if metric_id == METRIC_COMPLEX_FILL:
        norm_a = wp.cross(rgt - b, -ab)
        norm_c = wp.cross(lft - a, ab)
        denom = wp.length(norm_a) * wp.length(norm_c)
        if denom == 0.0:
            return BAD_METRIC
        cos_ac = wp.dot(norm_a, norm_c) / denom
        if cos_ac <= -1.0:
            return BAD_METRIC
        t = (1.0 - cos_ac) / (1.0 + cos_ac)
        return t * t * t * t
    return 0.0


@wp.func
def fill_metric_has_edge_terms(metric_id: wp.int32) -> wp.bool:
    # Whether ``fill_edge_term`` can be non-zero under ``metric_id``.
    return (
        metric_id == METRIC_EDGE_LENGTH
        or metric_id == METRIC_UNIVERSAL
        or metric_id == METRIC_MAX_DIHEDRAL
        or metric_id == METRIC_COMPLEX_FILL
    )


@wp.func
def combine_metric(accumulated: wp.float32, term: wp.float32, combine_id: wp.int32) -> wp.float32:
    if combine_id == COMBINE_MAX:
        return wp.max(accumulated, term)
    return accumulated + term


@wp.func
def char_area_from_max(max_edge_sq: wp.float32) -> wp.float32:
    # Characteristic-area scale for the complex-fill metric: 1 / maxEdgeLengthSq, or 1 for a
    # fully degenerate rim.
    if max_edge_sq > 0.0:
        return 1.0 / max_edge_sq
    return 1.0


@wp.func
def write_rim_sort_entry(
    u: wp.int32,
    v: wp.int32,
    base: wp.uint64,
    t: wp.int32,
    out_keys: wp.array[wp.uint64],
    out_slots: wp.array[wp.int32],
) -> None:
    # Rim slot ``t``'s entry of the sort ``probe_rim_edges`` searches: the undirected key of its
    # edge ``(u, v)`` and the identity payload, written straight into the radix sort's
    # double-width buffers. The one spelling ``loop_rim_metrics`` and ``stitch_rolled_rims``
    # share.
    out_keys[t] = kernel_array.pack_edge_key(u, v, base)
    out_slots[t] = t


@wp.func
def record_loop_position(u: wp.int32, t: wp.int32, out_flat_slot: wp.array[wp.int32]) -> None:
    # Where mesh vertex ``u`` sits in the packed loop buffer, for ``mark_forbidden_chords``. The
    # value stored is the *flat* index ``t``, which is globally unique and increases with position
    # inside a loop -- so the highest position still wins on a duplicated loop vertex (matching
    # the last-write-wins dict the host implementation built), and a pinch vertex shared by two
    # loops resolves to the later loop rather than needing the scratch cleared between loops.
    wp.atomic_max(out_flat_slot, u, t)


@wp.kernel
def loop_rim_metrics(
    flat_loops: wp.array[wp.int32],
    loop_id: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    base: wp.uint64,
    out_max_edge_sq: wp.array[wp.float32],
    out_normal: wp.array[wp.vec3],
    out_loop_pos: wp.array[wp.vec3],
    out_keys: wp.array[wp.uint64],
    out_slots: wp.array[wp.int32],
    out_flat_slot: wp.array[wp.int32],
    out_perimeter: wp.array[wp.float32],
) -> None:
    # One thread per rim vertex of every loop at once. Each thread owns the rim edge leaving its
    # vertex and folds it into its loop's two per-loop scalars: the longest edge (segmented max,
    # the ``char_area`` scale) and the Newell normal sum (segmented sum, the hole plane). The
    # per-loop equivalents are ``od.reduce.max`` over a gathered rim and
    # ``od.polyline.polyline_normal``, each of which costs a host synchronization per loop.
    #
    # The same pass writes the per-slot tables the fill reads next, since it has already loaded
    # them: the rim vertex's position (the gather ``loop_pos`` would otherwise be), the edge's
    # undirected key with its slot for the rim-opposite probe, and -- when ``out_flat_slot`` is not
    # empty, which is when the fill forbids existing chords -- where each mesh vertex sits in the
    # packed loop buffer (``record_loop_position``) for ``mark_forbidden_chords``. When
    # ``out_perimeter`` is not empty it also accumulates each loop's perimeter, the arrival-order
    # ``boundary.loop_perimeters`` (``fill_smooth``'s derived refine target).
    t = wp.int32(wp.tid())
    ell = loop_id[t]
    u, v = loop_rim_edge_vertices(flat_loops, loop_id, loop_offsets, t)
    a = vertices[u]
    c = vertices[v]
    out_loop_pos[t] = a
    write_rim_sort_entry(u, v, base, t, out_keys, out_slots)
    if out_flat_slot.shape[0] > 0:
        record_loop_position(u, t, out_flat_slot)
    wp.atomic_max(out_max_edge_sq, ell, wp.length_sq(c - a))
    wp.atomic_add(out_normal, ell, newell_term(a, c, vertices[flat_loops[loop_offsets[ell]]]))
    if out_perimeter.shape[0] > 0:
        add_rim_edge_length(out_perimeter, ell, a, c)


@wp.kernel
def finalize_rim_metrics(
    max_edge_sq: wp.array[wp.float32],
    newell_sums: wp.array[wp.vec3],
    out_normals: wp.array[wp.vec3],
    out_char_areas: wp.array[wp.float32],
) -> None:
    # The two per-loop results ``loop_rim_metrics`` accumulated, finished in one pass over the
    # loops: the Newell sum normalized into the hole plane's unit normal, and the longest edge
    # turned into the ``char_area`` scale.
    ell = wp.int32(wp.tid())
    out_normals[ell] = wp.normalize(newell_sums[ell])
    out_char_areas[ell] = char_area_from_max(max_edge_sq[ell])


@wp.kernel
def finalize_rim_metrics_ordered(
    flat_loops: wp.array[wp.int32],
    loop_id: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    max_edge_sq: wp.array[wp.float32],
    out_normals: wp.array[wp.vec3],
    out_char_areas: wp.array[wp.float32],
    out_perimeter: wp.array[wp.float32],
) -> None:
    # ``finalize_rim_metrics`` in deterministic mode, which re-forms the Newell sum rather than
    # normalizing ``loop_rim_metrics``' arrival-order one (left unread in ``out_normals``, which it
    # overwrites): one block per loop (``boundary.LOOP_SUM_BLOCK`` lanes) sums it in a fixed lane
    # order (``boundary.loop_newell_lanes``), so the hole plane, and with it every metric tie the
    # DP breaks, is the same on every run. Same launch count as the atomic form. When
    # ``out_perimeter`` is not empty the block also writes each loop's perimeter over the
    # arrival-order one ``loop_rim_metrics`` left there, in ``boundary.loop_perimeters_ordered``'s
    # lane order (``loop_perimeter_lanes``), so it equals that kernel's bit for bit.
    ell, lane = wp.tid()
    newell = loop_newell_lanes(flat_loops, loop_id, loop_offsets, vertices, ell, lane)
    if lane == 0:
        out_normals[ell] = wp.normalize(newell)
        out_char_areas[ell] = char_area_from_max(max_edge_sq[ell])
    if out_perimeter.shape[0] > 0:
        perimeter = loop_perimeter_lanes(flat_loops, loop_id, loop_offsets, vertices, ell, lane)
        if lane == 0:
            out_perimeter[ell] = perimeter


# What the fill's per-loop ``active`` table holds. The first sweep skips ``LOOP_IDLE`` and fills any
# other loop (the table arrives ``-1``); the area sweep fills ``LOOP_REFILL``, over the first
# sweep's costs, and ``LOOP_FRESH``, over the zeroed table that sweep never touched.
LOOP_IDLE = wp.int32(0)
LOOP_REFILL = wp.int32(1)
LOOP_FRESH = wp.int32(2)

# The share of a rim edge's squared length along the hole normal from which every triangle on it is
# tilted past the 60 degrees ``METRIC_PLANE_NORMALIZED`` allows: 3/4, and a margin for rounding.
STEEP_EDGE_SHARE_SQ = wp.float32(0.751)


@wp.kernel
def flag_steep_loops(
    loop_id: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    loop_pos: wp.array[wp.vec3],
    plane_normals: wp.array[wp.vec3],
    out_active: wp.array[wp.int32],
) -> None:
    # Take out of the first sweep the loops ``METRIC_PLANE_NORMALIZED`` cannot fill, which
    # ``flag_bad_triangulations`` then hands to the area sweep. A triangle's normal is square to
    # each of its edges, so a triangle on an edge steeper than 60 degrees off the hole plane is
    # itself tilted further than that and scores ``BAD_METRIC``; every filling has a triangle on
    # every rim edge, so one such edge puts the total at ``BAD_METRIC`` and the first sweep's answer
    # would be thrown away. One thread a rim edge; the writers of a loop all store the same value.
    # A region cut out of a scan nearly always has one (593 of 2 765 edges on ``lucy``'s cap), and
    # the sweep saved was half the fill. A loop whose bad triangles come from flips or slivers alone
    # is still found out by its total.
    t = wp.int32(wp.tid())
    ell = loop_id[t]
    after = wp.where(t + 1 < loop_offsets[ell + 1], t + 1, loop_offsets[ell])
    edge = loop_pos[after] - loop_pos[t]
    rise = wp.dot(edge, plane_normals[ell])
    if rise * rise > STEEP_EDGE_SHARE_SQ * wp.length_sq(edge):
        out_active[ell] = LOOP_IDLE


@wp.func
def init_dp_row(
    loop_offsets: wp.array[wp.int32],
    dp_offsets: wp.array[wp.int32],
    active: wp.array[wp.int32],
    ell: wp.int32,
    i: wp.int32,
    out_dp: wp.array[wp.float32],
    out_prev: wp.array[wp.int32],
):
    # dp[i, j] = min metric to triangulate the sub-polygon on chord (i, j) and the arc i..j;
    # adjacent spans (rim edges) cost 0. The ragged table packs every loop's ``B x B`` block end to
    # end, so loop ``ell`` owns ``out_dp[dp_offsets[ell] + i * B + j]``. Row ``i`` of loop ``ell``;
    # rows past the loop's own ``B``, and inactive loops, return at once. ``fill_dp_sweep``'s base
    # table; ``fill_dp_rows`` takes it only for a loop under three vertices.
    #
    # Only the rim edges are written, and their mirrors (``j == i - 1``, see ``store_dp``): the
    # sweep writes every interval of span 2 and up, and its mirror, before any interval reads it,
    # and reads ``prev`` only there, so the rest of the table is never read unwritten. A loop under
    # three vertices, which neither sweep reaches, keeps its whole row of ``BAD_METRIC`` and ``-1``
    # for what reads it (``flag_bad_triangulations``).
    if active[ell] == 0:
        return
    b = loop_offsets[ell + 1] - loop_offsets[ell]
    if i >= b:
        return
    row = dp_offsets[ell] + i * b
    if b < 3:
        for j in range(b):
            out_prev[row + j] = -1
            out_dp[row + j] = wp.where(j == i + 1 or j == i - 1, wp.float32(0.0), BAD_METRIC)
        return
    if i + 1 < b:
        out_dp[row + i + 1] = 0.0
    if i >= 1:
        out_dp[row + i - 1] = 0.0


# Slots of the min-weight fill's one ``wp.int32`` state buffer, which the host reads twice: whether
# any loop needs the ``min_area`` retry (``flag_bad_triangulations``), and how many triangles the
# traceback fell short of the padded ``B - 2`` per loop (``traceback_fill_triangles``). One
# allocation serves both, since the second read is after the first. The rim-edge passes' face
# range flag (``probe_rim_edges``, ``mark_forbidden_chords``) sits beside the shortfall and comes
# back in its read. The last two slots are the two DP sweeps' ``HoleFillTables.ticket``, laid
# down zeroed with the rest. Python-scope only: kernels reach these slots through views.
FILL_STATE_RETRY = 0
FILL_STATE_SHORTFALL = 1
FILL_STATE_BAD_INDEX = 2
FILL_STATE_TICKET = 3
FILL_STATE_RETRY_TICKET = 4
FILL_STATE_SLOTS = 5


# Lanes per block of ``fill_dp_rows``: one block owns one row of one loop's table and its lanes
# stride the apex loop. The whole grid is resident at once while the rows are few, and then the
# wide block spreads each cell over the device; past that the rows themselves fill it and a narrow
# block fits more of them. Timed (2026-12-28, the kernel's ms at 32 / 64 / 128 / 256 lanes, both
# sweeps where the retry ran):
#
#     loops x rim   128x8.. 128x16  256x8  256x16  512x8  512x32  1024x4  2048x4  2765x1
#     32            0.27    0.29    1.45   1.73    5.24   12.3    16.4    70.2    80.0
#     64            0.24    0.27    1.17   1.68    4.67   12.6    13.4    59.3    49.9
#     128           0.23    0.33    1.10   1.85    4.71   15.0    12.6    56.9    39.5
#     256           0.24    0.54    1.59   2.92    6.52      -    16.0    73.2    42.8
#
# and on many short rims the narrow block wins outright (4 000 of 12: 0.12 against 0.30 at 128;
# 200 of 100: 0.72 against 1.53).
HOLE_DP_BLOCK = 32
HOLE_DP_BLOCK_LONG = 128
# The longest rim from which the wide block has work for its lanes, the row count up to which it
# still fits the device, and the rim from which it wins whatever the row count.
HOLE_DP_WIDE_FROM = 256
HOLE_DP_WIDE_ROWS = 4096
HOLE_DP_ALWAYS_WIDE_FROM = 1024


def hole_dp_block(max_size: int, n_rows: int) -> int:
    """Lanes per block for a DP over ``n_rows`` rim vertices whose longest rim is ``max_size``."""
    if max_size >= HOLE_DP_ALWAYS_WIDE_FROM or (
        max_size >= HOLE_DP_WIDE_FROM and n_rows <= HOLE_DP_WIDE_ROWS
    ):
        return HOLE_DP_BLOCK_LONG
    return HOLE_DP_BLOCK


@wp.struct
class HoleFillTables:
    """
    The hole-filling DP's inputs, bundled so its helpers take one argument.

    ``dp`` and ``prev`` are the ragged tables the DP fills in place, a ``B x B`` block a loop from
    ``dp_offsets[ell]``. ``active`` says which loops a sweep fills (``LOOP_IDLE``). ``ticket`` (one
    zeroed slot) is the work counter of the row-a-block engines.
    """

    loop_pos: wp.array[wp.vec3]
    loop_offsets: wp.array[wp.int32]
    loop_id: wp.array[wp.int32]
    dp_offsets: wp.array[wp.int32]
    active: wp.array[wp.int32]
    plane_normals: wp.array[wp.vec3]
    forbidden: wp.array[wp.int32]
    rim_opp_pos: wp.array[wp.vec3]
    rim_opp_valid: wp.array[wp.int32]
    char_areas: wp.array[wp.float32]
    dp: wp.array[wp.float32]
    prev: wp.array[wp.int32]
    ticket: wp.array[wp.int32]
    metric_id: wp.int32
    combine_id: wp.int32
    smooth_bd: wp.int32


@wp.func
def store_dp(
    tables: HoleFillTables, base: wp.int32, b: wp.int32, i: wp.int32, j: wp.int32, value: wp.float32
):
    # Write interval (i, j)'s cost, ``i < j``, at ``(i, j)`` and mirrored at ``(j, i)``. A loop's
    # ``B x B`` block uses only its upper triangle, so the mirror costs no memory, and it is what
    # lets ``apex_children`` read child ``(k, j)`` -- the *column* of the apex loop -- contiguously
    # in ``k``. ``init_dp_row`` seeds the mirrored rim edges.
    tables.dp[base + i * b + j] = value
    tables.dp[base + j * b + i] = value


@wp.func
def combine_children(tables: HoleFillTables, left: wp.float32, right: wp.float32) -> wp.float32:
    # The combined cost of an apex's two sub-intervals: the first term of ``apex_cost``, and a lower
    # bound on all of it. Every term ``apex_cost`` combines in after it is non-negative (areas,
    # lengths, diameters, aspect ratios, ``exp``, ``abs`` and a fourth power; ``BAD_METRIC`` and
    # infinity are positive) and both combines are monotone -- a float sum with a non-negative
    # addend never rounds below its first operand, and a max never falls -- so the bound holds
    # exactly in ``float32``, not just in exact arithmetic.
    return combine_metric(left, right, tables.combine_id)


@wp.func
def apex_cost(
    tables: HoleFillTables,
    o: wp.int32,
    b: wp.int32,
    base: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
    is_top: wp.bool,
    a_pos: wp.vec3,
    c_pos: wp.vec3,
    plane_normal: wp.vec3,
    char_area: wp.float32,
    children: wp.float32,
) -> wp.float32:
    # Metric of triangulating the interval (i, j) with apex ``k``: the two sub-intervals' costs
    # (``children``, from ``combine_children``), this triangle's term, and the per-edge (dihedral)
    # terms for the interior chords (i, k) / (k, j) taken at the neighbouring sub-interval's apex --
    # or, for a rim edge, at the existing face's opposite vertex when ``tables.smooth_bd`` is set.
    k_pos = tables.loop_pos[o + k]
    tri = triangle_fill_metric(a_pos, k_pos, c_pos, plane_normal, char_area, tables.metric_id)
    # The children were read by the caller, child ``(k, j)`` from its mirror in the free
    # lower triangle (``store_dp``) so that, with the lanes of ``fill_dp_rows`` striding
    # ``k``, neither read is strided by the table's row length. A *separate* transposed table was
    # once a net loss -- its extra stores were not hidden while the triangle metric dominated the
    # apex -- but the branch and bound in ``relax_apex`` removes most metric evaluations, after
    # which the strided column read was the bulk of a long rim's sweep: on a 2 765-vertex rim the
    # in-table mirror took the fill from 1.22x to 1.57x the exhaustive loop, at no extra memory.
    left = base + i * b + k
    right = base + k * b + j
    val = combine_metric(children, tri, tables.combine_id)

    # The edge terms read each sub-interval's apex through ``prev``, a load behind a load, and only
    # four metrics have any (``fill_metric_has_edge_terms``): the others' terms are zero, and adding
    # zero to the non-negative cost changes no bit, so they skip the chain.
    if fill_metric_has_edge_terms(tables.metric_id):
        # Each ``prev`` entry is bound once: a global load repeated across a branch is not something
        # the compiler is obliged to common up.
        if k > i + 1:
            left_prev = tables.prev[left]
            if left_prev >= 0:
                e = fill_edge_term(
                    a_pos, k_pos, tables.loop_pos[o + left_prev], c_pos, tables.metric_id
                )
                val = combine_metric(val, e, tables.combine_id)
        elif tables.smooth_bd != 0 and tables.rim_opp_valid[o + i] != 0:
            e = fill_edge_term(a_pos, k_pos, tables.rim_opp_pos[o + i], c_pos, tables.metric_id)
            val = combine_metric(val, e, tables.combine_id)

        if j > k + 1:
            right_prev = tables.prev[right]
            if right_prev >= 0:
                e = fill_edge_term(
                    k_pos, c_pos, tables.loop_pos[o + right_prev], a_pos, tables.metric_id
                )
                val = combine_metric(val, e, tables.combine_id)
        elif tables.smooth_bd != 0 and tables.rim_opp_valid[o + k] != 0:
            e = fill_edge_term(k_pos, c_pos, tables.rim_opp_pos[o + k], a_pos, tables.metric_id)
            val = combine_metric(val, e, tables.combine_id)

        # Closing rim edge (loop[b-1] -> loop[0]) is the base of the whole loop and has no parent,
        # so its boundary term is added here for the top interval only.
        if is_top and tables.smooth_bd != 0 and tables.rim_opp_valid[o + b - 1] != 0:
            e = fill_edge_term(a_pos, c_pos, tables.rim_opp_pos[o + b - 1], k_pos, tables.metric_id)
            val = combine_metric(val, e, tables.combine_id)
    return val


@wp.func
def relax_apex(
    tables: HoleFillTables,
    o: wp.int32,
    b: wp.int32,
    base: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
    is_top: wp.bool,
    a_pos: wp.vec3,
    c_pos: wp.vec3,
    plane_normal: wp.vec3,
    char_area: wp.float32,
    children: wp.float32,
    best_val: wp.ref[wp.float32],
    best_k: wp.ref[wp.int32],
):
    # One apex of the interval (i, j), its two children's combined cost given, under the branch and
    # bound both DP kernels run: an apex whose children alone reach the running best cannot win the
    # strict-``<`` argmin (``children`` is an exact lower bound, ``combine_children``, and an equal
    # cost keeps the earlier ``k``), so its triangle and edge terms are never evaluated. The answer,
    # ties included, is the exhaustive loop's.
    if children < best_val:
        val = apex_cost(
            tables, o, b, base, i, j, k, is_top, a_pos, c_pos, plane_normal, char_area, children
        )
        update_argmin(best_val, best_k, val, k)


@wp.func
def interval_apex(value: wp.float32, apex: wp.int32) -> wp.int32:
    # The apex both DP kernels store beside interval cost ``value``. An infinite cost means every
    # apex left available required at least one forbidden sub-chord (a genuinely infinite child
    # cost propagates through the sum/max in ``apex_cost``, never a finite BAD_METRIC), so there is
    # no legal triangulation of this span at all -- not merely a bad-looking one -- and the apex is
    # ``-1``, which the traceback skips.
    return wp.where(value >= FLOAT32_INF_CONSTANT, wp.int32(-1), apex)


@wp.func
def fill_dp_interval(tables: HoleFillTables, ell: wp.int32, i: wp.int32, span: wp.int32):
    # The span-``span`` interval (i, j = i + span) of loop ``ell``, by one thread: the apex loop
    # in ascending ``k`` under ``relax_apex``'s branch and bound. Reads only strictly smaller
    # spans, so any schedule that finishes an interval's sub-intervals first agrees byte for byte:
    # ``fill_dp_sweep`` runs them span by span, and ``fill_dp_rows`` is the other schedule.
    # Intervals outside the loop, and inactive loops, return at once.
    if tables.active[ell] == 0:
        return
    b = tables.loop_offsets[ell + 1] - tables.loop_offsets[ell]
    if span >= b or i >= b - span:
        return
    j = i + span
    base = tables.dp_offsets[ell]
    if tables.forbidden[base + i * b + j] != 0:
        # Interior chord would duplicate an existing mesh edge (non-manifold) — leave it unfilled.
        # This is a *hard* rejection and must use the true-infinite sentinel, not ``BAD_METRIC``:
        # ``BAD_METRIC`` is also what a legal-but-ugly triangle scores (see
        # ``triangle_fill_metric``), and that value is deliberately still selectable so the
        # min-area fallback has something to work with. Using it here too would let a parent
        # interval, forced to choose between two forbidden children, numerically prefer whichever
        # BAD_METRIC total happened to be smaller and emit its own triangle anyway — reusing the
        # very chord that made the child infeasible. Only genuine infinity propagates through
        # ``combine_metric``'s sum/max without being mistaken for "bad but legal".
        store_dp(tables, base, b, i, j, FLOAT32_INF_CONSTANT)
        tables.prev[base + i * b + j] = -1
        return
    o = tables.loop_offsets[ell]
    plane_normal = tables.plane_normals[ell]
    char_area = tables.char_areas[ell]
    a_pos = tables.loop_pos[o + i]
    c_pos = tables.loop_pos[o + j]
    is_top = i == 0 and j == b - 1
    best_val = FLOAT32_INF_CONSTANT
    best_k = wp.int32(-1)
    for k in range(i + 1, j):
        relax_apex(
            tables,
            o,
            b,
            base,
            i,
            j,
            k,
            is_top,
            a_pos,
            c_pos,
            plane_normal,
            char_area,
            combine_children(tables, tables.dp[base + i * b + k], tables.dp[base + j * b + k]),
            best_val,
            best_k,
        )
    store_dp(tables, base, b, i, j, best_val)
    tables.prev[base + i * b + j] = interval_apex(best_val, best_k)


@wp.kernel(enable_backward=False)
def fill_dp_sweep(tables: HoleFillTables) -> None:
    # One thread per loop walking its whole interval DP, span by span: the CPU engine, and the
    # tie-break reference ``fill_dp_rows`` must agree with apex for apex
    # (``tests/test_holes.py::test_fill_dp_rows_match_serial``, which launches it on CUDA).
    # The loop's base table comes first, in the same thread (``init_dp_row``).
    ell = wp.int32(wp.tid())
    if tables.active[ell] == 0:
        return
    b = tables.loop_offsets[ell + 1] - tables.loop_offsets[ell]
    for i in range(b):
        init_dp_row(
            tables.loop_offsets, tables.dp_offsets, tables.active, ell, i, tables.dp, tables.prev
        )
    for span in range(2, b):
        for i in range(b - span):
            fill_dp_interval(tables, ell, i, span)


@wp.func
def cell_is_written(value: wp.float32, retry: wp.int32) -> wp.bool:
    # Whether a cell of ``dp`` holds this sweep's cost. Costs are non-negative, so the engines that
    # run a block a row keep the answer in the sign bit: the table arrives zeroed (clear), a loop's
    # first sweep stores every cost with it set, and a refill (``retry`` 1, ``LOOP_REFILL``), over
    # the first's cells, with it clear.
    return (wp.cast(value, wp.uint32) >> wp.uint32(31)) != wp.uint32(retry)


@wp.func
def marked_cost(cost: wp.float32, retry: wp.int32) -> wp.float32:
    # ``cost`` as ``cell_is_written`` tells it from what the cell held before.
    return wp.cast(wp.cast(cost, wp.uint32) | (wp.uint32(1 - retry) << wp.uint32(31)), wp.float32)


# Publish one cell to the blocks polling it: ``dp[at] = value`` through a ``volatile`` pointer.
_STORE_VOLATILE_FLOAT = """
*(volatile float*)wp::data_at_byte_offset(values, wp::byte_offset(values, index)) = value;
"""


@wp.func_native(_STORE_VOLATILE_FLOAT)
def store_volatile_float(values: wp.array[wp.float32], index: wp.int32, value: wp.float32): ...


@wp.func
def written_cell(
    dp: wp.array[wp.float32], slot: wp.int32, first: wp.float32, retry: wp.int32
) -> wp.float32:
    # The cost in ``dp[slot]``, read again until the block that owns the cell has written it;
    # ``first`` is a read already issued.
    value = first
    while not cell_is_written(value, retry):
        value = load_volatile_float(dp, slot)
    return wp.abs(value)


@wp.func
def row_ticket(tables: HoleFillTables, t: wp.int32) -> wp.int32:
    # The block's turn among the rows, handed to all its lanes.
    taken = wp.int32(0)
    if t == 0:
        taken = wp.atomic_add(tables.ticket, 0, 1)
    return block_sum(taken)


# The smallest of one ``uint64`` a lane over the block, to every lane, behind one barrier (a tile
# reduction takes three): each warp's minimum goes to a shared slot and every lane folds the
# slots. ``turn`` alternates between calls, so that a warp still folding one call's slots does not
# see the next call's.
_BLOCK_MIN_UINT64 = """
#if defined(__CUDA_ARCH__)
static __shared__ unsigned long long partial[2][WP_TILE_BLOCK_DIM / 32];
unsigned long long least = value;
for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned long long other = __shfl_xor_sync(0xffffffffu, least, offset);
    least = other < least ? other : least;
}
if ((threadIdx.x & 31) == 0)
    partial[turn][threadIdx.x >> 5] = least;
__syncthreads();
for (int w = 0; w < WP_TILE_BLOCK_DIM / 32; ++w) {
    const unsigned long long other = partial[turn][w];
    least = other < least ? other : least;
}
return least;
#else
return value;
#endif
"""


@wp.func_native(_BLOCK_MIN_UINT64)
def block_min_uint64(value: wp.uint64, turn: wp.int32) -> wp.uint64: ...


@wp.kernel(enable_backward=False)
def fill_dp_rows(tables: HoleFillTables) -> None:
    # The whole DP of every active loop in one launch, a block a row: row ``i`` of a loop runs its
    # intervals ``(i, j)`` in ascending ``j``, the lanes striding the apex loop, and each cell is
    # its own flag. An interval reads ``(i, k)`` from its own row and ``(k, j)`` from the rows below
    # it, polling each until its owner has written it (``cell_is_written``), so all the rows advance
    # one span at a time with no launch or barrier between spans: 2.3 us a span on two rims of 512
    # against 7.6 for a replayed launch a span (2026-12-28), the fill 0.5-0.9x from one rim of
    # 2 765 to 4 000 of 12, byte-identical. Most of a span is the metric (1.5 us of the 2.3 at 512).
    #
    # A row waits only on the rows below it, so a block takes its row from ``ticket``, last row
    # first, rather than from its index: whatever order the blocks are scheduled in, a row is handed
    # out only after every row it can wait for went to a block already running.
    #
    # Only the ``dp`` cells need polling, and no fence, when they are all an interval reads. The
    # edge-term metrics also read ``prev`` behind a child's cost, so there the owner fences between
    # storing the two, the reader fences after its poll, and a barrier publishes a row's own last
    # ``prev`` to its lanes. CUDA only, in blocks of whole warps.
    #
    # **The tie-break is the contract, not the cost.** ``update_argmin`` takes the *smallest* apex
    # ``k`` at equal cost, and that choice decides the emitted triangles, so a differently-tied
    # reduction is a valid, equal-cost, *different* filling, which every metric and count test
    # passes. The block's minimum is over ``(cost, k)`` packed in one integer: costs are
    # non-negative, so their bits order as they do, and equal costs fall to the lower ``k``.
    #
    # Declined (2026-12-28): a warp's or the block's best so far bounding the later rounds
    # (0.97-1.18x); a progress counter a row behind fences (1.6x); the metric fixed at compile time
    # and the apex position loaded ahead of the bound (0.9x and 1.0x, for a module a metric).
    _row, t = wp.tid()
    slot = tables.loop_id.shape[0] - 1 - row_ticket(tables, t)
    ell = tables.loop_id[slot]
    if tables.active[ell] == 0:
        return
    o = tables.loop_offsets[ell]
    b = tables.loop_offsets[ell + 1] - o
    i = slot - o
    if b < 3:
        if t == 0:
            init_dp_row(
                tables.loop_offsets,
                tables.dp_offsets,
                tables.active,
                ell,
                i,
                tables.dp,
                tables.prev,
            )
        return
    base = tables.dp_offsets[ell]
    row = base + i * b
    plane_normal = tables.plane_normals[ell]
    char_area = tables.char_areas[ell]
    a_pos = tables.loop_pos[slot]
    chained = fill_metric_has_edge_terms(tables.metric_id)
    stride = wp.block_dim()
    # The row's last cost, which its lanes hold before they can read it back; a rim edge costs 0.
    last = wp.float32(0.0)
    for j in range(i + 2, b):
        column = base + j * b
        c_pos = tables.loop_pos[o + j]
        # An interior chord that would duplicate a mesh edge has no triangulation, and its cost is
        # true infinity, not ``BAD_METRIC``: see the identical branch in ``fill_dp_interval``.
        allowed = tables.forbidden[row + j] == 0
        is_top = i == 0 and j == b - 1
        best_val = FLOAT32_INF_CONSTANT
        best_k = wp.int32(-1)
        k = i + 1 + t
        while k < j:
            # Two apexes a round, the second's costs loaded beside the first's.
            ahead = wp.min(k + stride, j - 1)
            right = load_volatile_float(tables.dp, column + k)
            left = tables.dp[row + k]
            right_ahead = load_volatile_float(tables.dp, column + ahead)
            left_ahead = tables.dp[row + ahead]
            for _turn in range(2):
                if k < j:
                    # Child ``(j - 1, j)`` is a rim edge, which costs nothing and is never written.
                    right = wp.where(k == j - 1, wp.float32(0.0), right)
                    if k < j - 1:
                        right = written_cell(tables.dp, column + k, right, 0)
                    left = wp.where(k == j - 1, last, wp.abs(left))
                    if chained:
                        thread_fence()
                    if allowed:
                        relax_apex(
                            tables,
                            o,
                            b,
                            base,
                            i,
                            j,
                            k,
                            is_top,
                            a_pos,
                            c_pos,
                            plane_normal,
                            char_area,
                            combine_children(tables, left, right),
                            best_val,
                            best_k,
                        )
                k += stride
                left = left_ahead
                right = right_ahead
        packed = (wp.uint64(wp.cast(best_val, wp.uint32)) << wp.uint64(32)) | wp.uint64(
            wp.uint32(best_k)
        )
        packed = block_min_uint64(packed, j & 1)
        last = wp.cast(wp.uint32(packed >> wp.uint64(32)), wp.float32)
        if t == 0:
            tables.prev[row + j] = interval_apex(last, wp.int32(wp.uint32(packed)))
            if chained:
                thread_fence()
            marked = marked_cost(last, 0)
            store_volatile_float(tables.dp, row + j, marked)
            store_volatile_float(tables.dp, column + i, marked)
        if chained:
            sync_block()


# Spans ``fill_dp_area_rows`` fills together, and the apexes near a span's ends, which it takes a
# span at a time.
FILL_DP_GROUP = 4
_FILL_DP_ENDS = 2 * (FILL_DP_GROUP - 1)
mat43 = wp.types.matrix(shape=(FILL_DP_GROUP, 3), dtype=wp.float32)


@wp.kernel(enable_backward=False, module="unique")
def fill_dp_area_rows(tables: HoleFillTables) -> None:
    # ``fill_dp_rows`` for ``METRIC_MIN_AREA`` alone, four spans at a time: the sweep behind every
    # other metric's fallback. Both take rows in the same order from a ticket, poll the same marked
    # cells and break ties alike, so either equals the serial sweep apex for apex.
    #
    # Of the intervals ``(i, j) .. (i, j + 3)``, an apex ``k`` in ``[i + 4, j)`` reads only costs of
    # spans shorter than ``j - i``, whichever of the four it serves: one pass over those apexes
    # keeps four running minima, sharing the left child, the apex position and the loop, and loads
    # 32 bytes an apex where four passes load 80. The three apexes next to ``i`` and those from
    # ``j`` on read costs of the group's own spans, so they follow span by span, a lane each, with
    # the block's minimum behind one barrier: the rows still advance a span at a time and as many
    # run side by side. An apex past the span's end, or a cell of a forbidden chord, costs infinity.
    #
    # The area takes no bound: nine in ten apexes' children cost less than the optimum, so every
    # lane forms every area, with no branch in it (``triangle_double_area_selected``). On ``lucy``'s
    # 2 765-vertex rim 0.6x of ``fill_dp_rows``, on ``dragon``'s 590 0.55x, on two of 512 0.5x.
    # Under the metrics that do bound, the group loses (1.25x): four minima start four times later.
    #
    # Declined there: a certified ``float32`` reject ahead of the area, bounded by the last group's
    # apex (1.07-1.6x, a round more for seven); the next round's loads issued ahead (flat); plain
    # loads in the long pass (1.05-1.2x); blocks of 32, 64 and 256 lanes (1.6, 1.15, 1.3x on
    # ``lucy``). CUDA only, in a module of its own.
    _row, t = wp.tid()
    slot = tables.loop_id.shape[0] - 1 - row_ticket(tables, t)
    ell = tables.loop_id[slot]
    if tables.active[ell] == LOOP_IDLE:
        return
    o = tables.loop_offsets[ell]
    b = tables.loop_offsets[ell + 1] - o
    i = slot - o
    if b < 3:
        if t == 0:
            init_dp_row(
                tables.loop_offsets,
                tables.dp_offsets,
                tables.active,
                ell,
                i,
                tables.dp,
                tables.prev,
            )
        return
    base = tables.dp_offsets[ell]
    row = base + i * b
    a_pos = tables.loop_pos[slot]
    retry = wp.where(tables.active[ell] == LOOP_REFILL, wp.int32(1), wp.int32(0))
    stride = wp.block_dim()
    held = wp.float32(0.0)
    for first in range(i + 2, b, FILL_DP_GROUP):
        best_val = wp.vec4(
            FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT
        )
        best_k = wp.vec4i(-1, -1, -1, -1)
        column = wp.vec4i()
        allowed = wp.vec4i()
        c_pos = mat43()
        for g in range(FILL_DP_GROUP):
            j = wp.min(first + g, b - 1)
            column[g] = base + j * b
            allowed[g] = wp.where(first + g < b and tables.forbidden[row + j] == 0, 1, 0)
            c_pos[g] = tables.loop_pos[o + j]
        k = i + FILL_DP_GROUP + t
        while k < first:
            k_pos = tables.loop_pos[o + k]
            left = load_volatile_float(tables.dp, row + k)
            right = wp.vec4()
            for g in range(FILL_DP_GROUP):
                right[g] = load_volatile_float(tables.dp, column[g] + k)
            left = written_cell(tables.dp, row + k, left, retry)
            for g in range(FILL_DP_GROUP):
                if allowed[g] == 0:
                    right[g] = FLOAT32_INF_CONSTANT
                elif g == 0 and k == first - 1:
                    right[g] = 0.0
                else:
                    right[g] = written_cell(tables.dp, column[g] + k, right[g], retry)
                cost = left + right[g] + triangle_double_area_selected(a_pos, k_pos, c_pos[g])
                better = cost < best_val[g]
                best_val[g] = wp.where(better, cost, best_val[g])
                best_k[g] = wp.where(better, k, best_k[g])
            k += stride
        for g in range(FILL_DP_GROUP):
            j = first + g
            if j < b:
                value = best_val[g]
                apex = best_k[g]
                k = wp.where(t < FILL_DP_GROUP - 1, i + 1 + t, first + t - (FILL_DP_GROUP - 1))
                if k < j and t < _FILL_DP_ENDS and allowed[g] != 0:
                    left = load_volatile_float(tables.dp, row + k)
                    right_end = load_volatile_float(tables.dp, column[g] + k)
                    area = triangle_double_area_selected(a_pos, tables.loop_pos[o + k], c_pos[g])
                    if t == 0:
                        left = 0.0
                    elif t < FILL_DP_GROUP - 1:
                        left = written_cell(tables.dp, row + k, left, retry)
                    else:
                        left = held
                    if k == j - 1:
                        right_end = 0.0
                    else:
                        right_end = written_cell(tables.dp, column[g] + k, right_end, retry)
                    cost = left + right_end + area
                    if cost < value or (cost == value and k < apex):
                        value = cost
                        apex = k
                packed = (wp.uint64(wp.cast(value, wp.uint32)) << wp.uint64(32)) | wp.uint64(
                    wp.uint32(apex)
                )
                packed = block_min_uint64(packed, j & 1)
                last = wp.cast(wp.uint32(packed >> wp.uint64(32)), wp.float32)
                if t == FILL_DP_GROUP - 1 + g:
                    held = last
                if t == 0:
                    tables.prev[row + j] = interval_apex(last, wp.int32(wp.uint32(packed)))
                    marked = marked_cost(last, retry)
                    store_volatile_float(tables.dp, row + j, marked)
                    store_volatile_float(tables.dp, column[g] + i, marked)


@wp.kernel(enable_backward=False)
def traceback_fill_triangles(
    flat_loops: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    dp_offsets: wp.array[wp.int32],
    triangle_offsets: wp.array[wp.int32],
    prev: wp.array[wp.int32],
    all_or_nothing: wp.int32,
    stack: wp.array[wp.vec2i],
    out_counts: wp.array[wp.int32],
    out_triangles: wp.array2d[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # One thread per loop, walking its own predecessor table: interval ``(i, j)`` splits at apex
    # ``k = prev[i, j]`` into triangle ``(i, j, k)`` -- reversed rim winding, matching ``fan_faces``
    # -- and sub-intervals ``(i, k)``, ``(k, j)``. An apex of ``-1`` marks an interval no legal
    # triangulation covers (a forbidden chord, or a pinched rim), and is skipped, so a loop emits
    # *at most* ``B - 2`` triangles and the caller compacts on ``out_counts``. The triangles a loop
    # falls short by are added to ``out_state[FILL_STATE_SHORTFALL]`` (arriving zeroed), so the
    # caller's "is the padded buffer already the answer" test is one 4-byte read, and the scan
    # that places the compacted blocks runs only when some loop did fall short. Under
    # ``all_or_nothing`` a loop that falls short reports no triangles at all, which leaves its rim
    # whole for the caller to close another way (the cone ``holes.fill_smooth`` puts there).
    #
    # The walk is depth-first with ``(k, j)`` taken before ``(i, k)``, which is what fixes the
    # emitted order -- the same order for the same table on either device.
    #
    # ``stack`` is caller-owned scratch, one slot per packed loop vertex, so loop ``ell`` owns
    # ``stack[loop_offsets[ell] : + B]``. That is exactly enough: the walk starts one deep and each
    # emitted triangle nets one entry, so the depth never passes ``B - 1``.
    ell = wp.int32(wp.tid())
    o = loop_offsets[ell]
    b = loop_offsets[ell + 1] - o
    if b < 3:
        out_counts[ell] = 0
        return
    base = dp_offsets[ell]
    tri = triangle_offsets[ell]
    stack[o] = wp.vec2i(0, b - 1)
    top = wp.int32(1)
    n = wp.int32(0)
    while top > 0:
        top -= 1
        interval = stack[o + top]
        i = interval[0]
        j = interval[1]
        if j - i >= 2:
            k = prev[base + i * b + j]
            if k >= 0:
                out_triangles[tri + n, 0] = flat_loops[o + i]
                out_triangles[tri + n, 1] = flat_loops[o + j]
                out_triangles[tri + n, 2] = flat_loops[o + k]
                n += 1
                stack[o + top] = wp.vec2i(i, k)
                top += 1
                stack[o + top] = wp.vec2i(k, j)
                top += 1
    if n < b - 2:
        n = wp.where(all_or_nothing != 0, 0, n)
        wp.atomic_add(out_state, FILL_STATE_SHORTFALL, b - 2 - n)
    out_counts[ell] = n


@wp.kernel
def compact_fill_triangles(
    counts: wp.array[wp.int32],
    padded_offsets: wp.array[wp.int32],
    packed_ends: wp.array[wp.int32],
    padded: wp.array2d[wp.int32],
    out_triangles: wp.array2d[wp.int32],
) -> None:
    # Close the gaps a skipped apex left in the padded per-loop triangle blocks. ``packed_ends`` is
    # the *inclusive* scan of ``counts``, so a loop's packed block ends there and begins
    # ``counts[ell]`` earlier -- the same buffer the caller read its total from, rather than a
    # second exclusive scan of it.
    ell, t = wp.tid()
    count = counts[ell]
    if t >= count:
        return
    dst = packed_ends[ell] - count + t
    src = padded_offsets[ell] + t
    out_triangles[dst, 0] = padded[src, 0]
    out_triangles[dst, 1] = padded[src, 1]
    out_triangles[dst, 2] = padded[src, 2]


@wp.kernel
def flag_bad_triangulations(
    loop_offsets: wp.array[wp.int32],
    dp_offsets: wp.array[wp.int32],
    dp: wp.array[wp.float32],
    active: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # Per-loop min-area retry mask: the whole-loop interval is dp[0, B - 1]. Testing it on device
    # replaces copying every loop's ``B x B`` table to the host to read one scalar out of it.
    # ``out_state[FILL_STATE_RETRY]`` (arriving zeroed) is set by any loop that fails, so the
    # caller's "does any loop need the fallback" test is one 4-byte read rather than a reduction
    # over the mask. Every writer stores the same value, so the race is benign. A loop the first
    # sweep skipped (``flag_steep_loops``) goes on to the retry with its table still zeroed.
    ell = wp.int32(wp.tid())
    if active[ell] == LOOP_IDLE:
        active[ell] = LOOP_FRESH
        out_state[FILL_STATE_RETRY] = 1
        return
    # The magnitude: ``fill_dp_rows`` marks a written cell in the sign (``cell_is_written``).
    top = wp.abs(dp[dp_offsets[ell] + loop_offsets[ell + 1] - loop_offsets[ell] - 1])
    bad = top >= BAD_METRIC
    active[ell] = wp.where(bad, LOOP_REFILL, LOOP_IDLE)
    if bad:
        out_state[FILL_STATE_RETRY] = 1


# ``probe_rim_edges``' two non-vertex answers: a rim edge no face contains, and one several do.
RIM_NO_FACE = -1
RIM_MANY_FACES = -2


@wp.func
def corner_in_range(v: wp.int32, n: wp.int32) -> wp.int32:
    # ``1`` when vertex index ``v`` lies in ``[0, n)``: one unsigned compare covers both ends. The
    # rim-edge passes test every corner they index a vertex-sized table by, skip one outside and
    # raise the caller's flag, so a malformed face buffer raises on the host instead of reading
    # out of bounds -- the check a separate ``minmax`` of the faces used to make.
    return wp.where(wp.uint32(v) < wp.uint32(n), wp.int32(1), wp.int32(0))


@wp.kernel
def probe_rim_edges(
    faces: wp.array[wp.int32],
    sorted_rim_keys: wp.array[wp.uint64],
    rim_slots: wp.array[wp.int32],
    base: wp.uint64,
    out_third: wp.array[wp.int32],
    out_flag: wp.array[wp.int32],
) -> None:
    # One thread per face: find, for every rim edge, the vertex opposite it in the faces containing
    # it. The rim is the small side of the question, so the rim's keys are the sorted table and
    # each face probes it with its own three edges -- where probing a sorted table of every mesh
    # edge with the rim's cost a radix sort over the whole mesh.
    #
    # ``out_third`` arrives as ``RIM_NO_FACE`` and ends as the third vertex of the *single*
    # adjacent face, or ``RIM_NO_FACE`` / ``RIM_MANY_FACES`` when there is none or more than one --
    # a face count folded into the answer, so one buffer carries what a count and a vertex did.
    # The first face claims the slot with a compare-and-swap, and any later one finds it taken and
    # marks it; every such writer stores the same value, so the race is benign.
    #
    # A key can occur at more than one rim slot (a loop that walks one edge twice), so every
    # matching slot is visited rather than the first.
    #
    # A face with a corner outside ``[0, base)`` is skipped and raises ``out_flag[0]``: its third
    # corner would index the vertices out of bounds in ``rim_opposite_positions``.
    f = wp.int32(wp.tid())
    n = sorted_rim_keys.shape[0]
    n_vertices = wp.int32(base)
    v0, v1, v2 = corner_triple(faces, f)
    if (
        corner_in_range(v0, n_vertices)
        + corner_in_range(v1, n_vertices)
        + corner_in_range(v2, n_vertices)
        < 3
    ):
        out_flag[0] = 1
        return
    for k in range(3):
        # Halfedge ``h = 3f + k`` runs ``v_k -> v_{k+1}``; the third corner is the origin of the
        # previous halfedge, which is ``halfedge_prev`` rather than a second spelling of the cycle.
        h = 3 * f + k
        a = faces[h]
        b = faces[halfedge_next(h)]
        third = faces[halfedge_prev(h)]
        key = kernel_array.pack_edge_key(a, b, base)
        index = kernel_array.binary_search_index_left(sorted_rim_keys, key)
        while index < n and sorted_rim_keys[index] == key:
            slot = rim_slots[index]
            if wp.atomic_cas(out_third, slot, RIM_NO_FACE, third) != RIM_NO_FACE:
                out_third[slot] = RIM_MANY_FACES
            index += 1


@wp.kernel
def rim_opposite_positions(
    vertices: wp.array[wp.vec3],
    third: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3],
    out_valid: wp.array[wp.int32],
) -> None:
    # Per rim edge: a single adjacent face means its third vertex blends the fill dihedral metrics
    # into the surface; none, or several, and the edge has no one opposite vertex.
    t = wp.int32(wp.tid())
    out_positions[t] = wp.vec3(0.0, 0.0, 0.0)
    out_valid[t] = wp.int32(0)
    if third[t] >= 0:
        out_positions[t] = vertices[third[t]]
        out_valid[t] = wp.int32(1)


@wp.kernel
def mark_forbidden_chords(
    faces: wp.array[wp.int32],
    flat_slot: wp.array[wp.int32],
    loop_id: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    dp_offsets: wp.array[wp.int32],
    out_mask: wp.array[wp.int32],
    out_flag: wp.array[wp.int32],
) -> None:
    # Chords (non-adjacent loop positions) that already exist as mesh edges are forbidden
    # outright, rather than re-routed. Idempotent writes: no atomics needed. One pass
    # over the whole mesh marks the masks of *all* loops, because ``flat_slot`` distinguishes them:
    # an edge whose endpoints land in two different loops is not a chord of either. One thread per
    # halfedge, its endpoints read off ``faces``: an interior edge is visited from both sides, and
    # the second visit writes what the first did. An endpoint outside the ``(n_vertices,)``
    # ``flat_slot`` is skipped and raises ``out_flag[0]`` (``corner_in_range``).
    u, v = halfedge_endpoints(faces, wp.int32(wp.tid()))
    n_vertices = flat_slot.shape[0]
    if corner_in_range(u, n_vertices) + corner_in_range(v, n_vertices) < 2:
        out_flag[0] = 1
        return
    tu = flat_slot[u]
    tv = flat_slot[v]
    if tu < 0 or tv < 0:
        return
    ell = loop_id[tu]
    if ell != loop_id[tv]:
        return
    o = loop_offsets[ell]
    b = loop_offsets[ell + 1] - o
    lo = wp.min(tu, tv) - o
    hi = wp.max(tu, tv) - o
    if hi - lo >= 2 and hi - lo <= b - 2:
        base = dp_offsets[ell]
        out_mask[base + lo * b + hi] = wp.int32(1)
        out_mask[base + hi * b + lo] = wp.int32(1)


# --- stitching two boundary loops -------------------------------------------------------------


@wp.func
def rim_vertex(
    loop: wp.array[wp.int32], n: wp.int32, i: wp.int32, shift: wp.int32, flip: wp.bool
) -> wp.int32:
    # Entry ``i`` of a rim loop rolled by ``shift`` -- of the *reversed* loop when ``flip`` -- read
    # straight from the loop: ``loop[n - 1 - wrap(i + shift)]`` or ``loop[wrap(i + shift)]``. One
    # rule for the reversal, the rolls and their composition, so ``stitch_loops`` never
    # materializes the reversed or rolled loops it reasons about.
    k = _wrap(i + shift, n)
    if flip:
        k = n - 1 - k
    return loop[k]


@wp.func
def stitch_rim_entry(
    loop_a: wp.array[wp.int32],
    loop_b: wp.array[wp.int32],
    t: wp.int32,
    shift_a: wp.int32,
    shift_b: wp.int32,
) -> tuple[wp.int32, wp.int32, wp.int32]:
    # Thread ``t`` of a launch over both rims' ``n + m`` slots: its slot on its own rim, the rim
    # vertex there and the one after it -- rim A reversed, so both rims wind the same way, and rim
    # B as given, each rolled by its shift. The two stitch rim passes below share it and differ in
    # what they write: positions only, or the rolled loops and their rim-edge keys too.
    n = loop_a.shape[0]
    if t < n:
        return (
            t,
            rim_vertex(loop_a, n, t, shift_a, True),
            rim_vertex(loop_a, n, t + 1, shift_a, True),
        )
    j = t - n
    m = loop_b.shape[0]
    return j, rim_vertex(loop_b, m, j, shift_b, False), rim_vertex(loop_b, m, j + 1, shift_b, False)


@wp.kernel
def stitch_rim_positions(
    vertices_a: wp.array[wp.vec3],
    loop_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    loop_b: wp.array[wp.int32],
    shift_a: wp.int32,
    shift_b: wp.int32,
    out_a_pos: wp.array[wp.vec3],
    out_b_pos: wp.array[wp.vec3],
    out_loop_a: wp.array[wp.int32],
    out_loop_b: wp.array[wp.int32],
) -> None:
    # Both rims' positions in one launch over ``n + m`` threads (``stitch_rim_entry``).
    # ``out_loop_a`` / ``out_loop_b``, when not empty (``None`` at launch), also take the rolled
    # loops' vertex ids.
    t = wp.int32(wp.tid())
    j, v, _next = stitch_rim_entry(loop_a, loop_b, t, shift_a, shift_b)
    if t < loop_a.shape[0]:
        out_a_pos[j] = vertices_a[v]
        if out_loop_a.shape[0] > 0:
            out_loop_a[j] = v
    else:
        out_b_pos[j] = vertices_b[v]
        if out_loop_b.shape[0] > 0:
            out_loop_b[j] = v


@wp.kernel
def stitch_rolled_rims(
    vertices_a: wp.array[wp.vec3],
    loop_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    loop_b: wp.array[wp.int32],
    start: wp.array[wp.int32],
    base_a: wp.uint64,
    base_b: wp.uint64,
    out_a_pos: wp.array[wp.vec3],
    out_b_pos: wp.array[wp.vec3],
    out_loop_a: wp.array[wp.int32],
    out_loop_b: wp.array[wp.int32],
    out_keys_a: wp.array[wp.uint64],
    out_slots_a: wp.array[wp.int32],
    out_keys_b: wp.array[wp.uint64],
    out_slots_b: wp.array[wp.int32],
) -> None:
    # ``stitch_rim_positions`` rolled to the band start ``start[0:2]`` read on the device (the
    # closest pair ``global_argmin`` wrote), also writing the rolled loops and each rim edge's
    # sort entry (``write_rim_sort_entry``, keyed on slot ``j``'s edge ``(loop[j], loop[j + 1])``)
    # for each rim's rim-opposite probe, under that rim's own mesh radix.
    t = wp.int32(wp.tid())
    j, v, v_next = stitch_rim_entry(loop_a, loop_b, t, start[0], start[1])
    if t < loop_a.shape[0]:
        out_a_pos[j] = vertices_a[v]
        out_loop_a[j] = v
        write_rim_sort_entry(v, v_next, base_a, j, out_keys_a, out_slots_a)
    else:
        out_b_pos[j] = vertices_b[v]
        out_loop_b[j] = v
        write_rim_sort_entry(v, v_next, base_b, j, out_keys_b, out_slots_b)


# The two costs ``row_argmin`` minimises, selected per launch (warp-uniform).
LOOP_PAIR_PERIMETER = wp.int32(0)
LOOP_PAIR_SQ_DISTANCE = wp.int32(1)


@wp.func
def loop_pair_cost(
    a_pos: wp.array[wp.vec3],
    b_pos: wp.array[wp.vec3],
    n_a: wp.int32,
    i: wp.int32,
    j: wp.int32,
    metric: wp.int32,
) -> wp.float32:
    # The cost of pairing rim-A position ``i`` with rim-B position ``j``: with
    # ``LOOP_PAIR_PERIMETER`` the triangle perimeter less its A edge,
    # ``|a_i - b_j| + |a_{i+1} - b_j|`` (the zippering's objective), otherwise the squared distance
    # ``|a_i - b_j|^2`` (the stitch band's start pair). Evaluated where it is minimised rather than
    # tabulated first: every reader takes a row's minimum, so a whole ``(n_a, n_b)`` table was
    # written to be read once.
    b = b_pos[j]
    if metric == LOOP_PAIR_SQ_DISTANCE:
        return wp.length_sq(a_pos[i] - b)
    return wp.length(a_pos[i] - b) + wp.length(a_pos[loop_point(i + 1, n_a)] - b)


# Lanes per row of ``row_argmin``.
ROW_ARGMIN_BLOCK = 64


@wp.kernel(enable_backward=False)
def row_argmin(
    a_pos: wp.array[wp.vec3],
    b_pos: wp.array[wp.vec3],
    n_a: wp.int32,
    m_b: wp.int32,
    metric: wp.int32,
    out_col: wp.array[wp.int32],
    out_val: wp.array[wp.float32],
) -> None:
    # Each A row's lowest-cost B column (``loop_pair_cost``), lowest column winning a tie -- the
    # answer of one thread walking the row with ``update_argmin``, bit for bit: each lane walks the
    # columns congruent to it in ascending order, and ``reduce.block_argmin`` takes the smallest
    # value and the lowest column among the lanes that attained it.
    #
    # One block per row (``wp.launch_tiled(dim=n_a)``) because the costs are no longer tabulated by
    # a 2-D launch first: one thread per row walking every column measured 0.79x at 4 096-vertex
    # rims, where the tabulation's parallelism was worth more than the table's traffic. Lanes stride
    # by ``wp.block_dim()``, so the one CPU lane walks the whole row.
    i, lane = wp.tid()
    best_col = INT32_MAX_CONSTANT
    best_val = FLOAT32_INF_CONSTANT
    for j in range(lane, m_b, wp.block_dim()):
        update_argmin(best_val, best_col, loop_pair_cost(a_pos, b_pos, n_a, i, j, metric), j)
    best_val, best_col = block_argmin(best_val, best_col)
    if lane == 0:
        out_col[i] = best_col
        out_val[i] = best_val


@wp.kernel(enable_backward=False)
def global_argmin(
    col_min: wp.array[wp.int32],
    val_min: wp.array[wp.float32],
    n_a: wp.int32,
    out_shift: wp.array[wp.int32],
) -> None:
    # Single-thread reduction: out_shift = (shift_a, shift_b, 0, ...).
    #
    # One lane walking ``n_a`` elements looks like the antipattern it usually is, and folding it
    # into ``row_argmin`` -- which would reduce each row's winner into a packed
    # ``pack_nearest_key`` atomic and drop this launch entirely -- was measured and **declined**. It
    # is a fraction of a percent of the whole ``stitch_loops`` call at every rim size, it is
    # launch-dominated rather than loop-dominated, and its share *falls* with rim size, so the
    # saving would be largest exactly where the call is already cheap.
    best_row = wp.int32(0)
    best_val = val_min[0]
    for i in range(1, n_a):
        update_argmin(best_val, best_row, val_min[i], i)
    out_shift[0] = best_row
    out_shift[1] = col_min[best_row]
    # Any slot past the pair is a flag a later launch may raise, laid down clear here
    # (``stitch_loops_min_weight``'s face range flag).
    for k in range(2, out_shift.shape[0]):
        out_shift[k] = 0


@wp.kernel(enable_backward=False)
def resolve_corrections(
    a_pos: wp.array[wp.vec3],
    b_pos: wp.array[wp.vec3],
    unsorted_indices: wp.array[wp.int32],
    next_indices: wp.array[wp.int32],
    n_corrections: wp.int32,
    row_roll: wp.int32,
    col_roll: wp.int32,
    n_a: wp.int32,
    m_b: wp.int32,
    out_edge: wp.array[wp.int32],
) -> None:
    # Single-thread sequential correction: force ``out_edge`` non-decreasing by re-picking, for
    # each unsorted edge, the B vertex minimizing the perimeter within the bracket of its stable
    # neighbours. ``out_edge`` has length ``n_a + 1`` with the sentinel ``out_edge[n_a] == m_b``.
    # The perimeter is ``loop_pair_cost`` over the unrolled loops, indexed through the running
    # ``row_roll``/``col_roll``.
    for k in range(n_corrections):
        idx = unsorted_indices[k]
        lo = out_edge[idx - 1]
        hi = out_edge[next_indices[k]]
        if hi > m_b - 1:
            hi = m_b - 1
        row = _wrap(idx + row_roll, n_a)
        best_col = lo
        best_val = loop_pair_cost(
            a_pos, b_pos, n_a, row, _wrap(lo + col_roll, m_b), LOOP_PAIR_PERIMETER
        )
        for c in range(lo + 1, hi + 1):
            cost = loop_pair_cost(
                a_pos, b_pos, n_a, row, _wrap(c + col_roll, m_b), LOOP_PAIR_PERIMETER
            )
            update_argmin(best_val, best_col, cost, c)
        out_edge[idx] = best_col


@wp.kernel
def bridge_faces(
    loop_a: wp.array[wp.int32],
    loop_b: wp.array[wp.int32],
    edge: wp.array[wp.int32],
    row_roll: wp.int32,
    col_roll: wp.int32,
    b_offset: wp.int32,
    out_faces: wp.array[wp.int32],
) -> None:
    # The band's triangles in one launch over ``n + m`` threads, into one buffer: A-edge ``i``'s
    # triangle at row ``i``, B-edge ``j``'s at row ``n + j``. Both rims are read through
    # ``rim_vertex`` -- A reversed and rolled by ``row_roll``, B rolled by ``col_roll`` and offset
    # by ``b_offset`` into the concatenated vertex buffer -- so the rolled loops are never written.
    t = wp.int32(wp.tid())
    n = loop_a.shape[0]
    m = loop_b.shape[0]
    if t < n:
        i = t
        out_faces[3 * t + 0] = rim_vertex(loop_a, n, i, row_roll, True)
        out_faces[3 * t + 1] = rim_vertex(loop_a, n, i + 1, row_roll, True)
        out_faces[3 * t + 2] = rim_vertex(loop_b, m, edge[i], col_roll, False) + b_offset
        return
    j = t - n
    # ``edge`` is non-decreasing, so the upper bound over its first ``n`` entries is the count of
    # entries at or below ``j`` -- the A-loop vertex this B-loop vertex fans to. A result of ``n``
    # wraps to the first.
    apex = kernel_array.binary_search_index(edge[:n], j) % n
    # The B edge is reversed (``fliplr``) so the bridge winding matches mesh B's faces.
    out_faces[3 * t + 0] = rim_vertex(loop_b, m, j + 1, col_roll, False) + b_offset
    out_faces[3 * t + 1] = rim_vertex(loop_b, m, j, col_roll, False) + b_offset
    out_faces[3 * t + 2] = rim_vertex(loop_a, n, apex, row_roll, True)


# --- Minimum-weight hole triangulation (the Liepa/Klincsek interval DP) -----------------------


# --- Metric-based two-hole stitching (the same DP over a grid rather than an interval) ---------

# Stitch-metric selectors for ``stitch_triangle_metric`` / ``stitch_edge_metric`` / stitch DP.
METRIC_COMPLEX_STITCH = wp.int32(0)
METRIC_EDGE_LENGTH_STITCH = wp.int32(1)
METRIC_VERTICAL_STITCH = wp.int32(2)

# came-from directions stored per grid cell.
CAME_NONE = wp.int32(-1)
CAME_A = wp.int32(0)  # reached (i, j) by advancing loop A: from (i-1, j)
CAME_B = wp.int32(1)  # reached (i, j) by advancing loop B: from (i, j-1)


@wp.func
def stitch_triangle_metric(
    a: wp.vec3, b: wp.vec3, c: wp.vec3, up: wp.vec3, metric_id: wp.int32
) -> wp.float32:
    # Per-band-triangle term of each stitch metric. ``a`` and ``c`` MUST be the two ends of the
    # *new connection edge* this band triangle introduces (one vertex of each rim) and ``b`` the
    # remaining, rim-side corner -- ``edge_length_stitch`` is documented as "summed connection-edge
    # length" and reads exactly that pair. The other two metrics are invariant under any
    # permutation of the three corners (``triangle_aspect_ratio`` is symmetric, and the vertical
    # term uses only ``|cross|``, ``|dot(up, cross)|`` and the sum of squared side lengths), so
    # this ordering rule constrains nothing but the metric that reads it.
    if metric_id == METRIC_EDGE_LENGTH_STITCH:
        return wp.length(c - a)
    if metric_id == METRIC_VERTICAL_STITCH:
        ab = b - a
        ac = c - a
        bc = c - b
        norm = wp.cross(ab, ac)
        pp = wp.abs(wp.dot(up, norm))
        sides = wp.length_sq(ab) + wp.length_sq(ac) + wp.length_sq(bc)
        return wp.length_sq(norm) + 100.0 * pp * pp + 0.5 * sides * sides
    # METRIC_COMPLEX_STITCH: proportional to triangle aspect ratio (1e-2 as aspect is unbounded).
    return (triangle_aspect_ratio(a, b, c) - 1.0) * 0.01


@wp.func
def stitch_edge_metric(a: wp.vec3, b: wp.vec3, lft: wp.vec3, rgt: wp.vec3) -> wp.float32:
    # complex_stitch edge term: (1 - cos dihedral) * 1e4 between the two triangles sharing edge a-b
    # Normals are unit here, unlike the fill dihedral.
    ab = b - a
    norm_l = wp.normalize(wp.cross(lft - a, ab))
    norm_r = wp.normalize(wp.cross(ab, rgt - a))
    return (1.0 - wp.dot(norm_l, norm_r)) * 1.0e4


@wp.kernel
def seed_stitch_tables(out_dp: wp.array2d[wp.float32], out_came: wp.array2d[wp.int32]) -> None:
    # Seed the stitch grid DP: every cell unreached (``BAD_METRIC``, no predecessor) except the
    # empty band consuming 0 edges of either loop, which costs nothing.
    i, j = wp.tid()
    out_dp[i, j] = wp.where(i == 0 and j == 0, wp.float32(0.0), BAD_METRIC)
    out_came[i, j] = -1


@wp.struct
class StitchTables:
    """
    The stitch DP's invariant inputs, bundled so the sweep's launches carry one argument.

    ``holes._run_stitch_dp`` launches one of the two kernels below repeatedly -- once per
    tile-diagonal, or once per anti-diagonal for the reference schedule -- and every one of these
    ten values is the same on every launch. Only the diagonal index and the two in-place DP tables
    vary. This is ``HoleFillTables``' argument exactly, in the same file and on the same shape of
    loop; see that struct's docstring for the per-argument cost model and for why the struct must
    be built **once**, outside the loop.

    Not graph capture: recording a graph costs at least what issuing the launches costs, so capture
    pays only on a sequence that is *replayed*, and this loop runs once per call. Measured at the
    diagonal schedule's launch count, capture-and-replay-once is a loss where a bundle is a
    substantial win. The tiled schedule then removed most of those launches outright, which is the
    one thing capture could not do here.
    """

    a_pos: wp.array[wp.vec3]
    b_pos: wp.array[wp.vec3]
    a_opp: wp.array[wp.vec3]
    a_opp_valid: wp.array[wp.int32]
    b_opp: wp.array[wp.vec3]
    b_opp_valid: wp.array[wp.int32]
    up: wp.vec3
    metric_id: wp.int32
    n_a: wp.int32
    n_b: wp.int32


@wp.func
def stitch_rim_index(k: wp.int32, n: wp.int32) -> wp.int32:
    # ``k`` modulo a rim of ``n`` for ``k`` in ``[-n, 2 n)``, which covers every index a cell
    # reads (``i - 2`` to ``i`` for ``i`` in ``[0, n]``) with no division.
    return wp.where(k < 0, k + n, wp.where(k >= n, k - n, k))


@wp.func
def stitch_cell_cost(
    tables: StitchTables,
    i: wp.int32,
    j: wp.int32,
    a_back: wp.vec3,
    a_prev: wp.vec3,
    a_cur: wp.vec3,
    a_opp_ok: wp.int32,
    a_opp: wp.vec3,
    b_back: wp.vec3,
    b_prev: wp.vec3,
    b_cur: wp.vec3,
    b_opp_ok: wp.int32,
    b_opp: wp.vec3,
    up_dp: wp.float32,
    up_came: wp.int32,
    left_dp: wp.float32,
    left_came: wp.int32,
) -> tuple[wp.float32, wp.int32]:
    # One cell of the stitch grid DP: ``dp[i, j]`` is the min cost of the band consuming ``i``
    # edges of A and ``j`` edges of B from the aligned start at cell (0, 0), and ``came[i, j]``
    # says which rim the last step advanced. It reads *only* its two predecessors' entries,
    # ``(i - 1, j)`` as ``up_*`` and ``(i, j - 1)`` as ``left_*`` (unread where ``i`` or ``j`` is
    # 0), which is what lets the kernels below schedule it differently, and keep the cells they
    # read in memory or in registers, and still agree cell for cell.
    #
    # Every position it reads is an argument: ``a_*`` are A's vertices ``i - 2``, ``i - 1`` and
    # ``i`` and the opposite vertex of rim edge ``i - 1`` with its validity, ``b_*`` B's at ``j``,
    # indices taken modulo the rim (``stitch_rim_index``). None depends on another
    # cell, so a schedule issues all of their loads at once, ahead of the predecessors.
    #
    # The caller owns cell (0, 0) and must not call here for it. The cost is returned rather than
    # stored so that no schedule has to decide where the answer goes.
    up = tables.up
    metric_id = tables.metric_id
    # Never let a full ring come from one loop before touching the other.
    if (i == tables.n_a and j == 0) or (j == tables.n_b and i == 0):
        return BAD_METRIC, CAME_NONE

    complex_edge = metric_id == METRIC_COMPLEX_STITCH
    # Both steps' costs are formed whether or not their predecessor exists, and chosen after: two
    # independent chains the compiler interleaves, where a branch each ran them in turn.
    #
    # Advance loop A: new triangle (a[i-1], b[j], a[i]). Whichever rim advances, the connection
    # edge the step introduces is (a[i], b[j]) -- the other two corners were already joined at the
    # cell this came from -- so both branches pass it as ``stitch_triangle_metric``'s first and
    # third arguments and the rim-side corner as the second.
    w_a = up_dp + stitch_triangle_metric(a_cur, a_prev, b_cur, up, metric_id)
    # Advance loop B: new triangle (a[i], b[j-1], b[j]).
    w_b = left_dp + stitch_triangle_metric(a_cur, b_prev, b_cur, up, metric_id)
    if complex_edge:
        # The apex of the band triangle placed at each predecessor: the vertex advanced to it.
        up_apex = wp.where(up_came == CAME_A, a_back, b_prev)
        left_apex = wp.where(left_came == CAME_A, a_prev, b_back)
        w_a = wp.where(
            up_came != CAME_NONE, w_a + stitch_edge_metric(a_prev, b_cur, up_apex, a_cur), w_a
        )
        w_b = wp.where(
            left_came != CAME_NONE, w_b + stitch_edge_metric(a_cur, b_prev, left_apex, b_cur), w_b
        )
        w_a = wp.where(a_opp_ok != 0, w_a + stitch_edge_metric(a_cur, a_prev, a_opp, b_cur), w_a)
        # ``stitch_rolled_rims`` keys slot k on the rim edge (loop[k], loop[k + 1]), so the edge
        # (b[j - 1], b[j]) introduced by the B step is slot j - 1, not j -- the same convention
        # the A step uses.
        w_b = wp.where(b_opp_ok != 0, w_b + stitch_edge_metric(b_prev, b_cur, b_opp, a_cur), w_b)
    best = FLOAT32_INF_CONSTANT
    best_came = CAME_NONE
    if i >= 1 and up_dp < BAD_METRIC:
        update_argmin(best, best_came, w_a, CAME_A)
    if j >= 1 and left_dp < BAD_METRIC:
        update_argmin(best, best_came, w_b, CAME_B)

    return best, best_came


@wp.func
def stitch_dp_cell(
    tables: StitchTables,
    i: wp.int32,
    j: wp.int32,
    out_dp: wp.array2d[wp.float32],
    out_came: wp.array2d[wp.int32],
) -> tuple[wp.float32, wp.int32]:
    # ``stitch_cell_cost`` reading its predecessors from the tables, as every schedule that keeps
    # the grid in memory does, and its positions at wrapped indices, every one unconditionally:
    # those it does not read are in range and unused, and the ones only ``complex_stitch`` reads
    # under that metric alone.
    up_dp = BAD_METRIC
    up_came = CAME_NONE
    if i >= 1:
        up_dp = out_dp[i - 1, j]
        up_came = out_came[i - 1, j]
    left_dp = BAD_METRIC
    left_came = CAME_NONE
    if j >= 1:
        left_dp = out_dp[i, j - 1]
        left_came = out_came[i, j - 1]
    n_a = tables.n_a
    n_b = tables.n_b
    a_slot = stitch_rim_index(i - 1, n_a)
    b_slot = stitch_rim_index(j - 1, n_b)
    # Only ``complex_stitch`` reads the apexes before the rim edges and the opposite vertices.
    a_back = wp.vec3()
    a_opp_ok = wp.int32(0)
    a_opp = wp.vec3()
    b_back = wp.vec3()
    b_opp_ok = wp.int32(0)
    b_opp = wp.vec3()
    if tables.metric_id == METRIC_COMPLEX_STITCH:
        a_back = tables.a_pos[stitch_rim_index(i - 2, n_a)]
        a_opp_ok = tables.a_opp_valid[a_slot]
        a_opp = tables.a_opp[a_slot]
        b_back = tables.b_pos[stitch_rim_index(j - 2, n_b)]
        b_opp_ok = tables.b_opp_valid[b_slot]
        b_opp = tables.b_opp[b_slot]
    return stitch_cell_cost(
        tables,
        i,
        j,
        a_back,
        tables.a_pos[a_slot],
        tables.a_pos[stitch_rim_index(i, n_a)],
        a_opp_ok,
        a_opp,
        b_back,
        tables.b_pos[b_slot],
        tables.b_pos[stitch_rim_index(j, n_b)],
        b_opp_ok,
        b_opp,
        up_dp,
        up_came,
        left_dp,
        left_came,
    )


@wp.kernel(enable_backward=False)
def stitch_dp_diag(
    tables: StitchTables,
    diag: wp.int32,
    out_dp: wp.array2d[wp.float32],
    out_came: wp.array2d[wp.int32],
) -> None:
    # One thread per cell (i, j) on anti-diagonal ``diag = i + j``; each reads only the previous
    # diagonal, so launching diag = 1, 2, ... in order are the DP barriers.
    #
    # This is the reference schedule. ``stitch_dp_tile`` below computes the identical cells in a
    # different order -- the difference is *only* where the barriers come from, a launch boundary
    # here against a block barrier there -- and
    # ``tests/test_holes.py::test_stitch_dp_tile_matches_diagonal`` pins the two to each other (on
    # the CPU device, the tiled schedule against ``stitch_dp_sweep``, which that device runs).
    i_lo = wp.max(0, diag - tables.n_b)
    i = i_lo + wp.int32(wp.tid())
    j = diag - i
    if i > tables.n_a or j < 0 or j > tables.n_b or (i == 0 and j == 0):
        return
    best, best_came = stitch_dp_cell(tables, i, j, out_dp, out_came)
    out_dp[i, j] = best
    out_came[i, j] = best_came


@wp.kernel(enable_backward=False)
def stitch_dp_sweep(
    tables: StitchTables, out_dp: wp.array2d[wp.float32], out_came: wp.array2d[wp.int32]
) -> None:
    # dim=1. Every cell by one thread in row-major order, which reaches ``(i - 1, j)`` and
    # ``(i, j - 1)`` before ``(i, j)``: the CPU engine. The CPU device runs a launch's threads in
    # turn, so the diagonal and tiled schedules' launches bought it no parallelism; this computes
    # the same cells with the same ``stitch_dp_cell`` in one launch.
    for i in range(tables.n_a + 1):
        for j in range(tables.n_b + 1):
            if i != 0 or j != 0:
                best, best_came = stitch_dp_cell(tables, i, j, out_dp, out_came)
                out_dp[i, j] = best
                out_came[i, j] = best_came


# Side of the square grid tile ``stitch_dp_tile`` gives one block, and the block's lane count with
# it. The tiled schedule trades launches for block barriers: a ``(n_a + 1) x (n_b + 1)`` grid takes
# ``2 * ceil(n / TILE)`` launches instead of ``n_a + n_b``, and each block pays ``2 * TILE - 1``
# barriers for the ``TILE^2`` cells it covers.
#
# **32 because that is one warp, and the barrier is the cost.** Swept 16/32/64/128/256 against the
# diagonal schedule on both devices at rims of 128 to 2 048: CUDA takes 11.0-13.3x and peaks at 32
# at every size, falling to ~10x at 64 and ~8.5x at 256 -- which is Warp's ``tile_reduce_impl``
# taking its ``warp_count == 1`` fast path (a ballot and a shuffle, no shared round trip: 126 ns
# against 325 at 64 lanes). The CPU device also prefers the tiled schedule, 2.4-7.8x, but peaks at
# 64; 32 costs it ~4% and one constant is worth that, so this is deliberately *not* device-split.
#
# One consequence of 32 being a single warp: the block needs no barrier at all at this width, so
# removing the ``wp.tile_sum`` below still passes here. Probe that guard at 64 lanes or more, where
# it fails every run.
STITCH_DP_TILE = 32

# Lanes of one CUDA warp: the width at which a stitch schedule keeps its wavefront in registers
# (``stitch_dp_warp_rows``).
WARP_LANES = 32

# Columns between a stripe's progress posts in ``stitch_dp_stripes``: each post is a fence and an
# atomic by the stripe's last lane, and the stripe below lags by up to this many steps more. Swept
# 2/4/8/16 at rims of 512 and 1 024 (2026-11-09): 2-4 best and within 2 % of each other, 8 1.02x,
# 16 1.07-1.08x.
STITCH_STRIPE_POST = 4


@wp.func
def stitch_dp_warp_rows(
    tables: StitchTables,
    i0: wp.int32,
    j0: wp.int32,
    n_cols: wp.int32,
    t: wp.int32,
    stripe: wp.int32,
    progress: wp.array[wp.int32],
    out_dp: wp.array2d[wp.float32],
    out_came: wp.array2d[wp.int32],
):
    # Rows ``i0 .. i0 + WARP_LANES - 1``, columns ``j0 .. j0 + n_cols - 1`` of the stitch grid by
    # one warp, lane ``t`` owning row ``i0 + t`` and computing column ``j0 + d - t`` at step
    # ``d``. A cell's left predecessor is then the lane's own cell of the step before and its upper
    # one lane ``t - 1``'s, passed by a shuffle: only lane 0's upper cells and the first column's
    # left ones read the grid. The cells are ``stitch_cell_cost``'s, so every schedule agrees bit
    # for bit.
    #
    # ``stripe < 0`` is a square of ``stitch_dp_tile``, whose borders earlier launches wrote
    # (``progress`` unread). ``stripe >= 0`` is a stripe of ``stitch_dp_stripes`` (``j0 == 0``,
    # every column): lane 0 waits until ``progress[stripe - 1]``, the columns the stripe above has
    # finished, passes the one it reads, and reads it from L2; the last lane posts this stripe's
    # every ``STITCH_STRIPE_POST`` columns behind a fence.
    i = i0 + t
    n_a = tables.n_a
    n_b = tables.n_b
    # The lane's A side, the same at every step of its row. A lane past the grid's last row reads
    # row ``n_a``'s, unused.
    i_read = wp.min(i, n_a)
    a_slot = stitch_rim_index(i_read - 1, n_a)
    a_back = tables.a_pos[stitch_rim_index(i_read - 2, n_a)]
    a_prev = tables.a_pos[a_slot]
    a_cur = tables.a_pos[stitch_rim_index(i_read, n_a)]
    a_opp_ok = tables.a_opp_valid[a_slot]
    a_opp = tables.a_opp[a_slot]
    # The lane's last cell: ``(i, j - 1)`` at the next step, and lane ``t + 1``'s upper predecessor.
    mine_dp = wp.float32(BAD_METRIC)
    mine_came = wp.int32(CAME_NONE)
    # The columns the stripe above has posted, as last read (warp-uniform).
    posted = wp.int32(-1)
    for d in range(n_cols + WARP_LANES - 1):
        # The step's B side first, by every lane at a column clamped into the grid (an idle lane's
        # values are unused): no load waits on a cell.
        j = j0 + d - t
        j_read = wp.clamp(j, 0, n_b)
        b_slot = stitch_rim_index(j_read - 1, n_b)
        b_back = tables.b_pos[stitch_rim_index(j_read - 2, n_b)]
        b_prev = tables.b_pos[b_slot]
        b_cur = tables.b_pos[stitch_rim_index(j_read, n_b)]
        b_opp_ok = tables.b_opp_valid[b_slot]
        b_opp = tables.b_opp[b_slot]
        # Every lane shuffles and waits, the idle ones included: both need the whole warp.
        up_dp = warp_shuffle_up_float(mine_dp)
        up_came = warp_shuffle_up_int(mine_came)
        if stripe > 0 and d < n_cols and posted <= d:
            while posted <= d:
                posted = warp_broadcast(-1, load_volatile_int(progress, stripe - 1), 0)
            # Every cell the stripe above posted is visible past the fence it posted behind.
            thread_fence()
        dj = d - t
        if dj >= 0 and dj < n_cols:
            if t == 0 and i >= 1:
                if stripe > 0:
                    # Declined (2026-11-09): reading the next column a step ahead, before the cell
                    # it does not feed. Flat at rims of 512 and 1 024: this read is not the step.
                    up_dp = load_coherent_float_2d(out_dp, i - 1, j)
                    up_came = load_coherent_int_2d(out_came, i - 1, j)
                else:
                    up_dp = out_dp[i - 1, j]
                    up_came = out_came[i - 1, j]
            left_dp = mine_dp
            left_came = mine_came
            if dj == 0 and j >= 1:
                left_dp = out_dp[i, j - 1]
                left_came = out_came[i, j - 1]
            if i <= n_a and j <= n_b:
                if i != 0 or j != 0:
                    best, best_came = stitch_cell_cost(
                        tables,
                        i,
                        j,
                        a_back,
                        a_prev,
                        a_cur,
                        a_opp_ok,
                        a_opp,
                        b_back,
                        b_prev,
                        b_cur,
                        b_opp_ok,
                        b_opp,
                        up_dp,
                        up_came,
                        left_dp,
                        left_came,
                    )
                    mine_dp = best
                    mine_came = best_came
                else:
                    # The seed: the empty band, which costs nothing.
                    mine_dp = wp.float32(0.0)
                    mine_came = wp.int32(CAME_NONE)
                out_dp[i, j] = mine_dp
                out_came[i, j] = mine_came
                if stripe >= 0 and t == WARP_LANES - 1:
                    if (dj + 1) % STITCH_STRIPE_POST == 0 or j == n_b:
                        thread_fence()
                        wp.atomic_max(progress, stripe, j + 1)


@wp.kernel(enable_backward=False)
def stitch_dp_tile(
    tables: StitchTables,
    block_diag: wp.int32,
    bi_lo: wp.int32,
    tile: wp.int32,
    out_dp: wp.array2d[wp.float32],
    out_came: wp.array2d[wp.int32],
) -> None:
    # One *block* per ``tile x tile`` square of the grid, all the squares on one tile-diagonal
    # ``block_diag = bi + bj`` per launch. A square depends only on the squares above and to the
    # left of it, which sat on the previous tile-diagonal and so finished in the previous launch;
    # inside the square the same dependency makes its own anti-diagonals sequential, and *those*
    # barriers are block-local rather than launches. That is the whole point: the grid needs
    # ``n_a + n_b`` sequential steps either way, and this pays for all but ``2 * ceil(n / tile)``
    # of them with a block barrier at a few hundred nanoseconds instead of a launch at ~12 us.
    #
    # ``wp.tile_sum`` over a per-lane value is the barrier. Warp exposes no bare ``__syncthreads``
    # (there is no barrier builtin), and a block-collective reduction both synchronises and orders
    # the global writes the next diagonal reads -- verified by removing it, which fails every run
    # at 64 lanes and above and, at 32, passes only because one warp needs no barrier at all.
    #
    # **The lane stride is ``wp.block_dim()``, not ``tile``.** They agree on CUDA, where the launch
    # passes ``tile`` as its ``block_dim``. On the CPU device ``wp.launch_tiled`` runs one lane per
    # block through Warp 1.20, so the runtime value reads 1 and that single lane walks every row of
    # each anti-diagonal in turn -- correct, because the cells of one anti-diagonal are independent
    # of each other. With the constant it would compute one cell in ``tile`` and leave the rest of
    # the square at its fill value.
    #
    # **A square of one warp keeps its wavefront in registers** (``stitch_dp_warp_rows``): the
    # memory form's step was a chain of L2 loads -- the predecessors, then the positions behind
    # their branches -- and its cells' arithmetic ran a branch at a time. With the predecessors
    # shuffled, every position load issued ahead of the cell and both of a cell's step costs formed
    # before the choice (``stitch_cell_cost``), the kernel took 0.67x at rims of 512 and 1 024
    # (2026-11-09), byte-identical. CUDA's default is now ``stitch_dp_stripes``, the same warp
    # wavefront without the tile-diagonal barriers; the memory form below is the CPU device's (one
    # lane a block) and any wider tile's.
    blk, t = wp.tid()
    bi = bi_lo + blk
    i0 = bi * tile
    j0 = (block_diag - bi) * tile
    n_a = tables.n_a
    n_b = tables.n_b
    if wp.block_dim() == WARP_LANES and tile == WARP_LANES and kernel_array.device_is_cpu() == 0:
        # ``progress`` is unread for a square (``stripe < 0``): any ``int32`` array will do.
        stitch_dp_warp_rows(
            tables, i0, j0, WARP_LANES, t, wp.int32(-1), tables.a_opp_valid, out_dp, out_came
        )
        return
    for d in range(2 * tile - 1):
        di = t
        while di < tile:
            dj = d - di
            if dj >= 0 and dj < tile:
                i = i0 + di
                j = j0 + dj
                # The grid is ``(n_a + 1) x (n_b + 1)``, so the last tile of each axis is partial;
                # and cell (0, 0) is the seed the driver wrote, not a cell to compute.
                if i <= n_a and j <= n_b and (i != 0 or j != 0):
                    best, best_came = stitch_dp_cell(tables, i, j, out_dp, out_came)
                    out_dp[i, j] = best
                    out_came[i, j] = best_came
            di += wp.block_dim()
        # Every lane must see this anti-diagonal's writes before reading them as the next one's
        # predecessors.
        block_barrier()


@wp.kernel(enable_backward=False)
def stitch_dp_stripes(
    tables: StitchTables,
    ticket: wp.array[wp.int32],
    progress: wp.array[wp.int32],
    out_dp: wp.array2d[wp.float32],
    out_came: wp.array2d[wp.int32],
) -> None:
    # The whole grid in one launch, a warp a ``WARP_LANES``-row stripe sweeping every column
    # (``stitch_dp_warp_rows``), each stripe following the one above as it posts its progress.
    # The tile-diagonal schedule (``stitch_dp_tile``) runs ``2 * tile - 1`` steps a square and
    # finishes a tile-diagonal before starting the next, about ``4 n`` cell steps for a grid whose
    # dependency depth is ``2 n``; here a stripe trails the one above by a stripe's height and a
    # post, ``n_b + (1 + STITCH_STRIPE_POST / WARP_LANES) n_a`` steps in all, and no launch between:
    # ``stitch_min_weight`` 0.71-0.73x the one-warp squares at rims of 512 and 1 024 (2026-11-09),
    # byte-identical. A step is ~2.7 us there against the squares' ~2.2 (lane 0 reads its upper
    # cell from L2 and the stripe waits), and it is the complex metric's arithmetic either way.
    #
    # A stripe waits only on the stripe above, so a block takes its stripe from ``ticket`` (one
    # slot, arriving ``-1``) rather than its index: a stripe is handed out only after every stripe
    # above it went to a block already running, so the wait always ends whatever order the blocks
    # are scheduled in. ``progress`` (one slot a stripe) arrives ``-1``. CUDA only, at
    # ``WARP_LANES`` lanes a block.
    _blk, t = wp.tid()
    taken = wp.int32(0)
    if t == 0:
        taken = wp.atomic_add(ticket, 0, 1) + 1
    stripe = warp_broadcast(-1, taken, 0)
    stitch_dp_warp_rows(
        tables, stripe * WARP_LANES, 0, tables.n_b + 1, t, stripe, progress, out_dp, out_came
    )


@wp.kernel(enable_backward=False)
def trace_stitch_band(
    came: wp.array2d[wp.int32],
    loop_a: wp.array[wp.int32],
    loop_b: wp.array[wp.int32],
    b_offset: wp.int32,
    out_faces: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
) -> None:
    # The band triangles, traced from cell ``(n_a, n_b)`` back to the seed along ``came`` by one
    # thread: the walk is a dependency chain, and its table never leaves the device. Triangle ``t``
    # is the ``t``-th step back, ``loop_a`` / ``loop_b`` are the rolled rims and B's vertices are
    # offset into the combined buffer. A cell with no predecessor (``CAME_NONE``) stops the walk
    # early, and ``out_count[0]`` says how many triangles were written.
    n_a = loop_a.shape[0]
    n_b = loop_b.shape[0]
    i = n_a
    j = n_b
    t = wp.int32(0)
    while i > 0 or j > 0:
        step = came[i, j]
        if step == CAME_A:
            out_faces[3 * t + 0] = loop_a[(i - 1) % n_a]
            out_faces[3 * t + 1] = loop_a[i % n_a]
            out_faces[3 * t + 2] = loop_b[j % n_b] + b_offset
            i = i - 1
        elif step == CAME_B:
            out_faces[3 * t + 0] = loop_a[i % n_a]
            out_faces[3 * t + 1] = loop_b[j % n_b] + b_offset
            out_faces[3 * t + 2] = loop_b[(j - 1) % n_b] + b_offset
            j = j - 1
        else:
            break
        t = t + 1
    out_count[0] = t


@wp.kernel
def combined_rim_loops(
    loop_a: wp.array[wp.int32],
    loop_b: wp.array[wp.int32],
    b_offset: wp.int32,
    out_loops: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
) -> None:
    # Both stitched rims as two packed loops of the combined mesh, one thread per slot: rim A as
    # given, rim B offset past A's vertices, and their ``[0, n_a, n_a + n_b]`` offsets, which the
    # first thread writes (``stitch_smooth``'s derived refine target measures them).
    t = wp.int32(wp.tid())
    n_a = loop_a.shape[0]
    if t < n_a:
        out_loops[t] = loop_a[t]
    else:
        out_loops[t] = loop_b[t - n_a] + b_offset
    if t == 0:
        out_offsets[0] = wp.int32(0)
        out_offsets[1] = n_a
        out_offsets[2] = n_a + loop_b.shape[0]


@wp.kernel
def count_loop_vertices(
    flat_loops: wp.array[wp.int32],
    loop_id: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    n_vertices: wp.int32,
    out_counts: wp.array[wp.int32],
    out_fillable: wp.array[wp.bool],
) -> None:
    # How many packed loop slots each mesh vertex occupies, across *every* loop at once. The
    # range test is fused in rather than left to the caller because ``out_counts`` is indexed by
    # the value read here: a loop naming a vertex the mesh does not have would otherwise scatter
    # outside the histogram, which on the CPU device is host-heap corruption rather than a wrong
    # answer. Such a loop cannot be triangulated over mesh vertices either, so it is cleared.
    # ``loop_id`` may be empty, the loop then found by a search of ``loop_offsets``
    # (``array.loop_owner``), as in every rim kernel below that takes both.
    t = wp.int32(wp.tid())
    v = flat_loops[t]
    if v < 0 or v >= n_vertices:
        out_fillable[kernel_array.loop_owner(loop_id, loop_offsets, t)] = False
        return
    wp.atomic_add(out_counts, v, 1)


@wp.kernel
def scatter_fillable_loop_slots(
    flat_loops: wp.array[wp.int32],
    loop_id: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    vertex_counts: wp.array[wp.int32],
    out_fillable: wp.array[wp.bool],
    out_loop_slots: wp.array[wp.vec2i],
) -> None:
    # The pinch test, then which loop owns each mesh vertex and where along it, for the chord test
    # below. One occurrence count answers both pinch tests at once: a vertex holding two packed
    # slots is visited twice by one loop (that loop is pinched at it) or once by each of two loops
    # (both are pinched there), and in either case every loop touching it is unfillable -- so
    # "occupies more than one slot" is exactly the union of the two conditions. Such a vertex is
    # not written into the table, and every other one is held by exactly one slot, which is what
    # makes it single-valued with no collision to resolve -- and, since a vertex holds a slot
    # exactly when its count is 1, lets the chord test read the count as the table's validity and
    # the table start uninitialized. A loop the pinch test clears may still write its other
    # vertices, and the chord test may then clear it again: every write to ``out_fillable`` is an
    # idempotent ``False``, and a loop still fillable at the end had every vertex written. The
    # range test repeats ``count_loop_vertices``', which has already cleared such a loop.
    t = wp.int32(wp.tid())
    v = flat_loops[t]
    if v < 0 or v >= vertex_counts.shape[0]:
        return
    ell = kernel_array.loop_owner(loop_id, loop_offsets, t)
    if vertex_counts[v] > 1:
        out_fillable[ell] = False
        return
    out_loop_slots[v] = wp.vec2i(ell, t - loop_offsets[ell])


@wp.func
def clear_loop_if_chord(
    a: wp.int32,
    b: wp.int32,
    vertex_counts: wp.array[wp.int32],
    loop_slots: wp.array[wp.vec2i],
    loop_offsets: wp.array[wp.int32],
    out_fillable: wp.array[wp.bool],
) -> None:
    # A *chord* is a mesh edge joining two vertices of one boundary loop that are not neighbours
    # along it. A min-weight fill triangulates over the loop's own vertices, so it can propose that
    # chord as a fill edge -- and the mesh already has one, which makes the result non-manifold.
    # That is the hazard ``fill_min_weight(resolve_multiple_edges=True)`` works around after the
    # fact; naming it per loop lets a caller decide before filling. Symmetric in ``a`` and ``b``.
    # ``loop_slots[v]`` is written exactly where ``vertex_counts[v] == 1``
    # (``scatter_fillable_loop_slots``), so the count is tested before the table is read.
    if vertex_counts[a] != 1 or vertex_counts[b] != 1:
        return
    slot_a = loop_slots[a]
    slot_b = loop_slots[b]
    loop = slot_a[0]
    if slot_b[0] != loop:
        return
    size = loop_offsets[loop + 1] - loop_offsets[loop]
    gap = slot_a[1] - slot_b[1]
    if gap < 0:
        gap = -gap
    if gap != 1 and gap != size - 1:
        out_fillable[loop] = False


@wp.kernel
def clear_loops_with_chords(
    faces: wp.array[wp.int32],
    vertex_counts: wp.array[wp.int32],
    loop_slots: wp.array[wp.vec2i],
    loop_offsets: wp.array[wp.int32],
    out_fillable: wp.array[wp.bool],
) -> None:
    # The chord test over every face's three edges rather than over the unique edges: the only
    # write is an idempotent ``False`` and the test is symmetric in its two ends, so an edge seen
    # from both of its faces, in either direction, gives the answer it gives once -- and no sort is
    # needed to deduplicate them.
    f = wp.int32(wp.tid())
    a, b, c = corner_triple(faces, f)
    clear_loop_if_chord(a, b, vertex_counts, loop_slots, loop_offsets, out_fillable)
    clear_loop_if_chord(b, c, vertex_counts, loop_slots, loop_offsets, out_fillable)
    clear_loop_if_chord(c, a, vertex_counts, loop_slots, loop_offsets, out_fillable)


@wp.kernel
def loop_extreme_projection(
    vertices: wp.array[wp.vec3],
    loop_vertices: wp.array[wp.int32],
    loop_id: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    direction: wp.vec3,
    out_extremes: wp.array[wp.float32],
) -> None:
    # The smallest ``dot(position, direction)`` over each rim, which is where that rim's bottom
    # plane sits. ``out_extremes`` arrives pre-filled with +infinity.
    i = wp.int32(wp.tid())
    loop = kernel_array.loop_owner(loop_id, loop_offsets, i)
    wp.atomic_min(out_extremes, loop, wp.dot(vertices[loop_vertices[i]], direction))


@wp.kernel
def extend_rim_to_ring(
    vertices: wp.array[wp.vec3],
    loop_vertices: wp.array[wp.int32],
    loop_id: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    plane_normal: wp.vec3,
    plane_origin: wp.vec3,
    extremes: wp.array[wp.float32],
    extension: wp.float32,
    ring_base: wp.int32,
    out_positions: wp.array[wp.vec3],
    out_faces: wp.array2d[wp.int32],
) -> None:
    # One thread per rim vertex: project it onto its loop's plane and emit the two triangles
    # bridging its rim edge to the projected ring. The bridge addresses the ring by *index*
    # (``ring_base + slot``) and never reads a projected position, so the two are independent over
    # the same rim and one launch covers both.
    t = wp.int32(wp.tid())

    # The orthogonal projection onto the loop's plane. The *ring* of these is what the rim is
    # bridged to, so the extension is exactly the ruled surface between the two. The origin is per
    # loop rather than global because a bottom plane is fitted to each rim separately.
    #
    # The shared predicate takes the offset from the origin and returns it, so the origin is
    # subtracted and added back -- one more subtract than writing the projection out, and a
    # cancellation the direct form does not have. Not bit-identical to it, and deliberately so: the
    # disagreement sits at float32 epsilon and stays there whatever the model's scale or distance
    # from the origin, rather than growing. Face buffers are unchanged, so nothing topological turns
    # on it, and the off-plane residual is a wash between the two forms.
    #
    # The origin is the caller's ``plane_origin`` for every loop (``extend_hole``'s plane) or, when
    # ``extremes`` is non-empty, formed here from the loop's extreme projection (``build_bottom``'s
    # plane): a point on the plane through the rim's extreme vertex, pushed ``extension`` further
    # along ``-plane_normal``, of which only the component along ``plane_normal`` matters to the
    # projection. So no per-loop origin table is mapped first. ``loop_id`` may be empty
    # (``array.loop_owner``).
    a = loop_vertices[t]
    point = vertices[a]
    origin = plane_origin
    if extremes.shape[0] > 0:
        loop = kernel_array.loop_owner(loop_id, loop_offsets, t)
        origin = plane_normal * (extremes[loop] - extension)
    out_positions[t] = origin + project_out_normal(point - origin, plane_normal)

    # Two triangles per rim edge, joining it to the corresponding edge of the projected ring. The
    # rim runs with the surface on its left, so the quad ``(a, b, b', a')`` is wound the other way
    # round to keep the extension's outward side the same as the mesh's.
    next_slot = loop_next_slot(loop_id, loop_offsets, t)
    b = loop_vertices[next_slot]
    projected_a = ring_base + t
    projected_b = ring_base + next_slot

    row = wp.int32(2) * t
    out_faces[row, 0] = a
    out_faces[row, 1] = projected_b
    out_faces[row, 2] = b
    out_faces[row + wp.int32(1), 0] = a
    out_faces[row + wp.int32(1), 1] = projected_a
    out_faces[row + wp.int32(1), 2] = projected_b


@wp.func
def store_position_bits(out_rows: wp.array2d[wp.int32], row: wp.int32, p: wp.vec3) -> None:
    # A position stored as the bits of its three ``float32`` coordinates in an ``int32`` row, so it
    # rides back in the same readback as the integer counts beside it; the host views the rows as
    # ``float32``.
    for k in range(3):
        out_rows[row, k] = wp.cast(p[k], wp.int32)


@wp.kernel
def bridge_edge_census(
    faces: wp.array[wp.int32],
    queries: wp.array2d[wp.int32],
    vertices: wp.array[wp.vec3],
    out_census: wp.array2d[wp.int32],
) -> None:
    # Everything a bridge asks of the mesh about a handful of vertex pairs ``(u, v)``, from one
    # scan of the faces' edges: ``out_census[q, 0]`` counts the face edges joining ``u`` and ``v``
    # in either direction, ``[q, 1]`` those wound ``u -> v``, and ``[q, 2]`` is one plus the third
    # corner of a face winding ``u -> v`` (``0`` when none does). ``out_census`` arrives zeroed.
    #
    # The first two answer both halves of ``holes.bridge_edges``' validation with no edge table.
    # A row of ``boundary.oriented_boundary_edges`` is a face edge whose undirected key occurs
    # exactly once, so ``(u, v)`` is on the rim wound as its face winds it exactly when both counts
    # are 1; and the patch would duplicate an edge exactly when the first is nonzero -- a row of
    # ``edges.faces_to_edges(sorted=True)``. The third is the corner ``bridge_edges_smooth``'s
    # spline needs, for a boundary edge the one face's, so at most one thread stores it.
    #
    # With six rows past the queries (``vertices`` given), the spline's six positions come back in
    # the same readback (``store_position_bits``): the two bridged edges' endpoints, then the
    # third corner of each one's face, stored by the thread that finds it.
    #
    # The corners go into a ``wp.vec3i`` rather than staying the tuple ``corner_triple`` returns,
    # because ``k`` is a *runtime* index and a tuple cannot be subscripted by one in kernel scope.
    f, q = wp.tid()
    n_queries = queries.shape[0]
    positions = out_census.shape[0] > n_queries
    u = queries[q, 0]
    v = queries[q, 1]
    if positions and f == 0 and q < 2:
        store_position_bits(out_census, n_queries + 2 * q, vertices[u])
        store_position_bits(out_census, n_queries + 2 * q + 1, vertices[v])
    low = wp.min(u, v)
    high = wp.max(u, v)
    c0, c1, c2 = corner_triple(faces, f)
    corner = wp.vec3i(c0, c1, c2)
    for k in range(3):
        a = corner[k]
        b = corner[_wrap(k + 1, 3)]
        if wp.min(a, b) == low and wp.max(a, b) == high:
            wp.atomic_add(out_census, q, 0, 1)
            if a == u and b == v:
                wp.atomic_add(out_census, q, 1, 1)
                opposite = corner[_wrap(k + 2, 3)]
                out_census[q, 2] = opposite + 1
                if positions and q < 2:
                    store_position_bits(out_census, n_queries + 4 + q, vertices[opposite])


@wp.kernel
def rim_rows_and_tail_labels(
    edges: wp.array2d[wp.int32], vertex_labels: wp.array[wp.int32], out_table: wp.array2d[wp.int32]
) -> None:
    # Each oriented rim row ``(tail, head)`` followed by its tail's label, so ``join_closest_
    # components`` reads the rim and the only labels it ever consults (every rim vertex is some
    # row's tail) in one copy, rather than the rows and a whole per-vertex label table.
    i = wp.int32(wp.tid())
    tail = edges[i, 0]
    out_table[i, 0] = tail
    out_table[i, 1] = edges[i, 1]
    out_table[i, 2] = vertex_labels[tail]


# Lanes per rim row of ``join_round``.
CLOSEST_PAIR_BLOCK = 64

# ``join_round``'s state word, one ``int32`` slot each: which half of ``rows`` holds the current
# rim table, its row count, whether a round has found no admissible pair, the patch entries written
# so far, and the rounds' block ticket counter (zero between launches).
#
# **Recording a group of rounds as a CUDA graph and replaying it is measured and declined.** Every
# round is the same launch, so with a device-side join cap the chain is repeatable, but a round is
# device-bound rather than launch-bound and the recording is paid on every call: groups of 8
# replayed from 16 rounds measured 0.85-0.88x at 64 open shells and 0.95-0.99x at 256.
JOIN_PARITY = 0
JOIN_COUNT = 1
JOIN_DONE = 2
JOIN_PATCH = 3
JOIN_TICKET = 4
JOIN_STATE_SIZE = 5

# A bridge patch's directed edges (at most two triangles) and the facts derived from each.
vec6i = wp.types.vector(length=6, dtype=wp.int32)
vec6l = wp.types.vector(length=6, dtype=wp.int64)

# ``vec6l`` entry of an edge that does not open a rim row: above every real key.
JOIN_NO_KEY = wp.int64(INT64_MAX)


@wp.func
def rim_edge_key(u: wp.int32, v: wp.int32, radix: wp.int64) -> wp.int64:
    # The undirected key ``holes._JoinRim`` orders its rim rows by: ``(min, max)`` with the larger
    # index as the high digit: ``array.pack_edge_key``'s value for these non-negative indices.
    return wp.int64(kernel_array.pack_edge_key(u, v, wp.uint64(radix)))


@wp.func
def rim_row_key(
    rows: wp.array3d[wp.int32], half: wp.int32, r: wp.int32, radix: wp.int64
) -> wp.int64:
    return rim_edge_key(rows[half, r, 0], rows[half, r, 1], radix)


@wp.func
def rim_row_lower_bound(
    rows: wp.array3d[wp.int32], half: wp.int32, n: wp.int32, key: wp.int64, radix: wp.int64
) -> wp.int32:
    # First row of the key-sorted table half ``half`` (``n`` rows) whose key is not below ``key``.
    low = wp.int32(0)
    high = n
    while low < high:
        mid = (low + high) // 2
        if rim_row_key(rows, half, mid, radix) < key:
            low = mid + 1
        else:
            high = mid
    return low


@wp.func
def distinct_corners(t: wp.vec3i) -> wp.bool:
    return t[0] != t[1] and t[1] != t[2] and t[0] != t[2]


@wp.func
def bridge_patch(
    a0: wp.int32, a1: wp.int32, b0: wp.int32, b1: wp.int32
) -> tuple[wp.vec3i, wp.vec3i, wp.int32]:
    # The device form of ``holes._bridge_triangles`` (whose comments give the reasoning): the
    # quadrilateral ``(a1, a0, b1, b0)`` split along the ``a0``-``b0`` diagonal, the one or two
    # triangles it leaves in the same order, and their count. The two must agree triangle for
    # triangle: ``bridge_edges`` builds its patch on the host and ``join_round`` here.
    if a0 == b0:
        return wp.vec3i(a1, a0, b1), wp.vec3i(), 1
    if a1 == b1:
        return wp.vec3i(a1, a0, b0), wp.vec3i(), 1
    first = wp.vec3i(a1, a0, b0)
    second = wp.vec3i(a0, b1, b0)
    if distinct_corners(first):
        if distinct_corners(second):
            return first, second, 2
        return first, wp.vec3i(), 1
    if distinct_corners(second):
        return second, wp.vec3i(), 1
    return first, second, 0


@wp.func
def join_patch_edits(
    rows: wp.array3d[wp.int32],
    half: wp.int32,
    n: wp.int32,
    radix: wp.int64,
    us: vec6i,
    vs: vec6i,
    n_edges: wp.int32,
) -> tuple[vec6i, vec6l]:
    # What a patch's directed edges ``(us[e], vs[e])``, ``e < n_edges``, do to the rim table: the
    # distinct rows they close (an edge whose key is a row's; ``-1`` elsewhere and for a repeat),
    # and the keys of the edges that open a row (``JOIN_NO_KEY`` elsewhere). An opening edge is the
    # last occurrence of a key no row has, occurring an odd number of times, so the patch's own
    # diagonal (twice) opens nothing -- the parity ``_JoinRim``'s dictionary of added keys kept.
    closed = vec6i(-1, -1, -1, -1, -1, -1)
    opened = vec6l(JOIN_NO_KEY, JOIN_NO_KEY, JOIN_NO_KEY, JOIN_NO_KEY, JOIN_NO_KEY, JOIN_NO_KEY)
    keys = vec6l()
    found = vec6i()
    for e in range(6):
        if e < n_edges:
            key = rim_edge_key(us[e], vs[e], radix)
            keys[e] = key
            slot = rim_row_lower_bound(rows, half, n, key, radix)
            if slot < n:
                if rim_row_key(rows, half, slot, radix) == key:
                    found[e] = 1
                    repeat = wp.int32(0)
                    for f in range(6):
                        if f < e and closed[f] == slot:
                            repeat = 1
                    if repeat == 0:
                        closed[e] = slot
    for e in range(6):
        if e < n_edges and found[e] == 0:
            earlier = wp.int32(0)
            later = wp.int32(0)
            for f in range(6):
                if f < n_edges and found[f] == 0 and keys[f] == keys[e]:
                    if f < e:
                        earlier += 1
                    if f > e:
                        later += 1
            if later == 0 and earlier % 2 == 0:
                opened[e] = keys[e]
    return closed, opened


@wp.func
def slots_below(slots: vec6i, r: wp.int32) -> wp.int32:
    # How many of the (distinct, ``-1``-padded) ``slots`` are below ``r``.
    count = wp.int32(0)
    for e in range(6):
        if slots[e] >= 0 and slots[e] < r:
            count += 1
    return count


@wp.func
def keys_below(keys: vec6l, key: wp.int64) -> wp.int32:
    # How many of ``keys`` are below ``key``; ``JOIN_NO_KEY`` padding never is.
    count = wp.int32(0)
    for e in range(6):
        if keys[e] < key:
            count += 1
    return count


@wp.func
def holds_value(values: vec6i, value: wp.int32) -> wp.bool:
    found = False
    for e in range(6):
        if values[e] == value:
            found = True
    return found


@wp.func
def join_row_nearest(
    vertices: wp.array[wp.vec3],
    rows: wp.array3d[wp.int32],
    half: wp.int32,
    n: wp.int32,
    i: wp.int32,
    lane: wp.int32,
    max_distance_sq: wp.float32,
    partner: wp.array[wp.int32],
    best: wp.array[wp.int64],
):
    # Row ``i``'s nearest cross-component row, by the block's lanes (``partner[i]``), and its key
    # offered to the round's best. Block-collective: every lane of the block calls it.
    label = rows[half, i, 2]
    position = vertices[rows[half, i, 0]]
    best_sq = FLOAT32_INF_CONSTANT
    best_row = wp.int32(-1)
    for j in range(lane, n, wp.block_dim()):
        if rows[half, j, 2] == label:
            continue
        update_argmin(best_sq, best_row, wp.length_sq(vertices[rows[half, j, 0]] - position), j)
    best_sq, best_row = block_argmin(best_sq, best_row)
    if lane == 0:
        partner[i] = best_row
        if best_row >= 0 and best_sq <= max_distance_sq:
            wp.atomic_min(best, 0, pack_nearest_key(wp.sqrt(best_sq), i))


@wp.func
def join_bridge(
    rows: wp.array3d[wp.int32],
    component: wp.array[wp.int32],
    vertex_label: wp.array[wp.int32],
    radix: wp.int64,
    seed: wp.int64,
    half: wp.int32,
    n: wp.int32,
    lane: wp.int32,
    state: wp.array[wp.int32],
    best: wp.array[wp.int64],
    partner: wp.array[wp.int32],
    out_patch: wp.array[wp.int32],
):
    # The round's bridge once every row has offered its key, by one block (every lane calls it):
    # the patch, the edited table in the other half and the merged components, or ``JOIN_DONE``
    # when no pair was admissible.
    key = best[0]
    if key == seed:
        if lane == 0:
            state[JOIN_DONE] = 1
            state[JOIN_TICKET] = 0
        return
    slot_a = wp.int32(wp.uint32(wp.uint64(key) & wp.uint64(4294967295)))
    slot_b = partner[slot_a]
    first, second, n_triangles = bridge_patch(
        rows[half, slot_a, 0], rows[half, slot_a, 1], rows[half, slot_b, 0], rows[half, slot_b, 1]
    )
    us = vec6i()
    vs = vec6i()
    for k in range(3):
        us[k] = first[k]
        vs[k] = first[_wrap(k + 1, 3)]
        us[k + 3] = second[k]
        vs[k + 3] = second[_wrap(k + 1, 3)]
    n_edges = 3 * n_triangles
    closed, opened = join_patch_edits(rows, half, n, radix, us, vs, n_edges)

    n_labels = component.shape[0]
    merged = vec6i(-1, -1, -1, -1, -1, -1)
    merged_min = INT32_MAX_CONSTANT
    for e in range(6):
        if e < n_edges:
            label_e = vertex_label[us[e]]
            c = component[wp.where(label_e < 0, n_labels - 1, label_e)]
            merged[e] = c
            merged_min = wp.min(merged_min, c)
    # Every lane has read the components it merges before any is rewritten.
    block_barrier()

    other = 1 - half
    for r in range(lane, n, wp.block_dim()):
        if holds_value(closed, r):
            continue
        target = r - slots_below(closed, r) + keys_below(opened, rim_row_key(rows, half, r, radix))
        c = rows[half, r, 2]
        rows[other, target, 0] = rows[half, r, 0]
        rows[other, target, 1] = rows[half, r, 1]
        rows[other, target, 2] = wp.where(holds_value(merged, c), merged_min, c)
    for k in range(lane, n_labels, wp.block_dim()):
        if holds_value(merged, component[k]):
            component[k] = merged_min
    if lane == 0:
        n_opened = wp.int32(0)
        for e in range(6):
            if opened[e] != JOIN_NO_KEY:
                below = rim_row_lower_bound(rows, half, n, opened[e], radix)
                target = below - slots_below(closed, below) + keys_below(opened, opened[e])
                rows[other, target, 0] = us[e]
                rows[other, target, 1] = vs[e]
                rows[other, target, 2] = merged_min
                n_opened += 1
        base = state[JOIN_PATCH]
        for k in range(3):
            if n_triangles > 0:
                out_patch[base + k] = first[k]
            if n_triangles > 1:
                out_patch[base + 3 + k] = second[k]
        state[JOIN_PATCH] = base + 3 * n_triangles
        state[JOIN_COUNT] = n - slots_below(closed, n) + n_opened
        state[JOIN_PARITY] = other
        state[JOIN_TICKET] = 0
        best[0] = seed


@wp.kernel(enable_backward=False)
def join_round(
    vertices: wp.array[wp.vec3],
    rows: wp.array3d[wp.int32],
    component: wp.array[wp.int32],
    vertex_label: wp.array[wp.int32],
    max_distance_sq: wp.float32,
    radix: wp.int64,
    seed: wp.int64,
    state: wp.array[wp.int32],
    best: wp.array[wp.int64],
    partner: wp.array[wp.int32],
    out_patch: wp.array[wp.int32],
) -> None:
    # One round of ``join_closest_components``: pick the closest cross-component pair of rim rows
    # and bridge it, the whole round in one launch with nothing read back.
    #
    # The rim table lives on the device as ``rows[half, r] = (tail, head, component)``, sorted by
    # ``rim_edge_key`` -- the order ``holes._JoinRim`` sorts the rim into, whose row index is
    # the pairing's tie-break -- with ``state[JOIN_PARITY]`` naming the current half and
    # ``state[JOIN_COUNT]`` its rows. ``component`` maps each original rim label to its current
    # component and ``vertex_label`` each rim vertex to its original label (``-1`` off the rim, read
    # as the last label, the host's negative index). A component is a name only equality reads.
    #
    # The pairing: the globally closest pair of row tails carrying **different** components,
    # reduced into one ``int64`` by ``pack_nearest_key`` -- "smallest distance, lowest row on a
    # tie", so the answer is deterministic whatever the thread order. Block ``i`` finds row ``i``'s
    # nearest cross-component partner (``partner[i]``), so the winning pair is the key's low half
    # plus one lookup. Lanes stride the rows by ``wp.block_dim()`` with the serial walk's
    # strict-``<`` ``update_argmin`` and ``block_argmin`` keeps the lowest across lanes: the serial
    # walk's answer exactly, on the one CPU lane too. The scan is exhaustive, ``O(B^2)`` for ``B``
    # rim rows: they are split across the components that exist, and an accelerated query would
    # need a structure per round and a label predicate inside it, which nothing has measured a
    # need for. One block per row because one thread per row walking every row was a short grid of
    # long dependent chains.
    #
    # The bridge, by the block drawing the last ticket (the ``reduce.store_block_*`` pattern): the
    # patch (``bridge_patch``) is appended to ``out_patch``; its edges that are rows close and the
    # others open, wound as the patch winds them (``join_patch_edits``); every component a patch
    # corner lies in merges into the smallest. The edited table is written, still key-sorted, into
    # the other half: a kept row moves down past the closed rows below it and up past the opened
    # keys below its own. A round with no admissible pair sets ``JOIN_DONE``, and every later
    # launch returns at once.
    i, lane = wp.tid()
    if state[JOIN_DONE] != 0:
        return
    half = state[JOIN_PARITY]
    n = state[JOIN_COUNT]
    if i < n:
        join_row_nearest(vertices, rows, half, n, i, lane, max_distance_sq, partner, best)
    last = wp.int32(0)
    if lane == 0:
        last = last_ticket(take_ticket(state, JOIN_TICKET, wp.int32(0)), rows.shape[1])
    if block_max(last) == 0:
        return
    thread_fence()
    join_bridge(
        rows, component, vertex_label, radix, seed, half, n, lane, state, best, partner, out_patch
    )


@wp.kernel(enable_backward=False)
def join_rounds(
    vertices: wp.array[wp.vec3],
    rows: wp.array3d[wp.int32],
    component: wp.array[wp.int32],
    vertex_label: wp.array[wp.int32],
    max_distance_sq: wp.float32,
    radix: wp.int64,
    seed: wp.int64,
    rounds: wp.int32,
    state: wp.array[wp.int32],
    best: wp.array[wp.int64],
    partner: wp.array[wp.int32],
    out_patch: wp.array[wp.int32],
) -> None:
    # Up to ``rounds`` rounds of ``join_round`` by one block (``dim=1``): the rows' offers one row
    # after another, then the bridge, until a round finds no admissible pair. The CPU engine: the
    # CPU device runs a launch's blocks in turn, so a launch a round bought it no parallelism. Not
    # for CUDA, where a round's rows are a block each.
    # Rows offer through the same ``atomic_min`` of ``pack_nearest_key``, an order-free minimum, so
    # every round's pair and edit are ``join_round``'s.
    _block, lane = wp.tid()
    for _round in range(rounds):
        if state[JOIN_DONE] != 0:
            return
        half = state[JOIN_PARITY]
        n = state[JOIN_COUNT]
        for i in range(n):
            join_row_nearest(vertices, rows, half, n, i, lane, max_distance_sq, partner, best)
        # Lane 0's offers, then its edits and the state it advances, are read by every lane after
        # each barrier; with one lane (the CPU device) both are free.
        block_barrier()
        join_bridge(
            rows,
            component,
            vertex_label,
            radix,
            seed,
            half,
            n,
            lane,
            state,
            best,
            partner,
            out_patch,
        )
        block_barrier()


# ---------------------------------------------------------------------------------------------
# The serial longest-edge refinement of ``method="meshlib"``, natively, in one thread
# ---------------------------------------------------------------------------------------------
# ``ordito._serial_mesh.subdivide`` operation for operation: a half-edge structure whose undirected
# edge ``k`` is the half-edges ``2 k`` and ``2 k + 1``, records allocated and relinked in the same
# order, a max-heap of ``(length^2, edge)`` keys (a total order, so any heap pops alike), and
# every rounding step in ``float32`` (``float64`` for the flip quadrangle) in the same operation
# order. Its kernel builds unfused, so no multiply-add contracts what the host form rounds twice.


@wp.struct
class SerialMesh:
    """The half-edge arrays, positions, region flags, split queue and split log of a refinement."""

    # The edge records, ``topo.count`` the same buffer as ``counts`` (its slot 0 the half-edges).
    topo: HalfEdges
    region: wp.array[wp.int32]
    points: wp.array[wp.vec3]
    # counts[0..3]: half-edges, vertices, faces, queued keys; counts[4]: splits done;
    # counts[5]: 1 once the queue overflowed its capacity.
    counts: wp.array[wp.int32]
    heap_len: wp.array[wp.float32]
    heap_edge: wp.array[wp.int32]
    # Per split: the split edge's two ends, the new vertex, the new faces (or -1) and their parents.
    log: wp.array2d[wp.int32]


@wp.func
def serial_add_face(m: SerialMesh) -> wp.int32:
    f = m.counts[2]
    m.topo.edge_per_face[f] = -1
    m.region[f] = 0
    m.counts[2] = f + 1
    return f


@wp.func
def serial_flip_edge(m: SerialMesh, e: wp.int32):
    lf = m.topo.left[e]
    rf = m.topo.left[e ^ 1]
    set_left_ring(m.topo, e, -1)
    set_left_ring(m.topo, e ^ 1, -1)
    a = m.topo.next[e ^ 1] ^ 1
    b = m.topo.next[e] ^ 1
    splice(m.topo, m.topo.prev[e], e)
    splice(m.topo, m.topo.prev[e ^ 1], e ^ 1)
    splice(m.topo, a, e)
    splice(m.topo, b, e ^ 1)
    set_left_ring(m.topo, e, lf)
    set_left_ring(m.topo, e ^ 1, rf)
    if lf >= 0:
        m.topo.edge_per_face[lf] = e
    if rf >= 0:
        m.topo.edge_per_face[rf] = e ^ 1


@wp.func
def serial_split_edge(m: SerialMesh, e: wp.int32, split: wp.int32):
    """Split ``e`` as ``Topology.split_edge`` does, logging the split as row ``split``."""
    lf = m.topo.left[e]
    if lf >= 0:
        set_left_ring(m.topo, e, -1)
    rf = m.topo.left[e ^ 1]
    if rf >= 0:
        set_left_ring(m.topo, e ^ 1, -1)
    m.log[split, 0] = m.topo.org[e]
    m.log[split, 1] = m.topo.org[e ^ 1]
    m.log[split, 3] = -1
    m.log[split, 4] = lf
    m.log[split, 5] = -1
    m.log[split, 6] = rf
    e_prev = m.topo.prev[e]
    e_next = m.topo.next[e]
    v0 = wp.int32(-1)
    if e_prev != e:
        splice(m.topo, e_prev, e)
    else:
        v0 = m.topo.org[e]
        set_org(m.topo, e, -1)
    e0 = make_edge(m.topo)
    splice(m.topo, e, e0 ^ 1)
    if e_prev != e:
        splice(m.topo, e_prev, e0)
    else:
        set_org(m.topo, e0, v0)
    if lf >= 0 and e_next != e:
        el = make_edge(m.topo)
        splice(m.topo, e, el)
        splice(m.topo, e_next ^ 1, el ^ 1)
        face = serial_add_face(m)
        set_left(m.topo, el, face)
        m.region[face] = m.region[lf]
        m.log[split, 3] = face
    if rf >= 0 and e_prev != e:
        er = make_edge(m.topo)
        splice(m.topo, e0 ^ 1, er)
        splice(m.topo, m.topo.prev[e_prev ^ 1], er ^ 1)
        face = serial_add_face(m)
        set_left(m.topo, er ^ 1, face)
        m.region[face] = m.region[rf]
        m.log[split, 5] = face
    set_left_ring(m.topo, e, lf)
    set_left_ring(m.topo, e ^ 1, rf)
    if lf >= 0:
        m.topo.edge_per_face[lf] = e
    if rf >= 0:
        m.topo.edge_per_face[rf] = e ^ 1
    vert = m.counts[1]
    m.topo.edge_per_vertex[vert] = -1
    m.counts[1] = vert + 1
    set_org(m.topo, e, vert)
    m.log[split, 2] = vert


@wp.func
def serial_in_region(m: SerialMesh, e: wp.int32) -> wp.bool:
    f = m.topo.left[e]
    return f >= 0 and m.region[f] != 0


@wp.func
def serial_len_sq(m: SerialMesh, ue: wp.int32) -> wp.float32:
    d = m.points[m.topo.org[2 * ue]] - m.points[m.topo.org[2 * ue + 1]]
    return d[0] * d[0] + d[1] * d[1] + d[2] * d[2]


@wp.func
def serial_heap_less(m: SerialMesh, i: wp.int32, j: wp.int32) -> wp.bool:
    """Report whether queue slot ``i`` ranks below slot ``j``: shorter, then the lower edge."""
    if m.heap_len[i] != m.heap_len[j]:
        return m.heap_len[i] < m.heap_len[j]
    return m.heap_edge[i] < m.heap_edge[j]


@wp.func
def serial_heap_swap(m: SerialMesh, i: wp.int32, j: wp.int32):
    t = m.heap_len[i]
    m.heap_len[i] = m.heap_len[j]
    m.heap_len[j] = t
    u = m.heap_edge[i]
    m.heap_edge[i] = m.heap_edge[j]
    m.heap_edge[j] = u


@wp.func
def serial_heap_push(m: SerialMesh, length: wp.float32, ue: wp.int32):
    n = m.counts[3]
    if n >= m.heap_len.shape[0]:
        m.counts[5] = 1
        return
    m.heap_len[n] = length
    m.heap_edge[n] = ue
    m.counts[3] = n + 1
    i = n
    while i > 0:
        parent = (i - 1) // 2
        if serial_heap_less(m, parent, i):
            serial_heap_swap(m, parent, i)
            i = parent
        else:
            break


@wp.func
def serial_heap_pop(m: SerialMesh):
    n = m.counts[3] - 1
    serial_heap_swap(m, 0, n)
    m.counts[3] = n
    i = wp.int32(0)
    while True:
        left = 2 * i + 1
        if left >= n:
            break
        child = left
        if left + 1 < n and serial_heap_less(m, left, left + 1):
            child = left + 1
        if serial_heap_less(m, i, child):
            serial_heap_swap(m, i, child)
            i = child
        else:
            break


@wp.func
def serial_queue_edge(m: SerialMesh, ue: wp.int32, max_sq: wp.float32):
    """Queue undirected edge ``ue`` if it is inner to or bounds the region and not too short."""
    e = 2 * ue
    if serial_in_region(m, e) or serial_in_region(m, e ^ 1):
        length = serial_len_sq(m, ue)
        if not (length < max_sq):
            serial_heap_push(m, length, ue)


# The largest finite ``float32`` and ``float64``: ``serial_aspect_ratio``'s degenerate value at
# each precision, as the host form returns its dtype's ``finfo.max``.
_SERIAL_FLT_MAX = 3.4028234663852886e38
_SERIAL_DBL_MAX = 1.7976931348623157e308


@wp.func
def serial_aspect_ratio(a: Any, b: Any, c: Any, degenerate: wp.Float) -> wp.Float:
    """
    Circumradius over twice the inradius at the corners' precision, the host form's order.

    ``degenerate`` (the dtype's largest finite value) is returned for a triangle of no area.
    """
    bc = wp.sqrt(ordered_length_sq(c - b))
    ca = wp.sqrt(ordered_length_sq(a - c))
    ab = wp.sqrt(ordered_length_sq(b - a))
    half = (bc + ca + ab) / type(bc)(2.0)
    den = type(bc)(8.0) * (half - bc) * (half - ca) * (half - ab)
    if den <= type(bc)(0.0):
        return degenerate
    return bc * ca * ab / den


@wp.func
def serial_unfold(b: wp.vec3, c: wp.vec3, d: wp.vec2) -> wp.vec2:
    dot_bc = ordered_dot(b, c)
    x = wp.cross(b, c)
    crs_bc = wp.sqrt(ordered_dot(x, x))
    dd = d[0] * d[0] + d[1] * d[1]
    if dd <= wp.float32(0.0):
        return wp.vec2(wp.float32(0.0), wp.float32(0.0))
    inv = wp.float32(1.0) / dd
    return wp.vec2((dot_bc * d[0] + crs_bc * (-d[1])) * inv, (dot_bc * d[1] + crs_bc * d[0]) * inv)


@wp.func
def serial_unfold_convex(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.bool:
    vb = b - a
    vc = c - a
    vd = d - a
    ub = wp.vec2(wp.sqrt(ordered_dot(vb, vb)), wp.float32(0.0))
    uc = serial_unfold(vb, vc, ub)
    ud = serial_unfold(vc, vd, uc)
    c1 = ud[0] * ub[1] - ud[1] * ub[0]
    p = wp.vec2(ub[0] - uc[0], ub[1] - uc[1])
    q = wp.vec2(ud[0] - uc[0], ud[1] - uc[1])
    c2 = p[0] * q[1] - p[1] * q[0]
    x = wp.float32(0.0)
    if c1 == wp.float32(0.0) and c2 == wp.float32(0.0):
        bb = uc[0] * uc[0] + uc[1] * uc[1]
        if bb != wp.float32(0.0):
            x = (ub[0] * uc[0] + ub[1] * uc[1] + (ud[0] * uc[0] + ud[1] * uc[1])) / (
                wp.float32(2.0) * bb
            )
    else:
        cc = c1 + c2
        if cc != wp.float32(0.0):
            x = c1 / cc
    x = wp.min(wp.max(x, wp.float32(0.0)), wp.float32(1.0))
    return x > wp.float32(0.0) and x < wp.float32(1.0)


@wp.func
def serial_segments_dist_sq(a0: wp.vec3, a1: wp.vec3, b0: wp.vec3, b1: wp.vec3) -> wp.float32:
    """Squared distance between the closest points of segments ``a0 a1`` and ``b0 b1``."""
    adir = a1 - a0
    bdir = b1 - b0
    aa = ordered_dot(adir, adir)
    bb = ordered_dot(bdir, bdir)
    ab = ordered_dot(adir, bdir)
    denom = aa * bb - ab * ab
    d = b0 - a0
    ad = ordered_dot(adir, d)
    bd = ordered_dot(bdir, d)
    t = (ad * bb - bd * ab) / denom
    if t < wp.float32(0.0) or wp.isnan(t):
        t = wp.float32(0.0)
    elif t > wp.float32(1.0):
        t = wp.float32(1.0)
    u = (t * ab - bd) / bb
    pa = a0
    pb = b0
    if u <= wp.float32(0.0) or wp.isnan(u):
        pb = b0
        t = ad / aa
        if t <= wp.float32(0.0) or wp.isnan(t):
            pa = a0
        elif t >= wp.float32(1.0):
            pa = a0 + adir
        else:
            pa = a0 + adir * t
    elif u >= wp.float32(1.0):
        pb = b0 + bdir
        t = (ab + ad) / aa
        if t <= wp.float32(0.0) or wp.isnan(t):
            pa = a0
        elif t >= wp.float32(1.0):
            pa = a0 + adir
        else:
            pa = a0 + adir * t
    else:
        pb = b0 + bdir * u
        if t <= wp.float32(0.0) or wp.isnan(t):
            pa = a0
        elif t >= wp.float32(1.0):
            pa = a0 + adir
        else:
            pa = a0 + adir * t
    r = pa - pb
    return ordered_dot(r, r)


@wp.func
def serial_normalized(v: Any):
    # ``v`` times the reciprocal of its length, zero when the length is not positive: the host
    # form's ``_normalized``, at the vector's precision.
    length = wp.sqrt(ordered_length_sq(v))
    if length > type(length)(0.0):
        inv = type(length)(1.0) / length
        return type(v)(v[0] * inv, v[1] * inv, v[2] * inv)
    return type(v)()


@wp.func
def serial_normal_d(p: wp.vec3d, q: wp.vec3d, r: wp.vec3d) -> wp.vec3d:
    return serial_normalized(wp.cross(q - p, r - p))


@wp.func
def serial_dihedral_d(left: wp.vec3d, right: wp.vec3d, edge: wp.vec3d) -> wp.float64:
    direction = serial_normalized(edge)
    return wp.atan2(ordered_dot(direction, wp.cross(left, right)), ordered_dot(left, right))


@wp.func
def serial_circum_sq(a: Any, b: Any, c: Any) -> wp.Float:
    # The squared circumdiameter at the corners' precision, in the host form's order: a repeated
    # corner reads the other side's squared length, collinear distinct corners infinity.
    ba = b - a
    ab_sq = ordered_length_sq(ba)
    ca_sq = ordered_length_sq(a - c)
    bc_sq = ordered_length_sq(c - b)
    zero = type(ab_sq)(0.0)
    if ab_sq <= zero:
        return ca_sq
    if ca_sq <= zero:
        return bc_sq
    if bc_sq <= zero:
        return ab_sq
    f_sq = ordered_length_sq(wp.cross(ba, c - a))
    if f_sq <= zero:
        return type(ab_sq)(wp.inf)
    return ab_sq * ca_sq * bc_sq / f_sq


@wp.func
def serial_min_circle_sq_d(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d) -> wp.float64:
    ba = b - a
    ac = a - c
    cb = c - b
    ab_sq = ordered_dot(ba, ba)
    ca_sq = ordered_dot(ac, ac)
    bc_sq = ordered_dot(cb, cb)
    if ca_sq >= bc_sq + ab_sq:
        return ca_sq
    if bc_sq >= ab_sq + ca_sq:
        return bc_sq
    if ab_sq >= ca_sq + bc_sq:
        return ab_sq
    f = wp.cross(ba, c - a)
    return ab_sq * ca_sq * bc_sq / ordered_dot(f, f)


@wp.func
def serial_delaunay_quad(
    a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, max_angle: wp.float64
) -> wp.bool:
    """Report whether diagonal ``a c`` of quadrangle ``a b c d`` should stay (no flip)."""
    n_abc = serial_normal_d(a, b, c)
    n_acd = serial_normal_d(a, c, d)
    old_pocket = ordered_dot(n_abc, n_acd) < wp.float64(-0.9)
    n_abd = serial_normal_d(a, b, d)
    n_dbc = serial_normal_d(d, b, c)
    new_pocket = ordered_dot(n_abd, n_dbc) < wp.float64(-0.9)
    if old_pocket != new_pocket:
        return new_pocket
    eps = wp.float64(1e-7)
    if old_pocket:
        m_ac = wp.max(serial_min_circle_sq_d(a, c, d), serial_min_circle_sq_d(c, a, b))
        m_bd = wp.max(serial_min_circle_sq_d(b, d, a), serial_min_circle_sq_d(d, b, c))
        return m_ac <= m_bd + eps * (m_ac + m_bd)
    no_limit = wp.float64(wp.float32(2.0) * wp.float32(3.1415927410125732))
    if max_angle < no_limit:
        old_angle = serial_dihedral_d(n_abd, n_dbc, d - b)
        new_angle = serial_dihedral_d(n_abc, n_acd, a - c)
        if wp.abs(old_angle - new_angle) > max_angle:
            return True
    m_ac = wp.max(serial_circum_sq(a, c, d), serial_circum_sq(c, a, b))
    m_bd = wp.max(serial_circum_sq(b, d, a), serial_circum_sq(d, b, c))
    if not wp.isfinite(m_ac):
        if not wp.isfinite(m_bd):
            ac = a - c
            bd = b - d
            return ordered_dot(ac, ac) <= ordered_dot(bd, bd)
        return m_ac <= m_bd
    return m_ac <= m_bd + eps * (m_ac + m_bd)


@wp.func
def serial_keeps(m: SerialMesh, edge: wp.int32, max_angle: wp.float32) -> wp.bool:
    """Report whether ``edge`` should stay rather than flip (``_serial_mesh._keeps_delaunay``)."""
    if not (serial_in_region(m, edge) and serial_in_region(m, edge ^ 1)):
        return True
    a = m.topo.org[edge]
    c = m.topo.org[edge ^ 1]
    d = m.topo.org[m.topo.prev[edge ^ 1] ^ 1]
    b = m.topo.org[m.topo.prev[edge] ^ 1]
    if b == d:
        return True
    multiple = wp.bool(False)
    i = m.topo.next[edge]
    while i != edge:
        if m.topo.org[i ^ 1] == c:
            multiple = True
            break
        i = m.topo.next[i]
    will_be_multiple = find_edge(m.topo, b, d) >= 0
    if multiple and not will_be_multiple:
        return False
    if (not multiple) and will_be_multiple:
        return True
    ap = m.points[a]
    bp = m.points[b]
    cp = m.points[c]
    dp = m.points[d]
    if serial_segments_dist_sq(ap, cp, bp, dp) > wp.float32(1.0):
        return True
    if not serial_unfold_convex(ap, bp, cp, dp):
        return True
    angle = max_angle
    no_limit = wp.float32(2.0) * wp.float32(3.1415927410125732)
    if angle < no_limit:
        ratio = wp.max(
            serial_aspect_ratio(ap, cp, dp, wp.float32(_SERIAL_FLT_MAX)),
            serial_aspect_ratio(cp, ap, bp, wp.float32(_SERIAL_FLT_MAX)),
        )
        if ratio > wp.float32(1000.0):
            angle = no_limit
    return serial_delaunay_quad(
        wp.vec3d(ap), wp.vec3d(bp), wp.vec3d(cp), wp.vec3d(dp), wp.float64(angle)
    )


# The rim smoothing of ``smooth_region_boundary(method="meshlib")``: its band flips in one thread
# (``_serial_mesh.smooth_region_rim``'s order), and each pass's slide onto the field's zero set, a
# thread a band vertex (a slide reads only the positions before the pass).


@wp.func
def rim_flip_wanted(mesh: SerialMesh, free: wp.array[wp.int32], e: wp.int32) -> wp.bool:
    """Report whether the band flips ``e``: same side both faces, between band vertices, convex."""
    if mesh.region[mesh.topo.left[e]] != mesh.region[mesh.topo.left[e ^ 1]]:
        return False
    c = mesh.topo.org[e ^ 1]
    if free[c] == 0:
        return False
    b = mesh.topo.org[mesh.topo.prev[e] ^ 1]
    d = mesh.topo.org[mesh.topo.next[e] ^ 1]
    if free[b] != 0 and free[c] != 0:
        return False
    if find_edge(mesh.topo, d, b) >= 0:
        return False
    v = mesh.topo.org[e]
    return serial_unfold_convex(mesh.points[v], mesh.points[b], mesh.points[c], mesh.points[d])


@wp.kernel(enable_backward=False, module="unique")
def serial_pin_free_components(
    topo: HalfEdges, free: wp.array[wp.int32], queue: wp.array[wp.int32]
) -> None:
    """
    Unmark every connected component of ``free`` vertices that has no other vertex beside it.

    ``queue`` is scratch, an entry a free vertex. A component is walked from its lowest vertex; its
    marks read 2 once walked and 1 again at the end.
    """
    for start in range(free.shape[0]):
        if free[start] != 1:
            continue
        free[start] = 2
        queue[0] = start
        head = wp.int32(0)
        tail = wp.int32(1)
        pinned = wp.bool(False)
        while head < tail:
            e0 = topo.edge_per_vertex[queue[head]]
            head += 1
            e = e0
            while True:
                d = topo.org[e ^ 1]
                if free[d] == 0:
                    pinned = True
                elif free[d] == 1:
                    free[d] = 2
                    queue[tail] = d
                    tail += 1
                e = topo.next[e]
                if e == e0:
                    break
        if not pinned:
            for k in range(tail):
                free[queue[k]] = 0
    for v in range(free.shape[0]):
        free[v] = wp.min(free[v], 1)


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def serial_rim_flips(
    mesh: SerialMesh, free: wp.array[wp.int32], free_list: wp.array[wp.int32]
) -> None:
    """Flip each band vertex's outgoing edges in turn, as the rim smoothing does."""
    for k in range(free_list.shape[0]):
        v = free_list[k]
        e0 = mesh.topo.edge_per_vertex[v]
        e = e0
        while True:
            if (
                mesh.topo.left[e] >= 0
                and mesh.topo.left[e ^ 1] >= 0
                and rim_flip_wanted(mesh, free, e)
            ):
                e0 = mesh.topo.next[e]
                serial_flip_edge(mesh, e)
                e = e0
            else:
                e = mesh.topo.next[e]
                if e == e0:
                    break


@wp.func
def rim_closest_on_segment(pt: wp.vec3, a: wp.vec3, b: wp.vec3) -> wp.vec3:
    ab = b - a
    dt = ordered_dot(pt - a, ab)
    ab_sq = ordered_dot(ab, ab)
    if dt <= wp.float32(0.0):
        return a
    if dt >= ab_sq:
        return b
    ratio = dt / ab_sq
    return a * (wp.float32(1.0) - ratio) + b * ratio


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def rim_slide(
    mesh: SerialMesh,
    field: wp.array[wp.float32],
    free_list: wp.array[wp.int32],
    out_moved: wp.array[wp.vec3],
) -> None:
    """Find the point of the field's zero set in a band vertex's triangles nearest the vertex."""
    t = wp.int32(wp.tid())
    v = free_list[t]
    pt = mesh.points[v]
    best = pt
    best_d = wp.float32(3.4028234663852886e38) + wp.float32(0.0)
    e0 = mesh.topo.edge_per_vertex[v]
    e = e0
    while True:
        if mesh.topo.left[e] >= 0:
            v0 = v
            v1 = mesh.topo.org[e ^ 1]
            v2 = mesh.topo.org[mesh.topo.next[e] ^ 1]
            for _i in range(3):
                val = field[v0]
                val1 = field[v1]
                val2 = field[v2]
                if val * val1 < wp.float32(0.0):
                    c1 = val / (val - val1)
                    sa = (wp.float32(1.0) - c1) * mesh.points[v0] + c1 * mesh.points[v1]
                    c2 = val / (val - val2)
                    sb = (wp.float32(1.0) - c2) * mesh.points[v0] + c2 * mesh.points[v2]
                    proj = rim_closest_on_segment(pt, sa, sb)
                    r = pt - proj
                    dist = ordered_dot(r, r)
                    if dist < best_d:
                        best = proj
                        best_d = dist
                    rotated = v0
                    v0 = v1
                    v1 = v2
                    v2 = rotated
        e = mesh.topo.next[e]
        if e == e0:
            break
    out_moved[t] = best


@wp.kernel(enable_backward=False, module="unique")
def serial_delete_faces(
    mesh: SerialMesh, faces: wp.array[wp.int32], keep_edges: wp.array[wp.int32]
) -> None:
    """Delete ``faces`` in order as ``Topology.delete_face`` does, ``keep_edges`` left linked."""
    for k in range(faces.shape[0]):
        f = faces[k]
        e = mesh.topo.edge_per_face[f]
        if e >= 0:
            set_left(mesh.topo, e, -1)
            degree = wp.int32(0)
            i = e
            while True:
                degree += 1
                i = mesh.topo.prev[i ^ 1]
                if i == e:
                    break
            for _step in range(degree):
                e1 = e
                e = mesh.topo.prev[e ^ 1]
                if mesh.topo.left[e1 ^ 1] < 0 and keep_edges[e1 >> 1] == 0:
                    for side in range(2):
                        x = e1 ^ side
                        if mesh.topo.prev[x] == x:
                            set_org(mesh.topo, x, -1)
                        else:
                            v = mesh.topo.org[x]
                            if v >= 0 and mesh.topo.edge_per_vertex[v] == x:
                                mesh.topo.edge_per_vertex[v] = mesh.topo.next[x]
                            splice(mesh.topo, mesh.topo.prev[x], x)


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def serial_subdivide(
    mesh: SerialMesh, max_sq: wp.float32, max_splits: wp.int32, max_angle: wp.float32
) -> None:
    """Split the region's longest edges one at a time, flipping around each new vertex."""
    n_undirected = mesh.counts[0] // 2
    for ue in range(n_undirected):
        e = 2 * ue
        lone = mesh.topo.org[e] < 0 and mesh.topo.org[e + 1] < 0 and mesh.topo.next[e] == e
        if not lone:
            serial_queue_edge(mesh, ue, max_sq)
    splits = wp.int32(0)
    while splits < max_splits and mesh.counts[3] > 0 and mesh.counts[5] == 0:
        length = mesh.heap_len[0]
        ue = mesh.heap_edge[0]
        serial_heap_pop(mesh)
        if length != serial_len_sq(mesh, ue):
            continue
        e = 2 * ue
        o = mesh.points[mesh.topo.org[e]]
        d = mesh.points[mesh.topo.org[e + 1]]
        center = wp.float32(0.5) * d + wp.float32(0.5) * o
        serial_split_edge(mesh, e, splits)
        mesh.points[mesh.topo.org[e]] = center
        splits += 1
        # The flip fan around the new vertex.
        e0 = e
        f = e
        while True:
            test = mesh.topo.prev[f ^ 1]
            if (
                mesh.topo.left[test] >= 0
                and mesh.topo.left[test ^ 1] >= 0
                and not serial_keeps(mesh, test, max_angle)
            ):
                serial_flip_edge(mesh, test)
            else:
                f = mesh.topo.next[f]
                if f == e0:
                    break
        ei = e
        while True:
            serial_queue_edge(mesh, ei >> 1, max_sq)
            ei = mesh.topo.next[ei]
            if ei == e:
                break
    mesh.counts[4] = splits


# The interval DP of ``method="meshlib"``'s hole triangulation (``serial_fill_dp_rows``):
# ``ordito._serial_mesh.plan_fill``'s NumPy batch, element for element, for the metrics
# built from ``+ - * /`` and square roots alone (correctly rounded on both devices, unfused here).
SERIAL_METRIC_CIRCUMSCRIBED = 0
SERIAL_METRIC_PLANE = 1
SERIAL_METRIC_PLANE_NORMALIZED = 2
SERIAL_METRIC_MIN_AREA = 3
SERIAL_METRIC_EDGE_LENGTH = 4
SERIAL_METRIC_COMPLEX_FILL = 5
_SERIAL_BAD = 1e10


@wp.func
def serial_fill_triangle(
    points: wp.array[wp.vec3],
    a: wp.int32,
    b: wp.int32,
    c: wp.int32,
    metric: wp.int32,
    normal: wp.vec3d,
    inverse_area: wp.float64,
) -> wp.float64:
    """Evaluate the fill metric's triangle term of ``(a, b, c)`` as ``_serial_mesh`` does."""
    pa = points[a]
    pb = points[b]
    pc = points[c]
    if metric == SERIAL_METRIC_CIRCUMSCRIBED:
        return wp.float64(wp.sqrt(serial_circum_sq(pa, pb, pc)))
    if metric == SERIAL_METRIC_COMPLEX_FILL:
        ratio = wp.float64(serial_aspect_ratio(pa, pb, pc, wp.float32(_SERIAL_FLT_MAX)))
        area = wp.float64(wp.sqrt(ordered_length_sq(wp.cross(pb - pa, pc - pa))))
        if ratio > wp.float64(_SERIAL_BAD):
            return wp.float64(_SERIAL_BAD)
        return ratio + wp.float64(1e2) * area * inverse_area
    ad = wp.vec3d(pa)
    bd = wp.vec3d(pb)
    cd = wp.vec3d(pc)
    face = wp.cross(bd - ad, cd - ad)
    if metric == SERIAL_METRIC_MIN_AREA:
        return wp.sqrt(ordered_dot(face, face))
    diameter = wp.sqrt(serial_circum_sq(ad, bd, cd))
    dot = normal[0] * face[0] + normal[1] * face[1] + normal[2] * face[2]
    if metric == SERIAL_METRIC_PLANE:
        if dot < wp.float64(0.0):
            return wp.float64(_SERIAL_BAD)
        return diameter
    area_sq = ordered_dot(face, face)
    ratio = serial_aspect_ratio(ad, bd, cd, wp.float64(_SERIAL_DBL_MAX))
    if (
        area_sq == wp.float64(0.0)
        or dot < wp.float64(0.0)
        or dot * dot * wp.float64(4.0) < area_sq
        or ratio > wp.float64(_SERIAL_BAD)
    ):
        return wp.float64(_SERIAL_BAD)
    return diameter * ratio


@wp.func
def serial_fill_edge(
    points: wp.array[wp.vec3],
    a: wp.int32,
    b: wp.int32,
    lft: wp.int32,
    rgt: wp.int32,
    metric: wp.int32,
) -> wp.float64:
    """Evaluate the fill metric's term of edge ``a b`` between the triangles at ``lft``, ``rgt``."""
    pa = points[a]
    pb = points[b]
    if metric == SERIAL_METRIC_EDGE_LENGTH:
        return wp.float64(wp.sqrt(ordered_length_sq(pb - pa)))
    ab = pb - pa
    norm_a = wp.cross(points[rgt] - pb, -ab)
    norm_c = wp.cross(points[lft] - pa, ab)
    sa = wp.sqrt(ordered_length_sq(norm_a))
    sc = wp.sqrt(ordered_length_sq(norm_c))
    den = sa * sc
    cos = ordered_dot(norm_a, norm_c) / (sa * sc)
    if den == wp.float32(0.0) or cos <= wp.float32(-1.0):
        return wp.float64(_SERIAL_BAD)
    x = (wp.float32(1.0) - cos) / (wp.float32(1.0) + cos)
    x = x * x
    return wp.float64(x * x)


@wp.func
def serial_apex_vertex(
    apex: wp.int32, vert: wp.array[wp.int32], across: wp.int32, smooth_rim: wp.int32
) -> wp.int32:
    if apex >= 0:
        return vert[apex]
    if smooth_rim != 0:
        return across
    return -1


@wp.struct
class FillDp:
    """The hole DP's fixed inputs and its two tables, ``weight`` zeroed where not written yet."""

    points: wp.array[wp.vec3]
    vert: wp.array[wp.int32]
    across: wp.array[wp.int32]
    linked_offsets: wp.array[wp.int32]
    linked: wp.array[wp.int32]
    max_subdivisions: wp.int32
    metric: wp.int32
    has_triangle: wp.int32
    has_edge: wp.int32
    smooth_rim: wp.int32
    normal: wp.vec3d
    inverse_area: wp.float64
    weight: wp.array2d[wp.float64]
    apex: wp.array2d[wp.int32]
    # ``weight`` of the cells ``(i, i + 2)`` and, behind them, ``(i, i - 2)``: a closing edge's two.
    closing: wp.array2d[wp.float64]


@wp.func
def serial_apex_count(steps: wp.int32, max_subdivisions: wp.int32) -> wp.int32:
    """Count the apexes the cell ``(i, i + steps)`` weighs."""
    inner = steps - 1
    if inner <= max_subdivisions:
        return inner
    half = max_subdivisions // 2
    quarter = max_subdivisions // 4
    return 2 * quarter + wp.where((inner - half) // half < 2, quarter, half)


@wp.func
def serial_apex_offset(steps: wp.int32, max_subdivisions: wp.int32, k: wp.int32) -> wp.int32:
    """
    Return apex ``k`` of the cell ``(i, i + steps)``, as its offset from ``i + 1``.

    Every inner position up to ``max_subdivisions`` of them; past that a quarter as many at each end
    and evenly spaced ones between (``ordito._serial_mesh._apex_offsets``).
    """
    inner = steps - 1
    quarter = max_subdivisions // 4
    if inner <= max_subdivisions or k < quarter:
        return k
    half = max_subdivisions // 2
    between = half
    stride = (inner - half) // half
    if stride < 2:
        stride = 2
        between = quarter
    if k < quarter + between:
        return stride // 2 + quarter - 1 + (k - quarter) * stride
    return inner - 2 * quarter - between + k


@wp.func
def serial_fill_dp_barred(dp: FillDp, i: wp.int32, c: wp.int32, best: wp.float64) -> wp.bool:
    """Report whether the cell ``(i, c)`` has no weight, or an edge joins its two ends already."""
    blocked = wp.bool(not (best < wp.float64(_SERIAL_DBL_MAX)))
    for k in range(dp.linked_offsets[i], dp.linked_offsets[i + 1]):
        if dp.linked[k] == dp.vert[c]:
            blocked = True
    return blocked


@wp.func
def serial_fill_dp_weight(
    dp: FillDp, i: wp.int32, c: wp.int32, v: wp.int32, children: wp.float64
) -> wp.float64:
    """
    Weigh the DP cell ``(i, c)`` with its apex at ``v``; infinite where it has no weight.

    ``children`` is the weights of ``(i, v)`` and ``(v, c)`` added.
    """
    va = dp.vert[i]
    vc = dp.vert[c]
    vv = dp.vert[v]
    w = children
    if dp.has_triangle != 0:
        w = w + serial_fill_triangle(dp.points, va, vv, vc, dp.metric, dp.normal, dp.inverse_area)
    if dp.has_edge != 0:
        left = serial_apex_vertex(dp.apex[i, v], dp.vert, dp.across[i], dp.smooth_rim)
        right = serial_apex_vertex(dp.apex[v, c], dp.vert, dp.across[v], dp.smooth_rim)
        if left >= 0:
            w = w + serial_fill_edge(dp.points, va, vv, left, vc, dp.metric)
        if right >= 0:
            w = w + serial_fill_edge(dp.points, vv, vc, right, va, dp.metric)
    if va == vc or wp.isnan(w):
        w = wp.float64(wp.inf)
    return w


@wp.func
def serial_note_closing(dp: FillDp, i: wp.int32, steps: wp.int32, weight: wp.float64) -> None:
    """Keep the cell ``(i, i + steps)``'s weight where the closing edge reads it."""
    if steps == 2:
        dp.closing[0, i] = weight
    if steps == dp.vert.shape[0] - 2:
        dp.closing[1, i] = weight


@wp.func
def serial_fill_dp_cell(dp: FillDp, i: wp.int32, steps: wp.int32) -> None:
    """Fill the DP cell ``(i, i + steps)``: its lightest apex, the first of a tie."""
    n = dp.vert.shape[0]
    c = (i + steps) % n
    # A fresh variable: initialized straight from a module constant, the accumulator would be the
    # constant's own variable, and the later comparison with that constant would read itself.
    best = wp.float64(_SERIAL_DBL_MAX) + wp.float64(0.0)
    best_v = wp.int32(-1)
    for k in range(serial_apex_count(steps, dp.max_subdivisions)):
        v = (i + 1 + serial_apex_offset(steps, dp.max_subdivisions, k)) % n
        w = serial_fill_dp_weight(dp, i, c, v, dp.weight[i, v] + dp.weight[v, c])
        if w < best:
            best = w
            best_v = v
    if serial_fill_dp_barred(dp, i, c, best):
        best = wp.float64(_SERIAL_DBL_MAX) + wp.float64(0.0)
        best_v = -1
    dp.weight[i, c] = best
    dp.apex[i, c] = best_v
    serial_note_closing(dp, i, steps, best)


# Lanes a DP row takes: a warp, which holds the 20 apexes or fewer a cell weighs
# (``serial_apex_count``, at ``_serial_mesh.plan_fill``'s ``max_subdivisions``).
SERIAL_FILL_DP_LANES = 32


def serial_fill_dp_row_count(n: int) -> int:
    """Blocks ``serial_fill_dp_rows`` runs for a rim of ``n`` positions."""
    return max(2 * n - 4, 0)


_STORE_VOLATILE_DOUBLE_2D = """
*(volatile double*)wp::data_at_byte_offset(values, wp::byte_offset(values, i, j)) = value;
"""

_LOAD_VOLATILE_DOUBLE_2D = """
return *(volatile double*)wp::data_at_byte_offset(values, wp::byte_offset(values, i, j));
"""


@wp.func_native(_STORE_VOLATILE_DOUBLE_2D)
def store_volatile_double_2d(
    values: wp.array2d[wp.float64], i: wp.int32, j: wp.int32, value: wp.float64
): ...


@wp.func_native(_LOAD_VOLATILE_DOUBLE_2D)
def load_volatile_double_2d(
    values: wp.array2d[wp.float64], i: wp.int32, j: wp.int32
) -> wp.float64: ...


@wp.func
def double_is_marked(value: wp.float64) -> wp.bool:
    # Whether the sign bit is set, on a zero too.
    return (wp.cast(value, wp.uint64) >> wp.uint64(63)) != wp.uint64(0)


@wp.func
def mark_double(value: wp.float64) -> wp.float64:
    # ``value``, not negative, with its sign bit set.
    return wp.cast(wp.cast(value, wp.uint64) | (wp.uint64(1) << wp.uint64(63)), wp.float64)


# The two schedules of the cells: CUDA's rows, each a warp whose lanes weigh an apex each, and every
# diagonal in turn in one thread on the CPU, whose launches run their threads in turn anyway.


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def serial_fill_dp_rows(dp: FillDp, ticket: wp.array[wp.int32]) -> None:
    """
    Fill the DP in one launch, a block a row: cells ``(i, i + steps)`` in ascending ``steps``.

    Each cell takes its lightest apex, the first of a tie, a lane an apex.
    """
    # The schedule of ``fill_dp_rows`` (a cell is its own flag, polled where it is read; a row is
    # handed out by ``ticket`` after every row it can wait for) on a rim that closes on itself: a
    # cell ``(i, c)`` may wrap past position 0, so around the rim every row waits on every other
    # and no order of them is safe. Unrolled over two turns none does: row ``i`` below ``2 n - 4``
    # reads only rows above it, and the rows of the second turn, down to the cells the first can
    # reach, write the first's cells with the same values. ``dp.weight`` arrives zeroed and a
    # written cell carries its sign bit; a rim edge weighs zero and is never written. CUDA only.
    #
    # It took the place of a launch a diagonal, whose 509 at a rim of 512 cost the host as much as
    # the device (2026-12-28).
    _row, lane = wp.tid()
    n = dp.vert.shape[0]
    taken = wp.int32(0)
    if lane == 0:
        taken = wp.atomic_add(ticket, 0, 1)
    first = 2 * n - 5 - warp_broadcast(-1, taken, 0)
    i = first % n
    for steps in range(2, wp.min(n - 1, 2 * n - 2 - first)):
        c = (first + steps) % n
        v = wp.int32(-1)
        w = wp.float64(wp.inf)
        if lane < serial_apex_count(steps, dp.max_subdivisions):
            offset = 1 + serial_apex_offset(steps, dp.max_subdivisions, lane)
            v = (first + offset) % n
            right = wp.float64(0.0)
            if offset < steps - 1:
                right = load_volatile_double_2d(dp.weight, v, c)
                while not double_is_marked(right):
                    right = load_volatile_double_2d(dp.weight, v, c)
            if dp.has_edge != 0:
                # ``dp.apex`` of a cell is read behind its weight, which its owner stored after it.
                thread_fence()
            w = serial_fill_dp_weight(dp, i, c, v, wp.abs(dp.weight[i, v]) + wp.abs(right))
        best = warp_whole_min_float(w)
        lightest = warp_ballot(-1, wp.int32(w == best))
        if lane == warp_lowest_lane(lightest):
            if serial_fill_dp_barred(dp, i, c, best):
                best = wp.float64(_SERIAL_DBL_MAX) + wp.float64(0.0)
                v = -1
            dp.apex[i, c] = v
            serial_note_closing(dp, i, steps, best)
            if dp.has_edge != 0:
                thread_fence()
            store_volatile_double_2d(dp.weight, i, c, mark_double(best))
        # The row's own cells, to the lanes that read them next.
        sync_block()


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def serial_fill_dp_in_turn(dp: FillDp) -> None:
    """Fill every DP diagonal in turn in one thread, each one's cells in index order."""
    n = dp.vert.shape[0]
    for steps in range(2, n - 1):
        for i in range(n):
            serial_fill_dp_cell(dp, i, steps)


# The faces of a planned fill or band, linked in one thread (``ordito._serial_mesh.execute_fill``
# and ``stitch_holes``).


@wp.func
def serial_new_face(t: HalfEdges, e: wp.int32) -> None:
    """Append a face and make it the left of ``e``'s ring; ``t.count[2]`` counts the faces."""
    f = t.count[2]
    t.count[2] = f + 1
    t.edge_per_face[f] = -1
    set_left(t, e, f)


@wp.func
def chord_end(chords: wp.array2d[wp.int32], code: wp.int32) -> wp.int32:
    # A chord's end code: a half-edge, or ``-(2 i + 1)`` / ``-(2 i + 2)`` for chord ``i``'s own.
    if code >= 0:
        return code
    c = -(code + 1)
    return chords[c // 2, 0] ^ (c & 1)


@wp.kernel(enable_backward=False, module="unique")
def serial_add_chords(t: HalfEdges, chords: wp.array2d[wp.int32]) -> None:
    """
    Link each chord between its two ends in turn, then a face on every side with none.

    ``chords`` holds each chord's two end codes, the first replaced by its half-edge. ``t`` has room
    for them all.
    """
    for i in range(chords.shape[0]):
        a = chord_end(chords, chords[i, 0])
        b = chord_end(chords, chords[i, 1])
        e = make_edge(t)
        splice(t, a, e)
        splice(t, b, e ^ 1)
        chords[i, 0] = e
    for i in range(chords.shape[0]):
        for side in range(2):
            e = chords[i, 0] ^ side
            if t.left[e] < 0:
                serial_new_face(t, e)


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def serial_closest_pair(
    points: wp.array[wp.vec3],
    a_vert: wp.array[wp.int32],
    b_vert: wp.array[wp.int32],
    out_pair: wp.array[wp.int32],
    out_distance_sq: wp.array[wp.float64],
) -> None:
    """Find the closest two rim positions, the first in ``(a, b)`` order of any that tie."""
    best = wp.float64(1.7976931348623157e308) + wp.float64(0.0)
    best_a = wp.int32(0)
    best_b = wp.int32(0)
    for i in range(a_vert.shape[0]):
        p = wp.vec3d(points[a_vert[i]])
        for j in range(b_vert.shape[0]):
            r = p - wp.vec3d(points[b_vert[j]])
            d = ordered_dot(r, r)
            if d < best:
                best = d
                best_a = i
                best_b = j
    out_pair[0] = best_a
    out_pair[1] = best_b
    out_distance_sq[0] = best


@wp.kernel(enable_backward=False, module="unique")
def serial_add_strip(
    t: HalfEdges,
    a_map: wp.array[wp.int32],
    b_first: wp.int32,
    prev_a: wp.array2d[wp.int32],
    prev_b: wp.array2d[wp.int32],
) -> None:
    """
    Link the band of a finished search from its last state back to its first, a face a step.

    ``a_map`` holds the first rim's half-edges from the one the band starts at, ``b_first`` the
    second rim's. ``t`` has room for an edge and a face a step.
    """
    na = prev_a.shape[0] - 1
    e1 = make_edge(t)
    splice(t, a_map[0], e1)
    splice(t, b_first, e1 ^ 1)
    last_a = na + wp.int32(0)
    x = na + wp.int32(0)
    y = prev_a.shape[1] - 1 + wp.int32(0)
    while prev_a[x, y] != -1 and prev_b[x, y] != -1:
        nx = prev_a[x, y]
        ny = prev_b[x, y]
        if prev_a[nx, ny] == -1 or prev_b[nx, ny] == -1:
            break
        x = nx
        y = ny
        e2 = make_edge(t)
        sp = a_map[x % na]
        opposite = t.prev[e1 ^ 1]
        if x == last_a:
            sp = e1
            opposite = t.prev[opposite ^ 1]
        splice(t, sp, e2)
        splice(t, opposite, e2 ^ 1)
        serial_new_face(t, e1)
        last_a = x
        e1 = e2
    serial_new_face(t, e1)


# The least-squares fairing of ``method="meshlib"`` (``ordito._serial_mesh._least_squares_plan``),
# in one thread: a row a free vertex and a row a vertex of their first ring, each asking its vertex
# to sit at the weighted mean of its neighbours, squared into the normal equations. ``index`` holds
# a free vertex's unknown and a negative number for any other vertex. Every sum runs in ring order
# from the vertex's stored edge, so the kernels build unfused and repeat to the bit.


@wp.kernel(enable_backward=False, module="unique")
def serial_fairing_rows(
    topo: HalfEdges,
    free: wp.array[wp.int32],
    index: wp.array[wp.int32],
    out_first_ring: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    """
    Write each free vertex's number to ``index`` (all -1), and list their first ring.

    ``out_counts`` takes how many the ring has, the products of the normal equations, and the
    longest vertex ring walked.
    """
    for k in range(free.shape[0]):
        index[free[k]] = k
    n_ring = wp.int32(0)
    for k in range(free.shape[0]):
        e0 = topo.edge_per_vertex[free[k]]
        e = e0
        while True:
            d = topo.org[e ^ 1]
            if index[d] == -1:
                index[d] = -2
                out_first_ring[n_ring] = d
                n_ring += 1
            e = topo.next[e]
            if e == e0:
                break
    n_products = wp.int32(0)
    longest = wp.int32(0)
    for r in range(free.shape[0] + n_ring):
        entries = wp.int32(r < free.shape[0])
        v = free[wp.min(r, free.shape[0] - 1)]
        if r >= free.shape[0]:
            v = out_first_ring[r - free.shape[0]]
        degree = wp.int32(0)
        e0 = topo.edge_per_vertex[v]
        e = e0
        while True:
            degree += 1
            entries += wp.int32(index[topo.org[e ^ 1]] >= 0)
            e = topo.next[e]
            if e == e0:
                break
        n_products += entries * entries
        longest = wp.max(longest, degree)
    out_counts[0] = n_ring
    out_counts[1] = n_products
    out_counts[2] = longest


@wp.kernel(enable_backward=False, module="unique")
def serial_fairing_pattern(
    topo: HalfEdges,
    row_vertices: wp.array[wp.int32],
    n_free: wp.int32,
    index: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    out_rows: wp.array[wp.int32],
    out_cols: wp.array[wp.int32],
) -> None:
    """Write the unknowns each product of the normal equations joins; ``columns`` is scratch."""
    slot = wp.int32(0)
    for r in range(row_vertices.shape[0]):
        entries = wp.int32(0)
        if r < n_free:
            columns[0] = r
            entries = 1
        e0 = topo.edge_per_vertex[row_vertices[r]]
        e = e0
        while True:
            column = index[topo.org[e ^ 1]]
            if column >= 0:
                columns[entries] = column
                entries += 1
            e = topo.next[e]
            if e == e0:
                break
        for i in range(entries):
            for j in range(entries):
                out_rows[slot] = columns[i]
                out_cols[slot] = columns[j]
                slot += 1


@wp.func
def serial_left_cotan(topo: HalfEdges, points: wp.array[wp.vec3], e: wp.int32) -> wp.float32:
    # The cotangent of the angle opposite ``e`` in its left triangle, capped at the largest
    # ``float32`` and 0 where there is none.
    if topo.left[e] < 0:
        return wp.float32(0.0)
    c = points[topo.org[topo.prev[e ^ 1] ^ 1]]
    u = points[topo.org[e]] - c
    w = points[topo.org[e ^ 1]] - c
    nom = ordered_dot(u, w)
    den = wp.sqrt(ordered_length_sq(wp.cross(u, w)))
    if wp.abs(nom) >= wp.float32(_SERIAL_FLT_MAX) * den:
        if nom == wp.float32(0.0):
            return wp.float32(0.0)
        return wp.where(nom > wp.float32(0.0), wp.float32(1.0), wp.float32(-1.0)) * wp.float32(
            _SERIAL_FLT_MAX
        )
    return nom / den


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def serial_fairing_system(
    topo: HalfEdges,
    points: wp.array[wp.vec3],
    row_vertices: wp.array[wp.int32],
    n_free: wp.int32,
    index: wp.array[wp.int32],
    values: wp.array[wp.float32],
    cotan: wp.int32,
    columns: wp.array[wp.int32],
    entry: wp.array[wp.float64],
    weights: wp.array[wp.float64],
    out_products: wp.array[wp.float64],
    out_rhs: wp.array[wp.float64],
) -> None:
    """
    Write the normal equations' products, in ``serial_fairing_pattern``'s order, and right side.

    ``values`` holds ``k`` columns a vertex, fixed off the free vertices, and ``out_rhs``, zeroed,
    ``k`` an unknown. The weights are clamped cotangents, or ones; each row is scaled by the
    reciprocal of its weight sum, and a row whose weights sum to zero is zero. ``columns``,
    ``entry`` and ``weights`` are scratch of the longest ring and one more.
    """
    n_columns = out_rhs.shape[0] // n_free
    slot = wp.int32(0)
    for r in range(row_vertices.shape[0]):
        v = row_vertices[r]
        e0 = topo.edge_per_vertex[v]
        total = wp.float64(0.0)
        degree = wp.int32(0)
        e = e0
        while True:
            weight = wp.float64(1.0)
            if cotan != 0:
                both = serial_left_cotan(topo, points, e) + serial_left_cotan(topo, points, e ^ 1)
                weight = wp.float64(wp.min(wp.max(both, wp.float32(-1.0)), wp.float32(10.0)))
            weights[degree] = weight
            total += weight
            degree += 1
            e = topo.next[e]
            if e == e0:
                break
        kept = wp.where(total != wp.float64(0.0), wp.float64(1.0), wp.float64(0.0))
        scale = wp.where(total != wp.float64(0.0), wp.float64(1.0) / total, wp.float64(0.0))
        entries = wp.int32(0)
        if r < n_free:
            columns[0] = r
            entry[0] = kept
            entries = 1
        e = e0
        for k in range(degree):
            column = index[topo.org[e ^ 1]]
            if column >= 0:
                columns[entries] = column
                entry[entries] = -weights[k] * scale
                entries += 1
            e = topo.next[e]
        for c in range(n_columns):
            target = wp.float64(0.0)
            if r >= n_free:
                target = -wp.float64(values[v * n_columns + c]) * kept
            e = e0
            for k in range(degree):
                d = topo.org[e ^ 1]
                if index[d] < 0:
                    target += (weights[k] * scale) * wp.float64(values[d * n_columns + c])
                e = topo.next[e]
            for i in range(entries):
                out_rhs[columns[i] * n_columns + c] += entry[i] * target
        for i in range(entries):
            for j in range(entries):
                out_products[slot] = entry[i] * entry[j]
                slot += 1


# The host solve of ``method="meshlib"``'s smoothing systems (``ordito._serial_mesh._solve_spd``),
# in one thread: a rim band or a patch of a surface numbered breadth first from its far end is a
# narrow band (half-widths of 5 for the rim smoothing's systems, 45-110 for a patch of 1 000
# vertices), so a band factorization of ``n b^2 / 2`` updates is all it needs.

_BAND_SUBTRACT = """
double* __restrict__ d = band.data + dst;
const double* __restrict__ s = band.data + src;
for (int k = 0; k < count; ++k)
    d[k] -= scale * s[k];
"""


@wp.func_native(_BAND_SUBTRACT)
def band_subtract(
    band: wp.array[wp.float64], dst: wp.int32, src: wp.int32, count: wp.int32, scale: wp.float64
) -> None:
    # ``band[dst + k] -= scale * band[src + k]`` over disjoint contiguous spans, vectorized.
    ...


@wp.func
def serial_breadth_first(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    start: wp.int32,
    first: wp.int32,
    stamp: wp.int32,
    seen: wp.array[wp.int32],
    order: wp.array[wp.int32],
) -> wp.int32:
    # Write the component of ``start`` into ``order`` from slot ``first`` in breadth-first order,
    # stamping ``seen``; the end of what it wrote.
    order[first] = start
    seen[start] = stamp
    head = first + wp.int32(0)
    tail = first + 1
    while head < tail:
        row = order[head]
        head += 1
        for k in range(offsets[row], offsets[row + 1]):
            col = columns[k]
            if seen[col] != stamp:
                seen[col] = stamp
                order[tail] = col
                tail += 1
    return tail


@wp.kernel(enable_backward=False, module="unique")
def serial_band_order(
    rows: wp.array[wp.int32],
    cols: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    seen: wp.array[wp.int32],
    order: wp.array[wp.int32],
    out_position: wp.array[wp.int32],
    out_half_width: wp.array[wp.int32],
) -> None:
    """
    Find a band numbering of a symmetric system: breadth first, each component from its far end.

    ``rows`` / ``cols`` are its entries, repeats allowed. ``out_half_width`` takes the band's
    half-width in that numbering. ``offsets`` (zeroed, two past the unknowns), ``columns``, ``seen``
    (zeroed) and ``order`` are scratch.
    """
    n = out_position.shape[0]
    for k in range(rows.shape[0]):
        offsets[rows[k] + 2] += 1
    for row in range(n):
        offsets[row + 2] += offsets[row + 1]
    for k in range(rows.shape[0]):
        slot = offsets[rows[k] + 1]
        columns[slot] = cols[k]
        offsets[rows[k] + 1] = slot + 1
    first = wp.int32(0)
    for row in range(n):
        if seen[row] != 0:
            continue
        # The last vertex a search reaches is at one end of the component: two searches settle it.
        end = serial_breadth_first(offsets, columns, row, first, 1, seen, order)
        end = serial_breadth_first(offsets, columns, order[end - 1], first, 2, seen, order)
        first = serial_breadth_first(offsets, columns, order[end - 1], first, 3, seen, order)
    for slot in range(n):
        out_position[order[slot]] = slot
    width = wp.int32(0)
    for k in range(rows.shape[0]):
        width = wp.max(width, out_position[cols[k]] - out_position[rows[k]])
    out_half_width[0] = width


@wp.kernel(enable_backward=False, module="unique")
def serial_band_solve(
    rows: wp.array[wp.int32],
    cols: wp.array[wp.int32],
    values: wp.array[wp.float64],
    position: wp.array[wp.int32],
    half_width: wp.int32,
    band: wp.array[wp.float64],
    solution: wp.array[wp.float64],
) -> None:
    """
    Solve a symmetric positive definite band system in place, ``U^T D U`` without pivoting.

    ``band`` (zeroed) holds the upper band by rows, ``half_width + 1`` slots each from the
    diagonal; ``solution`` holds the right-hand sides on entry, a row of ``k`` columns an unknown in
    band order.
    """
    n = position.shape[0]
    n_columns = solution.shape[0] // n
    stride = half_width + 1
    for k in range(rows.shape[0]):
        i = position[rows[k]]
        j = position[cols[k]]
        if j >= i:
            band[i * stride + j - i] += values[k]
    for i in range(n):
        pivot = band[i * stride]
        for step in range(1, wp.min(stride, n - i)):
            entry = band[i * stride + step]
            if entry == wp.float64(0.0):
                continue
            scale = entry / pivot
            band_subtract(band, (i + step) * stride, i * stride + step, stride - step, scale)
            band_subtract(solution, (i + step) * n_columns, i * n_columns, n_columns, scale)
    for back in range(n):
        i = n - 1 - back
        for step in range(1, wp.min(stride, n - i)):
            entry = band[i * stride + step]
            if entry != wp.float64(0.0):
                band_subtract(solution, i * n_columns, (i + step) * n_columns, n_columns, entry)
        for c in range(n_columns):
            solution[i * n_columns + c] = solution[i * n_columns + c] / band[i * stride]


# The band search of ``method="meshlib"``'s stitch, natively: ``ordito._serial_mesh._band_search``
# over its precomputed terms, a best-first search whose queue is the standard library's binary
# heap sift for sift, so equal weights pop in the reference's order (on a symmetric pair of rims
# most do tie, so no search without that heap gives its band). The queue is the cost, and its sifts
# are native: over Warp's strided accesses the search took 1.1x. Forming every state's metric terms
# on CUDA first took 4 ms off a 37 ms search of 513 x 513 states and as much again to launch and
# read back (2026-12-28, declined).


SERIAL_BAND_COMPLEX = 0
SERIAL_BAND_EDGE_LENGTH = 1
SERIAL_BAND_VERTICAL = 2
BAND_FROM_START = 2


@wp.struct
class BandSearch:
    """The band's rim tables, its state tables and the snapshot queue of its search."""

    points: wp.array[wp.vec3]
    # Each rim position's vertex, and the vertex across its rim edge's existing triangle (or -1).
    a_vert: wp.array[wp.int32]
    b_vert: wp.array[wp.int32]
    a_across: wp.array[wp.int32]
    b_across: wp.array[wp.int32]
    # Scratch: those triangles' unit normals.
    a_normal: wp.array[wp.vec3]
    b_normal: wp.array[wp.vec3]
    metric: wp.int32
    up: wp.vec3d
    # The band-closing edge term for a last step on loop k, after a first step on A (j = 0) or not.
    close_term: wp.array2d[wp.float64]
    weight: wp.array2d[wp.float64]
    prev_a: wp.array2d[wp.int32]
    prev_b: wp.array2d[wp.int32]
    # A queued snapshot is its weight and its state, side by side: ``(a, b)`` in row-major order,
    # times 4, plus the step it came by (0 along A, 1 along B, 2 for the start).
    heap: wp.array[wp.vec2d]
    # status[0]: queued snapshots; status[1]: 1 once the queue overflowed its capacity.
    status: wp.array[wp.int32]


@wp.func
def band_triangle(q: BandSearch, a: wp.int32, b: wp.int32, c: wp.int32) -> wp.float64:
    """Evaluate the band metric's triangle term of ``(a, b, c)`` as ``_serial_mesh`` does."""
    pa = q.points[a]
    pb = q.points[b]
    pc = q.points[c]
    if q.metric == SERIAL_BAND_COMPLEX:
        return wp.float64(
            (serial_aspect_ratio(pa, pb, pc, wp.float32(_SERIAL_FLT_MAX)) - wp.float32(1.0))
            * wp.float32(1e-2)
        )
    if q.metric == SERIAL_BAND_EDGE_LENGTH:
        return wp.float64(wp.sqrt(ordered_length_sq(pc - pa)))
    ad = wp.vec3d(pa)
    ab = wp.vec3d(pb) - ad
    ac = wp.vec3d(pc) - ad
    bc = wp.vec3d(pc) - wp.vec3d(pb)
    norm = wp.cross(ab, ac)
    parallel = wp.abs(q.up[0] * norm[0] + q.up[1] * norm[1] + q.up[2] * norm[2])
    sides = ordered_dot(ab, ab) + ordered_dot(ac, ac) + ordered_dot(bc, bc)
    return (
        ordered_dot(norm, norm)
        + wp.float64(100.0) * parallel * parallel
        + sides * sides * wp.float64(0.5)
    )


@wp.func
def band_normal(q: BandSearch, a: wp.int32, b: wp.int32, c: wp.int32) -> wp.vec3:
    """Return the unit normal of triangle ``a b c``, its products formed about ``a``."""
    pa = q.points[a]
    return serial_normalized(wp.cross(q.points[b] - pa, q.points[c] - pa))


@wp.func
def band_fold(norm_l: wp.vec3, norm_r: wp.vec3) -> wp.float64:
    """Evaluate the complex band metric's term of an edge between triangles of these normals."""
    return (wp.float64(1.0) - wp.float64(ordered_dot(norm_l, norm_r))) * wp.float64(1e4)


_BAND_SIFT_UP = """
    int parent = (hole - 1) / 2;
    while (hole > 0 && h[parent][0] > item[0]) {
        h[hole] = h[parent];
        hole = parent;
        parent = (hole - 1) / 2;
    }
    h[hole] = item;
"""

_BAND_PUSH = f"""
    wp::vec2d* h = heap.data;
    wp::vec2d item(weight, double(state));
    int hole = length;
    {_BAND_SIFT_UP}
"""

_BAND_POP = f"""
    wp::vec2d* h = heap.data;
    wp::vec2d item = h[length];
    h[length] = h[0];
    int hole = 0;
    int second = 0;
    while (second < (length - 1) / 2) {{
        second = 2 * (second + 1);
        second -= h[second][0] > h[second - 1][0];
        h[hole] = h[second];
        hole = second;
    }}
    if ((length & 1) == 0 && second == (length - 2) / 2) {{
        second = 2 * (second + 1);
        h[hole] = h[second - 1];
        hole = second - 1;
    }}
    {_BAND_SIFT_UP}
"""


@wp.func_native(_BAND_PUSH)
def band_heap_push(
    heap: wp.array[wp.vec2d], length: wp.int32, weight: wp.float64, state: wp.int32
) -> None: ...


@wp.func_native(_BAND_POP)
def band_heap_pop(heap: wp.array[wp.vec2d], length: wp.int32) -> None: ...


@wp.func
def band_push(q: BandSearch, w: wp.float64, s: wp.int32):
    n = q.status[0]
    if n >= q.heap.shape[0]:
        q.status[1] = 1
        return
    q.status[0] = n + 1
    band_heap_push(q.heap, n, w, s)


@wp.func
def band_pop(q: BandSearch):
    last = q.status[0] - 1
    band_heap_pop(q.heap, last)
    q.status[0] = last


@wp.kernel(enable_backward=False, module="unique")
def serial_band_search(q: BandSearch, start: wp.float64) -> None:
    """Search the band best first from ``(0, 0)`` to ``(na, nb)``, as ``_band_search`` does."""
    na = q.weight.shape[0] - 1
    nb = q.weight.shape[1] - 1
    if q.metric == SERIAL_BAND_COMPLEX:
        # The normals of the triangles outside both rims, by the rim edge a step passes.
        for i in range(na):
            if q.a_across[i] >= 0:
                q.a_normal[i] = band_normal(q, q.a_vert[(i + 1) % na], q.a_across[i], q.a_vert[i])
        for i in range(nb):
            if q.b_across[i] >= 0:
                q.b_normal[i] = band_normal(
                    q, q.b_vert[(i - 1 + nb) % nb], q.b_across[i], q.b_vert[i]
                )
    q.weight[0, 0] = start
    band_push(q, start, BAND_FROM_START)
    while q.status[0] > 0 and q.status[1] == 0:
        band_pop(q)
        top = q.status[0]
        w = q.heap[top][0]
        state = wp.int32(q.heap[top][1])
        a = (state // 4) // (nb + 1)
        b = (state // 4) % (nb + 1)
        if a == na and b == nb:
            break
        came = state % 4
        a0 = q.a_vert[a % na]
        b0 = q.b_vert[b % nb]
        back_normal = wp.vec3()
        if q.metric == SERIAL_BAND_COMPLEX and came != BAND_FROM_START:
            back = wp.where(came == 0, q.a_vert[(a - 1 + na) % na], q.b_vert[(b - 1 + nb) % nb])
            back_normal = band_normal(q, a0, back, b0)
        for k in range(2):
            xa = a + 1 - k
            xb = b + k
            skip = xa > na or xb > nb or (xa == na and xb == 0) or (xb == nb and xa == 0)
            if not skip:
                c = wp.where(k == 0, q.a_vert[(a + 1) % na], q.b_vert[(b + 1) % nb])
                total = w + band_triangle(q, a0, b0, c)
                if q.metric == SERIAL_BAND_COMPLEX:
                    if came != BAND_FROM_START:
                        total = total + band_fold(back_normal, band_normal(q, a0, b0, c))
                    # The fold over the rim edge passed, where a triangle lies across it.
                    if k == 0:
                        if q.a_across[a % na] >= 0:
                            total = total + band_fold(q.a_normal[a % na], band_normal(q, c, a0, b0))
                    elif q.b_across[(b + 1) % nb] >= 0:
                        total = total + band_fold(
                            q.b_normal[(b + 1) % nb], band_normal(q, b0, c, a0)
                        )
                if total < q.weight[xa, xb]:
                    q.weight[xa, xb] = total
                    q.prev_a[xa, xb] = a
                    q.prev_b[xa, xb] = b
                    if xa == na and xb == nb and q.metric == SERIAL_BAND_COMPLEX:
                        # Where the band closes: walk back to the state after its first step.
                        spin_a = wp.int32(-1)
                        x = a
                        y = b
                        while q.prev_a[x, y] != -1 and q.prev_b[x, y] != -1:
                            spin_a = x
                            nx = q.prev_a[x, y]
                            y = q.prev_b[x, y]
                            x = nx
                        j = wp.where(spin_a == 1, 0, 1)
                        total = total + q.close_term[k, j]
                        q.weight[xa, xb] = total
                    band_push(q, total, 4 * (xa * (nb + 1) + xb) + k)


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(
        __name__,
        (HOLE_DP_BLOCK, HOLE_DP_BLOCK_LONG, STITCH_DP_TILE, ROW_ARGMIN_BLOCK, CLOSEST_PAIR_BLOCK),
    )
    declare_block_dims(fill_dp_area_rows, (HOLE_DP_BLOCK, HOLE_DP_BLOCK_LONG))
    declare_block_dims(serial_fill_dp_rows, (SERIAL_FILL_DP_LANES,))


_declare_block_dims()
