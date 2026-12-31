from typing import Any

import warp as wp

from ordito.constants import INT32_MAX_CONSTANT, TOLERANCE_ZERO_CONSTANT, UINT64_MAX_CONSTANT
from ordito.kernels import polyline as kernel_polyline
from ordito.kernels.adjacency import (
    bucketed_edge,
    edge_endpoints,
    edge_pair_topology,
    write_edge_row,
    write_face_edge_keys,
    write_face_edge_keys_and_order,
)
from ordito.kernels.algorithms.portable_trigonometry import (
    portable_acos,
    portable_cos,
    portable_sin,
)
from ordito.kernels.algorithms.solid_topology import (
    HalfedgeMesh,
    hm_collapse_tri,
    hm_end,
    hm_form_loop,
    hm_nan,
    hm_project,
    hm_remove_if_folded,
    hm_swap_edge,
    hm_update_vert,
)
from ordito.kernels.array import (
    LOOP_CONDITION,
    LOOP_ROUND,
    OverloadTable,
    append_block_slots,
    append_slot,
    append_slot_if,
    binary_search_index_left,
    binary_search_sorted_contains,
    bit_rank,
    declare_block_dims,
    device_is_cpu,
    divide_if_positive,
    inclusive_scan_serial,
    launched_set_bit,
    lowbias32,
    next_row_entry,
    or_counted_bit,
    ordered_float_bits,
    pack_edge_key,
    pack_index_triple,
    pack_nearest_key,
    popcount32,
    popcount_below,
    rotate_min_first,
    scanned_slot,
    set_bit,
    sort_segment,
    sorted_run_start,
    store_counted_ballot_bit,
    store_counted_bit,
    to_vec2d,
    to_vec3,
    to_vec3d,
    unique_edge_row,
    unpack_edge_key,
    unpack_nearest_index,
)
from ordito.kernels.edges import edge_row_length, emit_sorted_unique_edge
from ordito.kernels.grouping import (
    edge_state,
    hash_slot,
    hash_slot_words3,
    next_slot,
    set_edge_state,
    sorted_run_of_length,
)
from ordito.kernels.halfedge import halfedge_endpoints, halfedge_next, halfedge_prev, next3
from ordito.kernels.normals import accumulated_row_normal, add_to_face_corners
from ordito.kernels.predicates import (
    delone_metrics,
    dihedral_angle,
    float_inf,
    incircle_certified_f32,
    is_unfold_quadrangle_convex,
    law_of_cosines_angle,
    linalg_dot,
    mincircle_diameter_sq,
    orient2d,
    orient2d_certified_f32,
    project_out_normal,
    segment_segment_distance_sq,
    triangle_aspect_ratio,
    triangle_normal,
    vector_angle,
)
from ordito.kernels.reduce import (
    GROUP_SUM_NONFINITE,
    GroupSumPass,
    block_max,
    block_sum,
    group_sum_adding_pass,
    group_sum_field,
    group_sum_from_words,
    group_sum_words,
    last_atomic_block,
    sync_block,
)
from ordito.kernels.scatter import (
    accumulate_endpoint_value,
    add_corner_triple,
    add_edge_valence,
    append_to_pair_slot,
    endpoints_hold,
    lock_two_rings,
    mark_corners,
    mean_from_sum,
    peer_summed_add_vec3_counted,
    record_edge_incidence,
    stamp_two_rings,
)
from ordito.kernels.triangles import (
    corner_triple,
    face_normals_and_area,
    face_pair_angle,
    face_vertices_vec3d,
    local_corner,
    triangle_area_max_side,
    triangle_mean_ratio,
    triangle_quality,
    write_corner_triple,
    write_row_triple,
)
from ordito.kernels.voxels import voxel_cell_axes, voxel_cell_center

wp.set_module_options({"enable_backward": False})

# The collapse round loop's state slots **appended** after ``array.LOOP_ROUND`` and
# ``LOOP_CONDITION`` so the shared two keep their numbers: the total commits as of the end of the
# previous round, which is how ``end_collapse_round`` decides whether a round progressed, and the
# faces those commits removed, which is what the next round's face budget is measured against.
COLLAPSE_COMMITS = wp.int32(2)
COLLAPSE_REMOVED_FACES = wp.int32(3)
# Raised by a round with no cost ranks whose winners overshoot the face budget: it commits none of
# them, and the rounds stop to be run on with the ranks, negative from then on.
COLLAPSE_NEEDS_ORDER = wp.int32(4)
COLLAPSE_STATE_SIZE = 5

# The flip loop's round state: the running total of committed flips (the commit's count), whether
# the rounds have gone idle, and the total as the last refreshed round ended. A round that commits
# nothing leaves the faces as it found them, so every later round would commit nothing too:
# ``refresh_flip_rows`` raises the idle slot then, and a later round's candidate and refresh
# launches return at their first statement (``flip_round_idle``), while its claim and commit find
# the flags the last candidate launch cleared. That is what lets the host replay several recorded
# rounds a readback without the rounds past the fixpoint costing a round's work each.
FLIP_TOTAL = wp.int32(0)
FLIP_IDLE = wp.int32(1)
FLIP_SNAPSHOT = wp.int32(2)
# The rows ``list_delone_flip_rows`` left for ``decide_delone_flip_rows`` this round; the commit
# that ends the round clears it.
FLIP_LISTED = wp.int32(3)
FLIP_ROUND_STATE_SIZE = 4


@wp.func
def flip_round_idle(round_state: wp.array[wp.int32]) -> wp.bool:
    # The opening test of a flip round's candidate and refresh launches; see ``FLIP_IDLE``.
    return round_state[FLIP_IDLE] != 0


# Delaunay / Delone edge-flip constants. The flip predicate runs in float64 deliberately:
# circumcircle diameters of near-degenerate triangles round too coarsely in float32, which sends
# the flip loop non-terminating.
DELONE_CRITICAL_DOT = wp.float64(-0.9)
DELONE_EPS = wp.float64(1e-7)
NO_ANGLE_CHANGE_LIMIT = wp.float64(6.283185307179586)  # 2*pi (NoAngleChangeLimit)
F32_LARGE = wp.float32(3.0e38)  # "disabled gate" sentinel (~FLT_MAX)

# Loop subdivision stencil weights. The even-vertex relaxation uses Warren's beta rather than Loop's
# original trigonometric weight, which is the choice ``igl::loop`` makes; see `loop_even_positions`.
LOOP_ODD_ENDPOINT = wp.float32(3.0 / 8.0)
LOOP_ODD_OPPOSITE = wp.float32(1.0 / 8.0)
LOOP_BOUNDARY_SELF = wp.float32(3.0 / 4.0)
LOOP_BOUNDARY_NEIGHBOR = wp.float32(1.0 / 8.0)
LOOP_BETA_VALENCE_3 = wp.float32(3.0 / 16.0)
LOOP_BETA_NUMERATOR = wp.float32(3.0 / 8.0)

# Which of Loop's three even-vertex rules applies, as returned by ``loop_even_weights``. The mode is
# what a caller needs beyond the two weights, because the neighbour weight lands on a *different*
# neighbour set in each case: none, the boundary neighbours only, or the whole 1-ring.
LOOP_EVEN_KEEP = wp.int32(0)
LOOP_EVEN_BOUNDARY = wp.int32(1)
LOOP_EVEN_INTERIOR = wp.int32(2)


@wp.func
def edge_midpoint(
    vertices: wp.array[wp.vec3], unique_edges: wp.array2d[wp.int32], e: wp.int32
) -> wp.vec3:
    v0 = vertices[unique_edges[e, 0]]
    v1 = vertices[unique_edges[e, 1]]
    return wp.lerp(v0, v1, wp.float32(0.5))


@wp.func
def split_face_four(fv: wp.vec3i, mv: wp.vec3i) -> tuple[wp.vec3i, wp.vec3i, wp.vec3i, wp.vec3i]:
    # 1 -> 4 loop-subdivision template: three corner triangles, then the central triangle.
    t0 = wp.vec3i(fv[0], mv[0], mv[2])
    t1 = wp.vec3i(mv[0], fv[1], mv[1])
    t2 = wp.vec3i(mv[2], mv[1], fv[2])
    t3 = wp.vec3i(mv[0], mv[1], mv[2])
    return t0, t1, t2, t3


@wp.func
def face_split_corners(
    faces: wp.array[wp.int32], corner_edge: wp.array[wp.int32], vertex_offset: wp.int32, f: wp.int32
) -> tuple[wp.vec3i, wp.vec3i]:
    # Face ``f``'s corners and its three edge vertices under the uniform 1 -> 4 split: corner
    # ``k``'s edge is ``corner_edge[3f + k]`` and every edge is split, so its new vertex is
    # ``vertex_offset`` plus the edge id -- the shift is applied here rather than materialised as a
    # ``3 * n_faces`` index buffer by a separate pass that the split would read straight back.
    c0, c1, c2 = corner_triple(faces, f)
    return wp.vec3i(c0, c1, c2), wp.vec3i(
        vertex_offset + corner_edge[f * 3 + 0],
        vertex_offset + corner_edge[f * 3 + 1],
        vertex_offset + corner_edge[f * 3 + 2],
    )


@wp.func
def write_four_children(
    faces: wp.array[wp.int32],
    corner_edge: wp.array[wp.int32],
    vertex_offset: wp.int32,
    f: wp.int32,
    out_faces: wp.array[wp.int32],
) -> None:
    # Face ``f``'s four children (``split_face_four``) into rows ``4f .. 4f + 3``. Shared by
    # ``subdivide_mesh`` (``subdivide``) on the CPU and ``loop_edge_opposites``
    # (``subdivide_loop``), which writes the faces in its own pass over them.
    fv, mv = face_split_corners(faces, corner_edge, vertex_offset, f)
    t0, t1, t2, t3 = split_face_four(fv, mv)
    write_corner_triple(out_faces, 4 * f + 0, t0[0], t0[1], t0[2])
    write_corner_triple(out_faces, 4 * f + 1, t1[0], t1[1], t1[2])
    write_corner_triple(out_faces, 4 * f + 2, t2[0], t2[1], t2[2])
    write_corner_triple(out_faces, 4 * f + 3, t3[0], t3[1], t3[2])


@wp.kernel
def subdivide_mesh(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    corner_edge: wp.array[wp.int32],
    out_vertices: wp.array[wp.vec3],
    out_faces: wp.array[wp.int32],
) -> None:
    # The uniform 1 -> 4 split whole: the originals followed by one midpoint per unique edge, and
    # each face's four children (``loop_edge_opposites`` writes the same table in its pass over the
    # faces). On CUDA over ``max(n_vertices + n_edges, 4 n_faces)`` threads, a child triangle a
    # thread, so consecutive threads write consecutive rows (a face a thread stored its 48 bytes
    # 48 apart across a warp); the CPU runs threads one after another, where that only repeats the
    # face's reads, so it keeps a face a thread over ``max(n_vertices + n_edges, n_faces)``.
    t = wp.int32(wp.tid())
    n_vertices = vertices.shape[0]
    if t < n_vertices:
        out_vertices[t] = vertices[t]
    elif t < out_vertices.shape[0]:
        out_vertices[t] = edge_midpoint(vertices, unique_edges, t - n_vertices)
    n_faces = faces.shape[0] // 3
    if device_is_cpu() != 0:
        if t < n_faces:
            write_four_children(faces, corner_edge, n_vertices, t, out_faces)
    elif t < 4 * n_faces:
        # Child ``t % 4`` of face ``t // 4`` alone, into row ``t``.
        fv, mv = face_split_corners(faces, corner_edge, n_vertices, t // 4)
        t0, t1, t2, t3 = split_face_four(fv, mv)
        k = t % 4
        child = t3
        if k == 0:
            child = t0
        elif k == 1:
            child = t1
        elif k == 2:
            child = t2
        write_corner_triple(out_faces, t, child[0], child[1], child[2])


@wp.kernel
def loop_edge_opposites(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    edge_of_corner: wp.array[wp.int32],
    vertex_offset: wp.int32,
    out_opposite_sum: wp.array[wp.vec3],
    out_face_count: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
) -> None:
    # Per unique edge: how many faces use it, and the sum of the vertices opposite it in each.
    # Corner ``j`` of face ``f`` spans ``(fv[j], fv[j + 1])`` and its opposite vertex is
    # ``fv[j + 2]``, so one pass over the faces gathers both halves of the Loop odd-vertex stencil.
    # The same pass writes the face's four children (``write_four_children``), which read the same
    # corners and edge ids and nothing the stencil produces.
    f = wp.int32(wp.tid())
    for j in range(3):
        e = edge_of_corner[f * 3 + j]
        wp.atomic_add(out_opposite_sum, e, vertices[faces[halfedge_prev(f * 3 + j)]])
        wp.atomic_add(out_face_count, e, 1)
    write_four_children(faces, edge_of_corner, vertex_offset, f, out_faces)


@wp.func
def loop_odd_weights(edge_face_count: wp.int32) -> tuple[wp.float32, wp.float32]:
    # Loop's odd (edge) stencil as weights: 3/8 on each endpoint and 1/8 on each opposite vertex for
    # an interior edge, the midpoint rule otherwise. A boundary edge (one face) or a non-manifold
    # one (three or more) has no well-defined pair of opposite vertices, so both fall back together.
    # Shared by the position kernel and the interpolation-operator triplet kernels, so the operator
    # and the positions ``subdivide_loop`` returns cannot describe different surfaces.
    if edge_face_count == 2:
        return LOOP_ODD_ENDPOINT, LOOP_ODD_OPPOSITE
    return wp.float32(0.5), wp.float32(0.0)


@wp.kernel
def loop_vertex_rings(
    vertices: wp.array[wp.vec3],
    unique_edges: wp.array2d[wp.int32],
    edge_face_count: wp.array[wp.int32],
    edge_opposite_sum: wp.array[wp.vec3],
    out_valence: wp.array[wp.int32],
    out_ring_sum: wp.array[wp.vec3],
    out_boundary_count: wp.array[wp.int32],
    out_boundary_sum: wp.array[wp.vec3],
    out_odd_positions: wp.array[wp.vec3],
    out_ring_terms: wp.array2d[wp.vec3],
) -> None:
    # Per vertex: its valence and 1-ring position sum, plus the same two restricted to boundary
    # edges. Driven by the *unique* edge list rather than by the faces, so the valence is the number
    # of distinct neighbours on any input -- the count a per-face pass would have to deduplicate
    # (each neighbour appears twice around an interior vertex but once at a boundary).
    #
    # The ring sum is the one float sum here whose atomic commit order reaches the result: the
    # integer counts are exact, and every other sum that is read has exactly two terms (an interior
    # edge's two opposite vertices, a boundary vertex's two boundary neighbours), which add the same
    # either way round. Under the deterministic setting ``out_ring_terms`` is a non-empty
    # ``(n_unique, 2)`` table and each endpoint's term is stored in it instead, row ``e`` and column
    # ``0`` (``v0``'s) or ``1``, the slot of the endpoint in ``unique_edges``' flat buffer, for
    # ``scatter.sum_sorted_corner_values`` to add in ascending edge order (the branch is
    # warp-uniform).
    #
    # The edge's own odd (Loop) vertex rides the same thread, from the endpoints it has just loaded:
    # 3/8 on each endpoint and 1/8 on each of the two opposite vertices (``loop_odd_weights``).
    e = wp.int32(wp.tid())
    v0 = unique_edges[e, 0]
    v1 = unique_edges[e, 1]
    p0 = vertices[v0]
    p1 = vertices[v1]
    endpoint_weight, opposite_weight = loop_odd_weights(edge_face_count[e])
    out_odd_positions[e] = endpoint_weight * (p0 + p1) + opposite_weight * edge_opposite_sum[e]
    wp.atomic_add(out_valence, v0, 1)
    wp.atomic_add(out_valence, v1, 1)
    if out_ring_terms.shape[0] > 0:
        out_ring_terms[e, 0] = p1
        out_ring_terms[e, 1] = p0
    else:
        wp.atomic_add(out_ring_sum, v0, p1)
        wp.atomic_add(out_ring_sum, v1, p0)
    if edge_face_count[e] == 1:
        wp.atomic_add(out_boundary_count, v0, 1)
        wp.atomic_add(out_boundary_count, v1, 1)
        wp.atomic_add(out_boundary_sum, v0, p1)
        wp.atomic_add(out_boundary_sum, v1, p0)


@wp.func
def loop_even_weights(
    valence: wp.int32, boundary_count: wp.int32
) -> tuple[wp.float32, wp.float32, wp.int32]:
    # Loop's even (original) stencil as (self weight, neighbour weight, mode); see the LOOP_EVEN_*
    # constants for the mode. Warren's beta -- 3/16 at valence 3 and 3/(8n) above it -- the variant
    # ``igl::loop`` uses, not Loop's original weight. Shared as ``loop_odd_weights`` is.
    if boundary_count == 2:
        # Boundary vertex: 3/4 of itself, 1/8 of each neighbour *along the boundary*. Its interior
        # neighbours do not enter, which is what keeps a shared boundary curve identical on both
        # sides of a seam.
        return LOOP_BOUNDARY_SELF, LOOP_BOUNDARY_NEIGHBOR, LOOP_EVEN_BOUNDARY
    if boundary_count == 0 and valence > 0:
        beta = LOOP_BETA_VALENCE_3
        if valence != 3:
            beta = LOOP_BETA_NUMERATOR / wp.float32(valence)
        return wp.float32(1.0) - wp.float32(valence) * beta, beta, LOOP_EVEN_INTERIOR
    # Anything else keeps its position: an isolated vertex with no edges, or a non-manifold boundary
    # vertex where one or three-plus boundary edges meet and neither stencil is defined.
    return wp.float32(1.0), wp.float32(0.0), LOOP_EVEN_KEEP


@wp.kernel
def loop_even_positions(
    vertices: wp.array[wp.vec3],
    valence: wp.array[wp.int32],
    ring_sum: wp.array[wp.vec3],
    boundary_count: wp.array[wp.int32],
    boundary_sum: wp.array[wp.vec3],
    out_positions: wp.array[wp.vec3],
    out_rows: wp.array[wp.int32],
    out_cols: wp.array[wp.int32],
    out_values: wp.array[wp.float32],
) -> None:
    # Loop's even (original) vertices, relaxed towards their 1-ring; the rule is
    # ``loop_even_weights``, and the mode says which neighbour sum the weight multiplies.
    #
    # With non-empty triplet buffers (``subdivide_loop(return_provenance=True)``) the vertex's
    # self-weight triplet of the interpolation operator rides the same thread: row ``v`` is the
    # relocated original vertex ``v`` (see the operator's triplet kernels below).
    v = wp.int32(wp.tid())
    self_weight, neighbor_weight, mode = loop_even_weights(valence[v], boundary_count[v])
    neighbor = ring_sum[v]
    if mode == LOOP_EVEN_BOUNDARY:
        neighbor = boundary_sum[v]
    out_positions[v] = self_weight * vertices[v] + neighbor_weight * neighbor
    if out_rows.shape[0] > 0:
        out_rows[v] = v
        out_cols[v] = v
        out_values[v] = self_weight


# The interpolation operator ``subdivide_loop(return_provenance=True)`` assembles, emitted as
# triplets from the same three grids the positions come from and through the same two weight
# functions. Row ``v`` is the relocated original vertex ``v`` (its self-weight is written by
# ``loop_even_positions``); row ``n_vertices + e`` is the odd vertex on unique edge ``e``. Every
# slot is written -- a zero weight where a rule does not apply -- because ``triplet_buffers``
# hands back uninitialized memory.
@wp.kernel
def loop_edge_triplets(
    unique_edges: wp.array2d[wp.int32],
    edge_face_count: wp.array[wp.int32],
    valence: wp.array[wp.int32],
    boundary_count: wp.array[wp.int32],
    n_vertices: wp.int32,
    base: wp.int32,
    out_rows: wp.array[wp.int32],
    out_cols: wp.array[wp.int32],
    out_values: wp.array[wp.float32],
) -> None:
    # Four triplets per unique edge: each endpoint's contribution to the odd row, and each
    # endpoint's contribution to the *other* endpoint's even row. Whether that second pair carries
    # any weight depends on the receiving vertex's mode -- the whole 1-ring for an interior vertex,
    # only the boundary neighbours for a boundary one -- which is the one place the operator has to
    # know what the accumulating ``loop_vertex_rings`` pass knows.
    e = wp.int32(wp.tid())
    v0 = unique_edges[e, 0]
    v1 = unique_edges[e, 1]
    is_boundary_edge = edge_face_count[e] == 1
    slot = base + 4 * e

    endpoint_weight, _opposite_weight = loop_odd_weights(edge_face_count[e])
    odd_row = n_vertices + e
    out_rows[slot] = odd_row
    out_cols[slot] = v0
    out_values[slot] = endpoint_weight
    out_rows[slot + 1] = odd_row
    out_cols[slot + 1] = v1
    out_values[slot + 1] = endpoint_weight

    for side in range(2):
        receiver = v0
        donor = v1
        if side == 1:
            receiver = v1
            donor = v0
        _self_weight, neighbor_weight, mode = loop_even_weights(
            valence[receiver], boundary_count[receiver]
        )
        weight = wp.float32(0.0)
        if mode == LOOP_EVEN_INTERIOR or (mode == LOOP_EVEN_BOUNDARY and is_boundary_edge):
            weight = neighbor_weight
        out_rows[slot + 2 + side] = receiver
        out_cols[slot + 2 + side] = donor
        out_values[slot + 2 + side] = weight


@wp.kernel
def loop_opposite_triplets(
    faces: wp.array[wp.int32],
    edge_of_corner: wp.array[wp.int32],
    edge_face_count: wp.array[wp.int32],
    n_vertices: wp.int32,
    base: wp.int32,
    out_rows: wp.array[wp.int32],
    out_cols: wp.array[wp.int32],
    out_values: wp.array[wp.float32],
) -> None:
    # The 1/8 wings of the odd stencil, over the same (face, corner) grid ``loop_edge_opposites``
    # sums them on: corner ``j`` spans ``(fv[j], fv[j+1])`` and its opposite vertex is ``fv[j+2]``.
    f = wp.int32(wp.tid())
    for j in range(3):
        e = edge_of_corner[f * 3 + j]
        _endpoint_weight, opposite_weight = loop_odd_weights(edge_face_count[e])
        slot = base + 3 * f + j
        out_rows[slot] = n_vertices + e
        out_cols[slot] = faces[halfedge_prev(f * 3 + j)]
        out_values[slot] = opposite_weight


@wp.func
def hysteresis_bands(sizing: wp.float32) -> tuple[wp.float32, wp.float32]:
    # The Botsch-Kobbelt collapse-below / split-above pair for one vertex's target length. Both
    # bands from one read: asked for separately they are two passes over the same field for two
    # scalings of the same number.
    return 4.0 / 5.0 * sizing, 4.0 / 3.0 * sizing


@wp.kernel
def edge_parameters(
    vertices: wp.array[wp.vec3],
    edges: wp.array2d[wp.int32],
    points: wp.array[wp.vec3],
    out_t: wp.array[wp.float32],
) -> None:
    # Where each point lies along its edge ``(a, b)``, from ``a`` at 0 to ``b`` at 1: the
    # parameter of its projection onto the edge's line, clamped to the edge. A point on the edge is
    # exact; a zero-length edge reads its midpoint.
    e = wp.int32(wp.tid())
    a = vertices[edges[e, 0]]
    d = vertices[edges[e, 1]] - a
    length_sq = wp.length_sq(d)
    t = wp.float32(0.5)
    if length_sq > wp.float32(0.0):
        t = wp.clamp(wp.dot(points[e] - a, d) / length_sq, wp.float32(0.0), wp.float32(1.0))
    out_t[e] = t


@wp.func
def split_edge_rank(
    offsets: wp.array[wp.int32],
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    e: wp.int32,
) -> wp.int32:
    # Split edge ``e``'s rank among the split edges: ``offsets[e]``, the exclusive ranks of
    # ``array.mask_to_compact_ranks``, or with ``words`` (``array.mask_ballot_bits``, else empty)
    # its bit's rank.
    if words.shape[0] > 0:
        return bit_rank(words, word_ranks, e)
    return offsets[e]


@wp.kernel
def split_child_counts_and_midpoints(
    corner_edge: wp.array[wp.int32],
    split_mask: wp.array[wp.bool],
    vertices: wp.array[wp.vec3],
    unique_edges: wp.array2d[wp.int32],
    offsets: wp.array[wp.int32],
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    split_positions: wp.array[wp.vec3],
    out_offsets: wp.array[wp.int32],
    out_vertices: wp.array[wp.vec3],
) -> None:
    # Three independent writes of one refine pass, over ``max(n_faces, n_edges, n_vertices)``
    # threads:
    #
    # - how many triangles face ``t`` becomes under ``emit_size_faces``' templates: one more than
    #   the number of its edges being split, into entry ``t + 1`` of the ``n_faces + 1`` offsets,
    #   behind the leading zero thread 0 writes, so the buffer needs no fill. Its tail scanned in
    #   place, entry ``t`` is each face's first output row, so the emit pass writes the compact
    #   buffer directly rather than four fixed slots and a compaction;
    # - vertex ``t`` copied into the prefix of the grown vertex buffer;
    # - the new vertices in its tail: with an empty ``split_positions`` (``None`` at launch), each
    #   split edge ``t``'s midpoint at its rank -- the rule ``emit_size_face`` reads from
    #   the face side, naming the index the rank gives it -- and otherwise the caller's position
    #   ``t``, one per split edge in rank order.
    #
    # An ``out_offsets`` one entry longer carries ``emit_size_faces_checked``' flag in that entry,
    # which thread 0 zeroes beside the leading zero.
    t = wp.int32(wp.tid())
    n_vertices = vertices.shape[0]
    n_faces = corner_edge.shape[0] // 3
    if t == 0:
        out_offsets[0] = wp.int32(0)
        if out_offsets.shape[0] > n_faces + 1:
            out_offsets[n_faces + 1] = wp.int32(0)
    if t < n_faces:
        count = wp.int32(1)
        for k in range(3):
            if split_mask[corner_edge[t * 3 + k]]:
                count += 1
        out_offsets[t + 1] = count
    if t < n_vertices:
        out_vertices[t] = vertices[t]
    if split_positions.shape[0] > 0:
        if t < split_positions.shape[0]:
            out_vertices[n_vertices + t] = split_positions[t]
    elif t < split_mask.shape[0] and split_mask[t]:
        out_vertices[n_vertices + split_edge_rank(offsets, words, word_ranks, t)] = edge_midpoint(
            vertices, unique_edges, t
        )


@wp.func
def endpoints_mean_sizing(sizing: wp.array[wp.float32], lo: wp.int32, hi: wp.int32) -> wp.float32:
    # The sizing target of the edge whose sorted endpoints are ``lo < hi``: the mean of its
    # endpoints' values, the standard reading of a vertex-sampled sizing function and symmetric in
    # the edge's orientation. One definition for the target ``mark_long_edges`` tests the edge
    # against and the value ``extend_edge_mean_sizing`` carries to the midpoint that splits it.
    return wp.float32(0.5) * (sizing[lo] + sizing[hi])


@wp.kernel
def extend_edge_mean_sizing(
    sizing: wp.array[wp.float32],
    unique_edges: wp.array2d[wp.int32],
    split_mask: wp.array[wp.bool],
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    out_sizing: wp.array[wp.float32],
) -> None:
    # ``split_child_counts_and_midpoints``' midpoint for the sizing field rather than the position:
    # the value carried to a new midpoint is the target ``mark_long_edges`` tested the edge with.
    # Over ``max(n_vertices, n_edges)`` threads, thread ``t`` also copies the current field's entry
    # ``t`` into the prefix, so the extended field takes one launch and no copy.
    t = wp.int32(wp.tid())
    n_vertices = sizing.shape[0]
    if t < n_vertices:
        out_sizing[t] = sizing[t]
    if t < split_mask.shape[0]:
        if split_mask[t]:
            out_sizing[n_vertices + bit_rank(words, word_ranks, t)] = endpoints_mean_sizing(
                sizing, unique_edges[t, 0], unique_edges[t, 1]
            )


@wp.func
def edge_exceeds_target(
    vertices: wp.array[wp.vec3],
    lo: wp.int32,
    hi: wp.int32,
    max_edge: wp.float32,
    sizing: wp.array[wp.float32],
    use_sizing: wp.bool,
) -> wp.bool:
    # Whether the edge with sorted endpoints ``lo < hi`` is longer than its target: ``max_edge`` or,
    # against a per-vertex sizing field, its endpoints' mean. The one rule of the refinement loop,
    # measured by ``edges.edge_row_length``, so a face-side test of an edge
    # (``emit_size_faces_checked``) reads the verdict its unique row would get.
    target = max_edge
    if use_sizing:
        target = endpoints_mean_sizing(sizing, lo, hi)
    return edge_row_length(vertices, lo, hi) > target


@wp.func
def mark_long_edge(
    vertices: wp.array[wp.vec3],
    unique_edges: wp.array2d[wp.int32],
    e: wp.int32,
    max_edge: wp.float32,
    sizing: wp.array[wp.float32],
    use_sizing: wp.bool,
    out_long: wp.array[wp.bool],
) -> wp.bool:
    # Unique edge ``e``'s verdict, written into the mask the split reads and returned for the
    # caller's ranked bit (``store_counted_bit``).
    is_long = edge_exceeds_target(
        vertices, unique_edges[e, 0], unique_edges[e, 1], max_edge, sizing, use_sizing
    )
    out_long[e] = is_long
    return is_long


@wp.kernel
def mark_long_edges(
    vertices: wp.array[wp.vec3],
    unique_edges: wp.array2d[wp.int32],
    max_edge: wp.float32,
    sizing: wp.array[wp.float32],
    use_sizing: wp.bool,
    out_long: wp.array[wp.bool],
    out_words: wp.array[wp.uint32],
    out_word_counts: wp.array[wp.int32],
) -> None:
    # ``length > target`` per unique edge, with the length computed here rather than read from a
    # separate length pass whose only consumer this is. The target is ``max_edge`` or, against a
    # per-vertex sizing field, ``endpoints_mean_sizing``. One warp-uniform
    # branch rather than two kernels, since the two differ by a parameter; ``sizing`` is not read
    # (and may be a null array) when ``use_sizing`` is false. The verdict is written twice: as the
    # mask the split reads, and as bit ``e`` of the zeroed bitmask whose word counts the caller
    # scans in place into its ranks. Thread ``e`` holds bit ``e``, so the store is one ballot a
    # warp (``store_counted_ballot_bit``); ``emit_long_edges``, whose thread is a corner, takes
    # ``store_counted_bit``.
    #
    # **Declined: marking per face instead**, counting each face's children in the same launch
    # (a slot counter beside the flags) so the split and face counts come back in one copy and the
    # child-count launch goes. Measured on a jittered 82 k-face sphere, device time: the per-face
    # mark (three gathered edges, scattered duplicate flag stores) plus an emit that also writes
    # the vertices took the whole pass 1.24x (``subdivide_to_size``) and 1.19x (``split_edges``)
    # of this per-edge form, and the zeroed counter adds a memset to the pass that splits nothing.
    e = wp.int32(wp.tid())
    is_long = mark_long_edge(vertices, unique_edges, e, max_edge, sizing, use_sizing, out_long)
    store_counted_ballot_bit(out_words, out_word_counts, e, is_long)


@wp.func
def publish_unique_edge_count(
    ranks: wp.array[wp.int32], i: wp.int32, out_counts: wp.array[wp.int32]
) -> None:
    # Sorted position ``i``'s share of a ranked bitmask sized for the ``n`` sorted corners, which
    # bound the ``m`` unique edges: the last position writes ``m`` (its run rank) into the last
    # entry of ``out_counts``, past the word counts, to come back with their scanned total.
    n = ranks.shape[0]
    if i == n - 1:
        out_counts[out_counts.shape[0] - 1] = ranks[n - 1]


@wp.kernel
def emit_long_edges(
    faces: wp.array[wp.int32],
    sorted_keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    max_edge: wp.float32,
    sizing: wp.array[wp.float32],
    use_sizing: wp.bool,
    out_unique_edges: wp.array2d[wp.int32],
    out_inverse: wp.array[wp.int32],
    out_long: wp.array[wp.bool],
    out_words: wp.array[wp.uint32],
    out_word_counts: wp.array[wp.int32],
) -> None:
    # ``edges.emit_sorted_unique_edges`` and ``mark_long_edges`` in one pass over the sorted
    # corners: the position starting an edge's run writes its row and tests it, reading back the
    # row it wrote, so the verdict is ``mark_long_edges``' over the same table bit for bit.
    #
    # The tables are sized for the ``n`` corners, which bound the ``m`` unique edges, so the host
    # need not read ``m`` back before allocating them: the bitmask has a word a 32 corners, and
    # ``m`` goes in the last entry of ``out_word_counts``, past the counts, to come back in the
    # split count's readback (``publish_unique_edge_count``). Every position takes the bit store,
    # its run's edge and the verdict where it starts the run, so a warp's lanes stay converged.
    i = wp.int32(wp.tid())
    _corner, e, start = emit_sorted_unique_edge(
        faces, sorted_keys, order, ranks, i, out_unique_edges, out_inverse
    )
    is_long = wp.bool(False)
    if start:
        is_long = mark_long_edge(
            vertices, out_unique_edges, e, max_edge, sizing, use_sizing, out_long
        )
    store_counted_bit(out_words, out_word_counts, e, is_long)
    publish_unique_edge_count(ranks, i, out_word_counts)


@wp.func
def write_split_children(
    fv: wp.vec3i,
    mv: wp.vec3i,
    vertices: wp.array[wp.vec3],
    base: wp.int32,
    src: wp.int32,
    out_faces: wp.array2d[wp.int32],
    out_index: wp.array[wp.int32],
) -> None:
    # The crack-free re-triangulation of a face ``fv`` by which of its edges carry a new vertex
    # (``mv[k]``, the vertex on edge ``(fv[k], fv[k + 1])``, ``-1`` where unsplit), written into
    # rows ``base ..`` of the compact output with provenance ``src`` (skipped when ``out_index`` is
    # empty). Shared by ``emit_size_faces``, which numbers the new vertices by unique edge, and
    # ``intersection.emit_plane_split_faces``, which numbers only the crossed ones; the templates
    # never assume the new vertex is a midpoint. The children come out in template order ``t0, t1,
    # ..``, which is the order the fixed-slot form's compaction kept them in.
    s0 = wp.where(mv[0] >= 0, wp.int32(1), wp.int32(0))
    s1 = wp.where(mv[1] >= 0, wp.int32(1), wp.int32(0))
    s2 = wp.where(mv[2] >= 0, wp.int32(1), wp.int32(0))
    count = s0 + s1 + s2

    # Up to four children; only the first ``count + 1`` are written.
    t0 = wp.vec3i(0, 0, 0)
    t1 = wp.vec3i(0, 0, 0)
    t2 = wp.vec3i(0, 0, 0)
    t3 = wp.vec3i(0, 0, 0)

    if count == 0:
        # No split edges: the face passes through unchanged.
        t0 = fv
    elif count == 1:
        # Rotate so the split edge is (a, b); fan its midpoint p to the
        # opposite corner c as [a, p, c], [p, b, c].
        j = wp.int32(0)
        if s1 == 1:
            j = 1
        if s2 == 1:
            j = 2
        a = fv[j]
        b = fv[(j + 1) % 3]
        c = fv[(j + 2) % 3]
        p = mv[j]
        t0 = wp.vec3i(a, p, c)
        t1 = wp.vec3i(p, b, c)
    elif count == 2:
        # Rotate so the unsplit edge is (c, a); emit corner triangle [p, b, q]
        # plus the quad (a, p, q, c) cut along its shorter diagonal.
        u = wp.int32(0)
        if s1 == 0:
            u = 1
        if s2 == 0:
            u = 2
        j = (u + 1) % 3
        a = fv[j]
        b = fv[(j + 1) % 3]
        c = fv[(j + 2) % 3]
        p = mv[j]
        q = mv[(j + 1) % 3]
        t0 = wp.vec3i(p, b, q)
        d_aq = wp.length_sq(vertices[a] - vertices[q])
        d_pc = wp.length_sq(vertices[p] - vertices[c])
        if d_aq <= d_pc:
            t1 = wp.vec3i(a, p, q)
            t2 = wp.vec3i(a, q, c)
        else:
            t1 = wp.vec3i(a, p, c)
            t2 = wp.vec3i(p, q, c)
    else:
        # Three split edges: the regular 1 -> 4 split (matches subdivide).
        t0, t1, t2, t3 = split_face_four(fv, mv)

    write_row_triple(out_faces, base, t0[0], t0[1], t0[2])
    if out_index.shape[0] > 0:
        out_index[base] = src
    if count >= 1:
        write_row_triple(out_faces, base + 1, t1[0], t1[1], t1[2])
        if out_index.shape[0] > 0:
            out_index[base + 1] = src
    if count >= 2:
        write_row_triple(out_faces, base + 2, t2[0], t2[1], t2[2])
        if out_index.shape[0] > 0:
            out_index[base + 2] = src
    if count >= 3:
        write_row_triple(out_faces, base + 3, t3[0], t3[1], t3[2])
        if out_index.shape[0] > 0:
            out_index[base + 3] = src


@wp.func
def carried_source(index_in: wp.array[wp.int32], f: wp.int32) -> wp.int32:
    # What face ``f``'s children carry: its entry of ``index_in``, or ``-1`` when it is empty.
    src = wp.int32(-1)
    if index_in.shape[0] > 0:
        src = index_in[f]
    return src


@wp.func
def emit_size_face(
    faces: wp.array[wp.int32],
    corner_edge: wp.array[wp.int32],
    split_mask: wp.array[wp.bool],
    offsets: wp.array[wp.int32],
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    vertex_offset: wp.int32,
    vertices: wp.array[wp.vec3],
    src: wp.int32,
    face_offsets: wp.array[wp.int32],
    f: wp.int32,
    out_faces: wp.array2d[wp.int32],
    out_index: wp.array[wp.int32],
) -> None:
    # Re-triangulate face ``f`` by how many of its edges are split, writing its children straight
    # into rows ``face_offsets[f] ..`` of the compact output (the scanned counts of
    # ``split_child_counts_and_midpoints``), each carrying ``src`` (``carried_source``). An empty
    # ``out_index`` (``None`` at launch) carries no provenance.
    c0, c1, c2 = corner_triple(faces, f)
    fv = wp.vec3i(c0, c1, c2)
    # The new-vertex index on each of the face's three edges, ``-1`` where the edge is not split:
    # corner ``k`` spans the edge ``corner_edge[3f + k]``, and a split edge's new vertex is appended
    # at ``vertex_offset`` plus its rank among the split edges (``split_edge_rank``). Read per
    # corner rather than tabulated per edge and gathered: the table would be one launch over the
    # edges plus a ``3 * n_faces`` gather, both only to hand this pass three values it can look up
    # itself.
    mv = wp.vec3i(-1, -1, -1)
    for k in range(3):
        e = corner_edge[f * 3 + k]
        if split_mask[e]:
            mv[k] = vertex_offset + split_edge_rank(offsets, words, word_ranks, e)

    write_split_children(fv, mv, vertices, face_offsets[f], src, out_faces, out_index)


@wp.kernel
def emit_size_faces(
    faces: wp.array[wp.int32],
    corner_edge: wp.array[wp.int32],
    split_mask: wp.array[wp.bool],
    offsets: wp.array[wp.int32],
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    vertex_offset: wp.int32,
    vertices: wp.array[wp.vec3],
    index_in: wp.array[wp.int32],
    face_offsets: wp.array[wp.int32],
    out_faces: wp.array2d[wp.int32],
    out_index: wp.array[wp.int32],
) -> None:
    # One face's ``emit_size_face`` a thread. ``emit_size_faces_checked`` is this launch plus the
    # length test of the children.
    #
    # **Declined: writing the children's corner keys for the next pass's sort here**, as a collapse
    # pass's compaction does (``compact_surviving_faces``), to drop that pass's key launch. The
    # variable-length child rows scatter the key stores: this launch went from 0.15 to 0.55 ms
    # against 0.20 ms for the key launch it removed, ``subdivide_to_size`` on a 1.3 M-face sphere
    # 1.06x slower.
    f = wp.int32(wp.tid())
    emit_size_face(
        faces,
        corner_edge,
        split_mask,
        offsets,
        words,
        word_ranks,
        vertex_offset,
        vertices,
        carried_source(index_in, f),
        face_offsets,
        f,
        out_faces,
        out_index,
    )


@wp.kernel
def emit_size_faces_checked(
    faces: wp.array[wp.int32],
    corner_edge: wp.array[wp.int32],
    split_mask: wp.array[wp.bool],
    offsets: wp.array[wp.int32],
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    vertex_offset: wp.int32,
    vertices: wp.array[wp.vec3],
    index_in: wp.array[wp.int32],
    max_edge: wp.float32,
    sizing: wp.array[wp.float32],
    use_sizing: wp.bool,
    face_offsets: wp.array[wp.int32],
    out_faces: wp.array2d[wp.int32],
    out_index: wp.array[wp.int32],
    out_long_left: wp.array[wp.int32],
) -> None:
    # ``emit_size_faces``, and whether any edge of the result is still longer than its target
    # (``edge_exceeds_target`` against the extended ``sizing``), set in ``out_long_left``: the
    # entry past the ``n_faces + 1`` offsets, which ``split_child_counts_and_midpoints`` zeroes.
    # An unsplit face keeps edges its pass found short, between the same positions and sizing
    # values, so only a split face's children are tested, each edge in sorted endpoint order: the
    # flag is clear exactly when the next pass's grouping would find nothing to split, which a
    # refinement loop with no use for that grouping then never builds. Every racing store writes
    # the same value.
    f = wp.int32(wp.tid())
    emit_size_face(
        faces,
        corner_edge,
        split_mask,
        offsets,
        words,
        word_ranks,
        vertex_offset,
        vertices,
        carried_source(index_in, f),
        face_offsets,
        f,
        out_faces,
        out_index,
    )
    first = face_offsets[f]
    stop = face_offsets[f + 1]
    if stop - first == 1:
        return
    long_left = wp.bool(False)
    for row in range(first, stop):
        for k in range(3):
            a = out_faces[row, k]
            b = out_faces[row, (k + 1) % 3]
            if edge_exceeds_target(
                vertices, wp.min(a, b), wp.max(a, b), max_edge, sizing, use_sizing
            ):
                long_left = True
    if long_left:
        out_long_left[0] = wp.int32(1)


# ``subdivide_region_to_size``'s region flag bit for a face whose every flip row was a final "no"
# when the last flip pass ended, carried by the split onto the face it leaves unchanged
# (``emit_size_faces_settling``) and read by the next flip pass's first round
# (``delone_flip_candidates``). Set only on region faces, beside their ``1``, so every test of a
# region flag against zero reads it as it did.
REGION_FLIP_SETTLED = wp.int32(2)


@wp.func
def face_flip_rows_settled(
    settled: wp.array[wp.int32], halfedge_row: wp.array[wp.int32], f: wp.int32
) -> wp.bool:
    # Whether every flip row of face ``f``'s edges (``halfedge_row``, ``-1`` for an edge with no
    # row) holds a settled state in ``_FlipTopology.settled``. After a flip loop that ended at its
    # fixpoint, that is a geometric "no" of the faces as they are.
    for j in range(3):
        row = halfedge_row[3 * f + j]
        if row >= 0 and settled[row] == 0:
            return False
    return True


@wp.kernel
def emit_size_faces_settling(
    faces: wp.array[wp.int32],
    corner_edge: wp.array[wp.int32],
    split_mask: wp.array[wp.bool],
    offsets: wp.array[wp.int32],
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    vertex_offset: wp.int32,
    vertices: wp.array[wp.vec3],
    region_flags: wp.array[wp.int32],
    settled: wp.array[wp.int32],
    halfedge_row: wp.array[wp.int32],
    face_offsets: wp.array[wp.int32],
    out_faces: wp.array2d[wp.int32],
    out_region_flags: wp.array[wp.int32],
) -> None:
    # ``emit_size_faces`` carrying the region flags, with ``REGION_FLIP_SETTLED`` recomputed: set
    # on a region face the split leaves unchanged (one child) whose flip rows ``settled`` /
    # ``halfedge_row`` (the last flip pass's, ended at its fixpoint) all settled, cleared on every
    # other. Empty ``settled`` sets none: the last pass did not reach its fixpoint.
    f = wp.int32(wp.tid())
    src = region_flags[f] & ~REGION_FLIP_SETTLED
    if (
        src != 0
        and settled.shape[0] > 0
        and face_offsets[f + 1] - face_offsets[f] == 1
        and face_flip_rows_settled(settled, halfedge_row, f)
    ):
        src = src | REGION_FLIP_SETTLED
    emit_size_face(
        faces,
        corner_edge,
        split_mask,
        offsets,
        words,
        word_ranks,
        vertex_offset,
        vertices,
        src,
        face_offsets,
        f,
        out_faces,
        out_region_flags,
    )


# ---------------------------------------------------------------------------
# Region-restricted subdivision helpers
# ---------------------------------------------------------------------------


@wp.func
def mark_long_region_edge(
    e: wp.int32,
    is_long: wp.bool,
    out_long: wp.array[wp.bool],
    out_words: wp.array[wp.uint32],
    out_word_counts: wp.array[wp.int32],
) -> None:
    # Mark unique edge ``e`` long when ``is_long``, in the zeroed mask and the zeroed ranked
    # bitmask (``or_counted_bit``, which counts a bit set from several corners once); every racing
    # mask write is the same value. Every lane calls it, so that a warp stays converged.
    if is_long:
        out_long[e] = wp.bool(True)
    or_counted_bit(out_words, out_word_counts, e, is_long)


@wp.kernel
def mark_long_region_edges(
    vertices: wp.array[wp.vec3],
    unique_edges: wp.array2d[wp.int32],
    region_flags: wp.array[wp.int32],
    inverse: wp.array[wp.int32],
    max_edge: wp.float32,
    out_long: wp.array[wp.bool],
    out_words: wp.array[wp.uint32],
    out_word_counts: wp.array[wp.int32],
) -> None:
    # ``mark_long_edges``' uniform test restricted to the edges with at least one incident face in
    # the region -- region-border edges included. One thread per face corner, over a zeroed mask:
    # the region test and the length test in one launch, where a per-edge pass would first need the
    # region membership scattered into an edge mask of its own. An edge is tested once per region
    # face holding it, at most twice on a manifold, and every write is the same ``True``, so the
    # race is benign. ``out_words`` (zeroed too) carries the same marks as a ranked bitmask, for
    # the caller to scan its word counts in place into the split's ranks.
    i = wp.int32(wp.tid())
    e = inverse[i]
    is_long = wp.bool(False)
    if region_flags[i // 3] != 0:
        is_long = edge_row_length(vertices, unique_edges[e, 0], unique_edges[e, 1]) > max_edge
    mark_long_region_edge(e, is_long, out_long, out_words, out_word_counts)


@wp.kernel
def emit_long_region_edges(
    faces: wp.array[wp.int32],
    sorted_keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    region_flags: wp.array[wp.int32],
    max_edge: wp.float32,
    out_unique_edges: wp.array2d[wp.int32],
    out_inverse: wp.array[wp.int32],
    out_long: wp.array[wp.bool],
    out_words: wp.array[wp.uint32],
    out_word_counts: wp.array[wp.int32],
) -> None:
    # ``edges.emit_sorted_unique_edges`` and ``mark_long_region_edges`` in one pass over the sorted
    # corners. A corner measures its edge from its own endpoints, the row the run's first position
    # writes (``adjacency.edge_endpoints``), through ``edges.edge_row_length``, so the
    # test is ``mark_long_region_edges``' bit for bit without waiting on that row.
    #
    # The ranked bitmask is sized for the corners as ``emit_long_edges``' is, with the unique-edge
    # count published past its word counts.
    i = wp.int32(wp.tid())
    corner, e, _start = emit_sorted_unique_edge(
        faces, sorted_keys, order, ranks, i, out_unique_edges, out_inverse
    )
    is_long = wp.bool(False)
    if region_flags[corner // 3] != 0:
        a, b = edge_endpoints(faces, corner)
        is_long = edge_row_length(vertices, a, b) > max_edge
    mark_long_region_edge(e, is_long, out_long, out_words, out_word_counts)
    publish_unique_edge_count(ranks, i, out_word_counts)


@wp.kernel
def list_long_region_corners(
    faces: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    region_flags: wp.array[wp.int32],
    max_edge: wp.float32,
    base: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_count: wp.array[wp.int32],
    out_ends: wp.array[wp.bool],
) -> None:
    # The region faces' long corners alone, by ``emit_long_region_edges``' test: each one's edge key
    # appended to the list, in arrival order (the caller sorts it), and the edge's endpoints marked
    # in a zeroed mask, for ``look_up_listed_edges``. Past the list's end only the count goes on.
    f = wp.int32(wp.tid())
    if region_flags[f] == 0:
        return
    for k in range(3):
        lo, hi = edge_endpoints(faces, 3 * f + k)
        is_long = edge_row_length(vertices, lo, hi) > max_edge
        slot = append_slot_if(out_count, 0, wp.int32(is_long))
        if slot >= 0 and slot < out_keys.shape[0]:
            out_keys[slot] = pack_edge_key(lo, hi, base)
            out_ends[lo] = True
            out_ends[hi] = True


@wp.kernel
def emit_listed_edges(
    listed_keys: wp.array[wp.uint64],
    base: wp.uint64,
    out_edges: wp.array2d[wp.int32],
    out_long: wp.array[wp.bool],
    out_words: wp.array[wp.uint32],
    out_word_counts: wp.array[wp.int32],
) -> None:
    # The edge tables a split reads, over the listed edges (ascending unique keys) behind a row 0
    # that never splits, the row of every edge not listed. The words are ``mask_ballot_bits``'.
    e = wp.int32(wp.tid())
    listed = e > 0
    lo = wp.int32(0)
    hi = wp.int32(0)
    if listed:
        lo, hi = unpack_edge_key(listed_keys[e - 1], base)
    out_edges[e, 0] = lo
    out_edges[e, 1] = hi
    out_long[e] = listed
    store_counted_ballot_bit(out_words, out_word_counts, e, listed)


@wp.kernel
def look_up_listed_edges(
    faces: wp.array[wp.int32],
    ends: wp.array[wp.bool],
    listed_keys: wp.array[wp.uint64],
    base: wp.uint64,
    out_inverse: wp.array[wp.int32],
) -> None:
    # Every corner's row in ``emit_listed_edges``' tables. A listed edge has both endpoints marked,
    # so nearly every corner of a mesh much larger than its region answers 0 without a search.
    f = wp.int32(wp.tid())
    for k in range(3):
        lo, hi = edge_endpoints(faces, 3 * f + k)
        row = wp.int32(0)
        if ends[lo] and ends[hi]:
            key = pack_edge_key(lo, hi, base)
            slot = wp.lower_bound(listed_keys, key)
            if listed_keys[slot] == key:
                row = slot + 1
        out_inverse[3 * f + k] = row


@wp.kernel
def longest_edge_sort_keys(
    vertices: wp.array[wp.vec3],
    unique_edges: wp.array2d[wp.int32],
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    by_rank: wp.bool,
    out_keys: wp.array[wp.float32],
    out_edges: wp.array[wp.int32],
) -> None:
    # A budget-trimmed refinement pass's sort input: each flagged edge
    # (a set bit of the ranked bitmask) writes its negated length -- ascending on it is descending
    # on the length -- and its own index at its rank, the flagged edges in ascending order,
    # straight into the radix sort's double-width buffers. Launched over the set bits
    # (``launched_set_bit``).
    e, slot, flagged = launched_set_bit(words, word_ranks, wp.int32(wp.tid()), by_rank)
    if flagged:
        out_keys[slot] = -edge_row_length(vertices, unique_edges[e, 0], unique_edges[e, 1])
        out_edges[slot] = e


@wp.kernel
def keep_longest_edges(
    sorted_edges: wp.array[wp.int32], remaining: wp.int32, out_mask: wp.array[wp.bool]
) -> None:
    # One thread per flagged edge in descending length order: the first ``remaining`` stay flagged
    # in ``out_mask`` and the rest are cleared, in place (every unflagged edge is already clear).
    i = wp.int32(wp.tid())
    out_mask[sorted_edges[i]] = i < remaining


@wp.func
def mesh_vertex(vertex_names: wp.array[wp.int32], v: wp.int32) -> wp.int32:
    # The mesh's number for vertex ``v`` of a piece refined apart from it (``_common.mesh_piece``).
    # ``vertex_names`` holds the vertex each of the piece's was cut from and, last, the mesh's
    # vertex count: one a split appended stands as far past the mesh's own as past the piece's.
    # ``v`` itself where it is empty: no piece.
    n_cut = vertex_names.shape[0] - 1
    if n_cut < 0:
        return v
    return vertex_names[wp.min(v, n_cut)] + wp.max(v - n_cut, 0)


@wp.kernel
def long_edge_lengths(
    vertices: wp.array[wp.vec3],
    unique_edges: wp.array2d[wp.int32],
    long_mask: wp.array[wp.bool],
    out_lengths: wp.array[wp.float32],
) -> None:
    # Each flagged edge's length and zero for the rest, for ``keep_longest_of_faces``.
    e = wp.int32(wp.tid())
    length = wp.float32(0.0)
    if long_mask[e]:
        length = edge_row_length(vertices, unique_edges[e, 0], unique_edges[e, 1])
    out_lengths[e] = length


@wp.kernel
def keep_longest_of_faces(
    region_flags: wp.array[wp.int32],
    corner_edge: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    lengths: wp.array[wp.float32],
    bar: wp.float32,
    steps_per_octave: wp.float32,
    vertex_names: wp.array[wp.int32],
    out_mask: wp.array[wp.bool],
) -> None:
    # A region face clears its long edges but the longest, and that one too where it is no longer
    # than ``bar``: an edge stays flagged where every region face beside it agrees. A face decides
    # from the edges alone, so the clears are idempotent and in any order. A hole's triangulation
    # is a fan of thin triangles with two long sides each, and cutting both in one pass leaves a
    # third sliver between two.
    # Lengths of one step (``steps_per_octave``) tie, and a hash of the edge's vertices settles it:
    # along a fan each length is a little over the last, and only its few peaks would be kept. The
    # hash is of the mesh's own vertex numbers (``mesh_vertex``), so a piece settles it as the mesh
    # does.
    f = wp.int32(wp.tid())
    if region_flags[f] == 0:
        return
    best = wp.int32(-1)
    best_step = wp.float32(0.0)
    best_hash = wp.uint32(0)
    for k in range(3):
        e = corner_edge[3 * f + k]
        if lengths[e] == 0.0:
            continue
        step = wp.floor(wp.log2(lengths[e]) * steps_per_octave)
        lo = mesh_vertex(vertex_names, unique_edges[e, 0])
        hi = mesh_vertex(vertex_names, unique_edges[e, 1])
        hashed = lowbias32(wp.uint32(lo) + lowbias32(wp.uint32(hi)))
        # Rows ascend with their vertices, so the row settles two equal hashes for good.
        wins = hashed > best_hash or (hashed == best_hash and e > best)
        if best < 0 or step > best_step or (step == best_step and wins):
            best = e
            best_step = step
            best_hash = hashed
    for k in range(3):
        e = corner_edge[3 * f + k]
        if lengths[e] > 0.0 and (e != best or lengths[best] <= bar):
            out_mask[e] = False


@wp.kernel
def piece_first_children(face_source: wp.array[wp.int32], out_first: wp.array[wp.int32]) -> None:
    # The first refined face of each of a piece's faces, and the total past the last. A refinement
    # writes each face's children in its place, so ``face_source`` ascends.
    i = wp.int32(wp.tid())
    out_first[i] = binary_search_index_left(face_source, i)


@wp.kernel
def splice_mesh_faces(
    faces: wp.array[wp.int32],
    face_index: wp.array[wp.int32],
    first_child: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_region: wp.array[wp.bool],
) -> None:
    # A mesh's faces outside the piece that was refined apart from it, each at its place among the
    # refined ones (``splice_piece_faces``): past the piece's faces before it, whose children stand
    # there instead. None of them is in the region.
    f = wp.int32(wp.tid())
    i = binary_search_index_left(face_index, f)
    if i < face_index.shape[0]:
        if face_index[i] == f:
            return
    row = f - i + first_child[i]
    a, b, c = corner_triple(faces, f)
    write_corner_triple(out_faces, row, a, b, c)
    out_region[row] = False


@wp.kernel
def splice_piece_faces(
    piece_faces: wp.array[wp.int32],
    piece_region: wp.array[wp.bool],
    face_source: wp.array[wp.int32],
    face_index: wp.array[wp.int32],
    vertex_names: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_region: wp.array[wp.bool],
) -> None:
    # The refined piece's faces in the place of the faces they came from, on the mesh's vertices.
    r = wp.int32(wp.tid())
    i = face_source[r]
    row = face_index[i] - i + r
    a, b, c = corner_triple(piece_faces, r)
    write_corner_triple(
        out_faces,
        row,
        mesh_vertex(vertex_names, a),
        mesh_vertex(vertex_names, b),
        mesh_vertex(vertex_names, c),
    )
    out_region[row] = piece_region[r]


# ---------------------------------------------------------------------------
# Region-restricted density refinement (Liepa 2003, section 3)
# ---------------------------------------------------------------------------


@wp.kernel
def scale_attribute_edge_keys(
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    base: wp.uint64,
    out_keys: wp.array[wp.uint64],
) -> None:
    # ``adjacency.face_edge_keys`` with every ``region`` face's keys lifted by
    # ``base ** 2``, above any key an outside face packs: one sort then puts the surrounding
    # mesh's edges first, in ``edges_unique``'s ascending-key order, and the region's after them,
    # so ``scatter_scale_attribute`` reads either class off the sort with no compaction.
    f = wp.int32(wp.tid())
    write_face_edge_keys(faces, f, 3 * f, base, out_keys)
    lift = wp.where(region[f], base * base, wp.uint64(0))
    for k in range(3):
        out_keys[3 * f + k] = out_keys[3 * f + k] + lift


@wp.kernel
def mark_region_corners(
    faces: wp.array[wp.int32], region: wp.array[wp.bool], out_mask: wp.array[wp.bool]
) -> None:
    # ``mark_region_face_vertices`` over a ``bool`` region.
    f = wp.int32(wp.tid())
    if region[f]:
        a, b, c = corner_triple(faces, f)
        out_mask[a] = True
        out_mask[b] = True
        out_mask[c] = True


@wp.kernel
def list_scale_attribute_edges(
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    corners: wp.array[wp.bool],
    base: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_count: wp.array[wp.int32],
) -> None:
    # ``scale_attribute_edge_keys`` for the edges whose lengths a region corner takes alone: the
    # surrounding faces' edges with an end in ``corners`` (``mark_region_corners``), appended in
    # arrival order (the caller sorts them). Past the list's end only the count goes on.
    f = wp.int32(wp.tid())
    if region[f]:
        return
    for k in range(3):
        lo, hi = edge_endpoints(faces, 3 * f + k)
        slot = append_slot_if(out_count, 0, wp.int32(corners[lo] or corners[hi]))
        if slot >= 0 and slot < out_keys.shape[0]:
            out_keys[slot] = pack_edge_key(lo, hi, base)


@wp.kernel
def scatter_scale_attribute(
    vertices: wp.array[wp.vec3],
    sorted_keys: wp.array[wp.uint64],
    base: wp.uint64,
    out_sum: wp.array[Any],
    out_valence: wp.array[wp.float32],
) -> None:
    # One unique edge per run of ``scale_attribute_edge_keys``' sorted keys: its length added to
    # both endpoints and counted at each, in ``edges_unique``'s orientation and order. Only the
    # outside class is counted, unless it is empty (the smallest key is already lifted), when the
    # whole mesh is. ``out_sum`` is ``float32`` in arrival order, or ``float64`` under the
    # deterministic setting, where a sum of ``float32`` lengths is exact and order-free.
    i = wp.int32(wp.tid())
    lift = base * base
    key = sorted_keys[i]
    everything = sorted_keys[0] >= lift
    if not sorted_run_start(sorted_keys, i):
        return
    if key >= lift:
        if not everything:
            return
        key = key - lift
    lo, hi = unpack_edge_key(key, base)
    # Plain atomics: the pooled form lost here (``scatter.add_value_and_count``).
    accumulate_endpoint_value(
        lo, hi, edge_row_length(vertices, lo, hi), wp.float32(1.0), out_sum, out_valence, 0
    )


@wp.func
def vertex_scale(
    scale: wp.array[wp.float32], valence: wp.array[wp.float32], v: wp.int32
) -> wp.float32:
    # Vertex ``v``'s scale attribute: ``scale[v]`` itself, or, while ``valence`` is non-empty, the
    # mean ``scatter_scale_attribute``'s sum and count make (``array.divide_if_positive``), formed
    # where it is read so the first pass needs no division launch of its own.
    if valence.shape[0] > 0:
        return divide_if_positive(scale[v], valence[v])
    return scale[v]


@wp.kernel
def mark_density_splits(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    scale: wp.array[wp.float32],
    valence: wp.array[wp.float32],
    alpha: wp.float32,
    out_split: wp.array[wp.int32],
) -> None:
    # Which region faces want a centroid split this pass, as 0/1 so the result scans directly into
    # the new-vertex slots ``emit_density_splits`` needs. A face outside the region never splits,
    # which is what keeps the refinement inside the patch. ``out_split`` is the caller's
    # ``n_faces + 1`` rank buffer whole: face ``f``'s flag goes to entry ``f + 1``, behind the
    # leading zero thread 0 writes, so the buffer needs no zero-fill.
    f = wp.int32(wp.tid())
    if f == 0:
        out_split[0] = wp.int32(0)
    if not region[f]:
        out_split[f + 1] = wp.int32(0)
        return
    i, j, k = corner_triple(faces, f)
    # Liepa's density criterion for splitting a patch triangle at its centroid. Each vertex carries
    # a *scale attribute* -- the average length of the edges incident to it in the surrounding mesh
    # -- and the centroid inherits the mean of its three. The triangle is split when, for **every**
    # corner ``m``, the centroid is far from ``m`` relative to the centroid's own scale *and* the
    # centroid's scale is coarse relative to ``m``'s:
    #
    #     alpha * |centroid - v_m| > scale(centroid)   and   alpha * scale(centroid) > scale(v_m)
    #
    # The first clause is what refines; the second is what stops the recursion at the surrounding
    # sampling instead of running to the tolerance. Both must hold at all three corners, so a
    # triangle already matching its neighbourhood's density is left alone and the pass converges.
    #
    # ``alpha`` is the paper's ``sqrt(2)``, exposed because it is the one real knob: raising it
    # refines further, lowering it stops sooner.
    a = vertices[i]
    b = vertices[j]
    c = vertices[k]
    scale_a = vertex_scale(scale, valence, i)
    scale_b = vertex_scale(scale, valence, j)
    scale_c = vertex_scale(scale, valence, k)
    centroid = (a + b + c) / wp.float32(3.0)
    centroid_scale = (scale_a + scale_b + scale_c) / wp.float32(3.0)
    if alpha * centroid_scale <= wp.max(scale_a, wp.max(scale_b, scale_c)):
        out_split[f + 1] = wp.int32(0)
        return
    wanted = (
        alpha * wp.length(centroid - a) > centroid_scale
        and alpha * wp.length(centroid - b) > centroid_scale
        and alpha * wp.length(centroid - c) > centroid_scale
    )
    out_split[f + 1] = wp.where(wanted, wp.int32(1), wp.int32(0))


@wp.func
def density_split_slots(
    split_offsets: wp.array[wp.int32], f: wp.int32
) -> tuple[wp.int32, wp.int32, wp.bool]:
    # Face ``f``'s place in a centroid split pass: its centroid's slot among the new vertices, its
    # first output face (every face before it became one face, or three if it split, so it is
    # ``f + 2 * slot``) and whether it splits, where the exclusive scan of
    # ``mark_density_splits``' flags steps. Shared by the pass's emit and its provenance.
    slot = split_offsets[f]
    return slot, f + wp.int32(2) * slot, split_offsets[f + 1] != slot


@wp.kernel
def emit_density_splits(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    scale: wp.array[wp.float32],
    valence: wp.array[wp.float32],
    split_offsets: wp.array[wp.int32],
    n_vertices: wp.int32,
    out_positions: wp.array[wp.vec3],
    out_scale: wp.array[wp.float32],
    out_faces: wp.array[wp.int32],
    out_region: wp.array[wp.bool],
    out_region_flags: wp.array[wp.int32],
) -> None:
    # One pass of the 1 -> 3 centroid split, faces and new vertices in the same launch.
    #
    # A centroid split is **per-triangle independent** -- the new vertex is interior to the triangle
    # and no edge is divided -- so unlike edge bisection it needs none of ``subdivide_to_size``'s
    # crack-free 1/2/3 templates and no agreement with the neighbours. That is the whole reason this
    # criterion suits a parallel refinement: one scan for the new-vertex slots, and one kernel.
    #
    # The face slots need no scan of their own: every face before ``f`` becomes one face plus two
    # more if it split, so ``f``'s first output face is ``f + 2 * split_offsets[f]``. The offsets
    # are the ``n_faces + 1`` exclusive scan of ``mark_density_splits``' flags, so a face split
    # exactly where they step.
    #
    # Child faces inherit their parent's region membership, matching
    # ``subdivide_region_to_size``, so a caller's patch mask survives the pass. The membership is
    # also written as the ``int32`` flags the flip pass reads, unless ``out_region_flags`` is a null
    # descriptor -- the ``array.astype`` launch that would otherwise follow every pass.
    #
    # Over ``max(n_faces, n_vertices)`` threads: thread ``t`` also copies the current position and
    # scale ``t`` into the prefixes of the grown buffers, whose tails the splits write, so the pass
    # takes one launch and no copy.
    f = wp.int32(wp.tid())
    if f < n_vertices:
        out_positions[f] = vertices[f]
        out_scale[f] = vertex_scale(scale, valence, f)
    if f >= region.shape[0]:
        return
    i, j, k = corner_triple(faces, f)
    slot, first, split = density_split_slots(split_offsets, f)
    base = first * 3
    inside = region[f]
    flag = wp.where(inside, 1, 0)
    write_flags = out_region_flags.shape[0] > 0
    if not split:
        out_faces[base + 0] = i
        out_faces[base + 1] = j
        out_faces[base + 2] = k
        out_region[first] = inside
        if write_flags:
            out_region_flags[first] = flag
        return

    center = n_vertices + slot
    out_positions[center] = (vertices[i] + vertices[j] + vertices[k]) / wp.float32(3.0)
    out_scale[center] = (
        vertex_scale(scale, valence, i)
        + vertex_scale(scale, valence, j)
        + vertex_scale(scale, valence, k)
    ) / wp.float32(3.0)
    out_faces[base + 0] = i
    out_faces[base + 1] = j
    out_faces[base + 2] = center
    out_faces[base + 3] = j
    out_faces[base + 4] = k
    out_faces[base + 5] = center
    out_faces[base + 6] = k
    out_faces[base + 7] = i
    out_faces[base + 8] = center
    for child in range(3):
        out_region[first + child] = inside
        if write_flags:
            out_region_flags[first + child] = flag


@wp.kernel
def density_split_provenance(
    faces: wp.array[wp.int32],
    split_offsets: wp.array[wp.int32],
    n_vertices: wp.int32,
    out_sources: wp.array2d[wp.int32],
    out_weights: wp.array2d[wp.float32],
    out_face_index: wp.array[wp.int32],
) -> None:
    # ``emit_density_splits``' pass as ``interpolation.Provenance.from_rows`` rows, over
    # ``max(n_faces, n_vertices)`` threads: vertex ``t`` copies itself, a split face's centroid
    # averages its three corners (the emit's ``(a + b + c) / 3``), and each output face names the
    # face it was emitted from, one row or three.
    t = wp.int32(wp.tid())
    third = wp.float32(1.0) / wp.float32(3.0)
    if t < n_vertices:
        out_sources[t, 0] = t
        out_sources[t, 1] = -1
        out_sources[t, 2] = -1
        out_weights[t, 0] = wp.float32(1.0)
        out_weights[t, 1] = wp.float32(0.0)
        out_weights[t, 2] = wp.float32(0.0)
    if t >= split_offsets.shape[0] - 1:
        return
    slot, first, split = density_split_slots(split_offsets, t)
    out_face_index[first] = t
    if not split:
        return
    out_face_index[first + 1] = t
    out_face_index[first + 2] = t
    i, j, k = corner_triple(faces, t)
    center = n_vertices + slot
    out_sources[center, 0] = i
    out_sources[center, 1] = j
    out_sources[center, 2] = k
    out_weights[center, 0] = third
    out_weights[center, 1] = third
    out_weights[center, 2] = third


@wp.kernel
def density_split_sources(
    face_source: wp.array[wp.int32],
    split_offsets: wp.array[wp.int32],
    out_face_source: wp.array[wp.int32],
) -> None:
    # Each input face's source handed to the one row or three ``emit_density_splits`` wrote it to.
    f = wp.int32(wp.tid())
    _slot, first, split = density_split_slots(split_offsets, f)
    source = face_source[f]
    out_face_source[first] = source
    if split:
        out_face_source[first + 1] = source
        out_face_source[first + 2] = source


# ---------------------------------------------------------------------------
# Float64 Delone edge-flip predicate. Computed in double precision for the reason the constants
# above give.
# ---------------------------------------------------------------------------


# ``_delone_quadrangle_verdict_d``'s answers. ``DELONE_FLIP_UNLESS_TURNED`` is a flip the metric
# wants that the dihedral-angle gate may still veto.
DELONE_KEEP = wp.int32(0)
DELONE_FLIP = wp.int32(1)
DELONE_FLIP_UNLESS_TURNED = wp.int32(2)
# ``_delone_verdict_filtered_f32``'s answer where only ``float64`` can decide.
DELONE_UNDECIDED = wp.int32(3)

# ``delone_flip_candidates``' warp-uniform criterion selector. ``CIRCUMCIRCLE`` is
# ``checkDeloneQuadrangle``: keep the diagonal whose larger circumcircle is the smaller, the test
# the region subdivision and the refiners port and must reproduce. ``ANGLE`` is the local
# Delaunay test of a surface: flip when the two angles opposite the diagonal sum past pi, the test
# ``igl::is_intrinsic_delaunay`` and geometry-central read. The two agree on every planar quad
# (0 of 200 000 random convex quads) and part on a curved one (16 % at a height jitter of 0.3 of
# the quad's width), where the circumcircle rule is not a potential: a serial circumcircle pass
# cycled without end on an icosphere(4) jittered by 20 % radially, which the angle rule settles
# in a few rounds. ``flip_to_delaunay`` takes ``ANGLE``.
DELONE_CRITERION_CIRCUMCIRCLE = wp.int32(0)
DELONE_CRITERION_ANGLE = wp.int32(1)
# The angle sum must pass pi by this much (radians) for an ``ANGLE`` flip: a cocircular quad is
# Delaunay both ways, so a tie is kept rather than flipped back and forth.
DELONE_ANGLE_EPS = wp.float64(1e-10)

# The ``float32`` filter's bounds. ``u`` is the ``float32`` unit roundoff ``2**-24``; a triangle's
# condition ``kappa`` is its longest squared side over the length of its edge cross product (at
# least 1, and the aspect ratio up to a constant). Every constant is about twice the one derived
# beside it, FMA contraction only removes roundings, and the ``float64`` computation's own error
# (the same forms in ``2**-53``) is carried by ``DELONE_FILTER_F64``:
# - cross product: an edge's difference rounds once, each product twice, the difference once, so
#   each component is within ``4.1 u`` of its two products' magnitude and the vector within
#   ``7.2 u |e1| |e2| <= 7.2 u Lmax``, ``7.2 u kappa`` relative (``DELONE_FILTER_CROSS``);
# - squared side: within ``5 u`` relative; the circumdiameter ``l1 l2 l3 / |C|^2``: three sides,
#   three roundings and the squared cross product's ``2.2 * cross + 4 u`` (``DELONE_FILTER_SIDES``
#   for the ``u`` terms);
# - normal cosine ``C1.C2 / (|C1| |C2|)``: each unit vector moves by at most twice its cross
#   product's relative error, plus ``10 u`` of rounding (``DELONE_FILTER_COSINE``).
# The range gate keeps every product in the normal ``float32`` range, where those bounds hold and
# underflow's absolute error is far below them; a triangle outside it, or worse conditioned than
# ``DELONE_FILTER_MAX_KAPPA``, leaves the quad to ``float64``.
DELONE_FILTER_U = wp.float32(5.9604645e-08)
DELONE_FILTER_CROSS = wp.float32(16.0)
DELONE_FILTER_SIDES = wp.float32(48.0)
DELONE_FILTER_COSINE = wp.float32(24.0)
DELONE_FILTER_F64 = wp.float32(1.0e-13)
DELONE_FILTER_MAX_KAPPA = wp.float32(5000.0)
DELONE_FILTER_MIN_SIDE_SQ = wp.float32(1.0e-12)
DELONE_FILTER_MAX_SIDE_SQ = wp.float32(1.0e12)


@wp.func
def _delone_quadrangle_verdict_d(
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
    d: wp.vec3d,
    n_abc: wp.vec3d,
    n_acd: wp.vec3d,
    n_abd: wp.vec3d,
    n_dbc: wp.vec3d,
) -> wp.int32:
    # Whether to keep the current diagonal (a-c) or flip to (b-d): checkDeloneQuadrangle(Vector3d,
    # ...) with its dihedral-angle gate left to the caller, over the four triangles' unit normals.
    # The port keeps the diagonal when the gate trips *or* the metric says keep, so the metric is
    # read first and the gate's two ``float64`` ``atan2``s, and the aspect ratios that pick its
    # limit, run only for a flip the metric wants: the same answers, and most edges of a mesh near
    # its fixpoint never reach them.
    old_pocket = wp.dot(n_abc, n_acd) < DELONE_CRITICAL_DOT
    new_pocket = wp.dot(n_abd, n_dbc) < DELONE_CRITICAL_DOT

    if old_pocket != new_pocket:
        return wp.where(new_pocket, DELONE_KEEP, DELONE_FLIP)

    if old_pocket:
        metric_ac = wp.max(mincircle_diameter_sq(a, c, d), mincircle_diameter_sq(c, a, b))
        metric_bd = wp.max(mincircle_diameter_sq(b, d, a), mincircle_diameter_sq(d, b, c))
        keep = metric_ac <= metric_bd + DELONE_EPS * (metric_ac + metric_bd)
        return wp.where(keep, DELONE_KEEP, DELONE_FLIP)

    metric_ac, metric_bd = delone_metrics(a, b, c, d)

    keep = metric_ac <= metric_bd + DELONE_EPS * (metric_ac + metric_bd)
    if wp.isinf(metric_ac):
        keep = wp.isinf(metric_bd) and wp.length_sq(a - c) <= wp.length_sq(b - d)
    return wp.where(keep, DELONE_KEEP, DELONE_FLIP_UNLESS_TURNED)


@wp.func
def _delone_angle_verdict_d(
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
    d: wp.vec3d,
    n_abc: wp.vec3d,
    n_acd: wp.vec3d,
    n_abd: wp.vec3d,
    n_dbc: wp.vec3d,
) -> wp.int32:
    # ``DELONE_CRITERION_ANGLE``'s verdict on quad ``(a, b, c, d)`` with diagonal ``a-c``: the
    # angles opposite it sit at ``b`` (in ``abc``) and ``d`` (in ``acd``). The pocket rule is
    # ``_delone_quadrangle_verdict_d``'s: never flip into a fold, always flip out of one; two folds
    # keep. The angle sum is the ``atan2`` form, flat in neither direction near pi (§12.3).
    old_pocket = wp.dot(n_abc, n_acd) < DELONE_CRITICAL_DOT
    new_pocket = wp.dot(n_abd, n_dbc) < DELONE_CRITICAL_DOT
    if new_pocket:
        return DELONE_KEEP
    if old_pocket:
        return DELONE_FLIP
    opposite = vector_angle(a - b, c - b) + vector_angle(a - d, c - d)
    keep = opposite <= wp.float64(3.141592653589793) + DELONE_ANGLE_EPS
    return wp.where(keep, DELONE_KEEP, DELONE_FLIP_UNLESS_TURNED)


# ---------------------------------------------------------------------------
# Shared parallel edge-flip core
# ---------------------------------------------------------------------------


@wp.kernel
def mark_edge_pair_starts(
    sorted_keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    n: wp.int32,
    base: wp.uint64,
    out_starts: wp.array[wp.int32],
    out_halfedge_row: wp.array[wp.int32],
    out_valence: wp.array[wp.int32],
    out_boundary_vertex: wp.array[wp.bool],
) -> None:
    # ``grouping.mark_group_starts`` at ``length=2`` (the same ``sorted_run_of_length`` rule). Both
    # emit ``int32`` for the same reason: the flag feeds ``warp.utils.array_scan``, which has no
    # bool overload. Flags the position that starts a run of *exactly* two equal keys, i.e. an edge
    # shared by exactly two face corners.
    #
    # Differs from ``mark_unique_edge_starts`` below only in requiring the run to be exactly two:
    # that one takes every run whatever its length, because the decimation pass wants all unique
    # edges where a flip pass wants only the manifold-interior ones.
    #
    # Every halfedge also starts with no row (``out_halfedge_row`` given; ``emit_flip_topology``
    # then writes the interior ones). A non-empty ``out_valence`` (zeroed by the caller) gets every
    # vertex's degree from the same runs
    # (``scatter.add_edge_valence``), which the valence flip objective reads, and a non-empty
    # ``out_boundary_vertex`` (zeroed) both endpoints of every run of exactly one -- a boundary
    # edge, the feature counts' rule (one incident face) read off the sort, by plain stores of one
    # value.
    i = wp.int32(wp.tid())
    if out_boundary_vertex.shape[0] > 0 and sorted_run_of_length(sorted_keys, n, i, 1):
        lo, hi = unpack_edge_key(sorted_keys[i], base)
        out_boundary_vertex[lo] = True
        out_boundary_vertex[hi] = True
    if out_halfedge_row.shape[0] > 0:
        out_halfedge_row[order[i]] = -1
    if out_valence.shape[0] > 0 and sorted_run_start(sorted_keys, i):
        add_edge_valence(sorted_keys, i, base, out_valence)
    out_starts[i] = wp.where(sorted_run_of_length(sorted_keys, n, i, 2), wp.int32(1), wp.int32(0))


@wp.func
def write_flip_row(
    faces: wp.array[wp.int32],
    edge_0: wp.int32,
    edge_1: wp.int32,
    slot: wp.int32,
    out_adjacency: wp.array2d[wp.int32],
    out_adjacency_edges: wp.array2d[wp.int32],
    out_unshared: wp.array2d[wp.int32],
) -> None:
    # One interior-edge row of the flip tables from its two halfedges: the shared edge's sorted
    # endpoints, the face pair ascending and each face's opposite apex aligned with it. Only the
    # halfedges' *faces* and the edge are read, so the row is the same whichever of the two comes
    # first -- which is what lets ``refresh_flip_rows`` rebuild a row from halfedges that moved.
    shared_a, shared_b, face_0, face_1, unshared_0, unshared_1 = edge_pair_topology(
        faces, edge_0, edge_1
    )
    out_adjacency_edges[slot, 0] = shared_a
    out_adjacency_edges[slot, 1] = shared_b
    if face_0 <= face_1:
        out_adjacency[slot, 0] = face_0
        out_adjacency[slot, 1] = face_1
        out_unshared[slot, 0] = unshared_0
        out_unshared[slot, 1] = unshared_1
    else:
        out_adjacency[slot, 0] = face_1
        out_adjacency[slot, 1] = face_0
        out_unshared[slot, 0] = unshared_1
        out_unshared[slot, 1] = unshared_0


@wp.kernel
def emit_flip_topology(
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    out_adjacency: wp.array2d[wp.int32],
    out_adjacency_edges: wp.array2d[wp.int32],
    out_unshared: wp.array2d[wp.int32],
    out_row_halfedges: wp.array2d[wp.int32],
    out_halfedge_row: wp.array[wp.int32],
) -> None:
    # The whole face-adjacency table a flip pass needs, in one launch over the ``3 * n_faces``
    # sorted edge slots: ``adjacency.face_adjacency``'s pair table, its shared-edge endpoints and
    # ``face_adjacency_unshared``'s opposite apexes. Everything comes out of the two grouped *edge*
    # indices, so no edge table is materialized and nothing is gathered through one.
    #
    # ``ranks`` is the inclusive scan of ``starts``, so ``ranks[i] - 1`` is the row a start writes
    # -- the same ascending-key row order the ``flatnonzero`` compaction inside
    # ``grouping.group`` produces, which is what keeps this byte-identical to the composed path.
    #
    # The build keeps the two halfedges too, in both directions (row -> halfedges, halfedge -> row;
    # ``mark_edge_pair_starts`` resets the second first), which is what lets ``commit_flips`` keep
    # the rows current across a flip round instead of regrouping the whole mesh. A caller with no
    # flip loop passes ``None`` for both.
    i = wp.int32(wp.tid())
    if starts[i] == 0:
        return
    slot = ranks[i] - 1
    edge_0 = order[i]
    edge_1 = order[i + 1]
    write_flip_row(faces, edge_0, edge_1, slot, out_adjacency, out_adjacency_edges, out_unshared)
    if out_halfedge_row.shape[0] == 0:
        return
    out_row_halfedges[slot, 0] = edge_0
    out_row_halfedges[slot, 1] = edge_1
    out_halfedge_row[edge_0] = slot
    out_halfedge_row[edge_1] = slot


@wp.func
def new_diagonal_claim_slot(
    quad: wp.array2d[wp.int32],
    key_base: wp.uint64,
    edge_claim_mask: wp.int32,
    vertex_names: wp.array[wp.int32],
    k: wp.int32,
) -> wp.int32:
    # The edge-claim slot of candidate ``k``'s new diagonal ``b-d``: the one address ``claim_flips``
    # writes and ``commit_flips_at`` reads it back from, so the two cannot disagree on it. A piece
    # of a mesh hashes the key the mesh would (``mesh_vertex``, ``key_base`` being the vertex
    # count), so the same flips meet in a slot.
    b = quad[k, 1]
    d = quad[k, 3]
    base = key_base
    if vertex_names.shape[0] != 0:
        b = mesh_vertex(vertex_names, b)
        d = mesh_vertex(vertex_names, d)
        base = wp.uint64(mesh_vertex(vertex_names, wp.int32(key_base)))
    return hash_slot(pack_edge_key(b, d, base), edge_claim_mask)


@wp.func
def flip_row_moved(settled: wp.array[wp.int32], k: wp.int32) -> wp.bool:
    # Whether this round's commits may have moved row ``k``: every row a commit moves (each row
    # with a halfedge in the two faces it rewrites) leaves the commit unsettled
    # (``clear_moved_flip_rows``), so a settled row reads what it read. An unsettled row that did
    # not move is rewritten as it was, which is harmless. With no states (empty ``settled``) every
    # row is rewritten.
    if settled.shape[0] == 0:
        return True
    return settled[k] == 0


@wp.kernel
def refresh_flip_rows(
    round_state: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    row_halfedges: wp.array2d[wp.int32],
    flip: wp.array[wp.bool],
    quad: wp.array2d[wp.int32],
    key_base: wp.uint64,
    edge_claim_mask: wp.int32,
    vertex_names: wp.array[wp.int32],
    settled: wp.array[wp.int32],
    changed_edges: wp.array[wp.uint64],
    changed_mask: wp.int32,
    out_adjacency: wp.array2d[wp.int32],
    out_adjacency_edges: wp.array2d[wp.int32],
    out_unshared: wp.array2d[wp.int32],
    out_face_claim: wp.array[wp.uint64],
    out_edge_claim: wp.array[wp.uint64],
) -> None:
    # The flip tables after a round, one thread a row: each row that may have moved
    # (``flip_row_moved``) again, from the halfedges ``commit_flips`` kept current. It is the row
    # ``emit_flip_topology`` would write after a full regroup, except that each edge keeps the row
    # it had instead of moving to its new key's rank -- which the flip loop does not depend on,
    # since ``claim_flips`` ranks candidates by key rather than by row.
    #
    # A candidate's row also re-arms the next round's two claim tables, which this round's commit
    # was the last to read and the next round's candidates never read: it resets the three slots
    # its claim wrote (``claim_flips_at``: its two faces, read off the row before it is rewritten,
    # and its new diagonal's slot), which are the only slots the round moved off the unclaimed
    # key. Filling both tables whole instead wrote 16 bytes a face and 32 a row each round, most
    # of a refresh on a large mesh with a small region. And where the candidate committed -- its
    # row's edge is another one now -- it records the edge that went and the edge that came in
    # ``changed_edges``, for the duplicate-edge guard (``edge_exists``).
    #
    # The refresh is the last launch of a round, so thread 0 also closes it: the rounds go idle if
    # this one committed nothing (``FLIP_IDLE``), and the total is kept for the next one's test.
    # Threads still to read the idle slot may see it raised and return, which is harmless: a round
    # that committed nothing had no candidate (the lowest-keyed candidate always wins its claims),
    # so it moved no halfedge and wrote no claim, and every row already reads what this refresh
    # would write. An issued round refreshes only after committing, so the last one before the
    # recording leaves the total there for the first recorded round.
    k = wp.int32(wp.tid())
    if flip_round_idle(round_state):
        return
    if k == 0:
        total = round_state[FLIP_TOTAL]
        idle = total == round_state[FLIP_SNAPSHOT]
        round_state[FLIP_IDLE] = wp.where(idle, wp.int32(1), wp.int32(0))
        round_state[FLIP_SNAPSHOT] = total
    candidate = flip[k]
    if candidate:
        out_face_claim[out_adjacency[k, 0]] = UINT64_MAX_CONSTANT
        out_face_claim[out_adjacency[k, 1]] = UINT64_MAX_CONSTANT
        out_edge_claim[
            new_diagonal_claim_slot(quad, key_base, edge_claim_mask, vertex_names, k)
        ] = UINT64_MAX_CONSTANT
    if not flip_row_moved(settled, k):
        return
    old_a = out_adjacency_edges[k, 0]
    old_b = out_adjacency_edges[k, 1]
    write_flip_row(
        faces,
        row_halfedges[k, 0],
        row_halfedges[k, 1],
        k,
        out_adjacency,
        out_adjacency_edges,
        out_unshared,
    )
    if candidate:
        new_a = out_adjacency_edges[k, 0]
        new_b = out_adjacency_edges[k, 1]
        if new_a != old_a or new_b != old_b:
            set_edge_state(old_a, old_b, key_base, False, changed_edges, changed_mask)
            set_edge_state(new_a, new_b, key_base, True, changed_edges, changed_mask)


@wp.func
def _resolve_flip_quad(
    faces: wp.array[wp.int32], f0: wp.int32, u: wp.int32, v: wp.int32, d0: wp.int32, d1: wp.int32
) -> wp.vec4i:
    # Orient the flip quad so f0 traverses a->c (its apex d0 is the left apex "d"); the other
    # face's apex d1 is the right apex "b". Returns (a, b, c, d); a<0 marks inconsistent winding.
    a = wp.int32(-1)
    c = wp.int32(-1)
    for k in range(3):
        va, vb = halfedge_endpoints(faces, f0 * 3 + k)
        if va == u and vb == v:
            a = u
            c = v
        if va == v and vb == u:
            a = v
            c = u
    return wp.vec4i(a, d1, c, d0)


@wp.func
def edge_exists(
    sorted_edge_keys: wp.array[wp.uint64],
    changed_edges: wp.array[wp.uint64],
    changed_mask: wp.int32,
    key_base: wp.uint64,
    i: wp.int32,
    j: wp.int32,
) -> wp.bool:
    # Is ``(i, j)`` an edge of the current triangulation? What the flips since the last sort made
    # of it (``refresh_flip_rows``), else whether that sort holds it. ``changed_mask < 0`` while the
    # sort is current.
    if changed_mask >= 0:
        state = edge_state(i, j, key_base, changed_edges, changed_mask)
        if state >= 0:
            return state == 1
    return binary_search_sorted_contains(sorted_edge_keys, pack_edge_key(i, j, key_base))


@wp.func
def flip_row_settled(
    round_state: wp.array[wp.int32], settled: wp.array[wp.int32], k: wp.int32
) -> wp.bool:
    # Whether row ``k``'s last verdict still holds: it was a final "no" (``settle_flip_row``) and
    # no commit has rewritten either of its faces since (a commit unsettles every row of the two
    # faces it rewrites, ``clear_moved_flip_rows``). A geometric predicate reads only the row's two
    # faces, the fixed positions and the region, so with neither face rewritten it would answer the
    # same: the rounds after a call's first re-test only the rows a flip touched.
    #
    # ``settled`` is ``_FlipTopology.settled``, a state a row. Nothing in it is filled: a round
    # before any commit of the loop (a zero flip total: the first, since a round that commits
    # nothing ends the loop) reads none of it and writes every row's state; a build inside the
    # loop clears the rows. Empty, nothing is settled.
    if settled.shape[0] == 0 or round_state[FLIP_TOTAL] == 0:
        return False
    return settled[k] != 0


@wp.func
def settle_flip_row(
    round_state: wp.array[wp.int32], settled: wp.array[wp.int32], wanted: wp.bool, k: wp.int32
) -> None:
    # Record row ``k``'s verdict for ``flip_row_settled``: settled when its geometric verdict is
    # "no", at the flip total this round started from plus one, any nonzero state; ``0``
    # otherwise. ``wanted`` is the verdict before ``admit_flip_quad``'s duplicate-edge guard: a row
    # the guard rejected stays unsettled, the guard being the one rejection a flip elsewhere can
    # lift (by removing the edge), while a "no" read off the row's two faces stands until a commit
    # rewrites one of them.
    if settled.shape[0] == 0:
        return
    settled[k] = wp.where(wanted, wp.int32(0), round_state[FLIP_TOTAL] + 1)


@wp.func
def _resolve_flip_quad_shape(
    faces: wp.array[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    unshared: wp.array2d[wp.int32],
    k: wp.int32,
    f0: wp.int32,
) -> tuple[wp.int32, wp.int32, wp.int32, wp.int32]:
    # Shared flip-candidate preamble: reject missing apexes, inconsistent winding and b == d.
    # Returns the unpacked ``(a, b, c, d)`` with a < 0 when not flippable, so every candidate
    # kernel opens with the same two lines. The duplicate-edge guard is not here: it is a search
    # over every edge key, where the caller's geometric test is a few loads that reject most rows
    # near a fixpoint, so it runs after that test, on the rows it wants (``admit_flip_quad``).
    a = wp.int32(-1)
    b = wp.int32(-1)
    c = wp.int32(-1)
    d = wp.int32(-1)
    d0 = unshared[k, 0]
    d1 = unshared[k, 1]
    if d0 >= 0 and d1 >= 0:
        quad = _resolve_flip_quad(faces, f0, adjacency_edges[k, 0], adjacency_edges[k, 1], d0, d1)
        if quad[0] >= 0 and quad[1] != quad[3]:
            a = quad[0]
            b = quad[1]
            c = quad[2]
            d = quad[3]
    return a, b, c, d


@wp.func
def admit_flip_quad(
    sorted_edge_keys: wp.array[wp.uint64],
    changed_edges: wp.array[wp.uint64],
    changed_mask: wp.int32,
    key_base: wp.uint64,
    k: wp.int32,
    a: wp.int32,
    b: wp.int32,
    c: wp.int32,
    d: wp.int32,
    out_quad: wp.array2d[wp.int32],
) -> wp.bool:
    # The duplicate-edge guard on a flip the caller's geometric test wants: whether the new
    # diagonal ``b-d`` is not yet an edge, and so the flip may proceed. An admitted quad is written
    # to ``out_quad[k]``, which claim and commit read only for rows whose ``out_flip`` is set. Both
    # tests are pure, so running this one second changes no row's verdict.
    if edge_exists(sorted_edge_keys, changed_edges, changed_mask, key_base, b, d):
        return False
    out_quad[k, 0] = a
    out_quad[k, 1] = b
    out_quad[k, 2] = c
    out_quad[k, 3] = d
    return True


@wp.func
def _resolve_flip_quad_in_region(
    faces: wp.array[wp.int32],
    adjacency: wp.array2d[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    unshared: wp.array2d[wp.int32],
    region_flags: wp.array[wp.int32],
    k: wp.int32,
) -> tuple[wp.int32, wp.int32, wp.int32, wp.int32]:
    # ``_resolve_flip_quad_shape`` plus the region test, folded into its ``a < 0`` contract: an
    # edge with either incident face outside the region is not flippable, for the same reason a
    # missing apex is not.
    #
    # Region-restricted rather than universal because two of the four candidate kernels have no
    # region to restrict to: ``valence_flip_candidates`` is whole-mesh by construction (its only
    # caller takes no ``region``) and ``incircle_flip_candidates`` triangulates a planar point set.
    # An empty ``region_flags`` (``None`` at launch) is the whole mesh.
    f0 = adjacency[k, 0]
    if region_flags.shape[0] > 0 and (region_flags[f0] == 0 or region_flags[adjacency[k, 1]] == 0):
        return wp.int32(-1), wp.int32(-1), wp.int32(-1), wp.int32(-1)
    return _resolve_flip_quad_shape(faces, adjacency_edges, unshared, k, f0)


@wp.func
def flip_quad_positions_d(
    vertices: wp.array[Any], a: wp.int32, b: wp.int32, c: wp.int32, d: wp.int32
) -> tuple[wp.vec3d, wp.vec3d, wp.vec3d, wp.vec3d]:
    # The four corners of a flip quad, promoted to ``float64``. Every flip predicate in this module
    # -- convexity, the Delone empty-circumcircle test, the segment distance -- runs in float64 on a
    # float32 vertex buffer, because they are *branches*: a lost digit changes a flip decision
    # rather than a printed number.
    return (
        to_vec3d(vertices[a]),
        to_vec3d(vertices[b]),
        to_vec3d(vertices[c]),
        to_vec3d(vertices[d]),
    )


@wp.func
def _delone_triangle_f32(
    p: wp.vec3, q: wp.vec3, r: wp.vec3
) -> tuple[wp.vec3, wp.float32, wp.float32, wp.float32]:
    # A triangle's edge cross product ``(q - p) x (r - p)`` (the orientation of ``triangle_normal``
    # at ``(p, q, r)``), its squared circumdiameter, the circumdiameter's relative error bound and
    # its condition ``kappa``; ``kappa`` is ``inf`` where ``_delone_verdict_filtered_f32`` must not
    # decide (a side outside the range gate, a degenerate or ill-conditioned triangle).
    e1 = q - p
    e2 = r - p
    l1 = wp.length_sq(e1)
    l2 = wp.length_sq(e2)
    l3 = wp.length_sq(r - q)
    cross = wp.cross(e1, e2)
    f = wp.length_sq(cross)
    lmax = wp.max(wp.max(l1, l2), l3)
    lmin = wp.min(wp.min(l1, l2), l3)
    kappa = float_inf(f)
    diameter_sq = wp.float32(0.0)
    error = wp.float32(0.0)
    if lmin >= DELONE_FILTER_MIN_SIDE_SQ and lmax <= DELONE_FILTER_MAX_SIDE_SQ and f > 0.0:
        kappa = wp.float32(1.01) * lmax / wp.sqrt(f)
        if kappa <= DELONE_FILTER_MAX_KAPPA:
            diameter_sq = l1 * l2 * l3 / f
            cross_error = DELONE_FILTER_CROSS * DELONE_FILTER_U * kappa
            error = (
                DELONE_FILTER_SIDES * DELONE_FILTER_U
                + wp.float32(2.7) * cross_error
                + DELONE_FILTER_F64 * kappa
            )
        else:
            kappa = float_inf(f)
    return cross, diameter_sq, error, kappa


@wp.func
def _filtered_not_pocket_f32(
    c1: wp.vec3, kappa1: wp.float32, c2: wp.vec3, kappa2: wp.float32
) -> wp.bool:
    # Whether the two faces' unit normals certainly meet at a cosine of at least
    # ``DELONE_CRITICAL_DOT``, as ``_delone_quadrangle_verdict_d``'s pocket test reads them in
    # ``float64``: not a pocket. ``False`` where ``float64`` must decide.
    # The two lengths apart, not ``sqrt(F1 F2)``: within the range gate each squared length is at
    # most ``1e24``, and their product would overflow (or underflow, at the gate's small end).
    cosine = wp.dot(c1, c2) / (wp.length(c1) * wp.length(c2))
    error = (
        DELONE_FILTER_COSINE * DELONE_FILTER_U * (wp.float32(1.0) + kappa1 + kappa2)
        + DELONE_FILTER_F64 * (kappa1 + kappa2)
        + wp.float32(1.0e-6)
    )
    return cosine - error > wp.float32(DELONE_CRITICAL_DOT)


@wp.func
def _delone_verdict_filtered_f32(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.int32:
    # ``_delone_quadrangle_verdict_d``'s answer where ``float32`` arithmetic with rigorous error
    # bounds proves it (the ``DELONE_FILTER_*`` derivation), ``DELONE_UNDECIDED`` elsewhere. It
    # decides only the common case: neither diagonal makes a pocket, and the two diagonals' Delone
    # metrics, each an interval holding the ``float64`` value, do not overlap. A keep needs the
    # ``a-c`` metric's interval wholly below the ``b-d`` one's (``DELONE_EPS`` only widens what
    # ``float64`` keeps); a flip needs it above by more than ``DELONE_EPS`` on either side. The
    # four triangles are the four normals' and, unoriented, the metrics'.
    c_abc, m_abc, r_abc, k_abc = _delone_triangle_f32(a, b, c)
    c_acd, m_acd, r_acd, k_acd = _delone_triangle_f32(a, c, d)
    c_abd, m_abd, r_abd, k_abd = _delone_triangle_f32(a, b, d)
    c_dbc, m_dbc, r_dbc, k_dbc = _delone_triangle_f32(d, b, c)
    if wp.max(wp.max(k_abc, k_acd), wp.max(k_abd, k_dbc)) > DELONE_FILTER_MAX_KAPPA:
        return DELONE_UNDECIDED
    if not _filtered_not_pocket_f32(c_abc, k_abc, c_acd, k_acd):
        return DELONE_UNDECIDED
    if not _filtered_not_pocket_f32(c_abd, k_abd, c_dbc, k_dbc):
        return DELONE_UNDECIDED
    # Each interval ``m (1 -+ 2 r)``, two ``float32`` roundings beyond ``r`` widened in too.
    slack = wp.float32(4.0) * DELONE_FILTER_U
    one = wp.float32(1.0)
    two = wp.float32(2.0)
    ac_low = wp.max(m_acd * (one - two * r_acd - slack), m_abc * (one - two * r_abc - slack))
    ac_high = wp.max(m_acd * (one + two * r_acd + slack), m_abc * (one + two * r_abc + slack))
    bd_low = wp.max(m_abd * (one - two * r_abd - slack), m_dbc * (one - two * r_dbc - slack))
    bd_high = wp.max(m_abd * (one + two * r_abd + slack), m_dbc * (one + two * r_dbc + slack))
    if ac_high < bd_low:
        return DELONE_KEEP
    margin = wp.float32(4.0e-7)
    if ac_low * (one - margin) > bd_high * (one + margin):
        return DELONE_FLIP_UNLESS_TURNED
    return DELONE_UNDECIDED


# ``_angle_pair_side_f32``'s margin on a ``float32`` dot product, in units of ``u``: each edge
# difference rounds once (``2 u`` on the products), the three-term dot accumulates ``3 u`` of
# ``sum |u_i v_i| <= |u| |v|``, so a dot is within ``5 u |u| |v|`` of its value; doubled.
DELONE_FILTER_ANGLE = wp.float32(10.0)


@wp.func
def _angle_pair_side_f32(
    u1: wp.vec3,
    v1: wp.vec3,
    q1: wp.float32,
    kappa1: wp.float32,
    u2: wp.vec3,
    v2: wp.vec3,
    q2: wp.float32,
    kappa2: wp.float32,
    margin: wp.float32,
) -> wp.int32:
    # Which side of pi the angles between ``u1, v1`` and between ``u2, v2``, each a triangle's,
    # certainly sum to in ``float32`` arithmetic with rigorous bounds: ``1`` below it, ``-1`` past
    # it, each with a sine of over ``margin`` to spare, ``0`` where the bounds do not say. ``q``
    # and ``kappa`` are the triangles' cross product lengths and conditions
    # (``_delone_triangle_f32``), within its gate.
    #
    # With each angle's dot ``p`` and cross length ``q`` (``|u| |v|`` times its cosine and sine),
    # ``p1 q2 + p2 q1`` is ``|u1| |v1| |u2| |v2|`` times the sine of the sum, positive exactly when
    # the sum is below pi. Each ``q`` has relative error ``DELONE_FILTER_CROSS u kappa``; each ``p``
    # is within ``DELONE_FILTER_ANGLE u |u| |v|``; the products' own roundings are folded into the
    # 1.25.
    p1 = wp.dot(u1, v1)
    p2 = wp.dot(u2, v2)
    sides1 = wp.length(u1) * wp.length(v1)
    sides2 = wp.length(u2) * wp.length(v2)
    total = p1 * q2 + p2 * q1
    bound = DELONE_FILTER_U * (
        wp.float32(1.25)
        * (
            DELONE_FILTER_ANGLE * (sides1 * q2 + sides2 * q1)
            + DELONE_FILTER_CROSS * (kappa2 * wp.abs(p1) * q2 + kappa1 * wp.abs(p2) * q1)
        )
        + wp.float32(4.0) * wp.abs(total)
    )
    bound += margin * sides1 * sides2
    if total > bound:
        return wp.int32(1)
    return wp.where(total < -bound, wp.int32(-1), wp.int32(0))


@wp.func
def _delone_angle_verdict_f32(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.int32:
    # ``_delone_angle_verdict_d``'s answer where ``float32`` proves it, ``DELONE_UNDECIDED``
    # elsewhere: the two faces certainly meet unfolded (``_filtered_not_pocket_f32``, so the verdict
    # never flips out of a pocket) and the angles at ``b`` and ``d``, opposite ``a-c``, certainly
    # sum below pi (a keep) or past it (a flip, where the two new faces certainly meet unfolded
    # too). The margin is ten times ``DELONE_ANGLE_EPS``.
    #
    # A proven flip's quad is certainly convex as well (``is_unfold_quadrangle_convex``): unfolded,
    # its angles at ``a`` and ``c`` make up two pi with those two, so they sum below pi, and each
    # stays below it by the other, at least about ``1 / kappa``.
    c_abc, _m_abc, _r_abc, k_abc = _delone_triangle_f32(a, b, c)
    c_acd, _m_acd, _r_acd, k_acd = _delone_triangle_f32(a, c, d)
    if wp.max(k_abc, k_acd) > DELONE_FILTER_MAX_KAPPA:
        return DELONE_UNDECIDED
    if not _filtered_not_pocket_f32(c_abc, k_abc, c_acd, k_acd):
        return DELONE_UNDECIDED
    side = _angle_pair_side_f32(
        a - b,
        c - b,
        wp.length(c_abc),
        k_abc,
        a - d,
        c - d,
        wp.length(c_acd),
        k_acd,
        wp.float32(1.0e-9),
    )
    if side > 0:
        return DELONE_KEEP
    if side == 0:
        return DELONE_UNDECIDED
    c_abd, _m_abd, _r_abd, k_abd = _delone_triangle_f32(a, b, d)
    c_dbc, _m_dbc, _r_dbc, k_dbc = _delone_triangle_f32(d, b, c)
    if wp.max(k_abd, k_dbc) > DELONE_FILTER_MAX_KAPPA:
        return DELONE_UNDECIDED
    if not _filtered_not_pocket_f32(c_abd, k_abd, c_dbc, k_dbc):
        return DELONE_UNDECIDED
    return DELONE_FLIP_UNLESS_TURNED


@wp.func
def _quad_convexity_f32(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.int32:
    # ``is_unfold_quadrangle_convex``'s ``float64`` answer where ``float32`` proves it: ``1``
    # convex, ``-1`` not, ``0`` undecided. Unfolded, the quad is convex exactly when its angles at
    # both ends of the diagonal ``a-c`` are below pi. The margin covers the ``float64`` test's own
    # error, whose cross product at ``c`` rounds against the quad's size: within the condition gate
    # a side is at least ``1 / kappa`` of that, so at most about ``3e-8`` of the two sides' product.
    c_abc, _m_abc, _r_abc, k_abc = _delone_triangle_f32(a, b, c)
    c_acd, _m_acd, _r_acd, k_acd = _delone_triangle_f32(a, c, d)
    if wp.max(k_abc, k_acd) > DELONE_FILTER_MAX_KAPPA:
        return wp.int32(0)
    q_abc = wp.length(c_abc)
    q_acd = wp.length(c_acd)
    margin = wp.float32(1.0e-6)
    ac = c - a
    ca = a - c
    at_a = _angle_pair_side_f32(b - a, ac, q_abc, k_abc, d - a, ac, q_acd, k_acd, margin)
    at_c = _angle_pair_side_f32(b - c, ca, q_abc, k_abc, d - c, ca, q_acd, k_acd, margin)
    return wp.min(at_a, at_c)


@wp.func
def flip_quad_is_convex(
    vertices: wp.array[wp.vec3], a: wp.int32, b: wp.int32, c: wp.int32, d: wp.int32
) -> wp.bool:
    # ``is_unfold_quadrangle_convex`` of a flip quad in ``float64``, which runs only where
    # ``float32`` does not prove the answer.
    convexity = _quad_convexity_f32(vertices[a], vertices[b], vertices[c], vertices[d])
    if convexity != 0:
        return convexity > 0
    ap, bp, cp, dp = flip_quad_positions_d(vertices, a, b, c, d)
    return is_unfold_quadrangle_convex(ap, bp, cp, dp)


@wp.func
def _delone_filtered_verdict(
    vertices: wp.array[wp.vec3],
    a: wp.int32,
    b: wp.int32,
    c: wp.int32,
    d: wp.int32,
    criterion: wp.int32,
) -> wp.int32:
    # What ``float32`` proves of quad ``(a, b, c, d)``'s verdict under ``criterion``:
    # ``DELONE_UNDECIDED`` where ``float64`` must decide.
    if criterion == DELONE_CRITERION_CIRCUMCIRCLE:
        return _delone_verdict_filtered_f32(vertices[a], vertices[b], vertices[c], vertices[d])
    return _delone_angle_verdict_f32(vertices[a], vertices[b], vertices[c], vertices[d])


@wp.func
def _delone_flip_wanted(
    vertices: wp.array[wp.vec3],
    a: wp.int32,
    b: wp.int32,
    c: wp.int32,
    d: wp.int32,
    filtered: wp.int32,
    max_angle_change: wp.float32,
    max_deviation_sq: wp.float32,
    critical_aspect: wp.float32,
    criterion: wp.int32,
) -> wp.bool:
    # The verdict on the resolved quad ``(a, b, c, d)`` under ``criterion``, given what
    # ``_delone_filtered_verdict`` proved of it, which is not a keep: ``float64`` decides what it
    # left undecided -- the same verdict either way. Only the verdict differs between the two
    # criteria: the gates and the convexity test after it are shared, and a flip the angle filter
    # proved has passed the last already.
    verdict = filtered
    ungated = max_deviation_sq >= F32_LARGE and wp.float64(max_angle_change) >= (
        NO_ANGLE_CHANGE_LIMIT
    )
    if ungated and criterion == DELONE_CRITERION_ANGLE and filtered == DELONE_FLIP_UNLESS_TURNED:
        return True
    ap, bp, cp, dp = flip_quad_positions_d(vertices, a, b, c, d)
    n_abc = triangle_normal(ap, bp, cp)
    n_acd = triangle_normal(ap, cp, dp)
    n_abd = triangle_normal(ap, bp, dp)
    n_dbc = triangle_normal(dp, bp, cp)
    if verdict == DELONE_UNDECIDED:
        if criterion == DELONE_CRITERION_CIRCUMCIRCLE:
            verdict = _delone_quadrangle_verdict_d(ap, bp, cp, dp, n_abc, n_acd, n_abd, n_dbc)
        else:
            verdict = _delone_angle_verdict_d(ap, bp, cp, dp, n_abc, n_acd, n_abd, n_dbc)
    # The gates below are pure tests a flip must pass, so they run after the verdict, only for a
    # flip it wants: the same mask in any order.
    if verdict == DELONE_KEEP:
        return False
    if verdict == DELONE_FLIP_UNLESS_TURNED:
        angle = wp.float64(max_angle_change)
        if critical_aspect < F32_LARGE and angle < NO_ANGLE_CHANGE_LIMIT:
            max_aspect = wp.max(
                triangle_aspect_ratio(ap, cp, dp), triangle_aspect_ratio(cp, ap, bp)
            )
            if max_aspect > wp.float64(critical_aspect):
                angle = NO_ANGLE_CHANGE_LIMIT
        if angle < NO_ANGLE_CHANGE_LIMIT:
            old_angle = dihedral_angle(n_abd, n_dbc, dp - bp)
            new_angle = dihedral_angle(n_abc, n_acd, ap - cp)
            if wp.abs(old_angle - new_angle) > angle:
                return False
    if max_deviation_sq < F32_LARGE:
        if segment_segment_distance_sq(ap, cp, bp, dp) > wp.float64(max_deviation_sq):
            return False
    return is_unfold_quadrangle_convex(ap, bp, cp, dp)


@wp.kernel
def mark_region_face_vertices(
    faces: wp.array[wp.int32], region_flags: wp.array[wp.int32], out_mask: wp.array[wp.bool]
) -> None:
    # The corners of the flip region's faces, in a zeroed per-vertex mask: the vertices whose
    # faces a region-scoped flip loop keeps (``remesh._flip_region``). Racing writers all store
    # ``True``.
    f = wp.int32(wp.tid())
    if region_flags[f] == 0:
        return
    a, b, c = corner_triple(faces, f)
    out_mask[a] = True
    out_mask[b] = True
    out_mask[c] = True


@wp.kernel
def gather_ring_faces(
    faces: wp.array[wp.int32],
    region_flags: wp.array[wp.int32],
    index: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_flags: wp.array[wp.int32],
) -> None:
    # Face ``index[i]``'s corners and region flag as face ``i`` of the scoped flip loop's face
    # buffer. ``scatter_ring_faces`` writes the corners back.
    i = wp.int32(wp.tid())
    f = index[i]
    a, b, c = corner_triple(faces, f)
    write_corner_triple(out_faces, i, a, b, c)
    out_flags[i] = region_flags[f]


@wp.kernel
def scatter_ring_faces(
    ring_faces: wp.array[wp.int32], index: wp.array[wp.int32], out_faces: wp.array[wp.int32]
) -> None:
    # ``gather_ring_faces`` inverted, after the scoped loop flipped some of them.
    i = wp.int32(wp.tid())
    a, b, c = corner_triple(ring_faces, i)
    write_corner_triple(out_faces, index[i], a, b, c)


@wp.func
def _open_delone_row(
    round_state: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    adjacency: wp.array2d[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    unshared: wp.array2d[wp.int32],
    region_flags: wp.array[wp.int32],
    criterion: wp.int32,
    carried_flags: wp.array[wp.int32],
    k: wp.int32,
    settled: wp.array[wp.int32],
    out_flip: wp.array[wp.bool],
) -> tuple[wp.vec4i, wp.int32]:
    # The part of row ``k``'s Delone test that needs no ``float64``: the row's quad
    # ``(a, b, c, d)`` and its filtered verdict where ``_decide_delone_row`` must decide, ``a < 0``
    # where the row is settled, cannot flip or certainly keeps its diagonal, its state and
    # ``out_flip`` then written.
    #
    # ``carried_flags`` is the region flags as the split before this loop left them, read below;
    # ``None`` (empty) for a loop no such split precedes.
    closed = wp.vec4i(-1, -1, -1, -1)
    if flip_round_idle(round_state):
        return closed, DELONE_KEEP
    out_flip[k] = wp.bool(False)
    if flip_row_settled(round_state, settled, k):
        return closed, DELONE_KEEP
    # Row ``k``'s verdict was settled before this flip loop began when, in its first round (a zero
    # flip total), both its faces carry ``REGION_FLIP_SETTLED`` in ``carried_flags``. Such a face is
    # one the split before this loop left unchanged, every row of which was a final "no" when the
    # last loop ended, so the row is the same edge between the same two faces, apexes, positions
    # and region, and its verdict stands. Empty, nothing is carried.
    if carried_flags.shape[0] > 0 and round_state[FLIP_TOTAL] == 0:
        if (carried_flags[adjacency[k, 0]] & REGION_FLIP_SETTLED) != 0 and (
            carried_flags[adjacency[k, 1]] & REGION_FLIP_SETTLED
        ) != 0:
            settle_flip_row(round_state, settled, wp.bool(False), k)
            return closed, DELONE_KEEP
    a, b, c, d = _resolve_flip_quad_in_region(
        faces, adjacency, adjacency_edges, unshared, region_flags, k
    )
    filtered = DELONE_KEEP
    if a >= 0:
        filtered = _delone_filtered_verdict(vertices, a, b, c, d, criterion)
    if filtered == DELONE_KEEP:
        settle_flip_row(round_state, settled, wp.bool(False), k)
        return closed, DELONE_KEEP
    return wp.vec4i(a, b, c, d), filtered


@wp.func
def _decide_delone_row(
    round_state: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    sorted_edge_keys: wp.array[wp.uint64],
    changed_edges: wp.array[wp.uint64],
    changed_mask: wp.int32,
    key_base: wp.uint64,
    max_angle_change: wp.float32,
    max_deviation_sq: wp.float32,
    critical_aspect: wp.float32,
    criterion: wp.int32,
    k: wp.int32,
    quad: wp.vec4i,
    filtered: wp.int32,
    settled: wp.array[wp.int32],
    out_flip: wp.array[wp.bool],
    out_quad: wp.array2d[wp.int32],
):
    # Finish the row ``_open_delone_row`` left open, in ``float64``.
    a = quad[0]
    b = quad[1]
    c = quad[2]
    d = quad[3]
    wanted = _delone_flip_wanted(
        vertices,
        a,
        b,
        c,
        d,
        filtered,
        max_angle_change,
        max_deviation_sq,
        critical_aspect,
        criterion,
    )
    if wanted:
        out_flip[k] = admit_flip_quad(
            sorted_edge_keys, changed_edges, changed_mask, key_base, k, a, b, c, d, out_quad
        )
    settle_flip_row(round_state, settled, wanted, k)


@wp.kernel
def delone_flip_candidates(
    round_state: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    adjacency: wp.array2d[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    unshared: wp.array2d[wp.int32],
    region_flags: wp.array[wp.int32],
    sorted_edge_keys: wp.array[wp.uint64],
    changed_edges: wp.array[wp.uint64],
    changed_mask: wp.int32,
    key_base: wp.uint64,
    max_angle_change: wp.float32,
    max_deviation_sq: wp.float32,
    critical_aspect: wp.float32,
    criterion: wp.int32,
    carried_flags: wp.array[wp.int32],
    settled: wp.array[wp.int32],
    out_flip: wp.array[wp.bool],
    out_quad: wp.array2d[wp.int32],
) -> None:
    # A row a thread, decided in place: the CPU's form, and the small loops' on CUDA.
    # ``list_delone_flip_rows`` and ``decide_delone_flip_rows`` do the same in two launches.
    k = wp.int32(wp.tid())
    quad, filtered = _open_delone_row(
        round_state,
        vertices,
        faces,
        adjacency,
        adjacency_edges,
        unshared,
        region_flags,
        criterion,
        carried_flags,
        k,
        settled,
        out_flip,
    )
    if quad[0] >= 0:
        _decide_delone_row(
            round_state,
            vertices,
            sorted_edge_keys,
            changed_edges,
            changed_mask,
            key_base,
            max_angle_change,
            max_deviation_sq,
            critical_aspect,
            criterion,
            k,
            quad,
            filtered,
            settled,
            out_flip,
            out_quad,
        )


@wp.kernel
def list_delone_flip_rows(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    adjacency: wp.array2d[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    unshared: wp.array2d[wp.int32],
    region_flags: wp.array[wp.int32],
    criterion: wp.int32,
    carried_flags: wp.array[wp.int32],
    round_state: wp.array[wp.int32],
    settled: wp.array[wp.int32],
    out_flip: wp.array[wp.bool],
    out_listed: wp.array[wp.int32],
) -> None:
    # ``delone_flip_candidates``' ``float32`` part, the rows it leaves open listed for
    # ``decide_delone_flip_rows``. A warp takes as long over one such row as over 32, and they are
    # few but everywhere: 17 % of the rows and 96 % of the warps in a scan's first round, 2-5 % and
    # 50-77 % in its second.
    k = wp.int32(wp.tid())
    quad, _filtered = _open_delone_row(
        round_state,
        vertices,
        faces,
        adjacency,
        adjacency_edges,
        unshared,
        region_flags,
        criterion,
        carried_flags,
        k,
        settled,
        out_flip,
    )
    is_open = wp.where(quad[0] >= 0, wp.int32(1), wp.int32(0))
    slot = append_block_slots(round_state, FLIP_LISTED, is_open)
    if is_open != 0:
        out_listed[slot] = k


@wp.kernel
def decide_delone_flip_rows(
    round_state: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    adjacency: wp.array2d[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    unshared: wp.array2d[wp.int32],
    sorted_edge_keys: wp.array[wp.uint64],
    changed_edges: wp.array[wp.uint64],
    changed_mask: wp.int32,
    key_base: wp.uint64,
    max_angle_change: wp.float32,
    max_deviation_sq: wp.float32,
    critical_aspect: wp.float32,
    criterion: wp.int32,
    listed: wp.array[wp.int32],
    settled: wp.array[wp.int32],
    out_flip: wp.array[wp.bool],
    out_quad: wp.array2d[wp.int32],
) -> None:
    # The rows ``list_delone_flip_rows`` listed, a thread each; launched over every row, since the
    # count stays on the device. What the listing formed of a row is formed again here: a few
    # ``float32`` operations beside the ``float64`` that decides it.
    i = wp.int32(wp.tid())
    if i >= round_state[FLIP_LISTED]:
        return
    k = listed[i]
    a, b, c, d = _resolve_flip_quad_shape(faces, adjacency_edges, unshared, k, adjacency[k, 0])
    _decide_delone_row(
        round_state,
        vertices,
        sorted_edge_keys,
        changed_edges,
        changed_mask,
        key_base,
        max_angle_change,
        max_deviation_sq,
        critical_aspect,
        criterion,
        k,
        wp.vec4i(a, b, c, d),
        _delone_filtered_verdict(vertices, a, b, c, d, criterion),
        settled,
        out_flip,
        out_quad,
    )


@wp.func
def _incircle_flip_wanted(
    points: wp.array[wp.vec2], a: wp.int32, b: wp.int32, c: wp.int32, d: wp.int32
) -> wp.bool:
    # ``incircle_flip_candidates``' verdict on the resolved quad: the ``float64`` one, which runs
    # only where ``float32`` does not prove it. Post-flip triangles (a, b, d) and (d, b, c) must
    # both be positively oriented (convex quad); then, f0 = (a, c, d) being CCW, flip iff the
    # opposite apex b lies inside its circumcircle: the incircle determinant is positive.
    pa = points[a]
    pb = points[b]
    pc = points[c]
    pd = points[d]
    turn_a = orient2d_certified_f32(pa, pb, pd)
    turn_c = orient2d_certified_f32(pd, pb, pc)
    if turn_a < 0 or turn_c < 0:
        return False
    inside = incircle_certified_f32(pa, pc, pd, pb)
    if inside < 0:
        return False
    if turn_a > 0 and turn_c > 0 and inside > 0:
        return True
    ap = to_vec2d(pa)
    bp = to_vec2d(pb)
    cp = to_vec2d(pc)
    dp = to_vec2d(pd)
    if orient2d(ap, bp, dp) <= wp.float64(0.0) or orient2d(dp, bp, cp) <= wp.float64(0.0):
        return False
    # Kept expanded in components (as in ``predicates.orient2d``) because the term order is what
    # makes the sign reliable near cocircularity; only the squared radii go through ``length_sq``.
    ab = ap - bp
    cb = cp - bp
    db = dp - bp
    a2 = wp.length_sq(ab)
    c2 = wp.length_sq(cb)
    d2 = wp.length_sq(db)
    incircle = (
        ab[0] * (cb[1] * d2 - c2 * db[1])
        - ab[1] * (cb[0] * d2 - c2 * db[0])
        + a2 * (cb[0] * db[1] - cb[1] * db[0])
    )
    return incircle > wp.float64(0.0)


@wp.kernel
def incircle_flip_candidates(
    round_state: wp.array[wp.int32],
    points: wp.array[wp.vec2],
    faces: wp.array[wp.int32],
    adjacency: wp.array2d[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    unshared: wp.array2d[wp.int32],
    sorted_edge_keys: wp.array[wp.uint64],
    changed_edges: wp.array[wp.uint64],
    changed_mask: wp.int32,
    key_base: wp.uint64,
    settled: wp.array[wp.int32],
    out_flip: wp.array[wp.bool],
    out_quad: wp.array2d[wp.int32],
) -> None:
    k = wp.int32(wp.tid())
    if flip_round_idle(round_state):
        return
    out_flip[k] = wp.bool(False)
    if flip_row_settled(round_state, settled, k):
        return
    f0 = adjacency[k, 0]
    a, b, c, d = _resolve_flip_quad_shape(faces, adjacency_edges, unshared, k, f0)
    wanted = wp.bool(False)
    admitted = wp.bool(False)
    if a >= 0:
        wanted = _incircle_flip_wanted(points, a, b, c, d)
        if wanted:
            admitted = admit_flip_quad(
                sorted_edge_keys, changed_edges, changed_mask, key_base, k, a, b, c, d, out_quad
            )
    out_flip[k] = admitted
    settle_flip_row(round_state, settled, wanted, k)


@wp.func
def flip_priority(
    adjacency_edges: wp.array2d[wp.int32], key_base: wp.uint64, k: wp.int32
) -> wp.uint64:
    # A candidate's rank in the independent-set claims: its edge's key. Interior-edge keys are
    # distinct, and a regroup emits the rows in ascending key order, so the smallest key is the
    # smallest row index there -- the claims pick the same winners whether or not the rows have
    # been regrouped since, which is what lets the flip loop keep its rows across rounds.
    return pack_edge_key(adjacency_edges[k, 0], adjacency_edges[k, 1], key_base)


@wp.func
def claim_flips_at(
    flip: wp.array[wp.bool],
    quad: wp.array2d[wp.int32],
    adjacency: wp.array2d[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    edge_claim_mask: wp.int32,
    vertex_names: wp.array[wp.int32],
    key_base: wp.uint64,
    k: wp.int32,
    out_face_claim: wp.array[wp.uint64],
    out_edge_claim: wp.array[wp.uint64],
):
    # Row ``k``'s claim on both its faces and its new diagonal's slot. Shared by ``claim_flips`` (a
    # thread a row) and ``claim_and_commit_flips`` (the CPU's one thread).
    if not flip[k]:
        return
    priority = flip_priority(adjacency_edges, key_base, k)
    wp.atomic_min(out_face_claim, adjacency[k, 0], priority)
    wp.atomic_min(out_face_claim, adjacency[k, 1], priority)
    wp.atomic_min(
        out_edge_claim,
        new_diagonal_claim_slot(quad, key_base, edge_claim_mask, vertex_names, k),
        priority,
    )


@wp.kernel
def claim_flips(
    flip: wp.array[wp.bool],
    quad: wp.array2d[wp.int32],
    adjacency: wp.array2d[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    edge_claim_mask: wp.int32,
    vertex_names: wp.array[wp.int32],
    key_base: wp.uint64,
    out_face_claim: wp.array[wp.uint64],
    out_edge_claim: wp.array[wp.uint64],
) -> None:
    # ``claim_flips_at`` a thread a row.
    k = wp.int32(wp.tid())
    claim_flips_at(
        flip,
        quad,
        adjacency,
        adjacency_edges,
        edge_claim_mask,
        vertex_names,
        key_base,
        k,
        out_face_claim,
        out_edge_claim,
    )


@wp.func
def write_flipped_quad(
    out_faces: wp.array[wp.int32],
    f0: wp.int32,
    f1: wp.int32,
    a: wp.int32,
    b: wp.int32,
    c: wp.int32,
    d: wp.int32,
) -> None:
    # Rewrite the two faces of a flipped quad ``(a, b, c, d)``: the new diagonal is b-d, so the
    # faces become ``(a, b, d)`` and ``(c, d, b)``, which is the pair that preserves the original
    # winding.
    #
    # One winding convention, named once rather than spelled out by each of the two kernels that
    # commits a flip (the extrinsic ``commit_flips`` and the intrinsic ``commit_intrinsic_flips``).
    # A duplicated *decision* rather than duplicated arithmetic: a permuted copy still writes two
    # well-formed triangles covering the same quad, so the mesh stays manifold and only its
    # orientation quietly inverts along the flipped edges.
    write_corner_triple(out_faces, f0, a, b, d)
    write_corner_triple(out_faces, f1, c, d, b)


@wp.func
def local_directed_edge(
    faces: wp.array[wp.int32], f: wp.int32, u: wp.int32, v: wp.int32
) -> wp.int32:
    # The corner ``j`` of face ``f`` whose halfedge runs ``u -> v`` (``faces[3f + j] == u`` and the
    # next corner is ``v``), or ``-1``.
    j = wp.int32(-1)
    for k in range(3):
        a, b = halfedge_endpoints(faces, f * 3 + k)
        if a == u and b == v:
            j = k
    return j


@wp.func
def move_row_halfedge(
    row_halfedges: wp.array2d[wp.int32], row: wp.int32, old: wp.int32, new: wp.int32
) -> None:
    # Repoint interior-edge row ``row``'s halfedge ``old`` at ``new``. Race-free across a commit
    # launch: a row's two halfedges lie in two different faces, each face belongs to at most one
    # committing flip, and a flip only ever writes the column holding a halfedge of its own face --
    # the other column never equals ``old``, whatever the other flip is writing into it.
    if row < 0:
        return
    if row_halfedges[row, 0] == old:
        row_halfedges[row, 0] = new
    else:
        row_halfedges[row, 1] = new


@wp.func
def clear_moved_flip_rows(
    settled: wp.array[wp.int32],
    k: wp.int32,
    row_ab: wp.int32,
    row_da: wp.int32,
    row_cd: wp.int32,
    row_bc: wp.int32,
) -> None:
    # Unsettle the rows a flip moved: its own and its quad's four sides (``-1`` for a side with no
    # row), every row with a halfedge in the two faces it rewrote, whose verdicts and tables no
    # longer stand (``flip_row_settled``, ``flip_row_moved``). Two flips sharing a side write the
    # same zero. Empty, nothing is cleared.
    if settled.shape[0] == 0:
        return
    settled[k] = wp.int32(0)
    if row_ab >= 0:
        settled[row_ab] = wp.int32(0)
    if row_da >= 0:
        settled[row_da] = wp.int32(0)
    if row_cd >= 0:
        settled[row_cd] = wp.int32(0)
    if row_bc >= 0:
        settled[row_bc] = wp.int32(0)


@wp.func
def commit_flips_at(
    flip: wp.array[wp.bool],
    quad: wp.array2d[wp.int32],
    adjacency: wp.array2d[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    face_claim: wp.array[wp.uint64],
    edge_claim: wp.array[wp.uint64],
    edge_claim_mask: wp.int32,
    vertex_names: wp.array[wp.int32],
    key_base: wp.uint64,
    row_halfedges: wp.array2d[wp.int32],
    halfedge_row: wp.array[wp.int32],
    valence: wp.array[wp.int32],
    k: wp.int32,
    settled: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
):
    # Commit the winning flips, and keep the loop's state describing the new faces: the halfedge
    # <-> row maps every build keeps (so ``refresh_flip_rows`` can rebuild every row without a
    # regroup) and, when given, the vertex valences the diagonal moves between. The new diagonal is
    # not yet an edge, or the candidate guard would have rejected the flip, and the edge claim
    # stops two flips creating it.
    #
    # The quad is ``(a, b, c, d)`` with ``f0`` traversing ``a -> c`` and apex ``d``, ``f1``
    # traversing ``c -> a`` and apex ``b`` (``_resolve_flip_quad``); ``write_flipped_quad`` turns
    # them into ``(a, b, d)`` and ``(c, d, b)``. Each side edge keeps its row but changes halfedge:
    # ``a-b`` and ``b-c`` were ``f1``'s, ``c-d`` and ``d-a`` ``f0``'s, and afterwards ``a-b`` and
    # ``d-a`` are ``f0``'s, ``c-d`` and ``b-c`` ``f1``'s. Shared by ``commit_flips`` (a thread a
    # row) and ``claim_and_commit_flips``. The rows it moves are unsettled
    # (``clear_moved_flip_rows``).
    #
    # A row commits only when it won every claim ``claim_flips`` wrote: both its faces and the
    # hashed slot of the new diagonal it would create.
    if not flip[k]:
        return
    f0 = adjacency[k, 0]
    f1 = adjacency[k, 1]
    priority = flip_priority(adjacency_edges, key_base, k)
    if face_claim[f0] != priority or face_claim[f1] != priority:
        return
    if (
        edge_claim[new_diagonal_claim_slot(quad, key_base, edge_claim_mask, vertex_names, k)]
        != priority
    ):
        return
    a = quad[k, 0]
    b = quad[k, 1]
    c = quad[k, 2]
    d = quad[k, 3]
    if halfedge_row.shape[0] == 0:
        # No halfedge maps to keep: the caller regroups, which clears the rows' states.
        write_flipped_quad(out_faces, f0, f1, a, b, c, d)
        append_slot(out_count, 0)
        return
    j = local_directed_edge(out_faces, f0, a, c)
    i = local_directed_edge(out_faces, f1, c, a)
    old_cd = f0 * 3 + (j + 1) % 3
    old_da = f0 * 3 + (j + 2) % 3
    old_ab = f1 * 3 + (i + 1) % 3
    old_bc = f1 * 3 + (i + 2) % 3
    row_cd = halfedge_row[old_cd]
    row_da = halfedge_row[old_da]
    row_ab = halfedge_row[old_ab]
    row_bc = halfedge_row[old_bc]

    write_flipped_quad(out_faces, f0, f1, a, b, c, d)
    # (a, b, d): a->b, b->d, d->a;  (c, d, b): c->d, d->b, b->c.
    halfedge_row[f0 * 3 + 0] = row_ab
    halfedge_row[f0 * 3 + 1] = k
    halfedge_row[f0 * 3 + 2] = row_da
    halfedge_row[f1 * 3 + 0] = row_cd
    halfedge_row[f1 * 3 + 1] = k
    halfedge_row[f1 * 3 + 2] = row_bc
    row_halfedges[k, 0] = f0 * 3 + 1
    row_halfedges[k, 1] = f1 * 3 + 1
    move_row_halfedge(row_halfedges, row_ab, old_ab, f0 * 3 + 0)
    move_row_halfedge(row_halfedges, row_da, old_da, f0 * 3 + 2)
    move_row_halfedge(row_halfedges, row_cd, old_cd, f1 * 3 + 0)
    move_row_halfedge(row_halfedges, row_bc, old_bc, f1 * 3 + 2)

    # ``valence`` is passed as ``None`` (a null descriptor, shape 0) when the loop tracks none.
    if valence.shape[0] > 0:
        wp.atomic_sub(valence, a, 1)
        wp.atomic_sub(valence, c, 1)
        wp.atomic_add(valence, b, 1)
        wp.atomic_add(valence, d, 1)
    clear_moved_flip_rows(settled, k, row_ab, row_da, row_cd, row_bc)
    append_slot(out_count, 0)


@wp.kernel
def commit_flips(
    flip: wp.array[wp.bool],
    quad: wp.array2d[wp.int32],
    adjacency: wp.array2d[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    face_claim: wp.array[wp.uint64],
    edge_claim: wp.array[wp.uint64],
    edge_claim_mask: wp.int32,
    vertex_names: wp.array[wp.int32],
    key_base: wp.uint64,
    row_halfedges: wp.array2d[wp.int32],
    halfedge_row: wp.array[wp.int32],
    valence: wp.array[wp.int32],
    settled: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
) -> None:
    # ``commit_flips_at`` a thread a row. Thread 0 also empties the round's list of rows for the
    # next (``FLIP_LISTED``), which nothing reads once the candidates are marked.
    k = wp.int32(wp.tid())
    if k == 0:
        out_count[FLIP_LISTED] = 0
    commit_flips_at(
        flip,
        quad,
        adjacency,
        adjacency_edges,
        face_claim,
        edge_claim,
        edge_claim_mask,
        vertex_names,
        key_base,
        row_halfedges,
        halfedge_row,
        valence,
        k,
        settled,
        out_faces,
        out_count,
    )


@wp.kernel
def claim_and_commit_flips(
    flip: wp.array[wp.bool],
    quad: wp.array2d[wp.int32],
    adjacency: wp.array2d[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    edge_claim_mask: wp.int32,
    vertex_names: wp.array[wp.int32],
    key_base: wp.uint64,
    rows: wp.int32,
    face_claim: wp.array[wp.uint64],
    edge_claim: wp.array[wp.uint64],
    row_halfedges: wp.array2d[wp.int32],
    halfedge_row: wp.array[wp.int32],
    valence: wp.array[wp.int32],
    settled: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
) -> None:
    # dim=1. ``claim_flips`` then ``commit_flips`` by one thread, each walking the rows in index
    # order: the CPU engine. The CPU device runs a launch's threads in turn, so the two launches
    # bought it no parallelism; this is the same steps in the same order, in one launch over the
    # first ``rows`` rows.
    for k in range(rows):
        claim_flips_at(
            flip,
            quad,
            adjacency,
            adjacency_edges,
            edge_claim_mask,
            vertex_names,
            key_base,
            k,
            face_claim,
            edge_claim,
        )
    for k in range(rows):
        commit_flips_at(
            flip,
            quad,
            adjacency,
            adjacency_edges,
            face_claim,
            edge_claim,
            edge_claim_mask,
            vertex_names,
            key_base,
            row_halfedges,
            halfedge_row,
            valence,
            k,
            settled,
            out_faces,
            out_count,
        )


# ===========================================================================
# Isotropic explicit remeshing (Botsch-Kobbelt split/collapse/flip/smooth/reproject)
#
# Split reuses subdivide_to_size. The kernels below add: feature/boundary classification
# (per-vertex FREE/CREASE/CORNER codes), a parallel edge-collapse primitive with full 1-ring
# locking + link-condition guard, valence-driven edge flips, tangential Laplacian smoothing, and
# reprojection of free vertices onto the original surface.
# ===========================================================================
FREE_VERTEX = wp.int32(0)
CREASE_VERTEX = wp.int32(1)
CORNER_VERTEX = wp.int32(2)

# What ``collapse_survivor`` decided about where the merged vertex may go.
COLLAPSE_REJECTED = wp.int32(0)  # the edge must not collapse at all
COLLAPSE_PINNED = wp.int32(1)  # the survivor keeps its own position
COLLAPSE_FREE = wp.int32(2)  # the caller places it -- midpoint, or a quadric optimum


@wp.func
def finalize_vertex_codes(feature_count: wp.int32) -> wp.int32:
    # A vertex's code from its incident feature-edge count. ``fill_edge_topology`` stores
    # only the counts, and every reader applies this as it loads one, so no pass rewrites the table.
    # 0 feature edges -> FREE; exactly 2 -> CREASE (on a smooth feature/boundary line);
    # anything else (1 = feature endpoint, >=3 = junction) -> CORNER (frozen).
    code = CORNER_VERTEX
    if feature_count == 0:
        code = FREE_VERTEX
    elif feature_count == 2:
        code = CREASE_VERTEX
    return code


@wp.func
def collapse_survivor(
    feature_count: wp.array[wp.int32], u: wp.int32, v: wp.int32, is_boundary: wp.bool
) -> tuple[wp.int32, wp.int32, wp.int32]:
    # Which endpoint of edge ``(u, v)`` survives the collapse, which one is removed, and whether
    # the survivor's position is pinned or free -- the feature rule alone, with no geometry in it.
    #
    # One rule, two decimators: ``collapse_candidates`` and ``quadric_collapse_candidates`` differ
    # only in what they do with ``COLLAPSE_FREE`` -- one takes the midpoint, the other minimizes the
    # summed quadric.
    cu = finalize_vertex_codes(feature_count[u])
    cv = finalize_vertex_codes(feature_count[v])
    if cu == CORNER_VERTEX and cv == CORNER_VERTEX:
        # Two corners: the edge between two fixed points cannot shorten.
        return u, v, COLLAPSE_REJECTED
    if cu >= CREASE_VERTEX and cv >= CREASE_VERTEX:
        # Two feature vertices: collapse only along a boundary edge, and only when both are plain
        # creases. When that holds neither endpoint is preferred, so the placement stays free.
        if not (is_boundary and cu == CREASE_VERTEX and cv == CREASE_VERTEX):
            return u, v, COLLAPSE_REJECTED
        return u, v, COLLAPSE_FREE
    if cu >= CREASE_VERTEX:
        return u, v, COLLAPSE_PINNED
    if cv >= CREASE_VERTEX:
        return v, u, COLLAPSE_PINNED
    return u, v, COLLAPSE_FREE


@wp.func
def is_feature_edge(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    edge_face_count: wp.array[wp.int32],
    edge_faces: wp.array2d[wp.int32],
    e: wp.int32,
    feature_angle: wp.float32,
) -> wp.bool:
    # Is unique edge ``e`` a feature edge: a boundary edge, or an interior one whose two faces meet
    # at more than ``feature_angle``? The decision rule behind every FREE / CREASE / CORNER code,
    # shared by ``fill_edge_topology`` and the quadric pass's ``count_pass_edges``.
    count = edge_face_count[e]
    feature = count == 1
    if count == 2:
        # ``edge_faces``' two columns arrive in atomic order on CUDA; ``face_pair_angle`` reads
        # them lower face first, so a pair at the threshold is decided the same way every run.
        feature = (
            face_pair_angle(vertices, faces, edge_faces[e, 0], edge_faces[e, 1]) > feature_angle
        )
    return feature


# ``isotropic_remesh``'s per-grouping topology, in one count, one scan and one fill
# (``remesh._edge_incidence``): the edge incidence, the vertex rings, the vertex-face rows and the
# feature counts every collapse pass and every smoothing pass read, which were three separately
# counted, scanned and filled builds (``graph.edges_to_neighbor_lists_from_counts``,
# ``adjacency.vertex_face_adjacency_from_counts`` and a feature-count scatter). The two
# CSRs share one count buffer ``[degree (n_vertices) | corners (n_vertices)]``, one inclusive scan
# behind a leading zero and one column buffer ``[ring entries (2 m) | face entries (3 n_faces)]``,
# so the vertex-face offsets are the scan's upper half read straight into the shared columns --
# the layout ``_DecimationBuffers`` builds for the quadric pass. Rows are in arrival order: every
# reader counts, exits on a hit or takes a minimum over a whole row (the link condition, the band
# walks, the ring locks, both fold vetoes), and the deterministic smoothing ring sorts its rows.
#
# ``remesh._CollapseBuffers`` runs the same launches at fixed widths, the collapse loop's entry
# sizes, and keeps the live sizes in a ``state`` buffer: every kernel that takes ``state`` stops at
# the live prefix it reads there, and one launched with an empty one runs over its whole arrays.
# Slots: the pass's unique edges (``emit_edge_topology``), the live vertices and faces (which
# ``compact_surviving_faces`` overwrites with the next pass's, in its ``out_totals`` order), and
# the pass's commits (zeroed by ``collapse_candidates``), and whether the edge buckets would not do
# (``emit_bucketed_edge_topology``).
COLLAPSE_PASS_EDGES = wp.int32(0)
COLLAPSE_PASS_VERTICES = wp.int32(1)
COLLAPSE_PASS_FACES = wp.int32(2)
COLLAPSE_PASS_COMMITS = wp.int32(3)
COLLAPSE_PASS_UNFIT = wp.int32(4)
COLLAPSE_PASS_STATE_SIZE = 5


@wp.func
def count_corner_topology(
    c: wp.int32,
    e: wp.int32,
    faces: wp.array[wp.int32],
    out_edge_face_count: wp.array[wp.int32],
    out_edge_faces: wp.array2d[wp.int32],
    out_counts: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
) -> wp.int32:
    # Corner ``c`` of unique edge ``e``, over zeroed counts: its face onto the edge
    # (``scatter.append_to_pair_slot``, whose arrival slot it returns) and the corner onto its
    # vertex's face count. Corner 0 writes the scan's leading zero.
    n_vertices = out_counts.shape[0] // 2
    slot = append_to_pair_slot(e, c // 3, out_edge_face_count, out_edge_faces)
    wp.atomic_add(out_counts, n_vertices + faces[c], 1)
    if c == 0:
        out_offsets[0] = 0
    return slot


@wp.func
def count_edge_degrees(out_counts: wp.array[wp.int32], u: wp.int32, v: wp.int32) -> None:
    # A unique edge onto both endpoints' ring degrees, once per edge.
    wp.atomic_add(out_counts, u, 1)
    wp.atomic_add(out_counts, v, 1)


@wp.func
def count_edge_topology_at(
    inverse: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    ring: wp.int32,
    c: wp.int32,
    out_edge_face_count: wp.array[wp.int32],
    out_edge_faces: wp.array2d[wp.int32],
    out_counts: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
):
    # One thread per corner of a grouping the caller holds (``count_corner_topology``), and --
    # with ``ring`` (warp-uniform) -- the edge onto both endpoints' degrees, by the one corner that
    # drew the edge's first slot. ``emit_edge_topology`` is the same count fused into the emit of a
    # grouping it builds: the two differ only in where the edge comes from and which corner counts
    # its degrees.
    e = inverse[c]
    slot = count_corner_topology(
        c, e, faces, out_edge_face_count, out_edge_faces, out_counts, out_offsets
    )
    if ring != 0 and slot == 0:
        count_edge_degrees(out_counts, unique_edges[e, 0], unique_edges[e, 1])


@wp.kernel
def count_edge_topology(
    inverse: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    ring: wp.int32,
    out_edge_face_count: wp.array[wp.int32],
    out_edge_faces: wp.array2d[wp.int32],
    out_counts: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
) -> None:
    # ``count_edge_topology_at`` a thread a corner.
    c = wp.int32(wp.tid())
    count_edge_topology_at(
        inverse,
        faces,
        unique_edges,
        ring,
        c,
        out_edge_face_count,
        out_edge_faces,
        out_counts,
        out_offsets,
    )


@wp.func
def emit_edge_topology_at(
    faces: wp.array[wp.int32],
    sorted_keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    ring: wp.int32,
    state: wp.array[wp.int32],
    i: wp.int32,
    out_unique_edges: wp.array2d[wp.int32],
    out_inverse: wp.array[wp.int32],
    out_edge_face_count: wp.array[wp.int32],
    out_edge_faces: wp.array2d[wp.int32],
    out_counts: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
):
    # ``edges.emit_sorted_unique_edges`` and ``count_edge_topology`` in one pass over the sorted
    # corners: each position emits its corner's inverse entry (and the run start its edge's row),
    # then counts the corner as ``count_edge_topology`` does, the run start counting the degrees.
    # Within a run the stable sort keeps the corners ascending, so the CPU device fills each edge's
    # face slots in the corner order ``count_edge_topology`` does.
    #
    # With a ``state`` (the same buffer as ``out_state``) the arrays are wider than the live corners
    # the sort ran over: only those positions emit, and the last of them publishes the unique-edge
    # count, which is its rank.
    if state.shape[0] > 0:
        live = 3 * state[COLLAPSE_PASS_FACES]
        if i >= live:
            if i == 0:
                out_state[COLLAPSE_PASS_EDGES] = 0
            return
        if i + 1 == live:
            out_state[COLLAPSE_PASS_EDGES] = ranks[i]
    corner, e, start = emit_sorted_unique_edge(
        faces, sorted_keys, order, ranks, i, out_unique_edges, out_inverse
    )
    count_corner_topology(
        corner, e, faces, out_edge_face_count, out_edge_faces, out_counts, out_offsets
    )
    if ring != 0 and start:
        u, v = edge_endpoints(faces, corner)
        count_edge_degrees(out_counts, u, v)


@wp.kernel
def emit_edge_topology(
    faces: wp.array[wp.int32],
    sorted_keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    ring: wp.int32,
    state: wp.array[wp.int32],
    out_unique_edges: wp.array2d[wp.int32],
    out_inverse: wp.array[wp.int32],
    out_edge_face_count: wp.array[wp.int32],
    out_edge_faces: wp.array2d[wp.int32],
    out_counts: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # ``emit_edge_topology_at`` a thread a sorted corner.
    i = wp.int32(wp.tid())
    emit_edge_topology_at(
        faces,
        sorted_keys,
        order,
        ranks,
        ring,
        state,
        i,
        out_unique_edges,
        out_inverse,
        out_edge_face_count,
        out_edge_faces,
        out_counts,
        out_offsets,
        out_state,
    )


@wp.func
def write_bucketed_edge(
    h: wp.int32,
    low: wp.int32,
    high: wp.int32,
    e: wp.int32,
    count: wp.int32,
    mate: wp.int32,
    out_unique_edges: wp.array2d[wp.int32],
    out_edge_face_count: wp.array[wp.int32],
    out_edge_faces: wp.array2d[wp.int32],
):
    # What ``adjacency.bucketed_edge`` found of edge ``e``: its row, its face count, which so takes
    # no atomic, and two of its faces, the lower first.
    out_unique_edges[e, 0] = low
    out_unique_edges[e, 1] = high
    out_edge_face_count[e] = count
    out_edge_faces[e, 0] = wp.min(h, mate) // 3
    if count > 1:
        out_edge_faces[e, 1] = wp.max(h, mate) // 3


@wp.kernel
def emit_bucketed_edge_topology(
    faces: wp.array[wp.int32],
    ends: wp.array[wp.int32],
    buckets: wp.array[wp.vec2i],
    edges: wp.array[wp.int32],
    findings: wp.array[wp.int32],
    ring: wp.int32,
    out_unique_edges: wp.array2d[wp.int32],
    out_inverse: wp.array[wp.int32],
    out_edge_face_count: wp.array[wp.int32],
    out_edge_faces: wp.array2d[wp.int32],
    out_counts: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # ``emit_edge_topology``'s tables off the buckets of ``adjacency.mark_bucketed_edges``, a thread
    # a halfedge, over ``dim`` live ones: an edge's marked slot writes its row
    # (``write_bucketed_edge``). A non-empty ``out_state`` takes the edge count, or, where
    # ``findings`` says the buckets were not written, none and ``COLLAPSE_PASS_UNFIT``.
    i = wp.int32(wp.tid())
    if i == 0:
        out_offsets[0] = 0
        if out_state.shape[0] > 0:
            out_state[COLLAPSE_PASS_EDGES] = edges[edges.shape[0] - 1]
            out_state[COLLAPSE_PASS_UNFIT] = findings[0]
    # Counted for unfit buckets too: ``fill_edge_topology`` writes the faces' rows in any case.
    wp.atomic_add(out_counts, out_counts.shape[0] // 2 + faces[i], 1)
    if findings[0] != 0:
        return
    h, low, high, e, count, mate = bucketed_edge(faces, ends, buckets, edges, i)
    out_inverse[h] = e
    if buckets[i][1] >= 0:
        return
    write_bucketed_edge(
        h, low, high, e, count, mate, out_unique_edges, out_edge_face_count, out_edge_faces
    )
    if ring != 0:
        count_edge_degrees(out_counts, low, high)


@wp.func
def fill_edge_topology_at(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    edge_face_count: wp.array[wp.int32],
    edge_faces: wp.array2d[wp.int32],
    offsets: wp.array[wp.int32],
    feature_angle: wp.float32,
    ring: wp.int32,
    state: wp.array[wp.int32],
    cursor: wp.array[wp.int32],
    t: wp.int32,
    out_columns: wp.array[wp.int32],
    out_feature_count: wp.array[wp.int32],
):
    # Over ``max(m, n_faces)`` threads, after the scan of ``count_edge_topology``'s counts: edge
    # ``t`` writes both directed ring entries (with ``ring``) and adds one to both endpoints'
    # feature counts when it is a feature edge (``is_feature_edge``; an empty
    # ``out_feature_count`` skips it), and face
    # ``t`` writes itself into its three
    # vertices' face rows. ``cursor`` is the spent count buffer, counting each row's free slots down
    # to zero. A ``state`` holds the live edge and face counts of fixed-width arrays
    # (``emit_edge_topology``). Declined, the counts taken in the offsets' own buffer and claimed
    # (``array.claim_row_slot``, as ``graph.scatter_neighbor_lists`` and
    # ``adjacency.scatter_vertex_faces`` fill): counting down is what leaves the collapse rounds'
    # persistent counts zeroed for the next round's count pass, which claims would turn into
    # offsets and a memset a round; the one-shot rebuild's counts share a zeroed allocation with
    # the face and feature counts, so no allocation or memset would go (2026-11-08).
    n_vertices = cursor.shape[0] // 2
    n_edges = unique_edges.shape[0]
    n_faces = faces.shape[0] // 3
    if state.shape[0] > 0:
        n_edges = state[COLLAPSE_PASS_EDGES]
        n_faces = state[COLLAPSE_PASS_FACES]
    if t < n_edges:
        u = unique_edges[t, 0]
        v = unique_edges[t, 1]
        if ring != 0:
            out_columns[offsets[u + 1] - wp.atomic_add(cursor, u, -1)] = v
            out_columns[offsets[v + 1] - wp.atomic_add(cursor, v, -1)] = u
        if out_feature_count.shape[0] > 0 and is_feature_edge(
            vertices, faces, edge_face_count, edge_faces, t, feature_angle
        ):
            wp.atomic_add(out_feature_count, u, 1)
            wp.atomic_add(out_feature_count, v, 1)
    if t < n_faces:
        for k in range(3):
            row = n_vertices + faces[t * 3 + k]
            out_columns[offsets[row + 1] - wp.atomic_add(cursor, row, -1)] = t


@wp.kernel
def fill_edge_topology(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    edge_face_count: wp.array[wp.int32],
    edge_faces: wp.array2d[wp.int32],
    offsets: wp.array[wp.int32],
    feature_angle: wp.float32,
    ring: wp.int32,
    state: wp.array[wp.int32],
    cursor: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_feature_count: wp.array[wp.int32],
) -> None:
    # ``fill_edge_topology_at`` a thread an edge or face.
    t = wp.int32(wp.tid())
    fill_edge_topology_at(
        vertices,
        faces,
        unique_edges,
        edge_face_count,
        edge_faces,
        offsets,
        feature_angle,
        ring,
        state,
        cursor,
        t,
        out_columns,
        out_feature_count,
    )


@wp.func
def satisfies_link_condition(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    u: wp.int32,
    v: wp.int32,
    is_boundary: wp.bool,
) -> wp.bool:
    # May edge (u, v) collapse without changing the surface's topology? Exactly two vertices
    # adjacent to both endpoints for an interior edge -- the two apexes of its own faces -- and one
    # for a boundary edge. A third shared neighbour means the edge closes a tetrahedral loop the
    # collapse would pinch shut.
    #
    # Shared by both collapse-candidate kernels because it is a *decision rule*: two copies could
    # diverge into accepting an edge in one decimator and rejecting it in the other.
    required = 2
    if is_boundary:
        required = 1
    # The shared neighbours by two nested scans: degrees are tiny.
    count = wp.int32(0)
    for i in range(offsets[u], offsets[u + 1]):
        w = columns[i]
        for j in range(offsets[v], offsets[v + 1]):
            if columns[j] == w:
                count += 1
    return count == required


@wp.func
def move_fold_and_sheet(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    moved: wp.int32,
    partner: wp.int32,
    target: wp.vec3,
) -> tuple[wp.bool, wp.vec3, wp.float32]:
    # One walk over the faces of ``moved``, returning ``(flips, sheet, welded_quality)``:
    #
    # - ``flips``: would moving ``moved`` to ``target`` invert any face it still belongs to? Every
    #   incident face keeps its other two corners and must keep its orientation. This is the guard
    #   that separates a usable decimator from one that produces self-intersecting geometry, and it
    #   is why the vertex-face CSR is built at all.
    # - ``sheet``: the summed area vectors of every face of ``moved``, before the move -- which way
    #   the surface around ``moved`` faces, read by ``collapse_joins_opposite_sheets``. The faces
    #   holding ``partner`` count too: summing only the kept ones measured a stronger veto (the
    #   ``happy_buddha`` 0.01 ``i2o`` p99.9 0.36x where this is 0.47x) that cost 1st-percentile
    #   quality (0.97x over the 15-cell set, ``bunny`` 0.01 0.80x).
    # - ``welded_quality``: the worst mean ratio among the faces holding ``partner`` too (1 when
    #   there are none), the faces a collapse removes.
    #
    # ``partner`` names a vertex whose incident faces are exempt, and it is what makes one helper
    # serve both callers of the fold rule. A *collapse* welds ``moved`` onto ``partner``, so the two
    # faces holding both endpoints vanish and must be skipped; a *smoothing* step moves one vertex
    # and welds nothing, so it passes ``-1``, which no corner index equals and which therefore
    # exempts nothing. A caller reading only ``flips`` pays for nothing else: the other two are dead
    # code once the function is inlined.
    sheet = wp.vec3()
    welded_quality = wp.float32(1.0)
    for slot in range(vertex_face_offsets[moved], vertex_face_offsets[moved + 1]):
        f = vertex_faces[slot]
        i0, i1, i2 = corner_triple(faces, f)
        p0 = vertices[i0]
        p1 = vertices[i1]
        p2 = vertices[i2]
        before = wp.cross(p1 - p0, p2 - p0)
        sheet = sheet + before
        if i0 == partner or i1 == partner or i2 == partner:
            welded_quality = wp.min(welded_quality, triangle_mean_ratio(p0, p1, p2))
            continue
        if i0 == moved:
            p0 = target
        elif i1 == moved:
            p1 = target
        else:
            p2 = target
        after = wp.cross(p1 - p0, p2 - p0)
        before_length = wp.length(before)
        after_length = wp.length(after)
        if before_length <= 0.0:
            continue  # already degenerate: nothing to invert
        if after_length <= 0.0:
            return True, sheet, welded_quality  # the collapse would flatten it outright
        if wp.dot(before / before_length, after / after_length) < COLLAPSE_MIN_NORMAL_DOT:
            return True, sheet, welded_quality
    return False, sheet, welded_quality


@wp.func
def move_flips_normal(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    moved: wp.int32,
    partner: wp.int32,
    target: wp.vec3,
) -> wp.bool:
    # The fold rule alone (``move_fold_and_sheet``), for a caller with no use for the rest.
    flips, _sheet, _welded_quality = move_fold_and_sheet(
        vertices, faces, vertex_face_offsets, vertex_faces, moved, partner, target
    )
    return flips


@wp.func
def collapse_joins_opposite_sheets(
    sheet_r: wp.vec3, sheet_s: wp.vec3, welded_quality: wp.float32
) -> wp.bool:
    # Does a collapse weld two sheets of surface that face away from each other -- the two sides of
    # a thin part, or the two walls of a narrow slit? ``sheet_r`` and ``sheet_s`` are the summed
    # area vectors of each endpoint's faces (``move_fold_and_sheet``); they oppose there and
    # nowhere else on a surface sampled finer than its curvature.
    #
    # Such a collapse is cheap for a memoryless quadric when the part is thin, and it is never one
    # collapse: the welded vertex carries both sheets' planes, its neighbours follow, and the
    # doubly covered sheet left behind then retracts in its own plane at almost no cost. On the
    # ``happy_buddha`` scan at 0.01 the worst ``i2o`` input points sat in slits 1e-4 of the
    # diagonal wide, as deep as 8e-3 of it, all lost that way.
    #
    # **Exempt: a collapse that removes a sliver** (a welded face below
    # ``COLLAPSE_SLIVER_QUALITY``). A scan's thin parts are fringed by the input's own needles,
    # whose short edges cross the rim; vetoing those too kept them in the output (1st-percentile
    # quality 0.21x on ``happy_buddha`` at 0.01, 0.89x over the 15-cell set), while removing one
    # moves the surface by about its own width.
    if welded_quality < COLLAPSE_SLIVER_QUALITY:
        return False
    return wp.dot(sheet_r, sheet_s) < 0.0


@wp.func
def vertex_sheet_exact(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    v: wp.int32,
) -> wp.vec3d:
    # ``move_fold_and_sheet``'s ``sheet`` at ``v`` up to a positive factor, the same whatever the
    # order of the row. Each term is rounded to a grid ``2**-28`` of the row's largest component,
    # so the ``float64`` additions are exact for any row under ``2**24`` faces.
    largest = wp.float32(0.0)
    for slot in range(vertex_face_offsets[v], vertex_face_offsets[v + 1]):
        i0, i1, i2 = corner_triple(faces, vertex_faces[slot])
        area = wp.cross(vertices[i1] - vertices[i0], vertices[i2] - vertices[i0])
        largest = wp.max(largest, wp.max(wp.abs(area)))
    sheet = wp.vec3d()
    if not (largest > wp.float32(0.0)):
        return sheet
    scale = wp.float64(268435456.0) / wp.float64(largest)
    for slot in range(vertex_face_offsets[v], vertex_face_offsets[v + 1]):
        i0, i1, i2 = corner_triple(faces, vertex_faces[slot])
        area = wp.cross(vertices[i1] - vertices[i0], vertices[i2] - vertices[i0])
        sheet += wp.vec3d(
            wp.rint(wp.float64(area[0]) * scale),
            wp.rint(wp.float64(area[1]) * scale),
            wp.rint(wp.float64(area[2]) * scale),
        )
    return sheet


@wp.func
def collapse_fold_and_sheets(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    s: wp.int32,
    r: wp.int32,
    p: wp.vec3,
    exact: wp.int32,
) -> tuple[wp.bool, wp.bool]:
    # ``(folds, joins_opposite_sheets)`` for an edge collapse welding ``r`` onto ``s`` at ``p``:
    # both endpoints move to ``p``, so both directions of ``move_fold_and_sheet`` are walked,
    # unconditionally -- even under a pinned placement, where ``s`` stays put and its half of the
    # fold test is a no-op. A fold short-circuits, since the collapse is rejected either way.
    #
    # The two sheets are summed in the order the rows hold their faces, which a pass fills in
    # arrival order, and only the sign of their product is read: near zero it is that order's.
    # ``exact`` (the deterministic setting) sums them order-free instead (``vertex_sheet_exact``).
    folds, sheet_r, welded_quality = move_fold_and_sheet(
        vertices, faces, vertex_face_offsets, vertex_faces, r, s, p
    )
    if folds:
        return True, False
    folds, sheet_s, _welded_quality = move_fold_and_sheet(
        vertices, faces, vertex_face_offsets, vertex_faces, s, r, p
    )
    if folds:
        return True, False
    if exact != 0:
        if welded_quality < COLLAPSE_SLIVER_QUALITY:
            return False, False
        exact_r = vertex_sheet_exact(vertices, faces, vertex_face_offsets, vertex_faces, r)
        exact_s = vertex_sheet_exact(vertices, faces, vertex_face_offsets, vertex_faces, s)
        return False, wp.dot(exact_r, exact_s) < wp.float64(0.0)
    return False, collapse_joins_opposite_sheets(sheet_r, sheet_s, welded_quality)


@wp.func
def move_degrades_a_face(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    moved: wp.int32,
    partner: wp.int32,
    target: wp.vec3,
    min_quality: wp.float32,
) -> wp.bool:
    # Would moving ``moved`` to ``target`` take a face it keeps (one not holding ``partner``) from a
    # mean ratio of at least ``min_quality`` to below it? A face already below the bound is
    # ignored, so the rule cannot stall on an input's own slivers (a veto that also refused to let
    # a bad face get worse stalled sliver-heavy scans). The same walk as ``move_fold_and_sheet``,
    # kept out of it: inside that walk the test cost the unguarded decimation 1.10-1.15x on
    # ``dragon`` even with the bound a literal 0.
    for slot in range(vertex_face_offsets[moved], vertex_face_offsets[moved + 1]):
        f = vertex_faces[slot]
        i0, i1, i2 = corner_triple(faces, f)
        if i0 == partner or i1 == partner or i2 == partner:
            continue
        p0 = vertices[i0]
        p1 = vertices[i1]
        p2 = vertices[i2]
        q0 = wp.where(i0 == moved, target, p0)
        q1 = wp.where(i1 == moved, target, p1)
        q2 = wp.where(i2 == moved, target, p2)
        if triangle_mean_ratio(q0, q1, q2) < min_quality:
            if triangle_mean_ratio(p0, p1, p2) >= min_quality:
                return True
    return False


@wp.func
def collapse_degrades_a_face(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    s: wp.int32,
    r: wp.int32,
    p: wp.vec3,
    min_quality: wp.float32,
) -> wp.bool:
    # ``quadric_decimate(min_face_quality=)``: ``move_degrades_a_face`` for both endpoints of a
    # collapse welding ``r`` onto ``s`` at ``p``.
    if move_degrades_a_face(
        vertices, faces, vertex_face_offsets, vertex_faces, r, s, p, min_quality
    ):
        return True
    return move_degrades_a_face(
        vertices, faces, vertex_face_offsets, vertex_faces, s, r, p, min_quality
    )


# ---------------------------------------------------------------------------
# Readback-free decimation pass (see ``remesh._DecimationBuffers``)
#
# Every kernel below works on **fixed-capacity** buffers whose live prefix length lives in a device
# array, so a whole pass can be issued once and replayed as a CUDA graph. Padding is carried by a
# **dummy vertex** at index ``n_vertices_capacity``, which every padded face corner points at: the
# padded faces are the dummy triangle, so any per-face kernel may run over them and find a
# degenerate face that contributes nothing. Per-edge and per-corner kernels instead stop at the live
# counts in ``state``, because a padded corner or edge names that one dummy and counting them would
# pile every one of their atomics onto a single address. The edge buffers keep one **dummy edge
# slot** at index ``n_edges_capacity``, reached only if the edge capacity were ever exceeded.
# ---------------------------------------------------------------------------

DECIMATION_FACES = wp.int32(0)
DECIMATION_VERTICES = wp.int32(1)
DECIMATION_EDGES = wp.int32(2)
DECIMATION_COMMITS = wp.int32(3)
DECIMATION_REMOVED_FACES = wp.int32(4)

# The claim table's value at a vertex no candidate has claimed yet: above every ``scramble_index``.
UNCLAIMED_KEY = wp.int64(2**63 - 1)

EDGE_KEY_PAD = wp.uint64(0xFFFFFFFFFFFFFFFF)


@wp.func
def vertex_band(bands: wp.array[wp.float32], uniform: wp.float32, v: wp.int32) -> wp.float32:
    # Vertex ``v``'s length band: its entry of a per-vertex sizing table, or ``uniform`` when the
    # table is empty (``None`` at launch) because the target is one constant.
    if bands.shape[0] > 0:
        return bands[v]
    return uniform


# What makes an edge a collapse candidate in ``collapse_candidates``: shorter than its length band
# (``isotropic_remesh``), or no longer than the degeneracy repair's bound inside its region
# (``repair.fix_degeneracies``).
COLLAPSE_SELECT_LENGTH = wp.int32(0)
COLLAPSE_SELECT_DEGENERATE = wp.int32(1)

# The worst aspect ratio a degeneracy collapse may leave in a face it reshapes, unless one of the
# faces it touches was already worse.
COLLAPSE_MAX_NEW_ASPECT = wp.float32(20.0)


@wp.func
def edge_faces_in_region(
    faces: wp.array[wp.int32],
    edge_face_count: wp.array[wp.int32],
    edge_faces: wp.array2d[wp.int32],
    k: wp.int32,
    region: wp.array[wp.float32],
) -> wp.bool:
    # Do all faces of unique edge ``k`` lie in the region? The region is carried per vertex (a
    # positive entry is inside, which survives the passes' vertex compaction where a face mask
    # would not), and a face is inside when its three corners are. An empty table is everywhere.
    if region.shape[0] == 0:
        return True
    for j in range(wp.min(edge_face_count[k], 2)):
        i0, i1, i2 = corner_triple(faces, edge_faces[k, j])
        if region[i0] <= 0.0 or region[i1] <= 0.0 or region[i2] <= 0.0:
            return False
    return True


@wp.func
def endpoint_collapse_cost(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    removed: wp.int32,
    kept: wp.int32,
) -> tuple[wp.float32, wp.float32, wp.float32]:
    # ``(cost, worst_before, worst_after)`` of collapsing ``removed`` into ``kept``, which keeps
    # its position. ``cost`` is the summed squared distance of ``kept`` from the planes of
    # ``removed``'s faces: a memoryless quadric, which is zero for ``kept``'s own planes and so
    # needs only this one walk. ``worst_before`` is the worst aspect ratio among those faces, the
    # vanishing ones included; ``worst_after`` among the reshaped ones with ``removed`` moved.
    target = vertices[kept]
    cost = wp.float32(0.0)
    worst_before = wp.float32(0.0)
    worst_after = wp.float32(0.0)
    for slot in range(vertex_face_offsets[removed], vertex_face_offsets[removed + 1]):
        i0, i1, i2 = corner_triple(faces, vertex_faces[slot])
        p0 = vertices[i0]
        p1 = vertices[i1]
        p2 = vertices[i2]
        area = wp.cross(p1 - p0, p2 - p0)
        area_length = wp.length(area)
        if area_length > wp.float32(0.0):
            distance = wp.dot(area, target - vertices[removed]) / area_length
            cost += distance * distance
        worst_before = wp.max(worst_before, triangle_aspect_ratio(p0, p1, p2))
        if i0 == kept or i1 == kept or i2 == kept:
            continue
        if i0 == removed:
            p0 = target
        elif i1 == removed:
            p1 = target
        else:
            p2 = target
        worst_after = wp.max(worst_after, triangle_aspect_ratio(p0, p1, p2))
    return cost, worst_before, worst_after


@wp.func
def collapse_candidates_at(
    unique_edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    feature_count: wp.array[wp.int32],
    edge_face_count: wp.array[wp.int32],
    edge_faces: wp.array2d[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    low: wp.array[wp.float32],
    high: wp.array[wp.float32],
    low_uniform: wp.float32,
    high_uniform: wp.float32,
    select: wp.int32,
    degeneracy: wp.vec3,
    state: wp.array[wp.int32],
    k: wp.int32,
    out_survivor: wp.array[wp.int32],
    out_removed: wp.array[wp.int32],
    out_pos: wp.array[wp.vec3],
    out_claim: wp.array[wp.int64],
    out_remap: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3],
    out_state: wp.array[wp.int32],
):
    # ``select`` picks the candidates: ``COLLAPSE_SELECT_LENGTH`` reads the length bands below,
    # ``COLLAPSE_SELECT_DEGENERATE`` reads ``degeneracy`` = ``(tiny_edge_length, max_length,
    # critical_aspect_ratio)`` instead, with ``low`` as the per-vertex region
    # (``edge_faces_in_region``) and keeps an endpoint. The survivor rule, link condition, fold veto
    # and hashed lock key are shared.
    #
    # ``low`` and ``high`` are per *vertex* against an adaptive sizing field; a uniform target
    # passes them empty and its two bands as ``low_uniform`` / ``high_uniform`` (``vertex_band``),
    # so one code path serves both with no constant field allocated. An edge's own band is the
    # mean of its endpoints', matching ``mark_long_edges``. The length is
    # computed here: this is its only reader, and it reads it at its own edge.
    #
    # The edge threads also seed the per-vertex state the claim and the commit start from -- the
    # unclaimed keys, the identity collapse map and the working positions -- striding over the
    # vertices: this kernel reads none of it, and the next two launches are its only readers. That
    # is a fill, an ``arange`` and a clone fewer per pass.
    #
    # Over fixed-width arrays (a ``state``, ``emit_edge_topology``) every thread seeds and retires
    # its slot, and only the live edges go on: the claim and the commit skip a retired slot. Thread
    # 0 also zeroes the pass's commit count, which ``commit_collapses`` counts into and nothing
    # reads before.
    for t in range(k, out_remap.shape[0], unique_edges.shape[0]):
        out_claim[t] = UNCLAIMED_KEY
        out_remap[t] = t
        out_positions[t] = vertices[t]
    out_survivor[k] = -1
    if state.shape[0] > 0:
        if k == 0:
            out_state[COLLAPSE_PASS_COMMITS] = 0
        if k >= state[COLLAPSE_PASS_EDGES]:
            return
    u = unique_edges[k, 0]
    v = unique_edges[k, 1]
    length = edge_row_length(vertices, u, v)
    if select == COLLAPSE_SELECT_LENGTH:
        low_u = vertex_band(low, low_uniform, u)
        low_v = vertex_band(low, low_uniform, v)
        if length >= wp.float32(0.5) * (low_u + low_v):
            return
    is_boundary = edge_face_count[k] == 1

    # Choose the surviving vertex and its target position; this decimator places a free collapse at
    # the edge midpoint, where ``quadric_collapse_candidates`` minimizes the summed quadric.
    s, r, placement = collapse_survivor(feature_count, u, v, is_boundary)
    if placement == COLLAPSE_REJECTED:
        return
    p = wp.lerp(vertices[u], vertices[v], 0.5)
    if placement == COLLAPSE_PINNED:
        p = vertices[s]
    # The degeneracy selection: any edge of the region up to the length bound, collapsed into the
    # endpoint whose removal costs less, and only if it leaves no face worse than both
    # ``COLLAPSE_MAX_NEW_ASPECT`` and the worst face it touched, unless the edge is tiny. A critical
    # face also lifts the fold veto: its normal is noise. Ranking the lock key by length, as a
    # serial shortest-first queue would, picked the same collapses on the graded saddle at 1.3x the
    # passes (factor-of-two buckets) and 3.1x (an exact rank), the key field being spatially
    # coherent, so the hashed key stays.
    check_folds = wp.bool(True)
    if select == COLLAPSE_SELECT_DEGENERATE:
        tiny = length <= degeneracy[0]
        if not tiny and length > degeneracy[1]:
            return
        if not edge_faces_in_region(faces, edge_face_count, edge_faces, k, low):
            return
        # Under a pinned placement the survivor is decided; a free one keeps the cheaper endpoint.
        cost_s, worst_before, worst_after = endpoint_collapse_cost(
            vertices, faces, vertex_face_offsets, vertex_faces, r, s
        )
        if placement == COLLAPSE_FREE:
            cost_r, before_r, after_r = endpoint_collapse_cost(
                vertices, faces, vertex_face_offsets, vertex_faces, s, r
            )
            if cost_r < cost_s:
                s, r = r, s
                worst_before = before_r
                worst_after = after_r
        p = vertices[s]
        if not tiny and worst_after > wp.max(COLLAPSE_MAX_NEW_ASPECT, worst_before):
            return
        check_folds = worst_before < degeneracy[2]

    if not satisfies_link_condition(offsets, columns, u, v, is_boundary):
        return

    # Anti-oscillation: reject if the collapse would create an edge longer than the high band. The
    # band is read at the far endpoint ``w``, so a collapse reaching into a finely-sized region is
    # judged by that region's target rather than by the survivor's.
    #
    # **Both** rings under a free placement, not just the removed vertex's. The reattached edges
    # from ``r``'s neighbours are the obvious new ones, but a ``COLLAPSE_FREE`` placement moves the
    # *survivor* to the midpoint as well, so every edge from ``s``'s own neighbours to ``p`` is
    # equally new and equally able to overshoot the band. Under ``COLLAPSE_PINNED`` the survivor
    # keeps its position and its ring is unchanged, which is the case one walk covers.
    if select == COLLAPSE_SELECT_LENGTH:
        for i in range(offsets[r], offsets[r + 1]):
            w = columns[i]
            if w != s and wp.length(p - vertices[w]) > vertex_band(high, high_uniform, w):
                return
        if placement == COLLAPSE_FREE:
            for i in range(offsets[s], offsets[s + 1]):
                w = columns[i]
                if w != r and wp.length(p - vertices[w]) > vertex_band(high, high_uniform, w):
                    return

    # The fold veto (``collapse_fold_and_sheets``' fold half, where ``quadric_collapse_candidates``
    # reads the sheet test too), last because every test above rejects more cheaply.
    #
    # Nothing else here notices a collapse that inverts an incident face: the link condition is
    # topological and the band walks above bound *lengths*. It is effectively free, because
    # rejecting a collapse early removes more downstream work than the vertex-face CSR costs.
    if check_folds:
        folds, _joins = collapse_fold_and_sheets(
            vertices, faces, vertex_face_offsets, vertex_faces, s, r, p, wp.int32(0)
        )
        if folds:
            return

    out_survivor[k] = s
    out_removed[k] = r
    out_pos[k] = p


@wp.kernel(enable_backward=False)
def collapse_candidates(
    unique_edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    feature_count: wp.array[wp.int32],
    edge_face_count: wp.array[wp.int32],
    edge_faces: wp.array2d[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    low: wp.array[wp.float32],
    high: wp.array[wp.float32],
    low_uniform: wp.float32,
    high_uniform: wp.float32,
    select: wp.int32,
    degeneracy: wp.vec3,
    state: wp.array[wp.int32],
    out_survivor: wp.array[wp.int32],
    out_removed: wp.array[wp.int32],
    out_pos: wp.array[wp.vec3],
    out_claim: wp.array[wp.int64],
    out_remap: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3],
    out_state: wp.array[wp.int32],
) -> None:
    # ``collapse_candidates_at`` a thread an edge.
    k = wp.int32(wp.tid())
    collapse_candidates_at(
        unique_edges,
        vertices,
        faces,
        feature_count,
        edge_face_count,
        edge_faces,
        offsets,
        columns,
        vertex_face_offsets,
        vertex_faces,
        low,
        high,
        low_uniform,
        high_uniform,
        select,
        degeneracy,
        state,
        k,
        out_survivor,
        out_removed,
        out_pos,
        out_claim,
        out_remap,
        out_positions,
        out_state,
    )


@wp.func
def scramble_index(index: wp.int32) -> wp.int64:
    # Spatially incoherent *and injective* lock key for the independent-set pass, from the
    # candidate's own index. Two separate properties, and the selection needs both.
    #
    # **Incoherent**: ``edges_unique`` orders edges lexicographically by endpoint index, which on
    # any structured mesh is spatially monotone -- and a monotone key field has one local
    # minimum, so a min-key lock commits a single collapse per pass however many candidates there
    # are. The high half is ``array.lowbias32`` with the top bit cleared, so the key stays
    # non-negative and ``INT64_MAX`` remains usable as the unclaimed sentinel.
    #
    # **Injective**, which is why the key is 64 bits and not the natural 32: the win test
    # (``scatter.endpoints_hold``) is equality against a neighbourhood minimum, so two candidates
    # sharing a key both win and both commit -- a conflict, a corrupted mesh rather than a
    # worse one. A masked ``lowbias32`` is exactly 2-to-1, so the index goes in the low half, which
    # disturbs nothing but a tie: that now goes to the lower index instead of to both. It is also
    # what lets both collapse paths run **one** lock pass rather than following it with a second,
    # raw-index one.
    hashed = wp.int64(lowbias32(wp.uint32(index)) & wp.uint32(0x7FFFFFFF))
    return (hashed << wp.int64(32)) | wp.int64(index)


# Cost buckets of the quadric pass's lock key (``bucketed_lock_key``): one per halving of the cost
# below the most expensive candidate in the pool, the rest sharing the cheapest bucket.
LOCK_KEY_COST_BUCKETS = wp.int32(24)


@wp.func
def bucketed_lock_key(index: wp.int32, cost: wp.float32, reference: wp.float32) -> wp.int64:
    # ``scramble_index`` with a coarse cost bucket in the top bits: within a neighbourhood the
    # cheaper collapse wins, which is what a serial priority queue does, while candidates of one
    # bucket still compete under the hash, so the key field keeps many local minima. A pure hash
    # spreads the error and lets expensive collapses go first; a pure cost rank is spatially
    # coherent on any smooth surface and commits a handful of collapses a pass.
    #
    # The bucket is the base-2 logarithm of ``cost / reference``, ``reference`` being the most
    # expensive candidate's cost: ties share a bucket, so a flat region, where every candidate
    # costs the same, stays hashed. A rank-based bucket does not, because tied costs rank in index
    # order. Bucket 0 also holds zero costs; the top bits stay clear of the sign.
    # Layout: 5 bits of bucket, 26 of hash, 32 of index -- still injective through the index.
    level = wp.int32(LOCK_KEY_COST_BUCKETS - 1)
    if reference > wp.float32(0.0) and cost < reference:
        level = wp.int32(0)
        if cost > wp.float32(0.0):
            level = wp.clamp(
                LOCK_KEY_COST_BUCKETS - 1 + wp.int32(wp.floor(wp.log2(cost / reference))),
                0,
                LOCK_KEY_COST_BUCKETS - 1,
            )
    hashed = wp.int64(lowbias32(wp.uint32(index)) & wp.uint32(0x3FFFFFF))
    return (wp.int64(level) << wp.int64(58)) | (hashed << wp.int64(32)) | wp.int64(index)


@wp.func
def claim_collapse_key_at(
    survivor: wp.array[wp.int32],
    removed: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    locked: wp.array[wp.int32],
    k: wp.int32,
    out_min_key: wp.array[wp.int64],
):
    # The winning (smallest scrambled) key over the closed 1-rings of both endpoints, read back at
    # the two endpoints by ``commit_collapses`` (``scatter.endpoints_hold``): no two winners have
    # an endpoint in each other's closed 1-rings, which is exactly the conflict to exclude. The
    # quadric pass claims the same way inside ``drop_locked_and_claim``.
    #
    # The key is ``scramble_index(k)`` and not ``k`` for the reason that function records: a min-key
    # lock over a *spatially monotone* key field has essentially one local minimum, so it commits a
    # single collapse per pass however many candidates there are. Hashing it is what makes the
    # collapse stage track its target size on a structured mesh, which
    # ``test_collapse_pass_commits_a_useful_fraction_on_a_structured_patch`` asserts against; the
    # icosphere fixtures cannot see it, because there the split stage does all the work.
    #
    # ``locked``, when not empty, marks the closed 1-rings of the collapses an earlier round of the
    # same pass committed (``commit_collapses``): a candidate with an endpoint there is retired
    # until the next topology rebuild, the ``unlocked_candidate`` rule, and every other one is
    # still scored against unchanged faces, so it claims again. Shared by ``claim_collapse_key`` (a
    # thread an edge) and ``collapse_rounds`` (the CPU's one thread).
    s = survivor[k]
    if s < 0:
        return
    r = removed[k]
    if locked.shape[0] > 0 and not endpoints_hold(locked, s, r, wp.int32(0)):
        survivor[k] = -1
        return
    lock_two_rings(offsets, columns, s, r, scramble_index(k), out_min_key)


@wp.kernel(enable_backward=False)
def claim_collapse_key(
    survivor: wp.array[wp.int32],
    removed: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    locked: wp.array[wp.int32],
    out_min_key: wp.array[wp.int64],
) -> None:
    # ``claim_collapse_key_at`` a thread an edge.
    k = wp.int32(wp.tid())
    claim_collapse_key_at(survivor, removed, offsets, columns, locked, k, out_min_key)


@wp.func
def commit_collapses_at(
    survivor: wp.array[wp.int32],
    removed: wp.array[wp.int32],
    pos: wp.array[wp.vec3],
    claim: wp.array[wp.int64],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    k: wp.int32,
    out_remap: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3],
    out_count: wp.array[wp.int32],
    out_locked: wp.array[wp.int32],
):
    # A non-empty ``out_locked`` runs the pass in rounds: each commit retires its candidate and
    # stamps its closed 1-rings for the next round's ``claim_collapse_key``. Shared by
    # ``commit_collapses`` and ``collapse_rounds``.
    s = survivor[k]
    if s < 0:
        return
    r = removed[k]
    if not endpoints_hold(claim, s, r, scramble_index(k)):
        return
    out_remap[r] = s
    out_positions[s] = pos[k]
    append_slot(out_count, 0)
    if out_locked.shape[0] > 0:
        survivor[k] = -1
        stamp_two_rings(offsets, columns, s, r, wp.int32(1), out_locked)


@wp.kernel(enable_backward=False)
def commit_collapses(
    survivor: wp.array[wp.int32],
    removed: wp.array[wp.int32],
    pos: wp.array[wp.vec3],
    claim: wp.array[wp.int64],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    out_remap: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3],
    out_count: wp.array[wp.int32],
    out_locked: wp.array[wp.int32],
) -> None:
    # ``commit_collapses_at`` a thread an edge.
    k = wp.int32(wp.tid())
    commit_collapses_at(
        survivor,
        removed,
        pos,
        claim,
        offsets,
        columns,
        k,
        out_remap,
        out_positions,
        out_count,
        out_locked,
    )


@wp.func
def remapped_corner_triple(
    faces: wp.array[wp.int32], remap: wp.array[wp.int32], f: wp.int32
) -> tuple[wp.int32, wp.int32, wp.int32, wp.bool]:
    # Face ``f``'s corners through a vertex map, and whether they are still three distinct
    # vertices -- a face survives a vertex remap only if they are. Every decimation here ends in
    # one: an edge collapse merges two of them, vertex clustering sends two into the same cell.
    a, b, c = corner_triple(faces, f)
    i0 = remap[a]
    i1 = remap[b]
    i2 = remap[c]
    return i0, i1, i2, i0 != i1 and i1 != i2 and i0 != i2


@wp.func
def _valence_excess_sq(
    valence: wp.array[wp.int32], boundary_vertex: wp.array[wp.bool], v: wp.int32, change: wp.int32
) -> wp.int32:
    # How much the squared deviation of vertex ``v``'s valence from its target -- 4 on the
    # boundary, 6 in the interior -- grows when the valence changes by ``change``, which is 1 or -1.
    excess = valence[v] - wp.where(boundary_vertex[v], 4, 6)
    return 2 * change * excess + 1


@wp.func
def _valence_flip_wanted(
    valence: wp.array[wp.int32],
    boundary_vertex: wp.array[wp.bool],
    a: wp.int32,
    b: wp.int32,
    c: wp.int32,
    d: wp.int32,
) -> wp.bool:
    # Whether replacing the diagonal ``a-c`` by ``b-d`` lowers the summed squared deviation of the
    # four valences from their targets.
    return (
        _valence_excess_sq(valence, boundary_vertex, a, -1)
        + _valence_excess_sq(valence, boundary_vertex, b, 1)
        + _valence_excess_sq(valence, boundary_vertex, c, -1)
        + _valence_excess_sq(valence, boundary_vertex, d, 1)
    ) < 0


@wp.func
def _aspect_ratio_f32(p: wp.vec3, q: wp.vec3, r: wp.vec3) -> tuple[wp.float32, wp.float32]:
    # ``triangle_aspect_ratio`` in ``float32`` and a relative bound on its distance from the
    # ``float64`` value; the bound is ``inf`` where ``_delone_triangle_f32`` may not decide. The
    # ratio is ``D P / (4 F)`` of the circumdiameter ``D``, the perimeter ``P`` and ``F``, twice the
    # area. ``D`` carries half ``D ** 2``'s bound and ``F`` less than the other half, so that bound
    # covers both; the slack covers the perimeter (2.5 roundings a side, 2 for the sum) and the six
    # operations left.
    cross, diameter_sq, error, kappa = _delone_triangle_f32(p, q, r)
    if kappa > DELONE_FILTER_MAX_KAPPA:
        return wp.float32(0.0), float_inf(kappa)
    perimeter = wp.length(q - p) + wp.length(r - p) + wp.length(r - q)
    ratio = wp.sqrt(diameter_sq) * perimeter / (wp.float32(4.0) * wp.length(cross))
    return ratio, error + wp.float32(16.0) * DELONE_FILTER_U


@wp.func
def _flip_worsens_aspect_f32(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.int32:
    # Whether the worse aspect ratio of the two faces a flip makes, ``(a, b, d)`` and
    # ``(c, d, b)``, exceeds the worse of the two it replaces, in ``float64``, where ``float32``
    # proves it: ``1`` it does, ``-1`` it does not, ``0`` undecided.
    r_abd, e_abd = _aspect_ratio_f32(a, b, d)
    r_cdb, e_cdb = _aspect_ratio_f32(c, d, b)
    r_acd, e_acd = _aspect_ratio_f32(a, c, d)
    r_cab, e_cab = _aspect_ratio_f32(c, a, b)
    error = wp.max(wp.max(e_abd, e_cdb), wp.max(e_acd, e_cab))
    if not (error < wp.float32(0.25)):
        return wp.int32(0)
    after = wp.max(r_abd, r_cdb)
    before = wp.max(r_acd, r_cab)
    # Two intervals ``ratio (1 -+ error)`` apart, the spare factor covering the products' rounding
    # and the bound being relative to the ``float64`` value.
    gap = wp.float32(3.0) * error * wp.max(after, before)
    if after - before > gap:
        return wp.int32(1)
    return wp.where(before - after > gap, wp.int32(-1), wp.int32(0))


@wp.func
def _flip_keeps_shape(
    vertices: wp.array[wp.vec3], a: wp.int32, b: wp.int32, c: wp.int32, d: wp.int32
) -> wp.bool:
    # Whether the quad is convex and its flip makes no worse triangle than the two it has: the
    # ``float64`` tests, which run only where ``float32`` does not prove their answers. Convexity
    # makes the flip *legal* but says nothing about the shape of what it produces, and the valence
    # objective is blind to geometry: on a graded mesh it will happily turn two slivers into two
    # worse ones, which in float32 lands on exactly-zero area. ``delone_flip_candidates`` has its
    # own deviation and aspect gates; this is the equivalent for the valence objective.
    pa = vertices[a]
    pb = vertices[b]
    pc = vertices[c]
    pd = vertices[d]
    convexity = _quad_convexity_f32(pa, pb, pc, pd)
    if convexity < 0:
        return False
    worsens = _flip_worsens_aspect_f32(pa, pb, pc, pd)
    if worsens > 0:
        return False
    if convexity > 0 and worsens < 0:
        return True
    ap, bp, cp, dp = flip_quad_positions_d(vertices, a, b, c, d)
    if convexity == 0 and not is_unfold_quadrangle_convex(ap, bp, cp, dp):
        return False
    # ``triangle_aspect_ratio`` is circumradius / 2 * inradius and returns +inf for a degenerate
    # triangle, so the two tests below read as "never create a degenerate triangle" and "never make
    # the worse of the pair worse". Post-flip faces are (a, b, d) and (c, d, b) -- see commit_flips.
    aspect_after = wp.max(triangle_aspect_ratio(ap, bp, dp), triangle_aspect_ratio(cp, dp, bp))
    if not wp.isfinite(aspect_after):
        return False
    return aspect_after <= wp.max(
        triangle_aspect_ratio(ap, cp, dp), triangle_aspect_ratio(cp, ap, bp)
    )


@wp.kernel
def valence_flip_candidates(
    round_state: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    adjacency: wp.array2d[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    unshared: wp.array2d[wp.int32],
    sorted_edge_keys: wp.array[wp.uint64],
    changed_edges: wp.array[wp.uint64],
    changed_mask: wp.int32,
    key_base: wp.uint64,
    valence: wp.array[wp.int32],
    boundary_vertex: wp.array[wp.bool],
    feature_angle: wp.float32,
    out_flip: wp.array[wp.bool],
    out_quad: wp.array2d[wp.int32],
) -> None:
    k = wp.int32(wp.tid())
    if flip_round_idle(round_state):
        return
    out_flip[k] = wp.bool(False)
    f0 = adjacency[k, 0]
    f1 = adjacency[k, 1]
    a, b, c, d = _resolve_flip_quad_shape(faces, adjacency_edges, unshared, k, f0)
    if a < 0:
        return
    # Four pure tests a flip must pass, the cheapest first: the integer objective turns most rows
    # away before any arithmetic, and ``float32`` settles the shape of nearly all the rest, so few
    # warps wait on ``float64``. (The objective first with the shape left to ``float64`` was flat:
    # the rows it lets through are few but sit in most warps.)
    if not _valence_flip_wanted(valence, boundary_vertex, a, b, c, d):
        return
    if not _flip_keeps_shape(vertices, a, b, c, d):
        return
    # Never flip a feature edge (sharp dihedral between the two incident faces), by the angle
    # ``is_feature_edge`` takes: ``face_pair_angle``, the atan2 form; two coplanar faces across an
    # edge is the common case here and is exactly where ``acos(dot)`` loses its digits, and this
    # is a *branch*, so the lost digits change a flip decision rather than a printed number.
    if face_pair_angle(vertices, faces, f0, f1) > feature_angle:
        return
    out_flip[k] = admit_flip_quad(
        sorted_edge_keys, changed_edges, changed_mask, key_base, k, a, b, c, d, out_quad
    )


@wp.kernel
def scatter_normal_and_area_sums(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    sums: GroupSumPass,
    out_normal_sums: wp.array2d[wp.float64],
    out_area_sums: wp.array[wp.float64],
) -> None:
    # The smoothing pass's two per-vertex face sums from one evaluation of each face:
    # ``normals``' area-weighted scatter's normal, by the deterministic setting
    # (``_common.scatter_normal_sums``), and ``scatter.scatter_face_areas_exact``'s area into zeroed
    # ``float64`` sums, each added as those kernels add it. With the setting on the normal's group
    # sum launches this twice, and the area is added in the second pass alone. Their readers finish
    # them where they read them -- ``normals.accumulated_row_normal`` for the normal,
    # ``vertex_mass`` for the barycentric mass -- so neither is narrowed by a pass of its own.
    f = wp.int32(wp.tid())
    normal, area = face_normals_and_area(vertices, faces, f)
    value = normal * area
    add_to_face_corners(out_normal_sums, sums, faces, f, value, value, value)
    if group_sum_adding_pass(sums) != 0:
        exact = wp.float64(area)
        add_corner_triple(out_area_sums, faces, f, exact, exact, exact)


@wp.func
def vertex_mass(area_sums: wp.array[wp.float64], v: wp.int32) -> wp.float32:
    # Vertex ``v``'s barycentric mass from its exact incident-area sum: one rounding of a third,
    # ``scatter.scale_face_sums``' arithmetic and so ``laplacian.mass_matrix_entries``' bits.
    return wp.float32(area_sums[v] / wp.float64(3.0))


@wp.func
def ring_term(area: wp.float32, position: wp.vec3) -> wp.vec4:
    # One neighbour's contribution to a vertex's area-weighted ring: the weighted position, then
    # the weight, as ``smooth_free_vertices`` reads them.
    weighted = area * position
    return wp.vec4(weighted[0], weighted[1], weighted[2], area)


@wp.kernel
def accumulate_one_ring(
    unique_edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.vec3],
    area_sums: wp.array[wp.float64],
    out_ring: wp.array[wp.vec4],
) -> None:
    # The area-equalizing one ring of Botsch-Kobbelt: each neighbour is weighted by its own
    # barycentric area, so the centroid leans toward the sparsely sampled side of the ring and the
    # relaxation redistributes sampling density rather than only straightening the surface.
    #
    # The *unweighted* centroid this replaced could not: it is a fixed point of a regular graded
    # grid, which is exactly the input the stage exists for. Area weighting improves the curved
    # fixtures, perturbs an already-uniform structured grid slightly, and speeds the whole call up
    # either way, because a better-shaped mesh gives the split and collapse stages less to do.
    #
    # Each vertex's weighted sum and its weight are one ``vec4`` (``ring_term``), so one zeroed
    # table carries both; every component is summed by its own atomic, as two tables summed them.
    e = wp.int32(wp.tid())
    u = unique_edges[e, 0]
    v = unique_edges[e, 1]
    area_u = vertex_mass(area_sums, u)
    area_v = vertex_mass(area_sums, v)
    wp.atomic_add(out_ring, u, ring_term(area_v, vertices[v]))
    wp.atomic_add(out_ring, v, ring_term(area_u, vertices[u]))


@wp.kernel
def gather_one_ring(
    ring_offsets: wp.array[wp.int32],
    ring_neighbors: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    area_sums: wp.array[wp.float64],
    out_ring: wp.array[wp.vec4],
) -> None:
    # ``accumulate_one_ring``'s sums as a gather over each vertex's neighbour row, which the caller
    # sorts ascending: one fixed summation order, so the same bits on every run. The scatter's
    # float atomics commit in arrival order, and on CUDA the last bits they move tip later split
    # and collapse decisions, until even ``isotropic_remesh``'s face count differs between runs.
    # The deterministic setting picks this kernel; the scatter is the fast form when it is off.
    # Two algorithms for one quantity, so two kernels: the scatter is one thread per edge.
    v = wp.int32(wp.tid())
    ring_sum = wp.vec3(0.0)
    ring_weight = wp.float32(0.0)
    for slot in range(ring_offsets[v], ring_offsets[v + 1]):
        w = ring_neighbors[slot]
        area = vertex_mass(area_sums, w)
        ring_sum += area * vertices[w]
        ring_weight += area
    out_ring[v] = wp.vec4(ring_sum[0], ring_sum[1], ring_sum[2], ring_weight)


@wp.func
def reproject_vertices(
    vertex: wp.vec3, feature_count: wp.int32, mesh_id: wp.uint64, max_dist: wp.float32
) -> wp.vec3:
    # Snap a free vertex back onto the closest point of the original surface, undoing the drift the
    # smoothing pass introduces. Pinned vertices and failed queries keep their position.
    #
    # Not bounded by the move (``proximity.closest_point_query_within``, with the step's length as
    # the bound, a vertex reprojected last pass being on the surface): declined unbuilt
    # (2026-11-12), since ``smooth_free_vertices`` is 16 % of ``isotropic_remesh``'s device time on
    # bunny and 6 % on dragon, and the bound bought its first adopter about a tenth of the query.
    if finalize_vertex_codes(feature_count) != FREE_VERTEX:
        return vertex
    query = wp.mesh_query_point_no_sign(mesh_id, vertex, max_dist)
    if query.result:
        return wp.mesh_eval_position(mesh_id, query.face, query.u, query.v)
    return vertex


@wp.func
def clamp_to_surface_band(
    vertex: wp.vec3, mesh_id: wp.uint64, max_deviation: wp.float32, max_dist: wp.float32
) -> wp.vec3:
    # Pull a vertex back until it is within ``max_deviation`` of the original surface, along the
    # line to its own closest point. Unlike ``reproject_vertices`` this applies to *every* vertex --
    # a crease or corner is exactly the kind that drifts and that reprojection refuses to touch --
    # and it moves the vertex only as far as the bound requires, so a vertex already inside the band
    # is untouched and detail is not flattened onto the input surface.
    query = wp.mesh_query_point_no_sign(mesh_id, vertex, max_dist)
    if not query.result:
        return vertex
    closest = wp.mesh_eval_position(mesh_id, query.face, query.u, query.v)
    offset = vertex - closest
    distance = wp.length(offset)
    if distance <= max_deviation:
        return vertex
    return closest + offset * (max_deviation / distance)


@wp.kernel(enable_backward=False)
def smooth_free_vertices(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    feature_count: wp.array[wp.int32],
    normal_sums: wp.array2d[wp.float64],
    sums: GroupSumPass,
    ring: wp.array[wp.vec4],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    lam: wp.float32,
    reproject: wp.int32,
    mesh_id: wp.uint64,
    max_dist: wp.float32,
    clamp_mesh_id: wp.uint64,
    max_deviation: wp.float32,
    out_positions: wp.array[wp.vec3],
) -> None:
    # One tangential relaxation step, vetoed per vertex by the same fold rule the two collapse
    # candidates run -- one decision rule, one spelling. With ``reproject`` (warp-uniform) the
    # vertex's new position is then snapped onto the surface ``mesh_id`` by ``reproject_vertices``,
    # the step ``isotropic_remesh`` runs next at the same vertex, so the two take one launch; ``0``
    # leaves the relaxed position as it is and reads neither ``mesh_id`` nor ``max_dist``. A
    # positive ``max_deviation`` then pulls the result into the band about ``clamp_mesh_id``
    # (``clamp_to_surface_band``, the step after that, over every vertex), in the same launch.
    #
    # **It is insurance, and the reason to keep it is that it is free**, not that a fixture needs
    # it: veto against no-veto is within noise and the whole remesh suite passes either way. It
    # fires on a graded saddle patch and on no other fixture.
    #
    # **A convex vertex link cannot fold under this step at all**, which is why the well-shaped
    # fixtures cannot reach the veto: the target is a convex combination of the one ring, so it
    # lies inside the link polygon, and a point inside the link cannot invert a fan triangle. It
    # takes a strongly non-convex link -- a notch of near neighbours opposite far, heavy ones --
    # which is what ``test_smooth_pass_vetoes_a_move_that_would_fold_a_face`` builds.
    #
    # The veto is read against the *current* positions of the whole ring, so a pass that moves
    # several neighbours at once can in principle still fold; it bounds each move against the
    # geometry it was computed from, which is what an explicit relaxation can promise. A rejected
    # vertex simply keeps its position, so the pass can never do worse than not running.
    v = wp.int32(wp.tid())
    # Move a free vertex toward its area-weighted one-ring centroid, but only within the tangent
    # plane, so the surface is smoothed without being shrunk. Pinned vertices, isolated ones and
    # any vertex whose whole ring is degenerate (zero total area) stay put.
    ring_v = ring[v]
    proposed = vertices[v]
    if finalize_vertex_codes(feature_count[v]) == FREE_VERTEX and not (ring_v[3] <= 0.0):
        centroid = wp.vec3(ring_v[0], ring_v[1], ring_v[2]) / ring_v[3]
        tangential = project_out_normal(
            centroid - proposed, accumulated_row_normal(normal_sums, sums, v)
        )
        proposed = proposed + lam * tangential
    if move_flips_normal(vertices, faces, vertex_face_offsets, vertex_faces, v, -1, proposed):
        proposed = vertices[v]
    if reproject != 0:
        proposed = reproject_vertices(proposed, feature_count[v], mesh_id, max_dist)
    if max_deviation > 0.0:
        proposed = clamp_to_surface_band(proposed, clamp_mesh_id, max_deviation, max_dist)
    out_positions[v] = proposed


@wp.kernel
def pair_intrinsic_twins(
    faces: wp.array[wp.int32],
    mates: wp.array[wp.int32],
    out_twin: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_face_claim: wp.array[wp.int32],
    out_flip_round: wp.array[wp.int32],
) -> None:
    # The *one* point in ``intrinsic_delaunay``'s loop where a vertex-pair key is trustworthy: the
    # caller's input is still a simplicial complex, so an edge carrying exactly two halfedges (a
    # ``halfedge.halfedge_mates`` partner) is one interior edge, and its two halfedges are twins.
    # Twins are indexed ``h = 3 * f + e`` opposite corner ``e`` (``edge_lengths``' own indexing),
    # the corner found by first match on the face's opposite apex. Every flip after this one
    # maintains ``out_twin`` incrementally instead of re-deriving it, because a second flip can
    # create a second edge between two already-adjacent vertices, and at that point no vertex-pair
    # key can tell which of several same-key corners is which edge's true twin -- see
    # ``intrinsic_delaunay_candidates``. Launched over the halfedges; the pair's lower halfedge
    # writes both directions (the order the edge-key sort's stable runs held them in). Thread ``h``
    # also copies corner ``h`` into ``out_faces``, the face buffer the loop flips in place, and the
    # threads below ``n_faces`` arm the claim table for the loop's first round (``fixup_twin_remap``
    # re-arms it for every later one) and mark every face as flipped in no round yet.
    h = wp.int32(wp.tid())
    out_faces[h] = faces[h]
    if h < out_face_claim.shape[0]:
        out_face_claim[h] = INT32_MAX_CONSTANT
        out_flip_round[h] = -1
    mate = mates[h]
    if mate <= h:
        return
    _a, _b, f0, f1, apex0, apex1 = edge_pair_topology(faces, h, mate)
    corner0 = local_corner(faces, f0, apex0)
    corner1 = local_corner(faces, f1, apex1)
    if corner0 < 0 or corner1 < 0:
        return
    h0 = f0 * 3 + corner0
    h1 = f1 * 3 + corner1
    out_twin[h0] = h1
    out_twin[h1] = h0


@wp.func
def intrinsic_flip_corners(
    faces: wp.array[wp.int32], h0: wp.int32, h1: wp.int32
) -> tuple[wp.vec4i, wp.vec4i]:
    # The quad ``(a, b, c, d)`` of the edge the twins ``h0 < h1`` share, ``a-c`` its diagonal, and
    # the corners that hold ``a`` and ``c`` in the first face and then in the second, read by vertex
    # label rather than by a fixed offset. ``a`` is ``-1`` where the edge cannot flip.
    f0 = h0 // 3
    f1 = h1 // 3
    apex0 = faces[h0]
    apex1 = faces[h1]
    u, v = halfedge_endpoints(faces, halfedge_next(h0))
    quad = _resolve_flip_quad(faces, f0, u, v, apex0, apex1)
    corners = wp.vec4i(-1)
    if quad[0] < 0 or quad[1] == quad[3]:
        return wp.vec4i(-1), corners
    corners = wp.vec4i(
        local_corner(faces, f0, quad[0]),
        local_corner(faces, f0, quad[2]),
        local_corner(faces, f1, quad[0]),
        local_corner(faces, f1, quad[2]),
    )
    if wp.min(corners) < 0:
        return wp.vec4i(-1), corners
    return quad, corners


@wp.func
def intrinsic_flip_sides(
    edge_lengths: wp.array2d[wp.float32], f0: wp.int32, f1: wp.int32, corners: wp.vec4i
) -> wp.vec4:
    # Lengths of the quad's sides ``(d, a)``, ``(c, d)``, ``(a, b)``, ``(b, c)``, each read opposite
    # the corner of ``intrinsic_flip_corners`` that faces it.
    return wp.vec4(
        edge_lengths[f0, corners[1]],
        edge_lengths[f0, corners[0]],
        edge_lengths[f1, corners[3]],
        edge_lengths[f1, corners[2]],
    )


@wp.func
def intrinsic_flip_length(
    faces: wp.array[wp.int32], edge_lengths: wp.array2d[wp.float32], h0: wp.int32, h1: wp.int32
) -> wp.float32:
    # The length of the diagonal that the edge of the twins ``h0 < h1`` flips to, zero where it is
    # locally Delaunay already or cannot flip.
    f0 = h0 // 3
    f1 = h1 // 3
    quad, corners = intrinsic_flip_corners(faces, h0, h1)
    if quad[0] < 0:
        return wp.float32(0.0)
    shared = edge_lengths[f0, h0 % 3]
    sides = intrinsic_flip_sides(edge_lengths, f0, f1, corners)
    # The Delaunay test: the two angles facing the shared edge sum past a straight angle exactly
    # when the edge's cotangent weight would go negative.
    angle0 = law_of_cosines_angle(sides[0], sides[1], shared)
    angle1 = law_of_cosines_angle(sides[2], sides[3], shared)
    if angle0 + angle1 <= wp.PI:
        return wp.float32(0.0)
    # Unfold both triangles about the shared edge and measure the other diagonal. The wedge angles
    # at ``a`` add because the two triangles lie on opposite sides of the shared edge.
    wedge0 = law_of_cosines_angle(shared, sides[0], sides[1])
    wedge1 = law_of_cosines_angle(shared, sides[2], sides[3])
    total = wedge0 + wedge1
    flipped = (
        sides[0] * sides[0] + sides[2] * sides[2] - (2.0 * sides[0] * sides[2] * wp.cos(total))
    )
    return wp.where(flipped <= TOLERANCE_ZERO_CONSTANT, wp.float32(0.0), wp.sqrt(flipped))


@wp.kernel
def intrinsic_delaunay_candidates(
    faces: wp.array[wp.int32],
    edge_lengths: wp.array2d[wp.float32],
    twin: wp.array[wp.int32],
    active: wp.array[wp.int32],
    out_new_length_bits: wp.array[wp.int32],
    out_face_claim: wp.array[wp.int32],
    out_touched: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # Find the interior edges that violate the local Delaunay condition, from edge lengths only --
    # which is what makes the retriangulation intrinsic: no vertex moves, so the *surface* is
    # unchanged and only its triangulation improves -- and claim each one's two faces for the
    # independent set ``commit_intrinsic_flips`` takes.
    #
    # Indexed per *halfedge* (``h = 3 * f + e``, the edge opposite corner ``e`` -- ``edge_lengths``'
    # own convention) and read through ``twin`` rather than a duplicate-edge-keyed adjacency table.
    # Nothing here looks an edge up by its endpoint labels, so a flip this kernel proposes may
    # legitimately create a second edge between two vertices some other edge already connects: the
    # two are simply two different halfedges and never collide. That is what lifts the limitation
    # ``remesh.intrinsic_delaunay``'s Notes used to describe -- see ``commit_intrinsic_flips`` for
    # the other half, maintaining ``twin`` across the flip this decides.
    #
    # Launched over the sides of the faces ``active`` lists, every face when it is empty. An edge's
    # verdict reads its two faces only, so after the first round the edges worth testing are those
    # of the faces the previous round claimed: a face that flipped has new edges, and a claimed one
    # that did not holds a candidate that lost. Every other edge was tested on the same values and
    # passed.
    #
    # ``out_touched`` collects the claimed faces, each once: the thread whose claim finds the table
    # unclaimed appends it, a block's threads together (``append_block_slots``: on a 28 M-face scan
    # the first round claims 13.4 M, and an atomic a warp was 7.7 of the launch's 9 ms). The flip's
    # two faces are all it claims -- unlike the vertex-pair-keyed flip loops' shared
    # ``claim_flips``, there is no new-edge hash to also claim, because two flips creating an edge
    # with the same endpoint labels are no conflict at all (see above). The *other* four faces a
    # commit touches (each one's twin pointer, not its connectivity) are handled without a lock, by
    # ``fixup_twin_remap``.
    side = wp.int32(wp.tid())
    listed = active.shape[0] > 0
    if listed:
        side = active[side // 3] * 3 + side % 3
    other = twin[side]
    f0 = wp.int32(-1)
    f1 = wp.int32(-1)
    # Not a boundary edge, nor the mirror of one the other side's thread tests.
    if other >= 0 and (listed or other > side):
        h0 = wp.min(side, other)
        flipped = intrinsic_flip_length(faces, edge_lengths, h0, wp.max(side, other))
        if flipped > 0.0:
            # Handed on rather than formed again by the commit: beside other arithmetic the same
            # expression rounds differently, which is enough to move later rounds' edges that sit
            # on the bound. Where both sides of the edge are listed, both threads write the same
            # value.
            out_new_length_bits[h0] = wp.cast(flipped, wp.int32)
            f0 = side // 3
            f1 = other // 3
            if wp.atomic_min(out_face_claim, f0, h0) != INT32_MAX_CONSTANT:
                f0 = -1
            if wp.atomic_min(out_face_claim, f1, h0) != INT32_MAX_CONSTANT:
                f1 = -1
    slot = append_block_slots(out_counts, 0, wp.int32(f0 >= 0) + wp.int32(f1 >= 0))
    if f0 >= 0:
        out_touched[slot] = f0
        slot += 1
    if f1 >= 0:
        out_touched[slot] = f1


@wp.kernel
def commit_intrinsic_flips(
    touched: wp.array[wp.int32],
    face_claim: wp.array[wp.int32],
    flip_round_index: wp.int32,
    faces: wp.array[wp.int32],
    edge_lengths: wp.array2d[wp.float32],
    twin: wp.array[wp.int32],
    remap: wp.array[wp.int32],
    out_flip_round: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # Rewrites connectivity, edge lengths and this flip's own six halfedge slots in one launch, and
    # records how the *other* four -- the neighbors across the quad's non-diagonal edges -- are to
    # be fixed up, rather than writing into them directly.
    #
    # A neighbor across edge (d, a), say, may itself be winning an unrelated flip in this same
    # round: if it is, that flip's own commit is concurrently overwriting *its* three halfedge
    # slots, including the one this thread would otherwise read to learn "my new slot number" or
    # write to redirect it -- a genuine cross-thread race, not merely a stale value. So this thread
    # reads and writes only cells it exclusively owns (its own two faces' rows, locked by the claim
    # test below): each of the four carried slots takes the *pre-round* neighbor halfedge as a
    # placeholder, and ``remap[old_slot] = new_slot`` -- keyed by this face's own *old* slot
    # number, also exclusively owned -- is what ``fixup_twin_remap`` reads on behalf of a neighbor
    # to learn that old slot became this one. Until then the slots hold the lengths the candidates
    # would take (``out_new_length_bits``), of which a flip reads its own.
    #
    # Launched over the claimed faces: a flip is the thread of its lower halfedge's face, and it
    # commits once it won both its faces' claims -- ``commit_flips_at``'s test minus the new-edge
    # hash claim. Owning both rows, it resolves the quad again rather than reading it from a table
    # of every halfedge's.
    row = wp.int32(wp.tid())
    if row == 0:
        out_counts[0] = 0  # the next candidate pass appends from here
    f0 = touched[row]
    h = face_claim[f0]
    if h // 3 != f0:
        return
    h1 = twin[h]
    f1 = h1 // 3
    if face_claim[f1] != h:
        return

    quad, corners = intrinsic_flip_corners(faces, h, h1)
    sides = intrinsic_flip_sides(edge_lengths, f0, f1, corners)
    diagonal = wp.cast(remap[h], wp.float32)
    old_da = f0 * 3 + corners[1]
    old_cd = f0 * 3 + corners[0]
    old_ab = f1 * 3 + corners[3]
    old_bc = f1 * 3 + corners[2]
    neighbors = wp.vec4i(twin[old_da], twin[old_cd], twin[old_ab], twin[old_bc])

    # The winding is ``write_flipped_quad``'s, shared with ``commit_flips``; what is intrinsic
    # here is the length table below it -- each new corner's opposite edge is either the new
    # diagonal or one of the quad's four sides.
    write_flipped_quad(faces, f0, f1, quad[0], quad[1], quad[2], quad[3])

    edge_lengths[f0, 0] = diagonal
    edge_lengths[f0, 1] = sides[0]
    edge_lengths[f0, 2] = sides[2]
    edge_lengths[f1, 0] = diagonal
    edge_lengths[f1, 1] = sides[3]
    edge_lengths[f1, 2] = sides[1]

    twin[f0 * 3] = f1 * 3
    twin[f1 * 3] = f0 * 3
    twin[f0 * 3 + 1] = neighbors[0]
    twin[f0 * 3 + 2] = neighbors[2]
    twin[f1 * 3 + 1] = neighbors[3]
    twin[f1 * 3 + 2] = neighbors[1]

    remap[old_da] = f0 * 3 + 1
    remap[old_ab] = f0 * 3 + 2
    remap[old_bc] = f1 * 3 + 1
    remap[old_cd] = f1 * 3 + 2
    out_flip_round[f0] = flip_round_index
    out_flip_round[f1] = flip_round_index
    append_slot(out_counts, 1)


@wp.kernel
def fixup_twin_remap(
    touched: wp.array[wp.int32],
    flip_round: wp.array[wp.int32],
    flip_round_index: wp.int32,
    remap: wp.array[wp.int32],
    twin: wp.array[wp.int32],
    out_face_claim: wp.array[wp.int32],
) -> None:
    # The other half of ``commit_intrinsic_flips``'s deferred neighbor fixup, over the faces the
    # round claimed. A face that flipped holds the pre-round neighbor of each of its four carried
    # sides (slots 1 and 2 of its two faces; slot 0 is the new diagonal, already right): where that
    # neighbor's face flipped as well, ``remap`` names the slot the side moved to, and the
    # neighbor's own thread corrects the other direction; where it did not, its pointer still names
    # this side's old slot, and this thread, the only one across that side, redirects it.
    #
    # Also re-arms the claims of the faces that were claimed, which nothing here reads: their
    # reader, ``intrinsic_delaunay_candidates``, claims from every thread and so cannot.
    f = touched[wp.int32(wp.tid())]
    out_face_claim[f] = INT32_MAX_CONSTANT
    if flip_round[f] != flip_round_index:
        return
    for k in range(1, 3):
        side = f * 3 + k
        neighbor = twin[side]
        if neighbor < 0:
            continue
        if flip_round[neighbor // 3] == flip_round_index:
            twin[side] = remap[neighbor]
        else:
            twin[neighbor] = side


@wp.func
def cluster_cell(
    vertex: wp.vec3, origin: wp.vec3, inverse_size: wp.vec3, cell_max: wp.vec3i
) -> wp.vec3i:
    # The cell ``remesh.cluster_decimate`` bins a vertex into: ``voxel_cell_axes`` clamped to
    # ``[0, cell_max]`` per axis. Only the box-fitted grid relies on the clamp, whose box is the
    # faces' vertices' own bounding box split into whole cells: a vertex on the box's maximum
    # lands in the last cell rather than one past it, and an unreferenced vertex off the box in a
    # border cell. The other two grids enclose every vertex strictly inside ``cell_bound`` and
    # pass ``cell_bound - 1``, so for them the clamp is the identity.
    cell = voxel_cell_axes(vertex, origin, inverse_size)
    return wp.max(wp.min(cell, cell_max), wp.vec3i(0))


@wp.func
def cluster_cell_key(
    vertex: wp.vec3,
    origin: wp.vec3,
    inverse_size: wp.vec3,
    cell_max: wp.vec3i,
    cell_bound: wp.uint64,
) -> wp.uint64:
    # A vertex's voxel cell packed into the ``uint64`` key ``remesh.cluster_decimate`` hashes its
    # clusters by: ``voxels.cell_indices`` and ``grouping.hash_indices_rows`` in one thread, the
    # same cell (``voxel_cell_axes`` over three equal widths is ``voxel_cell``) and the same
    # packing. ``inverse_size`` is per axis for MeshLab's grid and the box-fitted one, whose cells
    # are stretched to fit a box. Pure in its inputs, which is what lets
    # ``cluster_insert_vertices`` recompute a stored vertex's key rather than keep a table of keys.
    cell = cluster_cell(vertex, origin, inverse_size, cell_max)
    return pack_index_triple(cell[0], cell[1], cell[2], cell_bound)


@wp.kernel
def cluster_insert_vertices(
    vertices: wp.array[wp.vec3],
    origin: wp.vec3,
    inverse_size: wp.vec3,
    cell_max: wp.vec3i,
    cell_bound: wp.uint64,
    mask: wp.int32,
    smallest: wp.int32,
    out_cell_table: wp.array[wp.int32],
    out_vertex_cell: wp.array[wp.int32],
) -> None:
    # Each vertex's cluster, as the slot its cell key occupies in one open-addressing table of
    # vertex indices (``-1`` empty, caller-filled; the ``points.point_duplicate_first`` table with
    # a cell key in place of a position). A vertex claims an empty slot with ``atomic_cas``; an
    # occupied slot holds *some* vertex of its cell, whose key is recomputed to compare. With
    # ``smallest`` set (the deterministic setting) the slot is lowered to its cell's smallest
    # vertex index with ``atomic_min``, which numbers the kept cells (``cluster_rank_cells``);
    # without it the member stored is arrival order and nothing reads it but for its key.
    v = wp.int32(wp.tid())
    key = cluster_cell_key(vertices[v], origin, inverse_size, cell_max, cell_bound)
    h = hash_slot(wp.int64(key), mask)
    while True:
        # Read before claiming: a cluster's vertices all probe its slot, and once it is taken a
        # plain load finds the occupant without the atomic (a stale ``-1`` only costs the CAS).
        prev = out_cell_table[h]
        if prev == wp.int32(-1):
            prev = wp.atomic_cas(out_cell_table, h, wp.int32(-1), v)
            if prev == wp.int32(-1):
                break
        if cluster_cell_key(vertices[prev], origin, inverse_size, cell_max, cell_bound) == key:
            # A stale occupant is still a member of the cell, at least its smallest.
            if smallest != 0 and v < prev:
                wp.atomic_min(out_cell_table, h, v)
            break
        h = next_slot(h, mask)
    out_vertex_cell[v] = h


@wp.func
def oriented_cluster_triple(
    faces: wp.array[wp.int32], vertex_cell: wp.array[wp.int32], f: wp.int32
) -> tuple[wp.int32, wp.int32, wp.int32, wp.bool]:
    # Face ``f``'s three clusters rotated to start at the smallest, and whether they are distinct:
    # the face's identity after welding, which ``cluster_mark_faces`` compares exactly. The
    # rotation keeps the winding, so a face and its reversed twin are two faces, as Open3D and
    # MeshLab both keep them.
    i0, i1, i2, distinct = remapped_corner_triple(faces, vertex_cell, f)
    s0, s1, s2 = rotate_min_first(i0, i1, i2)
    return s0, s1, s2, distinct


@wp.func
def claim_kept_cluster(
    cell: wp.int32,
    cell_table: wp.array[wp.int32],
    ordered: wp.int32,
    cell_state: wp.array[wp.int32],
    counters: wp.array[wp.int32],
    out_vertex_flags: wp.array[wp.int32],
) -> None:
    # The first surviving face to name a cluster moves it off ``-1`` and counts it at a cursor.
    # In arrival order (``ordered`` unset) the cursor slot is the cluster's output vertex, stored
    # over the claim; under ``ordered`` the cluster's smallest vertex is flagged instead, and the
    # flags' scan numbers the kept clusters (``cluster_rank_cells``).
    # A plain read first: every surviving face names three clusters and most were claimed long
    # ago, so the atomic is only for the few threads that still see ``-1``.
    if cell_state[cell] != wp.int32(-1):
        return
    # A compare-and-swap, not an exchange: a late exchange would overwrite the slot stored below.
    if wp.atomic_cas(cell_state, cell, wp.int32(-1), wp.int32(0)) == wp.int32(-1):
        p = append_slot(counters, 0)
        if ordered != 0:
            out_vertex_flags[cell_table[cell]] = 1
        else:
            cell_state[cell] = p


@wp.kernel
def cluster_mark_faces(
    faces: wp.array[wp.int32],
    vertex_cell: wp.array[wp.int32],
    cell_table: wp.array[wp.int32],
    face_mask: wp.int32,
    ordered: wp.int32,
    out_cell_state: wp.array[wp.int32],
    out_face_table: wp.array[wp.int32],
    out_counters: wp.array[wp.int32],
    out_vertex_flags: wp.array[wp.int32],
    out_face_slots: wp.array[wp.int32],
) -> None:
    # Everything ``cluster_decimate`` must count before it can size its outputs, in one pass over
    # the faces: which faces survive the weld (three distinct clusters), which clusters a
    # surviving face keeps (``claim_kept_cluster``), and which surviving faces are duplicates of
    # one another. The last is a second ``point_duplicate_first``-style table, of face indices
    # keyed on the oriented cluster triple and compared *exactly* by recomputing the stored face's
    # triple, lowered to the class's smallest face index with ``atomic_min``. A face that claims
    # an empty slot appends it at the second cursor, whose order is the output faces' in arrival
    # order. ``out_cell_state``, ``out_face_table``, ``out_counters`` and ``out_vertex_flags``
    # arrive initialised by the caller (``-1``, ``-1``, ``0``, ``0``) and leave holding the answer.
    f = wp.int32(wp.tid())
    s0, s1, s2, distinct = oriented_cluster_triple(faces, vertex_cell, f)
    if not distinct:
        return
    claim_kept_cluster(s0, cell_table, ordered, out_cell_state, out_counters, out_vertex_flags)
    claim_kept_cluster(s1, cell_table, ordered, out_cell_state, out_counters, out_vertex_flags)
    claim_kept_cluster(s2, cell_table, ordered, out_cell_state, out_counters, out_vertex_flags)
    h = hash_slot_words3(s1, s0, s2, face_mask)
    while True:
        # Read before claiming, as for the clusters: a welded face is usually one of several
        # duplicates, and all of them probe the same slot. A stale read is safe both ways -- a
        # stale ``-1`` falls through to the ``atomic_cas``, which returns the real occupant, and a
        # stale occupant is still a member of its class, only possibly not its smallest.
        prev = out_face_table[h]
        if prev == wp.int32(-1):
            prev = wp.atomic_cas(out_face_table, h, wp.int32(-1), f)
            if prev == wp.int32(-1):
                out_face_slots[append_slot(out_counters, 1)] = h
                break
        t0, t1, t2, _distinct = oriented_cluster_triple(faces, vertex_cell, prev)
        if t0 == s0 and t1 == s1 and t2 == s2:
            if f < prev:
                wp.atomic_min(out_face_table, h, f)
            break
        h = next_slot(h, face_mask)


@wp.kernel
def cluster_rank_cells(
    vertex_cell: wp.array[wp.int32],
    cell_table: wp.array[wp.int32],
    scanned_flags: wp.array[wp.int32],
    out_cell_rank: wp.array[wp.int32],
) -> None:
    # Under the deterministic setting, a kept cluster's output vertex is the rank of its smallest
    # vertex among the kept clusters' smallest vertices (``scanned_flags`` is their flags' inclusive
    # scan), written by that vertex over the claim ``cluster_mark_faces`` left in the slot; an
    # unreferenced cluster keeps ``-1``.
    v = wp.int32(wp.tid())
    cell = vertex_cell[v]
    if cell_table[cell] == v and out_cell_rank[cell] != wp.int32(-1):
        out_cell_rank[cell] = scanned_flags[v] - 1


@wp.func
def vertex_cluster_rank(
    vertex_cell: wp.array[wp.int32], cell_rank: wp.array[wp.int32], v: wp.int32
) -> wp.int32:
    # Vertex ``v``'s output vertex, or ``-1`` when no surviving face keeps its cluster.
    return cell_rank[vertex_cell[v]]


@wp.kernel
def cluster_vertex_targets(
    vertex_cell: wp.array[wp.int32], cell_rank: wp.array[wp.int32], out_targets: wp.array[wp.int32]
) -> None:
    # Each input vertex's output vertex, ``-1`` when no surviving face keeps its cluster: the
    # clusters ``cluster_decimate``'s provenance averages over.
    v = wp.int32(wp.tid())
    out_targets[v] = vertex_cluster_rank(vertex_cell, cell_rank, v)


@wp.kernel
def cluster_closest_sources(closest: wp.array[wp.int64], out_sources: wp.array[wp.int32]) -> None:
    # The input vertex each output vertex of ``contraction="closest"`` copies.
    t = wp.int32(wp.tid())
    out_sources[t] = unpack_nearest_index(closest[t])


@wp.kernel
def cluster_corner_weights(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    corner_count: wp.array[wp.int32],
    out_weights: wp.array[wp.float32],
) -> None:
    # A cluster provenance row reweighted by its members' face-corner counts, a thread a row: the
    # corner mean ``cluster_decimate``'s ``"meshlab"`` and ``"meshlib"`` place a cell's vertex at,
    # where ``interpolation.Provenance.from_clusters`` weighs every member equally. A member on no
    # face weighs zero; a kept cell always holds a corner.
    row = wp.int32(wp.tid())
    total = wp.int32(0)
    for i in range(offsets[row], offsets[row + 1]):
        total += corner_count[columns[i]]
    scale = wp.float32(1.0) / wp.float32(wp.max(total, 1))
    for i in range(offsets[row], offsets[row + 1]):
        out_weights[i] = wp.float32(corner_count[columns[i]]) * scale


# How ``cluster_decimate`` places each output vertex: a warp-uniform selector for the two kernels
# below, which differ by it only in the per-vertex half of their work. ``CLUSTER_AVERAGE_SORTED``
# is the mean under the deterministic setting: the vertices are staged for a stable sort by cluster
# (``cluster_gather_and_face_flags``) and each cluster's run is added in one fixed order
# (``scatter.sorted_run_sums`` and ``scatter.heavy_run_sums``, which write the output positions),
# where ``CLUSTER_AVERAGE``'s atomics add them in arrival order. ``CLUSTER_CLOSEST_UNFUSED`` is
# ``CLUSTER_CLOSEST`` with the distance to the cell centre rounded one operation at a time
# (``unfused_cell_center_distance_sq``), the box-fitted grid's: ties at the centre, which a
# symmetric mesh has many of, then break as a serial single-precision evaluation breaks them, on
# both devices.
CLUSTER_AVERAGE = wp.int32(0)
CLUSTER_CLOSEST = wp.int32(1)
CLUSTER_AVERAGE_SORTED = wp.int32(2)
CLUSTER_CLOSEST_UNFUSED = wp.int32(3)


# The squared distance from ``position`` to the centre of ``cell`` (``origin + (cell + 0.5) *
# size`` per axis), every product and sum rounded on its own. On CUDA the round-to-nearest
# intrinsics are never contracted into an FMA, which ``wp.length_sq`` over ``voxel_cell_center``
# is (a centre and its distance each one rounding short), and which moved the pick on ties at the
# centre of an icosphere's cells (four of 128 at 10 % of the diagonal). The CPU device takes
# the same operations, one statement each, and its plain ``wp.length_sq`` already picked the
# reference's vertex on every probe. Summed ``x``, then ``y``, then ``z``.
_UNFUSED_CELL_CENTER_DISTANCE_SQ = """
float squares[3];
for (int axis = 0; axis < 3; ++axis) {
#if defined(__CUDA_ARCH__)
    float center = __fadd_rn(
        origin[axis], __fmul_rn(__fadd_rn((float)cell[axis], 0.5f), size[axis]));
    float offset = __fsub_rn(position[axis], center);
    squares[axis] = __fmul_rn(offset, offset);
#else
    float half_cell = (float)cell[axis] + 0.5f;
    float scaled = half_cell * size[axis];
    float center = origin[axis] + scaled;
    float offset = position[axis] - center;
    squares[axis] = offset * offset;
#endif
}
#if defined(__CUDA_ARCH__)
return __fadd_rn(__fadd_rn(squares[0], squares[1]), squares[2]);
#else
float xy = squares[0] + squares[1];
return xy + squares[2];
#endif
"""


@wp.func_native(_UNFUSED_CELL_CENTER_DISTANCE_SQ)
def unfused_cell_center_distance_sq(
    position: wp.vec3, origin: wp.vec3, size: wp.vec3, cell: wp.vec3i
) -> wp.float32: ...


@wp.kernel
def cluster_gather_and_face_flags(
    faces: wp.array[wp.int32],
    vertex_cell: wp.array[wp.int32],
    cell_rank: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    origin: wp.vec3,
    inverse_size: wp.vec3,
    cell_max: wp.vec3i,
    voxel_size: wp.vec3,
    contraction: wp.int32,
    corner_items: wp.int32,
    face_table: wp.array[wp.int32],
    face_slots: wp.array[wp.int32],
    n_unique: wp.int32,
    n_kept: wp.int32,
    out_sum: wp.array[wp.vec3],
    out_count: wp.array[wp.int32],
    out_closest: wp.array[wp.int64],
    out_face_flags: wp.array[wp.int32],
) -> None:
    # Two independent halves of the pass after the clusters are ranked, over ``max(n_items,
    # n_unique)`` threads:
    #
    # - item ``t`` into its cluster's representative: summed under ``CLUSTER_AVERAGE`` (``out_sum``
    #   / ``out_count`` zeroed), staged for the ordered mean's sort under
    #   ``CLUSTER_AVERAGE_SORTED``, or a closest-vertex candidate under ``CLUSTER_CLOSEST`` and
    #   ``CLUSTER_CLOSEST_UNFUSED``; the other contractions' outputs are
    #   empty. An item is a vertex (Open3D's mean, over every vertex of the cell) or, with
    #   ``corner_items`` set, a face corner (MeshLab's, over every face corner in the cell, so a
    #   vertex counts once per face on it; the box-fitted grid's, whose candidates are on a face);
    # - unique face ``t < n_unique``, under the deterministic setting (``out_face_flags``
    #   non-empty, caller-zeroed): a flag on its class representative, the smallest face index
    #   (``cluster_mark_faces``), whose scan numbers the output faces in ``cluster_emit``.
    t = wp.int32(wp.tid())
    n_items = wp.where(corner_items != 0, faces.shape[0], vertices.shape[0])
    if t < n_items:
        # An ``if``, not a ``wp.where``: vertex items reach ``t >= faces.shape[0]`` when the mesh
        # has more vertices than face corners, and ``wp.where`` would load ``faces[t]`` anyway.
        v = t
        if corner_items != 0:
            v = faces[t]
        # The item's kept cluster, as its output vertex: ``-1`` for a cluster no face keeps, which
        # has no output slot and contributes nothing.
        r = vertex_cluster_rank(vertex_cell, cell_rank, v)
        if contraction == CLUSTER_AVERAGE:
            # Into the sum and count of its kept cluster. A scan's consecutive vertices crowd a
            # cell, so a warp's peers commit once (``scatter.peer_summed_add_vec3_counted``).
            if r >= 0:
                peer_summed_add_vec3_counted(out_sum, out_count, r, vertices[v])
        elif contraction == CLUSTER_AVERAGE_SORTED:
            # As a key and payload of the stable sort ``scatter.sorted_run_sums`` reads: its kept
            # cluster's output vertex (``n_kept``, past every kept one, when none keeps it) at
            # ``t`` and ``v`` at ``half + t``, the two halves of ``out_count`` being the sort's
            # double-width keys and payload.
            out_count[t] = wp.where(r >= 0, r, n_kept)
            out_count[out_count.shape[0] // 2 + t] = v
        elif r >= 0:
            # As a candidate for the "closest to the cell centre" representative of its kept
            # cluster, in one ``atomic_min`` of ``pack_nearest_key``: the squared distance's bits
            # above the vertex index. A non-negative ``float32`` orders as its bit pattern does, so
            # the minimum is the winning distance and, among the vertices tying for it, the lowest
            # index -- a deterministic pick whatever the arrival order. ``out_closest`` arrives
            # holding ``INT64_MAX``. The centre is that of the cell ``v`` was binned into, clamp
            # included, so a vertex on the box-fitted grid's maximum is measured against the last
            # cell's centre.
            cell = cluster_cell(vertices[v], origin, inverse_size, cell_max)
            d = wp.where(
                contraction == CLUSTER_CLOSEST_UNFUSED,
                unfused_cell_center_distance_sq(vertices[v], origin, voxel_size, cell),
                wp.length_sq(vertices[v] - voxel_cell_center(cell, origin, voxel_size)),
            )
            wp.atomic_min(out_closest, r, pack_nearest_key(d, v))
    if t < n_unique and out_face_flags.shape[0] > 0:
        out_face_flags[face_table[face_slots[t]]] = 1


@wp.kernel
def cluster_emit(
    faces: wp.array[wp.int32],
    vertex_cell: wp.array[wp.int32],
    cell_rank: wp.array[wp.int32],
    face_table: wp.array[wp.int32],
    face_slots: wp.array[wp.int32],
    scanned_face_flags: wp.array[wp.int32],
    n_unique: wp.int32,
    vertices: wp.array[wp.vec3],
    contraction: wp.int32,
    sums: wp.array[wp.vec3],
    counts: wp.array[wp.int32],
    closest: wp.array[wp.int64],
    out_vertices: wp.array[wp.vec3],
    out_faces: wp.array[wp.int32],
    out_face_sources: wp.array[wp.int32],
) -> None:
    # The output mesh, over ``max(n_kept, n_unique)`` threads: output vertex ``t`` -- its cluster's
    # mean (``mean_from_sum``) or its representative vertex's own position, the index the low half
    # of ``cluster_gather_and_face_flags``' closest key -- and unique face ``t`` in its
    # representative's winding. The face lands at its arrival slot ``t``, or under the
    # deterministic setting (``scanned_face_flags`` non-empty, the representatives' flags scanned
    # inclusively) at its representative's rank among the representatives. ``out_face_sources``
    # (empty unless the caller wants provenance) takes each output face's representative. Under
    # ``CLUSTER_AVERAGE_SORTED`` the vertices are ``scatter.sorted_run_sums``' and only the faces
    # are written here.
    t = wp.int32(wp.tid())
    if t < out_vertices.shape[0]:
        if contraction == CLUSTER_AVERAGE:
            out_vertices[t] = mean_from_sum(sums[t], counts[t])
        elif contraction == CLUSTER_CLOSEST or contraction == CLUSTER_CLOSEST_UNFUSED:
            out_vertices[t] = vertices[unpack_nearest_index(closest[t])]
    if t < n_unique:
        g = face_table[face_slots[t]]
        row = t
        if scanned_face_flags.shape[0] > 0:
            row = scanned_face_flags[g] - 1
        # The face's corners as output vertices, in its own winding.
        a, b, c = corner_triple(faces, g)
        r0 = vertex_cluster_rank(vertex_cell, cell_rank, a)
        r1 = vertex_cluster_rank(vertex_cell, cell_rank, b)
        r2 = vertex_cluster_rank(vertex_cell, cell_rank, c)
        write_corner_triple(out_faces, row, r0, r1, r2)
        if out_face_sources.shape[0] > 0:
            out_face_sources[row] = g


@wp.func
def mark_surviving_face(
    faces: wp.array[wp.int32], remap: wp.array[wp.int32], f: wp.int32, flags: wp.array[wp.int32]
) -> tuple[wp.int32, wp.int32, wp.int32, wp.bool]:
    # Face ``f``'s corners through ``remap`` and whether it survives, recorded as the ``int32``
    # flags one scan turns into both compactions: face ``f``'s own at ``f``, and a mark at
    # ``n_faces + t`` on every target a surviving face names (plain stores -- every writer stores
    # the same value -- over caller-zeroed marks). The face flag is written whatever its value.
    i0, i1, i2, distinct = remapped_corner_triple(faces, remap, f)
    flags[f] = wp.where(distinct, wp.int32(1), wp.int32(0))
    if distinct:
        mark_corners(flags, faces.shape[0] // 3, i0, i1, i2, wp.int32(1))
    return i0, i1, i2, distinct


@wp.func
def mark_surviving_faces_at(
    faces: wp.array[wp.int32],
    remap: wp.array[wp.int32],
    state: wp.array[wp.int32],
    f: wp.int32,
    out_flags: wp.array[wp.int32],
):
    # Which faces survive a vertex remap (vertex clustering's cell labels, an edge collapse's
    # survivor map) and which targets they still name, so both compactions are one scan of
    # ``out_flags`` rather than a face gather and a sort-based dedup of the corners. The remapped
    # corners are not stored: ``compact_surviving_faces`` re-reads them through ``remap`` for the
    # faces that survive. ``remap_and_mark_faces`` is the same marking with the corners written.
    # A ``state`` holds the live face count of a fixed-width face buffer, whose dead rows keep the
    # zeroed flags they arrive with (``emit_edge_topology``).
    if state.shape[0] > 0:
        if f >= state[COLLAPSE_PASS_FACES]:
            return
    mark_surviving_face(faces, remap, f, out_flags)


@wp.kernel
def mark_surviving_faces(
    faces: wp.array[wp.int32],
    remap: wp.array[wp.int32],
    state: wp.array[wp.int32],
    out_flags: wp.array[wp.int32],
) -> None:
    # ``mark_surviving_faces_at`` a thread a face.
    f = wp.int32(wp.tid())
    mark_surviving_faces_at(faces, remap, state, f, out_flags)


@wp.func
def compact_surviving_faces_at(
    faces: wp.array[wp.int32],
    remap: wp.array[wp.int32],
    face_offsets: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
    low: wp.array[wp.float32],
    high: wp.array[wp.float32],
    key_base: wp.uint64,
    t: wp.int32,
    out_faces: wp.array[wp.int32],
    out_totals: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3],
    out_low: wp.array[wp.float32],
    out_high: wp.array[wp.float32],
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
):
    # A collapse pass's whole compaction, over ``max(n_faces, n_targets)`` threads. ``face_offsets``
    # and ``ranks`` are the two halves of one inclusive scan over ``mark_surviving_faces``' face
    # flags followed by its target marks, behind a leading zero, each read as an exclusive scan with
    # its total at the end (``scanned_slot``).
    #
    # - Face ``t``, when it survives, is written at its dense row, so the rows keep the input's
    #   face order -- what a face-mask ``submesh`` of the remapped faces returns -- with every
    #   corner renumbered onto the compacted targets, which keep their order too. The first
    #   thread publishes both totals (kept targets, surviving faces) side by side, so the host
    #   reads them in one copy.
    # - Target ``t``, when a surviving face names it, is written with its two length bands at its
    #   compacted slot -- the order ``repair.remove_unreferenced_vertices`` keeps and gathering the
    #   bands by its inverse reproduces. Empty bands (a uniform target, ``None`` at launch) are not
    #   written. The outputs are sized for every target, so this runs before the host knows the
    #   count; the caller keeps their live prefix.
    # - With ``out_keys`` (empty skips it), a surviving face also writes its edge keys packed
    #   against ``key_base`` and their identity payload into the next pass's sort buffers
    #   (``adjacency.write_face_edge_keys_and_order``), the launch that pass would open with.
    n_faces = face_offsets.shape[0] - 1
    if t < ranks.shape[0] - 1:
        slot, kept = scanned_slot(ranks, t)
        if kept:
            out_positions[slot] = positions[t]
            if out_low.shape[0] > 0:
                out_low[slot] = low[t]
            if out_high.shape[0] > 0:
                out_high[slot] = high[t]
    if t >= n_faces:
        return
    if t == 0:
        out_totals[0] = ranks[ranks.shape[0] - 1] - ranks[0]
        out_totals[1] = face_offsets[n_faces]
    row, survived = scanned_slot(face_offsets, t)
    if not survived:
        return
    i0, i1, i2, _distinct = remapped_corner_triple(faces, remap, t)
    s0, _k0 = scanned_slot(ranks, i0)
    s1, _k1 = scanned_slot(ranks, i1)
    s2, _k2 = scanned_slot(ranks, i2)
    write_corner_triple(out_faces, row, s0, s1, s2)
    if out_keys.shape[0] > 0:
        write_face_edge_keys_and_order(out_faces, row, key_base, out_keys, out_order)


@wp.kernel
def compact_surviving_faces(
    faces: wp.array[wp.int32],
    remap: wp.array[wp.int32],
    face_offsets: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
    low: wp.array[wp.float32],
    high: wp.array[wp.float32],
    key_base: wp.uint64,
    out_faces: wp.array[wp.int32],
    out_totals: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3],
    out_low: wp.array[wp.float32],
    out_high: wp.array[wp.float32],
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # ``compact_surviving_faces_at`` a thread a face or target.
    #
    # The next pass sorts, marks and scans the whole entry width, the dead tail keyed to sort
    # last. Cutting those to the live count the stop read already returns was priced and declined
    # (2026-11-01): a collapse call's five passes keep 73 % or more of the entry faces (``dragon``
    # at twice the mean edge), and a full-width sort there is 1.6x a half-width one, so it would
    # save under 1 % of an isotropic remesh.
    t = wp.int32(wp.tid())
    compact_surviving_faces_at(
        faces,
        remap,
        face_offsets,
        ranks,
        positions,
        low,
        high,
        key_base,
        t,
        out_faces,
        out_totals,
        out_positions,
        out_low,
        out_high,
        out_keys,
        out_order,
    )


@wp.kernel
def collapse_provenance_rows(
    vertices: wp.array[wp.vec3],
    remap: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
    face_offsets: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    n_vertices: wp.int32,
    n_faces: wp.int32,
    out_sources: wp.array2d[wp.int32],
    out_weights: wp.array2d[wp.float32],
    out_face_index: wp.array[wp.int32],
) -> None:
    # A committed collapse pass as ``interpolation.Provenance.from_rows`` rows, read off the
    # buffers ``compact_surviving_faces`` compacted from, over ``max(n_faces, n_vertices)``
    # threads of the pass's live input. ``out_sources`` arrives ``-1`` and ``out_weights`` zero.
    #
    # A kept target's row is itself and the vertex collapsed into it: a free placement put it at
    # the edge midpoint, half each, and a pinned one kept the survivor where it was, the removed
    # vertex weighing nothing. The commit wrote the placement into ``positions`` and kept no other
    # record, so the two are told apart there: the survivor moved exactly when the placement was
    # free (a free collapse of two coincident vertices does not move it, and is read as pinned,
    # which carries the same position). One collapse at most reaches a vertex in a pass, which the
    # claim's ring locks guarantee. A surviving face names its own slot in the pass's input.
    t = wp.int32(wp.tid())
    if t < n_vertices:
        s = remap[t]
        slot, kept = scanned_slot(ranks, s)
        if kept:
            moved = not (positions[s] == vertices[s])
            if t == s:
                out_sources[slot, 0] = t
                out_weights[slot, 0] = wp.where(moved, wp.float32(0.5), wp.float32(1.0))
            else:
                out_sources[slot, 1] = t
                out_weights[slot, 1] = wp.where(moved, wp.float32(0.5), wp.float32(0.0))
    if t < n_faces:
        row, survived = scanned_slot(face_offsets, t)
        if survived:
            out_face_index[row] = t


@wp.kernel(enable_backward=False)
def collapse_pass(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    low: wp.array[wp.float32],
    high: wp.array[wp.float32],
    grouping_inverse: wp.array[wp.int32],
    sorted_keys: wp.array[wp.uint64],
    feature_angle: wp.float32,
    low_uniform: wp.float32,
    high_uniform: wp.float32,
    select: wp.int32,
    degeneracy: wp.vec3,
    rounds: wp.int32,
    key_base: wp.uint64,
    order: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    inverse: wp.array[wp.int32],
    face_count: wp.array[wp.int32],
    edge_faces: wp.array2d[wp.int32],
    counts: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    offset_tail: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    face_offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    feature_count: wp.array[wp.int32],
    survivor: wp.array[wp.int32],
    removed: wp.array[wp.int32],
    target_pos: wp.array[wp.vec3],
    claim: wp.array[wp.int64],
    remap: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
    locked: wp.array[wp.int32],
    commits: wp.array[wp.int32],
    mark_tail: wp.array[wp.int32],
    face_scan: wp.array[wp.int32],
    target_scan: wp.array[wp.int32],
    state: wp.array[wp.int32],
    totals: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_vertices: wp.array[wp.vec3],
    out_low: wp.array[wp.float32],
    out_high: wp.array[wp.float32],
    out_keys: wp.array[wp.uint64],
) -> None:
    # dim=1. One ``remesh._CollapseBuffers`` pass from its corner sort on, by one thread, each step
    # walking its launch's threads in index order: the topology build (``count_edge_topology`` over
    # a grouping in hand, a non-empty ``grouping_inverse``, else the run starts, their scan and
    # ``emit_edge_topology``), the count scan, ``fill_edge_topology``, ``collapse_candidates``,
    # ``rounds`` rounds of ``claim_collapse_key`` -> ``commit_collapses`` (a later one re-arming the
    # claim table), ``mark_surviving_faces``, the mark scan and ``compact_surviving_faces``: the
    # CPU engine. The CPU device runs a launch's threads in turn, so those launches bought it no
    # parallelism. ``state`` is read and written in place, as the launches do.
    n = order.shape[0] // 2
    e_cap = unique_edges.shape[0]
    f_cap = n // 3
    v_cap = remap.shape[0]
    if grouping_inverse.shape[0] > 0:
        for c in range(n):
            count_edge_topology_at(
                grouping_inverse,
                faces,
                unique_edges,
                wp.int32(1),
                c,
                face_count,
                edge_faces,
                counts,
                offsets,
            )
    else:
        for i in range(n):
            ranks[i] = wp.where(sorted_run_start(sorted_keys, i), wp.int32(1), wp.int32(0))
        inclusive_scan_serial(ranks, ranks.shape[0], ranks)
        for i in range(n):
            emit_edge_topology_at(
                faces,
                sorted_keys,
                order,
                ranks,
                wp.int32(1),
                state,
                i,
                unique_edges,
                inverse,
                face_count,
                edge_faces,
                counts,
                offsets,
                state,
            )
    inclusive_scan_serial(counts, counts.shape[0], offset_tail)
    for t in range(wp.max(e_cap, f_cap)):
        fill_edge_topology_at(
            vertices,
            faces,
            unique_edges,
            face_count,
            edge_faces,
            offsets,
            feature_angle,
            wp.int32(1),
            state,
            counts,
            t,
            columns,
            feature_count,
        )
    for k in range(e_cap):
        collapse_candidates_at(
            unique_edges,
            vertices,
            faces,
            feature_count,
            face_count,
            edge_faces,
            ring_offsets,
            columns,
            face_offsets,
            columns,
            low,
            high,
            low_uniform,
            high_uniform,
            select,
            degeneracy,
            state,
            k,
            survivor,
            removed,
            target_pos,
            claim,
            remap,
            positions,
            state,
        )
    for round_index in range(rounds):
        if round_index > 0:
            for i in range(claim.shape[0]):
                claim[i] = UNCLAIMED_KEY
        for k in range(e_cap):
            claim_collapse_key_at(survivor, removed, ring_offsets, columns, locked, k, claim)
        for k in range(e_cap):
            commit_collapses_at(
                survivor,
                removed,
                target_pos,
                claim,
                ring_offsets,
                columns,
                k,
                remap,
                positions,
                commits,
                locked,
            )
    for f in range(f_cap):
        mark_surviving_faces_at(faces, remap, state, f, mark_tail)
    inclusive_scan_serial(mark_tail, mark_tail.shape[0], mark_tail)
    for t in range(wp.max(f_cap, v_cap)):
        compact_surviving_faces_at(
            faces,
            remap,
            face_scan,
            target_scan,
            positions,
            low,
            high,
            key_base,
            t,
            out_faces,
            totals,
            out_vertices,
            out_low,
            out_high,
            out_keys,
            order,
        )


# Objective for ``objective_flip_candidates``. A warp-uniform kernel argument rather than a
# ``wp.Function``, so both predicates share one compiled module.
OBJECTIVE_PLANARITY = wp.int32(0)  # improve triangle shape on a near-planar quad
OBJECTIVE_T_VERTEX = wp.int32(2)  # break up a sliver whose apex sits on the far edge

# Relative margin a flip must beat the current diagonal by. Without it a quad whose two diagonals
# score equally (every quad of a regular grid) flips back and forth forever, one pass each way.
OBJECTIVE_EPS = wp.float32(1e-6)


@wp.func
def _objective_flip_wanted(
    vertices: wp.array[wp.vec3],
    a: wp.int32,
    b: wp.int32,
    c: wp.int32,
    d: wp.int32,
    objective: wp.int32,
    metric: wp.int32,
    planar_cos: wp.float32,
    aspect_threshold: wp.float32,
) -> wp.bool:
    # ``objective_flip_candidates``' verdict on the resolved quad ``(a, b, c, d)``.
    ap = vertices[a]
    bp = vertices[b]
    cp = vertices[c]
    dp = vertices[d]

    if objective == OBJECTIVE_T_VERTEX:
        # A T-vertex shows up as a sliver whose apex sits (nearly) on its longest edge: the edge
        # flipped is that longest edge, and the sliver is judged by its longest edge over the height
        # onto it, ``1 / triangle_area_max_side`` -- MeshLab's ``meshing_remove_t_vertices`` rule
        # and ratio. A flip is taken when it raises the worse ``height / longest`` of the pair.
        diagonal_sq = wp.length_sq(cp - ap)
        abc_longest = diagonal_sq >= wp.max(wp.length_sq(bp - ap), wp.length_sq(cp - bp))
        acd_longest = diagonal_sq >= wp.max(wp.length_sq(dp - ap), wp.length_sq(dp - cp))
        quality_abc = triangle_area_max_side(ap, bp, cp)
        quality_acd = triangle_area_max_side(ap, cp, dp)
        sliver_quality = wp.float32(1.0) / aspect_threshold
        sliver = (abc_longest and quality_abc < sliver_quality) or (
            acd_longest and quality_acd < sliver_quality
        )
        if not sliver:
            return False
        old_worst = wp.min(quality_abc, quality_acd)
        new_worst = wp.min(triangle_area_max_side(ap, bp, dp), triangle_area_max_side(dp, bp, cp))
        if not (new_worst > old_worst):
            return False
    else:
        # Planarity: only rewrite a quad that is flat enough for the rewrite not to change the
        # surface. The gate is on the *cosine* of the dihedral so the kernel needs no inverse
        # trigonometry.
        if wp.dot(triangle_normal(ap, bp, cp), triangle_normal(ap, cp, dp)) < planar_cos:
            return False
        old_score = wp.min(
            triangle_quality(ap, bp, cp, metric), triangle_quality(ap, cp, dp, metric)
        )
        new_score = wp.min(
            triangle_quality(ap, bp, dp, metric), triangle_quality(dp, bp, cp, metric)
        )
        if not (new_score > old_score * (1.0 + OBJECTIVE_EPS)):
            return False

    # A non-convex quad has no valid flip: the new diagonal would fall outside it. A pure test a
    # flip must also pass, and the only one that may need ``float64``, so it runs only for a flip
    # the objective wants: the same mask in either order.
    return flip_quad_is_convex(vertices, a, b, c, d)


@wp.kernel
def objective_flip_candidates(
    round_state: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    adjacency: wp.array2d[wp.int32],
    adjacency_edges: wp.array2d[wp.int32],
    unshared: wp.array2d[wp.int32],
    region_flags: wp.array[wp.int32],
    sorted_edge_keys: wp.array[wp.uint64],
    changed_edges: wp.array[wp.uint64],
    changed_mask: wp.int32,
    key_base: wp.uint64,
    objective: wp.int32,
    metric: wp.int32,
    planar_cos: wp.float32,
    aspect_threshold: wp.float32,
    settled: wp.array[wp.int32],
    out_flip: wp.array[wp.bool],
    out_quad: wp.array2d[wp.int32],
) -> None:
    # Quad convention (shared with ``delone_flip_candidates``): the current diagonal is a-c, with
    # faces (a, b, c) and (a, c, d); the flip replaces it with b-d, giving (a, b, d) and (d, b, c).
    #
    # Fifteen arguments and **deliberately not bundled into a ``@wp.struct``**, unlike
    # ``holes.stitch_dp_diag``, which has the same width. That one launches
    # hundreds of times with nothing else in the loop; this one launches once per *flip round*, and
    # a round rebuilds the whole face adjacency around it, so a bundle would save a fraction of a
    # percent. The width alone is not the criterion; the launch count around it is.
    k = wp.int32(wp.tid())
    if flip_round_idle(round_state):
        return
    out_flip[k] = wp.bool(False)
    if flip_row_settled(round_state, settled, k):
        return
    a, b, c, d = _resolve_flip_quad_in_region(
        faces, adjacency, adjacency_edges, unshared, region_flags, k
    )
    wanted = wp.bool(False)
    admitted = wp.bool(False)
    if a >= 0:
        wanted = _objective_flip_wanted(
            vertices, a, b, c, d, objective, metric, planar_cos, aspect_threshold
        )
        if wanted:
            admitted = admit_flip_quad(
                sorted_edge_keys, changed_edges, changed_mask, key_base, k, a, b, c, d, out_quad
            )
    out_flip[k] = admitted
    settle_flip_row(round_state, settled, wanted, k)


# ---------------------------------------------------------------------------
# Quadric error metric (Garland-Heckbert) decimation
# ---------------------------------------------------------------------------

# Quadrics are accumulated in float64. That is not caution: the entries are sums of ``area * d^2``
# with ``d`` an absolute plane offset, so on a mesh whose coordinates are far from the origin they
# span many orders of magnitude and a float32 accumulation loses the small ones -- which are exactly
# the terms that distinguish two candidate collapses. libigl and MeshLab both use double here.

# Below this determinant (relative to the quadric's own scale) the 3x3 system is treated as singular
# and the optimum falls back to the edge midpoint: a planar neighbourhood has a whole plane of
# equally good positions and picking one by inversion amplifies noise.
QUADRIC_SINGULAR_EPS = wp.float64(1e-12)

# Weight of a boundary edge's constraint plane relative to its squared length
# (``add_boundary_quadric``).
BOUNDARY_QUADRIC_WEIGHT = wp.float64(1.0)

# A collapse -- and a smoothing move -- is rejected when it would turn an incident face's normal by
# more than this. 0.5 is 60 degrees per step.
#
# The guard is *per step* and relative to the face as it stands, so it bounds each collapse's turn,
# not a face's turn since the input: over several passes a face can turn further than any one step
# allowed. At 0.2 (78 degrees) that drift folded a face of the graded height field in
# ``test_collapse_pass_vetoes_a_collapse_that_would_fold_a_face`` once the collapse stage committed
# more per pass; at 0.5 neither decimator stops sooner on any mesh measured, and the quadric one's
# Hausdorff distance fell. **Not exposed as a keyword**: nothing measured binds on it, and loosening
# it is what lets inverted, self-intersecting triangles through.
COLLAPSE_MIN_NORMAL_DOT = wp.float32(0.5)

# ``collapse_joins_opposite_sheets`` lets a collapse weld two opposing sheets when it removes a face
# below this mean ratio. Measured over the 15-cell decimation set (five meshes x 0.5 / 0.1 / 0.01,
# geometric means against no thin-part veto, three tie perturbations each): 0.05 and 0.1 agree
# within the perturbation noise (``i2o`` p99.9 0.93 / 0.94x, 1st-percentile quality 1.00 / 1.00x);
# 0.2 is worse on both (``i2o`` p99.9 0.95x, quality 0.99x).
COLLAPSE_SLIVER_QUALITY = wp.float32(0.05)


# A quadric is symmetric, so it is stored as its ten distinct entries rather than as a
# ``wp.mat44d``: ``[a00, a01, a02, a11, a12, a22, b0, b1, b2, c]`` for ``Q = [[A, b], [b^T, c]]``,
# so that ``[p, 1]^T Q [p, 1] = p^T A p + 2 b.p + c``. 80 bytes where the matrix is 128, and every
# per-vertex quadric is *written* by one thread (``gather_vertex_quadrics``) rather than accumulated
# by float64 atomics.
SymmetricQuadric = wp.types.vector(length=10, dtype=wp.float64)


@wp.func
def plane_quadric(normal: wp.vec3d, offset: wp.float64, weight: wp.float64) -> SymmetricQuadric:
    # Garland-Heckbert fundamental quadric of the plane ``dot(normal, x) + offset = 0``, scaled by
    # ``weight``, so that its error ``[p, 1]^T Q [p, 1]`` is the weighted squared distance to the
    # plane: ``A`` is ``n n^T``, ``b`` is ``offset * n`` and ``c`` is ``offset^2``.
    a = weight * normal[0]
    b = weight * normal[1]
    c = weight * normal[2]
    d = weight * offset
    return SymmetricQuadric(
        a * normal[0],
        a * normal[1],
        a * normal[2],
        b * normal[1],
        b * normal[2],
        c * normal[2],
        a * offset,
        b * offset,
        c * offset,
        d * offset,
    )


@wp.func
def boundary_quadric(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], face: wp.int32, u: wp.int32, v: wp.int32
) -> SymmetricQuadric:
    # Garland-Heckbert's boundary constraint: the plane through boundary edge ``(u, v)``
    # perpendicular to its one face ``face``, weighted by ``BOUNDARY_QUADRIC_WEIGHT`` times the
    # squared edge length (an area, as the face quadrics' weights are). Both endpoints add it;
    # ``u`` and ``v`` are the edge's row in ``unique_edges``, so the two see the same bits.
    #
    # The face planes alone say nothing about where the boundary runs within the surface, so a
    # collapse that drags a rim inwards -- or cuts a corner of an open patch -- costs nothing, and
    # boundaries were eroded first. Worse, a rim vertex's quadric is nearly singular along the
    # rim's outward direction, and its minimizer slid there: every vertex an open mesh lost far
    # off its surface (a sizeable fraction of the bounding-box diagonal on a scan with holes) was a
    # rim vertex. This plane constrains exactly that direction.
    #
    # A truncated-pseudoinverse placement (minimize only along well-conditioned eigenvectors, keep
    # the midpoint along the rest) was built for the same symptom and measured redundant once this
    # constraint exists: no closed fixture or scan showed a spike without it, and it moved deviation
    # by a few percent either way.
    #
    # The planes still extrapolate: next to a much longer rim edge they outweigh a collapse's small
    # faces, and its optimum leaves the surface by a fraction of the edge (the few worst output
    # vertices on ``dragon`` at 0.5). Pulling such an optimum back -- to the edge, onto its faces,
    # or off the normal only -- or weighting the planes by face area eroded the rim instead: the
    # input-to-output maximum at 0.1 rose 1.5-2.7x.
    v0, v1, v2 = face_vertices_vec3d(vertices, faces, face)
    p = to_vec3d(vertices[u])
    edge = to_vec3d(vertices[v]) - p
    normal = wp.cross(edge, wp.cross(v1 - v0, v2 - v0))
    length = wp.length(normal)
    if length <= wp.float64(0.0):
        return SymmetricQuadric()
    normal = normal / length
    return plane_quadric(normal, -wp.dot(normal, p), BOUNDARY_QUADRIC_WEIGHT * wp.dot(edge, edge))


# One decimation pass is replayed as a CUDA graph, and a replay pays a few microseconds of device
# time per graph *node* on top of the node's own work, so the pass is written as few launches as
# its data dependencies allow: every kernel below does all the work that can share its grid
# barrier. The sequence, with the grid barrier each boundary stands for:
#
#   begin_decimation_pass -> sort corner keys -> mark_unique_edge_starts -> scan ->
#   emit_pass_edges -> count_pass_edges -> scan -> scatter_pass_adjacency ->
#   gather_vertex_quadrics -> quadric_collapse_candidates -> sort costs -> rank_candidates ->
#   [drop_locked_and_claim -> mark_collapse_winners -> scan -> commit_budgeted_collapses ->
#    end_collapse_round]* -> remap_and_mark_faces -> scan -> compact_decimation_pass
#
# A large mesh's pass is issued instead, at the widths it has (``remesh._DECIMATION_RECORD_BELOW_
# FACES``): ``adjacency``'s edge buckets and ``emit_bucketed_pass_edges`` stand for the corner sort
# and the three steps after it, and ``rank_candidates`` runs only once a round overshoots the
# budget (``COLLAPSE_NEEDS_ORDER``).
#
# **The per-pass adjacency is one buffer.** The vertex-vertex CSR and the vertex-face CSR are both
# "count per vertex, scan, scatter", so their counts sit side by side in one array (vertex-vertex
# rows first, then vertex-face rows at ``vertex_capacity``) and one exclusive scan yields both
# offset tables and the two payloads' positions in one shared buffer. Neither CSR's row order is
# sorted -- a row is filled in atomic arrival order -- and nothing reads it in order: the link
# condition counts, the lock and the claim take unions and minima, and the flip veto is an any.
#
# **The vertex quadrics are gathered, not scattered.** Each face writes its plane quadric once
# (``begin_decimation_pass``) and each vertex sums its faces' in one thread
# (``gather_vertex_quadrics``), which costs a graph node over scattering each face's quadric onto
# its corners with float64 atomics, and buys a fixed summation order: the sum is reproducible, so
# the pass is. The scatter's atomics were the pass's largest kernel at scale; on the quadric
# region (``begin`` / ``count`` / ``scatter`` / ``gather``) the gather measured 2.35x at
# ``dragon`` and 2.51x at ``lucy``, 1.07-1.18x on 35-69 k faces, and the whole call 1.13-1.24x
# from ``dragon`` up, level (0.99-1.03x) below. The symmetric 10-double storage is part of it: a
# ``mat44d`` quadric moves 128 bytes where 80 suffice.


@wp.kernel
def begin_decimation_pass(
    faces: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    state: wp.array[wp.int32],
    base: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
    out_edge_face_count: wp.array[wp.int32],
    out_adjacency_counts: wp.array[wp.int32],
    out_feature_count: wp.array[wp.int32],
    out_face_quadrics: wp.array[SymmetricQuadric],
    out_locked: wp.array[wp.int32],
    out_min_key: wp.array[wp.int64],
    out_remap: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3],
    out_vertex_flags: wp.array[wp.int32],
    out_round_state: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # Launched over the widest buffer it initializes; each write is guarded by its own length.
    #
    # The corner keys are ``adjacency.face_edge_keys`` over the fixed-capacity face buffer: three
    # keys per live face, and a maximal sentinel for each padded one, which sorts past every real
    # key so bounding the grouping by ``3 * n_faces`` excludes the padding exactly. The identity
    # payload is what makes the radix sort an argsort (``array.sort_pair_indices``). Neither is
    # written with an empty ``out_keys``, for a pass whose edges the buckets group, nor is the edge
    # incidence zeroed, which ``emit_bucketed_pass_edges`` writes whole.
    #
    # Each live face's plane quadric is written here too, from the positions the pass starts with:
    # ``gather_vertex_quadrics`` sums them per vertex once the vertex-face rows exist.
    #
    # Everything else is the state the rest of the pass accumulates into or starts from, reset here
    # rather than by one memset or copy each: the edge incidence and adjacency counts, the feature
    # counts, the round loop's locks, claim keys and collapse map, the working
    # positions, the compaction's vertex marks, and the loop state (``end_collapse_round``'s slot
    # table, seeded with its condition at 1 because ``wp.capture_while`` tests it before the first
    # round) and the pass's commit and removed-face counts.
    t = wp.int32(wp.tid())
    if t < faces.shape[0] // 3:
        c = t * 3
        if t >= state[DECIMATION_FACES]:
            if out_keys.shape[0] > 0:
                out_keys[c + 0] = EDGE_KEY_PAD
                out_keys[c + 1] = EDGE_KEY_PAD
                out_keys[c + 2] = EDGE_KEY_PAD
        else:
            if out_keys.shape[0] > 0:
                write_face_edge_keys(faces, t, c, base, out_keys)
            # The face's area-weighted plane quadric, zero for a degenerate face. Area weighting
            # is Garland-Heckbert's: a large triangle constrains its vertices more than a sliver.
            v0, v1, v2 = face_vertices_vec3d(vertices, faces, t)
            cross = wp.cross(v1 - v0, v2 - v0)
            double_area = wp.length(cross)
            if double_area <= wp.float64(0.0):
                out_face_quadrics[t] = SymmetricQuadric()
            else:
                normal = cross / double_area
                out_face_quadrics[t] = plane_quadric(
                    normal, -wp.dot(normal, v0), double_area * wp.float64(0.5)
                )
        if out_keys.shape[0] > 0:
            out_order[c + 0] = c + 0
            out_order[c + 1] = c + 1
            out_order[c + 2] = c + 2
    if t < out_edge_face_count.shape[0]:
        out_edge_face_count[t] = 0
    if t < out_adjacency_counts.shape[0]:
        out_adjacency_counts[t] = 0
    if t < out_remap.shape[0]:
        out_feature_count[t] = 0
        out_locked[t] = 0
        out_min_key[t] = UNCLAIMED_KEY
        out_remap[t] = t
        out_positions[t] = vertices[t]
    if t < out_vertex_flags.shape[0]:
        out_vertex_flags[t] = 0
    if t == 0:
        out_round_state[LOOP_ROUND] = 0
        out_round_state[LOOP_CONDITION] = 1
        out_round_state[COLLAPSE_COMMITS] = 0
        out_round_state[COLLAPSE_REMOVED_FACES] = 0
        out_round_state[COLLAPSE_NEEDS_ORDER] = 0
        out_state[DECIMATION_COMMITS] = 0
        out_state[DECIMATION_REMOVED_FACES] = 0


# The pass's exclusive scans (``remesh._ExclusiveScan``). ``wp.utils.array_scan`` allocates its
# scratch on every call, which a ``wp.capture_while`` body may not do -- and the round loop ranks
# its winners with a scan -- and which puts a memory node into any other captured graph. So the
# pass carries its own one-launch scan over preallocated buffers: each block scans one
# ``SCAN_CHUNK`` of the input through a loaded tile and publishes the chunk's total, and the block
# that finishes last scans those totals (``finish_chunk_scan``), where a second one-block launch
# used to. A reader adds the two (``scanned_prefix``). ``wp.tile_load`` and
# ``wp.tile_store`` are lane-independent and bounds-checked, so the chunk kernels are correct on
# the CPU device, where a tiled launch runs one lane, and on a ragged last chunk.
#
# 512 x 256 lanes is the best of a sweep over chunks of 256 to 4096 and 128 to 512 lanes: 1.05x
# over 2048 on a 35k-face decimation pass, flat on 870k faces, where 512 lanes lost 1.18x.
SCAN_CHUNK = 512
SCAN_BLOCK_DIM = 256


@wp.func
def finish_chunk_scan(
    chunk: wp.int32,
    lane: wp.int32,
    total: wp.int32,
    out_chunk_totals: wp.array[wp.int32],
    out_chunk_offsets: wp.array[wp.int32],
    ticket: wp.array[wp.int32],
) -> None:
    # A chunk block's tail: lane 0 publishes the chunk's ``total`` and draws a ticket, and the block
    # that draws the last one scans every chunk's total and re-arms the
    # ticket, so one launch is the whole scan (the ``kernels/reduce`` last-block pattern; on the CPU
    # device the blocks run in turn and the fences compile to nothing).
    if lane == 0:
        out_chunk_totals[chunk] = total
    if last_atomic_block(lane, ticket, out_chunk_totals.shape[0]) != 0:
        # Every chunk total's exclusive scan, by the whole block. Each lane owns a contiguous run
        # sized by ``wp.block_dim()``, so on the CPU device the one lane walks them all and the
        # tile scan over its single element is its own zero.
        lanes = wp.block_dim()
        n = out_chunk_totals.shape[0]
        per = (n + lanes - 1) // lanes
        lo = wp.min(lane * per, n)
        hi = wp.min(lo + per, n)
        run_total = wp.int32(0)
        for i in range(lo, hi):
            run_total += out_chunk_totals[i]
        running = wp.untile(wp.tile_scan_exclusive(wp.tile(run_total)))
        for i in range(lo, hi):
            out_chunk_offsets[i] = running
            running += out_chunk_totals[i]


@wp.kernel
def scan_chunks_exclusive(
    values: wp.array[wp.int32],
    ticket: wp.array[wp.int32],
    out_prefix: wp.array[wp.int32],
    out_chunk_totals: wp.array[wp.int32],
    out_chunk_offsets: wp.array[wp.int32],
) -> None:
    chunk, lane = wp.tid()
    counts = wp.tile_load(values, shape=SCAN_CHUNK, offset=chunk * SCAN_CHUNK)
    wp.tile_store(out_prefix, wp.tile_scan_exclusive(counts), offset=chunk * SCAN_CHUNK)
    finish_chunk_scan(
        chunk, lane, wp.tile_sum(counts)[0], out_chunk_totals, out_chunk_offsets, ticket
    )


@wp.kernel
def scan_word_counts_exclusive(
    words: wp.array[wp.uint32],
    ticket: wp.array[wp.int32],
    out_prefix: wp.array[wp.int32],
    out_chunk_totals: wp.array[wp.int32],
    out_chunk_offsets: wp.array[wp.int32],
) -> None:
    # ``scan_chunks_exclusive`` over the set-bit counts of a bitmask's words. The two differ only in
    # the ``popcount32`` applied to the loaded tile.
    chunk, lane = wp.tid()
    counts = wp.tile_map(
        popcount32, wp.tile_load(words, shape=SCAN_CHUNK, offset=chunk * SCAN_CHUNK)
    )
    wp.tile_store(out_prefix, wp.tile_scan_exclusive(counts), offset=chunk * SCAN_CHUNK)
    finish_chunk_scan(
        chunk, lane, wp.tile_sum(counts)[0], out_chunk_totals, out_chunk_offsets, ticket
    )


@wp.func
def scanned_prefix(
    prefix: wp.array[wp.int32], chunk_offsets: wp.array[wp.int32], i: wp.int32
) -> wp.int32:
    # Entry ``i`` of the exclusive scan the chunk kernels above computed together.
    return prefix[i] + chunk_offsets[i // SCAN_CHUNK]


@wp.func
def chunk_count_value(x: wp.int32) -> wp.int32:
    # ``scan_chunks_serial``'s ``count`` over plain counts: the entry itself.
    return x


@wp.func
def scan_chunks_serial(
    values: wp.array[Any],
    count: wp.Function,
    out_prefix: wp.array[wp.int32],
    out_chunk_totals: wp.array[wp.int32],
    out_chunk_offsets: wp.array[wp.int32],
):
    # ``scan_chunks_exclusive`` (``count = chunk_count_value``) or ``scan_word_counts_exclusive``
    # (``count = popcount32`` over a bitmask) by one thread: the same three tables
    # ``scanned_prefix`` reads (each chunk's own exclusive scan, the chunk totals and their
    # exclusive scan), and no ticket drawn, which the tiled scans leave re-armed anyway.
    n = values.shape[0]
    running = wp.int32(0)
    for chunk in range(out_chunk_totals.shape[0]):
        out_chunk_offsets[chunk] = running
        lo = chunk * SCAN_CHUNK
        hi = wp.min(lo + SCAN_CHUNK, n)
        total = wp.int32(0)
        for w in range(lo, hi):
            out_prefix[w] = total
            total += count(values[w])
        out_chunk_totals[chunk] = total
        running += total


@wp.func
def set_bits_before(
    words: wp.array[wp.uint32],
    prefix: wp.array[wp.int32],
    chunk_offsets: wp.array[wp.int32],
    base: wp.int32,
    p: wp.int32,
) -> wp.int32:
    # Set bits ahead of bit ``p`` of the bitmask starting at word ``base``, counting from the start
    # of ``words``: the word scan to that word, plus the word's own bits below ``p``.
    w = base + (p >> 5)
    return scanned_prefix(prefix, chunk_offsets, w) + popcount_below(words[w], p & 31)


@wp.func
def mark_unique_edge_start_at(
    sorted_keys: wp.array[wp.uint64],
    state: wp.array[wp.int32],
    i: wp.int32,
    out_starts: wp.array[wp.int32],
):
    # Sorted position ``i``'s run-start flag, for ``mark_unique_edge_starts`` and
    # ``quadric_pass_head``.
    start = wp.int32(0)
    if i < state[DECIMATION_FACES] * 3 and sorted_run_start(sorted_keys, i):
        start = wp.int32(1)
    out_starts[i] = start


@wp.kernel
def mark_unique_edge_starts(
    sorted_keys: wp.array[wp.uint64], state: wp.array[wp.int32], out_starts: wp.array[wp.int32]
) -> None:
    # Flag the first position of every run of equal keys among the live corners -- ``int32``
    # flags, so the scan that follows needs no cast. See ``mark_edge_pair_starts`` above for the
    # one condition the two differ by.
    #
    # Not folded into the scan's chunk kernel (``scan_chunks_exclusive``) although the flags are an
    # elementwise map of the keys: that kernel loads its tile with ``wp.tile_load``, which is
    # lane-independent, and forming the flags in it would build the tile from per-lane values,
    # which collapses to one lane per block on the CPU device. The saving
    # is one replayed node a pass, about half a percent of a decimation.
    i = wp.int32(wp.tid())
    mark_unique_edge_start_at(sorted_keys, state, i, out_starts)


@wp.func
def emit_pass_edges_at(
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    start_prefix: wp.array[wp.int32],
    start_chunk_offsets: wp.array[wp.int32],
    state: wp.array[wp.int32],
    edge_capacity: wp.int32,
    vertex_capacity: wp.int32,
    i: wp.int32,
    out_unique_edges: wp.array2d[wp.int32],
    out_edge_face_count: wp.array[wp.int32],
    out_edge_faces: wp.array2d[wp.int32],
    out_adjacency_counts: wp.array[wp.int32],
    out_corner_slots: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
):
    # One launch per sorted live corner for everything the corner itself decides: the ascending
    # unique edge rows (the same ascending-key order ``unique_1d`` produces, which is what keeps the
    # edge numbering -- and so the hash in the lock keys -- identical to the composed path),
    # the edge's incident faces (``scatter.scatter_edge_incidence``, reached without the corner ->
    # edge map it reads), the corner's slot in its vertex's face list, and, from the last live
    # position, the live edge count. The exclusive scan of ``starts`` at ``i`` is the unique index
    # of the key at sorted position ``i`` once that position has started its run.
    #
    # Padded corners are skipped rather than sent to a dummy slot: every one of them names the same
    # dummy vertex and edge, so counting them would put thousands of atomics on one address.
    # Shared by ``emit_pass_edges`` (a thread a sorted corner) and ``quadric_pass_head``.
    live = state[DECIMATION_FACES] * 3
    if i >= live:
        return
    corner = order[i]
    # The capacity is a bound the *previous* pass measured, and a collapse removes at least three
    # undirected edges and adds none, so an overflow cannot fire. Handled anyway: an overflowing
    # corner goes to the dummy slot one past the capacity, in the incidence count as in the rows.
    run_starts = scanned_prefix(start_prefix, start_chunk_offsets, i) + starts[i]
    e = wp.min(run_starts - 1, edge_capacity)
    if starts[i] != 0 and e < edge_capacity:
        write_edge_row(faces, corner, e, out_unique_edges)
    record_edge_incidence(e, corner, out_edge_face_count, out_edge_faces)
    out_corner_slots[corner] = wp.atomic_add(
        out_adjacency_counts, vertex_capacity + faces[corner], 1
    )
    if i + 1 == live:
        out_state[DECIMATION_EDGES] = wp.min(run_starts, edge_capacity)


@wp.kernel
def emit_pass_edges(
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    start_prefix: wp.array[wp.int32],
    start_chunk_offsets: wp.array[wp.int32],
    state: wp.array[wp.int32],
    edge_capacity: wp.int32,
    vertex_capacity: wp.int32,
    out_unique_edges: wp.array2d[wp.int32],
    out_edge_face_count: wp.array[wp.int32],
    out_edge_faces: wp.array2d[wp.int32],
    out_adjacency_counts: wp.array[wp.int32],
    out_corner_slots: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # ``emit_pass_edges_at`` a thread a sorted corner.
    i = wp.int32(wp.tid())
    emit_pass_edges_at(
        faces,
        order,
        starts,
        start_prefix,
        start_chunk_offsets,
        state,
        edge_capacity,
        vertex_capacity,
        i,
        out_unique_edges,
        out_edge_face_count,
        out_edge_faces,
        out_adjacency_counts,
        out_corner_slots,
        out_state,
    )


@wp.kernel
def emit_bucketed_pass_edges(
    faces: wp.array[wp.int32],
    ends: wp.array[wp.int32],
    buckets: wp.array[wp.vec2i],
    edges: wp.array[wp.int32],
    vertex_capacity: wp.int32,
    out_unique_edges: wp.array2d[wp.int32],
    out_edge_face_count: wp.array[wp.int32],
    out_edge_faces: wp.array2d[wp.int32],
    out_adjacency_counts: wp.array[wp.int32],
    out_corner_slots: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # ``emit_pass_edges``' tables off the buckets of ``adjacency.mark_bucketed_edges``, a thread a
    # halfedge of a mesh with no padded face: the same rows in the same order
    # (``write_bucketed_edge``).
    i = wp.int32(wp.tid())
    if i == 0:
        out_state[DECIMATION_EDGES] = edges[edges.shape[0] - 1]
    out_corner_slots[i] = wp.atomic_add(out_adjacency_counts, vertex_capacity + faces[i], 1)
    if buckets[i][1] >= 0:
        return
    h, low, high, e, count, mate = bucketed_edge(faces, ends, buckets, edges, i)
    write_bucketed_edge(
        h, low, high, e, count, mate, out_unique_edges, out_edge_face_count, out_edge_faces
    )


@wp.func
def count_pass_edge(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    edge_face_count: wp.array[wp.int32],
    edge_faces: wp.array2d[wp.int32],
    feature_angle: wp.float32,
    e: wp.int32,
    tally_boundary: wp.int32,
    out_feature_count: wp.array[wp.int32],
    out_adjacency_counts: wp.array[wp.int32],
    out_edge_slots: wp.array[wp.vec2i],
    out_boundary_quadrics: wp.array[SymmetricQuadric],
    out_boundary_flags: wp.array[wp.int32],
) -> None:
    # Live unique edge ``e``'s share of the pass, once the incidence is complete: its feature vote
    # (the topology fill's count, ``is_feature_edge``), its two entries' slots in the vertex-vertex
    # CSR rows, and a boundary edge's constraint plane (``boundary_quadric``), added to both
    # endpoints' entries of a separate table and flagged there for ``gather_vertex_quadrics``,
    # which folds the table into the vertex quadrics and leaves it zeroed for the next pass. Two
    # terms added to zero give the same sum in either order, so the table is the same run to run
    # wherever no vertex ends three or more boundary edges -- every vertex of a manifold boundary.
    # ``tally_boundary`` counts each endpoint's boundary edges into its flag instead of setting it,
    # which is how ``gather_vertex_quadrics_exact`` finds the vertices whose table it must not
    # read. A degenerate edge ``(a, a)`` from a face with a repeated corner is one entry in row
    # ``a``, as the triplet build this replaces accumulated its two identical triplets into one.
    u = unique_edges[e, 0]
    v = unique_edges[e, 1]
    if is_feature_edge(vertices, faces, edge_face_count, edge_faces, e, feature_angle):
        wp.atomic_add(out_feature_count, u, 1)
        wp.atomic_add(out_feature_count, v, 1)
    if edge_face_count[e] == 1 and u != v:
        plane = boundary_quadric(vertices, faces, edge_faces[e, 0], u, v)
        wp.atomic_add(out_boundary_quadrics, u, plane)
        wp.atomic_add(out_boundary_quadrics, v, plane)
        if tally_boundary != 0:
            wp.atomic_add(out_boundary_flags, u, 1)
            wp.atomic_add(out_boundary_flags, v, 1)
        else:
            out_boundary_flags[u] = 1
            out_boundary_flags[v] = 1
    slot_u = wp.atomic_add(out_adjacency_counts, u, 1)
    slot_v = wp.int32(-1)
    if u != v:
        slot_v = wp.atomic_add(out_adjacency_counts, v, 1)
    out_edge_slots[e] = wp.vec2i(slot_u, slot_v)


@wp.kernel
def count_pass_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    edge_face_count: wp.array[wp.int32],
    edge_faces: wp.array2d[wp.int32],
    state: wp.array[wp.int32],
    feature_angle: wp.float32,
    out_feature_count: wp.array[wp.int32],
    out_adjacency_counts: wp.array[wp.int32],
    out_edge_slots: wp.array[wp.vec2i],
    out_boundary_quadrics: wp.array[SymmetricQuadric],
    out_boundary_flags: wp.array[wp.int32],
) -> None:
    # ``count_pass_edge`` per live unique edge, flagging boundary vertices.
    # ``count_pass_edges_exact`` is the deterministic setting's form, counting them.
    e = wp.int32(wp.tid())
    if e >= state[DECIMATION_EDGES]:
        return
    count_pass_edge(
        vertices,
        faces,
        unique_edges,
        edge_face_count,
        edge_faces,
        feature_angle,
        e,
        wp.int32(0),
        out_feature_count,
        out_adjacency_counts,
        out_edge_slots,
        out_boundary_quadrics,
        out_boundary_flags,
    )


@wp.kernel
def count_pass_edges_exact(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    edge_face_count: wp.array[wp.int32],
    edge_faces: wp.array2d[wp.int32],
    state: wp.array[wp.int32],
    feature_angle: wp.float32,
    out_feature_count: wp.array[wp.int32],
    out_adjacency_counts: wp.array[wp.int32],
    out_edge_slots: wp.array[wp.vec2i],
    out_boundary_quadrics: wp.array[SymmetricQuadric],
    out_boundary_flags: wp.array[wp.int32],
    out_hub_count: wp.array[wp.int32],
) -> None:
    # ``count_pass_edges`` with each boundary vertex's flag holding its boundary-edge count, for
    # ``gather_vertex_quadrics_exact``, which also lists this pass's hub vertices from the count
    # cleared here.
    e = wp.int32(wp.tid())
    if e == 0:
        out_hub_count[0] = 0
    if e >= state[DECIMATION_EDGES]:
        return
    count_pass_edge(
        vertices,
        faces,
        unique_edges,
        edge_face_count,
        edge_faces,
        feature_angle,
        e,
        wp.int32(1),
        out_feature_count,
        out_adjacency_counts,
        out_edge_slots,
        out_boundary_quadrics,
        out_boundary_flags,
    )


@wp.func
def scatter_pass_adjacency_at(
    faces: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    edge_slots: wp.array[wp.vec2i],
    corner_slots: wp.array[wp.int32],
    count_prefix: wp.array[wp.int32],
    count_chunk_offsets: wp.array[wp.int32],
    state: wp.array[wp.int32],
    vertex_capacity: wp.int32,
    t: wp.int32,
    out_adjacency: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
):
    # Run over the corners or the offset table, whichever is longer. Thread ``t`` places live edge
    # ``t``'s two vertex-vertex entries and live corner ``t``'s vertex-face entry at the slots the
    # counting kernels drew, and writes entry ``t`` of the offset table the scan left split in two
    # -- independent work that only needs the counts, so it shares one launch. Shared by
    # ``scatter_pass_adjacency`` and ``quadric_pass_head``.
    if t < out_offsets.shape[0]:
        out_offsets[t] = scanned_prefix(count_prefix, count_chunk_offsets, t)
    if t < state[DECIMATION_EDGES]:
        u = unique_edges[t, 0]
        v = unique_edges[t, 1]
        slots = edge_slots[t]
        out_adjacency[scanned_prefix(count_prefix, count_chunk_offsets, u) + slots[0]] = v
        if u != v:
            out_adjacency[scanned_prefix(count_prefix, count_chunk_offsets, v) + slots[1]] = u
    live_faces = state[DECIMATION_FACES]
    if t < live_faces * 3:
        row = scanned_prefix(count_prefix, count_chunk_offsets, vertex_capacity + faces[t])
        out_adjacency[row + corner_slots[t]] = t // 3


@wp.kernel
def scatter_pass_adjacency(
    faces: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    edge_slots: wp.array[wp.vec2i],
    corner_slots: wp.array[wp.int32],
    count_prefix: wp.array[wp.int32],
    count_chunk_offsets: wp.array[wp.int32],
    state: wp.array[wp.int32],
    vertex_capacity: wp.int32,
    out_adjacency: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
) -> None:
    # ``scatter_pass_adjacency_at`` a thread a corner or offset entry.
    t = wp.int32(wp.tid())
    scatter_pass_adjacency_at(
        faces,
        unique_edges,
        edge_slots,
        corner_slots,
        count_prefix,
        count_chunk_offsets,
        state,
        vertex_capacity,
        t,
        out_adjacency,
        out_offsets,
    )


# Rows longer than this are summed in their stored order instead of ascending face order:
# ``gather_vertex_quadrics`` finds each next face by a rescan of the row (``array.next_row_entry``),
# quadratic in its length, which a hub vertex (a cone apex with tens of thousands of faces) cannot
# afford. Under the deterministic setting ``gather_hub_quadrics`` sums such a row exactly instead.
QUADRIC_ORDERED_ROW_MAX = wp.int32(64)


@wp.func
def ordered_face_quadric_sum(
    face_quadrics: wp.array[SymmetricQuadric],
    vertex_faces: wp.array[wp.int32],
    lo: wp.int32,
    hi: wp.int32,
) -> SymmetricQuadric:
    # The faces' planes of the vertex-face row ``vertex_faces[lo:hi]``, summed in **ascending face
    # order** -- the row itself is in atomic arrival order -- so the sum is the same run to run on
    # every device; a row longer than ``QUADRIC_ORDERED_ROW_MAX`` is summed as stored.
    ordered = hi - lo <= QUADRIC_ORDERED_ROW_MAX
    q = SymmetricQuadric()
    last = wp.int32(-1)
    slot = wp.int32(-1)
    for j in range(lo, hi):
        f = vertex_faces[j]
        if ordered:
            last, slot = next_row_entry(vertex_faces, lo, hi, last, slot)
            f = last
        q = q + face_quadrics[f]
    return q


@wp.func
def take_boundary_quadric(
    boundary_quadrics: wp.array[SymmetricQuadric], boundary_flags: wp.array[wp.int32], v: wp.int32
) -> SymmetricQuadric:
    # The boundary planes ``count_pass_edges`` accumulated for flagged vertex ``v``, with its entry
    # and flag reset for the next pass: the table is persistent scratch whose zero state is the
    # invariant, not an output, which is why neither argument wears the output prefix.
    q = boundary_quadrics[v]
    boundary_quadrics[v] = SymmetricQuadric()
    boundary_flags[v] = 0
    return q


@wp.func
def gather_vertex_quadric_at(
    face_quadrics: wp.array[SymmetricQuadric],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    boundary_quadrics: wp.array[SymmetricQuadric],
    boundary_flags: wp.array[wp.int32],
    v: wp.int32,
    out_quadrics: wp.array[SymmetricQuadric],
):
    # Each vertex's quadric: its faces' planes, summed by one thread over its vertex-face row
    # (``ordered_face_quadric_sum``), so every cost and placement read from it is the same run to
    # run on every device, then the boundary planes ``count_pass_edges`` accumulated for it, whose
    # entry is reset here for the next pass. A degenerate face that names ``v`` twice is visited
    # once per occurrence; its plane is zero, so it adds nothing either way. The dummy vertex's row
    # is empty, so its quadric is zero, as is every unreferenced vertex's.
    #
    # Two sums stay in arrival order on CUDA: a row longer than ``QUADRIC_ORDERED_ROW_MAX``, and
    # the boundary table of a vertex where three or more boundary edges meet. The form for
    # ``ordito.config``'s deterministic setting off; ``gather_vertex_quadrics_exact`` is the form
    # for it on. Shared by ``gather_vertex_quadrics`` (a thread a vertex) and
    # ``quadric_pass_head``.
    q = ordered_face_quadric_sum(
        face_quadrics, vertex_faces, vertex_face_offsets[v], vertex_face_offsets[v + 1]
    )
    if boundary_flags[v] != 0:
        q = q + take_boundary_quadric(boundary_quadrics, boundary_flags, v)
    out_quadrics[v] = q


@wp.kernel
def gather_vertex_quadrics(
    face_quadrics: wp.array[SymmetricQuadric],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    boundary_quadrics: wp.array[SymmetricQuadric],
    boundary_flags: wp.array[wp.int32],
    out_quadrics: wp.array[SymmetricQuadric],
) -> None:
    # ``gather_vertex_quadric_at`` a thread a vertex.
    v = wp.int32(wp.tid())
    gather_vertex_quadric_at(
        face_quadrics,
        vertex_face_offsets,
        vertex_faces,
        boundary_quadrics,
        boundary_flags,
        v,
        out_quadrics,
    )


@wp.kernel
def gather_vertex_quadrics_exact(
    face_quadrics: wp.array[SymmetricQuadric],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    neighbor_offsets: wp.array[wp.int32],
    neighbors: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    edge_face_count: wp.array[wp.int32],
    edge_faces: wp.array2d[wp.int32],
    state: wp.array[wp.int32],
    base: wp.uint64,
    boundary_quadrics: wp.array[SymmetricQuadric],
    boundary_flags: wp.array[wp.int32],
    out_hubs: wp.array[wp.int32],
    out_hub_count: wp.array[wp.int32],
    out_quadrics: wp.array[SymmetricQuadric],
) -> None:
    # ``gather_vertex_quadrics`` with its two arrival-order sums put in a fixed order, the
    # deterministic setting's form. A row longer than ``QUADRIC_ORDERED_ROW_MAX`` is listed in
    # ``out_hubs`` and left to ``gather_hub_quadrics``, which adds its faces' planes exactly; and a
    # vertex where three or more boundary edges meet -- the count ``count_pass_edges_exact`` left
    # in its flag -- sums their planes in ascending neighbour order in place of the table filled in
    # arrival order. Every other
    # vertex gets ``gather_vertex_quadrics``' bits: two planes added to zero are the same sum in
    # either order. The table is still taken and reset, for the next pass. The list's order is
    # arrival order, which no sum reads.
    v = wp.int32(wp.tid())
    lo = vertex_face_offsets[v]
    hi = vertex_face_offsets[v + 1]
    q = SymmetricQuadric()
    if hi - lo > QUADRIC_ORDERED_ROW_MAX:
        out_hubs[append_slot(out_hub_count, 0)] = v
    else:
        q = ordered_face_quadric_sum(face_quadrics, vertex_faces, lo, hi)
    count = boundary_flags[v]
    if count != 0:
        planes = take_boundary_quadric(boundary_quadrics, boundary_flags, v)
        if count >= 3:
            # The planes of the vertex's boundary edges, each found from its vertex-vertex row (a
            # boundary edge ``count_pass_edges`` adds a plane for: one face, two distinct ends) and
            # recomputed bit for bit, summed in ascending neighbour order: the row is sorted in
            # place first, which no later reader of it minds (the link condition counts, the lock
            # and the claim take unions and minima). The table ``count_pass_edges`` filled holds
            # the same planes in arrival order.
            n_edges = state[DECIMATION_EDGES]
            sort_segment(neighbor_offsets, neighbors, v)
            planes = SymmetricQuadric()
            for j in range(neighbor_offsets[v], neighbor_offsets[v + 1]):
                w = neighbors[j]
                if w == v:
                    continue
                e = unique_edge_row(unique_edges, n_edges, v, w, base)
                if e < 0:
                    continue
                if edge_face_count[e] != 1:
                    continue
                planes = planes + boundary_quadric(
                    vertices, faces, edge_faces[e, 0], unique_edges[e, 0], unique_edges[e, 1]
                )
        q = q + planes
    out_quadrics[v] = q


# A hub's faces' planes summed exactly by one block (``gather_hub_quadrics``): its lanes stride
# the row, a block maximum finds the group's exponent field (``reduce.group_sum_field``, one for the
# quadric's ten components), each lane adds its terms' two fixed-point words at that scale
# (``reduce.group_sum_words``, the shared exact group sum's arithmetic) and a block sum of the
# integer words is exact in any order, to ``2^-(124 - 2h)`` of the largest component for ``2^h``
# terms. A block rather than a thread: summed in one thread -- the words in two passes, or a shell
# sort of the row and an ascending sum -- a hub cost 3.3x the arrival-order gather's time on a mesh
# with two 400-face cones, the whole call 1.4x, and a sort is superlinear in a cone apex of tens
# of thousands of faces. The block form made that call 0.88x the arrival-order one, and costs
# meshes with no hub the one more graph node a pass (at most 1.01x, 4 k to 330 k faces). Not
# ``_launch.group_sums``: the pass is a captured graph that may not allocate, and ten ``float64``
# components are not one of its dtypes.
QuadricWords = wp.types.vector(length=10, dtype=wp.int64)
HUB_BLOCKS = 64
HUB_BLOCK_DIM = 128


@wp.kernel
def gather_hub_quadrics(
    hubs: wp.array[wp.int32],
    hub_count: wp.array[wp.int32],
    face_quadrics: wp.array[SymmetricQuadric],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    quadrics: wp.array[SymmetricQuadric],
) -> None:
    # Each listed hub's faces' planes, summed exactly by one block and added to the boundary
    # planes ``gather_vertex_quadrics_exact`` left in ``quadrics``. ``HUB_BLOCKS`` blocks walk the
    # list, which is empty on most meshes; a block's lanes stride the row by ``wp.block_dim()``, so
    # on the CPU device one lane walks it all and the block reductions are its own values.
    block, lane = wp.tid()
    lanes = wp.block_dim()
    h = block
    while h < hub_count[0]:
        v = hubs[h]
        lo = vertex_face_offsets[v]
        hi = vertex_face_offsets[v + 1]
        field = wp.int32(0)
        for j in range(lo + lane, hi, lanes):
            term = face_quadrics[vertex_faces[j]]
            for c in range(10):
                field = wp.max(field, group_sum_field(term[c]))
        field = block_max(field)
        headroom = wp.int32(0)
        while (wp.int32(1) << headroom) < hi - lo:
            headroom += 1
        high = QuadricWords()
        low = QuadricWords()
        if field != GROUP_SUM_NONFINITE:
            for j in range(lo + lane, hi, lanes):
                term = face_quadrics[vertex_faces[j]]
                term_high = QuadricWords()
                term_low = QuadricWords()
                for c in range(10):
                    words = group_sum_words(term[c], field, headroom, 1)
                    term_high[c] = words[0]
                    term_low[c] = words[1]
                high = high + term_high
                low = low + term_low
        high = block_sum(high)
        low = block_sum(low)
        if lane == 0:
            faces_sum = SymmetricQuadric()
            if field == GROUP_SUM_NONFINITE:
                for c in range(10):
                    faces_sum[c] = wp.float64(wp.nan)
            else:
                # The words read back as the ``float64`` sum, component by component, as
                # ``reduce.group_sum_value`` reads a buffer's (``reduce.group_sum_from_words``).
                for c in range(10):
                    faces_sum[c] = group_sum_from_words(high[c], low[c], field, headroom, 1)
            quadrics[v] = faces_sum + quadrics[v]
        h += HUB_BLOCKS


@wp.func
def quadric_collapse_candidate_at(
    unique_edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    quadrics: wp.array[SymmetricQuadric],
    feature_count: wp.array[wp.int32],
    edge_face_count: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    state: wp.array[wp.int32],
    min_quality: wp.float32,
    exact: wp.int32,
    k: wp.int32,
    out_survivor: wp.array[wp.int32],
    out_removed: wp.array[wp.int32],
    out_pos: wp.array[wp.vec3],
    out_sort_keys: wp.array[wp.float32],
    out_sort_order: wp.array[wp.int32],
    out_lock_key: wp.array[wp.int64],
):
    # Garland-Heckbert candidate: the cost of collapsing edge ``k`` and where its survivor lands.
    # The cost goes straight into the sort's key buffer beside an identity payload, so nothing is
    # copied between here and that sort; it is left at +inf for a rejected edge (and for every
    # padded row past the live edge count), so the sort puts every rejection past every candidate.
    # A candidate's cost is left in its lock key's slot too, as bits: the sort moves the costs, and
    # ``admit_candidate`` forms the key from this one in edge order.
    # Shared by ``quadric_collapse_candidates`` (a thread an edge) and ``quadric_pass_head``.
    out_survivor[k] = -1
    out_sort_keys[k] = wp.inf
    out_sort_order[k] = k
    if k >= state[DECIMATION_EDGES]:
        return
    u = unique_edges[k, 0]
    v = unique_edges[k, 1]
    is_boundary = edge_face_count[k] == 1

    # The feature rule is ``collapse_survivor``'s, shared with ``collapse_candidates``. What
    # differs is only the free placement: that one takes the midpoint, this one the quadric's
    # minimizer.
    s, r, placement = collapse_survivor(feature_count, u, v, is_boundary)
    if placement == COLLAPSE_REJECTED:
        return
    free_position = placement == COLLAPSE_FREE

    if not satisfies_link_condition(offsets, columns, u, v, is_boundary):
        return

    quadric = quadrics[u] + quadrics[v]
    midpoint = (to_vec3d(vertices[u]) + to_vec3d(vertices[v])) * wp.float64(0.5)
    optimum = midpoint
    if free_position:
        # The position minimizing the quadric: solve ``A p = -b``. The midpoint stays when ``A`` is
        # singular relative to its own scale, which is the planar case -- there the minimum is a
        # whole plane and inverting a near-singular matrix would place the vertex arbitrarily far
        # away.
        system = wp.mat33d(
            quadric[0],
            quadric[1],
            quadric[2],
            quadric[1],
            quadric[3],
            quadric[4],
            quadric[2],
            quadric[4],
            quadric[5],
        )
        scale = wp.abs(quadric[0]) + wp.abs(quadric[3]) + wp.abs(quadric[5])
        if not (scale <= wp.float64(0.0)):
            if not (wp.abs(wp.determinant(system)) <= QUADRIC_SINGULAR_EPS * scale * scale * scale):
                rhs = wp.vec3d(quadric[6], quadric[7], quadric[8])
                optimum = -(wp.inverse(system) * rhs)
    else:
        optimum = to_vec3d(vertices[s])
    target = to_vec3(optimum)

    # The fold veto and the thin-part veto (``collapse_joins_opposite_sheets``), from one walk.
    folds, joins_sheets = collapse_fold_and_sheets(
        vertices, faces, vertex_face_offsets, vertex_faces, s, r, target, exact
    )
    if folds or joins_sheets:
        return
    if min_quality > 0.0:
        if collapse_degrades_a_face(
            vertices, faces, vertex_face_offsets, vertex_faces, s, r, target, min_quality
        ):
            return

    # ``[p, 1]^T Q [p, 1]`` at the optimum: the accumulated squared distance to every plane folded
    # into ``Q``. Clamped at zero, since a float64 sum of positive-semidefinite terms can still land
    # a hair below it and a negative "error" would sort ahead of every real candidate.
    x = optimum[0]
    y = optimum[1]
    z = optimum[2]
    two = wp.float64(2.0)
    quadratic = (
        quadric[0] * x * x
        + quadric[3] * y * y
        + quadric[5] * z * z
        + two * (quadric[1] * x * y + quadric[2] * x * z + quadric[4] * y * z)
    )
    linear = two * (quadric[6] * x + quadric[7] * y + quadric[8] * z)
    cost = wp.float32(wp.max(wp.float64(0.0), quadratic + linear + quadric[9]))
    out_survivor[k] = s
    out_removed[k] = r
    out_pos[k] = target
    out_sort_keys[k] = cost
    out_lock_key[k] = wp.int64(wp.cast(cost, wp.int32))


@wp.kernel
def quadric_collapse_candidates(
    unique_edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    quadrics: wp.array[SymmetricQuadric],
    feature_count: wp.array[wp.int32],
    edge_face_count: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    state: wp.array[wp.int32],
    min_quality: wp.float32,
    out_survivor: wp.array[wp.int32],
    out_removed: wp.array[wp.int32],
    out_pos: wp.array[wp.vec3],
    out_sort_keys: wp.array[wp.float32],
    out_sort_order: wp.array[wp.int32],
    out_lock_key: wp.array[wp.int64],
) -> None:
    # ``quadric_collapse_candidate_at`` a thread an edge.
    k = wp.int32(wp.tid())
    quadric_collapse_candidate_at(
        unique_edges,
        vertices,
        faces,
        quadrics,
        feature_count,
        edge_face_count,
        offsets,
        columns,
        vertex_face_offsets,
        vertex_faces,
        state,
        min_quality,
        wp.int32(0),
        k,
        out_survivor,
        out_removed,
        out_pos,
        out_sort_keys,
        out_sort_order,
        out_lock_key,
    )


@wp.kernel
def quadric_collapse_candidates_exact(
    unique_edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    quadrics: wp.array[SymmetricQuadric],
    feature_count: wp.array[wp.int32],
    edge_face_count: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    vertex_face_offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    state: wp.array[wp.int32],
    min_quality: wp.float32,
    out_survivor: wp.array[wp.int32],
    out_removed: wp.array[wp.int32],
    out_pos: wp.array[wp.vec3],
    out_sort_keys: wp.array[wp.float32],
    out_sort_order: wp.array[wp.int32],
    out_lock_key: wp.array[wp.int64],
) -> None:
    # ``quadric_collapse_candidates`` for ``ordito.config``'s deterministic setting: the thin-part
    # veto reads order-free sums (``collapse_fold_and_sheets``). A kernel of its own because the
    # branch inside the other changed how its arithmetic contracts, and so its answers.
    k = wp.int32(wp.tid())
    quadric_collapse_candidate_at(
        unique_edges,
        vertices,
        faces,
        quadrics,
        feature_count,
        edge_face_count,
        offsets,
        columns,
        vertex_face_offsets,
        vertex_faces,
        state,
        min_quality,
        wp.int32(1),
        k,
        out_survivor,
        out_removed,
        out_pos,
        out_sort_keys,
        out_sort_order,
        out_lock_key,
    )


@wp.kernel
def quadric_pass_head(
    sorted_keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    feature_angle: wp.float32,
    edge_capacity: wp.int32,
    vertex_capacity: wp.int32,
    tally_boundary: wp.int32,
    scatter_width: wp.int32,
    starts: wp.array[wp.int32],
    start_prefix: wp.array[wp.int32],
    start_chunk_totals: wp.array[wp.int32],
    start_chunk_offsets: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    edge_face_count: wp.array[wp.int32],
    edge_faces: wp.array2d[wp.int32],
    adjacency_counts: wp.array[wp.int32],
    corner_slots: wp.array[wp.int32],
    feature_count: wp.array[wp.int32],
    edge_slots: wp.array[wp.vec2i],
    boundary_quadrics: wp.array[SymmetricQuadric],
    boundary_flags: wp.array[wp.int32],
    hub_count: wp.array[wp.int32],
    count_prefix: wp.array[wp.int32],
    count_chunk_totals: wp.array[wp.int32],
    count_chunk_offsets: wp.array[wp.int32],
    state: wp.array[wp.int32],
    score: wp.int32,
    min_quality: wp.float32,
    vertex_face_offsets: wp.array[wp.int32],
    face_quadrics: wp.array[SymmetricQuadric],
    quadrics: wp.array[SymmetricQuadric],
    candidates: wp.array[wp.int32],
    removed: wp.array[wp.int32],
    target_pos: wp.array[wp.vec3],
    sort_keys: wp.array[wp.float32],
    sort_order: wp.array[wp.int32],
    lock_key: wp.array[wp.int64],
    out_adjacency: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
) -> None:
    # dim=1. A quadric decimation pass's grouping from its corner sort on, by one thread, each step
    # walking its launch's threads in index order: ``mark_unique_edge_starts``, the start scan,
    # ``emit_pass_edges``, ``count_pass_edges`` (``count_pass_edges_exact`` with
    # ``tally_boundary``, which clears the hub count), the adjacency count scan and
    # ``scatter_pass_adjacency``: the CPU engine. The CPU device runs a launch's threads in turn, so
    # those launches bought it no parallelism. ``state`` is read and written in place, as the
    # launches do. With ``score`` (the deterministic setting off) it goes on through
    # ``gather_vertex_quadrics`` and ``quadric_collapse_candidates``; the setting's exact gather
    # has a tiled step, which stays a launch of its own. ``vertex_face_offsets`` is the tail of
    # ``out_offsets`` from ``vertex_capacity``.
    n = starts.shape[0]
    for i in range(n):
        mark_unique_edge_start_at(sorted_keys, state, i, starts)
    scan_chunks_serial(
        starts, chunk_count_value, start_prefix, start_chunk_totals, start_chunk_offsets
    )
    for i in range(n):
        emit_pass_edges_at(
            faces,
            order,
            starts,
            start_prefix,
            start_chunk_offsets,
            state,
            edge_capacity,
            vertex_capacity,
            i,
            unique_edges,
            edge_face_count,
            edge_faces,
            adjacency_counts,
            corner_slots,
            state,
        )
    if tally_boundary != 0:
        hub_count[0] = 0
    for e in range(state[DECIMATION_EDGES]):
        count_pass_edge(
            vertices,
            faces,
            unique_edges,
            edge_face_count,
            edge_faces,
            feature_angle,
            e,
            tally_boundary,
            feature_count,
            adjacency_counts,
            edge_slots,
            boundary_quadrics,
            boundary_flags,
        )
    scan_chunks_serial(
        adjacency_counts, chunk_count_value, count_prefix, count_chunk_totals, count_chunk_offsets
    )
    for t in range(scatter_width):
        scatter_pass_adjacency_at(
            faces,
            unique_edges,
            edge_slots,
            corner_slots,
            count_prefix,
            count_chunk_offsets,
            state,
            vertex_capacity,
            t,
            out_adjacency,
            out_offsets,
        )
    if score != 0:
        for v in range(vertex_capacity):
            gather_vertex_quadric_at(
                face_quadrics,
                vertex_face_offsets,
                out_adjacency,
                boundary_quadrics,
                boundary_flags,
                v,
                quadrics,
            )
        for k in range(edge_capacity):
            quadric_collapse_candidate_at(
                unique_edges,
                vertices,
                faces,
                quadrics,
                feature_count,
                edge_face_count,
                out_offsets,
                out_adjacency,
                vertex_face_offsets,
                out_adjacency,
                state,
                min_quality,
                wp.int32(0),
                k,
                candidates,
                removed,
                target_pos,
                sort_keys,
                sort_order,
                lock_key,
            )


@wp.func
def rank_candidate_at(order: wp.array[wp.int32], i: wp.int32, out_rank: wp.array[wp.int32]):
    # The position ``i`` in the pass's ascending cost order of the edge it holds, which is what lets
    # every round rank its winners with a scan rather than a sort (``commit_budgeted_collapses``).
    # The writes land in cost order, all over the edges, so this is the one table filled here: on a
    # mesh past the cache each more would cost as much again, and ``admit_candidate`` forms the rest
    # edge by edge. Shared by ``rank_candidates`` and ``quadric_pass_tail``.
    out_rank[order[i]] = i


@wp.kernel
def rank_candidates(order: wp.array[wp.int32], out_rank: wp.array[wp.int32]) -> None:
    # ``rank_candidate_at`` a thread a sorted position.
    i = wp.int32(wp.tid())
    rank_candidate_at(order, i, out_rank)


@wp.func
def admit_candidate(
    sort_order: wp.array[wp.int32],
    sorted_cost: wp.array[wp.float32],
    state: wp.array[wp.int32],
    k: wp.int32,
    candidates: wp.array[wp.int32],
    lock_key: wp.array[wp.int64],
):
    # Stage one of the selection, in the pass's first round: retire candidate ``k`` outside the
    # cheapest half of the live edges, and turn the cost its scoring left in ``lock_key`` into its
    # lock key for the pass, bucketed against the most expensive candidate of the half
    # (``bucketed_lock_key``). Ranking by cost rather than by edge index is the whole difference
    # between a quadric decimation and a shortest-edge one. The sort is stable, so of
    # the edges tied with the half's most expensive those up to its last one's index are in.
    if candidates[k] < 0:
        return
    pool = wp.max(wp.int32(1), state[DECIMATION_EDGES] // 2)
    cost = wp.cast(wp.int32(lock_key[k]), wp.float32)
    reference = sorted_cost[pool - 1]
    place = ordered_float_bits(cost)
    cut = ordered_float_bits(reference)
    if place > cut or (place == cut and k > sort_order[pool - 1]):
        candidates[k] = -1
        return
    lock_key[k] = bucketed_lock_key(k, cost, reference)


@wp.func
def unlocked_candidate(
    candidates: wp.array[wp.int32],
    removed: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    locked: wp.array[wp.int32],
    k: wp.int32,
) -> wp.int32:
    # Candidate ``k``'s survivor if it may take part in another independent-set round, else -1:
    # retired is every candidate with an endpoint in the closed 1-rings of a collapse already
    # committed this pass, which by symmetry is every candidate that conflicts with one
    # (``scatter.endpoints_hold``).
    #
    # Not conflicting is exactly what makes reusing the pass's scoring legal: no face incident to
    # the candidate's endpoints has a vertex a commit moved or deleted, and no commit added or
    # removed an edge at its endpoints, so its quadrics, cost, target position, link condition and
    # normal-flip veto are all still the ones the scoring pass computed. Fail that test and the
    # candidate must wait for the next geometry rebuild.
    s = candidates[k]
    if s < 0:
        return -1
    if not endpoints_hold(locked, s, removed[k], wp.int32(0)):
        return -1
    return s


@wp.func
def drop_locked_and_claim_at(
    candidates: wp.array[wp.int32],
    removed: wp.array[wp.int32],
    lock_key: wp.array[wp.int64],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    locked: wp.array[wp.int32],
    sort_order: wp.array[wp.int32],
    sorted_cost: wp.array[wp.float32],
    state: wp.array[wp.int32],
    round_state: wp.array[wp.int32],
    k: wp.int32,
    out_survivor: wp.array[wp.int32],
    out_min_key: wp.array[wp.int64],
    out_winner_words: wp.array[wp.uint32],
):
    # First step of a round, at thread ``k``: restore the pass's candidate list minus the ones a
    # commit invalidated (``unlocked_candidate``), and claim each survivor's closed 1-rings under
    # its lock key (``scatter.lock_two_rings``), which reads only this candidate's own survivor and
    # so needs no barrier after the restore. On the first round ``locked`` is all-zero and the
    # restore is the candidate list cut to the cheapest half (``admit_candidate``). Also clears the
    # winner bitmask ``mark_collapse_winners`` sets, whose last reader was the previous round's
    # commit; run over the edges or the mask's words, whichever is more. Shared by
    # ``drop_locked_and_claim`` (a thread an edge) and ``quadric_pass_tail`` (the CPU's one thread).
    if k < out_winner_words.shape[0]:
        out_winner_words[k] = wp.uint32(0)
    if k >= candidates.shape[0]:
        return
    if round_state[LOOP_ROUND] == 0 and round_state[COLLAPSE_NEEDS_ORDER] == 0:
        admit_candidate(sort_order, sorted_cost, state, k, candidates, lock_key)
    s = unlocked_candidate(candidates, removed, offsets, columns, locked, k)
    out_survivor[k] = s
    if s >= 0:
        lock_two_rings(offsets, columns, s, removed[k], lock_key[k], out_min_key)


@wp.kernel(enable_backward=False)
def drop_locked_and_claim(
    candidates: wp.array[wp.int32],
    removed: wp.array[wp.int32],
    lock_key: wp.array[wp.int64],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    locked: wp.array[wp.int32],
    sort_order: wp.array[wp.int32],
    sorted_cost: wp.array[wp.float32],
    state: wp.array[wp.int32],
    round_state: wp.array[wp.int32],
    out_survivor: wp.array[wp.int32],
    out_min_key: wp.array[wp.int64],
    out_winner_words: wp.array[wp.uint32],
) -> None:
    # ``drop_locked_and_claim_at`` a thread an edge or word: the first launch of a round.
    k = wp.int32(wp.tid())
    drop_locked_and_claim_at(
        candidates,
        removed,
        lock_key,
        offsets,
        columns,
        locked,
        sort_order,
        sorted_cost,
        state,
        round_state,
        k,
        out_survivor,
        out_min_key,
        out_winner_words,
    )


@wp.func
def cost_place(rank: wp.array[wp.int32], k: wp.int32) -> wp.int32:
    # Edge ``k``'s bit in the round's bitmasks: its place in the pass's cost order, or its own index
    # where the pass has no order (an empty ``rank``), whose rounds commit whole or not at all.
    if rank.shape[0] > 0:
        return rank[k]
    return k


@wp.func
def mark_collapse_winners_at(
    survivor: wp.array[wp.int32],
    removed: wp.array[wp.int32],
    lock_key: wp.array[wp.int64],
    min_key: wp.array[wp.int64],
    edge_face_count: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    k: wp.int32,
    out_survivor: wp.array[wp.int32],
    out_winner_words: wp.array[wp.uint32],
):
    # The win test at edge ``k``, kept separate from the commit so the round can apply its budget
    # *after* the independent set is known. Trimming members from an independent set keeps it
    # independent; trimming the candidate list beforehand would change which set is found.
    #
    # Each winner sets bit ``rank[k]`` -- its place in the pass's cost order -- of the first half of
    # one bitmask, and a winner that removes a single face (a boundary edge's collapse) sets the
    # same bit of the second half, so one word scan gives every winner the count of winners, and
    # of single-face winners, cheaper than itself (``winner_faces_before``). Shared by
    # ``mark_collapse_winners`` and ``quadric_collapse_rounds``.
    s = survivor[k]
    if s < 0:
        return
    if not endpoints_hold(min_key, s, removed[k], lock_key[k]):
        out_survivor[k] = -1
        return
    p = cost_place(rank, k)
    set_bit(out_winner_words, p)
    if edge_face_count[k] == 1:
        set_bit(out_winner_words, (out_winner_words.shape[0] // 2) * 32 + p)


@wp.kernel(enable_backward=False)
def mark_collapse_winners(
    survivor: wp.array[wp.int32],
    removed: wp.array[wp.int32],
    lock_key: wp.array[wp.int64],
    min_key: wp.array[wp.int64],
    edge_face_count: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    out_survivor: wp.array[wp.int32],
    out_winner_words: wp.array[wp.uint32],
) -> None:
    # ``mark_collapse_winners_at`` a thread an edge.
    k = wp.int32(wp.tid())
    mark_collapse_winners_at(
        survivor,
        removed,
        lock_key,
        min_key,
        edge_face_count,
        rank,
        k,
        out_survivor,
        out_winner_words,
    )


@wp.func
def winner_faces_before(
    rank: wp.int32,
    words: wp.array[wp.uint32],
    prefix: wp.array[wp.int32],
    chunk_offsets: wp.array[wp.int32],
) -> wp.int32:
    # Faces removed by the round's winners cheaper than the winner at cost rank ``rank``: two per
    # winner, less one per single-face winner, both read off ``mark_collapse_winners``' bitmask by
    # its word scan (``set_bits_before``). The pass's cost ranking is a stable total order, so the
    # winners ahead of ``rank`` are exactly the ones a serial queue would commit first.
    winners = set_bits_before(words, prefix, chunk_offsets, 0, rank)
    single = set_bits_before(words, prefix, chunk_offsets, words.shape[0] // 2, rank)
    return 2 * winners - (single - scanned_prefix(prefix, chunk_offsets, words.shape[0] // 2))


@wp.func
def winner_faces(
    words: wp.array[wp.uint32], prefix: wp.array[wp.int32], chunk_offsets: wp.array[wp.int32]
) -> wp.int32:
    # Faces removed by all the round's winners (``winner_faces_before``).
    last = words.shape[0] - 1
    winners = scanned_prefix(prefix, chunk_offsets, words.shape[0] // 2)
    single = scanned_prefix(prefix, chunk_offsets, last) + popcount32(words[last]) - winners
    return 2 * winners - single


@wp.func
def commit_budgeted_collapses_at(
    survivor: wp.array[wp.int32],
    removed: wp.array[wp.int32],
    target_pos: wp.array[wp.vec3],
    edge_face_count: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    winner_words: wp.array[wp.uint32],
    prefix: wp.array[wp.int32],
    chunk_offsets: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    state: wp.array[wp.int32],
    target_faces: wp.int32,
    round_state: wp.array[wp.int32],
    k: wp.int32,
    out_remap: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3],
    out_count: wp.array[wp.int32],
    out_locked: wp.array[wp.int32],
    out_min_key: wp.array[wp.int64],
):
    # Apply the round's independent set up to its face budget, cheapest first, then mark the closed
    # 1-rings of every commit for the next round's conflict test (``unlocked_candidate``). Run over
    # the edges or the vertices, whichever is wider: the vertex threads re-arm the claim keys for
    # the next round, which is legal here because ``mark_collapse_winners`` was their last reader.
    # Plain stores for the marks: every write is the same value.
    #
    # The budget is in **faces**, shared by the pass's rounds: ``n_faces - target`` less the faces
    # every earlier round removed, which ``end_collapse_round`` has stored. A collapse removes the
    # faces on its edge -- two, or one on a boundary -- and a winner commits when the cheaper
    # winners and itself fit. Counted in collapses instead, a boundary collapse would be charged
    # two faces and every pass but the last would stop short of its share, leaving a tail of passes
    # that commit one collapse each. A winner that would overshoot is still committed when it is the
    # pass's first, so a pass with a surplus of one face on a closed mesh still finishes the job;
    # that cannot manufacture a commit, because the budget only *trims* a chosen independent set.
    # With no ``rank`` nothing says which winners are cheaper: a round that would overshoot commits
    # none and asks for the order.
    # ``out_count`` is ``[commits, removed faces]`` for the pass. Shared by
    # ``commit_budgeted_collapses`` and ``quadric_collapse_rounds``.
    if k < out_min_key.shape[0]:
        out_min_key[k] = UNCLAIMED_KEY
    if k >= survivor.shape[0]:
        return
    removed_faces = round_state[COLLAPSE_REMOVED_FACES]
    budget = state[DECIMATION_FACES] - target_faces - removed_faces
    if rank.shape[0] == 0 and winner_faces(winner_words, prefix, chunk_offsets) > budget:
        if k == 0 and budget > 0:
            round_state[COLLAPSE_NEEDS_ORDER] = 1
        return
    s = survivor[k]
    if s < 0:
        return
    before = winner_faces_before(cost_place(rank, k), winner_words, prefix, chunk_offsets)
    own = wp.max(wp.int32(1), wp.min(edge_face_count[k], wp.int32(2)))
    if before + own > budget and not (removed_faces == 0 and before == 0 and budget > 0):
        return
    r = removed[k]
    out_remap[r] = s
    out_positions[s] = target_pos[k]
    append_slot(out_count, 0)
    wp.atomic_add(out_count, 1, own)
    stamp_two_rings(offsets, columns, s, r, 1, out_locked)


@wp.kernel(enable_backward=False)
def commit_budgeted_collapses(
    survivor: wp.array[wp.int32],
    removed: wp.array[wp.int32],
    target_pos: wp.array[wp.vec3],
    edge_face_count: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    winner_words: wp.array[wp.uint32],
    prefix: wp.array[wp.int32],
    chunk_offsets: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    state: wp.array[wp.int32],
    target_faces: wp.int32,
    round_state: wp.array[wp.int32],
    out_remap: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3],
    out_count: wp.array[wp.int32],
    out_locked: wp.array[wp.int32],
    out_min_key: wp.array[wp.int64],
) -> None:
    # ``commit_budgeted_collapses_at`` a thread an edge or vertex.
    k = wp.int32(wp.tid())
    commit_budgeted_collapses_at(
        survivor,
        removed,
        target_pos,
        edge_face_count,
        rank,
        winner_words,
        prefix,
        chunk_offsets,
        offsets,
        columns,
        state,
        target_faces,
        round_state,
        k,
        out_remap,
        out_positions,
        out_count,
        out_locked,
        out_min_key,
    )


@wp.func
def end_collapse_round_at(
    max_rounds: wp.int32, count: wp.array[wp.int32], out_state: wp.array[wp.int32]
):
    # Last step of a round: decide whether another round against this same scoring is worth
    # running, and store the round's totals for the next one's budget. ``begin_decimation_pass``
    # seeds the slot table.
    #
    # It stops when the round committed nothing -- a further round cannot, since the state it
    # reads is then unchanged -- or at the round cap. A budget-exhausted pass stops through that
    # same test: its budget is zero, so nothing commits.
    # A round that asks for the pass's cost order is run again with it, so it does not count.
    if out_state[COLLAPSE_NEEDS_ORDER] > 0:
        out_state[LOOP_CONDITION] = 0
        return
    out_state[LOOP_ROUND] = out_state[LOOP_ROUND] + wp.int32(1)
    progressed = count[0] > out_state[COLLAPSE_COMMITS]
    out_state[COLLAPSE_COMMITS] = count[0]
    out_state[COLLAPSE_REMOVED_FACES] = count[1]
    keep_going = progressed and out_state[LOOP_ROUND] < max_rounds
    out_state[LOOP_CONDITION] = wp.where(keep_going, wp.int32(1), wp.int32(0))


@wp.kernel
def end_collapse_round(
    max_rounds: wp.int32, count: wp.array[wp.int32], out_state: wp.array[wp.int32]
) -> None:
    # dim=1, ``end_collapse_round_at``: the last launch of a round.
    _ = wp.int32(wp.tid())
    end_collapse_round_at(max_rounds, count, out_state)


@wp.kernel
def resume_collapse_rounds(out_state: wp.array[wp.int32]) -> None:
    # Take the rounds up again where one asked for the cost ranks (``COLLAPSE_NEEDS_ORDER``). Where
    # that was the pass's first, its candidates are cut already (``drop_locked_and_claim_at``).
    out_state[COLLAPSE_NEEDS_ORDER] = -1
    out_state[LOOP_CONDITION] = 1


@wp.kernel
def remap_and_mark_faces(
    faces: wp.array[wp.int32],
    remap: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_flags: wp.array[wp.int32],
) -> None:
    # ``mark_surviving_faces`` for the pass's compaction, also writing the remapped corners, which
    # the pass's own compaction reads (the marks are over ``begin_decimation_pass``' zeroing). A
    # padded face is the dummy triangle, never distinct, so it keeps neither itself nor the dummy
    # vertex. ``quadric_pass_tail`` runs the same two calls a face.
    f = wp.int32(wp.tid())
    i0, i1, i2, _distinct = mark_surviving_face(faces, remap, f, out_flags)
    write_corner_triple(out_faces, f, i0, i1, i2)


@wp.func
def compacted_vertex(
    flags: wp.array[wp.int32],
    prefix: wp.array[wp.int32],
    chunk_offsets: wp.array[wp.int32],
    n_faces: wp.int32,
    v: wp.int32,
) -> wp.int32:
    # New index of vertex ``v`` after the compaction, or -1 if no surviving face names it. The
    # vertex half of the scan continues the face half's count, so subtract where that ends.
    if flags[n_faces + v] == 0:
        return -1
    return scanned_prefix(prefix, chunk_offsets, n_faces + v) - scanned_prefix(
        prefix, chunk_offsets, n_faces
    )


@wp.func
def compact_decimation_pass_at(
    remapped: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
    flags: wp.array[wp.int32],
    prefix: wp.array[wp.int32],
    chunk_offsets: wp.array[wp.int32],
    dummy_vertex: wp.int32,
    collapse_remap: wp.array[wp.int32],
    source: wp.array[wp.int32],
    index: wp.array[wp.int32],
    t: wp.int32,
    out_faces: wp.array[wp.int32],
    out_vertices: wp.array[wp.vec3],
    out_source: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
):
    # Both compactions at once, publishing both counts. The exclusive scan of
    # ``remap_and_mark_faces``' flags runs faces first and vertices after, so a surviving face's
    # row is its scan entry and a kept vertex's slot is ``compacted_vertex``; launched over the
    # faces or the vertices, whichever is wider.
    #
    # A surviving face moves to its row with its corners already renumbered, and every row past the
    # survivors becomes the dummy triangle. Survivors move strictly left and are read from a
    # separate buffer, as the vertices are read from ``positions``, so nothing here can race.
    #
    # The pass's provenance rides the same threads when a caller asked for it (``index`` and
    # ``out_source`` are empty otherwise, which is the whole selector):
    #
    # - a surviving face carries its source-face id to the row the face itself moved to. ``source``
    #   is a copy of the column taken before this launch, because the column cannot be read and
    #   written in one pass.
    # - each *input* vertex's entry of ``index`` is composed with this pass, in place: an input
    #   vertex sits at some live slot, the pass's collapse sends that slot to its survivor, and the
    #   compaction renumbers the survivor (``compacted_vertex``, a pure function of the scan, so no
    #   renumbering table is written first). Composing here rather than returning either map keeps
    #   the map a single array of the *input* length -- fixed width, so the pass stays capturable --
    #   instead of a chain of per-pass maps the caller would have to fold itself. ``index`` is
    #   genuinely in place, which is why it carries no ``out_`` prefix.
    #
    # Shared by ``compact_decimation_pass`` (a thread a face or vertex) and ``quadric_pass_tail``.
    n_faces = out_faces.shape[0] // 3
    n_vertices = flags.shape[0] - n_faces
    kept_faces = scanned_prefix(prefix, chunk_offsets, n_faces)
    if t == 0:
        last = flags.shape[0] - 1
        kept = scanned_prefix(prefix, chunk_offsets, last) + flags[last]
        out_state[DECIMATION_FACES] = kept_faces
        out_state[DECIMATION_VERTICES] = kept - kept_faces
    if t < n_faces:
        if flags[t] != 0:
            # Reads row ``t`` of ``remapped`` and writes row ``row`` of ``out_faces``: two different
            # row bases, which is the whole hazard here and why both are named rather than spelled
            # as ``* 3 + k``.
            row = scanned_prefix(prefix, chunk_offsets, t)
            a, b, c = corner_triple(remapped, t)
            write_corner_triple(
                out_faces,
                row,
                compacted_vertex(flags, prefix, chunk_offsets, n_faces, a),
                compacted_vertex(flags, prefix, chunk_offsets, n_faces, b),
                compacted_vertex(flags, prefix, chunk_offsets, n_faces, c),
            )
            if t < out_source.shape[0]:
                out_source[row] = source[t]
        if t >= kept_faces:
            write_corner_triple(out_faces, t, dummy_vertex, dummy_vertex, dummy_vertex)
    if t < n_vertices:
        slot = compacted_vertex(flags, prefix, chunk_offsets, n_faces, t)
        if slot >= 0:
            out_vertices[slot] = positions[t]
    if t < index.shape[0]:
        current = index[t]
        if current >= 0:
            survivor = collapse_remap[current]
            index[t] = compacted_vertex(flags, prefix, chunk_offsets, n_faces, survivor)


@wp.kernel
def compact_decimation_pass(
    remapped: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
    flags: wp.array[wp.int32],
    prefix: wp.array[wp.int32],
    chunk_offsets: wp.array[wp.int32],
    dummy_vertex: wp.int32,
    collapse_remap: wp.array[wp.int32],
    source: wp.array[wp.int32],
    index: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_vertices: wp.array[wp.vec3],
    out_source: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # ``compact_decimation_pass_at`` a thread a face or vertex, whichever is more.
    t = wp.int32(wp.tid())
    compact_decimation_pass_at(
        remapped,
        positions,
        flags,
        prefix,
        chunk_offsets,
        dummy_vertex,
        collapse_remap,
        source,
        index,
        t,
        out_faces,
        out_vertices,
        out_source,
        out_state,
    )


@wp.kernel(enable_backward=False)
def quadric_pass_tail(
    sort_order: wp.array[wp.int32],
    sort_keys: wp.array[wp.float32],
    removed: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    target_pos: wp.array[wp.vec3],
    edge_face_count: wp.array[wp.int32],
    target_faces: wp.int32,
    max_rounds: wp.int32,
    n_edges: wp.int32,
    commit_width: wp.int32,
    compact_width: wp.int32,
    dummy_vertex: wp.int32,
    face_source: wp.array[wp.int32],
    candidates: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    lock_key: wp.array[wp.int64],
    survivor: wp.array[wp.int32],
    min_key: wp.array[wp.int64],
    winner_words: wp.array[wp.uint32],
    winner_prefix: wp.array[wp.int32],
    winner_chunk_totals: wp.array[wp.int32],
    winner_chunk_offsets: wp.array[wp.int32],
    locked: wp.array[wp.int32],
    count: wp.array[wp.int32],
    round_state: wp.array[wp.int32],
    collapse_remap: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
    remapped: wp.array[wp.int32],
    compact_flags: wp.array[wp.int32],
    compact_prefix: wp.array[wp.int32],
    compact_chunk_totals: wp.array[wp.int32],
    compact_chunk_offsets: wp.array[wp.int32],
    vertex_index: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    state: wp.array[wp.int32],
    out_face_source: wp.array[wp.int32],
) -> None:
    # dim=1. A quadric decimation pass from its candidate sort on, by one thread, each step walking
    # its launch's threads in index order: ``rank_candidates``; every round of
    # ``drop_locked_and_claim`` -> ``mark_collapse_winners`` -> the winner word scan ->
    # ``commit_budgeted_collapses`` -> ``end_collapse_round`` until the round loop's
    # ``LOOP_CONDITION`` stops it; ``remap_and_mark_faces``, the compaction scan and
    # ``compact_decimation_pass``: the CPU engine. The CPU device runs a launch's threads in turn,
    # so those launches (five a round) bought it no parallelism. ``faces`` and ``state`` are read
    # and rewritten in place, as the launches do.
    for i in range(n_edges):
        rank_candidate_at(sort_order, i, rank)
    m = candidates.shape[0]
    claim_width = wp.max(m, winner_words.shape[0])
    while round_state[LOOP_CONDITION] != 0:
        for k in range(claim_width):
            drop_locked_and_claim_at(
                candidates,
                removed,
                lock_key,
                offsets,
                columns,
                locked,
                sort_order,
                sort_keys,
                state,
                round_state,
                k,
                survivor,
                min_key,
                winner_words,
            )
        for k in range(m):
            mark_collapse_winners_at(
                survivor,
                removed,
                lock_key,
                min_key,
                edge_face_count,
                rank,
                k,
                survivor,
                winner_words,
            )
        scan_chunks_serial(
            winner_words, popcount32, winner_prefix, winner_chunk_totals, winner_chunk_offsets
        )
        for k in range(commit_width):
            commit_budgeted_collapses_at(
                survivor,
                removed,
                target_pos,
                edge_face_count,
                rank,
                winner_words,
                winner_prefix,
                winner_chunk_offsets,
                offsets,
                columns,
                state,
                target_faces,
                round_state,
                k,
                collapse_remap,
                positions,
                count,
                locked,
                min_key,
            )
        end_collapse_round_at(max_rounds, count, round_state)
    for f in range(faces.shape[0] // 3):
        i0, i1, i2, _distinct = mark_surviving_face(faces, collapse_remap, f, compact_flags)
        write_corner_triple(remapped, f, i0, i1, i2)
    scan_chunks_serial(
        compact_flags,
        chunk_count_value,
        compact_prefix,
        compact_chunk_totals,
        compact_chunk_offsets,
    )
    for t in range(compact_width):
        compact_decimation_pass_at(
            remapped,
            positions,
            compact_flags,
            compact_prefix,
            compact_chunk_offsets,
            dummy_vertex,
            collapse_remap,
            face_source,
            vertex_index,
            t,
            faces,
            vertices,
            out_face_source,
            state,
        )


# -- float64 vector helpers, in linalg's operation order -----------------------------------------
# ``simplify`` and ``subdivide_smooth``: Manifold's ``Decimate``, ``Subdivide``, ``SmoothByNormals``
# and ``InterpTri``. Their kernels build unfused, each in a module of its own (``fuse_fp`` is a
# module option), so every vertex is Manifold's bit for bit.
# (linalg's ``dot`` is ``predicates.linalg_dot``; ``cross``, ``lerp``, ``*`` and ``/`` round as
# linalg's and are Warp's own.)


@wp.func
def negated3(a: wp.vec3d) -> wp.vec3d:
    return (a) * (wp.float64(-1.0))


@wp.func
def la_normalize(a: wp.vec3d) -> wp.vec3d:
    # ``la::normalize``: divided by its length, NaN for zero.
    return a / wp.sqrt(linalg_dot(a, a))


@wp.func
def safe_normalize(a: wp.vec3d) -> wp.vec3d:
    # ``SafeNormalize``: zero where the division is not finite.
    n = la_normalize(a)
    if wp.isfinite(n[0]):
        return n
    return wp.vec3d()


@wp.func
def xyz(v: wp.vec4d) -> wp.vec3d:
    return wp.vec3d(v[0], v[1], v[2])


# -- decimation (``simplify``: Manifold's ``Decimate``) --------------------------------------------
#
# ``edge_op.cpp``'s quadric decimator over the halfedge mesh: each round prices every
# edge whose neighbourhood changed (a swap for the long edge of a flat triangle, a collapse to the
# point of least squared distance from the faces around it otherwise), sorts the affordable ones by
# cost and collapses them greedily, at most one per vertex a round. The topology edits are
# ``solid_topology``'s; the module builds unfused so every vertex is Manifold's bit for bit.

DECIMATE_SHORT = wp.float64(-2.0)


DECIMATE_SWAP = wp.float64(-1.0)


@wp.func
def std_max(a: wp.float64, b: wp.float64) -> wp.float64:
    # ``std::max``: ``a < b ? b : a`` (the first argument where either is NaN).
    return wp.where(a < b, b, a)


@wp.func
def std_min(a: wp.float64, b: wp.float64) -> wp.float64:
    # ``std::min``: ``b < a ? b : a``.
    return wp.where(b < a, b, a)


@wp.func
def is01_longest_d(v0: wp.vec3d, v1: wp.vec3d, v2: wp.vec3d) -> wp.bool:
    # ``Is01Longest``: the edge ``v0 v1`` is strictly the longest.
    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2
    l0 = linalg_dot(e0, e0)
    return l0 > linalg_dot(e1, e1) and l0 > linalg_dot(e2, e2)


@wp.func
def decimate_swappable(m: HalfedgeMesh, edge: wp.int32, epsilon: wp.float64) -> wp.bool:
    # ``Swappable``: ``edge`` is the long edge of its flat triangle, and across it the
    # neighbour's long edge too or a convex quad.
    pair = m.pair[edge]
    v0 = m.pos[m.start[edge]]
    v1 = m.pos[m.start[halfedge_next(edge)]]
    v2 = m.pos[m.start[halfedge_prev(edge)]]
    v3 = m.pos[m.start[halfedge_prev(pair)]]
    tri = edge // 3
    if kernel_polyline.ccw(
        hm_project(m, tri, v0), hm_project(m, tri, v1), hm_project(m, tri, v2), epsilon
    ) > 0 or not is01_longest_d(v0, v1, v2):
        return False
    other = pair // 3
    p0 = hm_project(m, other, v0)
    p1 = hm_project(m, other, v1)
    p2 = hm_project(m, other, v2)
    p3 = hm_project(m, other, v3)
    return is01_longest_d(v1, v0, v3) or (
        kernel_polyline.ccw(p1, p0, p3, epsilon) > 0
        and kernel_polyline.ccw(p1, p2, p3, epsilon) > 0
        and kernel_polyline.ccw(p2, p0, p3, epsilon) > 0
    )


@wp.func
def decimate_face_cost(
    m: HalfedgeMesh,
    first_edge: wp.int32,
    mid: wp.vec3d,
    a: wp.mat33d,
    b: wp.vec3d,
    c: wp.float64,
    c_faces: wp.float64,
) -> tuple[wp.mat33d, wp.vec3d, wp.float64, wp.float64]:
    # ``CheckEdge``'s ``addTri`` around ``first_edge``'s start, ``first_edge``'s own triangle
    # excepted: each face plane's quadric about ``mid``.
    current = first_edge
    steps = wp.int32(0)
    while steps < m.sizes[0]:
        current = halfedge_next(m.pair[current])
        if current == first_edge:
            break
        normal = m.tri_normal[current // 3]
        d = linalg_dot(normal, m.pos[m.start[current]] - mid)
        for j in range(3):
            for i in range(3):
                a[i, j] = a[i, j] + normal[i] * normal[j]
        b = b + (normal) * (d)
        c = c + d * d
        c_faces = c_faces + d * d
        steps += 1
    return a, b, c, c_faces


@wp.func
def decimate_check_edge(
    m: HalfedgeMesh, edge: wp.int32, epsilon: wp.float64
) -> tuple[wp.vec3d, wp.vec3d]:
    # ``CheckEdge``: the collapse's added cost, total cost and interpolation, and the new position.
    # The position is the least-squares point of the faces' planes on the plane through the edge
    # and its mean normal; a singular system costs the midpoint's distance from the planes.
    pair = m.pair[edge]
    p_start = m.pos[m.start[edge]]
    delta = m.pos[m.start[halfedge_next(edge)]] - p_start
    len_sq = linalg_dot(delta, delta)
    mid = p_start + (delta) / (wp.float64(2.0))
    half = wp.float64(0.5)
    if len_sq < epsilon * epsilon:
        return wp.vec3d(wp.float64(0.0), DECIMATE_SHORT, half), mid
    a = wp.mat33d()
    b = wp.vec3d()
    c = wp.float64(0.0)
    c_faces = wp.float64(0.0)
    a, b, c, c_faces = decimate_face_cost(m, edge, mid, a, b, c, c_faces)
    a, b, c, c_faces = decimate_face_cost(m, pair, mid, a, b, c, c_faces)
    q0 = delta
    q1 = (m.tri_normal[edge // 3] + m.tri_normal[pair // 3]) / (wp.float64(2.0))
    # ``transpose(P) * A`` (rows ``i``, columns ``j``), then ``* P`` and ``transpose(P) * b``, each
    # entry summed in linalg's column order.
    t0 = wp.vec3d()
    t1 = wp.vec3d()
    for j in range(3):
        t0[j] = q0[0] * a[0, j] + q0[1] * a[1, j] + q0[2] * a[2, j]
        t1[j] = q1[0] * a[0, j] + q1[1] * a[1, j] + q1[2] * a[2, j]
    a00 = t0[0] * q0[0] + t0[1] * q0[1] + t0[2] * q0[2]
    a10 = t1[0] * q0[0] + t1[1] * q0[1] + t1[2] * q0[2]
    a01 = t0[0] * q1[0] + t0[1] * q1[1] + t0[2] * q1[2]
    a11 = t1[0] * q1[0] + t1[1] * q1[1] + t1[2] * q1[2]
    b0 = q0[0] * b[0] + q0[1] * b[1] + q0[2] * b[2]
    b1 = q1[0] * b[0] + q1[1] * b[1] + q1[2] * b[2]
    # ``inverse(A2) * b2``: the adjugate over the determinant.
    det = a00 * a11 - a10 * a01
    minus = wp.float64(-1.0)
    u0 = (a11 / det) * b0 + ((minus * a01) / det) * b1
    u1 = ((minus * a10) / det) * b0 + (a00 / det) * b1
    if not wp.isfinite(u0):
        return wp.vec3d(c_faces, c_faces, half), mid
    u0 = wp.where(u0 < wp.float64(-0.5), wp.float64(-0.5), wp.where(u0 < half, u0, half))
    w0 = a00 * u0 + a01 * u1
    w1 = a10 * u0 + a11 * u1
    quad = wp.float64(0.0) + u0 * w0 + u1 * w1
    linear = wp.float64(0.0) + b0 * u0 + b1 * u1
    cost = std_max(wp.float64(0.0), quad - wp.float64(2.0) * linear + c)
    return wp.vec3d(cost, cost, u0 + half), mid + ((q0) * (u0) + (q1) * (u1))


@wp.func
def decimate_tri_worst(
    m: HalfedgeMesh, first_edge: wp.int32, new_pos: wp.vec3d, worst: wp.vec2d
) -> wp.vec3d:
    # ``CollapseEdge``'s ``checkTri`` around ``first_edge``'s start, the collapsing triangles
    # excepted: whether a triangle would invert (``z`` zero), and the worst corner cosines before
    # and after moving the start to ``new_pos``.
    old_worst = worst[0]
    new_worst = worst[1]
    current = first_edge
    steps = wp.int32(0)
    while steps < m.sizes[0]:
        current = halfedge_next(m.pair[current])
        last = m.pair[halfedge_prev(current)]
        if current != first_edge and last != first_edge:
            p_old = m.pos[m.start[current]]
            p_curr = m.pos[m.start[halfedge_next(current)]]
            p_last = m.pos[m.start[halfedge_next(last)]]
            o0 = la_normalize(p_old - p_last)
            o1 = la_normalize(p_last - p_curr)
            o2 = la_normalize(p_curr - p_old)
            n0 = la_normalize(new_pos - p_last)
            n1 = o1
            n2 = la_normalize(p_curr - new_pos)
            if linalg_dot(wp.cross(n1, n0), m.tri_normal[current // 3]) < wp.float64(0.0):
                return wp.vec3d(old_worst, new_worst, wp.float64(0.0))
            old_worst = std_max(old_worst, linalg_dot(o0, o1))
            new_worst = std_max(new_worst, linalg_dot(n0, n1))
            old_worst = std_max(old_worst, linalg_dot(o1, o2))
            new_worst = std_max(new_worst, linalg_dot(n1, n2))
            old_worst = std_max(old_worst, linalg_dot(o2, o0))
            new_worst = std_max(new_worst, linalg_dot(n2, n0))
        steps += 1
        if current == first_edge:
            break
    return wp.vec3d(old_worst, new_worst, wp.float64(1.0))


@wp.func
def decimate_refuses(
    m: HalfedgeMesh, edge: wp.int32, cost: wp.vec3d, new_pos: wp.vec3d, epsilon: wp.float64
) -> wp.bool:
    # ``CollapseEdge``'s refusal: unless short, a collapse inverting a triangle or worsening the
    # worst corner past 120 degrees (past 8 where it costs nothing).
    if cost[1] == DECIMATE_SHORT:
        return False
    worst = decimate_tri_worst(m, edge, new_pos, wp.vec2d())
    if worst[2] == wp.float64(0.0):
        return True
    worst = decimate_tri_worst(m, m.pair[edge], new_pos, wp.vec2d(worst[0], worst[1]))
    if worst[2] == wp.float64(0.0):
        return True
    threshold = wp.where(cost[0] > epsilon * epsilon, wp.float64(0.5), wp.float64(0.99))
    return worst[1] > threshold and worst[1] > worst[0]


@wp.func
def decimate_collapse_edge(
    m: HalfedgeMesh, edge: wp.int32, new_pos: wp.vec3d, orbit: wp.array[wp.int32]
) -> None:
    # ``CollapseEdge``'s edit: move the end vertex to ``new_pos``, drop the start, and split the
    # mesh where an edge would join four triangles.
    pair = m.pair[edge]
    t0 = wp.vec3i(edge, halfedge_next(edge), halfedge_prev(edge))
    t1 = wp.vec3i(pair, halfedge_next(pair), halfedge_prev(pair))
    start_vert = m.start[t0[0]]
    end_vert = m.start[t0[1]]
    # Orbit the end vertex.
    n_orbit = wp.int32(0)
    current = m.pair[t0[1]]
    steps = wp.int32(0)
    while current != t1[2] and steps < m.sizes[0]:
        current = halfedge_next(current)
        orbit[n_orbit] = current
        n_orbit += 1
        current = m.pair[current]
        steps += 1
    start = m.pair[t1[1]]
    m.pos[start_vert] = hm_nan()
    m.pos[end_vert] = new_pos
    hm_collapse_tri(m, t1)
    # Orbit the start vertex.
    current = start
    steps = wp.int32(0)
    while current != t0[2] and steps < m.sizes[0]:
        current = halfedge_next(current)
        vert = hm_end(m, current)
        nxt = m.pair[current]
        for i in range(n_orbit):
            if vert == hm_end(m, orbit[i]):
                hm_form_loop(m, orbit[i], current)
                start = nxt
                n_orbit = i
                break
        current = nxt
        steps += 1
    hm_update_vert(m, end_vert, start, t0[2])
    hm_collapse_tri(m, t0)
    hm_remove_if_folded(m, start)


@wp.func
def decimate_apply_merger(
    m: HalfedgeMesh,
    edge: wp.int32,
    cost: wp.vec3d,
    new_pos: wp.vec3d,
    orbit: wp.array[wp.int32],
    visited: wp.array[wp.int32],
    total_cost: wp.array[wp.float64],
) -> None:
    # An accepted merger's edit, its vertices marked moved and its cost added to its ends.
    pair = m.pair[edge]
    s = m.start[edge]
    e = m.start[pair]
    visited[s] = 1
    visited[e] = 1
    if cost[1] == DECIMATE_SWAP:
        visited[m.start[halfedge_prev(edge)]] = 1
        visited[m.start[halfedge_prev(pair)]] = 1
        hm_swap_edge(
            m,
            wp.vec3i(edge, halfedge_next(edge), halfedge_prev(edge)),
            wp.vec3i(pair, halfedge_next(pair), halfedge_prev(pair)),
        )
        return
    decimate_collapse_edge(m, edge, new_pos, orbit)
    total_cost[s] = total_cost[s] + cost[0]
    total_cost[e] = total_cost[e] + cost[0]


@wp.func
def decimate_price_edge(
    m: HalfedgeMesh,
    edge: wp.int32,
    epsilon: wp.float64,
    merger_cost: wp.array[wp.vec3d],
    merger_pos: wp.array[wp.vec3d],
    visited: wp.array[wp.int32],
    total_cost: wp.array[wp.float64],
) -> None:
    # ``Decimate``'s pricing of one live edge, from its forward halfedge, the result copied to its
    # pair: a merger is kept while no vertex of its two triangles (a collapse's: its ends) moved
    # last round.
    nan = wp.float64(0.0) / wp.float64(0.0)
    pair = m.pair[edge]
    if pair < 0:
        return
    s = m.start[edge]
    e = m.start[halfedge_next(edge)]
    if s >= e:
        return
    valid = wp.isfinite(merger_cost[edge][0])
    if (
        valid
        and visited[s] == 0
        and visited[e] == 0
        and visited[m.start[halfedge_prev(edge)]] == 0
        and visited[m.start[halfedge_prev(pair)]] == 0
    ):
        return
    swap_edge = decimate_swappable(m, edge, epsilon)
    if swap_edge or decimate_swappable(m, pair, epsilon):
        v0 = m.pos[s]
        d01 = m.pos[e] - v0
        l01 = wp.sqrt(linalg_dot(d01, d01))
        third = wp.where(swap_edge, halfedge_prev(edge), halfedge_prev(pair))
        d02 = m.pos[m.start[third]] - v0
        l02 = wp.sqrt(linalg_dot(d02, d02))
        ratio = std_max(wp.float64(0.0), std_min(wp.float64(1.0), l02 / l01))
        target = wp.where(swap_edge, edge, pair)
        merger_cost[target] = wp.vec3d(
            wp.float64(0.0), DECIMATE_SWAP, wp.where(swap_edge, ratio, wp.float64(1.0) - ratio)
        )
        merger_pos[target] = wp.vec3d(nan, nan, nan)
        return
    if valid and visited[s] == 0 and visited[e] == 0:
        return
    cost, new_pos = decimate_check_edge(m, edge, epsilon)
    cost[1] = cost[1] + std_max(total_cost[s], total_cost[e])
    merger_cost[edge] = cost
    merger_pos[edge] = new_pos
    merger_cost[pair] = wp.vec3d(cost[0], cost[1], wp.float64(1.0) - cost[2])
    merger_pos[pair] = new_pos


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def decimate_price_halfedges(
    m: HalfedgeMesh,
    epsilon: wp.float64,
    visited: wp.array[wp.int32],
    total_cost: wp.array[wp.float64],
    out_merger_cost: wp.array[wp.vec3d],
    out_merger_pos: wp.array[wp.vec3d],
) -> None:
    # The first round's pricing, a thread a halfedge: nothing has been priced yet (the mergers
    # arrive infinite, ``visited`` and ``total_cost`` zero), so no price reads another's.
    edge = wp.int32(wp.tid())
    decimate_price_edge(m, edge, epsilon, out_merger_cost, out_merger_pos, visited, total_cost)


@wp.func
def decimate_grow(
    m: HalfedgeMesh, known: wp.int32, visited: wp.array[wp.int32], total_cost: wp.array[wp.float64]
) -> wp.int32:
    # ``vertsVisited.resize(vertPos_.size(), true)`` and ``totalCost.resize(.., 0)``: the
    # vertices an edit added count as moved.
    n_v = m.sizes[1]
    for v in range(known, n_v):
        visited[v] = 1
        total_cost[v] = wp.float64(0.0)
    return n_v


@wp.func
def decimate_partition(m: HalfedgeMesh, end: wp.int32, edges: wp.array[wp.int32]) -> wp.int32:
    # ``std::partition`` of the edges by validity, as libstdc++ runs it: from both ends, swapping.
    first = wp.int32(0)
    last = end
    while True:
        while first != last and m.pair[edges[first]] >= 0:
            first += 1
        if first == last:
            return first
        last -= 1
        while first != last and m.pair[edges[last]] < 0:
            last -= 1
        if first == last:
            return first
        swap = edges[first]
        edges[first] = edges[last]
        edges[last] = swap
        first += 1
    return first


# A negative ``float64``'s bits descend as it grows: flipping all but the sign orders them as
# ``int64``.
DECIMATE_KEY_MAGNITUDE = wp.int64(0x7FFFFFFFFFFFFFFF)


@wp.func
def decimate_key(cost: wp.float64) -> wp.int64:
    # Adding zero gives both zeros one key.
    bits = wp.cast(cost + wp.float64(0.0), wp.int64)
    if bits < wp.int64(0):
        bits = bits ^ DECIMATE_KEY_MAGNITUDE
    return bits


@wp.func
def decimate_refresh_normal(m: HalfedgeMesh, tri: wp.int32, visited: wp.array[wp.int32]) -> None:
    # A round's last step for one triangle: a live one with a moved vertex takes its new normal.
    if m.pair[3 * tri] < 0:
        return
    v0 = m.start[3 * tri]
    v1 = m.start[3 * tri + 1]
    v2 = m.start[3 * tri + 2]
    if visited[v0] != 0 or visited[v1] != 0 or visited[v2] != 0:
        center = m.pos[v0]
        m.tri_normal[tri] = safe_normalize(wp.cross(m.pos[v1] - center, m.pos[v2] - center))


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def decimate_select(
    m: HalfedgeMesh,
    epsilon: wp.float64,
    max_cost: wp.float64,
    first: wp.int32,
    edges: wp.array[wp.int32],
    merger_cost: wp.array[wp.vec3d],
    merger_pos: wp.array[wp.vec3d],
    visited: wp.array[wp.int32],
    total_cost: wp.array[wp.float64],
    state: wp.array[wp.int32],
    out_candidates: wp.array[wp.int32],
    out_keys: wp.array[wp.int64],
) -> None:
    # A ``Decimate`` round's first half, in one thread: price the live edges (the ``first``
    # round's are priced already, and it lists the edges), then list the affordable mergers with
    # their total costs as sort keys. ``state`` is (live edge count, vertex count, changes,
    # candidate count).
    if first != 0:
        for e in range(m.sizes[0]):
            edges[e] = e
    end = state[0]
    if first == 0:
        for k in range(end):
            decimate_price_edge(m, edges[k], epsilon, merger_cost, merger_pos, visited, total_cost)
    count = wp.int32(0)
    for k in range(end):
        edge = edges[k]
        if m.pair[edge] >= 0 and merger_cost[edge][1] <= max_cost:
            out_candidates[count] = edge
            out_keys[count] = decimate_key(merger_cost[edge][1])
            count += 1
    state[3] = count


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def decimate(
    m: HalfedgeMesh,
    epsilon: wp.float64,
    candidates: wp.array[wp.int32],
    merger_cost: wp.array[wp.vec3d],
    merger_pos: wp.array[wp.vec3d],
    edges: wp.array[wp.int32],
    orbit: wp.array[wp.int32],
    visited: wp.array[wp.int32],
    total_cost: wp.array[wp.float64],
    state: wp.array[wp.int32],
) -> None:
    # A round's second half, in one thread: edit greedily down the sorted candidates (short
    # collapses alone first, until none is left), drop the dead edges, then refresh the moved
    # faces' normals. ``state`` as ``decimate_select``'s.
    known = state[1]
    for v in range(known):
        visited[v] = 0
    short = merger_cost[candidates[0]][1] == DECIMATE_SHORT
    changed = wp.int32(0)
    for k in range(state[3]):
        edge = candidates[k]
        pair = m.pair[edge]
        if pair < 0:
            continue
        cost = merger_cost[edge]
        if short and not (cost[1] < wp.float64(0.0)):
            break
        s = m.start[edge]
        e = m.start[halfedge_next(edge)]
        if not short and (visited[s] != 0 or visited[e] != 0):
            continue
        if cost[1] != DECIMATE_SWAP and decimate_refuses(m, edge, cost, merger_pos[edge], epsilon):
            continue
        decimate_apply_merger(m, edge, cost, merger_pos[edge], orbit, visited, total_cost)
        known = decimate_grow(m, known, visited, total_cost)
        changed += 1

    state[0] = decimate_partition(m, state[0], edges)
    state[1] = known
    state[2] = changed
    if changed == 0:
        return
    for tri in range(m.sizes[0] // 3):
        decimate_refresh_normal(m, tri, visited)


# The same rounds on CUDA, the greedy pass by deterministic reservations: the answer is the serial
# pass's, vertex numbering included.
#
# A merger reads the closed rings of its vertices (a collapse's two ends, a swap's four corners)
# and writes only what hangs on those vertices, so two mergers commute unless a vertex of one
# lies in a ring of the other. A sub-round then has every pending merger bid its rank on its
# vertices (``decimate_reserve``) and commits those with no lower bid anywhere in their rings
# (``decimate_admit``, ``decimate_apply``). An edit only ever joins the rings of its own vertices,
# so a merger with no lower pending vertex in its rings can never come to have one: committing it
# early is committing it in turn.
#
# A collapse whose ends share a vertex besides the two opposite the edge splits the mesh there
# (``hm_form_loop``) and writes that vertex's fan too, so it also waits until no lower bid stands
# in that vertex's ring, and one folding a pair of triangles writes the edges across them: those
# few run in one thread after the sub-round's others (``decimate_apply_splitting``). The vertices
# they add are numbered as they come, and renumbered by their mergers' ranks when the round ends.


@wp.struct
class DecimateRound:
    """The greedy pass's inputs and working buffers, fixed over ``_decimate_cuda``'s rounds."""

    merger_cost: wp.array[wp.vec3d]
    merger_pos: wp.array[wp.vec3d]
    # The round's candidate halfedges by rank.
    candidates: wp.array[wp.int32]
    # Per vertex, moved this round, and the costs of its mergers so far.
    visited: wp.array[wp.int32]
    total_cost: wp.array[wp.float64]
    # Per vertex, the lowest key bid on it: (sub-rounds left, rank), so an older sub-round's bids
    # lose to any new one and the array is never cleared.
    bids: wp.array[wp.int64]
    # Per vertex, the last sub-round that found it in an end vertex's ring.
    marks: wp.array[wp.int32]
    # Ranks admitted this sub-round, the splitting ones from the back.
    admitted: wp.array[wp.int32]
    # Appended ranks so far: put off, admitted, admitted splitting.
    counts: wp.array[wp.int32]


@wp.func
def decimate_pending_rank(
    slot: wp.int32,
    n_pending: wp.int32,
    first_new: wp.int32,
    row: wp.int32,
    pending: wp.array2d[wp.int32],
) -> wp.int32:
    # A sub-round's mergers: the ones put off before it, then the next of the sorted candidates.
    if slot < n_pending:
        return pending[row, slot]
    return first_new + (slot - n_pending)


@wp.func
def decimate_is_open(m: HalfedgeMesh, r: DecimateRound, edge: wp.int32) -> wp.bool:
    # Whether the serial pass would still consider the merger: its edge lives and, unless the
    # round takes short edges and swaps alone, neither end moved.
    pair = m.pair[edge]
    if pair < 0:
        return False
    if r.merger_cost[r.candidates[0]][1] == DECIMATE_SHORT:
        return r.merger_cost[edge][1] < wp.float64(0.0)
    return r.visited[m.start[edge]] == 0 and r.visited[m.start[pair]] == 0


@wp.func
def decimate_bid(bids: wp.array[wp.int64], vert: wp.int32, key: wp.int64) -> None:
    if bids[vert] > key:
        wp.atomic_min(bids, vert, key)


@wp.func
def decimate_ring_is_free(
    m: HalfedgeMesh, first_edge: wp.int32, key: wp.int64, bids: wp.array[wp.int64]
) -> wp.bool:
    # No bid lower than ``key`` in the closed ring of ``first_edge``'s start.
    if bids[m.start[first_edge]] < key:
        return False
    current = first_edge
    steps = wp.int32(0)
    while steps < m.sizes[0]:
        pair = m.pair[current]
        if bids[m.start[pair]] < key:
            return False
        current = halfedge_next(pair)
        if current == first_edge:
            break
        steps += 1
    return True


@wp.func
def decimate_ring_edge_to(m: HalfedgeMesh, first_edge: wp.int32, vert: wp.int32) -> wp.int32:
    # The halfedge from ``first_edge``'s start to ``vert``, ``-1`` where there is none.
    current = first_edge
    steps = wp.int32(0)
    while steps < m.sizes[0]:
        pair = m.pair[current]
        if m.start[pair] == vert:
            return current
        current = halfedge_next(pair)
        if current == first_edge:
            break
        steps += 1
    return -1


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def decimate_price_live(
    m: HalfedgeMesh,
    epsilon: wp.float64,
    edges: wp.array[wp.int32],
    merger_cost: wp.array[wp.vec3d],
    merger_pos: wp.array[wp.vec3d],
    visited: wp.array[wp.int32],
    total_cost: wp.array[wp.float64],
) -> None:
    # ``decimate_select``'s pricing, a thread an edge: an edge's price is read and written by its
    # forward halfedge alone.
    edge = edges[wp.int32(wp.tid())]
    decimate_price_edge(m, edge, epsilon, merger_cost, merger_pos, visited, total_cost)


@wp.func
def decimate_affordable(
    m: HalfedgeMesh, edge: wp.int32, max_cost: wp.float64, merger_cost: wp.array[wp.vec3d]
) -> wp.bool:
    return m.pair[edge] >= 0 and merger_cost[edge][1] <= max_cost


@wp.kernel
def decimate_flag_candidates(
    m: HalfedgeMesh,
    max_cost: wp.float64,
    edges: wp.array[wp.int32],
    merger_cost: wp.array[wp.vec3d],
    out_flags: wp.array[wp.int32],
) -> None:
    k = wp.int32(wp.tid())
    out_flags[k] = wp.where(decimate_affordable(m, edges[k], max_cost, merger_cost), 1, 0)


@wp.kernel
def decimate_emit_candidates(
    m: HalfedgeMesh,
    max_cost: wp.float64,
    edges: wp.array[wp.int32],
    merger_cost: wp.array[wp.vec3d],
    slots: wp.array[wp.int32],
    out_candidates: wp.array[wp.int32],
    out_keys: wp.array[wp.int64],
) -> None:
    # ``slots`` is the flags' inclusive scan.
    k = wp.int32(wp.tid())
    edge = edges[k]
    if decimate_affordable(m, edge, max_cost, merger_cost):
        slot = slots[k] - 1
        out_candidates[slot] = edge
        out_keys[slot] = decimate_key(merger_cost[edge][1])


@wp.func
def decimate_reserve_rank(
    m: HalfedgeMesh, r: DecimateRound, rank: wp.int32, round_key: wp.int64
) -> None:
    # A pending merger bids on its vertices.
    edge = r.candidates[rank]
    if not decimate_is_open(m, r, edge):
        return
    key = round_key + wp.int64(rank)
    pair = m.pair[edge]
    decimate_bid(r.bids, m.start[edge], key)
    decimate_bid(r.bids, m.start[pair], key)
    if r.merger_cost[edge][1] == DECIMATE_SWAP:
        decimate_bid(r.bids, m.start[halfedge_prev(edge)], key)
        decimate_bid(r.bids, m.start[halfedge_prev(pair)], key)


@wp.kernel
def decimate_reserve(
    m: HalfedgeMesh,
    r: DecimateRound,
    pending: wp.array2d[wp.int32],
    row: wp.int32,
    n_pending: wp.int32,
    first_new: wp.int32,
    round_key: wp.int64,
) -> None:
    rank = decimate_pending_rank(wp.int32(wp.tid()), n_pending, first_new, row, pending)
    decimate_reserve_rank(m, r, rank, round_key)


# ``decimate_split_kind``'s answers.
DECIMATE_PLAIN = wp.int32(0)
DECIMATE_SPLITS = wp.int32(1)
DECIMATE_WAITS = wp.int32(2)


@wp.func
def decimate_split_kind(
    m: HalfedgeMesh, r: DecimateRound, edge: wp.int32, swap: wp.bool, key: wp.int64, tag: wp.int32
) -> wp.int32:
    # Whether an edit writes past its own vertices' fans, and if so whether it may yet.
    pair = m.pair[edge]
    left = halfedge_prev(edge)
    right = halfedge_prev(pair)
    v_left = m.start[left]
    v_right = m.start[right]
    if swap:
        # The new edge exists already.
        return wp.where(
            decimate_ring_edge_to(m, left, v_right) >= 0, DECIMATE_SPLITS, DECIMATE_PLAIN
        )
    kind = DECIMATE_PLAIN + wp.int32(0)
    # The edges of ``right``'s fan the collapse joins bound two triangles with one apex: folded.
    if m.start[halfedge_prev(m.pair[halfedge_next(pair)])] == m.start[halfedge_prev(m.pair[right])]:
        kind = DECIMATE_SPLITS + wp.int32(0)
    # ``marks`` finds the vertices in both ends' rings; another merger of the sub-round may have
    # marked one too, so a hit is looked up.
    current = pair
    steps = wp.int32(0)
    while steps < m.sizes[0]:
        other = m.pair[current]
        r.marks[m.start[other]] = tag
        current = halfedge_next(other)
        if current == pair:
            break
        steps += 1
    current = edge
    steps = wp.int32(0)
    while steps < m.sizes[0]:
        other = m.pair[current]
        vert = m.start[other]
        if (
            r.marks[vert] == tag
            and other != pair
            and vert != v_left
            and vert != v_right
            and decimate_ring_edge_to(m, pair, vert) >= 0
        ):
            if not decimate_ring_is_free(m, other, key, r.bids):
                return DECIMATE_WAITS
            kind = DECIMATE_SPLITS + wp.int32(0)
        current = halfedge_next(other)
        if current == edge:
            break
        steps += 1
    return kind


# ``decimate_refuses`` in ``float32``: a bound on the error of a corner cosine, or of the sine a
# triangle's turning is judged by. The edges are differenced in ``float64`` and rounded once, so a
# unit vector's coordinates are within ``5e-7`` of the ``float64`` ones and a sum of three products
# of them (a cross product's coordinate first) within ``1e-5``.
DECIMATE_F32_BOUND = wp.float32(2e-5)


@wp.func
def decimate_unit_f32(a: wp.vec3d) -> wp.vec3:
    # The unit vector, NaN where its squared length leaves the range that bound holds in.
    v = wp.vec3(a)
    len_sq = wp.dot(v, v)
    if not (len_sq > wp.float32(1e-30) and len_sq < wp.float32(1e30)):
        return wp.vec3(wp.nan, wp.nan, wp.nan)
    return v / wp.sqrt(len_sq)


@wp.func
def decimate_tri_worst_f32(
    m: HalfedgeMesh, first_edge: wp.int32, new_pos: wp.vec3d, worst: wp.vec3
) -> wp.vec3:
    # ``decimate_tri_worst`` in ``float32``, over ``worst``: the worst cosines before and after,
    # then the least sine a triangle turns by (negative where one inverts), NaN once any is.
    old_worst = worst[0]
    new_worst = worst[1]
    least = worst[2]
    p_old = m.pos[m.start[first_edge]]
    current = first_edge
    steps = wp.int32(0)
    while steps < m.sizes[0]:
        current = halfedge_next(m.pair[current])
        last = m.pair[halfedge_prev(current)]
        if current != first_edge and last != first_edge:
            p_curr = m.pos[m.start[halfedge_next(current)]]
            p_last = m.pos[m.start[halfedge_prev(current)]]
            o0 = decimate_unit_f32(p_old - p_last)
            o1 = decimate_unit_f32(p_last - p_curr)
            o2 = decimate_unit_f32(p_curr - p_old)
            n0 = decimate_unit_f32(new_pos - p_last)
            n2 = decimate_unit_f32(p_curr - new_pos)
            turn = wp.dot(wp.cross(o1, n0), wp.vec3(m.tri_normal[current // 3]))
            total = turn + wp.dot(o0, o2)
            if not wp.isfinite(total):
                return wp.vec3(old_worst, new_worst, wp.nan)
            least = wp.min(least, turn)
            if least < -DECIMATE_F32_BOUND:
                break
            old_worst = wp.max(old_worst, wp.max(wp.dot(o0, o1), wp.dot(o1, o2)))
            old_worst = wp.max(old_worst, wp.dot(o2, o0))
            new_worst = wp.max(new_worst, wp.max(wp.dot(n0, o1), wp.dot(o1, n2)))
            new_worst = wp.max(new_worst, wp.dot(n2, n0))
        steps += 1
        if current == first_edge:
            break
    return wp.vec3(old_worst, new_worst, least)


@wp.func
def decimate_refuses_filtered(
    m: HalfedgeMesh, edge: wp.int32, cost: wp.vec3d, new_pos: wp.vec3d, epsilon: wp.float64
) -> wp.bool:
    # ``decimate_refuses``, decided in ``float32`` wherever its bound allows.
    if cost[1] == DECIMATE_SHORT:
        return False
    worst = decimate_tri_worst_f32(m, edge, new_pos, wp.vec3(0.0, 0.0, 1.0))
    if worst[2] >= -DECIMATE_F32_BOUND:
        worst = decimate_tri_worst_f32(m, m.pair[edge], new_pos, worst)
    if worst[2] < -DECIMATE_F32_BOUND:
        return True
    if worst[2] > DECIMATE_F32_BOUND:
        threshold = wp.where(cost[0] > epsilon * epsilon, wp.float32(0.5), wp.float32(0.99))
        gain = worst[1] - worst[0]
        if (
            worst[1] < threshold - DECIMATE_F32_BOUND
            or gain < wp.float32(-2.0) * DECIMATE_F32_BOUND
        ):
            return False
        if (
            worst[1] > threshold + DECIMATE_F32_BOUND
            and gain > wp.float32(2.0) * DECIMATE_F32_BOUND
        ):
            return True
    return decimate_refuses(m, edge, cost, new_pos, epsilon)


@wp.func
def decimate_admit_rank(
    m: HalfedgeMesh,
    r: DecimateRound,
    epsilon: wp.float64,
    rank: wp.int32,
    round_key: wp.int64,
    tag: wp.int32,
    base: wp.vec3i,
    out_row: wp.int32,
    pending: wp.array2d[wp.int32],
) -> None:
    # Decide a pending merger whose rings hold no lower bid: refused, admitted, or admitted
    # splitting. Any other waits. ``base`` is ``counts`` before the sub-round.
    edge = r.candidates[rank]
    if not decimate_is_open(m, r, edge):
        return
    key = round_key + wp.int64(rank)
    pair = m.pair[edge]
    cost = r.merger_cost[edge]
    swap = cost[1] == DECIMATE_SWAP
    free = decimate_ring_is_free(m, edge, key, r.bids)
    if free:
        free = decimate_ring_is_free(m, pair, key, r.bids)
    if free and swap:
        free = decimate_ring_is_free(m, halfedge_prev(edge), key, r.bids)
        if free:
            free = decimate_ring_is_free(m, halfedge_prev(pair), key, r.bids)
    kind = DECIMATE_WAITS + wp.int32(0)
    if free:
        if not swap and decimate_refuses_filtered(m, edge, cost, r.merger_pos[edge], epsilon):
            return
        kind = decimate_split_kind(m, r, edge, swap, key, tag)
    if kind == DECIMATE_WAITS:
        pending[out_row, append_slot(r.counts, 0) - base[0]] = rank
    elif kind == DECIMATE_PLAIN:
        r.admitted[append_slot(r.counts, 1) - base[1]] = rank
    else:
        r.admitted[r.admitted.shape[0] - 1 - (append_slot(r.counts, 2) - base[2])] = rank


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def decimate_admit(
    m: HalfedgeMesh,
    r: DecimateRound,
    epsilon: wp.float64,
    pending: wp.array2d[wp.int32],
    row: wp.int32,
    n_pending: wp.int32,
    first_new: wp.int32,
    round_key: wp.int64,
    tag: wp.int32,
    base: wp.vec3i,
) -> None:
    # The mergers put off go to ``pending``'s other row.
    rank = decimate_pending_rank(wp.int32(wp.tid()), n_pending, first_new, row, pending)
    decimate_admit_rank(m, r, epsilon, rank, round_key, tag, base, 1 - row, pending)


@wp.func
def decimate_apply_rank(m: HalfedgeMesh, r: DecimateRound, rank: wp.int32) -> None:
    # A plain edit, side by side with the sub-round's others: a collapse none of whose ends'
    # other neighbours is shared, so ``decimate_collapse_edge`` without its orbits.
    edge = r.candidates[rank]
    pair = m.pair[edge]
    cost = r.merger_cost[edge]
    s = m.start[edge]
    e = m.start[pair]
    t0 = wp.vec3i(edge, halfedge_next(edge), halfedge_prev(edge))
    t1 = wp.vec3i(pair, halfedge_next(pair), halfedge_prev(pair))
    r.visited[s] = 1
    r.visited[e] = 1
    if cost[1] == DECIMATE_SWAP:
        r.visited[m.start[t0[2]]] = 1
        r.visited[m.start[t1[2]]] = 1
        hm_swap_edge(m, t0, t1)
        return
    start = m.pair[t1[1]]
    m.pos[s] = hm_nan()
    m.pos[e] = r.merger_pos[edge]
    hm_collapse_tri(m, t1)
    hm_update_vert(m, e, start, t0[2])
    hm_collapse_tri(m, t0)
    r.total_cost[s] = r.total_cost[s] + cost[0]
    r.total_cost[e] = r.total_cost[e] + cost[0]


@wp.kernel
def decimate_apply(m: HalfedgeMesh, r: DecimateRound) -> None:
    decimate_apply_rank(m, r, r.admitted[wp.int32(wp.tid())])


@wp.func
def decimate_apply_splits(
    m: HalfedgeMesh,
    r: DecimateRound,
    count: wp.int32,
    first_vertex: wp.int32,
    orbit: wp.array[wp.int32],
    vertex_keys: wp.array[wp.int64],
) -> None:
    # The sub-round's splitting edits, in one thread and any order. Each vertex added since the
    # round began (from ``first_vertex``) keeps its merger's rank and its turn as a sort key.
    for i in range(count):
        rank = r.admitted[r.admitted.shape[0] - 1 - i]
        edge = r.candidates[rank]
        known = m.sizes[1]
        decimate_apply_merger(
            m, edge, r.merger_cost[edge], r.merger_pos[edge], orbit, r.visited, r.total_cost
        )
        for v in range(known, decimate_grow(m, known, r.visited, r.total_cost)):
            added = v - first_vertex
            vertex_keys[added] = (wp.int64(rank) << wp.int64(32)) | wp.int64(added)


@wp.kernel
def decimate_apply_splitting(
    m: HalfedgeMesh,
    r: DecimateRound,
    count: wp.int32,
    first_vertex: wp.int32,
    orbit: wp.array[wp.int32],
    out_vertex_keys: wp.array[wp.int64],
) -> None:
    decimate_apply_splits(m, r, count, first_vertex, orbit, out_vertex_keys)


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def decimate_finish_block(
    m: HalfedgeMesh,
    r: DecimateRound,
    epsilon: wp.float64,
    pending: wp.array2d[wp.int32],
    first_row: wp.int32,
    n_first: wp.int32,
    first_key: wp.int64,
    first_tag: wp.int32,
    first_base: wp.vec3i,
    first_vertex: wp.int32,
    orbit: wp.array[wp.int32],
    out_vertex_keys: wp.array[wp.int64],
    out_summary: wp.array[wp.int32],
) -> None:
    # The sub-rounds left once few mergers are, in one block with no readback between them.
    # ``out_summary`` is the sub-rounds taken, then the vertex count.
    _block, lane = wp.tid()
    width = wp.block_dim()
    n_pending = n_first + wp.int32(0)
    base = first_base + wp.vec3i(0, 0, 0)
    taken = wp.int32(0)
    while n_pending > 0:
        key = first_key - (wp.int64(taken) << wp.int64(32))
        row = (first_row + taken) & 1
        for slot in range(lane, n_pending, width):
            decimate_reserve_rank(m, r, pending[row, slot], key)
        sync_block()
        for slot in range(lane, n_pending, width):
            decimate_admit_rank(
                m, r, epsilon, pending[row, slot], key, first_tag + taken, base, 1 - row, pending
            )
        sync_block()
        total = wp.vec3i(r.counts[0], r.counts[1], r.counts[2])
        for slot in range(lane, total[1] - base[1], width):
            decimate_apply_rank(m, r, r.admitted[slot])
        sync_block()
        if total[2] != base[2]:
            if lane == 0:
                decimate_apply_splits(
                    m, r, total[2] - base[2], first_vertex, orbit, out_vertex_keys
                )
            sync_block()
        n_pending = total[0] - base[0]
        base = total
        taken += 1
    if lane == 0:
        out_summary[0] = taken
        out_summary[1] = m.sizes[1]


# ``decimate_finish_block``'s CUDA width.
DECIMATE_FINISH_BLOCK_DIM = 256


@wp.kernel
def decimate_rename_positions(
    m: HalfedgeMesh,
    first_vertex: wp.int32,
    order: wp.array[wp.int32],
    out_renamed: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3d],
) -> None:
    # Added vertex ``order[i]`` is the serial pass's ``i``-th.
    i = wp.int32(wp.tid())
    out_renamed[order[i]] = first_vertex + i
    out_positions[i] = m.pos[first_vertex + order[i]]


@wp.kernel
def decimate_rename_starts(
    m: HalfedgeMesh, first_vertex: wp.int32, renamed: wp.array[wp.int32]
) -> None:
    h = wp.int32(wp.tid())
    v = m.start[h]
    if v >= first_vertex:
        m.start[h] = renamed[v - first_vertex]


@wp.kernel
def decimate_flag_live(
    m: HalfedgeMesh, edges: wp.array[wp.int32], out_flags: wp.array[wp.int32]
) -> None:
    k = wp.int32(wp.tid())
    out_flags[k] = wp.where(m.pair[edges[k]] >= 0, 1, 0)


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def decimate_refresh_normals(m: HalfedgeMesh, visited: wp.array[wp.int32]) -> None:
    decimate_refresh_normal(m, wp.int32(wp.tid()), visited)


@wp.kernel
def decimate_list_dead_slots(
    m: HalfedgeMesh,
    n_edges: wp.int32,
    edges: wp.array[wp.int32],
    live: wp.array[wp.int32],
    out_dead: wp.array[wp.int32],
) -> None:
    # ``decimate_partition`` in closed form: with ``n`` edges alive, the dead slots among the
    # first ``n``, from the left, take the live edges past them, from the right. ``live`` is the
    # inclusive scan of the live flags.
    k = wp.int32(wp.tid())
    if k < live[n_edges - 1] and m.pair[edges[k]] < 0:
        out_dead[k - live[k]] = k


@wp.kernel
def decimate_fill_dead_slots(
    m: HalfedgeMesh,
    n_edges: wp.int32,
    edges: wp.array[wp.int32],
    live: wp.array[wp.int32],
    dead: wp.array[wp.int32],
) -> None:
    k = wp.int32(wp.tid())
    n_live = live[n_edges - 1]
    if k >= n_live and m.pair[edges[k]] >= 0:
        edges[dead[n_live - live[k]]] = edges[k]


# -- refinement (``Subdivide``) --------------------------------------------------------------------
#
# A halfedge flagged ``inside`` is the diagonal of a quad (two triangles of one face): the quad is
# refined as one face by its lower triangle, and the diagonal takes no vertices. Plain refinement
# flags none.


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def forward_halfedge_flags(faces: wp.array[wp.int32], out_flags: wp.array[wp.int32]) -> None:
    # ``CreateTmpEdges``: an edge is its forward halfedge, ranked in halfedge order.
    h = wp.int32(wp.tid())
    out_flags[h] = wp.where(faces[h] < faces[halfedge_next(h)], 1, 0)


@wp.func
def refine_edge_of(
    faces: wp.array[wp.int32], twins: wp.array[wp.int32], ranks: wp.array[wp.int32], h: wp.int32
) -> wp.int32:
    # ``half2Edge``: the rank of the halfedge's forward copy.
    forward = h
    if faces[h] > faces[halfedge_next(h)]:
        forward = twins[h]
    return ranks[forward]


@wp.func
def quad_neighbor(inside: wp.array[wp.int32], tri: wp.int32) -> wp.int32:
    # ``GetNeighbor``: the side shared with the quad's other triangle, -1 for none, -2 for two.
    neighbor = wp.int32(-1)
    for i in range(3):
        if inside[3 * tri + i] != 0:
            neighbor = wp.where(neighbor == -1, wp.int32(i), wp.int32(-2))
    return neighbor


@wp.func
def face_halfedges(
    inside: wp.array[wp.int32], twins: wp.array[wp.int32], tri: wp.int32
) -> wp.vec4i:
    # ``GetHalfedges``: a triangle's three halfedges and -1, a quad's four from its lower
    # triangle, or all -1 for a quad's upper triangle.
    halfedges = wp.vec4i(3 * tri, 3 * tri + 1, 3 * tri + 2, -1)
    neighbor = quad_neighbor(inside, tri)
    if neighbor >= 0:
        pair = twins[3 * tri + neighbor]
        if pair // 3 < tri:
            return wp.vec4i(-1, -1, -1, -1)
        h2 = halfedge_next(3 * tri + neighbor)
        h0 = halfedge_next(pair)
        halfedges = wp.vec4i(h0, halfedge_next(h0), h2, halfedge_next(h2))
    return halfedges


@wp.func
def bary_indices(inside: wp.array[wp.int32], twins: wp.array[wp.int32], h: wp.int32) -> wp.vec3i:
    # ``GetIndices``: the face (lower triangle for a quad) and the halfedge's start and end corner
    # in it; -1s for a quad's diagonal.
    tri = h // 3
    idx = h % 3
    neighbor = quad_neighbor(inside, tri)
    if idx == neighbor:
        return wp.vec3i(-1, -1, -1)
    if neighbor < 0:
        return wp.vec3i(tri, idx, next3(idx))
    pair = twins[3 * tri + neighbor]
    if pair // 3 < tri:
        tri = pair // 3
        idx = wp.where(next3(neighbor) == idx, 0, 1)
    else:
        idx = wp.where(next3(neighbor) == idx, 2, 3)
    return wp.vec3i(tri, idx, (idx + 1) % 4)


REFINE_MAX_EDGE_ADDED = wp.int32(536870911)


@wp.func
def refine_divisions(x: wp.float64) -> wp.int32:
    # ``ToDivisions``, capped at ``kMaxEdgeAdded`` (``INT_MAX / 4``): a count past ``INT_MAX``, or
    # NaN, saturates.
    if x < wp.float64(2147483647.0):
        return wp.min(wp.int32(x), REFINE_MAX_EDGE_ADDED)
    return REFINE_MAX_EDGE_ADDED


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def refine_edge_added(
    positions: wp.array[wp.vec3d],
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    inside: wp.array[wp.int32],
    tangents: wp.array[wp.vec4d],
    added: wp.int32,
    length: wp.float64,
    tolerance: wp.float64,
    out_added: wp.array[wp.int32],
    out_edge_halfedge: wp.array[wp.int32],
) -> None:
    # Each edge's added vertices, by a warp-uniform selector: ``Refine``'s ``n - 1``,
    # ``RefineToLength``'s truncated ``length(edge) / length`` when ``length`` is positive, or
    # ``RefineToTolerance``'s count from the tangents' bulge when ``tolerance`` is; none on a
    # quad's diagonal. Every count is capped at ``kMaxEdgeAdded``.
    h = wp.int32(wp.tid())
    start = faces[h]
    end = faces[halfedge_next(h)]
    if start >= end:
        return
    e = ranks[h]
    out_edge_halfedge[e] = h
    if inside[h] != 0:
        return
    count = wp.min(added, REFINE_MAX_EDGE_ADDED)
    d = positions[start] - positions[end]
    if length > wp.float64(0.0):
        count = refine_divisions(wp.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / length)
    elif tolerance > wp.float64(0.0):
        edge_norm = la_normalize(d)
        t_start = xyz(tangents[h])
        t_end = xyz(tangents[twins[h]])
        a = t_start - (edge_norm) * (linalg_dot(edge_norm, t_start))
        b = t_end - (edge_norm) * (linalg_dot(edge_norm, t_end))
        ab = a - b
        bulge = wp.float64(0.5) * (wp.sqrt(linalg_dot(a, a)) + wp.sqrt(linalg_dot(b, b))) + wp.sqrt(
            linalg_dot(ab, ab)
        )
        count = refine_divisions(wp.sqrt(wp.float64(3.0) * bulge / (wp.float64(4.0) * tolerance)))
    out_added[e] = count


@wp.func
def interior_extra(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    inside: wp.array[wp.int32],
    added: wp.array[wp.int32],
    h: wp.int32,
    this_added: wp.int32,
) -> wp.int32:
    # ``Subdivide``'s ``Added``: the extra divisions a short side of ``h``'s triangle takes so a
    # long side's strip has some thickness. The sums are ``int64``, as the counts may be near
    # ``kMaxEdgeAdded``.
    longest = wp.int32(0)
    total = wp.int64(0)
    current = h
    for _ in range(3):
        a = added[refine_edge_of(faces, twins, ranks, current)]
        longest = wp.max(longest, a)
        total = total + wp.int64(a)
        current = halfedge_next(current)
        if inside[current] != 0:
            longest = 0
            total = wp.int64(1)
            break
    min_extra = wp.int64(wp.float64(longest) * wp.float64(0.2) + wp.float64(1.0))
    extra = wp.int64(2) * wp.int64(longest) + min_extra - total
    if longest == 0:
        return 0
    if extra > wp.int64(0):
        return wp.int32((extra * wp.int64(longest - this_added)) // wp.int64(longest))
    return 0


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def keep_interior_added(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    inside: wp.array[wp.int32],
    added: wp.array[wp.int32],
    out_added: wp.array[wp.int32],
) -> None:
    # ``keepInterior``: each edge's count raised by the larger of its two triangles' extras.
    h = wp.int32(wp.tid())
    if faces[h] >= faces[halfedge_next(h)]:
        return
    e = ranks[h]
    this_added = added[e]
    if inside[h] != 0:
        out_added[e] = this_added
        return
    extra = wp.max(
        interior_extra(faces, twins, ranks, inside, added, h, this_added),
        interior_extra(faces, twins, ranks, inside, added, twins[h], this_added),
    )
    out_added[e] = this_added + extra


@wp.func
def partition_sides(d: wp.vec4i) -> wp.vec4i:
    # ``Partition::GetPartition``: which side each sorted division came from. A triangle's sides
    # sort by divisions, largest first; a quad's rotate to start at its least side.
    idx = wp.vec4i(0, 1, 2, 3)
    if d[0] == 0:
        return idx
    if d[3] == 0:
        s = wp.vec4i(d[0], d[1], d[2], 0)
        if s[2] > s[1]:
            t = s[2]
            s[2] = s[1]
            s[1] = t
            t = idx[2]
            idx[2] = idx[1]
            idx[1] = t
        if s[1] > s[0]:
            t = s[1]
            s[1] = s[0]
            s[0] = t
            t = idx[1]
            idx[1] = idx[0]
            idx[0] = t
            if s[2] > s[1]:
                t = s[2]
                s[2] = s[1]
                s[1] = t
                t = idx[2]
                idx[2] = idx[1]
                idx[1] = t
        return idx
    min_idx = wp.int32(0)
    least = d[0]
    after = d[1]
    for i in range(1, 4):
        n = d[(i + 1) % 4]
        if d[i] < least or (d[i] == least and n < after):
            min_idx = i
            least = d[i]
            after = n
    for i in range(4):
        idx[i] = (i + min_idx) % 4
    return idx


@wp.func
def refine_face_divisions(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    added_offsets: wp.array[wp.int32],
    halfedges: wp.vec4i,
) -> wp.vec4i:
    d = wp.vec4i(0, 0, 0, 0)
    for i in range(4):
        h = halfedges[i]
        if h >= 0:
            e = refine_edge_of(faces, twins, ranks, h)
            d[i] = added_offsets[e + 1] - added_offsets[e] + 1
    return d


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def refine_face_keys(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    inside: wp.array[wp.int32],
    added_offsets: wp.array[wp.int32],
    out_keys: wp.array2d[wp.int32],
) -> None:
    # Each face's sorted divisions, the partition it takes (all zero for a quad's upper triangle).
    f = wp.int32(wp.tid())
    d = refine_face_divisions(faces, twins, ranks, added_offsets, face_halfedges(inside, twins, f))
    idx = partition_sides(d)
    for i in range(4):
        out_keys[f, i] = d[idx[i]]


@wp.kernel(enable_backward=False)
def refine_face_counts(
    face_key: wp.array[wp.int32],
    key_triangles: wp.array[wp.int32],
    key_interior: wp.array[wp.int32],
    first_interior: wp.int32,
    out_triangles: wp.array[wp.int32],
    out_interior: wp.array[wp.int32],
) -> None:
    # Each face's triangles and interior vertices, its partition's, into the ``f + 1`` slots of two
    # offset tables to be scanned; the interior vertices are numbered from ``first_interior``.
    f = wp.int32(wp.tid())
    key = face_key[f]
    out_triangles[f + 1] = key_triangles[key + 1] - key_triangles[key]
    out_interior[f + 1] = key_interior[key]
    if f == 0:
        out_triangles[0] = 0
        out_interior[0] = first_interior


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def last_corner_halfedges(
    faces: wp.array[wp.int32], inside: wp.array[wp.int32], out_last: wp.array[wp.int32]
) -> None:
    # ``FillRetainedVerts``: the last face through a vertex, by its halfedge, names the vertex's
    # barycentric; a quad's diagonal names none.
    h = wp.int32(wp.tid())
    if inside[h] == 0:
        wp.atomic_max(out_last, faces[h], h)


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def refine_retained_bary(
    twins: wp.array[wp.int32],
    inside: wp.array[wp.int32],
    last: wp.array[wp.int32],
    out_tri: wp.array[wp.int32],
    out_uvw: wp.array[wp.vec4d],
) -> None:
    v = wp.int32(wp.tid())
    indices = bary_indices(inside, twins, last[v])
    uvw = wp.vec4d()
    uvw[indices[1]] = wp.float64(1.0)
    out_tri[v] = indices[0]
    out_uvw[v] = uvw


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def refine_edge_bary(
    twins: wp.array[wp.int32],
    inside: wp.array[wp.int32],
    edge_halfedge: wp.array[wp.int32],
    added_offsets: wp.array[wp.int32],
    n_vertices: wp.int32,
    out_tri: wp.array[wp.int32],
    out_uvw: wp.array[wp.vec4d],
) -> None:
    # An edge's added vertices, evenly along it from its forward halfedge's start.
    e = wp.int32(wp.tid())
    first = added_offsets[e]
    n = added_offsets[e + 1] - first
    indices = bary_indices(inside, twins, edge_halfedge[e])
    if indices[0] < 0:
        return
    frac = wp.float64(1.0) / wp.float64(n + 1)
    for i in range(n):
        uvw = wp.vec4d()
        uvw[indices[2]] = wp.float64(i + 1) * frac
        uvw[indices[1]] = wp.float64(1.0) - uvw[indices[2]]
        out_tri[n_vertices + first + i] = indices[0]
        out_uvw[n_vertices + first + i] = uvw


@wp.func
def refine_local_vertex(
    v: wp.int32,
    n_corners: wp.int32,
    corners: wp.vec4i,
    sorted_divisions: wp.vec4i,
    idx: wp.vec4i,
    edge_offsets: wp.vec4i,
    edge_forward: wp.vec4i,
    interior_offset: wp.int32,
) -> wp.int32:
    # ``Partition::Reindex``'s ``newVerts``: the corners, each sorted side's added vertices in its
    # direction, then the interior.
    if v < n_corners:
        return corners[v]
    base = n_corners
    for i in range(4):
        n = sorted_divisions[i] - 1
        if n > 0:
            if v < base + n:
                j = v - base
                side = idx[i]
                if edge_forward[side] != 0:
                    return edge_offsets[side] + j
                return edge_offsets[side] + n - 1 - j
            base = base + n
    return interior_offset + v - base


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def refine_faces(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    inside: wp.array[wp.int32],
    added_offsets: wp.array[wp.int32],
    n_vertices: wp.int32,
    face_key: wp.array[wp.int32],
    key_triangles: wp.array[wp.int32],
    key_vertices: wp.array[wp.int32],
    partition_triangles: wp.array[wp.vec3i],
    partition_bary: wp.array[wp.vec4d],
    triangle_offsets: wp.array[wp.int32],
    interior_offsets: wp.array[wp.int32],
    face_normals: wp.array[wp.vec3d],
    face_mesh: wp.array[wp.int32],
    face_coplanar: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_normals: wp.array[wp.vec3d],
    out_mesh: wp.array[wp.int32],
    out_coplanar: wp.array[wp.int32],
    out_tri: wp.array[wp.int32],
    out_uvw: wp.array[wp.vec4d],
) -> None:
    # ``Subdivide``'s per-face pass: the cached partition reindexed onto the face's corners,
    # sides and interior, each sub-triangle inheriting the triangle's normal and reference, and
    # the interior vertices' barycentrics in the face.
    f = wp.int32(wp.tid())
    halfedges = face_halfedges(inside, twins, f)
    if halfedges[0] < 0:
        return
    d = refine_face_divisions(faces, twins, ranks, added_offsets, halfedges)
    idx = partition_sides(d)
    sorted_divisions = wp.vec4i(d[idx[0]], d[idx[1]], d[idx[2]], d[idx[3]])
    corners = wp.vec4i(-1, -1, -1, -1)
    edge_offsets = wp.vec4i(0, 0, 0, 0)
    edge_forward = wp.vec4i(0, 0, 0, 0)
    for i in range(4):
        h = halfedges[i]
        if h >= 0:
            corners[i] = faces[h]
            edge_offsets[i] = n_vertices + added_offsets[refine_edge_of(faces, twins, ranks, h)]
            edge_forward[i] = wp.where(faces[h] < faces[halfedge_next(h)], 1, 0)
    is_quad = halfedges[3] >= 0
    n_corners = wp.where(is_quad, 4, 3)
    tri_idx = idx
    out0 = wp.int32(0)
    out1 = wp.int32(1)
    if (not is_quad) and idx[1] != next3(idx[0]):
        tri_idx = wp.vec4i(idx[2], idx[0], idx[1], idx[3])
        for i in range(4):
            edge_forward[i] = 1 - edge_forward[i]
        out0 = 1
        out1 = 0
    ordered = wp.vec4i(-1, -1, -1, -1)
    k = wp.int32(0)
    for i in range(4):
        c = corners[tri_idx[i]]
        if c >= 0:
            ordered[k] = c
            k = k + 1
    key = face_key[f]
    tri_first = key_triangles[key]
    tri_count = key_triangles[key + 1] - tri_first
    interior = interior_offsets[f]
    out_first = triangle_offsets[f]
    for j in range(tri_count):
        local = partition_triangles[tri_first + j]
        o = 3 * (out_first + j)
        out_faces[o + out0] = refine_local_vertex(
            local[0],
            n_corners,
            ordered,
            sorted_divisions,
            idx,
            edge_offsets,
            edge_forward,
            interior,
        )
        out_faces[o + out1] = refine_local_vertex(
            local[1],
            n_corners,
            ordered,
            sorted_divisions,
            idx,
            edge_offsets,
            edge_forward,
            interior,
        )
        out_faces[o + 2] = refine_local_vertex(
            local[2],
            n_corners,
            ordered,
            sorted_divisions,
            idx,
            edge_offsets,
            edge_forward,
            interior,
        )
        out_normals[out_first + j] = face_normals[f]
        out_mesh[out_first + j] = face_mesh[f]
        out_coplanar[out_first + j] = face_coplanar[f]
    v_idx = idx
    if (not is_quad) and idx[1] != next3(idx[0]):
        v_idx = wp.vec4i(idx[2], idx[0], idx[1], idx[3])
    r_idx = wp.vec4i(0, 0, 0, 0)
    for i in range(4):
        r_idx[v_idx[i]] = i
    vert_first = key_vertices[key]
    vert_count = key_vertices[key + 1] - vert_first
    boundary = sorted_divisions[0] + sorted_divisions[1] + sorted_divisions[2] + sorted_divisions[3]
    for s in range(vert_count - boundary):
        b = partition_bary[vert_first + boundary + s]
        out_tri[interior + s] = f
        out_uvw[interior + s] = wp.vec4d(b[r_idx[0]], b[r_idx[1]], b[r_idx[2]], b[r_idx[3]])


# -- smoothing (``CalculateNormals``, ``SmoothByNormals``' tangents, ``InterpTri``) ---------------
#
# Manifold's own ``sin`` and ``cos`` (``include/manifold/math.h``, fdlibm's) for the rotations, and
# exact negation (``-1 *``, where kernel-scope unary minus is ``0 - x`` and loses a negative zero).

SMOOTH_PI = wp.float64(3.14159265358979323846264338327950288)


SMOOTH_TWO_PI = wp.float64(6.28318530717958647692528676655900576)


SMOOTH_PRECISION = wp.float64(1e-12)


SMOOTH_DBL_EPSILON = wp.float64(2.220446049250313e-16)


# A Bezier's homogeneous point and its cross tangent, as rows.
mat24d = wp.types.matrix(shape=(2, 4), dtype=wp.float64)


@wp.func
def angle_between(a: wp.vec3d, b: wp.vec3d) -> wp.float64:
    # ``AngleBetween`` of unit vectors.
    d = linalg_dot(a, b)
    if d >= wp.float64(1.0):
        return wp.float64(0.0)
    if d <= wp.float64(-1.0):
        return SMOOTH_PI
    return portable_acos(d)


@wp.func
def circular_tangent(tangent: wp.vec3d, edge: wp.vec3d) -> wp.vec4d:
    # ``CircularTangent``: the weighted cubic Bezier tangent of a circular arc along ``edge``.
    direction = safe_normalize(tangent)
    weight = wp.max(wp.float64(0.5), linalg_dot(direction, safe_normalize(edge)))
    bz2 = ((direction) * (wp.float64(0.5))) * (wp.sqrt(linalg_dot(edge, edge)))
    t = wp.float64(2.0) / wp.float64(3.0)
    bz3 = wp.lerp(
        wp.vec4d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(1.0)),
        wp.vec4d(bz2[0], bz2[1], bz2[2], weight),
        t,
    )
    return wp.vec4d(bz3[0] / bz3[3], bz3[1] / bz3[3], bz3[2] / bz3[3], bz3[3])


@wp.func
def nonzero3(v: wp.vec3d) -> wp.bool:
    # ``v != vec3(0.)``: any component other than zero (NaN included).
    zero = wp.float64(0.0)
    return not (v[0] == zero and v[1] == zero and v[2] == zero)


@wp.func
def equal3(a: wp.vec3d, b: wp.vec3d) -> wp.bool:
    # ``a == b`` of two vectors, component by component.
    return a[0] == b[0] and a[1] == b[1] and a[2] == b[2]


@wp.func
def sharp_halfedge(
    face_normals: wp.array[wp.vec3d],
    twins: wp.array[wp.int32],
    h: wp.int32,
    min_degrees: wp.float64,
) -> wp.bool:
    # ``SetNormals``' sharp edge: its faces meet at more than ``min_degrees`` (``degrees`` of
    # ``AngleBetween``, ``a * 180 / kPi``).
    angle = angle_between(face_normals[h // 3], face_normals[twins[h] // 3])
    return (angle * wp.float64(180.0)) / SMOOTH_PI > min_degrees


@wp.func
def write_normal_group(
    twins: wp.array[wp.int32],
    after: wp.int32,
    last: wp.int32,
    normal: wp.vec3d,
    out_normals: wp.array[wp.vec3d],
) -> None:
    # One normal group's halfedges: those after the sharp ``after`` up to the sharp ``last``.
    current = after
    steps = wp.int32(0)
    while steps < twins.shape[0]:
        current = halfedge_next(twins[current])
        out_normals[current] = normal
        steps += 1
        if current == last:
            break


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def smoothing_corner_normals(
    positions: wp.array[wp.vec3d],
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    face_normals: wp.array[wp.vec3d],
    vertex_normals: wp.array[wp.vec3d],
    first_halfedge: wp.array[wp.int32],
    min_degrees: wp.float64,
    out_normals: wp.array[wp.vec3d],
) -> None:
    # ``SetNormals``: each outgoing halfedge's normal property. A vertex on fewer than two sharp
    # edges takes its pseudo-normal; otherwise each group of faces between two sharp edges takes
    # its angle-weighted normal, summed in the walk's order from the first sharp edge after the
    # vertex's least halfedge.
    v = wp.int32(wp.tid())
    first = first_halfedge[v]
    if first >= faces.shape[0]:
        return
    n_sharp = wp.int32(0)
    end = wp.int32(-1)
    current = first
    steps = wp.int32(0)
    while steps < faces.shape[0]:
        if sharp_halfedge(face_normals, twins, current, min_degrees):
            n_sharp += 1
            if end < 0:
                end = current
        current = halfedge_next(twins[current])
        steps += 1
        if current == first:
            break
    if n_sharp < 2:
        write_normal_group(twins, first, first, vertex_normals[v], out_normals)
        return
    center = positions[v]
    group = end
    total = wp.vec3d()
    here = safe_normalize(positions[faces[halfedge_next(end)]] - center)
    current = end
    steps = wp.int32(0)
    while steps < faces.shape[0]:
        nxt = halfedge_next(twins[current])
        there = safe_normalize(positions[faces[halfedge_next(nxt)]] - center)
        if current != end and sharp_halfedge(face_normals, twins, current, min_degrees):
            write_normal_group(twins, group, current, safe_normalize(total), out_normals)
            group = current
            total = wp.vec3d()
        direction = safe_normalize(wp.cross(there, here))
        total = total + (direction) * (angle_between(here, there))
        here = there
        current = nxt
        steps += 1
        if current == end:
            break
    write_normal_group(twins, group, end, safe_normalize(total), out_normals)


@wp.func
def tangent_from_normal(
    positions: wp.array[wp.vec3d],
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    face_normals: wp.array[wp.vec3d],
    normal: wp.vec3d,
    h: wp.int32,
) -> wp.vec4d:
    # ``TangentFromNormal``: the circular arc leaving the start orthogonal to ``normal``, its
    # bitangent from the edge's two faces where ``normal`` points against them.
    start = faces[h]
    edge = positions[faces[halfedge_next(h)]] - positions[start]
    edge_normal = face_normals[h // 3] + face_normals[twins[h] // 3]
    bi_tangent = wp.cross(normal, edge)
    if linalg_dot(normal, edge_normal) < wp.float64(0.0):
        bi_tangent = wp.cross(edge_normal, edge)
    return circular_tangent(wp.cross(bi_tangent, normal), edge)


@wp.func
def crease_tangent(
    positions: wp.array[wp.vec3d],
    faces: wp.array[wp.int32],
    prev_normal: wp.vec3d,
    next_normal: wp.vec3d,
    h: wp.int32,
) -> wp.vec4d:
    # ``calculateTangent`` between two normals: the arc along their crease, turned toward the edge.
    edge = positions[faces[halfedge_next(h)]] - positions[faces[h]]
    direction = wp.cross(prev_normal, next_normal)
    sign = wp.where(
        linalg_dot(direction, edge) < wp.float64(0.0), wp.float64(-1.0), wp.float64(1.0)
    )
    return circular_tangent((direction) * (sign), edge)


SMOOTH_MISSING_NORMAL = wp.float64(-3.0)


SMOOTH_INSIDE_QUAD = wp.float64(-1.0)


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def create_tangents(
    positions: wp.array[wp.vec3d],
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    face_normals: wp.array[wp.vec3d],
    vertex_normals: wp.array[wp.vec3d],
    normals: wp.array[wp.vec3d],
    first_halfedge: wp.array[wp.int32],
    out_tangents: wp.array[wp.vec4d],
    out_fixed: wp.array[wp.int32],
) -> None:
    # ``CreateTangents``' vertex pass from the vertex's least halfedge: a halfedge between two equal
    # normals takes ``TangentFromNormal``, one between two different ones the crease's direction
    # and is fixed. A vertex of one normal fixes its first halfedge for the distribution pass.
    # Missing (zero) normals defer to their neighbours, backwards around the vertex; a vertex with
    # none takes its pseudo-normal, and one whose only normal sits on one side of two halfedges
    # aligns them. Each vertex writes only its own outgoing halfedges.
    v = wp.int32(wp.tid())
    e = first_halfedge[v]
    if e >= faces.shape[0]:
        return
    face0 = wp.int32(-1)
    face1 = wp.int32(-1)
    start = wp.int32(-1)
    last_normal = wp.vec3d()
    here = normals[e]
    current = e
    steps = wp.int32(0)
    while steps < faces.shape[0]:
        nxt = halfedge_next(twins[current])
        there = normals[nxt]
        if nonzero3(there) and nonzero3(here):
            if equal3(there, here):
                out_tangents[current] = tangent_from_normal(
                    positions, faces, twins, face_normals, here, current
                )
            else:
                out_fixed[current] = 1
                face0 = -2
                out_tangents[current] = crease_tangent(positions, faces, here, there, current)
        else:
            if nonzero3(here) or nonzero3(there):
                # ``markToAlign``.
                if face0 == -1:
                    face0 = current
                elif face1 == -1:
                    face1 = current
                else:
                    face0 = -2
                if nonzero3(here):
                    last_normal = here
                elif start < 0:
                    start = current
            elif start < 0:
                start = -2
            out_tangents[current] = wp.vec4d(
                last_normal[0], last_normal[1], last_normal[2], SMOOTH_MISSING_NORMAL
            )
        here = there
        current = nxt
        steps += 1
        if current == e:
            break
    if start == -1 and face0 == -1:
        out_fixed[e] = 1
    if start != -1 and not nonzero3(last_normal):
        normal = vertex_normals[v]
        out_fixed[e] = 1
        current = e
        steps = wp.int32(0)
        while steps < faces.shape[0]:
            current = halfedge_next(twins[current])
            out_tangents[current] = tangent_from_normal(
                positions, faces, twins, face_normals, normal, current
            )
            steps += 1
            if current == e:
                break
        return
    if start >= 0:
        current = start
        prev_normal = normals[halfedge_next(twins[current])]
        steps = wp.int32(0)
        while steps < faces.shape[0]:
            if out_tangents[current][3] == SMOOTH_MISSING_NORMAL:
                next_normal = xyz(out_tangents[current])
                if not nonzero3(next_normal):
                    next_normal = last_normal
                if equal3(next_normal, prev_normal):
                    out_tangents[current] = tangent_from_normal(
                        positions, faces, twins, face_normals, prev_normal, current
                    )
                else:
                    out_fixed[current] = 1
                    face0 = -2
                    out_tangents[current] = crease_tangent(
                        positions, faces, prev_normal, next_normal, current
                    )
            current_normal = normals[current]
            if nonzero3(current_normal):
                prev_normal = current_normal
            current = twins[halfedge_prev(current)]
            steps += 1
            if current == start:
                break
    if face0 >= 0 and face1 >= 0:
        p0 = positions[faces[face0]]
        edge0 = positions[faces[halfedge_next(face0)]] - p0
        edge1 = positions[faces[halfedge_next(face1)]] - positions[faces[face1]]
        new_tangent = la_normalize(edge0) - la_normalize(edge1)
        out_tangents[face0] = circular_tangent(new_tangent, edge0)
        out_tangents[face1] = circular_tangent(negated3(new_tangent), edge1)
        out_fixed[face0] = 1
        out_fixed[face1] = 1


@wp.func
def wrap_angle(radians: wp.float64) -> wp.float64:
    if radians < wp.float64(-1.0) * SMOOTH_PI:
        return radians + SMOOTH_TWO_PI
    if radians > SMOOTH_PI:
        return radians - SMOOTH_TWO_PI
    return radians


@wp.func
def qxdir(q: wp.vec4d) -> wp.vec3d:
    two = wp.float64(2.0)
    return wp.vec3d(
        q[3] * q[3] + q[0] * q[0] - q[1] * q[1] - q[2] * q[2],
        (q[0] * q[1] + q[2] * q[3]) * two,
        (q[2] * q[0] - q[1] * q[3]) * two,
    )


@wp.func
def qrot(q: wp.vec4d, v: wp.vec3d) -> wp.vec3d:
    # ``la::qrot``: ``qxdir * v.x + qydir * v.y + qzdir * v.z``.
    two = wp.float64(2.0)
    x = qxdir(q)
    y = wp.vec3d(
        (q[0] * q[1] - q[2] * q[3]) * two,
        q[3] * q[3] - q[0] * q[0] + q[1] * q[1] - q[2] * q[2],
        (q[1] * q[2] + q[0] * q[3]) * two,
    )
    z = wp.vec3d(
        (q[2] * q[0] + q[1] * q[3]) * two,
        (q[1] * q[2] - q[0] * q[3]) * two,
        q[3] * q[3] - q[0] * q[0] - q[1] * q[1] + q[2] * q[2],
    )
    return (x) * (v[0]) + (y) * (v[1]) + (z) * (v[2])


@wp.func
def axis_angle_quat(axis: wp.vec3d, angle: wp.float64) -> wp.vec4d:
    # ``rotation_quat(axis, angle)``.
    s = portable_sin(angle / wp.float64(2.0))
    return wp.vec4d(axis[0] * s, axis[1] * s, axis[2] * s, portable_cos(angle / wp.float64(2.0)))


@wp.func
def distribute_step(
    positions: wp.array[wp.vec3d],
    faces: wp.array[wp.int32],
    tangents: wp.array[wp.vec4d],
    current: wp.int32,
    center: wp.vec3d,
) -> wp.vec3d:
    return safe_normalize(positions[faces[halfedge_next(current)]] - center)


@wp.func
def distribute_arc(
    positions: wp.array[wp.vec3d],
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    vertex_normals: wp.array[wp.vec3d],
    tangents: wp.array[wp.vec4d],
    fixed: wp.array[wp.int32],
    h: wp.int32,
) -> wp.int32:
    # ``DistributeTangents``: from the fixed halfedge ``h`` to the next, returned, rotate the free
    # tangents so their angles share the ratios of the triangle angles between their edges. With one
    # fixed halfedge the whole circle turns to an average offset and that halfedge is no longer
    # fixed, so the quads may take its edge.
    approx_normal = vertex_normals[faces[h]]
    center = positions[faces[h]]
    first_tangent = safe_normalize(xyz(tangents[h]))
    # First walk: the normal, the count, and the last current and desired angles.
    normal = wp.vec3d()
    last_edge = distribute_step(positions, faces, tangents, h, center)
    last_tangent = first_tangent
    desired = wp.float64(0.0)
    current_angle = wp.float64(0.0)
    count = wp.int32(0)
    current = h
    steps = wp.int32(0)
    while steps < twins.shape[0]:
        current = halfedge_next(twins[current])
        this_edge = distribute_step(positions, faces, tangents, current, center)
        this_tangent = safe_normalize(xyz(tangents[current]))
        normal = normal + wp.cross(this_tangent, last_tangent)
        desired = angle_between(this_edge, last_edge) + desired
        if current == h:
            current_angle = SMOOTH_TWO_PI
        else:
            current_angle = angle_between(this_tangent, first_tangent)
            if linalg_dot(approx_normal, wp.cross(this_tangent, first_tangent)) < wp.float64(0.0):
                current_angle = SMOOTH_TWO_PI - current_angle
        count += 1
        last_edge = this_edge
        last_tangent = this_tangent
        steps += 1
        if fixed[current] != 0:
            break
    end = current
    if count == 1 or linalg_dot(normal, normal) == wp.float64(0.0):
        return end
    scale = current_angle / desired
    offset = wp.float64(0.0)
    if end == h:
        # Second walk: the average offset.
        last_edge = distribute_step(positions, faces, tangents, h, center)
        desired = wp.float64(0.0)
        current = h
        steps = wp.int32(0)
        while steps < twins.shape[0]:
            current = halfedge_next(twins[current])
            this_edge = distribute_step(positions, faces, tangents, current, center)
            this_tangent = safe_normalize(xyz(tangents[current]))
            desired = angle_between(this_edge, last_edge) + desired
            angle = SMOOTH_TWO_PI
            if current != h:
                angle = angle_between(this_tangent, first_tangent)
                if linalg_dot(approx_normal, wp.cross(this_tangent, first_tangent)) < wp.float64(
                    0.0
                ):
                    angle = SMOOTH_TWO_PI - angle
            offset = offset + wrap_angle(angle - scale * desired)
            last_edge = this_edge
            steps += 1
            if fixed[current] != 0:
                break
        offset = offset / wp.float64(count)
    axis = la_normalize(normal)
    # Third walk: rotate, the desired angles scaled and clamped against their neighbours. Each
    # entry's current angle and raw cumulative desired angle are recomputed from the tangents
    # as they were, the next entry's raw angle from the next halfedge.
    last_edge = distribute_step(positions, faces, tangents, h, center)
    raw = wp.float64(0.0)
    previous = wp.float64(0.0)
    i = wp.int32(0)
    current = h
    steps = wp.int32(0)
    while steps < twins.shape[0]:
        current = halfedge_next(twins[current])
        if current != h and fixed[current] != 0:
            break
        this_edge = distribute_step(positions, faces, tangents, current, center)
        tangent = xyz(tangents[current])
        this_tangent = safe_normalize(tangent)
        raw = angle_between(this_edge, last_edge) + raw
        angle_now = SMOOTH_TWO_PI
        if current != h:
            angle_now = angle_between(this_tangent, first_tangent)
            if linalg_dot(approx_normal, wp.cross(this_tangent, first_tangent)) < wp.float64(0.0):
                angle_now = SMOOTH_TWO_PI - angle_now
        d = raw * scale
        if d - previous > SMOOTH_PI:
            d = previous + SMOOTH_PI
        elif i + 1 < count:
            look = halfedge_next(twins[current])
            next_raw = (
                angle_between(distribute_step(positions, faces, tangents, look, center), this_edge)
                + raw
            )
            if scale * next_raw - d > SMOOTH_PI:
                d = scale * next_raw - SMOOTH_PI
        angle = angle_now - d - offset
        q = axis_angle_quat(axis, angle)
        rotated = qrot(q, tangent)
        tangents[current] = wp.vec4d(rotated[0], rotated[1], rotated[2], tangents[current][3])
        previous = d
        last_edge = this_edge
        i += 1
        steps += 1
        if fixed[current] != 0:
            break
    if end == h:
        fixed[h] = 0
    return end


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def distribute_tangents(
    positions: wp.array[wp.vec3d],
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    vertex_normals: wp.array[wp.vec3d],
    first_halfedge: wp.array[wp.int32],
    tangents: wp.array[wp.vec4d],
    fixed: wp.array[wp.int32],
) -> None:
    # ``distribute_arc`` over each arc of a vertex in turn. A thread a vertex, not a halfedge: a
    # smooth vertex fixes one halfedge of its six, its least, and a warp of halfedges ran the
    # ``float64`` walk for the few lanes that had one (5x).
    v = wp.int32(wp.tid())
    e = first_halfedge[v]
    if e >= faces.shape[0]:
        return
    h = e
    steps = wp.int32(0)
    while fixed[h] == 0:
        h = halfedge_next(twins[h])
        steps += 1
        if h == e or steps == twins.shape[0]:
            return
    last = h
    steps = wp.int32(0)
    while steps < twins.shape[0]:
        h = distribute_arc(positions, faces, twins, vertex_normals, tangents, fixed, h)
        steps += 1
        if h == last or fixed[h] == 0:
            break


@wp.func
def quad_edge_direction(tangents: wp.array[wp.vec4d], h: wp.int32) -> wp.vec3d:
    # ``MarkQuads``' ``edgeDir``.
    return safe_normalize(xyz(tangents[h]))


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def quad_costs(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    tangents: wp.array[wp.vec4d],
    fixed: wp.array[wp.int32],
    out_cost: wp.array[wp.float64],
) -> None:
    # ``MarkQuads``' candidates: an edge fixed on neither side whose two triangles make a quad
    # whose corners' tangents are near square (a rectangle costs zero); -1 for any other halfedge.
    e = wp.int32(wp.tid())
    cost = wp.float64(-1.0)
    pair = twins[e]
    if faces[e] < faces[halfedge_next(e)] and fixed[e] == 0 and fixed[pair] == 0:
        q0 = halfedge_next(e)
        q1 = halfedge_prev(e)
        q2 = halfedge_next(pair)
        q3 = halfedge_prev(pair)
        p0 = linalg_dot(quad_edge_direction(tangents, twins[q0]), quad_edge_direction(tangents, q1))
        p1 = linalg_dot(quad_edge_direction(tangents, twins[q2]), quad_edge_direction(tangents, q3))
        p2 = linalg_dot(quad_edge_direction(tangents, q0), quad_edge_direction(tangents, twins[q3]))
        p3 = linalg_dot(quad_edge_direction(tangents, q2), quad_edge_direction(tangents, twins[q1]))
        total = wp.abs(p0 + p1) + wp.abs(p2 + p3)
        sqrt3 = wp.sqrt(wp.float64(3.0))
        largest = wp.max(wp.max(wp.abs(p0), wp.abs(p1)), wp.max(wp.abs(p2), wp.abs(p3)))
        if total < sqrt3 and largest < sqrt3 / wp.float64(2.0):
            cost = total
    out_cost[e] = cost


@wp.func
def marked_inside_quad(tangents: wp.array[wp.vec4d], h: wp.int32) -> wp.bool:
    # ``IsMarkedInsideQuad``.
    return tangents[h][3] == SMOOTH_INSIDE_QUAD


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def mark_quads(
    order: wp.array[wp.int32], twins: wp.array[wp.int32], tangents: wp.array[wp.vec4d]
) -> None:
    # ``MarkQuads``' greedy pass, one thread: in cost order, an edge whose two triangles have no
    # marked side becomes a quad's diagonal on both halfedges.
    for i in range(order.shape[0]):
        e = order[i]
        pair = twins[e]
        if (
            marked_inside_quad(tangents, halfedge_next(e))
            or marked_inside_quad(tangents, halfedge_prev(e))
            or marked_inside_quad(tangents, halfedge_next(pair))
            or marked_inside_quad(tangents, halfedge_prev(pair))
        ):
            continue
        zero = wp.float64(0.0)
        tangents[e] = wp.vec4d(zero, zero, zero, SMOOTH_INSIDE_QUAD)
        tangents[pair] = wp.vec4d(zero, zero, zero, SMOOTH_INSIDE_QUAD)


@wp.func
def lightest_open_side(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    costs: wp.array[wp.float64],
    paired: wp.array[wp.int32],
    turn: wp.int32,
    f: wp.int32,
) -> wp.int32:
    # The forward halfedge of face ``f``'s first candidate edge in ``mark_quads``' order (the
    # cheapest, the lower halfedge of a tie) whose other face was not paired before round ``turn``;
    # -1 when it has none.
    lightest = wp.int32(-1)
    least = wp.float64(0.0)
    for side in range(3):
        h = 3 * f + side
        pair = twins[h]
        e = wp.where(faces[h] < faces[halfedge_next(h)], h, pair)
        cost = costs[e]
        if cost < wp.float64(0.0):
            continue
        other = paired[pair // 3]
        if other != 0 and other < turn:
            continue
        if lightest < 0 or cost < least or (cost == least and e < lightest):
            lightest = e
            least = cost
    return lightest


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def pair_quads(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    costs: wp.array[wp.float64],
    turn: wp.int32,
    paired: wp.array[wp.int32],
    tangents: wp.array[wp.vec4d],
    out_open: wp.array[wp.int32],
) -> None:
    # One round of ``mark_quads``' greedy pass with every face at once. The pass takes an edge when
    # neither of its faces is in a quad yet, so an edge that comes first among the open edges of
    # both its faces is taken whatever the rest do: each such pair of faces is made, and the rounds
    # reach the pass's own answer. ``paired`` (zeroed) holds the round (from 1) that closed a
    # face, and a round reads the faces it closes itself as still open, so the order its threads run
    # in changes nothing. ``out_open[0]`` is the last round that left a face waiting.
    f = wp.int32(wp.tid())
    if paired[f] != 0:
        return
    e = lightest_open_side(faces, twins, costs, paired, turn, f)
    if e < 0:
        paired[f] = turn
        return
    other = twins[e] // 3
    if other == f:
        other = e // 3
    if lightest_open_side(faces, twins, costs, paired, turn, other) != e:
        out_open[0] = turn
        return
    paired[f] = turn
    zero = wp.float64(0.0)
    tangents[wp.where(e // 3 == f, e, twins[e])] = wp.vec4d(zero, zero, zero, SMOOTH_INSIDE_QUAD)


@wp.func
def homogeneous4(v: wp.vec4d) -> wp.vec4d:
    return wp.vec4d(v[0] * v[3], v[1] * v[3], v[2] * v[3], v[3])


@wp.func
def homogeneous3(v: wp.vec3d) -> wp.vec4d:
    return wp.vec4d(v[0], v[1], v[2], wp.float64(1.0))


@wp.func
def h_normalize(v: wp.vec4d) -> wp.vec3d:
    if v[3] == wp.float64(0.0):
        return xyz(v)
    return wp.vec3d(v[0] / v[3], v[1] / v[3], v[2] / v[3])


@wp.func
def bezier_control(point: wp.vec3d, tangent: wp.vec4d) -> wp.vec4d:
    # ``Bezier``: ``Homogeneous(vec4(point, 0) + tangent)``.
    return homogeneous4(
        wp.vec4d(
            point[0] + tangent[0],
            point[1] + tangent[1],
            point[2] + tangent[2],
            wp.float64(0.0) + tangent[3],
        )
    )


@wp.func
def cubic_lerp_point(p0: wp.vec4d, p1: wp.vec4d, p2: wp.vec4d, x: wp.float64) -> wp.vec4d:
    # ``CubicBezier2Linear``'s two points, each ``lerp(lerp(p0, p1, x), lerp(p1, p2, x), x)`` over
    # three consecutive control points (the first over ``p0..p2``, the second over ``p1..p3``).
    return wp.lerp(wp.lerp(p0, p1, x), wp.lerp(p1, p2, x), x)


@wp.func
def orthogonal_to(v: wp.vec3d, alt: wp.vec3d, ref: wp.vec3d) -> wp.vec3d:
    # ``OrthogonalTo``.
    out = v - (ref) * (linalg_dot(v, ref))
    if linalg_dot(out, out) < SMOOTH_PRECISION * linalg_dot(v, v):
        out = alt - (ref) * (linalg_dot(alt, ref))
    return safe_normalize(out)


@wp.func
def matrix_quat(cx: wp.vec3d, cy: wp.vec3d, cz: wp.vec3d) -> wp.vec4d:
    # ``rotation_quat(mat3)`` of the matrix with columns ``cx``, ``cy``, ``cz``.
    q = wp.vec4d(
        cx[0] - cy[1] - cz[2], cy[1] - cx[0] - cz[2], cz[2] - cx[0] - cy[1], cx[0] + cy[1] + cz[2]
    )
    j = wp.int32(0)
    for i in range(1, 4):
        if q[i] > q[j]:
            j = i
    one = wp.float64(1.0)
    s = wp.vec4d(one, cx[1] + cy[0], cz[0] + cx[2], cy[2] - cz[1])
    if j == 1:
        s = wp.vec4d(cx[1] + cy[0], one, cy[2] + cz[1], cz[0] - cx[2])
    elif j == 2:
        s = wp.vec4d(cx[2] + cz[0], cy[2] + cz[1], one, cx[1] - cy[0])
    elif j == 3:
        s = wp.vec4d(cy[2] - cz[1], cz[0] - cx[2], cx[1] - cy[0], one)
    r = wp.vec4d(
        wp.sqrt(wp.max(wp.float64(0.0), one + q[0])),
        wp.sqrt(wp.max(wp.float64(0.0), one + q[1])),
        wp.sqrt(wp.max(wp.float64(0.0), one + q[2])),
        wp.sqrt(wp.max(wp.float64(0.0), one + q[3])),
    )
    length = wp.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3])
    return wp.vec4d(
        wp.copysign(r[0] / length, s[0]),
        wp.copysign(r[1] / length, s[1]),
        wp.copysign(r[2] / length, s[2]),
        wp.copysign(r[3] / length, s[3]),
    )


@wp.func
def qmul(a: wp.vec4d, b: wp.vec4d) -> wp.vec4d:
    return wp.vec4d(
        a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1],
        a[1] * b[3] + a[3] * b[1] + a[2] * b[0] - a[0] * b[2],
        a[2] * b[3] + a[3] * b[2] + a[0] * b[1] - a[1] * b[0],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    )


@wp.func
def qconj(q: wp.vec4d) -> wp.vec4d:
    m = wp.float64(-1.0)
    return wp.vec4d(m * q[0], m * q[1], m * q[2], q[3])


@wp.func
def vector_quat(orig: wp.vec3d, dest: wp.vec3d) -> wp.vec4d:
    # ``rotation_quat(orig, dest)``: the shortest rotation between unit vectors.
    cos_theta = linalg_dot(orig, dest)
    if cos_theta >= wp.float64(1.0) - SMOOTH_DBL_EPSILON:
        return wp.vec4d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(1.0))
    if cos_theta < wp.float64(-1.0) + SMOOTH_DBL_EPSILON:
        axis = wp.cross(wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(1.0)), orig)
        if linalg_dot(axis, axis) < SMOOTH_DBL_EPSILON:
            axis = wp.cross(wp.vec3d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0)), orig)
        return axis_angle_quat(la_normalize(axis), SMOOTH_PI)
    axis = wp.cross(orig, dest)
    s = wp.sqrt((wp.float64(1.0) + cos_theta) * wp.float64(2.0))
    return wp.vec4d(
        axis[0] * (wp.float64(1.0) / s),
        axis[1] * (wp.float64(1.0) / s),
        axis[2] * (wp.float64(1.0) / s),
        s * wp.float64(0.5),
    )


@wp.func
def slerp(x: wp.vec4d, y: wp.vec4d, a: wp.float64, long_way: wp.bool) -> wp.vec4d:
    z = y
    cos_theta = x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3]
    if (cos_theta < wp.float64(0.0)) != long_way:
        m = wp.float64(-1.0)
        z = wp.vec4d(m * y[0], m * y[1], m * y[2], m * y[3])
        cos_theta = m * cos_theta
    if wp.abs(cos_theta) > wp.float64(1.0) - SMOOTH_DBL_EPSILON:
        return wp.lerp(x, z, a)
    angle = portable_acos(cos_theta)
    sa = portable_sin((wp.float64(1.0) - a) * angle)
    sb = portable_sin(a * angle)
    sc = portable_sin(angle)
    return wp.vec4d(
        (sa * x[0] + sb * z[0]) / sc,
        (sa * x[1] + sb * z[1]) / sc,
        (sa * x[2] + sb * z[2]) / sc,
        (sa * x[3] + sb * z[3]) / sc,
    )


@wp.func
def rotate_from_to(v: wp.vec3d, start: wp.vec4d, end: wp.vec4d) -> wp.vec3d:
    return qrot(end, qrot(qconj(start), v))


@wp.func
def bezier_to_bezier(
    c0: wp.vec3d,
    c1: wp.vec3d,
    tx0: wp.vec4d,
    tx1: wp.vec4d,
    ty0: wp.vec4d,
    ty1: wp.vec4d,
    x: wp.float64,
    anchor: wp.vec3d,
) -> mat24d:
    # ``Bezier2Bezier``: the point at ``x`` along the edge's Bezier (homogeneous) and the
    # cross tangent there, rotated between the ends' frames; rows of the result.
    p0 = homogeneous3(c0)
    p1 = bezier_control(c0, tx0)
    p2 = bezier_control(c1, tx1)
    p3 = homogeneous3(c1)
    b0 = cubic_lerp_point(p0, p1, p2, x)
    b1 = cubic_lerp_point(p1, p2, p3, x)
    end = h_normalize(wp.lerp(b0, b1, x))
    tangent = safe_normalize(h_normalize(b1) - h_normalize(b0))
    n0 = safe_normalize(xyz(tx0))
    n1 = negated3(safe_normalize(xyz(tx1)))
    bi0 = orthogonal_to(xyz(ty0), anchor - c0, n0)
    bi1 = orthogonal_to(xyz(ty1), anchor - c1, n1)
    q0 = matrix_quat(n0, bi0, wp.cross(n0, bi0))
    q1 = matrix_quat(n1, bi1, wp.cross(n1, bi1))
    edge = c1 - c0
    long_way = linalg_dot(n0, edge) + linalg_dot(n1, edge) < wp.float64(0.0)
    q_tmp = slerp(q0, q1, x, long_way)
    q = qmul(vector_quat(qxdir(q_tmp), tangent), q_tmp)
    delta = wp.lerp(rotate_from_to(xyz(ty0), q0, q), rotate_from_to(xyz(ty1), q1, q), x)
    delta_w = wp.lerp(ty0[3], ty1[3], x)
    e = homogeneous3(end)
    return mat24d(e[0], e[1], e[2], e[3], delta[0], delta[1], delta[2], delta_w)


@wp.func
def row4(m: mat24d, i: wp.int32) -> wp.vec4d:
    return wp.vec4d(m[i, 0], m[i, 1], m[i, 2], m[i, 3])


@wp.func
def bezier_2d(
    c0: wp.vec3d,
    c1: wp.vec3d,
    c2: wp.vec3d,
    c3: wp.vec3d,
    tx0: wp.vec4d,
    tx1: wp.vec4d,
    tx2: wp.vec4d,
    tx3: wp.vec4d,
    ty0: wp.vec4d,
    ty1: wp.vec4d,
    ty2: wp.vec4d,
    ty3: wp.vec4d,
    x: wp.float64,
    y: wp.float64,
    centroid: wp.vec3d,
) -> wp.vec3d:
    # ``Bezier2D``: a quad's point, Bezier across between its two opposite edges' Beziers.
    bez0 = bezier_to_bezier(c0, c1, tx0, tx1, ty0, ty1, x, centroid)
    bez1 = bezier_to_bezier(c2, c3, tx2, tx3, ty2, ty3, wp.float64(1.0) - x, centroid)
    a0 = row4(bez0, 0)
    a3 = row4(bez1, 0)
    a1 = bezier_control(xyz(a0), row4(bez0, 1))
    a2 = bezier_control(xyz(a3), row4(bez1, 1))
    return h_normalize(wp.lerp(cubic_lerp_point(a0, a1, a2, y), cubic_lerp_point(a1, a2, a3, y), y))


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def interp_tri_positions(
    positions: wp.array[wp.vec3d],
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    inside: wp.array[wp.int32],
    tangents: wp.array[wp.vec4d],
    bary_tri: wp.array[wp.int32],
    bary_uvw: wp.array[wp.vec4d],
    out_positions: wp.array[wp.vec3d],
) -> None:
    # ``InterpTri``: a refined vertex on the smooth surface the tangents define over its face.
    v = wp.int32(wp.tid())
    halfedges = face_halfedges(inside, twins, bary_tri[v])
    uvw = bary_uvw[v]
    c = wp.mat44d()
    for i in range(4):
        if halfedges[i] >= 0:
            p = positions[faces[halfedges[i]]]
            c[i, 0] = p[0]
            c[i, 1] = p[1]
            c[i, 2] = p[2]
    for i in range(4):
        if uvw[i] == wp.float64(1.0):
            out_positions[v] = wp.vec3d(c[i, 0], c[i, 1], c[i, 2])
            return
    c0 = wp.vec3d(c[0, 0], c[0, 1], c[0, 2])
    c1 = wp.vec3d(c[1, 0], c[1, 1], c[1, 2])
    c2 = wp.vec3d(c[2, 0], c[2, 1], c[2, 2])
    c3 = wp.vec3d(c[3, 0], c[3, 1], c[3, 2])
    pos_h = wp.vec4d()
    if halfedges[3] < 0:
        third = wp.float64(1.0) / wp.float64(3.0)
        centroid = (c0) * (third) + (c1) * (third) + (c2) * (third)
        for i in range(3):
            j = next3(i)
            k = (i + 2) % 3
            ci = wp.vec3d(c[i, 0], c[i, 1], c[i, 2])
            cj = wp.vec3d(c[j, 0], c[j, 1], c[j, 2])
            ck = wp.vec3d(c[k, 0], c[k, 1], c[k, 2])
            # tangentR[m] = T[h_m], tangentL[m] = T[pair(h_{m-1})].
            r_i = tangents[halfedges[i]]
            r_j = tangents[halfedges[j]]
            r_k = tangents[halfedges[k]]
            l_i = tangents[twins[halfedges[(i + 2) % 3]]]
            l_j = tangents[twins[halfedges[(j + 2) % 3]]]
            l_k = tangents[twins[halfedges[(k + 2) % 3]]]
            x = uvw[k] / (wp.float64(1.0) - uvw[i])
            bez = bezier_to_bezier(cj, ck, r_j, l_k, l_j, r_k, x, centroid)
            b0 = row4(bez, 0)
            b1 = bezier_control(xyz(b0), row4(bez, 1))
            b2 = bezier_control(ci, wp.lerp(r_i, l_i, x))
            b3 = homogeneous3(ci)
            p = h_normalize(
                wp.lerp(
                    cubic_lerp_point(b0, b1, b2, uvw[i]),
                    cubic_lerp_point(b1, b2, b3, uvw[i]),
                    uvw[i],
                )
            )
            pos_h = pos_h + homogeneous4(wp.vec4d(p[0], p[1], p[2], uvw[j] * uvw[k]))
    else:
        quarter = wp.float64(0.25)
        centroid = (c0) * (quarter) + (c1) * (quarter) + (c2) * (quarter)
        centroid = centroid + (c3) * (quarter)
        tx0 = tangents[halfedges[0]]
        tx1 = tangents[twins[halfedges[0]]]
        tx2 = tangents[halfedges[2]]
        tx3 = tangents[twins[halfedges[2]]]
        ty0 = tangents[twins[halfedges[3]]]
        ty1 = tangents[halfedges[1]]
        ty2 = tangents[twins[halfedges[1]]]
        ty3 = tangents[halfedges[3]]
        x = uvw[1] + uvw[2]
        y = uvw[2] + uvw[3]
        px = bezier_2d(c0, c1, c2, c3, tx0, tx1, tx2, tx3, ty0, ty1, ty2, ty3, x, y, centroid)
        py = bezier_2d(
            c1, c2, c3, c0, ty1, ty2, ty3, ty0, tx1, tx2, tx3, tx0, y, wp.float64(1.0) - x, centroid
        )
        pos_h = pos_h + homogeneous4(wp.vec4d(px[0], px[1], px[2], x * (wp.float64(1.0) - x)))
        pos_h = pos_h + homogeneous4(wp.vec4d(py[0], py[1], py[2], y * (wp.float64(1.0) - y)))
    pos = h_normalize(pos_h)
    if not (wp.isfinite(pos[0]) and wp.isfinite(pos[1]) and wp.isfinite(pos[2])):
        pos = c0
    out_positions[v] = pos


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def quad_diagonal_flags(tangents: wp.array[wp.vec4d], out_inside: wp.array[wp.int32]) -> None:
    # ``IsMarkedInsideQuad``: a quad's diagonal.
    h = wp.int32(wp.tid())
    out_inside[h] = wp.where(marked_inside_quad(tangents, h), 1, 0)


# The scale attribute's sum: ``float32`` in arrival order, ``float64`` exact under the
# deterministic setting -- see [`OverloadTable`][ordito.kernels.array.OverloadTable].
SCATTER_SCALE_ATTRIBUTE: OverloadTable


def _register_overloads() -> None:
    """Instantiate every concrete overload of this module's generic kernels."""
    global SCATTER_SCALE_ATTRIBUTE
    SCATTER_SCALE_ATTRIBUTE = OverloadTable(
        scatter_scale_attribute,
        {
            d: [
                wp.array[wp.vec3],
                wp.array[wp.uint64],
                wp.uint64,
                wp.array[d],
                wp.array[wp.float32],
            ]
            for d in (wp.float32, wp.float64)
        },
    )


_register_overloads()


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (HUB_BLOCK_DIM,))
    declare_block_dims(decimate_finish_block, (DECIMATE_FINISH_BLOCK_DIM,))


_declare_block_dims()
