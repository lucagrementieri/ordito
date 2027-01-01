from typing import Any

import warp as wp

from ordito.constants import TILE_1D
from ordito.kernels.algorithms.bfs import ball_row_bounds
from ordito.kernels.array import (
    OverloadTable,
    append_slot,
    claim_row_slot,
    csr_row_long,
    declare_block_dims,
    declare_lazy_kernels,
    declare_map_signatures,
    device_is_cpu,
    greater,
    identity_entry,
    inverse_or_one,
    map_probe,
    mask_and_not,
    mat33d_column,
    row_chunk_entries,
    row_chunk_points,
    row_chunk_slots,
    sort_segment,
    splitmix64_finalize,
    store_coo_key,
    to_vec3,
    to_vec3d,
)
from ordito.kernels.laplacian import (
    cotmatrix_offdiagonal,
    even_row_end,
    even_row_sum,
    even_row_weight,
    face_half_cotangents,
    operator_row,
    operator_row_entries,
    operator_row_warp,
    point_edge_weight,
    umbrella_entry,
)
from ordito.kernels.linalg import (
    csr_row_dot,
    free_row,
    mat66d,
    selected_row,
    shifted_scalar_entry,
    solve_by_pivots_6,
    solve_by_reflections_6,
    vec6d,
)
from ordito.kernels.measures import lane_signed_volume
from ordito.kernels.normals import gathered_area_weighted_normal
from ordito.kernels.predicates import (
    add_carried_product,
    add_offset_product,
    angle_defect,
    carried,
    carried_difference,
    carried_dot,
    carried_product,
    carried_scaled,
    carried_sum,
    closest_point_on_segment,
    plane_basis,
    power_of_two_below,
    product_sum_value,
    symmetric_eigen,
    triangle_area_vector,
)
from ordito.kernels.reduce import (
    block_barrier,
    block_chunk,
    block_max,
    block_sum,
    fold_block_totals,
    last_ticket,
    peer_counted_add,
    stage_block_fold,
    store_block_sum,
    warp_active_lanes,
    warp_lane_leads,
    warp_long_rows,
    warp_lowest_row,
    write_block_value,
)
from ordito.kernels.scatter import add_corner_triple
from ordito.kernels.triangles import corner_triple, local_corner

wp.set_module_options({"enable_backward": False})

# DBL_EPSILON, the relative accuracy of a float64. The area-equalizing solve compares its system's
# determinant against this times the trace's power, which is the scale-free way to ask whether the
# 1-ring is degenerate enough that the solution cannot be trusted.
DOUBLE_EPSILON = wp.float64(2.220446049250313e-16)


# ---------------------------------------------------------------------------
# Region Dirichlet / least-squares smoothing
# ---------------------------------------------------------------------------


@wp.kernel
def edge_cotan_add(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    inverse: wp.array[wp.int32],
    out_w: wp.array[wp.Float],
) -> None:
    # Accumulate each face corner's cotangent into its opposite unique edge; the two incident faces
    # sum to the cotangent edge weight cot(alpha) + cot(beta).
    #
    # The per-corner cotangent is ``laplacian.face_half_cotangents`` (its own
    # denominator/degenerate-triangle guard, rather than a second independent one derived from the
    # raw cross product) doubled back to a full cotangent, since this accumulator -- unlike
    # ``laplacian.cotmatrix`` -- wants ``cot(alpha) + cot(beta)`` rather than the half-cotangent
    # convention `laplacian.py`'s own docstring explains. ``inverse[f*3+k]`` is the unique edge id
    # of edge ``(v_k, v_{k+1})`` (``edges.faces_to_edges``'s convention), whose cotangent
    # contribution from this triangle is the angle *opposite* that edge -- i.e. the angle at the
    # corner not on it -- which is why the three half-cotangents land rotated by one slot below.
    #
    # ``float32`` sums in arrival order, or under the deterministic setting ``float64`` sums of the
    # same ``float32`` cotangents (``scatter_face_areas_exact``'s device), the overloads in
    # ``EDGE_COTAN_ADD``. A sum of a few ``float32`` values is exact in ``float64`` while their
    # exponents span under ``29 - log2(count)`` bits, so the commit order changes no bit, and the
    # caller's one narrowing to ``float32`` is the ``float32`` sum a manifold edge's two adds give.
    # The ``float32`` atomics are exact only for those two adds onto zero: on a non-manifold edge
    # (three or more faces, which a refilled self-intersection leaves) they commit in arrival order.
    f = wp.int32(wp.tid())
    half_cotan0, half_cotan1, half_cotan2 = face_half_cotangents(vertices, faces, f)
    two = wp.float32(2.0)
    add_corner_triple(
        out_w,
        inverse,
        f,
        out_w.dtype(two * half_cotan2),
        out_w.dtype(two * half_cotan0),
        out_w.dtype(two * half_cotan1),
    )


# The region solves never assemble a weight *matrix*. Everything they read of the connectivity is
# the vertex -> unique-edge incidence (``incident_edge_counts`` / ``scatter_incident_edges``, then
# ``array.sort_segments``), built once per region pair, and the per-solve weights stay a per-edge
# array: a row walk reads ``weights[e]`` for each incident edge ``e``. Sorting a row by edge id
# sorts it by neighbour too -- the unique-edge table is sorted with the smaller endpoint first, so a
# vertex's edges to smaller neighbours ``(a, v)`` all precede its edges ``(v, b)`` to larger ones,
# each run in neighbour order -- so every row walk visits the neighbours in ascending order, which
# is the column order the ``bsr_from_triplets`` weight matrix these kernels replace stored them in.
# The sums over a row therefore run in the same order and round the same way.
#
# A self-loop edge ``(v, v)`` (a face repeating a vertex) is left out of the incidence: it is no
# neighbour, and in a row it would duplicate the diagonal's column.


@wp.kernel
def incident_edge_counts(
    unique_edges: wp.array2d[wp.int32],
    out_counts: wp.array[wp.int32],
    out_ranks: wp.array2d[wp.int32],
) -> None:
    # Each vertex's number of incident unique edges, one atomic per endpoint, and each edge's rank
    # in its two endpoints' rows -- the value the atomic returns -- so the fill needs no cursor of
    # its own. ``out_counts`` arrives zeroed and is the tail of an ``n + 1`` offsets buffer, which
    # the caller scans in place.
    e = wp.int32(wp.tid())
    a = unique_edges[e, 0]
    b = unique_edges[e, 1]
    if a != b:
        out_ranks[e, 0] = wp.atomic_add(out_counts, a, 1)
        out_ranks[e, 1] = wp.atomic_add(out_counts, b, 1)


@wp.kernel
def scatter_incident_edges(
    unique_edges: wp.array2d[wp.int32],
    offsets: wp.array[wp.int32],
    ranks: wp.array2d[wp.int32],
    out_edges: wp.array[wp.int32],
) -> None:
    # The counting-sort fill of the incidence: ``graph.scatter_neighbor_lists``, writing the edge id
    # rather than the other endpoint -- which is what lets a row walk read the edge's weight -- at
    # the rank ``incident_edge_counts`` handed out. The order within a row is arrival order until
    # ``array.sort_segments`` sorts it.
    e = wp.int32(wp.tid())
    a = unique_edges[e, 0]
    b = unique_edges[e, 1]
    if a != b:
        out_edges[offsets[a] + ranks[e, 0]] = e
        out_edges[offsets[b] + ranks[e, 1]] = e


@wp.func
def incident_neighbor(unique_edges: wp.array2d[wp.int32], e: wp.int32, v: wp.int32) -> wp.int32:
    # The endpoint of incident edge ``e`` that is not ``v``.
    return unique_edges[e, 0] + unique_edges[e, 1] - v


@wp.func
def edge_weight(weights: wp.array[wp.float32], e: wp.int32, unit: wp.int32) -> wp.float64:
    # The weight of unique edge ``e``: ``1`` for unit weights (no array is passed), else its
    # clamped cotangent (a degenerate edge gives an arbitrarily high one). ``unit`` is
    # warp-uniform.
    if unit != wp.int32(0):
        return wp.float64(1.0)
    return wp.float64(wp.clamp(weights[e], wp.float32(-1.0), wp.float32(10.0)))


@wp.func
def place_free_entry(
    v: wp.int32, j: wp.int32, slot: wp.int32, diagonal: wp.int32
) -> tuple[wp.int32, wp.int32, wp.int32]:
    # The one layout rule of a free row ``v`` of the free-free pattern: its diagonal sits before
    # its first free neighbour above ``v``, so the row's columns -- free ranks, which are monotone
    # in the vertex index -- are sorted. Called for each free neighbour ``j`` in ascending order
    # with the running ``slot`` and the diagonal's slot (``-1`` until placed); returns ``j``'s slot,
    # the next free slot and the diagonal's. ``close_free_row`` places a diagonal no neighbour
    # came after.
    if diagonal < 0 and j > v:
        diagonal = slot
        slot = slot + 1
    return slot, slot + 1, diagonal


@wp.func
def close_free_row(slot: wp.int32, diagonal: wp.int32) -> wp.int32:
    # The diagonal's slot once the whole row has been walked: see ``place_free_entry``.
    return wp.where(diagonal < 0, slot, diagonal)


@wp.func
def free_degree(
    offsets: wp.array[wp.int32],
    incident: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    free_mask: wp.array[wp.bool],
    v: wp.int32,
) -> wp.int32:
    # ``v``'s free neighbours plus ``v`` itself when free: the length of ``v``'s row of the
    # free-free pattern, and of the column set a least-squares row ``v`` carries.
    count = wp.where(free_mask[v], wp.int32(1), wp.int32(0))
    for k in range(offsets[v], offsets[v + 1]):
        if free_mask[incident_neighbor(unique_edges, incident[k], v)]:
            count += 1
    return count


@wp.kernel
def free_pattern_counts(
    offsets: wp.array[wp.int32],
    incident: wp.array[wp.int32],
    sort_incident: wp.int32,
    unique_edges: wp.array2d[wp.int32],
    free_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # Row lengths of the free-free pattern -- the diagonal plus the free neighbours -- which is the
    # sparsity of the fixed-rim system ``D - W`` and of the smooth solve's square block ``L_ff``
    # alike. ``out_counts`` is the tail of the ``n_free + 1`` offsets buffer.
    #
    # With ``sort_incident`` set (warp-uniform) the same thread first puts vertex ``v``'s incidence
    # in neighbour order (``array.sort_segment``, the ``sort_segments`` rule), in place: the count
    # reads only ``v``'s own row, so a freshly scattered incidence is sorted and counted in one
    # pass. Every row is sorted, free or not, because the incidence is reused by the region's
    # other solve. Unset, ``incident`` arrives sorted and is only read.
    v = wp.int32(wp.tid())
    if sort_incident != 0:
        sort_segment(offsets, incident, v)
    ri = selected_row(free_mask, free_map, v)
    if ri >= 0:
        out_counts[ri] = free_degree(offsets, incident, unique_edges, free_mask, v)


@wp.kernel
def free_pattern_columns(
    offsets: wp.array[wp.int32],
    incident: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    free_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    pattern_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
) -> None:
    # The free-free pattern's columns, sorted (``place_free_entry``). Positions only: every solve
    # over the region writes its own values into these slots.
    v = wp.int32(wp.tid())
    ri = selected_row(free_mask, free_map, v)
    if ri < 0:
        return
    slot = pattern_offsets[ri]
    diagonal = wp.int32(-1)
    for k in range(offsets[v], offsets[v + 1]):
        j = incident_neighbor(unique_edges, incident[k], v)
        cj = selected_row(free_mask, free_map, j)
        if cj >= 0:
            entry, slot, diagonal = place_free_entry(v, j, slot, diagonal)
            out_columns[entry] = cj
    out_columns[close_free_row(slot, diagonal)] = ri


@wp.func
def gather_free_positions(
    points: wp.array[wp.vec3],
    v: wp.int32,
    i: wp.int32,
    out_sol_x: wp.array[wp.float64],
    out_sol_y: wp.array[wp.float64],
    out_sol_z: wp.array[wp.float64],
) -> None:
    # Seed free unknown ``i`` (vertex ``v``) with its current position: the inverse of
    # ``scatter_free_solution``, written by each region solve's assembly kernel for its own rows.
    # Both solves ask CG for the free vertices' *new* positions, whose best available initial guess
    # is their current ones -- and for a vertex no face refers to it is the only one, because such
    # a vertex contributes no row and CG never writes its entry. Seeding from zeros would leave it
    # at the origin. The speed is the smaller half of why this exists.
    p = points[v]
    out_sol_x[i] = wp.float64(p[0])
    out_sol_y[i] = wp.float64(p[1])
    out_sol_z[i] = wp.float64(p[2])


@wp.kernel
def dirichlet_system_values(
    offsets: wp.array[wp.int32],
    incident: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    weights: wp.array[wp.float32],
    unit: wp.int32,
    free_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    pattern_offsets: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    stabilizer: wp.float64,
    out_values: wp.array[wp.float64],
    out_rhs_x: wp.array[wp.float64],
    out_rhs_y: wp.array[wp.float64],
    out_rhs_z: wp.array[wp.float64],
    out_sol_x: wp.array[wp.float64],
    out_sol_y: wp.array[wp.float64],
    out_sol_z: wp.array[wp.float64],
    out_points: wp.array[wp.vec3],
) -> None:
    # SPD umbrella system ``A = D - W`` over the free vertices, sharp boundary, written into the
    # free-free pattern: ``-w`` off the diagonal, ``stabilizer + sum w`` on it, and the fixed
    # one-ring neighbours folded into the right-hand side, plus the optional stabilizer's pull.
    # The solve's initial guess too (``gather_free_positions``), with the same positions in
    # ``out_points`` (unless empty) for a factorization's ordering.
    v = wp.int32(wp.tid())
    ri = selected_row(free_mask, free_map, v)
    if ri < 0:
        return
    gather_free_positions(points, v, ri, out_sol_x, out_sol_y, out_sol_z)
    if out_points.shape[0] > 0:
        out_points[ri] = points[v]
    sum_w = stabilizer
    rhs = stabilizer * to_vec3d(points[v])
    slot = pattern_offsets[ri]
    diagonal = wp.int32(-1)
    for k in range(offsets[v], offsets[v + 1]):
        e = incident[k]
        j = incident_neighbor(unique_edges, e, v)
        w = edge_weight(weights, e, unit)
        sum_w += w
        if free_mask[j]:
            entry, slot, diagonal = place_free_entry(v, j, slot, diagonal)
            out_values[entry] = -w
        else:
            rhs += w * to_vec3d(points[j])
    out_values[close_free_row(slot, diagonal)] = sum_w
    out_rhs_x[ri] = rhs[0]
    out_rhs_y[ri] = rhs[1]
    out_rhs_z[ri] = rhs[2]


@wp.kernel
def least_squares_rows(
    offsets: wp.array[wp.int32],
    incident: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    weights: wp.array[wp.float32],
    unit: wp.int32,
    free_mask: wp.array[wp.bool],
    points: wp.array[wp.vec3],
    out_row_sums: wp.array[wp.float64],
    out_rhs: wp.array[wp.vec3d],
    out_free_degree: wp.array[wp.int32],
) -> None:
    # One least-squares umbrella row per vertex of R = the free vertices plus their first fixed
    # ring: ``p_v = sum_d (w_vd / sumW) p_d``, whose free neighbours are unknowns and whose fixed
    # ones move to the right-hand side ``b_v`` (``-p_v`` too, for a fixed row). A row is *valid*
    # when ``v`` is in R and ``sumW != 0``, and ``out_row_sums`` carries that as its value: ``sumW``
    # for a valid row, ``0`` otherwise, so every later reader asks one question of one number.
    # ``out_rhs`` is written for valid rows only, and ``out_free_degree`` (``free_degree``) for all.
    # M itself is never stored: its entry ``(v, j)`` is ``-w_vj / sumW_v`` (``1`` on a free row's
    # own column), which the normal-equations kernels below recompute from the same two numbers.
    v = wp.int32(wp.tid())
    start = offsets[v]
    end = offsets[v + 1]
    # ``free_degree``'s count, fused into the weight sum's walk; ``v`` is in R exactly when it is
    # non-zero -- free itself, or next to a free vertex.
    count = wp.where(free_mask[v], wp.int32(1), wp.int32(0))
    sum_w = wp.float64(0.0)
    for k in range(start, end):
        e = incident[k]
        sum_w += edge_weight(weights, e, unit)
        if free_mask[incident_neighbor(unique_edges, e, v)]:
            count += 1
    out_free_degree[v] = count
    if count == 0 or sum_w == wp.float64(0.0):
        out_row_sums[v] = wp.float64(0.0)
        return
    out_row_sums[v] = sum_w
    rhs = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    if not free_mask[v]:
        rhs = -to_vec3d(points[v])
    for k in range(start, end):
        e = incident[k]
        j = incident_neighbor(unique_edges, e, v)
        if not free_mask[j]:
            coeff = -edge_weight(weights, e, unit) / sum_w
            rhs -= coeff * to_vec3d(points[j])
    out_rhs[v] = rhs


@wp.func
def least_squares_entry(
    row_sums: wp.array[wp.float64], v: wp.int32, j: wp.int32, w: wp.float64
) -> wp.float64:
    # Entry ``(v, j)`` of M on a valid row ``v``: ``1`` on ``v``'s own column, ``-w_vj / sumW_v``
    # on a free neighbour's. ``w`` is ignored on the diagonal.
    if v == j:
        return wp.float64(1.0)
    return -w / row_sums[v]


@wp.func
def gather_valid_row(
    row_sums: wp.array[wp.float64],
    rhs: wp.array[wp.vec3d],
    free_degrees: wp.array[wp.int32],
    v: wp.int32,
    m: wp.float64,
    ax: wp.float64,
    ay: wp.float64,
    az: wp.float64,
    count: wp.int32,
) -> tuple[wp.float64, wp.float64, wp.float64, wp.int32]:
    # One row ``v`` of M's contribution to column ``i`` of the normal equations, ``m = M_vi``:
    # ``m b_v`` into ``M^T b`` and ``v``'s free columns into the product count. An invalid row
    # contributes nothing.
    if row_sums[v] != wp.float64(0.0):
        b = rhs[v]
        ax += m * b[0]
        ay += m * b[1]
        az += m * b[2]
        count += free_degrees[v]
    return ax, ay, az, count


@wp.func
def write_factor_pair(
    valid_i: wp.bool,
    lij: wp.float64,
    scale_i: wp.float64,
    row_sums: wp.array[wp.float64],
    j: wp.int32,
    slot: wp.int32,
    laplacian_form: wp.int32,
    out_factor: wp.array[wp.float64],
    out_factor_t: wp.array[wp.float64],
    out_factor_narrow: wp.array[wp.float32],
    out_factor_t_narrow: wp.array[wp.float32],
) -> wp.float64:
    # Entry ``slot`` = ``(i, j)`` of ``B = D^-1 L_ff`` and of ``B^T`` (``normal_equations_setup``),
    # given ``L_ij = L_ji``; returns ``|L_ij|`` for the Gershgorin sum, ``0`` on an invalid row.
    # Under ``laplacian_form`` (warp-uniform) the entry of ``L_ff`` itself goes into ``out_factor``
    # alone, zero where row ``i`` or row ``j`` is invalid so the matrix stays symmetric, and the
    # three other buffers are not written.
    sum_j = row_sums[j]
    if laplacian_form != wp.int32(0):
        out_factor[slot] = wp.where(valid_i and sum_j != wp.float64(0.0), lij, wp.float64(0.0))
        return wp.float64(0.0)
    factor = wp.where(valid_i, lij * scale_i, wp.float64(0.0))
    factor_t = wp.where(sum_j != wp.float64(0.0), lij * inverse_or_one(sum_j), wp.float64(0.0))
    out_factor[slot] = factor
    out_factor_t[slot] = factor_t
    out_factor_narrow[slot] = wp.float32(factor)
    out_factor_t_narrow[slot] = wp.float32(factor_t)
    return wp.where(valid_i, wp.abs(lij), wp.float64(0.0))


# Free-vertex rings, counted from the rim, that ``smooth_region``'s V-cycle form lifts
# (``rim_distance_level``, ``normal_equations_setup``'s rim lift).
RIM_RINGS = 32


@wp.kernel
def rim_distance_level(
    offsets: wp.array[wp.int32],
    incident: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    free_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    row_sums: wp.array[wp.float64],
    level: wp.int32,
    out_distance: wp.array[wp.int32],
) -> None:
    # One level of a breadth-first search from the rim over the free vertices, launched for
    # ``level`` 1 to ``RIM_RINGS`` over the zeroed ``out_distance`` (one entry per free row, ``0``
    # for unreached): level 1 marks the free vertices with a fixed neighbour that has a
    # least-squares row (the first fixed ring always does), level ``k`` the unreached ones beside
    # a level ``k - 1`` vertex. A launch writes only unreached entries and reads only level
    # ``k - 1`` ones, so its threads do not race.
    i = wp.int32(wp.tid())
    ri = selected_row(free_mask, free_map, i)
    if ri < 0:
        return
    if out_distance[ri] != wp.int32(0):
        return
    for k in range(offsets[i], offsets[i + 1]):
        v = incident_neighbor(unique_edges, incident[k], i)
        reached = wp.bool(False)
        if level == wp.int32(1):
            reached = not free_mask[v] and row_sums[v] != wp.float64(0.0)
        else:
            reached = free_mask[v] and out_distance[free_map[v]] == level - wp.int32(1)
        if reached:
            out_distance[ri] = level
            return


@wp.kernel
def normal_equations_setup(
    offsets: wp.array[wp.int32],
    incident: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    weights: wp.array[wp.float32],
    unit: wp.int32,
    free_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    row_sums: wp.array[wp.float64],
    rhs: wp.array[wp.vec3d],
    free_degrees: wp.array[wp.int32],
    pattern_offsets: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    laplacian_form: wp.int32,
    laplacian_shift: wp.float64,
    laplacian_rim: wp.float64,
    laplacian_rim_decay: wp.float64,
    rim_distance: wp.array[wp.int32],
    out_term_counts: wp.array[wp.int32],
    out_atb_x: wp.array[wp.float64],
    out_atb_y: wp.array[wp.float64],
    out_atb_z: wp.array[wp.float64],
    out_factor: wp.array[wp.float64],
    out_factor_t: wp.array[wp.float64],
    out_factor_narrow: wp.array[wp.float32],
    out_factor_t_narrow: wp.array[wp.float32],
    out_ratios: wp.array[wp.float64],
    out_sol_x: wp.array[wp.float64],
    out_sol_y: wp.array[wp.float64],
    out_sol_z: wp.array[wp.float64],
    out_points: wp.array[wp.vec3],
) -> None:
    # Everything of the normal equations ``(M^T M) x = M^T b`` one free unknown ``i`` owns, from
    # the rows ``least_squares_rows`` wrote. The rows of M touching column ``i`` are ``i``'s own and
    # its neighbours', ``V_i = {i} + N(i)``, of which the valid ones count, walked in ascending
    # order -- the order ``M^T``'s row ``i`` stores them in, so ``M^T b`` accumulates as a CSR row
    # dot over ``M^T`` would. Three things come out:
    #
    # - ``M^T b``'s row ``i``;
    # - the number of (row, column) products ``M^T M``'s row ``i`` gathers, ``sum |C_v|`` over the
    #   valid ``v`` in ``V_i``, with ``C_v`` row ``v``'s free columns (``free_degrees``) -- the
    #   term segment ``normal_equations_rows`` builds the row in;
    # - row ``i`` of the preconditioner's factor ``B = D^-1 L_ff`` and of its transpose in the
    #   free-free pattern, in ``float64`` and ``float32`` (what the one-block solve applies), and
    #   the row's Gershgorin quantity ``sum_j |L_ij| / D_i``. ``L_ff`` is the free rows'
    #   Laplacian -- ``sumW`` on the diagonal, ``-w`` off it -- and ``D`` its diagonal, ``1`` on
    #   an invalid row, whose factor row is zero. ``B^T``'s entry ``(i, j)`` is ``L_ji / D_j``:
    #   the pattern is symmetric, so the transpose shares it, and where row ``j`` is invalid the
    #   entry is a structural zero. The arithmetic is ``linalg.SquaredLaplacianPreconditioner``'s
    #   own -- ``L * (1/D)`` through ``inverse_or_one``, the absolute values summed in column
    #   order. Under ``laplacian_form`` (the V-cycle form of that preconditioner, which needs
    #   ``L_ff`` and ``D`` rather than the factor) row ``i`` of ``L_ff + laplacian_shift * D``
    #   goes into ``out_factor`` and ``D_i`` (``1`` on an invalid row) into ``out_ratios``; see
    #   ``write_factor_pair``. The shift makes the matrix definite on a free component no fixed
    #   vertex touches, where ``L_ff`` itself is singular. A free vertex near the rim also adds
    #   a rim lift times ``D_i``, from its ``rim_distance``: ``M^T M`` holds the rim's own rows,
    #   which clamp the surface across the rim where ``L_ff``'s square alone only pins it, and a
    #   stiffened band along the rim stands in for them in the preconditioner.
    #
    # And the solve's initial guess (``gather_free_positions``), with the same positions in
    # ``out_points`` (unless empty) for a factorization's ordering.
    i = wp.int32(wp.tid())
    ri = selected_row(free_mask, free_map, i)
    if ri < 0:
        return
    gather_free_positions(points, i, ri, out_sol_x, out_sol_y, out_sol_z)
    if out_points.shape[0] > 0:
        out_points[ri] = points[i]
    start = offsets[i]
    end = offsets[i + 1]
    sum_i = row_sums[i]
    valid_i = sum_i != wp.float64(0.0)
    scale_i = inverse_or_one(wp.where(valid_i, sum_i, wp.float64(1.0)))
    one = wp.float64(1.0)
    # The diagonal entry written: ``L_ii`` for the factor, ``(1 + shift + rim lift) L_ii`` for
    # ``L_ff``.
    lift = wp.float64(0.0)
    if laplacian_form != wp.int32(0):
        lift = laplacian_shift
    if rim_distance.shape[0] > 0:
        # The rim lift, in units of ``D``, of a free vertex ``rim_distance`` rings from the rim:
        # ``laplacian_rim`` on the first ring, times the decay every ring after, none past
        # ``RIM_RINGS`` (distance ``0``).
        rim_rings = rim_distance[ri]
        if rim_rings > wp.int32(0):
            lift += laplacian_rim * wp.pow(laplacian_rim_decay, wp.float64(rim_rings - wp.int32(1)))
    diagonal_value = sum_i * (one + lift)
    ax = wp.float64(0.0)
    ay = wp.float64(0.0)
    az = wp.float64(0.0)
    terms = wp.int32(0)
    total = wp.float64(0.0)
    slot = pattern_offsets[ri]
    diagonal = wp.int32(-1)
    own_pending = wp.bool(True)
    for k in range(start, end):
        e = incident[k]
        v = incident_neighbor(unique_edges, e, i)
        w = edge_weight(weights, e, unit)
        if own_pending and v > i:
            own_pending = False
            ax, ay, az, terms = gather_valid_row(
                row_sums, rhs, free_degrees, i, one, ax, ay, az, terms
            )
        ax, ay, az, terms = gather_valid_row(
            row_sums,
            rhs,
            free_degrees,
            v,
            least_squares_entry(row_sums, v, i, w),
            ax,
            ay,
            az,
            terms,
        )
        if free_mask[v]:
            before = diagonal
            entry, slot, diagonal = place_free_entry(i, v, slot, diagonal)
            if diagonal != before:
                total += write_factor_pair(
                    valid_i,
                    diagonal_value,
                    scale_i,
                    row_sums,
                    i,
                    diagonal,
                    laplacian_form,
                    out_factor,
                    out_factor_t,
                    out_factor_narrow,
                    out_factor_t_narrow,
                )
            total += write_factor_pair(
                valid_i,
                -w,
                scale_i,
                row_sums,
                v,
                entry,
                laplacian_form,
                out_factor,
                out_factor_t,
                out_factor_narrow,
                out_factor_t_narrow,
            )
    if own_pending:
        ax, ay, az, terms = gather_valid_row(row_sums, rhs, free_degrees, i, one, ax, ay, az, terms)
    if diagonal < 0:
        total += write_factor_pair(
            valid_i,
            diagonal_value,
            scale_i,
            row_sums,
            i,
            slot,
            laplacian_form,
            out_factor,
            out_factor_t,
            out_factor_narrow,
            out_factor_t_narrow,
        )
    out_term_counts[ri] = terms
    out_atb_x[ri] = ax
    out_atb_y[ri] = ay
    out_atb_z[ri] = az
    if laplacian_form != wp.int32(0):
        out_ratios[ri] = wp.where(valid_i, sum_i, wp.float64(1.0))
    else:
        out_ratios[ri] = wp.where(valid_i, total / sum_i, wp.float64(0.0))


@wp.func
def shift_up_one(
    columns: wp.array[wp.int32], values: wp.array[wp.float64], first: wp.int32, end: wp.int32
) -> None:
    # Move entries ``first`` to ``end - 1`` of both arrays up one slot, from the top. On CUDA eight
    # at a time, every load of a chunk issued before its stores: a store waits on its own load, so
    # an entry a step paid a full load latency per entry. ``normal_equations_rows`` on a hole
    # fill's hub patch 1.54 -> 1.21 ms (``saddle_small``), 0.89x ``hemisphere``, 0.93x bunny,
    # bit-identical; calls 0.97x there, at par elsewhere (2026-11-13). Sixteen a chunk no faster.
    if device_is_cpu() != 0:
        for t in range(end, first, -1):
            columns[t] = columns[t - 1]
            values[t] = values[t - 1]
        return
    top = end
    while top > first:
        c = wp.vector(length=8, dtype=wp.int32)
        v = wp.vector(length=8, dtype=wp.float64)
        for j in range(8):
            source = wp.max(top - 1 - j, first)
            c[j] = columns[source]
            v[j] = values[source]
        for j in range(8):
            if top - j > first:
                columns[top - j] = c[j]
                values[top - j] = v[j]
        top -= 8


@wp.func
def accumulate_term(
    column: wp.int32,
    m_vi: wp.float64,
    m_vu: wp.float64,
    start: wp.int32,
    width: wp.int32,
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
) -> wp.int32:
    # Add the term ``M_vi M_vu`` of ``(M^T M)_iu`` into the row's sorted list of distinct columns
    # ``out_columns[start : start + width]`` -- found by bisection, or inserted in order with the
    # tail shifted up one -- and return the list's new width. A column's value starts from its first
    # term's product and takes each later one as a multiply-add, in arrival order.
    lo = wp.int32(0)
    hi = width
    while lo < hi:
        mid = (lo + hi) // 2
        if out_columns[start + mid] < column:
            lo = mid + 1
        else:
            hi = mid
    slot = start + lo
    if lo < width and out_columns[slot] == column:
        out_values[slot] = out_values[slot] + m_vi * m_vu
        return width
    shift_up_one(out_columns, out_values, slot, start + width)
    out_columns[slot] = column
    out_values[slot] = m_vi * m_vu
    return width + 1


@wp.func
def accumulate_row_terms(
    offsets: wp.array[wp.int32],
    incident: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    weights: wp.array[wp.float32],
    unit: wp.int32,
    free_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    row_sums: wp.array[wp.float64],
    v: wp.int32,
    m_vi: wp.float64,
    start: wp.int32,
    width: wp.int32,
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
) -> wp.int32:
    # Row ``v`` of M's terms of ``M^T M``'s row ``i``, ``m_vi = M_vi``: one per free column ``u``
    # of the row, ``M_vu`` being ``1`` on ``v``'s own column and ``-w_vu / sumW_v`` elsewhere --
    # the value ``least_squares_rows``' row stands for. An invalid row has no terms.
    sum_v = row_sums[v]
    if sum_v == wp.float64(0.0):
        return width
    if free_mask[v]:
        width = accumulate_term(
            free_map[v], m_vi, wp.float64(1.0), start, width, out_columns, out_values
        )
    for q in range(offsets[v], offsets[v + 1]):
        e = incident[q]
        u = incident_neighbor(unique_edges, e, v)
        if free_mask[u]:
            width = accumulate_term(
                free_map[u],
                m_vi,
                -edge_weight(weights, e, unit) / sum_v,
                start,
                width,
                out_columns,
                out_values,
            )
    return width


@wp.kernel
def normal_equations_rows(
    offsets: wp.array[wp.int32],
    incident: wp.array[wp.int32],
    unique_edges: wp.array2d[wp.int32],
    weights: wp.array[wp.float32],
    unit: wp.int32,
    free_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    row_sums: wp.array[wp.float64],
    term_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
    out_widths: wp.array[wp.int32],
) -> None:
    # Row ``i`` of ``M^T M``, sorted, in the head of ``i``'s term segment (sized for every term,
    # which bounds the distinct columns), and its length. The terms ``M_vi M_vu`` -- one per free
    # column ``u`` of each valid row ``v`` of ``V_i`` -- are taken in ascending ``v``, so each
    # entry is summed along ``M^T``'s row from its first product, the two factors unrounded into a
    # multiply-add: ``warp.sparse.bsr_mm``'s arithmetic, which it performs in that order for most
    # entries and in its triplet sort's order for the rest, so the two agree to the last bit on most
    # entries and within one rounding on the others. That is ``bsr_mm``'s expansion of the product,
    # per row, rather than one global sort of every term. ``normal_equations_values`` compacts the
    # rows into the CSR.
    i = wp.int32(wp.tid())
    ri = selected_row(free_mask, free_map, i)
    if ri < 0:
        return
    start = term_offsets[ri]
    width = wp.int32(0)
    own_pending = wp.bool(True)
    for k in range(offsets[i], offsets[i + 1]):
        e = incident[k]
        v = incident_neighbor(unique_edges, e, i)
        if own_pending and v > i:
            own_pending = False
            width = accumulate_row_terms(
                offsets,
                incident,
                unique_edges,
                weights,
                unit,
                free_mask,
                free_map,
                row_sums,
                i,
                wp.float64(1.0),
                start,
                width,
                out_columns,
                out_values,
            )
        width = accumulate_row_terms(
            offsets,
            incident,
            unique_edges,
            weights,
            unit,
            free_mask,
            free_map,
            row_sums,
            v,
            least_squares_entry(row_sums, v, i, edge_weight(weights, e, unit)),
            start,
            width,
            out_columns,
            out_values,
        )
    if own_pending:
        width = accumulate_row_terms(
            offsets,
            incident,
            unique_edges,
            weights,
            unit,
            free_mask,
            free_map,
            row_sums,
            i,
            wp.float64(1.0),
            start,
            width,
            out_columns,
            out_values,
        )
    out_widths[ri] = width


@wp.kernel
def mark_anchored_components(
    free_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    incidence_offsets: wp.array[wp.int32],
    pattern_offsets: wp.array[wp.int32],
    labels: wp.array[wp.int32],
    out_anchored: wp.array[wp.int32],
) -> None:
    # Flag the free component (``labels``, over the free-free pattern) of every free vertex with a
    # fixed neighbour. Its pattern row holds the diagonal and one entry per free neighbour, so a
    # vertex has a fixed neighbour exactly when it has more incident edges than that. Every writer
    # stores the same ``1``, so the order the stores land in decides nothing.
    v = wp.int32(wp.tid())
    i = selected_row(free_mask, free_map, v)
    if i < 0:
        return
    degree = incidence_offsets[v + 1] - incidence_offsets[v]
    if degree > pattern_offsets[i + 1] - pattern_offsets[i] - 1:
        out_anchored[labels[i]] = wp.int32(1)


@wp.func
def component_pinned(
    anchored: wp.array[wp.int32], labels: wp.array[wp.int32], row: wp.int32
) -> wp.bool:
    # Whether free row ``row``'s component touches no fixed vertex (``mark_anchored_components``),
    # so a region solve pins it at its seed.
    return anchored[labels[row]] == 0


@wp.kernel
def normal_equations_values(
    free_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    term_offsets: wp.array[wp.int32],
    row_columns: wp.array[wp.int32],
    row_values: wp.array[wp.float64],
    system_offsets: wp.array[wp.int32],
    labels: wp.array[wp.int32],
    anchored: wp.array[wp.int32],
    atb_x: wp.array[wp.float64],
    atb_y: wp.array[wp.float64],
    atb_z: wp.array[wp.float64],
    sol_x: wp.array[wp.float64],
    sol_y: wp.array[wp.float64],
    sol_z: wp.array[wp.float64],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
) -> None:
    # Row ``i`` of ``M^T M`` moved from the head of its term segment into the compact CSR.
    #
    # A row of a free component no fixed vertex touches (``mark_anchored_components``) is written
    # as the identity instead, with the seed (``sol``) as its right-hand side: the component's
    # umbrella rows fix it only up to a translation, so the system does not place it, and pinning
    # it at its seed keeps its block out of the solve -- a residual of zero there from the start,
    # where its singular block would otherwise stall conjugate gradient under the V-cycle form.
    # Its columns occur only in its own component's rows, which are all pinned, so the matrix stays
    # symmetric. A row with no diagonal entry (a vertex no face refers to) is empty and stays so.
    i = wp.int32(wp.tid())
    ri = selected_row(free_mask, free_map, i)
    if ri < 0:
        return
    source = term_offsets[ri]
    start = system_offsets[ri]
    pinned = component_pinned(anchored, labels, ri)
    has_diagonal = wp.bool(False)
    for s in range(system_offsets[ri + 1] - start):
        column = row_columns[source + s]
        out_columns[start + s] = column
        if pinned:
            out_values[start + s] = identity_entry(column, ri)
            if column == ri:
                has_diagonal = True
        else:
            out_values[start + s] = row_values[source + s]
    if has_diagonal:
        atb_x[ri] = sol_x[ri]
        atb_y[ri] = sol_y[ri]
        atb_z[ri] = sol_z[ri]


@wp.kernel
def pin_unanchored_dirichlet_rows(
    free_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    pattern_offsets: wp.array[wp.int32],
    pattern_columns: wp.array[wp.int32],
    labels: wp.array[wp.int32],
    anchored: wp.array[wp.int32],
    sol_x: wp.array[wp.float64],
    sol_y: wp.array[wp.float64],
    sol_z: wp.array[wp.float64],
    out_values: wp.array[wp.float64],
    out_rhs_x: wp.array[wp.float64],
    out_rhs_y: wp.array[wp.float64],
    out_rhs_z: wp.array[wp.float64],
) -> None:
    # ``dirichlet_system_values``' rows of a free component no fixed vertex touches, rewritten as
    # the identity with the seed as their right-hand side: ``normal_equations_values``' pinning, for
    # the fixed-rim system. The component's umbrella rows sum to zero on it, so the system was
    # singular there and conjugate gradient pulled it onto its seed's mean; pinned, it keeps its
    # input position and the matrix is definite. Its columns occur only in its own rows, so the
    # matrix stays symmetric.
    v = wp.int32(wp.tid())
    ri = selected_row(free_mask, free_map, v)
    if ri < 0 or not component_pinned(anchored, labels, ri):
        return
    for k in range(pattern_offsets[ri], pattern_offsets[ri + 1]):
        out_values[k] = identity_entry(pattern_columns[k], ri)
    out_rhs_x[ri] = sol_x[ri]
    out_rhs_y[ri] = sol_y[ri]
    out_rhs_z[ri] = sol_z[ri]


@wp.kernel
def scatter_free_solution(
    free_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    sol_x: wp.array[wp.float64],
    sol_y: wp.array[wp.float64],
    sol_z: wp.array[wp.float64],
    out_points: wp.array[wp.vec3],
) -> None:
    # The solved positions: the reduced solve's answer over the free vertices, and the position it
    # arrived with for a pinned one. Every vertex is written, so the result needs no copy of
    # ``points`` first. The inverse of ``gather_free_positions``, which seeds the same solve.
    v = wp.int32(wp.tid())
    i = selected_row(free_mask, free_map, v)
    if i >= 0:
        out_points[v] = wp.vec3(wp.float32(sol_x[i]), wp.float32(sol_y[i]), wp.float32(sol_z[i]))
    else:
        out_points[v] = points[v]


@wp.kernel
def scatter_piece_vertices(
    piece_vertices: wp.array[wp.vec3],
    vertex_index: wp.array[wp.int32],
    out_vertices: wp.array[wp.vec3],
) -> None:
    # A piece's vertices back into the mesh it was cut from (``_common.mesh_piece``).
    i = wp.int32(wp.tid())
    out_vertices[vertex_index[i]] = piece_vertices[i]


# Rows a block of ``fairing_system_rows`` holds, a row a lane on CUDA (the occupancy of a
# thread-a-row launch); on the CPU device the block's one lane walks them all.
FAIRING_ROWS_PER_BLOCK = 256


@wp.func
def fairing_entry(
    e: wp.int32,
    run_start: wp.array[wp.int32],
    keys: wp.array[wp.uint64],
    count: wp.int32,
    order: wp.array[wp.int32],
    cot_entries: wp.array2d[wp.float64],
    stiffness: wp.array[wp.float64],
    scale: wp.float64,
    m: wp.float64,
) -> tuple[wp.float64, wp.float64]:
    # Off-diagonal pattern entry ``e`` of a fairing pass's row: the stiffness ``raw`` (formed from
    # the half-cotangents with ``stiffness`` empty) and the system's entry
    # (``kernels/linalg.shifted_scalar_entry``).
    raw = wp.float64(0.0)
    if stiffness.shape[0] == 0:
        raw = cotmatrix_offdiagonal(e, run_start, keys, count, order, cot_entries, raw)
    else:
        raw = stiffness[e]
    return raw, shifted_scalar_entry(raw, scale, False, m)


@wp.func
def fairing_diagonal(
    v: wp.int32,
    e: wp.int32,
    total: wp.float64,
    columns: wp.array[wp.int32],
    stiffness: wp.array[wp.float64],
    scale: wp.float64,
    m: wp.float64,
) -> wp.float64:
    # The system's diagonal entry of vertex ``v`` (pattern entry ``e``): minus the off-diagonal
    # stiffness sum ``total``, or the stored stiffness. The flag is read off the pattern rather
    # than written as the constant it is here, as ``kernels/heat.heat_system_rows`` explains: a
    # constant lets the CUDA compiler fuse the mass's addition into the product's rounding.
    raw = -total
    if stiffness.shape[0] != 0:
        raw = stiffness[e]
    return shifted_scalar_entry(raw, scale, columns[e] == v, m)


# The mass standing in for an empty fairing row's: under any vertex's own, so it moves no norm.
FAIRING_HELD_MASS = wp.float64(1e-30)


@wp.func
def held_row(diagonal: wp.float64, m: wp.float64) -> tuple[wp.float64, wp.float64]:
    # A fairing row's diagonal and its mass, the row of a vertex whose faces have all lost their
    # area (the ordinary flow's pinches leave them by the hundred) made the equation that holds it
    # where it is. Left empty the iteration holds it too, but no factorization takes the system, and
    # the other rows of a pinched pass take the iteration thousands of rounds.
    empty = diagonal == wp.float64(0.0)
    return (wp.where(empty, FAIRING_HELD_MASS, diagonal), wp.where(empty, FAIRING_HELD_MASS, m))


@wp.func
def fairing_row_tail(
    i: wp.int32,
    m: wp.float64,
    p: wp.vec3d,
    pinned: wp.vec3d,
    out_rhs: wp.array2d[wp.float64],
    out_solution: wp.array2d[wp.float64],
) -> None:
    # A fairing row's right-hand side ``(M V)_u - A_ub x_b`` (``pinned`` the subtracted pinned
    # columns, zero without them) and its CG seed, the vertex's current position.
    out_rhs[0, i] = pinned[0] + m * p[0]
    out_rhs[1, i] = pinned[1] + m * p[1]
    out_rhs[2, i] = pinned[2] + m * p[2]
    out_solution[0, i] = p[0]
    out_solution[1, i] = p[1]
    out_solution[2, i] = p[2]


@wp.kernel
def fairing_system_rows(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    run_start: wp.array[wp.int32],
    keys: wp.array[wp.uint64],
    count: wp.int32,
    order: wp.array[wp.int32],
    cot_entries: wp.array2d[wp.float64],
    stiffness: wp.array[wp.float64],
    area_sums: wp.array[wp.float64],
    scale: wp.float64,
    fixed_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    positions: wp.array[wp.vec3d],
    system_offsets: wp.array[wp.int32],
    system_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
    out_rhs: wp.array2d[wp.float64],
    out_solution: wp.array2d[wp.float64],
) -> None:
    # One implicit-fairing pass's system ``A = M + scale L`` (``scale = -lamb``), its right-hand
    # side and its CG seed (the vertex's current position) over a mesh operator pattern
    # (``laplacian._mesh_operator_pattern``). The stiffness row is the input's ``stiffness``
    # values (the conformalized flow) or, with ``stiffness`` empty, formed from the
    # half-cotangents ``laplacian.cotmatrix_entries_and_area_sums_float64`` writes, as
    # ``laplacian.cotmatrix_rows`` forms it (``cotmatrix_offdiagonal``; the diagonal minus the
    # off-diagonal sum), so the mesh-wide ``L`` is never stored. The mass is ``area_sums`` over
    # three (``scatter.scale_face_sums``) and each entry is
    # ``kernels/linalg.shifted_scalar_entry``'s.
    #
    # With ``fixed_mask`` empty every vertex is free and ``A`` is written over the pattern itself
    # with right-hand side ``M V``. Otherwise this is the Dirichlet pass: the free-free block of
    # ``A`` written into the interior pattern a ``linalg.assemble_interior_system`` call built once
    # for the whole flow (``system_offsets`` / ``system_columns``), and the right-hand side
    # ``(M V)_u - A_ub x_b``, the pinned columns subtracted before the mass term is added, as
    # ``interior_row_counts`` / ``interior_system_csr`` extract it. A pinned vertex's value is its
    # ``positions`` entry, which no pass writes.
    #
    # Each vertex's ``area_sums`` entry is cleared once read, pinned or not, so the next pass's
    # face pass adds into zeros with no clear of its own.
    #
    # Launch tiled over ``FAIRING_ROWS_PER_BLOCK`` rows a block. A lane writes its rows' kept
    # entries into consecutive slots in the row's order; a long row (``array.csr_row_long``, a
    # fan's hub) is left to the whole block after, its lanes striding the entries -- each kept
    # entry's slot searched in the system's sorted columns -- and the block summing the diagonal
    # and the pinned columns in a fixed tree, so a block without one pays one reduction.
    blk, lane = wp.tid()
    base, rows = block_chunk(offsets.shape[0] - 1, blk, FAIRING_ROWS_PER_BLOCK)
    if rows <= 0:
        return
    dirichlet = fixed_mask.shape[0] > 0
    found = wp.int32(0)
    for r in range(lane, rows, wp.block_dim()):
        v = base + r
        if csr_row_long(offsets, v):
            found = 1
            continue
        area_sum = area_sums[v]
        area_sums[v] = wp.float64(0.0)
        i = v
        if dirichlet:
            i = free_row(fixed_mask, free_map, v)
            if i < 0:
                continue
        m = area_sum / wp.float64(3.0)
        slot = system_offsets[i]
        pinned = wp.vec3d()
        total = wp.float64(0.0)
        diagonal_entry = wp.int32(-1)
        diagonal_slot = wp.int32(-1)
        for e in range(offsets[v], offsets[v + 1]):
            j = columns[e]
            if j == v:
                # Formed after the row: from the cotangents it is minus the off-diagonal sum.
                diagonal_entry = e
                diagonal_slot = slot
                slot += 1
                continue
            raw, value = fairing_entry(
                e, run_start, keys, count, order, cot_entries, stiffness, scale, m
            )
            total += raw
            if dirichlet and fixed_mask[j]:
                pinned -= value * positions[j]
            else:
                out_values[slot] = value
                slot += 1
        if diagonal_entry >= 0:
            diagonal, m = held_row(
                fairing_diagonal(v, diagonal_entry, total, columns, stiffness, scale, m), m
            )
            out_values[diagonal_slot] = diagonal
        fairing_row_tail(i, m, positions[v], pinned, out_rhs, out_solution)
    if block_sum(found) == 0:
        return
    for r in range(rows):
        v = base + r
        if not csr_row_long(offsets, v):
            continue
        area_sum = area_sums[v]
        i = v
        if dirichlet:
            i = free_row(fixed_mask, free_map, v)
        if i >= 0:
            m = area_sum / wp.float64(3.0)
            start = offsets[v]
            sys_start = system_offsets[i]
            sys_end = system_offsets[i + 1]
            sums = wp.vec4d()
            diagonal_entry = wp.int32(-1)
            for e in range(start + lane, offsets[v + 1], wp.block_dim()):
                j = columns[e]
                if j == v:
                    diagonal_entry = e
                    continue
                raw, value = fairing_entry(
                    e, run_start, keys, count, order, cot_entries, stiffness, scale, m
                )
                sums[0] = sums[0] + raw
                if dirichlet and fixed_mask[j]:
                    pinned = value * positions[j]
                    sums[1] = sums[1] - pinned[0]
                    sums[2] = sums[2] - pinned[1]
                    sums[3] = sums[3] - pinned[2]
                elif dirichlet:
                    out_values[wp.lower_bound(system_columns, sys_start, sys_end, free_map[j])] = (
                        value
                    )
                else:
                    out_values[sys_start + (e - start)] = value
            sums = block_sum(sums)
            diagonal_entry = block_max(diagonal_entry)
            if lane == 0:
                if diagonal_entry >= 0:
                    diagonal_slot = sys_start + (diagonal_entry - start)
                    if dirichlet:
                        diagonal_slot = wp.lower_bound(system_columns, sys_start, sys_end, i)
                    diagonal, m = held_row(
                        fairing_diagonal(v, diagonal_entry, sums[0], columns, stiffness, scale, m),
                        m,
                    )
                    out_values[diagonal_slot] = diagonal
                fairing_row_tail(
                    i, m, positions[v], wp.vec3d(sums[1], sums[2], sums[3]), out_rhs,
                    out_solution,
                )  # fmt: skip
        # Every lane has read the sum; the next pass's face pass adds into zeros.
        block_barrier()
        if lane == 0:
            area_sums[v] = wp.float64(0.0)


@wp.kernel
def scatter_free_positions(
    fixed_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    sol_x: wp.array[wp.float64],
    sol_y: wp.array[wp.float64],
    sol_z: wp.array[wp.float64],
    out_positions: wp.array[wp.vec3d],
    out_narrowed: wp.array[wp.vec3],
) -> None:
    # Write the reduced solution back to the unpinned vertices only. Pinned ones are left holding
    # whatever they already have, which is their original position -- they never move. Every
    # vertex's position is also written narrowed to ``wp.vec3``, as ``array.astype`` narrows it:
    # the next pass's cotangent and mass build reads that, and after the last pass it is the
    # answer, so no conversion pass follows.
    v = wp.int32(wp.tid())
    i = free_row(fixed_mask, free_map, v)
    position = out_positions[v]
    if i >= 0:
        position = wp.vec3d(sol_x[i], sol_y[i], sol_z[i])
        out_positions[v] = position
    out_narrowed[v] = to_vec3(position)


@wp.kernel
def volume_rescale(
    positions: wp.array[wp.vec3d],
    faces: wp.array[wp.int32],
    anchor_moments: wp.array[wp.float64],
    partials: wp.array[wp.float64],
    state: wp.array[wp.float64],
) -> None:
    """
    Sum the current volume and form the volume constraint's scale and centre from it, once a pass.

    The sum is ``measures.mesh_signed_volume``'s, in ``partials``, a fixed-order commit buffer of
    one slot; the last block, which adds its rows, writes ``state`` = ``[scale, centre x 3]``. The
    anchor is read where its block commits left it: the first four of ``measures.moments``'
    integrals of the input in ``anchor_moments[0:4]``, of which the first is its signed volume. The
    centre is formed the way ``measures.moments`` forms it on the host -- first moment over volume
    in ``float64``, rounded to ``float32``, ``NaN`` for a zero volume -- and stays the *initial*
    one on every pass, as ``trimesh.smoothing.filter_laplacian`` rescales about that fixed point.

    The scale is the cube root of the volume ratio, written ``0`` (no positive scale is) where the
    pass is skipped: a zero current volume, or a ratio that is not positive, which is an
    inconsistently wound or non-watertight input whose "volume" no scale factor can restore. **The
    skip has to leave positions untouched, not scale them by 1**: on a mesh of no volume the
    centre is ``NaN``, and rescaling about it by 1 is ``(p - NaN) + NaN``, which propagates rather
    than cancelling. One cube root a pass, not one a vertex: ``float64`` transcendentals run at a
    small fraction of ``float32``'s rate on this class of device.
    """
    block, lane = wp.tid()
    folded = block_sum(lane_signed_volume(positions, faces, block, lane, wp.float64(0.0)))
    if stage_block_fold(block, lane, folded, partials, 0, 1, last_ticket) == 0:
        return
    n_blocks = partials.shape[0] - 2
    current = fold_block_totals(lane, partials, 0, 1, n_blocks, wp.float64(0.0))
    write_block_value(lane, partials, 0, 1, current)
    if lane != 0:
        return
    scale = wp.float64(0.0)
    if current != wp.float64(0.0):
        ratio = anchor_moments[0] / current
        if ratio > wp.float64(0.0):
            scale = wp.pow(ratio, wp.float64(1.0) / wp.float64(3.0))
    state[0] = scale
    total = anchor_moments[0]
    center = wp.vec3d(wp.float64(wp.nan), wp.float64(wp.nan), wp.float64(wp.nan))
    if total != wp.float64(0.0):
        center = to_vec3d(
            wp.vec3(
                wp.float32(anchor_moments[1] / total),
                wp.float32(anchor_moments[2] / total),
                wp.float32(anchor_moments[3] / total),
            )
        )
    for k in range(3):
        state[1 + k] = center[k]


@wp.func
def rescale_state(state: wp.array[wp.float64]) -> wp.vec4d:
    # ``volume_rescale``'s scale and centre.
    return wp.vec4d(state[0], state[1], state[2], state[3])


@wp.func
def rescaled_to_volume(state: wp.vec4d, position: wp.vec3d) -> wp.vec3d:
    # ``position`` rescaled by the scale and about the centre of ``state`` (``rescale_state``); a
    # zero scale is the skip.
    scale = state[0]
    if scale == wp.float64(0.0):
        return position
    # A uniform rescale about the centre, not the origin: the mesh being smoothed is rarely centred
    # at the origin and ``trimesh.smoothing.filter_laplacian`` rescales about the mesh's own
    # (fixed, initial) centre of mass -- multiplying by ``scale`` alone silently translates the
    # whole mesh on every pass whenever the two points differ, and the error compounds with the
    # iteration count.
    center = wp.vec3d(state[1], state[2], state[3])
    return (position - center) * scale + center


@wp.kernel
def rescale_to_volume(state: wp.array[wp.float64], out_positions: wp.array[wp.vec3d]) -> None:
    # In place: the volume constraint applied to a ``float64`` iterate the smoothing continues from.
    v = wp.int32(wp.tid())
    out_positions[v] = rescaled_to_volume(rescale_state(state), out_positions[v])


@wp.kernel
def rescale_to_volume_narrowed(
    state: wp.array[wp.float64], positions: wp.array[wp.vec3d], out_positions: wp.array[wp.vec3]
) -> None:
    # ``rescale_to_volume`` on a pass's last iterate, narrowed to ``float32`` as it is written.
    v = wp.int32(wp.tid())
    out_positions[v] = to_vec3(rescaled_to_volume(rescale_state(state), positions[v]))


# Each of the five kernels below fuses ``kernels/laplacian.operator_row`` with the step that
# consumes its result. Every explicit smoothing filter alternates the two, so the pair cost one
# extra launch and one ``(n_vertices,)`` float64x3 round trip through global memory per pass;
# applying the row in the consuming thread removes both. Each step is one expression with exactly
# one caller, so it is written here rather than behind a helper name.
#
# The pass kernels whose filters start from and return ``wp.vec3`` positions take either vector
# type on the read and the write (overloads in ``_register_overloads``): a filter's first pass reads
# the ``float32`` input, widened exactly as each entry is read, and its last writes the ``float32``
# answer, narrowed as it is stored -- the arithmetic of a widening copy before the passes and a
# narrowing one after them, without either.


@wp.func
def diffused_value(position: wp.vec3d, lv: wp.vec3d, coeff: wp.float64) -> wp.vec3d:
    # A ``diffuse_vec3_pass`` row's value from its position and ``(L v)_i``.
    return wp.lerp(position, lv, coeff)


@wp.func
def closed_ring_average(position: wp.vec3d, ring_average: wp.vec3d, deg: wp.float64) -> wp.vec3d:
    # The closed 1-ring average ``(v + deg * L.v) / (deg + 1)`` of a vertex of degree ``deg``
    # whose neighbours average ``ring_average``; ``deg = 0`` gives ``v``.
    return (position + deg * ring_average) / (deg + wp.float64(1.0))


@wp.func
def ring_sum(
    offsets: wp.array[wp.int32], columns: wp.array[wp.int32], field: wp.array[Any], i: wp.int32
) -> tuple[wp.vec3d, wp.float64]:
    # The sum of ``field`` over row ``i`` of an operator with no ``values``, and its entry count.
    start = offsets[i]
    if offsets[i + 1] == start:
        return wp.vec3d(0.0, 0.0, 0.0), wp.float64(0.0)
    end = even_row_end(offsets, columns, i)
    return even_row_sum(columns, field, start, end), wp.float64(end - start)


@wp.func
def ring_weight(entries: wp.float64) -> wp.float64:
    # ``1 / entries`` to ``float32``, which a displacement is multiplied by: a ``float64`` division
    # a coordinate was 0.3 of a pass's 1.1 ms on ``lucy``.
    return wp.float64(wp.float32(1.0) / wp.float32(entries))


@wp.func
def neighborhood_averaged_row(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    positions: wp.array[Any],
    i: wp.int32,
) -> wp.vec3d:
    # Row ``i`` of a ``neighborhood_average_pass``, before the store's narrowing.
    if not values:
        x = wp.vec3d(positions[i])
        total, entries = ring_sum(offsets, columns, positions, i)
        return x + (total - entries * x) * ring_weight(entries + wp.float64(1.0))
    lv = operator_row(offsets, columns, values, positions, i)
    deg = wp.float64(offsets[i + 1] - offsets[i])
    return closed_ring_average(wp.vec3d(positions[i]), lv, deg)


@wp.func
def graph_sharpened_value(position: wp.vec3d, gv: wp.vec3d, weight: wp.float64) -> wp.vec3d:
    # A ``graph_sharpen_pass`` row's value from its position and ``(G v)_i``.
    return position - weight * gv


# ``vec3_passes_serial``'s pass kinds: the row of ``diffuse_vec3_pass``,
# ``neighborhood_average_pass`` or ``graph_sharpen_pass``.
PASS_DIFFUSE = 0
PASS_NEIGHBORHOOD_AVERAGE = 1
PASS_GRAPH_SHARPEN = 2


@wp.func
def ring_neighbor(entry: wp.int32) -> wp.int32:
    # The vertex an entry of ``settle_ring_rows`` names, marked (``-vertex - 1``) or not.
    return wp.where(entry < 0, -entry - 1, entry)


@wp.func
def face_weighted_ring_row(
    offsets: wp.array[wp.int32], columns: wp.array[wp.int32], positions: wp.array[Any], i: wp.int32
) -> wp.vec3d:
    # Row ``i`` of ``laplacian.face_weighted_laplacian`` applied to ``positions``, off the corners
    # ``settle_ring_rows`` left: every edge of an interior vertex leaves it once in the row and is
    # on two faces, so its entries weigh two each and the vertex one.
    x = wp.vec3d(positions[i])
    start = offsets[i]
    end = offsets[i + 1]
    if end == start:
        return x
    if columns[start] >= 0:
        total, entries = ring_sum(offsets, columns, positions, i)
        twice = wp.float64(2.0) * entries
        return x + (wp.float64(2.0) * total - twice * x) * ring_weight(twice + wp.float64(1.0))
    # An open vertex: its rim neighbours once each and itself twice, or, its second entry marked
    # too, every face's two neighbours once and itself once.
    own = wp.float64(2.0)
    if columns[start + 1] < 0:
        own = wp.float64(1.0)
    elif end - start > 2:
        end = even_row_end(offsets, columns, i)
    total = wp.vec3d(0.0, 0.0, 0.0)
    for k in range(start, end):
        total += wp.vec3d(positions[ring_neighbor(columns[k])])
    entries = wp.float64(end - start)
    return x + (total - entries * x) * ring_weight(entries + own)


@wp.func
def vec3_pass_row(
    kind: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    positions: wp.array[Any],
    coeff: wp.float64,
    i: wp.int32,
) -> wp.vec3d:
    # Row ``i`` of the pass ``kind`` names, before the store's narrowing.
    if kind == PASS_NEIGHBORHOOD_AVERAGE:
        return neighborhood_averaged_row(offsets, columns, values, positions, i)
    if kind == PASS_GRAPH_SHARPEN and not values:
        total, entries = ring_sum(offsets, columns, positions, i)
        x = wp.vec3d(positions[i])
        return graph_sharpened_value(x, total - entries * x, coeff)
    lv = operator_row(offsets, columns, values, positions, i)
    if kind == PASS_GRAPH_SHARPEN:
        return graph_sharpened_value(wp.vec3d(positions[i]), lv, coeff)
    return diffused_value(wp.vec3d(positions[i]), lv, coeff)


@wp.func
def vec3_pass_value(
    kind: wp.int32, position: wp.vec3d, lv: wp.vec3d, degree: wp.float64, coeff: wp.float64
) -> wp.vec3d:
    # ``vec3_pass_row``'s value from the row's position, its operator sum and its length: the
    # form a long row's block sum is finished in.
    if kind == PASS_NEIGHBORHOOD_AVERAGE:
        return closed_ring_average(position, lv, degree)
    if kind == PASS_GRAPH_SHARPEN:
        return graph_sharpened_value(position, lv, coeff)
    return diffused_value(position, lv, coeff)


# A thread-a-row pass kernel takes a long row (``array.csr_row_long``, a fan's hub) as a warp: one
# ballot names the warp's long rows (``reduce.warp_long_rows``), each lane whose row is short writes
# it as before, and the warp walks each long row in turn (``warp_long_operator_row``, through
# ``laplacian.operator_row_warp``), its lowest lane finishing it. Every short row is its thread's,
# to the bit; on the CPU device the ballot is empty and every row is. 2026-11-09: ``fan_hub``'s hub
# held an explicit pass at 7.0 ms in one thread, a warp 0.85 ms (both hubs). A block per long row
# instead (tiled at 256 rows, a block barrier deciding) reached 0.15 ms but cost every ordinary pass
# its barrier: 1.25x device time (``sphere_small`` 5.6 -> 7.1 us, ``bunny`` 7.3 -> 8.9 us),
# 1.07-1.15x the call; the ballot costs them nothing measurable.


@wp.func
def warp_long_operator_row(
    lanes: wp.int32,
    long_rows: wp.int32,
    i: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    field: wp.array[Any],
) -> tuple[wp.int32, wp.vec3d]:
    # The lowest long row of ``long_rows`` and its operator sum over ``field``, by every lane of
    # ``lanes``; only ``warp_lane_leads(lanes)`` holds the sum.
    row = warp_lowest_row(lanes, long_rows, i)
    return row, operator_row_warp(columns, values, field, offsets[row], offsets[row + 1], lanes)


# A ``rescale`` of ``vec3_pass_rows`` that moves nothing.
NO_RESCALE = wp.vec4d(0.0, 0.0, 0.0, 0.0)


@wp.func
def vec3_pass_rows(
    kind: wp.int32,
    i: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    positions: wp.array[Any],
    coeff: wp.float64,
    rescale: wp.vec4d,
    out_next: wp.array[Any],
):
    # Row ``i`` of the pass ``kind`` names, the body of ``diffuse_vec3_pass``,
    # ``neighborhood_average_pass`` and ``graph_sharpen_pass``, long rows by the warp, each then
    # moved by ``rescale`` (``rescaled_to_volume``; ``NO_RESCALE`` for none).
    lanes = warp_active_lanes()
    long_rows = warp_long_rows(offsets, i, lanes)
    if long_rows == 0 or not csr_row_long(offsets, i):
        out_next[i] = out_next.dtype(
            rescaled_to_volume(
                rescale, vec3_pass_row(kind, offsets, columns, values, positions, coeff, i)
            )
        )
    while long_rows != 0:
        row, lv = warp_long_operator_row(lanes, long_rows, i, offsets, columns, values, positions)
        if warp_lane_leads(lanes) != 0:
            degree = wp.float64(offsets[row + 1] - offsets[row])
            value = vec3_pass_value(kind, wp.vec3d(positions[row]), lv, degree, coeff)
            out_next[row] = out_next.dtype(rescaled_to_volume(rescale, value))
        long_rows = long_rows & (long_rows - 1)


# The ``_serial`` kernels below run every pass of a ping-pong loop in one launch of one thread, in
# the host loop's rotation: pass 0 reads the input, pass ``k`` writes ``buffer_{k % 2}`` and pass
# ``k + 1`` reads it. Each pass picks its two arrays once, so its rows run one call.


@wp.func
def rotation_buffer(
    buffer_0: wp.array[Any], buffer_1: wp.array[Any], index: wp.int32
) -> wp.array[Any]:
    # ``buffer_{index % 2}``: the buffer pass ``index`` writes and pass ``index + 1`` reads.
    if index % 2 == 0:
        return buffer_0
    return buffer_1


@wp.func
def rotation_input(
    first: wp.array[Any], buffer_0: wp.array[Any], buffer_1: wp.array[Any], index: wp.int32
) -> wp.array[Any]:
    # The array pass ``index`` reads: ``first`` at pass 0, then the buffer pass ``index - 1`` wrote.
    # A kernel whose input is not the buffers' dtype keeps its pass-0 branch and reads
    # ``rotation_buffer(..., index - 1)`` after it.
    if index == 0:
        return first
    return rotation_buffer(buffer_0, buffer_1, index - 1)


@wp.kernel
def vec3_passes_serial(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    vertices: wp.array[wp.vec3],
    kind: wp.int32,
    coeff_even: wp.float64,
    coeff_odd: wp.float64,
    passes: wp.int32,
    out_scratch_0: wp.array[wp.vec3d],
    out_scratch_1: wp.array[wp.vec3d],
    out_x: wp.array[wp.vec3],
) -> None:
    # Every pass of ``smoothing._vec3_passes`` in one launch of one thread, the CPU device's form
    # (its threads run one after another anyway), for ``passes >= 2`` passes of one kind through
    # one operator, pass ``k`` stepping by ``coeff_even`` or ``coeff_odd`` by its parity. The
    # rotation is that helper's: pass 0 reads ``vertices``, pass ``k`` writes
    # ``out_scratch_{k % 2}`` and the next reads it, and the last writes ``out_x``, narrowed as the
    # pass kernels store it. Each row is the pass kernel's own, so the result is the launches' to
    # the bit. ``out_scratch_1`` may alias ``out_scratch_0`` at two passes, where it is unused.
    n = vertices.shape[0]
    for index in range(passes):
        coeff = wp.where(index % 2 == 0, coeff_even, coeff_odd)
        source = rotation_buffer(out_scratch_0, out_scratch_1, index - 1)
        target = rotation_buffer(out_scratch_0, out_scratch_1, index)
        for i in range(n):
            value = wp.vec3d()
            if index == 0:
                value = vec3_pass_row(kind, offsets, columns, values, vertices, coeff, i)
            else:
                value = vec3_pass_row(kind, offsets, columns, values, source, coeff, i)
            if index == passes - 1:
                out_x[i] = wp.vec3(value)
            else:
                target[i] = value


@wp.kernel
def scatter_next_vertices(
    faces: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
    out_next: wp.array[wp.int32],
    out_previous: wp.array[wp.int32],
) -> None:
    # The vertex after each corner in its face, listed by the corner's own in arrival order: the
    # rows of the uniform directed operator (``smoothing._averaging_rows``); and the vertex before
    # it, where asked for.
    corner = wp.int32(wp.tid())
    e = corner % 3
    slot = claim_row_slot(out_offsets, faces[corner])
    out_next[slot] = faces[corner + wp.where(e == 2, -2, 1)]
    if out_previous:
        out_previous[slot] = faces[corner + wp.where(e == 0, 2, -1)]


@wp.func
def ring_vertex_hash(vertex: wp.int32) -> wp.int64:
    return wp.int64(splitmix64_finalize(wp.uint64(vertex) + wp.uint64(1)))


@wp.kernel
def count_ring_corners(
    faces: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    out_twist: wp.array[wp.int64],
    out_refused: wp.array[wp.int32],
) -> None:
    # Each vertex's corners, and the hashes of the vertices after them less those before: zero, but
    # for one chance in 2**64, exactly where every edge at the vertex leaves it as often one way
    # round as the other, so that the vertices after its corners are its whole ring. A face that
    # repeats a vertex refuses the mesh (``smoothing._ring_rows``).
    corner = wp.int32(wp.tid())
    e = corner % 3
    v = faces[corner]
    after = faces[corner + wp.where(e == 2, -2, 1)]
    before = faces[corner + wp.where(e == 0, 2, -1)]
    peer_counted_add(out_counts, v)
    wp.atomic_add(out_twist, v, ring_vertex_hash(after) - ring_vertex_hash(before))
    if v == after:
        out_refused[0] = 1


# The corners a vertex may have for ``settle_ring_rows`` to compare its entries pair by pair.
RING_ROW_CORNERS = wp.int32(128)


@wp.kernel
def size_ring_rows(
    twist: wp.array[wp.int64], counts: wp.array[wp.int32], out_refused: wp.array[wp.int32]
) -> None:
    # A slot a corner, two at an open vertex, whose ring takes the vertex before each corner too.
    v = wp.int32(wp.tid())
    if counts[v] > RING_ROW_CORNERS:
        out_refused[0] = 1
    if twist[v] != wp.int64(0):
        counts[v] = 2 * counts[v]


@wp.kernel
def scatter_ring_corners(
    faces: wp.array[wp.int32],
    twist: wp.array[wp.int64],
    out_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
) -> None:
    # ``scatter_next_vertices`` into ``size_ring_rows``' rows: an open vertex takes both sides.
    corner = wp.int32(wp.tid())
    e = corner % 3
    v = faces[corner]
    out_columns[claim_row_slot(out_offsets, v)] = faces[corner + wp.where(e == 2, -2, 1)]
    if twist[v] != wp.int64(0):
        out_columns[claim_row_slot(out_offsets, v)] = faces[corner + wp.where(e == 0, 2, -1)]


@wp.kernel
def settle_ring_rows(
    offsets: wp.array[wp.int32],
    twist: wp.array[wp.int64],
    face_weighted: wp.int32,
    columns: wp.array[wp.int32],
) -> None:
    # Bring ``scatter_ring_corners``' rows to the entries a pass sums. Each neighbour once: the
    # repeats are closed up, and a row left short says its count in its last slot
    # (``laplacian.even_row_end``). For ``face_weighted_ring_row`` an interior row stays as it is
    # and an open one keeps its rim neighbours, those on one face, the first marked
    # (``ring_neighbor``); one with none, whose faces only disagree in orientation, keeps every
    # entry, the first two marked. ``kept <= k`` throughout, so a row is rewritten in place.
    v = wp.int32(wp.tid())
    start = offsets[v]
    end = offsets[v + 1]
    kept = wp.int32(start)
    if face_weighted == 0:
        for k in range(start, end):
            entry = columns[k]
            fresh = wp.int32(1)
            for j in range(start, kept):
                if columns[j] == entry:
                    fresh = 0
                    break
            if fresh != 0:
                if kept != k:
                    columns[kept] = entry
                kept += 1
    elif twist[v] == wp.int64(0):
        return
    else:
        for k in range(start, end):
            vertex = ring_neighbor(columns[k])
            uses = wp.int32(0)
            for j in range(start, end):
                if ring_neighbor(columns[j]) == vertex:
                    uses += 1
            if uses == 1:
                columns[k] = -vertex - 1
        for k in range(start, end):
            entry = columns[k]
            if entry < 0:
                columns[k] = ring_neighbor(entry)
                columns[kept] = wp.where(kept == start, entry, ring_neighbor(entry))
                kept += 1
        if kept == start:
            columns[start] = -columns[start] - 1
            columns[start + 1] = -columns[start + 1] - 1
            return
    if kept < end:
        columns[end - 1] = start - kept - 1


@wp.kernel
def diffuse_vec3_pass(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    positions: wp.array[Any],
    coeff: wp.float64,
    out_next: wp.array[Any],
) -> None:
    # Explicit diffusion step v' = v + coeff * (L.v - v); coeff = +lambda (shrink) or -nu
    # (inflate). ``wp.lerp`` extrapolates for coeff outside [0, 1], which the inflating step of
    # ``filter_taubin`` relies on. The row is ``vec3_pass_rows``'.
    i = wp.int32(wp.tid())
    vec3_pass_rows(
        PASS_DIFFUSE, i, offsets, columns, values, positions, coeff, NO_RESCALE, out_next
    )


@wp.kernel
def diffuse_rescaled_pass(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    positions: wp.array[wp.vec3d],
    coeff: wp.float64,
    state: wp.array[wp.float64],
    out_next: wp.array[wp.vec3d],
) -> None:
    # ``diffuse_vec3_pass`` of ``positions`` rescaled by ``state`` (``rescale_to_volume``), in one
    # pass over the vertices: where the operator's rows sum to one, a rescale about a fixed point
    # and the pass give the same positions in either order, so it is applied to what is written.
    i = wp.int32(wp.tid())
    vec3_pass_rows(
        PASS_DIFFUSE, i, offsets, columns, values, positions, coeff, rescale_state(state), out_next
    )


@wp.kernel
def umbrella_diffuse_pass(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    run_start: wp.array[wp.int32],
    keys: wp.array[wp.uint64],
    count: wp.int32,
    positions: wp.array[Any],
    equal_weight: wp.int32,
    symmetric: wp.int32,
    weights: wp.array[wp.float32],
    coeff: wp.float64,
    out_next: wp.array[Any],
) -> None:
    # ``diffuse_vec3_pass`` through the umbrella operator ``kernels/laplacian.laplacian_rows``
    # would assemble from ``positions`` over the same pattern, its row formed where it is applied:
    # ``filter_taubin(recompute=True)``, one launch a pass where assembling the operator first took
    # a narrowing copy, the row launch and the pass. The row's weights read the positions narrowed
    # to ``float32``, as the assembly read its ``float32`` copy, and each entry is formed twice --
    # once for the row's sum, once to apply it -- in the same order, so every entry and the step
    # are the assembled operator's to the bit.
    #
    # Declined (2026-11-11): both walks four entries a step on CUDA (``array.row_chunk_entries``,
    # the step's gathers issued before its masked entries), as ``laplacian.operator_row`` takes
    # past L2. Calls new/old: dragon 1.00x, bunny 0.97-0.98x, ``sphere_small`` / ``sphere_med``
    # par; each entry's length and division, not its gather, bound the walk.
    #
    # ``weights``, when not empty, scales vertex ``i``'s step by its clamped ``region_step_weight``
    # (``smoothing.filter_taubin``'s step weights): a localized pass, a weight-0 vertex left exactly
    # in place.
    i = wp.int32(wp.tid())
    start = offsets[i]
    end = offsets[i + 1]
    center = wp.vec3d(positions[i])
    step = coeff
    if weights.shape[0] > 0:
        step = coeff * wp.float64(weights[i])
    lv = center
    if end > start:
        here = wp.vec3(positions[i])
        total = wp.float32(0.0)
        for k in range(start, end):
            c = columns[k]
            w = point_edge_weight(here, wp.vec3(positions[c]), equal_weight)
            total += umbrella_entry(w, i, c, k, run_start, keys, count, symmetric)
        lv = wp.vec3d(0.0, 0.0, 0.0)
        for k in range(start, end):
            c = columns[k]
            w = point_edge_weight(here, wp.vec3(positions[c]), equal_weight)
            value = umbrella_entry(w, i, c, k, run_start, keys, count, symmetric)
            if total > wp.float32(0.0):
                value = value / total
            lv += wp.float64(value) * wp.vec3d(positions[c])
    out_next[i] = out_next.dtype(wp.lerp(center, lv, step))


@wp.kernel
def neighborhood_average_pass(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    positions: wp.array[Any],
    out_next: wp.array[Any],
) -> None:
    # Closed 1-ring average: new_v = (v + deg * L.v) / (deg + 1), where L is the neighbors-only
    # averaging operator and deg is the CSR row length (the vertex degree). deg = 0 -> new_v = v.
    # The row is ``vec3_pass_rows``'.
    i = wp.int32(wp.tid())
    vec3_pass_rows(
        PASS_NEIGHBORHOOD_AVERAGE, i, offsets, columns, values, positions, wp.float64(0.0),
        NO_RESCALE, out_next,
    )  # fmt: skip


# Localized smoothing (a filter's ``mask`` or ``weights``): each vertex ``i`` takes the share
# ``w_i`` of its step, through the operator ``diag(s) L + diag(1 - s)``
# (``smoothing._region_operator``), with ``s_i = w_i`` -- so an explicit pass ``v + c (L_w v - v)``
# is ``v + c w_i (L v - v)``, a weight-0 row is the identity's and its vertex stays exactly where it
# is, on every path a filter takes through its operator (explicit, implicit, the CPU's serial
# passes). The closed-ring average ``(v + d L v) / (d + 1)`` of a degree-``d`` row is the same blend
# at ``s_i = w_i d / (d + 1)`` with the step ``c = 1``. An empty row (an unreferenced vertex) keeps
# ``s_i = 0``: it stays put, as the unweighted passes leave it. The rows keep their order and the
# diagonal is inserted before the first larger column (added to an existing one), so a sorted row
# stays sorted.


@wp.func
def region_step_weight(value: Any) -> wp.float32:
    # A localized smoothing's per-vertex weight: a ``mask`` entry as 0 or 1, a ``weights`` entry
    # clamped to [0, 1].
    return wp.clamp(wp.float32(value), wp.float32(0.0), wp.float32(1.0))


@wp.func
def row_diagonal_count(
    columns: wp.array[wp.int32], start: wp.int32, end: wp.int32, i: wp.int32
) -> wp.int32:
    # 1 when the row ``columns[start:end]`` of row ``i`` stores its diagonal, else 0.
    found = wp.int32(0)
    for k in range(start, end):
        if columns[k] == i:
            found = wp.int32(1)
    return found


@wp.kernel
def region_operator_counts(
    offsets: wp.array[wp.int32], columns: wp.array[wp.int32], out_counts: wp.array[wp.int32]
) -> None:
    # Row ``i``'s entry count in the localized operator: its own, plus a diagonal it lacks.
    i = wp.int32(wp.tid())
    start = offsets[i]
    end = offsets[i + 1]
    out_counts[i] = end - start + wp.int32(1) - row_diagonal_count(columns, start, end, i)


@wp.kernel
def region_operator_rows(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    mask: wp.array[wp.bool],
    weights: wp.array[wp.float32],
    closed_ring: wp.int32,
    region_offsets: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.float32],
) -> None:
    # Row ``i`` of ``diag(s) L + diag(1 - s)`` (see above), written from ``region_offsets[i]``.
    # The region is ``mask`` or ``weights``, the other empty (a warp-uniform branch), each entry
    # read through ``region_step_weight`` here rather than converted by a ``wp.map`` first.
    i = wp.int32(wp.tid())
    start = offsets[i]
    end = offsets[i + 1]
    degree = end - start
    share = wp.float32(0.0)
    if mask.shape[0] > 0:
        share = region_step_weight(mask[i])
    else:
        share = region_step_weight(weights[i])
    if closed_ring != 0:
        share = share * wp.float32(degree) / (wp.float32(degree) + wp.float32(1.0))
    share = wp.where(degree > 0, share, wp.float32(0.0))
    rest = wp.float32(1.0) - share
    slot = region_offsets[i]
    pending = wp.int32(1) - row_diagonal_count(columns, start, end, i)
    held = wp.int32(0)
    for k in range(start, end):
        c = columns[k]
        if pending != 0 and c > i:
            out_columns[slot] = i
            out_values[slot] = rest
            slot += 1
            pending = wp.int32(0)
        value = share
        if values:
            value = value * values[k]
        else:
            value = value * (wp.float32(1.0) / wp.float32(degree))
        if c == i and held == 0:
            # Once, however many self-edges the row lists.
            value = value + rest
            held = wp.int32(1)
        out_columns[slot] = c
        out_values[slot] = value
        slot += 1
    if pending != 0:
        out_columns[slot] = i
        out_values[slot] = rest


@wp.kernel
def mark_spikes(
    angle_sums: wp.array[wp.float32],
    min_defect: wp.float32,
    slot: wp.int32,
    out_spikes: wp.array[wp.bool],
    out_count: wp.array[wp.int32],
) -> None:
    # A spike is a vertex whose angle *defect* ``2 pi - angle_sum`` exceeds ``min_defect``
    # (``curvature.vertex_defects``' quantity, ``array.greater``'s test), counted into the zeroed
    # ``out_count[slot]`` (a slot per pass, so no pass clears one). In place: the sum is re-zeroed
    # once read, so the next pass's scatter needs no fill.
    v = wp.int32(wp.tid())
    spike = greater(angle_defect(angle_sums[v]), min_defect)
    angle_sums[v] = wp.float32(0.0)
    out_spikes[v] = spike
    if spike:
        append_slot(out_count, slot)


@wp.kernel
def flatten_spikes_pass(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    spikes: wp.array[wp.bool],
    positions: wp.array[wp.vec3],
    out_next: wp.array[wp.vec3],
) -> None:
    # ``neighborhood_average_pass`` on the spikes alone, from ``float32`` positions widened as they
    # are read and narrowed as the average is written -- the same arithmetic as one
    # ``filter_neighborhood_average`` pass followed by a masked select, without the two
    # whole-mesh conversions. Every other vertex is copied.
    i = wp.int32(wp.tid())
    if not spikes[i]:
        out_next[i] = positions[i]
        return
    out_next[i] = to_vec3(neighborhood_averaged_row(offsets, columns, values, positions, i))


@wp.kernel
def spike_neighbor_keys(
    faces: wp.array[wp.int32],
    spikes: wp.array[wp.bool],
    base: wp.uint64,
    slot: wp.int32,
    out_count: wp.array[wp.int32],
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # The spike rows of ``laplacian.laplacian(symmetric=True)``'s pattern, as
    # ``row * base + column`` keys: each corner on a spike contributes its face's other two
    # corners, a degenerate face's repeated vertex its self-edge. Appended through the zeroed
    # ``out_count[slot]`` cursor into a radix sort's double-width buffers (identity payload) while
    # they have room; past it only the count grows, and the caller re-runs at the size it read.
    f = wp.int32(wp.tid())
    capacity = out_order.shape[0] // 2
    for k in range(3):
        v = faces[3 * f + k]
        if spikes[v]:
            at = wp.atomic_add(out_count, slot, 2)
            if at + 2 <= capacity:
                row = wp.uint64(v) * base
                out_keys[at] = row + wp.uint64(faces[3 * f + (k + 1) % 3])
                out_keys[at + 1] = row + wp.uint64(faces[3 * f + (k + 2) % 3])
                out_order[at] = at
                out_order[at + 1] = at + 1


@wp.func
def spike_row_entry(key: wp.uint64, row: wp.uint64, base: wp.uint64) -> tuple[wp.int32, wp.float32]:
    # A spike row's column and its weight before normalization: ``laplacian_rows``' symmetric rule,
    # ``1`` per unique edge and ``2`` for a degenerate face's self-edge.
    column = key - row * base
    weight = wp.where(column == row, wp.float32(2.0), wp.float32(1.0))
    return wp.int32(column), weight


@wp.kernel
def average_spike_rows(
    sorted_keys: wp.array[wp.uint64],
    base: wp.uint64,
    positions: wp.array[wp.vec3],
    out_rows: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3],
) -> None:
    # ``flatten_spikes_pass`` on the rows ``spike_neighbor_keys`` collected, from their sorted keys
    # instead of an assembled operator: the first position of each row walks its run twice, once
    # for the unique columns' count and weight total (in column order, as ``laplacian_rows``
    # normalizes) and once for the normalized average (``operator_row``'s arithmetic), so the result
    # is the full operator's bit for bit. It is written beside its row at that position, for
    # ``apply_spike_rows`` to scatter once every row has read the old positions.
    i = wp.int32(wp.tid())
    n = sorted_keys.shape[0]
    key = sorted_keys[i]
    row = key // base
    out_rows[i] = -1
    if i > 0 and sorted_keys[i - 1] // base == row:
        return
    total = wp.float32(0.0)
    degree = wp.int32(0)
    end = i
    previous = key + wp.uint64(1)
    while end < n and sorted_keys[end] // base == row:
        if sorted_keys[end] != previous:
            _column, weight = spike_row_entry(sorted_keys[end], row, base)
            total += weight
            degree += 1
            previous = sorted_keys[end]
        end += 1
    acc = wp.vec3d(0.0, 0.0, 0.0)
    previous = key + wp.uint64(1)
    for j in range(i, end):
        if sorted_keys[j] != previous:
            column, weight = spike_row_entry(sorted_keys[j], row, base)
            acc += wp.float64(weight / total) * to_vec3d(positions[column])
            previous = sorted_keys[j]
    v = wp.int32(row)
    out_rows[i] = v
    out_positions[i] = to_vec3(closed_ring_average(to_vec3d(positions[v]), acc, wp.float64(degree)))


@wp.kernel
def apply_spike_rows(
    rows: wp.array[wp.int32], averaged: wp.array[wp.vec3], out_positions: wp.array[wp.vec3]
) -> None:
    # In place: ``average_spike_rows``' results written back over the positions they read.
    i = wp.int32(wp.tid())
    v = rows[i]
    if v >= 0:
        out_positions[v] = averaged[i]


@wp.func
def humphrey_residual_store(
    lv_out: wp.array[wp.vec3d],
    b_out: wp.array[wp.vec3d],
    i: wp.int32,
    lv: wp.vec3d,
    positions: wp.array[Any],
    original: wp.array[wp.vec3],
    alpha: wp.float64,
):
    # A ``humphrey_residual_pass`` row's ``L.v`` and ``b`` from its operator sum ``lv``.
    lv_out[i] = lv
    b_out[i] = lv - wp.lerp(wp.vec3d(positions[i]), to_vec3d(original[i]), alpha)


@wp.func
def humphrey_residual_row(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    positions: wp.array[Any],
    original: wp.array[wp.vec3],
    alpha: wp.float64,
    lv_out: wp.array[wp.vec3d],
    b_out: wp.array[wp.vec3d],
    i: wp.int32,
) -> None:
    # Row ``i`` of a ``humphrey_residual_pass``: writes its ``L.v`` and ``b``.
    humphrey_residual_store(
        lv_out, b_out, i, operator_row(offsets, columns, values, positions, i), positions, original,
        alpha,
    )  # fmt: skip


@wp.kernel
def humphrey_residual_pass(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    positions: wp.array[Any],
    original: wp.array[wp.vec3],
    alpha: wp.float64,
    out_lv: wp.array[wp.vec3d],
    out_b: wp.array[wp.vec3d],
) -> None:
    # b = L.v - (alpha * original + (1 - alpha) * q), the Humphrey correction term. ``out_lv`` is
    # still written because the update pass below reads it; only ``L.b`` disappears. ``original``
    # is the ``float32`` input, widened as it is read. A long row is the warp's
    # (``warp_long_operator_row``).
    i = wp.int32(wp.tid())
    lanes = warp_active_lanes()
    long_rows = warp_long_rows(offsets, i, lanes)
    if long_rows == 0 or not csr_row_long(offsets, i):
        humphrey_residual_row(
            offsets, columns, values, positions, original, alpha, out_lv, out_b, i
        )
    while long_rows != 0:
        row, lv = warp_long_operator_row(lanes, long_rows, i, offsets, columns, values, positions)
        if warp_lane_leads(lanes) != 0:
            humphrey_residual_store(out_lv, out_b, row, lv, positions, original, alpha)
        long_rows = long_rows & (long_rows - 1)


@wp.func
def humphrey_update_value(
    lv: wp.vec3d, b: wp.vec3d, lb: wp.vec3d, beta: wp.float64, neighbour_sign: wp.float64
) -> wp.vec3d:
    # A ``humphrey_update_pass`` row's value from its ``L.v``, ``b`` and operator sum ``lb``.
    return lv - wp.lerp(neighbour_sign * lb, b, beta)


@wp.func
def humphrey_update_row(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    lv: wp.array[wp.vec3d],
    b: wp.array[wp.vec3d],
    beta: wp.float64,
    neighbour_sign: wp.float64,
    i: wp.int32,
) -> wp.vec3d:
    # Row ``i`` of a ``humphrey_update_pass``, before the store's narrowing.
    lb = operator_row(offsets, columns, values, b, i)
    return humphrey_update_value(lv[i], b[i], lb, beta, neighbour_sign)


@wp.kernel
def humphrey_update_pass(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    lv: wp.array[wp.vec3d],
    b: wp.array[wp.vec3d],
    beta: wp.float64,
    neighbour_sign: wp.float64,
    out_next: wp.array[Any],
) -> None:
    # v' = L.v - (beta * b + (1 - beta) * s * L.b), with L.b formed here rather than in a buffer.
    # ``s`` is ``1`` for Vollmer et al.'s update and ``-1`` for MeshLab's, which adds the
    # neighbours' mean push where the paper subtracts it; ``1 * L.b`` is exact, so the paper's
    # update keeps its bits. A long row is the warp's (``warp_long_operator_row``).
    i = wp.int32(wp.tid())
    lanes = warp_active_lanes()
    long_rows = warp_long_rows(offsets, i, lanes)
    if long_rows == 0 or not csr_row_long(offsets, i):
        out_next[i] = out_next.dtype(
            humphrey_update_row(offsets, columns, values, lv, b, beta, neighbour_sign, i)
        )
    while long_rows != 0:
        row, lb = warp_long_operator_row(lanes, long_rows, i, offsets, columns, values, b)
        if warp_lane_leads(lanes) != 0:
            value = humphrey_update_value(lv[row], b[row], lb, beta, neighbour_sign)
            out_next[row] = out_next.dtype(value)
        long_rows = long_rows & (long_rows - 1)


@wp.kernel
def humphrey_passes_serial(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    original: wp.array[wp.vec3],
    alpha: wp.float64,
    beta: wp.float64,
    neighbour_sign: wp.float64,
    passes: wp.int32,
    out_lv: wp.array[wp.vec3d],
    out_b: wp.array[wp.vec3d],
    out_scratch_0: wp.array[wp.vec3d],
    out_scratch_1: wp.array[wp.vec3d],
    out_x: wp.array[wp.vec3],
) -> None:
    # Every ``filter_humphrey`` pass in one launch of one thread, the CPU device's form: each
    # pass's residual rows, then its update rows, in the rotation of ``vec3_passes_serial``
    # (``original`` is also the first pass's positions). Each row is the pass kernels' own, so the
    # result is the launches' to the bit; ``out_scratch_1`` may alias ``out_scratch_0`` at two
    # passes, where it is unused.
    n = original.shape[0]
    for index in range(passes):
        source = rotation_buffer(out_scratch_0, out_scratch_1, index - 1)
        target = rotation_buffer(out_scratch_0, out_scratch_1, index)
        for i in range(n):
            if index == 0:
                humphrey_residual_row(
                    offsets, columns, values, original, original, alpha, out_lv, out_b, i
                )
            else:
                humphrey_residual_row(
                    offsets, columns, values, source, original, alpha, out_lv, out_b, i
                )
        for i in range(n):
            value = humphrey_update_row(
                offsets, columns, values, out_lv, out_b, beta, neighbour_sign, i
            )
            if index == passes - 1:
                out_x[i] = wp.vec3(value)
            else:
                target[i] = value


@wp.func
def mut_dif_adil(normal: wp.vec3, position: wp.vec3d, lv: wp.vec3d) -> wp.float64:
    # adil = 1 / max(1e-12, |N . (V - L.V)|), the reciprocal normal-residual magnitude per vertex.
    # One spelling for the pass that sums it and the step that recomputes it from the same three
    # values, so the step's coefficient is bit-identical to the one the mean was taken over.
    residual = wp.abs(wp.dot(to_vec3d(normal), position - lv))
    return wp.float64(1.0) / wp.max(wp.float64(1e-12), residual)


MUT_DIF_ROWS_PER_BLOCK = 256

# ``float32``'s unit roundoff relative to a coordinate: the rounding a ``float32`` input carries.
FLOAT32_ROUNDING = wp.float64(1.1920929e-07)


@wp.func
def mut_dif_adil_row(
    i: wp.int32,
    lv: wp.vec3d,
    positions: wp.array[Any],
    normals: wp.array[wp.vec3],
    out_lv: wp.array[wp.vec3d],
) -> wp.vec2d:
    # Row ``i`` of a ``mut_dif_adil_pass`` from its operator sum: stores ``lv`` and returns the
    # row's ``(mut_dif_adil, rounding sensitivity)`` for the block's sums.
    out_lv[i] = lv
    position = wp.vec3d(positions[i])
    adil = mut_dif_adil(normals[i], position, lv)
    # The row's term of the mean coefficient's rounding sensitivity: ``adil`` is ``1/r`` with ``r``
    # the normal residual, so an input rounding ``delta`` of the position moves it by
    # ``adil^2 delta``. Summed over vertices and divided by the sum of ``adil`` it is the relative
    # uncertainty of the mean every step divides by, which a residual near zero (a saddle, an
    # inflection) makes large.
    delta = FLOAT32_ROUNDING * wp.max(
        wp.abs(position[0]), wp.max(wp.abs(position[1]), wp.abs(position[2]))
    )
    return wp.vec2d(adil, adil * adil * delta)


@wp.kernel
def mut_dif_adil_pass(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    positions: wp.array[Any],
    normals: wp.array[wp.vec3],
    stride: wp.int32,
    out_lv: wp.array[wp.vec3d],
    out_adil_sum: wp.array[wp.float64],
) -> None:
    # ``out_adil_sum`` holds a ``(coefficients, rounding sensitivity)`` row per block
    # (``mut_dif_adil_row``), which the last block adds in a fixed order into slots 0 and 1
    # (``store_block_sum``), so the mean every step divides by repeats bit for bit on CUDA.
    # Applies the operator row and folds each vertex's ``mut_dif_adil`` straight into the mean's
    # sum: ``MUT_DIF_ROWS_PER_BLOCK`` rows per block, lane-strided by ``wp.block_dim()`` (so the
    # CPU device's single lane covers the block's rows), one ``float64`` row per block. The
    # coefficient is not stored: ``mut_dif_step_scaled`` recomputes it at its own vertex from the
    # ``out_lv`` row written here, which costs it a normal load against an ``(n,)`` buffer's write
    # and read and the separate reduction launch. A narrower fold than the reduce module's because
    # the kernel also writes per row. ``positions`` is ``wp.vec3d`` or, on the first pass of a
    # filter with no volume constraint, the ``float32`` input widened as it is read.
    chunk, lane = wp.tid()
    offset, remaining = block_chunk(positions.shape[0], chunk, MUT_DIF_ROWS_PER_BLOCK)
    if remaining <= 0:
        return
    total = wp.float64(0.0)
    rounding = wp.float64(0.0)
    for r in range(lane, remaining, wp.block_dim()):
        i = offset + r
        # A long row is the warp's (``warp_long_operator_row``), its sum added by the lowest lane.
        lanes = warp_active_lanes()
        long_rows = warp_long_rows(offsets, i, lanes)
        if long_rows == 0 or not csr_row_long(offsets, i):
            lv = operator_row(offsets, columns, values, positions, i)
            sums = mut_dif_adil_row(i, lv, positions, normals, out_lv)
            total = total + sums[0]
            rounding = rounding + sums[1]
        while long_rows != 0:
            row, lv = warp_long_operator_row(
                lanes, long_rows, i, offsets, columns, values, positions
            )
            if warp_lane_leads(lanes) != 0:
                sums = mut_dif_adil_row(row, lv, positions, normals, out_lv)
                total = total + sums[0]
                rounding = rounding + sums[1]
            long_rows = long_rows & (long_rows - 1)
    store_block_sum(chunk, lane, wp.vec2d(total, rounding), out_adil_sum, 0, stride)


@wp.func
def add_scaled_normal(v_prev: wp.vec3d, normal: wp.vec3, scale: wp.float64) -> wp.vec3d:
    # v' = v + scale * N; reused for the eps finite-difference probe and the volume correction.
    return v_prev + scale * to_vec3d(normal)


@wp.func
def mut_dif_probe_step(area_max: wp.array[wp.float32]) -> wp.float64:
    # The volume constraint's finite-difference step ``eps = 0.01 * sqrt(max face area)``, formed
    # from the device-resident maximum so that the wrapper reads nothing back to set it. Shared by
    # the probe ``mut_dif_step_scaled`` writes and the slope ``mut_dif_volume_correct`` calibrates.
    return wp.float64(0.01) * wp.sqrt(wp.float64(area_max[0]))


@wp.kernel
def mut_dif_step_scaled(
    positions: wp.array[Any],
    lv: wp.array[wp.vec3d],
    adil_sum: wp.array[wp.float64],
    inv_n: wp.float64,
    lamb: wp.float64,
    normals: wp.array[wp.vec3],
    area_max: wp.array[wp.float32],
    out_next: wp.array[Any],
    out_probe: wp.array[wp.vec3d],
    out_sensitivity: wp.array[wp.float64],
) -> None:
    # The step ``v' = v + lamber * (L.v - v)``, ``lamber`` formed below, with the mean coefficient
    # ``mean_adil`` read from a device scalar (adil_sum[0] * inv_n),
    # so the smoothing loop never synchronises with the host. A real kernel rather than wp.map:
    # the length-1 ``adil_sum`` is a uniform argument, which wp.map cannot broadcast.
    #
    # A non-empty ``out_probe`` (the volume constraint's first pass) also receives the stepped
    # vertex offset by ``mut_dif_probe_step`` along its normal: the finite-difference probe
    # ``mut_dif_volume_correct`` calibrates its slope against, formed from the value this thread
    # has just computed rather than read back by a map of its own.
    #
    # Either vector type on the read and the write (``_register_overloads``), as the explicit
    # passes below take them: with no volume constraint the first pass reads the ``float32`` input
    # widened and the last writes the ``float32`` answer narrowed, as ``array.astype`` would.
    i = wp.int32(wp.tid())
    mean_adil = adil_sum[0] * inv_n
    if i == wp.int32(0):
        # The largest relative rounding uncertainty of the mean over the passes, for the warning.
        wp.atomic_max(out_sensitivity, 0, adil_sum[1] / adil_sum[0])
    position = wp.vec3d(positions[i])
    row = lv[i]
    adil = mut_dif_adil(normals[i], position, row)
    # Not ``wp.clamp``: the two differ once ``0.2 * lamb > 1``, and this nesting order is the one
    # trimesh's ``filter_mut_dif_laplacian`` uses (``np.maximum(..., np.minimum(...))``).
    lamber = wp.max(wp.float64(0.2) * lamb, wp.min(wp.float64(1.0), lamb * adil / mean_adil))
    stepped = wp.lerp(position, row, lamber)
    out_next[i] = out_next.dtype(stepped)
    if out_probe.shape[0] > 0:
        out_probe[i] = add_scaled_normal(stepped, normals[i], mut_dif_probe_step(area_max))


@wp.kernel
def mut_dif_volume_correct(
    normals: wp.array[wp.vec3],
    volume_initial: wp.array[wp.float64],
    volume_current: wp.array[wp.float64],
    volume_probe: wp.array[wp.float64],
    area_max: wp.array[wp.float32],
    calibrate: wp.int32,
    slope: wp.array[wp.float64],
    out_positions: wp.array[wp.vec3d],
    out_narrowed: wp.array[wp.vec3],
) -> None:
    # Offset every vertex along its normal by ``slope * (volume_initial - volume_current)``, the
    # first-order correction that walks the smoothed mesh's volume back toward the input's. All
    # three scalars are device-resident, so a smoothing pass issues no host synchronisation.
    #
    # Unlike ``rescale_to_volume`` this writes unconditionally, because the host version it
    # replaces did: at a zero slope it applied an offset of exactly zero rather than skipping, and
    # ``v + 0 * N`` is the same value for every finite ``N``. The two therefore agree on a
    # degenerate mesh as well as on an ordinary one, which is the property that matters.
    #
    # The first pass (``calibrate != 0``, warp-uniform) calibrates the slope itself: every thread
    # forms it from the two device volumes rather than reading it, and thread 0 keeps it in
    # ``slope`` for the later passes -- one division per thread against a ``dim=1`` launch, the
    # ``damped_inverse_diagonal`` trade. The slope d(offset)/d(volume) is the finite difference
    # between the first pass's volume and that of the same mesh offset by ``mut_dif_probe_step``
    # along its normals, formed here because the only reason to read the two volumes back was to
    # divide them. A zero denominator means the probe displacement did not change the volume at
    # all (a mesh with no faces, or normals orthogonal to every face), and the slope is exactly
    # zero rather than an infinity -- a branch, not a ``wp.where``, which evaluates both arms and
    # would divide by the zero before discarding the result.
    v = wp.int32(wp.tid())
    s = wp.float64(0.0)
    if calibrate != 0:
        delta = volume_probe[0] - volume_current[0]
        if delta != wp.float64(0.0):
            s = mut_dif_probe_step(area_max) / delta
        if v == 0:
            slope[0] = s
    else:
        s = slope[0]
    offset = s * (volume_initial[0] - volume_current[0])
    corrected = add_scaled_normal(out_positions[v], normals[v], offset)
    # A non-empty ``out_narrowed`` (the last pass) takes the ``float32`` answer, narrowed as
    # ``array.astype`` narrows it, instead of the ``float64`` iterate no later pass reads.
    if out_narrowed.shape[0] > 0:
        out_narrowed[v] = to_vec3(corrected)
    else:
        out_positions[v] = corrected


@wp.func
def extract_components(v: wp.vec3d) -> tuple[wp.float64, wp.float64, wp.float64]:
    return v[0], v[1], v[2]


@wp.func
def combine_components(x: wp.float64, y: wp.float64, z: wp.float64) -> wp.vec3d:
    return wp.vec3d(x, y, z)


@wp.func
def combine_components_narrowed(
    x: wp.float64, y: wp.float64, z: wp.float64
) -> tuple[wp.vec3d, wp.vec3]:
    # ``combine_components`` and the same position narrowed as ``array.astype`` narrows it, for
    # the implicit-fairing pass, whose next pass (or answer) reads the ``wp.vec3`` form.
    position = wp.vec3d(x, y, z)
    return position, to_vec3(position)


@wp.kernel
def mark_free_new_vertices(
    first_new: wp.int32,
    vertex_index: wp.array[wp.int32],
    boundary: wp.array[wp.bool],
    out_free: wp.array[wp.bool],
) -> None:
    # ``refine_and_smooth_region``'s free set: the vertices from ``first_new`` on (the tail the
    # subdivision appended) that are not on the mesh boundary. Over a piece of the mesh,
    # ``vertex_index`` names the mesh's vertex; empty over the mesh itself.
    v = wp.int32(wp.tid())
    named = v
    if vertex_index.shape[0] != 0:
        named = vertex_index[v]
    out_free[v] = mask_and_not(named >= first_new, boundary[v])


@wp.kernel
def mark_single_use_edge_vertices(
    counts: wp.array[wp.int32], unique_edges: wp.array2d[wp.int32], out_mask: wp.array[wp.bool]
) -> None:
    # Mark both endpoints of every unique edge used by exactly one face -- a boundary edge, on
    # ``boundary.boundary_edges``' own definition -- given the per-edge use counts. Two edges
    # sharing an endpoint write the same ``True``, so the race is benign. ``out_mask`` starts
    # zeroed.
    e = wp.int32(wp.tid())
    if counts[e] == 1:
        out_mask[unique_edges[e, 0]] = True
        out_mask[unique_edges[e, 1]] = True


@wp.func
def row_abs_sum(
    values: wp.array[wp.float32], start: wp.int32, end: wp.int32, step: wp.int32
) -> wp.float64:
    # ``operator_max_row_abs_sum``'s sum over a row's entries ``start``, ``start + step``, ...
    # below ``end``: a lane's whole row at step 1, a block's lanes a long row at the block width.
    # Nothing where the operator has no ``values``, whose rows are known to sum to one.
    total = wp.float64(0.0)
    if not values:
        return total
    for e in range(start, end, step):
        total += wp.abs(wp.float64(values[e]))
    return total


@wp.kernel
def operator_max_row_abs_sum(
    offsets: wp.array[wp.int32],
    values: wp.array[wp.float32],
    rows_per_block: wp.int32,
    out_max: wp.array[wp.float64],
) -> None:
    # ``max_i sum_j |L_ij|``, the infinity norm the fixed-point iteration below contracts by, in
    # one block fold over rows: lanes stride the block's ``rows_per_block`` rows
    # (``reduce.spanned_blocks_1d``: a row is a walk, so on CUDA a block spans as few as fill the
    # device) by ``wp.block_dim()`` (right on the CPU device too, where a block is one lane), one
    # ``block_max`` and one commit per block into ``out_max`` (zero-initialized; every row sum is
    # non-negative). An empty row reads 1:
    # ``operator_row`` applies it as the identity. A long row (``csr_row_long``, a fan's hub) is
    # left to the whole block after the lanes' pass, so a block without one pays one reduction;
    # a block that holds one also raises ``out_max[1]`` to 1, which picks the fixed-point step
    # kernel (``implicit_laplacian_step_long_rows``).
    i, t = wp.tid()
    n = offsets.shape[0] - 1
    base, remaining = block_chunk(n, i, rows_per_block)
    if remaining <= 0:
        return
    local = wp.float64(0.0)
    found = wp.int32(0)
    for k in range(t, remaining, wp.block_dim()):
        row = base + k
        if csr_row_long(offsets, row):
            found = 1
            continue
        start = offsets[row]
        end = offsets[row + 1]
        local = wp.max(
            local, wp.where(end == start, wp.float64(1.0), row_abs_sum(values, start, end, 1))
        )
    if block_sum(found) != 0:
        for k in range(remaining):
            row = base + k
            if csr_row_long(offsets, row):
                total = block_sum(
                    row_abs_sum(values, offsets[row] + t, offsets[row + 1], wp.block_dim())
                )
                local = wp.max(local, total)
        if t == 0:
            wp.atomic_max(out_max, 1, wp.float64(1.0))
    block = block_max(local)
    if t == 0:
        wp.atomic_max(out_max, 0, block)


@wp.func
def implicit_step_value(rhs: Any, lamb: wp.float64, lx: wp.vec3d) -> wp.vec3d:
    # One fixed-point step's value from its row's ``rhs`` entry and ``(L x)_i``.
    return (wp.vec3d(rhs) + lamb * lx) / (wp.float64(1.0) + lamb)


@wp.func
def implicit_laplacian_row(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    lamb: wp.float64,
    rhs: wp.array[Any],
    x: wp.array[Any],
    i: wp.int32,
) -> wp.vec3d:
    # Row ``i`` of one fixed-point step: ``(rhs + lamb L x) / (1 + lamb)``.
    return implicit_step_value(rhs[i], lamb, operator_row(offsets, columns, values, x, i))


@wp.kernel
def implicit_laplacian_step(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    lamb: wp.float64,
    rhs: wp.array[Any],
    x: wp.array[Any],
    out_x: wp.array[wp.vec3d],
) -> None:
    # One step of the fixed-point iteration for the backward-Euler system
    # ``((1 + lamb) I - lamb L) x = rhs``: ``x' = (rhs + lamb L x) / (1 + lamb)``. It contracts by
    # ``lamb ||L||_inf / (1 + lamb)`` whatever ``L``'s symmetry, which conjugate gradient needs.
    # Each thread reads ``rhs`` at its own row only, so ``out_x`` may alias ``rhs`` -- the last
    # step writes the answer over it -- but never ``x``, which the row sum reads at other rows.
    # Shares ``operator_row`` with the explicit step, empty-row convention included. ``rhs`` and
    # ``x`` are ``wp.vec3d``, or on a filter's first pass the ``float32`` input widened as it is
    # read (``_register_overloads``). The row is ``implicit_laplacian_row``, shared with
    # ``implicit_laplacian_steps_serial`` and ``implicit_laplacian_step_long_rows``, the form an
    # operator with a long row takes.
    i = wp.int32(wp.tid())
    out_x[i] = implicit_laplacian_row(offsets, columns, values, lamb, rhs, x, i)


# Rows a block of ``implicit_laplacian_step_long_rows`` holds, a row a lane on CUDA (a
# thread-a-row launch's occupancy); on the CPU device the block's one lane walks them all.
IMPLICIT_ROWS_PER_BLOCK = 256


@wp.kernel
def implicit_laplacian_step_long_rows(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    lamb: wp.float64,
    rhs: wp.array[Any],
    x: wp.array[Any],
    out_x: wp.array[wp.vec3d],
) -> None:
    # ``implicit_laplacian_step`` for an operator with a long row (``array.csr_row_long``, a
    # fan's hub), which one thread would walk alone (2026-11-08: ``fan_hub``'s held each step at
    # 6 ms). Launch tiled over ``IMPLICIT_ROWS_PER_BLOCK`` rows a block: a lane writes its short
    # rows, then a block holding a long one walks it with every lane
    # (``laplacian.operator_row_entries``) and sums it in a fixed tree. Only an operator whose
    # norm pass found a long row takes it: the block's reduction cost the plain step 1.13x (5.5 ->
    # 6.2 us a step on ``sphere_med``).
    blk, lane = wp.tid()
    base, rows = block_chunk(offsets.shape[0] - 1, blk, IMPLICIT_ROWS_PER_BLOCK)
    if rows <= 0:
        return
    found = wp.int32(0)
    for r in range(lane, rows, wp.block_dim()):
        i = base + r
        if csr_row_long(offsets, i):
            found = 1
            continue
        out_x[i] = implicit_laplacian_row(offsets, columns, values, lamb, rhs, x, i)
    if block_sum(found) == 0:
        return
    for r in range(rows):
        i = base + r
        if csr_row_long(offsets, i):
            lx = block_sum(
                operator_row_entries(
                    columns, values, x, offsets[i] + lane, offsets[i + 1], wp.block_dim()
                )
            )
            if lane == 0:
                lx = lx * even_row_weight(values, offsets[i + 1] - offsets[i])
                out_x[i] = implicit_step_value(rhs[i], lamb, lx)


@wp.kernel
def implicit_laplacian_steps_serial(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    lamb: wp.float64,
    steps: wp.int32,
    rhs: wp.array[Any],
    out_scratch_0: wp.array[wp.vec3d],
    out_scratch_1: wp.array[wp.vec3d],
    out_x: wp.array[wp.vec3d],
) -> None:
    # Every ``implicit_laplacian_step`` of one pass in one launch of one thread, walking each
    # step's rows in turn: the CPU device's form, where a launch's threads run one after another
    # anyway. The rotation is ``smoothing._implicit_fixed_point_pass``'s: step ``k`` reads ``rhs``
    # (``k == 0``) or ``out_scratch_{(k - 1) % 2}`` and writes ``out_scratch_{k % 2}``, the last
    # ``out_x``.
    # Each row is ``implicit_laplacian_row``, the step kernel's own, so the result is the launch
    # sequence's to the bit; ``out_x`` may alias ``rhs`` as there (read at its own row only).
    n = out_x.shape[0]
    for step in range(steps):
        source = rotation_buffer(out_scratch_0, out_scratch_1, step - 1)
        target = rotation_buffer(out_scratch_0, out_scratch_1, step)
        if step == steps - 1:
            target = out_x
        for i in range(n):
            value = wp.vec3d()
            if step == 0:
                value = implicit_laplacian_row(offsets, columns, values, lamb, rhs, rhs, i)
            else:
                value = implicit_laplacian_row(offsets, columns, values, lamb, rhs, source, i)
            target[i] = value


@wp.kernel
def implicit_laplacian_triplets(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    lamb: wp.float64,
    nnz: wp.int32,
    out_rows: wp.array[wp.int32],
    out_cols: wp.array[wp.int32],
    out_vals: wp.array[wp.float64],
) -> None:
    # Triplets for AA = (1 + lambda) * I - lambda * L (backward-Euler system, Article 2), where
    # L is the row-stochastic averaging operator. Off-diagonals reuse L's CSR positions; one
    # diagonal triplet per row is appended after the nnz off-diagonals.
    i = wp.int32(wp.tid())
    start = offsets[i]
    end = offsets[i + 1]
    for k in range(start, end):
        out_rows[k] = i
        out_cols[k] = columns[k]
        out_vals[k] = -lamb * wp.float64(values[k])
    diag = nnz + i
    out_rows[diag] = i
    out_cols[diag] = i
    out_vals[diag] = wp.float64(1.0) + lamb


@wp.func
def diffused_scalar(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    field: wp.array[wp.float32],
    lamb: wp.float32,
    i: wp.int32,
) -> wp.float32:
    # Row ``i`` of a ``diffuse_scalar_pass``.
    value = field[i]
    start = offsets[i]
    end = offsets[i + 1]
    average = value
    if end > start and not values:
        # Gathered four entries a step on CUDA, as ``csr_row_dot`` does.
        end = even_row_end(offsets, columns, i)
        total = wp.float32(0.0)
        if device_is_cpu() != 0:
            for k in range(start, end):
                total += field[columns[k]]
        else:
            for k in range(start, end, 4):
                slots = row_chunk_slots(k, end)
                x0 = field[columns[slots[0]]]
                x1 = field[columns[slots[1]]]
                x2 = field[columns[slots[2]]]
                x3 = field[columns[slots[3]]]
                total += x0
                if k + 1 < end:
                    total += x1
                if k + 2 < end:
                    total += x2
                if k + 3 < end:
                    total += x3
        average = total / wp.float32(end - start)
    elif end > start:
        average = csr_row_dot(i, 0, offsets, columns, values, field)
    return wp.lerp(value, average, lamb)


@wp.kernel
def diffuse_scalar_pass(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    field: wp.array[wp.float32],
    lamb: wp.float32,
    out_next: wp.array[wp.float32],
) -> None:
    # The scalar counterpart of ``diffuse_vec3_pass``: one row of the row-stochastic averaging
    # operator and the diffusion step that consumes it, in the same thread, so the pass issues one
    # launch and never materializes the intermediate average. ``lamb = 1`` replaces the value
    # outright, which is MeshLab's single pass.
    #
    # The row is spelled out here rather than sharing ``kernels/laplacian.operator_row``, and the
    # duplication is deliberate. That helper promotes the float32 weight to float64 because its
    # accumulator is a ``wp.vec3d``; a scalar field is float32 end to end, and ``float64 *
    # float32`` is a hard parse error in Warp ("Input types must be the same"), so no single
    # spelling serves both. Sharing it would mean carrying the field in float64, which was built
    # and measured as a **loss** at every size, because the field is one of four streams the CSR
    # walk reads and doubling its width costs bandwidth the launch saving cannot repay -- before
    # counting the two conversion passes a float64 iterate would add per call.
    #
    # An isolated vertex (empty row) keeps its own value, so it neither drifts to zero nor
    # contaminates its (nonexistent) neighbours. The row is ``diffused_scalar``, shared with
    # ``diffuse_scalar_passes_serial``.
    i = wp.int32(wp.tid())
    out_next[i] = diffused_scalar(offsets, columns, values, field, lamb, i)


@wp.kernel
def diffuse_scalar_passes_serial(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    field: wp.array[wp.float32],
    lamb: wp.float32,
    passes: wp.int32,
    out_next_0: wp.array[wp.float32],
    out_next_1: wp.array[wp.float32],
) -> None:
    # Every ``diffuse_scalar_pass`` of a call in one launch of one thread, the CPU device's form:
    # pass 0 reads ``field``, pass ``k`` writes ``out_next_{k % 2}`` and the next reads it, each
    # row ``diffused_scalar``, so the result is the launches' to the bit. ``out_next_1`` may
    # alias ``out_next_0`` at one pass, where it is unused.
    n = field.shape[0]
    for index in range(passes):
        source = rotation_input(field, out_next_0, out_next_1, index)
        target = rotation_buffer(out_next_0, out_next_1, index)
        for i in range(n):
            target[i] = diffused_scalar(offsets, columns, values, source, lamb, i)


@wp.kernel
def scatter_incidence_rows(
    indices: wp.array[wp.int32],
    arity: wp.int32,
    out_offsets: wp.array[wp.int32],
    out_items: wp.array[wp.int32],
) -> None:
    # The incidence CSR of a flat ``arity``-wide index buffer: row ``r`` lists every item
    # ``e // arity`` with an entry ``e`` naming ``r`` -- a vertex's faces from the face buffer
    # (``arity = 3``), a face's adjacency rows from the flattened ``(m, 2)`` pairs (``arity = 2``).
    # One thread per entry, over the counted and scanned offsets buffer of
    # ``array.claim_row_slot``, whose claims hand each row's slots out from its start: the CPU
    # device, which runs the entries in turn, fills every row in ascending entry order -- the order
    # the item-major scatters these rows replace committed their atomics in; a CUDA device fills in
    # arrival order unless the caller sorts the rows (the deterministic setting).
    e = wp.int32(wp.tid())
    out_items[claim_row_slot(out_offsets, indices[e])] = e // arity


@wp.func
def agreeing_neighbor(
    face_normals: wp.array[wp.vec3],
    f: wp.int32,
    f0: wp.int32,
    f1: wp.int32,
    threshold_cos: wp.float32,
) -> wp.int32:
    # The neighbour face ``f`` averages with across the adjacent pair ``(f0, f1)`` it belongs to,
    # or ``-1`` when the two normals disagree by more than the crease threshold. That gate is the
    # whole point of ``filter_normals``: across a crease the two normals disagree and simply do not
    # average, so a sharp edge survives an arbitrary number of passes while noise on a flat region
    # diffuses away. The one decision both pass kernels below make, whichever table names the pair.
    if wp.dot(face_normals[f0], face_normals[f1]) <= threshold_cos:
        return -1
    return wp.where(f0 == f, f1, f0)


@wp.func
def smoothed_normal_over_pairs(
    face_normals: wp.array[wp.vec3],
    face_areas: wp.array[wp.float32],
    face_adjacency: wp.array2d[wp.int32],
    pair_offsets: wp.array[wp.int32],
    face_pairs: wp.array[wp.int32],
    threshold_cos: wp.float32,
    f: wp.int32,
) -> wp.vec3:
    # Face ``f``'s entry of a ``smooth_face_normals`` pass.
    accumulated = face_areas[f] * face_normals[f]
    for slot in range(pair_offsets[f], pair_offsets[f + 1]):
        k = face_pairs[slot]
        other = agreeing_neighbor(
            face_normals, f, face_adjacency[k, 0], face_adjacency[k, 1], threshold_cos
        )
        if other >= 0:
            accumulated += face_areas[other] * face_normals[other]
    return wp.normalize(accumulated)


@wp.kernel
def smooth_face_normals(
    face_normals: wp.array[wp.vec3],
    face_areas: wp.array[wp.float32],
    face_adjacency: wp.array2d[wp.int32],
    pair_offsets: wp.array[wp.int32],
    face_pairs: wp.array[wp.int32],
    threshold_cos: wp.float32,
    out_normals: wp.array[wp.vec3],
) -> None:
    # One pass of ``filter_normals`` over a caller's adjacency pairs, gathered per face: the
    # normalized area-weighted sum of the face's own normal (so a face whose every neighbour is
    # across a crease keeps its own) and its ``agreeing_neighbor``s, read in the order of the
    # face's ``scatter_incidence_rows`` row. One launch a pass, where a pair-major scatter into an
    # accumulator needed a second launch to normalize it; ``face_normals`` and ``out_normals`` are
    # the caller's two ping-pong buffers. ``smooth_face_normals_over_mates`` is the same pass over
    # the halfedge mates, for an adjacency this module derives itself.
    f = wp.int32(wp.tid())
    out_normals[f] = smoothed_normal_over_pairs(
        face_normals, face_areas, face_adjacency, pair_offsets, face_pairs, threshold_cos, f
    )


@wp.kernel
def smooth_face_normals_serial(
    face_normals: wp.array[wp.vec3],
    face_areas: wp.array[wp.float32],
    face_adjacency: wp.array2d[wp.int32],
    pair_offsets: wp.array[wp.int32],
    face_pairs: wp.array[wp.int32],
    threshold_cos: wp.float32,
    passes: wp.int32,
    out_normals_0: wp.array[wp.vec3],
    out_normals_1: wp.array[wp.vec3],
) -> None:
    # Every ``smooth_face_normals`` pass of a call in one launch of one thread, the CPU device's
    # form (its threads run one after another anyway). Pass ``k`` reads ``face_normals``
    # (``k == 0``) or the buffer pass ``k - 1`` wrote and writes ``out_normals_{k % 2}``, the
    # rotation of ``smoothing._smoothed_face_normals``; each face is
    # ``smoothed_normal_over_pairs``, the pass kernel's own, so the result is the launches' to the
    # bit. ``out_normals_1`` may alias ``face_normals``, which only pass 0 reads.
    n = face_normals.shape[0]
    for index in range(passes):
        source = rotation_input(face_normals, out_normals_0, out_normals_1, index)
        target = rotation_buffer(out_normals_0, out_normals_1, index)
        for f in range(n):
            target[f] = smoothed_normal_over_pairs(
                source, face_areas, face_adjacency, pair_offsets, face_pairs, threshold_cos, f
            )


@wp.func
def smoothed_normal_over_mates(
    face_normals: wp.array[wp.vec3],
    face_areas: wp.array[wp.float32],
    mates: wp.array[wp.int32],
    threshold_cos: wp.float32,
    f: wp.int32,
) -> wp.vec3:
    # Face ``f``'s entry of a ``smooth_face_normals_over_mates`` pass.
    accumulated = face_areas[f] * face_normals[f]
    for k in range(3):
        mate = mates[3 * f + k]
        if mate >= 0:
            other = agreeing_neighbor(face_normals, f, f, mate // 3, threshold_cos)
            if other >= 0:
                accumulated += face_areas[other] * face_normals[other]
    return wp.normalize(accumulated)


@wp.kernel
def smooth_face_normals_over_mates(
    face_normals: wp.array[wp.vec3],
    face_areas: wp.array[wp.float32],
    mates: wp.array[wp.int32],
    threshold_cos: wp.float32,
    out_normals: wp.array[wp.vec3],
) -> None:
    # ``smooth_face_normals`` with the neighbours read off ``halfedge.halfedge_mates``: the face
    # across each of the three edges, where exactly two halfedges span it -- the pairs
    # ``adjacency.face_adjacency`` lists -- in corner order. A fixed three reads per face, with no
    # face -> pair incidence table to build.
    f = wp.int32(wp.tid())
    out_normals[f] = smoothed_normal_over_mates(face_normals, face_areas, mates, threshold_cos, f)


@wp.kernel
def smooth_face_normals_over_mates_serial(
    face_normals: wp.array[wp.vec3],
    face_areas: wp.array[wp.float32],
    mates: wp.array[wp.int32],
    threshold_cos: wp.float32,
    passes: wp.int32,
    out_normals_0: wp.array[wp.vec3],
    out_normals_1: wp.array[wp.vec3],
) -> None:
    # ``smooth_face_normals_serial`` over the halfedge mates: every pass in one launch of one
    # thread, each face ``smoothed_normal_over_mates``, the same rotation and aliasing.
    n = face_normals.shape[0]
    for index in range(passes):
        source = rotation_input(face_normals, out_normals_0, out_normals_1, index)
        target = rotation_buffer(out_normals_0, out_normals_1, index)
        for f in range(n):
            target[f] = smoothed_normal_over_mates(source, face_areas, mates, threshold_cos, f)


@wp.kernel
def corner_cross_normals(
    vertices: wp.array[Any], faces: wp.array[wp.int32], out_normals: wp.array[Any]
) -> None:
    # A face's unit normal as vcg's ``PerFaceNormalized`` forms it, ``(v1 - v0) x (v2 - v0)``
    # normalized, in the positions' precision: the field MeshLab's two-step normal passes start
    # from. ``triangles.face_normals_and_area`` crosses at the largest angle in ``float32``, the
    # default filter's field; the two differ by rounding only.
    f = wp.int32(wp.tid())
    a, b, c = corner_triple(faces, f)
    out_normals[f] = wp.normalize(wp.cross(vertices[b] - vertices[a], vertices[c] - vertices[a]))


@wp.func
def smoothed_normal_meshlab(
    face_normals: wp.array[Any],
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    threshold_cos: wp.Float,
    f: wp.int32,
) -> Any:
    # Face ``f``'s entry of a ``smooth_face_normals_meshlab`` pass.
    normal = face_normals[f]
    sigma = wp.max(threshold_cos, type(threshold_cos)(0.0))
    c0, c1, c2 = corner_triple(faces, f)
    corners = wp.vec3i(c0, c1, c2)
    accumulated = normal - normal
    for k in range(3):
        for slot in range(vf_offsets[corners[k]], vf_offsets[corners[k] + 1]):
            g = vertex_faces[slot]
            counted = g > f
            for j in range(k):
                if local_corner(faces, g, corners[j]) >= 0:
                    counted = True
            if not counted:
                other = face_normals[g]
                c = wp.clamp(wp.dot(other, normal), type(sigma)(1e-4), type(sigma)(1.0))
                if c >= sigma:
                    w = c - sigma
                    accumulated += other * (w * w)
    return wp.normalize(accumulated)


@wp.kernel
def smooth_face_normals_meshlab(
    face_normals: wp.array[Any],
    face_areas: wp.array[wp.float32],
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    threshold_cos: wp.Float,
    out_normals: wp.array[Any],
) -> None:
    # One normal pass of MeshLab's two-step smoothing, as its output measures: the normalized sum
    # of the vertex-adjacent faces' normals, each weighted ``(c - sigma)^2`` where
    # ``c = clamp(dot, 1e-4, 1)`` reaches ``sigma = max(threshold_cos, 0)``; no area weight
    # (``face_areas`` is read by ``smooth_face_normals_over_mates``, the pass this replaces, and
    # takes the slot so both share ``_smoothed_face_normals``). Two algorithms, not a parameter:
    # that one is an area-weighted sum over the three edge neighbours behind a binary gate.
    #
    # The neighbourhood is not the whole vertex ring: MeshLab's answer depends on the face order,
    # and equals averaging face ``f`` with ``f`` itself and the faces of *lower* index around its
    # corners, each counted once. Here: the rows' faces ``g <= f``, skipping a ``g`` that also
    # holds an earlier corner's vertex (already counted there), so the row order does not matter.
    # A Jacobi pass: ``face_normals`` is read-only throughout. Generic over the normals'
    # precision: ``filter_two_step(method="meshlab")`` runs it in ``float64``, MeshLab's. The face
    # is ``smoothed_normal_meshlab``, shared with ``smooth_face_normals_meshlab_serial``.
    f = wp.int32(wp.tid())
    out_normals[f] = smoothed_normal_meshlab(
        face_normals, faces, vertex_faces, vf_offsets, threshold_cos, f
    )


@wp.kernel
def smooth_face_normals_meshlab_serial(
    face_normals: wp.array[Any],
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    threshold_cos: wp.Float,
    passes: wp.int32,
    out_normals_0: wp.array[Any],
    out_normals_1: wp.array[Any],
) -> None:
    # ``smooth_face_normals_serial`` for MeshLab's pass: every pass in one launch of one thread,
    # each face ``smoothed_normal_meshlab``, the same rotation and aliasing.
    n = face_normals.shape[0]
    for index in range(passes):
        source = rotation_input(face_normals, out_normals_0, out_normals_1, index)
        target = rotation_buffer(out_normals_0, out_normals_1, index)
        for f in range(n):
            target[f] = smoothed_normal_meshlab(
                source, faces, vertex_faces, vf_offsets, threshold_cos, f
            )


@wp.func
def fitted_vertex(
    vertices: wp.array[Any],
    faces: wp.array[wp.int32],
    face_normals: wp.array[Any],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    v: wp.int32,
) -> Any:
    # Vertex ``v``'s entry of a ``fit_vertices_to_normals`` step.
    position = vertices[v]
    start = vf_offsets[v]
    end = vf_offsets[v + 1]
    delta = position - position
    for slot in range(start, end):
        f = vertex_faces[slot]
        i0, i1, i2 = corner_triple(faces, f)
        normal = face_normals[f]
        centroid = (vertices[i0] + vertices[i1] + vertices[i2]) / type(position[0])(3.0)
        delta += normal * wp.dot(normal, centroid - position)
    if end > start:
        position = position + delta / type(position[0])(end - start)
    return position


@wp.kernel
def fit_vertices_to_normals(
    vertices: wp.array[Any],
    faces: wp.array[wp.int32],
    face_normals: wp.array[Any],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    out_positions: wp.array[Any],
) -> None:
    # One gradient step of the vertex-fitting half of two-step smoothing (Ohtake et al.): each
    # incident face wants its corner to lie in the plane through the face centroid with the
    # *filtered* normal, and the correction is the component of that offset along the normal.
    #
    # Gathered per vertex over its vertex -> face ``scatter_incidence_rows`` row (one entry per
    # corner reference) and divided by the row's length, which is the step size that makes the
    # iteration a contraction without a tuning constant. ``vertices`` and ``out_positions`` are the
    # caller's two ping-pong buffers, so every correction reads the previous step's positions.
    # Generic over the precision, positions and normals alike (``float64`` for MeshLab's method).
    # The vertex is ``fitted_vertex``, shared with ``fit_vertices_to_normals_serial``.
    v = wp.int32(wp.tid())
    out_positions[v] = fitted_vertex(vertices, faces, face_normals, vertex_faces, vf_offsets, v)


@wp.kernel
def fit_vertices_to_normals_serial(
    vertices: wp.array[Any],
    faces: wp.array[wp.int32],
    face_normals: wp.array[Any],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    steps: wp.int32,
    out_positions_0: wp.array[Any],
    out_positions_1: wp.array[Any],
) -> None:
    # Every ``fit_vertices_to_normals`` step of an outer pass in one launch of one thread, the
    # CPU device's form. Step ``k`` reads ``vertices`` (``k == 0``) or the buffer step ``k - 1``
    # wrote and writes ``out_positions_{k % 2}``; each vertex is ``fitted_vertex``, the step
    # kernel's own, so the result is the launches' to the bit. ``out_positions_1`` may alias
    # ``vertices``, which only step 0 reads.
    n = vertices.shape[0]
    for index in range(steps):
        source = rotation_input(vertices, out_positions_0, out_positions_1, index)
        target = rotation_buffer(out_positions_0, out_positions_1, index)
        for v in range(n):
            target[v] = fitted_vertex(source, faces, face_normals, vertex_faces, vf_offsets, v)


# The Mumford-Shah normal denoiser of Zhang et al. (2015), "Mesh Denoising via a Novel
# Mumford-Shah Framework", eqs. 19-20, and the least-squares vertex update after it. The face
# system's kernels come first (pattern, geometry, values, the normalized solution), then the
# vertex system's (pattern, projection, right-hand side). ``smoothing._MumfordShahNormals`` and
# ``smoothing._NormalsToPoints`` drive them.
#
# Every quantity is formed in ``float32`` up to the system entries, which are ``float64``, so a
# solve reproduces a reference holding ``float32`` geometry in ``float64`` matrices.

# The indicator's ``epsilon`` (eq. 20): an edge's weight ``rho = beta / (2 epsilon)``.
MUMFORD_SHAH_EPSILON = wp.float32(0.001)


@wp.kernel
def mumford_shah_face_keys(
    mates: wp.array[wp.int32],
    n_faces: wp.int32,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # The face system's pattern for ``array.csr_from_keys``: slot ``4 f + k`` is face ``f``'s entry
    # with the face across its halfedge ``3 f + k`` (the sentinel on a rim or a non-manifold edge,
    # which have no partner face), slot ``4 f + 3`` its diagonal. The payload is the slot, which
    # ``mumford_shah_face_values`` decodes.
    #
    # Declined: a pair-major slot layout (``k n_faces + f``), for a warp's stores contiguous. The
    # pass runs once a call ahead of the iterated solve: 0.05 of 123 ms device time on ``dragon``,
    # 0.2 % on ``sphere_small``.
    f = wp.int32(wp.tid())
    for k in range(3):
        mate = mates[3 * f + k]
        partner = wp.where(mate >= 0, mate // 3, wp.int32(-1))
        store_coo_key(4 * f + k, f, partner, n_faces, n_faces, out_keys, out_order)
    store_coo_key(4 * f + 3, f, f, n_faces, n_faces, out_keys, out_order)


@wp.kernel
def mumford_shah_face_geometry(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    normals: wp.array[wp.vec3],
    out_lengths: wp.array[wp.float32],
    out_perimeters: wp.array[wp.float32],
    out_rhs: wp.array2d[wp.float64],
    out_solution: wp.array2d[wp.float64],
) -> None:
    # What the face system reads of the geometry: every halfedge's length (``3 f + k`` runs from
    # corner ``k`` to ``k + 1``), each face's perimeter summed in corner order -- rim edges
    # included, so a rim face's neighbours weigh as much as an interior face's -- and the
    # original normals as the three right-hand-side columns, which also seed the first solve.
    f = wp.int32(wp.tid())
    perimeter = wp.float32(0.0)
    for k in range(3):
        a = vertices[faces[3 * f + k]]
        b = vertices[faces[3 * f + (k + 1) % 3]]
        length = wp.length(b - a)
        out_lengths[3 * f + k] = length
        perimeter += length
    out_perimeters[f] = perimeter
    normal = normals[f]
    for c in range(3):
        out_rhs[c, f] = wp.float64(normal[c])
        out_solution[c, f] = wp.float64(normal[c])


@wp.func
def column_vec3(columns: wp.array2d[wp.float64], i: wp.int32) -> wp.vec3:
    # Entry ``i`` of three ``float64`` solution columns, each rounded to ``float32``.
    return wp.vec3(wp.float32(columns[0, i]), wp.float32(columns[1, i]), wp.float32(columns[2, i]))


@wp.func
def solved_normal(solution: wp.array2d[wp.float64], f: wp.int32) -> wp.vec3:
    # Face ``f``'s unit normal from the face system's ``float64`` solution columns.
    return wp.normalize(column_vec3(solution, f))


@wp.kernel
def mumford_shah_face_values(
    offsets: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    order: wp.array[wp.int32],
    mates: wp.array[wp.int32],
    lengths: wp.array[wp.float32],
    perimeters: wp.array[wp.float32],
    solution: wp.array2d[wp.float64],
    first: wp.int32,
    gamma: wp.float32,
    beta: wp.float32,
    out_values: wp.array[wp.float64],
) -> None:
    # Row ``f`` of the face system (eq. 19): ``n_f + sum_e w_e (n_f - n_r) = n0_f`` over the faces
    # ``r`` across ``f``'s edges, ``w_e = gamma |e| v_e^2 * 2 / (P_f + P_r)``. The indicator ``v_e``
    # is 1 on the first solve and otherwise the closed form of eq. 20 without its smoothness term,
    # ``rho / (rho + 2 gamma |n_f - n_r|^2)``, ``rho = beta / (2 epsilon)``, over the previous
    # solve's normals: near 1 where the two normals agree, near 0 across a crease, and symmetric in
    # the pair bit for bit, so both faces of an edge read one value.
    #
    # ``P`` is a face's perimeter. The weight takes the pair's mean perimeter, so it is symmetric in
    # ``(f, r)`` and the system symmetric positive definite, as ``method="meshlib"``'s reference
    # builds it; the diagonal sums the same weights. A pair whose perimeters sum to zero couples
    # nothing.
    f = wp.int32(wp.tid())
    own = perimeters[f]
    normal = wp.vec3(0.0, 0.0, 0.0)
    if first == 0:
        normal = solved_normal(solution, f)
    weights = wp.vec3(0.0, 0.0, 0.0)
    central = wp.float32(1.0)
    for k in range(3):
        mate = mates[3 * f + k]
        if mate >= 0:
            pair_perimeter = own + perimeters[mate // 3]
            if pair_perimeter > wp.float32(0.0):
                indicator = wp.float32(1.0)
                if first == 0:
                    rho = beta / (wp.float32(2.0) * MUMFORD_SHAH_EPSILON)
                    indicator = rho / (
                        rho
                        + wp.float32(2.0)
                        * gamma
                        * wp.length_sq(normal - solved_normal(solution, mate // 3))
                    )
                weight = (
                    gamma
                    * lengths[3 * f + k]
                    * (indicator * indicator)
                    * wp.float32(2.0)
                    / pair_perimeter
                )
                weights[k] = weight
                central += weight
    for entry in range(offsets[f], offsets[f + 1]):
        value = wp.float64(0.0)
        for p in range(starts[entry], starts[entry + 1]):
            k = order[p] - 4 * f
            if k == 3:
                value += wp.float64(central)
            else:
                value -= wp.float64(weights[k])
        out_values[entry] = value


@wp.kernel
def normalize_solved_normals(
    solution: wp.array2d[wp.float64], out_normals: wp.array[wp.vec3]
) -> None:
    # The face system's answer as unit normals, once after its last solve.
    f = wp.int32(wp.tid())
    out_normals[f] = solved_normal(solution, f)


@wp.func
def corner_pair_gram(i: wp.int32, j: wp.int32) -> wp.float64:
    # Entry ``(i, j)`` of ``G^T G`` for a face's two shape rows ``G = [[1, -1, 0], [1, 0, -1]]``
    # (its two edges from corner 0): ``[[2, -1, -1], [-1, 1, 0], [-1, 0, 1]]``.
    # Integers, so any summation order is exact.
    diagonal = wp.where(i == 0, wp.float64(2.0), wp.float64(1.0))
    coupling = wp.where(i == 0 or j == 0, wp.float64(-1.0), wp.float64(0.0))
    return wp.where(i == j, diagonal, coupling)


@wp.kernel
def normals_to_points_keys(
    faces: wp.array[wp.int32],
    n_faces: wp.int32,
    n_vertices: wp.int32,
    guide_weight_sq: wp.float64,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
) -> None:
    # The vertex update's normal equations ``(w^2 I + M^T M)`` for ``array.csr_from_coo_keys``:
    # nine corner-pair contributions per face at slots ``9 f + 3 i + j``, then every vertex's
    # guide term ``w^2`` at ``9 n_faces + v``.
    #
    # Declined: a pair-major slot layout (``(3 i + j) n_faces + f``), for a warp's stores
    # contiguous. The pass runs once a call: 0.5 of 182 ms device time in ``filter_two_step`` on
    # ``dragon``, 0.1 % on ``sphere_small``.
    t = wp.int32(wp.tid())
    if t < n_faces:
        for i in range(3):
            for j in range(3):
                slot = 9 * t + 3 * i + j
                store_coo_key(
                    slot,
                    faces[3 * t + i],
                    faces[3 * t + j],
                    n_vertices,
                    n_vertices,
                    out_keys,
                    out_order,
                )
                out_values[slot] = corner_pair_gram(i, j)
    if t < n_vertices:
        slot = 9 * n_faces + t
        store_coo_key(slot, t, t, n_vertices, n_vertices, out_keys, out_order)
        out_values[slot] = guide_weight_sq


@wp.kernel
def vec3_to_columns(values: wp.array[wp.vec3], out_columns: wp.array2d[wp.float64]) -> None:
    # A ``vec3`` field as the three ``float64`` columns a column solver reads and writes.
    i = wp.int32(wp.tid())
    value = values[i]
    for c in range(3):
        out_columns[c, i] = wp.float64(value[c])


@wp.kernel
def columns_to_vec3(columns: wp.array2d[wp.float64], out_values: wp.array[wp.vec3]) -> None:
    # The inverse of ``vec3_to_columns``, rounding each entry to ``float32``.
    i = wp.int32(wp.tid())
    out_values[i] = column_vec3(columns, i)


@wp.kernel
def project_to_target_normals(
    solution: wp.array2d[wp.float64],
    faces: wp.array[wp.int32],
    normals: wp.array[wp.vec3],
    out_corner_terms: wp.array[wp.vec3d],
) -> None:
    # Each face's target shape for the vertex update: the current triangle (the ``float32``
    # rounding of the solution columns) projected onto the plane through its centroid with the
    # face's target normal, or collapsed onto a line when the projection turns it over. Its two
    # shape rows ``d0 = q0 - q1`` and ``d1 = q0 - q2`` enter the right-hand side as
    # ``G^T (d0, d1)``, written per corner for ``normals_to_points_rhs`` to gather.
    f = wp.int32(wp.tid())
    i0, i1, i2 = corner_triple(faces, f)
    p0 = column_vec3(solution, i0)
    p1 = column_vec3(solution, i1)
    p2 = column_vec3(solution, i2)
    n = normals[f]
    c = (p0 + p1 + p2) / wp.float32(3.0)
    q0 = p0 - n * wp.dot(n, p0 - c)
    q1 = p1 - n * wp.dot(n, p1 - c)
    q2 = p2 - n * wp.dot(n, p2 - c)
    if wp.dot(n, wp.cross(q1 - q0, q2 - q0)) < wp.float32(0.0):
        # The degenerate triangle nearest ``(q0, q1, q2)`` with the same centroid: every corner
        # projected onto the line through the centroid toward the corner farthest from it (the
        # first of equally far ones).
        cq = (q0 + q1 + q2) / wp.float32(3.0)
        far = q0 - cq
        far_sq = wp.length_sq(far)
        if wp.length_sq(q1 - cq) > far_sq:
            far = q1 - cq
            far_sq = wp.length_sq(far)
        if wp.length_sq(q2 - cq) > far_sq:
            far = q2 - cq
        axis = wp.normalize(far)
        r0 = cq + axis * wp.dot(axis, q0 - cq)
        r1 = cq + axis * wp.dot(axis, q1 - cq)
        r2 = cq + axis * wp.dot(axis, q2 - cq)
        q0 = r0
        q1 = r1
        q2 = r2
    d0 = wp.vec3d(q0 - q1)
    d1 = wp.vec3d(q0 - q2)
    out_corner_terms[3 * f] = d0 + d1
    out_corner_terms[3 * f + 1] = -d0
    out_corner_terms[3 * f + 2] = -d1


@wp.kernel
def normals_to_points_rhs(
    guide: wp.array[wp.vec3],
    corner_offsets: wp.array[wp.int32],
    corners: wp.array[wp.int32],
    corner_terms: wp.array[wp.vec3d],
    guide_weight_sq: wp.float64,
    out_rhs: wp.array2d[wp.float64],
) -> None:
    # Vertex ``v``'s right-hand side ``w^2 g_v + (M^T d)_v``, gathered over its corners (one
    # vertex -> corner ``smoothing._incidence_rows`` row, ascending under the deterministic
    # setting).
    v = wp.int32(wp.tid())
    total = guide_weight_sq * wp.vec3d(guide[v])
    for slot in range(corner_offsets[v], corner_offsets[v + 1]):
        total += corner_terms[corners[slot]]
    for c in range(3):
        out_rhs[c, v] = total[c]


@wp.func
def unsharp_step(
    position: wp.vec3, smoothed: wp.vec3, weight: wp.float32, weight_original: wp.float32
) -> wp.vec3:
    # MeshLab's ``apply_coord_unsharp_mask``: add back a multiple of the high-frequency detail the
    # smoothing pass removed. ``weight_original = 1`` keeps the surface in place and only sharpens.
    return weight_original * position + weight * (position - smoothed)


@wp.kernel
def face_weighted_pass(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    positions: wp.array[Any],
    out_next: wp.array[wp.vec3d],
) -> None:
    # ``diffuse_vec3_pass`` through ``laplacian.face_weighted_laplacian`` at a coefficient of one,
    # off ``settle_ring_rows``' rows: a ``filter_sharpen`` pass but its last (``sharpen_pass``).
    i = wp.int32(wp.tid())
    out_next[i] = face_weighted_ring_row(offsets, columns, positions, i)


@wp.kernel
def sharpen_pass(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    positions: wp.array[Any],
    coeff: wp.float64,
    original: wp.array[wp.vec3],
    weight: wp.float32,
    weight_original: wp.float32,
    out_sharpened: wp.array[wp.vec3],
) -> None:
    # ``filter_sharpen``'s last smoothing pass and its unsharp mask in one thread: the
    # ``diffuse_vec3_pass`` step narrowed to ``wp.vec3`` as that kernel stores it, then
    # ``unsharp_step`` against the original position, so the smoothed field is never stored.
    # With no ``values`` the smoothing is ``face_weighted_ring_row``'s.
    i = wp.int32(wp.tid())
    smoothed = wp.vec3()
    if values:
        lv = operator_row(offsets, columns, values, positions, i)
        smoothed = wp.vec3(wp.lerp(wp.vec3d(positions[i]), lv, coeff))
    else:
        smoothed = wp.vec3(face_weighted_ring_row(offsets, columns, positions, i))
    out_sharpened[i] = unsharp_step(original[i], smoothed, weight, weight_original)


@wp.kernel
def graph_sharpen_pass(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    positions: wp.array[Any],
    weight: wp.float64,
    out_next: wp.array[Any],
) -> None:
    # Open3D's ``filter_sharpen`` step v' = v + weight * sum_j (v - v_j) over the undirected
    # 1-ring, read off the graph Laplacian ``G = A - D`` as v - weight * (G.v).
    # ``diffuse_vec3_pass`` steps toward a row-stochastic average instead; the two share
    # ``operator_row``. The row is ``vec3_pass_rows``'.
    i = wp.int32(wp.tid())
    vec3_pass_rows(
        PASS_GRAPH_SHARPEN, i, offsets, columns, values, positions, weight, NO_RESCALE, out_next
    )


@wp.func
def inflated(position: wp.vec3, normal: wp.vec3, distance: wp.float32) -> wp.vec3:
    return position + normal * distance


@wp.kernel
def inflate_displace_by_corners(
    positions: wp.array[wp.vec3],
    offsets: wp.array[wp.int32],
    following: wp.array[wp.int32],
    preceding: wp.array[wp.int32],
    distance: wp.float32,
    out_displaced: wp.array[wp.vec3],
    out_displaced_wide: wp.array[wp.vec3d],
) -> None:
    # ``inflate_displace`` off the two vertices beside each of the vertex's corners, the first of
    # which the diffusion pass averages (``scatter_next_vertices``): no table of faces, and one load
    # less between a row and its positions.
    v = wp.int32(wp.tid())
    p = positions[v]
    total = wp.vec3()
    for slot in range(offsets[v], offsets[v + 1]):
        total += triangle_area_vector(p, positions[following[slot]], positions[preceding[slot]])
    moved = inflated(p, wp.normalize(total), distance)
    out_displaced[v] = moved
    out_displaced_wide[v] = to_vec3d(moved)


@wp.kernel
def inflate_displace(
    positions: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    vf_indices: wp.array[wp.int32],
    distance: wp.float32,
    out_displaced: wp.array[wp.vec3],
    out_displaced_wide: wp.array[wp.vec3d],
) -> None:
    # One inflation step: each vertex moved along its area-weighted normal, gathered over its
    # incident faces as it is read (``normals.vertex_normals``' arithmetic, so the normals are
    # never written and no accumulator is zeroed and scattered per pass), stored at both
    # precisions -- the ``float32`` copy feeds the centre-of-mass integrals, the exact ``float64``
    # widening the diffusion and its volume.
    v = wp.int32(wp.tid())
    normal = gathered_area_weighted_normal(positions, faces, vf_offsets, vf_indices, v)
    moved = inflated(positions[v], normal, distance)
    out_displaced[v] = moved
    out_displaced_wide[v] = to_vec3d(moved)


# ---------------------------------------------------------------------------
# Relaxation family: area equalization, volume-preserving relax, surface-fit relax
# ---------------------------------------------------------------------------


@wp.func
def limit_near_initial(target: wp.vec3, initial: wp.vec3, max_distance: wp.float32) -> wp.vec3:
    # Clamp a proposed position into a ball around where the vertex started. A negative radius means
    # no limit, which is how the wrapper spells ``max_displacement=None`` without a second kernel.
    if max_distance < wp.float32(0.0):
        return target
    offset = target - initial
    distance = wp.length(offset)
    if distance <= max_distance:
        return target
    return initial + offset * (max_distance / distance)


@wp.func
def _rotate_corner_to_front(
    first: wp.int32, second: wp.int32, third: wp.int32, vertex: wp.int32
) -> tuple[wp.int32, wp.int32]:
    # The face's other two corners, in winding order starting after ``vertex``. Winding order is
    # what makes the pair an oriented opposite *edge* rather than an unordered pair.
    if first == vertex:
        return second, third
    if second == vertex:
        return third, first
    return first, second


@wp.func
def restrict_to_plane(matrix: Any, basis_x: Any, basis_y: Any) -> Any:
    # The symmetric 3x3 ``matrix`` restricted to the plane of an orthonormal pair: the
    # area-equalizing solves' ``no_shrinkage`` system.
    mapped_x = matrix * basis_x
    mapped_y = matrix * basis_y
    off_diagonal = wp.dot(mapped_x, basis_y)
    return wp.matrix_from_rows(
        wp.vector(wp.dot(mapped_x, basis_x), off_diagonal),
        wp.vector(off_diagonal, wp.dot(mapped_y, basis_y)),
    )


@wp.func
def equal_area_position_f64(
    positions: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vertex: wp.int32,
    normal: wp.vec3,
    no_shrinkage: wp.bool,
) -> wp.vec3:
    """
    Solve for the position minimizing the summed squared areas of the incident triangles.

    Twice the area of the triangle on the opposite edge ``(p, q)`` is ``|(x - p) x (q - p)|``, so
    the objective is a sum of quadratic forms in the free position ``x`` and its minimum is one
    linear solve. Accumulated in ``float64``: the matrix is a sum of rank-deficient terms and a
    near-degenerate 1-ring loses the answer entirely in ``float32``.

    With ``no_shrinkage`` the solve is restricted to the tangent plane through the current position,
    so the vertex slides across the surface instead of sinking into it -- an unconstrained minimum
    of *squared* area pulls the whole 1-ring inward.
    """
    current = positions[vertex]
    matrix = wp.mat33d()
    rhs = wp.vec3d()
    for slot in range(offsets[vertex], offsets[vertex + 1]):
        first, second, third = corner_triple(faces, vertex_faces[slot])
        opposite_start, opposite_end = _rotate_corner_to_front(first, second, third, vertex)
        first_position = to_vec3d(positions[opposite_start])
        edge = to_vec3d(positions[opposite_end]) - first_position
        # ``d d^T - |d|^2 I`` maps x to d x (d x x): the quadratic form whose value at x - p is
        # minus the squared area term.
        term = wp.outer(edge, edge) - wp.identity(n=3, dtype=wp.float64) * wp.dot(edge, edge)
        matrix += term
        rhs += term * first_position

    if no_shrinkage:
        # ``plane_basis`` renormalizes ``normal`` internally to build the tangent frame; the anchor
        # projection below must use that same unit vector, since it is only a projection onto the
        # normal axis when its argument has unit length.
        unit_normal = wp.normalize(normal)
        axis_x, axis_y = plane_basis(normal)
        basis_x = to_vec3d(axis_x)
        basis_y = to_vec3d(axis_y)
        planar = restrict_to_plane(matrix, basis_x, basis_y)
        determinant = wp.determinant(planar)
        trace = planar[0, 0] + planar[1, 1]
        if DOUBLE_EPSILON * wp.abs(trace * trace) >= wp.abs(determinant):
            return current
        anchor = to_vec3d(unit_normal) * wp.dot(to_vec3d(unit_normal), to_vec3d(current))
        reduced = rhs - matrix * anchor
        solution = wp.inverse(planar) * wp.vec2d(wp.dot(reduced, basis_x), wp.dot(reduced, basis_y))
        target = anchor + basis_x * solution[0] + basis_y * solution[1]
        return to_vec3(target)

    determinant = wp.determinant(matrix)
    trace = matrix[0, 0] + matrix[1, 1] + matrix[2, 2]
    if DOUBLE_EPSILON * wp.abs(trace * trace * trace) >= wp.abs(determinant):
        return current
    target = wp.inverse(matrix) * rhs
    return to_vec3(target)


# ``equal_area_position``'s float32 path is trusted while its system's determinant is at least this
# fraction of the cubed (or, in the tangent plane, squared) trace -- an isotropic 3x3 reads 1/27 --
# and the float64 accumulation is redone below it. Swept at 1e-6 / 1e-4 / 1e-2 on bunny, dragon and
# lucy (one pass, against the float64 accumulation): 1e-6 still let a dragon ring through 3e-6
# off, from 1e-4 the largest difference is the positions' own float32 rounding. The solve above the
# gate is ``float32`` too, and the tangent plane's normal is summed in the same walk: against a
# ``float64`` solve and a normal walk of its own, 0.52x on lucy and 0.28x with ``no_shrinkage``. A
# ``float64`` sum of the three normal components in the walk doubled the kernel. The ~500 dragon
# vertices ``no_shrinkage`` once flung beyond 0.01 in ten passes (chaotic, differing run to run and
# between devices) were boundary vertices, whose open fan has no area-preserving motion; the
# wrapper holds the boundary, and none moves that far now.
EQUAL_AREA_F32_CONDITION = wp.float32(1.0e-4)


@wp.func
def add_equal_area_face(
    positions: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face: wp.int32,
    vertex: wp.int32,
    current: wp.vec3,
    matrix: wp.ref[wp.mat33],
    rhs: wp.ref[wp.vec3],
    normal: wp.ref[wp.vec3],
) -> None:
    # One incident face's terms of ``equal_area_position``, and twice its area vector.
    first, second, third = corner_triple(faces, face)
    opposite_start, opposite_end = _rotate_corner_to_front(first, second, third, vertex)
    start = positions[opposite_start]
    finish = positions[opposite_end]
    relative_start = start - current
    edge = finish - start
    term = wp.outer(edge, edge) - wp.identity(n=3, dtype=wp.float32) * wp.dot(edge, edge)
    matrix += term
    rhs += term * relative_start
    normal += triangle_area_vector(current, start, finish)


@wp.func
def equal_area_position(
    positions: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vertex: wp.int32,
    no_shrinkage: wp.bool,
) -> wp.vec3:
    """
    ``equal_area_position_f64``'s minimum, from ring sums accumulated in ``float32``.

    The quadratic form depends on the edges alone and the right-hand side is taken relative to the
    free vertex, so the sums hold differences at the ring's own scale rather than products of
    absolute coordinates, and the small system is solved in ``float32`` for the displacement. A
    sum of rank-deficient terms still loses its smallest eigenvalue in ``float32`` when the ring
    is nearly degenerate, so a system whose determinant falls below ``EQUAL_AREA_F32_CONDITION``
    of its trace's power is handed to ``equal_area_position_f64``, the exact ``float64``
    accumulation, which then applies its own degeneracy test. On a well-conditioned ring the two
    agree to the positions' ``float32`` rounding; ``float64`` arithmetic runs at a small fraction
    of ``float32``'s on this hardware, and the ring walk is the whole kernel.

    Under ``no_shrinkage`` the same walk sums the ring's area vectors for the tangent plane, the one
    through the vertex *now*. The row is summed in slot order, which deterministic mode makes the
    same from run to run (``adjacency.vertex_face_adjacency``).
    """
    current = positions[vertex]
    matrix = wp.mat33()
    rhs = wp.vec3()
    area_vector = wp.vec3()
    for slot in range(offsets[vertex], offsets[vertex + 1]):
        add_equal_area_face(
            positions, faces, vertex_faces[slot], vertex, current, matrix, rhs, area_vector
        )
    if no_shrinkage:
        # The tangent plane through the current position: the displacement has no normal part.
        basis_x, basis_y = plane_basis(area_vector)
        planar = restrict_to_plane(matrix, basis_x, basis_y)
        trace = planar[0, 0] + planar[1, 1]
        if wp.abs(wp.determinant(planar)) >= EQUAL_AREA_F32_CONDITION * trace * trace:
            solution = wp.inverse(planar) * wp.vec2(wp.dot(rhs, basis_x), wp.dot(rhs, basis_y))
            return current + (basis_x * solution[0] + basis_y * solution[1])
    else:
        trace = matrix[0, 0] + matrix[1, 1] + matrix[2, 2]
        if wp.abs(wp.determinant(matrix)) >= EQUAL_AREA_F32_CONDITION * wp.abs(
            trace * trace * trace
        ):
            return current + wp.inverse(matrix) * rhs
    return equal_area_position_f64(
        positions, faces, offsets, vertex_faces, vertex, wp.normalize(area_vector), no_shrinkage
    )


@wp.func
def in_region(region: wp.array[wp.bool], vertex: wp.int32) -> wp.bool:
    # The relaxation family's region test. An empty ``region`` (the wrappers pass ``None`` when the
    # caller gave no mask) means every vertex, so the default path allocates no all-``True`` mask.
    return region.shape[0] == 0 or region[vertex]


@wp.func
def equalized_vertex(
    positions: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    initial: wp.array[wp.vec3],
    force: wp.float32,
    no_shrinkage: wp.bool,
    max_displacement: wp.float32,
    vertex: wp.int32,
) -> wp.vec3:
    # Vertex ``vertex``'s entry of an ``equalize_area_step``.
    current = positions[vertex]
    if not in_region(region, vertex) or offsets[vertex] == offsets[vertex + 1]:
        return current
    target = equal_area_position(positions, faces, offsets, vertex_faces, vertex, no_shrinkage)
    moved = current + (target - current) * force
    return limit_near_initial(moved, initial[vertex], max_displacement)


@wp.kernel(enable_backward=False)
def equalize_area_step(
    positions: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    initial: wp.array[wp.vec3],
    force: wp.float32,
    no_shrinkage: wp.bool,
    max_displacement: wp.float32,
    out_positions: wp.array[wp.vec3],
) -> None:
    # One pass of area equalization: step each in-region vertex a fraction ``force`` of the way to
    # its own equal-area minimum, then clamp it back near where it started. The vertex is
    # ``equalized_vertex``, shared with ``equalize_area_steps_serial``.
    vertex = wp.int32(wp.tid())
    out_positions[vertex] = equalized_vertex(
        positions, faces, offsets, vertex_faces, region, initial, force, no_shrinkage,
        max_displacement, vertex,
    )  # fmt: skip


@wp.kernel(enable_backward=False)
def equalize_area_steps_serial(
    faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    initial: wp.array[wp.vec3],
    force: wp.float32,
    no_shrinkage: wp.bool,
    max_displacement: wp.float32,
    passes: wp.int32,
    out_positions_0: wp.array[wp.vec3],
    out_positions_1: wp.array[wp.vec3],
) -> None:
    # Every ``equalize_area_step`` of a call in one launch of one thread, the CPU device's form:
    # the rotation of ``smoothing._float32_passes`` (pass 0 reads ``initial``, pass ``k`` writes
    # ``out_positions_{k % 2}`` and the next reads it), each vertex ``equalized_vertex``, so the
    # result is the launches' to the bit. ``out_positions_1`` may alias ``out_positions_0`` at one
    # pass, where it is unused.
    n = initial.shape[0]
    for index in range(passes):
        source = rotation_input(initial, out_positions_0, out_positions_1, index)
        target = rotation_buffer(out_positions_0, out_positions_1, index)
        for vertex in range(n):
            target[vertex] = equalized_vertex(
                source, faces, offsets, vertex_faces, region, initial, force, no_shrinkage,
                max_displacement, vertex,
            )  # fmt: skip


@wp.func
def ring_offset_sum(
    positions: wp.array[wp.vec3],
    columns: wp.array[wp.int32],
    begin: wp.int32,
    end: wp.int32,
    current: wp.vec3,
) -> wp.vec3:
    # The ring's positions less ``current``, summed in ring order, an entry a step: ``ring_push``'s
    # sum on the CPU device. Offsets from the ring's own vertex sum in ``float32`` with an error of
    # the ring's size, not the coordinates'.
    total = wp.vec3()
    for slot in range(begin, end):
        total += positions[columns[slot]] - current
    return total


@wp.func
def ring_offset_sum_chunked(
    positions: wp.array[wp.vec3],
    columns: wp.array[wp.int32],
    begin: wp.int32,
    end: wp.int32,
    current: wp.vec3,
) -> wp.vec3:
    # ``ring_offset_sum`` four entries a step (``array.row_chunk_entries``), a step's gathers
    # issued together: ``ring_push``'s sum on CUDA, the same terms in the same order.
    total = wp.vec3()
    for k in range(begin, end, 4):
        ring = row_chunk_entries(columns, k, end)
        p0 = positions[ring[0]]
        p1 = positions[ring[1]]
        p2 = positions[ring[2]]
        p3 = positions[ring[3]]
        total += p0 - current
        if k + 1 < end:
            total += p1 - current
        if k + 2 < end:
            total += p2 - current
        if k + 3 < end:
            total += p3 - current
    return total


@wp.func
def ring_push(
    positions: wp.array[wp.vec3],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    region: wp.array[wp.bool],
    force: wp.float32,
    vertex: wp.int32,
    ring_sum: wp.Function,
) -> wp.vec3:
    # Vertex ``vertex``'s entry of ``ring_push_forces``, its ring summed by ``ring_sum``
    # (``ring_offset_sum`` or ``ring_offset_sum_chunked``).
    begin = offsets[vertex]
    end = offsets[vertex + 1]
    if not in_region(region, vertex) or begin == end:
        return wp.vec3(0.0, 0.0, 0.0)
    offset = ring_sum(positions, columns, begin, end, positions[vertex])
    return offset * (force / wp.float32(end - begin))


# On CUDA the two relax-keeping-volume passes walk a ring four entries a step, its gathers issued
# together (2026-11-11, ``relax_keep_volume`` 10 passes, calls new/old: dragon 0.77x, lucy 0.82x,
# with a region 0.89-0.92x, small meshes 0.93-0.96x; ``ring_push_forces`` 0.62x and
# ``apply_push_keeping_volume`` 0.89x device time on dragon). The CPU keeps an entry a step, and not
# behind a branch on ``device_is_cpu``: in its one-thread kernel that branch, though folded, cost
# 1.03-1.13x, so the sum is bound per kernel (a ``wp.Function`` argument).


@wp.kernel
def ring_push_forces(
    positions: wp.array[wp.vec3],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    region: wp.array[wp.bool],
    force: wp.float32,
    out_push: wp.array[wp.vec3],
) -> None:
    # The plain uniform-relax displacement each in-region vertex would take on its own. Kept as a
    # field rather than applied, because the volume correction below is its ring average.
    vertex = wp.int32(wp.tid())
    if device_is_cpu() != 0:
        out_push[vertex] = ring_push(
            positions, offsets, columns, region, force, vertex, ring_offset_sum
        )
    else:
        out_push[vertex] = ring_push(
            positions, offsets, columns, region, force, vertex, ring_offset_sum_chunked
        )


@wp.kernel
def relax_front(
    positions: wp.array[wp.vec3],
    front: wp.array[wp.uint8],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    force: wp.float32,
    out_positions: wp.array[wp.vec3],
) -> None:
    # One uniform relaxation step of the vertices a front reached (``front[v] != 0``), the rest
    # copied. A boundary vertex steps like any other, inward as well as along the rim: averaged
    # over its two rim neighbours alone it took 11 steps where this takes 3, and left one folded
    # rim of 24 folded (``repair._relax_crossings``).
    vertex = wp.int32(wp.tid())
    current = positions[vertex]
    if front[vertex] == wp.uint8(0):
        out_positions[vertex] = current
        return
    begin = offsets[vertex]
    end = offsets[vertex + 1]
    total = ring_offset_sum(positions, columns, begin, end, current)
    out_positions[vertex] = current + total * (force / wp.float32(wp.max(end - begin, 1)))


@wp.func
def region_push_sum(
    region: wp.array[wp.bool],
    push: wp.array[wp.vec3],
    columns: wp.array[wp.int32],
    begin: wp.int32,
    end: wp.int32,
) -> wp.vec3:
    # The in-region neighbours' pushes summed in ring order, an entry a step:
    # ``pushed_keeping_volume``'s sum on the CPU device.
    total = wp.vec3()
    for slot in range(begin, end):
        neighbor = columns[slot]
        if in_region(region, neighbor):
            total += push[neighbor]
    return total


@wp.func
def region_push_term(total: wp.vec3, push: wp.vec3, counted: wp.bool) -> wp.vec3:
    # ``total`` plus a neighbour's push when it is in the region, selected rather than added as a
    # zero, so a ``-0.0`` total stays one as ``region_push_sum``'s branch leaves it.
    return wp.where(counted, total + push, total)


@wp.func
def region_push_sum_chunked(
    region: wp.array[wp.bool],
    push: wp.array[wp.vec3],
    columns: wp.array[wp.int32],
    begin: wp.int32,
    end: wp.int32,
) -> wp.vec3:
    # ``region_push_sum`` four entries a step, every push loaded and the region test selecting:
    # ``pushed_keeping_volume``'s sum on CUDA, the same terms in the same order.
    total = wp.vec3()
    for k in range(begin, end, 4):
        ring = row_chunk_entries(columns, k, end)
        q0 = push[ring[0]]
        q1 = push[ring[1]]
        q2 = push[ring[2]]
        q3 = push[ring[3]]
        total = region_push_term(total, q0, in_region(region, ring[0]))
        if k + 1 < end:
            total = region_push_term(total, q1, in_region(region, ring[1]))
        if k + 2 < end:
            total = region_push_term(total, q2, in_region(region, ring[2]))
        if k + 3 < end:
            total = region_push_term(total, q3, in_region(region, ring[3]))
    return total


@wp.func
def pushed_keeping_volume(
    positions: wp.array[wp.vec3],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    region: wp.array[wp.bool],
    push: wp.array[wp.vec3],
    initial: wp.array[wp.vec3],
    max_displacement: wp.float32,
    vertex: wp.int32,
    push_sum: wp.Function,
) -> wp.vec3:
    # Vertex ``vertex``'s entry of ``apply_push_keeping_volume``, its neighbours' pushes summed by
    # ``push_sum`` (``region_push_sum`` or ``region_push_sum_chunked``).
    current = positions[vertex]
    begin = offsets[vertex]
    end = offsets[vertex + 1]
    if not in_region(region, vertex) or begin == end:
        return current
    total = push_sum(region, push, columns, begin, end)
    moved = current + push[vertex] - total / wp.float32(end - begin)
    return limit_near_initial(moved, initial[vertex], max_displacement)


@wp.kernel
def apply_push_keeping_volume(
    positions: wp.array[wp.vec3],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    region: wp.array[wp.bool],
    push: wp.array[wp.vec3],
    initial: wp.array[wp.vec3],
    max_displacement: wp.float32,
    out_positions: wp.array[wp.vec3],
) -> None:
    # Subtract the ring average of the displacement field from each vertex's own displacement. A
    # translation shared by a whole neighbourhood cancels, so the surface stops drifting inward
    # while the high-frequency part of the relax survives -- which is what preserves the volume.
    # The divisor is the full degree while the sum runs over in-region neighbours only, so a vertex
    # on the region's edge is corrected by less than one that is surrounded.
    vertex = wp.int32(wp.tid())
    if device_is_cpu() != 0:
        out_positions[vertex] = pushed_keeping_volume(
            positions, offsets, columns, region, push, initial, max_displacement, vertex,
            region_push_sum,
        )  # fmt: skip
    else:
        out_positions[vertex] = pushed_keeping_volume(
            positions, offsets, columns, region, push, initial, max_displacement, vertex,
            region_push_sum_chunked,
        )  # fmt: skip


@wp.kernel
def relax_keeping_volume_serial(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    region: wp.array[wp.bool],
    initial: wp.array[wp.vec3],
    force: wp.float32,
    max_displacement: wp.float32,
    passes: wp.int32,
    out_push: wp.array[wp.vec3],
    out_positions_0: wp.array[wp.vec3],
    out_positions_1: wp.array[wp.vec3],
) -> None:
    # Every ``relax_keep_volume`` pass in one launch of one thread, the CPU device's form: each
    # pass's ``ring_push`` rows, then its ``pushed_keeping_volume`` rows, in the rotation of
    # ``equalize_area_steps_serial``, so the result is the launches' to the bit.
    n = initial.shape[0]
    for index in range(passes):
        source = rotation_input(initial, out_positions_0, out_positions_1, index)
        target = rotation_buffer(out_positions_0, out_positions_1, index)
        for vertex in range(n):
            out_push[vertex] = ring_push(
                source, offsets, columns, region, force, vertex, ring_offset_sum
            )
        for vertex in range(n):
            target[vertex] = pushed_keeping_volume(
                source, offsets, columns, region, out_push, initial, max_displacement, vertex,
                region_push_sum,
            )  # fmt: skip


@wp.func
def _local_coordinates(
    position: wp.vec3,
    current: wp.vec3,
    centroid: wp.vec3d,
    axis_u: wp.vec3d,
    axis_v: wp.vec3d,
    axis_w: wp.vec3d,
    inv_unit: wp.float32,
) -> wp.vec3d:
    # A position in the neighbourhood's own frame, in units of ``1 / inv_unit``, a power of two, as
    # three of ``predicates``' carried numbers. So are the axes and ``centroid``, which is *minus*
    # the centroid's offset from ``current`` in those units.
    x = carried_scaled(carried_difference(position[0], current[0]), inv_unit)
    y = carried_scaled(carried_difference(position[1], current[1]), inv_unit)
    z = carried_scaled(carried_difference(position[2], current[2]), inv_unit)
    local = wp.vec3d(
        carried_sum(x, centroid[0]), carried_sum(y, centroid[1]), carried_sum(z, centroid[2])
    )
    return wp.vec3d(
        carried_dot(local, axis_u), carried_dot(local, axis_v), carried_dot(local, axis_w)
    )


@wp.func
def _quadric_height(
    positions: wp.array[wp.vec3],
    neighbors: wp.array[wp.int32],
    begin: wp.int32,
    end: wp.int32,
    current: wp.vec3,
    centroid: wp.vec3d,
    axis_u: wp.vec3d,
    axis_v: wp.vec3d,
    axis_w: wp.vec3d,
    radius: wp.float32,
    unit: wp.float32,
    foot_u: wp.float64,
    foot_v: wp.float64,
) -> wp.float64:
    # The height at ``(foot_u, foot_v)`` of the least-squares quadric
    # ``w = a u^2 + b u v + c v^2 + d u + e v + f`` over a neighbourhood in its own frame: a graph
    # over the plane the neighbourhood already lies closest to. Zero, the plane's own answer, where
    # the neighbourhood determines no quadric.
    #
    # The fit is taken in units of the neighbourhood's radius, and that is a correctness requirement
    # and not a nicety. The design row is ``[u^2, u v, v^2, u, v, 1]``, so at mesh scale ``h`` the
    # normal matrix's diagonal spans ``h^8`` down to ``1`` and the singularity test (absolute, see
    # ``linalg._dense_solvers``) starts reporting well-conditioned neighbourhoods as singular. That
    # failure is silent: the vertex falls back to the planar answer with nothing said, and on a
    # small enough mesh nearly every vertex does.
    #
    # ``unit`` is a power of two no smaller than the radius, so dividing by it is exact. The normal
    # equations' entries are the moments ``t_ab = sum u^a v^b`` and ``h_ab = sum w u^a v^b``, each
    # summed once as a carried number (``curvature.quadric_fit``'s form, with the constant term's
    # own moments). A system close to singular is formed again in ``float64`` and in units of the
    # radius itself, and reduced by reflections, which decide whether it is singular.
    inv_unit = wp.float32(1.0) / unit
    t40 = wp.float64(0.0)
    t31 = wp.float64(0.0)
    t22 = wp.float64(0.0)
    t13 = wp.float64(0.0)
    t04 = wp.float64(0.0)
    t30 = wp.float64(0.0)
    t21 = wp.float64(0.0)
    t12 = wp.float64(0.0)
    t03 = wp.float64(0.0)
    t20 = wp.float64(0.0)
    t11 = wp.float64(0.0)
    t02 = wp.float64(0.0)
    t10 = wp.float64(0.0)
    t01 = wp.float64(0.0)
    h20 = wp.float64(0.0)
    h11 = wp.float64(0.0)
    h02 = wp.float64(0.0)
    h10 = wp.float64(0.0)
    h01 = wp.float64(0.0)
    h00 = wp.float64(0.0)
    for k in range(begin, end, 4):
        near = row_chunk_points(positions, neighbors, k, end)
        for i in range(4):
            if k + i < end:
                local = _local_coordinates(
                    near[i], current, centroid, axis_u, axis_v, axis_w, inv_unit
                )
                u = local[0]
                v = local[1]
                w = local[2]
                uu = carried_product(u, u)
                uv = carried_product(u, v)
                vv = carried_product(v, v)
                t40 = add_carried_product(t40, uu, uu)
                t31 = add_carried_product(t31, uu, uv)
                t22 = add_carried_product(t22, uu, vv)
                t13 = add_carried_product(t13, uv, vv)
                t04 = add_carried_product(t04, vv, vv)
                t30 = add_carried_product(t30, uu, u)
                t21 = add_carried_product(t21, uu, v)
                t12 = add_carried_product(t12, vv, u)
                t03 = add_carried_product(t03, vv, v)
                t20 = carried_sum(t20, uu)
                t11 = carried_sum(t11, uv)
                t02 = carried_sum(t02, vv)
                t10 = carried_sum(t10, u)
                t01 = carried_sum(t01, v)
                h20 = add_carried_product(h20, uu, w)
                h11 = add_carried_product(h11, uv, w)
                h02 = add_carried_product(h02, vv, w)
                h10 = add_carried_product(h10, u, w)
                h01 = add_carried_product(h01, v, w)
                h00 = carried_sum(h00, w)
    t40 = product_sum_value(t40)
    t31 = product_sum_value(t31)
    t22 = product_sum_value(t22)
    t13 = product_sum_value(t13)
    t04 = product_sum_value(t04)
    t30 = product_sum_value(t30)
    t21 = product_sum_value(t21)
    t12 = product_sum_value(t12)
    t03 = product_sum_value(t03)
    t20 = product_sum_value(t20)
    t11 = product_sum_value(t11)
    t02 = product_sum_value(t02)
    t10 = product_sum_value(t10)
    t01 = product_sum_value(t01)
    # fmt: off
    matrix = mat66d(
        t40, t31, t22, t30, t21, t20,
        t31, t22, t13, t21, t12, t11,
        t22, t13, t04, t12, t03, t02,
        t30, t21, t12, t20, t11, t10,
        t21, t12, t03, t11, t02, t01,
        t20, t11, t02, t10, t01, wp.float64(end - begin),
    )
    # fmt: on
    rhs = vec6d(
        product_sum_value(h20),
        product_sum_value(h11),
        product_sum_value(h02),
        product_sum_value(h10),
        product_sum_value(h01),
        product_sum_value(h00),
    )
    scale = wp.float64(unit)
    fit, ok = solve_by_pivots_6(matrix, rhs)
    if not ok:
        scale = wp.float64(radius)
        ratio = wp.float64(unit) / scale
        matrix = mat66d()
        rhs = vec6d()
        for slot in range(begin, end):
            local = _local_coordinates(
                positions[neighbors[slot]], current, centroid, axis_u, axis_v, axis_w, inv_unit
            )
            u = product_sum_value(local[0]) * ratio
            v = product_sum_value(local[1]) * ratio
            row = vec6d(u * u, u * v, v * v, u, v, wp.float64(1.0))
            matrix += wp.outer(row, row)
            rhs += row * (product_sum_value(local[2]) * ratio)
        fit, ok = solve_by_reflections_6(matrix, rhs)
    if not ok:
        return wp.float64(0.0)
    u = foot_u / scale
    v = foot_v / scale
    value = fit[0] * u * u + fit[1] * u * v + fit[2] * v * v + fit[3] * u + fit[4] * v + fit[5]
    return scale * value


@wp.func
def _neighborhood_target(
    positions: wp.array[wp.vec3],
    neighbors: wp.array[wp.int32],
    begin: wp.int32,
    end: wp.int32,
    current: wp.vec3,
    quadric: wp.bool,
) -> wp.vec3:
    # The point above ``current`` of the plane or quadric fitted to the neighbourhood, in the
    # principal frame of its points: every step to ``float64``'s precision, the sums as
    # ``predicates``' carried numbers. In ``float32`` the normal of a well-conditioned covariance
    # can tilt by ~4e-4, which a vertex ~0.03 off the centroid turns into a 1e-5 move, and the
    # centroid needs a sweep of its own ahead of the covariance, which made that plane the slower.
    #
    # The sums are taken about ``current``, from which every offset is two ``float32``s exactly, and
    # moved to the centroid after: it is within the neighbourhood's radius, so little cancels. The
    # row is walked four entries a step (``array.row_chunk_points``). The fit waits on its loads: a
    # kernel of the plane's own, with a third of the registers, ran at par.
    sum_x = wp.float64(0.0)
    sum_y = wp.float64(0.0)
    sum_z = wp.float64(0.0)
    xx = wp.float64(0.0)
    xy = wp.float64(0.0)
    xz = wp.float64(0.0)
    yy = wp.float64(0.0)
    yz = wp.float64(0.0)
    zz = wp.float64(0.0)
    for k in range(begin, end, 4):
        near = row_chunk_points(positions, neighbors, k, end)
        for i in range(4):
            if k + i < end:
                there = near[i]
                sum_x = carried_sum(sum_x, carried_difference(there[0], current[0]))
                sum_y = carried_sum(sum_y, carried_difference(there[1], current[1]))
                sum_z = carried_sum(sum_z, carried_difference(there[2], current[2]))
                xx = add_offset_product(xx, there[0], current[0], there[0], current[0])
                xy = add_offset_product(xy, there[0], current[0], there[1], current[1])
                xz = add_offset_product(xz, there[0], current[0], there[2], current[2])
                yy = add_offset_product(yy, there[1], current[1], there[1], current[1])
                yz = add_offset_product(yz, there[1], current[1], there[2], current[2])
                zz = add_offset_product(zz, there[2], current[2], there[2], current[2])
    count = wp.float64(end - begin)
    centroid = (wp.float64(1.0) / count) * wp.vec3d(
        product_sum_value(sum_x), product_sum_value(sum_y), product_sum_value(sum_z)
    )
    cxy = product_sum_value(xy) - count * centroid[0] * centroid[1]
    cxz = product_sum_value(xz) - count * centroid[0] * centroid[2]
    cyz = product_sum_value(yz) - count * centroid[1] * centroid[2]
    # The eigenvalues come in descending order, so the last eigenvector, of least spread, is the
    # fitted plane's normal. Its sign is arbitrary and irrelevant: every use is a projection along
    # the axis, not a side.
    axes, _spread = symmetric_eigen(
        wp.mat33d(
            product_sum_value(xx) - count * centroid[0] * centroid[0], cxy, cxz,
            cxy, product_sum_value(yy) - count * centroid[1] * centroid[1], cyz,
            cxz, cyz, product_sum_value(zz) - count * centroid[2] * centroid[2],
        )
    )  # fmt: skip
    axis_w = wp.normalize(mat33d_column(axes, 2))
    # The planar fit's answer: the plane passes through the neighbourhood's centroid.
    height = wp.float64(0.0)
    if quadric:
        axis_u = wp.normalize(mat33d_column(axes, 0))
        axis_v = wp.normalize(mat33d_column(axes, 1))
        middle = current + to_vec3(centroid)
        radius = wp.float32(0.0)
        for k in range(begin, end, 4):
            near = row_chunk_points(positions, neighbors, k, end)
            for i in range(4):
                radius = wp.max(radius, wp.length(near[i] - middle))
        # A zero radius means every neighbour sits on the centroid: the plane's answer is then the
        # whole of what the neighbourhood says.
        if radius > wp.float32(0.0):
            unit = wp.float32(2.0) * power_of_two_below(radius)
            shift = centroid / -wp.float64(unit)
            height = _quadric_height(
                positions, neighbors, begin, end, current,
                wp.vec3d(carried(shift[0]), carried(shift[1]), carried(shift[2])),
                wp.vec3d(carried(axis_u[0]), carried(axis_u[1]), carried(axis_u[2])),
                wp.vec3d(carried(axis_v[0]), carried(axis_v[1]), carried(axis_v[2])),
                wp.vec3d(carried(axis_w[0]), carried(axis_w[1]), carried(axis_w[2])),
                radius, unit, -wp.dot(centroid, axis_u), -wp.dot(centroid, axis_v),
            )  # fmt: skip
    return to_vec3(to_vec3d(current) + axis_w * (height + wp.dot(centroid, axis_w)))


@wp.kernel
def relax_approx_step(
    positions: wp.array[wp.vec3],
    neighbor_indices: wp.array[wp.int32],
    neighbor_offsets: wp.array[wp.int32],
    row_stride: wp.int32,
    chunk_start: wp.int32,
    region: wp.array[wp.bool],
    initial: wp.array[wp.vec3],
    force: wp.float32,
    quadric: wp.bool,
    max_displacement: wp.float32,
    out_positions: wp.array[wp.vec3],
) -> None:
    # Fit a local surface to the vertex's neighbourhood and step toward the point of that
    # surface above the vertex. The floor below is a uniform 6 for both the planar and the
    # quadric fit -- not 3, even though a plane alone needs only that many -- so an
    # under-populated neighbourhood is left alone rather than fitted to whatever it has;
    # ``smoothing.relax_approx``'s docstring states this uniform floor as the intended behavior.
    #
    # The neighbourhoods arrive in either of ``ball_row_bounds``' layouts: the packed list over
    # every vertex at ``chunk_start = 0``, or one chunk of the walk's queue rows, thread ``t``
    # fitting vertex ``chunk_start + t``.
    t = wp.int32(wp.tid())
    vertex = chunk_start + t
    current = positions[vertex]
    begin, end = ball_row_bounds(neighbor_offsets, row_stride, vertex, t)
    if not in_region(region, vertex) or end - begin < 6:
        out_positions[vertex] = current
        return

    target = _neighborhood_target(positions, neighbor_indices, begin, end, current, quadric)
    moved = current + (target - current) * force
    out_positions[vertex] = limit_near_initial(moved, initial[vertex], max_displacement)


@wp.func
def band_field_value(
    field: wp.array[wp.float64],
    free: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    solution: wp.array[wp.float64],
    j: wp.int32,
) -> wp.float64:
    # The rim band's harmonic field at vertex ``j``: the reduced solve's answer on a free vertex,
    # the boundary value it was pinned to otherwise -- read in place, so the full-length field is
    # never assembled. A branch rather than ``wp.where``, whose eager arms would index ``solution``
    # at a pinned vertex's meaningless rank.
    if free[j]:
        return solution[free_map[j]]
    return field[j]


@wp.kernel
def project_to_zero_isoline(
    positions: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    field: wp.array[wp.float64],
    free: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    solution: wp.array[wp.float64],
    damping: wp.float32,
    out_positions: wp.array[wp.vec3],
) -> None:
    # Pull each free vertex onto the field's zero level set, which is where the region's rim curve
    # wants to be; the field is ``band_field_value``'s, the pinned values in ``field`` and the free
    # ones in ``solution`` at their ``free_map`` ranks. Inside one triangle the level set is a
    # straight segment between the crossings on the two edges out of the *apex* -- the corner whose
    # sign differs from the other two -- so the nearest point of the whole curve to this vertex is
    # the nearest over its incident triangles' segments. Damped rather than snapped, because the
    # field is recomputed from the moved positions on the next pass and a full step oscillates.
    vertex = wp.int32(wp.tid())
    current = positions[vertex]
    if not free[vertex]:
        out_positions[vertex] = current
        return

    best = current
    best_distance = wp.float32(3.4028235e38)
    for slot in range(offsets[vertex], offsets[vertex + 1]):
        first, second, third = corner_triple(faces, vertex_faces[slot])
        value_first = band_field_value(field, free, free_map, solution, first)
        value_second = band_field_value(field, free, free_map, solution, second)
        value_third = band_field_value(field, free, free_map, solution, third)
        # The apex is the corner alone on its side of zero. When every corner shares a sign the
        # level set misses the triangle entirely.
        apex = first
        left = second
        right = third
        value_apex = value_first
        value_left = value_second
        value_right = value_third
        if value_second * value_third > wp.float64(0.0):
            if value_first * value_second > wp.float64(0.0):
                continue
        elif value_first * value_third > wp.float64(0.0):
            apex = second
            left = third
            right = first
            value_apex = value_second
            value_left = value_third
            value_right = value_first
        else:
            apex = third
            left = first
            right = second
            value_apex = value_third
            value_left = value_first
            value_right = value_second

        gap_left = value_apex - value_left
        gap_right = value_apex - value_right
        apex_position = positions[apex]
        # A gap of exactly zero means ``apex`` and that neighbour already share the same (zero)
        # field value, so by linearity the whole edge between them -- not one interior point on
        # it -- lies on the level set; falling through to the crossing formula below would divide
        # by that zero. Using the edge itself as the candidate segment covers the doubly-degenerate
        # case too (every corner on the level set) -- some incident edge is still a valid witness.
        if gap_left == wp.float64(0.0):
            candidate = closest_point_on_segment(apex_position, positions[left], current)
        elif gap_right == wp.float64(0.0):
            candidate = closest_point_on_segment(apex_position, positions[right], current)
        else:
            crossing_left = apex_position + (positions[left] - apex_position) * wp.float32(
                value_apex / gap_left
            )
            crossing_right = apex_position + (positions[right] - apex_position) * wp.float32(
                value_apex / gap_right
            )
            candidate = closest_point_on_segment(crossing_left, crossing_right, current)
        distance = wp.length_sq(candidate - current)
        if distance < best_distance:
            best_distance = distance
            best = candidate

    out_positions[vertex] = current + (best - current) * damping


@wp.func
def row_slot(
    columns: wp.array[wp.int32], start: wp.int32, end: wp.int32, column: wp.int32
) -> wp.int32:
    # The slot of ``column`` in the sorted CSR row ``[start, end)``, or ``-1``. Linear: a mesh
    # Laplacian row is the one-ring plus the diagonal, a handful of entries.
    for e in range(start, end):
        if columns[e] == column:
            return e
    return wp.int32(-1)


@wp.func
def band_corner_seen(
    faces: wp.array[wp.int32],
    vf_indices: wp.array[wp.int32],
    ring_start: wp.int32,
    k: wp.int32,
    corner: wp.int32,
    j: wp.int32,
) -> wp.bool:
    # Whether vertex ``j``, corner ``corner`` of ring face ``vf_indices[k]``, already appeared as a
    # corner of an earlier ring face or of an earlier corner of this one: the first sighting of
    # each neighbour is the one that counts it.
    for q in range(ring_start, k):
        a, b, c = corner_triple(faces, vf_indices[q])
        if a == j or b == j or c == j:
            return True
    f = vf_indices[k]
    for earlier in range(corner):
        if faces[f * 3 + earlier] == j:
            return True
    return False


@wp.kernel
def band_pattern(
    fixed_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    vf_indices: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    fill: wp.int32,
    pattern_offsets: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    out_columns: wp.array[wp.int32],
) -> None:
    # The sparsity of the rim band's Dirichlet system, read off the vertex-face rings: free row
    # ``ri`` holds its diagonal and one column per distinct free vertex sharing a face with it --
    # exactly the free-free block ``linalg.assemble_interior_system`` extracts from a mesh-wide
    # cotangent Laplacian, whose triplets pair every two corners of a face, with the columns sorted
    # as that CSR stores them. Launched twice, with a warp-uniform ``fill``: ``0`` writes each
    # row's length into ``out_counts`` (the tail of the ``n_free + 1`` offsets, ``out_columns``
    # unused), ``1`` inserts the columns in order into the rows ``pattern_offsets`` sized
    # (``out_counts`` unused). Band-sized work in place of a whole-mesh matrix build.
    v = wp.int32(wp.tid())
    ri = free_row(fixed_mask, free_map, v)
    if ri < 0:
        return
    start = wp.int32(0)
    if fill != wp.int32(0):
        start = pattern_offsets[ri]
        out_columns[start] = ri
    width = wp.int32(1)
    ring_start = vf_offsets[v]
    for k in range(ring_start, vf_offsets[v + 1]):
        f = vf_indices[k]
        for corner in range(3):
            j = faces[f * 3 + corner]
            if j != v and not fixed_mask[j]:
                if not band_corner_seen(faces, vf_indices, ring_start, k, corner, j):
                    if fill != wp.int32(0):
                        column = free_map[j]
                        slot = start + width
                        while slot > start and out_columns[slot - 1] > column:
                            out_columns[slot] = out_columns[slot - 1]
                            slot -= 1
                        out_columns[slot] = column
                    width += 1
    if fill == wp.int32(0):
        out_counts[ri] = width


@wp.kernel
def band_dirichlet_values(
    fixed_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    vf_indices: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
    field: wp.array2d[wp.float64],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    out_values: wp.array[wp.float64],
    out_rhs: wp.array2d[wp.float64],
) -> None:
    # One thread per vertex, free ones only: row ``ri`` of the Dirichlet system
    # ``(-L)_uu x = (-L)_ub field`` that ``linalg.assemble_interior_system`` would extract from a
    # mesh-wide ``-cotmatrix``, written into ``band_pattern``'s sparsity (the same one) from the
    # current half-cotangents. The connectivity -- and so the pattern and the free set -- is fixed
    # across ``smooth_region_boundary``'s passes while the weights move, so only the band's rows are
    # computed, every pass, and the whole mesh's matrix never is. The weight of the edge
    # opposite corner ``e`` is ``laplacian.face_half_cotangents``' column ``e`` for the current
    # ``positions`` (``kernels/laplacian.mesh_operator_keys``' corner convention), formed here for
    # the band's own faces rather than read from a whole-mesh table, and cast to ``float64`` as
    # ``cotmatrix`` casts it; the off-diagonal is ``-w``, the diagonal ``sum w``, and a pinned
    # neighbour moves ``w * field_j`` to the right-hand side.
    v = wp.int32(wp.tid())
    ri = free_row(fixed_mask, free_map, v)
    if ri < 0:
        return
    start = offsets[ri]
    end = offsets[ri + 1]
    for e in range(start, end):
        out_values[e] = wp.float64(0.0)
    diagonal = wp.float64(0.0)
    rhs = wp.float64(0.0)
    for k in range(vf_offsets[v], vf_offsets[v + 1]):
        f = vf_indices[k]
        c0, c1, c2 = face_half_cotangents(positions, faces, f)
        cot = wp.vec3(c0, c1, c2)
        for e in range(3):
            a = faces[f * 3 + (e + 1) % 3]
            b = faces[f * 3 + (e + 2) % 3]
            if a == v or b == v:
                j = wp.where(a == v, b, a)
                w = wp.float64(cot[e])
                diagonal += w
                if fixed_mask[j]:
                    rhs += w * field[0, j]
                else:
                    slot = row_slot(columns, start, end, free_map[j])
                    if slot >= 0:
                        out_values[slot] -= w
    slot = row_slot(columns, start, end, ri)
    if slot >= 0:
        out_values[slot] += diagonal
    out_rhs[0, ri] = rhs


@wp.func
def band_pins(free: wp.bool, inside: wp.bool) -> tuple[wp.bool, wp.float64]:
    # A vertex's two inputs to the rim band's harmonic solve: whether it is pinned (every vertex
    # off the band), and the field the rim curve is the zero set of -- -1 on the region, +1 outside
    # it. Any two values of opposite sign would do; +-1 keeps the harmonic interpolant's scale
    # comparable to nothing else, which is fine because only its zero set is read. One map writes
    # both.
    side = wp.float64(1.0)
    if inside:
        side = wp.float64(-1.0)
    return not free, side


@wp.kernel
def mark_band_vertices(
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    inside: wp.array[wp.bool],
    out_band: wp.array[wp.bool],
) -> None:
    # The vertices touching both a selected and an unselected face: every corner of an unselected
    # face that some selected face also touches (``inside``). Concurrent writes all store ``True``,
    # so the race is benign; ``out_band`` arrives zeroed.
    f = wp.int32(wp.tid())
    if region[f]:
        return
    a, b, c = corner_triple(faces, f)
    if inside[a]:
        out_band[a] = True
    if inside[b]:
        out_band[b] = True
    if inside[c]:
        out_band[c] = True


# ---------------------------------------------------------------------------
# Windowed-sinc smoothing (Taubin, Zhang and Golub, "Optimal Surface Smoothing as Filter Design")
# ---------------------------------------------------------------------------

# A vertex's stencil class: it does not move under the Laplacian, averages its whole 1-ring, or
# averages its two neighbours along the rim.
STENCIL_FIXED = wp.int32(0)
STENCIL_RING = wp.int32(1)
STENCIL_RIM = wp.int32(2)
# A vertex with this many incident face corners (``2 * 255`` incident directed edges) is held
# fixed: VTK's bound on a stencil's size.
STENCIL_MAX_CORNERS = wp.int32(255)


@wp.kernel
def tally_stencil_edges(
    edges: wp.array2d[wp.int32],
    uses: wp.array[wp.int32],
    crowded_slides: wp.int32,
    out_uses: wp.array[wp.int32],
    out_rim_counts: wp.array[wp.int32],
    out_crowded_counts: wp.array[wp.int32],
    out_rim_pairs: wp.array[wp.vec2i],
) -> None:
    # Per unique edge, into both endpoints: the face corners it carries (``out_uses``, twice a
    # vertex's incident faces), whether it is a rim edge (one face; the first two land in
    # ``out_rim_pairs``, and a third makes the vertex fixed whatever they hold) and whether it is
    # crowded (three or more faces). With ``crowded_slides`` a crowded edge also takes a slot in the
    # pair and in ``out_rim_counts``, which then counts both kinds (``classify_stencil_vertices``).
    # Integer atomics; every output arrives zeroed.
    e = wp.int32(wp.tid())
    m = uses[e]
    for side in range(2):
        v = edges[e, side]
        other = edges[e, 1 - side]
        wp.atomic_add(out_uses, v, m)
        if m > 2:
            wp.atomic_add(out_crowded_counts, v, 1)
        if m == 1 or (m > 2 and crowded_slides != 0):
            slot = wp.atomic_add(out_rim_counts, v, 1)
            if slot < 2:
                out_rim_pairs[v][slot] = other


@wp.kernel
def classify_stencil_vertices(
    vertices: wp.array[wp.vec3],
    uses: wp.array[wp.int32],
    rim_counts: wp.array[wp.int32],
    crowded_counts: wp.array[wp.int32],
    rim_pairs: wp.array[wp.vec2i],
    rim_smoothing: wp.int32,
    crowded_slides: wp.int32,
    cos_edge_angle: wp.float64,
    out_classes: wp.array[wp.int32],
) -> None:
    # VTK's stencil analyses without feature edges. They differ by ``crowded_slides`` alone.
    # Off, ``vtkWindowedSincPolyDataFilter``'s (``BuildO1Stencil`` with rim smoothing,
    # ``BuildO2Stencil`` without): an unreferenced vertex, a hub of ``STENCIL_MAX_CORNERS`` faces
    # or more, and any vertex on a crowded edge are fixed; a vertex with no rim edge averages its
    # ring; one with exactly two averages them, unless the rim turns there by more than the edge
    # angle; any other rim count is fixed. On, ``vtkSmoothPolyDataFilter``'s: a crowded edge is a
    # feature edge, counted with the rim edges (``rim_counts`` holds both), so a vertex on two of
    # them slides along them under the same turn test; rim smoothing off fixes only a vertex with a
    # rim edge among them, and there is no hub bound.
    v = wp.int32(wp.tid())
    stencil = STENCIL_FIXED
    special = rim_counts[v]
    crowded = crowded_counts[v]
    if crowded_slides != 0:
        rims = special - crowded
        fits = uses[v] > 0
    else:
        rims = special
        fits = uses[v] > 0 and uses[v] < 2 * STENCIL_MAX_CORNERS and crowded == 0
    if fits:
        if special == 0:
            stencil = STENCIL_RING
        elif special == 2 and (rim_smoothing != 0 or rims == 0):
            # A rim stencil where the path through the pair turns at ``v`` by at most the edge
            # angle, symmetric in the pair's order. A zero-length edge normalizes to zero and is
            # fixed, as VTK's ``vtkMath::Normalize`` leaves it.
            pair = rim_pairs[v]
            p = wp.vec3d(vertices[v])
            incoming = wp.normalize(p - wp.vec3d(vertices[pair[0]]))
            outgoing = wp.normalize(wp.vec3d(vertices[pair[1]]) - p)
            stencil = wp.where(
                wp.dot(incoming, outgoing) >= cos_edge_angle, STENCIL_RIM, STENCIL_FIXED
            )
    out_classes[v] = stencil


@wp.func
def stencil_laplacian(
    x: wp.array[wp.vec3d],
    v: wp.int32,
    neighbors: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    classes: wp.array[wp.int32],
    rim_pairs: wp.array[wp.vec2i],
) -> wp.vec3d:
    # The negative umbrella Laplacian ``x_v - mean(x_stencil)``, each term divided by the stencil
    # size before the sum as VTK forms it; zero at a fixed vertex. A ring stencil reads the
    # vertex's unique neighbours, a rim stencil its two rim neighbours (a two-term sum, so the order
    # the pair was written in does not round differently).
    delta = wp.vec3d()
    stencil = classes[v]
    if stencil == STENCIL_RING:
        start = offsets[v]
        count = offsets[v + 1] - start
        scale = wp.float64(1.0) / wp.float64(count)
        end = start + count
        if device_is_cpu() != 0:
            for k in range(count):
                delta += (x[v] - x[neighbors[start + k]]) * scale
        else:
            # Four entries a step (``array.row_chunk_entries``), the gathers in flight together;
            # the terms still add in ring order.
            xv = x[v]
            for k in range(start, end, 4):
                ring = row_chunk_entries(neighbors, k, end)
                x0 = x[ring[0]]
                x1 = x[ring[1]]
                x2 = x[ring[2]]
                x3 = x[ring[3]]
                delta += (xv - x0) * scale
                if k + 1 < end:
                    delta += (xv - x1) * scale
                if k + 2 < end:
                    delta += (xv - x2) * scale
                if k + 3 < end:
                    delta += (xv - x3) * scale
    elif stencil == STENCIL_RIM:
        pair = rim_pairs[v]
        delta = (x[v] - x[pair[0]]) * wp.float64(0.5) + (x[v] - x[pair[1]]) * wp.float64(0.5)
    return delta


@wp.kernel
def windowed_sinc_first_pass(
    x0: wp.array[wp.vec3d],
    neighbors: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    classes: wp.array[wp.int32],
    rim_pairs: wp.array[wp.vec2i],
    c0: wp.float64,
    c1: wp.float64,
    out_x1: wp.array[wp.vec3d],
    out_sum: wp.array[wp.vec3d],
) -> None:
    # The Chebyshev recursion's second term ``x1 = x0 - L x0 / 2`` and the filtered sum
    # ``c0 x0 + c1 x1``; ``windowed_sinc_pass`` is every later term, and the two differ by that
    # recurrence and by setting the sum rather than adding to it.
    v = wp.int32(wp.tid())
    x1 = x0[v] - stencil_laplacian(x0, v, neighbors, offsets, classes, rim_pairs) * wp.float64(0.5)
    out_x1[v] = x1
    out_sum[v] = x0[v] * c0 + x1 * c1


@wp.kernel
def windowed_sinc_pass(
    x0: wp.array[wp.vec3d],
    x1: wp.array[wp.vec3d],
    neighbors: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    classes: wp.array[wp.int32],
    rim_pairs: wp.array[wp.vec2i],
    c: wp.float64,
    out_x2: wp.array[wp.vec3d],
    out_sum: wp.array[wp.vec3d],
) -> None:
    # One later term of the recursion, ``x2 = 2 x1 - x0 - L x1``, added into the filtered sum with
    # its coefficient.
    v = wp.int32(wp.tid())
    delta = stencil_laplacian(x1, v, neighbors, offsets, classes, rim_pairs)
    x2 = x1[v] - x0[v] + x1[v] - delta
    out_x2[v] = x2
    out_sum[v] = out_sum[v] + x2 * c


# ---------------------------------------------------------------------------
# In-place (Gauss-Seidel) umbrella smoothing: VTK's ``vtkSmoothPolyDataFilter``
# ---------------------------------------------------------------------------
#
# Each sweep moves the vertices in index order, each by ``factor`` toward the mean of its stencil
# as it stands, so a vertex reads its lower-numbered neighbours already moved this sweep and its
# higher-numbered ones as the last sweep left them. ``gauss_seidel_sweeps`` runs that order on one
# thread (the CPU device); ``gauss_seidel_wave`` runs it as a dataflow wavefront, one launch a
# wave, and computes the same values bit for bit, since every update reads the same versions of the
# same positions. The two kernels differ only by the schedule; the update is ``relax_in_place``.


@wp.func
def relax_in_place(
    x: wp.array[wp.vec3d],
    v: wp.int32,
    factor: wp.float64,
    neighbors: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    classes: wp.array[wp.int32],
    rim_pairs: wp.array[wp.vec2i],
) -> None:
    # ``x_v += factor (mean(x_stencil) - x_v)``, read from and written to the live buffer.
    x[v] = x[v] - stencil_laplacian(x, v, neighbors, offsets, classes, rim_pairs) * factor


@wp.kernel
def gauss_seidel_sweeps(
    x: wp.array[wp.vec3d],
    neighbors: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    classes: wp.array[wp.int32],
    rim_pairs: wp.array[wp.vec2i],
    factor: wp.float64,
    sweeps: wp.int32,
) -> None:
    # Every sweep on one thread (``dim=1``), in index order.
    n = x.shape[0]
    for _sweep in range(sweeps):
        for v in range(n):
            if classes[v] != STENCIL_FIXED:
                relax_in_place(x, v, factor, neighbors, offsets, classes, rim_pairs)


@wp.kernel
def gauss_seidel_wave_start(
    classes: wp.array[wp.int32],
    sweeps: wp.int32,
    out_counts: wp.array[wp.int32],
    out_done: wp.array[wp.int32],
) -> None:
    # Each vertex's completed sweep count before the first wave, and no wave run in the trailing
    # slot: a fixed vertex never moves, so it starts done and is counted into ``out_done`` (arrives
    # zeroed), which reaches ``n`` when the last vertex finishes its last sweep.
    v = wp.int32(wp.tid())
    if classes[v] == STENCIL_FIXED:
        out_counts[v] = sweeps
        append_slot(out_done, 0)
    else:
        out_counts[v] = 0
    if v == 0:
        out_counts[classes.shape[0]] = 0


@wp.func
def gauss_seidel_blocks(
    u: wp.int32, v: wp.int32, c: wp.int32, classes: wp.array[wp.int32], counts: wp.array[wp.int32]
) -> wp.int32:
    # 1 when moving neighbour ``u`` keeps vertex ``v``, ``c`` sweeps done, from its next sweep: it
    # has not yet completed ``c + 1`` (numbered below ``v``) or exactly ``c`` (above). A fixed
    # neighbour never blocks.
    if classes[u] == STENCIL_FIXED:
        return 0
    want = wp.where(u < v, c + 1, c)
    return wp.where(counts[u] != want, wp.int32(1), wp.int32(0))


@wp.func
def gauss_seidel_wave_vertex(
    x: wp.array[wp.vec3d],
    counts: wp.array[wp.int32],
    neighbors: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    classes: wp.array[wp.int32],
    rim_pairs: wp.array[wp.vec2i],
    factor: wp.float64,
    sweeps: wp.int32,
    out_done: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    v: wp.int32,
) -> wp.int32:
    # One wave at vertex ``v``. A vertex that has completed ``c`` sweeps runs sweep ``c + 1`` once
    # every moving 1-ring neighbour numbered below it has completed ``c + 1`` and every one above
    # it exactly ``c``: the versions the serial order reads, and the only ones a neighbour can hold
    # without waiting on this vertex. Two neighbours are never both ready (each condition
    # contradicts the other's), so a ready vertex reads positions no thread writes in this launch;
    # the counts are read from ``counts`` and written to ``out_counts`` for the same reason. A fixed
    # neighbour is never written and is skipped. A vertex finishing its last sweep is counted into
    # ``out_done[0]``; once every vertex has, a wave changes nothing, so the caller may overrun the
    # fixpoint. Returns the count slot this vertex took, -1 when it took none.
    slot = wp.int32(-1)
    c = counts[v]
    if c < sweeps:
        ready = wp.int32(1)
        start = offsets[v]
        stop = offsets[v + 1]
        if device_is_cpu() != 0:
            for k in range(start, stop):
                if gauss_seidel_blocks(neighbors[k], v, c, classes, counts) != 0:
                    ready = 0
                    break
        else:
            # Four neighbours a step (``array.row_chunk_entries``), their class and count loads in
            # flight together; any blocker of a step ends the walk after it.
            for k in range(start, stop, 4):
                ring = row_chunk_entries(neighbors, k, stop)
                for s in range(4):
                    if k + s < stop and gauss_seidel_blocks(ring[s], v, c, classes, counts) != 0:
                        ready = 0
                if ready == 0:
                    break
        if ready != 0:
            relax_in_place(x, v, factor, neighbors, offsets, classes, rim_pairs)
            c += 1
            if c == sweeps:
                slot = append_slot(out_done, 0)
    out_counts[v] = c
    return slot


@wp.kernel
def gauss_seidel_wave(
    x: wp.array[wp.vec3d],
    counts: wp.array[wp.int32],
    neighbors: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    classes: wp.array[wp.int32],
    rim_pairs: wp.array[wp.vec2i],
    factor: wp.float64,
    sweeps: wp.int32,
    out_done: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # One wave over every vertex (``gauss_seidel_wave_vertex``).
    v = wp.int32(wp.tid())
    gauss_seidel_wave_vertex(
        x, counts, neighbors, offsets, classes, rim_pairs, factor, sweeps, out_done, out_counts, v
    )


@wp.kernel
def gauss_seidel_wave_counted(
    x: wp.array[wp.vec3d],
    counts: wp.array[wp.int32],
    neighbors: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    classes: wp.array[wp.int32],
    rim_pairs: wp.array[wp.vec2i],
    factor: wp.float64,
    sweeps: wp.int32,
    out_done: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # ``gauss_seidel_wave``, also recording the schedule's length, which depends on the stencil and
    # ``sweeps`` alone, never on the positions. The counts' trailing slot is the waves run before
    # this one, advanced by thread 0 into ``out_counts`` (read from ``counts``, so no thread reads a
    # slot written in this launch); the vertex taking the last count writes it plus one to
    # ``out_done[1]``. A separate kernel because the bookkeeping cost the plain wave 5-9 % of its
    # device time on dragon even where unused.
    v = wp.int32(wp.tid())
    n = out_counts.shape[0] - 1
    if v == 0:
        out_counts[n] = counts[n] + 1
    slot = gauss_seidel_wave_vertex(
        x, counts, neighbors, offsets, classes, rim_pairs, factor, sweeps, out_done, out_counts, v
    )
    if slot == n - 1:
        out_done[1] = counts[n] + 1


# The concrete handles of the generic pass kernels above, keyed by the dtype of the positions read
# and of the positions written (``humphrey_*``: the one generic side; ``EDGE_COTAN_ADD``: the
# accumulator's); see
# [`OverloadTable`][ordito.kernels.array.OverloadTable]. Filled in by ``_register_overloads``.
EDGE_COTAN_ADD: OverloadTable
DIFFUSE_VEC3_PASS: OverloadTable
UMBRELLA_DIFFUSE_PASS: OverloadTable
FACE_WEIGHTED_PASS: OverloadTable
SHARPEN_PASS: OverloadTable
GRAPH_SHARPEN_PASS: OverloadTable
NEIGHBORHOOD_AVERAGE_PASS: OverloadTable
CORNER_CROSS_NORMALS: OverloadTable
SMOOTH_FACE_NORMALS_MESHLAB: OverloadTable
FIT_VERTICES_TO_NORMALS: OverloadTable
SMOOTH_FACE_NORMALS_MESHLAB_SERIAL: OverloadTable
FIT_VERTICES_TO_NORMALS_SERIAL: OverloadTable
HUMPHREY_RESIDUAL_PASS: OverloadTable
HUMPHREY_UPDATE_PASS: OverloadTable
MUT_DIF_ADIL_PASS: OverloadTable
MUT_DIF_STEP_SCALED: OverloadTable
IMPLICIT_LAPLACIAN_STEP: OverloadTable
IMPLICIT_LAPLACIAN_STEP_LONG_ROWS: OverloadTable
IMPLICIT_LAPLACIAN_STEPS_SERIAL: OverloadTable


def _register_overloads() -> None:
    """Instantiate every concrete overload of this module's generic kernels."""
    global EDGE_COTAN_ADD
    global \
        DIFFUSE_VEC3_PASS, \
        UMBRELLA_DIFFUSE_PASS, \
        NEIGHBORHOOD_AVERAGE_PASS, \
        HUMPHREY_RESIDUAL_PASS
    global FACE_WEIGHTED_PASS
    global HUMPHREY_UPDATE_PASS, SHARPEN_PASS, GRAPH_SHARPEN_PASS, MUT_DIF_ADIL_PASS
    global MUT_DIF_STEP_SCALED
    global \
        IMPLICIT_LAPLACIAN_STEP, \
        IMPLICIT_LAPLACIAN_STEP_LONG_ROWS, \
        IMPLICIT_LAPLACIAN_STEPS_SERIAL
    global CORNER_CROSS_NORMALS, SMOOTH_FACE_NORMALS_MESHLAB, FIT_VERTICES_TO_NORMALS
    global SMOOTH_FACE_NORMALS_MESHLAB_SERIAL, FIT_VERTICES_TO_NORMALS_SERIAL
    vectors = (wp.vec3, wp.vec3d)
    scalars = {wp.vec3: wp.float32, wp.vec3d: wp.float64}
    indices = wp.array[wp.int32]
    EDGE_COTAN_ADD = OverloadTable(
        edge_cotan_add,
        {
            dtype: [wp.array[wp.vec3], indices, indices, wp.array[dtype]]
            for dtype in (wp.float32, wp.float64)
        },
    )
    CORNER_CROSS_NORMALS = OverloadTable(
        corner_cross_normals, {vec: [wp.array[vec], indices, wp.array[vec]] for vec in (wp.vec3d,)}
    )
    SMOOTH_FACE_NORMALS_MESHLAB = OverloadTable(
        smooth_face_normals_meshlab,
        {
            vec: [
                wp.array[vec],
                wp.array[wp.float32],
                indices,
                indices,
                indices,
                scalars[vec],
                wp.array[vec],
            ]
            for vec in (wp.vec3d,)
        },
    )
    FIT_VERTICES_TO_NORMALS = OverloadTable(
        fit_vertices_to_normals,
        {
            vec: [wp.array[vec], indices, wp.array[vec], indices, indices, wp.array[vec]]
            for vec in vectors
        },
    )
    SMOOTH_FACE_NORMALS_MESHLAB_SERIAL = OverloadTable(
        smooth_face_normals_meshlab_serial,
        {
            vec: [
                wp.array[vec],
                indices,
                indices,
                indices,
                scalars[vec],
                wp.int32,
                wp.array[vec],
                wp.array[vec],
            ]
            for vec in (wp.vec3d,)
        },
    )
    FIT_VERTICES_TO_NORMALS_SERIAL = OverloadTable(
        fit_vertices_to_normals_serial,
        {
            vec: [
                wp.array[vec],
                indices,
                wp.array[vec],
                indices,
                indices,
                wp.int32,
                wp.array[vec],
                wp.array[vec],
            ]
            for vec in vectors
        },
    )
    rows = [wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.float32]]
    IMPLICIT_LAPLACIAN_STEP = OverloadTable(
        implicit_laplacian_step,
        {
            (rhs, x): [*rows, wp.float64, wp.array[rhs], wp.array[x], wp.array[wp.vec3d]]
            for rhs, x in ((wp.vec3, wp.vec3), (wp.vec3, wp.vec3d), (wp.vec3d, wp.vec3d))
        },
    )
    IMPLICIT_LAPLACIAN_STEP_LONG_ROWS = OverloadTable(
        implicit_laplacian_step_long_rows,
        {
            (rhs, x): [*rows, wp.float64, wp.array[rhs], wp.array[x], wp.array[wp.vec3d]]
            for rhs, x in ((wp.vec3, wp.vec3), (wp.vec3, wp.vec3d), (wp.vec3d, wp.vec3d))
        },
    )
    IMPLICIT_LAPLACIAN_STEPS_SERIAL = OverloadTable(
        implicit_laplacian_steps_serial,
        {
            rhs: [*rows, wp.float64, wp.int32, wp.array[rhs], *([wp.array[wp.vec3d]] * 3)]
            for rhs in vectors
        },
    )
    MUT_DIF_ADIL_PASS = OverloadTable(
        mut_dif_adil_pass,
        {
            src: [
                *rows,
                wp.array[src],
                wp.array[wp.vec3],
                wp.int32,
                wp.array[wp.vec3d],
                wp.array[wp.float64],
            ]
            for src in vectors
        },
    )
    MUT_DIF_STEP_SCALED = OverloadTable(
        mut_dif_step_scaled,
        {
            (src, dst): [
                wp.array[src],
                wp.array[wp.vec3d],
                wp.array[wp.float64],
                wp.float64,
                wp.float64,
                wp.array[wp.vec3],
                wp.array[wp.float32],
                wp.array[dst],
                wp.array[wp.vec3d],
                wp.array[wp.float64],
            ]
            for src in vectors
            for dst in vectors
        },
    )
    DIFFUSE_VEC3_PASS = OverloadTable(
        diffuse_vec3_pass,
        {
            (src, dst): [*rows, wp.array[src], wp.float64, wp.array[dst]]
            for src in vectors
            for dst in vectors
        },
    )
    UMBRELLA_DIFFUSE_PASS = OverloadTable(
        umbrella_diffuse_pass,
        {
            (src, dst): [
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[wp.uint64],
                wp.int32,
                wp.array[src],
                wp.int32,
                wp.int32,
                wp.array[wp.float32],
                wp.float64,
                wp.array[dst],
            ]
            for src in vectors
            for dst in vectors
        },
    )
    FACE_WEIGHTED_PASS = OverloadTable(
        face_weighted_pass,
        {src: [indices, indices, wp.array[src], wp.array[wp.vec3d]] for src in vectors},
    )
    SHARPEN_PASS = OverloadTable(
        sharpen_pass,
        {
            src: [
                *rows,
                wp.array[src],
                wp.float64,
                wp.array[wp.vec3],
                wp.float32,
                wp.float32,
                wp.array[wp.vec3],
            ]
            for src in vectors
        },
    )
    GRAPH_SHARPEN_PASS = OverloadTable(
        graph_sharpen_pass,
        {
            (src, dst): [*rows, wp.array[src], wp.float64, wp.array[dst]]
            for src in vectors
            for dst in vectors
        },
    )
    NEIGHBORHOOD_AVERAGE_PASS = OverloadTable(
        neighborhood_average_pass,
        {(src, dst): [*rows, wp.array[src], wp.array[dst]] for src in vectors for dst in vectors},
    )
    HUMPHREY_RESIDUAL_PASS = OverloadTable(
        humphrey_residual_pass,
        {
            src: [
                *rows,
                wp.array[src],
                wp.array[wp.vec3],
                wp.float64,
                wp.array[wp.vec3d],
                wp.array[wp.vec3d],
            ]
            for src in vectors
        },
    )
    HUMPHREY_UPDATE_PASS = OverloadTable(
        humphrey_update_pass,
        {
            dst: [
                *rows,
                wp.array[wp.vec3d],
                wp.array[wp.vec3d],
                wp.float64,
                wp.float64,
                wp.array[dst],
            ]
            for dst in vectors
        },
    )


_register_overloads()


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (TILE_1D,))


_declare_block_dims()


def _declare_map_kernels() -> None:
    """Declare at import the ``wp.map`` signatures of ops reached at more than one signature."""
    dense = map_probe
    declare_map_signatures(
        [
            (region_step_weight, (dense(wp.bool),), wp.float32),
            (region_step_weight, (dense(wp.float32),), wp.float32),
        ]
    )


_declare_map_kernels()


@declare_lazy_kernels
def _declare_lazy_map_kernels() -> None:
    """Declare the ``wp.map`` signatures this module's ops are reached at, each its own module."""
    dense = map_probe
    declare_map_signatures([(band_pins, (dense(wp.bool), dense(wp.bool)), (wp.bool, wp.float64))])
