from typing import Any

import warp as wp
from warp.geometry import IsoSurfaceMarchingCubes

from ordito.constants import FLOAT32_INF_CONSTANT, TOLERANCE_MERGE, TOLERANCE_MERGE_CONSTANT
from ordito.kernels import array as kernel_array
from ordito.kernels.algorithms.packed_tree import packed_tree_closest_alone, searched_position
from ordito.kernels.array import (
    CURVE_HILBERT,
    OverloadTable,
    append_slot,
    bit_rank,
    lattice_position,
    nth_bit_position,
    point_curve_code,
    ravel_index,
    splitmix64_finalize,
    store_counted_ballot_bit,
    unravel_index,
    walk_item,
)
from ordito.kernels.halfedge import halfedge_endpoints, mate_halfedge
from ordito.kernels.normals import accumulated_row_normal
from ordito.kernels.proximity import (
    RUN_FACES,
    closest_face_by,
    closest_offset_d,
    closest_point_query,
    closest_point_query_within,
    lattice_walk_point,
    nearest_distance_in_runs,
)
from ordito.kernels.reduce import GroupSumPass, block_max
from ordito.kernels.triangles import corner_triple, face_vertices


def lattice_edge_margin(spacing: float) -> float:
    """
    ``levelset.marching_cubes``' ``edge_margin`` for a lattice of the given node ``spacing``.

    A margin ``m`` bounds every triangle's altitudes below by about ``0.7 * m`` lattice spacings
    (the worst triangle of the case table at ``m = 0.1``), and ``face_nondegenerate_mask`` rejects
    an altitude under ``TOLERANCE_MERGE``, an absolute length. So the margin is the smallest of
    ``1e-3`` of an edge and what clears that tolerance sixteen-fold, capped at ``0.1``: a vertex
    moves at most a thousandth of a cell at every ordinary scale. Host-side; shared by every
    extraction that keeps its vertices off the lattice nodes (``levelset.offset_mesh``, the
    Poisson extractions, ``reconstruction.resample_uniform``).
    """
    return min(0.1, max(1e-3, 16.0 * TOLERANCE_MERGE / spacing))


wp.set_module_options({"enable_backward": False})

# ---------------------------------------------------------------------------------------------
# Signed-distance level sets on a corner lattice, signed by the generalized winding number.
#
# ``signed_distance_level_set``'s winding path reproduces, bit for bit, the surface the dense
# lattice of ``proximity.signed_distance_on_mesh(sign_mode="winding")`` values extracts, without
# evaluating that field everywhere:
#
# * **Distance in a band.** Marching cubes reads a node's value only where an edge from it crosses
#   ``iso``, and both ends of such an edge lie within one cell diagonal of the level; everywhere
#   else only the node's side of ``iso`` matters. So the closest-point search is capped at
#   ``|iso|`` plus a cell diagonal and a miss is stored as that cap, on the node's own side.
#   Under the cap the search visits a subset of the uncapped search's nodes in the same order, and
#   its strict ``<`` keeps the first of equal distances, so a hit is the uncapped answer bit for
#   bit. A field signed by the winding number of an open surface can change sign away from the
#   surface, so a capped node can still end a crossing edge; ``resolve_crossing_endpoints``
#   re-queries exactly those uncapped.
# * **Sign from the lattice.** For a closed 2-chain the winding number is an integer: the signed
#   count of crossings of a ray. An open mesh M is closed by the cone K over its boundary 1-chain
#   (from one boundary vertex per boundary component), and w(M) = w(M - K) + w(K): the first term
#   counts crossings along each lattice column, rasterising every triangle of M and of K onto the
#   columns, the second sums the solid angles of the few cone triangles. That is the exact winding
#   number, where Warp's own (``mesh_query_point_sign_winding_number``) is a Barnes-Hut
#   approximation of it, so the two agree except where the exact value is close to 1/2 or the
#   lattice's own evaluation is in doubt (a crossing within rounding of a node, a node on a cone
#   triangle, the two column directions disagreeing, a node within rounding of the surface). Those
#   nodes are *undecided*: they are summed exactly with Warp's per-triangle solid angle, and a node
#   still within ``delta`` of 1/2 takes Warp's own sign.
#
# Measured (CUDA, every node of lattices at 64-256 cells across the scan meshes and the test
# fixtures): Warp's approximation stays within 1e-3 of the exact winding number on an open
# hemisphere and within 0.02 on the scan meshes, which is the margin
# (``proximity.WINDING_DOUBT``). Without the on-cone test a hemisphere opening along y (its cone
# edge-on to both column directions) diverges; a flag for triangles whose projection is a sliver was
# built and never changed a surface over 324 fixture and tilted-box configurations once the two
# column directions are compared, so it was dropped.
# ---------------------------------------------------------------------------------------------

# A rasterised crossing within this many cells (along its column) of a node leaves that node's
# integer winding in doubt.
AMBIGUOUS_CROSSING = wp.float32(1.0e-3)
# Cone components seen from farther than this many bounding radii are bounded rather than summed.
CONE_NEAR_RADII = wp.float32(4.0)
# A nearer component is bounded too while the nearer components' bounds, its own included, stay
# within this (in component order; every other one is summed). Under ``1/2 - delta`` of margin it
# leaves a node far from 1/2 decided, and keeps the node more than 1.15 radii from such a cone, so
# not on it.
CONE_NEAR_ALLOWANCE = wp.float32(0.15)
# Components per group when a mesh has many (``levelset._CONE_GROUPS_FROM``): sorted along a
# Hilbert curve by apex, each run of this many is one group, bounded at once from far enough.
CONE_GROUP_SIZE = 32
INV_FOUR_PI = wp.float32(0.07957747154594767)


@wp.func
def halfedge_orientation(faces: wp.array[wp.int32], h: wp.int32) -> wp.int32:
    # +1 for a halfedge running from its lower vertex index to its higher, -1 the other way, 0 for
    # a degenerate one: its cone triangle would be degenerate too and contributes nothing.
    origin, destination = halfedge_endpoints(faces, h)
    orientation = wp.int32(0)
    if origin < destination:
        orientation = 1
    elif origin > destination:
        orientation = -1
    return orientation


@wp.kernel
def boundary_chain_multiplicity(
    faces: wp.array[wp.int32], mates: wp.array[wp.int32], out_net: wp.array[wp.int32]
) -> None:
    # The boundary 1-chain of the faces: per undirected edge, the net number of times its halfedges
    # run from its lower vertex to its higher, stored at one representative halfedge (the edge's own
    # halfedge when alone, the lower of a pair, the lowest of a run of three or more, which
    # ``halfedge.halfedge_mates`` encodes as ``-2 - lowest``). ``out_net`` arrives zeroed.
    h = wp.int32(wp.tid())
    mate = mates[h]
    if mate == -1:
        out_net[h] = halfedge_orientation(faces, h)
    elif mate >= 0:
        if h < mate:
            out_net[h] = halfedge_orientation(faces, h) + halfedge_orientation(faces, mate)
    else:
        wp.atomic_add(out_net, mate_halfedge(mate), halfedge_orientation(faces, h))


@wp.kernel
def boundary_chain_counts(net: wp.array[wp.int32], out_counts: wp.array[wp.int32]) -> None:
    h = wp.int32(wp.tid())
    out_counts[h] = wp.abs(net[h])


@wp.kernel
def emit_boundary_chain(
    faces: wp.array[wp.int32],
    net: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    out_chain: wp.array2d[wp.int32],
) -> None:
    # Each boundary edge as many times as its multiplicity, directed the way its net runs.
    h = wp.int32(wp.tid())
    multiplicity = net[h]
    if multiplicity == 0:
        return
    origin, destination = halfedge_endpoints(faces, h)
    low = wp.min(origin, destination)
    high = wp.max(origin, destination)
    start = wp.where(multiplicity > 0, low, high)
    end = wp.where(multiplicity > 0, high, low)
    base = offsets[h]
    for t in range(wp.abs(multiplicity)):
        out_chain[base + t, 0] = start
        out_chain[base + t, 1] = end


@wp.kernel
def cone_component_keys(
    chain: wp.array2d[wp.int32],
    labels: wp.array[wp.int32],
    out_keys: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # A chain edge's boundary component, named by its smallest vertex: the cone's apex. Written
    # with the identity payload into the leading halves of the radix sort's double-width buffers.
    e = wp.int32(wp.tid())
    out_keys[e] = labels[chain[e, 0]]
    out_order[e] = e


@wp.kernel
def cone_bounds(
    vertices: wp.array[wp.vec3],
    chain: wp.array2d[wp.int32],
    order: wp.array[wp.int32],
    sorted_keys: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    out_radius: wp.array[wp.float32],
) -> None:
    # A ball around each component's apex holding its whole cone (the convex hull of the apex and
    # the component's boundary vertices), for the far-field bound in ``cone_winding``. Inflated by
    # a rounding margin so the bound stays one. A block a component, its lanes striding the
    # component's edges (one lane on the CPU); a maximum is the same in any order. Components
    # are few, and a thread walking each long rim alone cost 0.04x of the call on ``rim_short``.
    c, lane = wp.tid()
    apex = vertices[sorted_keys[starts[c]]]
    radius = wp.float32(0.0)
    for t in range(starts[c] + lane, starts[c + 1], wp.block_dim()):
        e = order[t]
        radius = wp.max(radius, wp.length(vertices[chain[e, 0]] - apex))
        radius = wp.max(radius, wp.length(vertices[chain[e, 1]] - apex))
    radius = block_max(radius)
    if lane == 0:
        out_radius[c] = radius * 1.001 + 1.0e-30


@wp.kernel
def cone_group_keys(
    vertices: wp.array[wp.vec3],
    sorted_keys: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    lower: wp.vec3,
    inv_extent: wp.vec3,
    out_keys: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # Each component's apex on a Hilbert curve over the lattice, with the identity payload, into the
    # leading halves of the radix sort's double-width buffers: consecutive components in the sorted
    # order are near each other, so a run of them is a compact group.
    c = wp.int32(wp.tid())
    out_keys[c] = point_curve_code(
        vertices[sorted_keys[starts[c]]], lower, inv_extent, CURVE_HILBERT
    )
    out_order[c] = c


@wp.kernel
def cone_group_spheres(
    vertices: wp.array[wp.vec3],
    sorted_keys: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    radius: wp.array[wp.float32],
    members: wp.array[wp.int32],
    out_spheres: wp.array[wp.vec4],
    out_terms: wp.array[wp.vec2],
) -> None:
    # Group ``g``'s members ``members[g * CONE_GROUP_SIZE:]``: a sphere holding every member's
    # apex (centre, radius) and the members' summed squared and largest cone radii, the terms of
    # ``cone_group_bound``. Inflated by a rounding margin so the bound stays one.
    g = wp.int32(wp.tid())
    first = g * CONE_GROUP_SIZE
    last = wp.min(first + CONE_GROUP_SIZE, members.shape[0])
    low = vertices[sorted_keys[starts[members[first]]]]
    high = low
    for t in range(first + 1, last):
        apex = vertices[sorted_keys[starts[members[t]]]]
        low = wp.min(low, apex)
        high = wp.max(high, apex)
    centre = 0.5 * (low + high)
    reach = wp.float32(0.0)
    squares = wp.float32(0.0)
    largest = wp.float32(0.0)
    for t in range(first, last):
        component = members[t]
        reach = wp.max(reach, wp.length(vertices[sorted_keys[starts[component]]] - centre))
        squares = squares + radius[component] * radius[component]
        largest = wp.max(largest, radius[component])
    out_spheres[g] = wp.vec4(centre[0], centre[1], centre[2], reach * 1.001 + 1.0e-30)
    out_terms[g] = wp.vec2(squares * 1.001, largest)


@wp.func
def lattice_coordinates(p: wp.vec3, lower: wp.vec3, inv_step: wp.vec3, axis: wp.int32) -> wp.vec3:
    # A world point in lattice index units, permuted so the column direction is the last
    # component: axis 0 runs columns along z, axis 1 along x.
    q = wp.cw_mul(p - lower, inv_step)
    return wp.where(axis == 0, q, wp.vec3(q[1], q[2], q[0]))


@wp.func
def lattice_node(u: wp.int32, v: wp.int32, w: wp.int32, axis: wp.int32) -> wp.vec3i:
    # The natural ``(i, j, k)`` of the node at column ``(u, v)``, height ``w``.
    return wp.where(axis == 0, wp.vec3i(u, v, w), wp.vec3i(w, u, v))


@wp.func
def precedes(a: wp.vec3, b: wp.vec3, ia: wp.int32, ib: wp.int32) -> wp.bool:
    # A canonical endpoint order by position, the index only breaking an exact tie, so the two faces
    # sharing an edge -- and coincident duplicate vertices -- evaluate it identically.
    result = ia < ib
    if a[2] != b[2]:
        result = a[2] < b[2]
    if a[1] != b[1]:
        result = a[1] < b[1]
    if a[0] != b[0]:
        result = a[0] < b[0]
    return result


@wp.func
def edge_function(low: wp.vec2, high: wp.vec2, x: wp.float32, y: wp.float32) -> wp.float32:
    # Side of the column ``(x, y)`` relative to the canonical edge ``low -> high``. A column exactly
    # on the edge is pushed along one fixed generic direction (simulation of simplicity), so every
    # face sharing the edge decides it the same way and a column through an edge or a vertex
    # crosses the closed chain exactly once per sheet.
    dx = high[0] - low[0]
    dy = high[1] - low[1]
    side = dx * (y - low[1]) - dy * (x - low[0])
    if side == 0.0:
        side = dx * 0.7548776662466927 - dy * 0.5698402909980532
        if side == 0.0:
            side = wp.where(dx > 0.0 or (dx == 0.0 and dy > 0.0), 1.0, -1.0)
    return side


@wp.func
def directed_edge_function(
    ia: wp.int32,
    ib: wp.int32,
    pa: wp.vec3,
    pb: wp.vec3,
    a: wp.vec3,
    b: wp.vec3,
    x: wp.float32,
    y: wp.float32,
) -> wp.float32:
    a2 = wp.vec2(a[0], a[1])
    b2 = wp.vec2(b[0], b[1])
    return wp.where(
        precedes(pa, pb, ia, ib), edge_function(a2, b2, x, y), -edge_function(b2, a2, x, y)
    )


@wp.func
def lattice_clamp(x: wp.float32, n: wp.int32) -> wp.float32:
    # A lattice coordinate along an axis of ``n`` nodes, clamped to ``[-1, n]``: every rounding of
    # it then fits ``int32``, and lands outside ``[0, n - 1]`` exactly when the unclamped one does.
    return wp.clamp(x, -1.0, wp.float32(n))


@wp.func
def rasterize_crossings(
    ia: wp.int32,
    ib: wp.int32,
    ic: wp.int32,
    pa: wp.vec3,
    pb: wp.vec3,
    pc: wp.vec3,
    weight: wp.int32,
    lower: wp.vec3,
    inv_step: wp.vec3,
    axis: wp.int32,
    crossings: wp.array4d[wp.int32],
    ambiguous: wp.array3d[wp.int32],
) -> None:
    # Every column through the triangle's projection gets its signed crossing at the highest node
    # below it, so a suffix sum along the column (``column_suffix_sums``) is, at each node, the
    # signed count of crossings above it. The sign is the projected orientation, so a closed,
    # outward-wound surface counts 1 inside and 0 outside. ``crossings[axis]`` holds the counts of
    # the columns along ``axis``.
    n_u = wp.where(axis == 0, crossings.shape[1], crossings.shape[2])
    n_v = wp.where(axis == 0, crossings.shape[2], crossings.shape[3])
    n_w = wp.where(axis == 0, crossings.shape[3], crossings.shape[1])
    a = lattice_coordinates(pa, lower, inv_step, axis)
    b = lattice_coordinates(pb, lower, inv_step, axis)
    c = lattice_coordinates(pc, lower, inv_step, axis)
    # Every float -> int conversion below reads a coordinate first clamped to one cell past the
    # lattice, so a vertex far outside it cannot overflow ``int32`` (undefined behaviour, on x86
    # ``INT_MIN``, which ``- 1`` wraps into a positive index); inside the range the clamp is exact.
    u0 = wp.max(wp.int32(wp.ceil(lattice_clamp(wp.min(a[0], wp.min(b[0], c[0])), n_u))), 0)
    u1 = wp.min(wp.int32(wp.floor(lattice_clamp(wp.max(a[0], wp.max(b[0], c[0])), n_u))), n_u - 1)
    v0 = wp.max(wp.int32(wp.ceil(lattice_clamp(wp.min(a[1], wp.min(b[1], c[1])), n_v))), 0)
    v1 = wp.min(wp.int32(wp.floor(lattice_clamp(wp.max(a[1], wp.max(b[1], c[1])), n_v))), n_v - 1)
    if u0 > u1 or v0 > v1:
        return
    area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if area == 0.0:
        return
    orientation = wp.where(area > 0.0, 1, -1)
    w_low = wp.min(a[2], wp.min(b[2], c[2]))
    w_high = wp.max(a[2], wp.max(b[2], c[2]))
    for u in range(u0, u1 + 1):
        for v in range(v0, v1 + 1):
            x = wp.float32(u)
            y = wp.float32(v)
            side_ab = directed_edge_function(ia, ib, pa, pb, a, b, x, y)
            side_bc = directed_edge_function(ib, ic, pb, pc, b, c, x, y)
            side_ca = directed_edge_function(ic, ia, pc, pa, c, a, x, y)
            inside = wp.where(
                orientation > 0,
                side_ab > 0.0 and side_bc > 0.0 and side_ca > 0.0,
                side_ab < 0.0 and side_bc < 0.0 and side_ca < 0.0,
            )
            if inside:
                # Clamped to the triangle's own height range: a projection that is a sliver
                # interpolates badly, and the column it then miscounts disagrees with the other
                # direction's count, which leaves its nodes undecided.
                total = side_ab + side_bc + side_ca
                height = lattice_clamp(
                    wp.clamp(
                        (side_bc * a[2] + side_ca * b[2] + side_ab * c[2]) / total, w_low, w_high
                    ),
                    n_w,
                )
                nearest = wp.int32(wp.round(height))
                if (
                    wp.abs(height - wp.float32(nearest)) < AMBIGUOUS_CROSSING
                    and nearest >= 0
                    and nearest < n_w
                ):
                    node = lattice_node(u, v, nearest, axis)
                    ambiguous[node[0], node[1], node[2]] = 1
                below = wp.min(wp.int32(wp.ceil(height)), n_w) - 1
                if below >= 0:
                    node = lattice_node(u, v, below, axis)
                    wp.atomic_add(crossings, axis, node[0], node[1], node[2], orientation * weight)


@wp.kernel
def rasterize_face_crossings(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    lower: wp.vec3,
    inv_step: wp.vec3,
    out_crossings: wp.array4d[wp.int32],
    out_ambiguous: wp.array3d[wp.int32],
) -> None:
    # Thread ``(axis, f)``: face ``f`` into the columns along ``axis``, both directions at once.
    axis, f = wp.tid()
    ia, ib, ic = corner_triple(faces, f)
    rasterize_crossings(
        ia,
        ib,
        ic,
        vertices[ia],
        vertices[ib],
        vertices[ic],
        1,
        lower,
        inv_step,
        axis,
        out_crossings,
        out_ambiguous,
    )


@wp.kernel
def rasterize_cone_crossings(
    vertices: wp.array[wp.vec3],
    chain: wp.array2d[wp.int32],
    labels: wp.array[wp.int32],
    lower: wp.vec3,
    inv_step: wp.vec3,
    out_crossings: wp.array4d[wp.int32],
    out_ambiguous: wp.array3d[wp.int32],
) -> None:
    # The cone K, subtracted: triangle ``(apex, a, b)`` for each boundary edge ``a -> b``, the apex
    # being the component's smallest vertex (a real vertex, so its index orders it canonically).
    # Thread ``(axis, e)``, both column directions in one launch.
    axis, e = wp.tid()
    a = chain[e, 0]
    b = chain[e, 1]
    apex = labels[a]
    rasterize_crossings(
        apex,
        a,
        b,
        vertices[apex],
        vertices[a],
        vertices[b],
        -1,
        lower,
        inv_step,
        axis,
        out_crossings,
        out_ambiguous,
    )


@wp.kernel
def column_suffix_sums(crossings: wp.array4d[wp.int32]) -> None:
    # In place: each node's signed count of the crossings above it along its column. Thread
    # ``(axis, u, v)`` over both directions' columns at once, launched over the larger of the two
    # column grids in each dimension.
    axis, u, v = wp.tid()
    n_u = wp.where(axis == 0, crossings.shape[1], crossings.shape[2])
    n_v = wp.where(axis == 0, crossings.shape[2], crossings.shape[3])
    if u >= n_u or v >= n_v:
        return
    n_w = wp.where(axis == 0, crossings.shape[3], crossings.shape[1])
    total = wp.int32(0)
    for t in range(n_w):
        w = n_w - 1 - t
        node = lattice_node(u, v, w, axis)
        total = total + crossings[axis, node[0], node[1], node[2]]
        crossings[axis, node[0], node[1], node[2]] = total


@wp.func
def warp_solid_angle(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3) -> wp.float32:
    # Warp's ``robust_solid_angle`` (``native/solid_angle.h``), operation for operation, so that a
    # query lying in a face's plane gets the zero Warp's own winding evaluation gives it -- which is
    # what decides the sign of a node within rounding of the surface. Not
    # ``kernels/proximity.solid_angle``: that is the closed-form Van Oosterom-Strackee formula,
    # equal to rounding but not at that tie.
    qa = a - p
    qb = b - p
    qc = c - p
    length_a = wp.length(qa)
    length_b = wp.length(qb)
    length_c = wp.length(qc)
    angle = wp.float32(0.0)
    if length_a != 0.0 and length_b != 0.0 and length_c != 0.0:
        qa = qa / length_a
        qb = qb / length_b
        qc = qc / length_c
        numerator = wp.dot(qa, wp.cross(qb - qa, qc - qa))
        if numerator != 0.0:
            denominator = 1.0 + wp.dot(qa, qb) + wp.dot(qa, qc) + wp.dot(qb, qc)
            angle = 2.0 * wp.atan2(numerator, denominator)
    return angle


@wp.func
def ball_winding_bound(distance: wp.float32, radius: wp.float32) -> wp.float32:
    # The largest |winding number| any surface inside a ball can have, seen from ``distance`` away
    # from its centre: the ball's solid angle over 4 pi.
    ratio = wp.min(radius / distance, 1.0)
    return 0.5 * (1.0 - wp.sqrt(1.0 - ratio * ratio))


@wp.func
def near_cone_bound_taken(reach: wp.float32, radius: wp.float32, spent: wp.float32) -> wp.float32:
    # The bound a cone component nearer than ``CONE_NEAR_RADII`` radii is left at instead of being
    # summed, after ``spent`` of such bounds: its own while the near bounds stay within
    # ``CONE_NEAR_ALLOWANCE``, ``-1`` to sum it. The one rule ``lattice_winding_numbers``' first
    # loop applies and its fallback replays, so the fallback sums exactly the components left.
    bound = ball_winding_bound(reach, radius)
    return wp.where(spent + bound <= CONE_NEAR_ALLOWANCE, bound, -1.0)


@wp.func
def cone_group_span(n_components: wp.int32, g: wp.int32) -> wp.vec2i:
    # The slots ``[first, last)`` of group ``g``'s components in ``members``.
    return wp.vec2i(g * CONE_GROUP_SIZE, wp.min((g + 1) * CONE_GROUP_SIZE, n_components))


@wp.func
def cone_group_bound(
    p: wp.vec3, spheres: wp.array[wp.vec4], terms: wp.array[wp.vec2], g: wp.int32
) -> wp.float32:
    # A bound on group ``g``'s members' winding numbers at once, or ``-1`` to take them one by
    # one. Taken only where the gap to the sphere holding their apexes exceeds ``CONE_NEAR_RADII``
    # of their largest radius, so every member is one the walk would bound as far
    # (``ball_winding_bound``), and their sum is at most ``0.5 * sum(r**2) / gap**2``, since
    # ``1 - sqrt(1 - x) <= x``. The one rule every loop of the grouped
    # ``lattice_winding_numbers`` applies.
    bound = wp.float32(-1.0)
    sphere = spheres[g]
    gap = wp.length(p - wp.vec3(sphere[0], sphere[1], sphere[2])) - sphere[3]
    group = terms[g]
    if gap > CONE_NEAR_RADII * group[1]:
        bound = 0.5 * group[0] / (gap * gap)
    return bound


@wp.func
def cone_component_winding(
    vertices: wp.array[wp.vec3],
    chain: wp.array2d[wp.int32],
    order: wp.array[wp.int32],
    apex: wp.vec3,
    first: wp.int32,
    last: wp.int32,
    p: wp.vec3,
) -> wp.vec2:
    # One component's cone: (its winding number at ``p``, 1 if ``p`` lies on it).
    angle = wp.float32(0.0)
    on_cone = wp.float32(0.0)
    for t in range(first, last):
        e = order[t]
        a = vertices[chain[e, 0]]
        b = vertices[chain[e, 1]]
        angle = angle + warp_solid_angle(apex, a, b, p)
        # ``p`` within rounding of the cone triangle itself, where its solid angle jumps by 4 pi
        # and the rasterised crossing (absent altogether when the triangle is edge-on to the
        # columns) cannot be trusted to agree with it.
        qa = apex - p
        qb = a - p
        qc = b - p
        length_a = wp.length(qa)
        length_b = wp.length(qb)
        length_c = wp.length(qc)
        numerator = wp.dot(qa, wp.cross(qb, qc))
        denominator = (
            length_a * length_b * length_c
            + wp.dot(qa, qb) * length_c
            + wp.dot(qb, qc) * length_a
            + wp.dot(qc, qa) * length_b
        )
        if wp.abs(numerator) <= 1.0e-4 * length_a * length_b * length_c and denominator <= 0.0:
            on_cone = 1.0
    return wp.vec2(angle * INV_FOUR_PI, on_cone)


@wp.func
def cone_walk_step(
    vertices: wp.array[wp.vec3],
    chain: wp.array2d[wp.int32],
    order: wp.array[wp.int32],
    sorted_keys: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    radius: wp.array[wp.float32],
    component: wp.int32,
    p: wp.vec3,
    walk: wp.vec4,
) -> wp.vec4:
    # One component of ``lattice_winding_numbers``' walk, on its state ``(near winding, far
    # bound, near bounds spent, on a cone)``: bounded if farther than ``CONE_NEAR_RADII`` of its
    # radius or while ``near_cone_bound_taken`` allows, else summed.
    apex = vertices[sorted_keys[starts[component]]]
    reach = wp.length(p - apex)
    result = walk
    if reach > CONE_NEAR_RADII * radius[component]:
        result[1] = walk[1] + ball_winding_bound(reach, radius[component])
    else:
        bound = near_cone_bound_taken(reach, radius[component], walk[2])
        if bound >= 0.0:
            result[2] = walk[2] + bound
        else:
            term = cone_component_winding(
                vertices, chain, order, apex, starts[component], starts[component + 1], p
            )
            result[0] = walk[0] + term[0]
            result[3] = wp.max(walk[3], term[1])
    return result


@wp.func
def cone_replay_step(
    vertices: wp.array[wp.vec3],
    chain: wp.array2d[wp.int32],
    order: wp.array[wp.int32],
    sorted_keys: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    radius: wp.array[wp.float32],
    component: wp.int32,
    p: wp.vec3,
    replay: wp.vec3,
) -> wp.vec3:
    # The first fallback stage on ``(near bounds spent, winding, on a cone)``: a near component
    # ``cone_walk_step`` bounded, found again by replaying its allowance, is summed.
    apex = vertices[sorted_keys[starts[component]]]
    reach = wp.length(p - apex)
    result = replay
    if reach <= CONE_NEAR_RADII * radius[component]:
        bound = near_cone_bound_taken(reach, radius[component], replay[0])
        if bound >= 0.0:
            term = cone_component_winding(
                vertices, chain, order, apex, starts[component], starts[component + 1], p
            )
            result = wp.vec3(replay[0] + bound, replay[1] + term[0], wp.max(replay[2], term[1]))
    return result


@wp.func
def cone_far_step(
    vertices: wp.array[wp.vec3],
    chain: wp.array2d[wp.int32],
    order: wp.array[wp.int32],
    sorted_keys: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    radius: wp.array[wp.float32],
    component: wp.int32,
    whole: wp.bool,
    p: wp.vec3,
    far: wp.vec2,
) -> wp.vec2:
    # The second fallback stage on ``(winding, on a cone)``: a component bounded as far -- by its
    # own reach, or in a group bounded ``whole`` -- is summed.
    apex = vertices[sorted_keys[starts[component]]]
    result = far
    if whole or wp.length(p - apex) > CONE_NEAR_RADII * radius[component]:
        term = cone_component_winding(
            vertices, chain, order, apex, starts[component], starts[component + 1], p
        )
        result = wp.vec2(far[0] + term[0], wp.max(far[1], term[1]))
    return result


def _lattice_winding_numbers_kernel(grouped: bool) -> wp.Kernel:
    """``lattice_winding_numbers`` walking its cone components flat or by group."""

    def lattice_winding_numbers(
        lower: wp.vec3,
        step: wp.vec3,
        crossings_z: wp.array3d[wp.int32],
        crossings_x: wp.array3d[wp.int32],
        ambiguous: wp.array3d[wp.int32],
        distance: wp.array3d[wp.float32],
        vertices: wp.array[wp.vec3],
        chain: wp.array2d[wp.int32],
        order: wp.array[wp.int32],
        sorted_keys: wp.array[wp.int32],
        starts: wp.array[wp.int32],
        radius: wp.array[wp.float32],
        members: wp.array[wp.int32],
        group_spheres: wp.array[wp.vec4],
        group_terms: wp.array[wp.vec2],
        delta: wp.float32,
        sign_irrelevant_below: wp.float32,
        surface_tie: wp.float32,
        out_winding: wp.array3d[wp.float32],
        out_slots: wp.array3d[wp.int32],
        out_undecided: wp.array[wp.vec3],
        out_count: wp.array[wp.int32],
    ) -> None:
        # The node's winding number: the column count plus the cones' solid angle, a cone farther
        # than ``CONE_NEAR_RADII`` of its radius, and a nearer one while ``near_cone_bound_taken``
        # allows, bounded instead of summed unless the bounds leave the sign (with its ``delta``
        # margin) open. Then the near ones left are summed first, and the far ones only where their
        # bound alone still leaves it open, so a node walks the far components twice only where it
        # did when every near one was summed. Measured on CUDA (2026-11-09) against summing every
        # component within four radii: 0.36x this kernel on ``bunny`` at 1/256 (five large holes),
        # 0.84-0.92x on ``dragon`` (407 small ones). Declined there: one allowance shared with the
        # far bounds (``dragon`` 1.45x, more fallbacks), totalling the far bounds first (1.6x, a
        # third walk), the near ones' indices kept in registers for the fallback (1.12x), and a
        # two-radius cut with no allowance (1.7-2.5x on a busy device; the far bounds then summing
        # past the margin). A node whose sign matters -- it may end a crossing edge or sit on the
        # other side of ``iso`` under either sign (``distance >= sign_irrelevant_below``) -- and
        # whose lattice value is in doubt gets a slot in ``out_undecided`` (``slot + 1`` in
        # ``out_slots``; ``out_count[0]`` counts them all, past the buffer too). ``out_count[1]``
        # counts those whose winding number is near 1/2 on the lattice: the lattice value is exact
        # unless it is in doubt, so summing such a node over every face leaves it near 1/2 again,
        # and it ends up taking Warp's sign. One of them settles that Warp's solid-angle BVH is
        # built.
        #
        # ``grouped`` (``levelset._CONE_GROUPS_FROM`` components on) walks them in Hilbert-ordered
        # groups of ``CONE_GROUP_SIZE``, a group bounded at once where ``cone_group_bound`` allows:
        # ``dragon``'s 407 holes 0.38x this kernel at 1/256, 0.44-0.51x at 1/64-1/128 (the call
        # 0.83x / 0.96-0.98x). A grouped node whose sign the group bounds leave open first refines
        # them into its members' own, before any fallback sums cones: without that, the looser
        # bounds sent 121-3 133 nodes into the far fallback (each summing every far cone) and cost
        # ``dragon`` 1.36-4.3x. The flat kernel holds no group code: the grouped branch in the same
        # kernel cost ``bunny``'s flat walk 1.08-1.10x; split, it is within 1.01x.
        i, j, k = wp.tid()
        p = lattice_position(lower, step, i, j, k)
        base = wp.float32(crossings_z[i, j, k])
        d = distance[i, j, k]
        if d < sign_irrelevant_below:
            # Within ``|iso|`` less a cell diagonal of the surface, either sign leaves the node on
            # the same side of ``iso``, and so does every axis neighbour (its distance is at most
            # one edge more): no edge marching cubes interpolates ends here, so the column count
            # stands in for the winding number and the cones are not summed.
            out_winding[i, j, k] = base
            out_slots[i, j, k] = 0
            return
        # ``(near, far bound, near bounds spent, on a cone)``, ``cone_walk_step``'s state.
        walk = wp.vec4(0.0, 0.0, 0.0, 0.0)
        whole_bound = wp.float32(0.0)
        n_components = starts.shape[0] - 1
        n_groups = (n_components + CONE_GROUP_SIZE - 1) // CONE_GROUP_SIZE
        if wp.static(grouped):
            for g in range(n_groups):
                group_bound = cone_group_bound(p, group_spheres, group_terms, g)
                if group_bound >= 0.0:
                    whole_bound = whole_bound + group_bound
                else:
                    span = cone_group_span(n_components, g)
                    for t in range(span[0], span[1]):
                        walk = cone_walk_step(
                            vertices, chain, order, sorted_keys, starts, radius, members[t], p, walk
                        )
        else:
            for component in range(n_components):
                walk = cone_walk_step(
                    vertices, chain, order, sorted_keys, starts, radius, component, p, walk
                )
        winding = base + walk[0]
        far_bound = walk[1]
        near_spent = walk[2]
        on_cone = walk[3]
        if wp.static(grouped):
            if (
                whole_bound > 0.0
                and wp.abs(winding - 0.5) <= far_bound + whole_bound + near_spent + delta
            ):
                # A group's bound is looser than its members' own: before any fallback walks cones,
                # the groups bounded whole give way to their members' bounds, the walk's far bounds.
                whole_bound = wp.float32(0.0)
                for g in range(n_groups):
                    if cone_group_bound(p, group_spheres, group_terms, g) >= 0.0:
                        span = cone_group_span(n_components, g)
                        for t in range(span[0], span[1]):
                            component = members[t]
                            reach = wp.length(p - vertices[sorted_keys[starts[component]]])
                            whole_bound = whole_bound + ball_winding_bound(reach, radius[component])
            far_bound = far_bound + whole_bound
        if near_spent > 0.0 and wp.abs(winding - 0.5) <= far_bound + near_spent + delta:
            # First the near components left bounded (no member of a group bounded whole is near);
            # then, only where the farther ones' bound alone leaves the sign open, those too.
            replay = wp.vec3(0.0, winding, on_cone)
            if wp.static(grouped):
                for g in range(n_groups):
                    if cone_group_bound(p, group_spheres, group_terms, g) < 0.0:
                        span = cone_group_span(n_components, g)
                        for t in range(span[0], span[1]):
                            replay = cone_replay_step(
                                vertices, chain, order, sorted_keys, starts, radius, members[t], p,
                                replay,
                            )  # fmt: skip
            else:
                for component in range(n_components):
                    replay = cone_replay_step(
                        vertices, chain, order, sorted_keys, starts, radius, component, p, replay
                    )
            winding = replay[1]
            on_cone = replay[2]
        if wp.abs(winding - 0.5) <= far_bound + delta:
            far = wp.vec2(winding, on_cone)
            if wp.static(grouped):
                for g in range(n_groups):
                    whole = cone_group_bound(p, group_spheres, group_terms, g) >= 0.0
                    span = cone_group_span(n_components, g)
                    for t in range(span[0], span[1]):
                        component = members[t]
                        far = cone_far_step(
                            vertices, chain, order, sorted_keys, starts, radius, component, whole,
                            p, far,
                        )  # fmt: skip
            else:
                for component in range(n_components):
                    far = cone_far_step(
                        vertices,
                        chain,
                        order,
                        sorted_keys,
                        starts,
                        radius,
                        component,
                        False,
                        p,
                        far,
                    )
            winding = far[0]
            on_cone = far[1]
        out_winding[i, j, k] = winding
        near_half = wp.abs(winding - 0.5) < delta
        doubtful = (
            near_half
            or ambiguous[i, j, k] != 0
            or on_cone != 0.0
            or crossings_z[i, j, k] != crossings_x[i, j, k]
            or d <= surface_tie
        )
        slot = wp.int32(0)
        if doubtful and d > TOLERANCE_MERGE_CONSTANT:
            slot = append_slot(out_count, 0) + 1
            if slot <= out_undecided.shape[0]:
                out_undecided[slot - 1] = p
            if near_half:
                append_slot(out_count, 1)
        out_slots[i, j, k] = slot

    return wp.kernel(
        lattice_winding_numbers, name=f"lattice_winding_numbers_{'grouped' if grouped else 'flat'}"
    )


# The winding lattice's kernel, keyed by whether its components are grouped.
LATTICE_WINDING_NUMBERS = {
    grouped: _lattice_winding_numbers_kernel(grouped) for grouped in (False, True)
}


@wp.kernel
def exact_winding_slices(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    n_slices: wp.int32,
    out_winding: wp.array[wp.float32],
) -> None:
    # The exact winding number of the undecided points, every face summed with Warp's own solid
    # angle; one thread per (point, face slice), committed into the zeroed ``out_winding``.
    q, s = wp.tid()
    p = points[q]
    n_faces = faces.shape[0] // 3
    angle = wp.float32(0.0)
    for f in range(s, n_faces, n_slices):
        v0, v1, v2 = face_vertices(vertices, faces, f)
        angle = angle + warp_solid_angle(v0, v1, v2, p)
    wp.atomic_add(out_winding, q, angle * INV_FOUR_PI)


@wp.kernel
def take_exact_winding(
    exact: wp.array[wp.float32],
    delta: wp.float32,
    winding: wp.array3d[wp.float32],
    slots: wp.array3d[wp.int32],
    out_count: wp.array[wp.int32],
) -> None:
    # In place: an undecided node takes its exact winding number and is settled, unless that too is
    # within ``delta`` of 1/2, where only Warp's own approximation reproduces Warp's sign; those
    # keep their slot and are counted. Launched only when no node was near 1/2 on the lattice
    # (``lattice_winding_numbers``' second count), so ``out_count`` arrives zero. This and
    # ``warp_winding_sign`` sweep every node for at most
    # ``_EXACT_WINDING_CAPACITY`` slots; together 0.73 ms of 22.5 ms device time at 256**3 and
    # 1.2 of 64 ms at 384**3 (``bunny``, 2026-11-02), so a node list (and an overflow path beside
    # it) is declined.
    i, j, k = wp.tid()
    slot = slots[i, j, k]
    if slot == 0:
        return
    value = exact[slot - 1]
    if wp.abs(value - 0.5) < delta:
        append_slot(out_count, 0)
    else:
        winding[i, j, k] = value
        slots[i, j, k] = 0


@wp.kernel
def warp_winding_sign(
    mesh: wp.uint64,
    lower: wp.vec3,
    step: wp.vec3,
    slots: wp.array3d[wp.int32],
    winding: wp.array3d[wp.float32],
) -> None:
    # In place: Warp's own sign at the nodes still in doubt, from the very query
    # ``proximity.signed_distance_on_mesh(sign_mode="winding")`` makes (accuracy 2, threshold 1/2,
    # unbounded), written as winding 1 inside and 0 outside.
    i, j, k = wp.tid()
    if slots[i, j, k] == 0:
        return
    query = wp.mesh_query_point_sign_winding_number(
        mesh, lattice_position(lower, step, i, j, k), FLOAT32_INF_CONSTANT, 2.0, 0.5
    )
    winding[i, j, k] = wp.where(query.sign < 0.0, 1.0, 0.0)


@wp.kernel
def capped_distance(
    mesh: wp.uint64,
    tree: wp.array[wp.vec4],
    lower: wp.vec3,
    step: wp.vec3,
    cap: wp.float32,
    lanes: wp.int32,
    out_distance: wp.array3d[wp.float32],
) -> None:
    # Unsigned distance to the closest point, or ``cap`` when none is closer: under the cap the
    # search returns the uncapped search's face and coordinates bit for bit.
    #
    # Every lattice kernel of the winding band forms its node's position from ``(lower, step)``
    # (``array.lattice_position``, the arithmetic ``voxels.grid_points`` stores) rather than
    # reading a stored ``(nx, ny, nz)`` position grid, which would be twelve bytes a node. The
    # nodes come by bricks (``array.lattice_brick_node``), as each searches the tree.
    bi, bj, bk, lane = wp.tid()
    p, node, holds = lattice_walk_point(
        bi, bj, bk, walk_item(lane, lanes), lower, step, out_distance
    )
    _closest, d, _face = closest_point_query(mesh, tree, p, cap)
    if holds:
        out_distance[node[0], node[1], node[2]] = d


@wp.func
def signed_value(d: wp.float32, winding: wp.float32) -> wp.float32:
    # ``proximity.signed_distance_to``'s tail: positive within the merge tolerance of the
    # surface, else negative inside (winding above 1/2).
    return wp.where(d <= TOLERANCE_MERGE_CONSTANT, d, wp.where(winding > 0.5, -d, d))


@wp.func
def crosses(
    distance: wp.array3d[wp.float32],
    winding: wp.array3d[wp.float32],
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
    above: wp.bool,
    iso: wp.float32,
) -> wp.bool:
    # Whether node ``(i, j, k)``'s signed value lies on the other side of ``iso`` from ``above``.
    return (signed_value(distance[i, j, k], winding[i, j, k]) >= iso) != above


@wp.func
def ends_crossing_past_cap(
    distance: wp.array3d[wp.float32],
    winding: wp.array3d[wp.float32],
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
    cap: wp.float32,
    iso: wp.float32,
) -> wp.bool:
    """Whether capped node ``(i, j, k)`` has an axis neighbour on the other side of ``iso``."""
    value = signed_value(distance[i, j, k], winding[i, j, k])
    crossing = False
    if wp.abs(value) >= cap:
        above = value >= iso
        if i > 0:
            crossing = crossing or crosses(distance, winding, i - 1, j, k, above, iso)
        if i + 1 < distance.shape[0]:
            crossing = crossing or crosses(distance, winding, i + 1, j, k, above, iso)
        if j > 0:
            crossing = crossing or crosses(distance, winding, i, j - 1, k, above, iso)
        if j + 1 < distance.shape[1]:
            crossing = crossing or crosses(distance, winding, i, j + 1, k, above, iso)
        if k > 0:
            crossing = crossing or crosses(distance, winding, i, j, k - 1, above, iso)
        if k + 1 < distance.shape[2]:
            crossing = crossing or crosses(distance, winding, i, j, k + 1, above, iso)
    return crossing


@wp.kernel
def resolve_crossing_endpoints(
    mesh: wp.uint64,
    tree: wp.array[wp.vec4],
    lower: wp.vec3,
    step: wp.vec3,
    cap: wp.float32,
    iso: wp.float32,
    distance: wp.array3d[wp.float32],
    winding: wp.array3d[wp.float32],
    out_field: wp.array3d[wp.float32],
) -> None:
    # The field marching cubes reads: every node as signed, except a capped node with an axis
    # neighbour on the other side of ``iso`` -- an edge marching cubes interpolates across -- which
    # gets its exact distance from the uncapped search. Only a field that is not 1-Lipschitz (signed
    # by the winding number of an open surface) has one. A node's signed value (``signed_value``) is
    # formed where it is read, its own and its neighbours', rather than stored by a pass of its own.
    i, j, k = wp.tid()
    d = distance[i, j, k]
    if ends_crossing_past_cap(distance, winding, i, j, k, cap, iso):
        p = lattice_position(lower, step, i, j, k)
        face, u, v = closest_face_by(packed_tree_closest_alone, mesh, tree, p, FLOAT32_INF_CONSTANT)
        d = wp.length(p - searched_position(mesh, tree, face, u, v))
    out_field[i, j, k] = signed_value(d, winding[i, j, k])


@wp.kernel
def capped_distance_in_runs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    lower: wp.vec3,
    step: wp.vec3,
    cap: wp.float32,
    out_distance: wp.array3d[wp.float32],
) -> None:
    # ``capped_distance`` over ``proximity.face_run_boxes``' tree, a warp a node (CUDA only).
    i, j, k_lane = wp.tid()
    k = k_lane // RUN_FACES
    lane = k_lane % RUN_FACES
    d, _face = nearest_distance_in_runs(
        vertices, faces, order, lowers, uppers, lane, lattice_position(lower, step, i, j, k), cap
    )
    if lane == 0:
        out_distance[i, j, k] = d


@wp.kernel
def resolve_crossing_endpoints_in_runs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    lower: wp.vec3,
    step: wp.vec3,
    cap: wp.float32,
    iso: wp.float32,
    distance: wp.array3d[wp.float32],
    winding: wp.array3d[wp.float32],
    out_field: wp.array3d[wp.float32],
) -> None:
    # ``resolve_crossing_endpoints`` over the same tree, a warp a node (CUDA only): its lanes read
    # one node, so all of them search or none does.
    i, j, k_lane = wp.tid()
    k = k_lane // RUN_FACES
    lane = k_lane % RUN_FACES
    d = distance[i, j, k]
    if ends_crossing_past_cap(distance, winding, i, j, k, cap, iso):
        d, _face = nearest_distance_in_runs(
            vertices,
            faces,
            order,
            lowers,
            uppers,
            lane,
            lattice_position(lower, step, i, j, k),
            FLOAT32_INF_CONSTANT,
        )
    if lane == 0:
        out_field[i, j, k] = signed_value(d, winding[i, j, k])


@wp.kernel
def float64_band_field(
    mesh: wp.uint64,
    tree: wp.array[wp.vec4],
    field: wp.array3d[wp.float32],
    iso: wp.float64,
    doubt: wp.float64,
    lower: wp.vec3d,
    step: wp.vec3d,
    out_field: wp.array3d[wp.float64],
) -> None:
    # ``signed_distance_level_set``'s ``float64`` lattice, from the ``float32`` field of the same
    # lattice. Marching cubes reads a node's value only where an edge from it crosses ``iso``, so
    # a node that ends an edge which can cross in the exact field (over its six edges) takes its
    # exact unsigned distance in ``float64`` at its ``float64`` position, signed as the
    # ``float32`` field signs it. Every other node is farther than ``doubt`` from the level,
    # past the ``float32`` value's error, so its side of ``iso`` is the exact field's, and it keeps
    # its ``float32`` value: no edge from it crosses unless the other end is refined.
    #
    # The cost is ``closest_offset_d``'s re-search, about three quarters of this launch on bunny
    # (CUDA). Measured there: the six-edge test refines 0.55-0.7x the time of refining every node
    # within 1.5 edges of ``iso``; a ``float64`` bounding-box bound skipping the exact distance of
    # faces no nearer than the best so far changed nothing (1.04x), so the walk, not the
    # ``float64`` arithmetic, is what costs; and the ``float32`` query's face alone, without the
    # re-search, moves a vertex of ``sphere_irregular`` at ``-0.05`` (worst 1.7e-7 -> 2.2e-7), its
    # face not the nearest on a needle.
    i, j, k = wp.tid()
    value = field[i, j, k]
    result = wp.float64(value)
    refine = False
    for axis in range(3):
        for direction in range(2):
            offset = 2 * direction - 1
            ni = i + wp.where(axis == 0, offset, 0)
            nj = j + wp.where(axis == 1, offset, 0)
            nk = k + wp.where(axis == 2, offset, 0)
            if ni >= 0 and nj >= 0 and nk >= 0:
                if ni < field.shape[0] and nj < field.shape[1] and nk < field.shape[2]:
                    there = wp.float64(field[ni, nj, nk])
                    # The edge can cross ``iso`` in the exact field: its ends lie on opposite
                    # sides, or either lies within ``doubt`` of the level, where the ``float32``
                    # value's error can put it on the wrong side.
                    refine = refine or (
                        (result >= iso) != (there >= iso)
                        or wp.abs(result - iso) <= doubt
                        or wp.abs(there - iso) <= doubt
                    )
    if refine:
        p = lattice_position(lower, step, i, j, k)
        # The node's ``float32`` value is its distance at the ``float32`` position, so the query is
        # asked within it first (``closest_point_query_within``); a field that understates it
        # misses and asks again unbounded, so the face is the unbounded query's either way.
        query_point = wp.vec3(p)
        reach = wp.abs(value) * wp.float32(1.001) + wp.float32(1e-5) * (
            wp.abs(value) + wp.length(query_point)
        )
        _closest, _distance, face = closest_point_query_within(
            mesh, tree, query_point, reach, FLOAT32_INF_CONSTANT
        )
        if face >= 0:
            distance = wp.length(closest_offset_d(mesh, face, p))
            result = wp.where(value < 0.0, -distance, distance)
    out_field[i, j, k] = result


# ---------------------------------------------------------------------------------------------
# thicken_mesh
# ---------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------
# marching_cubes: the dense-lattice extraction, in two passes over the nodes
# ---------------------------------------------------------------------------------------------
#
# A port of ``warp.geometry.IsoSurfaceMarchingCubes.extract``'s algorithm (Apache-2.0): the same
# case tables, the same vertex numbering -- one vertex per crossing lattice edge, edges ordered by
# their lower node row-major and then by axis -- the same per-cell triangle order and the same
# interpolation arithmetic, so its output is Warp's bit for bit, vertex and face order included, on
# any field without NaN. A cell with a NaN corner emits no triangles here, where Warp's triangulates
# it with that corner below ``iso`` and gives the edges from it, which never cross, vertex ``-1``
# (``mc_cell_triangles``). What changed besides is the bookkeeping. Warp counts and emits vertices
# over a ``(nx, ny, nz, 3)`` edge grid and faces over the cell grid, with two zeroed
# ``3 * n_nodes`` int32 buffers, a scan of each count buffer and a ``(nx, ny, nz, 3)``
# edge-to-vertex table the face pass reads back -- 44 bytes of scratch a node, eleven times the
# field, and two scans and two host reads. Here one thread per node counts both its crossing edges
# and its cell's triangles into one ``vec2i``, one scan turns the counts into both offsets, and the
# emit pass finds an edge's vertex from its owner node's scanned count, recomputing which of that
# node's edges cross: 8 bytes a node, one scan, one read. The tables are Warp's public
# ``IsoSurfaceMarchingCubes`` attributes, packed into one array by
# ``levelset._marching_cubes_table``; the edge-owner layout is derived from them.

# Offsets into that packed table: the case-to-triangle ranges first (257 entries), then the
# triangles' local edge indices, then one packed entry per cube edge -- its owner corner's offset
# in bits 0-2 and its axis from bit 3 (``MARCHING_CUBES_EDGES``).
MC_TRI_BASE = len(IsoSurfaceMarchingCubes.CASE_TO_TRI_RANGE)
MC_EDGE_BASE = MC_TRI_BASE + len(IsoSurfaceMarchingCubes.TRI_LOCAL_INDICES)

MC_CORNERS = IsoSurfaceMarchingCubes.CUBE_CORNER_OFFSETS


def _packed_edge(first: int, second: int) -> int:
    """One cube edge packed as ``owner offset | axis << 3``: its lower corner and its axis."""
    a, b = MC_CORNERS[first], MC_CORNERS[second]
    owner = [min(a[c], b[c]) for c in range(3)]
    axis = next(c for c in range(3) if a[c] != b[c])
    return owner[0] | (owner[1] << 1) | (owner[2] << 2) | (axis << 3)


MARCHING_CUBES_EDGES = tuple(
    _packed_edge(*pair) for pair in IsoSurfaceMarchingCubes.EDGE_TO_CORNERS
)

MARCHING_CUBES_TABLE = (
    tuple(IsoSurfaceMarchingCubes.CASE_TO_TRI_RANGE)
    + tuple(IsoSurfaceMarchingCubes.TRI_LOCAL_INDICES)
    + MARCHING_CUBES_EDGES
)


@wp.func
def mc_side(value: wp.Float, iso: wp.Float) -> wp.int32:
    # A lattice value's side of ``iso``: 1 at or above it, 0 below, -1 for NaN, which is on
    # neither. The one classification both the edge test and the case code read, so a cell's case
    # names exactly the edges that cross and every triangle finds its vertices.
    side = wp.int32(-1)
    if value >= iso:
        side = 1
    elif value < iso:
        side = 0
    return side


@wp.func
def mc_values_cross(here: wp.Float, there: wp.Float, iso: wp.Float) -> wp.int32:
    # 1 when an edge whose ends hold ``here`` and ``there`` straddles ``iso`` (``>=`` on one end,
    # ``<`` on the other: Warp's test, so a NaN end never crosses). Shared with the narrow-band
    # extraction in ``kernels/algorithms/poisson_band``, which reads a composite field.
    here_side = mc_side(here, iso)
    there_side = mc_side(there, iso)
    return wp.where(here_side >= 0 and there_side >= 0 and here_side != there_side, 1, 0)


@wp.func
def mc_node_emits(offsets: wp.array[wp.vec2i], n: wp.int32) -> wp.bool:
    # Whether node ``n`` writes a vertex or a triangle: its entry in the inclusive scan of the
    # ``(vertices, triangles)`` counts differs from its predecessor's. An emit pass returns on the
    # rest before reading the field, which is most nodes of a lattice.
    ends = offsets[n]
    if n == 0:
        return ends[0] != 0 or ends[1] != 0
    previous = offsets[n - 1]
    return ends[0] != previous[0] or ends[1] != previous[1]


@wp.func
def mc_edge_vertex(
    lower: Any,
    delta: Any,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
    axis: wp.int32,
    here: wp.Float,
    there: wp.Float,
    iso: wp.Float,
    margin: wp.Float,
) -> wp.vec3:
    # The vertex on the crossing edge from node ``(i, j, k)`` along ``axis``: Warp's
    # ``extract_vertices_kernel`` arithmetic statement for statement, which is what keeps the dense
    # extraction bit-identical to it. ``margin`` 0 is Warp's ``clamp(t, 0, 1)`` exactly; above 0
    # it keeps the vertex that fraction of the edge off both nodes (``marching_cubes``'
    # ``edge_margin``). Generic over the precision: a ``float64`` field takes ``wp.vec3d``
    # ``lower`` and ``delta`` and rounds the vertex to ``float32`` once, at the end.
    io = i + wp.where(axis == 0, 1, 0)
    jo = j + wp.where(axis == 1, 1, 0)
    ko = k + wp.where(axis == 2, 1, 0)
    t = (iso - here) / (there - here)
    t = wp.clamp(t, margin, type(margin)(1.0) - margin)
    here_pos = lower + type(lower)(
        type(t)(i) * delta[0], type(t)(j) * delta[1], type(t)(k) * delta[2]
    )
    there_pos = lower + type(lower)(
        type(t)(io) * delta[0], type(t)(jo) * delta[1], type(t)(ko) * delta[2]
    )
    return wp.vec3(wp.lerp(here_pos, there_pos, t))


@wp.func
def mc_triangle_edge(table: wp.array[wp.int32], slot: wp.int32) -> wp.vec4i:
    # The cube edge a triangle corner sits on, from its ``TRI_LOCAL_INDICES`` slot: the owner
    # corner's offset from the cell's lower node and the edge's axis.
    packed = table[MC_EDGE_BASE + table[MC_TRI_BASE + slot]]
    return wp.vec4i(packed & 1, (packed >> 1) & 1, (packed >> 2) & 1, packed >> 3)


@wp.func
def mc_edge_crosses(
    field: wp.array3d[wp.Float],
    iso: wp.Float,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
    axis: wp.int32,
) -> wp.int32:
    # 1 when the lattice edge from node ``(i, j, k)`` along ``axis`` exists and its ends straddle
    # ``iso`` (``>=`` on one end, ``<`` on the other: Warp's test, so a NaN end never crosses).
    io = i + wp.where(axis == 0, 1, 0)
    jo = j + wp.where(axis == 1, 1, 0)
    ko = k + wp.where(axis == 2, 1, 0)
    if io >= field.shape[0] or jo >= field.shape[1] or ko >= field.shape[2]:
        return 0
    return mc_values_cross(field[i, j, k], field[io, jo, ko], iso)


@wp.func
def mc_case_corner(code: wp.int32, value: wp.Float, iso: wp.Float, bit: wp.int32) -> wp.int32:
    # Fold one corner into a running case code: ``bit`` added at or above ``iso``, nothing below,
    # and a NaN corner (on neither side, ``mc_side``) poisons the code negative for good -- the
    # eight additions reach at most 255. ``mc_case_final`` turns a poisoned code into case 0. The
    # one rule both extractors (this module's and ``poisson_band``'s) apply.
    side = mc_side(value, iso)
    folded = code
    if side > 0:
        folded = code + bit
    elif side < 0:
        folded = wp.int32(-512)
    return folded


@wp.func
def mc_case_final(code: wp.int32) -> wp.int32:
    # A case code folded by ``mc_case_corner``: a cell with a NaN corner is case 0 and emits
    # nothing, since no edge from that corner crosses (``mc_values_cross``) and a case reading it
    # as below ``iso`` -- Warp's -- would name edges with no vertex.
    return wp.max(code, wp.int32(0))


@wp.func
def mc_cell_triangles(
    field: wp.array3d[wp.Float],
    iso: wp.Float,
    table: wp.array[wp.int32],
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.vec2i:
    # ``(first table slot, triangle count)`` of the cell whose lower corner is node ``(i, j, k)``;
    # a node on the lattice's upper face along any axis owns no cell and returns no triangles.
    if i + 1 >= field.shape[0] or j + 1 >= field.shape[1] or k + 1 >= field.shape[2]:
        return wp.vec2i(0, 0)
    # The cell's 8-bit case: bit ``c`` set when corner ``c`` is at or above ``iso``, corners in
    # ``CUBE_CORNER_OFFSETS`` order; case 0 with a NaN corner.
    code = wp.int32(0)
    for c in range(8):
        code = mc_case_corner(
            code,
            field[
                i + wp.static(MC_CORNERS[c][0]),
                j + wp.static(MC_CORNERS[c][1]),
                k + wp.static(MC_CORNERS[c][2]),
            ],
            iso,
            wp.static(1 << c),
        )
    code = mc_case_final(code)
    start = table[code]
    return wp.vec2i(start, (table[code + 1] - start) // 3)


@wp.func
def mc_node_counts(
    field: wp.array3d[wp.Float],
    iso: wp.Float,
    table: wp.array[wp.int32],
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.vec2i:
    # Node ``(i, j, k)``'s output: how many of its three positive-axis edges cross ``iso`` (its
    # vertices) and how many triangles its cell emits.
    vertices = (
        mc_edge_crosses(field, iso, i, j, k, 0)
        + mc_edge_crosses(field, iso, i, j, k, 1)
        + mc_edge_crosses(field, iso, i, j, k, 2)
    )
    cell = mc_cell_triangles(field, iso, table, i, j, k)
    return wp.vec2i(vertices, cell[1])


@wp.kernel
def marching_cubes_counts(
    field: wp.array3d[wp.Float],
    iso: wp.Float,
    table: wp.array[wp.int32],
    out_counts: wp.array[wp.vec2i],
) -> None:
    # Per node, ``mc_node_counts``. Scanned inclusively in place, the pair is both output offsets.
    i, j, k = wp.tid()
    out_counts[ravel_index(i, j, k, field.shape[1], field.shape[2])] = mc_node_counts(
        field, iso, table, i, j, k
    )


@wp.func
def mc_vertex_end(
    offsets: wp.array[wp.vec2i],
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    flat: wp.int32,
) -> wp.int32:
    # The inclusive vertex count at node ``flat``: its entry of the scanned counts, which are a
    # node's each (``words`` empty) or an active node's each, an active node numbered by its rank
    # in the active bitmask.
    if words.shape[0] > 0:
        return offsets[bit_rank(words, word_ranks, flat)][0]
    return offsets[flat][0]


@wp.func
def mc_emit_node(
    field: wp.array3d[wp.Float],
    iso: wp.Float,
    lower: Any,
    delta: Any,
    margin: wp.Float,
    table: wp.array[wp.int32],
    offsets: wp.array[wp.vec2i],
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    ends: wp.vec2i,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
    out_vertices: wp.array[wp.vec3],
    out_faces: wp.array[wp.int32],
) -> None:
    # Writes node ``(i, j, k)``'s crossing-edge vertices and its cell's triangles at the slots its
    # inclusive totals ``ends`` give (each count is subtracted back off its total). The vertex
    # arithmetic is ``mc_edge_vertex``'s. ``marching_cubes_emit`` and
    # ``marching_cubes_emit_active`` differ only in where a node's totals, and its owners', are.
    ny = field.shape[1]
    nz = field.shape[2]
    crossing = wp.vec3i(
        mc_edge_crosses(field, iso, i, j, k, 0),
        mc_edge_crosses(field, iso, i, j, k, 1),
        mc_edge_crosses(field, iso, i, j, k, 2),
    )
    slot = ends[0] - (crossing[0] + crossing[1] + crossing[2])
    for axis in range(3):
        if crossing[axis] != 0:
            there = field[
                i + wp.where(axis == 0, 1, 0),
                j + wp.where(axis == 1, 1, 0),
                k + wp.where(axis == 2, 1, 0),
            ]
            out_vertices[slot] = mc_edge_vertex(
                lower, delta, i, j, k, axis, field[i, j, k], there, iso, margin
            )
            slot += 1

    cell = mc_cell_triangles(field, iso, table, i, j, k)
    first_face = ends[1] - cell[1]
    for tri in range(cell[1]):
        for s in range(3):
            edge = mc_triangle_edge(table, cell[0] + 3 * tri + s)
            oi = i + edge[0]
            oj = j + edge[1]
            ok = k + edge[2]
            axis = edge[3]
            # The owner's vertices sit at the end of its scanned count, in axis order, so this
            # edge's is its total less one less each crossing edge on a higher axis. The case
            # table names only crossing edges, a cell with a NaN corner having no case
            # (``mc_cell_triangles``), so the edge always has its vertex, and its owner is active.
            vertex = mc_vertex_end(offsets, words, word_ranks, ravel_index(oi, oj, ok, ny, nz)) - 1
            for higher in range(axis + 1, 3):
                vertex -= mc_edge_crosses(field, iso, oi, oj, ok, higher)
            out_faces[3 * (first_face + tri) + s] = vertex


@wp.kernel
def marching_cubes_emit(
    field: wp.array3d[wp.Float],
    iso: wp.Float,
    lower: Any,
    delta: Any,
    margin: wp.Float,
    table: wp.array[wp.int32],
    offsets: wp.array[wp.vec2i],
    no_words: wp.array[wp.uint32],
    no_word_ranks: wp.array[wp.int32],
    out_vertices: wp.array[wp.vec3],
    out_faces: wp.array[wp.int32],
) -> None:
    # ``mc_emit_node`` at every node that emits, over ``marching_cubes_counts``' inclusive scan.
    # ``no_words`` and ``no_word_ranks`` are passed empty (``None``): a node's totals are its own.
    i, j, k = wp.tid()
    flat = ravel_index(i, j, k, field.shape[1], field.shape[2])
    if not mc_node_emits(offsets, flat):
        return
    mc_emit_node(
        field, iso, lower, delta, margin, table, offsets, no_words, no_word_ranks, offsets[flat],
        i, j, k, out_vertices, out_faces,
    )  # fmt: skip


# The large-lattice form (``levelset._MARCHING_CUBES_ACTIVE_FROM``): a lattice's emitting nodes
# are O(res**2) of its res**3, so a ``vec2i`` count a node (8 B, 1 GiB at 512**3) is replaced by
# a bit a node, its word ranks, and the counts and node index of the active nodes alone. The active
# nodes keep node order, so the output is ``marching_cubes_emit``'s to the bit. Measured on a
# perturbed sphere's distance field, new/old on CUDA: 256**3 0.41x the time and 0.08x the scratch
# above the field, 512**3 0.28x and 0.06x; at par from 128**3 (2 M nodes, the gate), losing below
# it to the extra readback. CPU 1.00x at 128**3, 0.86x at 256**3.
@wp.kernel
def marching_cubes_active(
    field: wp.array3d[wp.Float],
    iso: wp.Float,
    table: wp.array[wp.int32],
    out_words: wp.array[wp.uint32],
    out_word_counts: wp.array[wp.int32],
) -> None:
    # Bit ``flat`` set where the node emits a vertex or a triangle. A 3-D launch's linear thread
    # index is the node's row-major flat index, so a warp's lanes hold one word's bits
    # (``store_counted_ballot_bit``), and every thread reaches the ballot.
    i, j, k = wp.tid()
    counts = mc_node_counts(field, iso, table, i, j, k)
    store_counted_ballot_bit(
        out_words,
        out_word_counts,
        ravel_index(i, j, k, field.shape[1], field.shape[2]),
        counts[0] != 0 or counts[1] != 0,
    )


@wp.kernel
def marching_cubes_active_counts(
    field: wp.array3d[wp.Float],
    iso: wp.Float,
    table: wp.array[wp.int32],
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    out_nodes: wp.array[wp.int32],
    out_counts: wp.array[wp.vec2i],
) -> None:
    # One thread an active node, in node order: its flat index and ``mc_node_counts``, which the
    # caller scans inclusively in place.
    a = wp.int32(wp.tid())
    flat = nth_bit_position(words, word_ranks, a)
    i, j, k = unravel_index(flat, field.shape[1], field.shape[2])
    out_nodes[a] = flat
    out_counts[a] = mc_node_counts(field, iso, table, i, j, k)


@wp.kernel
def marching_cubes_emit_active(
    field: wp.array3d[wp.Float],
    iso: wp.Float,
    lower: Any,
    delta: Any,
    margin: wp.Float,
    table: wp.array[wp.int32],
    words: wp.array[wp.uint32],
    word_ranks: wp.array[wp.int32],
    nodes: wp.array[wp.int32],
    offsets: wp.array[wp.vec2i],
    out_vertices: wp.array[wp.vec3],
    out_faces: wp.array[wp.int32],
) -> None:
    # ``mc_emit_node`` at each active node, its totals the active scan's.
    a = wp.int32(wp.tid())
    i, j, k = unravel_index(nodes[a], field.shape[1], field.shape[2])
    mc_emit_node(
        field, iso, lower, delta, margin, table, offsets, words, word_ranks, offsets[a], i, j, k,
        out_vertices, out_faces,
    )  # fmt: skip


@wp.func
def shell_vertex(
    vertices: wp.array[wp.vec3],
    normal_sums: wp.array2d[wp.float64],
    sums: GroupSumPass,
    outside: wp.float32,
    inside: wp.float32,
    v: wp.int32,
    out_vertices: wp.array[wp.vec3],
) -> None:
    # Both layers of a thickened shell at vertex ``v``: the outward-displaced copy in the first
    # ``n_vertices`` slots and the inward-displaced one after it, so the second layer's vertex ``v``
    # is at ``v + n_vertices`` and the face emitters below can shift by a constant. The normal is
    # ``vertex_normals``' normalizing pass taken here (``normals.accumulated_row_normal``) over its
    # sums, so it is that function's normal bit for bit.
    n_vertices = vertices.shape[0]
    position = vertices[v]
    normal = accumulated_row_normal(normal_sums, sums, v)
    out_vertices[v] = position + outside * normal
    out_vertices[n_vertices + v] = position - inside * normal


@wp.func
def shell_face(
    faces: wp.array[wp.int32], n_vertices: wp.int32, f: wp.int32, out_faces: wp.array[wp.int32]
) -> None:
    # The two layers' triangles of face ``f``: the outer copy verbatim, the inner copy shifted by
    # ``n_vertices`` and **wound backwards**, because it faces into the shell rather than out of it.
    # Corners 0 and 1 are swapped.
    n_faces = faces.shape[0] // 3
    corner0, corner1, corner2 = corner_triple(faces, f)
    out_faces[3 * f] = corner0
    out_faces[3 * f + 1] = corner1
    out_faces[3 * f + 2] = corner2
    inner = 3 * (n_faces + f)
    out_faces[inner] = n_vertices + corner1
    out_faces[inner + 1] = n_vertices + corner0
    out_faces[inner + 2] = n_vertices + corner2


@wp.func
def shell_band(
    boundary_edges: wp.array2d[wp.int32],
    n_vertices: wp.int32,
    base: wp.int32,
    e: wp.int32,
    out_faces: wp.array[wp.int32],
) -> None:
    # The band closing the shell along boundary edge ``e``: two triangles spanning the outer edge
    # ``(a, b)`` and its inner copy. The winding follows the *directed* boundary edge, which
    # ``boundary.oriented_boundary_edges`` returns in the outer layer's own face winding -- so the
    # band inherits that orientation instead of guessing one, and the whole shell comes out
    # consistently wound. Verified on ``hemisphere`` and ``half_torus``: watertight, consistent, and
    # positive volume.
    outer_a = boundary_edges[e, 0]
    outer_b = boundary_edges[e, 1]
    inner_a = n_vertices + outer_a
    inner_b = n_vertices + outer_b
    slot = base + 6 * e
    out_faces[slot] = outer_a
    out_faces[slot + 1] = inner_b
    out_faces[slot + 2] = outer_b
    out_faces[slot + 3] = outer_a
    out_faces[slot + 4] = inner_a
    out_faces[slot + 5] = inner_b


@wp.kernel
def shell_mesh(
    vertices: wp.array[wp.vec3],
    normal_sums: wp.array2d[wp.float64],
    sums: GroupSumPass,
    outside: wp.float32,
    inside: wp.float32,
    faces: wp.array[wp.int32],
    boundary_edges: wp.array2d[wp.int32],
    out_vertices: wp.array[wp.vec3],
    out_faces: wp.array[wp.int32],
) -> None:
    # The whole thickened shell in one launch over ``n_vertices + n_faces + n_rim`` threads: the
    # three emitters write disjoint slots and read only the input, so each thread takes one vertex,
    # one face or one boundary edge by its range (``creation.revolve_mesh``'s layout).
    t = wp.int32(wp.tid())
    n_vertices = vertices.shape[0]
    n_faces = faces.shape[0] // 3
    if t < n_vertices:
        shell_vertex(vertices, normal_sums, sums, outside, inside, t, out_vertices)
    elif t < n_vertices + n_faces:
        shell_face(faces, n_vertices, t - n_vertices, out_faces)
    else:
        shell_band(boundary_edges, n_vertices, 6 * n_faces, t - n_vertices - n_faces, out_faces)


# -- level sets (``LevelSet``: marching tetrahedra on a body-centred cubic grid) -------------------
# ``function_level_set``: its kernels build unfused, each in a module of its own (``fuse_fp`` is a
# module option), so every vertex is Manifold's bit for bit.
#
# Grid points are ``(x, y, z, w)``: ``w = 1`` the cube corners, ``w = 0`` the centres half a cell
# back. Each point owns seven of its fourteen edges (``level_set_neighbor`` 0-6, the rest their
# opposites). The near-surface points go into Manifold's linear-probing hash table in index order
# (one thread, as ``canParallel = false`` inserts them), and the edge vertices and triangles are
# numbered in the table's slot order. Manifold 4 then sorts the vertices by a key (the point's
# index, then the edge's, 7 for a snapped point) and the triangles by their vertices, so the
# output follows from the grid alone; ``levelset._level_set_solid`` sorts them so on the host.

LEVEL_SET_OPEN = wp.uint64(0xFFFFFFFFFFFFFFFF)


LEVEL_SET_KS = wp.float64(0.25)


LEVEL_SET_KD = wp.float64(3.0)


@wp.func
def level_set_encode(p: wp.vec4i, pw: wp.vec3i) -> wp.uint64:
    # ``EncodeIndex``: a negative coordinate wraps as Manifold's unsigned casts do.
    return (
        wp.uint64(p[3])
        | (wp.uint64(p[2]) << wp.uint64(1))
        | (wp.uint64(p[1]) << wp.uint64(1 + pw[2]))
        | (wp.uint64(p[0]) << wp.uint64(1 + pw[2] + pw[1]))
    )


@wp.func
def level_set_decode(index: wp.uint64, pw: wp.vec3i) -> wp.vec4i:
    w = wp.int32(index & wp.uint64(1))
    rest = index >> wp.uint64(1)
    z = wp.int32(rest & ((wp.uint64(1) << wp.uint64(pw[2])) - wp.uint64(1)))
    rest = rest >> wp.uint64(pw[2])
    y = wp.int32(rest & ((wp.uint64(1) << wp.uint64(pw[1])) - wp.uint64(1)))
    rest = rest >> wp.uint64(pw[1])
    x = wp.int32(rest & ((wp.uint64(1) << wp.uint64(pw[0])) - wp.uint64(1)))
    return wp.vec4i(x, y, z, w)


@wp.func
def level_set_neighbor(base: wp.vec4i, i: wp.int32) -> wp.vec4i:
    # ``Neighbor``: the 14 neighbours, the first seven owned; ``w`` wrapping to the next cube.
    o = wp.vec4i(0, 0, 0, 1)
    if i == 1:
        o = wp.vec4i(1, 0, 0, 0)
    elif i == 2:
        o = wp.vec4i(0, 1, 0, 0)
    elif i == 3:
        o = wp.vec4i(0, 0, 1, 0)
    elif i == 4:
        o = wp.vec4i(-1, 0, 0, 1)
    elif i == 5:
        o = wp.vec4i(0, -1, 0, 1)
    elif i == 6:
        o = wp.vec4i(0, 0, -1, 1)
    elif i == 7:
        o = wp.vec4i(-1, -1, -1, 1)
    elif i == 8:
        o = wp.vec4i(-1, 0, 0, 0)
    elif i == 9:
        o = wp.vec4i(0, -1, 0, 0)
    elif i == 10:
        o = wp.vec4i(0, 0, -1, 0)
    elif i == 11:
        o = wp.vec4i(0, -1, -1, 1)
    elif i == 12:
        o = wp.vec4i(-1, 0, -1, 1)
    elif i == 13:
        o = wp.vec4i(-1, -1, 0, 1)
    n = base + o
    if n[3] == 2:
        n = n + wp.vec4i(1, 1, 1, 1)
        n[3] = 0
    return n


@wp.func
def level_set_position(g: wp.vec4i, origin: wp.vec3d, spacing: wp.vec3d) -> wp.vec3d:
    off = wp.where(g[3] == 1, wp.float64(0.0), wp.float64(-0.5))
    return wp.vec3d(
        origin[0] + spacing[0] * (wp.float64(g[0]) + off),
        origin[1] + spacing[1] * (wp.float64(g[1]) + off),
        origin[2] + spacing[2] * (wp.float64(g[2]) + off),
    )


@wp.func
def level_set_bound(p: wp.vec3d, origin: wp.vec3d, spacing: wp.vec3d, grid: wp.vec3i) -> wp.vec3d:
    # ``Bound``: clamped into the grid's box.
    out = wp.vec3d()
    for k in range(3):
        hi = origin[k] + spacing[k] * (wp.float64(grid[k]) - wp.float64(1.0))
        v = p[k]
        if v < origin[k]:
            v = origin[k]
        if hi < v:
            v = hi
        out[k] = v
    return out


@wp.func
def level_set_bounded(
    g: wp.vec4i,
    origin: wp.vec3d,
    spacing: wp.vec3d,
    grid: wp.vec3i,
    level: wp.float64,
    sdf: wp.Function,
) -> wp.float64:
    # ``BoundedSDF``: zero outside the grid, never positive on its boundary.
    lower = wp.min(wp.min(g[0], g[1]), g[2])
    upper = wp.min(wp.min(grid[0] - g[0], grid[1] - g[1]), grid[2] - g[2])
    bound_dist = wp.min(lower, upper - g[3])
    if bound_dist < 0:
        return wp.float64(0.0)
    d = sdf(level_set_position(g, origin, spacing)) - level
    if bound_dist == 0:
        if wp.float64(0.0) < d:
            return wp.float64(0.0)
    return d


@wp.func
def level_set_crossing_fraction(d0: wp.float64, d1: wp.float64) -> wp.float64:
    # ``CrossingFraction``: where the line through the two values crosses zero, from ``d0``'s
    # end; halving two finite values whose difference overflows keeps it representable.
    delta = d0 - d1
    if wp.isfinite(delta):
        return d0 / delta
    two = wp.float64(2.0)
    return (d0 / two) / (d0 / two - d1 / two)


@wp.func
def level_set_find_surface(
    p0_in: wp.vec3d,
    d0_in: wp.float64,
    p1_in: wp.vec3d,
    d1_in: wp.float64,
    tol: wp.float64,
    level: wp.float64,
    sdf: wp.Function,
) -> wp.vec3d:
    # ``FindSurface``: simplified ITP root finding along the edge, to within ``tol``.
    p0 = p0_in
    p1 = p1_in
    d0 = d0_in
    d1 = d1_in
    if d0 == wp.float64(0.0):
        return p0
    if d1 == wp.float64(0.0):
        return p1
    k = wp.float64(0.1)
    e = p0 - p1
    check = wp.float64(2.0) * tol / wp.sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2])
    frac = wp.float64(1.0)
    bi_frac = wp.float64(1.0)
    half = wp.float64(0.5)
    while frac > check:
        t = level_set_crossing_fraction(d0, d1) * (wp.float64(1.0) - k) + half * k
        r = bi_frac / frac - half
        x = t
        if not (wp.abs(t - half) < r):
            x = half - r * wp.where(t < half, wp.float64(1.0), wp.float64(-1.0))
        mid = wp.lerp(p0, p1, x)
        d = sdf(mid) - level
        if (d > wp.float64(0.0)) == (d0 > wp.float64(0.0)):
            d0 = d
            p0 = mid
            frac = frac * (wp.float64(1.0) - x)
        else:
            d1 = d
            p1 = mid
            frac = frac * x
        bi_frac = bi_frac / wp.float64(2.0)
    return wp.lerp(p0, p1, level_set_crossing_fraction(d0, d1))


@wp.func
def level_set_voxel(voxels: wp.array[wp.float64], g: wp.vec4i, pw: wp.vec3i) -> wp.float64:
    return voxels[wp.int64(level_set_encode(g + wp.vec4i(1, 1, 1, 0), pw))]


@wp.func
def level_set_same_side(a: wp.float64, b: wp.float64) -> wp.bool:
    return (a > wp.float64(0.0)) == (b > wp.float64(0.0))


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def level_set_insert(
    keys_in: wp.array[wp.uint64],
    n_entries: wp.int32,
    size: wp.int32,
    out_keys: wp.array[wp.uint64],
    out_slot_entry: wp.array[wp.int32],
) -> None:
    # The table as Manifold's serial ``Insert`` loop leaves it: each key in order into its hashed
    # slot or the next open one. One thread.
    mask = wp.uint64(size - 1)
    for e in range(n_entries):
        key = keys_in[e]
        slot = wp.int32(splitmix64_finalize(key) & mask)
        while out_keys[slot] != LEVEL_SET_OPEN:
            slot = (slot + 1) & (size - 1)
        out_keys[slot] = key
        out_slot_entry[slot] = e


@wp.func
def level_set_lookup(
    keys: wp.array[wp.uint64], slot_entry: wp.array[wp.int32], key: wp.uint64
) -> wp.int32:
    # ``operator[]``: the entry under ``key``, or -1 (the empty slot's default ``GridVert``).
    size = keys.shape[0]
    slot = wp.int32(splitmix64_finalize(key) & wp.uint64(size - 1))
    while True:
        k = keys[slot]
        if k == key:
            return slot_entry[slot]
        if k == LEVEL_SET_OPEN:
            return -1
        slot = (slot + 1) & (size - 1)
    return -1


@wp.func
def level_set_edge_target(
    voxels: wp.array[wp.float64],
    keys: wp.array[wp.uint64],
    slot_entry: wp.array[wp.int32],
    entry_distance: wp.array[wp.float64],
    entry_moved: wp.array[wp.int32],
    g: wp.vec4i,
    i: wp.int32,
    pw: wp.vec3i,
    distance: wp.float64,
) -> wp.vec2i:
    # ``ComputeVerts`` for one owned edge: ``(0, _)`` for no vertex, ``(1, moved vertex)`` for the
    # neighbour's snapped one, ``(2, _)`` for a new vertex on the edge.
    n = level_set_neighbor(g, i)
    e = level_set_lookup(keys, slot_entry, level_set_encode(n, pw))
    val = wp.float64(0.0)
    if e >= 0:
        val = entry_distance[e]
    else:
        val = level_set_voxel(voxels, n, pw)
    if level_set_same_side(val, distance):
        return wp.vec2i(0, 0)
    if e >= 0 and entry_moved[e] >= 0:
        return wp.vec2i(1, entry_moved[e])
    return wp.vec2i(2, 0)


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def level_set_count_verts(
    voxels: wp.array[wp.float64],
    keys: wp.array[wp.uint64],
    slot_entry: wp.array[wp.int32],
    entry_keys: wp.array[wp.uint64],
    entry_distance: wp.array[wp.float64],
    entry_moved: wp.array[wp.int32],
    pw: wp.vec3i,
    out_counts: wp.array[wp.int32],
) -> None:
    # Each slot's new edge vertices, numbered in slot order after the snapped ones.
    slot = wp.int32(wp.tid())
    e = slot_entry[slot]
    count = wp.int32(0)
    if e >= 0 and entry_moved[e] < 0:
        g = level_set_decode(entry_keys[e], pw)
        for i in range(7):
            target = level_set_edge_target(
                voxels, keys, slot_entry, entry_distance, entry_moved, g, i, pw, entry_distance[e]
            )
            if target[0] == 2:
                count += 1
    out_counts[slot] = count


@wp.func
def level_set_inside(entry_distance: wp.array[wp.float64], e: wp.int32) -> wp.int32:
    # ``GridVert::Inside``: a missing point's NaN distance counts as outside.
    if e >= 0 and entry_distance[e] > wp.float64(0.0):
        return 1
    return -1


@wp.func
def level_set_edge(edge_verts: wp.array[wp.int32], e: wp.int32, i: wp.int32) -> wp.int32:
    if e < 0:
        return -1
    return edge_verts[7 * e + i]


@wp.func
def level_set_neighbor_inside(
    entry_distance: wp.array[wp.float64], edge_verts: wp.array[wp.int32], e: wp.int32, i: wp.int32
) -> wp.int32:
    return level_set_inside(entry_distance, e) * wp.where(
        level_set_edge(edge_verts, e, i) == -1, 1, -1
    )


@wp.func
def tet_tri(table: wp.int32, i: wp.int32) -> wp.vec3i:
    # ``TetTri0`` / ``TetTri1``: a tetrahedron's triangles by its corners' inside bits.
    t = wp.vec3i(-1, -1, -1)
    if table == 0:
        if i == 1:
            t = wp.vec3i(0, 3, 4)
        elif i == 2:
            t = wp.vec3i(0, 1, 5)
        elif i == 3:
            t = wp.vec3i(1, 5, 3)
        elif i == 4:
            t = wp.vec3i(1, 4, 2)
        elif i == 5:
            t = wp.vec3i(1, 0, 3)
        elif i == 6:
            t = wp.vec3i(2, 5, 0)
        elif i == 7:
            t = wp.vec3i(5, 3, 2)
        elif i == 8:
            t = wp.vec3i(2, 3, 5)
        elif i == 9:
            t = wp.vec3i(0, 5, 2)
        elif i == 10:
            t = wp.vec3i(3, 0, 1)
        elif i == 11:
            t = wp.vec3i(2, 4, 1)
        elif i == 12:
            t = wp.vec3i(3, 5, 1)
        elif i == 13:
            t = wp.vec3i(5, 1, 0)
        elif i == 14:
            t = wp.vec3i(4, 3, 0)
    else:
        if i == 3:
            t = wp.vec3i(3, 4, 1)
        elif i == 5:
            t = wp.vec3i(3, 2, 1)
        elif i == 6:
            t = wp.vec3i(0, 4, 2)
        elif i == 9:
            t = wp.vec3i(2, 4, 0)
        elif i == 10:
            t = wp.vec3i(1, 2, 3)
        elif i == 12:
            t = wp.vec3i(1, 4, 3)
    return t


@wp.func
def level_set_tet_tris(
    tet: wp.vec4i,
    edges_a: wp.vec3i,
    edges_b: wp.vec3i,
    out_tris: wp.array[wp.vec3i],
    write: wp.int32,
    at: wp.int32,
) -> wp.int32:
    # ``CreateTris``: up to two triangles over the tetrahedron's six edge vertices (``edges_a``
    # then ``edges_b``), skipping a degenerate one; returns how many, written from ``at``.
    i = wp.where(tet[0] > 0, 1, 0) + wp.where(tet[1] > 0, 2, 0)
    i = i + wp.where(tet[2] > 0, 4, 0) + wp.where(tet[3] > 0, 8, 0)
    n = wp.int32(0)
    for table in range(2):
        tri = tet_tri(table, i)
        if tri[0] >= 0:
            v = wp.vec3i(0, 0, 0)
            for c in range(3):
                j = tri[c]
                v[c] = wp.where(j < 3, edges_a[j % 3], edges_b[j % 3])
            if v[0] != v[1] and v[1] != v[2] and v[2] != v[0]:
                if write != 0:
                    out_tris[at + n] = v
                n += 1
    return n


@wp.func
def level_set_slot_tris(
    keys: wp.array[wp.uint64],
    slot_entry: wp.array[wp.int32],
    entry_keys: wp.array[wp.uint64],
    entry_distance: wp.array[wp.float64],
    edge_verts: wp.array[wp.int32],
    pw: wp.vec3i,
    slot: wp.int32,
    out_tris: wp.array[wp.vec3i],
    write: wp.int32,
    at: wp.int32,
) -> wp.int32:
    # ``BuildTris`` for one slot: the six tetrahedra around its point's (1, 1, 1) edge.
    b = slot_entry[slot]
    if b < 0:
        return 0
    base = level_set_decode(entry_keys[b], pw)
    lead = base
    if lead[3] == 0:
        lead[3] = 1
    else:
        lead = lead + wp.vec4i(1, 1, 1, 1)
        lead[3] = 0
    tet = wp.vec4i(
        level_set_neighbor_inside(entry_distance, edge_verts, b, 0),
        level_set_inside(entry_distance, b),
        -2,
        -2,
    )
    this_index = base
    this_index[0] = this_index[0] + 1
    this_vert = level_set_lookup(keys, slot_entry, level_set_encode(this_index, pw))
    tet[2] = level_set_neighbor_inside(entry_distance, edge_verts, b, 1)
    n = wp.int32(0)
    for i in range(3):
        prev = (i + 2) % 3
        nxt = (i + 1) % 3
        this_index = lead
        this_index[prev] = this_index[prev] - 1
        next_vert = wp.int32(-1)
        if this_index[prev] >= 0:
            next_vert = level_set_lookup(keys, slot_entry, level_set_encode(this_index, pw))
        tet[3] = level_set_neighbor_inside(entry_distance, edge_verts, b, prev + 4)
        e0 = level_set_edge(edge_verts, b, 0)
        e3 = level_set_edge(edge_verts, next_vert, prev + 1)
        e5 = level_set_edge(edge_verts, b, prev + 4)
        edges1_a = wp.vec3i(
            e0, level_set_edge(edge_verts, b, i + 1), level_set_edge(edge_verts, next_vert, nxt + 4)
        )
        edges1_b = wp.vec3i(e3, level_set_edge(edge_verts, this_vert, i + 4), e5)
        this_vert = next_vert
        n += level_set_tet_tris(tet, edges1_a, edges1_b, out_tris, write, at + n)
        this_index = base
        this_index[nxt] = this_index[nxt] + 1
        next_vert = level_set_lookup(keys, slot_entry, level_set_encode(this_index, pw))
        tet[2] = tet[3]
        tet[3] = level_set_neighbor_inside(entry_distance, edge_verts, b, nxt + 1)
        edges2_a = wp.vec3i(e0, e5, level_set_edge(edge_verts, this_vert, i + 4))
        edges2_b = wp.vec3i(
            level_set_edge(edge_verts, next_vert, nxt + 4),
            e3,
            level_set_edge(edge_verts, b, nxt + 1),
        )
        this_vert = next_vert
        n += level_set_tet_tris(tet, edges2_a, edges2_b, out_tris, write, at + n)
        tet[2] = tet[3]
    return n


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def level_set_count_tris(
    keys: wp.array[wp.uint64],
    slot_entry: wp.array[wp.int32],
    entry_keys: wp.array[wp.uint64],
    entry_distance: wp.array[wp.float64],
    edge_verts: wp.array[wp.int32],
    pw: wp.vec3i,
    out_tris: wp.array[wp.vec3i],
    out_counts: wp.array[wp.int32],
) -> None:
    slot = wp.int32(wp.tid())
    out_counts[slot] = level_set_slot_tris(
        keys, slot_entry, entry_keys, entry_distance, edge_verts, pw, slot, out_tris, 0, 0
    )


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def level_set_write_tris(
    keys: wp.array[wp.uint64],
    slot_entry: wp.array[wp.int32],
    entry_keys: wp.array[wp.uint64],
    entry_distance: wp.array[wp.float64],
    edge_verts: wp.array[wp.int32],
    pw: wp.vec3i,
    offsets: wp.array[wp.int32],
    out_tris: wp.array[wp.vec3i],
) -> None:
    slot = wp.int32(wp.tid())
    level_set_slot_tris(
        keys,
        slot_entry,
        entry_keys,
        entry_distance,
        edge_verts,
        pw,
        slot,
        out_tris,
        1,
        offsets[slot],
    )


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def level_set_entries(
    offsets: wp.array[wp.int32],
    moved_flag: wp.array[wp.int32],
    mask: wp.array[wp.int32],
    out_keys: wp.array[wp.uint64],
    out_moved: wp.array[wp.int32],
    out_edge_verts: wp.array[wp.int32],
) -> None:
    # The kept points in index order (those whose scanned flag steps ``offsets``): key, snapped
    # flag (numbered by the caller's scan), and their crossing edges marked -2.
    idx = wp.int32(wp.tid())
    e = offsets[idx]
    if offsets[idx + 1] == e:
        return
    out_keys[e] = wp.uint64(idx)
    out_moved[e] = moved_flag[idx]
    for i in range(7):
        out_edge_verts[7 * e + i] = wp.where((mask[idx] >> i) & 1 != 0, -2, -1)


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def level_set_number_moved(
    moved_offsets: wp.array[wp.int32],
    entry_keys: wp.array[wp.uint64],
    voxels: wp.array[wp.float64],
    pw: wp.vec3i,
    moved_pos_dense: wp.array[wp.vec3d],
    out_moved: wp.array[wp.int32],
    out_distance: wp.array[wp.float64],
    out_edge_verts: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3d],
    out_vertex_keys: wp.array[wp.uint64],
) -> None:
    # Snapped points' vertex numbers (``NearSurface``'s serial counter) and sort keys (the
    # point's index, then 7 past its seven edges), their crossing edges set to that vertex and
    # the rest cleared; every entry's distance from the voxels.
    e = wp.int32(wp.tid())
    key = entry_keys[e]
    g = level_set_decode(key, pw)
    out_distance[e] = level_set_voxel(voxels, g, pw)
    moved = wp.int32(-1)
    if moved_offsets[e + 1] != moved_offsets[e]:
        moved = moved_offsets[e]
        out_positions[moved] = moved_pos_dense[wp.int32(key)]
        out_vertex_keys[moved] = key * wp.uint64(8) + wp.uint64(7)
    out_moved[e] = moved
    for i in range(7):
        v = out_edge_verts[7 * e + i]
        if moved >= 0 and v == -2:
            out_edge_verts[7 * e + i] = moved
        else:
            out_edge_verts[7 * e + i] = -1


_LEVEL_SET_KERNELS: dict[object, tuple[object, object, object]] = {}


def level_set_kernels(sdf: object) -> tuple[object, object, object]:
    """
    Return the level set's kernels that evaluate ``sdf``.

    Voxels, near-surface points and edge vertices: one unfused module per function, built on
    first use.
    """
    cached = _LEVEL_SET_KERNELS.get(sdf)
    if cached is not None:
        return cached
    tag = "".join(c if c.isalnum() else "_" for c in getattr(sdf, "key", "sdf"))

    def voxels(
        origin: wp.vec3d,
        spacing: wp.vec3d,
        grid: wp.vec3i,
        pw: wp.vec3i,
        level: wp.float64,
        out_voxels: wp.array[wp.float64],
    ) -> None:
        # Every voxel's bounded value, the grid padded by one point each way.
        idx = wp.int32(wp.tid())
        g = level_set_decode(wp.uint64(idx), pw) - wp.vec4i(1, 1, 1, 0)
        out_voxels[idx] = level_set_bounded(g, origin, spacing, grid, level, sdf)

    def near_surface(
        voxels: wp.array[wp.float64],
        origin: wp.vec3d,
        spacing: wp.vec3d,
        grid: wp.vec3i,
        pw: wp.vec3i,
        level: wp.float64,
        tol: wp.float64,
        out_keep: wp.array[wp.int32],
        out_moved: wp.array[wp.int32],
        out_moved_pos: wp.array[wp.vec3d],
        out_mask: wp.array[wp.int32],
    ) -> None:
        # ``NearSurface``: whether the point has a crossing edge, and whether it snaps onto the
        # surface (taking every crossing edge's vertex) within a quarter cell.
        idx = wp.int32(wp.tid())
        g = level_set_decode(wp.uint64(idx), pw)
        out_keep[idx] = 0
        out_moved[idx] = 0
        out_mask[idx] = 0
        if g[0] > grid[0] or g[1] > grid[1] or g[2] > grid[2]:
            return
        distance = level_set_voxel(voxels, g, pw)
        # The scan of the owned edges: their crossing bits, whether any crosses, the crossing
        # neighbour farthest from the level and its value, and how many opposite edges cross too.
        mask = wp.int32(0)
        keep = wp.int32(0)
        v_max = wp.float64(0.0)
        closest = wp.int32(-1)
        opposed = wp.int32(0)
        for i in range(7):
            val = level_set_voxel(voxels, level_set_neighbor(g, i), pw)
            val_op = level_set_voxel(voxels, level_set_neighbor(g, i + 7), pw)
            if not level_set_same_side(val, distance):
                mask = mask | (1 << i)
                keep = 1
                if not level_set_same_side(val_op, distance):
                    opposed += 1
                if wp.abs(val) > LEVEL_SET_KD * wp.abs(distance) and wp.abs(val) > wp.abs(v_max):
                    v_max = val
                    closest = i
            elif (
                not level_set_same_side(val_op, distance)
                and wp.abs(val_op) > LEVEL_SET_KD * wp.abs(distance)
                and wp.abs(val_op) > wp.abs(v_max)
            ):
                v_max = val_op
                closest = i + 7
        if closest >= 0 and opposed <= 3:
            grid_pos = level_set_position(g, origin, spacing)
            n = level_set_neighbor(g, closest)
            pos = level_set_find_surface(
                grid_pos, distance, level_set_position(n, origin, spacing), v_max, tol, level, sdf
            )
            d = pos - grid_pos
            if (
                wp.abs(d[0]) < LEVEL_SET_KS * spacing[0]
                and wp.abs(d[1]) < LEVEL_SET_KS * spacing[1]
                and wp.abs(d[2]) < LEVEL_SET_KS * spacing[2]
            ):
                out_moved[idx] = 1
                out_moved_pos[idx] = level_set_bound(pos, origin, spacing, grid)
                keep = 1
        out_keep[idx] = keep
        out_mask[idx] = mask

    def edge_verts(
        voxels: wp.array[wp.float64],
        keys: wp.array[wp.uint64],
        slot_entry: wp.array[wp.int32],
        entry_keys: wp.array[wp.uint64],
        entry_distance: wp.array[wp.float64],
        entry_moved: wp.array[wp.int32],
        offsets: wp.array[wp.int32],
        n_moved: wp.int32,
        origin: wp.vec3d,
        spacing: wp.vec3d,
        grid: wp.vec3i,
        pw: wp.vec3i,
        level: wp.float64,
        tol: wp.float64,
        out_edge_verts: wp.array[wp.int32],
        out_positions: wp.array[wp.vec3d],
        out_vertex_keys: wp.array[wp.uint64],
    ) -> None:
        # ``ComputeVerts``: each unsnapped point's crossing edges take the neighbour's snapped
        # vertex or a new one on the surface, numbered in slot order, its sort key the point's
        # index then the edge's.
        slot = wp.int32(wp.tid())
        e = slot_entry[slot]
        if e < 0 or entry_moved[e] >= 0:
            return
        g = level_set_decode(entry_keys[e], pw)
        distance = entry_distance[e]
        position = level_set_position(g, origin, spacing)
        at = n_moved + offsets[slot]
        for i in range(7):
            target = level_set_edge_target(
                voxels, keys, slot_entry, entry_distance, entry_moved, g, i, pw, distance
            )
            if target[0] == 1:
                out_edge_verts[7 * e + i] = target[1]
            elif target[0] == 2:
                n = level_set_neighbor(g, i)
                e2 = level_set_lookup(keys, slot_entry, level_set_encode(n, pw))
                val = wp.float64(0.0)
                if e2 >= 0:
                    val = entry_distance[e2]
                else:
                    val = level_set_voxel(voxels, n, pw)
                pos = level_set_find_surface(
                    position, distance, level_set_position(n, origin, spacing), val, tol, level, sdf
                )
                out_positions[at] = level_set_bound(pos, origin, spacing, grid)
                edge = wp.int32(i)
                out_vertex_keys[at] = entry_keys[e] * wp.uint64(8) + wp.uint64(edge)
                out_edge_verts[7 * e + i] = at
                at += 1

    options = {"fuse_fp": False}
    built = tuple(
        wp.kernel(
            f,
            name=f"level_set_{f.__name__}_{tag}",
            enable_backward=False,
            module="unique",
            module_options=options,
        )
        for f in (voxels, near_surface, edge_verts)
    )
    for kernel in built:
        kernel_array.USER_FUNCTION_MODULES.add(kernel.module.name)
    _LEVEL_SET_KERNELS[sdf] = built
    return built


# The classic extraction's kernels at each field precision, keyed by the field's dtype: a
# ``float32`` field with ``wp.vec3`` corners (Warp's arithmetic), a ``float64`` one with
# ``wp.vec3d``.
MARCHING_CUBES_COUNTS: OverloadTable
MARCHING_CUBES_EMIT: OverloadTable
MARCHING_CUBES_ACTIVE: OverloadTable
MARCHING_CUBES_ACTIVE_COUNTS: OverloadTable
MARCHING_CUBES_EMIT_ACTIVE: OverloadTable


def _register_overloads() -> None:
    """Instantiate every concrete overload of this module's generic kernels."""
    global MARCHING_CUBES_COUNTS, MARCHING_CUBES_EMIT, MARCHING_CUBES_ACTIVE
    global MARCHING_CUBES_ACTIVE_COUNTS, MARCHING_CUBES_EMIT_ACTIVE
    i32 = wp.array[wp.int32]
    u32 = wp.array[wp.uint32]
    pairs = wp.array[wp.vec2i]
    out = [wp.array[wp.vec3], i32]
    precisions = {wp.float32: wp.vec3, wp.float64: wp.vec3d}
    MARCHING_CUBES_COUNTS = OverloadTable(
        marching_cubes_counts, {d: [wp.array3d[d], d, i32, pairs] for d in precisions}
    )
    MARCHING_CUBES_EMIT = OverloadTable(
        marching_cubes_emit,
        {d: [wp.array3d[d], d, v, v, d, i32, pairs, u32, i32, *out] for d, v in precisions.items()},
    )
    MARCHING_CUBES_ACTIVE = OverloadTable(
        marching_cubes_active, {d: [wp.array3d[d], d, i32, u32, i32] for d in precisions}
    )
    MARCHING_CUBES_ACTIVE_COUNTS = OverloadTable(
        marching_cubes_active_counts,
        {d: [wp.array3d[d], d, i32, u32, i32, i32, pairs] for d in precisions},
    )
    MARCHING_CUBES_EMIT_ACTIVE = OverloadTable(
        marching_cubes_emit_active,
        {
            d: [wp.array3d[d], d, v, v, d, i32, u32, i32, i32, pairs, *out]
            for d, v in precisions.items()
        },
    )


_register_overloads()
