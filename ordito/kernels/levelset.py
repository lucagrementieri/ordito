from typing import Any

import warp as wp
from warp.geometry import IsoSurfaceMarchingCubes

from ordito.constants import (
    FLOAT32_INF_CONSTANT,
    FLOAT64_INF_CONSTANT,
    TOLERANCE_MERGE,
    TOLERANCE_MERGE_CONSTANT,
)
from ordito.kernels import array as kernel_array
from ordito.kernels.algorithms.packed_tree import packed_tree_closest_alone, searched_position
from ordito.kernels.array import (
    OverloadTable,
    bit_rank,
    lattice_bit,
    lattice_position,
    nth_bit_position,
    ravel_index,
    store_counted_ballot_bit,
    unravel_index,
    walk_item,
)
from ordito.kernels.normals import accumulated_row_normal
from ordito.kernels.proximity import (
    RUN_FACES,
    closest_face_by,
    closest_offset_d,
    closest_point_query,
    closest_point_query_within,
    lattice_walk_point,
    nearest_distance_in_runs,
    nearest_offset_listed,
)
from ordito.kernels.reduce import GroupSumPass
from ordito.kernels.triangles import corner_triple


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
# Signed-distance level sets on a corner lattice, whose distances are searched for in a band.
#
# ``signed_distance_level_set`` extracts, bit for bit, the surface of the dense lattice of
# ``proximity.signed_distance_grid`` values without evaluating that field everywhere. Marching
# cubes reads a node's value only where an edge from it crosses ``iso``, and both ends of such an
# edge lie within one cell diagonal of the level; everywhere else only the node's side of ``iso``
# matters. So the closest-point search is capped at ``|iso|`` plus a cell diagonal, and a miss is
# stored as that cap on the node's own side, which is a bit a node (``_common.lattice_inside``).
# Under the cap the search visits a subset of the uncapped search's nodes in the same order, and
# its strict ``<`` keeps the first of equal distances, so a hit is the uncapped answer bit for bit.
# The sign over an open surface can change away from the surface, so a capped node can still end a
# crossing edge; ``resolve_crossing_endpoints`` re-queries exactly those uncapped.
# ---------------------------------------------------------------------------------------------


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
    # Every lattice kernel of the band forms its node's position from ``(lower, step)``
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
def signed_value(
    distance: wp.float32, inside: wp.array3d[wp.uint32], i: wp.int32, j: wp.int32, k: wp.int32
) -> wp.float32:
    # ``proximity.signed_distance_to``'s tail: positive within the merge tolerance of the
    # surface, else negative inside.
    negative = distance > TOLERANCE_MERGE_CONSTANT and lattice_bit(inside, wp.vec3i(i, j, k))
    return wp.where(negative, -distance, distance)


@wp.func
def crosses(
    distance: wp.array3d[wp.float32],
    inside: wp.array3d[wp.uint32],
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
    above: wp.bool,
    iso: wp.float32,
) -> wp.bool:
    # Whether node ``(i, j, k)``'s signed value lies on the other side of ``iso`` from ``above``.
    return (signed_value(distance[i, j, k], inside, i, j, k) >= iso) != above


@wp.func
def ends_crossing_past_cap(
    distance: wp.array3d[wp.float32],
    inside: wp.array3d[wp.uint32],
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
    cap: wp.float32,
    iso: wp.float32,
) -> wp.bool:
    """Whether capped node ``(i, j, k)`` has an axis neighbour on the other side of ``iso``."""
    value = signed_value(distance[i, j, k], inside, i, j, k)
    crossing = False
    if wp.abs(value) >= cap:
        above = value >= iso
        if i > 0:
            crossing = crossing or crosses(distance, inside, i - 1, j, k, above, iso)
        if i + 1 < distance.shape[0]:
            crossing = crossing or crosses(distance, inside, i + 1, j, k, above, iso)
        if j > 0:
            crossing = crossing or crosses(distance, inside, i, j - 1, k, above, iso)
        if j + 1 < distance.shape[1]:
            crossing = crossing or crosses(distance, inside, i, j + 1, k, above, iso)
        if k > 0:
            crossing = crossing or crosses(distance, inside, i, j, k - 1, above, iso)
        if k + 1 < distance.shape[2]:
            crossing = crossing or crosses(distance, inside, i, j, k + 1, above, iso)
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
    inside: wp.array3d[wp.uint32],
    out_field: wp.array3d[wp.float32],
) -> None:
    # The field marching cubes reads: every node as signed, except a capped node with an axis
    # neighbour on the other side of ``iso`` -- an edge marching cubes interpolates across -- which
    # gets its exact distance from the uncapped search. Only a field that is not 1-Lipschitz (signed
    # over an open surface) has one. A node's signed value (``signed_value``) is
    # formed where it is read, its own and its neighbours', rather than stored by a pass of its own.
    i, j, k = wp.tid()
    d = distance[i, j, k]
    if ends_crossing_past_cap(distance, inside, i, j, k, cap, iso):
        p = lattice_position(lower, step, i, j, k)
        face, u, v = closest_face_by(packed_tree_closest_alone, mesh, tree, p, FLOAT32_INF_CONSTANT)
        d = wp.length(p - searched_position(mesh, tree, face, u, v))
    out_field[i, j, k] = signed_value(d, inside, i, j, k)


@wp.kernel(enable_backward=False)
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


@wp.kernel(enable_backward=False)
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
    inside: wp.array3d[wp.uint32],
    out_field: wp.array3d[wp.float32],
) -> None:
    # ``resolve_crossing_endpoints`` over the same tree, a warp a node (CUDA only): its lanes read
    # one node, so all of them search or none does.
    i, j, k_lane = wp.tid()
    k = k_lane // RUN_FACES
    lane = k_lane % RUN_FACES
    d = distance[i, j, k]
    if ends_crossing_past_cap(distance, inside, i, j, k, cap, iso):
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
        out_field[i, j, k] = signed_value(d, inside, i, j, k)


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
    # Over ``tree`` the ``float32`` value bounds one shared walk that lists the faces to measure
    # (``nearest_offset_listed``, the same level set): whole calls 0.66-0.88x of the query and
    # re-search the mesh's own tree takes (2026-12-30). Measured on bunny with those: the six-edge
    # test refines 0.55-0.7x the time of refining every node within 1.5 edges of ``iso``; a
    # ``float64`` bounding-box bound skipping the exact distance of faces no nearer than the best so
    # far changed nothing (1.04x), so the walk, not the ``float64`` arithmetic, is what costs; and
    # the ``float32`` query's face alone, without the re-search, moves a vertex of
    # ``sphere_irregular`` at ``-0.05`` (worst 1.7e-7 -> 2.2e-7), its face not the nearest on a
    # needle.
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
        distance = FLOAT64_INF_CONSTANT + wp.float64(0.0)
        if tree:
            distance = wp.length(nearest_offset_listed(mesh, tree, p, wp.float64(reach)))
        if not distance < FLOAT64_INF_CONSTANT:
            _closest, _distance, face = closest_point_query_within(
                mesh, tree, query_point, reach, FLOAT32_INF_CONSTANT
            )
            if face >= 0:
                distance = wp.length(closest_offset_d(mesh, face, p))
        if distance < FLOAT64_INF_CONSTANT:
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
# ``_common.marching_cubes_table``; the edge-owner layout is derived from them.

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
# opposites). Manifold keeps the near-surface points in a hash table filled by one thread, then
# sorts the vertices by a key (the point's index, then the edge's) and the triangles by their
# vertices, so its output follows from the grid alone. Here a point's entry is read off the scan
# that kept it (``level_set_entry``), the vertices are numbered in the keys' order to begin with,
# and the triangles are sorted a least vertex at a time (``level_set_order_tris``). Against the
# table, the sorts and the pairing on the host: 0.03-0.2x on CUDA, 0.45-0.6x on the CPU.

# The bit of a point's mask past its seven owned edges': it is snapped onto the surface.
LEVEL_SET_MOVED = wp.int32(1 << 7)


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


@wp.func
def level_set_entry(offsets: wp.array[wp.int32], key: wp.uint64) -> wp.int32:
    # The entry of the grid point under ``key`` in the scan ``offsets`` of the kept points, or -1
    # for one not kept or outside the grid (a negative coordinate's key is past every point's).
    if key >= wp.uint64(offsets.shape[0] - 1):
        return -1
    idx = wp.int32(key)
    e = offsets[idx]
    return wp.where(offsets[idx + 1] != e, e, -1)


@wp.func
def level_set_snapped(masks: wp.array[wp.int32], key: wp.uint64) -> wp.bool:
    # Whether the point under ``key`` is one of the grid's, snapped onto the surface.
    if key >= wp.uint64(masks.shape[0]):
        return False
    return masks[wp.int32(key)] & LEVEL_SET_MOVED != 0


@wp.func
def level_set_edge(edge_verts: wp.array[wp.int32], e: wp.int32, i: wp.int32) -> wp.int32:
    if e < 0:
        return -1
    return edge_verts[7 * e + i]


@wp.func
def level_set_neighbor_inside(
    inside: wp.int32, edge_verts: wp.array[wp.int32], e: wp.int32, i: wp.int32
) -> wp.int32:
    # ``GridVert::NeighborInside`` of an entry whose own side is ``inside`` (1 or -1).
    return inside * wp.where(edge_verts[7 * e + i] == -1, 1, -1)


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
    rows: wp.array[wp.int32],
    out_tris: wp.array[wp.vec3i],
) -> None:
    # ``CreateTris``: up to two triangles over the tetrahedron's six edge vertices (``edges_a``
    # then ``edges_b``), skipping a degenerate one, each turned to start at its least vertex.
    # Counted into ``rows[least + 1]``, or, given ``out_tris``, written at the row's cursor.
    i = wp.where(tet[0] > 0, 1, 0) + wp.where(tet[1] > 0, 2, 0)
    i = i + wp.where(tet[2] > 0, 4, 0) + wp.where(tet[3] > 0, 8, 0)
    for table in range(2):
        tri = tet_tri(table, i)
        if tri[0] >= 0:
            v = wp.vec3i(0, 0, 0)
            for c in range(3):
                j = tri[c]
                v[c] = wp.where(j < 3, edges_a[j % 3], edges_b[j % 3])
            if v[0] != v[1] and v[1] != v[2] and v[2] != v[0]:
                least = wp.min(v)
                if out_tris.shape[0] == 0:
                    wp.atomic_add(rows, least + 1, 1)
                else:
                    if v[1] == least:
                        v = wp.vec3i(v[1], v[2], v[0])
                    elif v[2] == least:
                        v = wp.vec3i(v[2], v[0], v[1])
                    out_tris[wp.atomic_add(rows, least, 1)] = v


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def level_set_tris(
    voxels: wp.array[wp.float64],
    offsets: wp.array[wp.int32],
    entry_keys: wp.array[wp.int32],
    edge_verts: wp.array[wp.int32],
    pw: wp.vec3i,
    rows: wp.array[wp.int32],
    out_tris: wp.array[wp.vec3i],
) -> None:
    # ``BuildTris`` for one entry: the six tetrahedra around its point's (1, 1, 1) edge. Launched
    # twice: with an empty ``out_tris`` it counts each vertex's triangles (those it is the least
    # vertex of) into ``rows`` a slot late, and with the scanned ``rows`` it writes them there,
    # advancing each row's start to its end.
    b = wp.int32(wp.tid())
    base = level_set_decode(wp.uint64(entry_keys[b]), pw)
    inside = wp.where(level_set_voxel(voxels, base, pw) > wp.float64(0.0), 1, -1)
    lead = base
    if lead[3] == 0:
        lead[3] = 1
    else:
        lead = lead + wp.vec4i(1, 1, 1, 1)
        lead[3] = 0
    tet = wp.vec4i(level_set_neighbor_inside(inside, edge_verts, b, 0), inside, -2, -2)
    this_index = base
    this_index[0] = this_index[0] + 1
    this_vert = level_set_entry(offsets, level_set_encode(this_index, pw))
    tet[2] = level_set_neighbor_inside(inside, edge_verts, b, 1)
    e0 = edge_verts[7 * b]
    for i in range(3):
        prev = (i + 2) % 3
        nxt = (i + 1) % 3
        this_index = lead
        this_index[prev] = this_index[prev] - 1
        next_vert = wp.int32(-1)
        if this_index[prev] >= 0:
            next_vert = level_set_entry(offsets, level_set_encode(this_index, pw))
        tet[3] = level_set_neighbor_inside(inside, edge_verts, b, prev + 4)
        e3 = level_set_edge(edge_verts, next_vert, prev + 1)
        e5 = edge_verts[7 * b + prev + 4]
        edges1_a = wp.vec3i(
            e0, edge_verts[7 * b + i + 1], level_set_edge(edge_verts, next_vert, nxt + 4)
        )
        edges1_b = wp.vec3i(e3, level_set_edge(edge_verts, this_vert, i + 4), e5)
        this_vert = next_vert
        level_set_tet_tris(tet, edges1_a, edges1_b, rows, out_tris)
        this_index = base
        this_index[nxt] = this_index[nxt] + 1
        next_vert = level_set_entry(offsets, level_set_encode(this_index, pw))
        tet[2] = tet[3]
        tet[3] = level_set_neighbor_inside(inside, edge_verts, b, nxt + 1)
        edges2_a = wp.vec3i(e0, e5, level_set_edge(edge_verts, this_vert, i + 4))
        edges2_b = wp.vec3i(
            level_set_edge(edge_verts, next_vert, nxt + 4), e3, edge_verts[7 * b + nxt + 1]
        )
        this_vert = next_vert
        level_set_tet_tris(tet, edges2_a, edges2_b, rows, out_tris)
        tet[2] = tet[3]


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def level_set_order_tris(
    row_ends: wp.array[wp.int32],
    tris: wp.array[wp.vec3i],
    out_faces: wp.array[wp.int32],
    out_dropped: wp.array[wp.int32],
) -> None:
    # The triangles in the order of their vertices: each one's rank among those sharing its least
    # vertex, whose row ``level_set_tris`` filled in arrival order. ``CreateHalfedges`` first drops
    # opposed pairs, triangles over the same vertices wound opposite ways: the k-th copy of one
    # goes where the other winding has more than k. Such a triangle is written as its least
    # vertex three times, for the caller to compact away.
    t = wp.int32(wp.tid())
    tri = tris[t]
    start = wp.int32(0)
    if tri[0] > 0:
        start = row_ends[tri[0] - 1]
    rank = wp.int32(0)
    copies = wp.int32(0)
    opposed = wp.int32(0)
    for s in range(start, row_ends[tri[0]]):
        other = tris[s]
        if other[1] == tri[1] and other[2] == tri[2]:
            if s < t:
                copies += 1
        elif other[1] < tri[1] or (other[1] == tri[1] and other[2] < tri[2]):
            rank += 1
        if other[1] == tri[2] and other[2] == tri[1]:
            opposed += 1
    at = 3 * (start + rank + copies)
    if copies < opposed:
        tri = wp.vec3i(tri[0], tri[0], tri[0])
        out_dropped[0] = 1
    for c in range(3):
        out_faces[at + c] = tri[c]


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def level_set_entries(
    offsets: wp.array[wp.int32],
    masks: wp.array[wp.int32],
    pw: wp.vec3i,
    out_keys: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # The kept points in index order (those whose scanned flag steps ``offsets``): each one's index
    # and how many vertices it makes, one if it is snapped and otherwise one a crossing edge whose
    # far end is not. Scanned, the counts number the vertices by point, then edge.
    idx = wp.int32(wp.tid())
    e = offsets[idx]
    if offsets[idx + 1] == e:
        return
    out_keys[e] = idx
    mask = masks[idx]
    count = wp.int32(0)
    if mask & LEVEL_SET_MOVED != 0:
        count = 1
    else:
        g = level_set_decode(wp.uint64(idx), pw)
        for i in range(7):
            if (mask >> i) & 1 != 0:
                key = level_set_encode(level_set_neighbor(g, i), pw)
                if not level_set_snapped(masks, key):
                    count += 1
    out_counts[e] = count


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
        out_moved_pos: wp.array[wp.vec3d],
        out_masks: wp.array[wp.int32],
    ) -> None:
        # ``NearSurface``: whether the point has a crossing edge (their bits in its mask), and
        # whether it snaps onto the surface (``LEVEL_SET_MOVED``; it then takes every crossing
        # edge's vertex) within a quarter cell.
        idx = wp.int32(wp.tid())
        g = level_set_decode(wp.uint64(idx), pw)
        out_keep[idx] = 0
        out_masks[idx] = 0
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
                mask = mask | LEVEL_SET_MOVED
                out_moved_pos[idx] = level_set_bound(pos, origin, spacing, grid)
                keep = 1
        out_keep[idx] = keep
        out_masks[idx] = mask

    def edge_verts(
        voxels: wp.array[wp.float64],
        offsets: wp.array[wp.int32],
        masks: wp.array[wp.int32],
        moved_pos: wp.array[wp.vec3d],
        entry_keys: wp.array[wp.int32],
        vert_offsets: wp.array[wp.int32],
        origin: wp.vec3d,
        spacing: wp.vec3d,
        grid: wp.vec3i,
        pw: wp.vec3i,
        level: wp.float64,
        tol: wp.float64,
        out_edge_verts: wp.array[wp.int32],
        out_positions: wp.array[wp.vec3d],
    ) -> None:
        # ``ComputeVerts``: a snapped point's vertex, which its crossing edges all take; another
        # point's crossing edges take their far end's snapped vertex or a new one on the surface.
        # The edges that do not cross hold -1.
        e = wp.int32(wp.tid())
        idx = entry_keys[e]
        mask = masks[idx]
        at = vert_offsets[e]
        moved = mask & LEVEL_SET_MOVED != 0
        if moved:
            out_positions[at] = moved_pos[idx]
        g = level_set_decode(wp.uint64(idx), pw)
        distance = level_set_voxel(voxels, g, pw)
        position = level_set_position(g, origin, spacing)
        for i in range(7):
            vert = wp.int32(-1)
            if (mask >> i) & 1 != 0:
                vert = at
                if not moved:
                    n = level_set_neighbor(g, i)
                    key = level_set_encode(n, pw)
                    if level_set_snapped(masks, key):
                        vert = vert_offsets[offsets[wp.int32(key)]]
                    else:
                        pos = level_set_find_surface(
                            position,
                            distance,
                            level_set_position(n, origin, spacing),
                            level_set_voxel(voxels, n, pw),
                            tol,
                            level,
                            sdf,
                        )
                        out_positions[at] = level_set_bound(pos, origin, spacing, grid)
                        at += 1
            out_edge_verts[7 * e + i] = vert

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
