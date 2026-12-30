"""
Kernels for the three heat-diffusion solvers of [`ordito.heat`][ordito.heat].

Everything runs in ``float64``: far from the source the diffused field decays exponentially and
would underflow ``float32``, destroying the gradient direction and collapsing the far field. The
per-face half-cotangent weights are reused from ``ordito.laplacian`` (they are ``O(1)`` and
numerically safe in ``float32``); only the assembled operators, the diffused field and the linear
solves need double precision.

Three sections, in the order their wrappers appear: the scalar heat method's diffusion and gradient
normalization, the signed method's curve seeding and level-set constraints, and the vector method's
transport, extension and log map. They share `face_unit_gradient`, `tangent_to_world` and the
``float64`` convention, which is why they are one module rather than three.
"""

import math

import warp as wp

from ordito.constants import INT32_MAX_CONSTANT, TILE_1D, TOLERANCE_ZERO_CONSTANT
from ordito.kernels.array import (
    LOOP_CONDITION,
    LOOP_PROGRESS,
    LOOP_ROUND,
    OverloadTable,
    advance_round_loop,
    append_slot,
    cross2,
    csr_key,
    csr_row_long,
    declare_block_dims,
    declare_lazy_kernels,
    declare_map_signatures,
    divide_if_positive,
    map_probe,
    next_up,
    offset_owner,
    to_vec2,
    to_vec2d,
    to_vec3,
    to_vec3d,
    unique_edge_row,
)
from ordito.kernels.halfedge import halfedge_endpoints, halfedge_next, halfedge_prev, mate_halfedge
from ordito.kernels.laplacian import (
    connection_offdiagonal,
    cotmatrix_offdiagonal,
    pattern_row_on_rim,
    pattern_run_end,
    store_half_cotangents,
    store_half_cotangents_float64,
)
from ordito.kernels.linalg import shift_factor, shifted_block_entry, shifted_scalar_entry
from ordito.kernels.points import cloud_frame, cloud_neighbor
from ordito.kernels.predicates import (
    complex_product,
    ordered_dot,
    polar_unit,
    stable_length,
    stable_normalize,
    unit_tangent,
    vector_angle,
    world_to_tangent,
)
from ordito.kernels.reduce import (
    GroupSumPass,
    block_barrier,
    block_chunk,
    block_chunk_1d,
    block_max,
    block_min,
    block_sum,
    store_sum_and_count,
)
from ordito.kernels.scatter import (
    ARRIVAL_POOL_UNIFORM,
    add_corner_triple,
    add_or_store_corner_triple,
    scatter_add_vector,
)
from ordito.kernels.triangles import (
    corner_triple,
    face_normals_and_area,
    face_unit_gradient,
    face_vertices,
    face_vertices_vec3d,
    face_voronoi_areas,
)

wp.set_module_options({"enable_backward": False})


@wp.kernel
def heat_face_terms(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    write_cot: wp.int32,
    write_cot_float64: wp.int32,
    voronoi_mass: wp.int32,
    out_cot: wp.array2d[wp.float32],
    out_cot_float64: wp.array2d[wp.float64],
    out_normals: wp.array[wp.vec3],
    out_areas: wp.array[wp.float32],
    out_area_sums: wp.array[wp.float64],
) -> None:
    # Every per-face quantity the heat operators read, in one pass: the ``float32`` half-cotangent
    # table (``laplacian.cotmatrix_entries``' row, skipped when ``write_cot`` is 0 because the
    # caller has its own), and with ``write_cot_float64`` the same formed in ``float64``
    # (``laplacian.face_half_cotangents_float64``) for the vector system's rows; the unit normal
    # and area (``triangles.face_normals_and_areas``'); and the area's exact
    # ``float64`` scatter into each corner (``scatter.scatter_face_areas_exact``, the lumped mass
    # before its division by three). Each ``float32`` value is the standalone kernel's bit for bit.
    # With ``voronoi_mass`` set the corners take their Voronoi shares instead
    # (``triangles.face_voronoi_areas``), the lumped mass itself with no division to follow.
    #
    # ``float64`` because a cap's ``float32`` weight is off by ``eps / sin(largest angle)``, and the
    # vector heat system's rows cancel such weights against each other: on
    # ``torus_irregular_holes`` ``log_map(method="potpourri3d")`` was 7.9x the Class A bound from
    # potpourri3d's ``float64`` weights, and 0.07x with these.
    f = wp.int32(wp.tid())
    if write_cot != 0:
        store_half_cotangents(vertices, faces, f, 0, out_cot)
    if write_cot_float64 != 0:
        store_half_cotangents_float64(vertices, faces, f, out_cot_float64)
    normal, area = face_normals_and_area(vertices, faces, f)
    out_normals[f] = normal
    out_areas[f] = area
    if voronoi_mass != 0:
        a0, a1, a2 = face_voronoi_areas(vertices, faces, f)
        add_corner_triple(out_area_sums, faces, f, wp.float64(a0), wp.float64(a1), wp.float64(a2))
    else:
        value = wp.float64(area)
        add_corner_triple(out_area_sums, faces, f, value, value, value)


@wp.kernel
def half_cotangents_float64(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], out_cot: wp.array2d[wp.float64]
) -> None:
    # ``heat_face_terms``' ``float64`` table alone, for a vector system built over a scalar bundle
    # that did not form one.
    store_half_cotangents_float64(vertices, faces, wp.int32(wp.tid()), out_cot)


@wp.func
def upper_edge_sums(
    row: wp.int32,
    start: wp.int32,
    end: wp.int32,
    step: wp.int32,
    columns: wp.array[wp.int32],
    run_start: wp.array[wp.int32],
    keys: wp.array[wp.uint64],
    count: wp.int32,
    vertices: wp.array[wp.vec3],
    face_edges: wp.int32,
) -> wp.vec2d:
    # ``upper_edge_length_sum_and_count``'s sum and count over row ``row``'s entries ``start``,
    # ``start + step``, ... below ``end``.
    sums = wp.vec2d()
    for entry in range(start, end, step):
        column = columns[entry]
        if column > row:
            weight = wp.float64(1.0)
            if face_edges != 0:
                weight = wp.float64(pattern_run_end(entry, run_start, keys, count))
                weight -= wp.float64(run_start[entry])
            sums += wp.vec2d(
                weight * wp.float64(wp.length(vertices[column] - vertices[row])), weight
            )
    return sums


@wp.kernel
def upper_edge_length_sum_and_count(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    run_start: wp.array[wp.int32],
    keys: wp.array[wp.uint64],
    count: wp.int32,
    vertices: wp.array[wp.vec3],
    face_edges: wp.int32,
    rows_per_block: wp.int32,
    stride: wp.int32,
    out_sum_and_count: wp.array[wp.float64],
) -> None:
    # Sum and count of the edge lengths over an operator's *strict upper triangle*, which for the
    # heat method's Laplacians -- one entry per edge, nothing pruned -- is
    # exactly the mesh's unique edge set. The timestep ``h ** 2`` needs only their mean, and the
    # operator already exists, so the edge set comes free where ``edges_unique`` would re-sort
    # every edge of the mesh to recover it. Reads the sparsity only, so the scalar and the
    # vector solver get the identical number from their two different operators.
    #
    # With ``face_edges`` set each edge counts once per face holding it -- its run of sorted keys
    # in the ``cotmatrix`` pattern -- which is the mean over every face's three edges, MeshLab's
    # heat-method timestep, where the unique mean is igl's and geometry-central's.
    #
    # ``reduce``'s mask-shaped block fold over *rows*: lanes stride the block's ``rows_per_block``
    # rows by ``wp.block_dim()`` (right on the CPU device too), and one tile sum per quantity is
    # stored in the block's row (``store_sum_and_count``), added in a fixed order afterwards. A
    # row is a chain of dependent loads, so on CUDA a block spans as few rows as fill the device
    # (``reduce.spanned_blocks_1d``, 2026-11-08): sixteen rows a lane held the launch at 27-42 us
    # from ``saddle`` to ``sphere_med``, a row a lane 6-7 us; ``dragon`` 56 -> 28 us at four, and
    # ``lucy`` stays at its bandwidth floor (~585 us) at the standard sixteen.
    #
    # A ``HeatSolver`` at the default time launches this twice, once for the time its host reads
    # (``_mean_edge_length``) and once inside the mesh's cached bundle. Handing the first's sums to
    # the bundle needs a keyword on public ``heat_operators`` and a sum cached on the ``Trimesh``,
    # for one launch, one allocation and one fill: ~17 us, 0.8 % of ``extend_scalar`` on
    # ``sphere_small`` (2026-11-08), less on every larger call. Declined. A long row
    # (``array.csr_row_long``, a fan's hub) is left to the whole block after, its lanes striding
    # the entries into their own sums, so a block without one pays one reduction.
    i, t = wp.tid()
    n = offsets.shape[0] - 1
    base, remaining = block_chunk(n, i, rows_per_block)
    if remaining <= 0:
        return
    sums = wp.vec2d()
    found = wp.int32(0)
    for k in range(t, remaining, wp.block_dim()):
        row = base + k
        if csr_row_long(offsets, row):
            found = 1
        else:
            sums += upper_edge_sums(
                row, offsets[row], offsets[row + 1], 1, columns, run_start, keys, count,
                vertices, face_edges,
            )  # fmt: skip
    if block_sum(found) != 0:
        for k in range(remaining):
            row = base + k
            if csr_row_long(offsets, row):
                sums += upper_edge_sums(
                    row, offsets[row] + t, offsets[row + 1], wp.block_dim(), columns, run_start,
                    keys, count, vertices, face_edges,
                )  # fmt: skip
    store_sum_and_count(i, t, sums[0], sums[1], out_sum_and_count, stride)


# Rows a block of the heat systems' row kernels holds, a row a lane on CUDA (the occupancy of a
# thread-a-row launch); on the CPU device the block's one lane walks them all.
HEAT_ROWS_PER_BLOCK = 256


@wp.func
def vector_heat_row(
    i: wp.int32,
    start: wp.int32,
    end: wp.int32,
    lane: wp.int32,
    lanes: wp.int32,
    columns: wp.array[wp.int32],
    run_start: wp.array[wp.int32],
    keys: wp.array[wp.uint64],
    count: wp.int32,
    order: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    cot_entries: wp.array2d[wp.Float],
    transport_rotations: wp.array[wp.vec2d],
    m: wp.float64,
    factor: wp.float64,
    out_values: wp.array[wp.mat22d],
) -> tuple[wp.float64, wp.int32]:
    # This lane's share of row ``i`` (pattern entries ``start`` to ``end``, not empty) of the vector
    # heat system ``M + factor L_connection``: entries ``start + lane``, every ``lanes``-th,
    # ``laplacian.connection_laplacian_rows``' (``connection_offdiagonal``) shifted as they are
    # formed (``linalg.shifted_block_entry``), ``m`` the vertex's scalar lumped mass, which both of
    # its tangent unknowns take. Returns the share's diagonal weight and the diagonal's slot if the
    # share holds it (``-1`` otherwise), for ``vector_heat_diagonal``.
    weight = wp.float64(0.0)
    slot = wp.int32(-1)
    for k in range(start + lane, end, lanes):
        if columns[k] == i:
            slot = k
            continue
        value, weight = connection_offdiagonal(
            i, k, run_start, keys, count, order, faces, cot_entries, transport_rotations, weight
        )
        out_values[k] = shifted_block_entry(value, factor, False, m)
    return weight, slot


@wp.func
def vector_heat_diagonal(
    i: wp.int32,
    slot: wp.int32,
    weight: wp.float64,
    columns: wp.array[wp.int32],
    m: wp.float64,
    factor: wp.float64,
    out_values: wp.array[wp.mat22d],
) -> None:
    # The vector heat row's diagonal from its whole weight (``vector_heat_row``), at ``slot`` when
    # the row has one. The flag is read off the pattern for the reason ``heat_system_rows`` gives.
    if slot >= 0:
        diagonal = weight * wp.mat22d(1.0, 0.0, 0.0, 1.0)
        out_values[slot] = shifted_block_entry(diagonal, factor, columns[slot] == i, m)


@wp.func
def scalar_heat_row(
    i: wp.int32,
    start: wp.int32,
    end: wp.int32,
    lane: wp.int32,
    lanes: wp.int32,
    columns: wp.array[wp.int32],
    run_start: wp.array[wp.int32],
    keys: wp.array[wp.uint64],
    count: wp.int32,
    order: wp.array[wp.int32],
    cot_entries: wp.array2d[wp.Float],
    m: wp.float64,
    factor: wp.float64,
    out_laplacian: wp.array[wp.float64],
    out_heat: wp.array[wp.float64],
    out_poisson: wp.array[wp.float64],
) -> tuple[wp.float64, wp.int32]:
    # This lane's share of row ``i`` of ``heat_system_rows``' three scalar operators: its
    # off-diagonal entries (``cotmatrix_offdiagonal``), their sum and the diagonal's slot if the
    # share holds it, for ``scalar_heat_diagonal``.
    total = wp.float64(0.0)
    slot = wp.int32(-1)
    for k in range(start + lane, end, lanes):
        if columns[k] == i:
            slot = k
            continue
        value = cotmatrix_offdiagonal(
            k, run_start, keys, count, order, cot_entries, wp.float64(0.0)
        )
        out_laplacian[k] = value
        total += value
        out_heat[k] = shifted_scalar_entry(value, factor, False, m)
        out_poisson[k] = -value
    return total, slot


@wp.func
def scalar_heat_diagonal(
    i: wp.int32,
    slot: wp.int32,
    total: wp.float64,
    columns: wp.array[wp.int32],
    m: wp.float64,
    factor: wp.float64,
    out_laplacian: wp.array[wp.float64],
    out_heat: wp.array[wp.float64],
    out_poisson: wp.array[wp.float64],
) -> None:
    # The scalar heat row's diagonal entries from its off-diagonal sum (``scalar_heat_row``).
    if slot >= 0:
        diagonal = -total
        out_laplacian[slot] = diagonal
        # The flag is read off the pattern rather than written as the constant it is here, so the
        # entry is formed exactly as ``shifted_system_values`` forms it: a constant flag lets the
        # CUDA compiler fuse the mass's addition into the product's rounding, which moves the last
        # bit of the diagonal.
        out_heat[slot] = shifted_scalar_entry(diagonal, factor, columns[slot] == i, m)
        out_poisson[slot] = -diagonal


@wp.kernel
def heat_system_rows(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    run_start: wp.array[wp.int32],
    keys: wp.array[wp.uint64],
    count: wp.int32,
    order: wp.array[wp.int32],
    cot_entries: wp.array2d[wp.Float],
    scale: wp.float64,
    edge_sum_and_count: wp.array[wp.float64],
    from_edges: wp.int32,
    area_sums: wp.array[wp.float64],
    mass_divisor: wp.float64,
    faces: wp.array[wp.int32],
    transport_rotations: wp.array[wp.vec2d],
    vector_cot: wp.array2d[wp.float64],
    out_laplacian: wp.array[wp.float64],
    out_heat: wp.array[wp.float64],
    out_poisson: wp.array[wp.float64],
    out_mass: wp.array[wp.float64],
    out_vector: wp.array[wp.mat22d],
) -> None:
    # The rows of the scalar heat method's three operators over a mesh operator pattern: the
    # ``float64`` cotangent Laplacian ``L`` (``laplacian.cotmatrix_rows``' entries,
    # ``cotmatrix_offdiagonal``), the heat system ``M + factor L`` (``linalg.shift_factor`` and
    # ``shifted_scalar_entry``, ``factor = -t``) and the Poisson operator ``-L``
    # (``linalg.shifted_system_values``' with ``negate`` set). The three are formed from the one
    # walk, so ``L`` is not read back between them. ``out_mass`` is the lumped mass,
    # ``heat_face_terms``' exact ``area_sums`` over ``mass_divisor`` -- three for the barycentric
    # lumping (``scatter.scale_face_sums``), one for the Voronoi shares, already the mass -- and
    # may be ``area_sums`` itself: each row's lane reads its own vertex's sum before it writes its
    # mass, and a long row's block reads the mass written.
    #
    # A non-empty ``out_vector`` also takes the row of the vector heat system at ``t`` (``-scale``)
    # over the same pattern, ``vector_heat_system_rows``' (``vector_heat_row``), from the
    # ``float64`` table ``vector_cot`` (``heat_face_terms``), for a vector assembly that builds its
    # scalar bundle alongside: the two kernels differ only in that this one has the mass in hand
    # rather than reading it back.
    #
    # Launch tiled over ``HEAT_ROWS_PER_BLOCK`` rows a block. A lane forms its row's entries in the
    # row's order; a long row (``array.csr_row_long``, a fan's hub) is left to the whole block
    # after, its lanes striding the entries and the block summing the diagonal in a fixed tree, so
    # a block without one pays one reduction.
    blk, lane = wp.tid()
    base, rows = block_chunk(offsets.shape[0] - 1, blk, HEAT_ROWS_PER_BLOCK)
    if rows <= 0:
        return
    factor = shift_factor(scale, edge_sum_and_count, from_edges)
    vector_factor = shift_factor(-scale, edge_sum_and_count, from_edges)
    vector = out_vector.shape[0] > 0
    found = wp.int32(0)
    for r in range(lane, rows, wp.block_dim()):
        i = base + r
        m = area_sums[i] / mass_divisor
        out_mass[i] = m
        start = offsets[i]
        end = offsets[i + 1]
        if end == start:
            continue
        if csr_row_long(offsets, i):
            found = 1
            continue
        if vector:
            weight, vector_slot = vector_heat_row(
                i, start, end, 0, 1, columns, run_start, keys, count, order, faces, vector_cot,
                transport_rotations, m, vector_factor, out_vector,
            )  # fmt: skip
            vector_heat_diagonal(i, vector_slot, weight, columns, m, vector_factor, out_vector)
        total, slot = scalar_heat_row(
            i, start, end, 0, 1, columns, run_start, keys, count, order, cot_entries, m, factor,
            out_laplacian, out_heat, out_poisson,
        )  # fmt: skip
        scalar_heat_diagonal(
            i, slot, total, columns, m, factor, out_laplacian, out_heat, out_poisson
        )
    if block_sum(found) == 0:
        return
    lanes = wp.block_dim()
    for r in range(rows):
        i = base + r
        if csr_row_long(offsets, i):
            start = offsets[i]
            end = offsets[i + 1]
            m = out_mass[i]
            if vector:
                weight, vector_slot = vector_heat_row(
                    i, start, end, lane, lanes, columns, run_start, keys, count, order, faces,
                    vector_cot, transport_rotations, m, vector_factor, out_vector,
                )  # fmt: skip
                weight = block_sum(weight)
                vector_slot = block_max(vector_slot)
                if lane == 0:
                    vector_heat_diagonal(
                        i, vector_slot, weight, columns, m, vector_factor, out_vector
                    )
            total, slot = scalar_heat_row(
                i, start, end, lane, lanes, columns, run_start, keys, count, order, cot_entries,
                m, factor, out_laplacian, out_heat, out_poisson,
            )  # fmt: skip
            total = block_sum(total)
            slot = block_max(slot)
            if lane == 0:
                scalar_heat_diagonal(
                    i, slot, total, columns, m, factor, out_laplacian, out_heat, out_poisson
                )


@wp.kernel
def rim_vertices(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    run_start: wp.array[wp.int32],
    keys: wp.array[wp.uint64],
    count: wp.int32,
    out_rim: wp.array[wp.int32],
    out_n_rim: wp.array[wp.int32],
) -> None:
    # 1 where a vertex lies on the rim (``laplacian.pattern_row_on_rim``), and their count in
    # ``out_n_rim[0]`` (pre-zeroed), for the heat system pinned to zero there.
    i = wp.int32(wp.tid())
    rim = pattern_row_on_rim(offsets, columns, run_start, keys, count, i)
    out_rim[i] = wp.where(rim, 1, 0)
    if rim:
        append_slot(out_n_rim, 0)


@wp.kernel
def pinned_heat_rows(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    rim: wp.array[wp.int32],
    heat_values: wp.array[wp.float64],
    out_values: wp.array[wp.float64],
) -> None:
    # The heat system ``M - t L`` with the solution pinned to zero on the rim, over its own
    # pattern: a rim row becomes the identity's and an interior row drops its rim columns. Still
    # symmetric positive definite, and solved against a right-hand side zero on the rim it is the
    # interior system's solution padded with the rim's zeros -- ``igl::heat_geodesics``' Dirichlet
    # solve.
    i = wp.int32(wp.tid())
    for k in range(offsets[i], offsets[i + 1]):
        c = columns[k]
        value = heat_values[k]
        if rim[i] != 0:
            value = wp.where(c == i, wp.float64(1.0), wp.float64(0.0))
        elif rim[c] != 0:
            value = wp.float64(0.0)
        out_values[k] = value


@wp.func
def off_rim(value: wp.float64, rim: wp.int32) -> wp.float64:
    """``value``, or zero on a rim vertex: the pinned heat solve's right-hand side."""
    return wp.where(rim != 0, wp.float64(0.0), value)


@wp.func
def average_heat(neumann: wp.float64, pinned: wp.float64) -> wp.float64:
    """Average the Neumann and the rim-pinned heat, ``igl::heat_geodesics``' boundary rule."""
    return wp.float64(0.5) * (neumann + pinned)


@wp.kernel
def vector_heat_system_rows(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    run_start: wp.array[wp.int32],
    keys: wp.array[wp.uint64],
    count: wp.int32,
    order: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    cot_entries: wp.array2d[wp.Float],
    transport_rotations: wp.array[wp.vec2d],
    mass: wp.array[wp.float64],
    scale: wp.float64,
    edge_sum_and_count: wp.array[wp.float64],
    from_edges: wp.int32,
    out_values: wp.array[wp.mat22d],
) -> None:
    # The rows of the vector heat system ``M + factor L_connection`` over a mesh operator pattern
    # (``vector_heat_row``, ``linalg.shift_factor`` with ``factor = t``), so the connection
    # Laplacian itself is never stored, beside a scalar bundle built earlier: ``mass`` is its
    # lumped mass. ``heat_system_rows`` writes the same rows when it builds that bundle alongside,
    # and is launched the same way: tiled over ``HEAT_ROWS_PER_BLOCK`` rows a block, a long row
    # the block's.
    blk, lane = wp.tid()
    base, rows = block_chunk(offsets.shape[0] - 1, blk, HEAT_ROWS_PER_BLOCK)
    if rows <= 0:
        return
    factor = shift_factor(scale, edge_sum_and_count, from_edges)
    found = wp.int32(0)
    for r in range(lane, rows, wp.block_dim()):
        i = base + r
        start = offsets[i]
        end = offsets[i + 1]
        if end == start:
            continue
        if csr_row_long(offsets, i):
            found = 1
            continue
        weight, slot = vector_heat_row(
            i, start, end, 0, 1, columns, run_start, keys, count, order, faces, cot_entries,
            transport_rotations, mass[i], factor, out_values,
        )  # fmt: skip
        vector_heat_diagonal(i, slot, weight, columns, mass[i], factor, out_values)
    if block_sum(found) == 0:
        return
    lanes = wp.block_dim()
    for r in range(rows):
        i = base + r
        if csr_row_long(offsets, i):
            weight, slot = vector_heat_row(
                i, offsets[i], offsets[i + 1], lane, lanes, columns, run_start, keys, count,
                order, faces, cot_entries, transport_rotations, mass[i], factor, out_values,
            )  # fmt: skip
            weight = block_sum(weight)
            slot = block_max(slot)
            if lane == 0:
                vector_heat_diagonal(i, slot, weight, columns, mass[i], factor, out_values)


@wp.func
def tangent_to_world(tangent: wp.vec2, basis_x: wp.vec3, basis_y: wp.vec3) -> wp.vec3:
    # A tangent vector's world-space direction, in the vertex's own (orthonormal) frame. The
    # inverse of [`predicates.world_to_tangent`][ordito.kernels.predicates.world_to_tangent], and
    # here rather than beside it because ``ordito.heat`` publishes this half as a ``wp.map`` op.
    #
    # Above the section headers because two of the three solvers reach it: the signed method
    # expands each corner's tangent field to 3D before averaging, and the vector method's public
    # wrapper maps it over a whole transported field.
    return tangent[0] * basis_x + tangent[1] * basis_y


# --------------------------------------------------------------------------------------
# Scalar heat method: geodesic distance (Crane et al. 2013)
# --------------------------------------------------------------------------------------


@wp.func
def flag_out_of_range(
    v: wp.int32, n_vertices: wp.int32, out_invalid: wp.array[wp.int32]
) -> wp.bool:
    # Whether vertex index ``v`` falls outside ``[0, n_vertices)``, raising ``out_invalid[0]`` when
    # it does. The guard every seeding kernel below runs before it writes at a caller's index: the
    # write is skipped, so a bad index cannot reach memory, and the wrapper reads the one flag back
    # to raise. Concurrent threads only ever store ``1``, so the race between them is benign.
    if v < 0 or v >= n_vertices:
        out_invalid[0] = 1
        return True
    return False


@wp.kernel
def seed_source_indicator(
    sources: wp.array[wp.int32], out_u0: wp.array[wp.float64], out_invalid: wp.array[wp.int32]
) -> None:
    # Set the initial heat to 1 at each source vertex (out_u0 pre-zeroed by the caller); an
    # out-of-range source writes nothing and raises ``out_invalid[0]``.
    t = wp.int32(wp.tid())
    v = sources[t]
    if flag_out_of_range(v, out_u0.shape[0], out_invalid):
        return
    out_u0[v] = wp.float64(1.0)


@wp.func
def accumulate_face_divergence(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    cot_entries: wp.array2d[wp.float32],
    f: wp.int32,
    x: wp.vec3d,
    out_div: wp.array[wp.float64],
    out_corner_div: wp.array2d[wp.float64],
) -> None:
    # Cotangent integrated divergence of one face's vector ``x``, accumulated onto its three
    # vertices (or stored per corner, ``scatter.add_or_store_corner_triple``). cot_entries[f, k] =
    # 1/2 cot(angle at corner k); each vertex gets contributions from the two edges of the
    # triangle incident to it, weighted by the cotangent opposite those edges.
    #
    # A ``@wp.func`` taking ``x`` as a value rather than a kernel reading it out of an array,
    # because the per-face field is always written by the immediately preceding launch and read
    # only at the producing thread's own face -- so every caller below forms it in a register
    # instead of round-tripping an ``(n_faces,)`` ``wp.vec3d`` buffer through global memory.
    v0, v1, v2 = face_vertices_vec3d(vertices, faces, f)
    c0 = wp.float64(cot_entries[f, 0])
    c1 = wp.float64(cot_entries[f, 1])
    c2 = wp.float64(cot_entries[f, 2])

    d0 = c2 * wp.dot(v1 - v0, x) + c1 * wp.dot(v2 - v0, x)
    d1 = c0 * wp.dot(v2 - v1, x) + c2 * wp.dot(v0 - v1, x)
    d2 = c1 * wp.dot(v0 - v2, x) + c0 * wp.dot(v1 - v2, x)

    add_or_store_corner_triple(out_div, out_corner_div, faces, f, d0, d1, d2)


@wp.kernel
def unit_gradient_divergence(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    normals: wp.array[wp.vec3],
    areas: wp.array[wp.float32],
    values: wp.array[wp.float64],
    cot_entries: wp.array2d[wp.float32],
    out_div: wp.array[wp.float64],
    out_corner_div: wp.array2d[wp.float64],
) -> None:
    # The field's unit gradient direction, integrated by the same thread that forms it. For a
    # distance field the direction is radial, *away* from the source -- the opposite of the
    # ``X = -grad(u)/|grad(u)|`` the heat method integrates back into a distance. That is what
    # ``heat_geodesic`` wants all the same: its Poisson right-hand side is ``-div(X)``, and since
    # the divergence is linear in the field and a sign flip is exact in every product and sum
    # below, integrating the opposite direction accumulates that negation directly.
    #
    # The gradient is deliberately *not* merged into ``triangles.face_gradients`` behind a
    # ``normalize`` flag: the arithmetic is already shared -- ``face_unit_gradient`` is
    # ``normalize(face_gradient(...))`` -- so a flag would put a mode argument on that path which
    # only this module's callers would ever set (speculative generality: one caller per
    # mode). The two also return different quantities: a gradient carries the field's rate of
    # change, this carries only a direction.
    #
    # The terms go to ``out_div`` atomically (arrival order), or per corner into a non-empty
    # ``out_corner_div`` for ``scatter.sum_sorted_corner_values`` to add in ascending corner order
    # under ``ordito.config``'s deterministic mode, as in ``vertex_field_divergence``.
    f = wp.int32(wp.tid())
    x = face_unit_gradient(vertices, faces, normals, areas, values, f)
    accumulate_face_divergence(vertices, faces, cot_entries, f, x, out_div, out_corner_div)


@wp.kernel
def add_to_diagonal(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    shift: wp.float64,
    out_values: wp.array[wp.float64],
) -> None:
    # ``values + shift * I`` over a CSR pattern that stores every row's diagonal, one thread per
    # row: geometry-central's Poisson system ``L + 1e-6 I``, which
    # ``heat_geodesic(method="potpourri3d")`` solves, formed over the Poisson operator's own
    # pattern so it shares the heat system's analysis.
    i = wp.int32(wp.tid())
    for k in range(offsets[i], offsets[i + 1]):
        value = values[k]
        if columns[k] == i:
            value += shift
        out_values[k] = value


# --------------------------------------------------------------------------------------
# The heat method on geometry-central's intrinsic tufted cover
#
# ``heat_geodesic(method="potpourri3d", use_robust=True)``: what
# ``geometrycentral::surface::HeatMethodDistanceSolver`` builds with ``useRobustLaplacian``, and
# so ``potpourri3d.MeshHeatMethodDistanceSolver``'s default. Every face is doubled into a front
# copy and a reversed back copy over the same vertices (Sharp & Crane 2020's tufted cover), each
# edge glued front to front or front to back as its two faces wind it, and a rim edge glued to its
# own face's back copy, so the cover is a closed surface. Its lengths are mollified
# (``TOLERANCE_MOLLIFY`` of the mean edge length) and flipped to intrinsic Delaunay, and every
# operator -- mass, Laplacian, gradient, divergence, the timestep's mean edge length -- is formed
# on the cover from its lengths alone, in ``float64``.
#
# A cover halfedge is a slot ``h = 3 * f + e``: the edge of cover face ``f`` opposite its corner
# ``e``, running from corner ``e + 1`` to corner ``e + 2``; ``lengths[f, e]`` is its length and
# ``twin[h]`` the slot on the other side. Nothing here looks a halfedge up by its vertex labels,
# because flipping a rim edge's quad -- a face and its own back copy -- makes an edge from the apex
# to itself, and a face with a repeated vertex, which geometry-central allows
# (``SurfaceMesh::flip(e, false)``) and which then contributes nothing to the Laplacian. That is
# what separates these flips from ``kernels/remesh.intrinsic_delaunay_candidates``', which find a
# quad's corners by label, decline a flip onto one vertex, test the angle sum in ``float32`` and
# carry ``float32`` lengths: the two differ in the triangulation they reach.
# --------------------------------------------------------------------------------------


@wp.func
def cover_back_corner(e: wp.int32) -> wp.int32:
    # The back copy of a face ``(c0, c1, c2)`` is ``(c0, c2, c1)``: its edge opposite corner
    # ``cover_back_corner(e)`` is the front copy's edge opposite corner ``e``, run the other way.
    return wp.where(e == 0, wp.int32(0), 3 - e)


@wp.func
def cover_slot_of_halfedge(halfedge: wp.int32) -> wp.int32:
    # The cover slot of a mesh halfedge ``3 * f + k`` (corner ``k`` to corner ``k + 1``, the
    # ``halfedge.halfedge_mates`` convention): the front copy's edge opposite corner ``k + 2``.
    return halfedge_prev(halfedge)


@wp.kernel
def tufted_cover(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    mates: wp.array[wp.int32],
    out_cover_faces: wp.array[wp.int32],
    out_lengths: wp.array2d[wp.float64],
    out_twin: wp.array[wp.int32],
    out_nonmanifold: wp.array[wp.int32],
) -> None:
    # One thread per mesh halfedge slot (face ``f``, the edge opposite corner ``e``): its corner
    # in both copies, its length in ``float64`` from the widened positions (geometry-central's
    # ``edgeLengths``, formed from the same ``double`` coordinates), and the twins of its front
    # and back cover slots. The front copy of face ``f`` is cover face ``f``, its back copy cover
    # face ``n_faces + f``.
    #
    # The gluing is ``buildIntrinsicTuftedCover``'s for an edge of one or two faces: two faces
    # winding the edge opposite ways glue front to front and back to back, two winding it the
    # same way (a non-orientable pair) front to back, and a rim edge glues its front slot to its
    # own back slot. An edge of three or more faces (``mates`` codes ``-2 - lowest``) raises
    # ``out_nonmanifold[0]`` and leaves its twins to ``glue_nonmanifold_cover_edges``.
    h = wp.int32(wp.tid())
    n_faces = faces.shape[0] // 3
    f = h // 3
    e = h % 3
    back = 3 * (n_faces + f) + cover_back_corner(e)
    out_cover_faces[h] = faces[h]
    out_cover_faces[3 * (n_faces + f) + cover_back_corner(e)] = faces[h]
    tail = faces[halfedge_next(h)]
    tip = faces[halfedge_prev(h)]
    length = wp.length(wp.vec3d(vertices[tip]) - wp.vec3d(vertices[tail]))
    out_lengths[f, e] = length
    out_lengths[n_faces + f, cover_back_corner(e)] = length
    mate = mates[halfedge_next(h)]
    if mate <= -2:
        out_nonmanifold[0] = 1
        return
    if mate < 0:
        out_twin[h] = back
        out_twin[back] = h
        return
    front_mate = cover_slot_of_halfedge(mate)
    g = front_mate // 3
    back_mate = 3 * (n_faces + g) + cover_back_corner(front_mate % 3)
    if faces[mate] == tail:
        out_twin[h] = back_mate
        out_twin[back] = front_mate
    else:
        out_twin[h] = front_mate
        out_twin[back] = back_mate


@wp.kernel
def nonmanifold_cover_keys(
    mates: wp.array[wp.int32],
    sentinel: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # The sort keys that line up each edge of three or more faces' halfedges in index order:
    # ``(lowest << 32) | h`` from the ``-2 - lowest`` mate code, ``sentinel`` (past every edge's)
    # for any other halfedge; the identity payload beside them
    # (``array.sort_and_argsort_in_place``).
    h = wp.int32(wp.tid())
    mate = mates[h]
    key = sentinel
    if mate <= -2:
        key = (wp.uint64(mate_halfedge(mate)) << wp.uint64(32)) | wp.uint64(h)
    out_keys[h] = key
    out_order[h] = h


@wp.func
def same_cover_edge(keys: wp.array[wp.uint64], p: wp.int32, q: wp.int32) -> wp.bool:
    # Whether sorted positions ``p`` and ``q`` hold halfedges of one edge
    # (``nonmanifold_cover_keys``).
    return (keys[p] >> wp.uint64(32)) == (keys[q] >> wp.uint64(32))


@wp.func
def cover_copy_of_halfedge(
    faces: wp.array[wp.int32], halfedge: wp.int32, forward: wp.bool
) -> wp.int32:
    # The cover slot of mesh halfedge ``halfedge``'s copy that runs its edge in the direction
    # ``forward`` names -- the halfedge's own direction (the front copy) or against it (the back).
    n_faces = faces.shape[0] // 3
    front = cover_slot_of_halfedge(halfedge)
    if forward:
        return front
    return 3 * (n_faces + halfedge // 3) + cover_back_corner(front % 3)


@wp.kernel
def glue_nonmanifold_cover_edges(
    faces: wp.array[wp.int32],
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    sentinel: wp.uint64,
    out_twin: wp.array[wp.int32],
) -> None:
    # ``buildIntrinsicTuftedCover``'s chain around an edge of three or more faces, one sorted
    # position per thread. geometry-central lists an edge's halfedges from its lowest one ``h0``
    # along ``sibling``, each halfedge's predecessor in index order (the lowest's is the highest),
    # and glues each face's copy running the edge against ``h0`` to the next face's copy running
    # it along ``h0``: halfedge ``h``'s backward copy to its sibling's forward copy. Every slot is
    # written once, by the halfedge whose copy it is or by the one whose sibling owns it. For one
    # or two faces the rule is ``tufted_cover``'s gluing.
    p = wp.int32(wp.tid())
    if keys[p] == sentinel:
        return
    start = p
    while start > 0 and same_cover_edge(keys, start - 1, p):
        start -= 1
    sibling = p - 1
    if p == start:
        sibling = p
        while sibling + 1 < keys.shape[0] and same_cover_edge(keys, sibling + 1, p):
            sibling += 1
    h = order[p]
    s = order[sibling]
    tail = faces[order[start]]
    backward = cover_copy_of_halfedge(faces, h, faces[h] != tail)
    forward = cover_copy_of_halfedge(faces, s, faces[s] == tail)
    out_twin[backward] = forward
    out_twin[forward] = backward


@wp.kernel
def length_sum_and_violation(
    lengths: wp.array2d[wp.float64],
    stride: wp.int32,
    out_sum_and_count: wp.array[wp.float64],
    out_violation: wp.array[wp.float64],
) -> None:
    # The sum and count of a length table's entries (``store_sum_and_count``, a fixed-order fold)
    # and its largest triangle-inequality violation ``c - a - b`` over every face and side, into
    # ``out_violation[0]`` (seeded ``-inf``; a maximum is exact in any order, so one
    # ``atomic_max`` per block commits it). Over a cover face table every cover edge has two
    # slots, so the mean entry is the mean cover edge: geometry-central's ``meanEdgeLength``, the
    # mollification's scale and the timestep's.
    block, lane = wp.tid()
    base, remaining = block_chunk_1d(lengths.shape[0], block)
    total = wp.float64(0.0)
    count = wp.float64(0.0)
    worst = wp.float64(-wp.inf)
    for k in range(lane, remaining, wp.block_dim()):
        row = base + k
        a = lengths[row, 0]
        b = lengths[row, 1]
        c = lengths[row, 2]
        total += a + b + c
        count += wp.float64(3.0)
        worst = wp.max(worst, wp.max(a - b - c, wp.max(b - c - a, c - a - b)))
    store_sum_and_count(block, lane, total, count, out_sum_and_count, stride)
    worst = block_max(worst)
    if lane == 0 and remaining > 0:
        wp.atomic_max(out_violation, 0, worst)


@wp.kernel
def mollify_cover_lengths(
    sum_and_count: wp.array[wp.float64],
    violation: wp.array[wp.float64],
    epsilon: wp.float64,
    lengths: wp.array[wp.float64],
) -> None:
    # ``mollifyIntrinsic(mesh, lengths, epsilon)``: every length grows by the smallest constant
    # that leaves each triangle inequality a margin of ``epsilon`` times the mean length, ``0``
    # where every one already has it -- read from ``length_sum_and_violation``'s sums on the
    # device. Over the flattened table, in place.
    i = wp.int32(wp.tid())
    delta = epsilon * sum_and_count[0] / sum_and_count[1]
    lengths[i] = lengths[i] + wp.max(wp.float64(0.0), violation[0] + delta)


@wp.func
def heron_area_float64(a: wp.float64, b: wp.float64, c: wp.float64) -> wp.float64:
    # ``geometrycentral::triangleArea``: Heron's formula, a negative radicand read as zero.
    s = (a + b + c) / wp.float64(2.0)
    return wp.sqrt(wp.max(wp.float64(0.0), s * (s - a) * (s - b) * (s - c)))


@wp.func
def cover_half_cotangent(
    lengths: wp.array2d[wp.float64], f: wp.int32, e: wp.int32, area: wp.float64
) -> wp.float64:
    # Half the cotangent of cover face ``f``'s angle at corner ``e`` from its lengths alone,
    # ``(b**2 + c**2 - a**2) / (8 A)``: geometry-central's ``halfedgeCotanWeights`` (and the flip
    # test's ``halfedgeCotanWeight``) for the slot opposite that corner.
    a = lengths[f, e]
    b = lengths[f, (e + 1) % 3]
    c = lengths[f, (e + 2) % 3]
    return (b * b + c * c - a * a) / (wp.float64(8.0) * area)


@wp.func
def cover_slot_half_cotangent(lengths: wp.array2d[wp.float64], h: wp.int32) -> wp.float64:
    # ``cover_half_cotangent`` of slot ``h``, the area formed for it.
    f = h // 3
    area = heron_area_float64(lengths[f, 0], lengths[f, 1], lengths[f, 2])
    return cover_half_cotangent(lengths, f, h % 3, area)


@wp.kernel
def cover_flip_candidates(
    lengths: wp.array2d[wp.float64],
    twin: wp.array[wp.int32],
    delaunay_epsilon: wp.float64,
    out_flip: wp.array[wp.int32],
    out_new_length: wp.array[wp.float64],
    out_face_claim: wp.array[wp.int32],
    out_remap: wp.array[wp.int32],
    out_flipped_face: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
) -> None:
    # One cover slot per thread: whether its edge fails ``flipToDelaunay``'s Euclidean test -- its
    # cotangent weight, the two half-cotangents facing it, below ``-delaunay_epsilon`` -- the
    # length of the diagonal it would flip to, and a claim on both of its faces for the
    # independent set ``cover_flip_commit`` takes (``atomic_min`` of the slot, so the lowest
    # candidate on a face owns it and the lowest candidate overall always flips). The edge is
    # tested once, by its lower slot. A flip never changes another edge's length, and the
    # intrinsic Delaunay triangulation does not depend on the order the edges are flipped in
    # (random serial orders reached potpourri3d's field to 1e-11 on the test fixtures), so rounds
    # of independent sets reach geometry-central's serial queue.
    #
    # Also clears what the commit writes for this slot and its face, and the round's flip count,
    # before the commit reads them.
    h = wp.int32(wp.tid())
    out_flip[h] = 0
    out_remap[h] = -1
    if h % 3 == 0:
        out_flipped_face[h // 3] = 0
    if h == 0:
        out_count[0] = 0
    t = twin[h]
    if t <= h:
        return
    f0 = h // 3
    f1 = t // 3
    if f0 == f1:
        return  # two edges of one face glued together (``SurfaceMesh::flip``'s degree-1 vertex)
    weight = cover_slot_half_cotangent(lengths, h) + cover_slot_half_cotangent(lengths, t)
    if not (weight < -delaunay_epsilon):
        return
    e0 = h % 3
    e1 = t % 3
    # Face ``f0`` is ``(a, b, c)`` from corner ``e0`` and its slot ``h`` runs ``b -> c``; face
    # ``f1`` is ``(d, c, b)`` from corner ``e1``. The new length is the other diagonal ``|ad|`` of
    # the quad unfolded about the shared edge ``bc``: ``b`` at the origin, ``c`` on the x axis,
    # ``a`` above and ``d`` below (``layoutTriangleVertex``'s construction, as geometry-central's
    # Euclidean flip measures it).
    ab = lengths[f0, (e0 + 2) % 3]
    bc = lengths[f0, e0]
    ca = lengths[f0, (e0 + 1) % 3]
    bd = lengths[f1, (e1 + 1) % 3]
    dc = lengths[f1, (e1 + 2) % 3]
    ax = (ab * ab + bc * bc - ca * ca) / (wp.float64(2.0) * bc)
    ay = wp.sqrt(wp.max(wp.float64(0.0), ab * ab - ax * ax))
    dx = (bd * bd + bc * bc - dc * dc) / (wp.float64(2.0) * bc)
    dy = -wp.sqrt(wp.max(wp.float64(0.0), bd * bd - dx * dx))
    new_length = wp.length(wp.vec2d(ax - dx, ay - dy))
    if not wp.isfinite(new_length):
        return
    out_flip[h] = 1
    out_new_length[h] = new_length
    # The lowest candidate claims each face, stored as ``INT32_MAX - h`` under ``atomic_max`` so a
    # claim table arriving zeroed means "unclaimed" and is cut from a zeroed allocation unfilled.
    wp.atomic_max(out_face_claim, f0, INT32_MAX_CONSTANT - h)
    wp.atomic_max(out_face_claim, f1, INT32_MAX_CONSTANT - h)


@wp.func
def move_cover_slot(
    twin: wp.array[wp.int32],
    old: wp.int32,
    new: wp.int32,
    out_pending: wp.array[wp.int32],
    out_remap: wp.array[wp.int32],
):
    # Record that the halfedge in slot ``old`` now sits in slot ``new``: its twin (still an old
    # slot, which ``cover_flip_fixup`` remaps) and the move itself.
    out_pending[new] = twin[old]
    out_remap[old] = new


@wp.kernel
def cover_flip_commit(
    flip: wp.array[wp.int32],
    new_length: wp.array[wp.float64],
    face_claim: wp.array[wp.int32],
    twin: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    lengths: wp.array2d[wp.float64],
    out_pending: wp.array[wp.int32],
    out_remap: wp.array[wp.int32],
    out_flipped_face: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
) -> None:
    # Flip slot ``h``'s edge when it owns both of its faces. ``(a, b, c)`` and ``(d, c, b)``
    # become ``(a, b, d)`` and ``(d, c, a)`` in place, written from corner 0, and every slot that
    # moved records its old twin and its move for ``cover_flip_fixup``; the new diagonal's two
    # slots are each other's twins already (``-2 - slot`` marks a final twin). Only this thread
    # touches the two faces, and ``twin`` is read only, so the commits of one round never race.
    h = wp.int32(wp.tid())
    if flip[h] == 0:
        return
    t = twin[h]
    f0 = h // 3
    f1 = t // 3
    claim = INT32_MAX_CONSTANT - h
    if face_claim[f0] != claim or face_claim[f1] != claim:
        return
    e0 = h % 3
    e1 = t % 3
    a = faces[h]
    b = faces[halfedge_next(h)]
    c = faces[halfedge_prev(h)]
    d = faces[t]
    ca = lengths[f0, (e0 + 1) % 3]
    ab = lengths[f0, (e0 + 2) % 3]
    bd = lengths[f1, (e1 + 1) % 3]
    dc = lengths[f1, (e1 + 2) % 3]
    ad = new_length[h]
    # Old slots: ``c -> a`` opposite ``b`` and ``a -> b`` opposite ``c`` in ``f0``; ``b -> d``
    # opposite ``c`` and ``d -> c`` opposite ``b`` in ``f1``.
    move_cover_slot(twin, halfedge_next(t), 3 * f0, out_pending, out_remap)
    move_cover_slot(twin, halfedge_prev(h), 3 * f0 + 2, out_pending, out_remap)
    move_cover_slot(twin, halfedge_next(h), 3 * f1, out_pending, out_remap)
    move_cover_slot(twin, halfedge_prev(t), 3 * f1 + 2, out_pending, out_remap)
    out_pending[3 * f0 + 1] = -2 - (3 * f1 + 1)
    out_pending[3 * f1 + 1] = -2 - (3 * f0 + 1)
    faces[3 * f0] = a
    faces[3 * f0 + 1] = b
    faces[3 * f0 + 2] = d
    faces[3 * f1] = d
    faces[3 * f1 + 1] = c
    faces[3 * f1 + 2] = a
    lengths[f0, 0] = bd
    lengths[f0, 1] = ad
    lengths[f0, 2] = ab
    lengths[f1, 0] = ca
    lengths[f1, 1] = ad
    lengths[f1, 2] = dc
    out_flipped_face[f0] = 1
    out_flipped_face[f1] = 1
    append_slot(out_count, 0)


@wp.kernel
def cover_flip_fixup(
    twin: wp.array[wp.int32],
    pending: wp.array[wp.int32],
    remap: wp.array[wp.int32],
    flipped_face: wp.array[wp.int32],
    out_twin: wp.array[wp.int32],
    out_face_claim: wp.array[wp.int32],
) -> None:
    # Every slot's twin after the round, into the other twin buffer: a slot of a flipped face
    # takes the twin its halfedge carried in (``pending``), any other keeps its own, and either is
    # moved to where that halfedge now sits (``remap``); a new diagonal's twin is final. Also
    # re-arms the face claims for the next round.
    h = wp.int32(wp.tid())
    f = h // 3
    other = twin[h]
    if flipped_face[f] != 0:
        other = pending[h]
    if other <= -2:
        other = -2 - other
    elif remap[other] >= 0:
        other = remap[other]
    out_twin[h] = other
    if h % 3 == 0:
        out_face_claim[f] = wp.int32(0)


@wp.kernel
def cover_face_terms(
    faces: wp.array[wp.int32],
    lengths: wp.array2d[wp.float64],
    out_cot: wp.array2d[wp.float64],
    out_area_sums: wp.array[wp.float64],
    out_corner_areas: wp.array2d[wp.float64],
) -> None:
    # ``heat_face_terms`` on the cover, from its lengths: each face's three half-cotangents into
    # ``out_cot`` (``heat_system_rows``' table) and its area to each corner for the lumped mass
    # (``vertexLumpedMassMatrix``, a third of each face's area per corner once the rows divide;
    # a face's repeated vertex takes two thirds), atomically or, under the deterministic mode,
    # stored per corner (``add_or_store_corner_triple``).
    f = wp.int32(wp.tid())
    area = heron_area_float64(lengths[f, 0], lengths[f, 1], lengths[f, 2])
    out_cot[f, 0] = cover_half_cotangent(lengths, f, 0, area)
    out_cot[f, 1] = cover_half_cotangent(lengths, f, 1, area)
    out_cot[f, 2] = cover_half_cotangent(lengths, f, 2, area)
    add_or_store_corner_triple(out_area_sums, out_corner_areas, faces, f, area, area, area)


@wp.kernel
def cover_unit_gradient_divergence(
    faces: wp.array[wp.int32],
    lengths: wp.array2d[wp.float64],
    cot: wp.array2d[wp.float64],
    values: wp.array[wp.float64],
    out_div: wp.array[wp.float64],
    out_corner_div: wp.array2d[wp.float64],
) -> None:
    # ``unit_gradient_divergence`` on a cover face, from its lengths: the face laid out in the
    # plane (``halfedgeVectorsInFace``), the gradient's direction there (geometry-central's
    # ``gradUDir``, the edges' perpendiculars weighted by the field, normalized as
    # ``stable_normalize`` does -- where its squared length underflows, geometry-central's
    # ``normalizeCutoff`` loses the direction and this keeps it), and each slot's term
    # ``cot * dot(edge, x)`` added to its tail and taken from its tip. Positive divergence, the
    # right-hand side of ``L phi = div x`` with geometry-central's positive-semi-definite ``L``
    # (the Poisson operator here); the sign is the field's direction toward the sources, which
    # the shift that follows orients either way.
    f = wp.int32(wp.tid())
    l0 = lengths[f, 0]
    l1 = lengths[f, 1]
    l2 = lengths[f, 2]
    p0 = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    p1 = wp.vec2d(l2, wp.float64(0.0))
    x2 = (l2 * l2 + l1 * l1 - l0 * l0) / (wp.float64(2.0) * l2)
    p2 = wp.vec2d(x2, wp.sqrt(wp.max(wp.float64(0.0), l1 * l1 - x2 * x2)))
    e0 = p2 - p1
    e1 = p0 - p2
    e2 = p1 - p0
    u0, u1, u2 = face_vertices(values, faces, f)
    g = wp.vec2d(-e0[1], e0[0]) * u0 + wp.vec2d(-e1[1], e1[0]) * u1 + wp.vec2d(-e2[1], e2[0]) * u2
    x = stable_normalize(g)
    t0 = cot[f, 0] * wp.dot(e0, x)
    t1 = cot[f, 1] * wp.dot(e1, x)
    t2 = cot[f, 2] * wp.dot(e2, x)
    add_or_store_corner_triple(out_div, out_corner_div, faces, f, t2 - t1, t0 - t2, t1 - t0)


# --------------------------------------------------------------------------------------
# Fast marching: the label-correcting front, relaxed in parallel rounds
# --------------------------------------------------------------------------------------


# The front's state is one ``uint64`` key a vertex: its distance's ``float32`` bits above its label,
# so one ``atomic_min`` keeps the smallest distance and, between equal ones, the lowest label. A
# label names where the distance comes from, as the reference's ``(source, line end)`` pair:
# ``[0, n_sources)`` a start point ``s`` (a source ordinal); ``n_sources + h`` the start halfedge
# ``h`` of the start-edge rows (``s`` to its neighbour ``r``, the distance from the line of that
# edge); ``n_sources + n_start_halfedges + s`` the linear field near the region of ``s``. An
# unreached vertex holds ``FRONT_UNREACHED``: an infinite distance, every label bit set.
FRONT_UNREACHED = wp.uint64(0x7F800000FFFFFFFF)


@wp.func
def front_key(distance: wp.float32, label: wp.int32) -> wp.uint64:
    # A distance and its label as one key; a non-negative float's bits order as the float does.
    return (wp.uint64(wp.cast(distance, wp.uint32)) << wp.uint64(32)) | wp.uint64(
        wp.cast(label, wp.uint32)
    )


@wp.func
def front_key_distance(key: wp.uint64) -> wp.float32:
    return wp.cast(wp.uint32(key >> wp.uint64(32)), wp.float32)


@wp.func
def front_key_label(key: wp.uint64) -> wp.int32:
    return wp.cast(wp.uint32(key & wp.uint64(0xFFFFFFFF)), wp.int32)


@wp.kernel
def seed_front_source(
    sources: wp.array[wp.int32], out_keys: wp.array[wp.uint64], out_invalid: wp.array[wp.int32]
) -> None:
    # dim=1, a lone source: start point 0 at distance zero, or ``out_invalid[0]`` raised when it is
    # out of range.
    v = sources[0]
    if flag_out_of_range(v, out_keys.shape[0], out_invalid):
        return
    out_keys[v] = front_key(wp.float32(0.0), wp.int32(0))


@wp.kernel
def mark_front_sources(
    sources: wp.array[wp.int32], out_unreached: wp.array[wp.uint64], out_invalid: wp.array[wp.int32]
) -> None:
    # Validate each source; an out-of-range one raises ``out_invalid[0]``. ``out_unreached`` only
    # sizes the range.
    t = wp.int32(wp.tid())
    flag_out_of_range(sources[t], out_unreached.shape[0], out_invalid)


@wp.kernel
def seed_front_keys(
    source_vertex: wp.array[wp.int32],
    out_keys: wp.array[wp.uint64],
    out_start_of: wp.array[wp.int32],
) -> None:
    # Source ordinal ``s`` (ascending vertex order) at distance zero, as a start point; and the
    # vertex -> ordinal map the start edges are read through (``-1`` elsewhere).
    s = wp.int32(wp.tid())
    v = source_vertex[s]
    out_keys[v] = front_key(wp.float32(0.0), s)
    out_start_of[v] = s


@wp.func
def halfedge_representative(mates: wp.array[wp.int32], h: wp.int32) -> wp.bool:
    # Whether ``h`` speaks for its undirected edge: alone on it, the lower of a pair, or the lowest
    # of three or more.
    mate = mates[h]
    if mate == wp.int32(-1):
        return True
    return h <= mate_halfedge(mate)


@wp.kernel
def count_start_halfedges(
    faces: wp.array[wp.int32],
    mates: wp.array[wp.int32],
    start_of: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # Each start edge -- a mesh edge whose two ends are sources -- counted once in each end's row.
    h = wp.int32(wp.tid())
    if not halfedge_representative(mates, h):
        return
    o, d = halfedge_endpoints(faces, h)
    s0 = start_of[o]
    s1 = start_of[d]
    if s0 >= 0 and s1 >= 0 and s0 != s1:
        wp.atomic_add(out_counts, s0 + 1, 1)
        wp.atomic_add(out_counts, s1 + 1, 1)


@wp.kernel
def fill_start_halfedges(
    faces: wp.array[wp.int32],
    mates: wp.array[wp.int32],
    start_of: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    fill: wp.array[wp.int32],
    out_neighbors: wp.array[wp.int32],
    out_edges: wp.array2d[wp.int32],
) -> None:
    # ``count_start_halfedges``' edges into their rows (arrival order; ``sort_start_rows`` orders
    # them), and each undirected start edge once as an ``(s0, s1)`` row for the groups.
    h = wp.int32(wp.tid())
    if not halfedge_representative(mates, h):
        return
    o, d = halfedge_endpoints(faces, h)
    s0 = start_of[o]
    s1 = start_of[d]
    if s0 >= 0 and s1 >= 0 and s0 != s1:
        out_neighbors[offsets[s0] + wp.atomic_add(fill, s0, 1)] = s1
        out_neighbors[offsets[s1] + wp.atomic_add(fill, s1, 1)] = s0
        row = wp.atomic_add(fill, fill.shape[0] - 1, 1)
        out_edges[row, 0] = s0
        out_edges[row, 1] = s1


@wp.kernel
def sort_start_rows(
    offsets: wp.array[wp.int32],
    neighbors: wp.array[wp.int32],
    out_halfedge_source: wp.array[wp.int32],
) -> None:
    # Each source's start neighbours in ascending order (an insertion sort: a row holds a vertex's
    # few start neighbours), and each start halfedge's own source.
    s = wp.int32(wp.tid())
    start = offsets[s]
    stop = offsets[s + 1]
    for i in range(start, stop):
        out_halfedge_source[i] = s
        value = neighbors[i]
        j = i - 1
        while j >= start and neighbors[j] > value:
            neighbors[j + 1] = neighbors[j]
            j -= 1
        neighbors[j + 1] = value


@wp.kernel
def flag_region_groups(
    offsets: wp.array[wp.int32], group: wp.array[wp.int32], out_region_group: wp.array[wp.int32]
) -> None:
    # A group of sources is a region, not a line, once one of them has more than three start
    # neighbours (a plain store: every writer stores 1).
    s = wp.int32(wp.tid())
    if offsets[s + 1] - offsets[s] > 3:
        out_region_group[group[s]] = 1


@wp.kernel
def spread_region_flags(
    group: wp.array[wp.int32], region_group: wp.array[wp.int32], out_region: wp.array[wp.int32]
) -> None:
    s = wp.int32(wp.tid())
    out_region[s] = region_group[group[s]]


@wp.kernel
def opposite_vertices(
    faces: wp.array[wp.int32], mates: wp.array[wp.int32], out_opposite: wp.array[wp.int32]
) -> None:
    # The vertex across each halfedge's edge: the third corner of its mate's face, ``-1`` on a rim
    # or an edge three or more faces share.
    h = wp.int32(wp.tid())
    mate = mates[h]
    out_opposite[h] = wp.int32(-1)
    if mate >= 0:
        out_opposite[h] = faces[halfedge_prev(mate)]


@wp.func
def front_past(origin: wp.float32, step: wp.float32) -> wp.float32:
    # ``origin + step``, kept strictly above ``origin``: a label a vertex hands on is never its own,
    # even across a zero-length edge or a step below ``origin``'s rounding.
    reached = origin + step
    if reached <= origin:
        reached = next_up(origin)
    return reached


@wp.func
def front_edge_step(pa: wp.vec3, pc: wp.vec3) -> wp.float32:
    # The edge's length as the front prices it: the norm of ``pc - pa`` in ``float32``.
    return wp.sqrt(wp.length_sq(pc - pa))


@wp.func
def front_triangle_step(b: wp.vec3, c: wp.vec3, vb: wp.float32) -> wp.float32:
    # The planar front's advance from corner ``a`` (the origin, label ``va``) to corner ``c`` of a
    # triangle whose third corner ``b`` is ``vb >= 0`` further from the sources, or ``-1`` (the
    # sentinel) where that front does not reach ``c`` through the triangle's interior. ``b`` and
    # ``c`` are relative to ``a``.
    #
    # The front is a plane wave whose unit direction ``n`` makes ``cos^2 = vb^2 / |b|^2`` with
    # ``b``; it reaches ``c`` at ``|c| cos(angle(n, c))`` past ``a``, with the angle composed from
    # ``b0c`` and ``(n, b)`` (``cos(x - y)``). Every rejection tests the squared cosines, never an
    # angle: ``n`` must leave ``a`` between ``b`` and ``c`` (not past the side ``ac``), its gradient
    # must fit in the edge ``ab`` (``|b| > vb``), and the wave must cross ``bc`` (not run past ``b``
    # along that side).
    dot_bc = wp.dot(b, c)
    if dot_bc <= wp.float32(0.0):
        return wp.float32(-1.0)
    b_sq = wp.length_sq(b)
    vb_sq = vb * vb
    if b_sq <= vb_sq:
        return wp.float32(-1.0)
    cos_n_sq = vb_sq / b_sq
    c_sq = wp.length_sq(c)
    bc_sq = b_sq * c_sq
    if bc_sq <= wp.float32(0.0):
        return wp.float32(-1.0)
    cos_b0c_sq = dot_bc * dot_bc / bc_sq
    if cos_b0c_sq <= cos_n_sq:
        return wp.float32(-1.0)
    a = c - b
    dot_ba = wp.dot(b, a)
    if dot_ba >= wp.float32(0.0):
        if dot_ba * dot_ba >= cos_n_sq * b_sq * wp.length_sq(a):
            return wp.float32(-1.0)
    cos_b0c_sq = wp.min(cos_b0c_sq, wp.float32(1.0))
    return wp.sqrt(c_sq) * (
        wp.sqrt(cos_b0c_sq * cos_n_sq)
        + wp.sqrt((wp.float32(1.0) - cos_b0c_sq) * (wp.float32(1.0) - cos_n_sq))
    )


@wp.func
def front_label_ends(
    label: wp.int32,
    n_sources: wp.int32,
    halfedge_source: wp.array[wp.int32],
    start_neighbors: wp.array[wp.int32],
) -> tuple[wp.int32, wp.int32]:
    # A label as the reference's ``(source, line end)``: ``(s, -1)`` a start point, ``(s, r)`` the
    # line of start edge ``s``-``r``, ``(s, s)`` the linear field near the region of ``s``.
    if label < n_sources:
        return label, wp.int32(-1)
    h = label - n_sources
    if h < start_neighbors.shape[0]:
        return halfedge_source[h], start_neighbors[h]
    s = h - start_neighbors.shape[0]
    return s, s


@wp.func
def start_halfedge(
    s0: wp.int32,
    s1: wp.int32,
    start_offsets: wp.array[wp.int32],
    start_neighbors: wp.array[wp.int32],
) -> wp.int32:
    # The start halfedge from ``s0`` to ``s1`` in ``s0``'s sorted row, or ``-1``.
    lo = start_offsets[s0]
    hi = start_offsets[s0 + 1]
    while lo < hi:
        mid = (lo + hi) // 2
        if start_neighbors[mid] < s1:
            lo = mid + 1
        else:
            hi = mid
    if lo < start_offsets[s0 + 1]:
        if start_neighbors[lo] == s1:
            return lo
    return wp.int32(-1)


@wp.func
def front_label_of(
    s0: wp.int32,
    s1: wp.int32,
    n_sources: wp.int32,
    start_offsets: wp.array[wp.int32],
    start_neighbors: wp.array[wp.int32],
) -> wp.int32:
    # ``front_label_ends``' inverse; a line end ``s1`` is always a start neighbour of ``s0``.
    if s1 < 0:
        return s0
    if s1 == s0:
        return n_sources + start_neighbors.shape[0] + s0
    return n_sources + start_halfedge(s0, s1, start_offsets, start_neighbors)


@wp.func
def point_source_distance(
    a: wp.vec3, b: wp.vec3, c: wp.vec3, da: wp.float64, db: wp.float64, check_cross: wp.int32
) -> wp.float64:
    # The distance to ``c`` from a point source on the far side of line ``ab`` from ``c``, at ``da``
    # from ``a`` and ``db`` from ``b``: the source placed in the face's unfolded plane by the two
    # distances, in ``float64``. ``-1`` when the three do not place it (or, with ``check_cross``,
    # when its straight path to ``c`` misses the open segment ``ab``). Coordinates are scaled by
    # ``|ab|``: ``a = (0, 0)``, ``b = (e2, 0)``, ``c = (cx, cy)``, the source ``(sx, sy)``.
    ab = to_vec3d(b) - to_vec3d(a)
    ac = to_vec3d(c) - to_vec3d(a)
    e2 = wp.dot(ab, ab)
    cx = wp.dot(ac, ab)
    cy2 = e2 * wp.dot(ac, ac) - cx * cx
    if not (e2 > wp.float64(0.0) and cy2 > wp.float64(0.0)):
        return wp.float64(-1.0)
    sx = ((da - db) * (da + db) + e2) / wp.float64(2.0)
    sy2 = da * da * e2 - sx * sx
    if not (sy2 > wp.float64(-1e-6) * (e2 * e2)):
        return wp.float64(-1.0)
    cy = wp.sqrt(cy2)
    sy = -wp.sqrt(wp.max(sy2, wp.float64(0.0)))
    t = (cx - sx) * sy
    h = sy - cy
    if check_cross != 0:
        if not (sx * h + t < wp.float64(0.0) and (sx - e2) * h + t > wp.float64(0.0)):
            return wp.float64(-1.0)
    return wp.sqrt(((cx - sx) * (cx - sx) + (cy - sy) * (cy - sy)) / e2)


@wp.func
def linear_field_at(
    a: wp.vec3, va: wp.float32, b: wp.vec3, vb: wp.float32, c: wp.vec3
) -> wp.float32:
    # The plane wave through ``a`` and ``b`` (values ``va``, ``vb``) carried to ``c``, or ``-1``.
    if vb < va:
        step = front_triangle_step(a - b, c - b, va - vb)
        if step < wp.float32(0.0):
            return wp.float32(-1.0)
        return vb + step
    step = front_triangle_step(b - a, c - a, vb - va)
    if step < wp.float32(0.0):
        return wp.float32(-1.0)
    return va + step


@wp.func
def distance_to_start(
    v: wp.int32,
    s0: wp.int32,
    s1: wp.int32,
    vertices: wp.array[wp.vec3],
    keys: wp.array[wp.uint64],
    source_vertex: wp.array[wp.int32],
    halfedge_source: wp.array[wp.int32],
    start_neighbors: wp.array[wp.int32],
) -> wp.float64:
    # Reached vertex ``v``'s distance to start point ``s0`` (``s1 = -1``) or to the line of start
    # edge ``s0``-``s1``, from its own distance and label, or ``-1`` where that label does not
    # tell: equal for the same start, and between a start edge and its end point the right
    # triangle of ``v``'s offset along the edge.
    key = keys[v]
    vs, ve = front_label_ends(
        front_key_label(key), source_vertex.shape[0], halfedge_source, start_neighbors
    )
    dv = wp.float64(front_key_distance(key))
    if (ve >= 0) == (s1 >= 0):
        if (vs == s0 and ve == s1) or (vs == s1 and ve == s0):
            return dv
        return wp.float64(-1.0)
    s = s0
    r = s1
    if s1 >= 0:
        if vs != s0 and vs != s1:
            return wp.float64(-1.0)
        s = vs
        r = wp.where(vs == s0, s1, s0)
    else:
        if vs != s0 and ve != s0:
            return wp.float64(-1.0)
        r = wp.where(vs == s0, ve, vs)
    ps = vertices[source_vertex[s]]
    # The unit direction from ``s`` to ``r`` by the reference's normalization (a reciprocal, then
    # three products), zero for coincident points.
    along = vertices[source_vertex[r]] - ps
    norm = wp.sqrt(wp.length_sq(along))
    unit = wp.where(
        norm <= wp.float32(0.0), wp.vec3(0.0, 0.0, 0.0), (wp.float32(1.0) / norm) * along
    )
    t = wp.float64(wp.dot(vertices[v] - ps, unit))
    if s1 >= 0:
        return wp.sqrt(wp.max(wp.float64(0.0), dv * dv - t * t))
    return wp.sqrt(dv * dv + t * t)


@wp.func
def nearest_start_edge(
    p: wp.vec3,
    s0: wp.int32,
    s1: wp.int32,
    vertices: wp.array[wp.vec3],
    source_vertex: wp.array[wp.int32],
    start_offsets: wp.array[wp.int32],
    start_neighbors: wp.array[wp.int32],
) -> tuple[wp.int32, wp.int32]:
    # Given ``p`` near the line through start points ``s0`` and ``s1`` of one group: that start
    # edge if ``p`` projects inside it; otherwise the start edge beyond its end that ``p``
    # projects into, walking at most 16 edges along the line, or the end point (``s1 = -1``) where
    # none does. Start neighbours are tried in ascending order, the last one ``p`` lies beyond
    # leading the walk.
    p0 = vertices[source_vertex[s0]]
    d = vertices[source_vertex[s1]] - p0
    t = wp.dot(p - p0, d)
    if t >= wp.float32(0.0) and t <= wp.length_sq(d):
        return s0, s1
    s = wp.where(t < wp.float32(0.0), s0, s1)
    other = wp.where(t < wp.float32(0.0), s1, s0)
    for step in range(16):
        ps = vertices[source_vertex[s]]
        next_start = wp.int32(-1)
        for h in range(start_offsets[s], start_offsets[s + 1]):
            r = start_neighbors[h]
            if r != other:
                dr = vertices[source_vertex[r]] - ps
                tr = wp.dot(p - ps, dr)
                if tr >= wp.float32(0.0):
                    if tr <= wp.length_sq(dr):
                        return s, r
                    next_start = r
        if next_start < 0:
            return s, wp.int32(-1)
        if step == 15:
            return s, next_start
        other = s
        s = next_start
    return s, wp.int32(-1)


@wp.func
def distance_at_corner(
    pa: wp.vec3,
    pb: wp.vec3,
    pc: wp.vec3,
    s0: wp.int32,
    s1: wp.int32,
    da: wp.float64,
    db: wp.float64,
    check_cross: wp.int32,
    vertices: wp.array[wp.vec3],
    source_vertex: wp.array[wp.int32],
    start_offsets: wp.array[wp.int32],
    start_neighbors: wp.array[wp.int32],
) -> wp.float64:
    # The distance to ``c`` from start point ``s0`` (``s1 = -1``) or the line of start edge
    # ``s0``-``s1``, given ``a``'s and ``b``'s distances to it; ``-1`` where the circular field is
    # not placed or ``c`` is not beside that start edge.
    if s1 < 0:
        return point_source_distance(pa, pb, pc, da, db, check_cross)
    step = wp.float32(-1.0)
    if db < da:
        step = front_triangle_step(pa - pb, pc - pb, wp.float32(wp.abs(db - da)))
    else:
        step = front_triangle_step(pb - pa, pc - pa, wp.float32(wp.abs(db - da)))
    if step < wp.float32(0.0):
        return wp.float64(-1.0)
    e0, e1 = nearest_start_edge(pc, s0, s1, vertices, source_vertex, start_offsets, start_neighbors)
    if e0 != s0 or e1 != s1:
        return wp.float64(-1.0)
    return wp.min(da, db) + wp.float64(step)


@wp.func
def straight_distance_to_start(
    p: wp.vec3,
    s0: wp.int32,
    s1: wp.int32,
    infinite_line: wp.int32,
    vertices: wp.array[wp.vec3],
    source_vertex: wp.array[wp.int32],
) -> wp.float64:
    # The straight-line distance from ``p`` to start point ``s0`` or start edge ``s0``-``s1`` (or
    # its whole line), never above the distance along the surface.
    p0 = vertices[source_vertex[s0]]
    if s1 < 0:
        return wp.float64(wp.sqrt(wp.length_sq(p - p0)))
    p1 = vertices[source_vertex[s1]]
    d = p1 - p0
    if infinite_line == 0:
        dt = wp.dot(p - p0, d)
        closest = p0
        if dt > wp.float32(0.0):
            if dt >= wp.length_sq(d):
                closest = p1
            else:
                ratio = dt / wp.length_sq(d)
                closest = (wp.float32(1.0) - ratio) * p0 + ratio * p1
        return wp.float64(wp.sqrt(wp.length_sq(p - closest)))
    if not (wp.length_sq(d) > wp.float32(0.0)):
        return wp.float64(wp.sqrt(wp.length_sq(p - p0)))
    param = wp.dot(d, p - p0) / wp.length_sq(d)
    return wp.float64(wp.sqrt(wp.length_sq(p - (p0 + param * d))))


@wp.func
def between_groups_offer(
    a: wp.int32,
    b: wp.int32,
    c: wp.int32,
    w: wp.int32,
    va: wp.float32,
    vertices: wp.array[wp.vec3],
    keys: wp.array[wp.uint64],
    source_vertex: wp.array[wp.int32],
    start_offsets: wp.array[wp.int32],
    start_neighbors: wp.array[wp.int32],
    halfedge_source: wp.array[wp.int32],
    region: wp.array[wp.int32],
) -> wp.uint64:
    # Corner ``c`` where ``a`` and ``b`` (``va <= vb``) were reached from starts of different
    # groups: the straight path from a start to ``c`` can cross ``ab`` near the seam, so each
    # start's field is carried to the other corner through the face across ``ab`` (corner ``w``),
    # and to ``c`` from there, never below the straight-line distance. Where a region's front
    # meets another, the plane wave through ``a`` and ``b``. ``FRONT_UNREACHED`` when nothing is
    # offered.
    n_sources = source_vertex.shape[0]
    has_w = False
    if w >= 0:
        has_w = front_key_distance(keys[w]) < wp.inf
    best = wp.float32(wp.inf)
    best_label = wp.int32(-1)
    vc_now = front_key_distance(keys[c])
    pc = vertices[c]
    for side in range(2):
        x = wp.where(side == 0, a, b)
        y = wp.where(side == 0, b, a)
        if has_w:
            label_x = front_key_label(keys[x])
            s0, s1 = front_label_ends(label_x, n_sources, halfedge_source, start_neighbors)
            if region[s0] == 0:
                min_vc = straight_distance_to_start(pc, s0, s1, 0, vertices, source_vertex)
                if min_vc < wp.float64(wp.min(best, vc_now)):
                    dx = wp.float64(front_key_distance(keys[x]))
                    dw = distance_to_start(
                        w, s0, s1, vertices, keys, source_vertex, halfedge_source, start_neighbors
                    )
                    if dw >= wp.float64(0.0):
                        vy = distance_at_corner(
                            vertices[x],
                            vertices[w],
                            vertices[y],
                            s0,
                            s1,
                            dx,
                            dw,
                            0,
                            vertices,
                            source_vertex,
                            start_offsets,
                            start_neighbors,
                        )
                        if vy >= wp.float64(0.0):
                            dy = wp.max(
                                vy,
                                straight_distance_to_start(
                                    vertices[y], s0, s1, 0, vertices, source_vertex
                                ),
                            )
                            vc = distance_at_corner(
                                vertices[x],
                                vertices[y],
                                pc,
                                s0,
                                s1,
                                dx,
                                dy,
                                1,
                                vertices,
                                source_vertex,
                                start_offsets,
                                start_neighbors,
                            )
                            if vc >= wp.float64(0.0):
                                v = wp.float32(wp.max(vc, min_vc))
                                if s1 >= 0:
                                    v = wp.max(v, next_up(va))
                                if v < best:
                                    best = v
                                    best_label = label_x
    if best == wp.inf:
        sa, _ea = front_label_ends(
            front_key_label(keys[a]), n_sources, halfedge_source, start_neighbors
        )
        sb, _eb = front_label_ends(
            front_key_label(keys[b]), n_sources, halfedge_source, start_neighbors
        )
        if region[sa] != 0 or region[sb] != 0:
            vb = front_key_distance(keys[b])
            field = linear_field_at(vertices[a], va, vertices[b], vb, pc)
            if field >= wp.float32(0.0):
                best = wp.max(field, next_up(va))
                s = wp.where(region[sa] != 0, sa, sb)
                best_label = front_label_of(s, s, n_sources, start_offsets, start_neighbors)
    if best < wp.inf:
        return front_key(best, best_label)
    return FRONT_UNREACHED


@wp.func
def near_starts_try(
    a: wp.int32,
    b: wp.int32,
    s0: wp.int32,
    s1: wp.int32,
    va: wp.float32,
    pc: wp.vec3,
    vertices: wp.array[wp.vec3],
    keys: wp.array[wp.uint64],
    source_vertex: wp.array[wp.int32],
    start_offsets: wp.array[wp.int32],
    start_neighbors: wp.array[wp.int32],
    halfedge_source: wp.array[wp.int32],
) -> wp.float32:
    # One start's offer to ``c`` from ``a`` and ``b``'s distances to it, or ``inf``.
    da = distance_to_start(
        a, s0, s1, vertices, keys, source_vertex, halfedge_source, start_neighbors
    )
    if da < wp.float64(0.0):
        return wp.float32(wp.inf)
    db = distance_to_start(
        b, s0, s1, vertices, keys, source_vertex, halfedge_source, start_neighbors
    )
    if db < wp.float64(0.0):
        return wp.float32(wp.inf)
    dc = distance_at_corner(
        vertices[a],
        vertices[b],
        pc,
        s0,
        s1,
        da,
        db,
        1,
        vertices,
        source_vertex,
        start_offsets,
        start_neighbors,
    )
    if dc < wp.float64(0.0):
        return wp.float32(wp.inf)
    vc = wp.float32(dc)
    if s1 >= 0:
        vc = wp.max(vc, next_up(va))
    return vc


@wp.func
def near_starts_offer(
    a: wp.int32,
    b: wp.int32,
    c: wp.int32,
    w: wp.int32,
    va: wp.float32,
    vb: wp.float32,
    vertices: wp.array[wp.vec3],
    keys: wp.array[wp.uint64],
    source_vertex: wp.array[wp.int32],
    start_offsets: wp.array[wp.int32],
    start_neighbors: wp.array[wp.int32],
    halfedge_source: wp.array[wp.int32],
    region: wp.array[wp.int32],
) -> wp.uint64:
    # Corner ``c`` where ``a`` and ``b`` (``va <= vb``) were reached from starts of one group, not
    # both from one start point: near a region the plane wave through them; near a line each is
    # labelled with its nearest start point or start edge, and ``c`` takes the circular field of
    # a point or the linear field of an edge, the start nearest ``c`` if neither of theirs reaches
    # it, and the plane wave, floored by the straight line, if that does not either.
    n_sources = source_vertex.shape[0]
    pa = vertices[a]
    pb = vertices[b]
    pc = vertices[c]
    label_a = front_key_label(keys[a])
    label_b = front_key_label(keys[b])
    source, end_a = front_label_ends(label_a, n_sources, halfedge_source, start_neighbors)
    source_b, end_b = front_label_ends(label_b, n_sources, halfedge_source, start_neighbors)
    plane = linear_field_at(pa, va, pb, vb, pc)
    plane_wave = wp.float32(wp.inf)
    if plane >= wp.float32(0.0):
        plane_wave = wp.max(plane, next_up(va))
    if region[source] != 0:
        if plane_wave < wp.inf:
            return front_key(
                plane_wave,
                front_label_of(source, source, n_sources, start_offsets, start_neighbors),
            )
        return FRONT_UNREACHED
    if end_a < 0 and end_b < 0:
        if start_halfedge(source, source_b, start_offsets, start_neighbors) < 0:
            return between_groups_offer(
                a,
                b,
                c,
                w,
                va,
                vertices,
                keys,
                source_vertex,
                start_offsets,
                start_neighbors,
                halfedge_source,
                region,
            )
    best = near_starts_try(
        a,
        b,
        source,
        end_a,
        va,
        pc,
        vertices,
        keys,
        source_vertex,
        start_offsets,
        start_neighbors,
        halfedge_source,
    )
    best_label = label_a
    if not (source_b == source and end_b == end_a) and not (
        end_a >= 0 and source_b == end_a and end_b == source
    ):
        vc = near_starts_try(
            a,
            b,
            source_b,
            end_b,
            va,
            pc,
            vertices,
            keys,
            source_vertex,
            start_offsets,
            start_neighbors,
            halfedge_source,
        )
        if vc < best:
            best = vc
            best_label = label_b
    if end_a < 0 and end_b < 0:
        vc = near_starts_try(
            a,
            b,
            source,
            source_b,
            va,
            pc,
            vertices,
            keys,
            source_vertex,
            start_offsets,
            start_neighbors,
            halfedge_source,
        )
        if vc < best:
            best = vc
            best_label = front_label_of(source, source_b, n_sources, start_offsets, start_neighbors)
    if best < wp.inf:
        return front_key(best, best_label)
    s0 = source
    s1 = source_b
    if end_a >= 0:
        s1 = end_a
    elif end_b >= 0:
        s0 = source_b
        s1 = end_b
    s0, s1 = nearest_start_edge(pc, s0, s1, vertices, source_vertex, start_offsets, start_neighbors)
    vc = near_starts_try(
        a,
        b,
        s0,
        s1,
        va,
        pc,
        vertices,
        keys,
        source_vertex,
        start_offsets,
        start_neighbors,
        halfedge_source,
    )
    label = front_label_of(s0, s1, n_sources, start_offsets, start_neighbors)
    if vc < wp.inf:
        return front_key(vc, label)
    if plane_wave < wp.inf:
        min_vc = wp.min(
            straight_distance_to_start(pc, source, end_a, 1, vertices, source_vertex),
            straight_distance_to_start(pc, source_b, end_b, 1, vertices, source_vertex),
        )
        return front_key(wp.max(plane_wave, wp.float32(min_vc)), label)
    return FRONT_UNREACHED


@wp.func
def triangle_offer(
    a: wp.int32,
    b: wp.int32,
    c: wp.int32,
    w: wp.int32,
    vertices: wp.array[wp.vec3],
    keys: wp.array[wp.uint64],
    source_vertex: wp.array[wp.int32],
    start_offsets: wp.array[wp.int32],
    start_neighbors: wp.array[wp.int32],
    halfedge_source: wp.array[wp.int32],
    group: wp.array[wp.int32],
    region: wp.array[wp.int32],
) -> wp.uint64:
    # Corner ``c``'s offer across its face from the other two, ``a`` then ``b`` in the face's order
    # (``w`` the corner across ``ab``), both reached: the nearer of them first, nothing when ``c``
    # is already no farther; one start point's circular field when both came straight from it,
    # otherwise the seam between groups or the starts of one group.
    va = front_key_distance(keys[a])
    vb = front_key_distance(keys[b])
    if vb < va:
        t = a
        a = b
        b = t
        tv = va
        va = vb
        vb = tv
    if front_key_distance(keys[c]) <= va:
        return FRONT_UNREACHED
    n_sources = source_vertex.shape[0]
    label_a = front_key_label(keys[a])
    label_b = front_key_label(keys[b])
    if label_a == label_b and label_a < n_sources:
        dc = point_source_distance(
            vertices[a], vertices[b], vertices[c], wp.float64(va), wp.float64(vb), 1
        )
        if dc >= wp.float64(0.0):
            return front_key(wp.float32(dc), label_a)
        return FRONT_UNREACHED
    sa, _ea = front_label_ends(label_a, n_sources, halfedge_source, start_neighbors)
    sb, _eb = front_label_ends(label_b, n_sources, halfedge_source, start_neighbors)
    if group[sa] != group[sb]:
        return between_groups_offer(
            a,
            b,
            c,
            w,
            va,
            vertices,
            keys,
            source_vertex,
            start_offsets,
            start_neighbors,
            halfedge_source,
            region,
        )
    return near_starts_offer(
        a,
        b,
        c,
        w,
        va,
        vb,
        vertices,
        keys,
        source_vertex,
        start_offsets,
        start_neighbors,
        halfedge_source,
        region,
    )


@wp.func
def fast_marching_face(
    f: wp.int32,
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    opposite: wp.array[wp.int32],
    source_vertex: wp.array[wp.int32],
    start_offsets: wp.array[wp.int32],
    start_neighbors: wp.array[wp.int32],
    halfedge_source: wp.array[wp.int32],
    group: wp.array[wp.int32],
    region: wp.array[wp.int32],
    keys: wp.array[wp.uint64],
    out_keys: wp.array[wp.uint64],
    out_state: wp.array[wp.int32],
) -> wp.int32:
    # One face of a front's round: face ``f``'s offers to its three corners. Returns the
    # corners it lowered below the round's key, a bit each.
    lowered = wp.int32(0)
    for k in range(3):
        # The smallest key the face offers its corner ``c`` from the other two, ``a`` and ``b`` in
        # the face's order after it: along each edge (the origin's label, the distance strictly
        # past it), and across the face once both are reached.
        c = faces[3 * f + k]
        a = faces[3 * f + (k + 1) % 3]
        b = faces[3 * f + (k + 2) % 3]
        pc = vertices[c]
        key_a = keys[a]
        key_b = keys[b]
        va = front_key_distance(key_a)
        vb = front_key_distance(key_b)
        offer = FRONT_UNREACHED
        if va < wp.inf:
            offer = wp.min(
                offer,
                front_key(front_past(va, front_edge_step(vertices[a], pc)), front_key_label(key_a)),
            )
        if vb < wp.inf:
            offer = wp.min(
                offer,
                front_key(front_past(vb, front_edge_step(vertices[b], pc)), front_key_label(key_b)),
            )
            if va < wp.inf:
                w = wp.int32(-1)
                if opposite.shape[0] > 0:
                    w = opposite[3 * f + (k + 1) % 3]
                offer = wp.min(
                    offer,
                    triangle_offer(
                        a,
                        b,
                        c,
                        w,
                        vertices,
                        keys,
                        source_vertex,
                        start_offsets,
                        start_neighbors,
                        halfedge_source,
                        group,
                        region,
                    ),
                )
        # Commit an offer whose distance is below the round's distance of ``c`` (a smaller label at
        # the same distance is no offer): an ``atomic_min``, exact and independent of arrival
        # order, and the round's progress flag (a plain store; every writer stores ``1``).
        # ``out_keys[c]`` is first lowered to the round's own key, which it may still be above.
        key = keys[c]
        if key < out_keys[c]:
            wp.atomic_min(out_keys, c, key)
        if front_key_distance(offer) < front_key_distance(key):
            wp.atomic_min(out_keys, c, offer)
            out_state[LOOP_PROGRESS] = 1
            lowered |= 1 << k
    return lowered


# The front's rounds. A round is every face's offers to its three corners from the round's ``keys``,
# lowered into the other buffer, which holds the round before ``keys`` on entry (the wrapper
# alternates the two): keys only fall, so lowering each corner to ``keys`` first
# (``fast_marching_face``) makes the result ``keys`` lowered by the offers, a vertex on no face
# never changing. Every offer reads the previous round only, so a round is a pure function of
# ``keys``, the same on both devices and under any interleaving.
#
# The reference front pops the nearest vertex and offers its neighbours along each edge, and
# across each face only where the edge did not lower the neighbour, reading its state as it
# then stands; its updates read the labels too, so its answer follows the order its queue
# pops in (and the order it walks each vertex's ring). This is the fixpoint of the same
# updates with every one offered each round: equal on well-shaped meshes, a few per cent of
# the range lower where needles and obtuse faces reject updates, and as close to the exact
# geodesic distance.
#
# On CUDA a round lowers few vertices (0.5 % of an icosphere of 164 k, 22 % of ``dragon``), and a
# face none of whose keys moved in the last round has nothing left to offer, so faces go by blocks,
# most of which return at once. The mesh is renumbered along a Hilbert curve first
# (``order_front_vertices``, ``order_front_faces``), so a block's ``FRONT_BLOCK_FACES`` faces read a
# few patches of ``1 << FRONT_PATCH_SHIFT`` consecutive vertices (``front_block_patches``), and a
# vertex lowered in round ``r`` stamps its patch ``r + 1``: a block with no patch stamped for the
# round is done. A key the last round lowered is one its patch's blocks, all of them awake, carry
# into the other buffer; the rest are equal there already, so the round is still the whole mesh's
# to the bit.
#
# A block is a warp. Against a launch over every face: 0.34x on ``dragon`` and 0.48x on bunny from
# one source, 0.77x on ``icosphere(4)``, 0.79x on ``icosphere(2)`` from sixteen and 1.07x (0.03 ms)
# from one. With 256 faces a block 0.39x and 0.86x on the first two, and with eight such warps to a
# launched block, which its slowest holds, 0.36x and 0.79x. Declined: a face of an awake block
# testing its own patches, level.
FRONT_BLOCK_FACES = 32
FRONT_PATCH_SHIFT = wp.int32(3)
# Patches a block lists, no more than its lanes; one that reads more is never skipped, which
# ``FRONT_AWAKE`` marks.
FRONT_BLOCK_PATCHES = 32
FRONT_AWAKE = wp.int32(-2)


@wp.kernel
def order_front_vertices(
    order: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    keys: wp.array[wp.uint64],
    out_rank: wp.array[wp.int32],
    out_vertices: wp.array[wp.vec3],
    out_keys: wp.array[wp.uint64],
    out_relaxed: wp.array[wp.uint64],
) -> None:
    # The mesh's vertices and their seeded keys, in both of the rounds' buffers, along ``order``.
    i = wp.int32(wp.tid())
    v = order[i]
    out_rank[v] = i
    out_vertices[i] = vertices[v]
    out_keys[i] = keys[v]
    out_relaxed[i] = keys[v]


@wp.kernel
def front_face_keys(
    faces: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    out_keys: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # The faces' sort: by their first vertex in the new order.
    f = wp.int32(wp.tid())
    a, b, c = corner_triple(faces, f)
    out_keys[f] = wp.min(rank[a], wp.min(rank[b], rank[c]))
    out_order[f] = f


@wp.kernel
def order_front_faces(
    order: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    opposite: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_opposite: wp.array[wp.int32],
) -> None:
    # The faces along ``order`` over the renumbered vertices, and their ``opposite_vertices``.
    i = wp.int32(wp.tid())
    f = order[i]
    for k in range(3):
        out_faces[3 * i + k] = rank[faces[3 * f + k]]
        if opposite:
            w = opposite[3 * f + k]
            if w >= 0:
                w = rank[w]
            out_opposite[3 * i + k] = w


@wp.kernel
def front_block_patches(
    faces: wp.array[wp.int32], opposite: wp.array[wp.int32], out_patches: wp.array2d[wp.int32]
) -> None:
    # The patches whose keys a block's faces read, ascending, ``-1`` past the last: the block takes
    # its least patch above the one before until there is none.
    block, lane = wp.tid()
    f = FRONT_BLOCK_FACES * block + lane
    last = wp.int32(-1)
    for slot in range(FRONT_BLOCK_PATCHES + 1):
        least = INT32_MAX_CONSTANT + 0 * lane
        if 3 * f < faces.shape[0]:
            for k in range(3):
                patch = faces[3 * f + k] >> FRONT_PATCH_SHIFT
                if patch > last:
                    least = wp.min(least, patch)
                if opposite:
                    if opposite[3 * f + k] >= 0:
                        patch = opposite[3 * f + k] >> FRONT_PATCH_SHIFT
                        if patch > last:
                            least = wp.min(least, patch)
        least = block_min(least)
        if slot == FRONT_BLOCK_PATCHES:
            if least != INT32_MAX_CONSTANT and lane == 0:
                out_patches[block, 0] = FRONT_AWAKE
        elif lane == 0:
            out_patches[block, slot] = wp.where(least == INT32_MAX_CONSTANT, -1, least)
        if least != INT32_MAX_CONSTANT:
            last = least


@wp.kernel
def fast_marching_pass(
    step: wp.int32,
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    opposite: wp.array[wp.int32],
    source_vertex: wp.array[wp.int32],
    start_offsets: wp.array[wp.int32],
    start_neighbors: wp.array[wp.int32],
    halfedge_source: wp.array[wp.int32],
    group: wp.array[wp.int32],
    region: wp.array[wp.int32],
    patches: wp.array2d[wp.int32],
    keys: wp.array[wp.uint64],
    out_keys: wp.array[wp.uint64],
    out_stamps: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # One round of the loop's body, ``step`` of it. The stamps start at zero, so the first round
    # wakes every block. A stamp this round overwrites reads as awake too, and does no harm.
    block, lane = wp.tid()
    round_index = out_state[LOOP_ROUND] + step
    awake = wp.int32(0)
    if lane < FRONT_BLOCK_PATCHES:
        patch = patches[block, lane]
        if patch == FRONT_AWAKE:
            awake = 1
        elif patch >= 0:
            awake = wp.where(out_stamps[patch] >= round_index, 1, 0)
    if block_max(awake) == 0:
        return
    f = FRONT_BLOCK_FACES * block + lane
    if 3 * f >= faces.shape[0]:
        return
    lowered = fast_marching_face(
        f,
        vertices,
        faces,
        opposite,
        source_vertex,
        start_offsets,
        start_neighbors,
        halfedge_source,
        group,
        region,
        keys,
        out_keys,
        out_state,
    )
    for k in range(3):
        if (lowered & (1 << k)) != 0:
            out_stamps[faces[3 * f + k] >> FRONT_PATCH_SHIFT] = round_index + 1


@wp.kernel
def ordered_front_distances(
    order: wp.array[wp.int32], keys: wp.array[wp.uint64], out_keys: wp.array[wp.uint64]
) -> None:
    # The front's keys back in the mesh's own vertex order.
    i = wp.int32(wp.tid())
    out_keys[order[i]] = keys[i]


@wp.kernel
def fast_marching_rounds_serial(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    opposite: wp.array[wp.int32],
    source_vertex: wp.array[wp.int32],
    start_offsets: wp.array[wp.int32],
    start_neighbors: wp.array[wp.int32],
    halfedge_source: wp.array[wp.int32],
    group: wp.array[wp.int32],
    region: wp.array[wp.int32],
    max_rounds: wp.int32,
    keys: wp.array[wp.uint64],
    relaxed: wp.array[wp.uint64],
    state: wp.array[wp.int32],
) -> None:
    # dim=1, the CPU device's round loop: each pair of rounds over every face and
    # its ``loop_advance``, as one thread's loops in face order, until the state's
    # condition stops the loop: the keys of ``fast_marching_pass``'s rounds.
    n_faces = faces.shape[0] // 3
    while state[LOOP_CONDITION] != 0:
        for f in range(n_faces):
            fast_marching_face(
                f,
                vertices,
                faces,
                opposite,
                source_vertex,
                start_offsets,
                start_neighbors,
                halfedge_source,
                group,
                region,
                keys,
                relaxed,
                state,
            )
        for f in range(n_faces):
            fast_marching_face(
                f,
                vertices,
                faces,
                opposite,
                source_vertex,
                start_offsets,
                start_neighbors,
                halfedge_source,
                group,
                region,
                relaxed,
                keys,
                state,
            )
        advance_round_loop(max_rounds, state)


@wp.kernel
def front_distances(keys: wp.array[wp.uint64], out_distances: wp.array[wp.float32]) -> None:
    # The fixpoint's distances, ``inf`` where no start was reached.
    v = wp.int32(wp.tid())
    out_distances[v] = front_key_distance(keys[v])


# The unfolding front (``method="meshlab"``) runs in ``float64``, as the reference does: its tests
# are acos/Heron compositions whose ``float32`` forms drift a few 1e-6 of the range. Each vertex
# also carries the source whose front reached it, since an offer unfolds across a face only when its
# two corners came from the same source; with one source every reached vertex has it, and no labels
# are kept.

# The reference's relative tolerance on its triangle-inequality tests, the ``float`` literal
# ``.0001f`` widened to ``double``.
UNFOLDING_TOLERANCE = wp.float64(9.999999747378752e-05)
# How far above a target's distance a ``float32`` unfolded offer must lie to be dropped unrefined,
# relative to the distances and edges it is formed from (the filter in ``ordered_offer``).
UNFOLDING_FILTER_MARGIN = wp.float64(1e-3)


@wp.func
def heron_half_cosine(numerator: wp.Float, denominator: wp.Float) -> wp.Float:
    # ``min(1, sqrt(numerator / denominator))`` with C's ``std::min`` on a NaN: a negative or
    # undefined ratio yields ``1``. The cosine of half the virtual triangle's angle, which the
    # reference turns into that angle as ``2 acos`` of it.
    ratio = numerator / denominator
    q = type(ratio)(1.0)
    if ratio >= type(ratio)(0.0) and ratio < type(ratio)(1.0):
        q = wp.sqrt(ratio)
    return q


@wp.func
def virtual_triangle_ratios(
    d_origin: wp.Float, d_partner: wp.Float, ec_w1: wp.Float
) -> tuple[wp.Float, wp.Float]:
    # The virtual triangle's ``a = s / ec_w1`` and ``b = a s``, ``s`` its semi-perimeter, from
    # which both half-angles' Heron ratios ``(b - a d_partner) / d_origin`` and
    # ``(b - a d_origin) / d_partner`` are formed: the preamble ``unfolded_distance`` and
    # ``vcg_unfolded_distance`` share, in the reference's operation order.
    s = (d_origin + d_partner + ec_w1) / type(ec_w1)(2.0)
    a = s / ec_w1
    return a, a * s


@wp.func
def unfolded_distance(
    ew_c: wp.Float,
    ew_w1: wp.Float,
    ec_w1: wp.Float,
    cos_alpha: wp.Float,
    cos_beta: wp.Float,
    d_partner: wp.Float,
    d_origin: wp.Float,
) -> wp.Float:
    # The distance ``target`` is offered across its face from ``origin`` once ``partner`` (the
    # face's third corner) is reached too: the virtual source both distances place on the far side
    # of the edge ``origin partner``, unfolded into the face's plane, and the straight line from it.
    # ``ew_c``, ``ew_w1`` and ``ec_w1`` are the edges target-origin, target-partner and
    # origin-partner, ``cos_alpha`` and ``cos_beta`` the face's interior angle cosines at origin and
    # partner. Where the line would leave the face past ``origin`` (its angle there plus the virtual
    # triangle's exceeds pi) the offer is the edge from ``origin``; past ``partner``, the edge from
    # ``partner``. An angle whose cosine leaves ``[-1, 1]`` (NaN on a zero-length edge) is NaN in
    # the reference, which fails its test and, when it is the angle at ``origin`` the final line
    # needs, drops the offer: ``+inf`` here.
    #
    # The reference forms each angle with ``acos`` and the line with ``cos`` and ``sin`` of
    # ``pi`` minus their sum; here every angle stays a cosine, since in ``float64`` the
    # transcendentals were most of the pass's time. Both angles lie in ``[0, pi]``, so
    # ``alpha + 2 acos(q) > pi`` is ``cos(alpha) < 1 - 2 q^2`` (cosine falls on ``[0, pi]``), and
    # the line needs only the sum's cosine and sine, composed from ``cos(2 acos(q)) = 2 q^2 - 1``
    # and ``sin = 2 q sqrt(1 - q^2)``. The two forms agree to rounding, and a rounding flip of
    # either test cannot move the offer: at the boundary the line passes through that corner, so
    # both branches give its edge.
    one = type(ew_c)(1.0)
    two = type(ew_c)(2.0)
    alpha_defined = cos_alpha >= -one and cos_alpha <= one
    a, b = virtual_triangle_ratios(d_origin, d_partner, ec_w1)
    q_alpha = heron_half_cosine(b - a * d_partner, d_origin)
    if alpha_defined and cos_alpha < one - two * q_alpha * q_alpha:
        return d_origin + ew_c

    q_beta = heron_half_cosine(b - a * d_origin, d_partner)
    if cos_beta >= -one and cos_beta <= one:
        if cos_beta < one - two * q_beta * q_beta:
            return d_partner + ew_w1
    if not alpha_defined:
        return type(ew_c)(wp.inf)
    # cos and sin of ``theta = pi - (alpha + alpha_)``.
    sin_alpha = wp.sqrt(one - cos_alpha * cos_alpha)
    cos_alpha_ = two * q_alpha * q_alpha - one
    sin_alpha_ = two * q_alpha * wp.sqrt(one - q_alpha * q_alpha)
    cos_theta = sin_alpha * sin_alpha_ - cos_alpha * cos_alpha_
    sin_theta = sin_alpha * cos_alpha_ + cos_alpha * sin_alpha_
    delta = cos_theta * ew_c
    h = sin_theta * ew_c
    return wp.sqrt(h * h + (d_origin + delta) * (d_origin + delta))


@wp.func
def vcg_norm(d: wp.vec3d) -> wp.float64:
    # ``vcg::Point3::Norm``: the square root of ``x x + y y + z z``, summed in that order.
    return wp.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])


@wp.func
def vcg_scaled_direction(d: wp.vec3d, length: wp.float64) -> wp.vec3d:
    # ``d.Normalize() * length``, as ``GeoDistance`` forms its edge vectors: each component divided
    # by the norm (a zero vector left as it is), then multiplied by ``length``.
    n = vcg_norm(d)
    if n > wp.float64(0.0):
        d = wp.vec3d(d[0] / n, d[1] / n, d[2] / n)
    return wp.vec3d(d[0] * length, d[1] * length, d[2] * length)


@wp.func
def vcg_half_angle(numerator: wp.float64, denominator: wp.float64) -> wp.float64:
    # ``2 acos(std::min(1.0, sqrt(numerator / denominator)))``: ``std::min`` returns ``1`` for a
    # NaN square root, which ``heron_half_cosine`` reproduces (it takes the root only of a ratio in
    # ``[0, 1)``, whose root is below ``1``, so the two guards pick the same value).
    return wp.float64(2.0) * wp.acos(heron_half_cosine(numerator, denominator))


@wp.func
def vcg_corner_angle(
    p: wp.vec3d, q: wp.vec3d, r: wp.vec3d, l_pq: wp.float64, l_pr: wp.float64
) -> wp.float64:
    # A face's interior angle at ``p`` as ``GeoDistance`` forms it, for ``alpha`` at the origin
    # and ``beta`` at the partner: the edges from ``p`` normalized and rescaled to their lengths
    # ``l_pq`` and ``l_pr`` (vcg's ``Distance``), then ``acos`` of their dot product over the
    # lengths' product. Both are symmetric in ``q`` and ``r`` bit for bit, and ``beta``'s
    # ``-w1_c`` is the rescaled edge from the partner exactly, so the angle depends on the corner
    # alone and is formed once per face.
    w_q = vcg_scaled_direction(q - p, l_pq)
    w_r = vcg_scaled_direction(r - p, l_pr)
    cosine = ordered_dot(w_q, w_r) / (l_pq * l_pr)
    # C's ``acos``: NaN outside ``[-1, 1]``, where Warp's clamps (and propagates NaN as NaN).
    if cosine >= wp.float64(-1.0) and cosine <= wp.float64(1.0):
        return wp.acos(cosine)
    return wp.float64(wp.nan)


@wp.func
def vcg_unfolded_distance(
    alpha: wp.float64,
    beta: wp.float64,
    ew_c: wp.float64,
    ew_w1: wp.float64,
    ec_w1: wp.float64,
    d_partner: wp.float64,
    d_origin: wp.float64,
) -> wp.float64:
    # ``vcg::tri::Geodesic::GeoDistance`` operation for operation, from the face's angles at the
    # origin and the partner (``vcg_corner_angle``; edges as ``unfolded_distance`` names them), so
    # that it rounds as the reference does: which of two near-equal offers lowers a vertex decides
    # its label, and with it the unfolding downstream. ``unfolded_distance`` is the same line in
    # cosines, cheaper and equal to rounding; it remains the ``float32`` filter's.
    a, b = virtual_triangle_ratios(d_origin, d_partner, ec_w1)
    alpha_ = vcg_half_angle(b - a * d_partner, d_origin)
    if alpha + alpha_ > wp.float64(math.pi):
        return d_origin + ew_c
    beta_ = vcg_half_angle(b - a * d_origin, d_partner)
    if beta + beta_ > wp.float64(math.pi):
        return d_partner + ew_w1
    theta = wp.float64(math.pi) - alpha - alpha_
    delta = wp.cos(theta) * ew_c
    h = wp.sin(theta) * ew_c
    return wp.sqrt(h * h + (d_origin + delta) * (d_origin + delta))


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def unfolding_face_geometry(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    out_lengths: wp.array[wp.vec3d],
    out_cosines: wp.array[wp.vec3d],
    out_angles: wp.array[wp.vec3d],
) -> None:
    # Each face's ``float64`` geometry, formed once before the rounds since the positions never
    # move: ``out_lengths[f][k]``, the edge opposite corner ``k``, and ``out_cosines[f][k]``, the
    # interior angle cosine at corner ``k`` (NaN beside a zero-length edge), and
    # ``out_angles[f][k]`` that angle as the reference forms it, which every offer through the
    # face reads. The lengths are vcg's ``Distance`` bit for bit (no contraction):
    # the offers' tests compare them with distances to a relative tolerance.
    f = wp.int32(wp.tid())
    p0, p1, p2 = face_vertices_vec3d(vertices, faces, f)
    e0 = p2 - p1
    e1 = p0 - p2
    e2 = p1 - p0
    lengths = wp.vec3d(vcg_norm(e0), vcg_norm(e1), vcg_norm(e2))
    out_lengths[f] = lengths
    out_cosines[f] = wp.vec3d(
        -wp.dot(e2, e1) / (lengths[2] * lengths[1]),
        -wp.dot(e0, e2) / (lengths[0] * lengths[2]),
        -wp.dot(e1, e0) / (lengths[1] * lengths[0]),
    )
    out_angles[f] = wp.vec3d(
        vcg_corner_angle(p0, p1, p2, lengths[2], lengths[1]),
        vcg_corner_angle(p1, p2, p0, lengths[0], lengths[2]),
        vcg_corner_angle(p2, p0, p1, lengths[1], lengths[0]),
    )


# The ordered front: vcg's serial queue, a step at a time. The queue pops its nearest pending
# vertex (one lowered since it last popped) and offers each face around it, in the order its
# vertex-face lists hold them, reading every partner's distance as it stands at that moment: a
# partner not yet popped holds a tentative distance, so the answer depends on the pop order, and
# the fixpoint of the offers alone does not fix it (rounds relaxing every face against the last
# round's distances settle elsewhere, up to 1e-4 of the range on scan meshes).
#
# A step pops every pending vertex that nothing pending in its 2-ring precedes (smaller distance,
# then smaller index) and whose distance lies within ``UNFOLDING_WINDOW_EDGES`` mean edges of the
# window floor. Two such pops are at least three rings apart, so neither writes what the other
# reads, and each sees exactly what the queue would show it. The floor is the smallest distance of
# such a 2-ring minimum at the previous step: it keeps a front arriving from far away, nearer the
# sources, from being overtaken, which the 2-ring test alone cannot see, while a vertex held behind
# a cycle (below) does not hold back the rest of the mesh. A vertex the queue has popped
# ``UNFOLDING_RELAX_POPS`` times is caught in a cycle of faces lowering each other below their own
# distances, which the serial queue walks one pop at a time (half a million pops of one vertex on
# ``happy_buddha``); it pops whenever no ordinary pending vertex in its 2-ring precedes it, reading
# the step's starting distances, so a cycle settles in steps instead of pops, at the limit the
# queue creeps to. On dragon, happy_buddha and bunny, from one source or three, no vertex is more
# than 1e-7 of the range off MeshLab (the ``float32`` rounding of the result).
#
# Each step is two launches over double-buffered lists (parity ``p``), a block of lanes per listed
# vertex: ``ordered_pop_pass`` selects and pops ``front[p]``, lowering into ``out_relaxed`` and
# listing every vertex it lowered or kept into ``touched[p]``; ``ordered_settle_pass`` copies the
# lowered distances back into ``labels`` and lists the vertices still pending into
# ``front[1 - p]``. Several sources add ``ordered_relabel_pass`` between the two.
#
# The offers round as the reference's do: the step kernels and the face geometry compile without
# floating-point contraction (``fuse_fp``), the face lengths are vcg's ``Distance`` and the
# unfolded line its ``GeoDistance`` operation for operation (``vcg_unfolded_distance``, its angles
# formed once per face). Where two sources' offers to a vertex tie to the last bits, the rounding
# decides which labels it, and the label decides the unfolding downstream: with contraction two
# ``torus_irregular`` vertices were 2.5e-4 of the range off MeshLab from three sources, and
# without it but with the line in cosines one dragon vertex 1.3e-5.
#
# Declined layouts (CUDA): the step loop as one launch of resident blocks with a grid barrier
# between phases, 1.12-1.44x on dragon and 0.89-0.97x on meshes of 500 to 36 k vertices at the
# best of 2-8 blocks per SM and 16 or 32 lanes, with no setting best on all of them: a size gate
# for a few per cent, and a spin barrier that hangs wherever the blocks are not all resident
# (``compute-sanitizer``, a debugger); one block for a small mesh, 46x on bunny (one SM's
# ``float64`` units then run every pop); 16 or 64 lanes a pop, or 256 to 4 096 blocks, within 3 %
# on bunny and dragon.

# Pops after which a vertex is taken as cycling (``ordered_pop_selected``).
UNFOLDING_RELAX_POPS = 8
# Width of the pop window, in mean edge lengths.
UNFOLDING_WINDOW_EDGES = 2.0
# ``counts`` slots of the ordered front's lists, plus the parity: the pending vertices a step pops
# from, and the vertices it lowered or kept.
ORDERED_FRONT = 0
ORDERED_TOUCHED = 2
# A source label no cycling pop has bid (``ordered_relabel_pass``).
ORDERED_NO_BID = 2147483647


@wp.kernel
def init_ordered_front(
    window_scale: wp.float64,
    out_labels: wp.array[wp.float64],
    out_relaxed: wp.array[wp.float64],
    out_popped: wp.array[wp.float64],
    out_listed: wp.array[wp.int32],
    out_popped_step: wp.array[wp.int32],
    out_pop_count: wp.array[wp.int32],
    out_corner_offsets: wp.array[wp.int32],
    out_source_of: wp.array[wp.int32],
    out_next_source_of: wp.array[wp.int32],
    out_bids: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    out_invalid: wp.array[wp.int32],
    out_window: wp.array[wp.float64],
    out_window_scale: wp.array[wp.float64],
    out_state: wp.array[wp.int32],
) -> None:
    # Every starting value of ``fast_marching_distance(method="meshlab")``'s tables, which one
    # allocation holds uninitialized: a thread a vertex (no distance, label, list entry, pop or
    # bid; a zero corner count), and thread 0 the lists' counts, the range flag, the window
    # ``[0, inf]``, its scale and the loop state. In place of a fill and an upload each.
    v = wp.int32(wp.tid())
    inf = wp.float64(wp.inf)
    out_labels[v] = inf
    out_relaxed[v] = inf
    out_popped[v] = inf
    out_listed[v] = -1
    out_popped_step[v] = -1
    out_pop_count[v] = 0
    out_corner_offsets[v + 1] = 0
    if out_source_of.shape[0] != 0:
        out_source_of[v] = -1
        out_next_source_of[v] = -1
        out_bids[v] = ORDERED_NO_BID
    if v == 0:
        out_corner_offsets[0] = 0
        for slot in range(out_counts.shape[0]):
            out_counts[slot] = 0
        out_invalid[0] = 0
        out_window[0] = wp.float64(0.0)
        out_window[1] = inf
        out_window_scale[0] = window_scale
        for slot in range(out_state.shape[0]):
            out_state[slot] = wp.where(slot == LOOP_CONDITION, 1, 0)


@wp.kernel
def seed_ordered_front(
    sources: wp.array[wp.int32],
    out_labels: wp.array[wp.float64],
    out_relaxed: wp.array[wp.float64],
    out_source_of: wp.array[wp.int32],
    out_next_source_of: wp.array[wp.int32],
    out_listed: wp.array[wp.int32],
    out_front: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    out_invalid: wp.array[wp.int32],
) -> None:
    # Distance zero at each source and its own index as its label (when labels are kept), listed
    # once in ``front[0]`` however often ``sources`` names it. An out-of-range source writes
    # nothing and raises ``out_invalid[0]``.
    t = wp.int32(wp.tid())
    v = sources[t]
    if flag_out_of_range(v, out_labels.shape[0], out_invalid):
        return
    out_labels[v] = wp.float64(0.0)
    out_relaxed[v] = wp.float64(0.0)
    if out_source_of.shape[0] != 0:
        out_source_of[v] = v
        out_next_source_of[v] = v
    if wp.atomic_exch(out_listed, v, -2) != -2:
        out_front[append_slot(out_counts, ORDERED_FRONT)] = v


@wp.kernel
def ordered_corner_records(
    corner_order: wp.array[wp.int32], faces: wp.array[wp.int32], out_records: wp.array[wp.vec4i]
) -> None:
    # For each corner in sorted order, ``(face, its index in the face, the next corner's vertex,
    # the one after)``: everything a pop reads to reach a face's corners, in one load.
    #
    # The wrapper counts and scans each vertex's corners for their offsets though this sort
    # already orders them. Searching each vertex's first sorted corner in this launch on CUDA
    # (``adjacency.emit_sorted_vertex_faces``' form, the CPU keeping the count) saved a launch,
    # a memset and a scan, byte-identical, and timed 0.99-1.02x at 1 k-330 k faces: the call is
    # its front loop.
    e = wp.int32(wp.tid())
    c = corner_order[e]
    f = c // 3
    z = c - 3 * f
    out_records[e] = wp.vec4i(f, z, faces[halfedge_next(c)], faces[halfedge_prev(c)])


@wp.func
def ordered_source(source_of: wp.array[wp.int32], v: wp.int32) -> wp.int32:
    # The source label of ``v``; ``0`` for every vertex when labels are not kept (one source).
    if source_of.shape[0] == 0:
        return wp.int32(0)
    return source_of[v]


# What a pending vertex finds below it in its 2-ring (``ordered_precedence``): nothing, only cycling
# vertices, or an ordinary one. Ordered so the block's maximum is what any lane found.
ORDERED_LOWEST = 0
ORDERED_BELOW_CYCLING = 1
ORDERED_BELOW_ORDINARY = 2


@wp.func
def ordered_precedence(
    u: wp.int32,
    v: wp.int32,
    labels: wp.array[wp.float64],
    popped: wp.array[wp.float64],
    pop_count: wp.array[wp.int32],
) -> wp.int32:
    # Whether ``u`` is pending and precedes ``v`` in the queue's order (smaller distance, then
    # smaller index), and if so whether it is cycling.
    if not (labels[u] < popped[u]):
        return ORDERED_LOWEST
    if not (labels[u] < labels[v] or (labels[u] == labels[v] and u < v)):
        return ORDERED_LOWEST
    if pop_count[u] >= UNFOLDING_RELAX_POPS:
        return ORDERED_BELOW_CYCLING
    return ORDERED_BELOW_ORDINARY


@wp.func
def ordered_pop_selected(
    v: wp.int32,
    lane: wp.int32,
    window_bound: wp.float64,
    neighbors: wp.array[wp.int32],
    neighbor_offsets: wp.array[wp.int32],
    labels: wp.array[wp.float64],
    popped: wp.array[wp.float64],
    pop_count: wp.array[wp.int32],
) -> tuple[wp.bool, wp.bool]:
    # Whether pending ``v`` pops this step, and whether it is an ordinary vertex nothing in its
    # 2-ring precedes (whose distance bounds the next step's window). An ordinary ``v`` pops when
    # it is such a vertex and its distance lies inside the window; a cycling one when no ordinary
    # vertex in its 2-ring precedes it. The block's lanes split the 1-ring, each scanning its
    # neighbours' rings; every lane returns the same answer.
    cycling = pop_count[v] >= UNFOLDING_RELAX_POPS
    stop = ORDERED_BELOW_CYCLING
    if cycling:
        stop = ORDERED_BELOW_ORDINARY
    below = ORDERED_LOWEST
    for e in range(neighbor_offsets[v] + lane, neighbor_offsets[v + 1], wp.block_dim()):
        u = neighbors[e]
        below = wp.max(below, ordered_precedence(u, v, labels, popped, pop_count))
        for e2 in range(neighbor_offsets[u], neighbor_offsets[u + 1]):
            if below >= stop:
                break
            w = neighbors[e2]
            if w != v:
                below = wp.max(below, ordered_precedence(w, v, labels, popped, pop_count))
        if below >= stop:
            break
    below = block_max(below)
    if cycling:
        return below != ORDERED_BELOW_ORDINARY, False
    lowest = below == ORDERED_LOWEST
    return lowest and labels[v] < window_bound, lowest


@wp.func
def list_touched(
    v: wp.int32,
    stamp: wp.int32,
    parity: wp.int32,
    out_listed: wp.array[wp.int32],
    out_touched: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # List ``v`` in ``touched[parity]``, once a step (its stamp swapped to the step's).
    if wp.atomic_exch(out_listed, v, stamp) != stamp:
        slot = append_slot(out_counts, ORDERED_TOUCHED + parity)
        out_touched[parity * out_listed.shape[0] + slot] = v


@wp.func
def ordered_offer_corners(
    v: wp.int32, j: wp.int32, corner_records: wp.array[wp.vec4i], corner_offsets: wp.array[wp.int32]
) -> tuple[wp.int32, wp.int32, wp.int32, wp.int32, wp.int32]:
    # The ``j``-th offer a pop of ``v`` makes, in vcg's visit order: through ``v``'s corners newest
    # face first, each to the corner after ``v`` with the one after that as the partner, then the
    # other way round. Returns the face, ``v``'s corner in it, the target's corner, and the target
    # and partner vertices, all read off one corner record (``ordered_corner_records``).
    record = corner_records[corner_offsets[v + 1] - 1 - j // 2]
    z = record[1]
    k = j % 2
    return record[0], z, (z + 1 + k) % 3, record[2 + k], record[3 - k]


@wp.func
def ordered_offer(
    f: wp.int32,
    z: wp.int32,
    target: wp.int32,
    lengths: wp.array[wp.vec3d],
    cosines: wp.array[wp.vec3d],
    angles: wp.array[wp.vec3d],
    d_v: wp.float64,
    s_v: wp.int32,
    d_partner: wp.float64,
    s_partner: wp.int32,
    d_target: wp.float64,
) -> wp.float64:
    # The offer through face ``f`` from ``v`` (its corner ``z``) at distance ``d_v`` and label
    # ``s_v`` to the corner ``target``, the face's third corner the partner: ``+inf`` while ``v`` is
    # unreached; the unfolded line where the partner is reached from the same source and the three
    # distances ``d_v``, ``d_partner`` and ``inter`` (the edge ``v`` partner) form a triangle by
    # more than the relative tolerance; else the edge ``v target``. An unreached partner (``+inf``)
    # always fails the triangle test. These tests choose between two different offers, so they
    # read the edge length and the distances exactly as the reference does. The edges and cosines
    # are named as in ``unfolded_distance``; the angles are the reference's (``vcg_corner_angle``).
    partner = 3 - z - target
    face_lengths = lengths[f]
    face_cosines = cosines[f]
    face_angles = angles[f]
    if not (d_v < wp.inf):
        return wp.float64(wp.inf)
    ew_c = face_lengths[partner]
    ew_w1 = face_lengths[z]
    inter = face_lengths[target]
    tol = (inter + d_v + d_partner) * UNFOLDING_TOLERANCE
    if (
        s_v != s_partner
        or inter + d_v < d_partner + tol
        or inter + d_partner < d_v + tol
        or d_v + d_partner < inter + tol
    ):
        return d_v + ew_c
    # Drop an unfolded offer lying clearly above ``d_target``, judged in ``float32``: such an offer
    # neither lowers the target (that takes an offer below it) nor labels it (an offer equal to
    # it), so it needs no ``float64`` value. ``float32`` is rounded once per input and the
    # composition loses at most a few hundred ulps where the half-angle's sine is ill-conditioned,
    # far inside the margin; a non-finite ``float32`` value proves nothing (a cosine rounded past 1
    # there may be valid in ``float64``).
    filtered = unfolded_distance(
        wp.float32(ew_c),
        wp.float32(ew_w1),
        wp.float32(inter),
        wp.float32(face_cosines[z]),
        wp.float32(face_cosines[partner]),
        wp.float32(d_partner),
        wp.float32(d_v),
    )
    if wp.isfinite(filtered):
        margin = UNFOLDING_FILTER_MARGIN * (d_target + ew_c + ew_w1 + inter)
        if wp.float64(filtered) > d_target + margin:
            return wp.float64(wp.inf)
    return vcg_unfolded_distance(
        face_angles[z], face_angles[partner], ew_c, ew_w1, inter, d_partner, d_v
    )


@wp.func
def ordered_pop_block(
    block: wp.int32,
    lane: wp.int32,
    blocks: wp.int32,
    parity: wp.int32,
    round_index: wp.int32,
    lengths: wp.array[wp.vec3d],
    cosines: wp.array[wp.vec3d],
    angles: wp.array[wp.vec3d],
    corner_records: wp.array[wp.vec4i],
    corner_offsets: wp.array[wp.int32],
    neighbors: wp.array[wp.int32],
    neighbor_offsets: wp.array[wp.int32],
    window_scale: wp.array[wp.float64],
    labels: wp.array[wp.float64],
    source_of: wp.array[wp.int32],
    popped: wp.array[wp.float64],
    pop_count: wp.array[wp.int32],
    front: wp.array[wp.int32],
    out_relaxed: wp.array[wp.float64],
    out_next_source_of: wp.array[wp.int32],
    out_popped_step: wp.array[wp.int32],
    out_listed: wp.array[wp.int32],
    out_touched: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    out_window: wp.array[wp.float64],
    out_scratch_targets: wp.array[wp.int32],
    out_scratch_offers: wp.array[wp.float64],
) -> None:
    # One step's selection and pops over ``front[parity]``, block ``block``'s share
    # (``ordered_pop_pass``). Selection reads only what the settle pass writes, so every block sees
    # the step's starting state.
    #
    # An ordinary pop owns its 1-ring for the step, so it reads and writes ``out_relaxed`` and
    # ``out_next_source_of`` there in place. Its offers are spread over the lanes, each computed
    # from the partner's distance as it stood at the chunk's start; the serial pop reads a partner
    # an earlier offer of the same pop lowered, so each lane then takes the smallest of the
    # chunk's earlier offers to its partner (through the block's scratch row) and recomputes,
    # until no lane's partner moves (two or three passes: a pop's offers chain at most a few
    # deep). One lane walks the offers one at a time and needs no second pass. A cycling pop
    # reads the starting ``labels`` and lowers by ``atomic_min``, its labels left to
    # ``ordered_relabel_pass``.
    lanes = wp.block_dim()
    n_vertices = labels.shape[0]
    stamp = 2 * round_index + parity
    window_bound = out_window[parity] + window_scale[0]
    if block == 0 and lane == 0:
        out_counts[ORDERED_TOUCHED + 1 - parity] = 0
    row = block * lanes
    for item in range(block, out_counts[ORDERED_FRONT + parity], blocks):
        v = front[parity * n_vertices + item]
        if lane == 0:
            list_touched(v, stamp, parity, out_listed, out_touched, out_counts)
        selected, lowest = ordered_pop_selected(
            v, lane, window_bound, neighbors, neighbor_offsets, labels, popped, pop_count
        )
        if lowest and lane == 0 and labels[v] < out_window[1 - parity]:
            wp.atomic_min(out_window, 1 - parity, labels[v])
        if not selected:
            continue
        if lane == 0:
            out_popped_step[v] = stamp
        d_v = labels[v]
        s_v = ordered_source(source_of, v)
        cycling = pop_count[v] >= UNFOLDING_RELAX_POPS
        n_offers = 2 * (corner_offsets[v + 1] - corner_offsets[v])
        for base in range(0, n_offers, lanes):
            j = base + lane
            active = j < n_offers
            f = wp.int32(0)
            z = wp.int32(0)
            target = wp.int32(1)
            pw = wp.int32(-1)
            pw1 = wp.int32(0)
            if active:
                f, z, target, pw, pw1 = ordered_offer_corners(v, j, corner_records, corner_offsets)
            offer = wp.float64(wp.inf)
            if cycling:
                if active:
                    offer = ordered_offer(
                        f,
                        z,
                        target,
                        lengths,
                        cosines,
                        angles,
                        d_v,
                        s_v,
                        labels[pw1],
                        ordered_source(source_of, pw1),
                        labels[pw],
                    )
                    if offer < labels[pw]:
                        wp.atomic_min(out_relaxed, pw, offer)
                        list_touched(pw, stamp, parity, out_listed, out_touched, out_counts)
                continue
            d_start = wp.float64(wp.inf)
            s_start = wp.int32(0)
            d_target = wp.float64(wp.inf)
            if active:
                d_start = out_relaxed[pw1]
                s_start = ordered_source(out_next_source_of, pw1)
                d_target = out_relaxed[pw]
            d_partner = d_start
            s_partner = s_start
            while True:
                if active:
                    offer = ordered_offer(
                        f,
                        z,
                        target,
                        lengths,
                        cosines,
                        angles,
                        d_v,
                        s_v,
                        d_partner,
                        s_partner,
                        d_target,
                    )
                if lanes == 1:
                    break
                out_scratch_targets[row + lane] = pw
                out_scratch_offers[row + lane] = offer
                block_barrier()
                d_seen = d_start
                s_seen = s_start
                for i in range(lane):
                    if out_scratch_targets[row + i] == pw1 and out_scratch_offers[row + i] < d_seen:
                        d_seen = out_scratch_offers[row + i]
                        s_seen = s_v
                moved = wp.int32(0)
                if active and (d_seen != d_partner or s_seen != s_partner):
                    moved = 1
                if block_max(moved) == 0:
                    break
                d_partner = d_seen
                s_partner = s_seen
            if active and offer < d_target:
                wp.atomic_min(out_relaxed, pw, offer)
                if out_next_source_of.shape[0] != 0:
                    out_next_source_of[pw] = s_v
                list_touched(pw, stamp, parity, out_listed, out_touched, out_counts)
            if lanes > 1:
                block_barrier()


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def ordered_pop_pass(
    parity: wp.int32,
    step: wp.int32,
    lengths: wp.array[wp.vec3d],
    cosines: wp.array[wp.vec3d],
    angles: wp.array[wp.vec3d],
    corner_records: wp.array[wp.vec4i],
    corner_offsets: wp.array[wp.int32],
    neighbors: wp.array[wp.int32],
    neighbor_offsets: wp.array[wp.int32],
    window_scale: wp.array[wp.float64],
    labels: wp.array[wp.float64],
    source_of: wp.array[wp.int32],
    popped: wp.array[wp.float64],
    pop_count: wp.array[wp.int32],
    front: wp.array[wp.int32],
    state: wp.array[wp.int32],
    blocks: wp.int32,
    out_relaxed: wp.array[wp.float64],
    out_next_source_of: wp.array[wp.int32],
    out_popped_step: wp.array[wp.int32],
    out_listed: wp.array[wp.int32],
    out_touched: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    out_window: wp.array[wp.float64],
    out_scratch_targets: wp.array[wp.int32],
    out_scratch_offers: wp.array[wp.float64],
) -> None:
    # One step's selection and pops, a block per listed vertex: ``ordered_pop_block``. The round
    # is ``LOOP_ROUND + step``, ``step`` its place in a replayed body of several (``heat.py``,
    # ``_ORDERED_FRONT_STEPS_PER_BODY``); the relabel and settle passes read it the same way.
    block, lane = wp.tid()
    ordered_pop_block(
        block,
        lane,
        blocks,
        parity,
        state[LOOP_ROUND] + step,
        lengths,
        cosines,
        angles,
        corner_records,
        corner_offsets,
        neighbors,
        neighbor_offsets,
        window_scale,
        labels,
        source_of,
        popped,
        pop_count,
        front,
        out_relaxed,
        out_next_source_of,
        out_popped_step,
        out_listed,
        out_touched,
        out_counts,
        out_window,
        out_scratch_targets,
        out_scratch_offers,
    )


@wp.func
def ordered_relabel_block(
    block: wp.int32,
    lane: wp.int32,
    blocks: wp.int32,
    parity: wp.int32,
    round_index: wp.int32,
    lengths: wp.array[wp.vec3d],
    cosines: wp.array[wp.vec3d],
    angles: wp.array[wp.vec3d],
    corner_records: wp.array[wp.vec4i],
    corner_offsets: wp.array[wp.int32],
    labels: wp.array[wp.float64],
    source_of: wp.array[wp.int32],
    pop_count: wp.array[wp.int32],
    popped_step: wp.array[wp.int32],
    front: wp.array[wp.int32],
    relaxed: wp.array[wp.float64],
    counts: wp.array[wp.int32],
    out_bids: wp.array[wp.int32],
) -> None:
    # With several sources, after ``ordered_pop_pass``: each cycling pop recomputes its offers from
    # the same starting state and bids its label where one set its target's new distance (the
    # smallest bid wins a tie). Block ``block``'s share (``ordered_relabel_pass``).
    n_vertices = labels.shape[0]
    stamp = 2 * round_index + parity
    for item in range(block, counts[ORDERED_FRONT + parity], blocks):
        v = front[parity * n_vertices + item]
        if popped_step[v] != stamp or pop_count[v] < UNFOLDING_RELAX_POPS:
            continue
        d_v = labels[v]
        s_v = ordered_source(source_of, v)
        n_offers = 2 * (corner_offsets[v + 1] - corner_offsets[v])
        for j in range(lane, n_offers, wp.block_dim()):
            f, z, target, pw, pw1 = ordered_offer_corners(v, j, corner_records, corner_offsets)
            offer = ordered_offer(
                f,
                z,
                target,
                lengths,
                cosines,
                angles,
                d_v,
                s_v,
                labels[pw1],
                ordered_source(source_of, pw1),
                labels[pw],
            )
            if offer < labels[pw] and offer == relaxed[pw]:
                wp.atomic_min(out_bids, pw, s_v)


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def ordered_relabel_pass(
    parity: wp.int32,
    step: wp.int32,
    lengths: wp.array[wp.vec3d],
    cosines: wp.array[wp.vec3d],
    angles: wp.array[wp.vec3d],
    corner_records: wp.array[wp.vec4i],
    corner_offsets: wp.array[wp.int32],
    labels: wp.array[wp.float64],
    source_of: wp.array[wp.int32],
    pop_count: wp.array[wp.int32],
    popped_step: wp.array[wp.int32],
    front: wp.array[wp.int32],
    relaxed: wp.array[wp.float64],
    counts: wp.array[wp.int32],
    state: wp.array[wp.int32],
    blocks: wp.int32,
    out_bids: wp.array[wp.int32],
) -> None:
    # The cycling pops' labels: ``ordered_relabel_block``.
    block, lane = wp.tid()
    ordered_relabel_block(
        block,
        lane,
        blocks,
        parity,
        state[LOOP_ROUND] + step,
        lengths,
        cosines,
        angles,
        corner_records,
        corner_offsets,
        labels,
        source_of,
        pop_count,
        popped_step,
        front,
        relaxed,
        counts,
        out_bids,
    )


@wp.func
def ordered_settle_block(
    block: wp.int32,
    lane: wp.int32,
    blocks: wp.int32,
    parity: wp.int32,
    round_index: wp.int32,
    touched: wp.array[wp.int32],
    relaxed: wp.array[wp.float64],
    next_source_of: wp.array[wp.int32],
    popped_step: wp.array[wp.int32],
    out_labels: wp.array[wp.float64],
    out_source_of: wp.array[wp.int32],
    out_bids: wp.array[wp.int32],
    out_popped: wp.array[wp.float64],
    out_pop_count: wp.array[wp.int32],
    out_front: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    out_window: wp.array[wp.float64],
    out_state: wp.array[wp.int32],
) -> None:
    # After a step's pops, over ``touched[parity]``: a vertex that popped records the distance it
    # popped at, every vertex takes its lowered distance and label, and one still pending (lowered
    # since it last popped) is listed in ``front[1 - parity]``; the smallest such distance of an
    # ordinary vertex, folded over the block first, sets the next step's window. Block
    # ``block``'s share (``ordered_settle_pass``).
    lanes = wp.block_dim()
    n_vertices = out_labels.shape[0]
    stamp = 2 * round_index + parity
    if block == 0 and lane == 0:
        out_counts[ORDERED_FRONT + parity] = 0
        out_window[parity] = wp.float64(wp.inf)
    for item in range(block * lanes + lane, out_counts[ORDERED_TOUCHED + parity], blocks * lanes):
        v = touched[parity * n_vertices + item]
        if popped_step[v] == stamp:
            out_popped[v] = out_labels[v]
            out_pop_count[v] = out_pop_count[v] + 1
        out_labels[v] = relaxed[v]
        if out_source_of.shape[0] != 0:
            out_source_of[v] = next_source_of[v]
            if out_bids[v] != ORDERED_NO_BID:
                out_source_of[v] = out_bids[v]
                out_bids[v] = ORDERED_NO_BID
        if out_labels[v] < out_popped[v]:
            slot = append_slot(out_counts, ORDERED_FRONT + 1 - parity)
            out_front[(1 - parity) * n_vertices + slot] = v
            out_state[LOOP_PROGRESS] = 1


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def ordered_settle_pass(
    parity: wp.int32,
    step: wp.int32,
    touched: wp.array[wp.int32],
    relaxed: wp.array[wp.float64],
    next_source_of: wp.array[wp.int32],
    popped_step: wp.array[wp.int32],
    state: wp.array[wp.int32],
    blocks: wp.int32,
    out_labels: wp.array[wp.float64],
    out_source_of: wp.array[wp.int32],
    out_bids: wp.array[wp.int32],
    out_popped: wp.array[wp.float64],
    out_pop_count: wp.array[wp.int32],
    out_front: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    out_window: wp.array[wp.float64],
    out_state: wp.array[wp.int32],
) -> None:
    # A step's settle: ``ordered_settle_block``.
    block, lane = wp.tid()
    ordered_settle_block(
        block,
        lane,
        blocks,
        parity,
        state[LOOP_ROUND] + step,
        touched,
        relaxed,
        next_source_of,
        popped_step,
        out_labels,
        out_source_of,
        out_bids,
        out_popped,
        out_pop_count,
        out_front,
        out_counts,
        out_window,
        out_state,
    )


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def ordered_front_serial(
    lengths: wp.array[wp.vec3d],
    cosines: wp.array[wp.vec3d],
    angles: wp.array[wp.vec3d],
    corner_records: wp.array[wp.vec4i],
    corner_offsets: wp.array[wp.int32],
    neighbors: wp.array[wp.int32],
    neighbor_offsets: wp.array[wp.int32],
    window_scale: wp.array[wp.float64],
    max_rounds: wp.int32,
    labels: wp.array[wp.float64],
    source_of: wp.array[wp.int32],
    relaxed: wp.array[wp.float64],
    next_source_of: wp.array[wp.int32],
    bids: wp.array[wp.int32],
    popped: wp.array[wp.float64],
    pop_count: wp.array[wp.int32],
    popped_step: wp.array[wp.int32],
    listed: wp.array[wp.int32],
    front: wp.array[wp.int32],
    touched: wp.array[wp.int32],
    counts: wp.array[wp.int32],
    window: wp.array[wp.float64],
    scratch_targets: wp.array[wp.int32],
    scratch_offers: wp.array[wp.float64],
    state: wp.array[wp.int32],
) -> None:
    # One block of one lane, the CPU device's step loop: each step's ``ordered_pop_pass``, its
    # ``ordered_relabel_pass`` when labels are kept and ``ordered_settle_pass``, two steps a
    # round, then ``loop_advance``, as one lane running each launch in launch order, so every
    # buffer comes out as the launched loop leaves it.
    _block, lane = wp.tid()
    while state[LOOP_CONDITION] != 0:
        for parity in range(2):
            ordered_pop_block(
                0,
                lane,
                1,
                parity,
                state[LOOP_ROUND],
                lengths,
                cosines,
                angles,
                corner_records,
                corner_offsets,
                neighbors,
                neighbor_offsets,
                window_scale,
                labels,
                source_of,
                popped,
                pop_count,
                front,
                relaxed,
                next_source_of,
                popped_step,
                listed,
                touched,
                counts,
                window,
                scratch_targets,
                scratch_offers,
            )
            if source_of.shape[0] != 0:
                ordered_relabel_block(
                    0,
                    lane,
                    1,
                    parity,
                    state[LOOP_ROUND],
                    lengths,
                    cosines,
                    angles,
                    corner_records,
                    corner_offsets,
                    labels,
                    source_of,
                    pop_count,
                    popped_step,
                    front,
                    relaxed,
                    counts,
                    bids,
                )
            ordered_settle_block(
                0,
                lane,
                1,
                parity,
                state[LOOP_ROUND],
                touched,
                relaxed,
                next_source_of,
                popped_step,
                labels,
                source_of,
                bids,
                popped,
                pop_count,
                front,
                counts,
                window,
                state,
            )
        advance_round_loop(max_rounds, state)


# --------------------------------------------------------------------------------------
# Signed heat method: signed distance to oriented curves (Feng & Crane 2024)
# --------------------------------------------------------------------------------------


@wp.kernel
def source_and_global_sums(
    phi: wp.array[wp.float64],
    sources: wp.array[wp.int32],
    stride: wp.int32,
    out_sums: wp.array[wp.float64],
) -> None:
    # ``(sum of phi over the sources, sum of phi over every vertex)`` as one row per block of
    # ``out_sums``, which the last block adds in a fixed order (``store_sum_and_count``), for
    # ``shift_and_orient``: both means the heat method's normalization needs, in one launch. The
    # ``reduce`` block fold over whichever of the two ranges the launch covers; a block past the end
    # of the other contributes zero to it, so a launch sized to the sources alone gives a correct
    # first sum -- all ``shift_and_orient`` reads when it does not orient. ``sources`` may repeat a
    # vertex, which is then counted as often as it appears, as a gathered mean counts it.
    i, t = wp.tid()
    base, remaining = block_chunk_1d(phi.shape[0], i)
    source_base, source_remaining = block_chunk_1d(sources.shape[0], i)
    at_sources = wp.float64(0.0)
    everywhere = wp.float64(0.0)
    for k in range(t, source_remaining, wp.block_dim()):
        at_sources += phi[sources[source_base + k]]
    for k in range(t, remaining, wp.block_dim()):
        everywhere += phi[base + k]
    store_sum_and_count(i, t, at_sources, everywhere, out_sums, stride)


@wp.kernel
def shift_and_orient(
    sums: wp.array[wp.float64], n_sources: wp.int32, orient: wp.int32, phi: wp.array[wp.float64]
) -> None:
    # Shift ``phi`` so its mean over the sources is zero and, with ``orient`` set, orient it
    # positive -- the ``igl::heat_geodesics_solve`` convention, which makes a single source's
    # distance exactly zero -- from ``source_and_global_sums``' two sums, read on the device so the
    # host never waits for them. The shifted field's mean is the global mean less the offset, so
    # its sign needs no second pass. ``phi`` is updated in place. The signed method shifts its
    # field onto its curve the same way and must not orient it: its sign is the answer.
    v = wp.int32(wp.tid())
    offset = sums[0] / wp.float64(n_sources)
    shifted = phi[v] - offset
    if orient != 0 and sums[1] / wp.float64(phi.shape[0]) - offset < wp.float64(0.0):
        shifted = offset - phi[v]
    phi[v] = shifted


@wp.func
def curve_segment_end(
    curve_vertices: wp.array[wp.int32],
    curve_offsets: wp.array[wp.int32],
    single_curve: wp.int32,
    closed: wp.int32,
    k: wp.int32,
) -> wp.int32:
    # The entry of the packed ``curve_vertices`` where the segment starting at entry ``k`` ends:
    # the next entry of its curve, or -- the last entry of a ``closed`` curve of two or more --
    # the curve's first; ``-1`` when ``k`` starts no segment. The curve is ``curve_offsets``' CSR
    # row holding ``k`` (the whole buffer with ``single_curve`` set, when ``curve_offsets`` may be
    # ``None``); an entry in no row starts nothing. Shared by both signed heat discretizations'
    # source kernels and the edge one's shift onto the curve, so all three walk one segment list.
    begin = wp.int32(0)
    end = curve_vertices.shape[0]
    if single_curve == 0:
        curve = offset_owner(curve_offsets, k)
        if curve < 0 or curve >= curve_offsets.shape[0] - 1:
            return wp.int32(-1)
        begin = curve_offsets[curve]
        # Clamped to the buffer, as slicing it by a row past its end would be.
        end = wp.min(curve_offsets[curve + 1], end)
    if k + 1 < end:
        return k + 1
    if closed != 0 and end - begin >= 2:
        return begin
    return wp.int32(-1)


@wp.kernel
def splat_curve_normals(
    vertices: wp.array[wp.vec3],
    curve_vertices: wp.array[wp.int32],
    curve_offsets: wp.array[wp.int32],
    single_curve: wp.int32,
    closed: wp.int32,
    normals: wp.array[wp.vec3],
    basis_x: wp.array[wp.vec3],
    basis_y: wp.array[wp.vec3],
    out_field: wp.array[wp.vec2d],
    out_fixed: wp.array[wp.bool],
    out_invalid: wp.array[wp.int32],
) -> None:
    # The signed heat method's source term: each curve segment contributes its own *normal* -- the
    # tangent direction perpendicular to it -- to the two vertices it connects, weighted by half the
    # segment's length. Diffusing normals rather than an indicator is what makes the result signed:
    # the field arrives at a point already knowing which side of the curve it is on.
    #
    # One thread per entry ``k`` of the packed ``curve_vertices``, owning the segment that starts
    # there: to the next entry of its curve, or -- the last entry of a ``closed`` curve of two or
    # more -- back to the curve's first. The curve is ``curve_offsets``' CSR row holding ``k`` (the
    # whole buffer with ``single_curve`` set, when ``curve_offsets`` may be ``None``); an entry in
    # no row starts nothing. So the segment list is never built, and the offsets are never read
    # back to build it; on the CPU device the threads run in the order that list had.
    #
    # Every entry is range-checked by its own thread before anything else (raising
    # ``out_invalid[0]``), and a segment's far end again before it is read, so an out-of-range
    # curve vertex reads and writes nothing.
    #
    # A non-empty ``out_fixed`` (pre-zeroed) also gets each curve vertex marked, the pinned set of
    # the ``"zero_set"`` Poisson solve (``array.indices_to_mask``' membership mask), from the
    # thread that range-checked it.
    k = wp.int32(wp.tid())
    n_vertices = out_field.shape[0]
    if flag_out_of_range(curve_vertices[k], n_vertices, out_invalid):
        return
    if out_fixed.shape[0] > 0:
        out_fixed[curve_vertices[k]] = True
    far = curve_segment_end(curve_vertices, curve_offsets, single_curve, closed, k)
    if far < 0:
        return
    a = curve_vertices[k]
    b = curve_vertices[far]
    if flag_out_of_range(b, n_vertices, out_invalid):
        return
    edge = vertices[b] - vertices[a]
    length = wp.length(edge)
    if length <= TOLERANCE_ZERO_CONSTANT:
        return
    direction = edge / length
    weight = wp.float64(0.5 * length)

    for k in range(2):
        v = a
        if k == 1:
            v = b
        normal = normals[v]
        # The segment direction as this vertex sees it, then rotated a quarter turn in the tangent
        # plane. ``cross(normal, direction)`` is the left normal, which is the orientation
        # geometry-central signs with: the region a counter-clockwise curve encloses comes out
        # positive.
        tangential, tangential_length = unit_tangent(direction, normal, TOLERANCE_ZERO_CONSTANT)
        if tangential_length <= TOLERANCE_ZERO_CONSTANT:
            continue
        curve_normal = wp.cross(normal, tangential)
        wp.atomic_add(
            out_field, v, weight * to_vec2d(world_to_tangent(curve_normal, basis_x[v], basis_y[v]))
        )


@wp.kernel
def vertex_field_divergence(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    normals: wp.array[wp.vec3],
    field: wp.array[wp.vec2d],
    basis_x: wp.array[wp.vec3],
    basis_y: wp.array[wp.vec3],
    cot_entries: wp.array2d[wp.float32],
    out_div: wp.array[wp.float64],
    out_corner_div: wp.array2d[wp.float64],
) -> None:
    # The signed heat method's stage 3. Average the three corners' tangent vectors into one
    # per-face vector, in world space, and integrate it by the same thread so it stays in a
    # register. Each corner's 2D components mean nothing outside its own frame, so they have to be
    # expanded to 3D *before* averaging.
    #
    # ``field`` is the raw diffused field; each corner is normalized here (``stable_normalize``,
    # without underflow, zero only where the field is exactly zero), which is what makes the
    # *absolute* ``TOLERANCE_ZERO_CONSTANT`` correct below, where a raw diffused field carries the
    # mesh's scale and no absolute floor applies to it: the sum of three unit vectors carries no
    # coordinate scale, so the test only asks whether the three corners cancelled. Normalizing per
    # corner rather than in a pass of its own costs three normalizations a face instead of one a
    # vertex, against a map launch and an ``(n_vertices,)`` buffer.
    #
    # Accumulates the **negated** divergence, the Poisson right-hand side for the ``-L`` operator,
    # by integrating ``-X``: as in ``unit_gradient_divergence`` the divergence is linear in the
    # field and a sign flip is exact, so this is the negated sum without a pass to negate it.
    f = wp.int32(wp.tid())
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(3):
        v = faces[f * 3 + k]
        total += tangent_to_world(to_vec2(stable_normalize(field[v])), basis_x[v], basis_y[v])
    tangential, _length = unit_tangent(total, normals[f], TOLERANCE_ZERO_CONSTANT)
    x = -to_vec3d(tangential)
    accumulate_face_divergence(vertices, faces, cot_entries, f, x, out_div, out_corner_div)


@wp.kernel
def gather_free_solution(
    fixed_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    solution: wp.array2d[wp.float64],
    out_field: wp.array[wp.float64],
) -> None:
    # Expand the reduced solution back over every vertex; the pinned ones keep the value they were
    # pinned to, which for a zero level set is zero.
    i = wp.int32(wp.tid())
    if fixed_mask[i]:
        out_field[i] = wp.float64(0.0)
        return
    out_field[i] = solution[0, free_map[i]]


# --------------------------------------------------------------------------------------
# Signed heat method on edges: the Crouzeix-Raviart discretization of geometry-central
# --------------------------------------------------------------------------------------
#
# The same three stages as above, with the diffused field one complex number per unique edge
# instead of one per vertex. Edge ``e``'s value is measured in its own frame: the real axis along
# ``edges[e, 0] -> edges[e, 1]``, the imaginary axis that direction turned a quarter in a face
# holding the edge (by the face's winding). A frame is a gauge, so the direction chosen for each
# edge cancels: a source, a system entry and a sampled vector all change sign with it.
#
# The system is ``M + t L`` over the edges, ``M`` a third of the areas of the faces holding an
# edge and ``L`` the Crouzeix-Raviart connection Laplacian: each face corner couples the two edges
# meeting there with weight ``2 cot`` of the corner (the half-cotangent weight of the edge opposite,
# four times over) and the rotation between their frames, ``(-cos, sin)`` of the corner angle. It
# is Hermitian, and stored as the real ``2 x 2`` blocks ``[[a, -b], [b, a]]`` of each complex
# ``a + ib``, which is symmetric positive definite.


@wp.func
def crouzeix_raviart_slot(
    face_edges: wp.array2d[wp.int32], slot: wp.int32
) -> tuple[wp.int32, wp.int32, wp.int32, wp.int32, wp.int32]:
    # The term ``slot`` of the edge system: twelve per face, four per corner ``c`` -- whose two
    # edges ``i`` (from corner ``c + 1`` to ``c + 2``) and ``j`` (from ``c + 2`` to ``c``) meet at
    # corner ``c + 2`` -- as ``(face, corner, part, i, j)``; ``part`` 0 to 3 is the entry
    # ``(i, i)``, ``(j, j)``, ``(i, j)`` or ``(j, i)``. Shared by the key pass and the row pass, so
    # the pattern and the values index one term table.
    f = slot // 12
    local = slot - 12 * f
    corner = local // 4
    part = local - 4 * corner
    i = face_edges[f, (corner + 1) % 3]
    j = face_edges[f, (corner + 2) % 3]
    return f, corner, part, i, j


@wp.func
def crouzeix_raviart_entry(part: wp.int32, i: wp.int32, j: wp.int32) -> tuple[wp.int32, wp.int32]:
    # The ``(row, column)`` a term of ``crouzeix_raviart_slot`` lands on.
    row = wp.where(part == 1 or part == 3, j, i)
    col = wp.where(part == 1 or part == 2, j, i)
    return row, col


@wp.func
def crouzeix_raviart_term(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    edges: wp.array2d[wp.int32],
    f: wp.int32,
    corner: wp.int32,
    part: wp.int32,
    i: wp.int32,
    j: wp.int32,
) -> tuple[wp.float64, wp.vec2d]:
    # One term of the edge system as ``(mass, stiffness)``: the mass a diagonal term adds (a sixth
    # of the face's area: each edge of a face is a diagonal term at two of its corners, so the face
    # gives it a third) and the stiffness as a complex number ``(re, im)``. Formed in ``float64``
    # from the positions; a face of exactly zero area gives nothing.
    h = 3 * f + corner
    tail, tip = halfedge_endpoints(faces, h)
    apex = faces[halfedge_prev(h)]
    p_apex = to_vec3d(vertices[apex])
    to_tail = to_vec3d(vertices[tail]) - p_apex
    to_tip = to_vec3d(vertices[tip]) - p_apex
    double_area = wp.length(wp.cross(to_tail, to_tip))
    if double_area == wp.float64(0.0):
        return wp.float64(0.0), wp.vec2d(0.0, 0.0)
    cosine = wp.dot(to_tail, to_tip)
    weight = wp.float64(2.0) * cosine / double_area
    if part < 2:
        return double_area / wp.float64(12.0), wp.vec2d(weight, wp.float64(0.0))
    # Edge ``i`` runs tip -> apex in this face and edge ``j`` apex -> tail; ``sign`` is whether the
    # two frames' directions agree with those runs alike.
    sign = wp.where(edges[i, 0] == tip, wp.float64(1.0), wp.float64(-1.0))
    if edges[j, 0] != apex:
        sign = -sign
    lengths = wp.length(to_tail) * wp.length(to_tip)
    rotation = wp.vec2d(-cosine / lengths, double_area / lengths)
    if part == 3:
        rotation = wp.vec2d(rotation[0], -rotation[1])
    return wp.float64(0.0), -weight * sign * rotation


@wp.kernel
def crouzeix_raviart_keys(
    face_edges: wp.array2d[wp.int32],
    n_edges: wp.int32,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # The edge system's sparsity, as one ``csr_key`` per term of ``crouzeix_raviart_slot`` with the
    # term's slot as its payload: one thread per face, twelve terms.
    f = wp.int32(wp.tid())
    for local in range(12):
        slot = 12 * f + local
        _face, _corner, part, i, j = crouzeix_raviart_slot(face_edges, slot)
        row, col = crouzeix_raviart_entry(part, i, j)
        out_keys[slot] = csr_key(row, col, n_edges, n_edges)
        out_order[slot] = slot


@wp.kernel
def crouzeix_raviart_system_rows(
    offsets: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    order: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_edges: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    scale: wp.float64,
    edge_sum_and_count: wp.array[wp.float64],
    from_edges: wp.int32,
    out_values: wp.array[wp.mat22d],
    out_midpoints: wp.array[wp.vec3],
) -> None:
    # Edge ``e``'s row of ``M + t L``, each entry the sum of its terms in the sorted order
    # ``array.csr_from_keys`` left them (the producer's slot order), so it repeats bit for bit.
    # ``t`` is ``shift_factor``'s: ``scale`` itself, or with ``from_edges`` set ``scale`` times the
    # squared mean unique-edge length, formed on the device. Also the edge's midpoint, the position
    # the system's factorization orders its rows by.
    e = wp.int32(wp.tid())
    factor = shift_factor(scale, edge_sum_and_count, from_edges)
    for p in range(offsets[e], offsets[e + 1]):
        mass = wp.float64(0.0)
        stiffness = wp.vec2d(0.0, 0.0)
        for q in range(starts[p], starts[p + 1]):
            f, corner, part, i, j = crouzeix_raviart_slot(face_edges, order[q])
            term_mass, term = crouzeix_raviart_term(vertices, faces, edges, f, corner, part, i, j)
            mass += term_mass
            stiffness += term
        real = mass + factor * stiffness[0]
        imaginary = factor * stiffness[1]
        out_values[p] = wp.mat22d(real, -imaginary, imaginary, real)
    out_midpoints[e] = wp.float32(0.5) * (vertices[edges[e, 0]] + vertices[edges[e, 1]])


@wp.kernel
def splat_curve_edges(
    vertices: wp.array[wp.vec3],
    curve_vertices: wp.array[wp.int32],
    curve_offsets: wp.array[wp.int32],
    single_curve: wp.int32,
    closed: wp.int32,
    edges: wp.array2d[wp.int32],
    sums: GroupSumPass,
    out_source: wp.array[wp.vec2d],
    out_fixed: wp.array[wp.bool],
    out_lengths: wp.array[wp.float64],
    out_invalid: wp.array[wp.int32],
) -> None:
    # The edge discretization's source term: a segment lying on a mesh edge adds its length along
    # the imaginary axis of that edge's frame -- the edge's normal, ``+i`` where the segment runs
    # along the frame's direction -- and a segment on no edge adds nothing. One thread per entry
    # of the packed ``curve_vertices`` (``curve_segment_end``), range-checked first as in
    # ``splat_curve_normals``, which also marks the zero set into a non-empty ``out_fixed``. A
    # non-empty ``out_lengths`` (pre-zeroed) gets each source segment's length at its first entry,
    # the weights of the shift onto the curve (``curve_midpoint_sums``). The terms go through
    # ``scatter.scatter_add_vector``, so an edge two segments share sums in a fixed order under
    # ``ordito.config``'s deterministic mode.
    k = wp.int32(wp.tid())
    n_vertices = vertices.shape[0]
    if flag_out_of_range(curve_vertices[k], n_vertices, out_invalid):
        return
    if out_fixed.shape[0] > 0:
        out_fixed[curve_vertices[k]] = True
    far = curve_segment_end(curve_vertices, curve_offsets, single_curve, closed, k)
    if far < 0:
        return
    a = curve_vertices[k]
    b = curve_vertices[far]
    if flag_out_of_range(b, n_vertices, out_invalid) or a == b:
        return
    e = unique_edge_row(edges, edges.shape[0], a, b, wp.uint64(n_vertices))
    if e < 0:
        return
    length = wp.length(to_vec3d(vertices[b]) - to_vec3d(vertices[a]))
    if out_lengths.shape[0] > 0:
        out_lengths[k] = length
    along = wp.where(edges[e, 0] == a, length, -length)
    scatter_add_vector(out_source, sums, e, wp.vec2d(wp.float64(0.0), along), ARRIVAL_POOL_UNIFORM)


# The magnitude below which a diffused edge value is taken to have run into ``float64`` underflow
# (``edge_field_divergence``'s flag). At geometry-central's ``t = (h / 2) ** 2`` the heat falls
# about 0.7 decades an edge hop, so on a fine mesh it leaves the representable range before it
# has crossed the surface, and every value past that front is zero or unconverged noise (unit
# icosphere of 327 680 faces: 0.88 rad of error, potpourri3d's own solve 1.29). The front always
# passes through this band on its way down -- the broken field held 391 edges in it -- while every
# field that held its accuracy kept its smallest value above 1e-137, so the bar sits far from
# both. Exact zeros are not flagged: a component the curve never touches is zero by right.
EDGE_FIELD_UNDERFLOW = wp.float64(1e-280)


@wp.kernel
def edge_field_divergence(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_edges: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    field: wp.array[wp.vec2d],
    cot_entries: wp.array2d[wp.float32],
    out_div: wp.array[wp.float64],
    out_corner_div: wp.array2d[wp.float64],
    out_underflow: wp.array[wp.int32],
) -> None:
    # The edge discretization's stage 3, the counterpart of ``vertex_field_divergence``: face
    # ``f``'s vector is the sum of its three edges' values expanded from their frames into world
    # space (the face's own quarter turn for the imaginary axis), normalized (zero only where it is
    # exactly zero), and integrated by the same thread. Accumulates the negated divergence by
    # integrating ``-X``, as ``vertex_field_divergence`` does. Sets ``out_underflow[0]`` to 1 when
    # an edge it reads holds a non-zero value below ``EDGE_FIELD_UNDERFLOW`` (every writer stores
    # the same word, so no atomic).
    f = wp.int32(wp.tid())
    v0, v1, v2 = face_vertices_vec3d(vertices, faces, f)
    normal = stable_normalize(wp.cross(v1 - v0, v2 - v0))
    total = wp.vec3d(0.0, 0.0, 0.0)
    for k in range(3):
        e = face_edges[f, k]
        tangent = stable_normalize(
            to_vec3d(vertices[edges[e, 1]]) - to_vec3d(vertices[edges[e, 0]])
        )
        value = field[e]
        size = wp.max(wp.abs(value[0]), wp.abs(value[1]))
        if size > wp.float64(0.0) and size < EDGE_FIELD_UNDERFLOW:
            out_underflow[0] = 1
        total += value[0] * tangent + value[1] * wp.cross(normal, tangent)
    x = -stable_normalize(total)
    accumulate_face_divergence(vertices, faces, cot_entries, f, x, out_div, out_corner_div)


@wp.kernel
def curve_midpoint_sums(
    phi: wp.array[wp.float64],
    curve_vertices: wp.array[wp.int32],
    curve_offsets: wp.array[wp.int32],
    single_curve: wp.int32,
    closed: wp.int32,
    lengths: wp.array[wp.float64],
    stride: wp.int32,
    out_sums: wp.array[wp.float64],
) -> None:
    # ``(integral of phi along the source segments, their total length)`` as one row per block of
    # ``out_sums`` (``store_sum_and_count``), the midpoint rule on each segment -- exact for the
    # piecewise-linear field -- weighted by the lengths ``splat_curve_edges`` stored (zero for an
    # entry that starts no source segment).
    i, t = wp.tid()
    base, remaining = block_chunk_1d(curve_vertices.shape[0], i)
    integral = wp.float64(0.0)
    total = wp.float64(0.0)
    for k in range(t, remaining, wp.block_dim()):
        entry = base + k
        length = lengths[entry]
        if length > wp.float64(0.0):
            far = curve_segment_end(curve_vertices, curve_offsets, single_curve, closed, entry)
            middle = phi[curve_vertices[entry]] + phi[curve_vertices[far]]
            integral += wp.float64(0.5) * length * middle
            total += length
    store_sum_and_count(i, t, integral, total, out_sums, stride)


@wp.kernel
def shift_by_mean(sums: wp.array[wp.float64], phi: wp.array[wp.float64]) -> None:
    # Shift ``phi`` in place by ``curve_midpoint_sums``' mean along the curve, read on the device;
    # no shift for a curve with no source segment.
    v = wp.int32(wp.tid())
    phi[v] = phi[v] - divide_if_positive(sums[0], sums[1])


# --------------------------------------------------------------------------------------
# Vector heat method: transport, scalar extension and the log map (Sharp et al. 2019)
# --------------------------------------------------------------------------------------


@wp.kernel
def seed_source_scalars(
    sources: wp.array[wp.int32],
    values: wp.array[wp.float64],
    out_indicator: wp.array[wp.float64],
    out_weighted: wp.array[wp.float64],
    out_range: wp.array[wp.float64],
    out_invalid: wp.array[wp.int32],
) -> None:
    # Scalar extension needs two right-hand sides: where the sources are, and what they carry.
    # ``out_range`` (seeded ``+inf``) also collects the source values' range for
    # ``extend_from_ratio``'s overshoot check, stored as ``(min, -max)`` so both ends are one
    # ``atomic_min`` from one ``wp.full``. An out-of-range source raises ``out_invalid[0]``.
    s = wp.int32(wp.tid())
    v = sources[s]
    if flag_out_of_range(v, out_indicator.shape[0], out_invalid):
        return
    wp.atomic_add(out_indicator, v, wp.float64(1.0))
    wp.atomic_add(out_weighted, v, values[s])
    wp.atomic_min(out_range, 0, values[s])
    wp.atomic_min(out_range, 1, -values[s])


@wp.kernel
def seed_transport_sources(
    sources: wp.array[wp.int32],
    vectors: wp.array[wp.vec2],
    out_field: wp.array[wp.vec2d],
    out_indicator: wp.array[wp.float64],
    out_magnitude: wp.array[wp.float64],
    out_invalid: wp.array[wp.int32],
) -> None:
    # ``transport_tangent_vectors``' three right-hand sides from one pass over the sources: the
    # widened vector, where the sources are, and the length each carries -- the vector heat seed and
    # ``seed_source_scalars``' pair, which a caller of both used to write in four launches. An
    # out-of-range source raises ``out_invalid[0]``.
    s = wp.int32(wp.tid())
    v = sources[s]
    if flag_out_of_range(v, out_field.shape[0], out_invalid):
        return
    vector = to_vec2d(vectors[s])
    wp.atomic_add(out_field, v, vector)
    wp.atomic_add(out_indicator, v, wp.float64(1.0))
    wp.atomic_add(out_magnitude, v, wp.length(vector))


@wp.kernel
def seed_log_map_source(
    source: wp.int32,
    out_sources: wp.array[wp.int32],
    out_field: wp.array[wp.vec2d],
    out_indicator: wp.array[wp.float64],
) -> None:
    # ``log_map``'s two right-hand sides, the source's reference direction and its heat indicator,
    # and the one-entry source list the distance's shift reads.
    out_sources[0] = source
    out_field[source] = wp.vec2d(wp.float64(1.0), wp.float64(0.0))
    out_indicator[source] = wp.float64(1.0)


@wp.func
def divide_nonzero(numerator: wp.float64, denominator: wp.float64) -> wp.float64:
    # ``extend_scalar``'s ratio of the diffused values to the diffused indicator, zero only where
    # the indicator is exactly zero -- a component no source reaches. Both fields are converged per
    # vertex (the settle rule at ``heat._HEAT_CHECK_ROUNDS``), so a small indicator is a real one;
    # and it can be *negative*, as the heat system is not an M-matrix where obtuse triangles give
    # positive off-diagonal entries, where the ratio is still the extension (geometry-central
    # divides the same way).
    #
    # Not ``array.divide_if_positive``: that one's fallback is the unchanged numerator.
    if denominator == wp.float64(0.0):
        return wp.float64(0.0)
    return numerator / denominator


@wp.kernel
def extend_from_ratio(
    diffused_indicator: wp.array[wp.float64],
    diffused_weighted: wp.array[wp.float64],
    out_extended: wp.array[wp.float64],
    out_range: wp.array[wp.float64],
) -> None:
    # ``extend_scalar``'s quotient, and how far it leaves the sources' range: with every heat
    # weight non-negative the extension is a convex combination of the source values, and an
    # overshoot past ``[min, max]`` is the sign that obtuse triangles made the system lose that.
    # The overshoot is stored negated in ``out_range[2]`` (seeded ``+inf``, one ``atomic_min``
    # like the range ``seed_source_scalars`` wrote in slots 0 and 1); a vertex no source reaches
    # (indicator exactly zero) has no value and is not measured.
    i = wp.int32(wp.tid())
    indicator = diffused_indicator[i]
    extended = divide_nonzero(diffused_weighted[i], indicator)
    out_extended[i] = extended
    if indicator != wp.float64(0.0):
        excess = wp.max(extended - (-out_range[1]), out_range[0] - extended)
        wp.atomic_min(out_range, 2, -wp.max(excess, wp.float64(0.0)))


@wp.func
def scale_to_magnitude(direction: wp.vec2d, magnitude: wp.float64) -> wp.vec2d:
    # The vector heat method splits a transported vector into a direction (from the vector
    # diffusion) and a magnitude (from a scalar extension): short-time vector diffusion smears
    # magnitudes but preserves directions well. The direction is normalized without underflow
    # (``stable_normalize``) and is zero only where the diffused field is exactly zero: it is
    # converged per vertex (the settle rule at ``heat._HEAT_CHECK_ROUNDS``), so its far field is a
    # direction however small -- ``1e-100`` of the maximum a few hundred rings out -- and a floor
    # relative to the field's maximum, as this once took, discarded exactly that.
    return magnitude * stable_normalize(direction)


@wp.func
def transported_and_resolved(
    direction: wp.vec2d,
    diffused_magnitude: wp.float64,
    diffused_indicator: wp.float64,
    resolved_fraction: wp.float64,
) -> tuple[wp.vec2, wp.bool]:
    # The whole tail of ``transport_tangent_vectors`` in one pass: extend the source magnitudes
    # (``extend_scalar``'s ``divide_nonzero`` of the two diffused scalars), rescale the diffused
    # direction to it, narrow it to the field's storage precision, and report whether this
    # vertex's direction can be told from round-off.
    #
    # Resolution is asked **locally**: the diffused vector's length against the diffused
    # *magnitudes* at the same vertex (the same heat, applied to ``|v|``). The two are equal where
    # the copies arriving from the sources agree -- a vector's length is never more than the heat
    # of its magnitude -- and the ratio falls to round-off where they cancel, the cut locus. Against
    # the field's global maximum instead, as this once asked, every far vertex read as unresolved.
    magnitude = divide_nonzero(diffused_magnitude, diffused_indicator)
    return (
        to_vec2(scale_to_magnitude(direction, magnitude)),
        stable_length(direction) > resolved_fraction * diffused_magnitude,
    )


@wp.kernel
def scatter_unit_gradient_to_vertices(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    normals: wp.array[wp.vec3],
    areas: wp.array[wp.float32],
    values: wp.array[wp.float64],
    out_vertex_field: wp.array[wp.vec3],
    out_corner_field: wp.array2d[wp.vec3],
) -> None:
    # The log map's radial direction -- the unit gradient of the distance field, pointing away from
    # the source -- formed and scattered onto vertices by the same thread. The scatter is a plain
    # area-weighted add: the weights are the same for all three corners, so no normalization is
    # needed before projecting. Added atomically, or stored per corner into a non-empty
    # ``out_corner_field`` for ``scatter.sum_sorted_corner_values`` to add in ascending corner
    # order under ``ordito.config``'s deterministic mode: at the cut locus the faces' directions
    # cancel, and the atomics' arrival order then chose the angle there.
    f = wp.int32(wp.tid())
    x = face_unit_gradient(vertices, faces, normals, areas, values, f)
    area = areas[f]
    value = to_vec3(x) * area
    add_or_store_corner_triple(out_vertex_field, out_corner_field, faces, f, value, value, value)


@wp.func
def world_to_tangent_unit(value: wp.vec3, basis_x: wp.vec3, basis_y: wp.vec3) -> wp.vec2:
    # Express a 3D vertex field in each vertex's tangent basis, normalized. Only the direction
    # survives, which is all the log map's angle needs; zero only for an exactly zero projection.
    return stable_normalize(world_to_tangent(value, basis_x, basis_y))


@wp.kernel
def log_map_from_angles(
    vertex_gradient: wp.array[wp.vec3],
    basis_x: wp.array[wp.vec3],
    basis_y: wp.array[wp.vec3],
    transported_raw: wp.array[wp.vec2d],
    distance: wp.array[wp.float64],
    out_log: wp.array[wp.vec2],
) -> None:
    # Polar coordinates of each vertex as seen from the source.
    #
    # ``transported`` is the source's reference direction parallel-transported to this vertex, and
    # ``radial`` points away from the source here. The angle between them is preserved by transport
    # along the connecting geodesic, so it *is* the angle at which that geodesic leaves the
    # source -- which with the distance gives the vertex's position in the source's tangent plane.
    #
    # Both directions are formed here from the raw fields, each read only at ``v``: the radial one
    # from the scattered distance gradient (``world_to_tangent_unit``) and the reference one from
    # the diffused field, so neither is a map and a buffer of its own. The reference is normalized
    # in ``float64`` and only then narrowed to its storage precision: narrowing first would
    # underflow the far field, whose raw values are far below ``float32``'s range.
    v = wp.int32(wp.tid())
    reference = to_vec2(stable_normalize(transported_raw[v]))
    outward = world_to_tangent_unit(vertex_gradient[v], basis_x[v], basis_y[v])
    r = wp.float32(distance[v])
    # Both are unit length or exactly zero: each was normalized before narrowing, so the test is
    # only "was it zeroed".
    if (
        wp.length(reference) <= TOLERANCE_ZERO_CONSTANT
        or wp.length(outward) <= TOLERANCE_ZERO_CONSTANT
    ):
        # On the cut locus the transported directions arriving from either side cancel and there is
        # no angle to report -- the log map genuinely has none there. Keep the radius and use angle
        # zero, so the magnitude still means what it should.
        out_log[v] = wp.vec2(r, 0.0)
        return
    angle = wp.atan2(cross2(reference, outward), wp.dot(reference, outward))
    out_log[v] = wp.vec2(r * wp.cos(angle), r * wp.sin(angle))


# The vector heat method's own log map (Sharp, Soliman and Crane 2019, section 8 and appendix A),
# ``log_map(method="potpourri3d")``: the radial direction is a second vector diffusion, of an
# outward-pointing ball at the source, rather than the distance gradient ``log_map_from_angles``
# reads, and the radius is that radial field integrated by one Poisson solve. Tangent vectors are
# complex numbers in each vertex's polar coordinates (``tangent_space.halfedge_tangent_angles``);
# a halfedge ``i -> j`` carries one from ``i``'s frame into ``j``'s by its transport angle.

HALF_PI_D = wp.float64(0.5 * math.pi)
PI_D = wp.float64(math.pi)


@wp.kernel
def seed_log_map_outward_ball(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    ring_halfedges: wp.array[wp.int32],
    tangent_angles: wp.array[wp.float64],
    transport_angles: wp.array[wp.float64],
    source: wp.int32,
    out_radial: wp.array[wp.vec2d],
    out_horizontal: wp.array[wp.vec2d],
) -> None:
    # The two right-hand sides of the vector heat log map, by one thread: the source's reference
    # direction (``out_horizontal``) and the outward ball (``out_radial``), the integrated radial
    # unit field of a small disk around the source in closed form (appendix A of the vector heat
    # method). Each face at the source, with corners ``(a, b, c)`` counter-clockwise from the
    # source ``a``, adds one term at each corner, from its angles at ``a`` and ``b`` and its
    # heights; the terms at ``b`` and ``c`` point along their edges back to the source, the one at
    # ``a`` along ``a -> b``. A degenerate face has no heights and adds nothing. One thread walks
    # the source's ring in its fixed order, so the sums repeat bit for bit with no atomics.
    out_horizontal[source] = wp.vec2d(wp.float64(1.0), wp.float64(0.0))
    pa = to_vec3d(vertices[source])
    for j in range(ring_offsets[source], ring_offsets[source + 1]):
        ab = ring_halfedges[j]
        f = ab // wp.int32(3)
        k = ab - wp.int32(3) * f
        bc = wp.int32(3) * f + (k + wp.int32(1)) % wp.int32(3)
        ca = wp.int32(3) * f + (k + wp.int32(2)) % wp.int32(3)
        b = faces[bc]
        c = faces[ca]
        pb = to_vec3d(vertices[b])
        pc = to_vec3d(vertices[c])
        twice_area = wp.length(wp.cross(pb - pa, pc - pa))
        if twice_area == wp.float64(0.0):
            continue
        theta = vector_angle(pb - pa, pc - pa)
        gamma = vector_angle(pa - pb, pc - pb)
        sine = wp.sin(theta)
        swing = theta * wp.cos(theta) - sine

        height_b = twice_area / wp.length(pc - pa)
        toward_b = wp.vec2d(-theta * sine, swing) / (wp.float64(2.0) * height_b)
        # In ``b``'s frame, along the reverse ``b -> a`` of ``ab``, read off ``ab`` alone: transport
        # along ``ab`` turns its own direction into the reverse's opposite. Exists for a boundary
        # edge too, whose reverse is no face's halfedge.
        out_radial[b] = out_radial[b] + complex_product(
            toward_b, polar_unit(tangent_angles[ab] + transport_angles[ab] - PI_D)
        )

        height_c = twice_area / wp.length(pb - pa)
        toward_c = wp.vec2d(-theta * sine, -swing) / (wp.float64(2.0) * height_c)
        out_radial[c] = out_radial[c] + complex_product(toward_c, polar_unit(tangent_angles[ca]))

        height_a = twice_area / wp.length(pc - pb)
        alpha = HALF_PI_D - gamma
        at_source = wp.vec2d(
            -(theta * wp.cos(alpha) + wp.cos(alpha - theta) * sine) / (wp.float64(2.0) * height_a),
            -(wp.cos(alpha) - wp.cos(alpha - wp.float64(2.0) * theta) + wp.float64(2.0) * theta
              * wp.sin(alpha)) / (wp.float64(4.0) * height_a),
        )  # fmt: skip
        out_radial[source] = out_radial[source] + complex_product(
            at_source, polar_unit(tangent_angles[ab])
        )


@wp.func
def unit_radial(radial_raw: wp.array[wp.vec2d], v: wp.int32, source: wp.int32) -> wp.vec2d:
    # The diffused outward ball's direction at ``v``, and zero at the source, where it has none.
    if v == source:
        return wp.vec2d()
    return stable_normalize(radial_raw[v])


@wp.func
def halfedge_radial_flux(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    tangent_angles: wp.array[wp.float64],
    transport_angles: wp.array[wp.float64],
    radial_raw: wp.array[wp.vec2d],
    source: wp.int32,
    half_cotangent: wp.float64,
    h: wp.int32,
    next_h: wp.int32,
) -> wp.float64:
    # One face's share of the radial field's flux along its halfedge ``h = i -> j``: the field
    # averaged over the edge in ``i``'s frame (``j``'s carried back across the edge) dotted with the
    # edge vector, times the face's half-cotangent weight of the edge. The divergence at ``i`` loses
    # it and at ``j`` gains it: the reverse halfedge's flux is its negation, so both directions of
    # an edge, the boundary's included, come from the face that holds it.
    i = faces[h]
    j = faces[next_h]
    radial_i = unit_radial(radial_raw, i, source)
    radial_j = unit_radial(radial_raw, j, source)
    back = complex_product(radial_j, polar_unit(-transport_angles[h]))
    length = wp.length(to_vec3d(vertices[j]) - to_vec3d(vertices[i]))
    edge = length * polar_unit(tangent_angles[h])
    return half_cotangent * wp.dot(wp.float64(0.5) * (radial_i + back), edge)


@wp.kernel
def radial_field_divergence(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    tangent_angles: wp.array[wp.float64],
    transport_angles: wp.array[wp.float64],
    radial_raw: wp.array[wp.vec2d],
    source: wp.int32,
    cot_entries: wp.array2d[wp.float32],
    out_div: wp.array[wp.float64],
    out_corner_div: wp.array2d[wp.float64],
) -> None:
    # The negated cotangent divergence of the unit radial field, ``-sum_j w_ij <X_ij, e_ij>`` at
    # each vertex ``i``, which the Poisson system ``-L phi = rhs`` integrates into the distance.
    # Per face, each edge weighted by the half-cotangent of the opposite corner, so the two faces
    # of an interior edge add up to its whole cotangent weight. Added atomically, or stored per
    # corner for ``scatter.sum_sorted_corner_values`` under the deterministic mode, as
    # ``unit_gradient_divergence``.
    f = wp.int32(wp.tid())
    base = wp.int32(3) * f
    flux_01 = halfedge_radial_flux(
        vertices, faces, tangent_angles, transport_angles, radial_raw, source,
        wp.float64(cot_entries[f, 2]), base, base + 1,
    )  # fmt: skip
    flux_12 = halfedge_radial_flux(
        vertices, faces, tangent_angles, transport_angles, radial_raw, source,
        wp.float64(cot_entries[f, 0]), base + 1, base + 2,
    )  # fmt: skip
    flux_20 = halfedge_radial_flux(
        vertices, faces, tangent_angles, transport_angles, radial_raw, source,
        wp.float64(cot_entries[f, 1]), base + 2, base,
    )  # fmt: skip
    add_or_store_corner_triple(
        out_div, out_corner_div, faces, f, flux_20 - flux_01, flux_01 - flux_12, flux_12 - flux_20
    )


@wp.kernel
def log_map_from_vector_fields(
    radial_raw: wp.array[wp.vec2d],
    horizontal_raw: wp.array[wp.vec2d],
    distance: wp.array[wp.float64],
    source: wp.int32,
    out_log: wp.array[wp.vec2],
) -> None:
    # The radial direction measured from the transported reference, as the quotient of the two unit
    # fields (``radial * conj(horizontal)``), scaled by the distance shifted to zero at the source.
    # Zero where either field is exactly zero: at the source, and where no diffusion reached.
    v = wp.int32(wp.tid())
    radial = unit_radial(radial_raw, v, source)
    horizontal = stable_normalize(horizontal_raw[v])
    conjugate = wp.vec2d(horizontal[0], -horizontal[1])
    out_log[v] = to_vec2((distance[v] - distance[source]) * complex_product(radial, conjugate))


# The concrete handles of the two generic row kernels, keyed by the half-cotangent table's dtype
# -- see [`OverloadTable`][ordito.kernels.array.OverloadTable]. The scalar system reads the
# ``float32`` table ``heat_face_terms`` writes or a caller's own in either precision; the vector
# system reads that same ``float32`` table, or ``laplacian.cotmatrix_entries``' ``float64`` one
# beside a bundle that holds another.
HEAT_SYSTEM_ROWS: OverloadTable
VECTOR_HEAT_SYSTEM_ROWS: OverloadTable


# --- PointCloudHeatSolver: geometry-central's point-cloud heat method ---
#
# The solver runs ``heat_geodesic(method="potpourri3d", use_robust=True)``'s operators on the
# tufted cover of the cloud's local Delaunay stars (``points.local_triangulation``), as
# geometry-central's ``PointCloudHeatSolver`` does; what is the cloud's own is below: the frames,
# the connection between them, and the log map's seed.


@wp.kernel
def point_cloud_frames(
    points: wp.array[wp.vec3],
    neighbor_idx: wp.array2d[wp.int32],
    normals: wp.array[wp.vec3],
    out_frames: wp.array2d[wp.vec3d],
    out_basis_x: wp.array[wp.vec3],
    out_basis_y: wp.array[wp.vec3],
    out_normals: wp.array[wp.vec3],
) -> None:
    # Each point's tangent frame, the one its star was built in (``points.cloud_frame``): in
    # ``float64`` as rows ``(basis_x, basis_y, normal)`` of ``out_frames``, which every solve
    # reads (as geometry-central keeps them; a needle-laden cloud's signed distance moved by
    # 5e-5 of its range on ``float32`` frames), and narrowed for the solver's ``tangent_frames``.
    p = wp.int32(wp.tid())
    basis_x, basis_y, normal = cloud_frame(points, neighbor_idx, normals, p)
    out_frames[p, 0] = basis_x
    out_frames[p, 1] = basis_y
    out_frames[p, 2] = normal
    out_basis_x[p] = to_vec3(basis_x)
    out_basis_y[p] = to_vec3(basis_y)
    out_normals[p] = to_vec3(normal)


# geometry-central's threshold below which two normals count as parallel, and the source's
# ``basis_x`` stands in for the axis between them.
CLOUD_PARALLEL_AXIS = wp.float64(1e-6)


@wp.kernel
def cloud_vector_system_rows(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    heat_values: wp.array[wp.float64],
    frames: wp.array2d[wp.vec3d],
    out_values: wp.array[wp.mat22d],
) -> None:
    # Row ``i`` of the vector heat system ``M + t L_connection`` over the scalar heat system's
    # pattern: geometry-central's ``PointPositionGeometry::computeConnectionLaplacian`` shifted by
    # the mass. Each off-diagonal entry is the heat system's, times the complex rotation carrying
    # column ``j``'s frame into row ``i``'s, as the ``2 x 2`` block ``[[x, -y], [y, x]]`` -- or
    # ``[[x, y], [y, -x]]``, its conjugate, where the frames' orientations disagree; the diagonal
    # is the heat system's, the mass plus ``t`` times the row's weights, on both components.
    i = wp.int32(wp.tid())
    x_i = frames[i, 0]
    y_i = frames[i, 1]
    normal_i = frames[i, 2]
    for s in range(offsets[i], offsets[i + 1]):
        j = columns[s]
        h = heat_values[s]
        if j == i:
            out_values[s] = wp.mat22d(h, wp.float64(0.0), wp.float64(0.0), h)
            continue
        # Column ``j``'s ``basis_x`` carried into row ``i``'s frame, and whether the two frames'
        # orientations disagree: geometry-central's ``transportBetweenOriented``. The target's
        # normal and ``basis_y`` are flipped where the normals point apart, the source normal is
        # turned onto the target's about their common perpendicular, and ``basis_x`` with it.
        source_normal = frames[j, 2]
        source_x = frames[j, 0]
        inverted = wp.dot(source_normal, normal_i) < wp.float64(0.0)
        normal = wp.where(inverted, -normal_i, normal_i)
        y_oriented = wp.where(inverted, -y_i, y_i)
        axis = wp.cross(normal, source_normal)
        if wp.length(axis) > CLOUD_PARALLEL_AXIS:
            axis = wp.normalize(axis)
        else:
            axis = source_x
        # The angle from the source normal to the target's in the plane perpendicular to ``axis``
        # (geometry-central's ``angleInPlane``).
        axis_n = wp.normalize(axis)
        in_plane = wp.normalize(source_normal - wp.dot(source_normal, axis_n) * axis_n)
        plane_y = wp.normalize(wp.cross(axis, in_plane))
        angle = wp.atan2(wp.dot(normal, plane_y), wp.dot(normal, in_plane))
        # ``source_x`` rotated by ``angle`` about ``axis``: geometry-central's
        # ``Vector3::rotateAround``.
        parallel = axis_n * wp.dot(source_x, axis_n)
        tangent = source_x - parallel
        carried = parallel
        if wp.length_sq(tangent) > wp.float64(0.0):
            tangent_x = wp.normalize(tangent)
            tangent_y = wp.cross(axis_n, tangent_x)
            magnitude = wp.length(tangent)
            carried = magnitude * (wp.cos(angle) * tangent_x + wp.sin(angle) * tangent_y) + parallel
        r = wp.vec2d(wp.dot(carried, x_i), wp.dot(carried, y_oriented))
        c = wp.where(inverted, wp.float64(-1.0), wp.float64(1.0))
        out_values[s] = h * wp.mat22d(r[0], -r[1] * c, r[1], r[0] * c)


@wp.kernel
def seed_cloud_log_map(
    source: wp.int32,
    neighbor_row: wp.array2d[wp.int32],
    points: wp.array[wp.vec3],
    frames: wp.array2d[wp.vec3d],
    out_sources: wp.array[wp.int32],
    out_indicator: wp.array[wp.float64],
    out_x: wp.array[wp.float64],
    out_y: wp.array[wp.float64],
) -> None:
    # The log map's three right-hand sides, launched over one thread: the source's indicator (the
    # distance's heat), and geometry-central's "unit circle" seeds -- each of the source's
    # neighbours (``neighbor_row``, its self-query row) at its offset's coordinates in the source's
    # tangent frame, one field per coordinate. Their diffusion is the direction the log map takes.
    out_sources[0] = source
    out_indicator[source] = wp.float64(1.0)
    center = wp.vec3d(points[source])
    x = frames[source, 0]
    y = frames[source, 1]
    normal = frames[source, 2]
    kept = wp.int32(0)
    for j in range(neighbor_row.shape[1]):
        q = cloud_neighbor(neighbor_row, wp.int32(0), source, j, kept)
        if q >= 0:
            kept += 1
            offset = wp.vec3d(points[q]) - center
            offset = offset - wp.dot(offset, normal) * normal
            out_x[q] = wp.dot(x, offset)
            out_y[q] = wp.dot(y, offset)


@wp.kernel
def cloud_curve_owners(
    points: wp.array[wp.vec3],
    curve_vertices: wp.array[wp.int32],
    curve_offsets: wp.array[wp.int32],
    single_curve: wp.int32,
    closed: wp.int32,
    out_owners: wp.array[wp.int32],
    out_fixed: wp.array[wp.bool],
    out_lengths: wp.array[wp.float64],
    out_invalid: wp.array[wp.int32],
) -> None:
    # The point-cloud signed distance's first pass over the curve segments (``curve_segment_end``,
    # one thread per entry): each segment claims both its endpoints with its entry index, so the
    # last segment to touch a point owns it (``out_owners``, seeded ``-1``). geometry-central
    # *assigns* each segment's normal to its endpoints in segment order rather than summing them,
    # so the last writer is the answer (``splat_cloud_curve_normals``). Range-checks, marks the
    # zero set into a non-empty ``out_fixed`` and stores each segment's length at its first entry
    # into a non-empty ``out_lengths`` (``curve_midpoint_sums``' weights), as
    # ``splat_curve_edges`` does.
    k = wp.int32(wp.tid())
    n = points.shape[0]
    if flag_out_of_range(curve_vertices[k], n, out_invalid):
        return
    if out_fixed.shape[0] > 0:
        out_fixed[curve_vertices[k]] = True
    far = curve_segment_end(curve_vertices, curve_offsets, single_curve, closed, k)
    if far < 0:
        return
    a = curve_vertices[k]
    b = curve_vertices[far]
    if flag_out_of_range(b, n, out_invalid):
        return
    if out_lengths.shape[0] > 0:
        out_lengths[k] = wp.length(to_vec3d(points[b]) - to_vec3d(points[a]))
    wp.atomic_max(out_owners, a, k)
    wp.atomic_max(out_owners, b, k)


@wp.kernel
def splat_cloud_curve_normals(
    points: wp.array[wp.vec3],
    curve_vertices: wp.array[wp.int32],
    curve_offsets: wp.array[wp.int32],
    single_curve: wp.int32,
    closed: wp.int32,
    owners: wp.array[wp.int32],
    surface_normals: wp.array[wp.vec3d],
    frames: wp.array2d[wp.vec3d],
    out_field: wp.array[wp.vec2d],
) -> None:
    # The second pass: each segment writes its in-plane normal (from half the segment,
    # geometry-central's weight) onto the endpoints it owns. The orientation is the caller's
    # ``surface_normals``; the frames the point's own.
    k = wp.int32(wp.tid())
    n = points.shape[0]
    a = curve_vertices[k]
    if a < 0 or a >= n:
        return
    far = curve_segment_end(curve_vertices, curve_offsets, single_curve, closed, k)
    if far < 0:
        return
    b = curve_vertices[far]
    if b < 0 or b >= n:
        return
    segment = wp.float64(0.5) * (to_vec3d(points[b]) - to_vec3d(points[a]))
    for side in range(2):
        v = wp.where(side == 0, a, b)
        if owners[v] == k:
            # The half segment projected onto ``v``'s tangent plane, turned a quarter about the
            # oriented surface normal, in ``v``'s frame. The right normal (``tangent x normal``),
            # where geometry-central's point-cloud solver takes the left: every later stage is
            # linear or odd in the field, so this negates its answer exactly, to
            # ``heat_signed_distance``'s convention (positive inside a counter-clockwise curve).
            normal = wp.normalize(surface_normals[v])
            basis_x = frames[v, 0]
            basis_y = frames[v, 1]
            tangent = wp.dot(basis_x, segment) * basis_x + wp.dot(basis_y, segment) * basis_y
            in_plane = wp.cross(tangent, normal)
            out_field[v] = wp.vec2d(wp.dot(basis_x, in_plane), wp.dot(basis_y, in_plane))


@wp.kernel
def cloud_field_divergence(
    faces: wp.array[wp.int32],
    cot: wp.array2d[wp.float64],
    points: wp.array[wp.vec3],
    field: wp.array[wp.vec2d],
    frames: wp.array2d[wp.vec3d],
    out_div: wp.array[wp.float64],
    out_corner_div: wp.array2d[wp.float64],
) -> None:
    # The point-cloud signed distance's divergence on a cover face: the diffused field's three
    # corner vectors expanded from their frames into space and summed, normalized (zero only where
    # it is exactly zero, ``stable_normalize``), and each halfedge's term ``cot * dot(edge, x)``
    # added to its tail and taken from its tip, with the cover's intrinsic half-cotangents and the
    # points' own edge vectors, as geometry-central takes them. Positive divergence, the
    # right-hand side of ``L phi = div x`` with the positive-semi-definite ``L``.
    f = wp.int32(wp.tid())
    total = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    for c in range(3):
        v = faces[3 * f + c]
        value = field[v]
        total += value[0] * frames[v, 0] + value[1] * frames[v, 1]
    x = stable_normalize(total)
    p0 = to_vec3d(points[faces[3 * f]])
    p1 = to_vec3d(points[faces[3 * f + 1]])
    p2 = to_vec3d(points[faces[3 * f + 2]])
    t0 = cot[f, 0] * wp.dot(p2 - p1, x)
    t1 = cot[f, 1] * wp.dot(p0 - p2, x)
    t2 = cot[f, 2] * wp.dot(p1 - p0, x)
    add_or_store_corner_triple(out_div, out_corner_div, faces, f, t2 - t1, t0 - t2, t1 - t0)


@wp.func
def cloud_log_map_entry(
    diffused_x: wp.float64, diffused_y: wp.float64, distance: wp.float64
) -> wp.vec2:
    # A point's log map coordinates: the diffused seed coordinates' direction at the distance's
    # length (geometry-central normalizes the pair and scales it). Zero where neither field reached.
    return to_vec2(scale_to_magnitude(wp.vec2d(diffused_x, diffused_y), distance))


def _register_overloads() -> None:
    """Instantiate every concrete overload of this module's generic kernels."""
    global HEAT_SYSTEM_ROWS, VECTOR_HEAT_SYSTEM_ROWS
    i32 = wp.array[wp.int32]
    f64 = wp.array[wp.float64]
    pattern = [i32, i32, i32, wp.array[wp.uint64], wp.int32, i32]
    HEAT_SYSTEM_ROWS = OverloadTable(
        heat_system_rows,
        {
            d: [
                *pattern,
                wp.array2d[d],
                wp.float64,
                f64,
                wp.int32,
                f64,
                wp.float64,
                i32,
                wp.array[wp.vec2d],
                wp.array2d[wp.float64],
                f64,
                f64,
                f64,
                f64,
                wp.array[wp.mat22d],
            ]
            for d in (wp.float32, wp.float64)
        },
    )
    VECTOR_HEAT_SYSTEM_ROWS = OverloadTable(
        vector_heat_system_rows,
        {
            d: [
                *pattern,
                i32,
                wp.array2d[d],
                wp.array[wp.vec2d],
                f64,
                wp.float64,
                f64,
                wp.int32,
                wp.array[wp.mat22d],
            ]
            for d in (wp.float32, wp.float64)
        },
    )


_register_overloads()


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (TILE_1D, FRONT_BLOCK_FACES))


_declare_block_dims()


@declare_lazy_kernels
def _declare_lazy_map_kernels() -> None:
    """Declare the ``wp.map`` signatures this module's ops are reached at, each its own module."""
    dense = map_probe
    declare_map_signatures(
        [
            (average_heat, (dense(wp.float64), dense(wp.float64)), wp.float64),
            (off_rim, (dense(wp.float64), dense(wp.int32)), wp.float64),
            (tangent_to_world, (dense(wp.vec2), dense(wp.vec3), dense(wp.vec3)), wp.vec3),
            (
                transported_and_resolved,
                (dense(wp.vec2d), dense(wp.float64), dense(wp.float64), wp.float64(0)),
                (wp.vec2, wp.bool),
            ),
            (
                cloud_log_map_entry,
                (dense(wp.float64), dense(wp.float64), dense(wp.float64)),
                wp.vec2,
            ),
        ]
    )
