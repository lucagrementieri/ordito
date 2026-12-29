"""
Narrow-band screened-Poisson kernels: the dense node lattice stored only near the surface.

Backs [`screened_poisson`][ordito.reconstruction.screened_poisson]'s ``method="adaptive"``. The
Python-scope orchestration lives in ``reconstruction._screened_poisson_band``.

**Layout.** A level's lattice is the dense ``res**3`` node grid of the dense backend, cut into
``8**3``-node *bricks*; only the bricks near the surface are stored. A dense ``nbk**3`` brick map
(``nbk = ceil(res / 8)``) holds each brick's slot or ``-1``, and a band node's storage index is
``slot * 512 + local``, ``local`` row-major in the brick with ``k`` fastest. Nodes of the last
brick row past ``res - 1`` exist in storage only: they are inert (zero, never a neighbour).

**Hierarchy.** The finest level's splat is the only data. Every coarser level's right-hand side and
screening weights are its ``P^T`` restriction, and its operator is the dense multigrid's own coarse
operator ``2 ** (L - l) * L_l + screen * W_l`` (``kernels/reconstruction``'s V-cycle note), so a
coarse solution approximates the *fine* solution and its prolongation is a valid Dirichlet value at
a finer band's boundary. A coarse level's band contains its finer level's bricks and one more brick
around them, so every ghost and every restriction target exists; misses are counted, not ignored.

**What is solved per band level** is the band's own equations with every out-of-band neighbour fixed
at the prolonged coarse solution: ``A_band x = b - A_ghost g``, started from ``g`` itself.

**FAS tau-correction.** The cascade alone leaves every ghost at a coarse solution of the coarse
level's *rediscretized* operator, which near the surface is not the restriction of the fine
solution; that gap does not shrink with band width or rounds (on ``dragon`` at depth 9 a brick of
extra dilation, or 30 more finest rounds at 1.9x the call, closed under a third of it). One full
approximation scheme cycle (Brandt's local-refinement form) follows the cascade, finest to base and
back: ``band_residual`` forms a band's composite residual ``r_f`` (ghosts folded in as the solve
saw them); ``fas_inject`` overwrites every coarse node whose whole ``P^T`` footprint lies in the
finer band with the fine solution there (``fas_covered``), keeping that start ``x~``; ``fas_rhs``
replaces the coarse right-hand side at those nodes by ``A_c x~ + P^T r_f`` -- the restricted data
plus ``tau = A_c x~ - P^T A_f x_f`` -- so the coarse fixed point *is* the injected fine solution
where the band covers it and the coarse equations elsewhere see it as their boundary. Going up,
``band_level_setup`` adds ``P (x_c - x~)`` to each band's solution and re-solves it with the new
ghosts. With a band covering the whole lattice this is a multigrid solver for the finest system:
each cycle divides the field's distance to the dense backend's solution by about 15 (to the
``float32`` floor in five). On a real band the composite residual falls 4-10x a cycle to a fixed
point a few thousandths of a cell from the dense surface. One cycle with 8 finest rounds each way
and 4 base rounds takes the band's distance to the dense surface from 0.011-0.022 cells to
0.003-0.007 on ``dragon`` and ``bunny`` at depths 7-9 (0.108 -> 0.024 on ``bunny_decimated`` at 9)
for 1.2-1.45x the call; more rounds or cycles move it little. Against the input it now tracks the
dense surface: it closes the cascade's gap on ``dragon`` (depth 9: 1.12x the dense backend's mean
distance to 1.02x), and where the lattice outruns the samples (``bunny_decimated`` at depths 9-10,
``bunny`` at 10) it gives up the smoothing the coarse ghosts had applied by accident and resolves
the sample-scale dimples the fine system has (``bunny_decimated`` depth 9: 0.92x -> 0.99x dense).
"""

import warp as wp

from ordito.constants import TILE_1D
from ordito.kernels.algorithms.conjugate_gradient import cg_threshold
from ordito.kernels.array import (
    LOOP_CONDITION,
    LOOP_ROUND,
    declare_block_dims,
    ravel_index,
    trilinear_cell,
    unravel_cube,
    unravel_index,
)
from ordito.kernels.levelset import (
    MC_CORNERS,
    mc_case_corner,
    mc_case_final,
    mc_edge_vertex,
    mc_node_emits,
    mc_side,
    mc_triangle_edge,
    mc_values_cross,
)
from ordito.kernels.reconstruction import (
    BRICK_NODES,
    BRICK_SHIFT,
    POISSON_CG_ALPHA,
    POISSON_CG_BETA,
    POISSON_CG_GAMMA,
    POISSON_CG_HEAD,
    POISSON_CG_RESIDUAL,
    POISSON_CG_THRESHOLD,
    POISSON_CG_TICKET,
    band_node,
    normalized_divergence,
    poisson_cell_node,
    poisson_cell_range,
    poisson_grid_index,
    poisson_lerp_corners,
    poisson_neighbor_degree,
    poisson_prolong_node,
    screened_laplacian_diagonal,
    screened_laplacian_row,
    screened_row_value,
)
from ordito.kernels.reduce import (
    NVRTC12_STRUCT_TERM_OPTIONS,
    block_sum,
    fold_block_values,
    last_ticket,
    stage_block_value,
    term_sum_1d,
)

wp.set_module_options({"enable_backward": False})

# ---------------------------------------------------------------------------------------------
# Brick topology
# ---------------------------------------------------------------------------------------------


@wp.func
def band_coordinates(brick_coords: wp.array[wp.vec3i], n: wp.int32) -> wp.vec3i:
    # Lattice node of band storage index ``n``: the inverse of ``band_node``.
    brick = brick_coords[n >> 9]
    local = n & 511
    return wp.vec3i(
        (brick[0] << BRICK_SHIFT) + (local >> 6),
        (brick[1] << BRICK_SHIFT) + ((local >> 3) & 7),
        (brick[2] << BRICK_SHIFT) + (local & 7),
    )


@wp.func
def node_live(g: wp.vec3i, res: wp.int32) -> wp.bool:
    # Whether a band slot's node is on the lattice (the last brick row overhangs ``res - 1``).
    return g[0] < res and g[1] < res and g[2] < res


@wp.kernel
def mark_sample_bricks(
    points: wp.array[wp.vec3],
    lower: wp.vec3,
    inv_cell: wp.float32,
    res: wp.int32,
    nbk: wp.int32,
    out_flags: wp.array[wp.int32],
) -> None:
    # Every brick a sample's splat writes (its cell's eight nodes) or its right-hand side reads (one
    # node further, the divergence's central difference), so the band holds the whole data.
    s = wp.int32(wp.tid())
    g = (points[s] - lower) * inv_cell
    lo = wp.vec3i(
        wp.clamp(wp.int32(wp.floor(g[0])) - 1, 0, res - 1),
        wp.clamp(wp.int32(wp.floor(g[1])) - 1, 0, res - 1),
        wp.clamp(wp.int32(wp.floor(g[2])) - 1, 0, res - 1),
    )
    hi = wp.vec3i(
        wp.clamp(wp.int32(wp.floor(g[0])) + 2, 0, res - 1),
        wp.clamp(wp.int32(wp.floor(g[1])) + 2, 0, res - 1),
        wp.clamp(wp.int32(wp.floor(g[2])) + 2, 0, res - 1),
    )
    for bi in range(lo[0] >> BRICK_SHIFT, (hi[0] >> BRICK_SHIFT) + 1):
        for bj in range(lo[1] >> BRICK_SHIFT, (hi[1] >> BRICK_SHIFT) + 1):
            for bk in range(lo[2] >> BRICK_SHIFT, (hi[2] >> BRICK_SHIFT) + 1):
                out_flags[ravel_index(bi, bj, bk, nbk, nbk)] = 1


@wp.kernel
def mark_crossing_bricks(
    coarse: wp.array[wp.float32],
    res_c: wp.int32,
    iso: wp.float32,
    scale: wp.int32,
    res: wp.int32,
    nbk: wp.int32,
    out_flags: wp.array[wp.int32],
) -> None:
    # A dense coarse cell whose corners straddle ``iso`` marks every fine brick its footprint
    # covers (``scale`` fine cells per coarse cell): where the coarse surface runs, including where
    # it closes a hole the samples leave open, far from any sample brick.
    ci, cj, ck = wp.tid()
    lo = wp.float32(wp.inf)
    hi = wp.float32(-wp.inf)
    for c in range(8):
        value = coarse[
            poisson_grid_index(
                ci + wp.static(MC_CORNERS[c][0]),
                cj + wp.static(MC_CORNERS[c][1]),
                ck + wp.static(MC_CORNERS[c][2]),
                res_c,
            )
        ]
        lo = wp.min(lo, value)
        hi = wp.max(hi, value)
    if lo < iso and hi >= iso:
        last = res - 1
        for bi in range(
            (ci * scale) >> BRICK_SHIFT, (wp.min((ci + 1) * scale, last) >> BRICK_SHIFT) + 1
        ):
            for bj in range(
                (cj * scale) >> BRICK_SHIFT, (wp.min((cj + 1) * scale, last) >> BRICK_SHIFT) + 1
            ):
                for bk in range(
                    (ck * scale) >> BRICK_SHIFT, (wp.min((ck + 1) * scale, last) >> BRICK_SHIFT) + 1
                ):
                    out_flags[ravel_index(bi, bj, bk, nbk, nbk)] = 1


@wp.kernel
def dilate_bricks(flags: wp.array[wp.int32], nbk: wp.int32, out_flags: wp.array[wp.int32]) -> None:
    # One 26-neighbourhood dilation of a brick set.
    i, j, k = wp.tid()
    hit = wp.int32(0)
    for di in range(-1, 2):
        for dj in range(-1, 2):
            for dk in range(-1, 2):
                a = i + di
                b = j + dj
                c = k + dk
                if a >= 0 and a < nbk and b >= 0 and b < nbk and c >= 0 and c < nbk:
                    if flags[ravel_index(a, b, c, nbk, nbk)] != 0:
                        hit = 1
    out_flags[ravel_index(i, j, k, nbk, nbk)] = hit


@wp.kernel
def project_bricks(
    flags: wp.array[wp.int32], nbk: wp.int32, nbk_c: wp.int32, out_flags: wp.array[wp.int32]
) -> None:
    # A fine brick marks the coarse brick covering it (a coarse brick covers two fine ones a side);
    # ``out_flags`` is zeroed by the caller.
    i, j, k = wp.tid()
    if flags[ravel_index(i, j, k, nbk, nbk)] != 0:
        out_flags[ravel_index(i >> 1, j >> 1, k >> 1, nbk_c, nbk_c)] = 1


@wp.kernel
def compact_bricks(
    ranks: wp.array[wp.int32],
    nbk: wp.int32,
    out_brick_map: wp.array[wp.int32],
    out_brick_coords: wp.array[wp.vec3i],
) -> None:
    # ``ranks`` is the 0/1 brick flags scanned inclusively in place, so a brick is set where its
    # rank rises: its slot is that rank less one, and every unset brick maps to ``-1``.
    b = wp.int32(wp.tid())
    rank = ranks[b]
    previous = wp.int32(0)
    if b > 0:
        previous = ranks[b - 1]
    if rank == previous:
        out_brick_map[b] = -1
        return
    out_brick_map[b] = rank - 1
    out_brick_coords[rank - 1] = unravel_cube(b, nbk)


# ---------------------------------------------------------------------------------------------
# Data: the finest splat and right-hand side, and the restriction down the levels
# ---------------------------------------------------------------------------------------------


@wp.kernel
def band_rhs(
    brick_coords: wp.array[wp.vec3i],
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    res: wp.int32,
    vx: wp.array[wp.float32],
    vy: wp.array[wp.float32],
    vz: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    out_b: wp.array[wp.float32],
) -> None:
    # ``poisson_rhs``'s right-hand side ``-div V`` on the band (``normalized_divergence``,
    # which reads a component off the band as zero). The two kernels differ only in how a thread
    # finds its node: a band slot (overhanging slots write zero) or a dense grid point.
    n = wp.int32(wp.tid())
    g = band_coordinates(brick_coords, n)
    if not node_live(g, res):
        out_b[n] = 0.0
        return
    out_b[n] = normalized_divergence(vx, vy, vz, weights, brick_map, nbk, res, g[0], g[1], g[2])


@wp.func
def restrict_axis(i: wp.int32, t: wp.int32) -> wp.vec2i:
    # The ``t``-th coarse node (``t`` 0 or 1) fine node ``i`` restricts into and its weight in
    # halves: an even node sits on coarse node ``i / 2`` at weight 1 (``t = 1`` then has weight 0),
    # an odd one between two at a half each -- the transpose of ``poisson_prolong_node``.
    if (i & 1) == 0:
        return wp.vec2i(i >> 1, wp.where(t == 0, 2, 0))
    return wp.vec2i((i >> 1) + t, 1)


@wp.func
def restriction_source(
    brick_coords: wp.array[wp.vec3i],
    res: wp.int32,
    b: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    n: wp.int32,
) -> wp.bool:
    # Whether band node ``n`` restricts anything: it is on the lattice and carries data.
    return node_live(band_coordinates(brick_coords, n), res) and not (
        b[n] == 0.0 and weights[n] == 0.0
    )


@wp.func
def restrict_target(
    g: wp.vec3i, t: wp.int32, coarse_map: wp.array[wp.int32], nbk_c: wp.int32, res_c: wp.int32
) -> wp.vec2i:
    # The ``t``-th of fine node ``g``'s eight ``P^T`` targets, ``t = 4 ti + 2 tj + tk``
    # (``restrict_axis`` per axis): its index in the coarse band, or the dense ``res_c**3`` grid
    # when ``coarse_map`` is empty (``-1`` when the band lacks it), and its weight in halves (``0``:
    # no target).
    a = restrict_axis(g[0], t >> 2)
    c = restrict_axis(g[1], (t >> 1) & 1)
    e = restrict_axis(g[2], t & 1)
    halves = a[1] * c[1] * e[1]
    if halves == 0:
        return wp.vec2i(-1, 0)
    if coarse_map.shape[0] > 0:
        return wp.vec2i(band_node(coarse_map, nbk_c, a[0], c[0], e[0]), halves)
    return wp.vec2i(poisson_grid_index(a[0], c[0], e[0], res_c), halves)


@wp.kernel
def restrict_band(
    brick_coords: wp.array[wp.vec3i],
    res: wp.int32,
    b: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    coarse_map: wp.array[wp.int32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    out_b: wp.array[wp.float32],
    out_weights: wp.array[wp.float32],
    out_missing: wp.array[wp.int32],
) -> None:
    # ``P^T`` of a band level's ``b`` and ``W`` into the next coarser level, scattered: into its
    # band when ``coarse_map`` is given, into a dense ``res_c**3`` grid when it is ``None``. Both
    # outputs are zeroed by the caller. A target missing from the coarse band is counted in
    # ``out_missing[0]`` and dropped -- the nesting makes it impossible, and the caller warns on it.
    # The deterministic setting's form is the gather ``restrict_band_ordered``.
    n = wp.int32(wp.tid())
    if not restriction_source(brick_coords, res, b, weights, n):
        return
    g = band_coordinates(brick_coords, n)
    bv = b[n]
    wv = weights[n]
    for t in range(8):
        target = restrict_target(g, t, coarse_map, nbk_c, res_c)
        if target[1] > 0:
            if target[0] < 0:
                wp.atomic_add(out_missing, 0, 1)
            else:
                weight = wp.float32(target[1]) * 0.125
                wp.atomic_add(out_b, target[0], weight * bv)
                wp.atomic_add(out_weights, target[0], weight * wv)


@wp.func
def restrict_footprint(a: wp.int32, res: wp.int32, segment: wp.int32) -> wp.vec2i:
    # The fine nodes ``[2a - 1, 2a + 1]`` on the lattice that restrict into coarse node ``a`` along
    # one axis, split at the brick boundary the span may cross: the inclusive range in the first
    # (``segment == 0``) or second fine brick, empty (``lo > hi``) when there is none.
    lo = wp.max(2 * a - 1, 0)
    hi = wp.min(2 * a + 1, res - 1)
    split = ((lo >> BRICK_SHIFT) << BRICK_SHIFT) + 7
    if segment == 0:
        return wp.vec2i(lo, wp.min(hi, split))
    return wp.vec2i(split + 1, hi)


@wp.kernel
def restrict_band_ordered(
    brick_coords: wp.array[wp.vec3i],
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    res: wp.int32,
    b: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    coarse_coords: wp.array[wp.vec3i],
    coarse_map: wp.array[wp.int32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    n_targets: wp.int32,
    out_b: wp.array[wp.float32],
    out_weights: wp.array[wp.float32],
    out_missing: wp.array[wp.int32],
) -> None:
    # ``restrict_band`` gathered, for the deterministic setting: coarse target ``tid`` (in its band
    # when ``coarse_map`` is given, in the dense ``res_c**3`` grid otherwise) adds the terms of the
    # up to 27 fine nodes restricting into it, in ascending fine storage index -- brick by brick
    # (bricks are stored in ascending brick order, ``compact_bricks``), row-major within one --
    # which is the order the CPU device's scatter adds them in, so the sums repeat bit for bit.
    # The fine-node half of the launch (``tid`` below the fine node count) counts the misses
    # ``restrict_band`` counts, since a missing target gathers nothing. Both outputs are zeroed by
    # the caller; overhanging coarse slots are left so.
    tid = wp.int32(wp.tid())
    if tid < b.shape[0]:
        if restriction_source(brick_coords, res, b, weights, tid):
            g = band_coordinates(brick_coords, tid)
            for t in range(8):
                target = restrict_target(g, t, coarse_map, nbk_c, res_c)
                if target[1] > 0 and target[0] < 0:
                    wp.atomic_add(out_missing, 0, 1)
    if tid >= n_targets:
        return
    c = wp.vec3i(0, 0, 0)
    if coarse_map.shape[0] > 0:
        c = band_coordinates(coarse_coords, tid)
        if not node_live(c, res_c):
            return
    else:
        c = unravel_cube(tid, res_c)
    total_b = wp.float32(0.0)
    total_w = wp.float32(0.0)
    for sx in range(2):
        span_x = restrict_footprint(c[0], res, sx)
        for sy in range(2):
            span_y = restrict_footprint(c[1], res, sy)
            for sz in range(2):
                span_z = restrict_footprint(c[2], res, sz)
                for x in range(span_x[0], span_x[1] + 1):
                    for y in range(span_y[0], span_y[1] + 1):
                        for z in range(span_z[0], span_z[1] + 1):
                            n = band_node(brick_map, nbk, x, y, z)
                            if n >= 0:
                                if restriction_source(brick_coords, res, b, weights, n):
                                    # Two halves on the even fine node ``2a``, one on an odd one.
                                    halves = (2 - (x & 1)) * (2 - (y & 1)) * (2 - (z & 1))
                                    weight = wp.float32(halves) * 0.125
                                    total_b += weight * b[n]
                                    total_w += weight * weights[n]
    out_b[tid] = total_b
    out_weights[tid] = total_w


# ---------------------------------------------------------------------------------------------
# A band level's system: Dirichlet ghosts from the coarser level, and its CG
# ---------------------------------------------------------------------------------------------


@wp.func
def band_value(
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    field: wp.array[wp.float32],
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.vec2:
    # ``field`` at band node ``(i, j, k)`` and whether the band holds it (``(0, 0)`` when not).
    idx = band_node(brick_map, nbk, i, j, k)
    if idx < 0:
        return wp.vec2(0.0, 0.0)
    return wp.vec2(field[idx], 1.0)


@wp.func
def band_cell_sample(
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    field: wp.array[wp.float32],
    lo: wp.vec3i,
    hi: wp.vec3i,
    fractions: wp.vec3,
) -> wp.vec2:
    # The band's ``field`` trilinearly in the cell of corners ``lo`` and ``hi`` at ``fractions``,
    # and whether every corner is in the band: the corners gathered as ``poisson_sample_grid``
    # gathers them and evaluated by its nested lerp (``poisson_lerp_corners``), so a band and the
    # dense grid give one value for one set of corners.
    c000 = band_value(brick_map, nbk, field, lo[0], lo[1], lo[2])
    c100 = band_value(brick_map, nbk, field, hi[0], lo[1], lo[2])
    c010 = band_value(brick_map, nbk, field, lo[0], hi[1], lo[2])
    c110 = band_value(brick_map, nbk, field, hi[0], hi[1], lo[2])
    c001 = band_value(brick_map, nbk, field, lo[0], lo[1], hi[2])
    c101 = band_value(brick_map, nbk, field, hi[0], lo[1], hi[2])
    c011 = band_value(brick_map, nbk, field, lo[0], hi[1], hi[2])
    c111 = band_value(brick_map, nbk, field, hi[0], hi[1], hi[2])
    low = wp.vec4(c000[0], c100[0], c010[0], c110[0])
    high = wp.vec4(c001[0], c101[0], c011[0], c111[0])
    found = wp.min(
        wp.min(wp.min(c000[1], c100[1]), wp.min(c010[1], c110[1])),
        wp.min(wp.min(c001[1], c101[1]), wp.min(c011[1], c111[1])),
    )
    return wp.vec2(poisson_lerp_corners(low, high, fractions), found)


@wp.func
def band_prolong(
    coarse_map: wp.array[wp.int32],
    coarse: wp.array[wp.float32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.vec2:
    # ``(P x_coarse)`` at fine node ``(i, j, k)`` and whether every coarse node it reads exists:
    # ``poisson_prolong_node`` on a dense coarse level (``coarse_map`` empty), the same trilinear
    # factor-2 interpolation on a band one (``band_cell_sample``). An even index sits on coarse
    # node ``i / 2`` at fraction 0 and reads only that node (both corners), where the dense form
    # also reads the next one at weight 0, which a band may lack.
    if coarse_map.shape[0] == 0:
        return wp.vec2(poisson_prolong_node(coarse, res_c, i, j, k), 1.0)
    lo = wp.vec3i(i >> 1, j >> 1, k >> 1)
    hi = wp.vec3i((i + 1) >> 1, (j + 1) >> 1, (k + 1) >> 1)
    fractions = wp.vec3(wp.float32(i & 1) * 0.5, wp.float32(j & 1) * 0.5, wp.float32(k & 1) * 0.5)
    return band_cell_sample(coarse_map, nbk_c, coarse, lo, hi, fractions)


@wp.func
def band_ghost(
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    coarse_map: wp.array[wp.int32],
    coarse: wp.array[wp.float32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.vec2:
    # A neighbour's Dirichlet value and whether it was found: zero for a band node (an unknown, not
    # a ghost), the prolonged coarse solution otherwise.
    if band_node(brick_map, nbk, i, j, k) >= 0:
        return wp.vec2(0.0, 1.0)
    return band_prolong(coarse_map, coarse, nbk_c, res_c, i, j, k)


@wp.func
def band_neighbor(
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    n: wp.int32,
    step: wp.int32,
    on_face: wp.bool,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.int32:
    # Storage index of a stencil neighbour: ``n + step`` inside the brick, a brick-map lookup when
    # the step leaves it (``on_face``); ``-1`` off the band.
    if on_face:
        return band_node(brick_map, nbk, i, j, k)
    return n + step


@wp.func
def band_row(
    brick_coords: wp.array[wp.vec3i],
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    res: wp.int32,
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    x: wp.array[wp.float32],
    n: wp.int32,
) -> wp.float32:
    # Row ``n`` of ``A_band x`` for ``A = lap * L_N + screen * diag(W)`` with every out-of-band
    # neighbour at zero -- ``screened_laplacian_row`` on the band (the same degree and
    # ``screened_row_value``), its ghosts having been moved to the right-hand side by
    # ``band_level_setup``. The two differ in the neighbour gather: an in-brick step or a
    # brick-map lookup here, a grid index there. Zero on an overhanging slot. Not merged into the
    # dense row, whose CG mat-vec would then carry the band's branch.
    g = band_coordinates(brick_coords, n)
    if not node_live(g, res):
        return wp.float32(0.0)
    i = g[0]
    j = g[1]
    k = g[2]
    li = (n >> 6) & 7
    lj = (n >> 3) & 7
    lk = n & 7
    deg = poisson_neighbor_degree(i, j, k, res)
    acc = wp.float32(0.0)
    if i + 1 < res:
        idx = band_neighbor(brick_map, nbk, n, 64, li == 7, i + 1, j, k)
        if idx >= 0:
            acc += x[idx]
    if i > 0:
        idx = band_neighbor(brick_map, nbk, n, -64, li == 0, i - 1, j, k)
        if idx >= 0:
            acc += x[idx]
    if j + 1 < res:
        idx = band_neighbor(brick_map, nbk, n, 8, lj == 7, i, j + 1, k)
        if idx >= 0:
            acc += x[idx]
    if j > 0:
        idx = band_neighbor(brick_map, nbk, n, -8, lj == 0, i, j - 1, k)
        if idx >= 0:
            acc += x[idx]
    if k + 1 < res:
        idx = band_neighbor(brick_map, nbk, n, 1, lk == 7, i, j, k + 1)
        if idx >= 0:
            acc += x[idx]
    if k > 0:
        idx = band_neighbor(brick_map, nbk, n, -1, lk == 0, i, j, k - 1)
        if idx >= 0:
            acc += x[idx]
    xc = x[n]
    return screened_row_value(lap, deg, acc, screen, weights[n], xc)


@wp.func
def band_ghost_sum(
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    res: wp.int32,
    coarse_map: wp.array[wp.int32],
    coarse: wp.array[wp.float32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.vec2:
    # ``(sum of the out-of-band neighbours' Dirichlet values, found)`` at band node
    # ``(i, j, k)``: what a band row moves onto its right-hand side. ``found`` is 0 when a ghost
    # read a coarse node the coarse band lacks. Shared by the solve's setup (``band_level_setup``)
    # and the residual the FAS restriction reads (``band_residual``), so both fold the same ghosts.
    ghosts = wp.vec2(0.0, 1.0)
    if i + 1 < res:
        ghost = band_ghost(brick_map, nbk, coarse_map, coarse, nbk_c, res_c, i + 1, j, k)
        ghosts = wp.vec2(ghosts[0] + ghost[0], wp.min(ghosts[1], ghost[1]))
    if i > 0:
        ghost = band_ghost(brick_map, nbk, coarse_map, coarse, nbk_c, res_c, i - 1, j, k)
        ghosts = wp.vec2(ghosts[0] + ghost[0], wp.min(ghosts[1], ghost[1]))
    if j + 1 < res:
        ghost = band_ghost(brick_map, nbk, coarse_map, coarse, nbk_c, res_c, i, j + 1, k)
        ghosts = wp.vec2(ghosts[0] + ghost[0], wp.min(ghosts[1], ghost[1]))
    if j > 0:
        ghost = band_ghost(brick_map, nbk, coarse_map, coarse, nbk_c, res_c, i, j - 1, k)
        ghosts = wp.vec2(ghosts[0] + ghost[0], wp.min(ghosts[1], ghost[1]))
    if k + 1 < res:
        ghost = band_ghost(brick_map, nbk, coarse_map, coarse, nbk_c, res_c, i, j, k + 1)
        ghosts = wp.vec2(ghosts[0] + ghost[0], wp.min(ghosts[1], ghost[1]))
    if k > 0:
        ghost = band_ghost(brick_map, nbk, coarse_map, coarse, nbk_c, res_c, i, j, k - 1)
        ghosts = wp.vec2(ghosts[0] + ghost[0], wp.min(ghosts[1], ghost[1]))
    return ghosts


@wp.kernel
def band_level_setup(
    brick_coords: wp.array[wp.vec3i],
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    res: wp.int32,
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    coarse_map: wp.array[wp.int32],
    coarse: wp.array[wp.float32],
    previous: wp.array[wp.float32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    b: wp.array[wp.float32],
    x: wp.array[wp.float32],
    out_rhs: wp.array[wp.float32],
    out_missing: wp.array[wp.int32],
) -> None:
    # The band solve's right-hand side ``b + lap * sum ghosts`` (every out-of-band neighbour's
    # Dirichlet value moved onto it) and its start ``x``.
    # The start is the prolonged coarse solution when ``previous`` is empty (the cascade);
    # otherwise ``x`` is corrected in place by the prolonged change of the coarse solution since
    # ``previous`` (an FAS cycle's coarse-grid correction).
    # Overhanging slots are all zero. A coarse node a ghost or the start reads but the coarse band
    # lacks is counted.
    n = wp.int32(wp.tid())
    g = band_coordinates(brick_coords, n)
    if not node_live(g, res):
        out_rhs[n] = 0.0
        x[n] = 0.0
        return
    i = g[0]
    j = g[1]
    k = g[2]
    ghosts = band_ghost_sum(brick_map, nbk, res, coarse_map, coarse, nbk_c, res_c, i, j, k)
    start = band_prolong(coarse_map, coarse, nbk_c, res_c, i, j, k)
    if ghosts[1] == 0.0 or start[1] == 0.0:
        wp.atomic_add(out_missing, 0, 1)
    out_rhs[n] = b[n] + lap * ghosts[0]
    if previous.shape[0] == 0:
        x[n] = start[0]
    else:
        x[n] = x[n] + (start[0] - band_prolong(coarse_map, previous, nbk_c, res_c, i, j, k)[0])


# ---------------------------------------------------------------------------------------------
# FAS tau-correction: the coarse level sees the fine band's solution where the band covers it
# ---------------------------------------------------------------------------------------------


@wp.kernel
def band_residual(
    brick_coords: wp.array[wp.vec3i],
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    res: wp.int32,
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    coarse_map: wp.array[wp.int32],
    coarse: wp.array[wp.float32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    b: wp.array[wp.float32],
    x: wp.array[wp.float32],
    out_r: wp.array[wp.float32],
) -> None:
    # The band level's composite residual ``b + lap * sum ghosts - A_band x``: its own equations
    # with the out-of-band neighbours at the prolonged coarse solution (``band_level_setup``'s
    # right-hand side, recomputed rather than stored). Zero on an overhanging slot.
    n = wp.int32(wp.tid())
    g = band_coordinates(brick_coords, n)
    if not node_live(g, res):
        out_r[n] = 0.0
        return
    ghosts = band_ghost_sum(brick_map, nbk, res, coarse_map, coarse, nbk_c, res_c, g[0], g[1], g[2])
    out_r[n] = (
        b[n]
        + lap * ghosts[0]
        - band_row(brick_coords, brick_map, nbk, res, lap, weights, screen, x, n)
    )


@wp.func
def level_coordinates(brick_coords: wp.array[wp.vec3i], res: wp.int32, n: wp.int32) -> wp.vec3i:
    # Lattice node of storage index ``n`` on a level that is a band (``brick_coords`` non-empty)
    # or the dense ``res**3`` grid.
    if brick_coords.shape[0] > 0:
        return band_coordinates(brick_coords, n)
    return unravel_cube(n, res)


@wp.func
def fas_covered(
    fine_map: wp.array[wp.int32], nbk_f: wp.int32, res_f: wp.int32, g: wp.vec3i
) -> wp.bool:
    # Whether coarse node ``g``'s whole restriction footprint -- the fine nodes ``2 g + d``,
    # ``d`` in ``{-1, 0, 1}^3``, that are on the lattice -- is in the fine band, so the residual it
    # restricts and the value it injects are both the fine level's own.
    for di in range(-1, 2):
        a = 2 * g[0] + di
        if a >= 0 and a < res_f:
            for dj in range(-1, 2):
                c = 2 * g[1] + dj
                if c >= 0 and c < res_f:
                    for dk in range(-1, 2):
                        e = 2 * g[2] + dk
                        if e >= 0 and e < res_f:
                            if band_node(fine_map, nbk_f, a, c, e) < 0:
                                return False
    return True


@wp.kernel
def fas_inject(
    coarse_coords: wp.array[wp.vec3i],
    res_c: wp.int32,
    fine_map: wp.array[wp.int32],
    nbk_f: wp.int32,
    res_f: wp.int32,
    fine_x: wp.array[wp.float32],
    coarse_x: wp.array[wp.float32],
    out_previous: wp.array[wp.float32],
) -> None:
    # The FAS cycle's coarse start: every covered coarse node (``fas_covered``) takes the fine
    # solution at its coincident node, in place; ``out_previous`` keeps the result, against which
    # the coarse solve's change is later prolonged as the fine correction. The coarse level is a
    # band (``coarse_coords``) or the dense ``res_c**3`` grid.
    n = wp.int32(wp.tid())
    g = level_coordinates(coarse_coords, res_c, n)
    value = coarse_x[n]
    if node_live(g, res_c):
        if fas_covered(fine_map, nbk_f, res_f, g):
            value = fine_x[band_node(fine_map, nbk_f, 2 * g[0], 2 * g[1], 2 * g[2])]
            coarse_x[n] = value
    out_previous[n] = value


@wp.kernel
def fas_rhs(
    coarse_coords: wp.array[wp.vec3i],
    coarse_map: wp.array[wp.int32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    lap_c: wp.float32,
    weights_c: wp.array[wp.float32],
    screen: wp.float32,
    data_c: wp.array[wp.float32],
    previous: wp.array[wp.float32],
    fine_map: wp.array[wp.int32],
    nbk_f: wp.int32,
    res_f: wp.int32,
    fine_r: wp.array[wp.float32],
    scale: wp.float32,
    out_rhs: wp.array[wp.float32],
) -> None:
    # The tau-corrected coarse right-hand side, times ``scale``: ``A_c x~ + P^T r_f`` at a covered
    # node (``x~`` the injected start ``fas_inject`` kept, ``r_f`` the fine composite residual),
    # which is ``P^T b_f`` plus the tau correction ``A_c x~ - P^T A_f x_f``, and the level's own
    # data ``data_c`` elsewhere. ``A_c`` is the band row or, on the dense base, the grid row.
    n = wp.int32(wp.tid())
    g = level_coordinates(coarse_coords, res_c, n)
    value = wp.float32(0.0)
    if node_live(g, res_c):
        value = data_c[n]
        if fas_covered(fine_map, nbk_f, res_f, g):
            row = wp.float32(0.0)
            if coarse_coords.shape[0] > 0:
                row = band_row(
                    coarse_coords, coarse_map, nbk_c, res_c, lap_c, weights_c, screen, previous, n
                )
            else:
                row = screened_laplacian_row(
                    lap_c, previous, weights_c, screen, res_c, g[0], g[1], g[2]
                )
            restricted = wp.float32(0.0)
            for di in range(-1, 2):
                a = 2 * g[0] + di
                if a >= 0 and a < res_f:
                    for dj in range(-1, 2):
                        c = 2 * g[1] + dj
                        if c >= 0 and c < res_f:
                            for dk in range(-1, 2):
                                e = 2 * g[2] + dk
                                if e >= 0 and e < res_f:
                                    # ``P^T``'s weight: a half per axis the offset is odd on.
                                    weight = wp.float32(
                                        (2 - wp.abs(di)) * (2 - wp.abs(dj)) * (2 - wp.abs(dk))
                                    )
                                    restricted += (
                                        0.125 * weight * fine_r[band_node(fine_map, nbk_f, a, c, e)]
                                    )
            value = row + restricted
    out_rhs[n] = scale * value


# A band level's Jacobi-preconditioned conjugate gradient (``reconstruction._solve_band_level``)
# keeps three vectors, ``x``, ``p`` and ``u = D^-1 r``: ``r`` is ``D u``, and the diagonal is formed
# where it is used, from the node's degree and weight. A round then moves eight streams of the band
# where the shared ``cg_matvec_dots`` / ``cg_update`` pair moved sixteen (0.45x at depth 10, both
# bound by the bytes). Its scalars are laid out as the dense solve's (``POISSON_CG_*``), the blocks'
# shares three sums a block: ``||b||^2``, ``gamma = r.u`` and ``r.r`` in the first launch, ``u.Au``
# in the direction's, ``r.r`` and ``gamma`` in the step's.
_vec8 = wp.types.vector(length=8, dtype=wp.float32)

# Cells of ``2**3`` nodes a brick holds, a thread each: a cell shares most of its neighbours, 4
# reads a node against 7 (``kernels/reconstruction.poisson_cell_node``).
BRICK_CELLS = 64


@wp.kernel
def band_brick_neighbors(
    brick_coords: wp.array[wp.vec3i],
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    out_neighbors: wp.array[wp.int32],
) -> None:
    # Each stored brick's six neighbours' slots, ``-1`` off the band or the lattice, in the order
    # ``-x, +x, -y, +y, -z, +z``.
    slot = wp.int32(wp.tid())
    brick = brick_coords[slot]
    for side in range(6):
        axis = side >> 1
        other = brick
        other[axis] = brick[axis] + 2 * (side & 1) - 1
        found = wp.int32(-1)
        if other[axis] >= 0 and other[axis] < nbk:
            found = brick_map[ravel_index(other[0], other[1], other[2], nbk, nbk)]
        out_neighbors[6 * slot + side] = found


@wp.func
def band_face_start(
    neighbors: wp.array[wp.int32],
    brick: wp.int32,
    side: wp.int32,
    crosses: wp.bool,
    inside: wp.int32,
    local: wp.int32,
) -> wp.int32:
    # Storage index of the first node of a cell's outer face: ``inside`` within the brick, the local
    # index ``local`` of the neighbour brick when the face ``crosses`` into it, ``-1`` off the band.
    if not crosses:
        return inside
    slot = neighbors[6 * brick + side]
    return wp.where(slot >= 0, slot * BRICK_NODES + local, -1)


@wp.func
def band_face_value(
    x: wp.array[wp.float32], start: wp.int32, step: wp.int32, own: wp.int32
) -> wp.float32:
    # ``x`` at an outer face's node, zero off the band; read branch-free, at ``own`` for a missing
    # one, so that a cell's loads issue together.
    value = x[wp.where(start >= 0, start + step, own)]
    return wp.where(start >= 0, value, 0.0)


@wp.func
def band_cell_sums(
    neighbors: wp.array[wp.int32],
    x: wp.array[wp.float32],
    brick: wp.int32,
    ci: wp.int32,
    cj: wp.int32,
    ck: wp.int32,
):
    # ``x`` at a cell's eight nodes (``cube_corner_offset``'s order), and each one's neighbours'
    # sum with every out-of-band neighbour at zero. An overhanging slot holds zero, so the lattice's
    # own walls need no test here.
    start = brick * BRICK_NODES
    ni = 128 * ci
    nj = 16 * cj
    nk = 2 * ck
    own = start + ni + nj + nk
    x000 = x[own]
    x001 = x[own + 1]
    x010 = x[own + 8]
    x011 = x[own + 9]
    x100 = x[own + 64]
    x101 = x[own + 65]
    x110 = x[own + 72]
    x111 = x[own + 73]
    il = band_face_start(neighbors, brick, 0, ci == 0, own - 64, 448 + nj + nk)
    ih = band_face_start(neighbors, brick, 1, ci == 3, own + 128, nj + nk)
    jl = band_face_start(neighbors, brick, 2, cj == 0, own - 8, ni + 56 + nk)
    jh = band_face_start(neighbors, brick, 3, cj == 3, own + 16, ni + nk)
    kl = band_face_start(neighbors, brick, 4, ck == 0, own - 1, ni + nj + 7)
    kh = band_face_start(neighbors, brick, 5, ck == 3, own + 2, ni + nj)
    sums = _vec8(
        x100 + x010 + x001
        + band_face_value(x, il, 0, own) + band_face_value(x, jl, 0, own)
        + band_face_value(x, kl, 0, own),
        x101 + x011 + x000
        + band_face_value(x, il, 1, own) + band_face_value(x, jl, 1, own)
        + band_face_value(x, kh, 0, own),
        x110 + x000 + x011
        + band_face_value(x, il, 8, own) + band_face_value(x, jh, 0, own)
        + band_face_value(x, kl, 8, own),
        x111 + x001 + x010
        + band_face_value(x, il, 9, own) + band_face_value(x, jh, 1, own)
        + band_face_value(x, kh, 8, own),
        x000 + x110 + x101
        + band_face_value(x, ih, 0, own) + band_face_value(x, jl, 64, own)
        + band_face_value(x, kl, 64, own),
        x001 + x111 + x100
        + band_face_value(x, ih, 1, own) + band_face_value(x, jl, 65, own)
        + band_face_value(x, kh, 64, own),
        x010 + x100 + x111
        + band_face_value(x, ih, 8, own) + band_face_value(x, jh, 64, own)
        + band_face_value(x, kl, 72, own),
        x011 + x101 + x110
        + band_face_value(x, ih, 9, own) + band_face_value(x, jh, 65, own)
        + band_face_value(x, kh, 72, own),
    )  # fmt: skip
    return own, _vec8(x000, x001, x010, x011, x100, x101, x110, x111), sums


@wp.func
def band_corner_step(corner: wp.int32) -> wp.int32:
    # A cell's ``corner``-th node past its first, in storage.
    return 64 * (corner >> 2) + 8 * ((corner >> 1) & 1) + (corner & 1)


@wp.func
def band_cell_weighted(marks: wp.array[wp.int32], cell: wp.int32) -> wp.bool:
    # Whether a node of the band's ``cell`` has a nonzero weight (``embed_band_data``'s bits).
    return ((marks[cell >> 5] >> (cell & 31)) & 1) != 0


@wp.func
def band_cg_stage(
    blk: wp.int32, t: wp.int32, blocks: wp.int32, local: wp.vec3, dots: wp.array[wp.float64]
) -> wp.int32:
    # ``poisson_cg_stage`` for three sums a block; non-zero, in every lane, for the last block.
    total = block_sum(local)
    if t == 0:
        dots[POISSON_CG_HEAD + blocks + blk] = wp.float64(total[1])
        dots[POISSON_CG_HEAD + 2 * blocks + blk] = wp.float64(total[2])
    return stage_block_value(
        t, wp.float64(total[0]), dots, POISSON_CG_HEAD + blk, POISSON_CG_TICKET, blocks, last_ticket
    )


@wp.func
def band_cg_total(
    t: wp.int32, blocks: wp.int32, term: wp.int32, dots: wp.array[wp.float64]
) -> wp.float64:
    # The last block's sum of every block's ``term``-th share.
    return fold_block_values(t, dots, POISSON_CG_HEAD + term * blocks, 1, blocks, wp.float64(0.0))


@wp.func
def band_cg_node(
    brick: wp.vec3i, ci: wp.int32, cj: wp.int32, ck: wp.int32, corner: wp.int32
) -> wp.vec3i:
    # Lattice node of a cell's ``corner``-th slot.
    return poisson_cell_node(4 * brick + wp.vec3i(ci, cj, ck), corner)


@wp.kernel
def band_cg_initial(
    blocks: wp.int32,
    cells: wp.int32,
    maxiter: wp.int32,
    tol_sq: wp.float64,
    brick_coords: wp.array[wp.vec3i],
    neighbors: wp.array[wp.int32],
    marks: wp.array[wp.int32],
    res: wp.int32,
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    x: wp.array[wp.float32],
    u: wp.array[wp.float32],
    out_dots: wp.array[wp.float64],
    out_state: wp.array[wp.int32],
) -> None:
    # ``u = D^-1 (b - A x)`` over ``b``, which arrives in ``u``, and the recurrence's seeds: the
    # threshold, ``gamma`` with a ``beta`` of zero, and the loop state, whose condition is the first
    # residual's test.
    blk, t = wp.tid()
    walk = poisson_cell_range(blk, t, blocks, cells)
    acc = wp.vec3(0.0, 0.0, 0.0)
    for c in range(walk[0], walk[1], walk[2]):
        slot = c // BRICK_CELLS
        ci, cj, ck = unravel_index(c % BRICK_CELLS, 4, 4)
        brick = brick_coords[slot]
        own, values, sums = band_cell_sums(neighbors, x, slot, ci, cj, ck)
        weighted = band_cell_weighted(marks, c)
        for corner in range(8):
            g = band_cg_node(brick, ci, cj, ck, corner)
            if node_live(g, res):
                n = own + band_corner_step(corner)
                weight = wp.float32(0.0)
                if weighted:
                    weight = weights[n]
                deg = poisson_neighbor_degree(g[0], g[1], g[2], res)
                b = u[n]
                r = b - screened_row_value(lap, deg, sums[corner], screen, weight, values[corner])
                scaled = r / screened_laplacian_diagonal(lap, weight, screen, res, g[0], g[1], g[2])
                u[n] = scaled
                acc += wp.vec3(b * b, r * scaled, r * r)
    if band_cg_stage(blk, t, blocks, acc, out_dots) != 0:
        b_sq = band_cg_total(t, blocks, 0, out_dots)
        gamma = band_cg_total(t, blocks, 1, out_dots)
        residual = band_cg_total(t, blocks, 2, out_dots)
        if t == 0:
            threshold = cg_threshold(tol_sq, wp.float64(0.0), b_sq)
            out_dots[POISSON_CG_TICKET] = wp.float64(0.0)
            out_dots[POISSON_CG_THRESHOLD] = threshold
            out_dots[POISSON_CG_RESIDUAL] = residual
            out_dots[POISSON_CG_GAMMA] = gamma
            out_dots[POISSON_CG_ALPHA] = wp.float64(1.0)
            out_dots[POISSON_CG_BETA] = wp.float64(0.0)
            out_state[LOOP_ROUND] = 0
            out_state[LOOP_CONDITION] = wp.where(residual > threshold and maxiter > 0, 1, 0)


@wp.func
def band_cg_direction_block(
    blk: wp.int32,
    t: wp.int32,
    blocks: wp.int32,
    cells: wp.int32,
    brick_coords: wp.array[wp.vec3i],
    neighbors: wp.array[wp.int32],
    marks: wp.array[wp.int32],
    res: wp.int32,
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    u: wp.array[wp.float32],
    p: wp.array[wp.float32],
    dots: wp.array[wp.float64],
) -> None:
    # Block ``blk`` of ``band_cg_direction``, lane ``t``. Block-collective.
    beta = wp.float32(dots[POISSON_CG_BETA])
    walk = poisson_cell_range(blk, t, blocks, cells)
    acc = wp.float32(0.0)
    for c in range(walk[0], walk[1], walk[2]):
        slot = c // BRICK_CELLS
        ci, cj, ck = unravel_index(c % BRICK_CELLS, 4, 4)
        brick = brick_coords[slot]
        own, values, sums = band_cell_sums(neighbors, u, slot, ci, cj, ck)
        weighted = band_cell_weighted(marks, c)
        for corner in range(8):
            g = band_cg_node(brick, ci, cj, ck, corner)
            n = own + band_corner_step(corner)
            value = values[corner]
            if node_live(g, res):
                weight = wp.float32(0.0)
                if weighted:
                    weight = weights[n]
                deg = poisson_neighbor_degree(g[0], g[1], g[2], res)
                acc += value * screened_row_value(lap, deg, sums[corner], screen, weight, value)
            # ``p`` holds nothing before the first round, whose ``beta`` is zero.
            p[n] = wp.where(beta != 0.0, value + beta * p[n], value)
    if band_cg_stage(blk, t, blocks, wp.vec3(acc, 0.0, 0.0), dots) != 0:
        delta = band_cg_total(t, blocks, 0, dots)
        if t == 0:
            gamma = dots[POISSON_CG_GAMMA]
            curvature = delta - dots[POISSON_CG_BETA] * gamma / dots[POISSON_CG_ALPHA]
            dots[POISSON_CG_TICKET] = wp.float64(0.0)
            # At the round-off floor no step is taken (``cg_step_scalars``).
            dots[POISSON_CG_ALPHA] = wp.where(
                curvature != wp.float64(0.0), gamma / curvature, wp.float64(0.0)
            )


@wp.kernel
def band_cg_direction(
    blocks: wp.int32,
    cells: wp.int32,
    brick_coords: wp.array[wp.vec3i],
    neighbors: wp.array[wp.int32],
    marks: wp.array[wp.int32],
    res: wp.int32,
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    u: wp.array[wp.float32],
    p: wp.array[wp.float32],
    dots: wp.array[wp.float64],
) -> None:
    # A round's first half on a band level, ``kernels/reconstruction.poisson_cg_direction``'s with
    # the band's cells: ``p = u + beta p``, and ``alpha`` from ``u.Au``.
    blk, t = wp.tid()
    band_cg_direction_block(
        blk, t, blocks, cells, brick_coords, neighbors, marks, res, lap, weights, screen, u, p, dots
    )


@wp.func
def band_cg_step_block(
    blk: wp.int32,
    t: wp.int32,
    blocks: wp.int32,
    cells: wp.int32,
    maxiter: wp.int32,
    brick_coords: wp.array[wp.vec3i],
    neighbors: wp.array[wp.int32],
    marks: wp.array[wp.int32],
    res: wp.int32,
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    p: wp.array[wp.float32],
    x: wp.array[wp.float32],
    u: wp.array[wp.float32],
    dots: wp.array[wp.float64],
    state: wp.array[wp.int32],
) -> None:
    # Block ``blk`` of ``band_cg_step``, lane ``t``. Block-collective.
    alpha = wp.float32(dots[POISSON_CG_ALPHA])
    walk = poisson_cell_range(blk, t, blocks, cells)
    acc = wp.vec3(0.0, 0.0, 0.0)
    for c in range(walk[0], walk[1], walk[2]):
        slot = c // BRICK_CELLS
        ci, cj, ck = unravel_index(c % BRICK_CELLS, 4, 4)
        brick = brick_coords[slot]
        own, values, sums = band_cell_sums(neighbors, p, slot, ci, cj, ck)
        weighted = band_cell_weighted(marks, c)
        for corner in range(8):
            g = band_cg_node(brick, ci, cj, ck, corner)
            if node_live(g, res):
                n = own + band_corner_step(corner)
                weight = wp.float32(0.0)
                if weighted:
                    weight = weights[n]
                deg = poisson_neighbor_degree(g[0], g[1], g[2], res)
                row = screened_row_value(lap, deg, sums[corner], screen, weight, values[corner])
                diagonal = screened_laplacian_diagonal(lap, weight, screen, res, g[0], g[1], g[2])
                x[n] += alpha * values[corner]
                scaled = u[n] - alpha * row / diagonal
                u[n] = scaled
                r = diagonal * scaled
                acc += wp.vec3(r * r, r * scaled, 0.0)
    if band_cg_stage(blk, t, blocks, acc, dots) != 0:
        residual = band_cg_total(t, blocks, 0, dots)
        gamma = band_cg_total(t, blocks, 1, dots)
        if t == 0:
            dots[POISSON_CG_TICKET] = wp.float64(0.0)
            dots[POISSON_CG_RESIDUAL] = residual
            dots[POISSON_CG_BETA] = gamma / dots[POISSON_CG_GAMMA]
            dots[POISSON_CG_GAMMA] = gamma
            rounds = state[LOOP_ROUND] + 1
            state[LOOP_ROUND] = rounds
            stepped = dots[POISSON_CG_ALPHA] != wp.float64(0.0)
            # A NaN residual fails the test and stops the loop, as ``cg_step_scalars`` has it.
            going = stepped and rounds < maxiter and residual > dots[POISSON_CG_THRESHOLD]
            state[LOOP_CONDITION] = wp.where(going, 1, 0)


@wp.kernel
def band_cg_step(
    blocks: wp.int32,
    cells: wp.int32,
    maxiter: wp.int32,
    brick_coords: wp.array[wp.vec3i],
    neighbors: wp.array[wp.int32],
    marks: wp.array[wp.int32],
    res: wp.int32,
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    p: wp.array[wp.float32],
    x: wp.array[wp.float32],
    u: wp.array[wp.float32],
    dots: wp.array[wp.float64],
    state: wp.array[wp.int32],
) -> None:
    # A round's second half: ``x += alpha p``, ``u -= alpha D^-1 A p`` with ``A p`` formed where it
    # is used, and the next round's ``beta`` with the residual's test.
    blk, t = wp.tid()
    band_cg_step_block(
        blk, t, blocks, cells, maxiter, brick_coords, neighbors, marks, res, lap, weights, screen,
        p, x, u, dots, state,
    )  # fmt: skip


@wp.kernel
def band_cg_rounds_serial(
    blocks: wp.int32,
    cells: wp.int32,
    maxiter: wp.int32,
    brick_coords: wp.array[wp.vec3i],
    neighbors: wp.array[wp.int32],
    marks: wp.array[wp.int32],
    res: wp.int32,
    lap: wp.float32,
    weights: wp.array[wp.float32],
    screen: wp.float32,
    p: wp.array[wp.float32],
    x: wp.array[wp.float32],
    u: wp.array[wp.float32],
    dots: wp.array[wp.float64],
    state: wp.array[wp.int32],
) -> None:
    # Every round on the CPU device in one launch of one one-lane block, the launched loop to the
    # bit (``kernels/reconstruction.poisson_cg_rounds_serial``'s argument).
    while state[LOOP_CONDITION] != 0:
        for blk in range(blocks):
            band_cg_direction_block(
                blk, 0, blocks, cells, brick_coords, neighbors, marks, res, lap, weights, screen,
                u, p, dots,
            )  # fmt: skip
        for blk in range(blocks):
            band_cg_step_block(
                blk, 0, blocks, cells, maxiter, brick_coords, neighbors, marks, res, lap, weights,
                screen, p, x, u, dots, state,
            )  # fmt: skip


# ---------------------------------------------------------------------------------------------
# Iso-value and extraction on the composite field
# ---------------------------------------------------------------------------------------------


@wp.func
def band_sample_at_point(
    point: wp.vec3,
    lower: wp.vec3,
    inv_cell: wp.float32,
    res: wp.int32,
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    x: wp.array[wp.float32],
) -> wp.float32:
    # The finest band's solution at a sample, trilinearly: ``poisson_sample_grid``'s cell and
    # evaluation on the band (``band_cell_sample``); every corner is in the band
    # (``mark_sample_bricks``).
    base, next_corner, fractions = trilinear_cell(
        (point - lower) * inv_cell, wp.vec3i(res, res, res)
    )
    return band_cell_sample(brick_map, nbk, x, base, next_corner, fractions)[0]


@wp.kernel
def band_sample(
    points: wp.array[wp.vec3],
    lower: wp.vec3,
    inv_cell: wp.float32,
    res: wp.int32,
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    x: wp.array[wp.float32],
    out_values: wp.array[wp.float32],
) -> None:
    # ``band_sample_at_point`` at every sample, for the confidence-weighted iso-value; the uniform
    # one sums it without storing it (``BAND_SAMPLE_SUM``).
    s = wp.int32(wp.tid())
    out_values[s] = band_sample_at_point(points[s], lower, inv_cell, res, brick_map, nbk, x)


@wp.struct
class BandSampleTerms:
    """The samples and the finest band ``BAND_SAMPLE_SUM`` sums ``band_sample_at_point`` over."""

    n: wp.int32
    points: wp.array[wp.vec3]
    lower: wp.vec3
    inv_cell: wp.float32
    res: wp.int32
    brick_map: wp.array[wp.int32]
    nbk: wp.int32
    x: wp.array[wp.float32]


@wp.func
def band_sample_term(local: wp.int32, offset: wp.int32, terms: BandSampleTerms) -> wp.float32:
    # The finest band at sample ``offset + local``, the term of the band iso-value's mean.
    return band_sample_at_point(
        terms.points[offset + local],
        terms.lower,
        terms.inv_cell,
        terms.res,
        terms.brick_map,
        terms.nbk,
        terms.x,
    )


# The uniform band iso-value's sum, bit for bit ``reduce.sum`` of what ``band_sample`` writes.
BAND_SAMPLE_SUM = term_sum_1d(
    band_sample_term,
    BandSampleTerms,
    "poisson_band_sample_sum",
    module_options=NVRTC12_STRUCT_TERM_OPTIONS,
)


@wp.func
def composite_value(
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    x: wp.array[wp.float32],
    coarse_map: wp.array[wp.int32],
    coarse: wp.array[wp.float32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
) -> wp.float32:
    # The finest level's field at node ``(i, j, k)``: its band value, or the prolonged coarse
    # solution off the band -- the same value the band's Dirichlet ghosts held, so the field is
    # continuous across the band boundary.
    idx = band_node(brick_map, nbk, i, j, k)
    if idx >= 0:
        return x[idx]
    return band_prolong(coarse_map, coarse, nbk_c, res_c, i, j, k)[0]


@wp.func
def composite_edge_crosses(
    brick_map: wp.array[wp.int32],
    nbk: wp.int32,
    x: wp.array[wp.float32],
    coarse_map: wp.array[wp.int32],
    coarse: wp.array[wp.float32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    res: wp.int32,
    iso: wp.float32,
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
    axis: wp.int32,
) -> wp.int32:
    # ``kernels/levelset.mc_edge_crosses`` on the composite field.
    io = i + wp.where(axis == 0, 1, 0)
    jo = j + wp.where(axis == 1, 1, 0)
    ko = k + wp.where(axis == 2, 1, 0)
    if io >= res or jo >= res or ko >= res:
        return 0
    return mc_values_cross(
        composite_value(brick_map, nbk, x, coarse_map, coarse, nbk_c, res_c, i, j, k),
        composite_value(brick_map, nbk, x, coarse_map, coarse, nbk_c, res_c, io, jo, ko),
        iso,
    )


@wp.func
def composite_cell(
    nbk: wp.int32,
    brick_map: wp.array[wp.int32],
    x: wp.array[wp.float32],
    coarse_map: wp.array[wp.int32],
    coarse: wp.array[wp.float32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    res: wp.int32,
    iso: wp.float32,
    table: wp.array[wp.int32],
    g: wp.vec3i,
) -> wp.vec2i:
    # ``(first table slot, triangle count)`` of the cell whose lower node is ``g``.
    if g[0] + 1 >= res or g[1] + 1 >= res or g[2] + 1 >= res:
        return wp.vec2i(0, 0)
    code = wp.int32(0)
    for c in range(8):
        value = composite_value(
            brick_map,
            nbk,
            x,
            coarse_map,
            coarse,
            nbk_c,
            res_c,
            g[0] + wp.static(MC_CORNERS[c][0]),
            g[1] + wp.static(MC_CORNERS[c][1]),
            g[2] + wp.static(MC_CORNERS[c][2]),
        )
        code = mc_case_corner(code, value, iso, wp.static(1 << c))
    code = mc_case_final(code)
    start = table[code]
    return wp.vec2i(start, (table[code + 1] - start) // 3)


@wp.func
def composite_cell_owned(extract_map: wp.array[wp.int32], nbk: wp.int32, g: wp.vec3i) -> wp.bool:
    # Whether every node owning one of a cell's edges -- each corner but the far one -- is in the
    # extraction band: an edge's vertex slot belongs to its owner.
    for c in range(8):
        # Corner 6 is ``(1, 1, 1)``, the one corner that owns none of the cell's edges.
        if c != 6:
            i = (g[0] + wp.static(MC_CORNERS[c][0])) >> BRICK_SHIFT
            j = (g[1] + wp.static(MC_CORNERS[c][1])) >> BRICK_SHIFT
            k = (g[2] + wp.static(MC_CORNERS[c][2])) >> BRICK_SHIFT
            if extract_map[ravel_index(i, j, k, nbk, nbk)] == -1:
                return False
    return True


@wp.kernel
def band_mark_crossed_bricks(
    extract_coords: wp.array[wp.vec3i],
    nbk: wp.int32,
    brick_map: wp.array[wp.int32],
    x: wp.array[wp.float32],
    coarse_map: wp.array[wp.int32],
    coarse: wp.array[wp.float32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    res: wp.int32,
    iso: wp.float32,
    out_flags: wp.array[wp.int32],
) -> None:
    # Flags (zeroed by the caller) the extraction bricks holding a crossing edge or cell: the ones
    # whose nodes, with the layer past each upper face, do not all lie on their first node's side. A
    # thread a cell of ``2**3`` nodes, one past an upper face taking that layer too.
    slot, ci, cj, ck = wp.tid()
    brick = extract_coords[slot]
    base = wp.vec3i(brick[0] << BRICK_SHIFT, brick[1] << BRICK_SHIFT, brick[2] << BRICK_SHIFT)
    side = mc_side(
        composite_value(
            brick_map, nbk, x, coarse_map, coarse, nbk_c, res_c, base[0], base[1], base[2]
        ),
        iso,
    )
    crossed = wp.bool(False)
    for di in range(wp.where(ci == 3, 3, 2)):
        for dj in range(wp.where(cj == 3, 3, 2)):
            for dk in range(wp.where(ck == 3, 3, 2)):
                g = base + wp.vec3i(2 * ci + di, 2 * cj + dj, 2 * ck + dk)
                if node_live(g, res):
                    value = composite_value(
                        brick_map, nbk, x, coarse_map, coarse, nbk_c, res_c, g[0], g[1], g[2]
                    )
                    if mc_side(value, iso) != side:
                        crossed = True
    # The first brick is always kept: the counts' launch also carries the diagnostics.
    if crossed or slot == 0:
        out_flags[slot] = 1


@wp.kernel
def band_compact_crossed_bricks(
    ranks: wp.array[wp.int32],
    extract_coords: wp.array[wp.vec3i],
    nbk: wp.int32,
    out_extract_map: wp.array[wp.int32],
    out_coords: wp.array[wp.vec3i],
) -> None:
    # The crossed bricks (their flags scanned inclusively in place) in the extraction band's order,
    # and its map rewritten to their slots, ``-2`` for a brick of the band nothing crosses.
    slot = wp.int32(wp.tid())
    rank = ranks[slot]
    previous = wp.int32(0)
    if slot > 0:
        previous = ranks[slot - 1]
    brick = extract_coords[slot]
    target = ravel_index(brick[0], brick[1], brick[2], nbk, nbk)
    if rank == previous:
        out_extract_map[target] = -2
        return
    out_extract_map[target] = rank - 1
    out_coords[rank - 1] = brick


@wp.kernel
def band_marching_cubes_counts(
    extract_coords: wp.array[wp.vec3i],
    extract_map: wp.array[wp.int32],
    nbk: wp.int32,
    brick_map: wp.array[wp.int32],
    x: wp.array[wp.float32],
    coarse_map: wp.array[wp.int32],
    coarse: wp.array[wp.float32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    res: wp.int32,
    iso: wp.float32,
    table: wp.array[wp.int32],
    missing: wp.array[wp.int32],
    out_counts: wp.array[wp.vec2i],
    out_diagnostics: wp.array[wp.vec2i],
) -> None:
    # ``kernels/levelset.marching_cubes_counts`` over the nodes of the extraction band's crossed
    # bricks (``extract_coords``) on the composite field: each node's crossing edges and its cell's
    # triangles, into one ``vec2i``.
    # ``out_diagnostics[0]`` (zeroed by the caller, the slot after the scanned counts) receives
    # ``(missing, skipped)``: the band builds' ``missing[0]``, copied by node 0, and the crossing
    # cells this band could not own, so the caller reads both with the scan's totals.
    n = wp.int32(wp.tid())
    if n == 0:
        wp.atomic_add(out_diagnostics, 0, wp.vec2i(missing[0], 0))
    g = band_coordinates(extract_coords, n)
    if not node_live(g, res):
        out_counts[n] = wp.vec2i(0, 0)
        return
    vertices = wp.int32(0)
    for axis in range(3):
        vertices += composite_edge_crosses(
            brick_map, nbk, x, coarse_map, coarse, nbk_c, res_c, res, iso, g[0], g[1], g[2], axis
        )
    cell = composite_cell(nbk, brick_map, x, coarse_map, coarse, nbk_c, res_c, res, iso, table, g)
    triangles = cell[1]
    if triangles != 0 and not composite_cell_owned(extract_map, nbk, g):
        triangles = 0
        wp.atomic_add(out_diagnostics, 0, wp.vec2i(0, 1))
    out_counts[n] = wp.vec2i(vertices, triangles)


@wp.kernel
def band_marching_cubes_emit(
    extract_coords: wp.array[wp.vec3i],
    extract_map: wp.array[wp.int32],
    nbk: wp.int32,
    brick_map: wp.array[wp.int32],
    x: wp.array[wp.float32],
    coarse_map: wp.array[wp.int32],
    coarse: wp.array[wp.float32],
    nbk_c: wp.int32,
    res_c: wp.int32,
    res: wp.int32,
    iso: wp.float32,
    lower: wp.vec3,
    delta: wp.vec3,
    margin: wp.float32,
    table: wp.array[wp.int32],
    offsets: wp.array[wp.vec2i],
    out_vertices: wp.array[wp.vec3],
    out_faces: wp.array[wp.int32],
) -> None:
    # ``kernels/levelset.marching_cubes_emit`` over the crossed bricks: the same vertex arithmetic
    # (``mc_edge_vertex``) and face numbering, with an edge's vertex found through its owner node's
    # crossed-brick slot. A node's triangle count is its scanned one, zero for a cell the counts
    # pass could not own.
    n = wp.int32(wp.tid())
    if not mc_node_emits(offsets, n):
        return
    g = band_coordinates(extract_coords, n)
    ends = offsets[n]
    here = composite_value(brick_map, nbk, x, coarse_map, coarse, nbk_c, res_c, g[0], g[1], g[2])
    crossing = wp.vec3i(0, 0, 0)
    for axis in range(3):
        crossing[axis] = composite_edge_crosses(
            brick_map, nbk, x, coarse_map, coarse, nbk_c, res_c, res, iso, g[0], g[1], g[2], axis
        )
    slot = ends[0] - (crossing[0] + crossing[1] + crossing[2])
    for axis in range(3):
        if crossing[axis] != 0:
            there = composite_value(
                brick_map,
                nbk,
                x,
                coarse_map,
                coarse,
                nbk_c,
                res_c,
                g[0] + wp.where(axis == 0, 1, 0),
                g[1] + wp.where(axis == 1, 1, 0),
                g[2] + wp.where(axis == 2, 1, 0),
            )
            out_vertices[slot] = mc_edge_vertex(
                lower, delta, g[0], g[1], g[2], axis, here, there, iso, margin
            )
            slot += 1
    first_face = wp.int32(0)
    if n > 0:
        first_face = offsets[n - 1][1]
    cell = composite_cell(nbk, brick_map, x, coarse_map, coarse, nbk_c, res_c, res, iso, table, g)
    for tri in range(ends[1] - first_face):
        for s in range(3):
            edge = mc_triangle_edge(table, cell[0] + 3 * tri + s)
            oi = g[0] + edge[0]
            oj = g[1] + edge[1]
            ok = g[2] + edge[2]
            axis = edge[3]
            vertex = wp.int32(-1)
            if (
                composite_edge_crosses(
                    brick_map, nbk, x, coarse_map, coarse, nbk_c, res_c, res, iso, oi, oj, ok, axis
                )
                != 0
            ):
                vertex = offsets[band_node(extract_map, nbk, oi, oj, ok)][0] - 1
                for higher in range(axis + 1, 3):
                    vertex -= composite_edge_crosses(
                        brick_map,
                        nbk,
                        x,
                        coarse_map,
                        coarse,
                        nbk_c,
                        res_c,
                        res,
                        iso,
                        oi,
                        oj,
                        ok,
                        higher,
                    )
            out_faces[3 * (first_face + tri) + s] = vertex


@wp.kernel
def embed_band_data(
    brick_coords: wp.array[wp.vec3i],
    res: wp.int32,
    b: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    target_map: wp.array[wp.int32],
    nbk: wp.int32,
    out_b: wp.array[wp.float32],
    out_weights: wp.array[wp.float32],
    out_marks: wp.array[wp.int32],
) -> None:
    # A level's data from the band it was first built on into a band containing it (the final
    # band adds the bricks the coarse surface crosses, where the data is zero): ``out_*`` are zeroed
    # by the caller and every source node lands on its own target slot. ``out_marks`` has a bit a
    # cell of ``2**3`` nodes, set where one of them has a weight (``band_cell_weighted``).
    n = wp.int32(wp.tid())
    g = band_coordinates(brick_coords, n)
    if not node_live(g, res):
        return
    idx = band_node(target_map, nbk, g[0], g[1], g[2])
    out_b[idx] = b[n]
    weight = weights[n]
    out_weights[idx] = weight
    if weight != 0.0:
        local = idx % BRICK_NODES
        cell = BRICK_CELLS * (idx // BRICK_NODES) + ravel_index(
            local >> 7, (local >> 4) & 3, (local >> 1) & 3, 4, 4
        )
        wp.atomic_or(out_marks, cell >> 5, 1 << (cell & 31))


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (TILE_1D,))


_declare_block_dims()
