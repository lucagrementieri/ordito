"""
Batched Jacobi-preconditioned conjugate gradient over the columns of one operator.

Drives every multi-column SPD solve in ``ordito/linalg.py`` -- ``harmonic`` / ``tutte`` /
``arap``'s global step, the implicit smoothers, the signed heat solve -- in place of
``warp.optim.linear.cg``'s iteration. It exists for one measured reason: ``replicated_operator``
attaches ``batch_offsets`` so the solve converges on its worst column, and that is exactly the input
for which Warp's ``TiledDot`` takes its **direct batched** reduction, one block per (column,
subproblem). Every lane of that one block then reduces ``n / tile_size`` entries serially, so the
dot costs *O(n)* where the unbatched tiled tree is flat -- and two dots run per iteration, which
made them roughly half of an iteration at a typical system size.

The reduction here is a real two-stage tree that stays per column, so the batching is kept and the
cost is not. The iteration is the Chronopoulos-Gear form (1989): the same iterates as CG in exact
arithmetic, with ``alpha`` recovered from ``r.u`` and ``w.u`` (``u = M^-1 r``, ``w = A u``) and
``s = A p`` carried by recurrence, so a round is one mat-vec that reduces all three of its dots
(``cg_matvec_dots``) and one update (``cg_update``) -- two launches, against standard CG's
mat-vec, ``p.Ap``, update and ``r.z`` with a finalize after each reduction. The Jacobi apply rides
in the update's register, and each block of the update folds the reductions' second stage itself.
Measured against the six-launch standard iteration on the same systems: a round costs ~13 us
against ~17 us replayed, the conditional-graph test being the largest single part of what is left,
with iteration counts equal or within a few rounds on the systems the suite and benchmarks solve.

**A block conjugate gradient (O'Leary 1980) sharing one Krylov subspace across exactly two columns
lived here and was removed.** It advanced both columns against one shared subspace, the scalar
``alpha`` / ``beta`` becoming 2x2 dense matrices solved fresh every iteration. It does cut the
iteration count on a uniform mesh, but its iteration costs more launches than this one's and on
an ill-conditioned system the count goes the other way -- see ``_cg_columns`` in
``ordito/linalg.py`` for the measurement that retired it.

**One launch a Jacobi round was built and declined (2026-11-09).** A ``cg_fused_round`` ran a
round's update and the next round's mat-vec with its dots as one launch on the fold layout: Warp
has no grid barrier, so each block formed every neighbour's next ``u`` where it read it, from the
neighbour's previous ``r``, ``w``, ``s`` and inverse diagonal and the scalars every block folds
alike, with ``r``, ``u``, ``w``, ``s``, the partials, the recurrence's scalars and the round
count double-buffered and the host alternating the sets a launch at a time. The iterates were
the two launches' own to the bit (heat geodesic, log map, extension, signed distance, transport,
implicit fairing on ``sphere_small``, ``saddle``, ``sphere_med``). It lost: a replayed graph
node costs about a microsecond, while the gather of four vectors an entry held a round at 14.6 us
of device time against the two launches' 12.4 on ``sphere_med`` (11.85 against 11.4 on
``sphere_small``). Whole calls, CUDA, new/old: ``extend_scalar`` 1.24x on ``sphere_med`` and
1.14x on ``bunny``, ``heat_geodesic`` 1.10x on ``sphere_med``, ``log_map`` 1.06-1.08x on
``sphere_small`` and ``saddle``; ``heat_signed_distance`` 0.93-0.95x on ``saddle`` and ``bunny``
only, which no size gate separates from the losses.
"""

from typing import Any

import warp as wp

from ordito.constants import TILE_1D
from ordito.kernels.algorithms.multigrid import chebyshev_polynomial_column, chebyshev_update
from ordito.kernels.array import (
    LOOP_CONDITION,
    LOOP_ROUND,
    OverloadTable,
    csr_row_long,
    declare_block_dims,
)
from ordito.kernels.linalg import csr_row_dot, jacobi_row
from ordito.kernels.reduce import (
    block_barrier,
    block_chunk_1d,
    block_max,
    block_sum,
    device_is_cpu,
    warp_ballot,
    warp_broadcast,
    warp_lane_rank,
    warp_lanes_sum_float32,
    warp_lowest_lane,
)

wp.set_module_options({"enable_backward": False})

# Lanes per block for both stages of the conjugate-gradient dot product. The partial stage gets one
# block per ``CG_TILE`` entries *of each column*, which is what makes its grid grow with the system
# instead of its serial depth; the finalize stage folds that column's partials with one more block.
# A host-side launch shape only: no kernel reads it.
CG_TILE = 256

# Blocks a launch of a long solve runs, over all of its columns (see ``cg_layout``): a column gets
# ``n_columns`` times fewer. Each block ends in a block-wide ``float64`` reduction of the round's
# three dots, and that, not the mat-vec, set the round's cost at one tile a block: on the
# Crouzeix-Raviart vector heat system (245 760 rows, 960 tiles) ``cg_matvec_dots`` took 2.4x the
# bare mat-vec, and two tiles a block made the whole round 0.61x. Sweeping rounds
# over powers of two of tiles a block (RTX 5090, 170 SMs), the fastest layout was the one nearest
# 512 blocks in total at every size from 82 k to 1.3 M rows, at one column and at three (three
# columns of 655 k rows: 161 blocks a column 0.70x the 321 a per-column target gives). Whole calls:
# ``heat_signed_distance`` 0.69-0.83x past 160 k vertices, both methods. The CPU, one lane a
# block, is flat across layouts. Re-probe at each upgrade (it tracks the SM count).
CG_CSR_TARGET_BLOCKS = 512


def cg_layout(
    n: int, fold_max_blocks: int, target_blocks: int = CG_CSR_TARGET_BLOCKS
) -> tuple[int, int, bool]:
    """
    Lay one column of ``n`` entries out as ``(span, blocks, fold)``.

    ``span`` is the entries a block covers, ``blocks`` the block count, and ``fold`` whether the
    round's update folds the dots itself.

    A column of up to ``fold_max_blocks`` tiles is launched one tile a block and folds; a longer
    one is launched at whole powers of two of tiles a block, the fewest that bring its block count
    to at most ``target_blocks``, and takes the ``cg_coefficients`` launch instead. The column
    pitch every vector is padded to is ``span * blocks``.
    """
    tile = int(CG_TILE)
    tiles = max((n + tile - 1) // tile, 1)
    if tiles <= fold_max_blocks:
        return tile, tiles, True
    per_block = 1
    while tiles > per_block * target_blocks:
        per_block *= 2
    span = per_block * tile
    return span, (n + span - 1) // span, False


@wp.func
def cg_initial_block(
    c: wp.int32,
    blk: wp.int32,
    t: wp.int32,
    n: wp.int32,
    stride: wp.int32,
    span: wp.int32,
    jacobi: wp.int32,
    copy_x: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: Any,
    rhs: Any,
    x: Any,
    inv_diag: Any,
    out_x: Any,
    out_r: Any,
    out_u: Any,
    out_p: Any,
    out_s: Any,
    out_partials: wp.array3d[wp.float64],
) -> None:
    # Block ``(c, blk)`` of ``cg_initial``, lane ``t``. Block-collective. A long row
    # (``array.csr_row_long``, a fan's hub) is left to the whole block after the lanes' pass, its
    # lanes striding the row's dot and the block summing it in a fixed tree, so a block without
    # one pays one reduction.
    acc = wp.float64(0.0)
    found = wp.int32(0)
    for k in range(t, span, wp.block_dim()):
        local = blk * span + k
        i = c * stride + local
        b = wp.float64(0.0)
        r = wp.float64(0.0)
        u = wp.float64(0.0)
        deferred = wp.bool(False)
        if local < n:
            b = wp.float64(rhs[c * n + local])
            if copy_x != 0:
                out_x[c * n + local] = x[c * n + local]
            if csr_row_long(offsets, local):
                found = 1
                deferred = wp.bool(True)
            else:
                r = b - wp.float64(csr_row_dot(local, c * n, offsets, columns, values, x))
                if jacobi != 0:
                    u = wp.float64(inv_diag[local]) * r
        if not deferred:
            out_r[i] = out_r.dtype(r)
            if jacobi != 0:
                out_u[i] = out_u.dtype(u)
        out_p[i] = out_p.dtype(0.0)
        out_s[i] = out_s.dtype(0.0)
        acc += b * b
    total = block_sum(acc)
    if t == 0:
        out_partials[0, c, blk] = total
    if block_sum(found) == 0:
        return
    for k in range(span):
        local = blk * span + k
        if local < n and csr_row_long(offsets, local):
            dot = wp.float64(0.0)
            for e in range(offsets[local] + t, offsets[local + 1], wp.block_dim()):
                dot += wp.float64(values[e]) * wp.float64(x[c * n + columns[e]])
            r = wp.float64(rhs[c * n + local]) - block_sum(dot)
            if t == 0:
                i = c * stride + local
                out_r[i] = out_r.dtype(r)
                if jacobi != 0:
                    out_u[i] = out_u.dtype(wp.float64(inv_diag[local]) * r)


@wp.kernel
def cg_initial(
    n: wp.int32,
    stride: wp.int32,
    span: wp.int32,
    jacobi: wp.int32,
    copy_x: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.Float],
    rhs: wp.array[wp.Float],
    x: wp.array[wp.Float],
    inv_diag: wp.array[wp.Float],
    out_x: wp.array[wp.Float],
    out_r: wp.array[wp.Float],
    out_u: wp.array[wp.Float],
    out_p: wp.array[wp.Float],
    out_s: wp.array[wp.Float],
    out_partials: wp.array3d[wp.float64],
) -> None:
    # Everything a solve computes before its first round that is per entry, in one launch tiled
    # over ``(n_columns, stride / CG_TILE)`` at ``block_dim=CG_TILE``: the warm-started residual
    # ``r = b - A x`` from the caller's ``b`` and ``x`` (both at pitch ``n``, into the solver's own
    # vectors at the padded pitch ``stride``), ``D^-1 r`` into ``out_u`` with ``jacobi`` set --
    # ``u`` under Jacobi, the Jacobi-Chebyshev polynomial's input under that polynomial, which then
    # writes ``u``; another preconditioner writes ``u`` in its own launches after this one --
    # ``p = s = 0``, and the first
    # stage of ``||b||^2`` into ``out_partials[0]``, which ``cg_seed`` folds into the tolerance. The
    # pad rows are written as zeros, which is what every reduction over them assumes. With
    # ``copy_x`` set the initial guess is read from the caller's ``x`` and copied into the solver's
    # own ``out_x`` (pitch ``n``) by the same pass, which a kept state's replayed graph then updates
    # -- the copy a separate ``wp.copy`` would otherwise make; unset, ``out_x`` is never touched and
    # may be ``None``. The lanes stride by ``wp.block_dim()`` for the CPU device.
    #
    # Generic over the vectors' storage precision (see ``cg_update``); the residual is formed and
    # the norm accumulated in ``float64``.
    c, blk, t = wp.tid()
    cg_initial_block(
        c, blk, t, n, stride, span, jacobi, copy_x, offsets, columns, values, rhs, x, inv_diag,
        out_x, out_r, out_u, out_p, out_s, out_partials,
    )  # fmt: skip


@wp.func
def cg_threshold(tol_sq: wp.float64, atol_sq: wp.float64, b_norm_sq: wp.float64) -> wp.float64:
    # A column's squared stopping threshold, ``max(atol, tol * ||b||)^2`` -- ``warp.optim.linear``'s
    # convention, so the solvers here stop on the condition Warp's would.
    return wp.max(tol_sq * b_norm_sq, atol_sq)


@wp.func
def cg_seed_column(
    c: wp.int32,
    t: wp.int32,
    tol_sq: wp.float64,
    atol_sq: wp.float64,
    n_blocks: wp.int32,
    partials: wp.array3d[wp.float64],
    out_atol_sq: wp.array[wp.float64],
    out_gamma_new: wp.array[wp.float64],
    out_alpha_new: wp.array[wp.float64],
    out_iterations: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # Column ``c``'s block of ``cg_seed``, lane ``t``. Block-collective.
    acc = wp.float64(0.0)
    for k in range(t, n_blocks, wp.block_dim()):
        acc += partials[0, c, k]
    b_norm_sq = block_sum(acc)
    if t == 0:
        out_atol_sq[c] = cg_threshold(tol_sq, atol_sq, b_norm_sq)
        out_gamma_new[c] = wp.float64(wp.inf)
        out_alpha_new[c] = wp.float64(1.0)
        if c == 0:
            out_iterations[0] = 0
            out_state[LOOP_ROUND] = 0
            out_state[LOOP_CONDITION] = 1


@wp.kernel
def cg_seed(
    tol_sq: wp.float64,
    atol_sq: wp.float64,
    n_blocks: wp.int32,
    partials: wp.array3d[wp.float64],
    out_atol_sq: wp.array[wp.float64],
    out_gamma_new: wp.array[wp.float64],
    out_alpha_new: wp.array[wp.float64],
    out_iterations: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # Everything a solve sets before its first round, in one launch tiled over ``(n_columns,)``:
    # the per-column squared stopping threshold ``max(atol, tol * ||b_c||)^2`` -- matching
    # ``warp.optim.linear``'s convention so the two solvers stop on the same condition -- folded
    # from ``partials[0]``, where ``cg_initial`` has left ``||b_c||^2``'s first stage; the
    # recurrence's seeds, ``gamma = inf`` (so the first round's ``beta`` is zero) and
    # ``alpha = 1``, in the ``*_new`` slots the first ``cg_matvec_dots`` carries from; and the
    # round-loop state at ``[0, 1]`` with a zero count. A zero condition would run no rounds at
    # all, since ``wp.capture_while`` reads it first.
    #
    # The fold is ``cg_fold_column``'s for one quantity: the lanes stride the ``n_blocks`` live
    # partials by ``wp.block_dim()`` and ``block_sum`` folds them.
    c, t = wp.tid()
    cg_seed_column(
        c, t, tol_sq, atol_sq, n_blocks, partials, out_atol_sq, out_gamma_new, out_alpha_new,
        out_iterations, out_state,
    )  # fmt: skip


@wp.kernel
def scaled_diagonal_apply(
    n: wp.int32,
    stride: wp.int32,
    inv_diag: wp.array[wp.float64],
    factor: wp.float64,
    source: wp.array[wp.float64],
    out_destination: wp.array[wp.float64],
) -> None:
    # ``out = factor * D^-1 * source``, over every column of one operator at once.
    #
    # Two callers, which is why this one kernel carries the two extra arguments rather than there
    # being two. The conjugate gradient wants ``z = M^-1 r`` for the *initial* residual only
    # (inside the iteration it is fused into ``cg_update``), at ``factor = 1`` and with no
    # rows to skip.
    # The multigrid cycle wants the power iteration's step and the first Jacobi sweep from a zero
    # initial guess -- the sweep being a *write*, so the cycle never has to zero its working
    # vectors. It was written twice, a week apart, in two files, one of which plugs into the other.
    #
    # ``stride`` is the column pitch and ``n`` the row count; one operator serves every column, so
    # the diagonal is indexed *within* the column rather than across the flat vector. They differ
    # wherever the conjugate-gradient state pads each column out to a whole reduction tile, and the
    # pad is skipped rather than written because that solver reduces over it and needs it zero. That
    # is reachable from both callers, not only the CG one: the multigrid cycle's *top* level reuses
    # the outer CG state's own (possibly padded) stride, so ``n < stride`` there too whenever the
    # system size is not a whole number of tiles -- harmless only because the level's ``b`` is that
    # same CG state's ``r``, whose pad the CG state already keeps zero.
    #
    # Lives here rather than in ``algorithms/multigrid.py`` because the cycle is a
    # ``preconditioner=`` choice of *this* solver: the dependency runs multigrid -> CG, never back.
    t = wp.int32(wp.tid())
    row = t % stride
    if row >= n:
        return
    out_destination[t] = factor * inv_diag[row] * source[t]


@wp.func
def cg_publish_round_dots(
    total: wp.vec3d,
    c: wp.int32,
    blk: wp.int32,
    t: wp.int32,
    gamma_new: wp.array[wp.float64],
    alpha_new: wp.array[wp.float64],
    out_partials: wp.array3d[wp.float64],
    out_gamma_old: wp.array[wp.float64],
    out_alpha_old: wp.array[wp.float64],
    out_state: wp.array[wp.int32],
) -> None:
    # The tail of every round's mat-vec launch: lane 0 publishes the block's ``(r.u, w.u, r.r)``
    # partials, block ``(c, 0)`` carries column ``c``'s ``gamma`` and ``alpha`` from the slots the
    # previous ``cg_update`` wrote into the ones the next reads -- ``cg_update`` cannot write its
    # own inputs, since every block of it reads them -- and block ``(0, 0)`` advances the round
    # count, which ``cg_update`` reads to test the cap. Nothing in the launch reads what those
    # writes touch.
    if t == 0:
        out_partials[0, c, blk] = total[0]
        out_partials[1, c, blk] = total[1]
        out_partials[2, c, blk] = total[2]
        if blk == 0:
            out_gamma_old[c] = gamma_new[c]
            out_alpha_old[c] = alpha_new[c]
            if c == 0:
                out_state[LOOP_ROUND] = out_state[LOOP_ROUND] + 1


@wp.func
def cg_round_terms(r: wp.Float, u: wp.Float, w: wp.Float) -> Any:
    # One entry's ``(r.u, w.u, r.r)`` terms, at the storage precision. Shared by every kernel that
    # reduces a round's dots, whatever formed ``w``. A block sums them at that precision too and
    # only the few thousand block partials are folded in ``float64`` (``cg_widen``): on a
    # ``float32`` Poisson grid a ``float64`` sum per entry measured 1.1-1.35x slower on the levels
    # that fit in L2, for the identical true residual.
    return wp.vector(r * u, w * u, r * r)


@wp.func
def cg_widen(total: Any) -> wp.vec3d:
    # A block's ``(r.u, w.u, r.r)`` sum, widened for the ``float64`` fold across blocks.
    return wp.vec3d(wp.float64(total[0]), wp.float64(total[1]), wp.float64(total[2]))


@wp.func
def cg_advance(
    u: wp.Float, w: wp.Float, p: wp.Float, s: wp.Float, r: wp.Float, alpha: wp.Float, beta: wp.Float
) -> tuple[wp.Float, wp.Float, wp.Float]:
    # One entry of a Chronopoulos-Gear update: ``p' = u + beta p``, ``s' = w + beta s`` (so
    # ``s = A p`` by recurrence) and ``r' = r - alpha s'``, returned as ``(p', s', r')``; the
    # caller adds ``alpha p'`` to its own ``x`` and applies its own preconditioner to ``r'``.
    # Shared by ``cg_update`` and ``cg_one_block``, which differ only in where the vectors live.
    pk = u + beta * p
    sk = w + beta * s
    return pk, sk, r - alpha * sk


# A round index past every cap, which ``cg_step_scalars`` answers with no step.
_ROUND_PAST_CAP = wp.int32(1 << 30)


@wp.func
def cg_round_idle(c: wp.int32, blk: wp.int32, t: wp.int32, state: wp.array[wp.int32]) -> wp.bool:
    # Whether the loop has already stopped, asked by a round's first launch before it does
    # anything: a recorded body holds several rounds (``linalg.CG_ROUNDS_PER_TEST``), and those
    # after the one that stopped it must neither step nor cost a mat-vec. The round index then goes
    # past the cap, so the update that follows takes no step whatever stopped the loop -- its
    # tolerance, the cap, or a probe's look, whose columns would step on from the same partials --
    # and closes the round as stopped again. Nothing in the launch writes the condition.
    if state[LOOP_CONDITION] != 0:
        return False
    if c == 0 and blk == 0 and t == 0:
        state[LOOP_ROUND] = _ROUND_PAST_CAP
    return True


@wp.func
def cg_matvec_dots_block(
    c: wp.int32,
    blk: wp.int32,
    t: wp.int32,
    n: wp.int32,
    stride: wp.int32,
    span: wp.int32,
    skip_long: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: Any,
    r: Any,
    u: Any,
    gamma_new: wp.array[wp.float64],
    alpha_new: wp.array[wp.float64],
    w: Any,
    partials: wp.array3d[wp.float64],
    gamma_old: wp.array[wp.float64],
    alpha_old: wp.array[wp.float64],
    state: wp.array[wp.int32],
) -> None:
    # Block ``(c, blk)`` of ``cg_matvec_dots``, lane ``t``: its rows' ``w = A u`` and the block's
    # three dots, then the shared tail. Block-collective.
    acc = cg_round_terms(r.dtype(0.0), r.dtype(0.0), r.dtype(0.0))
    for k in range(t, span, wp.block_dim()):
        local = blk * span + k
        i = c * stride + local
        wi = w.dtype(0.0)
        if local < n:
            if skip_long != 0 and csr_row_long(offsets, local):
                # Formed by ``linalg.csr_long_rows_matvec`` ahead of this launch.
                wi = w[i]
            else:
                wi = csr_row_dot(local, c * stride, offsets, columns, values, u)
        w[i] = wi
        acc += cg_round_terms(r[i], u[i], wi)
    total = cg_widen(block_sum(acc))
    cg_publish_round_dots(
        total, c, blk, t, gamma_new, alpha_new, partials, gamma_old, alpha_old, state
    )


@wp.kernel
def cg_matvec_dots(
    n: wp.int32,
    stride: wp.int32,
    span: wp.int32,
    skip_long: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.Float],
    r: wp.array[wp.Float],
    u: wp.array[wp.Float],
    gamma_new: wp.array[wp.float64],
    alpha_new: wp.array[wp.float64],
    out_w: wp.array[wp.Float],
    out_partials: wp.array3d[wp.float64],
    out_gamma_old: wp.array[wp.float64],
    out_alpha_old: wp.array[wp.float64],
    out_state: wp.array[wp.int32],
) -> None:
    # The first node of a Chronopoulos-Gear iteration: ``w = A u`` for every column at once, and
    # the first stage of its **three** dots -- ``gamma = r.u``, ``delta = w.u``, ``r.r`` -- in one
    # block-wide ``wp.vec3d`` reduction. That is the variant's point: standard CG needs ``p.Ap``
    # before it can update ``r`` and ``r.z`` after, two reductions with a dependency between them,
    # where this recovers ``alpha`` from ``gamma`` and ``delta`` alone (``cg_update``), so an
    # iteration is one mat-vec with its reduction and one update. Launch tiled over
    # ``(n_columns, stride // CG_TILE)`` at ``block_dim=CG_TILE``; the lanes stride by
    # ``wp.block_dim()`` for the CPU device. The pad rows write ``w = 0``, so every
    # vector the dots reduce over keeps a zero pad.
    #
    # ``csr_matvec`` itself is left row-per-thread: it is shared with the multigrid V-cycle at four
    # sites that want no partials, and those launch at the raw row count with no tile padding.
    #
    # Generic over the storage precision like ``cg_update``: the block sums at the storage
    # precision and the partials are ``float64`` (``cg_round_terms``). The carry and the round
    # count are ``cg_publish_round_dots``.
    c, blk, t = wp.tid()
    if cg_round_idle(c, blk, t, out_state):
        return
    cg_matvec_dots_block(
        c, blk, t, n, stride, span, skip_long, offsets, columns, values, r, u, gamma_new,
        alpha_new, out_w, out_partials, out_gamma_old, out_alpha_old, out_state,
    )  # fmt: skip


@wp.kernel
def cg_round_dots(
    stride: wp.int32,
    span: wp.int32,
    r: wp.array[wp.Float],
    u: wp.array[wp.Float],
    w: wp.array[wp.Float],
    gamma_new: wp.array[wp.float64],
    alpha_new: wp.array[wp.float64],
    out_partials: wp.array3d[wp.float64],
    out_gamma_old: wp.array[wp.float64],
    out_alpha_old: wp.array[wp.float64],
    out_state: wp.array[wp.int32],
) -> None:
    # ``cg_matvec_dots`` without the mat-vec, for an operator whose rows are long enough that
    # ``warp.sparse.bsr_mv``'s block-per-row kernel forms ``w = A u`` faster than one lane a row
    # does (``linalg.CG_HEAVY_ROW_ENTRIES``): a lane-per-row mat-vec fused with a block-wide
    # reduction holds every lane of the block until its longest row is done. The pads of ``r``,
    # ``u`` and ``w`` are zero, so reducing over them is a no-op. Launch like ``cg_matvec_dots``.
    c, blk, t = wp.tid()
    if cg_round_idle(c, blk, t, out_state):
        return
    acc = cg_round_terms(r.dtype(0.0), r.dtype(0.0), r.dtype(0.0))
    for k in range(t, span, wp.block_dim()):
        i = c * stride + blk * span + k
        acc += cg_round_terms(r[i], u[i], w[i])
    total = cg_widen(block_sum(acc))
    cg_publish_round_dots(
        total,
        c,
        blk,
        t,
        gamma_new,
        alpha_new,
        out_partials,
        out_gamma_old,
        out_alpha_old,
        out_state,
    )


@wp.func
def cg_fold_column(
    c: wp.int32, t: wp.int32, n_blocks: wp.int32, partials: wp.array3d[wp.float64]
) -> wp.vec3d:
    # Column ``c``'s ``(gamma, delta, r.r)``, folded from ``cg_matvec_dots``' partials in one
    # block-wide ``wp.vec3d`` reduction whose order is fixed by the launch shape alone -- so every
    # block that folds the same column gets the bit-identical triple and agrees on ``alpha`` and
    # ``beta``, which is what makes a redundant fold a legal stand-in for the grid-wide barrier Warp
    # does not expose. Block-collective. The lanes stride by ``wp.block_dim()``.
    acc = wp.vec3d(0.0, 0.0, 0.0)
    for k in range(t, n_blocks, wp.block_dim()):
        acc += wp.vec3d(partials[0, c, k], partials[1, c, k], partials[2, c, k])
    return block_sum(acc)


@wp.func
def cg_step_scalars(
    dots: wp.vec3d,
    gamma_old: wp.float64,
    alpha_old: wp.float64,
    atol_sq: wp.float64,
    round_index: wp.int32,
    maxiter: wp.int32,
) -> wp.vec3d:
    # ``(alpha, beta, stepping)`` for one column from its ``(gamma, delta, r.r)``:
    # ``beta = gamma / gamma_old`` and ``alpha = gamma / (delta - beta gamma / alpha_old)``. The
    # triple describes the ``r`` the round starts from, so the stopping test comes first: a column
    # inside its tolerance -- or any column once the round count has passed ``maxiter`` -- takes no
    # step, and ``stepping`` is 0. The first round reads ``gamma_old = inf``, so ``beta`` is zero.
    #
    # ``gamma`` and the denominator share the system's sign and are nonzero on any step a definite
    # system can take (either sign: a negative-definite operator runs the same iteration). A column
    # driven to its round-off floor -- a zero tolerance, which the heat method's reach-bound solves
    # use -- underflows both to exactly zero, and ``0 / 0`` would poison it with NaN. Such a column
    # has converged exactly, and takes no step.
    #
    # A ``NaN`` ``r.r`` fails the ``>`` test and stops its column too, on purpose: every later round
    # would only carry the ``NaN``. It is not reported as converged: the ``NaN`` is published as the
    # column's residual, and every host-side test reads it as ``not (r.r <= threshold)``
    # (``linalg._worst_column``, ``linalg._verified``, ``linalg._warn_if_not_converged``).
    zero = wp.float64(0.0)
    if dots[2] > atol_sq and round_index <= maxiter and dots[0] != zero:
        beta = dots[0] / gamma_old
        denominator = dots[1] - beta * dots[0] / alpha_old
        if denominator != zero:
            return wp.vec3d(dots[0] / denominator, beta, 1.0)
    return wp.vec3d(0.0, 0.0, 0.0)


@wp.func
def cg_publish_column(
    c: wp.int32,
    dots: wp.vec3d,
    step: wp.vec3d,
    out_gamma_new: wp.array[wp.float64],
    out_alpha_new: wp.array[wp.float64],
    out_dots: wp.array2d[wp.float64],
) -> None:
    # One lane's publication of column ``c``'s round: ``(r.r, gamma)`` into ``out_dots`` (the host
    # checks and the returned residual read row 0), and -- if it stepped -- ``gamma`` and ``alpha``
    # into the ``*_new`` slots, which ``cg_matvec_dots`` carries to the ``*_old`` ones the next
    # round reads (the round's own readers are every block, so it cannot write them in place).
    out_dots[0, c] = dots[2]
    out_dots[1, c] = dots[0]
    if step[2] != wp.float64(0.0):
        out_gamma_new[c] = dots[0]
        out_alpha_new[c] = step[0]


# Rounds between two looks of a probe (``cg_look_factor``).
LOOK_EVERY = 10


@wp.func
def cg_look_factor(look: wp.array[wp.vec3d], round_index: wp.int32) -> wp.float64:
    # How many times its squared tolerance a column's ``r.r`` may be at this round of a probe, or 0
    # where nothing is asked. The round measures what ``k = round_index - 1`` rounds left. Having
    # come ``ln(r)`` of the ``ln(tol)`` it has to go, at a constant rate it takes
    # ``k ln(tol) / ln(r)`` rounds in all, which is under ``rounds`` where ``r`` is under
    # ``tol ** (k / rounds)``: over the tolerance and squared, ``digits`` being ``-2 ln(tol)``, the
    # exponential of ``digits (1 - k / rounds)``.
    # One round in ``LOOK_EVERY`` asks, which leaves the exponential out of the others.
    # ``look`` holds one entry, zero while nothing is asked, or none at all: an array, so that a
    # recorded loop can be told to stop looking (``linalg._BatchedCg.give_up_past``).
    if look.shape[0] == 0:
        return wp.float64(0.0)
    asked = look[0]
    since = round_index - wp.int32(asked[0])
    if asked[0] == wp.float64(0.0) or since < 0 or since % LOOK_EVERY != 0:
        return wp.float64(0.0)
    k = wp.float64(round_index - 1)
    rounds = wp.max(asked[1], k + wp.float64(0.5) * asked[1])
    return wp.exp(asked[2] * (wp.float64(1.0) - k / rounds))


@wp.func
def cg_close_round(
    first_dots: wp.vec3d,
    first_step: wp.vec3d,
    t: wp.int32,
    n_columns: wp.int32,
    n_blocks: wp.int32,
    partials: wp.array3d[wp.float64],
    gamma_old: wp.array[wp.float64],
    alpha_old: wp.array[wp.float64],
    atol_sq: wp.array[wp.float64],
    round_index: wp.int32,
    maxiter: wp.int32,
    look: wp.array[wp.vec3d],
    out_iterations: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # Called by the one block that owns column 0: counts the round if any column stepped, and lets
    # another run only if one did and the cap leaves room -- the next round's mat-vec is what
    # measures the residual this step produced. Every column's ``r.r`` is needed, and the other
    # columns' blocks publish theirs concurrently, so this block folds them itself; the fold is
    # block-collective, so the whole block runs the loop and only lane 0 writes. Column 0's step is
    # the caller's own; every other column's is decided by the same ``cg_step_scalars`` its own
    # blocks ran, so a column at its round-off floor -- which takes no step there -- does not
    # count or keep the loop alive here either.
    #
    # ``look[0]`` is ``(first, rounds, digits)``: from round ``first`` on the loop also stops once a
    # column, going on at the rate it came at, takes more than ``rounds`` (``cg_look_factor``;
    # ``linalg._AdaptiveCg``'s probe). A first round of 0 leaves the loop its tolerance and its cap.
    stepped = wp.int32(0)
    if first_step[2] != wp.float64(0.0):
        stepped = 1
    factor = cg_look_factor(look, round_index)
    looks = factor > wp.float64(0.0)
    far = looks and not (first_dots[2] <= factor * atol_sq[0])
    for col in range(1, n_columns):
        col_dots = cg_fold_column(col, t, n_blocks, partials)
        far = far or (looks and not (col_dots[2] <= factor * atol_sq[col]))
        col_step = cg_step_scalars(
            col_dots, gamma_old[col], alpha_old[col], atol_sq[col], round_index, maxiter
        )
        if col_step[2] != wp.float64(0.0):
            stepped = 1
    if t == 0:
        out_iterations[0] = out_iterations[0] + stepped
        keep = wp.int32(0)
        if stepped != 0 and round_index < maxiter and not far:
            keep = 1
        out_state[LOOP_CONDITION] = keep


@wp.func
def cg_coefficients_column(
    c: wp.int32,
    t: wp.int32,
    n_columns: wp.int32,
    maxiter: wp.int32,
    look: wp.array[wp.vec3d],
    n_blocks: wp.int32,
    partials: wp.array3d[wp.float64],
    gamma_old: wp.array[wp.float64],
    alpha_old: wp.array[wp.float64],
    atol_sq: wp.array[wp.float64],
    state: wp.array[wp.int32],
    coefficients: wp.array2d[wp.float64],
    gamma_new: wp.array[wp.float64],
    alpha_new: wp.array[wp.float64],
    dots_out: wp.array2d[wp.float64],
    iterations: wp.array[wp.int32],
) -> None:
    # Column ``c``'s block of ``cg_coefficients``, lane ``t``. Block-collective.
    round_index = state[LOOP_ROUND]
    dots = cg_fold_column(c, t, n_blocks, partials)
    step = cg_step_scalars(dots, gamma_old[c], alpha_old[c], atol_sq[c], round_index, maxiter)
    if t == 0:
        coefficients[0, c] = step[0]
        coefficients[1, c] = step[1]
        coefficients[2, c] = step[2]
        cg_publish_column(c, dots, step, gamma_new, alpha_new, dots_out)
    if c == 0:
        cg_close_round(
            dots,
            step,
            t,
            n_columns,
            n_blocks,
            partials,
            gamma_old,
            alpha_old,
            atol_sq,
            round_index,
            maxiter,
            look,
            iterations,
            state,
        )


@wp.kernel
def cg_coefficients(
    n_columns: wp.int32,
    maxiter: wp.int32,
    look: wp.array[wp.vec3d],
    n_blocks: wp.int32,
    partials: wp.array3d[wp.float64],
    gamma_old: wp.array[wp.float64],
    alpha_old: wp.array[wp.float64],
    atol_sq: wp.array[wp.float64],
    state: wp.array[wp.int32],
    out_coefficients: wp.array2d[wp.float64],
    out_gamma_new: wp.array[wp.float64],
    out_alpha_new: wp.array[wp.float64],
    out_dots: wp.array2d[wp.float64],
    out_iterations: wp.array[wp.int32],
) -> None:
    # The unfolded path's middle node, tiled over ``(n_columns,)``: one block per column folds its
    # partials, derives ``(alpha, beta, stepping)`` into ``out_coefficients[:, c]`` for
    # ``cg_update`` to read, and publishes and closes the round -- everything a folded
    # ``cg_update`` does besides the vectors, done once per column instead of once per block and
    # thread. Taken where a column is longer than ``linalg.CG_FOLD_MAX_BLOCKS`` tiles.
    c, t = wp.tid()
    cg_coefficients_column(
        c, t, n_columns, maxiter, look, n_blocks, partials, gamma_old, alpha_old, atol_sq, state,
        out_coefficients, out_gamma_new, out_alpha_new, out_dots, out_iterations,
    )  # fmt: skip


@wp.func
def cg_update_block(
    c: wp.int32,
    blk: wp.int32,
    t: wp.int32,
    stride: wp.int32,
    span: wp.int32,
    n: wp.int32,
    n_columns: wp.int32,
    maxiter: wp.int32,
    look: wp.array[wp.vec3d],
    fold: wp.int32,
    n_blocks: wp.int32,
    jacobi: wp.int32,
    partials: wp.array3d[wp.float64],
    coefficients: wp.array2d[wp.float64],
    gamma_old: wp.array[wp.float64],
    alpha_old: wp.array[wp.float64],
    atol_sq: wp.array[wp.float64],
    inv_diag: Any,
    w: Any,
    p: Any,
    s: Any,
    r: Any,
    u: Any,
    state: wp.array[wp.int32],
    x: Any,
    scaled: Any,
    gamma_new: wp.array[wp.float64],
    alpha_new: wp.array[wp.float64],
    dots_out: wp.array2d[wp.float64],
    iterations: wp.array[wp.int32],
) -> None:
    # Block ``(c, blk)`` of ``cg_update``, lane ``t``. Block-collective under ``fold``.
    round_index = state[LOOP_ROUND]
    dots = wp.vec3d(0.0, 0.0, 0.0)
    step = wp.vec3d(coefficients[0, c], coefficients[1, c], coefficients[2, c])
    if fold != 0:
        dots = cg_fold_column(c, t, n_blocks, partials)
        step = cg_step_scalars(dots, gamma_old[c], alpha_old[c], atol_sq[c], round_index, maxiter)
    # The scalars are rounded to the storage precision once and the element updates run there:
    # on ``float32`` storage the grid's L2-resident levels are bound by arithmetic rather than
    # bytes, and widening every element to ``float64`` measured slower than Warp's own solver there.
    alpha = p.dtype(step[0])
    beta = p.dtype(step[1])
    if step[2] != wp.float64(0.0):
        for k in range(t, span, wp.block_dim()):
            local = blk * span + k
            i = c * stride + local
            pk, sk, residual = cg_advance(u[i], w[i], p[i], s[i], r[i], alpha, beta)
            p[i] = pk
            s[i] = sk
            if local < n:
                slot = c * n + local
                x[slot] = x[slot] + alpha * pk
            r[i] = residual
            if jacobi != 0 and local < n:
                scaled[i] = inv_diag[local] * residual
    if fold != 0:
        if blk == 0 and t == 0:
            cg_publish_column(c, dots, step, gamma_new, alpha_new, dots_out)
        if c == 0 and blk == 0:
            cg_close_round(
                dots,
                step,
                t,
                n_columns,
                n_blocks,
                partials,
                gamma_old,
                alpha_old,
                atol_sq,
                round_index,
                maxiter,
                look,
                iterations,
                state,
            )


@wp.kernel
def cg_update(
    stride: wp.int32,
    span: wp.int32,
    n: wp.int32,
    n_columns: wp.int32,
    maxiter: wp.int32,
    look: wp.array[wp.vec3d],
    fold: wp.int32,
    n_blocks: wp.int32,
    jacobi: wp.int32,
    partials: wp.array3d[wp.float64],
    coefficients: wp.array2d[wp.float64],
    gamma_old: wp.array[wp.float64],
    alpha_old: wp.array[wp.float64],
    atol_sq: wp.array[wp.float64],
    inv_diag: wp.array[wp.Float],
    w: wp.array[wp.Float],
    p: wp.array[wp.Float],
    s: wp.array[wp.Float],
    r: wp.array[wp.Float],
    u: wp.array[wp.Float],
    state: wp.array[wp.int32],
    out_x: wp.array[wp.Float],
    out_scaled: wp.array[wp.Float],
    out_gamma_new: wp.array[wp.float64],
    out_alpha_new: wp.array[wp.float64],
    out_dots: wp.array2d[wp.float64],
    out_iterations: wp.array[wp.int32],
) -> None:
    # The second node: ``beta = gamma / gamma_old``, ``alpha = gamma / (delta - beta gamma /
    # alpha_old)``, then ``p = u + beta p``, ``s = w + beta s`` (so ``s = A p`` by recurrence, with
    # no second mat-vec), ``x += alpha p``, ``r -= alpha s`` and, with ``jacobi`` set,
    # ``out_scaled = D^-1 r`` in the same register. Chronopoulos & Gear (1989): the same iterates as
    # CG in exact arithmetic, one global reduction per iteration instead of two. Under Jacobi
    # ``out_scaled`` *is* ``u``; under the Jacobi-Chebyshev polynomial it is the polynomial's input,
    # whose own scaling launch this replaces, and the polynomial then writes ``u``. A V-cycle writes
    # ``u`` in its own launches with ``jacobi`` unset. Only the ``n`` live rows are written, so
    # ``inv_diag`` is length ``n`` and the pad of ``out_scaled`` stays at its allocation's zero.
    # Launch tiled like ``cg_matvec_dots``.
    #
    # The triple describes the ``r`` this update starts from, so the stopping test comes first: a
    # column whose ``r.r`` is inside its tolerance -- or any column once the round count has passed
    # ``maxiter`` -- takes no step at all and idles while its neighbours finish. The first round
    # reads ``gamma_old = inf``, which makes ``beta`` zero and ``p = u``.
    #
    # ``p``, ``s``, ``r`` and ``u`` are updated in place, each entry by the one lane that owns it.
    #
    # **Where the scalars come from depends on ``fold``.** With it set, every block folds its
    # column's partials and derives ``alpha`` / ``beta`` itself (``cg_fold_column``,
    # ``cg_step_scalars``); block ``(c, 0)`` publishes them (``cg_publish_column``) and block
    # ``(0, 0)`` closes the round (``cg_close_round``). Without it ``cg_coefficients`` has done all
    # of that once per column and this launch only streams the vectors. The split is not only about
    # the fold's ``n_blocks`` squared reads: deriving the scalars costs three ``float64``
    # divisions, which every *thread* of this launch would otherwise repeat, and on a device whose
    # ``float64`` rate is a small fraction of its ``float32`` one that was measured to double the
    # launch at 17 million entries (0.53 -> 1.0 ms) against the same kernel reading constants.
    #
    # **Generic over the vectors' storage precision.** The element updates run at the storage
    # precision, as the in-block dot sums do (``cg_round_terms``); the fold across blocks,
    # ``alpha`` and ``beta`` are ``float64``. On a ``float32`` system that matched an
    # all-``float64`` reduction's true residual to 3-4 digits, capped and converged, because
    # ``float32`` storage is what sets the floor. On ``float64`` storage every conversion is the
    # identity.
    c, blk, t = wp.tid()
    cg_update_block(
        c, blk, t, stride, span, n, n_columns, maxiter, look, fold, n_blocks, jacobi, partials,
        coefficients, gamma_old, alpha_old, atol_sq, inv_diag, w, p, s, r, u, state, out_x,
        out_scaled, out_gamma_new, out_alpha_new, out_dots, out_iterations,
    )  # fmt: skip


@wp.func
def cg_round_serial_body(
    n: wp.int32,
    stride: wp.int32,
    span: wp.int32,
    update_span: wp.int32,
    n_columns: wp.int32,
    maxiter: wp.int32,
    look: wp.array[wp.vec3d],
    fold: wp.int32,
    n_blocks: wp.int32,
    update_blocks: wp.int32,
    jacobi: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: Any,
    atol_sq: wp.array[wp.float64],
    inv_diag: Any,
    u: Any,
    p: Any,
    s: Any,
    r: Any,
    gamma_old: wp.array[wp.float64],
    alpha_old: wp.array[wp.float64],
    gamma_new: wp.array[wp.float64],
    alpha_new: wp.array[wp.float64],
    state: wp.array[wp.int32],
    out_w: Any,
    out_partials: wp.array3d[wp.float64],
    out_coefficients: wp.array2d[wp.float64],
    out_x: Any,
    out_scaled: Any,
    out_dots: wp.array2d[wp.float64],
    out_iterations: wp.array[wp.int32],
) -> None:
    # A whole round on the CPU device in one launch of one one-lane block: ``cg_matvec_dots``'s
    # blocks, then (unfolded) ``cg_coefficients``' columns, then ``cg_update``'s blocks, each in
    # its launch's order. On that device a launch's blocks run one after another, and a step's
    # blocks read only what earlier steps wrote (the fold reads every block's partials in a fixed
    # order), so this is those launches' round to the bit. ``p``, ``s = A p`` and ``r``, the
    # carried ``gamma`` / ``alpha`` and the loop's ``state`` are the iteration's state, read and
    # rewritten in place, not its answer; ``out_scaled`` may be ``u``, which the mat-vec has
    # finished reading before the update writes it.
    for c in range(n_columns):
        for blk in range(n_blocks):
            cg_matvec_dots_block(
                c, blk, 0, n, stride, span, 0, offsets, columns, values, r, u, gamma_new,
                alpha_new, out_w, out_partials, gamma_old, alpha_old, state,
            )  # fmt: skip
    if fold == 0:
        for c in range(n_columns):
            cg_coefficients_column(
                c, 0, n_columns, maxiter, look, n_blocks, out_partials, gamma_old, alpha_old,
                atol_sq, state, out_coefficients, gamma_new, alpha_new, out_dots,
                out_iterations,
            )  # fmt: skip
    for c in range(n_columns):
        for blk in range(update_blocks):
            cg_update_block(
                c, blk, 0, stride, update_span, n, n_columns, maxiter, look, fold, n_blocks, jacobi,
                out_partials, out_coefficients, gamma_old, alpha_old, atol_sq, inv_diag,
                out_w, p, s, r, u, state, out_x, out_scaled, gamma_new,
                alpha_new, out_dots, out_iterations,
            )  # fmt: skip


@wp.kernel
def cg_round_serial(
    n: wp.int32,
    stride: wp.int32,
    span: wp.int32,
    update_span: wp.int32,
    n_columns: wp.int32,
    maxiter: wp.int32,
    look: wp.array[wp.vec3d],
    fold: wp.int32,
    n_blocks: wp.int32,
    update_blocks: wp.int32,
    jacobi: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.Float],
    atol_sq: wp.array[wp.float64],
    inv_diag: wp.array[wp.Float],
    u: wp.array[wp.Float],
    p: wp.array[wp.Float],
    s: wp.array[wp.Float],
    r: wp.array[wp.Float],
    gamma_old: wp.array[wp.float64],
    alpha_old: wp.array[wp.float64],
    gamma_new: wp.array[wp.float64],
    alpha_new: wp.array[wp.float64],
    state: wp.array[wp.int32],
    out_w: wp.array[wp.Float],
    out_partials: wp.array3d[wp.float64],
    out_coefficients: wp.array2d[wp.float64],
    out_x: wp.array[wp.Float],
    out_scaled: wp.array[wp.Float],
    out_dots: wp.array2d[wp.float64],
    out_iterations: wp.array[wp.int32],
) -> None:
    # One round in one launch; see ``cg_round_serial_body``.
    cg_round_serial_body(
        n,
        stride,
        span,
        update_span,
        n_columns,
        maxiter,
        look,
        fold,
        n_blocks,
        update_blocks,
        jacobi,
        offsets,
        columns,
        values,
        atol_sq,
        inv_diag,
        u,
        p,
        s,
        r,
        gamma_old,
        alpha_old,
        gamma_new,
        alpha_new,
        state,
        out_w,
        out_partials,
        out_coefficients,
        out_x,
        out_scaled,
        out_dots,
        out_iterations,
    )


@wp.func
def cg_capped_residual_column(
    c: wp.int32,
    t: wp.int32,
    n: wp.int32,
    stride: wp.int32,
    maxiter: wp.int32,
    r: Any,
    iterations: wp.array[wp.int32],
    out_dots: wp.array2d[wp.float64],
) -> None:
    # Column ``c``'s block of ``cg_capped_residual``, lane ``t``. Block-collective.
    if iterations[0] < maxiter:
        return
    acc = wp.float64(0.0)
    for k in range(t, n, wp.block_dim()):
        value = wp.float64(r[c * stride + k])
        acc += value * value
    total = block_sum(acc)
    if t == 0:
        out_dots[0, c] = total


@wp.kernel
def cg_capped_residual(
    n: wp.int32,
    stride: wp.int32,
    maxiter: wp.int32,
    r: wp.array[wp.Float],
    iterations: wp.array[wp.int32],
    out_dots: wp.array2d[wp.float64],
) -> None:
    # The residual a solve stopped by its cap reports, after its last round, tiled over
    # ``(n_columns,)``: one block a column folds ``r.r`` over the ``n`` live rows into
    # ``out_dots[0, c]``. A round publishes the ``r.r`` it *starts* from (``cg_publish_column``) and
    # the next round's mat-vec measures what its step left, so when the round at the cap stepped no
    # round follows it and the published residual is one step stale. That happened exactly when
    # every round stepped, ``iterations == maxiter``; any other stop of the loop's own was a round
    # that took no step and so published the residual it left, and the launch returns at once. (A
    # settle monitor's stop can follow a step too; its solves read no residual.) The lanes stride
    # by ``wp.block_dim()``.
    c, t = wp.tid()
    cg_capped_residual_column(c, t, n, stride, maxiter, r, iterations, out_dots)


# Slots of ``cg_one_block``'s scratch, each ``n_columns * n`` entries: the residual, the
# preconditioned residual ``u`` and ``w = A u``, the search direction ``p`` and ``s = A p``, and the
# Jacobi inverse diagonal (only the first ``n`` entries are used). And of its ``float32`` scratch,
# which only the squared-Laplacian polynomial uses: the residual narrowed, three rotating Chebyshev
# iterates and the middle vector between the polynomial's two factors. A host-side layout only.
ONE_BLOCK_R = 0
ONE_BLOCK_U = 1
ONE_BLOCK_W = 2
ONE_BLOCK_P = 3
ONE_BLOCK_S = 4
ONE_BLOCK_INV = 5
ONE_BLOCK_SLOTS = 6
ONE_BLOCK_NARROW_R = 0
ONE_BLOCK_NARROW_T = 1
ONE_BLOCK_NARROW_MID = 4
ONE_BLOCK_NARROW_SLOTS = 5

# A polynomial factor row of ``ONE_BLOCK_WARP_ROW`` entries or more is walked by its warp, but only
# in a block whose factors hold a row of ``ONE_BLOCK_WARP_ROWS_FROM`` or more (``cg_one_block``
# reads the longest once a launch). A pass is a latency chain a lane long, about 5 000 cycles,
# and a warp waits on its slowest lane: on a hole fill's hub patch (``saddle_small``, factor rows
# to 78 entries) the warp holding the hub row took ~9 800 cycles, every pass (clock-instrumented,
# 2026-11-13), so a round of the polynomial's 22 passes cost ~150 us against bunny's ~70, whose
# factor rows stop at 11; truncating only the four rows past 48 entries recovered 21 us a round.
# Walked by the warp: the solve's device time 0.80x on ``saddle_small`` (6.20 -> 4.97 ms),
# ``refine_and_smooth_region`` and ``fill_smooth`` 0.92x; ``hemisphere`` and bunny, below the
# gate, 0.97-0.99x and bit-identical. Below the gate the rows are not the critical path and the
# warp loop only costs: ``hemisphere``'s longest rows (34, 35) lost 1.01x / 1.06x gated at 32 /
# 16. The walk threshold is flat from 16 to 32 on ``saddle_small``.
ONE_BLOCK_WARP_ROWS_FROM = wp.int32(48)
ONE_BLOCK_WARP_ROW = wp.int32(24)


@wp.func
def one_block_chebyshev_store(
    coefficients: wp.vec4f,
    row: wp.int32,
    ax: wp.float32,
    current_base: wp.int32,
    previous_base: wp.int32,
    source_base: wp.int32,
    target_base: wp.int32,
    wide_base: wp.int32,
    widen: wp.bool,
    narrow: wp.array[wp.float32],
    scratch: wp.array[wp.float64],
) -> None:
    # Row ``row`` of a ``one_block_chebyshev`` step from its ``(A x)`` entry ``ax``, written
    # ``float32`` into the target slot or, with ``widen``, ``float64`` into ``scratch``. Shared by
    # the pass's two loops, which differ only in who walks a row.
    value = chebyshev_update(
        coefficients,
        narrow[current_base + row],
        narrow[previous_base + row],
        narrow[source_base + row],
        ax,
    )
    if widen:
        scratch[wide_base + row] = wp.float64(value)
    else:
        narrow[target_base + row] = value


@wp.func
def one_block_chebyshev(
    n: wp.int32,
    column_base: wp.int32,
    total: wp.int32,
    source: wp.int32,
    destination: wp.int32,
    widen_to: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float32],
    steps: wp.array[wp.vec4d],
    warp_rows: wp.int32,
    lane: wp.int32,
    narrow: wp.array[wp.float32],
    scratch: wp.array[wp.float64],
) -> None:
    # ``destination = p(A) source`` inside one block, one pass and one barrier per Chebyshev step:
    # ``multigrid.chebyshev_update``, as ``chebyshev_step`` applies it, with its coefficients
    # narrowed, over one column of the ``float32`` slots named by ``source`` and ``destination``
    # -- or, with ``widen_to`` at zero or above, the last step writes ``float64`` into that slot of
    # ``scratch`` instead. The iterates rotate through the three ``ONE_BLOCK_NARROW_T`` slots --
    # step ``k`` writes slot ``k % 3``, and reads the two before it, or ``source`` for the first
    # two, as ``chebyshev_step`` does -- so no step writes what it reads.
    #
    # With ``warp_rows`` set (CUDA only) the rows run in a loop whose trip count is the same for
    # every lane of a warp, and each row of ``ONE_BLOCK_WARP_ROW`` entries or more is walked by
    # the warp after its lanes' own rows, lowest lane first; its sum is the warp's tree, not the
    # row's order. Without it every row is its lane's, in row order.
    n_steps = steps.shape[0]
    n_warps = (n + 31) // 32
    source_base = source * total + column_base
    for k in range(n_steps):
        wide = steps[k]
        coefficients = wp.vec4f(
            wp.float32(wide[0]), wp.float32(wide[1]), wp.float32(wide[2]), wp.float32(wide[3])
        )
        current = source
        if k > 0:
            current = ONE_BLOCK_NARROW_T + (k - 1) % 3
        previous = source
        if k > 1:
            previous = ONE_BLOCK_NARROW_T + (k - 2) % 3
        target = ONE_BLOCK_NARROW_T + k % 3
        last = k == n_steps - 1
        if last:
            target = destination
        current_base = current * total + column_base
        previous_base = previous * total + column_base
        target_base = target * total + column_base
        wide_base = widen_to * total + column_base
        widen = last and widen_to >= 0
        if warp_rows == 0:
            for row in range(lane, n, wp.block_dim()):
                ax = csr_row_dot(row, current_base, offsets, columns, values, narrow)
                one_block_chebyshev_store(
                    coefficients,
                    row,
                    ax,
                    current_base,
                    previous_base,
                    source_base,
                    target_base,
                    wide_base,
                    widen,
                    narrow,
                    scratch,
                )
        else:
            rank = warp_lane_rank(-1)
            for slot in range(lane, n_warps * 32, wp.block_dim()):
                row = wp.min(slot, n - 1)
                long_row = slot < n and offsets[row + 1] - offsets[row] >= ONE_BLOCK_WARP_ROW
                if slot < n and not long_row:
                    ax = csr_row_dot(row, current_base, offsets, columns, values, narrow)
                    one_block_chebyshev_store(
                        coefficients,
                        row,
                        ax,
                        current_base,
                        previous_base,
                        source_base,
                        target_base,
                        wide_base,
                        widen,
                        narrow,
                        scratch,
                    )
                long_rows = warp_ballot(-1, wp.where(long_row, 1, 0))
                while long_rows != 0:
                    walked = warp_broadcast(-1, row, warp_lowest_lane(long_rows))
                    # ``linalg.csr_row_dot`` by the whole warp: each lane strides the row from its
                    # ``rank`` and the partial sums take ``reduce.warp_lanes_sum_float32``'s fixed
                    # tree, which leaves the row's sum in the warp's first lane only.
                    part = wp.float32(0.0)
                    for entry in range(offsets[walked] + rank, offsets[walked + 1], 32):
                        part += values[entry] * narrow[current_base + columns[entry]]
                    ax = warp_lanes_sum_float32(-1, part)
                    if rank == 0:
                        one_block_chebyshev_store(
                            coefficients,
                            walked,
                            ax,
                            current_base,
                            previous_base,
                            source_base,
                            target_base,
                            wide_base,
                            widen,
                            narrow,
                            scratch,
                        )
                    long_rows = long_rows & (long_rows - 1)
        block_barrier()


@wp.func
def one_block_precondition(
    polynomial: wp.int32,
    n: wp.int32,
    column_base: wp.int32,
    total: wp.int32,
    factor_offsets: wp.array[wp.int32],
    factor_columns: wp.array[wp.int32],
    factor_values: wp.array[wp.float32],
    transpose_offsets: wp.array[wp.int32],
    transpose_columns: wp.array[wp.int32],
    transpose_values: wp.array[wp.float32],
    steps: wp.array[wp.vec4d],
    warp_rows: wp.int32,
    lane: wp.int32,
    narrow: wp.array[wp.float32],
    scratch: wp.array[wp.float64],
) -> None:
    # ``u = B B^T r`` for a nonzero ``polynomial``, the squared-Laplacian preconditioner's two
    # polynomials (``linalg._SquaredLaplacianApply``), ``B^T`` first, **applied in ``float32``**
    # from the narrowed residual the update wrote. A preconditioner need only be a fixed positive
    # definite map, not an exact one, and a block's ``float64`` rate is what bounds this kernel on
    # a device whose ``float64`` throughput is a small fraction of its ``float32`` one: each of the
    # polynomial's passes is a mat-vec, against one a round for the operator itself, which stays
    # ``float64`` with everything else the answer depends on. Under Jacobi the update has written
    # ``u`` in its own register and this only makes it visible to the whole block. Every path ends
    # on a barrier, which the next round's mat-vec needs: it reads ``u`` at other rows.
    if polynomial != 0:
        one_block_chebyshev(
            n,
            column_base,
            total,
            ONE_BLOCK_NARROW_R,
            ONE_BLOCK_NARROW_MID,
            -1,
            transpose_offsets,
            transpose_columns,
            transpose_values,
            steps,
            warp_rows,
            lane,
            narrow,
            scratch,
        )
        one_block_chebyshev(
            n,
            column_base,
            total,
            ONE_BLOCK_NARROW_MID,
            ONE_BLOCK_NARROW_MID,
            ONE_BLOCK_U,
            factor_offsets,
            factor_columns,
            factor_values,
            steps,
            warp_rows,
            lane,
            narrow,
            scratch,
        )
    else:
        block_barrier()


@wp.kernel(enable_backward=False)
def cg_one_block(
    n: wp.int32,
    n_columns: wp.int32,
    maxiter: wp.int32,
    tol_sq: wp.float64,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    polynomial: wp.int32,
    factor_offsets: wp.array[wp.int32],
    factor_columns: wp.array[wp.int32],
    factor_values: wp.array[wp.float32],
    transpose_offsets: wp.array[wp.int32],
    transpose_columns: wp.array[wp.int32],
    transpose_values: wp.array[wp.float32],
    steps: wp.array[wp.vec4d],
    rhs: wp.array[wp.float64],
    scratch: wp.array[wp.float64],
    narrow: wp.array[wp.float32],
    count_iterations: wp.int32,
    out_x: wp.array[wp.float64],
    out_iterations: wp.array[wp.int32],
    out_rr: wp.array[wp.float64],
    out_atol_sq: wp.array[wp.float64],
    out_steps: wp.array[wp.float64],
) -> None:
    # A whole preconditioned conjugate-gradient solve in **one launch**, one block per column, lanes
    # striding the column's rows and block reductions for barriers: the launch a ``_BatchedCg``
    # round spends per graph node becomes a block barrier, and nothing is recorded. It is the
    # Chronopoulos-Gear round ``cg_update`` documents -- the mat-vec with all three dots, then the
    # update -- at two barriers a round under Jacobi, and one more per Chebyshev step under the
    # squared-Laplacian polynomial. The stopping rule is ``_BatchedCg``'s, column by column: a
    # column steps while its ``r.r`` exceeds ``tol^2 ||b_c||^2`` and the round count is inside
    # ``maxiter``, and every column's block stops on its own. The whole column lives in one SM, so
    # on CUDA this is for small systems only -- ``linalg.CG_ONE_BLOCK_MAX_ROWS``; the CPU device
    # takes it at every size (``linalg.CG_ONE_BLOCK_MAX_ROWS_CPU``).
    #
    # ``out_x`` is the initial guess on entry, ``out_iterations`` (zeroed by the caller, and only
    # written with ``count_iterations`` set) the most rounds any column stepped, ``out_rr`` /
    # ``out_atol_sq`` each column's last measured ``r.r`` and its threshold -- the three values
    # ``_BatchedCg`` returns -- and ``out_steps`` each column's own round count, so a host caller
    # reads all three from one buffer and needs no integer one. On the CPU device a block is
    # one lane, which walks every row: the lane-free form that backend wants anyway.
    #
    # The polynomial's passes hand a long factor row to its warp, only in a block whose factors
    # hold a row of ``ONE_BLOCK_WARP_ROWS_FROM`` entries (``warp_rows``, read with one block
    # reduction before the first pass): a hole fill's hub patch, whose hub warp otherwise sets
    # every pass. Ungated, the ballot in every pass cost bunny's patch 1.07x (2026-11-11).
    #
    # Declined (2026-11-11 / 2026-11-13): the same for the round's mat-vec, whose ``M^T M`` rows
    # on ``saddle_small`` run to 223 entries, 201 of its 1 000 rows past 64, crowding the hub's
    # warps: 1.22x / 1.02x / 1.02x from 64 / 96 / 128 entries. Nor a wider chunk a lane for those
    # rows (eight or sixteen entries a step past 32): par on ``saddle_small`` and bunny,
    # 1.03-1.04x on ``hemisphere``.
    c, lane = wp.tid()
    total = n_columns * n
    column_base = c * n
    r_base = ONE_BLOCK_R * total + column_base
    u_base = ONE_BLOCK_U * total + column_base
    w_base = ONE_BLOCK_W * total + column_base
    p_base = ONE_BLOCK_P * total + column_base
    s_base = ONE_BLOCK_S * total + column_base
    inv_base = ONE_BLOCK_INV * total
    narrow_r_base = ONE_BLOCK_NARROW_R * total + column_base
    zero = wp.float64(0.0)

    b_norm_sq = zero
    longest = wp.int32(0)
    for row in range(lane, n, wp.block_dim()):
        if polynomial != 0:
            longest = wp.max(
                longest,
                wp.max(
                    factor_offsets[row + 1] - factor_offsets[row],
                    transpose_offsets[row + 1] - transpose_offsets[row],
                ),
            )
        residual = rhs[column_base + row] - csr_row_dot(
            row, column_base, offsets, columns, values, out_x
        )
        scratch[r_base + row] = residual
        scratch[p_base + row] = zero
        scratch[s_base + row] = zero
        if polynomial == 0:
            inverse, _ratio = jacobi_row(offsets, columns, values, row)
            scratch[inv_base + row] = inverse
            scratch[u_base + row] = inverse * residual
        else:
            narrow[narrow_r_base + row] = wp.float32(residual)
        b_norm_sq += rhs[column_base + row] * rhs[column_base + row]
    atol_sq = cg_threshold(tol_sq, zero, block_sum(b_norm_sq))
    warp_rows = wp.int32(0)
    if polynomial != 0 and device_is_cpu() == 0:
        warp_rows = wp.where(block_max(longest) >= ONE_BLOCK_WARP_ROWS_FROM, 1, 0)
    one_block_precondition(
        polynomial,
        n,
        column_base,
        total,
        factor_offsets,
        factor_columns,
        factor_values,
        transpose_offsets,
        transpose_columns,
        transpose_values,
        steps,
        warp_rows,
        lane,
        narrow,
        scratch,
    )

    gamma_old = wp.float64(wp.inf)
    alpha_old = wp.float64(1.0)
    stepped = wp.int32(0)
    rr = zero
    for round_index in range(maxiter + 1):
        terms = wp.vec3d(0.0, 0.0, 0.0)
        for row in range(lane, n, wp.block_dim()):
            w = csr_row_dot(row, u_base, offsets, columns, values, scratch)
            scratch[w_base + row] = w
            terms += cg_round_terms(scratch[r_base + row], scratch[u_base + row], w)
        dots = block_sum(terms)
        rr = dots[2]
        # ``cg_step_scalars``' test and scalars, with the round index counted from 1 as there.
        step = cg_step_scalars(dots, gamma_old, alpha_old, atol_sq, round_index + 1, maxiter)
        if step[2] == zero:
            break
        alpha = step[0]
        beta = step[1]
        for row in range(lane, n, wp.block_dim()):
            pk, sk, residual = cg_advance(
                scratch[u_base + row],
                scratch[w_base + row],
                scratch[p_base + row],
                scratch[s_base + row],
                scratch[r_base + row],
                alpha,
                beta,
            )
            scratch[p_base + row] = pk
            scratch[s_base + row] = sk
            out_x[column_base + row] = out_x[column_base + row] + alpha * pk
            scratch[r_base + row] = residual
            if polynomial == 0:
                scratch[u_base + row] = scratch[inv_base + row] * residual
            else:
                narrow[narrow_r_base + row] = wp.float32(residual)
        gamma_old = dots[0]
        alpha_old = alpha
        stepped += 1
        # The polynomial reads ``r`` at other rows, so it starts behind a barrier of its own.
        if polynomial != 0:
            block_barrier()
        one_block_precondition(
            polynomial,
            n,
            column_base,
            total,
            factor_offsets,
            factor_columns,
            factor_values,
            transpose_offsets,
            transpose_columns,
            transpose_values,
            steps,
            warp_rows,
            lane,
            narrow,
            scratch,
        )
    if lane == 0:
        out_rr[c] = rr
        out_atol_sq[c] = atol_sq
        out_steps[c] = wp.float64(stepped)
        if count_iterations != 0:
            wp.atomic_max(out_iterations, 0, stepped)


# Slots of a settle monitor's state (``linalg._BatchedCg``'s ``settle=``), one ``float64`` word
# each so the whole of it is reset by one memset: the check's largest relative change and reached
# count (accumulated by ``cg_settle_change``, cleared by ``cg_settle_decide``), then the reached
# count at the previous check plus one -- so a zeroed state never matches a real count and the
# first check always reads as "newly reached" -- the check at which that count last changed, and
# the checks so far.
SETTLE_CHANGE = wp.int32(0)
SETTLE_REACHED = wp.int32(1)
SETTLE_PREVIOUS = wp.int32(2)
SETTLE_REACH_CHECK = wp.int32(3)
SETTLE_CHECKS = wp.int32(4)
SETTLE_STATE_SIZE = 5


@wp.func
def cg_settle_term(u: wp.float64, previous: wp.float64) -> wp.vec2d:
    # One entry's ``(relative change, reached)`` for a settle check: ``|u - previous| / |u|`` and
    # one where ``u`` is non-zero, zeros elsewhere (``cg_settle_change``, ``cg_solve_serial``).
    if u != wp.float64(0.0):
        return wp.vec2d(wp.abs(u - previous) / wp.abs(u), 1.0)
    return wp.vec2d(0.0, 0.0)


@wp.kernel
def cg_settle_change(
    solution: wp.array[wp.float64], previous: wp.array[wp.float64], out_settle: wp.array[wp.float64]
) -> None:
    # Whether the rounds since the last check moved the field, **per entry and relative to its own
    # value**: the largest ``|x - x_prev| / |x|`` over the entries that are non-zero, and the count
    # of those entries, into ``out_settle``'s first two slots (zeroed by the previous
    # ``cg_settle_decide``); ``previous`` is advanced to ``x`` for the next check. A residual cannot
    # say this for the heat method's diffusions, whose far field sits hundreds of orders of
    # magnitude below the source (the settle rule at ``heat._HEAT_CHECK_ROUNDS``). Both halves
    # commit one atomic per block, the ``reduce`` block fold.
    i, t = wp.tid()
    base, remaining = block_chunk_1d(solution.shape[0], i)
    if remaining <= 0:
        return
    change = wp.float64(0.0)
    reached = wp.float64(0.0)
    for k in range(t, remaining, wp.block_dim()):
        v = base + k
        u = solution[v]
        term = cg_settle_term(u, previous[v])
        change = wp.max(change, term[0])
        reached += term[1]
        previous[v] = u
    block_change = block_max(change)
    block_reached = block_sum(reached)
    if t == 0:
        wp.atomic_max(out_settle, SETTLE_CHANGE, block_change)
        wp.atomic_add(out_settle, SETTLE_REACHED, block_reached)


@wp.func
def cg_settle_verdict(
    check_rounds: wp.int32,
    change_tolerance: wp.float64,
    settle_rounds: wp.int32,
    settle: wp.array[wp.float64],
    state: wp.array[wp.int32],
) -> None:
    # ``cg_settle_decide``'s thread, once ``settle``'s first two slots hold the check's change.
    checks = settle[SETTLE_CHECKS] + wp.float64(1.0)
    settle[SETTLE_CHECKS] = checks
    change = settle[SETTLE_CHANGE]
    count = settle[SETTLE_REACHED] + wp.float64(1.0)
    settle[SETTLE_CHANGE] = wp.float64(0.0)
    settle[SETTLE_REACHED] = wp.float64(0.0)
    if count != settle[SETTLE_PREVIOUS]:
        settle[SETTLE_PREVIOUS] = count
        settle[SETTLE_REACH_CHECK] = checks
        return
    idle = (checks - settle[SETTLE_REACH_CHECK]) * wp.float64(check_rounds)
    if change < change_tolerance or idle >= wp.float64(settle_rounds):
        state[LOOP_CONDITION] = 0


@wp.kernel
def cg_settle_decide(
    check_rounds: wp.int32,
    change_tolerance: wp.float64,
    settle_rounds: wp.int32,
    settle: wp.array[wp.float64],
    state: wp.array[wp.int32],
) -> None:
    # The settle monitor's verdict, one thread: stop the round loop once a check reaches no new
    # entry *and* moved none by ``change_tolerance`` or more, or once ``settle_rounds`` rounds have
    # passed since the reached count last changed -- the bound for an entry that never settles
    # because it cancels toward zero. A check that reaches new entries never stops the loop. It
    # only ever clears ``state``'s condition, so the solve's own cap still ends it, and it clears
    # the two slots ``cg_settle_change`` accumulates into, for the next check.
    cg_settle_verdict(check_rounds, change_tolerance, settle_rounds, settle, state)


@wp.kernel
def cg_solve_serial(
    n: wp.int32,
    stride: wp.int32,
    span: wp.int32,
    update_span: wp.int32,
    n_columns: wp.int32,
    maxiter: wp.int32,
    look: wp.array[wp.vec3d],
    fold: wp.int32,
    n_blocks: wp.int32,
    update_blocks: wp.int32,
    jacobi: wp.int32,
    copy_x: wp.int32,
    check_every: wp.int32,
    tol_sq: wp.float64,
    settle: wp.int32,
    change_tolerance: wp.float64,
    settle_rounds: wp.int32,
    polynomial: wp.int32,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.Float],
    rhs: wp.array[wp.Float],
    x: wp.array[wp.Float],
    inv_diag: wp.array[wp.Float],
    steps: wp.array[wp.vec4d],
    polynomial_offsets: wp.array[wp.int32],
    polynomial_columns: wp.array[wp.int32],
    polynomial_values: wp.array[wp.float64],
    polynomial_scale: wp.array[wp.float64],
    polynomial_source: wp.array[wp.float64],
    u: wp.array[wp.Float],
    p: wp.array[wp.Float],
    s: wp.array[wp.Float],
    r: wp.array[wp.Float],
    atol_sq: wp.array[wp.float64],
    gamma_old: wp.array[wp.float64],
    alpha_old: wp.array[wp.float64],
    gamma_new: wp.array[wp.float64],
    alpha_new: wp.array[wp.float64],
    state: wp.array[wp.int32],
    settle_previous: wp.array[wp.float64],
    settle_state: wp.array[wp.float64],
    polynomial_iterate_0: wp.array[wp.float64],
    polynomial_iterate_1: wp.array[wp.float64],
    polynomial_iterate_2: wp.array[wp.float64],
    polynomial_out: wp.array[wp.float64],
    out_w: wp.array[wp.Float],
    out_partials: wp.array3d[wp.float64],
    out_coefficients: wp.array2d[wp.float64],
    out_x: wp.array[wp.Float],
    out_scaled: wp.array[wp.Float],
    out_dots: wp.array2d[wp.float64],
    out_iterations: wp.array[wp.int32],
) -> None:
    # A whole ``linalg._BatchedCg`` solve on the CPU device in one launch of one one-lane block,
    # every launch the host cadence issues, in its order: ``cg_initial``'s blocks, ``cg_seed``'s
    # columns, the Jacobi-Chebyshev polynomial's first apply (``polynomial`` set), then blocks of
    # ``check_every`` rounds (``cg_round_serial_body``, each followed by the polynomial), each
    # block trimmed against ``maxiter`` and followed by a settle check (``settle`` set:
    # ``cg_settle_change``'s entries in order and ``cg_settle_verdict``) and the host's test of the
    # loop condition, and last ``cg_capped_residual``'s columns once a block has run. On that
    # device a launch's blocks run one after another, so this is those launches' solve to the
    # bit: the settle check's maximum and count do not depend on their order. ``polynomial_out``
    # is ``u`` (the polynomial is ``float64`` only, so a ``float32`` state passes ``None`` for
    # every ``polynomial_*`` array), and ``polynomial_source`` the scaled residual ``out_scaled``.
    # The iteration's state (``u``, ``p``, ``s``, ``r``, the carried scalars, the loop's
    # ``state`` and the settle monitor's) is read and rewritten in place.
    for c in range(n_columns):
        for blk in range(n_blocks):
            cg_initial_block(
                c, blk, 0, n, stride, span, jacobi, copy_x, offsets, columns, values, rhs, x,
                inv_diag, out_x, r, out_scaled, p, s, out_partials,
            )  # fmt: skip
    for c in range(n_columns):
        cg_seed_column(
            c, 0, tol_sq, wp.float64(0.0), n_blocks, out_partials, atol_sq, gamma_new, alpha_new,
            out_iterations, state,
        )  # fmt: skip
    if polynomial != 0:
        for c in range(n_columns):
            chebyshev_polynomial_column(
                c, n, stride, steps, polynomial_offsets, polynomial_columns, polynomial_values,
                1, polynomial_scale, polynomial_source, polynomial_iterate_0,
                polynomial_iterate_1, polynomial_iterate_2, polynomial_out,
            )  # fmt: skip
    if settle != 0:
        for k in range(settle_state.shape[0]):
            settle_state[k] = wp.float64(0.0)
    first_look = wp.int32(0)
    if look.shape[0] != 0:
        first_look = wp.int32(look[0][0])
    done = wp.int32(0)
    while done < maxiter:
        block = wp.min(check_every, maxiter - done)
        if done < first_look:
            # Ends at the first look, not up to a cadence past it.
            block = wp.min(block, first_look - done)
        for _ in range(block):
            cg_round_serial_body(
                n, stride, span, update_span, n_columns, maxiter, look, fold, n_blocks,
                update_blocks, jacobi, offsets, columns, values, atol_sq, inv_diag, u, p, s, r,
                gamma_old, alpha_old, gamma_new, alpha_new, state, out_w, out_partials,
                out_coefficients, out_x, out_scaled, out_dots, out_iterations,
            )  # fmt: skip
            if polynomial != 0:
                for c in range(n_columns):
                    chebyshev_polynomial_column(
                        c, n, stride, steps, polynomial_offsets, polynomial_columns,
                        polynomial_values, 1, polynomial_scale, polynomial_source,
                        polynomial_iterate_0, polynomial_iterate_1, polynomial_iterate_2,
                        polynomial_out,
                    )  # fmt: skip
        done += block
        if settle != 0:
            change = wp.float64(0.0)
            reached = wp.float64(0.0)
            for v in range(n_columns * n):
                value = wp.float64(out_x[v])
                term = cg_settle_term(value, settle_previous[v])
                change = wp.max(change, term[0])
                reached += term[1]
                settle_previous[v] = value
            settle_state[SETTLE_CHANGE] = wp.max(settle_state[SETTLE_CHANGE], change)
            settle_state[SETTLE_REACHED] = settle_state[SETTLE_REACHED] + reached
            cg_settle_verdict(check_every, change_tolerance, settle_rounds, settle_state, state)
        if state[LOOP_CONDITION] == 0:
            break
    if done > 0:
        for c in range(n_columns):
            cg_capped_residual_column(c, 0, n, stride, maxiter, r, out_iterations, out_dots)


# The storage precisions ``_BatchedCg`` solves in: ``float64`` for every mesh operator, ``float32``
# for the ``warp.fem`` Poisson system ``reconstruction`` assembles. The matrix-free Poisson grid
# reaches ``cg_update`` at ``float32`` too, through its own mat-vec.
_CG_DTYPES = (wp.float32, wp.float64)

# ``(vector, value)`` storage pairs for the two kernels that read the operator's values, keyed so:
# the vectors' precision, and the values' -- the same, or ``float32`` values under ``float64``
# vectors for the heat diffusions' narrowed operator (``linalg._BatchedCg``'s ``narrow_values``).
_CG_STORAGE = ((wp.float32, wp.float32), (wp.float64, wp.float64), (wp.float64, wp.float32))


def _register_overloads() -> None:
    """Instantiate the generic round kernels at every storage precision, keyed by the dtype."""
    global CG_INITIAL, CG_MATVEC_DOTS, CG_ROUND_DOTS, CG_UPDATE, CG_ROUND_SERIAL
    global CG_CAPPED_RESIDUAL, CG_SOLVE_SERIAL
    f64 = wp.float64
    CG_INITIAL = OverloadTable(
        cg_initial,
        {
            (d, v): [wp.int32] * 5
            + [wp.array[wp.int32], wp.array[wp.int32], wp.array[v]]
            + [wp.array[d]] * 8
            + [wp.array3d[f64]]
            for d, v in _CG_STORAGE
        },
    )
    CG_MATVEC_DOTS = OverloadTable(
        cg_matvec_dots,
        {
            (d, v): [wp.int32] * 4
            + [wp.array[wp.int32], wp.array[wp.int32], wp.array[v]]
            + [wp.array[d]] * 2
            + [wp.array[f64]] * 2
            + [wp.array[d], wp.array3d[f64], wp.array[f64], wp.array[f64], wp.array[wp.int32]]
            for d, v in _CG_STORAGE
        },
    )
    CG_ROUND_DOTS = OverloadTable(
        cg_round_dots,
        {
            d: [wp.int32] * 2
            + [wp.array[d]] * 3
            + [wp.array[f64]] * 2
            + [wp.array3d[f64], wp.array[f64], wp.array[f64], wp.array[wp.int32]]
            for d in _CG_DTYPES
        },
    )
    CG_UPDATE = OverloadTable(
        cg_update,
        {
            d: [wp.int32] * 5
            + [wp.array[wp.vec3d]]
            + [wp.int32] * 3
            + [wp.array3d[f64], wp.array2d[f64], wp.array[f64], wp.array[f64], wp.array[f64]]
            + [wp.array[d]] * 6
            + [wp.array[wp.int32], wp.array[d], wp.array[d]]
            + [wp.array[f64], wp.array[f64], wp.array2d[f64], wp.array[wp.int32]]
            for d in _CG_DTYPES
        },
    )
    CG_ROUND_SERIAL = OverloadTable(
        cg_round_serial,
        {
            (d, v): [wp.int32] * 6
            + [wp.array[wp.vec3d]]
            + [wp.int32] * 4
            + [wp.array[wp.int32], wp.array[wp.int32], wp.array[v], wp.array[f64]]
            + [wp.array[d]] * 5
            + [wp.array[f64]] * 4
            + [wp.array[wp.int32], wp.array[d], wp.array3d[f64], wp.array2d[f64]]
            + [wp.array[d], wp.array[d], wp.array2d[f64], wp.array[wp.int32]]
            for d, v in _CG_STORAGE
        },
    )
    i32 = wp.int32
    CG_SOLVE_SERIAL = OverloadTable(
        cg_solve_serial,
        {
            (d, v): [i32] * 6
            + [wp.array[wp.vec3d]]
            + [i32] * 6
            + [f64, i32, f64, i32, i32]
            + [wp.array[i32], wp.array[i32], wp.array[v]]
            + [wp.array[d]] * 3
            + [wp.array[wp.vec4d], wp.array[i32], wp.array[i32]]
            + [wp.array[f64]] * 3
            + [wp.array[d]] * 4
            + [wp.array[f64]] * 5
            + [wp.array[i32]]
            + [wp.array[f64]] * 6
            + [wp.array[d], wp.array3d[f64], wp.array2d[f64]]
            + [wp.array[d], wp.array[d], wp.array2d[f64], wp.array[i32]]
            for d, v in _CG_STORAGE
        },
    )
    CG_CAPPED_RESIDUAL = OverloadTable(
        cg_capped_residual,
        {
            d: [wp.int32] * 3 + [wp.array[d], wp.array[wp.int32], wp.array2d[f64]]
            for d in _CG_DTYPES
        },
    )


_register_overloads()


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (TILE_1D,))


_declare_block_dims()
