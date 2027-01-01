"""
Sparse linear-algebra helpers shared by the parametrization and smoothing solvers.

Three layers:

- [`min_quad_with_fixed`][ordito.linalg.min_quad_with_fixed] and its two steps
  ([`free_partition`][ordito.linalg.free_partition],
  [`assemble_interior_system`][ordito.linalg.assemble_interior_system]) port
  ``igl::min_quad_with_fixed``: minimize a quadratic form with some degrees of freedom pinned, by
  eliminating the fixed rows/columns into a reduced symmetric system.
- [`solve_spd_columns`][ordito.linalg.solve_spd_columns] and
  [`spd_column_solver`][ordito.linalg.spd_column_solver] solve one symmetric positive-definite
  operator against several right-hand-side columns in a *single* conjugate-gradient call.
- [`eigsh`][ordito.linalg.eigsh] finds the eigenpairs of a symmetric pencil nearest a shift --
  a mesh Laplacian's spectrum -- by LOBPCG preconditioned with a shift-invert
  [`sparse_cholesky`][ordito.cholesky.sparse_cholesky] factor.

**Why batch the columns.** Solving a ``k``-column system as a Python loop of ``k`` independent
``cg`` calls costs the ``sum`` of the per-column iteration counts, and every CG iteration then
launches ``k`` separate sets of reduction and AXPY kernels.
[`replicated_operator`][ordito.linalg.replicated_operator] instead presents the *same* operator as
``k`` independent subproblems over one flat ``k * n`` vector: the solver advances all columns
together and stops on the worst-case residual, so the cost becomes ``max`` of the per-column
iteration counts with one set of vector kernels per iteration. The sparse matrix is never replicated
in memory -- the ``matvec`` issues ``k`` ``bsr_mv`` calls against the single operator.

**Whose conjugate gradient.** Every scalar ``float64`` solve runs this module's own ``_BatchedCg``
-- the column solvers at any column count, and [`solve_spd`][ordito.linalg.solve_spd] whenever its
preconditioner is one this module built -- with Warp's stopping rule; only a block operator or a
caller's own ``LinearOperator`` goes to ``warp.optim.linear.cg``. Two costs of Warp's solver decide
it. Batching is expressed to Warp as ``batch_offsets``, which makes its dot-product reduction take
a per-column path whose cost grows with the vector length; and at ``check_every=0`` it records and
instantiates a fresh conditional graph on every call, which on the small and medium systems here
costs more than the iterations do. ``_BatchedCg`` reduces per column with a two-stage tree, runs
the Chronopoulos-Gear form of the iteration -- one mat-vec with all three of its dots, then one
update, two launches a round -- and records its loop once per state, where a solve through
[`solve_spd`][ordito.linalg.solve_spd] or [`solve_spd_columns`][ordito.linalg.solve_spd_columns]
keeps one state per operator, so a later solve against the same operator only replays it.

**Determinism.** Build each operator natively at its final dtype in a *single* sparse build and
never recast or rebuild it. A rebuild re-sorts and duplicate-accumulates an order the CSR already
has; and if the rebuild's triplet buffers are ever sized off ``BsrMatrix.nnz`` (a stale *capacity*,
not the true entry count -- see ``nnz_sync()``) the buffers' tail reaches the build
uninitialized. ``Q_uu`` is assembled as a CSR
*directly*, without any triplet build, so it carries an exact ``nnz``.

**Why Jacobi.** Every solve here preconditions with ``warp.optim.linear.preconditioner(A, "diag")``.
On a cotangent Laplacian a preconditioner costing ``k`` mat-vecs per iteration cuts the iteration
count by only about ``sqrt(k)``, so total work scales as ``sqrt(k)`` -- single-level preconditioning
loses on this operator class, and only a multilevel method escapes it. IC(0) would help if it were
available, but Warp has no sparse triangular solve, and no parallel substitute keeps its advantage:
a Jacobi-sweep approximation, an exact apply parallelized by graph coloring (whose uncoalesced
access and extra launches eat most of its iteration win), and natural-ordering level sets (whose
level count swings wildly with the input's vertex numbering) are all worse than Jacobi in practice.

**The exception is a polynomial**, because the ``sqrt(k)`` argument counts mat-vecs and a solve here
is bound by *launches*: an iteration is half a dozen launches and two reductions, while one step of
a Chebyshev polynomial in ``D⁻¹ A`` is a single fused mat-vec launch.
[`chebyshev_preconditioner`][ordito.linalg.chebyshev_preconditioner] trades the iterations for
those steps and wins several-fold on long, ill-conditioned Laplacian solves -- the Poisson half of
the heat method, a graded patch -- while a short, well-conditioned one (a heat system, whose mass
term keeps it near diagonal) is faster under plain Jacobi. So it is an opt-in, taken where a caller
knows its solve is long. Chebyshev as the V-cycle's *smoother* is a separate question -- see
``_MULTIGRID_SWEEPS`` -- and so is a *squared* operator, where the polynomial is in its second-order
square root: [`squared_laplacian_preconditioner`][ordito.linalg.squared_laplacian_preconditioner].

Two further obstacles are specific to this repository. Obtuse triangles give negative cotangent
weights, so ``-L`` is often not the M-matrix IC(0) existence requires; and both
[`heat_geodesic`][ordito.heat.heat_geodesic] and
[`heat_signed_distance`][ordito.heat.heat_signed_distance] solve a ``-L`` with a genuine constant
null space, where IC(0) hits a zero pivot on the last row of every connected component.

**The multilevel option** is [`multigrid_preconditioner`][ordito.linalg.multigrid_preconditioner]:
smoothed aggregation, the one scheme that breaks the iteration count's growth with problem size
rather than paying it down by a constant factor. It is not the default, and the reason is the
*setup* rather than the cycle: building the hierarchy (one aggregation, one power iteration and
three sparse assemblies per level) has a real fixed cost, so the V-cycle wins
exactly where the solve it replaces is long enough to amortize that setup and loses on a
well-conditioned or already-fast-converging system. See
[`CG_MULTIGRID_DOMINANCE`][ordito.linalg.CG_MULTIGRID_DOMINANCE] for how the gate decides.

**A direct factorization** is the other half of the module, through
[`sparse_cholesky`][ordito.cholesky.sparse_cholesky]: its cost is a symbolic analysis and a numeric
factorization, flat regardless of conditioning, so it loses to the iteration where conjugate
gradient converges quickly and wins where it does not, or where one operator is solved many times.
A caller keeps one in an [`OperatorFactorization`][ordito.linalg.OperatorFactorization], and the
verified solves -- [`solve_spd_columns`][ordito.linalg.solve_spd_columns] given one,
[`min_quad_with_fixed`][ordito.linalg.min_quad_with_fixed] always,
[`solve_spd_settled`][ordito.linalg.solve_spd_settled] -- buy it exactly when the iteration's result
fails its check. Nothing in this module keeps a factorization across calls on its own.

Nothing cheap predicts in advance which side of the multigrid-versus-Jacobi line a system falls on,
which is why ``preconditioner="auto"`` uses a capped Jacobi probe rather than a heuristic predictor
of the iteration count; see [`CG_PROBE_ITERATIONS`][ordito.linalg.CG_PROBE_ITERATIONS]. The
aggregation keeps a strength-of-connection threshold (``_MULTIGRID_THETA``) rather than every
off-diagonal, because on a graded (anisotropic) patch keeping every off-diagonal aggregates across
the weak direction and the hierarchy converges far more slowly.

**Routing through ``"auto"`` decides from the operator, not the caller.** A hierarchy pays on a
large system that converges slowly -- a plain Laplacian with few pinned unknowns included -- and
loses to its setup on a small one or one pinned along much of its length, which Jacobi solves in a
few rounds. [`harmonic`][ordito.parametrization.harmonic] passes ``"auto"`` at ``k >= 3`` for the
iteration it falls back to when the system cannot be factored (it factors first there), and
[`min_quad_with_fixed`][ordito.linalg.min_quad_with_fixed] defaults to ``"adaptive"``, whose Jacobi
probe tells a short solve from a long one and whose escalation takes a V-cycle on a large system
([`CG_ADAPTIVE_MULTIGRID_FROM`][ordito.linalg.CG_ADAPTIVE_MULTIGRID_FROM]). At ``k = 2``
the operator is ``L M^-1 L``, which
[`squared_laplacian_preconditioner`][ordito.linalg.squared_laplacian_preconditioner] inverts as the
square of a Laplacian, and ``harmonic`` takes that instead.

A ``k=2`` biharmonic operator on a strongly graded patch is outside what any preconditioned
conjugate gradient reaches in ``float64``: its condition number nears the reciprocal of the unit
round-off, and the iteration stalls at a residual of a few percent. That is the case the verified
solves exist for -- the stalled iterate fails its check after
[`CG_FACTOR_AFTER_POLYNOMIAL_ROUNDS`][ordito.linalg.CG_FACTOR_AFTER_POLYNOMIAL_ROUNDS] rounds and
the factorization answers.

The heat system ``M - tL`` that [`heat_geodesic`][ordito.heat.heat_geodesic] solves needs no
multilevel help of its own: it converges in a small, size-independent number of iterations, because
``t = h**2`` makes it a small perturbation of the mass matrix.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import glob
import math
import os
import warnings
import weakref
from collections.abc import Callable, Generator, Sequence
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeGuard, cast, overload

import numpy as np
import warp as wp
import warp.optim.linear as wpl

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    read_array,
    read_scalar,
    read_values,
    recordable_stream,
    require_same_device,
    scan_count,
    scoped_capture,
    space_filling_order,
    summed_rows,
)
from ordito.cholesky import (
    NotPositiveDefiniteError,
    SparseCholesky,
    factorization_nbytes,
    sparse_cholesky,
)
from ordito.config import is_deterministic
from ordito.constants import TILE_1D
from ordito.kernels import array as kernel_array
from ordito.kernels import linalg as kernel_linalg
from ordito.kernels import reduce as kernel_reduce
from ordito.kernels import scatter as kernel_scatter
from ordito.kernels.algorithms import conjugate_gradient as kernel_cg
from ordito.kernels.algorithms import multigrid as kernel_mg
from ordito.kernels.algorithms import patch_relaxation as kernel_patches
from ordito.kernels.algorithms import row_products as kernel_rows

if TYPE_CHECKING:
    import numpy.typing as npt

# Relative residual tolerance used when a caller does not supply one.
CG_TOLERANCE = 1e-10

# Iteration cap as a multiple of the per-column system size, matching the callers' previous
# hand-rolled ``maxiter=10 * n``.
CG_MAXITER_FACTOR = 10

# The componentwise backward error ``|b - A x|_i / (|A| |x| + |b|)_i`` a settled iterate of
# ``solve_spd_settled`` may carry anywhere before the solve falls back to a direct factorization.
# A genuinely settled iterate sits orders of magnitude below it; one that "settled" on round-off
# (a strongly graded mesh, a scan with slivers) sits at one.
SETTLE_BACKWARD_ERROR = 1e-6

# ``_relax_in_patches``: the componentwise backward error it leaves (a round is asked for only
# above ten times it), the shares of hard and of slow patches (``kernels/algorithms/
# patch_relaxation.TRIAL_HARD_STEPS``) from which an operator is factored and iterated instead,
# its round limit, first batch of rounds and rounds a readback after it, and the readbacks in a row
# that find no fewer patches unsettled at which it gives up. A front crosses ``sqrt(n_patches)``
# patches or so and the rows behind it take ~15 rounds more.
#
# 2026-12-28, ``heat_geodesic`` against the settled iteration: 0.61-0.78x where the patches settle
# (every benchmark mesh but the needle ones), 0.63-0.76x where the hard share factors at once
# (``saddle_graded``, ``dragon``, ``happy_buddha``: the iteration was going to fail), 0.9-1.1x on a
# 500-vertex mesh of needles. The slow share: at four times the default time 24 of 70 (``saddle``),
# 62 of 141 (``bunny``) and 10 of 19 (``saddle_small``) are slow and settle, 0.65-0.84x; at thirty
# times it nearly all are and none settles, 1.02-1.08x for having asked.
_PATCH_TOLERANCE = 1e-10
_PATCH_HARD_SHARE = 0.2
_PATCH_SLOW_SHARE = 0.55
_PATCH_ROUNDS = 40
_PATCH_ROUNDS_PER_WIDTH = 4.0
_PATCH_FIRST_ROUNDS = 8
_PATCH_ROUNDS_PER_READ = 4
_PATCH_STALLED_READS = 3

# Componentwise backward error the direct fallback refines to.
SETTLE_DIRECT_TOLERANCE = 1e-12

# The marched solve ``solve_spd_settled`` falls back to where a factorization is refused
# (``_march_settled``; the choices are priced in ``kernels/linalg.py``'s march section). A band
# entry is finished at ``_MARCH_RESOLVED`` e-folds or fewer below the band's peak, which a band
# solve to ``_MARCH_TOLERANCE`` resolves, and ``_MARCH_MARGIN`` or more above its outer layer,
# where the zero the band stands on no longer moves it.
_MARCH_RESOLVED = 14.0
_MARCH_MARGIN = 16.0
_MARCH_TOLERANCE = 1e-14
# A row below that is finished with a neighbour this many times past it (a vector's near-zero
# component, a sign change): ``e^4``, well past a smooth front's decay over a hop.
_MARCH_DOMINATED = math.exp(4.0)
# Hops the first band grows; each band's count is rescaled from the last band's span in e-folds
# (peak over outer layer) toward ``_MARCH_RESOLVED + _MARCH_MARGIN``, within a factor of
# ``_MARCH_GROWTH`` up and two down: an operator's decay a hop is its own.
_MARCH_FIRST_HOPS = 32
_MARCH_GROWTH = 4
# Band rows from which a CUDA band is solved under ``_solve_large_band``'s escalation to a V-cycle
# rather than plain Jacobi. A sliver-laden scan's bands take ~1 000-1 800 Jacobi rounds, and from
# here a V-cycle's setup costs less than the rounds it saves; below it the setup is most of a
# band's solve (``kernels/linalg.py``'s march section prices it).
_MARCH_MULTIGRID_FROM = 1 << 17
# Threads of a CUDA band-growth launch, which stride a hop's entries: the hop's length is on the
# device only.
_MARCH_HOP_THREADS = 1 << 16
# Bytes a row above every scalar mesh operator's factorization peak measured (the heat systems
# need 3.6-7.7 KiB a row; a vector heat system's expansion 6.7-10 KiB a scalar row, so twice this
# for a ``wp.mat22d`` operator), so an operator of fewer than ``CHOLESKY_MEMORY_BUDGET`` over this
# many rows fits, and ``solve_spd_settled`` asks a larger one's analysis before iterating: past the
# budget it marches at once (``kernels/linalg.py``'s march section prices it).
_FACTOR_ROW_BYTES = 8192
# And bytes a row below every one measured, so that a larger operator is past the budget with no
# analysis (124 ms on ``lucy``): a tube eight vertices around needs 1.2 KiB a row at 2.2 M rows, one
# of 128 3.0, spheres of 164 k to 2.6 M vertices 3.7 to 4.7.
_FACTOR_ROW_BYTES_LEAST = 1024
# And about what a row of a surface ordered by its positions takes (3.7 to 4.7 KiB): the size to
# which an operator with positions is expected to fit.
_FACTOR_ROW_BYTES_ORDERED = 4096
# And what factoring a surface's operator ordered by its positions is worth in Jacobi rounds (by its
# rows on CUDA, ``_rounds_worth``; at every size on the CPU), and how many times that without them.
# On CUDA, pinned cotangent Laplacians of seven meshes of 2.5 k to 164 k vertices with 0.03 to 30 %
# pinned take 1.03x at 0.8 times these limits, 1.01x at 1.2 and 1.02x at 1.45: a solve just under
# them is iterated in half the factorization's time, and every longer one pays for the rounds tried.
# (The escalation that runs without positions is cheaper still on a regular mesh, 0.65-0.95x from
# 250 to 700 rounds, and up to 70x dearer on the needles of a scan, whose 3 000 to 9 000 rounds the
# look at round 20 predicts as the 100 to 200 it predicts for the others: with positions the
# factorization always follows.) On the CPU, iterated to the end, they cost as much as factoring
# them at 40 rounds of 2.5 k and 15 to 25 of 5 k to 160 k: with 1 to 95 % of the vertices of seven
# meshes pinned, a limit of 16 took 0.79x the time of one of 70 that grew with the rows (0.85x
# without positions), 24 0.81x and 20 0.80x.
_FACTOR_ROUNDS_CUDA = (190, 22_000, 290)
_FACTOR_ROUNDS_CPU = 16
_FACTOR_ROUNDS_UNORDERED = 1.6
# Rounds times rows a CPU factorization costs at the least, however small the system: 65 rounds of
# 920 rows.
_FACTOR_LEAST_ROW_ROUNDS_CPU = 60_000
# From where a CPU probe a factorization replaces looks (``CG_PROBE_LOOK_FROM`` for the others): at
# round 20 the trial alone would be past what the factorization is worth there.
_FACTOR_LOOK_FROM_CPU = 5

# Rounds a solve holding a fallback factorization (``solve_spd_columns(factorization=...)``, which
# every ``min_quad_with_fixed`` solve does) iterates before it stops and factors instead: the rent
# of a rent-or-buy choice. This budget is in rounds of one mat-vec or about (``"diag"``, and the
# Jacobi probe ``"adaptive"`` starts with: a 50 %-pinned graded patch settles in 96 of them, 3.4x
# cheaper than factoring it) or of a multigrid cycle; it stops a solve that is not converging -- a
# biharmonic system with a condition number near 1e17 stalls at a few percent residual for its
# whole ``10 n`` cap -- long before the cap would.
CG_FACTOR_AFTER_ROUNDS = 1000

# The same rent for a solve under a polynomial preconditioner (``"chebyshev"``, a
# ``SquaredLaplacianPreconditioner``), whose round is a degree-12 polynomial's dozen mat-vecs: a
# factorization and its solve cost about 60-80 such rounds on CUDA from 1.6 k to 330 k vertices,
# so the rent is that price. On the parametrization systems, against the general budget: graded
# patches 0.25-0.65x (a 1.6 k-vertex graded biharmonic system 0.11x: it ran its whole 1 000
# rounds), every solve converging inside 64 rounds at par, the worst case a solve just past it
# (a 330 k-vertex hemisphere, 99 rounds) 1.27x.
CG_FACTOR_AFTER_POLYNOMIAL_ROUNDS = 64

# The componentwise backward error ``|b - A x|_i / (|A| |x| + |b|)_i`` a verified solve's iterate
# may carry anywhere -- or 100 times the solve's tolerance, if that is larger -- before the solve
# falls back to its factorization. A converged iterate at a relative residual of ``1e-8`` sits at
# 5e-9 to 2.2e-7 on the parametrizations' systems; one that is not the system's answer at 1e-2.
VERIFIED_BACKWARD_ERROR = 1e-6

# How often the conjugate-gradient loop tests the residual against the tolerance. ``0`` means
# "every iteration, on device": ``warp.optim.linear`` then drives the loop with ``wp.capture_while``
# and an on-device condition kernel, with no host readback at all. See the ``check_every`` parameter
# docs for the measurements and for the return-type consequence.
CG_CHECK_EVERY = 0

# Rounds a solve with a positive ``check_every`` drives from the host before it hands the rest of
# its loop to the device. Every cadence takes the same rounds, so past the first few the host's
# reads only cost: at a cadence of 1 a solve of 43 rounds takes 0.67x its host loop's time, one of
# 94 0.55x and one of 4 000 0.44x, at a cadence of 10 0.76-0.83x, the first solve of a state, which
# records the loop, included from 43 rounds on. A solve of 15 rounds never leaves the host, whose
# loop wins there: a conditional graph has a fixed cost a launch.
CG_HOST_ROUNDS = 16

# Rounds the device-side loop runs between two tests of its condition, under Jacobi. A test costs
# about 3.4 us on device, a quarter of a small system's round, and a round past the one that stopped
# the loop returns from both its launches at once (``conjugate_gradient.cg_round_idle``); but a
# round costs the host about seven tests to record, once a state. At 1 / 2 / 4 / 10 rounds, 17 k
# rows: 397-round solves 5.8 / 5.0 / 4.7 / 4.4 ms, 3 007-round ones 45.7 / 40.9 / 38.6 / 37.2. Fresh
# solves of 10 to 20 rounds are within 0.1 ms at 4 and lose 0.2 at 10.
CG_ROUNDS_PER_TEST = 4
# The same for a probe, which is short and mostly recorded for one system.
_CG_PROBE_ROUNDS_PER_TEST = 2
# And for a solver built to be called again and again on a warm start (``spd_column_solver``), whose
# solves are of a few rounds each: ``filter_normals(method="meshlib")`` takes 1.7 ms at 1, 1.8 at 2,
# 2.0 at 4 and 2.8 at 10.
_CG_WARM_ROUNDS_PER_TEST = 1

# When ``preconditioner="adaptive"``'s Jacobi probe gives up. From ``CG_PROBE_LOOK_FROM`` rounds on
# it predicts, from how far the residual has come, the rounds it takes in all, and stops where the
# method that follows costs less (``_rounds_worth``; it runs to twice that at most). The loop looks
# for itself (``kernels/algorithms/conjugate_gradient.cg_look_factor``), so a probe that goes on
# pays nothing. By 20 rounds the prediction is within a tenth on well-conditioned cotangent
# Laplacians, and too small but still past the limit on nearly every one of 200 rounds or more; a
# prediction that grows is caught at a later look, and one near its end is let finish.
CG_PROBE_LOOK_FROM = 20
# What the escalation is worth, as ``_rounds_worth`` reads it: the rounds up to a size, that size,
# and the most. The Chebyshev polynomial and the V-cycle each cost a setup a short solve -- a
# warm-started ``arap`` step, a system pinned along half its unknowns -- does not earn back, and the
# setup grows faster with the rows than a round does. Against a fixed 150 rounds with one look at
# 50, those of pinned systems of 1 k to 164 k rows take 0.49-1.0x on CUDA.
CG_ESCALATION_ROUNDS = (100, 12_000, 230)

# What a verified adaptive solve does when it converged and only the backward-error test failed, as
# with half a cotangent Laplacian's vertices pinned: a few coordinates near zero are not solved to
# their own size. It goes on for at most this many rounds towards this share of its tolerance, and
# is factored only if the test still fails. On spheres and saddles with 30 to 80 % pinned, 9 to 22
# rounds settled all of 15 such solves; a share of 1e-2 left 6 of them to the factorization, 1e-3
# one. At 50 % it takes 0.4-0.6x of going on to factor, 0.09-0.56x with no positions given.
CG_POLISH_ROUNDS = 40
CG_POLISH_TOLERANCE = 1e-4

# Rows from which ``preconditioner="adaptive"`` escalates to a multigrid V-cycle rather than the
# Chebyshev polynomial. A solve its probe did not finish is a long one, and on a large system the
# V-cycle's setup is the cheaper half: ``min_quad_with_fixed`` on a cotangent Laplacian, CUDA,
# new/old, a 1 M-vertex disk pinned along its rim 0.16x, ``icosphere(8)`` (655 k) with 0.1 / 1 %
# pinned 0.48x / 0.63x, a 160 k disk 0.51x, ``icosphere(7)`` 0.76x; the systems that finish inside
# the probe (10-50 % pinned) unchanged. Below it the polynomial stays: on 17-41 k rows the V-cycle
# alone lost to it 1.4-2.6x but on the graded saddle, where it won 0.6x.
CG_ADAPTIVE_MULTIGRID_FROM = 50_000

# Tiles per column up to which a conjugate-gradient round's update folds the dots' second stage
# itself -- each block re-reading its column's ``blocks`` partials through the same fixed tree, so
# every block agrees on ``alpha`` and ``beta`` with no launch between it and the mat-vec -- and
# above which a finalize launch does it once. The redundant fold costs ``blocks`` reads per block,
# so ``blocks`` squared per round: at 256 tiles (65 536 unknowns a column at ``CG_TILE`` 256) that
# is under two megabytes out of L2, against the one launch a round it removes. Warp exposes no
# grid-wide fence, so the last-block-done pattern that would make the fold free is not available.
CG_FOLD_MAX_BLOCKS = 256

# Mean stored entries a row above which a conjugate-gradient round forms ``A u`` with
# ``warp.sparse.bsr_mv`` and reduces its dots in a launch of their own, instead of one lane a row
# fused with the reduction. Measured on 400 000-row random-pattern ``float32`` operators, against
# ``bsr_mv``'s lane-per-row kernel: the fused kernel wins at 8 entries a row (0.042 ms against
# 0.064), ties at 16 (0.072 / 0.070) and loses from there (0.22 against 0.13 at 32, 0.82 against
# 0.64 at 128) -- its block-wide reduction holds every lane until the block's longest row is done.
# Mesh Laplacians sit near 7 and keep the fused kernel; ``warp.fem``'s Poisson systems sit near 26.
# Applies only past ``CG_FOLD_MAX_BLOCKS``, where a round is bound by bytes rather than launches.
CG_HEAVY_ROW_ENTRIES = 16

# Mean entries a row above which that ``bsr_mv`` takes Warp's block-per-row kernel, 64 lanes a
# row, rather than its lane-per-row one: the two tie at 64 (0.25 / 0.27 ms) and the block-per-row
# kernel is 2x ahead at 128. Chosen here rather than by ``bsr_mv``'s own heuristic, which reads the
# ``nnz`` *capacity* -- 4.5x the true count on the ``warp.fem`` system that motivated this.
_HEAVY_ROW_TILED_ENTRIES = 64
_HEAVY_ROW_TILE = 64
# Both kernels those rounds launch are Warp's generic ones, and a process solving in both
# precisions would otherwise rebuild each kernel's module at its second dtype.
kernel_linalg.register_bsr_mv_overloads(_HEAVY_ROW_TILE)

# Rows per column up to which a solve under Jacobi or the squared-Laplacian polynomial runs as one
# launch, one block per column (``kernels/algorithms/conjugate_gradient.cg_one_block``), instead of
# a recorded ``_BatchedCg``: a round then costs block barriers rather than replayed graph nodes,
# and a fresh system pays no recording. The whole column lives in one SM, so the round grows with
# the column where a replayed round stays flat. Measured on Jacobi-preconditioned heat systems
# against an already-recorded ``_BatchedCg`` (its best case), 30 and 150 rounds: 1.5-1.8x at 642
# rows and one column, 1.8-2.1x at three, and a loss from ~1 200 rows at one column (0.85x at
# 1 589) and ~1 900 at three. A fresh system's recording, which this skips, moves the crossover
# up; 1 024 keeps every measured single-column case a win. ``CG_ONE_BLOCK_WIDE_FROM`` rows and up
# take the wider block (512 against 256 lanes: 0.84 against 0.97 ms at 1 000 rows).
CG_ONE_BLOCK_MAX_ROWS = 1024
# The same gate on the CPU device, where a block is one lane walking every row as every kernel
# there does: the column's size costs the one-block solve nothing a ``_BatchedCg`` round does not
# pay too, and it saves that round's two launches and the host cadence's readbacks. Jacobi heat
# systems, three columns, against ``_BatchedCg`` at the host cadence: 0.56x at 2 562 rows, 0.70x
# at 10 242, 0.75x at 40 962, the same round counts.
CG_ONE_BLOCK_MAX_ROWS_CPU = 2**31 - 1
CG_ONE_BLOCK_WIDE_FROM = 768
_CG_ONE_BLOCK_NARROW = 256
_CG_ONE_BLOCK_WIDE = 512
kernel_array.declare_block_dims(kernel_cg.cg_one_block, (_CG_ONE_BLOCK_NARROW, _CG_ONE_BLOCK_WIDE))

# Solver states kept per operator by ``_cached_solver``. One operator is normally solved under one
# configuration; the bound is there so a long-lived operator solved under many cannot accumulate
# device memory without limit.
_SOLVER_CACHE_ENTRIES = 4

# Cadence substituted for ``check_every=0`` on a device without conditional CUDA graphs, where Warp
# cannot test the residual on device and would otherwise run every solve to ``maxiter``. Warp's own
# default, and what this module shipped before the device-side check became the default.
CG_CHECK_EVERY_FALLBACK = 10
# Whether ``warp.optim.linear``'s CPU solvers stop at convergence under ``check_every=0``
# (GH-2222, Warp 1.20); before, they ran every solve to ``maxiter``.
_WARP_CPU_SOLVERS_STOP_ON_DEVICE = tuple(int(part) for part in wp.__version__.split(".")[:2]) >= (
    1,
    20,
)

# Jacobi iterations ``preconditioner="auto"`` runs before it escalates to a multigrid hierarchy, on
# the systems its gate (``CG_MULTIGRID_DOMINANCE`` below) did not already send straight to one. This
# cap is the *fallback* branch and runs unchanged on every system the gate declines.
#
# It is a cap, not a predictor: nothing cheap distinguishes in advance a system that benefits from a
# hierarchy from one that does not, on axes like size, iteration count or the probe's own
# convergence rate, so a system that converges inside the cap never pays for a hierarchy setup and
# runs at exactly Jacobi's speed. That is conservative -- it forgoes the hierarchy's benefit on
# systems that converge just inside the cap -- and deliberately so: escalating early or not at all
# is better than escalating from a mid-range cap, which pays for both the probe and the hierarchy
# setup without benefiting from either. The escalated solve does not meaningfully reuse the probe's
# iterates either, since Jacobi leaves a residual a V-cycle still has to work down from scratch. The
# axis that actually separates the two classes is a property of the operator, not of the probe --
# see ``CG_MULTIGRID_DOMINANCE``.
CG_PROBE_ITERATIONS = 2000

# The gate ``preconditioner="auto"`` applies *before* the probe above: a system that clears it goes
# straight to a multigrid hierarchy and never runs a Jacobi iteration, and one that does not falls
# through to ``CG_PROBE_ITERATIONS`` unchanged. So the gate can only ever *remove* a probe, which is
# what makes it safe: on a system it declines, ``"auto"`` behaves exactly as it did before it
# existed.
#
# The axis is the operator's off-diagonal dominance, not its size: ``max_i sum_{j != i} |A_ij| /
# A_ii``, one kernel and one max-reduction over the assembled system (``_offdiagonal_dominance``).
# Smoothed aggregation's advantage over Jacobi grows with how much weight a row carries off its
# diagonal, so this is the operator property the V-cycle is actually paid for.
CG_MULTIGRID_MIN_UNKNOWNS = 1500

# Free unknowns above which a merely *moderate* dominance is enough to skip the probe -- the
# well-shaped regular meshes, where conjugate gradient's growth in the mesh size is the whole
# problem. Paired with ``CG_MULTIGRID_SIZE_FLOOR`` below, which keeps this branch from firing on an
# operator class it was not calibrated on.
CG_MULTIGRID_LARGE_UNKNOWNS = 7000

# Dominance floor under which the size branch above does **not** fire, however large the system.
#
# The size branch is the operator-class-specific half of the gate: it transfers to well-shaped
# regular meshes but not to every large system. A plain Laplacian's rows nearly sum to zero (a
# uniform-weight parametrization, a raw cotangent system) and does not need a hierarchy at any size
# -- it needs iterations -- while a squared or coupled operator does. Without this floor the size
# branch alone would fire on any large system regardless of conditioning.
CG_MULTIGRID_SIZE_FLOOR = 1.9

# Off-diagonal dominance above which ``"auto"`` skips its probe, given at least
# ``CG_MULTIGRID_MIN_UNKNOWNS`` unknowns.
CG_MULTIGRID_DOMINANCE = 2.15

# ``eigsh``'s block carries ``k + max(EIGSH_GUARD_MIN, k // EIGSH_GUARD_DIVISOR)`` vectors (at most
# ``n``); a Krylov basis hands over as many Ritz pairs. In the block iteration the vectors past the
# ``k`` wanted set the convergence rate, which goes as the ratio of the
# ``k``-th wanted distance from the shift to the first unwanted one; each costs a share of every
# dense product, which grows as the block's square.
EIGSH_GUARD_MIN = 8
EIGSH_GUARD_DIVISOR = 4

# The shift-invert operator is factored at ``sigma`` moved outward, off the spectrum, by this
# fraction of the pencil's mean distance from ``sigma`` (``tr(M^-1 A) / n - sigma``), so that an
# eigenvalue at ``sigma`` itself -- a Laplacian's zero -- leaves it definite. The mean is set by
# the operator's largest eigenvalues, seven orders of magnitude above a graded mesh's first nonzero
# one, so a larger move is no longer small beside that one and costs iterations.
#
# Its inverse is the factor's condition number, whose rounding is the least residual a Krylov basis
# reaches: at 1e-10 / 1e-9 / 3e-9 / 1e-8 up to 5e-8 / 4e-9 / 2e-9 / 4e-10. So that basis takes the
# larger one, which costs it no step where 1e-8 costs two to four; the block iteration works on
# residuals, reaches any tolerance with the smaller, and one or two pairs took it 1.3-1.6x longer
# with the larger.
_EIGSH_SHIFT = 1e-10
_EIGSH_KRYLOV_SHIFT = 3e-9
# The projected eigenproblem's basis is scaled to a unit ``M``-Gram diagonal and orthonormalized on
# the host by a Cholesky factor whose squared pivots must all exceed ``_EIGSH_CHOLESKY_PIVOT``.
# Where one does not, the directions beside the block are first replaced by orthonormal
# combinations, dropping those with under ``_EIGSH_COMPLEMENT_RANK`` of a unit vector's square left,
# and the Gram is formed again (Stathopoulos and Wu's SVQB, whose drop by ``_EIGSH_RANK`` of the
# largest eigenvalue is still the last resort). Without that second pass 50 pairs of a 40 k-vertex
# icosphere stalled at a residual of 1e-5, its null mode taking the Gram's rounding.
_EIGSH_CHOLESKY_PIVOT = 1e-6
_EIGSH_COMPLEMENT_RANK = 1e-12
_EIGSH_RANK = 1e-10
# A dense product splits its ``n`` rows into chunks so that the launch holds about this many
# threads, and into at most ``2 sqrt(n)``: one thread adds a sum's chunks up, at about a quarter of
# what a chunk's row costs. Swept over 2**12 to 2**16 and one to four times ``sqrt(n)`` on 18 k to
# 164 k rows, 1 to 20 pairs.
_EIGSH_GRAM_THREADS = 1 << 15
# Seeds of the start block and of the probe each eigenvector's sign is fixed against.
_EIGSH_SEED = 20261126
# ``eigsh`` starts from a block Krylov basis (``_KrylovBasis``), whose first Ritz problem comes
# after this many steps and this share of a step a wanted pair: 5 / 20 / 50 pairs of surfaces of
# 2.5 k to 164 k vertices pass ``tol=1e-8`` after 9-10 / 15-20 / 27-31.
_EIGSH_KRYLOV_STEPS = (7, 0.4)
# A tighter ``tol`` goes to the random start block at once: such a basis cannot reach it.
_EIGSH_KRYLOV_TOLERANCE = 5e-9
# Fewer wanted pairs than this go to the random start block, which finds one or two in a round or
# two; three take a basis 0.75-1.0 of the time.
_EIGSH_KRYLOV_FROM = 3
# The passes a new block may take before one leaves it orthonormal, and the threads of its products.
_KRYLOV_PASSES = 4
_KRYLOV_GRAM_THREADS = 1 << 15
# The most steps the check for missed copies of a repeated eigenvalue takes (3-7 there).
_EIGSH_CHECK_STEPS = 10


def min_quad_with_fixed(
    q: odt.SparseMatrix,
    fixed_mask: wp.array[wp.bool],
    fixed_values: odt.ArrayNdFloat64,
    *,
    tol: float = CG_TOLERANCE,
    check_every: int = CG_CHECK_EVERY,
    preconditioner: str = "adaptive",
    solver: str = "iterative",
    coordinates: wp.array[wp.vec3] | None = None,
) -> tuple[odt.Array2dFloat, wp.array[wp.int32], int]:
    """
    Minimize a quadratic form with pinned degrees of freedom.

    Eliminates the fixed degrees of freedom from ``0.5 x' Q x`` and solves the reduced symmetric
    system ``Q_uu x_u = -Q_ub bc`` for every right-hand-side column at once. Handles both shapes the
    parametrization solvers need: several *independent* columns over ``n_vertices`` unknowns
    (``harmonic`` / ``tutte``, one column per UV coordinate) and a single *coupled* column over
    ``2 * n_vertices`` unknowns (``lscm``).

    The solve is verified: it runs as
    [`solve_spd_columns`][ordito.linalg.solve_spd_columns] does with a ``factorization``, so a
    conjugate-gradient result that has not converged within
    [`CG_FACTOR_AFTER_ROUNDS`][ordito.linalg.CG_FACTOR_AFTER_ROUNDS] rounds
    ([`CG_FACTOR_AFTER_POLYNOMIAL_ROUNDS`][ordito.linalg.CG_FACTOR_AFTER_POLYNOMIAL_ROUNDS] under
    ``"chebyshev"``), or fails the
    componentwise backward-error test, is replaced by a solve through a
    [`sparse_cholesky`][ordito.cholesky.sparse_cholesky] factorization of ``Q_uu``, built for the
    call and dropped. Under ``"adaptive"`` a solve its Jacobi probe does not finish is factored
    there and then where ``coordinates`` are given, or on the CPU, if the system is likely to fit
    the memory budget.

    Parameters
    ----------
    q
        ``(n_dofs, n_dofs)`` symmetric positive-semi-definite operator, ``float64``.
    fixed_mask
        ``(n_dofs,)`` mask: ``True`` marks a pinned degree of freedom.
    fixed_values
        ``(n_rhs, n_dofs)`` prescribed values, ``float64``; only the entries where ``fixed_mask``
        is ``True`` are read.
    tol
        Relative residual tolerance for the conjugate-gradient solve.
    check_every
        Iterations between residual tests, forwarded to
        [`solve_spd_columns`][ordito.linalg.solve_spd_columns]. The default tests on device every
        iteration; see there for the tradeoff. This entry point's own return type does not depend
        on it — the solver's ``(iterations, residual, atol)`` triple is not surfaced here.
    preconditioner
        Forwarded to [`solve_spd_columns`][ordito.linalg.solve_spd_columns]. ``"adaptive"`` (the
        default) because the eliminated operator is usually a plain Laplacian, whose solve is short
        when many degrees of freedom are pinned and long when few are -- the one case Jacobi wins,
        the other the polynomial does on a small system and a V-cycle on a large one, with a probe
        to tell them apart.
    solver
        ``"iterative"`` (the default) runs the verified conjugate gradient above. ``"direct"``
        factors ``Q_uu`` first and solves by the factorization, iterating (verified, to the full
        cap) only when it cannot be factored: the choice for a system whose iteration is known to
        be long or inaccurate, such as a ``k >= 3`` polyharmonic operator.
    coordinates
        ``(n_points,)`` positions for the factorization's geometric ordering, degree of freedom
        ``i`` at point ``i mod n_points`` -- a mesh's vertices for a vertex operator, or for one
        stacking per-vertex components as ``lscm`` does. ``None`` orders by the pattern alone.

    Returns
    -------
    solution : odt.Array2dFloat
        ``(n_rhs, n_free)`` solved values for the unpinned degrees of freedom.
    free_map : wp.array[wp.int32]
        ``(n_dofs,)`` compact remap of the unpinned degrees of freedom.
    n_free : int
        Number of unpinned degrees of freedom.

    Raises
    ------
    ValueError
        If ``solver`` is not ``"iterative"`` or ``"direct"``, ``preconditioner`` is not a name
        [`solve_spd_columns`][ordito.linalg.solve_spd_columns] accepts, ``q`` is not
        ``(n_dofs, n_dofs)`` for ``fixed_mask``'s ``n_dofs``, or ``fixed_values`` does not have
        ``n_dofs`` columns.
    TypeError
        If ``fixed_values`` is not a rank-2 ``wp.float64`` array.
    RuntimeError
        If ``q``, ``fixed_mask``, ``fixed_values`` and ``coordinates`` are not all on one device.

    Warns
    -----
    UserWarning
        When neither the iteration nor a factorization reaches a verified solution: ``Q_uu`` is
        over [`CHOLESKY_MEMORY_BUDGET`][ordito.cholesky.CHOLESKY_MEMORY_BUDGET] or not definite in
        ``float64``, and conjugate gradient fails to converge within ``CG_MAXITER_FACTOR * n_free``
        iterations.

    Notes
    -----
    The elimination is ``igl::min_quad_with_fixed``'s, without its ``Aeq`` linear-equality block --
    no caller here needs one.

    When every degree of freedom is pinned (``n_free == 0``) the prescribed values are the whole
    answer: an empty solution is returned without a solve, so this case also works on the CPU.
    Reconstructing the full field from ``solution`` / ``free_map`` is left to the caller's scatter.

    See Also
    --------
    [`free_partition`][ordito.linalg.free_partition]
    [`assemble_interior_system`][ordito.linalg.assemble_interior_system]
    [`solve_spd_columns`][ordito.linalg.solve_spd_columns]

    Examples
    --------
    Minimizing the Dirichlet energy ``-L`` with the boundary of a flat grid fixed to its ``x``
    coordinates: the harmonic interpolant is linear, so the free values are the interior ``x``
    coordinates:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(8, 8))
    L = od.laplacian.cotmatrix(vertices, faces, dtype=wp.float64)
    Q = od.energies.k_harmonic(L, k=1)  # -L
    mask = np.zeros(vertices.shape[0], dtype=bool)
    mask[od.boundary.longest_boundary_loop(vertices, faces).numpy()] = True
    x = vertices.numpy()[:, 0].astype(np.float64)
    solution, free_map, n_free = od.linalg.min_quad_with_fixed(
        Q, wp.array(mask, dtype=wp.bool), wp.array(x[None, :], dtype=wp.float64)
    )
    print(solution.shape, n_free)  # (1, 36) 36
    print(np.allclose(solution.numpy()[0], x[~mask]))  # True
    ```
    """
    require_same_device(
        q=q, fixed_mask=fixed_mask, fixed_values=fixed_values, coordinates=coordinates
    )
    _require_fixed_values(fixed_values, fixed_mask.size, "min_quad_with_fixed")
    if solver not in ("iterative", "direct"):
        raise ValueError(
            f'min_quad_with_fixed: unknown solver {solver!r}, expected "iterative" or "direct".'
        )
    _require_preconditioner_name(preconditioner, "min_quad_with_fixed")
    return MinQuadWithFixedData._solved_once(  # pyright: ignore[reportPrivateUsage]
        q,
        fixed_mask,
        coordinates,
        odt.as_array2d(fixed_values, wp.float64),
        factor=solver == "direct",
        tol=tol,
        check_every=check_every,
        preconditioner=preconditioner,
    )


def min_quad_with_fixed_precompute(
    q: odt.SparseMatrix,
    fixed_mask: wp.array[wp.bool],
    *,
    coordinates: wp.array[wp.vec3] | None = None,
) -> MinQuadWithFixedData:
    """
    Factor ``min_quad_with_fixed``'s reduced system once, for any number of later solves.

    Extracts ``Q_uu`` for the degrees of freedom ``fixed_mask`` leaves free and factors it
    ([`sparse_cholesky`][ordito.cholesky.sparse_cholesky]); the returned data then solves the
    minimization for any pinned values in a handful of launches. ``igl::min_quad_with_fixed``'s
    precompute / solve split, without its ``Aeq`` block.

    Parameters
    ----------
    q
        ``(n_dofs, n_dofs)`` symmetric positive-semi-definite operator, ``float64``. Held by the
        returned data, which reads it on every solve.
    fixed_mask
        ``(n_dofs,)`` mask: ``True`` marks a pinned degree of freedom. Copied.
    coordinates
        ``(n_points,)`` positions for the factorization's ordering, as
        [`min_quad_with_fixed`][ordito.linalg.min_quad_with_fixed] takes them.

    Returns
    -------
    MinQuadWithFixedData
        The factored system. When ``Q_uu`` cannot be factored (over
        [`CHOLESKY_MEMORY_BUDGET`][ordito.cholesky.CHOLESKY_MEMORY_BUDGET], or not definite) it
        holds no factorization and its solves run ``min_quad_with_fixed``'s verified iteration.

    Raises
    ------
    ValueError
        If ``q`` is not ``(n_dofs, n_dofs)`` for ``fixed_mask``'s ``n_dofs``.
    RuntimeError
        If ``q``, ``fixed_mask`` and ``coordinates`` are not all on one device.

    See Also
    --------
    [`MinQuadWithFixedData`][ordito.linalg.MinQuadWithFixedData]
    [`min_quad_with_fixed`][ordito.linalg.min_quad_with_fixed]

    Examples
    --------
    Factor once, then solve for both coordinates of a flat grid's boundary at once:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(8, 8))
    Q = od.energies.k_harmonic(od.laplacian.cotmatrix(vertices, faces, dtype=wp.float64), k=1)
    mask = np.zeros(vertices.shape[0], dtype=bool)
    mask[od.boundary.longest_boundary_loop(vertices, faces).numpy()] = True
    data = od.linalg.min_quad_with_fixed_precompute(
        Q, wp.array(mask, dtype=wp.bool), coordinates=vertices
    )
    print(data.factored, data.n_free)  # True 36
    xy = vertices.numpy()[:, :2].T.astype(np.float64)
    solution, free_map, n_free = data.solve(wp.array(xy, dtype=wp.float64))
    print(solution.shape, np.allclose(solution.numpy(), xy[:, ~mask]))  # (2, 36) True
    ```
    """
    require_same_device(q=q, fixed_mask=fixed_mask, coordinates=coordinates)
    system = MinQuadWithFixedData(q, fixed_mask, coordinates, factor=True)
    if system.factorization is not None:
        _solved_repeatedly(system.factorization)
    return system


class MinQuadWithFixedData:
    """
    ``min_quad_with_fixed``'s reduced system for one pinned set, factored, for repeated solves.

    Built by [`min_quad_with_fixed_precompute`][ordito.linalg.min_quad_with_fixed_precompute].
    [`solve`][ordito.linalg.MinQuadWithFixedData.solve] answers the minimization for new pinned
    values -- only the right-hand side is formed again -- and
    [`matches`][ordito.linalg.MinQuadWithFixedData.matches] tells a caller whether a mask pins
    the set this was built for.

    Attributes
    ----------
    q : odt.SparseMatrix
        The full operator.
    fixed_mask : wp.array[wp.bool]
        ``(n_dofs,)`` the pinned set, a copy of the one given.
    free_map : wp.array[wp.int32]
        ``(n_dofs,)`` compact remap of the free degrees of freedom.
    n_free : int
        Number of free degrees of freedom.
    factorization : OperatorFactorization | None
        The reduced operator's factorization slot; ``None`` when every degree of freedom is pinned.

    Notes
    -----
    Holds the reduced operator and its factorization, device memory of the order of the
    operator's fill-in, until [`release`][ordito.linalg.MinQuadWithFixedData.release] or until it
    is dropped.

    See Also
    --------
    [`min_quad_with_fixed_precompute`][ordito.linalg.min_quad_with_fixed_precompute]

    Examples
    --------
    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(8, 8))
    Q = od.energies.k_harmonic(od.laplacian.cotmatrix(vertices, faces, dtype=wp.float64), k=1)
    mask = np.zeros(vertices.shape[0], dtype=bool)
    mask[od.boundary.longest_boundary_loop(vertices, faces).numpy()] = True
    fixed_mask = wp.array(mask, dtype=wp.bool)
    data = od.linalg.min_quad_with_fixed_precompute(Q, fixed_mask)
    print(data.matches(fixed_mask), data.nbytes > 0)  # True True
    y = vertices.numpy()[:, 1].astype(np.float64)
    solution, free_map, n_free = data.solve(wp.array(y[None, :], dtype=wp.float64))
    print(np.allclose(solution.numpy()[0], y[~mask]))  # True
    data.release()
    print(data.factored)  # False
    ```
    """

    def __init__(
        self,
        q: odt.SparseMatrix,
        fixed_mask: wp.array[wp.bool],
        coordinates: wp.array[wp.vec3] | None = None,
        *,
        factor: bool = True,
    ) -> None:
        """
        Extract the reduced system of ``q`` over ``fixed_mask``'s free set; factor it if ``factor``.

        Unfactored, the first [`solve`][ordito.linalg.MinQuadWithFixedData.solve] iterates and
        builds the factorization only when the iteration's result fails its verification.

        Raises
        ------
        ValueError
            If ``q`` is not ``(n_dofs, n_dofs)`` for ``fixed_mask``'s ``n_dofs``.
        RuntimeError
            If ``q``, ``fixed_mask`` and ``coordinates`` are not all on one device.
        """
        require_same_device(q=q, fixed_mask=fixed_mask, coordinates=coordinates)
        device = fixed_mask.device
        self._extract(q, _launch.clone(fixed_mask), coordinates, None, factor=factor)
        if self.factorization is not None:
            # The right-hand side's extraction pass also counts each free row's kept entries,
            # which only the system's assembly needed: scratch every solve rewrites.
            self._row_counts = _launch.empty(self.n_free, dtype=wp.int32, device=device)

    def _extract(
        self,
        q: odt.SparseMatrix,
        fixed_mask: wp.array[wp.bool],
        coordinates: wp.array[wp.vec3] | None,
        fixed_values: odt.Array2dFloat | None,
        *,
        factor: bool,
    ) -> odt.Array2dFloat | None:
        """
        Hold ``fixed_mask`` and extract the reduced system, with ``fixed_values``' right-hand side.

        The extraction forms the right-hand side of ``fixed_values``' rows as it counts the rows,
        and returns it; ``None`` (no values) extracts the operator alone, for later solves. Nothing
        is extracted, and ``None`` returned, when nothing is free or ``fixed_values`` has no row.
        """
        if int(q.nrow) != fixed_mask.size or int(q.ncol) != fixed_mask.size:
            raise ValueError(
                f"min_quad_with_fixed: q is {int(q.nrow)} x {int(q.ncol)} but fixed_mask has "
                f"{fixed_mask.size} entries"
            )
        self.q = q
        self.fixed_mask = fixed_mask
        self.factorization: OperatorFactorization | None = None
        self._match_flag: _StampedFlag | None = None
        if fixed_values is not None and int(fixed_values.shape[0]) == 0:
            self.free_map, self.n_free = free_partition(fixed_mask)
            return None
        values = fixed_values
        if values is None:
            values = odt.as_array2d(
                _launch.empty((0, fixed_mask.size), dtype=wp.float64, device=fixed_mask.device),
                wp.float64,
            )
        q_uu, rhs, self.free_map, self.n_free = partitioned_interior_system(q, fixed_mask, values)
        if self.n_free == 0:
            return None
        self.factorization = OperatorFactorization(
            q_uu, coordinates, fixed_mask=fixed_mask, free_map=self.free_map
        )
        if factor:
            self.factorization.factor()
        return None if fixed_values is None else rhs

    @classmethod
    def _solved_once(
        cls,
        q: odt.SparseMatrix,
        fixed_mask: wp.array[wp.bool],
        coordinates: wp.array[wp.vec3] | None,
        fixed_values: odt.Array2dFloat,
        *,
        factor: bool,
        tol: float,
        check_every: int,
        preconditioner: str,
    ) -> tuple[odt.Array2dFloat, wp.array[wp.int32], int]:
        """
        ``min_quad_with_fixed``'s one-shot solve, its inputs already validated.

        The system lives only for the call, so it holds ``fixed_mask`` itself rather than a copy,
        and the right-hand side is formed by the extraction's own counting pass.
        """
        system = cls.__new__(cls)
        n_rhs = int(fixed_values.shape[0])
        rhs = system._extract(q, fixed_mask, coordinates, fixed_values, factor=factor)
        solution = odt.as_array2d(
            _launch.zeros((n_rhs, system.n_free), dtype=wp.float64, device=fixed_mask.device),
            wp.float64,
        )
        if rhs is None:
            return solution, system.free_map, system.n_free
        system._solve_formed(rhs, solution, tol, check_every, preconditioner)
        return solution, system.free_map, system.n_free

    @property
    def factored(self) -> bool:
        """Whether this system holds a factorization, so its solves run no iteration."""
        return self.factorization is not None and self.factorization.factorization is not None

    @property
    def nbytes(self) -> int:
        """Device memory the factorization holds, in bytes; ``0`` when none is."""
        return 0 if self.factorization is None else self.factorization.nbytes

    def matches(self, fixed_mask: wp.array[wp.bool]) -> bool:
        """
        Whether ``fixed_mask`` pins exactly the set this system was built for.

        Parameters
        ----------
        fixed_mask
            ``(n_dofs,)`` mask to compare. One element-wise launch and a four-byte read.

        Returns
        -------
        bool
            ``True`` when the two masks are equal.

        Raises
        ------
        RuntimeError
            If ``fixed_mask`` is not on this system's device.
        """
        require_same_device(fixed_mask=fixed_mask, own=self.fixed_mask)
        if fixed_mask.size != self.fixed_mask.size:
            return False
        if fixed_mask.size == 0:
            return True
        device = fixed_mask.device
        flag = self._match_flag = _StampedFlag.reused(self._match_flag, device)
        _launch.launch(
            kernel_linalg.masks_differ,
            dim=fixed_mask.size,
            inputs=[fixed_mask, self.fixed_mask, wp.int32(flag.base)],
            outputs=[flag.word],
            device=device,
        )
        return flag.verdict() == 0

    def solve(
        self,
        fixed_values: odt.ArrayNdFloat64,
        *,
        tol: float = CG_TOLERANCE,
        check_every: int = CG_CHECK_EVERY,
        preconditioner: str | SquaredLaplacianPreconditioner = "adaptive",
    ) -> tuple[odt.Array2dFloat, wp.array[wp.int32], int]:
        """
        Minimize for new pinned values.

        By the factorization when this system holds one; otherwise by the verified iteration of
        [`solve_spd_columns`][ordito.linalg.solve_spd_columns], which factors the system -- and
        keeps the factorization here for every later solve -- when its result fails the
        verification.

        Parameters
        ----------
        fixed_values
            ``(n_rhs, n_dofs)`` prescribed values; only the pinned entries are read.
        tol
            The factorization's refinement tolerance, or the iteration's relative residual
            tolerance.
        check_every
            The iteration's host-check cadence, as
            [`solve_spd_columns`][ordito.linalg.solve_spd_columns] takes it.
        preconditioner
            The iteration's preconditioner: a name
            [`min_quad_with_fixed`][ordito.linalg.min_quad_with_fixed] accepts, or a
            [`SquaredLaplacianPreconditioner`][ordito.linalg.SquaredLaplacianPreconditioner] of
            the reduced system.

        Returns
        -------
        tuple[odt.Array2dFloat, wp.array[wp.int32], int]
            ``min_quad_with_fixed``'s ``(solution, free_map, n_free)``.

        Raises
        ------
        ValueError
            If ``preconditioner`` is a name outside the menu, or ``fixed_values`` does not have
            ``n_dofs`` columns.
        TypeError
            If ``fixed_values`` is not a rank-2 ``wp.float64`` array.
        RuntimeError
            If ``fixed_values`` is not on this system's device.

        Warns
        -----
        UserWarning
            As [`min_quad_with_fixed`][ordito.linalg.min_quad_with_fixed] warns, when nothing
            could be factored and the iteration does not reach a verified solution.
        """
        require_same_device(fixed_values=fixed_values, own=self.fixed_mask)
        _require_fixed_values(fixed_values, self.fixed_mask.size, "MinQuadWithFixedData.solve")
        if isinstance(preconditioner, str):
            _require_preconditioner_name(preconditioner, "MinQuadWithFixedData.solve")
        device = self.fixed_mask.device
        n_rhs = int(fixed_values.shape[0])
        solution = odt.as_array2d(
            _launch.zeros((n_rhs, self.n_free), dtype=wp.float64, device=device), wp.float64
        )
        # Nothing free, or no right-hand side: the empty answer needs no solve.
        if self.factorization is None or n_rhs == 0:
            return solution, self.free_map, self.n_free
        # Only the right-hand side changes with the values: the extraction's first pass forms
        # every free row of it.
        counts = self._row_counts
        rhs = odt.as_array2d(
            _launch.empty((n_rhs, self.n_free), dtype=wp.float64, device=device), wp.float64
        )
        _launch.launch_tiled(
            kernel_linalg.interior_row_counts,
            dim=_interior_row_blocks(self.fixed_mask.size),
            inputs=[
                self.q.offsets,
                self.q.columns,
                self.q.values,
                self.fixed_mask,
                self.free_map,
                fixed_values,
                wp.float64(1.0),
                None,
                counts,
                rhs,
            ],
            block_dim=int(kernel_linalg.INTERIOR_ROWS_PER_BLOCK),
            device=device,
        )
        self._solve_formed(rhs, solution, tol, check_every, preconditioner)
        return solution, self.free_map, self.n_free

    def _solve_formed(
        self,
        rhs: odt.Array2dFloat,
        solution: odt.Array2dFloat,
        tol: float,
        check_every: int,
        preconditioner: str | SquaredLaplacianPreconditioner,
    ) -> None:
        """Solve the reduced system for a formed, non-empty ``rhs`` into ``solution``."""
        factorization = self.factorization
        assert factorization is not None
        if factorization.factorization is not None:
            # Factored: ``solve_spd_columns``' first branch, without its report.
            factorization.solve(rhs, solution, tol=tol)
            return
        _solve_columns_verified(
            cast("odt.BsrMatrix[wp.float64]", factorization.matrix),
            rhs,
            solution,
            factorization,
            tol=tol,
            maxiter=None,
            check_every=check_every,
            preconditioner=preconditioner,
        )

    def release(self) -> None:
        """Drop the factorization; later solves iterate, verified, until it is built again."""
        if self.factorization is not None:
            self.factorization.release()


def _require_fixed_values(fixed_values: odt.ArrayNd, n_dofs: int, caller: str) -> None:
    """Raise unless ``fixed_values`` is a rank-2 ``float64`` array with ``n_dofs`` columns."""
    odt.ensure_ndim(fixed_values, 2, dtype=wp.float64)
    if int(fixed_values.shape[1]) != n_dofs:
        raise ValueError(
            f"{caller}: fixed_values has {int(fixed_values.shape[1])} columns, expected one per "
            f"degree of freedom ({n_dofs})"
        )


def free_partition(fixed_mask: wp.array[wp.bool]) -> tuple[wp.array[wp.int32], int]:
    """
    Compact remap of the *unpinned* degrees of freedom, plus their count.

    Thin inversion of [`mask_to_compact_ranks`][ordito.array.mask_to_compact_ranks]:
    ``fixed_mask`` marks the constrained degrees of freedom, and the returned map indexes the
    reduced system built over the complement.

    Parameters
    ----------
    fixed_mask
        ``(n_dofs,)`` mask: ``True`` marks a pinned degree of freedom.

    Returns
    -------
    free_map : wp.array[wp.int32]
        ``(n_dofs,)`` compact remap; ``free_map[i]`` is the reduced-system index of degree of
        freedom ``i``, meaningful only where ``fixed_mask[i]`` is ``False``.
    n_free : int
        Number of unpinned degrees of freedom.

    See Also
    --------
    [`mask_to_compact_ranks`][ordito.array.mask_to_compact_ranks]

    Examples
    --------
    Degrees of freedom 1, 2 and 4 are free and become rows 0, 1 and 2 of the reduced system; the
    entries at the pinned 0 and 3 are not meaningful:

    ```python
    import warp as wp

    import ordito as od

    fixed_mask = wp.array([True, False, False, True, False], dtype=wp.bool)
    free_map, n_free = od.linalg.free_partition(fixed_mask)
    print(n_free)  # 3
    print(free_map.numpy())  # [0 0 1 2 2]
    ```
    """
    return od.array.mask_to_compact_ranks(fixed_mask, invert=True)


def free_coordinates(
    coordinates: wp.array[wp.vec3] | None,
    fixed_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    n_free: int,
) -> wp.array[wp.vec3] | None:
    """
    Positions of the reduced system's rows, for its factorization's ordering.

    Parameters
    ----------
    coordinates
        ``(n_points,)`` positions, degree of freedom ``i`` at point ``i mod n_points``: a mesh's
        vertices, for a vertex operator or one stacking per-vertex components. ``None`` passes
        through.
    fixed_mask
        ``(n_dofs,)`` mask: ``True`` marks a pinned degree of freedom.
    free_map
        ``(n_dofs,)`` compact remap from [`free_partition`][ordito.linalg.free_partition].
    n_free
        Number of unpinned degrees of freedom.

    Returns
    -------
    wp.array[wp.vec3] | None
        ``(n_free,)`` position of each free degree of freedom, or ``None`` for ``None``.

    Raises
    ------
    RuntimeError
        If ``coordinates``, ``fixed_mask`` and ``free_map`` are not all on one device.

    See Also
    --------
    [`OperatorFactorization`][ordito.linalg.OperatorFactorization]
    [`free_partition`][ordito.linalg.free_partition]

    Examples
    --------
    Two components per point (``u`` then ``v``) over three points; the free degrees of freedom 1, 2,
    3 and 5 sit at points 1, 2, 0 and 2:

    ```python
    import warp as wp

    import ordito as od

    points = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=wp.vec3)
    fixed_mask = wp.array([True, False, False, False, True, False], dtype=wp.bool)
    free_map, n_free = od.linalg.free_partition(fixed_mask)
    coordinates = od.linalg.free_coordinates(points, fixed_mask, free_map, n_free)
    print(coordinates.numpy()[:, 0])  # [1. 2. 0. 2.]
    ```
    """
    require_same_device(coordinates=coordinates, fixed_mask=fixed_mask, free_map=free_map)
    if coordinates is None or coordinates.size == 0:
        return None
    device = fixed_mask.device
    out = _launch.empty(n_free, dtype=wp.vec3, device=device)
    _launch.launch(
        kernel_linalg.free_coordinates,
        dim=fixed_mask.size,
        inputs=[fixed_mask, free_map, coordinates],
        outputs=[out],
        device=device,
    )
    return out


def assemble_interior_system(
    q: odt.SparseMatrix,
    fixed_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    fixed_values: odt.Array2dFloat,
    n_free: int,
    *,
    scale: float = 1.0,
    load: odt.Array2dFloat | None = None,
) -> tuple[odt.BsrMatrix[wp.float64], odt.Array2dFloat]:
    """
    Extract the free-free block ``Q_uu`` and the constant right-hand side ``b_u - Q_ub bc``.

    A **CSR-to-CSR** extraction in two launches over the ``n_dofs`` rows of ``q``: the first counts
    each free row's surviving entries (and accumulates the pinned-column contributions into the
    ``n_rhs`` right-hand-side rows, which needs the same row scan), a prefix sum turns those counts
    into row offsets, and the second fills ``columns`` / ``values`` in place, remapped through
    ``free_map``. The result is handed to a ``warp.sparse.BsrMatrix`` directly.

    !!! note "Why not ``bsr_from_triplets``"
        Because the input is *already* a CSR. Emitting ``q.nnz`` triplets and letting
        ``bsr_from_triplets`` sort and duplicate-accumulate them re-derives an order the input
        already had, at real cost for a large operator. Row order comes from the launch index and
        column order from ``q``'s own rows through the monotone ``free_map``, so the extracted
        matrix is sorted by construction.

        It also avoids a second, quieter cost: ``bsr_from_triplets`` leaves ``nnz`` at the
        *triplet* count, which is ``q.nnz`` — an upper bound on the true entry count of a
        lightly-pinned ``Q_uu`` — so every downstream ``bsr_mv`` would be dimensioned for the
        unreduced matrix. The count here is exact.

    Parameters
    ----------
    q
        ``(n_dofs, n_dofs)`` symmetric positive-semi-definite operator, ``float64``.
    fixed_mask
        ``(n_dofs,)`` mask: ``True`` marks a pinned degree of freedom.
    free_map
        ``(n_dofs,)`` compact remap from [`free_partition`][ordito.linalg.free_partition].
    fixed_values
        ``(n_rhs, n_dofs)`` prescribed values.
    n_free
        Number of unpinned degrees of freedom.
    scale
        Factor applied to ``q`` as it is read, so the extraction is of ``scale * q`` (both the
        block and the pinned-column term). ``-1.0`` extracts ``-L`` from a Laplacian without a
        negated copy of it.
    load
        ``(n_rhs, n_dofs)`` linear term ``b``, compacted to its free entries and added to the
        right-hand side. ``fixed_values`` may then have zero rows, which reads as every pinned value
        zero. ``None`` (the default) is ``b = 0``.

    Returns
    -------
    q_uu : ``warp.sparse.BsrMatrix``
        ``(n_free, n_free)`` reduced operator.
    rhs : odt.Array2dFloat
        ``(n_rhs, n_free)`` constant right-hand side. ``arap`` adds its per-iteration rotation term
        to this buffer rather than reassembling it.

    Raises
    ------
    RuntimeError
        If ``q``, ``fixed_mask``, ``free_map``, ``fixed_values`` and ``load`` are not all on one
        device.
    ValueError
        If ``load`` and ``fixed_values`` both have rows and their row counts differ.

    See Also
    --------
    [`min_quad_with_fixed`][ordito.linalg.min_quad_with_fixed]

    Examples
    --------
    The interior block of ``-L`` on a flat grid, with the boundary fixed to its ``x`` coordinates:
    the interior ``x`` coordinates solve it exactly:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(8, 8))
    L = od.laplacian.cotmatrix(vertices, faces, dtype=wp.float64)
    mask = np.zeros(vertices.shape[0], dtype=bool)
    mask[od.boundary.longest_boundary_loop(vertices, faces).numpy()] = True
    fixed_mask = wp.array(mask, dtype=wp.bool)
    free_map, n_free = od.linalg.free_partition(fixed_mask)
    x = vertices.numpy()[:, 0].astype(np.float64)
    fixed_values = wp.array(x[None, :], dtype=wp.float64)
    q_uu, rhs = od.linalg.assemble_interior_system(
        L, fixed_mask, free_map, fixed_values, n_free, scale=-1.0
    )
    print(q_uu.shape, rhs.shape)  # (36, 36) (1, 36)
    interior = wp.array(x[~mask], dtype=wp.float64)
    print(np.allclose((q_uu @ interior).numpy(), rhs.numpy()[0]))  # True
    ```
    """
    require_same_device(
        q=q, fixed_mask=fixed_mask, free_map=free_map, fixed_values=fixed_values, load=load
    )
    device = fixed_mask.device
    n_dofs = fixed_mask.size
    n_rhs = _rhs_rows(fixed_values, load)
    # Every free row writes its own count and its column of ``rhs`` exactly once (``free_map`` is a
    # bijection onto ``[0, n_free)``), so ``rhs`` has nothing to pre-zero. The counts are written
    # into the tail of the total-terminated offsets, whose leading zero the allocation holds, and
    # scanned there in place.
    row_offsets = _launch.zeros(n_free + 1, dtype=wp.int32, device=device)
    counts = (
        _launch.view(row_offsets, 1, n_free + 1)
        if n_free > 0
        else _launch.empty(0, dtype=wp.int32, device=device)
    )
    rhs = _launch.empty((n_rhs, n_free), dtype=wp.float64, device=device)
    _launch.launch_tiled(
        kernel_linalg.interior_row_counts,
        dim=_interior_row_blocks(n_dofs),
        inputs=[
            q.offsets,
            q.columns,
            q.values,
            fixed_mask,
            free_map,
            fixed_values,
            wp.float64(scale),
            load,
            counts,
            rhs,
        ],
        block_dim=int(kernel_linalg.INTERIOR_ROWS_PER_BLOCK),
        device=device,
    )
    # The total-terminated form *is* the CSR offsets array, and the one host read it costs is what
    # sizes ``columns`` / ``values`` for their final use at allocation time.
    nnz_uu = 0
    if n_free > 0:
        nnz_uu = scan_count(counts)
    columns = _launch.empty(nnz_uu, dtype=wp.int32, device=device)
    values = _launch.empty(nnz_uu, dtype=wp.float64, device=device)
    _launch.launch_tiled(
        kernel_linalg.interior_system_csr,
        dim=_interior_row_blocks(n_dofs),
        inputs=[
            q.offsets,
            q.columns,
            q.values,
            fixed_mask,
            free_map,
            row_offsets,
            wp.float64(scale),
            columns,
            values,
        ],
        block_dim=int(kernel_linalg.INTERIOR_ROWS_PER_BLOCK),
        device=device,
    )
    # Hand the finished CSR to a compact ``BsrMatrix`` directly (``_bsr_over``).
    q_uu = _bsr_over(n_free, n_free, row_offsets, columns, values, nnz_uu)
    return q_uu, odt.as_array2d(rhs, wp.float64)


def partitioned_interior_system(
    q: odt.SparseMatrix,
    fixed_mask: wp.array[wp.bool],
    fixed_values: odt.Array2dFloat,
    *,
    scale: float = 1.0,
    load: odt.Array2dFloat | None = None,
) -> tuple[odt.BsrMatrix[wp.float64], odt.Array2dFloat, wp.array[wp.int32], int]:
    """
    Extract ``Q_uu`` and ``b_u - Q_ub bc`` together with the free partition they are taken over.

    [`free_partition`][ordito.linalg.free_partition] followed by
    [`assemble_interior_system`][ordito.linalg.assemble_interior_system], in two launches, one
    scan and one host read: one pass counts each row's ``(free, kept entries)`` pair, one scan of
    the pairs gives every row's free rank and output offset at once (and both totals, read back
    together), and one pass writes the map, the CSR and the right-hand side. The results are
    those of the two-step form, entry for entry.

    Parameters
    ----------
    q
        ``(n_dofs, n_dofs)`` symmetric positive-semi-definite operator, ``float64``.
    fixed_mask
        ``(n_dofs,)`` mask: ``True`` marks a pinned degree of freedom.
    fixed_values
        ``(n_rhs, n_dofs)`` prescribed values.
    scale
        Factor applied to ``q`` as it is read, as
        [`assemble_interior_system`][ordito.linalg.assemble_interior_system] takes it.
    load
        ``(n_rhs, n_dofs)`` linear term ``b``, as
        [`assemble_interior_system`][ordito.linalg.assemble_interior_system] takes it.

    Returns
    -------
    q_uu : ``warp.sparse.BsrMatrix``
        ``(n_free, n_free)`` reduced operator.
    rhs : odt.Array2dFloat
        ``(n_rhs, n_free)`` constant right-hand side.
    free_map : wp.array[wp.int32]
        ``(n_dofs,)`` compact remap of the free degrees of freedom, as
        [`free_partition`][ordito.linalg.free_partition] returns it.
    n_free : int
        Number of unpinned degrees of freedom.

    Raises
    ------
    RuntimeError
        If ``q``, ``fixed_mask``, ``fixed_values`` and ``load`` are not all on one device.
    ValueError
        If ``load`` and ``fixed_values`` both have rows and their row counts differ.

    See Also
    --------
    [`assemble_interior_system`][ordito.linalg.assemble_interior_system]
    [`free_partition`][ordito.linalg.free_partition]

    Examples
    --------
    The interior block of ``-L`` on a flat grid, with the boundary fixed to its ``x`` coordinates:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(8, 8))
    L = od.laplacian.cotmatrix(vertices, faces, dtype=wp.float64)
    mask = np.zeros(vertices.shape[0], dtype=bool)
    mask[od.boundary.longest_boundary_loop(vertices, faces).numpy()] = True
    x = vertices.numpy()[:, 0].astype(np.float64)
    q_uu, rhs, free_map, n_free = od.linalg.partitioned_interior_system(
        L, wp.array(mask, dtype=wp.bool), wp.array(x[None, :], dtype=wp.float64), scale=-1.0
    )
    print(q_uu.shape, rhs.shape, n_free)  # (36, 36) (1, 36) 36
    interior = wp.array(x[~mask], dtype=wp.float64)
    print(np.allclose((q_uu @ interior).numpy(), rhs.numpy()[0]))  # True
    ```
    """
    require_same_device(q=q, fixed_mask=fixed_mask, fixed_values=fixed_values, load=load)
    n_rhs = _rhs_rows(fixed_values, load)
    device = fixed_mask.device
    n_dofs = fixed_mask.size
    if n_dofs == 0:
        free_map, n_free = free_partition(fixed_mask)
        q_uu, rhs = assemble_interior_system(
            q, fixed_mask, free_map, fixed_values, n_free, scale=scale, load=load
        )
        return q_uu, rhs, free_map, n_free
    ranks = _launch.empty(n_dofs + 1, dtype=wp.vec2i, device=device)
    _launch.launch_tiled(
        kernel_linalg.interior_partition_counts,
        dim=_interior_row_blocks(n_dofs),
        inputs=[q.offsets, q.columns, fixed_mask],
        outputs=[ranks],
        block_dim=int(kernel_linalg.INTERIOR_ROWS_PER_BLOCK),
        device=device,
    )
    _launch.array_scan(ranks, ranks, inclusive=True)
    # One read for both totals: the free count and the reduced entry count size everything after.
    n_free, nnz_uu = (int(v) for v in read_values(ranks, n_dofs, 1)[0])
    # Every output is written whole by the pass below, and the reduced system, its map and its
    # right-hand side are used together: one allocation per dtype.
    free_map, row_offsets, columns = _launch.carve(wp.int32, (n_dofs, n_free + 1, nnz_uu), device)
    values, rhs_entries = _launch.carve(wp.float64, (nnz_uu, n_rhs * n_free), device)
    rhs = rhs_entries.reshape((n_rhs, n_free))
    _launch.launch_tiled(
        kernel_linalg.interior_partition_system,
        dim=_interior_row_blocks(n_dofs),
        inputs=[q.offsets, q.columns, q.values, fixed_mask, ranks, fixed_values,
                wp.float64(scale), load],
        outputs=[free_map, row_offsets, columns, values, rhs],
        block_dim=int(kernel_linalg.INTERIOR_ROWS_PER_BLOCK),
        device=device,
    )  # fmt: skip
    q_uu = _bsr_over(n_free, n_free, row_offsets, columns, values, nnz_uu)
    return q_uu, odt.as_array2d(rhs, wp.float64), free_map, n_free


def _rhs_rows(fixed_values: odt.ArrayNd, load: odt.ArrayNd | None) -> int:
    """Return an extraction's right-hand-side row count; raise if ``load`` disagrees with it."""
    n_rhs = int(fixed_values.shape[0])
    if load is not None:
        n_load = int(load.shape[0])
        if n_rhs not in (0, n_load):
            raise ValueError(
                f"load has {n_load} rows but fixed_values has {n_rhs}; they must match, or "
                "fixed_values must have none."
            )
        n_rhs = n_load
    return n_rhs


def solve_spd(
    matrix: odt.BsrMatrix[Any],
    rhs: odt.ArrayNd,
    solution: odt.ArrayNd,
    *,
    tol: float = CG_TOLERANCE,
    maxiter: int | None = None,
    check_every: int = CG_CHECK_EVERY_FALLBACK,
    preconditioner: wpl.LinearOperator | None = None,
    name: str = "solve_spd",
) -> tuple[int, float, float]:
    """
    Solve one symmetric positive-definite system by preconditioned conjugate gradient.

    The single-right-hand-side form of
    [`solve_spd_columns`][ordito.linalg.solve_spd_columns], and deliberately dtype-agnostic: it
    carries scalar ``float64`` systems as well as the ``wp.mat22d``-block operators the
    tangent-field solvers build, whose right-hand side is an array of ``wp.vec2d``. ``solution`` is
    the initial guess and is overwritten in place, so warm starting is free.

    This exists so the Jacobi preconditioner and the iteration cap are decided in one place rather
    than re-derived at every call site.

    !!! note "``check_every`` defaults to a positive cadence here, which means host scalars"
        Unlike [`solve_spd_columns`][ordito.linalg.solve_spd_columns], which defaults to
        [`CG_CHECK_EVERY`][ordito.linalg.CG_CHECK_EVERY], this defaults to
        [`CG_CHECK_EVERY_FALLBACK`][ordito.linalg.CG_CHECK_EVERY_FALLBACK], so the return values
        are host scalars and a non-convergence warning can be raised. On a system this module
        solves itself (see ``preconditioner``) the loop is tested on device either way wherever the
        device allows it, and a positive cadence costs one readback of the result after the solve;
        ``check_every=0`` skips that and returns device arrays. A system handed to
        ``warp.optim.linear.cg`` on the CPU takes the host cadence for ``check_every=0`` under
        Warp 1.19, whose CPU solver would otherwise run every solve to ``maxiter``.

    Parameters
    ----------
    matrix
        ``(n, n)`` symmetric positive-(semi-)definite operator, of ``float32`` or ``float64``
        scalars or square blocks of them (``wp.mat22d``, ``wp.mat33d``, ...).
    rhs
        ``(n,)`` right-hand side, with as many rows as ``matrix``.
    solution
        ``(n,)`` initial guess, overwritten with the result. Same shape and dtype as ``rhs``.
    tol
        Relative residual tolerance.
    maxiter
        Iteration cap. When ``None``, uses
        [`CG_MAXITER_FACTOR`][ordito.linalg.CG_MAXITER_FACTOR] times the number of rows.
    check_every
        Residual-test cadence; ``0`` tests on device every iteration and returns device arrays.
    preconditioner
        Optional preconditioner for ``matrix``; Jacobi when ``None``. For a scalar ``float64`` or
        ``wp.mat22d`` operator, ``None`` and the operators
        [`jacobi_preconditioner`][ordito.linalg.jacobi_preconditioner] and
        [`chebyshev_preconditioner`][ordito.linalg.chebyshev_preconditioner] build for ``matrix``
        are solved by this module's own conjugate gradient through a state kept for ``matrix``'s
        lifetime, so a later solve against the same operator replays its recorded loop instead of
        recording one -- and an operator rebuilt per call, of a shape already solved, is copied
        into a kept state of that shape, which replays too. Any other operator is applied as given
        through ``warp.optim.linear.cg``.
    name
        Caller name, used in the non-convergence warning.

    Returns
    -------
    tuple[int, float, float]
        Whatever ``warp.optim.linear.cg`` returns: iteration count, residual and tolerance. Device
        1-element arrays instead of host scalars when ``check_every=0``, which belong to the kept
        state and are overwritten by its next solve.

    Raises
    ------
    RuntimeError
        If ``matrix``, ``rhs``, ``solution`` and ``preconditioner`` are not all on one device.

    Warns
    -----
    UserWarning
        When the solve exhausts ``maxiter`` without reaching ``tol``, or stops on a non-finite
        residual. The returned ``solution`` is then whatever the last iterate happened to be, not
        an answer -- silence here is how a diverging solve reaches a caller looking like a
        converged one. Only detectable when
        ``check_every > 0``; under ``check_every=0`` the counts stay on device and testing them
        would reintroduce the readback that setting exists to avoid.

    See Also
    --------
    [`solve_spd_columns`][ordito.linalg.solve_spd_columns]
    [`spd_column_solver`][ordito.linalg.spd_column_solver]

    Examples
    --------
    ``(M - t L) 1 = M 1``, since every row of ``L`` sums to zero, so solving the heat system
    against the lumped masses recovers the constant:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    system = od.heat.heat_operators(vertices, faces)[0]  # M - t L, float64
    mass = od.laplacian.mass_matrix_entries(vertices, faces, dtype=wp.float64)
    solution = wp.zeros_like(mass)
    iterations, residual, tolerance = od.linalg.solve_spd(system, mass, solution)
    print(residual <= tolerance)  # True
    print(f"{solution.numpy().min():.4f} {solution.numpy().max():.4f}")  # 1.0000 1.0000
    ```
    """
    require_same_device(matrix=matrix, rhs=rhs, solution=solution, preconditioner=preconditioner)
    n_rows = int(rhs.shape[0])
    iteration_cap = CG_MAXITER_FACTOR * n_rows if maxiter is None else maxiter
    kind = _batched_preconditioner_kind(matrix, rhs, preconditioner)
    if kind is not None:
        result = _solve_spd_batched(
            matrix, rhs, solution, tol=tol, cap=iteration_cap, check_every=check_every, kind=kind
        )
        # ``check_every=0`` never warns, as documented, even on a device that had to test the loop
        # from the host and so has host scalars to hand: a caller asking for no readback is often
        # one running a fixed budget on purpose (``reconstruction``'s capped Poisson solves).
        if check_every > 0:
            _warn_if_not_converged(result, iteration_cap, name)
        return result
    with recordable_stream(rhs.device):
        result = wpl.cg(
            matrix,
            rhs,
            solution,
            tol=tol,
            # ``atol=0.0`` rather than omitted: ``warp.optim.linear``'s own tolerance resolution
            # sets ``atol := tol`` whenever ``atol`` is left ``None``, silently turning this
            # "relative residual tolerance" into an *absolute* floor of the same numeric value --
            # a right-hand side whose own norm falls below ``tol`` then "converges" at the
            # untouched initial guess in zero iterations, which looks like a correct answer rather
            # than a failure. ``_BatchedCg`` below already passes an explicit zero for the same
            # reason.
            atol=0.0,
            maxiter=iteration_cap,
            M=wpl.preconditioner(matrix, "diag") if preconditioner is None else preconditioner,
            check_every=_supported_check_every(check_every, wp.get_device(rhs.device)),
        )
    converged = cast("tuple[int, float, float]", result)
    _warn_if_not_converged(converged, iteration_cap, name)
    return converged


def _batched_preconditioner_kind(
    matrix: odt.SparseMatrix, rhs: odt.ArrayNd, preconditioner: wpl.LinearOperator | None
) -> str | None:
    """
    Name the preconditioner ``solve_spd`` can hand ``_BatchedCg``, or ``None`` to keep ``wpl.cg``.

    ``_BatchedCg`` runs compact scalar ``float64`` and ``float32`` CSR systems (the latter under
    Jacobi only), and builds its preconditioner itself from the operator, so it can stand in only
    for ``None`` and for the operators this module's own
    [`jacobi_preconditioner`][ordito.linalg.jacobi_preconditioner] and
    [`chebyshev_preconditioner`][ordito.linalg.chebyshev_preconditioner] built *for this
    matrix*. Anything else -- a block operator, a caller's own ``LinearOperator`` -- goes to Warp.
    """
    scalar = matrix.values.dtype in (wp.float32, wp.float64) and rhs.dtype == matrix.values.dtype
    block = matrix.values.dtype == wp.mat22d and rhs.dtype == wp.vec2d
    # The kernels bound a row by ``offsets[row + 1]``, which is the compact topology only.
    if not (scalar or block) or rhs.ndim != 1 or matrix.row_counts is not None:
        return None
    if preconditioner is None:
        return "diag"
    try:
        tag = _PRECONDITIONER_TAGS.get(preconditioner)
    except TypeError:  # a caller's operator that cannot be weakly referenced is not one of ours
        tag = None
    if tag is None or tag[1]() is not matrix:
        return None
    # A ``float32`` system stores its vectors at that precision and has only the Jacobi apply.
    if matrix.values.dtype == wp.float32 and tag[0] != "diag":
        return None
    return tag[0]


def _solve_spd_batched(
    matrix: odt.SparseMatrix,
    rhs: wp.array[wp.float64],
    solution: wp.array[wp.float64],
    *,
    tol: float,
    cap: int,
    check_every: int,
    kind: str,
) -> tuple[int, float, float]:
    """
    ``solve_spd`` on a scalar system, through the operator's cached ``_BatchedCg``.

    The loop is tested on device whenever the device allows it, whatever ``check_every`` asked
    for: a positive cadence is a request for host scalars (and the non-convergence warning), which
    reading the three results back once after the replay answers, where running the cadence from
    the host would issue every iteration's launches from Python.
    """
    if odt.has_blocks(matrix, wp.mat22d):
        # A ``wp.mat22d`` operator is solved as the scalar CSR over its interleaved unknowns, kept
        # per operator like the solver: the right-hand side and solution are the same bytes viewed
        # as ``float64``. Warp's blocked Jacobi inverts each diagonal block's diagonal
        # *coefficients*, which is scalar Jacobi on this expansion, so the preconditioner is the
        # one the caller asked for.
        matrix = od.array.scalar_expansion(matrix)
        rhs = _as_scalar_view(rhs)
        solution = _as_scalar_view(solution)
    if _one_block_eligible(matrix, rhs.size, kind):
        result = _cg_one_block(
            matrix,
            rhs,
            solution,
            1,
            tol=tol,
            maxiter=cap,
            check_every=check_every,
            preconditioner=kind,
        )
        return cast("tuple[int, float, float]", result)
    solver = _cached_solver(
        matrix,
        1,
        tol=tol,
        maxiter=cap,
        check_every=_supported_check_every(0),
        preconditioner=kind,
        pooled=True,
    )
    result = solver.solve(rhs, solution)
    if check_every == 0 or not isinstance(result[0], wp.array):
        return cast("tuple[int, float, float]", result)
    return solver.host_result()


def _as_scalar_view(vectors: odt.ArrayNd) -> wp.array[wp.float64]:
    """View a contiguous ``wp.vec2d`` array's bytes as a flat ``float64`` array, with no copy."""
    return vectors.view(wp.float64).flatten()


def jacobi_preconditioner(matrix: odt.BsrMatrix[Any]) -> wpl.LinearOperator:
    """
    Jacobi preconditioner for a symmetric positive-definite operator.

    ``warp.optim.linear.preconditioner(matrix, "diag")``, recognized by
    [`solve_spd`][ordito.linalg.solve_spd] as such: on a scalar ``float64`` operator it then
    solves through this module's own conjugate gradient, whose recorded device loop is kept for
    the operator's lifetime and replayed on every later solve against it, where Warp's solver
    records a new one per call. Any other operator handed to ``solve_spd`` is honoured as given,
    through ``warp.optim.linear.cg``.

    Parameters
    ----------
    matrix
        ``(n, n)`` symmetric positive-(semi-)definite operator, of ``float32`` or ``float64``
        scalars or square blocks of them (``wp.mat22d``, ``wp.mat33d``, ...).

    Returns
    -------
    ``warp.optim.linear.LinearOperator``
        ``(n, n)`` inverse-diagonal operator.

    See Also
    --------
    [`chebyshev_preconditioner`][ordito.linalg.chebyshev_preconditioner]
    [`solve_spd`][ordito.linalg.solve_spd]

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    system = od.heat.heat_operators(vertices, faces)[0]  # M - t L, float64
    jacobi = od.linalg.jacobi_preconditioner(system)
    print(jacobi.shape)  # (162, 162)
    mass = od.laplacian.mass_matrix_entries(vertices, faces, dtype=wp.float64)
    solution = wp.zeros_like(mass)
    od.linalg.solve_spd(system, mass, solution, preconditioner=jacobi)
    print(f"{solution.numpy().min():.4f} {solution.numpy().max():.4f}")  # 1.0000 1.0000
    ```
    """
    # Built on the first apply rather than here: every solve that recognizes the tag reads the
    # diagonal itself, so the inverse diagonal ``warp.optim.linear`` would extract -- a diagonal
    # gather, an allocation and a launch -- is needed only by a caller applying the operator.
    built: list[wpl.LinearOperator] = []

    def matvec(x: odt.ArrayNd, y: odt.ArrayNd, z: odt.ArrayNd, alpha: float, beta: float) -> None:
        if not built:
            built.append(wpl.preconditioner(matrix, "diag"))
        built[0].matvec(x, y, z, alpha, beta)

    operator = wpl.LinearOperator(matrix.shape, matrix.scalar_type, matrix.device, matvec)
    _PRECONDITIONER_TAGS[operator] = ("diag", weakref.ref(matrix))
    return operator


def solve_spd_columns(
    matrix: odt.BsrMatrix[wp.float64],
    rhs: odt.Array2dFloat,
    solution: odt.Array2dFloat,
    *,
    tol: float = CG_TOLERANCE,
    maxiter: int | None = None,
    check_every: int = CG_CHECK_EVERY,
    preconditioner: str | SquaredLaplacianPreconditioner = "diag",
    factorization: OperatorFactorization | None = None,
) -> tuple[int, float, float]:
    """
    Solve one symmetric positive-definite operator against several right-hand-side columns.

    Single batched conjugate-gradient call: all ``n_rhs`` columns advance together and convergence
    uses the worst-case residual, so the iteration count is the *maximum* over columns rather than
    their sum. ``solution`` is used as the initial guess (warm starting is therefore free) and is
    overwritten in place.

    !!! warning "``check_every=0`` returns device arrays, not host scalars"
        Under the default ``check_every=0`` nothing is ever read back, so the three returned values
        are **device arrays** — a 1-element iteration count, then one entry per column of the
        *squared* residual norm and *squared* absolute tolerance, matching
        ``warp.optim.linear.cg``. Code that formats or compares them must call ``.numpy()``
        first, which reintroduces the host sync the setting exists to avoid. Pass a positive
        ``check_every`` to get host scalars back. ``solution`` is unaffected either way.

        On a device without conditional CUDA graphs there is nowhere to put the device-side test,
        so ``check_every=0`` is replaced by
        [`CG_CHECK_EVERY_FALLBACK`][ordito.linalg.CG_CHECK_EVERY_FALLBACK] and host scalars come
        back instead. Warp's own behaviour in that case is to run every solve to ``maxiter`` —
        ``CG_MAXITER_FACTOR * n`` iterations of guaranteed waste — so substituting the cadence is
        the only usable reading of the request.


    Parameters
    ----------
    matrix
        ``(n, n)`` symmetric positive-definite operator, ``float64``, or ``float32`` under
        ``preconditioner="diag"`` alone.
    rhs
        ``(n_rhs, n)`` right-hand sides, one per row. Must be contiguous.
    solution
        ``(n_rhs, n)`` initial guess, overwritten with the result. Must be contiguous.
    tol
        Relative residual tolerance, as a ratio of the right-hand-side norm.
    maxiter
        Iteration cap. Defaults to ``CG_MAXITER_FACTOR * n``.
    check_every
        How many iterations run between residual tests. ``0`` (the default) tests every iteration
        on device; see Notes for the tradeoff and the warning above for what it does to the return
        type.
    preconditioner
        ``"diag"`` (the default) for the Jacobi preconditioner, ``"chebyshev"`` for the
        Jacobi-Chebyshev polynomial [`chebyshev_preconditioner`]
        [ordito.linalg.chebyshev_preconditioner] applies -- the choice for a long solve of a
        symmetric Laplacian-like system, and a loss on a short one -- ``"adaptive"`` for Jacobi
        under a probe of
        [`CG_PROBE_LOOK_FROM`][ordito.linalg.CG_PROBE_LOOK_FROM] rounds, longer while those
        show it on the way to converging soon, that
        escalates, warm-started, only if the probe has not converged -- to that polynomial, or
        from [`CG_ADAPTIVE_MULTIGRID_FROM`][ordito.linalg.CG_ADAPTIVE_MULTIGRID_FROM] rows to the
        V-cycle below; the choice for a caller whose solves may be short or long -- ``"multigrid"``
        for the
        smoothed-aggregation V-cycle [`multigrid_preconditioner`]
        [ordito.linalg.multigrid_preconditioner] builds, or ``"auto"`` to let the operator decide.
        ``"auto"`` first tests the assembled system against
        [`CG_MULTIGRID_DOMINANCE`][ordito.linalg.CG_MULTIGRID_DOMINANCE] and its size floor: a
        system that clears the gate builds the V-cycle outright, and one that does not runs Jacobi
        under [`CG_PROBE_ITERATIONS`][ordito.linalg.CG_PROBE_ITERATIONS] and escalates only if
        that has not converged. The V-cycle costs a setup pass and pays for itself only where the
        solve dominates the call, so ``"auto"`` is the setting for a caller whose systems vary --
        it cannot regress a solve that was already short, though it can forgo a small win on a
        small ill-conditioned system that the size floor declines. See that function's Notes, and
        both constants. For normal equations whose square block is a scaled Laplacian, pass the
        operator
        [`squared_laplacian_preconditioner`][ordito.linalg.squared_laplacian_preconditioner]
        builds instead of a name.
    factorization
        ``None``, or an [`OperatorFactorization`][ordito.linalg.OperatorFactorization] of
        ``matrix``, which makes the solve *verified*. One that already holds a factorization is
        solved by directly, with no iteration. Otherwise the iteration runs at most
        [`CG_FACTOR_AFTER_ROUNDS`][ordito.linalg.CG_FACTOR_AFTER_ROUNDS] rounds
        ([`CG_FACTOR_AFTER_POLYNOMIAL_ROUNDS`][ordito.linalg.CG_FACTOR_AFTER_POLYNOMIAL_ROUNDS]
        under ``"chebyshev"`` or a ``SquaredLaplacianPreconditioner``; or ``maxiter``, if fewer),
        and its result must have converged and pass a componentwise backward-error test
        ([`VERIFIED_BACKWARD_ERROR`][ordito.linalg.VERIFIED_BACKWARD_ERROR]); one that does not is
        solved again by factoring ``matrix`` into ``factorization``, where the caller keeps
        it. Under ``"adaptive"`` that happens as soon as the Jacobi probe fails, with no
        escalation, where the factorization holds the rows' positions or is on the CPU, and the
        operator is likely to fit the memory budget. An operator that cannot be factored keeps
        iterating, warm-started, to the full
        ``maxiter`` -- unless it is not definite in ``float64``, which no iteration solves either.
        The verification reads back one flag whatever ``check_every`` is.

    Returns
    -------
    tuple[int, float, float]
        ``(iterations, residual_norm, absolute_tolerance)`` on ``warp.optim.linear.cg``'s terms,
        with the residual and tolerance both those of the column furthest outside its own
        tolerance. Device arrays rather than host scalars under ``check_every=0``, one entry per
        column; see the warning above. Those arrays belong to the solver state kept for ``matrix``
        and are overwritten by the next solve against it, so read them before then.

    Raises
    ------
    ValueError
        If ``preconditioner`` is not one of the five names above. It is rejected rather than
        treated as ``"diag"``, so a misspelling cannot turn into a silently slower solve. Or if
        ``matrix`` is not ``float64`` and ``preconditioner`` is not ``"diag"``, checked before any
        iteration. Or if ``factorization`` holds another operator than ``matrix``. Or if ``rhs`` is
        not ``(n_rhs, n)`` for ``matrix``'s ``n`` rows, or ``solution`` does not have its shape.
    RuntimeError
        If ``matrix``, ``rhs`` and ``solution`` are not all on one device.

    Warns
    -----
    UserWarning
        When the solve exhausts ``maxiter`` without reaching ``tol``, on the same terms as
        [`solve_spd`][ordito.linalg.solve_spd]. A batched solve converges on its *worst* column,
        so hitting the cap here means at least one column is unsolved. Only detectable when
        ``check_every > 0`` -- or, under ``factorization``, whenever the result fails its
        verification and the operator cannot be factored.

    Notes
    -----
    ``check_every`` is a pure performance knob: it cannot change the converged answer. At ``0`` the
    device tests every iteration and the call returns without waiting for it, which suits a cold
    solve and any solve of more than a few iterations. A positive cadence reads the test on the
    host for the first iterations and, on CUDA, leaves the rest of a longer solve to the device,
    so it costs little more than ``0`` on a long solve and less on one that converges within a few
    iterations -- the shape of a repeated, near-converged solve over one
    [`spd_column_solver`][ordito.linalg.spd_column_solver] state. It also returns host scalars and
    can warn of a solve stopped by its cap.

    The *preconditioner* is not a knob worth turning beyond these four: IC(0) comes out a wash or a
    loss against Jacobi, and ``"chebyshev"`` wins only where the solve is long. See "Why Jacobi" in
    the [`ordito.linalg`][ordito.linalg] module documentation. The *per-iteration* cost of
    batching was a separate lever and has been taken: with more than one column this runs ordito's
    own conjugate gradient rather than ``warp.optim.linear``'s, because Warp's reduction degrades on
    precisely the batched input the worst-case stopping rule needs -- see "Whose conjugate gradient"
    there.

    See Also
    --------
    [`spd_column_solver`][ordito.linalg.spd_column_solver]
    [`replicated_operator`][ordito.linalg.replicated_operator]

    Examples
    --------
    Two right-hand sides, the lumped masses and twice them, solve the heat system to the constants
    ``1`` and ``2``:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    system = od.heat.heat_operators(vertices, faces)[0]  # M - t L, float64
    mass = od.laplacian.mass_matrix_entries(vertices, faces, dtype=wp.float64).numpy()
    rhs = wp.array(np.stack([mass, 2.0 * mass]), dtype=wp.float64)
    solution = wp.zeros_like(rhs)
    iterations, residual, tolerance = od.linalg.solve_spd_columns(
        system, rhs, solution, check_every=1
    )
    print(residual <= tolerance)  # True
    print(solution.numpy().mean(axis=1).round(4))  # [1. 2.]
    ```
    """
    require_same_device(matrix=matrix, rhs=rhs, solution=solution)
    _require_column_shapes(matrix, rhs, solution, "solve_spd_columns")
    if factorization is not None and factorization.matrix is not matrix:
        raise ValueError("solve_spd_columns: factorization holds another operator than matrix")
    if rhs.shape[0] == 0:
        # No column to solve: report a converged zero-iteration solve in the form ``check_every``
        # asks for, without building a solver state for an empty batch.
        if check_every > 0:
            return (0, 0.0, 0.0)
        report: tuple[Any, Any, Any] = (
            _launch.zeros(1, dtype=wp.int32, device=rhs.device),
            _launch.zeros(1, dtype=wp.float64, device=rhs.device),
            _launch.zeros(1, dtype=wp.float64, device=rhs.device),
        )
        return report
    if factorization is not None:
        return _solve_columns_verified(
            matrix,
            rhs,
            solution,
            factorization,
            tol=tol,
            maxiter=maxiter,
            check_every=check_every,
            preconditioner=preconditioner,
        )
    result = _cg_columns(
        matrix,
        rhs,
        solution,
        tol=tol,
        maxiter=maxiter,
        check_every=check_every,
        preconditioner=preconditioner,
        run=True,
        caller="solve_spd_columns",
    )
    # ``check_every=0`` never warns, as in ``solve_spd``: not even on a device that tested the loop
    # from the host and so holds host scalars.
    if check_every > 0:
        _warn_if_not_converged(
            result,
            maxiter if maxiter is not None else CG_MAXITER_FACTOR * int(rhs.shape[1]),
            "solve_spd_columns",
        )
    return result


def _solve_columns_verified(
    matrix: odt.BsrMatrix[wp.float64],
    rhs: odt.Array2dFloat,
    solution: odt.Array2dFloat,
    factorization: OperatorFactorization,
    *,
    tol: float,
    maxiter: int | None,
    check_every: int,
    preconditioner: str | SquaredLaplacianPreconditioner,
) -> tuple[Any, Any, Any]:
    """
    ``solve_spd_columns`` under a ``factorization``: iterate under a budget, verify, else factor.

    Rent or buy: the iteration may spend up to ``CG_FACTOR_AFTER_ROUNDS`` rounds
    (``CG_FACTOR_AFTER_POLYNOMIAL_ROUNDS`` under a polynomial preconditioner), about what the
    factorization would cost, and its result is kept only if it converged and passes the
    componentwise backward-error test. Otherwise the factorization is bought and solves the
    system from zero; under ``"adaptive"`` an operator's first converged iterate to fail that test
    goes on for ``CG_POLISH_ROUNDS`` first. There too it is bought in place of the escalation
    where it is the cheaper of the two (``OperatorFactorization._replaces_escalation``). An
    operator that cannot be factored has only the iteration left, which then continues from its
    iterate to the full cap and warns if it still fails -- unless the refusal was the operator's
    definiteness, when it warns at once.
    """
    n = int(rhs.shape[1])
    cap = maxiter if maxiter is not None else CG_MAXITER_FACTOR * n
    if factorization.factorization is not None:
        factorization.solve(rhs, solution, tol=tol)
        return _direct_result(factorization, tol, check_every, rhs.device)
    polynomial = preconditioner == "chebyshev" or isinstance(
        preconditioner, SquaredLaplacianPreconditioner
    )
    rent = min(cap, CG_FACTOR_AFTER_POLYNOMIAL_ROUNDS if polynomial else CG_FACTOR_AFTER_ROUNDS)
    verdict: int | None = None
    polishes = False
    if preconditioner == "adaptive":
        # Against the escalation, probe included, ``min_quad_with_fixed`` on cotangent Laplacians
        # with 2 vertices to 10 % of them pinned: on CUDA with positions 0.02-0.33x on scans of
        # 440 k and 540 k rows, 0.2-0.9x on 17-36 k, 0.99-1.06x on the well-shaped sphere of 160 k,
        # whose V-cycle takes 16 rounds. With no positions the factorization costs 2-5x as much
        # there and lost on most of them. On the CPU 0.03-0.4x with them, and about as
        # much without. The probe stopping at what a factorization is worth, not at one look after
        # 50 rounds: 0.43-1.04x on CUDA, 0.6-1.05x on the CPU.
        rounds = factorization._replacement_rounds()  # pyright: ignore[reportPrivateUsage]
        if rounds is not None:
            rent = min(rent, 2 * rounds)
        # The probe's escalation test and the verification share one read: the verification's
        # flag also says whether a column stayed outside its threshold, which is the probe's own
        # question, so a solve that settles inside the probe is decided by a single readback.
        adaptive = _AdaptiveCg(
            matrix,
            rhs,
            solution,
            tol=tol,
            maxiter=rent,
            check_every=_supported_check_every(check_every),
            cached=True,
            replacement_rounds=rounds,
        )
        result = adaptive(
            verify=lambda probe: _verdict(matrix, rhs, solution, probe, tol, factorization)
        )
        verdict = adaptive.verdict
        # Once an operator: rounds on every later solve would cost more than the factorization
        # they put off. Not past an escalation, whose solves the rounds of Jacobi do not finish.
        polishes = not (adaptive.escalated or factorization._polished) and cap > rent  # pyright: ignore[reportPrivateUsage]
    else:
        result = _cg_columns(
            matrix,
            rhs,
            solution,
            tol=tol,
            maxiter=rent,
            check_every=check_every,
            preconditioner=preconditioner,
            run=True,
            caller="solve_spd_columns",
        )
    if verdict is None:
        verdict = _verdict(matrix, rhs, solution, result, tol, factorization)
    if verdict == 0:
        return result
    if polishes and verdict == int(kernel_linalg.BACKWARD_ERROR_FAILED):
        factorization._polished = True  # pyright: ignore[reportPrivateUsage]
        polished = _AdaptiveCg(
            matrix,
            rhs,
            solution,
            tol=CG_POLISH_TOLERANCE * tol,
            maxiter=min(CG_POLISH_ROUNDS, cap - rent),
            check_every=_supported_check_every(check_every),
            cached=True,
        )()
        # Judged against the caller's threshold, not its own. Host counts add up; a device count is
        # the last run's, as an escalated solve's is.
        rounds = polished[0] if isinstance(polished[0], wp.array) else result[0] + polished[0]
        result = (rounds, polished[1], result[2])
        if _verdict(matrix, rhs, solution, result, tol, factorization) == 0:
            return result
    if factorization.factor():
        # From zero, not from the rejected iterate: refinement corrects an initial guess through
        # its residual, and the error of that correction scales with the residual's size, so a bad
        # guess leaves a backward error the refinement's step test can stop above (5.9e-7 against
        # 1.9e-12 from zero, on a graded biharmonic system).
        solution.zero_()
        factorization.solve(rhs, solution, tol=tol)
        return _direct_result(factorization, tol, check_every, rhs.device)
    # An operator too large to factor may still converge under the iteration; one the
    # factorization finds indefinite either way round is past what conjugate gradient reaches too.
    if cap > rent and not factorization._indefinite:  # pyright: ignore[reportPrivateUsage]
        result = _cg_columns(
            matrix,
            rhs,
            solution,
            tol=tol,
            maxiter=cap - rent,
            check_every=check_every,
            preconditioner=preconditioner,
            run=True,
            caller="solve_spd_columns",
        )
        if _verdict(matrix, rhs, solution, result, tol, factorization) == 0:
            return result
    warnings.warn(
        "solve_spd_columns: conjugate gradient did not reach a verified solution in "
        f"{cap} iterations and the operator cannot be factored (over "
        "CHOLESKY_MEMORY_BUDGET, or not definite in float64); the result is the last iterate, "
        "not a solution.",
        stacklevel=3,
    )
    return result


def _verdict(
    matrix: odt.BsrMatrix[wp.float64],
    rhs: odt.Array2dFloat,
    solution: odt.Array2dFloat,
    result: tuple[Any, Any, Any],
    tol: float,
    factorization: OperatorFactorization,
) -> int:
    """
    Whether a conjugate-gradient result converged and its solution passes the backward-error test.

    ``0`` when both hold, ``kernels/linalg.BACKWARD_ERROR_UNCONVERGED`` when the result did not
    converge, else ``BACKWARD_ERROR_FAILED``. The convergence half reads the solver's own residual
    against its threshold; the other half recomputes the residual from ``matrix``, entry by entry
    against ``(|A| |x| + |b|)_i``, which a recurrence residual drifting from the true one -- an
    operator ill-conditioned in places -- cannot fool. Both write one device flag, held by
    ``factorization``, read back once.
    """
    _iterations, residual, threshold = result
    # Spelled as the negation of "inside": a ``NaN`` residual is outside every threshold.
    if not isinstance(residual, wp.array) and not float(residual) <= float(threshold):
        return int(kernel_linalg.BACKWARD_ERROR_UNCONVERGED)
    device = rhs.device
    n_columns, n = int(rhs.shape[0]), int(rhs.shape[1])
    flag = factorization._flag = _StampedFlag.reused(factorization._flag, device)  # pyright: ignore[reportPrivateUsage]
    on_device = isinstance(residual, wp.array)
    _launch.launch_tiled(
        kernel_linalg.backward_error_exceeds,
        dim=(_backward_error_blocks(n), n_columns),
        inputs=[matrix.offsets, matrix.columns, matrix.values, solution.flatten(), rhs.flatten(),
                wp.int32(n), wp.float64(max(VERIFIED_BACKWARD_ERROR, 100.0 * tol)),
                residual if on_device else None, threshold if on_device else None,
                wp.int32(flag.base)],
        outputs=[flag.word],
        block_dim=int(kernel_linalg.BACKWARD_ERROR_ROWS),
        device=device,
    )  # fmt: skip
    return flag.verdict()


@overload
def spd_column_solver(
    matrix: odt.BsrMatrix[wp.float64],
    rhs: odt.Array2dFloat,
    solution: odt.Array2dFloat,
    *,
    tol: float = ...,
    maxiter: int | None = ...,
    check_every: int = ...,
    preconditioner: Literal["diag", "chebyshev", "multigrid"] = ...,
    factorize: Literal[False],
    coordinates: wp.array[wp.vec3] | None = ...,
) -> _BatchedCg: ...
@overload
def spd_column_solver(
    matrix: odt.BsrMatrix[wp.float64],
    rhs: odt.Array2dFloat,
    solution: odt.Array2dFloat,
    *,
    tol: float = ...,
    maxiter: int | None = ...,
    check_every: int = ...,
    preconditioner: str = ...,
    factorize: bool = ...,
    coordinates: wp.array[wp.vec3] | None = ...,
) -> _BatchedCg | _AdaptiveCg | _FactoringColumns: ...
def spd_column_solver(
    matrix: odt.BsrMatrix[wp.float64],
    rhs: odt.Array2dFloat,
    solution: odt.Array2dFloat,
    *,
    tol: float = CG_TOLERANCE,
    maxiter: int | None = None,
    check_every: int = CG_CHECK_EVERY,
    preconditioner: str = "diag",
    factorize: bool = True,
    coordinates: wp.array[wp.vec3] | None = None,
) -> _BatchedCg | _AdaptiveCg | _FactoringColumns:
    """
    Pre-allocated batched conjugate-gradient state, for repeated solves of one operator.

    Same solve as [`solve_spd_columns`][ordito.linalg.solve_spd_columns], but the temporary buffers
    and the batch layout are allocated once and the returned state is callable. Build it *outside* a
    per-iteration loop and call it inside: ``solve_spd_columns`` would otherwise reallocate its
    temporaries and rebuild the operator wrappers on every iteration.

    ``rhs`` and ``solution`` are captured at construction, so a loop that overwrites those same
    buffers in place can call the state with no arguments.

    Parameters
    ----------
    matrix
        ``(n, n)`` symmetric positive-definite operator. Held by the returned state. ``float64``, or
        ``float32`` under ``preconditioner="diag"`` alone.
    rhs
        ``(n_rhs, n)`` right-hand sides; re-read from this buffer on every call.
    solution
        ``(n_rhs, n)`` initial guess and result; warm-started from its current contents each call.
    tol
        Relative residual tolerance.
    maxiter
        Iteration cap. Defaults to ``CG_MAXITER_FACTOR * n``.
    check_every
        Iterations between residual tests; see
        [`solve_spd_columns`][ordito.linalg.solve_spd_columns] for the tradeoff and for what the
        default ``0`` does to the values each call returns.
    preconditioner
        ``"diag"``, ``"chebyshev"``, ``"adaptive"`` or ``"multigrid"``, as in
        [`solve_spd_columns`][ordito.linalg.solve_spd_columns]. Built once here and reused by every
        call against this state, which is the shape the V-cycle's setup cost wants; ``"adaptive"``
        decides on every call, and builds its escalation's preconditioner on the first call that
        escalates.
        ``"auto"`` is **not** accepted: it decides on the first solve -- from that system's
        operator, and from the probe when the operator does not settle it -- and a hoisted state
        exists to be driven many times.
    factorize
        From the second call on, solve by a [`sparse_cholesky`][ordito.cholesky.sparse_cholesky]
        factorization of ``matrix`` that the returned state builds and owns, refined to ``tol``,
        rather than iterating. The first call runs the conjugate gradient: one solve does not repay
        a factorization. A factorized call reports zero iterations. ``matrix``'s values must not be
        rewritten in place between calls under ``factorize``, which the factorization would not
        see; a ``float64`` operator only (any other iterates whatever this says).
    coordinates
        ``(n,)`` positions of ``matrix``'s rows, for that factorization's ordering.

    Returns
    -------
    internal batched state
        Callable solver state, this module's own ``_BatchedCg`` at every column count, kept
        internal because a caller never has to name it (see the
        [`ordito.linalg`][ordito.linalg] module's "Whose conjugate gradient").
        Substituted operands must match the construction-time shape, dtype, device and batch
        layout. Each call returns what
        [`solve_spd_columns`][ordito.linalg.solve_spd_columns] returns, including its
        ``check_every=0`` device arrays.

    Raises
    ------
    ValueError
        If ``preconditioner`` is ``"auto"``, for the reason above, or is not one of the four names
        this accepts. Or if ``matrix`` is not ``float64`` and ``preconditioner`` is not ``"diag"``.
        Or if ``rhs`` is not ``(n_rhs, n)`` for ``matrix``'s ``n`` rows, or ``solution`` does not
        have ``rhs``'s shape.
    RuntimeError
        If ``matrix``, ``rhs``, ``solution`` and ``coordinates`` are not all on one device.

    Notes
    -----
    The factorization lives as long as the returned state, and holds device memory of the order
    of the operator's fill-in until the state is dropped.

    See Also
    --------
    [`solve_spd_columns`][ordito.linalg.solve_spd_columns]
    [`OperatorFactorization`][ordito.linalg.OperatorFactorization]

    Examples
    --------
    Build the state once and call it after each in-place rewrite of ``rhs``; from the second call on
    it solves by its own factorization:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    system = od.heat.heat_operators(vertices, faces)[0]  # M - t L, float64
    mass = od.laplacian.mass_matrix_entries(vertices, faces, dtype=wp.float64).numpy()
    rhs = wp.array(mass[None, :], dtype=wp.float64)
    solution = wp.zeros_like(rhs)
    solver = od.linalg.spd_column_solver(system, rhs, solution, check_every=1)
    means = []
    for scale in (1.0, 2.0, 3.0):
        wp.copy(rhs, wp.array(scale * mass[None, :], dtype=wp.float64))
        solver()
        means.append(round(float(solution.numpy().mean()), 4))
    print(means)  # [1.0, 2.0, 3.0]
    ```
    """
    require_same_device(matrix=matrix, rhs=rhs, solution=solution, coordinates=coordinates)
    _require_column_shapes(matrix, rhs, solution, "spd_column_solver")
    state = _cg_columns(
        matrix,
        rhs,
        solution,
        tol=tol,
        maxiter=maxiter,
        check_every=check_every,
        preconditioner=preconditioner,
        run=False,
        caller="spd_column_solver",
    )
    if not factorize or matrix.values.dtype != wp.float64:
        return state
    return _FactoringColumns(
        state, OperatorFactorization(matrix, coordinates), rhs, solution, tol, check_every
    )


def _require_column_shapes(
    matrix: odt.SparseMatrix, rhs: odt.ArrayNd, solution: odt.ArrayNd, caller: str
) -> None:
    """
    Raise unless ``rhs`` is ``(n_rhs, n)`` for ``matrix``'s ``n`` rows and ``solution`` matches it.

    The column solvers read the column count and length off ``rhs``'s shape and launch over that
    many columns of ``matrix``'s length, so a transposed ``(n, n_rhs)`` buffer is not refused by
    any launch: it writes ``n_rhs * n`` columns' worth of entries past the end of a buffer holding
    one, corrupting whatever the allocator placed beside it.
    """
    n = int(matrix.nrow)
    if rhs.ndim != 2 or int(rhs.shape[1]) != n or tuple(solution.shape) != tuple(rhs.shape):
        raise ValueError(
            f"{caller}: rhs and solution must both be (n_rhs, {n}) for a matrix of {n} rows, "
            f"got rhs {tuple(rhs.shape)} and solution {tuple(solution.shape)}"
        )


class _FactoringColumns:
    """
    ``spd_column_solver``'s state under ``factorize``: the iteration, then the factorization.

    The first call runs the conjugate-gradient state; the second factors the operator into the
    ``OperatorFactorization`` this state owns, and it and every later one solve by it, reading
    ``rhs`` and writing ``solution`` as the iteration does. An operator that cannot be factored
    keeps iterating.
    """

    def __init__(
        self,
        state: _BatchedCg | _AdaptiveCg,
        factorization: OperatorFactorization,
        rhs: odt.Array2dFloat,
        solution: odt.Array2dFloat,
        tol: float,
        check_every: int,
    ) -> None:
        self._state = state
        self._factorization = factorization
        self._rhs = rhs
        self._solution = solution
        self._tol = tol
        self._check_every = check_every
        self._calls = 0

    def __call__(self) -> tuple[Any, Any, Any]:
        """Solve, by the iteration on the first call and by the factorization after it."""
        self._calls += 1
        if self._calls == 1 or not self._factorization.factor():
            return self._state()
        _solved_repeatedly(self._factorization)
        self._factorization.solve(self._rhs, self._solution, tol=self._tol)
        return _direct_result(self._factorization, self._tol, self._check_every, self._rhs.device)


def _solved_repeatedly(factorization: OperatorFactorization) -> None:
    """Have a factorization built for many solves record its solve graph on the first one."""
    if factorization.factorization is not None:
        factorization.factorization.records_at_once = True


class OperatorFactorization:
    """
    A sparse Cholesky factorization of one operator, built when asked and owned by its holder.

    The place a caller keeps the factorization of an operator it solves repeatedly: built by
    [`factor`][ordito.linalg.OperatorFactorization.factor] (once; an operator that cannot be
    factored is remembered as such), used by [`solve`][ordito.linalg.OperatorFactorization.solve]
    and by [`solve_spd_settled`][ordito.linalg.solve_spd_settled] when passed there, and dropped by
    [`release`][ordito.linalg.OperatorFactorization.release]. Nothing in this module keeps one
    across calls on its own: whoever holds this object decides how long the factorization lives.

    A ``wp.mat22d``-block operator is factored as its scalar expansion, and a negative
    semi-definite one (a cotangent Laplacian) negated.

    Parameters
    ----------
    matrix
        ``(n, n)`` symmetric positive- or negative-(semi-)definite operator, scalar ``float64`` or
        ``wp.mat22d``-block. Held by this object; its values must not be rewritten in place once
        factored.
    coordinates
        ``(n,)`` positions of ``matrix``'s (block) rows -- a mesh's vertices for a vertex operator
        -- for the factorization's ordering. ``None`` orders by the pattern alone.
    fixed_mask
        ``(n_dofs,)`` mask of the partition ``matrix`` is the free block over, as
        [`partitioned_interior_system`][ordito.linalg.partitioned_interior_system] extracts it;
        given with ``free_map``. ``coordinates`` then places the ``n_dofs`` degrees of freedom, as
        [`free_coordinates`][ordito.linalg.free_coordinates] reads it, and the free rows'
        positions are formed only when a factorization is built.
    free_map
        ``(n_dofs,)`` that partition's compact map, as
        [`free_partition`][ordito.linalg.free_partition] returns it; given with ``fixed_mask``.

    Raises
    ------
    ValueError
        If ``matrix`` is neither ``float64`` nor ``wp.mat22d``-block, or only one of
        ``fixed_mask`` and ``free_map`` is given.
    RuntimeError
        If ``matrix``, ``coordinates``, ``fixed_mask`` and ``free_map`` are not on one device.

    Notes
    -----
    A built factorization holds device memory of the order of the operator's fill-in, reported by
    [`nbytes`][ordito.linalg.OperatorFactorization.nbytes], until it is released or this object
    is dropped.

    See Also
    --------
    [`sparse_cholesky`][ordito.cholesky.sparse_cholesky]
    [`solve_spd_settled`][ordito.linalg.solve_spd_settled]

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    system = od.heat.heat_operators(vertices, faces)[0]  # M - t L, float64
    holder = od.linalg.OperatorFactorization(system, vertices)
    print(holder.factorization is None)  # True
    print(holder.factor(), holder.nbytes > 0)  # True True
    mass = od.laplacian.mass_matrix_entries(vertices, faces, dtype=wp.float64)
    solution = wp.zeros_like(mass)
    holder.solve(mass, solution, tol=1e-12)
    print(f"{solution.numpy().min():.6f} {solution.numpy().max():.6f}")  # 1.000000 1.000000
    holder.release()
    print(holder.nbytes)  # 0
    ```
    """

    # Whether ``solve_spd_settled`` marches the operator when it is too large to factor, or returns
    # without a solution for a caller that solves it by its parts.
    _marches = True

    def __init__(
        self,
        matrix: odt.SparseMatrix,
        coordinates: wp.array[wp.vec3] | None = None,
        *,
        fixed_mask: wp.array[wp.bool] | None = None,
        free_map: wp.array[wp.int32] | None = None,
    ) -> None:
        """Hold ``matrix`` (and the ordering's ``coordinates``) with nothing factored yet."""
        require_same_device(
            matrix=matrix, coordinates=coordinates, fixed_mask=fixed_mask, free_map=free_map
        )
        if matrix.values.dtype not in (wp.float64, wp.mat22d):
            raise ValueError(
                "OperatorFactorization factors a float64 or wp.mat22d operator, got "
                f"{matrix.values.dtype}"
            )
        if (fixed_mask is None) != (free_map is None):
            raise ValueError("OperatorFactorization: give fixed_mask and free_map together")
        self._matrix = matrix
        self._coordinates = coordinates
        # The partition ``coordinates`` are taken over until a factorization needs the free rows'
        # positions (``_ordering_points``): an iterated solve never builds them.
        self._partition = None if fixed_mask is None or free_map is None else (fixed_mask, free_map)
        self._factorization: SparseCholesky | None = None
        self._refused = False
        # Whether the refusal was the operator's definiteness, not its size.
        self._indefinite = False
        # Whether the analysis found the factorization within the budget (``exceeds_budget``), once
        # asked; ``None`` before.
        self._fits: bool | None = None
        # Whether a settled iterate of this operator failed its backward-error check.
        self._iterate_rejected = False
        # Whether a verified solve has gone on past its tolerance to pass that check
        # (``CG_POLISH_ROUNDS``): the next one that fails it is factored.
        self._polished = False
        # A factored solve's device report per tolerance (``_direct_result``), built once: three
        # one-element arrays a call is three allocations on a path that costs a few launches.
        self._reports: dict[float, tuple[Any, Any, Any]] = {}
        # The verified solve's backward-error flag (``_verdict``), kept across solves.
        self._flag: _StampedFlag | None = None

    @property
    def matrix(self) -> odt.SparseMatrix:
        """The operator this factors."""
        return self._matrix

    @property
    def factorization(self) -> SparseCholesky | None:
        """The built factorization; ``None`` before ``factor`` and after ``release``."""
        return self._factorization

    @property
    def nbytes(self) -> int:
        """Device memory the built factorization holds, in bytes; ``0`` when none is."""
        return 0 if self._factorization is None else self._factorization.nbytes

    @property
    def refused(self) -> bool:
        """Whether ``factor`` was refused (indefinite, or past the memory budget) since release."""
        return self._refused

    @property
    def iterate_rejected(self) -> bool:
        """
        Whether a settled iterate of the operator failed its backward-error check, or would have.

        The second where the operator's patches were found ill-conditioned, and it was factored with
        no iteration.
        Set by [`solve_spd_settled`][ordito.linalg.solve_spd_settled] when this holds its
        operator, and kept through [`release`][ordito.linalg.OperatorFactorization.release]: it
        describes the operator, not a factorization. An operator marched at once, past the memory
        budget, never ran the iteration and leaves it unset.
        """
        return self._iterate_rejected

    def factor(
        self, sharing: OperatorFactorization | None = None, *, expandable: bool = False
    ) -> bool:
        """
        Factor the operator unless it already is, or could not be.

        Parameters
        ----------
        sharing
            ``None``, or a factorization of another scalar operator stored over this one's
            pattern (the same ``offsets`` and ``columns`` arrays): when it holds a factorization,
            this one reuses its analysis and pays only the numeric factorization. A
            ``wp.mat22d`` operator stored over a scalar one's pattern derives its analysis from
            that one's when it was built ``expandable``
            ([`with_expanded_operator`][ordito.cholesky.SparseCholesky.with_expanded_operator]).
        expandable
            Build a scalar operator's analysis for a block operator over its pattern to derive
            from, as [`sparse_cholesky`][ordito.cholesky.sparse_cholesky] takes it.

        Returns
        -------
        bool
            Whether a factorization is now held: ``False`` when the operator is over
            [`CHOLESKY_MEMORY_BUDGET`][ordito.cholesky.CHOLESKY_MEMORY_BUDGET] or not definite,
            which is remembered so the attempt is not repeated.
        """
        if self._factorization is not None:
            return True
        if self._refused:
            return False
        blocks = odt.has_blocks(self._matrix, wp.mat22d)
        scalar = (
            od.array.scalar_expansion(self._matrix)
            if blocks
            else cast("odt.BsrMatrix[wp.float64]", self._matrix)
        )
        shared = None
        if (
            sharing is not None
            and not odt.has_blocks(sharing.matrix, wp.mat22d)
            and sharing.matrix.offsets is self._matrix.offsets
            and sharing.matrix.columns is self._matrix.columns
        ):
            shared = sharing.factorization
        try:
            # Either sign, over one analysis: a cotangent operator is negative definite.
            if shared is not None and not blocks:
                self._factorization = shared.with_operator(_storage_alias(scalar))
            elif shared is not None and shared.expandable:
                self._factorization = shared.with_expanded_operator(_storage_alias(scalar))
            else:
                points = _expanded_coordinates(self._ordering_points(), 2 if blocks else 1)
                self._factorization = sparse_cholesky(
                    _storage_alias(scalar),
                    points,
                    negated=None,
                    expandable=expandable and not blocks,
                )
        except NotPositiveDefiniteError:
            self._indefinite = True
        except ValueError:
            # Over the memory budget (or int32 indexing): the same for either sign.
            self._indefinite = False
        else:
            return True
        self._refused = True
        return False

    def exceeds_budget(self) -> bool:
        """
        Whether the operator is too large to factor within the memory budget, asked ahead.

        Nothing is factored. An operator whose size says it may need more than
        [`CHOLESKY_MEMORY_BUDGET`][ordito.cholesky.CHOLESKY_MEMORY_BUDGET] is measured by its
        analysis alone ([`factorization_nbytes`][ordito.cholesky.factorization_nbytes]) the
        first time, unless it has so many rows that it needs more whatever its structure, and the
        verdict is kept until
        [`release`][ordito.linalg.OperatorFactorization.release]; one found too large is
        [`refused`][ordito.linalg.OperatorFactorization.refused] as ``factor`` would have been.
        [`solve_spd_settled`][ordito.linalg.solve_spd_settled] asks it before iterating over the
        whole operator, and marches one that is.

        Returns
        -------
        bool
            ``True`` when a factorization would be refused for its size (or ``factor`` already
            was); ``False`` when it fits, is held, or the operator is too small to need asking.
        """
        if self._factorization is not None:
            return False
        if self._refused:
            return not self._indefinite
        if self._fits is None:
            blocks = odt.has_blocks(self._matrix, wp.mat22d)
            width = 2 if blocks else 1
            if not _could_exceed_budget(int(self._matrix.nrow) * width, width):
                return False
            if _surely_exceeds_budget(int(self._matrix.nrow) * width):
                self._fits, self._refused = False, True
                return True
            scalar = (
                od.array.scalar_expansion(self._matrix)
                if blocks
                else cast("odt.BsrMatrix[wp.float64]", self._matrix)
            )
            points = _expanded_coordinates(self._ordering_points(), width)
            self._fits = factorization_nbytes(scalar, points) <= od.cholesky.CHOLESKY_MEMORY_BUDGET
            if not self._fits:
                self._refused = True
        return not self._fits

    def _replacement_rounds(self) -> int | None:
        """
        About how many Jacobi rounds factoring costs, or ``None`` where it replaces no escalation.

        On the CPU it always is cheaper than any iteration past a Jacobi probe that failed; on CUDA
        where the rows' positions, known, order it. And it must be likely to fit the memory budget,
        from the row count alone with nothing analysed: an operator answered for may still be
        refused by its analysis, which costs a small part of the iteration it then goes back to.
        """
        ordered = self._coordinates is not None
        on_cpu = self._matrix.device.is_cpu
        if self._refused or not (ordered or on_cpu):
            return None
        width = 2 if odt.has_blocks(self._matrix, wp.mat22d) else 1
        row_bytes = _FACTOR_ROW_BYTES_ORDERED if ordered else _FACTOR_ROW_BYTES
        rows = int(self._matrix.nrow) * width
        if rows * width * row_bytes > od.cholesky.CHOLESKY_MEMORY_BUDGET:
            return None
        if on_cpu:
            rounds = max(_FACTOR_ROUNDS_CPU, _FACTOR_LEAST_ROW_ROUNDS_CPU // max(rows, 1))
        else:
            rounds = _rounds_worth(_FACTOR_ROUNDS_CUDA, rows)
        return rounds if ordered else int(_FACTOR_ROUNDS_UNORDERED * rounds)

    def _ordering_points(self) -> wp.array[wp.vec3] | None:
        """Return the rows' positions, formed from the partition the first time they are needed."""
        if self._partition is not None:
            fixed_mask, free_map = self._partition
            self._coordinates = free_coordinates(
                self._coordinates, fixed_mask, free_map, int(self._matrix.nrow)
            )
            self._partition = None
        return self._coordinates

    def _systems(self) -> tuple[wp.array[wp.vec3] | None, int, int]:
        """Return the points the operator's rows sit at, and its 2-vector and scalar systems."""
        blocks = odt.has_blocks(self._matrix, wp.mat22d)
        return self._ordering_points(), int(blocks), int(not blocks)

    def solve(
        self, rhs: odt.ArrayNd, solution: odt.ArrayNd, *, tol: float, componentwise: bool = False
    ) -> None:
        """
        Solve by the built factorization, refined to ``tol``.

        Parameters
        ----------
        rhs
            ``(n,)`` right-hand side (``wp.vec2d`` against a block operator), or ``(n_columns, n)``
            ``float64`` columns against a scalar one.
        solution
            Same shape and dtype as ``rhs``: the initial guess, overwritten with the answer.
        tol
            Refinement tolerance, as [`SparseCholesky.solve`][ordito.cholesky.SparseCholesky.solve]
            reads it.
        componentwise
            Refine every entry to its own size.

        Raises
        ------
        ValueError
            If nothing is factored.
        """
        if self._factorization is None:
            raise ValueError("OperatorFactorization.solve: nothing is factored; call factor()")
        if rhs.dtype == wp.vec2d:
            rhs, solution = _as_scalar_view(rhs), _as_scalar_view(solution)
        self._factorization.solve(rhs, solution, tol=tol, componentwise=componentwise)

    def release(self) -> None:
        """Drop the factorization and forget a refused attempt; the next ``factor`` builds anew."""
        self._factorization = None
        self._refused = False
        self._indefinite = False
        self._fits = None


def solve_spd_settled(
    matrix: odt.SparseMatrix,
    rhs: odt.ArrayNd,
    solution: odt.ArrayNd,
    *,
    check_rounds: int,
    change_tolerance: float,
    settle_rounds: int,
    maxiter: int | None = None,
    preconditioner: wpl.LinearOperator | None = None,
    factorization: OperatorFactorization | None = None,
    narrow_values: bool = True,
) -> wp.array[wp.int32]:
    """
    Solve an SPD system until every entry of the solution has settled relative to itself.

    For systems whose solution spans many orders of magnitude, where a residual tolerance says
    nothing about the small entries: the heat method's diffusions, whose far field sits hundreds of
    orders of magnitude below the source and is still zero, or noise, long after the residual has
    converged. A Jacobi conjugate gradient runs at a zero residual tolerance, one continuous
    iteration, and every ``check_rounds`` rounds compares the iterate with the one
    ``check_rounds`` earlier: it stops once no entry has newly become non-zero and none moved by
    ``change_tolerance`` or more of its own value -- or ``settle_rounds`` rounds after the count of
    non-zero entries last changed, the bound for an entry that never settles because it cancels
    toward zero. Or at ``maxiter``.

    By default (``narrow_values``) the iteration reads a ``float64`` operator's values in
    ``float32``, widened as they are read and accumulated in ``float64``: past a few tens of
    thousands of rows a round is bound by its bytes and the values are its largest stream. The
    system solved therefore differs from ``matrix`` by one rounding per stored entry, which on the
    heat method's operators is orders of magnitude below the method's own discretization error.
    The residual, the iterate and every reduction stay ``float64``.

    The check is tested on the device, inside the solve's recorded loop. As with
    [`solve_spd`][ordito.linalg.solve_spd], the solver state is kept for ``matrix``'s lifetime and
    a later solve against it replays the recorded loop.

    On a CUDA device, a ``factorization`` that holds its rows' coordinates replaces that iteration
    by a relaxation of overlapping patches of rows close in space, each solved on its own, until
    every row's componentwise backward error is about ``1e-9`` or less; ``check_rounds``,
    ``change_tolerance``, ``settle_rounds``, ``maxiter`` and ``narrow_values`` then play no part.
    The iteration still runs where the patches are slow to solve (a diffusion over a long time) or
    stop improving, from what they left; and an operator whose patches are ill-conditioned (a mesh
    of needles) is factored at once, as a rejected iterate's is below. Unless
    [`ordito.config`][ordito.config] asks for deterministic results, a relaxed solution repeats
    from run to run to that error only, not bit for bit.

    The settled iterate is then verified: where its componentwise backward error exceeds
    [`SETTLE_BACKWARD_ERROR`][ordito.linalg.SETTLE_BACKWARD_ERROR] -- conjugate gradient's
    round-off swamping entries far below the peak, on an operator ill-conditioned in places -- the
    system is solved again by a [`sparse_cholesky`][ordito.cholesky.sparse_cholesky]
    factorization, refined componentwise. The verification reads back one flag. The factorization
    is built in ``factorization`` when one is passed, where the caller keeps it; and a
    ``factorization`` that already holds one is solved by directly, with no iteration.

    An operator too large to factor (over
    [`CHOLESKY_MEMORY_BUDGET`][ordito.cholesky.CHOLESKY_MEMORY_BUDGET]) and not solved by its
    patches is marched instead, without the settled iteration: solved a band at a time outward from
    the right-hand side's support, each band by conjugate gradient with the values already finished
    as its boundary data and scaled so its front is of order one, keeping the entries it resolves.
    Each entry matches a direct solve's to about ``1e-6`` of the largest entry around it (a
    ``wp.mat22d`` operator's through its scalar expansion, so a vector to about that much of
    itself), at any depth below the peak, and on such an operator the march costs less than the
    settled iteration, whether that iteration would pass its check or not. Whether the operator is
    too large is asked of its analysis alone
    ([`exceeds_budget`][ordito.linalg.OperatorFactorization.exceeds_budget]) when its size says it
    may be, the verdict kept in ``factorization``; an operator found too large only when its
    rejected iterate's fallback is refused is marched then. One that is not positive definite
    returns its settled iterate as it is.

    Parameters
    ----------
    matrix
        ``(n, n)`` symmetric positive-definite operator, scalar ``float64`` or ``wp.mat22d``-block.
    rhs
        ``(n,)`` right-hand side, ``float64`` or ``wp.vec2d`` matching ``matrix``, or
        ``(n_columns, n)`` ``float64`` columns against a scalar ``matrix``, solved together.
    solution
        ``(n,)`` or ``(n_columns, n)`` initial guess, overwritten with the result. Same shape and
        dtype as ``rhs``, contiguous.
    check_rounds
        Rounds between checks.
    change_tolerance
        Largest relative change per entry over ``check_rounds`` rounds that counts as settled.
    settle_rounds
        Rounds after the non-zero count last changed at which the solve stops regardless.
    maxiter
        Iteration cap. When ``None``, uses
        [`CG_MAXITER_FACTOR`][ordito.linalg.CG_MAXITER_FACTOR] times the number of rows.
    preconditioner
        ``None``, or the operator [`jacobi_preconditioner`][ordito.linalg.jacobi_preconditioner]
        built for ``matrix``: the solve is Jacobi-preconditioned either way.
    factorization
        ``None``, or an [`OperatorFactorization`][ordito.linalg.OperatorFactorization] of
        ``matrix``: the caller-owned place for the fallback's factorization (built there, and so
        kept for the caller's next solve), and the direct solve when it already holds one. Without
        it a fallback's factorization is built for this solve and dropped.
    narrow_values
        Whether the iteration reads the values in ``float32``. ``False`` reads them as stored, at
        twice the value bytes a round: for an operator whose entries the answer is sensitive to,
        such as a vector system's rotations, which ``float32`` rounding moves a log map on a mesh
        with needles by about ``1e-4``.

    Returns
    -------
    wp.array[wp.int32]
        ``(1,)`` device array holding the rounds that took a step: the conjugate gradient's, the
        patches' where those solved the system, the band solves' when it marched at once, and zero
        when the solve went to a factorization directly. It
        belongs to the solver
        state kept for ``matrix`` and is overwritten by the next solve against it -- or, for an
        operator rebuilt per call, against the next operator of its shape, whose solve takes the
        same state (see [`solve_spd`][ordito.linalg.solve_spd]).

    Raises
    ------
    ValueError
        If ``matrix`` and ``rhs`` are not one of the three pairings above, ``preconditioner`` is
        not ``None`` or ``matrix``'s own Jacobi preconditioner, or ``factorization`` is not
        ``matrix``'s.
    RuntimeError
        If ``matrix``, ``rhs``, ``solution`` and ``preconditioner`` are not all on one device.

    See Also
    --------
    [`solve_spd`][ordito.linalg.solve_spd]
    [`solve_spd_columns`][ordito.linalg.solve_spd_columns]
    [`OperatorFactorization`][ordito.linalg.OperatorFactorization]

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    system = od.heat.heat_operators(vertices, faces)[0]  # M - t L, float64
    mass = od.laplacian.mass_matrix_entries(vertices, faces, dtype=wp.float64)
    solution = wp.zeros_like(mass)
    rounds = od.linalg.solve_spd_settled(
        system, mass, solution, check_rounds=4, change_tolerance=1e-8, settle_rounds=64
    )
    print(rounds.shape)  # (1,)
    print(f"{solution.numpy().min():.6f} {solution.numpy().max():.6f}")  # 1.000000 1.000000
    ```
    """
    require_same_device(matrix=matrix, rhs=rhs, solution=solution, preconditioner=preconditioner)
    if factorization is not None and factorization.matrix is not matrix:
        raise ValueError("solve_spd_settled: factorization holds another operator than matrix")
    columns = rhs.ndim == 2
    if columns:
        if (
            not odt.has_blocks(matrix, wp.float64)
            or rhs.dtype != wp.float64
            or preconditioner is not None
        ):
            raise ValueError(
                "solve_spd_settled solves (n_columns, n) float64 columns against a float64 matrix "
                "with no preconditioner argument"
            )
        n_columns, n_rows = int(rhs.shape[0]), int(rhs.shape[1])
        rhs_flat, solution_flat = rhs.flatten(), solution.flatten()
    else:
        dtype_ok = (matrix.values.dtype, rhs.dtype) in (
            (wp.float64, wp.float64),
            (wp.mat22d, wp.vec2d),
        )
        if not dtype_ok or _batched_preconditioner_kind(matrix, rhs, preconditioner) != "diag":
            raise ValueError(
                "solve_spd_settled solves a float64 or wp.mat22d system under its own Jacobi "
                "preconditioner"
            )
        n_columns, n_rows = 1, int(rhs.shape[0])
        rhs_flat, solution_flat = rhs, solution
    if odt.has_blocks(matrix, wp.mat22d):
        # Solved as its scalar expansion, as ``solve_spd`` does (``_solve_spd_batched``).
        scalar = od.array.scalar_expansion(matrix)
        rhs_flat, solution_flat = _as_scalar_view(rhs), _as_scalar_view(solution)
    else:
        scalar = cast("odt.BsrMatrix[wp.float64]", matrix)
    if factorization is not None and factorization.factorization is not None:
        # The caller holds this operator's factorization: solve by it directly.
        factorization.solve(
            _columns_view(rhs_flat, n_columns), _columns_view(solution_flat, n_columns),
            tol=SETTLE_DIRECT_TOLERANCE, componentwise=True,
        )  # fmt: skip
        return _direct_result(factorization, SETTLE_DIRECT_TOLERANCE, 0, rhs.device)[0]
    width = 2 if odt.has_blocks(matrix, wp.mat22d) else 1
    holder = factorization
    if holder is None and _could_exceed_budget(int(scalar.nrow), width):
        holder = OperatorFactorization(matrix)
    if holder is not None:
        # The patches first: an operator they solve needs no analysis of whether its factorization
        # fits. One that is surely too large is marched as cheaply or cheaper (2026-12-30, the
        # patches forced: ``icosphere(9)`` 236 ms against 120, ``icosphere(10)`` and ``lucy`` never
        # settle), and one already found so has failed them.
        relaxed = None
        if not holder.refused and not _surely_exceeds_budget(int(scalar.nrow)):
            relaxed = _relax_in_patches(holder, scalar, rhs_flat, solution_flat, n_columns)
        if relaxed is not None and relaxed > 0:
            return _launch.full(1, relaxed, dtype=wp.int32, device=rhs.device)
        if holder.exceeds_budget():
            if not holder._marches:  # pyright: ignore[reportPrivateUsage]
                # The caller solves the system by its parts, from what the patches left.
                return _launch.zeros(1, dtype=wp.int32, device=rhs.device)
            # Past the budget the march costs less than the settled iteration, whether the iterate
            # would pass its check or not: march at once.
            rounds = _march_columns(
                scalar, rhs_flat, solution_flat, n_columns, scalar_rows=width == 1
            )
            return _launch.full(1, rounds, dtype=wp.int32, device=rhs.device)
        if relaxed == 0:
            # Patches this hard to solve are an operator whose settled iterate fails its check:
            # factor it without running one.
            holder._iterate_rejected = True  # pyright: ignore[reportPrivateUsage]
            if holder.factor():
                _launch.zero_(solution_flat)
                holder.solve(
                    _columns_view(rhs_flat, n_columns), _columns_view(solution_flat, n_columns),
                    tol=SETTLE_DIRECT_TOLERANCE, componentwise=True,
                )  # fmt: skip
                return _direct_result(holder, SETTLE_DIRECT_TOLERANCE, 0, rhs.device)[0]
    solver = _cached_solver(
        scalar,
        n_columns,
        tol=0.0,
        maxiter=CG_MAXITER_FACTOR * n_rows if maxiter is None else maxiter,
        check_every=_supported_check_every(0),
        preconditioner="diag",
        settle=(int(check_rounds), float(change_tolerance), int(settle_rounds)),
        narrow_values=narrow_values,
        pooled=True,
    )
    solver.solve(rhs_flat, solution_flat)
    # The settle rule decides *when to stop*, not whether the iterate is right: on an operator
    # whose conditioning is extreme in places (a strongly graded mesh, a scan's slivers) conjugate
    # gradient's round-off swamps the far field's entries long before they settle, and the
    # iterate "settles" on garbage. The componentwise backward error of the result catches it
    # exactly (a settled solve sits orders of magnitude below the bar, a failed one at 1), and the
    # direct factorization -- which reaches every entry with its own relative precision -- takes
    # over. One four-byte read: the decision to factor is the host's.
    flag = solver.flag = _StampedFlag.reused(solver.flag, rhs.device)
    _launch.launch_tiled(
        kernel_linalg.backward_error_exceeds,
        dim=(_backward_error_blocks(int(scalar.nrow)), n_columns),
        inputs=[scalar.offsets, scalar.columns, scalar.values, solution_flat, rhs_flat,
                wp.int32(int(scalar.nrow)), wp.float64(SETTLE_BACKWARD_ERROR), None, None,
                wp.int32(flag.base)],
        outputs=[flag.word],
        block_dim=int(kernel_linalg.BACKWARD_ERROR_ROWS),
        device=rhs.device,
    )  # fmt: skip
    if flag.verdict() == 0:
        return solver.iterations
    fallback = holder if holder is not None else OperatorFactorization(matrix)
    fallback._iterate_rejected = True  # pyright: ignore[reportPrivateUsage]
    if not fallback.factor():
        if fallback._indefinite:  # pyright: ignore[reportPrivateUsage]
            # No warning: the check also fails on a far field near the bottom of the ``float64``
            # range, where the iterate's directions are right (the heat diffusions at a large
            # ``t``), so it cannot tell the caller the answer is wrong. A caller that can is the
            # one to say so.
            return solver.iterations
        # Too large to factor after all (an operator denser than ``_FACTOR_ROW_BYTES`` a row
        # below the size test): march, which reaches every entry with its own precision too, and
        # so do this operator's later solves.
        _march_columns(scalar, rhs_flat, solution_flat, n_columns, scalar_rows=width == 1)
        return solver.iterations
    # From zero, not from the rejected iterate, as ``_solve_columns_verified`` refines.
    _launch.zero_(solution_flat)
    fallback.solve(
        _columns_view(rhs_flat, n_columns), _columns_view(solution_flat, n_columns),
        tol=SETTLE_DIRECT_TOLERANCE, componentwise=True,
    )  # fmt: skip
    return solver.iterations


def _relax_in_patches(
    holder: OperatorFactorization,
    matrix: odt.BsrMatrix[wp.float64],
    rhs: wp.array[wp.float64],
    solution: wp.array[wp.float64],
    n_columns: int,
) -> int | None:
    """
    Solve ``holder``'s operator by overlapping patches of rows close in space (CUDA only).

    ``matrix`` is its scalar form, ``rhs`` and ``solution`` hold ``n_columns`` flat columns and
    ``solution`` is the initial guess, overwritten. Returns the rounds taken once every row's
    componentwise backward error is within ``_PATCH_TOLERANCE``; ``0`` when enough patches are
    ill-conditioned that the operator wants factoring, with nothing written; ``None`` when it does
    not apply (no row positions, the CPU device, patches slow to solve), again with nothing written,
    or gave up (its rounds stalled or reached their limit), with ``solution`` the iterate it had:
    the iteration takes 208 rounds from there where it takes 304 from zero (``saddle``).
    """
    device = rhs.device
    points, n_vectors, n_scalars = holder._systems()  # pyright: ignore[reportPrivateUsage]
    if points is None or not wp.get_device(device).is_cuda:
        return None
    n = int(matrix.nrow)
    n_patches = math.ceil(n / kernel_patches.PATCH_OWN)
    order = space_filling_order(points)
    if n_vectors > 0 or n_scalars > 1:
        rows = _launch.empty(n, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_patches.patch_row_order,
            dim=points.size,
            inputs=[order, wp.int32(n_vectors), wp.int32(n_scalars)],
            outputs=[rows],
            device=device,
        )
        order = rows
    scales = _launch.empty(n, dtype=wp.float64, device=device)
    # ``touched``: the turn each patch of each column last wrote in, filled by the first round.
    ranks, members, near, sizes, touched = _launch.carve(
        wp.int32,
        (
            n,
            n_patches * kernel_patches.PATCH_ROWS,
            n_patches * kernel_patches.PATCH_NEAR,
            n_patches,
            n_columns * n_patches,
        ),
        device,
    )
    _launch.launch(
        kernel_patches.diagonal_scales,
        dim=n,
        inputs=[matrix.offsets, matrix.columns, matrix.values, order],
        outputs=[scales, ranks],
        device=device,
    )
    starts, columns = _launch.carve(
        wp.uint16,
        (n_patches * (kernel_patches.PATCH_ROWS + 1), n_patches * kernel_patches.PATCH_ENTRIES),
        device,
    )
    values = _launch.empty(
        n_patches * kernel_patches.PATCH_ENTRIES, dtype=wp.float32, device=device
    )
    limit = _PATCH_ROUNDS + math.ceil(_PATCH_ROUNDS_PER_WIDTH * math.sqrt(n_patches))
    # Slots 0 and 1 count the patches the trial finds slow and hard, slot ``1 + t`` those round
    # ``t`` left unsettled.
    counts = _launch.zeros(2 + limit, dtype=wp.int32, device=device)
    _launch.launch_tiled(
        kernel_patches.build_patches,
        dim=(n_patches,),
        inputs=[order, ranks, matrix.offsets, matrix.columns, matrix.values, scales],
        outputs=[members, sizes, starts, columns, values, near, counts],
        block_dim=kernel_patches.PATCH_OWN,
        device=device,
    )
    # In place a patch reads what its neighbours have written so far, which saves rounds but not
    # the same ones each run: the deterministic setting alternates two iterates.
    iterates = (solution, _launch.empty_like(solution) if is_deterministic() else solution)

    def launch_round(turn: int) -> None:
        _launch.launch_tiled(
            kernel_patches.patch_round_blocks if n_vectors > 0 else kernel_patches.patch_round,
            dim=(1 if turn == 0 else n_columns, n_patches),
            inputs=[
                wp.int32(turn == 0),
                wp.int32(1 + turn),
                near,
                members,
                sizes,
                starts,
                columns,
                values,
                matrix.offsets,
                matrix.columns,
                matrix.values,
                scales,
                rhs,
                wp.float64(_PATCH_TOLERANCE),
                iterates[(turn + 1) % 2],
            ],
            outputs=[touched, iterates[turn % 2], counts],
            block_dim=kernel_patches.PATCH_OWN,
            device=device,
        )

    launch_round(0)
    # Readback: which solve suits the operator is the host's to branch on.
    slow, hard = read_values(counts, 0, 2)
    if hard > _PATCH_HARD_SHARE * n_patches:
        return 0
    if slow > _PATCH_SLOW_SHARE * n_patches:
        return None
    turn = 0
    batch = _PATCH_FIRST_ROUNDS + math.ceil(math.sqrt(n_patches))
    fewest, stalled = n_patches * n_columns + 1, 0
    while turn < limit:
        for _ in range(min(batch, limit - turn)):
            turn += 1
            launch_round(turn)
        batch = _PATCH_ROUNDS_PER_READ
        # Readback: the rounds stop when one leaves no patch unsettled, or when they stall.
        unsettled = read_scalar(counts, 1 + turn)
        if unsettled == 0:
            if iterates[turn % 2] is not solution:
                _launch.copy(solution, iterates[turn % 2])
            return turn
        stalled = 0 if unsettled < fewest else stalled + 1
        fewest = min(fewest, unsettled)
        if stalled == _PATCH_STALLED_READS:
            break
    if iterates[turn % 2] is not solution:
        _launch.copy(solution, iterates[turn % 2])
    return None


def _could_exceed_budget(n_rows: int, width: int) -> bool:
    """
    Whether an operator of ``n_rows`` scalar rows may need more than the factorization budget.

    ``width`` is its blocks' width, ``2`` for a ``wp.mat22d`` operator's expansion, whose rows
    are each coupled to twice as many.
    """
    return n_rows * width * _FACTOR_ROW_BYTES > od.cholesky.CHOLESKY_MEMORY_BUDGET


def _surely_exceeds_budget(n_rows: int) -> bool:
    """Whether an operator of ``n_rows`` scalar rows needs more than the factorization budget."""
    return n_rows * _FACTOR_ROW_BYTES_LEAST > od.cholesky.CHOLESKY_MEMORY_BUDGET


def _march_columns(
    matrix: odt.BsrMatrix[wp.float64],
    rhs: wp.array[wp.float64],
    solution: wp.array[wp.float64],
    n_columns: int,
    *,
    scalar_rows: bool,
) -> int:
    """
    March each of ``n_columns`` flat columns of ``rhs`` into ``solution``; return the rounds.

    ``scalar_rows`` says ``matrix`` is a scalar operator, not a ``wp.mat22d`` one's expansion.
    """
    n = int(matrix.nrow)
    rounds = 0
    for column in range(n_columns):
        rounds += _march_settled(
            matrix,
            _launch.view(rhs, column * n, (column + 1) * n),
            _launch.view(solution, column * n, (column + 1) * n),
            multigrid=scalar_rows,
        )
    return rounds


def _march_settled(
    matrix: odt.BsrMatrix[wp.float64],
    rhs: wp.array[wp.float64],
    solution: wp.array[wp.float64],
    *,
    multigrid: bool,
) -> int:
    """
    Solve ``matrix x = rhs`` into ``solution`` band by band, every entry to its own precision.

    The fallback of ``solve_spd_settled`` where an operator's factorization is refused: a band is
    the rows not yet finished within ``hops`` hops of the finished ones (of ``rhs``'s support at
    first), solved by conjugate gradient with the finished values as its Dirichlet data and zero
    beyond it, scaled so its front is ``O(1)``; its rows both resolved and clear of the zero it
    stands on are finished (``kernels/linalg.march_band_commit``), and the march goes on from them
    until no unfinished row borders a finished one. Rows ``rhs`` reaches no band of stay zero.
    ``multigrid`` lets a large band escalate to a V-cycle (``_solve_large_band``), a smoothed
    aggregation that helps a scalar operator's band and not a ``wp.mat22d`` operator's expansion
    (``kernels/linalg.py``'s march section). Returns the band solves' rounds.
    """
    device = rhs.device
    n = int(matrix.nrow)
    offsets, columns, values = matrix.offsets, matrix.columns, matrix.values
    deterministic = is_deterministic()
    finished = _launch.zeros(n, dtype=wp.int32, device=device)
    local = _launch.full(n, -1, dtype=wp.int32, device=device)
    # Twice the rows under the deterministic setting: the radix sort's double buffer.
    band = _launch.empty(2 * n if deterministic else n, dtype=wp.int32, device=device)
    order = _launch.empty(2 * n, dtype=wp.int32, device=device) if deterministic else None
    tentative = _launch.zeros(n, dtype=wp.float64, device=device)
    count = _launch.zeros(1, dtype=wp.int32, device=device)
    words = _launch.zeros(kernel_linalg.MARCH_WORDS, dtype=wp.float64, device=device)
    _launch.zero_(solution)
    cuda = wp.get_device(device).is_cuda
    stride = _MARCH_HOP_THREADS if cuda else 1
    resolved, margin = math.exp(-_MARCH_RESOLVED), math.exp(_MARCH_MARGIN)
    span_target = _MARCH_RESOLVED + _MARCH_MARGIN
    hops = _MARCH_FIRST_HOPS
    started = False
    rounds = 0
    # Whether a large band's Jacobi probe gave way to the V-cycle (``_solve_large_band``).
    escalated = False
    # The length of the last band that held every unfinished row it could reach (no outer layer):
    # the next band is that band less the rows it finished, so the same length again means it
    # finished none (a non-finite solve), and the march stops rather than repeat it.
    whole = -1
    while True:
        bounds = _launch.zeros(hops + 2, dtype=wp.int32, device=device)
        _launch.zero_(count)
        if started:
            _launch.launch(
                kernel_linalg.march_seed_front,
                dim=n,
                inputs=[offsets, columns, finished],
                outputs=[local, band, count],
                device=device,
            )
        else:
            _launch.launch(
                kernel_linalg.march_seed_support,
                dim=n,
                inputs=[rhs],
                outputs=[local, band, count],
                device=device,
            )
        _launch.launch(
            kernel_linalg.march_close_hop, dim=1, inputs=[count, 1], outputs=[bounds], device=device
        )
        for hop in range(1, hops + 1):
            _launch.launch(
                kernel_linalg.march_expand_band,
                dim=stride,
                inputs=[offsets, columns, finished, bounds, hop, stride],
                outputs=[local, band, count],
                device=device,
            )
            _launch.launch(
                kernel_linalg.march_close_hop,
                dim=1,
                inputs=[count, hop + 1],
                outputs=[bounds],
                device=device,
            )
        # Host readback: the band's length sizes its system, and an empty band ends the march.
        m = int(read_scalar(count, 0))
        if m == 0 or m == whole:
            return rounds
        if order is not None:
            # The claims' arrival order would number the band system's rows differently run to
            # run; sorted, the band's rows are numbered as the operator's are.
            _launch.radix_sort_pairs(band, order, m)
            _launch.launch(
                kernel_scatter.scatter_index, dim=m, inputs=[band], outputs=[local], device=device
            )
        band_offsets = _launch.zeros(m + 1, dtype=wp.int32, device=device)
        _launch.zero_(words)
        _launch.launch(
            kernel_linalg.march_band_rows,
            dim=m,
            inputs=[offsets, columns, band, local, finished, solution, rhs],
            outputs=[band_offsets, words],
            device=device,
        )
        nnz = scan_count(_launch.view(band_offsets, 1, m + 1))
        band_columns = _launch.empty(nnz, dtype=wp.int32, device=device)
        band_values = _launch.empty(nnz, dtype=wp.float64, device=device)
        band_rhs = _launch.empty(m, dtype=wp.float64, device=device)
        x = _launch.empty(m, dtype=wp.float64, device=device)
        _launch.launch(
            kernel_linalg.march_band_system,
            dim=m,
            inputs=[offsets, columns, values, band, local, finished, solution, rhs, tentative,
                    words, band_offsets],
            outputs=[band_columns, band_values, band_rhs, x],
            device=device,
        )  # fmt: skip
        system = od.array.bsr_from_csr(m, m, band_offsets, band_columns, band_values)
        if multigrid and cuda and m >= _MARCH_MULTIGRID_FROM:
            # A large band takes a multigrid V-cycle once Jacobi has shown it slow: the adaptive
            # probe escalates warm, and a march whose band escalated starts its later large bands
            # under the V-cycle (their conditioning is the operator's).
            iterations, escalated = _solve_large_band(system, band_rhs, x, escalated)
        else:
            iterations = int(
                solve_spd(system, band_rhs, x, tol=_MARCH_TOLERANCE, name="solve_spd_settled")[0]
            )
        rounds += iterations
        _launch.launch(
            kernel_linalg.march_band_extremes,
            dim=m,
            inputs=[offsets, columns, band, local, finished, x],
            outputs=[words],
            device=device,
        )
        # Host readback: the band's peak and outer layer set the rows it finishes and the next
        # band's hops.
        peak, outer, has_outer = (float(word) for word in read_values(words, 1, 3))
        threshold = resolved * peak
        if has_outer > 0.0:
            # An outer layer the solve left below its own tolerance of the peak is unresolved,
            # not zero.
            outer = max(outer, _MARCH_TOLERANCE * peak)
            threshold = max(threshold, margin * outer)
            span = math.log(peak / outer) if peak > outer else 0.0
            target = hops * _MARCH_GROWTH if span <= 0.0 else math.ceil(hops * span_target / span)
            hops = min(hops * _MARCH_GROWTH, max(hops // 2, target, 1))
        keep = _launch.empty(m, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_linalg.march_band_commit,
            dim=m,
            inputs=[
                offsets,
                columns,
                band,
                local,
                finished,
                x,
                words,
                threshold,
                threshold * _MARCH_DOMINATED,
            ],
            outputs=[solution, tentative, keep],
            device=device,
        )
        _launch.launch(
            kernel_linalg.march_band_release,
            dim=m,
            inputs=[band, keep],
            outputs=[local, finished],
            device=device,
        )
        # A band too thin to finish anything is grown from the same rows again.
        started = started or peak >= threshold
        whole = -1 if has_outer > 0.0 else m


def _solve_large_band(  # cuda only
    system: odt.BsrMatrix[wp.float64],
    rhs: wp.array[wp.float64],
    x: wp.array[wp.float64],
    escalated: bool,
) -> tuple[int, bool]:
    """
    Solve a large band of ``_march_settled`` into ``x`` (its guess).

    Jacobi under the adaptive probe, escalating warm to a multigrid V-cycle (past
    ``CG_ADAPTIVE_MULTIGRID_FROM`` rows) -- or the V-cycle at once when an earlier band of the
    march ``escalated``. Returns the rounds, and whether this band or an earlier one escalated.
    """
    m = int(system.nrow)
    rhs_row = odt.as_array2d(rhs.reshape((1, m)), wp.float64)
    x_row = odt.as_array2d(x.reshape((1, m)), wp.float64)
    if escalated:
        iterations, _, _ = solve_spd_columns(
            system,
            rhs_row,
            x_row,
            tol=_MARCH_TOLERANCE,
            maxiter=CG_MAXITER_FACTOR * m,
            check_every=CG_CHECK_EVERY_FALLBACK,
            preconditioner="multigrid",
        )
        return int(iterations), True
    adaptive = _AdaptiveCg(
        system,
        rhs_row,
        x_row,
        tol=_MARCH_TOLERANCE,
        maxiter=CG_MAXITER_FACTOR * m,
        check_every=CG_CHECK_EVERY_FALLBACK,
        cached=True,
    )
    iterations, _, _ = adaptive()
    # Host scalars: the cadence is a positive one.
    assert not isinstance(iterations, wp.array)
    return iterations, adaptive.escalated


class _StampedFlag:
    """
    A device word a check raises above a base to flag its finding, reused without a clear.

    A check (``kernels/linalg.backward_error_exceeds``' verdicts, ``kernels/linalg.
    masks_differ``) raises the word to ``base`` plus its code, and the next one runs from a
    ``base`` above anything the last could have written, so the word is reused with no clear (a
    memset) per check. Zeroed again only when ``base`` nears the ``int32`` range.
    """

    __slots__ = ("base", "word")

    # Above every verdict code, so one verification's values all sit below the next one's base.
    _STRIDE = 4
    _LIMIT = 1 << 30

    def __init__(self, device: wp.DeviceLike, word: wp.array[wp.int32] | None = None) -> None:
        # ``word``, when given, is a zeroed word the owner already holds.
        self.word = _launch.zeros(1, dtype=wp.int32, device=device) if word is None else word
        self.base = 0

    @classmethod
    def reused(cls, flag: _StampedFlag | None, device: wp.DeviceLike) -> _StampedFlag:
        """Return ``flag`` advanced to a fresh base, or a new flag on ``device`` when it is none."""
        if flag is None:
            return cls(device)
        flag.base += cls._STRIDE
        if flag.base >= cls._LIMIT:
            _launch.zero_(flag.word)
            flag.base = 0
        return flag

    def verdict(self) -> int:
        """Read the check's finding back: ``0`` (nothing flagged) or its code past the base."""
        value = int(read_scalar(self.word, 0))
        return value - self.base if value > self.base else 0


def _direct_result(
    factorization: OperatorFactorization, tol: float, check_every: int, device: wp.DeviceLike
) -> tuple[Any, Any, Any]:
    """
    Return a factorized solve's report on ``solve_spd``'s terms: no iterations, at ``tol``.

    The device form's arrays are built once per tolerance and held by ``factorization``: every
    factored solve at one tolerance reports the same constant values.
    """
    if check_every > 0:
        return (0, tol, tol)
    report = factorization._reports.get(tol)  # pyright: ignore[reportPrivateUsage]
    if report is None:
        report = (
            _launch.zeros(1, dtype=wp.int32, device=device),
            _launch.full(1, tol * tol, dtype=wp.float64, device=device),
            _launch.full(1, tol * tol, dtype=wp.float64, device=device),
        )
        factorization._reports[tol] = report  # pyright: ignore[reportPrivateUsage]
    return report


def _columns_view(vector: wp.array[wp.float64], n_columns: int) -> odt.ArrayNd:
    """Return a flat ``float64`` vector as ``n_columns`` columns, or itself for one."""
    if n_columns == 1:
        return vector
    return vector.reshape((n_columns, vector.size // n_columns))


def _expanded_coordinates(
    coordinates: wp.array[wp.vec3] | None, rows_per_point: int
) -> wp.array[wp.vec3] | None:
    """Return one position per scalar row: each block row's, ``rows_per_point`` (1 or 2) times."""
    if coordinates is None or rows_per_point == 1:
        return coordinates
    expanded = _launch.empty(2 * coordinates.size, dtype=wp.vec3, device=coordinates.device)
    _launch.launch(
        kernel_linalg.stacked_positions,
        dim=coordinates.size,
        inputs=[coordinates, wp.int32(0)],
        outputs=[expanded],
        device=coordinates.device,
    )
    return expanded


@overload
def _cg_columns(
    matrix: odt.BsrMatrix[wp.float64],
    rhs: odt.Array2dFloat,
    solution: odt.Array2dFloat,
    *,
    tol: float,
    maxiter: int | None,
    check_every: int,
    preconditioner: str | SquaredLaplacianPreconditioner,
    run: Literal[True],
    caller: str,
) -> tuple[int, float, float]: ...
@overload
def _cg_columns(
    matrix: odt.BsrMatrix[wp.float64],
    rhs: odt.Array2dFloat,
    solution: odt.Array2dFloat,
    *,
    tol: float,
    maxiter: int | None,
    check_every: int,
    preconditioner: str | SquaredLaplacianPreconditioner,
    run: Literal[False],
    caller: str,
) -> _BatchedCg | _AdaptiveCg: ...
def _cg_columns(
    matrix: odt.BsrMatrix[wp.float64],
    rhs: odt.Array2dFloat,
    solution: odt.Array2dFloat,
    *,
    tol: float,
    maxiter: int | None,
    check_every: int,
    preconditioner: str | SquaredLaplacianPreconditioner,
    run: bool,
    caller: str,
) -> tuple[int, float, float] | _BatchedCg | _AdaptiveCg:
    """
    Batched conjugate gradient over the columns of ``rhs`` -- the shared body of the two solvers.

    [`solve_spd_columns`][ordito.linalg.solve_spd_columns] and
    [`spd_column_solver`][ordito.linalg.spd_column_solver] build the same replicated operator and
    the same replicated Jacobi preconditioner and differ only in ``run``: the first drives the
    solve, the second hands back the un-run state for a caller to drive repeatedly.
    """
    n_columns, n = int(rhs.shape[0]), int(rhs.shape[1])
    iteration_cap = maxiter if maxiter is not None else CG_MAXITER_FACTOR * n
    # Only the Jacobi state stores a narrower operator. Checked before any solve rather than where a
    # state is built: ``"adaptive"`` and ``"auto"`` build theirs only once a Jacobi probe has
    # failed, after the probe has written ``solution``, and ``"auto"``'s operator test reads
    # ``float64`` values alone.
    dtype = matrix.values.dtype
    if dtype != wp.float64 and not (isinstance(preconditioner, str) and preconditioner == "diag"):
        named = preconditioner if isinstance(preconditioner, str) else type(preconditioner).__name__
        raise ValueError(
            f'{caller}: a {dtype.__name__} operator takes only preconditioner="diag", got '
            f"{named!r}; pass a float64 operator for another preconditioner."
        )
    if preconditioner == "auto":
        if not run:
            raise ValueError(
                f'{caller} cannot take preconditioner="auto": it decides on the *first* solve, '
                'and a hoisted state is built to be driven many times. Pass "diag" or '
                '"multigrid".'
            )
        return _cg_columns_auto(
            matrix,
            rhs,
            solution,
            tol=tol,
            cap=iteration_cap,
            check_every=check_every,
            caller=caller,
        )
    # Validated rather than left to fall through. Every branch below tests for one name and treats
    # anything else as ``"diag"``, so without this an unrecognised string -- ``"jacobi"``,
    # ``"amg"``, a capitalised ``"Multigrid"`` -- runs a Jacobi solve silently, bit-identically to
    # ``"diag"`` and with nothing but the clock to tell the caller.
    if not isinstance(preconditioner, SquaredLaplacianPreconditioner):
        _require_preconditioner_name(preconditioner, caller)
    if preconditioner == "adaptive":
        state = _AdaptiveCg(
            matrix,
            rhs,
            solution,
            tol=tol,
            maxiter=iteration_cap,
            check_every=_supported_check_every(check_every),
            cached=run,
        )
        return cast("tuple[int, float, float]", state()) if run else state
    # Every column count goes to ``_BatchedCg``, one column included. Warp's own ``cg`` reaches its
    # fast unbatched reduction for a single column, but at ``check_every=0`` it records,
    # instantiates and launches a fresh conditional graph on every call, which on the small and
    # medium systems here costs more than the iterations do; ``_BatchedCg`` records once per state,
    # and the solve (``run=True``) goes through a state kept per operator, so a later solve against
    # the same operator replays it (``_cached_solver``).
    #
    # A block-CG variant that shares one Krylov subspace across exactly two columns
    # (O'Leary 1980) was built for this branch, shipped, and removed again. It does reduce the
    # iteration count on a *uniform* mesh, but its iteration costs two more launches than this
    # one's, so the wall clock is a wash there, and on every other system reached in this
    # package it is neutral or a loss -- worst on a *graded* mesh, where the count goes the
    # other way by a factor of two. Do not reintroduce it without deflation and a measurement on
    # a graded mesh.
    supported = _supported_check_every(check_every)
    if run and _one_block_eligible(matrix, n, preconditioner):
        return _cg_one_block(
            matrix,
            rhs.flatten(),
            solution.flatten(),
            n_columns,
            tol=tol,
            maxiter=iteration_cap,
            check_every=supported,
            preconditioner=preconditioner,
        )
    if not run:
        return _BatchedCg(
            matrix,
            rhs,
            solution,
            tol=tol,
            maxiter=iteration_cap,
            check_every=supported,
            preconditioner=preconditioner,
            rounds_per_test=_CG_WARM_ROUNDS_PER_TEST,
        )
    state = _cached_solver(
        matrix,
        n_columns,
        tol=tol,
        maxiter=iteration_cap,
        check_every=supported,
        preconditioner=preconditioner,
        pooled=True,
    )
    return cast("tuple[int, float, float]", state.solve(rhs.flatten(), solution.flatten()))


def _require_preconditioner_name(preconditioner: str, caller: str) -> None:
    """
    Raise unless ``preconditioner`` names one the column solvers build.

    Validated rather than left to fall through: every branch of ``_cg_columns`` tests for one name
    and treats anything else as ``"diag"``, so an unrecognised string -- ``"jacobi"``, ``"amg"``, a
    capitalised ``"Multigrid"`` -- would otherwise run a Jacobi solve silently, bit-identically to
    ``"diag"`` and with nothing but the clock to tell the caller.
    """
    if preconditioner not in ("diag", "chebyshev", "adaptive", "multigrid", "auto"):
        raise ValueError(
            f'{caller}: unknown preconditioner {preconditioner!r}, expected "diag", "chebyshev", '
            '"adaptive", "multigrid" or "auto".'
        )


def _one_block_eligible(
    matrix: odt.SparseMatrix, n: int, preconditioner: str | SquaredLaplacianPreconditioner
) -> TypeGuard[odt.BsrMatrix[wp.float64]]:
    """Whether a solve can run as ``_cg_one_block``: small, compact ``float64``, a fitting one."""
    fitting = (
        isinstance(preconditioner, SquaredLaplacianPreconditioner)
        and preconditioner._is_polynomial()  # pyright: ignore[reportPrivateUsage]
    ) or preconditioner == "diag"
    cap = CG_ONE_BLOCK_MAX_ROWS if matrix.device.is_cuda else CG_ONE_BLOCK_MAX_ROWS_CPU
    return (
        fitting
        and 0 < n <= cap
        and odt.has_blocks(matrix, wp.float64)
        and matrix.row_counts is None
    )


def _cg_one_block(
    matrix: odt.BsrMatrix[wp.float64],
    rhs: odt.ArrayNdFloat,
    solution: odt.ArrayNdFloat,
    n_columns: int,
    *,
    tol: float,
    maxiter: int,
    check_every: int,
    preconditioner: str | SquaredLaplacianPreconditioner,
) -> tuple[Any, Any, Any]:
    """
    Solve a small system in one launch, one block per column (``kernel_cg.cg_one_block``).

    ``rhs`` and ``solution`` are the flat ``n_columns * n`` views of the caller's contiguous
    buffers, and ``solution`` is the initial guess, overwritten. Returns ``_BatchedCg``'s three
    values on the same terms: device arrays -- the round count and each column's squared residual
    and threshold -- under a zero ``check_every`` on a CUDA device, host scalars otherwise.
    """
    device = matrix.device
    n = int(matrix.nrow)
    total = n_columns * n
    polynomial = isinstance(preconditioner, SquaredLaplacianPreconditioner)
    factor = factor_t = None
    factor_values = factor_t_values = steps = narrow = None
    if isinstance(preconditioner, SquaredLaplacianPreconditioner):
        factor, factor_t = preconditioner._factor, preconditioner._factor_t  # pyright: ignore[reportPrivateUsage]
        factor_values, factor_t_values = preconditioner.narrowed()
        steps = preconditioner._steps  # pyright: ignore[reportPrivateUsage]
        narrow = _one_block_scratch(kernel_cg.ONE_BLOCK_NARROW_SLOTS * total, wp.float32, device)
    # One buffer for the working vectors and the three per-column results -- residual, threshold
    # and round count -- which the kernel writes before anything reads them. The integer count is
    # only needed as a device array, so a host caller allocates none and reads one buffer.
    scratch = _one_block_scratch(
        kernel_cg.ONE_BLOCK_SLOTS * total + 3 * n_columns, wp.float64, device
    )
    results = odt.as_dense(scratch[kernel_cg.ONE_BLOCK_SLOTS * total :])
    residual = odt.as_dense(results[:n_columns])
    threshold = odt.as_dense(results[n_columns : 2 * n_columns])
    steps_out = odt.as_dense(results[2 * n_columns :])
    device_result = check_every == 0 and device.is_cuda
    iterations = _launch.zeros(1, dtype=wp.int32, device=device) if device_result else None
    _launch.launch_tiled(
        kernel_cg.cg_one_block,
        dim=[n_columns],
        inputs=[
            wp.int32(n),
            wp.int32(n_columns),
            wp.int32(maxiter),
            wp.float64(tol * tol),
            matrix.offsets,
            matrix.columns,
            matrix.values,
            wp.int32(1 if polynomial else 0),
            None if factor is None else factor.offsets,
            None if factor is None else factor.columns,
            factor_values,
            None if factor_t is None else factor_t.offsets,
            None if factor_t is None else factor_t.columns,
            factor_t_values,
            steps,
            rhs,
            scratch,
            narrow,
            wp.int32(1 if device_result else 0),
        ],
        outputs=[solution, iterations, residual, threshold, steps_out],
        block_dim=_CG_ONE_BLOCK_WIDE if n >= CG_ONE_BLOCK_WIDE_FROM else _CG_ONE_BLOCK_NARROW,
        device=device,
    )
    if device_result:
        return iterations, residual, threshold
    # One offset copy into a kept host scratch, not ``.numpy()``'s fresh staging array.
    results_np = np.asarray(read_values(results, 0, 3 * n_columns))
    residual_norm, threshold_norm = _worst_column(
        results_np[:n_columns], results_np[n_columns : 2 * n_columns]
    )
    return int(results_np[2 * n_columns :].max()), residual_norm, threshold_norm


def _one_block_scratch(size: int, dtype: Any, device: wp.Device) -> wp.array[Any]:
    """
    Return ``_cg_one_block``'s scratch of ``size`` entries: on the CPU device, a pooled buffer.

    Every entry is written before it is read, so a buffer carries nothing between solves, and a
    CPU launch has finished, its results read, before the next solve can take the buffer. The
    pool stands in for the ``_BatchedCg`` states a CPU solve of any size held before it ran as
    one launch, so a solve against a fresh operator of a seen size allocates nothing either.
    """
    if not device.is_cpu:
        return _launch.empty(size, dtype=dtype, device=device)
    key = (size, dtype)
    buffer = _ONE_BLOCK_POOL.pop(key, None)
    if buffer is None:
        buffer = _launch.empty(size, dtype=dtype, device=device)
        while len(_ONE_BLOCK_POOL) >= _ONE_BLOCK_POOL_ENTRIES:
            _ONE_BLOCK_POOL.pop(next(iter(_ONE_BLOCK_POOL)))
    # Re-inserted last, so the eviction above drops the least recently used.
    _ONE_BLOCK_POOL[key] = buffer
    return buffer


# ``_one_block_scratch``'s CPU buffers, keyed by size and dtype, least recently used first.
_ONE_BLOCK_POOL: dict[tuple[int, Any], wp.array[Any]] = {}
_ONE_BLOCK_POOL_ENTRIES = 8


def _cg_columns_auto(
    matrix: odt.BsrMatrix[wp.float64],
    rhs: odt.Array2dFloat,
    solution: odt.Array2dFloat,
    *,
    tol: float,
    cap: int,
    check_every: int,
    caller: str,
) -> tuple[int, float, float]:
    """
    Run Jacobi under ``CG_PROBE_ITERATIONS``, then escalate if it has not converged.

    A system that finishes inside the probe pays nothing at all for the option -- the probe *is* the
    solve. One that does not is the ill-conditioned kind
    [`multigrid_preconditioner`][ordito.linalg.multigrid_preconditioner] is for.

    The escalated solve does warm-start from the iterate the probe left in ``solution``, but **do
    not read that as the probe being cheap**: its cost is very nearly additive on top of the
    V-cycle's, because Jacobi leaves a residual whose low-frequency part is exactly what the
    V-cycle then has to work down, so the probe's iterates carry over close to nothing.

    See [`CG_PROBE_ITERATIONS`][ordito.linalg.CG_PROBE_ITERATIONS] for why this is a cap rather
    than a predictor, and [`CG_MULTIGRID_DOMINANCE`][ordito.linalg.CG_MULTIGRID_DOMINANCE] for the
    gate that runs first and decides, on the operator alone, whether to skip the probe entirely.
    """
    if _wants_multigrid(matrix):
        return _cg_columns(
            matrix,
            rhs,
            solution,
            tol=tol,
            maxiter=cap,
            check_every=check_every,
            preconditioner="multigrid",
            run=True,
            caller=caller,
        )
    if cap <= CG_PROBE_ITERATIONS:
        return _cg_columns(
            matrix,
            rhs,
            solution,
            tol=tol,
            maxiter=cap,
            check_every=check_every,
            preconditioner="diag",
            run=True,
            caller=caller,
        )
    probe = _cg_columns(
        matrix,
        rhs,
        solution,
        tol=tol,
        maxiter=CG_PROBE_ITERATIONS,
        check_every=check_every,
        preconditioner="diag",
        run=True,
        caller=caller,
    )
    residual, tolerance = _cg_residual_and_tolerance(probe)
    if residual <= tolerance:
        return probe
    # ``cap`` is the caller's total iteration budget, and the probe above already spent
    # ``CG_PROBE_ITERATIONS`` of it (this branch is only reached once ``cap > CG_PROBE_ITERATIONS``,
    # by the early return above) -- so the escalated call, which is a fresh ``wpl.cg`` call with its
    # own iteration counter, gets what remains rather than the full ``cap`` again.
    return _cg_columns(
        matrix,
        rhs,
        solution,
        tol=tol,
        maxiter=cap - CG_PROBE_ITERATIONS,
        check_every=check_every,
        preconditioner="multigrid",
        run=True,
        caller=caller,
    )


def _wants_multigrid(matrix: odt.BsrMatrix[wp.float64]) -> bool:
    """
    Whether ``preconditioner="auto"`` should skip its probe and build a hierarchy outright.

    The gate is a size floor crossed with the operator's off-diagonal dominance -- see
    [`CG_MULTIGRID_DOMINANCE`][ordito.linalg.CG_MULTIGRID_DOMINANCE]. Declining is always safe: the
    caller then runs the Jacobi probe it would have run anyway.
    """
    n_rows = int(matrix.nrow)
    if n_rows < CG_MULTIGRID_MIN_UNKNOWNS:
        return False
    dominance = _offdiagonal_dominance(matrix)
    if dominance > CG_MULTIGRID_DOMINANCE:
        return True
    return n_rows >= CG_MULTIGRID_LARGE_UNKNOWNS and dominance > CG_MULTIGRID_SIZE_FLOOR


def _offdiagonal_dominance(matrix: odt.BsrMatrix[wp.float64]) -> float:
    """
    ``max_i sum_{j != i} |A_ij| / A_ii`` over the rows of a scalar-block CSR operator.

    One launch that walks the rows and folds their maximum (``kernels/linalg``'s
    ``jacobi_dominance_bound``), so the whole thing is cheap relative to the solve it is deciding
    about, essentially independent of the operator's size. The only host readback is the reduced
    scalar. The diagonal is taken in magnitude, so either sign convention reads the same, and a row
    with a zero diagonal contributes 0 rather than an infinity -- see the kernel.
    """
    return float(read_scalar(_dominance_bound(matrix), 0))


def _cg_residual_and_tolerance(result: tuple[Any, ...]) -> tuple[float, float]:
    """
    Unwrap a conjugate-gradient result's worst-column residual norm and tolerance as host floats.

    ``check_every=0`` returns *device* arrays holding the **squared** residual norm and squared
    absolute tolerance, one entry per column, and a positive cadence returns their square
    roots as host scalars already reduced to the worst column (``_worst_column``) -- so the
    unwrapping differs and the quantity does not. One readback in the device case when the two
    arrays are adjacent views of one buffer -- both of this module's solvers lay them out so, in
    either order, so the span covering both is one contiguous array -- and two otherwise.
    """
    _iterations, residual, tolerance = result
    if not isinstance(residual, wp.array):
        return float(residual), float(tolerance)
    n = int(residual.shape[0])
    residual_ptr = residual.ptr or 0
    tolerance_ptr = tolerance.ptr or 0
    itemsize = 8
    if (
        residual.dtype == wp.float64
        and tolerance.dtype == wp.float64
        and int(tolerance.shape[0]) == n
        and residual.device == tolerance.device
        and residual.is_contiguous
        and tolerance.is_contiguous
        and abs(tolerance_ptr - residual_ptr) == n * itemsize
    ):
        low = min(residual_ptr, tolerance_ptr)
        # Read back: the stopping test and the warning are host decisions.
        both = read_array(
            wp.array(ptr=low, shape=(2 * n,), dtype=wp.float64, device=residual.device)
        )
        if residual_ptr == low:
            return _worst_column(both[:n], both[n:])
        return _worst_column(both[n:], both[:n])
    # Read back: as above, in two copies.
    return _worst_column(read_array(residual), read_array(tolerance))


class _AdaptiveCg:
    """
    ``preconditioner="adaptive"``: Jacobi under a probe, escalating to a polynomial or a V-cycle.

    Runs Jacobi rounds for as long as finishing under them is predicted to cost less than the
    escalation ([`CG_ESCALATION_ROUNDS`][ordito.linalg.CG_ESCALATION_ROUNDS]); a solve that
    converges there never pays for one, and one that does not
    continues from the iterate the probe left, with the rest of the budget, under
    ``"chebyshev"`` -- or ``"multigrid"`` from
    [`CG_ADAPTIVE_MULTIGRID_FROM`][ordito.linalg.CG_ADAPTIVE_MULTIGRID_FROM] rows. Callable like
    ``_BatchedCg``, returning the last solve's three values; as host scalars
    an escalated count includes the probe's rounds, so it is comparable with the caller's cap and
    a non-convergence warning can fire. Device arrays are returned as the escalated solve left
    them.

    With ``cached`` the two states are ``_cached_solver``'s, kept per operator; without, they are
    bound to the caller's ``rhs`` / ``solution`` for a hoisted state to drive repeatedly.
    ``replacement_rounds`` leaves out the escalation, for a caller that answers a failed probe
    itself at the cost of about that many rounds.
    """

    def __init__(
        self,
        matrix: odt.BsrMatrix[wp.float64],
        rhs: odt.Array2dFloat,
        solution: odt.Array2dFloat,
        *,
        tol: float,
        maxiter: int,
        check_every: int,
        cached: bool,
        replacement_rounds: int | None = None,
    ) -> None:
        self._matrix = matrix
        self._rhs = rhs
        self._solution = solution
        self._tol = tol
        self._maxiter = maxiter
        self._check_every = check_every
        self._cached = cached
        self._escalate = replacement_rounds is None
        rounds = replacement_rounds
        if rounds is None:
            rounds = _rounds_worth(CG_ESCALATION_ROUNDS, int(matrix.nrow))
        self._probe_cap = min(maxiter, 2 * rounds)
        # A cap inside the probe leaves nothing to escalate to: its rounds are all the solve has.
        self._final = self._escalate and maxiter <= self._probe_cap
        # The probe's look (``kernels/algorithms/conjugate_gradient.cg_look_factor``). A zero
        # tolerance is never on the way. The round after the rounds looked at is the one that
        # measures what they left.
        look = None
        if not self._final:
            digits = -2.0 * math.log(tol) if tol > 0.0 else 0.0
            early = not self._escalate and matrix.device.is_cpu
            first = _FACTOR_LOOK_FROM_CPU if early else CG_PROBE_LOOK_FROM
            look = (float(first + 1), float(rounds), digits)
        self._probe = self._state("diag", self._probe_cap, look=look)
        # Built on the first escalation: a solve that never escalates never pays the polynomial's
        # setup (its bound's launches and buffers).
        self._escalation: _BatchedCg | None = None
        # The last call's verdict on the probe, when a ``verify`` decided it and the probe's
        # result is what that call returned; ``None`` otherwise.
        self.verdict: int | None = None
        # Whether the last call went on under the escalation.
        self.escalated = False

    def _state(
        self,
        preconditioner: str,
        maxiter: int,
        vectors_from: _BatchedCg | None = None,
        look: tuple[float, float, float] | None = None,
    ) -> _BatchedCg:
        if self._cached:
            return _cached_solver(
                self._matrix,
                int(self._solution.shape[0]),
                tol=self._tol,
                maxiter=maxiter,
                check_every=self._check_every,
                preconditioner=preconditioner,
                vectors_from=vectors_from,
                look=look,
            )
        return _BatchedCg(
            self._matrix,
            self._rhs,
            self._solution,
            tol=self._tol,
            maxiter=maxiter,
            check_every=self._check_every,
            preconditioner=preconditioner,
            vectors_from=vectors_from,
            look=look,
        )

    def _run(self, state: _BatchedCg):
        if not self._cached:
            return state()
        return state.solve(self._rhs.flatten(), self._solution.flatten())

    def __call__(self, verify: Callable[[tuple[Any, Any, Any]], int] | None = None):
        """
        Run the probe, and the escalation if the probe did not converge.

        ``verify``, when given, judges the probe's result in place of reading its residual back
        (``_verdict``'s codes); the escalation runs on ``BACKWARD_ERROR_UNCONVERGED``, and any
        other verdict is kept in ``verdict`` with the probe's result returned.
        """
        self.verdict = None
        self.escalated = False
        result = self._run(self._probe)
        if self._final:
            return result
        if verify is not None:
            self.verdict = verify(result)
            unconverged = self.verdict == int(kernel_linalg.BACKWARD_ERROR_UNCONVERGED)
            if not unconverged or not self._escalate:
                return result
            self.verdict = None
        else:
            # One readback: the probe's residual against its tolerance. It is the price of
            # deciding, and a solve short enough to finish inside the probe pays nothing else.
            residual, tolerance = _cg_residual_and_tolerance(result)
            if residual <= tolerance or not self._escalate:
                return result
        self.escalated = True
        if self._escalation is None:
            # The escalation never runs while the probe does: it borrows the probe's vectors.
            escalation = (
                "multigrid" if int(self._matrix.nrow) >= CG_ADAPTIVE_MULTIGRID_FROM else "chebyshev"
            )
            self._escalation = self._state(
                escalation, self._maxiter - self._probe_cap, vectors_from=self._probe
            )
            if escalation == "multigrid" and not self._escalation.cycled:
                # No usable hierarchy (``_multigrid_hierarchy`` returned ``None``: a free set
                # pinned along much of its length, whose levels densify): the state would run
                # Jacobi, which the probe has just failed with, so the polynomial takes over.
                self._escalation = self._state(
                    "chebyshev", self._maxiter - self._probe_cap, vectors_from=self._probe
                )
        probed = result[0]
        iterations, residual, tolerance = self._run(self._escalation)
        if isinstance(iterations, wp.array) or isinstance(probed, wp.array):
            return iterations, residual, tolerance
        return iterations + probed, residual, tolerance


def _rounds_worth(worth: tuple[int, int, int], rows: int) -> int:
    """
    Return the Jacobi rounds a method costs about as much as, for a system of ``rows`` rows.

    ``worth`` is ``(rounds, level_rows, most)``: ``rounds`` up to ``level_rows`` rows, growing with
    the square root of the rows from there, to ``most``.
    """
    rounds, level_rows, most = worth
    return int(min(rounds * math.sqrt(max(1.0, rows / level_rows)), most))


class _BatchedCg:
    """

    Preconditioned conjugate gradient over the columns of one operator.

    The same iterates as ``warp.optim.linear.cg`` in exact arithmetic and the same stopping rule --
    every column runs until *its own* residual is under ``max(atol, tol * ||b_c||)`` -- so it is a
    drop-in for it, down to the ``(iterations, residual, tolerance)`` return contract. Callable
    like ``warp.optim.linear``'s solver state: the buffers are allocated once and every call
    re-reads ``rhs`` and warm-starts from whatever ``solution`` currently holds.


    Notes
    -----
    It is here because of what the batching costs inside Warp's solver rather than because of the
    arithmetic. ``replicated_operator`` attaches ``batch_offsets`` to get the per-column stopping
    rule, and that is precisely the input for which Warp's ``TiledDot`` selects a per-column
    reduction path whose cost grows with the vector length, where the reduction it uses for an
    unbatched vector stays flat -- and a CG iteration runs two of these dot products. Reducing per
    column with a real two-stage tree keeps the batching and drops that cost back down.

    A round is two launches, not six. It is the Chronopoulos-Gear form (1989), which recovers
    ``alpha`` from ``r.u`` and ``w.u`` with ``w = A u`` and carries ``s = A p`` by recurrence, so
    the mat-vec and all three of the round's dots are one launch and the update another -- where
    standard CG needs ``p.Ap`` before it can update ``r``, and ``r.z`` after, two reductions with a
    dependency between them. The Jacobi apply is an elementwise multiply of the ``r`` the update
    has just written, so it rides in that launch too. And the reductions' second stage needs no
    launch of its own: every block of the consumer folds its column's partials itself, through one
    fixed tree, so every block agrees (``CG_FOLD_MAX_BLOCKS`` bounds the column length where that
    pays). The conditional-graph test is a cost of the same size, shared by several rounds
    (``CG_ROUNDS_PER_TEST``).

    **What was tried and is not here.** Solving the columns as separate unbatched ``cg`` calls also
    reaches the tree reduction, but it pays a second copy of every other kernel in the iteration and
    loses. Dropping ``batch_offsets`` to get the tree from a single call is not a tuning change at
    all -- ``alpha`` and ``beta`` would then be global rather than per column, which is CG on the
    block system and a different iteration. And **sharing the Krylov subspace across columns was
    tried and removed**: this class batches the *launches* but runs each column's iteration
    mathematically independently, so the counts are unchanged versus separate solves, where a
    classical block conjugate gradient (O'Leary 1980) over two columns reduces them on a uniform
    mesh at two more launches per iteration -- a wash there, and worse on a *graded* mesh, where the
    two search directions go nearly parallel and the count goes the other way.
    """

    def __init__(
        self,
        matrix: odt.CsrMatrix,
        rhs: odt.Array2dFloat | None,
        solution: odt.Array2dFloat,
        *,
        tol: float,
        maxiter: int,
        check_every: int,
        preconditioner: str | SquaredLaplacianPreconditioner = "diag",
        settle: tuple[int, float, int] | None = None,
        narrow_values: bool = False,
        own_storage: bool = False,
        row_path: tuple[bool, int] | None = None,
        vectors_from: _BatchedCg | None = None,
        look: tuple[float, float, float] | None = None,
        rounds_per_test: int | None = None,
    ) -> None:
        device = matrix.device
        self._device = device
        if rounds_per_test is None:
            rounds_per_test = CG_ROUNDS_PER_TEST if look is None else _CG_PROBE_ROUNDS_PER_TEST
        self._rounds_per_test = rounds_per_test
        # A pooled state (``_cached_solver``) holds a copy of its operator's storage rather than the
        # caller's, so ``refresh`` can write the next operator of the same shape into the same
        # arrays the recorded graph reads.
        if own_storage:
            matrix = _owned_copy(matrix)
            if isinstance(preconditioner, SquaredLaplacianPreconditioner):
                preconditioner = preconditioner._owned_copy()  # pyright: ignore[reportPrivateUsage]
        self._owns_storage = own_storage
        self._matrix = matrix
        self._n_columns, self._n = int(solution.shape[0]), int(solution.shape[1])
        self._tol = float(tol)
        self._maxiter = int(maxiter)
        # A round at which the loop also stops if a column's squared residual is still over a
        # multiple of its squared tolerance; round 0 never comes (``give_up_past``).
        self._look_round = 0
        self._look: wp.array[wp.vec3d] | None = None
        if look is not None:
            self.give_up_past(int(look[0]), look[1], look[2])
        self._check_every = int(check_every)

        # Every vector the iteration reduces is one this class owns, so the column pitch is ours to
        # choose: pad it to a whole number of tiles and zero the gap, and the dot has no ragged
        # block at all. See ``cg_norm_partials`` for what the ragged block cost when it existed.
        # ``span`` entries a block, ``blocks`` blocks a column, and whether the update folds the
        # dots' second stage itself rather than ``cg_coefficients`` doing it once: two launches a
        # round under Jacobi instead of three. See ``CG_FOLD_MAX_BLOCKS`` and ``cg_layout``.
        self._span, self._blocks, self._fold = kernel_cg.cg_layout(
            self._n, CG_FOLD_MAX_BLOCKS, max(kernel_cg.CG_CSR_TARGET_BLOCKS // self._n_columns, 1)
        )
        # Whether a round forms ``A u`` with ``bsr_mv`` (see ``CG_HEAVY_ROW_ENTRIES``), decided on
        # the true entry count -- ``nnz`` is a capacity -- and only for a column too long to fold:
        # below that a round is bound by its launches, and one ``bsr_mv`` a column plus a dots
        # launch lose to the one fused launch (measured 0.91-0.94x on ``smooth_region``'s
        # three-column, twenty-entry-a-row systems). One four-byte read per state, unless the caller
        # has made it already (``row_path``).
        self._heavy, self._mv_tile = (
            _row_path(matrix, self._n, self._fold) if row_path is None else row_path
        )
        self._stride = self._blocks * self._span
        self._dofs = self._n_columns * self._stride
        # The values the fused mat-vec reads: the operator's own, or -- ``narrow_values``, taken by
        # the heat diffusions (``solve_spd_settled``) -- a ``float32`` copy of a ``float64``
        # operator's, widened as each is read (``kernels/linalg.csr_row_dot``). Past a few tens of
        # thousands of rows a round is bound by its bytes, and the values are the largest stream;
        # the operator it then solves differs by one rounding per entry, which moved the heat
        # method's distance by 2e-8 of its range and its transported directions by 1e-4 degrees.
        # A copy, so values rewritten in place after construction are not seen: the settle solves
        # never rewrite theirs. The ``bsr_mv`` path of a heavy-row column and every
        # preconditioner read the operator as stored.
        self._round_values = matrix.values
        if narrow_values and matrix.values.dtype == wp.float64 and not self._heavy:
            self._round_values = _launch.empty(matrix.values.shape, dtype=wp.float32, device=device)
            od.array.copyto(self._round_values, matrix.values)

        self._rhs = rhs
        self._solution = solution
        self._solution_flat = solution.flatten()
        # ``wp.zeros`` rather than ``wp.empty``: the pad between each column's ``n`` entries and
        # ``stride`` must read as zero, and it stays zero because every kernel writing there writes
        # a multiple of it.
        # The vectors are stored at the operator's precision and every reduction and scalar is
        # ``float64`` whatever it is (``kernels/algorithms/conjugate_gradient.cg_update``).
        dtype = matrix.values.dtype
        if dtype != wp.float64 and preconditioner != "diag":
            raise ValueError(
                f"only the Jacobi preconditioner solves a {dtype.__name__} system; got "
                f"{preconditioner!r}"
            )
        self._dtype = dtype
        # ``r``, ``u = M^-1 r``, ``w = A u``, the search direction ``p`` and ``s = A p``, in one
        # allocation: a view is a third of a ``wp.zeros``.
        dofs = self._dofs
        # The ``float64`` partials and scalar head below share one zeroed allocation, the vectors'
        # own when they are ``float64`` too; the partials' slots are rounded up to an even count.
        n_partials = 3 * self._n_columns * self._blocks
        partial_slots = n_partials + n_partials % 2
        n_head = _INT_WORDS + 10 * self._n_columns
        # ``vectors_from``, a state of the same shape and precision that never runs while this one
        # does (``_AdaptiveCg``'s probe), lends its five: a solve writes them from its initial
        # launch on, and both keep their pads at zero.
        shared = vectors_from is not None and vectors_from.vector_layout() == (dofs, dtype)
        if shared:
            assert vectors_from is not None
            self._r, self._u, self._w, self._p, self._s = vectors_from.vectors()
            scalar_start = 0
            scalar_storage = _launch.zeros(partial_slots + n_head, dtype=wp.float64, device=device)
        else:
            if dtype == wp.float64:
                vectors = _launch.zeros(
                    5 * dofs + partial_slots + n_head, dtype=wp.float64, device=device
                )
                scalar_start = 5 * dofs
                scalar_storage = vectors
            else:
                vectors = _launch.zeros(5 * dofs, dtype=dtype, device=device)
                scalar_start = 0
                scalar_storage = _launch.zeros(
                    partial_slots + n_head, dtype=wp.float64, device=device
                )
            self._r, self._u, self._w, self._p, self._s = (
                odt.as_dense(_launch.view(vectors, k * dofs, (k + 1) * dofs)) for k in range(5)
            )
        # First-stage partials of the three dots ``cg_matvec_dots`` reduces: ``r.u``, ``w.u``,
        # ``r.r`` (and of ``||b||^2`` in row 0 at the start of a solve). Every entry a fold reads,
        # ``[0, blocks)`` of each row, is written by the partials launch before it.
        self._partials = _launch.view(
            scalar_storage, scalar_start, scalar_start + n_partials
        ).reshape((3, self._n_columns, self._blocks))
        # Every per-column ``float64`` scalar in one ``(10, n_columns)`` allocation, rows viewed
        # once (re-taking a slice costs a few microseconds of ``wp.array.__getitem__`` each time):
        #
        # * row 0, each column's squared threshold (``cg_seed``);
        # * rows 1-2, ``(r.r, r.u)`` as of the last round, published by ``cg_update`` -- row 1 is
        #   the residual the solve returns, so rows 0-1 are the whole host result in one readback;
        # * rows 3-5, ``(alpha, beta, stepping)``, written by ``cg_coefficients`` on the unfolded
        #   path only;
        # * rows 6-9, the recurrence's scalars, double-buffered: ``cg_update`` reads the ``old``
        #   rows in every block and writes the ``new`` ones, and ``cg_matvec_dots`` carries them.
        #
        # The loop's integer state leads the same allocation, two ``float64`` words holding the
        # ``int32`` words (``_INT_WORDS``), so the loop condition, the count and rows 0-1 are one
        # contiguous span a host result reads in one readback (``host_result``).
        head_start = scalar_start + partial_slots
        head = _launch.view(scalar_storage, head_start, head_start + n_head)
        self._head = odt.as_dense(head[: _INT_WORDS + 2 * self._n_columns])
        # The head's host mirror on a CUDA state, allocated by the first host read and rewritten
        # by every later one (``_read_head``).
        self._head_host: wp.array[wp.float64] | None = None
        scalars = odt.as_dense(head[_INT_WORDS:]).reshape((10, self._n_columns))
        self._residual_tolerance = odt.as_array2d(odt.as_dense(scalars[0:2]), wp.float64)
        self._atol_sq = odt.as_dense(scalars[0])
        self._dots = odt.as_array2d(odt.as_dense(scalars[1:3]), wp.float64)
        self._dots_rz = odt.as_dense(scalars[1])
        self._coefficients = odt.as_array2d(odt.as_dense(scalars[3:6]), wp.float64)
        self._gamma_old, self._alpha_old, self._gamma_new, self._alpha_new = (
            odt.as_dense(scalars[row]) for row in range(6, 10)
        )
        # The round-loop state (``kernels/array.py``'s ``LOOP_ROUND`` / ``LOOP_CONDITION``, seeded
        # by ``cg_seed`` at the start of every solve) and, after it, the rounds that took a step --
        # the iteration count a solve reports -- so the host cadence's condition read carries it.
        self._ints = wp.array(ptr=head.ptr, dtype=wp.int32, shape=(2 * _INT_WORDS,), device=device)
        # A view by pointer holds no reference to its storage; this one keeps ``head`` alive for as
        # long as it -- or any slice of it handed to a caller -- is.
        self._ints._ref = head  # pyright: ignore[reportPrivateUsage]
        self._state = odt.as_dense(self._ints[: kernel_array.LOOP_STATE_SIZE])
        count = kernel_array.LOOP_STATE_SIZE
        self.iterations = odt.as_dense(self._ints[count : count + 1])
        # ``solve_spd_settled``'s backward-error flag, kept across its solves, in the zeroed word
        # the integer state leaves free at the head's end (no allocation of its own).
        self.flag = _StampedFlag(device, word=odt.as_dense(self._ints[count + 1 : count + 2]))
        # The heavy-row path's ``A u`` over every column off one walk of a row
        # (``kernel_mg.CYCLE_ROWS``' transfer mat-vec), where ``bsr_mv`` would walk the operator
        # once a column: CUDA, two or three columns, ``float64`` values, and rows short enough for
        # a lane each (Warp's block-per-row kernel keeps the longer ones).
        rows = kernel_mg.CYCLE_ROWS.get(self._n_columns) if self._n_columns > 1 else None
        self._rows_mv = (
            rows[2]
            if rows is not None
            and self._heavy
            and self._mv_tile < 0
            and self._device.is_cuda
            and matrix.values.dtype == wp.float64
            else None
        )
        # The live rows of ``u`` and ``w`` per column, for ``bsr_mv`` on the heavy-row path.
        self._uw_columns = [
            (
                odt.as_dense(self._u[c * self._stride : c * self._stride + self._n]),
                odt.as_dense(self._w[c * self._stride : c * self._stride + self._n]),
            )
            for c in range(self._n_columns if self._heavy and self._rows_mv is None else 0)
        ]

        # A multigrid V-cycle cannot be fused into a register the way the Jacobi apply is, so it
        # runs as its own launches over the same padded vectors and the x/r update drops its ``z``
        # write -- one extra launch per iteration, which is the whole cost of un-fusing. The
        # hierarchy is batched over the columns at *this* solver's pitch, so the cycle's elementwise
        # passes stay one launch each rather than one per column.
        self._cycle = None
        # A polynomial's rotating iterates are ``w`` -- dead from the update, its last reader, to
        # the next round's mat-vec -- and ``u``, the apply's destination (``_ChebyshevApply``).
        free = (self._w, self._u)
        if isinstance(preconditioner, SquaredLaplacianPreconditioner):
            self._cycle = preconditioner.bind(self._n_columns, self._stride, free)
        elif preconditioner == "chebyshev":
            # Only ``float64`` systems get a non-Jacobi one (``_batched_preconditioner_kind``).
            assert odt.has_blocks(matrix, wp.float64)
            self._cycle = _JacobiChebyshev(matrix).bind(self._n_columns, self._stride, free)
        elif preconditioner == "multigrid":
            assert odt.has_blocks(matrix, wp.float64)
            hierarchy = _multigrid_hierarchy(matrix, 0)
            if hierarchy is not None:
                self._cycle = _MultigridCycle(
                    *hierarchy, n_columns=self._n_columns, stride=self._stride
                )
        # The Jacobi inverse diagonal, which the update applies in its own register (see
        # ``cg_update``): into ``u`` under Jacobi, and into the Jacobi-Chebyshev polynomial's input
        # under that polynomial, which then reuses the diagonal it already holds. A V-cycle or the
        # squared-Laplacian polynomial owns its scaling, and none is built.
        self._inv_diag = None
        self._scaled = self._u
        if self._cycle is None:
            self._inv_diag = _launch.empty(self._n, dtype=dtype, device=device)
            # The bound's kernel with no bound (``out_bound`` ``None``), at the layout of the
            # free-free extraction's row kernels.
            rows = int(kernel_linalg.INTERIOR_ROWS_PER_BLOCK)
            _launch.launch_tiled(
                kernel_linalg.JACOBI_DOMINANCE_BOUND[dtype],
                dim=_interior_row_blocks(self._n),
                inputs=[matrix.offsets, matrix.columns, matrix.values, wp.int32(1), wp.int32(rows)],
                outputs=[self._inv_diag, None],
                block_dim=rows,
                device=device,
            )
        elif isinstance(self._cycle, _JacobiChebyshevApply):
            self._inv_diag = self._cycle.inverse_diagonal
            self._scaled = self._cycle.scaled
        # The caller's right-hand side at pitch ``n``, re-read by ``_initialize`` on every call. A
        # solver built without one (``_cached_solver``'s) is handed it by ``solve``.
        self._rhs_flat: odt.ArrayNdFloat | None = None if rhs is None else rhs.flatten()
        # The device-side loop's recorded graph: ``_seed`` -- which resets the loop condition --
        # then the loop. Every launch in both reads buffers this state owns and never rebinds, so
        # one recording serves every call: re-recording it per call would repay the capture of
        # every launch in the body, plus the graph instantiation, for an identical graph. Only
        # ``_initialize``, which reads the caller's operands, is issued per call.
        self._graph = None
        self._tail_graph = None
        # Rows long enough to stall a row-a-thread kernel (``kernels/array.CSR_LONG_ROW_ENTRIES``),
        # summed a block a row on CUDA (``_LongRows``); shared with a Jacobi-Chebyshev polynomial,
        # which steps this same matrix.
        self._long = _LongRows.build(
            self._matrix, self._n, self._n_columns, self._device, self._heavy
        )
        if isinstance(self._cycle, _JacobiChebyshevApply):
            # The polynomial's columns are the state's, so the listing's partials and tickets,
            # a slot a piece and column, cover both.
            assert self._cycle._n_columns == self._n_columns  # pyright: ignore[reportPrivateUsage]
            self._cycle.long_rows = self._long
        elif isinstance(self._cycle, _MultigridCycle):
            # The V-cycle's top level is this state's matrix: its fused passes skip the same long
            # rows and sum them by pieces.
            self._cycle.set_long_rows(self._long)
        self._list_cycle_long_rows()

        # The settle monitor ``solve_spd_settled`` runs (``check_rounds``, ``change_tolerance``,
        # ``settle_rounds``): every ``check_rounds`` rounds ``cg_settle_change`` compares the
        # iterate with the one ``check_rounds`` earlier and ``cg_settle_decide`` may clear the
        # loop condition -- two launches a check, inside the same recorded loop, so a solve that
        # stops on it never reads back. ``_settle`` is reset by one memset per solve; ``previous``
        # needs none, since the first check never stops (``SETTLE_PREVIOUS``).
        self._settle = settle
        if settle is not None:
            self._settle_previous = _launch.zeros(
                self._n_columns * self._n, dtype=dtype, device=device
            )
            self._settle_state = _launch.zeros(
                kernel_cg.SETTLE_STATE_SIZE, dtype=wp.float64, device=device
            )

    def vector_layout(self) -> tuple[int, object]:
        """Return the five vectors' length and dtype, which a state borrowing them must match."""
        return self._dofs, self._dtype

    def vectors(self) -> tuple[wp.array[Any], ...]:
        """``r, u, w, p, s``, for a state that never runs while this one does to borrow."""
        return self._r, self._u, self._w, self._p, self._s

    def refresh(
        self, matrix: odt.CsrMatrix, preconditioner: str | SquaredLaplacianPreconditioner = "diag"
    ) -> None:
        """
        Write ``matrix`` into this pooled state's own operator storage, and re-derive from it.

        One launch (``kernels/linalg.refresh_pooled_operator``) copies the pattern and the values
        and rewrites what construction derived from them -- the narrowed values, the Jacobi
        inverse diagonal -- and, under the Jacobi-Chebyshev polynomial, the largest Gershgorin
        ratio its interval is refitted to on the device. A squared-Laplacian ``preconditioner`` is
        the caller's own, so its arrays are copied into the state's copy of it. The recorded graph
        reads these same arrays, so the state then solves ``matrix`` with no new recording. Only for
        a state built with ``own_storage``, whose operator and preconditioner have these shapes.
        """
        assert self._owns_storage
        owned = self._matrix
        narrowed = None if self._round_values is owned.values else self._round_values
        if isinstance(self._cycle, _JacobiChebyshevApply):
            # The rows' largest ratio is committed into the polynomial's bound as they are walked,
            # and the refit reads it from there.
            owner = self._cycle.owner
            if self._n > 0:
                self._refresh_operator(matrix, narrowed, 2, owner.bound)
            owner.refit()
        elif self._n > 0:
            self._refresh_operator(matrix, narrowed, 0 if self._inv_diag is None else 1, None)
        if isinstance(preconditioner, SquaredLaplacianPreconditioner):
            assert isinstance(self._cycle, _SquaredLaplacianApply)
            self._cycle.owner._assign(preconditioner)  # pyright: ignore[reportPrivateUsage]
        # The pattern may differ from the one recorded: list its long rows again.
        if self._long is not None and self._long.relist(self._matrix, self._n):
            # Whether any row is long changed, so the recorded round is stale.
            self._graph = None
            self._tail_graph = None
        if self._list_cycle_long_rows():
            self._graph = None
            self._tail_graph = None

    def _refresh_operator(
        self,
        matrix: odt.CsrMatrix,
        narrowed: object,
        derive: int,
        bound: wp.array[wp.float64] | None,
    ) -> None:
        """Issue ``refresh``'s one launch: copy ``matrix`` in and re-derive, the bound if given."""
        owned = self._matrix
        # The bound's commit is one atomic a block, so its rows take the fold width; the plain copy
        # takes a row a lane.
        width = int(kernel_reduce.ITEMS_PER_BLOCK_1D) if bound is not None else int(TILE_1D)
        _launch.launch_tiled(
            kernel_linalg.refresh_pooled_operator,
            dim=[(self._n + width - 1) // width],
            inputs=[
                matrix.offsets,
                matrix.columns,
                matrix.values,
                wp.int32(0 if narrowed is None else 1),
                wp.int32(derive),
                wp.int32(width),
            ],
            outputs=[owned.offsets, owned.columns, owned.values, narrowed, self._inv_diag, bound],
            block_dim=TILE_1D,
            device=self._device,
        )

    def _list_cycle_long_rows(self) -> bool:
        """
        List the squared-Laplacian factors' long rows once this state's matrix has one, or again.

        Returns whether any factor's ``active`` changed, which makes a recorded round stale.
        """
        cycle = self._cycle
        if not isinstance(cycle, _SquaredLaplacianApply):
            return False
        if cycle.listed or (self._long is not None and self._long.active):
            return cycle.list_long_rows()
        return False

    def _settle_check(self) -> None:
        """Issue the settle monitor's two launches, after a block of ``check_rounds`` rounds."""
        assert self._settle is not None
        check_rounds, change_tolerance, settle_rounds = self._settle
        n = self._n_columns * self._n
        _launch.launch_tiled(
            kernel_cg.cg_settle_change,
            dim=[kernel_reduce.blocks_1d(n)],
            inputs=[self._solution_flat, self._settle_previous],
            outputs=[self._settle_state],
            block_dim=TILE_1D,
            device=self._device,
        )
        _launch.launch(
            kernel_cg.cg_settle_decide,
            dim=1,
            inputs=[
                wp.int32(check_rounds),
                wp.float64(change_tolerance),
                wp.int32(settle_rounds),
                self._settle_state,
                self._state,
            ],
            device=self._device,
        )

    def _settle_block(self) -> None:
        """Run the recorded loop body under a settle monitor: ``check_rounds`` rounds, a check."""
        assert self._settle is not None
        for _ in range(self._settle[0]):
            self._iteration()
        self._settle_check()

    def _test_block(self) -> None:
        """Run the recorded loop body with no settle monitor: the rounds between two tests."""
        # A preconditioner's own launches and ``bsr_mv`` know nothing of an idle round, and a round
        # of theirs is long against the test.
        plain = self._cycle is None and not self._heavy
        for _ in range(self._rounds_per_test if plain else 1):
            self._iteration()

    def _iteration(self) -> None:
        """
        One Chronopoulos-Gear round, none of which reads back to the host.

        Two launches under Jacobi and ``fold``: the mat-vec with its three dots, then the update
        with the preconditioner apply fused in. A preconditioner with launches of its own adds
        them after the update, and a column long enough to lose ``fold`` adds a finalize between
        the two. See ``kernels/algorithms/conjugate_gradient.py``. On the CPU device every
        launch but the preconditioner's is one.
        """
        tile = int(kernel_cg.CG_TILE)
        if not self._heavy and self._device.is_cpu:
            # The CPU device runs a launch's blocks one after another: the round's launches in
            # one, block by block in their order (``cg_round_serial``).
            _launch.launch_tiled(
                kernel_cg.CG_ROUND_SERIAL[self._dtype, self._round_values.dtype],
                dim=[1],
                inputs=[
                    wp.int32(self._n),
                    wp.int32(self._stride),
                    wp.int32(self._span),
                    wp.int32(tile),
                    wp.int32(self._n_columns),
                    wp.int32(self._maxiter),
                    self._look,
                    wp.int32(1 if self._fold else 0),
                    wp.int32(self._blocks),
                    wp.int32(self._stride // tile),
                    wp.int32(0 if self._inv_diag is None else 1),
                    self._matrix.offsets,
                    self._matrix.columns,
                    self._round_values,
                    self._atol_sq,
                    self._inv_diag,
                    self._u,
                    self._p,
                    self._s,
                    self._r,
                    self._gamma_old,
                    self._alpha_old,
                    self._gamma_new,
                    self._alpha_new,
                    self._state,
                ],
                outputs=[
                    self._w,
                    self._partials,
                    self._coefficients,
                    self._solution_flat,
                    self._scaled,
                    self._dots,
                    self.iterations,
                ],
                block_dim=1,
                device=self._device,
            )
        else:
            self._round_launches()
        if isinstance(self._cycle, _JacobiChebyshevApply):
            self._cycle.apply_scaled(self._u)
        elif self._cycle is not None:
            self._cycle.apply(self._r, self._u)

    def _round_launches(self) -> None:
        """Issue ``_iteration``'s launches up to the preconditioner, one per node of the round."""
        tile = int(kernel_cg.CG_TILE)
        grid = (self._n_columns, self._blocks)
        if self._heavy:
            if self._rows_mv is not None:
                _launch.launch(
                    self._rows_mv,
                    dim=self._n,
                    inputs=[
                        wp.int32(self._stride),
                        wp.int32(self._stride),
                        wp.int32(0),
                        self._matrix.offsets,
                        self._matrix.columns,
                        self._matrix.values,
                        self._u,
                        self._w,
                        self._w,
                    ],
                    device=self._device,
                )
            for u_column, w_column in self._uw_columns:
                odt.bsr_mv(self._matrix, u_column, w_column, tile_size=self._mv_tile)
            _launch.launch_tiled(
                kernel_cg.CG_ROUND_DOTS[self._dtype],
                dim=grid,
                inputs=[
                    wp.int32(self._stride),
                    wp.int32(self._span),
                    self._r,
                    self._u,
                    self._w,
                    self._gamma_new,
                    self._alpha_new,
                ],
                outputs=[self._partials, self._gamma_old, self._alpha_old, self._state],
                block_dim=tile,
                device=self._device,
            )
        else:
            long_rows = self._long if self._long is not None and self._long.active else None
            if long_rows is not None:
                # The long rows' ``w`` first, which the fused launch then reads instead of summing.
                _launch.launch_tiled(
                    kernel_linalg.CSR_LONG_ROWS_MATVEC[self._dtype, self._round_values.dtype],
                    dim=(self._n_columns, long_rows.blocks),
                    inputs=[
                        wp.int32(self._stride),
                        wp.int32(long_rows.blocks),
                        long_rows.pieces,
                        long_rows.count,
                        self._matrix.offsets,
                        self._matrix.columns,
                        self._round_values,
                        self._u,
                        long_rows.partials,
                        long_rows.tickets,
                    ],
                    outputs=[self._w],
                    block_dim=_LONG_ROW_LANES,
                    device=self._device,
                )
            _launch.launch_tiled(
                kernel_cg.CG_MATVEC_DOTS[self._dtype, self._round_values.dtype],
                dim=grid,
                inputs=[
                    wp.int32(self._n),
                    wp.int32(self._stride),
                    wp.int32(self._span),
                    wp.int32(0 if long_rows is None else 1),
                    self._matrix.offsets,
                    self._matrix.columns,
                    self._round_values,
                    self._r,
                    self._u,
                    self._gamma_new,
                    self._alpha_new,
                ],
                outputs=[self._w, self._partials, self._gamma_old, self._alpha_old, self._state],
                block_dim=tile,
                device=self._device,
            )
        if not self._fold:
            _launch.launch_tiled(
                kernel_cg.cg_coefficients,
                dim=(self._n_columns,),
                inputs=[
                    wp.int32(self._n_columns),
                    wp.int32(self._maxiter),
                    self._look,
                    wp.int32(self._blocks),
                    self._partials,
                    self._gamma_old,
                    self._alpha_old,
                    self._atol_sq,
                    self._state,
                ],
                outputs=[
                    self._coefficients,
                    self._gamma_new,
                    self._alpha_new,
                    self._dots,
                    self.iterations,
                ],
                block_dim=tile,
                device=self._device,
            )
        jacobi = self._inv_diag is not None
        # One tile a block whatever ``span`` is: the update reduces nothing unless it folds (and it
        # folds only at one tile a block), so it is a pure stream, which wants the most blocks.
        _launch.launch_tiled(
            kernel_cg.CG_UPDATE[self._dtype],
            dim=(self._n_columns, self._stride // tile),
            inputs=[
                wp.int32(self._stride),
                wp.int32(tile),
                wp.int32(self._n),
                wp.int32(self._n_columns),
                wp.int32(self._maxiter),
                self._look,
                wp.int32(1 if self._fold else 0),
                wp.int32(self._blocks),
                wp.int32(1 if jacobi else 0),
                self._partials,
                self._coefficients,
                self._gamma_old,
                self._alpha_old,
                self._atol_sq,
                self._inv_diag,
                self._w,
                self._p,
                self._s,
                self._r,
                self._u,
                self._state,
            ],
            outputs=[
                self._solution_flat,
                self._scaled,
                self._gamma_new,
                self._alpha_new,
                self._dots,
                self.iterations,
            ],
            block_dim=tile,
            device=self._device,
        )

    def _initialize(self, initial: odt.ArrayNdFloat | None) -> None:
        """
        Seed the residual from the caller's operands: the one launch that reads them.

        ``initial``, when given, is the caller's initial guess, which the launch copies into this
        state's own solution buffer as it reads it (``solve``); otherwise that buffer already holds
        it. Whenever the state holds a Jacobi inverse diagonal the initial scaling rides in the same
        launch, into ``_scaled`` -- ``u`` itself under Jacobi, the polynomial's input under
        Jacobi-Chebyshev -- exactly as ``cg_update`` does it every round.
        """
        tile = int(kernel_cg.CG_TILE)
        jacobi = self._inv_diag is not None
        _launch.launch_tiled(
            kernel_cg.CG_INITIAL[self._dtype, self._round_values.dtype],
            dim=(self._n_columns, self._blocks),
            inputs=[
                wp.int32(self._n),
                wp.int32(self._stride),
                wp.int32(self._span),
                wp.int32(1 if jacobi else 0),
                wp.int32(0 if initial is None else 1),
                self._matrix.offsets,
                self._matrix.columns,
                self._round_values,
                self._rhs_flat,
                self._solution_flat if initial is None else initial,
                self._inv_diag,
            ],
            outputs=[
                None if initial is None else self._solution_flat,
                self._r,
                self._scaled,
                self._p,
                self._s,
                self._partials,
            ],
            block_dim=tile,
            device=self._device,
        )

    def _seed(self) -> None:
        """
        Everything a solve does after the residual and before its first round.

        The tolerances and the recurrence's seeds, the preconditioner's first apply and the settle
        monitor's reset. None of it reads the caller's operands, so on the device-side path it is
        recorded into the replayed graph ahead of the loop rather than issued on every call -- under
        the Jacobi-Chebyshev polynomial that is a dozen launches a solve.
        """
        tile = int(kernel_cg.CG_TILE)
        _launch.launch_tiled(
            kernel_cg.cg_seed,
            dim=(self._n_columns,),
            inputs=[
                wp.float64(self._tol * self._tol),
                wp.float64(0.0),
                wp.int32(self._blocks),
                self._partials,
            ],
            outputs=[self._atol_sq, self._gamma_new, self._alpha_new, self.iterations, self._state],
            block_dim=tile,
            device=self._device,
        )
        if isinstance(self._cycle, _JacobiChebyshevApply):
            self._cycle.apply_scaled(self._u)
        elif self._cycle is not None:
            self._cycle.apply(self._r, self._u)
        if self._settle is not None:
            _launch.zero_(self._settle_state)

    def __call__(self, initial: odt.ArrayNdFloat | None = None):
        """
        Run the solve, returning ``warp.optim.linear.cg``'s three values on its own terms.

        Device arrays under ``check_every == 0``, host scalars otherwise, exactly as
        [`solve_spd_columns`][ordito.linalg.solve_spd_columns] documents. ``initial`` is
        ``_initialize``'s.
        """
        check_every = self._host_check_every()
        if self._serial():
            return self._solve_serial(initial, check_every, self._solution_flat)
        self._initialize(initial)
        if check_every > 0:
            self._seed()
            return self._run_with_host_checks(check_every)
        if self._graph is None:
            condition = self._state[kernel_array.LOOP_CONDITION_VIEW]
            # Several rounds a conditional-graph test: a round after the loop's own stop takes no
            # step and next to no time (``cg_round_idle``). A settle monitor's check sets the count.
            body = self._test_block if self._settle is None else self._settle_block
            with scoped_capture(self._device) as capture:
                self._seed()
                wp.capture_while(cast("wp.array[int]", condition), body)
                self._capped_residual()
            self._graph = capture.graph
        assert self._graph is not None
        wp.capture_launch(self._graph)
        return self.iterations, self._dots_rz, self._atol_sq

    def solve(self, rhs: odt.ArrayNdFloat, solution: odt.ArrayNdFloat):
        """
        Run against a caller's operands through this solver's own solution buffer.

        The recorded graph writes ``x`` through a pointer taken at record time, so a solver that
        outlives one call cannot hand the graph the caller's buffer; the initial guess is copied in
        by the residual's own launch and the answer copied out, against a recording. ``rhs`` is
        read only by ``_initialize``, which runs outside the graph, so it is taken as given. Both
        are the flat ``n_columns * n`` views of the caller's contiguous buffers.
        """
        self._rhs_flat = rhs
        try:
            if self._serial():
                # No recording to outlive the call: the one launch iterates on ``solution`` itself.
                return self._solve_serial(None, self._host_check_every(), solution)
            result = self(solution)
        finally:
            # Not held past the call: the caller's right-hand side is not this solver's to keep.
            self._rhs_flat = None
        _launch.copy(solution, self._solution_flat)
        return result

    def give_up_past(self, first: int, rounds: float, digits: float | None = None) -> None:
        """
        Stop a solve that round ``first``, or every tenth after, finds asking for over ``rounds``.

        The rounds asked for are those the residual's rate so far takes to the tolerance
        (``cg_look_factor``; ``digits`` is ``-2 ln(tol)``, this state's own unless given). A
        ``first`` of 0 stops the looking. The kernels read all three from the device, so a state
        whose loop is recorded can change them between solves, once it has looked in its first.
        """
        if digits is None:
            digits = -2.0 * math.log(self._tol) if self._tol > 0.0 else 0.0
        self._look_round = first
        asked = wp.vec3d(float(first), float(rounds), digits)
        if self._look is None:
            self._look = _launch.full(1, asked, dtype=wp.vec3d, device=self._device)
        else:
            self._look.fill_(asked)

    @staticmethod
    def gave_up(result: tuple[Any, Any, Any]) -> bool:
        """Whether a solve's ``result`` is short of its tolerance, read back once."""
        residual, tolerance = _cg_residual_and_tolerance(result)
        return not residual <= tolerance

    def _host_check_every(self) -> int:
        """
        Return the rounds between the loop's condition tests, or 0 for the device-side loop.

        The device-side loop needs a conditional CUDA graph, so a CPU-resident system takes the
        host cadence even where the machine has a GPU -- ``_supported_check_every`` can only see
        the *machine*, not which device these arrays are on.
        """
        if self._check_every == 0 and not self._device.is_cuda:
            return CG_CHECK_EVERY_FALLBACK
        return self._check_every

    @property
    def cycled(self) -> bool:
        """Whether the state applies a preconditioner of its own beyond Jacobi."""
        return self._cycle is not None

    def _serial(self) -> bool:
        """Whether a solve runs as ``_solve_serial``'s one launch (on the CPU device only)."""
        return (
            self._device.is_cpu
            and not self._heavy
            and (self._cycle is None or isinstance(self._cycle, _JacobiChebyshevApply))
        )

    def _solve_serial(
        self, initial: odt.ArrayNdFloat | None, check_every: int, x: odt.ArrayNdFloat
    ) -> tuple[int, float, float]:
        """
        Run the CPU device's whole solve in one launch, then read the result once.

        Every launch ``_initialize``, ``_seed`` and ``_run_with_host_checks`` would issue, in their
        order, in one one-lane block (``cg_solve_serial``): the CPU device runs a launch's blocks
        one after another, so they buy no parallelism there, and the condition the host cadence
        reads after each block of rounds is tested inside the launch instead. Taken under Jacobi
        and the Jacobi-Chebyshev polynomial, whose apply is one column walk; a V-cycle and the
        squared-Laplacian polynomial keep the host cadence. The rounds update ``x`` (this state's
        own solution buffer, or a caller's, which then holds the initial guess), after ``initial``
        is copied into it when given.
        """
        tile = int(kernel_cg.CG_TILE)
        settle = self._settle
        check_rounds, change_tolerance, settle_rounds = (0, 0.0, 0) if settle is None else settle
        if settle is not None:
            # The monitor's check is the cadence, as ``_run_with_host_checks`` takes it.
            check_every = check_rounds
        cycle = self._cycle
        polynomial: list[Any] = [None] * 6
        operator: list[Any] = [None] * 3
        if isinstance(cycle, _JacobiChebyshevApply):
            matrix = cycle.owner.matrix
            operator = [matrix.offsets, matrix.columns, matrix.values]
            steps, iterate_0, iterate_1, iterate_2 = cycle.serial_operands()
            polynomial = [steps, cycle.inverse_diagonal, iterate_0, iterate_1, iterate_2, self._u]
        _launch.launch_tiled(
            kernel_cg.CG_SOLVE_SERIAL[self._dtype, self._round_values.dtype],
            dim=[1],
            inputs=[
                wp.int32(self._n),
                wp.int32(self._stride),
                wp.int32(self._span),
                wp.int32(tile),
                wp.int32(self._n_columns),
                wp.int32(self._maxiter),
                self._look,
                wp.int32(1 if self._fold else 0),
                wp.int32(self._blocks),
                wp.int32(self._stride // tile),
                wp.int32(0 if self._inv_diag is None else 1),
                wp.int32(0 if initial is None else 1),
                wp.int32(check_every),
                wp.float64(self._tol * self._tol),
                wp.int32(0 if settle is None else 1),
                wp.float64(change_tolerance),
                wp.int32(settle_rounds),
                wp.int32(0 if cycle is None else 1),
                self._matrix.offsets,
                self._matrix.columns,
                self._round_values,
                self._rhs_flat,
                x if initial is None else initial,
                self._inv_diag,
                polynomial[0],
                *operator,
                polynomial[1],
                self._scaled if cycle is not None else None,
                self._u,
                self._p,
                self._s,
                self._r,
                self._atol_sq,
                self._gamma_old,
                self._alpha_old,
                self._gamma_new,
                self._alpha_new,
                self._state,
                None if settle is None else self._settle_previous,
                None if settle is None else self._settle_state,
                *polynomial[2:],
            ],
            outputs=[
                self._w,
                self._partials,
                self._coefficients,
                x,
                self._scaled,
                self._dots,
                self.iterations,
            ],
            block_dim=1,
            device=self._device,
        )
        return self.host_result()

    def _run_with_host_checks(self, check_every: int) -> tuple[int, float, float]:
        """
        Drive the loop from the host: issue a block of rounds, then read the loop condition.

        The condition is the device-side loop's own, so this stops exactly where that loop would,
        at most ``check_every - 1`` idle rounds later -- a round after the one that stopped the
        loop takes no step, because every column is then inside its tolerance or past the cap.
        The block is trimmed against ``maxiter``, so no more than ``maxiter`` rounds are issued,
        and against the round of the state's first ``look``, so that a probe is not held up to a
        cadence past it.

        Returns ``warp.optim.linear.cg``'s three host scalars. The count is the rounds that took a
        step, and the residual is the one the last step left.
        """
        if self._settle is not None:
            # The monitor's check is the cadence: it is what can stop the loop early.
            check_every = self._settle[0]
        done = 0
        head = None
        while done < self._maxiter:
            block = min(check_every, self._maxiter - done)
            if done < self._look_round:
                block = min(block, self._look_round - done)
            for _ in range(block):
                self._iteration()
            done += block
            if self._settle is not None:
                self._settle_check()
            # The condition, the iteration count and the result rows share one span, so the last
            # check's read is also the result's.
            head = self._read_head()
            if not int(_head_ints(head)[int(kernel_array.LOOP_CONDITION)]):
                break
            if done >= CG_HOST_ROUNDS and self._settle is None and self._replays_loops():
                return self._finish_on_device()
        if (
            head is not None
            and int(_head_ints(head)[kernel_array.LOOP_STATE_SIZE]) >= self._maxiter
        ):
            # Stopped by the cap after a round that stepped: re-measure the residual it left.
            self._capped_residual()
            head = self._read_head()
        return self.host_result(head)

    def _replays_loops(self) -> bool:
        """Whether the device can test the loop's condition itself."""
        return self._device.is_cuda and wp.is_conditional_graph_supported()

    def _finish_on_device(self) -> tuple[int, float, float]:  # cuda only
        """Run the rest of a host-driven loop as a recorded one: the same rounds, one read."""
        if self._tail_graph is None:
            condition = self._state[kernel_array.LOOP_CONDITION_VIEW]
            with scoped_capture(self._device) as capture:
                wp.capture_while(cast("wp.array[int]", condition), self._test_block)
                self._capped_residual()
            self._tail_graph = capture.graph
        assert self._tail_graph is not None
        wp.capture_launch(self._tail_graph)
        return self.host_result()

    def _capped_residual(self) -> None:
        """
        Publish the residual the last round left when the solve ran to its cap.

        A round reports the ``r.r`` it starts from, so a solve whose round at the cap stepped would
        report the residual of the step before. One launch (``cg_capped_residual``), a no-op
        unless every round stepped, rewrites the published residual from ``r``.
        """
        _launch.launch_tiled(
            kernel_cg.CG_CAPPED_RESIDUAL[self._dtype],
            dim=(self._n_columns,),
            inputs=[wp.int32(self._n), wp.int32(self._stride), wp.int32(self._maxiter), self._r,
                    self.iterations],
            outputs=[self._dots],
            block_dim=int(kernel_cg.CG_TILE),
            device=self._device,
        )  # fmt: skip

    def host_result(self, head: npt.NDArray[np.float64] | None = None) -> tuple[int, float, float]:
        """
        Read the last solve's ``(iterations, residual, tolerance)`` back as host scalars.

        One readback of the span holding the integer state and the two scalar rows, where reading
        the three returned device arrays one at a time takes three; ``head`` is a read of that span
        the caller already holds, which saves it. The residual and tolerance are the worst
        column's own pair (``_worst_column``).
        """
        if head is None:
            head = self._read_head()
        rows = np.asarray(head[_INT_WORDS:]).reshape((2, self._n_columns))
        residual, threshold = _worst_column(rows[1], rows[0])
        return int(_head_ints(head)[kernel_array.LOOP_STATE_SIZE]), residual, threshold

    def _read_head(self) -> npt.NDArray[np.float64]:
        """
        Read the head span (loop state, count, threshold and residual rows) back to the host.

        A CUDA state copies it into one pageable host buffer it keeps, so a host-checked loop pays
        a copy a check and no host allocation (``.numpy()`` stages through a fresh one each call).
        Pageable, not pinned, for ``_common.read_scalar``'s reason: the copy then returns only once
        it has landed. The returned view aliases that buffer and is valid until the next read.
        """
        if not self._device.is_cuda:
            return read_array(self._head)
        if self._head_host is None:
            self._head_host = _launch.empty(self._head.size, dtype=wp.float64, device="cpu")
        _launch.copy(self._head_host, self._head)
        return read_array(self._head_host)


# ``float64`` words at the head of a ``_BatchedCg``'s scalar buffer that hold its ``int32`` loop
# state, iteration count and backward-error flag.
_INT_WORDS = (kernel_array.LOOP_STATE_SIZE + 3) // 2


# Lanes a long row's piece is summed with, and the most blocks a long-row launch strides the
# listed pieces with, per column.
_LONG_ROW_LANES = 256
_LONG_ROW_BLOCKS = 2048


class _LongRows:
    """
    A CG state's rows of ``CSR_LONG_ROW_ENTRIES`` entries or more, listed on the device by piece.

    The thread-a-row kernels of a round skip them and blocks sum them on CUDA, a piece of
    ``CSR_LONG_ROW_PIECE`` entries each, folded in piece order by a ticket
    (``kernels/linalg.csr_long_rows_matvec``, ``kernels/algorithms/multigrid.chebyshev_long_rows``).
    The piece count is read back once per listing (construction and ``refresh``), and the round
    launches the long-row kernels only when it is nonzero, so a matrix with no long row runs the
    round it always did (``kernels/array.CSR_LONG_ROW_ENTRIES`` prices the alternative). The
    partials and tickets are sized by the bound on pieces at construction, so a listing never
    reallocates what a recorded round points at. They are allocated by the first listing that
    finds a piece, which also makes the state record its round again (``active`` changed), so a
    matrix with no long row pays for neither.
    """

    def __init__(self, capacity: int, n_columns: int, device: wp.DeviceLike) -> None:  # cuda only
        self.pieces = _launch.empty(capacity, dtype=wp.vec3i, device=device)
        self.count = _launch.zeros(1, dtype=wp.int32, device=device)
        self.n_columns = n_columns
        # A piece's sum, a slot a piece and column; a row's ticket counter, at its first piece's
        # slot, which the folding block returns to zero.
        self.partials: wp.array[wp.float64] | None = None
        self.tickets: wp.array[wp.int32] | None = None
        self.device = device
        self.blocks = 0

    @property
    def active(self) -> bool:
        """Whether any row is long, so that the round launches the long-row kernels."""
        return self.blocks > 0

    @classmethod
    def build(
        cls, matrix: odt.CsrMatrix, n: int, n_columns: int, device: wp.DeviceLike, heavy: bool
    ) -> _LongRows | None:
        """List ``matrix``'s long rows, or ``None`` where none can be or the device is the CPU."""
        # The CPU device runs a round as one launch whose thread walks every row in turn
        # (``cg_round_serial``), and a ``bsr_mv`` round already splits rows across lanes.
        if heavy or not wp.get_device(device).is_cuda or n == 0:
            return None
        entries = matrix.columns.size
        if entries < int(kernel_array.CSR_LONG_ROW_ENTRIES):
            return None
        # Each long row's pieces: its entries over the piece size, plus at most one partial piece.
        capacity = entries // int(kernel_linalg.CSR_LONG_ROW_PIECE) + entries // int(
            kernel_array.CSR_LONG_ROW_ENTRIES
        )
        long_rows = cls(capacity, n_columns, device)
        long_rows.relist(matrix, n)
        return long_rows

    def relist(self, matrix: odt.CsrMatrix, n: int) -> bool:  # cuda only
        """List ``matrix``'s long rows again; return whether ``active`` changed."""
        was_active = self.active
        _launch.zero_(self.count)
        _launch.launch(
            kernel_linalg.list_long_rows,
            dim=n,
            inputs=[matrix.offsets],
            outputs=[self.pieces, self.count],
            device=self.device,
        )
        # Host readback: whether the round launches the long-row kernels, and with how many
        # blocks, is the host's to decide when it records or issues the round.
        listed = min(int(read_scalar(self.count, 0)), self.pieces.size)
        self.blocks = min(listed, _LONG_ROW_BLOCKS)
        if self.blocks > 0 and self.partials is None:
            slots = self.n_columns * self.pieces.size
            self.partials = _launch.empty(slots, dtype=wp.float64, device=self.device)
            self.tickets = _launch.zeros(slots, dtype=wp.int32, device=self.device)
        return self.active != was_active


def _head_ints(head: npt.NDArray[np.float64]) -> npt.NDArray[np.int32]:
    """Reinterpret the head of a host read of a ``_BatchedCg``'s scalars as its ``int32`` words."""
    return np.ascontiguousarray(head[:_INT_WORDS]).view(np.int32)


def _worst_column(
    residual_sq: npt.NDArray[np.float64], threshold_sq: npt.NDArray[np.float64]
) -> tuple[float, float]:
    """
    Return the residual norm and threshold of the column furthest outside its own threshold.

    Both are read from the *same* column, the one with the largest squared ratio: reducing each
    over the columns separately would pair one column's small residual with another's large
    threshold and report an unconverged column as converged. A ``NaN`` residual or threshold
    ranks first (``numpy.argmax``), so a poisoned column is the one reported, and it fails every
    ``residual <= threshold`` test downstream.
    """
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        ratio = residual_sq / np.maximum(threshold_sq, 1e-300)
    worst = int(np.argmax(ratio))
    return math.sqrt(float(residual_sq[worst])), math.sqrt(float(threshold_sq[worst]))


# ``_cached_solver``'s states, keyed weakly by the operator they solve, so a state -- its buffers,
# its preconditioner and its recorded graph -- lives exactly as long as its operator does.
_SOLVER_CACHE: weakref.WeakKeyDictionary[odt.SparseMatrix, dict[tuple[object, ...], _BatchedCg]] = (
    weakref.WeakKeyDictionary()
)


def _cached_solver(
    matrix: odt.CsrMatrix,
    n_columns: int,
    *,
    tol: float,
    maxiter: int,
    check_every: int,
    preconditioner: str | SquaredLaplacianPreconditioner,
    settle: tuple[int, float, int] | None = None,
    narrow_values: bool = False,
    pooled: bool = False,
    vectors_from: _BatchedCg | None = None,
    look: tuple[float, float, float] | None = None,
) -> _BatchedCg:
    """
    Return the ``_BatchedCg`` state for this operator and configuration, built on first use.

    A state records its device-side loop once and replays it on every later call, so keeping one
    per operator removes the recording from every solve after the first against that operator: a
    hoisted ``heat_operators`` bundle, an ``arap`` global step, any caller that solves one system
    for several right-hand sides. The state owns its solution buffer (``_BatchedCg.solve``) and
    reads the right-hand side outside the graph, so any caller's operands are valid.

    The state holds the operator's *storage* through a second ``BsrMatrix`` sharing its arrays
    rather than the operator itself, which would keep its own weak key alive; holding the arrays
    also keeps every pointer the graph recorded valid. The key carries the arrays' identities, so
    a matrix whose storage is replaced gets a new state. **Values rewritten in place are not
    detected**, and need not be for correctness: the mat-vec reads them live, so the solve still
    converges to the new system's answer, and only the preconditioner -- derived from the values at
    construction -- goes stale, which changes the rate and not the fixed point. (A ``wp.mat22d``
    operator's state reads the expansion ``array.scalar_expansion`` rewrites on every solve, so the
    same holds for it.) The exception is ``narrow_values``: such a state's mat-vec reads a
    ``float32`` copy taken at construction, so it solves the old values -- which
    ``solve_spd_settled``, its one user, then catches in its backward-error check against the
    operator as stored, and answers by factorization.

    **A fresh operator of a shape already seen takes a pooled state instead** (``pooled``, for a
    caller that runs the state at once and keeps nothing of it). A recorded graph holds pointers
    into its operator's storage and nothing rebinds them, so every fresh operator recorded anew --
    most of a solve's cost on small and medium systems whenever the operators are rebuilt per call.
    A pooled state owns a copy of its operator's storage, and ``_BatchedCg.refresh`` writes the new
    operator into it in one launch, so the graph replays. It is refreshed on every use, whether the
    operator changed or not, which is what keeps it right under in-place rewrites and under two
    live operators of one shape alternating. The first operator of a shape keeps a state of its
    own as above, so an operator solved once, or a single hoisted one, pays no copy.

    A ``SquaredLaplacianPreconditioner`` is the caller's own, built fresh against each fresh system,
    so a state keyed by the operator would never be hit again: its solve takes a pooled state, whose
    own copy of the preconditioner ``refresh`` rewrites with the operator, or else a state of its
    own that is not kept.

    Two solves against one state must run on one stream, as every caller here does.
    """
    squared = isinstance(preconditioner, SquaredLaplacianPreconditioner)
    config = (
        n_columns,
        float(tol),
        int(maxiter),
        int(check_every),
        preconditioner._pool_shape() if squared else preconditioner,  # pyright: ignore[reportPrivateUsage]
        settle,
        narrow_values,
        look,
    )
    key = (*config, id(matrix.offsets), id(matrix.columns), id(matrix.values))
    entries = {} if squared else _SOLVER_CACHE.setdefault(matrix, {})
    state = entries.pop(key, None)
    row_path = None
    # Pooled only where ``_BatchedCg.refresh`` can rebuild everything the state derives from
    # ``matrix``.
    if (
        state is None
        and pooled
        and matrix.values.dtype == wp.float64
        and (
            (
                isinstance(preconditioner, SquaredLaplacianPreconditioner)
                and preconditioner._is_polynomial()  # pyright: ignore[reportPrivateUsage]
            )
            or preconditioner in ("diag", "chebyshev")
        )
        and int(matrix.nrow) > 0
    ):
        n = int(matrix.nrow)
        fold = kernel_cg.cg_layout(n, CG_FOLD_MAX_BLOCKS)[2]
        row_path = _row_path(matrix, n, fold)
        shape = (
            *config,
            n,
            matrix.offsets.size,
            matrix.columns.size,
            matrix.values.size,
            row_path,
            str(matrix.device),
        )
        if shape in _SHAPES_SEEN:
            pooled_state = _SOLVER_POOL.pop(shape, None)
            if pooled_state is None:
                solution = odt.empty_2d((n_columns, n), wp.float64, device=matrix.device)
                pooled_state = _BatchedCg(
                    matrix,
                    None,
                    solution,
                    tol=tol,
                    maxiter=maxiter,
                    check_every=check_every,
                    preconditioner=preconditioner,
                    settle=settle,
                    narrow_values=narrow_values,
                    own_storage=True,
                    row_path=row_path,
                    vectors_from=vectors_from,
                    look=look,
                )
            else:
                pooled_state.refresh(matrix, preconditioner)
            while len(_SOLVER_POOL) >= _SOLVER_POOL_ENTRIES:
                _SOLVER_POOL.pop(next(iter(_SOLVER_POOL)))
            _SOLVER_POOL[shape] = pooled_state
            return pooled_state
        if len(_SHAPES_SEEN) >= _SHAPES_SEEN_ENTRIES:
            _SHAPES_SEEN.clear()
        _SHAPES_SEEN.add(shape)
    if state is None:
        n = int(matrix.nrow)
        solution = odt.empty_2d((n_columns, n), matrix.values.dtype, device=matrix.device)
        state = _BatchedCg(
            _storage_alias(matrix),
            None,
            solution,
            tol=tol,
            maxiter=maxiter,
            check_every=check_every,
            preconditioner=preconditioner,
            settle=settle,
            narrow_values=narrow_values,
            row_path=row_path,
            vectors_from=vectors_from,
            look=look,
        )
        while len(entries) >= _SOLVER_CACHE_ENTRIES:
            entries.pop(next(iter(entries)))
    # Re-inserted last, so the eviction above drops the least recently used. A squared-Laplacian
    # state's ``entries`` is a throwaway, so it is never kept.
    entries[key] = state
    return state


# ``_cached_solver``'s pooled states, one per operator shape and configuration, least recently
# used first, and the shapes it has seen once (``_SHAPES_SEEN``), which a second fresh operator of
# the same shape then pools on. Both bounded: a pooled state holds a copy of its operator.
_SOLVER_POOL: dict[tuple[object, ...], _BatchedCg] = {}
_SOLVER_POOL_ENTRIES = 8
_SHAPES_SEEN: set[tuple[object, ...]] = set()
_SHAPES_SEEN_ENTRIES = 256


def _row_path(matrix: odt.SparseMatrix, n: int, fold: bool) -> tuple[bool, int]:
    """
    ``_BatchedCg``'s mat-vec path for ``matrix``: whether it takes ``bsr_mv``, and at what tile.

    ``bsr_mv`` (see ``CG_HEAVY_ROW_ENTRIES``) is decided on the true entry count -- ``nnz`` is a
    capacity -- and only for a column too long to fold: below that a round is bound by its
    launches, and one ``bsr_mv`` a column plus a dots launch lose to the one fused launch (measured
    0.91-0.94x on ``smooth_region``'s three-column, twenty-entry-a-row systems). One four-byte
    read for a column that does not fold, and none where the storage itself (``columns``' length,
    which bounds the true count from above) is too small for a heavy row.

    The block-per-row kernel is a ``launch_tiled`` kernel whose lanes split a row, and the CPU
    device runs one lane per block, so there it would form ``A u`` from
    one lane's share and the solve would stop at zero iterations; the CPU keeps the lane-per-row
    kernel, as ``bsr_mv``'s own heuristic does.
    """
    light = matrix.columns.size <= CG_HEAVY_ROW_ENTRIES * n
    entries = read_scalar(matrix.offsets, n) if n > 0 and not fold and not light else 0
    heavy = entries > CG_HEAVY_ROW_ENTRIES * n
    tiled = matrix.device.is_cuda and entries > _HEAVY_ROW_TILED_ENTRIES * n
    return heavy, _HEAVY_ROW_TILE if tiled else -1


@overload
def _owned_copy(matrix: odt.BsrMatrix[wp.float32]) -> odt.BsrMatrix[wp.float32]: ...
@overload
def _owned_copy(matrix: odt.BsrMatrix[wp.float64]) -> odt.BsrMatrix[wp.float64]: ...
def _owned_copy(matrix: odt.BsrMatrix[odt.Block]) -> odt.BsrMatrix[odt.Block]:
    """Build a ``BsrMatrix`` over copies of ``matrix``'s arrays, for a pooled state to own."""
    return _bsr_over(
        int(matrix.nrow),
        int(matrix.ncol),
        _launch.clone(matrix.offsets),
        _launch.clone(matrix.columns),
        _launch.clone(matrix.values),
        int(matrix.nnz),
    )


@overload
def _storage_alias(matrix: odt.BsrMatrix[wp.float32]) -> odt.BsrMatrix[wp.float32]: ...
@overload
def _storage_alias(matrix: odt.BsrMatrix[wp.float64]) -> odt.BsrMatrix[wp.float64]: ...
def _storage_alias(matrix: odt.BsrMatrix[odt.Block]) -> odt.BsrMatrix[odt.Block]:
    """Build a second ``BsrMatrix`` over ``matrix``'s arrays, holding them and not ``matrix``."""
    return _bsr_over(
        int(matrix.nrow),
        int(matrix.ncol),
        matrix.offsets,
        matrix.columns,
        matrix.values,
        int(matrix.nnz),
        row_counts=matrix.row_counts,
    )


# The preconditioners this module built, keyed weakly: ``(kind, weak reference to the matrix they
# were built for)``, which ``_batched_preconditioner_kind`` reads to recognize one.
_PRECONDITIONER_TAGS: weakref.WeakKeyDictionary[
    wpl.LinearOperator, tuple[str, weakref.ref[odt.SparseMatrix]]
] = weakref.WeakKeyDictionary()


def replicated_operator(
    matrix: odt.BsrMatrix[wp.float64] | wpl.LinearOperator, n_columns: int
) -> wpl.LinearOperator:
    """
    Present one ``(n, n)`` operator as ``n_columns`` independent subproblems over a flat vector.

    The returned operator acts on length-``n_columns * n`` vectors laid out as ``n_columns``
    contiguous blocks — exactly the memory of a contiguous ``(n_columns, n)`` array — and carries
    the ``batch_offsets`` that make ``warp.optim.linear``'s solvers iterate all blocks together and
    converge on the worst-case residual. ``matrix`` is **not** replicated in memory: the ``matvec``
    applies the single operator to each block in turn.

    Parameters
    ----------
    matrix
        ``(n, n)`` operator: a ``warp.sparse.BsrMatrix``, a 1-D array (read as a diagonal), or an
        existing ``warp.optim.linear.LinearOperator`` such as a preconditioner.
    n_columns
        Number of independent right-hand-side columns.

    Returns
    -------
    ``warp.optim.linear.LinearOperator``
        ``(n_columns * n, n_columns * n)`` batched operator.

    Notes
    -----
    A block-diagonal *matrix* would give the same batching at ``n_columns`` times the operator
    memory, and 2x2 blocks holding a scalar multiple of the identity would cost four times the
    storage and flops per scalar entry. Replicating only the ``matvec`` avoids both.

    ``batch_offsets`` is attached and ``max_batch_length`` deliberately is not, although this
    function knows the value exactly (every subproblem is ``n`` scalars): passing it to skip
    redundant reduction levels for a known maximum subproblem size made no measurable difference
    here, so it would be one more argument to explain for nothing. ``warp.optim.linear``'s
    ``restart`` option was also considered and is worse: resetting the search direction throws away
    the Krylov space CG has built, costing more iterations rather than buying better-conditioned
    ones.

    See Also
    --------
    [`solve_spd_columns`][ordito.linalg.solve_spd_columns]

    Examples
    --------
    Three copies of the heat system applied to three constant columns give three copies of the
    lumped masses:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    system = od.heat.heat_operators(vertices, faces)[0]  # M - t L, float64
    batched = od.linalg.replicated_operator(system, 3)
    print(batched.shape)  # (486, 486)
    x = wp.full(batched.shape[0], 1.0, dtype=wp.float64)
    y = wp.zeros_like(x)
    batched.matvec(x, y, y, 1.0, 0.0)
    mass = od.laplacian.mass_matrix_entries(vertices, faces, dtype=wp.float64).numpy()
    print(np.allclose(y.numpy().reshape(3, -1), mass))  # True
    ```
    """
    base = wpl.aslinearoperator(matrix)
    if n_columns == 1:
        # Nothing to batch: hand back the operator itself rather than wrapping every matvec in a
        # one-iteration Python loop. ``lscm`` solves a single coupled column and would otherwise pay
        # the wrapper cost for no benefit.
        return base
    n = int(base.shape[0])

    # Per-block views, cached by buffer address. A solver calls ``matvec`` once per iteration with
    # the *same* handful of temporaries, so slicing them fresh every time would add thousands of
    # Python-level array constructions to a solve — enough to erase the batching win outright, and
    # enough to keep the iteration from being captured as a CUDA graph. The cache is keyed on the
    # full memory layout, so a different buffer (or a re-slice of one) never aliases a stale view.
    block_views: dict[tuple[object, ...], list[odt.ArrayNd]] = {}

    def blocks(array: odt.ArrayNd) -> list[odt.ArrayNd]:
        key = (array.ptr, tuple(array.shape), tuple(array.strides))
        views = block_views.get(key)
        if views is None:
            views = [
                odt.as_dense(array[column * n : (column + 1) * n]) for column in range(n_columns)
            ]
            block_views[key] = views
        return views

    def matvec(x: odt.ArrayNd, y: odt.ArrayNd, z: odt.ArrayNd, alpha: float, beta: float) -> None:
        x_blocks, y_blocks, z_blocks = blocks(x), blocks(y), blocks(z)
        for column in range(n_columns):
            base.matvec(x_blocks[column], y_blocks[column], z_blocks[column], alpha, beta)

    offsets = _launch.array(
        [column * n for column in range(n_columns + 1)], dtype=wp.int32, device=base.device
    )
    total = n_columns * n
    return wpl.LinearOperator(
        (total, total), base.dtype, base.device, matvec, batch_offsets=offsets
    )


def multigrid_preconditioner(
    matrix: odt.BsrMatrix[wp.float64], n_columns: int = 1, *, seed: int = 0
) -> wpl.LinearOperator:
    """

    Smoothed-aggregation multigrid preconditioner for a symmetric positive-semi-definite operator.

    A single-level preconditioner cannot break conjugate gradient's growth in the mesh size -- see
    "Why Jacobi" in the [`ordito.linalg`][ordito.linalg] module documentation for the alternatives
    that were tried and rejected -- because cutting the iteration count by ``sqrt(k)`` at ``k``
    mat-vecs per apply leaves the total work growing. A multigrid V-cycle attacks the low-frequency
    error the smoother cannot see, so the iteration count grows much more slowly with the problem
    size than it does under Jacobi.

    The returned operator acts on length-``n_columns * n`` vectors laid out as ``n_columns``
    contiguous blocks, exactly as [`replicated_operator`][ordito.linalg.replicated_operator] does,
    so it drops into ``M=`` beside a Jacobi preconditioner without any other change.


    Parameters
    ----------
    matrix
        ``(n, n)`` symmetric positive-(semi-)definite operator. Zero diagonal entries are allowed:
        such a row is identically zero for a semi-definite operator, and the whole chain --
        smoother, coarse solve and all -- leaves those unknowns at zero.
    n_columns
        Number of independent right-hand-side columns the operator will be applied to.
    seed
        Seeds the aggregation's randomized priorities and the power iteration's start vector, so a
        hierarchy is a deterministic function of the operator and this number.

    Returns
    -------
    ``warp.optim.linear.LinearOperator``
        ``(n_columns * n, n_columns * n)`` V-cycle. A **Jacobi** preconditioner instead when the
        operator does not coarsen -- see Notes.

    Raises
    ------
    ValueError
        If the returned operator's ``matvec`` is called with ``alpha != 1`` or ``beta != 0``. A
        preconditioner apply is always ``z = M x``, and the general form would cost a pass that no
        caller needs.

    Notes
    -----
    Setup is not free and it is not amortized over anything: building the hierarchy costs one
    aggregation, one power iteration and three sparse assemblies (the prolongator, ``A P`` and
    ``P^T (A P)``) per level. **Ask for
    this where the solve dominates the call**, and pass the same operator's preconditioner into a
    loop rather than rebuilding it -- [`solve_spd`][ordito.linalg.solve_spd]'s ``preconditioner``
    parameter exists for exactly that.

    **The setup is host cost and it is per *level*, not per unknown, so it cannot be cut by making
    the operator smaller.** Each assembly reads its output size back to the host before it can
    allocate, so a level has a fixed cost whatever its size, and the reachable lever is to build
    **fewer levels**, which is what ``_MULTIGRID_MAX_COARSE`` is set for.

    Coarsening stops at 384 rows, or earlier if a level fails to shrink; the coarsest operator is
    then inverted densely on the host, which is exact and is a single launch inside the cycle where
    an iterative coarse solve would be a data-dependent loop. When coarsening stalls while the level
    is still too large to factor, there is no usable hierarchy and this hands back
    ``warp.optim.linear.preconditioner(matrix, "diag")`` rather than a cycle whose coarse solve is a
    guess -- so a caller never has to branch on the operator's shape.

    !!! warning "That fallback is silent, and the strength threshold can trigger it"
        A stalled hierarchy is indistinguishable from a weak one at the call site: the solve simply
        runs at its Jacobi iteration count. ``_MULTIGRID_THETA`` decides how easily it happens --
        raising it makes more off-diagonals weak, and past some threshold an operator can stop
        coarsening entirely and come back at *exactly* the Jacobi count. So an aggregation change
        that "did nothing" should be checked against the level count before it is read as a change
        that did not help.

    See Also
    --------
    [`solve_spd`][ordito.linalg.solve_spd]
    [`solve_spd_columns`][ordito.linalg.solve_spd_columns]
    [`replicated_operator`][ordito.linalg.replicated_operator]

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    system = od.heat.heat_operators(vertices, faces)[0]  # M - t L, float64
    cycle = od.linalg.multigrid_preconditioner(system)
    print(cycle.shape)  # (642, 642)
    mass = od.laplacian.mass_matrix_entries(vertices, faces, dtype=wp.float64)
    solution = wp.zeros_like(mass)
    od.linalg.solve_spd(system, mass, solution, preconditioner=cycle)
    print(f"{solution.numpy().min():.4f} {solution.numpy().max():.4f}")  # 1.0000 1.0000
    ```
    """
    base = wpl.aslinearoperator(matrix)
    n = int(matrix.nrow)
    hierarchy = _multigrid_hierarchy(matrix, seed)
    if hierarchy is None:
        return replicated_operator(wpl.preconditioner(matrix, "diag"), n_columns)
    cycle = _MultigridCycle(*hierarchy, n_columns=n_columns, stride=n)

    def matvec(x: odt.ArrayNd, _y: odt.ArrayNd, z: odt.ArrayNd, alpha: float, beta: float) -> None:
        if alpha != 1.0 or beta != 0.0:
            raise ValueError(
                "multigrid_preconditioner's operator only implements z = M x "
                f"(got alpha={alpha}, beta={beta})"
            )
        cycle.apply(x, z)

    total = n_columns * n
    return wpl.LinearOperator((total, total), base.dtype, base.device, matvec)


def chebyshev_preconditioner(
    matrix: odt.BsrMatrix[wp.float64], n_columns: int = 1
) -> wpl.LinearOperator:
    """
    Jacobi-Chebyshev polynomial preconditioner for a second-order symmetric definite operator.

    Applies ``z = p(D⁻¹ A) D⁻¹ r``, with ``D`` the diagonal of ``A`` and ``p`` the fixed
    degree-[`CHEBYSHEV_DEGREE`][ordito.linalg.CHEBYSHEV_DEGREE] Chebyshev polynomial that
    approximates ``1 / x`` over an interval covering ``D⁻¹ A``'s spectrum -- the Chebyshev
    semi-iteration on the Jacobi-scaled system, run a fixed number of steps from zero. That is
    ``D^-1/2 p(D^-1/2 A D^-1/2) D^-1/2``, symmetric, and definite with the sign of ``A`` whenever
    ``p`` is positive on the spectrum, which the interval guarantees: its upper end is ``D⁻¹ A``'s
    Gershgorin bound and its lower end,
    [`CHEBYSHEV_INTERVAL`][ordito.linalg.CHEBYSHEV_INTERVAL] over the unknown count, only sets how
    well the low end is resolved -- ``p`` stays positive below it.

    A conjugate-gradient solve on this hardware is bound by its launches rather than its flops, and
    each step of the polynomial is one fused mat-vec launch, where each iteration it removes is
    half a dozen launches and two reductions. So the iteration count falls several-fold and the
    solve with it, on well- and ill-conditioned Laplacian systems alike. It needs no setup beyond
    the inverse diagonal and the interval's bound, both formed on the device: unlike
    [`multigrid_preconditioner`][ordito.linalg.multigrid_preconditioner] there is no hierarchy.

    The setup runs at the operator's **first apply**, so building one that is never applied is
    free. That first apply allocates, and therefore cannot sit inside a CUDA graph capture;
    ``warp.optim.linear.cg`` makes it before its own captured loop.

    !!! warning "The operator must be symmetric"
        ``p(D⁻¹ A) D⁻¹`` is symmetric only when ``A`` is, and conjugate gradient needs a symmetric
        preconditioner. Jacobi is symmetric whatever ``A`` is, which is why a mildly asymmetric
        system -- a row-normalized Laplacian's boundary rows -- still converges under it; do not
        hand such a system to this.

    Parameters
    ----------
    matrix
        ``(n, n)`` symmetric positive- or negative-(semi-)definite operator, whose diagonal
        carries its sign -- a cotangent Laplacian in either convention, a mass-plus-
        stiffness heat system. An empty row is allowed: the unknown no equation touches stays at
        zero.
    n_columns
        Number of independent right-hand-side columns the operator will be applied to.

    Returns
    -------
    ``warp.optim.linear.LinearOperator``
        ``(n_columns * n, n_columns * n)`` preconditioner over ``n_columns`` contiguous blocks, as
        [`replicated_operator`][ordito.linalg.replicated_operator] lays them out.

    Raises
    ------
    ValueError
        If the returned operator's ``matvec`` is called with ``alpha != 1`` or ``beta != 0``. A
        preconditioner apply is always ``z = M x``.

    See Also
    --------
    [`solve_spd`][ordito.linalg.solve_spd]
    [`solve_spd_columns`][ordito.linalg.solve_spd_columns]
    [`squared_laplacian_preconditioner`][ordito.linalg.squared_laplacian_preconditioner]

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    system = od.heat.heat_operators(vertices, faces)[0]  # M - t L, float64
    polynomial = od.linalg.chebyshev_preconditioner(system)
    print(polynomial.shape)  # (642, 642)
    mass = od.laplacian.mass_matrix_entries(vertices, faces, dtype=wp.float64)
    solution = wp.zeros_like(mass)
    od.linalg.solve_spd(system, mass, solution, preconditioner=polynomial)
    print(f"{solution.numpy().min():.4f} {solution.numpy().max():.4f}")  # 1.0000 1.0000
    ```
    """
    n = int(matrix.nrow)
    # Built on the first apply rather than here, so an operator handed out and never applied costs
    # nothing.
    cycle: list[_JacobiChebyshevApply] = []

    def matvec(x: odt.ArrayNd, _y: odt.ArrayNd, z: odt.ArrayNd, alpha: float, beta: float) -> None:
        if alpha != 1.0 or beta != 0.0:
            raise ValueError(
                "chebyshev_preconditioner's operator only implements z = M x "
                f"(got alpha={alpha}, beta={beta})"
            )
        if not cycle:
            cycle.append(_JacobiChebyshev(matrix).bind(n_columns, n))
        cycle[0].apply(x, z)

    total = n_columns * n
    operator = wpl.LinearOperator((total, total), wp.float64, matrix.values.device, matvec)
    if n_columns == 1:
        _PRECONDITIONER_TAGS[operator] = ("chebyshev", weakref.ref(matrix))
    return operator


def squared_laplacian_preconditioner(
    laplacian: odt.BsrMatrix[wp.float64],
    weight_sums: wp.array[wp.float64],
    *,
    method: Literal["polynomial", "multigrid"] = "polynomial",
    degree: int = 1,
) -> SquaredLaplacianPreconditioner:
    """
    Preconditioner for normal equations ``(MᵀM) x = Mᵀ b`` whose square block is ``D⁻¹ L``.

    A least-squares umbrella system (``smoothing.smooth_region``'s) is a *squared*, fourth-order
    operator: its condition number is roughly the square of the Laplacian's, so Jacobi needs
    several times the iterations a Laplacian solve takes on the same unknowns, and smoothed
    aggregation -- built for second-order operators -- recovers only part of that. The standard
    remedy for a biharmonic-type system is to precondition it with the square of a second-order
    one. When the free rows of ``M`` form the square block ``M_ff = D⁻¹ L`` for a symmetric
    positive-definite ``L`` and a positive diagonal ``D``, ``M_ffᵀ M_ff`` is spectrally close to
    ``MᵀM`` -- the rows ``M`` adds beyond ``M_ff`` are one ring of the boundary -- so its inverse
    ``M_ff⁻¹ M_ff⁻ᵀ`` preconditions ``MᵀM`` well.

    It is applied as ``B Bᵀ``, with ``B`` a fixed Chebyshev polynomial in ``M_ff`` that
    approximates its inverse over ``[a, b]``. ``b`` is ``M_ff``'s Gershgorin bound -- ``2`` when
    every weight is non-negative, more when some are negative, as clamped cotangent weights can
    be -- which keeps the polynomial positive on every eigenvalue, so ``B`` is nonsingular and
    ``B Bᵀ`` symmetric positive-definite -- what conjugate gradient needs -- whatever ``a`` is.
    ``a`` only sets how well the low-frequency end is resolved; it is taken as
    [`SQUARED_LAPLACIAN_INTERVAL`][ordito.linalg.SQUARED_LAPLACIAN_INTERVAL] over the unknown
    count, the rate at which a disc-like region's smallest eigenvalue falls. The setup is two
    copies of the matrix and one reduction for ``b``: a polynomial needs no hierarchy.

    Parameters
    ----------
    laplacian
        ``(n, n)`` symmetric positive-definite ``L``. An empty row is allowed and
        is left at zero, as it is in the system: an unknown no equation touches.
    weight_sums
        ``(n,)`` diagonal of ``D``, positive. ``M_ff = D⁻¹ L``; give ``1`` for an empty row.
    method
        How ``M_ff⁻¹`` is approximated. ``"polynomial"`` (the default) is the Chebyshev
        polynomial above, with no setup. ``"multigrid"`` applies ``V D² V`` instead, ``V`` one
        smoothed-aggregation V-cycle on ``L``
        ([`multigrid_preconditioner`][ordito.linalg.multigrid_preconditioner]'s hierarchy, its
        Jacobi sweeps scaled by each row's absolute sum so that an ``L`` far from diagonal
        dominance, as clamped cotangent weights make it, is still smoothed): it pays a hierarchy
        setup, and in exchange its iteration count grows far more slowly with ``n`` than the
        polynomial's, which grows in proportion -- the choice for a system of many thousands of
        unknowns. ``L`` must then be symmetric positive-definite. When the coarsening stalls the
        polynomial is returned instead.
    degree
        For ``method="multigrid"``, the degree of the Chebyshev iteration each V-cycle is wrapped
        in: ``C D² C`` with ``C = p(V L) V ≈ L⁻¹``, ``p`` of this degree. ``1`` is the bare
        ``V D² V``. Squaring a V-cycle squares its error on the smooth modes, so the bare form's
        iteration count still grows with ``n``; a higher degree cuts the iterations by more than
        it multiplies their cost only on large systems (hundreds of thousands of unknowns and
        more). Ignored by ``"polynomial"``. Must be positive.

    Returns
    -------
    SquaredLaplacianPreconditioner
        Hand to [`solve_spd_columns`][ordito.linalg.solve_spd_columns] as ``preconditioner=``.

    Raises
    ------
    RuntimeError
        If ``laplacian`` and ``weight_sums`` are not all on one device.
    ValueError
        If ``method`` is not ``"polynomial"`` or ``"multigrid"``, or ``degree`` is not positive.

    See Also
    --------
    [`solve_spd_columns`][ordito.linalg.solve_spd_columns]
    [`multigrid_preconditioner`][ordito.linalg.multigrid_preconditioner]

    Examples
    --------
    The biharmonic system ``L L`` of a flat grid with its boundary fixed, preconditioned by the
    square of its interior Laplacian block (``D = 1``), agrees with a direct solve:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(12, 12))
    L = od.laplacian.cotmatrix(vertices, faces, dtype=wp.float64)
    Q = od.energies.k_harmonic(L, k=2)
    mask = np.zeros(vertices.shape[0], dtype=bool)
    mask[od.boundary.longest_boundary_loop(vertices, faces).numpy()] = True
    fixed_mask = wp.array(mask, dtype=wp.bool)
    free_map, n_free = od.linalg.free_partition(fixed_mask)
    values = wp.array(vertices.numpy()[None, :, 0] ** 2, dtype=wp.float64)
    q_uu, rhs = od.linalg.assemble_interior_system(Q, fixed_mask, free_map, values, n_free)
    none = wp.zeros((0, vertices.shape[0]), dtype=wp.float64)
    l_ff, _ = od.linalg.assemble_interior_system(L, fixed_mask, free_map, none, n_free, scale=-1.0)
    ones = wp.full(n_free, 1.0, dtype=wp.float64)
    preconditioner = od.linalg.squared_laplacian_preconditioner(l_ff, ones)
    solution = wp.zeros_like(rhs)
    od.linalg.solve_spd_columns(q_uu, rhs, solution, preconditioner=preconditioner)
    direct, _, _ = od.linalg.min_quad_with_fixed(Q, fixed_mask, values, solver="direct")
    print(np.allclose(solution.numpy(), direct.numpy(), atol=1e-6))  # True
    ```
    """
    require_same_device(laplacian=laplacian.values, weight_sums=weight_sums)
    if degree < 1:
        raise ValueError(f"degree must be positive, got {degree}")
    if method == "multigrid":
        multigrid = SquaredLaplacianPreconditioner._from_multigrid(laplacian, weight_sums, degree)  # pyright: ignore[reportPrivateUsage]
        if multigrid is not None:
            return multigrid
    elif method != "polynomial":
        raise ValueError(f"method must be 'polynomial' or 'multigrid', got {method!r}")
    return SquaredLaplacianPreconditioner(laplacian, weight_sums)


# Degree of ``squared_laplacian_preconditioner``'s Chebyshev polynomial: ``degree - 1`` sparse
# steps, one launch each, per factor, and two factors per apply. The cost that matters is the total
# step count, iterations times launches per iteration, and 12 keeps it near its minimum from hole
# patches of a thousand unknowns up to regions of ten thousand.
SQUARED_LAPLACIAN_DEGREE = 12

# The polynomial's interval starts at ``SQUARED_LAPLACIAN_INTERVAL / n`` for ``n`` unknowns, capped
# at ``SQUARED_LAPLACIAN_INTERVAL_CAP`` so a tiny system still has an interval. The best lower end
# falls as ``1 / n``, like a disc-like region's smallest eigenvalue, and the iteration count is
# flat to within a few percent over a factor of three either side of it.
SQUARED_LAPLACIAN_INTERVAL = 40.0
SQUARED_LAPLACIAN_INTERVAL_CAP = 0.5

# Degree and interval of ``chebyshev_preconditioner``'s polynomial: ``degree - 1`` fused mat-vec
# launches per apply, and a lower end of ``CHEBYSHEV_INTERVAL / n`` under the same cap. Both sit
# where the solve's total launch count is flat, from a few thousand unknowns to twenty thousand and
# across the uniform and graded members of the saddle pair; a lower end several times smaller
# costs up to twice the iterations, a larger one is flat.
CHEBYSHEV_DEGREE = 12
CHEBYSHEV_INTERVAL = 80.0


class SquaredLaplacianPreconditioner:
    """
    The preconditioner a normal-equations solve is handed.

    Built by [`squared_laplacian_preconditioner`][ordito.linalg.squared_laplacian_preconditioner].

    Holds the square block ``M_ff = D⁻¹ L``, its transpose and the polynomial's coefficients, and
    binds a set of working vectors to the column layout of each solve that uses it.

    Examples
    --------
    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(8, 8))
    L = od.laplacian.cotmatrix(vertices, faces, dtype=wp.float64)
    mask = np.zeros(vertices.shape[0], dtype=bool)
    mask[od.boundary.longest_boundary_loop(vertices, faces).numpy()] = True
    fixed_mask = wp.array(mask, dtype=wp.bool)
    free_map, n_free = od.linalg.free_partition(fixed_mask)
    none = wp.zeros((0, vertices.shape[0]), dtype=wp.float64)
    l_ff, _ = od.linalg.assemble_interior_system(L, fixed_mask, free_map, none, n_free, scale=-1.0)
    ones = wp.full(n_free, 1.0, dtype=wp.float64)
    preconditioner = od.linalg.squared_laplacian_preconditioner(l_ff, ones)
    print(type(preconditioner).__name__)  # SquaredLaplacianPreconditioner
    ```
    """

    def __init__(
        self, laplacian: odt.BsrMatrix[wp.float64], weight_sums: wp.array[wp.float64]
    ) -> None:
        """Build ``M_ff`` and its transpose from ``L`` and ``D``, and fix the interval."""
        self._n = int(laplacian.nrow)
        self._device = laplacian.values.device
        # ``M_ff``'s and its transpose's values and the Gershgorin bound below come from one walk
        # of ``L``'s rows, and both take ``L``'s pattern rather than a copy of it: ``L`` is
        # symmetric, so ``M_ffᵀ = L D⁻¹`` is ``L``'s entries scaled by their columns' weights.
        scaled, scaled_t = _launch.carve(wp.float64, (laplacian.values.size,) * 2, self._device)
        bound = _launch.full(1, -math.inf, dtype=wp.float64, device=self._device)
        if self._n > 0:
            rows_per_block, blocks = kernel_reduce.spanned_blocks_1d(self._n, self._device)
            _launch.launch_tiled(
                kernel_linalg.scaled_rows_and_bound,
                dim=[blocks],
                inputs=[
                    laplacian.offsets,
                    laplacian.columns,
                    laplacian.values,
                    weight_sums,
                    wp.int32(rows_per_block),
                ],
                outputs=[scaled, scaled_t, bound],
                block_dim=TILE_1D,
                device=self._device,
            )
        self._factor = od.array.bsr_with_values(laplacian, scaled)
        self._factor_t = od.array.bsr_with_values(laplacian, scaled_t)
        # The upper end is ``M_ff``'s Gershgorin bound, ``max_i sum_j |L_ij| / D_i``, never below
        # 2. With ``D`` the diagonal of ``L`` it is exactly 2 when every weight is non-negative and
        # exceeds it when a clamped cotangent weight is negative, as on a regular grid's near-right
        # triangles; with any other ``D`` (``sqrt(M)`` for the k = 2 harmonic operator) it is
        # nowhere near 2 -- and a Chebyshev polynomial grows without bound past the end of its
        # interval, so an eigenvalue beyond a fixed 2 would be amplified rather than inverted. The
        # lower end scales with it, so the interval is the same *relative* one whatever ``D``'s
        # units: the polynomial in ``c M_ff`` is ``c`` times the one in ``M_ff``, and conjugate
        # gradient's iterates do not see a constant factor on the preconditioner.
        # The bound, the interval and the steps stay on the device (``_device_chebyshev_steps``):
        # the interval is ``[min(SQUARED_LAPLACIAN_INTERVAL / n, SQUARED_LAPLACIAN_INTERVAL_CAP) *
        # upper / 2, upper]`` with ``upper = max(bound, 2)``.
        self._steps = _device_chebyshev_steps(
            bound, self._n, SQUARED_LAPLACIAN_INTERVAL, SQUARED_LAPLACIAN_DEGREE, squared=True
        )
        self._narrowed: tuple[wp.array[wp.float32], wp.array[wp.float32]] | None = None
        self._multigrid: _SquaredMultigrid | None = None

    @classmethod
    def _from_multigrid(
        cls, laplacian: odt.BsrMatrix[wp.float64], weight_sums: wp.array[wp.float64], degree: int
    ) -> SquaredLaplacianPreconditioner | None:
        """
        Build the ``C D² C`` form: a V-cycle hierarchy on ``L``, ``D²`` and the Chebyshev degree.

        ``M_ff⁻¹ M_ff⁻ᵀ = L⁻¹ D² L⁻¹``, so with ``V ≈ L⁻¹`` one symmetric V-cycle -- its pre- and
        post-smoothing are the same l1-Jacobi sweeps -- the apply ``V D² V`` is symmetric
        positive-definite, as conjugate gradient needs. ``None`` when the coarsening stalls.

        The l1 scaling (``l1_smoother``) is what lets clamped cotangent weights through: their
        ``L`` is positive-definite but 45 % of its rows are not diagonally dominant on a scan, and
        under plain Jacobi the V-cycle was too weak to square (dragon: no convergence in 5 000
        iterations; with l1-Jacobi, 339).
        """
        hierarchy = _multigrid_hierarchy(laplacian, 0, l1_smoother=True)
        if hierarchy is None:
            return None
        self = cls.__new__(cls)
        self._n = int(laplacian.nrow)
        self._device = laplacian.values.device
        squares = _launch.empty(self._n, dtype=wp.float64, device=self._device)
        if self._n > 0:
            _launch.launch(
                kernel_cg.scaled_diagonal_apply,
                dim=self._n,
                inputs=[
                    wp.int32(self._n),
                    wp.int32(self._n),
                    weight_sums,
                    wp.float64(1.0),
                    weight_sums,
                ],
                outputs=[squares],
                device=self._device,
            )
        self._multigrid = _SquaredMultigrid(hierarchy, squares, degree)
        self._narrowed = None
        return self

    @classmethod
    def from_factors(
        cls,
        factor: odt.BsrMatrix[wp.float64],
        factor_t: odt.BsrMatrix[wp.float64],
        ratios: wp.array[wp.float64],
        narrowed: tuple[wp.array[wp.float32], wp.array[wp.float32]] | None = None,
    ) -> SquaredLaplacianPreconditioner:
        """
        Build the preconditioner from a caller-assembled ``M_ff = D⁻¹ L`` and its transpose.

        For a caller that writes the factor while assembling its system, as
        ``smoothing.smooth_region``'s normal equations do: the constructor's copy, row scaling,
        transpose and Gershgorin reduction are then work already done.

        Parameters
        ----------
        factor
            ``(n, n)`` ``D⁻¹ L``.
        factor_t
            ``(n, n)`` transpose of ``factor``. It may share ``factor``'s pattern, holding explicit
            zeros.
        ratios
            ``(n,)`` ``sum_j |L_ij| / D_i``, ``0`` for an empty row, whose maximum the
            constructor's ``scaled_rows_and_bound`` reduces as it scales.
        narrowed
            ``factor``'s and ``factor_t``'s values in ``float32``, when the caller wrote them
            too; otherwise ``narrowed()``
            casts them on first use.

        Returns
        -------
        SquaredLaplacianPreconditioner
            Hand to [`solve_spd_columns`][ordito.linalg.solve_spd_columns] as ``preconditioner=``.
        """
        self = cls.__new__(cls)
        self._n = int(factor.nrow)
        self._device = factor.values.device
        self._factor = factor
        self._factor_t = factor_t
        # The stored ratios' maximum, a ``(1,)`` device array: a preconditioner built here, or
        # refreshed by a pooled state, folds it in the walk that forms them instead.
        bound = _launch.full(1, -math.inf, dtype=wp.float64, device=ratios.device)
        if ratios.size > 0:
            _launch.launch_tiled(
                kernel_reduce.extrema_1d("max", wp.float64, wp.get_device(ratios.device)),
                dim=[kernel_reduce.blocks_1d(ratios.size)],
                inputs=[ratios, bound],
                block_dim=TILE_1D,
                device=ratios.device,
            )
        self._steps = _device_chebyshev_steps(
            bound, self._n, SQUARED_LAPLACIAN_INTERVAL, SQUARED_LAPLACIAN_DEGREE, squared=True
        )
        self._narrowed = narrowed
        self._multigrid = None
        return self

    def bind(
        self,
        n_columns: int,
        stride: int,
        free: tuple[wp.array[wp.float64], wp.array[wp.float64]] | None = None,
    ) -> _SquaredLaplacianApply | _SquaredMultigridApply:
        """
        Working vectors for ``n_columns`` blocks at column pitch ``stride``.

        ``free`` is two vectors an apply may overwrite, its destination one of them
        (``_ChebyshevApply``).
        """
        if self._multigrid is not None:
            return _SquaredMultigridApply(self._multigrid, self._n, n_columns, stride, free)
        return _SquaredLaplacianApply(self, n_columns, stride, free)

    def _is_polynomial(self) -> bool:
        """
        Whether this is the polynomial form, the one pooled states and ``_cg_one_block`` take.

        The ``V D² V`` form's hierarchy is derived from ``L`` by a whole setup, which a pooled
        state's copy-in-place ``refresh`` cannot redo, and the one-block kernel applies only the
        polynomial.
        """
        return self._multigrid is None

    def _shares_pattern(self) -> bool:
        """Whether ``Bᵀ`` is stored over ``B``'s own pattern arrays, as region solves write it."""
        return (
            self._factor_t.offsets is self._factor.offsets
            and self._factor_t.columns is self._factor.columns
        )

    def _pool_shape(self) -> tuple[object, ...]:
        """Return what a pooled solver state's copy of this must match to be rewritten in place."""
        if self._multigrid is not None:
            # Never pooled (``_is_polynomial``): the key only has to be distinct.
            return ("squared-multigrid", id(self))
        return (
            "squared",
            self._shares_pattern(),
            *(
                array.size
                for factor in (self._factor, self._factor_t)
                for array in (factor.offsets, factor.columns, factor.values)
            ),
            self._steps.size,
        )

    def _owned_copy(self) -> SquaredLaplacianPreconditioner:
        """Copy onto storage of its own, for a pooled solver state to hold and ``_assign`` to."""
        copy = SquaredLaplacianPreconditioner.__new__(SquaredLaplacianPreconditioner)
        copy._n = self._n
        copy._device = self._device
        copy._factor = _owned_copy(self._factor)
        copy._factor_t = (
            od.array.bsr_with_values(copy._factor, _launch.clone(self._factor_t.values))
            if self._shares_pattern()
            else _owned_copy(self._factor_t)
        )
        copy._steps = _launch.clone(self._steps)
        copy._narrowed = None
        copy._multigrid = None
        return copy

    def _assign(self, other: SquaredLaplacianPreconditioner) -> None:
        """Copy ``other``'s arrays into this one's, which must have ``other``'s ``_pool_shape``."""
        factors = [(self._factor, other._factor), (self._factor_t, other._factor_t)]
        for index, (mine, theirs) in enumerate(factors):
            if index == 0 or not other._shares_pattern():
                _launch.copy(mine.offsets, theirs.offsets)
                _launch.copy(mine.columns, theirs.columns)
            _launch.copy(mine.values, theirs.values)
        _launch.copy(self._steps, other._steps)
        self._narrowed = None

    def narrowed(self) -> tuple[wp.array[wp.float32], wp.array[wp.float32]]:
        """
        Return ``B``'s and ``Bᵀ``'s values in ``float32``, built once.

        What ``_cg_one_block`` applies the polynomial with: see
        ``kernels/algorithms/conjugate_gradient.one_block_precondition`` for why in ``float32``.
        """
        if self._narrowed is None:
            factor = _launch.empty(self._factor.values.size, dtype=wp.float32, device=self._device)
            factor_t = _launch.empty(
                self._factor_t.values.size, dtype=wp.float32, device=self._device
            )
            od.array.copyto(factor, self._factor.values.flatten())
            od.array.copyto(factor_t, self._factor_t.values.flatten())
            self._narrowed = (factor, factor_t)
        return self._narrowed


class _ChebyshevApply:
    """
    Working vectors for Chebyshev polynomials over the padded column blocks of one CG state.

    Shared by both polynomial preconditioners, which differ only in what they wrap the polynomial
    in: [`SquaredLaplacianPreconditioner`][ordito.linalg.SquaredLaplacianPreconditioner] applies
    two factors, ``B Bᵀ``, and ``_JacobiChebyshev`` one, after a Jacobi scaling.
    """

    def __init__(
        self,
        n: int,
        n_columns: int,
        stride: int,
        steps: wp.array[wp.vec4d],
        device: wp.DeviceLike,
        free: tuple[wp.array[wp.float64], wp.array[wp.float64]] | None = None,
    ) -> None:
        self._n = n
        self._stride = stride
        self._steps = steps
        self._device = device
        self._n_columns = n_columns
        self._dim = n_columns * n
        # The CPU device runs every step of a polynomial in one launch (``_polynomial``).
        self._serial = wp.get_device(device).is_cpu
        # Zeroed: every step writes the ``n`` live rows of a column and nothing in the pad, which
        # the conjugate-gradient state reduces over.
        self._dofs = n_columns * stride
        # The rotating iterates and the subclass's own vector (``_work``), in one allocation: two
        # iterates for the launched steps, which write over the iterate two back (``_polynomial``),
        # and three for the CPU's one-launch walk (``chebyshev_polynomial_column``). ``free`` is
        # two vectors of the caller's that an apply may overwrite, one of them the destination it
        # is handed (a conjugate-gradient state's ``w``, dead between the update and the next
        # mat-vec, and ``u``): the launched steps rotate through them instead of their own.
        dofs = self._dofs
        self._free = None if self._serial else free
        n_spare = 3 if self._serial else (0 if self._free is not None else 2)
        if dofs > 0:
            vectors = _launch.zeros((n_spare + 1) * dofs, dtype=wp.float64, device=device)
            views = [_launch.view(vectors, k * dofs, (k + 1) * dofs) for k in range(n_spare + 1)]
        else:
            views = [_launch.zeros(0, dtype=wp.float64, device=device) for _ in range(n_spare + 1)]
        self._spare = views[:n_spare]
        self._work = views[n_spare]
        # The CG state's long-row list, set by the state when this polynomial steps its matrix.
        self.long_rows: _LongRows | None = None

    def serial_operands(
        self,
    ) -> tuple[
        wp.array[wp.vec4d], wp.array[wp.float64], wp.array[wp.float64], wp.array[wp.float64]
    ]:
        """Return the steps and the three rotating iterates, for a one-launch CPU solve to walk."""
        return self._steps, self._spare[0], self._spare[1], self._spare[2]

    def _polynomial(
        self,
        factor: odt.BsrMatrix[wp.float64],
        source: wp.array[wp.float64],
        destination: wp.array[wp.float64],
        row_scale: wp.array[wp.float64] | None = None,
        long_rows: _LongRows | None = None,
    ) -> None:
        """
        ``destination = p(factor) source``, one launch per Chebyshev step (on the CPU, one).

        With ``row_scale``, ``p(diag(row_scale) factor) source`` instead, scaled inside each step.
        ``long_rows`` lists ``factor``'s long rows (``self.long_rows`` when not given).
        """
        steps = self._steps
        if self._serial:
            # The same steps and rotation, every one in a single launch of a thread a column.
            spare_0, spare_1, spare_2 = self._spare
            _launch.launch(
                kernel_mg.chebyshev_polynomial_serial,
                dim=self._n_columns,
                inputs=[
                    wp.int32(self._n),
                    wp.int32(self._stride),
                    steps,
                    factor.offsets,
                    factor.columns,
                    factor.values,
                    wp.int32(0 if row_scale is None else 1),
                    row_scale,
                    source,
                ],
                outputs=[spare_0, spare_1, spare_2, destination],
                device=self._device,
            )
            return
        # Two rotating iterates: a step reads the current one at every row of its rows' stencils and
        # the previous one at its own row only, so it may write over the previous one but never
        # over the current one or ``source``. The first two steps read ``source`` in the place of
        # the iterates no launch writes (``chebyshev_step``), so they write the two spares; every
        # later step writes over the iterate two back, and the last into ``destination``. Three
        # rotating iterates cost a vector a state more for the same steps. Step ``k`` writes spare
        # ``k % 2``, so when ``destination`` is one of the spares it takes the slot the last step
        # reads as its previous iterate, never its current one.
        previous, current = source, source
        n_steps = steps.size
        spares = list(self._spare) if self._free is None else list(self._free)
        last = n_steps - 1
        if last >= 1 and any(spare is destination for spare in spares):
            other = spares[1] if spares[0] is destination else spares[0]
            spares[last % 2], spares[(last - 1) % 2] = destination, other
        # A row's every column off one walk of it where that kernel exists and the rows are many
        # enough for the shorter walks to pay (``kernels/algorithms/multigrid``), else a thread a
        # row and column.
        rows_kernel = (
            kernel_mg.CHEBYSHEV_STEP_ROWS.get(self._n_columns)
            if self._n >= kernel_mg.CHEBYSHEV_STEP_ROWS_FROM
            else None
        )
        kernel, dim, leading = (
            (kernel_mg.chebyshev_step, self._dim, [wp.int32(self._n)])
            if rows_kernel is None
            else (rows_kernel, self._n, [])
        )
        if long_rows is None:
            long_rows = self.long_rows
        long_rows = long_rows if long_rows is not None and long_rows.active else None
        skip_long = wp.int32(0 if long_rows is None else 1)
        for index in range(n_steps):
            if index == last:
                target = destination
            elif index < 2:
                target = spares[index]
            else:
                target = previous
            _launch.launch(
                kernel,
                dim=dim,
                inputs=[
                    *leading,
                    wp.int32(self._stride),
                    skip_long,
                    steps,
                    wp.int32(index),
                    factor.offsets,
                    factor.columns,
                    factor.values,
                    wp.int32(0 if row_scale is None else 1),
                    row_scale,
                    source,
                    current,
                    previous,
                ],
                outputs=[target],
                device=self._device,
            )
            if long_rows is not None:
                _launch.launch_tiled(
                    kernel_mg.chebyshev_long_rows,
                    dim=(self._n_columns, long_rows.blocks),
                    inputs=[
                        wp.int32(self._stride),
                        wp.int32(long_rows.blocks),
                        long_rows.pieces,
                        long_rows.count,
                        steps,
                        wp.int32(index),
                        factor.offsets,
                        factor.columns,
                        factor.values,
                        wp.int32(0 if row_scale is None else 1),
                        row_scale,
                        source,
                        current,
                        previous,
                        long_rows.partials,
                        long_rows.tickets,
                    ],
                    outputs=[target],
                    block_dim=_LONG_ROW_LANES,
                    device=self._device,
                )
            previous, current = current, target


class _SquaredLaplacianApply(_ChebyshevApply):
    """``z = B Bᵀ r`` over the padded column blocks of one conjugate-gradient state."""

    def __init__(
        self,
        owner: SquaredLaplacianPreconditioner,
        n_columns: int,
        stride: int,
        free: tuple[wp.array[wp.float64], wp.array[wp.float64]] | None = None,
    ) -> None:
        super().__init__(owner._n, n_columns, stride, owner._steps, owner._device, free)  # pyright: ignore[reportPrivateUsage]
        self._owner = owner
        self._middle = self._work
        # Each factor's long rows (a hub of the Laplacian), stepped by pieces on CUDA as the CG
        # state's own matrix is (``_LongRows``); ``Bᵀ``'s pattern is ``B``'s when they share one.
        # Listed only once the state's own matrix has a long row (``list_long_rows``), which a long
        # Laplacian row implies in the squared system, so a mesh with none pays nothing.
        self._long: _LongRows | None = None
        self._long_t: _LongRows | None = None
        self._listed = False

    def list_long_rows(self) -> bool:
        """List both factors' long rows, or again; return whether either's ``active`` changed."""
        owner = self._owner
        factor, factor_t, n = owner._factor, owner._factor_t, owner._n  # pyright: ignore[reportPrivateUsage]
        if not self._listed:
            self._listed = True
            self._long = _LongRows.build(factor, n, self._n_columns, self._device, False)
            self._long_t = (
                self._long
                if owner._shares_pattern()  # pyright: ignore[reportPrivateUsage]
                else _LongRows.build(factor_t, n, self._n_columns, self._device, False)
            )
            return any(
                listing is not None and listing.active for listing in (self._long, self._long_t)
            )
        changed = False
        if self._long is not None:
            changed = self._long.relist(factor, n)
        if self._long_t is not None and self._long_t is not self._long:
            changed = self._long_t.relist(factor_t, n) or changed
        return changed

    @property
    def owner(self) -> SquaredLaplacianPreconditioner:
        """The preconditioner whose arrays the recorded polynomial reads."""
        return self._owner

    @property
    def listed(self) -> bool:
        """Whether the factors' long rows have been listed."""
        return self._listed

    def apply(self, source: wp.array[wp.float64], destination: wp.array[wp.float64]) -> None:
        """``destination = B Bᵀ source``: ``Bᵀ`` first, then ``B``."""
        owner = self._owner
        self._polynomial(owner._factor_t, source, self._middle, long_rows=self._long_t)  # pyright: ignore[reportPrivateUsage]
        self._polynomial(owner._factor, self._middle, destination, long_rows=self._long)  # pyright: ignore[reportPrivateUsage]


# l1-Jacobi sweeps per half-cycle of the squared form's V-cycle. With the carried near-nullspace
# (``_multigrid_aggregate``'s weights) the cycle is accurate enough that the Chebyshev iteration
# around it, not the sweeps, is the cheaper accuracy: lucy's top 5 % (701 k free), CUDA, at the
# best degree for each, 2 and 8 sweeps against 4: unit 1.00x and 1.21x, cotangent 1.33x and 1.14x.
_SQUARED_MULTIGRID_SWEEPS = 4

# The lower end of the interval ``[_SQUARED_MULTIGRID_LOWER, 1]`` of ``V L``'s spectrum that the
# Chebyshev iteration ``C = p(V L) V`` is built for (``squared_laplacian_preconditioner``'s
# ``degree``; a symmetric V-cycle with contracting smoothers keeps the spectrum in ``(0, 1]``).
# ``p`` is positive on all of ``(0, 1]`` whatever the lower end, so a misjudged one costs
# iterations, never definiteness. The squared form ``C D² C`` is far more sensitive to it than a
# solve with ``C`` alone: an interval reaching well below the spectrum leaves ``C``'s error large
# where ``D²`` amplifies it. Measured ``V L`` on lucy's top regions (eight sweeps): ``[0.34, 1]`` to
# ``[0.41, 1]`` cotangent, ``[0.45, 1]`` to ``[0.55, 1]`` unit. Lucy 5 % cotangent, eight sweeps,
# degree 3: 0.1 -> 498 iterations, 0.3 -> 174, 0.5 -> 148. Per weighting the best is 0.4 for
# cotangent and 0.5 for unit; this one value costs 1.02-1.07x against each.
_SQUARED_MULTIGRID_LOWER = 0.45

# Row count from which a thread-a-row V-cycle level (``kernel_mg.CYCLE_ROWS_FROM``) reads
# ``float32`` copies of its operator's, restrictor's and prolongator's values
# (``kernel_mg.CYCLE_ROWS_NARROW``, summed in ``float64``): its sweeps are bound by bytes once the
# level outgrows the L2, and the values are a third of them. The cycle is then exactly the V-cycle
# of the operator rounded once per entry -- symmetric positive-definite still, and a preconditioner
# only, so the system the conjugate-gradient iteration solves is unchanged. ``smooth_region`` on
# lucy's top regions, CUDA, against none: 0.96-0.97x at 281 k free, 0.94-0.96x at 701 k,
# 0.89-0.90x at 1.4 M and 3.5 M, the same iteration counts; at 2**19 the 281 k region lost its
# gain, and on dragon and happy_buddha (109-136 k, L2-resident) narrowing lost 1.03x.
_CYCLE_NARROW_FROM = 1 << 18


class _SquaredMultigrid(NamedTuple):
    """The ``C D² C`` form's operator side: ``L``'s V-cycle hierarchy and ``D²``."""

    hierarchy: tuple[list[_MultigridLevel], _CoarseSolve]
    squares: wp.array[wp.float64]
    degree: int


class _SquaredMultigridApply:
    """``z = C D² C r`` over the padded column blocks of one conjugate-gradient state."""

    def __init__(
        self,
        owner: _SquaredMultigrid,
        n: int,
        n_columns: int,
        stride: int,
        free: tuple[wp.array[wp.float64], wp.array[wp.float64]] | None = None,
    ) -> None:
        self._n = n
        self._stride = stride
        self._squares = owner.squares
        levels = owner.hierarchy[0]
        # The top level's operator is the caller's matrix, never a dense-assembled coarsest one.
        operator = levels[0].operator
        assert operator is not None
        self._operator = operator
        self._cycle = _MultigridCycle(
            *owner.hierarchy, n_columns=n_columns, stride=stride, sweeps=_SQUARED_MULTIGRID_SWEEPS
        )
        dofs = n_columns * stride
        self._dofs = dofs
        self._dim = n_columns * n
        device = owner.squares.device
        self._device = device
        # The intermediate vectors, zeroed once: the pad between a column's ``n`` live rows and
        # ``stride`` is never written by the cycle, the scaling or the Chebyshev steps, and the
        # cycle's top level reads its right-hand side's pad as zero (``scaled_diagonal_apply``).
        # The scaling is elementwise, so it runs in place over ``middle``; the iteration's working
        # residual is ``free[0]`` when a conjugate-gradient state lends its ``w`` (zero in its pad
        # too, and dead while an apply runs; ``_ChebyshevApply``).
        count = 3 if free is not None else 4
        if dofs > 0:
            vectors = _launch.zeros(count * dofs, dtype=wp.float64, device=device)
            views = [_launch.view(vectors, k * dofs, (k + 1) * dofs) for k in range(count)]
        else:
            views = [_launch.zeros(0, dtype=wp.float64, device=device) for _ in range(count)]
        self._middle, self._cycled, self._direction = views[:3]
        self._scaled = self._middle
        self._residual = free[0] if free is not None else views[3]
        # The iteration's coefficients, fixed by the interval and the degree: ``(momentum, step)``
        # per step, the first step's momentum unused.
        lower = _SQUARED_MULTIGRID_LOWER
        theta = (1.0 + lower) / 2.0
        delta = (1.0 - lower) / 2.0
        sigma = theta / delta
        rho = 1.0 / sigma
        self._coefficients = [(0.0, 1.0 / theta)]
        for _ in range(1, owner.degree):
            rho_next = 1.0 / (2.0 * sigma - rho)
            self._coefficients.append((rho_next * rho, 2.0 * rho_next / delta))
            rho = rho_next

    def apply(self, source: wp.array[wp.float64], destination: wp.array[wp.float64]) -> None:
        """``destination = C D² C source``: the iteration, the diagonal scaling, the iteration."""
        self._iterate(source, self._middle)
        _launch.launch(
            kernel_cg.scaled_diagonal_apply,
            dim=self._dofs,
            inputs=[
                wp.int32(self._n),
                wp.int32(self._stride),
                self._squares,
                wp.float64(1.0),
                self._middle,
            ],
            outputs=[self._scaled],
            device=self._device,
        )
        self._iterate(self._scaled, destination)

    def _iterate(self, source: wp.array[wp.float64], destination: wp.array[wp.float64]) -> None:
        """``destination = p(V L) V source``: the Chebyshev iteration for ``L z = source``."""
        if len(self._coefficients) == 1:
            # Degree one is the bare V-cycle, unscaled: ``p``'s constant only rescales the
            # preconditioner, which conjugate gradient does not see but its rounding would.
            self._cycle.apply(source, destination)
            return
        operator = self._operator
        residual = source
        for index, (momentum, step) in enumerate(self._coefficients):
            if index > 0:
                if index == 1:
                    wp.copy(self._residual, source)
                    residual = self._residual
                # ``residual -= L direction``: on a thread-a-row top level, every column off one
                # walk of a row (``out = rhs - A x``, each slot read before it is written).
                top_rows = self._cycle.top_rows
                if top_rows is not None:
                    _launch.launch(
                        top_rows[1],
                        dim=self._n,
                        inputs=[
                            wp.int32(self._stride),
                            wp.int32(0),
                            operator.offsets,
                            operator.columns,
                            self._cycle.top_values,
                            residual,
                            self._direction,
                        ],
                        outputs=[residual],
                        device=self._device,
                    )
                else:
                    _launch.launch(
                        kernel_mg.csr_matvec,
                        dim=self._dim,
                        inputs=[
                            wp.int32(self._n),
                            wp.int32(self._stride),
                            wp.int32(self._stride),
                            wp.int32(1),
                            wp.float64(-1.0),
                            operator.offsets,
                            operator.columns,
                            operator.values,
                            self._direction,
                        ],
                        outputs=[residual],
                        device=self._device,
                    )
            self._cycle.apply(residual, self._cycled)
            _launch.launch(
                kernel_mg.cycle_chebyshev_update,
                dim=self._dim,
                inputs=[
                    wp.int32(self._n),
                    wp.int32(self._stride),
                    wp.float64(momentum),
                    wp.float64(step),
                    wp.int32(1 if index == 0 else 0),
                    self._cycled,
                    self._direction,
                    destination,
                ],
                device=self._device,
            )


class _JacobiChebyshev:
    """``A``, ``D⁻¹`` and the polynomial's steps in ``D⁻¹ A``, for one operator."""

    def __init__(self, matrix: odt.BsrMatrix[wp.float64]) -> None:
        self.n = int(matrix.nrow)
        self.device = matrix.values.device
        # ``A`` itself, not a row-scaled copy: each step scales its row's product by ``D⁻¹``, which
        # is the same arithmetic without the copy -- and ``bsr_copy`` is most of what a setup would
        # otherwise cost.
        self.matrix = matrix
        # The polynomial's steps, the rows' largest ratio and ``D⁻¹`` in one allocation, filled
        # with the ``-inf`` the ratio's maximum starts from: the walk and the fit below write the
        # rest whole.
        n_steps = CHEBYSHEV_DEGREE - 1
        table = _launch.full(
            4 * n_steps + 1 + self.n, -math.inf, dtype=wp.float64, device=self.device
        )
        steps = _launch.view(table, 0, 4 * n_steps).reshape((n_steps, 4)).view(wp.vec4d)
        self.inverse_diagonal = (
            _launch.view(table, 4 * n_steps + 1, 4 * n_steps + 1 + self.n)
            if self.n > 0
            else _launch.empty(0, dtype=wp.float64, device=self.device)
        )
        # The rows' largest ratio, folded in the walk that writes ``D⁻¹`` (``_dominance_bound``).
        # Kept for ``refit``: the fit leaves it at ``-inf``, and a pooled state's ``refresh``
        # commits the refreshed rows' maximum into it.
        self.bound = _dominance_bound(
            matrix, self.inverse_diagonal, bound=_launch.view(table, 4 * n_steps, 4 * n_steps + 1)
        )
        # Gershgorin's discs for ``D⁻¹ A`` are centred on 1 with radius ``r_i = sum_j |A_ij| /
        # |A_ii|``, whatever the diagonal's sign. ``1 + max r`` bounds the spectrum from above, and
        # a polynomial fitted short of it changes sign past its end, as a clamped negative
        # cotangent weight takes a regular grid's spectrum past 2. A diagonally dominant operator
        # (a heat system's mass-plus-stiffness) also has ``1 - max r`` as a lower bound, which is
        # far tighter than the ``1 / n`` scale a Laplacian's smallest eigenvalue falls at.
        # The radius is floored so that a diagonal operator still has an interval to fit.
        # So the interval is ``[max(min(CHEBYSHEV_INTERVAL / n, SQUARED_LAPLACIAN_INTERVAL_CAP),
        # 1 - r), 1 + r]`` with ``r = max(max_i r_i, 1e-3)``, computed on the device
        # (``_device_chebyshev_steps``).
        self.steps = _device_chebyshev_steps(
            self.bound, self.n, CHEBYSHEV_INTERVAL, CHEBYSHEV_DEGREE, squared=False, out=steps
        )

    def refit(self) -> None:
        """Refit the steps, in place, to ``bound`` as a pooled state's ``refresh`` rewrote it."""
        _device_chebyshev_steps(
            self.bound, self.n, CHEBYSHEV_INTERVAL, CHEBYSHEV_DEGREE, squared=False, out=self.steps
        )

    def bind(
        self,
        n_columns: int,
        stride: int,
        free: tuple[wp.array[wp.float64], wp.array[wp.float64]] | None = None,
    ) -> _JacobiChebyshevApply:
        """
        Working vectors for ``n_columns`` blocks at column pitch ``stride``.

        ``free`` is two vectors an apply may overwrite, its destination one of them
        (``_ChebyshevApply``).
        """
        return _JacobiChebyshevApply(self, n_columns, stride, free)


def _dominance_bound(
    matrix: odt.BsrMatrix[wp.float64],
    inverse_diagonal: wp.array[wp.float64] | None = None,
    *,
    bound: wp.array[wp.float64] | None = None,
) -> wp.array[wp.float64]:
    """
    Reduce the rows' largest Gershgorin ratio into a ``(1,)`` device array.

    ``kernels/linalg.jacobi_dominance_bound``'s launch, shared by the multigrid gate and the
    Jacobi-Chebyshev setup, which also takes the Jacobi scaling from the same walk into
    ``inverse_diagonal``. ``bound``, when given, is a ``(1,)`` buffer holding ``-inf`` that the
    maximum is committed into instead of a new one.
    """
    n_rows = int(matrix.nrow)
    device = matrix.values.device
    if bound is None:
        bound = _launch.full(1, -math.inf, dtype=wp.float64, device=device)
    if n_rows > 0:
        rows_per_block, blocks = kernel_reduce.spanned_blocks_1d(n_rows, device)
        _launch.launch_tiled(
            kernel_linalg.JACOBI_DOMINANCE_BOUND[wp.float64],
            dim=[blocks],
            # ``nnz`` is a stale capacity, but ``offsets``/``columns``/``values`` are indexed
            # through the row offsets here rather than sliced by it, so no count is read off the
            # matrix.
            inputs=[
                matrix.offsets,
                matrix.columns,
                matrix.values,
                wp.int32(0 if inverse_diagonal is None else 1),
                wp.int32(rows_per_block),
            ],
            outputs=[inverse_diagonal, bound],
            block_dim=TILE_1D,
            device=device,
        )
    return bound


class _JacobiChebyshevApply(_ChebyshevApply):
    """``z = p(D⁻¹ A) D⁻¹ r`` over the padded column blocks of one conjugate-gradient state."""

    def __init__(
        self,
        owner: _JacobiChebyshev,
        n_columns: int,
        stride: int,
        free: tuple[wp.array[wp.float64], wp.array[wp.float64]] | None = None,
    ) -> None:
        super().__init__(owner.n, n_columns, stride, owner.steps, owner.device, free)
        self._owner = owner
        self._scaled = self._work

    @property
    def owner(self) -> _JacobiChebyshev:
        """The operator-side half, which a pooled state's ``refresh`` rewrites."""
        return self._owner

    @property
    def inverse_diagonal(self) -> wp.array[wp.float64]:
        """``D⁻¹``, length ``n``: what a caller writing ``scaled`` itself applies."""
        return self._owner.inverse_diagonal

    @property
    def scaled(self) -> wp.array[wp.float64]:
        """The polynomial's input, ``D⁻¹ source``, which ``apply_scaled`` reads."""
        return self._scaled

    def apply_scaled(self, destination: wp.array[wp.float64]) -> None:
        """``destination = p(D⁻¹ A) scaled``, for a caller that has already written ``scaled``."""
        self._polynomial(
            self._owner.matrix, self._scaled, destination, row_scale=self._owner.inverse_diagonal
        )

    def apply(self, source: wp.array[wp.float64], destination: wp.array[wp.float64]) -> None:
        """``destination = p(D⁻¹ A) D⁻¹ source``: the Jacobi scaling, then the polynomial."""
        _launch.launch(
            kernel_cg.scaled_diagonal_apply,
            dim=self._dofs,
            inputs=[
                wp.int32(self._n),
                wp.int32(self._stride),
                self._owner.inverse_diagonal,
                wp.float64(1.0),
                source,
                self._scaled,
            ],
            device=self._device,
        )
        self.apply_scaled(destination)


def _device_chebyshev_steps(
    bound: wp.array[wp.float64],
    n: int,
    interval: float,
    degree: int,
    *,
    squared: bool,
    out: wp.array[wp.vec4d] | None = None,
) -> wp.array[wp.vec4d]:
    """
    Fit a degree-``degree`` Chebyshev semi-iteration's steps on the device.

    ``bound`` is the ``(1,)`` device maximum of the ``n`` rows' Gershgorin quantity;
    ``kernels/linalg.chebyshev_steps`` fits the interval to it and writes one ``(scale,
    previous_scale, momentum, step)`` per launch of the polynomial, so building a preconditioner
    reads nothing back. ``squared`` picks the squared-Laplacian interval over the Jacobi-Chebyshev
    one; see that kernel for both. ``out``, when given, is written in place of a new array.
    """
    device = bound.device
    steps = _launch.empty(degree - 1, dtype=wp.vec4d, device=device) if out is None else out
    _launch.launch(
        kernel_linalg.chebyshev_steps,
        dim=1,
        inputs=[
            bound,
            wp.int32(n),
            wp.int32(1 if squared else 0),
            wp.float64(interval),
            wp.float64(SQUARED_LAPLACIAN_INTERVAL_CAP),
        ],
        outputs=[steps],
        device=device,
    )
    return steps


# ---------------------------------------------------------------------------
# Smoothed-aggregation multigrid preconditioner
# ---------------------------------------------------------------------------

# Rows below which a level is solved exactly instead of coarsened further. The coarse solve is a
# dense pseudo-inverse factored on the host, so this is also the size of that factorization.
#
# The last level is expensive twice over: it costs a level's setup (one aggregation, one power
# iteration, a prolongator and the two key-assembled Galerkin products) and then a smoothing
# sweep, a restriction and a prolongation in *every* cycle, where solving that level densely
# instead is one matvec. 384 keeps headroom under ``_MULTIGRID_MAX_DENSE`` and the host ``pinv``
# that guard sizes.
_MULTIGRID_MAX_COARSE = 384

# Hard cap on the hierarchy depth, and on the dense coarse solve. Coarsening stops early whenever a
# level fails to shrink by ``1 - _MULTIGRID_MIN_COARSENING``, which is what happens once a level is
# mostly isolated rows -- the least-squares operators here can carry a fair number of them.
_MULTIGRID_MAX_LEVELS = 12
_MULTIGRID_MIN_COARSENING = 0.9
_MULTIGRID_MAX_DENSE = 512

# Damped-Jacobi sweeps per level per half-cycle, and the damping as a multiple of ``1 / rho`` where
# ``rho`` is the spectral radius of ``D^-1 A``. 4/3 is the classical smoothed-aggregation choice and
# is used both for the smoother and for the prolongation smoother.
#
# Two sweeps is close to the fewest cycles needed for the fastest solve across the systems this
# hierarchy is built for; more sweeps reduce the iteration count further but at a cost per cycle
# that offsets the gain, so the curve in solve time is fairly flat around this value.
#
# A Chebyshev smoother was built to try to do better and is refuted -- do not rebuild it. A
# polynomial smoother of the same degree looked attractive on a synthetic system but did not
# transfer to the real ones this hierarchy solves: a solve cycle here is launch-bound rather than
# flop-bound, and a Chebyshev step costs more launches per iteration than a Jacobi sweep, so trading
# launches for a modest iteration-count reduction is the wrong side of this cost model. No single
# Chebyshev degree and interval was best across every system tried, either.
_MULTIGRID_SWEEPS = 2
_MULTIGRID_JACOBI_FACTOR = 4.0 / 3.0

# Power iterations for that spectral radius, and the round cap for the aggregation's independent
# set. The power iteration is unnormalized -- ``rho`` is recovered from the growth over all the
# steps -- so it costs one mat-vec and one elementwise pass per step, and two inner products. Eight
# rather than fifteen: the extra steps move the iteration count negligibly at real setup cost.
_MULTIGRID_POWER_STEPS = 8
_MULTIGRID_MIS_ROUNDS = 32

# Rounds of the independent set issued before the host first reads its undecided count, and between
# later reads, on CUDA. A round after the set is complete changes nothing (every node is decided and
# keeps its state and flag), so reading less often only costs the idle rounds after the last
# decision, where each read drains the queue. The benchmark operators' levels (cotangent and heat
# systems, ``sphere_small`` to ``dragon``) decide in 5-12 rounds, most in 6-10: reading after round
# 7 and every second round after it reads 1-3 times a level instead of 5-12, for at most one idle
# round past the seventh (two below it). The CPU, whose read is free and whose idle round is not,
# reads every round.
_MULTIGRID_MIS_FIRST_CHECK = 7
_MULTIGRID_MIS_CHECK_EVERY = 2

# Strength-of-connection threshold for the aggregation: an off-diagonal counts as an edge only when
# ``|A_ij| >= theta sqrt(A_ii A_jj)``. ``0.0`` keeps every off-diagonal, which is the aggregation
# this package shipped first and is bit-exactly what a zero threshold reduces to.
#
# A larger threshold removes weak edges from the strength graph, so aggregates are smaller and the
# hierarchy can grow a level -- each of which costs real setup -- while the iteration count falls.
# ``0.05`` sits in a basin where that trade is favourable on the systems that reach the hierarchy
# today: it buys enough of a fall in iteration count to pay back the extra setup, without pushing
# the coarsening into the range where it stalls (which, at a large enough threshold, leaves a level
# unable to coarsen at all and a caller silently falling back to a plain Jacobi preconditioner). The
# optimum is flat rather than sharp, so this should be moved only on evidence spanning multiple
# systems and both the setup and the solve, not a single system's clock.
_MULTIGRID_THETA = 0.05

# Triplet budget of one Galerkin-product assembly, as a multiple of the operator's stored entries
# plus rows, and an absolute cap that keeps the ``int32`` scan of the counts clear of overflow. The
# well-coarsened levels this hierarchy builds by default emit 1-3x their operator's size; a level
# whose coarsening stalled goes nearly dense and the per-row products become quadratic in the row
# length (a billion triplets on ``icosphere(6)`` at ``theta = 0.2``), so such a level falls back to
# ``bsr_mm``, whose memory follows its output.
_MULTIGRID_TRIPLET_FACTOR = 16
_MULTIGRID_TRIPLET_CAP = 1 << 30

# Largest ``rows x coarse columns`` of a Galerkin product the ``bsr_mm`` fallback takes: one that
# bounds even a dense output. Past it the hierarchy ends at the level instead
# (``_multigrid_galerkin`` returns ``None``). The fallback serves a small level gone nearly dense;
# on a large one the product is too large for it as well -- lucy with half its unknowns pinned at
# random, a 661 696-row level over 353 672 aggregates, 836 M triplets: ``bsr_mm`` faulted (CUDA
# error 700) or asked for 4.3 GB and left the context unusable.
_MULTIGRID_DENSE_OUTPUT_CAP = 1 << 28

# Coarse rows from which ``P^T (A P)`` is summed a row a thread (``_common.summed_rows``): below, a
# launch lasts as long as its longest row, a chain of hundreds of dependent loads, where the
# keys of a product this small sort in as little.
_MULTIGRID_ROW_PRODUCT_ROWS = 1 << 11

# Stored entries a row up to which a level's products are summed a row a thread at all: the levels
# of a hierarchy that coarsens well hold up to 71, one that has gone nearly dense hundreds.
_MULTIGRID_ROW_ENTRIES = 128

# Rows above which the coarsest level is not densified for its pseudo-inverse: the hierarchy has no
# usable bottom and the caller takes Jacobi (``_multigrid_hierarchy`` returns ``None``). The dense
# inverse covers at most ``_MULTIGRID_MAX_DENSE`` active rows anyway; a level many times that ends
# the hierarchy only when its coarsening stalled or its product was refused, and densifying it
# would cost ``rows**2`` host memory first.
_MULTIGRID_MAX_DENSIFIED = 4096


class _MultigridLevel:
    """One level of the hierarchy: its operator, its smoother, and its link to the next."""

    __slots__ = (
        "ax",
        "b",
        "dim",
        "inverse_diagonal",
        "matvec_dim",
        "n",
        "narrow",
        "operator",
        "per_row",
        "prolong_dim",
        "prolongator",
        "r",
        "restrict_dim",
        "restrictor",
        "rows",
        "spare",
        "stride",
        "x",
    )

    def __init__(self, operator: odt.BsrMatrix[wp.float64] | None, n: int | None = None) -> None:
        # ``None`` for a coarsest level assembled straight into its dense matrix
        # (``_multigrid_galerkin``), which nothing multiplies by: the cycle solves it densely.
        self.operator = operator
        self.n = int(operator.nrow) if operator is not None else int(cast("int", n))
        self.prolongator: odt.BsrMatrix[wp.float64] | None = None
        self.restrictor: odt.BsrMatrix[wp.float64] | None = None
        # ``omega D^-1``, the smoother's damping folded in (``_multigrid_damped_diagonal``).
        self.inverse_diagonal: wp.array[wp.float64] | None = None
        # The thread-a-row kernels (``kernel_mg.CYCLE_ROWS``) a cycle runs this level with, and the
        # second buffer of its iterate's pair, which they ping-pong; ``None`` on the slot form.
        self.rows: tuple[wp.Kernel, wp.Kernel, wp.Kernel] | None = None
        # Whether ``rows`` are the thread-a-row kernels, rather than their thread-a-slot siblings
        # (``kernel_mg.CYCLE_SLOTS``).
        self.per_row = False
        self.spare: wp.array[wp.float64] | None = None
        # ``float32`` copies of the operator's, the restrictor's and the prolongator's values that
        # the thread-a-row kernels read, made once by the first cycle over the level.
        self.narrow: tuple[wp.array[Any], wp.array[Any], wp.array[Any]] | None = None


def _multigrid_hierarchy(
    matrix: odt.BsrMatrix[wp.float64], seed: int, *, l1_smoother: bool = True
) -> tuple[list[_MultigridLevel], _CoarseSolve] | None:
    """
    Coarsen ``matrix`` until a level is small enough to invert densely.

    ``l1_smoother`` scales every level's Jacobi smoother and prolongator by its rows' absolute sums
    rather than their diagonal (``kernels/algorithms/multigrid.mis_level_setup``).

    ``None`` when no usable hierarchy exists -- the coarsening stalled above the dense cap -- which
    is the one case [`multigrid_preconditioner`][ordito.linalg.multigrid_preconditioner] hands back
    a Jacobi preconditioner instead.
    """
    levels: list[_MultigridLevel] = []
    operator = matrix
    # The level operator's stored entry count when the host holds it: every coarse operator but the
    # coarsest leaves ``_multigrid_galerkin`` with its ``nnz`` synced, the caller's may carry a
    # stale one.
    stored: int | None = None
    # The coarsest operator as a host matrix, when its assembly formed it densely.
    coarse_dense: npt.NDArray[np.float64] | None = None
    # How many finest rows each row of the level stands for (``_multigrid_aggregate``); ``None`` on
    # the finest level.
    weights: wp.array[wp.int32] | None = None
    while True:
        level = _MultigridLevel(operator)
        levels.append(level)
        if level.n <= _MULTIGRID_MAX_COARSE or len(levels) >= _MULTIGRID_MAX_LEVELS:
            break
        # The diagonal, read by the aggregation's strength test (``sqrt(|A_ii|)``) and the smoother
        # (``1 / A_ii``), and the power iteration's first step are formed by the aggregation's own
        # setup launch.
        aggregation = _multigrid_aggregate(operator, seed, l1_smoother, weights)
        n_aggregates = aggregation.n_aggregates
        # Every row isolated (``kernel_mg.mis_level_setup``) leaves no coarse level to build: the
        # level is diagonal, which the smoother solves, so it ends the hierarchy as a stall does.
        if n_aggregates == 0 or n_aggregates >= _MULTIGRID_MIN_COARSENING * level.n:
            break
        # ``omega D^-1``, the damping already folded in, so the smoother and the prolongator read
        # one scaled diagonal and no level reads its spectral radius back to the host.
        level.inverse_diagonal = _multigrid_damped_diagonal(
            operator, aggregation.diagonal, aggregation.power, aggregation.spare
        )
        level.prolongator = _multigrid_prolongator(
            operator,
            aggregation.label,
            aggregation.sizes,
            n_aggregates,
            level.inverse_diagonal,
            stored,
            weights,
        )
        # The finest rows each aggregate stands for: the next level's weights.
        weights = aggregation.sizes
        level.restrictor = od.array.csr_transpose(level.prolongator)
        # The next level is the coarsest when it is small enough or the depth cap stops it: its
        # operator reaches only the dense inverse, which reads its stored count off the offsets it
        # reads whole, so its ``nnz`` is left unsynced.
        coarsest = n_aggregates <= _MULTIGRID_MAX_COARSE or len(levels) + 1 >= _MULTIGRID_MAX_LEVELS
        coarse = _multigrid_galerkin(
            operator,
            level.prolongator,
            level.restrictor,
            aggregation.starts,
            synced=not coarsest,
            dense=coarsest and not is_deterministic(),
        )
        if coarse is None:
            # The product was refused: this level is the coarsest, with no transfer below it.
            level.prolongator = level.restrictor = None
            break
        if isinstance(coarse, np.ndarray):
            levels.append(_MultigridLevel(None, n_aggregates))
            coarse_dense = coarse
            break
        operator = coarse
        stored = None if coarsest else int(operator.nnz)
    if coarse_dense is None:
        last = levels[-1].operator
        assert last is not None
        if int(last.nrow) > _MULTIGRID_MAX_DENSIFIED:
            return None
        coarse_dense = _csr_to_dense(last)
    coarse_inverse = _multigrid_dense_inverse(coarse_dense, matrix.device)
    if coarse_inverse is None:
        return None
    return levels, coarse_inverse


class _Aggregation(NamedTuple):
    """One level's aggregation (``_multigrid_aggregate``), and the scratch its later steps reuse."""

    diagonal: wp.array[wp.float64]
    """``(n,)`` the operator's diagonal, which the setup launch extracts for the strength test."""
    power: wp.array[wp.float64]
    """``(n,)`` the first step of the smoother's power iteration (``_multigrid_damped_diagonal``),
    which needs only the row and so rides on the same launch."""
    spare: wp.array[wp.float64]
    """``(n,)`` scratch for the power iteration's other iterate."""
    label: wp.array[wp.int32]
    """``(n,)`` each row's aggregate."""
    sizes: wp.array[wp.int32]
    """``(n_aggregates,)`` each aggregate's finest-level row count, summed by the spread's final
    hop: the next level's ``weights``."""
    n_aggregates: int
    starts: wp.array[wp.int64]
    """``(n + 1,)`` scratch, spent by the independent set: the level's Galerkin assemblies count
    and scan their contributions in it (``_row_key_assembly``)."""


def _multigrid_aggregate(
    matrix: odt.BsrMatrix[wp.float64],
    seed: int,
    l1_smoother: bool = False,
    weights: wp.array[wp.int32] | None = None,
) -> _Aggregation:
    """
    Aggregate label per row, from a distance-2 maximal independent set on the off-diagonal graph.

    Each kind of per-row buffer the level needs is cut from one allocation: the ``float64`` and
    the ``int32`` ones (none outlives the level's setup but ``power``, which becomes the damped
    diagonal and so has its own), and the propagation keys, which become ``starts``.

    The selection is the randomized-priority pattern ``sample.dart_select_minima`` runs, lifted to
    distance 2 by propagating the packed ``(state, priority, index)`` maximum over one-hop
    neighbours *twice* per round -- so no squared graph is built. Roots then spread their label two
    hops, which tiles the graph because the MIS keeps them at least three hops apart.

    Both walks are over the operator's **strong** off-diagonal graph
    (``|A_ij| >= _MULTIGRID_THETA sqrt(A_ii A_jj)``), tested per edge rather than materialized, so
    that a level pays no extra allocation for the filter and ``theta = 0`` is bit-exactly the
    unfiltered aggregation.

    ``weights`` holds how many finest-level rows each row stands for (the previous level's
    ``sizes``), ``None`` on the finest level, where each stands for itself; ``sizes`` sums them.
    """
    device = matrix.device
    n = int(matrix.nrow)
    offsets, columns, values = matrix.offsets, matrix.columns, matrix.values
    theta = wp.float64(_MULTIGRID_THETA)
    # The diagonal; ``sqrt(|A_ii|)`` per row, so the strength test below is a product rather than
    # a square root per edge, read by both walks; the priority order; the undecided start state;
    # and the power iteration's first step -- one launch.
    floats = _launch.empty(3 * n, dtype=wp.float64, device=device)
    diagonal, scaled_diagonal, spare = (_launch.view(floats, k * n, (k + 1) * n) for k in range(3))
    ints = _launch.empty(4 * n + 2, dtype=wp.int32, device=device)
    state, next_state, flags, label = (_launch.view(ints, k * n, (k + 1) * n) for k in range(4))
    # The undecided count (cleared by every round's first launch) and the roots so far (cleared
    # by the setup launch), read together.
    counts = _launch.view(ints, 4 * n, 4 * n + 2)
    priority = _launch.empty(n, dtype=wp.uint32, device=device)
    power = _launch.empty(n, dtype=wp.float64, device=device)
    _launch.launch_tiled(
        kernel_mg.mis_level_setup,
        dim=_mg_row_blocks(n),
        inputs=[wp.int32(seed), wp.int32(l1_smoother), offsets, columns, values],
        outputs=[diagonal, scaled_diagonal, priority, state, flags, power, counts],
        block_dim=int(kernel_mg.MG_ROWS_PER_BLOCK),
        device=device,
    )
    starts = _launch.empty(n + 1, dtype=wp.int64, device=device)
    key = _launch.view(starts, 0, n)
    # ``flags`` holds every node's root flag, written by the round that decides it (and every
    # round it is still undecided), so the scan below needs no map over the final state.
    first_check, check_every = (
        (_MULTIGRID_MIS_FIRST_CHECK, _MULTIGRID_MIS_CHECK_EVERY) if device.is_cuda else (1, 1)
    )
    undecided = roots = None
    for round_index in range(1, _MULTIGRID_MIS_ROUNDS + 1):
        # Two launches a round: the first hop forms every key from the state as it reads it, the
        # second hop decides as it reduces.
        _launch.launch_tiled(
            kernel_mg.mis_propagate_states,
            dim=_mg_row_blocks(n),
            inputs=[state, priority, offsets, columns, values, scaled_diagonal, theta],
            outputs=[key, counts],
            block_dim=int(kernel_mg.MG_ROWS_PER_BLOCK),
            device=device,
        )
        _launch.launch_tiled(
            kernel_mg.mis_propagate_decide,
            dim=_mg_row_blocks(n),
            inputs=[key, priority, offsets, columns, values, scaled_diagonal, theta, state],
            outputs=[next_state, flags, counts],
            block_dim=int(kernel_mg.MG_ROWS_PER_BLOCK),
            device=device,
        )
        state, next_state = next_state, state
        # An 8-byte read every few rounds (``_MULTIGRID_MIS_CHECK_EVERY``), and the last round
        # read whatever the schedule: the loop cannot be a device-side one because the *number of
        # aggregates* sizes every buffer downstream.
        last = round_index == _MULTIGRID_MIS_ROUNDS
        if not last and (round_index < first_check or (round_index - first_check) % check_every):
            continue
        undecided, roots = read_values(counts, 0, 2)
        if undecided == 0 or last:
            break
    # Every node not excluded claims an aggregate: the roots and any node the round cap left
    # undecided, which is what the flags' scan below numbers.
    assert undecided is not None
    assert roots is not None
    n_aggregates = int(roots) + int(undecided)

    # The root flags are scanned in place: only their scan is read from here on.
    scan_pos = flags
    _launch.array_scan(flags, scan_pos, inclusive=True)

    # Two hops of the spread. The first reads each label straight from ``(state, scan_pos)`` (its
    # ``label`` argument is not read); the second reads the first's output.
    strong_graph = [offsets, columns, values, scaled_diagonal, theta, weights]
    # ``next_state`` is the loop's spent ping-pong buffer, free to hold the first hop.
    hop = next_state
    _launch.launch(
        kernel_mg.spread_aggregate_labels,
        dim=n,
        inputs=[hop, state, scan_pos, wp.int32(1), *strong_graph],
        outputs=[hop, None],
        device=device,
    )
    sizes = _launch.zeros(n_aggregates, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_mg.spread_aggregate_labels,
        dim=n,
        inputs=[hop, state, scan_pos, wp.int32(0), *strong_graph],
        outputs=[label, sizes],
        device=device,
    )
    return _Aggregation(diagonal, power, spare, label, sizes, n_aggregates, starts)


def _multigrid_damped_diagonal(
    matrix: odt.BsrMatrix[wp.float64],
    diagonal: wp.array[wp.float64],
    first_step: wp.array[wp.float64],
    spare: wp.array[wp.float64],
) -> wp.array[wp.float64]:
    """
    ``omega D^-1``, with ``omega = 4/3 / rho`` and ``rho`` the spectral radius of ``D^-1 A``.

    ``diagonal`` is ``matrix``'s own; ``D^-1`` is ``array.inverse_or_one`` of it, which the kernels
    apply as they read it. ``first_step`` is the power iteration's first iterate, ``D^-1 A s`` of
    the sign vector, which the aggregation's setup launch forms (``_multigrid_aggregate``); this
    buffer is spent by the iteration, and ``spare`` is scratch of its length for the other iterate.

    ``rho`` comes from an unnormalized power iteration. Normalizing every step would cost a host
    readback per step; leaving the iterate to grow and taking the geometric mean of the growth over
    all the steps costs none at all, because the start vector is a sign vector whose squared norm is
    exactly ``n`` and the growth is folded into the diagonal on the device
    (``kernels/algorithms/multigrid.damped_inverse_diagonal``). ``rho`` is around 3 here, so eight
    steps grow the vector by about ``3 ** 8`` and ``float64`` has room to spare. The estimate
    approaches ``rho`` from below, which is the safe side: it makes the damping *smaller* than the
    stability limit rather than larger.

    Everything about the arithmetic here is chosen against the launch count, because the hierarchy
    build is launch-bound. A step is one fused ``power_step`` launch rather than a ``bsr_mv`` plus
    an elementwise scale, and the two buffers are ping-ponged rather than updated in place, which is
    what allows the single kernel. The first step draws the sign vector as it reads it.
    """
    device = matrix.device
    n = int(matrix.nrow)
    x = first_step
    y = spare
    for _ in range(1, _MULTIGRID_POWER_STEPS - 1):
        _launch.launch_tiled(
            kernel_mg.power_step,
            dim=_mg_row_blocks(n),
            inputs=[
                diagonal,
                matrix.offsets,
                matrix.columns,
                matrix.values,
                x,
                wp.int32(kernel_mg.MG_ROWS_PER_BLOCK),
            ],
            outputs=[y, None],
            block_dim=int(kernel_mg.MG_ROWS_PER_BLOCK),
            device=device,
        )
        x, y = y, x
    # How much the iterate grew over ``K`` steps of ``D^-1 A`` is ``rho ** K`` to the accuracy this
    # needs, and it stays on the device. The start is exact: every entry of a sign vector is +-1,
    # so its squared norm is exactly n. The last step stores each block's share of the squared norm
    # in its own slot; past ``4 * ITEMS_PER_BLOCK_1D`` of them they are folded in a fixed tree,
    # and ``damped_inverse_diagonal`` folds the rest in every block, so the total is the same
    # number on every run with no inner-product pass of its own.
    blocks = -(-n // int(kernel_mg.POWER_ROWS_PER_BLOCK))
    partials = _launch.empty(blocks, dtype=wp.float64, device=device)
    _launch.launch_tiled(
        kernel_mg.power_step,
        dim=[blocks],
        inputs=[
            diagonal,
            matrix.offsets,
            matrix.columns,
            matrix.values,
            x,
            wp.int32(kernel_mg.POWER_ROWS_PER_BLOCK),
        ],
        outputs=[y, partials],
        block_dim=TILE_1D,
        device=device,
    )
    while partials.size > 4 * kernel_reduce.ITEMS_PER_BLOCK_1D:
        folded = _launch.empty(
            kernel_reduce.blocks_1d(partials.size), dtype=wp.float64, device=device
        )
        _launch.launch_tiled(
            kernel_reduce.SUM1D_PARTIALS[wp.float64],
            dim=[folded.size],
            inputs=[partials, folded],
            block_dim=TILE_1D,
            device=device,
        )
        partials = folded
    # The last step read ``x`` and wrote ``y``, so ``x`` is free to hold the result.
    damped = x
    _launch.launch_tiled(
        kernel_mg.damped_inverse_diagonal,
        dim=[blocks],
        inputs=[
            partials,
            wp.float64(n),
            wp.float64(1.0 / _MULTIGRID_POWER_STEPS),
            wp.float64(_MULTIGRID_JACOBI_FACTOR),
            diagonal,
        ],
        outputs=[damped],
        block_dim=TILE_1D,
        device=device,
    )
    return damped


def _multigrid_prolongator(
    matrix: odt.BsrMatrix[wp.float64],
    label: wp.array[wp.int32],
    sizes: wp.array[wp.int32],
    n_aggregates: int,
    damped_inverse_diagonal: wp.array[wp.float64],
    stored: int | None,
    weights: wp.array[wp.int32] | None = None,
) -> odt.BsrMatrix[wp.float64]:
    """
    Smoothed prolongator ``(I - omega D^-1 A) P0``, given ``omega D^-1``, for ``P0``.

    ``P0`` has one entry a row, so the product is ``A``'s entries moved to their column's
    aggregate and summed, plus the identity's: a row a thread (``_common.summed_rows``), or
    where that hands it back one keyed contribution an entry and one assembly
    (``kernels/algorithms/multigrid.smoothed_prolongator_keys``).
    Entries that sum to exactly zero are pruned. ``stored`` is ``matrix``'s stored entry count
    when the caller knows it, else ``None``. ``P0`` interpolates the near-nullspace vector
    ``sqrt(weights)`` (``_multigrid_aggregate``), the constant on the finest level (``None``).
    """
    device = matrix.device
    n = int(matrix.nrow)
    terms = kernel_rows.ProlongatorTerms()
    terms.offsets = matrix.offsets
    terms.columns = matrix.columns
    terms.values = matrix.values
    terms.label = label
    terms.sizes = sizes
    terms.weights = weights
    terms.damped_inverse_diagonal = damped_inverse_diagonal
    summed = None
    if int(matrix.nnz) <= _MULTIGRID_ROW_ENTRIES * n:
        summed = summed_rows(
            kernel_rows.PROLONGATOR,
            kernel_rows.ROW_SLOTS[0],
            terms,
            n,
            n_aggregates,
            int(matrix.nnz) // 2 + n,
            _MULTIGRID_TRIPLET_CAP,
            device,
        )
    if summed is not None:
        return summed
    # The stored count, not ``matrix.nnz``: that field is a capacity after a triplet build, and the
    # contributions are laid out at the slots the entries occupy. Read back unless the caller
    # holds it.
    if stored is None:
        stored = int(read_scalar(matrix.offsets, n))
    count = stored + n
    keys, order = od.array.csr_key_buffers(count, device)
    values = _launch.empty(count, dtype=wp.float64, device=device)
    _launch.launch_tiled(
        kernel_mg.smoothed_prolongator_keys,
        dim=_mg_row_blocks(n),
        inputs=[
            matrix.offsets,
            matrix.columns,
            matrix.values,
            label,
            sizes,
            weights,
            damped_inverse_diagonal,
            wp.int32(n_aggregates),
        ],
        outputs=[keys, order, values],
        block_dim=int(kernel_mg.MG_ROWS_PER_BLOCK),
        device=device,
    )
    return _synced(
        od.array.csr_from_coo_keys(n, n_aggregates, keys, order, values, prune_numerical_zeros=True)
    )


def _multigrid_galerkin(
    matrix: odt.BsrMatrix[wp.float64],
    prolongator: odt.BsrMatrix[wp.float64],
    restrictor: odt.BsrMatrix[wp.float64],
    starts: wp.array[wp.int64],
    *,
    synced: bool,
    dense: bool = False,
) -> odt.BsrMatrix[wp.float64] | npt.NDArray[np.float64] | None:
    """
    Form the coarse operator ``P^T A P``, with its exactly-zero entries pruned.

    ``None`` when the product is past its key budget and too large for the ``bsr_mm`` fallback
    (``_MULTIGRID_DENSE_OUTPUT_CAP``): the caller ends the hierarchy at this level.

    Its ``nnz`` is synced when ``synced``; otherwise that field may be a capacity (the key
    assembly's contribution count), for a consumer reading only the offsets. ``starts`` is
    ``(n + 1,)`` ``int64`` scratch both assemblies count in, one after the other.

    With ``dense``, for the coarsest level under the deterministic setting's off mode, a product
    that fits its key budget is followed by ``P^T (A P)`` added by atomics into a dense device
    matrix (``kernels/algorithms/multigrid.galerkin_dense``), returned on the host for the dense
    inverse with no CSR in between. Measured on 18 coarsest levels (``icosphere(4)`` to ``(8)``,
    dragon, happy_buddha; heat and Poisson operators): 0.53-0.70x the keyed assembly and its
    densification wherever the product fits, 1.11-2.17x wherever it does not (rows heavy enough to
    overflow the budget pile atomics onto few entries), and no row count or density separates the
    two, so the budget test is the gate.

    ``A P`` and then ``P^T (A P)``, given ``restrictor = P^T``, are each summed a row a thread
    (``_common.summed_rows``) and never stored as contributions. Where that hands a product back,
    and on a small coarse level (``_MULTIGRID_ROW_PRODUCT_ROWS``), a key assembly forms the same:
    ``A P`` from its ``A_ij P_jl`` products (``kernels/algorithms/multigrid.product_keys``),
    ``P^T (A P)`` from each fine row's outer product of its two sparse rows (``galerkin_keys``).

    Pruning is part of the algorithm, not tidying: an explicit zero at ``(i, c)`` would make coarse
    column ``c`` see fine row ``i``, so the next level's product would inherit every aggregate
    reachable from it and operator complexity would blow up. Zero-valued contributions are skipped
    and an entry whose contributions cancel exactly is dropped -- two summation orders can disagree
    on that, for a handful of entries per million.
    """
    n = int(matrix.nrow)
    n_coarse = int(prolongator.ncol)
    p = prolongator
    # A level that coarsens badly goes nearly dense, and there the per-row products are quadratic
    # in the row length where the product itself is not; past the budget a product takes
    # ``bsr_mm`` instead, whose memory follows the output.
    budget = min(_MULTIGRID_TRIPLET_FACTOR * (int(matrix.nnz) + n), _MULTIGRID_TRIPLET_CAP)
    product = None
    if not dense and int(matrix.nnz) <= _MULTIGRID_ROW_ENTRIES * n:
        # Its guess at the entries is the operator's own count, which every level measured is under.
        product = _sparse_product(matrix, p, kernel_rows.ROW_SLOTS[0], int(matrix.nnz) + n, budget)
        if product is not None and n_coarse >= _MULTIGRID_ROW_PRODUCT_ROWS:
            galerkin = _sparse_product(
                restrictor, product, kernel_rows.ROW_SLOTS[1], int(product.nnz) // 2 + n, budget
            )
            if galerkin is not None:
                return galerkin
    if product is None:
        product = _row_key_assembly(
            matrix.device,
            n,
            n_coarse,
            kernel_mg.product_triplet_counts,
            [matrix.offsets, matrix.columns, p.offsets],
            kernel_mg.product_keys,
            [matrix.offsets, matrix.columns, matrix.values, p.offsets, p.columns, p.values],
            starts,
            budget=budget,
            synced=False,
        )
    if product is None:
        if n * n_coarse > _MULTIGRID_DENSE_OUTPUT_CAP:
            return None
        product = odt.bsr_mm(matrix, p)
    elif dense:
        out = _launch.zeros(n_coarse * n_coarse, dtype=wp.float64, device=matrix.device)
        _launch.launch_tiled(
            kernel_mg.galerkin_dense,
            dim=_mg_row_blocks(n),
            inputs=[
                p.offsets,
                p.columns,
                p.values,
                product.offsets,
                product.columns,
                product.values,
                wp.int32(n_coarse),
            ],
            outputs=[out],
            block_dim=int(kernel_mg.MG_ROWS_PER_BLOCK),
            device=matrix.device,
        )
        # The coarsest matrix, read whole for the host's dense inverse: one copy in place of the
        # keyed CSR's three prefix reads.
        return read_array(out).reshape(n_coarse, n_coarse)
    galerkin = _row_key_assembly(
        matrix.device,
        n,
        n_coarse,
        kernel_mg.galerkin_triplet_counts,
        [p.offsets, product.offsets],
        kernel_mg.galerkin_keys,
        [p.offsets, p.columns, p.values, product.offsets, product.columns, product.values],
        starts,
        budget=budget,
        out_rows=n_coarse,
        synced=synced,
    )
    if galerkin is None:
        # ``bsr_mm``'s structural zeros are what ``bsr_compress`` drops here; it reads the
        # product's ``nnz``, which a key-assembled product leaves unsynced.
        product.nnz_sync()
        galerkin = _synced(
            odt.bsr_compress(
                odt.bsr_mm(od.array.csr_transpose(p), product), prune_numerical_zeros=True
            )
        )
    return galerkin


def _sparse_product(
    a: odt.BsrMatrix[wp.float64],
    b: odt.BsrMatrix[wp.float64],
    slots: int,
    pool_slots: int,
    budget: int,
) -> odt.BsrMatrix[wp.float64] | None:
    """Return ``A B`` by ``_common.summed_rows``, a thread holding ``slots`` columns of its row."""
    terms = kernel_rows.ProductTerms()
    terms.a_offsets, terms.a_columns, terms.a_values = a.offsets, a.columns, a.values
    terms.b_offsets, terms.b_columns, terms.b_values = b.offsets, b.columns, b.values
    return summed_rows(
        kernel_rows.PRODUCT, slots, terms, int(a.nrow), int(b.ncol), pool_slots, budget, a.device
    )


def _row_key_assembly(
    device: wp.DeviceLike,
    n: int,
    n_cols: int,
    count_kernel: odt.Kernel,
    count_inputs: Sequence[object],
    key_kernel: odt.Kernel,
    key_inputs: Sequence[object],
    starts: wp.array[wp.int64],
    *,
    budget: int,
    out_rows: int | None = None,
    synced: bool = True,
) -> odt.BsrMatrix[wp.float64] | None:
    """
    Sum the contributions ``n`` fine rows emit into a pruned CSR, ``nnz``-synced when ``synced``.

    Each row's thread counts its contributions (``count_kernel`` writes ``counts[i + 1]`` and a
    leading zero, in ``int64``, into the ``(n + 1,)`` scratch ``starts``), the counts are scanned in
    place into starts, and ``key_kernel``
    writes row ``i``'s keys, identity payloads and values from ``starts[i]``, its last two inputs
    the result's shape. The result has ``out_rows`` rows (``n`` by default) and ``n_cols``
    columns. ``None``, with nothing allocated past the counts, when the contributions would number
    more than ``budget``. An unsynced result's ``nnz`` is the contribution count, a capacity: for
    a consumer that reads only the offsets and the entries they bound.
    """
    # Counted and scanned in 64 bits: the budget test must see the true total, which an ``int32``
    # scan wraps on a dense level.
    _launch.launch_tiled(
        count_kernel,
        dim=_mg_row_blocks(n),
        inputs=count_inputs,
        outputs=[starts],
        block_dim=int(kernel_mg.MG_ROWS_PER_BLOCK),
        device=device,
    )
    _launch.array_scan(starts, starts, inclusive=True)
    # The total sizes the key buffers, and decides the fallback.
    total = int(read_scalar(starts, n))
    if total > budget:
        return None
    n_out = n if out_rows is None else out_rows
    keys, order = od.array.csr_key_buffers(total, device)
    values = _launch.empty(total, dtype=wp.float64, device=device)
    _launch.launch_tiled(
        key_kernel,
        dim=_mg_row_blocks(n),
        inputs=[*key_inputs, starts, wp.int32(n_out), wp.int32(n_cols)],
        outputs=[keys, order, values],
        block_dim=int(kernel_mg.MG_ROWS_PER_BLOCK),
        device=device,
    )
    assembled = od.array.csr_from_coo_keys(
        n_out, n_cols, keys, order, values, prune_numerical_zeros=True
    )
    return _synced(assembled) if synced else assembled


def _synced(matrix: odt.BsrMatrix[wp.float64]) -> odt.BsrMatrix[wp.float64]:
    """
    ``matrix`` with its ``nnz`` field repaired to the stored count, and its arrays cut to it.

    A key assembly leaves ``nnz`` at the contribution count, and ``csr_transpose``, ``bsr_mm`` and
    the next level's assembly read the field rather than the offsets, so every hierarchy matrix
    but the coarsest operator (read only by the dense inverse) pays the one readback here. Its
    columns and values were allocated at the contribution count too, several times the entries
    for a Galerkin product, and a hierarchy lives as long as its preconditioner: the count this
    read returns sizes exact copies, and the assembly's buffers are released.
    """
    nnz = matrix.nnz_sync()
    if nnz == 0 or matrix.columns.size == nnz:
        return matrix
    columns, values = _launch.carve_typed(((wp.int32, nnz), (wp.float64, nnz)), matrix.device)
    _launch.copy(columns, matrix.columns, count=nnz)
    _launch.copy(values, matrix.values, count=nnz)
    return od.array.bsr_from_csr(matrix.nrow, matrix.ncol, matrix.offsets, columns, values, nnz=nnz)


class _CoarseSolve(NamedTuple):
    """The coarsest level's pseudo-inverse over its active rows (``_multigrid_dense_inverse``)."""

    inverse: odt.ArrayNd
    """``(k, k)`` pseudo-inverse of the operator restricted to its ``k`` active rows."""
    slots: wp.array[wp.int32] | None
    """``(n,)`` each row's position among the active rows, or ``-1`` for an inactive one;
    ``None`` when every row is active."""
    active: wp.array[wp.int32] | None
    """``(k,)`` the active rows, ascending; ``None`` when every row is active."""


def _csr_to_dense(matrix: odt.BsrMatrix[wp.float64]) -> npt.NDArray[np.float64]:
    """Read the coarsest operator, assembled as a keyed CSR, back as a host matrix."""
    n = int(matrix.nrow)
    # Three readbacks: the offsets, whose last entry is the stored count ``nnz_sync`` would read,
    # then only that prefix of the columns and values. Their arrays are the key assembly's
    # capacity, many times the stored count, and reading them whole cost more than the rest of the
    # densification (0.8 ms on ``icosphere(6)``'s coarsest level).
    offsets = cast("npt.NDArray[np.int32]", read_array(matrix.offsets))[: n + 1]
    nnz = int(offsets[n])
    columns = (
        cast("npt.NDArray[np.int32]", read_array(matrix.columns[:nnz])) if nnz else offsets[:0]
    )
    values = (
        read_array(matrix.values[:nnz]).astype(np.float64).reshape(nnz)
        if nnz
        else np.zeros(0, dtype=np.float64)
    )
    dense = np.zeros((n, n), dtype=np.float64)
    # A triplet build coalesces duplicates, so the CSR has one entry per position and a plain
    # scatter is exact -- ``np.add.at`` would be the same answer several times slower.
    dense[np.repeat(np.arange(n), np.diff(offsets)), columns] = values
    return dense


def _multigrid_dense_inverse(
    dense: npt.NDArray[np.float64], device: wp.DeviceLike
) -> _CoarseSolve | None:
    """
    Pseudo-inverse of the coarsest operator ``dense`` over its active rows, or ``None``.

    ``None`` when the level is too large to factor, which is what makes the caller fall back to the
    Jacobi preconditioner rather than ship a cycle whose coarse solve is a guess. Rows whose
    diagonal is zero are dropped before the factorization and solve to zero: a positive
    semi-definite operator with ``A_ii == 0`` has an identically zero row and column, so those
    unknowns are already solved, and skipping them is what keeps the factorization small when
    coarsening stalls on isolated rows. Only the active block is uploaded and applied
    (``kernels/algorithms/multigrid.dense_solve``): ``bunny``'s coarsest level holds 158 active
    rows of 1 271, whose full ``(n, n)`` inverse was 13 MB to upload and read every cycle.
    """
    n = int(dense.shape[0])
    active = np.flatnonzero(dense.diagonal() != 0.0)
    if active.size > _MULTIGRID_MAX_DENSE:
        return None
    k = active.size
    if k == n:
        # Every row active, the usual case: no gather into a block and no row map to upload.
        return _CoarseSolve(
            _launch.array(_symmetric_inverse(dense), dtype=wp.float64, device=device), None, None
        )
    inverse = _symmetric_inverse(dense[np.ix_(active, active)]) if k else np.zeros((1, 1))
    # The slots and the active rows share one upload.
    indices = np.full(n + max(k, 1), -1, dtype=np.int32)
    indices[active] = np.arange(k, dtype=np.int32)
    indices[n : n + k] = active
    indices_wp = _launch.array(indices, dtype=wp.int32, device=device)
    return _CoarseSolve(
        _launch.array(inverse, dtype=wp.float64, device=device),
        _launch.view(indices_wp, 0, n),
        _launch.view(indices_wp, n, n + max(k, 1)),
    )


# Largest infinity-norm condition number at which ``_symmetric_inverse`` trusts a plain inverse.
# ``kappa_2 <= n kappa_inf``, so at ``n <= _MULTIGRID_MAX_DENSE`` this keeps ``kappa_2`` under
# ``1e12``, the cut ``pinv(rcond=1e-12)`` would make: below it the pseudo-inverse truncates nothing
# and the two agree to rounding.
_DENSE_INVERSE_MAX_CONDITION = 1e9
# What a matrix may leave of a unit vector, over its own norm, for the vector to be a null vector: a
# value the pseudo-inverse's ``rcond=1e-12`` would truncate, with room to spare.
_NULL_VECTOR_RESIDUAL = 1e-13


def _symmetric_inverse(block: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """
    Inverse of a symmetric matrix, or its pseudo-inverse when it is numerically singular.

    Of a non-singular level a direct inverse (``_schur_inverse``) is the same answer as
    ``pinv(hermitian=True)`` (an eigendecomposition) to rounding at a fraction of its cost. So is
    one with the null space filled in and taken out again, where that is one vector a connected
    part, as on every level of a closed mesh's Laplacian (``_inverse_beside_null_vectors``). Any
    other singular or ill-conditioned level takes the pseudo-inverse. All run with the calling
    thread's BLAS limited to one thread: at these sizes a threaded factorization is slower, and its
    worker threads keep spinning afterwards, slowing the launches that follow.
    """
    with _single_threaded_blas():
        try:
            inverse = _schur_inverse(block)
            if not _well_conditioned(block, inverse):
                inverse = _inverse_beside_null_vectors(block, inverse)
        except np.linalg.LinAlgError:
            inverse = None
        if inverse is None:
            # ``hermitian=True`` factors through ``eigh`` rather than a general SVD, which the
            # operator being symmetric makes exact and considerably cheaper.
            inverse = np.linalg.pinv(block, rcond=1e-12, hermitian=True).astype(
                np.float64, copy=False
            )
    # Neither factorization returns an exactly symmetric matrix, and the V-cycle must stay a
    # symmetric preconditioner.
    return 0.5 * (inverse + inverse.T)


def _well_conditioned(block: npt.NDArray[np.float64], inverse: npt.NDArray[np.float64]) -> bool:
    """Whether a matrix is far enough from singular for its computed inverse to be trusted."""
    size = np.linalg.norm(block, np.inf) * np.linalg.norm(inverse, np.inf)
    return bool(size <= _DENSE_INVERSE_MAX_CONDITION)


def _inverse_beside_null_vectors(
    block: npt.NDArray[np.float64], inverse: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64] | None:
    """
    Return the pseudo-inverse of a matrix singular along one vector a connected part, or ``None``.

    ``inverse`` is the direct inverse its conditioning made worthless: along a null vector it is
    larger than along the rest by the inverse of the rounding, so a product with it is that vector.
    With ``V`` those, orthonormal as no two share a part, ``A^+ = (A + s V V^T)^-1 - V V^T / s``.
    """
    n = block.shape[0]
    linked = block != 0.0
    pending = np.ones(n, dtype=bool)
    columns: list[npt.NDArray[np.float64]] = []
    while pending.any():
        part = np.zeros(n, dtype=bool)
        front = part.copy()
        front[np.argmax(pending)] = True
        while front.any():
            part |= front
            front = linked[front].any(axis=0) & ~part
        pending &= ~part
        vector = np.where(part, inverse @ part, 0.0)
        vector /= np.linalg.norm(vector)
        if np.linalg.norm(block @ vector) <= _NULL_VECTOR_RESIDUAL * np.linalg.norm(block, np.inf):
            columns.append(vector)
    if not columns:
        return None
    filling = np.stack(columns)
    filling = filling.T @ filling
    scale = float(np.mean(np.diag(block)))
    filled = block + scale * filling
    inverse = _schur_inverse(filled)
    return inverse - filling / scale if _well_conditioned(filled, inverse) else None


# Order at or below which ``_schur_inverse`` inverts a block with LAPACK rather than splitting it.
# 32 and 64 tie at 279 and 384 rows (16 and 128 lose 1.1-1.2x).
_SCHUR_LEAF = 64


def _schur_inverse(block: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """
    Inverse of a symmetric matrix by recursive halving through its Schur complement.

    ``[[A, B], [B^T, C]]^-1`` from ``A^-1`` and ``S^-1``, ``S = C - B^T A^-1 B``, each inverted the
    same way down to ``_SCHUR_LEAF`` rows, so almost every operation is a matrix product. LAPACK's
    LU inverse (``numpy.linalg.inv``) runs its triangular inversion and solve at a sixth of the
    product's rate on one thread: this is 3.3-4x faster at 279 and 384 rows, agreeing to 1e-12
    relative on positive-definite blocks of condition 1e5. Without pivoting it is meant for a
    positive-definite block, whose every leading block and Schur complement is positive-definite
    too; a singular leaf raises ``numpy.linalg.LinAlgError`` and a near-singular one leaves an
    inverse ``_symmetric_inverse``'s condition test rejects.
    """
    n = block.shape[0]
    if n <= _SCHUR_LEAF:
        return np.linalg.inv(block).astype(np.float64, copy=False)
    half = n // 2
    a, b, c = block[:half, :half], block[:half, half:], block[half:, half:]
    a_inverse = _schur_inverse(a)
    w = a_inverse @ b
    s_inverse = _schur_inverse(c - b.T @ w)
    ws = w @ s_inverse
    inverse = np.empty_like(block)
    inverse[:half, :half] = a_inverse + ws @ w.T
    inverse[:half, half:] = -ws
    inverse[half:, :half] = -ws.T
    inverse[half:, half:] = s_inverse
    return inverse


@contextlib.contextmanager
def _single_threaded_blas() -> Generator[None]:
    """
    Limit OpenBLAS to one thread for the calling thread, inside a ``with`` block.

    Uses OpenBLAS's thread-local ``openblas_set_num_threads_local``, so no other thread's BLAS
    calls are affected. A no-op when NumPy is not linked against an OpenBLAS that exports it.
    """
    setter = _openblas_thread_setter()
    if setter is None:
        yield
        return
    previous = setter(1)
    try:
        yield
    finally:
        setter(previous)


@functools.cache
def _openblas_thread_setter() -> Callable[[int], int] | None:
    """``openblas_set_num_threads_local`` from the OpenBLAS NumPy ships with, or ``None``."""
    root = os.path.dirname(os.path.abspath(np.__file__))
    candidates = [
        *glob.glob(os.path.join(root + ".libs", "*openblas*")),
        *glob.glob(os.path.join(root, ".dylibs", "*openblas*")),
    ]
    for path in candidates:
        try:
            setter = ctypes.CDLL(path).openblas_set_num_threads_local
        except (OSError, AttributeError):
            continue
        setter.restype = ctypes.c_int
        setter.argtypes = [ctypes.c_int]
        return setter
    return None


class _MultigridCycle:
    """
    One V-cycle of a smoothed-aggregation hierarchy, over ``n_columns`` blocks of a flat vector.

    Batched over the columns: *every* pass, the sparse mat-vecs included, is one launch over the
    whole flat vector. That is not a tidiness choice -- a cycle at these sizes is launch-bound, and
    ``warp.sparse.bsr_mv`` takes one vector, so routing several right-hand sides through it would
    cost one launch per column per mat-vec. A hand-written batched CSR mat-vec
    (``kernels/algorithms/multigrid.csr_matvec``) gives the same answer in about half the launches.

    The vectors of the *top* level are the caller's own, at the caller's column pitch, so the cycle
    adds no copy at its boundary; every level below allocates its own at pitch ``n``. Every buffer
    is built here and the top level's is bound by ``apply``, so ``apply`` issues launches and
    nothing else -- which is what lets the whole preconditioned iteration be captured as one graph.
    """

    def __init__(
        self,
        levels: list[_MultigridLevel],
        coarse: _CoarseSolve,
        *,
        n_columns: int,
        stride: int,
        sweeps: int = _MULTIGRID_SWEEPS,
    ) -> None:
        self._levels = levels
        self._coarse = coarse
        top = levels[0].operator
        assert top is not None
        self._device = top.device
        self._n_columns = n_columns
        self._sweeps = max(1, int(sweeps))
        # Each level's long rows (``_LongRows``), whose fused sweeps and residual skip them for
        # ``kernel_mg.cycle_long_rows`` to sum by pieces: the top level's from a conjugate-gradient
        # state over the same matrix (``set_long_rows``), and, once those are active, every coarser
        # operator's -- a hub's aggregate couples to every aggregate around it, so each Galerkin
        # level keeps its long rows. A mesh with none lists nothing below the top.
        self._long_rows: list[_LongRows | None] = [None] * len(levels)

        # Every level's working vectors are views of one buffer, uninitialized: each is written
        # before it is read (the top level's padding is never read at all).
        # A level of at least ``kernel_mg.CYCLE_ROWS_FROM`` rows on CUDA runs a thread a row
        # (``kernel_mg.CYCLE_ROWS``): its passes walk each row once for every column, and its sweeps
        # and residual take their mat-vec in the same thread. Bit-identical to the slot form.
        rows = kernel_mg.CYCLE_ROWS.get(n_columns) if self._device.is_cuda else None
        narrow_rows = kernel_mg.CYCLE_ROWS_NARROW.get(n_columns)
        for depth, level in enumerate(levels):
            level.stride = stride if depth == 0 else level.n
            level.dim = n_columns * level.stride
            level.matvec_dim = n_columns * level.n
            level.rows = (
                rows
                if level.prolongator is not None and level.n >= kernel_mg.CYCLE_ROWS_FROM
                else None
            )
            level.per_row = level.rows is not None
            # Below the thread-a-row gate, still fused, a thread a row and column (``None`` keeps
            # the two-launch passes, which the CPU device runs).
            slots = kernel_mg.CYCLE_SLOTS if self._device.is_cuda else None
            if level.rows is None and level.prolongator is not None and slots is not None:
                level.rows = cast("tuple[wp.Kernel, wp.Kernel, wp.Kernel]", slots)
            if level.rows is not None and level.n >= _CYCLE_NARROW_FROM and level.narrow is None:
                operator, restrictor, prolongator = (
                    level.operator,
                    level.restrictor,
                    level.prolongator,
                )
                assert operator is not None
                assert restrictor is not None
                assert prolongator is not None
                level.narrow = (
                    od.array.astype(operator.values, wp.float32),
                    od.array.astype(restrictor.values, wp.float32),
                    od.array.astype(prolongator.values, wp.float32),
                )
            if level.narrow is not None:
                level.rows = narrow_rows
        # The residual is formed elementwise in place over the mat-vec's ``ax`` (``kernel_mg
        # .residual``), which no launch reads again before the post-smoothing rewrites it: a level
        # holds ``ax`` (also its residual), and below the top its right-hand side and iterate; a
        # thread-a-row level also the spare of its iterate's pair.
        counts = [
            (1 if depth == 0 else 3) + (level.rows is not None)
            for depth, level in enumerate(levels)
        ]
        total = sum(count * level.dim for count, level in zip(counts, levels, strict=True))
        vectors = _launch.empty(total, dtype=wp.float64, device=self._device)
        start = 0
        for count, level in zip(counts, levels, strict=True):
            views: list[wp.array[wp.float64]] = []
            for _ in range(count):
                # An empty level (an empty operator) holds the empty buffer itself: Warp refuses a
                # zero-length view.
                views.append(
                    _launch.view(vectors, start, start + level.dim) if level.dim else vectors
                )
                start += level.dim
            level.ax = level.r = views[0]
            if level.rows is not None:
                level.spare = views.pop()
            if len(views) == 3:
                level.b, level.x = views[1], views[2]
        for depth, level in enumerate(levels[:-1]):
            child = levels[depth + 1]
            level.restrict_dim = n_columns * child.n
            level.prolong_dim = n_columns * level.n

    def set_long_rows(self, top: _LongRows | None) -> None:
        """Take the top operator's long rows; once active, list every coarser level's too."""
        self._long_rows[0] = top
        if top is None or not top.active:
            return
        for depth in range(1, len(self._levels)):
            level = self._levels[depth]
            if level.operator is not None and level.prolongator is not None:
                self._long_rows[depth] = _LongRows.build(
                    level.operator, level.n, self._n_columns, self._device, False
                )

    @property
    def grid(self) -> list[int]:
        """Rows per level, coarsest last -- the hierarchy's shape."""
        return [level.n for level in self._levels]

    @property
    def top_rows(self) -> tuple[wp.Kernel, wp.Kernel, wp.Kernel] | None:
        """The top level's thread-a-row kernels (``kernel_mg.CYCLE_ROWS``), or ``None``."""
        top = self._levels[0]
        return top.rows if top.per_row else None

    @property
    def top_values(self) -> wp.array[Any]:
        """The operator values the top level's thread-a-row kernels read."""
        top = self._levels[0]
        assert top.operator is not None
        return top.narrow[0] if top.narrow is not None else top.operator.values

    def apply(self, source: wp.array[wp.float64], destination: wp.array[wp.float64]) -> None:
        """One V-cycle: ``destination = M^-1 source``, both at the caller's column pitch."""
        top = self._levels[0]
        top.b, top.x = source, destination
        self._cycle(0)

    def _matvec(
        self,
        matrix: odt.BsrMatrix[wp.float64] | None,
        dim: int,
        n_rows: int,
        x_stride: int,
        y_stride: int,
        x: wp.array[wp.float64],
        y: wp.array[wp.float64],
        accumulate: bool = False,
    ) -> None:
        assert matrix is not None
        _launch.launch(
            kernel_mg.csr_matvec,
            dim=dim,
            inputs=[
                wp.int32(n_rows),
                wp.int32(x_stride),
                wp.int32(y_stride),
                wp.int32(1 if accumulate else 0),
                wp.float64(1.0),
                matrix.offsets,
                matrix.columns,
                matrix.values,
                x,
                y,
            ],
            device=self._device,
        )

    def _smooth(self, level: _MultigridLevel, sweeps: int) -> None:
        for _ in range(sweeps):
            self._matvec(
                level.operator,
                level.matvec_dim,
                level.n,
                level.stride,
                level.stride,
                level.x,
                level.ax,
            )
            _launch.launch(
                kernel_mg.jacobi_sweep,
                dim=level.dim,
                inputs=[
                    wp.int32(level.n),
                    wp.int32(level.stride),
                    level.inverse_diagonal,
                    wp.float64(1.0),  # the damping is in the diagonal already
                    level.b,
                    level.ax,
                    level.x,
                ],
                device=self._device,
            )

    def _cycle(self, depth: int) -> None:
        level = self._levels[depth]
        if level.prolongator is None:
            _launch.launch_tiled(
                kernel_mg.dense_solve,
                dim=[level.dim],
                inputs=[
                    wp.int32(level.n),
                    wp.int32(level.stride),
                    self._coarse.inverse,
                    self._coarse.slots,
                    self._coarse.active,
                    level.b,
                    level.x,
                ],
                block_dim=TILE_1D,
                device=self._device,
            )
            return
        if level.rows is not None:
            self._cycle_rows(depth)
            return
        # The first sweep from a zero initial guess is a *write*, so nothing has to be zeroed and
        # that sweep costs no mat-vec.
        _launch.launch(
            kernel_cg.scaled_diagonal_apply,
            dim=level.dim,
            inputs=[
                wp.int32(level.n),
                wp.int32(level.stride),
                level.inverse_diagonal,
                wp.float64(1.0),  # the damping is in the diagonal already
                level.b,
                level.x,
            ],
            device=self._device,
        )
        self._smooth(level, self._sweeps - 1)
        self._matvec(
            level.operator, level.matvec_dim, level.n, level.stride, level.stride, level.x, level.ax
        )
        _launch.launch(
            kernel_mg.residual,
            dim=level.dim,
            inputs=[wp.int32(level.n), wp.int32(level.stride), level.b, level.ax, level.r],
            device=self._device,
        )
        child = self._levels[depth + 1]
        self._matvec(
            level.restrictor,
            level.restrict_dim,
            child.n,
            level.stride,
            child.stride,
            level.r,
            child.b,
        )
        self._cycle(depth + 1)
        # Prolong and correct in one launch: ``accumulate`` adds into the fine iterate.
        self._matvec(
            level.prolongator,
            level.prolong_dim,
            level.n,
            child.stride,
            level.stride,
            child.x,
            level.x,
            accumulate=True,
        )
        self._smooth(level, self._sweeps)

    def _cycle_rows(self, depth: int) -> None:
        """``_cycle`` on a fused level: the same passes, to the bit, a thread a row or a slot."""
        level = self._levels[depth]
        child = self._levels[depth + 1]
        operator, restrictor, prolongator = level.operator, level.restrictor, level.prolongator
        assert level.rows is not None
        assert level.spare is not None
        assert operator is not None
        assert restrictor is not None
        assert prolongator is not None
        sweep, residual, matvec = level.rows
        operator_values, restrictor_values, prolongator_values = (
            level.narrow
            if level.narrow is not None
            else (operator.values, restrictor.values, prolongator.values)
        )
        sweeps = self._sweeps
        # A sweep reads its iterate at other rows, so it writes the pair's other buffer. Each half
        # starts in whichever buffer its sweep count brings back to ``x``: the pre-smoothing's
        # first write (no mat-vec, as in ``_cycle``) and the prolongation's corrected iterate.
        current, other = (level.x, level.spare) if sweeps % 2 == 1 else (level.spare, level.x)
        _launch.launch(
            kernel_cg.scaled_diagonal_apply,
            dim=level.dim,
            inputs=[
                wp.int32(level.n),
                wp.int32(level.stride),
                level.inverse_diagonal,
                wp.float64(1.0),  # the damping is in the diagonal already
                level.b,
                current,
            ],
            device=self._device,
        )
        long_rows = self._long_rows[depth]
        long_rows = long_rows if long_rows is not None and long_rows.active else None
        for _ in range(sweeps - 1):
            self._sweep_rows(sweep, level, operator, operator_values, current, other, long_rows)
            current, other = other, current
        self._fused(
            residual,
            level,
            level.n,
            [
                wp.int32(level.stride),
                wp.int32(long_rows is not None),
                operator.offsets,
                operator.columns,
                operator_values,
                level.b,
                level.x,
                level.r,
            ],
        )
        if long_rows is not None:
            self._long_rows_pass(
                long_rows, 1, level, operator, operator_values, level.b, level.x, level.r
            )
        self._fused(
            matvec,
            level,
            child.n,
            [
                wp.int32(level.stride),
                wp.int32(child.stride),
                wp.int32(0),
                restrictor.offsets,
                restrictor.columns,
                restrictor_values,
                level.r,
                child.b,
                child.b,
            ],
        )
        self._cycle(depth + 1)
        current, other = (level.x, level.spare) if sweeps % 2 == 0 else (level.spare, level.x)
        self._fused(
            matvec,
            level,
            level.n,
            [
                wp.int32(child.stride),
                wp.int32(level.stride),
                wp.int32(1),
                prolongator.offsets,
                prolongator.columns,
                prolongator_values,
                child.x,
                level.x,
                current,
            ],
        )
        for _ in range(sweeps):
            self._sweep_rows(sweep, level, operator, operator_values, current, other, long_rows)
            current, other = other, current

    def _sweep_rows(
        self,
        sweep: wp.Kernel,
        level: _MultigridLevel,
        operator: odt.BsrMatrix[wp.float64],
        values: wp.array[Any],
        x: wp.array[wp.float64],
        out_x: wp.array[wp.float64],
        long_rows: _LongRows | None,
    ) -> None:
        self._fused(
            sweep,
            level,
            level.n,
            [
                wp.int32(level.stride),
                wp.int32(long_rows is not None),
                level.inverse_diagonal,
                operator.offsets,
                operator.columns,
                values,
                level.b,
                x,
                out_x,
            ],
        )
        if long_rows is not None:
            self._long_rows_pass(long_rows, 0, level, operator, values, level.b, x, out_x)

    def _long_rows_pass(
        self,
        long_rows: _LongRows,
        residual: int,
        level: _MultigridLevel,
        operator: odt.BsrMatrix[wp.float64],
        values: wp.array[Any],
        rhs: wp.array[wp.float64],
        x: wp.array[wp.float64],
        out: wp.array[wp.float64],
    ) -> None:
        """Issue the fused sweep's (``residual`` 0) or residual's long rows, by pieces."""
        _launch.launch_tiled(
            kernel_mg.CYCLE_LONG_ROWS[values.dtype],
            dim=(self._n_columns, long_rows.blocks),
            inputs=[
                wp.int32(level.stride),
                wp.int32(long_rows.blocks),
                wp.int32(residual),
                long_rows.pieces,
                long_rows.count,
                level.inverse_diagonal,
                operator.offsets,
                operator.columns,
                values,
                rhs,
                x,
                long_rows.partials,
                long_rows.tickets,
            ],
            outputs=[out],
            block_dim=_LONG_ROW_LANES,
            device=self._device,
        )

    def _fused(
        self, kernel: wp.Kernel, level: _MultigridLevel, n_rows: int, inputs: list[Any]
    ) -> None:
        """Launch one of ``level``'s fused passes over ``n_rows`` rows, a thread a row or a slot."""
        if level.per_row:
            _launch.launch(kernel, dim=n_rows, inputs=inputs, device=self._device)
        else:
            _launch.launch(
                kernel,
                dim=self._n_columns * n_rows,
                inputs=[wp.int32(n_rows), *inputs],
                device=self._device,
            )


def eigsh(
    matrix: odt.BsrMatrix[wp.float64],
    k: int = 6,
    mass: wp.array[wp.float64] | None = None,
    sigma: float = 0.0,
    *,
    coordinates: wp.array[wp.vec3] | None = None,
    tol: float = 1e-8,
    maxiter: int = 100,
) -> tuple[wp.array[wp.float64], odt.Array2dFloat64]:
    """
    Return the ``k`` eigenpairs of ``A x = lambda M x`` nearest ``sigma``.

    ``A`` is the symmetric ``matrix`` and ``M = diag(mass)``. With ``A`` a mesh's cotangent
    Laplacian and ``M`` its lumped mass this is the surface's spectrum: the eigenvectors are its
    vibration modes, smoothest first, and the basis of spectral embeddings, heat and wave kernel
    signatures and spectral clustering.

    Parameters
    ----------
    matrix
        ``(n, n)`` symmetric scalar ``float64`` operator, such as
        [`cotmatrix`][ordito.laplacian.cotmatrix] built with ``dtype=wp.float64``. Every row
        stores its diagonal entry.
    k
        Number of eigenpairs, from 1 to ``n``.
    mass
        ``(n,)`` positive diagonal of the mass matrix, such as
        [`mass_matrix_entries`][ordito.laplacian.mass_matrix_entries] built with
        ``dtype=wp.float64``. ``None`` solves the standard problem ``A x = lambda x``.
    sigma
        The shift the eigenvalues are wanted nearest. It must lie at or beyond one end of the
        spectrum, so that ``A - sigma M`` is semi-definite: ``0`` for a Laplacian of either sign
        convention.
    coordinates
        ``(n,)`` positions of the rows -- a mesh's vertices for a vertex operator -- from which the
        factorization the iteration solves against is ordered geometrically (see
        [`sparse_cholesky`][ordito.cholesky.sparse_cholesky]). Its fill is then smaller, so a
        larger operator fits the factorization's memory budget. When ``None``, the ordering is
        computed from ``matrix``'s pattern alone.
    tol
        Every returned pair satisfies ``||A x - lambda M x|| <= tol * s``, with ``s`` the largest
        ``||A x|| + |lambda| ||M x||`` among them and the few next-nearest pairs the iteration
        carries beside them.
    maxiter
        Iterations run at most, by either method (see Notes); a solve still failing ``tol`` then
        warns and returns its current pairs.

    Returns
    -------
    eigenvalues : wp.array[wp.float64]
        ``(k,)`` eigenvalues in ascending order.
    eigenvectors : odt.Array2dFloat64
        ``(k, n)`` eigenvectors, row ``i`` belonging to eigenvalue ``i``, orthonormal under ``M``
        (``x_i^T M x_j = delta_ij``). Each one's sign is fixed by a pseudo-random probe, so a call
        is reproducible.

    Raises
    ------
    ValueError
        If ``matrix`` is not square scalar ``float64``, ``mass`` is not ``(n,)`` ``float64`` and
        positive,
        ``k`` is outside ``[1, n]``, ``tol`` is not positive, ``maxiter`` is below 1,
        ``coordinates`` does not have ``n`` rows, or the factorization would exceed
        [`CHOLESKY_MEMORY_BUDGET`][ordito.cholesky.CHOLESKY_MEMORY_BUDGET].
    NotPositiveDefiniteError
        If ``A - sigma M`` is indefinite: ``sigma`` lies inside the spectrum.
    RuntimeError
        If ``matrix``, ``mass`` and ``coordinates`` are not on one device.

    Warns
    -----
    RuntimeWarning
        If the pairs do not meet ``tol`` within ``maxiter`` iterations.

    See Also
    --------
    [`scipy.sparse.linalg.eigsh`][]
        The same problem in shift-invert mode (``sigma=0``), by implicitly restarted Lanczos.
    [`sparse_cholesky`][ordito.cholesky.sparse_cholesky]
        The factorization each iteration solves against.

    Notes
    -----
    Both methods here work with the shift-invert operator ``(A - tau M)^-1``, factored once by
    [`sparse_cholesky`][ordito.cholesky.sparse_cholesky] with ``tau`` a hair beyond ``sigma``.

    From three pairs on, the pairs are first taken from a block Krylov basis of that operator
    (Grimes, Lewis and Simon 1994), a few vectors a step, each step's made ``M``-orthonormal
    against all before it. Such a basis can miss a copy of an eigenvalue that repeats more often
    than a step has vectors, so once its pairs meet ``tol`` a second one, grown from other random
    vectors and orthogonal to the pairs found, has to show nothing nearer ``sigma`` than the last
    of them.

    Where it does, where the basis stops gaining digits, for one or two pairs, on an operator of
    few rows and for a ``tol`` below what the factor's rounding lets such a basis reach, the
    iteration is LOBPCG (Knyazev 2001) from a random block. Each iteration solves for the residuals
    of the pairs that have not met ``tol`` yet, projects the block out of the answers, and takes
    the Rayleigh-Ritz pairs of ``A`` and ``M`` over the block, these new directions and the
    previous update. Where the three are close to dependent the directions are made
    ``M``-orthonormal first (Stathopoulos and Wu's SVQB, which drops those the block already
    spans).

    The factor only steers either search, so the pairs are exact to ``tol`` whatever the factor's
    rounding. The dense products over ``n`` run on the device in a fixed order; the small projected
    eigenproblems run on the host.

    Examples
    --------
    The cotangent Laplacian of a unit sphere has eigenvalues ``-l (l + 1)``: zero, then ``-2``
    three times:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    L = od.laplacian.cotmatrix(vertices, faces, dtype=wp.float64)
    mass = od.laplacian.mass_matrix_entries(vertices, faces, dtype=wp.float64)
    values, vectors = od.linalg.eigsh(L, 4, mass, coordinates=vertices)
    print(vectors.shape)  # (4, 642)
    print(" ".join(f"{abs(value):.2f}" for value in values.numpy()[::-1]))  # 0.00 2.00 2.00 2.00
    ```
    """
    require_same_device(matrix=matrix, mass=mass, coordinates=coordinates)
    n = int(matrix.nrow)
    if matrix.values.dtype != wp.float64 or n != int(matrix.ncol):
        raise ValueError("eigsh: matrix must be a square scalar float64 operator")
    if mass is not None and (mass.dtype != wp.float64 or mass.ndim != 1 or mass.size != n):
        raise ValueError(f"eigsh: mass must be an ({n},) float64 array")
    if not 1 <= k <= n:
        raise ValueError(f"eigsh: k={k} is outside [1, {n}]")
    if not tol > 0.0:
        raise ValueError(f"eigsh: tol={tol} is not positive")
    if maxiter < 1:
        raise ValueError(f"eigsh: maxiter={maxiter} is below 1")
    device = matrix.device
    if mass is None:
        mass = wp.full(n, 1.0, dtype=wp.float64, device=device)
    elif not od.reduce.min(mass) > 0.0:
        raise ValueError("eigsh: mass must be positive")
    steps = _krylov_steps(n, k, tol, maxiter)
    shift = _EIGSH_SHIFT if steps is None else _EIGSH_KRYLOV_SHIFT
    factor = _shift_invert_factorization(matrix, mass, sigma, coordinates, shift)
    solver = _BlockEigensolver(matrix, mass, factor, k, sigma)
    # NumPy's ``eigh`` takes every thread its BLAS has from 26 rows on, and they go on spinning for
    # a tenth of a second after it returns: one is as fast at these sizes, and leaves the cores to
    # the rest of the call, a quarter of which they cost.
    with _single_threaded_blas():
        settled = steps is not None and solver.from_krylov_basis(tol, *steps)
        if not settled and not solver.iterate(tol, maxiter):
            warnings.warn(
                f"eigsh: the {k} eigenpairs nearest sigma={sigma} did not reach tol={tol} in "
                f"{maxiter} iterations",
                RuntimeWarning,
                stacklevel=2,
            )
        return solver.eigenpairs()


def _krylov_steps(n: int, k: int, tol: float, maxiter: int) -> tuple[int, int] | None:
    """
    Return the Krylov steps before the first test of ``k`` pairs, and at most.

    ``None`` where such a basis is not the way: too few pairs, a ``tol`` under the residual it
    reaches, too few iterations allowed, or an operator it would span half of.
    """
    fixed, per_pair = _EIGSH_KRYLOV_STEPS
    due = math.ceil(fixed + per_pair * k)
    most = due + due // 2 + 2
    if k < _EIGSH_KRYLOV_FROM or tol < _EIGSH_KRYLOV_TOLERANCE or most > maxiter:
        return None
    return (due, most) if 2 * _krylov_rows(k, most) <= n else None


def _krylov_rows(k: int, most: int) -> int:
    """Return the rows a basis of ``most`` steps takes, or the check of the pairs it leads to."""
    width = 4 * int(kernel_linalg.KRYLOV_TILES)
    return max(most, -(-(k + 3) // width) + _EIGSH_CHECK_STEPS) * width


def _shift_invert_factorization(
    matrix: odt.BsrMatrix[wp.float64],
    mass: wp.array[wp.float64],
    sigma: float,
    coordinates: wp.array[wp.vec3] | None,
    shift: float,
) -> SparseCholesky:
    """
    Factor ``-(A - tau M) / tau``, ``tau`` just past ``sigma`` on the side the spectrum is not.

    By ``shift`` times the pencil's mean distance from ``sigma``.

    The scaled form is the shifted system ``kernels/linalg.SHIFTED_SYSTEM_VALUES`` writes over
    ``A``'s own pattern (``s A + M``); its solutions span what ``(A - tau M)^-1``'s do, which is all
    the eigensolver reads. With the spectrum on one side of ``sigma`` (its side read off the mean
    eigenvalue), ``A - tau M`` is definite of a known sign, so the factorization is asked for that
    sign alone: one that fails means ``sigma`` lies inside the spectrum.
    """
    n = int(matrix.nrow)
    device = matrix.device
    ratio = _launch.empty(n, dtype=wp.float64, device=device)
    _launch.launch(
        kernel_linalg.mass_weighted_diagonal,
        dim=n,
        inputs=[matrix.offsets, matrix.columns, matrix.values, mass],
        outputs=[ratio],
        device=device,
    )
    # Read back: which side of sigma to factor at, and how far, are host choices.
    spread = od.reduce.sum(ratio) / n - sigma
    side = 1.0 if spread >= 0.0 else -1.0
    offset = shift * (abs(spread) if spread != 0.0 else max(abs(sigma), 1.0))
    tau = sigma - side * offset
    if tau == 0.0:
        tau = sigma - 2.0 * side * offset
    values = _launch.empty(matrix.values.shape[0], dtype=wp.float64, device=device)
    _launch.launch(
        kernel_linalg.SHIFTED_SYSTEM_VALUES[wp.float64],
        dim=n,
        inputs=[matrix.offsets, matrix.columns, matrix.values, mass, wp.float64(-1.0 / tau),
                None, wp.int32(0), wp.int32(0)],
        outputs=[values, None],
        device=device,
    )  # fmt: skip
    system = od.array.bsr_with_values(matrix, values)
    try:
        # ``A - tau M`` has the sign ``side``; the scale ``-1 / tau`` multiplies it in.
        return sparse_cholesky(system, coordinates, negated=side * tau > 0.0)
    except NotPositiveDefiniteError as error:
        raise NotPositiveDefiniteError(
            f"eigsh: A - sigma M is indefinite at sigma={sigma}: sigma lies inside the spectrum"
        ) from error


class _BlockEigensolver:
    """
    LOBPCG over a block of ``p`` vectors, preconditioned by a shift-invert factorization.

    ``basis`` holds the search subspace: the block ``X`` in rows ``[0, p)``, the preconditioned
    residuals ``W = T R`` of the pairs not converged yet from row ``p``, and the previous update
    ``P`` from row ``2p``, of which those pairs' vectors take part. ``images`` holds ``A`` times
    each in the same rows, until the next ``X`` and ``P`` are written over them and the two buffers
    change places. The pencil's two Gram matrices over the whole subspace are formed in one pass
    and its Ritz problem solved on the host, so nothing is orthonormalized on the device; the
    block's vectors are Ritz vectors in order of distance from ``sigma``, so the ``k`` wanted pairs
    are its first ``k`` rows.

    The preconditioner is applied to the residual ``R = A X - M X Theta``, never to ``X``: the two
    span the same space with ``X`` beside them, but ``T`` multiplies an eigenvector at the shift by
    the inverse of the shift's tiny distance from it, so ``T X`` buries every other direction under
    that one's rounding, where a residual has almost no component along a converged eigenvector.

    From a few pairs on ``from_krylov_basis`` is tried first, and this iteration is what follows
    where that basis stalls or misses a copy of a repeated eigenvalue.
    """

    def __init__(
        self,
        matrix: odt.BsrMatrix[wp.float64],
        mass: wp.array[wp.float64],
        factor: SparseCholesky,
        k: int,
        sigma: float,
    ) -> None:
        n = int(matrix.nrow)
        device = matrix.device
        self._matrix = matrix
        self._mass = mass
        self._factor = factor
        self._k = k
        self._sigma = sigma
        self._p = p = min(n, k + max(EIGSH_GUARD_MIN, k // EIGSH_GUARD_DIVISOR))
        self._basis: odt.ArrayNd = odt.empty_2d((p, n), wp.float64, device=device)
        self._images: odt.ArrayNd = odt.empty_2d((p, n), wp.float64, device=device)
        self._has_update = False
        # The largest residual of a wanted pair, over the stopping scale, at the last test.
        self._residual = math.inf

    def from_krylov_basis(self, tol: float, due: int, most: int) -> bool:
        """
        Take the pairs from one block Krylov basis; whether they pass ``tol`` and none is missing.

        A few vectors a step solve far less than the whole block a round does, and the projected
        problem is met once or twice, not once a round. But a basis grown from ``b`` vectors holds
        ``b`` copies of a repeated eigenvalue at most, but for what rounding adds, and every pair it
        does hold may converge with another copy missing. So converged pairs are checked: a basis
        grown from fresh random vectors, orthogonal to them, must settle on nothing nearer
        ``sigma`` than the last of them. Anything else -- a basis that stalls, as with a dozen equal
        components, or a missed copy -- is left to ``iterate``, whose block of more than ``k``
        random vectors can hold any.
        """
        k, p = self._k, self._p
        # Whole tiles of the pairs are deflated; the guards past the k-th always fill the last.
        kept = -(-k // 4) * 4
        basis = _KrylovBasis(self._matrix, self._mass, self._factor, _krylov_rows(k, most))
        if not basis.start(_EIGSH_SEED):
            return False
        previous = math.inf
        while True:
            while basis.steps < due:
                if not basis.grow():
                    return False
            self._values, combination = basis.ritz_pairs(self._sigma, p)
            basis.combine(combination, self._basis)
            if self._unconverged(tol).size == 0:
                break
            # A step takes about a digit off the residual once the wanted part has settled.
            due += max(1, math.ceil(math.log10(self._residual / tol)))
            if not self._residual < 0.3 * previous or due > most:
                return False
            previous = self._residual
        # The slack of a value that is zero: every other one carries it too, below its own digits.
        slack = 1e-6 * abs(self._values[k - 1] - self._sigma) + tol * float(
            np.max(np.abs(self._values - self._sigma))
        )
        limit = float(abs(self._values[k - 1] - self._sigma)) - slack
        basis.restart(self._basis, self._values[:kept])
        if not basis.start(_EIGSH_SEED + 2):
            return False
        last = math.inf
        for _ in range(_EIGSH_CHECK_STEPS):
            nearest = basis.nearest_new(self._sigma)
            if not nearest >= limit:
                return False
            # The nearest value falls towards its limit, ever more slowly.
            if nearest - 2.0 * (last - nearest) > limit or last - nearest <= 1e-3 * nearest:
                return True
            last = nearest
            if not basis.grow():
                return False
        return False

    def _start_from_random_block(self) -> None:
        """Set the block to the Ritz vectors of ``p`` random ones, with room for ``W`` and ``P``."""
        n, k = self._mass.size, self._k
        device = self._mass.device
        self._p = p = min(n, k + max(EIGSH_GUARD_MIN, k // EIGSH_GUARD_DIVISOR))
        self._basis = odt.empty_2d((3 * p, n), wp.float64, device=device)
        self._images = odt.empty_2d((3 * p, n), wp.float64, device=device)
        _launch.launch(
            kernel_linalg.random_block,
            dim=(p, n),
            inputs=[wp.int32(_EIGSH_SEED)],
            outputs=[self._basis],
            device=device,
        )
        block = np.arange(p, dtype=np.int32)
        self._apply_matrix(block)
        self._values = self._rayleigh_ritz(block, np.zeros(0, dtype=np.int32))
        if self._p < k:
            raise RuntimeError("eigsh: the random start block is rank deficient")

    def iterate(self, tol: float, maxiter: int) -> bool:
        """Run LOBPCG steps from a random block until the ``k`` pairs pass ``tol``; if they did."""
        self._start_from_random_block()
        for _ in range(maxiter):
            active = self._unconverged(tol)
            if active.size == 0:
                return True
            directions = self._new_directions(active)
            self._apply_matrix(directions)
            block = np.arange(self._p, dtype=np.int32)
            self._values = self._rayleigh_ritz(block, directions)
        return self._unconverged(tol).size == 0

    def _unconverged(self, tol: float) -> npt.NDArray[np.int32]:
        """
        Form ``A X`` and list the block's pairs whose residual does not pass ``tol``.

        Empty once the ``k`` wanted ones do. Each is measured against the largest
        ``||A x|| + |theta| ||M x||`` of the whole block: the guard vectors past the wanted ones
        keep that scale the operator's own when every wanted eigenvalue is zero (one constant mode
        a component), where the wanted pairs' own scale is rounding.
        """
        p = self._p
        device = self._mass.device
        self._apply_matrix(np.arange(p, dtype=np.int32))
        rows_per_chunk, chunks = _gram_chunks(self._mass.size, p)
        partials = odt.empty_2d((chunks, p), wp.vec3d, device=device)
        _launch.launch(
            kernel_linalg.ritz_residual_norm_partials,
            dim=(chunks, p),
            inputs=[*self._ritz_pairs(), wp.int32(rows_per_chunk)],
            outputs=[partials],
            device=device,
        )
        norms = _launch.empty(p, dtype=wp.vec3d, device=device)
        _launch.launch(
            kernel_linalg.sum_norm_chunks, dim=p, inputs=[partials], outputs=[norms], device=device
        )
        # Read back: the stopping test is a host decision.
        image, weighted, error = np.sqrt(read_array(norms)).T
        scale = float(np.max(image + np.abs(self._values) * weighted))
        # Spelled as the negation of "passes", so a ``NaN`` residual counts as unconverged.
        unconverged = ~(error <= tol * scale)
        self._residual = float(np.max(error[: self._k])) / scale if scale > 0.0 else math.inf
        if not unconverged[: self._k].any():
            return np.zeros(0, dtype=np.int32)
        return np.flatnonzero(unconverged).astype(np.int32)

    def _ritz_pairs(self) -> list[object]:
        """Return ``A X``, ``X``, the mass and the Ritz values, the residual kernels' inputs."""
        values = _launch.array(self._values, dtype=wp.float64, device=self._mass.device)
        return [self._images, self._basis, self._mass, values]

    def _new_directions(self, active: npt.NDArray[np.int32]) -> npt.NDArray[np.int32]:
        """
        Precondition the ``active`` pairs' residuals and project the block out of them.

        Returns the basis rows the search subspace adds to the block: these, and the same pairs'
        previous updates.
        """
        p, count = self._p, active.size
        n = self._mass.size
        device = self._mass.device
        residuals = odt.as_dense(self._images[p : p + count])
        _launch.launch(
            kernel_linalg.ritz_residuals,
            dim=(count, n),
            inputs=[*self._ritz_pairs(), _launch.array(active, dtype=wp.int32, device=device)],
            outputs=[residuals],
            device=device,
        )
        # Solved at the block's full width, the spare columns stale: one width is one recorded solve
        # to replay, where a width of its own each round launched every level again.
        self._factor.solve(
            odt.as_dense(self._images[p : 2 * p]),
            odt.as_dense(self._basis[p : 2 * p]),
            refine=False,
        )
        block_rows, _ = _tiled_rows(np.arange(p, dtype=np.int32), device)
        rows = np.arange(p, p + count, dtype=np.int32)
        weights = _weighted_gram(self._basis, block_rows, self._basis, rows, self._mass)
        _launch.launch(
            kernel_linalg.subtract_block_projection,
            dim=(int(weights.shape[1]), n),
            inputs=[block_rows, weights, wp.int32(p), wp.int32(count), self._basis],
            device=device,
        )
        return np.concatenate([rows, 2 * p + active]) if self._has_update else rows

    def _apply_matrix(self, rows: npt.NDArray[np.int32]) -> None:
        """Write ``A`` times the listed basis rows into the same rows of ``images``."""
        _launch.launch(
            kernel_linalg.csr_block_product,
            dim=(rows.size, self._mass.size),
            inputs=[
                self._matrix.offsets,
                self._matrix.columns,
                self._matrix.values,
                self._basis,
                _launch.array(rows, dtype=wp.int32, device=self._mass.device),
            ],
            outputs=[self._images],
            device=self._mass.device,
        )

    def _rayleigh_ritz(
        self, block: npt.NDArray[np.int32], directions: npt.NDArray[np.int32]
    ) -> npt.NDArray[np.float64]:
        """
        Replace the block by the ``p`` Ritz vectors nearest ``sigma`` of the span of basis rows.

        The part of each outside the old ``block``, its update, goes to rows ``[2p, 3p)``. Returns
        the Ritz values, in order of distance from ``sigma``. Fewer than ``p`` independent rows
        shrink the block.
        """
        stiffness, weight, rows, slots = self._pencil(block, directions)
        if directions.size > 0 and _unit_cholesky(weight) is None:
            # Directions the subspace nearly holds already: through this Gram alone the Ritz
            # vectors would take its rounding, magnified, and converged pairs would lose their
            # digits. They are made orthonormal first, and the Gram formed again.
            combination = _orthonormal_complement(weight, block.size)
            out = odt.as_dense(self._images[self._p :])
            self._combine(rows, slots, combination, rows.size // 4, -1, out)
            _launch.copy(odt.as_dense(self._basis[self._p :]), out)
            directions = np.arange(self._p, self._p + combination.shape[1], dtype=np.int32)
            self._apply_matrix(directions)
            stiffness, weight, rows, slots = self._pencil(block, directions)
        values, combination = _ritz_pairs_nearest(stiffness, weight, self._sigma, self._p)
        self._p = p = values.size
        self._combine(rows, slots, combination, -(-block.size // 4), 2 * p, self._images)
        self._has_update = directions.size > 0
        self._basis, self._images = self._images, self._basis
        return values

    def _pencil(
        self, block: npt.NDArray[np.int32], directions: npt.NDArray[np.int32]
    ) -> tuple[
        npt.NDArray[np.float64], npt.NDArray[np.float64], wp.array[wp.int32], npt.NDArray[np.int64]
    ]:
        """
        Return ``S A S^T`` and ``S M S^T`` for the listed basis rows ``S``.

        With them, the rows as the tiled kernels take them, the block's tiles ahead of the
        directions', and each row's slot among those.
        """
        device = self._mass.device
        padded_block, block_slots = _padded(block)
        padded_directions, direction_slots = _padded(directions)
        slots = np.concatenate([block_slots, padded_block.size + direction_slots])
        padded = np.concatenate([padded_block, padded_directions])
        rows = _launch.array(padded, dtype=wp.int32, device=device)
        tiles = padded.size // 4
        pairs = tiles * (tiles + 1) // 2
        rows_per_chunk, chunks = _gram_chunks(self._mass.size, pairs)
        partials = odt.empty_3d((chunks, 2, pairs), wp.mat44d, device=device)
        _launch.launch(
            kernel_linalg.pencil_gram_partials,
            dim=(chunks, pairs),
            inputs=[self._basis, self._images, self._mass, rows, wp.int32(rows_per_chunk)],
            outputs=[partials],
            device=device,
        )
        # Read back: the projected eigenproblem is solved on the host.
        grams = read_array(_sum_chunks(partials))
        j, i = np.tril_indices(tiles)
        full = np.zeros((2, tiles, tiles, 4, 4))
        full[:, j, i] = grams.transpose(0, 1, 3, 2)
        full[:, i, j] = grams
        full = full.transpose(0, 1, 3, 2, 4).reshape(2, padded.size, padded.size)
        full = full[:, slots[:, None], slots]
        full = 0.5 * (full + full.transpose(0, 2, 1))
        return full[0], full[1], rows, slots

    def _combine(
        self,
        rows: wp.array[wp.int32],
        slots: npt.NDArray[np.int64],
        combination: npt.NDArray[np.float64],
        block_tiles: int,
        update_row: int,
        out: odt.ArrayNd,
    ) -> None:
        """Write ``combination^T S`` to ``out``, for a host matrix over the ``_pencil`` rows."""
        count = combination.shape[1]
        tiles = -(-count // 4)
        padded = np.zeros((rows.size, 4 * tiles))
        padded[slots, :count] = combination
        table = padded.reshape(rows.size // 4, 4, tiles, 4).transpose(0, 2, 1, 3)
        device = out.device
        _launch.launch(
            kernel_linalg.ritz_vectors,
            dim=(tiles, self._mass.size),
            inputs=[
                self._basis,
                rows,
                wp.array(np.ascontiguousarray(table), dtype=wp.mat44d, device=device),
                wp.int32(block_tiles),
                wp.int32(count),
                wp.int32(update_row),
            ],
            outputs=[out],
            device=device,
        )

    def eigenpairs(self) -> tuple[wp.array[wp.float64], odt.Array2dFloat64]:
        """
        Return the wanted pairs in ascending order, each vector's sign set by a random probe.

        A last Ritz problem over the block alone leaves them ``M``-orthonormal to rounding; it reads
        the ``A X`` that ``iterate``'s closing test left in ``images``.
        """
        n = self._mass.size
        device = self._mass.device
        block = np.arange(self._p, dtype=np.int32)
        stiffness, weight, rows, slots = self._pencil(block, np.zeros(0, dtype=np.int32))
        values, combination = _ritz_pairs_nearest(stiffness, weight, self._sigma, self._k)
        probe = odt.empty_2d((1, n), wp.float64, device=device)
        _launch.launch(
            kernel_linalg.random_block,
            dim=(1, n),
            inputs=[wp.int32(_EIGSH_SEED + 1)],
            outputs=[probe],
            device=device,
        )
        # Read back: the signs are the host's to put in the combination.
        dots = _weighted_gram(self._basis, rows, probe, np.zeros(1, dtype=np.int32), None)
        along = read_array(dots)[:, 0, :, 0].reshape(-1)[slots]
        combination *= np.where(along @ combination < 0.0, -1.0, 1.0)
        order = np.argsort(values, kind="stable")
        vectors = odt.empty_2d((order.size, n), wp.float64, device=device)
        self._combine(rows, slots, combination[:, order], rows.size // 4, -1, vectors)
        return wp.array(values[order], dtype=wp.float64, device=device), vectors


class _KrylovBasis:
    """
    An ``M``-orthonormal basis grown by blocks of ``T M`` times its last block, ``T`` a factor's.

    Each new block is orthogonalized against the whole basis twice, the second pass from vectors
    orthonormal to rounding already, and the projection ``S A S^T`` grows with it, so the Ritz
    problem is on the host whenever it is asked for. The Ritz values are ``A``'s and not ``T``'s,
    whose matrix over the basis a near-null mode fills with rounding (``_BlockEigensolver``).
    """

    def __init__(
        self,
        matrix: odt.BsrMatrix[wp.float64],
        mass: wp.array[wp.float64],
        factor: SparseCholesky,
        rows: int,
    ) -> None:
        n, device = mass.size, mass.device
        self._matrix = matrix
        self._mass = mass
        self._factor = factor
        self._width = 4 * int(kernel_linalg.KRYLOV_TILES)
        self._rows: odt.ArrayNd = odt.empty_2d((rows, n), wp.float64, device=device)
        # ``M`` times the last block, between two steps; ``A`` times the new one, within one.
        self._weighted: odt.ArrayNd = odt.empty_2d((self._width, n), wp.float64, device=device)
        self._own_rows = _launch.array(
            np.arange(self._width, dtype=np.int32), dtype=wp.int32, device=device
        )
        self._size = 0
        self._projection = np.zeros((0, 0))
        self._deflated = 0
        self.steps = 0

    def start(self, seed: int) -> bool:
        """Grow by ``T`` times a random block; whether it is independent of the basis."""
        _launch.launch(
            kernel_linalg.random_block,
            dim=self._weighted.shape,
            inputs=[wp.int32(seed)],
            outputs=[self._weighted],
            device=self._mass.device,
        )
        return self.grow()

    def restart(self, vectors: odt.ArrayNd, values: npt.NDArray[np.float64]) -> None:
        """Replace the basis by the first ``values.size`` of an operator's Ritz vectors."""
        count = values.size
        _launch.copy(odt.as_dense(self._rows[:count]), odt.as_dense(vectors[:count]))
        self._size = self._deflated = count
        self._projection = np.diag(values)

    def grow(self) -> bool:
        """Append ``T M`` times the last block; ``False`` where the basis cannot be extended."""
        size, width = self._size, self._width
        n, device = self._mass.size, self._mass.device
        if size + width > self._rows.shape[0]:
            return False
        block = odt.as_dense(self._rows[size : size + width])
        self._factor.solve(self._weighted, block, refine=False)
        # Two passes, or more while a block is close to dependent: a first one of vectors that one
        # mode dominates leaves the others to the next.
        for _ in range(_KRYLOV_PASSES):
            overlap = self._gram(None)[0]
            triangle, independent = _block_orthonormalizer(overlap, size)
            if triangle is None:
                return False
            self._recombine(overlap[:size], triangle)
            if independent:
                break
        else:
            return False
        _launch.launch(
            kernel_linalg.csr_block_product,
            dim=(width, n),
            inputs=[
                self._matrix.offsets,
                self._matrix.columns,
                self._matrix.values,
                block,
                self._own_rows,
            ],
            outputs=[self._weighted],
            device=device,
        )
        overlap, image = self._gram(self._weighted)
        triangle, independent = _block_orthonormalizer(overlap, size)
        if triangle is None or not independent:
            return False
        self._recombine(overlap[:size], triangle)
        # The projection of the block as the last pass left it, from the images of the one before.
        across, own = image[:size], image[size:]
        held = self._projection @ overlap[:size]
        side = (across - held) @ triangle
        corner = own - overlap[:size].T @ across - across.T @ overlap[:size]
        corner = triangle.T @ (corner + overlap[:size].T @ held) @ triangle
        grown = np.empty((size + width, size + width))
        grown[:size, :size] = self._projection
        grown[:size, size:] = side
        grown[size:, :size] = side.T
        grown[size:, size:] = 0.5 * (corner + corner.T)
        self._projection = grown
        self._size = size + width
        self.steps += 1
        return True

    def ritz_pairs(
        self, sigma: float, count: int
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return the ``count`` Ritz pairs nearest ``sigma``, the vectors as columns."""
        return _nearest_eigenpairs(self._projection, count, sigma)

    def nearest_new(self, sigma: float) -> float:
        """Return the least distance from ``sigma`` of a Ritz value of what ``restart`` left out."""
        part = self._projection[self._deflated :, self._deflated :]
        return float(np.min(np.abs(np.linalg.eigvalsh(part) - sigma)))

    def combine(self, combination: npt.NDArray[np.float64], out: odt.ArrayNd) -> None:
        """Write ``combination^T S`` to the first rows of ``out``."""
        count = combination.shape[1]
        rows = _launch.array(
            np.arange(self._size, dtype=np.int32), dtype=wp.int32, device=out.device
        )
        padded = np.zeros((self._size, -(-count // 4) * 4))
        padded[:, :count] = combination
        _launch.launch(
            kernel_linalg.ritz_vectors,
            dim=(padded.shape[1] // 4, self._mass.size),
            inputs=[
                self._rows,
                rows,
                _tiled_matrix(padded, out.device),
                wp.int32(0),
                wp.int32(count),
                wp.int32(-1),
            ],
            outputs=[out],
            device=out.device,
        )

    def _gram(self, images: odt.ArrayNd | None) -> npt.NDArray[np.float64]:
        """Return ``S M W^T``, and ``S Z^T`` with ``images`` ``Z``, for the new block ``W``."""
        n, device = self._mass.size, self._mass.device
        lanes = 32 if wp.get_device(device).is_cuda else 1
        tiles, across = (self._size + self._width) // 4, self._width // 4
        pairs = tiles * across
        groups = max(1, min(_KRYLOV_GRAM_THREADS // (pairs * lanes), n // (16 * lanes)))
        partials = odt.empty_3d(
            (groups, 1 if images is None else 2, pairs), wp.mat44d, device=device
        )
        _launch.launch(
            kernel_linalg.krylov_gram_partials,
            dim=(groups, pairs, lanes),
            inputs=[
                self._rows,
                images,
                self._mass,
                wp.int32(self._size),
                wp.int32(lanes),
                wp.int32(-(-n // (groups * lanes))),
            ],
            outputs=[partials],
            device=device,
        )
        # Read back: the small factorization and the projected problem are the host's.
        grams = read_array(partials if groups == 1 else _sum_chunks(partials))
        return (
            grams.reshape(-1, tiles, across, 4, 4)
            .transpose(0, 1, 3, 2, 4)
            .reshape(-1, 4 * tiles, 4 * across)
        )

    def _recombine(
        self, overlap: npt.NDArray[np.float64], triangle: npt.NDArray[np.float64]
    ) -> None:
        """Replace the new block ``W`` by ``triangle^T (W - overlap^T S)``, ``M W`` beside it."""
        _launch.launch(
            kernel_linalg.krylov_recombine,
            dim=self._mass.size,
            inputs=[
                _tiled_matrix(np.vstack([-overlap @ triangle, triangle]), self._mass.device),
                wp.int32(self._size),
                self._mass,
                self._rows,
            ],
            outputs=[self._weighted],
            device=self._mass.device,
        )


def _tiled_matrix(matrix: npt.NDArray[np.float64], device: wp.DeviceLike) -> wp.array[wp.mat44d]:
    """Upload a host matrix of whole tiles as one ``mat44d`` a tile."""
    rows, columns = matrix.shape
    table = matrix.reshape(rows // 4, 4, columns // 4, 4).transpose(0, 2, 1, 3)
    return wp.array(np.ascontiguousarray(table), dtype=wp.mat44d, device=device)


def _block_orthonormalizer(
    overlap: npt.NDArray[np.float64], size: int
) -> tuple[npt.NDArray[np.float64] | None, bool]:
    """
    Return the combinations that orthonormalize a new block, from ``S M W^T`` with ``W`` last.

    And whether they are accurate. Vectors close to dependent take a shifted Cholesky factor
    instead (Fukaya et al. 2020), whose combinations are only better conditioned: another pass
    settles them. ``None`` where the block holds a zero or a value that is not finite.
    """
    held, own = overlap[:size], overlap[size:]
    gram = own - held.T @ held
    diagonal = np.diag(gram)
    if not np.all(np.isfinite(gram)) or not np.all(np.diag(own) > 0.0):
        return None, False
    # What the projection leaves of a vector is lost in its rounding below this share.
    floor = 1e-15 * np.diag(own)
    scale = 1.0 / np.sqrt(np.maximum(diagonal, floor))
    unit = gram * np.outer(scale, scale)
    unit = 0.5 * (unit + unit.T)
    independent = bool(np.all(diagonal > _EIGSH_CHOLESKY_PIVOT * np.diag(own)))
    lower = None
    if independent:
        try:
            lower = np.linalg.cholesky(unit)
            independent = float(np.min(np.diag(lower))) ** 2 > _EIGSH_CHOLESKY_PIVOT
        except np.linalg.LinAlgError:
            independent = False
    if lower is None or not independent:
        count = unit.shape[0]
        spread, vectors = np.linalg.eigh(unit)
        return scale[:, None] * vectors / np.sqrt(np.maximum(spread, 1e-13 * count)), False
    return scale[:, None] * np.linalg.inv(lower).T, True


def _nearest_eigenpairs(
    matrix: npt.NDArray[np.float64], count: int, sigma: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return a symmetric matrix's ``count`` eigenpairs nearest ``sigma``, nearest first."""
    values, vectors = np.linalg.eigh(matrix)
    nearest = np.argsort(np.abs(values - sigma), kind="stable")[:count]
    return values[nearest], vectors[:, nearest]


def _ritz_pairs_nearest(
    stiffness: npt.NDArray[np.float64], weight: npt.NDArray[np.float64], sigma: float, count: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Solve the projected pencil for its ``count`` eigenpairs nearest ``sigma``, nearest first.

    The vectors are columns, ``weight``-orthonormal; fewer come back where the basis has fewer
    independent vectors.
    """
    orthonormal = _unit_cholesky(weight)
    if orthonormal is None:
        kept, scale = _unit_scale(weight)
        spread, directions = np.linalg.eigh(weight[np.ix_(kept, kept)] * np.outer(scale, scale))
        rank = spread > _EIGSH_RANK * spread[-1]
        orthonormal = np.zeros((weight.shape[0], int(np.count_nonzero(rank))))
        orthonormal[kept] = scale[:, None] * (directions[:, rank] / np.sqrt(spread[rank]))
    projected = orthonormal.T @ stiffness @ orthonormal
    values, vectors = _nearest_eigenpairs(0.5 * (projected + projected.T), count, sigma)
    return values, orthonormal @ vectors


def _unit_scale(
    gram: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Return the vectors of a Gram matrix with a length, and one over it for each."""
    diagonal = np.diag(gram)
    kept = np.flatnonzero(diagonal > 0.0)
    return kept, 1.0 / np.sqrt(diagonal[kept])


def _unit_cholesky(gram: npt.NDArray[np.float64]) -> npt.NDArray[np.float64] | None:
    """
    Return the combinations, as columns, that make a Gram matrix's vectors orthonormal.

    ``None`` where they are too close to dependent for a Cholesky factor to do it accurately.
    """
    kept, scale = _unit_scale(gram)
    if kept.size < gram.shape[0]:
        return None
    try:
        lower = np.linalg.cholesky(gram * np.outer(scale, scale))
    except np.linalg.LinAlgError:
        return None
    if float(np.min(np.diag(lower))) ** 2 <= _EIGSH_CHOLESKY_PIVOT:
        return None
    return scale[:, None] * np.linalg.inv(lower).T


def _orthonormal_complement(gram: npt.NDArray[np.float64], n_block: int) -> npt.NDArray[np.float64]:
    """
    Return combinations, as columns, orthonormal and orthogonal to the first ``n_block`` vectors.

    Through the Gram matrix alone, so accurate to ``eps / _EIGSH_COMPLEMENT_RANK`` at worst: a
    basis close enough to orthonormal for the next Gram's Cholesky factor to finish.
    """
    kept, scale = _unit_scale(gram)
    unit = gram[np.ix_(kept, kept)] * np.outer(scale, scale)
    split = int(np.searchsorted(kept, n_block))
    across = np.linalg.solve(unit[:split, :split], unit[:split, split:])
    remainder = unit[split:, split:] - unit[split:, :split] @ across
    spread, vectors = np.linalg.eigh(0.5 * (remainder + remainder.T))
    rank = spread > _EIGSH_COMPLEMENT_RANK
    vectors = vectors[:, rank] / np.sqrt(spread[rank])
    combination = np.zeros((gram.shape[0], vectors.shape[1]))
    combination[kept[:split]] = -scale[:split, None] * (across @ vectors)
    combination[kept[split:]] = scale[split:, None] * vectors
    return combination


def _padded(rows: npt.NDArray[np.int32]) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int64]]:
    """Pad a row list to whole tiles of four with its first row, and each row's slot in it."""
    return np.append(rows, np.repeat(rows[:1], -rows.size % 4)), np.arange(rows.size)


def _tiled_rows(
    rows: npt.NDArray[np.int32], device: wp.DeviceLike
) -> tuple[wp.array[wp.int32], int]:
    """Upload a row list padded to whole tiles of four; with it, the tile count."""
    padded, _ = _padded(rows)
    return _launch.array(padded, dtype=wp.int32, device=device), padded.size // 4


def _gram_chunks(n: int, pairs: int) -> tuple[int, int]:
    """Rows a chunk, and chunks, of a dense product over ``n`` rows with ``pairs`` sums a chunk."""
    chunks = max(1, min(-(-_EIGSH_GRAM_THREADS // pairs), 2 * math.isqrt(n)))
    rows_per_chunk = -(-n // chunks)
    return rows_per_chunk, -(-n // rows_per_chunk)


def _weighted_gram(
    left: odt.ArrayNd,
    left_rows: wp.array[wp.int32],
    right: odt.ArrayNd,
    right_rows: npt.NDArray[np.int32],
    mass: wp.array[wp.float64] | None,
) -> odt.ArrayNd:
    """Return ``L M R^T`` of listed rows of two blocks, in tiles; ``M`` defaults to the identity."""
    n = int(left.shape[1])
    device = left.device
    if mass is None:
        mass = _launch.full(n, 1.0, dtype=wp.float64, device=device)
    rows, right_tiles = _tiled_rows(right_rows, device)
    left_tiles = left_rows.size // 4
    rows_per_chunk, chunks = _gram_chunks(n, left_tiles * right_tiles)
    partials = odt.empty_3d((chunks, left_tiles, right_tiles), wp.mat44d, device=device)
    _launch.launch(
        kernel_linalg.weighted_gram_partials,
        dim=(chunks, left_tiles, right_tiles),
        inputs=[left, left_rows, right, rows, mass, wp.int32(rows_per_chunk)],
        outputs=[partials],
        device=device,
    )
    return _sum_chunks(partials)


def _sum_chunks(partials: odt.ArrayNd) -> odt.ArrayNd:
    """Sum a dense product's chunk partials, in chunk order."""
    _, rows, columns = partials.shape
    gram = odt.empty_2d((rows, columns), wp.mat44d, device=partials.device)
    _launch.launch(
        kernel_linalg.sum_gram_chunks,
        dim=(rows, columns),
        inputs=[partials],
        outputs=[gram],
        device=partials.device,
    )
    return gram


def _warn_if_not_converged(result: tuple[int, float, float], iteration_cap: int, name: str) -> None:
    """
    Warn when conjugate gradient stopped unconverged: at its cap, or on a non-finite residual.

    Skipped under ``check_every=0``, where the three values are *device* arrays and
    inspecting them would cost the host sync that setting exists to avoid.

    That early return is also why the message says "residual norm" and not "squared residual": the
    squared form is what the *device* path carries, and this never reaches it. Every value this
    formats has already had its square root taken -- by ``warp.optim.linear.cg`` on the one-column
    path, and by ``_BatchedCg`` on the batched ones.
    """
    iterations, residual, atol = result
    if isinstance(iterations, wp.array):
        return
    residual_norm = float(residual)
    # Spelled as the negation of "inside", so a ``NaN`` residual counts as unsolved.
    if not residual_norm <= float(atol) and not math.isfinite(residual_norm):
        warnings.warn(
            f"{name}: conjugate gradient stopped on a non-finite residual norm "
            f"({residual_norm}); the result is not a solution. The operator or right-hand side "
            f"holds a non-finite value, or the operator is singular.",
            stacklevel=3,
        )
    elif not residual_norm <= float(atol) and int(iterations) >= iteration_cap:
        warnings.warn(
            f"{name}: conjugate gradient hit its {iteration_cap}-iteration cap with residual norm "
            f"{residual_norm:.3e} against tolerance {float(atol):.3e}; the result is "
            f"the last iterate, not a solution. The operator is likely ill-conditioned or "
            f"singular — consider ordito.laplacian.robust_laplacian, or a smaller step.",
            stacklevel=3,
        )


def _supported_check_every(check_every: int, warp_solver_device: wp.Device | None = None) -> int:
    """
    Substitute a host-side cadence for ``check_every=0`` where the device cannot test on device.

    ``warp.optim.linear`` implements ``check_every=0`` with ``wp.capture_while``; without
    conditional CUDA graphs it has nowhere to put the test and runs every solve to ``maxiter``
    instead. Falling back to [`CG_CHECK_EVERY_FALLBACK`][ordito.linalg.CG_CHECK_EVERY_FALLBACK]
    keeps the request's *meaning* (stop when converged) at the cost of its return type.

    ``warp_solver_device`` names the device of a solve ``warp.optim.linear`` runs itself. Before
    Warp 1.20 its CPU solvers ran ``check_every=0`` to ``maxiter`` whatever the CUDA driver
    supports (NVIDIA/warp GH-2222: 500 iterations for a 17-iteration system), so a CPU solve takes
    the cadence there too.
    """
    if check_every == 0 and (
        not wp.is_conditional_graph_supported()
        or (
            warp_solver_device is not None
            and warp_solver_device.is_cpu
            and not _WARP_CPU_SOLVERS_STOP_ON_DEVICE
        )
    ):
        return CG_CHECK_EVERY_FALLBACK
    return check_every


def _bsr_over(
    n_rows: int,
    n_cols: int,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[odt.Block, Any],
    nnz: int,
    *,
    row_counts: wp.array[wp.int32] | None = None,
) -> odt.BsrMatrix[odt.Block]:
    """
    Build a ``BsrMatrix`` over arrays that already hold its storage, allocating nothing.

    ``values``' dtype is the block type, and ``row_counts`` is ``None`` for the compact topology
    every caller here describes. The typed class is built directly rather than through
    ``wps.bsr_zeros``, which allocates three placeholder arrays and zeroes the offsets only for
    every one of them to be replaced; ``notify_nnz_changed`` is still Warp's documented entry
    point for storage assigned from outside ``warp.sparse``, and records ``nnz``.
    """
    matrix = odt.bsr_matrix_t(values.dtype)()
    matrix.nrow = n_rows
    matrix.ncol = n_cols
    matrix.offsets = offsets
    matrix.columns = columns
    matrix.values = values
    matrix.row_counts = row_counts
    matrix.notify_nnz_changed(nnz=nnz)
    return matrix


def _backward_error_blocks(n: int) -> int:
    """Row blocks ``kernels/linalg.backward_error_exceeds`` is launched over, for ``n`` rows."""
    rows = int(kernel_linalg.BACKWARD_ERROR_ROWS)
    return (n + rows - 1) // rows


def _interior_row_blocks(n: int) -> int:
    """Row blocks the free-free extraction's kernels are launched over, for ``n`` rows."""
    rows = int(kernel_linalg.INTERIOR_ROWS_PER_BLOCK)
    return (n + rows - 1) // rows


def _mg_row_blocks(n: int) -> int:
    """Row blocks a multigrid level's setup kernels are launched over, for ``n`` rows."""
    rows = int(kernel_mg.MG_ROWS_PER_BLOCK)
    return (n + rows - 1) // rows
