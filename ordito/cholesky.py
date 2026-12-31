"""
Sparse Cholesky factorization of symmetric positive-(semi-)definite operators, solved on the device.

[`sparse_cholesky`][ordito.cholesky.sparse_cholesky] orders the operator by nested dissection,
factors it level by level on the device and returns a
[`SparseCholesky`][ordito.cholesky.SparseCholesky] whose
[`solve`][ordito.cholesky.SparseCholesky.solve] is a fixed sequence of matrix-vector products,
recorded once and replayed. Where a Krylov solver's cost grows with the operator's condition number
and with the distance information must travel across the mesh, a factorization's does not: one
factor serves every later right-hand side and every operator of the same sparsity
([`refactor`][ordito.cholesky.SparseCholesky.refactor]).

Every solve is refined against the operator itself until its residual passes the requested test,
unless the caller asks for one solve against the factor alone.
A solution spanning hundreds of orders of magnitude -- the heat method's diffusions -- can be
solved *componentwise*, each entry to its own size, which no iteration controlled by a residual
norm achieves: on an M-matrix the factor and both triangular solves add terms of one sign, so no
entry is formed by cancellation.

A component of the operator's graph whose rows all sum to zero (a Laplacian's constant null space)
is solved up to that constant, which is then set to the initial guess's mean: the answer
unpreconditioned conjugate gradient gives from the same guess on a consistent right-hand side,
whose every step lies in the operator's range. A preconditioned solve fixes the constant
differently: [`solve_spd`][ordito.linalg.solve_spd]'s Jacobi steps leave that range, so its
answer can differ from this one by a constant on each such component. Remove each component's
mean before comparing the two.

Notes
-----
The ordering is geometric nested dissection when vertex coordinates are given and the same
bisection over breadth-first distances from three mutually far vertices otherwise. Rows of 1 024
entries or more (a fan's hub) take no part in the bisection and are eliminated last, so a vertex
whose neighbours span the mesh does not turn every separator into half of them. The numeric
factorization is multifrontal (Liu 1992); each supernode stores the inverse of its diagonal block
and the product of that inverse with its off-diagonal rows, so both triangular solves are
level-scheduled products with no substitution inside a level (the partitioned inverse of Alvarado,
Pothen and Schreiber 1993). Every sum is formed in a fixed order, with no float atomics, so solves
are reproducible on both devices.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, cast, overload

import numpy as np
import numpy.typing as npt
import warp as wp

import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    load_mathdx_kernel,
    read_array,
    read_scalar,
    read_values,
    record_device_loop,
    require_same_device,
    scoped_capture,
)
from ordito.graph import connected_component_labels
from ordito.kernels import array as kernel_array
from ordito.kernels import cholesky as kernel_cholesky
from ordito.kernels import grouping as kernel_grouping
from ordito.kernels import scatter as kernel_scatter

# Largest leaf of the nested-dissection tree, in rows, on CUDA and on the CPU device. There a leaf
# of 32 is 1.02-1.05x of a factorization and 1.05-1.25x of a refactorization, one of 8 no better.
CHOLESKY_LEAF_ROWS = 32
CHOLESKY_LEAF_ROWS_CPU = 16
# The top of each dissection tree is merged into one supernode while it holds at most this many
# rows: fewer levels for every solve, one dense front for the factorization. A front costs the cube
# of its rows on the CPU, which has nothing to gain from fewer levels: merging up to 512 took 10x
# the factorization of 500 rows, 5.5x of 1 000 and 2.6x of 5 000. On CUDA 256 was declined: it
# takes 0.66-0.95x of factoring up to 17 000 rows and 1.05-1.17x of each solve that follows.
CHOLESKY_TOP_ROWS = 512
CHOLESKY_TOP_ROWS_CPU = 64
# Device memory a factorization may take at its peak, in bytes -- what it holds once built plus the
# transient arena its first numeric factorization works in (or a first solve's scratch, when that
# is larger); ``sparse_cholesky`` refuses a larger one.
CHOLESKY_MEMORY_BUDGET = 4 << 30
# Refinement rounds a solve runs at most.
CHOLESKY_REFINE_ROUNDS = 12

# A row sums to "zero" below this fraction of its diagonal.
_SINGULAR_ROW_SUM = 1e-10
# Rows whose diagonal ``sparse_cholesky(negated=None)`` sums to choose the sign it tries first.
_SIGN_PROBE_ROWS = 64
# CUDA launch widths: the panel's tile factor (its latency is least at 64 lanes), the nested
# dissection's partials, and its bookkeeping block, whose packed tallies hold a chunk of at most
# 512 slots.
_PANEL_FACTOR_LANES = 64
_DISSECTION_LANES = 128
_BOOKKEEPING_LANES = 512
kernel_array.declare_block_dims(kernel_cholesky.__name__, (_DISSECTION_LANES, _BOOKKEEPING_LANES))
kernel_array.declare_block_dims(kernel_cholesky.factor_panel_tiled, (_PANEL_FACTOR_LANES,))


class NotPositiveDefiniteError(ValueError):
    """
    The operator met a pivot that is not positive: it is not definite, at least in ``float64``.

    Raised by [`sparse_cholesky`][ordito.cholesky.sparse_cholesky] and
    [`SparseCholesky.refactor`][ordito.cholesky.SparseCholesky.refactor]; a ``ValueError``, so a
    caller catching that sees it too. Distinct from the operator being too large to factor, which
    an iteration may still solve: a symmetric operator this cannot factor either way round is past
    what conjugate gradient converges on as well.

    Examples
    --------
    A cotangent Laplacian is negative semi-definite, so factoring it as given fails:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    L = od.laplacian.cotmatrix(vertices, faces, dtype=wp.float64)
    try:
        od.cholesky.sparse_cholesky(L)
        outcome = "factored"
    except od.cholesky.NotPositiveDefiniteError:
        outcome = "not positive definite"
    print(outcome)  # not positive definite
    ```
    """


class SparseCholesky:
    """
    A sparse Cholesky factorization on the device.

    Built by [`sparse_cholesky`][ordito.cholesky.sparse_cholesky].

    Attributes
    ----------
    n : int
        Rows of the factored operator.
    device : wp.context.Device
        Device the factor lives on.
    nbytes : int
        Device memory the factorization holds, in bytes: its analysis (shared with every
        factorization [`with_operator`][ordito.cholesky.SparseCholesky.with_operator] builds from
        it; [`held_nbytes`][ordito.cholesky.held_nbytes] counts it once), its factor, the scratch
        of every right-hand-side count solved so far, and the storage a repeated
        [`refactor`][ordito.cholesky.SparseCholesky.refactor] keeps. Building also takes a
        transient arena, not held, which
        [`CHOLESKY_MEMORY_BUDGET`][ordito.cholesky.CHOLESKY_MEMORY_BUDGET] counts.
    negated : bool
        Whether ``-matrix`` was factored (a negative semi-definite operator).
    expandable : bool
        Whether the analysis was built for
        [`with_expanded_operator`][ordito.cholesky.SparseCholesky.with_expanded_operator] to
        derive from (``sparse_cholesky(expandable=True)``).
    records_at_once : bool
        Whether a solve records its refinement graph on its first run (a factorization solved many
        times), rather than on its second against the same operator storage (the default: a
        one-shot solve then runs its rounds directly and records nothing).

    Examples
    --------
    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    system = od.heat.heat_operators(vertices, faces)[0]  # M - t L, float64
    factor = od.cholesky.sparse_cholesky(system, vertices)
    print(factor.n, factor.negated, factor.nbytes > 0)  # 162 False True
    ```
    """

    def __init__(self, plan: _Plan, matrix: odt.BsrMatrix[wp.float64], *, negated: bool) -> None:
        """Factor ``matrix`` (or its negation) over ``plan``'s structure."""
        self.negated = negated
        self.expandable = plan.granularity == 2
        self.records_at_once = False
        self.n = plan.n
        self.device = plan.device
        self.nbytes = plan.nbytes + _numeric_nbytes(plan.n, plan.block_entries)
        self._plan = plan
        self._numeric = _numeric(plan)
        self._solves: dict[int, _Solve] = {}
        self._matrix = matrix
        # A caller that refactors repeatedly gets stable storage: the operator copied into arrays
        # this factorization owns, the fronts arena kept, and the numeric factorization recorded
        # once and replayed, as the refined solve then is too (``_Solve.run`` replays for one
        # operator storage). Built on the first ``refactor`` after construction.
        self._stable: odt.BsrMatrix[wp.float64] | None = None
        self._fronts: wp.array[wp.float64] | None = None
        self._factor_graph: Any = None
        # Whether the numeric factor is one ``solve`` may use: false from a ``refactor`` that
        # raised until one that succeeds.
        self._valid = False
        self._constructing = True
        self.refactor(matrix)
        self._constructing = False

    def refactor(self, matrix: odt.BsrMatrix[wp.float64], *, retain: bool = True) -> None:
        """
        Factor a new operator of the same sparsity pattern in place.

        If the new operator is not positive definite, the factorization holds no usable factor
        afterwards: [`solve`][ordito.cholesky.SparseCholesky.solve] raises until a later
        ``refactor`` succeeds.

        Parameters
        ----------
        matrix
            ``(n, n)`` symmetric ``float64`` operator whose stored pattern is the one this
            factorization was built for (the same row offsets and column indices). Only its
            shape and its storage's sizes are checked; another pattern of as many stored entries
            is not detected and factors a wrong operator.
        retain
            Keep storage for refactoring again (the default): the operator's values copied into
            arrays this factorization owns, its front storage, and the factorization recorded
            once on the CUDA device and replayed by every later ``refactor``. ``False`` factors
            with transient storage, as construction does, for a last refactor: solves then read
            ``matrix`` itself, which must stay alive and unchanged while it is solved.

        Raises
        ------
        ValueError
            If ``matrix`` is not ``(n, n)`` scalar ``float64``, or stores fewer entries than the
            pattern this factorization was built for.
        NotPositiveDefiniteError
            If the operator is not positive definite on its non-singular components (a pivot that
            is not positive).
        RuntimeError
            If ``matrix`` is not on this factorization's device.

        Examples
        --------
        The heat system at another diffusion time has the same pattern, so the analysis is reused:

        ```python
        import warp as wp

        import ordito as od

        vertices, faces = od.creation.icosphere(subdivisions=2)
        factor = od.cholesky.sparse_cholesky(od.heat.heat_operators(vertices, faces, t=0.01)[0])
        factor.refactor(od.heat.heat_operators(vertices, faces, t=0.1)[0])
        mass = od.laplacian.mass_matrix_entries(vertices, faces, dtype=wp.float64)
        solution = wp.zeros_like(mass)
        factor.solve(mass, solution)  # (M - t L) 1 = M 1
        print(f"{solution.numpy().min():.6f} {solution.numpy().max():.6f}")  # 1.000000 1.000000
        ```
        """
        require_same_device(matrix=matrix, factor=self)
        _require_plan_pattern(self._plan, matrix, "SparseCholesky.refactor")
        plan = self._plan
        sign = -1.0 if self.negated else 1.0
        # The factor is overwritten from here on: unusable until the pivots are read back good.
        self._valid = False
        if self._constructing or not retain:
            _factor(plan, matrix, self._numeric, sign)
        else:
            # ``matrix``'s values into this factorization's own storage of its pattern.
            stable = self._stable
            if stable is None:
                stable = odt.bsr_matrix_t(wp.float64)()
                stable.nrow, stable.ncol = int(matrix.nrow), int(matrix.ncol)
                stable.offsets = _launch.clone(matrix.offsets)
                stable.columns = _launch.clone(matrix.columns)
                stable.values = _launch.clone(matrix.values)
                stable.row_counts = None
                stable.notify_nnz_changed(nnz=int(matrix.nnz))
                self.nbytes += sum(
                    held.capacity for held in (stable.offsets, stable.columns, stable.values)
                )
                self._stable = stable
            elif plan.n_stored:
                # The pattern's entries only: a caller's storage may be larger than the pattern.
                _launch.copy(stable.values, matrix.values, count=plan.n_stored)
            matrix = stable
            fronts = self._fronts
            if fronts is None:
                fronts = self._fronts = _launch.empty(
                    plan.front_entries, dtype=wp.float64, device=self.device
                )
                self.nbytes += 8 * plan.front_entries
            device = wp.get_device(self.device)
            if device.is_cuda:
                if self._factor_graph is None:
                    with scoped_capture(device) as capture:
                        _factor(plan, matrix, self._numeric, sign, fronts)
                    self._factor_graph = capture.graph
                wp.capture_launch(self._factor_graph)
            else:
                _factor(plan, matrix, self._numeric, sign, fronts)
        # Read back: a bad pivot raises, and whether any component is singular decides whether
        # the solves project a null space at all -- both in one read.
        bad_pivot, singular = read_values(self._numeric.status, 0, 2)
        if bad_pivot != 0:
            raise NotPositiveDefiniteError("sparse_cholesky: the operator is not positive definite")
        self._numeric.any_singular = singular != 0
        self._matrix = matrix
        for solve in self._solves.values():
            solve.matrix = matrix
        self._valid = True

    def with_operator(
        self, matrix: odt.BsrMatrix[wp.float64], *, negated: bool | None = None
    ) -> SparseCholesky:
        """
        Factor another operator of this one's sparsity pattern, sharing this analysis.

        Only the numeric factorization is paid: the ordering and every structure map are this
        factorization's, held by both. The two factorizations are independent otherwise.

        Parameters
        ----------
        matrix
            ``(n, n)`` symmetric ``float64`` operator stored over the pattern this factorization
            was built for (the same row offsets and column indices; checked as
            [`refactor`][ordito.cholesky.SparseCholesky.refactor] checks it).
        negated
            As [`sparse_cholesky`][ordito.cholesky.sparse_cholesky] takes it: ``None`` factors
            whichever sign is positive definite.

        Returns
        -------
        SparseCholesky
            The new factorization.

        Raises
        ------
        ValueError
            If ``matrix`` is not ``(n, n)`` scalar ``float64``, or stores fewer entries than the
            pattern this factorization was built for.
        NotPositiveDefiniteError
            If the operator (with ``negated=None``: either sign of it) is not positive definite.
        RuntimeError
            If ``matrix`` is not on this factorization's device.

        Examples
        --------
        Two diffusion times, one analysis, two independent factorizations:

        ```python
        import ordito as od

        vertices, faces = od.creation.icosphere(subdivisions=2)
        short = od.cholesky.sparse_cholesky(od.heat.heat_operators(vertices, faces, t=0.01)[0])
        long = short.with_operator(od.heat.heat_operators(vertices, faces, t=0.1)[0])
        print(long is short, long.n)  # False 162
        ```
        """
        require_same_device(matrix=matrix, factor=self)
        _require_plan_pattern(self._plan, matrix, "SparseCholesky.with_operator")
        return _factored(self._plan, matrix, negated, analysed=False)

    def with_expanded_operator(
        self, matrix: odt.BsrMatrix[wp.float64], *, negated: bool | None = None
    ) -> SparseCholesky:
        """
        Factor an operator over this pattern's 2 x 2 block expansion, deriving its analysis.

        ``matrix`` is a ``wp.mat22d`` operator stored over this factorization's pattern, as
        [`scalar_expansion`][ordito.array.scalar_expansion] presents it: unknown ``i`` becomes
        unknowns ``2 * i`` and ``2 * i + 1``. Those two are eliminated one after the other where
        ``i`` was, so the expansion's analysis is this one's with every supernode and every row of
        its structure doubled: no ordering or symbolic analysis of its own is run. The new
        factorization holds its own analysis, and is independent of this one otherwise. Its
        supernodes are twice this one's: as fine as an analysis of the expansion's own when this
        one was built ``expandable`` (see [`sparse_cholesky`][ordito.cholesky.sparse_cholesky]),
        coarser, with more fill, otherwise.

        Parameters
        ----------
        matrix
            ``(2 * n, 2 * n)`` symmetric ``float64`` operator stored over the 2 x 2 block
            expansion of the pattern this factorization was built for. Only its shape and its
            storage's sizes are checked, as
            [`refactor`][ordito.cholesky.SparseCholesky.refactor] checks them.
        negated
            As [`sparse_cholesky`][ordito.cholesky.sparse_cholesky] takes it: ``None`` factors
            whichever sign is positive definite.

        Returns
        -------
        SparseCholesky
            The factorization of ``matrix``.

        Raises
        ------
        ValueError
            If ``matrix`` is not ``(2 * n, 2 * n)`` scalar ``float64``, stores fewer entries than
            the expanded pattern, or the factorization's peak device memory would exceed
            [`CHOLESKY_MEMORY_BUDGET`][ordito.cholesky.CHOLESKY_MEMORY_BUDGET].
        NotPositiveDefiniteError
            If the operator (with ``negated=None``: either sign of it) is not positive definite.
        RuntimeError
            If ``matrix`` is not on this factorization's device.

        Examples
        --------
        The vector heat system is stored over the scalar heat system's pattern, by blocks:

        ```python
        import ordito as od

        vertices, faces = od.creation.icosphere(subdivisions=2)
        vector_system, scalar_operators = od.heat.vector_heat_operators(vertices, faces)[:2]
        heat = od.cholesky.sparse_cholesky(scalar_operators[0], vertices, expandable=True)
        tangent = heat.with_expanded_operator(od.array.scalar_expansion(vector_system))
        print(heat.n, tangent.n)  # 162 324
        ```
        """
        require_same_device(matrix=matrix, factor=self)
        _require_plan_pattern(
            self._plan, matrix, "SparseCholesky.with_expanded_operator", expanded=True
        )
        plan = _analyse(matrix, None, None, expanding=self._plan)
        assert isinstance(plan, _Plan)
        return _factored(plan, matrix, negated, analysed=True)

    def solve(
        self,
        rhs: odt.ArrayNd,
        solution: odt.ArrayNd,
        *,
        tol: float = 1e-12,
        componentwise: bool = False,
        refine: bool = True,
    ) -> None:
        """
        Solve the factored system for one or several right-hand sides, refined in ``float64``.

        Parameters
        ----------
        rhs
            ``(n,)`` right-hand side, or ``(n_columns, n)`` ``float64`` columns solved together.
        solution
            Same shape as ``rhs``: the initial guess, overwritten with the answer. Refinement
            starts from it, so a guess that already passes ``tol`` costs one residual and no
            triangular solve; on a singular component it supplies the constant (see the module
            notes). Ignored with ``refine=False``, which starts from zero.
        tol
            Refinement stops once every row's residual passes the backward-error test
            ``|b - A x|_i <= tol * max(s_i, max_j |b_j|)``, with ``s_i = (|A| |x| + |b|)_i`` the
            row's Oettli-Prager scale and ``max_j |b_j|`` the column's largest right-hand-side
            entry -- or, with ``componentwise``, ``|b - A x|_i <= tol * s_i``. A row dropped to
            pin a singular component is exempt; a residual that is not a number never passes.
            At most [`CHOLESKY_REFINE_ROUNDS`][ordito.cholesky.CHOLESKY_REFINE_ROUNDS]
            refinement solves run: a solution still failing the test then is returned as it
            stands, without a warning.
        componentwise
            Refine every entry to its own size: for solutions spanning many orders of magnitude.
        refine
            ``False`` solves once against the factor alone, from a zero guess, with no residual
            test (``tol`` and ``componentwise`` are then not read): the refined solve's first
            round, for a caller whose own iteration absorbs the factor's rounding, such as a
            descent that only needs a direction. On a singular component the constant is then
            zero's.

        Raises
        ------
        ValueError
            If ``rhs`` or ``solution`` is not ``float64`` of a matching shape.
        RuntimeError
            If ``rhs`` and ``solution`` are not on this factorization's device, or the last
            [`refactor`][ordito.cholesky.SparseCholesky.refactor] raised, leaving no factor.

        Examples
        --------
        Two right-hand sides solved together: ``(M - t L) c = c M 1`` for a constant ``c``:

        ```python
        import numpy as np
        import warp as wp

        import ordito as od

        vertices, faces = od.creation.icosphere(subdivisions=2)
        factor = od.cholesky.sparse_cholesky(od.heat.heat_operators(vertices, faces)[0], vertices)
        mass = od.laplacian.mass_matrix_entries(vertices, faces, dtype=wp.float64).numpy()
        rhs = wp.array(np.stack([mass, 2.0 * mass]), dtype=wp.float64)
        solution = wp.zeros_like(rhs)
        factor.solve(rhs, solution)
        print(solution.numpy().mean(axis=1).round(6))  # [1. 2.]
        ```
        """
        require_same_device(rhs=rhs, solution=solution, factor=self)
        if not self._valid:
            raise RuntimeError(
                "SparseCholesky.solve: the last refactor failed and left no factor; refactor "
                "with a positive definite operator first"
            )
        if rhs.dtype != wp.float64 or solution.dtype != wp.float64 or rhs.shape != solution.shape:
            raise ValueError("SparseCholesky.solve takes float64 rhs and solution of one shape")
        n_columns = 1 if rhs.ndim == 1 else int(rhs.shape[0])
        if int(rhs.shape[-1]) != self.n:
            raise ValueError(
                f"SparseCholesky.solve: rhs has {rhs.shape[-1]} rows, expected {self.n}"
            )
        if self.n == 0 or n_columns == 0:
            return
        key = (n_columns, float(tol), bool(componentwise), bool(refine))
        solve = self._solves.get(n_columns)
        if solve is None or solve.key != key:
            plan = self._plan
            solve_nbytes = _solve_nbytes(
                n_columns, plan.n, plan.n_pairs, plan.chunk_bound, plan.n_components
            )
            if solve is not None:
                self.nbytes -= solve_nbytes
            solve = _Solve(
                self._plan,
                self._numeric,
                self._matrix,
                n_columns,
                float(tol),
                bool(componentwise),
                -1.0 if self.negated else 1.0,
                refine=bool(refine),
            )
            self._solves[n_columns] = solve
            self.nbytes += solve_nbytes
        solve.run(rhs.flatten(), solution.flatten(), self.records_at_once)


def sparse_cholesky(
    matrix: odt.BsrMatrix[wp.float64],
    coordinates: wp.array[wp.vec3] | None = None,
    *,
    negated: bool | None = False,
    expandable: bool = False,
) -> SparseCholesky:
    """
    Sparse Cholesky factorization of a symmetric positive-(semi-)definite ``float64`` operator.

    Orders the operator by nested dissection, factors it on the device and returns the
    factorization, whose [`solve`][ordito.cholesky.SparseCholesky.solve] answers any later
    right-hand side in a fixed number of device passes. The ordering and the symbolic analysis run
    on the device too, reading back a few small counts per level of the dissection. The analysis
    belongs to the returned factorization: [`refactor`][ordito.cholesky.SparseCholesky.refactor]
    reuses it for another operator of the same pattern, and nothing is kept across calls.

    Parameters
    ----------
    matrix
        ``(n, n)`` symmetric scalar ``float64`` operator, positive definite apart from components
        whose rows all sum to zero (solved up to a constant, see the module notes). Its stored
        pattern must be symmetric too: where ``(i, j)`` is stored, so is ``(j, i)``.
    coordinates
        ``(n,)`` positions of the rows, for a geometric ordering: a mesh's vertices for a vertex
        operator. When ``None``, the ordering is computed from the pattern alone.
    negated
        Factor ``-matrix`` instead, for a negative (semi-)definite operator such as
        [`cotmatrix`][ordito.laplacian.cotmatrix]; solves still answer ``matrix x = rhs``. When
        ``None``, factor whichever of ``matrix`` and ``-matrix`` is positive definite, over one
        analysis: the sign of the leading diagonal is tried first.
    expandable
        Order with leaves and merged tops of half
        [`CHOLESKY_LEAF_ROWS`][ordito.cholesky.CHOLESKY_LEAF_ROWS] and
        [`CHOLESKY_TOP_ROWS`][ordito.cholesky.CHOLESKY_TOP_ROWS] rows (or the CPU's
        [`CHOLESKY_LEAF_ROWS_CPU`][ordito.cholesky.CHOLESKY_LEAF_ROWS_CPU] and
        [`CHOLESKY_TOP_ROWS_CPU`][ordito.cholesky.CHOLESKY_TOP_ROWS_CPU]), for a factorization whose
        [`with_expanded_operator`][ordito.cholesky.SparseCholesky.with_expanded_operator] will
        derive a 2 x 2 block expansion's analysis: doubled, its supernodes are then as fine as an
        ordering of the expansion's own rows.

    Returns
    -------
    SparseCholesky
        The factorization, on ``matrix.device``.

    Raises
    ------
    ValueError
        If ``matrix`` is not square scalar ``float64``, its stored pattern is not symmetric,
        ``coordinates`` does not have ``n`` rows, or the factorization's peak device memory would
        exceed [`CHOLESKY_MEMORY_BUDGET`][ordito.cholesky.CHOLESKY_MEMORY_BUDGET].
    NotPositiveDefiniteError
        If the operator is not positive definite (with ``negated=None``: neither sign is).
    RuntimeError
        If ``matrix`` and ``coordinates`` are not on one device.

    See Also
    --------
    [`SparseCholesky`][ordito.cholesky.SparseCholesky]
    [`solve_spd`][ordito.linalg.solve_spd]

    Examples
    --------
    The heat method's system ``M - t L`` maps the constant ``1`` to the lumped masses, since every
    row of ``L`` sums to zero; solving against the masses recovers it:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    system = od.heat.heat_operators(vertices, faces)[0]  # M - t L, float64
    factor = od.cholesky.sparse_cholesky(system, vertices)
    mass = od.laplacian.mass_matrix_entries(vertices, faces, dtype=wp.float64)
    solution = wp.zeros_like(mass)
    factor.solve(mass, solution)
    print(f"{solution.numpy().min():.6f} {solution.numpy().max():.6f}")  # 1.000000 1.000000
    ```

    A cotangent Laplacian is negative semi-definite: ``negated=None`` finds the sign, and the
    singular constant component is solved up to a constant:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(6, 6))
    L = od.laplacian.cotmatrix(vertices, faces, dtype=wp.float64)
    factor = od.cholesky.sparse_cholesky(L, vertices, negated=None)
    print(factor.negated)  # True
    x = wp.array(vertices.numpy()[:, 0], dtype=wp.float64)
    solution = wp.zeros_like(x)
    factor.solve(L @ x, solution)
    print(np.ptp(solution.numpy() - x.numpy()) < 1e-9)  # True
    ```
    """
    require_same_device(matrix=matrix, coordinates=coordinates)
    granularity = 2 if expandable else 1
    plan = _plan_cholesky(matrix, coordinates, granularity=granularity)
    return _factored(plan, matrix, negated, analysed=True)


def sparse_cholesky_expanded(
    matrix: odt.BsrMatrix[wp.float64],
    expanded: odt.BsrMatrix[wp.float64],
    coordinates: wp.array[wp.vec3] | None = None,
    *,
    negated: bool | None = None,
) -> SparseCholesky:
    """
    Sparse Cholesky factorization of a 2 x 2 block expansion, ordered by its scalar pattern.

    The factorization ``sparse_cholesky(matrix, coordinates, expandable=True)`` followed by
    [`with_expanded_operator`][ordito.cholesky.SparseCholesky.with_expanded_operator] would
    return, without factoring ``matrix``: only its pattern is ordered and analysed, and
    ``expanded`` alone is factored. For a caller that needs the expansion's factorization and
    not the scalar one's, such as a ``wp.mat22d`` operator over a mesh's vertex pattern.

    Parameters
    ----------
    matrix
        ``(n, n)`` symmetric scalar ``float64`` operator whose stored pattern is ordered; its
        values are not read. The pattern must be symmetric, as
        [`sparse_cholesky`][ordito.cholesky.sparse_cholesky] requires.
    expanded
        ``(2 * n, 2 * n)`` symmetric ``float64`` operator stored over the 2 x 2 block expansion of
        ``matrix``'s pattern, as [`scalar_expansion`][ordito.array.scalar_expansion] presents a
        ``wp.mat22d`` operator: unknown ``i`` becomes unknowns ``2 * i`` and ``2 * i + 1``.
    coordinates
        ``(n,)`` positions of ``matrix``'s rows, for a geometric ordering. When ``None``, the
        ordering is computed from the pattern alone.
    negated
        As [`sparse_cholesky`][ordito.cholesky.sparse_cholesky] takes it: ``None`` factors
        whichever sign of ``expanded`` is positive definite.

    Returns
    -------
    SparseCholesky
        The factorization of ``expanded``, on ``matrix.device``.

    Raises
    ------
    ValueError
        If ``matrix`` is not square scalar ``float64``, its stored pattern is not symmetric,
        ``coordinates`` does not have ``n`` rows, ``expanded`` is not ``(2 * n, 2 * n)`` scalar
        ``float64`` or stores fewer entries than the expanded pattern, or the factorization's
        peak device memory would exceed
        [`CHOLESKY_MEMORY_BUDGET`][ordito.cholesky.CHOLESKY_MEMORY_BUDGET].
    NotPositiveDefiniteError
        If ``expanded`` (with ``negated=None``: either sign of it) is not positive definite.
    RuntimeError
        If ``matrix``, ``expanded`` and ``coordinates`` are not on one device.

    See Also
    --------
    [`sparse_cholesky`][ordito.cholesky.sparse_cholesky]
    [`with_expanded_operator`][ordito.cholesky.SparseCholesky.with_expanded_operator]
        The same expansion's factorization beside a factorization of ``matrix``.

    Examples
    --------
    The vector heat system is stored over the scalar heat system's pattern, by blocks:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    vector_system, scalar_operators = od.heat.vector_heat_operators(vertices, faces)[:2]
    expanded = od.array.scalar_expansion(vector_system)
    tangent = od.cholesky.sparse_cholesky_expanded(scalar_operators[0], expanded, vertices)
    print(tangent.n)  # 324
    ```
    """
    require_same_device(matrix=matrix, expanded=expanded, coordinates=coordinates)
    scalar = _plan_cholesky(matrix, coordinates, granularity=2)
    _require_plan_pattern(scalar, expanded, "sparse_cholesky_expanded", expanded=True)
    plan = _analyse(expanded, None, None, expanding=scalar)
    assert isinstance(plan, _Plan)
    return _factored(plan, expanded, negated, analysed=True)


def _factored(
    plan: _Plan, matrix: odt.BsrMatrix[wp.float64], negated: bool | None, *, analysed: bool
) -> SparseCholesky:
    """
    Factor ``matrix`` over ``plan``; ``negated=None`` tries the leading diagonal's sign first.

    ``analysed`` says ``matrix`` is the operator ``plan`` was built from, whose sign the analysis
    has already read (the plan's ``leading_negative``).
    """
    if negated is not None:
        return SparseCholesky(plan, matrix, negated=negated)
    first = plan.leading_negative
    if not analysed:
        # Whether the first rows' diagonal sums below zero: the sign a definite operator has.
        device = matrix.device
        total = _launch.empty(1, dtype=wp.float64, device=device)
        _launch.launch(
            kernel_cholesky.leading_diagonal_sum,
            dim=1,
            inputs=[matrix.offsets, matrix.columns, matrix.values,
                    wp.int32(min(int(matrix.nrow), _SIGN_PROBE_ROWS))],
            outputs=[total],
            device=device,
        )  # fmt: skip
        # Read back: which sign to factor first is the host's choice of launch arguments.
        first = float(read_scalar(total, 0)) < 0.0
    try:
        return SparseCholesky(plan, matrix, negated=first)
    except NotPositiveDefiniteError:
        # Retried outside the handler: the exception's traceback holds the first attempt (its
        # solve blocks and fronts), released once the handler ends, before the second allocates.
        pass
    return SparseCholesky(plan, matrix, negated=not first)


def _require_plan_pattern(
    plan: _Plan, matrix: odt.BsrMatrix[wp.float64], caller: str, expanded: bool = False
) -> None:
    """
    Raise unless ``matrix`` has the shape and storage of ``plan``'s pattern.

    With ``expanded``, of its 2 x 2 block expansion.
    """
    n = 2 * plan.n if expanded else plan.n
    rows, cols = int(matrix.nrow), int(matrix.ncol)
    if matrix.values.dtype != wp.float64 or rows != n or cols != n:
        raise ValueError(
            f"{caller}: expected an ({n}, {n}) scalar float64 operator, got "
            f"({rows}, {cols}) of {matrix.values.dtype.__name__}"
        )
    stored = 4 * plan.n_stored if expanded else plan.n_stored
    if matrix.offsets.size < n + 1 or min(matrix.columns.size, matrix.values.size) < stored:
        raise ValueError(
            f"{caller}: the operator stores fewer entries than the {stored} of "
            "the pattern this factorization was built for"
        )


def held_nbytes(factorizations: Iterable[SparseCholesky]) -> int:
    """
    Device memory several factorizations hold together, in bytes: a shared analysis counted once.

    Each factorization's [`nbytes`][ordito.cholesky.SparseCholesky] counts its analysis, which
    every factorization built from it by
    [`with_operator`][ordito.cholesky.SparseCholesky.with_operator] holds too; summing ``nbytes``
    counts that analysis once a factorization.

    Parameters
    ----------
    factorizations
        The factorizations, each counted once however often it appears.

    Returns
    -------
    int
        The bytes of every distinct allocation the factorizations hold.

    Examples
    --------
    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    short = od.cholesky.sparse_cholesky(od.heat.heat_operators(vertices, faces, t=0.01)[0])
    long = short.with_operator(od.heat.heat_operators(vertices, faces, t=0.1)[0])
    together = od.cholesky.held_nbytes([short, long])
    print(short.nbytes < together < short.nbytes + long.nbytes)  # True
    ```
    """
    analyses: dict[int, int] = {}
    own = 0
    for factor in {id(factor): factor for factor in factorizations}.values():
        # The analysis is this module's own state of a factorization.
        plan = factor._plan  # pyright: ignore[reportPrivateUsage]
        analyses[id(plan)] = plan.nbytes
        own += factor.nbytes - plan.nbytes
    return own + sum(analyses.values())


def factorization_nbytes(
    matrix: odt.BsrMatrix[wp.float64], coordinates: wp.array[wp.vec3] | None = None
) -> int:
    """
    Peak device memory [`sparse_cholesky`][ordito.cholesky.sparse_cholesky] would take, in bytes.

    What the factorization holds once built plus the transient arena its first numeric
    factorization works in (or a first solve's scratch, when that is larger): the figure
    ``sparse_cholesky`` compares with
    [`CHOLESKY_MEMORY_BUDGET`][ordito.cholesky.CHOLESKY_MEMORY_BUDGET]. Found by the ordering and
    the symbolic analysis alone, which stop there, so asking costs most of an analysis and no
    factorization, and is answered whatever the budget.

    Parameters
    ----------
    matrix
        ``(n, n)`` symmetric scalar ``float64`` operator, as ``sparse_cholesky`` takes it.
    coordinates
        ``(n,)`` positions of the rows for the ordering, as ``sparse_cholesky`` takes them.

    Returns
    -------
    int
        The bytes; ``sparse_cholesky`` refuses the operator exactly when this exceeds
        ``CHOLESKY_MEMORY_BUDGET``.

    Raises
    ------
    ValueError
        If ``matrix`` is not square scalar ``float64``, or ``coordinates`` does not have ``n``
        rows.
    RuntimeError
        If ``matrix`` and ``coordinates`` are not on one device.

    See Also
    --------
    [`sparse_cholesky`][ordito.cholesky.sparse_cholesky]

    Examples
    --------
    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    system = od.heat.heat_operators(vertices, faces)[0]  # M - t L, float64
    needed = od.cholesky.factorization_nbytes(system, vertices)
    print(needed < od.cholesky.CHOLESKY_MEMORY_BUDGET)  # True
    ```
    """
    require_same_device(matrix=matrix, coordinates=coordinates)
    return _plan_cholesky(matrix, coordinates, probe=True)


@overload
def _plan_cholesky(
    matrix: odt.BsrMatrix[wp.float64],
    coordinates: wp.array[wp.vec3] | None = None,
    *,
    granularity: int = 1,
    probe: Literal[False] = False,
) -> _Plan: ...
@overload
def _plan_cholesky(
    matrix: odt.BsrMatrix[wp.float64],
    coordinates: wp.array[wp.vec3] | None = None,
    *,
    granularity: int = 1,
    probe: Literal[True],
) -> int: ...
def _plan_cholesky(
    matrix: odt.BsrMatrix[wp.float64],
    coordinates: wp.array[wp.vec3] | None = None,
    *,
    granularity: int = 1,
    probe: bool = False,
) -> _Plan | int:
    """
    Return the symbolic half of ``sparse_cholesky``: ordering, structure, every device map.

    With ``probe``, the analysis stops once it knows the factorization's peak memory and returns
    it, refusing nothing and building no map.
    """
    if matrix.values.dtype != wp.float64 or int(matrix.nrow) != int(matrix.ncol):
        raise ValueError("sparse_cholesky factors a square scalar float64 operator")
    n = int(matrix.nrow)
    if coordinates is not None and coordinates.size != n:
        raise ValueError(f"sparse_cholesky: coordinates has {coordinates.size} rows, expected {n}")
    labels = (
        connected_component_labels(matrix)
        if n > 0
        else _launch.empty(0, dtype=wp.int32, device=matrix.device)
    )
    if coordinates is None:
        coordinates = _landmark_coordinates(matrix, labels)
    return _analyse(matrix, coordinates, labels, granularity=granularity, probe=probe)


class _Levels(NamedTuple):
    """The CUDA device's launches a level, and the maps they read."""

    # Each component's pinned diagonal in the fronts arena.
    component_diagonal: wp.array[wp.int64]
    extend: list[list[tuple[wp.array[wp.int32], int]]]
    big: list[tuple[wp.array[wp.int32], list[tuple[int, int]], int, int]]
    # Each level's solve launches -- its gathered rows, its solve-block rows (forward) or its
    # columns (backward) -- and the lanes forming each row (column) together.
    forward: list[tuple[int, int, int, int, int]]
    backward: list[tuple[int, int, int]]
    # The forward gather's rows, offsets and pairs, and each solve-block row's chunk count,
    # target and supernode.
    forward_maps: tuple[
        wp.array[wp.int32],
        wp.array[wp.int32],
        wp.array[wp.int32],
        tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32]],
    ]
    # Each column's first chunk, chunk count and supernode.
    backward_maps: tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32]]
    panel_inverse: wp.array[wp.float64]
    panel_inverse_tiles: wp.array[wp.float64]
    panel_scratch: odt.Array2dFloat64


class _Serial(NamedTuple):
    """The CPU device's order of the fronts, one after another (``kernels/cholesky``)."""

    # The supernodes in postorder, each one's first child and next sibling (``-1``: none), and
    # where its Schur complement waits on the stack of fronts.
    order: wp.array[wp.int32]
    child_first: wp.array[wp.int32]
    child_next: wp.array[wp.int32]
    complement_offset: wp.array[wp.int64]
    # The operator's lower entries by front.
    entry_order: wp.array[wp.int32]
    entry_offsets: wp.array[wp.int32]


class _Plan(NamedTuple):
    """
    Device maps for one sparsity pattern: factorization arenas, scatter maps, solve tasks.

    Built once by ``_analyse`` and never written afterwards: every factorization of the pattern
    (``SparseCholesky.with_operator``) holds the same plan.
    """

    n: int
    device: wp.DeviceLike
    granularity: int
    n_levels: int
    # Whether the analysed operator's leading diagonal is negative: the sign to factor first.
    leading_negative: bool
    # The fronts' storage: all of them on CUDA, the stack's peak on the CPU device.
    front_entries: int
    block_entries: int
    n_stored: int
    n_pairs: int
    chunk_bound: int
    n_components: int
    # Device memory the plan holds, in bytes.
    nbytes: int
    labels: wp.array[wp.int32]
    component_rows: wp.array[wp.int32]
    component_label: wp.array[wp.int32]
    component_offsets: wp.array[wp.int32]
    component_last: wp.array[wp.int32]
    chunk_offsets: wp.array[wp.int32]
    perm: wp.array[wp.int32]
    owner: wp.array[wp.int32]
    ncol: wp.array[wp.int32]
    c0: wp.array[wp.int32]
    front_size: wp.array[wp.int32]
    parent: wp.array[wp.int32]
    front_offset: wp.array[wp.int64]
    block_offset: wp.array[wp.int64]
    rows: wp.array[wp.int32]
    row_offsets: wp.array[wp.int32]
    parent_local: wp.array[wp.int32]
    entry_source: wp.array[wp.int32]
    entry_target: wp.array[wp.int64]
    entry_row: wp.array[wp.int32]
    entry_col: wp.array[wp.int32]
    # One of the two, by the device; an empty operator's is ``levels`` on both.
    levels: _Levels | None
    serial: _Serial | None


def _analyse(
    matrix: odt.BsrMatrix[wp.float64],
    coordinates: wp.array[wp.vec3] | None,
    labels: wp.array[wp.int32] | None,
    *,
    granularity: int = 1,
    expanding: _Plan | None = None,
    probe: bool = False,
) -> _Plan | int:
    """
    Analyse ``matrix``'s pattern, ordered by ``coordinates`` with components ``labels``.

    The dissection's leaves and each tree's merged top hold at most ``CHOLESKY_LEAF_ROWS`` and
    ``CHOLESKY_TOP_ROWS`` rows (the CPU's ``*_CPU``) divided by ``granularity``. With
    ``expanding``, ``matrix`` is the 2 x 2 block expansion of that plan's pattern and the analysis
    is derived from that plan's (``_expanded_structure``): ``coordinates``, ``labels`` and
    ``granularity`` are not read. With ``probe``, it stops at the budget test and returns the first
    factorization's peak device memory instead, refusing nothing.
    """
    n = int(matrix.nrow)
    device = matrix.device
    granularity = 1 if expanding is not None else granularity
    if n == 0:
        plan = _empty_plan(
            device,
            granularity,
            _launch.empty(0, dtype=wp.int32, device=device) if labels is None else labels,
        )
        # The first factorization's peak device memory.
        return 0 if probe else plan
    offsets, columns = matrix.offsets, matrix.columns
    components: tuple[wp.array[wp.int32], ...] = ()
    if expanding is not None:
        s, labels, component_rows = _expanded_structure(expanding, offsets, columns)
    else:
        assert coordinates is not None
        assert labels is not None
        # Components, for the singular-component pins and the null-space projection: the rows
        # in label order (one stable sort) and the run starts' scan, issued ahead of the
        # dissection so the component count is read with the structure's counts.
        component_rows = _launch.empty(2 * n, dtype=wp.int32, device=device)
        component_keys, flags, ends = _carve(wp.int32, [2 * n, n, n], device, zeroed=False)
        _launch.launch(
            kernel_grouping.KEYS_AND_IDENTITY[wp.int32],
            dim=n,
            inputs=[labels],
            outputs=[component_keys, component_rows],
            device=device,
        )
        _launch.radix_sort_pairs(component_keys, component_rows, n, end_bit=_bits(n))
        _launch.launch(
            kernel_grouping.MARK_SORTED_RUN_STARTS[wp.int32],
            dim=n,
            inputs=[component_keys],
            outputs=[flags],
            device=device,
        )
        _launch.array_scan(flags, ends, inclusive=True)
        components = (component_keys, flags, ends)
        cuda = wp.get_device(device).is_cuda
        leaf_rows = CHOLESKY_LEAF_ROWS if cuda else CHOLESKY_LEAF_ROWS_CPU
        top_rows = CHOLESKY_TOP_ROWS if cuda else CHOLESKY_TOP_ROWS_CPU
        node, tree, state, depths = _nested_dissection(
            offsets, columns, n, coordinates, leaf_rows // granularity
        )
        s = _structure(
            offsets, columns, n, node, tree, state, depths, ends, top_rows // granularity
        )
    if not wp.get_device(device).is_cuda:
        return _serial_plan(
            matrix, s, labels, component_rows, components, granularity, expanding, probe=probe
        )
    n_sn, n_levels = s.n_sn, s.n_levels
    panel = kernel_cholesky.PANEL

    # The schedule, on the device: each supernode's front size and prefix-summed terms (front
    # and solve-block offsets, chunk bases, task totals), the level order (one sort by height),
    # the level-major prefixes the solve maps are laid out by, the extend-add groups (children
    # by parent, then by ``(height, slot)``) and every level's panel work.
    sn_bits = _bits(n_sn * (n_sn + 1) * (n_levels + 1))
    sentinel = wp.uint64((1 << sn_bits) - 1)
    header = kernel_cholesky.SCHEDULE_HEADER
    fields = kernel_cholesky.LEVEL_FIELDS
    work_base = header + (n_levels + 1) * fields
    work_fields = kernel_cholesky.PANEL_WORK_FIELDS
    # Kept: each supernode's front size and clamped parent, the level order and the extend-add
    # members (both at their sorts' width), and the front and solve-block offsets. Scratch: the
    # children's values, the level statistics, the terms' split, the extend-add groups and the
    # schedule, zeroed as one; the three sorts' keys.
    front_size, parent_clamped, level_nodes_all, members = _carve(
        wp.int32, [n_sn, n_sn, 2 * n_sn, 2 * n_sn], device, zeroed=False
    )
    front_offsets, block_offsets = _carve(wp.int64, [n_sn + 1, n_sn + 1], device, zeroed=False)
    schedule_size = work_base + n_levels + work_fields * (n // panel + 1) + 4 * n_sn
    scratch_sizes = [2 * n_sn, 3 * n_levels, n_sn + 1, n_sn + 1, 4 * (n_sn + 1), n_sn, n_sn,
                     4 * n_sn, schedule_size]  # fmt: skip
    (child_values, level_stats_flat, f_base_d, b_base_d, level_offsets_flat, column_base_d,
     group_ends, groups_flat, schedule) = _carve(wp.int32, scratch_sizes, device)  # fmt: skip
    level_keys, child_keys, sibling_sorted = _carve(
        wp.uint64, [2 * n_sn, 2 * n_sn, 2 * n_sn], device, zeroed=False
    )
    # Every slot written by the launch below, the leading zero by its first thread.
    terms = _launch.empty(n_sn + 1, dtype=kernel_cholesky.front_terms, device=device)
    level_stats = odt.as_array2d(level_stats_flat.reshape((n_levels, 3)), wp.int32)
    _launch.launch(
        kernel_cholesky.front_terms_and_keys,
        dim=n_sn,
        inputs=[s.ncol, s.nrow, s.height, s.parent, sentinel],
        outputs=[front_size, parent_clamped, terms, level_keys, level_nodes_all,
                 child_keys, child_values, level_stats],
        device=device,
    )  # fmt: skip
    _launch.radix_sort_pairs(
        level_keys, level_nodes_all, n_sn, end_bit=_bits(n_sn * (n_levels + 1))
    )
    _launch.radix_sort_pairs(child_keys, child_values, n_sn, end_bit=sn_bits)
    level_nodes = _launch.view(level_nodes_all, 0, n_sn)
    _launch.launch(
        kernel_cholesky.level_terms,
        dim=n_sn,
        inputs=[level_nodes, s.ncol, front_size],
        outputs=[terms],
        device=device,
    )
    _launch.array_scan(terms, terms, inclusive=True)
    level_offsets = odt.as_array2d(level_offsets_flat.reshape((4, n_sn + 1)), wp.int32)
    _launch.launch(
        kernel_cholesky.split_terms,
        dim=n_sn + 1,
        inputs=[terms, level_nodes, _launch.view(child_keys, 0, n_sn),
                _launch.view(child_values, 0, n_sn), s.height, sentinel],
        outputs=[front_offsets, block_offsets, f_base_d, b_base_d, level_offsets,
                 column_base_d, sibling_sorted, members],
        device=device,
    )  # fmt: skip
    _launch.radix_sort_pairs(sibling_sorted, members, n_sn, end_bit=sn_bits)
    sibling_view = _launch.view(sibling_sorted, 0, n_sn)
    _launch.launch(
        kernel_cholesky.extend_group_flags,
        dim=n_sn,
        inputs=[sibling_view, sentinel],
        outputs=[group_ends],
        device=device,
    )
    _launch.array_scan(group_ends, group_ends, inclusive=True)
    groups = odt.as_array2d(groups_flat.reshape((n_sn, 4)), wp.int32)
    _launch.launch(
        kernel_cholesky.extend_group_tables,
        dim=n_sn,
        inputs=[sibling_view, members, group_ends, s.nrow, sentinel],
        outputs=[groups],
        device=device,
    )
    _launch.launch(
        kernel_cholesky.schedule_levels,
        dim=1,
        inputs=[level_stats, level_offsets, s.row_ends, group_ends, terms, offsets, columns,
                matrix.values, wp.int32(min(n, _SIGN_PROBE_ROWS))],
        outputs=[schedule],
        device=device,
    )  # fmt: skip
    _launch.launch(
        kernel_cholesky.schedule_work,
        dim=n_sn,
        inputs=[level_nodes, s.ncol, front_size, s.height, groups, wp.int32(n_levels)],
        outputs=[schedule],
        device=device,
    )
    # Read back, the analysis' last sync: the whole schedule at its bound, a few integers a
    # supernode -- the header (distinct rows, groups, panels and the terms' totals), which
    # sizes the rest (a row a level; the panels' work; the groups).
    table = read_array(schedule)
    head = [int(value) for value in table[:header]]
    n_rows, n_groups, n_panels = head[:3]
    leading_negative = head[int(kernel_cholesky.SCHEDULE_LEADING_NEGATIVE)] != 0
    terms_at = int(kernel_cholesky.SCHEDULE_TERMS)
    # The terms' totals: fronts and solve blocks; the other four (partial-product slots and
    # tasks, a layout the solve no longer stores) are not read.
    front_entries, block_entries = (
        (head[terms_at + 2 * k] << 31) + head[terms_at + 2 * k + 1] for k in range(2)
    )
    groups_base = work_base + work_fields * n_panels
    table = table[: groups_base + 4 * n_groups]
    levels = table[header:work_base].reshape(n_levels + 1, fields)
    work = [
        (int(entries), int(tiles))
        for entries, tiles in table[work_base:groups_base].reshape(n_panels, work_fields)
    ]
    group_table = table[groups_base:].reshape(n_groups, 4)
    last_terms = levels[n_levels]
    n_entries = s.n_entries
    n_r, n_c = int(last_terms[6]), int(last_terms[8])
    widest = max(int(levels[h][1]) for h in range(n_levels))
    n_components = s.n_components
    chunk_bound = n_components + n // kernel_cholesky.NULL_SPACE_CHUNK
    # The device memory the plan holds once built, before it allocates it: every array it keeps,
    # by its own allocation (a view counts its owner's).
    row_bytes = _row_nbytes(n, n_sn, expanded=expanding is not None)
    # Front sizes, parents and first rows; the level order (sort width); the front and solve-block
    # offsets; the extend-add members (sort width, all in one allocation).
    supernode_bytes = 3 * 4 * n_sn + 8 * n_sn + 2 * 8 * (n_sn + 1) + 8 * n_sn
    # The row structure (sized by the structure pairs); the parents' local rows; the forward
    # gather's pairs and offsets.
    structure_bytes = 4 * s.rows.size + 4 * (n_rows + 1) + 8 * n_rows + 4 * (n + 1)
    # The two solve maps (forward rows, backward columns). The front rows are at most
    # ``front_entries``, refused below long before an ``int32`` level sum could wrap.
    task_bytes = 12 * max(n_r, 0) + 16 * n_c
    # The panel inverses and their scratch.
    panel_bytes = 2 * 8 * widest * kernel_cholesky.PANEL**2
    # Each component's label, last row and diagonal slot; its offsets and its chunks' offsets.
    component_bytes = (4 + 4 + 8) * n_components + 2 * 4 * (n_components + 1)
    nbytes = (row_bytes + supernode_bytes + structure_bytes + 20 * n_entries + task_bytes
              + panel_bytes + component_bytes)  # fmt: skip
    # The budget is the first factorization's peak: what it holds plus the larger of the
    # transient fronts arena and a one-column solve's scratch. It also bounds every count the
    # maps index in ``int32``: each costs at least 8 bytes an item there, so one past ``2^31``
    # is past any budget below 16 GiB.
    solve_one = _solve_nbytes(1, n, max(n_rows, 1), chunk_bound, n_components)
    needed = nbytes + _numeric_nbytes(n, block_entries) + max(8 * front_entries, solve_one)
    if probe:
        return needed
    _refuse_over_budget(needed)
    front_offset = _launch.view(front_offsets, 0, n_sn)
    block_offset = _launch.view(block_offsets, 0, n_sn)
    ncol, c0, perm, owner = s.ncol, s.c0, s.perm, s.owner
    rows = _launch.view(s.rows, 0, n_rows + 1)
    row_offsets = s.row_offsets
    # Every table the plan keeps from here on, one allocation a dtype: the entry maps, the four
    # per-level solve maps, the forward gather's offsets and pairs, the component tables (each
    # component's label, start and last-eliminated row, its chunks' offsets, its pinned
    # diagonal in the fronts arena) and the panel inverses with their scratch.
    entry_target, component_diagonal = _carve(
        wp.int64, [n_entries, n_components], device, zeroed=False
    )
    (entry_source, entry_row, entry_col, parent_local,
     r_count, r_target, r_node, c_first, c_count, c_target, c_node, contribution_offsets,
     contribution_pairs,
     component_label, component_offsets, component_last,
     chunk_offsets) = _carve(
        wp.int32,
        [n_entries, n_entries, n_entries, n_rows + 1, *[n_r] * 3, *[n_c] * 4, n + 1, 2 * n_rows,
         n_components, n_components + 1, n_components, n_components + 1],
        device,
    )  # fmt: skip
    panel_inverse, panel_scratch = _carve(
        wp.float64, [widest * panel * panel] * 2, device, zeroed=False
    )
    sizes = [c0, ncol, front_size]
    _launch.launch(
        kernel_cholesky.write_lower_entries,
        dim=n,
        inputs=[offsets, columns, s.pos, owner, *sizes, front_offset, row_offsets, rows,
                s.entry_ends, wp.int32(1 if expanding is None else 0),
                *(components if expanding is None else (None,) * 3), component_rows],
        outputs=[entry_source, entry_target, entry_row, entry_col,
                 component_label, component_offsets, component_last],
        device=device,
    )  # fmt: skip
    # Each column's contributions (the row-structure entries naming it), listed level-major
    # by one stable sort: the forward gather's offsets and pairs. Their keys are written with
    # the parents' local rows, in one launch.
    if n_rows:
        contribution_keys, contribution_counts = _carve(wp.int32, [2 * n_rows, n], device)
        _launch.launch(
            kernel_cholesky.parent_locals,
            dim=n_rows,
            inputs=[rows, s.row_node, s.parent, *sizes, row_offsets, owner, column_base_d],
            outputs=[parent_local, contribution_keys, contribution_pairs, contribution_counts],
            device=device,
        )  # fmt: skip
        _launch.radix_sort_pairs(contribution_keys, contribution_pairs, n_rows, end_bit=_bits(n))
        _launch.array_scan(contribution_counts, contribution_offsets[1:], inclusive=True)
    extend: list[list[tuple[wp.array[wp.int32], int]]] = [[] for _ in range(n_levels)]
    for level, start, end, width in group_table.tolist():
        extend[level].append((_launch.view(members, start, end), width * (width + 1) // 2))
    # The two per-level solve maps, every level of both in one launch.
    _launch.launch(
        kernel_cholesky.solve_row_maps,
        dim=n_r + n_c,
        inputs=[level_nodes, odt.as_dense(level_offsets[1]), odt.as_dense(level_offsets[3]), ncol,
                front_size, c0, row_offsets, wp.int32(n_r)],
        outputs=[r_count, r_target, r_node, c_first, c_count, c_target, c_node],
        device=device,
    )  # fmt: skip
    # Each level's launches, from its schedule row: its fronts (a view of the level order),
    # the panels' work, the most rows below a first panel and the widest front; and its solve
    # maps as the ``[start, start + count)`` entries of the level-major arrays.
    big: list[tuple[wp.array[wp.int32], list[tuple[int, int]], int, int]] = []
    forward: list[tuple[int, int, int, int, int]] = []
    backward: list[tuple[int, int, int]] = []
    chunk = int(kernel_cholesky.CHUNK)
    for h in range(n_levels):
        start, count, panels, rows_below, max_ncol, _, r0, _, c0_, slot = (
            int(value) for value in levels[h]
        )
        r1, c1 = int(levels[h + 1][6]), int(levels[h + 1][8])
        big.append(
            (
                _launch.view(level_nodes, start, start + count),
                work[slot : slot + panels],
                max(rows_below, 1),
                max_ncol,
            )
        )
        # The lanes that form each of the level's solve-block rows (columns) together: a front
        # has at most ``max_ncol`` columns and ``rows_below + min(PANEL, max_ncol)`` rows.
        row_chunks = -(-max_ncol // chunk)
        column_chunks = -(-(rows_below + min(panel, max_ncol)) // chunk)
        forward.append((c0_, c1 - c0_, r0, r1 - r0, _solve_group(row_chunks)))
        backward.append((c0_, c1 - c0_, _solve_group(column_chunks)))
    forward_maps = (c_target, contribution_offsets, contribution_pairs, (r_count, r_target, r_node))
    backward_maps = (c_first, c_count, c_node)
    # ``factor_panel_tiled``'s panel inverses: one ``PANEL``-square tile a front of a level.
    panel_inverse_tiles = panel_inverse.reshape((widest * panel, panel))
    panel_scratch = odt.as_array2d(panel_scratch.reshape((widest * panel, panel)), wp.float64)
    # Each component's label, start and last-eliminated row (``write_lower_entries`` wrote
    # them from the scalar components).
    if expanding is not None:
        _launch_expanded_components(
            expanding, offsets, component_label, component_offsets, component_last
        )
    # The null-space projection's chunks: each component's rows in ``NULL_SPACE_CHUNK``s,
    # at most ``chunk_bound`` of them, so no count is read back. The same launch finds each
    # component's pinned diagonal in the fronts arena.
    _launch.launch(
        kernel_cholesky.component_chunks_and_diagonals,
        dim=n_components,
        inputs=[component_offsets, component_last, owner, front_offset, c0, front_size],
        outputs=[chunk_offsets, component_diagonal],
        device=device,
    )  # fmt: skip
    _launch.array_scan(chunk_offsets, chunk_offsets, inclusive=True)
    return _Plan(
        n=n,
        device=device,
        granularity=granularity,
        n_levels=n_levels,
        leading_negative=leading_negative,
        front_entries=front_entries,
        block_entries=block_entries,
        n_stored=s.n_stored,
        n_pairs=max(n_rows, 1),
        chunk_bound=chunk_bound,
        n_components=n_components,
        nbytes=nbytes,
        labels=labels,
        component_rows=component_rows,
        component_label=component_label,
        component_offsets=component_offsets,
        component_last=component_last,
        chunk_offsets=chunk_offsets,
        perm=perm,
        owner=owner,
        ncol=ncol,
        c0=c0,
        front_size=front_size,
        parent=parent_clamped,
        front_offset=front_offset,
        block_offset=block_offset,
        rows=rows,
        row_offsets=row_offsets,
        parent_local=parent_local,
        entry_source=entry_source,
        entry_target=entry_target,
        entry_row=entry_row,
        entry_col=entry_col,
        levels=_Levels(
            component_diagonal=component_diagonal,
            extend=extend,
            big=big,
            forward=forward,
            backward=backward,
            forward_maps=forward_maps,
            backward_maps=backward_maps,
            panel_inverse=panel_inverse,
            panel_inverse_tiles=panel_inverse_tiles,
            panel_scratch=panel_scratch,
        ),
        serial=None,
    )


def _serial_plan(
    matrix: odt.BsrMatrix[wp.float64],
    s: _Structure,
    labels: wp.array[wp.int32],
    component_rows: wp.array[wp.int32],
    components: tuple[wp.array[wp.int32], ...],
    granularity: int,
    expanding: _Plan | None,
    *,
    probe: bool,
) -> _Plan | int:
    """
    Plan a structure on the CPU device, which factors and solves front by front in one thread.

    It needs no level schedule and none of the solve maps ``_analyse`` builds for CUDA, whose
    arguments these are: ``components`` is the rows' sorted labels, run starts and their scan.
    """
    device = matrix.device
    n = int(matrix.nrow)
    n_sn, n_entries, n_components = s.n_sn, s.n_entries, s.n_components
    front_size, parent, order, child_first, child_next = _carve(
        wp.int32, [n_sn] * 5, device, zeroed=False
    )
    front_offset, complement_offset, block_offset = _carve(
        wp.int64, [n_sn] * 3, device, zeroed=False
    )
    totals = _launch.empty(kernel_cholesky.SERIAL_TOTALS, dtype=wp.int64, device=device)
    _launch.launch(
        kernel_cholesky.serial_fronts,
        dim=1,
        inputs=[s.ncol, s.nrow, s.parent, s.row_ends, matrix.offsets, matrix.columns,
                matrix.values, wp.int32(min(n, _SIGN_PROBE_ROWS)),
                _launch.empty(n_sn, dtype=wp.int32, device=device)],
        outputs=[front_size, parent, order, child_first, child_next, front_offset,
                 complement_offset, block_offset, totals],
        device=device,
    )  # fmt: skip
    # Read back, the analysis' last sync: what sizes the rest.
    front_entries, block_entries, n_rows, leading_negative = (
        int(value) for value in read_array(totals)
    )
    chunk_bound = n_components + n // kernel_cholesky.NULL_SPACE_CHUNK
    # The memory the plan holds once built, before it allocates it: the labels, orders and
    # columns; the supernodes' tables above with each one's first row; the row structure (sized by
    # the structure pairs) and the parents' local rows; the operator's lower entries, and their
    # order by front; the components' tables and their chunks' offsets.
    nbytes = (
        _row_nbytes(n, n_sn, expanded=expanding is not None)
        + (6 * 4 + 3 * 8) * n_sn
        + 4 * s.rows.size
        + 4 * (n_rows + 1)
        + (4 * 4 + 8) * n_entries
        + 4 * (n_sn + 1)
        + 2 * 4 * n_components
        + 2 * 4 * (n_components + 1)
    )
    # The first factorization's peak: what it holds plus the larger of the transient fronts and a
    # one-column solve's scratch. It also bounds every ``int32`` count, as in ``_analyse``.
    solve_one = _solve_nbytes(1, n, max(n_rows, 1), chunk_bound, n_components)
    needed = nbytes + _numeric_nbytes(n, block_entries) + max(8 * front_entries, solve_one)
    if probe:
        return needed
    _refuse_over_budget(needed)
    rows = _launch.view(s.rows, 0, n_rows + 1)
    entry_target = _launch.empty(n_entries, dtype=wp.int64, device=device)
    (entry_source, entry_row, entry_col, entry_order, entry_offsets, parent_local,
     component_label, component_offsets, component_last, chunk_offsets) = _carve(
        wp.int32,
        [*[n_entries] * 4, n_sn + 1, n_rows + 1, n_components, n_components + 1, n_components,
         n_components + 1],
        device,
    )  # fmt: skip
    # The entries' targets are relative to their front, which moves with the stack; so are the
    # pinned diagonals, which the factorization finds itself.
    no_offset, component_diagonal = _carve(wp.int64, [n_sn, n_components], device)
    _launch.launch(
        kernel_cholesky.write_lower_entries,
        dim=n,
        inputs=[matrix.offsets, matrix.columns, s.pos, s.owner, s.c0, s.ncol, front_size,
                no_offset, s.row_offsets, rows, s.entry_ends,
                wp.int32(1 if expanding is None else 0),
                *(components if expanding is None else (None,) * 3), component_rows],
        outputs=[entry_source, entry_target, entry_row, entry_col,
                 component_label, component_offsets, component_last],
        device=device,
    )  # fmt: skip
    _launch.launch(
        kernel_cholesky.serial_front_maps,
        dim=1,
        inputs=[rows, s.row_node, parent, s.c0, s.ncol, front_size, s.row_offsets, s.owner,
                entry_col, wp.int32(n_rows)],
        outputs=[parent_local, entry_order, entry_offsets],
        device=device,
    )  # fmt: skip
    if expanding is not None:
        _launch_expanded_components(
            expanding, matrix.offsets, component_label, component_offsets, component_last
        )
    _launch.launch(
        kernel_cholesky.component_chunks_and_diagonals,
        dim=n_components,
        inputs=[component_offsets, component_last, s.owner, no_offset, s.c0, front_size],
        outputs=[chunk_offsets, component_diagonal],
        device=device,
    )
    _launch.array_scan(chunk_offsets, chunk_offsets, inclusive=True)
    return _Plan(
        n=n,
        device=device,
        granularity=granularity,
        n_levels=s.n_levels,
        leading_negative=leading_negative != 0,
        front_entries=front_entries,
        block_entries=block_entries,
        n_stored=s.n_stored,
        n_pairs=max(n_rows, 1),
        chunk_bound=chunk_bound,
        n_components=n_components,
        nbytes=nbytes,
        labels=labels,
        component_rows=component_rows,
        component_label=component_label,
        component_offsets=component_offsets,
        component_last=component_last,
        chunk_offsets=chunk_offsets,
        perm=s.perm,
        owner=s.owner,
        ncol=s.ncol,
        c0=s.c0,
        front_size=front_size,
        parent=parent,
        front_offset=front_offset,
        block_offset=block_offset,
        rows=rows,
        row_offsets=s.row_offsets,
        parent_local=parent_local,
        entry_source=entry_source,
        entry_target=entry_target,
        entry_row=entry_row,
        entry_col=entry_col,
        levels=None,
        serial=_Serial(
            order=order,
            child_first=child_first,
            child_next=child_next,
            complement_offset=complement_offset,
            entry_order=entry_order,
            entry_offsets=entry_offsets,
        ),
    )


def _row_nbytes(n: int, n_sn: int, *, expanded: bool) -> int:
    """
    Device memory of a plan's per-row tables and its supernodes' columns, in bytes.

    Labels; the components' rows and the elimination order (both of sort width); owners, columns
    and first columns. An expanded plan (``_expanded_structure``) sorts none of them, and sizes
    columns and first columns by its supernodes.
    """
    return 4 * n * 4 + 2 * 4 * n_sn if expanded else 4 * n + 8 * n + 8 * n + 3 * 4 * n


def _refuse_over_budget(needed: int) -> None:
    """Raise when a first factorization's peak of ``needed`` bytes is past the budget."""
    if needed > CHOLESKY_MEMORY_BUDGET:
        raise ValueError(
            f"sparse_cholesky: the factorization needs {needed} bytes, above "
            f"CHOLESKY_MEMORY_BUDGET ({CHOLESKY_MEMORY_BUDGET})"
        )


def _launch_expanded_components(
    expanding: _Plan,
    offsets: wp.array[wp.int32],
    component_label: wp.array[wp.int32],
    component_offsets: wp.array[wp.int32],
    component_last: wp.array[wp.int32],
) -> None:
    """Write an expanded plan's component tables from ``expanding``'s scalar ones."""
    _launch.launch(
        kernel_cholesky.expanded_component_tables,
        dim=expanding.n_components,
        inputs=[offsets, expanding.component_label, expanding.component_offsets,
                expanding.component_rows, expanding.component_last],
        outputs=[component_label, component_offsets, component_last],
        device=expanding.device,
    )  # fmt: skip


def _solve_group(chunks: int) -> int:
    """
    Return the lanes a level's solve launch gives each row of at most ``chunks`` chunks.

    The next power of two at or above ``chunks``, at most ``kernel_cholesky.SOLVE_GROUP_LANES``:
    lanes then stride a longer row's chunks.
    """
    lanes = 1
    while lanes < min(chunks, kernel_cholesky.SOLVE_GROUP_LANES):
        lanes *= 2
    return lanes


def _empty_plan(device: wp.DeviceLike, granularity: int, labels: wp.array[wp.int32]) -> _Plan:
    """Plan an operator with no rows: every table empty, no level, no component."""

    def empty(dtype: Any) -> wp.array[Any]:
        return _launch.empty(0, dtype=dtype, device=device)

    perm, owner, ncol, c0, front_size, parent = (empty(wp.int32) for _ in range(6))
    front_offset, block_offset = empty(wp.int64), empty(wp.int64)
    rows = _launch.zeros(1, dtype=wp.int32, device=device)
    row_offsets = empty(wp.int32)
    entry_source, entry_row, entry_col = (empty(wp.int32) for _ in range(3))
    entry_target = empty(wp.int64)
    parent_local = _launch.zeros(1, dtype=wp.int32, device=device)
    nothing = empty(wp.int32)
    forward_maps = (nothing, _launch.zeros(1, dtype=wp.int32, device=device), nothing,
                    (nothing, nothing, nothing))  # fmt: skip
    backward_maps = (nothing, nothing, nothing)
    panel_inverse = _launch.empty(256, dtype=wp.float64, device=device)
    panel_inverse_tiles = panel_inverse.reshape((16, 16))
    panel_scratch = odt.empty_2d((16, 16), wp.float64, device=device)
    component_rows = nothing
    component_label = nothing
    component_offsets = _launch.zeros(1, dtype=wp.int32, device=device)
    chunk_offsets = _launch.zeros(1, dtype=wp.int32, device=device)
    component_last = nothing
    nbytes = sum(
        held.capacity
        for held in (rows, parent_local, forward_maps[1], panel_inverse, panel_scratch,
                     component_offsets, chunk_offsets)
    )  # fmt: skip
    return _Plan(
        n=0,
        device=device,
        granularity=granularity,
        n_levels=0,
        leading_negative=False,
        front_entries=0,
        block_entries=0,
        n_stored=0,
        n_pairs=1,
        chunk_bound=0,
        n_components=0,
        nbytes=nbytes,
        labels=labels,
        component_rows=component_rows,
        component_label=component_label,
        component_offsets=component_offsets,
        component_last=component_last,
        chunk_offsets=chunk_offsets,
        perm=perm,
        owner=owner,
        ncol=ncol,
        c0=c0,
        front_size=front_size,
        parent=parent,
        front_offset=front_offset,
        block_offset=block_offset,
        rows=rows,
        row_offsets=row_offsets,
        parent_local=parent_local,
        entry_source=entry_source,
        entry_target=entry_target,
        entry_row=entry_row,
        entry_col=entry_col,
        levels=_Levels(
            component_diagonal=empty(wp.int64),
            extend=[],
            big=[],
            forward=[],
            backward=[],
            forward_maps=forward_maps,
            backward_maps=backward_maps,
            panel_inverse=panel_inverse,
            panel_inverse_tiles=panel_inverse_tiles,
            panel_scratch=panel_scratch,
        ),
        serial=None,
    )


def _numeric(plan: _Plan) -> _Numeric:
    """
    Allocate the per-factorization state of ``plan``'s pattern.

    Uninitialized: every factorization starts with ``_factor``, which clears ``status`` and
    ``blocks``, seeds ``singular`` and writes every row of ``pinned`` and ``dropped`` before
    anything reads them.
    """
    n, device = plan.n, plan.device
    # A bad pivot (``status`` slot 0) and whether any component is singular (slot 1).
    singular, pinned, dropped, status = _carve(wp.int32, [n, n, n, 2], device, zeroed=False)
    return _Numeric(
        singular=singular,
        pinned=pinned,
        dropped=dropped,
        status=status,
        blocks=_launch.empty(plan.block_entries, dtype=wp.float64, device=device),
    )


def _numeric_nbytes(n: int, block_entries: int) -> int:
    """Device memory ``_numeric`` allocates for a plan of ``n`` rows, in bytes."""
    return 12 * n + 8 + 8 * block_entries


def _solve_nbytes(n_columns: int, n: int, n_pairs: int, chunk_bound: int, n_components: int) -> int:
    """Device memory one ``n_columns`` solve configuration (``_Solve``) allocates, in bytes."""
    # ``rhs``, ``solution``, ``initial`` and ``residual``, and the work's ``gathered``,
    # ``forward`` and ``correction``: seven ``n * n_columns`` arrays.
    per_column = 7 * n + 1 + n_pairs
    null_space = max(chunk_bound * n_columns, 1) + max(n_components * n_columns, 1)
    return 8 * (per_column * n_columns + null_space) + 12


def _factor(
    plan: _Plan,
    matrix: odt.BsrMatrix[wp.float64],
    numeric: _Numeric,
    sign: float,
    fronts: wp.array[wp.float64] | None = None,
) -> None:
    """
    Numeric factorization of ``matrix`` into ``blocks``; ``status`` flags a bad pivot.

    The fronts arena is ``fronts`` when given (zeroed here; nothing is allocated, so the
    launches can be recorded), else allocated for this factorization alone.
    """
    device = plan.device
    n = plan.n
    if plan.serial is not None:
        # The CPU device: the whole sequence below in one thread, a front after another.
        if fronts is None:
            fronts = _launch.empty(plan.front_entries, dtype=wp.float64, device=device)
        serial = plan.serial
        _launch.launch(
            kernel_cholesky.factor_serial,
            dim=1,
            inputs=[matrix.offsets, matrix.columns, matrix.values, plan.labels,
                    wp.float64(_SINGULAR_ROW_SUM), plan.component_label, plan.component_last,
                    plan.perm, plan.entry_source, plan.entry_target, plan.entry_row,
                    plan.entry_col, serial.entry_order, serial.entry_offsets, wp.float64(sign),
                    serial.order, serial.child_first, serial.child_next, plan.front_offset,
                    serial.complement_offset, plan.c0, plan.ncol, plan.front_size,
                    plan.block_offset, plan.row_offsets, plan.parent_local],
            outputs=[numeric.singular, numeric.pinned, numeric.dropped, fronts,
                     numeric.blocks, numeric.status],
            device=device,
        )  # fmt: skip
        return
    levels = plan.levels
    assert levels is not None
    _launch.zero_(numeric.status)
    _launch.fill_(numeric.singular, 1)
    _launch.zero_(numeric.blocks)
    _launch.launch(
        kernel_cholesky.mark_components_and_seed_blocks,
        dim=n,
        inputs=[matrix.offsets, matrix.columns, matrix.values, plan.labels,
                wp.float64(_SINGULAR_ROW_SUM), plan.block_offset, plan.front_size, plan.owner,
                plan.c0],
        outputs=[numeric.blocks, numeric.singular, numeric.pinned, numeric.dropped],
        device=device,
    )  # fmt: skip
    if fronts is None:
        fronts = _launch.zeros(plan.front_entries, dtype=wp.float64, device=device)
    else:
        _launch.zero_(fronts)
    _launch.launch(
        kernel_cholesky.pin_singular_components,
        dim=plan.n_components,
        inputs=[plan.component_label, plan.component_last, plan.perm, numeric.singular,
                levels.component_diagonal],
        outputs=[numeric.pinned, numeric.dropped, fronts, numeric.status],
        device=device,
    )  # fmt: skip
    _launch.launch(
        kernel_cholesky.scatter_entries,
        dim=plan.entry_source.size,
        inputs=[matrix.values, plan.entry_source, plan.entry_target, plan.entry_row,
                plan.entry_col, numeric.pinned, wp.float64(sign)],
        outputs=[fronts],
        device=device,
    )  # fmt: skip
    tables = [plan.front_offset, plan.ncol, plan.front_size]
    panel = kernel_cholesky.PANEL
    for h in range(plan.n_levels):
        nodes, work, rows_below, max_ncol = levels.big[h]
        load_mathdx_kernel(kernel_cholesky.factor_panel_tiled, device, _PANEL_FACTOR_LANES)
        for p, (entries, tiles) in enumerate(work):
            row_dim = (nodes.size, rows_below + min((p + 1) * panel, max_ncol))
            # The diagonal block as a tile, and the rows by its inverse. Three launches a
            # panel: the factor is device-bound, and every fusion measured (the next block
            # factored inside the update or rows launch, or per row group) slowed it. The
            # tile factor's latency is least at 64 lanes.
            _launch.launch_tiled(
                kernel_cholesky.factor_panel_tiled,
                dim=[nodes.size],
                inputs=[nodes, *tables, wp.int32(p), fronts, numeric.status, levels.panel_scratch],
                outputs=[levels.panel_inverse_tiles],
                block_dim=_PANEL_FACTOR_LANES,
                device=device,
            )
            _launch.launch_tiled(
                kernel_cholesky.panel_rows_inverse,
                dim=[nodes.size, -(-row_dim[1] // panel)],
                inputs=[nodes, plan.front_offset, plan.ncol, plan.front_size,
                        plan.block_offset, wp.int32(p), wp.int32(rows_below),
                        levels.panel_inverse, fronts, numeric.blocks],
                block_dim=panel * panel,
                device=device,
            )  # fmt: skip
            tiled = (
                tiles >= kernel_cholesky.UPDATE_TILES_MIN_FRONT
                and nodes.size * tiles >= kernel_cholesky.UPDATE_TILES_MIN_THREADS
            )
            _launch.launch(
                kernel_cholesky.update_panel_tiles
                if tiled
                else kernel_cholesky.update_panel_entries,
                dim=(nodes.size, tiles if tiled else entries),
                inputs=[nodes, *tables, plan.block_offset, wp.int32(p), fronts, numeric.blocks],
                device=device,
                block_dim=kernel_cholesky.UPDATE_TILES_BLOCK_DIM if tiled else 256,
            )
        for children, width in levels.extend[h]:
            _launch.launch(
                kernel_cholesky.extend_add,
                dim=(children.size, width),
                inputs=[children, plan.parent, plan.front_offset, plan.ncol, plan.front_size,
                        plan.row_offsets, plan.parent_local, fronts],
                device=device,
            )  # fmt: skip


@dataclass
class _Numeric:
    """One factorization's state: its solve blocks, pins and pivot status."""

    singular: wp.array[wp.int32]
    pinned: wp.array[wp.int32]
    dropped: wp.array[wp.int32]
    status: wp.array[wp.int32]
    blocks: wp.array[wp.float64]
    any_singular: bool = True


@dataclass
class _Work:
    """Scratch of one solve configuration."""

    gathered: wp.array[wp.float64]
    forward: wp.array[wp.float64]
    correction: wp.array[wp.float64]
    pair_values: wp.array[wp.float64]


class _Solve:
    """One right-hand-side count's refined solve, recorded once on CUDA and replayed."""

    def __init__(
        self,
        plan: _Plan,
        numeric: _Numeric,
        matrix: odt.BsrMatrix[wp.float64],
        n_columns: int,
        tol: float,
        componentwise: bool,
        sign: float,
        *,
        refine: bool = True,
    ) -> None:
        device = plan.device
        self.sign = sign
        total = plan.n * n_columns
        self.key = (n_columns, tol, componentwise, refine)
        self.plan, self.numeric, self.matrix, self.n_columns = plan, numeric, matrix, n_columns
        self.tol, self.componentwise, self.refine = tol, componentwise, refine
        # Written before any read: a recording of this storage has ``run`` copy in ``rhs`` and
        # ``solution``, ``_body`` zeroes ``rhs_scale``, ``refine_start`` writes all of ``solution``,
        # the state and (where the null space reads it) ``initial``, and every ``residual_test`` all
        # of ``residual``; the work's scratch starts zeroed. One allocation.
        (self.rhs, self.solution, self.initial, self.residual, self.rhs_scale,
         self.null_space_partials, self.null_space_means, *work) = _carve(
            wp.float64,
            [total, total, total, total, n_columns, max(plan.chunk_bound * n_columns, 1),
             max(plan.n_components * n_columns, 1), total, total, total,
             plan.n_pairs * n_columns],
            device,
        )  # fmt: skip
        self.state = _launch.empty(3, dtype=wp.int32, device=device)
        # ``wp.capture_while`` reads the condition slot, the state's first.
        self.condition = cast("wp.array[int]", self.state[0:1])
        self.work = _Work(*work)
        self.graph: Any = None
        self.recorded_for: Any = None
        # The recording against a caller's own ``(rhs, solution)``, and the buffers last run.
        self.caller_graph: Any = None
        self.caller_recorded_for: Any = None
        self.ran_for: Any = None
        self.ran_with: Any = None

    def _test(self, rhs: wp.array[wp.float64], solution: wp.array[wp.float64]) -> None:
        plan, device = self.plan, self.plan.device
        matrix = self.matrix
        # The CPU device runs the launch's threads in turn, so its last thread closes the round;
        # elsewhere ``refine_advance`` does, after every thread.
        cuda = wp.get_device(device).is_cuda
        _launch.launch(
            kernel_cholesky.residual_test,
            dim=(plan.n, self.n_columns),
            inputs=[matrix.offsets, matrix.columns, matrix.values, solution, rhs,
                    self.rhs_scale, self.numeric.dropped, wp.float64(self.sign), wp.int32(plan.n),
                    wp.float64(self.tol), wp.int32(1 if self.componentwise else 0),
                    wp.int32(-1 if cuda else CHOLESKY_REFINE_ROUNDS), self.state],
            outputs=[self.residual],
            device=device,
        )  # fmt: skip
        if cuda:
            _launch.launch(
                kernel_cholesky.refine_advance,
                dim=1,
                inputs=[wp.int32(CHOLESKY_REFINE_ROUNDS), self.state],
                device=device,
            )

    def _body(self, rhs: wp.array[wp.float64], solution: wp.array[wp.float64]) -> None:
        """Refine ``solution`` against ``rhs``, from the initial guess it holds."""
        plan, device = self.plan, self.plan.device
        null_space = bool(plan.n_components and self.numeric.any_singular)

        def refinement_round() -> None:
            _triangular_solve(
                plan, self.residual, self.n_columns, self.work, self.numeric, solution
            )
            self._test(rhs, solution)

        if not self.refine:
            # One triangular solve from a zero guess: the refinement's first round, untested.
            _launch.launch(
                kernel_cholesky.unrefined_start,
                dim=(plan.n, self.n_columns),
                inputs=[rhs, wp.float64(self.sign), wp.int32(plan.n),
                        wp.int32(1 if null_space else 0)],
                outputs=[self.residual, solution, self.initial],
                device=device,
            )  # fmt: skip
            _triangular_solve(
                plan, self.residual, self.n_columns, self.work, self.numeric, solution
            )
        else:
            # Refinement starts from the caller's solution: a warm start that already passes the
            # test costs one residual and no triangular solve. ``refine_start`` keeps the guess in
            # ``initial`` for the null space's constant, which reads it after the refinement.
            _launch.zero_(self.rhs_scale)
            _launch.launch(
                kernel_cholesky.refine_start,
                dim=(plan.n, self.n_columns),
                inputs=[
                    rhs,
                    wp.int32(plan.n),
                    self.state,
                    self.rhs_scale,
                    wp.int32(1 if self.componentwise else 0),
                    solution,
                    wp.int32(1 if null_space else 0),
                ],
                outputs=[solution, self.initial],
                device=device,
            )
            self._test(rhs, solution)
            wp.capture_while(self.condition, refinement_round)
        if null_space:
            # The chunk sums and the shift run over the whole device, not a block per component:
            # a mesh's one component is every row. Between them one thread a component adds its
            # chunks, in order, into its mean.
            chunk_bound = wp.int32(plan.chunk_bound)
            singular = self.numeric.singular
            if not wp.get_device(device).is_cuda:
                # The CPU device runs the three launches' threads in turn: one launch.
                _launch.launch_tiled(
                    kernel_cholesky.null_space_serial,
                    dim=[1],
                    inputs=[plan.component_offsets, plan.component_rows, plan.component_label,
                            plan.chunk_offsets, chunk_bound, wp.int32(self.n_columns), singular,
                            self.initial, wp.int32(plan.n), self.null_space_partials,
                            self.null_space_means, solution],
                    block_dim=1,
                    device=device,
                )  # fmt: skip
                return
            _launch.launch_tiled(
                kernel_cholesky.null_space_partials,
                dim=[plan.chunk_bound * self.n_columns],
                inputs=[plan.component_offsets, plan.component_rows, plan.component_label,
                        plan.chunk_offsets, chunk_bound, singular, self.initial, solution,
                        wp.int32(plan.n)],
                outputs=[self.null_space_partials],
                block_dim=256,
                device=device,
            )  # fmt: skip
            _launch.launch(
                kernel_cholesky.null_space_means,
                dim=(plan.n_components, self.n_columns),
                inputs=[plan.component_offsets, plan.component_label, plan.chunk_offsets,
                        chunk_bound, singular, self.null_space_partials],
                outputs=[self.null_space_means],
                device=device,
            )  # fmt: skip
            _launch.launch(
                kernel_cholesky.null_space_shift,
                dim=(plan.n, self.n_columns),
                inputs=[plan.component_offsets, plan.component_rows, plan.component_label,
                        singular, self.null_space_means, wp.int32(plan.n), solution],
                device=device,
            )  # fmt: skip

    def run(self, rhs: wp.array[wp.float64], solution: wp.array[wp.float64], at_once: bool) -> None:
        device = wp.get_device(self.plan.device)
        # The storage a recording replays: the operator's device pointers, which the graph holds
        # (an array's ``id`` can be reused by a new array at another address).
        identity = (
            self.matrix.offsets.ptr,
            self.matrix.columns.ptr,
            self.matrix.values.ptr,
            self.numeric.any_singular,
        )
        # Recorded on the second run against one operator storage, not the first, unless the
        # factorization says it is solved many times: a one-shot solve (a verified fallback, a call
        # that drops its factorization) runs its few refinement rounds directly, one four-byte
        # read each, rather than paying a recording it never replays.
        repeat = at_once or self.ran_for == identity
        self.ran_for = identity
        buffers = (rhs.ptr, solution.ptr)
        same_buffers = self.ran_with == buffers
        self.ran_with = buffers
        if device.is_cuda and wp.is_conditional_graph_supported() and repeat:
            if self.caller_graph is not None and self.caller_recorded_for == (identity, buffers):
                wp.capture_launch(self.caller_graph)
                return
            # A caller solving into the same buffers again (or one solved many times, whose
            # buffers are fixed) is recorded against them, once per operator storage: the replay
            # then copies nothing. Not once this storage has a recording of its own: a caller
            # passing fresh buffers already took that one, and the allocator handing the same
            # addresses back later is no promise of more. Any other recording replays this
            # solve's own storage, the caller's arrays copied in and out.
            if (
                (same_buffers or at_once)
                and (self.graph is None or self.recorded_for != identity)
                and (self.caller_recorded_for is None or self.caller_recorded_for[0] != identity)
                and not _overlap(rhs, solution)
            ):
                with scoped_capture(device) as capture:
                    self._body(rhs, solution)
                self.caller_graph = capture.graph
                self.caller_recorded_for = (identity, buffers)
                wp.capture_launch(self.caller_graph)
                return
            _launch.copy(self.rhs, rhs)
            _launch.copy(self.solution, solution)
            if self.graph is None or self.recorded_for != identity:
                with scoped_capture(device) as capture:
                    self._body(self.rhs, self.solution)
                self.graph = capture.graph
                self.recorded_for = identity
            wp.capture_launch(self.graph)
            _launch.copy(solution, self.solution)
        elif _overlap(rhs, solution):
            _launch.copy(self.rhs, rhs)
            self._body(self.rhs, solution)
        else:
            # Run directly: the refinement reads the caller's right-hand side and refines into
            # the caller's solution.
            self._body(rhs, solution)


def _triangular_solve(
    plan: _Plan,
    rhs: wp.array[wp.float64],
    n_columns: int,
    work: _Work,
    numeric: _Numeric,
    solution: wp.array[wp.float64],
) -> None:
    """
    ``work.correction = A^{-1} rhs`` in the permuted order, from the factored blocks.

    The correction is also added to ``solution`` at the operator's rows, as each level of the
    backward sweep finishes its entries.
    """
    device = plan.device
    n = wp.int32(plan.n)
    npairs = wp.int32(plan.n_pairs)
    nodes = (plan.ncol, plan.front_size, plan.c0, plan.block_offset, plan.row_offsets)
    if plan.serial is not None:
        # The CPU device: both sweeps in one launch, a front at a time.
        _launch.launch(
            kernel_cholesky.solve_fronts_serial,
            dim=1,
            inputs=[wp.int32(n_columns), rhs, plan.perm, numeric.pinned, *nodes, plan.rows,
                    numeric.blocks, n, npairs, solution, work.gathered, work.forward,
                    work.pair_values],
            outputs=[work.correction],
            device=device,
        )  # fmt: skip
        return
    levels = plan.levels
    assert levels is not None
    c_target, contribution_offsets, contribution_pairs, (r_count, r_target, r_node) = (
        levels.forward_maps
    )
    c_first, c_count, c_node = levels.backward_maps
    for row_start, n_rows, block_row_start, n_block_rows, lanes in levels.forward:
        _launch.launch(
            kernel_cholesky.forward_gather,
            dim=(n_rows, n_columns),
            inputs=[c_target, rhs, plan.perm, numeric.pinned, contribution_offsets,
                    contribution_pairs, work.pair_values, n, npairs, wp.int32(row_start)],
            outputs=[work.gathered],
            device=device,
        )  # fmt: skip
        padded = _whole_warps(n_block_rows * lanes)
        _launch.launch(
            kernel_cholesky.forward_rows,
            dim=padded * n_columns,
            inputs=[r_count, r_target, r_node, *nodes, numeric.blocks, work.gathered, n,
                    npairs, wp.int32(block_row_start), wp.int32(n_block_rows), wp.int32(lanes),
                    wp.int32(padded)],
            outputs=[work.forward, work.pair_values],
            device=device,
            block_dim=128,
        )  # fmt: skip
    for row_start, n_rows, lanes in reversed(levels.backward):
        padded = _whole_warps(n_rows * lanes)
        _launch.launch(
            kernel_cholesky.backward_columns,
            dim=padded * n_columns,
            inputs=[c_first, c_count, c_target, c_node, *nodes, plan.rows, numeric.pinned,
                    numeric.blocks, work.forward, plan.perm, solution, n, wp.int32(row_start),
                    wp.int32(n_rows), wp.int32(lanes), wp.int32(padded)],
            outputs=[work.correction],
            device=device,
            block_dim=128,
        )  # fmt: skip


def _whole_warps(threads: int) -> int:
    """Round a grouped solve launch's threads a column up to whole warps (its groups' shuffles)."""
    return -(-threads // 32) * 32


def _overlap(a: wp.array[Any], b: wp.array[Any]) -> bool:
    """Whether two contiguous 1-D arrays share any byte of memory."""
    a_ptr, b_ptr = a.ptr, b.ptr
    if a_ptr is None or b_ptr is None:
        return False
    a_end = a_ptr + wp.types.type_size_in_bytes(a.dtype) * a.size
    b_end = b_ptr + wp.types.type_size_in_bytes(b.dtype) * b.size
    return a_ptr < b_end and b_ptr < a_end


def _structure(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    n: int,
    node: wp.array[wp.int32],
    tree: odt.Array2dInt32,
    state: wp.array[wp.int32],
    depths: int,
    component_ends: wp.array[wp.int32],
    top_rows: int,
) -> _Structure:
    """
    Merge each tree's top, lay the supernodes out in postorder and derive the row structure.

    All on the device, from the dissection's tree: one read of the counts that size what
    follows (supernodes, levels, structure pairs, lower entries and, from ``component_ends``,
    components) with the stored entry count and the pattern's symmetry flag, and the row
    structure's distinct count left on the device for the schedule's.
    """
    device = node.device
    # Supernodes: each tree's top merged into its root while it holds at most
    # ``top_rows`` rows, whole depths at a time (the root's at least), every other node
    # a supernode of its own; the groups in elimination order (one sort of the nodes by their
    # group's first position, then their own), each supernode's columns, parent and height.
    width = depths + 2
    # The tables the factorization keeps (each position's owner, each supernode's columns and
    # first column, the elimination order at its sort's width) in one zeroed allocation, and the
    # analysis' int32 scratch in another. The heights are reset before the second count.
    owner, ncol, c0, vertices = _carve(wp.int32, [n, n, n, 2 * n], device)
    (depth_rows, nodes, node_start, node_supernode, kept, header, parent, column_end,
     dissection_height, keys, pos, ancestor, parent_up, height) = _carve(
        wp.int32,
        [n * width, 2 * n, n, n, n, int(kernel_cholesky.HEADER_SLOTS), n, n, n, 2 * n, n, n, n, n],
        device,
    )  # fmt: skip
    # The supernode groups' scanned flags, then each row's lower entries and structure pairs,
    # scanned as one.
    group_ends, entry_ends = _carve(wp.vec2i, [n, n], device, zeroed=False)
    _launch.launch(
        kernel_cholesky.top_depth_rows,
        dim=tree.shape[0],
        inputs=[tree, state, wp.int32(width)],
        outputs=[depth_rows],
        device=device,
    )
    group_bits = _bits((n + 1) * (n + 1))
    sentinel = wp.uint64((1 << group_bits) - 1)
    group_keys = _launch.empty(2 * n, dtype=wp.uint64, device=device)
    _launch.launch(
        kernel_cholesky.supernode_keys,
        dim=n,
        inputs=[tree, state, depth_rows, wp.int32(width), wp.int32(top_rows),
                wp.int32(n), sentinel],
        outputs=[group_keys, nodes],
        device=device,
    )  # fmt: skip
    _launch.radix_sort_pairs(group_keys, nodes, n, end_bit=group_bits)
    _launch.launch(
        kernel_cholesky.supernode_flags,
        dim=n,
        inputs=[group_keys, nodes, tree, state, wp.int32(n)],
        outputs=[group_ends],
        device=device,
    )
    _launch.array_scan(group_ends, group_ends, inclusive=True)
    _launch.launch(
        kernel_cholesky.supernode_tables,
        dim=n,
        inputs=[group_keys, nodes, group_ends, tree, state, wp.int32(n)],
        outputs=[node_start, node_supernode, c0, ncol, kept, header],
        device=device,
    )
    _launch.launch(
        kernel_cholesky.supernode_links,
        dim=n,
        inputs=[kept, tree, node_supernode, c0, ncol, header, node, node_start],
        outputs=[parent, column_end, keys, vertices, ancestor, parent_up],
        device=device,
    )
    # ``parent`` is the dissection tree's; its heights order the elimination tree's rounds below.
    _launch.launch(
        kernel_cholesky.supernode_heights,
        dim=n,
        inputs=[parent],
        outputs=[dissection_height, header],
        device=device,
    )
    _launch.radix_sort_pairs(keys, vertices, n, end_bit=_bits(n))
    _launch.launch(
        kernel_cholesky.scatter_positions,
        dim=n,
        inputs=[vertices, node, node_supernode],
        outputs=[pos, owner],
        device=device,
    )
    perm = odt.as_dense(vertices[:n])
    # The supernodal elimination tree, which the row structure and the factorization follow: one
    # round per dissection height, leaves first (``kernel_cholesky.elimination_tree_hook``). A
    # supernode's height in the dissection tree is below ``depths + 2``, its node's depth bound,
    # so that many rounds cover every height with no read of the count. The dissection's levels
    # are then reset and the heights taken again over the elimination tree.
    parent = parent_up
    if not wp.get_device(device).is_cuda:
        # The CPU device runs a launch's threads in turn: every round in one launch.
        _launch.launch(
            kernel_cholesky.elimination_tree_serial,
            dim=1,
            inputs=[offsets, columns, pos, owner, c0, dissection_height, wp.int32(n),
                    wp.int32(depths + 2), ancestor],
            outputs=[parent],
            device=device,
        )  # fmt: skip
    else:
        for level in range(depths + 2):
            _launch.launch(
                kernel_cholesky.elimination_tree_hook,
                dim=n,
                inputs=[offsets, columns, pos, owner, c0, dissection_height, wp.int32(level),
                        ancestor],
                outputs=[parent],
                device=device,
            )  # fmt: skip
    levels_slot = int(kernel_cholesky.HEADER_LEVELS)
    _launch.zero_(header[levels_slot : levels_slot + 1])
    _launch.launch(
        kernel_cholesky.supernode_heights,
        dim=n,
        inputs=[parent],
        outputs=[height, header],
        device=device,
    )
    # The operator's lower entries in the new order, for the entry maps and the estimate, whether
    # its pattern is structurally symmetric, and the row structure as paths: every operator
    # entry's row up the tree from its column's supernode to its own, all pairs written, sorted by
    # ``(height, supernode, row)`` and deduplicated once -- the rows level-major, each
    # supernode's ascending. Both counts in one launch and one scan. Declined (2026-11-08): the
    # counting pass staging its paths for the writing pass to copy (``array.stage_point``, as
    # ``geodesic_walk``'s walks do): the two launches are 14 + 12 us of a 2.4 ms factorization on
    # ``sphere_small`` and 90 + 106 us of 75 ms on ``dragon``.
    path_inputs = [offsets, columns, pos, owner, column_end, parent]
    _launch.launch(
        kernel_cholesky.count_row_entries,
        dim=n,
        inputs=path_inputs,
        outputs=[entry_ends, header],
        device=device,
    )
    _launch.array_scan(entry_ends, entry_ends, inclusive=True)
    _launch.launch(
        kernel_cholesky.structure_counts,
        dim=1,
        inputs=[entry_ends, component_ends, offsets],
        outputs=[header],
        device=device,
    )
    # Read back, the analysis' first sync, one copy: the supernode and level counts, the structure
    # pairs' count (their sort's size), the lower entries, the components, the stored entries and
    # the symmetry flag.
    n_sn, n_levels, n_pairs, n_entries, n_components, n_stored, asymmetric = (
        int(value) for value in read_values(header, 0, kernel_cholesky.HEADER_SLOTS)
    )
    if asymmetric:
        raise ValueError(
            "sparse_cholesky: the operator's stored pattern is not symmetric (an entry (i, j) is "
            "stored without (j, i)); store both, explicit zeros included"
        )
    shift = _bits(n_sn * n)
    if shift + _bits(n_levels) > 64:
        raise ValueError("sparse_cholesky: the factorization exceeds 64-bit row keys")
    # Kept: each supernode's first row and the rows, sized by the pairs, which bound the distinct
    # rows (the schedule reads their count). Scratch: the rows' counts and supernodes, the run ends
    # and the sort's values.
    row_start, rows = _carve(wp.int32, [n_sn, n_pairs + 1], device)
    nrow, row_node, row_ends, values = _carve(
        wp.int32, [n_sn, max(n_pairs, 1), max(n_pairs, 1), 2 * n_pairs], device
    )
    if n_pairs:
        keys_pairs = _launch.empty(2 * n_pairs, dtype=wp.uint64, device=device)
        _launch.launch(
            kernel_cholesky.write_structure_paths,
            dim=n,
            inputs=[*path_inputs, height, wp.int32(n), wp.int32(shift), entry_ends],
            outputs=[keys_pairs, values],
            device=device,
        )
        _launch.radix_sort_pairs(keys_pairs, values, n_pairs, end_bit=shift + _bits(n_levels))
        _launch.launch(
            kernel_grouping.MARK_SORTED_RUN_STARTS[wp.uint64],
            dim=n_pairs,
            inputs=[keys_pairs],
            outputs=[row_ends],
            device=device,
        )
        _launch.array_scan(row_ends, row_ends, inclusive=True)
        _launch.launch(
            kernel_cholesky.emit_structure_rows,
            dim=n_pairs,
            inputs=[keys_pairs, row_ends, wp.uint64((1 << shift) - 1), wp.int32(n)],
            outputs=[rows, row_node, row_start, nrow],
            device=device,
        )
    return _Structure(
        perm, pos, owner, _launch.view(ncol, 0, n_sn), nrow, _launch.view(c0, 0, n_sn),
        _launch.view(parent, 0, n_sn), _launch.view(height, 0, n_sn), rows, row_node, row_start,
        row_ends, entry_ends, n_entries, n_stored, n_sn, n_levels, n_components,
    )  # fmt: skip


@dataclass
class _Structure:
    """The supernode tree in elimination order with each supernode's row structure, on device."""

    perm: wp.array[wp.int32]
    pos: wp.array[wp.int32]
    owner: wp.array[wp.int32]
    ncol: wp.array[wp.int32]
    nrow: wp.array[wp.int32]
    c0: wp.array[wp.int32]
    parent: wp.array[wp.int32]
    height: wp.array[wp.int32]
    # Every supernode's rows, ascending, height by height (``row_offsets`` is each supernode's
    # first, ``row_node`` each entry's supernode), in a buffer sized by the structure pairs; the
    # distinct count is ``row_ends``' last entry.
    rows: wp.array[wp.int32]
    row_node: wp.array[wp.int32]
    row_offsets: wp.array[wp.int32]
    row_ends: wp.array[wp.int32]
    # Each operator row's lower entries and structure pairs, scanned inclusively, and the lower
    # entries' total.
    entry_ends: wp.array[wp.vec2i]
    n_entries: int
    # The operator's stored entries, ``offsets[n]``.
    n_stored: int
    n_sn: int
    n_levels: int
    n_components: int


def _expanded_structure(
    plan: _Plan, offsets: wp.array[wp.int32], columns: wp.array[wp.int32]
) -> tuple[_Structure, wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Return the structure of ``plan``'s pattern expanded by 2 x 2 blocks, derived from its own.

    Each unknown becomes two consecutive ones of the elimination order (``kernels/cholesky``'s
    block-expansion section): the same supernode tree, every supernode with twice the columns and
    every structure row doubled; its components are two a scalar one (``kernels/cholesky``'s
    ``expanded_component_tables``). Returned with the expansion's component labels and its rows in
    label order. Only each row's lower-entry count is taken from the expanded operator
    (``offsets``, ``columns``), for the entry maps that index its entries: one launch and one scan,
    where an analysis of its own orders, sorts and deduplicates.
    """
    n = 2 * plan.n
    device = plan.device
    n_sn = plan.ncol.size
    n_rows = plan.rows.size - 1
    # Kept: the labels, the rows in label order, the elimination order, the owners, each
    # supernode's columns and first column; each supernode's first row and the rows (the last slot
    # zero, as an analysis of its own leaves it). Scratch: the inverse order, the row counts,
    # parents, heights and column ends, each row's supernode, the heights' header and the row count.
    labels, component_rows, perm, owner, ncol, c0 = _carve(
        wp.int32, [n, n, n, n, n_sn, n_sn], device, zeroed=False
    )
    row_start, rows = _carve(wp.int32, [n_sn, 2 * n_rows + 1], device)
    pos, nrow, parent, height, column_end, row_node, header, row_ends = _carve(
        wp.int32,
        [n, n_sn, n_sn, n_sn, n_sn, max(2 * n_rows, 1), kernel_cholesky.HEADER_SLOTS, 1],
        device,
    )
    entry_ends = _launch.empty(n, dtype=wp.vec2i, device=device)
    _launch.launch(
        kernel_cholesky.expanded_rows,
        dim=plan.n,
        inputs=[offsets, plan.perm, plan.owner, plan.labels, plan.component_rows],
        outputs=[perm, pos, owner, labels, component_rows],
        device=device,
    )
    _launch.launch(
        kernel_cholesky.expanded_supernodes,
        dim=n_sn,
        inputs=[plan.ncol, plan.c0, plan.front_size, plan.parent, plan.row_offsets, plan.rows,
                wp.int32(n_rows)],
        outputs=[ncol, c0, nrow, parent, column_end, row_start, rows, row_node, header, row_ends],
        device=device,
    )  # fmt: skip
    _launch.launch(
        kernel_cholesky.supernode_heights,
        dim=n_sn,
        inputs=[parent],
        outputs=[height, header],
        device=device,
    )
    _launch.launch(
        kernel_cholesky.count_row_entries,
        dim=n,
        inputs=[offsets, columns, pos, owner, column_end, parent],
        outputs=[entry_ends, header],
        device=device,
    )
    _launch.array_scan(entry_ends, entry_ends, inclusive=True)
    # The lower triangle's entries with no read: an off-diagonal scalar entry expands to four
    # lower ones and a diagonal entry to three, and a symmetric pattern stores the off-diagonal
    # ones twice, so the scalar diagonal count is ``2 * lower - stored``.
    lower = plan.entry_source.size
    n_entries = 4 * lower - (2 * lower - plan.n_stored)
    structure = _Structure(
        perm, pos, owner, ncol, nrow, c0, parent, height, rows, row_node, row_start, row_ends,
        entry_ends, n_entries, 4 * plan.n_stored, n_sn, plan.n_levels, 2 * plan.n_components,
    )  # fmt: skip
    return structure, labels, component_rows


def _nested_dissection(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    n: int,
    coordinates: wp.array[wp.vec3],
    leaf_rows: int,
) -> tuple[wp.array[wp.int32], odt.Array2dInt32, wp.array[wp.int32], int]:
    """
    Every subset of one depth bisected at once: each vertex's node, and the tree.

    A subset is split at the median of its projection onto its principal axis, and the separator
    is the smaller of the two endpoint sets of the pattern edges crossing the split. A subset of at
    most ``leaf_rows`` rows is a leaf; a split with no crossing edge (two components)
    makes no node, and its halves hang from the subset's parent. Each subset owns an interval of
    the elimination order -- its lower half's, its upper half's, then its separator's rows -- so a
    node's first position orders the tree in postorder.

    Returns each row's node, the tree -- one row a node: first position, rows, parent, depth,
    root -- the dissection state whose first slot counts the nodes, and the bound on the depths.
    The tree stays on the device, its nodes numbered by scans: a depth's separators in segment
    order, then its leaves in child order. Nothing is read back: every buffer has its largest
    size, so the depths are issued back to back -- a segment's halves have at most
    ``ceil(count / 2)`` rows, so the depth count is bounded before the first one runs, and a
    depth past the last segment launches over empty slots.
    """
    device = coordinates.device
    if n <= leaf_rows:
        # One leaf rooting its own tree (``n >= 1``): every row in node 0.
        node = _launch.zeros(n, dtype=wp.int32, device=device)
        (leaf,) = _upload(device, wp.int32, np.array([0, n, -1, 0, 0]))
        (state,) = _upload(device, wp.int32, np.array([1, 0]))
        return node, odt.as_array2d(leaf.reshape((1, 5)), wp.int32), state, 0
    depths = 0
    largest = n
    while largest > leaf_rows:
        depths += 1
        largest -= largest // 2
    cuda = wp.get_device(device).is_cuda
    chunk = kernel_cholesky.DISSECTION_CHUNK_CUDA if cuda else kernel_cholesky.DISSECTION_CHUNK_CPU
    # Every depth's buffers, allocated once at their largest: a depth's live vertices are at most
    # ``n``, and its segments each hold more than ``leaf_rows`` of them. The survivors are
    # compacted into ``order`` itself, which the depth has finished reading by then.
    slots = max(1, n // (leaf_rows + 1))
    max_tasks = slots + n // chunk + 1
    # Every int32 table in one zeroed allocation: the order (an identity), its segments, the
    # median-side tags (``-1``: no side yet), the crossing marks, the crossing counts with each
    # segment's count of stored partials behind them (``dissection_link`` clears a segment's counts
    # once read; the block storing its last partial clears its ticket), the relabel's outputs, two
    # generations of segment tables -- sizes after a zero slot, then task counts after one, scanned
    # as one into the starts and the live-shifted task offsets -- and of segment rows (first
    # position, parent, its depth and root), and the tree, at most one node a row (every node holds
    # at least one), with the state counting its nodes.
    (node, order, order_segment, tag, lower_mark, upper_mark, vertices, crossings_and_tickets, keep,
     next_segment, separator_side, separator_node, child_next, child_leaf, table_a, table_b,
     segment_a, segment_b, tree_rows, state, dense_root) = _carve(
        wp.int32,
        [n, n, n, n, n, n, 2 * n, 3 * slots, n, n, slots, slots, 2 * slots, 2 * slots,
         2 * (slots + 1), 2 * (slots + 1), 4 * slots, 4 * slots, 5 * n, 2, 1],
        device,
    )  # fmt: skip
    partials = _launch.empty(max_tasks, dtype=kernel_cholesky.moment_vector, device=device)
    centre, axis = _carve(wp.vec3d, [slots, slots], device, zeroed=False)
    keys = _launch.empty(2 * n, dtype=wp.uint64, device=device)
    counts = _launch.view(crossings_and_tickets, 0, 2 * slots)
    tickets = _launch.view(crossings_and_tickets, 2 * slots, 3 * slots)
    tables = [table_a, table_b]
    segments = [odt.as_array2d(segment.reshape((4, slots)), wp.int32)
                for segment in (segment_a, segment_b)]  # fmt: skip
    # The first depth's one segment is every vertex.
    _launch.launch(
        kernel_cholesky.seed_dissection,
        dim=max(n, tables[0].size),
        inputs=[wp.int32(n), wp.int32(chunk)],
        outputs=[tables[0], segments[0], order, tag],
        device=device,
    )
    tree = odt.as_array2d(tree_rows.reshape((n, 5)), wp.int32)
    leaf_limit = wp.int32(leaf_rows)
    # The sentinel key past the live vertices carries segment ``slots + 1`` (above every real one).
    sort_bits = 32 + _bits(slots + 1)
    block_dim = _DISSECTION_LANES if cuda else 1
    bookkeeping_lanes = _BOOKKEEPING_LANES if cuda else 1

    def split(
        depth: int,
        table: wp.array[wp.int32],
        segment: odt.Array2dInt32,
        next_table: wp.array[wp.int32],
        next_segments: odt.Array2dInt32,
    ) -> None:
        """Split every segment of one depth; the depth itself lives in ``state``."""
        segment_start = _launch.view(table, 0, slots + 1)
        tasks = _launch.view(table, slots + 1, table.size)
        # A depth has at most ``2^depth`` segments, each a task more than its chunks.
        live = min(1 << depth, slots)
        _launch.launch_tiled(
            kernel_cholesky.dissection_partials,
            dim=[min(live + n // chunk + 1, max_tasks)],
            inputs=[order, coordinates, segment_start, tasks, wp.int32(chunk), tickets],
            outputs=[partials, centre, axis],
            block_dim=block_dim,
            device=device,
        )
        _launch.launch(
            kernel_cholesky.dissection_keys,
            dim=n,
            inputs=[order, order_segment, coordinates, centre, axis, segment_start],
            outputs=[keys, vertices],
            device=device,
        )
        # The top 32 bits only -- the segment and the projection's leading bits -- in four radix
        # passes instead of six: projections closer than that keep their order (a stable sort),
        # an equally valid median.
        _launch.radix_sort_pairs(
            keys, vertices, n, begin_bit=max(sort_bits - 32, 0), end_bit=sort_bits
        )
        _launch.launch(
            kernel_cholesky.dissection_sides,
            dim=n,
            inputs=[keys, vertices, segment_start, offsets, state],
            outputs=[tag],
            device=device,
        )
        _launch.launch(
            kernel_cholesky.dissection_crossings,
            dim=n,
            inputs=[keys, vertices, segment_start, offsets, columns, tag, state],
            outputs=[lower_mark, upper_mark, counts],
            device=device,
        )
        _launch.launch_tiled(
            kernel_cholesky.dissection_bookkeeping,
            dim=[1],
            inputs=[segment_start, segment, wp.int32(live), leaf_limit,
                    wp.int32(chunk), counts, state],
            outputs=[tree, separator_side, separator_node, child_next, child_leaf, next_table,
                     next_segments],
            block_dim=bookkeeping_lanes,
            device=device,
        )  # fmt: skip
        _launch.launch(
            kernel_cholesky.dissection_relabel,
            dim=n,
            inputs=[keys, vertices, segment_start, separator_side, separator_node, child_next,
                    child_leaf, lower_mark, upper_mark, state],
            outputs=[node, keep, next_segment],
            device=device,
        )  # fmt: skip
        _launch.array_scan(keep, keep, inclusive=True)
        _launch.launch(
            kernel_cholesky.dissection_compact,
            dim=n,
            inputs=[vertices, keep, next_segment, state],
            outputs=[order, order_segment],
            device=device,
        )

    # Issued directly: recording two depths and replaying them was slower (the scans' and the
    # sort's allocation nodes make the recording cost more than the replays save).
    for depth in range(depths):
        split(depth, tables[depth % 2], segments[depth % 2],
              tables[(depth + 1) % 2], segments[(depth + 1) % 2])  # fmt: skip
    # The long rows (``kernels/array.csr_row_long``), which no split saw, into a dense root
    # eliminated last, a level above every tree: one launch over the rows, one over the nodes,
    # nothing read back. A pattern with no long row leaves the tree as it was.
    _launch.launch(
        kernel_cholesky.dissection_long_rows,
        dim=n,
        inputs=[offsets, state],
        outputs=[node, tree, dense_root],
        device=device,
    )
    _launch.launch(
        kernel_cholesky.dissection_dense_root,
        dim=n,
        inputs=[wp.int32(n), dense_root],
        outputs=[tree, state],
        device=device,
    )
    # The dense root's level: the depths' bound covers it.
    return node, tree, state, depths + 1


def _carve(
    dtype: Any, sizes: list[int], device: wp.DeviceLike, *, zeroed: bool = True
) -> list[wp.array[Any]]:
    """
    One allocation of ``dtype``, zeroed unless ``zeroed`` is false, cut into views of ``sizes``.

    The views are consecutive, so a caller holding any one of them holds the whole allocation:
    tables kept by a factorization and scratch dropped after the analysis never share one.
    """
    total = sum(sizes)
    buffer = (_launch.zeros if zeroed else _launch.empty)(total, dtype=dtype, device=device)
    views: list[wp.array[Any]] = []
    start = 0
    for size in sizes:
        # An empty view at the very end would be a slice Warp refuses; it holds nothing anyway.
        views.append(
            _launch.view(buffer, start, start + size)
            if start < total
            else _launch.empty(0, dtype=dtype, device=device)
        )
        start += size
    return views


def _bits(value: int) -> int:
    """Bits a radix sort needs for keys up to ``value``."""
    return max(int(value).bit_length(), 1)


def _upload(device: wp.DeviceLike, dtype: Any, *tables: npt.NDArray[Any]) -> list[wp.array[Any]]:
    """Upload host tables in one copy as ``dtype``; return each as a view of the one buffer."""
    host = np.concatenate([np.ravel(table) for table in tables] + [np.zeros(1)]).astype(
        wp.dtype_to_numpy(dtype)
    )
    buffer = _launch.array(host, dtype=dtype, device=device)
    views: list[wp.array[Any]] = []
    start = 0
    for table in tables:
        # The trailing pad keeps every start inside the buffer, an empty table's included.
        views.append(_launch.view(buffer, start, start + table.size))
        start += table.size
    return views


def _landmark_coordinates(
    matrix: odt.BsrMatrix[wp.float64], labels: wp.array[wp.int32]
) -> wp.array[wp.vec3]:
    """
    Return hop distances from three mutually far vertices per component: a pattern embedding.

    The last axis is shifted by the component's label, its lowest row, over the row count, so that
    no two components share a place: one too small to search has all its rows at its own.
    """
    n = int(matrix.nrow)
    device = matrix.device
    coordinates = _launch.zeros(n, dtype=wp.vec3, device=device)
    if n == 0:
        # No row, no search: slicing an empty axis would raise.
        return coordinates
    if not wp.get_device(device).is_cuda:
        # The CPU device runs a launch grid as one loop, so a search sweeping every row per level
        # costs ``n`` times the graph's diameter; the host's frontier search is linear. The device
        # path's sequence, each a single multi-source search over all components: from each
        # component's lowest row, then from the row farthest from it, from the row farthest from
        # that, and from the row farthest from the nearer of the last two (the lowest on a tie).
        offsets_np = read_array(matrix.offsets)[: n + 1].astype(np.int64)
        columns_np = read_array(matrix.columns)[: int(offsets_np[-1])].astype(np.int64)
        labels_np = read_array(labels).astype(np.int64)
        sizes = np.bincount(labels_np, minlength=n)
        first = np.full(n, n, np.int64)
        np.minimum.at(first, labels_np, np.arange(n, dtype=np.int64))
        searched = np.flatnonzero(sizes > CHOLESKY_LEAF_ROWS_CPU)
        placed = np.zeros((n, 3), dtype=np.float32)
        if searched.size:
            inside = sizes[labels_np] > CHOLESKY_LEAF_ROWS_CPU
            hops = _hop_distances(offsets_np, columns_np, n, first[searched])
            hop_a = _hop_distances(
                offsets_np, columns_np, n, _farthest_rows(hops, labels_np, inside, searched)
            )
            hop_b = _hop_distances(
                offsets_np, columns_np, n, _farthest_rows(hop_a, labels_np, inside, searched)
            )
            nearer = np.minimum(hop_a, hop_b)
            hop_c = _hop_distances(
                offsets_np, columns_np, n, _farthest_rows(nearer, labels_np, inside, searched)
            )
            placed[inside] = np.stack([hop_a[inside], hop_b[inside], hop_c[inside]], 1)
        placed[:, 2] += labels_np.astype(np.float32) / np.float32(n)
        coordinates.numpy()[:] = placed
        return coordinates
    axes = coordinates.view(wp.float32)
    size = _launch.zeros(n, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_scatter.count_occurrences, dim=n, inputs=[labels], outputs=[size], device=device
    )
    distance = _launch.empty(n, dtype=wp.int32, device=device)
    state = _launch.empty(3, dtype=wp.int32, device=device)
    seeds = _launch.empty(n, dtype=wp.int32, device=device)
    key = _launch.empty(n, dtype=wp.uint64, device=device)
    offsets, columns = matrix.offsets, matrix.columns

    def level_round() -> None:
        for step in range(kernel_cholesky.BFS_LEVELS_PER_ROUND):
            _launch.launch(
                kernel_cholesky.breadth_first_level,
                dim=n,
                inputs=[offsets, columns, wp.int32(step), state, distance],
                device=device,
            )
        _launch.launch(kernel_cholesky.breadth_first_advance, dim=1, inputs=[state], device=device)

    # Every component is searched at once: a search from one seed per component.
    search = record_device_loop(device, odt.as_dense(state[0:1]), level_round)
    # The first search, from each component's lowest row, finds the first landmark; each later
    # one is the row farthest from the landmarks so far (by the nearer of the last two).
    # Each search's distances become a coordinate in the launch that reads them for the next
    # seed (``farthest_rows``), and the last search's in one of their own after the loop.
    for axis, (a, b) in enumerate(((None, None), (0, 0), (0, 0), (0, 1))):
        if a is None or b is None:
            seed_inputs = [key, size, wp.int32(CHOLESKY_LEAF_ROWS), wp.int32(1)]
        else:
            _launch.zero_(key)
            _launch.launch(
                kernel_cholesky.farthest_rows,
                dim=n,
                inputs=[labels, distance, axes[:, a], axes[:, b], wp.int32(1), wp.int32(1)],
                outputs=[axes[:, max(axis - 2, 0)], key],
                device=device,
            )
            seed_inputs = [key, size, wp.int32(CHOLESKY_LEAF_ROWS), wp.int32(0)]
        _launch.launch(
            kernel_cholesky.farthest_seeds,
            dim=n,
            inputs=seed_inputs,
            outputs=[seeds],
            device=device,
        )
        _launch.launch(
            kernel_cholesky.seed_breadth_first,
            dim=n,
            inputs=[labels, seeds],
            outputs=[distance, state],
            device=device,
        )
        search()
    _launch.launch(
        kernel_cholesky.farthest_rows,
        dim=n,
        inputs=[labels, distance, None, None, wp.int32(1), wp.int32(0)],
        outputs=[axes[:, 2], None],
        device=device,
    )
    return coordinates


def _farthest_rows(
    distance: npt.NDArray[np.int64],
    labels: npt.NDArray[np.int64],
    inside: npt.NDArray[np.bool_],
    searched: npt.NDArray[np.int64],
) -> npt.NDArray[np.int64]:
    """Each searched component's farthest row by ``distance``, its lowest on a tie."""
    n = distance.size
    rows = np.flatnonzero(inside)
    # The larger distance first, then the lower row: one key per row, maximized per component.
    key = distance[rows] * (n + 1) + (n - rows)
    best = np.full(n, -1, np.int64)
    np.maximum.at(best, labels[rows], key)
    return n - best[searched] % (n + 1)


def _hop_distances(
    offsets: npt.NDArray[np.int64],
    columns: npt.NDArray[np.int64],
    n: int,
    seeds: npt.NDArray[np.int64],
) -> npt.NDArray[np.int64]:
    """Breadth-first hop distance from the nearest of ``seeds``; ``-1`` where none reaches."""
    distance = np.full(n, -1, np.int64)
    frontier = np.unique(seeds)
    distance[frontier] = 0
    level = 0
    while frontier.size:
        level += 1
        # The pattern's column indices of the frontier rows, concatenated.
        starts = offsets[frontier]
        counts = offsets[frontier + 1] - starts
        reached = columns[
            np.repeat(starts - (np.cumsum(counts) - counts), counts) + np.arange(int(counts.sum()))
        ]
        reached = np.unique(reached[distance[reached] < 0])
        distance[reached] = level
        frontier = reached
    return distance
