# This file tests ordito.linalg's private solver states and helpers directly.
# pyright: reportPrivateUsage=false
from __future__ import annotations

import gc
import warnings
import weakref
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

import igl
import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import trimesh as tm
import warp as wp
import warp.sparse as wps
from warp._src.sparse import make_bsr_mv_kernel, make_bsr_mv_tiled_kernel

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito.kernels import array as kernel_array
from ordito.kernels import linalg as kernel_linalg
from ordito.kernels.algorithms import multigrid as kernel_mg
from ordito.kernels.algorithms import patch_relaxation as kernel_patches
from tests.comparisons import assert_nonconstant
from tests.conftest import MESHES, saddle_graded_arrays
from tests.conversions import (
    bsr_to_csr,
    bsr_to_dense,
    numpy_to_warp,
    scipy_to_bsr,
    trimesh_to_pymeshlab,
)


class _CgOptions(TypedDict):
    tol: float
    maxiter: int
    check_every: int
    preconditioner: str


def _spd_system(
    device: str, n: int = 64, n_rhs: int = 3, seed: int = 11
) -> tuple[odt.BsrMatrix[wp.float64], wp.array[wp.float64, Any], np.ndarray, np.ndarray]:
    """
    Build an SPD operator with ``n_rhs`` right-hand sides, plus its NumPy form to solve.

    The operator is **dense** -- ``n ** 2`` triplets, 263 169 of them at the ``n = 513`` the
    boundary test reaches -- and a banded rewrite was measured and declined. Once ``conftest.py``
    caps OpenBLAS's thread pool the whole parametrized family of
    [`test_solve_spd_columns_across_the_reduction_tile_boundary`] is dominated by the first launch's
    kernel load, so there is nothing left to win and a banded operator would only make the reference
    solve less obviously right. Before that cap the same family was 9 of the CPU suite's 80 slowest
    rows -- but the cost was OpenBLAS at 48 threads (``np.linalg.solve`` is orders of magnitude
    slower there), not the triplet count.
    """
    rng = np.random.default_rng(seed)
    dense_np = rng.standard_normal((n, n))
    dense_np = dense_np @ dense_np.T + n * np.eye(n)
    matrix_wp = scipy_to_bsr(sp.coo_matrix(dense_np), device)
    rhs_np = rng.standard_normal((n_rhs, n))
    rhs_wp = wp.array(np.ascontiguousarray(rhs_np), dtype=wp.float64, device=device)
    return matrix_wp, odt.as_array2d(rhs_wp, wp.float64), dense_np, rhs_np


def _grid_laplacian_system(
    device: str, k: int = 24, n_rhs: int = 3, shift: float = 1e-3, seed: int = 5
) -> tuple[odt.BsrMatrix[wp.float64], wp.array[wp.float64, Any], np.ndarray, np.ndarray]:
    """
    Build a ``k x k`` five-point Laplacian plus a small shift: sparse, SPD, and it coarsens.

    Assembled here rather than assembled from a mesh so the operator's definiteness and sparsity are
    the test's own, not a cotangent-sign convention's. ``k = 24`` puts it above
    ``linalg``'s dense-coarse-solve threshold, so the hierarchy really has a level.
    """
    index = np.arange(k * k).reshape(k, k)
    rows = [index.ravel()]
    columns = [index.ravel()]
    values = [np.full(k * k, 4.0 + shift)]
    for a, b in (
        (index[:-1, :], index[1:, :]),
        (index[1:, :], index[:-1, :]),
        (index[:, :-1], index[:, 1:]),
        (index[:, 1:], index[:, :-1]),
    ):
        rows.append(a.ravel())
        columns.append(b.ravel())
        values.append(np.full(a.size, -1.0))
    rows_np = np.concatenate(rows).astype(np.int32)
    columns_np = np.concatenate(columns).astype(np.int32)
    values_np = np.concatenate(values)
    matrix_np = sp.coo_matrix((values_np, (rows_np, columns_np)), shape=(k * k, k * k))
    matrix_wp = scipy_to_bsr(matrix_np, device)
    dense_np = matrix_np.toarray()
    rng = np.random.default_rng(seed)
    rhs_np = rng.standard_normal((n_rhs, k * k))
    rhs_wp = wp.array(np.ascontiguousarray(rhs_np), dtype=wp.float64, device=device)
    return matrix_wp, odt.as_array2d(rhs_wp, wp.float64), dense_np, rhs_np


@pytest.fixture
def batched_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Route every solve in the test through the batched solver, and fail one that is not.

    Every system in this file fits the one-block solve (``linalg.CG_ONE_BLOCK_MAX_ROWS``), which
    keeps no state, pads nothing and records no graph, so a test about any of those lowers the gate
    to zero. The one-block entry point is replaced by one that raises, so a solve that reaches it
    anyway -- through a second gate, or a gate the test forgot -- fails instead of passing on the
    other engine.
    """
    monkeypatch.setattr(od.linalg, "CG_ONE_BLOCK_MAX_ROWS", 0)
    monkeypatch.setattr(od.linalg, "CG_ONE_BLOCK_MAX_ROWS_CPU", 0)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a batched-engine test reached linalg._cg_one_block")

    monkeypatch.setattr(od.linalg, "_cg_one_block", refuse)


@pytest.mark.parity("min_quad_with_fixed", "pymeshlab", "igl")
def test_min_quad_with_fixed_matches_pymeshlab_harmonic_field(
    device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class A twice: MeshLab's harmonic field, and the libigl function this one is named after.

    **libigl binds ``min_quad_with_fixed``**, which makes it the direct comparison and not merely a
    library that solves a similar system: it minimizes ``0.5 x' A x + x' B`` under ``x[known] = Y``,
    so at ``B = 0`` with no equality constraints it is this function's problem exactly. The named
    transform is one sign -- ``igl.cotmatrix`` is negative semi-definite, so ``A`` is ``-L`` --
    plus its ``(n_vertices, 1)`` dense return against ordito's free-block-only one, which the
    ``free_map`` scatter already resolves for the MeshLab half.

    Two conventions worth knowing before using it: it returns a **plain array** here rather than the
    tuple its C++ signature suggests, and ``Aeq`` / ``Beq`` are not optional -- an empty
    ``csr_matrix((0, n))`` and an ``(0, 1)`` array are what "no equality constraints" looks like.
    ``igl.min_quad_with_fixed_precompute`` / ``_solve`` are bound too, which is what gives the
    benchmark group a real amortized axis on the reference side.

    MeshLab's harmonic field pins exactly two vertices and solves the same cotangent system
    directly, so pinning the same two to 0 and 1 makes the two answers the same field -- measured to
    1.4e-8. igl is given the identical two pins, so all three agree on one field.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    n_vertices = vertices_np.shape[0]

    # The two poles, so the field spans the whole mesh rather than a local patch.
    low, high = int(np.argmin(vertices_np[:, 2])), int(np.argmax(vertices_np[:, 2]))
    fixed_np = np.zeros(n_vertices, dtype=bool)
    fixed_np[[low, high]] = True
    values_np = np.zeros((1, n_vertices), dtype=np.float64)
    values_np[0, high] = 1.0

    operator_wp = od.laplacian.cotmatrix(mesh_wp.points, mesh_wp.indices, dtype=wp.float64)
    solution_wp, free_map_wp, n_free = od.linalg.min_quad_with_fixed(
        operator_wp,
        wp.array(fixed_np, dtype=wp.bool, device=device),
        odt.as_array2d(
            wp.array(np.ascontiguousarray(values_np), dtype=wp.float64, device=device), wp.float64
        ),
    )
    assert n_free == n_vertices - 2

    # ``min_quad_with_fixed`` returns the free degrees of freedom only; the scatter back through
    # ``free_map`` is the caller's, as its docstring says.
    field_wp = values_np[0].copy()
    free_np = np.flatnonzero(~fixed_np)
    field_wp[free_np] = solution_wp.numpy()[0][free_map_wp.numpy()[free_np]]

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.compute_scalar_by_scalar_harmonic_field_per_vertex(
        point1=np.ascontiguousarray(vertices_np[low]),
        point2=np.ascontiguousarray(vertices_np[high]),
        value1=0.0,
        value2=1.0,
        colorize=False,
    )
    assert np.allclose(
        field_wp, meshset_pml.current_mesh().vertex_scalar_array(), rtol=1e-5, atol=1e-5
    )

    # igl: the same problem, with -L for the sign convention and no equality constraints.
    faces_igl = np.ascontiguousarray(mesh_tm.faces, dtype=np.int64)
    field_igl = np.asarray(
        igl.min_quad_with_fixed(
            -igl.cotmatrix(vertices_np, faces_igl),
            np.zeros((n_vertices, 1)),
            np.ascontiguousarray(np.array([low, high], dtype=np.int64)),
            np.array([[0.0], [1.0]]),
            sp.csr_matrix((0, n_vertices)),  # pyright: ignore[reportArgumentType]  # binding says csc
            np.zeros((0, 1)),
            True,
        )
    ).ravel()
    # non-vacuity: the reference produced a real field, not a constant
    assert_nonconstant(field_igl, tol=0.5)
    assert np.allclose(field_wp, field_igl, rtol=1e-5, atol=1e-5)


def _count_factorizations(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count ``sparse_cholesky`` calls ``ordito.linalg`` makes: one list entry per factorization."""
    calls: list[int] = []
    original = od.linalg.sparse_cholesky

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(od.linalg, "sparse_cholesky", counted)
    return calls


def _pinned_grid(device: str) -> tuple[Any, ...]:
    """Return a 24 x 24 grid Laplacian with its border pinned, and the dense interior solution."""
    matrix_wp, values_wp, dense_np, values_np = _grid_laplacian_system(device, n_rhs=2)
    k = 24
    fixed_np = np.zeros((k, k), dtype=bool)
    fixed_np[[0, -1], :] = True
    fixed_np[:, [0, -1]] = True
    fixed_np = fixed_np.ravel()
    free_np, pinned_np = np.flatnonzero(~fixed_np), np.flatnonzero(fixed_np)
    expected_np = np.linalg.solve(
        dense_np[np.ix_(free_np, free_np)],
        -(dense_np[np.ix_(free_np, pinned_np)] @ values_np[:, pinned_np].T),
    ).T
    fixed_wp = wp.array(fixed_np, dtype=wp.bool, device=device)
    return matrix_wp, fixed_wp, values_wp, expected_np


@pytest.mark.parametrize("solver", ["iterative", "direct"])
def test_min_quad_with_fixed_solvers_agree(
    device: str, solver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``numpy.linalg.solve`` of the dense interior block, for both solvers.

    ``"iterative"`` converges inside its budget and factors nothing; ``"direct"`` factors once and
    runs no conjugate gradient at all.
    """
    matrix_wp, fixed_wp, values_wp, expected_np = _pinned_grid(device)
    factorizations = _count_factorizations(monkeypatch)
    if solver == "direct":

        def refuse(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("a direct solve reached the conjugate gradient")

        monkeypatch.setattr(od.linalg, "_cg_columns", refuse)
    solution_wp, _, _ = od.linalg.min_quad_with_fixed(matrix_wp, fixed_wp, values_wp, solver=solver)
    assert len(factorizations) == (1 if solver == "direct" else 0)
    assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("preconditioner", ["adaptive", "multigrid"])
@pytest.mark.parametrize("pin_hub", [False, True])
def test_min_quad_with_fixed_on_a_hub_matches_a_direct_solve(
    device: str, pin_hub: bool, preconditioner: str
) -> None:
    """
    Class A, against ``scipy.sparse.linalg.spsolve`` of the interior block, on a hub's long row.

    The graph Laplacian (plus a unit diagonal) of a 1 500-spoke wheel: the hub's row is long
    (``kernels/array.CSR_LONG_ROW_ENTRIES``), so the extraction counts, emits and moves its
    pinned columns to the right-hand side with a whole block, keeping the surviving entries in
    order (an exclusive scan per chunk). Every third rim vertex is pinned, so the hub row loses
    columns; with ``pin_hub`` the hub is pinned too and its column moves out of every rim row.
    Two right-hand sides. Under ``"multigrid"`` the V-cycle's levels sum the hub's rows by pieces
    and its prolongator leaves them out of the smoothing.
    """
    spokes = 1500
    n = spokes + 1
    rim = np.arange(1, n)
    rows = np.concatenate([np.zeros(spokes, dtype=np.int64), rim, rim])
    cols = np.concatenate([rim, np.zeros(spokes, dtype=np.int64), 1 + (rim % spokes)])
    edges = np.unique(np.sort(np.stack([rows, cols], axis=1), axis=1), axis=0)
    both = np.concatenate([edges, edges[:, ::-1]])
    adjacency = sp.csr_matrix((np.ones(len(both)), (both[:, 0], both[:, 1])), shape=(n, n))
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    system_np = sp.csr_matrix(sp.diags(degree + 1.0) - adjacency)
    fixed_np = np.zeros(n, dtype=bool)
    fixed_np[1::3] = True
    fixed_np[0] = pin_hub
    rng = np.random.default_rng(7)
    values_np = rng.standard_normal((2, n))
    free = np.flatnonzero(~fixed_np)
    pinned = np.flatnonzero(fixed_np)
    reduced = system_np[free][:, free].tocsc()
    coupled = -(system_np[free][:, pinned] @ values_np[:, pinned].T)
    expected_np = np.asarray(spla.spsolve(reduced, coupled)).T
    assert np.ptp(expected_np) > 1e-2
    solution_wp, _, _ = od.linalg.min_quad_with_fixed(
        scipy_to_bsr(system_np, device=device),
        wp.array(fixed_np, dtype=wp.bool, device=device),
        wp.array(values_np, dtype=wp.float64, device=device),
        preconditioner=preconditioner,
    )
    assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-6, atol=1e-6)


def test_min_quad_with_fixed_factors_a_solve_that_misses_its_budget(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: an iteration out of budget falls back to a factor.

    A two-round budget cannot converge on the grid, so the verification rejects the iterate and
    the factorization answers -- to ``1e-9``, which no two-round iterate is within.
    """
    matrix_wp, fixed_wp, values_wp, expected_np = _pinned_grid(device)
    monkeypatch.setattr(od.linalg, "CG_FACTOR_AFTER_ROUNDS", 2)
    factorizations = _count_factorizations(monkeypatch)
    solution_wp, _, _ = od.linalg.min_quad_with_fixed(matrix_wp, fixed_wp, values_wp)
    assert len(factorizations) == 1
    assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-9, atol=1e-9)


def test_min_quad_with_fixed_rejects_invalid_arguments(device: str) -> None:
    """
    Not a library comparison: each guard is refused before any kernel reads past a buffer.

    Off-menu ``solver`` and ``preconditioner`` raise, the latter under the direct solver too. The
    parameter is typed rank-free, so a rank-1 or ``float32`` ``fixed_values`` raises ``TypeError``
    at runtime, and the rank-2 ``float64`` buffer it must be is accepted as a plain ``wp.array``.
    ``fixed_values`` one column short is refused by the one-shot solve and by a precomputed
    system's ``solve``, which used to skip the check and index past the buffer; a rank-1 buffer is
    refused there too. A mask of another length than the operator is refused where the two meet.
    """
    matrix_wp, fixed_wp, values_wp, _ = _pinned_grid(device)
    with pytest.raises(ValueError, match="unknown solver 'cholesky'"):
        od.linalg.min_quad_with_fixed(matrix_wp, fixed_wp, values_wp, solver="cholesky")
    with pytest.raises(ValueError, match="unknown preconditioner 'jacobi'"):
        od.linalg.min_quad_with_fixed(
            matrix_wp, fixed_wp, values_wp, solver="direct", preconditioner="jacobi"
        )

    with pytest.raises(TypeError, match="expected 2D array"):
        od.linalg.min_quad_with_fixed(matrix_wp, fixed_wp, values_wp.flatten())
    values_f32_wp = wp.array(values_wp.numpy().astype(np.float32), device=device)
    with pytest.raises(TypeError, match="expected dtype"):
        od.linalg.min_quad_with_fixed(matrix_wp, fixed_wp, values_f32_wp)
    plain_wp: wp.array[wp.float64] = wp.array(values_wp.numpy(), device=device)
    solution_wp, _, n_free = od.linalg.min_quad_with_fixed(matrix_wp, fixed_wp, plain_wp)
    assert solution_wp.shape == (values_wp.shape[0], n_free)

    short_wp = wp.array(values_wp.numpy()[:, :-1], dtype=wp.float64, device=device)
    with pytest.raises(ValueError, match="fixed_values has 575 columns"):
        od.linalg.min_quad_with_fixed(matrix_wp, fixed_wp, short_wp)
    data = od.linalg.min_quad_with_fixed_precompute(matrix_wp, fixed_wp)
    with pytest.raises(ValueError, match="fixed_values has 575 columns"):
        data.solve(short_wp)
    with pytest.raises(TypeError, match="expected 2D array"):
        data.solve(values_wp.flatten())
    short_mask_wp = wp.array(fixed_wp.numpy()[:-1], dtype=wp.bool, device=device)
    with pytest.raises(ValueError, match="fixed_mask has 575 entries"):
        od.linalg.min_quad_with_fixed(matrix_wp, short_mask_wp, short_wp)
    with pytest.raises(ValueError, match="fixed_mask has 575 entries"):
        od.linalg.min_quad_with_fixed_precompute(matrix_wp, short_mask_wp)


def test_min_quad_with_fixed_solves_no_right_hand_side(device: str) -> None:
    """
    Not a library comparison: no right-hand side is a ``(0, n_free)`` answer, not an error.

    The batched solver cannot be built over zero columns, so an empty ``fixed_values`` returns the
    documented shape without a solve, through the one-shot call and a precomputed system alike.
    """
    matrix_wp, fixed_wp, values_wp, expected_np = _pinned_grid(device)
    empty_wp = odt.empty_2d((0, int(values_wp.shape[1])), wp.float64, device=device)
    solution_wp, _, n_free = od.linalg.min_quad_with_fixed(matrix_wp, fixed_wp, empty_wp)
    assert n_free == expected_np.shape[1]
    assert solution_wp.shape == (0, n_free)
    data = od.linalg.min_quad_with_fixed_precompute(matrix_wp, fixed_wp)
    solution_wp, _, n_free = data.solve(empty_wp)
    assert solution_wp.shape == (0, n_free)


def test_min_quad_with_fixed_data_solves_new_values_by_its_factorization(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve`` of the dense interior block, for repeated solves.

    A precomputed system is factored, so each ``solve`` only forms a new right-hand side; the
    answer for scaled pinned values is the scaled answer. Released, it iterates instead and still
    reaches the same solution.
    """
    matrix_wp, fixed_wp, values_wp, expected_np = _pinned_grid(device)
    data = od.linalg.min_quad_with_fixed_precompute(matrix_wp, fixed_wp)
    assert data.factored
    for scale in (1.0, -2.5):
        scaled_wp = odt.as_array2d(
            wp.array(scale * values_wp.numpy(), dtype=wp.float64, device=device), wp.float64
        )
        solution_wp, _, n_free = data.solve(scaled_wp)
        assert n_free == expected_np.shape[1]
        assert np.allclose(solution_wp.numpy(), scale * expected_np, rtol=1e-9, atol=1e-9)
    data.release()
    assert not data.factored
    assert data.nbytes == 0
    solution_wp, _, _ = data.solve(values_wp)
    assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-6, atol=1e-6)


def test_min_quad_with_fixed_data_matches_only_its_own_mask(device: str) -> None:
    """
    Not a library comparison: ``matches`` compares pinned sets, on one flag reused uncleared.

    Equal, differing and equal again, in that order: the flag is not cleared between calls (each
    raises it above a fresh base), so a difference that leaked into the next call would make the
    third answer ``False``; a mask of another length never matches.
    """
    matrix_wp, fixed_wp, _values_wp, _expected_np = _pinned_grid(device)
    data = od.linalg.min_quad_with_fixed_precompute(matrix_wp, fixed_wp)
    other_np = fixed_wp.numpy().copy()
    other_np[np.flatnonzero(~other_np)[0]] = True
    other_wp = wp.array(other_np, dtype=wp.bool, device=device)
    copy_wp = wp.array(fixed_wp.numpy(), dtype=wp.bool, device=device)
    assert [data.matches(mask) for mask in (copy_wp, other_wp, copy_wp, other_wp)] == [
        True,
        False,
        True,
        False,
    ]
    assert not data.matches(wp.array(other_np[:-1], dtype=wp.bool, device=device))


def test_min_quad_with_fixed_data_matches_after_its_flag_wraps(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: the reused flag is zeroed when its base nears the limit.

    With the limit lowered to one stride every call wraps the base back to zero and clears the
    word, so a stale difference left from the call before would answer ``False`` for a match.
    """
    monkeypatch.setattr(od.linalg._StampedFlag, "_LIMIT", od.linalg._StampedFlag._STRIDE)
    matrix_wp, fixed_wp, _values_wp, _expected_np = _pinned_grid(device)
    data = od.linalg.min_quad_with_fixed_precompute(matrix_wp, fixed_wp)
    other_np = fixed_wp.numpy().copy()
    other_np[np.flatnonzero(~other_np)[0]] = True
    other_wp = wp.array(other_np, dtype=wp.bool, device=device)
    copy_wp = wp.array(fixed_wp.numpy(), dtype=wp.bool, device=device)
    answers = [data.matches(mask) for mask in (copy_wp, other_wp, copy_wp, other_wp, copy_wp)]
    assert answers == [True, False, True, False, True]
    assert data._match_flag is not None
    assert data._match_flag.base == 0


def test_min_quad_with_fixed_data_with_every_dof_pinned(device: str) -> None:
    """
    Not a library comparison: with nothing free the answer is ``(n_rhs, 0)`` and nothing factors.

    A mask pinning every degree of freedom leaves no reduced system, so the precompute holds no
    factorization, a solve returns the empty answer without iterating, and a release is a no-op.
    """
    matrix_wp, _fixed_wp, values_wp, _expected_np = _pinned_grid(device)
    all_wp = wp.ones(int(values_wp.shape[1]), dtype=wp.bool, device=device)
    data = od.linalg.min_quad_with_fixed_precompute(matrix_wp, all_wp)
    assert data.n_free == 0
    assert not data.factored
    solution_wp, _free_map_wp, n_free = data.solve(values_wp)
    assert n_free == 0
    assert solution_wp.shape == (2, 0)
    data.release()
    assert data.nbytes == 0


def test_min_quad_with_fixed_data_over_no_degree_of_freedom(device: str) -> None:
    """
    Not a library comparison: a ``0 x 0`` system extracts, precomputes and matches only itself.

    ``partitioned_interior_system`` returns an empty partition at once, and ``matches`` answers
    an empty mask ``True`` (and a non-empty one ``False``) without a launch.
    """
    empty_q = scipy_to_bsr(sp.csr_matrix((0, 0)), device)
    empty_mask = wp.zeros(0, dtype=wp.bool, device=device)
    empty_values = odt.empty_2d((1, 0), wp.float64, device=device)
    q_uu, rhs, free_map, n_free = od.linalg.partitioned_interior_system(
        empty_q, empty_mask, empty_values
    )
    assert n_free == 0
    assert int(q_uu.nrow) == 0
    assert rhs.shape == (1, 0)
    assert free_map.size == 0
    data = od.linalg.min_quad_with_fixed_precompute(empty_q, empty_mask)
    assert data.n_free == 0
    assert data.matches(wp.zeros(0, dtype=wp.bool, device=device))
    assert not data.matches(wp.zeros(1, dtype=wp.bool, device=device))


def test_operator_entry_points_reject_an_operator_on_another_device() -> None:
    """
    Not a library comparison: an operator on another device than its operands raises.

    Every public function taking an operator and arrays passes the operator to the device check,
    since a launch mixing a CPU operator with CUDA vectors segfaults rather than raising.
    """
    if not wp.is_cuda_available():
        pytest.skip("needs both devices to construct a mismatch")
    matrix_wp, _, _, _ = _grid_laplacian_system("cpu", k=6, n_rhs=1)
    n = int(matrix_wp.nrow)
    cuda = "cuda:0"
    rhs_wp = wp.ones(n, dtype=wp.float64, device=cuda)
    solution_wp = wp.zeros(n, dtype=wp.float64, device=cuda)
    rhs_2d = odt.as_array2d(wp.ones((1, n), dtype=wp.float64, device=cuda), wp.float64)
    solution_2d = odt.as_array2d(wp.zeros((1, n), dtype=wp.float64, device=cuda), wp.float64)
    mask_wp = wp.array(np.arange(n) % 3 == 0, dtype=wp.bool, device=cuda)
    free_map_wp, n_free = od.linalg.free_partition(mask_wp)
    calls = [
        lambda: od.linalg.solve_spd(matrix_wp, rhs_wp, solution_wp),
        lambda: od.linalg.solve_spd_columns(matrix_wp, rhs_2d, solution_2d, check_every=1),
        lambda: od.linalg.spd_column_solver(matrix_wp, rhs_2d, solution_2d),
        lambda: od.linalg.solve_spd_settled(
            matrix_wp, rhs_wp, solution_wp, check_rounds=4, change_tolerance=1e-8, settle_rounds=64
        ),
        lambda: od.linalg.min_quad_with_fixed(matrix_wp, mask_wp, rhs_2d),
        lambda: od.linalg.min_quad_with_fixed_precompute(matrix_wp, mask_wp),
        lambda: od.linalg.assemble_interior_system(matrix_wp, mask_wp, free_map_wp, rhs_2d, n_free),
    ]
    for call in calls:
        with pytest.raises(RuntimeError, match="one device"):
            call()


# --- free_partition / assemble_interior_system ---------------------------------------------


def _pinned_system(device: str, n: int = 12, n_rhs: int = 2, seed: int = 3):
    """Build an SPD operator with three pinned degrees of freedom, plus its NumPy form."""
    matrix_wp, fixed_values_wp, dense_np, values_np = _spd_system(
        device, n=n, n_rhs=n_rhs, seed=seed
    )
    fixed_np = np.zeros(n, dtype=bool)
    fixed_np[[0, 3, 7]] = True
    fixed_wp = wp.array(fixed_np, dtype=wp.bool, device=device)
    return matrix_wp, fixed_wp, fixed_values_wp, dense_np, values_np, fixed_np


def test_free_partition_ranks_the_unpinned_degrees_of_freedom(device: str) -> None:
    """Class A: the map is the rank of each free degree of freedom among the free ones."""
    _matrix_wp, fixed_wp, _values_wp, _dense_np, _rhs_np, fixed_np = _pinned_system(device)

    free_map_wp, n_free = od.linalg.free_partition(fixed_wp)

    assert n_free == int((~fixed_np).sum())
    free_np = np.flatnonzero(~fixed_np)
    # Only the free entries carry meaning, which is what the docstring promises; the pinned slots
    # hold whatever the compaction left there.
    assert np.array_equal(free_map_wp.numpy()[free_np], np.arange(n_free, dtype=np.int32))


@pytest.mark.parametrize("n_points", [12, 4])
def test_free_coordinates_places_each_free_row_at_its_point(device: str, n_points: int) -> None:
    """
    Class A, against a NumPy gather: free row ``r`` sits at point ``dof mod n_points``.

    ``n_points = 4`` is the stacked case (three components per point), ``12`` one point a row.
    """
    _matrix_wp, fixed_wp, _values_wp, _dense_np, _rhs_np, fixed_np = _pinned_system(device)
    free_map_wp, n_free = od.linalg.free_partition(fixed_wp)
    points_np = np.random.default_rng(4).standard_normal((n_points, 3)).astype(np.float32)
    points_wp = wp.array(points_np, dtype=wp.vec3, device=device)

    placed_wp = od.linalg.free_coordinates(points_wp, fixed_wp, free_map_wp, n_free)

    assert placed_wp is not None
    expected_np = points_np[np.flatnonzero(~fixed_np) % n_points]
    assert np.array_equal(placed_wp.numpy(), expected_np)
    assert od.linalg.free_coordinates(None, fixed_wp, free_map_wp, n_free) is None


def test_assemble_interior_system_matches_a_numpy_partition(device: str) -> None:
    """
    Class A: ``Q_uu`` and ``-Q_ub bc`` equal the dense row/column partition, and ``nnz`` is exact.

    The CSR-to-CSR extraction is the one that replaced a ``bsr_from_triplets`` round trip, and the
    ``nnz`` assert is the quieter half of that change: ``bsr_from_triplets`` would have left the
    count at the *triplet* count (here ``q.nnz``, 144 against the true 81), so every downstream
    ``bsr_mv`` was dimensioned for the unreduced matrix. The count here is exact.

    ``Q_uu`` is compared with ``np.array_equal`` deliberately: the extraction *copies* entries
    rather than recomputing them, so it is bit-exact on both devices (measured ``0.0`` on each). The
    right-hand side accumulates the pinned-column contributions, and there the devices differ --
    exact on CUDA, one ulp out on the CPU backend (8.9e-16 absolute, 1.1e-16 relative), because the
    row scan sums them in a different order. Asserting equality on that half passed here and failed
    the CPU gate.
    """
    matrix_wp, fixed_wp, fixed_values_wp, dense_np, values_np, fixed_np = _pinned_system(device)
    free_map_wp, n_free = od.linalg.free_partition(fixed_wp)

    q_uu, rhs_wp = od.linalg.assemble_interior_system(
        matrix_wp, fixed_wp, free_map_wp, fixed_values_wp, n_free
    )

    free_np = np.flatnonzero(~fixed_np)
    pinned_np = np.flatnonzero(fixed_np)
    assert q_uu.nnz_sync() == n_free * n_free
    assert np.array_equal(bsr_to_dense(q_uu, n_free), dense_np[np.ix_(free_np, free_np)])
    assert np.allclose(
        rhs_wp.numpy(),
        -(dense_np[np.ix_(free_np, pinned_np)] @ values_np[:, pinned_np].T).T,
        rtol=1e-14,
        atol=1e-14,
    )


def test_assemble_interior_system_scales_and_adds_a_load(device: str) -> None:
    """
    Class A: ``scale`` and ``load`` extract ``scale * Q`` and ``b_u - scale * Q_ub bc``.

    ``scale = -1`` is how the parametrization solvers take ``-L``'s block without a negated copy,
    and ``load`` how the pinned Poisson solve compacts its divergence in the extraction's own row
    pass. Both arms are checked against the dense partition: pinned values present (rows must
    match) and absent (zero ``fixed_values`` rows read as every pinned value zero).
    """
    matrix_wp, fixed_wp, fixed_values_wp, dense_np, values_np, fixed_np = _pinned_system(device)
    free_map_wp, n_free = od.linalg.free_partition(fixed_wp)
    n = fixed_np.shape[0]
    rng = np.random.default_rng(11)
    load_np = rng.standard_normal((values_np.shape[0], n))
    load_wp = odt.as_array2d(wp.array(load_np, dtype=wp.float64, device=device), wp.float64)
    free_np = np.flatnonzero(~fixed_np)
    pinned_np = np.flatnonzero(fixed_np)

    q_uu, rhs_wp = od.linalg.assemble_interior_system(
        matrix_wp, fixed_wp, free_map_wp, fixed_values_wp, n_free, scale=-1.0, load=load_wp
    )

    assert np.array_equal(bsr_to_dense(q_uu, n_free), -dense_np[np.ix_(free_np, free_np)])
    expected_np = (
        load_np[:, free_np] + (dense_np[np.ix_(free_np, pinned_np)] @ values_np[:, pinned_np].T).T
    )
    assert np.allclose(rhs_wp.numpy(), expected_np, rtol=1e-14, atol=1e-14)

    no_values = odt.empty_2d((0, n), wp.float64, device=device)
    _q_uu, rhs_wp = od.linalg.assemble_interior_system(
        matrix_wp, fixed_wp, free_map_wp, no_values, n_free, load=load_wp
    )
    assert np.array_equal(rhs_wp.numpy(), load_np[:, free_np])

    one_row = odt.as_array2d(wp.array(load_np[:1], dtype=wp.float64, device=device), wp.float64)
    with pytest.raises(ValueError, match="load has 1 rows"):
        od.linalg.assemble_interior_system(
            matrix_wp, fixed_wp, free_map_wp, fixed_values_wp, n_free, load=one_row
        )


@pytest.mark.parametrize("pinned", ["border", "none", "all"])
def test_partitioned_interior_system_equals_the_two_step_extraction(
    device: str, pinned: str
) -> None:
    """
    Ordito against ordito: one-read extraction equals ``free_partition`` + the two-step assembly.

    The two-step form carries the dense oracle (the two tests above); this pins the fused form to
    it entry for entry -- map, offsets, columns, values and right-hand side, with ``scale`` and
    ``load`` -- over a border pin, nothing pinned and everything pinned (empty system).
    """
    matrix_wp, _fixed_wp, fixed_values_wp, _dense_np, values_np, fixed_np = _pinned_system(device)
    mask_np = {"border": fixed_np, "none": np.zeros_like(fixed_np), "all": np.ones_like(fixed_np)}
    mask_wp = wp.array(mask_np[pinned], dtype=wp.bool, device=device)
    load_np = np.random.default_rng(5).standard_normal(values_np.shape)
    load_wp = odt.as_array2d(wp.array(load_np, dtype=wp.float64, device=device), wp.float64)
    free_map_wp, n_free = od.linalg.free_partition(mask_wp)
    q_two, rhs_two = od.linalg.assemble_interior_system(
        matrix_wp, mask_wp, free_map_wp, fixed_values_wp, n_free, scale=-1.0, load=load_wp
    )
    q_one, rhs_one, map_one, n_one = od.linalg.partitioned_interior_system(
        matrix_wp, mask_wp, fixed_values_wp, scale=-1.0, load=load_wp
    )
    assert n_one == n_free
    assert np.array_equal(map_one.numpy(), free_map_wp.numpy())
    nnz = int(q_two.offsets.numpy()[n_free])
    assert q_one.nnz_sync() == nnz
    assert np.array_equal(q_one.offsets.numpy()[: n_free + 1], q_two.offsets.numpy()[: n_free + 1])
    assert np.array_equal(q_one.columns.numpy()[:nnz], q_two.columns.numpy()[:nnz])
    assert np.array_equal(q_one.values.numpy()[:nnz], q_two.values.numpy()[:nnz])
    assert np.array_equal(rhs_one.numpy(), rhs_two.numpy())


@pytest.mark.parity(
    "solve_spd_columns",
    "numpy",
    benchmarked=False,
    reason="numpy.linalg.solve is a dense LU on the host and this is a batched preconditioned CG "
    "on the device, so a row would compare an O(n^3) factorization with an iterative solve and "
    "report the crossover as a speedup. The *answer* is what is comparable, and a dense solve "
    "is the strongest oracle available for it -- exact up to conditioning.",
)
@pytest.mark.parametrize("n", [1, 2, 255, 256, 257, 511, 512, 513])
@pytest.mark.parametrize(
    ("engine", "n_rhs"), [("one_block", 1), ("one_block", 3), ("batched", 2), ("batched", 3)]
)
def test_solve_spd_columns_across_the_reduction_tile_boundary(
    device: str, n: int, engine: str, n_rhs: int, request: pytest.FixtureRequest
) -> None:
    """
    Class A, against ``numpy.linalg.solve``, through both engines a system this small can take.

    The batched solver pads each column to a whole number of
    ``kernels.algorithms.conjugate_gradient.CG_TILE`` entries so its dot has no ragged block, and
    those pad lanes ride through the dot, the fused Jacobi apply and the ``x`` update -- the last
    of which writes the caller's *unpadded* buffer and so must skip them. How much padding there
    is, and therefore which of those three a mistake shows up in, is decided entirely by
    ``n mod CG_TILE``: a value that passes at 256 proves nothing about 257. These straddle the
    boundary in both directions. Every one of them is small enough for the one-block solve
    (``linalg.CG_ONE_BLOCK_MAX_ROWS``), whose lanes stride the rows by the block width instead,
    so the batched arms lower the gate to reach the padded solver at all. The batched solver runs
    at two column counts because the reduction's padded ``stride`` is derived from the column
    count as well as from ``n``, so an even count exercises a different padding than an odd one.

    The one-block solve runs one block per column, so its column count is the launch's grid: a
    block that read another column's right-hand side or wrote another column's solution would
    converge to a plausible wrong answer at every count but one, hence its one- and three-column
    arms.
    """
    if engine == "batched":
        request.getfixturevalue("batched_engine")
    matrix_wp, rhs_wp, dense_np, rhs_np = _spd_system(device, n=n, n_rhs=n_rhs)
    solution_wp = wp.zeros_like(rhs_wp)
    od.linalg.solve_spd_columns(matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64))
    assert np.allclose(
        solution_wp.numpy(), np.linalg.solve(dense_np, rhs_np.T).T, rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("preconditioner", ["diag", "chebyshev"])
@pytest.mark.usefixtures("batched_engine")
def test_solve_spd_columns_with_hub_rows(device: str, preconditioner: str) -> None:
    """
    Class A, against ``scipy.sparse.linalg.spsolve``, on a system with two hub rows.

    Every vertex of a 3 000-vertex ring also neighbours two hubs, so the hubs' rows hold 3 000
    entries, past ``kernels/array.CSR_LONG_ROW_ENTRIES``: on CUDA the thread-a-row mat-vec and
    Chebyshev steps skip them and a block a row sums them (``linalg._LongRows``). A long row that
    was skipped and never summed, or summed into another row or column, would leave a wrong
    solution; the CPU device sums every row in its one-launch round and is the same comparison.
    """
    n_ring = 3_000
    ring = np.arange(n_ring)
    rows = np.concatenate([np.zeros_like(ring), np.ones_like(ring), ring + 2])
    cols = np.concatenate([ring + 2, ring + 2, (ring + 1) % n_ring + 2])
    n = n_ring + 2
    upper = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
    adjacency = sp.csr_matrix(upper + upper.T)
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    system = sp.csr_matrix(sp.diags(degrees + 0.1) - adjacency)
    assert np.diff(system.indptr).max() > int(kernel_array.CSR_LONG_ROW_ENTRIES)
    matrix_wp = scipy_to_bsr(system.tocoo(), device)
    rng = np.random.default_rng(7)
    rhs_np = rng.standard_normal((3, n))
    rhs_wp = odt.as_array2d(
        wp.array(np.ascontiguousarray(rhs_np), dtype=wp.float64, device=device), wp.float64
    )
    solution_wp = odt.as_array2d(wp.zeros((3, n), dtype=wp.float64, device=device), wp.float64)
    od.linalg.solve_spd_columns(matrix_wp, rhs_wp, solution_wp, preconditioner=preconditioner)
    exact_np = np.stack([spla.spsolve(system.tocsc(), column) for column in rhs_np])
    assert np.allclose(solution_wp.numpy(), exact_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("check_every", [0, 1])
def test_solve_spd_columns_solves_no_column(device: str, check_every: int) -> None:
    """
    Not a library comparison: an empty batch has no answer to compare, only a report to return.

    Zero right-hand-side columns used to fail inside the solver's slicing; the report must be a
    converged zero-iteration solve in the form ``check_every`` selects.
    """
    matrix_wp, rhs_wp, _, _ = _spd_system(device, n_rhs=1)
    shape = (0, rhs_wp.shape[1])
    empty_wp = odt.as_array2d(wp.zeros(shape, dtype=wp.float64, device=device), wp.float64)
    solution_wp = odt.as_array2d(wp.zeros(shape, dtype=wp.float64, device=device), wp.float64)
    report: Any = od.linalg.solve_spd_columns(
        matrix_wp, empty_wp, solution_wp, check_every=check_every
    )
    iterations, residual, tolerance = report
    if check_every == 0:
        iterations, residual, tolerance = (
            int(iterations.numpy()[0]),
            float(residual.numpy()[0]),
            float(tolerance.numpy()[0]),
        )
    assert (iterations, residual, tolerance) == (0, 0.0, 0.0)


@pytest.mark.parametrize("entry", ["solve_spd_columns", "spd_column_solver"])
@pytest.mark.parametrize("operand", ["transposed_rhs", "mismatched_solution"])
def test_column_solvers_refuse_a_wrong_column_layout(device: str, entry: str, operand: str) -> None:
    """
    Not a library comparison: a refusal, whose only reference is the documented ``(n_rhs, n)``.

    A transposed ``(n, 1)`` right-hand side passed every launch and wrote ``n`` columns into a
    buffer holding one, corrupting the allocations beside it (garbage iteration counts, then CUDA
    error 700). The shapes that must still be accepted are covered by every other test here.
    """
    matrix_wp, rhs_wp, _, _ = _spd_system(device, n_rhs=1)
    n = int(rhs_wp.shape[1])
    if operand == "transposed_rhs":
        rhs_wp = odt.as_array2d(wp.zeros((n, 1), dtype=wp.float64, device=device), wp.float64)
        solution_wp = odt.as_array2d(wp.zeros((n, 1), dtype=wp.float64, device=device), wp.float64)
    else:
        solution_wp = odt.as_array2d(wp.zeros((2, n), dtype=wp.float64, device=device), wp.float64)
    with pytest.raises(ValueError, match=rf"{entry}: rhs and solution must both be \(n_rhs, {n}\)"):
        getattr(od.linalg, entry)(matrix_wp, rhs_wp, solution_wp)


def test_solve_spd_columns_two_columns_uses_batched_cg(device: str) -> None:
    """
    Ordito against ordito: the dispatch itself, not just the answer it produces.

    Every multi-column solve under ``"diag"`` builds a ``linalg._BatchedCg``, the two-column case
    included. A block conjugate gradient sharing one Krylov subspace across exactly two columns
    was gated in here and removed again (see ``linalg._cg_columns``); a wrong gate would still
    converge to the right answer, so it needs its own assert rather than relying on a value check.
    """
    matrix_wp, rhs_wp, _dense, _rhs = _spd_system(device, n_rhs=2)
    solution_wp = wp.zeros_like(rhs_wp)
    solver = od.linalg.spd_column_solver(
        matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64), factorize=False
    )
    assert isinstance(solver, od.linalg._BatchedCg)


@pytest.mark.parametrize("shift", [1e-3, 1e-7])
def test_two_column_solve_costs_no_more_iterations_than_its_worst_column(
    device: str, shift: float
) -> None:
    """
    Not a library comparison: no reference exposes a solver's iteration count.

    The guard is against a two-column mechanism that *couples* the columns. ``_BatchedCg`` shares
    the launches and leaves each column's Krylov subspace its own, so a two-column solve costs
    exactly the worse of the two single-column solves and can never cost more. A block conjugate
    gradient over a shared subspace does not have that property -- it was measured at 4 774
    iterations against 2 230 on an ill-conditioned system while winning on a well-conditioned one,
    which is why it is gone (``linalg._cg_columns``). The small ``shift`` arm is the
    ill-conditioned member of the pair and is the one that would catch a reintroduction: a
    mechanism validated on the well-conditioned arm alone is exactly the failure this pins.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device, k=40, n_rhs=2, shift=shift)
    kwargs: _CgOptions = {
        "tol": 1e-10,
        "maxiter": 40_000,
        "check_every": 1,
        "preconditioner": "diag",
    }

    both_solution = wp.zeros_like(rhs_wp)
    both_iterations, _residual, _tol = od.linalg._BatchedCg(
        matrix_wp, rhs_wp, odt.as_array2d(both_solution, wp.float64), **kwargs
    )()

    worst_single = 0
    for column in range(2):
        single_rhs = wp.array(
            np.ascontiguousarray(rhs_np[column : column + 1]), dtype=wp.float64, device=device
        )
        single_solution = wp.zeros_like(single_rhs)
        iterations, _residual, _tol = od.linalg._BatchedCg(
            matrix_wp,
            odt.as_array2d(single_rhs, wp.float64),
            odt.as_array2d(single_solution, wp.float64),
            **kwargs,
        )()
        worst_single = max(worst_single, int(cast("int", iterations)))

    assert np.allclose(
        both_solution.numpy(), np.linalg.solve(dense_np, rhs_np.T).T, rtol=1e-5, atol=1e-5
    )
    both_iterations = cast("int", both_iterations)  # a host scalar: ``check_every`` is 1
    assert int(both_iterations) == worst_single, (
        f"a two-column solve took {int(both_iterations)} iterations where its worst column alone "
        f"takes {worst_single}: the columns are no longer independent"
    )


@pytest.mark.usefixtures("batched_engine")
@pytest.mark.parametrize("check_every", [1, 0])
def test_solve_spd_columns_check_every_is_solution_invariant(device: str, check_every: int) -> None:
    """
    Class A, against ``numpy.linalg.solve``, at every residual-test cadence of the batched solver.

    ``check_every`` only changes how often the residual is tested (``0`` tests it on the device via
    ``wp.capture_while``), never the system being solved, so every setting converges to the same
    answer. The cadence is the batched solver's: the one-block solve tests every round in-block.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _spd_system(device)
    solution_wp = wp.zeros_like(rhs_wp)
    od.linalg.solve_spd_columns(
        matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64), check_every=check_every
    )
    solution_np = np.linalg.solve(dense_np, rhs_np.T).T
    assert np.allclose(solution_wp.numpy(), solution_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("stop", ["tolerance", "cap", "look"])
@pytest.mark.parametrize("offset", [0, 1, 2, 3])
def test_batched_solve_rounds_per_test_leaves_no_trace(device: str, stop: str, offset: int) -> None:
    """
    Ordito against ordito: four rounds a device-side test answer as one round a test does.

    Whatever stops the loop -- the tolerance, the cap, or a probe's look -- does so inside the
    recorded rounds, at each of their four places here, and the rounds left of them may neither
    move the iterate nor be counted. A look is the case that bites: its columns are over their
    tolerance and under the cap, so only the idle test keeps them from stepping on.
    """
    matrix_wp, rhs_wp, _, _ = _grid_laplacian_system(device, n_rhs=2)
    # A shade more tolerance a step, for the tolerance's own stop to move through the places.
    tol = 1e-10 * 0.5**offset if stop == "tolerance" else 1e-10
    runs = []
    for rounds in (1, 4):
        solution_wp = odt.as_array2d(wp.zeros_like(rhs_wp), wp.float64)
        solver = od.linalg._BatchedCg(
            matrix_wp,
            rhs_wp,
            solution_wp,
            tol=tol,
            maxiter=24 + offset if stop == "cap" else 500,
            check_every=0,
            look=(20 + offset, 1.0, -2.0 * float(np.log(tol))) if stop == "look" else None,
            rounds_per_test=rounds,
        )
        count, residual, _ = solver()
        runs.append(
            (
                np.asarray(count.numpy() if isinstance(count, wp.array) else count),
                np.asarray(residual.numpy() if isinstance(residual, wp.array) else residual),
                solution_wp.numpy(),
            )
        )
    rounds_run = int(runs[0][0].max())
    if stop == "cap":
        assert rounds_run == 24 + offset
    elif stop == "look":
        assert rounds_run < 24 + offset
    else:
        assert rounds_run > 24 + offset
    for one, several in zip(*runs, strict=True):
        assert np.array_equal(one, several)


@pytest.mark.usefixtures("batched_engine")
@pytest.mark.parametrize("maxiter", [None, od.linalg.CG_HOST_ROUNDS + 5])
@pytest.mark.parametrize("check_every", [1, 10])
def test_solve_spd_columns_past_its_host_rounds_matches_the_device_loop(
    device: str, check_every: int, maxiter: int | None
) -> None:
    """
    Ordito against ordito: a host cadence's solve is ``check_every=0``'s, round for round.

    A solve longer than ``CG_HOST_ROUNDS`` hands its loop from the host to the device part way, on
    CUDA. The handoff may neither repeat nor drop a round, whether the solve converges or stops at
    its cap: the count, the residual and the iterate are the ones of the loop tested on the device
    throughout, on a second call against the same state, which replays the recorded loop, too.
    """
    matrix_wp, rhs_wp, _, rhs_np = _grid_laplacian_system(device, n_rhs=2)
    runs = []
    for cadence in (0, check_every):
        solution_wp = odt.as_array2d(wp.zeros_like(rhs_wp), wp.float64)
        solver = od.linalg.spd_column_solver(
            matrix_wp,
            rhs_wp,
            solution_wp,
            tol=1e-10,
            maxiter=maxiter,
            check_every=cadence,
            factorize=False,
        )
        for _ in range(2):
            solution_wp.zero_()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = solver()
            count = result[0]
            iterations = int(count.numpy()[0] if isinstance(count, wp.array) else count)
            residual, _ = od.linalg._cg_residual_and_tolerance(result)
            runs.append((iterations, residual, solution_wp.numpy()))
    reference_iterations, reference_residual, reference_np = runs[0]
    assert reference_iterations > od.linalg.CG_HOST_ROUNDS
    assert (reference_iterations == maxiter) == (maxiter is not None)
    for iterations, residual, solution_np in runs[1:]:
        assert iterations == reference_iterations
        assert np.isclose(residual, reference_residual, rtol=1e-6, atol=0.0)
        assert np.allclose(solution_np, reference_np, rtol=1e-9, atol=1e-9 * np.abs(rhs_np).max())


@pytest.mark.parametrize("check_every", [1, 0])
@pytest.mark.parametrize("engine", ["one_block", "batched"])
def test_solve_spd_columns_reports_the_worst_column_against_its_own_tolerance(
    device: str, engine: str, check_every: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against NumPy's residual of the returned iterate: the report is one column's own pair.

    Column 0 starts from zero and cannot converge in five rounds; column 1 is warm-started at its
    exact solution at a scale of ``1e12``, so its tolerance sits twelve orders above column 0's
    residual. The report is column 0's residual against column 0's tolerance -- unconverged, and
    under a host cadence a warning -- where a residual and a tolerance each maximized over the
    columns would pair column 0's residual with column 1's tolerance and read as converged. The
    residual is the one the returned iterate has, after the round at the cap, not the one that
    round started from.
    """
    if engine == "batched":
        monkeypatch.setattr(od.linalg, "CG_ONE_BLOCK_MAX_ROWS", 0)
        monkeypatch.setattr(od.linalg, "CG_ONE_BLOCK_MAX_ROWS_CPU", 0)
    matrix_wp, _, dense_np, rhs_np = _grid_laplacian_system(device, n_rhs=1)
    exact_np = 1e12 * np.random.default_rng(2).standard_normal(dense_np.shape[0])
    rhs_np = np.stack([rhs_np[0], dense_np @ exact_np])
    rhs_wp = odt.as_array2d(wp.array(rhs_np, dtype=wp.float64, device=device), wp.float64)
    initial_np = np.stack([np.zeros_like(exact_np), exact_np])
    solution_wp = odt.as_array2d(wp.array(initial_np, dtype=wp.float64, device=device), wp.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = od.linalg.solve_spd_columns(
            matrix_wp, rhs_wp, solution_wp, tol=1e-10, maxiter=5, check_every=check_every
        )
    residual, tolerance = od.linalg._cg_residual_and_tolerance(result)
    iterations = result[0]
    if isinstance(iterations, wp.array):
        iterations = int(iterations.numpy()[0])
    solution_np = solution_wp.numpy()
    true_np = np.linalg.norm(rhs_np[0] - dense_np @ solution_np[0])
    assert iterations == 5
    assert residual > tolerance
    assert np.isclose(tolerance, 1e-10 * np.linalg.norm(rhs_np[0]), rtol=1e-9)
    assert np.isclose(residual, true_np, rtol=1e-6)
    cap_warnings = [w for w in caught if "iteration cap" in str(w.message)]
    assert len(cap_warnings) == (1 if check_every > 0 else 0)


@pytest.mark.parity(
    "spd_column_solver_amortized",
    "numpy",
    benchmarked=False,
    reason="same dense-LU-against-iterative-CG mismatch as the solve_spd_columns claims above, and "
    "this group additionally measures *reuse* across calls -- numpy has no hoisted-state form to "
    "amortize, so there is nothing on its side for the amortization axis to time. The answer each "
    "reused call converges to is what is comparable.",
)
@pytest.mark.parametrize("check_every", [0, 5])
def test_spd_column_solver_reads_a_rewritten_rhs_on_every_call(
    device: str, check_every: int
) -> None:
    """
    Class A, against ``numpy.linalg.solve``, for a right-hand side rewritten between two calls.

    The state records its device-side loop once and replays it on every later call, and it
    captures ``rhs`` at construction; both are only correct if each call re-reads the buffer. A
    second call against the *same* right-hand side cannot show that -- it is already converged,
    and a replay that ignored the new values would still return the old, correct answer -- so the
    second right-hand side here differs, and the call must run iterations to reach it. The
    state warm-starts each call from ``solution``, so the second call starts from the first
    answer.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _spd_system(device)
    solution_wp = wp.zeros_like(rhs_wp)
    solver = od.linalg.spd_column_solver(
        matrix_wp,
        rhs_wp,
        odt.as_array2d(solution_wp, wp.float64),
        check_every=check_every,
        factorize=False,
    )
    solver()
    second_np = np.roll(rhs_np, 1, axis=1) - 0.5 * rhs_np
    rhs_wp.assign(np.ascontiguousarray(second_np))
    iterations, _, _ = solver()
    # Device arrays under ``check_every=0``, host scalars otherwise.
    assert int(iterations.numpy()[0] if isinstance(iterations, wp.array) else iterations) > 0
    solution_np = np.linalg.solve(dense_np, second_np.T).T
    assert np.allclose(solution_wp.numpy(), solution_np, rtol=1e-5, atol=1e-5)


def test_spd_column_solver_factors_its_operator_from_its_second_call(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve``: from the second call the state solves by factorization.

    Zero iterations, and still re-reading a rewritten right-hand side. The factorization is the
    state's own: a second state over the same operator iterates again on its first call.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _spd_system(device)
    solution_wp = wp.zeros_like(rhs_wp)
    solver = od.linalg.spd_column_solver(matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64))
    first, _, _ = solver()
    for scale in (1.0, -0.5):
        second_np = scale * np.roll(rhs_np, 1, axis=1)
        rhs_wp.assign(np.ascontiguousarray(second_np))
        iterations, _, _ = solver()
        assert int(iterations.numpy()[0] if isinstance(iterations, wp.array) else iterations) == 0
        solution_np = np.linalg.solve(dense_np, second_np.T).T
        assert np.allclose(solution_wp.numpy(), solution_np, rtol=1e-9, atol=1e-9)
    assert int(first.numpy()[0] if isinstance(first, wp.array) else first) > 0
    fresh = od.linalg.spd_column_solver(matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64))
    solution_wp.zero_()
    again, _, _ = fresh()
    assert int(again.numpy()[0] if isinstance(again, wp.array) else again) > 0


def test_solve_spd_columns_keeps_nothing_between_calls(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve``: a repeated one-shot solve iterates every time.

    ``solve_spd_columns`` holds no factorization across calls: its second call over the same
    operator runs the conjugate gradient again.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _spd_system(device)
    solution_wp = odt.as_array2d(wp.zeros_like(rhs_wp), wp.float64)
    for _ in range(2):
        solution_wp.zero_()
        iterations, _, _ = od.linalg.solve_spd_columns(
            matrix_wp, rhs_wp, solution_wp, check_every=1
        )
        assert iterations > 0
        expected_np = np.linalg.solve(dense_np, rhs_np.T).T
        assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("budget", [None, 2])
def test_solve_spd_columns_verified_solve_factors_only_when_it_must(
    device: str, budget: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: the factorization is built exactly when needed.

    Under the default budget the iteration converges, passes its verification and leaves the
    caller's ``OperatorFactorization`` empty; under a two-round budget it is rejected, factored
    into it and solved there. A held factorization then answers the next solve with no iteration.
    """
    if budget is not None:
        monkeypatch.setattr(od.linalg, "CG_FACTOR_AFTER_ROUNDS", budget)
    matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device)
    expected_np = np.linalg.solve(dense_np, rhs_np.T).T
    held = od.linalg.OperatorFactorization(matrix_wp)
    solution_wp = odt.as_array2d(wp.zeros_like(rhs_wp), wp.float64)
    iterations, _, _ = od.linalg.solve_spd_columns(
        matrix_wp, rhs_wp, solution_wp, tol=1e-10, check_every=1, factorization=held
    )
    assert (held.factorization is not None) == (budget is not None)
    assert (iterations == 0) == (budget is not None)
    assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-8, atol=1e-8)

    assert held.factor()
    solution_wp.zero_()
    iterations, _, _ = od.linalg.solve_spd_columns(
        matrix_wp, rhs_wp, solution_wp, tol=1e-10, check_every=1, factorization=held
    )
    assert iterations == 0
    assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("preconditioner", ["diag", "chebyshev"])
def test_solve_spd_columns_polynomial_solves_take_their_own_budget(
    device: str, preconditioner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: a polynomial-preconditioned solve's budget is its own.

    With ``CG_FACTOR_AFTER_POLYNOMIAL_ROUNDS`` at two rounds and the general budget untouched,
    the Jacobi-Chebyshev solve is rejected and factored, the Jacobi one iterates to convergence.
    """
    monkeypatch.setattr(od.linalg, "CG_FACTOR_AFTER_POLYNOMIAL_ROUNDS", 2)
    matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device)
    held = od.linalg.OperatorFactorization(matrix_wp)
    solution_wp = odt.as_array2d(wp.zeros_like(rhs_wp), wp.float64)
    iterations, _, _ = od.linalg.solve_spd_columns(
        matrix_wp,
        rhs_wp,
        solution_wp,
        tol=1e-10,
        check_every=1,
        preconditioner=preconditioner,
        factorization=held,
    )
    polynomial = preconditioner == "chebyshev"
    assert (held.factorization is not None) == polynomial
    assert (iterations == 0) == polynomial
    expected_np = np.linalg.solve(dense_np, rhs_np.T).T
    assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-8, atol=1e-8)


def test_solve_spd_columns_warns_when_no_verified_solution_exists(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unconverged iterate whose operator cannot be factored warns, at ``check_every=0`` too."""
    matrix_wp, rhs_wp, _, _ = _grid_laplacian_system(device)
    held = od.linalg.OperatorFactorization(matrix_wp)
    monkeypatch.setattr(held, "factor", lambda: False)
    solution_wp = odt.as_array2d(wp.zeros_like(rhs_wp), wp.float64)
    with pytest.warns(UserWarning, match="cannot be factored"):
        od.linalg.solve_spd_columns(
            matrix_wp, rhs_wp, solution_wp, maxiter=4, check_every=0, factorization=held
        )


def test_verified_solve_rejects_a_nan_iterate(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve``: a ``NaN`` iterate fails verification and is factored.

    A ``NaN`` initial guess makes every residual ``NaN``, which stops the iteration at once and
    fails ``residual > threshold`` as surely as ``<=``; the verification must read it as outside
    its threshold, so the factorization answers. Under a host cadence, whose convergence half is
    tested on the host.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device)
    held = od.linalg.OperatorFactorization(matrix_wp)
    solution_wp = odt.as_array2d(
        wp.full(rhs_wp.shape, np.nan, dtype=wp.float64, device=device), wp.float64
    )
    od.linalg.solve_spd_columns(matrix_wp, rhs_wp, solution_wp, check_every=1, factorization=held)
    assert held.factorization is not None
    expected_np = np.linalg.solve(dense_np, rhs_np.T).T
    assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-8, atol=1e-8)
    # The convergence half alone: the exact solution passes the backward-error half, so only a
    # ``NaN`` residual read as outside its threshold rejects it.
    assert od.linalg._verdict(matrix_wp, rhs_wp, solution_wp, (1, 0.0, 1.0), 1e-10, held) == 0
    assert od.linalg._verdict(matrix_wp, rhs_wp, solution_wp, (1, np.nan, 1.0), 1e-10, held) != 0
    # The device form tells an unconverged column from a converged one failing the backward-error
    # half (the adaptive probe escalates on the first only), on one reused flag.
    n_columns = int(rhs_wp.shape[0])
    inside = wp.zeros(n_columns, dtype=wp.float64, device=device)
    bound = wp.ones(n_columns, dtype=wp.float64, device=device)
    outside = wp.full(n_columns, 2.0, dtype=wp.float64, device=device)
    perturbed_wp = odt.as_array2d(
        wp.array(expected_np + 1e-3, dtype=wp.float64, device=device), wp.float64
    )
    unconverged = int(kernel_linalg.BACKWARD_ERROR_UNCONVERGED)
    failed = int(kernel_linalg.BACKWARD_ERROR_FAILED)
    for result, answer, verdict in (
        ((1, inside, bound), solution_wp, 0),
        ((1, outside, bound), solution_wp, unconverged),
        ((1, inside, bound), perturbed_wp, failed),
        ((1, outside, bound), perturbed_wp, unconverged),
        ((1, inside, bound), solution_wp, 0),
    ):
        assert od.linalg._verdict(matrix_wp, rhs_wp, answer, result, 1e-10, held) == verdict


def test_solve_spd_columns_warns_on_a_nan_iterate(device: str) -> None:
    """A solve stopped on a ``NaN`` residual, well inside its cap, warns rather than passing."""
    matrix_wp, rhs_wp, _, _ = _grid_laplacian_system(device)
    solution_wp = odt.as_array2d(
        wp.full(rhs_wp.shape, np.nan, dtype=wp.float64, device=device), wp.float64
    )
    with pytest.warns(UserWarning, match="non-finite residual"):
        _, residual, _ = od.linalg.solve_spd_columns(matrix_wp, rhs_wp, solution_wp, check_every=1)
    assert np.isnan(residual)


def test_solve_spd_columns_does_not_iterate_on_past_an_indefinite_operator(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    An operator indefinite either way round is refused at once: the budget, then a warning.

    Only an operator too large to factor keeps iterating to the full cap; this one, with both
    signs on its diagonal, is past what conjugate gradient converges on, so the solve runs its
    budget once and warns rather than spending the remaining ``maxiter``.
    """
    n = 64
    signs_np = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    laplacian_np = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    matrix_wp = scipy_to_bsr(sp.coo_matrix(laplacian_np + 3.0 * np.diag(signs_np)), device)
    rhs_wp = odt.as_array2d(wp.ones((1, n), dtype=wp.float64, device=device), wp.float64)
    solution_wp = odt.as_array2d(wp.zeros((1, n), dtype=wp.float64, device=device), wp.float64)
    monkeypatch.setattr(od.linalg, "CG_FACTOR_AFTER_ROUNDS", 4)
    runs: list[int] = []
    original = od.linalg._cg_columns

    def counted(*args: Any, **kwargs: Any) -> Any:
        runs.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(od.linalg, "_cg_columns", counted)
    held = od.linalg.OperatorFactorization(matrix_wp)
    with pytest.warns(UserWarning, match="cannot be factored"):
        od.linalg.solve_spd_columns(matrix_wp, rhs_wp, solution_wp, factorization=held)
    assert held.factorization is None
    assert len(runs) == 1


def test_solve_spd_columns_iterates_past_its_rent_when_nothing_can_be_factored(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: an operator over budget goes back to iterating.

    Two rounds cannot converge on the grid, and with ``CHOLESKY_MEMORY_BUDGET`` too small to factor
    the operator the solve keeps iterating up to its cap instead of warning: the result is the
    converged answer with no factorization held.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device, k=12, n_rhs=2)
    monkeypatch.setattr(od.linalg, "CG_FACTOR_AFTER_ROUNDS", 2)
    monkeypatch.setattr(od.cholesky, "CHOLESKY_MEMORY_BUDGET", 1024)
    held = od.linalg.OperatorFactorization(matrix_wp)
    solution_wp = odt.as_array2d(wp.zeros_like(rhs_wp), wp.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        od.linalg.solve_spd_columns(
            matrix_wp, rhs_wp, solution_wp, tol=1e-12, check_every=1, factorization=held
        )
    assert held.factorization is None
    assert np.allclose(
        solution_wp.numpy(), np.linalg.solve(dense_np, rhs_np.T).T, rtol=1e-8, atol=1e-8
    )


def test_solve_spd_columns_warns_when_iterating_past_its_rent_still_fails(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: the iteration past the rent that also fails warns, unfactored.

    The operator is over ``CHOLESKY_MEMORY_BUDGET``, so the verified solve iterates on from its
    rent of two rounds up to a cap of six; six Jacobi rounds cannot reach ``1e-12`` on the nearly
    singular grid, so the second verification fails as well and the solve warns.
    """
    matrix_wp, rhs_wp, _dense_np, _rhs_np = _grid_laplacian_system(device, k=12, shift=1e-7)
    monkeypatch.setattr(od.linalg, "CG_FACTOR_AFTER_ROUNDS", 2)
    monkeypatch.setattr(od.cholesky, "CHOLESKY_MEMORY_BUDGET", 1024)
    held = od.linalg.OperatorFactorization(matrix_wp)
    runs: list[int] = []
    original = od.linalg._cg_columns

    def counted(*args: Any, **kwargs: Any) -> Any:
        runs.append(int(kwargs["maxiter"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(od.linalg, "_cg_columns", counted)
    solution_wp = odt.as_array2d(wp.zeros_like(rhs_wp), wp.float64)
    with pytest.warns(UserWarning, match="cannot be factored"):
        od.linalg.solve_spd_columns(
            matrix_wp,
            rhs_wp,
            solution_wp,
            tol=1e-12,
            maxiter=6,
            check_every=1,
            preconditioner="diag",
            factorization=held,
        )
    assert held.factorization is None
    assert runs == [2, 4]


def test_solve_spd_columns_rejects_another_operators_factorization(device: str) -> None:
    """A factorization is matched to its operator by identity, as in ``solve_spd_settled``."""
    matrix_wp, rhs_wp, _, _ = _grid_laplacian_system(device)
    other_wp, _, _, _ = _grid_laplacian_system(device)
    solution_wp = odt.as_array2d(wp.zeros_like(rhs_wp), wp.float64)
    with pytest.raises(ValueError, match="another operator"):
        od.linalg.solve_spd_columns(
            matrix_wp, rhs_wp, solution_wp, factorization=od.linalg.OperatorFactorization(other_wp)
        )


def test_solve_spd_settled_solves_by_a_held_factorization(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve``: a held factorization answers with zero rounds.

    An ``OperatorFactorization`` factored by its holder is solved by directly; released, the next
    solve iterates again.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _spd_system(device)
    rhs_1d = odt.as_dense(rhs_wp[0])
    held = od.linalg.OperatorFactorization(matrix_wp)
    assert held.factor()
    assert held.nbytes > 0
    expected_np = np.linalg.solve(dense_np, rhs_np[0])
    for factored in (True, False):
        solution_wp = wp.zeros(rhs_1d.shape[0], dtype=wp.float64, device=device)
        rounds = od.linalg.solve_spd_settled(
            matrix_wp,
            rhs_1d,
            solution_wp,
            check_rounds=16,
            change_tolerance=1e-6,
            settle_rounds=192,
            factorization=held,
        )
        assert (int(rounds.numpy()[0]) == 0) == factored
        assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-6, atol=1e-6)
        held.release()
    assert held.nbytes == 0


def test_operator_factorization_rejects_invalid_use(device: str) -> None:
    """
    Not a library comparison: each documented ``ValueError`` of ``OperatorFactorization`` raises.

    A ``float32`` operator, a partition given by half (``fixed_mask`` without ``free_map``), and a
    solve before anything is factored.
    """
    matrix_wp, rhs_wp, _dense_np, _rhs_np = _spd_system(device, n=16, n_rhs=1)
    narrow_wp = wps.bsr_copy(
        matrix_wp,
        scalar_type=wp.float32,  # pyright: ignore[reportArgumentType]  # Warp types it an instance
    )
    assert odt.has_blocks(narrow_wp, wp.float32)
    with pytest.raises(ValueError, match="float64 or wp"):
        od.linalg.OperatorFactorization(narrow_wp)
    with pytest.raises(ValueError, match="give fixed_mask and free_map together"):
        od.linalg.OperatorFactorization(
            matrix_wp, fixed_mask=wp.zeros(16, dtype=wp.bool, device=device)
        )
    held = od.linalg.OperatorFactorization(matrix_wp)
    rhs_1d = odt.as_dense(rhs_wp[0])
    with pytest.raises(ValueError, match="nothing is factored"):
        held.solve(rhs_1d, wp.zeros_like(rhs_1d), tol=1e-12)


def test_operator_factorization_solves_a_block_operator(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve``: a ``wp.mat22d`` operator factors and solves.

    The block operator is factored as its scalar expansion, and a ``wp.vec2d`` right-hand side is
    solved through its interleaved ``float64`` view; a wrong interleaving would solve a permuted
    system.
    """
    matrix_wp, dense_np, rhs_np = _block_system(device)
    n_blocks = rhs_np.shape[0]
    held = od.linalg.OperatorFactorization(matrix_wp)
    assert held.factor()
    rhs_wp = wp.array(np.ascontiguousarray(rhs_np), dtype=wp.vec2d, device=device)
    solution_wp = wp.zeros(n_blocks, dtype=wp.vec2d, device=device)
    held.solve(rhs_wp, solution_wp, tol=1e-12)
    expected_np = np.linalg.solve(dense_np, rhs_np.ravel()).reshape(n_blocks, 2)
    assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-10, atol=1e-12)


def test_solve_spd_settled_leaves_an_indefinite_operator_unfactored(device: str) -> None:
    """
    Not a library comparison: an indefinite operator has no definite solve to compare against.

    The settled iterate is rejected by the backward-error check, the fallback factorization finds
    the operator indefinite either way round, and the solve returns its rounds without a warning
    (documented: the check cannot tell a far field from a wrong answer). The holder remembers the
    refusal, so a later ``factor`` answers ``False`` without trying again.
    """
    n = 64
    signs_np = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    laplacian_np = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    matrix_wp = scipy_to_bsr(sp.coo_matrix(laplacian_np + 3.0 * np.diag(signs_np)), device)
    rhs_wp = wp.ones(n, dtype=wp.float64, device=device)
    held = od.linalg.OperatorFactorization(matrix_wp)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        od.linalg.solve_spd_settled(
            matrix_wp,
            rhs_wp,
            wp.zeros_like(rhs_wp),
            check_rounds=1,
            change_tolerance=10.0,
            settle_rounds=1,
            factorization=held,
        )
    assert held.iterate_rejected
    assert held.refused
    assert held.factorization is None
    assert not held.factor()


def test_solve_spd_settled_rejects_an_unsupported_system(device: str) -> None:
    """
    Not a library comparison: each guard of ``solve_spd_settled`` raises with its message.

    Another operator's factorization, a preconditioner with columns, and a single column under a
    preconditioner other than its own Jacobi are refused before any solve.
    """
    matrix_wp, rhs_wp, _, _ = _spd_system(device, n=16, n_rhs=2)
    other_wp, _, _, _ = _spd_system(device, n=16, n_rhs=2)
    rhs_1d = odt.as_dense(rhs_wp[0])
    with pytest.raises(ValueError, match="another operator than matrix"):
        od.linalg.solve_spd_settled(
            matrix_wp,
            rhs_1d,
            wp.zeros_like(rhs_1d),
            factorization=od.linalg.OperatorFactorization(other_wp),
            check_rounds=4,
            change_tolerance=1e-8,
            settle_rounds=64,
        )
    with pytest.raises(ValueError, match="with no preconditioner argument"):
        od.linalg.solve_spd_settled(
            matrix_wp,
            rhs_wp,
            wp.zeros_like(rhs_wp),
            preconditioner=od.linalg.jacobi_preconditioner(matrix_wp),
            check_rounds=4,
            change_tolerance=1e-8,
            settle_rounds=64,
        )
    with pytest.raises(ValueError, match="under its own Jacobi"):
        od.linalg.solve_spd_settled(
            matrix_wp,
            rhs_1d,
            wp.zeros_like(rhs_1d),
            preconditioner=od.linalg.chebyshev_preconditioner(matrix_wp),
            check_rounds=4,
            change_tolerance=1e-8,
            settle_rounds=64,
        )


@pytest.mark.parametrize("factorable", [True, False], ids=["factored", "over-budget"])
def test_solve_spd_settled_falls_back_on_a_rejected_iterate(
    device: str, monkeypatch: pytest.MonkeyPatch, factorable: bool
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: an iterate settled too early is replaced by a factor.

    A change tolerance of ten settles after the first check, far from the solution; the
    backward-error check rejects it and a factorization answers to ``1e-12``. When the operator
    cannot be factored (``CHOLESKY_MEMORY_BUDGET`` too small) the system is marched instead, to the
    same bound and without a warning. Mutation probe: returning the rejected iterate there (the old
    rule) leaves an error above ``1e-4``.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _spd_system(device)
    rhs_1d = odt.as_dense(rhs_wp[0])
    expected_np = np.linalg.solve(dense_np, rhs_np[0])
    if not factorable:
        monkeypatch.setattr(od.cholesky, "CHOLESKY_MEMORY_BUDGET", 1024)
    solution_wp = wp.zeros(rhs_1d.shape[0], dtype=wp.float64, device=device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        od.linalg.solve_spd_settled(
            matrix_wp, rhs_1d, solution_wp, check_rounds=1, change_tolerance=10.0, settle_rounds=1
        )
    error = np.abs(solution_wp.numpy() - expected_np).max()
    messages = [str(warning.message) for warning in caught]
    assert messages == []
    assert error < 1e-12


def _strip_heat_system(
    device: str, cells: int = 160
) -> tuple[odt.BsrMatrix[wp.float64], np.ndarray]:
    """
    Build a ``cells x 2`` strip's heat system at ``t = 0.25`` and its vertices' ``x``.

    A unit edge is two ``sqrt(t)``, so a field diffused from one end falls by about ``e^-1.8`` an
    edge, ``1e-120`` along the strip: far below conjugate gradient's round-off, within ``float64``.
    """
    vertices_wp, faces_wp = od.creation.grid(
        count=(cells + 1, 3), extents=(float(cells), 2.0), center=False, device=device
    )
    system = od.heat.heat_operators(vertices_wp, faces_wp, 0.25)[0]
    return system, vertices_wp.numpy()[:, 0].astype(np.float64)


@pytest.mark.parametrize("system", ["strip", "strip-columns", "torus", "torus-vectors"])
@pytest.mark.parametrize("deterministic", [False, True], ids=["in-place", "deterministic"])
def test_solve_spd_settled_relaxes_overlapping_patches(
    device: str, monkeypatch: pytest.MonkeyPatch, system: str, deterministic: bool
) -> None:
    """
    Class A, against ``scipy.sparse.linalg.spsolve``: every entry to ``1e-6`` of its own vicinity.

    With the rows' positions held in a factorization, CUDA solves a diffusion by overlapping
    patches, so the settled iteration must not be built there; the CPU iterates. The strip's
    field falls by ``1e-120`` over two patches, more than ``float32`` spans within either. Mutation
    probes: keeping a settled row's round-off in the patch's right-hand side
    (``patch_relaxation``'s ``residual[s]`` with no test of ``sum``) never settles the strip and
    falls to the iteration; adding the correction to one lane fewer leaves rows at zero.
    """
    if system.startswith("strip"):
        matrix_wp, xs = _strip_heat_system(device)
        vertices_wp, _ = od.creation.grid(
            count=(161, 3), extents=(160.0, 2.0), center=False, device=device
        )
        rhs_np = np.zeros((2 if system == "strip-columns" else 1, xs.size))
        rhs_np[0, xs == 0.0] = 1.0
        rhs_np[-1, xs == (0.0 if len(rhs_np) == 1 else xs.max())] = 1.0
    else:
        vertices_wp, faces_wp = od.creation.torus(2.0, 0.7, device=device)
        if system == "torus":
            matrix_wp = od.heat.heat_operators(vertices_wp, faces_wp)[0]
        else:
            matrix_wp = od.heat.vector_heat_operators(vertices_wp, faces_wp)[0]
        rhs_np = np.zeros((1, int(matrix_wp.nrow) * matrix_wp.block_shape[0]))
        rhs_np[0, 0] = 1.0
    if odt.has_blocks(matrix_wp, wp.mat22d):
        scalar_sp = bsr_to_csr(od.array.scalar_expansion(matrix_wp)).tocsc()
    else:
        scalar_sp = bsr_to_csr(matrix_wp).tocsc()
    expected_np = np.stack([spla.spsolve(scalar_sp, column) for column in rhs_np])
    assert np.ptp(expected_np) > 1e-3 * np.abs(expected_np).max()
    magnitude_np = np.stack([abs(scalar_sp) @ np.abs(column) for column in expected_np])
    magnitude_np /= scalar_sp.diagonal()
    if system == "torus-vectors":
        # A component that vanishes by symmetry beside its other one: a vector has one size.
        magnitude_np = np.repeat(magnitude_np.reshape(-1, 2).max(axis=1), 2)[None]

    settled: list[object] = []
    cached = od.linalg._cached_solver

    def counting(*args: Any, **kwargs: Any) -> Any:
        settled.append(kwargs.get("settle"))
        return cached(*args, **kwargs)

    monkeypatch.setattr(od.linalg, "_cached_solver", counting)
    rhs_wp: odt.ArrayNd = wp.array(np.ascontiguousarray(rhs_np), dtype=wp.float64, device=device)
    if system == "torus-vectors":
        rhs_wp = wp.array(rhs_np.reshape(-1, 2), dtype=wp.vec2d, device=device)
    elif len(rhs_np) == 1:
        rhs_wp = rhs_wp.reshape((rhs_np.size,))
    answers = []
    with od.config.deterministic(deterministic):
        for _ in range(3):
            solution_wp = wp.zeros_like(rhs_wp)
            holder = od.linalg.OperatorFactorization(matrix_wp, vertices_wp)
            od.linalg.solve_spd_settled(
                matrix_wp,
                rhs_wp,
                solution_wp,
                check_rounds=16,
                change_tolerance=1e-8,
                settle_rounds=64,
                factorization=holder,
                narrow_values=False,
            )
            answers.append(solution_wp.numpy().reshape(expected_np.shape))
            if wp.get_device(device).is_cuda:
                assert settled == []
                assert holder.factorization is None
                assert not holder.iterate_rejected
    if deterministic:
        assert np.array_equal(answers[0], answers[1])
        assert np.array_equal(answers[0], answers[2])
    for answer_np in answers:
        assert np.all(np.abs(answer_np - expected_np) <= 1e-6 * magnitude_np)


@pytest.mark.parametrize("scattered_positions", [False, True])
@pytest.mark.parametrize("system", ["scalar-columns", "vectors"])
def test_solve_spd_settled_skips_only_patches_at_rest(
    monkeypatch: pytest.MonkeyPatch, system: str, scattered_positions: bool
) -> None:
    """
    Ordito against ordito: the rounds that skip patches at rest against every patch each round.

    The oracle is the same solve with every patch marked as reading too many others to list, so
    none is skipped, and in deterministic mode the two agree bit for bit. Rows given random
    positions make patches that really do read too many. Mutation probe: a patch that asks only
    whether it wrote itself, not whether those it reads did, leaves the front where it started.
    """
    if not wp.is_cuda_available():
        pytest.skip("the patches run on CUDA only")
    device = "cuda:0"
    vertices, faces = od.creation.icosphere(subdivisions=6, device=device)
    n = vertices.size
    if system == "vectors":
        matrix: Any = od.heat.vector_heat_operators(vertices, faces)[0]
        rhs_np = np.zeros((n, 2))
        rhs_np[0] = 1.0
        rhs: Any = wp.array(rhs_np, dtype=wp.vec2d, device=device)
    else:
        matrix = od.heat.heat_operators(vertices, faces)[0]
        rhs_np = np.zeros((2, n))
        rhs_np[[0, 1], [0, n // 2]] = 1.0
        rhs = wp.array(rhs_np, dtype=wp.float64, device=device)
    if scattered_positions:
        points_np = np.random.default_rng(0).random((n, 3)).astype(np.float32)
        vertices = wp.array(points_np, dtype=wp.vec3, device=device)

    near: list[Any] = []
    touched: list[Any] = []
    launch_tiled = _launch.launch_tiled
    skipping = True

    def watched(kernel: Any, *args: Any, **kwargs: Any) -> Any:
        launched = launch_tiled(kernel, *args, **kwargs)
        if kernel is kernel_patches.build_patches:
            near.append(kwargs["outputs"][5])
            if not skipping:
                near[-1].fill_(kernel_patches._READS_MANY)
        elif kernel in (kernel_patches.patch_round, kernel_patches.patch_round_blocks):
            touched.append(kwargs["outputs"][0])
        return launched

    monkeypatch.setattr(_launch, "launch_tiled", watched)

    def solve() -> tuple[np.ndarray, int]:
        near.clear()
        touched.clear()
        solution = wp.zeros_like(rhs)
        od.linalg.solve_spd_settled(
            matrix,
            rhs,
            solution,
            check_rounds=16,
            change_tolerance=1e-8,
            settle_rounds=64,
            factorization=od.linalg.OperatorFactorization(matrix, vertices),
        )
        return solution.numpy(), len(touched)

    with od.config.deterministic(True):
        answer_np, launched = solve()
        lists_np = near[0].numpy().reshape(-1, kernel_patches.PATCH_NEAR)
        stamps_np = touched[-1].numpy()
        skipping = False
        expected_np, expected_launched = solve()
    reads_many = lists_np[:, 0] == kernel_patches._READS_MANY
    assert np.all(reads_many) if scattered_positions else not np.any(reads_many)
    if not scattered_positions:
        assert np.all(np.any(lists_np == np.arange(len(lists_np))[:, None], axis=1))
        # The last turn is ``launched``: patches that last wrote long before it have been at rest.
        assert np.mean(stamps_np < launched // 2) > 0.1
    assert launched == expected_launched
    assert np.ptp(expected_np) > 1e-3
    assert np.array_equal(answer_np, expected_np)


@pytest.mark.parametrize(
    "outcome", ["unfit", "stalled", "slow", "hard"], ids=["unfit", "stalled", "slow", "hard"]
)
def test_solve_spd_settled_leaves_what_patches_cannot_solve(
    device: str, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """
    Class A, against ``scipy.sparse.linalg.spsolve``: every way out of the patches is right too.

    A hub joined to more rows than a patch's entries allow (``unfit``), a round limit of two
    (``stalled``, whose iterate the iteration starts from), and the gates forced to call the patches
    slow (iterated) and hard (factored, with no iteration built). Mutation probe: an unfit patch
    that is not counted lets the rounds run with rows missing, wrong by more than ``1e-2``.
    """
    if outcome == "unfit":
        # Every row of the first patch is coupled to 60 others of it.
        n = 512
        rows_np, cols_np = np.meshgrid(np.arange(256), np.arange(1, 31), indexing="ij")
        i, j = rows_np.ravel(), ((rows_np + cols_np) % 256).ravel()
        off = sp.coo_matrix((np.full(i.size, -0.02), (i, j)), shape=(n, n))
        matrix_wp = scipy_to_bsr((off + off.T + 2.0 * sp.eye(n)).tocoo(), device)
        points_np = np.stack([np.arange(n), np.zeros(n), np.zeros(n)], axis=1)
        points_wp = wp.array(points_np.astype(np.float32), dtype=wp.vec3, device=device)
    else:
        points_wp, faces_wp = od.creation.torus(2.0, 0.7, device=device)
        matrix_wp = od.heat.heat_operators(points_wp, faces_wp)[0]
    if outcome == "stalled":
        monkeypatch.setattr(od.linalg, "_PATCH_ROUNDS", 2)
        monkeypatch.setattr(od.linalg, "_PATCH_ROUNDS_PER_WIDTH", 0.0)
    elif outcome != "unfit":
        monkeypatch.setattr(od.linalg, f"_PATCH_{outcome.upper()}_SHARE", -1.0)
    n_rows = int(matrix_wp.nrow)
    rhs_np = np.zeros(n_rows)
    rhs_np[0] = 1.0
    scalar_sp = bsr_to_csr(matrix_wp).tocsc()
    expected_np = np.atleast_1d(spla.spsolve(scalar_sp, rhs_np))
    assert np.ptp(expected_np) > 1e-3 * np.abs(expected_np).max()
    settled: list[object] = []
    cached = od.linalg._cached_solver

    def counting(*args: Any, **kwargs: Any) -> Any:
        settled.append(kwargs.get("settle"))
        return cached(*args, **kwargs)

    monkeypatch.setattr(od.linalg, "_cached_solver", counting)
    holder = od.linalg.OperatorFactorization(matrix_wp, points_wp)
    solution_wp = wp.zeros(n_rows, dtype=wp.float64, device=device)
    od.linalg.solve_spd_settled(
        matrix_wp,
        wp.array(rhs_np, dtype=wp.float64, device=device),
        solution_wp,
        check_rounds=16,
        change_tolerance=1e-8,
        settle_rounds=64,
        factorization=holder,
    )
    factored = outcome == "hard" and wp.get_device(device).is_cuda
    assert holder.iterate_rejected == factored
    assert (holder.factorization is not None) == factored
    assert len(settled) == (0 if factored else 1)
    assert np.abs(solution_wp.numpy() - expected_np).max() <= 1e-7 * np.abs(expected_np).max()


@pytest.mark.parametrize("probed", [True, False], ids=["probed", "after-a-rejected-iterate"])
@pytest.mark.parametrize("n_columns", [1, 2], ids=["one-column", "two-columns"])
def test_solve_spd_settled_marches_an_operator_too_large_to_factor(
    device: str, monkeypatch: pytest.MonkeyPatch, n_columns: int, probed: bool
) -> None:
    """
    Class A, against ``scipy.sparse.linalg.spsolve``: past the budget the settled solve marches.

    A strip's heat system diffused from one end (and, as a second column, from the other): the
    field falls by ``1e-120`` along the strip, where a conjugate-gradient iterate is round-off
    past ``1e-16`` of the peak. ``CHOLESKY_MEMORY_BUDGET`` refuses the factorization: its analysis
    says so before any iteration and the system is marched at once, or (``probed`` off, the size
    test bypassed) the iterate is made to fail its check (a change tolerance of ten settles at the
    first check), the fallback is refused and the system is marched then. Either way every entry
    is within ``1e-6`` of itself of the direct solve, a second solve through the same
    ``OperatorFactorization`` marches at once and repeats the first bit for bit, and
    ``iterate_rejected`` says whether an iteration ran. Mutation probes: a zero margin
    (``_MARCH_MARGIN``) finishes rows the band's zero edge still pulls down, ``1e-2`` off;
    ``_MARCH_RESOLVED`` at 40 finishes round-off, worse than ``1e-1``; not asking the analysis
    first builds a settled iteration when probed; a second solve that does not march at once
    builds a second one.
    """
    system_wp, xs = _strip_heat_system(device)
    n = xs.size
    system_sp = bsr_to_csr(system_wp)
    rhs_np = np.zeros((n_columns, n))
    rhs_np[0, xs == 0.0] = 1.0
    if n_columns == 2:
        rhs_np[1, xs == xs.max()] = 1.0
    expected_np = np.stack([spla.spsolve(system_sp.tocsc(), column) for column in rhs_np])
    assert expected_np.min() < 1e-100 * expected_np.max()
    monkeypatch.setattr(od.cholesky, "CHOLESKY_MEMORY_BUDGET", 1024)
    if not probed:
        monkeypatch.setattr(od.linalg, "_FACTOR_ROW_BYTES", 0)
    settled: list[object] = []
    cached = od.linalg._cached_solver

    def counting(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("settle") is not None:
            settled.append(kwargs["settle"])
        return cached(*args, **kwargs)

    monkeypatch.setattr(od.linalg, "_cached_solver", counting)
    holder = od.linalg.OperatorFactorization(system_wp)
    rhs_wp = wp.array(np.ascontiguousarray(rhs_np), dtype=wp.float64, device=device)
    rhs_arg: odt.ArrayNd = (
        rhs_wp.reshape((n,)) if n_columns == 1 else odt.as_array2d(rhs_wp, wp.float64)
    )
    answers = []
    for _ in range(2):
        solution_wp = wp.zeros(rhs_arg.shape, dtype=wp.float64, device=device)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            od.linalg.solve_spd_settled(
                system_wp,
                rhs_arg,
                solution_wp,
                check_rounds=1,
                change_tolerance=10.0,
                settle_rounds=1,
                factorization=holder,
            )
        answers.append(solution_wp.numpy().reshape(n_columns, n))
    assert holder.refused
    assert holder.iterate_rejected != probed
    assert len(settled) == (0 if probed else 1)
    assert np.array_equal(answers[0], answers[1])
    assert np.all(np.abs(answers[0] - expected_np) <= 1e-6 * np.abs(expected_np))


def test_a_slow_march_band_escalates_to_a_v_cycle(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``scipy.sparse.linalg.spsolve``: a march whose bands escalate stays exact.

    On CUDA a band of ``_MARCH_MULTIGRID_FROM`` rows or more is solved under the adaptive Jacobi
    probe, escalating warm to a multigrid V-cycle, and once one band of the march has escalated
    its later large bands start under the V-cycle. The gate is lowered to nothing so the graded
    saddle's heat system, whose bands Jacobi takes several hundred rounds over, runs that path
    past the budget: a band must escalate, a later one must start escalated, and every entry must
    be within ``1e-6`` of itself of the direct solve. The CPU keeps Jacobi bands (the gate is
    CUDA's), and its answer is held to the same bound (measured 5.2e-10 on CUDA). Mutation probe:
    the bands solved to ``1e-10`` instead of the march's ``1e-14`` miss by 1.2e-4.
    """
    vertices_np, faces_np = saddle_graded_arrays()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, np.ravel(faces_np), device)
    system_wp = od.heat.heat_operators(vertices_wp, faces_wp)[0]
    n = vertices_wp.size
    rhs_np = np.zeros(n)
    rhs_np[0] = 1.0
    expected_np = spla.spsolve(bsr_to_csr(system_wp).tocsc(), rhs_np)
    assert expected_np.min() < 1e-15 * expected_np.max()
    monkeypatch.setattr(od.cholesky, "CHOLESKY_MEMORY_BUDGET", 1024)
    monkeypatch.setattr(od.linalg, "_MARCH_MULTIGRID_FROM", 0)
    bands: list[tuple[bool, bool]] = []
    large = od.linalg._solve_large_band

    def spying(system: Any, rhs: Any, x: Any, escalated: bool) -> tuple[int, bool]:
        rounds, escalates = large(system, rhs, x, escalated)
        bands.append((escalated, escalates))
        return rounds, escalates

    monkeypatch.setattr(od.linalg, "_solve_large_band", spying)
    solution_wp = wp.zeros(n, dtype=wp.float64, device=device)
    od.linalg.solve_spd_settled(
        system_wp,
        wp.array(rhs_np, dtype=wp.float64, device=device),
        solution_wp,
        check_rounds=16,
        change_tolerance=1e-6,
        settle_rounds=192,
    )
    if wp.get_device(device).is_cuda:
        assert any(not before and after for before, after in bands)
        assert any(before for before, _ in bands)
    else:
        assert bands == []
    assert np.all(np.abs(solution_wp.numpy() - expected_np) <= 1e-6 * np.abs(expected_np))


def test_solve_spd_warns_only_when_it_runs_out_of_iterations(device: str) -> None:
    """
    A conjugate gradient warns when it stops on ``maxiter``, and stays quiet when it converges.

    Without the warning the returned array is the last iterate and looks exactly like a solution --
    which is how a diverging smoothing pass used to reach a caller silently.
    """
    # A 1-D Laplacian: SPD, but Jacobi-preconditioned CG needs O(n) iterations on it, so a budget
    # of two cannot converge. (A *diagonal* system would be solved exactly in one, and a singular
    # one makes the Jacobi preconditioner itself infinite, which CG bails out of instead.)
    n = 64
    laplacian_np = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    matrix = scipy_to_bsr(sp.coo_matrix(laplacian_np), device)
    rhs = wp.array(np.ones(n, dtype=np.float64), dtype=wp.float64, device=device)
    solution = wp.zeros(n, dtype=wp.float64, device=device)

    with pytest.warns(UserWarning, match="iteration cap"):
        iterations, _, _ = od.linalg.solve_spd(
            matrix, rhs, solution, tol=1e-14, maxiter=2, name="test_solve_spd"
        )
    assert int(iterations) >= 2

    # The warning is specific to non-convergence: a well-posed (diagonal) solve emits nothing.
    n = 8
    index_np = np.arange(n)
    matrix = scipy_to_bsr(
        sp.coo_matrix((np.full(n, 2.0), (index_np, index_np)), shape=(n, n)), device
    )
    rhs = wp.array(np.ones(n, dtype=np.float64), dtype=wp.float64, device=device)
    solution = wp.zeros(n, dtype=wp.float64, device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        od.linalg.solve_spd(matrix, rhs, solution, maxiter=10 * n)
    assert np.allclose(solution.numpy(), np.full(n, 0.5))


def test_solve_spd_applies_another_operators_preconditioner_through_warp(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve``: another operator's preconditioner still solves.

    A Jacobi operator built for an equal but distinct matrix is not this module's own for
    ``matrix``, so the solve goes through ``warp.optim.linear.cg`` and the batched engine is never
    reached; the answer is the same.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _spd_system(device)
    twin_wp, _, _, _ = _spd_system(device)
    rhs_1d = odt.as_dense(rhs_wp[0])
    solution_wp = wp.zeros(rhs_1d.shape[0], dtype=wp.float64, device=device)
    assert (
        od.linalg._batched_preconditioner_kind(
            matrix_wp, rhs_1d, od.linalg.jacobi_preconditioner(twin_wp)
        )
        is None
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        od.linalg.solve_spd(
            matrix_wp,
            rhs_1d,
            solution_wp,
            tol=1e-12,
            preconditioner=od.linalg.jacobi_preconditioner(twin_wp),
        )
    assert np.allclose(
        solution_wp.numpy(), np.linalg.solve(dense_np, rhs_np[0]), rtol=1e-8, atol=1e-8
    )


@pytest.mark.usefixtures("batched_engine")
def test_solve_spd_keeps_one_state_per_operator(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve``, for two right-hand sides solved against one operator.

    The second solve replays the state the first one built and recorded (``linalg._cached_solver``),
    so what has to hold is that a replayed state reads the *new* right-hand side and starts from
    the *new* initial guess -- a replay that reused the first call's would return the first answer,
    which is why the two right-hand sides differ. A system this small would take the one-block
    solve, which keeps no state, so the gate is lowered to reach the cache.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _spd_system(device, n_rhs=2)
    for column in range(2):
        solution_wp = wp.zeros(dense_np.shape[0], dtype=wp.float64, device=device)
        od.linalg.solve_spd(matrix_wp, odt.as_dense(rhs_wp[column]), solution_wp)
        assert np.allclose(
            solution_wp.numpy(), np.linalg.solve(dense_np, rhs_np[column]), rtol=1e-5, atol=1e-5
        )
    assert len(od.linalg._SOLVER_CACHE[matrix_wp]) == 1


@pytest.mark.usefixtures("batched_engine")
def test_solver_cache_keys_on_the_operator(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve``: two operators of one shape do not share a state.

    A state records pointers into its operator's arrays, so one handed a second matrix of the same
    shape would solve the first matrix's system and converge to a plausible wrong answer. The
    one-block gate is lowered so these small systems reach the cache.
    """
    first_wp, rhs_wp, first_np, rhs_np = _spd_system(device, n_rhs=1, seed=3)
    second_wp, _rhs_wp, second_np, _rhs_np = _spd_system(device, n_rhs=1, seed=4)
    for matrix_wp, dense_np in ((first_wp, first_np), (second_wp, second_np)):
        solution_wp = wp.zeros_like(rhs_wp)
        od.linalg.solve_spd_columns(matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64))
        assert np.allclose(
            solution_wp.numpy(), np.linalg.solve(dense_np, rhs_np.T).T, rtol=1e-5, atol=1e-5
        )


@pytest.mark.usefixtures("batched_engine")
def test_solver_cache_evicts_its_oldest_state(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Class A, against ``numpy.linalg.solve``: a full cache drops a state, and solves stay right.

    With room for one state per operator and one remembered pooled shape, solves under two
    tolerances evict each other's state and solves of two sizes clear the shape memory; every
    answer still matches the dense solve.
    """
    monkeypatch.setattr(od.linalg, "_SOLVER_CACHE_ENTRIES", 1)
    monkeypatch.setattr(od.linalg, "_SHAPES_SEEN_ENTRIES", 1)
    monkeypatch.setattr(od.linalg, "_SHAPES_SEEN", set())
    monkeypatch.setattr(od.linalg, "_SOLVER_POOL", {})
    matrix_wp, rhs_wp, dense_np, rhs_np = _spd_system(device, n_rhs=1, seed=3)
    expected_np = np.linalg.solve(dense_np, rhs_np.T).T
    for tol in (1e-8, 1e-9, 1e-8):
        solution_wp = wp.zeros_like(rhs_wp)
        od.linalg.solve_spd_columns(
            matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64), tol=tol
        )
        assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-6, atol=1e-6)
        assert len(od.linalg._SOLVER_CACHE[matrix_wp]) == 1
    for n in (32, 48):
        small_wp, small_rhs_wp, small_np, small_rhs_np = _spd_system(device, n=n, n_rhs=1)
        rhs_1d = odt.as_dense(small_rhs_wp[0])
        solution_1d = wp.zeros_like(rhs_1d)
        od.linalg.solve_spd(small_wp, rhs_1d, solution_1d, tol=1e-10)
        assert np.allclose(
            solution_1d.numpy(), np.linalg.solve(small_np, small_rhs_np[0]), rtol=1e-6, atol=1e-8
        )
        assert len(od.linalg._SHAPES_SEEN) == 1


@pytest.mark.usefixtures("batched_engine")
@pytest.mark.parametrize("kind", ["diag", "chebyshev"])
def test_pooled_solver_state_follows_each_operator(
    device: str, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: operators of one shape share a pooled state correctly.

    A fresh operator of a shape already solved is copied into a kept state of that shape rather
    than recorded (``linalg._cached_solver``), so the claims are that three operators alternating
    through it each get their own answer -- a state that kept the previous operator's values or
    preconditioner would converge to that operator's system -- that a value rewritten in place is
    seen on the next solve, and that no solve after the first two records a graph. The
    Jacobi-Chebyshev arm also refits the polynomial on the device. The one-block gate is lowered
    so these small systems reach the cache.
    """
    systems = [_spd_system(device, n_rhs=1, seed=seed) for seed in (31, 32, 33)]

    def solve(
        matrix_wp: odt.BsrMatrix[wp.float64], rhs_wp: wp.array[wp.float64, Any]
    ) -> np.ndarray:
        solution_wp = wp.zeros(int(rhs_wp.shape[1]), dtype=wp.float64, device=device)
        preconditioner = None
        if kind == "chebyshev":
            preconditioner = od.linalg.chebyshev_preconditioner(matrix_wp)
        od.linalg.solve_spd(
            matrix_wp, odt.as_dense(rhs_wp[0]), solution_wp, preconditioner=preconditioner
        )
        return solution_wp.numpy()

    for matrix_wp, rhs_wp, _dense_np, _rhs_np in systems[:2]:
        solve(matrix_wp, rhs_wp)
    captures = 0
    enter = wp.ScopedCapture.__enter__

    def counting_enter(self: wp.ScopedCapture) -> wp.ScopedCapture:
        nonlocal captures
        captures += 1
        return enter(self)

    monkeypatch.setattr(wp.ScopedCapture, "__enter__", counting_enter)
    for matrix_wp, rhs_wp, dense_np, rhs_np in systems + systems:
        expected_np = np.linalg.solve(dense_np, rhs_np[0])
        assert np.allclose(solve(matrix_wp, rhs_wp), expected_np, rtol=1e-6, atol=1e-6)
    matrix_wp, rhs_wp, dense_np, rhs_np = systems[2]
    matrix_wp.values.assign(2.0 * matrix_wp.values.numpy())
    expected_np = np.linalg.solve(2.0 * dense_np, rhs_np[0])
    assert np.allclose(solve(matrix_wp, rhs_wp), expected_np, rtol=1e-6, atol=1e-6)
    if wp.get_device(device).is_cuda and wp.is_conditional_graph_supported():
        assert captures == 0
    if kind == "chebyshev":
        # The refit is a rate, not a fixed point, so the answers above cannot see it: compare the
        # pooled polynomial with the one a new state would fit to the last operator.
        pooled = list(od.linalg._SOLVER_POOL.values())[-1]
        fresh = od.linalg._JacobiChebyshev(matrix_wp).steps.numpy()
        assert isinstance(pooled._cycle, od.linalg._JacobiChebyshevApply)
        assert np.array_equal(pooled._cycle.owner.steps.numpy(), fresh)


@pytest.mark.usefixtures("batched_engine")
def test_pooled_squared_laplacian_state_follows_each_system(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: a squared-Laplacian pooled state follows its callers.

    It must follow both the operator and the caller's preconditioner.
    The preconditioner is built fresh per call against each fresh system, as the region solves do,
    so a kept state is only reached through the pool, which copies the operator *and* the
    preconditioner into the state's own arrays (``_BatchedCg.refresh``). Three systems alternating
    through it must each get their own answer, no solve after the first two may record a graph, and
    -- since a stale preconditioner changes only the rate, which no answer can see -- the pooled
    copy of the polynomial must be bit-for-bit the last caller's. The one-block gate is lowered so
    these small systems reach the pool.
    """
    systems = [_spd_system(device, n_rhs=2, seed=seed) for seed in (41, 42, 43)]
    preconditioners = []

    def solve(matrix_wp: odt.BsrMatrix[wp.float64], rhs_wp: odt.Array2dFloat64) -> np.ndarray:
        weights_wp = wp.full(int(matrix_wp.nrow), 2.0, dtype=wp.float64, device=device)
        preconditioner = od.linalg.squared_laplacian_preconditioner(matrix_wp, weights_wp)
        preconditioners.append(preconditioner)
        solution_wp = odt.as_array2d(
            wp.zeros(rhs_wp.shape, dtype=rhs_wp.dtype, device=rhs_wp.device), wp.float64
        )
        od.linalg.solve_spd_columns(matrix_wp, rhs_wp, solution_wp, preconditioner=preconditioner)
        return solution_wp.numpy()

    for matrix_wp, rhs_wp, _dense_np, _rhs_np in systems[:2]:
        solve(matrix_wp, rhs_wp)
    captures = 0
    enter = wp.ScopedCapture.__enter__

    def counting_enter(self: wp.ScopedCapture) -> wp.ScopedCapture:
        nonlocal captures
        captures += 1
        return enter(self)

    monkeypatch.setattr(wp.ScopedCapture, "__enter__", counting_enter)
    for matrix_wp, rhs_wp, dense_np, rhs_np in systems + systems:
        expected_np = np.linalg.solve(dense_np, rhs_np.T).T
        assert np.allclose(solve(matrix_wp, rhs_wp), expected_np, rtol=1e-6, atol=1e-6)
    if wp.get_device(device).is_cuda and wp.is_conditional_graph_supported():
        assert captures == 0
    pooled = list(od.linalg._SOLVER_POOL.values())[-1]
    assert isinstance(pooled._cycle, od.linalg._SquaredLaplacianApply)
    owned, last = pooled._cycle.owner, preconditioners[-1]
    assert owned is not last
    assert np.array_equal(owned._steps.numpy(), last._steps.numpy())
    for mine, theirs in ((owned._factor, last._factor), (owned._factor_t, last._factor_t)):
        for field in ("offsets", "columns", "values"):
            assert np.array_equal(getattr(mine, field).numpy(), getattr(theirs, field).numpy())


@pytest.mark.usefixtures("batched_engine")
def test_solver_cache_does_not_outlive_its_operator(device: str) -> None:
    """
    Not a library comparison: a lifetime is the claim, and no reference caches a solver.

    The cache is keyed weakly and its states hold the operator's arrays rather than the operator,
    so dropping the last reference to the matrix drops its state -- device buffers, preconditioner
    and recorded graph. A state that held the matrix itself would keep its own key alive for ever.
    The one-block gate is lowered so this small system reaches the cache.
    """
    matrix_wp, rhs_wp, _dense_np, _rhs_np = _spd_system(device, n_rhs=1)
    solution_wp = wp.zeros_like(rhs_wp)
    od.linalg.solve_spd_columns(matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64))
    alive = weakref.ref(matrix_wp)
    assert alive() in od.linalg._SOLVER_CACHE
    del matrix_wp
    gc.collect()
    assert alive() is None


def test_solve_spd_block_operator_matches_numpy(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve`` of the same operator written out densely.

    A ``wp.mat22d`` operator is solved as its scalar expansion over interleaved unknowns, through
    the ``float64`` view of the ``wp.vec2d`` right-hand side; a wrong interleaving convention would
    still converge, to the solution of a permuted system.
    """
    matrix_wp, dense_np, rhs_np = _block_system(device)
    n_blocks = rhs_np.shape[0]
    rhs_wp = wp.array(np.ascontiguousarray(rhs_np), dtype=wp.vec2d, device=device)
    solution_wp = wp.zeros(n_blocks, dtype=wp.vec2d, device=device)
    od.linalg.solve_spd(
        matrix_wp, rhs_wp, solution_wp, preconditioner=od.linalg.jacobi_preconditioner(matrix_wp)
    )
    expected_np = np.linalg.solve(dense_np, rhs_np.ravel()).reshape(n_blocks, 2)
    assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-5, atol=1e-5)


def test_solve_spd_mat33_block_operator_matches_numpy(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve`` of the same operator written out densely.

    A ``wp.mat33d`` operator is neither scalar nor ``wp.mat22d``, so ``solve_spd`` hands it to
    ``warp.optim.linear.cg`` under Warp's blocked Jacobi rather than to its own engines.
    """
    n_blocks = 20
    rng = np.random.default_rng(23)
    dense_np = rng.standard_normal((3 * n_blocks, 3 * n_blocks))
    dense_np = dense_np @ dense_np.T + 3 * n_blocks * np.eye(3 * n_blocks)
    blocks_np = dense_np.reshape(n_blocks, 3, n_blocks, 3).transpose(0, 2, 1, 3)
    rows_np, cols_np = np.meshgrid(np.arange(n_blocks), np.arange(n_blocks), indexing="ij")
    matrix_wp = wps.bsr_from_triplets(
        n_blocks,
        n_blocks,
        wp.array(rows_np.ravel().astype(np.int32), dtype=wp.int32, device=device),
        wp.array(cols_np.ravel().astype(np.int32), dtype=wp.int32, device=device),
        wp.array(np.ascontiguousarray(blocks_np.reshape(-1, 3, 3)), dtype=wp.mat33d, device=device),
    )
    rhs_np = rng.standard_normal((n_blocks, 3))
    rhs_wp = wp.array(np.ascontiguousarray(rhs_np), dtype=wp.vec3d, device=device)
    solution_wp = wp.zeros(n_blocks, dtype=wp.vec3d, device=device)
    assert odt.has_blocks(matrix_wp, wp.mat33d)
    od.linalg.solve_spd(matrix_wp, rhs_wp, solution_wp, tol=1e-10)
    expected_np = np.linalg.solve(dense_np, rhs_np.ravel()).reshape(n_blocks, 3)
    assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-6, atol=1e-8)


def _block_system(
    device: str, n_blocks: int = 40, seed: int = 17
) -> tuple[odt.BsrMatrix[wp.mat22d], np.ndarray, np.ndarray]:
    """Build a dense SPD ``wp.mat22d`` operator, its scalar form and a ``(n_blocks, 2)`` rhs."""
    rng = np.random.default_rng(seed)
    dense_np = rng.standard_normal((2 * n_blocks, 2 * n_blocks))
    dense_np = dense_np @ dense_np.T + 2 * n_blocks * np.eye(2 * n_blocks)
    blocks_np = dense_np.reshape(n_blocks, 2, n_blocks, 2).transpose(0, 2, 1, 3)
    rows_np, cols_np = np.meshgrid(np.arange(n_blocks), np.arange(n_blocks), indexing="ij")
    matrix_wp = wps.bsr_from_triplets(
        n_blocks,
        n_blocks,
        wp.array(rows_np.ravel().astype(np.int32), dtype=wp.int32, device=device),
        wp.array(cols_np.ravel().astype(np.int32), dtype=wp.int32, device=device),
        wp.array(np.ascontiguousarray(blocks_np.reshape(-1, 2, 2)), dtype=wp.mat22d, device=device),
    )
    assert odt.has_blocks(matrix_wp, wp.mat22d)
    return matrix_wp, dense_np, rng.standard_normal((n_blocks, 2))


@pytest.mark.parametrize("engine", ["one_block", "batched"])
def test_solve_spd_block_operator_reads_values_rewritten_in_place(
    device: str, engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``numpy.linalg.solve`` of the rewritten operator.

    A ``wp.mat22d`` operator is solved through a scalar expansion kept per operator; rewriting the
    block values in place between two solves must reach the second, as it does for a scalar
    operator, so doubling them halves the answer. Both engines, since they share the expansion.
    """
    if engine == "batched":
        monkeypatch.setattr(od.linalg, "CG_ONE_BLOCK_MAX_ROWS", 0)
        monkeypatch.setattr(od.linalg, "CG_ONE_BLOCK_MAX_ROWS_CPU", 0)
    matrix_wp, dense_np, rhs_np = _block_system(device)
    n_blocks = rhs_np.shape[0]
    rhs_wp = wp.array(np.ascontiguousarray(rhs_np), dtype=wp.vec2d, device=device)
    expected_np = np.linalg.solve(dense_np, rhs_np.ravel()).reshape(n_blocks, 2)
    for scale in (1.0, 2.0):
        if scale != 1.0:
            matrix_wp.values.assign(matrix_wp.values.numpy() * scale)
        solution_wp = wp.zeros(n_blocks, dtype=wp.vec2d, device=device)
        od.linalg.solve_spd(matrix_wp, rhs_wp, solution_wp)
        assert np.allclose(solution_wp.numpy(), expected_np / scale, rtol=1e-5, atol=1e-5)


def test_jacobi_preconditioner_applies_the_inverse_diagonal(device: str) -> None:
    """
    Class A, against NumPy's inverse diagonal of the same dense operator.

    The operator builds Warp's inverse diagonal on its first apply rather than when it is built,
    because the solves that recognize it read the diagonal themselves; so applying it directly --
    as a caller handing it to ``warp.optim.linear`` does -- is the one path that reaches the build.
    Applied twice, so the second apply reuses the first one's diagonal.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _spd_system(device, n_rhs=1)
    operator = od.linalg.jacobi_preconditioner(matrix_wp)
    x_wp = odt.as_dense(rhs_wp[0])
    expected_np = rhs_np[0] / np.diag(dense_np)
    for _ in range(2):
        z_wp = wp.zeros_like(x_wp)
        operator.matvec(x_wp, z_wp, z_wp, 1.0, 0.0)
        assert np.allclose(z_wp.numpy(), expected_np, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("preconditioner", ["diag", "chebyshev"])
def test_unfolded_iteration_matches_numpy(
    device: str, preconditioner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``numpy.linalg.solve``, on the path a column of over 65 536 unknowns takes.

    Past ``CG_FOLD_MAX_BLOCKS`` tiles a round launches a finalize between the mat-vec and the
    update instead of every update block folding the partials itself. No fixture here is that
    large, so the threshold is lowered to reach it.
    """
    monkeypatch.setattr(od.linalg, "CG_FOLD_MAX_BLOCKS", 0)
    matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device, n_rhs=2)
    solution_wp = wp.zeros_like(rhs_wp)
    od.linalg.solve_spd_columns(
        matrix_wp,
        rhs_wp,
        odt.as_array2d(solution_wp, wp.float64),
        preconditioner=preconditioner,
        check_every=5,
    )
    assert np.allclose(
        solution_wp.numpy(), np.linalg.solve(dense_np, rhs_np.T).T, rtol=1e-5, atol=1e-5
    )


def test_solve_spd_float32_system_matches_numpy(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve``, for a ``float32`` operator solved in place.

    A ``float32`` system keeps ``float32`` vectors and reduces its dots in ``float64``
    (``reconstruction``'s former ``warp.fem`` Poisson system was the caller). The tolerance is
    ``float32``'s.
    """
    matrix64_wp, _rhs, dense_np, _rhs_np = _grid_laplacian_system(device, n_rhs=1)
    matrix_wp = wps.bsr_copy(
        matrix64_wp,
        scalar_type=wp.float32,  # pyright: ignore[reportArgumentType]  # Warp types it an instance
    )
    assert odt.has_blocks(matrix_wp, wp.float32)
    rhs_np = np.random.default_rng(31).standard_normal(dense_np.shape[0]).astype(np.float32)
    rhs_wp = wp.array(rhs_np, dtype=wp.float32, device=device)
    solution_wp = wp.zeros_like(rhs_wp)
    od.linalg.solve_spd(matrix_wp, rhs_wp, solution_wp, tol=1e-6)
    expected_np = np.linalg.solve(dense_np, rhs_np.astype(np.float64))
    assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-4, atol=1e-4)


@pytest.mark.usefixtures("batched_engine")
@pytest.mark.parametrize("tiled", [False, True], ids=["lane_per_row", "block_per_row"])
def test_heavy_row_rounds_launch_only_the_bsr_mv_overloads_registered_at_import(
    device: str, tiled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: heavy-row rounds add no ``bsr_mv`` overload.

    ``warp.sparse.bsr_mv`` launches Warp's generic kernels, so a second precision would rebuild
    the kernel's module mid-process; ``kernels/linalg.register_bsr_mv_overloads`` registers both
    precisions at import. This pins the registration to the kernel ``bsr_mv`` really launches: a
    Warp release that renames a factory argument or changes the signature leaves the registered
    overloads on a kernel nothing uses, and a new overload appears here (both arms fail with the
    registration removed). The thresholds are lowered so a small system takes the heavy-row path,
    one solve per precision, each on the batched engine.

    The ``block_per_row`` arm also pins the device split: on the CPU, which runs one lane per
    block, the tiled kernel forms ``A u`` from one lane's share, and the solve used to stop at zero
    iterations with a zero answer; there the round must stay on the lane-per-row kernel.
    """
    monkeypatch.setattr(od.linalg, "CG_FOLD_MAX_BLOCKS", 0)
    monkeypatch.setattr(od.linalg, "CG_HEAVY_ROW_ENTRIES", 0)
    expect_tiled = tiled and wp.get_device(device).is_cuda
    if tiled:
        monkeypatch.setattr(od.linalg, "_HEAVY_ROW_TILED_ENTRIES", 0)
    if expect_tiled:
        kernel = cast("wp.Kernel", make_bsr_mv_tiled_kernel(od.linalg._HEAVY_ROW_TILE))
    else:
        kernel = cast("wp.Kernel", make_bsr_mv_kernel(block_cols=1))
    registered = set(kernel.overloads)
    tiles: dict[type, list[int]] = {wp.float32: [], wp.float64: []}
    bsr_mv = odt.bsr_mv

    def counting_bsr_mv(*args: Any, **kwargs: Any) -> Any:
        tiles[args[0].scalar_type].append(int(kwargs["tile_size"]))
        return bsr_mv(*args, **kwargs)

    monkeypatch.setattr(odt, "bsr_mv", counting_bsr_mv)
    matrix64_wp, _rhs, dense_np, _rhs_np = _grid_laplacian_system(device, n_rhs=1)
    matrix32_wp = wps.bsr_copy(
        matrix64_wp,
        scalar_type=wp.float32,  # pyright: ignore[reportArgumentType]  # Warp types it an instance
    )
    assert odt.has_blocks(matrix32_wp, wp.float32)
    systems: list[tuple[odt.SparseMatrix, type]] = [
        (matrix64_wp, wp.float64),
        (matrix32_wp, wp.float32),
    ]
    rhs_np = np.random.default_rng(32).standard_normal(dense_np.shape[0])
    expected_np = np.linalg.solve(dense_np, rhs_np)
    for matrix_wp, dtype in systems:
        rhs_wp = wp.array(rhs_np, dtype=dtype, device=device)
        solution_wp = wp.zeros_like(rhs_wp)
        od.linalg.solve_spd(matrix_wp, rhs_wp, solution_wp, tol=1e-6)
        assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-4, atol=1e-4)
    for dtype_tiles in tiles.values():
        assert dtype_tiles
        assert all((tile > 0) == expect_tiled for tile in dtype_tiles)
    assert len(registered) >= 2
    assert set(kernel.overloads) == registered


@pytest.mark.usefixtures("batched_engine")
@pytest.mark.parametrize("check_every", [0, 10])
def test_the_adaptive_probe_stops_early_only_where_it_is_far_off(
    device: str, monkeypatch: pytest.MonkeyPatch, check_every: int
) -> None:
    """
    Ordito against ordito: a probe that passes its looks is the uninterrupted Jacobi solve.

    The grid Laplacian at a shift of 0.2 takes more than ``CG_PROBE_LOOK_FROM`` Jacobi rounds and
    fewer than ``CG_ESCALATION_ROUNDS``, so the looks find it on its way: the rounds and
    every bit of the answer are ``"diag"``'s (which other tests hold to numpy), on the device-side
    loop and the host's, for a state that is kept and one solving into its caller's buffer, first
    call and second. At 1e-5 it is far off, and stops with the round after the first look's.
    A probe first looked at two thirds of the way finishes though it takes more rounds than the
    limit: what is left of it is under half of that.
    """
    matrix_wp, rhs_wp, _, _ = _grid_laplacian_system(device, shift=0.2)
    straight_wp = odt.as_array2d(wp.zeros_like(rhs_wp), wp.float64)
    keywords: dict[str, Any] = {"tol": 1e-10, "maxiter": 5000, "check_every": check_every}

    def rounds(result: tuple[Any, Any, Any]) -> int:
        counted = result[0]
        return int(counted.numpy()[0]) if isinstance(counted, wp.array) else int(counted)

    expected = rounds(
        od.linalg.solve_spd_columns(
            matrix_wp, rhs_wp, straight_wp, preconditioner="diag", **keywords
        )
    )
    first = od.linalg.CG_PROBE_LOOK_FROM
    assert first + 35 < expected < od.linalg.CG_ESCALATION_ROUNDS[0]
    late = 2 * expected // 3
    for cached, look_from, worth in (
        (True, first, None),
        (False, first, None),
        (False, late, expected - 10),
    ):
        monkeypatch.setattr(od.linalg, "CG_PROBE_LOOK_FROM", look_from)
        monkeypatch.setattr(od.linalg, "_FACTOR_LOOK_FROM_CPU", look_from)
        solution_wp = odt.as_array2d(wp.zeros_like(rhs_wp), wp.float64)
        solver = od.linalg._AdaptiveCg(
            matrix_wp,
            rhs_wp,
            solution_wp,
            tol=1e-10,
            maxiter=5000,
            check_every=od.linalg._supported_check_every(check_every),
            cached=cached,
            replacement_rounds=worth,
        )
        for _ in range(2):
            solution_wp.zero_()
            assert rounds(solver()) == expected
            assert not solver.escalated
            assert np.array_equal(solution_wp.numpy(), straight_wp.numpy())
    monkeypatch.setattr(od.linalg, "CG_PROBE_LOOK_FROM", first)
    monkeypatch.setattr(od.linalg, "_FACTOR_LOOK_FROM_CPU", first)
    far_wp, _, _, _ = _grid_laplacian_system(device, shift=1e-5)
    solver = od.linalg._AdaptiveCg(
        far_wp,
        rhs_wp,
        odt.as_array2d(wp.zeros_like(rhs_wp), wp.float64),
        tol=1e-10,
        maxiter=5000,
        check_every=od.linalg._supported_check_every(check_every),
        cached=False,
        replacement_rounds=100,
    )
    assert rounds(solver()) == first + 1


@pytest.mark.parametrize("positioned", [True, False])
def test_a_verified_solve_factors_what_its_probe_does_not_finish(
    device: str, monkeypatch: pytest.MonkeyPatch, positioned: bool
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: where a verified adaptive solve factors, not escalates.

    A barely shifted grid is far from done at the probe's look. With the rows' positions, and on
    the CPU without them, the solve is factored there with no escalation run; on CUDA without them
    it escalates first. One shifted enough to finish inside the probe is never factored. The
    answers are the reference's each way.
    """
    escalations: list[bool] = []
    called = od.linalg._AdaptiveCg.__call__

    def spying(self: Any, verify: Any = None) -> Any:
        result = called(self, verify)
        escalations.append(self.escalated)
        return result

    monkeypatch.setattr(od.linalg._AdaptiveCg, "__call__", spying)
    k = 40
    grid_np = np.stack(np.meshgrid(np.arange(k), np.arange(k), [0], indexing="ij"), -1)
    points_wp = wp.array(grid_np.reshape(-1, 3), dtype=wp.vec3, device=device)
    for shift, long in ((1e-5, True), (1.0, False)):
        matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device, k=k, shift=shift)
        held = od.linalg.OperatorFactorization(
            matrix_wp, coordinates=points_wp if positioned else None
        )
        solution_wp = odt.as_array2d(wp.zeros_like(rhs_wp), wp.float64)
        escalations.clear()
        od.linalg.solve_spd_columns(
            matrix_wp, rhs_wp, solution_wp, preconditioner="adaptive", factorization=held
        )
        factors = long and (positioned or wp.get_device(device).is_cpu)
        assert escalations == [long and not factors]
        assert (held.factorization is not None) == factors
        assert np.allclose(
            solution_wp.numpy(), np.linalg.solve(dense_np, rhs_np.T).T, rtol=1e-7, atol=1e-7
        )


@pytest.mark.parametrize("check_every", [0, 10])
def test_a_verified_solve_polishes_once_before_it_factors(
    device: str, monkeypatch: pytest.MonkeyPatch, check_every: int
) -> None:
    """
    Class A, against a known solution: a converged iterate with badly solved small entries goes on.

    The solution is of order one but for a patch at 1e-6, so rounds that converge in norm leave the
    patch wrong by more than the componentwise test allows. The first such solve of an operator
    settles it with a second run and builds no factor; the next one is factored. A point source's
    solution decays past what any run settles, so its first solve runs twice and is factored.
    """
    runs: list[Any] = []
    called = od.linalg._AdaptiveCg.__call__

    def spying(self: Any, verify: Any = None) -> Any:
        result = called(self, verify)
        runs.append(result[0])
        return result

    monkeypatch.setattr(od.linalg._AdaptiveCg, "__call__", spying)
    k = 24
    matrix_wp, _, dense_np, _ = _grid_laplacian_system(device, k=k, shift=1.0)
    patch_np = np.random.default_rng(0).uniform(0.5, 1.0, (k, k))
    patch_np[8:14, 8:14] *= 1e-6
    source_np = np.zeros(k * k)
    source_np[0] = 1.0
    for rhs_np, expected_np, solves in (
        (dense_np @ patch_np.ravel(), patch_np.ravel(), [(False, 2), (True, 1)]),
        (source_np, np.linalg.solve(dense_np, source_np), [(True, 2)]),
    ):
        rhs_wp = odt.as_array2d(wp.array(rhs_np[None], dtype=wp.float64, device=device), wp.float64)
        held = od.linalg.OperatorFactorization(matrix_wp)
        for factored, n_runs in solves:
            solution_wp = odt.as_array2d(
                wp.zeros((1, k * k), dtype=wp.float64, device=device), wp.float64
            )
            runs.clear()
            rounds, _, _ = od.linalg.solve_spd_columns(
                matrix_wp, rhs_wp, solution_wp, preconditioner="adaptive", factorization=held,
                check_every=check_every,
            )  # fmt: skip
            assert (held.factorization is not None) == factored
            assert len(runs) == n_runs
            if check_every > 0:
                assert rounds == (0 if factored else sum(runs))
            assert np.allclose(solution_wp.numpy()[0], expected_np, rtol=1e-6, atol=1e-20)


@pytest.mark.parametrize("shift", [1.0, 1e-4])
def test_adaptive_preconditioner_escalates_only_past_its_probe(device: str, shift: float) -> None:
    """
    Class A, against ``numpy.linalg.solve``, on both branches of ``preconditioner="adaptive"``.

    A heavily shifted grid Laplacian converges inside the Jacobi probe and must never build the
    polynomial; a barely shifted one does not, and must escalate and still reach the answer. The
    iteration counts are the operators' own (tens against thousands of Jacobi rounds), so the
    parametrization reaches each branch by construction; the asserts on ``_escalation`` say so.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device, k=64, n_rhs=2, shift=shift)
    solution_wp = wp.zeros_like(rhs_wp)
    solver = od.linalg.spd_column_solver(
        matrix_wp,
        rhs_wp,
        odt.as_array2d(solution_wp, wp.float64),
        preconditioner="adaptive",
        factorize=False,
    )
    solver()
    assert isinstance(solver, od.linalg._AdaptiveCg)
    assert (solver._escalation is not None) == (shift < 1e-2)
    assert np.allclose(
        solution_wp.numpy(), np.linalg.solve(dense_np, rhs_np.T).T, rtol=1e-5, atol=1e-5
    )


# --- replicated_operator ------------------------------------------------------------------


@pytest.mark.parity(
    "multigrid_preconditioner",
    "numpy",
    benchmarked=False,
    reason="nothing installed here binds smoothed-aggregation multigrid -- pyamg is not a "
    "dependency -- so there is no reference *preconditioner* to time. What a preconditioner "
    "cannot do is change the converged answer, and a dense numpy.linalg.solve of the same "
    "operator is the oracle for that; timing it would be the O(n^3)-against-iterative "
    "mismatch the sibling claims record.",
)
@pytest.mark.parametrize("large", [False, True])
def test_adaptive_escalates_to_a_v_cycle_on_a_large_system(
    device: str, monkeypatch: pytest.MonkeyPatch, large: bool
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: ``"adaptive"``'s escalation picks its preconditioner.

    A probe that does not converge escalates to the Chebyshev polynomial below
    ``CG_ADAPTIVE_MULTIGRID_FROM`` rows and to a multigrid V-cycle from it. The probe is cut to six
    rounds so a small grid Laplacian escalates, the gate is put on either side of it, and the
    hierarchy builds are counted: one when large, none otherwise; the answer is the reference's
    either way.
    """
    built: list[int] = []
    hierarchy = od.linalg._multigrid_hierarchy

    def recording(*args: Any, **kwargs: Any) -> Any:
        built.append(1)
        return hierarchy(*args, **kwargs)

    monkeypatch.setattr(od.linalg, "_multigrid_hierarchy", recording)
    monkeypatch.setattr(od.linalg, "CG_ESCALATION_ROUNDS", (3, 1, 3))
    monkeypatch.setattr(od.linalg, "CG_ADAPTIVE_MULTIGRID_FROM", 0 if large else 1 << 40)
    monkeypatch.setattr(od.linalg, "_SOLVER_POOL", {})
    matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device)
    reference_np = np.linalg.solve(dense_np, rhs_np.T).T
    solution_wp = wp.zeros_like(rhs_wp)
    od.linalg.solve_spd_columns(
        matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64), preconditioner="adaptive"
    )
    assert len(built) == (1 if large else 0)
    assert np.allclose(solution_wp.numpy(), reference_np, rtol=1e-5, atol=1e-5)


def test_adaptive_escalates_to_the_polynomial_without_a_hierarchy(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: an escalation with no usable hierarchy takes Chebyshev.

    When ``_multigrid_hierarchy`` returns ``None`` (a free set its products refuse) a multigrid
    state runs Jacobi, which ``"adaptive"``'s probe has just failed with, so the escalation takes
    the polynomial instead: the large system of lucy with half its unknowns pinned ran into the
    factorization fallback without it (2.6 s at the polynomial, 6.6 s through Jacobi and the
    factorization). The hierarchy is refused by patching, the probe cut to six rounds and the
    gate put at zero; the polynomial's setup must run once and the answer reach the reference.
    """
    built: list[int] = []
    chebyshev = od.linalg._JacobiChebyshev

    class _Recording(chebyshev):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            built.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(od.linalg, "_JacobiChebyshev", _Recording)
    monkeypatch.setattr(od.linalg, "_multigrid_hierarchy", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(od.linalg, "CG_ESCALATION_ROUNDS", (3, 1, 3))
    monkeypatch.setattr(od.linalg, "CG_ADAPTIVE_MULTIGRID_FROM", 0)
    monkeypatch.setattr(od.linalg, "_SOLVER_POOL", {})
    matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device)
    solution_wp = wp.zeros_like(rhs_wp)
    od.linalg.solve_spd_columns(
        matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64), preconditioner="adaptive"
    )
    assert len(built) == 1
    reference_np = np.linalg.solve(dense_np, rhs_np.T).T
    assert np.allclose(solution_wp.numpy(), reference_np, rtol=1e-5, atol=1e-5)


def test_multigrid_preconditioner_solves_the_same_system(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve``: the V-cycle changes the path, not the answer.

    A preconditioner cannot change a converged solution, only how many iterations reach it -- so the
    thing to check is that the multigrid path really does converge to the reference rather than
    stalling somewhere plausible. The Jacobi arm is the one carrying an external oracle (every other
    solver test in this file), and this pins the new path to the same reference.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device)
    reference_np = np.linalg.solve(dense_np, rhs_np.T).T
    for mode in ("diag", "multigrid"):
        solution_wp = wp.zeros_like(rhs_wp)
        od.linalg.solve_spd_columns(
            matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64), preconditioner=mode
        )
        assert np.allclose(solution_wp.numpy(), reference_np, rtol=1e-5, atol=1e-5), mode


def test_multigrid_solves_a_negative_definite_laplacian(device: str) -> None:
    """
    Class A: a V-cycle over a negative-definite operator converges, to SciPy's direct answer.

    ``cotmatrix`` is negative semi-definite, and ``min_quad_with_fixed`` hands its interior block
    to the solver as it is. The hierarchy's l1 smoother scales each row by its absolute sum; that
    sum must carry the diagonal's sign, or the smoother steps away from the solution and conjugate
    gradient never converges -- which ``min_quad_with_fixed`` hides behind its factorization
    fallback, so the iteration count is asserted here, not only the answer. A jittered grid has
    obtuse triangles, so its weights are not all positive: the operator is not an M-matrix, where
    the l1 scaling is what keeps the cycle convergent at all.
    """
    vertices_wp, faces_wp = od.creation.grid(count=(48, 48))
    vertices_np = vertices_wp.numpy().reshape(-1, 3).astype(np.float32)
    spacing = 1.0 / 47
    interior_np = np.asarray((np.abs(vertices_np[:, :2]) < 0.5 - 1e-6).all(axis=1), dtype=bool)
    jitter_np = np.random.default_rng(3).uniform(-0.3, 0.3, (int(interior_np.sum()), 2))
    vertices_np[interior_np, :2] += (spacing * jitter_np).astype(np.float32)
    laplacian_wp = od.laplacian.cotmatrix(
        wp.array(vertices_np, dtype=wp.vec3, device=device),
        wp.array(faces_wp.numpy(), dtype=wp.int32, device=device),
        dtype=wp.float64,
    )
    fixed_wp = wp.array(~interior_np, dtype=wp.bool, device=device)
    free_map, n_free = od.linalg.free_partition(fixed_wp)
    values_wp = odt.as_array2d(
        wp.array(np.ascontiguousarray(vertices_np[:, :2].T), dtype=wp.float64, device=device),
        wp.float64,
    )
    system_wp, rhs_wp = od.linalg.assemble_interior_system(
        laplacian_wp, fixed_wp, free_map, values_wp, n_free
    )
    system_np = bsr_to_csr(system_wp)
    assert system_np.diagonal().max() < 0.0  # the operator is negative definite
    assert (system_np - sp.diags(system_np.diagonal())).max() > 0.0  # not an M-matrix
    solution_wp = odt.as_array2d(
        wp.zeros(rhs_wp.shape, dtype=wp.float64, device=device), wp.float64
    )
    iterations, _residual, _tolerance = od.linalg.solve_spd_columns(
        system_wp, rhs_wp, solution_wp, preconditioner="multigrid", check_every=1, maxiter=500
    )
    reference_np = np.stack([spla.spsolve(system_np.tocsc(), row) for row in rhs_wp.numpy()])
    assert int(iterations) < 40  # measured 18; the l1 diagonal without its sign took 131
    assert np.allclose(solution_wp.numpy(), reference_np, rtol=1e-5, atol=1e-5)
    assert np.ptp(reference_np) > 1e-2  # non-vacuity


def test_multigrid_preconditioner_is_symmetric(device: str) -> None:
    """
    Not a library comparison: no reference here builds a multigrid preconditioner.

    The invariant is the one conjugate gradient actually depends on. ``cg`` is only a valid
    iteration when its preconditioner is symmetric positive definite, and a V-cycle is symmetric
    only if its pre- and post-smoothing are balanced -- drop the post-smoothing to save a mat-vec
    and the solver silently stops being conjugate gradient. So ``<M r1, r2> == <r1, M r2>``, which
    this checks, is what licenses the whole approach; the positive part shows up as convergence in
    the test above. This excludes an unbalanced cycle and a restrictor that is not the
    prolongator's transpose; it does not exclude a hierarchy that is merely a bad one.
    """
    matrix_wp, _rhs, dense_np, _rhs_np = _grid_laplacian_system(device)
    n = dense_np.shape[0]
    operator = od.linalg.multigrid_preconditioner(matrix_wp)
    rng = np.random.default_rng(3)
    left_np, right_np = rng.standard_normal((2, n))
    left = wp.array(np.ascontiguousarray(left_np), dtype=wp.float64, device=device)
    right = wp.array(np.ascontiguousarray(right_np), dtype=wp.float64, device=device)
    applied_left = wp.zeros(n, dtype=wp.float64, device=device)
    applied_right = wp.zeros(n, dtype=wp.float64, device=device)
    operator.matvec(left, applied_left, applied_left, 1.0, 0.0)
    operator.matvec(right, applied_right, applied_right, 1.0, 0.0)
    cross_a = float(applied_left.numpy() @ right_np)
    cross_b = float(left_np @ applied_right.numpy())
    assert np.isclose(cross_a, cross_b, rtol=1e-9, atol=1e-12), (cross_a, cross_b)
    # Non-vacuity: an operator that returned zero, or the identity, would pass the line above.
    assert abs(cross_a) > 1e-6
    assert not np.allclose(applied_left.numpy(), left_np)


@pytest.mark.parametrize("singular", [False, True], ids=["definite", "semi-definite"])
def test_multigrid_coarse_inverse_matches_the_pseudo_inverse(singular: bool) -> None:
    """
    The coarse factorization is ``pinv(hermitian=True)``'s answer on both branches.

    Not a library comparison: NumPy's pseudo-inverse is the oracle for the faster path. A path
    graph's Laplacian is singular (constants), which an LU inverse cannot see -- it returns
    garbage or raises -- so this arm must take the pseudo-inverse fallback; shifted it is definite
    and takes the plain inverse. Both must be symmetric (the V-cycle is a CG preconditioner).
    """
    n = 60
    laplacian_np = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    laplacian_np[0, 0] = laplacian_np[-1, -1] = 1.0
    block_np = -laplacian_np if singular else -(laplacian_np + 0.1 * np.eye(n))
    inverse_np = od.linalg._symmetric_inverse(block_np)
    expected_np = np.linalg.pinv(block_np, rcond=1e-12, hermitian=True)
    assert np.array_equal(inverse_np, inverse_np.T)
    assert np.allclose(inverse_np, expected_np, rtol=1e-9, atol=1e-9)
    assert np.abs(expected_np).max() < 1e3  # the pseudo-inverse, not a huge near-singular inverse


@pytest.mark.parametrize("k", [24, 40])
def test_multigrid_galerkin_fallback_builds_the_same_hierarchy(
    device: str, monkeypatch: pytest.MonkeyPatch, k: int
) -> None:
    """
    Ordito against ordito: the triplet products and their ``bsr_mm`` fallback agree.

    The fallback runs only on a level whose coarsening stalled, which no default-threshold system
    in this suite reaches, so it is forced by a zero budget. The triplet path carries the oracle
    (the convergence tests above). Equal shapes and coarse operators to rounding, level by level,
    exclude a fallback that drops the pruning (the coarse levels would gain explicit zeros and
    the shapes would still match, so the patterns are compared too) or multiplies the wrong
    pair.
    """
    matrix_wp, _rhs, _dense_np, _rhs_np = _grid_laplacian_system(device, k=k)
    triplet = od.linalg._multigrid_hierarchy(matrix_wp, 0)
    monkeypatch.setattr(od.linalg, "_MULTIGRID_ROW_ENTRIES", 0)  # no row products
    monkeypatch.setattr(od.linalg, "_MULTIGRID_TRIPLET_FACTOR", 0)
    fallback = od.linalg._multigrid_hierarchy(matrix_wp, 0)
    assert triplet is not None
    assert fallback is not None
    assert len(triplet[0]) == len(fallback[0]) >= 2
    for level_triplet, level_fallback in zip(triplet[0][1:], fallback[0][1:], strict=True):
        # The deterministic setting (on in every test) keeps the coarsest level's keyed CSR.
        assert level_triplet.operator is not None
        assert level_fallback.operator is not None
        dense_triplet = bsr_to_dense(level_triplet.operator, level_triplet.n)
        dense_fallback = bsr_to_dense(level_fallback.operator, level_fallback.n)
        assert dense_triplet.shape == dense_fallback.shape
        assert np.allclose(dense_triplet, dense_fallback, rtol=1e-12, atol=1e-12)
        assert level_triplet.operator.nnz_sync() == level_fallback.operator.nnz_sync()


@pytest.mark.parametrize("fits", [True, False], ids=["dense", "keyed"])
def test_multigrid_coarsest_dense_assembly_is_the_keyed_one(
    device: str, monkeypatch: pytest.MonkeyPatch, fits: bool
) -> None:
    """
    Ordito against ordito: the coarsest level assembled densely gives the keyed level's inverse.

    With the deterministic setting off, a coarsest level whose key product fits its budget is
    summed by atomics straight into a dense matrix (``kernels/algorithms/multigrid
    .galerkin_dense``) instead of a keyed CSR; the keyed path, which the setting keeps on, carries
    the oracle (the convergence tests above). The two inverses agree to rounding. Both branches of
    the gate: a zero budget sends the product to ``bsr_mm`` and the level back to the keyed CSR,
    so the coarsest level then keeps its operator.
    """
    matrix_wp, _rhs, _dense_np, _rhs_np = _grid_laplacian_system(device, k=24)
    keyed = od.linalg._multigrid_hierarchy(matrix_wp, 0)
    if not fits:
        monkeypatch.setattr(od.linalg, "_MULTIGRID_TRIPLET_FACTOR", 0)
    with od.config.deterministic(False):
        dense = od.linalg._multigrid_hierarchy(matrix_wp, 0)
    assert keyed is not None
    assert dense is not None
    assert len(keyed[0]) == len(dense[0]) >= 2
    assert keyed[0][-1].operator is not None
    assert (dense[0][-1].operator is None) == fits
    assert dense[0][-1].n == keyed[0][-1].n
    inverse_keyed = keyed[1].inverse.numpy()
    inverse_dense = dense[1].inverse.numpy()
    assert np.ptp(inverse_keyed) > 0.0
    assert np.allclose(
        inverse_dense, inverse_keyed, rtol=0.0, atol=1e-9 * np.abs(inverse_keyed).max()
    )


def _random_csr(rng: np.random.Generator, shape: tuple[int, int], widths_np: Any) -> sp.csr_matrix:
    """Return a matrix of small integer entries whose row ``i`` stores ``widths_np[i]`` of them."""
    columns_np = [np.sort(rng.choice(shape[1], int(w), replace=False)) for w in widths_np]
    offsets_np = np.concatenate([[0], np.cumsum(widths_np)])
    values_np = rng.integers(-3, 4, int(offsets_np[-1])).astype(np.float64)
    return sp.csr_matrix((values_np, np.concatenate(columns_np), offsets_np), shape=shape)


@pytest.mark.parametrize("slots", [16, 32])
@pytest.mark.parametrize("widest", [4, 60, 300])
def test_sparse_product_rows_match_scipy(
    device: str, monkeypatch: pytest.MonkeyPatch, slots: int, widest: int
) -> None:
    """
    Class A, against ``scipy.sparse``: ``A B`` summed a row a thread, pruned of its exact zeros.

    Small integer entries make every sum exact, so many cancel, and the pattern itself is
    compared: a pruning that tests a contribution rather than its row's sum fails it. The widest
    rows reach past ``slots`` columns, so the listed rows' pass runs too (with its cost gate held
    open), empty rows included. The entry guess is far too low, which must cost a second pass
    and no entry.
    """
    monkeypatch.setattr(od._common, "_wide_rows_pay", lambda *_: True)
    rng = np.random.default_rng(7)
    a_np = _random_csr(rng, (500, 400), rng.integers(0, 9, 500))
    widths_np = rng.integers(0, 5, 400)
    widths_np[::40] = widest
    b_np = _random_csr(rng, (400, 700), widths_np)
    expected = sp.csr_matrix(a_np @ b_np)
    expected.eliminate_zeros()
    expected.sort_indices()
    row_widths_np = np.diff(expected.indptr)
    assert (row_widths_np.max() > slots) == (widest > 4 or slots == 16)
    product = od.linalg._sparse_product(
        scipy_to_bsr(a_np, device), scipy_to_bsr(b_np, device), slots, 8, 1 << 30
    )
    if row_widths_np.max() > 512:
        assert product is None
        return
    assert product is not None
    assert product.nnz == expected.nnz
    assert np.array_equal(product.offsets.numpy(), expected.indptr)
    assert np.array_equal(product.columns.numpy(), expected.indices)
    assert np.array_equal(product.values.numpy(), expected.data)


def test_sparse_product_leaves_rows_to_the_keys(device: str) -> None:
    """
    Not a library comparison: which products ``summed_rows`` hands back is ordito's own choice.

    One row of 600 distinct columns is wider than a warp's row, and one of 40 is listed but over a
    budget of no contributions: both must come back ``None`` rather than short of entries.
    """
    identity = scipy_to_bsr(sp.csr_matrix(sp.identity(3, format="csr")), device)
    rng = np.random.default_rng(3)
    for width, budget in ((600, 1 << 30), (40, 0)):
        wide_np = _random_csr(rng, (3, 700), np.array([2, width, 0]))
        wide_np.data[:] = 1.0
        assert (
            od.linalg._sparse_product(identity, scipy_to_bsr(wide_np, device), 16, 700, budget)
            is None
        )


@pytest.mark.parametrize("mesh_name", ["saddle_graded", "sphere_irregular", "hub"])
def test_multigrid_row_products_are_the_keyed_ones(
    request: pytest.FixtureRequest, device: str, monkeypatch: pytest.MonkeyPatch, mesh_name: str
) -> None:
    """
    Ordito against ordito: a hierarchy of row products holds the keyed assembly's to the last bit.

    The keyed path carries the oracle (the convergence tests). Both sum an entry's contributions
    in one order, so offsets, columns and values are compared exactly, over needles, a scrambled
    mesh and a hub whose rows go back to the keys.
    """
    if mesh_name == "hub":
        # A cone's apex meets every one of its rim's 1 500 vertices.
        rim_np = np.arange(1500)
        angles_np = 2 * np.pi * rim_np / rim_np.size
        vertices_np = np.stack([np.cos(angles_np), np.sin(angles_np), 0 * angles_np], axis=1)
        vertices_wp, faces_wp = numpy_to_warp(
            np.concatenate([vertices_np, [[0.0, 0.0, 0.3]]]),
            np.stack([rim_np, np.roll(rim_np, -1), np.full(rim_np.size, rim_np.size)], axis=1),
            device,
        )
    else:
        _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
        vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    matrix = od.heat.heat_operators(vertices_wp, faces_wp)[2]
    monkeypatch.setattr(od.linalg, "_MULTIGRID_ROW_PRODUCT_ROWS", 0)
    monkeypatch.setattr(od._common, "_wide_rows_pay", lambda *_: True)
    formed: list[bool] = []
    row_products = od.linalg.summed_rows

    def recording(*args: Any) -> Any:
        product = row_products(*args)
        formed.append(product is not None)
        return product

    monkeypatch.setattr(od.linalg, "summed_rows", recording)
    rows = od.linalg._multigrid_hierarchy(matrix, 0)
    assert any(formed)
    monkeypatch.setattr(od.linalg, "summed_rows", lambda *_: None)
    keyed = od.linalg._multigrid_hierarchy(matrix, 0)
    assert rows is not None
    assert keyed is not None
    assert len(rows[0]) == len(keyed[0]) >= 2
    for level_rows, level_keyed in zip(rows[0], keyed[0], strict=True):
        for name in ("operator", "prolongator", "restrictor"):
            of_rows, of_keys = getattr(level_rows, name), getattr(level_keyed, name)
            assert (of_rows is None) == (of_keys is None)
            if of_rows is None:
                continue
            nnz = of_keys.nnz_sync()
            assert of_rows.nnz_sync() == nnz
            assert np.array_equal(of_rows.offsets.numpy(), of_keys.offsets.numpy())
            assert np.array_equal(of_rows.columns.numpy()[:nnz], of_keys.columns.numpy()[:nnz])
            assert np.array_equal(of_rows.values.numpy()[:nnz], of_keys.values.numpy()[:nnz])


def test_multigrid_aggregation_counts_the_aggregates_it_labels(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: the aggregate count read with the round counters numbers the labels.

    No reference aggregates this way. The count is the roots plus the nodes the round cap left
    undecided (each its own aggregate), so the capped arm, which leaves some undecided, fails a
    count of the roots alone; every label must index ``sizes`` and every aggregate be non-empty.
    """
    matrix_wp, _rhs, _dense_np, _rhs_np = _grid_laplacian_system(device, k=24)
    counts = {}
    for cap in (1, od.linalg._MULTIGRID_MIS_ROUNDS):
        monkeypatch.setattr(od.linalg, "_MULTIGRID_MIS_ROUNDS", cap)
        aggregation = od.linalg._multigrid_aggregate(matrix_wp, 0)
        n_aggregates = aggregation.n_aggregates
        label_np, sizes_np = aggregation.label.numpy(), aggregation.sizes.numpy()
        assert sizes_np.shape == (n_aggregates,)
        assert np.array_equal(np.unique(label_np), np.arange(n_aggregates))
        assert np.array_equal(np.bincount(label_np, minlength=n_aggregates), sizes_np)
        counts[cap] = n_aggregates
    assert counts[1] > counts[od.linalg._MULTIGRID_MIS_ROUNDS] > 1


def test_multigrid_aggregation_leaves_isolated_rows_out(device: str) -> None:
    """
    Not a library comparison: a row with no off-diagonal entry joins no aggregate.

    No reference aggregates this way. A grid Laplacian with a few rows decoupled (their
    off-diagonals zeroed on both sides, the diagonal kept) stands in for the free rows a heavily
    pinned system isolates: as aggregates of their own they would stay isolated on every coarser
    level and stall the coarsening. Each must be labelled ``MG_UNAGGREGATED``, uncounted in
    ``sizes``, and get a zero row in the tentative prolongator, while every other row keeps an
    aggregate.
    """
    _matrix_wp, _rhs, dense_np, _rhs_np = _grid_laplacian_system(device, k=24)
    isolated_np = np.array([0, 37, 300, 575])
    dense_np = dense_np.copy()
    diagonal_np = dense_np.diagonal().copy()
    dense_np[isolated_np, :] = 0.0
    dense_np[:, isolated_np] = 0.0
    dense_np[isolated_np, isolated_np] = diagonal_np[isolated_np]
    matrix_wp = scipy_to_bsr(sp.csr_matrix(dense_np), device)
    n = dense_np.shape[0]
    aggregation = od.linalg._multigrid_aggregate(matrix_wp, 0)
    label_np = aggregation.label.numpy()
    assert np.array_equal(np.flatnonzero(label_np < 0), isolated_np)
    assert int(aggregation.sizes.numpy().sum()) == n - isolated_np.size
    zero = wp.zeros(n, dtype=wp.float64, device=device)
    tentative_np = bsr_to_csr(
        od.linalg._multigrid_prolongator(
            matrix_wp, aggregation.label, aggregation.sizes, aggregation.n_aggregates, zero, None
        )
    ).toarray()
    assert np.abs(tentative_np[isolated_np]).max() == 0.0
    others_np = np.setdiff1d(np.arange(n), isolated_np)
    assert (np.abs(tentative_np[others_np]).max(axis=1) > 0.0).all()


def test_multigrid_hierarchy_ends_where_a_product_is_refused(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: a product too large for ``bsr_mm`` ends the hierarchy.

    Past its key budget a Galerkin product falls back to ``bsr_mm`` only when even a dense output
    would fit (``_MULTIGRID_DENSE_OUTPUT_CAP``); otherwise the level becomes the coarsest, and a
    coarsest level too large to densify (``_MULTIGRID_MAX_DENSIFIED``) leaves no hierarchy, which
    the solve meets with Jacobi. On lucy with half its unknowns pinned at random the fallback
    faulted instead. Both bounds are lowered so a grid's first product is refused: ``bsr_mm`` must
    not run, the hierarchy must be ``None``, and a ``"multigrid"`` solve must still reach the
    reference.
    """
    monkeypatch.setattr(od.linalg, "_MULTIGRID_ROW_ENTRIES", 0)  # no row products
    monkeypatch.setattr(od.linalg, "_MULTIGRID_TRIPLET_FACTOR", 0)
    monkeypatch.setattr(od.linalg, "_MULTIGRID_DENSE_OUTPUT_CAP", 0)
    monkeypatch.setattr(od.linalg, "_MULTIGRID_MAX_DENSIFIED", 16)
    multiplied: list[int] = []
    bsr_mm = odt.bsr_mm

    def recording(*args: Any, **kwargs: Any) -> Any:
        multiplied.append(1)
        return bsr_mm(*args, **kwargs)

    monkeypatch.setattr(odt, "bsr_mm", recording)
    matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device)
    assert od.linalg._multigrid_hierarchy(matrix_wp, 0) is None
    solution_wp = wp.zeros_like(rhs_wp)
    od.linalg.solve_spd_columns(
        matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64), preconditioner="multigrid"
    )
    assert not multiplied
    reference_np = np.linalg.solve(dense_np, rhs_np.T).T
    assert np.allclose(solution_wp.numpy(), reference_np, rtol=1e-5, atol=1e-5)


def test_multigrid_tentative_prolongator_interpolates_the_carried_near_nullspace(
    device: str,
) -> None:
    """
    Not a library comparison: every level's tentative prolongator interpolates the fine constant.

    No reference here builds smoothed aggregation. The fine constant reaches a coarse level as
    ``sqrt(weight)``, each node's finest-row count, because the tentative columns are normalized;
    a level that assumes a constant there interpolates the wrong vector and the V-cycle's quality
    falls with the hierarchy's depth. With the damping zeroed the prolongator is the tentative
    ``P0``, so ``P0 sqrt(sizes) = sqrt(weights)`` must hold on the finest level (weights all one)
    and on the next, whose weights are the finest level's ``sizes``. The second level is the one
    a constant-assuming ``P0`` fails: it gives ones where the weights are mostly above one.
    """
    matrix_wp, _rhs, _dense_np, _rhs_np = _grid_laplacian_system(device, k=24)
    n = int(matrix_wp.nrow)
    weights_wp = None
    checked = 0
    operator = matrix_wp
    while checked < 2:
        aggregation = od.linalg._multigrid_aggregate(operator, 0, weights=weights_wp)
        n_aggregates = aggregation.n_aggregates
        rows = int(operator.nrow)
        zero = wp.zeros(rows, dtype=wp.float64, device=device)
        tentative_wp = od.linalg._multigrid_prolongator(
            operator, aggregation.label, aggregation.sizes, n_aggregates, zero, None, weights_wp
        )
        weights_np = np.ones(rows) if weights_wp is None else weights_wp.numpy()
        sizes_np = aggregation.sizes.numpy()
        interpolated_np = bsr_to_csr(tentative_wp) @ np.sqrt(sizes_np.astype(np.float64))
        assert np.allclose(interpolated_np, np.sqrt(weights_np), rtol=1e-12, atol=1e-12)
        assert sizes_np.sum() == n  # every finest row is counted once, at every level
        if weights_wp is not None:
            assert np.ptp(weights_np) > 0  # non-vacuity: a constant would pass a constant P0
        weights_wp = aggregation.sizes
        coarse = od.linalg._multigrid_galerkin(
            operator,
            tentative_wp,
            od.array.csr_transpose(tentative_wp),
            aggregation.starts,
            synced=True,
        )
        assert coarse is not None
        assert not isinstance(coarse, np.ndarray)
        operator = coarse
        checked += 1


@pytest.mark.parametrize(("preconditioner", "factor"), [("multigrid", 2), ("chebyshev", 4)])
def test_preconditioners_need_fewer_iterations_than_jacobi(
    device: str, preconditioner: str, factor: int
) -> None:
    """
    Not a library comparison: the reason each mode exists, stated as an assertion.

    ordito against ordito -- the Jacobi arm is the reference implementation and carries the oracle
    through the solve tests. Without this a mode could silently degrade to something that still
    converges (those tests would pass) while costing its setup for nothing. The margins are
    deliberately loose and only meant to catch a preconditioner that has stopped working: the
    measured multigrid factor on this operator is far above 2x, and a Jacobi-Chebyshev iteration
    costs ``CHEBYSHEV_DEGREE`` extra launches, so one that did not cut the count several-fold would
    be a loss on every system.
    """
    matrix_wp, rhs_wp, _dense, _rhs_np = _grid_laplacian_system(device)
    counts = {}
    for mode in ("diag", preconditioner):
        solution_wp = wp.zeros_like(rhs_wp)
        counts[mode] = od.linalg.solve_spd_columns(
            matrix_wp,
            rhs_wp,
            odt.as_array2d(solution_wp, wp.float64),
            check_every=1,
            preconditioner=mode,
        )[0]
    assert counts[preconditioner] * factor < counts["diag"], counts


def test_multigrid_preconditioner_auto_converges_past_the_probe(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: this pins ``"auto"``'s escalating branch, which is the risky one.

    A cap of one iteration forces the probe to end unconverged, so the escalation runs -- and the
    assertion is that the *answer* is the converged one rather than the probe's iterate. That was a
    real defect in the first version of this mode: it returned the capped probe when it decided not
    to escalate, so an ill-conditioned system came back silently wrong by 1.3 in absolute terms.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device)
    solution_wp = wp.zeros_like(rhs_wp)
    monkeypatch.setattr(od.linalg, "CG_PROBE_ITERATIONS", 1)
    od.linalg.solve_spd_columns(
        matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64), preconditioner="auto"
    )
    assert np.allclose(
        solution_wp.numpy(), np.linalg.solve(dense_np, rhs_np.T).T, rtol=1e-5, atol=1e-5
    )


def test_offdiagonal_dominance_matches_a_numpy_reduction(device: str) -> None:
    """
    Not a library comparison: no reference exposes a Gershgorin ratio, so the oracle is the formula.

    ``linalg._offdiagonal_dominance`` is what ``preconditioner="auto"`` gates on, so a wrong answer
    here does not fail anything -- it silently picks the other preconditioner and costs time. The
    row with a **zero** diagonal is the case worth pinning: it is a free vertex no face refers to,
    and it must contribute ``0`` rather than an infinity, or every scan mesh reads ``inf`` and the
    gate degenerates to "always multigrid".
    """
    rows_np = np.array([0, 0, 0, 1, 1, 2, 3, 3], dtype=np.int32)
    columns_np = np.array([0, 1, 2, 1, 0, 2, 0, 2], dtype=np.int32)
    values_np = np.array([2.0, -1.0, -3.0, 4.0, 1.0, 0.5, -1.0, -2.0], dtype=np.float64)
    matrix_np = sp.coo_matrix((values_np, (rows_np, columns_np)), shape=(4, 4))
    matrix_wp = scipy_to_bsr(matrix_np, device)
    dense_np = matrix_np.toarray()
    diagonal_np = np.diag(dense_np)
    off_np = np.abs(dense_np).sum(axis=1) - np.abs(diagonal_np)
    # Row 3 has no diagonal entry at all, so it is excluded rather than divided by zero.
    ratios_np = np.where(
        diagonal_np > 0.0, off_np / np.where(diagonal_np > 0.0, diagonal_np, 1.0), 0.0
    )
    assert diagonal_np[3] == 0.0, "the zero-diagonal row is the point of this fixture"
    assert np.allclose(od.linalg._offdiagonal_dominance(matrix_wp), ratios_np.max(), rtol=1e-12)


def test_multigrid_preconditioner_auto_gate_takes_both_branches(device: str) -> None:
    """
    Ordito against ordito: ``"auto"``'s gate against the forced modes it chooses between.

    The oracle is ``numpy.linalg.solve`` on the small system and forced ``"multigrid"`` on the
    large one, which is too big to densify. What this pins is that the gate is *answer-neutral*:
    it only decides which preconditioner runs, and a converged solve is a converged solve either
    way.

    It also runs every branch of the gate, which no other ``"auto"`` test does. All three matter and
    the middle one is the subtle one:

    * **too small** -- the ``k = 24`` grid Laplacian falls under ``CG_MULTIGRID_MIN_UNKNOWNS`` and
      goes to the probe.
    * **large but not dominant enough** -- at ``k = 90`` it is over
      ``CG_MULTIGRID_LARGE_UNKNOWNS`` and still declined, because a five-point Laplacian's rows
      nearly sum to zero (dominance ~1.0, under ``CG_MULTIGRID_SIZE_FLOOR``). That floor exists
      because the size branch was measured **0.41x** on exactly this shape of operator.
    * **dominant** -- squaring that Laplacian squares its condition number and lifts the dominance
      past ``CG_MULTIGRID_DOMINANCE``, which is the ``harmonic`` at ``k = 2`` case the branch is
      for.
    """
    small_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device, k=24)
    assert not od.linalg._wants_multigrid(small_wp), "576 unknowns must fall through to the probe"
    solution_wp = wp.zeros_like(rhs_wp)
    od.linalg.solve_spd_columns(
        small_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64), preconditioner="auto"
    )
    assert np.allclose(
        solution_wp.numpy(), np.linalg.solve(dense_np, rhs_np.T).T, rtol=1e-5, atol=1e-5
    )

    large_wp, large_rhs_wp, _dense, _rhs = _grid_laplacian_system(device, k=90, n_rhs=1)
    assert od.linalg._offdiagonal_dominance(large_wp) < od.linalg.CG_MULTIGRID_SIZE_FLOOR
    assert not od.linalg._wants_multigrid(large_wp), (
        "a large but weakly-dominant operator must still be declined"
    )

    squared_wp = odt.bsr_mm(large_wp, large_wp)
    assert od.linalg._offdiagonal_dominance(squared_wp) > od.linalg.CG_MULTIGRID_DOMINANCE
    assert od.linalg._wants_multigrid(squared_wp), "the squared operator must clear the gate"
    answers = {}
    for mode in ("auto", "multigrid"):
        answers[mode] = wp.zeros_like(large_rhs_wp)
        od.linalg.solve_spd_columns(
            squared_wp, large_rhs_wp, odt.as_array2d(answers[mode], wp.float64), preconditioner=mode
        )
    assert np.allclose(answers["auto"].numpy(), answers["multigrid"].numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.usefixtures("batched_engine")
def test_solve_spd_columns_auto_under_the_probe_cap_runs_jacobi(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve``: ``"auto"`` with a cap the probe would fill.

    A ``maxiter`` under ``CG_PROBE_ITERATIONS`` leaves no rounds to escalate into, so the solve is
    Jacobi to the cap, which converges on the shifted grid.
    """
    matrix_wp, rhs_wp, dense_np, rhs_np = _grid_laplacian_system(device, k=24, shift=1e-2)
    assert not od.linalg._wants_multigrid(matrix_wp)
    solution_wp = wp.zeros_like(rhs_wp)
    od.linalg.solve_spd_columns(
        matrix_wp,
        rhs_wp,
        odt.as_array2d(solution_wp, wp.float64),
        tol=1e-10,
        maxiter=od.linalg.CG_PROBE_ITERATIONS // 2,
        preconditioner="auto",
    )
    assert np.allclose(
        solution_wp.numpy(), np.linalg.solve(dense_np, rhs_np.T).T, rtol=1e-6, atol=1e-7
    )


def test_spd_column_solver_rejects_the_auto_preconditioner(device: str) -> None:
    # A hoisted state is built to be driven many times, and the probe decides on the first solve --
    # so "auto" has no meaning there and says so rather than quietly picking one of the two.
    matrix_wp, rhs_wp, _dense, _rhs_np = _grid_laplacian_system(device, k=8)
    solution_wp = wp.zeros_like(rhs_wp)
    with pytest.raises(ValueError, match="auto"):
        od.linalg.spd_column_solver(
            matrix_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64), preconditioner="auto"
        )


def _float32_grid_system(device: str) -> tuple[odt.BsrMatrix[Any], wp.array[Any], np.ndarray]:
    """``_grid_laplacian_system`` narrowed to ``float32``, shifted so little Jacobi stalls on it."""
    matrix64_wp, _rhs, dense_np, rhs_np = _grid_laplacian_system(device, n_rhs=2, shift=1e-6)
    matrix_wp = wps.bsr_copy(
        matrix64_wp,
        scalar_type=wp.float32,  # pyright: ignore[reportArgumentType]  # Warp types it an instance
    )
    assert odt.has_blocks(matrix_wp, wp.float32)
    rhs_wp = wp.array(rhs_np.astype(np.float32), dtype=wp.float32, device=device)
    return matrix_wp, rhs_wp, dense_np


@pytest.mark.parametrize("preconditioner", ["chebyshev", "adaptive", "multigrid", "auto"])
@pytest.mark.parametrize("entry", ["solve_spd_columns", "spd_column_solver"])
def test_column_solvers_take_only_jacobi_on_a_float32_operator(
    device: str, entry: str, preconditioner: str
) -> None:
    """
    Not a library comparison: an argument check, with no reference that has the restriction.

    Only the Jacobi state stores a ``float32`` operator. Excludes the check moving behind a probe:
    ``"adaptive"`` once raised only after a stalled Jacobi probe had overwritten ``solution``, and
    ``"auto"`` failed inside its operator test with a ``RuntimeError``. So the error comes before
    any work, ``solution`` keeps its sentinel, and the system is one Jacobi stalls on.
    """
    matrix_wp, rhs_wp, _dense_np = _float32_grid_system(device)
    solution_wp = wp.full(rhs_wp.shape, 7.0, dtype=wp.float32, device=device)
    with pytest.raises(ValueError, match='float32 operator takes only preconditioner="diag"'):
        getattr(od.linalg, entry)(
            matrix_wp, rhs_wp, solution_wp, check_every=8, preconditioner=preconditioner
        )
    assert np.array_equal(solution_wp.numpy(), np.full(rhs_wp.shape, 7.0, dtype=np.float32))


def test_solve_spd_columns_float32_jacobi_matches_numpy(device: str) -> None:
    """
    Class A, against ``numpy.linalg.solve``: ``"diag"`` still solves the ``float32`` operator.

    The other half of [`test_column_solvers_take_only_jacobi_on_a_float32_operator`], at
    ``float32``'s tolerance.
    """
    matrix_wp, rhs_wp, dense_np = _float32_grid_system(device)
    solution_wp = wp.zeros_like(rhs_wp)
    od.linalg.solve_spd_columns(
        matrix_wp,
        odt.as_array2d(rhs_wp, wp.float32),
        odt.as_array2d(solution_wp, wp.float32),
        tol=1e-6,
        check_every=8,
    )
    expected_np = np.linalg.solve(dense_np, rhs_wp.numpy().astype(np.float64).T).T
    assert np.allclose(solution_wp.numpy(), expected_np, rtol=1e-3, atol=1e-3)


def test_multigrid_preconditioner_falls_back_when_the_operator_does_not_coarsen(
    device: str,
) -> None:
    """
    Not a library comparison: a fallback has no counterpart to compare against.

    A diagonal operator has no off-diagonal graph, so every row is its own aggregate and coarsening
    stalls at the first level. Above the dense-factorization cap there is then no usable hierarchy,
    and the documented behaviour is to hand back a Jacobi preconditioner rather than a cycle whose
    coarse solve is a guess -- which for a diagonal operator is the *exact* inverse, so the solve
    converges in one iteration. That is what makes this case checkable at all.
    """
    n = 1024
    rng = np.random.default_rng(7)
    diagonal_np = rng.uniform(1.0, 4.0, size=n)
    index_np = np.arange(n)
    matrix_wp = scipy_to_bsr(
        sp.coo_matrix((diagonal_np, (index_np, index_np)), shape=(n, n)), device
    )
    rhs_np = rng.standard_normal((2, n))
    rhs_wp = wp.array(np.ascontiguousarray(rhs_np), dtype=wp.float64, device=device)
    solution_wp = wp.zeros_like(rhs_wp)
    iterations = od.linalg.solve_spd_columns(
        matrix_wp,
        odt.as_array2d(rhs_wp, wp.float64),
        odt.as_array2d(solution_wp, wp.float64),
        check_every=1,
        preconditioner="multigrid",
    )[0]
    assert iterations == 1, iterations
    assert np.allclose(solution_wp.numpy(), rhs_np / diagonal_np, rtol=1e-8, atol=1e-10)


def test_multigrid_preconditioner_operator_is_jacobi_without_a_hierarchy(device: str) -> None:
    """
    Class A, against the inverse diagonal: the public operator falls back to Jacobi as documented.

    The diagonal operator of the test above has no hierarchy, so
    [`multigrid_preconditioner`][ordito.linalg.multigrid_preconditioner] returns Jacobi over its
    two columns, which applies the exact inverse. A cycle's own operator, built on a grid that
    coarsens, refuses any ``matvec`` other than ``z = M x``.
    """
    n = 1024
    rng = np.random.default_rng(7)
    diagonal_np = rng.uniform(1.0, 4.0, size=n)
    index_np = np.arange(n)
    matrix_wp = scipy_to_bsr(
        sp.coo_matrix((diagonal_np, (index_np, index_np)), shape=(n, n)), device
    )
    operator = od.linalg.multigrid_preconditioner(matrix_wp, n_columns=2)
    x_np = rng.standard_normal(2 * n)
    x_wp = wp.array(x_np, dtype=wp.float64, device=device)
    z_wp = wp.zeros_like(x_wp)
    operator.matvec(x_wp, z_wp, z_wp, 1.0, 0.0)
    assert np.allclose(z_wp.numpy(), x_np / np.tile(diagonal_np, 2), rtol=1e-12, atol=0.0)
    grid_wp, _rhs_wp, _dense_np, _rhs_np = _grid_laplacian_system(device)
    cycle = od.linalg.multigrid_preconditioner(grid_wp)
    y_wp = wp.zeros(int(grid_wp.nrow), dtype=wp.float64, device=device)
    with pytest.raises(ValueError, match="only implements z = M x"):
        cycle.matvec(y_wp, y_wp, y_wp, 2.0, 0.0)


def _normal_equations_system(
    device: str, *, negative: bool, k: int = 28, n_rhs: int = 3, seed: int = 13
) -> tuple[
    odt.BsrMatrix[wp.float64],
    wp.array[wp.float64, Any],
    odt.BsrMatrix[wp.float64],
    wp.array[wp.float64],
    np.ndarray,
    np.ndarray,
]:
    """
    Build ``smoothing.smooth_region``'s least-squares umbrella system on a ``k x k`` grid graph.

    Rows are the free vertices (the grid's interior below its top two rows) plus their first fixed
    ring; a row is ``p_v - sum_d w_vd p_d / sum_d w_vd`` with the fixed terms moved to the right, so
    the free rows alone are ``D^-1 L`` for ``L`` the free block of the weighted graph Laplacian.
    ``negative`` gives one diagonal of every grid square a weight of ``-0.2``, the shape a clamped
    cotangent weight takes on a near-right triangle, which pushes ``D^-1 L``'s spectrum past 2.

    Returns the assembled ``M^T M``, the right-hand side, ``L``, the weight sums, and the dense
    forms of the operator and the right-hand side for a reference solve.
    """
    index = np.arange(k * k).reshape(k, k)
    edges, weights = [], []
    for a, b, w in (
        (index[:-1, :], index[1:, :], 1.0),
        (index[:, :-1], index[:, 1:], 1.0),
        (index[:-1, :-1], index[1:, 1:], -0.2 if negative else 0.5),
    ):
        edges.append(np.stack([a.ravel(), b.ravel()], axis=1))
        weights.append(np.full(a.size, w))
    edges_np, weights_np = np.concatenate(edges), np.concatenate(weights)
    n_nodes = k * k
    w_np = sp.coo_matrix(
        (np.concatenate([weights_np] * 2), (edges_np.ravel("F"), edges_np[:, ::-1].ravel("F"))),
        shape=(n_nodes, n_nodes),
    ).tocsr()
    sums_np = np.asarray(w_np.sum(axis=1)).ravel()
    free_np = np.zeros((k, k), dtype=bool)
    free_np[2:, :] = True
    free_np = free_np.ravel()
    ring_np = ~free_np & (np.asarray(w_np[:, free_np].astype(bool).sum(axis=1)).ravel() > 0)
    free_index = np.flatnonzero(free_np)
    rank = np.full(n_nodes, -1)
    rank[free_index] = np.arange(free_index.size)
    rows_np = np.flatnonzero(free_np | ring_np)
    umbrella = sp.identity(n_nodes, format="csr") - sp.diags(1.0 / sums_np) @ w_np
    m_np = umbrella[rows_np][:, free_index].toarray()
    positions_np = np.random.default_rng(seed).standard_normal((n_nodes, n_rhs))
    positions_np[free_np] = 0.0
    b_np = cast("np.ndarray", -(umbrella[rows_np] @ positions_np))
    system_np, rhs_np = m_np.T @ m_np, (m_np.T @ b_np).T
    laplacian_np = cast("sp.csr_matrix", sp.diags(sums_np) - w_np)[free_index][
        :, free_index
    ].tocoo()

    rhs_wp = wp.array(np.ascontiguousarray(rhs_np), dtype=wp.float64, device=device)
    sums_wp = wp.array(np.ascontiguousarray(sums_np[free_index]), dtype=wp.float64, device=device)
    return (
        scipy_to_bsr(sp.coo_matrix(system_np), device),
        odt.as_array2d(rhs_wp, wp.float64),
        scipy_to_bsr(laplacian_np, device),
        sums_wp,
        system_np,
        rhs_np,
    )


@pytest.mark.parametrize("negative", [False, True], ids=["positive_weights", "negative_weights"])
@pytest.mark.parametrize("n_columns", [1, 3])
@pytest.mark.parametrize("engine", ["one_block", "batched"])
@pytest.mark.parametrize(
    ("method", "degree"),
    [("polynomial", 1), ("multigrid", 1), ("multigrid", 3)],
    ids=["polynomial", "multigrid", "multigrid_chebyshev"],
)
def test_squared_laplacian_preconditioner_solves_the_same_system(
    device: str,
    negative: bool,
    n_columns: int,
    engine: str,
    method: Literal["polynomial", "multigrid"],
    degree: int,
    request: pytest.FixtureRequest,
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: the preconditioner changes the path, not the answer.

    Parametrized over the weight sign because a negative weight is what takes ``D^-1 L``'s spectrum
    past 2, the end of a fixed Chebyshev interval, over the column count because this
    preconditioner routes a single column through the batched solver too, and over the two engines
    a system this small can take: the one-block solve applies the same polynomial in-block, and
    lowering its gate reaches the batched one. The ``"multigrid"`` form (``V D² V``, a V-cycle
    on ``L``) always takes the batched engine; its two-level hierarchy here is a real one. At
    ``degree=3`` each V-cycle is wrapped in a Chebyshev iteration (``C D² C``).
    """
    if engine == "batched":
        request.getfixturevalue("batched_engine")
    system_wp, rhs_wp, laplacian_wp, sums_wp, system_np, rhs_np = _normal_equations_system(
        device, negative=negative, n_rhs=n_columns
    )
    reference_np = np.linalg.solve(system_np, rhs_np.T).T
    assert np.ptp(reference_np) > 1e-3  # non-vacuity: a zero solve would pass trivially
    solution_wp = wp.zeros_like(rhs_wp)
    od.linalg.solve_spd_columns(
        system_wp,
        rhs_wp,
        odt.as_array2d(solution_wp, wp.float64),
        preconditioner=od.linalg.squared_laplacian_preconditioner(
            laplacian_wp, sums_wp, method=method, degree=degree
        ),
    )
    assert np.allclose(solution_wp.numpy(), reference_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("negative", [False, True], ids=["positive_weights", "negative_weights"])
@pytest.mark.parametrize("engine", ["one_block", "batched"])
@pytest.mark.parametrize(
    ("method", "degree"),
    [("polynomial", 1), ("multigrid", 1), ("multigrid", 3)],
    ids=["polynomial", "multigrid", "multigrid_chebyshev"],
)
def test_squared_laplacian_preconditioner_needs_far_fewer_iterations(
    device: str,
    negative: bool,
    engine: str,
    method: Literal["polynomial", "multigrid"],
    degree: int,
    request: pytest.FixtureRequest,
) -> None:
    """
    Not a library comparison: the reason the preconditioner exists, stated as an assertion.

    ordito against ordito; the Jacobi arm carries the oracle through the test above. Measured
    19x and 27x fewer iterations than Jacobi. The negative-weight arm is the one that matters: with
    the polynomial's interval ending at a fixed 2 rather than at the operator's Gershgorin bound it
    still converges -- the preconditioner stays positive definite -- but in 340 iterations against
    37, a third of Jacobi's count rather than a twenty-seventh, so only a count catches it. Run
    through both engines, since the one-block solve applies the polynomial with code of its own.
    """
    if engine == "batched":
        request.getfixturevalue("batched_engine")
    system_wp, rhs_wp, laplacian_wp, sums_wp, _system_np, _rhs_np = _normal_equations_system(
        device, negative=negative
    )
    counts = {}
    for name, preconditioner in (
        ("diag", "diag"),
        (
            "squared",
            od.linalg.squared_laplacian_preconditioner(
                laplacian_wp, sums_wp, method=method, degree=degree
            ),
        ),
    ):
        solution_wp = wp.zeros_like(rhs_wp)
        counts[name] = od.linalg.solve_spd_columns(
            system_wp,
            rhs_wp,
            odt.as_array2d(solution_wp, wp.float64),
            check_every=1,
            preconditioner=preconditioner,
        )[0]
    assert counts["squared"] * 8 < counts["diag"], counts


def test_squared_laplacian_preconditioner_rejects_an_unknown_method(device: str) -> None:
    """Not a parity assert: ``method`` and ``degree`` are validated, not silently read."""
    _system_wp, _rhs_wp, laplacian_wp, sums_wp, _system_np, _rhs_np = _normal_equations_system(
        device, negative=False
    )
    with pytest.raises(ValueError, match="method must be 'polynomial' or 'multigrid'"):
        od.linalg.squared_laplacian_preconditioner(
            laplacian_wp,
            sums_wp,
            method="amg",  # pyright: ignore[reportArgumentType]
        )
    with pytest.raises(ValueError, match="degree must be positive"):
        od.linalg.squared_laplacian_preconditioner(
            laplacian_wp, sums_wp, method="multigrid", degree=0
        )


def test_squared_laplacian_multigrid_falls_back_to_the_polynomial(device: str) -> None:
    """
    Class A, against the diagonal's exact inverse: no hierarchy means the polynomial form.

    A diagonal ``L`` above the dense-coarse cap does not coarsen, so ``method="multigrid"`` returns
    the polynomial preconditioner instead. With ``D = L`` the square block ``D^-1 L`` is the
    identity, and the diagonal system then solves to its exact inverse under it.
    """
    n = 1024
    rng = np.random.default_rng(9)
    diagonal_np = rng.uniform(1.0, 4.0, size=n)
    index_np = np.arange(n)
    laplacian_wp = scipy_to_bsr(
        sp.coo_matrix((diagonal_np, (index_np, index_np)), shape=(n, n)), device
    )
    sums_wp = wp.array(diagonal_np, dtype=wp.float64, device=device)
    preconditioner = od.linalg.squared_laplacian_preconditioner(
        laplacian_wp, sums_wp, method="multigrid"
    )
    assert preconditioner._is_polynomial()
    rhs_np = rng.standard_normal((1, n))
    rhs_wp = odt.as_array2d(
        wp.array(np.ascontiguousarray(rhs_np), dtype=wp.float64, device=device), wp.float64
    )
    solution_wp = odt.as_array2d(wp.zeros((1, n), dtype=wp.float64, device=device), wp.float64)
    od.linalg.solve_spd_columns(laplacian_wp, rhs_wp, solution_wp, preconditioner=preconditioner)
    assert np.allclose(solution_wp.numpy(), rhs_np / diagonal_np, rtol=1e-8, atol=1e-10)


def _chebyshev_reference(dense_np: np.ndarray, rhs_np: np.ndarray) -> np.ndarray:
    """
    ``p(D^-1 A) D^-1 rhs`` in closed form, for the interval ``chebyshev_preconditioner`` picks.

    The semi-iteration's degree-``d`` iterate from zero is ``x_d = p(D^-1 A) D^-1 b`` with
    ``1 - lambda p(lambda) = T_d((theta - lambda) / delta) / T_d(theta / delta)``. Evaluated here on
    the eigendecomposition of the symmetric ``D^-1/2 A D^-1/2``, which shares ``D^-1 A``'s spectrum,
    so nothing of the three-term recurrence is reused.
    """
    diagonal = np.diag(dense_np)
    n = diagonal.size
    radius = max(
        float(np.max((np.abs(dense_np).sum(axis=1) - np.abs(diagonal)) / np.abs(diagonal))), 1e-3
    )
    lower = max(
        min(od.linalg.CHEBYSHEV_INTERVAL / n, od.linalg.SQUARED_LAPLACIAN_INTERVAL_CAP),
        1.0 - radius,
    )
    upper = 1.0 + radius
    theta, delta = 0.5 * (upper + lower), 0.5 * (upper - lower)
    degree = od.linalg.CHEBYSHEV_DEGREE
    root = 1.0 / np.sqrt(np.abs(diagonal))
    sign = np.sign(diagonal[0])
    eigenvalues, vectors = np.linalg.eigh(sign * root[:, None] * dense_np * root[None, :])
    chebyshev = np.polynomial.chebyshev.Chebyshev.basis(degree)
    residual = chebyshev((theta - eigenvalues) / delta) / chebyshev(theta / delta)
    polynomial = (1.0 - residual) / eigenvalues
    # ``D^-1/2 p(S) D^-1/2`` with the diagonal's sign restored.
    return (
        sign
        * root[:, None]
        * (vectors @ (polynomial[:, None] * (vectors.T @ (root[:, None] * rhs_np.T))))
    )


@pytest.mark.parametrize("negative", [False, True], ids=["positive_weights", "negative_weights"])
def test_chebyshev_preconditioner_applies_the_chebyshev_polynomial(
    device: str, negative: bool
) -> None:
    """
    Not a library comparison: no reference builds this preconditioner, so the oracle is its formula.

    The apply is checked against ``p(D^-1 A) D^-1`` evaluated in closed form on an eigenbasis
    (``_chebyshev_reference``), which shares nothing with the three-term recurrence the kernel runs.
    That is what catches a recurrence that computes *some* polynomial. A first version read the
    semi-iteration's first iterate as ``source`` rather than ``source / theta``: put back, it fails
    both arms here and passes every solve and iteration-count test in this file, because the wrong
    polynomial still preconditions -- it only goes negative inside the interval once the Gershgorin
    bound moves away from 2, which is when a solve stalls. The negative-weight arm is the one whose
    bound exceeds 2. ``<r, M r> > 0`` is the definiteness conjugate gradient needs.
    """
    _system, _rhs, laplacian_wp, _sums, _system_np, _rhs_np = _normal_equations_system(
        device, negative=negative
    )
    dense_np = bsr_to_dense(laplacian_wp, int(laplacian_wp.nrow))
    n = dense_np.shape[0]
    rhs_np = np.random.default_rng(11).standard_normal((1, n))
    reference_np = _chebyshev_reference(dense_np, rhs_np).T
    operator = od.linalg.chebyshev_preconditioner(laplacian_wp)
    source = wp.array(np.ascontiguousarray(rhs_np[0]), dtype=wp.float64, device=device)
    applied = wp.zeros(n, dtype=wp.float64, device=device)
    operator.matvec(source, applied, applied, 1.0, 0.0)
    assert np.allclose(applied.numpy(), reference_np[0], rtol=1e-8, atol=1e-10)
    assert np.ptp(reference_np) > 1e-3  # non-vacuity
    # Symmetric, and definite with the operator's sign: <r, M r> > 0 for a positive diagonal.
    assert float(rhs_np[0] @ applied.numpy()) > 0.0


def test_chebyshev_preconditioner_refuses_a_scaled_matvec(device: str) -> None:
    """Not a library comparison: the operator documents ``z = M x`` only, and raises otherwise."""
    _system, _rhs, laplacian_wp, _sums, _system_np, _rhs_np = _normal_equations_system(
        device, negative=False
    )
    operator = od.linalg.chebyshev_preconditioner(laplacian_wp)
    vector = wp.zeros(int(laplacian_wp.nrow), dtype=wp.float64, device=device)
    with pytest.raises(ValueError, match="only implements z = M x"):
        operator.matvec(vector, vector, vector, 1.0, 1.0)


@pytest.mark.parametrize("negative", [False, True], ids=["positive_weights", "negative_weights"])
@pytest.mark.parametrize("n_columns", [1, 3])
def test_chebyshev_preconditioner_solves_the_same_system(
    device: str, negative: bool, n_columns: int
) -> None:
    """
    Class A, against ``numpy.linalg.solve``: the preconditioner changes the path, not the answer.

    Through both entry points -- the ``"chebyshev"`` name the column solvers take, which routes a
    single column through the batched solver too, and the operator
    [`chebyshev_preconditioner`][ordito.linalg.chebyshev_preconditioner] returns for
    ``solve_spd``.
    """
    _system, _rhs, laplacian_wp, _sums, _system_np, _rhs_np = _normal_equations_system(
        device, negative=negative
    )
    dense_np = bsr_to_dense(laplacian_wp, int(laplacian_wp.nrow))
    n = dense_np.shape[0]
    rhs_np = np.random.default_rng(12).standard_normal((n_columns, n))
    reference_np = np.linalg.solve(dense_np, rhs_np.T).T
    rhs_wp = odt.as_array2d(
        wp.array(np.ascontiguousarray(rhs_np), dtype=wp.float64, device=device), wp.float64
    )
    solution_wp = wp.zeros(rhs_wp.shape, dtype=rhs_wp.dtype, device=rhs_wp.device)
    od.linalg.solve_spd_columns(
        laplacian_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64), preconditioner="chebyshev"
    )
    assert np.allclose(solution_wp.numpy(), reference_np, rtol=1e-5, atol=1e-5)
    single = wp.zeros(n, dtype=wp.float64, device=device)
    od.linalg.solve_spd(
        laplacian_wp,
        odt.as_dense(rhs_wp[0]),
        single,
        preconditioner=od.linalg.chebyshev_preconditioner(laplacian_wp),
    )
    assert np.allclose(single.numpy(), reference_np[0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("n_columns", [2, 3])
@pytest.mark.parametrize("kind", ["chebyshev", "squared"])
@pytest.mark.usefixtures("batched_engine")
def test_chebyshev_row_step_matches_the_slot_step(
    device: str, monkeypatch: pytest.MonkeyPatch, n_columns: int, kind: str
) -> None:
    """
    Ordito against ordito: a row's every column off one walk of it is the slot step to the bit.

    The two Chebyshev step kernels (``kernels/algorithms/multigrid.chebyshev_step`` and
    ``chebyshev_step_rows``) apply one polynomial, so a solve is run with the row kernel's row gate
    lowered to zero and again with it out of reach, and the answers must be byte-identical. Both
    polynomial forms ride on it: the Jacobi-scaled one (``"chebyshev"``, which scales each row's
    product) and the squared-Laplacian factors (which do not). Each arm builds its own system and
    starts from an empty solver pool, or the second would replay the graph the first recorded and
    never choose a kernel. The library comparison is
    ``test_chebyshev_preconditioner_solves_the_same_system``. The CPU device runs neither kernel
    (``chebyshev_polynomial_serial``), so there both arms take the same path.
    """
    picked: list[int] = []
    tables = kernel_mg.CHEBYSHEV_STEP_ROWS

    class _Recording(dict[int, Any]):
        def get(self, key: int, default: Any = None) -> Any:
            picked.append(key)
            return tables.get(key, default)

    monkeypatch.setattr(kernel_mg, "CHEBYSHEV_STEP_ROWS", _Recording(tables))

    def solve(rows_from: int) -> np.ndarray:
        monkeypatch.setattr(kernel_mg, "CHEBYSHEV_STEP_ROWS_FROM", rows_from)
        monkeypatch.setattr(od.linalg, "_SOLVER_POOL", {})
        monkeypatch.setattr(od.linalg, "_SHAPES_SEEN", set())
        system_wp, rhs_wp, laplacian_wp, sums_wp, _system_np, _rhs_np = _normal_equations_system(
            device, negative=False, n_rhs=n_columns
        )
        if kind == "chebyshev":
            system_wp, preconditioner = laplacian_wp, "chebyshev"
        else:
            preconditioner = od.linalg.squared_laplacian_preconditioner(laplacian_wp, sums_wp)
        solution_wp = wp.zeros_like(rhs_wp)
        od.linalg.solve_spd_columns(
            system_wp,
            rhs_wp,
            odt.as_array2d(solution_wp, wp.float64),
            preconditioner=preconditioner,
        )
        return solution_wp.numpy()

    slots_np = solve(1 << 62)
    assert not picked
    rows_np = solve(0)
    assert picked == [n_columns] * len(picked)
    assert picked or wp.get_device(device).is_cpu
    assert np.array_equal(rows_np, slots_np)
    assert np.ptp(slots_np) > 1e-3  # non-vacuity: a zero solve would pass trivially


@pytest.mark.parametrize("n_columns", [1, 2, 3])
@pytest.mark.parametrize(
    ("kind", "sweeps"), [("multigrid", None), ("squared", None), ("squared", 3)]
)
@pytest.mark.usefixtures("batched_engine")
def test_multigrid_cycle_rows_match_the_slot_cycle(
    device: str, monkeypatch: pytest.MonkeyPatch, n_columns: int, kind: str, sweeps: int | None
) -> None:
    """
    Ordito against ordito: a V-cycle level's three pass forms agree to the bit.

    ``_MultigridCycle`` runs a level of at least ``kernels/algorithms/multigrid.CYCLE_ROWS_FROM``
    rows on CUDA with ``CYCLE_ROWS``' kernels: every column off one walk of a row, the sweep and
    the residual fused with their mat-vec, the iterate ping-ponged between two buffers. A solve is
    run with that gate lowered to zero and again with it out of reach, and the answers must be
    byte-identical, and so must a third arm whose small levels run the two-launch passes (a
    mat-vec, then the Jacobi or residual pass) rather than ``CYCLE_SLOTS``' fused ones a thread a
    row and column: through ``multigrid_preconditioner`` (two sweeps a half-cycle) and the squared
    form's ``V D² V`` under a degree-3 Chebyshev wrapper, at its four sweeps and at an odd count,
    the other parity of the ping-pong. Each arm builds its own system and starts from an empty
    solver pool, or the second would replay the graph the first recorded. The library comparison
    is ``test_multigrid_preconditioner_solves_the_same_system``. The CPU device keeps the slot
    form, so there both arms take the same path.
    """
    rows_levels: list[int] = []
    cycle_rows = od.linalg._MultigridCycle._cycle_rows

    def recording(cycle: Any, depth: int) -> None:
        if cycle._levels[depth].per_row:
            rows_levels.append(depth)
        cycle_rows(cycle, depth)

    monkeypatch.setattr(od.linalg._MultigridCycle, "_cycle_rows", recording)
    if sweeps is not None:
        monkeypatch.setattr(od.linalg, "_SQUARED_MULTIGRID_SWEEPS", sweeps)

    def solve(rows_from: int) -> np.ndarray:
        monkeypatch.setattr(kernel_mg, "CYCLE_ROWS_FROM", rows_from)
        monkeypatch.setattr(od.linalg, "_SOLVER_POOL", {})
        monkeypatch.setattr(od.linalg, "_SHAPES_SEEN", set())
        system_wp, rhs_wp, laplacian_wp, sums_wp, _system_np, _rhs_np = _normal_equations_system(
            device, negative=False, n_rhs=n_columns
        )
        if kind == "multigrid":
            system_wp, preconditioner = laplacian_wp, "multigrid"
        else:
            preconditioner = od.linalg.squared_laplacian_preconditioner(
                laplacian_wp, sums_wp, method="multigrid", degree=3
            )
        solution_wp = wp.zeros_like(rhs_wp)
        od.linalg.solve_spd_columns(
            system_wp,
            rhs_wp,
            odt.as_array2d(solution_wp, wp.float64),
            preconditioner=preconditioner,
        )
        return solution_wp.numpy()

    slots_np = solve(1 << 62)
    assert not rows_levels
    rows_np = solve(0)
    assert rows_levels or wp.get_device(device).is_cpu
    monkeypatch.setattr(kernel_mg, "CYCLE_SLOTS", None)
    unfused_np = solve(1 << 62)
    assert np.array_equal(rows_np, slots_np)
    assert np.array_equal(unfused_np, slots_np)
    assert np.ptp(slots_np) > 1e-3  # non-vacuity: a zero solve would pass trivially


@pytest.mark.parametrize("n_columns", [1, 3])
@pytest.mark.usefixtures("batched_engine")
def test_multigrid_cycle_narrow_levels_solve_the_same_system(
    device: str, monkeypatch: pytest.MonkeyPatch, n_columns: int
) -> None:
    """
    Ordito against ordito: a cycle over ``float32`` level values preconditions as well.

    From ``linalg._CYCLE_NARROW_FROM`` rows a thread-a-row level reads ``float32`` copies of its
    operators (``kernels/algorithms/multigrid.CYCLE_ROWS_NARROW``), so the cycle is the V-cycle of
    the operator rounded once per entry. A preconditioner never moves the answer, only the
    iteration count, so the squared form's solve is run with both row gates lowered to zero and
    again with the narrow gate out of reach: the answers agree to the solve's tolerance and the
    iteration counts within two, which a wrong value array in a narrow pass (another level's, or
    the restrictor's for the prolongator) would not keep. The library comparison is
    ``test_multigrid_preconditioner_solves_the_same_system``. The CPU keeps the slot form.
    """
    launched: list[int] = []
    narrow = set(kernel_mg.CYCLE_ROWS_NARROW[n_columns])
    real_launch = od.linalg._launch.launch

    def recording(kernel: Any, *args: Any, **kwargs: Any) -> None:
        if kernel in narrow:
            launched.append(1)
        real_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(od.linalg._launch, "launch", recording)
    monkeypatch.setattr(kernel_mg, "CYCLE_ROWS_FROM", 0)

    def solve(narrow_from: int) -> tuple[np.ndarray, int]:
        monkeypatch.setattr(od.linalg, "_CYCLE_NARROW_FROM", narrow_from)
        monkeypatch.setattr(od.linalg, "_SOLVER_POOL", {})
        monkeypatch.setattr(od.linalg, "_SHAPES_SEEN", set())
        system_wp, rhs_wp, laplacian_wp, sums_wp, _system_np, _rhs_np = _normal_equations_system(
            device, negative=False, n_rhs=n_columns
        )
        preconditioner = od.linalg.squared_laplacian_preconditioner(
            laplacian_wp, sums_wp, method="multigrid", degree=3
        )
        solution_wp = wp.zeros_like(rhs_wp)
        iterations, _residual, _tolerance = od.linalg.solve_spd_columns(
            system_wp,
            rhs_wp,
            odt.as_array2d(solution_wp, wp.float64),
            preconditioner=preconditioner,
            check_every=1,
        )
        return solution_wp.numpy(), int(iterations)

    wide_np, wide_iterations = solve(1 << 62)
    assert not launched
    narrow_np, narrow_iterations = solve(0)
    assert launched or wp.get_device(device).is_cpu
    assert abs(narrow_iterations - wide_iterations) <= 2
    assert np.allclose(narrow_np, wide_np, rtol=1e-6, atol=1e-8)
    assert np.ptp(wide_np) > 1e-3  # non-vacuity: a zero solve would pass trivially


@pytest.mark.parametrize("n_columns", [2, 3])
@pytest.mark.usefixtures("batched_engine")
def test_heavy_row_cg_rows_product_matches_bsr_mv(
    device: str, monkeypatch: pytest.MonkeyPatch, n_columns: int
) -> None:
    """
    Ordito against ordito: the heavy-row round's one-walk product solves as ``bsr_mv``'s does.

    A conjugate-gradient round over unfolded columns of rows past ``CG_HEAVY_ROW_ENTRIES`` forms
    ``A u`` apart from its dots; on CUDA, at two or three ``float64`` columns, with one walk of a
    row for every column (``kernels/algorithms/multigrid.CYCLE_ROWS``' transfer mat-vec), where
    ``bsr_mv`` walks the operator once a column. The fold and the heavy-row gates are lowered so
    a small normal-equations system takes that path, and the solve is run again with the rows
    tables hidden, which leaves ``bsr_mv``. Both sum each row in stored order, so the answers
    agree to rounding. The library comparison is
    ``test_squared_laplacian_preconditioner_solves_the_same_system``. The CPU keeps ``bsr_mv``.
    """
    monkeypatch.setattr(od.linalg, "CG_FOLD_MAX_BLOCKS", 0)
    monkeypatch.setattr(od.linalg, "CG_HEAVY_ROW_ENTRIES", 1)
    launched: list[int] = []
    rows_kernel = kernel_mg.CYCLE_ROWS[n_columns][2]
    real_launch = od.linalg._launch.launch

    def recording(kernel: Any, *args: Any, **kwargs: Any) -> None:
        if kernel is rows_kernel:
            launched.append(1)
        real_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(od.linalg._launch, "launch", recording)

    def solve(hide_rows: bool) -> np.ndarray:
        if hide_rows:
            monkeypatch.setattr(kernel_mg, "CYCLE_ROWS", {})
        monkeypatch.setattr(od.linalg, "_SOLVER_POOL", {})
        monkeypatch.setattr(od.linalg, "_SHAPES_SEEN", set())
        system_wp, rhs_wp, _laplacian, _sums, _system_np, _rhs_np = _normal_equations_system(
            device, negative=False, n_rhs=n_columns
        )
        solution_wp = wp.zeros_like(rhs_wp)
        od.linalg.solve_spd_columns(
            system_wp, rhs_wp, odt.as_array2d(solution_wp, wp.float64), preconditioner="diag"
        )
        return solution_wp.numpy()

    rows_np = solve(False)
    assert launched or wp.get_device(device).is_cpu
    count = len(launched)
    bsr_np = solve(True)
    assert len(launched) == count  # the second arm takes ``bsr_mv``
    assert np.allclose(rows_np, bsr_np, rtol=1e-10, atol=1e-12)
    assert np.ptp(bsr_np) > 1e-3  # non-vacuity: a zero solve would pass trivially


@pytest.mark.parametrize("n_columns", [1, 3])
def test_replicated_operator_applies_the_base_to_each_block(device: str, n_columns: int) -> None:
    """
    Class A: the batched ``matvec`` equals applying the single operator to each contiguous block.

    Nothing is replicated in memory, so what has to be pinned is that the flat layout really is
    ``n_columns`` independent subproblems -- and that ``n_columns == 1`` hands back the unwrapped
    operator, which the docstring calls out as the ``lscm`` path. Measured agreement 1.4e-14.
    """
    n = 12
    matrix_wp, _values_wp, dense_np, _rhs_np = _spd_system(device, n=n, n_rhs=1, seed=5)

    operator = od.linalg.replicated_operator(matrix_wp, n_columns)

    assert operator.shape == (n_columns * n, n_columns * n)
    # A single column is not batched at all: no ``batch_offsets``, so no per-block residual.
    assert (operator.batch_offsets is None) == (n_columns == 1)

    vector_np = np.random.default_rng(23).standard_normal(n_columns * n)
    vector_wp = wp.array(np.ascontiguousarray(vector_np), dtype=wp.float64, device=device)
    result_wp = wp.zeros(n_columns * n, dtype=wp.float64, device=device)
    operator.matvec(vector_wp, result_wp, result_wp, alpha=1.0, beta=0.0)

    expected_np = np.concatenate(
        [dense_np @ vector_np[column * n : (column + 1) * n] for column in range(n_columns)]
    )
    assert np.allclose(result_wp.numpy(), expected_np, rtol=1e-10, atol=1e-10)


def test_symmetric_inverse_runs_without_an_openblas_thread_setter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    Not a library comparison: NumPy's pseudo-inverse is the oracle, with no thread limit to set.

    The search for ``openblas_set_num_threads_local`` skips a candidate that does not load and
    answers ``None`` when none does; the inverse is then formed with no limit set, and is the same.
    """
    unloadable = tmp_path / "libopenblas_stub.so"
    unloadable.write_text("not a shared library")
    monkeypatch.setattr(
        od.linalg.glob, "glob", lambda pattern: [str(unloadable)] if "libs" in pattern else []
    )
    assert od.linalg._openblas_thread_setter.__wrapped__() is None
    monkeypatch.setattr(od.linalg, "_openblas_thread_setter", lambda: None)
    n = 40
    block_np = -(2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
    inverse_np = od.linalg._symmetric_inverse(block_np)
    assert np.allclose(inverse_np, np.linalg.inv(block_np), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    ("sizes", "shared", "by_eigenvectors"),
    [
        pytest.param((90,), False, 0, id="one-part"),
        pytest.param((70, 12, 30), False, 0, id="three-parts"),
        pytest.param((60,), True, 1, id="two-null-vectors-in-a-part"),
    ],
)
def test_symmetric_inverse_of_a_singular_level_matches_pinv(
    monkeypatch: pytest.MonkeyPatch, sizes: tuple[int, ...], shared: bool, by_eigenvectors: int
) -> None:
    """
    Class A against ``numpy.linalg.pinv`` of a scaled graph Laplacian, singular once a part.

    Scaled on both sides, so that its null vectors are not constant, as a smoothed hierarchy's
    coarse ones are not. They are filled in for the direct inverse, and the eigendecomposition is
    run only where a part holds two of them.
    """
    rng = np.random.default_rng(3)
    n = sum(sizes)
    block_np = np.zeros((n, n))
    start = 0
    for size in sizes:
        weights_np = np.triu(rng.uniform(0.1, 1.0, (size, size)) * (rng.random((size, size)) < 0.3))
        weights_np += weights_np.T + np.eye(size, k=1) + np.eye(size, k=-1)
        np.fill_diagonal(weights_np, 0.0)
        part = slice(start, start + size)
        block_np[part, part] = np.diag(weights_np.sum(axis=1)) - weights_np
        start += size
    scale_np = rng.uniform(0.5, 2.0, n)
    block_np *= np.outer(scale_np, scale_np)
    if shared:
        direction_np = rng.normal(size=n)
        image_np = block_np @ direction_np
        block_np -= np.outer(image_np, image_np) / (direction_np @ image_np)
        block_np = 0.5 * (block_np + block_np.T)
    expected_np = np.linalg.pinv(block_np, rcond=1e-12, hermitian=True)
    calls: list[int] = []
    pinv = np.linalg.pinv

    def counted(*args: Any, **kwargs: Any) -> np.ndarray:
        calls.append(1)
        return pinv(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "pinv", counted)
    inverse_np = od.linalg._symmetric_inverse(block_np)
    assert len(calls) == by_eigenvectors
    size = np.abs(expected_np).max()
    assert np.allclose(inverse_np / size, expected_np / size, rtol=0.0, atol=1e-10)


def _mesh_pencil(
    mesh_wp: wp.Mesh,
) -> tuple[odt.BsrMatrix[wp.float64], wp.array[wp.float64], sp.csr_matrix, np.ndarray]:
    """Return a mesh's cotangent Laplacian and lumped mass, as ordito and as SciPy take them."""
    laplacian_wp = od.laplacian.cotmatrix(mesh_wp.points, mesh_wp.indices, dtype=wp.float64)
    mass_wp = od.laplacian.mass_matrix_entries(mesh_wp.points, mesh_wp.indices, dtype=wp.float64)
    return laplacian_wp, mass_wp, bsr_to_csr(laplacian_wp), mass_wp.numpy()


@pytest.mark.parity("eigsh", "scipy")
@pytest.mark.parametrize("mesh_name", MESHES)
def test_eigsh_matches_scipy_shift_invert(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A for the eigenvalues; Class B for the eigenvectors, equal after an orthogonal gauge.

    Against ``scipy.sparse.linalg.eigsh(L, k, M, sigma=0)`` (ARPACK's shift-invert Lanczos). An
    eigenvector is defined up to its sign, and a repeated eigenvalue's up to a rotation of its
    eigenspace: ``sphere_irregular`` is a round sphere, whose spectrum is near-degenerate in
    clusters of ``2 l + 1``. So the vectors are compared after the orthogonal Procrustes rotation
    taking one set onto the other, once the two are shown to span the same subspace (every
    singular value of ``X^T M V`` is 1). ``k = 9`` closes the ``l = 2`` cluster, so no cluster is
    split by the cut; ``saddle_graded``, the graded open disk, has simple eigenvalues.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    laplacian_wp, mass_wp, laplacian_sp, mass_np = _mesh_pencil(mesh_wp)
    k = 9
    values_sp, vectors_sp = spla.eigsh(laplacian_sp, k, sp.diags(mass_np), sigma=0.0)
    assert_nonconstant(values_sp, 1e-3)

    values_wp, vectors_wp = od.linalg.eigsh(laplacian_wp, k, mass_wp)

    assert vectors_wp.shape == (k, laplacian_sp.shape[0])
    assert np.allclose(values_wp.numpy(), values_sp, rtol=1e-5, atol=1e-5)
    overlap = vectors_wp.numpy() @ (mass_np[:, None] * vectors_sp)
    left, singular, right = np.linalg.svd(overlap)
    assert np.allclose(singular, 1.0, rtol=0.0, atol=1e-6)
    rotated_np = (left @ right).T @ vectors_wp.numpy()
    scale = np.abs(vectors_sp).max()
    assert np.allclose(rotated_np / scale, vectors_sp.T / scale, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("negate", "sigma", "with_mass"),
    [
        pytest.param(False, 0.0, False, id="nsd-identity-mass"),
        pytest.param(True, 0.0, True, id="psd-at-zero"),
        pytest.param(True, -0.5, True, id="psd-below-spectrum"),
        pytest.param(False, 0.25, True, id="nsd-above-spectrum"),
    ],
)
def test_eigsh_either_sign_and_shift_matches_scipy(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], negate: bool, sigma: float, with_mass: bool
) -> None:
    """
    Class A, against ``scipy.sparse.linalg.eigsh`` at the same shift, for both sign conventions.

    ``-L`` is positive semi-definite and ``L`` negative, so the shift lies below the spectrum for
    one and above it for the other, and the shift-invert factorization is moved off ``sigma`` to
    opposite sides. ``M=None`` is the standard problem, compared with SciPy's own ``M=None``.
    """
    _, mesh_wp = saddle_graded
    laplacian_wp, mass_wp, laplacian_sp, mass_np = _mesh_pencil(mesh_wp)
    if negate:
        laplacian_wp = od.array.bsr_with_values(
            laplacian_wp,
            wp.array(-laplacian_wp.values.numpy(), dtype=wp.float64, device=mesh_wp.device),
        )
        laplacian_sp = -laplacian_sp
    k = 6
    mass_sp = sp.diags(mass_np) if with_mass else None
    values_sp = spla.eigsh(laplacian_sp, k, mass_sp, sigma=sigma, return_eigenvectors=False)

    values_wp, vectors_wp = od.linalg.eigsh(
        laplacian_wp, k, mass_wp if with_mass else None, sigma, coordinates=mesh_wp.points
    )

    assert np.allclose(values_wp.numpy(), np.sort(values_sp), rtol=1e-5, atol=1e-5)
    weights_np = mass_np if with_mass else np.ones_like(mass_np)
    gram_np = vectors_wp.numpy() @ (weights_np[:, None] * vectors_wp.numpy().T)
    assert np.allclose(gram_np, np.eye(k), rtol=0.0, atol=1e-8)


def test_eigsh_whole_spectrum_matches_numpy(icosahedron: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A, against ``numpy.linalg.eigvalsh`` of ``M^-1/2 L M^-1/2``: ``k = n``, all of the space.

    The block cannot outgrow the space, so the first Rayleigh-Ritz pass over the random start
    block is already exact and every new direction is dropped as already spanned.
    """
    _, mesh_wp = icosahedron
    laplacian_wp, mass_wp, laplacian_sp, mass_np = _mesh_pencil(mesh_wp)
    n = laplacian_sp.shape[0]
    scale_np = 1.0 / np.sqrt(mass_np)
    values_np = np.linalg.eigvalsh(scale_np[:, None] * laplacian_sp.toarray() * scale_np[None, :])

    values_wp, vectors_wp = od.linalg.eigsh(laplacian_wp, n, mass_wp)

    assert np.allclose(values_wp.numpy(), values_np, rtol=1e-5, atol=1e-5)
    gram_np = vectors_wp.numpy() @ (mass_np[:, None] * vectors_wp.numpy().T)
    assert np.allclose(gram_np, np.eye(n), rtol=0.0, atol=1e-8)


def test_eigsh_is_reproducible_with_fixed_signs(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: two calls return identical arrays, the factor ordered or not.

    Every dense product is a fixed-order sum and the start block a fixed seed, so a call repeats
    to the bit; the sign probe makes a geometric ordering of the factor (which changes the solves'
    rounding, so the iterates' path) return the same vectors to the tolerance, signs included,
    rather than some of them negated.
    """
    _, mesh_wp = sphere_irregular
    laplacian_wp, mass_wp, _, _ = _mesh_pencil(mesh_wp)

    first_values, first_vectors = od.linalg.eigsh(laplacian_wp, 5, mass_wp)
    second_values, second_vectors = od.linalg.eigsh(laplacian_wp, 5, mass_wp)
    _, ordered_vectors = od.linalg.eigsh(laplacian_wp, 5, mass_wp, coordinates=mesh_wp.points)

    assert np.array_equal(first_values.numpy(), second_values.numpy())
    assert np.array_equal(first_vectors.numpy(), second_vectors.numpy())
    # Eigenvalue 0's vector is constant, so it pins no sign of interest; vectors 1-4 belong to
    # the near-degenerate l = 1 cluster, compared to the gauge alone. The sign test is the constant.
    assert np.allclose(ordered_vectors.numpy()[4], first_vectors.numpy()[4], rtol=0.0, atol=1e-6)


def test_eigsh_rejects_invalid_arguments(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """Not a library comparison: each guard raises on the argument it names, and only on it."""
    _, mesh_wp = saddle_graded
    laplacian_wp, mass_wp, _, mass_np = _mesh_pencil(mesh_wp)
    device = mesh_wp.device
    n = mass_np.size
    single_wp = od.laplacian.cotmatrix(mesh_wp.points, mesh_wp.indices)
    with pytest.raises(ValueError, match="square scalar float64"):
        # The wrong precision is the point: the guard is what stands between it and the solve.
        od.linalg.eigsh(single_wp, 3, mass_wp)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="mass must be an"):
        od.linalg.eigsh(laplacian_wp, 3, wp.array(mass_np[:-1], dtype=wp.float64, device=device))
    zeroed_np = mass_np.copy()
    zeroed_np[n // 2] = 0.0
    with pytest.raises(ValueError, match="mass must be positive"):
        od.linalg.eigsh(laplacian_wp, 3, wp.array(zeroed_np, dtype=wp.float64, device=device))
    for k in (0, n + 1):
        with pytest.raises(ValueError, match="outside"):
            od.linalg.eigsh(laplacian_wp, k, mass_wp)
    with pytest.raises(ValueError, match="tol"):
        od.linalg.eigsh(laplacian_wp, 3, mass_wp, tol=0.0)
    with pytest.raises(ValueError, match="maxiter"):
        od.linalg.eigsh(laplacian_wp, 3, mass_wp, maxiter=0)


def test_eigsh_converges_on_repeated_eigenvalues_at_a_tight_tolerance(
    icosphere: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A against ``scipy.sparse.linalg.eigsh``: a sphere's repeated eigenvalues, no warning.

    Once most pairs have converged the search directions are nearly spanned by the block. Taken
    through one Gram matrix, their rounding lands in the pairs already found: with the second
    orthonormalization of ``_BlockEigensolver._rayleigh_ritz`` removed this call runs out of
    iterations and warns.
    """
    _, mesh_wp = icosphere
    laplacian_wp, mass_wp, laplacian_sp, mass_np = _mesh_pencil(mesh_wp)
    values_sp = spla.eigsh(
        laplacian_sp, 10, sp.diags(mass_np), sigma=-1e-6, return_eigenvectors=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        values_wp, _ = od.linalg.eigsh(laplacian_wp, 10, mass_wp, tol=1e-11)
    assert np.allclose(values_wp.numpy(), np.sort(values_sp), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize(
    ("copies", "from_basis"),
    [pytest.param(1, True, id="one-body"), pytest.param(9, False, id="nine-equal-bodies")],
)
def test_eigsh_misses_no_copy_of_a_repeated_eigenvalue(
    device: str, copies: int, from_basis: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A against ``scipy.linalg.eigh`` of one body, each eigenvalue taken once a body.

    A Krylov basis grown from 8 vectors holds 8 copies of an eigenvalue: over nine equal
    ellipsoids its 12 pairs all pass ``tol`` with the ninth copy of the first eigenvalue missing,
    and without the check of ``_BlockEigensolver.from_krylov_basis`` the call returns the second
    one's in its place, 0.8 of its size away. With it the call goes on to the block iteration. One
    body alone keeps the basis's pairs.
    """
    vertices, faces = od.creation.icosphere(subdivisions=3, device=device)
    body_np = vertices.numpy() * np.array([1.0, 1.31, 1.77], dtype=np.float32)
    n = body_np.shape[0]
    faces_np = np.concatenate([faces.numpy() + n * body for body in range(copies)])
    points = wp.array(np.tile(body_np, (copies, 1)), dtype=wp.vec3, device=device)
    indices = wp.array(faces_np, dtype=wp.int32, device=device)
    laplacian_wp = od.laplacian.cotmatrix(points, indices, dtype=wp.float64)
    mass_wp = od.laplacian.mass_matrix_entries(points, indices, dtype=wp.float64)
    one_np = bsr_to_csr(laplacian_wp)[:n, :n].toarray()
    values_sp = np.repeat(sla.eigh(one_np, np.diag(mass_wp.numpy()[:n]), eigvals_only=True), copies)
    values_sp = np.sort(values_sp)[-12:]
    assert_nonconstant(values_sp, 1e-3)

    settled: list[bool] = []
    solver = od.linalg._BlockEigensolver
    take_basis = solver.from_krylov_basis

    def noted(self: Any, tol: float, due: int, most: int) -> bool:
        settled.append(take_basis(self, tol, due, most))
        return settled[-1]

    monkeypatch.setattr(solver, "from_krylov_basis", noted)
    values_wp, _ = od.linalg.eigsh(laplacian_wp, 12, mass_wp, 1.0)
    assert settled == [from_basis]
    assert np.allclose(values_wp.numpy(), values_sp, rtol=1e-5, atol=1e-5)


def test_eigsh_refuses_a_shift_inside_the_spectrum(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: a shift between two eigenvalues leaves ``L - sigma M`` indefinite.

    The midpoint of the second and third eigenvalues (SciPy's, so the shift is certainly inside)
    can be factored at no offset on either side, so the call raises rather than iterate.
    """
    _, mesh_wp = saddle_graded
    laplacian_wp, mass_wp, laplacian_sp, mass_np = _mesh_pencil(mesh_wp)
    values_sp = spla.eigsh(laplacian_sp, 3, sp.diags(mass_np), sigma=0.0, return_eigenvectors=False)
    inside = float(np.sort(values_sp)[:2].mean())
    with pytest.raises(od.cholesky.NotPositiveDefiniteError, match="inside the spectrum"):
        od.linalg.eigsh(laplacian_wp, 3, mass_wp, inside)


def test_eigsh_warns_when_out_of_iterations(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: one iteration cannot reach ``tol``, and the call says so.

    The pairs are still returned, ``M``-orthonormal, as the last Rayleigh-Ritz step left them.
    """
    _, mesh_wp = saddle_graded
    laplacian_wp, mass_wp, _, mass_np = _mesh_pencil(mesh_wp)
    with pytest.warns(RuntimeWarning, match="did not reach tol"):
        _, vectors_wp = od.linalg.eigsh(laplacian_wp, 6, mass_wp, tol=1e-14, maxiter=1)
    gram_np = vectors_wp.numpy() @ (mass_np[:, None] * vectors_wp.numpy().T)
    assert np.allclose(gram_np, np.eye(6), rtol=0.0, atol=1e-8)


def test_eigsh_converges_when_every_wanted_eigenvalue_is_zero(
    sphere_irregular_hollow: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: two components' two zero modes converge, without a warning.

    Every wanted eigenvalue is zero, so the wanted pairs' own ``||A x|| + |lambda| ||M x||`` is
    rounding; the stopping scale is the block's, whose guard vectors carry the next eigenvalues.
    The returned vectors span the two components' indicators: each is constant on each component.
    """
    _, mesh_wp = sphere_irregular_hollow
    laplacian_wp, mass_wp, laplacian_sp, _ = _mesh_pencil(mesh_wp)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        values_wp, vectors_wp = od.linalg.eigsh(laplacian_wp, 2, mass_wp)
    scale = abs(laplacian_sp.diagonal()).max()
    assert np.abs(values_wp.numpy()).max() < 1e-10 * scale
    _, labels_np = sp.csgraph.connected_components(laplacian_sp)
    for vector_np in vectors_wp.numpy():
        for label in (0, 1):
            assert np.ptp(vector_np[labels_np == label]) < 1e-6 * np.abs(vector_np).max()


def _dense_solves(size: int) -> tuple[odt.Kernel, type, type]:
    # A kernel only to reach the two solvers of ``size``, and its matrix and vector types.
    solve_by_pivots, solve_by_reflections, matrix_type, vector_type = {
        5: (
            kernel_linalg.solve_by_pivots_5,
            kernel_linalg.solve_by_reflections_5,
            kernel_linalg.mat55d,
            kernel_linalg.vec5d,
        ),
        6: (
            kernel_linalg.solve_by_pivots_6,
            kernel_linalg.solve_by_reflections_6,
            kernel_linalg.mat66d,
            kernel_linalg.vec6d,
        ),
    }[size]

    def solves(
        matrices: wp.array[Any],
        rhs: wp.array[Any],
        out_by_pivots: wp.array[Any],
        out_by_reflections: wp.array[Any],
        out_pivots_ok: wp.array[wp.bool],
        out_reflections_ok: wp.array[wp.bool],
    ) -> None:
        i = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]
        matrix = matrices[i]
        right = rhs[i]
        by_pivots, pivots_ok = solve_by_pivots(matrix, right)
        by_reflections, reflections_ok = solve_by_reflections(matrix, right)
        out_by_pivots[i] = by_pivots  # pyright: ignore[reportIndexIssue]
        out_by_reflections[i] = by_reflections  # pyright: ignore[reportIndexIssue]
        out_pivots_ok[i] = pivots_ok  # pyright: ignore[reportIndexIssue]
        out_reflections_ok[i] = reflections_ok  # pyright: ignore[reportIndexIssue]

    solves.__annotations__["matrices"] = wp.array(dtype=matrix_type)
    for name in ("rhs", "out_by_pivots", "out_by_reflections"):
        solves.__annotations__[name] = wp.array(dtype=vector_type)
    return wp.kernel(solves, name=f"dense_solves_{size}", module="unique"), matrix_type, vector_type


@pytest.mark.parametrize("size", [5, 6])
def test_dense_solves_match_numpy(device: str, size: int) -> None:
    """
    Class A: the kernels' small symmetric solves against ``numpy.linalg.solve``.

    Normal matrices of random designs, some with two nearly equal columns, which the solve by
    pivots must decline and the one by reflections still take, and some with two equal ones, which
    both must decline. Handing both solvers the one matrix also shows that neither writes to its
    caller's.
    """
    rng = np.random.default_rng(3)
    n = 300
    design = rng.uniform(-1.0, 1.0, size=(n, 20, size))
    design[100:200, :, 3] = design[100:200, :, 1] + 1e-5 * design[100:200, :, 3]
    design[200:, :, 3] = design[200:, :, 1]
    # Halves, whose products and sums are exact, so that the equal columns stay equal.
    design[200:] = np.rint(4.0 * design[200:]) / 4.0
    matrices = design.transpose(0, 2, 1) @ design
    rhs = rng.normal(size=(n, size))
    kernel, matrix_type, vector_type = _dense_solves(size)
    by_pivots_wp = wp.empty(n, dtype=vector_type, device=device)
    by_reflections_wp = wp.empty(n, dtype=vector_type, device=device)
    pivots_ok_wp = wp.empty(n, dtype=wp.bool, device=device)
    reflections_ok_wp = wp.empty(n, dtype=wp.bool, device=device)
    wp.launch(
        kernel,
        dim=n,
        inputs=[
            wp.array(matrices, dtype=matrix_type, device=device),
            wp.array(rhs, dtype=vector_type, device=device),
        ],
        outputs=[by_pivots_wp, by_reflections_wp, pivots_ok_wp, reflections_ok_wp],
        device=device,
    )
    assert np.array_equal(pivots_ok_wp.numpy(), np.arange(n) < 100)
    assert np.array_equal(reflections_ok_wp.numpy(), np.arange(n) < 200)
    reference = np.linalg.solve(matrices[:200], rhs[:200, :, None])[..., 0]
    assert np.allclose(by_pivots_wp.numpy()[:100], reference[:100], rtol=1e-9, atol=1e-9)
    assert np.allclose(by_reflections_wp.numpy()[:200], reference, rtol=1e-4, atol=1e-9)
