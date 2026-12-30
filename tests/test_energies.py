"""
Regression tests for ``ordito.energies``: the quadratic forms assembled from a Laplacian.

Every comparison here is against libigl, which is the only reference that exposes these operators at
all -- ``harmonic_integrated_from_laplacian_and_mass``, ``hessian_energy``,
``curved_hessian_energy``, the Crouzeix-Raviart pair and ``lscm``'s ``Q``. Mirrors the module's
source order: k-harmonic, the two Hessian energies, the Crouzeix-Raviart pair, the LSCM operators.

``vector_area_matrix`` is compared with ``igl.vector_area_matrix`` directly.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any, Literal

import igl
import numpy as np
import pytest
import pytorch3d.loss as p3d_loss
import scipy.sparse as sp
import trimesh as tm
import warp as wp

import ordito as od
import ordito.typing as odt
from ordito._common import scan_count_checked
from ordito.kernels import array as kernel_array
from tests.comparisons import sparse_allclose
from tests.conftest import BOUNDARY_MESHES, MESHES
from tests.conversions import (
    bsr_to_csr,
    mesh_igl,
    numpy_to_warp,
    scipy_to_bsr,
    trimesh_to_pytorch3d,
    warp_empty,
)


@pytest.mark.parametrize("target_length", [0.0, 0.3])
@pytest.mark.parity("edge_length_loss", "pytorch3d")
def test_edge_length_loss_matches_pytorch3d(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], target_length: float
) -> None:
    """
    Class A: ``mesh_edge_loss`` at two resting lengths, one of them non-zero.

    Both points matter. At ``target_length = 0.0`` the loss is the mean squared edge length and a
    sign error in the deviation would be invisible; at 0.3 the two sides are 240x smaller and only
    agree if the subtraction happens before the squaring. Measured 0.0899725 against pytorch3d's
    0.0899726 and 3.73347e-04 against 3.73347e-04 over 480 unique edges.

    pytorch3d's per-mesh ``1 / E`` weighting collapses to a plain mean for a single mesh, which is
    ordito's only case -- so this is a direct comparison rather than a class-B one.
    """
    mesh_tm, mesh_wp = sphere_irregular
    loss_p3d = float(
        p3d_loss.mesh_edge_loss(trimesh_to_pytorch3d(mesh_tm), target_length=target_length)
    )
    loss_wp = od.energies.edge_length_loss(
        mesh_wp.points, mesh_wp.indices, target_length=target_length
    )

    assert loss_p3d > 1e-6
    assert np.allclose(loss_wp, loss_p3d, rtol=1e-5, atol=0.0)


@pytest.mark.parametrize("mesh_name", [*MESHES, "mobius", "boy_surface"])
@pytest.mark.parity("normal_consistency_loss", "pytorch3d")
def test_normal_consistency_loss_matches_pytorch3d(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A: ``mesh_normal_consistency``'s per-pair mean, on oriented and non-orientable meshes.

    The reference orients every pair by the shared edge, ``(v1 - v0) x (apex - v0)`` per face, and
    so does ordito; ``mobius`` and ``boy_surface`` have no consistent winding at all, so a pair
    oriented by the faces' windings instead would read some seams as folds there (the old dihedral
    form read 0.0062 against 0.0232 on ``mobius``).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    loss_p3d = float(p3d_loss.mesh_normal_consistency(trimesh_to_pytorch3d(mesh_tm)))
    loss_wp = od.energies.normal_consistency_loss(mesh_wp.points, mesh_wp.indices)

    assert loss_p3d > 1e-6
    assert np.allclose(loss_wp, loss_p3d, rtol=1e-5, atol=0.0)


@pytest.mark.parity("normal_consistency_loss", "pytorch3d")
def test_normal_consistency_loss_matches_pytorch3d_on_flips_and_fans(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], device: str
) -> None:
    """
    Class A on the two inputs a winding-oriented, one-pair-per-edge form gets wrong.

    ``sphere_irregular`` with every seventh face flipped: the reference is winding-free, so its
    loss equals the unflipped mesh's, and so must ordito's (a face-winding dihedral read 0.581
    against 0.166 here). Three faces on one edge: the reference counts all ``C(3, 2) = 3`` pairs
    and reports 0.777, where a pairing that kept only two-face edges would report no pair at all.
    """
    mesh_tm, _mesh_wp = sphere_irregular
    flipped_np = np.asarray(mesh_tm.faces).copy()
    flipped_np[::7] = flipped_np[::7, ::-1]
    flipped_tm = tm.Trimesh(mesh_tm.vertices, flipped_np, process=False)
    assert not flipped_tm.is_winding_consistent
    flipped_p3d = float(p3d_loss.mesh_normal_consistency(trimesh_to_pytorch3d(flipped_tm)))
    loss_p3d = float(p3d_loss.mesh_normal_consistency(trimesh_to_pytorch3d(mesh_tm)))
    flipped_vertices_wp, flipped_faces_wp = numpy_to_warp(mesh_tm.vertices, flipped_np, device)
    flipped_wp = od.energies.normal_consistency_loss(flipped_vertices_wp, flipped_faces_wp)

    assert np.allclose(flipped_p3d, loss_p3d, rtol=1e-5, atol=0.0)
    assert np.allclose(flipped_wp, flipped_p3d, rtol=1e-5, atol=0.0)

    vertices_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.3], [0.0, 0.2, 1.0]],
        dtype=np.float64,
    )
    faces_np = np.array([[0, 1, 2], [1, 0, 3], [1, 0, 4]], dtype=np.int64)
    fan_p3d = float(
        p3d_loss.mesh_normal_consistency(
            trimesh_to_pytorch3d(tm.Trimesh(vertices_np, faces_np, process=False))
        )
    )
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    fan_wp = od.energies.normal_consistency_loss(vertices_wp, faces_wp)

    assert np.allclose(fan_p3d, 0.777404, rtol=1e-4, atol=0.0)
    assert np.allclose(fan_wp, fan_p3d, rtol=1e-5, atol=0.0)

    # One face has no pair to average: the reference reports 0.0 rather than a division by zero.
    lone_tm = tm.Trimesh(vertices_np[:3], faces_np[:1], process=False)
    lone_p3d = float(p3d_loss.mesh_normal_consistency(trimesh_to_pytorch3d(lone_tm)))
    lone_vertices_wp, lone_faces_wp = numpy_to_warp(vertices_np[:3], faces_np[:1], device)
    assert lone_p3d == 0.0
    assert od.energies.normal_consistency_loss(lone_vertices_wp, lone_faces_wp) == lone_p3d


@pytest.mark.parametrize(
    ("method", "mesh_name"),
    [
        ("uniform", "sphere_irregular"),
        ("cot", "sphere_irregular"),
        ("cotcurv", "sphere_well_shaped"),
    ],
)
@pytest.mark.parity("laplacian_smoothing_loss", "pytorch3d")
def test_laplacian_smoothing_loss_matches_pytorch3d(
    request: pytest.FixtureRequest, method: Literal["uniform", "cot", "cotcurv"], mesh_name: str
) -> None:
    """
    Class B: all three of ``mesh_laplacian_smoothing``'s methods, each under its own rescaling.

    The three are three different quantities and not a tuning knob, which is what makes the
    parametrize worth having: measured **0.14793 / 0.02894** on ``sphere_irregular`` and
    **0.27200** on ``sphere_well_shaped``, so a branch answering with the wrong normalization
    cannot pass. Agreement 1.6e-07 / 4.0e-07 / 7.0e-08 relative. ``cotcurv`` divides by
    pytorch3d's vertex areas, which it forms by Heron's formula in ``float32``: on
    ``sphere_irregular``'s needles those are 3.9e-05 off (the loss 2.0e-05), so that method runs
    on the needle-free fixture; ``cot`` normalizes by the row sum, where the area cancels.

    Class B rather than A because the reference reads a cotangent Laplacian whose off-diagonal is
    twice ordito's half-cotangent table and whose diagonal is identically zero; the two ratios
    ``(L v) / rowsum`` and ``(L v) / (6 M)`` are invariant to that factor, which is the named
    transform and is why the wrapper can assemble from ordito's own ``cotmatrix``.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    loss_p3d = float(
        p3d_loss.mesh_laplacian_smoothing(trimesh_to_pytorch3d(mesh_tm), method=method)
    )
    loss_wp = od.energies.laplacian_smoothing_loss(mesh_wp.points, mesh_wp.indices, method)

    assert loss_p3d > 1e-3
    assert np.allclose(loss_wp, loss_p3d, rtol=1e-5, atol=0.0)


@pytest.mark.parametrize("method", ["uniform", "cot"])
def test_laplacian_smoothing_loss_on_a_hub_matches_its_definition(
    device: str, method: Literal["uniform", "cot"]
) -> None:
    """
    Class B: the residual on a cone whose two hub rows are long, against igl's operators.

    A cone of 1 100 sections has an apex and a base centre past
    ``kernels/array.CSR_LONG_ROW_ENTRIES``, so on CUDA each hub's row is walked by a warp: the
    stored umbrella row in the fused sum (``kernels/energies.smoothing_norm_term``), the cotangent
    row written and read back in ``laplacian_smoothing_cot_norms``. The reference is the residual's
    definition in ``float64``, averaged: ``uniform`` the neighbour mean less the vertex, from
    ``igl.adjacency_matrix``; ``cot`` ``(L v)_i / s_i`` with ``s_i`` the negated diagonal of
    ``igl.cotmatrix`` (the existing pytorch3d test's transform: its Laplacian is twice igl's, and
    the ratio cancels it). pytorch3d itself reads ``cot`` ``4.5e-5`` off here on both devices, its
    ``float32`` sums on a loss of ``9e-4``; ``cotcurv`` is left out for the same floor in ordito's
    own ``float32`` row (``4e-5`` on the CPU's serial walk). The cone sits off the origin, where
    the undefined-averaging fallback ``-v_i`` is not the hub's residual: a ``cot`` diagonal or
    accumulator summed by one lane moves the loss by about 50 %.
    """
    mesh_tm = tm.creation.cone(radius=1.0, height=1.0, sections=1100)
    offset_np = np.array([0.3, -0.2, 0.5])
    vertices_np = (mesh_tm.vertices + offset_np).astype(np.float32).astype(np.float64)
    faces_np = np.asarray(mesh_tm.faces)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    if method == "uniform":
        adjacency_igl = igl.adjacency_matrix(faces_np).tocsr().astype(np.float64)
        degrees_np = np.diff(adjacency_igl.indptr)
        residuals_np = (adjacency_igl @ vertices_np) / degrees_np[:, None] - vertices_np
    else:
        laplacian_igl = igl.cotmatrix(vertices_np, faces_np).tocsr()
        degrees_np = np.diff(laplacian_igl.indptr) - 1
        row_sums_np = -np.asarray(laplacian_igl.diagonal())
        assert (row_sums_np > 0.0).all()
        residuals_np = (laplacian_igl @ vertices_np) / row_sums_np[:, None]
    # Non-vacuity: the apex and the base centre are long rows.
    assert (degrees_np >= int(kernel_array.CSR_LONG_ROW_ENTRIES)).sum() == 2
    loss_np = float(np.linalg.norm(residuals_np, axis=1).mean())

    loss_wp = od.energies.laplacian_smoothing_loss(vertices_wp, faces_wp, method)
    assert np.allclose(loss_wp, loss_np, rtol=1e-5, atol=0.0)


def test_laplacian_smoothing_loss_methods_are_three_quantities(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: the three methods are far apart, an empty mesh is 0.0, bad input raises.

    Not a parity assert -- the reference comparison above carries the oracle. This is the guard
    that keeps the parametrized test above non-vacuous: if two methods ever collapsed onto one
    answer, that test would still pass on the wrong branch. ``curvature.mean_curvature`` is the
    ``cotcurv`` variant's per-vertex sibling and is the reason it is an order of magnitude larger:
    it carries units of one over length where the other two are lengths.
    """
    mesh_tm, mesh_wp = sphere_irregular
    del mesh_tm
    losses = [
        od.energies.laplacian_smoothing_loss(mesh_wp.points, mesh_wp.indices, method)
        for method in ("uniform", "cot", "cotcurv")
    ]
    assert losses[0] > losses[1] > 0.0
    assert losses[2] > 5.0 * losses[0]
    assert all(abs(a - b) > 1e-3 for a, b in itertools.pairwise(losses))

    empty_vertices_wp = wp.zeros(0, dtype=wp.vec3, device=mesh_wp.points.device)
    empty_faces_wp = wp.zeros(0, dtype=wp.int32, device=mesh_wp.points.device)
    assert od.energies.laplacian_smoothing_loss(empty_vertices_wp, empty_faces_wp) == 0.0
    assert od.energies.edge_length_loss(empty_vertices_wp, empty_faces_wp) == 0.0
    assert od.energies.normal_consistency_loss(empty_vertices_wp, empty_faces_wp) == 0.0
    with pytest.raises(ValueError, match="method must be"):
        od.energies.laplacian_smoothing_loss(
            mesh_wp.points,
            mesh_wp.indices,
            "cotan",  # pyright: ignore[reportArgumentType]  # the off-menu value under test
        )
    # Each method refuses the pattern of the other operator.
    for method, right in _METHOD_OPERATORS[:2]:
        wrong: _OperatorName = (
            "cotmatrix" if right == "laplacian_directed" else "laplacian_directed"
        )
        with pytest.raises(ValueError, match="pattern was built for"):
            od.energies.laplacian_smoothing_loss(
                mesh_wp.points,
                mesh_wp.indices,
                method,
                pattern=od.laplacian.mesh_operator_pattern(
                    mesh_wp.indices, mesh_wp.points.size, operator=wrong
                ),
            )


_OperatorName = Literal["cotmatrix", "laplacian_directed"]
_METHOD_OPERATORS: tuple[tuple[Literal["uniform", "cot", "cotcurv"], _OperatorName], ...] = (
    ("uniform", "laplacian_directed"),
    ("cot", "cotmatrix"),
    ("cotcurv", "cotmatrix"),
)


def _pattern_of(operator: _OperatorName) -> Callable[[od.Trimesh], dict[str, object]]:
    """Return the ``pattern=`` keyword of ``operator`` on a mesh, built when called."""
    return lambda mesh: {
        "pattern": od.laplacian.mesh_operator_pattern(
            mesh.faces, mesh.n_vertices, operator=operator
        )
    }


_LOSS_SHORTCUTS: dict[
    str, tuple[str, dict[str, object], Callable[[od.Trimesh], dict[str, object]]]
] = {
    "edge_length_loss-unique_edges": (
        "edge_length_loss",
        {"target_length": 0.3},
        lambda mesh: {"unique_edges": mesh.edges_unique},
    ),
    "normal_consistency_loss-sorted_edge_keys": (
        "normal_consistency_loss",
        {},
        lambda mesh: {"sorted_edge_keys": od.adjacency.sorted_face_edge_keys(mesh.faces)},
    ),
    **{
        f"laplacian_smoothing_loss-{method}-pattern": (
            "laplacian_smoothing_loss",
            {"method": method},
            _pattern_of(operator),
        )
        for method, operator in _METHOD_OPERATORS
    },
}


@pytest.mark.parametrize("case", list(_LOSS_SHORTCUTS))
def test_loss_shortcut_keywords_change_no_answer(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], case: str
) -> None:
    """
    Ordito against ordito: each precomputed-input keyword only spares a sort; the loss is unchanged.

    ``unique_edges=`` and ``sorted_edge_keys=`` spare the edge sort, ``pattern=`` the operator's;
    each Laplacian method takes the pattern of the operator it assembles (the other is refused in
    ``test_laplacian_smoothing_loss_methods_are_three_quantities``). Equality is bit for bit.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    function, options, shortcut = _LOSS_SHORTCUTS[case]
    loss = getattr(od.energies, function)
    plain = loss(mesh.vertices, mesh.faces, **options)
    given = loss(mesh.vertices, mesh.faces, **options, **shortcut(mesh))
    assert plain > 0.0
    assert given == plain


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
@pytest.mark.parity("k_harmonic", "igl")
def test_k_harmonic_matches_igl(request: pytest.FixtureRequest, mesh_name: str, k: int) -> None:
    """
    Class A: identical Laplacian and mass on both sides isolate the k-harmonic composition.

    igl's cotangent Laplacian and barycentric mass diagonal are handed to
    ``igl.harmonic_integrated_from_laplacian_and_mass`` and (uploaded unchanged) to
    ``k_harmonic``; the assembled ``Q`` must then agree to assembly rounding at every
    power, including the ``k == 3`` case whose entries igl itself flags as not numerically robust.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.ascontiguousarray(mesh_tm.faces, dtype=np.int64)

    laplacian_igl = igl.cotmatrix(vertices_np, faces_np)
    mass_igl = igl.massmatrix(vertices_np, faces_np, igl.MASSMATRIX_TYPE_BARYCENTRIC)
    q_igl = igl.harmonic_integrated_from_laplacian_and_mass(laplacian_igl, mass_igl, k)

    laplacian_wp = scipy_to_bsr(laplacian_igl, mesh_wp.device)
    mass_wp = wp.array(mass_igl.diagonal(), dtype=wp.float64, device=mesh_wp.device)
    q_wp = bsr_to_csr(od.energies.k_harmonic(laplacian_wp, mass_wp, k=k))

    scale = abs(q_igl).max()
    assert sparse_allclose(q_wp, q_igl, rtol=1e-9, atol=1e-9 * scale)


@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
def test_k_harmonic_identity_mass_and_power_guard(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    With ``mass=None`` the operator is the plain power ``(-L)^k``, the ``tutte`` flavor.

    Checked against scipy's own sparse product; ``k < 1`` must raise.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.ascontiguousarray(mesh_tm.faces, dtype=np.int64)

    laplacian_igl = igl.cotmatrix(vertices_np, faces_np).tocsr()
    laplacian_wp = scipy_to_bsr(laplacian_igl, mesh_wp.device)
    q_wp = bsr_to_csr(od.energies.k_harmonic(laplacian_wp, k=2))
    q_sp = laplacian_igl @ laplacian_igl
    assert sparse_allclose(q_wp, q_sp, rtol=1e-9, atol=1e-9 * abs(q_sp).max())

    with pytest.raises(ValueError, match="k must be >= 1"):
        od.energies.k_harmonic(laplacian_wp, k=0)

    # A mass of another precision than ``L`` is converted to ``L``'s first: a ``float32`` lumped
    # mass gives the ``float64`` mass's operator to the mass's own rounding.
    mass_np = igl.massmatrix(vertices_np, faces_np, igl.MASSMATRIX_TYPE_BARYCENTRIC).diagonal()
    q_f64_wp = bsr_to_csr(
        od.energies.k_harmonic(
            laplacian_wp, wp.array(mass_np, dtype=wp.float64, device=mesh_wp.device), k=2
        )
    )
    q_f32_wp = bsr_to_csr(
        od.energies.k_harmonic(
            laplacian_wp, wp.array(mass_np, dtype=wp.float32, device=mesh_wp.device), k=2
        )
    )
    assert q_f32_wp.dtype == np.float64
    scale = abs(q_f64_wp).max()
    assert sparse_allclose(q_f32_wp, q_f64_wp, rtol=1e-6, atol=1e-6 * scale)


def _rows_test_mesh(
    request: pytest.FixtureRequest, mesh_name: str, device: str
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """Return a fixture's mesh, or for ``"hub"`` a double cone whose apexes meet 1 500 vertices."""
    if mesh_name != "hub":
        _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
        return mesh_wp.points, mesh_wp.indices
    rim_np = np.arange(1500)
    next_np = np.roll(rim_np, -1)
    angles_np = 2 * np.pi * rim_np / rim_np.size
    vertices_np = np.stack([np.cos(angles_np), np.sin(angles_np), 0 * angles_np], axis=1)
    return numpy_to_warp(
        np.concatenate([vertices_np, [[0.0, 0.0, 0.3], [0.0, 0.0, -0.3]]]),
        np.concatenate(
            [
                np.stack([rim_np, next_np, np.full(1500, 1500)], axis=1),
                np.stack([next_np, rim_np, np.full(1500, 1501)], axis=1),
            ]
        ),
        device,
    )


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64])
@pytest.mark.parametrize("mesh_name", ["saddle_graded", "sphere_irregular", "hub"])
def test_k_harmonic_rows_match_the_triplets(
    request: pytest.FixtureRequest,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
    mesh_name: str,
    dtype: type,
) -> None:
    """
    Ordito against ordito: a power summed a row a thread is the one summed off sorted triplets.

    The triplets carry the oracle (igl's operator, above). At ``k == 2`` both sum an entry's
    contributions in one order and the Laplacian is symmetric to the last bit, so the entries are
    compared exactly; the third power is symmetric to rounding only. A few masses are zero, whose
    rows must contribute nothing, and the hub's apex row goes back to the triplets.
    """
    vertices_wp, faces_wp = _rows_test_mesh(request, mesh_name, device)
    laplacian = od.laplacian.cotmatrix(vertices_wp, faces_wp, dtype=dtype)
    mass_np = od.laplacian.mass_matrix_entries(vertices_wp, faces_wp, dtype=dtype).numpy()
    mass_np[::97] = 0.0
    mass = wp.array(mass_np, dtype=dtype, device=device)
    monkeypatch.setattr(od._common, "_wide_rows_pay", lambda *_: True)
    formed: list[bool] = []
    by_rows = od.energies.summed_rows

    def recording(*args: Any) -> Any:
        product = by_rows(*args)
        formed.append(product is not None)
        return product

    monkeypatch.setattr(od.energies, "summed_rows", recording)
    for k in (2, 3):
        monkeypatch.setattr(od.energies, "_SANDWICH_ROWS_FROM", 0)
        rows = bsr_to_csr(od.energies.k_harmonic(laplacian, mass, k=k))
        monkeypatch.setattr(od.energies, "_SANDWICH_ROWS_FROM", 1 << 30)
        triplets = bsr_to_csr(od.energies.k_harmonic(laplacian, mass, k=k))
        assert np.array_equal(rows.indptr, triplets.indptr)
        assert np.array_equal(rows.indices, triplets.indices)
        if k == 2:
            assert np.array_equal(rows.data, triplets.data)
        else:
            atol = 8 * np.finfo(rows.dtype).eps * np.abs(triplets.data).max()
            assert np.allclose(rows.data, triplets.data, rtol=0.0, atol=atol)
    assert formed == [mesh_name != "hub"] * 3


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64])
@pytest.mark.parametrize("mesh_name", ["saddle_graded", "sphere_irregular", "hub"])
@pytest.mark.parametrize("function", ["hessian_energy", "curved_hessian_energy"])
def test_hessian_energy_rows_match_the_keyed_pattern(
    request: pytest.FixtureRequest,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
    mesh_name: str,
    dtype: type,
    function: str,
) -> None:
    """
    Ordito against ordito: the energy summed a row a thread is the one formed an entry a thread.

    The entry pass carries the oracle (igl's operators, below), and the two agree to rounding. Both
    forms of ``hessian_energy`` sum an entry's vertices in one order, so that operator is symmetric
    to the last bit. The hubs' rows go back to the keys.
    """
    vertices_wp, faces_wp = _rows_test_mesh(request, mesh_name, device)
    monkeypatch.setattr(od._common, "_wide_rows_pay", lambda *_: True)
    formed: list[bool] = []
    by_rows = od.energies.summed_rows

    def recording(*args: Any) -> Any:
        product = by_rows(*args)
        formed.append(product is not None)
        return product

    monkeypatch.setattr(od.energies, "summed_rows", recording)
    monkeypatch.setattr(od.energies, "_SANDWICH_ROWS_FROM", 0)
    rows = bsr_to_csr(getattr(od.energies, function)(vertices_wp, faces_wp, dtype))
    assert formed == [mesh_name != "hub"]
    monkeypatch.setattr(od.energies, "_SANDWICH_ROWS_FROM", 1 << 30)
    entries = bsr_to_csr(getattr(od.energies, function)(vertices_wp, faces_wp, dtype))
    assert np.array_equal(rows.indptr, entries.indptr)
    assert np.array_equal(rows.indices, entries.indices)
    atol = 8 * np.finfo(rows.dtype).eps * np.abs(entries.data).max()
    assert np.allclose(rows.data, entries.data, rtol=0.0, atol=atol)
    if function == "hessian_energy":
        assert np.array_equal(rows.data, rows.T.tocsr().sorted_indices().data)


_HESSIAN_ENERGIES = {
    "hessian_energy": (od.energies.hessian_energy, igl.hessian_energy),
    "curved_hessian_energy": (od.energies.curved_hessian_energy, igl.curved_hessian_energy),
}


@pytest.mark.parametrize(
    ("energy", "mesh_name"),
    [
        *(("hessian_energy", name) for name in ("sphere_irregular", "saddle_graded")),
        *(("curved_hessian_energy", name) for name in ("saddle_graded", "torus_irregular")),
    ],
)
@pytest.mark.parity("hessian_energy", "igl")
@pytest.mark.parity("curved_hessian_energy", "igl")
def test_hessian_energies_match_igl(
    request: pytest.FixtureRequest, energy: str, mesh_name: str
) -> None:
    """
    Class A on the assembled ``(n_vertices, n_vertices)`` matrix, for both Hessian energies.

    igl is handed the float32-rounded vertices ordito actually computes from, so the comparison
    isolates the operator assembly (the two-ring contraction, the Voronoi mass, the boundary
    kill) from input precision; entries scale as the inverse fourth power of the mesh size, which
    would otherwise let vertex rounding dominate the tolerance. The open fixtures are the ones
    that exercise the killed boundary degrees of freedom.

    ``curved_hessian_energy``'s per-face contraction of ``D^T Mi (L + K) Mi D`` must agree with
    igl's chained sparse products. ordito numbers and orients its unique edges differently from
    ``igl::orient_halfedges`` (min-vertex-first instead of first-occurrence-first), and the
    agreement here is what shows the energy is invariant to that gauge. ``torus`` is the
    curvature-rich closed case where the ``K`` correction actually contributes. Its closed arm
    also checks, as an invariant rather than a comparison, that constants have zero curved energy:
    every Crouzeix-Raviart gradient row sums to zero by construction.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = np.ascontiguousarray(mesh_wp.points.numpy(), dtype=np.float64)
    faces_np = np.ascontiguousarray(mesh_wp.indices.numpy().reshape(-1, 3), dtype=np.int64)
    energy_od, energy_igl = _HESSIAN_ENERGIES[energy]

    q_igl = energy_igl(vertices_np, faces_np)
    q_wp = bsr_to_csr(energy_od(mesh_wp.points, mesh_wp.indices))

    scale = abs(q_igl).max()
    assert scale > 0.0
    assert sparse_allclose(q_wp, q_igl, rtol=1e-7, atol=1e-7 * scale)
    if energy == "curved_hessian_energy" and mesh_tm.is_watertight:
        assert np.abs(q_wp @ np.ones(q_wp.shape[0])).max() < 1e-9 * abs(q_wp).max()


def test_hessian_energy_annihilates_linear_fields_where_biharmonic_does_not(device: str) -> None:
    """
    The natural-boundary property the energy exists for, checked without igl.

    On a **flat** open mesh every affine field ``a + b.x`` has zero Hessian, so it must be exactly
    in the energy's null space — while the clamped biharmonic operator (``k_harmonic`` at
    ``k == 2``) penalizes the same fields at the boundary, which is the distortion Stein et
    al. 2018 diagnose. The contrast is asserted so the null-space check cannot pass vacuously.
    Flatness matters: on the curved fixtures the piecewise-linear Hessian of ``b.x`` is genuinely
    nonzero across bent edges (measured 5.06 against a 9.0 matrix scale on ``icosahedron``, for
    igl and ordito alike), so this property is only testable on a planar patch.
    """
    vertices_wp, faces_wp = od.creation.grid(count=(7, 7), device=device)
    vertices_np = np.ascontiguousarray(vertices_wp.numpy(), dtype=np.float64)
    n_vertices = len(vertices_np)
    linear_fields = np.c_[np.ones(n_vertices), vertices_np]

    q_hessian = bsr_to_csr(od.energies.hessian_energy(vertices_wp, faces_wp)).toarray()
    residual_hessian = np.abs(q_hessian @ linear_fields).max()

    laplacian_wp = od.laplacian.cotmatrix(vertices_wp, faces_wp, dtype=wp.float64)
    mass_wp = od.laplacian.mass_matrix_entries(vertices_wp, faces_wp, dtype=wp.float64)
    q_biharmonic = bsr_to_csr(od.energies.k_harmonic(laplacian_wp, mass_wp, k=2)).toarray()
    residual_biharmonic = np.abs(q_biharmonic @ linear_fields).max()

    scale = np.abs(q_hessian).max()
    assert residual_hessian < 1e-9 * scale
    assert residual_biharmonic > 1e-3 * scale


@pytest.mark.parametrize("energy", ["hessian_energy", "curved_hessian_energy"])
def test_hessian_energies_store_only_their_entries(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], energy: str
) -> None:
    """
    Not a library comparison: storage, not values (``test_hessian_energies_match_igl`` has those).

    The pattern is built from keys before any value, several to an entry; the returned operator
    is cut to the entries it stores, so ``columns`` and ``values`` end at the offsets' total
    rather than at the key count.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    energy_od, _energy_igl = _HESSIAN_ENERGIES[energy]
    matrix = energy_od(mesh_wp.points, mesh_wp.indices)
    entries = int(matrix.offsets.numpy()[-1])
    assert entries > 0
    assert matrix.columns.size == entries
    assert matrix.values.size == entries
    assert int(matrix.nnz) == entries


def test_triplet_count_refuses_a_scan_that_wrapped(device: str) -> None:
    """
    Not a library comparison: the wrapped-scan guard of ``hessian_energy`` and ``smooth_region``.

    ``_common.scan_count_checked`` keeps both from writing past their buffers.

    On ``lucy`` the Hessian's triplet total passes ``2**32``, so its ``int32`` scan wraps all the
    way round to a small positive total that sized the buffers short (CUDA error 700). Four counts
    of ``2**30`` and a fifth of 5 reproduce that shape -- a total of 5 after the wrap -- which a
    test of the total's sign alone would pass; a count total under ``2**31`` comes back exactly.
    """
    wrapped = wp.array(
        np.array([0, 1 << 30, 1 << 30, 1 << 30, 1 << 30, 5, 0], dtype=np.int32),
        dtype=wp.int32,
        device=device,
    )
    with pytest.raises(ValueError, match="int32"):
        scan_count_checked(wrapped, "the operator")
    exact = wp.array(np.array([0, 3, 0, 4, 0], dtype=np.int32), dtype=wp.int32, device=device)
    assert scan_count_checked(exact, "the operator") == 7
    assert exact.numpy()[1:4].tolist() == [3, 3, 7]


@pytest.mark.parametrize("hub_faces", [21, 64, 2000])
@pytest.mark.parity("hessian_energy", "igl")
def test_hessian_energy_matches_igl_on_a_long_fan(device: str, hub_faces: int) -> None:
    """
    Class A: ``igl.hessian_energy`` on a closed double cone whose hubs couple every vertex.

    A hub's star is the whole ring, so its rows are dense: the pattern's keys pair every ring
    vertex, and each ring entry's value meets the hub among the vertices both one-rings hold, the
    shorter ring searched into the hub's. A wavy ring reaches star vertices first seen past the
    fan's 64th corner from 22 faces on, which a first-occurrence mask over the corners once missed
    (CUDA error 700, a CPU crash).
    """
    vertices_np, faces_np = _double_cone_np(hub_faces)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    energy_igl = igl.hessian_energy(vertices_np.astype(np.float64), faces_np)
    assert energy_igl.nnz == (hub_faces + 2) ** 2
    assert sparse_allclose(
        bsr_to_csr(od.energies.hessian_energy(vertices_wp, faces_wp)),
        energy_igl,
        rtol=1e-7,
        atol=1e-7 * float(abs(energy_igl).max()),
    )


@pytest.mark.parametrize("hub_faces", [200, 2000])
@pytest.mark.parity("curved_hessian_energy", "igl")
def test_curved_hessian_energy_matches_igl_on_a_long_fan(device: str, hub_faces: int) -> None:
    """
    Class A: ``igl.curved_hessian_energy`` on a closed double cone whose hubs' fans are long.

    Each entry sums one block value a face over its run of sorted pattern keys; a hub's diagonal
    and the two hubs' coupling take from every face of the fan and the faces across it, the
    longest runs the assembly forms.
    """
    vertices_np, faces_np = _double_cone_np(hub_faces)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    energy_igl = igl.curved_hessian_energy(vertices_np.astype(np.float64), faces_np)
    assert energy_igl.nnz > (hub_faces + 2) * 2
    assert sparse_allclose(
        bsr_to_csr(od.energies.curved_hessian_energy(vertices_wp, faces_wp)),
        energy_igl,
        rtol=1e-7,
        atol=1e-7 * float(abs(energy_igl).max()),
    )


@pytest.mark.parity("curved_hessian_energy", "igl")
def test_curved_hessian_energy_matches_igl_on_a_tetrahedron(device: str) -> None:
    """
    Class A: ``igl.curved_hessian_energy`` on a tetrahedron.

    Every face's three edges have the same vertex across them, so each face's block numbers it in
    three places, whose entries the pattern's run sum folds into one; the irregular corners keep
    the blocks' entries distinct.
    """
    vertices_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.2, 1.1, 0.05], [0.3, 0.2, 0.9]], dtype=np.float32
    )
    faces_np = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=np.int32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    energy_igl = igl.curved_hessian_energy(
        vertices_np.astype(np.float64), faces_np.astype(np.int64)
    )
    assert energy_igl.nnz == 16
    assert np.ptp(energy_igl.toarray()) > 1e-3
    assert sparse_allclose(
        bsr_to_csr(od.energies.curved_hessian_energy(vertices_wp, faces_wp)),
        energy_igl,
        rtol=1e-7,
        atol=1e-7 * float(abs(energy_igl).max()),
    )


def test_hessian_energy_refuses_a_fan_past_its_corner_bound(device: str) -> None:
    """
    Not a library comparison: the corner bound of ``hessian_energy``'s count pass.

    Past 15 446 faces a hub's rows are dense over its star and its count can pass ``int32``, so
    the count pass refuses the fan before its boundary test and star dedupe, both quadratic in the
    corners in one thread (minutes on a 40 960-face fan, and 109 s here when the bound sat after
    the boundary test). ``test_hessian_energy_matches_igl_past_its_corner_mask`` assembles cones
    below it.
    """
    vertices_wp, faces_wp = numpy_to_warp(*_double_cone_np(15_447), device)
    with pytest.raises(ValueError, match="int32"):
        od.energies.hessian_energy(vertices_wp, faces_wp)


def _double_cone_np(hub_faces: int) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed double cone: two hubs in ``hub_faces`` faces each, over a wavy ring."""
    angles = 2.0 * np.pi * np.arange(hub_faces) / hub_faces
    ring_np = np.stack([np.cos(angles), np.sin(angles), 0.1 * np.sin(5.0 * angles)], axis=1)
    vertices_np = np.concatenate([[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], ring_np])
    ring = 2 + np.arange(hub_faces)
    following = 2 + (np.arange(hub_faces) + 1) % hub_faces
    faces_np = np.concatenate(
        [
            np.stack([np.zeros(hub_faces, dtype=np.int64), ring, following], axis=1),
            np.stack([np.ones(hub_faces, dtype=np.int64), following, ring], axis=1),
        ]
    )
    return vertices_np.astype(np.float32), faces_np


def test_curved_hessian_energy_refuses_more_keys_than_int32_addresses(
    icosahedron: tuple[tm.Trimesh, wp.Mesh], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: ``36 * n_faces`` past the limit raises before anything is written.

    The limit is lowered to just under the icosahedron's 720 pattern keys, which reaches the same
    branch a mesh of 60 million faces would; at the limit itself the energy assembles.
    """
    _mesh_tm, mesh_wp = icosahedron
    n_keys = 36 * (mesh_wp.indices.size // 3)
    monkeypatch.setattr(od.energies, "INT32_MAX", n_keys - 1)
    with pytest.raises(ValueError, match="int32"):
        od.energies.curved_hessian_energy(mesh_wp.points, mesh_wp.indices)
    monkeypatch.setattr(od.energies, "INT32_MAX", n_keys)
    assert od.energies.curved_hessian_energy(mesh_wp.points, mesh_wp.indices).shape == (12, 12)


def _igl_edge_arguments(mesh_wp: wp.Mesh) -> tuple[np.ndarray, np.ndarray]:
    """
    Ordito's ``edges_unique`` numbering in the ``(E, EMAP)`` layout igl's CR bindings take.

    igl's ``EMAP`` is column-major over ``igl::oriented_facets`` — entry ``c * n_faces + f`` is
    the edge opposite corner ``c`` of face ``f`` — while ordito's ``inverse`` is row-major over
    halfedges ``(f[s], f[s+1])``, where slot ``s`` spans the edge opposite corner ``(s + 2) % 3``.
    """
    unique_edges_wp, inverse_wp = od.edges.edges_unique(
        mesh_wp.indices, n_vertices=mesh_wp.points.size
    )
    inverse_np = inverse_wp.numpy().reshape(-1, 3)
    edge_map_igl = np.concatenate([inverse_np[:, (c + 1) % 3] for c in range(3)], dtype=np.int64)
    return unique_edges_wp.numpy().astype(np.int64), edge_map_igl


_CROUZEIX_RAVIART = {
    "cotmatrix": (od.energies.crouzeix_raviart_cotmatrix, igl.crouzeix_raviart_cotmatrix),
    "massmatrix": (od.energies.crouzeix_raviart_massmatrix, igl.crouzeix_raviart_massmatrix),
}


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
@pytest.mark.parametrize("operator", list(_CROUZEIX_RAVIART))
@pytest.mark.parity("crouzeix_raviart_cotmatrix", "igl")
@pytest.mark.parity("crouzeix_raviart_massmatrix", "igl")
def test_crouzeix_raviart_operators_match_igl(
    request: pytest.FixtureRequest, operator: str, mesh_name: str
) -> None:
    """
    Class B; the named transform is the edge numbering, handed *to* igl.

    ``igl.crouzeix_raviart_cotmatrix`` and ``igl.crouzeix_raviart_massmatrix`` accept an explicit
    ``(E, EMAP)``, so feeding them ordito's ``edges_unique`` numbering makes the two
    ``(n_edges, n_edges)`` matrices directly comparable -- no row permutation is applied to either
    side's output. Asserted on the dense form so a stray off-diagonal triplet in the mass matrix is
    visible, exactly like ``test_mass_matrix_assembled_matches_igl``.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.ascontiguousarray(mesh_tm.faces, dtype=np.int64)
    operator_od, operator_igl = _CROUZEIX_RAVIART[operator]

    edges_igl, edge_map_igl = _igl_edge_arguments(mesh_wp)
    matrix_igl = operator_igl(vertices_np, faces_np, edges_igl, edge_map_igl).tocsr()
    matrix_wp = bsr_to_csr(operator_od(mesh_wp.points, mesh_wp.indices))

    assert matrix_wp.shape == matrix_igl.shape == (len(edges_igl), len(edges_igl))
    # ``np.allclose`` of the dense forms, entry for entry, without densifying: every entry where
    # the two differ is stored in their difference, and everywhere else both agree exactly. On
    # ``saddle_graded``'s 13 333 edges the dense pair was 2.8 GB and 3.9 s a call.
    difference = (matrix_wp - matrix_igl).tocoo()
    reference = np.asarray(matrix_igl[difference.row, difference.col]).ravel()
    assert np.all(np.abs(difference.data) <= 1e-5 + 1e-5 * np.abs(reference))
    if operator == "cotmatrix":
        # A caller's own half-cotangent table spares the face pass's, and changes no entry.
        given_wp = od.energies.crouzeix_raviart_cotmatrix(
            mesh_wp.points,
            mesh_wp.indices,
            od.laplacian.cotmatrix_entries(mesh_wp.points, mesh_wp.indices),
        )
        assert sparse_allclose(bsr_to_csr(given_wp), matrix_wp, rtol=0.0, atol=0.0)


def test_crouzeix_raviart_shared_edge_numbering(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """Precomputed ``(unique_edges, edge_map)`` must not change the answer; half a pair raises."""
    _mesh_tm, mesh_wp = saddle_graded
    unique_edges, edge_map = od.edges.edges_unique(mesh_wp.indices, n_vertices=mesh_wp.points.size)
    derived = bsr_to_csr(
        od.energies.crouzeix_raviart_cotmatrix(mesh_wp.points, mesh_wp.indices)
    ).toarray()
    supplied = bsr_to_csr(
        od.energies.crouzeix_raviart_cotmatrix(
            mesh_wp.points, mesh_wp.indices, unique_edges=unique_edges, edge_map=edge_map
        )
    ).toarray()
    assert np.array_equal(derived, supplied)
    curved_derived = bsr_to_csr(
        od.energies.curved_hessian_energy(mesh_wp.points, mesh_wp.indices)
    ).toarray()
    curved_supplied = bsr_to_csr(
        od.energies.curved_hessian_energy(
            mesh_wp.points, mesh_wp.indices, unique_edges=unique_edges, edge_map=edge_map
        )
    ).toarray()
    assert np.array_equal(curved_derived, curved_supplied)

    with pytest.raises(ValueError, match="together"):
        od.energies.crouzeix_raviart_massmatrix(
            mesh_wp.points, mesh_wp.indices, unique_edges=unique_edges
        )
    with pytest.raises(ValueError, match="together"):
        od.energies.curved_hessian_energy(mesh_wp.points, mesh_wp.indices, edge_map=edge_map)


def test_operator_family_empty_mesh(device: str) -> None:
    """Empty face buffers return square zero-nnz operators of the right dimension."""
    vertices_wp = wp.array(np.zeros((3, 3), dtype=np.float32), dtype=wp.vec3, device=device)
    faces_wp = wp.array(np.array([], dtype=np.int32), dtype=wp.int32, device=device)

    hessian = od.energies.hessian_energy(vertices_wp, faces_wp)
    assert (int(hessian.nrow), int(hessian.ncol)) == (3, 3)
    curved = od.energies.curved_hessian_energy(vertices_wp, faces_wp)
    assert (int(curved.nrow), int(curved.ncol)) == (3, 3)
    cr_cot = od.energies.crouzeix_raviart_cotmatrix(vertices_wp, faces_wp)
    assert (int(cr_cot.nrow), int(cr_cot.ncol)) == (0, 0)
    cr_mass = od.energies.crouzeix_raviart_massmatrix(vertices_wp, faces_wp)
    assert (int(cr_mass.nrow), int(cr_mass.ncol)) == (0, 0)
    lscm = od.energies.lscm_hessian(vertices_wp, faces_wp)
    assert (int(lscm.nrow), int(lscm.ncol)) == (6, 6)
    no_vertices_wp = warp_empty(0, wp.vec3, device)
    lscm = od.energies.lscm_hessian(no_vertices_wp, faces_wp)
    assert (int(lscm.nrow), int(lscm.ncol)) == (0, 0)


def test_curved_hessian_and_crouzeix_raviart_cotmatrix_reject_non_edge_manifold(
    device: str,
) -> None:
    """
    Both raise on the edge-manifold precondition their docstrings document.

    Like the igl originals, which assert it, instead of silently disagreeing about what a third
    incident face means. Three faces sharing one edge: the same non-edge-manifold fixture
    ``test_is_edge_manifold_nonmanifold_fan_matches_pyvista`` uses.
    """
    vertices_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    faces_np = np.array([[0, 1, 2], [0, 3, 1], [0, 1, 4]])
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)

    with pytest.raises(ValueError, match="edge-manifold"):
        od.energies.curved_hessian_energy(vertices_wp, faces_wp)
    with pytest.raises(ValueError, match="edge-manifold"):
        od.energies.crouzeix_raviart_cotmatrix(vertices_wp, faces_wp)


def _lscm_q_igl(mesh_tm: tm.Trimesh) -> sp.csr_matrix:
    """
    Return igl's LSCM Hessian ``Q``, which it exposes only as ``igl.lscm``'s second return.

    ``Q`` does not depend on the pins (they only constrain the solve), so two arbitrary ones do.
    """
    vertices_np, faces_np = mesh_igl(mesh_tm)
    pins_np = np.array([0, 1], dtype=np.int64)
    pins_uv_np = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    _, hessian_igl = igl.lscm(vertices_np, faces_np, pins_np, pins_uv_np)
    return hessian_igl.tocsr()


@pytest.mark.parametrize("mesh_name", BOUNDARY_MESHES)
@pytest.mark.parametrize("pattern_build", ["directed", "undirected"])
def test_lscm_hessian_matches_igl(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    mesh_name: str,
    pattern_build: str,
) -> None:
    """
    Class B: igl exposes the Hessian only as ``igl.lscm``'s second return, so it comes from there.

    The named transform is the extraction, not a value change: igl's ``Q`` is exactly
    ``-repdiag(L, 2) - 2A``, the same matrix ordito assembles, compared over the union of the two
    sparsity patterns because the two builds order their CSR entries differently. This builds the
    Hessian only, no conjugate-gradient solve. The Hessian from a mesh's cached ``cot_entries``
    and ``pattern`` is compared too. The boundary term is read off the Laplacian's pattern, so
    both of its builds are run (the undirected one by lowering its face-count switch), on one rim
    and on four.
    """
    if pattern_build == "undirected":
        monkeypatch.setattr(od.laplacian, "_UNDIRECTED_PATTERN_FROM_FACES", 0)
        monkeypatch.setattr(od.laplacian, "_UNDIRECTED_PATTERN_FROM_FACES_CPU", 0)
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    hessian_igl = _lscm_q_igl(mesh_tm)
    # The boundary term is not vacuous here: ``-2A`` holds cross-quadrant entries.
    n_vertices = mesh_wp.points.shape[0]
    assert hessian_igl[:n_vertices, n_vertices:].count_nonzero() > 0
    hessian_wp = bsr_to_csr(od.energies.lscm_hessian(mesh_wp.points, mesh_wp.indices))
    assert sparse_allclose(hessian_wp, hessian_igl, rtol=1e-5, atol=1e-5)
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    hessian_cached_wp = od.energies.lscm_hessian(
        mesh_wp.points,
        mesh_wp.indices,
        cot_entries=mesh.cotmatrix_entries,
        pattern=mesh.mesh_operator_pattern,
    )
    assert sparse_allclose(bsr_to_csr(hessian_cached_wp), hessian_igl, rtol=1e-5, atol=1e-5)
    # Either cached input alone: the other is built as the plain call builds it.
    for hessian_half_wp in (
        od.energies.lscm_hessian(
            mesh_wp.points, mesh_wp.indices, cot_entries=mesh.cotmatrix_entries
        ),
        od.energies.lscm_hessian(
            mesh_wp.points, mesh_wp.indices, pattern=mesh.mesh_operator_pattern
        ),
    ):
        assert sparse_allclose(bsr_to_csr(hessian_half_wp), hessian_igl, rtol=1e-5, atol=1e-5)


def test_lscm_hessian_rejects_cached_inputs_of_another_mesh(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: a cached pattern or cotangent table must describe this mesh.

    The pattern's slots and the cotangent rows are read per face and vertex, so a pattern of
    another operator or size, or a table of another face count, would place entries wrongly.
    """
    _, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    n_vertices = vertices_wp.size
    directed = od.laplacian.mesh_operator_pattern(
        faces_wp, n_vertices, operator="laplacian_directed"
    )
    with pytest.raises(ValueError, match="lscm_hessian needs operator='cotmatrix'"):
        od.energies.lscm_hessian(vertices_wp, faces_wp, pattern=directed)
    other_size = od.laplacian.mesh_operator_pattern(faces_wp, n_vertices + 1)
    with pytest.raises(ValueError, match="lscm_hessian needs operator='cotmatrix'"):
        od.energies.lscm_hessian(vertices_wp, faces_wp, pattern=other_size)
    short_entries = odt.as_array2d(
        wp.zeros((3, 3), dtype=wp.float64, device=vertices_wp.device), wp.float64
    )
    with pytest.raises(ValueError, match="cot_entries must have shape"):
        od.energies.lscm_hessian(
            vertices_wp,
            faces_wp,
            cot_entries=short_entries,
            pattern=od.laplacian.mesh_operator_pattern(faces_wp, n_vertices),
        )


def test_lscm_hessian_on_a_hub_matches_its_definition(device: str) -> None:
    """
    Class B: ``-repdiag(L, 2) - 2A`` around a hub with long rows and many boundary spokes.

    Forty fans of thirty faces about one vertex, separated by gaps, give the hub a row of 1 240
    entries, past ``kernels/array.CSR_LONG_ROW_ENTRIES``, of which 80 are boundary spokes: on CUDA
    the hub's Laplacian row, its boundary count and both of its Hessian rows are walked by a warp
    (``kernels/energies.lscm_laplacian_rows_and_counts``, ``lscm_hessian_csr``), each ``-2A``
    entry placed by its rank among a stride's. ``igl.lscm`` refuses the mesh (the fans meet only
    at the hub, so its solve is singular), so the reference is the Hessian's definition: igl's
    cotangent Laplacian, and ``-2A`` from the oriented boundary halfedges -- a halfedge whose
    reverse no face holds -- as ``test_lscm_hessian_matches_igl`` reads it. A boundary entry the
    stride drops or misplaces, or a count summed by one lane, changes a hub entry by 0.5.
    """
    vertices_list: list[list[float]] = [[0.0, 0.0, 0.3]]
    faces_list: list[list[int]] = []
    n_fans, fan_faces = 40, 30
    span = 2.0 * np.pi / n_fans
    for fan in range(n_fans):
        base = len(vertices_list)
        for angle in fan * span + np.linspace(0.0, 0.7 * span, fan_faces + 1):
            radius = 1.0 + 0.1 * np.sin(7.0 * angle)
            vertices_list.append(
                [radius * np.cos(angle), radius * np.sin(angle), 0.05 * np.cos(3.0 * angle)]
            )
        faces_list.extend([0, base + j, base + j + 1] for j in range(fan_faces))
    vertices_np = np.asarray(vertices_list, dtype=np.float32).astype(np.float64)
    faces_np = np.asarray(faces_list, dtype=np.int64)
    n = vertices_np.shape[0]
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)

    laplacian_igl = igl.cotmatrix(vertices_np, faces_np)
    halfedges_np = faces_np[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    directed = {(int(a), int(b)) for a, b in halfedges_np}
    boundary_np = np.asarray([(a, b) for a, b in directed if (b, a) not in directed])
    tails_np, heads_np = boundary_np[:, 0], boundary_np[:, 1]
    rows_np = np.concatenate([tails_np, heads_np + n, heads_np, tails_np + n])
    columns_np = np.concatenate([heads_np + n, tails_np, tails_np + n, heads_np])
    halves_np = np.repeat([-0.5, -0.5, 0.5, 0.5], tails_np.size)
    area_term_np = sp.csr_matrix((halves_np, (rows_np, columns_np)), shape=(2 * n, 2 * n))
    hessian_np = sp.csr_matrix(-sp.block_diag([laplacian_igl, laplacian_igl]) + area_term_np)
    # Non-vacuity: the hub row is long, and 80 of its entries are boundary spokes.
    assert np.diff(laplacian_igl.tocsr().indptr)[0] >= int(kernel_array.CSR_LONG_ROW_ENTRIES)
    assert (tails_np == 0).sum() + (heads_np == 0).sum() == 2 * n_fans

    hessian_wp = bsr_to_csr(od.energies.lscm_hessian(vertices_wp, faces_wp))
    assert sparse_allclose(hessian_wp, hessian_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", BOUNDARY_MESHES)
@pytest.mark.parity("vector_area_matrix", "igl")
def test_vector_area_matrix_matches_igl(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: ``igl.vector_area_matrix`` is the same ``2 n_vertices`` square matrix, entry for entry.

    Both stack the ``u`` block before the ``v`` block, so no permutation is needed. igl's call
    takes ``F`` alone and sizes the matrix by ``F.max() + 1``, which equals ``n_vertices`` on these
    fixtures (asserted). On ``BOUNDARY_MESHES``, one rim and four, since the matrix is a sum over
    boundary edges and is zero on a closed mesh.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    _vertices_np, faces_np = mesh_igl(mesh_tm)
    area_igl = igl.vector_area_matrix(faces_np)

    assert area_igl.shape == (2 * mesh_wp.points.size, 2 * mesh_wp.points.size)
    assert abs(area_igl).max() > 1e-3  # non-vacuity: the rims contribute
    area_wp = bsr_to_csr(od.energies.vector_area_matrix(mesh_wp.points, mesh_wp.indices))
    assert sparse_allclose(area_wp, area_igl, rtol=1e-5, atol=1e-5)


def test_vector_area_matrix_mates_change_no_answer(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: ``mates=`` only spares the boundary search its halfedge pairing.

    The saddle has a rim, so the matrix has entries, and they must match the plain call's.
    """
    _mesh_tm, mesh_wp = saddle_graded
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    mates_wp = od.halfedge.halfedge_mates(faces_wp, vertices_wp.size)

    plain_bsr = od.energies.vector_area_matrix(vertices_wp, faces_wp)
    given_bsr = od.energies.vector_area_matrix(vertices_wp, faces_wp, mates=mates_wp)
    n_stored = int(plain_bsr.offsets.numpy()[-1])
    assert n_stored > 0
    assert np.array_equal(given_bsr.offsets.numpy(), plain_bsr.offsets.numpy())
    for given_wp, plain_wp in (
        (given_bsr.columns, plain_bsr.columns),
        (given_bsr.values, plain_bsr.values),
    ):
        assert np.array_equal(given_wp.numpy()[:n_stored], plain_wp.numpy()[:n_stored])


@pytest.mark.parametrize(
    "function", ["edge_length_loss", "normal_consistency_loss", "laplacian_smoothing_loss"]
)
def test_loss_arrival_order_agrees_with_the_default(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], function: str
) -> None:
    """
    Ordito against ordito: determinism off returns the default's mean to rounding.

    The mode only swaps the mean's fixed-order block commit for one atomic per block; the
    reference comparisons above pin the default.
    """
    _, mesh_wp = sphere_irregular
    loss = getattr(od.energies, function)
    fixed = loss(mesh_wp.points, mesh_wp.indices)
    with od.config.deterministic(False):
        arrival = loss(mesh_wp.points, mesh_wp.indices)
    assert fixed > 0.0
    assert np.isclose(fixed, arrival, rtol=1e-5, atol=0.0)


@pytest.mark.parametrize("energy", ["hessian_energy", "curved_hessian_energy"])
def test_hessian_energies_are_reproducible_when_deterministic(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], energy: str
) -> None:
    """
    Not a parity assert: under ``ordito.config``'s deterministic mode two calls agree bit for bit.

    Both energies sum ``float64`` per-vertex quantities (the Voronoi mass, the angle sums) that an
    atomic scatter commits in arrival order on CUDA, and ``hessian_energy`` also emits its triplets
    in the vertex-face rows' order; the deterministic path sums both in a fixed order. The off
    mode is checked against the on mode to round-off, not to the bit.
    """
    _, mesh_wp = sphere_irregular
    energy_od = getattr(od.energies, energy)
    with od.config.deterministic(True):
        first = bsr_to_csr(energy_od(mesh_wp.points, mesh_wp.indices)).toarray()
        second = bsr_to_csr(energy_od(mesh_wp.points, mesh_wp.indices)).toarray()
    assert np.array_equal(first, second)
    with od.config.deterministic(False):
        arrival = bsr_to_csr(energy_od(mesh_wp.points, mesh_wp.indices)).toarray()
    assert np.allclose(arrival, first, rtol=1e-9, atol=1e-9 * np.abs(first).max())
