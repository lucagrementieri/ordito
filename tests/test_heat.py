"""
Regression tests for ``ordito.heat`` against igl, potpourri3d, pymeshlab and pyvista.

Three solvers in one file, in the module's own source order: the scalar heat method, the signed
heat method, then the vector-valued family. Each section's references and its comparison hazards
are described where it begins.

Signed heat method: the source curves
-------------------------------------
Every curve here is a **vertex one-ring cycle**, for a reason that is easy to trip over:
``potpourri3d.MeshSignedHeatSolver`` rejects a curve whose consecutive points do not share a face
("Each curve segment must be contained within a single face"), so an arbitrary vertex list is
not a valid source for it. A one-ring cycle is the smallest curve that is genuinely edge-connected,
closed, *and* separating — which is what makes the sign meaningful — and it comes straight out of
[`vertex_one_rings`][ordito.halfedge.vertex_one_rings].

The strongest check is not against the reference at all: the *magnitude* of the signed field has to
agree with the unsigned [`heat_geodesic`][ordito.heat.heat_geodesic] distance to the same
curve, which is a completely different solve.

Vector heat method: comparing tangent fields
--------------------------------------------
Comparing tangent fields across libraries needs care in two places, and both are load-bearing here:

* **The source vector.** ``(1, 0)`` means "along *my* reference direction", and the two libraries
  choose different ones, so handing both the literal ``(1, 0)`` transports two different world
  vectors. Every comparison below converts the source vector into the reference library's frame
  first.
* **The result.** 2D components are meaningless across libraries; the fields are compared after
  expanding them to 3D through each library's own frames.
"""

from __future__ import annotations

import functools
import gc
import logging
import math
import warnings
from collections.abc import Callable
from typing import Any, cast

import igl
import numpy as np
import potpourri3d as pp3d
import pymeshlab as ml
import pytest
import scipy.sparse as sp
import scipy.sparse.csgraph
import scipy.sparse.linalg as spla
import trimesh as tm
import warp as wp
from meshlib import mrmeshpy as mm

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito.kernels import heat as kernel_heat
from tests.conftest import (
    MESHES,
    ROUND_FRAME_SHIFT,
    saddle_graded_arrays,
    saddle_graded_large_arrays,
)
from tests.conversions import (
    bsr_to_csr,
    bsr_to_dense,
    meshlib_scalars_to_numpy,
    numpy_to_meshlib_bitset,
    numpy_to_warp,
    points_to_warp,
    points_to_warp_uv,
    trimesh_to_meshlib,
    trimesh_to_pymeshlab,
    trimesh_to_pyvista,
    trimesh_to_warp,
    warp_empty,
)

Icosphere5 = tuple[tm.Trimesh, wp.array[wp.vec3], wp.array[wp.int32]]


@functools.cache
def _icosphere5_tm() -> tm.Trimesh:
    return tm.creation.icosphere(subdivisions=5)


@pytest.fixture
def icosphere5(device: str) -> Icosphere5:
    """
    Return ``icosphere(5)`` (10 242 vertices, 96 rings pole to pole) and its device buffers.

    The far-field tests' mesh: every ``conftest`` fixture is too small to have a far field, and the
    defects those tests pin are invisible below about a dozen rings.
    """
    mesh_tm = _icosphere5_tm()
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, np.ravel(mesh_tm.faces), device)
    return mesh_tm, vertices_wp, faces_wp


GradedSaddle = tuple[np.ndarray, np.ndarray, wp.array[wp.vec3], wp.array[wp.int32]]


@pytest.fixture
def graded_saddle(device: str) -> GradedSaddle:
    """
    Return ``conftest``'s ``saddle_graded`` as host arrays and device buffers.

    The heat system there is ill-conditioned in places (Jacobi-scaled condition number in the
    millions), which is what the settle rule cannot see.
    """
    vertices_np, faces_np = saddle_graded_arrays()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, np.ravel(faces_np), device)
    return vertices_np, faces_np, vertices_wp, faces_wp


# --------------------------------------------------------------------------
# heat_operators / heat_geodesic
# --------------------------------------------------------------------------

# --- heat_operators -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mesh_name", "t"),
    [("sphere_irregular", None), ("saddle_graded", None), ("sphere_irregular", 0.05)],
)
def test_heat_operators_are_the_matrices_its_docstring_names(
    request: pytest.FixtureRequest, mesh_name: str, t: float | None
) -> None:
    """
    Class A: every member is checked against the function that defines it, and all agree exactly.

    The whole point of this entry point is that its results depend on the mesh alone, so each one
    has an independent definition to be held to: ``heat_system`` is ``M - t L`` for the documented
    default ``t`` (the squared mean edge length), ``poisson_system`` is ``-L``, ``laplacian`` is the
    ``float64`` cotangent matrix, and the face quantities are trimesh's. Measured on
    ``icosphere_coarse``: all three matrix identities hold to **0.0**, the normals to 2.0e-07 and
    the areas to 7.8e-09 (ordito's float32 vertex buffer against trimesh's float64). On an open
    mesh the ``M - t L`` residual is 5.6e-17 rather than zero -- ``bsr_axpy`` accumulates in a
    different order than the numpy expression -- so that one comparison carries a tolerance.

    ``t`` is checked in two halves. The system must be ``M - t L`` for *one* ``t`` to 1e-12, so
    ``t`` is read back off an off-diagonal entry rather than recomputed; and that ``t`` must be the
    squared mean of trimesh's unique edge lengths, which is the convention, to 1e-6 -- the float32
    vertex buffer puts the two a few 1e-7 apart. Recomputing ``t`` with
    [`mean_unique_edge_length`][ordito.edges.mean_unique_edge_length] instead would pin one
    summation order rather than the definition. An explicit ``t`` must reach the assembled system
    as given rather than be recomputed from the edge lengths.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = int(mesh_tm.vertices.shape[0])
    n_faces = int(mesh_tm.faces.shape[0])
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices

    (
        heat_system,
        _heat_preconditioner,
        laplacian,
        poisson_system,
        _poisson_preconditioner,
        cot_entries_wp,
        face_normals_wp,
        face_areas_wp,
    ) = od.heat.heat_operators(vertices_wp, faces_wp, t)

    laplacian_np = bsr_to_dense(laplacian, n_vertices)
    cotmatrix_np = bsr_to_dense(
        od.laplacian.cotmatrix(vertices_wp, faces_wp, dtype=wp.float64), n_vertices
    )
    # The lumped diagonal ``heat_operators`` builds the system from, not the assembled
    # ``mass_matrix`` -- its own See Also names ``mass_matrix_entries``, and on an open mesh the two
    # differ by a float rounding (1.4e-17).
    mass_np = np.diag(
        od.laplacian.mass_matrix_entries(vertices_wp, faces_wp, dtype=wp.float64).numpy()
    )
    heat_np = bsr_to_dense(heat_system, n_vertices)
    row, column = np.argwhere(np.triu(laplacian_np, k=1) != 0.0)[0]
    diffusion_time = float(-heat_np[row, column] / laplacian_np[row, column])
    expected_t = mesh_tm.edges_unique_length.mean() ** 2 if t is None else t
    assert np.isclose(diffusion_time, expected_t, rtol=1e-6, atol=0.0)
    if t is not None:
        diffusion_time = t

    assert np.array_equal(laplacian_np, cotmatrix_np)
    assert np.array_equal(bsr_to_dense(poisson_system, n_vertices), -laplacian_np)
    assert np.allclose(heat_np, mass_np - diffusion_time * laplacian_np, rtol=1e-12, atol=1e-15)
    assert cot_entries_wp.shape == (n_faces, 3)
    assert np.allclose(face_normals_wp.numpy(), mesh_tm.face_normals, rtol=1e-5, atol=1e-5)
    assert np.allclose(face_areas_wp.numpy(), mesh_tm.area_faces, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("t", [None, 0.01], ids=["default_t", "explicit_t"])
def test_heat_operators_reuse_prebuilt_parts(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], t: float | None
) -> None:
    """
    Ordito against ordito: a prebuilt ``pattern`` or scalar bundle gives the bundles bit for bit.

    Not a parity assert: ``test_heat_geodesic_matches_igl`` and
    ``test_transport_tangent_vectors_matches_potpourri3d`` carry the oracles. A `Trimesh` hands its
    cached pattern to both assemblies, and its solver hands the scalar bundle (lumped mass and
    timestep sums) to the vector one when the scalar operators were reached first; each must equal
    the build that forms its own. A pattern for another operator or vertex count is refused rather
    than read as garbage.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    vertices, faces = mesh_wp.points, mesh_wp.indices
    n_vertices = vertices.shape[0]
    pattern = od.laplacian.mesh_operator_pattern(faces, n_vertices)

    scalar_alone = od.heat.heat_operators(vertices, faces, t)
    scalar_reused = od.heat.heat_operators(vertices, faces, t, pattern=pattern)
    vector_alone = od.heat.vector_heat_operators(vertices, faces, t)[0]
    vector_reused = od.heat.vector_heat_operators(vertices, faces, t, pattern=pattern)[0]
    vector_from_scalar = od.heat.vector_heat_operators(
        vertices, faces, t, scalar_operators=scalar_alone
    )[0]
    mesh = od.Trimesh(vertices, faces)  # bound: a solver holds its mesh weakly
    solver = mesh.heat_solver(t)
    assert solver.operators is not None  # the scalar bundle first, as ``heat_geodesic`` reaches it
    assert scalar_reused[0].offsets is pattern.offsets
    assert vector_reused.offsets is pattern.offsets
    for alone, reused in (
        (scalar_alone[0], scalar_reused[0]),
        (vector_alone, vector_reused),
        (vector_alone, vector_from_scalar),
        (vector_alone, solver.vector_operators[0]),
    ):
        n_entries = int(alone.offsets.numpy()[-1])
        values = alone.values.numpy()[:n_entries]
        assert np.abs(values).max() > 0.0
        assert np.array_equal(reused.offsets.numpy(), alone.offsets.numpy())
        assert np.array_equal(reused.columns.numpy()[:n_entries], alone.columns.numpy()[:n_entries])
        assert np.array_equal(reused.values.numpy()[:n_entries], values)

    directed = od.laplacian.mesh_operator_pattern(faces, n_vertices, operator="laplacian_directed")
    larger = od.laplacian.mesh_operator_pattern(faces, n_vertices + 1)
    for wrong in (directed, larger):
        with pytest.raises(ValueError, match="operator='cotmatrix'"):
            od.heat.heat_operators(vertices, faces, pattern=wrong)
        with pytest.raises(ValueError, match="operator='cotmatrix'"):
            od.heat.vector_heat_operators(vertices, faces, pattern=wrong)


def test_heat_operators_of_a_faceless_point_set_couple_nothing(device: str) -> None:
    """
    Not a library comparison: with no face there is no edge, so every operator is empty.

    Every reference needs faces to build these. The scalar Laplacian, heat and Poisson systems and
    the vector heat system keep their square shapes (one row per vertex, two for the vector
    system's ``2 x 2`` blocks) and store no entry, and the per-face tables have no row.
    """
    vertices = points_to_warp(np.eye(3), device)
    faces = warp_empty(0, wp.int32, device)

    scalar = od.heat.heat_operators(vertices, faces)
    for matrix in (scalar[0], scalar[2], scalar[3]):
        assert (int(matrix.nrow), int(matrix.ncol)) == (3, 3)
        assert np.array_equal(matrix.offsets.numpy(), np.zeros(4, dtype=np.int32))
    assert scalar[5].shape == (0, 3)
    vector_system = od.heat.vector_heat_operators(vertices, faces)[0]
    assert (int(vector_system.nrow), int(vector_system.ncol)) == (3, 3)
    assert np.array_equal(vector_system.offsets.numpy(), np.zeros(4, dtype=np.int32))


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_heat_operators_voronoi_mass_matches_igl(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A: at ``t = 0`` the heat system *is* its mass, against ``igl.massmatrix``'s Voronoi.

    ``method="igl"``'s mass is ``igl::massmatrix`` at ``MASSMATRIX_TYPE_VORONOI``, which
    ``igl::heat_geodesics`` lumps with; a zero diffusion time leaves ``M - t L = M``, so the
    assembled system's diagonal is compared with igl's matrix entry for entry. Measured to float32
    rounding of each corner share. ``sphere_irregular`` is 72 % obtuse, so the obtuse-corner rule
    is most of the comparison; the barycentric default is asserted to differ there.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = int(mesh_tm.vertices.shape[0])
    vertices_np = np.asarray(mesh_wp.points.numpy(), dtype=np.float64)
    faces_np = np.asarray(mesh_tm.faces, dtype=np.int64)
    mass_igl = np.asarray(
        igl.massmatrix(vertices_np, faces_np, igl.MASSMATRIX_TYPE_VORONOI).diagonal()
    )

    voronoi_system = od.heat.heat_operators(mesh_wp.points, mesh_wp.indices, t=0.0, method="igl")[0]
    assert np.allclose(
        bsr_to_dense(voronoi_system, n_vertices), np.diag(mass_igl), rtol=1e-6, atol=1e-12
    )
    barycentric_system = od.heat.heat_operators(mesh_wp.points, mesh_wp.indices, t=0.0)[0]
    gap = np.abs(np.diag(bsr_to_dense(barycentric_system, n_vertices)) - mass_igl).max()
    assert gap > 1e-3 * mass_igl.max()


def test_heat_solver_diffuse_pinned_holds_the_rim_at_zero(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Not a library comparison: the pinned solve is zero on the rim and solves the interior system.

    ``heat_geodesic``'s igl comparison pins the average; this pins the solve itself, against a SciPy
    direct solve of the heat system restricted to the interior vertices. A closed mesh has no rim,
    and the call reports that and leaves its ``solution`` alone.
    """
    mesh_tm, mesh_wp = saddle_graded
    n = int(mesh_tm.vertices.shape[0])
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    solver = mesh.heat_solver()
    rhs_np = np.zeros(n)
    rhs_np[n // 2 + 17] = 1.0
    rhs_wp = wp.array(rhs_np, dtype=wp.float64, device=mesh_wp.device)
    solution_wp = wp.zeros(n, dtype=wp.float64, device=mesh_wp.device)
    assert solver.diffuse_pinned(rhs_wp, solution_wp)

    rim_np = np.unique(mesh_tm.edges_sorted[tm.grouping.group_rows(mesh_tm.edges_sorted, 1)])
    interior_np = np.setdiff1d(np.arange(n), rim_np)
    system_sp = sp.csr_matrix(bsr_to_dense(solver.operators[0], n))
    expected_np = np.zeros(n)
    expected_np[interior_np] = spla.spsolve(
        system_sp[interior_np][:, interior_np].tocsc(), rhs_np[interior_np]
    )
    solution_np = solution_wp.numpy()
    assert np.array_equal(solution_np[rim_np], np.zeros(rim_np.size))
    assert np.allclose(solution_np, expected_np, rtol=1e-6, atol=1e-12 * expected_np.max())

    closed_mesh = od.Trimesh(sphere_irregular[1].points, sphere_irregular[1].indices)
    closed = closed_mesh.heat_solver()
    untouched_wp = wp.full(
        sphere_irregular[1].points.size, 7.0, dtype=wp.float64, device=mesh_wp.device
    )
    assert not closed.diffuse_pinned(wp.zeros_like(untouched_wp), untouched_wp)
    assert np.all(untouched_wp.numpy() == 7.0)


def test_heat_geodesic_rejects_unknown_options(device: str) -> None:
    """
    Not a library comparison: ``method`` is a menu, guarded at every entry.

    ``heat_geodesic`` takes its three names and says so; ``heat_operators`` and
    ``Trimesh.heat_solver`` share the three-name guard; a solver off ``"potpourri3d"`` has no
    vector operators, and the ``"potpourri3d"`` solver with ``use_robust`` no rim-pinned
    diffusion (its intrinsic cover has no rim). ``heat_operators`` also refuses ``cot_entries``
    with ``use_robust``: the two ask for different half-cotangent tables, and honouring one
    silently would let ``use_robust`` look honoured while the extrinsic table was used. A table of
    another face count is refused too.
    """
    mesh_wp = trimesh_to_warp(tm.creation.icosphere(subdivisions=1), device)
    sources_wp = wp.array([0], dtype=wp.int32, device=device)
    cot_entries_wp = od.laplacian.cotmatrix_entries(mesh_wp.points, mesh_wp.indices)
    with pytest.raises(ValueError, match="mutually exclusive"):
        od.heat.heat_operators(
            mesh_wp.points, mesh_wp.indices, cot_entries=cot_entries_wp, use_robust=True
        )
    with pytest.raises(ValueError, match="cot_entries must have shape"):
        od.heat.heat_operators(
            mesh_wp.points,
            mesh_wp.indices,
            cot_entries=odt.as_array2d(
                wp.zeros((3, 3), dtype=wp.float32, device=device), wp.float32
            ),
            method="igl",
        )
    with pytest.raises(ValueError, match="method must be 'meshlab', 'igl' or 'potpourri3d'"):
        od.heat.heat_geodesic(mesh_wp.points, mesh_wp.indices, sources_wp, method="geometry")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="method must be 'potpourri3d', 'meshlab' or 'igl'"):
        od.heat.heat_operators(mesh_wp.points, mesh_wp.indices, method="lumped")  # pyright: ignore[reportArgumentType]
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    with pytest.raises(ValueError, match="method must be"):
        mesh.heat_solver(method="lumped")  # pyright: ignore[reportArgumentType]
    for method in ("meshlab", "igl"):
        with pytest.raises(ValueError, match=f"no method='{method}' variant"):
            _ = mesh.heat_solver(method=method).vector_operators
    assert mesh.heat_solver(method="igl") is mesh.heat_solver(method="igl")
    assert mesh.heat_solver(method="igl") is not mesh.heat_solver()
    field_wp = wp.zeros(mesh_wp.points.size, dtype=wp.float64, device=device)
    with pytest.raises(ValueError, match="no use_robust variant at method='potpourri3d'"):
        mesh.heat_solver(use_robust=True).diffuse_pinned(field_wp, wp.zeros_like(field_wp))


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_heat_geodesic_on_a_trimesh_matches_vertices_and_faces(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: the two forms of the call are one computation.

    Not a parity assert; the oracle for the distances themselves is
    [`test_heat_geodesic_matches_igl`]. The first `Trimesh` call runs the same solves as the
    ``vertices, faces`` form (equal to 1e-12); the second goes to the factorizations the mesh kept,
    and equals a mesh factored before its first call to 1e-12 of the range (measured 0 on CPU,
    2.4e-16 on CUDA).

    Against the iterated form the factored one differs by the settled diffusion's own accuracy:
    its stop is a *change* test at relative 1e-6 (``heat._HEAT_CHANGE_TOLERANCE``), not an error
    bound, and the distance it leaves is 1.2e-6 / 9.9e-7 of the range off the factored answer on
    ``sphere_irregular`` (CPU / CUDA), 1.1e-9 / 3.4e-10 on ``saddle_graded``. The bar is 3x the
    worst, 4e-6; a factorization of the wrong system misses it by orders.

    The first comparison holds at 1e-12 on ``saddle_graded`` as well: both calls fail the settled
    iterate's check and solve through the factorization, which does not amplify the divergence's
    rounding the way the iteration did (``test_heat_solvers_are_reproducible`` pins the repeat).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    sources_wp = wp.array(
        np.array([0, mesh_tm.vertices.shape[0] // 3], dtype=np.int32),
        dtype=wp.int32,
        device=mesh_wp.points.device,
    )
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)

    internal_np = od.heat.heat_geodesic(mesh_wp.points, mesh_wp.indices, sources_wp).numpy()
    first_np = od.heat.heat_geodesic(mesh, sources_wp).numpy()
    second_np = od.heat.heat_geodesic(mesh, sources_wp).numpy()

    assert internal_np.max() > 0.0
    assert np.allclose(first_np, internal_np, rtol=1e-12, atol=1e-12)
    assert mesh.heat_solver(method="meshlab").nbytes > 0
    prefactored = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    prefactored.heat_solver(method="meshlab").factor()
    prefactored_np = od.heat.heat_geodesic(prefactored, sources_wp).numpy()
    assert np.abs(second_np - prefactored_np).max() <= 1e-12 * np.ptp(internal_np)
    assert np.abs(second_np - internal_np).max() < 4e-6 * np.ptp(internal_np)


def _heat_geodesic_igl(
    vertices_np: np.ndarray, faces_np: np.ndarray, sources_np: np.ndarray
) -> np.ndarray:
    data = igl.HeatGeodesicsData()
    igl.heat_geodesics_precompute(vertices_np, faces_np, data)
    return np.asarray(igl.heat_geodesics_solve(data, sources_np))


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
@pytest.mark.parametrize("source", ["first", "middle"])
@pytest.mark.parity("heat_geodesic", "igl")
@pytest.mark.parity("heat_geodesic_conditioning", "igl")
@pytest.mark.parity("heat_geodesic_igl", "igl")
def test_heat_geodesic_matches_igl(
    request: pytest.FixtureRequest, mesh_name: str, source: str
) -> None:
    """
    Class A: ``heat_geodesic(method="igl")`` is ``igl::heat_geodesics``.

    Both are Crane et al. on the identical triangulation with ``t = h^2``, and igl makes three
    choices the default ``method="meshlab"`` does not: ``igl::heat_geodesics_precompute`` lumps the
    mass with ``MASSMATRIX_TYPE_DEFAULT``, which is **Voronoi**, where MeshLab
    (``test_heat_geodesic_matches_pymeshlab``) lumps it barycentrically; igl averages the Neumann
    heat with the one pinned to zero on the boundary, where MeshLab keeps the Neumann one (the more
    accurate, see ``heat_geodesic``); and igl's ``h`` is the unique-edge mean. ``method="igl"``
    makes those choices, and with them the fields compare directly: measured worst **9.1e-7** of
    the range (3.5e-7 CUDA / 9.1e-7 CPU on ``sphere_irregular``, 1.2e-8 on ``saddle_graded``),
    held to ``1e-5``. ordito iterates where igl
    factors, which is the residue.

    Both choices are visible here, so neither half is vacuous, and the default ``"meshlab"`` is the
    mutation probe: it is 1.1-1.5 % of the range off on ``sphere_irregular`` (72 % obtuse faces,
    where the lumpings part most), 0.24 % on ``saddle_graded`` from its corner and 4.6 % from its
    middle, where the boundary average is the larger part. From the corner the average is a no-op
    -- the source is on the rim, so the pinned solution is zero -- which is why the middle source is
    here; and ``sphere_irregular`` has no rim, so it runs no pinned solve at all. The two halves
    are pinned apart elsewhere: the Voronoi mass against ``igl.massmatrix``
    (``test_heat_operators_voronoi_mass_matches_igl``), the pinned solve against a direct solve of
    the interior system (``test_heat_solver_diffuse_pinned_holds_the_rim_at_zero``).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    # The coordinates ordito reads, so both sides build their operators on the same numbers.
    vertices_np = np.asarray(mesh_wp.points.numpy(), dtype=np.float64)
    faces_np = np.array(mesh_tm.faces, dtype=np.int64)
    n_vertices = vertices_np.shape[0]
    sources_np = np.array([0 if source == "first" else n_vertices // 2 + 17], dtype=np.int64)
    sources_wp = wp.array(sources_np.astype(np.int32), dtype=wp.int32, device=mesh_wp.device)

    distance_igl = _heat_geodesic_igl(vertices_np, faces_np, sources_np)
    scale = np.ptp(distance_igl)
    assert scale > 1.0  # non-vacuity: the reference propagated

    distance_wp = od.heat.heat_geodesic(mesh_wp.points, mesh_wp.indices, sources_wp, method="igl")
    assert np.allclose(distance_wp.numpy(), distance_igl, rtol=0.0, atol=1e-5 * scale)
    # Ordito against ordito: the Trimesh form keeps the Voronoi solver and its pinned system, and
    # answers the same on a second call, which runs on the factorizations the first one earned.
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    for _ in range(2):
        on_mesh_wp = od.heat.heat_geodesic(mesh, sources_wp, method="igl")
        assert np.allclose(on_mesh_wp.numpy(), distance_igl, rtol=0.0, atol=1e-5 * scale)

    default_wp = od.heat.heat_geodesic(mesh_wp.points, mesh_wp.indices, sources_wp)
    assert np.abs(default_wp.numpy() - distance_igl).max() > 1e-3 * scale  # the choices matter


@pytest.mark.parity(
    "heat_geodesic",
    "meshlib",
    benchmarked=False,
    reason="computeSurfaceDistances is fast marching, not the heat method -- it advances a serial "
    "front where ordito solves two sparse systems -- so its row belongs in the "
    "fast_marching_distance group beside potpourri3d and igl's exact_geodesic, and that "
    "is where it is timed. Putting it in heat_geodesic would price a different algorithm under "
    "that group's name; there ordito's fast_marching_distance reproduces it (Class A). The values "
    "are nonetheless comparable with the heat method's, which is what this test checks.",
)
def test_heat_geodesic_matches_meshlib(
    device: str, sphere_round: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class C (a bound against the truth): two approximations of the same geodesic field.

    ``computeSurfaceDistances`` is fast marching -- a serial front over the edge graph solving the
    local Eikonal update -- where ``heat_geodesic`` is Crane et al.'s heat method. Neither is exact
    on a triangulation, so comparing them to each other alone would be a claim about two errors. The
    sphere is the fixture that fixes that: its geodesics are great-circle arcs, so the *exact*
    answer is known and each method can be measured against it. ``sphere_round`` is an irregular
    sampling of an exact sphere (radius 1.7): the premise is the closed form, which no bumpy fixture
    has.

    Measured from one source, as the worst absolute deviation from the exact arc length: ordito
    **0.120** and meshlib **0.100**, i.e. 2.3 % and 1.9 % of the field's 5.20 range. The two agree
    with each other to **0.153** with a correlation of **0.99979** -- so they differ from each other
    by about as much as each differs from the truth, which is the honest statement about two
    first-order methods and is what the asserts encode.

    Its ``startVertices`` is a ``VertBitSet`` over the vertex domain -- there is no index-list
    overload for the single-source case -- and the result is a ``VertScalars``, read through
    [`meshlib_scalars_to_numpy`][tests.conversions.meshlib_scalars_to_numpy] since ``np.asarray``
    on one silently yields a 0-d object array.

    **Mutation probe**, and what it says is that the three asserts divide the work unevenly. The
    measured errors against the exact field are 0.120 (ordito) and 0.100 (meshlib) against a 0.364
    bar (7 % of the range, 3x the larger), and the correlation is 0.99979 against a 0.9993 bar
    (3x the gap from 1).
    Mutating the ordito field:

    | mutation      | error vs the 7 % bar | correlation vs the 0.9993 bar |
    |---------------|----------------------|------------------------------|
    | shuffle       | 4.069 -- **fails**   | -0.011 -- **fails**          |
    | scale x1.10   | 0.444 -- **fails**   | 0.99979 -- passes            |
    | scale x1.05   | 0.189 -- passes      | 0.99979 -- passes            |

    So the **correlation cannot see a scale error at all** (it is scale-invariant), and the error
    bar is what carries that half -- but only past ~7 %, because the field already spends a third
    of the bar on discretization. That is the honest limit of this comparison and not a threshold
    to tighten: a finer claim needs a finer mesh, not a smaller number.
    """
    mesh_tm, mesh_wp = sphere_round
    source = 0
    centre_np = ROUND_FRAME_SHIFT
    directions_np = mesh_tm.vertices - centre_np
    directions_np /= np.linalg.norm(directions_np, axis=1, keepdims=True)
    radius = float(np.linalg.norm(mesh_tm.vertices[source] - centre_np))
    exact_np = radius * np.arccos(np.clip(directions_np @ directions_np[source], -1.0, 1.0))

    distance_wp = od.heat.heat_geodesic(
        mesh_wp.points, mesh_wp.indices, wp.array([source], dtype=wp.int32, device=device)
    ).numpy()

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    starts_ml = mm.VertBitSet()
    starts_ml.resize(mesh_ml.points.size(), False)
    starts_ml.set(mm.VertId(source), True)
    distance_ml = meshlib_scalars_to_numpy(mm.computeSurfaceDistances(mesh_ml, starts_ml))

    assert distance_ml.shape == distance_wp.shape
    assert distance_ml.max() > 0.9 * exact_np.max()  # non-vacuity: it really propagated
    # Each within 7 % of the exact great-circle field, and correlated with each other.
    assert np.abs(distance_wp - exact_np).max() < 0.07 * exact_np.max()
    assert np.abs(distance_ml - exact_np).max() < 0.07 * exact_np.max()
    assert np.corrcoef(distance_wp, distance_ml)[0, 1] > 0.9993


@pytest.mark.parametrize("n_sources", [1, 3])
def test_heat_geodesic_matches_igl_far_from_the_sources(
    device: str, icosphere5: Icosphere5, n_sources: int
) -> None:
    """
    Class A at 5e-3 of the distance range, on a mesh large enough to have a far field.

    ``icosphere(5)`` (10 242 vertices, 96 rings from pole to pole) rather than a ``conftest``
    fixture, because the defect this pins is invisible below about a dozen rings, which is every
    fixture: a conjugate-gradient heat solve stopped on its residual is exactly zero more than its
    iteration count away from the sources, and it used to stop after ~30 rounds -- leaving 92 % of
    this sphere without heat and the distance up to 2.3 off, against igl's 0.019. Measured
    agreement now 1e-4 (one source) and 1.3e-3 (three) of the range, igl factorizing where
    ordito iterates until every vertex has converged relative to itself.
    """
    mesh_tm, vertices_wp, faces_wp = icosphere5
    vertices_np = np.array(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.array(mesh_tm.faces, dtype=np.int64)
    n_vertices = len(vertices_np)
    sources_np = np.array([0, n_vertices // 2, n_vertices // 3][:n_sources], dtype=np.int64)
    distance_igl = _heat_geodesic_igl(vertices_np, faces_np, sources_np)
    distance_wp = od.heat.heat_geodesic(
        vertices_wp, faces_wp, wp.array(sources_np.astype(np.int32), dtype=wp.int32, device=device)
    ).numpy()
    assert np.ptp(distance_igl) > 1.0
    assert np.abs(distance_wp - distance_igl).max() < 5e-3 * np.ptp(distance_igl)


def test_heat_geodesic_on_the_large_graded_saddle_matches_potpourri3d(device: str) -> None:
    """
    Class A at 1e-3 of the distance range against geometry-central's factorized heat method.

    The regression test for the settle rule stopping the heat solve on round-off: on the 68 x 68
    graded saddle conjugate gradient's iterate "settles" with the far field wrong by up to 1e30
    relative, and the distance sat 38 % of the range off potpourri3d. The settled iterate's
    componentwise backward error flags it and the solve falls back to a factorization (measured
    2.6e-4). It needs this size: on the default 34 x 34 ``saddle_graded`` the pre-fix error stays
    under the parity bounds, so no default-fixture test can catch the defect.
    """
    vertices_np, faces_np = saddle_graded_large_arrays()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, np.ravel(faces_np), device)
    sources_wp = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=device)
    distance_wp = od.heat.heat_geodesic(vertices_wp, faces_wp, sources_wp).numpy()
    distance_pp = pp3d.MeshHeatMethodDistanceSolver(
        vertices_np, faces_np.astype(np.int32), use_robust=False
    ).compute_distance(0)
    assert np.ptp(distance_pp) > 1.0
    assert np.abs(distance_wp - distance_pp).max() < 1e-3 * np.ptp(distance_pp)


def test_heat_geodesic_approximates_exact(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class C: the error against ``igl.exact_geodesic`` is the heat method's own, vertex by vertex.

    The heat method only approximates the true distance, and on ``sphere_irregular`` (72 % obtuse
    triangles, so cotangent weights of both signs) by a lot: up to 0.588 of a 5.18 range, mean
    0.201. A fixed tolerance would be the method's error on whichever mesh set it. What is ordito's
    is whether it adds to that error, so each vertex's error is bounded by potpourri3d's identical
    method (``use_robust=False``) plus 1e-4 of the range; measured, ordito exceeds it by at most
    1.8e-5 of the range. Mutation probes: a timestep of half or twice the default exceeds it by
    0.197 / 0.046 of the range, a field scaled by 1.01 by 9.1e-3.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_np = np.array(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.array(mesh_tm.faces, dtype=np.int64)
    n_vertices = len(vertices_np)
    empty = np.array([], dtype=np.int64)
    sources_np = np.array([0], dtype=np.int64)

    distance_exact = igl.exact_geodesic(
        vertices_np, faces_np, sources_np, empty, np.arange(n_vertices, dtype=np.int64), empty
    )
    sources_wp = wp.array(sources_np.astype(np.int32), dtype=wp.int32, device=mesh_wp.device)
    distance_wp = od.heat.heat_geodesic(mesh_wp.points, mesh_wp.indices, sources_wp)

    distance_pp = pp3d.MeshHeatMethodDistanceSolver(
        vertices_np, faces_np.astype(np.int32), use_robust=False
    ).compute_distance(0)
    error_pp = np.abs(distance_pp - distance_exact)
    assert error_pp.max() > 1e-2 * np.ptp(distance_exact)  # the method's error is not negligible
    error_wp = np.abs(distance_wp.numpy() - distance_exact)
    assert np.all(error_wp <= error_pp + 1e-4 * np.ptp(distance_exact))


def test_heat_geodesic_source_is_zero_and_nonnegative(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    _, mesh_wp = saddle_graded
    sources_np = np.array([0], dtype=np.int32)
    sources_wp = wp.array(sources_np, dtype=wp.int32, device=mesh_wp.device)

    distance = od.heat.heat_geodesic(mesh_wp.points, mesh_wp.indices, sources_wp).numpy()

    assert np.all(distance >= -1e-6)
    assert np.allclose(distance[sources_np], 0.0, atol=1e-4)


@pytest.mark.parametrize("source", ["first", "middle"])
@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("heat_geodesic", "pymeshlab")
@pytest.mark.parity("heat_geodesic_conditioning", "pymeshlab")
def test_heat_geodesic_matches_pymeshlab(
    request: pytest.FixtureRequest, mesh_name: str, source: str
) -> None:
    """
    Class A: the default ``method="meshlab"`` is MeshLab's heat geodesic, vertex for vertex.

    MeshLab's ``compute_scalar_by_heat_geodesic_distance_from_selection_per_vertex`` lumps the mass
    barycentrically, keeps Neumann boundary conditions and takes ``t = h ** 2`` with ``h`` the mean
    over every face's three edges; the default makes the same three choices. Measured worst
    **9.5e-7** of the range over both fixtures, both sources and both devices, held to ``1e-5``.
    MeshLab has no source argument and takes the current *selection*, so
    ``compute_selection_by_condition_per_vertex`` pins it to the source vertex and the answer is
    read off ``vertex_scalar_array()``, exactly what the benchmark does.

    Both sources, because the boundary condition only shows from inside an open mesh: from
    ``saddle_graded``'s middle, igl's boundary average is 4.5e-2 of the range off MeshLab, and
    the unique-edge timestep 2.4e-4 off -- the mutation probes, the second asserted here.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = len(mesh_tm.vertices)
    source_index = 0 if source == "first" else n_vertices // 2 + 17
    sources_wp = wp.array([source_index], dtype=wp.int32, device=mesh_wp.device)
    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.compute_selection_by_condition_per_vertex(condselect=f"(vi == {source_index})")
    meshset_pml.compute_scalar_by_heat_geodesic_distance_from_selection_per_vertex()
    distance_pml = np.asarray(meshset_pml.current_mesh().vertex_scalar_array())
    scale = float(np.ptp(distance_pml))
    assert scale > 1.0  # non-vacuity: the reference propagated

    distance_wp = od.heat.heat_geodesic(mesh_wp.points, mesh_wp.indices, sources_wp)
    assert np.allclose(distance_wp.numpy(), distance_pml, rtol=0.0, atol=1e-5 * scale)

    if not mesh_tm.is_watertight:
        mean_unique = float(np.mean(mesh_tm.edges_unique_length))
        unique_wp = od.heat.heat_geodesic(
            mesh_wp.points, mesh_wp.indices, sources_wp, t=mean_unique**2
        )
        assert np.abs(unique_wp.numpy() - distance_pml).max() > 1e-4 * scale


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("heat_geodesic", "potpourri3d")
@pytest.mark.parity("heat_geodesic_conditioning", "potpourri3d")
def test_heat_geodesic_matches_potpourri3d_plain(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class C: geometry-central's heat method, which regularizes its Poisson solve.

    ``potpourri3d.MeshHeatMethodDistanceSolver(use_robust=False)`` makes MeshLab's mass and
    boundary choices and igl's unique-edge timestep, which ordito is handed here as an explicit
    ``t``. What keeps it from Class A is its Poisson step: geometry-central factors ``L + 1e-6 I``
    rather than the singular ``L`` -- rebuilt in SciPy with that term the field equals
    potpourri3d's to 1e-14, and without it the gap is exactly the one measured here. ordito leaves
    the term out on purpose: it is an absolute shift of a dimensionless operator whose smallest
    non-zero eigenvalue falls with resolution, so it stops the method converging. Measured on unit
    icospheres against the exact great-circle distance, ordito against potpourri3d: 0.051 / 0.051
    at 642 vertices, 0.019 / 0.020 at 10 k, 0.014 / 0.018 at 41 k, **0.011 / 0.027** at 164 k.

    An error norm against the mesh diameter, mean and maximum held separately so a single blown-up
    vertex cannot hide inside a mean. Measured mean / max: 6.4e-06 / 1.3e-05 on
    ``sphere_irregular``, 3.0e-05 / 6.5e-05 on ``saddle_graded``, both devices; bounds **2e-4 /
    7e-4**, 3x the worst. Mutation probes: a timestep 10 % off either way scores mean 9.4e-04 /
    max 3.4e-03 at best (4.7x / 4.9x past), and a field scaled by **1.001** scores mean 2.9e-04 /
    5.5e-04 (1.5x / 2.8x past), so a 0.1 % scale error is caught. **Bug class excluded:** a wrong
    timestep or a wrong mass lumping, both smooth, monotone and zero at the source.

    Distinct from ``test_robust_heat_geodesic_matches_potpourri3d``, which runs both sides with
    ``use_robust=True``: potpourri3d's robust path also flips to an intrinsic Delaunay
    triangulation, so the two solve on different triangulations.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    sources_wp = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=mesh_wp.device)
    mean_unique = float(np.mean(mesh_tm.edges_unique_length))
    distance_wp = od.heat.heat_geodesic(
        mesh_wp.points, mesh_wp.indices, sources_wp, t=mean_unique**2
    ).numpy()
    distance_pp = np.asarray(
        pp3d.MeshHeatMethodDistanceSolver(
            np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64),
            np.ascontiguousarray(mesh_tm.faces, dtype=np.int32),
            use_robust=False,
        ).compute_distance(0)
    )

    diameter = float(np.linalg.norm(mesh_tm.vertices.max(axis=0) - mesh_tm.vertices.min(axis=0)))
    assert distance_pp.max() > 0.1 * diameter  # non-vacuity: the reference propagated
    error = np.abs(distance_wp - distance_pp)
    assert error.mean() < 2e-4 * diameter
    assert error.max() < 7e-4 * diameter


@pytest.mark.parametrize(
    ("mesh_name", "euclidean_bound"),
    [
        ("sphere_irregular", True),
        ("saddle_graded", False),
        ("sphere_well_shaped_open", True),
        ("torus_irregular", True),
    ],
)
@pytest.mark.parity("heat_geodesic", "pyvista")
def test_heat_geodesic_is_bounded_by_the_graph_distance(
    request: pytest.FixtureRequest, mesh_name: str, euclidean_bound: bool
) -> None:
    """
    Class C, a two-sided bound on a value with no correspondence to compare against.

    VTK's ``geodesic_distance`` is ``vtkDijkstraGraphGeodesicPath`` -- the shortest path along mesh
    *edges*, so it is an **upper** bound on the true geodesic (a path confined to edges cannot beat
    one free to cross faces), while the straight-line distance is a **lower** bound on it. The heat
    method returns a smoothed approximation of the quantity in between, which is why this is a bound
    and not an ``allclose``: nothing here is the same number.

    **Bug class excluded:** a field on the wrong *scale*. A wrong timestep, a missing mass lumping
    or a lost square root all leave the field smooth, monotone and zero at the source -- so every
    self-consistency test in this module still passes -- while moving its magnitude, and the upper
    bound is sharp enough to see that. It bounds the *true* geodesic, which the heat method only
    approximates: on ``sphere_irregular`` it overshoots the graph distance by up to 6.6 % (2.479
    against 2.324, where ``igl.exact_geodesic`` reads 2.309 and potpourri3d's identical method
    2.479), so the bound carries a 10 % slack for the method's own error; a 1.5x scaling still
    fails it everywhere.

    The lower bound is checked only at the Euclidean-**farthest** vertex, and that restriction is
    the finding rather than a convenience: at short range the heat method *undershoots* the
    straight-line distance, measured 0.106 against 0.413 on ``sphere_irregular`` (its obtuse
    triangles' spurious minimum), 0.018 against 0.041 on ``torus_irregular`` and 0.509 against
    0.683 on ``sphere_well_shaped_open``. So "heat >= Euclidean" is false in general and true where
    the two are far apart -- margins there are 32 % / 28 % / 26 % on those three. On
    ``saddle_graded`` it is false even at the farthest pair (below).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = int(mesh_tm.vertices.shape[0])

    mesh_pv = trimesh_to_pyvista(mesh_tm)
    sources_wp = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=mesh_wp.device)
    heat_np = od.heat.heat_geodesic(
        mesh_wp.points, mesh_wp.indices, sources_wp, use_robust=False
    ).numpy()

    rng = np.random.default_rng(3)
    targets_np = rng.choice(np.arange(1, n_vertices), size=min(20, n_vertices - 1), replace=False)
    for target in targets_np:
        graph_pv = float(mesh_pv.geodesic_distance(0, int(target)))
        assert graph_pv > 0.0  # the reference answered, so the bound is not vacuous
        assert heat_np[int(target)] <= 1.1 * graph_pv

    # The lower bound bites only at range -- see the docstring -- and only where the Euclidean
    # distance sits further below the geodesic than the method's own error. Not on
    # ``saddle_graded``: corner to corner the straight line (2.828) is 0.6 % short of the exact
    # geodesic (2.846, ``igl.exact_geodesic``) while the heat method lands 1.5 % short -- ordito at
    # 2.8039, potpourri3d's identical method at 2.8032 -- so there it is the method's error, not a
    # scale bug, that crosses the line.
    farthest = int(np.argmax(np.linalg.norm(mesh_tm.vertices - mesh_tm.vertices[0], axis=1)))
    euclidean_np = float(np.linalg.norm(mesh_tm.vertices[farthest] - mesh_tm.vertices[0]))
    # The same 10 % slack as above: on ``torus_irregular`` the farthest vertex reads 4.614 against
    # a graph distance of 4.576 and an exact 4.322, and potpourri3d's identical method 4.614.
    assert heat_np[farthest] <= 1.1 * float(mesh_pv.geodesic_distance(0, farthest))
    if euclidean_bound:
        assert euclidean_np <= heat_np[farthest]


# --- method="potpourri3d": geometry-central's heat method, plain and on its intrinsic cover ---
@pytest.mark.parametrize("use_robust", [False, True], ids=["plain", "robust"])
@pytest.mark.parametrize("mesh_name", [*MESHES, "torus_irregular_holes", "mobius"])
@pytest.mark.parity("heat_geodesic_potpourri3d", "potpourri3d")
def test_heat_geodesic_potpourri3d_method_matches_potpourri3d(
    request: pytest.FixtureRequest, mesh_name: str, use_robust: bool
) -> None:
    """
    Class A: ``method="potpourri3d"`` equals ``potpourri3d.MeshHeatMethodDistanceSolver``.

    Per vertex, from two sources, with the flag on both sides. ``plain`` is geometry-central's
    method on the mesh, its Poisson solve regularized by ``1e-6 I``; ``robust`` (potpourri3d's
    default) runs it on the mollified tufted cover flipped to intrinsic Delaunay, which ordito
    flips in parallel rounds where geometry-central walks a queue. Measured worst gap 5.7e-7 of
    the range (``plain`` on ``sphere_irregular``, the settled solves' accuracy); ``robust`` 3.6e-11
    to 5.0e-8. ``torus_irregular_holes`` flips rim edges, which on the cover makes faces with a
    repeated vertex (asserted below); ``mobius`` glues a non-orientable pair front to back.

    Non-vacuity: each flag's answer is not the other configuration's -- the regularization and the
    flips each move the field past the tolerance (asserted against ordito's unregularized method and
    potpourri3d's other flag).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.ascontiguousarray(mesh_tm.faces, dtype=np.int32)
    sources_np = np.array([0, len(vertices_np) // 2], dtype=np.int32)
    sources_wp = wp.array(sources_np, dtype=wp.int32, device=mesh_wp.device)
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    distance_wp = od.heat.heat_geodesic(
        mesh, sources_wp, use_robust=use_robust, method="potpourri3d"
    ).numpy()
    distance_pp = np.asarray(
        pp3d.MeshHeatMethodDistanceSolver(
            vertices_np, faces_np, use_robust=use_robust
        ).compute_distance_multisource(sources_np.astype(np.int64))
    )
    other_pp = np.asarray(
        pp3d.MeshHeatMethodDistanceSolver(
            vertices_np, faces_np, use_robust=not use_robust
        ).compute_distance_multisource(sources_np.astype(np.int64))
    )
    assert np.ptp(distance_pp) > 1.0
    assert np.allclose(distance_wp, distance_pp, rtol=1e-5, atol=1e-5)
    assert not np.allclose(other_pp, distance_pp, rtol=1e-5, atol=1e-5)
    if use_robust:
        solver = mesh.heat_solver(use_robust=True, method="potpourri3d")
        cover = solver._cover  # pyright: ignore[reportPrivateUsage]
        assert cover is not None
        rows = cover[0].numpy().reshape(-1, 3)
        repeated = np.count_nonzero(
            (rows[:, 0] == rows[:, 1]) | (rows[:, 1] == rows[:, 2]) | (rows[:, 2] == rows[:, 0])
        )
        assert (repeated > 0) == (mesh_name == "torus_irregular_holes")
    else:
        mean_unique = float(np.mean(mesh_tm.edges_unique_length))
        unregularized_wp = od.heat.heat_geodesic(
            mesh_wp.points, mesh_wp.indices, sources_wp, t=mean_unique**2
        ).numpy()
        assert not np.allclose(unregularized_wp, distance_pp, rtol=1e-5, atol=1e-5)


def _three_page_book(width: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Three 6 x 6 grid pages of ``width`` sharing their spine: five edges of three faces each.

    A narrow page makes the faces along the spine obtuse there, so the tufted cover's flips cross
    the non-manifold edges and the cover's gluing of their three faces decides the answer.
    """
    n = 6
    index: dict[tuple[int, ...], int] = {}
    vertices: list[list[float]] = []
    faces: list[list[int]] = []

    def vertex(page: int, i: int, j: int) -> int:
        key = (-1, j) if i == 0 else (page, i, j)
        if key not in index:
            angle = 2.0 * np.pi * page / 3 + 0.3 * page
            r = width * i / (n - 1)
            index[key] = len(vertices)
            vertices.append(
                [
                    r * np.cos(angle),
                    r * np.sin(angle) + 0.05 * np.sin(3.0 * r) * (page - 1),
                    j / (n - 1) + 0.03 * i * j * (page % 2),
                ]
            )
        return index[key]

    for page in range(3):
        for i in range(n - 1):
            for j in range(n - 1):
                a, b = vertex(page, i, j), vertex(page, i + 1, j)
                c, d = vertex(page, i + 1, j + 1), vertex(page, i, j + 1)
                quad = [[a, b, c], [a, c, d]] if (i + j + page) % 2 else [[a, b, d], [b, c, d]]
                faces += quad
    vertices_np = np.array(vertices, dtype=np.float32).astype(np.float64)
    return vertices_np, np.array(faces, dtype=np.int32)


@pytest.mark.parametrize("use_robust", [False, True], ids=["plain", "robust"])
def test_heat_geodesic_potpourri3d_method_matches_potpourri3d_on_a_nonmanifold_edge(
    device: str, use_robust: bool
) -> None:
    """
    Class A: three pages on one spine, where geometry-central chains the spine's faces.

    ``buildIntrinsicTuftedCover`` glues an edge of three faces into one cycle of copies in its
    halfedge order; gluing each face to its own back copy instead (a rim's gluing) measured 0.4 %
    to 1.5 % of the range off potpourri3d here, the chain 2e-8 to 4e-8. The spine's obtuse faces
    flip across it, so the gluing decides the answer. ``plain`` is the summed non-manifold
    Laplacian both sides assemble.
    """
    vertices_np, faces_np = _three_page_book(0.15)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.ravel(), device)
    for source in (0, 7):
        distance_wp = od.heat.heat_geodesic(
            vertices_wp,
            faces_wp,
            wp.array([source], dtype=wp.int32, device=device),
            use_robust=use_robust,
            method="potpourri3d",
        ).numpy()
        distance_pp = np.asarray(
            pp3d.MeshHeatMethodDistanceSolver(
                vertices_np, faces_np, use_robust=use_robust
            ).compute_distance(source)
        )
        assert np.ptp(distance_pp) > 0.5
        assert np.allclose(distance_wp, distance_pp, rtol=1e-5, atol=1e-5)


def test_robust_heat_geodesic_survives_a_degenerate_triangle(
    device: str, sliver_patch: tuple[np.ndarray, np.ndarray, wp.array[wp.vec3], wp.array[wp.int32]]
) -> None:
    _, _, vertices_wp, faces_wp = sliver_patch
    sources_wp = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=device)

    plain = od.heat.heat_geodesic(vertices_wp, faces_wp, sources_wp).numpy()
    robust = od.heat.heat_geodesic(vertices_wp, faces_wp, sources_wp, use_robust=True).numpy()

    # Both are finite: the cotangent assembly refuses to divide by a degenerate face's zero area.
    # What ``use_robust`` buys is *accuracy* -- the plain operator loses that face's edge couplings
    # (see ``test_robust_laplacian_keeps_couplings_the_plain_one_drops``), so its distance across
    # the collapsed edge is worse. Vertices 0 and 1 are one unit apart in a straight line.
    assert np.isfinite(plain).all()
    assert np.isfinite(robust).all()
    assert robust[0] == pytest.approx(0.0, abs=1e-6)
    assert abs(robust[1] - 1.0) < abs(plain[1] - 1.0)


# --------------------------------------------------------------------------
# heat_signed_distance
# --------------------------------------------------------------------------


def _one_ring_cycle(
    mesh_tm: tm.Trimesh, mesh_wp: wp.Mesh, which: int = 0
) -> tuple[int, np.ndarray, wp.array[wp.int32]]:
    """
    Return an interior vertex and the counter-clockwise cycle of its neighbours, host and device.

    The centre has to be an *interior* vertex: a boundary vertex's fan is open, so its neighbours do
    not close into a cycle and the last "segment" would be a chord across the surface rather than an
    edge — which both this method and the reference read as a different curve entirely.
    """
    ring, offsets, is_boundary = (
        array.numpy()
        for array in od.halfedge.vertex_one_rings(mesh_wp.indices, n_vertices=len(mesh_tm.vertices))
    )
    interior = np.flatnonzero(~is_boundary)
    center = int(interior[which % len(interior)])
    faces_np = np.asarray(mesh_tm.faces)
    halfedges = ring[offsets[center] : offsets[center + 1]]
    curve_np = np.array([faces_np[h // 3][(h % 3 + 1) % 3] for h in halfedges], dtype=np.int32)
    return center, curve_np, wp.array(curve_np, dtype=wp.int32, device=mesh_wp.device)


def _distance_pp(
    mesh_tm: tm.Trimesh, curve: np.ndarray, level_set_constraint: str = "ZeroSet"
) -> np.ndarray:
    solver_pp = pp3d.MeshSignedHeatSolver(
        np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64),
        np.ascontiguousarray(mesh_tm.faces, dtype=np.int32),
    )
    # A closed curve repeats its first point: given ``curve`` alone, potpourri3d reads an open
    # path and drops the closing segment that ``heat_signed_distance(closed=True)`` keeps.
    closed = [*curve.tolist(), int(curve[0])]
    return np.asarray(
        solver_pp.compute_distance(
            [[(int(vertex), []) for vertex in closed]], level_set_constraint=level_set_constraint
        )
    )


# ---------------------------------------------------------------------------
# fast_marching_distance
# ---------------------------------------------------------------------------

_FLT_MAX = float(np.finfo(np.float32).max)
"""``computeSurfaceDistances``' "unreached": its default ``maxDist`` too, so no cut-off."""


def _surface_distances_meshlib(mesh_tm: tm.Trimesh, sources: list[int], updates: int) -> np.ndarray:
    """``computeSurfaceDistances`` from ``sources``, uncut, ``updates`` re-openings a vertex."""
    mesh_ml = trimesh_to_meshlib(mesh_tm)
    flags_np = np.zeros(len(mesh_tm.vertices), dtype=bool)
    flags_np[sources] = True
    starts_ml = mm.VertBitSet(numpy_to_meshlib_bitset(flags_np))
    return meshlib_scalars_to_numpy(
        mm.computeSurfaceDistances(mesh_ml, starts_ml, maxVertUpdates=updates)
    )


# One source on well-shaped meshes: every vertex is reached from the one start and no face update
# is rejected, which is where the reference's serial front and the call's rounds meet (below).
_FAST_MARCHING_WELL_SHAPED = ["sphere_well_shaped", "torus_well_shaped", "sphere_well_shaped_open"]


@pytest.mark.parametrize("sources", ["first", "middle"])
@pytest.mark.parametrize("mesh_name", _FAST_MARCHING_WELL_SHAPED)
@pytest.mark.parity("fast_marching_distance", "meshlib")
def test_fast_marching_distance_matches_meshlib(
    request: pytest.FixtureRequest, mesh_name: str, sources: str
) -> None:
    """
    Class A: MeshLib's ``computeSurfaceDistances`` from one source, uncapped.

    MeshLib pops the nearest vertex and offers a face only where an edge did not lower the
    neighbour, reading the corners as they then stand; the call offers every update each round to
    the fixpoint. From one source every vertex's distance comes from that start, so the face
    update is always the circular field around it, and on well-shaped meshes, where no update is
    rejected, the order MeshLib visits in decides nothing: measured equal bit for bit on the CPU
    in every case here, within 2.3e-8 of the range on CUDA (fused multiply-adds). The hard
    fixtures break that premise (MeshLib's answer there follows its ring and queue order:
    0.6 % of the range on ``sphere_irregular`` from vertex 0), and so do several starts on any
    mesh; ``test_fast_marching_distance_tracks_meshlib_from_several_starts`` covers both.

    ``maxVertUpdates=255`` is uncapped in MeshLib 3.2: its update counter is a signed ``char``, so
    the ``>= 255`` cap never trips.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = len(mesh_tm.vertices)
    sources_np = np.array({"first": [0], "middle": [n_vertices // 2]}[sources], dtype=np.int32)

    distance_ml = _surface_distances_meshlib(mesh_tm, sources_np.tolist(), 255)
    distance_wp = od.heat.fast_marching_distance(
        mesh_wp.points, mesh_wp.indices, wp.array(sources_np, dtype=wp.int32, device=mesh_wp.device)
    ).numpy()

    assert np.all(distance_ml < _FLT_MAX)  # every vertex reached: one component
    assert np.ptp(distance_ml) > 1.0
    assert np.allclose(distance_wp, distance_ml, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("starts", ["three", "line", "region"])
@pytest.mark.parametrize("mesh_name", [*MESHES, "torus_irregular_holes"])
@pytest.mark.parity("fast_marching_distance", "meshlib")
def test_fast_marching_distance_tracks_meshlib_from_several_starts(
    request: pytest.FixtureRequest, mesh_name: str, starts: str
) -> None:
    """
    Class C (the field's gap and its accuracy against the exact geodesic distance): several starts.

    Three far-apart sources, a line of sources (a shortest edge path between two far vertices) and
    a region (a vertex and its ring), on the hard fixtures. Here MeshLib's answer follows the order
    its serial front visits vertices in, which no order-free front reproduces (see
    ``test_fast_marching_distance_matches_meshlib``), so the comparison is of what both
    approximate: the median relative error to ``igl.exact_geodesic`` (MMP) over vertices beyond 5 %
    of the range, which must stay within 1.35x MeshLib's, and the largest gap between the two
    fields, within 14 % of the range. Measured (CPU): ratios 0.84-1.12, gaps up to 4.6 % of the
    range (``sphere_irregular``, three sources; ``saddle_graded`` within 2.4e-4 everywhere).

    Excludes a front that ignores where a distance came from: mutation probe, the plane-wave
    front this method ran before (MeshLib 3.1's), at ratios 1.9-880x on every point and line case
    here, with a gap of 15 % of the range on ``sphere_irregular`` from three sources. Near a
    region both fronts take the plane wave (ratios 1.00-1.07), so those cases bound the region
    handling rather than tell the two apart.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.asarray(mesh_tm.faces, dtype=np.int64)
    n_vertices = len(vertices_np)
    if starts == "three":
        chosen = [0, n_vertices // 3, n_vertices // 2]
    elif starts == "line":
        edges_np = np.asarray(mesh_tm.edges_unique)
        lengths_np = np.linalg.norm(
            vertices_np[edges_np[:, 0]] - vertices_np[edges_np[:, 1]], axis=1
        )
        graph = sp.coo_matrix(
            (lengths_np, (edges_np[:, 0], edges_np[:, 1])), shape=(n_vertices, n_vertices)
        )
        _, predecessors_np = scipy.sparse.csgraph.dijkstra(
            graph.tocsr(), directed=False, indices=np.array([0]), return_predecessors=True
        )
        predecessors = np.asarray(predecessors_np)[0]
        chosen = [n_vertices // 2]
        while chosen[-1] != 0:
            chosen.append(int(predecessors[chosen[-1]]))
        assert len(chosen) >= 2  # a line: at least one start edge (one on the holed torus)
    else:
        chosen = sorted({n_vertices // 3} | set(mesh_tm.vertex_neighbors[n_vertices // 3]))
    sources_np = np.array(chosen, dtype=np.int32)

    distance_ml = _surface_distances_meshlib(mesh_tm, chosen, 255)
    distance_wp = od.heat.fast_marching_distance(
        mesh_wp.points, mesh_wp.indices, wp.array(sources_np, dtype=wp.int32, device=mesh_wp.device)
    ).numpy()
    exact_igl = np.asarray(
        igl.exact_geodesic(
            vertices_np,
            faces_np,
            sources_np.astype(np.int64),
            np.array([], dtype=np.int64),
            np.arange(n_vertices, dtype=np.int64),
            np.array([], dtype=np.int64),
        ),
        dtype=np.float64,
    )

    scale = float(np.ptp(distance_ml))
    assert np.all(distance_ml < _FLT_MAX)  # non-vacuity: one reached component
    assert scale > 0.5
    far = exact_igl > 0.05 * exact_igl.max()

    def median_error(field: np.ndarray) -> float:
        return float(np.median(np.abs(field[far] - exact_igl[far]) / exact_igl[far]))

    assert median_error(distance_wp) <= 1.35 * median_error(distance_ml)
    assert np.abs(distance_wp - distance_ml).max() <= 0.14 * scale


def test_fast_marching_distance_is_not_the_capped_front(
    torus_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a parity assert: MeshLib's default re-opening cap leaves a different field.

    The serial front re-opens a vertex each time a face update lowers it after it was popped; at
    the default ``maxVertUpdates=3`` it stops, keeping a distance a further round would lower, so
    which vertices keep one depends on the queue's order. Measured from vertex 0 on
    ``torus_irregular``: up to 5.7e-3 of the range above the uncapped field, never below it.
    """
    mesh_tm, mesh_wp = torus_irregular
    capped_ml = _surface_distances_meshlib(mesh_tm, [0], 3)
    distance_wp = od.heat.fast_marching_distance(
        mesh_wp.points, mesh_wp.indices, wp.array([0], dtype=wp.int32, device=mesh_wp.device)
    ).numpy()
    gap = capped_ml - distance_wp
    assert gap.max() > 1e-3 * np.ptp(capped_ml)
    assert gap.min() > -1e-5 * np.ptp(capped_ml)


@pytest.mark.parity("fast_marching_distance", "meshlib")
def test_fast_marching_distance_leaves_other_components_unreached(
    sphere_irregular_hollow: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class B: MeshLib's ``FLT_MAX`` "unreached" read as ``inf``.

    ``sphere_irregular_hollow`` is two shells; a source on one never reaches the other, and the
    reached shell still agrees to the standard tolerance.
    """
    mesh_tm, mesh_wp = sphere_irregular_hollow
    distance_ml = _surface_distances_meshlib(mesh_tm, [0], 255)
    distance_wp = od.heat.fast_marching_distance(
        mesh_wp.points, mesh_wp.indices, wp.array([0], dtype=wp.int32, device=mesh_wp.device)
    ).numpy()

    unreached_ml = distance_ml == _FLT_MAX
    assert 0 < unreached_ml.sum() < len(distance_ml)  # both shells present
    assert np.array_equal(np.isinf(distance_wp), unreached_ml)
    assert np.allclose(distance_wp[~unreached_ml], distance_ml[~unreached_ml], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("sources", ["one", "line", "scattered"])
@pytest.mark.parametrize("scattered_positions", [False, True])
def test_fast_marching_distance_skips_only_faces_at_rest(
    monkeypatch: pytest.MonkeyPatch, scattered_positions: bool, sources: str
) -> None:
    """
    Ordito against ordito: the CUDA rounds that skip blocks at rest against every face each round.

    The oracle is the CPU's one-thread loop launched on CUDA, whose rounds visit every face, so the
    two agree bit for bit. With its vertices moved to random places a mesh keeps its faces and loses
    its locality: blocks of faces then read more patches than they can list and are never skipped,
    which the test asserts of one input and denies of the other.
    """
    if not wp.is_cuda_available():
        pytest.skip("the block rounds run on CUDA only")
    device = "cuda:0"
    vertices, faces = od.creation.icosphere(subdivisions=3, device=device)
    rng = np.random.default_rng(0)
    if scattered_positions:
        points_np = rng.random((vertices.size, 3)).astype(np.float32)
        vertices = wp.array(points_np, dtype=wp.vec3, device=device)
    starts_np = {
        "one": np.array([7]),
        "line": faces.numpy()[:4],
        "scattered": rng.choice(vertices.size, 12, replace=False),
    }[sources]
    starts = wp.array(starts_np.astype(np.int32), dtype=wp.int32, device=device)

    listed: list[wp.array[Any]] = []
    launch_tiled = _launch.launch_tiled

    def recorded(kernel: Any, *args: Any, **kwargs: Any) -> Any:
        if kernel is kernel_heat.front_block_patches:
            listed.append(kwargs["outputs"][0])
        return launch_tiled(kernel, *args, **kwargs)

    monkeypatch.setattr(_launch, "launch_tiled", recorded)
    distance_wp = od.heat.fast_marching_distance(vertices, faces, starts).numpy()
    (patches,) = listed
    never_skipped = patches.numpy()[:, 0] == int(kernel_heat.FRONT_AWAKE)
    assert np.any(never_skipped) == scattered_positions

    def every_face(
        vertices: wp.array[wp.vec3],
        faces: wp.array[wp.int32],
        starts: tuple[wp.array[Any], ...],
        keys: wp.array[Any],
    ) -> None:
        state = wp.array([0, 1, 0], dtype=wp.int32, device=device)
        wp.launch(
            kernel_heat.fast_marching_rounds_serial,
            dim=1,
            inputs=[vertices, faces, *starts, vertices.size, keys, wp.clone(keys), state],
            device=device,
        )

    monkeypatch.setattr(od.heat, "_march_front", every_face)
    expected = od.heat.fast_marching_distance(vertices, faces, starts).numpy()
    assert np.ptp(expected) > 0.1
    assert np.array_equal(distance_wp, expected)


def _geodesic_distance_pymeshlab(mesh_tm: tm.Trimesh, sources: list[int]) -> np.ndarray:
    """MeshLab's geodesic front from the ``sources`` selection, uncut (no ``maxdistance``)."""
    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.compute_selection_by_condition_per_vertex(
        condselect=" || ".join(f"(vi == {source})" for source in sources)
    )
    meshset_pml.compute_scalar_by_geodesic_distance_from_selection_per_vertex(
        maxdistance=ml.PureValue(math.inf)
    )
    return np.asarray(meshset_pml.current_mesh().vertex_scalar_array())


@pytest.mark.parametrize("sources", ["first", "middle", "three"])
@pytest.mark.parametrize("mesh_name", [*MESHES, "torus_irregular", "torus_irregular_holes"])
@pytest.mark.parity("fast_marching_distance_meshlab", "pymeshlab")
def test_fast_marching_distance_meshlab_matches_pymeshlab(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, mesh_name: str, sources: str
) -> None:
    """
    Class A: MeshLab's geodesic front from one source or three, vertex for vertex.

    vcg's ``Geodesic::Visit`` pops vertices nearest first and offers each neighbour the face
    unfolding (or the edge where its tests reject it), reading each partner's distance as the
    queue holds it then; the call pops in the queue's order. From three sources an offer unfolds
    across a face only when both its corners were reached from the same source, and vcg labels a
    vertex with whichever source's front lowered it last, in its heap's pop order; the call pops
    in that order, so the labels and the field follow. Measured worst **5.1e-8** of the range from
    one source and **3.8e-8** from three, over the fixtures and both devices: the ``float32``
    rounding of the returned ``float64`` field. On the scan meshes the same holds (dragon,
    happy_buddha and bunny from vertex 0: no vertex over 1e-7 of the range off pymeshlab);
    rounds relaxing every face against the previous round's distances, which the call ran until
    2026-11-01, settled 46 dragon vertices more than 1e-5 of the range off from one source, and
    1.75e-2 of the range off on ``saddle_graded`` near where three sources' regions meet.

    The default ``"meshlib"`` front is no probe for this comparison: from one source it now takes
    the same circular field (within 1.5e-7 of the range on ``saddle_graded`` from vertex 0), and the
    two part only where their rejection tests and seams differ.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = len(mesh_tm.vertices)
    chosen = {
        "first": [0],
        "middle": [n_vertices // 2],
        "three": [0, n_vertices // 3, n_vertices // 2],
    }[sources]
    distance_pml = _geodesic_distance_pymeshlab(mesh_tm, chosen)
    scale = float(np.ptp(distance_pml))
    assert scale > (1.0 if len(chosen) == 1 else 0.5)  # non-vacuity: the reference propagated
    assert np.count_nonzero(distance_pml == 0.0) == len(chosen)  # every vertex reached

    # On CUDA one source on a mesh this small runs on the host; the second round takes the device's
    # own loop.
    sources_wp = wp.array(chosen, dtype=wp.int32, device=mesh_wp.device)
    for host_max in (od.heat._ORDERED_FRONT_HOST_MAX, 0):  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(od.heat, "_ORDERED_FRONT_HOST_MAX", host_max)
        distance_wp = od.heat.fast_marching_distance(
            mesh_wp.points, mesh_wp.indices, sources_wp, method="meshlab"
        ).numpy()
        assert np.allclose(distance_wp, distance_pml, rtol=0.0, atol=1e-5 * scale)


@pytest.mark.parametrize("n_sources", [1, 3])
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "torus_irregular"])
def test_fast_marching_distance_meshlab_is_independent_of_its_layout(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, mesh_name: str, n_sources: int
) -> None:
    """
    Ordito against ordito: every launch layout gives one field, bit for bit.

    On CUDA a pop spreads its offers over a block's lanes and rechecks each lane's partner against
    the earlier lanes' offers until none moves, where one lane walks them in vcg's order; blocks
    stride over the front. The pymeshlab comparison pins the default layout; this pins the lanes'
    recheck to the one-lane walk and the result to the block count. A pop owns its 1-ring for the
    step and lowers by an exact ``atomic_min``, so every layout must give the same bits; three
    sources take the relabelling pass too. On the CPU device the steps run as one lane whatever
    the layout. Mutation probe: dropping the recheck (each lane keeps its first offer) fails both
    three-source CUDA cases; on these meshes no single-source pop chains its offers far enough to
    move a bit (on dragon it puts 388 vertices more than 1e-5 of the range off MeshLab).
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = mesh_wp.points.shape[0]
    sources_wp = wp.array(
        [0, n_vertices // 3, n_vertices // 2][:n_sources], dtype=wp.int32, device=mesh_wp.device
    )
    monkeypatch.setattr(od.heat, "_ORDERED_FRONT_HOST_MAX", 0)  # keep one source on the device
    fields = []
    for lanes, blocks in ((32, 1 << 12), (1, 1 << 12), (32, 1), (8, 64)):
        monkeypatch.setattr(od.heat, "_ORDERED_FRONT_LANES", lanes)
        monkeypatch.setattr(od.heat, "_ORDERED_FRONT_BLOCKS", blocks)
        fields.append(
            od.heat.fast_marching_distance(
                mesh_wp.points, mesh_wp.indices, sources_wp, method="meshlab"
            ).numpy()
        )
    assert np.isfinite(fields[0]).all()
    for field in fields[1:]:
        assert np.array_equal(field.view(np.uint32), fields[0].view(np.uint32))


@pytest.mark.parity("fast_marching_distance_meshlab", "pymeshlab")
def test_fast_marching_distance_meshlab_leaves_other_components_unreached(
    sphere_irregular_hollow: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class B: MeshLab's unreached vertices, which its filter sets to zero, read as ``inf``.

    ``sphere_irregular_hollow`` is two shells; a source on one never reaches the other, and the
    reached shell still agrees to the standard tolerance.
    """
    mesh_tm, mesh_wp = sphere_irregular_hollow
    distance_pml = _geodesic_distance_pymeshlab(mesh_tm, [0])
    distance_wp = od.heat.fast_marching_distance(
        mesh_wp.points,
        mesh_wp.indices,
        wp.array([0], dtype=wp.int32, device=mesh_wp.device),
        method="meshlab",
    ).numpy()

    unreached_wp = np.isinf(distance_wp)
    assert 0 < unreached_wp.sum() < len(distance_wp)  # both shells present
    assert np.all(distance_pml[unreached_wp] == 0.0)
    assert np.allclose(distance_wp[~unreached_wp], distance_pml[~unreached_wp], atol=1e-5)


@pytest.mark.parametrize("method", ["meshlib", "meshlab"])
def test_fast_marching_distance_edge_cases(device: str, method: od.heat.FastMarchingMethod) -> None:
    """
    Not a library comparison: the guards, and the degenerate inputs that skip the rounds.

    No source leaves every vertex unreached; a mesh with no faces reaches only its sources; an
    out-of-range source and an unknown method raise.
    """
    mesh_wp = trimesh_to_warp(tm.creation.icosphere(subdivisions=1), device)
    n_vertices = mesh_wp.points.shape[0]
    none_wp = warp_empty(0, wp.int32, device)
    assert np.all(
        np.isinf(
            od.heat.fast_marching_distance(
                mesh_wp.points, mesh_wp.indices, none_wp, method=method
            ).numpy()
        )
    )

    no_faces_wp = warp_empty(0, wp.int32, device)
    alone_np = od.heat.fast_marching_distance(
        mesh_wp.points, no_faces_wp, wp.array([2, 5], dtype=wp.int32, device=device), method=method
    ).numpy()
    assert alone_np[2] == alone_np[5] == 0.0
    assert np.isinf(np.delete(alone_np, [2, 5])).all()

    with pytest.raises(ValueError, match=r"every entry of sources must be a vertex index"):
        od.heat.fast_marching_distance(
            mesh_wp.points,
            mesh_wp.indices,
            wp.array([n_vertices], dtype=wp.int32, device=device),
            method=method,
        )
    with pytest.raises(ValueError, match="method must be 'meshlib' or 'meshlab'"):
        od.heat.fast_marching_distance(
            mesh_wp.points,
            mesh_wp.indices,
            none_wp,
            method="potpourri3d",  # pyright: ignore[reportArgumentType]
        )


# ---------------------------------------------------------------------------
# heat_signed_distance
# ---------------------------------------------------------------------------


# ``cave_cube`` and ``half_torus`` are left out, for the same reason as in the vector heat section
# below: every one of their faces carries an edge whose two opposite angles are right angles, so
# that edge's cotangent weight is exactly zero. potpourri3d cannot even factor ``cave_cube`` (it
# returns NaN), and on ``half_torus`` the two libraries agree only to a correlation of 0.39 — both
# are solving a degenerate problem there and degrade differently. The structural tests below still
# cover ``half_torus``, and they pass.
@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
@pytest.mark.parity(
    "heat_signed_distance_constraint",
    "potpourri3d",
    benchmarked=False,
    reason="potpourri3d is already timed in the heat_signed_distance group and this is the same "
    "compute_distance call with one keyword changed, so a second row would time the identical "
    "solve under a second name. What the constraint costs is the delta between the two ids, which "
    "is a ordito-internal question; whether it is *honoured* is what this checks.",
)
@pytest.mark.parametrize(
    ("level_set_constraint", "constraint_pp"), [("zero_set", "ZeroSet"), ("none", "None")]
)
def test_heat_signed_distance_level_set_constraint_matches_potpourri3d(
    request: pytest.FixtureRequest, mesh_name: str, level_set_constraint: str, constraint_pp: str
) -> None:
    """
    Class C (correlation plus a mean-error bound), on both settings of the constraint.

    Same statistic and same reasoning as
    [`test_heat_signed_distance_matches_potpourri3d`] -- the two boundary handlings differ at the
    curve, so no vertex-wise tolerance exists -- but parametrized over the keyword the
    ``heat_signed_distance_constraint`` benchmark group is an axis on. potpourri3d spells the same
    two settings ``"ZeroSet"`` and ``"None"`` and honours them the same way.

    **The constraint is observable, which is what keeps this from being one comparison run twice.**
    Under ``zero_set`` both libraries pin the curve to exactly ``0.0``; under ``none`` neither does,
    and the measured on-curve magnitudes on this fixture are 6.37e-02 (ordito) and 3.57e-02
    (potpourri3d). So the last two asserts fail if either side silently ignores the keyword -- the
    bug this exists for, and one a correlation bound alone would pass, since the two fields
    correlate 0.9981 and 0.9980 respectively, i.e. the *statistic does not separate the two modes
    at all*. The 1e-3 floor is 36x below the smaller measured magnitude.

    **Measured on ``saddle_graded``, both devices:** correlation **0.9981 / 0.9980** (``zero_set``
    / ``none``) against a **0.995** bar (2.6x the gap from 1), mean error **1.5 % / 1.9 %** of the
    diagonal against the 5 % bar. **Mutation probe:** shuffling one side drops the correlation to
    0.003 and raises the mean error to 19 %; scaling ordito's field by 1.05 leaves the
    correlation untouched (it is scale-invariant) and the mean error at 0.9 %, so on this fixture a
    small scale error is the one thing the pair cannot see, and the sibling's ``sphere_irregular``
    row (where x1.05 fails the bar) carries it.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    _, curve_np, curve_wp = _one_ring_cycle(mesh_tm, mesh_wp)

    distance_wp = od.heat.heat_signed_distance(
        mesh_wp.points, mesh_wp.indices, curve_wp, level_set_constraint=level_set_constraint
    ).numpy()
    distance_pp = _distance_pp(mesh_tm, curve_np, level_set_constraint=constraint_pp)

    scale = float(np.linalg.norm(mesh_tm.vertices.max(axis=0) - mesh_tm.vertices.min(axis=0)))
    assert np.corrcoef(distance_wp, distance_pp)[0, 1] > 0.995
    assert np.abs(distance_wp - distance_pp).mean() < 0.05 * scale

    # The keyword really took, on both sides: pinned to zero, or demonstrably not pinned.
    on_curve_wp = np.abs(distance_wp[curve_np]).max()
    on_curve_pp = np.abs(distance_pp[curve_np]).max()
    if level_set_constraint == "zero_set":
        assert on_curve_wp == 0.0
        assert on_curve_pp == 0.0
    else:
        assert on_curve_wp > 1e-3
        assert on_curve_pp > 1e-3


# Not ``sphere_irregular``: there the reference is the less accurate side. Against
# ``igl.exact_geodesic`` to the curve's vertices, |ordito| correlates 0.991 with a mean error of
# 2.8 % of the range, potpourri3d's ``MeshSignedHeatSolver`` (no robust option) 0.975 and 7.6 %
# (0.70 and 27 % on its 1 500-vertex form), so the comparison there measures the reference.
@pytest.mark.parametrize("mesh_name", ["sphere_irregular"])
@pytest.mark.parity("heat_signed_distance", "potpourri3d")
@pytest.mark.parity("heat_signed_distance_conditioning", "potpourri3d")
def test_heat_signed_distance_matches_potpourri3d(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class C (correlation plus a mean-error bound): the two fields have no correspondence to assert.

    Both sides solve the same continuous problem but through different boundary handling at the
    curve, so a vertex-wise ``allclose`` is not available at any tolerance -- what *is* shared is
    the sign convention and the shape of the field. The bug class this excludes is the one that
    matters here: a sign flip, a scale error, or a field ignoring the curve would each break the
    correlation bar or a mean error under 4.2 % of the mesh diagonal.

    **Measured on ``sphere_irregular``, both devices:** correlation **0.972** against a **0.93**
    bar (2.5x the gap from 1), mean error **3.7 %** of the diagonal against the 4.2 % bar -- only
    1.14x headroom, and deliberately not loosened: the gap is the *reference's* error (see the
    comment above the parametrize), so a looser bar would hide ordito drifting toward it, and the
    bar is what sees a 5 % scale error (below). The curve is handed to potpourri3d closed, its
    first vertex repeated; given the ring alone it drops the closing segment (4.4 % then).
    Matching it vertex for vertex takes geometry-central's construction, which diffuses an
    edge-based (Crouzeix-Raviart) vector field from the curve's edges at a quarter of this
    method's time step.

    **Mutation probe**, and it shows the two statistics are complementary rather than redundant
    -- neither alone excludes the whole bug class:

    | mutation             | correlation      | mean error vs the 4.2 % bar  |
    |----------------------|------------------|------------------------------|
    | shuffle one side     | -0.02 -- **fails** | 19.5 % -- **fails**        |
    | negate one side      | -0.972 -- **fails** | 48 % -- **fails**         |
    | scale ordito x1.05   | unchanged (scale-invariant) | 4.7 % -- **fails** |

    So the correlation catches the sign flip and the error bound catches the scale error, which is
    the division of labour claimed above. The ``saddle_graded`` comparison is the ``zero_set`` arm
    of [`test_heat_signed_distance_level_set_constraint_matches_potpourri3d`] -- the default
    constraint and the same statistics -- so it runs there, once.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    _, curve_np, curve_wp = _one_ring_cycle(mesh_tm, mesh_wp)

    distance_wp = od.heat.heat_signed_distance(mesh_wp.points, mesh_wp.indices, curve_wp).numpy()
    distance_pp = _distance_pp(mesh_tm, curve_np)

    # Same sign convention (a counter-clockwise curve encloses the positive side) and the same field
    # to a few percent of the mesh scale.
    scale = float(np.linalg.norm(mesh_tm.vertices.max(axis=0) - mesh_tm.vertices.min(axis=0)))
    assert np.corrcoef(distance_wp, distance_pp)[0, 1] > 0.93
    assert np.abs(distance_wp - distance_pp).mean() < 0.042 * scale


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
@pytest.mark.parametrize(
    ("level_set_constraint", "constraint_pp"), [("zero_set", "ZeroSet"), ("none", "None")]
)
@pytest.mark.parity("heat_signed_distance_potpourri3d", "potpourri3d")
def test_heat_signed_distance_potpourri3d_method_matches_potpourri3d(
    request: pytest.FixtureRequest, mesh_name: str, level_set_constraint: str, constraint_pp: str
) -> None:
    """
    Class A: ``method="potpourri3d"`` equals ``potpourri3d.MeshSignedHeatSolver``, per vertex.

    Both run geometry-central's discretization -- the curve's normals on its edges, the
    Crouzeix-Raviart vector heat system at ``t = (h / 2) ** 2``, a face-sampled divergence and the
    cotangent Poisson solve -- on the same triangulation, under both level-set constraints.

    **Measured worst absolute difference**, against a field range of 4.5 (``sphere_irregular``)
    and 2.6 (``saddle_graded``): CUDA 3.5e-08 / 9.0e-10, CPU 8.5e-08 / 1.1e-09, either constraint.
    **Mutation probes** (CUDA): the vertex method's time step ``t = h ** 2`` is off by 1.33 / 0.16;
    under ``none``, shifting by the mean over the curve's vertices instead of along its segments is
    off by 5.0e-04 / 3.7e-03, 50x the tolerance. The reference is not vacuous: its range exceeds
    1, it takes both signs, and under ``none`` it is not pinned on the curve (7.0e-02 / 3.6e-02).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    _, curve_np, curve_wp = _one_ring_cycle(mesh_tm, mesh_wp)

    distance_wp = od.heat.heat_signed_distance(
        mesh_wp.points,
        mesh_wp.indices,
        curve_wp,
        level_set_constraint=level_set_constraint,
        method="potpourri3d",
    ).numpy()
    distance_pp = _distance_pp(mesh_tm, curve_np, level_set_constraint=constraint_pp)

    assert np.ptp(distance_pp) > 1.0
    assert distance_pp.min() < 0.0 < distance_pp.max()
    if level_set_constraint == "none":
        assert np.abs(distance_pp[curve_np]).max() > 1e-2
    assert np.allclose(distance_wp, distance_pp, rtol=1e-5, atol=1e-5)


def test_heat_signed_distance_potpourri3d_method_two_curves_match_potpourri3d(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A: two curves through ``curve_offsets``, each closed, against potpourri3d's two curves.

    The packed path (each entry finding its curve in the offsets) and, under ``none``, the shift
    along both curves at once. **Measured worst absolute difference** on a range of 4.5: CUDA
    2.9e-08 / 2.7e-08 (``zero_set`` / ``none``), CPU 6.1e-08 / 6.3e-08. Not vacuous: the two
    curves' fields differ (asserted against the first curve alone).
    """
    mesh_tm, mesh_wp = sphere_irregular
    _, first, first_wp = _one_ring_cycle(mesh_tm, mesh_wp, which=0)
    _, second, _ = _one_ring_cycle(mesh_tm, mesh_wp, which=5)
    packed = wp.array(np.concatenate([first, second]), dtype=wp.int32, device=mesh_wp.device)
    offsets = wp.array(
        np.array([0, len(first), len(first) + len(second)], dtype=np.int32),
        dtype=wp.int32,
        device=mesh_wp.device,
    )
    solver_pp = pp3d.MeshSignedHeatSolver(
        np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64),
        np.ascontiguousarray(mesh_tm.faces, dtype=np.int32),
    )
    curves_pp = [[(int(v), []) for v in [*curve, curve[0]]] for curve in (first, second)]
    for level_set_constraint, constraint_pp in (("zero_set", "ZeroSet"), ("none", "None")):
        both_wp = od.heat.heat_signed_distance(
            mesh_wp.points,
            mesh_wp.indices,
            packed,
            offsets,
            level_set_constraint=level_set_constraint,
            method="potpourri3d",
        ).numpy()
        first_only_wp = od.heat.heat_signed_distance(
            mesh_wp.points,
            mesh_wp.indices,
            first_wp,
            level_set_constraint=level_set_constraint,
            method="potpourri3d",
        ).numpy()
        both_pp = np.asarray(
            solver_pp.compute_distance(curves_pp, level_set_constraint=constraint_pp)
        )
        assert not np.allclose(both_pp, first_only_wp, rtol=1e-2, atol=1e-2)
        assert np.allclose(both_wp, both_pp, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(("columns", "underflows"), [(400, False), (600, True), (1200, True)])
def test_heat_signed_distance_potpourri3d_method_outlasts_geometry_centrals_time(
    device: str, columns: int, underflows: bool
) -> None:
    """
    Not a library comparison: potpourri3d is wrong on these strips itself; the oracle is exact.

    The oracle is the distance along the strip. A ring around a vertex near one end of a
    ``columns x 5`` strip of spacing 0.1. At geometry-central's ``t = (h / 2) ** 2``, passed
    explicitly, the diffused edge field falls below the ``float64`` range before the far end of
    the 600-column strip (about 1 200 edge-graph hops): the call warns, and the far end reads
    about 50 where it lies about 60 from the ring. The 400-column strip is the boundary's other
    side: no warning, the right distance. The default time lengthens on the 600-column strip
    (its diagonal spans 1 200 half-edges, past the 400 the floor allows) and is right on both,
    silently. The default method's own time (``h ** 2``) lengthens on the 1 200-column strip,
    where it read 24 off a range of 120 before. potpourri3d's own direct solve is already wrong
    at 400 columns (25.3 at the far end), the claim the warning makes; asserted on every strip.
    """
    vertices, faces = od.creation.grid(
        count=(columns, 5), extents=(0.1 * columns, 0.5), device=device
    )
    vertices_np = vertices.numpy().astype(np.float64)
    faces_np = faces.numpy().reshape(-1, 3)
    center = int(np.argmin((vertices_np[:, 0] - vertices_np[:, 0].min() - 0.2) ** 2
                           + vertices_np[:, 1] ** 2))  # fmt: skip
    following = {}
    for face in faces_np:
        if center in face:
            k = int(np.flatnonzero(face == center)[0])
            following[int(face[(k + 1) % 3])] = int(face[(k + 2) % 3])
    ring = [next(iter(following))]
    while len(ring) < len(following):
        ring.append(following[ring[-1]])
    ring_wp = wp.array(np.array(ring, dtype=np.int32), dtype=wp.int32, device=device)
    far = np.flatnonzero(vertices_np[:, 0] == vertices_np[:, 0].max())
    # The far column's distance to the ring, which reaches 0.1 along the strip from its centre.
    expected = vertices_np[far, 0] - vertices_np[center, 0] - 0.1

    # geometry-central's time, (h / 2) ** 2 over the mean unique-edge length (diagonals included).
    mean_length = tm.Trimesh(vertices_np, faces_np, process=False).edges_unique_length.mean()
    geometry_central = float(0.25 * mean_length**2)

    def underflow_warnings(caught: list[warnings.WarningMessage]) -> int:
        return sum("fell below the float64 range" in str(w.message) for w in caught)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        short_wp = od.heat.heat_signed_distance(
            vertices, faces, ring_wp, t=geometry_central, method="potpourri3d"
        )
    assert underflow_warnings(caught) == (1 if underflows else 0)
    assert np.allclose(-short_wp.numpy()[far], expected, rtol=1e-2) != underflows

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        edges_wp = od.heat.heat_signed_distance(vertices, faces, ring_wp, method="potpourri3d")
        vertex_wp = od.heat.heat_signed_distance(vertices, faces, ring_wp)
    assert underflow_warnings(caught) == 0
    assert np.allclose(-edges_wp.numpy()[far], expected, rtol=1e-2)
    assert np.allclose(-vertex_wp.numpy()[far], expected, rtol=1e-2)

    solver_pp = pp3d.MeshSignedHeatSolver(vertices_np, np.ascontiguousarray(faces_np))
    distance_pp = np.asarray(
        solver_pp.compute_distance(
            [[(v, []) for v in [*ring, ring[0]]]], level_set_constraint="ZeroSet"
        )
    )
    assert not np.allclose(-distance_pp[far], expected, rtol=0.1)


@pytest.mark.parametrize("mesh_name", MESHES)
def test_signed_distance_magnitude_is_the_unsigned_distance(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    _, _, curve_wp = _one_ring_cycle(mesh_tm, mesh_wp)

    signed = od.heat.heat_signed_distance(mesh_wp.points, mesh_wp.indices, curve_wp).numpy()
    unsigned = od.heat.heat_geodesic(mesh_wp.points, mesh_wp.indices, curve_wp).numpy()

    # Two independent solves — a vector diffusion plus Poisson against a scalar diffusion plus
    # Poisson — that have to agree about *how far* the curve is, whatever they say about which side.
    # Measured 2.6% of the span on ``icosahedron`` and 9.9% on ``hemisphere``, where the unsigned
    # method's Neumann boundary and the signed field's behaviour at the rim pull apart.
    span = float(unsigned.max())
    assert np.abs(np.abs(signed) - unsigned).mean() < 0.15 * span


@pytest.mark.parametrize("mesh_name", MESHES)
def test_signed_distance_is_positive_inside_the_curve(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    center, curve_np, curve_wp = _one_ring_cycle(mesh_tm, mesh_wp)

    distance = od.heat.heat_signed_distance(mesh_wp.points, mesh_wp.indices, curve_wp).numpy()

    # The ring encloses exactly one vertex, and the sign convention puts that side positive; every
    # other vertex is outside it and must come out negative.
    assert distance[center] > 0.0
    outside = np.ones(len(mesh_tm.vertices), dtype=bool)
    outside[curve_np] = False
    outside[center] = False
    assert (distance[outside] < 0.0).all()


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_reversing_the_curve_negates_the_field(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    _, curve_np, _ = _one_ring_cycle(mesh_tm, mesh_wp)

    forward = od.heat.heat_signed_distance(
        mesh_wp.points, mesh_wp.indices, wp.array(curve_np, dtype=wp.int32, device=mesh_wp.device)
    ).numpy()
    backward = od.heat.heat_signed_distance(
        mesh_wp.points,
        mesh_wp.indices,
        wp.array(curve_np[::-1].copy(), dtype=wp.int32, device=mesh_wp.device),
    ).numpy()

    # Orientation *is* the sign: nothing else about the source changed.
    assert np.allclose(forward, -backward, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular"])
def test_zero_set_constraint_pins_the_curve(request: pytest.FixtureRequest, mesh_name: str) -> None:
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    _, curve_np, curve_wp = _one_ring_cycle(mesh_tm, mesh_wp)

    pinned = od.heat.heat_signed_distance(
        mesh_wp.points, mesh_wp.indices, curve_wp, level_set_constraint="zero_set"
    ).numpy()
    shifted = od.heat.heat_signed_distance(
        mesh_wp.points, mesh_wp.indices, curve_wp, level_set_constraint="none"
    ).numpy()

    # ``zero_set`` pins exactly; ``none`` only centres the curve's mean, so individual curve
    # vertices
    # sit slightly off zero.
    assert np.array_equal(pinned[curve_np], np.zeros(len(curve_np)))
    assert abs(shifted[curve_np].mean()) < 1e-9
    # Both agree away from the curve, where the constraint does not act.
    span = float(np.abs(pinned).max())
    assert np.abs(pinned - shifted).mean() < 0.1 * span


def test_multiple_curves_via_offsets(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    mesh_tm, mesh_wp = sphere_irregular
    _, first, first_wp = _one_ring_cycle(mesh_tm, mesh_wp, which=0)
    _, second, _ = _one_ring_cycle(mesh_tm, mesh_wp, which=5)
    packed = wp.array(np.concatenate([first, second]), dtype=wp.int32, device=mesh_wp.device)
    offsets = wp.array(
        np.array([0, len(first), len(first) + len(second)], dtype=np.int32),
        dtype=wp.int32,
        device=mesh_wp.device,
    )

    both = od.heat.heat_signed_distance(mesh_wp.points, mesh_wp.indices, packed, offsets).numpy()
    only_first = od.heat.heat_signed_distance(mesh_wp.points, mesh_wp.indices, first_wp).numpy()

    # Two sources pin two zero sets, so the combined field differs from either alone but still
    # vanishes on both curves.
    assert np.array_equal(both[np.concatenate([first, second])], np.zeros(len(first) + len(second)))
    assert not np.allclose(both, only_first, rtol=1e-2, atol=1e-2)


def test_open_curve_still_changes_sign_across_itself(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    mesh_tm, mesh_wp = sphere_irregular
    _, curve_np, _ = _one_ring_cycle(mesh_tm, mesh_wp)
    curve_np = curve_np[:3]
    curve_wp = wp.array(curve_np, dtype=wp.int32, device=mesh_wp.device)

    # An open curve has no inside, so the far field means nothing — but the method does not need a
    # closed curve to run, and the result must still be finite and vanish on the source.
    distance = od.heat.heat_signed_distance(
        mesh_wp.points, mesh_wp.indices, curve_wp, closed=False
    ).numpy()
    assert np.isfinite(distance).all()
    assert np.array_equal(distance[curve_np], np.zeros(len(curve_np)))
    assert distance.min() < 0.0 < distance.max()


def test_heat_signed_distance_is_zero_when_the_curve_pins_every_vertex(device: str) -> None:
    """
    Not a library comparison: a curve through every vertex leaves no free vertex to solve for.

    The zero-set constraint pins the curve's vertices to zero, so a lone triangle's boundary curve
    pins the whole mesh and the field is zero, with no Poisson solve over an empty system.
    """
    vertices_wp = points_to_warp(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), device
    )
    faces_wp = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    curve_wp = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    distance_wp = od.heat.heat_signed_distance(vertices_wp, faces_wp, curve_wp)
    assert np.array_equal(distance_wp.numpy(), np.zeros(3))


@pytest.mark.parametrize(
    ("argument", "value"), [("level_set_constraint", "Multiple"), ("method", "dense_eikonal")]
)
def test_heat_signed_distance_rejects_unknown_options(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], argument: str, value: str
) -> None:
    """Not a library comparison: an off-menu ``level_set_constraint`` or ``method`` raises."""
    _, mesh_wp = sphere_irregular
    with pytest.raises(ValueError, match=argument):
        od.heat.heat_signed_distance(
            mesh_wp.points,
            mesh_wp.indices,
            wp.array(np.array([0, 1], dtype=np.int32), dtype=wp.int32, device=mesh_wp.device),
            **{argument: value},  # pyright: ignore[reportArgumentType]
        )


# --------------------------------------------------------------------------
# vector_heat_operators / extend_scalar / transport_tangent_vectors / log_map
# --------------------------------------------------------------------------


def _solver_pp(mesh_tm: tm.Trimesh) -> pp3d.MeshVectorHeatSolver:
    return pp3d.MeshVectorHeatSolver(
        np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64),
        np.ascontiguousarray(mesh_tm.faces, dtype=np.int32),
        use_intrinsic_delaunay=False,
    )


def _to_world(tangent: np.ndarray, basis_x: np.ndarray, basis_y: np.ndarray) -> np.ndarray:
    return tangent[:, 0:1] * basis_x + tangent[:, 1:2] * basis_y


def _unit_transport_source(device: wp.DeviceLike) -> tuple[wp.array[wp.int32], wp.array[wp.vec2]]:
    """Vertex 0 as the single source, carrying the unit vector ``(1, 0)`` of its own frame."""
    return (
        wp.array([0], dtype=wp.int32, device=device),
        wp.array([[1.0, 0.0]], dtype=wp.vec2, device=device),
    )


# ---------------------------------------------------------------------------
# extend_scalar
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("extend_scalar", "potpourri3d")
def test_extend_scalar_matches_potpourri3d(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: a scalar field carries no gauge, so this is the one vector-heat comparison that is.

    Everything else in this module measures a *tangent* quantity, which agrees only up to a rotation
    about the normal. ``extend_scalar`` returns numbers, so it is compared elementwise,
    which makes it the test pinning the shared diffusion machinery all the others build on.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = len(mesh_tm.vertices)
    sources_np = np.array([0, n_vertices // 3, 2 * n_vertices // 3], dtype=np.int32)
    values_np = np.array([1.0, 2.0, 5.0])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        extended_wp = od.heat.extend_scalar(
            mesh_wp.points,
            mesh_wp.indices,
            wp.array(sources_np, dtype=wp.int32, device=mesh_wp.device),
            wp.array(values_np, dtype=wp.float64, device=mesh_wp.device),
        )
    extended_pp = np.asarray(
        _solver_pp(mesh_tm).extend_scalar(sources_np.tolist(), values_np.tolist())
    )

    # Nothing here depends on a frame, so this one is a direct comparison. The two libraries solve
    # the same system differently (conjugate gradient against a Cholesky factorization).
    #
    # ``icosahedron`` and ``hemisphere`` agree to the last bit. ``half_torus`` has exactly one
    # vertex of 544 outside the band, at 0.065 on a source range of [1, 5]; the rest agree to a mean
    # of 3.3e-4. That one vertex is *not* a regression from the timestep convention, which is worth
    # recording because it looks like one: sweeping ``t`` around the default shows the mean error
    # has a clean minimum exactly at the ``mean_unique_edge_length`` value used here --
    # 0.00085 / 0.00059 / **0.00033** / 0.00051 / 0.00153 at t x 0.995 / 0.998 / 1.000 / 1.002 /
    # 1.011 of it -- so this is the timestep geometry-central uses, and the per-face average
    # (x1.011) is 4.6x worse on the mean. The *maximum* falls monotonically across that whole
    # sweep and so tracks nothing: it is one vertex in a steep part of the field that smooths out
    # as t grows.
    #
    # Hence a mean-and-fraction bound rather than a max-only one, and no widening of the band for
    # all 544 to absorb a single point.
    within_band = np.abs(extended_wp.numpy() - extended_pp) <= 2e-2 + 1e-2 * np.abs(extended_pp)
    assert within_band.mean() > 0.99
    assert np.abs(extended_wp.numpy() - extended_pp).max() < 0.1
    assert np.abs(extended_wp.numpy() - extended_pp).mean() < 1e-3
    # No range invariant here: both fixtures carry negative cotangent weights, and there the ratio
    # of two diffusions is not a convex combination. On ``sphere_irregular`` it reaches 5.43 for
    # sources in [1, 5], and geometry-central on the same discretization returns the same value to
    # 2.3e-5; the invariant is asserted on ``icosphere(5)`` in the far-field test below. What is
    # asserted is the warning: exactly when the field leaves the source range (``sphere_irregular``
    # does, ``saddle_graded`` stays inside), so a vacuous arm cannot pass.
    excess = max(extended_wp.numpy().max() - 5.0, 1.0 - extended_wp.numpy().min())
    warned = any("extend_scalar:" in str(w.message) for w in caught)
    assert warned == (excess > 4e-6)
    assert warned == (mesh_name == "sphere_irregular")


def test_extend_scalar_matches_potpourri3d_far_from_the_sources(
    device: str, icosphere5: Icosphere5
) -> None:
    """
    Class A on ``icosphere(5)``: the extension has a value everywhere, not only near its sources.

    The far-field counterpart of the comparison above, which runs on fixtures too small to have a
    far field (see ``test_heat_geodesic_matches_igl_far_from_the_sources`` for why). The extension
    used to return zero wherever the diffused indicator fell below ``1e-12`` of its maximum, which
    on this sphere was most of it: mean error 1.39 on a source range of [1, 3]. Measured agreement
    now below 1e-6.
    """
    mesh_tm, vertices_wp, faces_wp = icosphere5
    sources_np = np.array([0, len(mesh_tm.vertices) // 2], dtype=np.int32)
    values_np = np.array([1.0, 3.0])
    extended_wp = od.heat.extend_scalar(
        vertices_wp,
        faces_wp,
        wp.array(sources_np, dtype=wp.int32, device=device),
        wp.array(values_np, dtype=wp.float64, device=device),
    ).numpy()
    extended_pp = np.asarray(
        _solver_pp(mesh_tm).extend_scalar(sources_np.tolist(), values_np.tolist())
    )
    assert np.ptp(extended_pp) > 1.9
    assert np.abs(extended_wp - extended_pp).max() < 1e-3
    # The extension interpolates where every cotangent weight is non-negative, as on this Delaunay
    # sphere: ``M - tL`` is then an M-matrix, both diffusions are non-negative and their ratio is a
    # convex combination of the source values, so it never leaves their range.
    assert extended_wp.min() >= values_np.min() - 1e-6
    assert extended_wp.max() <= values_np.max() + 1e-6


def test_extend_scalar_single_source_is_constant(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    _, mesh_wp = sphere_irregular
    extended = od.heat.extend_scalar(
        mesh_wp.points,
        mesh_wp.indices,
        wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=mesh_wp.device),
        wp.array(np.array([3.5]), dtype=wp.float64, device=mesh_wp.device),
    )
    # One source has nothing to blend against, so its value must fill the surface.
    assert np.allclose(extended.numpy(), 3.5, rtol=1e-6, atol=1e-6)


def test_extend_scalar_without_a_source_extends_nothing(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: with no source the indicator is zero everywhere, so is the field.

    potpourri3d needs at least one source. Every vertex then has no value to extend, which is
    the zero field, and no range to leave, so nothing warns.
    """
    _, mesh_wp = sphere_irregular
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        extended = od.heat.extend_scalar(
            mesh_wp.points,
            mesh_wp.indices,
            warp_empty(0, wp.int32, mesh_wp.device),
            warp_empty(0, wp.float64, mesh_wp.device),
        )
    assert np.array_equal(extended.numpy(), np.zeros(mesh_wp.points.size))


# ---------------------------------------------------------------------------
# transport_tangent_vectors
# ---------------------------------------------------------------------------


def test_transport_on_a_flat_patch_is_constant(device: str) -> None:
    # Parallel transport across a plane is the identity, so the transported field must be one
    # constant
    # world vector. Away from the rim, where the angle sum is exactly 2*pi and the intrinsic
    # flattening is trivial, that is exact.
    size = 9
    grid_x, grid_y = np.meshgrid(np.linspace(0.0, 1.0, size), np.linspace(0.0, 1.0, size))
    vertices_np = np.stack([grid_x.ravel(), grid_y.ravel(), np.zeros(size * size)], axis=1)
    faces_np = np.array(
        [
            quad
            for row in range(size - 1)
            for column in range(size - 1)
            for quad in (
                [row * size + column, row * size + column + 1, (row + 1) * size + column + 1],
                [row * size + column, (row + 1) * size + column + 1, (row + 1) * size + column],
            )
        ],
        dtype=np.int32,
    )
    vertices_wp = points_to_warp(vertices_np, device)
    faces_wp = wp.array(faces_np.reshape(-1), dtype=wp.int32, device=device)

    transported, _ = od.heat.transport_tangent_vectors(
        vertices_wp,
        faces_wp,
        wp.array(np.array([size * size // 2], dtype=np.int32), dtype=wp.int32, device=device),
        wp.array(np.array([[1.0, 0.0]], dtype=np.float32), dtype=wp.vec2, device=device),
    )
    basis_x, basis_y, _ = (
        basis.numpy() for basis in od.tangent_space.vertex_tangent_frames(vertices_wp, faces_wp)
    )
    world = _to_world(transported.numpy(), basis_x, basis_y)
    world /= np.linalg.norm(world, axis=1, keepdims=True)

    interior = ~od.halfedge.vertex_one_rings(faces_wp, n_vertices=len(vertices_np))[2].numpy()
    reference = world[interior][0]
    assert np.allclose(world[interior] @ reference, 1.0, rtol=1e-4, atol=1e-4)
    # Magnitude is carried by the scalar extension, so it is preserved everywhere.
    assert np.allclose(
        np.linalg.norm(_to_world(transported.numpy(), basis_x, basis_y), axis=1),
        1.0,
        rtol=1e-4,
        atol=1e-4,
    )


# ``cave_cube`` is left out: potpourri3d returns NaN on it. Its quad faces are split by diagonals
# whose two opposite angles are both right angles, so those cotangent weights are exactly zero and
# geometry-central's direct factorization of the connection Laplacian fails ("factorization
# failed"). It is covered by the disconnected-component test below instead.
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded", "torus_irregular"])
@pytest.mark.parity("transport_tangent_vectors", "potpourri3d")
@pytest.mark.parity("vector_heat_scale", "potpourri3d")
def test_transport_tangent_vectors_matches_potpourri3d(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A: potpourri3d's transported vectors against ordito's, component for component.

    Both express a tangent vector by its normalized polar angle -- the fan's corner angles rescaled
    to a full turn (half a turn at a boundary vertex) -- from the same angle 0, geometry-central's
    (see ``tests/test_tangent_space.py::test_vertex_tangent_frames_match_potpourri3d``), so the
    same source vector goes in on both sides and the components compare directly. Measured worst
    direction difference over every vertex, from the first interior vertex: **5.1e-4** degrees on
    ``sphere_irregular`` (median 3.3e-5), 3.0e-4 on ``saddle_graded``, 2.6e-4 on
    ``torus_irregular``. The bound is 1e-2 degrees as an elementwise bound on the unit vectors
    (1.7e-4).

    **Mutation probe:** measuring angles from the ring's first halfedge instead (ordito's earlier
    gauge) puts the two a median 75 / 7.0 / 76 degrees apart on those fixtures, worst 175-180.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    solver_pp = _solver_pp(mesh_tm)

    border = np.asarray(igl.is_border_vertex(mesh_tm.faces.astype(np.int64)), dtype=bool)
    sources = [int(np.flatnonzero(~border)[0])]
    if border.any():
        sources.append(int(np.flatnonzero(border)[0]))
    for source in sources:
        transported_wp, _ = od.heat.transport_tangent_vectors(
            mesh_wp.points,
            mesh_wp.indices,
            wp.array(np.array([source], dtype=np.int32), dtype=wp.int32, device=mesh_wp.device),
            points_to_warp_uv(np.array([[1.0, 0.0]], dtype=np.float32), mesh_wp.device),
        )
        transported_pp = np.asarray(solver_pp.transport_tangent_vectors([source], [[1.0, 0.0]]))
        transported = transported_wp.numpy()
        assert np.allclose(np.linalg.norm(transported, axis=1), 1.0, rtol=1e-4, atol=1e-4)
        assert np.allclose(transported, transported_pp, rtol=0.0, atol=np.radians(1e-2))


def test_transport_on_a_graded_mesh_matches_a_direct_solve(
    device: str, graded_saddle: GradedSaddle
) -> None:
    """
    Class A at 1e-3 degrees: transported directions against ``scipy``'s solve of the same system.

    The direction of a transported vector is the direction of the diffused vector field at that
    vertex (the magnitude extension only rescales it), so the reference is ``spsolve`` on
    ``vector_heat_operators``' own system. The settle rule used to stop this solve on round-off:
    the median direction was 4.8e-3 degrees off and the worst 180 degrees. Measured agreement
    2.4e-6 degrees after the backward-error fallback.
    """
    _, _, vertices_wp, faces_wp = graded_saddle
    n_vertices = vertices_wp.size
    mesh = od.Trimesh(vertices_wp, faces_wp)
    operators = mesh.vector_heat_operators
    offsets = operators[0].offsets.numpy()[: n_vertices + 1]
    system_sp = sp.bsr_matrix(
        (
            operators[0].values.numpy()[: offsets[-1]],
            operators[0].columns.numpy()[: offsets[-1]],
            offsets,
        ),
        shape=(2 * n_vertices, 2 * n_vertices),
    )
    rhs_np = np.zeros(2 * n_vertices)
    rhs_np[0] = 1.0
    field_np = spla.spsolve(system_sp.tocsc(), rhs_np)
    expected = field_np[0::2] + 1j * field_np[1::2]
    sources_wp = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=device)
    vectors_wp = wp.array(np.array([[1.0, 0.0]], dtype=np.float32), dtype=wp.vec2, device=device)
    transported_wp, resolved_wp = od.heat.transport_tangent_vectors(mesh, sources_wp, vectors_wp)
    transported = transported_wp.numpy()
    resolved = resolved_wp.numpy()
    angle = np.degrees(np.abs(np.angle((transported[:, 0] + 1j * transported[:, 1]) / expected)))
    assert resolved.all()
    assert angle.max() < 1e-3


@pytest.mark.parametrize("mesh_name", ["sphere_irregular"])
def test_transport_preserves_source_magnitudes(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    _, mesh_wp = request.getfixturevalue(mesh_name)
    magnitude = 2.5
    transported, _ = od.heat.transport_tangent_vectors(
        mesh_wp.points,
        mesh_wp.indices,
        wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=mesh_wp.device),
        wp.array(
            np.array([[0.0, magnitude]], dtype=np.float32), dtype=wp.vec2, device=mesh_wp.device
        ),
    )
    # A single source's magnitude is extended as a constant, so every transported vector has it.
    assert np.allclose(np.linalg.norm(transported.numpy(), axis=1), magnitude, rtol=1e-4, atol=1e-4)


def test_transport_does_not_cross_components(
    sphere_irregular_hollow: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: nothing is transported across the gap between two components.

    ``sphere_irregular_hollow`` is an irregular shell inside another: two components, and the
    source (vertex 0) lies on the 200-vertex inner one. The 500 vertices of the other shell must
    come back at zero rather than with a smeared value, and the validity mask is exactly
    "reachable": measured, every reachable vertex at unit length (to 6e-8) and resolved, every
    other exactly zero and unresolved. (The other way a direction fails to exist, a symmetric
    cut-locus point, is ``cave_cube``'s and has its own test below.)
    """
    _, mesh_wp = sphere_irregular_hollow
    transported, resolved = od.heat.transport_tangent_vectors(
        mesh_wp.points, mesh_wp.indices, *_unit_transport_source(mesh_wp.device)
    )

    magnitude = np.linalg.norm(transported.numpy(), axis=1)
    labels = od.graph.connected_component_labels_from_edges(
        od.edges.edges_unique(mesh_wp.indices)[0], mesh_wp.points.size
    ).numpy()
    reachable = labels == labels[0]

    assert np.isfinite(magnitude).all()
    # Both components are populated, so neither half of the comparison is vacuous.
    assert 0 < reachable.sum() < reachable.size
    assert np.allclose(magnitude[reachable], 1.0, rtol=1e-4, atol=1e-4)
    assert np.allclose(magnitude[~reachable], 0.0, rtol=1e-6, atol=1e-6)
    assert np.array_equal(resolved.numpy(), reachable)


def test_transport_cancels_at_a_symmetric_cut_locus_point(
    cave_cube: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class C: the transported direction at a symmetric cut-locus point is a cancellation.

    There is nothing to compare the answer against — the quantity *is* the cancellation — so the
    statistic is a stability one: how far the unit direction at the antipodal corner moves when the
    symmetry causing the cancellation is broken by a vertex jitter, against how far every other
    vertex of the same shell moves under the identical perturbation. It excludes "that corner is
    merely the farthest from the source", which would move it no more than its neighbours move.

    Margins, measured over five jitter seeds on both devices: the antipode moves 1.000 (CPU, where
    the unperturbed answer is the zero vector) to 1.99 (CUDA), against a 0.25 threshold — 4x. Every
    other vertex moves a median 0.0007-0.0034 and at most 0.0089, against a 0.02 threshold — 5.9x.
    The two populations are 112x apart at their closest.

    Premise, and why the fixture is ``cave_cube``: an exactly symmetric cut-locus point. The outer
    shell's corner diagonally opposite the source has three-fold symmetry about the body diagonal,
    so the three shortest paths deliver copies of the source vector 120 degrees apart whose sum is
    exactly zero -- 0.0 at diffusion times 1e-3, 1e-2 and 1e-1 (not short-time underflow),
    unchanged by rotating the source vector. What survives is round-off, and the devices round
    differently: CPU returns exactly zero and is scaled to zero, CUDA 8.7e-09 of the field maximum,
    scaled to unit length. No irregular fixture has an exact symmetry to cancel on.
    """
    _, mesh_wp = cave_cube
    sources_wp, vectors_wp = _unit_transport_source(mesh_wp.device)
    positions_np = mesh_wp.points.numpy()
    antipode = int(np.argmin(np.linalg.norm(positions_np + positions_np[0], axis=1)))

    def _directions(points_np: np.ndarray) -> np.ndarray:
        transported, _ = od.heat.transport_tangent_vectors(
            points_to_warp(points_np, mesh_wp.device), mesh_wp.indices, sources_wp, vectors_wp
        )
        norm = np.linalg.norm(transported.numpy(), axis=1, keepdims=True)
        return transported.numpy() / np.where(norm > 0.0, norm, 1.0)

    jitter = np.random.default_rng(20260810).normal(scale=1e-3, size=positions_np.shape)
    moved = np.linalg.norm(_directions(positions_np) - _directions(positions_np + jitter), axis=1)
    labels = od.graph.connected_component_labels_from_edges(
        od.edges.edges_unique(mesh_wp.indices)[0], mesh_wp.points.size
    ).numpy()
    others = (labels == labels[0]) & (np.arange(moved.size) != antipode)

    assert others.sum() == 7
    assert np.median(moved[others]) < 0.02
    assert moved[antipode] > 0.25


@pytest.mark.parametrize("scale", [1e-3, 1e5])
def test_transport_is_invariant_to_mesh_scale(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], scale: float
) -> None:
    """
    Class A: the same surface in different units transports to the same tangent field.

    Both fields the solver divides by — the direction field and the source indicator — carry the
    mesh's scale as ~1/scale^2, so the cutoff that decides "has this vanished?" has to be relative
    to the field. Against an absolute cutoff the failure is a *silent* zero field rather than an
    error: 43 of this fixture's 97 vertices came back at zero magnitude at scale 1e5, and 0 do now.
    """
    _, mesh_wp = saddle_graded
    sources_wp, vectors_wp = _unit_transport_source(mesh_wp.device)
    unit, _ = od.heat.transport_tangent_vectors(
        mesh_wp.points, mesh_wp.indices, sources_wp, vectors_wp
    )
    rescaled, _ = od.heat.transport_tangent_vectors(
        points_to_warp(mesh_wp.points.numpy() * scale, mesh_wp.device),
        mesh_wp.indices,
        sources_wp,
        vectors_wp,
    )

    # Non-vacuous on both sides: every vertex of the unit-scale field is resolved, so a zeroed
    # rescaled field cannot pass the comparison by matching zeros against zeros.
    assert np.allclose(np.linalg.norm(unit.numpy(), axis=1), 1.0, rtol=1e-4, atol=1e-4)
    assert np.allclose(rescaled.numpy(), unit.numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(("mesh_name", "n_resolved"), [("sphere_irregular", 500), ("cave_cube", 7)])
def test_transport_validity_mask_flags_the_unresolvable(
    request: pytest.FixtureRequest, mesh_name: str, n_resolved: int
) -> None:
    """
    Class A against resolved counts measured on both devices.

    The counts are the point of the mask: they are identical on CPU and CUDA where the *vectors*
    are not, because at a cancelling vertex CPU returns the zero vector and CUDA returns a
    full-length one. ``sphere_irregular`` resolves every vertex (500), so the boolean
    assert is parametrized over an input producing the other answer too: ``cave_cube``, 7 of its 16
    vertices -- the outer shell less its symmetric antipode, the cavity unreachable.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    sources_wp, vectors_wp = _unit_transport_source(mesh_wp.device)
    transported, resolved = od.heat.transport_tangent_vectors(
        mesh_wp.points, mesh_wp.indices, sources_wp, vectors_wp
    )

    assert resolved.numpy().sum() == n_resolved
    # A vanished vector is never called resolved. The converse fails on ``cave_cube``'s antipode.
    assert not ((np.linalg.norm(transported.numpy(), axis=1) == 0.0) & resolved.numpy()).any()


# ---------------------------------------------------------------------------
# log_map
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", MESHES)
def test_log_map_radius_is_the_geodesic_distance(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    sources_wp = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=mesh_wp.device)
    # At the vector heat method's diffusion time, the squared unique-edge mean; the default
    # ``method="meshlab"`` takes the face-edge mean, which differs on an open mesh.
    t = float(np.mean(mesh_tm.edges_unique_length)) ** 2
    distance = od.heat.heat_geodesic(mesh_wp.points, mesh_wp.indices, sources_wp, t=t).numpy()
    logarithm = od.heat.log_map(mesh_wp.points, mesh_wp.indices, 0).numpy()

    # By construction the radius *is* the distance field: this pins the assembly, not the accuracy.
    assert np.allclose(np.linalg.norm(logarithm, axis=1), distance, rtol=1e-4, atol=1e-4)
    # And the map is zero at its own source.
    assert np.allclose(logarithm[0], 0.0, rtol=1e-6, atol=1e-6)


# Only the better-resolved fixtures: ``potpourri3d.compute_log_map`` raises "factorization failed"
# on
# ``cave_cube`` (zero cotangent weights, as above), and a 12-vertex icosahedron is too coarse for
# either library's log map to mean much.
@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
@pytest.mark.parity("log_map", "potpourri3d")
def test_log_map_matches_potpourri3d(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class C (a median error against the diagonal), in one shared gauge.

    Both maps measure angles in the source vertex's tangent plane from the same angle 0,
    geometry-central's, so no rotation separates them. The fixture choice is explained in the
    comment above.

    Class C because the two are different constructions past the gauge: potpourri3d's radial
    direction comes from a second vector-heat solve and its radius from that field, where ordito
    reads both off ``heat_geodesic``'s distance. The angles differ by a median **13.2** degrees
    (90th percentile 21.3), varying with direction, and no convention closes it (measured):
    mirroring gives 64.6, and expressing ordito's radial direction
    intrinsically (each face's gradient rotated into the vertex's normalized-angle coordinates)
    instead of by projection onto the vertex frame changes it by under 0.1. Against the radial
    direction of the *exact* polyhedral distance (``igl.exact_geodesic``, read the way ordito
    reads its own, so with ordito's transported reference) ordito's angles are a median 4.5 degrees
    off and potpourri3d's 11.0 from this source; 6.6-9.5 against 12.7-18.4 from two sources on
    ``sphere_irregular``; and from the saddle's middle, where the two agree to 2.5, 2.4 against
    0.4. So the gap is the two radial directions, each a discretization error, and potpourri3d's
    is usually the larger -- a class C comparison by construction, not a missed transform.
    Measured median error **10.56 %** of the
    diagonal on both devices, against the 15 % bar (1.4x; not tightened to 3x because the gap is
    the reference's construction, and its radius is the less accurate one, below). **Mutation
    probes**, median error: mirroring ordito's map 39 %, rotating it by 90 degrees 68 % -- 2.6x to
    4.5x past the bar, so the frame, handedness and gauge are what this pins.

    The source is the first interior vertex. The gauge holds at a boundary source too (it does for
    transport), but the two constructions differ most there: from ``saddle_graded``'s corner the
    median error is 29 % of the diagonal against 10.6 % from the interior vertex, and the angles
    alone differ by a median 34 degrees against 13.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    solver_pp = _solver_pp(mesh_tm)

    border = np.asarray(igl.is_border_vertex(mesh_tm.faces.astype(np.int64)), dtype=bool)
    source = int(np.flatnonzero(~border)[0])
    logarithm_wp = od.heat.log_map(mesh_wp.points, mesh_wp.indices, source).numpy()
    logarithm_pp = np.asarray(solver_pp.compute_log_map(source, "VectorHeat"))

    scale = float(np.linalg.norm(mesh_tm.vertices.max(axis=0) - mesh_tm.vertices.min(axis=0)))
    error = np.linalg.norm(logarithm_wp - logarithm_pp, axis=1)
    # The two constructions differ (this one reads the angle off the distance gradient), so they
    # agree only to a few percent of the mesh scale: measured 6.8 % of the bounding diagonal on
    # ``hemisphere`` (97 vertices), 2.1 % on ``half_torus`` (544) and 10.6 % on ``saddle_graded``,
    # where most of it is potpourri3d's radius -- 3.4 % of the diagonal off ``igl.exact_geodesic``
    # in the median, against ordito's 0.46 % (1.5 % against 5.0 % on ``hemisphere``).
    assert np.median(error) < 0.15 * scale


@pytest.mark.parametrize(
    ("mesh_name", "source_kind"),
    [
        ("saddle_graded", "interior"),
        ("saddle_graded", "boundary"),
        ("sphere_well_shaped", "interior"),
        ("torus_irregular", "interior"),
        ("sphere_irregular", "interior"),
        ("torus_irregular_holes", "interior"),
    ],
)
@pytest.mark.parity("log_map_potpourri3d", "potpourri3d")
def test_log_map_potpourri3d_method_matches_potpourri3d(
    request: pytest.FixtureRequest, mesh_name: str, source_kind: str
) -> None:
    """
    Class A: ``method="potpourri3d"`` is ``compute_log_map(source, "VectorHeat")``.

    The same construction on the same system (``M + t L_connection``, barycentric mass, ``t`` the
    squared unique-edge mean) in the same gauge: the outward ball's diffused direction measured
    from the diffused source direction, its averaged-edge divergence integrated by one cotangent
    Poisson solve. Measured worst coordinate difference, CUDA / CPU: 9.7e-6 / 1.0e-5 from the
    graded saddle's first interior vertex, 6.8e-6 / 6.7e-6 from its boundary corner (where the
    outward ball has no exterior half), 1.5e-5 / 1.3e-5 on ``sphere_well_shaped`` (radii to 5);
    the ``allclose`` bound's worst ratio is 0.66 / 0.60, 0.42 / 0.42 and 0.82 / 0.70.

    On the needle fixture ``torus_irregular`` the transport angles are ``float64`` and the
    tangent-field iteration reads the connection's rotations as stored: 6.6e-6 / 4.4e-6 (CUDA /
    CPU; bound ratio 0.31 / 0.14), as a factored solve gives. With the rotations read in
    ``float32`` it was 1.9e-4 / 1.7e-4, and with ``float32`` angles a factored solve read 2.9e-4 /
    5.5e-5. The vector system's weights are the half-cotangents formed in ``float64``: from the
    ``float32`` table ``sphere_irregular`` had one vertex of 500 at 1.23x the bound on CUDA and
    ``torus_irregular_holes`` 6 of 481 at up to 7.9x on both devices, angles 1e-5 to 3e-5 radians
    off at vertices beside caps, whose ``float32`` weights are off by ``eps / sin(largest
    angle)``; with the ``float64`` table the worst ratio is 0.029 and 0.073 on CUDA. **Mutation
    probes**, worst ratio to the bound: the outward ball's term at ``c`` with its sign flipped
    6.6e4, its term at the source dropped 3.9e3, the radial field left non-zero at the source
    2.6e3, the divergence averaging the neighbour's radial direction without transporting it
    4.4e3 (all at the saddle's interior source).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    border = np.asarray(igl.is_border_vertex(mesh_tm.faces.astype(np.int64)), dtype=bool)
    source = int(np.flatnonzero(~border if source_kind == "interior" else border)[0])
    logarithm_wp = od.heat.log_map(
        mesh_wp.points, mesh_wp.indices, source, method="potpourri3d"
    ).numpy()
    logarithm_pp = np.asarray(_solver_pp(mesh_tm).compute_log_map(source, "VectorHeat"))

    assert np.ptp(logarithm_pp) > 1.0
    assert np.allclose(logarithm_wp, logarithm_pp, rtol=1e-5, atol=1e-5)


def test_log_map_potpourri3d_takes_a_trimesh(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Ordito against ordito: the `Trimesh` form returns the ``vertices, faces`` form's map.

    The `Trimesh` keeps the vector system, so its second call is solved by the factorization the
    first's rent-or-buy tally builds; the comparison above pins the ``vertices, faces`` form.
    """
    _, mesh_wp = sphere_irregular
    plain = od.heat.log_map(mesh_wp.points, mesh_wp.indices, 0, method="potpourri3d").numpy()
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    for _ in range(2):
        held = od.heat.log_map(mesh, 0, method="potpourri3d").numpy()
        assert np.ptp(held) > 1.0
        assert np.allclose(held, plain, rtol=1e-4, atol=1e-4)
    assert mesh.heat_solver().nbytes > 0


def test_log_map_potpourri3d_reaches_the_far_end_of_a_long_strip(device: str) -> None:
    """
    Not a library comparison: the oracle is the distance along a ``1200 x 5`` strip.

    From a vertex at one end the far end lies 120 away, about 1 200 mean edges: at the squared
    mean edge length the diffused fields fell below the ``float64`` range before it, and the
    radius there read 0. The solver's lengthened default time reaches it; the method's own error
    on this strip is a few per cent (39.7 for 40 on a 400-column strip), so the bound is 5 %.
    """
    vertices, faces = od.creation.grid(count=(1200, 5), extents=(120.0, 0.5), device=device)
    vertices_np = vertices.numpy().astype(np.float64)
    source = int(np.argmin((vertices_np[:, 0] - vertices_np[:, 0].min()) ** 2
                           + vertices_np[:, 1] ** 2))  # fmt: skip
    radius = np.linalg.norm(
        od.heat.log_map(vertices, faces, source, method="potpourri3d").numpy(), axis=1
    )
    far = np.flatnonzero(vertices_np[:, 0] == vertices_np[:, 0].max())
    distance = np.linalg.norm(vertices_np[far, :2] - vertices_np[source, :2], axis=1)
    assert distance.min() > 119.0
    assert np.allclose(radius[far], distance, rtol=5e-2)


def test_log_map_rejects_an_unknown_method(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    _, mesh_wp = sphere_irregular
    with pytest.raises(ValueError, match="method must be 'heat_geodesic' or 'potpourri3d'"):
        od.heat.log_map(mesh_wp.points, mesh_wp.indices, 0, method="vector_heat")  # pyright: ignore[reportArgumentType]


def test_log_map_radius_matches_potpourri3d_far_from_the_sources(icosphere5: Icosphere5) -> None:
    """
    Class B (a norm, which removes the tangent-plane gauge): the radius is the geodesic distance.

    The far-field counterpart of the comparison above, on ``icosphere(5)`` (see
    ``test_heat_geodesic_matches_igl_far_from_the_sources`` for why a ``conftest`` sphere has no
    far field). Taking ``|log|`` on both sides removes the rotation between the two reference
    directions. The exact great-circle distance is asserted alongside as an invariant: measured
    0.021 against potpourri3d and 0.019 against the exact field (potpourri3d's own is 0.040), on
    both devices; the bounds sit 3x above. Before the heat solve ran to full reach the radius was
    2.30 off potpourri3d's and 2.34 off the exact field at worst, which fails both bounds.
    """
    mesh_tm, vertices_wp, faces_wp = icosphere5
    radius_wp = np.linalg.norm(od.heat.log_map(vertices_wp, faces_wp, 0).numpy(), axis=1)
    radius_pp = np.linalg.norm(
        np.asarray(_solver_pp(mesh_tm).compute_log_map(0, "VectorHeat")), axis=1
    )
    exact_np = np.arccos(np.clip(mesh_tm.vertices @ mesh_tm.vertices[0], -1.0, 1.0))
    assert radius_pp.max() > 3.0
    assert np.abs(radius_wp - radius_pp).max() < 0.065
    assert np.abs(radius_wp - exact_np).max() < 0.06


def test_log_map_is_invariant_to_mesh_scale(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A: the same surface in different units maps to the same angles, scaled.

    ``world_to_tangent_unit``'s vertex-gradient field is an area-weighted *sum* of unit vectors
    (see ``kernels/heat.py::scatter_unit_gradient_to_vertices``), so its magnitude carries the
    mesh's coordinate scale *squared* -- against a fixed absolute floor the failure is not an error
    but a silent collapse of the whole log map to angle zero, because ``log_map_from_angles``
    keeps the (correct) radius and reports an arbitrary angle whenever it reads the field as
    vanished. Every
    one of this fixture's 162 vertices reported angle zero at a scale of 1e-7, and 0 do now (the
    source's own row aside, which is forced to angle zero by construction at every scale).

    Excludes vertex 3, this mesh's genuine cut-locus antipode (confirmed against
    [`transport_tangent_vectors`][ordito.heat.transport_tangent_vectors]'s own ``resolved``
    mask): there the transported directions arriving from either side genuinely cancel, and which
    way that cancellation rounds is device-dependent -- on CUDA enough round-off survives it to be
    renormalized into a full-length but arbitrary direction, while on CPU the same point can cancel
    to exactly zero (see ``transport_tangent_vectors``'s own ``Notes``) -- so its angle is not
    expected to agree between the two scales, or to read as zero on one device and not the other,
    independently of this bug.
    """
    _, mesh_wp = sphere_irregular
    cut_locus = 3  # this mesh's antipode of vertex 0 -- see the docstring above
    unit = od.heat.log_map(mesh_wp.points, mesh_wp.indices, 0).numpy()
    rescaled = od.heat.log_map(
        points_to_warp(mesh_wp.points.numpy() * 1e-7, mesh_wp.device), mesh_wp.indices, 0
    ).numpy()

    # Non-vacuous on both sides: the unit-scale angles spread widely away from the source and the
    # cut locus, and no row *other than* the source and the cut locus reads as vanished at either
    # scale -- the source always does, by construction; the cut locus may or may not, by device.
    excluded = (0, cut_locus)
    unit_angles = np.arctan2(unit[:, 1], unit[:, 0])
    assert np.std(np.delete(unit_angles, excluded)) > 0.5
    rescaled_angles = np.arctan2(rescaled[:, 1], rescaled[:, 0])
    assert set(np.flatnonzero(np.abs(unit[:, 1]) < 1e-30).tolist()) <= {0, cut_locus}
    assert set(np.flatnonzero(np.abs(rescaled[:, 1]) < 1e-30).tolist()) <= {0, cut_locus}

    # Compare angles rather than raw coordinates: at 1e-7 the *radius* already carries seven orders
    # of magnitude of scale, so an absolute tolerance on the coordinates themselves would either
    # miss a real angular error (loose) or fail on float32 noise alone (tight). 0.02 rad (~1.1
    # degrees) is well above the ~7e-3 rad of float32 noise measured at this scale and far below
    # the near-pi error the collapse produces.
    angle_diff = np.abs(np.angle(np.exp(1j * (rescaled_angles - unit_angles))))
    assert np.delete(angle_diff, excluded).max() < 0.02


# ---------------------------------------------------------------------------
# vector_heat_operators (the amortized path)
# ---------------------------------------------------------------------------


# Not ``saddle_graded``: there every ``vertices, faces`` call fails its settle check and factors, so
# this ordito-against-ordito check costs seconds a call on the CPU device, while the graded reuse
# path keeps its oracles in ``test_transport_on_a_graded_mesh_matches_a_direct_solve`` and
# ``test_graded_heat_diffusion_falls_back_to_a_factorization_that_matches_scipy``.
def test_reused_operators_give_the_same_transport(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: a `Trimesh`, solved twice, changes no answer.

    Not a parity assert: the ``vertices, faces`` calls carry the potpourri3d oracle. Covers the
    three consumers of the vector bundle -- transport, the log map, and the signed heat method,
    which assembles three matrices -- each called twice on one mesh, so the second call goes to the
    factorizations the first one's solves earned.
    """
    mesh_tm, mesh_wp = sphere_irregular
    _, _, curve_wp = _one_ring_cycle(mesh_tm, mesh_wp)
    sources, vectors = _unit_transport_source(mesh_wp.device)
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)

    # Reusing the mesh must be an optimization and nothing else: the same assembly, so the same
    # matrices, so the same answer. Not *bit* for bit, though — conjugate gradient reduces with
    # atomics, and the factorization answers to its own tolerance. Measured: transport agrees to
    # 1.5e-5 (one vertex; the rest under 4e-6) once the second call takes the factorization, which
    # is the solves' round-off in this gauge (the connection is unitarily equivalent across
    # gauges; the earlier ring-start gauge put the worst vertex at 5.5e-6), so its bound is 5e-5.
    # The log map agrees to 4e-7 absolute on CUDA, float32 epsilon on its own output, and to 1.1e-5
    # of its span at one vertex on the CPU device (the rest under 3.7e-6; 6.1e-6 in the earlier
    # gauge), the same round-off, so its bound is 5e-5 too. Off the
    # cut locus only, where the direction is round-off and the two solves' round-off differs (on a
    # 12-vertex icosahedron the antipode's directions sat 0.06 apart; see
    # ``transport_tangent_vectors``' Notes); the log map's radius is compared everywhere. On the
    # icosahedron the signed field was round-off throughout and needed a 5e-2 bound; the fixtures
    # here hold 1e-5.
    points, indices = mesh_wp.points, mesh_wp.indices
    transported_wp, resolved_wp = od.heat.transport_tangent_vectors(
        points, indices, sources, vectors
    )
    transported, resolved = transported_wp.numpy(), resolved_wp.numpy()
    assert resolved.any()
    everywhere = np.ones_like(resolved)
    # Each row: the field from ``vertices, faces``, the same field from the mesh, where to compare,
    # and whether to compare its per-vertex length everywhere too (the log map's radius).
    calls: list[
        tuple[Callable[[], np.ndarray], Callable[[], np.ndarray], np.ndarray, float, bool]
    ] = [
        (
            lambda: transported,
            lambda: od.heat.transport_tangent_vectors(mesh, sources, vectors)[0].numpy(),
            resolved,
            5e-5,
            False,
        ),
        (
            lambda: od.heat.log_map(points, indices, 0).numpy(),
            lambda: od.heat.log_map(mesh, 0).numpy(),
            resolved,
            5e-5,
            True,
        ),
        (
            lambda: od.heat.heat_signed_distance(points, indices, curve_wp).numpy(),
            lambda: od.heat.heat_signed_distance(mesh, curve_wp).numpy(),
            everywhere,
            1e-5,
            False,
        ),
    ]
    for on_vertices, on_mesh, rows, tolerance, with_radius in calls:
        fresh = on_vertices()
        for _ in range(2):
            reused = on_mesh()
            # Compared against the *field's* magnitude rather than per element: a component that is
            # near-zero in a field of size one carries no information about the solve's agreement.
            span = float(np.abs(fresh).max())
            assert np.allclose(fresh[rows], reused[rows], rtol=0.0, atol=tolerance * span)
            if with_radius:
                radius_fresh = np.linalg.norm(fresh, axis=1)
                radius_reused = np.linalg.norm(reused, axis=1)
                radius_span = float(radius_fresh.max())
                assert np.allclose(
                    radius_fresh, radius_reused, rtol=0.0, atol=tolerance * radius_span
                )
    assert mesh.heat_solver().nbytes > 0


def test_trimesh_keeps_one_heat_solver_per_diffusion_time(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: a `Trimesh` solves at the ``t`` it is asked for, with a solver per ``t``.

    Not a parity assert. ``t`` lives in the assembled system, so a solver kept for one ``t`` must
    never answer for another: ``t`` differs by six orders of magnitude between the two calls, so a
    wrong key would not be subtle.
    """
    _, mesh_wp = sphere_irregular
    sources, vectors = _unit_transport_source(mesh_wp.device)
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    od.heat.transport_tangent_vectors(mesh, sources, vectors, t=1e-6)
    on_mesh, _ = od.heat.transport_tangent_vectors(mesh, sources, vectors, t=1.0)
    direct, _ = od.heat.transport_tangent_vectors(
        mesh_wp.points, mesh_wp.indices, sources, vectors, t=1.0
    )
    span = float(np.abs(direct.numpy()).max())
    assert np.allclose(on_mesh.numpy(), direct.numpy(), rtol=0.0, atol=1e-5 * span)
    assert mesh.heat_solver(1.0) is mesh.heat_solver(1.0)
    assert mesh.heat_solver(1.0) is not mesh.heat_solver(1e-6)


# ---------------------------------------------------------------------------
# diffuse_tangent_field
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("on_trimesh", [False, True], ids=["system", "trimesh"])
@pytest.mark.parametrize("mesh_name", MESHES)
def test_diffuse_tangent_field_solves_its_own_system(
    request: pytest.FixtureRequest, mesh_name: str, on_trimesh: bool
) -> None:
    """
    Class A: the result satisfies ``(M + t L_connection) X = source`` to the solver's tolerance.

    This entry point is public because the *source* is where the vector-valued methods differ while
    the solve is shared, so what has to be pinned is the equation rather than any particular field.
    Applying the operator back to the answer is the direct check, and it is independent of the CG
    path that produced it, and it is held to the solve's own contract: the componentwise backward
    error ``|b - A x| / (|A| |x| + |b|)`` under ``SETTLE_BACKWARD_ERROR``, the bar past which a
    settled iterate falls back to a factorization (measured 3.9e-8 on ``sphere_irregular``, whose
    iterate settles, and 2e-16 on ``saddle_graded``, which factors; an absolute residual bound read
    6e-7 on the first and says nothing about scale). Both forms: the system, and a `Trimesh` whose
    own vector heat system the solve must be.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = int(mesh_tm.vertices.shape[0])
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    vector_system = mesh.vector_heat_operators[0]

    source_np = np.zeros((n_vertices, 2))
    source_np[0] = [1.0, 0.0]
    source_np[n_vertices // 3] = [0.0, -1.0]
    source_wp = wp.array(
        np.ascontiguousarray(source_np), dtype=wp.vec2d, device=mesh_wp.points.device
    )

    diffused_wp = (
        od.heat.diffuse_tangent_field(mesh, source_wp)
        if on_trimesh
        else od.heat.diffuse_tangent_field(vector_system, source_wp)
    )

    # Non-trivial: diffusion reaches every vertex, so this is not solving for zero.
    assert np.all(np.linalg.norm(diffused_wp.numpy(), axis=1) > 0.0)
    offsets_np = vector_system.offsets.numpy()[: n_vertices + 1]
    system_sp = sp.bsr_matrix(
        (
            vector_system.values.numpy()[: offsets_np[-1]],
            vector_system.columns.numpy()[: offsets_np[-1]],
            offsets_np,
        ),
        shape=(2 * n_vertices, 2 * n_vertices),
    ).tocsr()
    diffused_np = diffused_wp.numpy().ravel()
    residual_np = system_sp @ diffused_np - source_np.ravel()
    scale_np = abs(system_sp) @ np.abs(diffused_np) + np.abs(source_np.ravel())
    assert (np.abs(residual_np) / scale_np).max() < od.linalg.SETTLE_BACKWARD_ERROR


def test_diffuse_tangent_field_rejects_a_source_of_the_wrong_length(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: a source not sized to the mesh raises before the solver counts it.

    Both forms raise ``ValueError`` -- the solve would otherwise index the source past its end. The
    rejected `Trimesh` call must not count as one of its ``HeatSolver``'s solves: the next valid
    call is then still the first, which on CUDA iterates and builds nothing, and the one after it
    is the second, which factors the vector system (its scalar expansion, ``2 * n_vertices`` rows).
    The CPU factors it on the first.
    """
    mesh_wp = trimesh_to_warp(tm.creation.icosphere(subdivisions=2), device)
    n_vertices = mesh_wp.points.size
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    built = _count_factorizations(monkeypatch)
    short_wp = wp.zeros(n_vertices - 1, dtype=wp.vec2d, device=device)
    with pytest.raises(ValueError, match="source"):
        od.heat.diffuse_tangent_field(mesh, short_wp)
    with pytest.raises(ValueError, match="source"):
        od.heat.diffuse_tangent_field(mesh.vector_heat_operators[0], short_wp)
    source_np = np.zeros((n_vertices, 2))
    source_np[0] = (1.0, 0.0)
    source_wp = wp.array(source_np, dtype=wp.vec2d, device=device)
    first = [] if wp.get_device(device).is_cuda else [2 * n_vertices]
    for expected in (first, [2 * n_vertices]):
        od.heat.diffuse_tangent_field(mesh, source_wp)
        assert built == expected


def test_diffuse_tangent_field_rejects_ambiguous_arguments(device: str) -> None:
    """
    Not a library comparison: each documented ``TypeError`` of the overloaded entry point fires.

    A missing ``source``; a `Trimesh` with a ``system`` or a ``preconditioner``; a ``system`` both
    by position and by keyword; ``t`` with a ``system``; and neither a mesh nor a system. A valid
    call on the same inputs succeeds and is non-zero, so the inputs are not what is rejected.
    """
    mesh_wp = trimesh_to_warp(tm.creation.icosphere(subdivisions=1), device)
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    system, _, _, preconditioner = mesh.vector_heat_operators
    source_np = np.zeros((mesh_wp.points.size, 2))
    source_np[0] = (1.0, 0.0)
    source_wp = wp.array(source_np, dtype=wp.vec2d, device=device)
    # Each rejected call is ill-typed on purpose, so it goes through an untyped alias.
    diffuse = cast("Any", od.heat.diffuse_tangent_field)
    with pytest.raises(TypeError, match="source is required"):
        diffuse(mesh)
    with pytest.raises(TypeError, match="no system or preconditioner"):
        diffuse(mesh, source_wp, system=system)
    with pytest.raises(TypeError, match="no system or preconditioner"):
        diffuse(mesh, source_wp, preconditioner=preconditioner)
    with pytest.raises(TypeError, match="by position and by keyword"):
        diffuse(system, source_wp, system=system)
    with pytest.raises(TypeError, match="pass a Trimesh"):
        diffuse(system, source_wp, t=0.1)
    with pytest.raises(TypeError, match="pass a Trimesh"):
        diffuse(source=source_wp)
    diffused_np = diffuse(system=system, source=source_wp).numpy()
    assert np.linalg.norm(diffused_np, axis=1).max() > 0.0


def test_heat_solves_reject_a_field_on_another_device() -> None:
    """
    Not a library comparison: a field on another device than the mesh raises ``RuntimeError``.

    No reference library shares Warp's device model. ``diffuse_tangent_field`` (both forms) and the
    public ``HeatSolver`` solves launch on the mesh's device, so a CPU field against a CUDA mesh
    would be read through a host pointer by a CUDA kernel -- a segfault, or a corrupted heap later
    -- rather than an exception.
    """
    if not wp.is_cuda_available():
        pytest.skip("needs both devices to construct a mismatch")
    mesh_wp = trimesh_to_warp(tm.creation.icosphere(subdivisions=2), "cuda:0")
    n_vertices = mesh_wp.points.size
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    vector_system, _, _, preconditioner = mesh.vector_heat_operators
    tangent_cpu = wp.zeros(n_vertices, dtype=wp.vec2d, device="cpu")
    tangent_cuda = wp.zeros(n_vertices, dtype=wp.vec2d, device="cuda:0")
    scalar_cpu = wp.zeros(n_vertices, dtype=wp.float64, device="cpu")
    scalar_cuda = wp.zeros(n_vertices, dtype=wp.float64, device="cuda:0")
    solver = mesh.heat_solver()
    calls: list[Callable[[], object]] = [
        lambda: od.heat.diffuse_tangent_field(mesh, tangent_cpu),
        lambda: od.heat.diffuse_tangent_field(vector_system, tangent_cpu),
        lambda: od.heat.diffuse_tangent_field(
            vector_system, tangent_cpu, preconditioner=preconditioner
        ),
        lambda: solver.diffuse(scalar_cpu, scalar_cuda),
        lambda: solver.diffuse(scalar_cuda, scalar_cpu),
        lambda: solver.diffuse_tangent(tangent_cpu, tangent_cuda),
        lambda: solver.solve_poisson(scalar_cuda, scalar_cpu),
    ]
    for call in calls:
        with pytest.raises(RuntimeError, match="one device"):
            call()


# ---------------------------------------------------------------------------
# HeatSolver: what a Trimesh keeps between calls
# ---------------------------------------------------------------------------


def _count_factorizations(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """
    Count the sparse Cholesky factorizations built from here on, by every caller.

    Counted where one is constructed, so a factorization sharing another's analysis
    (``SparseCholesky.with_operator``) counts, and a sign attempt that fails does not.
    """
    built: list[int] = []
    init = od.cholesky.SparseCholesky.__init__

    def counted(self: od.cholesky.SparseCholesky, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        built.append(self.n)

    monkeypatch.setattr(od.cholesky.SparseCholesky, "__init__", counted)
    return built


def test_diffuse_stacked_factors_its_two_distinct_blocks(
    icosphere5: Icosphere5, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: a factored stacked diffusion is its blocks' factored solves.

    ``HeatSolver.diffuse_stacked`` (the stack under ``log_map``: the vector system and two heat
    systems) factors on its second solve, as two factorizations of its distinct blocks -- the
    vector system (``2 n_vertices`` rows) and the heat system (``n_vertices``) -- instead of one
    of the whole ``4 n_vertices``-row stack, and they are the solver's own: ``diffuse_tangent`` and
    ``diffuse`` then build nothing, and agree with the stacked solve to round-off. ``nbytes``
    counts each factorization once. The stacked answers' oracle is the separate entry points'
    tests; the first, iterated solve agrees to the settle's tolerance.
    """
    _, vertices_wp, faces_wp = icosphere5
    n = vertices_wp.size
    device = vertices_wp.device
    mesh = od.Trimesh(vertices_wp, faces_wp)
    solver = mesh.heat_solver()
    rhs_np = np.random.default_rng(37).random(4 * n)
    rhs_wp = wp.array(rhs_np, dtype=wp.float64, device=device)
    built = _count_factorizations(monkeypatch)
    stacked_np = []
    for _ in range(3):
        solution_wp = wp.zeros(4 * n, dtype=wp.float64, device=device)
        solver.diffuse_stacked(rhs_wp, solution_wp, 2)
        stacked_np.append(solution_wp.numpy())
    assert sorted(built) == [n, 2 * n]

    tangent_wp = wp.zeros(n, dtype=wp.vec2d, device=device)
    solver.diffuse_tangent(
        wp.array(rhs_np[: 2 * n].reshape(n, 2), dtype=wp.vec2d, device=device), tangent_wp
    )
    scalars_wp = wp.zeros((2, n), dtype=wp.float64, device=device)
    solver.diffuse(
        wp.array(rhs_np[2 * n :].reshape(2, n), dtype=wp.float64, device=device), scalars_wp
    )
    assert sorted(built) == [n, 2 * n]
    separate_np = np.concatenate([tangent_wp.numpy().ravel(), scalars_wp.numpy().ravel()])
    scale = np.abs(separate_np).max()
    assert np.allclose(stacked_np[1], separate_np, rtol=1e-9, atol=1e-12 * scale)
    assert np.array_equal(stacked_np[2], stacked_np[1])
    assert np.allclose(stacked_np[0], separate_np, rtol=1e-5, atol=1e-6 * scale)

    systems = solver._systems  # pyright: ignore[reportPrivateUsage]
    held = [systems[role].factorization.factorization for role in ("vector", "heat")]
    assert all(factorization is not None for factorization in held)
    assert solver.nbytes == od.cholesky.held_nbytes(cast("list[od.cholesky.SparseCholesky]", held))
    mesh.release_factorizations()
    assert solver.nbytes == 0


@pytest.mark.parametrize("heat_factored", [False, True], ids=["nothing_held", "heat_held"])
def test_diffuse_stacked_factors_a_small_stack_whole(
    device: str, monkeypatch: pytest.MonkeyPatch, heat_factored: bool
) -> None:
    """
    Ordito against ordito: under ``_STACK_BLOCKS_FROM`` rows the stack is factored as one.

    On a small mesh one analysis of the whole stack costs CUDA less than two of its blocks, so a
    2 562-vertex stack of the vector and two heat systems is factored whole (``4 n_vertices``
    rows) -- unless the heat system is already factored, when the blocks reuse it and only the
    vector system (``2 n_vertices``) is built. The CPU always takes the blocks. Both answers agree
    with the first solve (iterated on CUDA) to the settle's tolerance;
    ``test_diffuse_stacked_factors_its_two_distinct_blocks`` pins the blocks' answer against the
    separate entry points.
    """
    mesh_tm = tm.creation.icosphere(4)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces.ravel(), device)
    n = vertices_wp.size
    mesh = od.Trimesh(vertices_wp, faces_wp)
    solver = mesh.heat_solver()
    if heat_factored:
        assert solver.factor()
    rhs_wp = wp.array(np.random.default_rng(41).random(4 * n), dtype=wp.float64, device=device)
    built = _count_factorizations(monkeypatch)
    stacked_np = []
    for _ in range(2):
        solution_wp = wp.zeros(4 * n, dtype=wp.float64, device=device)
        solver.diffuse_stacked(rhs_wp, solution_wp, 2)
        stacked_np.append(solution_wp.numpy())
    whole = [4 * n] if wp.get_device(device).is_cuda else [n, 2 * n]
    assert built == ([2 * n] if heat_factored else whole)
    scale = np.abs(stacked_np[0]).max()
    assert np.allclose(stacked_np[1], stacked_np[0], rtol=1e-5, atol=1e-6 * scale)
    mesh.release_factorizations()
    assert solver.nbytes == 0


def test_diffuse_tangent_pair_is_two_tangent_diffusions(
    icosphere5: Icosphere5, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: the paired diffusion is two ``diffuse_tangent`` solves.

    ``HeatSolver.diffuse_tangent_pair`` (the stack under ``log_map(method="potpourri3d")``)
    factors on its second solve as the vector system alone (``2 n_vertices`` rows), the solver's own
    slot, so ``diffuse_tangent`` then builds nothing and agrees with each half to round-off; the
    first, iterated solve agrees to the settle's tolerance. ``diffuse_tangent``'s own oracle is
    ``test_diffuse_tangent_field_solves_its_own_system``.
    """
    _, vertices_wp, faces_wp = icosphere5
    n = vertices_wp.size
    device = vertices_wp.device
    mesh = od.Trimesh(vertices_wp, faces_wp)
    solver = mesh.heat_solver()
    rhs_np = np.random.default_rng(43).random(4 * n)
    rhs_wp = wp.array(rhs_np, dtype=wp.float64, device=device)
    built = _count_factorizations(monkeypatch)
    paired_np = []
    for _ in range(2):
        solution_wp = wp.zeros(4 * n, dtype=wp.float64, device=device)
        solver.diffuse_tangent_pair(rhs_wp, solution_wp)
        paired_np.append(solution_wp.numpy())
    assert built == [2 * n]

    separate_np = []
    for half in range(2):
        tangent_wp = wp.zeros(n, dtype=wp.vec2d, device=device)
        solver.diffuse_tangent(
            wp.array(
                rhs_np[2 * n * half : 2 * n * (half + 1)].reshape(n, 2),
                dtype=wp.vec2d,
                device=device,
            ),
            tangent_wp,
        )
        separate_np.append(tangent_wp.numpy().ravel())
    assert built == [2 * n]
    separate = np.concatenate(separate_np)
    scale = np.abs(separate).max()
    assert np.allclose(paired_np[1], separate, rtol=1e-9, atol=1e-12 * scale)
    assert np.allclose(paired_np[0], separate, rtol=1e-5, atol=1e-6 * scale)
    mesh.release_factorizations()
    assert solver.nbytes == 0


@pytest.mark.parametrize("mesh_name", ["saddle_graded", "sphere_irregular"])
def test_diffuse_edge_field_solves_its_own_system(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Not a library comparison: the edge diffusion solves the Crouzeix-Raviart system it holds.

    potpourri3d keeps its edge system internal, so its comparison is
    ``test_heat_signed_distance_potpourri3d_method_matches_potpourri3d``, through the whole method;
    this pins ``HeatSolver.diffuse_edge_field`` against a SciPy direct solve of the solver's own
    ``(n_edges, n_edges)`` ``mat22d`` system, iterated (first call) and factored (second), on an
    open and a closed fixture. A field of the wrong length raises before any solve.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    device = mesh_wp.device
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    solver = mesh.heat_solver()
    n_edges = mesh.edges_unique.shape[0]
    rhs_np = np.zeros((n_edges, 2))
    rhs_np[n_edges // 3] = (1.0, -0.5)
    rhs_wp = wp.array(rhs_np, dtype=wp.vec2d, device=device)
    with pytest.raises(ValueError, match=r"HeatSolver\.diffuse_edge_field: rhs must hold"):
        solver.diffuse_edge_field(rhs_wp, wp.zeros(n_edges - 1, dtype=wp.vec2d, device=device))
    solutions_np = []
    for _ in range(2):
        solution_wp = wp.zeros(n_edges, dtype=wp.vec2d, device=device)
        solver.diffuse_edge_field(rhs_wp, solution_wp)
        solutions_np.append(solution_wp.numpy().ravel())

    held = solver._edge_system  # pyright: ignore[reportPrivateUsage]
    assert held is not None
    system = held[0]
    offsets_np = system.offsets.numpy()
    system_sp = sp.bsr_matrix(
        (
            system.values.numpy()[: offsets_np[-1]],
            system.columns.numpy()[: offsets_np[-1]],
            offsets_np,
        ),
        shape=(2 * n_edges, 2 * n_edges),
    )
    expected_np = spla.spsolve(system_sp.tocsc(), rhs_np.ravel())
    scale = np.abs(expected_np).max()
    for solution_np in solutions_np:
        assert np.allclose(solution_np, expected_np, rtol=1e-5, atol=1e-6 * scale)
    with pytest.raises(ValueError, match="no method='meshlab' variant"):
        mesh.heat_solver(method="meshlab").diffuse_edge_field(rhs_wp, wp.zeros_like(rhs_wp))


def test_heat_solver_guards_its_mesh_and_fields(device: str) -> None:
    """
    Not a library comparison: the ``HeatSolver`` guards raise with their documented messages.

    A robust solver has no vector operators (``ValueError``); a ``diffuse`` whose ``solution`` is
    not shaped as ``rhs`` raises before solving (``ValueError``), while the matching call solves to
    a field that is largest at its source; and a solver whose mesh was collected raises
    ``RuntimeError`` rather than reading a dead mesh.
    """
    mesh_wp = trimesh_to_warp(tm.creation.icosphere(subdivisions=1), device)
    n = mesh_wp.points.size
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    with pytest.raises(ValueError, match="no use_robust variant"):
        _ = mesh.heat_solver(use_robust=True).vector_operators
    solver = mesh.heat_solver()
    rhs_np = np.zeros(n)
    rhs_np[3] = 1.0
    rhs_wp = wp.array(rhs_np, dtype=wp.float64, device=device)
    with pytest.raises(ValueError, match=r"HeatSolver\.diffuse: rhs must hold"):
        solver.diffuse(rhs_wp, wp.zeros(n - 1, dtype=wp.float64, device=device))
    solution_wp = wp.zeros(n, dtype=wp.float64, device=device)
    solver.diffuse(rhs_wp, solution_wp)
    assert int(np.argmax(solution_wp.numpy())) == 3
    orphan = od.Trimesh(mesh_wp.points, mesh_wp.indices).heat_solver()
    gc.collect()
    with pytest.raises(RuntimeError, match="no longer exists"):
        orphan.diffuse(rhs_wp, solution_wp)


def test_heat_solver_factor_prepares_both_systems(
    icosphere5: Icosphere5, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: ``HeatSolver.factor`` builds both systems before the first call.

    After it the first ``heat_geodesic`` on the mesh builds nothing (no iteration either), where
    without it the first call iterates and the second factors (on the CPU the first). The answer
    agrees with the ``vertices, faces`` form's to the solves' tolerance; its oracle is
    ``test_heat_geodesic_matches_igl_far_from_the_sources``.
    """
    _, vertices_wp, faces_wp = icosphere5
    sources_wp = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=vertices_wp.device)
    iterated = od.heat.heat_geodesic(vertices_wp, faces_wp, sources_wp).numpy()
    built = _count_factorizations(monkeypatch)
    mesh = od.Trimesh(vertices_wp, faces_wp)
    # The solver ``heat_geodesic``'s default method runs on.
    solver = mesh.heat_solver(method="meshlab")
    assert solver.factor()
    assert built == [vertices_wp.size] * 2
    assert solver.factor()
    assert built == [vertices_wp.size] * 2
    factored = od.heat.heat_geodesic(mesh, sources_wp).numpy()
    assert built == [vertices_wp.size] * 2
    assert np.allclose(factored, iterated, rtol=1e-5, atol=1e-6 * np.ptp(iterated))
    mesh.release_factorizations()
    assert mesh.heat_solver(method="meshlab").nbytes == 0


def test_trimesh_factors_on_the_second_solve_and_reuses_it(
    icosphere5: Icosphere5, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: a solver-state invariant.

    On a well-conditioned mesh the first call on CUDA iterates and builds nothing (it costs what a
    one-shot call costs); the second factors each system it solves -- the heat system and the
    Poisson system, two -- and the third builds none and reuses both. The ``vertices, faces`` form
    never factors there, however often it is called. The CPU factors both on every first call,
    where that costs less than iterating. The answers carry their oracle in
    ``test_heat_geodesic_matches_igl_far_from_the_sources``; here they only agree with each other
    to the solves' tolerances.
    """
    _, vertices_wp, faces_wp = icosphere5
    built = _count_factorizations(monkeypatch)
    sources_wp = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=vertices_wp.device)
    for _ in range(2):
        od.heat.heat_geodesic(vertices_wp, faces_wp, sources_wp)
    first = [] if wp.get_device(vertices_wp.device).is_cuda else [vertices_wp.size] * 2
    assert built == first * 2
    built.clear()

    mesh = od.Trimesh(vertices_wp, faces_wp)
    distances = []
    for expected in (first, [vertices_wp.size] * 2, [vertices_wp.size] * 2):
        distances.append(od.heat.heat_geodesic(mesh, sources_wp).numpy())
        assert built == expected
    span = np.ptp(distances[0])
    assert span > 1.0
    assert np.abs(distances[1] - distances[0]).max() < 1e-6 * span
    assert np.abs(distances[2] - distances[1]).max() < 1e-12 * span


def test_graded_heat_diffusion_falls_back_to_a_factorization_that_matches_scipy(
    graded_saddle: GradedSaddle, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A at 1e-10 of the range: the diffused heat against ``scipy``'s solve of the same system.

    On ``saddle_graded`` the settled conjugate-gradient iterate fails its backward-error check, so
    the first solve on a `Trimesh` falls back to a factorization at once -- one build -- which the
    mesh keeps: the second solve builds nothing. The reference is ``spsolve`` on the solver's own
    heat system, so the comparison is of the linear solve alone.
    """
    _, _, vertices_wp, faces_wp = graded_saddle
    mesh = od.Trimesh(vertices_wp, faces_wp)
    built = _count_factorizations(monkeypatch)
    solver = mesh.heat_solver()
    n_vertices = vertices_wp.size
    rhs_np = np.zeros(n_vertices)
    rhs_np[0] = 1.0
    heat_wp = wp.zeros(n_vertices, dtype=wp.float64, device=vertices_wp.device)
    solver.diffuse(wp.array(rhs_np, dtype=wp.float64, device=vertices_wp.device), heat_wp)
    assert built == [n_vertices]
    assert solver.nbytes > 0

    system = solver.operators[0]
    offsets = system.offsets.numpy()[: n_vertices + 1]
    system_sp = sp.csr_matrix(
        (system.values.numpy()[: offsets[-1]], system.columns.numpy()[: offsets[-1]], offsets),
        shape=(n_vertices, n_vertices),
    )
    heat_np = spla.spsolve(system_sp.tocsc(), rhs_np)
    assert np.ptp(heat_np) > 0.0
    assert np.abs(heat_wp.numpy() - heat_np).max() < 1e-10 * np.ptp(heat_np)

    heat_wp.zero_()
    solver.diffuse(wp.array(rhs_np, dtype=wp.float64, device=vertices_wp.device), heat_wp)
    assert built == [n_vertices]
    assert np.abs(heat_wp.numpy() - heat_np).max() < 1e-10 * np.ptp(heat_np)


# Not ``"potpourri3d"``: its time was lengthened already, and its Poisson solve's ``1e-6`` identity
# shift, an absolute one, shortens a strip this long by a fifth whatever the time.
@pytest.mark.parametrize("method", ["meshlab", "igl"])
def test_default_time_keeps_the_far_end_of_a_long_strip(
    device: str, method: od.heat.GeodesicHeatMethod
) -> None:
    """
    Not a library comparison: MeshLab's and igl's own time underflow here; the oracle is exact.

    A flat strip 1 500 unit cells long and two wide is far more than 400 mean edges across. At the
    squared mean edge length the diffused heat falls by about a neper a cell, below the
    ``float64`` range halfway along, where MeshLab's and igl's distance stops growing; their
    default time is lengthened there, so the heat method's distance from one end is the strip's
    own length to within its few per cent. Mutation probe: keeping the lengthening at
    ``"potpourri3d"`` alone leaves both short of the far end by more than a third.
    """
    cells = 1500
    vertices_wp, faces_wp = od.creation.grid(
        count=(cells + 1, 3), extents=(float(cells), 2.0), center=False, device=device
    )
    xs = vertices_wp.numpy()[:, 0].astype(np.float64)
    start = np.flatnonzero(xs == 0.0)
    distance_np = od.heat.heat_geodesic(
        vertices_wp,
        faces_wp,
        wp.array(start.astype(np.int32), dtype=wp.int32, device=device),
        method=method,
    ).numpy()
    far = xs == float(cells)
    assert np.abs(distance_np[far] - cells).max() < 0.03 * cells


@pytest.mark.parametrize("probed", [True, False], ids=["probed", "after-a-rejected-iterate"])
def test_an_unfactorable_ill_conditioned_mesh_solves_poisson_by_multigrid(
    graded_saddle: GradedSaddle, monkeypatch: pytest.MonkeyPatch, probed: bool
) -> None:
    """
    Class A, against ``scipy.sparse.linalg.spsolve``: past the memory budget both solves are right.

    With the budget set to nothing the heat system of ``saddle_graded`` cannot be factored: its
    analysis says so before any iteration and the heat is marched at once, or (``probed`` off, the
    size test bypassed) its settled iterate fails its backward-error check, the fallback is refused
    and the heat is marched then. Either way every entry is within ``1e-6`` of itself of the direct
    solve's, with no warning, and the solver says it is ill-conditioned exactly when an iterate was
    rejected (with a caller's own time too) -- never on the CPU, which asks for the factorization
    first and so marches at once either way. Its Poisson solve, offered no factorization, must take
    one multigrid hierarchy (kept for the next solve) and recover a field ``u`` from ``-L u`` up to
    its constant. Mutation probes: keying multigrid on ``ill_conditioned`` alone (the old rule)
    builds no hierarchy when probed; keying the flag on a built factorization alone leaves
    ``ill_conditioned`` false after a rejected iterate; returning the rejected iterate (the old
    fallback) misses the heat by up to 9 % of itself, on 954 of 1 156 vertices.
    """
    _, _, vertices_wp, faces_wp = graded_saddle
    device = vertices_wp.device
    monkeypatch.setattr(od.cholesky, "CHOLESKY_MEMORY_BUDGET", 0)
    if not probed:
        monkeypatch.setattr(od.linalg, "_FACTOR_ROW_BYTES", 0)
    hierarchies: list[int] = []
    multigrid = od.linalg.multigrid_preconditioner

    def counting(matrix: Any, *args: Any, **kwargs: Any) -> Any:
        hierarchies.append(int(matrix.nrow))
        return multigrid(matrix, *args, **kwargs)

    monkeypatch.setattr(od.linalg, "multigrid_preconditioner", counting)
    mesh = od.Trimesh(vertices_wp, faces_wp)
    solver = mesh.heat_solver()
    n_vertices = vertices_wp.size
    rhs_np = np.zeros(n_vertices)
    rhs_np[0] = 1.0
    heat_wp = wp.zeros(n_vertices, dtype=wp.float64, device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solver.diffuse(wp.array(rhs_np, dtype=wp.float64, device=device), heat_wp)
    rejected = not probed and wp.get_device(device).is_cuda
    assert solver.ill_conditioned == rejected
    assert solver.nbytes == 0
    expected_np = spla.spsolve(bsr_to_csr(solver.operators[0]).tocsc(), rhs_np)
    assert expected_np.min() < 1e-15 * expected_np.max()
    assert np.all(np.abs(heat_wp.numpy() - expected_np) <= 1e-6 * np.abs(expected_np))
    # A caller's own time can fail the check on a far field merely tiny: no warning.
    timed = mesh.heat_solver(t=4.0 * od.edges.mean_unique_edge_length(vertices_wp, faces_wp) ** 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        timed.diffuse(wp.array(rhs_np, dtype=wp.float64, device=device), heat_wp)
    assert timed.ill_conditioned == rejected

    poisson = solver.operators[3]
    offsets = poisson.offsets.numpy()[: n_vertices + 1]
    poisson_sp = sp.csr_matrix(
        (poisson.values.numpy()[: offsets[-1]], poisson.columns.numpy()[: offsets[-1]], offsets),
        shape=(n_vertices, n_vertices),
    )
    field_np = vertices_wp.numpy()[:, 0].astype(np.float64)
    rhs_wp = wp.array(poisson_sp @ field_np, dtype=wp.float64, device=device)
    for _ in range(2):
        solution_wp = wp.zeros(n_vertices, dtype=wp.float64, device=device)
        solver.solve_poisson(rhs_wp, solution_wp)
        solution_np = solution_wp.numpy()
        error = (solution_np - solution_np.mean()) - (field_np - field_np.mean())
        assert np.abs(error).max() < 1e-5 * np.ptp(field_np)
    assert hierarchies == [n_vertices]


@pytest.mark.parametrize("probed", [True, False], ids=["probed", "after-a-rejected-iterate"])
def test_a_vector_diffusion_past_the_budget_is_marched(
    graded_saddle: GradedSaddle, monkeypatch: pytest.MonkeyPatch, probed: bool
) -> None:
    """
    Class A, against ``scipy.sparse.linalg.spsolve``: past the budget a tangent field is marched.

    With the budget set to nothing the vector heat system of ``saddle_graded`` cannot be factored:
    its analysis says so before any iteration and the field is marched at once over its scalar
    expansion, or (``probed`` off, the size test bypassed) its settled iterate fails its check,
    the fallback is refused and the field is marched then. Every vertex's vector, magnitudes
    spanning 1e-16, is within ``1e-6`` of itself of the direct solve's (measured 3.5e-9), with no
    warning, and the solver says it is ill-conditioned exactly when an iterate was rejected (never
    on the CPU, which asks for the factorization first).
    Mutation probe: returning the rejected iterate (the old fallback) misses a vector by 6 % of
    itself.
    """
    _, _, vertices_wp, faces_wp = graded_saddle
    device = vertices_wp.device
    monkeypatch.setattr(od.cholesky, "CHOLESKY_MEMORY_BUDGET", 0)
    if not probed:
        monkeypatch.setattr(od.linalg, "_FACTOR_ROW_BYTES", 0)
    mesh = od.Trimesh(vertices_wp, faces_wp)
    solver = mesh.heat_solver()
    n_vertices = vertices_wp.size
    rhs_np = np.zeros((n_vertices, 2))
    rhs_np[0] = (1.0, 0.0)
    field_wp = wp.zeros(n_vertices, dtype=wp.vec2d, device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solver.diffuse_tangent(wp.array(rhs_np, dtype=wp.vec2d, device=device), field_wp)
    assert solver.ill_conditioned == (not probed and wp.get_device(device).is_cuda)
    system_sp = bsr_to_csr(od.array.scalar_expansion(solver.vector_operators[0]))
    expected_np = spla.spsolve(system_sp.tocsc(), rhs_np.ravel()).reshape(n_vertices, 2)
    magnitude_np = np.linalg.norm(expected_np, axis=1)
    assert magnitude_np.min() < 1e-15 * magnitude_np.max()
    error_np = np.linalg.norm(field_wp.numpy() - expected_np, axis=1)
    assert np.all(error_np <= 1e-6 * magnitude_np)


@pytest.mark.parametrize("method", ["heat_geodesic", "potpourri3d"])
def test_log_map_past_the_budget_matches_its_factored_form(
    graded_saddle: GradedSaddle, monkeypatch: pytest.MonkeyPatch, method: od.heat.LogMapMethod
) -> None:
    """
    Ordito against ordito: past the budget ``log_map`` marches its stacked or paired diffusion.

    No reference factors past a budget. On ``saddle_graded`` the settled iterates fail their check,
    so within the budget ``log_map`` is factored: by blocks for ``"heat_geodesic"``'s stack of the
    vector and heat systems, as the vector system for ``"potpourri3d"``'s pair. With the budget set
    to nothing both are marched at once instead, and the log map must be the factored one to
    ``1e-5`` of its extent (measured 1.8e-7 and 5.4e-8), with no warning. Mutation probe: returning
    the rejected iterates (the old fallback) moves it by 3.8 % and 5.2 %.
    """
    _, _, vertices_wp, faces_wp = graded_saddle
    factored_np = od.heat.log_map(od.Trimesh(vertices_wp, faces_wp), 0, method=method).numpy()
    monkeypatch.setattr(od.cholesky, "CHOLESKY_MEMORY_BUDGET", 0)
    mesh = od.Trimesh(vertices_wp, faces_wp)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        marched_np = od.heat.log_map(mesh, 0, method=method).numpy()
    assert mesh.heat_solver().nbytes == 0
    assert np.abs(marched_np - factored_np).max() <= 1e-5 * np.abs(factored_np).max()


def test_a_stacked_diffusion_its_patches_solve_is_not_analysed(
    sphere_round: tuple[tm.Trimesh, wp.Mesh], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: what a solve asks of its factorization is not observable elsewhere.

    With every system declared one that might not fit the budget, ``log_map``'s stacked diffusion
    must not pay for the analysis that settles it where the patches solve the stack (CUDA), nor on
    the CPU, which factors it outright. Asking first, as the stack once did, fails the CUDA case.
    """
    _, mesh_wp = sphere_round
    monkeypatch.setattr(od.linalg, "_FACTOR_ROW_BYTES", 1 << 40)
    monkeypatch.setattr(od.linalg, "_FACTOR_ROW_BYTES_LEAST", 0)
    analyses: list[int] = []
    measure = od.linalg.factorization_nbytes

    def counting(matrix: Any, *args: Any) -> int:
        analyses.append(int(matrix.nrow))
        return measure(matrix, *args)

    monkeypatch.setattr(od.linalg, "factorization_nbytes", counting)
    logarithm = od.heat.log_map(mesh_wp.points, mesh_wp.indices, 0)
    assert np.isfinite(logarithm.numpy()).all()
    assert analyses == []


@pytest.mark.parametrize("on_trimesh", [False, True], ids=["vertices_faces", "trimesh"])
def test_a_discarded_factorization_is_logged(
    graded_saddle: GradedSaddle, caplog: pytest.LogCaptureFixture, on_trimesh: bool
) -> None:
    """
    Not a library comparison: the ``INFO`` record says exactly when a factorization is dropped.

    On the graded saddle the heat solve falls back to a factorization. The ``vertices, faces``
    call then drops it and says so; the `Trimesh` call keeps it and says nothing.
    """
    _, _, vertices_wp, faces_wp = graded_saddle
    sources_wp = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=vertices_wp.device)
    mesh = od.Trimesh(vertices_wp, faces_wp)
    with caplog.at_level(logging.INFO, logger="ordito.heat"):
        if on_trimesh:
            od.heat.heat_geodesic(mesh, sources_wp)
        else:
            od.heat.heat_geodesic(vertices_wp, faces_wp, sources_wp)
    discarded = [r for r in caplog.records if r.levelno == logging.INFO and "discard" in r.message]
    assert len(discarded) == (0 if on_trimesh else 1)
    assert (mesh.heat_solver(method="meshlab").nbytes > 0) == on_trimesh


def test_nothing_is_logged_where_nothing_was_factored(
    sphere_well_shaped: tuple[tm.Trimesh, wp.Mesh], caplog: pytest.LogCaptureFixture
) -> None:
    """
    Not a library comparison: a one-shot call on a well-conditioned mesh builds nothing to drop.

    So the ``vertices, faces`` form logs nothing at ``INFO`` on CUDA; the CPU, which factors at
    once, says so once a call.
    The well-shaped sphere: on the irregular one's needles CUDA factors at the first solve.
    """
    _, mesh_wp = sphere_well_shaped
    sources, vectors = _unit_transport_source(mesh_wp.device)
    with caplog.at_level(logging.INFO, logger="ordito.heat"):
        od.heat.heat_geodesic(mesh_wp.points, mesh_wp.indices, sources)
        od.heat.transport_tangent_vectors(mesh_wp.points, mesh_wp.indices, sources, vectors)
        od.heat.log_map(mesh_wp.points, mesh_wp.indices, 0)
    logged = [r for r in caplog.records if r.levelno >= logging.INFO]
    assert len(logged) == (0 if wp.get_device(mesh_wp.device).is_cuda else 3)


def test_release_factorizations_frees_them(
    sphere_well_shaped: tuple[tm.Trimesh, wp.Mesh], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: ``Trimesh.release_factorizations`` drops what the solvers kept.

    After two calls the mesh holds two factorizations; released, it holds none, and the next call
    starts counting afresh (on CUDA it iterates, building nothing; the CPU builds both again).
    The well-shaped sphere: on the irregular one's needles CUDA factors at the first solve.
    """
    _, mesh_wp = sphere_well_shaped
    sources, _ = _unit_transport_source(mesh_wp.device)
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    built = _count_factorizations(monkeypatch)
    for _ in range(2):
        od.heat.heat_geodesic(mesh, sources)
    solver = mesh.heat_solver(method="meshlab")
    assert len(built) == 2
    assert solver.nbytes > 0
    mesh.release_factorizations()
    assert solver.nbytes == 0
    assert mesh.heat_solver(method="meshlab") is not solver
    assert mesh.heat_solver(method="meshlab").nbytes == 0
    od.heat.heat_geodesic(mesh, sources)
    assert len(built) == (2 if wp.get_device(mesh_wp.device).is_cuda else 4)


# ---------------------------------------------------------------------------
# PointCloudHeatSolver
# ---------------------------------------------------------------------------


def _cloud_and_reference(
    mesh_wp: wp.Mesh,
) -> tuple[np.ndarray, pp3d.PointCloudHeatSolver, wp.array[wp.vec3]]:
    """
    Return a mesh's vertices as a ``float64`` cloud, potpourri3d's solver on it, and its normals.

    The cloud is the ``float32`` points ordito reads, widened, so both sides see one cloud; the
    normals are the reference's own (``get_tangent_frames``), uploaded for ordito to take.
    """
    points_np = np.ascontiguousarray(mesh_wp.points.numpy(), dtype=np.float64)
    solver_pp = pp3d.PointCloudHeatSolver(points_np)
    _, _, normals_pp = solver_pp.get_tangent_frames()
    return points_np, solver_pp, points_to_warp(normals_pp, mesh_wp.device)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("point_cloud_heat_distance", "potpourri3d")
@pytest.mark.parity("point_cloud_extend_scalar", "potpourri3d")
@pytest.mark.parity("point_cloud_transport_tangent_vectors", "potpourri3d")
@pytest.mark.parity("point_cloud_log_map", "potpourri3d")
def test_point_cloud_heat_solver_matches_potpourri3d(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A: ``potpourri3d.PointCloudHeatSolver``'s four answers, given its normals.

    The mesh's vertices alone, as a cloud. The reference takes its normal's sign from its SVD,
    which nothing reproduces; handed those normals, ordito builds the same frames and stars (see
    ``test_points.test_local_triangulation_matches_potpourri3d``), so the cover, its operators and
    every solve are the reference's: distance from two sources, the extension of two values,
    transport of two vectors of different lengths (which takes the magnitudes' extension rather
    than one shared length) and the log map, each against its reference at ``1e-5``. Measured worst
    gaps on ``sphere_irregular`` / ``saddle_graded``: distance 9e-9 / 1.4e-8 of the range,
    extension 1e-14, transport 4e-7 / 1e-7, log map 1.2e-7 / 9.5e-8, both devices.

    Non-vacuity: the distance spans the cloud, the extension takes both values, the transported
    field is resolved almost everywhere and turns (it is not one constant vector), and the log map
    reaches the distance's range.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    device = mesh_wp.device
    points_np, solver_pp, normals_wp = _cloud_and_reference(mesh_wp)
    n = points_np.shape[0]
    solver = od.heat.PointCloudHeatSolver(mesh_wp.points, normals=normals_wp)
    sources_np = np.array([0, n // 2], dtype=np.int32)
    sources_wp = wp.array(sources_np, dtype=wp.int32, device=device)

    basis_x_pp, basis_y_pp, normals_pp = solver_pp.get_tangent_frames()
    basis_x_wp, basis_y_wp, frame_normals_wp = solver.tangent_frames
    assert np.allclose(basis_x_wp.numpy(), basis_x_pp, rtol=1e-5, atol=1e-5)
    assert np.allclose(basis_y_wp.numpy(), basis_y_pp, rtol=1e-5, atol=1e-5)
    assert np.allclose(frame_normals_wp.numpy(), normals_pp, rtol=1e-5, atol=1e-5)

    distance_pp = np.asarray(solver_pp.compute_distance_multisource(sources_np.astype(np.int64)))
    assert np.ptp(distance_pp) > 1.0
    assert np.allclose(solver.distance(sources_wp).numpy(), distance_pp, rtol=1e-5, atol=1e-5)

    values_np = np.array([1.0, -2.0])
    extended_pp = np.asarray(solver_pp.extend_scalar(sources_np.astype(np.int64), values_np))
    assert extended_pp.min() < -1.9
    assert extended_pp.max() > 0.9
    extended_wp = solver.extend_scalar(
        sources_wp, wp.array(values_np, dtype=wp.float64, device=device)
    ).numpy()
    assert np.allclose(extended_wp, extended_pp, rtol=1e-5, atol=1e-5)

    vectors_np = np.array([[1.0, 0.5], [0.3, -1.0]], dtype=np.float32)
    transported_pp = np.asarray(
        solver_pp.transport_tangent_vectors(
            sources_np.astype(np.int64), vectors_np.astype(np.float64)
        )
    )
    transported_wp, resolved_wp = solver.transport_tangent_vectors(
        sources_wp, wp.array(vectors_np, dtype=wp.vec2, device=device)
    )
    resolved_np = resolved_wp.numpy()
    assert resolved_np.mean() > 0.9
    assert np.ptp(transported_pp[:, 0]) > 0.5
    assert np.allclose(
        transported_wp.numpy()[resolved_np], transported_pp[resolved_np], rtol=1e-5, atol=1e-5
    )

    logarithm_pp = np.asarray(solver_pp.compute_log_map(0))
    assert np.linalg.norm(logarithm_pp, axis=1).max() > 1.0
    assert np.allclose(solver.log_map(0).numpy(), logarithm_pp, rtol=1e-5, atol=1e-5)


def _cloud_ring(points_np: np.ndarray, *, flat: bool) -> np.ndarray:
    """
    Points of a cloud near a circle about its centre, in angular order: a closed curve.

    On a closed cloud (``flat=False``) the band nearest the plane through the centre
    perpendicular to the widest axis, a great circle; on an open, roughly flat one the band at
    half the extent from the centre in the plane of its two widest axes. Sorted by angle in that
    plane, so consecutive entries are neighbours, as a curve through a cloud is.
    """
    centered = points_np - points_np.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    if flat:
        planar = centered @ axes[:2].T
        radius = np.linalg.norm(planar, axis=1)
        band = np.flatnonzero(np.abs(radius - 0.5 * radius.max()) < 0.03 * radius.max())
    else:
        height = centered @ axes[0]
        band = np.flatnonzero(np.abs(height) < 0.03 * np.ptp(height))
        planar = centered @ axes[1:].T
    angle = np.arctan2(planar[band, 1], planar[band, 0])
    return band[np.argsort(angle)].astype(np.int32)


# ``MESHES``, each with the curve its topology admits (``_cloud_ring``'s ``flat``).
_CLOUD_RING_MESHES = [("sphere_irregular", False), ("saddle_graded", True)]


@pytest.mark.parametrize("level_set_constraint", ["zero_set", "none"])
@pytest.mark.parametrize(("mesh_name", "flat"), _CLOUD_RING_MESHES)
@pytest.mark.parity("point_cloud_heat_signed_distance", "potpourri3d")
def test_point_cloud_signed_distance_matches_potpourri3d(
    request: pytest.FixtureRequest, mesh_name: str, flat: bool, level_set_constraint: str
) -> None:
    """
    Class B (sign): ``potpourri3d.PointCloudHeatSolver.compute_signed_distance``, negated.

    ordito signs the field as ``heat_signed_distance`` does on a mesh, positive inside a
    counter-clockwise curve; the reference's point-cloud solver takes the other sign (its mesh
    solver ordito's), so the named transform negates the reference, given its normals.

    A closed ring through the cloud (``_cloud_ring``), as ``closed=True`` on ordito's side and
    with its first point repeated at the end on the reference's, both sides oriented by the
    reference's frame normals. Each mode against its reference name (``ZeroSet``, ``None``) at
    ``1e-5``: measured worst gap 2e-7 of a range of 1.3 on a jittered icosphere and 4.2e-6 of
    1.1 on ``saddle_graded``, whose graded far field amplifies the diffusion's rounding: a curve
    there with a long chord across the disk parted by 7e-5 far from it.

    Non-vacuity: the field takes both signs over the cloud, and the two modes' answers differ
    past the tolerance (the zero set pins the ring, the shift only centres it).
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    device = mesh_wp.device
    points_np, _, normals_wp = _cloud_and_reference(mesh_wp)
    ring_np = _cloud_ring(points_np, flat=flat)
    assert ring_np.shape[0] > 8
    _, _, normals_pp = pp3d.PointCloudHeatSolver(points_np).get_tangent_frames()
    reference_names = {"zero_set": "ZeroSet", "none": "None"}

    def reference(name: str) -> np.ndarray:
        return np.asarray(
            pp3d.PointCloudHeatSolver(points_np).compute_signed_distance(
                [[*ring_np.tolist(), int(ring_np[0])]],
                normals_pp,
                level_set_constraint=reference_names[name],
            )
        )

    field_pp = reference(level_set_constraint)
    assert field_pp.min() < 0.0 < field_pp.max()
    other = "none" if level_set_constraint == "zero_set" else "zero_set"
    assert not np.allclose(reference(other), field_pp, rtol=1e-5, atol=1e-5)
    solver = od.heat.PointCloudHeatSolver(mesh_wp.points, normals=normals_wp)
    field_wp = solver.signed_distance(
        wp.array(ring_np, dtype=wp.int32, device=device), level_set_constraint=level_set_constraint
    ).numpy()
    assert np.allclose(field_wp, -field_pp, rtol=1e-5, atol=1e-5)
    # The same normals passed to the call orient it as the solver's own frames do; this second
    # solve runs factored (the first iterated), so the two agree to the solves' accuracy.
    explicit_wp = solver.signed_distance(
        wp.array(ring_np, dtype=wp.int32, device=device),
        normals=normals_wp,
        level_set_constraint=level_set_constraint,
    ).numpy()
    assert np.allclose(explicit_wp, field_wp, rtol=1e-6, atol=1e-6)


def test_point_cloud_signed_distance_signs_as_the_mesh_does(device: str) -> None:
    """
    Ordito against ordito: the cloud's signed distance has ``heat_signed_distance``'s sign.

    A latitude ring around a sphere's north pole, counter-clockwise seen from outside, on the
    icosphere as a mesh and on its vertices as a cloud with outward normals. The two are
    different discretizations, so only their sign and shape are compared: both positive at the
    pole inside the ring and negative at the far pole, and the fields correlate. Pins the
    convention the cloud takes against the reference (see the potpourri3d comparison above),
    which a dropped negation flips: the correlation then reads -1.
    """
    vertices, faces = od.creation.icosphere(subdivisions=3, device=device)
    positions = vertices.numpy()
    ring_np = np.flatnonzero(np.abs(positions[:, 2] - 0.5) < 0.05)
    ring_np = ring_np[np.argsort(np.arctan2(positions[ring_np, 1], positions[ring_np, 0]))]
    ring = wp.array(ring_np.astype(np.int32), dtype=wp.int32, device=device)
    mesh_field = od.heat.heat_signed_distance(vertices, faces, ring).numpy()
    solver = od.heat.PointCloudHeatSolver(vertices, normals=vertices)
    cloud_field = solver.signed_distance(ring).numpy()
    north, south = int(np.argmax(positions[:, 2])), int(np.argmin(positions[:, 2]))
    assert mesh_field[north] > 0.0 > mesh_field[south]
    assert cloud_field[north] > 0.0 > cloud_field[south]
    assert np.corrcoef(mesh_field, cloud_field)[0, 1] > 0.99


def test_point_cloud_release_keeps_the_answers_and_an_empty_curve_is_zero(device: str) -> None:
    """
    Not a library comparison: ``release`` drops held memory only, and no curve has no distance.

    After ``release`` the solver holds nothing (``nbytes`` is zero) and answers as before, bit for
    bit, rebuilding whatever it needs. A curve with no point bounds no region, so the signed
    distance is zero everywhere rather than a solve against an empty right-hand side.
    """
    vertices, _faces = od.creation.icosphere(subdivisions=3, device=device)
    solver = od.heat.PointCloudHeatSolver(vertices, normals=vertices)
    sources = wp.array([0], dtype=wp.int32, device=device)
    before_np = solver.distance(sources).numpy()
    assert before_np.max() > 1.0  # non-vacuity: a real geodesic field, not zeros
    solver.release()
    assert solver.nbytes == 0
    assert np.array_equal(solver.distance(sources).numpy(), before_np)

    no_curve = warp_empty(0, wp.int32, device)
    signed_np = solver.signed_distance(no_curve).numpy()
    assert np.array_equal(signed_np, np.zeros(vertices.size))


@pytest.mark.parametrize("mesh_name", MESHES)
def test_point_cloud_frames_match_potpourri3d_up_to_the_normals_sign(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B (the normal's sign): estimated frames are potpourri3d's ``get_tangent_frames``.

    Both estimate the normal as the uncentred smallest singular vector of the neighbours' offsets;
    the reference signs it by its SVD and ordito by the SHOT rule. Flipping the normal flips
    ``basis_x`` (the normal crossed into a fixed axis) and keeps ``basis_y`` (their cross), so the
    named transform negates ``normal`` and ``basis_x`` where the normals point apart. Non-vacuity:
    the two sign rules disagree somewhere and agree somewhere, so the transform is exercised both
    ways.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    _, solver_pp, _ = _cloud_and_reference(mesh_wp)
    basis_x_pp, basis_y_pp, normals_pp = solver_pp.get_tangent_frames()
    basis_x_wp, basis_y_wp, normals_wp = (
        frame.numpy() for frame in od.heat.PointCloudHeatSolver(mesh_wp.points).tangent_frames
    )
    signs = np.sign(np.sum(normals_wp * normals_pp, axis=1))[:, None]
    assert np.unique(signs).shape[0] == 2
    assert np.allclose(signs * normals_wp, normals_pp, rtol=1e-5, atol=1e-5)
    assert np.allclose(signs * basis_x_wp, basis_x_pp, rtol=1e-5, atol=1e-5)
    assert np.allclose(basis_y_wp, basis_y_pp, rtol=1e-5, atol=1e-5)


def test_point_cloud_heat_solver_takes_duplicate_points(device: str) -> None:
    """
    Not a library comparison: a cloud with duplicated points gives finite fields.

    A duplicate shares every angle with its twin, and the reference breaks those ties by its
    unstable sort, so no reference answer is defined there. What is: the duplicates' degenerate
    triangles are mollified, so the distance stays finite and grows away from the source, and the
    log map's length is still the distance.
    """
    vertices, _ = od.creation.icosphere(subdivisions=3, device=device)
    points_np = vertices.numpy()
    points_wp = points_to_warp(np.concatenate([points_np, points_np[:50]]), device)
    solver = od.heat.PointCloudHeatSolver(points_wp)
    distance = solver.distance(wp.array([0], dtype=wp.int32, device=device)).numpy()
    assert np.isfinite(distance).all()
    assert distance[0] == 0.0
    assert distance.max() > 3.0
    radius = np.linalg.norm(solver.log_map(0).numpy(), axis=1)
    assert np.allclose(radius, distance, atol=1e-5)


def test_point_cloud_heat_solver_guards_its_arguments(device: str) -> None:
    """
    Not a library comparison: the constructor and the solves refuse what they cannot answer.

    A ``k`` outside ``[1, 64]``, a cloud with no ``k`` neighbours per point and a normal table of
    the wrong length are refused on construction; a source or curve point outside the cloud, a
    vector or normal table not matching, or an unknown level-set constraint, at the solve.
    """
    vertices, _ = od.creation.icosphere(subdivisions=1, device=device)
    for k in (0, 65, int(vertices.shape[0])):
        with pytest.raises(ValueError, match=r"k must be|neighbours per point"):
            od.heat.PointCloudHeatSolver(vertices, k=k)
    with pytest.raises(ValueError, match="normals"):
        od.heat.PointCloudHeatSolver(vertices, normals=wp.zeros(3, dtype=wp.vec3, device=device))
    solver = od.heat.PointCloudHeatSolver(vertices, k=8)
    outside = wp.array([int(vertices.shape[0])], dtype=wp.int32, device=device)
    with pytest.raises(ValueError, match="sources"):
        solver.distance(outside)
    with pytest.raises(ValueError, match="source must be"):
        solver.log_map(-1)
    with pytest.raises(ValueError, match="vectors"):
        solver.transport_tangent_vectors(
            wp.array([0], dtype=wp.int32, device=device), wp.zeros(2, dtype=wp.vec2, device=device)
        )
    with pytest.raises(ValueError, match="level_set_constraint"):
        solver.signed_distance(
            wp.array([0, 1, 2], dtype=wp.int32, device=device), level_set_constraint="multiple"
        )
    with pytest.raises(ValueError, match="curve_points"):
        solver.signed_distance(outside)
    with pytest.raises(ValueError, match="normals"):
        solver.signed_distance(
            wp.array([0, 1, 2], dtype=wp.int32, device=device),
            normals=wp.zeros(3, dtype=wp.vec3, device=device),
        )


# ---------------------------------------------------------------------------
# tangent_to_world and edge cases
# ---------------------------------------------------------------------------


def test_tangent_to_world_reproduces_the_frames(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    _, mesh_wp = sphere_irregular
    basis_x_wp, basis_y_wp, _ = od.tangent_space.vertex_tangent_frames(
        mesh_wp.points, mesh_wp.indices
    )
    n_vertices = mesh_wp.points.size
    tangent = wp.array(
        np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (n_vertices, 1)),
        dtype=wp.vec2,
        device=mesh_wp.device,
    )
    world = od.heat.tangent_to_world(tangent, basis_x_wp, basis_y_wp)
    assert np.allclose(world.numpy(), basis_y_wp.numpy(), rtol=1e-6, atol=1e-6)


# A returned field and the number of values it must hold, every one of them zero.
_Sized = tuple["wp.array[Any]", int]


def _empty_mesh(device: str) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    return warp_empty(0, wp.vec3, device), warp_empty(0, wp.int32, device)


def _icosahedron_wp(device: str) -> wp.Mesh:
    return trimesh_to_warp(tm.creation.icosahedron(), device)


def _no_faces_distance(device: str) -> list[_Sized]:
    vertices_wp = wp.zeros(4, dtype=wp.vec3, device=device)
    sources_wp = wp.array([0], dtype=wp.int32, device=device)
    distance_wp = od.heat.heat_geodesic(vertices_wp, warp_empty(0, wp.int32, device), sources_wp)
    return [(distance_wp, 4)]


def _no_sources_distance(device: str) -> list[_Sized]:
    mesh_wp = _icosahedron_wp(device)
    distance_wp = od.heat.heat_geodesic(
        mesh_wp.points, mesh_wp.indices, warp_empty(0, wp.int32, device)
    )
    return [(distance_wp, mesh_wp.points.size)]


def _empty_signed_distance(device: str) -> list[_Sized]:
    vertices_wp, faces_wp = _empty_mesh(device)
    curve_wp = warp_empty(0, wp.int32, device)
    return [(od.heat.heat_signed_distance(vertices_wp, faces_wp, curve_wp), 0)]


def _empty_vector_heat(device: str) -> list[_Sized]:
    vertices_wp, faces_wp = _empty_mesh(device)
    empty_int = warp_empty(0, wp.int32, device)
    extended_wp = od.heat.extend_scalar(
        vertices_wp, faces_wp, empty_int, warp_empty(0, wp.float64, device)
    )
    transported_wp, resolved_wp = od.heat.transport_tangent_vectors(
        vertices_wp, faces_wp, empty_int, warp_empty(0, wp.vec2, device)
    )
    log_wp = od.heat.log_map(vertices_wp, faces_wp, 0)
    return [(extended_wp, 0), (transported_wp, 0), (resolved_wp, 0), (log_wp, 0)]


def _empty_tangent_source(device: str) -> list[_Sized]:
    mesh_wp = _icosahedron_wp(device)
    vector_system, _scalar, _frames, _preconditioner = od.heat.vector_heat_operators(
        mesh_wp.points, mesh_wp.indices
    )
    diffused_wp = od.heat.diffuse_tangent_field(vector_system, warp_empty(0, wp.vec2d, device))
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    on_mesh_wp = od.heat.diffuse_tangent_field(mesh, warp_empty(0, wp.vec2d, device))
    return [(diffused_wp, 0), (on_mesh_wp, 0)]


_EMPTY_CASES: list[tuple[str, Callable[[str], list[_Sized]]]] = [
    ("heat_geodesic_no_faces", _no_faces_distance),
    ("heat_geodesic_no_sources", _no_sources_distance),
    ("heat_signed_distance_empty_mesh", _empty_signed_distance),
    ("vector_heat_empty_mesh", _empty_vector_heat),
    ("diffuse_tangent_field_empty_source", _empty_tangent_source),
]


@pytest.mark.parametrize("case", [pytest.param(case, id=case_id) for case_id, case in _EMPTY_CASES])
def test_empty_inputs_return_zero_fields(device: str, case: Callable[[str], list[_Sized]]) -> None:
    """
    Not a library comparison: an empty mesh, face set or source has an all-zero answer.

    Each entry point returns one value per vertex -- zero where there is no heat to diffuse, and
    nothing on an empty mesh -- and ``diffuse_tangent_field`` returns an empty field for an empty
    source without entering the solver.
    """
    for result_wp, n_values in case(device):
        assert result_wp.shape == (n_values,)
        assert not result_wp.numpy().any()


def _shifted(indices_np: np.ndarray, n_vertices: int, device: str) -> wp.array[wp.int32]:
    """``indices_np`` with its last entry moved to ``n_vertices``, one past the last vertex."""
    shifted_np = np.array(indices_np, dtype=np.int32)
    shifted_np[-1] = n_vertices
    return wp.array(shifted_np, dtype=wp.int32, device=device)


_OUT_OF_RANGE_CASES: list[tuple[str, Callable[[wp.Mesh, str], object]]] = [
    (
        "heat_geodesic",
        lambda m, d: od.heat.heat_geodesic(
            m.points, m.indices, _shifted(np.array([0, 1]), m.points.size, d)
        ),
    ),
    (
        "heat_geodesic_negative",
        lambda m, d: od.heat.heat_geodesic(
            m.points, m.indices, wp.array([-1], dtype=wp.int32, device=d)
        ),
    ),
    (
        "heat_signed_distance",
        lambda m, d: od.heat.heat_signed_distance(
            m.points, m.indices, _shifted(np.array([0, 1, 2]), m.points.size, d)
        ),
    ),
    (
        "extend_scalar",
        lambda m, d: od.heat.extend_scalar(
            m.points,
            m.indices,
            _shifted(np.array([0, 1]), m.points.size, d),
            wp.array([1.0, 2.0], dtype=wp.float64, device=d),
        ),
    ),
    (
        "transport_tangent_vectors",
        lambda m, d: od.heat.transport_tangent_vectors(
            m.points,
            m.indices,
            _shifted(np.array([0, 1]), m.points.size, d),
            wp.array([[1.0, 0.0], [0.0, 1.0]], dtype=wp.vec2, device=d),
        ),
    ),
    ("log_map", lambda m, _d: od.heat.log_map(m.points, m.indices, m.points.size)),
]


@pytest.mark.parametrize(
    "call", [pytest.param(call, id=case_id) for case_id, call in _OUT_OF_RANGE_CASES]
)
def test_vertex_indices_out_of_range_raise(
    device: str, call: Callable[[wp.Mesh, str], object]
) -> None:
    """
    Not a library comparison: a source or curve vertex outside the mesh raises ``ValueError``.

    The seeding kernels skip such an index rather than write past the field, and the call refuses
    instead of returning the distance to the sources that remained.
    """
    mesh_wp = _icosahedron_wp(device)
    with pytest.raises(ValueError, match="vertex index"):
        call(mesh_wp, device)


def test_rejected_sources_do_not_count_as_a_solve(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: a rejected ``heat_geodesic`` leaves its `Trimesh`'s solver untouched.

    The sources are checked before the heat solve, so the next valid call is the solver's first --
    on CUDA it iterates and builds nothing -- and the one after factors both systems, as
    ``test_trimesh_factors_on_the_second_solve_and_reuses_it`` pins without the rejected call. The
    CPU factors them on the first.
    """
    mesh_wp = trimesh_to_warp(tm.creation.icosphere(subdivisions=2), device)
    n_vertices = mesh_wp.points.size
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    built = _count_factorizations(monkeypatch)
    with pytest.raises(ValueError, match="vertex index"):
        od.heat.heat_geodesic(mesh, wp.array([n_vertices], dtype=wp.int32, device=device))
    sources_wp = wp.array([0], dtype=wp.int32, device=device)
    first = [] if wp.get_device(device).is_cuda else [n_vertices] * 2
    for expected in (first, [n_vertices] * 2):
        od.heat.heat_geodesic(mesh, sources_wp)
        assert built == expected


def test_extend_scalar_and_transport_reject_mismatched_lengths(device: str) -> None:
    """Not a library comparison: one value or vector per source, or ``ValueError``."""
    mesh_wp = _icosahedron_wp(device)
    sources_wp = wp.array([0, 1], dtype=wp.int32, device=device)
    with pytest.raises(ValueError, match="values"):
        od.heat.extend_scalar(
            mesh_wp.points,
            mesh_wp.indices,
            sources_wp,
            wp.zeros(1, dtype=wp.float64, device=device),
        )
    with pytest.raises(ValueError, match="vectors"):
        od.heat.transport_tangent_vectors(
            mesh_wp.points, mesh_wp.indices, sources_wp, wp.zeros(1, dtype=wp.vec2, device=device)
        )


# --- od.config.deterministic(False): the arrival-order block commits ---


def _heat_call(mesh_wp: wp.Mesh, function: str) -> list[np.ndarray]:
    """One heat-method call on ``vertices, faces``, as the arrays it returns."""
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    device = vertices_wp.device
    if function == "heat_geodesic":
        sources_wp = wp.array([0, 7], dtype=wp.int32, device=device)
        distance = od.heat.heat_geodesic(vertices_wp, faces_wp, sources_wp)
        return [distance.numpy()]
    if function == "heat_signed_distance":
        loop_wp = od.boundary.boundary_loops(vertices_wp, faces_wp)[0]
        distance = od.heat.heat_signed_distance(
            vertices_wp, faces_wp, loop_wp, level_set_constraint="none"
        )
        return [distance.numpy()]
    if function == "log_map":
        return [od.heat.log_map(vertices_wp, faces_wp, 0).numpy()]
    if function == "log_map_potpourri3d":
        return [od.heat.log_map(vertices_wp, faces_wp, 0, method="potpourri3d").numpy()]
    if function == "heat_operators":
        system = od.heat.heat_operators(vertices_wp, faces_wp)[0]
    else:
        system = od.heat.vector_heat_operators(vertices_wp, faces_wp)[0]
    # The stored blocks only: ``values`` is allocated at a capacity whose tail is scratch.
    n_blocks = int(system.offsets.numpy()[int(system.nrow)])
    return [system.values.numpy()[:n_blocks]]


@pytest.mark.parametrize(
    "function",
    ["heat_geodesic", "heat_signed_distance", "log_map", "heat_operators", "vector_heat_operators"],
)
def test_heat_arrival_order_agrees_with_the_default(
    request: pytest.FixtureRequest, function: str
) -> None:
    """
    Ordito against ordito: determinism off returns the default's field to rounding.

    The mode reaches the shift a distance is centred by and, for the two builders, the edge-length
    sums behind the default ``t``; only their block commits change, so the fields may differ in
    the last bits on CUDA and nowhere else. The reference comparisons above pin the default.
    ``heat_signed_distance`` runs on the open fixture's rim, with the shift its ``"none"`` mode
    reads.
    """
    mesh_name = "saddle_graded" if function == "heat_signed_distance" else "sphere_irregular"
    _, mesh_wp = request.getfixturevalue(mesh_name)
    fixed = _heat_call(mesh_wp, function)
    with od.config.deterministic(False):
        arrival = _heat_call(mesh_wp, function)
    for fixed_np, arrival_np in zip(fixed, arrival, strict=True):
        assert np.ptp(fixed_np) > 1e-3
        assert np.allclose(fixed_np, arrival_np, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(
    ("function", "mesh_name"),
    [
        ("heat_geodesic", "saddle_graded"),
        ("heat_signed_distance", "saddle_graded"),
        ("log_map", "saddle_graded"),
        ("log_map", "icosphere"),
        ("log_map_potpourri3d", "saddle_graded"),
        ("log_map_potpourri3d", "icosphere"),
    ],
)
def test_heat_solvers_are_reproducible(
    request: pytest.FixtureRequest, function: str, mesh_name: str
) -> None:
    """
    Ordito against ordito: under the deterministic mode the identical call returns identical bits.

    No reference library can carry this: it is a claim about this implementation's summation
    order. The divergence the Poisson solve integrates and the log map's radial direction were
    float atomic scatters, so on CUDA every call differed (20 distinct fields in 20 calls of each
    case here): by up to 3.6e-16 of the range in the distances, 1.7e-7 in the graded log map, and
    7.7e-2 at the antipode of the log map's source on the sphere -- the cut locus, where the faces'
    directions cancel and the scatter's arrival order chose the angle. Each is now stored per
    corner and summed per vertex in ascending corner order
    (``kernels/scatter.sum_sorted_corner_values``). The CPU device was exact before and returns
    the same bits as before.

    Asserted as exact equality: a tolerance would admit exactly the noise this pins. The
    icosphere case checks that the antipode is in the field (a non-zero radius near pi; the vector
    heat method's own radius, ``method="potpourri3d"``, reads 2.98 there).
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    runs = [_heat_call(mesh_wp, function) for _ in range(5)]
    if mesh_name == "icosphere":
        antipode = int(np.argmin(mesh_wp.points.numpy() @ mesh_wp.points.numpy()[0]))
        assert np.linalg.norm(runs[0][0][antipode]) > 2.9
    for first_np in runs[0]:
        assert np.ptp(first_np) > 1e-3
    for other in runs[1:]:
        for first_np, other_np in zip(runs[0], other, strict=True):
            assert np.array_equal(first_np, other_np)
