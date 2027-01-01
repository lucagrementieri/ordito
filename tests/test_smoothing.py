"""Regression tests for ``ordito.smoothing`` against trimesh / igl (CPU reference)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast

import igl
import numpy as np
import numpy.typing as npt
import pymeshlab as ml
import pytest
import pytorch3d.ops as p3d_ops
import pyvista as pv
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import trimesh as tm
import trimesh.smoothing as tms
import warp as wp
import warp.sparse as wps
from meshlib import mrmeshnumpy as mn
from meshlib import mrmeshpy as mm
from scipy.spatial import cKDTree

import ordito as od
import ordito.typing as odt
from benchmarks.meshes import BUILDERS
from ordito.kernels import array as kernel_array
from ordito.kernels import laplacian as kernel_laplacian
from ordito.kernels import smoothing as kernel_smoothing
from ordito.kernels.algorithms import conjugate_gradient as kernel_cg
from ordito.kernels.algorithms import corner_rings as kernel_corner_rings
from tests.comparisons import assert_provenance_describes, meshlab_umbrella
from tests.conftest import (
    MESHES,
    OPEN_MESHES,
    saddle_graded_arrays,
    saddle_graded_large_arrays,
    sphere_irregular_arrays,
)
from tests.conversions import (
    faces_igl,
    meshlib_bitset_to_numpy,
    meshlib_to_trimesh,
    numpy_to_meshlib,
    numpy_to_meshlib_bitset,
    numpy_to_warp,
    points_to_warp,
    trimesh_to_meshlib,
    trimesh_to_open3d,
    trimesh_to_pymeshlab,
    trimesh_to_pytorch3d,
    trimesh_to_pyvista,
    trimesh_to_warp,
    warp_empty,
    warp_to_trimesh,
)

if TYPE_CHECKING:
    from typing_extensions import Buffer


def _meshlab_taubin_umbrella(mesh_tm: tm.Trimesh, device: str) -> odt.BsrMatrix[wp.float32]:
    """Upload [`meshlab_umbrella`][tests.comparisons.meshlab_umbrella]'s Taubin form to Warp."""
    operator_sp = meshlab_umbrella(np.asarray(mesh_tm.faces), len(mesh_tm.vertices), taubin=True)
    return _bsr_from_scipy(operator_sp.tocoo(), device)


def _bsr_from_scipy(matrix_sp: sp.coo_matrix, device: str) -> odt.BsrMatrix[wp.float32]:
    """Upload a SciPy operator as a ``float32`` Warp BSR matrix: the reference's own stencil."""
    operator = wps.bsr_from_triplets(
        matrix_sp.shape[0],
        matrix_sp.shape[1],
        wp.array(matrix_sp.row.astype(np.int32), dtype=wp.int32, device=device),
        wp.array(matrix_sp.col.astype(np.int32), dtype=wp.int32, device=device),
        wp.array(matrix_sp.data.astype(np.float32), dtype=wp.float32, device=device),
    )
    assert odt.has_blocks(operator, wp.float32)
    return operator


def _noisy_icosphere(subdivisions: int = 2, sigma: float = 0.01, seed: int = 0) -> tm.Trimesh:
    """Build a closed, evenly tessellated mesh carrying noise for a smoother to remove."""
    mesh_tm = tm.creation.icosphere(subdivisions=subdivisions)
    mesh_tm.vertices = mesh_tm.vertices + np.random.default_rng(seed).normal(
        0.0, sigma, mesh_tm.vertices.shape
    )
    return mesh_tm


def _noisy_icosphere_3(device: str) -> tuple[tm.Trimesh, wp.array[wp.vec3], wp.array[wp.int32]]:
    """Return ``icosphere(3)`` carrying 2 % noise, and its vertex and face buffers on ``device``."""
    mesh_tm = _noisy_icosphere(3, 0.02)
    mesh_wp = trimesh_to_warp(mesh_tm, device)
    return mesh_tm, mesh_wp.points, mesh_wp.indices


@pytest.mark.parametrize(
    ("mesh_name", "iterations", "volume_constraint", "cotangent_operator"),
    [
        pytest.param("saddle_graded", 8, False, False, id="saddle_graded"),
        pytest.param("sphere_irregular", 8, True, False, id="sphere_irregular-volume_constraint"),
        pytest.param("saddle_graded", 6, False, True, id="saddle_graded-pluggable_operator"),
    ],
)
@pytest.mark.parity("filter_laplacian_integration", "trimesh")
def test_filter_laplacian_matches_trimesh(
    request: pytest.FixtureRequest,
    mesh_name: str,
    iterations: int,
    volume_constraint: bool,
    cotangent_operator: bool,
) -> None:
    """
    Class A: explicit Laplacian smoothing against ``trimesh.smoothing.filter_laplacian``.

    On an open fixture with the default uniform operator, with the volume constraint (on a closed
    mesh, where the volume is defined), and with a pluggable operator: ordito's
    ``laplacian(equal_weight=False)`` handed in, against trimesh's ``laplacian_calculation`` of the
    same weighting.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh_ref = mesh_tm.copy()
    operator = None
    operator_tm = None
    if cotangent_operator:
        operator = od.laplacian.laplacian(mesh_wp.points, mesh_wp.indices, equal_weight=False)
        operator_tm = tms.laplacian_calculation(mesh_ref, equal_weight=False)

    smoothed_wp = od.smoothing.filter_laplacian(
        mesh_wp.points,
        mesh_wp.indices,
        iterations=iterations,
        volume_constraint=volume_constraint,
        laplacian_operator=operator,
    )
    tms.filter_laplacian(
        mesh_ref,
        iterations=iterations,
        volume_constraint=volume_constraint,
        laplacian_operator=operator_tm,
    )

    assert np.allclose(smoothed_wp.numpy(), mesh_ref.vertices, rtol=1e-5, atol=1e-5)


def test_filter_laplacian_trimesh_is_jacobi(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Ordito against ordito: ``method="trimesh"`` is the default ``"jacobi"``, bit for bit.

    The alias names the library the default reproduces; trimesh is the oracle of both
    (``test_filter_laplacian_matches_trimesh``).
    """
    _, mesh_wp = saddle_graded
    jacobi_wp = od.smoothing.filter_laplacian(mesh_wp.points, mesh_wp.indices, iterations=4)
    trimesh_wp = od.smoothing.filter_laplacian(
        mesh_wp.points, mesh_wp.indices, iterations=4, method="trimesh"
    )
    assert not np.array_equal(jacobi_wp.numpy(), mesh_wp.points.numpy())  # non-vacuity: it moved
    assert np.array_equal(trimesh_wp.numpy(), jacobi_wp.numpy())


def test_filter_laplacian_matches_trimesh_above_the_row_chunk_gate(device: str) -> None:
    """
    Class A: explicit Laplacian smoothing against trimesh above the row-chunk gate.

    ``kernels/laplacian.operator_row`` walks a row four entries a step on CUDA only above
    ``OPERATOR_ROW_CHUNK_FROM`` rows, which every fixture is under, so a noisy ``icosphere(8)``
    (655 362 vertices) stands in; the count is asserted so the test cannot fall below the gate
    unnoticed. Every explicit and implicit pass shares that row; the implicit one is not compared
    here because trimesh's direct solve takes minutes at this size. A masked slot added moves
    every row.
    """
    mesh_tm = _noisy_icosphere(8, 0.002)
    assert mesh_tm.vertices.shape[0] > kernel_laplacian.OPERATOR_ROW_CHUNK_FROM
    mesh_wp = trimesh_to_warp(mesh_tm, device)
    mesh_ref = mesh_tm.copy()

    smoothed_wp = od.smoothing.filter_laplacian(
        mesh_wp.points, mesh_wp.indices, iterations=3, volume_constraint=False
    )
    tms.filter_laplacian(mesh_ref, iterations=3, volume_constraint=False)

    assert np.allclose(smoothed_wp.numpy(), mesh_ref.vertices, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("iterations", [1, 10])
@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("filter_laplacian_integration", "pymeshlab")
def test_filter_laplacian_matches_pymeshlab(
    request: pytest.FixtureRequest, mesh_name: str, iterations: int
) -> None:
    """
    Class A: MeshLab's smoothing, through ordito's own copy of its stencil.

    Each side is configured to the same filter. ``cotangentweight=False`` selects MeshLab's uniform
    scheme (the benchmark passes it too); ``lamb=1.0`` is its full step, which replaces the vertex
    by the weighted mean rather than interpolating toward it; and the operator is
    [`face_weighted_laplacian`][ordito.laplacian.face_weighted_laplacian], because MeshLab's
    uniform Laplacian is *not* the 1-ring mean -- neighbours weigh by the faces on their edge and
    the vertex counts itself -- and on a rim it is a different stencil again (a rim vertex sees
    only its rim neighbours).

    Measured agreement at 1 / 10 passes, both devices: **3.0e-07 / 1.4e-06** on
    ``sphere_irregular`` and **6.0e-08 / 3.0e-07** on ``saddle_graded``, against **3.7e-02 /
    5.2e-02** and **1.4e-01 / 3.4e-01** with ordito's default operator. So this is the assert that
    pins both of MeshLab's stencils, interior and rim; with either wrong it fails by five orders of
    magnitude. This also exercises the pluggable-operator path the benchmark's
    ``filter_laplacian_integration`` group times.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.apply_coord_laplacian_smoothing(
        stepsmoothnum=iterations, cotangentweight=False, boundary=True
    )
    smoothed_pml = meshset_pml.current_mesh().vertex_matrix()
    assert np.abs(smoothed_pml - mesh_tm.vertices).max() > 1e-2  # non-vacuity: it moved

    smoothed_wp = od.smoothing.filter_laplacian(
        mesh_wp.points,
        mesh_wp.indices,
        lamb=1.0,
        iterations=iterations,
        volume_constraint=False,
        laplacian_operator=od.laplacian.face_weighted_laplacian(mesh_wp.points, mesh_wp.indices),
    )
    assert np.allclose(smoothed_wp.numpy(), smoothed_pml, rtol=1e-5, atol=1e-5)


@pytest.mark.parity("filter_laplacian_pyvista", "pyvista")
@pytest.mark.parametrize(("lamb", "iterations", "edge_angle"), [(0.5, 10, 15), (0.3, 5, 60)])
@pytest.mark.parametrize("rim_smoothing", [True, False])
@pytest.mark.parametrize("mesh_name", [*MESHES, "torus_irregular_holes"])
def test_filter_laplacian_pyvista_matches_pyvista(
    request: pytest.FixtureRequest,
    mesh_name: str,
    rim_smoothing: bool,
    lamb: float,
    iterations: int,
    edge_angle: int,
) -> None:
    """
    Class A: ``method="pyvista"`` is ``vtkSmoothPolyDataFilter`` without feature smoothing.

    VTK moves each vertex in index order toward the mean of its neighbours as they stand (a
    Gauss-Seidel sweep); a rim vertex slides along its two rim neighbours unless the rim turns
    there by more than the edge angle, and stays put with boundary smoothing off. The open
    fixtures pin the rim rule at both settings (``torus_irregular_holes``: several rims), and the
    two angles move vertices between the sliding and fixed classes. The default simultaneous step
    is asserted to differ, so the sweep order is what agrees.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    smoothed_pv = np.asarray(
        trimesh_to_pyvista(mesh_tm)
        .smooth(
            n_iter=iterations,
            relaxation_factor=lamb,
            edge_angle=edge_angle,
            boundary_smoothing=rim_smoothing,
            feature_smoothing=False,
            convergence=0.0,
        )
        .points
    )
    assert np.abs(smoothed_pv - mesh_tm.vertices).max() > 1e-2  # non-vacuity: it moved
    vertices, faces = mesh_wp.points, mesh_wp.indices
    smoothed_wp = od.smoothing.filter_laplacian(
        vertices,
        faces,
        lamb,
        iterations,
        volume_constraint=False,
        method="pyvista",
        edge_angle=edge_angle,
        rim_smoothing=rim_smoothing,
    )
    assert np.allclose(smoothed_wp.numpy(), smoothed_pv, rtol=1e-5, atol=1e-5)
    jacobi_wp = od.smoothing.filter_laplacian(
        vertices, faces, lamb, iterations, volume_constraint=False
    )
    assert not np.allclose(jacobi_wp.numpy(), smoothed_pv, rtol=1e-5, atol=1e-5)


def _glued_sheets(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Three jittered strips meeting along one seam, numbered and ordered at random.

    Each seam edge carries three faces, so the seam vertices take VTK's crowded-edge rule.
    """
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.0, 1.0, 9)
    vertices = [np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)]
    faces: list[tuple[int, int, int]] = []
    for angle in (0.0, 2.0, 4.1):
        base = sum(rows.shape[0] for rows in vertices)
        direction = np.array([0.0, math.cos(angle), math.sin(angle)])
        for row in (1, 2, 3):
            vertices.append(vertices[0] + 0.15 * row * direction)

        def index(row: int, i: int, base: int = base) -> int:
            return i if row == 0 else base + (row - 1) * xs.shape[0] + i

        for row in range(3):
            for i in range(xs.shape[0] - 1):
                a, b = index(row, i), index(row, i + 1)
                c, d = index(row + 1, i), index(row + 1, i + 1)
                faces += [(a, b, d), (a, d, c)]
    vertices_np = np.concatenate(vertices)
    vertices_np = vertices_np + rng.normal(0.0, 0.01, vertices_np.shape)
    order = rng.permutation(vertices_np.shape[0])
    faces_np = np.argsort(order)[np.asarray(faces)][rng.permutation(len(faces))]
    return vertices_np[order], faces_np.astype(np.int32)


@pytest.mark.parity("filter_laplacian_pyvista", "pyvista")
@pytest.mark.parametrize("edge_angle", [15, 60])
@pytest.mark.parametrize("rim_smoothing", [True, False])
def test_filter_laplacian_pyvista_slides_along_crowded_edges(
    device: str, rim_smoothing: bool, edge_angle: int
) -> None:
    """
    Class A: VTK slides a vertex on two crowded edges along them, rims or no rim smoothing.

    ``vtkSmoothPolyDataFilter`` treats an edge of three or more faces as a feature edge, like a
    rim edge but untouched by ``boundary_smoothing``, where ``vtkWindowedSincPolyDataFilter`` fixes
    its vertices. Three strips glued along a seam put seven vertices on two crowded edges each and
    the two seam ends on one crowded and one rim edge; the seam's interior is asserted to move.
    """
    vertices_np, faces_np = _glued_sheets(seed=0)
    mesh_tm = tm.Trimesh(vertices_np, faces_np, process=False)
    smoothed_pv = np.asarray(
        trimesh_to_pyvista(mesh_tm)
        .smooth(
            n_iter=10,
            relaxation_factor=0.4,
            edge_angle=edge_angle,
            boundary_smoothing=rim_smoothing,
            feature_smoothing=False,
            convergence=0.0,
        )
        .points
    )
    edges_tm = mesh_tm.edges_sorted
    _, inverse, uses = np.unique(edges_tm, axis=0, return_inverse=True, return_counts=True)
    seam = np.unique(edges_tm[uses[inverse.ravel()] == 3])
    assert seam.shape[0] == 9
    assert np.abs(smoothed_pv[seam] - vertices_np[seam]).max() > 1e-3  # the seam slides

    vertices, faces = numpy_to_warp(vertices_np, faces_np, device)
    smoothed_wp = od.smoothing.filter_laplacian(
        vertices,
        faces,
        0.4,
        10,
        volume_constraint=False,
        method="pyvista",
        edge_angle=edge_angle,
        rim_smoothing=rim_smoothing,
    )
    assert np.allclose(smoothed_wp.numpy(), smoothed_pv, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("sweeps", [1, 10])
@pytest.mark.parametrize("mesh_name", MESHES)
def test_filter_laplacian_pyvista_waves_equal_the_serial_sweep(
    request: pytest.FixtureRequest, mesh_name: str, sweeps: int
) -> None:
    """
    Ordito against ordito: the CUDA wavefront writes the serial sweep's bits.

    The wavefront and the one-thread loop are two schedules of the same updates, and only the
    serial one has the reference to answer to directly (it is the CPU path). ``saddle_graded`` is
    numbered row by row, so its waves run past one batch and are read more than once;
    ``sphere_irregular``'s numbering is scrambled.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    vertices, faces = mesh_wp.points, mesh_wp.indices
    stencil = od.smoothing._umbrella_stencils(  # pyright: ignore[reportPrivateUsage]
        vertices, faces, 15.0, True, crowded_slides=True
    )
    waves = od.array.astype(vertices, wp.vec3d)
    serial = od.array.astype(vertices, wp.vec3d)
    od.smoothing._gauss_seidel_sweeps(  # pyright: ignore[reportPrivateUsage]
        waves, stencil, wp.float64(0.5), sweeps
    )
    wp.launch(
        kernel_smoothing.gauss_seidel_sweeps,
        dim=1,
        inputs=[serial, *stencil, wp.float64(0.5), sweeps],
        device=vertices.device,
    )
    assert np.abs(serial.numpy() - vertices.numpy()).max() > 1e-3  # non-vacuity: it moved
    assert np.array_equal(waves.numpy(), serial.numpy())


@pytest.mark.parametrize("mesh_name", MESHES)
def test_filter_laplacian_pyvista_recorded_schedule_is_exact(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: a sweep replaying the first one's recorded wave count is the serial one.

    The volume-constrained sweeps record the schedule's length once and issue exactly that many
    waves after, with no readback. The replay must write the serial sweep's bits, and one wave
    fewer must not (so the length is exact, not an overrun the fixpoint absorbs). The CPU device
    runs the serial loop and records nothing.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    vertices, faces = mesh_wp.points, mesh_wp.indices
    stencil = od.smoothing._umbrella_stencils(  # pyright: ignore[reportPrivateUsage]
        vertices, faces, 15.0, True, crowded_slides=True
    )
    sweeps = od.smoothing._gauss_seidel_sweeps  # pyright: ignore[reportPrivateUsage]
    serial = od.array.astype(vertices, wp.vec3d)
    wp.launch(
        kernel_smoothing.gauss_seidel_sweeps,
        dim=1,
        inputs=[serial, *stencil, wp.float64(0.5), 1],
        device=vertices.device,
    )
    recorded = od.array.astype(vertices, wp.vec3d)
    waves = sweeps(recorded, stencil, wp.float64(0.5), 1, record=True)
    assert np.array_equal(recorded.numpy(), serial.numpy())
    if vertices.device.is_cpu:
        assert waves is None
        return
    assert waves is not None
    assert waves > 1
    replayed = od.array.astype(vertices, wp.vec3d)
    assert sweeps(replayed, stencil, wp.float64(0.5), 1, waves) == waves
    assert np.array_equal(replayed.numpy(), serial.numpy())
    short = od.array.astype(vertices, wp.vec3d)
    sweeps(short, stencil, wp.float64(0.5), 1, waves - 1)
    assert not np.array_equal(short.numpy(), serial.numpy())


def test_filter_laplacian_pyvista_keeps_the_volume(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: VTK has no volume constraint; the rescale after each sweep holds it.

    Without the constraint the sweep shrinks the sphere by several per cent, which the assert on
    the free run excludes.
    """
    _, mesh_wp = sphere_irregular
    vertices, faces = mesh_wp.points, mesh_wp.indices
    volume = od.measures.volume(vertices, faces)
    free = od.smoothing.filter_laplacian(vertices, faces, volume_constraint=False, method="pyvista")
    kept = od.smoothing.filter_laplacian(vertices, faces, method="pyvista")
    assert od.measures.volume(free, faces) < 0.97 * volume
    assert math.isclose(od.measures.volume(kept, faces), volume, rel_tol=1e-5)


@pytest.mark.parametrize(
    ("case", "match"),
    [("unknown", "method must be"), ("implicit", "explicit"), ("operator", "laplacian_operator")],
)
def test_filter_laplacian_rejects_unsupported_methods(
    icosahedron: tuple[tm.Trimesh, wp.Mesh], case: str, match: str
) -> None:
    """Not a parity assert: an unknown method, or one the pyvista sweep cannot run, raises."""
    _, mesh_wp = icosahedron
    vertices, faces = mesh_wp.points, mesh_wp.indices
    kwargs: dict[str, Any] = {
        "unknown": {"method": "vtk"},
        "implicit": {"method": "pyvista", "implicit_time_integration": True},
        "operator": {
            "method": "pyvista",
            "laplacian_operator": od.laplacian.laplacian(vertices, faces),
        },
    }[case]
    with pytest.raises(ValueError, match=match):
        od.smoothing.filter_laplacian(vertices, faces, **kwargs)


@pytest.mark.parametrize(("iterations", "force"), [(1, 0.5), (10, 0.5), (5, 0.3)])
@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("filter_laplacian_integration", "meshlib")
def test_filter_laplacian_matches_meshlib_relax(
    request: pytest.FixtureRequest, mesh_name: str, iterations: int, force: float
) -> None:
    """
    Class A: MeshLib's ``relax`` is the explicit uniform umbrella step, ``force`` its ``lamb``.

    ``relax`` moves each vertex by ``force`` toward the mean of the vertices its outgoing edges
    reach, all at once (a Jacobi step): ``filter_laplacian`` with the volume constraint off and
    the symmetric 1-ring operator, the neighbours a half-edge ring gives a rim vertex. The
    default directed operator, which gives a rim vertex one of its two rim neighbours, is
    asserted to differ on the open fixture, so ``saddle_graded`` pins the rim.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    params_ml = mm.MeshRelaxParams()
    params_ml.iterations = iterations
    params_ml.force = force
    mm.relax(mesh_ml, params_ml)
    relaxed_ml = cast("np.ndarray", mn.toNumpyArray(mesh_ml.points))
    assert np.abs(relaxed_ml - np.asarray(mesh_tm.vertices)).max() > 1e-3  # non-vacuity

    vertices, faces = mesh_wp.points, mesh_wp.indices
    relaxed_wp = od.smoothing.filter_laplacian(
        vertices,
        faces,
        lamb=force,
        iterations=iterations,
        volume_constraint=False,
        laplacian_operator=od.laplacian.laplacian(vertices, faces, symmetric=True),
    )
    assert np.allclose(relaxed_wp.numpy(), relaxed_ml, rtol=1e-5, atol=1e-5)
    if mesh_name in OPEN_MESHES:
        directed_wp = od.smoothing.filter_laplacian(
            vertices, faces, lamb=force, iterations=iterations, volume_constraint=False
        )
        assert not np.allclose(directed_wp.numpy(), relaxed_ml, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("lamb", "mesh_name", "volume_constraint"),
    [
        pytest.param(0.5, "saddle_graded", False, id="0.5-saddle_graded"),
        pytest.param(5.0, "sphere_irregular", False, id="5.0-sphere_irregular"),
        pytest.param(5.0, "saddle_graded", False, id="5.0-saddle_graded"),
        pytest.param(
            50.0,
            "saddle_graded",
            False,
            # BiCGSTAB on the graded saddle's lamb = 50 system is the device's cost: 15.5 s on the
            # CPU device, 0.10 s on CUDA.
            marks=pytest.mark.slow_cpu(15.5),
            id="50.0-saddle_graded",
        ),
        pytest.param(0.0, "sphere_irregular", True, id="volume-0.0-sphere_irregular"),
        pytest.param(0.5, "sphere_irregular", True, id="volume-0.5-sphere_irregular"),
        pytest.param(50.0, "sphere_irregular", True, id="volume-50.0-sphere_irregular"),
    ],
)
@pytest.mark.parity("filter_laplacian_integration", "trimesh")
def test_filter_laplacian_implicit_matches_trimesh(
    request: pytest.FixtureRequest, mesh_name: str, lamb: float, volume_constraint: bool
) -> None:
    """
    Class A: the implicit filter against trimesh, on closed *and* open meshes, at every ``lamb``.

    The uniform operator is built from directed ``mesh.edges`` (trimesh's own convention), so on a
    mesh with a boundary the backward-Euler system is not symmetric. A conjugate-gradient solve of
    it matched trimesh on a closed mesh and returned vertices ~1e4 off on an open one
    (``hemisphere`` at ``lamb = 5``); the open arm is the point. ``lamb = 50`` pushes the
    fixed-point step count past its cap, so it exercises the BiCGSTAB fallback. With
    ``volume_constraint`` each ``lamb`` takes another branch before the anchored rescale it adds
    after every pass: ``0`` is the identity system (two fixed-point steps reproduce the input),
    ``0.5`` the fixed-point iteration and ``50`` the BiCGSTAB fallback.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    smoothed_wp = od.smoothing.filter_laplacian(
        mesh_wp.points,
        mesh_wp.indices,
        lamb=lamb,
        iterations=3,
        implicit_time_integration=True,
        volume_constraint=volume_constraint,
    )
    mesh_ref = mesh_tm.copy()
    tms.filter_laplacian(
        mesh_ref,
        lamb=lamb,
        iterations=3,
        implicit_time_integration=True,
        volume_constraint=volume_constraint,
    )
    # Non-vacuity: the filter must actually move the mesh, unless ``lamb`` is zero.
    assert (np.abs(mesh_ref.vertices - mesh_tm.vertices).max() > 1e-3) == (lamb > 0.0)
    assert np.allclose(smoothed_wp.numpy(), mesh_ref.vertices, rtol=1e-4, atol=1e-4)


def test_filter_laplacian_implicit_on_a_hub_matches_trimesh(device: str) -> None:
    """
    Class A: the implicit filter on a cone whose two hub rows are long, against trimesh.

    A cone of 1 100 sections has an apex and a base centre of valence 1 100, past
    ``kernels/array.CSR_LONG_ROW_ENTRIES``: the norm pass flags the operator and each fixed-point
    step takes ``implicit_laplacian_step_long_rows``, which walks a hub row with a block's lanes.
    """
    mesh_tm = tm.creation.cone(radius=1.0, height=1.0, sections=1100)
    vertices_np = mesh_tm.vertices.astype(np.float32).astype(np.float64)
    mesh_tm = tm.Trimesh(vertices_np, mesh_tm.faces, process=False)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, mesh_tm.faces, device)
    operator = od.laplacian.laplacian(vertices_wp, faces_wp)
    row_lengths_np = np.diff(operator.offsets.numpy())
    assert row_lengths_np.max() >= int(kernel_array.CSR_LONG_ROW_ENTRIES)
    smoothed_wp = od.smoothing.filter_laplacian(
        vertices_wp,
        faces_wp,
        lamb=0.5,
        iterations=3,
        implicit_time_integration=True,
        volume_constraint=False,
        laplacian_operator=operator,
    )
    mesh_ref = mesh_tm.copy()
    tms.filter_laplacian(
        mesh_ref, lamb=0.5, iterations=3, implicit_time_integration=True, volume_constraint=False
    )
    # Non-vacuity: the filter must move the hubs, whose rows the block walks.
    assert np.abs(mesh_ref.vertices - vertices_np).max() > 1e-3
    assert np.allclose(smoothed_wp.numpy(), mesh_ref.vertices, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "filter_name", ["laplacian", "taubin", "humphrey", "neighborhood_average", "sharpen", "mut_dif"]
)
def test_explicit_filters_on_a_hub_match_their_references(device: str, filter_name: str) -> None:
    """
    Class A: each explicit filter whose pass walks a long row as a warp, against its reference.

    A cone of 1 100 sections has hub rows past ``kernels/array.CSR_LONG_ROW_ENTRIES``, which the
    pass kernels hand to the warp (``kernels/smoothing.warp_long_operator_row``): the diffuse kind
    (``filter_laplacian``, ``filter_taubin``), the neighbourhood average and the graph sharpen
    (``vec3_pass_rows``), both Humphrey passes and the MUT/DIF pass. References as in each
    filter's own test: trimesh, and open3d for the average and the sharpen. ``mut_dif`` runs on a
    spherical cap fanned from its pole (``_hub_cap``), since its reciprocal is chaotic where
    ``N . (V - L.V)`` nears zero: on the cone without its base, and on caps of one or two rings,
    the CPU device (the thread walk alone) sat 2e-5 to 3e-4 from trimesh; this cap, 9e-8.
    """
    if filter_name == "mut_dif":
        vertices_np, faces_np = _hub_cap(spokes=1100, rings=3, theta=0.9)
    else:
        cone_tm = tm.creation.cone(radius=1.0, height=1.0, sections=1100)
        vertices_np, faces_np = (
            cone_tm.vertices.astype(np.float32).astype(np.float64),
            cone_tm.faces,
        )
    mesh_tm = tm.Trimesh(vertices_np, faces_np, process=False)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    degrees_np = np.bincount(mesh_tm.edges_unique.ravel(), minlength=len(vertices_np))
    assert degrees_np.max() >= int(kernel_array.CSR_LONG_ROW_ENTRIES)

    mesh_ref = mesh_tm.copy()
    if filter_name == "laplacian":
        smoothed_wp = od.smoothing.filter_laplacian(
            vertices_wp, faces_wp, iterations=5, volume_constraint=False
        )
        tms.filter_laplacian(mesh_ref, iterations=5, volume_constraint=False)
        reference_np = mesh_ref.vertices
    elif filter_name == "taubin":
        smoothed_wp = od.smoothing.filter_taubin(
            vertices_wp, faces_wp, lamb=0.5, nu=0.53, iterations=4
        )
        tms.filter_taubin(mesh_ref, lamb=0.5, nu=0.53, iterations=4)
        reference_np = mesh_ref.vertices
    elif filter_name == "humphrey":
        smoothed_wp = od.smoothing.filter_humphrey(
            vertices_wp, faces_wp, alpha=0.1, beta=0.5, iterations=4
        )
        tms.filter_humphrey(mesh_ref, alpha=0.1, beta=0.5, iterations=4)
        reference_np = mesh_ref.vertices
    elif filter_name == "neighborhood_average":
        smoothed_wp = od.smoothing.filter_neighborhood_average(vertices_wp, faces_wp, iterations=3)
        mesh_o3d = trimesh_to_open3d(mesh_tm).filter_smooth_simple(number_of_iterations=3)
        reference_np = np.asarray(mesh_o3d.vertices)
    elif filter_name == "sharpen":
        smoothed_wp = od.smoothing.filter_sharpen(
            vertices_wp, faces_wp, weight=1e-4, iterations=1, method="graph_laplacian"
        )
        reference_np = np.asarray(trimesh_to_open3d(mesh_tm).filter_sharpen(1, 1e-4).vertices)
    else:
        smoothed_wp = od.smoothing.filter_mut_dif_laplacian(
            vertices_wp, faces_wp, lamb=0.5, iterations=4, volume_constraint=False
        )
        tms.filter_mut_dif_laplacian(mesh_ref, lamb=0.5, iterations=4, volume_constraint=False)
        reference_np = mesh_ref.vertices

    hubs_np = np.flatnonzero(degrees_np >= int(kernel_array.CSR_LONG_ROW_ENTRIES))
    # Non-vacuity: the filter moves the hubs, whose rows the warp walks.
    assert np.abs(reference_np[hubs_np] - vertices_np[hubs_np]).max() > 1e-4
    assert np.allclose(smoothed_wp.numpy(), reference_np, rtol=1e-5, atol=1e-5)


def _hub_cap(spokes: int, rings: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a unit-sphere cap of polar angle ``theta``, ``rings`` rings fanned from its pole."""
    phi = 2.0 * np.pi * np.arange(spokes) / spokes
    points = [np.array([[0.0, 0.0, 1.0]])]
    for ring in range(1, rings + 1):
        angle = theta * ring / rings
        points.append(
            np.stack(
                [
                    np.sin(angle) * np.cos(phi),
                    np.sin(angle) * np.sin(phi),
                    np.full(spokes, np.cos(angle)),
                ],
                axis=1,
            )
        )
    spoke = np.arange(spokes)
    following = (spoke + 1) % spokes
    faces = [np.stack([np.zeros(spokes, dtype=np.int64), 1 + spoke, 1 + following], axis=1)]
    for ring in range(1, rings):
        inner, outer = 1 + (ring - 1) * spokes, 1 + ring * spokes
        faces.append(np.stack([inner + spoke, outer + spoke, outer + following], axis=1))
        faces.append(np.stack([inner + spoke, outer + following, inner + following], axis=1))
    vertices_np = np.concatenate(points).astype(np.float32).astype(np.float64)
    return vertices_np, np.concatenate(faces)


def test_filter_laplacian_implicit_duplicate_built_operator(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    A duplicate-built operator gives the same result as its compact form.

    ``cotmatrix`` sizes its storage for six keys per face plus one per vertex, so ``operator.nnz``
    -- that *capacity*, recorded until a sync -- overshoots ``nnz_sync()`` by ~1.85x. The implicit
    system used to size its ``wp.empty`` triplet buffers by ``nnz``, leaving that gap uninitialized
    for the triplet build to read back as triplets: out-of-range garbage indices are dropped
    silently, but any landing in ``[0, n)`` accumulate a junk value into a real entry. Measured
    ``‖values‖ = 1.1e13`` against a correct 84.3, and every vertex ``NaN`` end to end. Rebuilt
    sliced to ``nnz_sync()`` the same operator is compact, so the two must agree.
    """
    _, mesh_wp = saddle_graded
    # Two independent builds of the same operator. ``nnz_sync()`` repairs the stale ``nnz`` cache
    # *in place*, so measuring the capacity on one build would hand the filter a repaired matrix and
    # the test would pass whatever the implementation does -- the operator under test has to be a
    # build nothing has synced.
    unsynced = od.laplacian.cotmatrix(mesh_wp.points, mesh_wp.indices, dtype=wp.float32)
    reference = od.laplacian.cotmatrix(mesh_wp.points, mesh_wp.indices, dtype=wp.float32)
    capacity = int(reference.nnz)
    nnz = reference.nnz_sync()
    # Guard the guard: without a real capacity gap this test compares a matrix with itself.
    assert capacity > nnz
    compact = wps.bsr_from_triplets(
        int(reference.nrow),
        int(reference.ncol),
        reference.uncompress_rows()[:nnz],
        reference.columns[:nnz],
        reference.values[:nnz],
        prune_numerical_zeros=False,
    )
    assert odt.has_blocks(compact, wp.float32)

    # Random garbage is almost always out of range, and ``bsr_from_triplets`` drops an out-of-range
    # index silently -- which is exactly why the defect stayed invisible. Leaving plausible in-range
    # indices in the memory pool makes the unwritten tail reachable, so the assertions below have
    # something to catch.
    n_vertices = mesh_wp.points.size
    for _ in range(6):
        _junk = (
            wp.full(capacity + n_vertices, 7, dtype=wp.int32, device=mesh_wp.points.device),
            wp.full(capacity + n_vertices, 11, dtype=wp.int32, device=mesh_wp.points.device),
            wp.full(capacity + n_vertices, 1.0e9, dtype=wp.float64, device=mesh_wp.points.device),
        )
        del _junk
    wp.synchronize()

    # One iteration suffices: the system, garbage included, is assembled before the first solve.
    smoothed_wp = od.smoothing.filter_laplacian(
        mesh_wp.points,
        mesh_wp.indices,
        iterations=1,
        implicit_time_integration=True,
        volume_constraint=False,
        laplacian_operator=unsynced,
    )
    compact_wp = od.smoothing.filter_laplacian(
        mesh_wp.points,
        mesh_wp.indices,
        iterations=1,
        implicit_time_integration=True,
        volume_constraint=False,
        laplacian_operator=compact,
    )

    assert np.all(np.isfinite(smoothed_wp.numpy()))
    assert np.allclose(smoothed_wp.numpy(), compact_wp.numpy(), rtol=1e-6, atol=1e-6)


@pytest.mark.usefixtures("deterministic")
@pytest.mark.parametrize("deterministic", [True, False], indirect=True)
@pytest.mark.parametrize(
    ("mesh_name", "closed"),
    [
        ("sphere_irregular", True),
        ("sphere_irregular_hollow", True),
        ("sphere_irregular_cap", False),
        # Every edge in two faces, but no orientation has them cross it opposite ways.
        ("boy_surface", False),
    ],
)
@pytest.mark.parametrize("iterations", [1, 3, 4, 9])
def test_filter_laplacian_volume_is_kept_as_pass_by_pass(
    request: pytest.FixtureRequest, mesh_name: str, closed: bool, iterations: int
) -> None:
    """
    Ordito against ordito: the volume constraint taken once, or pass by pass.

    A handed ``laplacian_operator`` is rescaled after every pass, the form the trimesh comparisons
    hold; the default one once at the end on a closed mesh, and elsewhere as the next pass writes.
    The certificate that tells them apart is checked on its own, since an open mesh taken for a
    closed one would only move by what its boundary bounds.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    constraint = od.smoothing._anchor_volume(  # pyright: ignore[reportPrivateUsage]
        od.smoothing._volume_constraint(  # pyright: ignore[reportPrivateUsage]
            faces_wp, faces_wp.device
        ),
        vertices_wp,
        certify=True,
    )
    assert od.smoothing._is_closed(constraint) == closed  # pyright: ignore[reportPrivateUsage]
    kept_np = od.smoothing.filter_laplacian(vertices_wp, faces_wp, iterations=iterations).numpy()
    each_np = od.smoothing.filter_laplacian(
        vertices_wp,
        faces_wp,
        iterations=iterations,
        laplacian_operator=od.laplacian.laplacian(vertices_wp, faces_wp),
    ).numpy()
    free_np = od.smoothing.filter_laplacian(
        vertices_wp, faces_wp, iterations=iterations, volume_constraint=False
    ).numpy()
    # Non-vacuity: the constraint moves the answer far past the tolerance.
    assert np.abs(each_np - free_np).max() > 1e-4
    assert np.allclose(kept_np, each_np, rtol=1e-6, atol=1e-6)


def _ring_case(name: str, request: pytest.FixtureRequest) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return a mesh's arrays, and whether ``_ring_rows`` lists it rather than refuses it."""
    if name == "long_row":
        return *_hub_cap(spokes=200, rings=2, theta=0.9), False
    mesh_tm, _ = request.getfixturevalue(name.removesuffix("_cut"))
    vertices_np, faces_np = np.asarray(mesh_tm.vertices), np.array(mesh_tm.faces)
    if name.endswith("_cut"):
        # Lone faces, bow ties, rims through a vertex twice, faces listed twice and turned over.
        rng = np.random.default_rng(5)
        faces_np = faces_np[rng.random(len(faces_np)) < 0.6]
        faces_np[10:30] = faces_np[10:30, ::-1]
        faces_np = np.concatenate([faces_np, faces_np[40:50], faces_np[60:70, ::-1]])
    return vertices_np, faces_np, True


@pytest.mark.usefixtures("deterministic")
@pytest.mark.parametrize("deterministic", [True, False], indirect=True)
@pytest.mark.parametrize(
    "case", ["sphere_irregular", "saddle_graded", "boy_surface", "sphere_irregular_cut", "long_row"]
)
def test_filters_read_rings_as_the_given_operator_does(
    device: str, case: str, request: pytest.FixtureRequest
) -> None:
    """
    Ordito against ordito: the rings listed off the corners against the operators handed in.

    The filters over the undirected 1-ring and the unsharp mask assemble no default operator,
    except on a CUDA device in the deterministic mode the rest of this file runs in; so this runs
    the other mode too. The operators are the ones the comparisons with Open3D and MeshLab are made
    with.
    """
    vertices_np, faces_np, listed = _ring_case(case, request)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    for face_weighted in (False, True):
        rows = od.smoothing._ring_rows(  # pyright: ignore[reportPrivateUsage]
            faces_wp, vertices_wp.size, face_weighted=face_weighted
        )
        repeats = od.config.is_deterministic() and wp.get_device(device).is_cuda
        assert (rows is not None) == (listed and not repeats)
    ring = od.laplacian.laplacian(vertices_wp, faces_wp, symmetric=True)
    graph = od.laplacian.graph_laplacian(vertices_wp, faces_wp)
    weighted = od.laplacian.face_weighted_laplacian(vertices_wp, faces_wp)
    scalar_wp = wp.array(vertices_np[:, 0], dtype=wp.float32, device=device)

    def filtered(given: bool) -> dict[str, np.ndarray]:
        smoothing = od.smoothing
        answers = {
            "average": smoothing.filter_neighborhood_average(
                vertices_wp, faces_wp, iterations=3, laplacian_operator=ring if given else None
            ),
            "humphrey": smoothing.filter_humphrey(
                vertices_wp,
                faces_wp,
                iterations=3,
                method="meshlab",
                laplacian_operator=ring if given else None,
            ),
            "scalar": smoothing.filter_scalar_laplacian(
                scalar_wp,
                vertices_wp,
                faces_wp,
                iterations=3,
                laplacian_operator=ring if given else None,
            ),
            "unsharp": smoothing.filter_sharpen(
                vertices_wp, faces_wp, iterations=3, laplacian_operator=weighted if given else None
            ),
            "graph": smoothing.filter_sharpen(
                vertices_wp,
                faces_wp,
                weight=0.05,
                iterations=2,
                laplacian_operator=graph if given else None,
                method="graph_laplacian",
            ),
        }
        return {name: answer.numpy() for name, answer in answers.items()}

    given_np = filtered(True)
    for name, listed_np in filtered(False).items():
        moved = np.abs(given_np[name] - (vertices_np[:, 0] if name == "scalar" else vertices_np))
        assert moved.max() > 1e-3
        assert np.allclose(listed_np, given_np[name], rtol=1e-6, atol=1e-6), name


@pytest.mark.usefixtures("deterministic")
@pytest.mark.parametrize("deterministic", [True, False], indirect=True)
@pytest.mark.parametrize("spokes", [40, 1100])
@pytest.mark.parametrize("region", [None, "mask", "weights"])
def test_filters_average_corners_as_the_given_operator_does(
    device: str, spokes: int, region: str | None
) -> None:
    """
    Ordito against ordito: the default averaging against the same operator handed in as a matrix.

    With no ``laplacian_operator`` the filters average each vertex's corners and assemble nothing,
    except on a CUDA device in the deterministic mode the rest of this file runs in; so this runs
    the other mode too. The matrix is the one trimesh's comparisons above are made with. A cap
    fanned from its pole, whose row is long or not, with a face listed twice (a neighbour counted
    twice more), one that repeats a vertex (a vertex that averages itself, once or twice) and a
    vertex no face names.
    """
    vertices_np, faces_np = _hub_cap(spokes=spokes, rings=3, theta=0.9)
    a, b, c = faces_np[2 * spokes].tolist()
    extra_np = [faces_np[7], [a, a, b], [c, c, c]]
    faces_np = np.concatenate([faces_np, np.array(extra_np)])
    vertices_np = np.concatenate([vertices_np, [[5.0, 6.0, 7.0]]])
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    operator = od.laplacian.laplacian(vertices_wp, faces_wp)
    assert (np.diff(operator.offsets.numpy()).max() >= int(kernel_array.CSR_LONG_ROW_ENTRIES)) == (
        spokes == 1100
    )
    weights_np = np.random.default_rng(3).random(len(vertices_np))
    mask_wp = wp.array(weights_np < 0.6, dtype=wp.bool, device=device) if region == "mask" else None
    weights_wp = (
        wp.array(weights_np, dtype=wp.float32, device=device) if region == "weights" else None
    )

    def smoothed(given: odt.BsrMatrix[wp.float32] | None) -> dict[str, np.ndarray]:
        smoothing = od.smoothing
        answers = {
            "explicit": smoothing.filter_laplacian(
                vertices_wp,
                faces_wp,
                iterations=4,
                volume_constraint=False,
                laplacian_operator=given,
                mask=mask_wp,
                weights=weights_wp,
            ),
            "implicit": smoothing.filter_laplacian(
                vertices_wp,
                faces_wp,
                iterations=2,
                implicit_time_integration=True,
                volume_constraint=False,
                laplacian_operator=given,
                mask=mask_wp,
                weights=weights_wp,
            ),
            "taubin": smoothing.filter_taubin(
                vertices_wp,
                faces_wp,
                iterations=4,
                laplacian_operator=given,
                mask=mask_wp,
                weights=weights_wp,
            ),
            "humphrey": smoothing.filter_humphrey(
                vertices_wp,
                faces_wp,
                iterations=4,
                laplacian_operator=given,
                mask=mask_wp,
                weights=weights_wp,
            ),
        }
        return {name: answer.numpy() for name, answer in answers.items()}

    averaged, multiplied = smoothed(None), smoothed(operator)
    for name, positions_np in averaged.items():
        # Non-vacuity: every filter must move the cap, the pole included.
        assert np.abs(positions_np - vertices_np)[:-1].max() > 1e-4, name
        assert np.allclose(positions_np, multiplied[name], rtol=0.0, atol=1e-7), name
        assert np.allclose(positions_np[-1], vertices_np[-1], rtol=0.0, atol=1e-6), name


# ---------------------------------------------------------------------------
# Region smoothing solves vs MeshLib (positionVertsSmoothly / SharpBd)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "sphere_well_shaped"])
def test_inflate_grows_the_volume_along_the_normals(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Not a library comparison: MeshLib's ``inflate`` is a different operation, measured.

    It is the only reference that has one, and it cannot be compared. With **every** vertex selected
    -- the whole-mesh inflation this function performs -- it collapses the sphere to the origin at
    every pressure probed (1e-4, 1e-3, 1e-2, 0.05, 0.5: max radius 0.0000 each time), because its
    implicit solve takes the unselected vertices as its Dirichlet condition, and selecting all of
    them leaves the system with no anchor. Given a **region** it runs, but solves a different
    problem: on a 223-vertex cap of ``icosphere(3)`` the volume goes 4.153 to 2.843 -- *below* the
    input, since the implicit Laplacian flattens the cap onto its pinned rim before the pressure
    pushes back -- and then rises with pressure (2.843 / 2.847 / 2.865 at 0.001 / 0.01 / 0.05). Only
    the monotonicity is shared, and that is too weak to be a parity claim.

    So the properties carry it, and each excludes something a volume alone would not:

    * **volume monotone in the pressure**, which excludes a flow that smooths without inflating --
      on ``sphere_irregular`` 21.57 at zero, 24.96 at 0.1 mean edge and 41.71 at 0.5;
    * **the pressure's displacement normal-aligned**: ``inflate(p) - inflate(0)`` against the
      normals of ``inflate(0)``, mean cosine 0.987 / 0.964 at those pressures on
      ``sphere_irregular`` (0.998 on the well-shaped sphere; 0.08-0.11 against shuffled normals),
      ruling out growing the volume by shearing. The whole displacement is not: it includes the
      relaxation's tangential motion, which on an irregular mesh dominates a small pressure;
    * **watertight**, which is what a caller depends on;
    * **pressure zero is the identity in volume**, which is the tightest of the four: any change
      there would be the displacement leaking, since ``filter_laplacian``'s volume constraint is on.

    Free of self-intersections only where no vertex is a sharp cone: on ``sphere_well_shaped``
    none at any pressure, on ``sphere_irregular`` 17 faces at 0.1 mean edge and 93 at 0.5, where an
    incident face sits more than 90 degrees from a vertex normal (the limit the docstring states,
    shared with ``levelset.thicken_mesh``).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    mean_edge = float(
        np.linalg.norm(
            mesh_tm.vertices[mesh_tm.edges[:, 0]] - mesh_tm.vertices[mesh_tm.edges[:, 1]], axis=1
        ).mean()
    )
    rest_wp = od.smoothing.inflate(vertices_wp, faces_wp, 0.0)
    rest_normals_np = od.normals.vertex_normals(rest_wp, faces_wp).numpy()

    volumes = []
    for scale in (0.0, 0.1, 0.5):
        inflated_wp = od.smoothing.inflate(vertices_wp, faces_wp, scale * mean_edge)
        inflated_tm = warp_to_trimesh(inflated_wp, faces_wp)
        volumes.append(float(inflated_tm.volume))
        assert inflated_tm.is_watertight
        if mesh_name == "sphere_well_shaped":
            assert not od.validation.is_self_intersecting(wp.Mesh(inflated_wp, faces_wp))
        if scale == 0.0:
            assert np.isclose(volumes[-1], mesh_tm.volume, rtol=1e-3)
            continue
        displacement_np = inflated_wp.numpy() - rest_wp.numpy()
        alignment_np = (displacement_np * rest_normals_np).sum(axis=1) / np.linalg.norm(
            displacement_np, axis=1
        )
        assert alignment_np.mean() > 0.9
    assert volumes[0] < volumes[1] < volumes[2]


def test_inflate_deflates_and_handles_edge_cases(device: str) -> None:
    """
    Not a library comparison: the negative-pressure branch and the degenerate arguments.

    A negative pressure must *shrink* the volume, which is the same code with the sign flipped and
    is worth pinning because a normal-direction bug would show up as growth either way.
    ``pre_smooth`` and ``gradual`` are asserted only to change the answer, not to change it in a
    particular direction -- they are knobs on a flow, and a test claiming more would be inventing a
    specification.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=2)
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(mesh_tm.vertices), np.asarray(mesh_tm.faces).ravel().astype(np.int32), device
    )
    deflated_wp = od.smoothing.inflate(vertices_wp, faces_wp, -0.05)
    assert warp_to_trimesh(deflated_wp, faces_wp).volume < mesh_tm.volume

    plain_np = od.smoothing.inflate(vertices_wp, faces_wp, 0.05, pre_smooth=False).numpy()
    smoothed_np = od.smoothing.inflate(vertices_wp, faces_wp, 0.05, pre_smooth=True).numpy()
    assert not np.allclose(plain_np, smoothed_np)
    assert not np.allclose(
        plain_np, od.smoothing.inflate(vertices_wp, faces_wp, 0.05, gradual=False).numpy()
    )

    assert np.array_equal(
        od.smoothing.inflate(vertices_wp, faces_wp, 0.05, iterations=0).numpy(), vertices_wp.numpy()
    )
    empty_vertices_wp = wp.zeros(0, dtype=wp.vec3, device=device)
    empty_faces_wp = warp_empty(0, wp.int32, device)
    assert od.smoothing.inflate(empty_vertices_wp, empty_faces_wp, 0.1).shape == (0,)
    with pytest.raises(ValueError, match="iterations must be non-negative"):
        od.smoothing.inflate(vertices_wp, faces_wp, 0.1, iterations=-1)


@pytest.mark.parametrize("deterministic", [True, False], indirect=True)
def test_inflate_vertex_faces_change_no_answer(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], deterministic: bool
) -> None:
    """
    Ordito against ordito: ``vertex_faces=`` only spares the incidence build.

    To the bit in the deterministic mode of a CUDA device, where both passes read the same table.
    Elsewhere the call without it gathers each vertex's corners instead, which adds the same terms
    in the corners' order.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    plain_np = od.smoothing.inflate(mesh.vertices, mesh.faces, 0.05).numpy()
    given_np = od.smoothing.inflate(
        mesh.vertices, mesh.faces, 0.05, vertex_faces=mesh.vertex_face_adjacency
    ).numpy()
    assert not np.array_equal(plain_np, mesh.vertices.numpy())
    if deterministic and wp.get_device(mesh.vertices.device).is_cuda:
        assert np.array_equal(given_np, plain_np)
    assert np.allclose(given_np, plain_np, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
@pytest.mark.parity("filter_humphrey", "trimesh")
def test_filter_humphrey(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: HC filtering against trimesh, the oracle of the default ``method="vollmer"``.

    MeshLab's ``apply_coord_hc_laplacian_smoothing`` matches this update at none of 8 x 11 x 11
    ``(iterations, alpha, beta)`` combinations, because it adds the neighbours' mean correction
    where the paper subtracts it; ``method="meshlab"`` reproduces it, in
    ``test_filter_humphrey_matches_pymeshlab``.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)

    smoothed_wp = od.smoothing.filter_humphrey(
        mesh_wp.points, mesh_wp.indices, alpha=0.1, beta=0.5, iterations=8
    )
    mesh_ref = mesh_tm.copy()
    tms.filter_humphrey(mesh_ref, alpha=0.1, beta=0.5, iterations=8)

    assert np.allclose(smoothed_wp.numpy(), mesh_ref.vertices, rtol=1e-5, atol=1e-5)


def test_filter_humphrey_trimesh_is_vollmer(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Ordito against ordito: ``method="trimesh"`` is the default ``"vollmer"``, bit for bit.

    The alias names the library the default reproduces; trimesh is the oracle of both
    (``test_filter_humphrey``).
    """
    _, mesh_wp = saddle_graded
    vollmer_wp = od.smoothing.filter_humphrey(mesh_wp.points, mesh_wp.indices, iterations=4)
    trimesh_wp = od.smoothing.filter_humphrey(
        mesh_wp.points, mesh_wp.indices, iterations=4, method="trimesh"
    )
    assert not np.array_equal(vollmer_wp.numpy(), mesh_wp.points.numpy())  # non-vacuity: it moved
    assert np.array_equal(trimesh_wp.numpy(), vollmer_wp.numpy())


@pytest.mark.parametrize("iterations", [1, 4])
@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("filter_humphrey_meshlab", "pymeshlab")
def test_filter_humphrey_matches_pymeshlab(
    request: pytest.FixtureRequest, mesh_name: str, iterations: int
) -> None:
    """
    Class A: ``method="meshlab"`` against MeshLab's HC Laplacian, one filter call a pass.

    MeshLab's filter takes no parameters: it is one pass at ``alpha=0`` and ``beta=0.5`` over the
    symmetric uniform 1-ring (each neighbour counted once per face on its edge and a rim edge
    twice, so equally on a manifold mesh), with the sign of the neighbours' term reversed from
    Vollmer et al.'s. The default ``method="vollmer"`` at the same parameters is asserted to
    differ, so the sign is what this pins; ``saddle_graded`` pins the rim neighbours, which the
    default's directed operator would get wrong too.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    for _ in range(iterations):
        meshset_pml.apply_coord_hc_laplacian_smoothing()
    smoothed_pml = meshset_pml.current_mesh().vertex_matrix()
    assert smoothed_pml.shape == mesh_tm.vertices.shape
    assert np.abs(smoothed_pml - mesh_tm.vertices).max() > 1e-3  # non-vacuity: it moved

    vertices, faces = mesh_wp.points, mesh_wp.indices
    smoothed_wp = od.smoothing.filter_humphrey(
        vertices, faces, alpha=0.0, beta=0.5, iterations=iterations, method="meshlab"
    )
    vollmer_wp = od.smoothing.filter_humphrey(
        vertices, faces, alpha=0.0, beta=0.5, iterations=iterations
    )
    assert np.allclose(smoothed_wp.numpy(), smoothed_pml, rtol=1e-5, atol=1e-5)
    assert not np.allclose(vollmer_wp.numpy(), smoothed_pml, rtol=1e-5, atol=1e-5)


def test_filter_humphrey_rejects_unknown_method(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """Not a parity assert: an unknown ``method`` raises, naming the options."""
    _, mesh_wp = sphere_irregular
    with pytest.raises(ValueError, match="'vollmer', 'trimesh' or 'meshlab'"):
        od.smoothing.filter_humphrey(
            mesh_wp.points,
            mesh_wp.indices,
            method="paper",  # pyright: ignore[reportArgumentType]
        )


@pytest.mark.parity("filter_spikes", "meshlib")
@pytest.mark.parametrize("threshold_turns", [0.5, 0.75])
def test_filter_spikes_matches_meshlib(
    torus_spikes: tuple[tm.Trimesh, wp.Mesh], threshold_turns: float
) -> None:
    """
    Class A twice: the same vertices are flagged, and the same number are moved.

    ``findSpikeVertices(topology, points, minSumAngle)`` returns the mask this repair acts on, and
    the two agree **element for element** on the spiky torus -- 5 flagged at ``pi`` and 12 at
    ``1.5 * pi``, with the same vertex indices. Then ``removeSpikes`` moves exactly as many
    vertices as this does, at the same thresholds, so the *extent* of the repair matches even though
    the move itself need not: MeshLib's relaxation and a closed-1-ring average are different
    displacements, and the test does not claim otherwise.

    What it does claim, and this is the part no comparison gives, is that **no spike survives**: the
    angle sums are recomputed afterwards and none is still below the threshold. A repair that moved
    the right vertices to the wrong places would pass a count comparison and fail this.

    Two thresholds because the answer must not be a constant: at ``0.5`` of a turn 5 vertices
    qualify and at ``0.75`` twelve do, so a mask that ignored the parameter would fail one of them.
    """
    mesh_tm, mesh_wp = torus_spikes
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    n_vertices = vertices_wp.size
    min_angle_sum = threshold_turns * 2.0 * math.pi

    defects_np = od.curvature.vertex_defects(
        n_vertices, faces_wp, od.triangles.face_angles(vertices_wp, faces_wp)
    ).numpy()
    spikes_np = (2.0 * np.pi - defects_np) < min_angle_sum
    assert 0 < int(spikes_np.sum()) < n_vertices  # non-vacuity: some but not all

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    spikes_ml = meshlib_bitset_to_numpy(
        mm.findSpikeVertices(mesh_ml.topology, mesh_ml.points, min_angle_sum), n_vertices
    )
    assert np.array_equal(spikes_np, spikes_ml)

    repaired_wp, flattened = od.smoothing.filter_spikes(
        vertices_wp, faces_wp, min_angle_sum, return_count=True
    )
    moved_np = np.abs(repaired_wp.numpy() - vertices_wp.numpy()).max(axis=1) > 1e-7
    assert flattened == int(spikes_np.sum())
    assert int(moved_np.sum()) == int(spikes_np.sum())
    assert not np.any(moved_np & ~spikes_np)  # nothing but the spikes moved

    repaired_ml = trimesh_to_meshlib(mesh_tm)
    mm.removeSpikes(repaired_ml, 10, min_angle_sum)
    moved_ml = (
        np.abs(
            np.asarray(meshlib_to_trimesh(repaired_ml).vertices) - np.asarray(mesh_tm.vertices)
        ).max(axis=1)
        > 1e-7
    )
    assert int(moved_ml.sum()) == int(moved_np.sum())

    # And the repair worked: recomputed on the new positions, nothing is a spike any more.
    after_np = od.curvature.vertex_defects(
        n_vertices, faces_wp, od.triangles.face_angles(repaired_wp, faces_wp)
    ).numpy()
    assert not np.any((2.0 * np.pi - after_np) < min_angle_sum)


def test_filter_spikes_return_count_shapes(torus_spikes: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: the two return shapes of the ``return_count`` keyword.

    The default is the bare position buffer, which is what makes this composable with every other
    filter in this module -- it was the one member whose return was not a ``wp.array[wp.vec3]``.
    Both forms must describe the same call, so the positions are compared as well as the shapes --
    at a tolerance rather than exactly, because the 1-ring average is accumulated with atomic adds
    and its float32 summation order varies between launches.
    """
    _mesh_tm, mesh_wp = torus_spikes
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices

    positions_only_wp = od.smoothing.filter_spikes(vertices_wp, faces_wp, math.pi)
    assert isinstance(positions_only_wp, wp.array)

    positions_wp, flattened = od.smoothing.filter_spikes(
        vertices_wp, faces_wp, math.pi, return_count=True
    )
    assert flattened > 0  # non-vacuity: the fixture really has spikes
    assert np.allclose(positions_only_wp.numpy(), positions_wp.numpy(), rtol=1e-5, atol=1e-5)


def test_filter_spikes_spike_rows_match_the_whole_operator(
    torus_spikes: tuple[tm.Trimesh, wp.Mesh], device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: the two ways a pass reads the spikes' 1-rings agree exactly.

    Below ``_FEW_SPIKES_RATIO`` a pass sorts only the spike rows' neighbour keys
    (``_flatten_few_spikes``); above it, one whole-mesh operator serves every pass. Both must give
    the same positions bit for bit, and the meshlib comparison above carries the oracle for the
    flagging. The ratio is forced each way on the spiky torus, with an unreferenced vertex appended:
    it is a spike under any threshold (no incident angle) with an empty 1-ring, which the spike-row
    path never sees a key for and must leave where it is.
    """
    _, mesh_wp = torus_spikes
    vertices_np = np.vstack([mesh_wp.points.numpy(), [[9.0, 9.0, 9.0]]]).astype(np.float32)
    vertices_wp = wp.array(vertices_np, dtype=wp.vec3, device=device)
    faces_wp = mesh_wp.indices
    results = []
    for ratio in (0, 1 << 30):
        monkeypatch.setattr(od.smoothing, "_FEW_SPIKES_RATIO", ratio)
        results.append(
            od.smoothing.filter_spikes(vertices_wp, faces_wp, math.pi, return_count=True)
        )
    (rows_wp, rows_count), (operator_wp, operator_count) = results
    assert rows_count > 1  # non-vacuity: real spikes besides the unreferenced vertex
    assert rows_count == operator_count
    assert np.array_equal(rows_wp.numpy(), operator_wp.numpy())
    assert np.array_equal(rows_wp.numpy()[-1], vertices_np[-1])
    assert not np.array_equal(rows_wp.numpy(), vertices_np)


def test_filter_spikes_spike_rows_take_a_high_valence_apex(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: a spike past the spike rows' first key capacity reads the same 1-ring.

    The spike-row path sizes its first key collection for a valence of 16 and re-collects at the
    exact count when a spike has more. A 40-section cone's apex is its one spike (angle sum 0.47
    against ``pi``), with 80 keys, so only the re-collection sees its whole ring; the whole-mesh
    operator gives the reference positions, and the apex alone moves.
    """
    vertices_wp, faces_wp = od.creation.cone(0.3, 4.0, sections=40, device=device)
    results = []
    for ratio in (0, 1 << 30):
        monkeypatch.setattr(od.smoothing, "_FEW_SPIKES_RATIO", ratio)
        results.append(
            od.smoothing.filter_spikes(vertices_wp, faces_wp, math.pi, return_count=True)
        )
    (rows_wp, rows_count), (operator_wp, operator_count) = results
    assert rows_count == operator_count == 1
    assert np.array_equal(rows_wp.numpy(), operator_wp.numpy())
    moved_np = np.flatnonzero(np.any(rows_wp.numpy() != vertices_wp.numpy(), axis=1))
    assert moved_np.size == 1


def test_filter_spikes_leaves_a_clean_mesh_alone(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], device: str
) -> None:
    """
    Not a library comparison: the do-nothing branch, which is the safety claim.

    A sphere has no spike at any sensible threshold, so the buffers must come back **identical** --
    not merely close. That is what rules out a repair that smooths everything a little, which a
    displacement-magnitude assert on a spiky mesh would not catch.
    """
    _, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    repaired_wp, flattened = od.smoothing.filter_spikes(
        vertices_wp, faces_wp, math.pi, return_count=True
    )
    assert flattened == 0
    assert np.array_equal(repaired_wp.numpy(), vertices_wp.numpy())

    empty_vertices_wp = wp.zeros(0, dtype=wp.vec3, device=device)
    empty_faces_wp = warp_empty(0, wp.int32, device)
    assert od.smoothing.filter_spikes(empty_vertices_wp, empty_faces_wp, math.pi).shape == (0,)
    with pytest.raises(ValueError, match="max_iter must be non-negative"):
        od.smoothing.filter_spikes(vertices_wp, faces_wp, math.pi, max_iter=-1)


@pytest.mark.parity("equalize_triangle_areas", "meshlib")
@pytest.mark.parametrize("no_shrinkage", [False, True])
def test_equalize_triangle_areas_matches_meshlib(device: str, no_shrinkage: bool) -> None:
    """
    Class A against ``equalizeTriAreas``: the same positions, to ``float32``.

    Both minimize the summed squared areas of each vertex's incident triangles by the same 3x3
    solve, so this is an element-wise position comparison and not a statistic. Measured on a noisy
    ``icosphere(3)`` at three passes and ``force=0.5``: **exactly 0.0** maximum difference without
    the shrinkage constraint, and **3.6e-07** with it -- the residual there is the vertex normal,
    which both sides recompute from the current positions every pass.

    ``no_shrinkage`` is parametrized because it is a different linear system (a 2x2 in the tangent
    plane rather than the full 3x3), not a flag on the same one, and the unconstrained branch would
    pass a test that never set it.

    The invariant asserted alongside is that the areas actually became more even: the standard
    deviation of the triangle areas has to fall, which no position comparison implies -- the two
    libraries could agree on a wrong answer.
    """
    mesh_tm, vertices_wp, faces_wp = _noisy_icosphere_3(device)

    relaxed_wp = od.smoothing.equalize_triangle_areas(
        vertices_wp, faces_wp, 3, 0.5, no_shrinkage=no_shrinkage
    )
    mesh_ml = trimesh_to_meshlib(mesh_tm)
    params_ml = mm.MeshEqualizeTriAreasParams()
    params_ml.iterations = 3
    params_ml.force = 0.5
    params_ml.noShrinkage = no_shrinkage
    mm.equalizeTriAreas(mesh_ml, params_ml)
    relaxed_ml = cast("np.ndarray", mn.toNumpyArray(mesh_ml.points))
    # Non-vacuity: the reference moved the mesh, so an identity implementation would fail below.
    assert np.abs(relaxed_ml - np.asarray(mesh_tm.vertices)).max() > 1e-3
    assert np.allclose(relaxed_wp.numpy(), relaxed_ml, rtol=1e-5, atol=1e-5)

    before = od.triangles.face_normals_and_areas(vertices_wp, faces_wp)[1].numpy()
    after = od.triangles.face_normals_and_areas(relaxed_wp, faces_wp)[1].numpy()
    assert after.std() < before.std()


def test_equalize_triangle_areas_respects_its_region_and_bound(device: str) -> None:
    """
    Not a library comparison: the two axes meshlib's parameter struct exposes but its port narrows.

    ``region`` and ``max_displacement`` are asserted against the *input* rather than a reference,
    because what they claim is exactly a statement about the input: nothing outside the region may
    move at all, and nothing anywhere may move further than the bound. Both are parametrized over a
    value that binds and one that does not, so neither passes vacuously -- the loose bound has to
    reproduce the unbounded answer bit for bit, and the tight one has to actually clip.
    """
    _mesh_tm, vertices_wp, faces_wp = _noisy_icosphere_3(device)
    n_vertices = vertices_wp.size
    positions_np = vertices_wp.numpy()

    unbounded_wp = od.smoothing.equalize_triangle_areas(vertices_wp, faces_wp, 3, 0.5)
    reach = np.linalg.norm(unbounded_wp.numpy() - positions_np, axis=1).max()
    assert reach > 1e-3  # non-vacuity: there is a displacement for the bound to bite into

    loose_wp = od.smoothing.equalize_triangle_areas(
        vertices_wp, faces_wp, 3, 0.5, max_displacement=10.0 * reach
    )
    assert np.array_equal(loose_wp.numpy(), unbounded_wp.numpy())
    tight_wp = od.smoothing.equalize_triangle_areas(
        vertices_wp, faces_wp, 3, 0.5, max_displacement=0.2 * reach
    )
    assert np.linalg.norm(tight_wp.numpy() - positions_np, axis=1).max() <= 0.2 * reach + 1e-6

    region_np = positions_np[:, 2] > 0.0
    region_wp = wp.array(region_np, dtype=wp.bool, device=device)
    assert 0 < int(region_np.sum()) < n_vertices  # non-vacuity: a real partition
    partial_wp = od.smoothing.equalize_triangle_areas(vertices_wp, faces_wp, 3, 0.5, mask=region_wp)
    assert np.array_equal(partial_wp.numpy()[~region_np], positions_np[~region_np])
    assert not np.array_equal(partial_wp.numpy()[region_np], positions_np[region_np])

    all_true_wp = wp.full(n_vertices, True, dtype=wp.bool, device=device)
    assert np.array_equal(
        od.smoothing.equalize_triangle_areas(
            vertices_wp, faces_wp, 3, 0.5, mask=all_true_wp
        ).numpy(),
        unbounded_wp.numpy(),
    )
    assert np.array_equal(
        od.smoothing.equalize_triangle_areas(vertices_wp, faces_wp, 0).numpy(), positions_np
    )
    with pytest.raises(ValueError, match="iterations must be non-negative"):
        od.smoothing.equalize_triangle_areas(vertices_wp, faces_wp, -1)
    with pytest.raises(ValueError, match="mask must be a length-"):
        od.smoothing.equalize_triangle_areas(
            vertices_wp, faces_wp, 1, mask=wp.zeros(3, dtype=wp.bool, device=device)
        )


def _noisy_open_icosphere_3(device: str) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Return ``_noisy_icosphere_3`` with its top cap cut off, as vertex and face buffers.

    The cut follows the faces, so the rim is jagged: some of its vertices keep a single incident
    triangle, which is the case the tangent-plane solve sends furthest.
    """
    mesh_tm = _noisy_icosphere(3, 0.02)
    vertices_np = np.asarray(mesh_tm.vertices)
    faces_np = np.asarray(mesh_tm.faces)
    kept_np = faces_np[vertices_np[faces_np].mean(axis=1)[:, 2] < 0.5]
    return numpy_to_warp(vertices_np, kept_np.ravel().astype(np.int32), device)


@pytest.mark.parametrize("no_shrinkage", [False, True])
def test_equalize_triangle_areas_holds_the_boundary(device: str, no_shrinkage: bool) -> None:
    """
    Not a library comparison: the one reference moves boundary vertices, which is the defect.

    A boundary vertex's incident triangles are an open fan whose total area no motion of that vertex
    preserves, so its per-vertex minimum collapses the fan onto the rim (``equalizeTriAreas`` does
    exactly that: on this mesh it shrank the smallest triangle to 3 % of the input's and, in the
    tangent plane, sent a single-triangle rim vertex 3.2 away on a unit sphere). The rim is held
    instead. Three invariants: every boundary vertex is returned bit for bit, the interior moved
    (non-vacuity), and the areas became more even without any triangle shrinking below the input's
    smallest -- the last is what fails when the fans collapse, the first when a rim vertex leaves.
    """
    vertices_wp, faces_wp = _noisy_open_icosphere_3(device)
    vertices_np = vertices_wp.numpy()
    faces_np = faces_wp.numpy().reshape(-1, 3)
    boundary_np = od.boundary.boundary_vertex_indices(vertices_wp, faces_wp).numpy()
    degree_np = np.bincount(faces_np.ravel(), minlength=len(vertices_np))
    # Non-vacuity: an open mesh, with a rim vertex on one triangle (the tangent-plane failure).
    assert boundary_np.size > 0
    assert (degree_np[boundary_np] == 1).any()

    relaxed_np = od.smoothing.equalize_triangle_areas(
        vertices_wp, faces_wp, 10, 0.5, no_shrinkage=no_shrinkage
    ).numpy()

    assert np.array_equal(relaxed_np[boundary_np], vertices_np[boundary_np])
    assert np.abs(relaxed_np - vertices_np).max() > 1e-3
    before = od.triangles.face_normals_and_areas(vertices_wp, faces_wp)[1].numpy()
    relaxed_wp = wp.array(relaxed_np, dtype=wp.vec3, device=device)
    after = od.triangles.face_normals_and_areas(relaxed_wp, faces_wp)[1].numpy()
    assert after.std() < 0.5 * before.std()
    assert after.min() >= before.min()


@pytest.mark.parametrize("case", ["open", "nonmanifold", "wide", "hub"])
def test_rim_vertices_read_off_their_own_faces(
    device: str, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: the kernel's flags against the edges NumPy counts one halfedge on.

    ``equalize_triangle_areas`` on CUDA finds the vertices it holds so. ``nonmanifold`` repeats
    faces, which closes some rim edges and puts three halfedges on others, and adds degenerate
    faces, whose self-edge is one halfedge; ``wide`` has open and closed fans of 13 and 64 faces,
    more than the registers hold; ``hub``'s is one too many, which the kernel must report, and the
    function then pairs the halfedges: its answer is the same to the bit either way.
    """
    rng = np.random.default_rng(11)
    faces_np = np.asarray(tm.creation.icosphere(subdivisions=3).faces)[:-40]
    n_vertices = int(faces_np.max()) + 4
    if case == "nonmanifold":
        repeated_np = np.vstack([faces_np[-60:], faces_np[:30], faces_np[:30]])
        faces_np = np.vstack([faces_np, repeated_np, [[0, 0, 1], [2, 2, 2]]])
    for spokes in {"wide": (13, 64), "hub": (65,)}.get(case, ()):
        for n_faces in (spokes, spokes - 1):
            rim_np = n_vertices + np.arange(spokes)
            hub_np = np.full(spokes, n_vertices + spokes)
            fan_np = np.stack([hub_np, rim_np, np.roll(rim_np, -1)], axis=1)
            faces_np = np.vstack([faces_np, fan_np[:n_faces]])
            n_vertices += spokes + 1
    faces_np = rng.permutation(n_vertices)[faces_np][rng.permutation(len(faces_np))]
    edges_np = np.sort(faces_np[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    unique_np, counts_np = np.unique(edges_np, axis=0, return_counts=True)
    rim_mask_np = np.zeros(n_vertices, dtype=bool)
    rim_mask_np[unique_np[counts_np == 1]] = True
    assert 0 < rim_mask_np.sum() < n_vertices  # non-vacuity: both answers occur

    faces_wp = wp.array(faces_np.astype(np.int32).ravel(), dtype=wp.int32, device=device)
    rows_wp, offsets_wp = od.adjacency.vertex_face_adjacency(faces_wp, n_vertices=n_vertices)
    mask_wp = wp.zeros(n_vertices, dtype=wp.bool, device=device)
    long_wp = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        kernel_corner_rings.write_rim_vertices_of_rows,
        dim=n_vertices,
        inputs=[faces_wp, rows_wp, offsets_wp, True],
        outputs=[mask_wp, long_wp],
        device=device,
    )
    assert bool(long_wp.numpy()[0]) == (case == "hub")
    if case != "hub":
        assert np.array_equal(mask_wp.numpy(), rim_mask_np)

    vertices_wp = wp.array(rng.normal(size=(n_vertices, 3)), dtype=wp.vec3, device=device)
    paired_np = od.smoothing.equalize_triangle_areas(vertices_wp, faces_wp, 3).numpy()
    monkeypatch.setattr(od.smoothing, "_RIM_OFF_FACES_FROM_HALFEDGES", 0)
    read_np = od.smoothing.equalize_triangle_areas(vertices_wp, faces_wp, 3).numpy()
    assert np.array_equal(read_np, paired_np, equal_nan=True)
    assert np.array_equal(read_np[rim_mask_np], vertices_wp.numpy()[rim_mask_np])


def test_equalize_triangle_areas_cpu_matches_cuda_on_an_open_mesh() -> None:
    """
    Ordito against ordito: both devices relax an open mesh to the same positions, to ``float32``.

    The tangent-plane solve of a rim vertex with one triangle is ill-conditioned, so the vertex
    normal's float-atomic last bits once put the two devices 2.3 apart here; with the rim held
    every remaining solve is a closed fan and the devices agree to rounding. The oracle for the
    positions themselves is ``test_equalize_triangle_areas_matches_meshlib`` (closed mesh).
    """
    if not wp.is_cuda_available():
        pytest.skip("needs both devices to compare them")
    relaxed = {}
    for no_shrinkage in (False, True):
        for device in ("cpu", "cuda:0"):
            vertices_wp, faces_wp = _noisy_open_icosphere_3(device)
            relaxed[no_shrinkage, device] = od.smoothing.equalize_triangle_areas(
                vertices_wp, faces_wp, 10, 0.5, no_shrinkage=no_shrinkage
            ).numpy()
        assert np.allclose(
            relaxed[no_shrinkage, "cpu"], relaxed[no_shrinkage, "cuda:0"], rtol=1e-5, atol=1e-5
        )


@pytest.mark.parity("relax_keep_volume", "meshlib")
def test_relax_keep_volume_matches_meshlib(device: str) -> None:
    """
    Class A against ``relaxKeepVolume``, plus the property the name claims.

    Element-wise positions agree to **1.9e-09** on a noisy ``icosphere(3)`` at three passes -- the
    two-pass formulation (build the displacement field, then subtract its ring average) is the same
    arithmetic on both sides.

    The invariant is the point of the function and no comparison implies it: a plain
    [`filter_laplacian`][ordito.smoothing.filter_laplacian] over the same mesh must lose
    noticeably more volume than this does. Asserted as a ratio rather than an absolute so it does
    not depend on the noise amplitude.
    """
    mesh_tm, vertices_wp, faces_wp = _noisy_icosphere_3(device)

    relaxed_wp = od.smoothing.relax_keep_volume(vertices_wp, faces_wp, 3, 0.5)
    mesh_ml = trimesh_to_meshlib(mesh_tm)
    params_ml = mm.MeshRelaxParams()
    params_ml.iterations = 3
    params_ml.force = 0.5
    mm.relaxKeepVolume(mesh_ml, params_ml)
    relaxed_ml = cast("np.ndarray", mn.toNumpyArray(mesh_ml.points))
    assert np.abs(relaxed_ml - np.asarray(mesh_tm.vertices)).max() > 1e-3  # non-vacuity
    assert np.allclose(relaxed_wp.numpy(), relaxed_ml, rtol=1e-5, atol=1e-5)

    start = abs(warp_to_trimesh(vertices_wp, faces_wp).volume)
    kept = abs(warp_to_trimesh(relaxed_wp, faces_wp).volume)
    plain_wp = od.smoothing.filter_laplacian(
        vertices_wp, faces_wp, lamb=0.5, iterations=3, volume_constraint=False
    )
    shrunk = abs(warp_to_trimesh(plain_wp, faces_wp).volume)
    assert abs(kept - start) < abs(shrunk - start)


def test_relax_keep_volume_edges_change_no_answer(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """Ordito against ordito: ``unique_edges=`` only spares the edge sort."""
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    plain_np = od.smoothing.relax_keep_volume(mesh.vertices, mesh.faces, iterations=3).numpy()
    given_np = od.smoothing.relax_keep_volume(
        mesh.vertices, mesh.faces, iterations=3, unique_edges=mesh.edges_unique
    ).numpy()
    assert not np.array_equal(plain_np, mesh.vertices.numpy())
    assert np.array_equal(given_np, plain_np)


@pytest.mark.parity("relax_approx", "meshlib")
@pytest.mark.parametrize("fit", ["planar", "quadric"])
def test_relax_approx_matches_meshlib(device: str, fit: Literal["planar", "quadric"]) -> None:
    """
    Class C against ``relaxApprox``: the surfaces agree, the neighbourhoods are not the same set.

    The two differ by construction in *which* vertices each fit sees -- ordito uses
    [`geodesic_ball`][ordito.neighbors.geodesic_ball]'s breadth-first ball and meshlib dilates a
    bitset by an edge-length budget, which are the same idea and not the same set -- so an
    element-wise comparison is not available and the displacement fields are compared instead.

    Measured on a noisy ``icosphere(3)`` at ``dilate_radius=0.3``, one pass, ``force=0.5``:
    max position difference **0.0094** planar and **0.0198** quadric, against reference
    displacements of **0.0345** and **0.0194** -- so the two answers are within a quarter of the
    move for planar and within one move for quadric. The bug class this excludes is a fit taken over
    the wrong neighbourhood or in the wrong frame, which would put the vertex somewhere unrelated:
    mutation probe, replacing the fit with the input positions (no move at all) scores **0.0345**
    and **0.0194** against the same reference, so the bound below separates the real answer from
    doing nothing by **3.7x** planar and **1.0x** quadric. Only the planar row therefore carries a
    ratio bound; the quadric row is pinned by the *shared* claim instead, that both flatten the
    noise by a similar amount. The fits themselves are pinned element-wise, both of them, by
    [`test_relax_approx_matches_meshlib_where_the_balls_coincide`][tests.test_smoothing.test_relax_approx_matches_meshlib_where_the_balls_coincide],
    on a lattice where the two neighbourhoods are the same set; this test is what covers the sets
    differing. ``method="meshlib"`` takes the reference's neighbourhood and is Class A
    ([`test_relax_approx_meshlib_matches_meshlib`][tests.test_smoothing.test_relax_approx_meshlib_matches_meshlib]).

    ``fit`` is parametrized because the two are different fits, not a tuning: the quadric keeps
    curvature the plane removes, and on a sphere that difference is the whole answer.
    """
    mesh_tm, vertices_wp, faces_wp = _noisy_icosphere_3(device)
    positions_np = vertices_wp.numpy()

    relaxed_wp = od.smoothing.relax_approx(vertices_wp, faces_wp, 0.3, 1, 0.5, fit)
    mesh_ml = trimesh_to_meshlib(mesh_tm)
    params_ml = mm.MeshApproxRelaxParams()
    params_ml.iterations = 1
    params_ml.force = 0.5
    params_ml.surfaceDilateRadius = 0.3
    params_ml.type = mm.RelaxApproxType.Planar if fit == "planar" else mm.RelaxApproxType.Quadric
    mm.relaxApprox(mesh_ml, params_ml)
    relaxed_ml = cast("np.ndarray", mn.toNumpyArray(mesh_ml.points))

    reference_move = np.abs(relaxed_ml - np.asarray(mesh_tm.vertices)).max()
    assert reference_move > 1e-3  # non-vacuity: the default radius is a documented no-op
    disagreement = np.abs(relaxed_wp.numpy() - relaxed_ml).max()
    if fit == "planar":
        assert disagreement < reference_move / 3.0

    # Both take the noise out: the deviation from the underlying unit sphere must fall, by amounts
    # within 25% of each other. This is what the quadric row is pinned by.
    def roughness(points_np: np.ndarray) -> float:
        return float(np.std(np.linalg.norm(points_np, axis=1)))

    before = roughness(positions_np)
    assert roughness(relaxed_wp.numpy()) < before
    assert roughness(relaxed_ml) < before
    smoothed_od = before - roughness(relaxed_wp.numpy())
    smoothed_ml = before - roughness(relaxed_ml)
    assert abs(smoothed_od - smoothed_ml) < 0.25 * max(smoothed_od, smoothed_ml)


def _hex_lattice(n: int = 24, spacing: float = 0.1) -> tm.Trimesh:
    """Return an equilateral triangle lattice on the paraboloid ``z = r^2 / 2``, with 1 % noise."""
    j_np, i_np = np.divmod(np.arange(n * n), n)
    xy_np = np.stack((i_np + 0.5 * j_np, j_np * math.sqrt(3.0) / 2.0), axis=1) * spacing
    corner_np = (j_np * n + i_np).reshape(n, n)[:-1, :-1].ravel()
    faces_np = np.concatenate(
        (
            np.stack((corner_np, corner_np + 1, corner_np + n), axis=1),
            np.stack((corner_np + 1, corner_np + n + 1, corner_np + n), axis=1),
        )
    )
    z_np = 0.5 * ((xy_np - xy_np.mean(axis=0)) ** 2).sum(axis=1)
    z_np += np.random.default_rng(0).normal(0.0, 0.01, z_np.shape[0])
    return tm.Trimesh(np.column_stack((xy_np, z_np)), faces_np, process=False)


@pytest.mark.parity("relax_approx", "meshlib")
@pytest.mark.parametrize(("fit", "iterations"), [("planar", 1), ("quadric", 3)])
def test_relax_approx_matches_meshlib_where_the_balls_coincide(
    device: str, fit: Literal["planar", "quadric"], iterations: int
) -> None:
    """
    Class A: the fits themselves, on a lattice where both neighbourhoods are provably the 1-ring.

    The Class C test above cannot pin the fit, because the two sides fit different point sets:
    ``relaxApprox`` dilates by **path length** along edges (``dilateRegion``) and ordito takes the
    edge-connected part of a **Euclidean** ball. On an equilateral lattice of spacing ``h`` and a
    radius ``h < r < sqrt(3) h`` both are the 1-ring vertices within ``r`` -- no two-edge path fits
    in ``r``, and no second-ring vertex sits within it -- which the premise assert below checks
    directly. So any disagreement here is the fit: the plane, the quadric's frame and coefficients,
    the six-point floor, or the ``force`` step.

    Measured, both devices: **2.4e-07** planar at one pass, **1.2e-07** quadric at three, against
    reference moves of 1.8e-02 and 3.9e-03. The quadric runs three passes because its one-pass move
    (1.3e-03) is close to the tolerance. The planar fit stops at one pass on purpose: MeshLib
    re-derives every ball from the *moved* positions each pass, where ordito builds them once from
    the input (a documented choice), and on this curved lattice that alone puts the third planar
    pass **2.6e-03** apart.
    """
    mesh_tm = _hex_lattice()
    vertices_np = np.asarray(mesh_tm.vertices)
    mesh_wp = trimesh_to_warp(mesh_tm, device)
    radius = 0.12

    # The premise: every pair within the radius is an edge, so both balls are the 1-ring's in-radius
    # part. Nothing would flag a fixture change that broke it otherwise.
    close_np = cKDTree(vertices_np).query_pairs(radius, output_type="ndarray")
    edges_np = np.asarray(mesh_tm.edges_unique)
    edge_keys = set(map(tuple, np.sort(edges_np, axis=1).tolist()))
    assert set(map(tuple, np.sort(close_np, axis=1).tolist())) <= edge_keys

    relaxed_wp = od.smoothing.relax_approx(
        mesh_wp.points, mesh_wp.indices, radius, iterations, 0.5, fit
    )
    mesh_ml = trimesh_to_meshlib(mesh_tm)
    params_ml = mm.MeshApproxRelaxParams()
    params_ml.iterations = iterations
    params_ml.force = 0.5
    params_ml.surfaceDilateRadius = radius
    params_ml.type = mm.RelaxApproxType.Planar if fit == "planar" else mm.RelaxApproxType.Quadric
    mm.relaxApprox(mesh_ml, params_ml)
    relaxed_ml = cast("np.ndarray", mn.toNumpyArray(mesh_ml.points))

    assert np.abs(relaxed_ml - vertices_np).max() > 3e-3  # non-vacuity: the reference moved
    assert np.allclose(relaxed_wp.numpy(), relaxed_ml, rtol=1e-5, atol=1e-5)


def test_relax_approx_quadric_is_scale_equivariant(device: str) -> None:
    """
    Ordito against ordito: the same relaxation, in units of the mesh, at unit scale and at 1e-4.

    The oracle sits on the unit-scale side, which ``test_relax_approx_matches_meshlib`` pins against
    ``relaxApprox``; this only asks that shrinking the mesh does not change the relative move. It
    did, silently and only for the quadric fit: that fit's design row spans ``[u^2, u v, v^2, u, v,
    1]``, so at mesh scale ``h`` the normal matrix's diagonal spans ``h^8`` down to ``1`` and the
    absolute singularity threshold of ``kernels.linalg``'s dense solve reported well-conditioned
    neighbourhoods as singular -- the vertex then falls back to the *planar* answer, which is a
    plausible-looking position and not an error. Measured before the fix, on this fixture and at
    this radius: the quadric and planar answers were bit-identical at 16 of 642 vertices at ``3e-4``
    and at 511 of 642 at ``1e-4``, against 0 of 642 at unit scale; the test runs at the scale where
    the planar fallback took most of the mesh.

    The planar arm is the control: it solves no normal equations, so it was scale-equivariant all
    along and stays so here.
    """
    scale = 1e-4
    mesh_tm = _noisy_icosphere(3, 0.02)
    unit_wp = trimesh_to_warp(mesh_tm, device)
    small_tm = mesh_tm.copy()
    small_tm.vertices = small_tm.vertices * scale
    small_wp = trimesh_to_warp(small_tm, device)

    moves = {}
    for fit in ("planar", "quadric"):
        unit_np = od.smoothing.relax_approx(
            unit_wp.points, unit_wp.indices, 0.3, 1, 0.5, fit
        ).numpy()
        small_np = od.smoothing.relax_approx(
            small_wp.points, small_wp.indices, 0.3 * scale, 1, 0.5, fit
        ).numpy()
        moves[fit] = unit_np - np.asarray(mesh_tm.vertices)
        assert np.allclose(small_np / scale, unit_np, rtol=1e-3, atol=1e-3)

    # Non-vacuity: the two fits must disagree at unit scale, or "the quadric answer" and "the
    # planar fallback this used to produce" would be the same thing and the assert above could not
    # tell them apart.
    assert np.abs(moves["quadric"] - moves["planar"]).max() > 1e-3


@pytest.mark.parametrize("scale", [1.0, 2.0**-20, 2.0**20])
@pytest.mark.parametrize("quadric", [False, True])
def test_relax_approx_step_is_the_least_squares_surface(
    device: str, quadric: bool, scale: float
) -> None:
    """
    Not a library comparison: NumPy's plane and quadric over each row, by ``eigh`` and ``lstsq``.

    Every way through the fit: rows of random length (so the last step of a walk four entries at a
    time is short by 0 to 3), rows on three lines of which two are ``2**-12`` apart (a system close
    to singular, formed and solved again), and rows on two lines (singular: the plane's answer). The
    lines are straight in space, so in any projection, and dyadic, so exactly that in ``float32``.
    Each of these mutations fails it at every scale: reading a short last step whole, taking the
    close system's first solution, and answering the singular one with a solution.
    """
    rng = np.random.default_rng(5)
    points_np, rows_np, offsets_np, expected_np = [], [], [0], []
    for case in ("plain",) * 8 + ("close",) * 4 + ("singular",) * 4:
        size = int(rng.integers(20, 40))
        uv = rng.uniform(-1.0, 1.0, size=(size, 2))
        height = 0.2 * uv[:, 0] ** 2 - 0.1 * uv.prod(axis=1) + 0.02 * rng.normal(size=size)
        turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        if case != "plain":
            line = np.arange(size) % (3 if case == "close" else 2)
            uv = np.column_stack(
                [np.rint(64.0 * uv[:, 0]) / 64.0, np.array([-0.5, 0.625, 0.625 + 2.0**-12])[line]]
            )
            height = np.where(line == 0, 0.25, -0.25) * uv[:, 0]
            turn = np.eye(3)
        patch = (np.column_stack([uv, height]) @ turn * scale).astype(np.float32).astype(np.float64)
        centroid = patch.mean(axis=0)
        axes = np.linalg.eigh((patch - centroid).T @ (patch - centroid))[1]
        radius = np.linalg.norm(patch - centroid, axis=1).max()
        w, v, u = ((patch - centroid) @ axes / radius).T
        foot_w, foot_v, foot_u = (patch[0] - centroid) @ axes / radius
        raised = 0.0
        if quadric and case != "singular":
            design = np.column_stack([u * u, u * v, v * v, u, v, np.ones(size)])
            fit = np.linalg.lstsq(design, w, rcond=None)[0]
            foot = [foot_u**2, foot_u * foot_v, foot_v**2, foot_u, foot_v, 1.0]
            raised = float(fit @ np.array(foot))
        expected_np.append((patch[0] + axes[:, 0] * radius * (raised - foot_w)) / scale)
        rows_np.append(np.arange(offsets_np[-1], offsets_np[-1] + size))
        offsets_np.append(offsets_np[-1] + size)
        points_np.append(patch)
    order_np = np.concatenate(rows_np)
    first_np = np.array(offsets_np[:-1])
    n = len(points_np)
    positions_np = np.vstack(points_np)
    # The kernel reads vertex ``t`` for row ``t``, so each patch's first point is copied in front.
    positions_wp = wp.array(
        np.vstack([positions_np[first_np], positions_np]), dtype=wp.vec3, device=device
    )
    moved_wp = wp.empty(n, dtype=wp.vec3, device=device)
    wp.launch(
        kernel_smoothing.relax_approx_step,
        dim=n,
        inputs=[
            positions_wp,
            wp.array(order_np + n, dtype=wp.int32, device=device),
            wp.array(offsets_np, dtype=wp.int32, device=device),
            0,
            0,
            wp.empty(0, dtype=wp.bool, device=device),
            positions_wp,
            1.0,
            quadric,
            math.inf,
        ],
        outputs=[moved_wp],
        device=device,
    )
    assert np.abs(np.array(expected_np) - positions_np[first_np] / scale).max() > 1e-2
    assert np.allclose(moved_wp.numpy() / scale, np.array(expected_np), rtol=0.0, atol=2e-6)


def test_relax_approx_needs_a_radius_that_reaches(device: str) -> None:
    """
    Not a library comparison: the documented silent no-op, and the argument guards.

    A ball smaller than one edge holds the vertex alone, the fit is skipped, and the call returns
    the input **exactly** -- which is worth pinning because it is the failure a caller meets first
    and it raises nothing. meshlib's own ``surfaceDilateRadius`` default of ``0.0`` lands there
    (measured: zero displacement on a noisy ``icosphere(3)``), which is why this port makes the
    radius a required argument with no default rather than copying that one.
    """
    _mesh_tm, vertices_wp, faces_wp = _noisy_icosphere_3(device)
    tiny_wp = od.smoothing.relax_approx(vertices_wp, faces_wp, 1e-6, 1, 0.5)
    assert np.array_equal(tiny_wp.numpy(), vertices_wp.numpy())
    assert np.array_equal(
        od.smoothing.relax_approx(vertices_wp, faces_wp, 0.3, 0).numpy(), vertices_wp.numpy()
    )
    with pytest.raises(ValueError, match="dilate_radius must be positive"):
        od.smoothing.relax_approx(vertices_wp, faces_wp, 0.0)
    with pytest.raises(ValueError, match="fit must be"):
        od.smoothing.relax_approx(
            vertices_wp,
            faces_wp,
            0.3,
            fit="cubic",  # pyright: ignore[reportArgumentType]  # the off-menu value under test
        )
    with pytest.raises(ValueError, match="max_displacement must be non-negative"):
        od.smoothing.relax_approx(vertices_wp, faces_wp, 0.3, max_displacement=-1.0)
    with pytest.raises(ValueError, match="method must be 'geodesic_ball' or 'meshlib'"):
        od.smoothing.relax_approx(
            vertices_wp,
            faces_wp,
            0.3,
            method="dilate",  # pyright: ignore[reportArgumentType]  # the off-menu value under test
        )


@pytest.mark.parametrize("iterations", [1, 3])
@pytest.mark.parametrize("radius_scale", [3.0, 100.0], ids=["ball", "clipped"])
def test_relax_approx_fits_streamed_balls_as_packed_ones(
    device: str, monkeypatch: pytest.MonkeyPatch, iterations: int, radius_scale: float
) -> None:
    """
    Ordito against ordito: fitting each chunk of balls as the walk leaves them is the packed fit.

    A large mesh never packs its geodesic balls: every pass walks them again and fits each chunk
    of the walk's queue rows in place. No fixture is that large, so the chunk is forced down to an
    uneven split and the packed path off, and the result must equal the default call bit for bit --
    one chunk, packed once for several passes -- whose fit carries the meshlib oracle above. A
    second pass is the case where the walk's scratch pools come back dirty from the first; the
    clipped radius checks the overflow warning is raised once, not once per pass.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=4)
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(mesh_tm.vertices, dtype=np.float32)
        + np.random.default_rng(3).normal(0.0, 0.01, mesh_tm.vertices.shape).astype(np.float32),
        np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1),
        device,
    )
    radius = radius_scale * float(od.edges.mean_edge_length(vertices_wp, faces_wp))
    region_wp = wp.array(
        np.arange(vertices_wp.size) % 5 != 0, dtype=wp.bool, device=vertices_wp.device
    )
    calls: list[Callable[[], wp.array[wp.vec3]]] = [
        lambda: od.smoothing.relax_approx(vertices_wp, faces_wp, radius, iterations),
        lambda: od.smoothing.relax_approx(
            vertices_wp,
            faces_wp,
            radius,
            iterations,
            fit="quadric",
            mask=region_wp,
            max_displacement=0.5 * radius,
        ),
    ]
    with warnings.catch_warnings(record=True) as whole_warnings:
        warnings.simplefilter("always")
        whole_wp = [call().numpy() for call in calls]
    monkeypatch.setattr(od.neighbors, "_GEODESIC_BALL_CHUNK", 700)
    monkeypatch.setattr(od.smoothing, "_PACKED_BALL_MAX_VERTICES", 0)
    assert vertices_wp.size > 3 * 700
    with warnings.catch_warnings(record=True) as chunked_warnings:
        warnings.simplefilter("always")
        chunked_wp = [call().numpy() for call in calls]
    assert not np.array_equal(whole_wp[0], vertices_wp.numpy())
    for whole, chunked in zip(whole_wp, chunked_wp, strict=True):
        assert np.array_equal(whole, chunked)
    assert [str(w.message) for w in whole_warnings] == [str(w.message) for w in chunked_warnings]
    assert len(whole_warnings) == (len(calls) if radius_scale > 10.0 else 0)


@pytest.mark.parity("relax_approx_meshlib", "meshlib")
@pytest.mark.parametrize(
    ("mesh_name", "fit", "iterations"),
    [
        *[
            (mesh_name, fit, iterations)
            for mesh_name, fit in [
                ("noisy_icosphere", "planar"),
                ("noisy_icosphere", "quadric"),
                ("sphere_irregular", "planar"),
                ("sphere_irregular", "quadric"),
                ("saddle_graded", "planar"),
                ("torus_irregular_holes", "quadric"),
            ]
            for iterations in [1, 5]
        ],
        # Four planar passes, not five: see the docstring's last paragraph.
        ("torus_irregular_holes", "planar", 4),
    ],
)
def test_relax_approx_meshlib_matches_meshlib(
    request: pytest.FixtureRequest,
    device: str,
    mesh_name: str,
    fit: Literal["planar", "quadric"],
    iterations: int,
) -> None:
    """
    Class A against ``relaxApprox``: ``method="meshlib"`` is its neighbourhood and its fit.

    The neighbourhood is ``dilateRegion``'s: every vertex whose shortest edge path is within the
    radius, rebuilt from each pass's starting positions; the fit is formed in ``float64``, as
    ``PointAccumulator`` forms it. Measured worst difference, identical on CPU and CUDA: noisy
    ``icosphere(3)`` at ``r = 0.3`` 1.2e-07 / 1.8e-07 planar at 1 / 5 passes and exactly 0 quadric;
    ``sphere_irregular`` at three mean edges 2.4e-07 / 4.8e-07 planar, 0 quadric;
    ``saddle_graded`` (its rim) 1.2e-07 / 2.4e-07 planar, against reference moves of 3.5e-03 to
    6.0e-01. The saddle's quadric is left out: it moves the saddle by 3.6e-05 at one pass, too
    little to tell a fit from none at this tolerance.

    Mutation probes, both devices: the default ``"geodesic_ball"`` neighbourhood scores 7.5e-04 to
    3.4e-01 on every row, and balls built once from the input instead of each pass score 5.2e-04 to
    4.4e-01 on every five-pass row (one pass cannot tell them apart). A frame formed in ``float32``
    was 7.0e-06 off on CUDA on the noisy sphere at three planar passes, inside the tolerance, which
    is why ``kernels/smoothing.relax_approx_step`` sums it in carried pairs. Five planar passes over
    ``torus_irregular_holes`` reach 2.0e-03, though every pass started from the reference's
    positions agrees to 2.4e-07 and four passes agree to 4.8e-07 (its quadric fit is exact at five):
    after the fourth pass two of its vertices lie ``r + 1.3e-07`` apart along the shortest edge path
    (``float64``), inside one ``float32`` ulp of the radius, so whether each joins the other's ball
    is decided by the order the path's lengths are summed in. That is a tie at the radius, not an
    amplification: one-ulp perturbations of random vertices move MeshLib's own five passes by at
    most 7.2e-07.
    """
    if mesh_name == "noisy_icosphere":
        mesh_tm, vertices_wp, faces_wp = _noisy_icosphere_3(device)
        radius = 0.3
    else:
        mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
        vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
        radius = 3.0 * float(np.mean(mesh_tm.edges_unique_length))

    relaxed_wp = od.smoothing.relax_approx(
        vertices_wp, faces_wp, radius, iterations, 0.5, fit, method="meshlib"
    )
    mesh_ml = trimesh_to_meshlib(mesh_tm)
    params_ml = mm.MeshApproxRelaxParams()
    params_ml.iterations = iterations
    params_ml.force = 0.5
    params_ml.surfaceDilateRadius = radius
    params_ml.type = mm.RelaxApproxType.Planar if fit == "planar" else mm.RelaxApproxType.Quadric
    mm.relaxApprox(mesh_ml, params_ml)
    relaxed_ml = cast("np.ndarray", mn.toNumpyArray(mesh_ml.points))

    assert np.abs(relaxed_ml - np.asarray(mesh_tm.vertices)).max() > 1e-3  # non-vacuity
    assert np.allclose(relaxed_wp.numpy(), relaxed_ml, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("radius_scale", [3.0, 100.0], ids=["ball", "clipped"])
def test_relax_approx_meshlib_streams_its_balls(
    device: str, monkeypatch: pytest.MonkeyPatch, radius_scale: float
) -> None:
    """
    Ordito against ordito: ``method="meshlib"`` walked in uneven chunks equals one chunk.

    No fixture is large enough to take several chunks, so the chunk is forced down; the answer must
    not move by a bit, the walk's table must come back clean between chunks and passes (a stale
    entry would join the next ball), and a radius past the row's capacity warns once per call. The
    one-chunk answer carries the ``relaxApprox`` oracle above.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=4)
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(mesh_tm.vertices, dtype=np.float32)
        + np.random.default_rng(3).normal(0.0, 0.01, mesh_tm.vertices.shape).astype(np.float32),
        np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1),
        device,
    )
    radius = radius_scale * float(od.edges.mean_edge_length(vertices_wp, faces_wp))
    region_wp = wp.array(
        np.arange(vertices_wp.size) % 5 != 0, dtype=wp.bool, device=vertices_wp.device
    )

    def call() -> np.ndarray:
        return od.smoothing.relax_approx(
            vertices_wp,
            faces_wp,
            radius,
            3,
            fit="quadric",
            mask=region_wp,
            max_displacement=0.5 * radius,
            method="meshlib",
        ).numpy()

    with warnings.catch_warnings(record=True) as whole_warnings:
        warnings.simplefilter("always")
        whole_np = call()
    monkeypatch.setattr(od.neighbors, "_EDGE_PATH_BALL_CHUNK", 700)
    assert vertices_wp.size > 3 * 700
    with warnings.catch_warnings(record=True) as chunked_warnings:
        warnings.simplefilter("always")
        chunked_np = call()
    assert not np.array_equal(whole_np, vertices_wp.numpy())
    assert np.array_equal(whole_np, chunked_np)
    assert [str(w.message) for w in whole_warnings] == [str(w.message) for w in chunked_warnings]
    assert len(whole_warnings) == (1 if radius_scale > 10.0 else 0)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
@pytest.mark.parity("filter_taubin", "trimesh")
def test_filter_taubin(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: lambda-mu filtering against ``trimesh.smoothing``, at matching iteration counts.

    trimesh counts half-steps where MeshLab counts lambda-mu pairs, so the
    iteration argument is passed in trimesh's convention here and the pymeshlab comparison
    doubles it separately.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)

    smoothed_wp = od.smoothing.filter_taubin(
        mesh_wp.points, mesh_wp.indices, lamb=0.5, nu=0.53, iterations=9
    )
    mesh_ref = mesh_tm.copy()
    tms.filter_taubin(mesh_ref, lamb=0.5, nu=0.53, iterations=9)

    assert np.allclose(smoothed_wp.numpy(), mesh_ref.vertices, rtol=1e-5, atol=1e-5)


# --- MeshLab's two coordinate umbrellas -------------------------------------------------
#
# MeshLab does not use one Laplacian for its coordinate smoothers, it uses two, and which one a
# filter picks was recovered numerically rather than read off any documentation: one pass of each
# filter is a linear map, so running it over 12 random position sets on one connectivity and solving
# least-squares for the per-vertex stencil determines the weights exactly (residual 2e-16).
#
#   * ``apply_coord_laplacian_smoothing`` and ``apply_coord_unsharp_mask`` weight each neighbour by
#     the number of faces the edge to it shares and count the vertex *itself* once, so on a closed
#     mesh a degree-d vertex gets ``1 / (2d + 1)`` on itself and ``2 / (2d + 1)`` on each neighbour.
#     That is `od.laplacian.face_weighted_laplacian`, and it is why these two filters are NOT the
#     plain 1-ring mean -- the difference is 8% of the displacement, far too large to read as a
#     tolerance.
#   * ``apply_coord_taubin_smoothing`` uses the plain 1-ring mean instead, which is ordito's own
#     default operator.


@pytest.mark.parametrize("steps", [1, 3])
@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("filter_taubin", "pymeshlab")
def test_filter_taubin_matches_pymeshlab(
    request: pytest.FixtureRequest, mesh_name: str, steps: int
) -> None:
    """
    Class B: exact, once the *pass count* is mapped -- and the mapping is a factor of two.

    MeshLab's ``stepsmoothnum`` counts lambda-mu **pairs**, where ordito follows trimesh and does
    one half-step per ``iterations``, alternating the shrinking and inflating passes. So
    ``iterations = 2 * stepsmoothnum`` is the named transform, and ``mu=-0.53`` is ordito's
    ``nu=0.53`` (the sign is in the convention, not the value). Unlike the two filters above, this
    one uses the plain 1-ring mean, so ordito's **default** operator is the right one on a closed
    mesh -- which is why ``sphere_irregular`` passes none. On a rim MeshLab averages a vertex with
    its two rim neighbours instead, so the open fixture passes
    [`meshlab_umbrella`][tests.comparisons.meshlab_umbrella]'s Taubin form, a second named
    transform that touches the rim rows only.

    Measured **1.3e-07 / 1.8e-07** at 1 / 3 MeshLab steps on ``sphere_irregular`` and **5.1e-08 /
    5.6e-08** on ``saddle_graded``, both devices, against **4.4e-02 / 8.7e-02** on the saddle with
    the default operator's rim rows. The naive equal pass count is off by 2.7e-02 on a noisy
    icosphere, so this assert also holds the pass mapping in place. ``benchmarks/test_smoothing``
    originally gave MeshLab ``stepsmoothnum=_ITERATIONS`` against ordito's
    ``iterations=_ITERATIONS`` and so timed it doing twice the passes; that row now halves it.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.apply_coord_taubin_smoothing(lambda_=0.5, mu=-0.53, stepsmoothnum=steps)
    smoothed_pml = meshset_pml.current_mesh().vertex_matrix()
    assert np.abs(smoothed_pml - mesh_tm.vertices).max() > 1e-2  # non-vacuity: it moved

    operator = None if mesh_tm.is_watertight else _meshlab_taubin_umbrella(mesh_tm, mesh_wp.device)
    smoothed_wp = od.smoothing.filter_taubin(
        mesh_wp.points,
        mesh_wp.indices,
        lamb=0.5,
        nu=0.53,
        iterations=2 * steps,
        laplacian_operator=operator,
    )
    assert np.allclose(smoothed_wp.numpy(), smoothed_pml, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("iterations", [1, 10])
@pytest.mark.parity(
    "filter_taubin",
    "pytorch3d",
    benchmarked=False,
    reason="the filter_taubin group times the default fixed-operator filter, which is trimesh's "
    "and disagrees with pytorch3d by the size of the displacement -- that pair is the noparity "
    "entry in benchmarks/test_smoothing.py and stays one. recompute=True is what agrees, and it "
    "is a separate filter at ~23x the cost (0.49 -> 11.06 ms at 10 passes on CUDA), so timing it "
    "in that group would race two different amounts of work under one name.",
)
def test_filter_taubin_recompute_matches_pytorch3d(device: str, iterations: int) -> None:
    """
    Class B: ``ops.taubin_smoothing`` under the pass-count doubling, with ``recompute=True``.

    This is the pair the ``recompute`` keyword exists for, and the measurement is what
    justified building it. pytorch3d rebuilds its inverse-distance operator from the *current*
    positions before every half-pass; against one fixed operator the two sit **4.1e-03 / 6.5e-03 /
    9.9e-03** apart at 1 / 3 / 10 of its iterations -- the size of the displacement itself, which
    is why the default is a ``noparity`` entry rather than a loose tolerance -- and recomputing
    closes it to **2.4e-07 / 4.2e-07 / 7.2e-07**.

    Two named transforms, both conventions rather than arithmetic: ``num_iter`` counts lambda-mu
    **pairs** where ordito does one half-step per ``iterations``, so the count doubles (the same
    factor the pymeshlab pair above needs); and ``mu=-0.53`` is ordito's ``nu=0.53``, the sign
    living in the convention.

    The fixed-operator gap is asserted here too, on the same input -- without it this test would
    read as a claim that the two libraries agree, when what it shows is that they agree *only*
    under this keyword.
    """
    mesh_tm = _noisy_icosphere()
    mesh_wp = trimesh_to_warp(mesh_tm, device)
    smoothed_p3d = p3d_ops.taubin_smoothing(
        trimesh_to_pytorch3d(mesh_tm), lambd=0.53, mu=-0.53, num_iter=iterations
    )
    verts_t = smoothed_p3d.verts_packed()
    assert verts_t is not None
    vertices_p3d = verts_t.cpu().numpy()

    recomputed_wp = od.smoothing.filter_taubin(
        mesh_wp.points,
        mesh_wp.indices,
        lamb=0.53,
        nu=0.53,
        iterations=2 * iterations,
        recompute=True,
    )
    assert np.allclose(recomputed_wp.numpy(), vertices_p3d, rtol=1e-5, atol=1e-5)

    # The default is a *different* filter, and the whole reason for the keyword.
    fixed_wp = od.smoothing.filter_taubin(
        mesh_wp.points,
        mesh_wp.indices,
        lamb=0.53,
        nu=0.53,
        iterations=2 * iterations,
        laplacian_operator=od.laplacian.laplacian(
            mesh_wp.points, mesh_wp.indices, equal_weight=False
        ),
    )
    assert float(np.abs(fixed_wp.numpy() - vertices_p3d).max()) > 1e-3


@pytest.mark.parametrize("iterations", [1, 5])
@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("filter_taubin", "open3d")
def test_filter_taubin_recompute_matches_open3d(
    request: pytest.FixtureRequest, mesh_name: str, iterations: int
) -> None:
    """
    Class B: ``filter_smooth_taubin`` under the pass-count doubling, with ``recompute=True``.

    Open3D's filter is pytorch3d's convention again: it re-derives inverse-distance weights
    ``1 / (|v - n| + 1e-12)`` over the undirected 1-ring from the *current* positions before every
    half-pass, which is exactly ``recompute=True``'s operator (the ``1e-12`` is below ``float32``
    resolution at any edge length on these fixtures). The two named transforms are the same as the
    pymeshlab and pytorch3d pairs': ``number_of_iterations`` counts lambda-mu **pairs**, so the
    count doubles, and ``mu=-0.53`` is ordito's ``nu=0.53``.

    Measured, both devices, at 1 / 5 pairs: **4.1e-07 / 7.1e-07** on ``sphere_irregular`` and
    **1.3e-07 / 2.3e-07** on ``saddle_graded`` (whose rim takes no special rule on either side).
    One fixed inverse-distance operator instead sits **3.9e-02 / 1.2e-01** and **5.4e-03 /
    1.6e-02** away -- half the displacement or more -- which is asserted too, so this test cannot be
    read as the two libraries' default filters agreeing.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    smoothed_o3d = np.asarray(
        trimesh_to_open3d(mesh_tm).filter_smooth_taubin(iterations, 0.5, -0.53).vertices
    )
    assert np.abs(smoothed_o3d - mesh_tm.vertices).max() > 1e-2  # non-vacuity: it moved

    recomputed_wp = od.smoothing.filter_taubin(
        mesh_wp.points, mesh_wp.indices, 0.5, 0.53, 2 * iterations, recompute=True
    )
    assert np.allclose(recomputed_wp.numpy(), smoothed_o3d, rtol=1e-5, atol=1e-5)

    fixed_wp = od.smoothing.filter_taubin(
        mesh_wp.points,
        mesh_wp.indices,
        0.5,
        0.53,
        2 * iterations,
        laplacian_operator=od.laplacian.laplacian(
            mesh_wp.points, mesh_wp.indices, equal_weight=False
        ),
    )
    assert float(np.abs(fixed_wp.numpy() - smoothed_o3d).max()) > 1e-3

    with pytest.raises(ValueError, match="do not also pass one"):
        od.smoothing.filter_taubin(
            mesh_wp.points,
            mesh_wp.indices,
            recompute=True,
            laplacian_operator=od.laplacian.laplacian(mesh_wp.points, mesh_wp.indices),
        )


@pytest.mark.parametrize("rim_smoothing", [True, False])
@pytest.mark.parametrize("iterations", [2, 20])
@pytest.mark.parametrize("mesh_name", [*MESHES, "torus_irregular_holes"])
@pytest.mark.parity("filter_windowed_sinc", "pyvista")
def test_filter_windowed_sinc_matches_pyvista(
    request: pytest.FixtureRequest, mesh_name: str, iterations: int, rim_smoothing: bool
) -> None:
    """
    Class A: ``pyvista``'s ``smooth_taubin`` is VTK's windowed-sinc filter, position for position.

    Same polynomial (Nuttall window, the Newton-searched pass-band offset), same stencils: the
    ring, the rim pair under ``edge_angle``, fixed vertices scaled by the filter's response at
    zero. ``rim_smoothing=False`` is ``boundary_smoothing=False``. The fixtures take every stencil
    class: ``torus_irregular_holes`` has three rims with corners sharper than the default 15
    degrees. Measured 4e-8 / 1.2e-7 (the ``float32`` output's rounding) on a graded saddle and a
    stretched icosphere.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    smoothed_pv = trimesh_to_pyvista(mesh_tm).smooth_taubin(
        n_iter=iterations, pass_band=0.1, boundary_smoothing=rim_smoothing
    )
    smoothed_wp = od.smoothing.filter_windowed_sinc(
        mesh_wp.points, mesh_wp.indices, iterations, 0.1, rim_smoothing=rim_smoothing
    )

    # The filter must move the mesh by more than the tolerance (``saddle_graded`` is already smooth:
    # 4.3e-5 at two passes).
    points_pv = np.asarray(smoothed_pv.points)
    assert np.abs(points_pv - mesh_tm.vertices).max() > 3e-5
    assert np.allclose(smoothed_wp.numpy(), points_pv, rtol=1e-5, atol=1e-5)


@pytest.mark.parity("filter_windowed_sinc", "pyvista")
def test_filter_windowed_sinc_scales_a_vertex_with_no_ring_as_pyvista_does(device: str) -> None:
    """
    Class A: a vertex no face uses is fixed and scaled by the filter's response at zero, as in VTK.

    An unreferenced vertex far from an icosphere comes out of ``pyvista``'s ``smooth_taubin`` moved
    radially by the response's offset from one (``2e-6`` of its distance from the origin at this
    pass band), and ordito's matches it with the rest of the mesh. A faceless point set has no edge
    at all, so every point is such a vertex and takes the same scale; the do-nothing answer misses
    it by that offset, which the exact factor below separates.
    """
    sphere_tm = tm.creation.icosphere(2)
    points_np = np.vstack([sphere_tm.vertices, [[1000.0, 0.0, 0.0]]]).astype(np.float32)
    faces_np = sphere_tm.faces.astype(np.int32)
    mesh_pv = pv.PolyData(
        points_np.astype(np.float64),
        np.hstack([np.full((faces_np.shape[0], 1), 3), faces_np]).ravel(),
    )
    points_pv = np.asarray(mesh_pv.smooth_taubin(n_iter=20, pass_band=0.1).points)
    response = points_pv[-1, 0] / 1000.0
    assert abs(response - 1.0) > 1e-6  # non-vacuity: the loose vertex really moves

    vertices_wp, faces_wp = numpy_to_warp(points_np, faces_np, device)
    smoothed_wp = od.smoothing.filter_windowed_sinc(vertices_wp, faces_wp, 20, 0.1)
    assert np.allclose(smoothed_wp.numpy(), points_pv, rtol=1e-5, atol=1e-5)

    cloud_np = (np.eye(3) * 1000.0).astype(np.float32)
    cloud_wp = points_to_warp(cloud_np, device)
    no_faces_wp = warp_empty(0, wp.int32, device)
    scaled_wp = od.smoothing.filter_windowed_sinc(cloud_wp, no_faces_wp, 20, 0.1)
    assert np.allclose(scaled_wp.numpy(), cloud_np * response, rtol=1e-6, atol=1e-6)
    assert not np.array_equal(scaled_wp.numpy(), cloud_np)


def test_filter_windowed_sinc_validates_and_warns(device: str) -> None:
    """
    Not a library comparison: the argument checks, and VTK's unnormalizable degree-1 filter.

    At one pass no offset can be searched, so the filter is applied as designed and warns, as VTK
    prints; zero passes return a copy.
    """
    vertices_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    vertices_wp = wp.array(vertices_np, dtype=wp.vec3, device=device)
    faces_wp = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    with pytest.raises(ValueError, match="pass_band"):
        od.smoothing.filter_windowed_sinc(vertices_wp, faces_wp, 5, 0.0)
    with pytest.raises(ValueError, match="iterations"):
        od.smoothing.filter_windowed_sinc(vertices_wp, faces_wp, -1)
    with pytest.warns(RuntimeWarning, match="unnormalized"):
        od.smoothing.filter_windowed_sinc(vertices_wp, faces_wp, 1)
    unchanged_wp = od.smoothing.filter_windowed_sinc(vertices_wp, faces_wp, 0)
    assert np.array_equal(unchanged_wp.numpy(), vertices_np)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
@pytest.mark.parity("filter_neighborhood_average", "open3d")
def test_filter_neighborhood_average(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: the plain 1-ring mean against open3d's ``filter_smooth_simple``.

    Of every library's "Laplacian smoothing", this is the one that weights each neighbour equally
    and the vertex itself not at all -- unlike MeshLab's two undocumented umbrellas and
    Open3D's inverse-distance one.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    iterations = 5

    smoothed_wp = od.smoothing.filter_neighborhood_average(
        mesh_wp.points, mesh_wp.indices, iterations=iterations
    )

    mesh_o3d = trimesh_to_open3d(mesh_tm).filter_smooth_simple(number_of_iterations=iterations)

    assert np.allclose(smoothed_wp.numpy(), np.asarray(mesh_o3d.vertices), rtol=1e-5, atol=1e-5)


# --- Localized smoothing: a filter's ``mask`` and ``weights`` ------------------------------


def _region_split(mesh_tm: tm.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    """
    Return a face selection and the vertices strictly inside it, as MeshLab's selection reads.

    The faces whose three corners lie above the mesh's centre of mass are selected; MeshLab's
    ``selected=True`` coordinate filters then move only the vertices every face around which is
    selected (a vertex on the selection's rim stays put), which is the ``mask`` passed to ordito.
    """
    above_np = mesh_tm.vertices[:, 2] > mesh_tm.center_mass[2]
    face_mask_np = above_np[mesh_tm.faces].all(axis=1)
    incident_np = np.bincount(mesh_tm.faces.ravel(), minlength=len(mesh_tm.vertices))
    selected_np = np.bincount(mesh_tm.faces[face_mask_np].ravel(), minlength=len(mesh_tm.vertices))
    return face_mask_np, (incident_np == selected_np) & (incident_np > 0)


@pytest.mark.parametrize("filter_name", ["laplacian", "taubin"])
@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("filter_laplacian_integration", "pymeshlab")
@pytest.mark.parity("filter_taubin", "pymeshlab")
def test_region_matches_pymeshlab_selection(
    request: pytest.FixtureRequest, mesh_name: str, filter_name: str
) -> None:
    """
    Class B: a ``mask`` against MeshLab's ``selected=True``, through its selection rule.

    The named transform is the selection: MeshLab selects *faces* and moves only the vertices all
    of whose faces are selected (``_region_split``; probed on a noisy icosphere, where the vertex
    selection alone moved every vertex and the corners of the selected faces were too many by 44
    rim vertices). Each filter is configured as its unselected comparison above:
    ``apply_coord_laplacian_smoothing`` through ``face_weighted_laplacian`` at ``lamb=1``,
    ``apply_coord_taubin_smoothing`` at twice the pass count, with MeshLab's rim umbrella on an
    open mesh. The weighted operator is applied to a supplied operator here, which the default
    one never exercises. Measured 5.7e-08 for Taubin on the icosphere, both devices.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    face_mask_np, region_np = _region_split(mesh_tm)
    assert 0 < region_np.sum() < len(region_np)  # non-vacuity: both answers occur

    # MeshLab's face condition reads vertex scalars, so the face mask goes in through them.
    meshset_pml = trimesh_to_pymeshlab(
        mesh_tm, scalars=(mesh_tm.vertices[:, 2] > mesh_tm.center_mass[2]).astype(np.float64)
    )
    meshset_pml.compute_selection_by_condition_per_face(
        condselect="(q0 > 0) && (q1 > 0) && (q2 > 0)"
    )
    assert np.array_equal(meshset_pml.current_mesh().face_selection_array(), face_mask_np)
    if filter_name == "laplacian":
        meshset_pml.apply_coord_laplacian_smoothing(
            stepsmoothnum=3, cotangentweight=False, boundary=True, selected=True
        )
    else:
        meshset_pml.apply_coord_taubin_smoothing(
            lambda_=0.5, mu=-0.53, stepsmoothnum=2, selected=True
        )
    smoothed_pml = meshset_pml.current_mesh().vertex_matrix()
    moved_pml = np.linalg.norm(smoothed_pml - mesh_tm.vertices, axis=1)
    assert moved_pml[region_np].max() > 1e-3
    assert moved_pml[~region_np].max() == 0.0

    region_wp = wp.array(region_np, dtype=wp.bool, device=mesh_wp.device)
    if filter_name == "laplacian":
        smoothed_wp = od.smoothing.filter_laplacian(
            mesh_wp.points,
            mesh_wp.indices,
            lamb=1.0,
            iterations=3,
            volume_constraint=False,
            laplacian_operator=od.laplacian.face_weighted_laplacian(
                mesh_wp.points, mesh_wp.indices
            ),
            mask=region_wp,
        )
    else:
        operator = (
            None if mesh_tm.is_watertight else _meshlab_taubin_umbrella(mesh_tm, mesh_wp.device)
        )
        smoothed_wp = od.smoothing.filter_taubin(
            mesh_wp.points,
            mesh_wp.indices,
            lamb=0.5,
            nu=0.53,
            iterations=4,
            laplacian_operator=operator,
            mask=region_wp,
        )
    assert np.allclose(smoothed_wp.numpy(), smoothed_pml, rtol=1e-5, atol=1e-5)


# (id, filter of ``(vertices, faces, mask= | weights=)``, how close an unselected vertex stays):
# every path a ``mask`` or ``weights`` takes, the explicit ones exact.
_REGION_FILTERS: list[tuple[str, Callable[..., wp.array[wp.vec3]], float]] = [
    (
        "laplacian",
        lambda v, f, **region: od.smoothing.filter_laplacian(
            v, f, volume_constraint=False, **region
        ),
        0.0,
    ),
    (
        "laplacian-implicit",
        lambda v, f, **region: od.smoothing.filter_laplacian(
            v, f, volume_constraint=False, implicit_time_integration=True, **region
        ),
        1e-6,
    ),
    (
        "laplacian-implicit-bicgstab",
        lambda v, f, **region: od.smoothing.filter_laplacian(
            v,
            f,
            lamb=1e4,
            iterations=2,
            volume_constraint=False,
            implicit_time_integration=True,
            **region,
        ),
        1e-5,
    ),
    ("humphrey", lambda v, f, **region: od.smoothing.filter_humphrey(v, f, **region), 0.0),
    (
        "humphrey-meshlab",
        lambda v, f, **region: od.smoothing.filter_humphrey(v, f, method="meshlab", **region),
        0.0,
    ),
    ("taubin", lambda v, f, **region: od.smoothing.filter_taubin(v, f, **region), 0.0),
    (
        "taubin-recompute",
        lambda v, f, **region: od.smoothing.filter_taubin(v, f, recompute=True, **region),
        0.0,
    ),
    (
        "neighborhood-average",
        lambda v, f, **region: od.smoothing.filter_neighborhood_average(v, f, **region),
        0.0,
    ),
]


@pytest.mark.parametrize(
    ("smooth", "tolerance"),
    [case[1:] for case in _REGION_FILTERS],
    ids=[case[0] for case in _REGION_FILTERS],
)
@pytest.mark.parametrize("mesh_name", MESHES)
def test_region_holds_unselected_vertices(
    request: pytest.FixtureRequest,
    mesh_name: str,
    smooth: Callable[..., wp.array[wp.vec3]],
    tolerance: float,
) -> None:
    """
    Not a parity assert: on every path a filter takes, a vertex outside its ``mask`` stays put.

    The explicit paths hold it exactly (its row of the localized operator is the identity's); the
    implicit ones to their solve's tolerance, the fixed-point steps to rounding and BiCGSTAB (the
    path a huge ``lamb`` takes) to its residual. ``weights`` of all ones are the unlocalized filter,
    which pins the other half: a selected vertex moves as it would without one.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    _, region_np = _region_split(mesh_tm)
    device = mesh_wp.device
    vertices, faces = mesh_wp.points, mesh_wp.indices

    smoothed_np = smooth(
        vertices, faces, mask=wp.array(region_np, dtype=wp.bool, device=device)
    ).numpy()
    moved_np = np.linalg.norm(smoothed_np - mesh_tm.vertices, axis=1)
    assert moved_np[~region_np].max() <= tolerance
    assert moved_np[region_np].max() > 1e-3

    ones = wp.ones(vertices.size, dtype=wp.float32, device=device)
    assert np.allclose(
        smooth(vertices, faces, weights=ones).numpy(),
        smooth(vertices, faces).numpy(),
        rtol=1e-5,
        atol=max(tolerance, 1e-6),
    )


def test_region_weights_scale_each_step(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: no reference weights a Laplacian step per vertex.

    One explicit pass moves each vertex its clamped weight's share of the unlocalized step,
    ``v + clamp(w, 0, 1) (L v - v)``; weights outside ``[0, 1]`` are part of the draw, so a missed
    clamp would move those vertices by more than their full step or backwards.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices, faces = mesh_wp.points, mesh_wp.indices
    rng = np.random.default_rng(3)
    weights_np = rng.uniform(-0.5, 1.5, len(mesh_tm.vertices)).astype(np.float32)
    weights_wp = wp.array(weights_np, dtype=wp.float32, device=mesh_wp.device)

    full_np = od.smoothing.filter_laplacian(
        vertices, faces, iterations=1, volume_constraint=False
    ).numpy()
    weighted_np = od.smoothing.filter_laplacian(
        vertices, faces, iterations=1, volume_constraint=False, weights=weights_wp
    ).numpy()
    share_np = np.clip(weights_np, 0.0, 1.0)[:, None]
    expected_np = mesh_tm.vertices + share_np * (full_np - mesh_tm.vertices)
    assert np.allclose(weighted_np, expected_np, rtol=1e-5, atol=1e-6)


def test_filter_scalar_laplacian_region_keeps_unselected_values(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """Not a parity assert: a scalar field's values outside the mask are kept exactly."""
    mesh_tm, mesh_wp = sphere_irregular
    _, region_np = _region_split(mesh_tm)
    values_np = mesh_tm.vertices[:, 0].astype(np.float32)
    values_wp = wp.array(values_np, dtype=wp.float32, device=mesh_wp.device)
    region_wp = wp.array(region_np, dtype=wp.bool, device=mesh_wp.device)

    smoothed_np = od.smoothing.filter_scalar_laplacian(
        values_wp, mesh_wp.points, mesh_wp.indices, mask=region_wp
    ).numpy()
    assert np.array_equal(smoothed_np[~region_np], values_np[~region_np])
    assert np.abs(smoothed_np[region_np] - values_np[region_np]).max() > 1e-3


# (id, call, error, match): each documented ``mask`` / ``weights`` guard.
_REGION_GUARD_CASES: list[tuple[str, Callable[..., object], type[Exception], str]] = [
    (
        "int32-mask",
        lambda v, f: od.smoothing.filter_taubin(
            v, f, mask=wp.zeros(v.size, dtype=wp.int32, device=v.device)
        ),
        TypeError,
        "mask must be a bool array",
    ),
    (
        "short-weights",
        lambda v, f: od.smoothing.filter_humphrey(
            v, f, weights=wp.zeros(v.size - 1, dtype=wp.float32, device=v.device)
        ),
        ValueError,
        "one entry per vertex",
    ),
    (
        "volume-constraint",
        lambda v, f: od.smoothing.filter_laplacian(
            v, f, mask=wp.zeros(v.size, dtype=wp.bool, device=v.device)
        ),
        ValueError,
        "volume_constraint=False",
    ),
    (
        "pyvista",
        lambda v, f: od.smoothing.filter_laplacian(
            v,
            f,
            volume_constraint=False,
            method="pyvista",
            weights=wp.ones(v.size, dtype=wp.float32, device=v.device),
        ),
        ValueError,
        "mask and weights must be None",
    ),
    (
        "mask-and-weights",
        lambda v, f: od.smoothing.filter_neighborhood_average(
            v,
            f,
            mask=wp.zeros(v.size, dtype=wp.bool, device=v.device),
            weights=wp.ones(v.size, dtype=wp.float32, device=v.device),
        ),
        ValueError,
        "not both",
    ),
]


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [case[1:] for case in _REGION_GUARD_CASES],
    ids=[case[0] for case in _REGION_GUARD_CASES],
)
def test_region_rejects_invalid_arguments(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
    call: Callable[..., object],
    error: type[Exception],
    match: str,
) -> None:
    """Not a parity assert: each documented ``mask`` / ``weights`` guard raises before any work."""
    _mesh_tm, mesh_wp = sphere_irregular
    with pytest.raises(error, match=match):
        call(mesh_wp.points, mesh_wp.indices)


@pytest.mark.parametrize(
    ("mesh_name", "volume_constraint"),
    [("sphere_round", True), ("cave_cube", True), ("hemisphere", False)],
    ids=["sphere_round-volume_constraint", "cave_cube-volume_constraint", "hemisphere"],
)
@pytest.mark.parity("filter_mut_dif_laplacian", "trimesh")
def test_filter_mut_dif_laplacian(
    request: pytest.FixtureRequest, mesh_name: str, volume_constraint: bool
) -> None:
    """
    Class A against trimesh, constrained on watertight fixtures and unconstrained on an open one.

    The volume-preserving variant inflates along vertex normals, so an open mesh has nothing to
    preserve; restricting the constrained fixtures is what makes the comparison meaningful rather
    than a looser tolerance.

    Premise, and why the fixtures are saddle-free (``sphere_round``, ``cave_cube``,
    ``hemisphere``): the per-vertex ``adil = 1/|N.(V - L.V)|`` reciprocal is coupled globally
    through its mean, so wherever the normal residual nears zero -- a saddle, a bump's inflection --
    the filter is chaotically sensitive to its input. A random 1e-7 relative perturbation of the
    (``float32``-exact) vertices moves trimesh's own ``float64`` answer by 0.0146 on
    ``sphere_irregular``, 0.0632 on ``sphere_irregular_hollow`` and 0.036 on ``saddle_graded``, as
    far as ordito sits from it there (0.0296 / 0.0632 / 2.3e-3), so no fixture with such a region
    can be an oracle. Without one, ``float32`` ordito matches the reference tightly.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)

    smoothed_wp = od.smoothing.filter_mut_dif_laplacian(
        mesh_wp.points, mesh_wp.indices, lamb=0.5, iterations=8, volume_constraint=volume_constraint
    )
    mesh_ref = mesh_tm.copy()
    tms.filter_mut_dif_laplacian(
        mesh_ref, lamb=0.5, iterations=8, volume_constraint=volume_constraint
    )

    assert np.allclose(smoothed_wp.numpy(), mesh_ref.vertices, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("mesh_name", "warns"), [("sphere_round", False), ("sphere_irregular", True)]
)
def test_filter_mut_dif_laplacian_warns_where_it_is_sensitive_to_rounding(
    request: pytest.FixtureRequest, mesh_name: str, warns: bool
) -> None:
    """
    Not a library comparison: the warning fires exactly where the result is chaotic in its input.

    The premise of ``test_filter_mut_dif_laplacian``, asserted: a 3e-7 relative perturbation of
    the vertices moves the result by more than 1e-4 of the mesh's extent where the call warns
    (measured 2.6e-3 / 1.1e-3 on ``sphere_irregular``, CUDA / CPU; the mean's rounding uncertainty
    reads 0.035 there, over the 1e-3 limit), and by less than 2e-6 where it does not
    (``sphere_round``, an exact sphere: 4.2e-7, the perturbation itself carried through;
    uncertainty 2e-5).
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = mesh_wp.points.numpy().astype(np.float64)
    noise = 3e-7 * np.random.default_rng(0).standard_normal(vertices_np.shape)
    perturbed_wp = points_to_warp((vertices_np * (1.0 + noise)).astype(np.float32), mesh_wp.device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        smoothed_wp = od.smoothing.filter_mut_dif_laplacian(
            mesh_wp.points, mesh_wp.indices, lamb=0.5, iterations=8, volume_constraint=False
        )
        warned = sum("filter_mut_dif_laplacian:" in str(w.message) for w in caught)
        smoothed_perturbed_wp = od.smoothing.filter_mut_dif_laplacian(
            perturbed_wp, mesh_wp.indices, lamb=0.5, iterations=8, volume_constraint=False
        )
    assert warned == int(warns)
    movement = np.abs(smoothed_wp.numpy() - smoothed_perturbed_wp.numpy()).max() / np.ptp(
        vertices_np
    )
    assert movement > 1e-4 if warns else movement < 2e-6


@pytest.mark.parity(
    "filter_implicit_fairing",
    "igl",
    benchmarked=False,
    reason="libigl binds no implicit-fairing driver, so the reference is one igl.cotmatrix plus "
    "one igl.massmatrix plus a scipy spsolve per pass, assembled here. A row would time a "
    "direct sparse factorization against Warp's conjugate gradient over a composition neither "
    "library exposes as a function, which is a solver comparison rather than this group's.",
)
def test_filter_implicit_fairing(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A against libigl on a closed mesh, which is where the flow is defined.

    The reference is the flow itself, assembled per pass out of ``igl.cotmatrix`` and
    ``igl.massmatrix`` and stepped with a direct ``scipy`` solve, because libigl binds no
    implicit-fairing driver -- which is also why the pair is claimed untimed above.

    On an open boundary the unconstrained flow degrades boundary triangles and the CG solve
    diverges -- igl's direct solver tolerates that and Warp offers only CG, so the fixture
    choice is a real limitation rather than a convenience.
    """
    # Implicit curvature flow is defined for closed meshes; on open boundaries the unconstrained
    # flow degrades boundary triangles and the conjugate-gradient solve diverges (igl's direct
    # solver tolerates it, Warp only offers CG), so the regression uses the watertight icosahedron.
    mesh_tm, mesh_wp = sphere_irregular

    lamb = 0.1
    iterations = 6
    vertices_igl = np.array(mesh_tm.vertices, dtype=np.float64)
    faces_igl = np.array(mesh_tm.faces, dtype=np.int64)
    for _ in range(iterations):
        stiffness_igl = cast("sp.csc_matrix[np.float64]", igl.cotmatrix(vertices_igl, faces_igl))
        mass_igl = igl.massmatrix(vertices_igl, faces_igl, igl.MASSMATRIX_TYPE_BARYCENTRIC)
        system_igl = (mass_igl - lamb * stiffness_igl).tocsc()
        vertices_igl = cast("np.ndarray", spla.spsolve(system_igl, mass_igl.dot(vertices_igl)))

    smoothed_wp = od.smoothing.filter_implicit_fairing(
        mesh_wp.points, mesh_wp.indices, lamb=lamb, iterations=iterations
    )

    assert np.allclose(smoothed_wp.numpy(), vertices_igl, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shape", ["cone", "disk_pinned_ring", "disk_free_ring"])
def test_filter_implicit_fairing_on_a_hub_matches_igl(device: str, shape: str) -> None:
    """
    Class A against libigl's operators stepped by a direct solve, on fans whose hub row is long.

    A hub of 1 100 spokes has a long row (``kernels/array.CSR_LONG_ROW_ENTRIES``), which
    ``fairing_system_rows`` forms with a whole block: ``cone`` (closed, every vertex free),
    ``disk_pinned_ring`` (one ring, pinned: the hub's every neighbour is subtracted into its
    right-hand side) and ``disk_free_ring`` (two rings, the outer pinned: the hub's entries are
    placed by searching the interior pattern).
    """
    spokes, lamb = 1100, 0.05
    angles = 2.0 * np.pi * np.arange(spokes) / spokes
    spoke = np.arange(spokes)
    following = (spoke + 1) % spokes
    rings = 2 if shape == "disk_free_ring" else 1
    points = [np.array([0.0, 0.0, 0.3])]
    for ring in range(1, rings + 1):
        wave = 0.1 * np.sin(5.0 * angles + ring)
        # A ring of uneven radius, so the pinned neighbours' pull on the hub does not cancel.
        radius = ring * (1.0 + 0.3 * np.cos(angles))
        points += list(np.stack([radius * np.cos(angles), radius * np.sin(angles), wave], axis=1))
    hub_faces = np.stack([np.zeros(spokes, dtype=np.int64), 1 + spoke, 1 + following], axis=1)
    faces = [hub_faces]
    if rings == 2:
        inner, outer = 1 + spoke, 1 + spokes + spoke
        faces += [
            np.stack([inner, outer, 1 + spokes + following], axis=1),
            np.stack([inner, 1 + spokes + following, 1 + following], axis=1),
        ]
    if shape == "cone":
        points.append(np.array([0.0, 0.0, -0.3]))
        apex = np.full(spokes, len(points) - 1, dtype=np.int64)
        faces.append(np.stack([apex, 1 + following, 1 + spoke], axis=1))
    vertices_np = np.array(points, dtype=np.float32).astype(np.float64)
    faces_np = np.concatenate(faces)

    stiffness_igl = cast("sp.csc_matrix[np.float64]", igl.cotmatrix(vertices_np, faces_np))
    mass_igl = igl.massmatrix(vertices_np, faces_np, igl.MASSMATRIX_TYPE_BARYCENTRIC)
    system_igl = (mass_igl - lamb * stiffness_igl).tocsr()
    rhs_igl = np.asarray(mass_igl.dot(vertices_np))
    faired_igl = vertices_np.copy()
    boundary = np.arange(1 + (rings - 1) * spokes, 1 + rings * spokes)
    interior = np.arange(len(vertices_np))
    if shape != "cone":
        interior = np.setdiff1d(interior, boundary)
        rhs_igl = rhs_igl - system_igl[:, boundary] @ vertices_np[boundary]
    reduced = system_igl[interior][:, interior].tocsc()
    solved = cast("np.ndarray", spla.spsolve(reduced, rhs_igl[interior]))
    faired_igl[interior] = solved.reshape(-1, 3)

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    faired_wp = od.smoothing.filter_implicit_fairing(vertices_wp, faces_wp, lamb=lamb, iterations=1)
    assert np.abs(faired_igl - vertices_np).max() > 1e-3
    assert np.allclose(faired_wp.numpy(), faired_igl, rtol=1e-5, atol=1e-5)


def _dumbbell(device: str) -> tuple[tm.Trimesh, wp.Mesh]:
    """Two unit spheres joined by a long neck of radius 0.2, which mean-curvature flow pinches."""
    heights = np.linspace(-3.0, 3.0, 121)
    radii = np.sqrt(np.clip(1.0 - (np.abs(heights) - 2.0) ** 2, 0.0, None))
    radii = np.maximum(radii, 0.2 * (np.abs(heights) < 2.0))
    mesh_tm = tm.creation.revolve(np.column_stack([radii, heights]), sections=48)
    mesh_tm.merge_vertices()
    return mesh_tm, trimesh_to_warp(mesh_tm, device)


@pytest.mark.parity(
    "filter_implicit_fairing",
    "igl",
    benchmarked=False,
    reason="libigl binds no implicit-fairing driver; the conformalized flow is its tutorial 205, "
    "one igl.cotmatrix of the input plus one igl.massmatrix and a scipy spsolve per pass, "
    "assembled here, so a row would time a solver comparison rather than this group's.",
)
def test_filter_implicit_fairing_conformalized_matches_igl(device: str) -> None:
    """
    Class A against libigl's conformalized mean-curvature flow, to ``float32``.

    The reference is tutorial 205 without its display rescale: the input's ``igl.cotmatrix``, a
    per-pass ``igl.massmatrix`` and a direct solve.

    The fixture is a dumbbell whose thin neck the ordinary flow pinches within these ten passes,
    which is what makes the comparison more than a restatement of the ordinary one: the ordinary
    flow's smallest triangle falls to ~1e-10 of the input's there (asserted, so the fixture keeps
    exercising the singularity) while the conformalized one keeps a sixth of it. One pass is the
    same flow either way, so a single-pass call must agree with the ordinary one.
    """
    mesh_tm, mesh_wp = _dumbbell(device)
    lamb = 0.004
    iterations = 10
    vertices_igl = np.array(mesh_tm.vertices, dtype=np.float64)
    faces_igl = np.array(mesh_tm.faces, dtype=np.int64)
    stiffness_igl = cast("sp.csc_matrix[np.float64]", igl.cotmatrix(vertices_igl, faces_igl))
    for _ in range(iterations):
        mass_igl = igl.massmatrix(vertices_igl, faces_igl, igl.MASSMATRIX_TYPE_BARYCENTRIC)
        system_igl = (mass_igl - lamb * stiffness_igl).tocsc()
        vertices_igl = cast("np.ndarray", spla.spsolve(system_igl, mass_igl.dot(vertices_igl)))

    conformal_wp = od.smoothing.filter_implicit_fairing(
        mesh_wp.points, mesh_wp.indices, lamb=lamb, iterations=iterations, conformalized=True
    )
    assert np.allclose(conformal_wp.numpy(), vertices_igl, rtol=1e-5, atol=1e-5)

    ordinary_wp = od.smoothing.filter_implicit_fairing(
        mesh_wp.points, mesh_wp.indices, lamb=lamb, iterations=iterations
    )
    input_area = float(mesh_tm.area_faces.min())
    ordinary_area = od.triangles.face_normals_and_areas(ordinary_wp, mesh_wp.indices)[1].numpy()
    conformal_area = od.triangles.face_normals_and_areas(conformal_wp, mesh_wp.indices)[1].numpy()
    assert ordinary_area.min() < 1e-6 * input_area
    assert conformal_area.min() > 0.1 * input_area

    single_pass = {
        conformalized: od.smoothing.filter_implicit_fairing(
            mesh_wp.points, mesh_wp.indices, lamb=lamb, iterations=1, conformalized=conformalized
        ).numpy()
        for conformalized in (False, True)
    }
    assert np.allclose(single_pass[True], single_pass[False], rtol=0, atol=1e-6)


def test_filter_implicit_fairing_pins_the_boundary_and_stays_stable(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    On an open mesh, boundary vertices are held exactly and many passes converge.

    Not a library comparison: no reference exposes a boundary-pinned implicit fairing. The interior
    is the part that moves. The unconstrained flow pulls the free boundary inward until the
    triangles there collapse, after which the system is effectively singular and the conjugate
    gradient runs to its iteration cap. Pinning makes each pass a Dirichlet problem over the
    interior, which is well posed however many times it is applied -- so this asserts *no*
    non-convergence warning over 25 passes, not merely finiteness.
    """
    _, mesh_wp = saddle_graded
    original_np = mesh_wp.points.numpy()
    extent = float(np.abs(original_np).max())
    boundary_np = od.boundary.boundary_vertex_indices(mesh_wp.points, mesh_wp.indices).numpy()
    interior_np = np.setdiff1d(np.arange(len(original_np)), boundary_np)
    assert len(boundary_np) > 0  # the fixture must actually be open for this to mean anything

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        smoothed_np = od.smoothing.filter_implicit_fairing(
            mesh_wp.points, mesh_wp.indices, iterations=25
        ).numpy()

    assert np.array_equal(smoothed_np[boundary_np], original_np[boundary_np])
    assert np.abs(smoothed_np[interior_np] - original_np[interior_np]).max() > 1e-6
    assert np.isfinite(smoothed_np).all()
    # Smoothing cannot inflate the patch beyond its pinned rim.
    assert np.abs(smoothed_np).max() <= extent * 1.01


def test_filter_implicit_fairing_pins_a_mesh_with_no_interior_vertex(device: str) -> None:
    """
    Not a library comparison: no reference exposes a boundary-pinned implicit fairing.

    There is nothing to compare a *no-op* against, and the claim is exactly that nothing moves.

    A mesh whose every vertex is on the boundary -- a single triangle, a fan, a strip, a small hole
    patch -- leaves the pinned flow with no unknown, so the pass is the identity. ``None`` from the
    partition builder means "no boundary, run unconstrained", and folding this case into it ran the
    *unconstrained* flow and moved every vertex the caller asked to pin. What the invariant excludes
    is only that substitution; the pinned-versus-free contrast is what makes it non-vacuous, since
    an unconditional early return would pass the first assert alone.
    """
    vertices_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.4]])
    faces_np = np.array([0, 1, 2, 1, 3, 2], dtype=np.int32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    # Non-vacuity: every vertex really is on the boundary, so there is no interior to solve over.
    boundary_np = od.boundary.boundary_vertex_indices(vertices_wp, faces_wp).numpy()
    assert len(boundary_np) == len(vertices_np)

    pinned_np = od.smoothing.filter_implicit_fairing(
        vertices_wp, faces_wp, iterations=4, pin_boundary=True
    ).numpy()
    assert np.array_equal(pinned_np, vertices_wp.numpy())
    # The unconstrained flow on the same input *does* move, which is what the pinned path was
    # silently doing before -- so this is the arm that makes the equality above mean something.
    free_np = od.smoothing.filter_implicit_fairing(
        vertices_wp, faces_wp, iterations=4, pin_boundary=False
    ).numpy()
    assert np.abs(free_np - vertices_wp.numpy()).max() > 1e-6


def test_filter_implicit_fairing_pin_boundary_is_a_no_op_on_a_closed_mesh(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    A watertight mesh has no boundary, so the flag routes down the same unreduced solve either way.

    Compared at ``float64`` round-off rather than bitwise: the sparse mat-vec accumulates with
    atomics, so *any* two runs of this function differ in the last bits, flag or no flag.
    """
    _, mesh_wp = sphere_irregular
    assert od.boundary.boundary_vertex_indices(mesh_wp.points, mesh_wp.indices).size == 0

    pinned_np = od.smoothing.filter_implicit_fairing(
        mesh_wp.points, mesh_wp.indices, iterations=6, pin_boundary=True
    ).numpy()
    unpinned_np = od.smoothing.filter_implicit_fairing(
        mesh_wp.points, mesh_wp.indices, iterations=6, pin_boundary=False
    ).numpy()

    assert np.allclose(pinned_np, unpinned_np, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# refine_and_smooth_region (shared finisher of fill_smooth and stitch_smooth)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("height", [1e-3, 3e-5, 1e-5, 3e-6])
def test_filter_implicit_fairing_over_a_nearly_flat_face_matches_igl(
    device: str, height: float
) -> None:
    """
    Class A against libigl's operators stepped by a direct solve, with one face almost flat.

    One vertex of a pinned grid stands ``height`` off the edge facing it, so that face's cotangents
    run to ``1 / height``. Its stiffness is semi-definite only through an identity of the three,
    which rounding them to ``float32`` breaks past a few thousand: the system is then indefinite
    and its iteration leaves the answer.
    """
    side = 9
    x, y = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    vertices_np = np.stack([x, y, 0.3 * np.sin(x) * np.cos(y)], axis=-1).reshape(-1, 3)
    corner = (np.arange(side - 1)[:, None] * side + np.arange(side - 1)).ravel()
    faces_np = np.concatenate(
        [
            np.stack([corner, corner + side, corner + 1], axis=1),
            np.stack([corner + side, corner + side + 1, corner + 1], axis=1),
        ]
    ).astype(np.int32)
    moved = 4 * side + 4
    # Off the edge's middle: there the three cotangents are exact multiples and round together.
    facing = 0.37 * vertices_np[moved + side] + 0.63 * vertices_np[moved + 1]
    vertices_np[moved] = facing - height * np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    vertices_np = vertices_np.astype(np.float32).astype(np.float64)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    lamb = 0.5
    stiffness = cast("sp.csc_matrix[np.float64]", igl.cotmatrix(vertices_np, faces_np))
    # Not vacuous: the face is a needle of the wanted aspect.
    assert abs(stiffness).max() > 0.2 / height
    mass = sp.diags(
        np.bincount(
            faces_np.ravel(), np.repeat(np.asarray(igl.doublearea(vertices_np, faces_np)) / 6.0, 3)
        )
    )
    system = sp.csr_matrix(mass - stiffness * lamb)
    rim = np.unique(igl.boundary_facets(faces_np)[0])
    free = np.setdiff1d(np.arange(side * side), rim)
    faired_np = vertices_np.copy()
    faired_np[free] = spla.spsolve(
        system[free][:, free].tocsc(),
        (mass @ vertices_np)[free] - system[free][:, rim] @ vertices_np[rim],
    )
    faired = od.smoothing.filter_implicit_fairing(vertices_wp, faces_wp, lamb=lamb, iterations=1)
    assert np.allclose(faired.numpy(), faired_np, rtol=1e-5, atol=1e-5)


def test_filter_implicit_fairing_conformalized_rests_where_the_surface_collapsed(
    sphere_well_shaped: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: libigl's flow has no answer once the surface has no area.

    A closed surface shrinks to a point in a few long steps; more of them leave it there. The
    system left is the stiffness alone, singular in exact arithmetic, and its iteration wandered
    off by many times the surface's size.
    """
    _, mesh_wp = sphere_well_shaped
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    lamb = 10.0 * od.edges.mean_unique_edge_length(vertices_wp, faces_wp) ** 2
    extent = np.ptp(vertices_wp.numpy())
    collapsed, later = (
        od.smoothing.filter_implicit_fairing(
            vertices_wp, faces_wp, lamb=lamb, iterations=iterations, conformalized=True
        ).numpy()
        for iterations in (4, 9)
    )
    assert np.ptp(collapsed, axis=0).max() < 1e-6 * extent
    assert np.allclose(later, collapsed.mean(axis=0), rtol=0.0, atol=1e-5 * extent)


def _vertex_left_without_area(device: str) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], int]:
    """Return an icosphere with one vertex whose every face is flat on a point, and the vertex."""
    sphere = tm.creation.icosphere(subdivisions=2)
    vertices_np, faces_np = np.asarray(sphere.vertices).copy(), np.asarray(sphere.faces)
    vertex = 20
    ring = np.unique(faces_np[(faces_np == vertex).any(axis=1)])
    vertices_np[ring] = vertices_np[vertex]
    return *numpy_to_warp(vertices_np, faces_np.astype(np.int32), device), vertex


def test_filter_implicit_fairing_holds_a_vertex_with_no_area(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: libigl divides by the zero area.

    A vertex whose faces have all lost their area has an empty row. It stays where it is for the
    pass, and the system still factors, so the rest of the surface moves as the iteration moves it.
    """
    vertices_wp, faces_wp, vertex = _vertex_left_without_area(device)
    events = _record_fairing_solves(monkeypatch)
    monkeypatch.setattr(od.smoothing, "_fairing_trial_rounds", lambda *_: 0)
    factored = od.smoothing.filter_implicit_fairing(vertices_wp, faces_wp, lamb=0.01, iterations=1)
    assert events == ["factor"]
    monkeypatch.setattr(od.smoothing, "_fairing_trial_rounds", lambda *_: 1 << 30)
    iterated = od.smoothing.filter_implicit_fairing(vertices_wp, faces_wp, lamb=0.01, iterations=1)
    before = vertices_wp.numpy()
    assert np.array_equal(factored.numpy()[vertex], before[vertex])
    assert np.abs(factored.numpy() - before).max() > 1e-2
    assert np.allclose(factored.numpy(), iterated.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("build", "factors"),
    [
        pytest.param(saddle_graded_large_arrays, True, id="saddle_graded_large"),
        pytest.param(BUILDERS["saddle_small"], False, id="saddle_small"),
    ],
)
def test_filter_implicit_fairing_refactors_only_a_slow_system(
    device: str,
    build: Callable[[], tuple[np.ndarray, np.ndarray]],
    factors: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ordito against ordito: the per-pass refactorization solves the same systems as the iteration.

    On the graded patch the first pass's iteration runs past ``_fairing_trial_rounds``, so the call
    builds one factorization and refactors it for the later passes; on the uniform patch it does
    only on the CPU, which tries no iteration. Either way the result equals the all-iteration flow
    (the count raised out of reach) to the solves' tolerance. The flow's oracle is
    ``test_filter_implicit_fairing_matches_igl``.
    """
    vertices_np, faces_np = build()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    built: list[int] = []
    factor = od.smoothing.sparse_cholesky

    def counted(*args: Any, **kwargs: Any) -> od.cholesky.SparseCholesky:
        result = factor(*args, **kwargs)
        built.append(result.n)
        return result

    monkeypatch.setattr(od.smoothing, "sparse_cholesky", counted)
    faired = od.smoothing.filter_implicit_fairing(vertices_wp, faces_wp, iterations=3).numpy()
    assert len(built) == (1 if factors or not wp.get_device(device).is_cuda else 0)
    monkeypatch.setattr(od.smoothing, "_fairing_trial_rounds", lambda *_: 1 << 30)
    iterated = od.smoothing.filter_implicit_fairing(vertices_wp, faces_wp, iterations=3).numpy()
    assert np.allclose(faired, iterated, rtol=1e-5, atol=1e-5 * np.ptp(iterated))


def _record_fairing_solves(monkeypatch: pytest.MonkeyPatch) -> list[int | str]:
    """Record each fairing iteration's round count, and ``"factor"`` at each build, in order."""
    events: list[int | str] = []
    iterate = od.linalg.solve_spd_columns
    factor = od.smoothing.sparse_cholesky

    def counted_iterate(*args: Any, **kwargs: Any) -> Any:
        result = iterate(*args, **kwargs)
        rounds = result[0]
        events.append(int(rounds.numpy()[0]) if isinstance(rounds, wp.array) else int(rounds))
        return result

    def counted_factor(*args: Any, **kwargs: Any) -> od.cholesky.SparseCholesky:
        result = factor(*args, **kwargs)
        events.append("factor")
        return result

    monkeypatch.setattr(od.linalg, "solve_spd_columns", counted_iterate)
    monkeypatch.setattr(od.smoothing, "sparse_cholesky", counted_factor)
    return events


@pytest.mark.parametrize("conformalized", [False, True], ids=["ordinary", "conformalized"])
def test_filter_implicit_fairing_factors_once_a_pinching_flow_slows(
    torus_well_shaped: tuple[tm.Trimesh, wp.Mesh],
    conformalized: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ordito against ordito: a flow factors at the first pass that iterates too long.

    At ``lamb=1`` the well-shaped torus pinches: its first pass iterates well under
    ``_fairing_trial_rounds`` and a later one reaches it (12, 17, 41, then 136 rounds), and the
    conformalized flow's do once its surface has shrunk. Every iterated pass decides, so the
    factorization is built right after that one and the passes left iterate no more; the result
    equals the all-iteration flow (the count raised out of reach) to the solves' tolerance. The CPU
    factors the first pass with no iteration. Well-shaped rather than ``torus_irregular`` so the
    pinch comes from the flow, not from needles in the input. The flow's oracle is
    ``test_filter_implicit_fairing_matches_igl``.
    """
    _, mesh_wp = torus_well_shaped
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    iterations = 5
    threshold = od.smoothing._fairing_trial_rounds(  # pyright: ignore[reportPrivateUsage]
        vertices_wp.size, iterations, mesh_wp.device
    )
    events = _record_fairing_solves(monkeypatch)
    faired = od.smoothing.filter_implicit_fairing(
        vertices_wp, faces_wp, lamb=1.0, iterations=iterations, conformalized=conformalized
    ).numpy()
    if wp.get_device(mesh_wp.device).is_cuda:
        rounds = [event for event in events if isinstance(event, int)]
        # Not vacuous: the first pass is under the count and a later one reaches it.
        assert rounds[0] < threshold
        slow = next(i for i, count in enumerate(rounds) if count >= threshold)
        # Built right after the first slow pass, and no pass iterates after it.
        assert events.index("factor") == slow + 1
        assert len(rounds) == slow + 1 < iterations
        assert events.count("factor") == 1
    else:
        assert events == ["factor"]
    monkeypatch.setattr(od.smoothing, "_fairing_trial_rounds", lambda *_: 1 << 30)
    iterated = od.smoothing.filter_implicit_fairing(
        vertices_wp, faces_wp, lamb=1.0, iterations=iterations, conformalized=conformalized
    ).numpy()
    assert np.allclose(faired, iterated, rtol=1e-5, atol=1e-5 * np.ptp(iterated))


def _sphere_region(subdivisions: int = 2, z_cut: float = 0.5):
    sph = tm.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    vertices = sph.vertices.astype(np.float64)
    faces = sph.faces.astype(np.int32)
    free = vertices[:, 2] > z_cut
    return vertices, faces, free


def _sphere_region_wp(
    device: str,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]
]:
    """Return [`_sphere_region`][] and its upload: vertices, faces, free mask, then the arrays."""
    vertices_np, faces_np, free_np = _sphere_region()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    free_wp = wp.array(free_np, dtype=wp.bool, device=device)
    return vertices_np, faces_np, free_np, vertices_wp, faces_wp, free_wp


@pytest.mark.parametrize("multigrid", [False, True], ids=["polynomial", "multigrid"])
@pytest.mark.parity("smooth_region_fixed_rim", "meshlib")
def test_smooth_region_fixed_rim_matches_meshlib(
    device: str, multigrid: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    Class A on the positions: ``positionVertsSmoothlySharpBd`` solves the same system, directly.

    The rim is pinned on both sides and the free set is identical, so the two solve the same
    Dirichlet problem and agree to ``1e-5`` element-wise even though meshlib factorizes where this
    iterates -- a solve to a fixpoint has one answer, which is what makes this Class A rather than a
    displacement bound.

    The fixed half is asserted exactly (``array_equal``, not ``allclose``): a solver that moved a
    pinned vertex by a hair would still pass the tolerance on the free set. Not a library
    comparison, on the same answer: the unit-weight umbrella residual
    ``deg(v) * p_v - sum_neighbors p_d`` vanishes at every free vertex.

    Run under both preconditioners: lowering the free-vertex gates makes this small region take the
    V-cycle large regions take.
    """
    if multigrid:
        _force_fixed_rim_multigrid(monkeypatch)
    vertices_np, faces_np, free_np, v_wp, f_wp, free_wp = _sphere_region_wp(device)

    result_wp = od.smoothing.smooth_region_fixed_rim(v_wp, f_wp, free_wp)

    mesh_ml = numpy_to_meshlib(vertices_np, faces_np)
    params_ml = mm.PositionVertsSmoothlyParams()
    params_ml.region = mn.vertBitSetFromBools(cast("Buffer", free_np))
    mm.positionVertsSmoothlySharpBd(mesh_ml, params_ml)
    verts_ml = mn.getNumpyVerts(mesh_ml)

    assert np.allclose(result_wp.numpy(), verts_ml, rtol=1e-5, atol=1e-5)
    assert np.array_equal(result_wp.numpy()[~free_np], v_wp.numpy()[~free_np])

    result_np = result_wp.numpy()
    # Umbrella (unit-weight) residual: deg(v) * p_v - sum_neighbors p_d == 0 for every free vertex.
    adjacency: dict[int, set[int]] = {}
    for tri in faces_np:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            adjacency.setdefault(int(a), set()).add(int(b))
            adjacency.setdefault(int(b), set()).add(int(a))
    max_residual = 0.0
    for v in np.flatnonzero(free_np):
        neighbors = list(adjacency[int(v)])
        residual = len(neighbors) * result_np[v] - result_np[neighbors].sum(axis=0)
        max_residual = max(max_residual, float(np.linalg.norm(residual)))
    assert max_residual < 1e-4


def _force_fixed_rim_multigrid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``smooth_region_fixed_rim`` precondition every region with the V-cycle."""
    monkeypatch.setattr(od.smoothing, "_FIXED_RIM_MULTIGRID_FROM_CUDA", 0)
    monkeypatch.setattr(od.smoothing, "_FIXED_RIM_MULTIGRID_FROM_CPU", 0)


@pytest.mark.parametrize("multigrid", [False, True], ids=["polynomial", "multigrid"])
@pytest.mark.parametrize("stabilizer", [0.0, 0.5])
def test_smooth_region_fixed_rim_leaves_an_unanchored_fragment_in_place(
    device: str, stabilizer: float, multigrid: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: no reference places a free component that touches no fixed vertex.

    ``smooth_region``'s fragment test below, for the fixed-rim solve: a bumpy grid with a fixed
    rim beside a wholly free grid and a faceless free vertex. Unstabilized, the fragment's
    umbrella rows are singular on it, and the solve pulled it onto one point (on dragon's top
    quarter by z, 79 such islands; MeshLib's ``positionVertsSmoothlySharpBd`` collapses them too,
    and moves them); it must come back where it was, and the anchored grid solve as it does alone.
    A stabilizer places the fragment, which must then move. Under the V-cycle too, which the
    unpinned singular block kept from converging.
    """
    if multigrid:
        _force_fixed_rim_multigrid(monkeypatch)
    bumpy_np, faces_np, interior_np, vertices_np, both_faces_np, free_np = (
        _grid_beside_a_free_fragment()
    )
    n_grid = bumpy_np.shape[0]

    both_wp = od.smoothing.smooth_region_fixed_rim(
        wp.array(vertices_np, dtype=wp.vec3, device=device),
        wp.array(both_faces_np, dtype=wp.int32, device=device),
        wp.array(free_np, dtype=wp.bool, device=device),
        stabilizer,
    ).numpy()
    alone_wp = od.smoothing.smooth_region_fixed_rim(
        wp.array(bumpy_np, dtype=wp.vec3, device=device),
        wp.array(faces_np, dtype=wp.int32, device=device),
        wp.array(interior_np, dtype=wp.bool, device=device),
        stabilizer,
    ).numpy()

    assert np.abs(alone_wp - bumpy_np).max() > 1e-2
    assert np.allclose(both_wp[:n_grid], alone_wp, rtol=1e-5, atol=1e-5)
    assert np.array_equal(both_wp[2 * n_grid :], vertices_np[2 * n_grid :])
    fragment_moved = np.abs(both_wp[n_grid : 2 * n_grid] - vertices_np[n_grid : 2 * n_grid]).max()
    if stabilizer == 0.0:
        assert fragment_moved == 0.0
    else:
        assert fragment_moved > 1e-3


def _grid_beside_a_free_fragment() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """
    Return a bumpy grid with a free interior, and that grid beside a wholly free one.

    ``(bumpy, faces, interior, vertices, both_faces, free)``: the bumpy ``6 x 6`` grid, its faces
    and its interior mask; then the bumpy grid, a scaled copy offset along x with random heights
    and one faceless vertex, their faces, and the mask freeing the first grid's interior and all of
    the rest.
    """
    grid_v, grid_f = od.creation.grid(count=(6, 6))
    grid_np = np.asarray(grid_v.numpy(), dtype=np.float32).reshape(-1, 3)
    faces_np = grid_f.numpy()
    rng = np.random.default_rng(7)
    bumpy_np = grid_np.copy()
    interior_np = np.asarray((np.abs(grid_np[:, :2]) < 0.45).all(axis=1), dtype=bool)
    bumpy_np[interior_np, 2] = rng.uniform(-0.2, 0.2, int(interior_np.sum()))
    fragment_np = grid_np * 0.3 + np.array([3.0, 0.0, 0.0], dtype=np.float32)
    fragment_np[:, 2] = rng.uniform(-0.1, 0.1, fragment_np.shape[0])
    n_grid = grid_np.shape[0]
    faceless_np = np.array([[5.0, 5.0, 5.0]], dtype=np.float32)
    vertices_np = np.concatenate([bumpy_np, fragment_np, faceless_np]).astype(np.float32)
    both_faces_np = np.concatenate([faces_np, faces_np + n_grid]).astype(np.int32)
    free_np = np.concatenate([interior_np, np.ones(n_grid + 1, dtype=bool)])
    return bumpy_np, faces_np, interior_np, vertices_np, both_faces_np, free_np


def _factor_from(monkeypatch: pytest.MonkeyPatch, n_free: int) -> list[int]:
    """Factor every region solve from ``n_free`` free vertices; returns the rows factored so far."""
    monkeypatch.setattr(od.smoothing, "_SMOOTH_REGION_FACTOR_FROM_CUDA", n_free)
    monkeypatch.setattr(od.smoothing, "_SMOOTH_REGION_FACTOR_FROM_CPU", n_free)
    rows: list[int] = []

    def factor(matrix: Any, coordinates: Any) -> od.cholesky.SparseCholesky:
        rows.append(int(matrix.nrow))
        return od.cholesky.sparse_cholesky(matrix, coordinates)

    monkeypatch.setattr(od.smoothing, "sparse_cholesky", factor)
    return rows


@pytest.mark.parametrize("edge_weights", ["cotan", "unit"])
@pytest.mark.parametrize("form", ["polynomial", "multigrid", "multigrid_chebyshev", "factored"])
@pytest.mark.parity("smooth_region", "meshlib")
def test_smooth_region_matches_meshlib(
    device: str, edge_weights: str, form: str, monkeypatch: pytest.MonkeyPatch
):
    """
    Class A on the positions, over both edge weightings: ``positionVertsSmoothly``'s two modes.

    Same reasoning as the fixed-rim test above, at ``1e-4``. Both weightings are run because each
    builds a different system rather than a differently-scaled one, and because the pairing of
    ``EdgeWeights.Cotan`` / ``EdgeWeights.Unit`` onto ordito's ``edge_weights`` is a claim about
    which discretization each name means -- the same kind of claim MeshLib settles for the vertex
    normals. ``VertexMass.Unit`` is passed explicitly for that reason: the mass matrix is the third
    axis, and ordito has no counterpart to its area-weighted setting.

    Parametrized over the preconditioner form too: a region this small takes the polynomial, and
    lowering the free-vertex gate makes it take the V-cycle form large regions take
    (here a one-level hierarchy, its dense coarse solve; ``tests/test_linalg.py`` covers two
    levels), at the sizes where the V-cycle is wrapped in a degree-3 Chebyshev iteration, and
    factored, as regions between the two are.
    """
    factored = _factor_from(monkeypatch, 0 if form == "factored" else 1 << 62)
    if form.startswith("multigrid"):
        monkeypatch.setattr(od.smoothing, "_SMOOTH_REGION_MULTIGRID_FROM", 0)
    if form == "multigrid_chebyshev":
        monkeypatch.setattr(od.smoothing, "_SMOOTH_REGION_CHEBYSHEV_FROM_COTAN", 0)
        monkeypatch.setattr(od.smoothing, "_SMOOTH_REGION_CHEBYSHEV_FROM_UNIT", 0)
    vertices_np, faces_np, free_np, v_wp, f_wp, free_wp = _sphere_region_wp(device)

    result_wp = od.smoothing.smooth_region(v_wp, f_wp, free_wp, edge_weights=edge_weights)
    assert factored == ([int(free_np.sum())] if form == "factored" else [])

    mesh_ml = numpy_to_meshlib(vertices_np, faces_np)
    ew_ml = mm.EdgeWeights.Cotan if edge_weights == "cotan" else mm.EdgeWeights.Unit
    mm.positionVertsSmoothly(
        mesh_ml, mn.vertBitSetFromBools(cast("Buffer", free_np)), ew_ml, mm.VertexMass.Unit
    )
    verts_ml = mn.getNumpyVerts(mesh_ml)

    assert np.allclose(result_wp.numpy(), verts_ml, rtol=1e-4, atol=1e-4)
    assert np.array_equal(result_wp.numpy()[~free_np], v_wp.numpy()[~free_np])


@pytest.mark.parametrize("edge_weights", ["cotan", "unit"])
@pytest.mark.parametrize("spokes", [40, 80])
@pytest.mark.parity("smooth_region", "meshlib")
def test_smooth_region_on_a_hub_matches_meshlib(
    device: str, edge_weights: str, spokes: int
) -> None:
    """
    Class A: ``positionVertsSmoothly`` on a region whose pole has 40 or 80 neighbours.

    The sphere region of the test above has valences of about six; a hole fill's refined patch
    keeps fan hubs like this pole, whose normal-equation row spans its 2-ring and whose
    preconditioner row is ten times a typical one. At 80 spokes the pole's factor row passes
    ``conjugate_gradient.ONE_BLOCK_WARP_ROWS_FROM``, so the one-block solve's polynomial passes
    hand it to its warp on CUDA; at 40 they do not. Every vertex but the cap's outer two rings is
    free, and the answer must move them, so the comparison is not of the input.
    """
    assert (spokes + 1 >= int(kernel_cg.ONE_BLOCK_WARP_ROWS_FROM)) == (spokes == 80)
    vertices_np, faces_np = _hub_cap(spokes=spokes, rings=8, theta=1.0)
    vertices_np = vertices_np * np.random.default_rng(3).uniform(0.97, 1.03, (len(vertices_np), 1))
    vertices_np = vertices_np.astype(np.float32).astype(np.float64)
    free_np = np.arange(len(vertices_np)) < 1 + 6 * spokes
    v_wp, f_wp = numpy_to_warp(vertices_np, faces_np, device)
    free_wp = wp.array(free_np, dtype=wp.bool, device=device)

    result_wp = od.smoothing.smooth_region(v_wp, f_wp, free_wp, edge_weights=edge_weights)

    mesh_ml = numpy_to_meshlib(vertices_np, faces_np)
    ew_ml = mm.EdgeWeights.Cotan if edge_weights == "cotan" else mm.EdgeWeights.Unit
    mm.positionVertsSmoothly(
        mesh_ml, mn.vertBitSetFromBools(cast("Buffer", free_np)), ew_ml, mm.VertexMass.Unit
    )
    verts_ml = mn.getNumpyVerts(mesh_ml)

    assert np.abs(verts_ml[free_np] - vertices_np[free_np]).max() > 1e-3
    assert np.allclose(result_wp.numpy(), verts_ml, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("edge_weights", ["cotan", "unit"])
@pytest.mark.parametrize("form", ["polynomial", "multigrid", "factored"])
def test_smooth_region_leaves_an_unanchored_fragment_in_place(
    device: str, form: str, edge_weights: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: no reference places a free component that touches no fixed vertex.

    A bumpy grid whose interior is free sits beside a second, wholly free grid and one free vertex
    no face refers to. The second grid's umbrella rows fix its shape only up to a translation, so
    it must come back where it was, and the first must solve exactly as it does alone (the three
    are decoupled). Without the pinning the V-cycle form moved such a fragment by twice the dragon
    scan's diagonal, and its singular block stalled the cotangent solve; the polynomial moved it
    too, by less. The faceless vertex has an empty row, which a pinning that also wrote its
    right-hand side made inconsistent (every solve ran to its cap). Both preconditioner forms, the
    factored solve and both weightings are run.
    """
    factored = _factor_from(monkeypatch, 0 if form == "factored" else 1 << 62)
    if form == "multigrid":
        monkeypatch.setattr(od.smoothing, "_SMOOTH_REGION_MULTIGRID_FROM", 0)
    bumpy_np, faces_np, interior_np, vertices_np, both_faces_np, free_np = (
        _grid_beside_a_free_fragment()
    )
    n_grid = bumpy_np.shape[0]
    fragment_np, faceless_np = vertices_np[n_grid : 2 * n_grid], vertices_np[2 * n_grid :]

    both_wp = od.smoothing.smooth_region(
        wp.array(vertices_np, dtype=wp.vec3, device=device),
        wp.array(both_faces_np, dtype=wp.int32, device=device),
        wp.array(free_np, dtype=wp.bool, device=device),
        edge_weights,
    ).numpy()
    alone_wp = od.smoothing.smooth_region(
        wp.array(bumpy_np, dtype=wp.vec3, device=device),
        wp.array(faces_np, dtype=wp.int32, device=device),
        wp.array(interior_np, dtype=wp.bool, device=device),
        edge_weights,
    ).numpy()

    # Non-vacuity: the anchored grid did move.
    assert np.abs(alone_wp - bumpy_np).max() > 1e-2
    assert np.array_equal(both_wp[n_grid : 2 * n_grid], fragment_np)
    assert np.array_equal(both_wp[2 * n_grid :], faceless_np)
    assert np.allclose(both_wp[:n_grid], alone_wp, rtol=1e-5, atol=1e-5)
    assert len(factored) == (2 if form == "factored" else 0)


def test_smooth_region_iterates_where_the_factorization_is_refused(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: a region whose factor is over its budget gets the iteration's answer.

    The refusal is found after the system is built, in the factorization's own form, so the solve
    starts over; its answer must be the one a call that never tried gives, to the bit.
    """
    _, _, free_np, vertices, faces, free = _sphere_region_wp(device)
    tried = _factor_from(monkeypatch, 0)
    with monkeypatch.context() as budget:
        budget.setattr(od.cholesky, "CHOLESKY_MEMORY_BUDGET", 1)
        refused = od.smoothing.smooth_region(vertices, faces, free)
    assert tried == [int(free_np.sum())]
    _factor_from(monkeypatch, 1 << 62)
    iterated = od.smoothing.smooth_region(vertices, faces, free)
    assert np.array_equal(refused.numpy(), iterated.numpy())
    assert np.abs(iterated.numpy() - vertices.numpy()).max() > 1e-3


def test_smooth_region_v_cycle_operator_stiffens_a_band_along_the_rim(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: no reference builds this preconditioner; its operator is pinned.

    The V-cycle form hands ``squared_laplacian_preconditioner`` the free rows' Laplacian with its
    diagonal lifted by ``_SMOOTH_REGION_MULTIGRID_SHIFT / n_free`` everywhere and by
    ``_SMOOTH_REGION_RIM_UNIT``'s lead on the free vertices with a fixed neighbour, times its decay
    every ring inward for ``kernels/smoothing.RIM_RINGS`` rings, all in units of the row's weight
    sum ``D``, which
    goes along as the second argument. The rim lift changes only the iteration count, never the
    answer, so a solution comparison cannot see it: the operator is compared with a NumPy assembly
    of that definition, rings from a breadth-first search, on a grid (unit weights, so ``L`` is
    the graph Laplacian) with at least three rings, so a flat lift, a lift on one ring or none
    fails.
    """
    monkeypatch.setattr(od.smoothing, "_SMOOTH_REGION_MULTIGRID_FROM", 0)
    captured: dict[str, Any] = {}
    preconditioner = od.linalg.squared_laplacian_preconditioner

    def capture(laplacian: Any, weight_sums: Any, **kwargs: Any) -> Any:
        captured["laplacian"], captured["weight_sums"] = laplacian, weight_sums
        return preconditioner(laplacian, weight_sums, **kwargs)

    monkeypatch.setattr(od.linalg, "squared_laplacian_preconditioner", capture)
    grid_v, grid_f = od.creation.grid(count=(12, 12))
    vertices_np = np.asarray(grid_v.numpy(), dtype=np.float32).reshape(-1, 3)
    faces_np = grid_f.numpy().reshape(-1, 3)
    free_np = np.asarray((np.abs(vertices_np[:, :2]) < 0.4).all(axis=1), dtype=bool)
    od.smoothing.smooth_region(
        wp.array(vertices_np, dtype=wp.vec3, device=device),
        wp.array(faces_np.ravel(), dtype=wp.int32, device=device),
        wp.array(free_np, dtype=wp.bool, device=device),
        "unit",
    )

    n = vertices_np.shape[0]
    edges_np = np.unique(np.sort(faces_np[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    adjacency_np = sp.coo_matrix(
        (np.ones(edges_np.shape[0]), (edges_np[:, 0], edges_np[:, 1])), shape=(n, n)
    )
    adjacency_np = (adjacency_np + adjacency_np.T).tocsr()
    degree_np = np.asarray(adjacency_np.sum(axis=1)).ravel()
    free_index_np = np.flatnonzero(free_np)
    n_free = free_index_np.shape[0]
    free_adjacency_np = adjacency_np[free_index_np][:, free_index_np]
    ring_np = np.asarray(adjacency_np[free_index_np][:, ~free_np].sum(axis=1)).ravel() > 0
    distance_np = np.where(ring_np, 1, 0)
    for level in range(2, kernel_smoothing.RIM_RINGS + 1):
        beside_np = free_adjacency_np @ (distance_np == level - 1).astype(np.float64) > 0
        distance_np[beside_np & (distance_np == 0)] = level
    # Non-vacuity: several rings, and free vertices past the first.
    assert distance_np.max() >= 3
    assert 0 < int(ring_np.sum()) < n_free
    shift = od.smoothing._SMOOTH_REGION_MULTIGRID_SHIFT  # pyright: ignore[reportPrivateUsage]
    lead, decay = od.smoothing._SMOOTH_REGION_RIM_UNIT  # pyright: ignore[reportPrivateUsage]
    ring_lift_np = lead * decay ** (np.maximum(distance_np, 1) - 1)
    lift_np = shift / n_free + np.where(distance_np > 0, ring_lift_np, 0.0)
    sums_np = degree_np[free_index_np]
    reference_np = (sp.diags(sums_np * (1.0 + lift_np)) - free_adjacency_np).toarray()

    laplacian = captured["laplacian"]
    offsets_np = laplacian.offsets.numpy()
    stored = int(offsets_np[-1])
    laplacian_np = sp.csr_matrix(
        (laplacian.values.numpy().ravel()[:stored], laplacian.columns.numpy()[:stored], offsets_np),
        shape=(n_free, n_free),
    ).toarray()
    assert np.allclose(captured["weight_sums"].numpy(), sums_np, rtol=1e-12, atol=0.0)
    assert np.allclose(laplacian_np, reference_np, rtol=1e-12, atol=1e-12)


@pytest.mark.parity("smooth_region", "meshlib")
def test_smooth_region_cotan_off_mode_matches_meshlib(device: str) -> None:
    """
    Class A on the positions: the cotangent solve with the deterministic setting off.

    The off mode sums each edge's cotangents with ``float32`` atomics instead of the exact
    ``float64`` sum, a different kernel every other test skips (``tests/conftest.py`` turns the
    setting on); the answer must still be ``positionVertsSmoothly``'s, at the tolerance of
    ``test_smooth_region_matches_meshlib``.
    """
    vertices_np, faces_np, free_np, v_wp, f_wp, free_wp = _sphere_region_wp(device)
    with od.config.deterministic(False):
        result_wp = od.smoothing.smooth_region(v_wp, f_wp, free_wp, edge_weights="cotan")

    mesh_ml = numpy_to_meshlib(vertices_np, faces_np)
    mm.positionVertsSmoothly(
        mesh_ml,
        mn.vertBitSetFromBools(cast("Buffer", free_np)),
        mm.EdgeWeights.Cotan,
        mm.VertexMass.Unit,
    )
    verts_ml = mn.getNumpyVerts(mesh_ml)
    assert np.abs(verts_ml - vertices_np).max() > 1e-3  # the reference moved something
    assert np.allclose(result_wp.numpy(), verts_ml, rtol=1e-4, atol=1e-4)


def test_smooth_region_rejects_unknown_edge_weights_and_skips_a_faceless_mesh(device: str) -> None:
    """
    Not a library comparison: an unknown weighting is refused, and no faces means no system.

    With no faces no free vertex has an equation, so every position comes back exactly.
    """
    vertices_np, _faces_np, _free_np, v_wp, f_wp, free_wp = _sphere_region_wp(device)
    with pytest.raises(ValueError, match="edge_weights must be 'unit' or 'cotan', got 'mean'"):
        od.smoothing.smooth_region(v_wp, f_wp, free_wp, edge_weights="mean")
    no_faces = warp_empty(0, wp.int32, device)
    result_np = od.smoothing.smooth_region(v_wp, no_faces, free_wp).numpy()
    assert np.array_equal(result_np, vertices_np.astype(np.float32))


def test_smooth_region_refuses_normal_equations_past_int32(device: str) -> None:
    """
    Not a library comparison: a region whose product has more terms than ``int32`` addresses.

    Each rim vertex of a 40 960-section cone neighbours both hubs and gathers their whole rows,
    about ``2 * 40 960**2`` terms, so the term scan wraps. Unguarded, the wrapped total sized the
    term buffers short and the row kernel wrote past them (CUDA error 700; an out-of-bounds
    assertion in CPU debug mode); a cone of 64 sections still smooths.
    """
    for sections, raises in ((40_960, True), (64, False)):
        cone = tm.creation.cone(radius=1.0, height=1.0, sections=sections)
        v_wp, f_wp = numpy_to_warp(cone.vertices, cone.faces, device)
        free_np = np.arange(cone.vertices.shape[0]) % 7 != 0
        free_wp = wp.array(free_np, dtype=wp.bool, device=device)
        if raises:
            with pytest.raises(ValueError, match="int32"):
                od.smoothing.smooth_region(v_wp, f_wp, free_wp)
        else:
            assert np.isfinite(od.smoothing.smooth_region(v_wp, f_wp, free_wp).numpy()).all()


def test_smooth_region_is_reproducible_on_non_manifold_edges(device: str) -> None:
    """
    Not a parity assert: under the deterministic setting repeated cotangent solves agree exactly.

    Each face's first edge gets two fins, so the edges carry four to six faces' cotangents. The
    off mode sums them in ``float32`` with atomics, exact only for the two adds of a manifold edge,
    and 30 CUDA calls gave 8 distinct results (the largest group 17); the deterministic mode sums
    them exactly in ``float64`` and narrows once, so the commit order changes no bit.
    """
    vertices_np, faces_np = sphere_irregular_arrays()
    faces_np = np.asarray(faces_np)
    rng = np.random.default_rng(0)
    apex_np = (vertices_np[faces_np[:, 0]] + vertices_np[faces_np[:, 1]]) / 2.0
    apex_np = apex_np + rng.normal(size=apex_np.shape) * 0.05
    apex_ids_np = vertices_np.shape[0] + np.arange(faces_np.shape[0])
    fins_np = np.vstack(
        [
            np.column_stack([faces_np[:, 0], faces_np[:, 1], apex_ids_np]),
            np.column_stack([faces_np[:, 1], faces_np[:, 0], apex_ids_np]),
        ]
    )
    all_vertices_np = np.vstack([vertices_np, apex_np])
    all_faces_np = np.vstack([faces_np, fins_np])
    vertices_wp, faces_wp = numpy_to_warp(all_vertices_np, all_faces_np, device)
    assert not od.validation.edge_manifold_mask(faces_wp).numpy().all()  # non-vacuity
    free_np = np.zeros(all_vertices_np.shape[0], dtype=bool)
    free_np[: vertices_np.shape[0] // 2] = True
    free_wp = wp.array(free_np, dtype=wp.bool, device=device)

    smoothed_np = od.smoothing.smooth_region(vertices_wp, faces_wp, free_wp).numpy()
    assert not np.array_equal(smoothed_np, all_vertices_np.astype(np.float32))  # it moved
    for _ in range(7):
        again_np = od.smoothing.smooth_region(vertices_wp, faces_wp, free_wp).numpy()
        assert np.array_equal(again_np, smoothed_np)


@pytest.mark.parametrize("place", ["front", "middle", "tail", "scattered"])
@pytest.mark.parametrize("solve", ["fixed_rim", "unit", "cotan"])
def test_smooth_region_in_a_piece_matches_the_whole_mesh(
    device: str, monkeypatch: pytest.MonkeyPatch, solve: str, place: str
) -> None:
    """
    Ordito against ordito: a small region solved in a piece of its mesh gives the mesh's result.

    A large mesh is solved over the faces about its free vertices alone
    (``smoothing._region_piece``). With that size gate lowered, the call with it out of reach is the
    oracle. A piece of one ring less leaves the rows beside the region short of faces. A free vertex
    no face names, off the piece, keeps its place.
    """
    vertices_np, faces_np = _bumpy_sphere_np()
    vertices_np = np.vstack([vertices_np, [[3.0, 2.0, 1.0]]])
    vertices, faces = numpy_to_warp(vertices_np, faces_np, device)
    n = vertices.size - 1
    free_np = np.zeros(vertices.size, dtype=bool)
    if place == "scattered":
        free_np[np.random.default_rng(3).permutation(n)[:20]] = True
    else:
        start = {"front": 0, "middle": n // 2, "tail": n - 30}[place]
        free_np[start : start + 30] = True
    free_np[n] = True
    free = wp.array(free_np, dtype=wp.bool, device=device)

    def solved(from_faces: int) -> npt.NDArray[np.float32]:
        monkeypatch.setattr(od.smoothing, "_REGION_PIECE_FROM_FACES_CUDA", from_faces)
        monkeypatch.setattr(od.smoothing, "_REGION_PIECE_FROM_FACES_CPU", from_faces)
        if solve == "fixed_rim":
            return od.smoothing.smooth_region_fixed_rim(vertices, faces, free).numpy()
        return od.smoothing.smooth_region(vertices, faces, free, edge_weights=solve).numpy()

    whole_np = solved(1 << 62)
    cut_piece = od.smoothing.mesh_piece
    cuts: list[bool] = []

    def recording(*args: Any) -> Any:
        piece = cut_piece(*args)
        cuts.append(piece is not None)
        return piece

    monkeypatch.setattr(od.smoothing, "mesh_piece", recording)
    piece_np = solved(0)
    assert cuts[0]
    assert np.abs(whole_np - vertices.numpy())[free_np][:-1].max(axis=1).min() > 1e-4
    assert np.array_equal(whole_np[~free_np], vertices.numpy()[~free_np])
    assert np.array_equal(piece_np, whole_np)


def _bumpy_sphere_np() -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    """Return a sphere of 20 480 faces with a tenth of an edge of noise."""
    vertices_np, faces_np = (
        array.numpy() for array in od.creation.icosphere(subdivisions=5, device="cpu")
    )
    noise_np = np.random.default_rng(5).normal(scale=0.004, size=vertices_np.shape)
    return vertices_np + noise_np, faces_np.reshape(-1, 3)


def test_smooth_region_empty_region(device: str):
    vertices_np, _faces_np, _free_np, v_wp, f_wp, _free_wp = _sphere_region_wp(device)
    empty = wp.zeros(len(vertices_np), dtype=wp.bool, device=device)
    result = od.smoothing.smooth_region_fixed_rim(v_wp, f_wp, empty)
    assert np.array_equal(result.numpy(), v_wp.numpy())


@pytest.mark.parametrize(
    "smoother", [od.smoothing.smooth_region, od.smoothing.smooth_region_fixed_rim]
)
def test_region_smoothers_edges_change_no_answer(
    device: str, smoother: Callable[..., wp.array[wp.vec3]]
) -> None:
    """Ordito against ordito: the ``edges_unique`` pair only spares the edge sort."""
    _vertices_np, _faces_np, _free_np, v_wp, f_wp, free_wp = _sphere_region_wp(device)
    mesh = od.Trimesh(v_wp, f_wp)
    plain_np = smoother(v_wp, f_wp, free_wp).numpy()
    given_np = smoother(
        v_wp, f_wp, free_wp, unique_edges=mesh.edges_unique, inverse=mesh.edges_unique_inverse
    ).numpy()
    assert not np.array_equal(plain_np, v_wp.numpy())
    assert np.array_equal(given_np, plain_np)


@pytest.mark.parametrize(
    "smoother", [od.smoothing.smooth_region, od.smoothing.smooth_region_fixed_rim]
)
def test_region_smoothers_leave_an_unreferenced_free_vertex_where_it_is(
    device: str, smoother: Callable[..., wp.array[wp.vec3]]
) -> None:
    """
    An unreferenced vertex has no smoothing equation, so it must not move.

    Not a library comparison: every reference here drops unreferenced vertices on import
    (``meshFromFacesVerts`` sizes by ``F.max() + 1``, ``load_array`` deletes them), so none can be
    asked what happens to one -- which is exactly why this went unnoticed. The invariant is the
    contract instead, and it excludes the failure mode it was written for: both solvers take the
    free vertices' *new* positions as unknowns, and a vertex touched by no face contributes no row
    to the system, so conjugate gradient never writes its entry. Seeded from ``wp.zeros`` that
    entry stays zero and the vertex is silently teleported to the origin -- measured at 7 of
    ``bunny_decimated``'s free vertices and **297 of ``bunny``'s 1 113**, up to 60 % of the
    bounding-box diagonal away. Seeding from the current positions leaves it alone.

    The referenced vertices are asserted to have *moved*, so a smoother that returned its input
    unchanged could not pass this.
    """
    vertices_np, faces_np, free_np = _sphere_region()
    # One vertex no face refers to, placed inside the free region and well away from the origin.
    stray_np = np.array([[3.0, 4.0, 5.0]])
    vertices_np = np.vstack([vertices_np, stray_np])
    free_np = np.append(free_np, True)
    stray = len(vertices_np) - 1

    v_wp = points_to_warp(vertices_np, device)
    f_wp = wp.array(faces_np.reshape(-1), dtype=wp.int32, device=device)
    free_wp = wp.array(free_np, dtype=wp.bool, device=device)
    smoothed_np = smoother(v_wp, f_wp, free_wp).numpy()

    assert np.allclose(smoothed_np[stray], stray_np[0], rtol=1e-5, atol=1e-5)
    moved_np = np.linalg.norm(smoothed_np[:stray] - vertices_np[:stray], axis=1)
    assert moved_np[free_np[:stray]].max() > 1e-4


@pytest.mark.parametrize(
    ("smoother", "edge_weights"),
    [
        (od.smoothing.smooth_region_fixed_rim, None),
        (od.smoothing.smooth_region, "unit"),
        (od.smoothing.smooth_region, "cotan"),
    ],
)
def test_region_smoothers_ignore_a_face_repeating_a_vertex(
    device: str, smoother: Callable[..., wp.array[wp.vec3]], edge_weights: str | None
) -> None:
    """
    A face ``(a, a, b)`` adds no neighbour: the region solves answer as if it were absent.

    Not a library comparison: every reference here either rejects a repeated-index face or cleans
    it away on import, so none can be asked. The invariant is the contract the region solves' row
    walks are built on -- a vertex's neighbours are the other endpoints of its unique edges, and the
    self-loop ``(a, a)`` such a face contributes is no neighbour (it would put a second entry in the
    diagonal's column). ``(a, b)`` is an edge of the mesh already, so the answer must not move.
    """
    vertices_np, faces_np, free_np, v_wp, _faces_wp, free_wp = _sphere_region_wp(device)
    a, b = (int(x) for x in faces_np[np.flatnonzero(free_np[faces_np].all(axis=1))[0], :2])
    degenerate_np = np.vstack([faces_np, [a, a, b]])
    kwargs = {} if edge_weights is None else {"edge_weights": edge_weights}

    def smooth(faces: np.ndarray) -> np.ndarray:
        f_wp = wp.array(faces.reshape(-1).astype(np.int32), dtype=wp.int32, device=device)
        return smoother(v_wp, f_wp, free_wp, **kwargs).numpy()

    clean_np = smooth(faces_np)
    assert np.linalg.norm(clean_np - vertices_np, axis=1).max() > 1e-4
    assert np.allclose(smooth(degenerate_np), clean_np, rtol=1e-5, atol=1e-5)


def _patch_to_refine(device: str):
    """Hole an icosphere, fill it, and mark the fill as the patch, with the pre-fill counts."""
    sphere_tm = tm.creation.icosphere(subdivisions=2, radius=1.0)
    centers_np = sphere_tm.triangles_center
    keep_np = np.ones(sphere_tm.faces.shape[0], dtype=bool)
    keep_np[np.argsort(-centers_np[:, 2])[:6]] = False
    holed_tm = tm.Trimesh(sphere_tm.vertices, sphere_tm.faces[keep_np], process=False)
    holed_tm.remove_unreferenced_vertices()
    vertices_wp, faces_wp = numpy_to_warp(holed_tm.vertices, holed_tm.faces, device)

    n_vertices_before = vertices_wp.size
    n_faces_before = faces_wp.size // 3
    filled_wp = od.holes.fill_min_weight(vertices_wp, faces_wp)
    n_faces_after = filled_wp.size // 3
    patch_wp = od.array.indices_to_mask(
        wp.array(
            np.arange(n_faces_before, n_faces_after, dtype=np.int32), dtype=wp.int32, device=device
        ),
        n_faces_after,
        device=device,
    )
    return vertices_wp, filled_wp, patch_wp, n_vertices_before


def test_refine_and_smooth_region_without_curvature_is_just_the_subdivision(device: str) -> None:
    """
    Class A: ``smooth_curvature=False`` returns the longest-first subdivision bit for bit.

    That early return is the branch its two callers take when smoothing is off, so the claim worth
    pinning is that nothing else happens on the way -- all three returns compare equal with
    ``np.array_equal``, not a tolerance.
    """
    vertices_wp, faces_wp, patch_wp, n_vertices_before = _patch_to_refine(device)
    max_edge = float(od.edges.mean_edge_length(vertices_wp, faces_wp)) * 0.6

    refined_wp, refined_faces_wp, refined_patch_wp = od.smoothing.refine_and_smooth_region(
        vertices_wp,
        faces_wp,
        n_vertices_before,
        patch_wp,
        max_edge=max_edge,
        smooth_curvature=False,
        **_REFINE_KWARGS,
    )
    subdivided_wp, subdivided_faces_wp, subdivided_patch_wp = od.remesh.subdivide_region_to_size(
        vertices_wp,
        faces_wp,
        patch_wp,
        max_edge=max_edge,
        max_splits=3,
        max_angle_change=0.5,
        longest_first=True,
    )

    assert refined_wp.size > n_vertices_before
    assert np.array_equal(refined_wp.numpy(), subdivided_wp.numpy())
    assert np.array_equal(refined_faces_wp.numpy(), subdivided_faces_wp.numpy())
    assert np.array_equal(refined_patch_wp.numpy(), subdivided_patch_wp.numpy())


def test_refine_and_smooth_region_moves_only_the_vertices_subdivision_added(device: str) -> None:
    """
    With curvature smoothing on, every new interior vertex moves and no pre-existing one does.

    That is the whole contract of the ``n_vertices_before`` argument: the free set is the tail
    subdivision appended, minus the mesh boundary. Measured on this patch -- 3 new vertices, all
    three displaced (max 0.034), and the 161 pre-existing ones displaced by **exactly 0.0**.
    """
    vertices_wp, faces_wp, patch_wp, n_vertices_before = _patch_to_refine(device)
    max_edge = float(od.edges.mean_edge_length(vertices_wp, faces_wp)) * 0.6

    smoothed_wp, smoothed_faces_wp, _patch_wp = od.smoothing.refine_and_smooth_region(
        vertices_wp,
        faces_wp,
        n_vertices_before,
        patch_wp,
        max_edge=max_edge,
        smooth_curvature=True,
        **_REFINE_KWARGS,
    )
    subdivided_wp, subdivided_faces_wp, _subdivided_patch_wp = od.remesh.subdivide_region_to_size(
        vertices_wp,
        faces_wp,
        patch_wp,
        max_edge=max_edge,
        max_splits=3,
        max_angle_change=0.5,
        longest_first=True,
    )

    # Smoothing moves positions only: the connectivity is the subdivision's.
    assert np.array_equal(smoothed_faces_wp.numpy(), subdivided_faces_wp.numpy())
    displacement_np = np.abs(smoothed_wp.numpy() - subdivided_wp.numpy()).max(axis=1)
    assert displacement_np.size > n_vertices_before
    assert np.array_equal(
        displacement_np[:n_vertices_before],
        np.zeros(n_vertices_before, dtype=displacement_np.dtype),
    )
    assert np.all(displacement_np[n_vertices_before:] > 1e-9)


@pytest.mark.parametrize("refine", ["max_edge", "density"])
@pytest.mark.parametrize("place", ["front", "middle", "tail"])
def test_refine_and_smooth_region_in_a_piece_matches_the_whole_mesh(
    device: str, monkeypatch: pytest.MonkeyPatch, refine: Literal["max_edge", "density"], place: str
) -> None:
    """
    Ordito against ordito: a small patch smoothed in a piece of its mesh gives the mesh's result.

    ``test_smooth_region_in_a_piece_matches_the_whole_mesh``' oracle, for the vertices a refinement
    appends: a cap cut off and filled again. One face of the fill is missing, so the patch has a rim
    of the mesh in it, whose new vertices stay.
    """
    vertices_np, faces_np = _bumpy_sphere_np()
    faces_np = faces_np[vertices_np[faces_np, 2].mean(axis=1) < 0.97]
    vertices, faces = numpy_to_warp(vertices_np, faces_np, device)
    filled_np = od.holes.fill_min_weight(vertices, faces).numpy().reshape(-1, 3)
    patch_np = np.arange(filled_np.shape[0]) >= faces_np.shape[0]
    assert 30 < patch_np.sum() < 200
    kept_np = np.delete(np.arange(patch_np.size), faces_np.shape[0] + 3)
    turn = {"front": patch_np.sum() - 1, "middle": patch_np.size // 2, "tail": 0}[place]
    kept_np = np.roll(kept_np, turn)
    vertices, faces = numpy_to_warp(vertices_np, filled_np[kept_np], device)
    patch = wp.array(patch_np[kept_np], dtype=wp.bool, device=device)
    max_edge = 2.0 * float(od.edges.mean_unique_edge_length(vertices, faces))

    def finished(from_faces: int) -> list[npt.NDArray[Any]]:
        monkeypatch.setattr(od.smoothing, "_REGION_PIECE_FROM_FACES_CUDA", from_faces)
        monkeypatch.setattr(od.smoothing, "_REGION_PIECE_FROM_FACES_CPU", from_faces)
        monkeypatch.setattr(od.smoothing, "_REFINED_REGION_PIECE_FROM_FACES_CPU", from_faces)
        kwargs: dict[str, Any] = {**_REFINE_KWARGS, "max_edge_splits": 100}
        return [
            array.numpy()
            for array in od.smoothing.refine_and_smooth_region(
                vertices,
                faces,
                vertices.size,
                patch,
                max_edge=max_edge,
                smooth_curvature=True,
                refine=refine,
                **kwargs,
            )
        ]

    whole = finished(1 << 62)
    assert whole[0].shape[0] > vertices.size + 20
    for piece_np, whole_np in zip(finished(0), whole, strict=True):
        assert np.array_equal(piece_np, whole_np)


def test_refine_and_smooth_region_reports_provenance(device: str) -> None:
    """
    Not a library comparison: the refinement's provenance, carried through the smoothing.

    Without smoothing the input positions carried through it are the output's (each inserted
    vertex interpolates the edge it split); with smoothing the inserted vertices move off that
    interpolation and the input's own vertices stay where they were, which is what the carried
    positions show. Asking for the provenance does not change the answer.
    """
    vertices_wp, faces_wp, patch_wp, n_vertices_before = _patch_to_refine(device)
    max_edge = float(od.edges.mean_edge_length(vertices_wp, faces_wp)) * 0.6
    for smooth in (False, True):
        plain = od.smoothing.refine_and_smooth_region(
            vertices_wp,
            faces_wp,
            n_vertices_before,
            patch_wp,
            max_edge=max_edge,
            smooth_curvature=smooth,
            **_REFINE_KWARGS,
        )
        new_vertices_wp, new_faces_wp, _patch, provenance = od.smoothing.refine_and_smooth_region(
            vertices_wp,
            faces_wp,
            n_vertices_before,
            patch_wp,
            max_edge=max_edge,
            smooth_curvature=smooth,
            return_provenance=True,
            **_REFINE_KWARGS,
        )
        assert new_vertices_wp.size > vertices_wp.size
        assert np.array_equal(new_vertices_wp.numpy(), plain[0].numpy())
        assert np.array_equal(new_faces_wp.numpy(), plain[1].numpy())
        assert_provenance_describes(
            provenance,
            vertices_wp,
            faces_wp,
            new_vertices_wp,
            new_faces_wp,
            positions_reproduce=not smooth,
            # The splits' flips leave faces in the slots of the ones they replace.
            faces_inside_sources=False,
        )
        carried_np = provenance.vertex_values(vertices_wp).numpy()
        assert np.allclose(carried_np[:n_vertices_before], vertices_wp.numpy())
        moved = np.abs(carried_np - new_vertices_wp.numpy()).max(axis=1)[n_vertices_before:]
        assert (moved > 1e-9).any() == smooth


def test_refine_and_smooth_region_natural_smoothing_stays_near_the_seam(device: str) -> None:
    """
    Not a library comparison: no reference exposes this finisher, so its contract is the oracle.

    ``natural_smooth`` re-solves a band around the patch's seam (5 rings out, 2 back) on top of the
    rim-pinned and boundary-smoothing solves. Its contract: connectivity is the subdivision's, some
    pre-existing vertices near the seam move (the band reaches past the new ones), and every vertex
    more than 5 rings from a seam vertex keeps its subdivided position bit for bit.
    """
    vertices_wp, faces_wp, patch_wp, n_vertices_before = _patch_to_refine(device)
    max_edge = float(od.edges.mean_edge_length(vertices_wp, faces_wp)) * 0.6
    smoothed_wp, smoothed_faces_wp, _patch = od.smoothing.refine_and_smooth_region(
        vertices_wp,
        faces_wp,
        n_vertices_before,
        patch_wp,
        max_edge=max_edge,
        max_edge_splits=3,
        max_angle_change_after_flip=0.5,
        smooth_curvature=True,
        smooth_boundary=True,
        natural_smooth=True,
        edge_weights="cotan",
    )
    subdivided_wp, subdivided_faces_wp, subdivided_patch_wp = od.remesh.subdivide_region_to_size(
        vertices_wp,
        faces_wp,
        patch_wp,
        max_edge=max_edge,
        max_splits=3,
        max_angle_change=0.5,
        longest_first=True,
    )
    faces_np = subdivided_faces_wp.numpy().reshape(-1, 3)
    assert np.array_equal(smoothed_faces_wp.numpy().reshape(-1, 3), faces_np)

    patch_np = subdivided_patch_wp.numpy()
    n_vertices = subdivided_wp.size
    seam_np = np.zeros(n_vertices, dtype=bool)
    seam_np[np.intersect1d(faces_np[patch_np].ravel(), faces_np[~patch_np].ravel())] = True
    band_np = seam_np.copy()
    for _ in range(5):
        band_np[faces_np[band_np[faces_np].any(axis=1)].ravel()] = True
    assert not band_np.all()  # the band leaves part of the sphere out

    smoothed_np = smoothed_wp.numpy()
    subdivided_np = subdivided_wp.numpy()
    assert np.array_equal(smoothed_np[~band_np], subdivided_np[~band_np])
    moved_np = np.abs(smoothed_np - subdivided_np).max(axis=1) > 1e-6
    assert moved_np[:n_vertices_before].any()
    assert np.isfinite(smoothed_np).all()


def test_refine_and_smooth_region_by_density_keeps_the_density_refinement(device: str) -> None:
    """
    Class A: ``refine="density"`` connectivity is ``refine_region_to_density``'s, bit for bit.

    The smoothing passes move positions only, so the faces and the patch mask must be exactly the
    density refinement's; an unknown ``refine`` is refused by name.
    """
    vertices_wp, faces_wp, patch_wp, n_vertices_before = _patch_to_refine(device)
    refined_wp, refined_faces_wp, refined_patch_wp = od.smoothing.refine_and_smooth_region(
        vertices_wp,
        faces_wp,
        n_vertices_before,
        patch_wp,
        max_edge=1.0,
        smooth_curvature=True,
        refine="density",
        **_REFINE_KWARGS,
    )
    density_wp, density_faces_wp, density_patch_wp = od.remesh.refine_region_to_density(
        vertices_wp, faces_wp, patch_wp, max_angle_change=0.5
    )
    assert refined_wp.size == density_wp.size
    assert np.array_equal(refined_faces_wp.numpy(), density_faces_wp.numpy())
    assert np.array_equal(refined_patch_wp.numpy(), density_patch_wp.numpy())

    # The density refinement's provenance, carried through the smoothing: the same answer, and
    # the input's own vertices carried to where they were.
    traced_wp, traced_faces_wp, _traced_patch_wp, provenance = (
        od.smoothing.refine_and_smooth_region(
            vertices_wp,
            faces_wp,
            n_vertices_before,
            patch_wp,
            max_edge=1.0,
            smooth_curvature=True,
            refine="density",
            return_provenance=True,
            **_REFINE_KWARGS,
        )
    )
    assert np.array_equal(traced_wp.numpy(), refined_wp.numpy())
    assert np.array_equal(traced_faces_wp.numpy(), refined_faces_wp.numpy())
    assert_provenance_describes(
        provenance,
        vertices_wp,
        faces_wp,
        traced_wp,
        traced_faces_wp,
        positions_reproduce=False,
        faces_inside_sources=False,
    )

    with pytest.raises(ValueError, match="unknown refine 'area'"):
        od.smoothing.refine_and_smooth_region(
            vertices_wp,
            faces_wp,
            n_vertices_before,
            patch_wp,
            max_edge=1.0,
            smooth_curvature=True,
            refine=cast("Literal['max_edge', 'density']", "area"),
            **_REFINE_KWARGS,
        )


# ---------------------------------------------------------------------------
# Scalar-field filters vs pymeshlab (apply_scalar_smoothing / _saturation_per_vertex)
# ---------------------------------------------------------------------------


@pytest.mark.parity("smooth_region_boundary", "meshlib")
@pytest.mark.parametrize("subdivisions", [3, 4])
def test_smooth_region_boundary_matches_meshlib(device: str, subdivisions: int) -> None:
    """
    Class C against ``smoothRegionBoundary``: identical moved sets, agreeing rim curves.

    Class C rather than A because the two are not the same algorithm end to end. Both pin a field
    to -1 on the region and +1 outside, solve its harmonic interpolation over the band that touches
    both, and slide those vertices onto the zero level set -- but meshlib first **flips** the band's
    interior edges to improve the configuration, which changes the connectivity and therefore the
    level set. This port deliberately does not (it promises the face buffer back untouched), so the
    positions cannot match element-wise.

    What does match, and is asserted: the set of vertices that move is **exactly equal** (44 of 642
    at ``subdivisions=3``, 112 of 2 562 at 4), the rim's total length agrees within 1 % (6.073
    against 6.107, and 6.024 against 6.049), the per-vertex displacement magnitudes correlate at
    **0.984-0.987**, and the largest position disagreement is **0.0052 / 0.0049** against
    reference displacements reaching **0.036 / 0.050** (identical on both devices). The bounds are
    3x those: position 0.016, correlation 0.95, sphere distance 0.0065. Mutation probe: a filter
    that moves nothing scores the whole displacement, 0.036 / 0.050, on the position bound (2.3x /
    3.1x past it) besides failing the moved-set equality. The bug class excluded is a band that
    slides the wrong way or off the surface: both sides keep every moved vertex within **0.0021**
    of the unit sphere, which a projection onto the wrong level set would not.

    The invariant asserted alongside is the function's actual purpose and no comparison implies it:
    the rim gets **shorter**. Two mesh resolutions because the level set is a property of the
    surface, not of the triangulation, so the claim has to survive refining it.

    !!! note "The divergence is real on a ragged selection"
        Where the region is speckled with isolated single-face islands on a *coarse* mesh, meshlib's
        edge flips are doing most of the work and this port's rim can end up slightly longer than
        the input (measured 40.32 against meshlib's 38.86 on a 15 %-speckled ``icosphere(3)``,
        against an input of 39.46). Refining the mesh removes the gap. The fixtures here are a
        clean threshold selection, which is the case the function is for.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    vertices_np = np.asarray(mesh_tm.vertices)
    faces_np = np.asarray(mesh_tm.faces)
    region_np = vertices_np[faces_np].mean(axis=1)[:, 2] > 0.3
    assert 0 < int(region_np.sum()) < len(faces_np)  # non-vacuity: a real region with a rim
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.ravel(), device)
    region_wp = wp.array(region_np, dtype=wp.bool, device=device)

    smoothed_wp = od.smoothing.smooth_region_boundary(vertices_wp, faces_wp, region_wp, 4)
    smoothed_np = smoothed_wp.numpy()

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    region_ml = mm.FaceBitSet(numpy_to_meshlib_bitset(region_np))
    region_ml.resize(len(faces_np))
    before_ml = cast(npt.NDArray[np.float64], mn.toNumpyArray(mesh_ml.points)).copy()
    mm.smoothRegionBoundary(mesh_ml, region_ml, 4)
    smoothed_ml = cast(npt.NDArray[np.float64], mn.toNumpyArray(mesh_ml.points))

    moved_wp = np.linalg.norm(smoothed_np - vertices_wp.numpy(), axis=1) > 1e-6
    moved_ml = np.linalg.norm(smoothed_ml - before_ml, axis=1) > 1e-6
    assert int(moved_ml.sum()) > 0  # non-vacuity: the reference did something
    assert np.array_equal(moved_wp, moved_ml)
    assert np.abs(smoothed_np - smoothed_ml).max() < 0.016
    displacement_wp = np.linalg.norm(smoothed_np - vertices_np, axis=1)[moved_wp]
    displacement_ml = np.linalg.norm(smoothed_ml - before_ml, axis=1)[moved_wp]
    assert np.corrcoef(displacement_wp, displacement_ml)[0, 1] > 0.95

    rim_np = od.selection.region_boundary_edges(faces_wp, region_wp).numpy()

    def rim_length(points_np: np.ndarray) -> float:
        return float(
            np.linalg.norm(points_np[rim_np[:, 0]] - points_np[rim_np[:, 1]], axis=1).sum()
        )

    start = rim_length(vertices_np)
    assert rim_length(smoothed_np) < start
    assert abs(rim_length(smoothed_np) - rim_length(smoothed_ml)) < 0.01 * start
    # Neither side lifted the band off the sphere it slid along.
    assert np.abs(np.linalg.norm(smoothed_np[moved_wp], axis=1) - 1.0).max() < 0.0065
    assert np.abs(np.linalg.norm(smoothed_ml[moved_ml], axis=1) - 1.0).max() < 0.0065


# A region below a tilted plane, whose staircase rim leaves band edges to flip at every
# resolution, and the same region speckled with single faces, where the flips do most of the work.
# Five subdivisions pass ``_serial_mesh._MIN_CORNER_BUILD``, from which a CUDA call hands the host
# only the faces around the rim.
@pytest.mark.parity("smooth_region_boundary_meshlib", "meshlib")
@pytest.mark.parametrize("subdivisions", [3, 4, 5])
@pytest.mark.parametrize("iterations", [1, 4])
@pytest.mark.parametrize("speckled", [False, True])
def test_smooth_region_boundary_meshlib_method_matches_meshlib(
    device: str, subdivisions: int, iterations: int, speckled: bool
) -> None:
    """
    Class A against ``smoothRegionBoundary``: the same faces, slot for slot, and positions.

    ``method="meshlib"`` flips the band's edges as that library does before the passes, then
    solves the field's least-squares cotangent fit and slides each band vertex to its zero set, so
    the face buffers are equal row for row (a flip keeps its two faces' places) and the positions
    to rounding; the default method, which does not flip, moves the same vertices up to 0.0052
    away (``test_smooth_region_boundary_matches_meshlib``).
    """
    mesh_tm = tm.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    vertices_np = np.asarray(mesh_tm.vertices)
    faces_np = np.asarray(mesh_tm.faces)
    centres_np = vertices_np[faces_np].mean(axis=1)
    region_np = centres_np[:, 2] + 0.3 * centres_np[:, 0] > 0.2
    if speckled:
        region_np |= np.random.default_rng(0).random(len(faces_np)) < 0.1
    mesh_ml = trimesh_to_meshlib(mesh_tm)
    region_ml = mm.FaceBitSet(numpy_to_meshlib_bitset(region_np))
    region_ml.resize(len(faces_np))
    mm.smoothRegionBoundary(mesh_ml, region_ml, iterations)
    smoothed_ml = cast(npt.NDArray[np.float64], mn.toNumpyArray(mesh_ml.points))
    faces_ml = mn.getNumpyFaces(mesh_ml.topology)

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.ravel(), device)
    region_wp = wp.array(region_np, dtype=wp.bool, device=device)
    smoothed_wp, flipped_wp = od.smoothing.smooth_region_boundary(
        vertices_wp, faces_wp, region_wp, iterations, method="meshlib"
    )
    # Non-vacuity: the reference flipped band edges and moved vertices.
    assert not np.array_equal(faces_ml, faces_np)
    assert np.abs(smoothed_ml - vertices_wp.numpy()).max() > 1e-3
    assert np.array_equal(flipped_wp.numpy().reshape(-1, 3), faces_ml)
    assert np.allclose(smoothed_wp.numpy(), smoothed_ml, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("region_name", ["half", "speckled", "none", "all"])
@pytest.mark.parametrize("surface", ["open", "hub"])
def test_smooth_region_boundary_meshlib_method_is_the_same_cut_out_of_the_mesh(
    device: str, surface: str, region_name: str
) -> None:
    """
    Ordito against ordito: the faces around the rim alone give the whole mesh's answer, to the bit.

    On CUDA a large mesh hands the host a renumbered piece, placed back afterwards; on the CPU the
    same steps walk the whole mesh. The surface is open and its faces are shuffled, so rims reach
    the border and the ids follow no pattern; with a vertex of 600 faces the device refuses the
    records and the call takes the whole mesh there too. A region with no rim changes nothing.
    """
    rng = np.random.default_rng(5)
    grid_vertices, grid_faces = od.creation.grid(count=(90, 90), device="cpu")
    vertices_np = grid_vertices.numpy() + rng.normal(0.0, 1e-3, (grid_vertices.size, 3))
    faces_np = rng.permutation(grid_faces.numpy().reshape(-1, 3))
    if surface == "hub":
        angle = np.linspace(0.0, 2.0 * np.pi, 600, endpoint=False)
        rim_np = np.stack((3.0 + np.cos(angle), np.sin(angle), np.zeros(600)), axis=1)
        hub = len(vertices_np)
        ring = hub + 1 + np.arange(600)
        fan_np = np.stack((np.full(600, hub), ring, np.roll(ring, -1)), axis=1)
        vertices_np = np.concatenate((vertices_np, [[3.0, 0.0, 0.0]], rim_np))
        faces_np = np.concatenate((faces_np, fan_np))
    centres_np = vertices_np[faces_np].mean(axis=1)
    half_np = centres_np[:, 0] + 0.4 * centres_np[:, 1] > 0.03
    region_np = {
        "half": half_np,
        "speckled": half_np | (rng.random(len(faces_np)) < 0.1),
        "none": np.zeros(len(faces_np), dtype=bool),
        "all": np.ones(len(faces_np), dtype=bool),
    }[region_name]
    answers = []
    for where in (device, "cpu"):
        vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.ravel(), where)
        smoothed_wp, flipped_wp = od.smoothing.smooth_region_boundary(
            vertices_wp,
            faces_wp,
            wp.array(region_np, dtype=wp.bool, device=where),
            method="meshlib",
        )
        answers.append((smoothed_wp.numpy(), flipped_wp.numpy().reshape(-1, 3)))
    (smoothed, flipped), (smoothed_cpu, flipped_cpu) = answers
    assert np.array_equal(flipped, flipped_cpu)
    assert np.array_equal(smoothed, smoothed_cpu)
    rimless = region_name in ("none", "all")
    assert np.array_equal(flipped, faces_np) == rimless
    assert np.array_equal(smoothed, vertices_np.astype(np.float32)) == rimless


def test_smooth_region_boundary_rejects_an_unknown_method(device: str) -> None:
    """Not a library comparison: ``method`` is a menu, guarded with its options named."""
    vertices_wp, faces_wp = numpy_to_warp(
        np.eye(3, dtype=np.float32), np.arange(3, dtype=np.int32), device
    )
    region_wp = wp.ones(1, dtype=wp.bool, device=device)
    with pytest.raises(ValueError, match="method must be 'fixed_topology' or 'meshlib'"):
        od.smoothing.smooth_region_boundary(vertices_wp, faces_wp, region_wp, method="vtk")  # pyright: ignore[reportArgumentType, reportCallIssue]


def test_smooth_region_boundary_leaves_connectivity_and_the_rest_alone(device: str) -> None:
    """
    Not a library comparison: the promises the signature makes, and the degenerate regions.

    Only the band may move -- neither the region's interior nor anything outside it -- and the face
    buffer the caller passed in is still the one its ``region`` mask indexes. An empty region and a
    full one both have no band at all, so both are the identity; that is the branch a caller hits
    when a selection threshold misses.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=3, radius=1.0)
    vertices_np = np.asarray(mesh_tm.vertices)
    faces_np = np.asarray(mesh_tm.faces)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.ravel(), device)
    n_faces = len(faces_np)

    region_np = vertices_np[faces_np].mean(axis=1)[:, 2] > 0.3
    region_wp = wp.array(region_np, dtype=wp.bool, device=device)
    smoothed_np = od.smoothing.smooth_region_boundary(vertices_wp, faces_wp, region_wp, 4).numpy()
    moved = np.linalg.norm(smoothed_np - vertices_wp.numpy(), axis=1) > 1e-6
    # Every moved vertex belongs to both a selected and an unselected face: that is the band.
    inside = np.zeros(len(vertices_np), dtype=bool)
    inside[faces_np[region_np].ravel()] = True
    outside = np.zeros(len(vertices_np), dtype=bool)
    outside[faces_np[~region_np].ravel()] = True
    assert not np.any(moved & ~(inside & outside))

    for degenerate in (np.zeros(n_faces, dtype=bool), np.ones(n_faces, dtype=bool)):
        identity_np = od.smoothing.smooth_region_boundary(
            vertices_wp, faces_wp, wp.array(degenerate, dtype=wp.bool, device=device), 4
        ).numpy()
        assert np.array_equal(identity_np, vertices_wp.numpy())
    assert np.array_equal(
        od.smoothing.smooth_region_boundary(vertices_wp, faces_wp, region_wp, 0).numpy(),
        vertices_wp.numpy(),
    )
    with pytest.raises(ValueError, match="iterations must be non-negative"):
        od.smoothing.smooth_region_boundary(vertices_wp, faces_wp, region_wp, -1)
    with pytest.raises(ValueError, match="region must be a length-"):
        od.smoothing.smooth_region_boundary(
            vertices_wp, faces_wp, wp.zeros(3, dtype=wp.bool, device=device), 4
        )


def test_smooth_region_boundary_later_passes_match_a_rebuild(device: str) -> None:
    """
    Ordito against ordito: the in-place rewrite of the band's system against a fresh one.

    Every pass after the first rewrites the first pass's Dirichlet system from the new cotangents
    (``kernels/smoothing.band_dirichlet_values``) into the same operator, whose solver state -- and
    its first pass's Jacobi diagonal -- carries over. A call of one pass builds its operator fresh,
    so chaining single-pass calls is the rebuild, and the meshlib comparison above carries the
    oracle for it; ``test_smooth_region_boundary_system_matches_the_cotmatrix_extraction`` pins
    the system itself. The two differ by the warm start and the solver tolerance, far under float32
    rounding of the positions -- a stale value or right-hand side in the rewrite would not.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=4, radius=1.0)
    vertices_np = np.asarray(mesh_tm.vertices)
    faces_np = np.asarray(mesh_tm.faces)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.ravel(), device)
    centers_np = vertices_np[faces_np].mean(axis=1)
    region_np = centers_np[:, 0] + 0.3 * np.sin(5.0 * centers_np[:, 1]) > 0.1
    region_wp = wp.array(region_np, dtype=wp.bool, device=device)

    rewritten_np = od.smoothing.smooth_region_boundary(vertices_wp, faces_wp, region_wp, 3).numpy()
    rebuilt_wp = vertices_wp
    for _ in range(3):
        rebuilt_wp = od.smoothing.smooth_region_boundary(rebuilt_wp, faces_wp, region_wp, 1)
    displacement_np = np.linalg.norm(rewritten_np - vertices_np, axis=1)
    assert displacement_np.max() > 1e-2
    assert np.allclose(rewritten_np, rebuilt_wp.numpy(), rtol=0.0, atol=1e-5)


def test_smooth_region_boundary_system_matches_the_cotmatrix_extraction(device: str) -> None:
    """
    Ordito against ordito: the band-sized Dirichlet system against the mesh-wide extraction.

    ``smooth_region_boundary`` assembles its band's system from the free vertices' vertex-face
    rings (``kernels/smoothing.band_pattern`` and ``band_dirichlet_values``) rather than
    extracting it from a mesh-wide ``-cotmatrix`` with
    [`assemble_interior_system`][ordito.linalg.assemble_interior_system], which carries the
    oracle here. The pattern -- offsets and sorted columns -- must match exactly, and the values
    and right-hand side to summation order. The band holds a vertex whose ring meets another free
    vertex through two faces, so a neighbour counted twice would show in the offsets.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=3, radius=1.0)
    vertices_np = np.asarray(mesh_tm.vertices)
    faces_np = np.asarray(mesh_tm.faces)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.ravel(), device)
    centers_np = vertices_np[faces_np].mean(axis=1)
    region_np = centers_np[:, 0] + 0.3 * np.sin(5.0 * centers_np[:, 1]) > 0.1
    inside_np = np.zeros(len(vertices_np), dtype=bool)
    inside_np[faces_np[region_np].ravel()] = True
    outside_np = np.zeros(len(vertices_np), dtype=bool)
    outside_np[faces_np[~region_np].ravel()] = True
    free_np = inside_np & outside_np
    fixed_wp = wp.array(~free_np, dtype=wp.bool, device=device)
    field_np = np.where(inside_np, -1.0, 1.0)[None, :]
    field_wp = odt.as_array2d(wp.array(field_np, dtype=wp.float64, device=device), wp.float64)
    free_map_wp, n_free = od.linalg.free_partition(fixed_wp)
    assert n_free > 10

    operator = wps.bsr_scale(od.laplacian.cotmatrix(vertices_wp, faces_wp, dtype=wp.float64), -1.0)
    assert odt.has_blocks(operator, wp.float64)
    system_wp, rhs_wp = od.linalg.assemble_interior_system(
        operator, fixed_wp, free_map_wp, field_wp, n_free
    )

    vertex_faces = od.adjacency.vertex_face_adjacency(faces_wp)
    offsets_wp, columns_wp = od.smoothing._band_pattern(  # pyright: ignore[reportPrivateUsage]
        faces_wp, vertex_faces, fixed_wp, free_map_wp, n_free
    )
    values_wp = warp_empty(columns_wp.size, wp.float64, device)
    band_rhs_wp = warp_empty((1, n_free), wp.float64, device)
    wp.launch(
        kernel_smoothing.band_dirichlet_values,
        dim=len(vertices_np),
        inputs=[
            fixed_wp,
            free_map_wp,
            vertex_faces[1],
            vertex_faces[0],
            faces_wp,
            vertices_wp,
            field_wp,
            offsets_wp,
            columns_wp,
        ],
        outputs=[values_wp, band_rhs_wp],
        device=device,
    )
    nnz = int(system_wp.nnz_sync())
    row_lengths_np = np.diff(offsets_wp.numpy())
    assert row_lengths_np.max() > row_lengths_np.min()
    assert np.array_equal(offsets_wp.numpy(), system_wp.offsets.numpy()[: n_free + 1])
    assert np.array_equal(columns_wp.numpy(), system_wp.columns.numpy()[:nnz])
    assert np.allclose(values_wp.numpy(), system_wp.values.numpy()[:nnz], rtol=1e-12, atol=1e-12)
    assert np.allclose(band_rhs_wp.numpy(), rhs_wp.numpy(), rtol=1e-12, atol=1e-12)


def test_project_to_zero_isoline_handles_an_exact_field_tie(device: str) -> None:
    """
    Regression: an exact field tie used to drop a triangle's candidate crossing outright.

    ``project_to_zero_isoline``'s apex is the corner whose sign differs from the other two; when
    that apex and one of its neighbours happen to share the exact same field value (both exactly
    zero, which the harmonic field genuinely can hit at a vertex the region boundary passes through
    symmetrically), the two used to fall through to ``continue`` rather than recognising that, by
    linearity, the whole edge between the tied pair lies on the level set.

    Reaching an exact ``0.0`` tie through ``smooth_region_boundary``'s harmonic solve needs an
    elaborately mirror-symmetric mesh and region (the solve is otherwise never bit-exact), and even
    then the tied vertex itself never visibly moves -- it is already sitting on the level set, so
    "stay put" is the right answer whether or not the bug is fixed. What is observable is a *third*
    free vertex that shares this same triangle without being part of the tied pair: this builds the
    kernel's inputs directly, the way its docstring specifies them, so the tie is exact by
    construction rather than by a fragile numerical coincidence.
    """
    # Triangle (tied_a, other, tied_b): the first and third corners share field 0.0 exactly, and
    # the second is some nonzero value -- the ordering that routes through
    # ``project_to_zero_isoline``'s final branch, where the apex (the third corner) ties with the
    # first rather than differing from both. ``other`` sits far off the tied edge, so a fixed value
    # is a poor answer next to the segment's actual closest point, and the difference is a mutation
    # probe: reverting the fix brings ``continue`` back and ``other`` stops moving.
    positions_np = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    positions_wp = wp.array(positions_np, dtype=wp.vec3, device=device)
    faces_wp = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    field_wp = wp.array([0.0, 1.0, 0.0], dtype=wp.float64, device=device)
    free_wp = wp.array([False, True, False], dtype=wp.bool, device=device)
    # Only vertex 1 ("other") is free, so only its CSR row is ever read; face 0 is its one
    # incident face.
    offsets_wp = wp.array([0, 0, 1, 1], dtype=wp.int32, device=device)
    vertex_faces_wp = wp.array([0], dtype=wp.int32, device=device)
    # The free vertex's field value arrives as the reduced solve's answer, at its rank 0.
    free_map_wp = wp.array([0, 0, 1], dtype=wp.int32, device=device)
    solution_wp = wp.array([1.0], dtype=wp.float64, device=device)
    out_wp = warp_empty(3, wp.vec3, device)
    wp.launch(
        kernel_smoothing.project_to_zero_isoline,
        dim=3,
        inputs=[
            positions_wp,
            faces_wp,
            offsets_wp,
            vertex_faces_wp,
            field_wp,
            free_wp,
            free_map_wp,
            solution_wp,
            1.0,
        ],
        outputs=[out_wp],
        device=device,
    )
    out_np = out_wp.numpy()
    # The tied edge is the segment from (0, 0, 0) to (0, 1, 0); its closest point to (2, 2, 2) is
    # the far endpoint (0, 1, 0), not the untouched input position.
    assert np.allclose(out_np[1], [0.0, 1.0, 0.0], atol=1e-6)


def _scalar_spike(mesh_tm: tm.Trimesh) -> np.ndarray:
    """Build a delta at vertex 0: the field with the steepest possible gradient, in float64."""
    values_np = np.zeros(mesh_tm.vertices.shape[0], dtype=np.float64)
    values_np[0] = 10.0
    return values_np


@pytest.mark.parity("filter_scalar_laplacian", "pymeshlab")
def test_filter_scalar_laplacian_matches_pymeshlab(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A: one full-step pass is exactly MeshLab's ``apply_scalar_smoothing_per_vertex``.

    **Closed fixtures only**, and deliberately so: VCG's ``VertexQualityLaplacian`` smooths a
    *boundary* vertex along the boundary curve alone — averaging only its two boundary neighbours
    and discarding the rest of its ring — while this port averages every ring for every vertex.
    Measured on ``hemisphere``, a boundary vertex two boundary-steps from a spike reads ``5.0``
    there against ``3.33`` here, because its divisor is 2 rather than its degree 3. That is a
    different operator, not a tolerance, so the oracle is only claimed where no vertex has a
    boundary.
    """
    mesh_tm, mesh_wp = sphere_irregular
    values_np = _scalar_spike(mesh_tm)

    meshset_pml = trimesh_to_pymeshlab(mesh_tm, values_np)
    meshset_pml.apply_scalar_smoothing_per_vertex()

    values_wp = wp.array(values_np.astype(np.float32), dtype=wp.float32, device=mesh_wp.device)
    smoothed_wp = od.smoothing.filter_scalar_laplacian(
        values_wp, mesh_wp.points, mesh_wp.indices, lamb=1.0, iterations=1
    )
    assert np.allclose(
        smoothed_wp.numpy(), meshset_pml.current_mesh().vertex_scalar_array(), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parity("filter_scalar_laplacian", "igl")
def test_filter_scalar_laplacian_matches_igl(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], saddle_graded: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class A: one full-step pass is ``igl.per_vertex_attribute_smoothing`` on a closed mesh.

    igl adds, for each face corner, the attributes of the face's two other corners and divides by
    twice the incident face count. On a closed edge-manifold mesh every ring edge borders two
    faces, so that is the unweighted 1-ring average, ``lamb=1.0, iterations=1`` here. igl takes an
    ``(n, k)`` attribute matrix; two columns (a spike and a random field) are smoothed in one
    call and compared one at a time.

    On an open mesh the two part, which is why the claim is closed only: a rim neighbour borders
    one face and counts once in igl's sum where an interior neighbour counts twice, while ordito
    weighs the whole ring alike. The last assert pins that on ``saddle_graded``.
    """
    mesh_tm, mesh_wp = sphere_irregular
    rng = np.random.default_rng(31)
    values_np = np.column_stack(
        [_scalar_spike(mesh_tm), rng.standard_normal(mesh_tm.vertices.shape[0])]
    ).astype(np.float32)
    smoothed_igl = np.asarray(
        igl.per_vertex_attribute_smoothing(values_np.astype(np.float64), faces_igl(mesh_tm))
    )
    for column in range(2):
        values_wp = wp.array(values_np[:, column], dtype=wp.float32, device=mesh_wp.device)
        smoothed_wp = od.smoothing.filter_scalar_laplacian(
            values_wp, mesh_wp.points, mesh_wp.indices, lamb=1.0, iterations=1
        )
        assert np.abs(smoothed_igl[:, column] - values_np[:, column]).max() > 0.1  # non-vacuity
        assert np.allclose(smoothed_wp.numpy(), smoothed_igl[:, column], rtol=1e-5, atol=1e-6)

    open_tm, open_wp = saddle_graded
    field_np = rng.standard_normal(open_tm.vertices.shape[0]).astype(np.float32)
    open_igl = np.asarray(
        igl.per_vertex_attribute_smoothing(field_np.astype(np.float64)[:, None], faces_igl(open_tm))
    )[:, 0]
    open_smoothed_wp = od.smoothing.filter_scalar_laplacian(
        wp.array(field_np, dtype=wp.float32, device=open_wp.device),
        open_wp.points,
        open_wp.indices,
        lamb=1.0,
        iterations=1,
    )
    rim_np = np.unique(open_tm.edges[tm.grouping.group_rows(open_tm.edges_sorted, require_count=1)])
    interior_np = np.setdiff1d(np.arange(open_tm.vertices.shape[0]), rim_np)
    assert np.allclose(
        open_smoothed_wp.numpy()[interior_np], open_igl[interior_np], rtol=1e-5, atol=1e-6
    )
    assert np.abs(open_smoothed_wp.numpy()[rim_np] - open_igl[rim_np]).max() > 1e-2


def test_filter_scalar_laplacian_conserves_the_degree_weighted_total_on_a_closed_mesh(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Repeated passes flatten the field without moving its degree-weighted total ``sum d_i x_i``.

    The averaging operator ``W = D^-1 A`` is row-stochastic, and on a closed mesh the adjacency
    ``A`` is symmetric, so ``d^T W = 1^T A = d^T``: each pass ``x + lamb (W x - x)`` keeps
    ``d^T x``. The plain sum is kept only when every vertex has the same degree (an icosahedron);
    ``sphere_irregular``'s degrees run 3-12, where the plain sum is not an invariant at all.
    """
    mesh_tm, mesh_wp = sphere_irregular
    values_np = _scalar_spike(mesh_tm)
    values_wp = wp.array(values_np.astype(np.float32), dtype=wp.float32, device=mesh_wp.device)
    degrees_np = np.array([len(neighbours) for neighbours in mesh_tm.vertex_neighbors])
    assert np.ptp(degrees_np) > 0  # non-vacuity: the plain sum would not do here

    smoothed_wp = od.smoothing.filter_scalar_laplacian(
        values_wp, mesh_wp.points, mesh_wp.indices, lamb=0.5, iterations=40
    )
    assert np.isclose(smoothed_wp.numpy() @ degrees_np, values_np @ degrees_np, rtol=1e-4)
    assert smoothed_wp.numpy().std() < values_np.std()
    assert np.array_equal(values_wp.numpy(), values_np.astype(np.float32))  # input untouched


def test_filter_scalar_laplacian_zero_iterations_and_length_mismatch(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """Not a library comparison: zero passes return the field, and a short field is refused."""
    mesh_tm, mesh_wp = sphere_irregular
    values_np = _scalar_spike(mesh_tm).astype(np.float32)
    values_wp = wp.array(values_np, dtype=wp.float32, device=mesh_wp.device)
    out_wp = od.smoothing.filter_scalar_laplacian(
        values_wp, mesh_wp.points, mesh_wp.indices, iterations=0
    )
    assert np.array_equal(out_wp.numpy(), values_np)
    short_wp = wp.zeros(3, dtype=wp.float32, device=mesh_wp.device)
    with pytest.raises(ValueError, match="one entry per vertex"):
        od.smoothing.filter_scalar_laplacian(short_wp, mesh_wp.points, mesh_wp.indices)


# ---------------------------------------------------------------------------
# Feature-preserving smoothing vs pymeshlab (two-step / normal filtering / unsharp)
# ---------------------------------------------------------------------------


def _noisy_cube(scale: float = 0.01, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a subdivided unit cube plus noise: flat faces, 90-degree creases, and grit."""
    box_tm = tm.creation.box(extents=[1.0, 1.0, 1.0]).subdivide().subdivide().subdivide()
    clean_np = np.ascontiguousarray(box_tm.vertices, dtype=np.float64)
    faces_np = np.ascontiguousarray(box_tm.faces, dtype=np.int32)
    rng = np.random.default_rng(seed)
    noisy_np = clean_np + rng.normal(scale=scale, size=clean_np.shape)
    return clean_np, faces_np, noisy_np


def _dihedral_percentile(vertices_np: np.ndarray, faces_np: np.ndarray, percentile: float) -> float:
    """Percentile of the unsigned dihedral in degrees: how sharp the sharpest edges still are."""
    mesh_tm = tm.Trimesh(vertices_np, faces_np, process=False)
    return float(np.percentile(np.rad2deg(np.abs(mesh_tm.face_adjacency_angles)), percentile))


def _rms_error(vertices_np: np.ndarray, clean_np: np.ndarray) -> float:
    return float(np.sqrt(((vertices_np - clean_np) ** 2).sum(axis=1)).mean())


def test_filter_normals_are_unit_and_crease_gated(device: str) -> None:
    """The gate is the whole algorithm: at 0 degrees nothing averages, at 180 everything does."""
    clean_np, faces_np, noisy_np = _noisy_cube()
    vertices_wp, faces_wp = numpy_to_warp(noisy_np, faces_np, device)
    raw_wp, _areas = od.triangles.face_normals_and_areas(vertices_wp, faces_wp)

    gated_wp = od.smoothing.filter_normals(vertices_wp, faces_wp, iterations=20, threshold=60.0)
    assert np.allclose(np.linalg.norm(gated_wp.numpy(), axis=1), 1.0, rtol=1e-4, atol=1e-4)

    # Threshold 0 lets nothing average, so the field is the geometric one (up to renormalization).
    untouched_wp = od.smoothing.filter_normals(vertices_wp, faces_wp, threshold=0.0)
    assert np.allclose(untouched_wp.numpy(), raw_wp.numpy(), rtol=1e-4, atol=1e-4)

    # Threshold 180 averages across the cube's edges too, so the normals collapse toward each other.
    isotropic_wp = od.smoothing.filter_normals(vertices_wp, faces_wp, threshold=180.0)
    assert (
        np.abs(isotropic_wp.numpy() - raw_wp.numpy()).max()
        > np.abs(gated_wp.numpy() - raw_wp.numpy()).max()
    )
    assert clean_np.shape[0] > 0


@pytest.mark.parametrize("iterations", [1, 5])
@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("filter_normals", "pymeshlab")
def test_filter_normals_matches_pymeshlab(
    request: pytest.FixtureRequest, mesh_name: str, iterations: int
) -> None:
    """
    Class A on the closed fixture: MeshLab's face normal smoothing is the pass at ``threshold=180``.

    ``apply_normal_smoothing_per_face`` takes no parameters: one pass replacing each face normal
    by the normalized sum of its own and its three edge-neighbours' area-weighted normals, which
    is this filter with no gate. Repeated calls are the passes. On a rim MeshLab's neighbour
    across a boundary edge is the face itself, so a rim face counts its own normal once more per
    rim edge, where ordito averages the neighbours it has: on the open fixture one pass agrees on
    every face without a rim edge and differs on nearly all rim faces, which is asserted, so the
    rule is pinned from both sides.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    for _ in range(iterations):
        meshset_pml.apply_normal_smoothing_per_face()
    normals_pml = meshset_pml.current_mesh().face_normal_matrix()
    assert np.abs(normals_pml - mesh_tm.face_normals).max() > 1e-2  # non-vacuity: they moved

    normals_wp = od.smoothing.filter_normals(
        mesh_wp.points, mesh_wp.indices, iterations=iterations, threshold=180.0
    )
    if mesh_name not in OPEN_MESHES:
        assert np.allclose(normals_wp.numpy(), normals_pml, rtol=1e-5, atol=1e-5)
        return
    if iterations > 1:
        pytest.skip("the rim difference spreads one ring a pass; one pass pins the rule")
    rim_edges = tm.grouping.group_rows(mesh_tm.edges_sorted, require_count=1)
    on_rim = np.zeros(len(mesh_tm.faces), dtype=bool)
    on_rim[mesh_tm.edges_face[rim_edges]] = True
    assert 0 < on_rim.sum() < on_rim.size
    agree = np.all(
        np.isclose(normals_wp.numpy(), normals_pml, rtol=1e-5, atol=1e-5), axis=1, keepdims=False
    ).astype(bool)
    assert isinstance(agree, np.ndarray)
    assert agree[~on_rim].all()
    # 124 of the 130 rim faces differ (both devices); the 6 others sit where the rim is flat
    # enough that the extra self weight moves the normal by less than the tolerance.
    assert agree[on_rim].mean() < 0.1


def test_filter_normals_supplied_adjacency_matches_derived(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: a caller's ``face_adjacency`` and the one derived inside agree.

    The two entry points read the neighbours off different tables -- the supplied pairs through a
    face -> pair incidence CSR, the derived path off the halfedge mates -- so they add the same
    neighbours in a different order and agree to rounding. The oracle comparisons above run the
    derived path only. A caller's normals are read, never written, and the result is a new buffer.
    """
    _mesh_tm, mesh_wp = saddle_graded
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    adjacency_wp = od.adjacency.face_adjacency(faces_wp, n_vertices=vertices_wp.shape[0])
    normals_wp, areas_wp = od.triangles.face_normals_and_areas(vertices_wp, faces_wp)
    raw_np = normals_wp.numpy()
    for iterations in (1, 4):
        derived_wp = od.smoothing.filter_normals(
            vertices_wp, faces_wp, iterations=iterations, threshold=30.0
        )
        supplied_wp = od.smoothing.filter_normals(
            vertices_wp,
            faces_wp,
            iterations=iterations,
            threshold=30.0,
            face_adjacency=adjacency_wp,
            face_normals=normals_wp,
            face_areas=areas_wp,
        )
        assert supplied_wp.ptr != normals_wp.ptr
        assert np.allclose(supplied_wp.numpy(), derived_wp.numpy(), rtol=1e-5, atol=1e-5)
        assert np.abs(derived_wp.numpy() - raw_np).max() > 1e-3
    assert np.array_equal(normals_wp.numpy(), raw_np)


@pytest.mark.parity("filter_normals", "meshlib")
def test_filter_normals_matches_meshlib(device: str) -> None:
    """
    Class C (a recovery statistic): two normal denoisers, both recovering the same clean field.

    ``denoiseNormals`` is a different formulation -- an L1/total-variation minimization over the
    face graph, weighted per **undirected edge** and regularized by ``gamma`` -- where
    ``filter_normals`` runs crease-gated diffusion passes. Neither parameter maps onto the other's,
    so there is no correspondence and the comparison is what a denoiser is *for*: how close each
    gets to the normals of the mesh before the noise was added.

    Measured on ``icosphere(3)`` displaced by Gaussian noise at 2 % of the radius, as mean and worst
    ``|dot|`` against the clean face normals:

    | | mean | worst |
    |---|---|---|
    | noisy input | 0.9604 | **0.665** |
    | ordito, 20 passes | 0.99943 | 0.9942 |
    | meshlib, ``gamma=20`` | 0.99867 | 0.9879 |
    | ordito against meshlib | 0.99856 | 0.9843 |

    So both recover the field, and **they agree with each other more closely than either agrees
    with the input** -- which is the claim. Identical on both devices. The bounds are 3x the
    measured gaps from 1: pair mean above 0.9955 and worst above 0.95, recovery means above 0.996
    and worsts above 0.96. Mutation probes, against the pair bounds: a filter that does nothing
    scores 0.9676 / 0.745, and one that stops after a **single** pass 0.9919 / 0.933 -- both fail
    the mean and worst bounds, so these pin the smoothing *depth*, not only that it ran.

    Two interface facts. ``denoiseNormals`` mutates the ``FaceNormals`` it is handed and returns
    nothing, so the field is recomputed with ``computePerFaceNormals`` first; and its ``v`` argument
    is a per-**undirected-edge** weight array that must be sized to
    ``topology.undirectedEdgeSize()`` -- there is no default, and a wrongly sized one is not
    checked.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=3)
    clean_vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    clean_normals_wp, _areas_wp = od.triangles.face_normals_and_areas(clean_vertices_wp, faces_wp)
    clean_normals_np = clean_normals_wp.numpy()

    rng = np.random.default_rng(0)
    noisy_np = mesh_tm.vertices + rng.normal(scale=0.02, size=mesh_tm.vertices.shape)
    noisy_vertices_wp, _faces_wp = numpy_to_warp(noisy_np, mesh_tm.faces, device)
    raw_normals_wp, _areas_wp = od.triangles.face_normals_and_areas(noisy_vertices_wp, faces_wp)

    smoothed_wp = od.smoothing.filter_normals(
        noisy_vertices_wp, faces_wp, iterations=20, threshold=60.0
    )

    mesh_ml = numpy_to_meshlib(noisy_np, mesh_tm.faces)
    normals_ml = mm.computePerFaceNormals(mesh_ml)  # mutated in place by the call below
    weights_ml = mm.UndirectedEdgeScalars()
    weights_ml.resize(mesh_ml.topology.undirectedEdgeSize(), 1.0)
    assert mm.denoiseNormals(mesh_ml, normals_ml, weights_ml, 20.0) is None
    denoised_ml = cast("np.ndarray", mn.toNumpyArray(normals_ml))

    def agreement(a_np: np.ndarray, b_np: np.ndarray) -> tuple[float, float]:
        dots_np = np.abs(np.einsum("ij,ij->i", a_np, b_np))
        return float(dots_np.mean()), float(dots_np.min())

    raw_mean, raw_worst = agreement(raw_normals_wp.numpy(), clean_normals_np)
    wp_mean, wp_worst = agreement(smoothed_wp.numpy(), clean_normals_np)
    ml_mean, ml_worst = agreement(denoised_ml, clean_normals_np)
    pair_mean, pair_worst = agreement(smoothed_wp.numpy(), denoised_ml)

    assert raw_worst < 0.8  # non-vacuity: the input really is noisy
    assert min(wp_worst, ml_worst) > 0.96  # both recovered the field
    assert min(wp_mean, ml_mean) > 0.996
    # And they agree with each other far better than either agrees with what they were given.
    assert pair_mean > 0.9955 > raw_mean
    assert pair_worst > 0.95 > raw_worst


def test_filter_normals_zero_iterations_returns_a_copy_of_the_given_normals(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """Not a library comparison: no pass leaves the supplied field as it was, in a new buffer."""
    _mesh_tm, mesh_wp = sphere_irregular
    normals_wp, areas_wp = od.triangles.face_normals_and_areas(mesh_wp.points, mesh_wp.indices)
    out_wp = od.smoothing.filter_normals(
        mesh_wp.points, mesh_wp.indices, iterations=0, face_normals=normals_wp, face_areas=areas_wp
    )
    assert out_wp.ptr != normals_wp.ptr
    assert np.array_equal(out_wp.numpy(), normals_wp.numpy())


def _mumford_shah_input(mesh_name: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a noisy mesh for the Mumford-Shah comparisons: the noisy cube, or a fixture plus noise.

    The saddle is open (rim faces, whose perimeter counts an edge with no neighbour) and graded;
    the sphere is scrambled, so the face numbering that picks each coupling's perimeter is not
    the geometry's.
    """
    if mesh_name == "cube":
        _clean_np, faces_np, noisy_np = _noisy_cube()
        return noisy_np, faces_np
    vertices_np, faces_np = (
        saddle_graded_arrays() if mesh_name == "saddle_graded" else sphere_irregular_arrays()
    )
    rng = np.random.default_rng(0)
    scale = float(np.ptp(vertices_np, axis=0).max())
    return vertices_np + rng.normal(scale=0.005 * scale, size=vertices_np.shape), faces_np


@pytest.mark.parity("filter_normals_meshlib", "meshlib")
@pytest.mark.parametrize(
    ("mesh_name", "iterations", "gamma"),
    [
        ("cube", 1, 20.0),
        ("cube", None, 5.0),
        ("saddle_graded", None, 5.0),
        ("sphere_irregular", None, 5.0),
    ],
)
def test_filter_normals_meshlib_method_matches_meshlib(
    device: str, mesh_name: str, iterations: int | None, gamma: float
) -> None:
    """
    Class A: ``method="meshlib"`` is meshlib's ``denoiseNormals`` loop, normal for normal.

    One solve (``iterations=1``) is a single ``denoiseNormals`` call with every edge indicator 1;
    the default ten are ``meshDenoiseViaNormals``' normal half, ``denoiseNormals`` from the
    original normals then ``updateIndicatorFast``, ten times at ``beta = 0.01``. The face system
    is the symmetric one meshlib's ``SimplicialLDLT`` factors since 3.2, each pair weighted by its
    mean perimeter, and ordito's conjugate gradient stands in for the factorization. Measured max
    over the four cases **1.5e-6** on CUDA and **1.7e-6** on the CPU (the graded saddle; the cube
    1.2e-7 / 2.1e-7, the sphere 6.9e-7 on both), against the reference moving the normals by
    0.26-1.9. Mutation probes: meshlib 3.1's rule (the face's own perimeter on the diagonal, the
    higher-numbered face's on each coupling) is 1.0e-2 to 1.7 away in every case (CPU), and an
    indicator held at 1 is 0.48-1.9 away in the three ten-solve cases (CUDA; the one-solve case
    reads no indicator).
    """
    noisy_np, faces_np = _mumford_shah_input(mesh_name)
    mesh_ml = numpy_to_meshlib(noisy_np, faces_np)
    weights_ml = mm.UndirectedEdgeScalars()
    weights_ml.resize(mesh_ml.topology.undirectedEdgeSize(), 1.0)
    original_ml = cast("np.ndarray", mn.toNumpyArray(mm.computePerFaceNormals(mesh_ml)))
    normals_ml = mm.computePerFaceNormals(mesh_ml)
    for _ in range(10 if iterations is None else iterations):
        normals_ml = mm.computePerFaceNormals(mesh_ml)  # every solve restarts from these
        assert mm.denoiseNormals(mesh_ml, normals_ml, weights_ml, gamma) is None
        mm.updateIndicatorFast(mesh_ml.topology, weights_ml, normals_ml, 0.01, gamma)
    denoised_ml = cast("np.ndarray", mn.toNumpyArray(normals_ml))

    vertices_wp, faces_wp = numpy_to_warp(noisy_np, faces_np, device)
    denoised_wp = od.smoothing.filter_normals(
        vertices_wp, faces_wp, iterations=iterations, method="meshlib", gamma=gamma
    )

    assert np.abs(denoised_ml - original_ml).max() > 1e-2
    assert np.allclose(denoised_wp.numpy(), denoised_ml, rtol=1e-5, atol=1e-5)


def test_filter_normals_meshlib_method_is_reproducible(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """Ordito against ordito: under the deterministic setting two calls agree bit for bit."""
    _mesh_tm, mesh_wp = sphere_irregular
    first_np = od.smoothing.filter_normals(
        mesh_wp.points, mesh_wp.indices, method="meshlib"
    ).numpy()
    second_np = od.smoothing.filter_normals(
        mesh_wp.points, mesh_wp.indices, method="meshlib"
    ).numpy()
    assert np.array_equal(first_np, second_np)
    assert np.allclose(np.linalg.norm(first_np, axis=1), 1.0, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("keywords", "message"),
    [
        ({"method": "bilateral"}, "'bilateral'"),
        ({"method": "meshlib", "gamma": -1.0}, "gamma must be non-negative"),
        ({"method": "meshlib", "beta": 0.0}, "beta must be positive"),
        ({"threshold": -1.0}, r"threshold must be in \[0, 180\] degrees, got -1"),
        ({"threshold": 200.0}, r"threshold must be in \[0, 180\] degrees, got 200"),
    ],
)
def test_filter_normals_and_two_step_reject_bad_arguments(
    device: str, keywords: dict[str, Any], message: str
) -> None:
    """
    Not a parity assert: an unknown ``method``, out-of-range weights and a bad crease threshold.

    Each raises ``ValueError`` naming the value, from both filters (each validates its own
    arguments); the threshold is an angle in ``[0, 180]`` degrees, tested from either side.
    """
    vertices_wp, faces_wp = od.creation.icosphere(subdivisions=1, device=device)
    with pytest.raises(ValueError, match=message):
        od.smoothing.filter_normals(vertices_wp, faces_wp, **keywords)
    with pytest.raises(ValueError, match=message):
        od.smoothing.filter_two_step(vertices_wp, faces_wp, **keywords)


@pytest.mark.parity("filter_two_step", "pymeshlab")
def test_filter_two_step_matches_pymeshlab_on_crease_preservation(device: str) -> None:
    """
    Class C (a crease measure): the same two-stage scheme at the same four parameters.

    The measure both must pass is crease preservation, and both do: 95th-percentile dihedral 87
    degrees for MeshLab against this port's 90, where plain Laplacian smoothing collapses to 25.

    **Denoising is where they part company, and not in MeshLab's favour.** At the same four
    parameters its output is *further* from the clean cube than the noise was — RMS 0.0244 against
    the noise's 0.0156, against this port's 0.0114 — because its normal pass rounds the corners
    inward (a corner at ``(-0.5, -0.5, -0.5)`` comes back at ``(-0.43, -0.49, -0.42)``): vcg's
    vertex walk averages each face only with the faces of lower index around its corners, so the
    filter is lopsided and depends on the face order (reversing it moves MeshLab's RMS to 0.0160;
    the full ring instead of the lower half reads 0.0112). So the assertion below is one-sided:
    the default must be at least as close to clean as MeshLab, not equal to it. MeshLab's own
    answer is ``method="meshlab"``, compared element-wise in
    [`test_filter_two_step_meshlab_matches_pymeshlab`][tests.test_smoothing.test_filter_two_step_meshlab_matches_pymeshlab].
    """
    clean_np, faces_np, noisy_np = _noisy_cube()
    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(ml.Mesh(noisy_np, faces_np))
    meshset_pml.apply_coord_two_steps_smoothing(
        stepsmoothnum=3, normalthr=60.0, stepnormalnum=20, stepfitnum=20
    )
    pml_np = np.ascontiguousarray(meshset_pml.current_mesh().vertex_matrix(), dtype=np.float64)

    vertices_wp, faces_wp = numpy_to_warp(noisy_np, faces_np, device)
    two_step_np = od.smoothing.filter_two_step(vertices_wp, faces_wp).numpy().astype(np.float64)

    assert _rms_error(two_step_np, clean_np) <= _rms_error(pml_np, clean_np)
    assert _dihedral_percentile(pml_np, faces_np, 95.0) > 85.0
    assert _dihedral_percentile(two_step_np, faces_np, 95.0) > 85.0


@pytest.mark.parity("filter_two_step_meshlab", "pymeshlab")
@pytest.mark.parametrize(
    ("mesh_name", "threshold"),
    [("cube", 60.0), ("cube", 30.0), ("cube", 120.0), ("icosphere_scrambled", 40.0)],
)
def test_filter_two_step_meshlab_matches_pymeshlab(
    device: str, mesh_name: str, threshold: float
) -> None:
    """
    Class A: ``method="meshlab"`` is ``apply_coord_two_steps_smoothing``, vertex for vertex.

    The normal pass is vcg's ``FaceNormalAngleThreshold`` -- the faces sharing a vertex, weighted
    ``(c - sigma)^2``, ``sigma = max(cos(threshold), 0)`` -- over the lower-index half of the ring
    its vertex walk visits, and the fit is the default's own (``FastFitMesh`` is the same step).
    Both are Jacobi passes, run in ``float64`` as MeshLab runs them, and MeshLab is handed the same
    ``float32``-rounded input, so only the output's rounding separates the two: measured max
    **3.0e-08** on the cube at every threshold and **5.7e-08** on the scrambled icosphere, both
    devices. (In ``float32`` the 60 normal passes had drifted to 1.4e-05 on CUDA, a 1.4x margin;
    MeshLab handed the unrounded input differs by 3.8e-06 from the rounded one.) The thresholds
    take the clamp (``120`` acts as ``90``) and both sides of it; the scrambled icosphere is where
    the walk's face-order dependence bites. Mutation probe: the default edge-neighbour filter at
    the same parameters is 0.044-0.39 away, against MeshLab moving the input by 0.050-0.43.
    """
    if mesh_name == "cube":
        _clean_np, faces_np, noisy_np = _noisy_cube()
    else:
        sphere_tm = tm.creation.icosphere(subdivisions=4)
        rng = np.random.default_rng(1)
        noisy_np = sphere_tm.vertices + rng.normal(scale=0.01, size=sphere_tm.vertices.shape)
        faces_np = sphere_tm.faces[rng.permutation(len(sphere_tm.faces))].astype(np.int32)
    # MeshLab gets ordito's ``float32`` input: rounding it alone moves the result by 3.8e-06.
    noisy_np = noisy_np.astype(np.float32).astype(np.float64)
    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(ml.Mesh(noisy_np, faces_np))
    meshset_pml.apply_coord_two_steps_smoothing(
        stepsmoothnum=3, normalthr=threshold, stepnormalnum=20, stepfitnum=20
    )
    pml_np = np.ascontiguousarray(meshset_pml.current_mesh().vertex_matrix(), dtype=np.float64)

    vertices_wp, faces_wp = numpy_to_warp(noisy_np, faces_np, device)
    smoothed_wp = od.smoothing.filter_two_step(
        vertices_wp, faces_wp, threshold=threshold, method="meshlab"
    )

    assert np.abs(pml_np - noisy_np).max() > 1e-3
    assert np.allclose(smoothed_wp.numpy(), pml_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parity("filter_two_step_meshlab", "pymeshlab")
@pytest.mark.parametrize(("normal_steps", "fit_steps"), [(3, 5), (0, 3), (3, 0)])
def test_filter_two_step_meshlab_matches_pymeshlab_at_odd_step_counts(
    device: str, normal_steps: int, fit_steps: int
) -> None:
    """
    Class A: ``method="meshlab"`` at odd and zero normal and fit step counts, vertex for vertex.

    The two stages ping-pong between buffers, so an odd count ends a stage on the other buffer
    and a zero count skips the stage; MeshLab's ``stepnormalnum`` and ``stepfitnum`` are the same
    counts. The noisy cube of
    [`test_filter_two_step_meshlab_matches_pymeshlab`][tests.test_smoothing.test_filter_two_step_meshlab_matches_pymeshlab],
    at that test's tolerance. With no fit step MeshLab moves nothing, which ordito must match
    exactly; the other two pairs move the input.
    """
    _clean_np, faces_np, noisy_np = _noisy_cube()
    noisy_np = noisy_np.astype(np.float32).astype(np.float64)
    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(ml.Mesh(noisy_np, faces_np))
    meshset_pml.apply_coord_two_steps_smoothing(
        stepsmoothnum=2, normalthr=60.0, stepnormalnum=normal_steps, stepfitnum=fit_steps
    )
    pml_np = np.ascontiguousarray(meshset_pml.current_mesh().vertex_matrix(), dtype=np.float64)

    vertices_wp, faces_wp = numpy_to_warp(noisy_np, faces_np, device)
    smoothed_wp = od.smoothing.filter_two_step(
        vertices_wp,
        faces_wp,
        iterations=2,
        threshold=60.0,
        normal_iterations=normal_steps,
        fit_iterations=fit_steps,
        method="meshlab",
    )

    if fit_steps == 0:
        assert np.array_equal(smoothed_wp.numpy(), vertices_wp.numpy())
    elif normal_steps > 0:
        assert np.abs(pml_np - noisy_np).max() > 1e-3
    assert np.allclose(smoothed_wp.numpy(), pml_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parity("filter_two_step_meshlib", "meshlib")
@pytest.mark.parametrize("mesh_name", ["cube", "saddle_graded", "sphere_irregular"])
def test_filter_two_step_meshlib_method_matches_meshlib(device: str, mesh_name: str) -> None:
    """
    Class A: ``method="meshlib"`` is meshlib's ``meshDenoiseViaNormals``, vertex for vertex.

    At the reference's defaults (``beta = 0.01``, ``gamma = 5``, ten normal solves, twenty point
    solves, unit guide weight, the fast indicator), which are this method's: the normals as in
    [`test_filter_normals_meshlib_method_matches_meshlib`][tests.test_smoothing.test_filter_normals_meshlib_method_matches_meshlib],
    then ``NormalsToPoints``' least-squares update solved twenty times (ordito iterates it where
    meshlib factors it), whose shape rows are each face's two edges from its first corner and whose
    guide weight is ``1 / sqrt(3)`` since meshlib 3.2. Measured max **7.2e-7** on both devices (the
    sphere; the cube 1.2e-7 / 8.9e-8 CUDA / CPU, the saddle 2.4e-7), against meshlib moving the
    vertices by 0.018-0.19. Mutation probes: meshlib 3.1's shape rows (each corner's offset from
    the other two, unit guide weight) are 1.8e-3 to 2.7e-2 away (CPU); projecting a turned-over
    triangle without collapsing it onto a line 6.0e-3 to 1.1e-2 on the saddle and the sphere (the
    cube turns none over), and an indicator held at 1 2.7e-2 to 0.26 away (CUDA).
    """
    noisy_np, faces_np = _mumford_shah_input(mesh_name)
    mesh_ml = numpy_to_meshlib(noisy_np, faces_np)
    mm.meshDenoiseViaNormals(mesh_ml, mm.DenoiseViaNormalsSettings())
    denoised_ml = np.ascontiguousarray(meshlib_to_trimesh(mesh_ml).vertices, dtype=np.float64)
    assert denoised_ml.shape == noisy_np.shape  # the topology is fixed, so nothing was packed away

    vertices_wp, faces_wp = numpy_to_warp(noisy_np, faces_np, device)
    denoised_wp = od.smoothing.filter_two_step(vertices_wp, faces_wp, method="meshlib")

    assert np.abs(denoised_ml - noisy_np).max() > 1e-2
    assert np.allclose(denoised_wp.numpy(), denoised_ml, rtol=1e-5, atol=1e-5)


@pytest.mark.parity(
    "filter_two_step",
    "meshlib",
    benchmarked=False,
    reason="Tested but not timed: meshDenoiseViaNormals is a different scheme at "
    "unmappable parameters, so a timed row would compare two different amounts of "
    "work per call. pymeshlab, which exposes the same four parameters, is timed.",
)
def test_filter_two_step_matches_meshlib_on_crease_preserving_denoising(device: str) -> None:
    """
    Class C (denoising *and* a crease measure): a second crease-preserving filter, both halves.

    The second oracle for this group, and it closes the half the first one leaves open.
    [`test_filter_two_step_matches_pymeshlab_on_crease_preservation`][tests.test_smoothing.test_filter_two_step_matches_pymeshlab_on_crease_preservation]
    can only assert the crease half, because MeshLab at the same four parameters ends *further* from
    the clean cube than the noise was -- so nothing there confirms that a crease-preserving filter
    should also denoise. ``meshDenoiseViaNormals`` does both, which makes the conjunction testable:
    measured RMS to clean **0.012712** against the noise's **0.015620**, with the 95th-percentile
    dihedral at **86.43** degrees.

    The two are different algorithms and their parameters do not correspond -- the reference is
    parametrized by ``beta`` and ``gamma`` and has no crease threshold in degrees at all -- so this
    compares outcomes at each side's own defaults rather than positions. They land close all the
    same: mutual RMS **0.004979**, max coordinate deviation **0.019910**, which is under half the
    noise amplitude. ordito is the closer of the two to clean (0.011415).

    The bug class excluded is the one this filter exists to avoid: a scheme that blurs a crease
    while reporting a lower residual. That is what separates this filter from every other one in
    the module: on the crease vertices alone ordito's RMS to clean must also fall below the
    noise's. Both sides must clear *both* thresholds, and isotropic
    Laplacian smoothing is the probe -- at 10 iterations it reads dihedral **25.18** against the
    85.0 bar (a **3.4x** margin) and crease RMS **0.097202** against the reference's 0.011670
    (**8.3x**), while moving total RMS the wrong way to 0.046993.
    """
    clean_np, faces_np, noisy_np = _noisy_cube()
    vertices_wp, faces_wp = numpy_to_warp(noisy_np, faces_np, device)
    two_step_np = od.smoothing.filter_two_step(vertices_wp, faces_wp).numpy().astype(np.float64)
    laplacian_np = (
        od.smoothing.filter_laplacian(vertices_wp, faces_wp, iterations=10)
        .numpy()
        .astype(np.float64)
    )

    mesh_ml = numpy_to_meshlib(noisy_np, faces_np)
    mm.meshDenoiseViaNormals(mesh_ml, mm.DenoiseViaNormalsSettings())
    denoised_np = np.ascontiguousarray(meshlib_to_trimesh(mesh_ml).vertices, dtype=np.float64)
    assert denoised_np.shape == clean_np.shape  # the topology is fixed, so nothing was packed away

    noise_error = _rms_error(noisy_np, clean_np)
    # Both denoise, and neither rounds the creases off -- the conjunction is the claim.
    assert _rms_error(denoised_np, clean_np) < noise_error
    assert _rms_error(two_step_np, clean_np) < noise_error
    assert _dihedral_percentile(denoised_np, faces_np, 95.0) > 85.0
    assert _dihedral_percentile(two_step_np, faces_np, 95.0) > 85.0

    # Two different algorithms, so outcomes rather than positions -- but they land close.
    assert _rms_error(two_step_np, denoised_np) < 0.5 * noise_error

    # The probe: an isotropic filter fails both halves on the same input.
    assert _rms_error(laplacian_np, clean_np) > noise_error
    assert _dihedral_percentile(laplacian_np, faces_np, 95.0) < 50.0

    # And the improvement is concentrated on the crease vertices, which is the point.
    on_edge_np = (np.abs(np.abs(clean_np) - 0.5) < 1e-6).sum(axis=1) >= 2
    assert on_edge_np.any()
    assert _rms_error(two_step_np[on_edge_np], clean_np[on_edge_np]) < _rms_error(
        noisy_np[on_edge_np], clean_np[on_edge_np]
    )


def test_filter_two_step_leaves_a_flat_patch_alone(device: str) -> None:
    """A plane is a fixed point of both halves: filtered normals are already the geometric ones."""
    grid_vertices_wp, grid_faces_wp = od.creation.grid(count=(12, 12), device=device)
    smoothed_wp = od.smoothing.filter_two_step(grid_vertices_wp, grid_faces_wp)
    assert np.allclose(smoothed_wp.numpy(), grid_vertices_wp.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("fit_iterations", [20, 3, 0])
@pytest.mark.parametrize("deterministic_on", [True, False], ids=["on", "off"])
def test_filter_two_step_without_normal_filtering_is_a_fixed_point(
    device: str, deterministic_on: bool, fit_iterations: int
) -> None:
    """
    Not a library comparison: fitting vertices to their own faces' normals moves nothing.

    With ``normal_iterations=0`` the target field is the geometric one, and every vertex already
    lies in the plane of each incident face, so each fit step is zero up to rounding, under either
    deterministic setting (the off mode leaves the vertex -> face rows in fill order). An odd fit
    count ends the step buffers' rotation on the other buffer, and zero fit steps run none. The
    noise makes the mesh far from a fixed point of the ordinary filter, which is checked too.
    """
    mesh_tm = _noisy_icosphere(3, 0.02)
    mesh_wp = trimesh_to_warp(mesh_tm, device)
    with od.config.deterministic(deterministic_on):
        fitted_wp = od.smoothing.filter_two_step(
            mesh_wp.points, mesh_wp.indices, normal_iterations=0, fit_iterations=fit_iterations
        )
        filtered_wp = od.smoothing.filter_two_step(mesh_wp.points, mesh_wp.indices)
    assert np.allclose(fitted_wp.numpy(), mesh_wp.points.numpy(), rtol=1e-5, atol=1e-5)
    assert np.abs(filtered_wp.numpy() - mesh_wp.points.numpy()).max() > 1e-3


def test_filter_two_step_mates_change_no_answer(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """Ordito against ordito: ``mates=`` only spares the pairing the normal filter reads."""
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    plain_np = od.smoothing.filter_two_step(mesh.vertices, mesh.faces).numpy()
    given_np = od.smoothing.filter_two_step(
        mesh.vertices, mesh.faces, mates=mesh.halfedge_mates
    ).numpy()
    assert not np.array_equal(plain_np, mesh.vertices.numpy())
    assert np.array_equal(given_np, plain_np)


def test_filter_two_step_meshlib_mates_and_skipped_stages(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: ``method="meshlib"``'s optional stages and its ``mates=`` hint.

    ``mates=`` only spares the pairing its normal system reads, so the answer is bit-identical.
    With no fit step no vertex moves at all, and with no normal solve the fit targets the faces'
    own normals, which every vertex already satisfies to rounding. The default call moves the
    vertices, so neither skipped form is the do-nothing answer by accident.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    vertices_np = mesh.vertices.numpy()
    plain_np = od.smoothing.filter_two_step(mesh.vertices, mesh.faces, method="meshlib").numpy()
    given_np = od.smoothing.filter_two_step(
        mesh.vertices, mesh.faces, method="meshlib", mates=mesh.halfedge_mates
    ).numpy()
    assert np.abs(plain_np - vertices_np).max() > 1e-3
    assert np.array_equal(given_np, plain_np)

    unfitted_np = od.smoothing.filter_two_step(
        mesh.vertices, mesh.faces, method="meshlib", fit_iterations=0
    ).numpy()
    assert np.array_equal(unfitted_np, vertices_np)
    self_fitted_np = od.smoothing.filter_two_step(
        mesh.vertices, mesh.faces, method="meshlib", normal_iterations=0
    ).numpy()
    assert np.allclose(self_fitted_np, vertices_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("iterations", [1, 10])
@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("filter_sharpen", "pymeshlab")
def test_filter_sharpen_matches_pymeshlab(
    request: pytest.FixtureRequest, mesh_name: str, iterations: int
) -> None:
    """
    Class A: the default ``filter_sharpen`` is MeshLab's unsharp mask.

    ``apply_coord_unsharp_mask`` takes ``weight`` and ``iterations`` under ordito's own names and
    meanings, and ``weightorig=1.0`` is its default (ordito's ``weight_original``); the default
    smoothing operator is MeshLab's,
    [`face_weighted_laplacian`][ordito.laplacian.face_weighted_laplacian] (see
    [`test_filter_laplacian_matches_pymeshlab`]
    [tests.test_smoothing.test_filter_laplacian_matches_pymeshlab]). The plain 1-ring mean
    ([`laplacian`][ordito.laplacian.laplacian]) is the mutation probe, asserted to miss.

    Measured at 1 / 10 iterations, both devices: **1.7e-07 / 5.0e-07** on
    ``sphere_irregular`` and **4.1e-08 / 1.2e-07** on ``saddle_graded``, against **1.1e-02 /
    1.6e-02** and **4.3e-02 / 1.0e-01** with ordito's default operator -- so, like the Laplacian
    test, this doubles as the check on which umbrella the filter uses, rim rows included.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.apply_coord_unsharp_mask(weight=0.3, weightorig=1.0, iterations=iterations)
    sharpened_pml = meshset_pml.current_mesh().vertex_matrix()
    assert np.abs(sharpened_pml - mesh_tm.vertices).max() > 1e-3  # non-vacuity: it moved

    sharpened_wp = od.smoothing.filter_sharpen(
        mesh_wp.points, mesh_wp.indices, weight=0.3, iterations=iterations
    )
    assert np.allclose(sharpened_wp.numpy(), sharpened_pml, rtol=1e-5, atol=1e-5)
    one_ring_wp = od.smoothing.filter_sharpen(
        mesh_wp.points,
        mesh_wp.indices,
        weight=0.3,
        iterations=iterations,
        laplacian_operator=od.laplacian.laplacian(mesh_wp.points, mesh_wp.indices),
    )
    assert float(np.abs(one_ring_wp.numpy() - sharpened_pml).max()) > 1e-3


@pytest.mark.parametrize("iterations", [1, 3])
@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("filter_sharpen_graph_laplacian", "open3d")
def test_filter_sharpen_graph_laplacian_matches_open3d(
    request: pytest.FixtureRequest, mesh_name: str, iterations: int
) -> None:
    """
    Class A: ``method="graph_laplacian"`` is Open3D's ``filter_sharpen``, step for step.

    Open3D adds ``strength * (deg(v) * v - sum of neighbours)`` per step, the **unnormalized** graph
    Laplacian of the undirected 1-ring, and ``number_of_iterations`` repeats the step from the
    previous positions; ``method="graph_laplacian"`` is that filter, with ``weight`` its
    ``strength`` and ``iterations`` its step count. Measured, both devices: **1.2e-07 / 2.4e-07**
    at 1 / 3 steps on ``sphere_irregular`` and **4.8e-08 / 5.5e-08** on ``saddle_graded``.
    **Mutation probe:** the default unsharp mask at the same weight and one pass is **4.2e-01** and
    **3.8e-02** off -- the per-vertex degree factor no ``weight`` mapping absorbs on an irregular
    mesh -- which is asserted too.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    sharpened_o3d = np.asarray(trimesh_to_open3d(mesh_tm).filter_sharpen(iterations, 0.1).vertices)
    assert np.abs(sharpened_o3d - mesh_tm.vertices).max() > 1e-2  # non-vacuity: it moved

    sharpened_wp = od.smoothing.filter_sharpen(
        mesh_wp.points, mesh_wp.indices, weight=0.1, iterations=iterations, method="graph_laplacian"
    )
    assert np.allclose(sharpened_wp.numpy(), sharpened_o3d, rtol=1e-5, atol=1e-5)

    if iterations == 1:
        default_wp = od.smoothing.filter_sharpen(
            mesh_wp.points, mesh_wp.indices, weight=0.1, iterations=1
        )
        assert float(np.abs(default_wp.numpy() - sharpened_o3d).max()) > 1e-2
        # A caller's own graph Laplacian is the one the call would build, and no step is a copy.
        graph = od.laplacian.graph_laplacian(mesh_wp.points, mesh_wp.indices)
        given_wp = od.smoothing.filter_sharpen(
            mesh_wp.points,
            mesh_wp.indices,
            weight=0.1,
            iterations=1,
            laplacian_operator=graph,
            method="graph_laplacian",
        )
        assert np.array_equal(given_wp.numpy(), sharpened_wp.numpy())
        unstepped_wp = od.smoothing.filter_sharpen(
            mesh_wp.points, mesh_wp.indices, iterations=0, method="graph_laplacian"
        )
        assert np.array_equal(unstepped_wp.numpy(), mesh_wp.points.numpy())


def test_filter_sharpen_rejects_an_unknown_method(device: str) -> None:
    """
    Not a library comparison: ``method`` is a menu, and the graph step has no original term.

    An unknown option names the argument; ``weight_original`` scales the unsharp mask's original
    position, which the graph Laplacian step does not have, so passing it there would be ignored.
    """
    vertices_wp, faces_wp = numpy_to_warp(
        np.eye(3, dtype=np.float32), np.arange(3, dtype=np.int32), device
    )
    with pytest.raises(ValueError, match="method must be 'unsharp_mask' or 'graph_laplacian'"):
        od.smoothing.filter_sharpen(vertices_wp, faces_wp, method="open3d")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="weight_original applies to the unsharp mask only"):
        od.smoothing.filter_sharpen(
            vertices_wp, faces_wp, weight_original=2.0, method="graph_laplacian"
        )


def test_filter_sharpen_amplifies_detail(
    device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """Sharpening inverts smoothing, so it must move the mesh *away* from its smooth self."""
    sphere_tm, _sphere_tm_wp = sphere_irregular
    rng = np.random.default_rng(4)
    bumpy_np = np.asarray(sphere_tm.vertices) * (
        1.0 + rng.normal(scale=0.02, size=(sphere_tm.vertices.shape[0], 1))
    )
    vertices_wp, faces_wp = numpy_to_warp(bumpy_np, sphere_tm.faces, device)

    smoothed_np = (
        od.smoothing.filter_laplacian(
            vertices_wp,
            faces_wp,
            lamb=1.0,
            iterations=5,
            volume_constraint=False,
            laplacian_operator=od.laplacian.face_weighted_laplacian(vertices_wp, faces_wp),
        )
        .numpy()
        .astype(np.float64)
    )
    sharpened_np = (
        od.smoothing.filter_sharpen(vertices_wp, faces_wp, weight=0.5, iterations=5)
        .numpy()
        .astype(np.float64)
    )
    detail_np = bumpy_np - smoothed_np
    # The sharpened mesh is the original plus half the detail, so it is exactly that much further
    # out.
    assert np.allclose(sharpened_np, bumpy_np + 0.5 * detail_np, rtol=1e-3, atol=1e-4)
    assert np.abs(sharpened_np - smoothed_np).max() > np.abs(bumpy_np - smoothed_np).max()


def test_filter_sharpen_zero_iterations_scales_by_the_original_weight(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: with no smoothing pass the detail is zero.

    The unsharp mask is ``weight_original * p + weight * (p - smooth(p))``, and zero passes leave
    ``smooth(p) = p``, so the answer is ``weight_original * p`` exactly whatever ``weight`` is.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    out_wp = od.smoothing.filter_sharpen(
        mesh_wp.points, mesh_wp.indices, weight=0.7, weight_original=2.0, iterations=0
    )
    assert np.array_equal(out_wp.numpy(), 2.0 * mesh_wp.points.numpy())


# (name, callable) pairs; each callable takes (vertices, faces) and returns the smoothed vertex
# array a vertex-position filter produces. filter_scalar_laplacian is not among these: it smooths
# a per-vertex scalar field rather than positions and takes a values array first, a genuinely
# different signature rather than a boilerplate variation.
_SMOOTHING_VERTEX_FILTER_CASES = [
    (
        "filter_laplacian",
        lambda v, f, iterations: od.smoothing.filter_laplacian(v, f, iterations=iterations),
    ),
    (
        "filter_humphrey",
        lambda v, f, iterations: od.smoothing.filter_humphrey(v, f, iterations=iterations),
    ),
    (
        "relax_keep_volume",
        lambda v, f, iterations: od.smoothing.relax_keep_volume(v, f, iterations=iterations),
    ),
    (
        "filter_mut_dif_laplacian",
        lambda v, f, iterations: od.smoothing.filter_mut_dif_laplacian(v, f, iterations=iterations),
    ),
    (
        "filter_implicit_fairing",
        lambda v, f, iterations: od.smoothing.filter_implicit_fairing(v, f, iterations=iterations),
    ),
    (
        "filter_taubin",
        lambda v, f, iterations: od.smoothing.filter_taubin(v, f, iterations=iterations),
    ),
    (
        "filter_neighborhood_average",
        lambda v, f, iterations: od.smoothing.filter_neighborhood_average(
            v, f, iterations=iterations
        ),
    ),
    (
        "filter_two_step",
        lambda v, f, iterations: od.smoothing.filter_two_step(v, f, iterations=iterations),
    ),
]


@pytest.mark.parametrize(
    "smoothing_fn",
    [case[1] for case in _SMOOTHING_VERTEX_FILTER_CASES],
    ids=[case[0] for case in _SMOOTHING_VERTEX_FILTER_CASES],
)
def test_smoothing_zero_iterations_returns_a_copy(
    smoothing_fn: Callable[[wp.array[wp.vec3], wp.array[wp.int32], int], wp.array[wp.vec3]],
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """Not a library comparison: zero iterations is the identity for a vertex-position filter."""
    _, mesh_wp = sphere_irregular
    smoothed_wp = smoothing_fn(mesh_wp.points, mesh_wp.indices, 0)
    assert np.array_equal(smoothed_wp.numpy(), mesh_wp.points.numpy())


# filter_taubin's own case additionally requests real iterations (4), confirming the empty-mesh
# guard fires before the solve rather than merely being what a 0-iteration no-op would look like
# anyway; the other two filters keep their default iteration counts, as the original tests did.
@pytest.mark.parametrize(
    "smoothing_fn",
    [
        lambda v, f: od.smoothing.filter_taubin(v, f, iterations=4),
        lambda v, f: od.smoothing.filter_two_step(v, f),
        lambda v, f: od.smoothing.filter_sharpen(v, f),
    ],
    ids=["filter_taubin", "filter_two_step", "filter_sharpen"],
)
def test_smoothing_empty_mesh_is_a_noop(
    device: str, smoothing_fn: Callable[[wp.array[wp.vec3], wp.array[wp.int32]], wp.array[wp.vec3]]
) -> None:
    """Not a library comparison: every vertex-position filter returns nothing on an empty mesh."""
    vertices_wp = warp_empty(0, wp.vec3, device)
    faces_wp = warp_empty(0, wp.int32, device)
    assert smoothing_fn(vertices_wp, faces_wp).shape == (0,)


class _RefineKwargs(TypedDict):
    max_edge_splits: int
    max_angle_change_after_flip: float
    smooth_boundary: bool
    natural_smooth: bool
    edge_weights: str


_REFINE_KWARGS: _RefineKwargs = {
    "max_edge_splits": 3,
    "max_angle_change_after_flip": 0.5,
    "smooth_boundary": False,
    "natural_smooth": False,
    "edge_weights": "cotangent",
}


def test_filter_laplacian_leaves_a_faceless_mesh_alone(device: str) -> None:
    """
    Ordito against ordito: the volume constraint must not touch a mesh it cannot measure.

    Not a library comparison: trimesh's ``filter_laplacian`` requires a real mesh, so there is no
    reference for the degenerate input. The invariant is that a face buffer with no faces leaves
    every position exactly where it was.

    The regression this pins is specific and was introduced by moving the rescale onto the device:
    with no faces the mesh has no centre of mass, so the rescale's ``center`` is ``NaN``, and a
    "skip" spelled as a scale of ``1.0`` is ``(p - NaN) * 1 + NaN`` -- which propagates instead of
    cancelling. The skip has to decline to write at all.
    """
    positions_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    vertices_wp = points_to_warp(positions_np, device)
    faces_wp = wp.array(np.zeros(0, dtype=np.int32), dtype=wp.int32, device=device)

    smoothed_np = od.smoothing.filter_laplacian(vertices_wp, faces_wp, iterations=3).numpy()
    assert np.isfinite(smoothed_np).all()
    assert np.array_equal(smoothed_np, positions_np)


_FACELESS_FILTER_CASES = [
    (
        "filter_taubin_recompute",
        lambda v, f: od.smoothing.filter_taubin(v, f, iterations=3, recompute=True),
    ),
    ("filter_humphrey", lambda v, f: od.smoothing.filter_humphrey(v, f, iterations=3)),
    (
        "filter_neighborhood_average",
        lambda v, f: od.smoothing.filter_neighborhood_average(v, f, iterations=3),
    ),
    ("filter_implicit_fairing", lambda v, f: od.smoothing.filter_implicit_fairing(v, f)),
    ("relax_keep_volume", lambda v, f: od.smoothing.relax_keep_volume(v, f)),
    ("equalize_triangle_areas", lambda v, f: od.smoothing.equalize_triangle_areas(v, f)),
    ("filter_two_step_meshlib", lambda v, f: od.smoothing.filter_two_step(v, f, method="meshlib")),
]


@pytest.mark.parametrize(
    "smoothing_fn",
    [case[1] for case in _FACELESS_FILTER_CASES],
    ids=[case[0] for case in _FACELESS_FILTER_CASES],
)
def test_smoothing_leaves_a_faceless_point_set_alone(
    device: str, smoothing_fn: Callable[[wp.array[wp.vec3], wp.array[wp.int32]], wp.array[wp.vec3]]
) -> None:
    """
    Not a library comparison: with no face a vertex has no ring, so no filter moves it.

    Every reference library needs real faces to smooth. Unlike the empty mesh, the points exist,
    so a filter that divided by an empty ring's weight or area would write ``NaN`` over them.
    """
    positions_np = np.eye(3, dtype=np.float32)
    vertices_wp = points_to_warp(positions_np, device)
    faces_wp = warp_empty(0, wp.int32, device)
    assert np.array_equal(smoothing_fn(vertices_wp, faces_wp).numpy(), positions_np)


def test_filter_mut_dif_laplacian_leaves_a_faceless_point_set_alone(device: str) -> None:
    """
    Not a library comparison: no face, no ring, so the volume-constrained diffusion moves nothing.

    The mean diffusion coefficient has no residual to average here, so the call warns that it
    is uncertain; the positions still come back exactly.
    """
    positions_np = np.eye(3, dtype=np.float32)
    vertices_wp = points_to_warp(positions_np, device)
    faces_wp = warp_empty(0, wp.int32, device)
    with pytest.warns(UserWarning, match="mean diffusion coefficient"):
        smoothed_wp = od.smoothing.filter_mut_dif_laplacian(vertices_wp, faces_wp, iterations=3)
    assert np.array_equal(smoothed_wp.numpy(), positions_np)


@pytest.mark.parametrize("function", ["filter_laplacian", "inflate", "filter_mut_dif_laplacian"])
def test_volume_sums_arrival_order_agree_with_the_default(
    sphere_round: tuple[tm.Trimesh, wp.Mesh], function: str
) -> None:
    """
    Ordito against ordito: determinism off smooths as the default does, to rounding.

    The mode reaches the anchored volume and centre of ``filter_laplacian`` and ``inflate`` and the
    per-pass mean coefficient of ``filter_mut_dif_laplacian``, whose atomic form must be cleared
    every pass: a missing clear would add each pass's sums onto the last, far outside rounding.
    ``sphere_round`` is saddle-free, the premise ``test_filter_mut_dif_laplacian`` gives for
    comparing that filter at rounding level at all.
    """
    _, mesh_wp = sphere_round
    smooth = getattr(od.smoothing, function)
    if function == "inflate":
        fixed = smooth(mesh_wp.points, mesh_wp.indices, 0.05)
        with od.config.deterministic(False):
            arrival = smooth(mesh_wp.points, mesh_wp.indices, 0.05)
    else:
        fixed = smooth(mesh_wp.points, mesh_wp.indices, iterations=5)
        with od.config.deterministic(False):
            arrival = smooth(mesh_wp.points, mesh_wp.indices, iterations=5)
    assert np.abs(fixed.numpy() - mesh_wp.points.numpy()).max() > 1e-4
    assert np.allclose(fixed.numpy(), arrival.numpy(), rtol=1e-5, atol=1e-5)
