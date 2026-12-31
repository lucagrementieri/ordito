"""Regression tests for ``ordito.remesh`` against Trimesh (CPU reference)."""

# This file tests ``ordito.remesh``'s private passes and buffers directly.
# pyright: reportPrivateUsage=false

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal, TypedDict, cast

import igl
import manifold3d as m3
import numpy as np
import numpy.typing as npt
import open3d as o3d
import pymeshlab as ml
import pytest
import pytorch3d.ops as p3d_ops
import trimesh as tm
import warp as wp
from meshlib import mrmeshnumpy as mn
from meshlib import mrmeshpy as mm
from scipy.spatial import KDTree

import ordito as od
import ordito.typing as odt
from ordito.kernels import predicates as kernel_predicates
from ordito.kernels import remesh as kernel_remesh
from ordito.triangles import FaceQualityMetric
from tests.comparisons import (
    assert_nearest_bijection,
    assert_provenance_describes,
    assert_same_as_manifold3d,
    canonical_winding,
    hausdorff_surface_two_sided,
    lexsort_rows,
    open_edge_count,
    trimesh_outline_loops,
    undirected_edges,
)
from tests.conftest import CLOSED_MESHES, MESHES, bounds_checked
from tests.conversions import (
    bsr_to_csr,
    bsr_to_dense,
    faces_igl,
    float32_trimesh,
    manifold3d_to_trimesh,
    meshlib_bitset_to_numpy,
    meshlib_scalars_to_numpy,
    meshlib_to_trimesh,
    numpy_to_meshlib,
    numpy_to_meshlib_bitset,
    numpy_to_warp,
    open3d_to_trimesh,
    points_to_warp,
    points_to_warp_uv,
    pytorch3d_to_numpy,
    trimesh_to_manifold3d,
    trimesh_to_meshlib,
    trimesh_to_open3d,
    trimesh_to_pymeshlab,
    trimesh_to_pytorch3d,
    trimesh_to_pyvista,
    trimesh_to_warp,
    warp_empty,
    warp_to_trimesh,
)


class _RemeshKwargs(TypedDict):
    """The ``isotropic_remesh`` keywords two calls in one test share."""

    target_length: float
    iterations: int
    reproject: bool


def _max_edge_length(vertices_np: np.ndarray, faces_np: np.ndarray) -> float:
    edges = vertices_np[undirected_edges(faces_np)]
    return float(np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1).max())


def _surface_area(vertices_np: np.ndarray, faces_np: np.ndarray) -> float:
    tris = vertices_np[faces_np]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return float(np.linalg.norm(cross, axis=1).sum() * 0.5)


def _signed_volume(vertices_np: np.ndarray, faces_np: np.ndarray) -> float:
    tris = vertices_np[faces_np]
    return float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6.0)


# ---------------------------------------------------------------------------
# Helpers shared across the groups below.
#
# The four here were each defined inside one group and reached from up to five others, which only
# ever worked because Python resolves a name at call time; reordering the groups into source order
# is what made that visible. The three above them were already shared and already up here.
# ---------------------------------------------------------------------------


def _jittered_sphere(device: str, seed: int) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """Return a sphere of 20 480 faces whose jitter leaves edges to flip."""
    vertices_np, faces_np = (
        array.numpy() for array in od.creation.icosphere(subdivisions=5, device="cpu")
    )
    vertices_np = vertices_np + np.random.default_rng(seed).normal(
        scale=0.004, size=vertices_np.shape
    )
    return numpy_to_warp(vertices_np, faces_np.reshape(-1, 3), device)


_REGION_PLACES = ("front", "middle", "tail", "scattered")


def _small_region(faces: wp.array[wp.int32], place: str) -> wp.array[wp.bool]:
    """
    Return a mask of a few of the mesh's faces, at one place of the face buffer or all over.

    The scattered ones come after every face they touch, so the last face of the region's
    surroundings is one that is refined, and faces of the mesh come after it.
    """
    faces_np = faces.numpy().reshape(-1, 3)
    n = faces_np.shape[0]
    region_np = np.zeros(n, dtype=bool)
    if place == "scattered":
        last_face_np = np.zeros(faces_np.max() + 1, dtype=np.int64)
        np.maximum.at(last_face_np, faces_np, np.arange(n)[:, None])
        last_np = np.flatnonzero((last_face_np[faces_np] == np.arange(n)[:, None]).all(axis=1))
        region_np[np.random.default_rng(3).permutation(last_np[last_np < n - 1000])[:40]] = True
    else:
        start = {"front": 0, "middle": n // 2, "tail": n - 700}[place]
        region_np[start : start + 700] = True
    return wp.array(region_np, dtype=wp.bool, device=faces.device)


def _count_pieces(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record whether each region refinement cut a piece of its mesh."""
    cut_piece = od.remesh._refinement_piece
    cuts: list[bool] = []

    def recording(*args: Any) -> Any:
        cut = cut_piece(*args)
        cuts.append(cut is not None)
        return cut

    monkeypatch.setattr(od.remesh, "_refinement_piece", recording)
    return cuts


def _filled_rim(saddle_graded: tuple[tm.Trimesh, wp.Mesh]):
    """Fill ``saddle_graded``'s rim and return (vertices_wp, faces_wp, region_mask_wp)."""
    _, mesh_wp = saddle_graded
    faces_filled = od.holes.fill_min_weight(mesh_wp.points, mesh_wp.indices)
    n0 = mesh_wp.indices.size // 3
    n1 = faces_filled.size // 3
    region = np.zeros(n1, dtype=bool)
    region[n0:] = True
    region_wp = wp.array(region, dtype=wp.bool, device=mesh_wp.device)
    return mesh_wp.points, faces_filled, region_wp


def _region_max_edge(vertices_np: np.ndarray, faces_np: np.ndarray, region_np: np.ndarray):
    edges = undirected_edges(faces_np)
    face_of_edge = np.repeat(np.arange(faces_np.shape[0]), 3)
    lengths = np.linalg.norm(vertices_np[edges[:, 0]] - vertices_np[edges[:, 1]], axis=1)
    in_region = region_np[face_of_edge]
    return float(lengths[in_region].max()) if in_region.any() else 0.0


def _icosphere_wp(device: str, subdivisions: int = 3):
    """
    Build an icosphere at a caller-chosen subdivision: ``(trimesh, vertices_wp, faces_wp)``.

    Parametrized over ``subdivisions``, which is exactly what a fixture cannot be -- ``icosphere``
    and ``icosphere_coarse`` in ``conftest.py`` pin 3 and 2, and this file's decimation tests sweep
    2 through 4. So it stays a builder, and its job is only to pair the trimesh with the buffers
    ``numpy_to_warp`` uploads.
    """
    sphere = tm.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    vertices, faces = numpy_to_warp(sphere.vertices, sphere.faces, device)
    return sphere, vertices, faces


def _degenerate_face_count(vertices_np: np.ndarray, faces_np: np.ndarray) -> int:
    """Faces with exactly zero area -- a repeated index or two coincident corners."""
    triangles = vertices_np[faces_np]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return int((np.linalg.norm(cross, axis=1) == 0.0).sum())


# ======================================================================================
# Isotropic explicit remeshing (isotropic_remesh)
#
# Reference: meshlib ``mrmeshpy.remesh`` (``_ml`` suffix) for the edge-length spread; the rest are
# metric/topological invariants (edge concentration, Hausdorff, manifoldness,
# feature/boundary preservation). Outputs never match a reference vertex-for-vertex.
# ======================================================================================


def _edge_lengths(vertices_np: np.ndarray, faces_np: np.ndarray) -> np.ndarray:
    edges = vertices_np[np.unique(undirected_edges(faces_np), axis=0)]
    return np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1)


def _meshlib_remesh_spread(vertices_np: np.ndarray, faces_np: np.ndarray, target: float) -> float:
    """
    Coefficient of variation (std / mean) of meshlib remesh at ``target``.

    ``pack()`` is mandatory and skipping it is silent: ``mm.remesh`` retires faces in place, so
    ``getNumpyFaces`` returns ``last_valid_face_id + 1`` rows rather than ``numValidFaces()``, and
    the difference is all-zero padding. Measured on ``icosphere(3)`` at half the mean edge: **12 800
    rows of which 7 696 are ``[0, 0, 0]``**, against 5 104 real faces. Those rows contribute a
    zero-length edge ``(0, 0)`` to the edge set, which deflates the reference's mean and inflates
    the very spread this function exists to report -- i.e. it makes the bound below *looser*, in
    ordito's favour, which is the direction nothing would notice. The effect happens to be small,
    because ``np.unique`` collapses all 7 696 padding rows into that one edge: CV **0.2525 ->
    0.2522**. The fix is for the reading to be right, not because the number moved.
    """
    mesh_ml = numpy_to_meshlib(vertices_np, faces_np)
    settings = mm.RemeshSettings()
    settings.targetEdgeLen = float(target)
    settings.projectOnOriginalMesh = True
    mm.remesh(mesh_ml, settings)
    mesh_ml.pack()
    vertices_ml = mn.getNumpyVerts(mesh_ml)
    faces_ml = mn.getNumpyFaces(mesh_ml.topology)
    assert faces_ml.shape[0] == mesh_ml.topology.numValidFaces()
    lengths_ml = _edge_lengths(np.asarray(vertices_ml), np.asarray(faces_ml))
    return float(lengths_ml.std() / lengths_ml.mean())


def _graded_patch(n: int = 96, ratio: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a saddle patch whose ``x`` spacing varies by ``ratio``: anisotropic, valence-perfect.

    The shape ``benchmarks/meshes.py`` calls ``saddle_graded``, reduced to test size. Every interior
    vertex has valence exactly 6 and the triangulation is already Delaunay, so neither a
    valence-driven flip nor a Delaunay flip can see the anisotropy -- only the collapse and the
    *area-equalizing* tangential relaxation can remove it. That combination is what makes this the
    input the remesher's stages are individually blind to, and it is why it is worth a test.
    """
    t_np = np.linspace(0.0, 1.0, n) ** 2.0  # quadratic spacing -> strong grading along x
    x_np = t_np * ratio
    y_np = np.linspace(0.0, ratio, n)
    x_grid, y_grid = np.meshgrid(x_np, y_np, indexing="ij")
    z_grid = 0.02 * (x_grid**2 - y_grid**2) / ratio
    vertices = np.column_stack([x_grid.ravel(), y_grid.ravel(), z_grid.ravel()]).astype(np.float64)
    return vertices, _grid_faces(n)


def _grid_faces(n: int) -> np.ndarray:
    """Return the faces of an ``n x n`` row-major grid, each cell cut on ``a``-``a + n + 1``."""
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            faces += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    return np.ascontiguousarray(faces, dtype=np.int32)


def _icosphere_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Clean closed control input, as plain NumPy arrays."""
    sphere = tm.creation.icosphere(subdivisions=3, radius=1.0)
    return (
        np.ascontiguousarray(sphere.vertices, dtype=np.float64),
        np.ascontiguousarray(sphere.faces, dtype=np.int32),
    )


def _worst_aspect_ratio(vertices_np: np.ndarray, faces_np: np.ndarray) -> float:
    """Longest / shortest edge over the non-degenerate faces (``inf`` if any is degenerate)."""
    triangles = vertices_np[faces_np]
    lengths = np.linalg.norm(
        np.stack(
            [
                triangles[:, 1] - triangles[:, 0],
                triangles[:, 2] - triangles[:, 1],
                triangles[:, 0] - triangles[:, 2],
            ],
            axis=1,
        ),
        axis=2,
    )
    if (lengths.min(axis=1) == 0.0).any():
        return float("inf")
    return float((lengths.max(axis=1) / lengths.min(axis=1)).max())


def test_remesh_emits_no_degenerate_faces(device: str) -> None:
    """
    No output face may have exactly zero area, on a clean *and* a badly graded input.

    This is the regression gate for two bugs the pymeshlab benchmark reference exposed, neither of
    which any other assertion in this file would catch -- they all run on clean closed icospheres:

    * ``valence_flip_candidates`` flipped on the valence objective alone. Convexity makes a flip
      legal but bounds nothing about the shape it produces, so on a graded mesh it turned slivers
      into worse slivers and in float32 landed on exactly-zero area: **2 738 of 84 406 faces** on a
      ``saddle_graded``-shaped patch. It now rejects a flip that would create a degenerate triangle
      or increase the worse aspect ratio of the pair.
    The second gap this input exposed -- ``_smooth_pass`` computing the **unweighted** one-ring
    centroid while ``isotropic_remesh``'s Notes promise the area-equalizing form -- is now closed;
    see ``test_smooth_pass_is_the_area_weighted_centroid`` for the property and
    ``kernels/remesh.accumulate_one_ring`` for what it bought. This test keeps asserting only the
    degeneracy and do-no-harm properties, which is what it is the gate for.
    """
    for label, (vertices_np, faces_np) in (
        ("icosphere", _icosphere_arrays()),
        ("graded_patch", _graded_patch()),
    ):
        vertices_wp = points_to_warp(vertices_np, device)
        faces_wp = wp.array(
            np.ascontiguousarray(faces_np.reshape(-1), dtype=np.int32),
            dtype=wp.int32,
            device=device,
        )
        target = float(od.edges.mean_edge_length(vertices_wp, faces_wp))
        out_vertices, out_faces = od.remesh.isotropic_remesh(
            vertices_wp, faces_wp, target_length=target, iterations=3
        )
        out_vertices_np = out_vertices.numpy().astype(np.float64)
        out_faces_np = out_faces.numpy().reshape(-1, 3)
        assert _degenerate_face_count(out_vertices_np, out_faces_np) == 0, label
        # And it must never leave the mesh worse-shaped than it found it.
        assert _worst_aspect_ratio(out_vertices_np, out_faces_np) < 2.0 * _worst_aspect_ratio(
            vertices_np, faces_np
        ), label


def _area_weighted_ring_centroid(
    vertices_np: npt.NDArray[np.float64], faces_np: npt.NDArray[np.int32]
) -> npt.NDArray[np.float64]:
    """Botsch-Kobbelt's relaxation target: each one-ring neighbour weighted by its own area."""
    triangles = vertices_np[faces_np]
    areas = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    )
    vertex_area = np.zeros(len(vertices_np))
    for corner in range(3):
        np.add.at(vertex_area, faces_np[:, corner], areas / 3.0)
    edges = undirected_edges(faces_np.reshape(-1, 3))
    ring_sum = np.zeros_like(vertices_np)
    ring_weight = np.zeros(len(vertices_np))
    for u, v in edges:
        ring_sum[u] += vertex_area[v] * vertices_np[v]
        ring_weight[u] += vertex_area[v]
        ring_sum[v] += vertex_area[u] * vertices_np[u]
        ring_weight[v] += vertex_area[u]
    centroid = np.zeros_like(vertices_np)
    live = ring_weight > 0.0
    centroid[live] = ring_sum[live] / ring_weight[live][:, None]
    return centroid


def test_smooth_pass_is_the_area_weighted_centroid(device: str) -> None:
    """
    Not a library comparison: the oracle is the relaxation formula, which no reference exposes.

    ``isotropic_remesh``'s Notes promise the *area-equalizing* tangential relaxation of
    Botsch-Kobbelt -- each one-ring neighbour weighted by its own barycentric area -- and for a long
    time the code computed the plain unweighted centroid instead. The two differ only where the
    sampling is uneven, which is exactly the input the stage exists for and exactly the input the
    closed, well-shaped fixtures cannot supply, so the gap survived every end-to-end assertion in
    this file. Hence a direct, hand-computable check on the one pass, on the graded patch.

    The tangential projection is checked at the same time: the relaxed position must differ from the
    raw centroid only along the vertex normal.
    """
    vertices_np, faces_np = _graded_patch(n=48)
    vertices_wp = points_to_warp(vertices_np, device)
    faces_wp = wp.array(
        np.ascontiguousarray(faces_np.reshape(-1), dtype=np.int32), dtype=wp.int32, device=device
    )
    codes_wp = od.remesh._edge_incidence(
        faces_wp, vertices_wp.size, vertices=vertices_wp, feature=wp.float32(math.radians(30.0))
    ).feature_count
    assert codes_wp is not None
    relaxed_np = od.remesh._smooth_pass(vertices_wp, faces_wp, codes_wp).numpy().astype(np.float64)

    positions_np = vertices_wp.numpy().astype(np.float64)
    free = codes_wp.numpy() == 0
    assert free.sum() > 1000  # non-vacuity: the pass has a real interior to move

    normals_np = od.normals.vertex_normals(vertices_wp, faces_wp).numpy().astype(np.float64)
    delta = _area_weighted_ring_centroid(positions_np, faces_np) - positions_np
    expected = positions_np + delta - np.einsum("ij,ij->i", delta, normals_np)[:, None] * normals_np

    assert np.allclose(relaxed_np[free], expected[free], rtol=1e-4, atol=1e-4)
    # Pinned vertices do not move at all, whatever the ring says.
    assert np.array_equal(relaxed_np[~free], positions_np[~free])
    # And the weighting is what is being checked: the *unweighted* centroid is a different answer
    # here, so a regression to it would fail the comparison above rather than pass it vacuously.
    unweighted = np.zeros_like(positions_np)
    degree = np.zeros(len(positions_np))
    for u, v in undirected_edges(faces_np.reshape(-1, 3)):
        unweighted[u] += positions_np[v]
        unweighted[v] += positions_np[u]
        degree[u] += 1.0
        degree[v] += 1.0
    unweighted[degree > 0] /= degree[degree > 0][:, None]
    assert not np.allclose(
        unweighted[free], _area_weighted_ring_centroid(positions_np, faces_np)[free], atol=1e-3
    )


def test_smooth_pass_vetoes_a_move_that_would_fold_a_face(device: str) -> None:
    """
    Not a library comparison: the fold veto's own contract, on the link shape that can reach it.

    A tangential step to a *convex combination* of the one ring can never leave a **convex** link
    polygon, so on every well-shaped fixture in this file the veto is unreachable by construction
    and a test built on one of them would assert nothing. It takes a strongly non-convex link --
    here a deep notch of three near neighbours opposite three far ones, so the area weights, which
    the far neighbours dominate, pull the centroid across the notch -- and then the unguarded step
    inverts three of the six incident faces.

    The vertex must therefore keep its position exactly, which is what ``smooth_free_vertices``
    promises when ``move_flips_normal`` rejects a proposal.
    """
    ring = [
        (2.1775, 2.9487),
        (0.7503, 6.7468),
        (-0.241, 0.0305),
        (0.425, -0.8692),
        (0.4578, -0.3791),
        (6.9468, -1.2066),
    ]
    vertices_np = np.array([(0.0, 0.0, 0.0), *[(x, y, 0.0) for x, y in ring]], dtype=np.float64)
    faces_np = np.ascontiguousarray(
        [[0, 1 + i, 1 + (i + 1) % len(ring)] for i in range(len(ring))], dtype=np.int32
    )
    vertices_wp = points_to_warp(vertices_np, device)
    faces_wp = wp.array(
        np.ascontiguousarray(faces_np.reshape(-1), dtype=np.int32), dtype=wp.int32, device=device
    )
    codes_wp = od.remesh._edge_incidence(
        faces_wp, vertices_wp.size, vertices=vertices_wp, feature=wp.float32(math.radians(30.0))
    ).feature_count
    assert codes_wp is not None
    assert codes_wp.numpy()[0] == 0  # the centre is FREE, so only the veto can hold it still

    # Non-vacuity: the proposal this pass would otherwise commit really does invert incident faces.
    centroid = _area_weighted_ring_centroid(vertices_np, faces_np)[0]
    folded = 0
    for triangle in faces_np:
        before = vertices_np[triangle]
        after = before.copy()
        after[list(triangle).index(0)] = centroid
        normal_before = np.cross(before[1] - before[0], before[2] - before[0])
        normal_after = np.cross(after[1] - after[0], after[2] - after[0])
        length_after = np.linalg.norm(normal_after)
        if (
            length_after == 0.0
            or np.dot(normal_before / np.linalg.norm(normal_before), normal_after / length_after)
            < 0.2
        ):
            folded += 1
    assert folded == 3

    relaxed_np = od.remesh._smooth_pass(vertices_wp, faces_wp, codes_wp).numpy().astype(np.float64)
    assert np.array_equal(relaxed_np, vertices_wp.numpy().astype(np.float64))


@pytest.mark.parity("isotropic_remesh", "meshlib")
@pytest.mark.parametrize(
    ("mesh_name", "target_scale", "spread_bound"), [("icosphere", 0.5, 0.5), ("graded", 1.0, 0.85)]
)
def test_remesh_edge_concentration(
    device: str, mesh_name: str, target_scale: float, spread_bound: float
) -> None:
    """
    Class C (a spread statistic): both remeshes hit the requested target, ordito more tightly.

    No correspondence exists -- the two run different stopping rules (a fixed ``iterations`` x five
    parallel passes against a serial local-operation queue), so they return different meshes -- and
    what is comparable is how well each concentrates its edge lengths around the *requested* target.

    **The graded arm is the one that carries the claim, and a uniform fixture alone cannot.** On an
    already-uniform sphere every stage of the remesher agrees about what to do, so the comparison
    measures almost nothing about the stages individually; on a patch whose spacing varies 60x it
    separates them. Measured over five repetitions on both devices -- identical to four decimals
    every time, so these bounds are set by the reference drifting, not by run-to-run noise:

    | | ``icosphere(3)`` @ 0.5x | graded patch @ 1.0x |
    |---|---|---|
    | ordito coefficient of variation | 0.0419 | 0.1227 |
    | meshlib CV (the reference) | 0.2522 | 0.1994 |
    | ratio, against the bound here | 0.166 vs 0.5 (**3.0x**) | 0.615 vs 0.85 (**1.4x**) |
    | mean / target | 0.9975 | 1.0029 |
    | fraction in ``[0.7, 1.4] x`` target | 1.0000 | 0.9941 |

    **Bug class excluded:** a remesh that converges to the wrong length scale, or that reaches the
    mean by mixing very long and very short edges rather than by equalizing them.

    **Mutation probe, run by disabling one stage at a time and naming the assert each trips:** the
    *input* mesh scores a ratio of 1.99 and 0.68 in band, failing both; disabling ``collapse`` gives
    1.29 and disabling ``split`` 1.37, each failing the spread bound; disabling ``smooth`` fails
    **both** asserts independently -- ratio 0.928 against the 0.85 bound, and 0.9495 in band against
    0.95. **The spread bound is the robust half of that pair and the reason it is 0.85 rather than
    a rounder 1.0**: at 1.0 this test would pass with the area-equalizing relaxation switched off
    entirely, and the in-band assert alone clears the mutant by 0.0005, which is not a margin. Only
    ``swap`` can be disabled without tripping anything.

    **And the mean-band assert is vacuous on the graded arm** -- its input already sits at 0.9981 of
    the target, because grading redistributes edge lengths without changing their mean -- so there
    the spread bound and the in-band fraction are the whole test. On the icosphere arm it is the
    other way round: the input sits at 2.0x target, so a do-nothing pass fails the mean outright.
    """
    if mesh_name == "icosphere":
        sphere, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=3)
        reference_vertices, reference_faces = sphere.vertices, sphere.faces
    else:
        reference_vertices, reference_faces = _graded_patch(n=48)
        vertices_wp, faces_wp = numpy_to_warp(reference_vertices, reference_faces, device)
    target = target_scale * od.edges.mean_edge_length(vertices_wp, faces_wp)

    out_vertices, out_faces = od.remesh.isotropic_remesh(
        vertices_wp, faces_wp, target_length=target, iterations=10
    )
    vertices_np = out_vertices.numpy().astype(np.float64)
    faces_np = out_faces.numpy().reshape(-1, 3)
    lengths = _edge_lengths(vertices_np, faces_np)

    assert abs(lengths.mean() / target - 1.0) < 0.05  # mean within 5% of target
    in_band = np.mean((lengths >= 0.7 * target) & (lengths <= 1.4 * target))
    assert in_band >= 0.95
    spread_ml = _meshlib_remesh_spread(reference_vertices, reference_faces, target)
    assert 0.0 < spread_ml < 1.0  # non-vacuity: the reference produced a real remesh
    assert lengths.std() / lengths.mean() <= spread_bound * spread_ml


def test_remesh_preserves_the_topology_and_stays_near_the_surface(device: str) -> None:
    """
    Not a library comparison: a remeshed sphere stays a closed genus-0 surface on the input.

    Watertight, Euler characteristic 2, volume within a few percent of the unit sphere's, and a
    two-sided surface distance to the input under the target length -- reprojection's job.
    """
    sphere, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=3)
    target = 0.5 * od.edges.mean_edge_length(vertices_wp, faces_wp)

    out_vertices, out_faces = od.remesh.isotropic_remesh(
        vertices_wp, faces_wp, target_length=target, iterations=10
    )
    mesh_out = warp_to_trimesh(out_vertices, out_faces)
    assert od.validation.is_watertight(out_vertices, out_faces)
    assert mesh_out.euler_number == 2  # genus 0
    # Volume of the unit sphere is preserved to a few percent.
    assert abs(mesh_out.volume - 4.0 / 3.0 * np.pi) / (4.0 / 3.0 * np.pi) < 0.05
    hausdorff = hausdorff_surface_two_sided(
        sphere.vertices,
        sphere.faces,
        out_vertices.numpy().astype(np.float64),
        out_faces.numpy().reshape(-1, 3),
    )
    # Reprojection keeps the remesh close to the original surface (well under the target length).
    assert hausdorff < target


def test_remesh_hollow_shell_manifold(sphere_irregular_hollow: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: remeshing a non-convex shell must not tear or self-weld it.

    trimesh supplies the manifoldness and genus checks. The fixture is the point: a cavity
    gives the collapse pass two surfaces close enough to merge if it ignores connectivity.
    """
    mesh_tm, mesh_wp = sphere_irregular_hollow
    vertices_wp = wp.clone(mesh_wp.points)
    faces_wp = wp.clone(mesh_wp.indices)
    target = 0.5 * od.edges.mean_edge_length(vertices_wp, faces_wp)

    out_vertices, out_faces = od.remesh.isotropic_remesh(
        vertices_wp, faces_wp, target_length=target, iterations=8
    )
    mesh_out = warp_to_trimesh(out_vertices, out_faces)
    assert od.validation.is_watertight(out_vertices, out_faces)
    # Two nested shells: Euler characteristic 4 (two genus-0 shells) is preserved.
    assert mesh_out.euler_number == mesh_tm.euler_number


def test_remesh_feature_preservation(cave_cube: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: corners where three creases meet are frozen in place.

    Premise, and why the fixture is ``cave_cube``: exact creases meeting at known corners. The
    irregular fixtures have no exact crease to preserve.
    """
    _mesh_tm, mesh_wp = cave_cube
    vertices_wp = wp.clone(mesh_wp.points)
    faces_wp = wp.clone(mesh_wp.indices)
    target = 0.4 * od.edges.mean_edge_length(vertices_wp, faces_wp)

    out_vertices, _ = od.remesh.isotropic_remesh(
        vertices_wp, faces_wp, target_length=target, iterations=8, feature_angle=30.0
    )
    vertices_np = out_vertices.numpy().astype(np.float64)
    # The 8 outer cube corners (frozen CORNER vertices) survive at their exact positions.
    outer_corners = np.array(
        [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
    )
    for corner in outer_corners:
        assert np.min(np.linalg.norm(vertices_np - corner, axis=1)) < 1e-6


def test_remesh_boundary_preservation(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    _mesh_tm, mesh_wp = saddle_graded
    vertices_wp = wp.clone(mesh_wp.points)
    faces_wp = wp.clone(mesh_wp.indices)
    n_loops_before = len(warp_to_trimesh(mesh_wp.points, mesh_wp.indices).outline().entities)
    target = 0.5 * od.edges.mean_edge_length(vertices_wp, faces_wp)

    out_vertices, out_faces = od.remesh.isotropic_remesh(
        vertices_wp, faces_wp, target_length=target, iterations=8
    )
    mesh_out = warp_to_trimesh(out_vertices, out_faces)
    # The open boundary is still a single closed loop (the disk boundary is preserved).
    assert len(mesh_out.outline().entities) == n_loops_before


def test_remesh_flags_off(device: str) -> None:
    _sphere, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=2)
    n_faces_before = faces_wp.size // 3
    # Collapse-only (no split/swap/smooth/reproject) can only reduce the face count.
    out_vertices, out_faces = od.remesh.isotropic_remesh(
        vertices_wp,
        faces_wp,
        target_length=10.0 * od.edges.mean_edge_length(vertices_wp, faces_wp),
        iterations=5,
        split=False,
        swap=False,
        smooth=False,
        reproject=False,
    )
    assert out_faces.size // 3 <= n_faces_before
    assert od.validation.is_watertight(out_vertices, out_faces)


def test_collapse_pass_commits_a_useful_fraction_on_a_structured_patch(device: str) -> None:
    """
    The collapse stage removes a real fraction of a grid patch's vertices, not a handful.

    Not a library comparison: this is a claim about ordito's own parallel independent set, and no
    reference exposes one pass of a collapse stage. The independent set is chosen by an atomic-min
    lock over each candidate's two closed 1-rings, and the *key* it locks by decides how much a
    pass commits. ``edges_unique`` orders edges lexicographically by endpoint index, which on a
    structured mesh is spatially monotone, and a monotone key field has essentially one local
    minimum -- so a lock keyed by the raw edge index commits **one** collapse per pass however many
    candidates there are. ``kernels/remesh.py``'s ``scramble_index`` breaks that correlation.

    A grid patch is the input that exposes it, which is why this test does not use a sphere
    fixture. **Mutation probe, measured on this box:** with the raw index restored as the key,
    ``_collapse_pass`` removes exactly **5** vertices at both ``32 x 32`` (1 024 vertices) and
    ``68 x 68`` (4 624) against **171** and **733** hashed -- so the 10 % bound below sits 20x
    above the broken answer and is insensitive to the mesh size, where an absolute count would not
    be. Every other ``isotropic_remesh`` test passed against the broken version, which is how it
    survived; a claim about the input's shape is a claim an assert can carry cheaply.
    """
    vertices_wp, faces_wp = od.creation.grid(count=(68, 68), extents=(1.0, 1.0), device=device)
    n_vertices = vertices_wp.size
    target = 2.0 * od.edges.mean_edge_length(vertices_wp, faces_wp)
    low, high = od.remesh._length_bands(None, target, n_vertices, device)

    out_vertices, out_faces, _incidence, _low = od.remesh._collapse_pass(
        vertices_wp, faces_wp, low, high, wp.float32(math.radians(30.0))
    )
    removed = n_vertices - out_vertices.size
    assert removed >= 0.1 * n_vertices, f"collapse stage removed only {removed} of {n_vertices}"
    # The pass must still leave a valid mesh: no degenerate faces, boundary loop intact.
    faces_np = out_faces.numpy().reshape(-1, 3)
    assert np.all(faces_np[:, 0] != faces_np[:, 1])
    assert np.all(faces_np[:, 1] != faces_np[:, 2])
    assert np.all(faces_np[:, 0] != faces_np[:, 2])
    assert len(trimesh_outline_loops(warp_to_trimesh(out_vertices, out_faces))) == 1


def _graded_height_field(n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Return ``z = x^2 - y^2`` over an ``n x n`` grid graded towards its centre, as host arrays.

    ``(vertices, faces)``: ``(n * n, 3)`` float64 positions and a flat triangle index buffer. The
    grading (sample spacing growing with the cube of the distance from the centre) makes it the
    input that breaks a collapse guard: long thin faces on the rim, tiny ones in the middle, and
    every quadric of the flat outer region close to singular. It is a height field, so every face
    projects to the xy-plane with one winding.
    """
    samples = np.sign(np.linspace(-1.0, 1.0, n)) * np.abs(np.linspace(-1.0, 1.0, n)) ** 3
    x_np, y_np = np.meshgrid(samples, samples, indexing="ij")
    vertices_np = np.stack([x_np, y_np, x_np * x_np - y_np * y_np], axis=-1).reshape(-1, 3)
    index_np = np.arange(n * n).reshape(n, n)
    faces_np = np.stack(
        [
            index_np[:-1, :-1],
            index_np[:-1, 1:],
            index_np[1:, :-1],
            index_np[:-1, 1:],
            index_np[1:, 1:],
            index_np[1:, :-1],
        ],
        axis=-1,
    ).reshape(-1)
    return vertices_np, faces_np.astype(np.int32)


def test_collapse_pass_vetoes_a_collapse_that_would_fold_a_face(device: str) -> None:
    """
    The collapse stage rejects a collapse that inverts an incident face, as the quadric one does.

    Not a library comparison: no reference exposes one pass of a collapse stage, and this is a
    claim about ordito's own guard. ``collapse_candidates`` shares ``collapse_survivor`` and
    ``satisfies_link_condition`` with ``quadric_collapse_candidates`` precisely because a
    duplicated *decision rule* is a correctness hazard, and for a long time it did not share the
    fold veto -- the link condition is topological and the anti-oscillation walk bounds *lengths*,
    so nothing else in the kernel notices a fold.

    **A strongly graded patch is the input that exposes it**, which is why this builds one rather
    than using a sphere fixture: on a well-shaped mesh no candidate collapse folds a face and the
    assertion is vacuous.

    **The assertion is the invariant a fold breaks, not a quality statistic.** The patch is a
    *height field* -- ``z = x^2 - y^2`` sampled on a graded grid -- so every face's projection to
    the xy-plane carries the same winding, and a collapse moves a vertex to an edge midpoint, whose
    projection is the midpoint of the projections. A surviving face with the opposite projected
    winding is therefore folded, exactly. Mutation probe against a baseline worktree: removing the
    veto leaves **9 folded faces of 30 450** where the guard leaves **0 of 30 502**. A
    minimum-area assertion was tried first and is *not* usable -- the fold produces an exactly
    zero-area face only at some targets, and at this one both arms bottom out around 5e-12, so the
    probe passed against the broken code.
    """
    vertices_wp, faces_wp = numpy_to_warp(*_graded_height_field(133), device)

    n_vertices = vertices_wp.size
    target = 2.0 * od.edges.mean_edge_length(vertices_wp, faces_wp)
    low, high = od.remesh._length_bands(None, target, n_vertices, device)
    out_vertices, out_faces, _incidence, _low = od.remesh._collapse_pass(
        vertices_wp, faces_wp, low, high, wp.float32(math.radians(30.0))
    )

    # The stage must have done real work, or the guard was never reached.
    assert out_vertices.size < n_vertices

    triangles_np = out_vertices.numpy()[out_faces.numpy().reshape(-1, 3)]
    edge_a_np = triangles_np[:, 1] - triangles_np[:, 0]
    edge_b_np = triangles_np[:, 2] - triangles_np[:, 0]
    projected_np = edge_a_np[:, 0] * edge_b_np[:, 1] - edge_b_np[:, 0] * edge_a_np[:, 1]
    # Every input face projects with one winding; a survivor carrying the other one is folded.
    assert not (np.any(projected_np > 0.0) and np.any(projected_np < 0.0))


def test_collapse_pass_hands_over_the_topology_of_the_faces_it_returns(device: str) -> None:
    """
    A collapse loop that stops hands over its last pass's topology, cut to the returned mesh.

    Class A: the unique edges and the corner map equal trimesh's ``edges_unique`` and
    ``edges_unique_inverse`` of the returned faces as returned (ordito's rows are trimesh's order),
    and each edge's face count is the number of corners naming it. The loop runs on buffers sized
    for its input, its corner sort over the whole width with a padded tail, so a live prefix cut at
    the wrong count, or a padded key sorted into the live rows, shows here as rows that are not the
    returned faces' edges. The grid at twice its mean edge runs committing passes before the one
    that stops the loop, so the topology handed over is not the input's. Mutation probes: padding
    the dead corners with key 0 sorts one into the first row, and cutting at the capacity hands
    over 5 766 rows for 774 edges; the row comparison fails on both.
    """
    vertices_wp, faces_wp = od.creation.grid(count=(32, 32), extents=(1.0, 1.0), device=device)
    target = 2.0 * od.edges.mean_edge_length(vertices_wp, faces_wp)
    low, high = od.remesh._length_bands(None, target, vertices_wp.size, device)

    out_vertices, out_faces, incidence, _low = od.remesh._collapse_pass(
        vertices_wp, faces_wp, low, high, wp.float32(math.radians(30.0)), max_passes=20
    )

    assert out_faces.size < faces_wp.size
    assert incidence is not None
    mesh_tm = warp_to_trimesh(out_vertices, out_faces)
    assert np.array_equal(incidence.unique_edges.numpy(), mesh_tm.edges_unique)
    assert np.array_equal(incidence.inverse.numpy(), mesh_tm.edges_unique_inverse)
    counts_np = np.bincount(mesh_tm.edges_unique_inverse, minlength=len(mesh_tm.edges_unique))
    assert np.array_equal(incidence.face_count.numpy(), counts_np)


def test_collapse_pass_that_commits_nothing_returns_its_input(device: str) -> None:
    """
    A collapse loop whose first pass commits nothing returns its input, unreferenced vertex kept.

    Not a library comparison: this is a claim about the loop's stopping rule, and no reference
    exposes one. Every pass ends in a compaction that drops the vertices no face names, and a pass
    that committed nothing must discard it: the loop's result is then its input exactly. The
    unreferenced vertex is what tells the two apart, since compacting an identity remap keeps
    every other vertex where it was. Mutation probe: a pass that always takes its compaction fails
    the vertex comparison.
    """
    vertices_wp, faces_wp = od.creation.grid(count=(8, 8), extents=(1.0, 1.0), device=device)
    vertices_np = np.vstack([vertices_wp.numpy(), [[5.0, 5.0, 5.0]]]).astype(np.float32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_wp.numpy(), device)
    target = 0.01 * od.edges.mean_edge_length(vertices_wp, faces_wp)
    low, high = od.remesh._length_bands(None, target, vertices_wp.size, device)

    out_vertices, out_faces, incidence, _low = od.remesh._collapse_pass(
        vertices_wp, faces_wp, low, high, wp.float32(math.radians(30.0))
    )

    assert incidence is not None
    assert np.array_equal(out_vertices.numpy(), vertices_np)
    assert np.array_equal(out_faces.numpy(), faces_wp.numpy())


def test_remesh_adaptive_sizing_field_grades_the_result(device: str) -> None:
    """
    A graded sizing field produces a graded mesh: achieved edge length tracks the requested one.

    Asserted against the *input field* rather than against a reference, because the pymeshlab row
    for this group is a documented D2 exemption (see its ``noparity`` reason) and MeshLab's
    ``adaptive`` derives its own field from curvature rather than accepting one. The correlation is
    what the feature claims; the low-z/high-z ratio is the same claim in a form that a uniform
    remesher would fail outright, since it returns ~1.0 there.
    """
    sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=3)
    target = 0.06
    height = sphere_tm.vertices[:, 2]
    fraction = (height - height.min()) / np.ptp(height)
    # 0.3x the target at the bottom rising to 2.0x at the top.
    field_np = ((0.3 + 1.7 * fraction) * target).astype(np.float32)
    field_wp = wp.array(np.ascontiguousarray(field_np), dtype=wp.float32, device=device)

    out_vertices, out_faces = od.remesh.isotropic_remesh(
        vertices_wp, faces_wp, target_length=field_wp, iterations=3
    )
    points_np = out_vertices.numpy().astype(np.float64)
    faces_np = out_faces.numpy().reshape(-1, 3)
    pairs = np.concatenate([faces_np[:, [0, 1]], faces_np[:, [1, 2]], faces_np[:, [2, 0]]])
    achieved = np.linalg.norm(points_np[pairs[:, 0]] - points_np[pairs[:, 1]], axis=1)
    midpoints = points_np[pairs].mean(axis=1)
    requested = field_np[KDTree(sphere_tm.vertices).query(midpoints)[1]]

    # Anti-vacuity: the remesh must have actually rebuilt the mesh.
    assert faces_np.shape[0] > faces_wp.size // 3
    # Monotone association between requested and achieved length. Measured 0.92 Spearman; a uniform
    # remesh of the same mesh scores ~0 here because ``achieved`` would not vary with ``requested``.
    order_requested = np.argsort(np.argsort(requested))
    order_achieved = np.argsort(np.argsort(achieved))
    spearman = np.corrcoef(order_requested, order_achieved)[0, 1]
    assert spearman > 0.8, spearman
    # And the coarse half really is coarser. Measured ratio 2.60 against a field ratio of ~3.
    low = achieved[midpoints[:, 2] < np.median(midpoints[:, 2])].mean()
    high = achieved[midpoints[:, 2] >= np.median(midpoints[:, 2])].mean()
    assert high / low > 1.8, (low, high)


def test_remesh_constant_sizing_field_reproduces_the_scalar_target(device: str) -> None:
    """
    A constant field gives the scalar path's *topology exactly* and its positions to 1.2e-05.

    The regression guard for the widening: if the array path diverged structurally from the scalar
    one, the face buffers would differ. They do not — ``np.array_equal`` holds — and the residual
    position gap is the float rounding of the threshold documented in ``isotropic_remesh``'s Notes
    (``4/3 * t`` formed per vertex in ``float32`` against Python ``float64`` narrowed once). The
    tolerance here is 4x the measured 1.2e-05 on a mesh of extent 2.0, not a free parameter.
    """
    sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=3)
    target = 0.06
    constant_wp = wp.array(
        np.full(len(sphere_tm.vertices), target, dtype=np.float32), dtype=wp.float32, device=device
    )

    scalar_v, scalar_f = od.remesh.isotropic_remesh(
        vertices_wp, faces_wp, target_length=target, iterations=3
    )
    field_v, field_f = od.remesh.isotropic_remesh(
        vertices_wp, faces_wp, target_length=constant_wp, iterations=3
    )

    assert scalar_f.size > faces_wp.size  # anti-vacuity
    assert np.array_equal(field_f.numpy(), scalar_f.numpy())
    assert np.abs(field_v.numpy() - scalar_v.numpy()).max() < 5e-5


@pytest.mark.parametrize("divisor", [3.0, 10.0])
def test_remesh_max_deviation_bounds_the_surface_distance(device: str, divisor: float) -> None:
    """
    ``max_deviation`` bounds the result's distance to the input, measured with the query it uses.

    The bound is asserted against
    [`closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh] — the same
    ``wp.mesh_query_point_no_sign`` the clamp is built on, so this is the function's actual contract
    and it holds to 1.4e-07. It is deliberately *not* asserted against trimesh: the two queries
    disagree by up to 2.1e-05 in absolute terms, so a trimesh-side assert reads 1.37x the bound at a
    bound of 1.07e-04 and would fail for a reason that is not a defect here (see the Notes on
    ``isotropic_remesh`` and the ``reproject`` stage, which has always used the same query).

    ``divisor`` is parametrized so one case binds moderately and one tightly; both must bind, which
    the unbounded-deviation comparison asserts, or the test would pass on a no-op.
    """
    _sphere, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=3)
    common: _RemeshKwargs = {"target_length": 0.06, "iterations": 5, "reproject": False}

    free_v, _free_f = od.remesh.isotropic_remesh(vertices_wp, faces_wp, **common)
    free_deviation = float(
        od.reduce.max(od.proximity.closest_point_on_mesh(vertices_wp, faces_wp, free_v)[1])
    )
    bound = free_deviation / divisor

    bounded_v, _bounded_f = od.remesh.isotropic_remesh(
        vertices_wp, faces_wp, max_deviation=bound, **common
    )
    deviation = float(
        od.reduce.max(od.proximity.closest_point_on_mesh(vertices_wp, faces_wp, bounded_v)[1])
    )

    # The bound binds: without it the surface moves further than the bound allows.
    assert free_deviation > bound * 1.5
    assert deviation <= bound + 1e-6, (deviation, bound)


def test_remesh_target_validation(device: str) -> None:
    _sphere, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=1)
    n_vertices = vertices_wp.size
    with pytest.raises(ValueError, match="target_length"):
        od.remesh.isotropic_remesh(vertices_wp, faces_wp, target_length=-1.0)
    with pytest.raises(ValueError, match="one target_length per vertex"):
        od.remesh.isotropic_remesh(
            vertices_wp,
            faces_wp,
            target_length=wp.full(n_vertices + 1, 0.1, dtype=wp.float32, device=device),
        )
    with pytest.raises(ValueError, match="positive target_length everywhere"):
        od.remesh.isotropic_remesh(
            vertices_wp,
            faces_wp,
            target_length=wp.zeros(n_vertices, dtype=wp.float32, device=device),
        )
    with pytest.raises(ValueError, match="max_deviation"):
        od.remesh.isotropic_remesh(vertices_wp, faces_wp, max_deviation=0.0)


def test_remesh_zero_iterations_returns_the_input_faces(device: str) -> None:
    # iterations=0 returns a clone unchanged.
    _sphere, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=1)
    _out_v, out_f = od.remesh.isotropic_remesh(vertices_wp, faces_wp, iterations=0)
    assert out_f.size == faces_wp.size


@pytest.mark.parametrize("swap", [True, False])
def test_remesh_never_writes_or_returns_the_input_buffers(device: str, swap: bool) -> None:
    """
    The valence flip runs on a copy of the faces, and a run with every stage off returns copies.

    Not a library comparison: an ownership contract. The working buffers start as the caller's
    and are copied only before the in-place flip and on return. **Bug class excluded:** an in-place
    write into an argument, or an output aliasing one. **Mutation probe:** without the copy before
    the flip, ``swap=True`` fails the first assert (the grid's faces are rewritten); without the
    copy on return, ``swap=False`` fails the pointer asserts.
    """
    # A 5 x 5 quad grid split along one diagonal, except one interior quad split along the other:
    # that quad's diagonal leaves two valence-5 and two valence-7 vertices, and flipping it back
    # restores valence 6 at all four without worsening any triangle, so the flip pass has work.
    n = 6
    vertices_np = np.array([[i, j, 0.0] for j in range(n) for i in range(n)], dtype=np.float64)
    rows = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i
            rows += [[a, b, d], [b, c, d]] if (i, j) == (2, 2) else [[a, b, c], [a, c, d]]
    faces_np = np.array(rows, dtype=np.int64)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    faces_before = faces_wp.numpy().copy()
    vertices_before = vertices_wp.numpy().copy()

    out_vertices_wp, out_faces_wp = od.remesh.isotropic_remesh(
        vertices_wp,
        faces_wp,
        iterations=1,
        split=False,
        collapse=False,
        swap=swap,
        smooth=False,
        reproject=False,
    )

    assert np.array_equal(faces_wp.numpy(), faces_before)
    assert np.array_equal(vertices_wp.numpy(), vertices_before)
    assert out_faces_wp.ptr != faces_wp.ptr
    assert out_vertices_wp.ptr != vertices_wp.ptr
    # Non-vacuity: the flip pass really rewrote the faces when it ran, and nothing else did.
    assert np.array_equal(out_faces_wp.numpy(), faces_before) != swap
    assert np.array_equal(out_vertices_wp.numpy(), vertices_before)


def test_isotropic_remesh_is_reproducible(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Ordito against ordito: repeated runs on one input return byte-identical meshes.

    With the deterministic setting on (every test runs with it), the smoothing stage gathers each
    vertex's area-weighted ring over its neighbour row sorted ascending, so the centroid has the
    same bits on every run, and so do the split and collapse decisions downstream of it. **Bug
    class excluded:** an order-dependent floating-point reduction in any stage. **Mutation probe:**
    the per-edge float atomic scatter the stage keeps for the setting off gave a different mesh on
    each of five CUDA runs of this call (on ``saddle_graded``, ``sphere_irregular`` and
    ``torus_irregular_holes`` alike, at every option arm tried) and fails this test in 3 of 3
    runs; the CPU device runs one thread order and cannot see the defect.
    """
    mesh_tm, mesh_wp = saddle_graded
    target = float(mesh_tm.edges_unique_length.mean())
    outputs = []
    for _ in range(3):
        out_vertices_wp, out_faces_wp = od.remesh.isotropic_remesh(
            mesh_wp.points, mesh_wp.indices, target_length=target, iterations=3
        )
        outputs.append((out_vertices_wp.numpy().tobytes(), out_faces_wp.numpy().tobytes()))
    assert len(outputs[0][1]) > 0
    assert outputs[1:] == outputs[:-1]


def test_isotropic_remesh_arrival_order_agrees_with_the_default(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: determinism off remeshes as the default does.

    The mode reaches only a sizing field's mean, whose last bits flip no edge of this mesh, so the
    connectivity must be equal and the positions equal to rounding. One iteration with a sizing
    field and no smoothing is all the mean feeds.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    edge_np = float(mesh_tm.edges_unique_length.mean())
    field_wp = wp.full(vertices_wp.size, 1.5 * edge_np, dtype=wp.float32, device=vertices_wp.device)
    results = []
    for enabled in (True, False):
        with od.config.deterministic(enabled):
            results.append(
                od.remesh.isotropic_remesh(
                    vertices_wp, faces_wp, target_length=field_wp, iterations=1, smooth=False
                )
            )
    (fixed_values, fixed_faces), (arrival_values, arrival_faces) = results
    assert fixed_faces.size > 0
    assert np.array_equal(fixed_faces.numpy(), arrival_faces.numpy())
    assert np.allclose(fixed_values.numpy(), arrival_values.numpy(), rtol=1e-5, atol=1e-6)


def _fan(device: str) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """Return a flat fan whose hub, its last vertex, has more edges than an edge bucket takes."""
    spokes = 300
    angles = np.linspace(0.0, 2.0 * np.pi, spokes, endpoint=False)
    rim_np = np.stack([np.cos(angles), np.sin(angles), np.zeros(spokes)], axis=1)
    ring = np.arange(spokes)
    faces_np = np.stack([np.full(spokes, spokes), ring, (ring + 1) % spokes], axis=1)
    return numpy_to_warp(np.vstack([rim_np, np.zeros((1, 3))]), faces_np, device)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded", "fan"])
def test_isotropic_remesh_groups_edges_alike_by_buckets_and_by_sort(
    mesh_name: str, request: pytest.FixtureRequest, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: a CUDA device's two edge groupings give the same mesh, bit for bit.

    The ``fan``'s hub has the highest index and more edges than a bucket takes
    (``kernels/adjacency.EDGE_BUCKET_LIMIT``) while its rim collapses, so a collapse pass finds the
    buckets unfit and runs again by the sort. The size gates are lifted for the one run and shut for
    the other.
    """
    if mesh_name == "fan":
        vertices, faces = _fan(device)
        target = 1.0
    else:
        _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
        vertices, faces = mesh_wp.points, mesh_wp.indices
        target = 1.5 * float(od.edges.mean_unique_edge_length(vertices, faces))
    refused: list[int] = []
    by_sort = od.remesh._sorting_collapse_buffers

    def noted(buffers: od.remesh._CollapseBuffers) -> od.remesh._CollapseBuffers:
        refused.append(1)
        return by_sort(buffers)

    monkeypatch.setattr("ordito.remesh._sorting_collapse_buffers", noted)
    results = []
    for gate in (0, 1 << 40):
        monkeypatch.setattr("ordito._common.EDGE_BUCKETS_FROM_HALFEDGES", gate)
        monkeypatch.setattr("ordito.remesh.EDGE_BUCKETS_FROM_HALFEDGES", gate)
        if gate:
            on_cuda = wp.get_device(device).is_cuda
            assert bool(refused) == (on_cuda and mesh_name == "fan")
            monkeypatch.setattr("ordito.remesh.mark_edge_buckets", lambda *_: False)
        results.append(od.remesh.isotropic_remesh(vertices, faces, target_length=target))
    (vertices_a, faces_a), (vertices_b, faces_b) = results
    assert vertices_a.size != vertices.size
    np.testing.assert_array_equal(faces_a.numpy(), faces_b.numpy())
    np.testing.assert_array_equal(vertices_a.numpy(), vertices_b.numpy())


def test_isotropic_remesh_bounds_change_no_answer(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: ``bounds=`` only spares the reduction that measures the box.

    The default target is scaled off the box diagonal, so the given box must remesh to the same
    mesh, bit for bit.
    """
    _mesh_tm, mesh_wp = saddle_graded
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices

    plain = od.remesh.isotropic_remesh(vertices_wp, faces_wp, iterations=2)
    given = od.remesh.isotropic_remesh(
        vertices_wp, faces_wp, iterations=2, bounds=od.bounds.aabb(vertices_wp)
    )
    assert np.array_equal(given[0].numpy(), plain[0].numpy())
    assert np.array_equal(given[1].numpy(), plain[1].numpy())


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
@pytest.mark.parametrize("relax", [False, True], ids=["topology", "relaxed"])
def test_isotropic_remesh_provenance_describes_the_result(
    mesh_name: str, relax: bool, request: pytest.FixtureRequest
) -> None:
    """
    Not a library comparison: no reference reports where a remesh's vertices came from.

    Asking for the provenance changes no answer: the faces are byte-identical to the plain call's
    and the positions too. With smoothing and reprojection off every output position is formed by
    the splits' midpoints and the collapses' placements, so carrying the input positions through
    the provenance reproduces them; that covers both placements, since ``saddle_graded``'s rim
    pins every collapse of a free vertex into a rim vertex. **Mutation probe:** each collapse
    pass's rows at equal weights (``Provenance.from_clusters``, as ``quadric_decimate`` builds
    them) fail the position check of both arms on CUDA, a pinned collapse carried to its edge's
    midpoint where the survivor stayed put. With them on, only the counts, ranges and row sums are
    claimed, the vertex motion having no interpolation weights.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    kwargs: dict[str, Any] = {
        "target_length": 2.0 * float(mesh_tm.edges_unique_length.mean()),
        "iterations": 3,
        "smooth": relax,
        "reproject": relax,
    }
    plain_v, plain_f = od.remesh.isotropic_remesh(vertices_wp, faces_wp, **kwargs)
    new_v, new_f, provenance = od.remesh.isotropic_remesh(
        vertices_wp, faces_wp, return_provenance=True, **kwargs
    )
    assert np.array_equal(new_f.numpy(), plain_f.numpy())
    assert np.array_equal(new_v.numpy(), plain_v.numpy())
    assert new_v.size < vertices_wp.size  # non-vacuity: the collapses ran
    assert provenance.vertex_operator is not None
    assert_provenance_describes(
        provenance,
        vertices_wp,
        faces_wp,
        new_v,
        new_f,
        positions_reproduce=not relax,
        faces_inside_sources=False,
    )


# ---------------------------------------------------------------------------
# Vertex-clustering decimation vs open3d / pymeshlab
# ---------------------------------------------------------------------------


@pytest.mark.parity("subdivide_to_size", "meshlib")
def test_subdivide_to_size_matches_meshlib(device: str) -> None:
    """
    Class C (no correspondence): both split until every edge is under the same length cap.

    ``subdivideMesh``'s ``maxEdgeLen`` is ordito's ``max_edge`` and the two share the guarantee --
    every surviving edge below the cap -- but not the route: MeshLib also *flips* edges as it goes
    (its ``maxDeviationAfterFlip`` gate) where ordito only splits, so the outputs differ in face
    count. Measured on ``icosphere(2)`` at half the mean edge: 3 200 faces against 3 320, longest
    edge 0.143 against 0.141 with a cap of 0.150, and the two surfaces **0.021** apart, which is
    0.14 of the cap.

    ``maxDeviationAfterFlip`` is raised from its default of 1.0 -- an absolute length, so on a
    unit-scale mesh the default is effectively unbounded and on a millimetre-scale one it would
    forbid every flip. Passing it explicitly is what keeps the comparison from depending on the
    fixture's units.

    **Bug class excluded:** a splitter that stops early and leaves edges above the cap, which is the
    guarantee both sides make and is asserted on both outputs. **Mutation probe, measured:** the
    *input* mesh's longest edge is 0.32, 2.1x the cap, so a pass that did nothing fails the cap
    assert by more than a factor of two.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=2)
    vertices_wp, faces_wp = numpy_to_warp(sphere_tm.vertices, sphere_tm.faces, device)
    max_edge = 0.5 * float(od.edges.mean_edge_length(vertices_wp, faces_wp))

    out_vertices_wp, out_faces_wp = od.remesh.subdivide_to_size(vertices_wp, faces_wp, max_edge)
    out_tm = warp_to_trimesh(out_vertices_wp, out_faces_wp)

    mesh_ml = numpy_to_meshlib(sphere_tm.vertices, sphere_tm.faces)
    settings_ml = mm.SubdivideSettings()
    settings_ml.maxEdgeLen = max_edge
    settings_ml.maxEdgeSplits = 10_000_000
    settings_ml.maxDeviationAfterFlip = 1e30  # an absolute length; its default of 1.0 is unitful
    n_splits_ml = mm.subdivideMesh(mesh_ml, settings_ml)
    subdivided_tm = meshlib_to_trimesh(mesh_ml)

    assert n_splits_ml > 0  # non-vacuity: the reference really subdivided
    assert _edge_lengths(sphere_tm.vertices, sphere_tm.faces).max() > 2.0 * max_edge
    for result_tm in (out_tm, subdivided_tm):
        assert _edge_lengths(result_tm.vertices, result_tm.faces).max() <= max_edge
    assert abs(out_tm.faces.shape[0] - subdivided_tm.faces.shape[0]) < 0.1 * out_tm.faces.shape[0]
    assert (
        hausdorff_surface_two_sided(
            out_tm.vertices, out_tm.faces, subdivided_tm.vertices, subdivided_tm.faces
        )
        < 0.25 * max_edge
    )


@pytest.mark.parity("subdivide", "manifold3d")
@pytest.mark.parametrize("shape", ["box", "sphere_irregular"])
def test_subdivide_matches_manifold3d(
    request: pytest.FixtureRequest, device: str, shape: str
) -> None:
    """
    ``subdivide`` is Manifold's ``refine(2)``, up to numbering.

    Class A through ``equality.meshes_allclose``: the same edge midpoints and four triangles a
    face, laid out in Morton order on Manifold's side.
    """
    mesh_tm = (
        tm.creation.box() if shape == "box" else request.getfixturevalue("sphere_irregular")[0]
    )
    vertices_np = np.array(mesh_tm.vertices, dtype=np.float32)
    mesh_m3 = m3.Manifold(
        m3.Mesh(vert_properties=vertices_np, tri_verts=np.array(mesh_tm.faces, dtype=np.uint32))
    )
    refined = mesh_m3.refine(2).to_mesh()
    vertices, faces = od.remesh.subdivide(*numpy_to_warp(vertices_np, mesh_tm.faces, device))
    assert od.equality.meshes_allclose(
        vertices,
        faces,
        wp.array(np.array(refined.vert_properties)[:, :3], dtype=wp.vec3, device=device),
        wp.array(np.array(refined.tri_verts, dtype=np.int32).reshape(-1), device=device),
    )


@pytest.mark.parity("subdivide_region_to_size", "meshlib")
def test_subdivide_region_to_size_matches_meshlib(device: str) -> None:
    """
    Class C (no correspondence): the same cap, applied to the same half of the same mesh.

    meshlib is the only reference with a region restriction, and it has the whole parameter set:
    ``SubdivideSettings.region`` is ordito's ``region``, and ``maxEdgeLen`` / ``maxEdgeSplits`` /
    ``maxDeviationAfterFlip`` are ``max_edge`` / ``max_splits`` / ``max_deviation``. So this is the
    comparison in ``test_subdivide_to_size_matches_meshlib`` with one field set, and it diverges for
    the same reason: MeshLib *flips* as it splits where ordito only splits.

    Measured on ``icosphere(3)``'s upper half at 0.6 of the mean edge:

    | | faces | region | area inside | area outside |
    |---|---|---|---|---|
    | input | 1 280 | 624 | 6.087263879 | 6.419228855 |
    | ordito | 3 200 | 2 496 | **6.087263824** | 6.419228780 |
    | meshlib | 3 256 | 2 552 | 6.084993649 | 6.419228780 |

    Two things in that table are the test. **The complement's area is identical on both sides to
    nine digits**, so neither refiner moves the surface it was told to leave alone -- and it is
    *not* left untouched combinatorially: both grow it from 656 faces to **704**, by exactly the
    same amount, because a split on the region's rim must propagate across to stay crack-free. A
    test asserting the complement's faces are unchanged would fail on both libraries and for a good
    reason, which is why the invariant here is the area and the face count rather than the face
    buffer.

    **Inside** the region the two part company in the direction the flip predicts: ordito preserves
    the area to 9e-09 relative (a split cannot move a surface) and MeshLib loses 2.3e-03 (a flip
    can). That is the discriminating fact, so it is asserted rather than absorbed into a tolerance.

    ``maxDeviationAfterFlip`` is raised from its default of 1.0, an absolute length, for the reason
    the sibling records. ``maintainRegion`` is left alone and is **not** the bool its name suggests:
    it is a second ``FaceBitSet``. And ``settings.region`` is an **in-place** output as well as an
    input -- MeshLib grows it to track the refined region (624 -> 2 552 bits, resized to the new
    face count), which is what makes the inside/outside split readable on its answer at all.

    **Bug class excluded:** a refiner that stops early inside the region, asserted as the cap on
    both outputs' region faces. **Mutation probe, measured:** the region's longest input edge is
    1.8x the cap, so a pass that did nothing fails that assert by most of a factor of two.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=3)
    vertices_np = np.asarray(sphere_tm.vertices)
    faces_np = np.asarray(sphere_tm.faces)
    region_np = np.ascontiguousarray(vertices_np[faces_np].mean(axis=1)[:, 2] > 0.0)

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    region_wp = wp.array(region_np, dtype=wp.bool, device=device)
    max_edge = 0.6 * float(od.edges.mean_edge_length(vertices_wp, faces_wp))

    out_vertices_wp, out_faces_wp, out_region_wp = od.remesh.subdivide_region_to_size(
        vertices_wp, faces_wp, region_wp, max_edge
    )
    out_tm = warp_to_trimesh(out_vertices_wp, out_faces_wp)

    mesh_ml = numpy_to_meshlib(vertices_np, faces_np)
    region_ml = mm.FaceBitSet(numpy_to_meshlib_bitset(region_np))
    settings_ml = mm.SubdivideSettings()
    settings_ml.maxEdgeLen = max_edge
    settings_ml.maxEdgeSplits = 10_000_000
    settings_ml.maxDeviationAfterFlip = 1e30  # an absolute length; its default of 1.0 is unitful
    settings_ml.region = region_ml
    n_splits_ml = mm.subdivideMesh(mesh_ml, settings_ml)
    refined_tm = meshlib_to_trimesh(mesh_ml)
    refined_region_ml = meshlib_bitset_to_numpy(region_ml, refined_tm.faces.shape[0])

    assert n_splits_ml > 0  # non-vacuity: the reference really refined
    # Mutation probe: the region's own longest edge is well above the cap to begin with.
    assert _edge_lengths(vertices_np, faces_np[region_np]).max() > 1.5 * max_edge

    out_region_np = out_region_wp.numpy()
    area_outside = float(
        tm.Trimesh(vertices_np, faces_np, process=False).area_faces[~region_np].sum()
    )
    for result_tm, refined_region_np in ((out_tm, out_region_np), (refined_tm, refined_region_ml)):
        assert result_tm.faces.shape[0] > faces_np.shape[0]
        assert (
            _edge_lengths(result_tm.vertices, result_tm.faces[refined_region_np]).max() <= max_edge
        )
        # Neither refiner moves the complement, although both subdivide into it to stay crack-free.
        assert np.isclose(
            float(result_tm.area_faces[~refined_region_np].sum()), area_outside, rtol=1e-5, atol=0.0
        )
        assert int((~refined_region_np).sum()) > int((~region_np).sum())
    assert abs(out_tm.faces.shape[0] - refined_tm.faces.shape[0]) < 0.1 * out_tm.faces.shape[0]
    assert int((~out_region_np).sum()) == int((~refined_region_ml).sum())

    # Inside the region the two part company, in the direction the flip predicts.
    area_inside = float(
        tm.Trimesh(vertices_np, faces_np, process=False).area_faces[region_np].sum()
    )
    assert np.isclose(
        float(out_tm.area_faces[out_region_np].sum()), area_inside, rtol=1e-6, atol=0.0
    )
    assert not np.isclose(
        float(refined_tm.area_faces[refined_region_ml].sum()), area_inside, rtol=1e-6, atol=0.0
    )
    # Every input vertex survives in place: this refiner only ever inserts.
    assert np.allclose(out_tm.vertices[: vertices_np.shape[0]], vertices_np, rtol=1e-5, atol=1e-5)


def test_subdivide_region_to_size_never_writes_into_the_caller(device: str) -> None:
    """
    Not a library comparison: no reference promises anything about the caller's own buffers.

    ``subdivide_region_to_size`` documents ``vertices``/``faces`` as inputs and returns new buffers,
    which on the path where *nothing* splits means it has to copy them -- and the copy has to happen
    before the closing Delaunay pass, because ``_flip_region_faces`` rewrites its face buffer in
    place. The fixture is the smallest input that reaches that path with work to do: a quad whose
    diagonal is non-Delaunay (vertex 3 sits inside the circumcircle of face 0) and whose longest
    edge is far under ``max_edge``, so the split loop breaks on its first iteration and the flip
    pass is the only thing that runs.

    **Bug class excluded:** an in-place write into an argument. **Mutation probe, measured against
    a detached pre-fix worktree:** with the copy below the flip pass, the caller's own ``faces``
    goes from ``[0 1 2 0 2 3]`` to ``[2 3 1 0 1 3]`` and this test fails on its first assert. A
    rectangle does *not* probe it -- every rectangle is cyclic, so its diagonal is a Delaunay tie
    and nothing flips.
    """
    vertices_np = np.array([[0, 0, 0], [1, -1, 0], [2, 0, 0], [1, -0.1, 0]], dtype=np.float64)
    faces_np = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    region_wp = wp.full(2, True, dtype=wp.bool, device=device)
    faces_before = faces_wp.numpy().copy()
    vertices_before = vertices_wp.numpy().copy()

    out_vertices_wp, out_faces_wp, _out_region_wp = od.remesh.subdivide_region_to_size(
        vertices_wp, faces_wp, region_wp, max_edge=100.0
    )

    assert np.array_equal(faces_wp.numpy(), faces_before)
    assert np.array_equal(vertices_wp.numpy(), vertices_before)
    assert out_faces_wp.ptr != faces_wp.ptr
    assert out_vertices_wp.ptr != vertices_wp.ptr
    # Non-vacuity: the flip pass really had something to do, so the copy was load-bearing.
    assert not np.array_equal(out_faces_wp.numpy(), faces_before)


@pytest.mark.parametrize("delaunay", [True, False])
def test_subdivide_region_to_size_returns_its_edges(device: str, delaunay: bool) -> None:
    """
    Ordito against ordito: ``return_edges=True`` adds ``edges_unique`` of the result, nothing else.

    The returned pair must equal ``edges_unique`` of the returned faces, row for row, and the mesh
    must be the one the plain call returns. Both flip settings, since with flips the pair comes
    from the closing pass's sort and without them from the last split pass's grouping.
    """
    vertices_wp, faces_wp = od.creation.grid(count=(5, 5), device=device)
    corners_np = vertices_wp.numpy()[faces_wp.numpy().reshape(-1, 3)]
    region_wp = wp.array(corners_np.mean(axis=1)[:, 0] < 0.0, dtype=wp.bool, device=device)

    plain = od.remesh.subdivide_region_to_size(
        vertices_wp, faces_wp, region_wp, 0.1, delaunay=delaunay
    )
    given = od.remesh.subdivide_region_to_size(
        vertices_wp, faces_wp, region_wp, 0.1, delaunay=delaunay, return_edges=True
    )
    assert plain[1].size > faces_wp.size
    for plain_wp, given_wp in zip(plain, given[:3], strict=True):
        assert np.array_equal(given_wp.numpy(), plain_wp.numpy())
    unique_wp, inverse_wp = od.edges.edges_unique(plain[1], n_vertices=plain[0].size)
    assert np.array_equal(given[3].numpy(), unique_wp.numpy())
    assert np.array_equal(given[4].numpy(), inverse_wp.numpy())


@pytest.mark.parametrize("fraction", [0.5, 0.35])
def test_subdivide_region_to_size_carried_flip_verdicts_change_nothing(
    device: str, monkeypatch: pytest.MonkeyPatch, fraction: float
) -> None:
    """
    Ordito against ordito: carrying settled flip verdicts across a split changes no output.

    Each split marks the region faces it leaves unchanged whose flip rows all settled when the
    last flip pass ended (``kernel_remesh.emit_size_faces_settling``), and the next pass's first
    round settles a row between two such faces untested. The same call with the marking stripped
    is the oracle. A jittered sphere has flips in every pass; letting a split face's children keep
    the mark, or a re-split face keep a stale one, changes the result here.
    """
    vertices, faces = _jittered_sphere(device, 3)
    centroid_x = vertices.numpy()[faces.numpy().reshape(-1, 3), 0].mean(axis=1)
    region = wp.array(centroid_x < np.median(centroid_x), dtype=wp.bool, device=device)
    max_edge = fraction * float(od.edges.mean_unique_edge_length(vertices, faces))

    carried = od.remesh.subdivide_region_to_size(vertices, faces, region, max_edge)
    split = od.remesh._split_ranked_edges

    def without_settling(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("settling", None)
        return split(*args, **kwargs)

    monkeypatch.setattr(od.remesh, "_split_ranked_edges", without_settling)
    plain = od.remesh.subdivide_region_to_size(vertices, faces, region, max_edge)
    for carried_wp, plain_wp in zip(carried, plain, strict=True):
        assert np.array_equal(carried_wp.numpy(), plain_wp.numpy())


@pytest.mark.parametrize("fraction", [0.5, 0.35])
def test_subdivide_region_to_size_scoped_flips_match_the_whole_mesh(
    device: str, monkeypatch: pytest.MonkeyPatch, fraction: float
) -> None:
    """
    Ordito against ordito: flipping on the region's patch alone gives the whole-mesh loop's result.

    Large meshes run the flip passes on the faces with a corner in the region
    (``remesh._flip_region``); with the size and share gates lowered a jittered sphere takes that
    path, and the same call with the size gate out of reach is the oracle. Skipping the scatter
    changes the result here, and scattering the patch to shifted slots breaks the mesh the next
    pass reads. The two may differ where the patch's smaller edge-claim table collides and the
    mesh's does not, which these inputs do not reach. The one-ring the duplicate-edge guard reads
    is the next test's.
    """
    vertices, faces = _jittered_sphere(device, 5)
    centroid_x = vertices.numpy()[faces.numpy().reshape(-1, 3), 0].mean(axis=1)
    region = wp.array(centroid_x < np.quantile(centroid_x, 0.25), dtype=wp.bool, device=device)
    max_edge = fraction * float(od.edges.mean_unique_edge_length(vertices, faces))

    flip_region = od.remesh._flip_region
    scoped_passes: list[bool] = []

    def recording(*args: Any, **kwargs: Any) -> Any:
        settled, topology = flip_region(*args, **kwargs)
        scoped_passes.append(topology is None)
        return settled, topology

    monkeypatch.setattr(od.remesh, "_flip_region", recording)
    # The refined region outgrows half the mesh, so the share gate is lowered with the size gate.
    monkeypatch.setattr(od.remesh, "_SCOPED_FLIP_FROM_FACES", 0)
    monkeypatch.setattr(od.remesh, "_SCOPED_FLIP_MAX_SHARE", 1)
    scoped = od.remesh.subdivide_region_to_size(vertices, faces, region, max_edge)
    assert scoped_passes
    assert all(scoped_passes)
    monkeypatch.setattr(od.remesh, "_SCOPED_FLIP_FROM_FACES", 1 << 62)
    plain = od.remesh.subdivide_region_to_size(vertices, faces, region, max_edge)
    assert not any(scoped_passes[-1:])
    for scoped_wp, plain_wp in zip(scoped, plain, strict=True):
        assert np.array_equal(scoped_wp.numpy(), plain_wp.numpy())


@pytest.mark.parametrize(
    "keywords",
    [
        {},
        {"delaunay": False},
        {"max_splits": 60},
        {"longest_first": True, "max_iter": 60, "return_edges": True},
    ],
    ids=["flips", "splits", "budget", "longest_first"],
)
@pytest.mark.parametrize("place", _REGION_PLACES)
def test_subdivide_region_to_size_in_a_piece_matches_the_whole_mesh(
    device: str, monkeypatch: pytest.MonkeyPatch, keywords: dict[str, Any], place: str
) -> None:
    """
    Ordito against ordito: a small region refined in a piece of its mesh gives the mesh's result.

    A large mesh is refined over the faces about its region alone (``remesh._refinement_piece``)
    and the piece put back. With that size gate lowered, the call with it out of reach is the
    oracle, its flips on the region's patch as a mesh of that size has them. A piece whose hashes
    read its own numbering settles the ties and claims otherwise, and a region anywhere but at the
    tail catches a splice that loses count of the faces past the piece.
    """
    vertices, faces = _jittered_sphere(device, 7)
    region = _small_region(faces, place)
    max_edge = 0.4 * float(od.edges.mean_unique_edge_length(vertices, faces))
    cuts = _count_pieces(monkeypatch)
    monkeypatch.setattr(od.remesh, "_REFINEMENT_PIECE_FROM_FACES", 0)
    in_piece = od.remesh.subdivide_region_to_size(vertices, faces, region, max_edge, **keywords)
    monkeypatch.setattr(od.remesh, "_REFINEMENT_PIECE_FROM_FACES", 1 << 62)
    monkeypatch.setattr(od.remesh, "_SCOPED_FLIP_FROM_FACES", 0)
    whole = od.remesh.subdivide_region_to_size(vertices, faces, region, max_edge, **keywords)
    assert cuts == [True, False]
    assert whole[0].size > vertices.size + 40
    for piece_wp, whole_wp in zip(in_piece, whole, strict=True):
        assert np.array_equal(piece_wp.numpy(), whole_wp.numpy())


@pytest.mark.parametrize(
    "keywords",
    [
        {},
        {"delaunay": False},
        {"max_splits": 40},
        {"return_edges": True},
        {"max_iter": 0},
        {"longest_first": True, "max_iter": 60},
    ],
    ids=["flips", "splits", "budget", "edges", "stopped", "longest_first"],
)
@pytest.mark.parametrize("share", [0.02, 0.9])
def test_subdivide_region_to_size_listed_edges_match_the_grouping(
    device: str, monkeypatch: pytest.MonkeyPatch, keywords: dict[str, Any], share: float
) -> None:
    """
    Ordito against ordito: listing the region's long edges splits as grouping every edge does.

    A large mesh lists the long edges of a small region alone (``remesh._listed_long_region_edges``)
    and sorts nothing its own size. With that size gate lowered, the call with the listing taken
    away is the oracle. A region of nearly every face overflows the list, which must then change
    nothing either. A lookup that matched any key at its slot, or a row 0 that split, breaks the
    faces across the region's rim.
    """
    vertices, faces = _jittered_sphere(device, 7)
    region_np = np.zeros(faces.size // 3, dtype=bool)
    region_np[: int(share * region_np.size)] = True
    region = wp.array(region_np, dtype=wp.bool, device=device)
    max_edge = 0.6 * float(od.edges.mean_unique_edge_length(vertices, faces))
    monkeypatch.setattr(od.remesh, "_SCOPED_FLIP_FROM_FACES", 0)
    listed_edges = od.remesh._listed_long_region_edges
    answers: list[bool] = []

    def recording(*args: Any) -> Any:
        found = listed_edges(*args)
        answers.append(found is not None)
        return found

    def run() -> list[Any]:
        # ``max_iter=0`` splits nothing, and its error is then the answer to compare.
        try:
            return [
                a.numpy()
                for a in od.remesh.subdivide_region_to_size(
                    vertices, faces, region, max_edge, **keywords
                )
            ]
        except ValueError as error:
            return [np.array(str(error))]

    monkeypatch.setattr(od.remesh, "_listed_long_region_edges", recording)
    listed = run()
    assert answers[0] == (share < 0.5)
    monkeypatch.setattr(od.remesh, "_listed_long_region_edges", lambda *_args: None)
    for listed_np, grouped_np in zip(listed, run(), strict=True):
        assert np.array_equal(listed_np, grouped_np)


@pytest.mark.parametrize("max_splits", [None, 256])
def test_subdivide_region_to_size_longest_first_refines_a_fan_without_slivers(
    device: str, max_splits: int | None
) -> None:
    """
    ``longest_first`` refines a fan of thin triangles without slivers; the default does not.

    Not a library comparison: MeshLib's queue splits one edge at a time, so no mesh of its own is
    the expected answer; ``fill_smooth(method="meshlib")`` is compared with it instead. The input is
    a hole's triangulation at its worst, a disk fanned from one rim vertex. Cutting both long sides
    of every triangle at once leaves over 400 slivers of aspect above 10; cutting each face once a
    pass leaves none, and a budget then goes to the longest edges in few passes. The disk's area and
    its rim are the input's, and the provenance describes the result.
    """
    n = 128
    angle_np = 2.0 * np.pi * np.arange(n) / n
    vertices_np = np.stack([np.cos(angle_np), np.sin(angle_np), np.zeros(n)], axis=1)
    faces_np = np.stack([np.zeros(n - 2), np.arange(1, n - 1), np.arange(2, n)], axis=1)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.astype(np.int32), device)
    region_wp = wp.full(n - 2, value=True, dtype=wp.bool, device=device)
    # Just over the rim's edges, so only the inside is split.
    max_edge = 2.0 * np.pi / n

    def refine(longest_first: bool) -> tuple[np.ndarray, np.ndarray]:
        new_vertices_wp, new_faces_wp, _, provenance = od.remesh.subdivide_region_to_size(
            vertices_wp,
            faces_wp,
            region_wp,
            max_edge,
            # A spent budget takes 6 passes; 11 where nearly equal lengths do not tie.
            max_iter=60 if max_splits is None else 8,
            max_splits=max_splits,
            longest_first=longest_first,
            return_provenance=True,
        )
        # A flipped face keeps the source of the slot it took.
        assert_provenance_describes(
            provenance,
            vertices_wp,
            faces_wp,
            new_vertices_wp,
            new_faces_wp,
            faces_inside_sources=False,
        )
        new_vertices_np = new_vertices_wp.numpy()
        new_faces_np = new_faces_wp.numpy().reshape(-1, 3)
        assert open_edge_count(new_faces_np) == n
        area = _surface_area(new_vertices_np, new_faces_np)
        assert np.allclose(area, _surface_area(vertices_np, faces_np.astype(np.int32)), rtol=1e-4)
        return new_vertices_np, new_faces_np

    def slivers(mesh_np: tuple[np.ndarray, np.ndarray]) -> int:
        corners_np = mesh_np[0][mesh_np[1]]
        sides_np = np.linalg.norm(corners_np - np.roll(corners_np, -1, axis=1), axis=2)
        doubled_np = np.linalg.norm(
            np.cross(corners_np[:, 1] - corners_np[:, 0], corners_np[:, 2] - corners_np[:, 0]),
            axis=1,
        )
        return int((sides_np.max(axis=1) ** 2 > 10.0 * doubled_np).sum())

    plain, longest = refine(False), refine(True)
    assert slivers(plain) > 400
    assert slivers(longest) == 0
    if max_splits is None:
        assert _max_edge_length(*longest) <= max_edge * (1.0 + 1e-5)
        assert 3 * longest[0].shape[0] < plain[0].shape[0]
    else:
        assert longest[0].shape[0] == plain[0].shape[0] == n + max_splits
        assert 1.5 * _max_edge_length(*longest) < _max_edge_length(*plain)


def test_flip_region_scoped_sees_edges_outside_the_region(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: the scoped flip loop keeps the one-ring its duplicate-edge guard reads.

    Two region faces of a flat tetrahedron want their shared edge flipped, but the new diagonal is
    already the edge the other two faces share, so the whole-mesh loop leaves the mesh as it is.
    The scoped loop (``remesh._flip_region``, size and share gates lowered) must too: gathering the
    two region faces alone hides that edge from the guard, and the flip then doubles both faces.
    """
    vertices_np = np.array([[-1, 0, 0], [0, 0.2, 0.1], [1, 0, 0], [0, -0.2, 0.1]], np.float32)
    faces_np = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], np.int32)
    flags = wp.array(np.array([1, 1, 0, 0], np.int32), device=device)
    flip_region = od.remesh._flip_region
    monkeypatch.setattr(od.remesh, "_SCOPED_FLIP_MAX_SHARE", 1)
    results: list[np.ndarray] = []
    for gate, scoped in ((0, True), (1 << 62, False)):
        monkeypatch.setattr(od.remesh, "_SCOPED_FLIP_FROM_FACES", gate)
        vertices, faces = numpy_to_warp(vertices_np, faces_np, device)
        settled, topology = flip_region(vertices, faces, flags, None, None, 8)
        assert settled
        assert (topology is None) == scoped
        results.append(faces.numpy())
    assert np.array_equal(results[0], faces_np.reshape(-1))
    assert np.array_equal(results[1], faces_np.reshape(-1))


def _referenced_mesh(
    vertices_np: np.ndarray, faces_np: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Drop the vertices no face of a reference's output names, renumbering its faces."""
    used_np, faces_np = np.unique(faces_np, return_inverse=True)
    return vertices_np[used_np], faces_np.reshape(-1, 3)


def _assert_same_clustered_mesh(
    vertices_wp: wp.array[wp.vec3],
    faces_wp: wp.array[wp.int32],
    vertices_ref: np.ndarray,
    faces_ref: np.ndarray,
) -> None:
    """
    Assert ``cluster_decimate``'s mesh equals a reference's, vertex for vertex and face for face.

    The reference keeps the vertices of cells whose faces all collapsed, which ordito drops, so
    those are dropped from it first; the rest is
    [`meshes_allclose`][ordito.equality.meshes_allclose], since both number vertices and list
    faces in hash order.
    """
    vertices_ref, faces_ref = _referenced_mesh(vertices_ref, faces_ref)
    vertices_ref_wp, faces_ref_wp = numpy_to_warp(vertices_ref, faces_ref, faces_wp.device)
    assert od.equality.meshes_allclose(
        vertices_wp, faces_wp, vertices_ref_wp, faces_ref_wp, rtol=0.0, atol=1e-5
    )


@pytest.mark.parametrize("voxel_fraction", [0.03, 0.15])
@pytest.mark.parity("cluster_decimate", "open3d")
def test_cluster_decimate_matches_open3d(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], voxel_fraction: float
) -> None:
    """
    Class B (unreferenced cells dropped): the mesh is Open3D's ``simplify_vertex_clustering``.

    The same cells (cells of exactly ``voxel_size`` anchored half a cell below the box), the same
    mean over each cell's vertices and the same faces: a face survives when its corners fall in
    three cells, and only a repeat *with the same winding* is merged, so a face and its reversed
    twin are both kept. Open3D numbers vertices and lists faces in hash order, which
    ``od.equality.meshes_allclose`` sees through; the named transform is dropping the vertices of
    cells no face survives in, which Open3D keeps. The vertices match to 1e-6 (float32 sums against
    Open3D's float64).

    Non-vacuity: the reference holds reversed twins at both sizes (12 and 8 of 725 and 119 faces),
    asserted below; merging them, the dedup ``cluster_decimate`` used before, fails the face set.
    ``contraction="closest"`` moves vertices only, so its faces are the average's row for row.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_np = mesh_wp.points.numpy().astype(np.float64)
    voxel_size = voxel_fraction * float(np.linalg.norm(np.ptp(vertices_np, axis=0)))
    mesh_o3d = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices_np), o3d.utility.Vector3iVector(mesh_tm.faces)
    )
    simplified_o3d = mesh_o3d.simplify_vertex_clustering(voxel_size=voxel_size)
    faces_o3d = np.asarray(simplified_o3d.triangles)
    assert len(np.unique(np.sort(faces_o3d, axis=1), axis=0)) < len(faces_o3d)

    decimated_vertices_wp, decimated_faces_wp = od.remesh.cluster_decimate(
        mesh_wp.points, mesh_wp.indices, voxel_size=voxel_size
    )
    _assert_same_clustered_mesh(
        decimated_vertices_wp, decimated_faces_wp, np.asarray(simplified_o3d.vertices), faces_o3d
    )

    _closest_vertices_wp, closest_faces_wp = od.remesh.cluster_decimate(
        mesh_wp.points, mesh_wp.indices, voxel_size=voxel_size, contraction="closest"
    )
    assert np.array_equal(closest_faces_wp.numpy(), decimated_faces_wp.numpy())


def test_cluster_decimate_with_more_vertices_than_corners(device: str) -> None:
    """
    Class B (unreferenced cells dropped): Open3D's clustering of a mesh with stray vertices.

    A coarse icosphere (240 face corners) plus 400 unreferenced vertices around it, the kernels
    bounds-checked: vertex items run past ``faces.shape[0]``, where the gather pass once loaded
    ``faces[t]`` in a ``wp.where`` arm it then discarded, an out-of-range read only a bounds check
    sees. The strays share cells with the sphere's vertices and move their means, which Open3D
    averages in too. Non-vacuity: without the strays Open3D's referenced mesh differs.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=1, radius=1.0)
    rng = np.random.default_rng(5)
    directions_np = rng.normal(size=(400, 3))
    strays_np = directions_np / np.linalg.norm(directions_np, axis=1, keepdims=True)
    strays_np *= rng.uniform(0.9, 1.1, (400, 1))
    vertices_np = np.vstack([sphere_tm.vertices, strays_np]).astype(np.float32).astype(np.float64)
    faces_np = np.asarray(sphere_tm.faces, dtype=np.int32)
    assert vertices_np.shape[0] > faces_np.size
    voxel_size = 0.4

    def referenced_clustering_o3d(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mesh_o3d = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces_np)
        )
        simplified_o3d = mesh_o3d.simplify_vertex_clustering(voxel_size=voxel_size)
        return _referenced_mesh(
            np.asarray(simplified_o3d.vertices), np.asarray(simplified_o3d.triangles)
        )

    vertices_o3d, faces_o3d = referenced_clustering_o3d(vertices_np)
    assert faces_o3d.shape[0] > 0
    bare_o3d = referenced_clustering_o3d(vertices_np[: sphere_tm.vertices.shape[0]])
    assert not od.equality.meshes_allclose(
        *numpy_to_warp(*bare_o3d, device),
        *numpy_to_warp(vertices_o3d, faces_o3d, device),
        rtol=0.0,
        atol=1e-5,
    )

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    with bounds_checked(kernel_remesh):
        decimated_vertices_wp, decimated_faces_wp = od.remesh.cluster_decimate(
            vertices_wp, faces_wp, voxel_size=voxel_size
        )
        _assert_same_clustered_mesh(
            decimated_vertices_wp, decimated_faces_wp, vertices_o3d, faces_o3d
        )


@pytest.mark.parametrize("voxel_fraction", [0.03, 0.15])
@pytest.mark.parity("cluster_decimate_meshlab", "pymeshlab")
def test_cluster_decimate_matches_pymeshlab(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], voxel_fraction: float
) -> None:
    """
    Class B (unreferenced cells dropped): ``method="meshlab"`` is MeshLab's clustering.

    ``meshing_decimation_clustering`` grows the box by one cell on every side, divides each axis
    into ``floor(extent / voxel_size)`` stretched cells, averages each cell over its face corners
    and keeps reversed twins, as Open3D does. Its vertices and faces come in hash order, the
    named transform; the vertices match to 4e-6. ``contraction="closest"`` against
    ``generate_sampling_clustered_vertex(sampling="Closest to center")`` on the same grid is
    Class A on positions: every input vertex is one of MeshLab's samples or not, so the two sets
    are equal exactly, up to order.

    Non-vacuity: the two grids differ (MeshLab's face count is not Open3D's at either size), and
    the reference keeps reversed twins. **Mutation probe, measured:** Open3D's per-vertex mean on
    MeshLab's grid moves the vertices by up to 0.035 / 0.061 (3 500x the tolerance and more), and
    Open3D's grid changes the face count at both sizes, asserted below.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_np = mesh_wp.points.numpy().astype(np.float64)
    voxel_size = voxel_fraction * float(np.linalg.norm(np.ptp(vertices_np, axis=0)))

    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(ml.Mesh(vertices_np, mesh_tm.faces))
    meshset_pml.meshing_decimation_clustering(threshold=ml.PureValue(voxel_size))
    faces_pml = meshset_pml.current_mesh().face_matrix()
    assert len(np.unique(np.sort(faces_pml, axis=1), axis=0)) < len(faces_pml)

    decimated_vertices_wp, decimated_faces_wp = od.remesh.cluster_decimate(
        mesh_wp.points, mesh_wp.indices, voxel_size=voxel_size, method="meshlab"
    )
    _assert_same_clustered_mesh(
        decimated_vertices_wp,
        decimated_faces_wp,
        meshset_pml.current_mesh().vertex_matrix(),
        faces_pml,
    )
    open3d_faces_wp = od.remesh.cluster_decimate(
        mesh_wp.points, mesh_wp.indices, voxel_size=voxel_size
    )[1]
    assert open3d_faces_wp.size != decimated_faces_wp.size

    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(ml.Mesh(vertices_np, mesh_tm.faces))
    meshset_pml.generate_sampling_clustered_vertex(
        threshold=ml.PureValue(voxel_size), sampling="Closest to center"
    )
    closest_vertices_wp, closest_faces_wp = od.remesh.cluster_decimate(
        mesh_wp.points,
        mesh_wp.indices,
        voxel_size=voxel_size,
        contraction="closest",
        method="meshlab",
    )
    assert_nearest_bijection(
        closest_vertices_wp.numpy().astype(np.float64),
        meshset_pml.current_mesh().vertex_matrix(),
        0.0,
    )
    assert np.array_equal(closest_faces_wp.numpy(), decimated_faces_wp.numpy())


@pytest.mark.parametrize(
    ("mesh_name", "voxel_fraction"),
    [("icosphere", 0.05), ("icosphere", 0.1), ("sphere_irregular", 0.1), ("sphere_irregular", 0.2)],
)
@pytest.mark.parity("cluster_decimate_meshlib", "meshlib")
def test_cluster_decimate_meshlib_method_matches_meshlib(
    request: pytest.FixtureRequest, device: str, mesh_name: str, voxel_fraction: float
) -> None:
    """
    Class A (point sets up to order): ``method="meshlib"`` keeps MeshLib's sampled vertices.

    With ``contraction="closest"``, against ``verticesGridSampling``. MeshLib returns a bitset of
    one vertex per occupied cell of its grid (the faces' bounding box split into
    ``ceil(extent / voxel_size)`` stretched cells, the vertex nearest the cell centre in
    ``float32``, ties to the lowest index); ordito's output vertices are those positions, compared
    with ``od.equality.points_allclose`` at zero tolerance. Measured: equal exactly on CPU and
    CUDA at every size here, and on ``icosphere(4)`` at 1-30 % of the diagonal, so no cell of
    these closed surfaces loses its faces and the counts agree.

    Non-vacuity: the reference samples down (several vertices a cell), and the default grid
    selects another set at every size, asserted below. ``icosphere(4)`` is symmetric, so
    vertices tie for the centre of a cell: **mutation probes, measured:** the fused
    ``wp.length_sq`` distance on CUDA picks 4 of 128 vertices differently at 10 %; dropping the
    clamp to the last cell turns the vertices on the box's maximum into cells of their own and
    fails every case.
    """
    if mesh_name == "icosphere":
        sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=4)
        faces_np = sphere_tm.faces
    else:
        mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
        vertices_wp, faces_wp, faces_np = mesh_wp.points, mesh_wp.indices, mesh_tm.faces
    # MeshLib takes the positions as ordito holds them, in float32.
    vertices_np = vertices_wp.numpy()
    voxel_size = voxel_fraction * float(np.linalg.norm(np.ptp(vertices_np, axis=0)))
    sampled_ml = mm.verticesGridSampling(
        mm.MeshPart(numpy_to_meshlib(vertices_np, faces_np)), voxel_size
    )
    selected_np = meshlib_bitset_to_numpy(sampled_ml, vertices_wp.size)
    n_selected = int(selected_np.sum())
    assert 0 < n_selected < vertices_wp.size // 3  # non-vacuity: several vertices a cell

    sampled_wp, sampled_faces_wp = od.remesh.cluster_decimate(
        vertices_wp, faces_wp, voxel_size=voxel_size, contraction="closest", method="meshlib"
    )
    selected_wp = wp.array(vertices_np[selected_np], dtype=wp.vec3, device=device)
    assert sampled_wp.size == n_selected
    assert od.equality.points_allclose(sampled_wp, selected_wp, rtol=0.0, atol=0.0)
    assert sampled_faces_wp.size > 0

    default_wp = od.remesh.cluster_decimate(
        vertices_wp, faces_wp, voxel_size=voxel_size, contraction="closest"
    )[0]
    assert default_wp.size != n_selected or not od.equality.points_allclose(
        default_wp, selected_wp, rtol=0.0, atol=0.0
    )


@pytest.mark.parametrize("voxel_size", [1e-3, 0.1])
@pytest.mark.parametrize("contraction", ["average", "closest"])
def test_cluster_decimate_matches_a_numpy_transcription(
    device: str, voxel_size: float, contraction: Literal["average", "closest"]
) -> None:
    """
    Class A against a NumPy transcription of the definition, up to numbering.

    The transcription bins the vertices, keeps the welded faces with three distinct cells, merges
    same-winding repeats and places each kept cell's vertex; ``od.equality.meshes_allclose``
    compares the meshes up to vertex numbering, face order and face rotation (exactly for
    ``"closest"``, the vertex nearest its cell's centre, the lowest index on a tie). The two sizes
    cover nothing merging (more distinct faces than vertices) and welding that leaves both kinds
    of repeat, asserted below: same-winding duplicates, merged, and reversed twins, kept.

    The deterministic setting's numbering is pinned beside it: kept cells in the order of their
    smallest input vertex, faces in the order of their representative (the smallest input face
    of each merged class), each in that face's own winding.
    """
    # Three concentric sheets a hair apart, the innermost reversed -- a thin shell. They weld into
    # the same cells, so their faces map onto the same cluster triples, two sheets in one winding
    # and the third in the other.
    sphere_tm = tm.creation.icosphere(subdivisions=3, radius=1.0)
    n_sheet = sphere_tm.vertices.shape[0]
    vertices_wp, faces_wp = numpy_to_warp(
        np.concatenate(
            (sphere_tm.vertices, 1.001 * sphere_tm.vertices, 1.002 * sphere_tm.vertices)
        ),
        np.concatenate(
            (sphere_tm.faces, sphere_tm.faces + n_sheet, sphere_tm.faces[:, ::-1] + 2 * n_sheet)
        ),
        device,
    )
    out_vertices_wp, out_faces_wp = od.remesh.cluster_decimate(
        vertices_wp, faces_wp, voxel_size=voxel_size, contraction=contraction
    )
    voxel, origin, bound = od.voxels.resolve_voxel_grid(
        vertices_wp, voxel_size, return_cell_bound=True
    )
    vertices_np = vertices_wp.numpy()
    local_np = (vertices_np - np.array(origin, dtype=np.float32)) * np.float32(1.0 / voxel)
    cells_np = np.floor(local_np).astype(np.int64)
    keys_np = cells_np[:, 0] + bound * (cells_np[:, 1] + bound * cells_np[:, 2])
    _keys, labels_np = np.unique(keys_np, return_inverse=True)
    remapped_np = labels_np[faces_wp.numpy().reshape(-1, 3)]
    distinct = (
        (remapped_np[:, 0] != remapped_np[:, 1])
        & (remapped_np[:, 1] != remapped_np[:, 2])
        & (remapped_np[:, 0] != remapped_np[:, 2])
    )
    surviving_np = remapped_np[distinct]
    # Kept cells numbered by their smallest vertex: the deterministic setting's order.
    smallest_np = np.full(labels_np.max() + 1, len(vertices_np))
    np.minimum.at(smallest_np, labels_np, np.arange(len(vertices_np)))
    kept_np = np.unique(surviving_np)
    kept_np = kept_np[np.argsort(smallest_np[kept_np])]
    rank_np = np.full(labels_np.max() + 1, -1)
    rank_np[kept_np] = np.arange(kept_np.size)
    ranked_np = rank_np[surviving_np]
    # Same-winding repeats share their rows rotated to start at the smallest; ``np.unique``'s
    # first index is each class's smallest face, and faces follow those in order.
    rotated_np = canonical_winding(ranked_np)
    _rows, first_np = np.unique(rotated_np, axis=0, return_index=True)
    expected_faces_np = ranked_np[np.sort(first_np)]
    if voxel_size > 0.01:
        # Non-vacuity: welding made same-winding duplicates and reversed twins.
        assert first_np.size < surviving_np.shape[0]
        assert np.unique(np.sort(ranked_np, axis=1), axis=0).shape[0] < first_np.size
    else:
        assert first_np.size > len(vertices_np)  # non-vacuity: more faces than vertices

    vertex_rank_np = rank_np[labels_np]
    if contraction == "average":
        sums_np = np.zeros((kept_np.size, 3))
        np.add.at(sums_np, vertex_rank_np[vertex_rank_np >= 0], vertices_np[vertex_rank_np >= 0])
        counts_np = np.bincount(vertex_rank_np[vertex_rank_np >= 0], minlength=kept_np.size)
        expected_vertices_np = sums_np / counts_np[:, None]
        atol = 1e-5
    else:
        # The vertex nearest its cell's centre, ties to the lowest index.
        centres_np = np.array(origin, dtype=np.float32) + (cells_np + 0.5).astype(
            np.float32
        ) * np.float32(voxel)
        distance_np = np.sum((vertices_np - centres_np) ** 2, axis=1)
        order_np = np.lexsort((np.arange(len(vertices_np)), distance_np, vertex_rank_np))
        ranks_sorted_np = vertex_rank_np[order_np]
        first_in_rank_np = order_np[np.searchsorted(ranks_sorted_np, np.arange(kept_np.size))]
        expected_vertices_np = vertices_np[first_in_rank_np]
        atol = 0.0
    expected_vertices_wp, expected_faces_wp = numpy_to_warp(
        expected_vertices_np, expected_faces_np, device
    )
    assert od.equality.meshes_allclose(
        out_vertices_wp, out_faces_wp, expected_vertices_wp, expected_faces_wp, rtol=0.0, atol=atol
    )
    # The deterministic numbering (the suite runs with the setting on).
    assert np.array_equal(out_faces_wp.numpy().reshape(-1, 3), expected_faces_np)
    assert np.allclose(out_vertices_wp.numpy(), expected_vertices_np, rtol=0.0, atol=atol)
    assert 3 * n_sheet == len(vertices_np)


@pytest.mark.parametrize("method", ["open3d", "meshlab"])
@pytest.mark.parametrize("voxel_fraction", [0.05, 0.35])
def test_cluster_decimate_average_is_reproducible_when_deterministic(
    device: str,
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
    voxel_fraction: float,
    method: Literal["open3d", "meshlab"],
) -> None:
    """
    Not a parity assert: under the deterministic setting repeated calls agree bit for bit.

    Each cell's mean is added in one fixed order and the output numbered from the input's; the off
    mode numbers in arrival order, so its mesh is compared up to numbering
    (``od.equality.meshes_allclose``): its arrival-order atomics agree to ``float32`` round-off
    and, on the CPU device, bit for bit, since the fixed order there is the ascending vertex order
    its atomics commit in. Without it every CUDA call returned different
    positions. The fine cells hold up to 23 vertices, each added by one thread; the coarsest cell
    holds 139, past ``kernels/scatter.SORTED_RUN_SERIAL_MAX``, so a block's strided lanes and fold
    add it. MeshLab's mean adds a cell's face corners, three a face, in the same two forms.
    """
    mesh_tm, mesh_wp = sphere_irregular
    voxel_size = voxel_fraction * float(np.linalg.norm(mesh_tm.extents))
    vertices_wp, faces_wp = od.remesh.cluster_decimate(
        mesh_wp.points, mesh_wp.indices, voxel_size=voxel_size, method=method
    )
    vertices_np, faces_np = vertices_wp.numpy(), faces_wp.numpy()
    assert 0 < len(vertices_np) < len(mesh_tm.vertices) // 2
    for _ in range(4):
        again_vertices_wp, again_faces_wp = od.remesh.cluster_decimate(
            mesh_wp.points, mesh_wp.indices, voxel_size=voxel_size, method=method
        )
        assert np.array_equal(again_vertices_wp.numpy(), vertices_np)
        assert np.array_equal(again_faces_wp.numpy(), faces_np)
    with od.config.deterministic(False):
        arrival_vertices_wp, arrival_faces_wp = od.remesh.cluster_decimate(
            mesh_wp.points, mesh_wp.indices, voxel_size=voxel_size, method=method
        )
    # One lane per block on the CPU, so the fixed order is the atomics' ascending one.
    exact = device == "cpu" and not wp.config.enable_cpu_blocks
    assert od.equality.meshes_allclose(
        arrival_vertices_wp,
        arrival_faces_wp,
        vertices_wp,
        faces_wp,
        rtol=0.0 if exact else 1e-5,
        atol=0.0 if exact else 1e-5,
    )


def test_cluster_decimate_default_voxel_size(device: str) -> None:
    """The default is 1% of the bounding-box diagonal, matching MeshLab's ``threshold``."""
    _sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=4)
    default_faces_wp = od.remesh.cluster_decimate(vertices_wp, faces_wp)[1]
    diagonal = float(np.linalg.norm(np.array([2.0, 2.0, 2.0])))
    explicit_faces_wp = od.remesh.cluster_decimate(
        vertices_wp, faces_wp, voxel_size=0.01 * diagonal
    )[1]
    assert default_faces_wp.size == explicit_faces_wp.size


def test_cluster_decimate_invalid(device: str) -> None:
    _sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=2)
    with pytest.raises(ValueError, match="voxel_size > 0"):
        od.remesh.cluster_decimate(vertices_wp, faces_wp, voxel_size=0.0)
    with pytest.raises(ValueError, match="contraction must be"):
        od.remesh.cluster_decimate(vertices_wp, faces_wp, contraction="quadric")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="method must be 'open3d', 'meshlab' or 'meshlib'"):
        od.remesh.cluster_decimate(vertices_wp, faces_wp, method="vcg")  # pyright: ignore[reportArgumentType]


def test_cluster_decimate_collapses_to_nothing(device: str) -> None:
    """
    A cell wider than the mesh collapses every face, and the output is empty, not a lone vertex.

    Not a library comparison: Open3D keeps the cluster as an unreferenced vertex (see the
    ``cluster_decimate`` Notes), so no reference returns this answer. It is the one input where no
    cluster is referenced and no face class survives the dedup. Open3D's grid only:
    ``method="meshlab"`` divides the grown box into at least two cells per axis, so a cell wall
    always passes through the box's centre and the faces across it survive, as in MeshLab.
    """
    _sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=2)
    for contraction in ("average", "closest"):
        out_vertices_wp, out_faces_wp = od.remesh.cluster_decimate(
            vertices_wp, faces_wp, voxel_size=100.0, contraction=contraction
        )
        assert out_vertices_wp.size == 0
        assert out_faces_wp.size == 0


# ---------------------------------------------------------------------------
# Quadric edge-collapse decimation vs igl / open3d / pymeshlab
# ---------------------------------------------------------------------------


def _inverted_face_count(vertices_np: np.ndarray, faces_np: np.ndarray) -> int:
    """
    Faces whose outward normal points *inward* on a star-shaped mesh centred on the origin.

    The failure mode an unguarded quadric method produces at a high reduction ratio, and cheap to
    detect on a sphere: a correctly oriented face has its normal agreeing with its own centroid.
    """
    mesh_tm = tm.Trimesh(vertices_np, faces_np, process=False)
    centroids_np = mesh_tm.vertices[mesh_tm.faces].mean(axis=1)
    return int((np.einsum("ij,ij->i", mesh_tm.face_normals, centroids_np) < 0.0).sum())


_QUADRIC_SPHERE_CACHE: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, float]] = {}


def _quadric_decimated_sphere(
    device: str, target_faces: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Return ordito's decimation of ``icosphere(4)`` and its two-sided deviation from the input.

    ``(vertices, faces, deviation)``: ``(n, 3)`` float64 positions, ``(target_faces, 3)`` faces,
    and the surface Hausdorff distance the reference comparisons bound. The four reference tests
    below compare against the same decimation at the same targets, so it is computed once per
    ``(device, target_faces)`` and handed out as read-only host arrays -- no test can mutate what a
    later one reads.
    """
    key = (str(device), target_faces)
    if key not in _QUADRIC_SPHERE_CACHE:
        sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=4)
        decimated_vertices_wp, decimated_faces_wp = od.remesh.quadric_decimate(
            vertices_wp, faces_wp, target_faces=target_faces
        )
        decimated_vertices_np = decimated_vertices_wp.numpy().astype(np.float64)
        decimated_faces_np = decimated_faces_wp.numpy().reshape(-1, 3)
        decimated_vertices_np.flags.writeable = False
        decimated_faces_np.flags.writeable = False
        deviation = hausdorff_surface_two_sided(
            np.ascontiguousarray(sphere_tm.vertices, dtype=np.float64),
            np.asarray(sphere_tm.faces),
            decimated_vertices_np,
            decimated_faces_np,
        )
        _QUADRIC_SPHERE_CACHE[key] = (decimated_vertices_np, decimated_faces_np, deviation)
    return _QUADRIC_SPHERE_CACHE[key]


@pytest.mark.parametrize("target_faces", [2560, 1024, 512])
@pytest.mark.parity("quadric_decimate", "igl", "open3d")
def test_quadric_decimate_beats_igl_and_open3d_on_deviation(device: str, target_faces: int) -> None:
    """
    Class C (a deviation bound): at the same face count, no *worse* than two serial references.

    The batched-parallel formulation picks a different sequence of collapses from a serial
    priority queue, so the comparison is by deviation rather than by equality, and it comes out
    clearly ahead. Measured two-sided Hausdorff to the input icosphere, identical on both devices:

    | target faces | ordito | / igl | / Open3D |
    |---|---|---|---|
    | 2 560 | 0.00209 | 0.354 | 0.573 |
    | 1 024 | 0.00567 | 0.424 | 0.493 |
    | 512 | 0.00900 | 0.361 | 0.381 |

    So the bound is **0.75x** the better of the two, a 1.3x margin on the worst reading (0.573):
    ordito must *beat* both serial references by a quarter, not merely stay within a slack above
    them. **Bug class excluded:** a collapse order or placement that lets the error concentrate --
    a quadric summed over the wrong faces or a placement off the minimizer reads as a deviation at
    or above the references', which this bound refuses.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=4, radius=1.0)
    vertices_np = np.ascontiguousarray(sphere_tm.vertices, dtype=np.float64)
    faces_np = np.ascontiguousarray(sphere_tm.faces, dtype=np.int64)

    decimated_igl = igl.decimate(vertices_np, faces_np, target_faces)
    igl_tm = tm.Trimesh(np.asarray(decimated_igl[0]), np.asarray(decimated_igl[1]), process=False)
    mesh_o3d = trimesh_to_open3d(sphere_tm).simplify_quadric_decimation(
        target_number_of_triangles=target_faces
    )
    o3d_tm = open3d_to_trimesh(mesh_o3d)

    _decimated_vertices_np, decimated_faces_np, deviation_wp = _quadric_decimated_sphere(
        device, target_faces
    )
    assert decimated_faces_np.shape[0] == target_faces

    deviation_igl = hausdorff_surface_two_sided(
        vertices_np, np.asarray(sphere_tm.faces), igl_tm.vertices, igl_tm.faces
    )
    deviation_o3d = hausdorff_surface_two_sided(
        vertices_np, np.asarray(sphere_tm.faces), o3d_tm.vertices, o3d_tm.faces
    )
    assert deviation_wp <= 0.75 * min(deviation_igl, deviation_o3d)


def test_quadric_decimate_emits_no_inverted_or_degenerate_faces(device: str) -> None:
    """The normal-flip guard's job: even at 5% of the triangles, nothing folds over or tears."""
    _sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=4)
    decimated_vertices_wp, decimated_faces_wp = od.remesh.quadric_decimate(
        vertices_wp, faces_wp, target_ratio=0.05
    )
    vertices_np = decimated_vertices_wp.numpy().astype(np.float64)
    faces_np = decimated_faces_wp.numpy().reshape(-1, 3)
    assert _inverted_face_count(vertices_np, faces_np) == 0
    assert _degenerate_face_count(vertices_np, faces_np) == 0
    assert od.validation.is_edge_manifold(decimated_faces_wp, allow_boundary_edges=False)
    assert od.validation.is_winding_consistent(decimated_faces_wp)
    assert od.measures.euler_characteristic(decimated_faces_wp) == 2


def test_quadric_decimate_keeps_the_features_of_a_cube(device: str) -> None:
    """
    Class C (a feature-distance bound): a cube's twelve edges are its whole shape.

    This is the property that distinguishes a quadric method from a length-driven one: the flat
    faces have zero quadric cost to collapse and the creases have a large one, so the sharp edges
    survive down to the coarsest usable mesh. Checked as the surviving dihedral distribution, which
    is invariant to *which* particular collapses happened. Measured, both devices: the bounds and
    the volume are reproduced exactly (0.0 error) at 76 faces, and the 95th-percentile dihedral is
    90 degrees; the bounds and the volume are asserted at ``1e-5``. **Bug class excluded:** a
    decimator that rounds the creases off, which loses volume at the corners.
    """
    box_tm = tm.creation.box(extents=[1.0, 1.0, 1.0]).subdivide().subdivide().subdivide()
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(box_tm.vertices), np.asarray(box_tm.faces), device
    )
    decimated_vertices_wp, decimated_faces_wp = od.remesh.quadric_decimate(
        vertices_wp, faces_wp, target_ratio=0.1
    )
    decimated_tm = warp_to_trimesh(decimated_vertices_wp, decimated_faces_wp)
    # Still a box: the same eight corners, the same volume, and 90-degree edges intact.
    assert np.allclose(decimated_tm.bounds, box_tm.bounds, rtol=1e-5, atol=1e-5)
    assert np.isclose(decimated_tm.volume, box_tm.volume, rtol=1e-5, atol=1e-5)
    angles_np = np.rad2deg(np.abs(decimated_tm.face_adjacency_angles))
    assert np.percentile(angles_np, 95.0) > 85.0


@pytest.mark.parity("quadric_decimate", "pymeshlab")
def test_quadric_decimate_reaches_pymeshlab_quality(device: str) -> None:
    """
    Class C (a quality bound): MeshLab drives the same metric serially, so it sets the bar.

    Its ``autoclean`` default deletes unreferenced vertices, so the MeshSet is built fresh here (it
    is one of the two filters recorded as not idempotent even in geometry). Compared by deviation,
    as with the other two references: measured on ``icosphere(4)`` at 1 024 faces, ordito's
    two-sided Hausdorff is **0.851x** MeshLab's on both devices (0.929x at 2 560, 0.707x at 512), so
    the bound is "no worse than MeshLab", 1.0x, rather than a slack above it.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=4, radius=1.0)
    target_faces = 1024
    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(
        ml.Mesh(
            np.ascontiguousarray(sphere_tm.vertices, dtype=np.float64),
            np.ascontiguousarray(sphere_tm.faces, dtype=np.int32),
        )
    )
    meshset_pml.meshing_decimation_quadric_edge_collapse(targetfacenum=target_faces)
    mesh_pml = meshset_pml.current_mesh()
    pml_tm = tm.Trimesh(mesh_pml.vertex_matrix(), mesh_pml.face_matrix(), process=False)

    vertices_np = np.ascontiguousarray(sphere_tm.vertices, dtype=np.float64)
    _, _, deviation_wp = _quadric_decimated_sphere(device, target_faces)
    deviation_pml = hausdorff_surface_two_sided(
        vertices_np, np.asarray(sphere_tm.faces), pml_tm.vertices, pml_tm.faces
    )
    assert deviation_wp <= deviation_pml


@pytest.mark.parametrize("target_faces", [2560, 1024])
@pytest.mark.parity("quadric_decimate", "meshlib")
def test_quadric_decimate_matches_meshlib_quality(device: str, target_faces: int) -> None:
    """
    Class C (a deviation bound): the same face count, reached by a different collapse order.

    ``decimateMesh`` takes a **deleted**-face budget rather than a target, so the named transform is
    ``maxDeletedFaces = n_faces - target_faces``; fed that, it lands on exactly the requested count
    on both targets here, as ordito does. ``packMesh=True`` is required to read the result at all
    -- without it ``getNumpyFaces`` returns the pre-decimation buffer padded with degenerate
    ``[0, 0, 0]`` rows, which is the hazard
    [`meshlib_to_trimesh`][tests.conversions.meshlib_to_trimesh] exists for.

    There is no correspondence between the outputs -- two greedy quadric solvers with different
    tie-breaking pick different collapses -- so the comparison is the deviation from the *input*
    surface, which is what a decimator is trying to minimize. Measured on ``icosphere(4)``, both
    devices: ordito is **1.065x** MeshLib's deviation at 2 560 faces and **0.848x** at 1 024, so
    the bound is set at 1.2x (a 1.13x margin on the worse reading).

    **Bug class excluded:** a decimator that reaches the face count by collapsing the wrong edges,
    which shows up as a deviation several times the reference's rather than a third above it.
    **Mutation probe, measured:** the same comparison at ``target_faces=512`` (an eighth of the
    input) gives deviations an order of magnitude larger on both sides, so a fixed absolute
    threshold would not separate the two; the *ratio* is what stays near one.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=4, radius=1.0)
    vertices_np = np.ascontiguousarray(sphere_tm.vertices, dtype=np.float64)
    faces_np = np.asarray(sphere_tm.faces)

    _, decimated_faces_np, deviation_wp = _quadric_decimated_sphere(device, target_faces)

    mesh_ml = numpy_to_meshlib(sphere_tm.vertices, sphere_tm.faces)
    settings_ml = mm.DecimateSettings()
    settings_ml.maxDeletedFaces = faces_np.shape[0] - target_faces
    settings_ml.packMesh = True
    result_ml = mm.decimateMesh(mesh_ml, settings_ml)
    decimated_tm = meshlib_to_trimesh(mesh_ml)

    assert result_ml.facesDeleted > 0  # non-vacuity: the reference really decimated
    assert decimated_tm.faces.shape[0] == target_faces
    assert decimated_faces_np.shape[0] == target_faces

    deviation_ml = hausdorff_surface_two_sided(
        vertices_np, faces_np, decimated_tm.vertices, decimated_tm.faces
    )
    assert deviation_ml > 0.0
    assert deviation_wp <= 1.2 * deviation_ml


@pytest.mark.parametrize("target_faces", [2560, 1024, 512])
@pytest.mark.parity("quadric_decimate", "pyvista")
def test_quadric_decimate_stays_within_the_pyvista_band(device: str, target_faces: int) -> None:
    """
    Class C by deviation, against the one reference of the four that is measurably better.

    That is the finding this row exists to record rather than hide. ``vtkDecimatePro`` (which is
    what ``PolyData.decimate`` wraps) hits the requested count exactly and, on ``icosphere(4)``,
    leaves a *smaller* two-sided surface deviation than ordito's batched-parallel collapse at the
    finest target: measured, both devices, ordito is **1.252 / 0.930 / 0.913x** VTK's deviation at
    2 560 / 1 024 / 512 faces (ordito 0.00209 / 0.00567 / 0.00900). So the bound here is a *band*,
    at 1.5x with a 1.2x margin on the worst reading, and not the one-sided "beats" the igl / open3d
    test asserts.

    The same measurement puts the references in order, which is what makes the band meaningful
    rather than arbitrary: at 2 560 faces, pyvista < MeshLib < ordito < MeshLab < Open3D < igl.
    Serial priority queues are not all alike, and VTK's is the strongest of them;
    [`test_quadric_decimate_beats_igl_and_open3d_on_deviation`] keeps the lower half of that
    ordering live at the same three targets by requiring ordito to beat the other two by a quarter
    on the same decimation, so a regression cannot hide inside this band.

    ``decimate_pro`` is deliberately **not** the row even though pyvista exposes it: it only
    *removes* vertices, so every surviving point stays exactly on the sphere (mean ``| |r| - 1 |`` =
    1.4e-17 against 6.5e-04 for ``decimate`` and 6.3e-04 for ordito, asserted below). A
    vertex-removal decimator cannot be beaten on sphere deviation by anything that places new
    vertices, so comparing against it would measure that constraint rather than the quality.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=4, radius=1.0)
    vertices_np = np.ascontiguousarray(sphere_tm.vertices, dtype=np.float64)
    faces_np = np.asarray(sphere_tm.faces)
    mesh_pv = trimesh_to_pyvista(sphere_tm)

    decimated_pv = mesh_pv.decimate(1.0 - target_faces / faces_np.shape[0])
    assert decimated_pv.n_faces == target_faces, "the reference hit the target it is compared at"
    pv_tm = tm.Trimesh(
        np.asarray(decimated_pv.points), np.asarray(decimated_pv.regular_faces), process=False
    )

    decimated_vertices_np, decimated_faces_np, deviation_wp = _quadric_decimated_sphere(
        device, target_faces
    )
    assert decimated_faces_np.shape[0] == target_faces

    deviation_pv = hausdorff_surface_two_sided(vertices_np, faces_np, pv_tm.vertices, pv_tm.faces)
    assert deviation_pv > 0.0
    assert deviation_wp <= 1.5 * deviation_pv

    # The kind-of-algorithm discriminator: decimate_pro only removes, the other two place.
    def radius_error(points_np: np.ndarray) -> float:
        return float(np.abs(np.linalg.norm(points_np, axis=1) - 1.0).mean())

    assert radius_error(np.asarray(mesh_pv.decimate_pro(0.5).points)) < 1e-12
    assert radius_error(np.asarray(mesh_pv.decimate(0.5).points)) > 1e-5
    assert radius_error(decimated_vertices_np) > 1e-5


@pytest.mark.parametrize("target_faces", [2560, 1024, 512])
@pytest.mark.parity("quadric_decimate_qslim", "igl")
def test_quadric_decimate_matches_igl_qslim_on_deviation(device: str, target_faces: int) -> None:
    """
    Class C by deviation: within 1.25x of ``igl.qslim``, libigl's Garland-Heckbert decimator.

    ``igl.decimate``, the igl row of ``quadric_decimate``, collapses the shortest edge to its
    midpoint by default, so it is not a quadric method; ``qslim`` is (quadric cost, quadric-optimal
    placement, a serial queue). Measured two-sided Hausdorff to ``icosphere(4)``, both devices:

    | target faces | ordito | qslim | ordito / qslim | igl.decimate / qslim |
    |---|---|---|---|---|
    | 2 560 | 0.00209 | 0.00210 | 0.993 | 2.80 |
    | 1 024 | 0.00567 | 0.00618 | 0.917 | 2.17 |
    | 512 | 0.00900 | 0.01187 | 0.758 | 2.10 |

    The bound is 1.25x qslim's deviation, a 1.26x margin on the worst reading. **Bug class
    excluded:** a quadric summed over the wrong faces or a placement off the quadric's minimizer.
    **Mutation probe**, run below: igl's own midpoint-placement decimation, the placement such a
    bug degrades to, reads 2.1-2.8x qslim and fails the bound.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=4, radius=1.0)
    vertices_np = np.ascontiguousarray(sphere_tm.vertices, dtype=np.float64)
    faces_np = np.asarray(sphere_tm.faces)

    faces_int32_np = np.asfortranarray(faces_np, dtype=np.int32)
    vertices_qslim_igl, faces_qslim_igl, _birth_faces_igl, _birth_vertices_igl = igl.qslim(
        np.asfortranarray(vertices_np), faces_int32_np, target_faces
    )
    assert np.asarray(faces_qslim_igl).shape[0] == target_faces, "qslim reached the target"
    deviation_igl = hausdorff_surface_two_sided(
        vertices_np, faces_np, np.asarray(vertices_qslim_igl), np.asarray(faces_qslim_igl)
    )

    _decimated_vertices_np, decimated_faces_np, deviation_wp = _quadric_decimated_sphere(
        device, target_faces
    )
    assert decimated_faces_np.shape[0] == target_faces
    assert deviation_igl > 0.0
    assert deviation_wp <= 1.25 * deviation_igl

    midpoint_igl = igl.decimate(np.asfortranarray(vertices_np), faces_int32_np, target_faces)
    deviation_midpoint_igl = hausdorff_surface_two_sided(
        vertices_np, faces_np, np.asarray(midpoint_igl[0]), np.asarray(midpoint_igl[1])
    )
    assert deviation_midpoint_igl > 1.25 * deviation_igl


@pytest.mark.parametrize("target_ratio", [0.75, 0.5, 0.25])
def test_quadric_decimate_is_reproducible(device: str, target_ratio: float) -> None:
    """
    Ordito against ordito: repeated runs on one input return byte-identical meshes.

    The per-vertex quadrics are summed over each vertex's faces in ascending face order, not in the
    arrival order of the incidence rows a pass builds with atomics, so every cost, every tie the
    cost sort breaks and every placement is the same run to run on both devices. The graded height
    field is the input that exposes an order-dependent sum: its flat outer region is full of
    candidates whose costs differ only in their last bits, so a reordered float64 sum changes which
    collapse a pass commits. Mutation probe: accumulating the face quadrics with atomics, as the
    pass once did, gave a different mesh on every one of five CUDA runs at each of these ratios
    (and the same mesh five times at 0.1, which is why 0.1 is not one of them).

    **Bug class excluded:** an order-dependent floating-point reduction in the pass.
    """
    vertices_np, faces_np = _graded_height_field(65)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    outputs = []
    for _ in range(3):
        out_vertices_wp, out_faces_wp = od.remesh.quadric_decimate(
            vertices_wp, faces_wp, target_ratio=target_ratio
        )
        outputs.append((out_vertices_wp.numpy().tobytes(), out_faces_wp.numpy().tobytes()))
    assert len(outputs[0][1]) > 0
    assert outputs[1:] == outputs[:-1]


@wp.kernel  # pyright: ignore[reportUntypedFunctionDecorator]  # wp.kernel has no return annotation
def _probe_joined_sheets(
    points: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    rows: wp.array[wp.int32],
    exact: wp.int32,
    out_joins: wp.array[wp.bool],
) -> None:
    # Pair ``i`` collapses vertex ``2 i + 1`` onto vertex ``2 i``, both at the origin and staying.
    i = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]
    s = wp.int32(2 * i)  # pyright: ignore[reportArgumentType]
    r = wp.int32(s + 1)
    _folds, joins = kernel_remesh.collapse_fold_and_sheets(
        points, faces, offsets, rows, s, r, wp.vec3(), exact
    )
    out_joins[i] = joins  # pyright: ignore[reportIndexIssue]


def test_quadric_decimate_opposite_sheet_veto_ignores_row_order(device: str) -> None:
    """
    Ordito against ordito: the thin-part veto repeats whatever order a row holds its faces in.

    A pass fills its vertex-face rows in arrival order, and the veto reads the sign of the product
    of two area sums over them. Every pair here is two fans of six faces whose sums are orthogonal
    up to rounding, the second fan being the first turned a quarter about an axis normal to its
    sum, so a sum in row order takes either sign as the rows are shuffled: the assertion on the
    plain form says the pairs are that hard. ``bunny_decimated`` at 0.1 of its faces returned four
    different meshes in 40 CUDA runs that way with the deterministic setting on.

    **Bug class excluded:** an arrival-order float sum behind a branch of the decimation pass.
    """
    rng = np.random.default_rng(20261230)
    n, k = 4_000, 6
    rims = rng.uniform(-1.0, 1.0, (n, k, 2, 3))
    sums = np.cross(rims[:, :, 0], rims[:, :, 1]).sum(axis=1)
    sums /= np.linalg.norm(sums, axis=1, keepdims=True)
    axes = np.cross(sums, rng.normal(size=(n, 3)))
    axes = (axes / np.linalg.norm(axes, axis=1, keepdims=True))[:, None, None]
    turned = np.cross(axes, rims) + axes * (axes * rims).sum(axis=-1, keepdims=True)
    # Vertices ``2 i`` and ``2 i + 1`` are the pair, at the origin; the rims follow.
    rims_np = np.stack([rims, turned], axis=1).reshape(-1, 3)
    points_np = np.concatenate([np.zeros((2 * n, 3)), rims_np]).astype(np.float32)
    rim_ids = 2 * n + np.arange(rims_np.shape[0]).reshape(2 * n, k, 2)
    centres = np.broadcast_to(np.arange(2 * n)[:, None, None], (2 * n, k, 1))
    faces_np = np.concatenate([centres, rim_ids], axis=2).reshape(-1, 3).astype(np.int32)
    offsets_np = np.arange(0, 2 * n * k + 1, k, dtype=np.int32)
    points = wp.array(points_np, dtype=wp.vec3, device=device)
    faces = wp.array(faces_np.ravel(), dtype=wp.int32, device=device)
    offsets = wp.array(offsets_np, dtype=wp.int32, device=device)

    def verdicts(exact: int) -> np.ndarray:
        shuffled = []
        for _ in range(6):
            rows_np = rng.permuted(np.arange(2 * n * k).reshape(-1, k), axis=1).astype(np.int32)
            joins = wp.zeros(n, dtype=wp.bool, device=device)
            rows = wp.array(rows_np.ravel(), dtype=wp.int32, device=device)
            wp.launch(
                _probe_joined_sheets,
                dim=n,
                inputs=[points, faces, offsets, rows, exact, joins],
                device=device,
            )
            shuffled.append(joins.numpy())
        return np.stack(shuffled)

    exact_np = verdicts(1)
    assert np.array_equal(exact_np, np.broadcast_to(exact_np[0], exact_np.shape))
    assert 0.2 < exact_np[0].mean() < 0.8
    plain_np = verdicts(0)
    assert (plain_np != plain_np[0]).any(axis=0).mean() > 0.05


@pytest.mark.parametrize("feature", ["hub", "branching_rim"])
def test_quadric_decimate_sums_hub_and_branching_rim_quadrics_reproducibly(
    device: str, feature: Literal["hub", "branching_rim"]
) -> None:
    """
    Ordito against ordito: the two sums the ordered gather skips repeat under the setting.

    The vertex quadrics are summed in ascending face order only over rows of at most
    ``QUADRIC_ORDERED_ROW_MAX`` faces, and the boundary planes are added by atomics, which commit
    in arrival order once three or more meet at a vertex. One mesh has two cone apices of 200
    faces each, the other a rim vertex where four open fans meet (eight boundary edges), scattered
    through a scrambled sphere so their rows are filled from many blocks. With the setting on a
    hub's faces are summed exactly and a branching rim's planes in ascending neighbour order; in
    arrival order the pass's quadric table took a different
    value on each of 10 CUDA runs with the hubs, and two values in 10 with the branching rim (in
    each of three sessions).
    The table is compared rather than the output: a last-bit change in a quadric seldom moves a
    ``float32`` cost or placement, and so a test on the decimated mesh alone does not bite.

    **Bug class excluded:** an arrival-order float sum left in the decimation pass.
    """
    vertices_np, faces_np = _hub_or_branching_rim_mesh(feature)
    row_max = int(kernel_remesh.QUADRIC_ORDERED_ROW_MAX)
    assert (np.bincount(faces_np.ravel()).max() > row_max) == (feature == "hub")
    edges_np = np.sort(faces_np[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    unique_np, counts_np = np.unique(edges_np, axis=0, return_counts=True)
    rim_ends = np.bincount(unique_np[counts_np == 1].ravel())
    assert (rim_ends.size > 0 and rim_ends.max() >= 3) == (feature == "branching_rim")
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    tables = set()
    for _ in range(10):
        buffers = od.remesh._DecimationBuffers(
            vertices_wp, faces_wp, faces_np.shape[0] // 4, wp.float32(math.pi)
        )
        assert buffers.run_pass()
        assert buffers.run_pass()
        tables.add(buffers._quadrics.numpy().tobytes())
    assert len(tables) == 1


def _hub_or_branching_rim_mesh(
    feature: Literal["hub", "branching_rim"],
) -> tuple[np.ndarray, np.ndarray]:
    """Build a bipyramid of 200 sides, or four open fans sharing a rim vertex, in a sphere."""
    rng = np.random.default_rng(7)
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    if feature == "hub":
        sides = 200
        angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
        radii = 1.0 + 0.2 * rng.random(sides)
        heights = 0.15 * rng.standard_normal(sides)
        vertices = [
            [float(r * np.cos(a)), float(r * np.sin(a)), float(z)]
            for r, a, z in zip(radii, angles, heights, strict=True)
        ]
        vertices += [[0.0, 0.0, 1.0], [0.0, 0.0, -1.3]]
        for i in range(sides):
            j = (i + 1) % sides
            faces += [[i, j, sides], [j, i, sides + 1]]
        return _scattered_in_a_sphere(vertices, faces, rng)
    shared = 0
    vertices.append([4.0, 0.0, 0.0])
    for fan in range(4):
        direction = 2.0 * np.pi * fan / 4
        centre = len(vertices)
        vertices.append([4.0 + np.cos(direction), np.sin(direction), 0.1 * fan])
        rim = [shared]
        for i in range(1, 30):
            angle = direction + np.pi + (i / 30 - 0.5) * 1.5
            reach = 0.9 * (1.0 + 0.3 * rng.random())
            rim.append(len(vertices))
            vertices.append(
                [
                    4.0 + np.cos(direction) + reach * np.cos(angle),
                    np.sin(direction) + reach * np.sin(angle),
                    0.1 * fan + 0.05 * rng.standard_normal(),
                ]
            )
        faces += [[centre, rim[i], rim[i + 1]] for i in range(len(rim) - 1)]
    return _scattered_in_a_sphere(vertices, faces, rng)


def _scattered_in_a_sphere(
    vertices: list[list[float]], faces: list[list[int]], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Place the mesh beside a sphere and shuffle its vertices and faces through the sphere's."""
    sphere_vertices, sphere_faces = od.creation.icosphere(subdivisions=6)
    offset = len(vertices)
    all_vertices = np.vstack([np.asarray(vertices), sphere_vertices.numpy() * 0.3 + [8.0, 0, 0]])
    all_faces = np.vstack([np.asarray(faces), sphere_faces.numpy().reshape(-1, 3) + offset])
    permutation = rng.permutation(all_vertices.shape[0])
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(permutation.size)
    scrambled = inverse[all_faces][rng.permutation(all_faces.shape[0])]
    return all_vertices[permutation].astype(np.float32), scrambled.astype(np.int32)


def test_quadric_decimate_keeps_a_thin_part_without_slivers(device: str) -> None:
    """
    Not a library comparison: an invariant on a thin part, which no reference reports.

    A noisy hairpin -- a sheet folded back on itself, its two layers ``gap`` apart, with noise of
    the same size on the layers -- decimated to 1 % stands for a scan's thin parts and narrow
    slits. A memoryless quadric finds welding the two layers about as cheap as coarsening either
    one, and once welded the doubly covered sheet retracts in its own plane: the output loses the
    fold, and the input then lies far from it. ``collapse_joins_opposite_sheets`` vetoes a collapse
    whose endpoints face opposite ways, except one that removes a sliver. Over eight noise seeds
    the median of each output's 99th-percentile input-to-output distance must stay within four
    noise widths, and the median of each output's worst mean ratio above 0.015.

    Mutation probes, on both devices (they agree bit for bit here): without the veto the
    distance median is 2.6e-2 (6.5 noise widths; one seed 8.5e-2) against 9.9e-3; without the
    sliver exemption the distance holds but the worst-triangle median falls to 0.006, against 0.038.

    **Bug class excluded:** a decimation that welds the two sides of a thin part, and a thin-part
    rule that keeps the input's slivers to do it.
    """
    gap = 0.004
    sigma = 0.004
    distances = []
    worst_quality = []
    for seed in range(8):
        vertices_np, faces_np = _noisy_hairpin(gap, sigma, seed)
        vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
        out_vertices_wp, out_faces_wp = od.remesh.quadric_decimate(
            vertices_wp, faces_wp, target_ratio=0.01
        )
        assert out_faces_wp.size // 3 <= faces_np.shape[0] // 50
        squared_igl, _, _ = igl.point_mesh_squared_distance(
            vertices_np,
            out_vertices_wp.numpy().astype(np.float64),
            out_faces_wp.numpy().reshape(-1, 3).astype(np.int64),
        )
        distances.append(float(np.sqrt(np.percentile(np.asarray(squared_igl), 99))))
        worst_quality.append(
            float(
                od.triangles.face_quality(out_vertices_wp, out_faces_wp, metric="mean_ratio")
                .numpy()
                .min()
            )
        )
    assert np.median(distances) < 4.0 * sigma
    assert np.median(worst_quality) > 0.015


def _noisy_hairpin(gap: float, sigma: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    # An open unit sheet folded back on itself along ``x = 0``: two square layers ``gap`` apart
    # joined by a half-cylinder of four segments, as a ``(rows, profile)`` grid. Gaussian noise of
    # width ``sigma`` moves the layers' vertices off their planes; the bend stays exact.
    radius = gap / 2.0
    n = 40
    bend = np.linspace(-np.pi / 2.0, np.pi / 2.0, 5)
    profile = np.concatenate(
        [
            np.stack([np.linspace(1.0, 0.0, n, endpoint=False), np.full(n, -radius)], axis=1),
            np.stack([-radius * np.cos(bend), radius * np.sin(bend)], axis=1),
            np.stack([np.linspace(0.0, 1.0, n + 1)[1:], np.full(n, radius)], axis=1),
        ]
    )
    m = profile.shape[0]
    rows = np.linspace(0.0, 1.0, n + 1)
    vertices = np.zeros((rows.size, m, 3))
    vertices[:, :, 0] = profile[:, 0]
    vertices[:, :, 1] = rows[:, None]
    vertices[:, :, 2] = profile[:, 1]
    vertices = vertices.reshape(-1, 3)
    rng = np.random.default_rng(seed)
    layer = np.abs(vertices[:, 0]) > gap
    vertices[:, 2] += sigma * rng.standard_normal(vertices.shape[0]) * layer
    corner = (np.arange(rows.size - 1)[:, None] * m + np.arange(m - 1)[None, :]).reshape(-1)
    faces = np.concatenate(
        [
            np.stack([corner, corner + m, corner + 1], axis=1),
            np.stack([corner + 1, corner + m, corner + m + 1], axis=1),
        ]
    )
    return vertices, faces.astype(np.int64)


@pytest.mark.parametrize(("min_face_quality", "floor"), [(0.0, None), (0.1, 0.08)])
def test_quadric_decimate_min_face_quality_lifts_the_worst_triangles(
    device: str, min_face_quality: float, floor: float | None
) -> None:
    """
    Not a library comparison: ``min_face_quality`` is ordito's own option, no reference has it.

    ``icosphere(4)`` with 40 single-face holes, decimated to 5 %: each hole's rim keeps the input's
    density while the sphere around it coarsens twentyfold, which leaves needles along the rims.
    Unguarded the worst output mean ratio is 0.04 on CUDA and 0.02 on the CPU (asserted below
    0.06, so the guarded case is not vacuous); with the guard at 0.1 no collapse may take a face
    below the floor from above it, and the worst face measures 0.101 on both devices (asserted
    above 0.08). The target is reached in both cases. Mutation probe: the guard's threshold forced
    to 0 fails the 0.08 bound on both devices.

    **Bug class excluded:** a guard that is not wired through to the collapse veto, or that
    stalls the decimation short of its target.
    """
    vertices_wp, faces_wp = od.creation.icosphere(subdivisions=4, device=device)
    faces_np = faces_wp.numpy().reshape(-1, 3)
    keep = np.ones(faces_np.shape[0], dtype=bool)
    keep[np.random.default_rng(0).choice(faces_np.shape[0], size=40, replace=False)] = False
    holed_wp = wp.array(faces_np[keep].reshape(-1), dtype=wp.int32, device=device)
    target = int(0.05 * keep.sum())
    out_vertices_wp, out_faces_wp = od.remesh.quadric_decimate(
        vertices_wp, holed_wp, target_faces=target, min_face_quality=min_face_quality
    )
    assert out_faces_wp.size // 3 <= target
    worst = float(
        od.triangles.face_quality(out_vertices_wp, out_faces_wp, metric="mean_ratio").numpy().min()
    )
    if floor is None:
        assert worst < 0.06
    else:
        assert worst > floor


def test_quadric_decimate_reaches_its_target_and_floors_on_feature_angle(device: str) -> None:
    """
    Not a library comparison: no reference exposes ``feature_angle``'s effect on the floor.

    Two halves of one ``Notes`` claim. **The target is reached exactly whenever it is reachable**
    -- at the default, which freezes no interior edge, both 320 and 20 faces of ``icosphere(3)``
    are hit on the nose. And **a frozen-feature angle is what stops a decimation short**: at 30
    degrees a target of 20 stops far above it, because a sphere's own dihedral angles grow as it
    is coarsened until every edge is sharper than the angle and every vertex is a frozen corner.
    Raising the angle lowers the floor monotonically.

    **Bug class excluded:** a floor that moves for a reason other than the parameter the docstring
    names -- a decimation that silently stopped on the iteration cap, say, would give the same
    floor at every angle. The angle sweep is what separates the two, and it is asserted as a
    strict monotone decrease rather than at fixed values, since the exact floor is a property of
    the input rather than of the contract.
    """
    _sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=3)
    n_faces = faces_wp.size // 3
    assert n_faces == 1280  # non-vacuity: the fixture the floors below were measured on

    for target in (320, 20):
        reached = od.remesh.quadric_decimate(vertices_wp, faces_wp, target_faces=target)[1]
        assert reached.size // 3 == target

    floors = [
        od.remesh.quadric_decimate(vertices_wp, faces_wp, target_faces=20, feature_angle=angle)[
            1
        ].size
        // 3
        for angle in (30.0, 45.0, 60.0, 180.0)
    ]
    assert floors[0] > 20  # a frozen-feature angle really does stop short
    assert floors == sorted(floors, reverse=True)
    assert len(set(floors)) > 1  # the angle moves it, so the cap is not what binds
    assert floors[-1] == 20

    # The iteration cap is not what stops the 30-degree run: more passes give the identical mesh.
    patient = od.remesh.quadric_decimate(
        vertices_wp, faces_wp, target_faces=20, feature_angle=30.0, max_iter=400
    )[1]
    assert patient.size // 3 == floors[0]


@pytest.mark.parametrize("target_ratio", [0.5, 0.1])
def test_quadric_decimate_keeps_rim_vertices_on_the_surface(
    device: str, target_ratio: float
) -> None:
    """
    Not a library comparison: a bound on how far any output vertex sits from the input surface.

    A rim vertex's quadric is nearly singular in the direction off the rim, and on the graded
    height field's flat outer region its minimizer slid far out: before the boundary constraint
    plane one output vertex sat 1.16 bounding-box diagonals off the surface at a ratio of 0.5 and
    0.96 at 0.1. The worst vertex is now 3.1e-4 and 1.1e-3 of the diagonal; the bound sits 2.7x
    above the larger and over two orders of magnitude below the defect. Mutation probe: dropping
    the constraint (``BOUNDARY_QUADRIC_WEIGHT = 0``) fails the 0.1 arm.

    **Bug class excluded:** a placement that leaves the surface along a direction the quadric does
    not constrain.
    """
    vertices_np, faces_np = _graded_height_field(65)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    diagonal = float(np.linalg.norm(np.ptp(vertices_np, axis=0)))

    out_vertices_wp, out_faces_wp = od.remesh.quadric_decimate(
        vertices_wp, faces_wp, target_ratio=target_ratio
    )
    target = math.ceil(target_ratio * (faces_np.size // 3))
    assert target - 1 <= out_faces_wp.size // 3 <= target
    _points, distance_wp, _faces = od.proximity.closest_point_on_mesh(
        vertices_wp, faces_wp, out_vertices_wp
    )
    assert distance_wp.numpy().max() < 3e-3 * diagonal


def test_quadric_decimate_keeps_the_boundary(device: str) -> None:
    """
    Not a library comparison: every input boundary vertex stays on the output, corners included.

    The face planes say nothing about where a rim runs within the surface, so without the
    Garland-Heckbert boundary constraint a collapse that pulls the rim inwards or cuts a corner
    costs nothing, and boundaries were eroded first: on this patch at a tenth of its faces an input
    rim vertex sat 0.13 of the bounding-box diagonal from the output and a corner of the square was
    cut off by 0.8. With the constraint the worst rim vertex is within 9.2e-4 and all four corners
    survive exactly.

    **Bug class excluded:** a boundary collapse priced by the face planes alone.
    """
    n = 65
    vertices_np, faces_np = _graded_height_field(n)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    diagonal = float(np.linalg.norm(np.ptp(vertices_np, axis=0)))
    rim_np = od.boundary.boundary_vertex_indices(vertices_wp, faces_wp).numpy()
    assert rim_np.size == 4 * (n - 1)  # non-vacuity: the whole square rim

    out_vertices_wp, out_faces_wp = od.remesh.quadric_decimate(
        vertices_wp, faces_wp, target_ratio=0.1
    )
    _points, distance_wp, _faces = od.proximity.closest_point_on_mesh(
        out_vertices_wp,
        out_faces_wp,
        wp.array(vertices_np[rim_np].astype(np.float32), dtype=wp.vec3, device=device),
    )
    assert distance_wp.numpy().max() < 3e-3 * diagonal
    corners_np = vertices_np[[0, n - 1, n * (n - 1), n * n - 1]].astype(np.float32)
    out_vertices_np = out_vertices_wp.numpy()
    for corner_np in corners_np:
        assert (out_vertices_np == corner_np).all(axis=1).any()


def _closed_rings(faces_np: np.ndarray, n_vertices: int) -> list[set[int]]:
    """Return each vertex's closed 1-ring over a flat triangle buffer."""
    rings: list[set[int]] = [{v} for v in range(n_vertices)]
    for a, b, c in faces_np.reshape(-1, 3):
        rings[a] |= {b, c}
        rings[b] |= {a, c}
        rings[c] |= {a, b}
    return rings


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_quadric_decimate_commits_no_conflicting_collapses(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: every pass's committed collapses are pairwise non-conflicting.

    The pass commits an independent set over several rounds, and the set is only correct when no
    committed collapse has an endpoint in another's closed 1-rings: that is the condition under
    which applying them together is applying them one after another, so the link conditions, fold
    vetoes and placements the scoring computed still hold. Nothing downstream checks it -- a
    conflicting pair yields a plausible mesh. This reads each pass's collapse map (``remap[r] =
    s``, in the numbering the pass started from) against the adjacency of the faces it started
    from, on the pass that is issued and on the captured passes after it.

    **Bug class excluded:** a win test that misses a conflict, across the rounds of a pass as well
    as within one. Mutation probe: reading one endpoint's claim but not the other's fails both
    fixtures.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    buffers = od.remesh._DecimationBuffers(
        mesh_wp.points, mesh_wp.indices, len(mesh_tm.faces) // 10, wp.float32(math.pi)
    )
    checked = 0
    for _ in range(3):
        n_faces, n_vertices = (int(x) for x in buffers.state.numpy()[:2])
        faces_np = buffers.faces.numpy()[: 3 * n_faces].copy()
        if not buffers.run_pass():
            break
        remap_np = buffers._collapse_remap.numpy()[:n_vertices]
        removed_np = np.flatnonzero(remap_np != np.arange(n_vertices))
        pairs = [(int(remap_np[r]), int(r)) for r in removed_np]
        assert len(pairs) > 1
        assert buffers._round_state.numpy()[0] > 1
        rings = _closed_rings(faces_np, n_vertices)
        endpoints = [s for s, _r in pairs] + [r for _s, r in pairs]
        assert len(set(endpoints)) == len(endpoints)  # no vertex in two collapses
        owner = {v: i for i, (s, r) in enumerate(pairs) for v in (s, r)}
        for i, (s, r) in enumerate(pairs):
            for v in rings[s] | rings[r]:
                assert owner.get(v, i) == i, f"collapses {pairs[i]} and {pairs[owner[v]]} conflict"
        checked += 1
    assert checked >= 2


def test_quadric_decimate_commits_a_useful_fraction_on_a_flat_grid(device: str) -> None:
    """
    Not a library comparison: one pass removes a useful share of a regular flat grid's faces.

    The structured-mesh guard of the quadric pass, beside the collapse stage's own
    (``test_collapse_pass_commits_a_useful_fraction_on_a_structured_patch``). A flat grid is
    the input where every candidate costs the same and the edge numbering is spatially monotone,
    so a lock key ordered by the cost *rank* or by the index has a single minimum per region and
    a pass commits a handful of collapses; the hashed, cost-bucketed key commits several percent of
    the faces at once (7.2 % here, against 3.8 % under the disjoint-ring rule the independent set
    used to require).

    **Bug class excluded:** a spatially coherent lock key, and an independent-set rule stricter
    than the conflict it has to exclude.
    """
    n = 65
    samples = np.linspace(-1.0, 1.0, n)
    x_np, y_np = np.meshgrid(samples, samples, indexing="ij")
    vertices_np = np.stack([x_np, y_np, np.zeros_like(x_np)], axis=-1).reshape(-1, 3)
    _graded_np, faces_np = _graded_height_field(n)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    n_faces = faces_np.size // 3
    buffers = od.remesh._DecimationBuffers(vertices_wp, faces_wp, 10, wp.float32(math.pi))
    assert buffers.run_pass()
    removed = 1.0 - int(buffers.state.numpy()[0]) / n_faces
    assert removed > 0.05


def test_quadric_decimate_target_at_or_above_the_input_is_a_copy(device: str) -> None:
    _sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=2)
    n_faces = faces_wp.size // 3
    for kwargs in (
        {"target_faces": n_faces},
        {"target_faces": n_faces + 100},
        {"target_ratio": 1.0},
    ):
        # Each dict holds exactly one target, of the type its keyword takes.
        out_vertices_wp, out_faces_wp = od.remesh.quadric_decimate(vertices_wp, faces_wp, **kwargs)  # pyright: ignore[reportCallIssue, reportArgumentType]
        assert np.array_equal(out_faces_wp.numpy(), faces_wp.numpy())
        assert np.array_equal(out_vertices_wp.numpy(), vertices_wp.numpy())


def test_quadric_decimate_invalid(device: str) -> None:
    _sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=1)
    with pytest.raises(ValueError, match="exactly one of target_faces and target_ratio"):
        od.remesh.quadric_decimate(vertices_wp, faces_wp)
    with pytest.raises(ValueError, match="exactly one of target_faces and target_ratio"):
        od.remesh.quadric_decimate(vertices_wp, faces_wp, target_faces=10, target_ratio=0.5)
    with pytest.raises(ValueError, match="target_faces must be non-negative"):
        od.remesh.quadric_decimate(vertices_wp, faces_wp, target_faces=-1)
    with pytest.raises(ValueError, match=r"target_ratio must be in \(0, 1\]"):
        od.remesh.quadric_decimate(vertices_wp, faces_wp, target_ratio=0.0)
    with pytest.raises(ValueError, match=r"min_face_quality must be in \[0, 1\]"):
        od.remesh.quadric_decimate(vertices_wp, faces_wp, target_ratio=0.5, min_face_quality=-0.1)


def test_quadric_decimate_captures_its_pass(
    device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    The decimation pass is replayed as a CUDA graph rather than reissued.

    The 2.6-4.5x that ``_DecimationBuffers`` is for rests entirely on this, and there is no other
    signal when it stops happening: a host readback added anywhere in the pass body makes the
    capture raise CUDA error 906, and a well-meant ``try``/``except`` or a widened fallback
    condition around that would leave a correct function that is four times slower. This test is
    the alarm. It is CUDA-only because the fallback path is the right answer everywhere else.
    """
    if not wp.get_device(device).is_cuda or not wp.is_conditional_graph_supported():
        pytest.skip("conditional CUDA graphs unavailable")
    mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices

    buffers = od.remesh._DecimationBuffers(
        vertices_wp, faces_wp, len(mesh_tm.faces) // 4, wp.float32(np.radians(30.0))
    )
    assert buffers.run_pass()  # issued: this is the pass that measures the true edge count
    assert buffers._graph is None
    assert buffers.run_pass()  # captured, and replayed by every pass after
    assert buffers._graph is not None


@pytest.mark.parametrize("target_ratio", [0.6, 0.2])
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded", "fan"])
def test_quadric_decimate_issued_passes_match_recorded_ones(
    mesh_name: str,
    target_ratio: float,
    request: pytest.FixtureRequest,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Not a library comparison: a CUDA device's issued and recorded passes give one mesh, bit for bit.

    A large mesh's passes are issued, group their edges by buckets and rank the candidates by cost
    only where a round overshoots the face budget; a small mesh's are recorded, sort and always
    rank. The size gate is lifted for the one run and shut for the other. The ``fan``'s hub is past
    a bucket's limit, so its first pass falls back on the sort.
    """
    if mesh_name == "fan":
        vertices, faces = _fan(device)
    else:
        _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
        vertices, faces = mesh_wp.points, mesh_wp.indices
    grouped: list[bool] = []
    ranked: list[bool] = []
    buffers = od.remesh._DecimationBuffers
    by_buckets, run_rounds = buffers._emit_bucketed_edges, buffers._run_collapse_rounds

    def noted_grouping(self: od.remesh._DecimationBuffers) -> bool:
        grouped.append(by_buckets(self))
        return grouped[-1]

    def noted_rounds(
        self: od.remesh._DecimationBuffers,
        csr_offsets: wp.array[wp.int32],
        rank: wp.array[wp.int32] | None,
    ) -> None:
        ranked.append(rank is not None)
        run_rounds(self, csr_offsets, rank)

    monkeypatch.setattr(buffers, "_emit_bucketed_edges", noted_grouping)
    monkeypatch.setattr(buffers, "_run_collapse_rounds", noted_rounds)
    results = []
    for gate in (0, 1 << 40):
        monkeypatch.setattr("ordito.remesh._DECIMATION_RECORD_BELOW_FACES", gate)
        results.append(od.remesh.quadric_decimate(vertices, faces, target_ratio=target_ratio))
        if wp.get_device(device).is_cuda:
            assert (True in grouped) == (gate == 0)
            assert (False in grouped) == (gate == 0 and mesh_name == "fan")
            assert True in ranked or (gate == 0 and target_ratio == 0.6)
            assert (False in ranked) == (gate == 0)
        grouped.clear()
        ranked.clear()
    (vertices_a, faces_a), (vertices_b, faces_b) = results
    assert faces_a.size < faces.size
    np.testing.assert_array_equal(faces_a.numpy(), faces_b.numpy())
    np.testing.assert_array_equal(vertices_a.numpy(), vertices_b.numpy())


def test_quadric_decimate_padding_never_reaches_the_output(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: the fixed-width pass keeps its padding out of the output.

    ``_DecimationBuffers`` runs every pass at a width the mesh has long since shrunk below, and
    carries the slack as a dummy vertex and a dummy edge slot. Those sentinels are one index past
    the live data on purpose, so a leak shows up as an out-of-range face index or an unreferenced
    vertex rather than as a wrong number -- which is exactly what this asserts, after each pass
    rather than only on the result.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    # The public default feature angle: at 30 degrees ``sphere_irregular``'s creases freeze the
    # coarsening at 708 of its 996 faces, short of the target.
    buffers = od.remesh._DecimationBuffers(
        vertices_wp, faces_wp, len(mesh_tm.faces) // 8, wp.float32(np.radians(180.0))
    )
    passes = 0
    while buffers.run_pass() and passes < 50:
        passes += 1
        # ``[faces, vertices, edges, commits, removed faces]``.
        n_faces, n_vertices, n_edges = (int(x) for x in buffers.state.numpy()[:3])
        live_faces = buffers.faces.numpy()[: 3 * n_faces].reshape(-1, 3)
        assert n_edges <= buffers.n_edges, "the edge capacity bound was violated"
        assert live_faces.max() < n_vertices, "a face still points at the dummy vertex"
        assert len(np.unique(live_faces)) == n_vertices, "unreferenced vertices left behind"
        assert (buffers.faces.numpy()[3 * n_faces :] == buffers.n_vertices).all(), (
            "the padded face slots are not the dummy triangle"
        )
    assert passes > 1, "the fixture must decimate over several passes for this to test anything"
    out_vertices_wp, out_faces_wp, _face_source_wp = buffers.result()
    assert out_faces_wp.size // 3 <= len(mesh_tm.faces) // 8
    assert out_faces_wp.numpy().max() < out_vertices_wp.size


@wp.kernel  # pyright: ignore[reportUntypedFunctionDecorator]  # wp.kernel has no return annotation
def _probe_winner_faces_before(
    rank: wp.array[wp.int32],
    winners: wp.array[wp.int32],
    words: wp.array[wp.uint32],
    prefix: wp.array[wp.int32],
    chunk_offsets: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
) -> None:
    i = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]  # Warp's stub types tid() loosely
    out_faces[i] = kernel_remesh.winner_faces_before(  # pyright: ignore[reportIndexIssue]
        rank[winners[i]],  # pyright: ignore[reportArgumentType]
        words,
        prefix,
        chunk_offsets,
    )


def test_winner_faces_before_counts_the_cheaper_winners_faces(device: str) -> None:
    """
    Not a library comparison: the oracle is a host prefix sum in the pass's cost order.

    A collapse round commits its winners cheapest first until the pass's face budget is spent, and
    reads how many faces the cheaper winners remove off a word scan of two bitmasks
    (``kernels/remesh.winner_faces_before``): every winner at its cost rank, and the single-face
    (boundary) winners at theirs. This drives the function directly against NumPy, with ranks a
    random permutation and ``m`` spanning several ``SCAN_CHUNK`` s of words, so the chunk offsets
    carry.

    **Bug class excluded:** the second bitmask read from the start of the buffer rather than from
    its own half, a word or bit off by one, and a chunk offset dropped at a chunk boundary.
    """
    rng = np.random.default_rng(7)
    m = 70_000
    rank_np = rng.permutation(m).astype(np.int32)
    winner_np = rng.random(m) < 0.3
    single_np = winner_np & (rng.random(m) < 0.2)
    assert winner_np.sum() > 1000
    assert single_np.sum() > 100

    half = -(-m // 32)
    bits_np = np.zeros(64 * half, dtype=bool)
    bits_np[rank_np[winner_np]] = True
    bits_np[32 * half + rank_np[single_np]] = True
    words_np = np.packbits(bits_np.reshape(-1, 32)[:, ::-1], axis=1).view(">u4").ravel()
    words_wp = wp.array(words_np.astype(np.uint32), dtype=wp.uint32, device=device)
    scan = od.remesh._exclusive_scan(
        2 * half,
        wp.get_device(device),
        wp.zeros(1, dtype=wp.int32, device=device),
        warp_empty(od.remesh._exclusive_scan_size(2 * half), wp.int32, device),
    )
    od.remesh._launch_exclusive_scan(scan, words_wp, words=True)

    winners_np = np.flatnonzero(winner_np).astype(np.int32)
    faces_wp = warp_empty(len(winners_np), wp.int32, device)
    wp.launch(
        _probe_winner_faces_before,
        dim=len(winners_np),
        inputs=[
            wp.array(rank_np, device=device),
            wp.array(winners_np, device=device),
            words_wp,
            scan.prefix,
            scan.chunk_offsets,
            faces_wp,
        ],
        device=device,
    )
    removed_np = np.zeros(m, dtype=np.int64)
    removed_np[rank_np[winner_np]] = np.where(single_np[winner_np], 1, 2)
    expected_np = np.concatenate([[0], np.cumsum(removed_np)[:-1]])[rank_np[winners_np]]
    assert np.array_equal(faces_wp.numpy(), expected_np)


@pytest.mark.parametrize("target_ratio", [0.5, 0.1])
def test_quadric_decimate_provenance_maps_are_consistent(
    device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh], target_ratio: float
) -> None:
    """
    Not a library comparison: no reference returns a decimation's provenance, so this is invariants.

    The claim is that the two maps *describe the mesh that was returned*, which is a much stronger
    statement than either map being well-formed, and it is checked the only way that is exact:
    mapping each output face's **source** face through ``vertex_index`` must reproduce that output
    face's own three indices. A collapse renumbers a surviving face's corners and never rebuilds it,
    so the two triples agree as sets -- measured 3 of 3 shared vertices on every output face at both
    ratios. A map that drifted by one pass would still be surjective and still be in range; it would
    fail this.

    Three more, each excluding a different failure: ``vertex_index`` is **onto** the output vertices
    (nothing survives unreferenced by it), ``face_index`` is **injective** (a collapse deletes faces
    and creates none, so no two output faces can share a source), and the positions and faces are
    identical to the plain two-value call, i.e. asking for the maps does not change the answer.

    The lower ratio matters: it takes several passes, so it exercises the composition across the
    captured graph replay rather than just the first issued pass.
    """
    mesh_tm, _ = sphere_irregular
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(mesh_tm.vertices), np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1), device
    )
    n_input_vertices = vertices_wp.size
    faces_np = np.asarray(mesh_tm.faces)

    out_vertices_wp, out_faces_wp, provenance = od.remesh.quadric_decimate(
        vertices_wp, faces_wp, target_ratio=target_ratio, return_provenance=True
    )
    n_out_vertices = out_vertices_wp.size
    n_out_faces = out_faces_wp.size // 3
    assert n_out_faces < faces_np.shape[0]  # something was actually decimated

    vertex_index_np = _cluster_of_each_input(provenance)
    face_index_np = provenance.face_index.numpy()
    assert vertex_index_np.shape == (n_input_vertices,)
    assert face_index_np.shape == (n_out_faces,)
    assert vertex_index_np.max() < n_out_vertices
    assert set(vertex_index_np[vertex_index_np >= 0].tolist()) == set(range(n_out_vertices))
    assert len(set(np.asarray(face_index_np).tolist())) == n_out_faces
    assert face_index_np.min() >= 0
    assert face_index_np.max() < faces_np.shape[0]

    # The load-bearing check: the source face, renumbered through the vertex map, is the output.
    out_faces_np = out_faces_wp.numpy().reshape(-1, 3)
    mapped_np = vertex_index_np[faces_np[face_index_np]]
    assert np.array_equal(np.sort(mapped_np, axis=1), np.sort(out_faces_np, axis=1))

    plain_vertices_wp, plain_faces_wp = od.remesh.quadric_decimate(
        vertices_wp, faces_wp, target_ratio=target_ratio
    )
    assert np.array_equal(plain_faces_wp.numpy(), out_faces_wp.numpy())
    assert np.allclose(plain_vertices_wp.numpy(), out_vertices_wp.numpy(), rtol=1e-6, atol=1e-6)


def test_quadric_decimate_provenance_on_degenerate_inputs(
    device: str, unit_box: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Not a library comparison: the ``-1`` entry, and that the no-op path reports it too.

    An input vertex no face references cannot land anywhere, so it reports ``-1`` rather than a
    plausible index -- the one case where ``vertex_index`` is not total, which is why the docstring
    says so.

    **The no-op path is held to the same contract, and this assert is what pins that.** A target at
    or above the input count collapses nothing, but it still compacts and still reports ``-1``, so
    the shape of the answer does not depend on which side of the input's face count the target
    landed on. An earlier version of this test asserted the opposite -- identity maps and the
    vertex buffer verbatim -- on the reasoning that "a decimation that did nothing should give the
    attribute back". That reasoning does not survive the discontinuity it creates: ``bunny`` carries
    1 113 unreferenced vertices, so a caller sweeping ``target_ratio`` over it would watch them
    appear at ``1.0`` and vanish at ``0.99``.
    """
    vertices_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [9.0, 9.0, 9.0]], dtype=np.float32
    )
    faces_np = np.array([0, 1, 2], dtype=np.int32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)

    kept_vertices_wp, kept_faces_wp, provenance = od.remesh.quadric_decimate(
        vertices_wp, faces_wp, target_faces=8, return_provenance=True
    )
    assert np.array_equal(kept_vertices_wp.numpy(), vertices_np[:3])
    assert np.array_equal(kept_faces_wp.numpy(), faces_np)
    assert np.array_equal(_cluster_of_each_input(provenance), np.array([0, 1, 2, -1]))
    assert np.array_equal(provenance.vertex_index.numpy(), np.arange(3))
    assert np.array_equal(provenance.face_index.numpy(), np.arange(1))

    # A mesh with nothing unreferenced is untouched by that compaction, which is what keeps the
    # no-op path a pass-through for every ordinary input.
    clean_vertices_wp, clean_faces_wp = od.remesh.quadric_decimate(
        points_to_warp(vertices_np[:3], device), faces_wp, target_faces=8
    )
    assert np.array_equal(clean_vertices_wp.numpy(), vertices_np[:3])
    assert np.array_equal(clean_faces_wp.numpy(), faces_np)

    # A mesh with an unreferenced vertex, decimated for real: vertex 3 has nowhere to go.
    grid_tm, _grid_wp = unit_box
    grid_vertices_np = np.vstack([np.asarray(grid_tm.vertices), [[9.0, 9.0, 9.0]]])
    grid_vertices_wp, grid_faces_wp = numpy_to_warp(
        grid_vertices_np, np.asarray(grid_tm.faces, dtype=np.int32).reshape(-1), device
    )
    _vertices_wp, _faces_wp, grid_provenance = od.remesh.quadric_decimate(
        grid_vertices_wp, grid_faces_wp, target_faces=8, return_provenance=True
    )
    assert int(_cluster_of_each_input(grid_provenance)[-1]) == -1  # the unreferenced vertex


def _cluster_of_each_input(provenance: od.interpolation.Provenance) -> np.ndarray:
    """Return the output vertex each input vertex of a cluster provenance merged into, or -1."""
    assert provenance.vertex_operator is not None
    operator_np = bsr_to_csr(provenance.vertex_operator).tocoo()
    cluster_np = np.full(provenance.n_vertices, -1, dtype=np.int64)
    cluster_np[operator_np.col] = operator_np.row
    return cluster_np


@pytest.mark.parametrize("contraction", ["average", "closest"])
@pytest.mark.parametrize("method", ["open3d", "meshlab", "meshlib"])
def test_decimation_provenance_carries_fields(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], method: str, contraction: str
) -> None:
    """
    Not a library comparison: the decimations' provenance against the meshes they returned.

    A cluster decimation's cell means carried through its operator are its output vertices: over
    each vertex once for ``method="open3d"``, over its face corners for ``"meshlab"`` and
    ``"meshlib"`` (**mutation probe:** their rows at equal weights, as ``from_clusters`` builds
    them, fail the position check of both arms); ``"closest"`` copies one input vertex. Each output
    face's source face, renumbered through the clusters, is the output face, under either
    deterministic setting. The quadric
    collapse's representative is a member of the cluster its operator averages.
    """
    _, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    kwargs: dict[str, Any] = {"method": method, "contraction": contraction, "voxel_size": 0.2}
    new_v, new_f, provenance = od.remesh.cluster_decimate(
        vertices_wp, faces_wp, return_provenance=True, **kwargs
    )
    assert_provenance_describes(
        provenance, vertices_wp, faces_wp, new_v, new_f, faces_inside_sources=False
    )
    with od.config.deterministic(False):
        # Arrival order numbers the output, and the provenance with it.
        arrival = od.remesh.cluster_decimate(
            vertices_wp, faces_wp, return_provenance=True, **kwargs
        )
    assert_provenance_describes(
        arrival[2], vertices_wp, faces_wp, arrival[0], arrival[1], faces_inside_sources=False
    )
    if contraction == "average":
        cluster_np = _cluster_of_each_input(provenance)
        mapped_np = cluster_np[faces_wp.numpy().reshape(-1, 3)[provenance.face_index.numpy()]]
        # Each output face is its source face renumbered, in the source's winding.
        assert np.array_equal(mapped_np, new_f.numpy().reshape(-1, 3))
        rep_np = provenance.vertex_index.numpy()
        assert np.array_equal(cluster_np[rep_np], np.arange(new_v.size))

    quadric_v, quadric_f, quadric = od.remesh.quadric_decimate(
        vertices_wp, faces_wp, target_ratio=0.3, return_provenance=True
    )
    assert_provenance_describes(
        quadric,
        vertices_wp,
        faces_wp,
        quadric_v,
        quadric_f,
        positions_reproduce=False,
        faces_inside_sources=False,
    )
    cluster_np = _cluster_of_each_input(quadric)
    assert np.array_equal(cluster_np[quadric.vertex_index.numpy()], np.arange(quadric_v.size))


# ---------------------------------------------------------------------------
# Parallel Delaunay flips (flip_to_delaunay), and the flip topology beneath them
# ---------------------------------------------------------------------------


def _delone_violations(vertices_np: np.ndarray, faces_np: np.ndarray, region_np: np.ndarray):
    """Count interior region edges that fail the (angle-gate-free) circumcircle Delone test."""
    faces = faces_np
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, t in enumerate(faces):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edge_faces.setdefault((int(min(a, b)), int(max(a, b))), []).append(fi)

    def circ_diam_sq(a: np.ndarray, b: np.ndarray, c: np.ndarray):
        ab = np.dot(b - a, b - a)
        ca = np.dot(a - c, a - c)
        bc = np.dot(c - b, c - b)
        if ab <= 0 or ca <= 0 or bc <= 0:
            return np.inf
        f = np.dot(np.cross(b - a, c - a), np.cross(b - a, c - a))
        return np.inf if f <= 0 else ab * ca * bc / f

    violations = 0
    for (u, v), fs in edge_faces.items():
        if len(fs) != 2 or not (region_np[fs[0]] and region_np[fs[1]]):
            continue
        apex = []
        for fi in fs:
            apex.extend([int(x) for x in faces[fi] if int(x) not in (u, v)])
        if len(apex) != 2:
            continue
        a, c = vertices_np[u], vertices_np[v]
        b, d = vertices_np[apex[1]], vertices_np[apex[0]]
        m_ac = max(circ_diam_sq(a, c, d), circ_diam_sq(c, a, b))
        m_bd = max(circ_diam_sq(b, d, a), circ_diam_sq(d, b, c))
        if m_bd < m_ac * (1.0 - 1e-6):
            violations += 1
    return violations


def test_flip_to_delaunay_reduces_violations(saddle_graded: tuple[tm.Trimesh, wp.Mesh]):
    v, f, region = _filled_rim(saddle_graded)
    max_edge = 0.3 * _region_max_edge(v.numpy(), f.numpy().reshape(-1, 3), region.numpy())
    nv, nf, nr = od.remesh.subdivide_region_to_size(v, f, region, max_edge=max_edge, delaunay=False)

    before = _delone_violations(nv.numpy(), nf.numpy().reshape(-1, 3), nr.numpy())
    flipped = od.remesh.flip_to_delaunay(nv, nf, region=nr)
    after = _delone_violations(nv.numpy(), flipped.numpy().reshape(-1, 3), nr.numpy())

    assert after <= before
    # Face count unchanged; mesh stays closed.
    assert flipped.size == nf.size
    edges = undirected_edges(flipped.numpy().reshape(-1, 3))
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.array_equal(np.unique(counts), np.array([2]))
    # Faces outside the region are never rewritten.
    region_np = nr.numpy()
    assert np.array_equal(
        nf.numpy().reshape(-1, 3)[~region_np], flipped.numpy().reshape(-1, 3)[~region_np]
    )


@pytest.mark.parity("flip_to_delaunay", "meshlib")
def test_flip_to_delaunay_matches_meshlib(device: str) -> None:
    """
    Class B: the same planar fixpoint, reached by a parallel pass instead of a serial queue.

    ``makeDeloneEdgeFlips`` keeps the diagonal whose larger circumcircle is the smaller, where
    ``flip_to_delaunay`` flips on the angle sum opposite the diagonal. The two tests agree on every
    planar quad, so on planar input the comparison is exact: a kite whose long diagonal is the
    non-Delaunay one, where both flip that one edge and return the identical pair of triangles.

    On a planar mesh with hundreds of violations the *outputs* differ, and that is a property of
    the algorithms rather than of the criterion -- ordito commits a conflict-free independent set
    per round where MeshLib works a queue, so which of two competing flips wins differs. What is
    asserted there is the fixpoint: after ordito's pass MeshLib finds **0** further flips to make,
    checked with the reference's own criterion.

    On a curved surface the criteria part (measured 2026-11-21: on an ``icosphere(3)`` jittered by
    0.08, MeshLib makes 394 further flips on ordito's output, whose every flippable edge satisfies
    igl's angle test, see ``test_flip_to_delaunay_satisfies_igl_is_delaunay``; and on an
    ``icosphere(4)`` jittered 20 % radially MeshLib's pass cycles without end), so the curved case
    is not compared.
    """
    # A kite: the diagonal 0-2 (length 2.0) is longer than 1-3 (1.8), so it is the one to flip.
    kite_vertices_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.9, 0.0], [2.0, 0.0, 0.0], [1.0, -0.9, 0.0]]
    )
    kite_faces_np = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    vertices_wp, faces_wp = numpy_to_warp(kite_vertices_np, kite_faces_np, device)
    flipped_wp = od.remesh.flip_to_delaunay(vertices_wp, wp.clone(faces_wp), max_iter=100)

    mesh_ml = numpy_to_meshlib(kite_vertices_np, kite_faces_np)
    assert mm.makeDeloneEdgeFlips(mesh_ml, mm.DeloneSettings(), 100) == 1  # it flipped the diagonal
    flipped_ml = meshlib_to_trimesh(mesh_ml).faces

    assert np.array_equal(
        lexsort_rows(np.sort(flipped_wp.numpy().reshape(-1, 3), axis=1)),
        lexsort_rows(np.sort(np.asarray(flipped_ml, dtype=np.int32), axis=1)),
    )

    # The fixpoint, on a planar input with hundreds of violations.
    planar_np, grid_faces_np = _jittered_planar_grid(24, seed=3)
    vertices_wp, faces_wp = numpy_to_warp(planar_np, grid_faces_np, device)
    planar_np = vertices_wp.numpy().astype(np.float64)
    delaunay_np = (
        od.remesh.flip_to_delaunay(vertices_wp, wp.clone(faces_wp), max_iter=100)
        .numpy()
        .reshape(-1, 3)
    )

    violations_before = mm.makeDeloneEdgeFlips(
        numpy_to_meshlib(planar_np, grid_faces_np), mm.DeloneSettings(), 10_000
    )
    violations_after = mm.makeDeloneEdgeFlips(
        numpy_to_meshlib(planar_np, delaunay_np), mm.DeloneSettings(), 10_000
    )
    assert violations_before > 100  # non-vacuity: the input really is far from Delaunay
    assert violations_after == 0


@pytest.mark.parity(
    "flip_to_delaunay",
    "igl",
    benchmarked=False,
    reason="igl.is_delaunay is a post-condition check, not a flip pass: libigl binds no extrinsic "
    "edge-flip routine, so there is nothing of igl's to time beside flip_to_delaunay",
)
def test_flip_to_delaunay_satisfies_igl_is_delaunay(device: str) -> None:
    """
    Class A on the post-condition: after the flips ``igl.is_delaunay`` holds on every edge.

    ``igl.is_delaunay`` reads only ``x`` and ``y`` (an in-circle determinant), so the input is
    planar: a jittered 24 x 24 grid whose cells all take the same diagonal, which leaves **538**
    face corners whose opposite edge igl calls non-Delaunay. ordito's pass must leave none,
    judged by igl's own predicate and on the ``float32`` positions both sides read.
    """
    planar_np, faces_np = _jittered_planar_grid(24, seed=3)
    vertices_wp, faces_wp = numpy_to_warp(planar_np, faces_np, device)
    vertices_np = vertices_wp.numpy().astype(np.float64)

    before_igl = np.asarray(igl.is_delaunay(vertices_np, faces_np.astype(np.int64))).astype(bool)
    assert int((~before_igl).sum()) > 100  # non-vacuity: the input really is far from Delaunay

    flipped_np = (
        od.remesh.flip_to_delaunay(vertices_wp, faces_wp, max_iter=100).numpy().reshape(-1, 3)
    )
    after_igl = np.asarray(igl.is_delaunay(vertices_np, flipped_np.astype(np.int64))).astype(bool)
    assert after_igl.shape == (faces_np.shape[0], 3)
    assert after_igl.all()


@pytest.mark.parity(
    "flip_to_delaunay",
    "igl",
    benchmarked=False,
    reason="igl.is_intrinsic_delaunay is a post-condition check, not a flip pass: libigl binds no "
    "extrinsic edge-flip routine, so there is nothing of igl's to time beside flip_to_delaunay",
)
@pytest.mark.parametrize(("subdivisions", "jitter"), [(3, 0.2), (4, 0.1), (4, 0.2)])
def test_flip_to_delaunay_is_intrinsic_delaunay_on_a_curved_surface(
    subdivisions: int, jitter: float, device: str
) -> None:
    """
    Class A on a curved surface: ``igl.is_intrinsic_delaunay`` holds on every flippable edge.

    An icosphere jittered radially by ``jitter`` is non-Delaunay in igl's angle-sum test on
    hundreds of corners. After the pass, every edge igl still flags is one no flip can change:
    its other diagonal is already an edge of the mesh (a valence-3 vertex's spokes), so flipping
    would duplicate it. The milder inputs have none of those and end with no flagged corner;
    ``(4, 0.2)`` keeps 170 such edges (measured 2026-11-21, both devices). The angle-sum test is
    what makes this hold: under MeshLib's circumcircle comparison
    (``DELONE_CRITERION_CIRCUMCIRCLE``), 54 flippable edges of ``(4, 0.2)`` stay non-Delaunay, which
    is the mutation this pins.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=subdivisions)
    rng = np.random.default_rng(1)
    jittered_np = sphere_tm.vertices * (
        1.0 + rng.uniform(-jitter, jitter, size=(sphere_tm.vertices.shape[0], 1))
    )
    vertices_wp, faces_wp = numpy_to_warp(jittered_np, sphere_tm.faces, device)
    vertices_np = vertices_wp.numpy().astype(np.float64)
    faces_np = sphere_tm.faces.astype(np.int64)

    before_igl = np.asarray(
        igl.is_intrinsic_delaunay(igl.edge_lengths(vertices_np, faces_np), faces_np)
    ).astype(bool)
    assert int((~before_igl).sum()) > 100  # non-vacuity

    flipped_np = (
        od.remesh.flip_to_delaunay(vertices_wp, faces_wp, max_iter=100)
        .numpy()
        .reshape(-1, 3)
        .astype(np.int64)
    )
    after_igl = np.asarray(
        igl.is_intrinsic_delaunay(igl.edge_lengths(vertices_np, flipped_np), flipped_np)
    ).astype(bool)

    flipped_tm = tm.Trimesh(vertices_np, flipped_np, process=False)
    assert flipped_tm.is_watertight
    assert flipped_tm.is_winding_consistent
    edge_set = {tuple(edge) for edge in flipped_tm.edges_unique.tolist()}
    flagged = {
        tuple(sorted((int(flipped_np[f, (j + 1) % 3]), int(flipped_np[f, (j + 2) % 3]))))
        for f, j in zip(*np.nonzero(~after_igl), strict=True)
    }
    unflippable = {
        tuple(sorted(edge.tolist()))
        for edge, other in zip(
            flipped_tm.face_adjacency_edges, flipped_tm.face_adjacency_unshared, strict=True
        )
        if tuple(sorted(other.tolist())) in edge_set
    }
    assert flagged <= unflippable


def _jittered_planar_grid(side: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Return a ``side x side`` jittered planar grid whose cells all take the same diagonal.

    ``(side * side, 3)`` positions at ``z = 0`` and ``(2 (side - 1)^2, 3)`` faces: far from
    Delaunay, and planar, where every flip criterion agrees.
    """
    rng = np.random.default_rng(seed)
    xs_np, ys_np = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    planar_np = np.column_stack((xs_np.ravel(), ys_np.ravel())).astype(np.float64)
    planar_np += rng.uniform(-0.35, 0.35, size=planar_np.shape)
    index_np = np.arange(side * side).reshape(side, side)
    a, b = index_np[:-1, :-1].ravel(), index_np[1:, :-1].ravel()
    c, d = index_np[1:, 1:].ravel(), index_np[:-1, 1:].ravel()
    faces_np = np.concatenate([np.column_stack((a, b, c)), np.column_stack((a, c, d))])
    return np.column_stack((planar_np, np.zeros(side * side))), faces_np.astype(np.int32)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_flip_topology_matches_the_composed_adjacency(
    mesh_name: str, request: pytest.FixtureRequest
) -> None:
    """
    ``_FlipTopology`` reproduces the wrapper chain it replaces, exactly.

    The flip loop stopped composing [`face_adjacency`][ordito.adjacency.face_adjacency],
    [`face_adjacency_unshared`][ordito.adjacency.face_adjacency_unshared] and a second
    [`sort_and_argsort`][ordito.array.sort_and_argsort] of the edge keys, and builds all three on
    fixed buffers instead — a measured 1.5-2.6x. That is only sound while the two agree row for
    row, including a fresh build's row *order* (ascending key, which is the order the
    independent-set claims rank candidates in). This is an internal-consistency check, not a
    reference comparison, so it carries no parity marker.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces = mesh_wp.indices
    n_vertices = len(mesh_tm.vertices)

    topology = od.remesh._FlipTopology(faces, n_vertices)
    rows = topology.rebuild()

    edges_sorted = od.edges.faces_to_edges(faces, sorted=True)
    adjacency_ref, adjacency_edges_ref = od.adjacency.face_adjacency(
        faces, return_edges=True, n_vertices=n_vertices
    )
    unshared_ref = od.adjacency.face_adjacency_unshared(faces, adjacency_ref, adjacency_edges_ref)
    keys_ref, _order = od.array.sort_and_argsort(
        od.grouping.hash_indices_rows(edges_sorted, max_index=n_vertices, validate=False)
    )

    assert rows == int(adjacency_ref.shape[0]) > 0
    assert np.array_equal(topology.adjacency.numpy(), adjacency_ref.numpy())
    assert np.array_equal(topology.adjacency_edges.numpy(), adjacency_edges_ref.numpy())
    assert np.array_equal(topology.unshared.numpy(), unshared_ref.numpy())
    assert np.array_equal(topology.sorted_keys.numpy(), keys_ref.numpy())


@pytest.mark.parametrize("flip_budget", [None, 7])
def test_flip_topology_incremental_state_matches_a_fresh_build(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], flip_budget: int | None
) -> None:
    """
    Ordito against ordito: the flip loop's maintained topology against a rebuild of its output.

    After the first flipping round the loop stops regrouping and keeps its rows, halfedge maps and
    changed edges current through each commit. Whatever state it ends in must describe the
    faces it ends with exactly as a fresh build of them does: the same rows (as a set -- the
    maintained ones keep their slots rather than ascending key order), each row's halfedges on its
    own two faces, every halfedge mapped to the row of its edge, and the last sort amended by the
    changed edges holding exactly the current edges. ``flip_budget=7`` forces the rebuild mid-loop.
    """
    mesh_tm, mesh_wp = sphere_irregular
    device = mesh_wp.device
    rng = np.random.default_rng(11)
    # Large enough that flips continue for several rounds past the plain first one (821 flips in
    # all here), which is where the incremental state is exercised at all.
    jitter = rng.normal(scale=0.3 * mesh_tm.edges_unique_length.mean(), size=mesh_tm.vertices.shape)
    vertices, faces = numpy_to_warp(mesh_tm.vertices + jitter, mesh_tm.faces, device)
    n_vertices = len(mesh_tm.vertices)
    region = wp.ones(faces.size // 3, dtype=wp.int32, device=device)

    topology = od.remesh._FlipTopology(faces, n_vertices)
    if flip_budget is not None:
        topology._flip_budget = flip_budget
    flips = od.remesh._flip_region_faces(vertices, faces, region, None, None, 50, topology)
    assert flips > 200
    assert topology.active_changed_mask >= 0
    halfedge_row = topology.halfedge_row
    row_halfedges = topology.row_halfedges
    assert halfedge_row is not None
    assert row_halfedges is not None

    fresh = od.remesh._FlipTopology(faces, n_vertices)
    fresh.rebuild()

    def rows(t: od.remesh._FlipTopology) -> np.ndarray:
        return np.hstack([t.adjacency.numpy(), t.adjacency_edges.numpy(), t.unshared.numpy()])

    assert np.array_equal(lexsort_rows(rows(topology)), lexsort_rows(rows(fresh)))

    faces_np = faces.numpy().reshape(-1, 3)
    row_halfedges_np = row_halfedges.numpy()
    assert np.array_equal(np.sort(row_halfedges_np // 3, axis=1), topology.adjacency.numpy()), (
        "a row's halfedges are not on its two faces"
    )
    tails = faces_np.reshape(-1)[row_halfedges_np]
    heads = faces_np[row_halfedges_np // 3, (row_halfedges_np % 3 + 1) % 3]
    assert np.array_equal(
        np.sort(np.stack([tails[:, 0], heads[:, 0]], 1), axis=1), topology.adjacency_edges.numpy()
    )

    # Map each maintained row to the fresh row of the same edge, then compare the halfedge maps.
    def key(edges_np: np.ndarray) -> np.ndarray:
        return edges_np[:, 0].astype(np.int64) + edges_np[:, 1].astype(np.int64) * n_vertices

    fresh_row_of_key = dict(
        zip(key(fresh.adjacency_edges.numpy()).tolist(), range(fresh.rows), strict=True)
    )
    to_fresh = np.array([fresh_row_of_key[k] for k in key(topology.adjacency_edges.numpy())])
    maintained = halfedge_row.numpy()
    mapped = np.where(maintained >= 0, to_fresh[np.maximum(maintained, 0)], -1)
    fresh_halfedge_row = fresh.halfedge_row
    assert fresh_halfedge_row is not None
    assert np.array_equal(mapped, fresh_halfedge_row.numpy())

    # The last sort's keys as the changed edges amend them: a slot is the key plus one, its top bit
    # set for an edge that is gone.
    slots = topology.changed_edges.numpy()
    slots = slots[slots != 0]
    absent = np.uint64(1 << 63)
    gone = (slots & absent) != 0
    assert 0 < gone.sum() < gone.size
    changed = (slots & ~absent) - np.uint64(1)
    assert np.unique(changed).size == changed.size
    kept = np.setdiff1d(topology.sorted_keys.numpy(), changed[gone])
    assert np.array_equal(np.union1d(kept, changed[~gone]), np.unique(fresh.sorted_keys.numpy()))


@wp.kernel  # pyright: ignore[reportUntypedFunctionDecorator]  # wp.kernel has no return annotation
def _probe_delone_verdicts(
    points: wp.array[wp.vec3], out_verdicts: wp.array[wp.int32], out_convex: wp.array2d[wp.int32]
) -> None:
    # Quad ``i`` is points ``4 i .. 4 i + 3``; its filtered circumcircle verdict goes to ``4 i``,
    # its ``float64`` one (as ``delone_flip_candidates`` forms it) to ``4 i + 1``, the angle
    # test's two to ``4 i + 2`` and ``4 i + 3``, and the convexity test's to ``out_convex``.
    # Warp's stubs type kernel scalars and array elements loosely, hence the per-line ignores.
    i = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]
    a = wp.int32(4 * i)  # pyright: ignore[reportArgumentType]
    b = wp.int32(a + 1)
    c = wp.int32(a + 2)
    d = wp.int32(a + 3)
    filtered = kernel_remesh._delone_verdict_filtered_f32(
        points[a],  # pyright: ignore[reportArgumentType]
        points[b],  # pyright: ignore[reportArgumentType]
        points[c],  # pyright: ignore[reportArgumentType]
        points[d],  # pyright: ignore[reportArgumentType]
    )
    filtered_angle = kernel_remesh._delone_angle_verdict_f32(
        points[a],  # pyright: ignore[reportArgumentType]
        points[b],  # pyright: ignore[reportArgumentType]
        points[c],  # pyright: ignore[reportArgumentType]
        points[d],  # pyright: ignore[reportArgumentType]
    )
    ap, bp, cp, dp = kernel_remesh.flip_quad_positions_d(points, a, b, c, d)
    n_abc = kernel_predicates.triangle_normal(ap, bp, cp)
    n_acd = kernel_predicates.triangle_normal(ap, cp, dp)
    n_abd = kernel_predicates.triangle_normal(ap, bp, dp)
    n_dbc = kernel_predicates.triangle_normal(dp, bp, cp)
    exact = kernel_remesh._delone_quadrangle_verdict_d(
        ap,
        bp,
        cp,
        dp,
        n_abc,  # pyright: ignore[reportArgumentType]
        n_acd,  # pyright: ignore[reportArgumentType]
        n_abd,  # pyright: ignore[reportArgumentType]
        n_dbc,  # pyright: ignore[reportArgumentType]
    )
    exact_angle = kernel_remesh._delone_angle_verdict_d(
        ap,
        bp,
        cp,
        dp,
        n_abc,  # pyright: ignore[reportArgumentType]
        n_acd,  # pyright: ignore[reportArgumentType]
        n_abd,  # pyright: ignore[reportArgumentType]
        n_dbc,  # pyright: ignore[reportArgumentType]
    )
    out_verdicts[4 * i] = filtered  # pyright: ignore[reportIndexIssue]
    out_verdicts[4 * i + 1] = exact  # pyright: ignore[reportIndexIssue, reportOperatorIssue]
    out_verdicts[4 * i + 2] = filtered_angle  # pyright: ignore[reportIndexIssue, reportOperatorIssue]
    out_verdicts[4 * i + 3] = exact_angle  # pyright: ignore[reportIndexIssue, reportOperatorIssue]
    out_convex[i, 0] = kernel_remesh._quad_convexity_f32(  # pyright: ignore[reportIndexIssue]
        points[a],  # pyright: ignore[reportArgumentType]
        points[b],  # pyright: ignore[reportArgumentType]
        points[c],  # pyright: ignore[reportArgumentType]
        points[d],  # pyright: ignore[reportArgumentType]
    )
    convex = kernel_predicates.is_unfold_quadrangle_convex(ap, bp, cp, dp)
    out_convex[i, 1] = wp.where(convex, 1, -1)  # pyright: ignore[reportIndexIssue]


@wp.kernel  # pyright: ignore[reportUntypedFunctionDecorator]  # wp.kernel has no return annotation
def _probe_aspect_verdicts(points: wp.array[wp.vec3], out_worsens: wp.array2d[wp.int32]) -> None:
    # Quad ``i`` is points ``4 i .. 4 i + 3``: whether its flip makes a worse triangle than the two
    # it has, filtered, then in ``float64`` as ``valence_flip_candidates`` forms it.
    i = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]
    a = wp.int32(4 * i)  # pyright: ignore[reportArgumentType]
    b = wp.int32(a + 1)
    c = wp.int32(a + 2)
    d = wp.int32(a + 3)
    out_worsens[i, 0] = kernel_remesh._flip_worsens_aspect_f32(  # pyright: ignore[reportIndexIssue]
        points[a],  # pyright: ignore[reportArgumentType]
        points[b],  # pyright: ignore[reportArgumentType]
        points[c],  # pyright: ignore[reportArgumentType]
        points[d],  # pyright: ignore[reportArgumentType]
    )
    ap, bp, cp, dp = kernel_remesh.flip_quad_positions_d(points, a, b, c, d)
    after = wp.max(
        kernel_predicates.triangle_aspect_ratio(ap, bp, dp),
        kernel_predicates.triangle_aspect_ratio(cp, dp, bp),
    )
    before = wp.max(
        kernel_predicates.triangle_aspect_ratio(ap, cp, dp),
        kernel_predicates.triangle_aspect_ratio(cp, ap, bp),
    )
    worse = not wp.isfinite(after) or after > before  # pyright: ignore[reportOperatorIssue]
    out_worsens[i, 1] = wp.where(worse, 1, -1)  # pyright: ignore[reportIndexIssue]


def test_delone_float32_filter_never_contradicts_float64(device: str) -> None:
    """
    Ordito against ordito: the ``float32`` Delone filters decide only what ``float64`` decides.

    ``delone_flip_candidates`` takes the filter's verdict wherever it gives one, so every decided
    quad must get the ``float64`` verdict; the filter's bounds are what make that so. The quads are
    the hard kinds: random, near-cocircular down to a ``1e-9`` perturbation (where the two metrics
    tie), folded about the diagonal, needles to the condition gate, folds at the pocket threshold,
    and all of them scaled from ``1e-6`` to ``1e5`` and moved off the origin. Shrinking the
    constants about 64-fold (the aspect gap 150-fold) makes decided quads disagree; the filter must
    also decide most of the easy kinds and none of the exactly cocircular ones, or it is not a
    filter.
    """
    rng = np.random.default_rng(20261111)
    n = 20_000

    def circle_quads(delta: float, fold: float) -> np.ndarray:
        angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, (n, 4)), axis=1)
        quads = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], -1)
        quads += rng.normal(scale=delta, size=quads.shape)
        quads[:, [1, 3], 2] += fold * rng.uniform(-1.0, 1.0, (n, 2))
        return quads

    def needles(aspect: float) -> np.ndarray:
        quads = rng.normal(size=(n, 4, 3))
        quads[:, :, 1:] /= aspect
        return quads

    angle = np.arccos(-0.9) + rng.normal(scale=1e-5, size=n)
    pockets = np.zeros((n, 4, 3))
    pockets[:, 0, 0], pockets[:, 2, 0] = -1.0, 1.0
    pockets[:, 1] = np.stack([rng.uniform(-0.5, 0.5, n), -np.ones(n), np.zeros(n)], -1)
    pockets[:, 3] = np.stack(
        [rng.uniform(-0.5, 0.5, n), np.cos(np.pi - angle), np.sin(np.pi - angle)], -1
    )
    cocircular = circle_quads(0.0, 0.0)
    shapes = [rng.uniform(-1.0, 1.0, (n, 4, 3)), cocircular, pockets]
    shapes += [circle_quads(delta, fold) for delta in (1e-2, 1e-6, 1e-9) for fold in (0.0, 0.3)]
    shapes += [needles(aspect) for aspect in (10.0, 1e3, 3e3, 1e4)]
    scaled = [
        shape * scale + offset
        for shape in shapes[:6]
        for scale, offset in (
            (1e-6, 1.0),
            (6e-7, 0.0),
            (1e-5, 0.0),
            (1e3, 1e4),
            (1e5, 1e5),
            (4e5, 0.0),
        )
    ]
    quads_np = np.concatenate(shapes + scaled).astype(np.float32)

    verdicts = wp.zeros(4 * quads_np.shape[0], dtype=wp.int32, device=device)
    convex = wp.zeros((quads_np.shape[0], 2), dtype=wp.int32, device=device)
    wp.launch(
        _probe_delone_verdicts,
        dim=quads_np.shape[0],
        inputs=[wp.array(quads_np.reshape(-1, 3), dtype=wp.vec3, device=device), verdicts, convex],
        device=device,
    )
    verdicts_np = verdicts.numpy().reshape(-1, 4)
    decided = verdicts_np[:, 0] != int(kernel_remesh.DELONE_UNDECIDED)
    assert np.array_equal(verdicts_np[decided, 0], verdicts_np[decided, 1])
    # Both verdicts occur among the decided quads, it decides most random quads, and it leaves
    # every exactly cocircular one (a metric tie) to ``float64``.
    assert set(np.unique(verdicts_np[decided, 0]).tolist()) == {
        int(kernel_remesh.DELONE_KEEP),
        int(kernel_remesh.DELONE_FLIP_UNLESS_TURNED),
    }
    assert decided[:n].mean() > 0.5
    assert not decided[n : 2 * n].any()

    # The angle test's filter likewise, and a flip it proves needs no convexity test: the quad is
    # convex. The hard kinds include quads it must leave alone.
    angle_np, exact_angle_np = verdicts_np[:, 2], verdicts_np[:, 3]
    angle_decided = angle_np != int(kernel_remesh.DELONE_UNDECIDED)
    assert np.array_equal(angle_np[angle_decided], exact_angle_np[angle_decided])
    angle_flips = angle_np == int(kernel_remesh.DELONE_FLIP_UNLESS_TURNED)
    convex_np = convex.numpy()
    assert np.all(convex_np[angle_flips, 1] == 1)
    assert angle_flips[:n].mean() > 0.1
    assert (angle_np[:n] == int(kernel_remesh.DELONE_KEEP)).mean() > 0.1
    assert angle_decided[n : 2 * n].mean() < 0.01

    # The convexity filter decides most random quads, both ways.
    convexity_decided = convex_np[:, 0] != 0
    assert np.array_equal(convex_np[convexity_decided, 0], convex_np[convexity_decided, 1])
    assert convexity_decided[:n].mean() > 0.9
    assert set(np.unique(convex_np[:n, 0]).tolist()) >= {-1, 1}

    # So does the aspect filter. A rectangle ties, its two diagonals making congruent triangles, so
    # an exact one stays open and one turned and rounded to ``float32`` lands beside the tie.
    sides = np.stack([np.ones(n), 10.0 ** rng.uniform(0.0, 2.0, n), np.zeros(n)], -1)[:, None]
    corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64)
    turns, _ = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    turned = np.einsum("nij,nkj->nki", turns, corners * sides)
    exact = corners * 2.0 ** rng.integers(-8, 8, (n, 1, 1))
    aspect_quads_np = np.concatenate([quads_np, turned, exact]).astype(np.float32)
    worsens = wp.zeros((aspect_quads_np.shape[0], 2), dtype=wp.int32, device=device)
    wp.launch(
        _probe_aspect_verdicts,
        dim=aspect_quads_np.shape[0],
        inputs=[wp.array(aspect_quads_np.reshape(-1, 3), dtype=wp.vec3, device=device), worsens],
        device=device,
    )
    worsens_np = worsens.numpy()
    aspect_decided = worsens_np[:, 0] != 0
    assert np.array_equal(worsens_np[aspect_decided, 0], worsens_np[aspect_decided, 1])
    assert aspect_decided[:n].mean() > 0.9
    assert (worsens_np[:n, 0] == 1).mean() > 0.1
    assert (worsens_np[:n, 0] == -1).mean() > 0.1
    assert aspect_decided[-2 * n :].mean() < 0.01


@wp.kernel  # pyright: ignore[reportUntypedFunctionDecorator]  # wp.kernel has no return annotation
def _probe_planar_signs(points: wp.array[wp.vec2], out_signs: wp.array2d[wp.int32]) -> None:
    # Quad ``i`` is points ``4 i .. 4 i + 3``.
    i = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]
    first = wp.int32(4 * i)  # pyright: ignore[reportArgumentType]
    a = points[first]
    b = points[first + 1]
    c = points[first + 2]
    d = points[first + 3]
    out_signs[i, 0] = kernel_predicates.orient2d_certified_f32(a, b, c)  # pyright: ignore[reportIndexIssue, reportArgumentType]
    out_signs[i, 1] = kernel_predicates.incircle_certified_f32(a, b, c, d)  # pyright: ignore[reportIndexIssue, reportArgumentType]


def test_planar_float32_filters_never_contradict_float64(device: str) -> None:
    """
    Ordito against ordito's formula in NumPy ``float64``: the signs the planar filters certify.

    ``delaunay_triangulation``'s flips take them in place of the ``float64`` tests, so a wrong one
    is a wrong flip. The points are random, near-collinear and near-cocircular down to ties, on a
    unit square, far from the origin, and at scales whose products underflow or overflow
    ``float32``, where the filters must abstain rather than guess.
    """
    rng = np.random.default_rng(20261230)
    n = 20_000
    angles = rng.uniform(0.0, 2.0 * np.pi, (n, 4))
    circle = np.stack([np.cos(angles), np.sin(angles)], -1)
    line = rng.uniform(-1.0, 1.0, (n, 4, 1)) * np.array([1.0, 0.7])
    shapes = [rng.uniform(-1.0, 1.0, (n, 4, 2)), circle, line]
    shapes += [shape + rng.normal(scale=1e-6, size=shape.shape) for shape in (circle, line)]
    shapes += [shape * 1e-3 + 1.0 for shape in shapes[:3]]
    shapes += [shapes[0] * 1e-12, shapes[0] * 1e12]
    points_np = np.concatenate(shapes).astype(np.float32)

    signs = wp.zeros((points_np.shape[0], 2), dtype=wp.int32, device=device)
    wp.launch(
        _probe_planar_signs,
        dim=points_np.shape[0],
        inputs=[wp.array(points_np.reshape(-1, 2), dtype=wp.vec2, device=device), signs],
        device=device,
    )
    a, b, c, d = np.moveaxis(points_np.astype(np.float64), 1, 0)

    def cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    a_d, b_d, c_d = a - d, b - d, c - d
    incircle = (
        (a_d**2).sum(1) * cross(b_d, c_d)
        + (b_d**2).sum(1) * cross(c_d, a_d)
        + (c_d**2).sum(1) * cross(a_d, b_d)
    )
    for column, exact in ((0, cross(b - a, c - a)), (1, incircle)):
        certified = signs.numpy()[:, column]
        decided = certified != 0
        assert np.array_equal(certified[decided], np.sign(exact[decided]))
        assert decided[:n].mean() > 0.95
        assert set(np.unique(certified[:n]).tolist()) >= {-1, 1}
    assert not signs.numpy()[-2 * n :, 1].any()


def test_flip_loop_builds_inside_the_loop_keep_the_result(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: a flip loop that rebuilds mid-way flips exactly as one that does not.

    A build inside the loop renumbers the rows, so the rows' settled verdicts
    (``kernel_remesh.flip_row_settled``) must go with it: kept, a row inherits another edge's
    verdict and skips a flip. The flip budget is forced down so a long Delaunay flip loop builds
    many times, and its triangulation is compared with the default budget's; dropping the clear
    changes it.
    """
    points_np = np.random.default_rng(7).random((2_000, 2)).astype(np.float32)
    points = wp.array(points_np, dtype=wp.vec2, device=device)
    faces_np = od.reconstruction.delaunay_triangulation(points).numpy()

    builds: list[int] = []
    flip_topology = od.remesh._FlipTopology
    original_init = flip_topology.__init__
    original_rebuild = flip_topology.rebuild

    def small_budget(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        self._flip_budget = 50

    def counted_rebuild(self: Any, *args: Any, **kwargs: Any) -> int:
        builds.append(int(not kwargs.get("read_count", True)))
        return original_rebuild(self, *args, **kwargs)

    monkeypatch.setattr(flip_topology, "__init__", small_budget)
    monkeypatch.setattr(flip_topology, "rebuild", counted_rebuild)
    assert np.array_equal(od.reconstruction.delaunay_triangulation(points).numpy(), faces_np)
    assert sum(builds) >= 3


def test_flip_topology_drops_non_manifold_edges_like_face_adjacency(device: str) -> None:
    """
    An edge with three or more face corners is in neither table.

    The run-length test that excludes it is the one branch the manifold fixtures cannot reach, and
    ``face_adjacency`` keeps only edges shared by *exactly* two corners.
    """
    # A closed tetrahedron plus a fourth face on one of its edges: that edge has three corners.
    faces_np = np.array([0, 1, 2, 0, 3, 1, 1, 3, 2, 2, 3, 0, 0, 1, 4], dtype=np.int32)
    faces = wp.array(faces_np, dtype=wp.int32, device=device)

    topology = od.remesh._FlipTopology(faces, 5)
    rows = topology.rebuild()

    adjacency_ref = od.adjacency.face_adjacency(faces, n_vertices=5)
    assert rows == int(adjacency_ref.shape[0])
    assert np.array_equal(topology.adjacency.numpy(), adjacency_ref.numpy())
    # Edge (0, 1) carries three corners, so no row of the table mentions the pair it would form.
    assert not (topology.adjacency_edges.numpy() == [0, 1]).all(axis=1).any()


@pytest.mark.parametrize("flip", [False, True])
def test_flip_topology_edges_unique_matches_edges_unique(device: str, flip: bool) -> None:
    """
    Ordito against ordito: the flip pass's edge sort is ``edges_unique`` for the faces it leaves.

    ``subdivide_region_to_size`` reads its next pass's unique edges off the topology the flip pass
    left rather than calling [`edges_unique`][ordito.edges.edges_unique] again, and the split
    numbers its new vertices in that edge order, so the two must agree row for row and corner for
    corner. ``edges_unique`` carries the oracle. The ``flip`` arm runs a Delone pass that rewrites
    faces first -- a sheared grid, whose every quad has the better diagonal -- so the check covers
    the regroup a flipping round leaves behind, not only the opening build.
    """
    vertices_np, faces_np = _sheared_grid(n=12)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    n_vertices = vertices_wp.size
    topology = od.remesh._FlipTopology(faces_wp, n_vertices)
    if flip:
        before_np = faces_wp.numpy().copy()
        region_flags = wp.full(faces_np.shape[0], 1, dtype=wp.int32, device=device)
        flips = od.remesh._flip_region_faces(
            vertices_wp, faces_wp, region_flags, None, None, 8, topology
        )
        assert flips > 0
        assert not np.array_equal(faces_wp.numpy(), before_np)
    else:
        topology.rebuild()
    assert topology.built

    unique_edges_wp, inverse_wp = topology.edges_unique()
    unique_edges_ref, inverse_ref = od.edges.edges_unique(faces_wp, n_vertices=n_vertices)
    assert np.array_equal(unique_edges_wp.numpy(), unique_edges_ref.numpy())
    assert np.array_equal(inverse_wp.numpy(), inverse_ref.numpy())


# ---------------------------------------------------------------------------
# Objective-driven edge flips vs pymeshlab
# ---------------------------------------------------------------------------


def _sheared_grid(n: int = 24, shear: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a **flat** grid of sheared parallelograms, split along each cell's long diagonal.

    Shear is what makes this a fixture: a rectangle's two diagonals are the same length, so both
    triangulations of it are congruent and no quality objective can prefer either — an
    axis-aligned grid, however anisotropic, has nothing to flip. Shearing by ``shear`` cells makes
    one diagonal ``(1 + shear, 1)`` and the other ``(1 - shear, -1)``, so the right flip exists at
    every quad and the planarity objective must find it. The default ``shear=4`` maximizes the
    *relative* gain: pushing it higher makes both triangles worse, so the ratio shrinks back
    toward 1 even as the mesh gets uglier. Flat, so the flip is a pure
    retriangulation and cannot change the surface.
    """
    i_grid, j_grid = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    vertices = np.column_stack(
        [
            (i_grid + shear * j_grid).ravel().astype(np.float64),
            j_grid.ravel().astype(np.float64),
            np.zeros(n * n),
        ]
    )
    return vertices, _grid_faces(n)


def _min_quality(
    vertices_wp: wp.array[wp.vec3],
    faces_wp: wp.array[wp.int32],
    metric: FaceQualityMetric = "area_max_side",
) -> float:
    return float(od.triangles.face_quality(vertices_wp, faces_wp, metric=metric).numpy().min())


def test_flip_by_objective_planarity_improves_the_worst_triangle(device: str) -> None:
    """Every quad of a flat sheared grid has a better diagonal, and the flip must take it."""
    vertices_np, faces_np = _sheared_grid()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    before = _min_quality(vertices_wp, faces_wp)

    flipped_wp = od.remesh.flip_by_objective(vertices_wp, faces_wp, objective="planarity")
    after = _min_quality(vertices_wp, flipped_wp)
    assert after > before * 1.4

    # A retriangulation: same faces, same vertices, still a clean manifold patch.
    assert flipped_wp.size == faces_wp.size
    assert od.validation.is_winding_consistent(flipped_wp)
    assert od.validation.is_edge_manifold(flipped_wp)
    assert _degenerate_face_count(vertices_np, flipped_wp.numpy().reshape(-1, 3)) == 0


@pytest.mark.parity("flip_by_objective", "pymeshlab")
def test_flip_by_objective_planarity_contains_pymeshlab(device: str) -> None:
    """
    Class B (face-set inclusion): every flip MeshLab's planar optimization takes, ordito takes too.

    ``meshing_edge_flip_by_planar_optimization`` takes the *same* planarity threshold and the
    *same* quality metric (``planartype='area/max side'``), but its serial pass stops early: on a
    flat grid sheared by one cell it takes **131 flips of the 529 available** (262 faces changed),
    whatever the metric, the threshold or ``iterations`` (1, 10 or 100 all give the same mesh), and
    leaves the worst triangle exactly where it was (0.2). ordito's independent-set rounds take all
    529 and reach the fully flipped grid (worst triangle 0.5). The comparison that holds is
    therefore an inclusion, asserted on face rows: **every face MeshLab creates is a face of
    ordito's output** -- measured, all 262 of them, on both devices -- and ordito's worst triangle
    is no worse than MeshLab's.

    The old bound ("ordito's worst triangle within 10 % of MeshLab's") was vacuous on the shear-4
    grid it used: MeshLab's worst triangle there *is* the input's, so a pass that flipped nothing
    passed it. The shear here is 1 rather than ``_sheared_grid``'s default 4 because at shear 4
    ordito's rounds reach a different, better optimum through intermediate flips (244 of MeshLab's
    262 faces are not in it), so no inclusion holds there.

    **Mutation probe, by construction:** a no-op pass leaves none of MeshLab's 262 new faces, and a
    pass that flips a quad the wrong way produces a face MeshLab's does not.
    """
    vertices_np, faces_np = _sheared_grid(shear=1.0)
    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(ml.Mesh(vertices_np, np.ascontiguousarray(faces_np, dtype=np.int32)))
    meshset_pml.meshing_edge_flip_by_planar_optimization(
        pthreshold=1.0, planartype="area/max side", iterations=10
    )
    faces_pml = meshset_pml.current_mesh().face_matrix()
    assert faces_pml.shape[0] == faces_np.shape[0]

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    _vertices_pml_wp, faces_pml_wp = numpy_to_warp(vertices_np, faces_pml, device)
    flipped_wp = od.remesh.flip_by_objective(vertices_wp, faces_wp, objective="planarity")

    input_rows = {tuple(row) for row in np.sort(faces_np, axis=1).tolist()}
    pml_rows = {tuple(row) for row in np.sort(faces_pml, axis=1).tolist()}
    wp_rows = {tuple(row) for row in np.sort(flipped_wp.numpy().reshape(-1, 3), axis=1).tolist()}
    created_pml = pml_rows - input_rows
    assert len(created_pml) == 262  # non-vacuity: the reference really flipped
    assert created_pml <= wp_rows
    assert not wp_rows & input_rows  # ordito flips every quad: the fully flipped grid
    assert _min_quality(vertices_wp, flipped_wp) >= _min_quality(vertices_wp, faces_pml_wp)


def test_flip_by_objective_planarity_refuses_a_curved_quad(device: str) -> None:
    """With ``planar_angle=0`` nothing is flat enough, so the triangulation must be untouched."""
    _sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=3)
    flipped_wp = od.remesh.flip_by_objective(
        vertices_wp, faces_wp, objective="planarity", planar_angle=0.0
    )
    assert np.array_equal(flipped_wp.numpy(), faces_wp.numpy())


def test_flip_by_objective_region_gated(device: str) -> None:
    """Faces outside the region keep their edges, so the flip count can only go down."""
    vertices_np, faces_np = _sheared_grid()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    n_faces = faces_wp.size // 3
    region_np = np.zeros(n_faces, dtype=bool)
    region_np[: n_faces // 4] = True
    region_wp = wp.array(region_np, dtype=wp.bool, device=device)

    full_wp = od.remesh.flip_by_objective(vertices_wp, faces_wp, objective="planarity")
    gated_wp = od.remesh.flip_by_objective(
        vertices_wp, faces_wp, objective="planarity", region=region_wp
    )
    changed_full = int((full_wp.numpy() != faces_wp.numpy()).sum())
    changed_gated = int((gated_wp.numpy() != faces_wp.numpy()).sum())
    assert 0 < changed_gated < changed_full


def test_flip_by_objective_invalid(device: str) -> None:
    """
    Not the mismatched-``region`` guard.

    That guard is shared with the other two remesh operators and covered once, for all three, by
    ``test_remesh_rejects_a_mismatched_region``.
    """
    _sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=1)
    with pytest.raises(ValueError, match="objective must be"):
        od.remesh.flip_by_objective(vertices_wp, faces_wp, objective="delaunay")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="metric must be one of"):
        od.remesh.flip_by_objective(vertices_wp, faces_wp, metric="aspect_ratio")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="planar_angle must be in"):
        od.remesh.flip_by_objective(vertices_wp, faces_wp, planar_angle=200.0)


# --- intrinsic_delaunay ---------------------------------------------------------------
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_intrinsic_delaunay_removes_negative_cotangent_weights(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = len(mesh_tm.vertices)
    flipped = bsr_to_dense(
        od.laplacian.robust_laplacian(mesh_wp.points, mesh_wp.indices), n_vertices
    )

    # A non-negative off-diagonal (in this sign convention, where the diagonal is negative) is what
    # "Delaunay" buys: it is the condition for the Laplacian to satisfy a maximum principle. Bounded
    # relative to each row, since a weight that should be zero rounds by the row's own scale: on the
    # 68 x 68 ``saddle_graded`` (weights in the thousands) 8 interior weights landed at -2.1e-5,
    # which is -2.3e-8 of their row's absolute sum.
    off_diagonal = flipped - np.diag(np.diag(flipped))
    row_scale = np.abs(flipped).sum(axis=1, keepdims=True)
    assert (off_diagonal / row_scale).min() > -1e-6


# Premise: an already-Delaunay mesh. ``sphere_round`` is the convex hull of points on a sphere (a
# Delaunay triangulation of it) with irregular spacing; ``hemisphere`` is the open one. The bumpy
# fixtures are not Delaunay (``sphere_well_shaped`` needs 85 flips, ``sphere_irregular`` more).
@pytest.mark.parametrize("mesh_name", ["sphere_round", "hemisphere"])
def test_intrinsic_delaunay_leaves_a_delaunay_mesh_alone(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """Not a library comparison: a mesh that is already intrinsically Delaunay comes back as is."""
    _, mesh_wp = request.getfixturevalue(mesh_name)
    original_lengths = od.edges.face_edge_lengths(mesh_wp.points, mesh_wp.indices).numpy()
    faces, lengths, n_flips = od.remesh.intrinsic_delaunay(mesh_wp.points, mesh_wp.indices)

    assert n_flips == 0
    assert np.array_equal(faces.numpy(), mesh_wp.indices.numpy())
    assert np.allclose(lengths.numpy(), original_lengths, rtol=1e-6, atol=1e-6)


def _summed_cotangent_weights(
    faces_np: npt.NDArray[np.int32], cot_np: npt.NDArray[np.float32]
) -> tuple[
    dict[tuple[int, int], float], dict[tuple[int, int], int], dict[tuple[int, int], list[int]]
]:
    """
    Per undirected edge: summed half-cotangent, incident face count, and opposite corners.

    ``cotmatrix_entries_intrinsic`` returns one half-cotangent per ``(face, corner)``, for the edge
    *opposite* that corner, and the assembled matrix entry is their sum -- verified equal to this
    dictionary for all 4 375 edges of the fixture below, so this is the operator's own weight and
    not a re-derivation of it.
    """
    weight: dict[tuple[int, int], float] = {}
    incident: dict[tuple[int, int], int] = {}
    opposite: dict[tuple[int, int], list[int]] = {}
    for face_index, triangle in enumerate(faces_np):
        for corner in range(3):
            a, b = int(triangle[(corner + 1) % 3]), int(triangle[(corner + 2) % 3])
            key = (min(a, b), max(a, b))
            weight[key] = weight.get(key, 0.0) + float(cot_np[face_index, corner])
            incident[key] = incident.get(key, 0) + 1
            opposite.setdefault(key, []).append(int(triangle[corner]))
    return weight, incident, opposite


def test_intrinsic_delaunay_resolves_interior_violations_via_multi_edges(device: str) -> None:
    """
    Not a library comparison: the fixture that needs a second edge between two adjacent vertices.

    ``intrinsic_delaunay`` tracks connectivity through an incrementally-maintained halfedge twin
    table, so a flip may legitimately create a second, geometrically distinct edge between two
    vertices some other edge already connects (intrinsically that is a different geodesic, not a
    duplicate). Dini's surface is strongly graded (edge lengths spanning four orders) and open,
    which is what makes it reach that case at all -- there is deliberately no ``conftest`` entry
    for it, since it exists only to exercise what the well-shaped fixtures above cannot.

    **Two things to check, and they are different claims.** Every *interior* edge -- whether it is
    the only edge between its two vertices or one of several -- must satisfy the Delaunay
    non-negativity condition, since a flip can reach any of them. A *boundary* edge is exempt: the
    two-opposite-angles condition has nothing to compare a boundary edge's one angle against, so an
    obtuse boundary corner is not a Delaunay violation and no flip addresses it.
    """
    vertices_wp, faces_wp = od.creation.parametric_surface("dini", device=device)
    intrinsic_faces_wp, lengths_wp, n_flips = od.remesh.intrinsic_delaunay(vertices_wp, faces_wp)
    assert n_flips > 0  # The comparison is not vacuous: the flipper did real work first.

    faces_np = intrinsic_faces_wp.numpy().reshape(-1, 3)
    cot_np = od.laplacian.cotmatrix_entries_intrinsic(lengths_wp).numpy()
    weight, incident, _opposite = _summed_cotangent_weights(faces_np, cot_np)

    interior = [e for e in weight if incident[e] >= 2]
    boundary = [e for e in weight if incident[e] == 1]
    multi_edges = [e for e in weight if incident[e] > 2]

    # The fixture must actually reach a multi-edge, or the claim below is vacuous.
    assert multi_edges, "fixture no longer creates a second edge between adjacent vertices"
    assert all(incident[e] % 2 == 0 for e in interior), "an interior edge count must be even"

    # The claim: every interior edge -- single or multi -- is now non-negative.
    assert min(weight[e] for e in interior) > -1e-6

    # And the boundary residue is untouched: it is not a Delaunay violation, so it survives.
    assert boundary
    assert min(weight[e] for e in boundary) < -1e-6


def _canonical_intrinsic_faces(
    faces_np: np.ndarray, lengths_np: np.ndarray
) -> dict[tuple[int, int, int], np.ndarray]:
    """
    Key each intrinsic face by its corners rotated to start at the smallest, with its lengths.

    ``lengths[f, e]`` is the edge opposite corner ``e``, so the lengths rotate with the corners and
    a face reads the same from any library that keeps its winding. A rotation is the only freedom:
    an intrinsic triangulation keeps the input's orientation, so a reflected row is a real
    disagreement rather than a relabelling.
    """
    faces = faces_np.reshape(-1, 3).astype(np.int64)
    lengths = lengths_np.reshape(-1, 3).astype(np.float64)
    rotation = (np.argmin(faces, axis=1)[:, None] + np.arange(3)) % 3
    faces = np.take_along_axis(faces, rotation, axis=1)
    lengths = np.take_along_axis(lengths, rotation, axis=1)
    return {(int(a), int(b), int(c)): row for (a, b, c), row in zip(faces, lengths, strict=True)}


def _intrinsic_edge_angle_sums(
    faces: dict[tuple[int, int, int], np.ndarray],
) -> dict[tuple[int, int], float]:
    """Return ``alpha + beta - pi`` for every interior edge: the intrinsic Delaunay slack."""
    angles: dict[tuple[int, int], list[float]] = {}
    for face, lengths in faces.items():
        for corner in range(3):
            opposite, left, right = (lengths[(corner + k) % 3] for k in range(3))
            cosine = (left * left + right * right - opposite * opposite) / (2.0 * left * right)
            edge = (face[(corner + 1) % 3], face[(corner + 2) % 3])
            angles.setdefault((min(edge), max(edge)), []).append(
                math.acos(min(1.0, max(-1.0, cosine)))
            )
    return {edge: sum(pair) - math.pi for edge, pair in angles.items() if len(pair) == 2}


def _assert_same_intrinsic_triangulation(
    faces_wp: wp.array[wp.int32],
    lengths_wp: odt.Array2dFloat32,
    faces_ref: np.ndarray,
    lengths_ref: np.ndarray,
    *,
    tie: float,
) -> int:
    """
    Assert two intrinsic Delaunay triangulations agree face for face, cocircular ties excepted.

    Every face both sides hold must carry the same three lengths to ``1e-5``. A face only one side
    holds must touch an edge only that side holds, and every such edge must be a tie -- its two
    opposite angles summing to ``pi`` within ``tie`` on *both* sides, the one place the intrinsic
    Delaunay triangulation is not unique. Returns the number of tied edges, for the caller to pin.
    """
    ours = _canonical_intrinsic_faces(faces_wp.numpy(), lengths_wp.numpy())
    theirs = _canonical_intrinsic_faces(faces_ref, lengths_ref)
    assert len(ours) == len(theirs) == faces_wp.shape[0] // 3  # no face listed twice
    shared = ours.keys() & theirs.keys()
    assert np.allclose(
        np.stack([ours[face] for face in sorted(shared)]),
        np.stack([theirs[face] for face in sorted(shared)]),
        rtol=1e-5,
        atol=1e-5,
    )
    sums_ours, sums_theirs = _intrinsic_edge_angle_sums(ours), _intrinsic_edge_angle_sums(theirs)
    ties_ours = sums_ours.keys() - sums_theirs.keys()
    ties_theirs = sums_theirs.keys() - sums_ours.keys()
    assert len(ties_ours) == len(ties_theirs)
    for ties, sums, faces in ((ties_ours, sums_ours, ours), (ties_theirs, sums_theirs, theirs)):
        assert all(abs(sums[edge]) < tie for edge in ties)
        for face in faces.keys() - shared:
            edges = {tuple(sorted((face[k], face[(k + 1) % 3]))) for k in range(3)}
            assert edges & ties, f"face {face} differs without touching a tied edge"
    return len(ties_ours)


@pytest.mark.parametrize(("mesh_name", "n_ties"), [("saddle_graded", 33), ("torus_irregular", 0)])
@pytest.mark.parity("intrinsic_delaunay", "igl")
def test_intrinsic_delaunay_metric_matches_igl(
    request: pytest.FixtureRequest, mesh_name: str, n_ties: int
) -> None:
    """
    Class B (face rotation): the same intrinsic triangulation as libigl's serial flipper.

    ``igl.intrinsic_delaunay_cotmatrix`` returns the flipped faces as well as their lengths, so the
    two triangulations are compared face for face rather than as a sorted multiset of lengths: the
    named transform is [`_canonical_intrinsic_faces`][tests.test_remesh._canonical_intrinsic_faces],
    which rotates each face to start at its smallest corner. ordito flips independent sets in
    parallel rounds where libigl drains a queue, so the flip *sequence* differs -- yet the intrinsic
    Delaunay triangulation of a surface is unique away from cocircular quads, so the two must land
    on the same faces except across ties.

    Measured, both devices: on ``torus_irregular`` (473 flips) the face sets are **identical** and
    the lengths agree to 1.3e-06. On ``saddle_graded`` (1 134 flips on CUDA, 918 on CPU) **33**
    diagonals differ, every one a tie: the opposite angles sum to pi within 7.6e-04 on ordito's
    float32 lengths and 4.0e-05 on libigl's float64 ones, so the bound is 3e-03. The tie count is
    pinned, so a flip rule that stopped short of Delaunay would show up as an untied difference or
    as a changed count, not hide inside a sorted multiset as it could before. **Mutation probe,
    measured:** stopping the flipper at ``max_iter=3`` fails three of the four arms here and in
    the MeshLib sibling, by an untied differing edge or by the tie count.

    The invariants of an intrinsic flip are asserted on the same call: the vertex set, the face
    count and the total (Heron) area are properties of the surface, not of its triangulation.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    _cotmatrix_igl, lengths_igl, faces_igl = igl.intrinsic_delaunay_cotmatrix(
        np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64), mesh_tm.faces.astype(np.int64)
    )

    faces_wp, lengths_wp, n_flips = od.remesh.intrinsic_delaunay(mesh_wp.points, mesh_wp.indices)

    assert n_flips > 0, "fixture is already Delaunay; this would assert nothing"
    assert (
        _assert_same_intrinsic_triangulation(
            faces_wp, lengths_wp, np.asarray(faces_igl), np.asarray(lengths_igl), tie=3e-3
        )
        == n_ties
    )
    assert faces_wp.shape == mesh_wp.indices.shape
    assert np.array_equal(np.sort(np.unique(faces_wp.numpy())), np.sort(np.unique(mesh_tm.faces)))
    sides = lengths_wp.numpy().astype(np.float64)
    semi = sides.sum(axis=1) / 2.0
    heron = semi * (semi - sides[:, 0]) * (semi - sides[:, 1]) * (semi - sides[:, 2])
    assert np.isclose(np.sqrt(np.maximum(heron, 0.0)).sum(), mesh_tm.area, rtol=1e-5, atol=1e-5)


def _intrinsic_faces_meshlib(edge_mesh_ml: mm.EdgeLengthMesh) -> tuple[np.ndarray, np.ndarray]:
    """
    Read an ``EdgeLengthMesh`` as ordito's ``(faces, lengths)`` pair, one row per face.

    ``edgeLengths`` is indexed by undirected edge, so each face's three edges are looked up through
    its topology and placed opposite the corner they do not touch.
    """
    topology = edge_mesh_ml.topology
    lengths_ml = meshlib_scalars_to_numpy(edge_mesh_ml.edgeLengths).astype(np.float64)
    faces_np = np.asarray(mn.getNumpyFaces(topology), dtype=np.int64)
    lengths_np = np.empty(faces_np.shape, dtype=np.float64)
    for face_index, face in enumerate(faces_np):
        edges = (mm.EdgeId(), mm.EdgeId(), mm.EdgeId())
        topology.getTriEdges(mm.FaceId(face_index), *edges)  # fills its out-parameters
        for edge in edges:
            ends = {topology.org(edge).get(), topology.dest(edge).get()}
            corner = next(k for k in range(3) if int(face[k]) not in ends)
            lengths_np[face_index, corner] = lengths_ml[edge.undirected().get()]
    return faces_np, lengths_np


@pytest.mark.parametrize(("mesh_name", "n_ties"), [("saddle_graded", 18), ("torus_irregular", 0)])
@pytest.mark.parity(
    "intrinsic_delaunay",
    "meshlib",
    benchmarked=False,
    reason="Tested but not timed: the row would price EdgeLengthMesh.fromMesh's "
    "cotangent-and-length precomputation together with the flips, which is not the "
    "quantity the group times. The igl row is the timed CPU reference.",
)
def test_intrinsic_delaunay_metric_matches_meshlib(
    request: pytest.FixtureRequest, mesh_name: str, n_ties: int
) -> None:
    """
    Class B (face rotation): the same intrinsic triangulation, from a different flip count.

    A second witness for
    [`test_intrinsic_delaunay_metric_matches_igl`][tests.test_remesh.test_intrinsic_delaunay_metric_matches_igl],
    and a sharper one, because this reference **disagrees about the flips and still agrees about
    the faces**: ``makeDeloneEdgeFlips`` performs a different number of flips from ordito, yet both
    land on the same intrinsic triangulation, compared face for face with
    [`_assert_same_intrinsic_triangulation`][tests.test_remesh._assert_same_intrinsic_triangulation]
    after [`_intrinsic_faces_meshlib`][tests.test_remesh._intrinsic_faces_meshlib] reads MeshLib's
    per-undirected-edge lengths back onto its faces. The flip *sequence* and *count* are
    implementation detail; the triangulation is not.

    !!! note "The intrinsic overload is the third one"
        ``makeDeloneEdgeFlips`` is overloaded three ways and only the ``EdgeLengthMesh`` form flips
        *intrinsically*; the ``Mesh`` and ``(MeshTopology, VertCoords)`` forms flip the extrinsic
        triangulation and would move the surface, which is the thing this function is defined not
        to do. Its settings type differs accordingly -- ``IntrinsicDeloneSettings``, whose
        ``threshold`` defaults to ``0.0``, i.e. flip whenever the opposite angles sum past pi, which
        is ordito's rule exactly.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces_wp, lengths_wp, n_flips = od.remesh.intrinsic_delaunay(mesh_wp.points, mesh_wp.indices)

    edge_mesh_ml = mm.EdgeLengthMesh.fromMesh(trimesh_to_meshlib(mesh_tm))
    n_flips_ml = mm.makeDeloneEdgeFlips(edge_mesh_ml, mm.IntrinsicDeloneSettings(), 100)
    faces_ml, lengths_ml = _intrinsic_faces_meshlib(edge_mesh_ml)

    assert n_flips > 0, "fixture is already Delaunay; this would assert nothing"
    assert n_flips_ml > 0, "the reference flipped nothing; the comparison would be vacuous"
    assert (
        _assert_same_intrinsic_triangulation(faces_wp, lengths_wp, faces_ml, lengths_ml, tie=3e-3)
        == n_ties
    )


def test_intrinsic_delaunay_mates_change_no_answer(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: ``mates=`` only spares the pairing that seeds the twin table.

    The saddle's needles flip, so the loop the twins drive runs, and all three outputs must match
    the plain call's bit for bit.
    """
    _mesh_tm, mesh_wp = saddle_graded
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    mates_wp = od.halfedge.halfedge_mates(faces_wp, vertices_wp.size)

    plain = od.remesh.intrinsic_delaunay(vertices_wp, faces_wp)
    given = od.remesh.intrinsic_delaunay(vertices_wp, faces_wp, mates=mates_wp)
    assert plain[2] > 0
    assert given[2] == plain[2]
    assert np.array_equal(given[0].numpy(), plain[0].numpy())
    assert np.array_equal(given[1].numpy(), plain[1].numpy())


def _assert_same_mesh_under_vertex_match(
    vertices_wp: wp.array[wp.vec3],
    faces_wp: wp.array[wp.int32],
    vertices_ref: np.ndarray,
    faces_ref: np.ndarray,
    max_distance: float,
) -> None:
    """
    Assert two meshes are the same up to vertex numbering: the same points *and* the same faces.

    For two subdivisions that number their new vertices by their own edge tables:
    [`meshes_allclose`][ordito.equality.meshes_allclose] within ``max_distance``, so a child face
    that is missing, duplicated, wired to the wrong midpoint or wound the other way fails, which a
    centroid match does not see.
    """
    vertices_ref_wp, faces_ref_wp = numpy_to_warp(
        np.asarray(vertices_ref), np.asarray(faces_ref), faces_wp.device
    )
    assert od.equality.meshes_allclose(
        vertices_wp, faces_wp, vertices_ref_wp, faces_ref_wp, rtol=0.0, atol=max_distance
    )


@pytest.mark.parity("subdivide", "trimesh")
def test_subdivide(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A: one uniform 1-to-4 pass equals ``trimesh.remesh.subdivide`` buffer for buffer.

    The reference is computed in ``float64`` and cast down, so the comparison is not measuring
    ordito's precision against numpy's. Both number their midpoints by ``edges_unique`` row, which
    is the same table on both sides, and emit the four children of a face in the same order, so
    the vertex and face buffers compare positionally.
    """
    mesh_tm, mesh_wp = sphere_irregular

    vertices_np = mesh_tm.vertices.astype(np.float32)
    faces_np = mesh_tm.faces.astype(np.int32)

    new_v_tm, new_f_tm = tm.remesh.subdivide(vertices_np.astype(np.float64), faces_np)[:2]
    new_v_tm = new_v_tm.astype(np.float32)

    new_v_wp, new_f_wp = od.remesh.subdivide(mesh_wp.points, mesh_wp.indices)

    assert np.allclose(new_v_wp.numpy(), new_v_tm, rtol=1e-5, atol=1e-5)
    assert np.array_equal(new_f_wp.numpy().reshape(-1, 3), new_f_tm)


@pytest.mark.parity("subdivide", "open3d")
def test_subdivide_matches_open3d(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A (``od.equality.meshes_allclose``): Open3D's ``subdivide_midpoint`` is the same split.

    Neither library defines the new vertices' order -- ordito appends one per unique edge in its
    own edge order, Open3D in its -- so the meshes are compared up to numbering
    ([`_assert_same_mesh_under_vertex_match`][tests.test_remesh._assert_same_mesh_under_vertex_match]):
    a one-to-one vertex match, then every child face compared with its winding. A coordinate
    lexsort is not usable: ties that ordito resolves in ``float32`` and Open3D in ``float64`` order
    the rows by rounding noise (measured: a 1.59 spurious mismatch).
    """
    mesh_tm, mesh_wp = sphere_irregular

    mesh_o3d = trimesh_to_open3d(mesh_tm).subdivide_midpoint(number_of_iterations=1)
    mesh_ref = open3d_to_trimesh(mesh_o3d)
    vertices_wp, faces_wp = od.remesh.subdivide(mesh_wp.points, mesh_wp.indices)

    _assert_same_mesh_under_vertex_match(
        vertices_wp, faces_wp, mesh_ref.vertices, mesh_ref.faces, 1e-5
    )


# No ``parity`` marker: ``igl.upsample`` is not a *benchmarked* reference for ``subdivide``, because
# it corrupts the process heap on the scan meshes (the numbers are in
# ``benchmarks/test_remesh.py::test_subdivide``). It is safe on this fixture -- 1 200 calls across
# six processes are clean -- so the comparison itself is worth keeping, and the parity gate only
# asks that every *benchmarked* pair be tested, not the reverse.
@pytest.mark.parity("subdivide", "pytorch3d")
def test_subdivide_matches_pytorch3d(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A (``od.equality.meshes_allclose``): ``ops.SubdivideMeshes`` is the same 1:4 split.

    Identical counts (642 vertices, 1 280 faces from 162 / 320) and the matched coordinates agree
    at **0.0** -- exactly, because both sides take the same midpoint of the same float32 edge.
    Face buffers are not compared positionally -- pytorch3d emits its four children in its own order
    and numbers the new midpoints by its own edge table -- but through the vertex match, row for
    row with their winding
    ([`_assert_same_mesh_under_vertex_match`][tests.test_remesh._assert_same_mesh_under_vertex_match]).

    The vertex correspondence is a nearest-neighbour query plus a bijection check and **not**
    ``lexsort_rows``, which unusable on float coordinates with
    ties: two sides that tie in float32 but differ in the 16th float64 digit order those rows
    differently and the compare then fails by the full coordinate range. It passed here only
    because both sides happen to produce bit-identical midpoints today, so any change to either
    summation order would have turned it into a false negative reading as a real disagreement.

    ``SubdivideMeshes`` is a ``torch.nn.Module`` rather than a function, and constructing it with
    no ``meshes=`` argument is what makes it recompute the subdivision topology per call -- passing
    a mesh there caches it, which would be timing a different thing in the benchmark.
    """
    mesh_tm, mesh_wp = sphere_irregular
    subdivided_p3d = p3d_ops.SubdivideMeshes()(trimesh_to_pytorch3d(mesh_tm))
    vertices_p3d, faces_p3d = pytorch3d_to_numpy(subdivided_p3d)
    vertices_wp, faces_wp = od.remesh.subdivide(mesh_wp.points, mesh_wp.indices)

    assert vertices_p3d.shape[0] == 4 * len(mesh_tm.vertices) - 6
    assert faces_p3d.shape[0] == 4 * len(mesh_tm.faces)
    assert vertices_wp.size == vertices_p3d.shape[0]
    _assert_same_mesh_under_vertex_match(vertices_wp, faces_wp, vertices_p3d, faces_p3d, 0.0)


def test_subdivide_matches_igl(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A (``od.equality.meshes_allclose``): ``igl.upsample`` is the same 1:4 midpoint split.

    igl keeps the original vertices in place and appends one per unique edge, exactly as ordito
    does, so the *vertex* arrays agree on their leading ``n_vertices`` rows -- which is asserted
    directly and is a stronger statement than the centroid match alone. The new vertices and the
    faces are ordered by each library's own edge enumeration, so those go through the same vertex
    match and row-for-row face comparison the Open3D test uses.
    """
    mesh_tm, mesh_wp = sphere_irregular

    vertices_upsampled_igl, faces_upsampled_igl = map(
        np.asarray,
        igl.upsample(np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64), faces_igl(mesh_tm)),
    )
    vertices_wp, faces_wp = od.remesh.subdivide(mesh_wp.points, mesh_wp.indices)

    assert vertices_wp.size == vertices_upsampled_igl.shape[0]
    assert faces_wp.size // 3 == faces_upsampled_igl.shape[0]
    # The original vertices are untouched and stay in place on both sides.
    n_original = mesh_tm.vertices.shape[0]
    assert np.allclose(
        vertices_wp.numpy()[:n_original], vertices_upsampled_igl[:n_original], rtol=1e-5, atol=1e-5
    )

    _assert_same_mesh_under_vertex_match(
        vertices_wp, faces_wp, vertices_upsampled_igl, faces_upsampled_igl, 1e-5
    )


@pytest.mark.parity("subdivide", "pyvista")
def test_subdivide_matches_pyvista(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A (``od.equality.meshes_allclose``): ``subdivide(1, "linear")`` is the same 1:4 split.

    ``vtkLinearSubdivisionFilter`` keeps the original points first and in place, so that prefix
    compares by index; its midpoints follow VTK's own edge enumeration, so the whole mesh is then
    compared up to numbering, faces and winding included. Measured: identical counts (1 994
    vertices, 3 984 faces) and the meshes equal within ``1e-5``.
    """
    mesh_tm, mesh_wp = sphere_irregular
    subdivided_pv = trimesh_to_pyvista(mesh_tm).subdivide(1, "linear")
    vertices_pv = np.asarray(subdivided_pv.points)
    faces_pv = np.asarray(subdivided_pv.regular_faces)
    vertices_wp, faces_wp = od.remesh.subdivide(mesh_wp.points, mesh_wp.indices)

    n_original = mesh_tm.vertices.shape[0]
    assert faces_pv.shape[0] == 4 * mesh_tm.faces.shape[0]
    assert np.allclose(vertices_pv[:n_original], mesh_tm.vertices, rtol=1e-5, atol=1e-5)
    _assert_same_mesh_under_vertex_match(vertices_wp, faces_wp, vertices_pv, faces_pv, 1e-5)


@pytest.mark.parametrize("entry_point", ["subdivide", "subdivide_loop"])
def test_subdivide_edges_change_no_answer(
    entry_point: Literal["subdivide", "subdivide_loop"],
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: ``unique_edges=`` / ``inverse=`` only spare the edge sort.

    For both uniform subdividers, the mesh's cached ``edges_unique`` pair must give the plain
    call's positions and faces, bit for bit.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    subdivider = od.remesh.subdivide if entry_point == "subdivide" else od.remesh.subdivide_loop

    plain = subdivider(mesh.vertices, mesh.faces)
    given = subdivider(
        mesh.vertices, mesh.faces, unique_edges=mesh.edges_unique, inverse=mesh.edges_unique_inverse
    )
    assert np.array_equal(given[0].numpy(), plain[0].numpy())
    assert np.array_equal(given[1].numpy(), plain[1].numpy())


# --------------------------------------------------------------------------------------
# subdivide_loop
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", MESHES)
def test_subdivide_provenance_describes_the_result(
    mesh_name: str, request: pytest.FixtureRequest
) -> None:
    """
    Not a library comparison: no reference reports where a subdivision's vertices came from.

    The provenance is checked against the mesh it came with: the midpoints carried by their two
    endpoints reproduce the output positions, every child face lies inside the parent it names,
    each parent has four children, and a label carried by the representative comes from an
    endpoint of the midpoint's edge. Two passes chained with ``then`` equal the second pass's
    output from the first input.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    n_vertices, n_faces = vertices_wp.size, faces_wp.size // 3
    once_v, once_f, first = od.remesh.subdivide(vertices_wp, faces_wp, return_provenance=True)
    assert_provenance_describes(first, vertices_wp, faces_wp, once_v, once_f)
    assert np.array_equal(
        np.bincount(first.face_index.numpy(), minlength=n_faces), np.full(n_faces, 4)
    )
    unique_edges_np = od.edges.edges_unique(faces_wp)[0].numpy()
    representative_np = first.vertex_index.numpy()
    assert np.array_equal(representative_np[:n_vertices], np.arange(n_vertices))
    assert np.array_equal(representative_np[n_vertices:], unique_edges_np.min(axis=1))

    twice_v, twice_f, second = od.remesh.subdivide(once_v, once_f, return_provenance=True)
    chained = first.then(second)
    assert_provenance_describes(chained, vertices_wp, faces_wp, twice_v, twice_f)


@pytest.mark.parametrize("mesh_name", MESHES)
def test_subdivide_loop_and_to_size_provenance_describe_the_result(
    mesh_name: str, request: pytest.FixtureRequest
) -> None:
    """
    Not a library comparison: the refinements' provenance against the meshes they returned.

    Loop's operator reproduces its relocated positions (its faces leave the input surface, so
    only the counts and positions are checked); ``subdivide_to_size``'s chained midpoints -- a
    midpoint of midpoints after several passes -- reproduce its positions, and each refined face
    lies inside its source face. Its midpoints lie on input edges, so the surface area (and a
    closed mesh's volume) is unchanged.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    loop_v, loop_f, loop = od.remesh.subdivide_loop(vertices_wp, faces_wp, return_provenance=True)
    assert_provenance_describes(
        loop, vertices_wp, faces_wp, loop_v, loop_f, faces_inside_sources=False
    )
    max_edge = 0.3 * float(od.edges.edges_unique_length(vertices_wp, faces_wp).numpy().max())
    sized_v, sized_f, sized = od.remesh.subdivide_to_size(
        vertices_wp, faces_wp, max_edge, return_provenance=True
    )
    assert sized_v.size > vertices_wp.size  # several passes ran
    assert_provenance_describes(sized, vertices_wp, faces_wp, sized_v, sized_f)
    vertices_np, faces_np = vertices_wp.numpy(), faces_wp.numpy().reshape(-1, 3)
    sized_v_np, sized_f_np = sized_v.numpy(), sized_f.numpy().reshape(-1, 3)
    assert np.isclose(
        _surface_area(sized_v_np, sized_f_np), _surface_area(vertices_np, faces_np), rtol=1e-4
    )
    if mesh_tm.is_watertight:
        assert np.isclose(
            _signed_volume(sized_v_np, sized_f_np), _signed_volume(vertices_np, faces_np), rtol=1e-4
        )


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("subdivide_loop", "igl")
def test_subdivide_loop_matches_igl(mesh_name: str, request: pytest.FixtureRequest) -> None:
    """
    Class A (by index, then ``od.equality.meshes_allclose``): the same Loop stencils as igl.

    Every weight in Loop subdivision is a convention another library may pick differently, and this
    pins all four of them against ``igl.loop`` at ``1e-5``: the interior ``beta`` (**Warren's**
    ``3/16`` at valence 3 and ``3/(8n)`` above, not Loop's trigonometric one), the ``3/8``-``1/8``
    edge rule, the ``1/2`` boundary-edge rule, and the ``3/4``-``1/8`` boundary-vertex rule.
    Getting any one of them wrong still yields a smooth-looking surface, so a shape-only assertion
    would not see it.

    The originals correspond by index on both sides -- igl returns them first too -- so they compare
    directly. The new vertices are ordered by each library's own edge enumeration, so the whole mesh
    is then compared up to numbering: every vertex matched one to one within ``1e-5`` and the same
    faces with the same winding.

    The fixtures cover what the branches need: two closed meshes (``cave_cube`` supplies valence-3
    and valence-6 corners) and two with a boundary, so the boundary rules are not dead code here --
    ``hemisphere`` and ``half_torus`` both have a rim, which is asserted before the comparison.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_original = int(mesh_tm.vertices.shape[0])

    vertices_wp, faces_wp = od.remesh.subdivide_loop(mesh_wp.points, mesh_wp.indices)

    vertices_igl, faces_loop_igl = map(
        np.asarray,
        igl.loop(np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64), faces_igl(mesh_tm)),
    )
    assert vertices_wp.size == vertices_igl.shape[0]
    assert faces_wp.size // 3 == faces_loop_igl.shape[0]

    vertices_new_np = vertices_wp.numpy()
    # The originals moved -- that is what makes this Loop and not `subdivide` -- and they moved the
    # same way on both sides.
    assert np.allclose(
        vertices_new_np[:n_original], vertices_igl[:n_original], rtol=1e-5, atol=1e-5
    )
    assert not np.allclose(vertices_new_np[:n_original], mesh_tm.vertices, atol=1e-4)

    # The new vertices and the faces, with their winding, up to igl's own numbering.
    _assert_same_mesh_under_vertex_match(vertices_wp, faces_wp, vertices_igl, faces_loop_igl, 1e-5)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("subdivide_loop", "open3d")
def test_subdivide_loop_matches_open3d(mesh_name: str, request: pytest.FixtureRequest) -> None:
    """
    Class A (``od.equality.meshes_allclose``): Open3D's ``subdivide_loop`` is the same variant.

    A second oracle beside igl, worth having because it is independent: Open3D agrees with igl to
    **2e-16** on the relocated originals, so the two references corroborate each other on the one
    choice that is genuinely ambiguous here -- Warren's ``beta`` against Loop's original. trimesh
    picks the other one and is exempted in the benchmark for it.

    Open3D also returns the originals first, so that prefix compares directly; the new vertices
    follow its own edge enumeration, so the whole mesh goes through
    [`_assert_same_mesh_under_vertex_match`][tests.test_remesh._assert_same_mesh_under_vertex_match]:
    a one-to-one vertex match, then every child face compared with its winding.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_original = int(mesh_tm.vertices.shape[0])

    vertices_wp, faces_wp = od.remesh.subdivide_loop(mesh_wp.points, mesh_wp.indices)

    mesh_o3d = trimesh_to_open3d(mesh_tm).subdivide_loop(number_of_iterations=1)
    vertices_o3d = np.asarray(mesh_o3d.vertices)
    assert vertices_o3d.shape[0] == vertices_wp.size
    assert np.allclose(
        vertices_wp.numpy()[:n_original], vertices_o3d[:n_original], rtol=1e-5, atol=1e-5
    )

    _assert_same_mesh_under_vertex_match(
        vertices_wp, faces_wp, vertices_o3d, np.asarray(mesh_o3d.triangles), 1e-5
    )


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "torus_irregular", "saddle_graded"])
@pytest.mark.parity("subdivide_loop", "pymeshlab", "pyvista")
def test_subdivide_loop_matches_pymeshlab_and_pyvista(
    mesh_name: str, request: pytest.FixtureRequest
) -> None:
    """
    Class B (even vertices re-weighted to Loop's ``beta``): MeshLab's and VTK's Loop.

    ``meshing_surface_subdivision_loop`` and ``vtkLoopSubdivisionFilter`` both use Loop's original
    interior ``beta = (5/8 - (3/8 + cos(2 pi / n) / 4)^2) / n`` where ordito, igl and Open3D use
    Warren's ``3 / (8 n)`` (``3/16`` at valence 3, where the two coincide; also equal at 6). The
    odd (edge) stencil and both boundary rules are shared, and the even weight multiplies the
    same ring sum, so the transform is exact: the ring sum is recovered from ordito's even vertex
    and the input position, ``(v_new - (1 - n beta_W) v) / beta_W``, and re-weighted with
    ``beta_L``. Interior valences come from the input. Measured: raw even vertices up to **0.041**
    apart on ``sphere_irregular`` (valence 3-12) and 0.030 on ``torus_irregular``; after the
    transform every vertex within **5.1e-7** of both references and the faces equal with their
    winding. ``saddle_graded`` has a rim and interior valence 6 only, so it pins the boundary
    rules and needs no re-weighting (raw agreement 9e-8).

    MeshLab's ``threshold`` default (1 % of the diagonal) skips short edges, so ``PureValue(0)``
    is passed. Both references keep the original vertices first, so the even prefix is compared
    by index before the whole mesh goes through the vertex match.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_original = int(mesh_tm.vertices.shape[0])
    vertices_wp, faces_wp = od.remesh.subdivide_loop(mesh_wp.points, mesh_wp.indices)
    vertices_np = vertices_wp.numpy().astype(np.float64)
    even_np = _loop_even_vertices(mesh_tm, vertices_np[:n_original])
    vertices_np[:n_original] = even_np
    vertices_reweighted_wp = points_to_warp(vertices_np, mesh_wp.points.device)

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.meshing_surface_subdivision_loop(iterations=1, threshold=ml.PureValue(0.0))
    vertices_pml = np.asarray(meshset_pml.current_mesh().vertex_matrix(), dtype=np.float64)
    faces_pml = np.asarray(meshset_pml.current_mesh().face_matrix())
    subdivided_pv = trimesh_to_pyvista(mesh_tm).subdivide(1, "loop")
    vertices_pv = np.asarray(subdivided_pv.points, dtype=np.float64)
    faces_pv = np.asarray(subdivided_pv.regular_faces)

    if mesh_tm.is_watertight:
        # Non-vacuity: on these fixtures the two betas really place the even vertices apart.
        assert np.abs(vertices_wp.numpy()[:n_original] - vertices_pml[:n_original]).max() > 1e-2
    for vertices_ref, faces_ref in ((vertices_pml, faces_pml), (vertices_pv, faces_pv)):
        assert vertices_ref.shape[0] == vertices_wp.size
        assert faces_ref.shape[0] == faces_wp.size // 3
        assert np.allclose(vertices_ref[:n_original], even_np, rtol=1e-5, atol=1e-5)
        _assert_same_mesh_under_vertex_match(
            vertices_reweighted_wp, faces_wp, vertices_ref, faces_ref, 1e-5
        )


def _loop_even_vertices(mesh_tm: tm.Trimesh, even_np: np.ndarray) -> np.ndarray:
    """
    Re-weight ordito's Loop even vertices from Warren's ``beta`` to Loop's original one.

    Rim vertices keep their position: the boundary rule does not depend on ``beta``.
    """
    original_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    valence_np = np.bincount(mesh_tm.edges_unique.ravel(), minlength=original_np.shape[0])
    valence_np = np.maximum(valence_np, 1).astype(np.float64)
    rim_np = np.zeros(original_np.shape[0], dtype=bool)
    rim_np[mesh_tm.edges_sorted[tm.grouping.group_rows(mesh_tm.edges_sorted, require_count=1)]] = (
        True
    )
    beta_warren_np = np.where(valence_np == 3, 3.0 / 16.0, 3.0 / (8.0 * valence_np))
    beta_loop_np = (
        5.0 / 8.0 - (3.0 / 8.0 + np.cos(2.0 * np.pi / valence_np) / 4.0) ** 2
    ) / valence_np
    ring_sum_np = (
        even_np - (1.0 - valence_np * beta_warren_np)[:, None] * original_np
    ) / beta_warren_np[:, None]
    reweighted_np = (1.0 - valence_np * beta_loop_np)[:, None] * original_np + beta_loop_np[
        :, None
    ] * ring_sum_np
    return np.where(rim_np[:, None], even_np, reweighted_np)


@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
def test_subdivide_loop_keeps_the_boundary_in_the_boundary(
    mesh_name: str, request: pytest.FixtureRequest
) -> None:
    """
    The boundary stencils close on the boundary: a rim vertex is a combination of rim vertices only.

    That is the property that lets two patches sharing a seam subdivide independently and still
    meet, and it is exactly what a stencil that let interior neighbours leak in would break -- while
    still passing every smoothness or shape check. Asserted geometrically, by checking a rim vertex
    lands in the affine hull of the *old* rim, which the interior rule's ``beta`` term would leave.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    boundary_wp = od.boundary.boundary_vertex_indices(mesh_wp.points, mesh_wp.indices)
    assert boundary_wp.size > 0, "the fixture has a boundary to preserve"

    vertices_wp, faces_wp = od.remesh.subdivide_loop(mesh_wp.points, mesh_wp.indices)

    rim_before_np = mesh_wp.points.numpy()[boundary_wp.numpy()]
    rim_after_np = vertices_wp.numpy()[
        od.boundary.boundary_vertex_indices(vertices_wp, faces_wp).numpy()
    ]
    # Every new rim vertex is a convex combination of old rim vertices, so it cannot leave their
    # bounding box; an interior stencil leaking in would pull it inward, off the rim.
    assert np.all(rim_after_np >= rim_before_np.min(axis=0) - 1e-5)
    assert np.all(rim_after_np <= rim_before_np.max(axis=0) + 1e-5)


def test_subdivide_loop_shrinks_a_convex_solid_towards_its_limit(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Loop approximates where ``subdivide`` interpolates, so it must move the surface and shrink it.

    The pair of assertions is what distinguishes the two functions on a convex solid: the midpoint
    split puts every new vertex on the old flat faces, so the surface and its volume are unchanged
    (to float32 rounding), while Loop pulls the vertices in and the volume falls. Iterating three
    times also checks the passes compose -- each one is a fresh call, which is how ``igl.loop``'s
    ``number_of_subdivs`` is meant to be reproduced.
    """
    _, mesh_wp = sphere_irregular
    volume_before = od.measures.volume(mesh_wp.points, mesh_wp.indices)

    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    volumes = []
    for _ in range(3):
        vertices_wp, faces_wp = od.remesh.subdivide_loop(vertices_wp, faces_wp)
        volumes.append(od.measures.volume(vertices_wp, faces_wp))

    assert volumes[0] < volume_before, "Loop pulls a convex surface inward"
    # Converging, not collapsing: successive passes change the volume by less and less, and the
    # limit surface stays a sizeable fraction of the original solid.
    steps = [abs(volumes[i + 1] - volumes[i]) for i in range(len(volumes) - 1)]
    assert steps[1] < steps[0]
    assert volumes[-1] > 0.5 * volume_before

    # The midpoint split on the same input keeps the solid, which is the contrast being drawn: an
    # earlier strict ``>`` here passed only on the rounding of one summation order.
    vertices_mid_wp, faces_mid_wp = od.remesh.subdivide(mesh_wp.points, mesh_wp.indices)
    volume_mid = od.measures.volume(vertices_mid_wp, faces_mid_wp)
    assert np.isclose(volume_mid, volume_before, rtol=1e-6, atol=0.0)
    assert volumes[0] < volume_before * (1.0 - 1e-3)


def test_subdivide_loop_leaves_a_nonmanifold_edge_at_its_midpoint(device: str) -> None:
    """
    Three faces on one edge: the interior stencil is undefined there, so the midpoint rule applies.

    The documented fallback, asserted rather than assumed because the alternative -- summing three
    opposite vertices into a stencil scaled for two -- fails silently, moving that vertex off the
    edge entirely instead of raising.
    """
    vertices_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    # Edge (0, 1) is shared by all three faces.
    faces_np = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int32).ravel()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)

    vertices_new_wp, faces_new_wp = od.remesh.subdivide_loop(vertices_wp, faces_wp)

    positions_np = vertices_new_wp.numpy()
    midpoint_np = 0.5 * (vertices_np[0] + vertices_np[1])
    distances_np = np.linalg.norm(positions_np - midpoint_np, axis=1)
    assert distances_np.min() < 1e-6, "the vertex on the non-manifold edge is at its midpoint"
    assert faces_new_wp.size // 3 == 12


def test_subdivide_loop_is_reproducible_when_deterministic(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a parity assert: under the deterministic setting repeated passes agree bit for bit.

    Each vertex's ring is summed in ascending edge order; the off mode's arrival-order atomics
    agree to ``float32`` round-off. Without the fixed order every CUDA pass over this fixture's
    degree 3-12 rings gave different positions.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    vertices_np, faces_np = (
        array_wp.numpy() for array_wp in od.remesh.subdivide_loop(mesh_wp.points, mesh_wp.indices)
    )
    for _ in range(4):
        again_vertices_wp, again_faces_wp = od.remesh.subdivide_loop(
            mesh_wp.points, mesh_wp.indices
        )
        assert np.array_equal(again_vertices_wp.numpy(), vertices_np)
        assert np.array_equal(again_faces_wp.numpy(), faces_np)
    with od.config.deterministic(False):
        arrival_vertices_wp, _ = od.remesh.subdivide_loop(mesh_wp.points, mesh_wp.indices)
    assert np.allclose(arrival_vertices_wp.numpy(), vertices_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", MESHES)
def test_subdivide_loop_operator_reproduces_its_own_positions(
    mesh_name: str, request: pytest.FixtureRequest
) -> None:
    """
    Not a library comparison: the operator *is* the pass, so applying it to the vertices is exact.

    No reference library returns Loop's interpolation matrix, so there is nothing to compare against
    -- and nothing is needed, because the claim is an identity rather than an agreement:
    ``P @ vertices`` must be the vertex buffer the same call returned. That is the strongest
    available check on the weights, since it fails if any single stencil is emitted with a different
    weight than the position kernel used, and it is why the operator is assembled through the same
    two shared ``@wp.func`` weight helpers rather than by a second transcription of the rules.

    Three further invariants, each excluding a different way to be wrong: every row sums to **1**
    (an affine combination, so a rigid motion of the input moves the output rigidly), the shape is
    ``(n_out, n_in)`` with ``n_out`` the returned vertex count, and the default two-value call
    returns the identical positions -- the operator costs nothing when it is not asked for.

    The tolerance is ``1e-6`` rather than exact: a row sum accumulates in column order where the
    kernel sums the 1-ring first, and in float32 those differ in the last bits. Measured
    max deviation 1.2e-07 over these four fixtures.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    n_vertices = vertices_wp.size

    moved_wp, subdivided_faces_wp, provenance = od.remesh.subdivide_loop(
        vertices_wp, faces_wp, return_provenance=True
    )
    operator = provenance.vertex_operator
    assert operator is not None
    assert int(operator.nrow) == moved_wp.size
    assert int(operator.ncol) == n_vertices

    operator_np = bsr_to_csr(operator)
    assert np.allclose(np.asarray(operator_np.sum(axis=1)).ravel(), 1.0, rtol=1e-6, atol=1e-6)
    assert np.allclose(operator_np @ vertices_wp.numpy(), moved_wp.numpy(), rtol=1e-6, atol=1e-6)

    plain_vertices_wp, plain_faces_wp = od.remesh.subdivide_loop(vertices_wp, faces_wp)
    assert np.array_equal(plain_faces_wp.numpy(), subdivided_faces_wp.numpy())
    # Positions from two separate calls, not compared byte for byte: the ring sums are accumulated
    # with atomics, so their float32 order varies run to run on CUDA.
    assert np.allclose(plain_vertices_wp.numpy(), moved_wp.numpy(), rtol=1e-6, atol=1e-6)


def test_subdivide_loop_operator_carries_a_field(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: what the operator is *for* -- a field surviving the subdivision.

    Two properties of an affine interpolation operator, both of which a wrong operator fails: a
    constant field stays constant everywhere (rows summing to 1), and a field that is linear in the
    vertex positions stays linear, because the operator reproduces those positions exactly. The
    second is the one that catches weights placed on the wrong *columns*: a permuted operator still
    has unit row sums.

    Covers the three dtypes the transfer registers, since each is a separately compiled overload:
    ``wp.float32``, ``wp.vec2`` (a UV) and ``wp.vec3`` (a colour or a normal).
    """
    _, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    n_vertices = vertices_wp.size
    device = vertices_wp.device

    moved_wp, _faces_wp, provenance = od.remesh.subdivide_loop(
        vertices_wp, faces_wp, return_provenance=True
    )
    operator = provenance.vertex_operator
    assert operator is not None
    n_out = moved_wp.size

    constant_wp = wp.full(n_vertices, wp.float32(2.5), dtype=wp.float32, device=device)
    carried_wp = od.interpolation.transfer_through_operator(constant_wp, operator)
    assert carried_wp.shape == (n_out,)
    assert np.allclose(carried_wp.numpy(), 2.5, rtol=1e-6, atol=1e-6)

    # A linear field: f(v) = dot(v, direction). Linear in the positions, so the transferred field
    # must equal the same function of the *moved* positions.
    direction_np = np.array([0.3, -0.7, 0.2], dtype=np.float32)
    linear_np = mesh_wp.points.numpy() @ direction_np
    linear_wp = wp.array(linear_np, dtype=wp.float32, device=device)
    carried_linear_np = od.interpolation.transfer_through_operator(linear_wp, operator).numpy()
    assert np.allclose(carried_linear_np, moved_wp.numpy() @ direction_np, rtol=1e-5, atol=1e-5)

    # vec3: transferring the positions themselves is the operator's own identity.
    carried_positions_wp = od.interpolation.transfer_through_operator(vertices_wp, operator)
    assert np.allclose(carried_positions_wp.numpy(), moved_wp.numpy(), rtol=1e-6, atol=1e-6)

    # vec2: a UV pair whose components sum to one stays a partition, since the rows are affine.
    uv_np = np.ascontiguousarray(
        np.stack([np.linspace(0.0, 1.0, n_vertices), np.linspace(1.0, 0.0, n_vertices)], axis=1),
        dtype=np.float32,
    )
    carried_uv_np = od.interpolation.transfer_through_operator(
        points_to_warp_uv(uv_np, device), operator
    ).numpy()
    assert carried_uv_np.shape == (n_out, 2)
    assert np.allclose(carried_uv_np.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6)


def test_transfer_through_operator_guards_and_empty_inputs(device: str) -> None:
    """
    Not a library comparison: the column-count guard, and the two degenerate shapes.

    An empty face buffer makes the pass the identity, which is asserted here rather than left
    implicit: a caller subdividing a point set should get its field back unchanged rather than an
    exception or an empty answer.
    """
    vertices_wp = wp.array(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        dtype=wp.vec3,
        device=device,
    )
    faces_wp = warp_empty(0, wp.int32, device)
    _vertices_wp, _faces_wp, identity = od.remesh.subdivide_loop(
        vertices_wp, faces_wp, return_provenance=True
    )
    assert identity.vertex_index.size == 3
    field_wp = wp.array(
        np.array([1.0, 2.0, 3.0], dtype=np.float32), dtype=wp.float32, device=device
    )
    assert np.allclose(identity.vertex_values(field_wp).numpy(), np.array([1.0, 2.0, 3.0]))

    with pytest.raises(ValueError, match="one entry per input vertex"):
        identity.vertex_values(wp.zeros(2, dtype=wp.float32, device=device))
    loop_operator = od.remesh.subdivide_loop(
        vertices_wp, wp.array([0, 1, 2], dtype=wp.int32, device=device), return_provenance=True
    )[2].vertex_operator
    assert loop_operator is not None
    with pytest.raises(ValueError, match="columns"):
        od.interpolation.transfer_through_operator(
            wp.zeros(2, dtype=wp.float32, device=device), loop_operator
        )


# --------------------------------------------------------------------------------------
# subdivide_to_size
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["regular", "mixed"])
@pytest.mark.parity("subdivide_to_size", "trimesh")
def test_subdivide_to_size_matches_trimesh(
    case: Literal["regular", "mixed"], device: str, request: pytest.FixtureRequest
) -> None:
    """
    Class A: one pass matches trimesh exactly, on a regular and on a mixed-split input.

    ``regular``: ``sphere_irregular`` at 0.6 of its longest edge, where every face splits 1-to-4.
    ``mixed``: a stretched icosahedron, whose two distinct edge lengths make faces split on 1, 2
    or 3 edges in one pass at an intermediate threshold.
    """
    if case == "regular":
        mesh_tm, mesh_wp = request.getfixturevalue("sphere_irregular")
        faces_np = mesh_tm.faces.astype(np.int32)
        max_edge = 0.6 * _max_edge_length(mesh_tm.vertices.astype(np.float32), faces_np)
        _assert_matches_trimesh_subdivide_to_size(mesh_tm, mesh_wp, max_edge)
    else:
        mesh_tm = tm.creation.icosahedron()
        mesh_tm.vertices = mesh_tm.vertices * np.array([1.0, 1.0, 2.2])
        mesh_wp = trimesh_to_warp(mesh_tm, device)
        _assert_matches_trimesh_subdivide_to_size(mesh_tm, mesh_wp, 1.9, max_iter=1)


@pytest.mark.parametrize("split_fraction", [0.7, 0.35])
@pytest.mark.parity("subdivide_to_size", "pymeshlab")
def test_subdivide_to_size_matches_pymeshlab(
    split_fraction: float, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class A: MeshLab's midpoint refinement produces the *identical* mesh, vertex for vertex.

    ``meshing_surface_subdivision_midpoint`` splits every edge over ``threshold`` at its midpoint
    and repeats, which is exactly what this function does, and at both split fractions the two agree
    on the vertex count, the face count, the resulting longest edge and every vertex *position* --
    worst nearest-neighbour distance **3.4e-07**. So no transform on the geometry is needed at all.

    Two on the plumbing, both matching what the benchmark passes. ``threshold`` takes a wrapper type
    and gets ``ml.PureValue`` fed from the same absolute length ordito receives, not a
    ``PercentageValue`` of MeshLab's own bounding box. And ``iterations`` is a pass *cap* rather
    than a convergence criterion, so it is set well above the ``log2`` depth the target needs and
    the surplus passes find nothing left to refine; this is why the two converge to the same fixed
    point despite counting passes differently.

    Measured on ``sphere_irregular``: 2 886 vertices / 5 768 faces at 0.7x the mean edge (worst
    distance 2.6e-07), 10 963 / 21 922 at 0.35x (3.4e-07), identical counts on both sides.
    """
    mesh_tm, mesh_wp = sphere_irregular
    edges_np = mesh_tm.edges_unique
    mean_edge = float(
        np.linalg.norm(
            mesh_tm.vertices[edges_np[:, 0]] - mesh_tm.vertices[edges_np[:, 1]], axis=1
        ).mean()
    )
    max_edge = split_fraction * mean_edge

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.meshing_surface_subdivision_midpoint(
        iterations=10, threshold=ml.PureValue(max_edge)
    )
    vertices_pml = np.asarray(meshset_pml.current_mesh().vertex_matrix(), dtype=np.float64)
    faces_pml = np.asarray(meshset_pml.current_mesh().face_matrix())

    vertices_wp, faces_wp = od.remesh.subdivide_to_size(mesh_wp.points, mesh_wp.indices, max_edge)
    vertices_np = vertices_wp.numpy().astype(np.float64)
    faces_np = faces_wp.numpy().reshape(-1, 3)

    assert len(vertices_np) == vertices_pml.shape[0]
    assert faces_np.shape[0] == faces_pml.shape[0]

    # Same vertices and the same faces, with their winding, up to numbering.
    _assert_same_mesh_under_vertex_match(vertices_wp, faces_wp, vertices_pml, faces_pml, 1e-5)


def _assert_matches_trimesh_subdivide_to_size(
    mesh_tm: tm.Trimesh, mesh_wp: wp.Mesh, max_edge: float, **max_iter: int
) -> None:
    """
    Assert ``subdivide_to_size`` equals trimesh's: vertex set, face set and per-source face count.

    The meshes are equal up to numbering
    ([`_assert_same_mesh_under_vertex_match`][tests.test_remesh._assert_same_mesh_under_vertex_match],
    identical up to float32 storage), and the face provenance histograms equal.
    """
    new_v_wp, new_f_wp, provenance = od.remesh.subdivide_to_size(
        mesh_wp.points, mesh_wp.indices, max_edge, return_provenance=True, **max_iter
    )
    index_wp = provenance.face_index
    new_f_np = new_f_wp.numpy().reshape(-1, 3)

    # trimesh's ``subdivide_to_size`` returns two values or three depending on ``return_index``,
    # and declares no overloads, so the arity is asserted here rather than inferred.
    ref_v, ref_f, ref_index = cast(
        "tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]",
        tm.remesh.subdivide_to_size(
            mesh_tm.vertices, mesh_tm.faces, max_edge, return_index=True, **max_iter
        ),
    )

    assert new_f_np.shape[0] == ref_f.shape[0]
    _assert_same_mesh_under_vertex_match(new_v_wp, new_f_wp, ref_v, ref_f, 1e-4)

    n_in_faces = mesh_tm.faces.shape[0]
    hist_wp = np.bincount(index_wp.numpy(), minlength=n_in_faces)
    hist_ref = np.bincount(ref_index, minlength=n_in_faces)
    assert np.array_equal(hist_wp, hist_ref)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "torus_irregular_holes"])
@pytest.mark.parametrize("split_fraction", [0.3, 0.1])
@pytest.mark.parity("subdivide_to_size", "pyvista")
def test_subdivide_to_size_matches_pyvista(
    mesh_name: str, split_fraction: float, request: pytest.FixtureRequest
) -> None:
    """
    Class A (``od.equality.meshes_allclose``): ``subdivide_adaptive`` splits to the same mesh.

    ``vtkAdaptiveSubdivisionFilter`` splits every edge over ``max_edge_len`` at its midpoint and
    tiles each face by how many of its edges split, repeating until none is over: the same rule
    and, measured, the same mesh up to numbering on both fixtures at both fractions of the longest
    edge (``sphere_irregular``: 2 788 and 20 454 faces). Its triangle-area cap is left at its
    unbounded default, so only the edge length drives it.

    Two inputs part the two, neither of them a disagreement on the rule: a threshold exactly half
    an input edge (0.5 of the longest) is a tie that ``float32`` and ``float64`` lengths resolve
    differently (1 356 against 1 358 faces), and on ``saddle_graded``'s needles the vertex sets are
    equal but 24 of 6 414 faces take the other diagonal of a split quad.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    max_edge = split_fraction * float(mesh_tm.edges_unique_length.max())
    subdivided_pv = trimesh_to_pyvista(mesh_tm).subdivide_adaptive(max_edge_len=max_edge)
    vertices_pv = np.asarray(subdivided_pv.points)
    faces_pv = np.asarray(subdivided_pv.regular_faces)
    assert faces_pv.shape[0] > mesh_tm.faces.shape[0], "the reference refined the mesh"

    vertices_wp, faces_wp = od.remesh.subdivide_to_size(mesh_wp.points, mesh_wp.indices, max_edge)
    assert faces_wp.size // 3 == faces_pv.shape[0]
    _assert_same_mesh_under_vertex_match(vertices_wp, faces_wp, vertices_pv, faces_pv, 1e-5)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parametrize("frac", [0.3])
def test_subdivide_to_size_max_edge(
    mesh_name: str, frac: float, request: pytest.FixtureRequest
) -> None:
    """
    Not a library comparison: every edge is at most ``max_edge`` after subdivision.

    The defining property, on every fixture. On the closed ones the result must also stay crack
    free -- every edge shared by two faces, so no T-junction was introduced -- and keep its Euler
    characteristic.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    max_edge = frac * od.edges.mean_edge_length(mesh_wp.points, mesh_wp.indices)

    new_v_wp, new_f_wp = od.remesh.subdivide_to_size(mesh_wp.points, mesh_wp.indices, max_edge)
    new_f_np = new_f_wp.numpy().reshape(-1, 3)
    result_max_edge = _max_edge_length(new_v_wp.numpy(), new_f_np)

    assert result_max_edge <= max_edge + 1e-4
    if mesh_name in CLOSED_MESHES:
        _, counts = np.unique(undirected_edges(new_f_np), axis=0, return_counts=True)
        assert np.array_equal(counts, np.full(counts.shape, 2)), "T-junctions / cracks introduced"

        # Euler characteristic is preserved (no topology change).
        n_v = len(new_v_wp.numpy())
        n_e = np.unique(undirected_edges(new_f_np), axis=0).shape[0]
        n_f = new_f_np.shape[0]
        assert n_v - n_e + n_f == mesh_tm.euler_number


def test_subdivide_to_size_max_iter_exceeded(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    _, mesh_wp = sphere_irregular
    small_edge = 0.1 * od.edges.mean_edge_length(mesh_wp.points, mesh_wp.indices)
    with pytest.raises(ValueError, match="max_iter exceeded"):
        od.remesh.subdivide_to_size(mesh_wp.points, mesh_wp.indices, small_edge, max_iter=0)


def test_subdivide_to_size_sizing_field(device: str) -> None:
    """
    A per-vertex sizing field refines each region to *its own* target, not to a global one.

    The assert that separates this from the scalar call is per-edge rather than global: every edge
    must be within the mean of its endpoints' targets, and the coarse half must retain edges longer
    than the fine half's target — which a scalar call at the field's minimum could not do.
    """
    sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=2)
    height = sphere_tm.vertices[:, 2]
    fraction = (height - height.min()) / np.ptp(height)
    field_np = (0.08 + 0.32 * fraction).astype(np.float32)
    field_wp = wp.array(np.ascontiguousarray(field_np), dtype=wp.float32, device=device)

    out_vertices, out_faces = od.remesh.subdivide_to_size(
        vertices_wp, faces_wp, field_wp, max_iter=12
    )
    points_np = out_vertices.numpy().astype(np.float64)
    faces_np = out_faces.numpy().reshape(-1, 3)
    assert faces_np.shape[0] > faces_wp.size // 3  # anti-vacuity

    # The field on the refined mesh: an inserted midpoint carries the mean of what it split, which
    # is the value the nearest original vertex reports for a field this smooth.
    pairs = np.unique(np.sort(undirected_edges(faces_np), axis=1), axis=0)
    lengths = np.linalg.norm(points_np[pairs[:, 0]] - points_np[pairs[:, 1]], axis=1)
    midpoints = points_np[pairs].mean(axis=1)
    targets = field_np[KDTree(sphere_tm.vertices).query(midpoints)[1]]
    # Every edge respects its own local target, with slack for the nearest-vertex approximation of
    # the field at the midpoint (the field varies by 0.32 across the sphere).
    assert (lengths <= targets * 1.35).all()
    # And the result is genuinely graded, not uniformly refined to the minimum.
    low = lengths[midpoints[:, 2] < np.median(midpoints[:, 2])].mean()
    high = lengths[midpoints[:, 2] >= np.median(midpoints[:, 2])].mean()
    assert high / low > 1.5, (low, high)


# ---------------------------------------------------------------------------
# Region-restricted subdivision (subdivide_region_to_size)
#
# Its two shared helpers, _filled_hemisphere and _region_max_edge, are at the top of the file:
# flip_to_delaunay reaches them too and now precedes this group.
# ---------------------------------------------------------------------------


def test_subdivide_region_crack_free(saddle_graded: tuple[tm.Trimesh, wp.Mesh]):
    v, f, region = _filled_rim(saddle_graded)
    max_edge = 0.3 * _region_max_edge(v.numpy(), f.numpy().reshape(-1, 3), region.numpy())
    _, nf, _ = od.remesh.subdivide_region_to_size(v, f, region, max_edge=max_edge)
    faces_np = nf.numpy().reshape(-1, 3)
    edges = undirected_edges(faces_np)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    # The filled saddle is closed: every undirected edge is shared by exactly two faces.
    assert np.array_equal(np.unique(counts), np.array([2]))


def test_subdivide_region_appends_and_leaves_the_outside_untouched(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
):
    """
    Not a library comparison: refinement only appends vertices and only rewrites the rim.

    The originals stay a verbatim prefix of the vertex buffer, and a face outside the region is
    either unchanged or retriangulated because it shared a split rim edge.
    """
    v, f, region = _filled_rim(saddle_graded)
    n_vertices_before = v.size
    max_edge = 0.3 * _region_max_edge(v.numpy(), f.numpy().reshape(-1, 3), region.numpy())
    nv, nf, nr = od.remesh.subdivide_region_to_size(v, f, region, max_edge=max_edge, delaunay=False)
    nv_np = nv.numpy()
    assert len(nv_np) > n_vertices_before
    assert np.array_equal(nv_np[:n_vertices_before], v.numpy())

    faces_np = nf.numpy().reshape(-1, 3)
    region_np = nr.numpy()
    original = {tuple(sorted(t)) for t in f.numpy().reshape(-1, 3).tolist()}
    for t in faces_np[~region_np]:
        touches_new = any(idx >= n_vertices_before for idx in t)
        # A non-region face is unchanged, or only retriangulated because it shared a split rim edge.
        assert tuple(sorted(int(x) for x in t)) in original or touches_new


@pytest.mark.usefixtures("set_bit_launch")
def test_subdivide_region_max_splits_takes_the_longest_edges(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
):
    """
    Class A: a bound budget spends itself on the longest eligible edges, not on an arbitrary five.

    ``_keep_longest_edges`` ranks the pass's eligible edges on the device and keeps the longest that
    fit. This pins the *selection rule* rather than the tie order, which neither the host nor the
    device spelling defines. Non-vacuous by construction: the budget is a twentieth of the eligible
    count, so the branch is reached and has to discard most of what it was given.
    """
    v, f, region = _filled_rim(saddle_graded)
    vertices_np, faces_np, region_np = v.numpy(), f.numpy().reshape(-1, 3), region.numpy()
    max_edge = 0.2 * _region_max_edge(vertices_np, faces_np, region_np)

    edges_np = np.unique(np.sort(undirected_edges(faces_np), axis=1), axis=0)
    lengths_np = np.linalg.norm(vertices_np[edges_np[:, 0]] - vertices_np[edges_np[:, 1]], axis=1)
    face_of_edge = np.repeat(np.arange(faces_np.shape[0]), 3)
    region_edges = {
        tuple(edge) for edge in np.sort(undirected_edges(faces_np), axis=1)[region_np[face_of_edge]]
    }
    eligible = np.array([tuple(edge) in region_edges for edge in edges_np], dtype=bool) & (
        lengths_np > max_edge
    )
    budget = int(eligible.sum()) // 3
    assert 2 <= budget < int(eligible.sum()), (
        "the budget must bind and still leave a real choice, or the test is about nothing"
    )

    nv, _, _ = od.remesh.subdivide_region_to_size(
        v, f, region, max_edge=max_edge, max_splits=budget, delaunay=False
    )
    # One new vertex per split, appended after the originals, so the midpoints identify the edges.
    midpoints_np = nv.numpy()[v.size :]
    assert midpoints_np.shape[0] == budget

    edge_midpoints = 0.5 * (vertices_np[edges_np[:, 0]] + vertices_np[edges_np[:, 1]])
    split = np.array(
        [np.abs(edge_midpoints - point).sum(axis=1).argmin() for point in midpoints_np]
    )
    assert np.allclose(edge_midpoints[split], midpoints_np, rtol=1e-5, atol=1e-5)
    # Every split edge was eligible, and none of them is shorter than an eligible edge left alone.
    assert eligible[split].all()
    left = eligible.copy()
    left[split] = False
    assert lengths_np[split].min() >= lengths_np[left].max() - 1e-6


@pytest.mark.parametrize("delaunay", [False, True])
@pytest.mark.parametrize("max_splits", [None, 40])
def test_subdivide_region_to_size_provenance_describes_the_result(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], delaunay: bool, max_splits: int | None
) -> None:
    """
    Not a library comparison: no reference reports where a refinement's vertices came from.

    Asking for the provenance changes no answer, the returned region is the input region carried
    by the face map, and the chained midpoints reproduce the output positions, budget-trimmed
    passes included. Without the flip pass every refined face lies inside the face it names; a
    flipped face keeps its slot's source, which on this curved patch it leaves, so with the pass
    only the face map's range is claimed.
    """
    v, f, region = _filled_rim(saddle_graded)
    max_edge = 0.3 * _region_max_edge(v.numpy(), f.numpy().reshape(-1, 3), region.numpy())
    kwargs: dict[str, Any] = {"max_splits": max_splits, "delaunay": delaunay}
    plain_v, plain_f, plain_r = od.remesh.subdivide_region_to_size(v, f, region, max_edge, **kwargs)
    new_v, new_f, new_r, provenance = od.remesh.subdivide_region_to_size(
        v, f, region, max_edge, return_provenance=True, **kwargs
    )
    assert np.array_equal(new_v.numpy(), plain_v.numpy())
    assert np.array_equal(new_f.numpy(), plain_f.numpy())
    assert np.array_equal(new_r.numpy(), plain_r.numpy())
    assert new_v.size > v.size  # non-vacuity: it refined
    assert np.array_equal(region.numpy()[provenance.face_index.numpy()], new_r.numpy())
    assert_provenance_describes(provenance, v, f, new_v, new_f, faces_inside_sources=not delaunay)
    *_, edges, inverse, both = od.remesh.subdivide_region_to_size(
        v, f, region, max_edge, return_edges=True, return_provenance=True, **kwargs
    )
    assert np.array_equal(both.face_index.numpy(), provenance.face_index.numpy())
    assert inverse.size == new_f.size
    assert int(edges.shape[0]) > 0


# ---------------------------------------------------------------------------
# Region-restricted density refinement (refine_region_to_density)
# ---------------------------------------------------------------------------


def _graded_patch_with_hole(device: str, n: int = 17):
    """
    Build a flat grid whose spacing grows 8x across it, with a hole punched in the middle.

    The input the two refiners differ on, and the reason it has to be built rather than taken from
    ``tests/conftest.py``: on a *uniformly* sampled patch a target edge length and a local density
    are the same instruction, so a comparison there is vacuous whatever it asserts. Here the rim
    edges span an order of magnitude, so "match the surroundings" and "be shorter than L" pull the
    patch in different directions.

    Returns ``(vertices_wp, faces_wp, region_wp)`` with the region covering the fill patch, plus the
    original face count.
    """
    xs = np.linspace(0.0, 1.0, n) ** 2 * 4.0
    ys = np.linspace(0.0, 1.0, n) * 2.0
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    vertices_np = np.stack([grid_x.ravel(), grid_y.ravel(), np.zeros(n * n)], axis=1)
    quads = [
        [
            [i * n + j, i * n + j + n, i * n + j + 1],
            [i * n + j + 1, i * n + j + n, i * n + j + n + 1],
        ]
        for i in range(n - 1)
        for j in range(n - 1)
    ]
    faces_np = np.asarray(quads).reshape(-1, 3)
    centers_np = vertices_np[faces_np].mean(axis=1)
    hole_np = (
        (centers_np[:, 0] > xs[6])
        & (centers_np[:, 0] < xs[11])
        & (centers_np[:, 1] > ys[6])
        & (centers_np[:, 1] < ys[11])
    )
    holed_tm = tm.Trimesh(vertices_np, faces_np[~hole_np], process=False)
    holed_tm.remove_unreferenced_vertices()

    vertices_wp, faces_wp = numpy_to_warp(holed_tm.vertices, holed_tm.faces, device)
    n_faces = faces_wp.size // 3
    # ``preserve_largest_hole`` leaves the grid's own outer boundary open and fills only the punch.
    filled_wp = od.holes.fill_min_weight(vertices_wp, faces_wp, preserve_largest_hole=True)
    region_np = np.zeros(filled_wp.size // 3, dtype=bool)
    region_np[n_faces:] = True
    return vertices_wp, filled_wp, wp.array(region_np, dtype=wp.bool, device=device), n_faces


def _patch_scale_ratios(
    vertices_wp: wp.array[wp.vec3],
    faces_wp: wp.array[wp.int32],
    region_wp: wp.array[wp.bool],
    original_vertices_wp: wp.array[wp.vec3],
    original_faces_wp: wp.array[wp.int32],
) -> np.ndarray:
    """
    Per patch triangle, its mean edge length over the *local* surrounding scale.

    The surrounding scale is Liepa's attribute -- the mean incident edge length in the original
    mesh -- read at the original vertex nearest the triangle's centroid. A refinement that matched
    its neighbourhood everywhere would return all ones; the spread of these ratios across the patch
    is what separates a density criterion from a single global target.
    """
    original_tm = warp_to_trimesh(original_vertices_wp, original_faces_wp)
    edges_np = original_tm.edges_unique
    lengths_np = np.linalg.norm(
        original_tm.vertices[edges_np[:, 0]] - original_tm.vertices[edges_np[:, 1]], axis=1
    )
    totals_np = np.zeros(original_tm.vertices.shape[0])
    counts_np = np.zeros(original_tm.vertices.shape[0])
    for column in (0, 1):
        np.add.at(totals_np, edges_np[:, column], lengths_np)
        np.add.at(counts_np, edges_np[:, column], 1.0)
    referenced_np = np.flatnonzero(counts_np > 0)
    scale_np = totals_np[referenced_np] / counts_np[referenced_np]
    tree = KDTree(original_tm.vertices[referenced_np])

    triangles_np = vertices_wp.numpy().astype(np.float64)[
        faces_wp.numpy().reshape(-1, 3)[region_wp.numpy()]
    ]
    mean_edge_np = np.linalg.norm(triangles_np - np.roll(triangles_np, 1, axis=1), axis=2).mean(
        axis=1
    )
    return mean_edge_np / scale_np[tree.query(triangles_np.mean(axis=1))[1]]


def test_refine_region_to_density_matches_the_surroundings_better_than_a_target_length(
    device: str,
) -> None:
    """
    Not a library comparison: the two ordito refiners against each other on a graded patch.

    No reference computes this in isolation -- pymeshfix performs exactly this refinement but only
    inside ``fill_small_boundaries``, where ``tests/test_holes.py`` compares it -- so the claim here
    is the one the criterion was added for: on a **graded** neighbourhood, Liepa's density rule puts
    the patch at its surroundings' sampling where a single target edge length cannot.

    Measured on a patch whose surrounding edge lengths span 8x, as the ratio of each patch
    triangle's mean edge to the local surrounding scale: ``"density"`` gives a max/min spread of
    **1.90** with a mean of **1.09**, and ``subdivide_region_to_size`` at the mesh's mean edge gives
    a spread of **3.58** with a mean of **0.59** -- so it is not merely less even, it is uniformly
    over-refining by about 1.7x because one length is too fine at the coarse end. The asserted
    bounds sit between the two measurements on both statistics.

    The fixture is graded on purpose: on a uniform patch the two criteria coincide and any assert
    here would pass for either.
    """
    vertices_wp, faces_wp, region_wp, n_faces = _graded_patch_with_hole(device)
    original_faces_wp = wp.clone(odt.as_dense(faces_wp[: 3 * n_faces]))

    density_v, density_f, density_r = od.remesh.refine_region_to_density(
        vertices_wp, faces_wp, region_wp
    )
    length_v, length_f, length_r = od.remesh.subdivide_region_to_size(
        vertices_wp,
        faces_wp,
        region_wp,
        max_edge=float(od.edges.mean_edge_length(vertices_wp, original_faces_wp)),
        max_splits=100_000,
    )

    density_np = _patch_scale_ratios(
        density_v, density_f, density_r, vertices_wp, original_faces_wp
    )
    length_np = _patch_scale_ratios(length_v, length_f, length_r, vertices_wp, original_faces_wp)

    assert density_v.size > vertices_wp.size  # non-vacuity: it refined
    assert length_v.size > vertices_wp.size
    density_spread = density_np.max() / density_np.min()
    length_spread = length_np.max() / length_np.min()
    assert density_spread < 2.5 < length_spread
    assert abs(density_np.mean() - 1.0) < 0.3
    assert abs(length_np.mean() - 1.0) > 0.3


def test_refine_region_to_density_leaves_the_mesh_closed_and_the_outside_alone(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: the invariants a 1-to-3 centroid split gives for free.

    Every new vertex is interior to a triangle and no edge is divided, so unlike edge bisection
    there is nothing for a neighbouring face to agree to -- which means the mesh stays closed with
    **no** crack-free template at all, non-region faces come back byte-identical, and the face count
    grows by exactly twice the number of inserted vertices. Asserting all three is what says the
    split really is independent rather than accidentally consistent on this input.
    """
    vertices_wp, faces_wp, region_wp = _filled_rim(saddle_graded)
    n_vertices = vertices_wp.size
    outside_np = {
        tuple(sorted(row)) for row in faces_wp.numpy().reshape(-1, 3)[~region_wp.numpy()].tolist()
    }

    new_v, new_f, new_r = od.remesh.refine_region_to_density(vertices_wp, faces_wp, region_wp)

    assert new_v.size > n_vertices  # non-vacuity: it refined
    assert new_f.size // 3 == faces_wp.size // 3 + 2 * (new_v.size - n_vertices)
    assert new_r.size == new_f.size // 3
    refined_tm = warp_to_trimesh(new_v, new_f)
    assert refined_tm.is_watertight
    assert refined_tm.euler_number == 2
    kept_np = {tuple(sorted(row)) for row in new_f.numpy().reshape(-1, 3)[~new_r.numpy()].tolist()}
    assert kept_np == outside_np
    # The originals are a prefix: new vertices are appended, so the caller's index range holds.
    assert np.array_equal(new_v.numpy()[:n_vertices], vertices_wp.numpy())


@pytest.mark.parametrize("delaunay", [False, True])
def test_refine_region_to_density_provenance_describes_the_result(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], delaunay: bool
) -> None:
    """
    Not a library comparison: no reference reports where a refinement's vertices came from.

    Asking for the provenance changes no answer; a centroid carried by its corners -- a centroid of
    centroids after several passes -- reproduces the output positions, every input face has one or
    three children per pass, and without the flip pass each lies inside the face it names (a
    flipped face keeps its slot's source, which it leaves on this curved patch).
    """
    vertices_wp, faces_wp, region_wp = _filled_rim(saddle_graded)
    plain = od.remesh.refine_region_to_density(vertices_wp, faces_wp, region_wp, delaunay=delaunay)
    new_v, new_f, new_r, provenance = od.remesh.refine_region_to_density(
        vertices_wp, faces_wp, region_wp, delaunay=delaunay, return_provenance=True
    )
    for got_wp, plain_wp in zip((new_v, new_f, new_r), plain, strict=True):
        assert np.array_equal(got_wp.numpy(), plain_wp.numpy())
    assert new_v.size > vertices_wp.size  # non-vacuity: it refined
    children_np = np.bincount(provenance.face_index.numpy(), minlength=faces_wp.size // 3)
    assert children_np.min() == 1
    assert np.array_equal(region_wp.numpy()[provenance.face_index.numpy()], new_r.numpy())
    assert_provenance_describes(
        provenance, vertices_wp, faces_wp, new_v, new_f, faces_inside_sources=not delaunay
    )


@pytest.mark.parametrize("scope", ["patch", "component", "everything"])
def test_refine_region_to_density_listed_edges_match_the_sort(
    device: str, monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    """
    Ordito against ordito: the scale attribute off the edges at the region gives the same patch.

    A large mesh measures the surrounding edges at the region's vertices alone
    (``remesh._listed_scale_attribute_edges``); lowering its size gate against leaving it is the
    comparison. A region that is a whole component, or the whole mesh, has no such edge, and only
    the second falls back to its own.
    """
    vertices, faces = _jittered_sphere(device, 11)
    n_faces = faces.size // 3
    vertices, faces = od.combine.concatenate([(vertices, faces), (vertices, faces)])
    region_np = np.zeros(2 * n_faces, dtype=bool)
    region_np[
        : {"patch": n_faces // 16, "component": n_faces, "everything": 2 * n_faces}[scope]
    ] = 1
    vertices_np = vertices.numpy()
    if scope == "patch":
        # Spread the patch's own vertices, so that its faces are coarse beside the surrounding.
        vertices_np[np.unique(faces.numpy()[: 3 * (n_faces // 32)])] *= 1.6
    vertices = wp.array(vertices_np, dtype=wp.vec3, device=device)
    region = wp.array(region_np, dtype=wp.bool, device=device)
    plain = od.remesh.refine_region_to_density(vertices, faces, region, max_iter=3, delaunay=False)
    monkeypatch.setattr(od.remesh, "_SCOPED_FLIP_FROM_FACES", 0)
    listed = od.remesh.refine_region_to_density(vertices, faces, region, max_iter=3, delaunay=False)
    assert (plain[0].size > vertices.size) == (scope != "component")
    for listed_wp, plain_wp in zip(listed, plain, strict=True):
        assert np.array_equal(listed_wp.numpy(), plain_wp.numpy())


@pytest.mark.parametrize("place", _REGION_PLACES)
def test_refine_region_to_density_in_a_piece_matches_the_whole_mesh(
    device: str, monkeypatch: pytest.MonkeyPatch, place: str
) -> None:
    """
    Ordito against ordito: a small region refined in a piece of its mesh gives the mesh's result.

    ``test_subdivide_region_to_size_in_a_piece_matches_the_whole_mesh``' oracle, for the centroid
    splits, whose scale is read off the faces beside the region.
    """
    vertices, faces = _jittered_sphere(device, 7)
    region = _small_region(faces, place)
    # An even mesh is dense enough but where its jitter is widest, so a wider bound splits it once.
    alpha, max_iter = (16.0, 1) if place == "scattered" else (4.0, 10)
    cuts = _count_pieces(monkeypatch)
    monkeypatch.setattr(od.remesh, "_REFINEMENT_PIECE_FROM_FACES", 0)
    in_piece = od.remesh.refine_region_to_density(
        vertices, faces, region, alpha=alpha, max_iter=max_iter
    )
    monkeypatch.setattr(od.remesh, "_REFINEMENT_PIECE_FROM_FACES", 1 << 62)
    monkeypatch.setattr(od.remesh, "_SCOPED_FLIP_FROM_FACES", 0)
    whole = od.remesh.refine_region_to_density(
        vertices, faces, region, alpha=alpha, max_iter=max_iter
    )
    assert cuts == [True, False]
    assert whole[0].size > vertices.size + (0 if place == "scattered" else 40)
    for piece_wp, whole_wp in zip(in_piece, whole, strict=True):
        assert np.array_equal(piece_wp.numpy(), whole_wp.numpy())


def test_refine_region_to_density_leaves_a_component_of_its_own(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: a region with no face beside it is not taken for the whole mesh.

    A region of the whole mesh is measured against its own edges, one that is a component against
    none, so its piece, which holds nothing else, would refine it where the mesh does not.
    """
    vertices, faces = _jittered_sphere(device, 7)
    small, small_faces = od.creation.icosphere(subdivisions=1, device=device)
    vertices, faces = od.combine.concatenate([(vertices, faces), (small, small_faces)])
    region_np = np.zeros(faces.size // 3, dtype=bool)
    region_np[-(small_faces.size // 3) :] = True
    region = wp.array(region_np, dtype=wp.bool, device=device)
    alone = od.remesh.refine_region_to_density(
        small,
        small_faces,
        wp.full(small_faces.size // 3, True, dtype=wp.bool, device=device),
        alpha=4.0,
    )
    assert alone[0].size > small.size
    monkeypatch.setattr(od.remesh, "_REFINEMENT_PIECE_FROM_FACES", 0)
    refined = od.remesh.refine_region_to_density(vertices, faces, region, alpha=4.0)
    assert refined[0].size == vertices.size


def test_refine_region_to_density_alpha_monotone(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: ``alpha`` is the criterion's one knob and it has to act like one.

    Raising it loosens both clauses of the test, so the patch can only get finer -- measured on the
    filled saddle rim: 0 vertices inserted at ``alpha = 1``, 1 559 at ``sqrt(2)`` (the paper's
    value) and 2 320 at 2. The assert is the ordering rather than the numbers, since the counts
    depend on the patch the minimum-weight fill happened to choose.
    """
    vertices_wp, faces_wp, region_wp = _filled_rim(saddle_graded)
    n_vertices = vertices_wp.size
    inserted = [
        od.remesh.refine_region_to_density(vertices_wp, faces_wp, region_wp, alpha=alpha)[0].size
        - n_vertices
        for alpha in (1.0, math.sqrt(2.0), 2.0)
    ]
    assert inserted[0] == 0
    assert inserted[0] < inserted[1] < inserted[2]


def test_refine_region_to_density_whole_mesh_region_terminates(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: the whole mesh as the region still terminates.

    The empty region, the identity, is pinned by
    [`test_refiners_return_buffers_independent_of_their_input`].
    """
    vertices_wp, faces_wp, region_wp = _filled_rim(saddle_graded)

    # No surrounding mesh at all: the scale attribute falls back to the whole mesh's edges, which
    # must still converge rather than divide by a zero scale for ever.
    all_wp = wp.ones(region_wp.size, dtype=wp.bool, device=region_wp.device)
    _whole_v, whole_f, _whole_r = od.remesh.refine_region_to_density(vertices_wp, faces_wp, all_wp)
    assert whole_f.size >= faces_wp.size


def test_refine_region_to_density_scale_attribute_is_reproducible(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: under the deterministic setting the scale attribute repeats bit for bit.

    The attribute is the per-vertex sum of surrounding edge lengths that the density criterion
    thresholds, so a sum in arrival order could move a split decision between runs; the exact
    ``float64`` sum takes the same bits in any commit order. The setting's two forms agree at the
    module tolerance, so the on branch is not a different attribute.
    """
    vertices_wp, faces_wp, region_wp = _filled_rim(saddle_graded)

    def attribute() -> list[np.ndarray]:
        total, valence = od.remesh._vertex_scale_attribute(vertices_wp, faces_wp, region_wp)
        return [total.numpy(), valence.numpy()]

    with od.config.deterministic(True):
        first = attribute()
        for again in (attribute(), attribute()):
            assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    with od.config.deterministic(False):
        arrival = attribute()
    assert np.ptp(first[0]) > 1e-3
    assert all(np.allclose(a, b, rtol=1e-5, atol=1e-5) for a, b in zip(first, arrival, strict=True))


def _no_region(faces: wp.array[wp.int32]) -> wp.array[wp.bool]:
    return wp.zeros(0, dtype=wp.bool, device=faces.device)


# (name, callable) pairs; each callable takes (vertices, faces) and returns the arrays that must
# come back empty: every array an operator returns, except where a test only ever pinned its faces
# (``isotropic_remesh`` and the two region refiners).
_REMESH_EMPTY_MESH_CASES = [
    ("isotropic_remesh", lambda v, f: (od.remesh.isotropic_remesh(v, f)[1],)),
    ("cluster_decimate", lambda v, f: od.remesh.cluster_decimate(v, f)),
    ("quadric_decimate", lambda v, f: od.remesh.quadric_decimate(v, f, target_faces=0)),
    ("flip_to_delaunay", lambda v, f: (od.remesh.flip_to_delaunay(v, f),)),
    ("flip_by_objective", lambda v, f: (od.remesh.flip_by_objective(v, f),)),
    ("subdivide", lambda v, f: od.remesh.subdivide(v, f)),
    ("subdivide_loop", lambda v, f: od.remesh.subdivide_loop(v, f)),
    ("subdivide_to_size", lambda v, f: od.remesh.subdivide_to_size(v, f, 1.0)),
    (
        "subdivide_region_to_size",
        lambda v, f: (od.remesh.subdivide_region_to_size(v, f, _no_region(f), max_edge=0.1)[1],),
    ),
    (
        "refine_region_to_density",
        lambda v, f: (od.remesh.refine_region_to_density(v, f, _no_region(f))[1],),
    ),
]


@pytest.mark.parametrize(
    "remesh_fn",
    [case[1] for case in _REMESH_EMPTY_MESH_CASES],
    ids=[case[0] for case in _REMESH_EMPTY_MESH_CASES],
)
def test_remesh_empty_mesh_is_a_noop(
    device: str,
    remesh_fn: Callable[[wp.array[wp.vec3], wp.array[wp.int32]], tuple[wp.array[wp.int32], ...]],
) -> None:
    """Not a library comparison: every operator returns an all-empty result on an empty mesh."""
    vertices_wp = warp_empty(0, wp.vec3, device)
    faces_wp = warp_empty(0, wp.int32, device)
    for result_wp in remesh_fn(vertices_wp, faces_wp):
        assert result_wp.size == 0


# (name, callable) pairs; each callable takes (vertices, faces, region) and calls the operator
# with that region. flip_to_delaunay and flip_by_objective share the guard via _flip_setup;
# refine_region_to_density has its own but raises the identical message -- verified directly
# against all three on the same icosphere(1) + 2-element region before merging.
_REMESH_REJECTS_MISMATCHED_REGION_CASES = [
    ("flip_to_delaunay", lambda v, f, r: od.remesh.flip_to_delaunay(v, f, region=r)),
    ("flip_by_objective", lambda v, f, r: od.remesh.flip_by_objective(v, f, region=r)),
    (
        "refine_region_to_density",
        lambda v, f, r: od.remesh.refine_region_to_density(v, f, region=r),
    ),
    ("subdivide_region_to_size", lambda v, f, r: od.remesh.subdivide_region_to_size(v, f, r, 0.1)),
]


@pytest.mark.parametrize(
    "remesh_fn",
    [case[1] for case in _REMESH_REJECTS_MISMATCHED_REGION_CASES],
    ids=[case[0] for case in _REMESH_REJECTS_MISMATCHED_REGION_CASES],
)
def test_remesh_rejects_a_mismatched_region(
    device: str,
    remesh_fn: Callable[[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]], object],
) -> None:
    """Not a library comparison: the documented ``ValueError`` on a wrong-length ``region``."""
    _sphere_tm, vertices_wp, faces_wp = _icosphere_wp(device, subdivisions=1)
    with pytest.raises(ValueError, match="region must have length"):
        remesh_fn(vertices_wp, faces_wp, wp.zeros(2, dtype=wp.bool, device=device))


@pytest.mark.parametrize(
    "entry_point", ["subdivide_to_size", "subdivide_region_to_size", "refine_region_to_density"]
)
def test_refiners_return_buffers_independent_of_their_input(
    entry_point: str, saddle_graded: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Not a library comparison: no reference exposes a buffer-aliasing contract.

    All three refiners bind ``current_vertices = vertices`` and can leave their pass loop before
    ever replacing it, so the "nothing needed splitting" path used to hand the caller its own
    arrays straight back — ``refine_region_to_density`` did it for the region mask too. The module
    documents independent buffers (``subdivide``'s guard says so in as many words), so the check
    that bites is *writing into the result and finding the input untouched*, which a no-op test
    comparing values cannot make: an alias compares equal. The value comparison is asserted first,
    so this is also where each refiner's no-op result is pinned.
    """
    vertices_src, faces_src, region_wp = _filled_rim(saddle_graded)
    # Clone off the session fixture first, so a regression corrupts this test's own buffers rather
    # than every later test that shares the fixture.
    vertices_wp = wp.clone(vertices_src)
    faces_wp = wp.clone(faces_src)
    empty_wp = wp.zeros(region_wp.size, dtype=wp.bool, device=region_wp.device)
    vertices_before = vertices_wp.numpy().copy()
    faces_before = faces_wp.numpy().copy()

    new_region_wp = None
    if entry_point == "subdivide_to_size":
        beyond_longest = 10.0 * float(np.ptp(vertices_before, axis=0).max())
        new_vertices_wp, new_faces_wp = od.remesh.subdivide_to_size(
            vertices_wp, faces_wp, beyond_longest
        )
    elif entry_point == "subdivide_region_to_size":
        new_vertices_wp, new_faces_wp, new_region_wp = od.remesh.subdivide_region_to_size(
            vertices_wp, faces_wp, empty_wp, max_edge=0.01, delaunay=False
        )
    else:
        new_vertices_wp, new_faces_wp, new_region_wp = od.remesh.refine_region_to_density(
            vertices_wp, faces_wp, empty_wp
        )

    # The no-op path is the one under test, so confirm it was taken before reading anything into
    # the independence check below.
    assert np.array_equal(new_vertices_wp.numpy(), vertices_before)
    assert np.array_equal(new_faces_wp.numpy(), faces_before)

    new_vertices_wp.fill_(wp.vec3(1.0e3, 1.0e3, 1.0e3))
    new_faces_wp.fill_(-7)
    if new_region_wp is not None:
        new_region_wp.fill_(True)

    assert np.array_equal(vertices_wp.numpy(), vertices_before)
    assert np.array_equal(faces_wp.numpy(), faces_before)
    if new_region_wp is not None:
        assert not np.any(empty_wp.numpy())


# ---------------------------------------------------------------------------
# split_edges
# ---------------------------------------------------------------------------


@pytest.mark.parity(
    "split_edges",
    "igl",
    "open3d",
    benchmarked=False,
    reason="both are timed already, and not here: open3d's subdivide_midpoint carries the row in "
    "the subdivide group and a second one would double-count it, while igl.upsample is absent from "
    "benchmarks/ outright because it corrupts the process heap on the scan meshes -- the reason it "
    "is kept to a small fixture here.",
)
def test_split_edges_all_matches_igl_and_open3d(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A (``od.equality.meshes_allclose``): splitting every edge is the regular subdivision.

    That is the operation both ``igl.upsample`` and open3d's ``subdivide_midpoint(1)`` perform.

    Both insert one vertex per edge at its midpoint and retriangulate each face into four, which is
    exactly ``split_edges`` with an all-``True`` mask.

    The comparison is up to numbering
    ([`_assert_same_mesh_under_vertex_match`][tests.test_remesh._assert_same_mesh_under_vertex_match]),
    because the three libraries number the inserted midpoints in three different orders: a
    one-to-one vertex match (measured max distance 5.4e-08 against both, i.e. ordito's float32
    storage), then every child face compared row for row with its winding.

    ``igl.upsample`` is kept to a small fixture: it corrupts the heap on the scan meshes and
    SIGSEGVs on ``bunny``.

    Ordito against ordito on the same call: the output also equals ``subdivide``'s buffer for
    buffer, numbering included, which the up-to-numbering match cannot see. The ``count == 3``
    branch of the emission kernel is only reachable this way, and ``subdivide`` is independently
    tested against trimesh, Open3D, pytorch3d and igl.
    """
    mesh_tm, mesh_wp = sphere_irregular
    n_faces = mesh_wp.indices.size // 3
    split_vertices_wp, split_faces_wp = _split_every_edge(mesh_wp)
    split_np = split_vertices_wp.numpy().astype(np.float64)

    fine_vertices_wp, fine_faces_wp = od.remesh.subdivide(mesh_wp.points, mesh_wp.indices)
    assert np.array_equal(split_faces_wp.numpy(), fine_faces_wp.numpy())
    assert np.allclose(split_vertices_wp.numpy(), fine_vertices_wp.numpy())

    vertices_igl, faces_upsampled_igl = map(
        np.asarray,
        igl.upsample(np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64), faces_igl(mesh_tm)),
    )
    mesh_o3d = trimesh_to_open3d(mesh_tm).subdivide_midpoint(number_of_iterations=1)
    vertices_o3d = np.asarray(mesh_o3d.vertices)

    # Counts first: a bijection over the wrong number of points is not a comparison.
    assert split_faces_wp.size // 3 == 4 * n_faces
    assert vertices_igl.shape[0] == len(split_np)
    assert vertices_o3d.shape[0] == len(split_np)
    assert np.asarray(faces_upsampled_igl).shape[0] == 4 * n_faces
    assert np.asarray(mesh_o3d.triangles).shape[0] == 4 * n_faces

    for reference_vertices, reference_faces in (
        (vertices_igl, faces_upsampled_igl),
        (vertices_o3d, np.asarray(mesh_o3d.triangles)),
    ):
        _assert_same_mesh_under_vertex_match(
            split_vertices_wp, split_faces_wp, reference_vertices, reference_faces, 1e-5
        )


def test_split_edges_honours_caller_supplied_positions(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    ``split_positions`` puts the new vertex where the caller asks, not at the midpoint.

    This is the parameter ``split_mesh_with_plane`` depends on, so the test pins the *indexing*
    contract too: positions are ordered by the exclusive scan of the mask, i.e. ascending
    unique-edge index among the flagged edges.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    device = mesh_wp.indices.device
    unique_edges, inverse = od.edges.edges_unique(mesh_wp.indices)
    edges_np = unique_edges.numpy()
    points_np = mesh_wp.points.numpy().astype(np.float64)

    # Flag three edges and place each new vertex at 1/4 along, which no midpoint could match.
    chosen = np.array([1, 5, 9])
    mask_np = np.zeros(len(edges_np), dtype=bool)
    mask_np[chosen] = True
    quarter_np = 0.75 * points_np[edges_np[chosen, 0]] + 0.25 * points_np[edges_np[chosen, 1]]
    mask_wp = wp.array(np.ascontiguousarray(mask_np), dtype=wp.bool, device=device)
    positions_wp = points_to_warp(quarter_np, device)

    split_v, split_f = od.remesh.split_edges(
        mesh_wp.points,
        mesh_wp.indices,
        mask_wp,
        positions_wp,
        unique_edges=unique_edges,
        inverse=inverse,
    )
    inserted = split_v.numpy().astype(np.float64)[mesh_wp.points.size :]
    assert inserted.shape[0] == 3
    # Ascending edge order, element-wise: the documented slot assignment.
    assert np.allclose(inserted, quarter_np, atol=1e-6)
    # Each flagged edge cut one face into two, and the faces are still valid.
    assert split_f.size // 3 > mesh_wp.indices.size // 3
    assert od.validation.is_edge_manifold(split_f, allow_boundary_edges=False)


def test_split_edges_is_crack_free_for_an_arbitrary_mask(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """Not a library comparison: an arbitrary edge subset still leaves a closed, manifold mesh."""
    mesh_tm, mesh_wp = sphere_irregular
    device = mesh_wp.indices.device
    unique_edges, inverse = od.edges.edges_unique(mesh_wp.indices)
    rng = np.random.default_rng(20260811)
    mask_np = rng.random(int(unique_edges.shape[0])) < 0.5
    mask_wp = wp.array(np.ascontiguousarray(mask_np), dtype=wp.bool, device=device)

    split_v, split_f = od.remesh.split_edges(
        mesh_wp.points, mesh_wp.indices, mask_wp, unique_edges=unique_edges, inverse=inverse
    )
    assert int(mask_np.sum()) > 0  # anti-vacuity
    assert split_v.size == mesh_wp.points.size + int(mask_np.sum())
    assert od.validation.is_edge_manifold(split_f, allow_boundary_edges=False)
    assert np.isclose(warp_to_trimesh(split_v, split_f).area, mesh_tm.area, rtol=1e-5)


def test_split_edges_reports_provenance(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: the provenance describes the mesh the split returned.

    Every input face appears four times under a 1-to-4 split, carrying the input positions
    through the provenance reproduces the output's (the midpoints by their two endpoints), and a
    per-face label follows its face. A partial split with chosen positions at a quarter of each
    edge is carried at its parameter, not the midpoint.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    device = mesh_wp.indices.device
    n_faces = mesh_wp.indices.size // 3

    split_v, faces_wp, provenance = _split_every_edge(mesh_wp, return_provenance=True)
    face_index_np = provenance.face_index.numpy()
    assert face_index_np.size == faces_wp.size // 3
    assert np.array_equal(np.bincount(face_index_np, minlength=n_faces), np.full(n_faces, 4))
    carried_np = provenance.vertex_values(mesh_wp.points).numpy()
    assert np.allclose(carried_np, split_v.numpy(), rtol=1e-6, atol=1e-6)
    labels_np = (np.arange(n_faces) % 2).astype(np.int32)
    labels_wp = wp.array(labels_np, dtype=wp.int32, device=device)
    assert np.array_equal(provenance.face_values(labels_wp).numpy(), labels_np[face_index_np])

    unique_edges, inverse = od.edges.edges_unique(mesh_wp.indices)
    mask_np = np.arange(int(unique_edges.shape[0])) % 3 == 0
    edges_np = unique_edges.numpy()[mask_np]
    points_np = mesh_wp.points.numpy()
    quarter_np = 0.75 * points_np[edges_np[:, 0]] + 0.25 * points_np[edges_np[:, 1]]
    quarter_v, _quarter_f, quarter = od.remesh.split_edges(
        mesh_wp.points,
        mesh_wp.indices,
        wp.array(mask_np, dtype=wp.bool, device=device),
        wp.array(quarter_np, dtype=wp.vec3, device=device),
        unique_edges=unique_edges,
        inverse=inverse,
        return_provenance=True,
    )
    carried_np = quarter.vertex_values(mesh_wp.points).numpy()
    assert np.allclose(carried_np, quarter_v.numpy(), rtol=1e-5, atol=1e-5)


def test_split_edges_empty_mask_is_a_copy(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: buffer ownership is ordito's contract, not a reference's.

    With nothing flagged the mesh comes back unchanged, as fresh buffers, and the provenance is the
    identity.

    **Bug class excluded:** a caller writing into the returned faces destroying its own input.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    device = mesh_wp.indices.device
    unique_edges, inverse = od.edges.edges_unique(mesh_wp.indices)
    nothing = wp.zeros(int(unique_edges.shape[0]), dtype=wp.bool, device=device)
    n_faces = mesh_wp.indices.size // 3

    split_v, split_f, provenance = od.remesh.split_edges(
        mesh_wp.points,
        mesh_wp.indices,
        nothing,
        unique_edges=unique_edges,
        inverse=inverse,
        return_provenance=True,
    )
    assert np.array_equal(split_f.numpy(), mesh_wp.indices.numpy())
    assert np.allclose(split_v.numpy(), mesh_wp.points.numpy())
    assert np.array_equal(provenance.face_index.numpy(), np.arange(n_faces))
    assert np.array_equal(provenance.vertex_index.numpy(), np.arange(mesh_wp.points.size))
    assert split_f.ptr != mesh_wp.indices.ptr


def test_split_edges_validation(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    _mesh_tm, mesh_wp = sphere_irregular
    device = mesh_wp.indices.device
    unique_edges, inverse = od.edges.edges_unique(mesh_wp.indices)
    n_edges = int(unique_edges.shape[0])
    full_mask = wp.full(n_edges, True, dtype=wp.bool, device=device)

    with pytest.raises(ValueError, match="one entry per unique edge"):
        od.remesh.split_edges(
            mesh_wp.points,
            mesh_wp.indices,
            wp.full(n_edges + 1, True, dtype=wp.bool, device=device),
            unique_edges=unique_edges,
            inverse=inverse,
        )
    with pytest.raises(ValueError, match="one entry per flagged edge"):
        od.remesh.split_edges(
            mesh_wp.points,
            mesh_wp.indices,
            full_mask,
            wp.zeros(n_edges - 1, dtype=wp.vec3, device=device),
            unique_edges=unique_edges,
            inverse=inverse,
        )


def _split_every_edge(mesh_wp: wp.Mesh, **kwargs: Any) -> tuple[Any, ...]:
    """Run ``split_edges`` with every unique edge flagged, forwarding its keywords."""
    unique_edges, inverse = od.edges.edges_unique(mesh_wp.indices)
    every_edge = wp.full(
        int(unique_edges.shape[0]), True, dtype=wp.bool, device=mesh_wp.indices.device
    )
    return od.remesh.split_edges(
        mesh_wp.points,
        mesh_wp.indices,
        every_edge,
        unique_edges=unique_edges,
        inverse=inverse,
        **kwargs,
    )


@pytest.mark.parity("simplify", "manifold3d")
@pytest.mark.parametrize(
    ("shape", "tolerance"),
    [
        ("subdivided_box", 0.0),
        ("sphere", 0.02),
        ("sphere", 0.05),
        ("sphere_irregular", 0.0),
        ("fine_sphere", 0.005),
        ("rough_sphere", 0.1),
        ("rough_sphere", 2.0),
        ("thin_ring", 0.02),
    ],
)
def test_simplify_matches_manifold3d(
    request: pytest.FixtureRequest, device: str, shape: str, tolerance: float
) -> None:
    """
    ``simplify`` is Manifold's ``Manifold.simplify``, array for array.

    Class A. A subdivided box collapses to its twelve triangles at the mesh's own precision; an
    icosphere loses the vertices whose collapse moves its surface less than the tolerance (at
    ``0.01`` Manifold v4.0.0 keeps all 642, at ``0.02`` 302); ``sphere_irregular``'s needles stay
    where nothing is collinear. The ``fine`` and ``rough`` meshes are past the size where CUDA edits
    side by side: the rough spheres' collapses pinch the surface and split vertices, and the thin
    ring's costs tie around it, so its edits run in index order.
    """
    if shape == "subdivided_box":
        mesh_tm = tm.creation.box(bounds=[[0, 0, 0], [1, 1, 1]]).subdivide().subdivide()
    elif shape == "sphere":
        mesh_tm = float32_trimesh(tm.creation.icosphere(subdivisions=3))
    elif shape in ("fine_sphere", "rough_sphere"):
        mesh_tm = tm.creation.icosphere(subdivisions=5)
        if shape == "rough_sphere":
            rng = np.random.default_rng(0)
            mesh_tm.vertices *= 1.0 + 0.02 * rng.standard_normal((len(mesh_tm.vertices), 1))
        mesh_tm = float32_trimesh(mesh_tm)
    elif shape == "thin_ring":
        mesh_tm = float32_trimesh(tm.creation.torus(1.0, 0.02, 200, 20))
    else:
        mesh_tm = float32_trimesh(request.getfixturevalue("sphere_irregular")[0])
    result_m3 = trimesh_to_manifold3d(mesh_tm).simplify(tolerance)
    if shape != "sphere_irregular":
        assert result_m3.num_vert() < len(mesh_tm.vertices)
    assert_same_as_manifold3d(
        od.remesh.simplify(*numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device), tolerance),
        result_m3,
    )


def _refine_mesh_tm(request: pytest.FixtureRequest, shape: str) -> tm.Trimesh:
    """Return a refinement case's mesh: a box, a long cylinder or ``sphere_irregular``."""
    if shape == "box":
        return tm.creation.box(bounds=[[0, 0, 0], [1, 1, 1]])
    if shape == "cylinder":
        return float32_trimesh(tm.creation.cylinder(radius=0.3, height=3.0, sections=12))
    return float32_trimesh(request.getfixturevalue("sphere_irregular")[0])


_SMOOTH_SHAPES = ["box", "cylinder", "sphere_irregular", "box_minus_ball"]


def _smooth_mesh_tm(request: pytest.FixtureRequest, shape: str) -> tm.Trimesh:
    """Return a smoothing case: quads, flat caps, needles, a smooth torus or a CSG result."""
    if shape == "torus":
        return float32_trimesh(tm.creation.torus(1.0, 0.3, 16, 8))
    if shape == "plate_and_boss":
        plate_m3 = m3.Manifold.cube((2.0, 1.2, 0.4), center=True)
        boss_m3 = m3.Manifold.cylinder(0.9, 0.45, quality=10).translate((0.4, 0.0, 0.0))
        return manifold3d_to_trimesh(plate_m3 + boss_m3)
    if shape == "box_minus_ball":
        ball_tm = float32_trimesh(tm.creation.icosphere(subdivisions=2, radius=0.7))
        return manifold3d_to_trimesh(
            trimesh_to_manifold3d(tm.creation.box(bounds=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]))
            - trimesh_to_manifold3d(ball_tm)
        )
    return _refine_mesh_tm(request, shape)


_SMOOTH_CASES = [
    (shape, mode, angle)
    for shape in _SMOOTH_SHAPES
    for mode, angle in [("n", 52.5), ("n", 30.0), ("length", 40.0)]
] + [
    ("sphere_irregular", "tolerance", 30.0),
    ("box_minus_ball", "tolerance", 52.5),
    ("torus", "tolerance", 52.5),
    ("plate_and_boss", "tolerance", 52.5),
]
# A tolerance fraction of the extent other than 1 %: the plate's long thin faces split as obtuse
# triangles whose base share exceeds their short side, where Manifold's partition height takes
# ``std::max(1., NaN)`` (ordito raised a math domain error there until 0.5.0).
_SMOOTH_TOLERANCE = {"plate_and_boss": 0.0025}


def _without_properties(solid_m3: m3.Manifold) -> m3.Manifold:
    """Return ``solid_m3`` with its normal properties dropped, its geometry and order kept."""
    return solid_m3.set_properties(0, lambda _position, _old: [])


@pytest.mark.parity("subdivide_smooth", "manifold3d")
@pytest.mark.parametrize(("shape", "mode", "min_sharp_angle"), _SMOOTH_CASES)
def test_subdivide_smooth_matches_manifold3d(
    request: pytest.FixtureRequest, device: str, shape: str, mode: str, min_sharp_angle: float
) -> None:
    """
    ``subdivide_smooth`` is Manifold's smoothing by normals then its refinement, array for array.

    Class A: ``calculate_normals(min_sharp_angle).smooth_by_normals()``, then ``refine`` (``n``),
    ``refine_to_length`` (``length``) or ``refine_to_tolerance`` (``tolerance``), its normal
    properties dropped before ``to_mesh()`` so it lists its vertices in its own order, as ordito
    does, rather than once per normal. The box smooths its faces as quads, the cylinder keeps its
    rims creased, ``sphere_irregular``'s needles take the Bezier patches' degenerate branches, and
    the box less a ball holds flat faces, sharp creases and a curved cavity at once. The plate
    with a ten-sided boss refines long thin faces through the partition's obtuse branch.
    """
    mesh_tm = _smooth_mesh_tm(request, shape)
    extent = float(np.ptp(mesh_tm.vertices, axis=0).max())
    smoothed_m3 = trimesh_to_manifold3d(mesh_tm).calculate_normals(min_sharp_angle)
    smoothed_m3 = smoothed_m3.smooth_by_normals()
    vertices, faces = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    if mode == "n":
        result_m3 = smoothed_m3.refine(3)
        result = od.remesh.subdivide_smooth(vertices, faces, 3, min_sharp_angle=min_sharp_angle)
    elif mode == "length":
        result_m3 = smoothed_m3.refine_to_length(0.15 * extent)
        result = od.remesh.subdivide_smooth(
            vertices, faces, length=0.15 * extent, min_sharp_angle=min_sharp_angle
        )
    else:
        tolerance = _SMOOTH_TOLERANCE.get(shape, 0.01) * extent
        result_m3 = smoothed_m3.refine_to_tolerance(tolerance)
        result = od.remesh.subdivide_smooth(
            vertices, faces, tolerance=tolerance, min_sharp_angle=min_sharp_angle
        )
    assert result_m3.num_vert() > len(mesh_tm.vertices)
    assert_same_as_manifold3d(result, _without_properties(result_m3))


@pytest.mark.parametrize("costs_from", ["ties", "distinct", "one_direction"])
@pytest.mark.parametrize("rounds", [1, None])
def test_pair_quads_matches_the_greedy_pass(
    device: str, costs_from: str, rounds: int | None
) -> None:
    """
    Quads paired in rounds over every face are the ones the serial pass marks in cost order.

    Ordito against ordito: ``mark_quads`` is the pass Manifold makes, compared with manifold3d
    through ``subdivide_smooth``. Costs with many ties exercise the tie's order, distinct ones the
    rounds' waiting, and costs rising along the faces a chain that outlasts the rounds. One round
    alone leaves faces waiting for the serial pass to finish.
    """
    _, faces = od.creation.icosphere(3, device=device)
    faces_np = faces.numpy()
    twins = od.halfedge.halfedge_twins(faces)
    n_h = faces.size
    corners_np = faces_np.reshape(-1, 3)
    forward = (corners_np < np.roll(corners_np, -1, axis=1)).reshape(-1)
    rng = np.random.default_rng(7)
    costs_np = {
        "ties": rng.integers(0, 4, n_h).astype(np.float64),
        "distinct": rng.random(n_h),
        "one_direction": np.arange(n_h, dtype=np.float64),
    }[costs_from]
    candidate = forward & (rng.random(n_h) < 0.9)
    costs_np = np.where(candidate, costs_np, -1.0)
    costs = wp.array(costs_np, dtype=wp.float64, device=device)
    candidates = np.flatnonzero(candidate)
    order = candidates[np.argsort(costs_np[candidates], kind="stable")]

    def finish(tangents: wp.array[wp.vec4d]) -> np.ndarray:
        wp.launch(
            kernel_remesh.mark_quads,
            dim=1,
            inputs=[wp.array(order.astype(np.int32), dtype=wp.int32, device=device), twins],
            outputs=[tangents],
            device=device,
        )
        return tangents.numpy()

    serial = finish(wp.zeros(n_h, dtype=wp.vec4d, device=device))
    marked = np.any(serial != 0.0, axis=1)
    assert 0 < marked.sum() < n_h
    tangents = wp.zeros(n_h, dtype=wp.vec4d, device=device)
    if rounds is None:
        finished = od.remesh._pair_quads(faces, twins, costs, tangents)
        paired_np = tangents.numpy() if finished else finish(tangents)
    else:
        paired = wp.zeros(n_h // 3, dtype=wp.int32, device=device)
        waiting = wp.zeros(1, dtype=wp.int32, device=device)
        wp.launch(
            kernel_remesh.pair_quads,
            dim=n_h // 3,
            inputs=[faces, twins, costs, 1, paired, tangents],
            outputs=[waiting],
            device=device,
        )
        assert waiting.numpy()[0] == 1
        assert 0 < np.any(tangents.numpy() != 0.0, axis=1).sum() < marked.sum()
        paired_np = finish(tangents)
    assert np.array_equal(paired_np, serial)


def test_subdivide_smooth_takes_exactly_one_refinement(device: str) -> None:
    """
    None or two of ``n``, ``length``, ``tolerance`` raise, and so does ``n`` below one.

    Not a library comparison: guards.
    """
    box_tm = tm.creation.box(bounds=[[0, 0, 0], [1, 1, 1]])
    vertices, faces = numpy_to_warp(box_tm.vertices, box_tm.faces, device)
    with pytest.raises(ValueError, match="exactly one"):
        od.remesh.subdivide_smooth(vertices, faces)
    with pytest.raises(ValueError, match="exactly one"):
        od.remesh.subdivide_smooth(vertices, faces, 2, length=0.1)
    with pytest.raises(ValueError, match="must be finite and nonzero"):
        od.remesh.subdivide_smooth(vertices, faces, tolerance=0.0)
    with pytest.raises(ValueError, match="n must be at least 1"):
        od.remesh.subdivide_smooth(vertices, faces, 0)


def test_subdivide_smooth_rejects_a_refinement_too_large_for_int32(device: str) -> None:
    """
    A refinement whose triangles ``int32`` cannot number raises before it is built.

    Not a library comparison: Manifold returns an empty result with ``ResultTooLarge`` there. A
    millionth of the box's edge splits each edge a million times, about ``10**12`` triangles a
    face; a hundredth stays far below the bound.
    """
    box_tm = tm.creation.box(bounds=[[0, 0, 0], [1, 1, 1]])
    vertices, faces = numpy_to_warp(box_tm.vertices, box_tm.faces, device)
    with pytest.raises(ValueError, match="too many triangles"):
        od.remesh.subdivide_smooth(vertices, faces, length=1e-6)
    _, refined = od.remesh.subdivide_smooth(vertices, faces, length=0.01)
    assert refined.size > faces.size
