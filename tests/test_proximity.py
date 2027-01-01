"""
Regression tests for ``ordito.proximity`` mesh-query APIs.

Mesh AABB queries against a brute-force reference; closest-on-mesh tests compare against
``trimesh.proximity.closest_point``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import igl
import manifold3d as m3
import numpy as np
import open3d as o3d
import pymeshlab as ml
import pytest
import pytorch3d.loss as p3d_loss
import pyvista as pv
import trimesh as tm
import trimesh.proximity as tm_proximity
import warp as wp
from meshlib import mrmeshnumpy as mn
from meshlib import mrmeshpy as mm
from scipy.spatial import Delaunay

import ordito as od
import ordito.typing as odt
from ordito import _common, _launch
from ordito.constants import TOLERANCE_MERGE
from ordito.kernels import array as kernel_array
from ordito.kernels import proximity as kernel_proximity
from ordito.kernels.algorithms import ray_winding as kernel_ray_winding
from ordito.kernels.predicates import triangle_triangle_distance_sq, triangles_farther_than
from tests.conversions import (
    mesh_igl,
    meshlib_scalars_to_numpy,
    numpy_to_warp,
    points_to_pytorch3d,
    points_to_pyvista,
    points_to_warp,
    points_to_warp_uv,
    trimesh_to_meshlib,
    trimesh_to_open3d_t,
    trimesh_to_pymeshlab,
    trimesh_to_pytorch3d,
    trimesh_to_pyvista,
    trimesh_to_warp,
    warp_empty,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from typing_extensions import Buffer

_SIGNED_DISTANCE_MESHES = ["sphere_irregular_hollow"]
_SIGNED_DISTANCE_MESHES_TORUS = ["sphere_irregular_hollow", "torus_irregular"]


def _queries_in_bounds_np(mesh_tm: tm.Trimesh, n: int, seed: int) -> np.ndarray:
    """
    Draw ``n`` queries from the mesh's own bounding box, grown 20 %.

    A fixed cube of queries is not usable across fixtures: ``cave_cube`` is a unit box with a
    0.1-wide cavity removed, so its *interior* is a thin shell and 200 points drawn from
    ``[-2, 2]**3`` land outside it every time -- which turns a signed-distance or winding-number
    comparison into a test of the exterior branch alone. Scaling to the fixture puts points on both
    sides of the surface for every mesh in this module, which the non-vacuity asserts then state.
    """
    lower_np, upper_np = mesh_tm.bounds
    margin_np = 0.2 * (upper_np - lower_np)
    return np.random.default_rng(seed).uniform(lower_np - margin_np, upper_np + margin_np, (n, 3))


def _random_queries_np(seed: int = 42, n: int = 200) -> np.ndarray:
    """Draw ``n`` queries uniformly from the cube ``[-2, 2]**3``."""
    return np.random.default_rng(seed).random((n, 3), dtype=np.float64) * 4.0 - 2.0


def _queries_in_box_np(mesh_tm: tm.Trimesh, n: int, seed: int) -> np.ndarray:
    """Draw ``n`` queries uniformly from the mesh's own (ungrown) bounding box."""
    lower_np, upper_np = mesh_tm.bounds
    return lower_np + np.random.default_rng(seed).random((n, 3)) * (upper_np - lower_np)


def _upload(
    mesh_tm: tm.Trimesh, device: wp.DeviceLike
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """Upload a trimesh mesh as ordito's ``(vertices, flat faces)`` pair on ``device``."""
    return numpy_to_warp(
        np.asarray(mesh_tm.vertices), np.asarray(mesh_tm.faces).ravel().astype(np.int32), device
    )


def _meshlib_distance(a_tm: tm.Trimesh, b_tm: tm.Trimesh) -> float:
    """MeshLib's exact minimum distance between two meshes, ``findDistance`` with no transform."""
    result_ml = mm.findDistance(
        mm.MeshPart(trimesh_to_meshlib(a_tm)),
        mm.MeshPart(trimesh_to_meshlib(b_tm)),
        None,  # pyright: ignore[reportArgumentType]  # nullptr is the identity; the stub drops Optional
        float(np.finfo(np.float32).max),
    )
    return float(np.sqrt(result_ml.distSq))


def test_query_mesh_aabb_with_offsets(device: str) -> None:
    rng = np.random.default_rng(11)
    n_faces = 8
    vertices_np = rng.random((n_faces * 3, 3), dtype=np.float32)
    faces_np = np.arange(n_faces * 3, dtype=np.int32).reshape(n_faces, 3)

    lower_np = np.empty((n_faces, 3), dtype=np.float32)
    upper_np = np.empty((n_faces, 3), dtype=np.float32)
    for face_idx in range(n_faces):
        tri = vertices_np[faces_np[face_idx]]
        lower_np[face_idx] = tri.min(axis=0)
        upper_np[face_idx] = tri.max(axis=0)

    query_lower_np = lower_np[:4].copy()
    query_upper_np = upper_np[:4].copy()

    vertices_wp = points_to_warp(vertices_np, device)
    faces_wp = wp.array(np.ascontiguousarray(faces_np.reshape(-1)), dtype=wp.int32, device=device)
    mesh = wp.Mesh(points=vertices_wp, indices=faces_wp)
    query_lower_wp = points_to_warp(query_lower_np, device)
    query_upper_wp = points_to_warp(query_upper_np, device)

    indices_wp, offsets_wp = od.proximity.query_mesh_aabb_with_offsets(
        mesh, query_lower_wp, query_upper_wp, max_hits=16
    )

    indices_np = indices_wp.numpy()
    bounds_np = offsets_wp.numpy()
    assert bounds_np.shape == (query_lower_np.shape[0] + 1,)
    assert bounds_np[0] == 0
    assert bounds_np[-1] == indices_np.size

    for query_idx in range(query_lower_np.shape[0]):
        q_lower = query_lower_np[query_idx]
        q_upper = query_upper_np[query_idx]
        mask_np = np.all(lower_np <= q_upper, axis=1) & np.all(upper_np >= q_lower, axis=1)
        expected_np = np.sort(np.flatnonzero(mask_np).astype(np.int32))
        got_np = np.sort(indices_np[bounds_np[query_idx] : bounds_np[query_idx + 1]])
        assert np.array_equal(got_np, expected_np)


@pytest.mark.parity(
    "query_mesh_aabb_with_offsets",
    "pyvista",
    benchmarked=False,
    reason="find_cells_within_bounds answers one box a call, so a row would time a Python loop "
    "over the 10 000 query boxes rather than VTK's cell locator; the group stays ordito-only.",
)
def test_query_mesh_aabb_with_offsets_matches_pyvista(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A per query: VTK's ``find_cells_within_bounds`` returns the same face set.

    VTK tests each cell's bounding box against the query box, which is the candidate rule
    ``wp.mesh_query_aabb`` applies, so the two sets are equal; within a query the order is each
    traversal's own, so each set is compared sorted. 200 boxes of half-width 0.02-0.15 about
    jittered vertices of ``sphere_irregular``: measured equal on every box, with up to a few
    dozen faces in a box. ``max_hits`` is raised past the largest reference count so no hit is
    dropped. Non-vacuous: boxes with no face, one face and many faces all occur.
    """
    mesh_tm, mesh_wp = sphere_irregular
    rng = np.random.default_rng(3)
    n = 200
    vertices_np = np.asarray(mesh_tm.vertices)
    centres_np = vertices_np[rng.integers(0, vertices_np.shape[0], n)] + rng.normal(
        scale=0.1, size=(n, 3)
    )
    half_np = rng.uniform(0.02, 0.15, (n, 1))
    lower_np, upper_np = centres_np - half_np, centres_np + half_np

    mesh_pv = trimesh_to_pyvista(mesh_tm)
    cells_pv = [
        np.sort(
            np.asarray(
                mesh_pv.find_cells_within_bounds(
                    pv.BoundsTuple(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
                )
            )
        )
        for lo, hi in zip(lower_np.tolist(), upper_np.tolist(), strict=True)
    ]
    counts_pv = np.array([cells.size for cells in cells_pv])
    assert (counts_pv == 0).any()
    assert (counts_pv == 1).any() or (counts_pv == 2).any()
    assert counts_pv.max() >= 10
    max_hits = int(counts_pv.max()) + 1

    candidates_wp, offsets_wp = od.proximity.query_mesh_aabb_with_offsets(
        mesh_wp,
        points_to_warp(lower_np, mesh_wp.device),
        points_to_warp(upper_np, mesh_wp.device),
        max_hits=max_hits,
    )
    candidates_np, offsets_np = candidates_wp.numpy(), offsets_wp.numpy()
    for query, cells in enumerate(cells_pv):
        ours_np = np.sort(candidates_np[offsets_np[query] : offsets_np[query + 1]])
        assert np.array_equal(ours_np, cells)


def test_query_mesh_aabb_with_offsets_guards_empty_and_miss(device: str) -> None:
    """
    Not a library comparison: the two ``ValueError`` guards, no query, and boxes that hit nothing.

    No query returns no candidate and ``[0]`` offsets; queries far from the mesh return no
    candidate and all-zero offsets, while a box around the mesh is asserted to hit, so the empty
    answer is the query's and not the mesh's.
    """
    vertices_wp = points_to_warp(np.eye(3, dtype=np.float32), device)
    mesh = wp.Mesh(points=vertices_wp, indices=wp.array([0, 1, 2], dtype=wp.int32, device=device))
    near_wp = points_to_warp(np.zeros((2, 3), dtype=np.float32), device)
    far_wp = points_to_warp(np.full((2, 3), 10.0, dtype=np.float32), device)
    beyond_wp = points_to_warp(np.full((3, 3), 11.0, dtype=np.float32), device)
    with pytest.raises(ValueError, match="same length"):
        od.proximity.query_mesh_aabb_with_offsets(mesh, near_wp, beyond_wp)
    with pytest.raises(ValueError, match="max_hits must be >= 1"):
        od.proximity.query_mesh_aabb_with_offsets(mesh, near_wp, far_wp, max_hits=0)
    empty_wp = warp_empty(0, wp.vec3, device)
    candidates_wp, offsets_wp = od.proximity.query_mesh_aabb_with_offsets(mesh, empty_wp, empty_wp)
    assert (candidates_wp.size, offsets_wp.list()) == (0, [0])
    candidates_wp, offsets_wp = od.proximity.query_mesh_aabb_with_offsets(
        mesh, far_wp, odt.as_dense(beyond_wp[:2])
    )
    assert (candidates_wp.size, offsets_wp.list()) == (0, [0, 0, 0])
    candidates_wp, offsets_wp = od.proximity.query_mesh_aabb_with_offsets(mesh, near_wp, far_wp)
    assert (candidates_wp.list(), offsets_wp.list()) == ([0, 0], [0, 1, 2])


def test_large_tree_searches_match_the_ordinary_ones(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: the lanes and the order of a large tree's searches change no answer.

    Past ``_launch.LARGE_TREE_ITEMS`` items scattered nearest searches take a Hilbert order and
    more threads each (CUDA). With the gates dropped every search below must return what it returns
    with them, bit for bit; a wrong lane mapping leaves rows unwritten.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    points_wp = points_to_warp(_random_queries_np(), mesh_wp.device)

    def answers() -> list[np.ndarray]:
        closest = od.proximity.closest_point_on_mesh(vertices_wp, faces_wp, points_wp)
        nearest = od.neighbors.query_nearest(vertices_wp, points_wp, k=1, backend="bvh")
        return [
            *(array.numpy() for array in closest),
            *(array.numpy() for array in nearest),
            od.proximity.normals_at_closest_faces(mesh_wp, points_wp).numpy(),
            od.proximity.signed_distance_on_mesh(vertices_wp, faces_wp, points_wp).numpy(),
            *(array.numpy() for array in od.neighbors.mutual_nearest(vertices_wp, points_wp)),
            np.asarray(float(od.metrics.chamfer_points_to_points(vertices_wp, points_wp))),
            np.asarray(float(od.metrics.chamfer_points_to_mesh(points_wp, vertices_wp, faces_wp))),
        ]

    ordinary = answers()
    order, spread = _common.search_order_and_spread(points_wp, 1 << 24)
    assert (order, spread) == (None, 0)
    monkeypatch.setattr(_launch, "LARGE_TREE_ITEMS", 1)
    monkeypatch.setattr(_launch, "LARGE_TREE_ITEMS_PER_THREAD", 1e-6)
    monkeypatch.setattr(_launch, "LARGE_TREE_MIN_WALKS", 1)
    monkeypatch.setattr(_common, "SEARCH_ORDER_LONG_FRACTION", 0.0)
    order, spread = _common.search_order_and_spread(points_wp, 1 << 24)
    assert (order is not None, spread > 0) == (wp.get_device(mesh_wp.device).is_cuda,) * 2
    for ordinary_np, large_np in zip(ordinary, answers(), strict=True):
        assert np.array_equal(ordinary_np, large_np)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parity("closest_point_on_mesh", "meshlib", "pyvista", "trimesh", "igl", "open3d")
def test_closest_point_on_mesh_matches_references(
    request: pytest.FixtureRequest, mesh_name: str, ordered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    200 random queries against trimesh, libigl, open3d, MeshLib and pyvista: distance and point.

    **Class A on the distance and the point against all three.** Measured on both devices, the
    point agrees to at most **3.1e-07** with every reference on both fixtures (trimesh and pyvista
    are float64-exact and agree with each other to 4e-16; MeshLib's float32 projection to 3.0e-07)
    and the distance to **2.6e-07** -- the ``float32`` floor, so the shared ``1e-5`` holds with a
    30x margin. An earlier 6e-4 point tolerance on ``saddle_graded`` recorded a CPU-side needle
    error of ``mesh_query_point_no_sign`` that no longer reproduces on Warp 1.20; re-measure before
    loosening it again.

    **The MeshLib face index is a tie-break gauge.** ``findProjection`` returns a
    ``MeshProjectionResult`` carrying the squared distance, the projected point and the ``FaceId``
    it landed on -- the only reference in this module that reports all three. It is per query, so
    this loops on the MeshLib side and batches on ordito's; the benchmark rows do the same, which is
    why the row prices a Python loop and says so. The face index differs on **39 %** of 200 random
    queries, and every one of those is a genuine tie: the two faces always share at least one corner
    (57 of 78 share two, i.e. an edge) and the distances differ by at most 1.2e-07. So the assert is
    not "the same face" -- which would be wrong to demand -- but "any disagreement is a tie", which
    is a real constraint a mis-indexed lookup would fail.

    **pyvista's cell index is not comparable.** ``find_closest_cell(...,
    return_closest_point=True)`` walks a ``vtkStaticCellLocator`` and is exact in float64, yet igl
    and pyvista agree on the geometry to 1e-16 and still disagree on the cell for 37% / 42% of
    such queries: for a query far outside a convex mesh the nearest point is a *vertex*, since the
    vertex normal fans exhaust the sphere of directions, so the tie fraction grows with the query
    radius. The index is therefore left to the MeshLib pair, whose ``findProjection`` reports the
    face on ordito's own soup numbering.

    **libigl and open3d, Class A on the distance and the point.**
    ``igl.point_mesh_squared_distance`` is float64-exact like trimesh (measured on CUDA: point
    3.1e-07, distance 2.3e-07); open3d's ``RaycastingScene.compute_closest_points`` is Embree's
    ``float32`` query (point 2.5e-07, distance 2.3e-07) and is compared on the point and the
    distance alone, since its ``primitive_ids`` break equidistant-face ties their own
    way (``reference/reference-libraries.md``).

    ``ordered`` drops the gates of ``_common.search_order``, so the queries (scattered by
    construction) are answered in Hilbert order and written back by index.
    """
    if ordered:
        monkeypatch.setattr(_common, "SEARCH_ORDER_MIN_QUERIES", 0)
        monkeypatch.setattr(_common, "SEARCH_ORDER_LONG_FRACTION", 0.0)
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    points_np = _random_queries_np()
    points_wp = points_to_warp(points_np, mesh_wp.device)
    closest_wp, distances_wp, faces_wp = od.proximity.closest_point_on_mesh(
        mesh_wp.points, mesh_wp.indices, points_wp
    )
    closest_np, distances_np, faces_np = closest_wp.numpy(), distances_wp.numpy(), faces_wp.numpy()

    # trimesh.
    closest_tm, distance_tm, _triangle_id_tm = tm.proximity.closest_point(mesh_tm, points_np)
    assert np.allclose(closest_np, closest_tm, rtol=1e-5, atol=1e-5)
    assert np.allclose(distances_np, distance_tm, rtol=1e-5, atol=1e-5)

    # libigl.
    squared_igl, _faces_igl, closest_igl = igl.point_mesh_squared_distance(
        np.ascontiguousarray(points_np), *mesh_igl(mesh_tm)
    )
    assert np.allclose(closest_np, closest_igl, rtol=1e-5, atol=1e-5)
    assert np.allclose(distances_np, np.sqrt(squared_igl), rtol=1e-5, atol=1e-5)

    # open3d (Embree).
    scene_o3d = o3d.t.geometry.RaycastingScene()
    scene_o3d.add_triangles(trimesh_to_open3d_t(mesh_tm))
    closest_o3d = (
        scene_o3d.compute_closest_points(
            o3d.core.Tensor(np.ascontiguousarray(points_np, dtype=np.float32))  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults
        )["points"]
        .numpy()
        .astype(np.float64)
    )
    assert np.allclose(closest_np, closest_o3d, rtol=1e-5, atol=1e-5)
    assert np.allclose(
        distances_np, np.linalg.norm(points_np - closest_o3d, axis=1), rtol=1e-5, atol=1e-5
    )

    # MeshLib.
    mesh_part_ml = mm.MeshPart(trimesh_to_meshlib(mesh_tm))
    projections_ml = [
        mm.findProjection(mm.Vector3f(*point_np.tolist()), mesh_part_ml) for point_np in points_np
    ]
    points_ml = np.array(
        [
            [result.proj.point.x, result.proj.point.y, result.proj.point.z]
            for result in projections_ml
        ]
    )
    distances_ml = np.sqrt(np.array([result.distSq for result in projections_ml]))
    faces_ml = np.array([int(result.proj.face) for result in projections_ml], dtype=np.int32)
    assert np.allclose(distances_np, distances_ml, rtol=1e-5, atol=1e-5)
    assert np.allclose(closest_np, points_ml, rtol=1e-5, atol=1e-5)

    # Every face disagreement is a tie: the same distance, on a face sharing a corner or an edge.
    disagree_np = faces_np != faces_ml
    assert np.allclose(distances_np[disagree_np], distances_ml[disagree_np], atol=1e-5)
    shared_np = np.array(
        [
            len(set(mesh_tm.faces[face_wp]) & set(mesh_tm.faces[face_ml]))
            for face_wp, face_ml in zip(faces_np[disagree_np], faces_ml[disagree_np], strict=True)
        ]
    )
    assert (faces_np == faces_ml).any()  # non-vacuity: the indices do line up in general
    assert shared_np.size == 0 or shared_np.min() >= 1

    # pyvista.
    _cells_pv, closest_pv = cast(
        "tuple[object, NDArray[np.float64]]",
        trimesh_to_pyvista(mesh_tm).find_closest_cell(points_np, return_closest_point=True),
    )
    closest_pv = np.asarray(closest_pv)
    distances_pv = np.linalg.norm(points_np - closest_pv, axis=1)
    assert distances_pv.min() > 0.0  # non-vacuity: no query sits on the surface
    assert np.allclose(distances_np, distances_pv, rtol=1e-5, atol=1e-5)
    assert np.allclose(closest_np, closest_pv, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("n_queries", [10, 1000, 30_000])
def test_closest_point_on_mesh_with_far_parts(
    icosphere: tuple[tm.Trimesh, wp.Mesh], n_queries: int
) -> None:
    """
    Ordito against ordito: two faces a thousand radii off leave the distances as they are.

    With no ``mesh`` the faces are searched in the order of a lattice that ignores such parts
    (``_common.axis_quantiles``), as runs or as a tree by the count of queries; with one, Warp's
    tree answers. Some queries stand by a far face, whose cell of the lattice is a squashed one.
    """
    mesh_tm, mesh_wp = icosphere
    corner_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    vertices_np = np.concatenate([mesh_tm.vertices, corner_np + 1e3, corner_np - 1e3])
    faces_np = np.concatenate(
        [mesh_tm.faces, np.arange(6).reshape(2, 3) + mesh_tm.vertices.shape[0]]
    )
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, mesh_wp.device)
    points_np = np.random.default_rng(5).uniform(-1.5, 1.5, (n_queries, 3))
    points_np[::5] += 1e3
    points_wp = points_to_warp(points_np, mesh_wp.device)
    far_wp = wp.Mesh(points=vertices_wp, indices=faces_wp)
    _, distances_wp, faces_near_wp = od.proximity.closest_point_on_mesh(
        vertices_wp, faces_wp, points_wp
    )
    _, distances_tree_wp, _ = od.proximity.closest_point_on_mesh(
        vertices_wp, faces_wp, points_wp, mesh=far_wp
    )
    assert np.allclose(distances_wp.numpy(), distances_tree_wp.numpy(), rtol=1e-5, atol=1e-4)
    assert np.array_equal(faces_near_wp.numpy() >= mesh_tm.faces.shape[0], points_np[:, 0] > 100.0)


@pytest.mark.parametrize("max_dist", [None, 0.05], ids=["unbounded", "bounded"])
@pytest.mark.parametrize("mesh_name", ["saddle_graded", "sphere_irregular"])
def test_closest_point_on_mesh_seeded_is_the_unseeded_answer(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    mesh_name: str,
    max_dist: float | None,
) -> None:
    """
    Ordito against ordito: the seeded launch of a large call answers as the plain one, bit for bit.

    A CUDA call past ``_common.CLOSEST_FACE_SEED_MIN_QUERIES_CUDA`` bounds each query by the
    closest face of one before it (``kernels/proximity.seed_bound``). The queries mix points on
    the surface, whose bound is mostly rounding, with points all over the box; the count is not a
    multiple of the seed stride, so the last run is short. A bound below the true distance makes
    the query search again, so what this excludes is a seed read from the wrong run or side taken
    for an answer, and a miss of the seed (``max_dist``) taken for a bound.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    device = mesh_wp.device
    vertices_np = mesh_wp.points.numpy()
    rng = np.random.default_rng(7)
    box_np = rng.uniform(vertices_np.min(axis=0), vertices_np.max(axis=0), (1001, 3))
    points_wp = points_to_warp(np.concatenate([vertices_np, box_np]), device)
    assert points_wp.size % kernel_proximity.CLOSEST_FACE_SEED_STRIDE != 0

    def answer() -> list[np.ndarray]:
        arrays = od.proximity.closest_point_on_mesh(
            mesh_wp.points,
            mesh_wp.indices,
            points_wp,
            max_dist=max_dist,
            mesh=mesh_wp,
            return_barycentric=True,
        )
        return [array.numpy() for array in arrays]

    plain = answer()
    assert (plain[2] < 0).any() == (max_dist is not None)
    monkeypatch.setattr(_common, "CLOSEST_FACE_SEED_MIN_QUERIES_CUDA", 0)
    seeds_wp = _common.closest_face_seeds((mesh_wp, None, points_wp, None))
    assert (seeds_wp is not None) == wp.get_device(device).is_cuda
    for seeded, expected in zip(answer(), plain, strict=True):
        assert np.array_equal(seeded, expected)


# Kernel scope is untyped to basedpyright.
@wp.kernel(enable_backward=False, module="unique")  # pyright: ignore[reportUntypedFunctionDecorator]
def _closest_by_warp(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    max_dist: wp.float32,
    out_closest: wp.array[wp.vec3],
    out_distance: wp.array[wp.float32],
    out_face: wp.array[wp.int32],
    out_weights: wp.array[wp.vec3],
) -> None:
    # ``closest_point_on_mesh_barycentric`` by Warp's own query.
    i = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]
    p = points[i]
    out_closest[i] = p  # pyright: ignore[reportIndexIssue]
    out_distance[i] = max_dist  # pyright: ignore[reportIndexIssue]
    out_face[i] = -1  # pyright: ignore[reportIndexIssue]
    out_weights[i] = wp.vec3(0.0, 0.0, 0.0)  # pyright: ignore[reportIndexIssue]
    query = wp.mesh_query_point_no_sign(mesh_id, p, max_dist)  # pyright: ignore[reportArgumentType]
    if query.result:  # pyright: ignore[reportAttributeAccessIssue]
        f = query.face  # pyright: ignore[reportAttributeAccessIssue]
        u = query.u  # pyright: ignore[reportAttributeAccessIssue]
        v = query.v  # pyright: ignore[reportAttributeAccessIssue]
        closest = wp.mesh_eval_position(mesh_id, f, u, v)
        distance = wp.length(p - closest)  # pyright: ignore[reportCallIssue, reportArgumentType]
        out_closest[i] = closest  # pyright: ignore[reportIndexIssue]
        out_distance[i] = distance  # pyright: ignore[reportIndexIssue]
        out_face[i] = f  # pyright: ignore[reportIndexIssue]
        out_weights[i] = wp.vec3(u, v, 1.0 - u - v)  # pyright: ignore[reportIndexIssue]


@pytest.mark.parametrize(
    ("builder", "leaf_size"), [(None, None), ("sah", 8), ("median", 1), ("cubql", None)]
)
@pytest.mark.parametrize(
    "mesh_name", ["sphere_irregular", "saddle_graded", "unit_box", "sphere_round"]
)
def test_point_tree_answers_as_warps_walk(
    request: pytest.FixtureRequest,
    mesh_name: str,
    builder: str | None,
    leaf_size: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ordito against ordito: the closest-point walks are ``wp.mesh_query_point_no_sign``'s.

    Over the mesh's own tree (``None``), leaves of several faces included, and over ``pack_tree``'s
    copies of it. Bit for bit, the face named among equally near ones included, which queries on the
    vertices, on edge midpoints and at the centre of a box put to the test: a walk visiting the
    children in any other order names other faces there. Those about the centre of a sphere have
    every face nearly as near, the long walks the lanes of a warp share. Sliver faces, which Warp
    passes over, are added to every mesh, and the queries end in some that are not points at all.
    ``point_tree`` is forced, so each walk runs on the CPU device too; the library comparisons carry
    the oracles.
    """
    _mesh_tm, fixture_wp = request.getfixturevalue(mesh_name)
    device = fixture_wp.device
    if builder == "cubql" and (device.is_cpu or not wp.is_cubql_available()):
        builder = None  # the CPU device has no cuBQL builder and takes its default
    rng = np.random.default_rng(31)
    points_np = fixture_wp.points.numpy()
    faces_np = fixture_wp.indices.numpy().reshape(-1, 3)
    lower, extent = points_np.min(axis=0), np.ptp(points_np, axis=0)
    # Slivers: a face folded onto its first edge, floating near the surface.
    slivers_np = points_np[faces_np[:8]] + 0.05 * extent
    slivers_np[:, 2] = 0.5 * (slivers_np[:, 0] + slivers_np[:, 1])
    vertices_wp, faces_wp = numpy_to_warp(
        np.concatenate([points_np, slivers_np.reshape(-1, 3)]),
        np.concatenate([faces_np, np.arange(24).reshape(-1, 3) + len(points_np)]),
        device,
    )
    mesh_wp = wp.Mesh(
        points=vertices_wp, indices=faces_wp, bvh_constructor=builder, bvh_leaf_size=leaf_size
    )
    queries_np = np.concatenate(
        [
            lower + extent * rng.uniform(-0.3, 1.3, size=(3000, 3)),
            lower + extent * rng.normal(0.5, 1e-3, size=(600, 3)),
            points_np[rng.integers(0, len(points_np), 1000)],
            points_np[faces_np[rng.integers(0, len(faces_np), 1000), :2]].mean(axis=1),
            slivers_np[:, 2],
            [lower + 0.5 * extent, [np.nan] * 3, [np.inf, 0.0, 0.0]],
        ]
    )
    plain_wp = _common.pack_tree(mesh_wp, padded=False)
    # A large mesh's copy numbers the nodes a walk opens, and only those; leaves of one face, as
    # cuBQL's, leave as many as there are.
    monkeypatch.setattr(_common, "_TREE_BY_LEAVES_FROM", 2)
    compact_wp = _common.pack_tree(mesh_wp, padded=False)
    if device.is_cuda and builder != "cubql" and leaf_size != 1:
        assert compact_wp.size < 0.8 * plain_wp.size
    trees = [None, plain_wp, compact_wp]
    reach = 0.1 * float(extent.max())
    # Every query, and few far ones, where most lanes of a warp have none and help with the others'.
    few = np.r_[: len(queries_np) : 12, -3:0]
    for max_dist, chosen in ((None, slice(None)), (reach, slice(None)), (None, few)):
        queries_wp = points_to_warp(queries_np[chosen], device)
        by_warp = [
            warp_empty(queries_wp.size, dtype, device)
            for dtype in (wp.vec3, wp.float32, wp.int32, wp.vec3)
        ]
        wp.launch(
            _closest_by_warp,
            dim=queries_wp.size,
            inputs=[mesh_wp.id, queries_wp, math.inf if max_dist is None else max_dist],
            outputs=by_warp,
            device=device,
        )
        answers = [[field.numpy() for field in by_warp]]
        for used in trees:
            monkeypatch.setattr(_common, "point_tree", lambda *_, used=used, **__: used)
            found = od.proximity.closest_point_on_mesh(
                vertices_wp,
                faces_wp,
                queries_wp,
                max_dist=max_dist,
                mesh=mesh_wp,
                return_barycentric=True,
            )
            answers.append([field.numpy() for field in found])
        for plain_np, *packed_np in zip(*answers, strict=True):
            for field_np in packed_np:
                assert np.array_equal(plain_np, field_np, equal_nan=True)
        hit = answers[0][2] >= 0
        assert hit[:-2].all() if max_dist is None else 0.05 < hit.mean() < 0.95
        assert np.unique(answers[0][2]).size > 5  # non-vacuity: the answer varies


def test_point_tree_walks_shared_in_a_warp_over_two_meshes(
    torus_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: lanes that search two meshes help only with walks of their own mesh.

    Queries at the middle of the torus, whose walks are the long ones a warp shares, half of each
    warp's of the mesh and half of a turned and stretched copy, whose faces keep their numbers but
    not their places.
    """
    _mesh_tm, mesh_wp = torus_irregular
    device = mesh_wp.device
    points_np = mesh_wp.points.numpy()
    middle = 0.5 * (points_np.min(axis=0) + points_np.max(axis=0))
    scale = np.ptp(points_np, axis=0).max()
    moved_wp = points_to_warp(2.0 * middle - points_np[:, [1, 2, 0]] * [1.0, 0.5, 2.0], device)
    meshes = [mesh_wp, wp.Mesh(points=moved_wp, indices=mesh_wp.indices)]
    trees = [_common.pack_tree(mesh, padded=False) for mesh in meshes]
    rng = np.random.default_rng(41)
    queries_wp = points_to_warp(middle + rng.normal(scale=0.3 * scale, size=(16, 3)), device)
    faces_wp = warp_empty(32, wp.int32, device)
    sides = [(mesh.id, tree, queries_wp) for mesh, tree in zip(meshes, trees, strict=True)]
    wp.launch(
        kernel_proximity.closest_faces_both_ways,
        dim=32,
        inputs=[*sides[0], *sides[1], None, None, None, 1],
        outputs=[warp_empty(32, wp.float32, device), faces_wp],
        device=device,
    )
    expected = [
        od.proximity.closest_point_on_mesh(mesh.points, mesh.indices, queries_wp, mesh=mesh)[2]
        for mesh in meshes
    ]
    assert np.array_equal(faces_wp.numpy(), np.concatenate([f.numpy() for f in expected]))
    assert not np.array_equal(expected[0].numpy(), expected[1].numpy())


@pytest.mark.parametrize(
    ("module", "measure"),
    [
        ("metrics", "mesh_to_mesh"),
        ("metrics", "cloud_to_mesh"),
        ("proximity", "normals"),
        ("proximity", "parity"),
        ("proximity", "pseudonormal"),
        ("_common", "lattice"),
        ("levelset", "offset"),
        ("levelset", "exact_offset"),
        ("interpolation", "transfer"),
        ("visibility", "thickness"),
        ("registration", "icp"),
        ("registration", "icp_point_to_plane"),
        ("registration", "landmark_icp"),
    ],
)
def test_searches_over_the_point_tree_match_warps_walk(
    torus_irregular: tuple[tm.Trimesh, wp.Mesh],
    module: str,
    measure: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ordito against ordito: every closest-point caller answers the same over each tree it may take.

    Warp's own (``None``), its copy (``pack_tree``) and, where the wrapper may be handed no mesh and
    the device is CUDA, the one built from the faces (``linear_tree``), whose kernel has no mesh to
    read; ``icp_point_to_plane`` fits planes of the faces named, so it always has one. To rounding
    (the compiler may fuse what a kernel computes after the search differently): what is under test
    is that each wrapper lays out the tree of the mesh it searches and that each kernel reads it,
    not the searches themselves, whose library comparisons are beside each function's own tests.
    """
    _mesh_tm, mesh_wp = torus_irregular
    device = mesh_wp.device
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    rng = np.random.default_rng(37)
    extent = float(np.ptp(vertices_wp.numpy(), axis=0).max())
    moved_np = vertices_wp.numpy() + rng.normal(scale=0.03 * extent, size=(vertices_wp.size, 3))
    moved_wp = points_to_warp(moved_np, device)

    def measured() -> Sequence[Any]:
        if measure == "mesh_to_mesh":
            other_wp = wp.Mesh(points=moved_wp, indices=faces_wp)
            return list(
                od.metrics.chamfer_mesh_to_mesh(
                    vertices_wp,
                    faces_wp,
                    moved_wp,
                    faces_wp,
                    point_reduction=None,
                    mesh_a=mesh_wp,
                    mesh_b=other_wp,
                )
            )
        if measure == "cloud_to_mesh":
            return list(
                od.metrics.chamfer_points_to_mesh(
                    moved_wp, vertices_wp, faces_wp, point_reduction=None, mesh=mesh_wp
                )
            )
        if measure == "normals":
            return [od.proximity.normals_at_closest_faces(mesh_wp, moved_wp)]
        if measure in ("parity", "pseudonormal"):
            return [
                od.proximity.signed_distance_on_mesh(
                    vertices_wp, faces_wp, moved_wp, sign_mode=measure, mesh=mesh_wp
                )
            ]
        if measure == "lattice":
            bounds = (wp.vec3(*moved_np.min(axis=0).tolist()), wp.vec3(*moved_np.max(axis=0)))
            field = _common.lattice_signed_distance(mesh_wp, (17, 18, 19), bounds, "parity")
            return [field]
        if measure == "offset":
            return list(od.levelset.offset_mesh(vertices_wp, faces_wp, 0.02 * extent))
        if measure == "exact_offset":
            lower, upper = (wp.vec3d(*side(moved_np, axis=0)) for side in (np.min, np.max))
            return list(
                od.levelset.signed_distance_level_set(
                    vertices_wp, faces_wp, 0.02 * extent, (33, 34, 35), bounds=(lower, upper)
                )
            )
        if measure == "transfer":
            return list(
                od.interpolation.transfer_onto_vertices(
                    vertices_wp, faces_wp, vertices_wp, moved_wp
                )
            )
        if measure == "thickness":
            return list(od.visibility.max_tangent_sphere(mesh_wp, vertices_wp))
        if measure == "landmark_icp":
            aligned = od.registration.icp(
                moved_wp, vertices_wp, faces_wp, max_iterations=4, method="pyvista"
            )
            return list(aligned[:2])
        register = getattr(od.registration, measure)
        return list(register(moved_wp, vertices_wp, faces_wp, max_iterations=4)[:2])

    owner = _common if module == "_common" else getattr(od, module)
    built: list[int] = []

    def copied(mesh: wp.Mesh, n_queries: int, *_: int, **_kw: bool) -> wp.array[wp.vec4]:
        built.append(n_queries)
        return _common.pack_tree(mesh, padded=False)

    def searched(tree: Callable[..., wp.array[wp.vec4] | None]) -> Callable[..., Any]:
        def pair(
            vertices: wp.array[wp.vec3],
            faces: wp.array[wp.int32],
            mesh: wp.Mesh | None,
            *n: int,
            **_: bool,
        ) -> tuple[wp.Mesh | None, wp.array[wp.vec4] | None]:
            mesh = mesh if mesh is not None else wp.Mesh(points=vertices, indices=faces)
            return mesh, tree(mesh, *n)

        return pair

    def linear(
        vertices: wp.array[wp.vec3],
        faces: wp.array[wp.int32],
        _mesh: wp.Mesh | None,
        *n: int,
        **_: bool,
    ) -> tuple[wp.Mesh | None, wp.array[wp.vec4] | None]:
        built.append(n[0])
        return None, _common.linear_tree(vertices, faces)

    monkeypatch.setattr(owner, "point_tree", lambda *_, **__: None, raising=False)
    monkeypatch.setattr(owner, "searched_mesh", searched(lambda *_: None), raising=False)
    plain = [field.numpy() for field in measured()]
    monkeypatch.setattr(owner, "point_tree", copied, raising=False)
    monkeypatch.setattr(owner, "searched_mesh", searched(copied), raising=False)
    answers = [[field.numpy() for field in measured()]]
    assert built
    if wp.get_device(device).is_cuda and measure not in (
        "normals",
        "lattice",
        "thickness",
        "icp_point_to_plane",
        "exact_offset",
        "landmark_icp",
    ):
        built.clear()
        monkeypatch.setattr(owner, "searched_mesh", linear, raising=False)
        answers.append([field.numpy() for field in measured()])
        assert built
    assert min(built) > 0
    for answer in answers:
        for plain_np, packed_np in zip(plain, answer, strict=True):
            assert np.ptp(plain_np[np.isfinite(plain_np)]) > 1e-3  # non-vacuity: the answer varies
            assert np.allclose(plain_np, packed_np, rtol=1e-6, atol=1e-6, equal_nan=True)


# Kernel scope is untyped to basedpyright.
@wp.kernel(enable_backward=False, module="unique")  # pyright: ignore[reportUntypedFunctionDecorator]
def _feature_pseudonormals(
    mesh_id: wp.uint64, tree: wp.array[wp.vec4], out_normals: wp.array[wp.vec3]
) -> None:
    # Of every face's three corners and then its three edges.
    slot = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]
    f = slot // 6  # pyright: ignore[reportOperatorIssue]
    k = slot % 6
    weights = wp.vec3(0.0, 0.0, 0.0)
    weights[k % 3] = wp.float32(1.0)
    if k >= 3:
        weights = wp.vec3(0.5, 0.5, 0.5) - 0.5 * weights
    normal = kernel_proximity.closest_feature_pseudonormal(mesh_id, tree, f, weights)
    out_normals[slot] = normal  # pyright: ignore[reportIndexIssue]


@pytest.mark.parametrize("case", ["hub", "sphere_irregular", "unwelded"])
def test_pseudonormals_gathered_from_the_point_tree_match_the_box_query(
    request: pytest.FixtureRequest, device: str, case: str
) -> None:
    """
    Ordito against ordito: a packed tree finds the faces about a feature a box query of Warp's does.

    At every corner and edge of a fan of 90 faces, more about its hub than one call of the walk
    lists, whose normals point every way, so that a face missed turns their sum; of a closed mesh;
    and of its copy in which no two faces share a vertex.
    """
    if case == "hub":
        rng = np.random.default_rng(47)
        turn_np = np.arange(90) * (2.0 * np.pi / 90)
        rim_np = np.stack([np.cos(turn_np), np.sin(turn_np), 1.5 * rng.random(90) - 0.5], axis=1)
        spoke_np = np.arange(90)
        vertices_np = np.vstack([np.zeros((1, 3)), rim_np])
        faces_np = np.stack([np.zeros(90, int), 1 + spoke_np, 1 + (spoke_np + 1) % 90], axis=1)
    else:
        mesh_tm, _mesh_wp = request.getfixturevalue("sphere_irregular")
        vertices_np, faces_np = mesh_tm.vertices, mesh_tm.faces
        if case == "unwelded":
            vertices_np = vertices_np[faces_np].reshape(-1, 3)
            faces_np = np.arange(len(vertices_np)).reshape(-1, 3)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    mesh_wp = wp.Mesh(points=vertices_wp, indices=faces_wp)
    trees = [None, _common.pack_tree(mesh_wp, padded=False)]
    if wp.get_device(device).is_cuda:
        trees.append(_common.linear_tree(vertices_wp, faces_wp))
    normals: list[np.ndarray] = []
    for tree in trees:
        normals_wp = wp.empty(6 * len(faces_np), dtype=wp.vec3, device=device)
        wp.launch(
            _feature_pseudonormals,
            dim=normals_wp.size,
            inputs=[mesh_wp.id, tree],
            outputs=[normals_wp],
            device=device,
        )
        normals.append(normals_wp.numpy())
    assert np.ptp(np.linalg.norm(normals[0], axis=1)) > 0.1  # non-vacuity: the sums vary
    for gathered_np in normals[1:]:
        assert np.allclose(gathered_np, normals[0], rtol=0.0, atol=2e-5)


def test_exact_offsets_past_a_full_list_match_the_walk(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: a lattice whose nodes lie nearest an apex of 64 faces.

    More faces than ``packed_tree.NEAR_FACES`` tie there, so ``proximity.nearest_offset_listed``
    must leave the node to the mesh's own walk, which is what the arm without a tree takes.
    """
    cone_tm = tm.creation.cone(radius=1.0, height=1.0, sections=64)
    mesh_wp = trimesh_to_warp(cone_tm, device)
    bounds = (wp.vec3d(-1.3, -1.3, -0.3), wp.vec3d(1.3, 1.3, 1.4))

    def level_set() -> list[np.ndarray]:
        surface = od.levelset.signed_distance_level_set(
            mesh_wp.points, mesh_wp.indices, 0.2, (24, 24, 24), bounds=bounds
        )
        return [part.numpy() for part in surface]

    monkeypatch.setattr(od.levelset, "point_tree", lambda *_, **__: None)
    walked = level_set()
    monkeypatch.setattr(
        od.levelset, "point_tree", lambda mesh, *_, **__: _common.pack_tree(mesh, padded=False)
    )
    listed = level_set()
    assert walked[1].size > 0
    assert np.array_equal(walked[1], listed[1])
    assert np.allclose(walked[0], listed[0], rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("by_leaves", [False, True], ids=["faces", "leaves"])
@pytest.mark.parametrize("case", ["ladder", "stacked", "flat", "line"])
def test_linear_tree_of_awkward_faces_matches_igl(
    device: str, monkeypatch: pytest.MonkeyPatch, case: str, by_leaves: bool
) -> None:
    """
    Class A: distances against igl's AABB tree where the faces' codes make the tree a hard one.

    ``ladder`` parts one face from the rest at each of the thirty bits of a code and has 4 096 in
    the last cell, so walks that start there hold more nodes than Warp's builders allow a tree to be
    deep; every face of ``stacked`` but one has the same code; ``flat`` and ``line`` have axes with
    no extent. The climb starts from the faces or from the leaves. The CPU answers from a
    ``wp.Mesh``.
    """
    monkeypatch.setattr(_common, "_TREE_BY_LEAVES_FROM", 2 if by_leaves else 1 << 30)
    rng = np.random.default_rng(43)
    small = 1e-4 * np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    if case == "ladder":
        cells = np.zeros((31, 3))
        for bit in range(30):
            cells[bit, 2 - bit % 3] = 2.0 ** (bit // 3)
        cells[30] = 1023.0
        crowd = rng.uniform(0.0, 1e-3, size=(4096, 3))
        centers_np = np.concatenate([(cells + 0.5 * (cells > 0)) / 1023.0, crowd])
    elif case == "stacked":
        centers_np = np.concatenate([np.full((700, 3), 0.25), [[1.0, 1.0, 1.0]]])
    else:
        centers_np = rng.uniform(size=(1500, 3)) * ([1, 1, 0] if case == "flat" else [1, 0, 0])
        small[:, 2] = 0.0
    corners_np = (centers_np[:, None] + small).astype(np.float32)
    if case == "line":
        corners_np[:, :, 1:] = small[:, 1:]
    vertices_np = corners_np.reshape(-1, 3)
    faces_np = np.arange(len(vertices_np), dtype=np.int32).reshape(-1, 3)
    near = centers_np[rng.integers(0, len(centers_np), 400)] + rng.normal(scale=3e-3, size=(400, 3))
    points_np = np.concatenate([near, rng.normal(scale=1.0, size=(200, 3)), np.zeros((8, 3))])
    points_np = points_np.astype(np.float32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    monkeypatch.setattr(od.proximity, "searches_face_runs", lambda *_: False)
    distance = od.proximity.closest_point_on_mesh(
        vertices_wp, faces_wp, points_to_warp(points_np, device)
    )[1]
    squared_igl, _, _ = igl.point_mesh_squared_distance(
        points_np.astype(np.float64), vertices_np.astype(np.float64), faces_np
    )
    assert np.ptp(squared_igl) > 1e-3
    assert np.allclose(distance.numpy(), np.sqrt(squared_igl), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("built", ["runs", "faces", "leaves"])
@pytest.mark.parametrize("max_dist", [None, 0.2])
@pytest.mark.parametrize("n_faces", [1, 4, 5, 31, 32, 33, 1023, 1024, 1025, 32769])
def test_closest_point_with_no_mesh_matches_igl(
    device: str, monkeypatch: pytest.MonkeyPatch, n_faces: int, max_dist: float | None, built: str
) -> None:
    """
    Class A: distances against igl's AABB tree, at the face counts where a tree changes shape.

    The linear tree is one leaf up to four faces, then a node, and climbs from its faces or its
    leaves. A run is 32 faces and a level 32
    runs, a mesh below 1 024 faces keeps its own order, and 32 769 faces have a third level. A lost
    child, a level's wrong first box or a box missing a face leaves some query with a farther face.
    The CPU answers from a ``wp.Mesh``.
    """
    vertices, all_faces = od.creation.icosphere(6, device=device)
    # Every other face is a neighbour's, and the runs of the smaller counts are far apart.
    order_np = np.random.default_rng(5).permutation(all_faces.size // 3)[:n_faces]
    faces_np = all_faces.numpy().reshape(-1, 3)[order_np]
    vertices_np = vertices.numpy() * np.array([1.0, 0.6, 0.3], dtype=np.float32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    rng = np.random.default_rng(6)
    # Far points, and the first faces' centroids, each of which only its own face is at.
    points_np = np.concatenate(
        [rng.normal(scale=0.8, size=(300, 3)), vertices_np[faces_np[:4096]].mean(axis=1)]
    ).astype(np.float32)
    points_wp = points_to_warp(points_np, device)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("these queries build no wp.Mesh")

    if wp.get_device(device).is_cuda:
        monkeypatch.setattr(wp, "Mesh", refuse)
    if built != "runs":
        monkeypatch.setattr(od.proximity, "searches_face_runs", lambda *_: False)
        monkeypatch.setattr(_common, "_TREE_BY_LEAVES_FROM", 2 if built == "leaves" else 1 << 30)
    closest, distance, face, weights = od.proximity.closest_point_on_mesh(
        vertices_wp, faces_wp, points_wp, max_dist=max_dist, return_barycentric=True
    )
    squared_igl, _, _ = igl.point_mesh_squared_distance(
        points_np.astype(np.float64), vertices_np.astype(np.float64), faces_np
    )
    distance_igl = np.sqrt(squared_igl)
    found = face.numpy() >= 0
    limit = math.inf if max_dist is None else max_dist
    assert np.array_equal(found, distance_igl < limit)
    assert found.any()
    assert max_dist is None or not found.all()
    assert np.allclose(distance.numpy()[found], distance_igl[found], rtol=1e-5, atol=1e-5)
    assert np.all(distance.numpy()[~found] == limit)
    corners_np = vertices_np[faces_np[face.numpy()[found]]]
    rebuilt_np = np.einsum("ij,ijk->ik", weights.numpy()[found], corners_np)
    assert np.allclose(rebuilt_np, closest.numpy()[found], rtol=1e-5, atol=1e-5)
    assert np.allclose(closest.numpy()[~found], points_np[~found])


@pytest.mark.parametrize("supplied", [False, True])
def test_closest_point_on_mesh_of_a_point_that_is_not_finite(device: str, supplied: bool) -> None:
    """Not a library comparison: a NaN or infinite query is a miss, with and without a tree."""
    vertices, faces = od.creation.icosphere(3, device=device)
    nan, inf = math.nan, math.inf
    points = wp.array(
        [[nan, 0.0, 0.0], [nan, nan, nan], [inf, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=wp.vec3,
        device=device,
    )
    mesh = wp.Mesh(points=vertices, indices=faces) if supplied else None
    _, distance, face = od.proximity.closest_point_on_mesh(vertices, faces, points, mesh=mesh)
    assert np.array_equal(face.numpy() < 0, [True, True, True, False])
    assert np.all(np.isinf(distance.numpy()[:3]))


@pytest.mark.parametrize("ordered", [False, True], ids=["index", "ordered"])
def test_closest_face_seeds_are_each_runs_first_answer(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
    monkeypatch: pytest.MonkeyPatch,
    ordered: bool,
) -> None:
    """
    Ordito against ordito: seed ``s`` is the closest face of its run's first query, on both sides.

    ``closest_faces_both_ways`` finds a run's seed by ``seed_slot``, and a wrong slot only costs
    time, never an answer: this is the test that sees one.
    """
    mesh_a, mesh_b = saddle_graded[1], sphere_irregular[1]
    if not wp.get_device(mesh_a.device).is_cuda:
        pytest.skip("the CPU takes no seeds")
    monkeypatch.setattr(_common, "CLOSEST_FACE_SEED_MIN_QUERIES_CUDA", 0)
    stride = kernel_proximity.CLOSEST_FACE_SEED_STRIDE
    assert mesh_a.points.size % stride != 0
    expected: list[NDArray[np.int32]] = []
    sides: list[_common.SearchSide] = []
    for mesh, queries in ((mesh_b, mesh_a.points), (mesh_a, mesh_b.points)):
        faces_wp = od.proximity.closest_point_on_mesh(
            mesh.points, mesh.indices, queries, mesh=mesh
        )[2]
        order = _common.space_filling_order(queries) if ordered else None
        first = np.arange(0, queries.size, stride)
        expected.append(faces_wp.numpy()[first if order is None else order.numpy()[first]])
        sides.append((mesh, None, queries, order))
    seeds_wp = _common.closest_face_seeds(sides[0], sides[1])
    assert seeds_wp is not None
    assert np.array_equal(seeds_wp.numpy(), np.concatenate(expected))


def test_closest_point_on_mesh_ambiguous_edge(device: str) -> None:
    """
    Class B: at an exact tie, the *distance* is the answer and the winning face is not.

    Two right triangles meet along the y-axis, one in ``z = 0`` and one in ``x = 0``. The query sits
    at ``(-0.25, 0, -0.25)``, which projects into the interior of each at exactly 0.25 -- the shared
    edge is 0.354 away, so the two face projections are the tied minima and nothing separates them.

    The transform is "up to the tie": which of the two a correct implementation returns is a
    traversal order, and ordito's differs between the CPU and CUDA BVH. This used to assert the
    point elementwise against trimesh and pass only because the query carried a ``-1e-9`` nudge
    toward the first face -- which does nothing, since ordito's vertex buffer is ``float32`` and
    ``-0.25 - 1e-9`` rounds to exactly ``-0.25`` there. So the nudge disambiguated trimesh's
    ``float64`` answer and not ordito's, and the test was asserting a coincidence. It failed on the
    CPU device from the day it was written and nobody ran that device.

    Still non-vacuous: the distance is exact, and the point must be one of the two tied projections
    -- the shared-edge answer ``(0, 0, 0)`` at 0.354 and any point off the surface both fail.
    """
    mesh_tm = tm.Trimesh(
        vertices=[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
        faces=[[0, 1, 2], [0, 1, 3]],
        process=False,
    )
    query_np = np.array([[-0.25, 0.0, -0.25]], dtype=np.float64)
    _closest_tm, distance_tm, _triangle_id_tm = tm.proximity.closest_point(mesh_tm, query_np)

    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    query_wp = points_to_warp(query_np, device)
    closest_wp, distance_wp, _triangle_id_wp = od.proximity.closest_point_on_mesh(
        vertices_wp, faces_wp, query_wp
    )

    assert np.allclose(distance_tm, 0.25, rtol=1e-5, atol=1e-5)  # the reference is at the tie too
    assert np.allclose(distance_wp.numpy(), distance_tm, rtol=1e-5, atol=1e-5)
    tied_np = np.array([[-0.25, 0.0, 0.0], [0.0, 0.0, -0.25]])
    assert np.isclose(tied_np, closest_wp.numpy(), rtol=1e-5, atol=1e-5).all(axis=1).any()


def test_closest_point_on_mesh_unreferenced_vertex(device: str) -> None:
    """
    Class A: an unreferenced vertex must not attract the query, on a one-face mesh.

    The stray vertex sits closer to the query than the single face does, so an implementation
    searching *vertices* rather than triangles returns it and fails -- which is exactly the bug
    this exists for. trimesh ignores it too, so the comparison is elementwise.
    """
    query_np = np.array([[-1.0, -1.0, -1.0]], dtype=np.float64)
    mesh_tm = tm.Trimesh(
        vertices=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-0.5, -0.5, -0.5]],
        faces=[[0, 1, 2]],
        process=False,
    )
    closest_tm, distance_tm, triangle_id_tm = tm.proximity.closest_point(mesh_tm, query_np)

    vertices_wp = points_to_warp(mesh_tm.vertices, device)
    faces_wp = wp.array(
        np.ascontiguousarray(mesh_tm.faces.reshape(-1), dtype=np.int32), device=device
    )
    query_wp = points_to_warp(query_np, device)
    closest_wp, distance_wp, triangle_id_wp = od.proximity.closest_point_on_mesh(
        vertices_wp, faces_wp, query_wp
    )

    assert np.allclose(closest_wp.numpy(), closest_tm, rtol=1e-5, atol=1e-5)
    assert np.allclose(distance_wp.numpy(), distance_tm, rtol=1e-5, atol=1e-5)
    assert np.array_equal(triangle_id_wp.numpy(), triangle_id_tm)


@pytest.mark.parametrize("mesh_name", ["sphere_well_shaped", "torus_well_shaped"])
def test_closest_point_on_mesh_barycentric_matches_igl(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B: libigl's closest point, re-expressed as barycentric coordinates on ordito's triangle.

    ``igl.point_mesh_squared_distance`` returns the closest point and its face, and
    ``igl.barycentric_coordinates`` its weights on that face's corners -- the quantity
    ``return_barycentric`` returns. The named transform is the face the weights are taken on: a
    query whose closest point is an edge or vertex ties between the faces sharing it, and the two
    libraries break the tie differently (ordito takes igl's face on 61-66 % of these box
    queries), so igl's point is expressed on *ordito's* face. On a tie the point lies on both
    faces and its weights there are exact zeros on the corners it does not touch, so the transform
    is not a tolerance. Measured on both devices: at most 9.5e-07 on ``sphere_well_shaped`` and
    6.2e-06 on the irregular closed fixtures, against the 1e-5 asserted. A tie between two
    different points has no common face and is checked as a tie (equal distances) instead.

    Well-shaped fixtures, because barycentric coordinates in ``float32`` lose the digits of the
    triangle's aspect ratio: on ``saddle_graded``'s needles (aspect about 4 800) they differ from
    igl's ``float64`` weights by up to 2.5e-2 while the point they reconstruct agrees to 1e-7.
    ``test_closest_point_on_mesh_barycentric_rebuilds_the_point`` covers those fixtures through
    the point.

    Non-vacuous: the queries reach both the interior of faces and their edges or corners (a zero
    weight), and igl's face is ordito's on most of them, so the transform is not doing all the work.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    points_np = _queries_in_bounds_np(mesh_tm, 400, seed=4)
    points_wp = points_to_warp(points_np, mesh_wp.device)
    closest_wp, distances_wp, faces_wp, barycentric_wp = od.proximity.closest_point_on_mesh(
        mesh_wp.points, mesh_wp.indices, points_wp, return_barycentric=True
    )
    vertices_igl, faces_igl = mesh_igl(mesh_tm)
    distances_igl, faces_hit_igl, closest_igl = (
        np.asarray(result)
        for result in igl.point_mesh_squared_distance(
            np.ascontiguousarray(points_np), vertices_igl, faces_igl
        )
    )
    corners_np = vertices_igl[faces_igl[faces_wp.numpy()]]
    barycentric_igl = np.asarray(
        igl.barycentric_coordinates(
            np.ascontiguousarray(closest_igl),
            np.ascontiguousarray(corners_np[:, 0]),
            np.ascontiguousarray(corners_np[:, 1]),
            np.ascontiguousarray(corners_np[:, 2]),
        )
    )
    # A tie between two *different* points (equal distances, neither on the other's face) has no
    # common face to compare on: one query of the 400 on ``sphere_well_shaped``, 5.3e-05 apart.
    same_point_np = np.linalg.norm(closest_igl - closest_wp.numpy(), axis=1) <= 1e-5
    assert same_point_np.mean() >= 0.99
    assert np.allclose(
        distances_wp.numpy()[~same_point_np],
        np.sqrt(distances_igl[~same_point_np]),
        rtol=1e-5,
        atol=1e-5,
    )
    assert np.allclose(
        barycentric_wp.numpy()[same_point_np], barycentric_igl[same_point_np], rtol=1e-5, atol=1e-5
    )

    assert np.mean(faces_wp.numpy() == faces_hit_igl) > 0.5
    zeros_np = (barycentric_wp.numpy() <= 1e-6).sum(axis=1)
    assert (zeros_np == 0).any()
    assert (zeros_np > 0).any()


@pytest.mark.parametrize("mesh_name", ["saddle_graded", "sphere_irregular"])
def test_closest_point_on_mesh_barycentric_rebuilds_the_point(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Not a library comparison: the barycentric output against ordito's own closest point.

    The igl comparison above runs on well-shaped fixtures; this pins the weights on the needles,
    where their own digits are few but the point they describe is still exact: they sum to one,
    none is negative, and their weighted sum of the face's corners is the returned closest point
    to 1e-5. The point itself is compared against three libraries in
    ``test_closest_point_on_mesh_matches_references``. Also pinned: the three arrays the call
    returns without ``return_barycentric`` are the same ones, and a query with no face within
    ``max_dist`` gets zero weights beside its ``-1``.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    points_np = _queries_in_bounds_np(mesh_tm, 400, seed=7)
    points_wp = points_to_warp(points_np, mesh_wp.device)
    closest_wp, distances_wp, faces_wp, barycentric_wp = od.proximity.closest_point_on_mesh(
        mesh_wp.points, mesh_wp.indices, points_wp, return_barycentric=True
    )
    corners_np = mesh_tm.vertices[mesh_tm.faces[faces_wp.numpy()]]
    weights_np = barycentric_wp.numpy().astype(np.float64)
    assert np.allclose(weights_np.sum(axis=1), 1.0, rtol=1e-5, atol=1e-5)
    assert weights_np.min() >= -1e-6  # a zero weight formed as ``1 - u - v`` can round below
    assert np.allclose(
        np.einsum("ij,ijk->ik", weights_np, corners_np), closest_wp.numpy(), rtol=1e-5, atol=1e-5
    )

    plain_wp = od.proximity.closest_point_on_mesh(mesh_wp.points, mesh_wp.indices, points_wp)
    assert np.array_equal(plain_wp[0].numpy(), closest_wp.numpy())
    assert np.array_equal(plain_wp[1].numpy(), distances_wp.numpy())
    assert np.array_equal(plain_wp[2].numpy(), faces_wp.numpy())

    radius = float(np.median(distances_wp.numpy()))
    _, _, near_faces_wp, near_barycentric_wp = od.proximity.closest_point_on_mesh(
        mesh_wp.points, mesh_wp.indices, points_wp, max_dist=radius, return_barycentric=True
    )
    missed_np = near_faces_wp.numpy() < 0
    assert 0 < missed_np.sum() < missed_np.size  # both branches present
    assert np.array_equal(near_barycentric_wp.numpy()[missed_np], np.zeros((missed_np.sum(), 3)))
    assert np.array_equal(
        near_barycentric_wp.numpy()[~missed_np], barycentric_wp.numpy()[~missed_np]
    )


def test_closest_point_on_mesh_barycentric_on_no_queries_or_faces(device: str) -> None:
    """Not a library comparison: the two early returns hand back the fourth array too."""
    vertices_wp, faces_wp = od.creation.box(device=device)
    empty_wp = warp_empty(0, wp.vec3, device)
    result_wp = od.proximity.closest_point_on_mesh(
        vertices_wp, faces_wp, empty_wp, return_barycentric=True
    )
    assert [array.shape for array in result_wp] == [(0,), (0,), (0,), (0,)]
    points_wp = points_to_warp(np.zeros((2, 3)), device)
    result_wp = od.proximity.closest_point_on_mesh(
        vertices_wp, warp_empty(0, wp.int32, device), points_wp, return_barycentric=True
    )
    assert result_wp[2].numpy().tolist() == [-1, -1]
    assert np.array_equal(result_wp[3].numpy(), np.zeros((2, 3)))


def _closest_on_edges_np(
    vertices_np: np.ndarray, edges_np: np.ndarray, queries_np: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exhaustive point-to-segment distance over every edge: the oracle both references match."""
    a_np, b_np = vertices_np[edges_np[:, 0]], vertices_np[edges_np[:, 1]]
    direction_np = b_np - a_np
    coordinate_np = np.clip(
        ((queries_np[:, None, :] - a_np[None]) * direction_np[None]).sum(-1)
        / (direction_np * direction_np).sum(-1)[None],
        0.0,
        1.0,
    )
    projection_np = a_np[None] + coordinate_np[..., None] * direction_np[None]
    distance_np = np.linalg.norm(queries_np[:, None, :] - projection_np, axis=-1)
    nearest_np = distance_np.argmin(1)
    return distance_np, nearest_np, projection_np[np.arange(queries_np.shape[0]), nearest_np]


def _crossed_bars(angle_degrees: float, gap: float = 1.0) -> tuple[tm.Trimesh, tm.Trimesh]:
    """Two thin bars crossing at a height, whose closest points are interior to skew edges."""
    lower_tm = tm.creation.box(extents=[4.0, 0.2, 0.2])
    upper_tm = tm.creation.box(extents=[4.0, 0.2, 0.2])
    upper_tm.apply_transform(
        tm.transformations.rotation_matrix(np.radians(angle_degrees), [0.0, 0.0, 1.0])
    )
    upper_tm.apply_translation([0.0, 0.0, gap])
    return lower_tm, upper_tm


@pytest.mark.parity("mesh_to_mesh_distance", "meshlib")
@pytest.mark.parametrize("angle_degrees", [45.0])
def test_mesh_to_mesh_distance_matches_meshlib_where_no_vertex_wins(
    device: str, angle_degrees: float
) -> None:
    """
    Class A on the distance, on the configuration that separates this from a vertex query.

    Two thin bars crossing above one another: their closest points lie in the **interiors** of two
    skew edges, so no vertex of either mesh achieves the minimum. Measured at a 1.0 gap and 0.2
    thickness, the true distance is **0.800000** while the smallest vertex-to-surface distance is
    0.938 at 20 degrees, 1.479 at 45 and 1.773 at 60 -- up to **2.2x** too large. A closest-point
    query over vertices would return those numbers, so this fixture is what says the triangle-to-
    triangle leaf test is doing its job rather than being an expensive way to reach the same answer.

    ``findDistance`` agrees to all eight decimals printed at each of those angles. The
    non-vacuity assert is the vertex bound itself: the test fails if the fixture ever stops being
    vertex-free, which is the only way these asserts could become trivial.
    """
    lower_tm, upper_tm = _crossed_bars(angle_degrees)
    lower_vertices_wp, lower_faces_wp = _upload(lower_tm, device)
    upper_vertices_wp, upper_faces_wp = _upload(upper_tm, device)
    distance, face_a, face_b = od.proximity.mesh_to_mesh_distance(
        lower_vertices_wp, lower_faces_wp, upper_vertices_wp, upper_faces_wp
    )

    vertex_bound = min(
        float(
            od.reduce.min(
                od.proximity.closest_point_on_mesh(
                    upper_vertices_wp, upper_faces_wp, lower_vertices_wp
                )[1]
            )
        ),
        float(
            od.reduce.min(
                od.proximity.closest_point_on_mesh(
                    lower_vertices_wp, lower_faces_wp, upper_vertices_wp
                )[1]
            )
        ),
    )
    assert vertex_bound > distance + 1e-4  # non-vacuity: no vertex achieves the minimum

    distance_ml = _meshlib_distance(lower_tm, upper_tm)
    assert np.isclose(distance, distance_ml, rtol=1e-5, atol=1e-6)
    assert 0 <= face_a < len(lower_tm.faces)
    assert 0 <= face_b < len(upper_tm.faces)


@pytest.mark.parity("mesh_to_mesh_distance", "meshlib")
@pytest.mark.parametrize(
    ("shift", "expected"),
    [
        *(
            pytest.param(2.0 + gap, max(gap, 0.0), id=f"gap-{gap}")
            for gap in (1.0, 0.5, 0.1, 0.01, 0.0, -0.05)
        ),
        pytest.param(1.5, 0.0, id="overlap"),
        pytest.param(None, 0.2 * np.sqrt(2.0), id="corner-contact"),
    ],
)
def test_mesh_to_mesh_distance_matches_meshlib_across_regimes(
    device: str, shift: float | None, expected: float
) -> None:
    """
    Class A on the separated, touching, overlapping and corner-contact regimes.

    They take different paths: a positive distance comes from the fifteen sub-distances, a zero
    from the intersection test short-circuiting them, and a corner contact is the case where the
    two disagree if either is wrong about closed versus open triangles. ``findDistance`` matches on
    every one -- measured 1.00000000 for two spheres three apart, 0.00000000 for overlapping ones
    and 0.28284270 for two unit boxes offset by ``(1.2, 1.2)``, ``0.2 * sqrt(2)`` exactly, a value
    only a correct closest-feature search produces (a bounding-box answer would give 0.2).

    The unit-icosphere gaps (the second sphere ``shift`` along ``x``) are the regime the kernel's
    seeded running minimum could silently break: the two touch closest at a *vertex* of each, so
    the upper bound the vertex query derives is exactly the answer. The broad phase seeds its
    global running minimum with that bound, and seeded at exactly ``upper_bound ** 2`` the ``>=``
    prune discards the very pair achieving it and the call returns ``inf``, which is why the seed
    carries a relative bump. The sweep closes the gap to zero and reverses it into an overlap, so
    the bump is exercised at, above and below the boundary; the ``isfinite`` and ``face >= 0``
    asserts catch that pruning failure, which returns ``inf`` rather than a wrong number.
    """
    if shift is None:
        a_tm, b_tm = tm.creation.box(), tm.creation.box()
        b_tm.apply_translation([1.2, 1.2, 0.0])
    else:
        a_tm = tm.creation.icosphere(subdivisions=2, radius=1.0)
        b_tm = tm.creation.icosphere(subdivisions=2, radius=1.0)
        b_tm.apply_translation([shift, 0.0, 0.0])
    a_vertices_wp, a_faces_wp = _upload(a_tm, device)
    b_vertices_wp, b_faces_wp = _upload(b_tm, device)
    distance, face_a, face_b = od.proximity.mesh_to_mesh_distance(
        a_vertices_wp, a_faces_wp, b_vertices_wp, b_faces_wp
    )
    assert np.isfinite(distance), "the pair achieving the bound was pruned"
    assert face_a >= 0
    assert face_b >= 0
    assert np.isclose(distance, expected, rtol=1e-5, atol=1e-6)
    distance_ml = _meshlib_distance(a_tm, b_tm)
    assert np.isclose(distance, distance_ml, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("scale", [1.0, 1e-4])
def test_mesh_to_mesh_distance_is_scale_free_between_skew_edges(device: str, scale: float) -> None:
    """
    Not a library comparison: the crossed bars' edge-interior distance scales with the meshes.

    The bars' clearance (``0.8`` at unit scale, ``test_mesh_to_mesh_distance_matches_meshlib_
    where_no_vertex_wins``) is realised between the interiors of two skew edges, so it reaches the
    segment-segment solve's parallel test. At ``1e-4`` that test's ``|d0|^2 |d1|^2 sin^2`` is
    about ``1e-14``: an absolute ``1e-12`` tolerance there (the helper's former one) took the
    edges for parallel and returned ``1.479`` of the scale, the nearest vertex's distance (mutation
    probe, 1.85x the answer).
    """
    lower_tm, upper_tm = _crossed_bars(45.0)
    lower_tm.apply_scale(scale)
    upper_tm.apply_scale(scale)
    distance, _face_a, _face_b = od.proximity.mesh_to_mesh_distance(
        *_upload(lower_tm, device), *_upload(upper_tm, device)
    )
    assert np.isclose(distance, 0.8 * scale, rtol=1e-4, atol=0.0)


def test_mesh_to_mesh_distance_face_a_tie_break_is_the_lowest_index(device: str) -> None:
    """
    Not a library comparison: pins the documented ``face_a`` tie-break rule.

    Checked against the mesh's own topology, not against a single face the implementation
    happens to prefer. Two icospheres separated so they touch at a single vertex on each side put
    every face
    incident to that vertex -- six, at this subdivision -- in a genuine three-way-or-more tie
    for the global minimum: each of the six touches the other mesh through the identical shared
    point, so each has its own candidate pair at exactly the true minimum distance. The
    docstring promises ``face_a`` is the lowest index among a tied set; this computes that set
    from the mesh's own faces (which ones touch the closest vertex) and asserts the returned
    ``face_a`` is its minimum, rather than merely asserting it is *some* valid tied face.

    The walk publishes a running minimum across query-face threads via ``wp.atomic_min``
    so sibling threads can prune against it. Publishing the *exact* value would let a thread
    whose own tied candidate has a box gap equal to that value be pruned by the ``>=`` test
    before it reaches the leaf test -- and which of several tied threads loses that race would
    depend on scheduling order, breaking the documented guarantee. ``_GLOBAL_BEST_RELAX``
    (`kernels/proximity.py`) removes the possibility structurally: every publish is strictly
    looser than any tied candidate's exact box gap, so no tied thread can ever be pruned by
    another's publish regardless of interleaving -- which is what makes it sound to assert
    equality against a specific index rather than mere set membership.

    This assertion did not reproduce a wrong ``face_a`` when checked against a deliberately
    unrelaxed build on this hardware, at this scale and at a synthetic scale of 60 simultaneous
    tied clusters (360 tied faces) -- CUDA's block scheduling for these grid sizes appears to
    complete tied threads in an order that already favours the low index, so this is not a proven
    bug-catcher for that specific regression. It still pins a real, falsifiable claim (one of six
    plausible indices), which is why it stays as a positive-value test of the documented contract.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=2, radius=1.0)
    shifted_tm = tm.creation.icosphere(subdivisions=2, radius=1.0)
    shifted_tm.apply_translation([2.0, 0.0, 0.0])

    vertices_a = np.asarray(sphere_tm.vertices)
    faces_a = np.asarray(sphere_tm.faces)
    closest_vertex_a = int(np.argmax(vertices_a[:, 0]))
    tied_faces_a = np.flatnonzero((faces_a == closest_vertex_a).any(axis=1))
    assert tied_faces_a.size > 1  # a real multi-face tie, not a vacuous single-face one

    a_vertices_wp, a_faces_wp = numpy_to_warp(vertices_a, faces_a.ravel().astype(np.int32), device)
    b_vertices_wp, b_faces_wp = _upload(shifted_tm, device)
    for _ in range(5):
        distance, face_a, _face_b = od.proximity.mesh_to_mesh_distance(
            a_vertices_wp, a_faces_wp, b_vertices_wp, b_faces_wp
        )
        assert np.isclose(distance, 0.0, atol=1e-6)
        assert face_a == int(tied_faces_a.min())


@pytest.mark.parity(
    "mesh_to_mesh_distance",
    "pymeshlab",
    benchmarked=False,
    reason="Tested but not timed: get_hausdorff_distance samples one surface and "
    "queries the other, so its cost is set by samplenum rather than by the mesh, "
    "and it computes the max and the moments as well. meshlib is the timed oracle.",
)
@pytest.mark.parametrize(
    ("configuration", "expected"),
    [("crossed_bars", 0.8), ("vertex_witness", 2.0), ("rotated", None), ("overlap", 0.0)],
)
def test_mesh_to_mesh_distance_matches_pymeshlab(
    device: str, configuration: str, expected: float | None
) -> None:
    """
    Class B: the same minimum, against a sampled reference whose `min` bounds it from above.

    A second oracle for the group, and one that answers a different question than ``findDistance``
    does. ``get_hausdorff_distance`` samples mesh 0 and takes the *exact* point-to-surface distance
    of each sample to mesh 1, so its ``min`` is the smallest of those -- a real distance between the
    surfaces, hence an **upper bound** on their minimum, tight exactly when some sample lands on the
    witness. The named transform is that bound direction; it is asserted separately from the
    equality so a future sampling change degrades the tight assert and not the sound one.

    The bound is tight on all four configurations here, and for two different reasons worth keeping
    apart. For the convex pairs it is tight because the support point of a *polytope* in any
    direction is a vertex, so the witness is a sampled vertex whatever ``samplenum`` is -- measured
    identical at 1 000 and 100 000 samples, and 1.00361180 against ordito's 1.00361184 on the
    rotated pair, where no vertex is axis-aligned. For the crossed bars it is tight because the
    witness is a two-dimensional patch: the lower bar's top face and the upper bar's bottom face are
    parallel and overlap in projection, so face sampling cannot miss it. That second case is the one
    that makes this claim non-redundant with the vertex-only regime -- and note it also means the
    bars are *not* a fixture that separates a sampled reference from an exact one, which is why
    ``findDistance`` remains the oracle for
    [`test_mesh_to_mesh_distance_matches_meshlib_where_no_vertex_wins`][tests.test_proximity.test_mesh_to_mesh_distance_matches_meshlib_where_no_vertex_wins].

    Hence ``samplenum=1000``: measured on all four arms, the reference's ``min`` at 1 000 samples
    is the same double as at 3 000, 10 000 and 100 000, so the margins asserted below are unchanged
    by the smaller count.

    !!! warning "`maxdist` silently returns `inf` past its default cap"
        The default ``maxdist`` is a percentage of the bounding-box diagonal, and a pair separated
        further than it comes back with ``min`` of ``inf`` -- no exception, no warning. Measured:
        two unit spheres at a 2.0 gap read ``inf`` at every ``samplenum`` until ``maxdist`` is
        passed explicitly, at which point they read 2.00000000. So the ``vertex_witness`` row is
        exactly the configuration that a defaulted call reports as unreachable, and it is in the
        parametrization for that reason.
    """
    if configuration == "crossed_bars":
        a_tm, b_tm = _crossed_bars(45.0)
    else:
        a_tm = tm.creation.icosphere(subdivisions=3, radius=1.0)
        b_tm = tm.creation.icosphere(subdivisions=3, radius=1.0)
        if configuration == "rotated":
            b_tm.apply_transform(tm.transformations.rotation_matrix(0.37, [0.3, 1.0, 0.2]))
            b_tm.apply_translation([3.0, 0.0, 0.0])
        else:
            b_tm.apply_translation([4.0 if configuration == "vertex_witness" else 1.0, 0.0, 0.0])

    a_vertices_wp, a_faces_wp = _upload(a_tm, device)
    b_vertices_wp, b_faces_wp = _upload(b_tm, device)
    distance, _face_a, _face_b = od.proximity.mesh_to_mesh_distance(
        a_vertices_wp, a_faces_wp, b_vertices_wp, b_faces_wp
    )
    distance_prebuilt, _, _ = od.proximity.mesh_to_mesh_distance(
        a_vertices_wp,
        a_faces_wp,
        b_vertices_wp,
        b_faces_wp,
        mesh_b=wp.Mesh(b_vertices_wp, b_faces_wp),
    )
    assert distance_prebuilt == distance

    meshset_pml = ml.MeshSet()
    for mesh_tm in (a_tm, b_tm):
        meshset_pml.add_mesh(
            ml.Mesh(
                np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64),
                np.ascontiguousarray(mesh_tm.faces, dtype=np.int32),
            )
        )
    minimum_pml = float(
        meshset_pml.get_hausdorff_distance(
            sampledmesh=0,
            targetmesh=1,
            samplevert=True,
            sampleedge=True,
            sampleface=True,
            samplenum=1000,
            maxdist=ml.PureValue(1.0e6),
        )["min"]
    )

    assert np.isfinite(minimum_pml), "maxdist capped the search; see the warning above"
    if expected is not None:
        assert np.isclose(distance, expected, rtol=1e-5, atol=1e-6)
    assert minimum_pml >= distance - 1e-5  # a sampled minimum cannot beat the true one
    assert np.isclose(distance, minimum_pml, rtol=1e-5, atol=1e-6)


@pytest.mark.parity("mesh_to_mesh_distance", "manifold3d")
@pytest.mark.parametrize("offset", [2.05, 2.3, 3.0])
def test_mesh_to_mesh_distance_matches_manifold3d(device: str, offset: float) -> None:
    """
    The distance is Manifold's ``min_gap`` with a search length past it.

    Class A at ``1e-6``: ordito measures in ``float32``, Manifold in ``float64``. Two unit spheres
    a near, a middling and a far gap apart, the closest pair rotated off any face's axis.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=3)
    moved_tm = sphere_tm.copy()
    moved_tm.apply_transform(tm.transformations.rotation_matrix(0.3, [1.0, 2.0, 3.0]))
    moved_tm.apply_translation([offset, 0.1, 0.0])
    meshes_m3 = [
        m3.Manifold(
            m3.Mesh(
                vert_properties=np.array(mesh.vertices, dtype=np.float32),
                tri_verts=np.array(mesh.faces, dtype=np.uint32),
            )
        )
        for mesh in (sphere_tm, moved_tm)
    ]
    gap_m3 = meshes_m3[0].min_gap(meshes_m3[1], 10.0)
    distance, _, _ = od.proximity.mesh_to_mesh_distance(
        *numpy_to_warp(np.asarray(sphere_tm.vertices, np.float32), sphere_tm.faces, device),
        *numpy_to_warp(np.asarray(moved_tm.vertices, np.float32), moved_tm.faces, device),
    )
    assert gap_m3 > 0.0
    assert math.isclose(distance, gap_m3, rel_tol=0.0, abs_tol=1e-6)


@pytest.mark.parametrize("offset", [0.0, 100.0], ids=["origin", "off_origin"])
def test_triangles_farther_than_never_overstates(device: str, offset: float) -> None:
    """
    Not a library comparison: the filter is a proof, held against the exact distance it stands for.

    ``triangles_farther_than`` skips the ``float64`` distance of ``mesh_to_mesh_distance``'s
    candidates, so claiming a pair farther apart than it is loses the answer. Random pairs with
    triangle sizes from 1e-3 to 1, gaps from 1e-5 of that to a hundred times it and one in three
    triangles a needle, near the origin and far from it: no pair is certified past its own exact
    distance, or past anything a rounding under it. Non-vacuity: at half the distance most of the
    disjoint pairs are, which a filter that always answered "no" would fail.
    """
    rng = np.random.default_rng(0)
    n = 20_000
    size = 10.0 ** rng.uniform(-3.0, 0.0, size=(n, 1, 1))
    triangles = rng.normal(size=(n, 6, 3))
    triangles[::3, 1] = triangles[::3, 0] + 1e-3 * triangles[::3, 1]
    gap = 10.0 ** rng.uniform(-5.0, 2.0, size=(n, 1)) + rng.uniform(0.0, 3.0, size=(n, 1))
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    triangles[:, 3:] += (gap * direction)[:, None, :]
    corners_np = (triangles * size + offset).astype(np.float32)
    corners = [wp.array(corners_np[:, k], dtype=wp.vec3, device=device) for k in range(6)]
    distance_sq = wp.empty(n, dtype=wp.float32, device=device)
    wp.map(triangle_triangle_distance_sq, *corners, out=distance_sq)
    distance_sq_np = distance_sq.numpy()

    def certified_at(scale_sq: float) -> np.ndarray:
        limit = wp.array(distance_sq_np * scale_sq, dtype=wp.float32, device=device)
        certified = wp.empty(n, dtype=wp.bool, device=device)
        wp.map(triangles_farther_than, *corners, limit, out=certified)
        return certified.numpy()

    apart_np = distance_sq_np > 0.0
    assert 0.3 < apart_np.mean() < 1.0
    assert not certified_at(1.0).any()
    assert not certified_at(1.0 - 1e-7).any()
    assert certified_at(0.25)[apart_np].mean() > 0.9


@pytest.mark.parametrize("side", [8, 16, 32])
def test_mesh_to_mesh_distance_between_parallel_sheets(device: str, side: int) -> None:
    """
    Not a library comparison: the answer is exact by construction, and it used to be ``inf``.

    Two flat unit sheets, one lifted 0.3 in ``z``, so every closest pair is exactly 0.300000 and no
    reference is needed to know it. Every face of one achieves the minimum, so every one races to
    publish the limit the others prune against: a limit published exactly, or a sampled bound a
    rounding under the answer, prunes the winning pairs and leaves ``inf``.
    """
    positions = np.linspace(0.0, 1.0, side + 1)
    grid_x, grid_y = np.meshgrid(positions, positions, indexing="ij")
    vertices_np = np.stack([grid_x.ravel(), grid_y.ravel(), np.zeros(grid_x.size)], axis=1).astype(
        np.float64
    )
    corners = np.arange((side + 1) ** 2).reshape(side + 1, side + 1)
    lower_left, lower_right = corners[:-1, :-1], corners[1:, :-1]
    upper_right, upper_left = corners[1:, 1:], corners[:-1, 1:]
    faces_np = np.concatenate(
        [
            np.stack([lower_left, lower_right, upper_right], axis=-1).reshape(-1, 3),
            np.stack([lower_left, upper_right, upper_left], axis=-1).reshape(-1, 3),
        ]
    ).ravel()

    gap = 0.3
    sheet_vertices_wp, sheet_faces_wp = numpy_to_warp(
        vertices_np, faces_np.astype(np.int32), device
    )
    lifted_vertices_wp, lifted_faces_wp = numpy_to_warp(
        vertices_np + np.array([0.0, 0.0, gap]), faces_np.astype(np.int32), device
    )
    distance, face_a, face_b = od.proximity.mesh_to_mesh_distance(
        sheet_vertices_wp, sheet_faces_wp, lifted_vertices_wp, lifted_faces_wp
    )
    assert np.isclose(distance, gap, rtol=1e-6, atol=1e-7)
    assert face_a >= 0
    assert face_b >= 0


def test_mesh_to_mesh_distance_on_a_deep_bvh_with_a_crowded_leaf(device: str) -> None:
    """
    Not a library comparison: the answer is a point-to-plane distance, exact by construction.

    Mesh B is built so that its BVH is as deep as one gets and holds one leaf of 511 faces: every
    Warp BVH builder makes a node at depth 32 a leaf whatever its size, and these faces' centres put
    a row of 512 tiny triangles in one Morton cell (one key) at the end of a 30-step chain -- one
    triangle in each cell whose index has a single bit set, plus one in the far corner cell to fix
    the normalisation -- so the row's node sits at that depth. The walk's 32-entry stack has to hold
    a branch a level, and its leaf loop every face of the row. Mesh A is one large triangle tilted
    over the row, so the closest pair is unique: the row's last triangle, last in the leaf too.
    """
    chain = [(np.eye(3)[axis] * 2**bit + 0.5) for bit in range(10) for axis in range(3)] + [
        np.full(3, 1023.5)
    ]
    row = [np.array([0.2 + k * 1e-3, 0.5, 0.25]) for k in range(512)]
    corner = np.array([[-1e-4, -1e-4, 0.0], [1e-4, -1e-4, 0.0], [0.0, 1e-4, 0.0]])
    vertices_np = np.concatenate([centre + corner for centre in chain + row]).astype(np.float32)
    faces_np = np.arange(vertices_np.shape[0], dtype=np.int32)
    tilted_np = np.array([[0.1, 0.4, 0.0], [0.9, 0.4, 0.0], [0.5, 0.7, 0.0]])
    tilted_np[:, 2] = 0.36 - 0.1 * tilted_np[:, 0]
    tilted_np = tilted_np.astype(np.float32)
    normal_np = np.cross(tilted_np[1] - tilted_np[0], tilted_np[2] - tilted_np[0]).astype(
        np.float64
    )
    normal_np /= np.linalg.norm(normal_np)
    gaps_np = np.abs((vertices_np[3 * len(chain) :].astype(np.float64) - tilted_np[0]) @ normal_np)
    winner = len(chain) + int(np.argmin(gaps_np)) // 3
    assert winner == len(chain) + len(row) - 1

    tilted_vertices_wp, tilted_faces_wp = numpy_to_warp(
        tilted_np, np.arange(3, dtype=np.int32), device
    )
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    distance, face_a, face_b = od.proximity.mesh_to_mesh_distance(
        tilted_vertices_wp, tilted_faces_wp, vertices_wp, faces_wp
    )
    assert np.isclose(distance, gaps_np.min(), rtol=1e-5, atol=0.0)
    assert face_a == 0
    assert face_b == winner


@pytest.mark.parametrize("lattice", [False, True], ids=["boxes", "lattice"])
@pytest.mark.parametrize("prebuilt", [False, True], ids=["arrays", "prebuilt"])
@pytest.mark.parametrize("shift", [0.7, 1.3], ids=["crossing", "apart"])
def test_mesh_to_mesh_distance_of_cropped_meshes_matches(
    device: str, shift: float, prebuilt: bool, lattice: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: cropping two large meshes to their overlap leaves the answer alone.

    The library comparisons run below the size at which the faces far from the other mesh's box are
    dropped, so here that size is lowered to zero. The kept faces are renumbered, so ``face_a`` is
    what a lost index map would change. Where the meshes cross, ``face_a`` is also held against the
    lowest face [`collision_masks`][ordito.intersection.collision_masks] flags. ``lattice`` lowers
    the gates of the lattice of covered cells too, which a call on CUDA with no tree takes.
    """
    if lattice:
        monkeypatch.setattr(_common, "_OVERLAP_CELLS_FROM_FACES", 0)
        monkeypatch.setattr(_common, "_OVERLAP_CELLS_FROM_FACES_EACH", 0)
        monkeypatch.setattr(_common, "_OVERLAP_CELLS_MIN", 1)
    first_tm = tm.creation.icosphere(subdivisions=4, radius=1.0)
    first_tm.apply_transform(tm.transformations.rotation_matrix(0.3, [1.0, 2.0, 3.0]))
    second_tm = first_tm.copy()
    second_tm.apply_transform(tm.transformations.rotation_matrix(0.5, [3.0, 1.0, 2.0]))
    second_tm.apply_translation([2.0 * shift, 0.0, 0.0])
    arrays = (*_upload(first_tm, device), *_upload(second_tm, device))
    mesh_b = wp.Mesh(points=arrays[2], indices=arrays[3]) if prebuilt else None
    whole = od.proximity.mesh_to_mesh_distance(*arrays, mesh_b=mesh_b)
    assert (whole[0] == 0.0) == (shift < 1.0)
    if shift < 1.0:
        mask_a, _mask_b = od.intersection.collision_masks(*arrays)
        assert whole[1] == int(np.flatnonzero(mask_a.numpy())[0]) > 0

    kept: list[int] = []
    crop_to_overlap = _common.crop_to_overlap

    def recorded(*args: Any, **kwargs: Any) -> Any:
        crop = crop_to_overlap(*args, **kwargs)
        assert crop is not None
        kept.append(crop[0][0].size // 3)
        return crop

    monkeypatch.setattr(od.proximity, "_CROP_FROM_FACES", 0)
    monkeypatch.setattr(od.proximity, "_CROP_FROM_FACES_WITH_TREE", 0)
    monkeypatch.setattr(od.proximity, "crop_to_overlap", recorded)
    cropped = od.proximity.mesh_to_mesh_distance(*arrays, mesh_b=mesh_b)
    assert cropped[:2] == whole[:2]
    assert kept[0] < 0.75 * len(first_tm.faces)


def test_mesh_to_mesh_distance_upper_bound_and_edge_cases(device: str) -> None:
    """
    Not a library comparison: what ``upper_bound`` does, including when it is wrong.

    A sound bound must not change the answer, and a **too-small** one is documented to give a wrong
    answer rather than a slow one -- so that is asserted, because a silent contract is worse than a
    loud one and a reader deserves to see the failure mode demonstrated. An empty mesh returns
    ``inf`` with no witness.
    """
    lower_tm, upper_tm = _crossed_bars(45.0)
    lower_vertices_wp, lower_faces_wp = _upload(lower_tm, device)
    upper_vertices_wp, upper_faces_wp = _upload(upper_tm, device)
    exact, _face_a, _face_b = od.proximity.mesh_to_mesh_distance(
        lower_vertices_wp, lower_faces_wp, upper_vertices_wp, upper_faces_wp
    )
    generous, _a, _b = od.proximity.mesh_to_mesh_distance(
        lower_vertices_wp, lower_faces_wp, upper_vertices_wp, upper_faces_wp, upper_bound=10.0
    )
    assert np.isclose(generous, exact, rtol=1e-6)

    # Documented: a bound below the true distance culls the winning pair.
    starved, _a, _b = od.proximity.mesh_to_mesh_distance(
        lower_vertices_wp, lower_faces_wp, upper_vertices_wp, upper_faces_wp, upper_bound=0.0
    )
    assert starved > exact

    empty_vertices_wp = wp.zeros(0, dtype=wp.vec3, device=device)
    empty_faces_wp = warp_empty(0, wp.int32, device)
    assert od.proximity.mesh_to_mesh_distance(
        lower_vertices_wp, lower_faces_wp, empty_vertices_wp, empty_faces_wp
    ) == (math.inf, -1, -1)
    with pytest.raises(ValueError, match="upper_bound must be non-negative"):
        od.proximity.mesh_to_mesh_distance(
            lower_vertices_wp, lower_faces_wp, upper_vertices_wp, upper_faces_wp, upper_bound=-1.0
        )


@pytest.mark.parity("closest_point_on_edges", "pyvista")
def test_closest_point_on_edges_matches_pyvista(
    device: str, unit_box: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class A: distances and closest points against VTK's wireframe query, plus a brute-force argmin.

    The edge set is ``unit_box``'s 12 creases -- a real edge set rather than random segments,
    because the interesting queries are the ones whose answer is a shared *vertex* of two edges,
    which is where a wireframe query differs from a surface one. VTK's ``find_closest_cell`` on a
    one-cell-per-edge ``PolyData`` is exact here (probed at 0.0 distance error).

    The **edge id is compared only where the minimum is unique.** On any edge set sharing vertices,
    several edges achieve the minimum for a query near a shared vertex: measured on a random
    400-edge set, 144 of 500 queries had 2-5 tied edges and every disagreement was a tie to 4.5e-08.
    So the id claim is that the returned edge *achieves* the minimum, which is tie-robust, plus an
    equality on the queries whose argmin is unique.
    """
    mesh_tm, _ = unit_box
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    edges_wp = od.seams.crease_edges(
        *numpy_to_warp(vertices_np, np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1), device)
    )
    edges_np = edges_wp.numpy()
    assert edges_wp.shape[0] == 12  # the box's creases, and non-empty before anything is compared

    rng = np.random.default_rng(21)
    queries_np = (rng.random((200, 3)) * 1.6 - 0.3).astype(np.float32)
    queries_wp = points_to_warp(queries_np, device)
    vertices_wp = points_to_warp(vertices_np, device)

    closest_wp, distance_wp, edge_id_wp = od.proximity.closest_point_on_edges(
        vertices_wp, edges_wp, queries_wp
    )
    all_distance_np, nearest_np, closest_np = _closest_on_edges_np(
        vertices_np.astype(np.float32), edges_np, queries_np
    )
    minimum_np = all_distance_np[np.arange(queries_np.shape[0]), nearest_np]

    assert np.allclose(distance_wp.numpy(), minimum_np, rtol=1e-5, atol=1e-5)
    assert np.allclose(closest_wp.numpy(), closest_np, rtol=1e-5, atol=1e-5)

    # The returned edge achieves the minimum, whether or not it is the argmin NumPy picked.
    edge_id_np = edge_id_wp.numpy()
    assert np.all(edge_id_np >= 0)
    achieved_np = all_distance_np[np.arange(queries_np.shape[0]), edge_id_np]
    assert np.allclose(achieved_np, minimum_np, rtol=1e-5, atol=1e-5)
    unique_np = (np.abs(all_distance_np - minimum_np[:, None]) < 1e-6).sum(1) == 1
    assert unique_np.sum() > 100  # most queries have a unique nearest edge, so this is not vacuous
    assert np.array_equal(edge_id_np[unique_np], nearest_np[unique_np])

    # VTK: one line cell per edge, so the cell id is the edge id.
    cells_np = np.hstack([np.full((edges_wp.shape[0], 1), 2), edges_np]).astype(np.int64).ravel()
    wireframe_pv = pv.PolyData(vertices_np, lines=cells_np)
    assert wireframe_pv.n_cells == edges_wp.shape[0]
    cell_pv, point_pv = cast(
        "tuple[NDArray[np.int_], NDArray[np.float64]]",
        wireframe_pv.find_closest_cell(queries_np.astype(np.float64), return_closest_point=True),
    )
    assert np.allclose(
        np.linalg.norm(np.asarray(point_pv) - queries_np, axis=1), minimum_np, rtol=1e-5, atol=1e-5
    )
    assert np.allclose(
        all_distance_np[np.arange(queries_np.shape[0]), np.asarray(cell_pv)],
        minimum_np,
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parity(
    "closest_point_on_edges",
    "meshlib",
    benchmarked=False,
    reason="findProjectionOnMeshEdges answers one query per call, so a batched row would time a "
    "Python loop over the query set rather than the traversal; pyvista's find_closest_cell is "
    "batched and carries the timed row for this group.",
)
def test_closest_point_on_edges_matches_meshlib(
    device: str, unit_box: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class B: the same distances as ``findProjectionOnMeshEdges`` after a square root.

    Separate from the VTK comparison because this is the reference that cannot be benchmarked -- one
    query per call -- and because its input is a *mesh plus an edge subset* rather than a standalone
    wireframe: ``AABBTreePolyline3(mesh, UndirectedEdgeBitSet)`` is how a crease set is expressed
    there, so the set has to be translated edge by edge through ``topology.findEdge``. The result's
    ``distSq`` is squared, which is the named transform.

    ``upDistLimitSq`` is passed as float32's max rather than ``inf``: an infinite limit segfaults
    inside MeshLib's projection code, which is a crash rather than an
    exception.
    """
    mesh_tm, _ = unit_box
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    edges_wp = od.seams.crease_edges(
        *numpy_to_warp(vertices_np, np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1), device)
    )
    edges_np = edges_wp.numpy()
    assert edges_wp.shape[0] == 12

    rng = np.random.default_rng(22)
    queries_np = (rng.random((64, 3)) * 1.6 - 0.3).astype(np.float32)
    _all_distance_np, nearest_np, _closest_np = _closest_on_edges_np(
        vertices_np.astype(np.float32), edges_np, queries_np
    )
    minimum_np = _all_distance_np[np.arange(queries_np.shape[0]), nearest_np]

    _closest_wp, distance_wp, _edge_wp = od.proximity.closest_point_on_edges(
        points_to_warp(vertices_np, device), edges_wp, points_to_warp(queries_np, device)
    )

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    crease_ml = mm.UndirectedEdgeBitSet()
    crease_ml.resize(mesh_ml.topology.undirectedEdgeSize())
    for edge_np in edges_np:
        edge_id_ml = mesh_ml.topology.findEdge(
            mm.VertId(int(edge_np[0])), mm.VertId(int(edge_np[1]))
        )
        assert edge_id_ml.valid()
        crease_ml.set(edge_id_ml.undirected())
    tree_ml = mm.AABBTreePolyline3(mesh_ml, crease_ml)
    distance_ml = np.array(
        [
            float(
                np.sqrt(
                    mm.findProjectionOnMeshEdges(
                        mm.Vector3f(*query_np.tolist()),
                        mesh_ml,
                        tree_ml,
                        float(np.finfo(np.float32).max),
                    ).distSq
                )
            )
            for query_np in queries_np
        ]
    )
    assert np.allclose(distance_ml, minimum_np, rtol=1e-5, atol=1e-5)
    assert np.allclose(distance_wp.numpy(), distance_ml, rtol=1e-5, atol=1e-5)


@pytest.mark.parity(
    "closest_point_on_edges",
    "pytorch3d",
    benchmarked=False,
    reason="point_mesh_edge_distance reads Meshes.edges_packed -- the mesh's whole undirected edge "
    "set -- and takes no edge subset, so it cannot be handed the crease set both rows of the "
    "closest_point_on_edges group share. A row would price a 19.6x larger input on "
    "bunny_decimated (24 363 edges against 1 242 creases) and 76.9x on bunny (104 288 against "
    "1 357) under that group's name. The values are still comparable on the full edge set, which "
    "is what this test does.",
)
def test_closest_point_on_edges_matches_pytorch3d(device: str) -> None:
    """
    Class B: ``loss.point_mesh_edge_distance`` minus its edge-to-point half is ordito's answer.

    The same decomposition as ``tests/test_metrics.py``'s ``point_mesh_face_distance`` pair and the
    same measured restriction. pytorch3d returns the sum of two squared means over
    ``Meshes.edges_packed`` -- point-to-segment, which is what ``closest_point_on_edges`` computes,
    and **edge-to-point**, the minimum over the cloud per edge -- and ordito has no counterpart for
    the second, so only the forward half is compared.

    The point-to-segment table is exact rather than a port: clamping the projection parameter to
    ``[0, 1]`` *is* the algorithm, with no region classification to get wrong. It reproduces
    pytorch3d's whole scalar to **9.7e-10** when its two directions are summed, which is what
    licenses the subtraction; ordito's forward mean then lands 4.9e-08 from its forward column.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=3)
    rng = np.random.default_rng(5)
    queries_np = (rng.normal(size=(300, 3)) * 0.9).astype(np.float32)
    mesh_p3d = trimesh_to_pytorch3d(mesh_tm, device)
    scalar_p3d = float(
        p3d_loss.point_mesh_edge_distance(mesh_p3d, points_to_pytorch3d(queries_np, device=device))
    )
    edges_t = mesh_p3d.edges_packed()
    assert edges_t is not None
    edges_p3d = edges_t.cpu().numpy()

    starts_np = np.asarray(mesh_tm.vertices[edges_p3d[:, 0]], dtype=np.float64)
    directions_np = np.asarray(mesh_tm.vertices[edges_p3d[:, 1]], dtype=np.float64) - starts_np
    parameters_np = np.clip(
        np.einsum("ijk,jk->ij", queries_np[:, None, :] - starts_np, directions_np)
        / np.einsum("jk,jk->j", directions_np, directions_np),
        0.0,
        1.0,
    )
    squared_np = np.sum(
        (queries_np[:, None, :] - (starts_np + parameters_np[..., None] * directions_np)) ** 2,
        axis=-1,
    )
    forward_np, backward_np = squared_np.min(axis=1).mean(), squared_np.min(axis=0).mean()

    assert np.allclose(scalar_p3d, forward_np + backward_np, rtol=1e-6, atol=0.0)

    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    edges_wp, _ = od.edges.edges_unique(faces_wp)
    _, distances_wp, _ = od.proximity.closest_point_on_edges(
        vertices_wp, edges_wp, points_to_warp(queries_np, device)
    )

    assert np.allclose(
        float((distances_wp.numpy().astype(np.float64) ** 2).mean()),
        scalar_p3d - backward_np,
        rtol=1e-5,
        atol=1e-7,
    )


def test_closest_point_on_edges_max_dist_and_degenerate(device: str) -> None:
    """
    Not a library comparison: the ``max_dist`` cutoff, the empty inputs and the column guard.

    A miss reports the query itself with ``max_dist`` and ``-1``, matching
    ``closest_point_on_mesh``'s kernel-level convention -- pinned here because a caller reading only
    the distance would otherwise see a plausible number for a query that found nothing.
    """
    vertices_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 5.0, 0.0]], dtype=np.float32)
    edges_np = np.array([[0, 1], [0, 2]], dtype=np.int32)
    vertices_wp = points_to_warp(vertices_np, device)
    edges_wp = odt.as_array2d(wp.array(edges_np, dtype=wp.int32, device=device), wp.int32)
    # The second query is 0.9 from the y-axis edge and 3.0 from the x-axis one, so a 0.5 cutoff
    # rejects both. (At x = 0.5 it would sit at *exactly* 0.5 and be accepted -- the test is
    # inclusive, like every other distance bound here.)
    queries_np = np.array([[0.5, 0.1, 0.0], [0.9, 3.0, 0.0]], dtype=np.float32)
    queries_wp = points_to_warp(queries_np, device)

    closest_wp, distance_wp, edge_id_wp = od.proximity.closest_point_on_edges(
        vertices_wp, edges_wp, queries_wp, max_dist=0.5
    )
    assert np.array_equal(edge_id_wp.numpy(), np.array([0, -1]))
    assert np.isclose(distance_wp.numpy()[0], 0.1, rtol=1e-5, atol=1e-5)
    assert distance_wp.numpy()[1] == np.float32(0.5)  # the cutoff itself, on a miss
    assert np.allclose(closest_wp.numpy()[1], queries_np[1])  # and the query point itself

    empty_closest_wp, empty_distance_wp, empty_edge_wp = od.proximity.closest_point_on_edges(
        vertices_wp, edges_wp, warp_empty(0, wp.vec3, device)
    )
    assert empty_closest_wp.shape == (0,)
    assert empty_distance_wp.shape == (0,)
    assert empty_edge_wp.shape == (0,)

    no_edges_wp = odt.as_array2d(warp_empty((0, 2), wp.int32, device), wp.int32)
    _closest_wp, distance_wp, edge_id_wp = od.proximity.closest_point_on_edges(
        vertices_wp, no_edges_wp, queries_wp
    )
    assert np.all(np.isinf(distance_wp.numpy()))
    assert np.all(edge_id_wp.numpy() == -1)

    with pytest.raises(ValueError, match="shape \\(k, 2\\)"):
        od.proximity.closest_point_on_edges(
            vertices_wp,
            odt.as_array2d(wp.zeros((2, 3), dtype=wp.int32, device=device), wp.int32),
            queries_wp,
        )


@pytest.mark.parametrize("scale", [1.0, 1e-5])
def test_closest_point_on_edges_is_scale_free(device: str, scale: float) -> None:
    """
    Not a library comparison: a short edge's closest point is the exhaustive NumPy projection's.

    Queries around an edge of length ``scale``, against ``_closest_on_edges_np``. At ``1e-5`` the
    squared length is ``1e-10``: the segment parameter's former floor of ``1e-8`` on it pulled
    every projection to within 1 % of the first endpoint (mutation probe: distance 5x the answer
    at the edge's middle).
    """
    vertices_np = np.array([[0.0, 0.0, 0.0], [scale, 0.0, 0.0]], dtype=np.float32)
    edges_np = np.array([[0, 1]], dtype=np.int32)
    queries_np = (
        np.array([[0.5, 0.1, 0.0], [0.25, 0.0, 0.3], [0.9, -0.2, 0.1], [1.5, 0.1, 0.0]]) * scale
    ).astype(np.float32)
    edges_wp = odt.as_array2d(wp.array(edges_np, dtype=wp.int32, device=device), wp.int32)
    closest_wp, distance_wp, edge_id_wp = od.proximity.closest_point_on_edges(
        points_to_warp(vertices_np, device), edges_wp, points_to_warp(queries_np, device)
    )
    all_distance_np, _nearest_np, closest_np = _closest_on_edges_np(
        vertices_np, edges_np, queries_np
    )
    assert np.array_equal(edge_id_wp.numpy(), np.zeros(4, dtype=np.int32))
    assert np.allclose(distance_wp.numpy(), all_distance_np[:, 0], rtol=1e-5, atol=0.0)
    assert np.allclose(closest_wp.numpy(), closest_np, rtol=1e-5, atol=1e-6 * scale)


def test_normals_at_closest_faces_surface(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    mesh_tm, mesh_wp = sphere_irregular
    points_np, face_ids_np = tm.sample.sample_surface(mesh_tm, 24, seed=3)[:2]
    expected_normals_np = mesh_tm.face_normals[face_ids_np].astype(np.float32)

    points_wp = points_to_warp(points_np, mesh_wp.device)
    normals_wp = od.proximity.normals_at_closest_faces(mesh_wp, points_wp).numpy()
    assert np.allclose(normals_wp, expected_normals_np, rtol=1e-5, atol=1e-5)


def test_normals_at_closest_faces_empty(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """Not a library comparison: no queries give no normals, and no faces NaN, not a segfault."""
    _, mesh_wp = sphere_irregular
    points_wp = warp_empty(0, wp.vec3, mesh_wp.device)
    assert od.proximity.normals_at_closest_faces(mesh_wp, points_wp).shape == (0,)
    # A zero-face wp.Mesh is unsafe to build on CUDA, so this half is CPU-only by construction,
    # not by a `device` fixture choice: reproducing the crash this guards against needs the real
    # object, and building it on CUDA would corrupt allocator state rather than reproduce anything.
    cpu = wp.get_device("cpu")
    empty_mesh = wp.Mesh(
        points=wp.zeros(1, dtype=wp.vec3, device=cpu), indices=warp_empty(0, wp.int32, cpu)
    )
    points_wp = wp.array(np.zeros((2, 3), dtype=np.float32), dtype=wp.vec3, device=cpu)
    normals_wp = od.proximity.normals_at_closest_faces(empty_mesh, points_wp)
    assert normals_wp.shape == (2,)
    assert np.all(np.isnan(normals_wp.numpy()))


@pytest.mark.parametrize(
    ("mesh_name", "compare_pymeshlab"),
    [("sphere_irregular_hollow", False), ("torus_irregular", True)],
)
@pytest.mark.parity("signed_distance_on_mesh", "pymeshlab", "igl", "open3d")
def test_signed_distance_on_mesh_matches_pymeshlab_igl_and_open3d(
    request: pytest.FixtureRequest, mesh_name: str, compare_pymeshlab: bool
) -> None:
    """
    Three more sign rules that nevertheless return the same signed number on watertight input.

    The fixture set is chosen to put the normal-based rules under load rather than to flatter them:
    ``sphere_irregular_hollow`` has a cavity, so points inside it have a nearest face whose normal
    faces the other way from the outer shell's, and ``torus_irregular`` is genus 1, where a point in
    the hole is outside the solid but surrounded by surface. Both are exactly where a normal-based
    sign is supposed to be unreliable -- and where a parity rule is exactly what should *not* fail.
    Every comparison asserts the signs equal, then the values.

    **pymeshlab, Class A**: a **third** sign convention. ordito's default mode casts perturbed
    parity rays and MeshLab signs by the dot product with the *closest point's normal*, so a priori
    this is the pair most at risk of a systematic sign flip. On ``torus_irregular`` it does not
    flip: sign agreement **400 / 400** and the signed values match to **1.1e-07**, so the assert is
    a direct ``allclose`` with no transform on the value at all (the comment below says why the two
    spheres are not compared). Two
    named transforms on the *plumbing*, not the value: the query points go in as a second,
    face-less mesh (``measuremesh=1``, ``refmesh=0``) and the answer is read off that mesh's
    ``vertex_scalar_array()``. ``signeddist=True`` is what makes it signed rather than absolute, and
    is the parameter the benchmark passes.

    **igl, Class A, with a named choice of oracle**: a direct ``allclose`` against the pseudonormal
    sign type. igl's angle-weighted pseudonormal sign is a *fourth* rule beside ordito's parity
    rays, trimesh's and MeshLab's closest-point normal, and on these three watertight fixtures it
    agrees with ordito on every sign and to 2.5-3.2e-07 in value -- so the comparison needs no
    transform. The named choice is
    *which* ``sign_type`` is the oracle, and it is not free: for both ``WINDING_NUMBER`` and
    ``FAST_WINDING_NUMBER`` igl returns ``(1 - 2 * w) * d`` with ``w`` the **continuous** winding
    number, not ``sign(1 - 2 * w) * d``. Its magnitude is therefore ``|d|`` only where ``w`` is
    exactly 0 or 1 and is scaled down near the surface -- measured on ``bunny_decimated``, ``|S|``
    departs from the pseudonormal type's by 2.7e-2 of the bbox diagonal where the pseudonormal type
    agrees with ordito to 8e-8. So the winding types cannot be compared on value at all, and the
    benchmark's ``sign_mode="winding"`` igl row is a cost comparison only.

    **open3d, Class A**: Embree's ``compute_signed_distance`` signs by counting ray crossings --
    the same rule as ordito's default ``"parity"`` mode -- and uses the same Warp-SDF orientation
    (negative inside), so no transform is needed on either the sign or the value: every sign equal
    and the values within 3.0-4.5e-07 on the three fixtures.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    points_np = _queries_in_box_np(mesh_tm, 400, seed=4)
    points_wp = points_to_warp(points_np, mesh_wp.device)
    signed_np = od.proximity.signed_distance_on_mesh(
        mesh_wp.points, mesh_wp.indices, points_wp
    ).numpy()

    # pymeshlab is the inaccurate side on both irregular spheres, where igl, open3d and ordito
    # agree to 3e-7: 7.0e-4 off igl's exact pseudonormal distance on ``sphere_irregular``'s
    # needles, and on ``sphere_irregular_hollow`` one query of 400 signed wrongly (+0.249 against
    # -0.249): its sign is the closest face's normal, which a concave edge or vertex as the closest
    # feature defeats. On ``torus_irregular`` it agrees to 1.1e-7, so that is where it is compared.
    if compare_pymeshlab:
        meshset_pml = trimesh_to_pymeshlab(mesh_tm)
        meshset_pml.add_mesh(ml.Mesh(vertex_matrix=np.ascontiguousarray(points_np)))
        meshset_pml.compute_scalar_by_distance_from_another_mesh_per_vertex(
            measuremesh=1, refmesh=0, signeddist=True
        )
        signed_pml = np.asarray(meshset_pml.current_mesh().vertex_scalar_array())
        assert np.array_equal(np.sign(signed_np), np.sign(signed_pml))
        assert np.allclose(signed_np, signed_pml, rtol=1e-5, atol=1e-5)

    signed_igl, _, _, _ = igl.signed_distance(
        np.ascontiguousarray(points_np), *mesh_igl(mesh_tm), igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
    )
    assert np.array_equal(np.sign(signed_np), np.sign(signed_igl))
    assert np.allclose(signed_np, signed_igl, rtol=1e-5, atol=1e-5)

    scene_o3d = o3d.t.geometry.RaycastingScene()
    scene_o3d.add_triangles(trimesh_to_open3d_t(mesh_tm))
    signed_o3d = scene_o3d.compute_signed_distance(
        o3d.core.Tensor(np.ascontiguousarray(points_np, dtype=np.float32))  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults
    ).numpy()
    assert np.array_equal(np.sign(signed_np), np.sign(signed_o3d))
    assert np.allclose(signed_np, signed_o3d, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", _SIGNED_DISTANCE_MESHES)
@pytest.mark.parity("signed_distance_on_mesh", "meshlib", "trimesh")
def test_signed_distance_on_mesh_matches_meshlib(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A, sign included: MeshLib shares ordito's convention exactly; Class B against trimesh.

    ``findSignedDistances(refMesh, testPoints)`` is the batched form and the one used here; the
    per-query ``signedDistanceToMesh`` gives the identical numbers. Both are **negative inside**,
    which is Warp's SDF convention and open3d's, against trimesh's opposite one -- so this pair
    needs no negation and is asserted without one, which is what makes it a check on the sign rather
    than a restatement of it.

    Two options that had to be set rather than accepted. ``maxDistSq`` defaults to ``FLT_MAX`` but
    ``nullOutsideMinMax`` is ``True``, so a query outside the band comes back as a null rather than
    a distance; and ``signMode`` defaults to ``ProjectionNormal``, which is neither of ordito's two
    modes by construction. Measured on ``cave_cube``, all three of ``ProjectionNormal``,
    ``WindingRule`` and ``HoleWindingRule`` agreed with ordito's parity mode to **0.0** on 300
    queries spanning the cavity, so the default is used; on the irregular fixtures it agrees on
    every sign and to 3.1e-07 / 3.6e-07 (``sphere_irregular`` / ``_hollow``). A cavity is what
    makes that non-trivial, since a convex mesh cannot separate a projection-normal sign from a
    parity one.

    trimesh is positive *inside*, ordito negative, so it is compared under a sign negation (the
    named transform). On a watertight mesh the ray-parity default and ``sign_mode="winding"`` must
    both match it, and between themselves only the sign may differ: the unsigned distance is the
    same query (ordito against ordito).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    points_np = _queries_in_bounds_np(mesh_tm, 200, seed=42)
    points_wp = points_to_warp(points_np, mesh_wp.device)

    cloud_ml = mn.pointCloudFromPoints(cast("Buffer", np.ascontiguousarray(points_np)))
    distances_ml = meshlib_scalars_to_numpy(
        mm.findSignedDistances(trimesh_to_meshlib(mesh_tm), cloud_ml.points)
    )
    distances_wp = od.proximity.signed_distance_on_mesh(
        mesh_wp.points, mesh_wp.indices, points_wp
    ).numpy()

    assert (distances_ml < 0).any()  # non-vacuity: some query is inside, so the sign is exercised
    assert (distances_ml > 0).any()
    assert np.allclose(distances_wp, distances_ml, rtol=1e-5, atol=1e-5)
    # The convention, stated as an assert: trimesh's sign is the other one, in both sign modes.
    negated_tm = -tm_proximity.signed_distance(mesh_tm, points_np)
    winding_wp = od.proximity.signed_distance_on_mesh(
        mesh_wp.points, mesh_wp.indices, points_wp, sign_mode="winding"
    ).numpy()
    assert np.allclose(distances_wp, negated_tm, rtol=1e-5, atol=1e-5)
    assert np.allclose(winding_wp, negated_tm, rtol=1e-5, atol=1e-5)
    assert np.allclose(np.abs(distances_wp), np.abs(winding_wp), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", _SIGNED_DISTANCE_MESHES_TORUS)
@pytest.mark.parity("signed_distance_on_mesh", "pyvista")
def test_signed_distance_on_mesh_matches_pyvista(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A: ``vtkImplicitPolyDataDistance`` is an exact SDF and shares ordito's sign convention.

    This is the strongest pyvista row in the suite and the reason the registration was worth having:
    negative inside on both sides with no negation, correlation 1.0000000, **max absolute difference
    4.1e-07 to 4.6e-07** and identical signs on 400 queries on each fixture. It comes back float64,
    so the residual is ordito's ``float32`` vertex buffer.

    Not to be confused with vedo's ``Mesh.signed_distance``, which is ``vtkSignedDistance`` -- a
    tangent-plane point-cloud estimator that correlates 0.956 with a max absolute difference of
    0.375 on the same input, and is a class-D row rather than this one.

    The three fixtures are the ones a parity sign rule must not fail on, as in the open3d
    comparison above; ``sphere_irregular_hollow``'s cavity is signed *outside* by both libraries.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    rng = np.random.default_rng(5)
    centre_np = mesh_tm.bounds.mean(axis=0)
    extent_np = 1.4 * (mesh_tm.bounds[1] - mesh_tm.bounds[0])
    points_np = centre_np - 0.5 * extent_np + rng.random((400, 3)) * extent_np

    signed_pv = np.asarray(
        points_to_pyvista(points_np)
        .compute_implicit_distance(trimesh_to_pyvista(mesh_tm))
        .point_data["implicit_distance"]
    )
    # Both signs present, so the sign comparison is not riding on a constant.
    assert (signed_pv < 0).any()
    assert (signed_pv > 0).any()

    points_wp = points_to_warp(points_np, mesh_wp.device)
    signed_wp = od.proximity.signed_distance_on_mesh(mesh_wp.points, mesh_wp.indices, points_wp)

    assert np.array_equal(np.sign(signed_wp.numpy()), np.sign(signed_pv))
    assert np.allclose(signed_wp.numpy(), signed_pv, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular_hollow", "saddle_graded"])
def test_signed_distance_on_mesh_winding_sign_matches_exact_winding_number(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    The builtin's Barnes-Hut sign must match thresholding the exact solid-angle sum.

    This is the property that makes ``sign_mode="winding"`` worth having: it holds on the open
    fixture (``saddle_graded``) too, where ray parity has no principled answer.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    rng = np.random.default_rng(7)
    lower_np, upper_np = mesh_tm.bounds
    points_np = rng.uniform(lower_np, upper_np, size=(500, 3))
    points_wp = points_to_warp(points_np, mesh_wp.device)

    inside_wp = (
        od.proximity.signed_distance_on_mesh(
            mesh_wp.points, mesh_wp.indices, points_wp, sign_mode="winding"
        ).numpy()
        < 0.0
    )
    inside_exact = (
        od.proximity.winding_number(mesh_wp.points, mesh_wp.indices, points_wp).numpy() > 0.5
    )
    assert np.array_equal(inside_wp, inside_exact)


def _shell_queries_np(mesh_tm: tm.Trimesh, n: int, seed: int) -> np.ndarray:
    """
    Draw ``n`` queries off the surface: sample points pushed along their face normals.

    The offset is normal with a standard deviation of 5 % of the mesh's scale, so the points sit on
    both sides of the surface and close enough that its edges and corners, not only its faces, are
    the closest features of many of them -- where the pseudonormal sign is decided.
    """
    rng = np.random.default_rng(seed)
    points_np, faces_np = tm.sample.sample_surface(mesh_tm, n, seed=seed)[:2]
    offsets_np = rng.normal(0.0, 0.05 * mesh_tm.scale, (n, 1))
    return points_np + mesh_tm.face_normals[faces_np] * offsets_np


@pytest.mark.parametrize(
    ("case", "doubt"),
    [
        ("closed", None),
        ("open", None),
        ("open", 0.2),
        ("threshold", None),
        ("max_dist", None),
        ("held", None),
    ],
)
def test_signed_distance_on_mesh_winding_split_is_the_one_walk_s(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
    sphere_irregular_cap: tuple[tm.Trimesh, wp.Mesh],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    doubt: float | None,
) -> None:
    """
    Ordito against ordito: distance and winding number found apart give the one walk's answer.

    CUDA only (the CPU has the one walk). The split signs by the exact winding number and hands the
    points within ``WINDING_DOUBT`` of the threshold to the walk that signs every point otherwise,
    so the signs are equal and the distances agree to rounding: on a closed mesh, on a cap whose
    winding number passes 1/2 across its opening (with a wide margin too, which sends hundreds of
    points to the walk), at another threshold, with a search radius that leaves points unanswered,
    and beside a mesh the caller holds. **Mutation probes, measured:** listed points left unsigned
    fail every case on the cap, a threshold fixed at 1/2 its own case, and a missed point
    signed the radius one.
    """
    if not wp.is_cuda_available():
        pytest.skip("one walk on the CPU")
    mesh_tm, _ = sphere_irregular if case == "closed" else sphere_irregular_cap
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, "cuda:0")
    rng = np.random.default_rng(11)
    lower_np, upper_np = mesh_tm.bounds
    points_np = rng.uniform(lower_np, upper_np, (4000, 3)).astype(np.float32)
    points_wp = wp.array(points_np, dtype=wp.vec3, device="cuda:0")
    held = wp.Mesh(points=vertices_wp, indices=faces_wp, support_winding_number=True)
    if doubt is not None:
        monkeypatch.setattr(kernel_proximity, "WINDING_DOUBT", doubt)
    signed: list[np.ndarray] = []
    for split in (True, False):
        if not split:
            monkeypatch.setattr(od.proximity, "_WINDING_SPLIT_ACCURACY", math.inf)
        signed.append(
            od.proximity.signed_distance_on_mesh(
                vertices_wp,
                faces_wp,
                points_wp,
                sign_mode="winding",
                max_dist=0.1 * mesh_tm.scale if case == "max_dist" else None,
                winding_threshold=0.25 if case == "threshold" else 0.5,
                mesh=held if case == "held" else None,
            ).numpy()
        )
    split_np, walk_np = signed
    assert 0.05 < (walk_np < 0.0).mean() < 0.95
    assert np.array_equal(split_np < 0.0, walk_np < 0.0)
    assert np.allclose(split_np, walk_np, rtol=0.0, atol=1e-6 * mesh_tm.scale)
    if case == "max_dist":
        assert (walk_np == np.float32(0.1 * mesh_tm.scale)).any()


@pytest.mark.parametrize("sign_mode", ["parity", "voted", "winding", "pseudonormal"])
@pytest.mark.parametrize("mesh_name", ["sphere_irregular_hollow", "sphere_irregular_cap"])
@pytest.mark.parametrize("reach", [None, 0.1])
def test_signed_distance_on_mesh_in_place_is_warps_walk_s(
    request: pytest.FixtureRequest,
    mesh_name: str,
    sign_mode: Literal["parity", "voted", "winding", "pseudonormal"],
    reach: float | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ordito against ordito: signed distances over a held mesh's own tree, walks shared or not.

    CUDA only. The kernels that share their walks over the mesh's nodes give, bit for bit, what the
    ones built on Warp's queries give, for each sign and with parity votes handed over
    (``voted``, random ones), with and without a search radius, for points in the box and points on
    the vertices and edges, whose closest features are vertices and edges. **Mutation probe:** a
    sign taken from the wrong side of its test fails every case.
    """
    if not wp.is_cuda_available():
        pytest.skip("the CPU walks by Warp's queries")
    mesh_tm, _ = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, "cuda:0")
    held = wp.Mesh(points=vertices_wp, indices=faces_wp, support_winding_number=True)
    rng = np.random.default_rng(12)
    ends_np = mesh_tm.vertices[mesh_tm.edges_unique[:500]]
    corners_np = mesh_tm.vertices[:500]
    lower_np, upper_np = mesh_tm.bounds
    points_np = np.concatenate(
        [
            rng.uniform(lower_np, upper_np, (3000, 3)),
            corners_np + rng.normal(size=corners_np.shape) * 1e-3 * mesh_tm.scale,
            ends_np.mean(axis=1) + rng.normal(size=(len(ends_np), 3)) * 1e-3 * mesh_tm.scale,
            ends_np.mean(axis=1),
        ]
    )
    points_wp = points_to_warp(points_np, "cuda:0")
    max_dist = None if reach is None else reach * mesh_tm.scale
    inside_wp = None
    if sign_mode == "voted":
        inside_wp = wp.array(rng.random(len(points_np)) < 0.5, dtype=wp.bool, device="cuda:0")
    monkeypatch.setattr(_common, "point_tree", lambda *_, **__: None)
    monkeypatch.setattr(od.proximity, "_WINDING_SPLIT_ACCURACY", math.inf)
    monkeypatch.setattr(od.proximity, "inside_by_crossings", lambda *_, **__: inside_wp)
    monkeypatch.setattr(od.proximity, "_PARITY_SPLIT_POINTS_CUDA", 0)
    shared_np = od.proximity.signed_distance_on_mesh(
        vertices_wp,
        faces_wp,
        points_wp,
        max_dist=max_dist,
        sign_mode="parity" if sign_mode == "voted" else sign_mode,
        n_sample=7,
        perturbation_scale=0.1,
        accuracy=2.0,
        mesh=held,
    ).numpy()
    bound = wp.float32(math.inf if max_dist is None else max_dist)
    tail = (None, wp.int32(1))
    if sign_mode == "winding":
        kernel = kernel_proximity.signed_distance_on_mesh_winding
        inputs = (held.id, points_wp, bound, wp.float32(2.0), wp.float32(0.5), *tail)
    elif sign_mode == "pseudonormal":
        kernel = kernel_proximity.signed_distance_on_mesh_pseudonormal
        inputs = (held.id, None, points_wp, bound, *tail)
    else:
        kernel = kernel_proximity.signed_distance_on_mesh
        votes = (wp.int32(7), wp.float32(0.1), inside_wp)
        inputs = (held.id, None, points_wp, bound, *votes, *tail)
    by_warp = warp_empty(points_wp.size, wp.float32, "cuda:0")
    wp.launch(kernel, dim=points_wp.size, inputs=list(inputs), outputs=[by_warp], device="cuda:0")
    assert 0.05 < (shared_np < 0.0).mean() < 0.95
    assert np.array_equal(shared_np, by_warp.numpy())


@pytest.mark.parametrize(
    "mesh_name", ["sphere_irregular_hollow", "torus_irregular_holes", "saddle_graded", "unit_box"]
)
@pytest.mark.parametrize("queries", ["box", "shell"])
@pytest.mark.parity("signed_distance_on_mesh", "igl")
def test_signed_distance_on_mesh_pseudonormal_matches_igl(
    request: pytest.FixtureRequest, mesh_name: str, queries: str
) -> None:
    """
    Class A: ``sign_mode="pseudonormal"`` against libigl's ``SIGNED_DISTANCE_TYPE_PSEUDONORMAL``.

    The same rule, so a direct comparison of signs and values. igl forms the face normals, the
    uniform edge normals and the angle-weighted vertex normals once over the mesh; ordito sums the
    faces sharing the closest feature in the query, and on a welded mesh those are the same
    faces. Measured on both devices: every sign equal, values within 3e-08-5.1e-07.

    The fixtures cover where the rule is decided: a cavity (``sphere_irregular_hollow``), boundary
    edges and vertices of an open surface (``saddle_graded``, ``torus_irregular_holes``, where the
    pseudonormal is the side of the surface and winding and parity give a different answer) and
    the exact creases of ``unit_box``. ``box`` queries fill the grown bounding box and reach the
    edges and corners from afar; ``shell`` queries sit near the surface.

    Non-vacuous: both signs occur in the answer, and on the box queries the closest feature of some
    query is an edge or vertex (a zero barycentric weight), where a face-normal rule and this one
    can differ.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    points_np = (
        _queries_in_bounds_np(mesh_tm, 400, seed=4)
        if queries == "box"
        else _shell_queries_np(mesh_tm, 400, seed=5)
    )
    points_wp = points_to_warp(points_np, mesh_wp.device)
    signed_np = od.proximity.signed_distance_on_mesh(
        mesh_wp.points, mesh_wp.indices, points_wp, sign_mode="pseudonormal"
    ).numpy()
    signed_igl, _, _, _ = igl.signed_distance(
        np.ascontiguousarray(points_np), *mesh_igl(mesh_tm), igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
    )
    assert np.array_equal(np.sign(signed_np), np.sign(signed_igl))
    assert np.allclose(signed_np, signed_igl, rtol=1e-5, atol=1e-5)

    assert (signed_np < 0).any()
    assert (signed_np > 0).any()
    if queries == "box":
        _, _, _, barycentric_wp = od.proximity.closest_point_on_mesh(
            mesh_wp.points, mesh_wp.indices, points_wp, return_barycentric=True
        )
        assert (barycentric_wp.numpy() <= 1e-6).any()


def test_signed_distance_on_mesh_pseudonormal_sees_across_a_seam(
    sphere_irregular_hollow: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: a fully unwelded copy of a closed mesh gets the welded mesh's signs.

    Every face of the copy has vertices of its own, so no two faces share a vertex index and every
    edge and corner is a seam. The pseudonormal sums the faces sharing the closest feature by
    position, so it sees the whole fan across a seam and the copy answers as the welded mesh does:
    same signs, same values. Not a library comparison, because libigl matches faces by vertex
    index: on the copy it signs each edge or corner by one face's share of its fan. On a smooth
    surface that share still points the right way, but where the surface folds sharply it does
    not: on the ``dragon`` scan, whose 2 100 duplicated vertex positions are such seams, igl's
    sign differed from the welded fan's on 10 of 20 165 near-surface queries.

    Non-vacuous: on the welded mesh both signs occur, and the closest feature of many queries is
    an edge or vertex of the copy -- a seam.
    """
    mesh_tm, mesh_wp = sphere_irregular_hollow
    points_np = _shell_queries_np(mesh_tm, 400, seed=5)
    points_wp = points_to_warp(points_np, mesh_wp.device)
    soup_np = mesh_tm.vertices[mesh_tm.faces].reshape(-1, 3)
    soup_faces_np = np.arange(soup_np.shape[0], dtype=np.int32)
    soup_vertices_wp, soup_faces_wp = numpy_to_warp(soup_np, soup_faces_np, mesh_wp.device)

    welded_np = od.proximity.signed_distance_on_mesh(
        mesh_wp.points, mesh_wp.indices, points_wp, sign_mode="pseudonormal"
    ).numpy()
    soup_wp = od.proximity.signed_distance_on_mesh(
        soup_vertices_wp, soup_faces_wp, points_wp, sign_mode="pseudonormal"
    ).numpy()
    assert np.array_equal(np.sign(soup_wp), np.sign(welded_np))
    assert np.allclose(soup_wp, welded_np, rtol=1e-5, atol=1e-5)

    assert (welded_np < 0).any()
    assert (welded_np > 0).any()
    _, _, _, barycentric_wp = od.proximity.closest_point_on_mesh(
        soup_vertices_wp, soup_faces_wp, points_wp, return_barycentric=True
    )
    assert (barycentric_wp.numpy() <= 1e-6).any(axis=1).sum() >= 10


def test_signed_distance_on_mesh_rejects_unknown_sign_mode(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    _, mesh_wp = sphere_irregular
    points_wp = warp_empty(4, wp.vec3, mesh_wp.device)
    with pytest.raises(ValueError, match="sign_mode"):
        od.proximity.signed_distance_on_mesh(
            mesh_wp.points,
            mesh_wp.indices,
            points_wp,
            sign_mode="nearest",  # pyright: ignore[reportArgumentType]  # deliberately off-menu
        )


@pytest.mark.parametrize("mesh_name", _SIGNED_DISTANCE_MESHES)
def test_supplied_mesh_gives_the_same_answer(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: ``mesh=`` is an optimization, so it changes no distance.

    A few points are searched without a ``wp.Mesh`` on CUDA, in another tree, so of several faces
    equally near the two calls may name different ones: the distances agree to rounding and each
    face is at its distance.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    rng = np.random.default_rng(21)
    points_wp = points_to_warp(rng.normal(scale=1.5, size=(256, 3)), mesh_wp.device)
    prebuilt_wp = wp.Mesh(points=wp.clone(mesh_wp.points), indices=wp.clone(mesh_wp.indices))

    rebuilt = od.proximity.closest_point_on_mesh(mesh_wp.points, mesh_wp.indices, points_wp)
    supplied = od.proximity.closest_point_on_mesh(
        mesh_wp.points, mesh_wp.indices, points_wp, mesh=prebuilt_wp
    )
    assert np.allclose(rebuilt[1].numpy(), supplied[1].numpy(), rtol=1e-6, atol=1e-6)
    for closest, distance, _faces in (rebuilt, supplied):
        offsets_np = np.linalg.norm(closest.numpy() - points_wp.numpy(), axis=1)
        assert np.allclose(offsets_np, distance.numpy(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("sign_mode", ["parity", "pseudonormal"])
@pytest.mark.parametrize(
    "mesh_name", ["sphere_irregular_hollow", "torus_irregular", "torus_irregular_holes", "fine"]
)
def test_supplied_mesh_gives_the_same_signed_distance(
    request: pytest.FixtureRequest,
    device: str,
    mesh_name: str,
    sign_mode: Literal["parity", "pseudonormal"],
) -> None:
    """
    Ordito against ordito: ``mesh=`` changes no signed distance past rounding, and no sign.

    A few points are searched and signed in runs of faces on CUDA (``signed_distance_in_runs``),
    against the ``wp.Mesh`` walks whose answers the references above check. Half the points are near
    the surface, where a lost crossing or a missing face of a vertex's fan turns a sign. ``fine``
    has 81 920 faces, enough for two levels of runs above the first.
    """
    if mesh_name == "fine":
        vertices_wp, faces_wp = od.creation.icosphere(6, device=device)
    else:
        mesh_wp = request.getfixturevalue(mesh_name)[1]
        vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    vertices_np = vertices_wp.numpy()
    rng = np.random.default_rng(22)
    lower_np, upper_np = vertices_np.min(axis=0), vertices_np.max(axis=0)
    scale = float(np.linalg.norm(upper_np - lower_np))
    near_np = vertices_np[rng.integers(0, len(vertices_np), 2000)]
    points_np = np.concatenate(
        [
            near_np + rng.normal(scale=0.01 * scale, size=near_np.shape),
            rng.uniform(lower_np, upper_np, (2000, 3)),
        ]
    )
    points_wp = points_to_warp(points_np, device)
    prebuilt_wp = wp.Mesh(points=vertices_wp, indices=faces_wp)
    rebuilt_np, supplied_np = (
        od.proximity.signed_distance_on_mesh(
            vertices_wp, faces_wp, points_wp, sign_mode=sign_mode, mesh=mesh
        ).numpy()
        for mesh in (None, prebuilt_wp)
    )
    assert np.allclose(np.abs(rebuilt_np), np.abs(supplied_np), rtol=1e-5, atol=1e-6 * scale)
    clear = np.abs(supplied_np) > 1e-5 * scale
    assert clear.mean() > 0.99
    assert 0 < (supplied_np[clear] < 0.0).sum() < clear.sum()
    assert np.array_equal(rebuilt_np[clear] < 0.0, supplied_np[clear] < 0.0)


@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
def test_signed_distance_on_mesh_winding_accepts_only_a_flagged_mesh(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: a supplied mesh in winding mode is accepted iff it carries the flag.

    Without ``support_winding_number=True`` the winding builtin silently falls back to ray
    parity -- a wrong answer that looks like a right one -- so an unflagged mesh is refused. A
    flagged one must give the signs of the self-built mesh, and its distances to rounding, as the
    two may search different trees; it carries the oracle
    (``test_signed_distance_on_mesh_winding_sign_matches_exact_winding_number``). On the open
    ``hemisphere`` the two signs disagree somewhere, so a mesh whose flag were ignored would fail
    the equality rather than pass it by coincidence.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    rng = np.random.default_rng(5)
    lower_np, upper_np = mesh_tm.bounds
    points_wp = points_to_warp(rng.uniform(lower_np, upper_np, size=(500, 3)), mesh_wp.device)
    unflagged_wp = wp.Mesh(points=wp.clone(mesh_wp.points), indices=wp.clone(mesh_wp.indices))
    flagged_wp = wp.Mesh(
        points=wp.clone(mesh_wp.points),
        indices=wp.clone(mesh_wp.indices),
        support_winding_number=True,
    )

    with pytest.raises(ValueError, match="support_winding_number"):
        od.proximity.signed_distance_on_mesh(
            mesh_wp.points, mesh_wp.indices, points_wp, sign_mode="winding", mesh=unflagged_wp
        )
    self_built = od.proximity.signed_distance_on_mesh(
        mesh_wp.points, mesh_wp.indices, points_wp, sign_mode="winding"
    ).numpy()
    supplied = od.proximity.signed_distance_on_mesh(
        mesh_wp.points, mesh_wp.indices, points_wp, sign_mode="winding", mesh=flagged_wp
    ).numpy()
    assert np.array_equal(np.sign(self_built), np.sign(supplied))
    assert np.allclose(self_built, supplied, rtol=0.0, atol=1e-6 * mesh_tm.scale)
    if not mesh_tm.is_watertight:  # only an open surface signs differently by parity
        parity = od.proximity.signed_distance_on_mesh(
            mesh_wp.points, mesh_wp.indices, points_wp, mesh=flagged_wp
        ).numpy()
        assert not np.array_equal(np.sign(parity), np.sign(supplied))


def test_signed_distance_on_mesh_on_surface(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    mesh_tm, mesh_wp = sphere_irregular
    surface_np, _face_idx = tm.sample.sample_surface(mesh_tm, 50)[:2]
    surface_wp = points_to_warp(surface_np, mesh_wp.device)
    signed_wp = od.proximity.signed_distance_on_mesh(mesh_wp.points, mesh_wp.indices, surface_wp)
    signed_np = signed_wp.numpy()
    assert (np.abs(signed_np) <= max(TOLERANCE_MERGE, 1e-4)).all()


def test_signed_distance_contains_points_consistency(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    mesh_tm, mesh_wp = sphere_irregular
    rng = np.random.default_rng(9)
    inside_np = mesh_tm.center_mass + rng.normal(scale=0.05, size=(50, 3))
    points_wp = points_to_warp(inside_np, mesh_wp.device)
    signed_np = od.proximity.signed_distance_on_mesh(
        mesh_wp.points, mesh_wp.indices, points_wp
    ).numpy()
    contains_np = od.ray.contains_points(mesh_wp, points_wp).numpy()
    off_surface = np.abs(signed_np) > TOLERANCE_MERGE
    assert np.array_equal(contains_np[off_surface], signed_np[off_surface] < 0.0)


@pytest.mark.parity("signed_distance_grid", "open3d")
def test_signed_distance_grid_matches_open3d(
    device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class A: the sampled lattice equals open3d's ``compute_signed_distance`` at the same points.

    The reference shares ordito's sign convention exactly -- negative inside, no negation needed --
    so this is an equality rather than a mapping, and it is the whole field rather than a statistic:
    measured max deviation **1.27e-07** over a 26 x 26 x 26 lattice, which is float32 rounding.

    The lattice's own geometry is asserted alongside it, because a field is only usable if the box
    it claims to span is the box it does span: sample ``[0, 0, 0]`` sits on the returned ``lower``,
    the spacing is exactly ``voxel_size`` on every axis, and the padding is honoured. Those are what
    ``marching_cubes`` reads through ``bounds``, so getting them wrong shifts every offset surface
    by a fraction of a cell without failing any value comparison.
    """
    voxel_size = 0.1
    pad = 3
    mesh_tm, _ = sphere_irregular
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(mesh_tm.vertices), np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1), device
    )
    field_wp, (lower, upper) = od.proximity.signed_distance_grid(
        vertices_wp, faces_wp, voxel_size, pad=pad
    )
    field_np = field_wp.numpy()

    # The box: the mesh's own, grown by exactly ``pad`` cells, and spaced by exactly ``voxel_size``.
    mesh_lower_np = np.asarray(mesh_tm.vertices).min(axis=0)
    assert np.allclose(odt.vec3_floats(lower), mesh_lower_np - pad * voxel_size, atol=1e-6)
    low_np, high_np = odt.vec3_floats(lower), odt.vec3_floats(upper)
    for axis in range(3):
        span = high_np[axis] - low_np[axis]
        assert np.isclose(span / (field_np.shape[axis] - 1), voxel_size, rtol=1e-6)

    samples_np = od.voxels.grid_points(field_wp.shape, bounds=(lower, upper), device=device).numpy()
    scene_o3d = o3d.t.geometry.RaycastingScene()
    scene_o3d.add_triangles(trimesh_to_open3d_t(mesh_tm))
    distance_o3d = scene_o3d.compute_signed_distance(
        o3d.core.Tensor(samples_np.astype(np.float32))  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults
    ).numpy()
    assert np.abs(field_np.ravel() - distance_o3d).max() < 1e-5

    # Non-vacuity in both signs: the lattice has to straddle the surface to be worth comparing.
    assert field_np.min() < -0.5 * voxel_size
    assert field_np.max() > 0.5 * voxel_size


@pytest.mark.parity("signed_distance_grid", "meshlib")
@pytest.mark.parametrize("mesh_name", _SIGNED_DISTANCE_MESHES_TORUS)
@pytest.mark.parametrize(
    ("sign_mode", "sign_mode_ml"), [("parity", "OddCrossings"), ("winding", "HoleWindingRule")]
)
def test_signed_distance_grid_matches_meshlib(
    request: pytest.FixtureRequest,
    mesh_name: str,
    sign_mode: Literal["parity", "winding"],
    sign_mode_ml: str,
) -> None:
    """
    Class A: MeshLib's ``meshToDistanceVolume`` on the same lattice is the same field.

    One named alignment, not a transform of the values: MeshLib's ``vol.origin`` addresses the
    corner of voxel ``[0, 0, 0]``, whose sample sits at its centre, so the lattice ordito returns
    is reproduced with ``origin = lower - voxel_size / 2``, ``dimensions`` the field's shape and
    ``nullOutsideMinMax=False`` (otherwise samples outside the distance band come back null).
    ``getNumpy3Darray`` reads it back ``(x, y, z)``, ordito's own axis order. Each of ordito's two
    sign modes is paired with MeshLib's rule of the same family (``OddCrossings`` for ray parity,
    ``HoleWindingRule`` for the winding number); both share ordito's sign convention, negative
    inside. Measured on CUDA: every sign equal and at most 9.8e-07 apart over the lattice of
    ``sphere_irregular_hollow`` (cavity) and ``torus_irregular`` (genus 1), against the 1e-5
    asserted. **Mutation probe**: dropping the half-voxel alignment moves every sample by half a
    cell and the difference to about ``voxel_size / 2`` (0.05), 5 000x the tolerance.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    voxel_size = 0.1
    field_wp, (lower, _upper) = od.proximity.signed_distance_grid(
        mesh_wp.points, mesh_wp.indices, voxel_size, sign_mode=sign_mode
    )
    field_np = field_wp.numpy()
    lower_np = np.asarray(odt.vec3_floats(lower))

    params_ml = mm.MeshToDistanceVolumeParams()
    params_ml.vol.origin = mm.Vector3f(*(lower_np - 0.5 * voxel_size).tolist())
    params_ml.vol.voxelSize = mm.Vector3f(voxel_size, voxel_size, voxel_size)
    params_ml.vol.dimensions = mm.Vector3i(*field_np.shape)
    params_ml.dist.signMode = getattr(mm.SignDetectionMode, sign_mode_ml)
    params_ml.dist.nullOutsideMinMax = False
    field_ml = np.asarray(
        mn.getNumpy3Darray(
            mm.meshToDistanceVolume(mm.MeshPart(trimesh_to_meshlib(mesh_tm)), params_ml)
        )
    )

    # Non-vacuity in both signs: the lattice straddles the surface.
    assert field_ml.min() < -0.5 * voxel_size
    assert field_ml.max() > 0.5 * voxel_size
    assert field_ml.shape == field_np.shape
    assert np.array_equal(np.sign(field_np), np.sign(field_ml))
    assert np.allclose(field_np, field_ml, rtol=1e-5, atol=1e-5)


def test_signed_distance_grid_guards_and_conventions(
    device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Not a library comparison: the guards, and that ``bounds`` overrides the mesh's own box.

    The ``mesh=`` argument is forwarded rather than interpreted, so
    ``signed_distance_on_mesh``'s rule about ``sign_mode="winding"`` (the mesh must carry
    ``support_winding_number``) applies here unchanged -- that is asserted, because a wrapper that
    quietly built its own mesh would hide an unflagged one.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(mesh_tm.vertices), np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1), device
    )

    with pytest.raises(ValueError, match="pad"):
        od.proximity.signed_distance_grid(vertices_wp, faces_wp, 0.1, pad=-1)
    with pytest.raises(ValueError, match="at least one face"):
        od.proximity.signed_distance_grid(vertices_wp, warp_empty(0, wp.int32, device), 0.1)
    with pytest.raises(ValueError, match="voxel_size > 0"):
        od.proximity.signed_distance_grid(vertices_wp, faces_wp, -0.1)
    with pytest.raises(ValueError, match="sign_mode must be"):
        od.proximity.signed_distance_grid(
            vertices_wp, faces_wp, 0.1, sign_mode=cast("Literal['parity', 'winding']", "solid")
        )
    with pytest.raises(ValueError, match="support_winding_number"):
        od.proximity.signed_distance_grid(
            vertices_wp, faces_wp, 0.1, sign_mode="winding", mesh=mesh_wp
        )

    # An explicit box is used as given (before padding), whatever the mesh's own extent: a cube of
    # half-width 0.25 about the centre of mass, inside a body whose radius is at least 0.85.
    centre_np = mesh_tm.center_mass
    tight_field_wp, (tight_lower, _tight_upper) = od.proximity.signed_distance_grid(
        vertices_wp,
        faces_wp,
        0.1,
        bounds=(wp.vec3(*(centre_np - 0.25).tolist()), wp.vec3(*(centre_np + 0.25).tolist())),
        pad=0,
    )
    assert np.allclose(odt.vec3_floats(tight_lower), centre_np - 0.25, atol=1e-6)
    # Entirely inside the body, so every sample of that box is inside it.
    assert tight_field_wp.numpy().max() < 0.0


# Each spacing and each sign mode once: the full cross product only repeats the node arithmetic.
@pytest.mark.parametrize("seeded", [False, True])
@pytest.mark.parametrize(("voxel_size", "sign_mode"), [(None, "parity"), (0.1, "winding")])
def test_signed_distance_grid_equals_sampled_lattice(
    sign_mode: Literal["parity", "winding"],
    voxel_size: float | None,
    seeded: bool,
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ordito against ordito: the field is bit for bit the per-point query at the stored lattice.

    ``signed_distance_grid`` forms each node in the query thread instead of storing the lattice,
    and takes the vertex box once for both the default spacing and the default bounds. The
    reference route is the stored one: ``resolve_voxel_grid``'s spacing, ``grid_points`` over the
    returned box, and ``signed_distance_on_mesh`` at those points. Exact equality pins the node
    arithmetic and the default parameters, with samples on both sides of the surface. ``seeded``
    drops the gates below which no cell seeds bound the searches (CUDA only). The lattice is no
    whole number of the bricks it is launched by, so a node the padding swallowed would differ. The
    winding pair is handed one mesh: left to build their own, the grid walks a ``wp.Mesh`` and the
    points another tree, and two faces equally near a node are an ulp apart.
    """
    if seeded:
        monkeypatch.setattr(_common, "_LATTICE_SEED_MIN_NODES_CUDA", 0)
        monkeypatch.setattr(_common, "_LATTICE_SEED_MIN_FACES", 0)
    mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    held = None
    if sign_mode == "winding":
        held = wp.Mesh(points=vertices_wp, indices=faces_wp, support_winding_number=True)
    field_wp, (lower, upper) = od.proximity.signed_distance_grid(
        vertices_wp, faces_wp, voxel_size, sign_mode=sign_mode, mesh=held
    )
    bricks = zip(field_wp.shape, kernel_array.LATTICE_BRICK, strict=True)
    assert any(n % brick != 0 for n, brick in bricks)
    spacing, _origin = od.voxels.resolve_voxel_grid(vertices_wp, voxel_size)
    mesh_lower_np = np.asarray(mesh_tm.vertices).min(axis=0)
    assert np.allclose(odt.vec3_floats(lower), mesh_lower_np - 2 * spacing, atol=1e-6)
    samples_wp = od.voxels.grid_points(field_wp.shape, bounds=(lower, upper), device=mesh_wp.device)
    distances_wp = od.proximity.signed_distance_on_mesh(
        vertices_wp, faces_wp, samples_wp, sign_mode=sign_mode, mesh=held
    )
    field_np = field_wp.numpy()
    assert np.array_equal(field_np.ravel(), distances_wp.numpy())
    assert field_np.min() < 0.0 < field_np.max()


@pytest.mark.parametrize("box", ["padded", "on the vertices", "inside", "one column"])
@pytest.mark.parametrize(
    "mesh_name",
    [
        "sphere_irregular_hollow",
        "torus_irregular_holes",
        "saddle_graded",
        "mobius",
        "soup",
        "octahedron",
    ],
)
def test_lattice_inside_matches_the_rays(
    request: pytest.FixtureRequest,
    device: str,
    mesh_name: str,
    box: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ordito against ordito: the parity vote read down a lattice's columns is each node's own.

    ``lattice_inside`` flips a bit a face and column and sums the columns; the reference is the
    points' vote, cast through the tree a ray at a time, off the surface, where that vote is
    defined. The lattice spans several words a column. ``on the vertices`` puts its planes through
    vertices and its last nodes on the mesh's box, so columns run through edges and corners, and
    ``inside`` leaves faces past every side of the box. The octahedron's slanted faces pass within
    an ulp of hundreds of nodes, and its closed form decides each of them but those exactly on a
    face. The library comparisons of ``signed_distance_grid`` carry the oracles.
    """
    if mesh_name == "octahedron":
        solid_tm = tm.convex.convex_hull(0.7 * np.concatenate([np.eye(3), -np.eye(3)]))
        vertices_np, faces_np = np.asarray(solid_tm.vertices, np.float32), solid_tm.faces
    else:
        fixture = "torus_irregular" if mesh_name == "soup" else mesh_name
        mesh_wp = request.getfixturevalue(fixture)[1]
        vertices_np, faces_np = mesh_wp.points.numpy(), mesh_wp.indices.numpy()
        if mesh_name == "soup":
            vertices_np = vertices_np[faces_np]
            faces_np = np.arange(faces_np.shape[0], dtype=np.int32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.reshape(-1, 3), device)
    low, high = vertices_np.min(axis=0), vertices_np.max(axis=0)
    extent = high - low
    shape = (25, 25, 73)
    if box == "padded":
        low, high = low - 0.1 * extent, high + 0.1 * extent
    elif box == "inside":
        low, high = low + 0.2 * extent, low + 0.7 * extent
    elif box == "one column":
        # Through the middle vertex along the longest column.
        middle = vertices_np[np.argsort(vertices_np[:, 2])[len(vertices_np) // 2]]
        shape = (1, 1, 73)
        low, high = np.array([*middle[:2], low[2]]), np.array([*middle[:2], high[2]])
    bounds = (wp.vec3(*low.tolist()), wp.vec3(*high.tolist()))
    monkeypatch.setattr(_common, "_CROSSINGS_MAX_CANDIDATES_CPU", 1 << 16)
    monkeypatch.setattr(_common, "_LATTICE_CROSSINGS_MIN_NODES_CUDA", 0)
    monkeypatch.setattr(_common, "_LATTICE_CROSSINGS_FACES_PER_NODE_CPU", 1 << 30)
    words = _common.lattice_inside(vertices_wp, faces_wp, shape, bounds)
    assert words is not None
    bits_np = (words.numpy()[..., None] >> np.arange(32, dtype=np.uint32)) & 1
    inside_np = bits_np.reshape(*shape[:2], -1)[..., : shape[2]].astype(bool)

    nodes_wp = od.voxels.grid_points(shape, bounds=bounds, device=device)
    monkeypatch.setattr(od.proximity, "inside_by_crossings", lambda *_, **_kw: None)
    distances_np = od.proximity.signed_distance_on_mesh(
        vertices_wp, faces_wp, nodes_wp, sign_mode="parity"
    ).numpy()
    clear_np = np.abs(distances_np) > 1e-5 * extent.max()
    assert np.array_equal(inside_np.ravel()[clear_np], distances_np[clear_np] < 0.0)
    if mesh_name == "octahedron":
        # How far past the surface, exactly but for the last bit of a ``float64`` sum.
        past_np = np.abs(nodes_wp.numpy().astype(np.float64)).sum(axis=1) - float(np.float32(0.7))
        off_np = past_np != 0.0
        assert np.array_equal(inside_np.ravel()[off_np], past_np[off_np] < 0.0)
        if box == "on the vertices":
            assert np.count_nonzero(np.abs(past_np[off_np]) < 1e-6) > 200
    if box != "one column":
        assert 0.0 < inside_np.mean() < 1.0


def _force_winding_rays(monkeypatch: pytest.MonkeyPatch, *, enabled: bool) -> None:
    """Move ``winding_number``'s size gate so every call goes by rays, or by the sum."""
    for name in (
        "_WINDING_RAYS_FROM_QUERIES",
        "_WINDING_RAYS_FROM_PAIRS_CUDA",
        "_WINDING_RAYS_FROM_PAIRS_CPU",
    ):
        monkeypatch.setattr(od.proximity, name, 0 if enabled else 2**62)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular_hollow", "saddle_graded"])
@pytest.mark.parametrize("path", ["serial", "tiled", "rays"])
@pytest.mark.parity("winding_number", "igl")
@pytest.mark.parity(
    "winding_number_serial",
    "igl",
    benchmarked=False,
    reason="the tiled parametrization above is what covers the serial group: igl.winding_number is "
    "one implementation, already timed under winding_number, so a second row here would time the "
    "identical call twice under two names. This group exists to pin ordito's own tiled=False "
    "path, which the reference has no counterpart for.",
)
def test_winding_number_random(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, mesh_name: str, path: str
) -> None:
    """
    Class A: the generalized winding number against ``igl.winding_number``, on all three paths.

    Parametrized over the path so the serial sum, the tiled sum and the ray crossings are each
    held to the same reference rather than to each other -- 200 queries spanning inside, outside
    and near-surface. The size gate is moved so each arm takes its own path at this size.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    query_np = _random_queries_np()
    _force_winding_rays(monkeypatch, enabled=path == "rays")

    winding_igl = igl.winding_number(*mesh_igl(mesh_tm), query_np)
    query_wp = points_to_warp(query_np, mesh_wp.device)
    winding_wp = od.proximity.winding_number(
        mesh_wp.points, mesh_wp.indices, query_wp, tiled=path != "serial"
    )
    assert np.allclose(winding_wp.numpy(), np.asarray(winding_igl).ravel(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", _SIGNED_DISTANCE_MESHES_TORUS)
@pytest.mark.parity("winding_number", "meshlib")
def test_winding_number_matches_meshlib(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class B: ``calcFastWindingNumber`` is a Barnes-Hut approximation, so ``beta`` is the transform.

    ordito sums the solid angle of every triangle exactly; MeshLib traverses the mesh's AABB tree
    and replaces a distant subtree by its dipole approximation, with ``beta`` the accuracy parameter
    that decides how distant is distant enough. So the two agree only in the limit, and the
    comparison has to say where that limit is rather than pick a tolerance and hope.

    Measured on 200 queries against ``icosphere(3)``, max absolute difference by ``beta``:

    | ``beta`` | 2 (its own default) | 4 | 8 | 20 | 100 |
    |---|---|---|---|---|---|
    | max diff | 2.4e-02 | 5.0e-03 | 1.2e-03 | 1.1e-05 | 1.4e-06 |

    On the fixtures here the curve flattens at ``beta=100``: 8.9e-07 on ``sphere_irregular_hollow``
    and 1.4e-06 on ``torus_irregular``, unchanged at ``beta`` 1 000 and 1e6, so what remains is
    MeshLib's ``float32`` exact-leaf sum and not the dipole approximation. ``beta=100`` is used and
    the comparison is held at the shared ``1e-5`` (7x the measured worst); at ``beta=20`` it
    reads 3.5-4.0e-06, and the default of 2 would fail it by three orders of magnitude -- which is
    the point, since a comparison that passed at ``beta=2`` would be tolerating the approximation
    rather than measuring the quantity.

    ``calcDipoles`` must run first and takes the tree, not the mesh alone; its two-argument overload
    is the one that *returns* the dipoles; the three-argument form fills a caller-owned buffer.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    query_np = _queries_in_bounds_np(mesh_tm, 200, seed=42)
    query_wp = points_to_warp(query_np, mesh_wp.device)

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    tree_ml = mesh_ml.getAABBTree()
    dipoles_ml = mm.calcDipoles(tree_ml, mesh_ml)
    winding_ml = np.array(
        [
            mm.calcFastWindingNumber(
                dipoles_ml, tree_ml, mesh_ml, mm.Vector3f(*point_np.tolist()), 100.0, mm.FaceId()
            )
            for point_np in query_np
        ]
    )
    winding_wp = od.proximity.winding_number(mesh_wp.points, mesh_wp.indices, query_wp).numpy()

    assert (winding_ml > 0.5).any()  # non-vacuity: inside and outside are both represented
    assert (winding_ml < 0.5).any()
    assert np.allclose(winding_wp, winding_ml, rtol=1e-5, atol=1e-5)


def _near_surface_queries_np(mesh_tm: tm.Trimesh, n: int, seed: int) -> np.ndarray:
    """``n`` queries jittered off the surface at three scales, plus a quarter drawn from the box."""
    rng = np.random.default_rng(seed)
    diagonal = float(np.linalg.norm(mesh_tm.bounds[1] - mesh_tm.bounds[0]))
    on_surface = mesh_tm.vertices[rng.integers(0, len(mesh_tm.vertices), n)]
    scales = np.repeat([1e-2, 1e-3, 1e-4], -(-n // 3))[:n, None] * diagonal
    near = on_surface + rng.normal(size=(n, 3)) * scales
    return np.vstack([near, _queries_in_bounds_np(mesh_tm, n // 4, seed)])


def _winding_soup(mesh_tm: tm.Trimesh, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``mesh_tm`` as a soup: some faces flipped, duplicated, degenerate, and non-manifold fins."""
    rng = np.random.default_rng(seed)
    faces_np = np.array(mesh_tm.faces, dtype=np.int64)
    flipped = rng.random(len(faces_np)) < 0.2
    faces_np[flipped] = faces_np[flipped][:, ::-1]
    duplicated = faces_np[rng.random(len(faces_np)) < 0.05]
    degenerate = np.repeat(rng.integers(0, len(mesh_tm.vertices), 20)[:, None], 3, axis=1)
    # A third face on existing edges: non-manifold fins.
    fins = np.column_stack([faces_np[:10, 0], faces_np[:10, 1], faces_np[10:20, 2]])
    soup_np = np.vstack([faces_np, duplicated, degenerate, fins])
    return np.asarray(mesh_tm.vertices, dtype=np.float64), soup_np[rng.permutation(len(soup_np))]


@pytest.mark.parametrize(
    "mesh_name", ["sphere_irregular_hollow", "saddle_graded", "mobius", "boy_surface"]
)
@pytest.mark.parametrize("soup", [False, True], ids=["mesh", "soup"])
@pytest.mark.parametrize("wide_faces", [False, True], ids=["cells", "wide"])
@pytest.mark.parity("winding_number", "igl")
def test_winding_number_by_rays_matches_igl(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    mesh_name: str,
    soup: bool,
    wide_faces: bool,
) -> None:
    """
    Class A: crossings and boundary strips against ``igl.winding_number``, where they are hardest.

    Queries a hundredth to a ten-thousandth of the diagonal off the surface, and at the mesh's own
    vertices, on closed, open and non-orientable fixtures and on a soup of each with flipped,
    duplicated, degenerate and non-manifold fin faces, whose edges do not cancel (no vertices for
    the soups, whose fins pass through some). A crossing missed, or a strip dropped, is off by a
    whole turn or a solid angle, not by rounding. The reference sums the same ``float32`` positions
    in ``float64``, and the bar is three times the worst error, 5.9e-7; the serial ``float32`` sum
    is off by 9e-6. ``wide`` lists every face for the launch that shares a face's queries among
    threads. The result is also bit-identical between two calls.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    device = mesh_wp.device
    query_np = _near_surface_queries_np(mesh_tm, 600, seed=11)
    if soup:
        vertices_wp, faces_wp = numpy_to_warp(*_winding_soup(mesh_tm, seed=7), device)
    else:
        vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
        query_np = np.vstack([query_np, mesh_tm.vertices[:200]])
    query_wp = points_to_warp(query_np, device)

    _force_winding_rays(monkeypatch, enabled=True)
    if wide_faces:
        monkeypatch.setattr(kernel_ray_winding, "WIDE_FACE_CELLS", 0)
    rays_wp = od.proximity.winding_number(vertices_wp, faces_wp, query_wp)
    again_wp = od.proximity.winding_number(vertices_wp, faces_wp, query_wp)

    winding_igl = igl.winding_number(
        vertices_wp.numpy().astype(np.float64),
        faces_wp.numpy().reshape(-1, 3).astype(np.int64),
        query_wp.numpy().astype(np.float64),
    )
    assert np.ptp(winding_igl) > 0.5  # non-vacuity: both sides of the surface are queried
    assert np.allclose(rays_wp.numpy(), np.asarray(winding_igl).ravel(), rtol=0.0, atol=2e-6)
    assert np.array_equal(rays_wp.numpy(), again_wp.numpy())


@pytest.mark.parametrize("faces_kept", ["all", "holes", "holes_flipped"])
@pytest.mark.parity("winding_number", "igl")
def test_winding_number_of_queries_in_line_with_the_vertices(
    device: str, monkeypatch: pytest.MonkeyPatch, faces_kept: str
) -> None:
    """
    Class A: rays through vertices and along edges, on a lattice, against ``igl.winding_number``.

    A box whose sides are grids, and queries on a lattice of the same spacing: every ray runs
    through a vertex, along the edges of the sides, or both, where a crossing counted by strict or
    by closed inequalities alone is counted for no face about the vertex or for several. With faces
    missing and flipped the same rays run through the ends of the boundary's strips, whose angle
    jumps by a turn there. **Mutation probes, measured:** a tied edge given one side whichever way
    it runs fails all three cases, and a strip whose end is on the ray given the formula of the
    others the two open ones.
    """
    mesh_tm = tm.creation.box(extents=(2.0, 2.0, 2.0))
    for _ in range(3):
        mesh_tm = mesh_tm.subdivide()
    vertices_np = np.asarray(mesh_tm.vertices)
    faces_np = np.asarray(mesh_tm.faces)
    rng = np.random.default_rng(3)
    if faces_kept != "all":
        faces_np = faces_np[rng.random(len(faces_np)) < 0.7]
    if faces_kept == "holes_flipped":
        flipped = rng.random(len(faces_np)) < 0.3
        faces_np = np.where(flipped[:, None], faces_np[:, ::-1], faces_np)
    ticks = np.arange(-1.5, 1.51, 0.25)
    lattice_np = np.stack(np.meshgrid(ticks, ticks, ticks), axis=-1).reshape(-1, 3)
    lattice_np = lattice_np[np.abs(lattice_np).max(axis=1) != 1.0]  # off the surface

    _force_winding_rays(monkeypatch, enabled=True)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    query_wp = points_to_warp(lattice_np, device)
    winding_wp = od.proximity.winding_number(vertices_wp, faces_wp, query_wp)
    winding_igl = igl.winding_number(vertices_np, faces_np.astype(np.int64), lattice_np)
    assert np.ptp(winding_igl) > 0.5
    assert np.allclose(winding_wp.numpy(), np.asarray(winding_igl).ravel(), rtol=0.0, atol=1e-5)


def test_winding_number_of_triangles_that_share_no_vertex(
    sphere_irregular_cap: tuple[tm.Trimesh, wp.Mesh], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: an unwelded mesh has the welded one's numbers, loose ones theirs.

    The unwelded cap's edges cancel by position, so its answers are the welded cap's bit for bit. A
    tenth of its triangles, which touch nowhere, have more open edges than faces and go to the sum
    unless the deterministic setting holds; both agree with the serial sum.
    """
    mesh_tm, mesh_wp = sphere_irregular_cap
    device = mesh_wp.device
    corners_np = np.asarray(mesh_tm.triangles).reshape(-1, 3)
    loose_np = np.arange(len(corners_np)).reshape(-1, 3)
    query_wp = points_to_warp(_near_surface_queries_np(mesh_tm, 300, seed=5), device)
    _force_winding_rays(monkeypatch, enabled=True)
    welded_np = od.proximity.winding_number(mesh_wp.points, mesh_wp.indices, query_wp).numpy()
    unwelded_wp = numpy_to_warp(corners_np, loose_np, device)
    assert np.ptp(welded_np) > 0.5
    assert np.array_equal(od.proximity.winding_number(*unwelded_wp, query_wp).numpy(), welded_np)

    sparse_wp = numpy_to_warp(corners_np, loose_np[::10], device)
    serial_np = od.proximity.winding_number(*sparse_wp, query_wp, tiled=False).numpy()
    for exact in (True, False):
        with od.deterministic(exact):
            sparse_np = od.proximity.winding_number(*sparse_wp, query_wp).numpy()
        assert np.allclose(sparse_np, serial_np, rtol=0.0, atol=1e-5)


def test_winding_number_of_queries_that_are_not_finite(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a library comparison: NaN at a query that is not finite, and no other answer moved."""
    mesh_tm, mesh_wp = sphere_irregular
    query_np = _queries_in_bounds_np(mesh_tm, 300, seed=8).astype(np.float32)
    _force_winding_rays(monkeypatch, enabled=True)
    clean_wp = od.proximity.winding_number(
        mesh_wp.points, mesh_wp.indices, points_to_warp(query_np, mesh_wp.device)
    )
    query_np[::4] = [0.0, np.inf, 0.0]
    query_np[2::4] = np.nan
    winding_np = od.proximity.winding_number(
        mesh_wp.points, mesh_wp.indices, points_to_warp(query_np, mesh_wp.device)
    ).numpy()
    assert np.ptp(clean_wp.numpy()[1::2]) > 0.5
    assert np.isnan(winding_np[::2]).all()
    assert np.array_equal(winding_np[1::2], clean_wp.numpy()[1::2])


@pytest.mark.parametrize("path", ["tiled", "rays"])
def test_winding_number_lane_paths_match_igl_on_the_cpu(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """
    Class A: the paths that split work across threads, on the CPU the ``device`` fixture may miss.

    The tiled sum used to perform a block-wide ``wp.tile_sum``, which on the CPU device's one lane
    a block summed one face per 64-face tile and returned a winding number off by up to 0.99; it is
    lane-free now. The rays give the CPU no list of wide faces and one slice of the boundary. The
    CUDA paths are held to igl by ``test_winding_number_random``.
    """
    kernel_device = "cpu"
    mesh_tm = tm.creation.icosphere(subdivisions=3)
    mesh_wp = trimesh_to_warp(mesh_tm, kernel_device)
    query_np = _near_surface_queries_np(mesh_tm, 200, seed=43)
    _force_winding_rays(monkeypatch, enabled=path == "rays")

    winding_igl = igl.winding_number(*mesh_igl(mesh_tm), query_np)
    query_wp = points_to_warp(query_np, kernel_device)
    winding_wp = od.proximity.winding_number(mesh_wp.points, mesh_wp.indices, query_wp, tiled=True)
    assert np.ptp(np.asarray(winding_igl)) > 0.5
    assert np.allclose(winding_wp.numpy(), np.asarray(winding_igl).ravel(), rtol=1e-5, atol=1e-5)


def test_winding_number_in_the_cavity_and_the_shell(
    sphere_irregular_hollow: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: winding 0 in the hollow, 1 in the solid between the shells.

    The cavity's centre is the inner shell's vertex mean (the inward-wound inner shell cancels the
    outer one there); 0.9 of the way to the outer shell's farthest vertex the point is inside the
    outer shell only.
    """
    mesh_tm, mesh_wp = sphere_irregular_hollow
    shells = mesh_tm.split(only_watertight=False)
    inner_tm = min(shells, key=lambda shell: len(shell.vertices))
    outer_tm = max(shells, key=lambda shell: len(shell.vertices))
    centre_np = inner_tm.vertices.mean(axis=0)
    farthest_np = outer_tm.vertices[
        np.argmax(np.linalg.norm(outer_tm.vertices - centre_np, axis=1))
    ]
    points_np = np.array([centre_np, centre_np + 0.9 * (farthest_np - centre_np)], dtype=np.float32)
    points_wp = points_to_warp(points_np, mesh_wp.device)
    winding_wp = od.proximity.winding_number(mesh_wp.points, mesh_wp.indices, points_wp)
    assert np.allclose(winding_wp.numpy(), [0.0, 1.0], atol=1e-3)


# (name, callable) pairs; each callable takes (vertices, faces, points) and returns the tuple of
# arrays the wrapper produces -- closest_point_on_mesh returns three, the other two return one.
_PROXIMITY_EMPTY_POINTS_CASES = [
    ("closest_point_on_mesh", lambda v, f, p: od.proximity.closest_point_on_mesh(v, f, p)),
    ("signed_distance_on_mesh", lambda v, f, p: (od.proximity.signed_distance_on_mesh(v, f, p),)),
    ("winding_number", lambda v, f, p: (od.proximity.winding_number(v, f, p),)),
]


@pytest.mark.parametrize(
    "proximity_fn",
    [case[1] for case in _PROXIMITY_EMPTY_POINTS_CASES],
    ids=[case[0] for case in _PROXIMITY_EMPTY_POINTS_CASES],
)
def test_proximity_empty_points_is_a_noop(
    device: str,
    proximity_fn: Callable[
        [wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.vec3]], tuple[wp.array[object], ...]
    ],
) -> None:
    """Not a library comparison: zero query points give an all-empty result for every operator."""
    vertices = wp.array(np.zeros((3, 3), dtype=np.float32), dtype=wp.vec3, device=device)
    faces = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    points = warp_empty(0, wp.vec3, device)
    for result_wp in proximity_fn(vertices, faces, points):
        assert result_wp.shape == (0,)


# Each wrapper's answer on a mesh with no faces, one fill value per returned array: no closest
# point (NaN), at infinite distance, on no face (-1); and nothing to wind around (0).
_PROXIMITY_EMPTY_FACES_CASES = [
    (
        "closest_point_on_mesh",
        lambda v, f, p: od.proximity.closest_point_on_mesh(v, f, p),
        (math.nan, math.inf, -1),
    ),
    (
        "signed_distance_on_mesh",
        lambda v, f, p: (od.proximity.signed_distance_on_mesh(v, f, p),),
        (math.inf,),
    ),
    ("winding_number", lambda v, f, p: (od.proximity.winding_number(v, f, p),), (0.0,)),
]


@pytest.mark.parametrize(
    ("proximity_fn", "fills"),
    [(case[1], case[2]) for case in _PROXIMITY_EMPTY_FACES_CASES],
    ids=[case[0] for case in _PROXIMITY_EMPTY_FACES_CASES],
)
def test_proximity_empty_faces(
    device: str,
    proximity_fn: Callable[
        [wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.vec3]], tuple[wp.array[object], ...]
    ],
    fills: tuple[float, ...],
) -> None:
    """Not a library comparison: a face-less mesh answers every query with the empty-mesh fill."""
    vertices = wp.zeros(1, dtype=wp.vec3, device=device)
    faces = warp_empty(0, wp.int32, device)
    points = wp.array(np.zeros((2, 3), dtype=np.float32), dtype=wp.vec3, device=device)
    results = proximity_fn(vertices, faces, points)
    assert len(results) == len(fills)
    for result_wp, fill in zip(results, fills, strict=True):
        assert result_wp.shape == (2,)
        values_np = np.asarray(result_wp.numpy(), dtype=np.float64)
        assert np.all(np.isnan(values_np)) if math.isnan(fill) else np.all(values_np == fill)


# --------------------------------------------------------------------------------------
# containing_faces_2d
# --------------------------------------------------------------------------------------


def _triangular_lattice_np(rows: int = 26, cols: int = 30) -> np.ndarray:
    """
    Points of a triangular lattice, whose Delaunay triangulation is equilateral throughout.

    The fixture choice is the whole reason the comparison below can be exact. Any Delaunay
    triangulation of a *bounded* point set has needle triangles along its convex hull, and this
    function's single-candidate query cannot resolve a query lying within ``float32`` noise of the
    shared edge of two needles -- measured at 3 in 20 000 on random points, aspect ratios 2 000 to
    12 000. A triangular lattice has no needles anywhere (aspect ratio 6.93 at worst, 2.31 median),
    including along its hull, so it isolates the algorithm from that resolution limit.
    """
    height = np.sqrt(3.0) / 2.0
    return np.array(
        [(col + 0.5 * (row % 2), row * height) for row in range(rows) for col in range(cols)],
        dtype=np.float64,
    )


@pytest.mark.parity("containing_faces_2d", "scipy", "pyvista")
def test_containing_faces_2d_matches_scipy_and_pyvista(device: str) -> None:
    """
    Class A: the same triangle index as ``Delaunay.find_simplex`` and ``find_containing_cell``.

    Both references are given the *same* triangulation -- scipy's own ``simplices`` are what ordito
    locates against -- so the face numbering is shared and each comparison is an integer array
    equality, ``-1`` for outside included, with no transform at all. Measured agreement is
    ``1.0000000`` over the 40 000 queries against scipy; pyvista is compared on the first 10 000,
    where it measured **1.0000**, with the batched call and a per-point loop giving byte-identical
    answers and no false ``-1``. VTK's only transform is the embedding: it locates in 3-D, so the
    lattice and the queries get a zero ``z``.

    Worth stating explicitly because the neighbouring reference is the opposite:
    ``igl.in_element`` is *unusable* for this question -- it never reports element 0 for a query
    inside it, returns different answers for the same query depending on the batch size, and
    aborts with ``malloc(): invalid size`` on a 200-point Delaunay. VTK's locator has none of
    those defects, so a reader generalizing from libigl would skip a reference that works.

    Non-vacuous in both directions by construction: the query box overhangs the lattice, so roughly
    72% of queries land inside and 28% outside, and both counts are asserted before comparing. An
    implementation returning ``-1`` everywhere, or a face for everything, fails one of them.
    """
    points_np = _triangular_lattice_np()
    triangulation_sp = Delaunay(points_np)
    faces_np = np.ascontiguousarray(triangulation_sp.simplices, dtype=np.int32)
    rng = np.random.default_rng(11)
    queries_np = rng.random((40_000, 2)) * np.array([34.0, 26.0]) - 2.0

    vertices_wp = points_to_warp_uv(points_np, device)
    faces_wp = wp.array(faces_np.ravel(), dtype=wp.int32, device=device)
    queries_wp = points_to_warp_uv(queries_np, device)
    located_wp = od.proximity.containing_faces_2d(vertices_wp, faces_wp, queries_wp).numpy()

    faces_sp = triangulation_sp.find_simplex(queries_np)
    assert (faces_sp >= 0).sum() > 20_000, "the reference places most queries inside"
    assert (faces_sp < 0).sum() > 5_000, "and a substantial minority outside"
    # ordito locates in float32, scipy in float64: a query within float32 rounding of a shared edge
    # may land on either side (one of the 40 000 on macOS arm64, 9e-07 from the edge). A
    # disagreement is admitted only where ordito's face contains the query to that rounding.
    mismatch_np = np.flatnonzero(located_wp != faces_sp)
    assert mismatch_np.size <= 4, "near-ties are rare; more is an algorithm bug"
    assert np.all(located_wp[mismatch_np] >= 0)
    corners_np = points_np[faces_np[located_wp[mismatch_np]]]
    edges_np = np.roll(corners_np, -1, axis=1) - corners_np
    offsets_np = queries_np[mismatch_np, None, :] - corners_np
    signed_np = edges_np[..., 0] * offsets_np[..., 1] - edges_np[..., 1] * offsets_np[..., 0]
    orientation_np = np.sign(signed_np.sum(axis=1, keepdims=True))
    distances_np = orientation_np * signed_np / np.linalg.norm(edges_np, axis=2)
    rounding = 8.0 * np.finfo(np.float32).eps * np.abs(queries_np).max()
    assert np.all(distances_np.min(axis=1) >= -rounding)

    n_pv = 10_000
    mesh_pv = pv.PolyData.from_regular_faces(
        np.column_stack([points_np, np.zeros(points_np.shape[0])]), faces_np
    )
    queries_3d_np = np.column_stack([queries_np[:n_pv], np.zeros(n_pv)])
    located_pv = np.asarray(mesh_pv.find_containing_cell(queries_3d_np))
    assert (located_pv >= 0).sum() > 5_000, "the reference places most queries inside"
    assert (located_pv < 0).sum() > 1_000, "and a substantial minority outside"
    assert np.array_equal(located_wp[:n_pv], located_pv)


def test_containing_faces_2d_locates_every_triangle_from_its_centroid(device: str) -> None:
    """
    Every triangle contains its own centroid, so locating the centroids must be the identity.

    A different failure mode from the random-query test: it visits *all* faces exactly once, so a
    face never reachable by the query -- one dropped from the BVH, or one whose barycentric test is
    mis-signed -- shows up here even if random queries happen to miss it.
    """
    points_np = _triangular_lattice_np(rows=12, cols=14)
    faces_np = np.ascontiguousarray(Delaunay(points_np).simplices, dtype=np.int32)
    centroids_np = points_np[faces_np].mean(axis=1)

    vertices_wp = points_to_warp_uv(points_np, device)
    faces_wp = wp.array(faces_np.ravel(), dtype=wp.int32, device=device)
    centroids_wp = points_to_warp_uv(centroids_np, device)

    located_np = od.proximity.containing_faces_2d(vertices_wp, faces_wp, centroids_wp).numpy()

    assert np.array_equal(located_np, np.arange(faces_np.shape[0], dtype=np.int32))


def test_containing_faces_2d_degrades_only_on_needle_triangles(device: str) -> None:
    """
    The documented resolution limit, pinned: on extreme slivers a query can come back ``-1``.

    A Delaunay triangulation of random points always has needles along its convex hull, and a query
    within ``float32`` noise of the shared edge of two of them may be attributed to neither: the
    nearest triangle by distance is the neighbour, and the barycentric test then rejects it.

    Asserted as a *bounded* failure of a *specific* shape, not as a tolerance: at least 99.9% of
    queries agree with scipy, and every disagreement is ordito reporting ``-1`` -- never a
    different face, which would be a wrong answer rather than a declined one. Measured: 3 in
    20 000, on triangles of aspect ratio 1 900 to 12 400.
    """
    rng = np.random.default_rng(0)
    points_np = rng.random((2_000, 2)) * 4.0 - 2.0
    triangulation_sp = Delaunay(points_np)
    faces_np = np.ascontiguousarray(triangulation_sp.simplices, dtype=np.int32)
    queries_np = rng.random((20_000, 2)) * 5.0 - 2.5

    vertices_wp = points_to_warp_uv(points_np, device)
    faces_wp = wp.array(faces_np.ravel(), dtype=wp.int32, device=device)
    queries_wp = points_to_warp_uv(queries_np, device)

    faces_wp_np = od.proximity.containing_faces_2d(vertices_wp, faces_wp, queries_wp).numpy()

    faces_sp = triangulation_sp.find_simplex(queries_np)
    assert (faces_wp_np == faces_sp).mean() >= 0.999
    disagreement = faces_wp_np != faces_sp
    assert np.all(faces_wp_np[disagreement] == -1), "declines, never a different face"


def test_containing_faces_2d_single_triangle(device: str) -> None:
    """
    Not a library comparison: one triangle locates inside, outside and a vertex; empty inputs.

    The tolerance carries no weight here. No queries give no answers; no faces give ``-1`` for
    every query.
    """
    vertices_wp = wp.array(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        dtype=wp.vec2,
        device=device,
    )
    faces_wp = wp.array(np.array([0, 1, 2], dtype=np.int32), dtype=wp.int32, device=device)
    queries_wp = wp.array(
        np.array([[0.25, 0.25], [0.9, 0.9], [0.0, 0.0], [-5.0, 3.0]], dtype=np.float32),
        dtype=wp.vec2,
        device=device,
    )
    located_np = od.proximity.containing_faces_2d(vertices_wp, faces_wp, queries_wp).numpy()
    assert np.array_equal(located_np, [0, -1, 0, -1])

    no_queries_wp = wp.zeros(0, dtype=wp.vec2, device=device)
    assert od.proximity.containing_faces_2d(vertices_wp, faces_wp, no_queries_wp).size == 0
    no_faces_wp = wp.zeros(0, dtype=wp.int32, device=device)
    assert np.array_equal(
        od.proximity.containing_faces_2d(vertices_wp, no_faces_wp, queries_wp).numpy(), [-1] * 4
    )
