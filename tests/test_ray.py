"""Regression tests for ``ordito.ray`` against trimesh."""

from __future__ import annotations

import manifold3d as m3
import numpy as np
import open3d as o3d
import pytest
import trimesh as tm
import warp as wp
from meshlib import mrmeshpy as mm

import ordito as od
from ordito._common import inside_by_crossings, pack_tree, ray_tree, widen_tree
from tests.conftest import BOUNDARY_MESHES, CLOSED_MESHES, OPEN_MESHES
from tests.conversions import (
    float32_trimesh,
    numpy_to_meshlib_point_vector,
    numpy_to_warp,
    points_to_pyvista,
    points_to_warp,
    trimesh_to_meshlib,
    trimesh_to_open3d_t,
    trimesh_to_pyvista,
    warp_empty,
)


def _assert_longest_ray_allclose(distances_wp_np: np.ndarray, distances_tm_np: np.ndarray) -> None:
    assert np.array_equal(np.isinf(distances_wp_np), np.isinf(distances_tm_np))
    finite_tm = ~np.isinf(distances_tm_np)
    if finite_tm.any():
        assert np.allclose(
            distances_wp_np[finite_tm], distances_tm_np[finite_tm], rtol=1e-5, atol=1e-5
        )


def _assert_packed_tree_casts_as_warp(
    mesh_wp: wp.Mesh, monkeypatch: pytest.MonkeyPatch, layout: int, max_t: float = 1e6
) -> np.ndarray:
    """Cast one ray set over Warp's tree and ``layout``'s; the hits agree. Return which rays hit."""
    device = mesh_wp.device
    rng = np.random.default_rng(29)
    points_np = mesh_wp.points.numpy()
    lower, extent = points_np.min(axis=0), np.ptp(points_np, axis=0)
    origins_np = lower + extent * rng.uniform(-0.2, 1.2, size=(3000, 3))
    # Rays from the vertices along the axes meet boxes edge-on; the last ones are not rays at all.
    on_surface = rng.integers(0, len(points_np), 600)
    origins_np = np.concatenate([origins_np, points_np[on_surface], origins_np[:4]])
    directions_np = rng.normal(size=origins_np.shape)
    signs = np.where(np.arange(600) % 2, 1.0, -1.0)
    directions_np[3000:3600] = np.eye(3)[np.arange(600) % 3] * signs[:, None]
    directions_np[-4:] = [[np.nan] * 3, [0.0] * 3, [np.inf, 0.0, 0.0], [1.0, 0.0, np.nan]]
    rays = points_to_warp(origins_np, device), points_to_warp(directions_np, device)

    answers: list[tuple[np.ndarray, ...]] = []
    tree = widen_tree(mesh_wp) if layout == 2 else pack_tree(mesh_wp, padded=True)
    assert tree is not None
    for used in ((None, 0), (tree, layout)):
        monkeypatch.setattr(od.ray, "ray_tree", lambda *_, used=used, **_kw: used)
        _locations, distances, faces, weights = od.ray.first_hits(mesh_wp, *rays, max_t=max_t)
        hits = od.ray.intersects_any(mesh_wp, *rays, max_t=max_t)
        answers.append((distances.numpy(), faces.numpy(), weights.numpy(), hits.numpy()))
    (t_np, face_np, weights_np, any_np), (t_rt, face_rt, weights_rt, any_rt) = answers
    hit = face_np >= 0
    assert np.array_equal(hit, face_rt >= 0)
    assert np.array_equal(hit, any_np)
    assert np.array_equal(hit, any_rt)
    assert np.allclose(t_np[hit], t_rt[hit], rtol=1e-6, atol=1e-6)
    # The weights go with the face, which only a tie leaves open.
    same_face = hit & (face_np == face_rt)
    assert np.allclose(weights_np[same_face], weights_rt[same_face], rtol=0.0, atol=1e-5)
    assert not hit[-4:].any()
    return hit


def _upward_rays(mesh_tm: tm.Trimesh, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    ``n`` rays starting below the mesh and firing ``+z``, with origins inside its xy footprint.

    Drawing the origins from the unit square instead put every one of them outside the x-extent of
    both the ``icosahedron`` and ``hemisphere`` fixtures -- each translated by ``(-1, 0, 2)`` -- so
    all three ``intersects_*`` comparisons below ran on 256 misses, asserted that two all-miss
    answers agree, and duplicated the all-miss test. Measured: 140 of 256 rays hit the
    icosahedron, 134 the hemisphere and 174 ``saddle_graded``. ``test_ray_queries_miss_together``
    keeps its own construction, which misses for a robust reason -- firing ``+y`` from below never
    leaves the plane ``z = min_z - 5`` -- rather than by an accident of where the fixture sits.
    """
    rng = np.random.default_rng(seed)
    # The footprint is widened by a tenth of its extent on each side so that some rays miss even a
    # height field: ``saddle_graded`` covers its whole xy box, and a draw inside the box hit it 256
    # times out of 256.
    lower, upper = mesh_tm.bounds[0, :2], mesh_tm.bounds[1, :2]
    margin = 0.1 * (upper - lower)
    origins_np = np.column_stack(
        (
            rng.uniform(lower - margin, upper + margin, size=(n, 2)),
            np.full(n, mesh_tm.bounds[0, 2] - 5.0),
        )
    ).astype(np.float32)
    directions_np = np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32)
    return origins_np, directions_np


_LAYOUTS = [pytest.param(1, id="packed"), pytest.param(2, id="wide")]


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("builder", [None, "sah", "median", "cubql"])
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded", "unit_box"])
def test_packed_tree_casts_as_warp(
    request: pytest.FixtureRequest,
    mesh_name: str,
    builder: str | None,
    layout: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ordito against ordito: ``ray_tree``'s layouts give ``wp.mesh_query_ray``'s hits.

    Through ``first_hits`` and ``intersects_any``, over the tree of every builder Warp has, whose
    node numberings differ, and again after the mesh has been refit to moved vertices. The weights
    are compared where both name one face; two hit at one distance may be named either way. The
    library comparisons below carry the oracles.
    """
    _mesh_tm, fixture_wp = request.getfixturevalue(mesh_name)
    device = fixture_wp.device
    if layout == 2 and device.is_cpu:
        pytest.skip("the wide layout is CUDA's")
    if builder == "cubql" and (device.is_cpu or not wp.is_cubql_available()):
        builder = None  # the CPU device has no cuBQL builder and takes its default
    mesh_wp = wp.Mesh(
        points=wp.clone(fixture_wp.points), indices=fixture_wp.indices, bvh_constructor=builder
    )
    hit = _assert_packed_tree_casts_as_warp(mesh_wp, monkeypatch, layout)
    assert 0.05 < hit.mean() < 0.95  # both answers occur
    capped = _assert_packed_tree_casts_as_warp(mesh_wp, monkeypatch, layout, max_t=0.1)
    assert 0 < capped.sum() < hit.sum()
    moved_np = mesh_wp.points.numpy() * [1.0, 0.5, 2.0] + [3.0, 0.0, -1.0]
    mesh_wp.points = points_to_warp(moved_np, device)
    assert 0.05 < _assert_packed_tree_casts_as_warp(mesh_wp, monkeypatch, layout).mean() < 0.95


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("n_copies", [1, 3, 32, 200])
def test_packed_tree_over_coincident_faces(
    device: str, n_copies: int, layout: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: trees with no node to open, and leaves of many faces.

    One face or three is a tree whose root is a leaf; 200 coincident faces share one Morton code,
    so the CUDA builder splits them by index alone.
    """
    if layout == 2 and (device == "cpu" or n_copies == 1):
        pytest.skip("the wide layout is CUDA's, and needs two faces")
    vertices_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.2], [0.0, 1.0, 0.4]])
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, np.tile([[0, 1, 2]], (n_copies, 1)), device)
    mesh_wp = wp.Mesh(points=vertices_wp, indices=faces_wp)
    if layout == 2 and n_copies == 200:
        assert widen_tree(mesh_wp) is None  # more than a treelet's faces in one of Warp's leaves
        return
    hit = _assert_packed_tree_casts_as_warp(mesh_wp, monkeypatch, layout)
    assert 0 < hit.sum() < hit.shape[0]


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e12])
@pytest.mark.parametrize("offset", [0.0, 3e3])
def test_wide_tree_casts_as_warp_at_any_scale(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
    scale: float,
    offset: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ordito against ordito: the wide layout's grids hold their boxes at any size and place.

    Every node rounds its children's boxes to a grid of its own; a box rounded inward loses hits.
    The 3 000 of an extent of about 2 leaves a face a few ``float32`` steps across.
    """
    _mesh_tm, fixture_wp = saddle_graded
    if wp.get_device(fixture_wp.device).is_cpu:
        pytest.skip("the wide layout is CUDA's")
    points_np = (fixture_wp.points.numpy().astype(np.float64) + offset) * scale
    mesh_wp = wp.Mesh(
        points=points_to_warp(points_np, fixture_wp.device), indices=fixture_wp.indices
    )
    hit = _assert_packed_tree_casts_as_warp(mesh_wp, monkeypatch, 2, max_t=1e30)
    assert 0.05 < hit.mean() < 0.95


@pytest.mark.parametrize("case", ["plain", "non_finite", "huge", "cubql"])
def test_ray_tree_widens_what_it_can(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], case: str
) -> None:
    """
    Not a library comparison: which layout a number of rays gets is ordito's own choice.

    A mesh with a vertex at infinity, or whose squared extent is past ``float32``, has no grid to
    round to, and keeps the packed layout however many the rays. A cuBQL tree has no runs of faces
    to build again and is replaced.
    """
    _mesh_tm, fixture_wp = sphere_irregular
    device = wp.get_device(fixture_wp.device)
    if case == "cubql" and not (device.is_cuda and wp.is_cubql_available()):
        pytest.skip("no cuBQL builder")
    points_np = fixture_wp.points.numpy()
    if case == "non_finite":
        points_np[7] = np.inf
    elif case == "huge":
        points_np *= 1e20
    mesh_wp = wp.Mesh(
        points=points_to_warp(points_np, device),
        indices=fixture_wp.indices,
        bvh_constructor="cubql" if case == "cubql" else None,
    )
    few, some, many = (ray_tree(mesh_wp, n)[1] for n in (100, 1 << 20, 1 << 30))
    if device.is_cpu:
        assert (few, some, many) == (0, 0, 0)
    else:
        assert (few, some, many) == (0, 1, 2 if case in ("plain", "cubql") else 1)


def test_intersects_location_ascends_under_the_deterministic_setting(
    sphere_irregular_hollow: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: the ordered (setting on) and the atomic-slot (off) forms agree.

    The hits are the same rows either way; on, they come back in ascending ray order, and the
    setting is what makes two CUDA runs list them identically. Each ray crosses the hollow shell
    four times, so most rays hit and the order is not trivially sorted.
    """
    mesh_tm, mesh_wp = sphere_irregular_hollow
    rng = np.random.default_rng(3)
    n = 2000
    center = mesh_tm.bounds.mean(axis=0)
    directions_np = rng.normal(size=(n, 3)).astype(np.float32)
    origins_np = center - 3.0 * directions_np / np.linalg.norm(directions_np, axis=1)[:, None]
    origins_np = origins_np.astype(np.float32)
    origins_wp = points_to_warp(origins_np, mesh_wp.device)
    directions_wp = points_to_warp(directions_np, mesh_wp.device)

    loc_wp, ray_wp, tri_wp = od.ray.intersects_location(mesh_wp, origins_wp, directions_wp)
    with od.config.deterministic(False):
        loc_off_wp, ray_off_wp, tri_off_wp = od.ray.intersects_location(
            mesh_wp, origins_wp, directions_wp
        )
    ray_np = ray_wp.numpy()
    assert ray_np.size > n // 2
    assert (np.diff(ray_np) > 0).all()
    order = np.argsort(ray_off_wp.numpy(), kind="stable")
    assert np.array_equal(ray_np, ray_off_wp.numpy()[order])
    assert np.array_equal(tri_wp.numpy(), tri_off_wp.numpy()[order])
    assert np.array_equal(loc_wp.numpy(), loc_off_wp.numpy()[order])


def test_ray_queries_miss_together(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A on an all-miss answer, which is a claim here rather than a vacuous comparison.

    Firing ``+y`` from below the mesh never leaves the plane ``z = min_z - 5``, so every ray
    misses for a robust reason, and each query states the emptiness explicitly (see
    ``_upward_rays``): an empty location table, every first-hit face ``-1`` and trimesh's, an
    all-``False`` hit mask and trimesh's, and an infinite longest ray as ``trimesh.proximity``
    reports it.
    """
    mesh_tm, mesh_wp = sphere_irregular
    n = 100
    origins_np = np.random.default_rng(1).random((n, 3)).astype(np.float32)
    directions_np = np.tile([0.0, 1.0, 0.0], (n, 1)).astype(np.float32)
    origins_np[:, 2] = mesh_tm.bounds[0, 2] - 5.0
    origins_wp = points_to_warp(origins_np, mesh_wp.device)
    directions_wp = points_to_warp(directions_np, mesh_wp.device)

    loc_wp, ray_wp, tri_wp = od.ray.intersects_location(mesh_wp, origins_wp, directions_wp)
    assert loc_wp.size == 0
    assert tri_wp.size == 0
    assert ray_wp.size == 0

    triangle_wp = od.ray.intersects_first(mesh_wp, origins_wp, directions_wp).numpy()
    assert np.array_equal(triangle_wp, mesh_tm.ray.intersects_first(origins_np, directions_np))
    assert (triangle_wp == -1).all()

    hit_wp = od.ray.intersects_any(mesh_wp, origins_wp, directions_wp).numpy()
    assert np.array_equal(hit_wp, mesh_tm.ray.intersects_any(origins_np, directions_np))
    assert not hit_wp.any()

    distances_wp_np = od.ray.longest_ray(mesh_wp, origins_wp, directions_wp).numpy()
    distances_tm_np = tm.proximity.longest_ray(mesh_tm, origins_np, directions_np)
    _assert_longest_ray_allclose(distances_wp_np, distances_tm_np)
    assert np.isinf(distances_wp_np).all()


def _multi_ray_intersect_ml(
    mesh_part_ml: mm.MeshPart, origins_np: np.ndarray, directions_np: np.ndarray
) -> mm.MultiRayMeshIntersectResult:
    """
    Run MeshLib's batched ray query, requesting every output field.

    The fields are **opt-in and silently so**: ``MultiRayMeshIntersectResult`` starts with every
    one of ``isectFaces`` / ``isectPts`` / ``rayDistances`` / ``intersectingRays`` set to ``None``,
    and ``multiRayMeshIntersect`` fills only the ones already holding a container. A result read
    without this step is all ``None`` with no error raised anywhere.
    """
    origins_ml = numpy_to_meshlib_point_vector(np.asarray(origins_np, dtype=np.float64))
    directions_ml = numpy_to_meshlib_point_vector(np.asarray(directions_np, dtype=np.float64))

    result_ml = mm.MultiRayMeshIntersectResult()
    result_ml.isectFaces = mm.std_vector_Id_FaceTag()
    result_ml.isectPts = mm.std_vector_Vector3_float()
    result_ml.rayDistances = mm.std_vector_float()
    result_ml.intersectingRays = mm.BitSet()
    mm.multiRayMeshIntersect(mesh_part_ml, origins_ml, directions_ml, result_ml)
    return result_ml


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
@pytest.mark.parity("intersects_first", "meshlib")
@pytest.mark.parity("intersects_any", "meshlib")
@pytest.mark.parity("intersects_location", "meshlib")
def test_intersects_match_meshlib(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A on all three: ``multiRayMeshIntersect`` answers every one of them from one traversal.

    The batched call is the pairing rather than the per-ray ``rayMeshIntersect`` (which agrees too,
    on every one of 100 rays) because a Python loop over rays would be measuring the loop -- the
    same reason the curvature comparisons use ``mrmeshnumpy``'s batched forms. Its four outputs map
    one-to-one onto ordito's three entry points: ``isectFaces`` is ``intersects_first``'s dense
    face array, ``intersectingRays`` is ``intersects_any``'s mask, and ``isectPts`` paired with
    that bitset is ``intersects_location``'s compacted ``(points, rays, faces)`` triple, compared
    as returned: under the deterministic setting the suite runs with, the compaction emits rows in
    ascending ray order.

    Two conventions, both named. MeshLib returns the hits **densely** with an invalid ``FaceId``
    where ordito writes ``-1``, so the transform on the first form is ``FaceId -> int`` with
    invalid mapping to ``-1``; and its location output is dense too, so the class-B half is
    selecting the rows ``intersectingRays`` marks, in ray order, which is the order ordito's
    compaction already produces.

    Non-vacuous: on every fixture some but not all of the 256 rays hit, so neither the hit mask
    nor the location table is empty or full, and the miss rays check the ``-1`` convention.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    origins_np, directions_np = _upward_rays(mesh_tm, 256, seed=0)
    origins_wp = points_to_warp(origins_np, mesh_wp.device)
    directions_wp = points_to_warp(directions_np, mesh_wp.device)

    result_ml = _multi_ray_intersect_ml(
        mm.MeshPart(trimesh_to_meshlib(mesh_tm)), origins_np, directions_np
    )
    hit_ml = np.zeros(origins_np.shape[0], dtype=bool)
    hit_ml[list(result_ml.intersectingRays)] = True
    faces_ml = np.array(
        [
            int(face_ml) if valid else -1
            for face_ml, valid in zip(result_ml.isectFaces, hit_ml, strict=True)
        ],
        dtype=np.int32,
    )
    points_ml = np.array([[point.x, point.y, point.z] for point in result_ml.isectPts])

    assert 0 < hit_ml.sum() < origins_np.shape[0]  # both branches present

    faces_wp = od.ray.intersects_first(mesh_wp, origins_wp, directions_wp)
    assert np.array_equal(faces_wp.numpy(), faces_ml)

    hit_wp = od.ray.intersects_any(mesh_wp, origins_wp, directions_wp)
    assert np.array_equal(hit_wp.numpy(), hit_ml)

    locations_wp, rays_wp, triangles_wp = od.ray.intersects_location(
        mesh_wp, origins_wp, directions_wp
    )
    assert np.array_equal(rays_wp.numpy(), np.flatnonzero(hit_ml))
    assert np.array_equal(triangles_wp.numpy(), faces_ml[hit_ml])
    assert np.allclose(locations_wp.numpy(), points_ml[hit_ml], rtol=1e-5, atol=1e-5)


@pytest.mark.parity("intersects_first", "open3d")
@pytest.mark.parity("intersects_any", "open3d")
@pytest.mark.parity("intersects_location", "open3d")
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_intersects_match_open3d(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A on the first two, Class B on the third: Embree answers each group with its own method.

    One method per group, not one method for all three -- which is the correction this test carries.
    ``test_occlusions`` is a genuine **any-hit** traversal and returns nothing else, so it is
    ``intersects_any``'s exact counterpart and the only reference in the suite that is allowed to
    stop early (MeshLib's ``closestIntersect`` stays on). ``cast_rays`` returns ``primitive_ids``
    and ``t_hit`` densely, which is ``intersects_first`` directly and ``intersects_location`` after
    one transform.

    Two conventions, both named. A miss is ``RaycastingScene.INVALID_ID`` where ordito writes
    ``-1``, and ``t_hit`` is ``inf`` there. And the hit *position* is not returned at all: it is
    ``origin + t_hit * direction``, which is the class-B half -- the same
    ``float32`` recomputation ordito's kernel does, so the two agree to the ray parameter's own
    precision rather than exactly.

    No row reordering: with the deterministic setting the suite runs under, ordito's
    ``intersects_location`` returns its rows in ascending ray order, which is the order
    ``np.flatnonzero`` of the reference's hit mask produces, so the rows are compared as returned.

    Non-vacuous: the assert requires both branches present in the hit mask, so a scene that hit
    everything or nothing would fail rather than agree.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    origins_np, directions_np = _upward_rays(mesh_tm, 256, seed=0)
    origins_wp = points_to_warp(origins_np, mesh_wp.device)
    directions_wp = points_to_warp(directions_np, mesh_wp.device)

    scene_o3d = o3d.t.geometry.RaycastingScene()
    scene_o3d.add_triangles(
        o3d.core.Tensor(  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults
            np.ascontiguousarray(mesh_tm.vertices, dtype=np.float32), dtype=o3d.core.Dtype.Float32
        ),
        o3d.core.Tensor(  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults
            np.ascontiguousarray(mesh_tm.faces, dtype=np.uint32), dtype=o3d.core.Dtype.UInt32
        ),
    )
    rays_o3d = o3d.core.Tensor(  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults
        np.ascontiguousarray(np.hstack([origins_np, directions_np]), dtype=np.float32),
        dtype=o3d.core.Dtype.Float32,
    )
    hit_o3d = scene_o3d.test_occlusions(rays_o3d).numpy()
    cast_o3d = scene_o3d.cast_rays(rays_o3d)
    faces_o3d = cast_o3d["primitive_ids"].numpy().astype(np.int64)
    distance_o3d = cast_o3d["t_hit"].numpy().astype(np.float64)
    faces_o3d = np.where(faces_o3d == o3d.t.geometry.RaycastingScene.INVALID_ID, -1, faces_o3d)

    assert 0 < hit_o3d.sum() < origins_np.shape[0]  # both branches present
    # The any-hit answer and the nearest-hit answer are the same mask, which pins the two methods.
    assert np.array_equal(hit_o3d, faces_o3d >= 0)

    assert np.array_equal(
        od.ray.intersects_first(mesh_wp, origins_wp, directions_wp).numpy(),
        faces_o3d.astype(np.int32),
    )
    assert np.array_equal(
        od.ray.intersects_any(mesh_wp, origins_wp, directions_wp).numpy(), hit_o3d
    )

    locations_wp, rays_wp, triangles_wp = od.ray.intersects_location(
        mesh_wp, origins_wp, directions_wp
    )
    assert np.array_equal(rays_wp.numpy(), np.flatnonzero(hit_o3d))
    assert np.array_equal(triangles_wp.numpy(), faces_o3d[hit_o3d].astype(np.int32))
    # The hit position is a transform of t_hit, not an output: origin + t * direction.
    points_o3d = origins_np[hit_o3d] + distance_o3d[hit_o3d, None] * directions_np[hit_o3d]
    assert np.allclose(locations_wp.numpy(), points_o3d, rtol=1e-5, atol=1e-5)


@pytest.mark.parity("intersects_first", "trimesh")
@pytest.mark.parity("intersects_any", "trimesh")
@pytest.mark.parity("intersects_location", "trimesh")
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_intersects_match_trimesh(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A on all three, on rays that hit: trimesh's embree intersector, method for method.

    ``Trimesh.ray`` is ``ray_pyembree.RayMeshIntersector`` here (``embreex`` is a test
    dependency), so the reference is Embree in ``float32``, not trimesh's pure-Python engine; the
    first assert pins that. ``intersects_first`` and ``intersects_any`` are compared as returned
    (``-1`` for a miss on both sides); ``intersects_location(multiple_hits=False)`` returns one row
    per hitting ray in ascending ray order, which is ordito's order under the deterministic setting
    the suite runs with, so its three outputs are compared as returned. Measured on CUDA: every
    face and ray equal and the hit points within 9.9e-07 on both fixtures.
    ``test_ray_queries_miss_together`` holds the all-miss case.

    Non-vacuous: some but not all of the 256 rays hit on each fixture.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    assert isinstance(mesh_tm.ray, tm.ray.ray_pyembree.RayMeshIntersector)
    origins_np, directions_np = _upward_rays(mesh_tm, 256, seed=0)
    origins_wp = points_to_warp(origins_np, mesh_wp.device)
    directions_wp = points_to_warp(directions_np, mesh_wp.device)

    faces_tm = mesh_tm.ray.intersects_first(origins_np, directions_np)
    hit_tm = mesh_tm.ray.intersects_any(origins_np, directions_np)
    locations_tm, rays_tm, triangles_tm = mesh_tm.ray.intersects_location(
        origins_np, directions_np, multiple_hits=False
    )
    assert 0 < hit_tm.sum() < origins_np.shape[0]  # both branches present

    assert np.array_equal(
        od.ray.intersects_first(mesh_wp, origins_wp, directions_wp).numpy(), faces_tm
    )
    assert np.array_equal(od.ray.intersects_any(mesh_wp, origins_wp, directions_wp).numpy(), hit_tm)
    locations_wp, rays_wp, triangles_wp = od.ray.intersects_location(
        mesh_wp, origins_wp, directions_wp
    )
    assert np.array_equal(rays_wp.numpy(), rays_tm)
    assert np.array_equal(triangles_wp.numpy(), triangles_tm)
    assert np.allclose(locations_wp.numpy(), locations_tm, rtol=1e-5, atol=1e-5)


@pytest.mark.parity(
    "intersects_first",
    "pyvista",
    benchmarked=False,
    reason="VTK's ray_trace casts one ray a call through its OBB tree, so a row would time a "
    "Python loop over 10 000 rays rather than the traversal; trimesh, meshlib and open3d carry "
    "the batched rows.",
)
@pytest.mark.parity(
    "intersects_location",
    "pyvista",
    benchmarked=False,
    reason="VTK's ray_trace casts one ray a call through its OBB tree, so a row would time a "
    "Python loop over 10 000 rays rather than the traversal; trimesh, meshlib and open3d carry "
    "the batched rows.",
)
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_intersects_match_pyvista_ray_trace(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class B: VTK's ``ray_trace``, ray by ray, gives the nearest hit's face and point.

    Two named transforms. ``ray_trace`` takes a *segment*, so each ray runs from its origin to a
    point past the mesh's far side; and it returns every crossing (``first_point=True`` trims the
    points but not the cell ids), so the nearest point and the id beside it are the first hit.
    A miss returns nothing, written ``-1``. Measured on CUDA: every face equal and the points
    within 7.3e-07 (VTK computes in ``float64``) on both fixtures, 64 rays each.

    Non-vacuous: some but not all rays hit.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    origins_np, directions_np = _upward_rays(mesh_tm, 64, seed=0)
    origins_wp = points_to_warp(origins_np, mesh_wp.device)
    directions_wp = points_to_warp(directions_np, mesh_wp.device)

    mesh_pv = trimesh_to_pyvista(mesh_tm)
    reach = 2.0 * float(np.linalg.norm(mesh_tm.extents)) + 10.0  # past the far side from any origin
    faces_pv = np.full(origins_np.shape[0], -1, dtype=np.int32)
    points_pv = np.zeros((origins_np.shape[0], 3))
    for ray, (origin_np, direction_np) in enumerate(
        zip(origins_np.astype(np.float64), directions_np.astype(np.float64), strict=True)
    ):
        crossings_pv, cells_pv = mesh_pv.ray_trace(origin_np, origin_np + reach * direction_np)
        crossings_pv = np.asarray(crossings_pv).reshape(-1, 3)
        if crossings_pv.shape[0] == 0:
            continue
        nearest = int(np.argmin(np.linalg.norm(crossings_pv - origin_np, axis=1)))
        faces_pv[ray] = int(np.asarray(cells_pv)[nearest])
        points_pv[ray] = crossings_pv[nearest]
    hit_pv = faces_pv >= 0
    assert 0 < hit_pv.sum() < origins_np.shape[0]  # both branches present

    assert np.array_equal(
        od.ray.intersects_first(mesh_wp, origins_wp, directions_wp).numpy(), faces_pv
    )
    locations_wp, rays_wp, triangles_wp = od.ray.intersects_location(
        mesh_wp, origins_wp, directions_wp
    )
    assert np.array_equal(rays_wp.numpy(), np.flatnonzero(hit_pv))
    assert np.array_equal(triangles_wp.numpy(), faces_pv[hit_pv])
    assert np.allclose(locations_wp.numpy(), points_pv[hit_pv], rtol=1e-5, atol=1e-5)


def _cast_open3d(
    mesh_tm: tm.Trimesh, origins_np: np.ndarray, directions_np: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Embree's first hit per ray through open3d: distance, face and corner weights in ordito's order.

    ``cast_rays`` reports a hit's ``primitive_uvs`` ``(u, v)`` with the point at
    ``(1 - u - v) a + u b + v c``, so the weights on the corners in order are
    ``(1 - u - v, u, v)``. A miss is ``INVALID_ID`` (written ``-1`` here) with ``t_hit`` ``inf``.
    """
    scene_o3d = o3d.t.geometry.RaycastingScene()
    scene_o3d.add_triangles(
        o3d.core.Tensor(  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults
            np.ascontiguousarray(mesh_tm.vertices, dtype=np.float32), dtype=o3d.core.Dtype.Float32
        ),
        o3d.core.Tensor(  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults
            np.ascontiguousarray(mesh_tm.faces, dtype=np.uint32), dtype=o3d.core.Dtype.UInt32
        ),
    )
    rays_o3d = o3d.core.Tensor(  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults
        np.ascontiguousarray(np.hstack([origins_np, directions_np]), dtype=np.float32),
        dtype=o3d.core.Dtype.Float32,
    )
    cast_o3d = scene_o3d.cast_rays(rays_o3d)
    faces_o3d = cast_o3d["primitive_ids"].numpy().astype(np.int64)
    faces_o3d = np.where(faces_o3d == o3d.t.geometry.RaycastingScene.INVALID_ID, -1, faces_o3d)
    uv_o3d = cast_o3d["primitive_uvs"].numpy().astype(np.float64)
    weights_o3d = np.column_stack([1.0 - uv_o3d[:, 0] - uv_o3d[:, 1], uv_o3d[:, 0], uv_o3d[:, 1]])
    return cast_o3d["t_hit"].numpy().astype(np.float64), faces_o3d, weights_o3d


def _rays_through_np(mesh_tm: tm.Trimesh, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` rays from inside the mesh's bounding box along random unit directions."""
    rng = np.random.default_rng(seed)
    lower, upper = mesh_tm.bounds
    origins_np = rng.uniform(lower, upper, size=(n, 3)).astype(np.float32)
    directions_np = rng.normal(size=(n, 3))
    directions_np /= np.linalg.norm(directions_np, axis=1, keepdims=True)
    return origins_np, directions_np.astype(np.float32)


@pytest.mark.parity("first_hits", "open3d")
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
@pytest.mark.parametrize("both_ways", [False, True])
def test_first_hits_match_open3d(
    request: pytest.FixtureRequest, mesh_name: str, both_ways: bool
) -> None:
    """
    Class A on the face and the distance, Class B on the weights: Embree's ``cast_rays``.

    ``cast_rays`` returns every ray's first hit densely, as ``first_hits`` does: ``t_hit`` along
    the unit ray (the distance), ``primitive_ids`` (the face, ``INVALID_ID`` for ``-1``) and
    ``primitive_uvs``, the hit's coordinates in Embree's convention, which ``_cast_open3d`` turns
    into weights on the corners in order -- the named transform. With ``both_ways`` the reference
    is two casts, along each direction and its negation, the nearer kept and a backward one
    negated, the forward one on a tie. Measured on both devices: every face equal, distances
    within 7.2e-07 and weights within 8.4e-06 (the needles of ``saddle_graded``; 2.7e-06 on the
    sphere). The location is ``origin + distance * direction`` on both sides
    (``test_intersects_match_open3d`` pins that transform), so here it is checked against the
    returned weights instead: their weighted sum of the face's corners is the hit.

    Non-vacuous: rays start inside the mesh's box in random directions, so both hits and misses
    occur, and with ``both_ways`` some of the kept hits are backward ones.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    origins_np, directions_np = _rays_through_np(mesh_tm, 256, seed=0)
    origins_wp = points_to_warp(origins_np, mesh_wp.device)
    directions_wp = points_to_warp(directions_np, mesh_wp.device)
    locations_wp, distances_wp, faces_wp, weights_wp = od.ray.first_hits(
        mesh_wp, origins_wp, directions_wp, both_ways=both_ways
    )

    distance_o3d, faces_o3d, weights_o3d = _cast_open3d(mesh_tm, origins_np, directions_np)
    if both_ways:
        back_distance_o3d, back_faces_o3d, back_weights_o3d = _cast_open3d(
            mesh_tm, origins_np, -directions_np
        )
        backward_np = back_distance_o3d < distance_o3d
        assert backward_np.any()  # some kept hits are backward ones
        distance_o3d = np.where(backward_np, -back_distance_o3d, distance_o3d)
        faces_o3d = np.where(backward_np, back_faces_o3d, faces_o3d)
        weights_o3d = np.where(backward_np[:, None], back_weights_o3d, weights_o3d)
    hit_o3d = faces_o3d >= 0
    assert 0 < hit_o3d.sum() < hit_o3d.size  # both branches present

    assert np.array_equal(faces_wp.numpy(), faces_o3d.astype(np.int32))
    assert np.array_equal(np.isinf(distances_wp.numpy()), ~hit_o3d)
    assert np.allclose(distances_wp.numpy()[hit_o3d], distance_o3d[hit_o3d], rtol=1e-5, atol=1e-5)
    assert np.allclose(weights_wp.numpy()[hit_o3d], weights_o3d[hit_o3d], rtol=1e-5, atol=1e-5)

    corners_np = mesh_tm.vertices[mesh_tm.faces[faces_wp.numpy()[hit_o3d]]]
    rebuilt_np = np.einsum("ij,ijk->ik", weights_wp.numpy()[hit_o3d].astype(np.float64), corners_np)
    assert np.allclose(locations_wp.numpy()[hit_o3d], rebuilt_np, rtol=1e-5, atol=1e-5)


def test_first_hits_misses_and_agreement(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Ordito against ordito: the forward cast is ``intersects_first``'s, and a miss is pinned.

    ``first_hits`` and ``intersects_first`` share the cast, so the faces are equal row for row; the
    open3d comparison above covers the values. A miss returns its origin as the location, an
    infinite distance, ``-1`` and zero weights, and ``max_t`` cuts hits off in both directions.
    """
    mesh_tm, mesh_wp = sphere_irregular
    origins_np, directions_np = _rays_through_np(mesh_tm, 256, seed=1)
    origins_wp = points_to_warp(origins_np, mesh_wp.device)
    directions_wp = points_to_warp(directions_np, mesh_wp.device)
    locations_wp, distances_wp, faces_wp, weights_wp = od.ray.first_hits(
        mesh_wp, origins_wp, directions_wp
    )
    assert np.array_equal(
        faces_wp.numpy(), od.ray.intersects_first(mesh_wp, origins_wp, directions_wp).numpy()
    )
    missed_np = faces_wp.numpy() < 0
    assert 0 < missed_np.sum() < missed_np.size
    assert np.array_equal(locations_wp.numpy()[missed_np], origins_np[missed_np])
    assert np.isinf(distances_wp.numpy()[missed_np]).all()
    assert not weights_wp.numpy()[missed_np].any()

    max_t = float(np.median(np.abs(distances_wp.numpy()[~missed_np])))
    _, near_wp, near_faces_wp, _ = od.ray.first_hits(
        mesh_wp, origins_wp, directions_wp, max_t=max_t, both_ways=True
    )
    kept_np = near_faces_wp.numpy() >= 0
    assert kept_np.any()
    assert (~kept_np & ~missed_np).any()
    assert np.abs(near_wp.numpy()[kept_np]).max() < max_t


def test_queries_on_no_rays_or_points(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]):
    _, mesh_wp = sphere_irregular
    origins_wp = warp_empty(0, wp.vec3, mesh_wp.device)
    directions_wp = warp_empty(0, wp.vec3, mesh_wp.device)
    assert od.ray.intersects_first(mesh_wp, origins_wp, directions_wp).numpy().shape == (0,)
    hits_wp = od.ray.first_hits(mesh_wp, origins_wp, directions_wp, both_ways=True)
    assert [array.shape for array in hits_wp] == [(0,), (0,), (0,), (0,)]
    assert od.ray.intersects_any(mesh_wp, origins_wp, directions_wp).numpy().shape == (0,)
    loc_wp, ray_wp, tri_wp = od.ray.intersects_location(mesh_wp, origins_wp, directions_wp)
    assert loc_wp.size == 0
    assert tri_wp.size == 0
    assert ray_wp.size == 0
    assert od.ray.longest_ray(mesh_wp, origins_wp, directions_wp).numpy().shape == (0,)
    assert od.ray.contains_points(mesh_wp, origins_wp).numpy().shape == (0,)


@pytest.mark.parametrize("n_origins", [0, 4])
def test_intersects_rejects_mismatched_shapes(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], n_origins: int
):
    """
    Not a library comparison: an argument-validation guard, which no reference library exposes.

    All five ray queries document a ``ValueError`` for origins and directions of unequal length,
    and all four raise it -- including on an *empty* origin buffer, which is the arm that pins
    where the check sits. It used to run after the ``n == 0`` early return, so a mismatched empty
    call returned an empty answer for a question that has none; with ``n_origins=4`` alone the
    guard passes wherever it is placed, so the ``0`` arm is the one doing the work.
    """
    _, mesh_wp = sphere_irregular
    origins_wp = warp_empty(n_origins, wp.vec3, mesh_wp.device)
    directions_wp = warp_empty(n_origins + 3, wp.vec3, mesh_wp.device)
    for query in (
        od.ray.intersects_first,
        od.ray.first_hits,
        od.ray.intersects_any,
        od.ray.intersects_location,
        od.ray.longest_ray,
    ):
        with pytest.raises(ValueError, match="same shape"):
            query(mesh_wp, origins_wp, directions_wp)


@pytest.mark.parametrize(
    ("mesh_name", "origins"),
    [
        ("sphere_irregular", "box"),
        ("saddle_graded", "box"),
        ("sphere_irregular", "surface_normals"),
    ],
)
@pytest.mark.parity("longest_ray", "trimesh")
def test_longest_ray(request: pytest.FixtureRequest, mesh_name: str, origins: str):
    """
    Class A: the distance to the farthest hit along each ray, as ``trimesh.proximity`` reports it.

    ``box`` fires random directions from a box at the mesh's lower corner (hits and misses, the
    infinite answer included); ``surface_normals`` starts each ray on the surface and fires it
    along its face normal (origins lying on the surface itself).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    if origins == "box":
        rng = np.random.default_rng(3)
        n = 128
        origins_np = (rng.random((n, 3)).astype(np.float32) * 2.0 + mesh_tm.bounds[0]).astype(
            np.float32
        )
        directions_np = rng.normal(size=(n, 3)).astype(np.float32)
    else:
        query_np = np.random.default_rng(11).random((64, 3)).astype(np.float64)
        origins_np, _distance_np, triangle_id_np = tm.proximity.closest_point(mesh_tm, query_np)
        directions_np = mesh_tm.face_normals[triangle_id_np].astype(np.float32)

    origins_wp = points_to_warp(origins_np, mesh_wp.device)
    directions_wp = points_to_warp(directions_np, mesh_wp.device)
    distances_wp_np = od.ray.longest_ray(mesh_wp, origins_wp, directions_wp).numpy()
    distances_tm_np = tm.proximity.longest_ray(mesh_tm, origins_np, directions_np)
    _assert_longest_ray_allclose(distances_wp_np, distances_tm_np)


@pytest.mark.parametrize(
    "mesh_name", ["sphere_irregular", "sphere_irregular_hollow", "torus_irregular"]
)
@pytest.mark.parity("winding_number", "pyvista")
@pytest.mark.parity("contains_points", "pyvista")
def test_contains_points_matches_pyvista(request: pytest.FixtureRequest, mesh_name: str):
    """
    Class A: ``select_interior_points`` is the same inside/outside predicate, point for point.

    VTK's answer is a per-point bool in the ``selected_points`` array of the returned cloud (the
    older ``SelectedPoints`` spelling is deprecated in pyvista 0.48), so the only transform is
    reading it out of the right array and casting to ``bool``. Measured **1.000** agreement on
    2 000 uniform queries against ``icosphere(3)``, 604 of them inside.

    The three fixtures are the ones a ray-parity rule should not fail on: a convex solid, a hollow
    shell whose interior is *outside*, and a genus-1 hole. The counts are asserted non-trivial in
    both directions, so a predicate that answered a constant would fail rather than agree -- which
    is why the queries are drawn from a box **grown 40%** about the centre rather than from
    ``mesh_tm.bounds``: on ``cave_cube`` the cavity is 0.1 of a unit box, so a bbox-uniform sample
    lands inside the solid 600 times out of 600 and the comparison would be a constant.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    rng = np.random.default_rng(11)
    centre_np = mesh_tm.bounds.mean(axis=0)
    extent_np = 1.4 * (mesh_tm.bounds[1] - mesh_tm.bounds[0])
    points_np = centre_np - 0.5 * extent_np + rng.random((600, 3)) * extent_np

    selected_pv = points_to_pyvista(points_np).select_interior_points(trimesh_to_pyvista(mesh_tm))
    contains_pv = np.asarray(selected_pv.point_data["selected_points"]).astype(bool)
    assert 0 < int(contains_pv.sum()) < len(points_np)  # both answers present

    points_wp = points_to_warp(points_np, mesh_wp.device)
    assert np.array_equal(od.ray.contains_points(mesh_wp, points_wp).numpy(), contains_pv)


@pytest.mark.parametrize(
    "mesh_name", ["sphere_irregular", "sphere_irregular_hollow", "torus_irregular"]
)
@pytest.mark.parity("contains_points", "open3d")
def test_contains_points_matches_open3d(request: pytest.FixtureRequest, mesh_name: str):
    """
    Class A: ``RaycastingScene.compute_occupancy`` is Embree's ray-parity vote, point for point.

    ``nsamples`` is open3d's count of rays a point casts (odd, the majority deciding), the role
    ordito's ``n_sample`` plays; three is passed so both sides vote. Measured on CUDA: the answers
    equal on all 600 queries of each fixture, with ``nsamples`` 1, 3 and 5 alike. The only
    transform is open3d's ``0`` / ``1`` occupancy read as ``bool``.

    Same queries and fixtures as the pyvista comparison above (a convex solid, a hollow shell
    whose cavity is *outside*, a genus-1 hole), with both answers asserted present.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    rng = np.random.default_rng(11)
    centre_np = mesh_tm.bounds.mean(axis=0)
    extent_np = 1.4 * (mesh_tm.bounds[1] - mesh_tm.bounds[0])
    points_np = centre_np - 0.5 * extent_np + rng.random((600, 3)) * extent_np

    scene_o3d = o3d.t.geometry.RaycastingScene()
    scene_o3d.add_triangles(trimesh_to_open3d_t(mesh_tm))
    occupied_o3d = (
        scene_o3d.compute_occupancy(
            o3d.core.Tensor(np.ascontiguousarray(points_np, dtype=np.float32)),  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults
            nsamples=3,
        )
        .numpy()
        .astype(bool)
    )
    assert 0 < int(occupied_o3d.sum()) < len(points_np)  # both answers present

    points_wp = points_to_warp(points_np, mesh_wp.device)
    assert np.array_equal(od.ray.contains_points(mesh_wp, points_wp).numpy(), occupied_o3d)


@pytest.mark.parametrize("n_sample", [1, 5])
@pytest.mark.parametrize("mesh_name", [*CLOSED_MESHES, "unit_box", "bohemian_dome"])
def test_contains_points_over_the_vote_tree_matches_warps_rays(
    request: pytest.FixtureRequest, mesh_name: str, n_sample: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: the vote cast over ``vote_tree`` is the one cast over Warp's tree.

    ``vote_tree`` is forced both ways, so the walk runs on the CPU device too, on points in the box,
    on the surface's vertices and edge midpoints, whose rays start on faces, and on the planes of
    the box's sides; the library comparisons above carry the oracles.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    rng = np.random.default_rng(43)
    points_np = mesh_wp.points.numpy()
    corners_np = points_np[mesh_wp.indices.numpy().reshape(-1, 3)]
    lower, extent = points_np.min(axis=0), np.ptp(points_np, axis=0)
    queries_np = np.concatenate(
        [
            lower + extent * rng.uniform(size=(4000, 3)),
            points_np[:1000],
            corners_np[:1000, :2].mean(axis=1),
            lower + extent * rng.integers(0, 5, size=(500, 3)) / 4.0,
        ]
    )
    queries_wp = points_to_warp(queries_np, mesh_wp.device)
    answers: list[np.ndarray] = []
    monkeypatch.setattr(od.ray, "inside_by_crossings", lambda *_, **_kw: None)
    for tree in (None, pack_tree(mesh_wp, padded=False)):
        monkeypatch.setattr(od.ray, "vote_tree", lambda *_, used=tree: used)
        inside = od.ray.contains_points(mesh_wp, queries_wp, n_sample=n_sample)
        answers.append(inside.numpy())
    assert np.array_equal(answers[0], answers[1])
    assert 0.02 < answers[0].mean() < 0.98


_CROSSING_MESHES = sorted(
    {*CLOSED_MESHES, *OPEN_MESHES, *BOUNDARY_MESHES, "boy_surface", "mobius", "cave_cube", "soup"}
)


@pytest.mark.parametrize("n_sample", [1, 4, 5])
@pytest.mark.parametrize("mesh_name", _CROSSING_MESHES)
def test_contains_points_by_crossings_matches_the_rays(
    request: pytest.FixtureRequest,
    device: str,
    mesh_name: str,
    n_sample: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ordito against ordito: the vote read off one exact ray and the open edges is the rays' own.

    On meshes with rims the voting rays disagree with each other, and the open edges carry the
    difference; ``soup`` shares no vertex, so its edges pair by position alone. The points stay
    clear of the surface, where the answer is undefined: in the box, near the surface, with each
    coordinate a vertex's, and right above or below every vertex, the rims' included. The library
    comparisons above carry the oracles.
    """
    mesh_wp = request.getfixturevalue("torus_irregular" if mesh_name == "soup" else mesh_name)[1]
    if mesh_name == "soup":
        corners_np = mesh_wp.points.numpy()[mesh_wp.indices.numpy()]
        soup_np = np.arange(corners_np.shape[0], dtype=np.int32).reshape(-1, 3)
        vertices_wp, faces_wp = numpy_to_warp(corners_np, soup_np, device)
        mesh_wp = wp.Mesh(points=vertices_wp, indices=faces_wp)
    rng = np.random.default_rng(47)
    points_np = mesh_wp.points.numpy()
    lower, extent = points_np.min(axis=0), np.ptp(points_np, axis=0)
    drawn = points_np[rng.integers(0, len(points_np), (4, 2000))]
    queries_np = np.concatenate(
        [
            lower + extent * rng.uniform(size=(2000, 3)),
            drawn[0] + 3e-3 * extent.max() * rng.normal(size=(2000, 3)),
            np.stack([drawn[k + 1, :, k] for k in range(3)], axis=1),
            np.column_stack([points_np[:, :2], points_np[::-1, 2]]),
            [[np.nan, 0.0, 0.0], [np.inf, 0.0, 0.0]],
        ]
    )
    queries_wp = points_to_warp(queries_np, mesh_wp.device)
    vertices, faces = mesh_wp.points, mesh_wp.indices
    _, distance, _ = od.proximity.closest_point_on_mesh(vertices, faces, queries_wp)
    clear = ~(distance.numpy() < 1e-6 * extent.max())
    monkeypatch.setattr("ordito._common._CROSSINGS_MAX_CANDIDATES_CPU", 1 << 16)
    monkeypatch.setattr("ordito._common._CROSSINGS_MIN_PAIRS_CUDA", 0)
    inside = inside_by_crossings(vertices, faces, queries_wp, n_sample, 0.1, within_box=True)
    assert inside is not None
    monkeypatch.setattr(od.ray, "inside_by_crossings", lambda *_, **_kw: None)
    rays_np = od.ray.contains_points(mesh_wp, queries_wp, n_sample=n_sample).numpy()
    assert np.array_equal(inside.numpy()[clear], rays_np[clear])
    assert 0.02 < rays_np[clear].mean() < 0.98


def test_contains_cavity(sphere_irregular_hollow: tuple[tm.Trimesh, wp.Mesh]):
    """
    Class A: a point in the hollow reads *outside*, one in the shell between reads *inside*.

    The cavity's centre (the inner shell's vertex mean) is the one case a bounding-box or convex
    test gets wrong, and the reason this fixture exists; 0.9 of the way from it to the outer shell's
    farthest vertex the ray has crossed the inner shell into the solid. trimesh agrees on both, so
    the comparison is direct rather than an asserted constant, and both answers appear.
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
    contains_wp = od.ray.contains_points(mesh_wp, points_wp).numpy()
    assert contains_wp.tolist() == [False, True]
    assert np.array_equal(contains_wp, mesh_tm.contains(points_np))


@pytest.mark.parity("segment_hits", "manifold3d")
@pytest.mark.parametrize("shape", ["box", "sphere_irregular", "torus"])
def test_segment_hits_match_manifold3d(
    request: pytest.FixtureRequest, device: str, shape: str
) -> None:
    """
    Each segment's crossings are Manifold's ``ray_cast``: faces, parameters, points, signs.

    Class A. Manifold reports the ``face_id`` its input gave the crossed triangle, here each
    triangle's own index, the face ordito reports; its ``crossing`` is ordito's ``crossings``
    and its order along the segment, ties included, is ordito's. Segments through the box's
    vertices, edges and face centres are the ties; the rest are random, crossing and missing.
    The reference is non-vacuous: some segments cross, some miss, and both signs occur.
    """
    if shape == "sphere_irregular":
        mesh_tm = float32_trimesh(request.getfixturevalue("sphere_irregular")[0])
    elif shape == "box":
        mesh_tm = tm.creation.box(bounds=[[0, 0, 0], [1, 1, 1]])
    else:
        mesh_tm = float32_trimesh(tm.creation.torus(1.0, 0.3, 24, 12))
    rng = np.random.default_rng(13)
    centre = mesh_tm.vertices.mean(axis=0)
    span = float(np.max(mesh_tm.extents))
    origins_np = (centre + rng.uniform(-span, span, (64, 3))).astype(np.float32)
    endpoints_np = (centre + rng.uniform(-span, span, (64, 3))).astype(np.float32)
    origins_np[:4] = [[0.5, 0.5, -1.0], [0.0, 0.0, -1.0], [0.5, 0.0, -1.0], [1.0, 1.0, 2.0]]
    endpoints_np[:4] = [[0.5, 0.5, 2.0], [0.0, 0.0, 2.0], [0.5, 0.0, 2.0], [1.0, 1.0, -1.0]]
    mesh_m3 = m3.Manifold(
        m3.Mesh(
            vert_properties=np.asarray(mesh_tm.vertices, dtype=np.float32),
            tri_verts=np.asarray(mesh_tm.faces, dtype=np.uint32),
            face_id=np.arange(len(mesh_tm.faces), dtype=np.uint32),
        )
    )
    hit_faces, parameters, points, _, crossings, offsets = od.ray.segment_hits(
        *numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device),
        wp.array(origins_np, dtype=wp.vec3, device=device),
        wp.array(endpoints_np, dtype=wp.vec3, device=device),
    )
    hit_faces_np, parameters_np, points_np = hit_faces.numpy(), parameters.numpy(), points.numpy()
    crossings_np, offsets_np = crossings.numpy(), offsets.numpy()
    n_crossing = 0
    for s in range(len(origins_np)):
        hits_m3 = mesh_m3.ray_cast(tuple(origins_np[s].tolist()), tuple(endpoints_np[s].tolist()))
        ours = slice(int(offsets_np[s]), int(offsets_np[s + 1]))
        assert np.array_equal(hit_faces_np[ours], [hit.face_id for hit in hits_m3])
        assert np.array_equal(parameters_np[ours], [hit.distance for hit in hits_m3])
        assert np.array_equal(crossings_np[ours], [hit.crossing for hit in hits_m3])
        positions_m3 = np.asarray([hit.position for hit in hits_m3], dtype=np.float32)
        assert np.array_equal(points_np[ours], positions_m3.reshape(-1, 3))
        n_crossing += len(hits_m3) > 0
    assert 0 < n_crossing < len(origins_np)
    assert np.unique(crossings_np).tolist() == [-1, 1]


@pytest.mark.parity(
    "segment_hits",
    "pyvista",
    benchmarked=False,
    reason="intersect_with_line answers one segment a call, so a row would time a Python loop "
    "over the 4 096 segments rather than VTK's OBB tree; manifold3d carries the timed row.",
)
@pytest.mark.parametrize(
    "mesh_name", ["sphere_irregular", "sphere_irregular_hollow", "torus_irregular"]
)
def test_segment_hits_match_pyvista(request: pytest.FixtureRequest, device: str, mesh_name: str):
    """
    Class A after one named transform: VTK's ``intersect_with_line``, segment by segment.

    VTK returns each segment's crossings (points and cell ids, on ordito's face numbering) in its
    tree's order, so they are sorted by distance from the origin, the order ``segment_hits``
    reports; then the faces are equal and the points within 1.6e-07 (measured on CUDA, 128
    random segments a fixture, on the ``float32`` mesh both sides read). Non-vacuous: some
    segments cross and some miss.
    """
    mesh_tm = float32_trimesh(request.getfixturevalue(mesh_name)[0])
    rng = np.random.default_rng(13)
    centre = mesh_tm.vertices.mean(axis=0)
    span = float(np.max(mesh_tm.extents))
    origins_np = (centre + rng.uniform(-span, span, (128, 3))).astype(np.float32)
    endpoints_np = (centre + rng.uniform(-span, span, (128, 3))).astype(np.float32)
    hit_faces, _parameters, points, _normals, _crossings, offsets = od.ray.segment_hits(
        *numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device),
        wp.array(origins_np, dtype=wp.vec3, device=device),
        wp.array(endpoints_np, dtype=wp.vec3, device=device),
    )
    hit_faces_np, points_np, offsets_np = hit_faces.numpy(), points.numpy(), offsets.numpy()

    mesh_pv = trimesh_to_pyvista(mesh_tm)
    counts_pv = []
    for s, (origin_np, endpoint_np) in enumerate(
        zip(origins_np.astype(np.float64), endpoints_np.astype(np.float64), strict=True)
    ):
        crossings_pv, cells_pv = mesh_pv.intersect_with_line(origin_np, endpoint_np)
        crossings_pv = np.asarray(crossings_pv).reshape(-1, 3)
        order = np.argsort(np.linalg.norm(crossings_pv - origin_np, axis=1), kind="stable")
        ours = slice(int(offsets_np[s]), int(offsets_np[s + 1]))
        assert np.array_equal(hit_faces_np[ours], np.asarray(cells_pv)[order])
        assert np.allclose(points_np[ours], crossings_pv[order], rtol=1e-5, atol=1e-5)
        counts_pv.append(order.size)
    assert 0 < np.count_nonzero(counts_pv) < len(counts_pv)


def test_segment_hits_rejects_unpaired_segments(device: str) -> None:
    """Origins and endpoints of different lengths raise. Not a library comparison: the guard."""
    box_tm = tm.creation.box()
    vertices, faces = numpy_to_warp(box_tm.vertices, box_tm.faces, device)
    origins = points_to_warp(np.zeros((2, 3)), device)
    endpoints = points_to_warp(np.ones((3, 3)), device)
    with pytest.raises(ValueError, match="must match in length"):
        od.ray.segment_hits(vertices, faces, origins, endpoints)


def test_segment_hits_name_the_callers_faces(device: str) -> None:
    """
    Crossings name the caller's faces even where building the solid dropped one before them.

    Not a library comparison: Manifold reports the ``face_id`` the caller gave each triangle,
    and builds no solid from a face naming one vertex twice. Such a face, listed first, is
    dropped as the solid is built,
    so every other face's index shifts by one inside it; the crossings must still name the box's
    faces as the caller numbered them, the same faces as on the box alone, one later.
    """
    box_tm = tm.creation.box()
    faces_np = np.asarray(box_tm.faces)
    padded_np = np.vstack([[[0, 0, 1]], faces_np])
    origins = points_to_warp(np.array([[-1.0, 0.1, 0.2], [0.1, -1.0, -0.3]]), device)
    endpoints = points_to_warp(np.array([[1.0, 0.1, 0.2], [0.1, 1.0, -0.3]]), device)
    hit_faces_wp = od.ray.segment_hits(
        *numpy_to_warp(box_tm.vertices, faces_np, device), origins, endpoints
    )[0]
    padded_faces_wp = od.ray.segment_hits(
        *numpy_to_warp(box_tm.vertices, padded_np, device), origins, endpoints
    )[0]
    assert hit_faces_wp.size == 4
    assert np.array_equal(padded_faces_wp.numpy(), hit_faces_wp.numpy() + 1)
