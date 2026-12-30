"""
Benchmarks for ``ordito.ray``: the ray-cast entry points over the mesh BVH.

Axis: **depth**, the registry's name for the number of times a ray pierces the surface
(``sphere_med`` at 2 against ``shells_8``'s 8 concentric shells at 16). It is the axis that
separates the groups from each other rather than merely scaling them:

- ``intersects_any`` may stop at the *first* hit, so it should be flat across the axis;
- ``intersects_first`` must find the *nearest* hit, so it cannot stop early and pays the descent;
- ``intersects_location`` does the same traversal and additionally compacts the hits, so it should
  track ``intersects_first`` plus a scan.
- ``first_hits`` does the same traversal and writes every ray's hit densely, so it should track
  ``intersects_first`` plus three stores.

A group whose cost follows the crossing count when it should not is the finding here; so is one
that does not when it should.

This file exists because meshlib is the first reference in the suite with a batched ray query --
until it landed, every ray function was timed only indirectly through ``test_proximity.py``'s BVH
groups, which is what ``tests/api_conventions.py`` recorded as the reason ``ordito/ray.py`` had no
benchmark file.

References
----------
**meshlib**'s ``multiRayMeshIntersect`` answers all three questions from one traversal of the mesh's
AABB tree, so the same call backs all three groups here and the only difference between the rows is
*which outputs are requested*. That is a real property of the reference rather than a shortcut, and
it is also the hazard: ``MultiRayMeshIntersectResult`` starts with every field ``None`` and the call
fills only the fields already holding a container, so a row that forgets to attach one is timing a
query that computes nothing and asserting on ``None``. Each row attaches exactly the outputs its
ordito counterpart returns, which is what makes the three rows comparable to each other.

Its tree is built lazily and cached on the ``Mesh``, so the mesh is constructed and pre-warmed with
one throwaway query outside the timed callable -- the ``BenchCase.new_mesh_ml`` rule for a query
row, and the same thing ordito's rows do by holding a ``wp.Mesh``. The ray cloud is likewise an
*input*: filling a ``std_vector_Vector3_float`` is a Python loop over 10 000 ``Vector3f``
constructions, comparable to the query itself, so it is cached per mesh.

**open3d**'s ``RaycastingScene`` is Embree, which makes these the closest thing in the suite to a
fair fight on ray casting -- and it has **one method per group**, not one method for all three.
Reading only ``cast_rays`` makes it look like one dense record serving all of them; it is five
methods:

- ``test_occlusions`` is a genuine **any-hit** traversal and answers nothing else, which is what
  ``intersects_any`` is for and what MeshLib's row is only an upper bound on
  (``closestIntersect`` stays on there);
- ``cast_rays`` returns ``t_hit`` and ``primitive_ids`` densely -- ``intersects_first``'s answer,
  with ``INVALID_ID`` where ordito writes ``-1``;
- ``cast_rays`` again for ``intersects_location``, where the hit points are ``origin + t_hit *
  dir`` and ordito compacts, so open3d's row is the lower bound of the same work exactly as
  MeshLib's is.
- ``cast_rays`` once more for ``first_hits``, whose dense record (with ``primitive_uvs``) is the
  same answer.

``count_intersections`` is a **fourth** question -- the crossing count, which is the axis this file
is built on -- and there is no row for it because ordito exposes no crossing-count entry point.
``list_intersections`` is a fifth (every hit along every ray).

The scene is built and pre-warmed outside the timed callable, like the MeshLib tree and ordito's
``wp.Mesh``, and the rays are uploaded as one ``float32`` ``(n, 6)`` tensor once per mesh -- also an
input. Note ``add_triangles`` accepts ``uint32`` faces where the vtkutils-backed filters elsewhere
in open3d demand ``Int32``/``Int64``; two conventions inside one API.

**trimesh** has all three functions (``ray.intersects_first`` / ``intersects_any`` /
``intersects_location``), and with ``embreex`` installed ``Trimesh.ray`` is its embree intersector
(``ray_pyembree.RayMeshIntersector``), not the pure-Python engine, so it takes a row in each group
and in ``longest_ray``. The ``tm.Trimesh`` and its lazily built embree scene are made once per
mesh and pre-warmed outside the timed callable, as the other references' structures are;
``intersects_location`` passes ``multiple_hits=False``, ordito's one-hit-a-ray rule.
``tests/test_ray.py`` compares all three, face for face.

**open3d**'s ``compute_occupancy`` is the ``contains_points`` row: Embree casting ``nsamples`` rays
a point and taking the parity majority, which is ordito's vote, at ordito's default of five rays.

**manifold3d** ``Manifold.ray_cast`` is ``segment_hits``' reference (``segment_hits``): Manifold
itself, timed one segment a call as its API takes them, on a ``Manifold`` built outside the timed
call. Its answers equal ordito's (``tests/test_ray.py``, Class A).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import pytest
import pyvista as pv
import trimesh as tm
import warp as wp
from meshlib import mrmeshpy as mm

import ordito as od
from conftest import BenchCase, std_points_ml

if TYPE_CHECKING:
    import open3d as o3d

# Ray count. Fixed rather than swept: the crossing axis is the interesting one and a query-count
# sweep here would measure the same launch scaling ``test_proximity.py`` already sweeps.
_N_RAYS = 10_000
_RAY_SEED = 17

_ray_cache: dict[tuple[str, str], tuple[wp.array[wp.vec3], wp.array[wp.vec3]]] = {}
_ray_np_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_ray_ml_cache: dict[str, tuple[mm.std_vector_Vector3_float, mm.std_vector_Vector3_float]] = {}
_mesh_cache: dict[tuple[str, str], wp.Mesh] = {}
_mesh_ml_cache: dict[str, mm.Mesh] = {}


def _rays_np(bench_case: BenchCase) -> tuple[np.ndarray, np.ndarray]:
    """
    Rays fired at the mesh from a sphere around it, aimed near its centre.

    Aimed rather than random so most rays *hit*: a cloud of random directions from outside mostly
    misses, and a group whose rays miss is timing the root-node rejection, not the traversal. The
    jitter on the aim point keeps the hit fraction below one, so both branches are exercised.
    """
    if bench_case.mesh_name not in _ray_np_cache:
        rng = np.random.default_rng(_RAY_SEED)
        vertices_np = bench_case.vertices_np
        centre_np = 0.5 * (vertices_np.min(axis=0) + vertices_np.max(axis=0))
        radius = float(np.linalg.norm(vertices_np.max(axis=0) - vertices_np.min(axis=0)))
        directions_np = rng.normal(size=(_N_RAYS, 3))
        directions_np /= np.linalg.norm(directions_np, axis=1, keepdims=True)
        origins_np = centre_np + radius * directions_np
        targets_np = centre_np + rng.normal(scale=0.25 * radius, size=(_N_RAYS, 3))
        aims_np = targets_np - origins_np
        aims_np /= np.linalg.norm(aims_np, axis=1, keepdims=True)
        _ray_np_cache[bench_case.mesh_name] = (origins_np, aims_np)
    return _ray_np_cache[bench_case.mesh_name]


def _rays_wp(bench_case: BenchCase) -> tuple[wp.array[wp.vec3], wp.array[wp.vec3]]:
    """Upload the ray cloud once per ``(mesh, device)``: it is the benchmark's input."""
    key = (bench_case.mesh_name, str(bench_case.device))
    if key not in _ray_cache:
        origins_np, directions_np = _rays_np(bench_case)
        _ray_cache[key] = (
            wp.array(
                np.ascontiguousarray(origins_np, dtype=np.float32),
                dtype=wp.vec3,
                device=bench_case.device,
            ),
            wp.array(
                np.ascontiguousarray(directions_np, dtype=np.float32),
                dtype=wp.vec3,
                device=bench_case.device,
            ),
        )
    return _ray_cache[key]


def _rays_ml(
    bench_case: BenchCase,
) -> tuple[mm.std_vector_Vector3_float, mm.std_vector_Vector3_float]:
    """Build the rays as MeshLib vectors once: they are the query's input."""
    if bench_case.mesh_name not in _ray_ml_cache:
        origins_np, directions_np = _rays_np(bench_case)
        rays_ml = (std_points_ml(origins_np), std_points_ml(directions_np))
        _ray_ml_cache[bench_case.mesh_name] = rays_ml
    return _ray_ml_cache[bench_case.mesh_name]


def _mesh_wp(bench_case: BenchCase) -> wp.Mesh:
    """Build one ``wp.Mesh`` per ``(mesh, device)``: every ``ray`` entry point takes one."""
    key = (bench_case.mesh_name, str(bench_case.device))
    if key not in _mesh_cache:
        _mesh_cache[key] = wp.Mesh(points=bench_case.vertices_wp, indices=bench_case.faces_wp)
    return _mesh_cache[key]


_scene_o3d_cache: dict[str, o3d.t.geometry.RaycastingScene] = {}
_ray_o3d_cache: dict[str, o3d.core.Tensor] = {}


def _rays_o3d(bench_case: BenchCase) -> o3d.core.Tensor:
    """Pack the same ray cloud into one ``(n_rays, 6)`` float32 tensor: open3d's layout."""
    import open3d as o3d

    if bench_case.mesh_name not in _ray_o3d_cache:
        origins_np, directions_np = _rays_np(bench_case)
        # The stub omits Tensor's device default.
        _ray_o3d_cache[bench_case.mesh_name] = o3d.core.Tensor(  # pyright: ignore[reportCallIssue]
            np.ascontiguousarray(np.hstack([origins_np, directions_np]), dtype=np.float32),
            dtype=o3d.core.Dtype.Float32,
        )
    return _ray_o3d_cache[bench_case.mesh_name]


def _scene_o3d(bench_case: BenchCase) -> o3d.t.geometry.RaycastingScene:
    """
    Build the Embree scene once per mesh and pre-warm it, so a row prices the traversal.

    Cached for the same reason the MeshLib ``Mesh`` is: the acceleration structure is the input, and
    every row in this file holds one already built. ``add_triangles`` takes ``uint32`` faces here
    although open3d's vtkutils-backed filters reject that dtype -- two conventions in one API.
    """
    import open3d as o3d

    if bench_case.mesh_name not in _scene_o3d_cache:
        scene_o3d = o3d.t.geometry.RaycastingScene()
        scene_o3d.add_triangles(
            # The stub omits Tensor's device default.
            o3d.core.Tensor(  # pyright: ignore[reportCallIssue]
                np.ascontiguousarray(bench_case.vertices_np, dtype=np.float32),
                dtype=o3d.core.Dtype.Float32,
            ),
            o3d.core.Tensor(  # pyright: ignore[reportCallIssue]
                np.ascontiguousarray(bench_case.faces_np, dtype=np.uint32),
                dtype=o3d.core.Dtype.UInt32,
            ),
        )
        scene_o3d.test_occlusions(_rays_o3d(bench_case))  # pre-warm
        _scene_o3d_cache[bench_case.mesh_name] = scene_o3d
    return _scene_o3d_cache[bench_case.mesh_name]


_mesh_tm_cache: dict[str, tm.Trimesh] = {}


def _mesh_tm(bench_case: BenchCase) -> tm.Trimesh:
    """
    Build the ``tm.Trimesh`` once per mesh, its embree scene pre-warmed by one throwaway query.

    ``Trimesh.ray`` builds the embree scene lazily and caches it on the mesh, so the scene is the
    rows' input, as the ``wp.Mesh``, MeshLib's AABB tree and open3d's scene are.
    """
    if bench_case.mesh_name not in _mesh_tm_cache:
        mesh_tm = tm.Trimesh(bench_case.vertices_np, bench_case.faces_np, process=False)
        origins_np, directions_np = _rays_np(bench_case)
        mesh_tm.ray.intersects_any(origins_np[:1], directions_np[:1])  # pre-warm
        _mesh_tm_cache[bench_case.mesh_name] = mesh_tm
    return _mesh_tm_cache[bench_case.mesh_name]


def _mesh_part_ml(bench_case: BenchCase) -> mm.MeshPart:
    """
    Build a ``MeshPart``, keeping its mesh alive in a module-level cache.

    The mesh has to outlive the part -- ``MeshPart`` does not own it, and MeshLib's projector family
    has the same rule (see ``test_proximity.py``'s ``closest_point_on_mesh`` row, where handing a
    temporary mesh to ``PointsToMeshProjector`` reads freed memory and segfaults). The cache is the
    reference that keeps it alive; a ``MeshPart`` cannot hold one itself, since the pybind11 object
    has no ``__dict__`` to stash it in. The cache is also what keeps the lazily built AABB tree warm
    across the rows in this file.
    """
    if bench_case.mesh_name not in _mesh_ml_cache:
        _mesh_ml_cache[bench_case.mesh_name] = bench_case.new_mesh_ml()
    return mm.MeshPart(_mesh_ml_cache[bench_case.mesh_name])


def _multi_ray_query_ml(
    bench_case: BenchCase, *, faces: bool = False, points: bool = False, hits: bool = False
) -> Callable[[], mm.MultiRayMeshIntersectResult]:
    """
    Build the timed callable for MeshLib's batched ray query, with the requested outputs attached.

    Every field of ``MultiRayMeshIntersectResult`` defaults to ``None`` and the call fills only the
    ones already holding a container, so which outputs a row asks for is what its timing means --
    and a row that attaches none is timing a query that computes nothing. The mesh, its AABB tree
    and the ray vectors are all resolved here, outside the returned callable, so the callable is the
    traversal alone.
    """
    part_ml = _mesh_part_ml(bench_case)
    origins_ml, directions_ml = _rays_ml(bench_case)

    def query_ml() -> mm.MultiRayMeshIntersectResult:
        result_ml = mm.MultiRayMeshIntersectResult()
        if faces:
            result_ml.isectFaces = mm.std_vector_Id_FaceTag()
        if points:
            result_ml.isectPts = mm.std_vector_Vector3_float()
        if hits:
            result_ml.intersectingRays = mm.BitSet()
        mm.multiRayMeshIntersect(part_ml, origins_ml, directions_ml, result_ml)
        return result_ml

    query_ml()  # pre-warm: the mesh's AABB tree is built lazily on first use
    return query_ml


@pytest.mark.benchmark(group="intersects_first")
@pytest.mark.benchaxis("depth")
@pytest.mark.benchlibs("ordito", "meshlib", "open3d", "trimesh")
def test_intersects_first(bench_case: BenchCase) -> None:
    """
    Nearest-hit face per ray: the traversal that cannot stop early.

    meshlib's row requests ``isectFaces`` alone, which is the same dense ``(n_rays,)`` answer
    ordito returns -- with an invalid ``FaceId`` where ordito writes ``-1``
    (``tests/test_ray.py``). ``closestIntersect`` defaults to ``True``, which is ordito's rule, so
    it is left alone here and the ``intersects_any`` row below is what shows the other setting.

    open3d's ``cast_rays`` is Embree's nearest-hit query and returns ``primitive_ids`` densely,
    matching ordito's shape with ``INVALID_ID`` for a miss.

    trimesh's ``ray.intersects_first`` is Embree's nearest hit too, with ``-1`` for a miss.
    """
    if bench_case.kind == "trimesh":
        mesh_tm, (origins_np, directions_np) = _mesh_tm(bench_case), _rays_np(bench_case)
        faces_tm = bench_case.run(lambda: mesh_tm.ray.intersects_first(origins_np, directions_np))
        assert faces_tm.shape == (_N_RAYS,)
        return
    if bench_case.kind == "open3d":
        scene_o3d, rays_o3d = _scene_o3d(bench_case), _rays_o3d(bench_case)
        hits_o3d = bench_case.run(lambda: scene_o3d.cast_rays(rays_o3d))
        assert hits_o3d["primitive_ids"].shape[0] == _N_RAYS
        return
    if bench_case.kind == "meshlib":
        first_ml = _multi_ray_query_ml(bench_case, faces=True)
        assert len(bench_case.run(first_ml).isectFaces) == _N_RAYS
        return
    mesh, (origins, directions) = _mesh_wp(bench_case), _rays_wp(bench_case)
    faces_hit = bench_case.run(lambda: od.ray.intersects_first(mesh, origins, directions))
    assert faces_hit.shape == (_N_RAYS,)


@pytest.mark.benchmark(group="first_hits")
@pytest.mark.benchaxis("depth")
@pytest.mark.benchlibs("ordito", "open3d")
@pytest.mark.parametrize("both_ways", [False, True])
def test_first_hits(bench_case: BenchCase, both_ways: bool) -> None:
    """
    Every ray's first hit densely: location, distance, face and barycentric coordinates.

    Read against ``intersects_first``, which is the same traversal: the gap is three more
    ``(n_rays,)`` outputs. ``both_ways=True`` casts each ray a second time backwards, so it should
    cost about twice the forward row.

    open3d's ``cast_rays`` is the matching dense record (``t_hit``, ``primitive_ids`` and
    ``primitive_uvs``, the hit position left as ``origin + t_hit * dir``), so it pairs with the
    forward row only; the two-way answer would be a second cast plus host selection.
    """
    if bench_case.kind == "open3d":
        if both_ways:
            pytest.skip("cast_rays casts one way: the forward row is its counterpart")
        scene_o3d, rays_o3d = _scene_o3d(bench_case), _rays_o3d(bench_case)
        hits_o3d = bench_case.run(lambda: scene_o3d.cast_rays(rays_o3d))
        assert hits_o3d["primitive_uvs"].shape[0] == _N_RAYS
        return
    mesh, (origins, directions) = _mesh_wp(bench_case), _rays_wp(bench_case)
    locations, distances, faces_hit, weights = bench_case.run(
        lambda: od.ray.first_hits(mesh, origins, directions, both_ways=both_ways)
    )
    assert locations.shape == distances.shape == faces_hit.shape == weights.shape == (_N_RAYS,)


@pytest.mark.benchmark(group="intersects_any")
@pytest.mark.benchaxis("depth")
@pytest.mark.benchlibs("ordito", "meshlib", "open3d", "trimesh")
def test_intersects_any(bench_case: BenchCase) -> None:
    """
    Any-hit per ray: the one group here that is allowed to stop at the first triangle it finds.

    Read against ``intersects_first`` on the same rays and the same mesh -- the gap between the two
    groups is what "nearest" costs over "any", and it is the reason both exist. ordito uses
    ``wp.mesh_query_ray_anyhit``; meshlib's row asks only for ``intersectingRays``, the bitset of
    rays that hit anything. Note that requesting fewer outputs does *not* make MeshLib's traversal
    any-hit -- ``closestIntersect`` governs that, and this row leaves it at its default, so the row
    is an upper bound on the question rather than the matching algorithm.

    **open3d's ``test_occlusions`` is the one reference here that is genuinely any-hit**, so this is
    the group where the three rows answer three different amounts of work: ordito and open3d may
    stop at the first triangle, MeshLib may not. trimesh's ``ray.intersects_any`` is Embree's
    occlusion query, any-hit as well.
    """
    if bench_case.kind == "trimesh":
        mesh_tm, (origins_np, directions_np) = _mesh_tm(bench_case), _rays_np(bench_case)
        hit_tm = bench_case.run(lambda: mesh_tm.ray.intersects_any(origins_np, directions_np))
        assert hit_tm.shape == (_N_RAYS,)
        return
    if bench_case.kind == "open3d":
        scene_o3d, rays_o3d = _scene_o3d(bench_case), _rays_o3d(bench_case)
        hit_o3d = bench_case.run(lambda: scene_o3d.test_occlusions(rays_o3d))
        assert hit_o3d.shape[0] == _N_RAYS
        return
    if bench_case.kind == "meshlib":
        any_ml = _multi_ray_query_ml(bench_case, hits=True)
        assert 0 < bench_case.run(any_ml).intersectingRays.count() <= _N_RAYS
        return
    mesh, (origins, directions) = _mesh_wp(bench_case), _rays_wp(bench_case)
    hit = bench_case.run(lambda: od.ray.intersects_any(mesh, origins, directions))
    assert hit.shape == (_N_RAYS,)


@pytest.mark.benchmark(group="intersects_location")
@pytest.mark.benchaxis("depth")
@pytest.mark.benchlibs("ordito", "meshlib", "open3d", "trimesh")
def test_intersects_location(bench_case: BenchCase) -> None:
    """
    The hit positions, compacted: ``intersects_first``'s traversal plus a scan and a gather.

    ordito returns only the rays that hit, as three sparse arrays, so its row carries a prefix sum
    and a compaction the other two groups do not -- which is the cost this group isolates. meshlib
    returns its hits *densely* and asks for ``isectPts`` plus the hit bitset, leaving the selection
    to the caller, so its row is the lower bound of the same work. open3d is denser still: its
    ``cast_rays`` returns ``t_hit`` and the hit *position* is ``origin + t_hit * direction``, a host
    multiply-add the row leaves out, so it is the same lower bound one step further down.
    trimesh compacts as ordito does (``multiple_hits=False``: one row per hitting ray), so its row
    is the like-for-like one.
    """
    if bench_case.kind == "trimesh":
        mesh_tm, (origins_np, directions_np) = _mesh_tm(bench_case), _rays_np(bench_case)
        locations_tm, rays_tm, _faces_tm = bench_case.run(
            lambda: mesh_tm.ray.intersects_location(origins_np, directions_np, multiple_hits=False)
        )
        assert locations_tm.shape[0] == rays_tm.shape[0] <= _N_RAYS
        return
    if bench_case.kind == "open3d":
        scene_o3d, rays_o3d = _scene_o3d(bench_case), _rays_o3d(bench_case)
        hits_o3d = bench_case.run(lambda: scene_o3d.cast_rays(rays_o3d))
        assert hits_o3d["t_hit"].shape[0] == _N_RAYS
        return
    if bench_case.kind == "meshlib":
        location_ml = _multi_ray_query_ml(bench_case, points=True, hits=True)
        result_ml = bench_case.run(location_ml)
        assert len(result_ml.isectPts) == _N_RAYS
        assert 0 < result_ml.intersectingRays.count() <= _N_RAYS
        return
    mesh, (origins, directions) = _mesh_wp(bench_case), _rays_wp(bench_case)
    locations, rays, faces_hit = bench_case.run(
        lambda: od.ray.intersects_location(mesh, origins, directions)
    )
    assert locations.shape == rays.shape == faces_hit.shape
    assert rays.size <= _N_RAYS


@pytest.mark.benchmark(group="longest_ray")
@pytest.mark.benchaxis("depth")
@pytest.mark.benchlibs("ordito", "trimesh")
def test_longest_ray(bench_case: BenchCase) -> None:
    """
    Distance to the *last* surface crossing per ray: the traversal that must visit every hit.

    On the depth axis for the reason ``intersects_location`` is: ``intersects_first`` stops at the
    nearest hit, this one cannot stop before the farthest, so the crossing count is its driver.

    trimesh's ``proximity.longest_ray`` is the oracle ``tests/test_ray.py`` compares against, and it
    runs on the embree intersector (``embreex`` is installed), so its row is the multiple-hit
    ``intersects_location`` plus a host per-ray maximum. Three rounds: the multiple-hit loop casts
    one batch per crossing layer.
    """
    if bench_case.kind == "trimesh":
        origins_np, directions_np = _rays_np(bench_case)
        mesh_tm = tm.Trimesh(bench_case.vertices_np, bench_case.faces_np, process=False)
        _ = mesh_tm.ray  # the embree scene is built lazily: an input, as ordito's ``wp.Mesh`` is
        distances_tm = bench_case.run(
            lambda: tm.proximity.longest_ray(mesh_tm, origins_np, directions_np), rounds=3
        )
        assert distances_tm.shape == (_N_RAYS,)
        return
    mesh, (origins, directions) = _mesh_wp(bench_case), _rays_wp(bench_case)
    distances = bench_case.run(lambda: od.ray.longest_ray(mesh, origins, directions))
    assert distances.shape == (_N_RAYS,)


def _inside_points_np(bench_case: BenchCase) -> np.ndarray:
    """
    ``_N_RAYS`` query points drawn uniformly from the mesh's box, grown 40% about its centre.

    Grown so the queries split between inside and outside on every mesh of the axis (the shells of
    ``shells_8`` fill their box), the construction ``tests/test_ray.py`` uses for the same reason.
    """
    vertices_np = bench_case.vertices_np
    low_np, high_np = vertices_np.min(axis=0), vertices_np.max(axis=0)
    extent_np = 1.4 * (high_np - low_np)
    rng = np.random.default_rng(_RAY_SEED)
    return 0.5 * (low_np + high_np) - 0.5 * extent_np + rng.random((_N_RAYS, 3)) * extent_np


@pytest.mark.benchmark(group="contains_points")
@pytest.mark.benchaxis("depth")
@pytest.mark.benchlibs("ordito", "pyvista", "open3d")
def test_contains_points(bench_case: BenchCase) -> None:
    """
    Inside/outside by ray parity over a few jittered directions: the crossing count is the work.

    Each point of the references casts its rays and counts every crossing along them, so like
    ``longest_ray`` it cannot stop at the first hit and belongs on the depth axis. Ordito counts one
    ray a point in a pass over the faces from a size on (``_common.inside_by_crossings``), and casts
    the rays below it.

    pyvista's ``select_interior_points`` is the same predicate (``tests/test_ray.py`` compares it
    point for point) and casts its rays serially through a VTK cell locator, three rounds.
    ``check_surface=False`` for the reason the ``winding_number`` group gives: the check rejects
    meshes VTK considers open, and both axis meshes are closed, so it only adds a validation pass
    ordito's row does not run.

    open3d's ``RaycastingScene.compute_occupancy`` is Embree's parity vote over ``nsamples`` rays,
    passed ordito's default of five (``tests/test_ray.py`` compares it point for point); its scene
    is the pre-warmed one the other open3d rows here share, and the query tensor is an input.
    """
    points_np = _inside_points_np(bench_case)
    if bench_case.kind == "open3d":
        import open3d as o3d

        scene_o3d = _scene_o3d(bench_case)
        # The stub omits Tensor's device default.
        points_o3d = o3d.core.Tensor(  # pyright: ignore[reportCallIssue]
            np.ascontiguousarray(points_np, dtype=np.float32), dtype=o3d.core.Dtype.Float32
        )
        occupied_o3d = bench_case.run(lambda: scene_o3d.compute_occupancy(points_o3d, nsamples=5))
        assert occupied_o3d.shape[0] == _N_RAYS
        return
    if bench_case.kind == "pyvista":
        mesh_pv = bench_case.mesh_pv
        cloud_pv = pv.PolyData(np.ascontiguousarray(points_np, dtype=np.float64))
        selected_pv = bench_case.run(
            lambda: cloud_pv.select_interior_points(mesh_pv, check_surface=False), rounds=3
        )
        assert np.asarray(selected_pv.point_data["selected_points"]).shape == (_N_RAYS,)
        return
    mesh = _mesh_wp(bench_case)
    points = wp.array(
        np.ascontiguousarray(points_np, dtype=np.float32), dtype=wp.vec3, device=bench_case.device
    )
    inside = bench_case.run(lambda: od.ray.contains_points(mesh, points))
    assert inside.shape == (_N_RAYS,)


# Segments across the sphere's box, random, half of them crossing.
_N_SEGMENTS = 4096


def _segments(bench_case: BenchCase) -> tuple[np.ndarray, np.ndarray]:
    """Return random segments across the mesh's box as ``float32`` ends."""
    vertices = np.asarray(bench_case.vertices_np, dtype=np.float64)
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    rng = np.random.default_rng(3)
    origins = rng.uniform(lower, upper, (_N_SEGMENTS, 3)).astype(np.float32)
    endpoints = rng.uniform(lower, upper, (_N_SEGMENTS, 3)).astype(np.float32)
    return origins, endpoints


@pytest.mark.benchmark(group="segment_hits")
@pytest.mark.benchlibs("ordito", "manifold3d")
@pytest.mark.benchaxis("scale")
def test_segment_hits(bench_case: BenchCase) -> None:
    """
    ``od.ray.segment_hits`` of 4 096 random segments: one launch walks them all.

    The manifold3d row casts them one ``ray_cast`` at a time, as its API takes them.
    """
    origins, endpoints = _segments(bench_case)
    if bench_case.kind == "manifold3d":
        a_m3 = bench_case.manifold_m3
        pairs = [
            (tuple(o.tolist()), tuple(e.tolist())) for o, e in zip(origins, endpoints, strict=True)
        ]
        hits_m3 = bench_case.run(lambda: [a_m3.ray_cast(o, e) for o, e in pairs])
        assert len(hits_m3) == _N_SEGMENTS
        return
    device = bench_case.device
    origins_wp = wp.array(origins, dtype=wp.vec3, device=device)
    endpoints_wp = wp.array(endpoints, dtype=wp.vec3, device=device)
    vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
    *_, offsets = bench_case.run(
        lambda: od.ray.segment_hits(vertices, faces, origins_wp, endpoints_wp)
    )
    assert offsets.size == _N_SEGMENTS + 1
