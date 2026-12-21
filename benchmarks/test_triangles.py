"""
Benchmarks for ``ordito.triangles``: per-face arithmetic, one triangle at a time.

Nothing here reads connectivity, so the scan sweep (pure ``N``) is the right axis throughout and
every reference is doing the same cross products. The whole-mesh reductions these feed -- the
centroid, the volume and the moments -- are timed in
[`test_measures.py`](test_measures.py), beside the module that owns them.

``face_normals_and_areas`` returns both quantities from one cross product, which is what its
consumers in the library want (the heat method, the gradient operators, area-weighted normals). The
references split them up: ``igl.doublearea`` and ``potpourri3d.face_areas`` return areas only, and
``trimesh.triangles.normals`` returns unit normals plus a validity mask. The reference rows
therefore do strictly less work than ordito's — read this group as a floor for them rather than as
a fair race.

**pymeshlab** splits them the other way: ``compute_normal_per_face`` is normals only, so it belongs
with the other partial references above. It is geometry-preserving, so it shares the MeshSet.

**pyvista** (VTK 9.6) is the one reference that answers both halves, but in *two* filters --
``compute_normals`` for the unit cell normal and ``compute_cell_sizes`` for the area -- so its row
times both calls rather than half the work. It is the only reference here whose normals come back
``float32``; the areas are ``float64``.

``face_quality`` runs on the **quality** axis rather than the scan sweep: it is the quantity that
axis is *defined* by (``saddle`` and ``saddle_graded`` share connectivity and differ only in
triangle shape), so measuring it there says whether reading the measure costs anything once the
triangles get bad. It should not — every metric is branch-free arithmetic on three edge vectors —
and that flatness is the point of the row. ``compute_scalar_by_aspect_ratio_per_face`` is the exact
filter the four VCG metrics were ported from and is geometry-preserving, so it shares the MeshSet;
``igl`` needs two calls (``circumradius`` and ``inradius``) to build the same ratio.
"""

from __future__ import annotations

import igl
import numpy as np
import potpourri3d as pp3d
import pytest
import pytorch3d.ops as p3d_ops
import trimesh as tm
import warp as wp
from meshlib import mrmeshpy as mm

import ordito as od
from conftest import BenchCase

_NON_EDGE_MANIFOLD = frozenset({"bunny_decimated", "lucy"})

_barycentre_cache: dict[tuple[str, str], wp.array[wp.vec3]] = {}


def _barycentres_wp(bench_case: BenchCase) -> wp.array[wp.vec3]:
    """One query point per triangle -- its own barycentre -- as an *input*, not part of the work."""
    key = (bench_case.mesh_name, str(bench_case.device))
    if key not in _barycentre_cache:
        centres_np = bench_case.vertices_np[bench_case.faces_np].mean(axis=1)
        _barycentre_cache[key] = wp.array(
            np.ascontiguousarray(centres_np, dtype=np.float32),
            dtype=wp.vec3,
            device=bench_case.device,
        )
    return _barycentre_cache[key]


@pytest.mark.benchmark(group="face_normals_and_areas")
@pytest.mark.benchlibs(
    "ordito",
    "trimesh",
    "igl",
    "open3d",
    "potpourri3d",
    "pymeshlab",
    "pyvista",
    "meshlib",
    "pytorch3d",
)
def test_face_normals_and_areas(bench_case: BenchCase) -> None:
    """
    One cross product per face: the operator prologue every solver in the library pays.

    The meshlib row is ``computePerFaceNormals`` alone -- normals, not areas -- for the same reason
    pymeshlab's is: its area entry point ``dblArea`` is **per face**, so batching it would mean a
    Python loop over the face buffer, and that row would time the loop rather than MeshLib.
    Both halves are still compared for correctness, in
    tests/test_triangles.py::test_per_face_quantities_match_meshlib. Pure, so the mesh is built once
    outside the timed callable.

    **pytorch3d** is the one reference here that answers both halves in one call, like ordito --
    ``mesh_face_areas_normals`` is the same cross product, its norm halved and normalized, and
    ``tests/test_triangles.py::test_face_normals_and_areas_matches_pytorch3d`` pins the two to
    **byte equality** on a shared device. So this is the fair race the partial rows above are not,
    and the only one in this group that also runs on the GPU. ``verts_packed()`` and
    ``faces_packed()`` are read outside the timed callable: they are cached derivations of the
    ``Meshes`` container, not part of the arithmetic.
    """
    n_faces = bench_case.n_faces
    if bench_case.kind == "pytorch3d":
        vertices_p3d = bench_case.mesh_p3d.verts_packed()
        faces_p3d = bench_case.mesh_p3d.faces_packed()
        areas_p3d, _ = bench_case.run(
            lambda: p3d_ops.mesh_face_areas_normals(vertices_p3d, faces_p3d)
        )
        assert areas_p3d.shape == (n_faces,)
        return
    if bench_case.kind == "meshlib":
        mesh_ml = bench_case.new_mesh_ml()
        normals_ml = bench_case.run(lambda: mm.computePerFaceNormals(mesh_ml))
        assert normals_ml.size() == n_faces
        return
    if bench_case.kind == "pyvista":  # both halves, in two filters -- see the module docstring
        mesh_pv = bench_case.mesh_pv
        areas_pv = bench_case.run(
            lambda: (
                mesh_pv.compute_normals(
                    cell_normals=True,
                    point_normals=False,
                    consistent_normals=False,
                    auto_orient_normals=False,
                    split_vertices=False,
                ).cell_data["Normals"],
                mesh_pv.compute_cell_sizes(length=False, area=True, volume=False).cell_data["Area"],
            )
        )[1]
        assert np.asarray(areas_pv).shape == (n_faces,)
        return
    if bench_case.kind == "pymeshlab":  # normals only; the area total is in get_geometric_measures
        meshset_pml = bench_case.meshset_pml
        bench_case.run(meshset_pml.compute_normal_per_face)
        assert meshset_pml.current_mesh().face_normal_matrix().shape == (n_faces, 3)
        return
    if bench_case.kind == "open3d":  # unit normals only; recomputed unconditionally per call
        mesh_o3d = bench_case.mesh_o3d
        bench_case.run(mesh_o3d.compute_triangle_normals)
        assert np.asarray(mesh_o3d.triangle_normals).shape == (n_faces, 3)
        return
    if bench_case.kind == "ordito":
        vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
        normals, areas = bench_case.run(
            lambda: od.triangles.face_normals_and_areas(vertices, faces)
        )
        assert normals.shape == (n_faces,)
        assert areas.shape == (n_faces,)
    elif bench_case.kind == "igl":  # areas only, and doubled
        vertices_np, faces_np = bench_case.vertices_np, bench_case.faces_np
        areas_igl = bench_case.run(lambda: igl.doublearea(vertices_np, faces_np))
        assert areas_igl.shape == (n_faces,)
    elif bench_case.kind == "potpourri3d":  # areas only, vectorized numpy
        vertices_np, faces_np = bench_case.vertices_np, bench_case.faces_np
        areas_pp = bench_case.run(lambda: pp3d.face_areas(vertices_np, faces_np))
        assert areas_pp.shape == (n_faces,)
    else:  # trimesh: unit normals plus a validity mask, from the same cross product
        triangles_np = bench_case.vertices_np[bench_case.faces_np]
        normals_tm, valid_tm = bench_case.run(lambda: tm.triangles.normals(triangles_np))
        assert valid_tm.shape == (n_faces,)
        assert normals_tm.shape[1] == 3


@pytest.mark.benchmark(group="face_angles")
@pytest.mark.benchlibs("ordito", "trimesh", "igl", "pyvista")
def test_face_angles(bench_case: BenchCase) -> None:
    """
    The three interior angles per face, and the group with the widest margin in the module.

    They are the input to ``vertex_defects`` and to the angle-weighted normals.

    Nothing has to be matched up here -- ``igl.internal_angles``, ``trimesh``'s ``face_angles``
    property and ordito all return ``(n_faces, 3)`` angles aligned with the corners
    ``(i0, i1, i2)``, agreeing element-wise with no transform (verified in
    ``tests/test_triangles.py``). trimesh rebuilds its ``tm.Trimesh`` inside the callable because
    ``face_angles`` is a cached property; a shared mesh would time the cache lookup.

    **pyvista does strictly less**: ``cell_quality`` gives the per-face *extremes* only, so its row
    reads as a floor -- two reductions of the three angles rather than the three angles.
    """
    if bench_case.kind == "pyvista":
        mesh_pv = bench_case.mesh_pv
        quality_pv = bench_case.run(lambda: mesh_pv.cell_quality(["min_angle", "max_angle"]))
        assert np.asarray(quality_pv.cell_data["min_angle"]).shape == (bench_case.n_faces,)
        return
    if bench_case.kind == "ordito":
        vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
        angles = bench_case.run(lambda: od.triangles.face_angles(vertices, faces))
        assert angles.shape == (bench_case.n_faces, 3)
    elif bench_case.kind == "igl":
        vertices_np, faces_np = bench_case.vertices_np, bench_case.faces_np
        angles_igl = bench_case.run(lambda: igl.internal_angles(vertices_np, faces_np))
        assert angles_igl.shape == (bench_case.n_faces, 3)
    else:
        vertices_np, faces_np = bench_case.vertices_np, bench_case.faces_np
        angles_tm = bench_case.run(
            lambda: tm.Trimesh(vertices_np, faces_np, process=False).face_angles
        )
        assert angles_tm.shape == (bench_case.n_faces, 3)


@pytest.mark.benchmark(group="face_quality")
@pytest.mark.benchaxis("quality")
@pytest.mark.benchlibs("ordito", "igl", "pymeshlab", "pyvista")
def test_face_quality(bench_case: BenchCase) -> None:
    """
    Per-face shape measure, on the axis it defines: bad triangles must not cost more.

    pyvista's ``cell_quality`` is VTK's Verdict library, whose measure names invert against
    ordito's: its ``radius_ratio`` is ordito's ``aspect_ratio`` (and ordito's ``radius_ratio`` is
    its reciprocal), which ``tests/test_triangles.py`` decodes in full. One measure is requested, so
    the row prices the same single ratio per face the other three do.
    """
    n_faces = bench_case.n_faces
    if bench_case.kind == "pyvista":
        mesh_pv = bench_case.mesh_pv
        quality_pv = bench_case.run(lambda: mesh_pv.cell_quality("radius_ratio"))
        assert np.asarray(quality_pv.cell_data["radius_ratio"]).shape == (n_faces,)
    elif bench_case.kind == "pymeshlab":
        meshset_pml = bench_case.meshset_pml
        bench_case.run(
            lambda: meshset_pml.compute_scalar_by_aspect_ratio_per_face(
                metric="inradius/circumradius"
            )
        )
        assert meshset_pml.current_mesh().face_scalar_array().shape == (n_faces,)
    elif bench_case.kind == "ordito":
        vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
        quality = bench_case.run(
            lambda: od.triangles.face_quality(vertices, faces, metric="radius_ratio")
        )
        assert quality.shape == (n_faces,)
    else:  # igl: the same ratio, but as two separate passes over the faces
        vertices_np, faces_np = bench_case.vertices_np, bench_case.faces_np
        ratio_igl = bench_case.run(
            lambda: (
                np.asarray(igl.inradius(vertices_np, faces_np))
                # The stub drops ``circumradius``' first parameter name, so no call matches it.
                / np.asarray(igl.circumradius(vertices_np, faces_np)[0])  # pyright: ignore[reportCallIssue]
            )
        )
        assert ratio_igl.shape == (n_faces,)


_barycentric_cache: dict[tuple[str, str], wp.array[wp.vec3]] = {}


def _barycentric_np(bench_case: BenchCase) -> np.ndarray:
    """Return random positive weights, one ``(3,)`` row per triangle, the same on every side."""
    return np.random.default_rng(31).random((bench_case.n_faces, 3)).astype(np.float32)


def _barycentric_wp(bench_case: BenchCase) -> wp.array[wp.vec3]:
    """Upload ``_barycentric_np`` once per mesh and device: an *input*, not part of the work."""
    key = (bench_case.mesh_name, str(bench_case.device))
    if key not in _barycentric_cache:
        _barycentric_cache[key] = wp.array(
            _barycentric_np(bench_case), dtype=wp.vec3, device=bench_case.device
        )
    return _barycentric_cache[key]


@pytest.mark.benchmark(group="barycentric_to_points")
@pytest.mark.benchlibs("ordito", "trimesh")
def test_barycentric_to_points(bench_case: BenchCase) -> None:
    """
    One point per triangle from its barycentric weights: a ``3F`` gather and a weighted sum.

    The scan sweep, beside its inverse ``points_to_barycentric``. ``trimesh.triangles.
    barycentric_to_points`` is the reference ``tests/test_triangles.py`` compares against; it
    takes the triangle soup, which is built outside the timed region as ordito's indexed input is.
    """
    if bench_case.kind == "trimesh":
        triangles_np = bench_case.vertices_np[bench_case.faces_np]
        barycentric_np = _barycentric_np(bench_case)
        points_tm = bench_case.run(
            lambda: tm.triangles.barycentric_to_points(triangles_np, barycentric_np)
        )
        assert points_tm.shape == (bench_case.n_faces, 3)
        return
    vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
    barycentric = _barycentric_wp(bench_case)
    points = bench_case.run(
        lambda: od.triangles.barycentric_to_points(vertices, faces, barycentric)
    )
    assert points.shape == (bench_case.n_faces,)


@pytest.mark.benchmark(group="points_to_barycentric")
@pytest.mark.benchlibs("ordito", "trimesh", "igl")
def test_points_to_barycentric(bench_case: BenchCase) -> None:
    """
    One point per triangle, back to barycentric coordinates: the module's other soup operation.

    Each library is timed at its own single formulation, which is what makes the three rows
    comparable. Cramer's rule on the 2x2 Gram system is not offered alongside the cross-product
    ratio: it measured less accurate at every triangle shape and scale and more accurate at none.
    **The parametrize is not worth keeping for the reference side alone** either — the two
    formulations are indistinguishable in cost, both at the launch floor at every size, so a second
    id per library would time the same thing twice under two names.

    The query points are the face barycentres, so every one lies in its triangle's plane: this
    measures the in-plane solve rather than a projection.
    """
    if bench_case.kind == "ordito":
        vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
        points = _barycentres_wp(bench_case)
        barycentric = bench_case.run(
            lambda: od.triangles.points_to_barycentric(vertices, faces, points)
        )
        assert barycentric.shape == (bench_case.n_faces,)
        return
    triangles_np = bench_case.vertices_np[bench_case.faces_np]
    points_np = triangles_np.mean(axis=1)
    if bench_case.kind == "igl":
        barycentric_igl = bench_case.run(
            lambda: igl.barycentric_coordinates(
                np.ascontiguousarray(points_np),
                np.ascontiguousarray(triangles_np[:, 0]),
                np.ascontiguousarray(triangles_np[:, 1]),
                np.ascontiguousarray(triangles_np[:, 2]),
            )
        )
        assert barycentric_igl.shape == (bench_case.n_faces, 3)
        return
    barycentric_tm = bench_case.run(
        lambda: tm.triangles.points_to_barycentric(triangles_np, points_np)
    )
    assert barycentric_tm.shape == (bench_case.n_faces, 3)


@pytest.mark.benchmark(group="triangle_closest_point")
@pytest.mark.benchlibs("ordito", "trimesh")
def test_closest_point(bench_case: BenchCase) -> None:
    """
    The closest point of each triangle to its own query point, one triangle per row.

    The scan sweep beside ``points_to_barycentric``: the queries are the face barycentres pushed
    off the surface along a fixed direction by a mean edge, so the projection's region tests are
    all reached. ``trimesh.triangles.closest_point`` is the same array-form query (Class A in
    ``tests/test_triangles.py``), handed the ``(n_faces, 3, 3)`` corner array built outside the
    timed callable. MeshLib's ``closestPointInTriangle`` is a per-point call, so it has no row.
    """
    centres_np = bench_case.vertices_np[bench_case.faces_np].mean(axis=1)
    queries_np = centres_np + bench_case.mean_edge * np.array([0.6, -0.48, 0.64])
    if bench_case.kind == "trimesh":
        triangles_np = np.asarray(bench_case.vertices_np, dtype=np.float64)[bench_case.faces_np]
        closest_tm = bench_case.run(lambda: tm.triangles.closest_point(triangles_np, queries_np))
        assert closest_tm.shape == (bench_case.n_faces, 3)
        return
    queries = wp.array(
        np.ascontiguousarray(queries_np, dtype=np.float32), dtype=wp.vec3, device=bench_case.device
    )
    vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
    closest = bench_case.run(lambda: od.triangles.closest_point(vertices, faces, queries))
    assert closest.shape == (bench_case.n_faces,)


@pytest.mark.benchmark(group="face_centroids")
@pytest.mark.benchlibs("ordito", "igl", "pyvista")
def test_face_centroids(bench_case: BenchCase) -> None:
    """
    One barycentre per face: a ``3F`` gather and a divide, the module's cheapest kernel.

    It shares the scan sweep with ``face_normals_and_areas`` for a reason -- both are pure per-face
    arithmetic with no connectivity -- so the pair prices a cross product against a mean.
    ``igl.barycenter`` computes the identical quantity, and so does VTK's ``cell_centers`` -- which
    additionally builds a whole ``PolyData`` of vertex cells around the answer, so read its row as
    the cost of the container as much as of the mean.
    """
    if bench_case.kind == "pyvista":
        mesh_pv = bench_case.mesh_pv
        centres_pv = bench_case.run(lambda: mesh_pv.cell_centers())
        assert np.asarray(centres_pv.points).shape == (bench_case.n_faces, 3)
        return
    if bench_case.kind == "ordito":
        vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
        centroids = bench_case.run(lambda: od.triangles.face_centroids(vertices, faces))
        assert centroids.shape == (bench_case.n_faces,)
        return
    vertices_np, faces_np = bench_case.vertices_np, bench_case.faces_np
    centroids_igl = bench_case.run(lambda: igl.barycenter(vertices_np, faces_np))
    assert centroids_igl.shape == (bench_case.n_faces, 3)


@pytest.mark.benchmark(group="face_signed_volumes")
@pytest.mark.benchlibs("ordito", "numpy")
def test_face_signed_volumes(bench_case: BenchCase) -> None:
    """
    The signed volume of each face's tetrahedron with the origin: one triple product per face.

    Pure per-face arithmetic on the scan sweep, like ``face_centroids``. The NumPy row is the
    ``dot(v0, cross(v1, v2)) / 6`` oracle ``tests/test_triangles.py`` compares against.
    """
    if bench_case.kind == "numpy":
        triangles_np = bench_case.vertices_np[bench_case.faces_np]
        v0_np, v1_np, v2_np = triangles_np[:, 0], triangles_np[:, 1], triangles_np[:, 2]
        volumes_np = bench_case.run(
            lambda: np.einsum("ij,ij->i", v0_np, np.cross(v1_np, v2_np)) / 6.0
        )
        assert volumes_np.shape == (bench_case.n_faces,)
        return
    vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
    volumes = bench_case.run(lambda: od.triangles.face_signed_volumes(vertices, faces))
    assert volumes.shape == (bench_case.n_faces,)


@pytest.mark.benchmark(group="face_nondegenerate_mask")
@pytest.mark.benchlibs("ordito", "trimesh")
def test_face_nondegenerate_mask(bench_case: BenchCase) -> None:
    """
    One flag per face for a non-zero altitude: a cross product and a compare.

    The scan sweep, beside ``face_signed_volumes``. ``trimesh.triangles.nondegenerate`` is the
    reference ``tests/test_triangles.py`` compares against; it takes the triangle soup, built
    outside the timed region.
    """
    if bench_case.kind == "trimesh":
        triangles_np = bench_case.vertices_np[bench_case.faces_np]
        mask_tm = bench_case.run(lambda: tm.triangles.nondegenerate(triangles_np))
        assert mask_tm.shape == (bench_case.n_faces,)
        return
    vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
    mask = bench_case.run(lambda: od.triangles.face_nondegenerate_mask(vertices, faces))
    assert mask.shape == (bench_case.n_faces,)


@pytest.mark.benchmark(group="corner_normals")
@pytest.mark.benchlibs("ordito", "meshlib", "manifold3d")
@pytest.mark.parametrize("creased", [False, True])
def test_corner_normals(bench_case: BenchCase, creased: bool) -> None:
    """
    Per-corner normals: one rotation about each corner's vertex, stopping at creases.

    Read against ``vertex_normals`` -- this does the same accumulation but per *corner* rather than
    per vertex, so it walks each vertex's fan once per incident face instead of once, and the cost
    ratio between the two groups is that redundancy. It is the price of a crease-aware answer.

    Both crease cases are timed because they are different work: with no creases every rotation
    completes and the walk is the full valence, while a creased mesh cuts it short. The crease set
    is built **outside** the timed callable on both sides, since ``crease_edges`` has its own group.

    meshlib's ``computePerCornerNormals`` is the only reference and uses the **area** weighting, so
    that is what ordito is asked for here -- pinned in ``tests/test_triangles.py``. Note the row
    times the computation only: its ``Vector_std_array_Vector3f_3_FaceId`` result has no bulk
    readback (indexing it is a double Python loop), which is a test-side cost, not a timed one.

    The crossover is the point: meshlib wins at the small end and loses by several times at the
    large one, because its row is a single-threaded per-corner walk while ordito's is a fixed
    wrapper cost (``halfedge_twins``, the face normals and the angles) plus a walk that barely
    shows. Below the
    crossover this group is measuring the prologue, not the walk -- which is also why the creased
    and smooth columns are within noise of each other on the large meshes.
    """
    _corner_normals_row(bench_case, creased)


@pytest.mark.benchmark(group="corner_normals_valence")
@pytest.mark.benchaxis("valence")
@pytest.mark.benchlibs("ordito")
@pytest.mark.parametrize("creased", [False, True])
def test_corner_normals_valence(bench_case: BenchCase, creased: bool) -> None:
    """
    ``corner_normals`` on the **valence** axis: ``sphere_med`` against ``fan_hub``'s two hubs.

    Every corner walks its smooth group, so a hub's corners would cost the square of its valence;
    a group past the walk's cap is summed along the vertex's ranked ring instead, and this row is
    where that path shows (the scan meshes never reach the cap). ordito only: meshlib's per-corner
    walk on a 40 960-face fan is the quadratic case, seconds a call.
    """
    _corner_normals_row(bench_case, creased)


def _corner_normals_row(bench_case: BenchCase, creased: bool) -> None:
    """Time ``corner_normals`` against meshlib's ``computePerCornerNormals`` at area weighting."""
    if bench_case.mesh_name in _NON_EDGE_MANIFOLD:
        # Rotating about a vertex needs an edge-manifold mesh. Two scan meshes are not:
        # ``bunny_decimated``'s 87 duplicated faces leave 150 edges with
        # three or more faces, and ``lucy`` has 28. Neither is a size limit -- ``dragon`` is larger.
        pytest.skip(f"{bench_case.mesh_name} is not edge-manifold, so there is no fan to rotate")
    crease_angle = 0.5
    if bench_case.kind == "manifold3d":
        # ``calculate_normals``: angle-weighted normals split at sharp edges, then ``to_mesh``'s
        # property vertices (one row a distinct corner normal); no crease bound means none.
        manifold_m3 = bench_case.manifold_m3
        angle = crease_angle if creased else 180.0
        mesh_m3 = bench_case.run(lambda: manifold_m3.calculate_normals(angle).to_mesh())
        assert len(mesh_m3.tri_verts) == bench_case.n_faces
        return
    if bench_case.kind == "meshlib":
        mesh_ml = bench_case.new_mesh_ml()
        creases_ml = mm.UndirectedEdgeBitSet()
        if creased:
            creases_ml = mm.UndirectedEdgeBitSet()
            creases_ml.resize(mesh_ml.topology.undirectedEdgeSize())
            for edge in range(mesh_ml.topology.undirectedEdgeSize()):
                creases_ml.set(mm.UndirectedEdgeId(edge), edge % 2 == 0)
        normals_ml = bench_case.run(lambda: mm.computePerCornerNormals(mesh_ml, creases_ml))
        assert normals_ml is not None
        return
    vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
    creases = od.seams.crease_edges(vertices, faces, angle=crease_angle) if creased else None
    normals = bench_case.run(
        lambda: od.triangles.corner_normals(
            vertices, faces, creases, weighting="area", n_vertices=bench_case.n_vertices
        )
    )
    assert normals.shape == (bench_case.n_faces, 3)
