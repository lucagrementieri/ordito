"""Regression tests for ``ordito.mesh.Trimesh`` against Trimesh (CPU reference)."""

# This file tests Trimesh's private property cache and key tables directly.
# pyright: reportPrivateUsage=false

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
import trimesh as tm
import warp as wp

import ordito as od
import ordito.typing as odt
from ordito.mesh import _ORIENTATION_DEPENDENT_KEYS, _TOPOLOGY_KEYS
from tests.comparisons import (
    SET_VALUED_CACHE_KEYS,
    assert_nonconstant,
    assert_same_loop_set,
    bsr_arrays,
    comparable_arrays,
    csr_row_sets,
    trimesh_outline_loops,
)
from tests.conftest import BOUNDARY_MESHES, CLOSED_MESHES, MESHES, populate_cache
from tests.conversions import points_to_warp, points_to_warp_uv, trimesh_to_warp, warp_empty

# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------


def test_construction_flat_and_2d_faces_agree(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    _mesh_tm, mesh_wp = sphere_irregular
    mesh_flat = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    mesh_2d = od.Trimesh(mesh_wp.points, mesh_wp.indices.reshape((-1, 3)))
    assert np.array_equal(mesh_flat.faces.numpy(), mesh_2d.faces.numpy())


def _empty_warp_mesh(mesh: od.Trimesh) -> object:
    # A warp.Mesh with zero triangles silently corrupts CUDA state (through Warp 1.20); warp_mesh
    # must raise instead of building one.
    empty = od.Trimesh(warp_empty(0, wp.vec3, mesh.device), warp_empty(0, wp.int32, mesh.device))
    return empty.warp_mesh


def _faces_of_shape(shape: tuple[int, ...]) -> Callable[[od.Trimesh], object]:
    def build(mesh: od.Trimesh) -> object:
        vertices_wp = wp.zeros(12, dtype=wp.vec3, device=mesh.device)
        return od.Trimesh(vertices_wp, wp.zeros(shape, dtype=wp.int32, device=mesh.device))

    return build


# (id, call on a valid mesh, error, match): each documented guard of ``Trimesh``.
_TRIMESH_GUARD_CASES: list[
    tuple[str, Callable[[od.Trimesh], object], type[Exception], str | None]
] = [
    ("faces-rank-3", _faces_of_shape((4, 3, 1)), TypeError, None),
    ("faces-four-columns", _faces_of_shape((3, 4)), ValueError, "shape"),
    ("faces-flat-not-a-multiple-of-three", _faces_of_shape((4,)), ValueError, "multiple of 3"),
    ("warp-mesh-of-no-faces", _empty_warp_mesh, ValueError, "zero triangles"),
    ("mesh-for-rays-negative", lambda mesh: mesh.mesh_for_rays(-1), ValueError, "non-negative"),
    (
        "submesh-float-selector",
        lambda mesh: mesh.submesh(wp.zeros(4, dtype=wp.float32, device=mesh.device)),
        TypeError,
        r"wp\.int32 or wp\.bool",
    ),
    (
        "with-vertices-wrong-count",
        lambda mesh: mesh.with_vertices(points_to_warp(mesh.vertices.numpy()[:-1], mesh.device)),
        ValueError,
        "vertex count",
    ),
    (
        "vertex-attribute-wrong-length",
        lambda mesh: mesh.with_attributes(
            vertex_attributes={"label": od.array.arange(mesh.n_faces, device=mesh.device)}
        ),
        ValueError,
        r"must have shape",
    ),
    (
        "face-attribute-unsupported-dtype",
        lambda mesh: mesh.with_attributes(
            face_attributes={"frame": wp.zeros(mesh.n_faces, dtype=wp.mat33, device=mesh.device)}
        ),
        TypeError,
        "no provenance carries",
    ),
    (
        "vertex-attribute-not-an-array",
        lambda mesh: od.Trimesh(
            mesh.vertices,
            mesh.faces,
            vertex_attributes=cast("Any", {"label": np.zeros(mesh.n_vertices, dtype=np.int32)}),
        ),
        TypeError,
        "must be a wp.array",
    ),
    (
        "with-edit-of-another-mesh",
        lambda mesh: mesh.with_edit(
            mesh.vertices, mesh.faces, od.interpolation.Provenance.identity(3, 1, mesh.device)
        ),
        ValueError,
        "describes an edit of a mesh",
    ),
    (
        "add-attribute-dtypes-differ",
        lambda mesh: (
            mesh.with_attributes(
                vertex_attributes={"tag": wp.zeros(mesh.n_vertices, wp.int32, device=mesh.device)}
            )
            + mesh.with_attributes(
                vertex_attributes={"tag": wp.zeros(mesh.n_vertices, wp.bool, device=mesh.device)}
            )
        ),
        TypeError,
        "on one mesh and",
    ),
]


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [case[1:] for case in _TRIMESH_GUARD_CASES],
    ids=[case[0] for case in _TRIMESH_GUARD_CASES],
)
def test_trimesh_rejects_invalid_arguments(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
    call: Callable[[od.Trimesh], object],
    error: type[Exception],
    match: str | None,
) -> None:
    """Not a parity assert: a malformed face buffer, and each other documented guard."""
    _mesh_tm, mesh_wp = sphere_irregular
    with pytest.raises(error, match=match):
        call(od.Trimesh.from_warp_mesh(mesh_wp))


def test_from_warp_mesh_seeds_warp_mesh_cache(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    assert mesh.warp_mesh is mesh_wp
    assert mesh.vertices is mesh_wp.points
    assert mesh.faces is mesh_wp.indices


def test_traced_mesh_traces_the_rays_warp_mesh_traces(
    sphere_irregular_hollow: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: two BVHs over one mesh, which must change the cost and not the hits.

    The values' oracle is ``tests/test_visibility.py`` (trimesh / libigl); this pins that the cuBQL
    tree returns them bit for bit, for an any-hit bundle and a closest-hit cone alike, on a
    non-convex solid whose occlusion is not a constant.
    """
    _mesh_tm, mesh_wp = sphere_irregular_hollow
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    normals = od.normals.vertex_normals(mesh.vertices, mesh.faces)
    occlusion_wp = od.visibility.ambient_occlusion(mesh.warp_mesh, mesh.vertices, normals=normals)
    traced_occlusion_wp = od.visibility.ambient_occlusion(
        mesh.traced_mesh, mesh.vertices, normals=normals
    )
    assert np.ptp(occlusion_wp.numpy()) > 0.1
    assert np.array_equal(traced_occlusion_wp.numpy(), occlusion_wp.numpy())
    diameter_wp = od.visibility.shape_diameter(mesh.warp_mesh, mesh.vertices, normals=normals)
    traced_diameter_wp = od.visibility.shape_diameter(
        mesh.traced_mesh, mesh.vertices, normals=normals
    )
    assert np.array_equal(traced_diameter_wp.numpy(), diameter_wp.numpy(), equal_nan=True)


def test_mesh_for_rays_rents_then_buys(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: the online choice switches once the counted rays reach the budget.

    The budget is patched to 100 rays so the arithmetic is visible: two calls of 40 stay on
    `warp_mesh`, the third crosses the budget and builds `traced_mesh`, every later call keeps it,
    `invalidate` clears the count, and a single call over the budget switches at once. On the CPU
    (or without cuBQL) `traced_mesh` is `warp_mesh` itself, so nothing builds twice.
    """
    monkeypatch.setattr("ordito.mesh._TRACED_MESH_FIXED_RAYS", 100)
    monkeypatch.setattr("ordito.mesh._TRACED_MESH_RAYS_PER_FACE", 0)
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    if mesh.device.is_cpu or not wp.is_cubql_available():
        assert mesh.traced_mesh is mesh.warp_mesh
        assert mesh.mesh_for_rays(10**9) is mesh.warp_mesh
        return
    assert mesh.mesh_for_rays(40) is mesh.warp_mesh
    assert mesh.mesh_for_rays(40) is mesh.warp_mesh
    assert mesh.mesh_for_rays(30) is mesh.traced_mesh
    assert mesh.traced_mesh is not mesh.warp_mesh
    assert mesh.mesh_for_rays(1) is mesh.traced_mesh
    mesh.invalidate()
    assert mesh.mesh_for_rays(99) is mesh.warp_mesh
    mesh.invalidate()
    assert mesh.mesh_for_rays(100) is mesh.traced_mesh


def test_mesh_from_numpy_round_trip(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], device: str
) -> None:
    """Class A: the numpy arrays survive the upload unchanged, positions and indices alike."""
    mesh_tm, _mesh_wp = sphere_irregular
    mesh = od.io.mesh_from_numpy(mesh_tm.vertices, mesh_tm.faces, device=device)
    assert np.allclose(mesh.vertices.numpy(), mesh_tm.vertices, rtol=1e-5, atol=1e-5)
    assert np.array_equal(mesh.faces.numpy().reshape(-1, 3), mesh_tm.faces)


# ---------------------------------------------------------------------------
# geometry vs trimesh
# ---------------------------------------------------------------------------


@pytest.fixture
def three_spheres(device: str) -> tuple[tm.Trimesh, wp.Mesh]:
    """Build three disjoint ``icosphere(1)`` bodies, ten units apart along ``x``."""
    parts = [tm.creation.icosphere(subdivisions=1) for _ in range(3)]
    for index, part in enumerate(parts):
        part.apply_translation([index * 10.0, 0.0, 0.0])
    combined_tm = tm.util.concatenate(parts)
    assert isinstance(combined_tm, tm.Trimesh)
    return combined_tm, trimesh_to_warp(combined_tm, device)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("mesh_vertex_normals", "trimesh")
@pytest.mark.parity("mesh_triangles_center", "trimesh")
@pytest.mark.parity("mesh_centroid", "trimesh")
@pytest.mark.parity("mesh_extents", "trimesh")
def test_geometry_matches_trimesh(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A on the cached geometry: same quantities, same order, no transform.

    ``mesh.py`` mirrors ``trimesh.Trimesh``'s property names deliberately (the one allowlisted
    exception to the summary-line rule), so this is the test that the names mean the
    same thing and not merely that they exist. Run over every fixture, closed and open, convex and
    not.

    ``bounds`` is trimesh's ``bounds``, ``extents`` its side lengths, and ``enclosing_diagonal`` its
    ``scale``: ``Trimesh.scale`` is documented as an order-of-magnitude figure but is exactly the
    diagonal of the axis-aligned box (measured equal to ``norm(bounds[1] - bounds[0])`` to 16
    digits), which is what makes this an equality and not a bound. The pairing is worth pinning
    because this property derives the diagonal from the cached box on the host instead of reducing
    again, so a wrong corner convention would show up here and nowhere else.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)

    assert np.allclose(mesh.face_normals.numpy(), mesh_tm.face_normals, rtol=1e-5, atol=1e-5)
    assert np.allclose(mesh.face_areas.numpy(), mesh_tm.area_faces, rtol=1e-5, atol=1e-5)
    assert np.allclose(mesh.area, mesh_tm.area, rtol=1e-5, atol=1e-5)
    assert np.allclose(mesh.face_angles.numpy(), mesh_tm.face_angles, rtol=1e-5, atol=1e-5)
    assert np.allclose(mesh.centroid, mesh_tm.centroid, rtol=1e-5, atol=1e-5)
    assert np.allclose(mesh.vertex_normals.numpy(), mesh_tm.vertex_normals, rtol=1e-5, atol=1e-5)
    assert np.allclose(mesh.vertex_defects.numpy(), mesh_tm.vertex_defects, rtol=1e-5, atol=1e-5)
    assert np.allclose(
        mesh.triangles_center.numpy(), mesh_tm.triangles_center, rtol=1e-5, atol=1e-5
    )

    lower, upper = mesh.bounds
    assert np.allclose(np.array([list(lower), list(upper)]), mesh_tm.bounds, rtol=1e-5, atol=1e-5)
    assert np.allclose(mesh.extents, mesh_tm.extents, rtol=1e-5, atol=1e-5)
    assert np.allclose(mesh.enclosing_diagonal, mesh_tm.scale, rtol=1e-5, atol=1e-5)
    assert min(mesh.extents) > 0.0  # non-vacuity: no fixture is flat


@pytest.mark.parametrize("mesh_name", CLOSED_MESHES)
@pytest.mark.parity("mesh_center_mass", "trimesh")
@pytest.mark.parity("mesh_moment_inertia", "trimesh")
def test_mass_properties_match_trimesh(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: ``volume``, ``center_mass`` and ``moment_inertia`` against trimesh's.

    Closed fixtures only, and that is the definition rather than convenience: all three integrate
    tetrahedra from the origin to every face, which telescopes to an origin-independent answer only
    for a closed surface. On an open mesh both libraries return an origin-dependent number, so
    there would be nothing to compare.

    Non-vacuity: the inertia tensor is asserted to have spread across its entries, so a
    permutation or a wrong reference point could not pass on an isotropic answer.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)

    assert mesh.volume == pytest.approx(mesh_tm.volume, rel=1e-5)
    assert np.allclose(mesh.center_mass, mesh_tm.center_mass, rtol=1e-4, atol=1e-4)
    inertia_wp = np.array(mesh.moment_inertia, dtype=np.float64).reshape(3, 3)
    assert np.allclose(inertia_wp, mesh_tm.moment_inertia, rtol=1e-4, atol=1e-4)
    assert_nonconstant(inertia_wp, tol=1e-3)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "three_spheres"])
@pytest.mark.parity("mesh_body_count", "trimesh")
def test_body_count_matches_trimesh(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: ``body_count`` against ``trimesh.Trimesh.body_count``.

    Non-vacuity: the expected count is asserted too, and it is not constant -- ``three_spheres`` is
    three disjoint spheres, ``sphere_irregular`` one.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    assert od.Trimesh.from_warp_mesh(mesh_wp).body_count == mesh_tm.body_count
    assert mesh_tm.body_count == {"three_spheres": 3}.get(mesh_name, 1)


def test_scalar_properties_of_a_mesh_with_no_faces(device: str) -> None:
    """
    Class A on two of the four: a vertex-only mesh against ``trimesh`` on the same empty input.

    ``euler_characteristic`` is 0 and ``is_watertight`` is ``True`` (no open edge), as
    ``trimesh.Trimesh`` answers. ``body_count`` is 0 where trimesh answers 3: trimesh counts each
    unreferenced vertex as a body, while ordito counts face components (an index-map difference,
    the same as on any mesh with unreferenced vertices). ``halfedge_transport_angles`` holds one
    angle per half-edge, so none.
    """
    vertices_np = np.eye(3, dtype=np.float32)
    mesh_tm = tm.Trimesh(vertices_np, np.zeros((0, 3), dtype=np.int64), process=False)
    mesh = od.Trimesh(
        wp.array(vertices_np, dtype=wp.vec3, device=device), warp_empty(0, wp.int32, device)
    )
    assert mesh.euler_characteristic == int(mesh_tm.euler_number) == 0
    assert mesh.is_watertight == bool(mesh_tm.is_watertight)
    assert mesh.is_watertight
    assert mesh.body_count == 0
    assert mesh.halfedge_transport_angles.size == 0


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("mesh_faces_unique_edges", "trimesh")
def test_faces_unique_edges_indexes_edges_unique(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A: ``faces_unique_edges`` against ``trimesh.Trimesh.faces_unique_edges``.

    Both sides index their *own* ``edges_unique``, whose row order is each library's, so the
    indices are not comparable directly -- the named transform is to resolve each side's indices
    through its own table and compare the resulting edges, which is what the property means.
    That makes this Class B on the indices and Class A on what they denote; the assert below is
    the latter.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)

    unique_wp = mesh.edges_unique.numpy()
    resolved_wp = unique_wp[mesh.faces_unique_edges.numpy()]
    resolved_tm = mesh_tm.edges_unique[mesh_tm.faces_unique_edges]
    assert np.array_equal(np.sort(resolved_wp, axis=2), np.sort(resolved_tm, axis=2))
    # ...and it is a view of the inverse, not a copy.
    assert mesh.faces_unique_edges.ptr == mesh.edges_unique_inverse.ptr


@pytest.mark.parametrize("mesh_name", MESHES)
def test_face_adjacency_projections_and_convex_match_trimesh(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A: the two remaining ``face_adjacency_*`` quantities against trimesh's.

    Non-vacuity: ``face_adjacency_convex`` is asserted to contain both answers on ``cave_cube``,
    the non-convex fixture, since a property returning all-``True`` would otherwise pass on a
    convex mesh.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)

    assert np.allclose(
        mesh.face_adjacency_projections.numpy(),
        mesh_tm.face_adjacency_projections,
        rtol=1e-4,
        atol=1e-4,
    )
    convex_wp = mesh.face_adjacency_convex.numpy()
    assert np.array_equal(convex_wp, mesh_tm.face_adjacency_convex)
    if not mesh_tm.is_convex:  # a non-convex fixture carries both kinds of pair
        assert convex_wp.any()
        assert not convex_wp.all()


# ---------------------------------------------------------------------------
# queries and mesh-producing methods
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", CLOSED_MESHES)
@pytest.mark.parity("mesh_contains", "trimesh")
def test_contains_matches_trimesh(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: ``contains`` against ``trimesh.Trimesh.contains`` on a grid spanning the mesh.

    Non-vacuity: both answers are asserted to contain inside *and* outside points, so a method
    returning a constant could not pass. Queries are drawn on a lattice over the bounding box
    rather than at random, so the two libraries are never asked about a point on the surface,
    where a parity ray is genuinely ambiguous and the answers may differ.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    lower, upper = mesh_tm.bounds
    axes = [np.linspace(lo, hi, 7)[1:-1] + 1e-3 for lo, hi in zip(lower, upper, strict=True)]
    grid_np = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    inside_wp = mesh.contains(points_to_warp(grid_np, mesh.device)).numpy()
    inside_tm = mesh_tm.contains(grid_np)
    assert inside_wp.any()
    assert not inside_wp.all()
    assert np.array_equal(inside_wp, inside_tm)


def test_sample_lies_on_the_surface(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: sampling is stochastic, so there is no answer to compare against.

    Asserts what the sampler must satisfy instead -- every point lies on the face it reports, and
    the reported faces span more than one triangle. The barycentric residual excludes the bug
    class of a point/face index mismatch, which a distance-to-surface check alone would not: a
    point sampled from face ``j`` and labelled ``i`` still lies on the surface. A second draw
    under the same seed pins that the seed is honoured; ``sample_surface``'s own tests cover the
    arrival-order scan.
    """
    mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    points_wp, face_index_wp = mesh.sample(512, seed=3)
    assert np.array_equal(mesh.sample(512, seed=3)[0].numpy(), points_wp.numpy())

    points_np, faces_np = points_wp.numpy(), face_index_wp.numpy()
    assert np.unique(faces_np).size > 1
    assert faces_np.min() >= 0
    assert faces_np.max() < mesh.n_faces
    corners_np = mesh_tm.vertices[mesh_tm.faces[faces_np]]
    # Distance from each sample to the plane of the face it claims: zero if the pairing is right.
    normals_np = np.cross(corners_np[:, 1] - corners_np[:, 0], corners_np[:, 2] - corners_np[:, 0])
    normals_np /= np.linalg.norm(normals_np, axis=1, keepdims=True)
    offsets_np = np.einsum("ij,ij->i", points_np - corners_np[:, 0], normals_np)
    assert np.abs(offsets_np).max() < 1e-4


def test_submesh_matches_the_free_function(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Ordito against ordito: the mask and index forms of ``submesh`` agree with each other.

    ``ordito.selection`` carries the oracle for the extraction itself (``tests/test_selection.py``
    compares it against trimesh); this pins the class's dtype dispatch, which is the only thing the
    method adds and the only place a wrong branch would show.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    keep_np = np.zeros(mesh.n_faces, dtype=bool)
    keep_np[::2] = True

    by_mask = mesh.submesh(wp.array(keep_np, dtype=wp.bool, device=mesh.device))
    by_index = mesh.submesh(
        wp.array(np.flatnonzero(keep_np).astype(np.int32), dtype=wp.int32, device=mesh.device)
    )
    assert by_mask.n_faces == keep_np.sum()
    assert np.array_equal(by_mask.vertices.numpy(), by_index.vertices.numpy())
    assert np.array_equal(by_mask.faces.numpy(), by_index.faces.numpy())


def test_split_and_add_round_trip(three_spheres: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A: three disjoint spheres split into three bodies, matching ``trimesh.Trimesh.split``.

    Also pins the pair: ``__add__`` recombines them into a mesh with the original counts, which
    is the round trip the two methods claim.
    """
    combined_tm, mesh_wp = three_spheres
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)

    bodies = mesh.split()
    assert len(bodies) == len(combined_tm.split(only_watertight=False)) == 3
    assert sorted(body.n_faces for body in bodies) == sorted(
        len(part.faces) for part in combined_tm.split(only_watertight=False)
    )

    rejoined = bodies[0] + bodies[1] + bodies[2]
    assert rejoined.n_vertices == mesh.n_vertices
    assert rejoined.n_faces == mesh.n_faces
    assert rejoined.body_count == 3


def test_copy_shares_nothing(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """Not a parity assert: ``copy`` breaks the aliasing every other method preserves."""
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    _ = mesh.face_normals
    duplicate = mesh.copy()

    assert duplicate.vertices.ptr != mesh.vertices.ptr
    assert duplicate.faces.ptr != mesh.faces.ptr
    assert np.array_equal(duplicate.vertices.numpy(), mesh.vertices.numpy())
    assert not duplicate._cache
    # ...where `with_vertices` deliberately aliases the face buffer instead.
    assert mesh.with_vertices(mesh.vertices).faces.ptr == mesh.faces.ptr


# ---------------------------------------------------------------------------
# edges / adjacency vs trimesh
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("mesh_edges_sorted", "trimesh")
def test_edges_match_trimesh(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A, and the row *order* is part of the claim -- ``array_equal``, not a lexsort.

    ``edges`` / ``edges_sorted`` / ``edges_face`` are all indexed by the same halfedge position, so
    a reordering would silently break the correspondence between them even while each stayed a
    correct set. That is why this one is not canonicalized where
    [`test_edges_unique_matches_trimesh`] is.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)

    assert np.array_equal(mesh.edges.numpy(), mesh_tm.edges)
    assert np.array_equal(mesh.edges_sorted.numpy(), mesh_tm.edges_sorted)
    assert np.array_equal(mesh.edges_face.numpy(), mesh_tm.edges_face)


@pytest.mark.parametrize("mesh_name", MESHES)
def test_edges_unique_matches_trimesh(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A (``od.equality.rows_equal``): the unique edge set, up to row order.

    Here the order genuinely is not defined by either library -- ordito's comes from a parallel
    hash and trimesh's from a serial scan -- so the two are compared as row sets, each pair
    min-first on both sides. The `inverse` is then checked against ordito's own ``edges_sorted``
    rather than trimesh's, because it indexes into ordito's row order, which the comparison
    leaves free.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)

    unique_wp = mesh.edges_unique.numpy()
    unique_tm = np.ascontiguousarray(mesh_tm.edges_unique, dtype=np.int32)
    assert od.equality.rows_equal(
        mesh.edges_unique,
        odt.as_array2d(wp.array(unique_tm, dtype=wp.int32, device=mesh_wp.device), wp.int32),
    )

    # unique_edges[inverse] must reconstruct edges_sorted, independent of row order.
    reconstructed = unique_wp[mesh.edges_unique_inverse.numpy()]
    assert np.array_equal(reconstructed, mesh.edges_sorted.numpy())


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("mesh_face_adjacency", "trimesh")
def test_face_adjacency_matches_trimesh(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: the cached property is trimesh's ``face_adjacency`` row for row.

    Both enumerate the pairs in ``edges_unique`` row order, smaller face first within a pair, so
    no canonicalization is needed.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)

    adjacency_wp = mesh.face_adjacency.numpy()
    adjacency_tm = tm.graph.face_adjacency(mesh=mesh_tm)
    assert np.array_equal(adjacency_wp, adjacency_tm)


# ---------------------------------------------------------------------------
# halfedge connectivity, incidence and the discrete operators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("vertex_face_adjacency", "trimesh")
def test_vertex_face_adjacency_matches_trimesh(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B on ``vertex_face_adjacency``: rows in order, after two named transforms.

    The property and the free function ``adjacency.vertex_face_adjacency`` are both compared.

    trimesh returns a dense ``(n_vertices, max_degree)`` array right-padded with ``-1`` where
    ordito returns a CSR pair, so the padding is stripped; and trimesh lists each row's faces in
    *descending* index order where ordito, under the deterministic setting every test runs with,
    lists them ascending (a stable corner sort), so trimesh's row is reversed. The order is then
    compared exactly, not as a set. With the setting off ordito's rows are arrival-ordered and only
    the set is promised.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    faces_np, offsets_np = (array.numpy() for array in mesh.vertex_face_adjacency)

    free_faces, free_offsets = od.adjacency.vertex_face_adjacency(
        mesh_wp.indices, n_vertices=mesh.n_vertices
    )
    assert np.array_equal(free_faces.numpy(), faces_np)
    assert np.array_equal(free_offsets.numpy(), offsets_np)

    padded_tm = mesh_tm.vertex_faces
    assert padded_tm.shape[0] == mesh.n_vertices
    for vertex in range(mesh.n_vertices):
        row = faces_np[offsets_np[vertex] : offsets_np[vertex + 1]]
        row_tm = padded_tm[vertex][padded_tm[vertex] >= 0]
        assert row_tm.size > 0  # every fixture vertex is referenced
        assert np.array_equal(row, row_tm[::-1])


def test_halfedge_properties_match_the_free_functions(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: the facade against ``ordito.halfedge``, which carries the oracle.

    No reference library exposes a halfedge structure (``tests/test_halfedge.py`` is invariant-only
    for that reason), so what is testable here is that the properties are the free functions'
    answers and that the class's ``n_vertices`` shortcut -- which replaces the inferred vertex
    count both functions would otherwise read back -- does not change them.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    faces_wp = mesh.faces

    assert np.array_equal(mesh.halfedge_twins.numpy(), od.halfedge.halfedge_twins(faces_wp).numpy())
    rings_free = od.halfedge.vertex_one_rings(faces_wp)
    for cached, free in zip(mesh.vertex_one_rings, rings_free, strict=True):
        assert np.array_equal(cached.numpy(), free.numpy())


def test_operator_properties_match_the_free_functions(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: the operator group against the functions that assemble it.

    Each of these is compared with a reference elsewhere -- ``cotmatrix`` and the mass diagonal
    against igl in ``tests/test_laplacian.py``, ``laplacian_operator`` against trimesh in
    ``tests/test_smoothing.py``, the frames and both heat bundles against potpourri3d in
    ``tests/test_tangent.py`` and ``tests/test_heat_*.py``. So the free functions carry the oracle
    and what is left to pin here is that the properties feed them the same mesh, including the
    cached by-products they are built from (``cotmatrix`` from ``cotmatrix_entries``, the mass
    diagonal from ``face_areas``).
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    vertices_wp, faces_wp = mesh.vertices, mesh.faces

    assert np.allclose(
        mesh.cotmatrix_entries.numpy(),
        od.laplacian.cotmatrix_entries(vertices_wp, faces_wp).numpy(),
        rtol=1e-5,
        atol=1e-5,
    )
    assert np.allclose(
        mesh.mass_matrix_entries.numpy(),
        od.laplacian.mass_matrix_entries(vertices_wp, faces_wp).numpy(),
        rtol=1e-5,
        atol=1e-5,
    )
    for cached_matrix, free_matrix in (
        (mesh.cotmatrix, od.laplacian.cotmatrix(vertices_wp, faces_wp)),
        (mesh.laplacian_operator, od.laplacian.laplacian(vertices_wp, faces_wp)),
    ):
        for cached_np, free_np in zip(
            bsr_arrays(cached_matrix), bsr_arrays(free_matrix), strict=True
        ):
            assert np.allclose(cached_np, free_np, rtol=1e-5, atol=1e-5)

    frames_free = od.tangent_space.vertex_tangent_frames(vertices_wp, faces_wp)
    for cached, free in zip(mesh.vertex_tangent_frames, frames_free, strict=True):
        assert np.allclose(cached.numpy(), free.numpy(), rtol=1e-5, atol=1e-5)
    # The gauge is the normal's, so its third field is the class's own vertex normals verbatim.
    assert mesh.vertex_tangent_frames[2] is mesh.vertex_normals


# ---------------------------------------------------------------------------
# boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", ["saddle_graded", "sphere_irregular"])
def test_boundary_matches_free_functions(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Ordito against ordito: the boundary properties are the free functions' answers.

    ``ordito.boundary`` carries the oracle. A closed mesh has no loop and no boundary vertex.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)

    boundary_edges_ref = od.boundary.boundary_edges(mesh_wp.points, mesh_wp.indices)
    assert np.array_equal(mesh.boundary_edges.numpy(), boundary_edges_ref.numpy())

    boundary_vertex_indices_ref = od.boundary.boundary_vertex_indices(
        mesh_wp.points, mesh_wp.indices
    )
    assert np.array_equal(mesh.boundary_vertex_indices.numpy(), boundary_vertex_indices_ref.numpy())

    if mesh_name == "sphere_irregular":
        assert mesh.boundary_loops == []
        assert mesh.boundary_vertex_indices.shape == (0,)
    else:
        assert len(mesh.boundary_loops) > 0


@pytest.mark.parametrize("mesh_name", BOUNDARY_MESHES)
@pytest.mark.parity("mesh_boundary_loops", "trimesh")
def test_boundary_loops_matches_trimesh_outline(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B: the cached property against ``Trimesh.outline()``, the property trimesh caches.

    The container-level twin of
    [`tests.test_boundary.test_boundary_loops_matches_trimesh_outline`][], and it exists separately
    because ``benchmarks/test_mesh.py`` times the two as separate groups -- the free function on the
    ``loops`` axis, this one warm against cold. Both named transforms live in
    [`tests.comparisons.trimesh_outline_loops`][]: the entities index the mesh's own vertex array,
    and a closed entity repeats its first point as its last.

    The loop *set* is the claim, not the order: ordito ranks loops by length and trimesh by
    traversal, and neither fixes a starting point within a loop.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)

    loops_tm = trimesh_outline_loops(mesh_tm)
    assert len(loops_tm) > 0  # non-vacuous: these fixtures have rims
    assert_same_loop_set([loop.numpy() for loop in mesh.boundary_loops], loops_tm)


# ---------------------------------------------------------------------------
# predicates
# ---------------------------------------------------------------------------


@pytest.fixture
def half_flipped_sphere(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> tuple[tm.Trimesh, wp.Mesh]:
    """Reverse every other ``sphere_irregular`` face: orientable, but not consistently wound."""
    mesh_tm, mesh_wp = sphere_irregular
    faces_np = np.array(mesh_tm.faces)
    faces_np[::2] = faces_np[::2, ::-1]
    flipped_tm = tm.Trimesh(mesh_tm.vertices, faces_np, process=False)
    return flipped_tm, trimesh_to_warp(flipped_tm, mesh_wp.device)


# Each fixture with whether it is consistently wound: the open and closed defaults are, the two
# non-orientable surfaces cannot be, and ``half_flipped_sphere`` is wound against itself.
_PREDICATE_MESHES = [
    *((name, True) for name in MESHES),
    ("boy_surface", False),
    ("mobius", False),
    ("half_flipped_sphere", False),
]


@pytest.mark.parametrize(("mesh_name", "consistent"), _PREDICATE_MESHES)
@pytest.mark.parity("mesh_is_winding_consistent", "trimesh")
def test_predicates_match_trimesh(
    request: pytest.FixtureRequest, mesh_name: str, consistent: bool
) -> None:
    """
    Class A on an integer and two booleans, parametrized over inputs giving *both* answers.

    ``euler_characteristic`` is ``V - E + F`` against ``Trimesh.euler_number``, exactly: 2 on the
    closed orientable meshes, 0 on ``half_torus`` and ``mobius``, 1 on ``hemisphere`` and
    ``boy_surface``. ``is_winding_consistent`` and ``is_volume`` (the conjunction trimesh calls
    ``is_volume``) answer ``True`` on the closed orientable fixtures; the open fixtures, the
    non-orientable ones and ``half_flipped_sphere`` supply the ``False`` branches. A predicate
    asserted on one branch only tests one case, so the expected answers are asserted too. The
    characteristic is asserted twice: from a cold cache, and after ``edges_unique`` is cached, when
    it counts the cached edges instead of calling the free function.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    assert mesh.euler_characteristic == int(mesh_tm.euler_number)
    warm = od.Trimesh.from_warp_mesh(mesh_wp)
    _ = warm.edges_unique
    assert warm.euler_characteristic == int(mesh_tm.euler_number)
    assert mesh.is_winding_consistent == bool(mesh_tm.is_winding_consistent)
    assert mesh.is_volume == bool(mesh_tm.is_volume)

    assert bool(mesh_tm.is_winding_consistent) == consistent
    assert bool(mesh_tm.is_volume) == (consistent and bool(mesh_tm.is_watertight))


@pytest.mark.parametrize("mesh_name", [*MESHES, "bohemian_dome"])
@pytest.mark.parity("mesh_is_watertight", "trimesh")
def test_is_watertight_decomposes_into_trimesh_clause(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B: ``Trimesh.is_watertight`` is exactly one of the two conjuncts this property tests.

    The named transform is the conjunction itself. trimesh answers "every edge is shared by exactly
    two faces"; ordito follows Open3D and requires that **and** no self-intersection, so the two
    disagree by construction on a closed surface that passes through itself and comparing them
    directly would look like a bug in ordito. Supplying the missing conjunct makes it an equality:
    ``mesh.is_watertight == mesh_tm.is_watertight and not is_self_intersecting(...)``, measured
    exact on all eight surfaces probed (the four fixtures here plus ``roman``, ``klein``,
    ``cross_cap`` and ``mobius``).

    That is a stronger claim than an implication, and it is the one worth making: an implication
    (ordito ⟹ trimesh) would also pass for a property that always answered ``False``.

    Non-vacuous in both directions on this parametrisation -- ``icosahedron`` and ``cave_cube`` are
    watertight both ways, the two open fixtures fail trimesh's clause, and ``bohemian_dome`` is the
    input that separates the two definitions: trimesh ``True``, ordito ``False``.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)

    edge_manifold_closed_tm = bool(mesh_tm.is_watertight)
    self_intersecting = od.validation.is_self_intersecting(mesh_wp)
    assert mesh.is_watertight == (edge_manifold_closed_tm and not self_intersecting)


@pytest.mark.parametrize("mesh_name", [*MESHES, "boy_surface", "mobius", "bohemian_dome"])
def test_is_watertight_builds_the_bvh_only_when_it_needs_one(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: the cold property against the free function, and what it caches.

    The free function carries the oracle (``test_is_watertight_decomposes_into_trimesh_clause``).
    What this pins is the cold path the ``from_warp_mesh`` tests never reach: a ``Trimesh`` built
    from buffers has no BVH, and builds -- and caches -- `warp_mesh` exactly when the two manifold
    tests pass and the broad phase needs it, which it does on the CPU alone. ``mobius`` and the open
    fixtures stop at the edge test; ``boy_surface`` and ``bohemian_dome`` pass both manifold tests
    and reach the broad phase, so both outcomes of the caching are asserted.
    ``is_self_intersecting`` has the same rule and no manifold test before it.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    reaches_broad_phase = od.validation.is_edge_manifold(
        mesh_wp.indices, allow_boundary_edges=False
    ) and od.validation.is_vertex_manifold(mesh_wp.indices)
    assert mesh.is_watertight == od.validation.is_watertight(mesh_wp.points, mesh_wp.indices)
    needs_bvh = mesh_wp.device.is_cpu
    assert ("warp_mesh" in mesh._cache) == (reaches_broad_phase and needs_bvh)
    assert mesh.is_self_intersecting == od.validation.is_self_intersecting(mesh_wp)
    assert ("warp_mesh" in mesh._cache) == needs_bvh


@pytest.mark.parametrize("mesh_name", CLOSED_MESHES)
def test_is_edge_and_vertex_manifold_closed_meshes(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    assert mesh.is_edge_manifold is True
    assert mesh.is_vertex_manifold is True
    assert mesh.is_self_intersecting is False


@pytest.mark.parametrize("mesh_name", [*MESHES, "fin"])
def test_is_edge_manifold_agrees_with_and_without_cached_mates(
    request: pytest.FixtureRequest, device: str, mesh_name: str
) -> None:
    """
    Ordito against ordito: the property's two paths give one answer.

    A fresh mesh counts its edges; one whose ``halfedge_mates`` are cached reads the verdict off
    them. Both must equal the module function's answer, on the fixtures (manifold) and on a fin
    (an edge with three faces), so both answers occur.
    """
    if mesh_name == "fin":
        vertices_wp = wp.zeros(6, dtype=wp.vec3, device=device)
        faces_wp = wp.array([0, 1, 2, 2, 1, 3, 2, 3, 4, 1, 2, 5], dtype=wp.int32, device=device)
    else:
        _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
        vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    expected = od.validation.is_edge_manifold(faces_wp)
    assert expected is (mesh_name != "fin")

    assert od.Trimesh(vertices_wp, faces_wp).is_edge_manifold is expected
    mesh = od.Trimesh(vertices_wp, faces_wp)
    _ = mesh.halfedge_mates
    assert mesh.is_edge_manifold is expected


@pytest.mark.parametrize("unused", ["interior", "trailing"])
@pytest.mark.parametrize("adjacency_cached", [False, True])
def test_is_vertex_manifold_sized_by_the_vertex_buffer(
    device: str, unused: str, adjacency_cached: bool
) -> None:
    """
    Ordito against ordito: the property, sized by the vertex count, against the inferred bound.

    The free function carries the oracle. The property hands it the vertex buffer's length, which
    the contract says sizes the tables without changing the answer: an unreferenced vertex below
    ``max(faces)`` is still non-manifold, and one past it is still not considered.
    """
    vertices_np, faces_np = od.creation.box(device="cpu")
    vertices_np, faces_np = vertices_np.numpy(), faces_np.numpy()
    extra = vertices_np.mean(axis=0, keepdims=True)
    if unused == "interior":
        vertices_np = np.vstack([extra, vertices_np])
        faces_np = faces_np + 1
    else:
        vertices_np = np.vstack([vertices_np, extra])
    vertices_wp = points_to_warp(vertices_np, device)
    faces_wp = wp.array(faces_np.astype(np.int32), dtype=wp.int32, device=device)
    mesh = od.Trimesh(vertices_wp, faces_wp)
    if adjacency_cached:
        assert mesh.face_adjacency.shape[0] > 0
    expected = od.validation.is_vertex_manifold(faces_wp)
    assert expected is (unused == "trailing")
    assert mesh.is_vertex_manifold is expected


# ---------------------------------------------------------------------------
# cache mechanics
# ---------------------------------------------------------------------------


def test_cached_properties_are_frozen(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    with pytest.raises(AttributeError):
        mesh.face_normals = mesh.face_normals


def test_invalidate_clears_cache_and_recomputes(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    normals_before = mesh.face_normals
    mesh.invalidate()
    assert mesh._cache == {}
    normals_after = mesh.face_normals
    assert normals_after is not normals_before
    assert np.array_equal(normals_after.numpy(), normals_before.numpy())


def _translated(mesh: od.Trimesh) -> od.Trimesh:
    """Return ``mesh.with_vertices`` over its own vertices moved one unit along ``z``."""
    translated_np = mesh.vertices.numpy() + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return mesh.with_vertices(points_to_warp(translated_np, mesh.device))


@pytest.mark.parametrize("key", sorted(_TOPOLOGY_KEYS))
def test_with_vertices_carries_every_topology_key(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], key: str
) -> None:
    """Each faces-only cached property survives ``with_vertices`` (the ``_TOPOLOGY_KEYS`` rule)."""
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    before = getattr(mesh, key)
    assert key in mesh._cache

    moved = _translated(mesh)

    assert key in moved._cache, f"{key} was recomputed instead of carried forward"
    assert moved._cache[key] is before


def test_with_faces_starts_with_empty_cache(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    _ = mesh.edges

    new_mesh = mesh.with_faces(wp.clone(mesh.faces))
    assert new_mesh._cache == {}
    assert np.array_equal(new_mesh.edges.numpy(), mesh.edges.numpy())


# ---------------------------------------------------------------------------
# attributes
# ---------------------------------------------------------------------------


def _labelled(mesh_wp: wp.Mesh) -> od.Trimesh:
    """
    Wrap ``mesh_wp`` with attributes that name their own sources.

    ``label`` is each vertex's index and ``position`` its position (a float field, interpolated
    where an edit interpolates); ``face_id`` is each face's index. After any edit, the input's
    buffers indexed by the carried labels must reproduce the output, which is the oracle.
    """
    device = mesh_wp.device
    return od.Trimesh(
        mesh_wp.points,
        mesh_wp.indices,
        vertex_attributes={
            "label": od.array.arange(mesh_wp.points.size, device=device),
            "position": mesh_wp.points,
        },
        face_attributes={"face_id": od.array.arange(mesh_wp.indices.size // 3, device=device)},
    )


def _assert_labels_name_sources(mesh: od.Trimesh, carried: od.Trimesh) -> None:
    """Assert ``carried``'s labels name, in ``mesh``, the vertices and faces it holds."""
    label_np = carried.vertex_attributes["label"].numpy()
    face_id_np = carried.face_attributes["face_id"].numpy()
    assert np.array_equal(mesh.vertices.numpy()[label_np], carried.vertices.numpy())
    assert np.array_equal(
        mesh.faces.numpy().reshape(-1, 3)[face_id_np],
        label_np[carried.faces.numpy().reshape(-1, 3)],
    )
    assert np.array_equal(carried.vertex_attributes["position"].numpy(), carried.vertices.numpy())


@pytest.mark.parametrize("selector", ["mask", "index"])
def test_submesh_carries_attributes(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], selector: str
) -> None:
    """
    Not a library comparison: trimesh's ``submesh`` drops ``vertex_attributes``.

    Each kept vertex and face keeps its own attribute values, so the source labels index the input
    buffers onto the output's; a shuffled carry fails the face assert, a dropped one the key test.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = _labelled(mesh_wp)
    keep_np = np.zeros(mesh.n_faces, dtype=bool)
    keep_np[::3] = True
    selection = (
        wp.array(keep_np, dtype=wp.bool, device=mesh.device)
        if selector == "mask"
        else wp.array(np.flatnonzero(keep_np).astype(np.int32), dtype=wp.int32, device=mesh.device)
    )

    piece = mesh.submesh(selection)
    assert piece.n_faces == keep_np.sum() < mesh.n_faces
    assert np.array_equal(piece.face_attributes["face_id"].numpy(), np.flatnonzero(keep_np))
    _assert_labels_name_sources(mesh, piece)


def test_split_and_add_carry_attributes(three_spheres: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: each body keeps its share of the attributes, and ``+`` joins them.

    The bodies' labels together cover every input vertex once; rejoined, the attributes are the
    bodies' in order and still name their sources. A key only one operand carries is dropped.
    """
    _mesh_tm, mesh_wp = three_spheres
    mesh = _labelled(mesh_wp)

    bodies = mesh.split()
    assert len(bodies) == 3
    for body in bodies:
        _assert_labels_name_sources(mesh, body)
    labels_np = np.concatenate([body.vertex_attributes["label"].numpy() for body in bodies])
    assert np.array_equal(np.sort(labels_np), np.arange(mesh.n_vertices))

    rejoined = bodies[0] + bodies[1] + bodies[2]
    _assert_labels_name_sources(mesh, rejoined)
    unlabelled = bodies[0].with_attributes(face_attributes={"face_id": None})
    assert set((unlabelled + bodies[1]).face_attributes) == set()
    assert set((unlabelled + bodies[1]).vertex_attributes) == {"label", "position"}


def test_with_edit_carries_attributes_through_a_subdivision(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: the attributes follow the edit's ``Provenance``.

    A float attribute is interpolated with the subdivision's own weights, so the carried positions
    are the output vertices (to rounding); a label is copied from each new vertex's representative,
    so the original vertices keep theirs; every child face keeps its parent's id.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = _labelled(mesh_wp)

    finer = mesh.with_edit(*od.remesh.subdivide(mesh.vertices, mesh.faces, return_provenance=True))
    assert finer.n_faces == 4 * mesh.n_faces
    assert np.allclose(
        finer.vertex_attributes["position"].numpy(), finer.vertices.numpy(), rtol=1e-5, atol=1e-6
    )
    labels_np = finer.vertex_attributes["label"].numpy()
    assert np.array_equal(labels_np[: mesh.n_vertices], np.arange(mesh.n_vertices))
    assert np.array_equal(
        np.bincount(finer.face_attributes["face_id"].numpy()), np.full(mesh.n_faces, 4)
    )


def test_attributes_ride_along_unchanged(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a parity assert: the methods that keep the numbering hand the attributes on as they are.

    ``transform``, ``invert`` and ``with_vertices`` keep both tables (the same arrays);
    ``with_faces`` keeps the vertex table and drops the face one; ``copy`` copies both.
    ``with_attributes`` sets and removes entries and shares the cache, but not the solvers.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = _labelled(mesh_wp)
    label = mesh.vertex_attributes["label"]
    face_id = mesh.face_attributes["face_id"]

    for derived in (
        mesh.transform(od.transform.translation_matrix((1.0, 0.0, 0.0))),
        mesh.invert(),
        mesh.with_vertices(mesh.vertices),
    ):
        assert derived.vertex_attributes["label"] is label
        assert derived.face_attributes["face_id"] is face_id
    refaced = mesh.with_faces(mesh.faces)
    assert refaced.vertex_attributes["label"] is label
    assert len(refaced.face_attributes) == 0

    duplicate = mesh.copy()
    assert duplicate.vertex_attributes["label"].ptr != label.ptr
    assert np.array_equal(duplicate.vertex_attributes["label"].numpy(), label.numpy())

    normals = mesh.face_normals
    _ = mesh.heat_solver()
    updated = mesh.with_attributes(
        vertex_attributes={"label": None, "mask": wp.ones(mesh.n_vertices, wp.bool, mesh.device)}
    )
    assert set(updated.vertex_attributes) == {"position", "mask"}
    assert updated.face_normals is normals
    assert "_heat_solvers" not in updated._cache
    with pytest.raises(TypeError):
        cast("dict[str, object]", updated.vertex_attributes)["label"] = label


def test_repr_lists_attributes_and_cache(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """Not a parity assert: ``repr`` names the sizes, device, attributes and cached values."""
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = _labelled(mesh_wp)
    _ = mesh.edges

    lines = repr(mesh).splitlines()
    assert lines[0] == f"Trimesh({mesh.n_vertices} vertices, {mesh.n_faces} faces, {mesh.device})"
    assert [line.strip() for line in lines[1:]] == [
        "vertex attribute 'label': int32",
        "vertex attribute 'position': vec3f",
        "face attribute 'face_id': int32",
        "cached: edges",
    ]


def _painted(mesh_wp: wp.Mesh) -> od.Trimesh:
    """
    Wrap ``mesh_wp`` with visuals that are affine in the positions, so an edit's output names them.

    Each vertex colour is ``(x, y, z, 1)`` and each UV ``(x, y)`` of its position, and each face is
    coloured by its index, so wherever an edit interpolates a vertex between others the carried
    visuals must equal the same functions of the output positions.
    """
    device = mesh_wp.device
    points_np = mesh_wp.points.numpy()
    n_faces = mesh_wp.indices.size // 3
    colors_np = np.column_stack([points_np, np.ones(len(points_np))]).astype(np.float32)
    face_colors_np = np.zeros((n_faces, 4), dtype=np.float32)
    face_colors_np[:, 0] = np.arange(n_faces)
    return od.Trimesh(
        mesh_wp.points,
        mesh_wp.indices,
        vertex_attributes={
            "color": wp.array(colors_np, dtype=wp.vec4, device=device),
            "uv": wp.array(points_np[:, :2], dtype=wp.vec2, device=device),
        },
        face_attributes={"color": wp.array(face_colors_np, dtype=wp.vec4, device=device)},
    )


def _material(device: wp.DeviceLike, name: str = "material") -> od.texture.Material:
    """Return a two-by-two texture of random RGBA texels."""
    texels_np = np.random.default_rng(0).random((2, 2, 4), dtype=np.float32)
    image_wp = wp.array(texels_np, dtype=wp.float32, device=device)
    return od.texture.Material(image=odt.as_array3d(image_wp, wp.float32), name=name)


def test_visuals_read_the_reserved_attributes(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: ``vertex_colors``, ``face_colors`` and ``uv`` read their attributes.

    trimesh synthesizes a grey for a mesh with no colours; ordito reads ``None``. Each reserved name
    takes one dtype in either table, so a ``vec3`` colour or a ``vec3`` UV is refused at
    construction rather than read back under the wrong type.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    bare = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    assert (bare.vertex_colors, bare.face_colors, bare.uv, bare.material) == (
        None,
        None,
        None,
        None,
    )

    painted = _painted(mesh_wp)
    assert painted.vertex_colors is painted.vertex_attributes["color"]
    assert painted.face_colors is painted.face_attributes["color"]
    assert painted.uv is painted.vertex_attributes["uv"]

    device = mesh_wp.device
    n_vertices, n_faces = bare.n_vertices, bare.n_faces
    with pytest.raises(TypeError, match="'color' must be vec4f, got vec3f"):
        bare.with_attributes(vertex_attributes={"color": mesh_wp.points})
    with pytest.raises(TypeError, match="'uv' must be vec2f, got vec3f"):
        bare.with_attributes(vertex_attributes={"uv": mesh_wp.points})
    with pytest.raises(TypeError, match="face attribute 'color' must be vec4f"):
        bare.with_attributes(
            face_attributes={"color": wp.zeros(n_faces, dtype=wp.vec3, device=device)}
        )
    with pytest.raises(TypeError, match="material must be an ordito Material"):
        od.Trimesh(mesh_wp.points, mesh_wp.indices, material=cast("Any", "texture.png"))
    assert (
        bare.with_attributes(
            vertex_attributes={"color": wp.zeros(n_vertices, dtype=wp.vec4, device=device)}
        ).vertex_colors
        is not None
    )


def test_visuals_blend_through_a_subdivision(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: colours and UVs interpolate where the edit interpolates positions.

    trimesh's ``subdivide`` drops vertex colours (its output reads the default grey), so there is
    no reference. The visuals are affine in the positions (``_painted``), so each midpoint's colour
    and UV must be the same function of its position: copied from one endpoint, as the earlier
    byte colours were, they miss by half an edge. Each child face keeps its parent's colour.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    painted = _painted(mesh_wp)
    finer = painted.with_edit(
        *od.remesh.subdivide(painted.vertices, painted.faces, return_provenance=True)
    )
    vertices_np = finer.vertices.numpy()
    assert finer.vertex_colors is not None
    assert finer.uv is not None
    assert finer.face_colors is not None
    expected_np = np.column_stack([vertices_np, np.ones(len(vertices_np))])
    assert np.allclose(finer.vertex_colors.numpy(), expected_np, rtol=1e-5, atol=1e-6)
    assert np.allclose(finer.uv.numpy(), vertices_np[:, :2], rtol=1e-5, atol=1e-6)
    assert np.array_equal(
        np.bincount(finer.face_colors.numpy()[:, 0].astype(np.int64)), np.full(painted.n_faces, 4)
    )


def test_material_rides_along(three_spheres: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: every method returning a mesh keeps its material, and ``+`` checks it.

    The same object comes back from the methods that alias (equality is identity), with or without
    attributes to carry, and ``copy`` returns a new one on a copy of the image. ``+`` keeps a
    material both operands share; given two, it cannot texture both through one image, so it
    warns and keeps the UVs.
    """
    _mesh_tm, mesh_wp = three_spheres
    device = mesh_wp.device
    material = _material(device)
    plain = od.Trimesh(mesh_wp.points, mesh_wp.indices, material=material)
    painted = _painted(mesh_wp).with_material(material)
    keep_wp = wp.array(np.arange(0, plain.n_faces, 2, dtype=np.int32), device=device)

    for mesh in (plain, painted):
        derived = [
            mesh.transform(od.transform.translation_matrix((1.0, 0.0, 0.0))),
            mesh.invert(),
            mesh.with_vertices(mesh.vertices),
            mesh.with_faces(mesh.faces),
            mesh.with_attributes(vertex_attributes={"extra": mesh.vertices}),
            mesh.with_edit(*od.remesh.subdivide(mesh.vertices, mesh.faces, return_provenance=True)),
            mesh.submesh(keep_wp),
            *mesh.split(),
        ]
        assert all(result.material is material for result in derived)
        duplicate = mesh.copy().material
        assert duplicate is not None
        assert duplicate.image is not None
        assert material.image is not None
        assert duplicate is not material
        assert duplicate.image.ptr != material.image.ptr
        assert np.array_equal(duplicate.image.numpy(), material.image.numpy())
    assert painted.with_material(None).material is None
    assert "    material 'material': 2x2 image" in repr(painted).splitlines()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert (painted + painted).material is material
    other = painted.with_material(_material(device, "other"))
    with pytest.warns(UserWarning, match="different materials"):
        joined = painted + other
    assert joined.material is None
    assert joined.uv is not None
    assert joined.uv.size == 2 * painted.n_vertices
    with pytest.warns(UserWarning, match="different materials"):
        assert (painted + painted.with_material(None)).material is None


def test_to_color_reads_the_material_at_the_uvs(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: ``to_color`` is ``texture.material_colors`` at ``uv`` as vertex colours.

    The sampler itself is compared with trimesh in ``tests/test_texture.py`` (Class A); this pins
    the method to it, keeping the UVs, the material and the cache, and its refusal without either.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    painted = _painted(mesh_wp).with_material(_material(mesh_wp.device))
    normals = painted.face_normals
    colored = painted.to_color()
    assert painted.uv is not None
    assert painted.material is not None
    expected_wp = od.texture.material_colors(painted.material, painted.uv)
    assert colored.vertex_colors is not None
    assert np.array_equal(colored.vertex_colors.numpy(), expected_wp.numpy())
    assert np.ptp(colored.vertex_colors.numpy()[:, 0]) > 1e-3
    assert colored.uv is painted.uv
    assert colored.material is painted.material
    assert colored.face_normals is normals
    with pytest.raises(ValueError, match="both a material and UVs"):
        painted.with_material(None).to_color()
    with pytest.raises(ValueError, match="both a material and UVs"):
        painted.with_attributes(vertex_attributes={"uv": None}).to_color()


def test_vertex_face_adjacency_cached_off_is_rebuilt_ascending_once_on(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: the cached incidence follows the deterministic setting it is read under.

    The function's own rows are compared with igl in ``tests/test_adjacency.py``. Here: a value
    cached with the setting off is replaced on the first read with it on, by ascending rows, and
    that one then serves both settings and survives ``with_vertices`` without a rebuild.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    with od.config.deterministic(False):
        arrival = mesh.vertex_face_adjacency
        assert mesh.vertex_face_adjacency is arrival
    with od.config.deterministic(True):
        ascending = mesh.vertex_face_adjacency
        assert ascending is not arrival
        assert mesh.vertex_face_adjacency is ascending
        moved = _translated(mesh)
        assert moved.vertex_face_adjacency is ascending
    with od.config.deterministic(False):
        assert mesh.vertex_face_adjacency is ascending

    vertex_faces_np, offsets_np = ascending[0].numpy(), ascending[1].numpy()
    assert np.array_equal(offsets_np, arrival[1].numpy())
    for start, stop in itertools.pairwise(offsets_np):
        assert np.all(np.diff(vertex_faces_np[start:stop]) > 0)


def test_warp_mesh_supports_ray_queries(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A: rays against the BVH ``warp_mesh`` builds, matching ``trimesh``'s ray queries.

    The mesh is built from buffers, so ``warp_mesh`` is a BVH of its own rather than the fixture's.
    Non-vacuity: the rays are chosen to give both answers (down through the centre hits, up from
    above and down beside the mesh miss).
    """
    mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    center_np = mesh_tm.bounds.mean(axis=0)
    origins_np = center_np + np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 3.0], [5.0, 5.0, 3.0]])
    directions_np = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])

    hits_wp = od.ray.intersects_any(
        mesh.warp_mesh,
        points_to_warp(origins_np, mesh.device),
        points_to_warp(directions_np, mesh.device),
    ).numpy()
    hits_tm = mesh_tm.ray.intersects_any(origins_np, directions_np)
    assert mesh.warp_mesh is not mesh_wp
    assert np.array_equal(hits_wp, hits_tm)
    assert np.array_equal(hits_tm, [True, False, False])


@pytest.mark.parity("reverse_winding", "trimesh")
def test_invert_matches_trimesh(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A: ``Trimesh.invert`` against ``trimesh.Trimesh.invert``, face buffer for face buffer.

    Comparable elementwise rather than up to a rotation of each row because both reverse with
    ``np.fliplr``'s convention -- ``(a, b, c) -> (c, b, a)``. Vertices must be untouched on both
    sides, which is what separates this from a mirroring transform. Not a library comparison, the
    last assert: inverting twice returns the original face buffer, the property that defines the
    operation.
    """
    mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    inverted = mesh.invert()

    flipped_tm = mesh_tm.copy()
    flipped_tm.invert()
    assert np.array_equal(inverted.faces.numpy().reshape(-1, 3), flipped_tm.faces)
    assert np.array_equal(inverted.vertices.numpy(), mesh.vertices.numpy())
    # non-vacuity: a no-op `invert` would pass the vertex assert and fail this one
    assert not np.array_equal(inverted.faces.numpy(), mesh.faces.numpy())
    # The involution excludes a cyclic rotation standing in for a reversal, which would agree on
    # normals and volume and never return to the original face buffer.
    assert np.array_equal(inverted.invert().faces.numpy(), mesh.faces.numpy())


@pytest.mark.parametrize("mesh_name", MESHES)
def test_invert_carried_cache_matches_recomputation(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: every entry ``invert`` carries equals recomputing it from scratch.

    The same gate as ``test_carried_cache_matches_recomputation``, for the winding flip. The
    oracle is the uncached ``od.Trimesh(vertices, reversed_faces)``.

    Non-vacuity: the carried set is asserted non-empty and to include the assembled ``cotmatrix``,
    which is the one worth carrying; and the run spans a closed and an open mesh, because
    ``laplacian_operator``, ``oriented_boundary_edges`` and ``boundary_loops`` survive a flip on a
    closed mesh and fail on an open one.

    Not a parity assert, the other half: a flip drops the same orientation-dependent caches a
    mirroring transform does, asserted after checking the fixture populated them.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = populate_cache(od.Trimesh.from_warp_mesh(mesh_wp))
    inverted = mesh.invert()

    assert _ORIENTATION_DEPENDENT_KEYS & set(mesh._cache), "fixture did not populate them"
    assert not (_ORIENTATION_DEPENDENT_KEYS & set(inverted._cache))
    assert inverted._cache
    assert "cotmatrix" in inverted._cache
    reference = od.Trimesh(inverted.vertices, inverted.faces)
    for key, carried in inverted._cache.items():
        if key in SET_VALUED_CACHE_KEYS:
            assert csr_row_sets(
                cast("tuple[wp.array[wp.int32], wp.array[wp.int32]]", carried)
            ) == csr_row_sets(getattr(reference, key)), (
                f"invert carried a stale {key} on {mesh_name}"
            )
            continue
        for got, expected in zip(
            comparable_arrays(carried), comparable_arrays(getattr(reference, key)), strict=True
        ):
            assert np.allclose(got, expected, rtol=1e-4, atol=1e-4), (
                f"invert carried a stale {key} on {mesh_name}"
            )


# ---------------------------------------------------------------------------
# precomputed arguments: the cache feeding the free functions
# ---------------------------------------------------------------------------


# Every cached property that reads vertex *positions* and so must not survive ``with_vertices``.
# The topology-only half is ``_TOPOLOGY_KEYS`` and is covered by the parametrized test above; this
# is the other side of the same rule, and it exists because the operator group below is the easiest
# place to get it wrong -- an operator is assembled from the connectivity *and* the geometry.
_GEOMETRY_KEYS = (
    "face_normals",
    "warp_mesh",
    "bounds",
    "enclosing_diagonal",
    "cotmatrix_entries",
    "cotmatrix",
    "mass_matrix_entries",
    "volume",
    "center_mass",
    "moment_inertia",
    "extents",
    "triangles_center",
    "face_adjacency_projections",
    "face_adjacency_convex",
    # `face_adjacency_angles` reads `face_normals`, so it is position-dependent too.
    "face_adjacency_angles",
    # `laplacian_operator` is deliberately absent: it weights every 1-ring neighbour equally, so it
    # reads `faces` and never the positions -- measured bit-identical across a *scrambled* vertex
    # buffer on a closed and an open mesh. It lives in `_TOPOLOGY_KEYS`, and the parametrization
    # over that set below is what covers it.
    "vertex_tangent_frames",
    "heat_operators",
    "vector_heat_operators",
)


@pytest.mark.parametrize("key", _GEOMETRY_KEYS)
def test_with_vertices_drops_every_position_dependent_cache(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], key: str
) -> None:
    """Each position-dependent cached property is dropped by ``with_vertices``, not carried."""
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    assert getattr(mesh, key) is not None
    assert key in mesh._cache

    moved = _translated(mesh)
    assert key not in moved._cache


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_with_vertices_refit_hands_its_tree_on(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A against ``trimesh.proximity.closest_point``: the refitted tree answers the moved mesh.

    The mesh is bent (each vertex lifted by a tenth of the diagonal times a sine of its ``x``), a
    deformation that changes every bound of the tree, and the closest-point distances from points
    scattered about the bent surface are compared with trimesh's on the bent mesh; then with
    trimesh's on the original, through the tree the original mesh builds again once it has handed
    its own on. The distances spread over more than a hundredth of the diagonal on both meshes, so
    neither comparison is constant. A mesh that never built a tree hands nothing on.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    tree = mesh.warp_mesh
    vertices_np = mesh_tm.vertices
    diagonal = float(np.linalg.norm(np.ptp(vertices_np, axis=0)))
    bent_np = vertices_np.copy()
    bent_np[:, 2] += 0.1 * diagonal * np.sin(3.0 * np.pi * vertices_np[:, 0] / diagonal)
    bent_tm = tm.Trimesh(bent_np, mesh_tm.faces, process=False)
    rng = np.random.default_rng(41)

    moved = mesh.with_vertices(points_to_warp(bent_np, mesh.device), refit=True)
    assert moved.warp_mesh is tree
    assert mesh.warp_mesh is not tree

    for current, reference_tm in ((moved, bent_tm), (mesh, mesh_tm)):
        queries_np = reference_tm.sample(500, seed=41) + rng.normal(
            scale=0.03 * diagonal, size=(500, 3)
        )
        distances_tm = tm.proximity.closest_point(reference_tm, queries_np)[1]
        assert np.ptp(distances_tm) > 0.01 * diagonal
        _, distances_wp, _ = od.proximity.closest_point_on_mesh(
            current.vertices,
            current.faces,
            points_to_warp(queries_np, mesh.device),
            mesh=current.warp_mesh,
        )
        assert np.allclose(distances_wp.numpy(), distances_tm, rtol=1e-5, atol=1e-5)

    untouched = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    assert "warp_mesh" not in untouched.with_vertices(mesh_wp.points, refit=True)._cache


def test_with_vertices_requires_the_mesh_device(device: str) -> None:
    """Not a library comparison: the device guard, reachable only where two devices exist."""
    if not wp.get_device(device).is_cuda:
        pytest.skip("the CPU device has no second device to mix in")
    mesh = od.Trimesh(*od.creation.box(device=device))
    with pytest.raises(RuntimeError):
        mesh.with_vertices(points_to_warp(mesh.vertices.numpy(), "cpu"), refit=True)


@pytest.mark.parametrize(
    ("name", "dependencies"),
    [
        ("face_normals", ("face_areas",)),
        ("center_mass", ("moment_inertia",)),
        ("moment_inertia", ("center_mass",)),
        ("edges_unique", ("edges_unique_inverse",)),
        ("face_adjacency", ("face_adjacency_edges",)),
        ("enclosing_diagonal", ("bounds",)),
        ("vertex_one_rings", ("halfedge_twins",)),
        ("cotmatrix", ("cotmatrix_entries",)),
        ("mass_matrix_entries", ("face_areas",)),
        ("vertex_tangent_frames", ("vertex_normals", "vertex_one_rings", "halfedge_twins")),
        ("heat_operators", ("cotmatrix_entries",)),
        ("vector_heat_operators", ("heat_operators", "vertex_tangent_frames")),
    ],
)
def test_cached_property_reuses_its_dependencies(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], name: str, dependencies: tuple[str, ...]
) -> None:
    """
    A composed property is assembled *through* the cache, so its parts land in it too.

    Not a parity assert: it is the class's own contract. It is worth a test rather than a comment
    because each of these properties would compute the identical answer while rebuilding its parts
    privately, and nothing about the returned value would show the difference -- only the cache
    does. The first five rows are by-products: one call computes both, so reading either caches
    the other. A second read returns the cached object itself, for the property and its parts.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    value = getattr(mesh, name)
    assert value is not None
    for dependency in dependencies:
        assert dependency in mesh._cache, f"{name} rebuilt {dependency} instead of caching it"
        assert getattr(mesh, dependency) is mesh._cache[dependency]
    assert getattr(mesh, name) is value


def test_heat_bundles_share_the_cached_pattern_and_rings(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a parity assert: one mesh's operators sort once and build no rings of their own.

    ``test_heat_operators_reuse_prebuilt_parts`` pins the values a reused part gives; this counts
    the key sorts ``mesh_operator_pattern`` runs through ``ordito.array.csr_from_keys`` (its one
    call site of the radix sort; the transport angles sort halfedges of their own on the CPU,
    which a count of every sort would mix in) and the ``vertex_one_rings`` builds the vector
    bundles' connection would make. The scalar bundle sorts once; the vector bundle, ``cotmatrix``
    and a ``HeatSolver`` at another diffusion time then sort nothing, and the connection walks the
    rings the tangent frames cached, giving the function-level system byte for byte.
    ``with_vertices`` keeps the pattern, while ``invert`` and ``with_faces`` -- a new face buffer
    -- each sort a new one. The vector bundle's scalar and frame fields *are* the sibling
    properties, not equal copies: ``log_map``'s radius is asserted to be the ``heat_geodesic``
    distance, and two bundles at two diffusion times would split that into two numbers.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    _ = mesh.vertex_tangent_frames
    calls: list[str] = []

    def counting(name: str, real: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            return real(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(od.array, "csr_from_keys", counting("sort", od.array.csr_from_keys))
    monkeypatch.setattr(
        od.tangent_space, "vertex_one_rings", counting("rings", od.tangent_space.vertex_one_rings)
    )

    scalar = mesh.heat_operators
    assert calls == ["sort"]
    vector_system, shared_scalar, frames, _preconditioner = mesh.vector_heat_operators
    solver_system = mesh.heat_solver(t=0.01).vector_operators[0]
    _ = mesh.cotmatrix
    assert calls == ["sort"]
    assert shared_scalar is scalar
    assert frames is mesh.vertex_tangent_frames
    assert int(vector_system.nrow) == mesh.n_vertices
    pattern = mesh.mesh_operator_pattern
    assert vector_system.offsets is pattern.offsets
    assert scalar[0].offsets is pattern.offsets
    assert mesh.cotmatrix.offsets is pattern.offsets

    assert mesh.with_vertices(mesh.vertices).mesh_operator_pattern is pattern
    assert calls == ["sort"]
    flipped = mesh.invert().mesh_operator_pattern
    refaced = mesh.with_faces(wp.clone(mesh.faces)).mesh_operator_pattern
    assert calls == ["sort"] * 3
    assert flipped is not pattern
    assert refaced is not pattern

    monkeypatch.undo()
    reference = od.heat.vector_heat_operators(mesh.vertices, mesh.faces)[0]
    reference_t = od.heat.vector_heat_operators(mesh.vertices, mesh.faces, 0.01)[0]
    # ``values`` is sized by the pattern's column capacity; the entries are the leading
    # ``offsets[nrow]`` and the tail is never written.
    for built, expected in ((vector_system, reference), (solver_system, reference_t)):
        n_entries = int(expected.offsets.numpy()[-1])
        assert np.array_equal(built.offsets.numpy(), expected.offsets.numpy())
        assert np.array_equal(built.values.numpy()[:n_entries], expected.values.numpy()[:n_entries])


# One id per entry of the table below, module-level so the parametrization is visible without
# building a mesh; the test asserts the two stay in step.
_PRECOMPUTED_ARGUMENT_IDS = (
    "seams.cut_along_edges(twins=)",
    "seams.uv_seam_edges(twins=)",
    "repair.flatten_degree3_vertices(rings=)",
    "energies.hessian_energy(vertex_faces=)",
    "smoothing.equalize_triangle_areas(vertex_faces=)",
    "smoothing.smooth_region_boundary(vertex_faces=)",
    "smoothing.filter_normals(face_normals=)",
    "smoothing.filter_mut_dif_laplacian(face_normals=)",
    "laplacian.mass_matrix_entries(face_areas=)",
    "laplacian.mass_matrix(face_areas=)",
    "triangles.corner_normals(face_normals=)",
    "curvature.principal_curvature(face_normals=)",
    "validation.face_defective_mask(face_normals=)",
    "proximity.normals_at_closest_faces(face_normals=)",
    "heat.distance.heat_operators(cot_entries=)",
    "heat.vector.vector_heat_operators(scalar_operators=)",
)


def _precomputed_argument_cases(
    mesh: od.Trimesh,
) -> dict[str, tuple[Callable[[], object], Callable[[], object]]]:
    """
    ``id -> (rebuild-it-yourself call, fed-from-the-cache call)`` per precomputed argument.

    One table here rather than a pin in each wrapper's own test file, because the claim is about the
    *pairing* -- that a given cached property is the right thing to hand a given keyword -- and not
    about any wrapper's behaviour, which its own module's tests cover. A wrong pairing is otherwise
    silent: every one of these arguments is a buffer of the right shape and dtype whichever mesh
    quantity it came from.
    """
    vertices_wp, faces_wp = mesh.vertices, mesh.faces
    device = mesh.device
    creases_wp = od.seams.crease_edges(vertices_wp, faces_wp, angle=0.0)
    corner_uv_np = mesh.vertices.numpy()[faces_wp.numpy()][:, :2]
    texcoords_wp = points_to_warp_uv(corner_uv_np, str(device))
    centroids_np = od.triangles.face_centroids(vertices_wp, faces_wp).numpy()
    region_wp = wp.array(centroids_np[:, 2] > 0.0, dtype=wp.bool, device=device)
    queries_wp = points_to_warp(
        np.array([[0.4, 0.4, 0.4], [1.5, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32), str(device)
    )

    return {
        "seams.cut_along_edges(twins=)": (
            lambda: od.seams.cut_along_edges(vertices_wp, faces_wp, creases_wp),
            lambda: od.seams.cut_along_edges(
                vertices_wp, faces_wp, creases_wp, twins=mesh.halfedge_twins
            ),
        ),
        "seams.uv_seam_edges(twins=)": (
            lambda: od.seams.uv_seam_edges(faces_wp, texcoords_wp),
            lambda: od.seams.uv_seam_edges(faces_wp, texcoords_wp, twins=mesh.halfedge_twins),
        ),
        "repair.flatten_degree3_vertices(rings=)": (
            lambda: od.repair.flatten_degree3_vertices(vertices_wp, faces_wp),
            lambda: od.repair.flatten_degree3_vertices(
                vertices_wp, faces_wp, rings=mesh.vertex_one_rings
            ),
        ),
        "energies.hessian_energy(vertex_faces=)": (
            lambda: od.energies.hessian_energy(vertices_wp, faces_wp),
            lambda: od.energies.hessian_energy(
                vertices_wp, faces_wp, vertex_faces=mesh.vertex_face_adjacency
            ),
        ),
        "smoothing.equalize_triangle_areas(vertex_faces=)": (
            lambda: od.smoothing.equalize_triangle_areas(vertices_wp, faces_wp, iterations=2),
            lambda: od.smoothing.equalize_triangle_areas(
                vertices_wp, faces_wp, iterations=2, vertex_faces=mesh.vertex_face_adjacency
            ),
        ),
        "smoothing.smooth_region_boundary(vertex_faces=)": (
            lambda: od.smoothing.smooth_region_boundary(vertices_wp, faces_wp, region_wp),
            lambda: od.smoothing.smooth_region_boundary(
                vertices_wp, faces_wp, region_wp, vertex_faces=mesh.vertex_face_adjacency
            ),
        ),
        "smoothing.filter_normals(face_normals=)": (
            lambda: od.smoothing.filter_normals(vertices_wp, faces_wp, iterations=3),
            lambda: od.smoothing.filter_normals(
                vertices_wp,
                faces_wp,
                iterations=3,
                face_normals=mesh.face_normals,
                face_areas=mesh.face_areas,
            ),
        ),
        "smoothing.filter_mut_dif_laplacian(face_normals=)": (
            lambda: od.smoothing.filter_mut_dif_laplacian(vertices_wp, faces_wp, iterations=2),
            lambda: od.smoothing.filter_mut_dif_laplacian(
                vertices_wp,
                faces_wp,
                iterations=2,
                face_normals=mesh.face_normals,
                face_areas=mesh.face_areas,
            ),
        ),
        "laplacian.mass_matrix_entries(face_areas=)": (
            lambda: od.laplacian.mass_matrix_entries(vertices_wp, faces_wp),
            lambda: od.laplacian.mass_matrix_entries(
                vertices_wp, faces_wp, face_areas=mesh.face_areas
            ),
        ),
        "laplacian.mass_matrix(face_areas=)": (
            lambda: od.laplacian.mass_matrix(vertices_wp, faces_wp),
            lambda: od.laplacian.mass_matrix(vertices_wp, faces_wp, face_areas=mesh.face_areas),
        ),
        "triangles.corner_normals(face_normals=)": (
            lambda: od.triangles.corner_normals(
                vertices_wp, faces_wp, creases_wp, weighting="area"
            ),
            lambda: od.triangles.corner_normals(
                vertices_wp,
                faces_wp,
                creases_wp,
                weighting="area",
                twins=mesh.halfedge_twins,
                face_normals=mesh.face_normals,
                face_areas=mesh.face_areas,
            ),
        ),
        # ``[2:]`` keeps the two curvature *magnitudes* and drops the two directions, which are a
        # gauge on this fixture rather than an answer: every vertex of a sphere is umbilic, so any
        # tangent direction is principal and two identical calls disagree by up to 1.618 (measured)
        # while the magnitudes agree to 3.6e-07.
        "curvature.principal_curvature(face_normals=)": (
            lambda: od.curvature.principal_curvature(vertices_wp, faces_wp, radius=2)[2:],
            lambda: od.curvature.principal_curvature(
                vertices_wp,
                faces_wp,
                radius=2,
                face_normals=mesh.face_normals,
                face_areas=mesh.face_areas,
            )[2:],
        ),
        "validation.face_defective_mask(face_normals=)": (
            lambda: od.validation.face_defective_mask(
                vertices_wp, faces_wp, max_normal_angle=60.0, max_fold_angle=160.0
            ),
            lambda: od.validation.face_defective_mask(
                vertices_wp,
                faces_wp,
                max_normal_angle=60.0,
                max_fold_angle=160.0,
                face_normals=mesh.face_normals,
            ),
        ),
        "proximity.normals_at_closest_faces(face_normals=)": (
            lambda: od.proximity.normals_at_closest_faces(mesh.warp_mesh, queries_wp),
            lambda: od.proximity.normals_at_closest_faces(
                mesh.warp_mesh, queries_wp, face_normals=mesh.face_normals
            ),
        ),
        "heat.distance.heat_operators(cot_entries=)": (
            lambda: od.heat.heat_operators(vertices_wp, faces_wp),
            lambda: od.heat.heat_operators(
                vertices_wp, faces_wp, cot_entries=mesh.cotmatrix_entries
            ),
        ),
        "heat.vector.vector_heat_operators(scalar_operators=)": (
            lambda: od.heat.vector_heat_operators(vertices_wp, faces_wp),
            lambda: od.heat.vector_heat_operators(
                vertices_wp,
                faces_wp,
                scalar_operators=mesh.heat_operators,
                frames=mesh.vertex_tangent_frames,
            ),
        ),
    }


# ``sphere_irregular`` has saddles, so ``filter_mut_dif_laplacian`` warns that its result is
# sensitive to rounding-level changes of the input; both forms of the call run the same
# arithmetic on the same bits, so the equality below holds regardless.
@pytest.mark.filterwarnings("ignore:filter_mut_dif_laplacian:UserWarning")
@pytest.mark.parametrize("name", _PRECOMPUTED_ARGUMENT_IDS)
def test_a_precomputed_argument_does_not_change_the_answer(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], name: str
) -> None:
    """
    Every keyword added for the cache returns what the wrapper would have computed itself.

    Not a parity assert: ordito against ordito, and the *recomputing* call is the one every
    reference comparison in the suite already runs, so it carries the oracle. What this closes is
    the failure mode a precomputed argument introduces and nothing else can see -- the wrapper
    trusting a buffer that is the right shape and the wrong quantity.

    Tolerant rather than exact on the float rows because two of the quantities involved are built
    by atomic scatters (the lumped mass, the vertex normals) and one runs a CG solve, so bit
    equality is not a property of the *unchanged* code either.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mesh = od.Trimesh.from_warp_mesh(mesh_wp)
    cases = _precomputed_argument_cases(mesh)
    # The ids are a module-level tuple so a case added to the table without one (or the reverse)
    # fails here rather than silently going untested.
    assert set(cases) == set(_PRECOMPUTED_ARGUMENT_IDS)
    rebuild, from_cache = cases[name]

    rebuilt = comparable_arrays(rebuild())
    cached = comparable_arrays(from_cache())
    assert rebuilt, f"{name}: nothing comparable came back"
    assert len(rebuilt) == len(cached), name
    for left, right in zip(rebuilt, cached, strict=True):
        if left.dtype.kind == "f":
            assert np.allclose(left, right, rtol=1e-5, atol=1e-5), name
        else:
            assert np.array_equal(left, right), name


def test_mesh_arguments_resolves_both_forms(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: the argument shift ``mesh_arguments`` exists for.

    A `Trimesh` call's positional arguments land one parameter early and are moved back, each
    taken from its own keyword where the caller named it; a ``vertices, faces`` call is passed
    through and wrapped in a new mesh. Every call below is one ``f(mesh, faces, a, b, t, *,
    vertices)`` would receive.
    """
    _, mesh_wp = sphere_irregular
    mesh = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    a, b = object(), object()
    resolve = od.mesh.mesh_arguments
    # f(mesh, a, b): a lands in ``faces``, b in the first argument's slot.
    assert resolve("f", mesh, None, a, (b, None, None), 2) == (mesh, True, (a, b, None))
    # f(mesh, a, b, t=0.5) and f(mesh, a, second=b, t=0.5).
    assert resolve("f", mesh, None, a, (b, None, 0.5), 2) == (mesh, True, (a, b, 0.5))
    assert resolve("f", mesh, None, a, (None, b, 0.5), 2) == (mesh, True, (a, b, 0.5))
    # f(mesh, first=a, second=b): nothing positional, nothing moves.
    assert resolve("f", mesh, None, None, (a, b, None), 2) == (mesh, True, (a, b, None))
    # f(vertices, faces, a, b, 0.5) and f(vertices=..., faces=..., ...).
    for first, vertices in ((mesh_wp.points, None), (None, mesh_wp.points)):
        built, owned, rest = resolve("f", first, vertices, mesh_wp.indices, (a, b, 0.5), 2)
        assert not owned
        assert rest == (a, b, 0.5)
        assert built.vertices.ptr == mesh_wp.points.ptr
    with pytest.raises(TypeError, match="positional"):
        resolve("f", mesh, None, a, (b, 0.5, None), 2)
    with pytest.raises(TypeError, match="not both"):
        resolve("f", mesh, mesh_wp.points, a, (b, None, None), 2)
    with pytest.raises(TypeError, match="vertices and faces"):
        resolve("f", None, None, mesh_wp.indices, (a, b, None), 2)
    with pytest.raises(TypeError, match="vertices given by position and by keyword"):
        resolve("f", mesh_wp.points, mesh_wp.points, mesh_wp.indices, (a, b, None), 2)
