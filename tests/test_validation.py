from __future__ import annotations

import itertools

import igl
import igl.predicates
import numpy as np
import pymeshlab as ml
import pytest
import trimesh as tm
import trimesh.repair as tm_repair
import warp as wp
from meshlib import mrmeshpy as mm

import ordito as od
import ordito.typing as odt
from ordito import _common
from tests.comparisons import lexsort_rows, undirected_edges
from tests.conftest import CLOSED_MESHES, MESHES
from tests.conversions import (
    faces_igl,
    meshlib_bitset_to_numpy,
    numpy_to_meshlib,
    numpy_to_warp,
    pymeshfix_face_remap,
    pymeshfix_intersecting_faces,
    trimesh_to_meshlib,
    trimesh_to_open3d,
    trimesh_to_pymeshfix,
    trimesh_to_pymeshlab,
    trimesh_to_pyvista,
    warp_empty,
)


def _edge_manifold_np(faces_np: np.ndarray, allow_boundary_edges: bool) -> bool:
    """NumPy reference: manifold edge-count check over undirected edges."""
    edges = undirected_edges(faces_np)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if allow_boundary_edges:
        return bool((counts <= 2).all())
    return bool((counts == 2).all())


def _edge_manifold_mask_np(faces_np: np.ndarray, allow_boundary_edges: bool) -> np.ndarray:
    """NumPy reference: per-face flag that all three edges are manifold."""
    edges = undirected_edges(faces_np)
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    edge_ok = counts <= 2 if allow_boundary_edges else counts == 2
    return np.asarray(edge_ok[inverse.reshape(-1)].reshape(-1, 3).all(axis=1))


def _orientable_np(faces_np: np.ndarray) -> bool:
    """NumPy reference: Z2 parity over the face-adjacency graph (BFS with a flip bit)."""
    n_faces = faces_np.shape[0]
    edge_to_faces: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for f, tri in enumerate(faces_np):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            forward = 1 if a < b else 0
            key = (min(a, b), max(a, b))
            edge_to_faces.setdefault(key, []).append((f, forward))

    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(n_faces)]
    for shared in edge_to_faces.values():
        if len(shared) != 2:
            continue
        (f0, d0), (f1, d1) = shared
        flip = 1 if d0 == d1 else 0
        adjacency[f0].append((f1, flip))
        adjacency[f1].append((f0, flip))

    orient = [-1] * n_faces
    for seed in range(n_faces):
        if orient[seed] != -1:
            continue
        orient[seed] = 0
        stack = [seed]
        while stack:
            f = stack.pop()
            for nb, flip in adjacency[f]:
                expected = orient[f] ^ flip
                if orient[nb] == -1:
                    orient[nb] = expected
                    stack.append(nb)
                elif orient[nb] != expected:
                    return False
    return True


_BOWTIE_VERTICES = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
)
"""Two triangles meeting only at vertex 0: edge-manifold, not vertex-manifold."""
_BOWTIE_FACES = np.array([[0, 1, 2], [0, 3, 4]])

_FAN_VERTICES = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
)
"""Three triangles on the edge ``(0, 1)``: the smallest edge-non-manifold input."""
_FAN_FACES = np.array([[0, 1, 2], [0, 3, 1], [0, 1, 4]])


def _flip_half(faces_np: np.ndarray) -> np.ndarray:
    """Reverse every other face: still orientable, no longer consistently wound."""
    flipped_np = np.array(faces_np, copy=True)
    flipped_np[::2] = flipped_np[::2][:, ::-1]
    return flipped_np


def _tangled_boxes() -> tm.Trimesh:
    """
    Two unit boxes, one offset by (0.5, 0.5, 0.5), welded at the crossing.

    The module's one transversal self-intersection fixture -- every closed conftest fixture either
    self-intersects tangentially or not at all -- so the five tests that need a clean crossing all
    built this identically before it was factored out here.
    """
    first_tm = tm.creation.box(extents=[1.0, 1.0, 1.0])
    second_tm = first_tm.copy()
    second_tm.apply_translation([0.5, 0.5, 0.5])
    tangled_tm = tm.util.concatenate([first_tm, second_tm])
    assert isinstance(tangled_tm, tm.Trimesh)
    tangled_tm.merge_vertices()
    return tangled_tm


def _self_intersection_case(kind: str, sphere_offset: float) -> tm.Trimesh:
    """Two tangled boxes, two ``icosphere(2)`` overlapping along ``x``, or one clean sphere."""
    if kind == "boxes":
        return _tangled_boxes()
    if kind == "spheres":
        first_tm = tm.creation.icosphere(subdivisions=2)
        second_tm = tm.creation.icosphere(subdivisions=2)
        second_tm.apply_translation([sphere_offset, 0.0, 0.0])
        mesh_tm = tm.util.concatenate([first_tm, second_tm])
        assert isinstance(mesh_tm, tm.Trimesh)
        return mesh_tm
    return tm.creation.icosphere(subdivisions=2)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("is_vertex_manifold", "pymeshlab")
@pytest.mark.parity("is_watertight", "pymeshlab")
@pytest.mark.parity("is_volume", "pymeshlab")
def test_topological_measures_match_pymeshlab(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B (one report, four predicates): MeshLab reports the topology in a single dict.

    ``get_topological_measures`` returns edge count, boundary-edge count, component count, genus and
    edge-manifoldness together, so a single call checks the whole family at once and -- unlike the
    per-function trimesh and libigl oracles -- checks them *for mutual consistency* as well. That is
    the value here: an inconsistent set (a genus that does not follow from the Euler characteristic,
    say) is a class of bug no single-quantity comparison can see.

    MeshLab reports a genus for open meshes too, so the genus check is written as the full ``chi =
    2C - 2g - L`` identity (components, genus, boundary loops) rather than the closed-surface ``chi
    = 2 - 2g``. That form is what makes it a *joint* constraint tying four independently computed
    quantities together, and it is the one that catches ``cave_cube``: a hollow shell is two
    components, so its Euler characteristic is 4 and the single-component form would be wrong.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    measures_pml = trimesh_to_pymeshlab(mesh_tm).get_topological_measures()

    assert od.validation.is_edge_manifold(mesh_wp.indices, allow_boundary_edges=True) == bool(
        measures_pml["is_mesh_two_manifold"]
    )

    unique_edges_wp, _ = od.edges.edges_unique(mesh_wp.indices)
    assert int(unique_edges_wp.shape[0]) == int(measures_pml["edges_number"])

    boundary_edges_wp = od.boundary.boundary_edges(mesh_wp.points, mesh_wp.indices)
    assert int(boundary_edges_wp.shape[0]) == int(measures_pml["boundary_edges"])

    n_vertices = mesh_wp.points.size
    labels_np = od.graph.connected_component_labels_from_edges(unique_edges_wp, n_vertices).numpy()
    assert len(np.unique(labels_np)) == int(measures_pml["connected_components_number"])

    assert od.validation.is_vertex_manifold(mesh_wp.indices) == (
        int(measures_pml["non_two_manifold_vertices"]) == 0
    )

    # ``is_watertight`` follows Open3D, which is two-manifold + no boundary + no self-intersection.
    # MeshLab's topology report covers the first two; the third needs a second filter, so the
    # composition below is what ``benchmarks/test_validation.py`` times as its pymeshlab row.
    selfx_meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    selfx_meshset_pml.compute_selection_by_self_intersections_per_face()
    n_self_intersecting = int(selfx_meshset_pml.current_mesh().face_selection_array().sum())
    watertight_pml = (
        bool(measures_pml["is_mesh_two_manifold"])
        and int(measures_pml["boundary_edges"]) == 0
        and int(measures_pml["non_two_manifold_vertices"]) == 0
        and n_self_intersecting == 0
    )
    assert od.validation.is_watertight(mesh_wp.points, mesh_wp.indices) == watertight_pml
    # ``is_volume`` adds consistent winding on top, which is true of every fixture here; trimesh
    # judges that conjunct, so no part of the expected verdict is ordito's own.
    assert od.validation.is_volume(mesh_wp.points, mesh_wp.indices) == (
        watertight_pml and bool(mesh_tm.is_winding_consistent)
    )

    n_loops = len(od.boundary.boundary_loops(mesh_wp.points, mesh_wp.indices))
    assert (mesh_name in CLOSED_MESHES) == (n_loops == 0)
    n_components = int(measures_pml["connected_components_number"])
    euler_wp = od.measures.euler_characteristic(mesh_wp.indices)
    assert euler_wp == 2 * n_components - 2 * int(measures_pml["genus"]) - n_loops


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parametrize("allow_boundary_edges", [True, False])
@pytest.mark.parity("is_edge_manifold", "igl", "open3d", "pyvista")
def test_is_edge_manifold_matches_igl_open3d_and_pyvista(
    request: pytest.FixtureRequest, mesh_name: str, allow_boundary_edges: bool
) -> None:
    """
    Class A against each reference at the switch settings it has, plus the NumPy edge count.

    **igl** always allows boundary edges, so ``igl.is_edge_manifold``'s first return is compared at
    ``allow_boundary_edges=True`` only. **Open3D**'s ``is_edge_manifold`` shares ordito's switch
    with identical semantics, so both settings are compared. **VTK**'s ``PolyData.is_manifold`` is
    ``n_open_edges == 0``, and ``n_open_edges`` is ``vtkFeatureEdges`` with boundary **and**
    non-manifold edges on -- so it rejects a boundary edge exactly as ordito's ``False`` setting
    does and there is nothing to compare at ``True``.

    The fixture list spans closed and open meshes, so at ``allow_boundary_edges=False`` both
    answers appear (asserted against the fixture table) rather than the assert riding on a
    constant. Every fixture is edge-manifold with boundary edges allowed: the *non*-manifold
    direction at ``True`` is the three-faces-one-edge fan case below and the non-manifold inputs of
    [`test_edge_manifold_mask`][tests.test_validation.test_edge_manifold_mask].

    The VTK *count* does not map even though the predicate does: on three faces sharing one edge
    ``n_open_edges`` reads 7 where ordito counts 6 boundary edges plus 1 non-manifold edge, which
    is why ``tests/test_boundary.py`` compares against ``extract_feature_edges`` instead. The fan
    case below pins the predicate on that same input.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    manifold_wp = od.validation.is_edge_manifold(
        mesh_wp.indices, allow_boundary_edges=allow_boundary_edges
    )
    manifold_o3d = trimesh_to_open3d(mesh_tm).is_edge_manifold(
        allow_boundary_edges=allow_boundary_edges
    )
    assert manifold_wp == manifold_o3d
    assert manifold_wp == _edge_manifold_np(mesh_tm.faces, allow_boundary_edges)
    if allow_boundary_edges:
        assert manifold_wp == bool(igl.is_edge_manifold(faces_igl(mesh_tm))[0])
        return
    mesh_pv = trimesh_to_pyvista(mesh_tm)
    assert manifold_wp == bool(mesh_pv.is_manifold)
    assert (mesh_pv.n_open_edges == 0) == manifold_wp
    assert manifold_wp == (mesh_name in CLOSED_MESHES)


@pytest.mark.parametrize("bounded", [False, True], ids=["inferred", "n_vertices"])
def test_is_edge_manifold_on_tiny_random_face_sets(device: str, bounded: bool) -> None:
    """
    Class A on a boolean, against trimesh's unique edge rows and their occurrence counts.

    Faces over six vertices keep the share count's open-addressing set nearly as full as its
    sizing allows, and every edge sharing count from one to past four appears, so the two-bit
    arrival count's wrap and both switch positions are reached. The reference counts each
    undirected edge's rows (``trimesh.grouping.unique_rows``' inverse) and applies the definition.
    """
    rng = np.random.default_rng(5)
    answers: set[tuple[bool, bool]] = set()
    for n_faces in range(1, 13):
        for _ in range(20):
            faces_np = rng.integers(0, 6, size=(n_faces, 3))
            edges_np = np.sort(tm.geometry.faces_to_edges(faces_np), axis=1)
            _, inverse_tm = tm.grouping.unique_rows(edges_np)
            shares_tm = np.bincount(inverse_tm)
            faces_wp = wp.array(faces_np.reshape(-1), dtype=wp.int32, device=device)
            for allow in (True, False):
                manifold_tm = bool(shares_tm.max() <= 2) if allow else bool(np.all(shares_tm == 2))
                manifold_wp = od.validation.is_edge_manifold(
                    faces_wp, allow, n_vertices=6 if bounded else None
                )
                assert manifold_wp == manifold_tm
                answers.add((allow, manifold_wp))
    assert answers == {(True, True), (True, False), (False, True), (False, False)}


def test_is_edge_manifold_nonmanifold_fan_matches_pyvista_and_open3d(device: str) -> None:
    """
    Three faces on one edge: non-manifold in VTK and Open3D, and where pyvista's count differs.

    Class A against Open3D: non-manifold under both switches, in both libraries. Class B (count
    convention) against pyvista: the count assert is the one worth keeping -- it pins
    ``n_open_edges == 7`` against ordito's 6 boundary edges on the same mesh, so the "do not map
    the count" note in ``test_is_edge_manifold_matches_igl_open3d_and_pyvista`` is asserted
    rather than merely written down.
    """
    vertices_wp, faces_wp = numpy_to_warp(_FAN_VERTICES, _FAN_FACES, device)
    fan_tm = tm.Trimesh(_FAN_VERTICES, _FAN_FACES, process=False)
    mesh_pv = trimesh_to_pyvista(fan_tm)

    assert od.validation.is_edge_manifold(faces_wp, allow_boundary_edges=False) is False
    assert bool(mesh_pv.is_manifold) is False
    assert int(mesh_pv.n_open_edges) == 7
    assert int(od.boundary.boundary_edges(vertices_wp, faces_wp).shape[0]) == 6

    mesh_o3d = trimesh_to_open3d(fan_tm)
    for allow_boundary_edges in (True, False):
        manifold_wp = od.validation.is_edge_manifold(
            faces_wp, allow_boundary_edges=allow_boundary_edges
        )
        assert manifold_wp == mesh_o3d.is_edge_manifold(allow_boundary_edges=allow_boundary_edges)
        assert manifold_wp is False


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parametrize("allow_boundary_edges", [True, False])
def test_edge_manifold_mask(
    request: pytest.FixtureRequest, mesh_name: str, allow_boundary_edges: bool
) -> None:
    """
    Class A: the per-face mask against a numpy edge-multiplicity oracle, over both switches.

    The reference is written here from the edge multiplicity table, on fixtures that are
    edge-manifold; the library oracles (open3d's offending edges, MeshLab's per-face selection, and
    igl's per-corner flags below) are compared on meshes with a non-manifold edge in
    [`test_edge_manifold_mask_matches_open3d`] and [`test_edge_manifold_mask_matches_pymeshlab`].
    Length is asserted too, since a short mask would compare equal on its prefix. At
    ``allow_boundary_edges=False`` the mask is ``face_watertight_mask``, asserted equal.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mask_wp = od.validation.edge_manifold_mask(
        mesh_wp.indices, allow_boundary_edges=allow_boundary_edges
    )
    mask_np = _edge_manifold_mask_np(mesh_tm.faces, allow_boundary_edges)
    assert mask_wp.size == mesh_tm.faces.shape[0]
    assert np.array_equal(mask_wp.numpy(), mask_np)
    # is_edge_manifold is the reduction of the per-face mask.
    assert bool(mask_wp.numpy().all()) == od.validation.is_edge_manifold(
        mesh_wp.indices, allow_boundary_edges=allow_boundary_edges
    )
    if allow_boundary_edges:
        # libigl BF is per-corner; a face is manifold iff all three corners are.
        edge_manifold_bf = np.asarray(igl.is_edge_manifold(faces_igl(mesh_tm))[1])
        assert np.array_equal(mask_wp.numpy(), edge_manifold_bf.all(axis=1))
    else:
        assert np.array_equal(od.validation.face_watertight_mask(mesh_wp.indices).numpy(), mask_np)


def _with_fin(mesh_tm: tm.Trimesh) -> tm.Trimesh:
    """
    Add one triangle on the first interior edge, off the surface: that edge gets three faces.

    The new apex sits above the edge's midpoint along its first face's normal, a tenth of the
    mesh's extent away, so the fin is a well-shaped triangle sharing nothing else with the mesh.
    Its two other edges are boundary edges.
    """
    edges = undirected_edges(mesh_tm.faces)
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    corner = int(np.flatnonzero(counts[inverse.reshape(-1)] == 2)[0])
    face, k = divmod(corner, 3)
    a, b = int(mesh_tm.faces[face, k]), int(mesh_tm.faces[face, (k + 1) % 3])
    apex = 0.5 * (mesh_tm.vertices[a] + mesh_tm.vertices[b])
    apex = apex + 0.1 * float(mesh_tm.scale) * mesh_tm.face_normals[face]
    vertices_np = np.vstack((mesh_tm.vertices, apex))
    faces_np = np.vstack((mesh_tm.faces, [[a, b, mesh_tm.vertices.shape[0]]]))
    return tm.Trimesh(vertices_np, faces_np, process=False)


def _non_manifold_edge_case(request: pytest.FixtureRequest, case: str) -> tm.Trimesh:
    """Build a conftest mesh with a fin, or the three-face fan, or the edge-manifold bow-tie."""
    if case == "fan":
        return tm.Trimesh(_FAN_VERTICES, _FAN_FACES, process=False)
    if case == "bowtie":
        return tm.Trimesh(_BOWTIE_VERTICES, _BOWTIE_FACES, process=False)
    mesh_tm, _ = request.getfixturevalue(case.removesuffix("_fin"))
    return _with_fin(mesh_tm)


_NON_MANIFOLD_EDGE_CASES = [f"{name}_fin" for name in MESHES] + ["fan", "bowtie"]
"""The fixtures with a fin (one edge of three faces), the bare fan, and the bow-tie (none)."""


@pytest.mark.parametrize("case", _NON_MANIFOLD_EDGE_CASES)
@pytest.mark.parametrize("allow_boundary_edges", [True, False])
@pytest.mark.parity("edge_manifold_mask", "open3d")
def test_edge_manifold_mask_matches_open3d(
    request: pytest.FixtureRequest, device: str, case: str, allow_boundary_edges: bool
) -> None:
    """
    Class B: ``get_non_manifold_edges`` reduced to the faces those edges bound.

    open3d returns the offending *edges* under the same ``allow_boundary_edges`` switch as
    ordito's; the transform flags a face when any of its three edges is in that list, which is
    ``~edge_manifold_mask`` by definition. Non-vacuous on both switches: every fixture carries a
    fin, so an edge of three faces exists at ``True``, and at ``False`` the boundary edges join it
    (``saddle_graded``'s rim, the fin's own two edges); the bow-tie flags nothing at ``True`` and
    both its faces at ``False``.
    """
    mesh_tm = _non_manifold_edge_case(request, case)
    _, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    mask_wp = od.validation.edge_manifold_mask(faces_wp, allow_boundary_edges=allow_boundary_edges)

    edges_o3d = np.asarray(
        trimesh_to_open3d(mesh_tm).get_non_manifold_edges(allow_boundary_edges=allow_boundary_edges)
    ).reshape(-1, 2)
    flagged_o3d = {tuple(edge) for edge in np.sort(edges_o3d, axis=1).tolist()}
    face_edges = undirected_edges(mesh_tm.faces).reshape(-1, 3, 2)
    mask_o3d = ~np.array(
        [any(tuple(edge) in flagged_o3d for edge in face.tolist()) for face in face_edges]
    )

    if case != "bowtie" or not allow_boundary_edges:
        assert edges_o3d.shape[0] > 0  # non-vacuity: the reference found an offending edge
    assert np.array_equal(mask_wp.numpy(), mask_o3d)


@pytest.mark.parametrize("case", _NON_MANIFOLD_EDGE_CASES)
@pytest.mark.parity("edge_manifold_mask", "pymeshlab")
def test_edge_manifold_mask_matches_pymeshlab(
    request: pytest.FixtureRequest, device: str, case: str
) -> None:
    """
    Class B: ``compute_selection_by_non_manifold_edges_per_face`` is the complement of the mask.

    MeshLab selects the faces on an edge shared by three or more faces and leaves boundary edges
    alone, which is ``allow_boundary_edges=True``; the transform is the complement. Non-vacuous:
    every case but the bow-tie selects the fin's three faces (counted), and the bow-tie, which is
    edge-manifold, selects none.
    """
    mesh_tm = _non_manifold_edge_case(request, case)
    _, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    mask_wp = od.validation.edge_manifold_mask(faces_wp, allow_boundary_edges=True)

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.compute_selection_by_non_manifold_edges_per_face()
    selected_pml = np.asarray(meshset_pml.current_mesh().face_selection_array())

    assert int(selected_pml.sum()) == (0 if case == "bowtie" else 3)
    assert np.array_equal(mask_wp.numpy(), ~selected_pml)


def test_edge_manifold_mask_checks_faces_against_a_given_vertex_count(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A against the NumPy edge-count reference, plus the range check against ``n_vertices``.

    With a bound given and ``validate=True`` the mask checks every index against it: one index
    equal to the vertex count raises, and the valid buffer's mask equals the reference, checked or
    not.
    """
    mesh_tm, mesh_wp = sphere_irregular
    n_vertices = len(mesh_tm.vertices)
    faces_np = mesh_tm.faces.astype(np.int32)
    mask_wp = od.validation.edge_manifold_mask(mesh_wp.indices, n_vertices=n_vertices)
    assert np.array_equal(mask_wp.numpy(), _edge_manifold_mask_np(faces_np, True))
    bad_np = faces_np.ravel().copy()
    bad_np[4] = n_vertices
    bad_wp = wp.array(bad_np, dtype=wp.int32, device=mesh_wp.device)
    with pytest.raises(ValueError, match=r"faces must reference vertex indices in \[0, 500\)"):
        od.validation.edge_manifold_mask(bad_wp, n_vertices=n_vertices)
    unchecked_wp = od.validation.edge_manifold_mask(
        mesh_wp.indices, n_vertices=n_vertices, validate=False
    )
    assert np.array_equal(unchecked_wp.numpy(), mask_wp.numpy())


@pytest.mark.parametrize("allow_boundary_edges", [True, False])
def test_is_edge_manifold_radix_is_invariant_to_an_oversized_base(
    request: pytest.FixtureRequest, allow_boundary_edges: bool
) -> None:
    """
    Class A: the verdict is unchanged by any hash base above ``max(faces)``.

    Parametrized over both meshes and both switch positions so each answer appears: the closed
    ``sphere_irregular`` is edge-manifold either way, the open ``saddle_graded`` only with boundary
    edges allowed.
    Callers holding ``vertices`` pass ``vertices.shape[0]``, which exceeds ``max(faces) + 1``
    whenever the mesh carries unreferenced vertices; the tight bound itself must answer as the
    call that infers it does.
    """
    answers = set()
    for mesh_name in ("sphere_irregular", "saddle_graded"):
        _, mesh_wp = request.getfixturevalue(mesh_name)
        tight = od.array.index_bound(mesh_wp.indices)
        baseline = od.validation.is_edge_manifold(
            mesh_wp.indices, allow_boundary_edges, n_vertices=tight
        )
        answers.add(baseline)
        assert od.validation.is_edge_manifold(mesh_wp.indices, allow_boundary_edges) == baseline
        for base in (tight + 1, tight + 1000):
            assert (
                od.validation.is_edge_manifold(
                    mesh_wp.indices, allow_boundary_edges, n_vertices=base
                )
                == baseline
            )
    assert answers == ({True} if allow_boundary_edges else {True, False})


@pytest.mark.parametrize(("offset", "n_vertices"), [(-100, None), (0, "tight")])
def test_is_edge_manifold_rejects_out_of_range_indices(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], offset: int, n_vertices: str | None
) -> None:
    """
    Not a library comparison: the documented ``ValueError`` from the folded range check.

    The check rides on the key pass: a negative index with no bound given, and an index reaching a
    given bound, both raise, while ``validate=False`` skips it and a valid buffer passes it.
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_np = mesh_tm.faces.astype(np.int32).ravel()
    bad_np = faces_np.copy()
    bad_np[4] = offset if offset < 0 else len(mesh_tm.vertices)
    bound = None if n_vertices is None else len(mesh_tm.vertices)
    bad_wp = wp.array(bad_np, dtype=wp.int32, device=mesh_wp.device)
    with pytest.raises(ValueError, match="faces must be non-negative indices"):
        od.validation.is_edge_manifold(bad_wp, n_vertices=bound)
    if offset < 0:
        # Unvalidated, the negative index is packed like any other and the call returns.
        assert isinstance(od.validation.is_edge_manifold(bad_wp, validate=False), bool)
    assert od.validation.is_edge_manifold(mesh_wp.indices, n_vertices=bound)


@pytest.mark.parametrize("mesh_name", [*MESHES, "fin"])
@pytest.mark.parametrize("allow_boundary_edges", [True, False])
def test_is_edge_manifold_mates_change_no_answer(
    request: pytest.FixtureRequest, device: str, mesh_name: str, allow_boundary_edges: bool
) -> None:
    """
    Ordito against ordito: read off the mates, the verdict is the counted one.

    The counting path carries the references; the mate codes are each edge's share count, so the
    two must agree on the fixtures (open and closed, so a boundary flips the strict answer) and on
    a fin, which is never edge-manifold.
    """
    if mesh_name == "fin":
        faces_wp = wp.array([0, 1, 2, 2, 1, 3, 2, 3, 4, 1, 2, 5], dtype=wp.int32, device=device)
        n_vertices = 6
    else:
        _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
        faces_wp, n_vertices = mesh_wp.indices, mesh_wp.points.size
    mates_wp = od.halfedge.halfedge_mates(faces_wp, n_vertices)

    counted = od.validation.is_edge_manifold(faces_wp, allow_boundary_edges)
    read = od.validation.is_edge_manifold(faces_wp, allow_boundary_edges, mates=mates_wp)
    assert read is counted


def test_vertex_manifold_compressed_forest(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Ordito against ordito: compressing the corner forest changes no verdict.

    Both corner union-finds (from the sorted keys, and from a precomputed adjacency) compress their
    pre-hooked forest only from ``connected_components.ECL_COMPRESS_FROM`` corners, which no
    fixture reaches, so the threshold is lowered to force it. A bowtie next to a closed
    icosahedron, so the mask holds both answers; the oracles are igl's, in the tests above.
    """
    from ordito.kernels.algorithms import connected_components as kernel_cc

    ico = tm.creation.icosahedron()
    bowtie_np = _BOWTIE_FACES + len(ico.vertices)
    vertices_np = np.concatenate([ico.vertices, np.zeros((5, 3))])
    faces_np = np.concatenate([ico.faces, bowtie_np])
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    adjacency, adjacency_edges = od.adjacency.face_adjacency(faces_wp, return_edges=True)

    def answers() -> tuple[np.ndarray, bool]:
        mask = od.validation.vertex_manifold_mask(vertices_wp, faces_wp).numpy()
        tabled = od.validation.is_vertex_manifold(
            faces_wp, face_adjacency=adjacency, face_adjacency_edges=adjacency_edges
        )
        return mask, tabled

    plain_mask, plain_tabled = answers()
    monkeypatch.setattr(kernel_cc, "ECL_COMPRESS_FROM", 0)
    compressed_mask, compressed_tabled = answers()
    assert plain_mask.any()
    assert not plain_mask.all()
    assert plain_tabled is False
    assert np.array_equal(compressed_mask, plain_mask)
    assert compressed_tabled == plain_tabled


@pytest.mark.parametrize(("spare", "expected"), [(None, True), ("interior", False)])
@pytest.mark.parity("is_vertex_manifold", "igl")
def test_is_vertex_manifold_unreferenced_vertices(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], spare: str | None, expected: bool
) -> None:
    """
    Class B (reduce igl's per-vertex mask): an unreferenced vertex counts only below ``max(faces)``.

    igl sizes its answer by ``F.max() + 1``, so a spare vertex renumbered into the middle of the
    buffer is non-manifold and one past the end is invisible. The predicate never reads that bound
    on the host -- it tests each unreferenced vertex against its successor -- so both arms are asked
    again with ``n_vertices`` at the exact bound and past it, where the extra vertices are trailing
    spares and must not move the answer.
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_np = np.asarray(mesh_tm.faces, dtype=np.int64)
    n = int(mesh_tm.vertices.shape[0])
    if spare == "interior":
        faces_np = np.where(faces_np >= n // 2, faces_np + 1, faces_np)
    n_bound = int(faces_np.max()) + 1
    faces_wp = wp.array(faces_np.astype(np.int32).ravel(), dtype=wp.int32, device=mesh_wp.device)
    manifold_igl = bool(np.asarray(igl.is_vertex_manifold(faces_np)).all())
    assert manifold_igl is expected
    answers = {
        od.validation.is_vertex_manifold(faces_wp, n_vertices=n_vertices)
        for n_vertices in (None, n_bound, n_bound + 7)
    }
    assert answers == {manifold_igl}


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("is_vertex_manifold", "open3d")
def test_is_vertex_manifold_matches_open3d(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class B: equal on edge-manifold input, which every fixture here is.

    Open3D's ``IsVertexManifold`` tests whether the faces incident to a vertex are *edge-connected
    at all*; ordito and igl require a manifold fan. The two definitions coincide exactly when the
    mesh is edge-manifold, and diverge on vertices sitting on a non-manifold edge -- three faces
    sharing one edge are mutually connected (Open3D: manifold) but not a fan (ordito: not). The
    divergent input class is asserted below so the restriction stays measured, and the bow-tie
    case supplies the ``False`` answer that keeps this comparison non-vacuous.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    assert od.validation.is_edge_manifold(mesh_wp.indices) is True  # the class-B precondition
    manifold_o3d = trimesh_to_open3d(mesh_tm).is_vertex_manifold()
    assert od.validation.is_vertex_manifold(mesh_wp.indices) == manifold_o3d


def test_is_vertex_manifold_open3d_agreement_and_divergence(device: str) -> None:
    """
    Class B, restriction pinned from both sides: Open3D tests connectivity, not a fan.

    On the edge-manifold bow-tie the libraries agree (both ``False``); on the edge-non-manifold
    three-face fan they deliberately diverge (Open3D ``True``, ordito ``False``) because Open3D
    checks connectivity where ordito checks for a fan. If Open3D ever changes its answer here,
    the class-B precondition in the test above stops being the right restriction.
    """
    _, bow_faces_wp = numpy_to_warp(_BOWTIE_VERTICES, _BOWTIE_FACES, device)
    bow_tm = tm.Trimesh(_BOWTIE_VERTICES, _BOWTIE_FACES, process=False)
    bow_o3d = trimesh_to_open3d(bow_tm).is_vertex_manifold()
    assert bow_o3d is False
    assert od.validation.is_vertex_manifold(bow_faces_wp) == bow_o3d

    _, fan_faces_wp = numpy_to_warp(_FAN_VERTICES, _FAN_FACES, device)
    fan_tm = tm.Trimesh(_FAN_VERTICES, _FAN_FACES, process=False)
    assert trimesh_to_open3d(fan_tm).is_vertex_manifold() is True
    assert od.validation.is_vertex_manifold(fan_faces_wp) is False


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("is_vertex_manifold", "igl")
@pytest.mark.parity("vertex_manifold_mask", "igl")
def test_vertex_manifold_mask(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: the per-vertex mask against ``igl.is_vertex_manifold``, which has the same shape.

    Unlike the edge mask this needs no transform -- igl's answer *is* per-vertex. Class B on the
    predicate (reduce igl's mask): the reduction assert pins it as the mask's reduction, so the two
    cannot drift apart, and ``is True`` keeps it non-vacuous, since a predicate that always
    returned ``False`` would still match a reference reduced the same way if both were wrong. The
    ``False`` branch is [`test_is_vertex_manifold_open3d_agreement_and_divergence`].
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mask_wp = od.validation.vertex_manifold_mask(mesh_wp.points, mesh_wp.indices)
    mask_igl = igl.is_vertex_manifold(faces_igl(mesh_tm))
    assert mask_wp.size == mesh_tm.vertices.shape[0]
    assert np.array_equal(mask_wp.numpy(), mask_igl)
    # is_vertex_manifold is the reduction of the per-vertex mask.
    manifold_wp = od.validation.is_vertex_manifold(mesh_wp.indices)
    assert bool(mask_wp.numpy().all()) == manifold_wp
    assert manifold_wp is True


def _pinched(mesh_tm: tm.Trimesh) -> tm.Trimesh:
    """
    Glue a point-reflected copy of the mesh to it at one vertex: that vertex's star is two fans.

    The copy is reflected through the first face's first vertex ``p`` and wound the other way, and
    its own copy of ``p`` is dropped rather than left unreferenced, so ``p`` is the one
    non-manifold vertex and every other vertex is referenced. The result stays edge-manifold.
    """
    n_vertices = mesh_tm.vertices.shape[0]
    pinch = int(mesh_tm.faces[0, 0])
    kept = np.flatnonzero(np.arange(n_vertices) != pinch)
    copy_index = np.empty(n_vertices, dtype=np.int64)
    copy_index[kept] = n_vertices + np.arange(kept.size)
    copy_index[pinch] = pinch
    vertices_np = np.vstack(
        (mesh_tm.vertices, 2.0 * mesh_tm.vertices[pinch] - mesh_tm.vertices[kept])
    )
    faces_np = np.vstack((mesh_tm.faces, copy_index[mesh_tm.faces[:, ::-1]]))
    return tm.Trimesh(vertices_np, faces_np, process=False)


@pytest.mark.parametrize("case", [*(f"{name}_pinched" for name in MESHES), "bowtie"])
@pytest.mark.parity("vertex_manifold_mask", "open3d", "pymeshlab")
def test_vertex_manifold_mask_matches_open3d_and_pymeshlab(
    request: pytest.FixtureRequest, device: str, case: str
) -> None:
    """
    Class B: open3d's non-manifold vertices and MeshLab's vertex selection, on edge-manifold input.

    The transforms: ``get_non_manifold_vertices`` returns indices, scattered into a mask, and
    ``compute_selection_by_non_manifold_per_vertex`` selects the offending vertices, so both are
    complemented against ordito's per-vertex *manifold* flag. The restriction to edge-manifold input
    is the definitions' own: on a vertex of an edge with three faces both references test
    connectivity and pass it, where ordito requires a fan
    ([`test_vertex_manifold_mask_non_manifold_edge_divergence`]). Every vertex is referenced (ordito
    flags an unreferenced one, the references do not look at it).

    Non-vacuous: each case has exactly one non-manifold vertex, a pinch where two copies of a
    fixture meet (closed and open) or the bow-tie's centre, asserted on both references.
    """
    if case == "bowtie":
        mesh_tm = tm.Trimesh(_BOWTIE_VERTICES, _BOWTIE_FACES, process=False)
        pinch = 0
    else:
        source_tm, _ = request.getfixturevalue(case.removesuffix("_pinched"))
        mesh_tm, pinch = _pinched(source_tm), int(source_tm.faces[0, 0])
    assert np.unique(mesh_tm.faces).size == mesh_tm.vertices.shape[0]  # all referenced
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    assert od.validation.is_edge_manifold(faces_wp) is True  # the class-B precondition
    mask_wp = od.validation.vertex_manifold_mask(vertices_wp, faces_wp).numpy()

    mask_o3d = np.ones(mesh_tm.vertices.shape[0], dtype=bool)
    mask_o3d[np.asarray(trimesh_to_open3d(mesh_tm).get_non_manifold_vertices())] = False
    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.compute_selection_by_non_manifold_per_vertex()
    mask_pml = ~np.asarray(meshset_pml.current_mesh().vertex_selection_array())

    assert np.flatnonzero(~mask_o3d).tolist() == [pinch]  # non-vacuity, on both references
    assert np.flatnonzero(~mask_pml).tolist() == [pinch]
    assert np.array_equal(mask_wp, mask_o3d)
    assert np.array_equal(mask_wp, mask_pml)


@pytest.mark.parametrize("case", ["fan", *(f"{name}_fin" for name in MESHES)])
def test_vertex_manifold_mask_non_manifold_edge_divergence(
    request: pytest.FixtureRequest, device: str, case: str
) -> None:
    """
    Not a parity assert: the input class where ordito and open3d / MeshLab part, pinned.

    On an edge shared by three faces, the faces around each of its two vertices are still
    edge-connected, which is what open3d and MeshLab test, so neither flags anything; ordito
    requires the star to be one fan and flags exactly those two vertices. The fixtures with a fin
    have no other defect, so the references' answers are empty and ordito's is the fin's edge.
    """
    mesh_tm = _non_manifold_edge_case(request, case)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    mask_wp = od.validation.vertex_manifold_mask(vertices_wp, faces_wp).numpy()
    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.compute_selection_by_non_manifold_per_vertex()

    fin_edge = sorted(mesh_tm.faces[-1, :2].tolist())  # the fan's last face also sits on (0, 1)
    assert np.flatnonzero(~mask_wp).tolist() == fin_edge
    assert np.asarray(trimesh_to_open3d(mesh_tm).get_non_manifold_vertices()).size == 0
    assert not np.asarray(meshset_pml.current_mesh().vertex_selection_array()).any()


@pytest.mark.parametrize(
    ("vertices_np", "faces_np", "expected"),
    [
        pytest.param(
            np.concatenate([_BOWTIE_VERTICES, [[9.0, 9.0, 9.0]]]),
            _BOWTIE_FACES,
            [False, True, True, True, True, False],
            id="bowtie-and-trailing-vertex",
        ),
        pytest.param(
            np.zeros((4, 3)), np.zeros((0, 3), dtype=np.int32), [False] * 4, id="no-faces"
        ),
    ],
)
def test_vertex_manifold_mask_flags_unreferenced_vertices(
    device: str, vertices_np: np.ndarray, faces_np: np.ndarray, expected: list[bool]
) -> None:
    """
    Not a library comparison: an unreferenced vertex is not manifold, and the mask spans them all.

    A bow-tie (vertex 0 non-manifold) plus a trailing unreferenced vertex 5, and vertices present
    with no faces at all, so every vertex is unreferenced.
    """
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    mask_wp = od.validation.vertex_manifold_mask(vertices_wp, faces_wp)
    assert mask_wp.size == vertices_np.shape[0]
    assert np.array_equal(mask_wp.numpy(), expected)


@pytest.mark.parametrize(
    ("mesh_name", "n_expected"),
    [
        ("boy_surface", None),
        ("sphere_irregular", 0),
        ("sphere_irregular_hollow", 0),
        ("tangled_boxes", 12),
        ("torus_self_intersecting", 64),
    ],
)
@pytest.mark.parity("face_self_intersecting_mask", "meshlib")
@pytest.mark.parity("is_self_intersecting", "meshlib")
def test_face_self_intersecting_mask_matches_meshlib(
    request: pytest.FixtureRequest, device: str, mesh_name: str, n_expected: int | None
) -> None:
    """
    Class B, face for face: MeshLib's ``findSelfCollidingTrianglesBS`` with the bitset padded.

    The transform is the padding and nothing else. A MeshLib bitset built by *insertion* is only as
    long as its highest set bit needs -- measured **608** entries for a 640-face mesh whose last
    colliding face is 607, and an **empty** array on a clean mesh -- so it goes through
    [`meshlib_bitset_to_numpy`][tests.conversions.meshlib_bitset_to_numpy], which states the face
    domain. Read raw, the comparison fails by shape on exactly the meshes where it should pass.

    ``touchIsIntersection=False`` is the setting that matches ordito, which flags a pair only when
    Moller's interval test finds a genuine crossing; at ``True`` MeshLib additionally flags coplanar
    contact and reads **253** faces against ordito's 177 on ``boy_surface``. That is the convention
    knob, so it is passed explicitly rather than left at its default.

    Non-vacuous in both directions: ``boy_surface`` is a closed surface that passes through itself,
    where both sides flag 177 of 2 964 faces, and the two closed fixtures flag none. A comparison
    run only on the clean meshes would be ``[] == []``.

    ``tangled_boxes`` is the transversal case the fixtures cannot supply: every closed fixture
    either self-intersects along a *tangency* curve (``bohemian_dome``, where the two sides disagree
    -- see [`test_face_self_intersecting_mask_tangential_contact_divergence`]) or not at all, so
    two interpenetrating boxes are the only input in the module where two triangles cross cleanly
    through each other's interior and both libraries have to say so. Both flag the same 12 of 24.

    ``torus_self_intersecting`` is the regression input for a narrow phase that used to over-report
    by 2x: a 16x16 torus whose tube is wider than its hole, so its inner wall passes through itself
    in a band -- and, being a regular grid, it is full of **parallel edges**. It has caught two
    separate defects. The first: an 11-axis separating-axis narrow phase projects onto edge-edge
    cross products that *vanish* for parallel edges, read the collapsed interval as an overlap, and
    flagged **128** faces where an exact ``float64`` Moller test and MeshLib both find **64** --
    the same 64, face for face. The second: Moller's interval test in ``float32`` then flagged
    **62**, missing 4 and adding 2 on the tangency where the two walls meet. Running the same test
    in ``float64`` -- the vertices are float32 either way, so only the *decisions* change -- lands
    on **64** exactly, so the assert is an equality, which a return to either defect would fail.
    """
    if mesh_name == "tangled_boxes":
        mesh_tm = _tangled_boxes()
        vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
        mesh_wp = wp.Mesh(points=vertices_wp, indices=faces_wp)
    else:
        mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_faces = mesh_tm.faces.shape[0]
    mask_wp = od.validation.face_self_intersecting_mask(mesh_wp.points, mesh_wp.indices)

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    colliding_ml = mm.findSelfCollidingTrianglesBS(mm.MeshPart(mesh_ml), touchIsIntersection=False)
    mask_ml = meshlib_bitset_to_numpy(colliding_ml, n_faces)

    if n_expected is None:
        assert bool(mask_ml.any())
    else:
        assert int(mask_ml.sum()) == n_expected  # non-vacuity, and it pins the fixture
    assert np.array_equal(mask_wp.numpy(), mask_ml)
    assert od.validation.is_self_intersecting(mesh_wp) is bool(mask_ml.any())


@pytest.mark.parity("face_self_intersecting_mask", "open3d", "pymeshlab")
@pytest.mark.parametrize("kind", ["boxes", "spheres", "clean"])
def test_face_self_intersecting_mask_matches_open3d_and_pymeshlab(device: str, kind: str) -> None:
    """
    Class A for pymeshlab (a per-face bool array), Class B for open3d (pairs reduced to a set).

    These are the fourth and fifth implementations of the predicate, and five is worth having on
    this one because it is the clause ``is_watertight`` reduces and the post-condition
    ``fix_self_intersections`` is verified by -- so a shared bug here would pass three tests in two
    files.

    ``compute_selection_by_self_intersections_per_face`` writes the selection onto
    ``current_mesh()`` and ``face_selection_array()`` reads it back as a bool array, which needs no
    transform at all and matches ordito's mask **exactly on all three inputs**.
    ``get_self_intersecting_triangles`` returns colliding **pairs**, so ``np.unique`` over them is
    the named transform.

    Measured, faces flagged of the input's total:

    | input | ordito | meshlib | pymeshlab | open3d |
    |---|---|---|---|---|
    | two boxes offset (0.5, 0.5, 0.5), 24 faces | 12 | 12 | 12 | **11** |
    | two icosphere(2) offset 0.7, 640 faces | 84 | 84 | 84 | 84 |
    | one icosphere(2), 320 faces | 0 | 0 | 0 | 0 |

    **open3d is one short on the boxes, and that is pinned rather than tolerated.** It is the same
    configuration ``tests/test_intersection.py``'s
    ``test_mesh_collision_pairs_beats_meshlib_on_axis_aligned_boxes`` records: every crossing there
    is between axis-aligned triangles with parallel edges, which a separating-axis narrow phase gets
    wrong and an interval test does not. So open3d's answer is asserted as a strict **subset** on
    that input and as an equality on the other two -- and a future open3d that found all 12 would
    fail here, which is the point of pinning it.

    Worth knowing before generalising: **MeshLib gets these boxes right** (12) although its
    *two-mesh* entry point gets the equivalent pair wrong (5 and 4 of 6 and 6). The single-mesh and
    two-mesh paths are different code, so a divergence measured on one says nothing about the other.

    Non-vacuous in both directions by construction, and the counts are asserted rather than merely
    compared: two of the three inputs intersect and the third does not, so a reference that silently
    returned nothing would fail rather than agree.
    """
    mesh_tm = _self_intersection_case(kind, sphere_offset=0.7)
    n_expected = {"boxes": 12, "spheres": 84, "clean": 0}[kind]

    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    mask_np = od.validation.face_self_intersecting_mask(vertices_wp, faces_wp).numpy()

    pairs_o3d = np.asarray(trimesh_to_open3d(mesh_tm).get_self_intersecting_triangles())
    faces_o3d = np.unique(pairs_o3d) if pairs_o3d.size else np.empty(0, dtype=np.int64)

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.compute_selection_by_self_intersections_per_face()
    mask_pml = np.asarray(meshset_pml.current_mesh().face_selection_array())

    assert int(mask_np.sum()) == n_expected  # non-vacuity, and it pins the fixture
    assert int(mask_pml.sum()) == n_expected
    assert np.array_equal(mask_np, mask_pml)

    ordito_faces = np.flatnonzero(mask_np).astype(np.int64)
    if kind == "boxes":
        # The parallel-edge configuration open3d's narrow phase misses one of.
        assert faces_o3d.size == n_expected - 1
        assert set(faces_o3d.tolist()) < set(ordito_faces.tolist())
    else:
        assert faces_o3d.size == n_expected
        assert np.array_equal(faces_o3d.astype(np.int64), ordito_faces)


@pytest.mark.parity("face_self_intersecting_mask", "pymeshfix")
@pytest.mark.parity("is_self_intersecting", "pymeshfix")
@pytest.mark.parametrize("kind", ["boxes", "spheres", "clean"])
def test_face_self_intersecting_mask_matches_pymeshfix(device: str, kind: str) -> None:
    """
    Class B, face for face: ``select_intersecting_triangles`` remapped to the input face order.

    The transform is the remap and nothing else, and it has to be there twice over. The call writes
    its ``n`` face indices into the **flat** prefix of an ``(n, 3)`` buffer and leaves ``2n``
    entries of heap garbage behind them -- measured ``arr.max()`` of 30 751 against 640 faces, a
    value that varies between processes -- so the read goes through
    [`pymeshfix_intersecting_faces`][tests.conversions.pymeshfix_intersecting_faces]. And those
    indices address the buffer ``return_arrays`` gives back, which is a reordering of the input's
    even when nothing was repaired, so they go through
    [`pymeshfix_face_remap`][tests.conversions.pymeshfix_face_remap], which refuses outright if the
    load changed the mesh.

    Where both libraries analyse the mesh they were handed, they agree **exactly**: 12 of 24 faces
    on two interpenetrating boxes, 72 of 640 on two icospheres translated 1.2 apart, and 0 of 320
    on a clean one. That makes this the strongest pymeshfix pair in the suite and the reason it is
    the anchor -- it exercises the converter, the tail drop, the remap and the mask in one assert,
    so a plumbing error here is unambiguous where a derived-scalar comparison would absorb it.

    Non-vacuous in both directions by construction: two of the three inputs intersect and the third
    does not, and the intersecting counts are asserted rather than merely compared, so a reference
    that silently returned nothing would fail.

    ``tris_per_cell`` and ``justproper`` are passed explicitly at values measured to be no-ops
    (10 / 50 / 200 crossed with False / True all return 72 on the sphere pair) rather than left to
    default, so a future wheel that starts honouring either one fails here instead of drifting.
    """
    mesh_tm = _self_intersection_case(kind, sphere_offset=1.2)
    n_expected = {"boxes": 12, "spheres": 72, "clean": 0}[kind]

    tin_pmf = trimesh_to_pymeshfix(mesh_tm)
    assert tin_pmf.n_faces == mesh_tm.faces.shape[0]  # the remap below needs an untouched load
    faces_pmf = pymeshfix_face_remap(tin_pmf, mesh_tm.faces)[
        pymeshfix_intersecting_faces(tin_pmf, tris_per_cell=50, justproper=False)
    ]

    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    mask_wp = od.validation.face_self_intersecting_mask(vertices_wp, faces_wp)

    assert faces_pmf.size == n_expected  # non-vacuity: the reference answered this input
    assert np.array_equal(np.flatnonzero(mask_wp.numpy()), np.sort(faces_pmf))
    mesh_wp = wp.Mesh(points=vertices_wp, indices=faces_wp)
    assert od.validation.is_self_intersecting(mesh_wp) is (n_expected > 0)


@pytest.mark.parametrize(
    ("mesh_name", "n_expected"),
    [
        ("boy_surface", 177),
        ("sphere_irregular", 0),
        ("sphere_irregular_hollow", 0),
        ("tangled_boxes", 12),
        ("torus_self_intersecting", 64),
    ],
)
@pytest.mark.parity("face_self_intersecting_mask", "igl")
@pytest.mark.parity("is_self_intersecting", "igl")
def test_face_self_intersecting_mask_matches_igl(
    request: pytest.FixtureRequest, device: str, mesh_name: str, n_expected: int
) -> None:
    """
    Class B, face for face: ``igl.predicates.find_self_intersections``' pairs reduced to a face set.

    The transform: igl returns the intersecting face *pairs* with a per-pair coplanar flag, and it
    counts a coplanar overlap, of two faces sharing an edge as well. ordito counts neither, so those
    pairs are dropped before a face is flagged for appearing in any remaining pair
    ([`_igl_self_intersecting_mask`]). On these inputs nothing is dropped and the sets are equal;
    the input where the conventions part is
    [`test_face_self_intersecting_mask_igl_contact_divergence`].

    The predicate is compared with igl's ``first_only=True`` verdict, the early-exit form of the
    same search. Non-vacuous in both directions: three inputs intersect (the counts pin them) and
    two closed fixtures do not.
    """
    if mesh_name == "tangled_boxes":
        mesh_tm = _tangled_boxes()
        vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
        mesh_wp = wp.Mesh(points=vertices_wp, indices=faces_wp)
    else:
        mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mask_igl, n_dropped = _igl_self_intersecting_mask(mesh_tm)
    mask_wp = od.validation.face_self_intersecting_mask(mesh_wp.points, mesh_wp.indices)
    assert n_dropped == 0
    assert int(mask_igl.sum()) == n_expected  # non-vacuity, and it pins the fixture
    assert np.array_equal(mask_wp.numpy(), mask_igl)
    found_igl, _, _ = igl.predicates.find_self_intersections(
        np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64),
        faces_igl(mesh_tm),
        first_only=True,
    )
    assert od.validation.is_self_intersecting(mesh_wp) is bool(found_igl)


def _igl_self_intersecting_mask(mesh_tm: tm.Trimesh) -> tuple[np.ndarray, int]:
    """
    Flag igl's intersecting faces under ordito's convention, and count the pairs that drops.

    A pair sharing an edge, or flagged coplanar, is not an intersection for ordito; the rest are
    reduced to the faces they name. A pair sharing one vertex is kept: igl tests it past the vertex.
    """
    faces_np = faces_igl(mesh_tm)
    _found_igl, pairs_igl, coplanar_igl = igl.predicates.find_self_intersections(
        np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64), faces_np
    )
    pairs_igl = np.asarray(pairs_igl, dtype=np.int64).reshape(-1, 2)
    first, second = faces_np[pairs_igl[:, 0]], faces_np[pairs_igl[:, 1]]
    shares_edge = (first[:, :, None] == second[:, None, :]).sum(axis=(1, 2)) >= 2
    kept = ~shares_edge & ~np.asarray(coplanar_igl, dtype=bool).reshape(-1)
    mask_igl = np.zeros(faces_np.shape[0], dtype=bool)
    mask_igl[pairs_igl[kept].ravel()] = True
    return mask_igl, int((~kept).sum())


@pytest.mark.parity("face_self_intersecting_mask", "igl")
@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_face_self_intersecting_mask_around_shared_corners_matches_igl(
    device: str, scale: float
) -> None:
    """
    Class A: a crumpled sheet, most of whose crossings lie between faces around one vertex.

    Every vertex of a grid is moved by about its spacing. Of igl's pairs, hundreds share exactly one
    vertex; a mask that skips those misses faces no other pair names, which the second count pins.
    """
    vertices_wp, faces_wp = od.creation.grid((20, 20), device="cpu")
    noise_np = np.random.default_rng(0).normal(0.0, 0.05, (vertices_wp.size, 3))
    mesh_tm = tm.Trimesh(
        ((vertices_wp.numpy() + noise_np) * scale).astype(np.float32),
        faces_wp.numpy().reshape(-1, 3),
        process=False,
    )
    mask_igl, n_dropped = _igl_self_intersecting_mask(mesh_tm)
    faces_np = faces_igl(mesh_tm)
    _, pairs_igl, _ = igl.predicates.find_self_intersections(
        np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64), faces_np
    )
    pairs_igl = np.asarray(pairs_igl, dtype=np.int64).reshape(-1, 2)
    first, second = faces_np[pairs_igl[:, 0]], faces_np[pairs_igl[:, 1]]
    apart = ~(first[:, :, None] == second[:, None, :]).any(axis=(1, 2))
    assert n_dropped == 0
    assert 0 < mask_igl.sum() < mask_igl.size
    assert np.unique(pairs_igl[apart]).size < mask_igl.sum() - 20  # shared corners alone name some

    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    mask_wp = od.validation.face_self_intersecting_mask(vertices_wp, faces_wp)
    assert np.array_equal(mask_wp.numpy(), mask_igl)


# Two triangles around the origin. The second's far edge passes through the inside of the first,
# stops short of its plane, lies in it, or runs along one of its sides.
_FANS = {
    "crossing": ([[1, 0, -1], [1, 0, 1]], True),
    "above": ([[1, 0, 0.5], [1, 0, 1]], False),
    "beside": ([[1, 2, -1], [1, 2, 1]], False),
    "behind": ([[-1, 0, -1], [-1, 0, 1]], False),
    "touching": ([[1, 0, 0], [1, 0, 1]], False),
    "coplanar": ([[1, 0, 0], [3, 0, 0]], False),
    "along_an_edge": ([[1, -0.5, 0], [1, 0, 1]], False),
}


@pytest.mark.parametrize("coincident", [False, True])
@pytest.mark.parametrize("kind", list(_FANS))
def test_face_self_intersecting_mask_two_faces_at_one_corner(
    device: str, kind: str, coincident: bool
) -> None:
    """
    Not a library comparison: two triangles meeting at one corner cross only past that corner.

    The answer is known by construction. ``coincident`` gives each face its own copy of the shared
    corner, as an unwelded mesh has: the corner is then shared by position and the answer the same.
    Every rotation and both windings of the second face are asked, since the shared corner may be
    any of the three.
    """
    far, crosses = _FANS[kind]
    vertices_np = np.array([[0, 0, 0], [2, -1, 0], [2, 1, 0], *far, [0, 0, 0]], dtype=np.float32)
    corner = 5 if coincident else 0
    for second in itertools.permutations((corner, 3, 4)):
        for faces_np in ([[0, 1, 2], second], [second, [2, 0, 1]]):
            vertices_wp, faces_wp = numpy_to_warp(vertices_np, np.asarray(faces_np), device)
            mask_wp = od.validation.face_self_intersecting_mask(vertices_wp, faces_wp)
            assert mask_wp.numpy().tolist() == [crosses, crosses]
            mesh_wp = wp.Mesh(points=vertices_wp, indices=faces_wp)
            assert od.validation.is_self_intersecting(mesh_wp) is crosses


def test_face_self_intersecting_mask_igl_contact_divergence(
    bohemian_dome: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a parity assert: the contact class igl counts and ordito does not, pinned with numbers.

    On the Bohemian dome igl's exact search reports 207 pairs over 168 faces against ordito's 162.
    Three of its pairs share an edge or are flagged coplanar (adjacent faces folded onto each other
    near the dome's tangency curve); dropping them leaves all 168 faces, and the six left over each
    come only from pairs where the triangles are coplanar or an edge of one triangle lies
    exactly in the other's plane (exact rational orientation: two zero ``orient3d`` signs). The
    triangles touch along that edge without crossing, and ordito's docstring states that a pair
    that touches without crossing is not an intersection. Every face ordito flags, igl flags too.
    """
    mesh_tm, mesh_wp = bohemian_dome
    mask_wp = od.validation.face_self_intersecting_mask(mesh_wp.points, mesh_wp.indices).numpy()
    mask_igl, n_dropped = _igl_self_intersecting_mask(mesh_tm)
    assert int(mask_wp.sum()) == 162
    assert n_dropped == 3
    assert int(mask_igl.sum()) == 168
    assert not (mask_wp & ~mask_igl).any()
    assert np.flatnonzero(mask_igl & ~mask_wp).tolist() == [750, 751, 770, 2271, 2272, 2290]


# Two coplanar triangles from a marching-cubes surface: no shared vertex, and disjoint in the
# plane they share (a gap of about 15 % of an edge). Their corners are exactly coplanar in float32.
_COPLANAR_DISJOINT_PAIR = np.array(
    [
        [0.49388575553894043, 0.5519615411758423, -0.6554543375968933],
        [0.4829663634300232, 0.5628809332847595, -0.6554543375968933],
        [0.49388575553894043, 0.5864591598510742, -0.6209567189216614],
        [0.4593881368637085, 0.5864591598510742, -0.6554543375968933],
        [0.4829663634300232, 0.5973785519599915, -0.6209567189216614],
        [0.4829663634300232, 0.5864591598510742, -0.6318761110305786],
    ],
    dtype=np.float32,
)


def test_face_self_intersecting_mask_coplanar_disjoint_pair(device: str) -> None:
    """
    Not a library comparison: a coplanar, disjoint pair does not intersect, on either device.

    The pair is disjoint by construction (checked here in float64: no edge of one crosses an edge
    of the other, and no corner lies inside the other triangle). It was a CUDA-only false
    positive: the plane distances of exactly coplanar corners came out as ~1e-19 of mixed sign
    under FMA contraction, so the pair "straddled" the plane and reached the interval test along a
    vanishing line direction. It made ``resample_uniform(icosphere(2))`` read as not watertight on
    CUDA alone. The shuffled-corner arm keeps the verdict from depending on which vertex the plane
    distances are measured from.
    """
    first, second = _COPLANAR_DISJOINT_PAIR[:3].astype(np.float64), _COPLANAR_DISJOINT_PAIR[3:]
    normal = np.cross(first[1] - first[0], first[2] - first[0])
    assert np.abs((second.astype(np.float64) - first[0]) @ normal).max() < 1e-15

    for order in ([0, 1, 2, 3, 4, 5], [2, 0, 1, 5, 3, 4]):
        vertices_wp = wp.array(_COPLANAR_DISJOINT_PAIR[order], dtype=wp.vec3, device=device)
        faces_wp = wp.array(np.arange(6, dtype=np.int32), dtype=wp.int32, device=device)
        mask_wp = od.validation.face_self_intersecting_mask(vertices_wp, faces_wp).numpy()
        assert mask_wp.tolist() == [False, False]


def test_face_self_intersecting_mask_tangential_contact_divergence(
    bohemian_dome: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a parity assert: the input class where ordito and MeshLib disagree, pinned with numbers.

    The Bohemian dome's two sheets meet along a curve they are *tangent* to rather than crossing
    transversally, so which triangles count is decided at the tolerance. Both sides now find
    **161** of 3 042 faces and disagree about **2** of them -- and against an exact ``float64``
    arbiter it is *MeshLib* that has one false positive and one false negative there, while ordito
    matches exactly.

    Two earlier readings of this test were wrong, which is why the history is kept. It first said
    205 against 161 and called it two separating-axis implementations classifying a band
    differently; arbitration showed 42 of those 45 extra faces were **false positives** from a
    degenerate SAT axis. It then recorded 160 against 161 and called the remaining gap genuine
    float32 tangency; running the same interval test in ``float64`` closed it. What is left is a
    2-face disagreement that no longer favours the reference.

    The bound stays at **0.5 %** of the faces, which is what makes this a regression test: either
    defect would take it back over 1 %.
    """
    mesh_tm, mesh_wp = bohemian_dome
    n_faces = mesh_tm.faces.shape[0]
    mask_wp = od.validation.face_self_intersecting_mask(mesh_wp.points, mesh_wp.indices).numpy()

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    colliding_ml = mm.findSelfCollidingTrianglesBS(mm.MeshPart(mesh_ml), touchIsIntersection=False)
    mask_ml = meshlib_bitset_to_numpy(colliding_ml, n_faces)

    assert mask_wp.sum() > 0
    assert mask_ml.sum() > 0
    assert int((mask_wp != mask_ml).sum()) < 0.005 * n_faces


@pytest.mark.parametrize(
    ("n_faces", "size"), [(2, 1.0), (31, 0.5), (33, 0.5), (257, 0.3), (6000, 0.05), (2000, 1.0)]
)
def test_face_self_intersecting_mask_walk_matches_the_cpu(
    device: str, monkeypatch: pytest.MonkeyPatch, n_faces: int, size: float
) -> None:
    """
    Ordito against ordito: the CUDA walk's mask is the CPU's, on soups of crossing triangles.

    The library comparisons above carry the oracle; their meshes hold few faces, all in one
    neighbourhood. The CUDA path walks a warp of faces at a time and settles most pairs in
    ``float32``, where the CPU asks a tree for each face's box and decides every pair in
    ``float64``. The sizes sit either side of a warp and of a block, a quarter of the faces repeat
    a corner of the one before, whose pair must not count, and the last soup has more crossing
    pairs than the walk's list first holds. The largest soup has two faces a thousand boxes off,
    which leave a lattice over its box no order of the others. A tree climbed from its leaves, a
    large mesh's, lists the same pairs.
    """
    if device == "cpu":
        pytest.skip("the CPU's tree is the oracle")
    rng = np.random.default_rng(n_faces)
    corners_np = rng.uniform(0.0, 1.0, (n_faces, 1, 3)) + rng.uniform(-size, size, (n_faces, 3, 3))
    shared_np = corners_np[2::4, 1:2][: corners_np[3::4].shape[0]]
    corners_np[3::4] += shared_np - corners_np[3::4, :1]
    corners_np[3::4, :1] = shared_np
    if n_faces == 6000:
        corners_np[-2:] += np.array([1e3, -1e3])[:, None, None]
    vertices_np, faces_np = corners_np.reshape(-1, 3), np.arange(3 * n_faces, dtype=np.int32)
    masks = [
        od.validation.face_self_intersecting_mask(*numpy_to_warp(vertices_np, faces_np, d)).numpy()
        for d in (device, "cpu")
    ]
    if n_faces > 2:
        assert masks[1].any()  # non-vacuity
    if size < 0.5:
        assert not masks[1].all()
    assert np.array_equal(masks[0], masks[1])
    inputs = numpy_to_warp(vertices_np, faces_np, device)
    lists = []
    for leaves_from in (_common._TREE_BY_LEAVES_FROM, 2):  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(_common, "_TREE_BY_LEAVES_FROM", leaves_from)
        parts = [pairs.numpy() for pairs in _common.crossing_pairs(*inputs)]
        lists.append(lexsort_rows(np.concatenate([np.empty((0, 2), np.int32), *parts])))
    assert np.array_equal(*lists)


@pytest.mark.parametrize("where", ["nowhere", "first", "last"])
def test_is_self_intersecting_finds_the_one_crossing_wherever_it_is(
    device: str, where: str
) -> None:
    """
    Ordito against ordito: the predicate is the mask's ``any`` with one crossing among 5 122 faces.

    The CPU walks the faces a list at a time and stops at the first that answers, so the crossing is
    put in the first list and in the last, and left out.
    """
    vertices_np, faces_np = (a.numpy() for a in od.creation.icosphere(subdivisions=4))
    faces_np = faces_np.reshape(-1, 3)
    pair_np = np.array(
        [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0.5, 0.5, -1], [0.5, 0.5, 1], [1.5, 0.5, 1]]
    )
    if where == "nowhere":
        pair_np[3:] += 10.0
    parts = [faces_np, np.arange(6).reshape(2, 3) + len(vertices_np)]
    faces_np = np.concatenate(parts[::-1] if where == "first" else parts)
    inputs = numpy_to_warp(np.concatenate([vertices_np, pair_np + 5.0]), faces_np, device)
    mask_np = od.validation.face_self_intersecting_mask(*inputs).numpy()
    assert int(mask_np.sum()) == (0 if where == "nowhere" else 2)
    assert od.validation.is_self_intersecting(wp.Mesh(*inputs)) == (where != "nowhere")


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("is_winding_consistent", "trimesh")
def test_orientation_predicates_on_consistent_meshes(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Every fixture is consistently wound, so each orientation predicate reads its ``True`` answer.

    Class A on ``is_winding_consistent`` against ``Trimesh.is_winding_consistent``, and Class A on
    ``is_orientable`` against the NumPy parity flood fill ``_orientable_np``. The literal
    ``is True`` is what keeps each from passing on a constant-``False`` implementation;
    [`test_is_winding_consistent_flipped`] and the non-orientable tests below supply the other
    branch. Ordito against ordito: ``edge_winding_consistent_mask`` reduces to the predicate, and
    ``face_flip_mask`` is all ``False`` -- an all-``False`` answer, which is only a claim because
    the fixtures are known consistent; the non-trivial branch is exercised by the
    ``face_orientation_bits`` tests on the non-orientable fixtures.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    winding_wp = od.validation.is_winding_consistent(mesh_wp.indices)
    assert winding_wp == bool(mesh_tm.is_winding_consistent)
    assert winding_wp is True

    edge_mask_wp = od.validation.edge_winding_consistent_mask(mesh_wp.indices)
    aggregated = bool(od.reduce.all(edge_mask_wp)) if edge_mask_wp.size > 0 else True
    assert aggregated == winding_wp

    orientable_wp = od.validation.is_orientable(mesh_wp.indices)
    assert orientable_wp == _orientable_np(mesh_tm.faces)
    assert orientable_wp is True

    flip_mask_wp = od.validation.face_flip_mask(mesh_wp.indices)
    assert flip_mask_wp.size == mesh_tm.faces.shape[0]
    assert bool(od.reduce.any(flip_mask_wp)) is False


def test_is_winding_consistent_flipped(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A: the ``False`` branch, half the faces reversed so the winding genuinely conflicts.

    Reversing *every* face would leave the mesh consistent (just inward), which is the trap
    this avoids by flipping alternate faces -- and is what [`test_is_volume_inward_normals`]
    tests instead. The per-edge mask must flag the conflict too (some edge ``False``).
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_flipped = _flip_half(mesh_tm.faces)
    _, faces_wp = numpy_to_warp(mesh_tm.vertices, faces_flipped, mesh_wp.device)
    mesh_flipped_tm = tm.Trimesh(vertices=mesh_tm.vertices, faces=faces_flipped, process=False)
    winding_wp = od.validation.is_winding_consistent(faces_wp)
    assert winding_wp == bool(mesh_flipped_tm.is_winding_consistent)
    assert winding_wp is False

    mask_wp = od.validation.edge_winding_consistent_mask(faces_wp)
    assert mask_wp.size > 0
    assert bool(od.reduce.all(mask_wp)) is False


def _wound_cases_np() -> list[np.ndarray]:
    """Small random face sets, and an open grid cut, flipped, repeated and renumbered."""
    rng = np.random.default_rng(0)
    cases_np = [
        rng.integers(0, int(rng.integers(3, 12)), (int(rng.integers(1, 9)), 3)) for _ in range(120)
    ]
    grid_np = od.creation.grid(count=(8, 7), device="cpu")[1].numpy().reshape(-1, 3)
    for k in range(40):
        faces_np = grid_np[rng.permutation(len(grid_np))[: int(rng.integers(20, len(grid_np)))]]
        flipped = rng.integers(0, len(faces_np), k % 3)
        faces_np[flipped] = faces_np[flipped, ::-1]
        if k % 4 == 3:
            faces_np = np.concatenate([faces_np, faces_np[:2]])
        cases_np.append(rng.permutation(int(faces_np.max()) + 1)[faces_np])
    return [np.ascontiguousarray(faces_np, dtype=np.int32) for faces_np in cases_np]


def test_winding_verdict_matches_the_pairing(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Ordito against ordito: the winding predicates with no halfedge paired, and off the mates.

    The sums of signed edge hashes decide most cases; a repeated face, an edge of three faces, an
    edge from a vertex to itself and a lone flipped face are all in the list, and both answers
    occur. Vertices share a balance eight to a group, as on a mesh of millions.
    """
    monkeypatch.setattr(_common, "_UNBALANCED_EDGES_FROM_FACES_CUDA", 0)
    monkeypatch.setattr(_common, "_EDGE_BALANCE_GROUPS", 8)
    verdicts: list[bool | None] = []
    for faces_np in _wound_cases_np():
        faces_wp = wp.array(faces_np.ravel(), dtype=wp.int32, device=device)
        mates_wp = od.halfedge.halfedge_mates(faces_wp)
        paired = od.validation.is_winding_consistent(faces_wp, mates=mates_wp)
        verdicts.append(_common.winding_verdict(faces_wp))
        assert verdicts[-1] in (None, paired)
        assert od.validation.is_winding_consistent(faces_wp) == paired
        assert od.validation.is_orientable(faces_wp) == od.validation.is_orientable(
            faces_wp, mates=mates_wp
        )
        flips_np = od.validation.face_flip_mask(faces_wp, mates=mates_wp).numpy()
        assert np.array_equal(od.validation.face_flip_mask(faces_wp).numpy(), flips_np)
        rows_np = np.where(flips_np[:, None], faces_np[:, ::-1], faces_np)
        wound_np = od.repair.make_winding_consistent(faces_wp).numpy().reshape(-1, 3)
        assert np.array_equal(wound_np, rows_np)
    assert verdicts.count(True) > 20
    assert verdicts.count(False) > 20


def test_winding_verdict_leaves_a_long_list_to_the_pairing(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ordito against ordito: an open mesh of more listed halfedges than there is room for."""
    monkeypatch.setattr(_common, "_UNBALANCED_EDGES_FROM_FACES_CUDA", 0)
    faces_wp = od.creation.grid(count=(8, 7), device=device)[1]
    assert _common.winding_verdict(faces_wp) is True
    monkeypatch.setattr(_common, "_UNBALANCED_EDGES_MAX", 4)
    assert _common.winding_verdict(faces_wp) is None
    assert od.validation.is_winding_consistent(faces_wp) is True


@pytest.mark.parametrize("mesh_name", ["mobius", "boy_surface"])
@pytest.mark.usefixtures("compressed_forest")
def test_is_orientable_on_non_orientable_surfaces(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A on the ``False`` branch, against the NumPy parity flood fill: a band and a closed one.

    The Moebius band is non-orientable with a boundary; Boy's surface is closed *and*
    non-orientable. Every other ``False`` input in this file has a boundary, so the flood fill
    always had an edge to stop at; on Boy's surface it wraps all the way round and must still find
    the contradiction. That the mesh is simultaneously watertight and non-orientable is the whole
    point of that fixture, so it is asserted rather than assumed. Both are still edge- and
    vertex-manifold, so the verdict comes from the parity alone, and neither can be wound
    consistently.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    closed = mesh_name == "boy_surface"
    assert bool(mesh_tm.is_watertight) is closed
    assert od.validation.is_edge_manifold(mesh_wp.indices, allow_boundary_edges=not closed)
    assert od.validation.is_vertex_manifold(mesh_wp.indices) is True
    assert od.validation.is_orientable(mesh_wp.indices) is False
    assert _orientable_np(mesh_tm.faces) is False
    assert od.validation.is_winding_consistent(mesh_wp.indices) is False


@pytest.mark.parametrize(
    ("mesh_name", "orientable"),
    [
        ("sphere_irregular", True),
        ("saddle_graded", True),
        ("torus_irregular_holes", True),
        ("bohemian_dome", True),
        ("mobius", False),
        ("boy_surface", False),
    ],
)
@pytest.mark.parametrize("flipped", [False, True], ids=["as_built", "half_flipped"])
@pytest.mark.parity("is_orientable", "open3d")
@pytest.mark.usefixtures("compressed_forest")
def test_is_orientable_matches_open3d(
    request: pytest.FixtureRequest, mesh_name: str, orientable: bool, flipped: bool
) -> None:
    """
    Class A: ``is_orientable`` against ``open3d.geometry.TriangleMesh.is_orientable``.

    Both answer whether some choice of winding makes every component consistent, so reversing
    every other face (``half_flipped``) changes neither verdict while it breaks the winding
    consistency both would otherwise read off directly. Non-vacuous in both directions: two
    non-orientable surfaces (the Moebius band with a rim, Boy's surface closed) and four orientable
    ones (closed, disk, genus one with holes, self-intersecting).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces_np = _flip_half(mesh_tm.faces) if flipped else mesh_tm.faces
    faces_wp = wp.array(
        faces_np.reshape(-1).astype(np.int32), dtype=wp.int32, device=mesh_wp.device
    )
    mesh_o3d = trimesh_to_open3d(tm.Trimesh(mesh_tm.vertices, faces_np, process=False))
    orientable_o3d = mesh_o3d.is_orientable()
    assert orientable_o3d is orientable
    assert od.validation.is_orientable(faces_wp) is orientable_o3d


@pytest.mark.parametrize(
    ("mesh_name", "orientable"), [("sphere_irregular", True), ("mobius", False)]
)
@pytest.mark.usefixtures("compressed_forest")
def test_is_orientable_with_a_self_paired_face(
    request: pytest.FixtureRequest, mesh_name: str, orientable: bool
) -> None:
    """
    Class A against the NumPy parity flood fill, with a face ``(a, n, a)`` paired with itself.

    The face runs its edge ``(a, n)`` both ways and nothing else uses it, so its two halfedges are
    mates within one face: any flip satisfies that pair, and the verdict is the mesh's own. Both
    answers are covered (the Moebius band keeps its ``False``); a pair sign read off the face twice
    once made every such mesh non-orientable.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    a, n = int(mesh_tm.faces[0, 0]), mesh_tm.vertices.shape[0]
    faces_np = np.vstack((mesh_tm.faces, [[a, n, a]]))
    faces_wp = wp.array(
        faces_np.reshape(-1).astype(np.int32), dtype=wp.int32, device=mesh_wp.device
    )
    assert _orientable_np(faces_np) is orientable
    assert od.validation.is_orientable(faces_wp) is orientable


@pytest.mark.parametrize(
    ("mesh_name", "orientable"),
    [("sphere_irregular", True), ("mobius", False), ("boy_surface", False)],
)
@pytest.mark.parametrize("flip_half", [False, True])
def test_orientation_predicates_with_vertex_bound_match_without(
    request: pytest.FixtureRequest, mesh_name: str, orientable: bool, flip_half: bool
) -> None:
    """
    Ordito against ordito: ``n_vertices=`` only narrows the key sort; no answer moves.

    The oracle-carrying path is the one without the bound (the tests above). Flipping half the
    faces makes ``is_winding_consistent`` ``False`` and the flip mask non-trivial while
    ``is_orientable`` stays ``True`` (orientability is flip-invariant), and the two non-orientable
    fixtures carry the ``False`` branch of ``is_orientable``, so neither boolean is compared on one
    answer only.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces_np = _flip_half(mesh_tm.faces) if flip_half else mesh_tm.faces
    faces_wp = wp.array(
        faces_np.reshape(-1).astype(np.int32), dtype=wp.int32, device=mesh_wp.device
    )
    n_vertices = mesh_tm.vertices.shape[0]

    winding = od.validation.is_winding_consistent(faces_wp)
    assert od.validation.is_winding_consistent(faces_wp, n_vertices=n_vertices) == winding
    assert winding is (not flip_half and orientable)
    orientable_wp = od.validation.is_orientable(faces_wp)
    assert od.validation.is_orientable(faces_wp, n_vertices=n_vertices) == orientable_wp
    assert orientable_wp is orientable
    if not orientable:
        # On a non-orientable mesh the parity hooks race on CUDA, so the best-effort flip mask
        # differs between two runs of the unbounded path alone; only the verdicts compare there.
        return
    flips_np = od.validation.face_flip_mask(faces_wp).numpy()
    assert flips_np.any() == flip_half
    assert np.array_equal(
        od.validation.face_flip_mask(faces_wp, n_vertices=n_vertices).numpy(), flips_np
    )
    assert np.array_equal(
        od.repair.make_winding_consistent(faces_wp, n_vertices=n_vertices).numpy(),
        od.repair.make_winding_consistent(faces_wp).numpy(),
    )


def _triangle_ribbon(n_quads: int) -> tuple[np.ndarray, np.ndarray]:
    """Flat triangle strip: the face-adjacency graph is a path of ``2 * n_quads`` nodes."""
    x = np.arange(n_quads + 1, dtype=np.float64)
    vertices = np.empty((2 * (n_quads + 1), 3))
    vertices[0::2] = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
    vertices[1::2] = np.column_stack((x, np.ones_like(x), np.zeros_like(x)))
    i = np.arange(n_quads)
    faces = np.empty((2 * n_quads, 3), dtype=np.int64)
    faces[0::2] = np.column_stack((2 * i, 2 * i + 1, 2 * i + 2))
    faces[1::2] = np.column_stack((2 * i + 1, 2 * i + 3, 2 * i + 2))
    return vertices, faces


@pytest.mark.parity("face_orientation_bits", "igl")
@pytest.mark.parity("face_flip_mask", "igl")
@pytest.mark.usefixtures("compressed_forest")
def test_face_flip_mask_matches_igl(device: str) -> None:
    """
    Class A on the face table the mask writes; igl's flip mask is read off that table.

    ``igl.bfs_orient(F)`` returns ``(FF, C)`` and ``C`` is the per-face **component id** -- all
    zeros on a connected mesh -- which is the trap this test exists to pin: comparing ordito's bits
    against ``C`` would compare them against a constant and pass for the wrong reason. The named
    transform is therefore *recover the mask*: a face was flipped iff its row in ``FF`` is the
    reversal of its row in ``F``, which the first assert checks is the only possibility (every row
    is either identical or reversed, never a different triangle).

    With that mask recovered the two agree **exactly, with no global sign fix**: both libraries
    anchor each component on its lowest-numbered face, so the answer is unique rather than
    determined up to a per-component flip. The second half of the test pins the same statement one
    level up: the face table the mask writes equals ``FF`` element for element, since both write a
    flipped face as the full reversal ``(c, b, a)``.
    """
    vertices_np, faces_np = _triangle_ribbon(1024)
    rng = np.random.default_rng(11)
    scrambled_np = rng.random(faces_np.shape[0]) < 0.5
    flipped_np = faces_np.copy()
    flipped_np[scrambled_np] = flipped_np[scrambled_np][:, ::-1]
    _, faces_wp = numpy_to_warp(vertices_np, flipped_np, device)

    oriented_igl, components_igl = igl.bfs_orient(np.ascontiguousarray(flipped_np, dtype=np.int64))
    oriented_igl = np.asarray(oriented_igl)
    unchanged_igl = (oriented_igl == flipped_np).all(axis=1)
    reversed_igl = (oriented_igl == flipped_np[:, ::-1]).all(axis=1)
    assert bool((unchanged_igl | reversed_igl).all()), "a row is neither kept nor reversed"
    assert np.unique(components_igl).size == 1, "the ribbon is one component"

    mask_wp = od.validation.face_flip_mask(faces_wp).numpy()
    repaired_np = od.repair.make_winding_consistent(faces_wp).numpy().reshape(-1, 3)

    assert np.array_equal(mask_wp, ~unchanged_igl)
    assert np.array_equal(repaired_np, oriented_igl)


@pytest.mark.parity("face_orientation_bits", "trimesh")
@pytest.mark.parity("face_flip_mask", "trimesh")
@pytest.mark.usefixtures("compressed_forest")
def test_face_flip_mask_long_path(device: str) -> None:
    """
    A ribbon whose face-adjacency graph is a path of 8 192 nodes.

    This is the deep-propagation case: an orientation flood fill needs one round per node here,
    while the parity union-find behind
    [`face_orientation_bits`][ordito.validation.face_orientation_bits] is depth-independent. The
    answer is unique because the component representative is the smallest face id, so face 0 keeps
    its winding and every other face is determined relative to it.

    Class A against ``trimesh.repair.fix_winding``, the flood fill the benchmark times. The
    reference *rewrites the mesh* rather than returning bits, so ordito's bits are applied via
    [`make_winding_consistent`][ordito.repair.make_winding_consistent] and the two rewritten face
    arrays compared element for element: both write a flipped face as ``np.fliplr`` of its row. No
    global sign fix is needed: both libraries anchor on the lowest-numbered face of each component,
    so the answer is unique.
    """
    vertices_np, faces_np = _triangle_ribbon(4096)
    rng = np.random.default_rng(7)
    scrambled_np = rng.random(faces_np.shape[0]) < 0.5
    flipped_np = faces_np.copy()
    flipped_np[scrambled_np] = flipped_np[scrambled_np][:, ::-1]
    _, faces_wp = numpy_to_warp(vertices_np, flipped_np, device)

    assert od.validation.is_orientable(faces_wp) is True
    bits_wp, _signed_edges_wp, _signs_wp, _m = od.validation.face_orientation_bits(faces_wp)
    mask_np = od.validation.face_flip_mask(faces_wp).numpy()
    assert np.array_equal(mask_np, bits_wp.numpy().astype(bool))
    bits_bound_wp, _, _, _ = od.validation.face_orientation_bits(
        faces_wp, n_vertices=vertices_np.shape[0]
    )
    assert np.array_equal(bits_bound_wp.numpy(), bits_wp.numpy())
    assert bool(mask_np[0]) is False
    assert np.array_equal(mask_np, scrambled_np != scrambled_np[0])

    # Applying the mask must reproduce the original strip, up to the global flip face 0 anchors.
    repaired_np = od.repair.make_winding_consistent(faces_wp).numpy().reshape(-1, 3)
    expected_np = faces_np[:, ::-1] if scrambled_np[0] else faces_np
    assert np.array_equal(repaired_np, expected_np)
    assert od.validation.is_winding_consistent(faces_wp) is False

    # trimesh reference: its fix_winding is a flood fill over the same face-adjacency graph, and
    # agrees face for face (both anchor on the first face of the component).
    mesh_tm = tm.Trimesh(vertices_np, flipped_np, process=False)
    tm.repair.fix_winding(mesh_tm)
    assert np.array_equal(mesh_tm.faces, repaired_np)
    # ... and so the bits themselves are the faces trimesh chose to flip.
    assert np.array_equal(mask_np, np.any(mesh_tm.faces != flipped_np, axis=1))


def _minimum_forest_flip_mask(faces_np: np.ndarray) -> np.ndarray:
    """
    Build the flip mask over the minimum spanning forest of the manifold edge pairs in NumPy.

    Every edge used by exactly two halfedges joins their faces, keyed by the lower halfedge index
    and signed ``1`` when the two traverse it the same way. Kruskal in key order picks the forest;
    each tree's smallest face keeps its winding and every other face takes its tree path's parity.
    """
    n_faces = faces_np.shape[0]
    tails = faces_np.reshape(-1)
    heads = np.roll(faces_np, -1, axis=1).reshape(-1)
    keys = np.minimum(tails, heads).astype(np.int64) * (tails.max() + 1) + np.maximum(tails, heads)
    order = np.argsort(keys, kind="stable")
    runs, starts, counts = np.unique(keys[order], return_index=True, return_counts=True)
    assert runs.size > 0
    pairs = [
        (order[start], order[start + 1])
        for start, count in zip(starts, counts, strict=True)
        if count == 2
    ]
    pairs.sort(key=min)
    signed_pairs = [(int(h0) // 3, int(h1) // 3, int(tails[h0] == tails[h1])) for h0, h1 in pairs]
    return _minimum_forest_parity(n_faces, signed_pairs)


def _minimum_forest_parity(n_faces: int, signed_pairs: list[tuple[int, int, int]]) -> np.ndarray:
    """
    Build the parity over the minimum spanning forest of signed face pairs listed in key order.

    Kruskal in list order picks the forest; each tree's smallest face is at ``0`` and every other
    face takes its tree path's parity.
    """
    parent = list(range(n_faces))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree: list[list[tuple[int, int]]] = [[] for _ in range(n_faces)]
    for f0, f1, sign in signed_pairs:
        root0, root1 = find(f0), find(f1)
        if root0 == root1:
            continue
        parent[max(root0, root1)] = min(root0, root1)
        tree[f0].append((f1, sign))
        tree[f1].append((f0, sign))
    flip = np.zeros(n_faces, dtype=bool)
    seen = np.zeros(n_faces, dtype=bool)
    for seed in range(n_faces):  # ascending, so each tree is entered at its smallest face
        if seen[seed]:
            continue
        seen[seed] = True
        stack = [seed]
        while stack:
            f = stack.pop()
            for g, sign in tree[f]:
                if not seen[g]:
                    seen[g] = True
                    flip[g] = flip[f] ^ bool(sign)
                    stack.append(g)
    return flip


@pytest.mark.parametrize("mesh_name", ["mobius", "boy_surface", "sphere_irregular"])
@pytest.mark.parametrize("flipped", [False, True], ids=["as_built", "half_flipped"])
def test_orientation_is_the_reproducible_minimum_forest_parity(
    request: pytest.FixtureRequest, mesh_name: str, flipped: bool
) -> None:
    """
    Not a library comparison: under the deterministic setting both orientations are forest parities.

    No consistent winding exists on ``mobius`` / ``boy_surface``, so trimesh's and igl's flood
    fills each answer with their own traversal and no reference computes these; the oracle is the
    contract written out in NumPy. ``face_flip_mask`` is the parity over the minimum spanning
    forest of the edge pairs keyed by their lower halfedge (``_minimum_forest_flip_mask``), and
    ``face_orientation_bits`` the same over its returned adjacency rows keyed by row index
    (``_minimum_forest_parity``), each tree's smallest face at ``0``. On orientable
    ``sphere_irregular`` that is the fast path's answer. Before the forest, a CUDA call raced its
    parity hooks and 26-28 of 30 calls on ``mobius`` gave distinct masks (26 of 30 distinct bits),
    so the repeated calls fail there; CPU was already stable. Non-vacuity: the half-flipped meshes
    flip faces, the non-orientable ones leave adjacency rows unsatisfied, and their repaired
    winding stays inconsistent on the seam.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces_np = np.asarray(mesh_tm.faces)
    if flipped:
        faces_np = _flip_half(faces_np)
    _, faces_wp = numpy_to_warp(mesh_tm.vertices, faces_np, mesh_wp.device)

    mask_np = od.validation.face_flip_mask(faces_wp).numpy()
    for _ in range(3):
        assert np.array_equal(od.validation.face_flip_mask(faces_wp).numpy(), mask_np)
    assert np.array_equal(mask_np, _minimum_forest_flip_mask(faces_np))
    if flipped:
        assert bool(mask_np.any())
    repaired_wp = od.repair.make_winding_consistent(faces_wp)
    assert od.validation.is_winding_consistent(repaired_wp) is (mesh_name == "sphere_irregular")

    orient_wp, signed_edges_wp, signs_wp, m = od.validation.face_orientation_bits(faces_wp)
    orient_np, edges_np, signs_np = orient_wp.numpy(), signed_edges_wp.numpy(), signs_wp.numpy()
    for _ in range(3):
        again_wp, again_edges_wp, again_signs_wp, again_m = od.validation.face_orientation_bits(
            faces_wp
        )
        assert np.array_equal(again_wp.numpy(), orient_np)
        assert np.array_equal(again_edges_wp.numpy(), edges_np)
        assert np.array_equal(again_signs_wp.numpy(), signs_np)
        assert again_m == m
    signed_pairs = [
        (int(f0), int(f1), int(sign)) for (f0, f1), sign in zip(edges_np, signs_np, strict=True)
    ]
    assert np.array_equal(orient_np, _minimum_forest_parity(faces_np.shape[0], signed_pairs))
    if flipped:
        assert bool(orient_np.any())
    frustrated_np = (orient_np[edges_np[:, 0]] ^ orient_np[edges_np[:, 1]]) != signs_np
    assert bool(frustrated_np.any()) is (mesh_name != "sphere_irregular")


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "mobius"])
def test_face_orientation_bits_adjacency_changes_no_answer(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: a supplied face adjacency only spares the sort that pairs the faces.

    All four outputs must match the plain call's, on an orientable mesh and a non-orientable one;
    the returned signed edges are then the supplied table itself.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces_wp = mesh_wp.indices
    adjacency_wp, adjacency_edges_wp = od.adjacency.face_adjacency(faces_wp, return_edges=True)

    plain = od.validation.face_orientation_bits(faces_wp)
    given = od.validation.face_orientation_bits(
        faces_wp, face_adjacency=adjacency_wp, face_adjacency_edges=adjacency_edges_wp
    )
    assert given[3] == plain[3] > 0
    assert given[1] is adjacency_wp
    for given_wp, plain_wp in zip(given[:3], plain[:3], strict=True):
        assert np.array_equal(given_wp.numpy(), plain_wp.numpy())


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_orientation_bits_arrival_order_agree_with_the_deterministic_bits(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: with the setting off, the bits are the deterministic ones up to a flip.

    The oracle for the deterministic bits is ``_minimum_forest_parity`` above. On an orientable,
    connected, half-flipped mesh the potential is unique up to complementing it, so the
    arrival-order bits (``face_orientation_bits`` and ``face_flip_mask``) must equal the
    deterministic ones or their complement, and satisfy every adjacency row.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces_np = _flip_half(np.asarray(mesh_tm.faces))
    _, faces_wp = numpy_to_warp(mesh_tm.vertices, faces_np, mesh_wp.device)
    with od.config.deterministic(True):
        fixed_np = od.validation.face_orientation_bits(faces_wp)[0].numpy()
        fixed_flip_np = od.validation.face_flip_mask(faces_wp).numpy()
    with od.config.deterministic(False):
        orient_wp, signed_edges_wp, signs_wp, _ = od.validation.face_orientation_bits(faces_wp)
        arrival_flip_np = od.validation.face_flip_mask(faces_wp).numpy()
    orient_np, edges_np = orient_wp.numpy(), signed_edges_wp.numpy()
    assert bool(fixed_np.any())
    assert not ((orient_np[edges_np[:, 0]] ^ orient_np[edges_np[:, 1]]) != signs_wp.numpy()).any()
    assert np.array_equal(orient_np, fixed_np) or np.array_equal(orient_np, 1 - fixed_np)
    assert np.array_equal(arrival_flip_np, fixed_flip_np) or np.array_equal(
        arrival_flip_np, ~fixed_flip_np
    )


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("is_watertight", "open3d", "trimesh")
def test_is_watertight_matches_open3d_and_trimesh(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    The composite predicate against Open3D, and its closedness clause against trimesh.

    Class A against open3d, and a definitional claim: this follows Open3D's ``IsWatertight``, not
    trimesh's. The two definitions genuinely differ -- trimesh's ``is_watertight`` is
    edge-manifoldness alone, while Open3D additionally requires vertex-manifoldness *and* the
    absence of self-intersections -- so open3d is the one that pins the semantics.

    Class A against trimesh, on a boolean: trimesh answers only "every edge has two faces". On
    these fixtures, none of which self-intersects, the definitions coincide and the comparisons
    are exact in both directions; where they part is pinned by
    [`test_is_watertight_rejects_self_intersection_like_open3d`], on two interpenetrating boxes
    that trimesh calls watertight and ordito does not. MeshLib's ``isClosed`` is the oracle for
    the closedness clause alone, in the next test.

    Parametrized over closed and open fixtures so both answers appear, and the fixture class is
    asserted too: a predicate agreeing with the references for the wrong reason still has to agree
    with the fixture table, which is maintained independently.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    watertight_wp = od.validation.is_watertight(mesh_wp.points, mesh_wp.indices)
    watertight_o3d = trimesh_to_open3d(mesh_tm).is_watertight()

    assert watertight_wp == watertight_o3d
    assert watertight_o3d == (mesh_name in CLOSED_MESHES)
    assert watertight_wp == bool(mesh_tm.is_watertight)


@pytest.mark.parity("is_watertight", "open3d")
@pytest.mark.parity("is_vertex_manifold", "igl")
def test_is_watertight_ignores_an_unreferenced_vertex_like_open3d(device: str) -> None:
    """
    Class A: a closed box carrying one vertex no face uses, inside ``[0, max(faces)]``.

    The two references split on it and ordito follows each where its docstring says: Open3D calls
    the mesh watertight (an unused vertex is not part of the surface), and so must
    ``is_watertight``; libigl calls that vertex non-manifold, and so does ``is_vertex_manifold``.
    The case a caller meets is a hole filled in place without compacting the vertex buffer. The
    control arm (the same box without the extra vertex) answers ``True`` for both, so the split is
    the extra vertex and nothing else.
    """
    box_tm = tm.creation.box()
    vertices_np = np.insert(box_tm.vertices, 3, [5.0, 5.0, 5.0], axis=0)
    faces_np = np.where(box_tm.faces >= 3, box_tm.faces + 1, box_tm.faces)
    loose_tm = tm.Trimesh(vertices_np, faces_np, process=False)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)

    assert trimesh_to_open3d(loose_tm).is_watertight() is True
    assert od.validation.is_watertight(vertices_wp, faces_wp) is True
    assert bool(np.asarray(igl.is_vertex_manifold(faces_np.astype(np.int64))).all()) is False
    assert od.validation.is_vertex_manifold(faces_wp) is False

    box_vertices_wp, box_faces_wp = numpy_to_warp(box_tm.vertices, box_tm.faces, device)
    assert od.validation.is_watertight(box_vertices_wp, box_faces_wp) is True
    assert od.validation.is_vertex_manifold(box_faces_wp) is True


@pytest.mark.parametrize("mesh_name", ["tangled_boxes", "bohemian_dome", "boy_surface"])
@pytest.mark.parity("is_watertight", "open3d")
def test_is_watertight_rejects_self_intersection_like_open3d(
    request: pytest.FixtureRequest, device: str, mesh_name: str
) -> None:
    """
    Class A against open3d: the self-intersection clause, the half of its definition trimesh lacks.

    Each input is closed, edge-manifold and vertex-manifold with **zero** boundary edges -- every
    precondition asserted first, so the ``False`` can only come from the self-intersection clause
    -- and ``trimesh.is_watertight`` calls each watertight, because its definition is "every edge
    has exactly two faces" and stops there. Open3D does not, and neither may ordito: these are the
    only cases in the module that separate the two definitions, and without them the parametrized
    test above would be satisfied by an edge-manifold check alone. The assert pins ordito and
    Open3D together against trimesh rather than merely restating a convention.

    Two interpenetrating unit boxes alone would let an implementation that rejected any
    multi-component input pass for the wrong reason, so the Bohemian dome and Boy's surface --
    single connected surfaces that pass through themselves, the only inputs in the suite of that
    class, which is what their docstrings in ``tests/conftest.py`` say they are for -- sit beside
    them.
    """
    if mesh_name == "tangled_boxes":
        mesh_tm = _tangled_boxes()
        vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
        mesh_wp = wp.Mesh(points=vertices_wp, indices=faces_wp)
    else:
        mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)

    assert od.validation.is_edge_manifold(mesh_wp.indices, allow_boundary_edges=False) is True
    assert od.validation.is_vertex_manifold(mesh_wp.indices) is True
    assert int(od.boundary.boundary_edges(mesh_wp.points, mesh_wp.indices).shape[0]) == 0
    assert od.validation.is_self_intersecting(mesh_wp) is True

    assert od.validation.is_watertight(mesh_wp.points, mesh_wp.indices) is False
    assert trimesh_to_open3d(mesh_tm).is_watertight() is False
    assert bool(mesh_tm.is_watertight) is True  # trimesh's weaker definition


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity(
    "is_watertight",
    "meshlib",
    benchmarked=False,
    reason="MeshTopology.isClosed reads closedness off half-edge state the mesh already holds, "
    "so a timed row would price a cached lookup against ordito's edge census plus "
    "self-intersection pass; it is the oracle for the closedness clause only.",
)
def test_is_watertight_closedness_clause_matches_meshlib(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B: ``MeshTopology.isClosed`` is the *closedness* clause of ordito's definition.

    The named transform is which clause is being compared. ordito follows Open3D -- edge-manifold
    without boundary, vertex-manifold, and no self-intersection -- where ``isClosed`` answers only
    "every edge has two faces", trimesh's weaker definition. On these fixtures, none of which
    self-intersects, the three definitions coincide and the comparison is exact in both directions.

    Where they part is asserted here rather than left to the docstring, on the same two
    interpenetrating boxes [`test_is_watertight_rejects_self_intersection_like_open3d`] uses:
    ``isClosed`` reads **True** and ordito reads ``False``. So MeshLib is the oracle for the
    closedness clause and open3d stays the oracle for the composite predicate.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh_ml = trimesh_to_meshlib(mesh_tm)

    closed_ml = mesh_ml.topology.isClosed()
    assert closed_ml == (mesh_name in CLOSED_MESHES)
    assert od.validation.is_watertight(mesh_wp.points, mesh_wp.indices) == closed_ml
    assert od.validation.is_edge_manifold(mesh_wp.indices, allow_boundary_edges=False) == closed_ml

    tangled_tm = _tangled_boxes()
    vertices_wp, faces_wp = numpy_to_warp(tangled_tm.vertices, tangled_tm.faces, mesh_wp.device)
    # The clause MeshLib does not carry: closed, and still not watertight under Open3D's definition.
    assert trimesh_to_meshlib(tangled_tm).topology.isClosed() is True
    assert od.validation.is_watertight(vertices_wp, faces_wp) is False


@pytest.mark.parametrize("mesh_name", [*MESHES, "mobius", "boy_surface", "bohemian_dome"])
def test_is_watertight_calls_a_mesh_factory_only_past_the_manifold_tests(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: a ``mesh=`` callable gives the answer a ``wp.Mesh`` does, lazily.

    ``test_is_watertight_matches_open3d_and_trimesh`` carries the oracle. The factory must
    be called at most once, exactly when both manifold tests pass -- the edge test stops ``mobius``
    and the open fixtures before it, and the closed ``boy_surface`` / ``bohemian_dome`` reach the
    broad phase -- and on the CPU alone: the CUDA walk builds a tree of its own.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    calls: list[int] = []

    def factory() -> wp.Mesh:
        calls.append(1)
        return mesh_wp

    answer = od.validation.is_watertight(mesh_wp.points, mesh_wp.indices, mesh=factory)
    assert answer == od.validation.is_watertight(mesh_wp.points, mesh_wp.indices, mesh=mesh_wp)
    reaches_broad_phase = od.validation.is_edge_manifold(
        mesh_wp.indices, allow_boundary_edges=False
    ) and od.validation.is_vertex_manifold(mesh_wp.indices)
    assert len(calls) == int(reaches_broad_phase and mesh_wp.device.is_cpu)


@pytest.mark.parametrize("mesh_name", [*MESHES, "torus_irregular_holes"])
@pytest.mark.parity("face_watertight_mask", "trimesh")
def test_face_watertight_mask_broken_faces_reference(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B (complement, then sort): trimesh reports the *broken* faces, this the good ones.

    Two named transforms -- invert the mask to indices, and sort both sides, since neither
    library defines the order. Non-vacuous: the open fixtures have broken faces along their rims
    (asserted), and the closed one has none, so both answers are covered.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mask_wp = od.validation.face_watertight_mask(mesh_wp.indices)
    # Faces breaking watertightness are the complement of the mask (trimesh's broken_faces).
    broken_ours = np.flatnonzero(~mask_wp.numpy())
    broken_tm = np.asarray(tm_repair.broken_faces(mesh_tm), dtype=np.int64)
    assert (broken_tm.size > 0) is (mesh_name not in CLOSED_MESHES)
    assert np.array_equal(np.sort(broken_ours), np.sort(broken_tm))


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("is_volume", "trimesh")
def test_is_volume(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A on a boolean: trimesh's conjunction, cross-checked against the fixture's own class.

    Asserting both means a predicate agreeing with trimesh for the wrong reason still has to
    agree with the fixture table, which is maintained independently.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    volume_wp = od.validation.is_volume(mesh_wp.points, mesh_wp.indices)
    assert volume_wp == bool(mesh_tm.is_volume)
    assert volume_wp == (mesh_name in CLOSED_MESHES)


def test_is_volume_inward_normals(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A: reversing every face keeps it watertight and consistent, but flips the volume's sign.

    This is the clause that distinguishes ``is_volume`` from ``is_watertight``, and the only
    fixture state that isolates it -- the mesh passes every other check in the module.
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_inward = mesh_tm.faces[:, ::-1].copy()  # reverse every face -> inward-facing normals
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, faces_inward, mesh_wp.device)
    mesh_inward_tm = tm.Trimesh(vertices=mesh_tm.vertices, faces=faces_inward, process=False)
    # Still watertight and winding-consistent, but the enclosed signed volume is negative.
    volume_wp = od.validation.is_volume(vertices_wp, faces_wp)
    assert volume_wp == bool(mesh_inward_tm.is_volume)
    assert volume_wp is False


def test_empty_mesh(device: str) -> None:
    """Not a library comparison: every predicate's and every mask's answer on zero faces."""
    vertices_wp = warp_empty(0, wp.vec3, device)
    faces_wp = warp_empty(0, wp.int32, device)
    assert od.validation.is_edge_manifold(faces_wp, allow_boundary_edges=True) is True
    assert od.validation.is_edge_manifold(faces_wp, allow_boundary_edges=False) is True
    assert od.validation.is_vertex_manifold(faces_wp) is True
    assert od.validation.is_orientable(faces_wp) is True
    assert od.validation.is_winding_consistent(faces_wp) is True
    assert od.validation.is_volume(vertices_wp, faces_wp) is False
    assert od.measures.euler_characteristic(faces_wp) == 0
    assert od.validation.edge_manifold_mask(faces_wp).size == 0
    assert od.validation.vertex_manifold_mask(vertices_wp, faces_wp).size == 0
    assert od.validation.edge_winding_consistent_mask(faces_wp).size == 0
    assert od.validation.face_self_intersecting_mask(vertices_wp, faces_wp).size == 0
    assert od.validation.face_watertight_mask(faces_wp).size == 0
    assert od.validation.face_flip_mask(faces_wp).size == 0
    assert od.validation.face_defective_mask(vertices_wp, faces_wp).shape == (0,)
    assert od.validation.is_watertight(vertices_wp, faces_wp) is True


def test_single_triangle_has_no_adjacency_to_test(device: str) -> None:
    """
    Not a library comparison: a lone face's adjacency-based answers on an empty adjacency.

    trimesh and open3d agree on these answers but take no comparable path. One triangle has faces
    and no shared edge, so the winding mask has no edge group (empty), the orientation bits are a
    zero for the face with an empty signed graph, and the vertex-manifold test on a supplied empty
    adjacency pair is ``True``. ``is_self_intersecting`` short-circuits below two faces, which is
    exercised here because a ``warp.Mesh`` with zero triangles corrupts CUDA state when its BVH is
    built (a bug through Warp 1.20, independent of ordito). A collision budget below one raises once
    there are two faces to test.
    """
    vertices_wp = wp.array(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        dtype=wp.vec3,
        device=device,
    )
    faces_wp = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    winding_wp = od.validation.edge_winding_consistent_mask(faces_wp)
    assert winding_wp.shape == (0,)
    assert winding_wp.dtype == wp.bool
    orient_wp, signed_edges_wp, signs_wp, m = od.validation.face_orientation_bits(faces_wp)
    assert orient_wp.numpy().tolist() == [0]
    assert signed_edges_wp.shape == (0, 2)
    assert signs_wp.shape == (0,)
    assert m == 0
    no_pairs_wp = odt.empty_2d((0, 2), wp.int32, device=device)
    assert od.validation.is_vertex_manifold(
        faces_wp, face_adjacency=no_pairs_wp, face_adjacency_edges=no_pairs_wp
    )
    assert (
        od.validation.is_self_intersecting(wp.Mesh(points=vertices_wp, indices=faces_wp)) is False
    )


@pytest.mark.parametrize("mesh_name", MESHES)
def test_precomputed_inputs_give_the_same_answer(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: a precomputed ``mesh=``, adjacency or edge table changes nothing.

    ``mesh=`` spares the broad phase a BVH build, in both entry points that build one: the per-face
    mask and the whole-mesh predicate it feeds. A supplied face adjacency spares
    ``is_vertex_manifold`` its pairing sort -- given half the pair, it raises the shared
    ``adjacency.require_paired_adjacency`` message every caller of that resolver reports -- and
    ``edges=`` spares ``is_volume`` its edge table. Asserted exactly, over closed and open
    fixtures, so ``is_watertight`` and ``is_volume`` return both answers across the
    parametrization rather than one constant.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    prebuilt_wp = wp.Mesh(points=mesh_wp.points, indices=mesh_wp.indices)
    adjacency, adjacency_edges = od.adjacency.face_adjacency(mesh_wp.indices, return_edges=True)
    assert od.validation.is_vertex_manifold(
        mesh_wp.indices, face_adjacency=adjacency, face_adjacency_edges=adjacency_edges
    ) == od.validation.is_vertex_manifold(mesh_wp.indices)
    with pytest.raises(ValueError, match="both be provided or both omitted"):
        od.validation.is_vertex_manifold(mesh_wp.indices, face_adjacency=adjacency)
    edges = od.edges.faces_to_edges(mesh_wp.indices)
    assert od.validation.is_volume(
        mesh_wp.points, mesh_wp.indices, edges=edges
    ) == od.validation.is_volume(mesh_wp.points, mesh_wp.indices)

    assert np.array_equal(
        od.validation.face_self_intersecting_mask(mesh_wp.points, mesh_wp.indices).numpy(),
        od.validation.face_self_intersecting_mask(
            mesh_wp.points, mesh_wp.indices, mesh=prebuilt_wp
        ).numpy(),
    )
    assert od.validation.is_watertight(
        mesh_wp.points, mesh_wp.indices
    ) == od.validation.is_watertight(mesh_wp.points, mesh_wp.indices, mesh=prebuilt_wp)


def test_face_defective_mask_flags_the_thin_face(
    device: str, t_vertex_patch: tuple[np.ndarray, np.ndarray]
) -> None:
    vertices_np, faces_np = t_vertex_patch
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    bad_np = od.validation.face_defective_mask(vertices_wp, faces_wp, min_quality=0.2).numpy()
    # The sliver (1, 4, 2) is the last face, and it is the only thin one.
    assert bad_np[-1]
    assert bad_np.sum() == 1


def test_face_defective_mask_flags_the_misoriented_face(device: str) -> None:
    """One face wound the wrong way in a consistent patch reads 180 degrees off the consensus."""
    n = 5
    i_grid, j_grid = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    vertices_np = np.column_stack(
        [i_grid.ravel().astype(np.float64), j_grid.ravel().astype(np.float64), np.zeros(n * n)]
    )
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            faces += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    faces_np = np.ascontiguousarray(faces, dtype=np.int32)
    # A grid rather than a three-triangle strip: the criterion compares a face against the *sum* of
    # its neighbours' normals, and on a strip the flipped face's own neighbours have only it to
    # agree with, so they would be flagged too.
    target = faces_np.shape[0] // 2
    faces_np[target] = faces_np[target][::-1]

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    bad_np = od.validation.face_defective_mask(
        vertices_wp, faces_wp, min_quality=None, max_normal_angle=60.0
    ).numpy()
    assert np.array_equal(np.flatnonzero(bad_np), np.array([target]))


def test_face_defective_mask_all_criteria_disabled_and_invalid(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a parity assert: with every criterion off nothing is flagged, and each guard raises.

    Each angle must lie in its documented range, and an unknown ``normal_criterion`` raises,
    naming the options.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    bad_np = od.validation.face_defective_mask(
        mesh_wp.points, mesh_wp.indices, min_quality=None, max_normal_angle=None
    ).numpy()
    assert not bad_np.any()
    with pytest.raises(ValueError, match="max_fold_angle must be in"):
        od.validation.face_defective_mask(mesh_wp.points, mesh_wp.indices, max_fold_angle=200.0)
    with pytest.raises(ValueError, match="max_normal_angle must be in"):
        od.validation.face_defective_mask(mesh_wp.points, mesh_wp.indices, max_normal_angle=0.0)
    with pytest.raises(ValueError, match="'consensus' or 'meshlab'"):
        od.validation.face_defective_mask(
            mesh_wp.points,
            mesh_wp.indices,
            max_normal_angle=60.0,
            normal_criterion="pairwise",  # pyright: ignore[reportArgumentType]
        )


@pytest.mark.parity("face_defective_mask", "pymeshlab")
def test_face_defective_mask_matches_pymeshlab_on_folds(
    device: str, folded_patch: tuple[np.ndarray, np.ndarray]
) -> None:
    """
    Class B (compare detection): MeshLab flips the fold where this deletes it.

    ``compute_selection_bad_faces(select_folded_faces=True)`` is a fold criterion at the same
    nominal threshold, and it reports a selection rather than editing the mesh — which makes it the
    oracle for ``face_defective_mask``'s fold gate even though ``meshing_remove_folded_faces`` and
    ``remove_folded_faces`` then do different things with the answer. Its angle is not exactly the
    dihedral (measured on single hinges: a 135 degree pair stays selected up to a threshold of 142,
    a 126.87 degree one only to 124), so the agreement asserted is on a fold far from the
    threshold, not at it.

    Non-vacuity: only the *culprit* of the fold is flagged (the last face), not the good face on
    the other side of the edge, so the selection is neither empty nor everything.
    """
    vertices_np, faces_np = folded_patch
    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(ml.Mesh(vertices_np, np.ascontiguousarray(faces_np, dtype=np.int32)))
    meshset_pml.compute_selection_bad_faces(
        usear=False, usenf=False, select_folded_faces=True, folded_faces_angle_threshold=160.0
    )
    selected_pml = meshset_pml.current_mesh().face_selection_array()

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    folded_np = od.validation.face_defective_mask(
        vertices_wp, faces_wp, min_quality=None, max_fold_angle=160.0
    ).numpy()
    assert np.array_equal(folded_np.astype(bool), np.array([False, False, True]))
    assert np.array_equal(folded_np.astype(bool), selected_pml.astype(bool))


@pytest.mark.parity("face_defective_mask", "pymeshlab")
@pytest.mark.parametrize("mesh_name", ["reversed_icosphere", "sphere_irregular", "saddle_graded"])
def test_face_defective_mask_meshlab_normal_criterion_matches_meshlab(
    request: pytest.FixtureRequest, device: str, mesh_name: str
) -> None:
    """
    Class A: ``normal_criterion="meshlab"`` is MeshLab's ``nfratio``, face for face.

    MeshLab selects a face when the angle to any edge-neighbour exceeds the threshold, so on an
    icosphere with one face reversed it selects the culprit and its three neighbours at every
    threshold, where the default consensus criterion selects the culprit alone -- both asserted, so
    the default's documented difference stays pinned. The irregular fixtures add selections of
    every size: on ``saddle_graded`` (a rim, whose faces have fewer neighbours) and
    ``sphere_irregular`` the counts run from a few faces to most of the mesh across the thresholds,
    and each is asserted non-trivial.
    """
    if mesh_name == "reversed_icosphere":
        sphere_tm = tm.creation.icosphere(subdivisions=3)
        faces_np = sphere_tm.faces.copy()
        faces_np[7] = faces_np[7][::-1]
        mesh_tm = tm.Trimesh(sphere_tm.vertices, faces_np, process=False)
        vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, faces_np, device)
        thresholds = (30.0, 60.0, 90.0)
    else:
        mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
        vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
        # Thresholds spanning each fixture's dihedrals: the saddle is smooth (none past 10).
        thresholds = (2.0, 3.0, 5.0) if mesh_name == "saddle_graded" else (10.0, 20.0, 45.0)
    n_faces = len(mesh_tm.faces)
    for angle in thresholds:
        meshset_pml = trimesh_to_pymeshlab(mesh_tm)
        meshset_pml.compute_selection_bad_faces(usear=False, usenf=True, nfratio=angle)
        selected_pml = meshset_pml.current_mesh().face_selection_array()
        assert 0 < selected_pml.sum() < n_faces  # non-vacuity: a partial selection
        selected_wp = od.validation.face_defective_mask(
            vertices_wp,
            faces_wp,
            min_quality=None,
            max_normal_angle=angle,
            normal_criterion="meshlab",
        ).numpy()
        assert np.array_equal(selected_wp, selected_pml)
        if mesh_name == "reversed_icosphere":
            adjacency_np = mesh_tm.face_adjacency
            neighbourhood = {7, *adjacency_np[(adjacency_np == 7).any(axis=1)].ravel().tolist()}
            assert set(np.flatnonzero(selected_pml).tolist()) == neighbourhood
            consensus_wp = od.validation.face_defective_mask(
                vertices_wp, faces_wp, min_quality=None, max_normal_angle=angle
            ).numpy()
            assert np.flatnonzero(consensus_wp).tolist() == [7]


def _hinge_fan_np(angles_deg: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """
    Build one independent hinged triangle pair per requested dihedral angle, spaced 3 units apart.

    Each pair shares one edge and nothing else, so the fold angle is prescribed exactly and no pair
    can be confused with another -- which is what separates a dihedral criterion from a proximity
    one (see [`test_remove_folded_faces_matches_meshlib`]).
    """
    vertices, faces = [], []
    for index, angle in enumerate(angles_deg):
        origin = np.array([3.0 * index, 0.0, 0.0])
        tilt = np.radians(180.0 - angle)
        base = len(vertices)
        vertices += [
            origin,
            origin + np.array([0.0, 1.0, 0.0]),
            origin + np.array([1.0, 0.0, 0.0]),
            origin + np.array([np.cos(tilt), 0.0, np.sin(tilt)]),
        ]
        faces += [[base, base + 2, base + 1], [base, base + 1, base + 3]]
    return np.array(vertices, dtype=np.float64), np.array(faces, dtype=np.int32)


@pytest.mark.parametrize("threshold", [160.0, 120.0])
@pytest.mark.parity("face_defective_mask", "meshlib")
def test_face_defective_mask_matches_meshlib(
    device: str, threshold: float, folded_patch: tuple[np.ndarray, np.ndarray]
) -> None:
    """
    Class B (compare detection): ``findOverlappingTris`` under the named angle-to-dot transform.

    MeshLib parameterizes a fold by the **dot product** of the two normals where ordito takes the
    dihedral angle in degrees, so the transform is ``maxNormalDot = cos(radians(angle))``: its own
    default of ``-0.99`` is 171.9 degrees, not ordito's 160. Fed that, the two agree face for face
    on a fan of seven independently hinged pairs spanning 10 to 175 degrees, at both thresholds.

    ``findNotSmoothFaces`` is **not** the pairing, and that was measured: it reports **zero** faces
    on this fan at every ``minAngle`` from 0.1 to 3.0 radians, so a comparison built on it would
    pass vacuously against any implementation.

    Two conventions the fan is shaped around. MeshLib is **inclusive at the threshold** where
    ordito is strict (pinned on exact inputs by
    ``test_face_defective_mask_fold_gate_is_strict_at_an_exact_threshold``), so no fixture angle
    sits on a threshold used here. And MeshLib's criterion
    is *proximity plus antiparallel normals*, not adjacency: on the three-face
    ``folded_patch`` it flags all three faces because the folded apex triangle lies over both quad
    halves, where ordito flags only the one face whose dihedral exceeds the threshold. That
    divergence is asserted below rather than avoided, since it is the reason the fan exists.
    """
    fan_angles = (10.0, 60.0, 100.0, 140.0, 150.0, 165.0, 175.0)
    vertices_np, faces_np = _hinge_fan_np(fan_angles)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)

    folded_wp = od.validation.face_defective_mask(
        vertices_wp, faces_wp, min_quality=None, max_fold_angle=threshold
    ).numpy()

    settings_ml = mm.FindOverlappingSettings()
    settings_ml.maxNormalDot = float(np.cos(np.radians(threshold)))
    mesh_ml = numpy_to_meshlib(vertices_np, faces_np)
    folded_ml = meshlib_bitset_to_numpy(
        mm.findOverlappingTris(mm.MeshPart(mesh_ml), settings_ml), faces_np.shape[0]
    )

    n_folded = 2 * sum(angle > threshold for angle in fan_angles)
    assert int(folded_ml.sum()) == n_folded  # non-vacuity: neither empty nor everything
    assert np.array_equal(folded_wp, folded_ml)

    # The divergence the fan avoids: proximity, not adjacency, so an apex over two faces flags both.
    patch_vertices_np, patch_faces_np = folded_patch
    patch_vertices_wp, patch_faces_wp = numpy_to_warp(patch_vertices_np, patch_faces_np, device)
    patch_wp = od.validation.face_defective_mask(
        patch_vertices_wp, patch_faces_wp, min_quality=None, max_fold_angle=threshold
    ).numpy()
    patch_ml = meshlib_bitset_to_numpy(
        mm.findOverlappingTris(
            mm.MeshPart(numpy_to_meshlib(patch_vertices_np, patch_faces_np)), settings_ml
        ),
        patch_faces_np.shape[0],
    )
    assert int(patch_wp.sum()) == 1
    assert int(patch_ml.sum()) == 3


@pytest.mark.parametrize(
    ("apex", "threshold", "folded_wp", "folded_ml"),
    [
        pytest.param((0.5, 1.0, 0.0), 180.0, False, True, id="180-at"),
        pytest.param((0.5, 1.0, 0.0), 179.99, True, True, id="180-below"),
        pytest.param((0.5, 0.0, -1.0), 90.0, False, True, id="90-at"),
    ],
)
def test_face_defective_mask_fold_gate_is_strict_at_an_exact_threshold(
    device: str,
    apex: tuple[float, float, float],
    threshold: float,
    folded_wp: bool,
    folded_ml: bool,
) -> None:
    """
    Class D (a convention, measured): at a dihedral sitting exactly on the threshold MeshLib flags.

    Only two thresholds survive the degrees-to-cosine conversion exactly: 180 (``cos(pi) == -1``,
    a pair folded flat back over itself, whose ``atan2`` angle is exactly pi in ``float32``) and 90
    (axis-aligned normals, dot exactly 0). On both MeshLib's ``findOverlappingTris``
    (``maxNormalDot = cos(threshold)``) flags the pair: its test is ``dot <= maxNormalDot``.
    Ordito's is a strict ``angle > threshold``, which is what its docstring says ("more than"),
    and the only other library with a dihedral fold threshold agrees at 180: pymeshlab's
    ``compute_selection_bad_faces(folded_faces_angle_threshold=)`` selects the flat fold at every
    threshold up to 179 and at 180 not. (pymeshlab is no witness elsewhere: its fold angle is not
    the dihedral -- a 135 degree hinge stays selected up to a threshold of 142, a 126.87 degree one
    only to 124, a 90 degree one never -- and trimesh has no fold test, only
    ``face_adjacency_angles``.) At 90 ordito's second half, "this face faces against its
    neighbourhood", is ``0 < 0`` and also refuses, so the 90 case is MeshLib's inclusivity alone.

    The 179.99 case is the regression: the gate was on the angle's ``float32`` cosine, flat at pi,
    so every threshold above ~179.98 degrees rounded to ``-1`` and the flat fold was flagged by
    MeshLib and pymeshlab and by nothing here.
    """
    vertices_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], apex])
    faces_np = np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    mask_wp = od.validation.face_defective_mask(
        vertices_wp, faces_wp, min_quality=None, max_fold_angle=threshold
    ).numpy()

    settings_ml = mm.FindOverlappingSettings()
    settings_ml.maxNormalDot = float(np.cos(np.radians(threshold)))
    mask_ml = meshlib_bitset_to_numpy(
        mm.findOverlappingTris(mm.MeshPart(numpy_to_meshlib(vertices_np, faces_np)), settings_ml),
        faces_np.shape[0],
    )
    # Two faces, each the other's whole neighbourhood: a fold flags both or neither.
    assert np.array_equal(mask_wp, np.full(2, folded_wp))
    assert np.array_equal(mask_ml, np.full(2, folded_ml))


@pytest.mark.parametrize(
    "mesh_name", ["sphere_irregular", "saddle_graded", "mobius", "boy_surface"]
)
def test_validation_functions_take_precomputed_mates(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: given ``mates`` reproduce what each predicate derives itself.

    The derived answers are pinned to the reference libraries above; this pins the ``mates``
    keyword to them over a closed, an open and two non-orientable fixtures, so each predicate
    sees both of its answers across the set. ``face_flip_mask`` is compared on all four: under the
    deterministic setting the tests run with, its bits on a non-orientable mesh repeat too.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    mates_wp = od.halfedge.halfedge_mates(faces_wp, vertices_wp.size)
    verdicts = {
        "is_vertex_manifold": (
            od.validation.is_vertex_manifold(faces_wp),
            od.validation.is_vertex_manifold(faces_wp, mates=mates_wp),
        ),
        "is_winding_consistent": (
            od.validation.is_winding_consistent(faces_wp),
            od.validation.is_winding_consistent(faces_wp, mates=mates_wp),
        ),
        "is_orientable": (
            od.validation.is_orientable(faces_wp),
            od.validation.is_orientable(faces_wp, mates=mates_wp),
        ),
        "is_watertight": (
            od.validation.is_watertight(vertices_wp, faces_wp),
            od.validation.is_watertight(vertices_wp, faces_wp, mates=mates_wp),
        ),
        "is_volume": (
            od.validation.is_volume(vertices_wp, faces_wp),
            od.validation.is_volume(vertices_wp, faces_wp, mates=mates_wp),
        ),
    }
    for name, (derived, supplied) in verdicts.items():
        assert supplied == derived, name
    masks = {
        "edge_manifold_mask": (
            od.validation.edge_manifold_mask(faces_wp),
            od.validation.edge_manifold_mask(faces_wp, mates=mates_wp),
        ),
        "vertex_manifold_mask": (
            od.validation.vertex_manifold_mask(vertices_wp, faces_wp),
            od.validation.vertex_manifold_mask(vertices_wp, faces_wp, mates=mates_wp),
        ),
        "face_defective_mask": (
            od.validation.face_defective_mask(vertices_wp, faces_wp),
            od.validation.face_defective_mask(vertices_wp, faces_wp, mates=mates_wp),
        ),
    }
    masks["face_flip_mask"] = (
        od.validation.face_flip_mask(faces_wp),
        od.validation.face_flip_mask(faces_wp, mates=mates_wp),
    )
    for name, (derived_wp, supplied_wp) in masks.items():
        assert np.array_equal(supplied_wp.numpy(), derived_wp.numpy()), name
