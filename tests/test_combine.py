"""Regression tests for ``ordito.combine``."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import cast

import manifold3d as m3
import numpy as np
import pytest
import pytorch3d.structures as p3d_structures
import trimesh as tm
import warp as wp
from meshlib import mrmeshpy as mm
from scipy.spatial import cKDTree

import ordito as od
from tests.comparisons import assert_provenance_describes, same_partition
from tests.conftest import CLOSED_MESHES
from tests.conversions import (
    meshlib_bitset_to_numpy,
    meshlib_to_trimesh,
    numpy_to_warp,
    open3d_to_trimesh,
    trimesh_to_meshlib,
    trimesh_to_open3d,
    trimesh_to_pymeshlab,
    trimesh_to_pytorch3d,
    warp_empty,
)

MeshPair = tuple[tm.Trimesh, wp.Mesh]


@pytest.fixture
def three_parts(
    sphere_irregular: MeshPair, saddle_graded: MeshPair, torus_irregular: MeshPair
) -> list[MeshPair]:
    """Return the three disjoint fixtures the multi-part tests combine."""
    return [sphere_irregular, saddle_graded, torus_irregular]


def _concatenate_parts(parts: Sequence[MeshPair]) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    return od.combine.concatenate([(mesh_wp.points, mesh_wp.indices) for _, mesh_wp in parts])


@pytest.mark.parity("concatenate", "trimesh")
@pytest.mark.parametrize(
    "n_parts",
    [1, 3, od.array.PACK_SEGMENTS_KERNEL_FROM - 1, od.array.PACK_SEGMENTS_KERNEL_FROM],
    ids=["one_mesh", "three_meshes", "below_cpu_one_launch", "cpu_one_launch"],
)
def test_concatenate_meshes(three_parts: list[MeshPair], n_parts: int) -> None:
    """
    Class A: meshes packed against ``trimesh.util.concatenate``, positions and indices.

    The index *offsetting* is the whole operation, so comparing elementwise rather than as a
    set is the point: a wrong offset would still give a valid-looking mesh with the right
    counts. The one-mesh arm checks that a one-element list comes back with the input's own
    values, not merely an equivalent mesh. The last two arms cycle the three fixtures to either
    side of the piece count from which the CPU packs in one launch too.
    """
    parts = list(itertools.islice(itertools.cycle(three_parts), n_parts))
    concat_tm = tm.util.concatenate([mesh_tm for mesh_tm, _ in parts])
    assert isinstance(concat_tm, tm.Trimesh)
    concat_vertices_wp, concat_faces_wp = _concatenate_parts(parts)
    assert np.allclose(concat_vertices_wp.numpy(), concat_tm.vertices)
    assert np.array_equal(concat_faces_wp.numpy(), concat_tm.faces.reshape(-1))


@pytest.mark.parity("concatenate", "trimesh")
def test_concatenate_many_small_meshes(device: str) -> None:
    """
    Class A: forty small boxes, a vertex-only piece and an empty one against ``trimesh``.

    Past the CPU's piece count, so both devices take the one-launch packing, and the vertex-only
    and empty pieces put records with nothing to copy, and a shift over no faces, in its table.
    """
    rng = np.random.default_rng(41)
    boxes_tm = [
        tm.creation.box(bounds=[corner, corner + 1.0]) for corner in rng.random((40, 3)) * 10.0
    ]
    pieces_wp = [numpy_to_warp(box_tm.vertices, box_tm.faces, device) for box_tm in boxes_tm]
    lone_np = rng.random((5, 3))
    pieces_wp.insert(
        3, (wp.array(lone_np, dtype=wp.vec3, device=device), warp_empty(0, wp.int32, device))
    )
    pieces_wp.insert(7, (warp_empty(0, wp.vec3, device), warp_empty(0, wp.int32, device)))
    concat_tm = tm.util.concatenate(boxes_tm)
    assert isinstance(concat_tm, tm.Trimesh)
    vertices_np = np.concatenate([concat_tm.vertices[:24], lone_np, concat_tm.vertices[24:]])
    faces_np = np.where(concat_tm.faces >= 24, concat_tm.faces + 5, concat_tm.faces)

    vertices_wp, faces_wp = od.combine.concatenate(pieces_wp)
    assert np.allclose(vertices_wp.numpy(), vertices_np)
    assert np.array_equal(faces_wp.numpy(), faces_np.reshape(-1))


@pytest.mark.parity("concatenate", "meshlib")
def test_concatenate_matches_meshlib(request: pytest.FixtureRequest) -> None:
    """
    Class A on both buffers: ``mergeMeshes`` offsets the same indices into the same order.

    Its argument is a ``std_vector_std_shared_ptr_Mesh`` -- a vector of *shared pointers*, which
    pybind11 fills from plain ``Mesh`` objects, so the meshes have to be built first and appended
    rather than constructed inline. It returns a new mesh and mutates none of its inputs, which is
    unusual enough in this library to be worth stating.

    The comparison is element-wise rather than set-wise for the reason the trimesh pairing above
    gives: the index *offsetting* is the whole operation, and a wrong offset still yields a
    valid-looking mesh with the right counts. Both sides land on 1 656 vertices and 3 174 faces from
    ``sphere_irregular`` and ``saddle_graded`` here, with identical positions and identical faces.

    The fixtures are disjoint on purpose -- ``mergeMeshes`` does not weld, and neither does
    ``concatenate``; overlapping inputs would compare two different de-duplication policies rather
    than two concatenations.
    """
    mesh_a_tm, mesh_a_wp = request.getfixturevalue("sphere_irregular")
    mesh_b_tm, mesh_b_wp = request.getfixturevalue("saddle_graded")

    concat_vertices_wp, concat_faces_wp = od.combine.concatenate(
        [(mesh_a_wp.points, mesh_a_wp.indices), (mesh_b_wp.points, mesh_b_wp.indices)]
    )

    meshes_ml = mm.std_vector_std_shared_ptr_Mesh()
    for mesh_tm in (mesh_a_tm, mesh_b_tm):
        meshes_ml.append(trimesh_to_meshlib(mesh_tm))
    merged_tm = meshlib_to_trimesh(mm.mergeMeshes(meshes_ml))

    n_vertices = mesh_a_tm.vertices.shape[0] + mesh_b_tm.vertices.shape[0]
    assert merged_tm.vertices.shape[0] == n_vertices  # non-vacuity: nothing was welded away
    assert merged_tm.faces.shape[0] == mesh_a_tm.faces.shape[0] + mesh_b_tm.faces.shape[0]
    assert np.allclose(concat_vertices_wp.numpy(), merged_tm.vertices, rtol=1e-5, atol=1e-5)
    assert np.array_equal(concat_faces_wp.numpy().reshape(-1, 3), merged_tm.faces)


@pytest.mark.parity("concatenate", "pytorch3d")
def test_concatenate_matches_pytorch3d(request: pytest.FixtureRequest, device: str) -> None:
    """
    Class A: ``join_meshes_as_scene`` is ``concatenate`` -- positions exact, faces byte-equal.

    "As a scene" is the operation that matters: it concatenates the vertex buffers and shifts each
    mesh's face indices by the running vertex count, which is ordito's packing verbatim. The
    faces comparison is positional and passes, so the two agree on the *order* of the meshes and
    not merely on the resulting soup -- the sibling ``join_meshes_as_batch`` would keep them as a
    minibatch instead and is not this operation.
    """
    meshes_tm = [request.getfixturevalue(name)[0] for name in CLOSED_MESHES]
    joined_p3d = p3d_structures.join_meshes_as_scene(
        [trimesh_to_pytorch3d(mesh_tm) for mesh_tm in meshes_tm]
    )
    meshes_wp = [numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device) for mesh_tm in meshes_tm]
    vertices_wp, faces_wp = od.combine.concatenate(meshes_wp)

    verts_p3d = joined_p3d.verts_packed()
    faces_p3d = joined_p3d.faces_packed()
    assert verts_p3d is not None
    assert faces_p3d is not None
    assert verts_p3d.shape[0] == sum(len(m.vertices) for m in meshes_tm)
    assert np.array_equal(vertices_wp.numpy(), verts_p3d.numpy())
    assert np.array_equal(faces_wp.numpy().reshape(-1, 3), faces_p3d.numpy())


@pytest.mark.parity("split", "trimesh")
@pytest.mark.parametrize("n_parts", [1, 3], ids=["one_component", "three_components"])
def test_split_meshes(three_parts: list[MeshPair], n_parts: int) -> None:
    """
    Ordito against ordito: ``split`` inverts ``concatenate`` on one or three known components.

    The component *count* is the reference-checkable part and is pinned separately by
    [`test_split_matches_open3d_and_pymeshlab`]; what only a round trip can check is that each
    component comes back with its own vertices renumbered consistently. ``concatenate`` has its
    own trimesh oracle above, so the loop is not closed on an untested function. The one-component
    arm is the ``k == 1`` fast path, which must equal the batched key packing.
    """
    parts = three_parts[:n_parts]
    concat_vertices_wp, concat_faces_wp = _concatenate_parts(parts)

    split_wp = od.combine.split(concat_vertices_wp, concat_faces_wp)
    assert len(split_wp) == n_parts

    roundtrip_vertices_wp, roundtrip_faces_wp = od.combine.concatenate(split_wp)
    assert np.allclose(roundtrip_vertices_wp.numpy(), concat_vertices_wp.numpy())
    assert np.array_equal(roundtrip_faces_wp.numpy(), concat_faces_wp.numpy())

    split_wp_sorted = sorted(split_wp, key=lambda mesh: mesh[1].size)
    meshes_tm_sorted = sorted([mesh_tm for mesh_tm, _ in parts], key=lambda mesh: len(mesh.faces))
    for (vertices_wp, faces_wp), mesh_tm in zip(split_wp_sorted, meshes_tm_sorted, strict=True):
        assert np.allclose(vertices_wp.numpy(), mesh_tm.vertices, rtol=1e-5, atol=1e-5)
        assert np.array_equal(faces_wp.numpy(), mesh_tm.faces.reshape(-1))


@pytest.mark.parity("split", "meshlib")
def test_split_finds_all_eight_components_of_one_generated_mesh(
    torus_components: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class B on the partition, on a mesh that arrived as **one buffer** with eight components in it.

    Every other ``split`` test builds its input with ``concatenate``, so the components were
    separate buffers a moment earlier and their faces are already contiguous and index-disjoint.
    This fixture is one generated mesh whose eight open pieces interleave in neither respect, which
    is the input a labelling that leaned on contiguity would get wrong -- and there are eight, where
    the concatenated tests use three.

    Compared against ``getAllComponents`` on face counts and against trimesh's own ``split``, plus
    the covering assert: every face in exactly one component. And on the partition itself, exactly:
    each ordito component's faces are matched back to input faces by centroid (every face found,
    to ``float32`` rounding of the mean), and the per-face labelling that gives
    must be MeshLib's up to renaming -- the same faces together, not merely components of the same
    sizes.
    """
    mesh_tm, mesh_wp = torus_components
    n_faces = mesh_tm.faces.shape[0]
    parts_wp = od.combine.split(mesh_wp.points, mesh_wp.indices)

    components_ml = mm.getAllComponents(
        mm.MeshPart(trimesh_to_meshlib(mesh_tm)), mm.MeshComponents.FaceIncidence.PerEdge
    )
    counts_ml = sorted(component_ml.count() for component_ml in components_ml)
    counts_tm = sorted(part_tm.faces.shape[0] for part_tm in mesh_tm.split(only_watertight=False))

    assert len(counts_ml) == 8  # non-vacuity: the reference really sees eight pieces
    assert counts_ml == counts_tm
    assert sorted(faces_wp.size // 3 for _vertices_wp, faces_wp in parts_wp) == counts_ml

    covered_np = np.zeros(n_faces, dtype=int)
    labels_ml = np.zeros(n_faces, dtype=np.int64)
    for label, component_ml in enumerate(components_ml):
        member_np = meshlib_bitset_to_numpy(component_ml, n_faces)
        covered_np += member_np
        labels_ml[member_np] = label
    assert (covered_np == 1).all()

    centroids_np = mesh_tm.triangles_center.astype(np.float32)
    labels_wp = np.full(n_faces, -1, dtype=np.int64)
    for label, (vertices_wp, faces_wp) in enumerate(parts_wp):
        part_np = vertices_wp.numpy()[faces_wp.numpy().reshape(-1, 3)].mean(axis=1)
        distance_np, face_np = cKDTree(centroids_np).query(part_np)
        assert float(np.max(distance_np)) < 1e-6
        labels_wp[face_np] = label
    assert (labels_wp >= 0).all()
    assert same_partition(labels_wp, labels_ml)


@pytest.mark.parity("split", "open3d", "pymeshlab")
def test_split_matches_open3d_and_pymeshlab(three_parts: list[MeshPair]) -> None:
    """
    Class A (``od.equality.meshes_allclose``): each component, up to component order, is theirs.

    **Open3D** has no single split call: ``cluster_connected_triangles`` returns the *labelling*, so
    the named transform is the compaction the benchmark also pays -- ``select_by_index`` per label,
    fed the label's vertex indices via ``np.unique``. **MeshLab** does compact, but
    ``generate_splitting_by_connected_components`` *pushes* the components onto the MeshSet after
    the original, so the transform is to skip mesh 0 and read ``vertex_matrix`` / ``face_matrix``
    off each of the rest.

    None of the three defines a component order, so all three lists are sorted by face count -- the
    fixtures have 20, 168 and 1 024 faces, so that pairing is unambiguous -- and each paired
    component is compared as a mesh, up to the numbering of its vertices and faces.
    """
    combined_tm = tm.util.concatenate([mesh_tm for mesh_tm, _ in three_parts])
    assert isinstance(combined_tm, tm.Trimesh)
    concat_vertices_wp, concat_faces_wp = _concatenate_parts(three_parts)

    mesh_o3d = trimesh_to_open3d(combined_tm)
    labels_o3d = np.asarray(mesh_o3d.cluster_connected_triangles()[0])
    faces_i32 = np.ascontiguousarray(combined_tm.faces, dtype=np.int32)
    parts_o3d = [
        open3d_to_trimesh(
            mesh_o3d.select_by_index(
                cast("Sequence[int]", np.unique(faces_i32[labels_o3d == label]))
            )
        )
        for label in range(int(labels_o3d.max()) + 1)
    ]

    meshset_pml = trimesh_to_pymeshlab(combined_tm)
    meshset_pml.generate_splitting_by_connected_components()
    parts_pml = []
    for index in range(1, meshset_pml.mesh_number()):
        meshset_pml.set_current_mesh(index)
        parts_pml.append(
            (
                np.asarray(meshset_pml.current_mesh().vertex_matrix(), dtype=np.float64),
                np.asarray(meshset_pml.current_mesh().face_matrix()),
            )
        )

    parts_wp = od.combine.split(concat_vertices_wp, concat_faces_wp)
    assert len(parts_wp) == len(parts_o3d) == len(parts_pml) == 3

    device = concat_vertices_wp.device
    reference_parts = [(part.vertices, part.faces) for part in parts_o3d]
    for (vertices_wp, faces_wp), part_o3d, part_pml in zip(
        sorted(parts_wp, key=lambda part: part[1].size),
        sorted(reference_parts, key=lambda part: part[1].shape[0]),
        sorted(parts_pml, key=lambda part: part[1].shape[0]),
        strict=True,
    ):
        for vertices_ref, faces_ref in (part_o3d, part_pml):
            vertices_ref_wp, faces_ref_wp = numpy_to_warp(vertices_ref, faces_ref, device)
            assert od.equality.meshes_allclose(
                vertices_wp, faces_wp, vertices_ref_wp, faces_ref_wp, rtol=0.0, atol=1e-5
            )


def test_split_with_offsets_matches_split(three_parts: list[MeshPair]) -> None:
    """Ordito against ordito: ``split`` is ``split_with_offsets`` split, slice for slice."""
    concat_vertices_wp, concat_faces_wp = _concatenate_parts(three_parts)

    vertices_all_wp, vertex_offsets_wp, faces_all_wp, face_offsets_wp = (
        od.combine.split_with_offsets(concat_vertices_wp, concat_faces_wp)
    )
    split_wp = od.combine.split(concat_vertices_wp, concat_faces_wp)
    assert vertex_offsets_wp.size == len(split_wp) + 1 == 4

    vertex_bounds_np = vertex_offsets_wp.list()
    face_bounds_np = face_offsets_wp.list()
    assert vertex_bounds_np[-1] == vertices_all_wp.size
    assert face_bounds_np[-1] == faces_all_wp.size // 3
    for index, (vertices_wp, faces_wp) in enumerate(split_wp):
        v_begin, v_end = vertex_bounds_np[index], vertex_bounds_np[index + 1]
        f_begin, f_end = face_bounds_np[index], face_bounds_np[index + 1]
        assert np.array_equal(vertices_all_wp.numpy()[v_begin:v_end], vertices_wp.numpy())
        assert np.array_equal(faces_all_wp.numpy()[3 * f_begin : 3 * f_end], faces_wp.numpy())


@pytest.mark.parity("split", "manifold3d")
def test_split_matches_manifold3d(device: str) -> None:
    """
    ``split``'s components are Manifold's ``decompose`` pieces, a cavity's wall apart.

    Class B, after one named transform: Manifold's ``decompose`` returns solids, keeping each
    cavity's wall in the piece around it, where ``split`` returns face-connected components; so
    each component is assigned the piece holding its first vertex, and each piece must equal its
    components concatenated, up to numbering (``equality.meshes_allclose``: Manifold Morton-sorts
    each piece where ordito keeps the input's order). A box, a sphere and a hollow box: three
    pieces, four components, the hollow box's piece taking two.
    """

    def solid_m3(mesh_tm: tm.Trimesh) -> m3.Manifold:
        mesh_m3 = m3.Mesh(
            vert_properties=np.array(mesh_tm.vertices, dtype=np.float32),
            tri_verts=np.array(mesh_tm.faces, dtype=np.uint32),
        )
        return m3.Manifold(mesh_m3)

    ball_tm = tm.creation.icosphere(subdivisions=2)
    ball_tm.apply_translation([3.0, 0.0, 0.0])
    hollow_m3 = solid_m3(tm.creation.box(bounds=[[6, 0, 0], [9, 3, 3]])) - solid_m3(
        tm.creation.box(bounds=[[7, 1, 1], [8, 2, 2]])
    )
    whole_m3 = solid_m3(tm.creation.box()) + solid_m3(ball_tm) + hollow_m3
    pieces_m3 = [piece.to_mesh() for piece in whole_m3.decompose()]
    assert len(pieces_m3) == 3
    whole = whole_m3.to_mesh()
    vertices, faces = numpy_to_warp(
        np.array(whole.vert_properties)[:, :3], np.array(whole.tri_verts), device
    )
    pieces = od.combine.split(vertices, faces)
    assert len(pieces) == 4
    piece_vertices_m3 = [np.array(piece_m3.vert_properties)[:, :3] for piece_m3 in pieces_m3]
    groups: list[list[tuple[wp.array[wp.vec3], wp.array[wp.int32]]]] = [[] for _ in pieces_m3]
    for piece_vertices, piece_faces in pieces:
        first = piece_vertices.numpy()[0]
        owners = [i for i, v in enumerate(piece_vertices_m3) if (v == first).all(axis=1).any()]
        assert len(owners) == 1
        groups[owners[0]].append((piece_vertices, piece_faces))
    assert sorted(len(group) for group in groups) == [1, 1, 2]
    for group, piece_m3 in zip(groups, pieces_m3, strict=True):
        assert od.equality.meshes_allclose(
            *od.combine.concatenate(group),
            wp.array(np.array(piece_m3.vert_properties)[:, :3], dtype=wp.vec3, device=device),
            wp.array(np.array(piece_m3.tri_verts, dtype=np.int32).reshape(-1), device=device),
        )


def test_split_labels_change_no_answer(three_parts: list[MeshPair]) -> None:
    """
    Ordito against ordito: ``labels=`` only spares the component labelling.

    The faces' own ``face_connected_component_labels`` must split the mesh exactly as without
    them, in both forms.
    """
    concat_vertices_wp, concat_faces_wp = _concatenate_parts(three_parts)
    labels_wp = od.adjacency.face_connected_component_labels(concat_faces_wp)

    plain = od.combine.split_with_offsets(concat_vertices_wp, concat_faces_wp)
    given = od.combine.split_with_offsets(concat_vertices_wp, concat_faces_wp, labels=labels_wp)
    for given_wp, plain_wp in zip(given, plain, strict=True):
        assert np.array_equal(given_wp.numpy(), plain_wp.numpy())
    parts_wp = od.combine.split(concat_vertices_wp, concat_faces_wp, labels=labels_wp)
    assert len(parts_wp) == 3
    for (given_vertices_wp, given_faces_wp), (plain_vertices_wp, plain_faces_wp) in zip(
        parts_wp, od.combine.split(concat_vertices_wp, concat_faces_wp), strict=True
    ):
        assert np.array_equal(given_vertices_wp.numpy(), plain_vertices_wp.numpy())
        assert np.array_equal(given_faces_wp.numpy(), plain_faces_wp.numpy())


@pytest.mark.parametrize("n_components", [1, 3, 40])
def test_split_copies_equal_their_views(device: str, n_components: int) -> None:
    """
    Ordito against ordito: ``copy=True`` returns each component equal to its view, in owned buffers.

    One component takes the whole-buffer fast path (a clone of each buffer), three the
    per-component copies, and forty is past the count at which ``array.split(copy=True)`` fills its
    copies in one launch, the path a handful of components never reaches. The views carry the
    oracle through ``test_split_meshes``; this pins the copies to them.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=0)
    parts_tm = [
        sphere_tm.copy().apply_translation([3.0 * i, 0.0, 0.0]) for i in range(n_components)
    ]
    mesh_tm = tm.util.concatenate(parts_tm)
    assert isinstance(mesh_tm, tm.Trimesh)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces.reshape(-1), device)

    views_wp = od.combine.split(vertices_wp, faces_wp)
    copies_wp = od.combine.split(vertices_wp, faces_wp, copy=True)

    assert len(views_wp) == len(copies_wp) == n_components
    for (view_vertices_wp, view_faces_wp), (copy_vertices_wp, copy_faces_wp) in zip(
        views_wp, copies_wp, strict=True
    ):
        assert np.array_equal(view_vertices_wp.numpy(), copy_vertices_wp.numpy())
        assert np.array_equal(view_faces_wp.numpy(), copy_faces_wp.numpy())
        assert copy_faces_wp.size == 3 * sphere_tm.faces.shape[0]
        assert copy_vertices_wp.ptr != view_vertices_wp.ptr
        assert copy_vertices_wp._ref is None  # pyright: ignore[reportPrivateUsage]
        assert copy_faces_wp._ref is None  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("n_parts", [1, 3])
def test_split_reports_provenance(three_parts: list[MeshPair], n_parts: int, copy: bool) -> None:
    """
    Not a library comparison: no reference reports which input elements a component came from.

    Each component's provenance describes it -- every vertex a copy of the input vertex it names,
    every face lying in the input face it names -- and the components' face maps partition the
    input's faces. One part takes the single-component path, three the batched one; both arms
    return the same components.
    """
    vertices_wp, faces_wp = _concatenate_parts(three_parts[:n_parts])
    parts = od.combine.split(vertices_wp, faces_wp, copy=copy, return_provenance=True)
    plain = od.combine.split(vertices_wp, faces_wp, copy=copy)
    assert len(parts) == len(plain) == n_parts
    covered_np = []
    for (part_vertices_wp, part_faces_wp, provenance), (plain_vertices_wp, plain_faces_wp) in zip(
        parts, plain, strict=True
    ):
        assert np.array_equal(part_vertices_wp.numpy(), plain_vertices_wp.numpy())
        assert np.array_equal(part_faces_wp.numpy(), plain_faces_wp.numpy())
        assert_provenance_describes(
            provenance, vertices_wp, faces_wp, part_vertices_wp, part_faces_wp
        )
        covered_np.append(provenance.face_index.numpy())
    assert np.array_equal(np.sort(np.concatenate(covered_np)), np.arange(faces_wp.size // 3))


def test_concatenate_and_split_empty(device: str) -> None:
    concatenated = od.combine.concatenate([])
    assert [array_wp.shape for array_wp in concatenated] == [(0,), (0,)]
    vertices_wp = warp_empty(0, wp.vec3, device)
    faces_wp = warp_empty(0, wp.int32, device)
    assert od.combine.split(vertices_wp, faces_wp) == []
    vertices_all_wp, vertex_offsets_wp, faces_all_wp, face_offsets_wp = (
        od.combine.split_with_offsets(vertices_wp, faces_wp)
    )
    assert vertices_all_wp.shape == (0,)
    assert np.array_equal(vertex_offsets_wp.numpy(), np.zeros(1, dtype=np.int32))
    assert faces_all_wp.shape == (0,)
    assert np.array_equal(face_offsets_wp.numpy(), np.zeros(1, dtype=np.int32))


def test_concatenate_rejects_mismatched_devices() -> None:
    """
    Ordito against ordito: a cross-device ``(vertices, faces)`` pair must be rejected.

    Not a library comparison: no reference library shares Warp's device model. This one is not
    covered by the family test in ``tests/test_array.py`` because the mismatch here is *inside* a
    sequence argument rather than between two named ones -- ``concatenate`` takes one
    ``meshes_data`` parameter, so the guard has to descend into it. The failure it prevents is not
    an exception: the launch device is taken from the first pair's ``vertices`` while the buffer it
    writes is packed onto its ``faces``' device, so a CPU launch against CUDA pointers segfaults
    with no Python traceback.
    """
    if not wp.is_cuda_available():
        pytest.skip("needs both devices to construct a mismatch")
    vertices_wp = wp.zeros(3, dtype=wp.vec3, device="cpu")
    faces_wp = wp.zeros(3, dtype=wp.int32, device="cuda:0")
    with pytest.raises(RuntimeError, match="one device"):
        od.combine.concatenate([(vertices_wp, faces_wp)])
    # A mismatch between two *pieces*, which the same descent has to catch.
    with pytest.raises(RuntimeError, match="one device"):
        od.combine.concatenate(
            [
                (vertices_wp, wp.zeros(3, dtype=wp.int32, device="cpu")),
                (wp.zeros(3, dtype=wp.vec3, device="cuda:0"), faces_wp),
            ]
        )
