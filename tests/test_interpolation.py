"""Regression tests for ``ordito.interpolation`` against igl (CPU reference)."""

from collections.abc import Callable

import igl
import numpy as np
import pymeshlab as ml
import pytest
import pytorch3d.ops as p3d_ops
import scipy.sparse as sp
import torch
import trimesh as tm
import warp as wp
from trimesh.visual.color import face_to_vertex_color, vertex_to_face_color

import ordito as od
import ordito.typing as odt
from tests.comparisons import by_warps_and_by_walks, sparse_allclose
from tests.conftest import MESHES
from tests.conversions import (
    bsr_to_csr,
    numpy_to_warp,
    points_to_pyvista,
    points_to_warp,
    trimesh_to_pyvista,
    warp_empty,
)


@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
@pytest.mark.parity("average_onto_faces", "igl", "pyvista", "pymeshlab")
def test_average_onto_faces(request: pytest.FixtureRequest, mesh_name: str):
    """
    Class A on all three: the vertex-to-face mean, element-wise, no transform.

    VTK spells it ``point_data_to_cell_data``, which for a triangle *is* the corner mean (measured
    1.3e-07 here); the array has to be seeded on the mesh and read back by name rather than passed,
    which is where the answer lives rather than a transform of it. MeshLab's
    ``compute_scalar_transfer_vertex_to_face`` is the same mean over the vertex scalar attribute,
    seeded through ``v_scalar_array`` and read off ``face_scalar_array()``.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    rng = np.random.default_rng(0)

    faces_np = np.array(mesh_tm.faces, dtype=np.int64)
    vertex_values_np = rng.uniform(size=mesh_tm.vertices.shape[0])
    face_values_igl = igl.average_onto_faces(faces_np, vertex_values_np)

    mesh_pv = trimesh_to_pyvista(mesh_tm)
    mesh_pv.point_data["field"] = np.ascontiguousarray(vertex_values_np)
    face_values_pv = np.asarray(mesh_pv.point_data_to_cell_data().cell_data["field"])

    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(
        ml.Mesh(
            np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64),
            np.ascontiguousarray(mesh_tm.faces, dtype=np.int32),
            v_scalar_array=np.ascontiguousarray(vertex_values_np),
        )
    )
    meshset_pml.compute_scalar_transfer_vertex_to_face()
    face_values_pml = np.asarray(meshset_pml.current_mesh().face_scalar_array())
    assert face_values_pml.shape == (mesh_tm.faces.shape[0],)

    vertex_values_wp = wp.array(vertex_values_np, dtype=wp.float32, device=mesh_wp.device)
    face_values_wp = od.interpolation.average_onto_faces(mesh_wp.indices, vertex_values_wp)
    assert np.allclose(face_values_wp.numpy(), face_values_igl, rtol=1e-5, atol=1e-5)
    assert np.allclose(face_values_wp.numpy(), face_values_pv, rtol=1e-5, atol=1e-5)
    assert np.allclose(face_values_wp.numpy(), face_values_pml, rtol=1e-5, atol=1e-5)


def test_average_onto_faces_without_faces_is_empty(device: str) -> None:
    """
    Not a library comparison: a face-free buffer has no face to average onto.

    igl rejects an empty ``F``; the documented contract is an empty ``float32`` field on the values'
    device, rather than a launch of zero threads or an exception.
    """
    vertex_values_wp = wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device=device)
    face_values_wp = od.interpolation.average_onto_faces(
        warp_empty(0, wp.int32, device), vertex_values_wp
    )
    assert face_values_wp.dtype == wp.float32
    assert face_values_wp.numpy().size == 0


@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
@pytest.mark.parity("average_onto_vertices", "pymeshlab", "igl", "pyvista")
def test_average_onto_vertices(request: pytest.FixtureRequest, mesh_name: str):
    """
    Class A against libigl, Class B against MeshLab's face-to-vertex scalar transfer.

    ``compute_scalar_transfer_face_to_vertex`` reads the *face* scalar attribute and writes the
    *vertex* one rather than taking and returning arrays, so the transform is seeding
    ``f_scalar_array`` on the way in and reading ``vertex_scalar_array()`` on the way out.
    ``areaweight=False`` is load-bearing and is what the benchmark passes: its default weights each
    incident face by area, where this function takes the plain corner mean.

    VTK's ``cell_data_to_point_data`` is Class A as well (measured 8.7e-08) and needs no weighting
    flag: it is the unweighted incident-cell mean.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    rng = np.random.default_rng(1)

    n_vertices = mesh_tm.vertices.shape[0]
    vertices_np = np.array(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.array(mesh_tm.faces, dtype=np.int64)
    face_values_np = rng.uniform(size=mesh_tm.faces.shape[0])
    vertex_values_igl = igl.average_onto_vertices(vertices_np, faces_np, face_values_np)

    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(
        ml.Mesh(
            np.ascontiguousarray(vertices_np),
            np.ascontiguousarray(mesh_tm.faces, dtype=np.int32),
            f_scalar_array=np.ascontiguousarray(face_values_np),
        )
    )
    meshset_pml.compute_scalar_transfer_face_to_vertex(areaweight=False)
    vertex_values_pml = np.asarray(meshset_pml.current_mesh().vertex_scalar_array())

    face_values_wp = wp.array(face_values_np, dtype=wp.float32, device=mesh_wp.device)
    vertex_values_wp = od.interpolation.average_onto_vertices(
        n_vertices, mesh_wp.indices, face_values_wp
    )
    mesh_pv = trimesh_to_pyvista(mesh_tm)
    mesh_pv.cell_data["field"] = np.ascontiguousarray(face_values_np)
    vertex_values_pv = np.asarray(mesh_pv.cell_data_to_point_data().point_data["field"])

    assert np.allclose(vertex_values_wp.numpy(), vertex_values_igl, rtol=1e-5, atol=1e-5)
    assert np.allclose(vertex_values_wp.numpy(), vertex_values_pml, rtol=1e-5, atol=1e-5)
    assert np.allclose(vertex_values_wp.numpy(), vertex_values_pv, rtol=1e-5, atol=1e-5)


def test_average_onto_vertices_rejects_a_misaligned_face_field(device: str) -> None:
    """
    Not a library comparison: a face field of the wrong length raises before any scatter.

    The scatter indexes ``face_values`` by face, so one entry short would be an out-of-bounds read
    on the last face; the guard names both counts.
    """
    faces_wp = wp.array([0, 1, 2, 1, 3, 2], dtype=wp.int32, device=device)
    face_values_wp = wp.array([1.0], dtype=wp.float32, device=device)
    with pytest.raises(ValueError, match="one entry per face, got 1 for 2 faces"):
        od.interpolation.average_onto_vertices(4, faces_wp, face_values_wp)


_VECTOR_FIELDS = [
    pytest.param(wp.vec2, 2, id="vec2"),
    pytest.param(wp.vec3, 3, id="vec3"),
    pytest.param(wp.vec4, 4, id="vec4"),
]


@pytest.mark.parametrize("mesh_name", ["saddle_graded", "sphere_irregular"])
@pytest.mark.parametrize(("dtype", "width"), _VECTOR_FIELDS)
def test_averages_of_vector_fields_match_igl(
    request: pytest.FixtureRequest, mesh_name: str, dtype: type, width: int
) -> None:
    """
    Class A against libigl, a column at a time: both averages of a vector field, componentwise.

    igl's ``average_onto_faces`` / ``average_onto_vertices`` take one scalar column, so each
    component is compared with igl's average of that column. The components' scales differ by
    eighteen decades (``1``, ``1e-12``, ``1e6``), so a component read from another's slot fails on
    value, and the vertex sums run through the exact group sum with the deterministic setting on
    (``tests/conftest.py``), where a ``float64`` accumulator would not be exact.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    rng = np.random.default_rng(4)
    scales_np = np.array([1.0, 1e-12, 1e6, 1.0])[:width]
    vertices_np = np.array(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.array(mesh_tm.faces, dtype=np.int64)
    vertex_field_np = (rng.standard_normal((len(vertices_np), width)) * scales_np).astype(
        np.float32
    )
    face_field_np = (rng.standard_normal((len(faces_np), width)) * scales_np).astype(np.float32)

    faces_igl = np.column_stack(
        [
            igl.average_onto_faces(faces_np, vertex_field_np[:, c].astype(np.float64))
            for c in range(width)
        ]
    )
    vertices_igl = np.column_stack(
        [
            igl.average_onto_vertices(vertices_np, faces_np, face_field_np[:, c].astype(np.float64))
            for c in range(width)
        ]
    )
    device = mesh_wp.device
    faces_wp = od.interpolation.average_onto_faces(
        mesh_wp.indices, wp.array(vertex_field_np, dtype=dtype, device=device)
    )
    vertices_wp = od.interpolation.average_onto_vertices(
        len(vertices_np), mesh_wp.indices, wp.array(face_field_np, dtype=dtype, device=device)
    )
    assert faces_wp.dtype is dtype
    assert vertices_wp.dtype is dtype
    for c in range(width):
        atol = 1e-5 * scales_np[c]
        assert np.allclose(faces_wp.numpy()[:, c], faces_igl[:, c], rtol=1e-5, atol=atol)
        assert np.allclose(vertices_wp.numpy()[:, c], vertices_igl[:, c], rtol=1e-5, atol=atol)


@pytest.mark.parity("average_onto_faces_vec4", "trimesh")
@pytest.mark.parity("average_onto_vertices_vec4", "trimesh")
def test_color_averages_match_trimesh(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class B against trimesh's colour conversions: the same means, in ``[0, 1]`` against bytes.

    ``vertex_to_face_color`` and ``face_to_vertex_color`` average byte colours in ``float64`` and
    **truncate** to bytes; ordito averages ``[0, 1]`` floats. The transform is the unit (times
    255) and the truncation, so each trimesh byte must be the floor of ordito's value times 255,
    to rounding: within ``[byte, byte + 1)``. A mean taken over the wrong corners or faces misses
    by whole bytes on these random colours.
    """
    mesh_tm, mesh_wp = sphere_irregular
    rng = np.random.default_rng(5)
    device = mesh_wp.device
    vertex_colors_np = rng.integers(0, 256, size=(len(mesh_tm.vertices), 4), dtype=np.uint8)
    face_colors_np = rng.integers(0, 256, size=(len(mesh_tm.faces), 4), dtype=np.uint8)

    face_colors_tm = vertex_to_face_color(vertex_colors_np, mesh_tm.faces)
    vertex_colors_tm = face_to_vertex_color(mesh_tm, face_colors_np)
    assert np.unique(vertex_colors_tm, axis=0).shape[0] > 1

    face_colors_wp = od.interpolation.average_onto_faces(
        mesh_wp.indices, wp.array(vertex_colors_np / 255.0, dtype=wp.vec4, device=device)
    )
    vertex_colors_wp = od.interpolation.average_onto_vertices(
        len(mesh_tm.vertices),
        mesh_wp.indices,
        wp.array(face_colors_np / 255.0, dtype=wp.vec4, device=device),
    )
    for colors_wp, colors_tm in (
        (face_colors_wp, face_colors_tm),
        (vertex_colors_wp, vertex_colors_tm),
    ):
        scaled_np = colors_wp.numpy().astype(np.float64) * 255.0
        assert np.all(scaled_np > colors_tm - 1e-3)
        assert np.all(scaled_np < colors_tm.astype(np.float64) + 1.0 + 1e-3)


def test_vector_average_onto_vertices_repeats_bit_for_bit(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: with the deterministic setting on, the vector means repeat exactly.

    Their comparison with a reference is ``test_averages_of_vector_fields_match_igl``. Here the
    setting is the claim: two calls agree bit for bit on components of mixed sizes, and the
    arrival-order form (setting off) agrees with them to ``float32`` rounding of its sums.
    """
    mesh_tm, mesh_wp = sphere_irregular
    n_vertices = len(mesh_tm.vertices)
    field_np = np.random.default_rng(6).standard_normal((len(mesh_tm.faces), 3)) * [1.0, 1e-12, 1e6]
    field_wp = wp.array(field_np.astype(np.float32), dtype=wp.vec3, device=mesh_wp.device)

    with od.config.deterministic(True):
        first_np = od.interpolation.average_onto_vertices(
            n_vertices, mesh_wp.indices, field_wp
        ).numpy()
        second_np = od.interpolation.average_onto_vertices(
            n_vertices, mesh_wp.indices, field_wp
        ).numpy()
    with od.config.deterministic(False):
        arrival_np = od.interpolation.average_onto_vertices(
            n_vertices, mesh_wp.indices, field_wp
        ).numpy()
    assert first_np.tobytes() == second_np.tobytes()
    # A vertex's few terms, each of its component's scale, summed in ``float32`` in some order.
    tolerance_np = 8.0 * float(np.finfo(np.float32).eps) * np.array([1.0, 1e-12, 1e6])
    assert np.all(np.abs(arrival_np - first_np) <= tolerance_np)


@pytest.mark.parametrize(
    "average",
    [
        pytest.param(
            lambda faces, values: od.interpolation.average_onto_faces(faces, values), id="faces"
        ),
        pytest.param(
            lambda faces, values: od.interpolation.average_onto_vertices(3, faces, values),
            id="vertices",
        ),
    ],
)
def test_averages_reject_another_dtype(device: str, average: Callable[..., object]) -> None:
    """Not a library comparison: a field of a dtype the averages do not take is a ``TypeError``."""
    faces_wp = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    values_wp = wp.zeros(3, dtype=wp.float64, device=device)
    with pytest.raises(
        TypeError, match=r"must be wp\.float32, wp\.vec2, wp\.vec3 or wp\.vec4, got"
    ):
        average(faces_wp, values_wp)


@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
@pytest.mark.parity("average_from_edges_onto_vertices", "igl")
def test_average_from_edges_onto_vertices(request: pytest.FixtureRequest, mesh_name: str):
    """
    Class A: the edge-to-vertex mean, over igl's own halfedge numbering.

    ``igl.orient_halfedges(F)`` supplies the ``(E, oE)`` tables *both* sides consume, so this does
    not compare two edge numberings -- it compares the averaging over one. That is the honest split:
    ordito has no ``orient_halfedges`` of its own to pair against igl's, and giving each side its
    own numbering would make a mismatch of index conventions look like a mismatch of averages.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    rng = np.random.default_rng(2)

    n_vertices = mesh_tm.vertices.shape[0]
    faces_np = np.array(mesh_tm.faces, dtype=np.int64)
    edges_igl, orientation_igl = igl.orient_halfedges(faces_np)
    edges_igl = np.asarray(edges_igl)
    orientation_igl = np.asarray(orientation_igl)
    n_unique_edges = int(edges_igl.max()) + 1
    edge_values_np = rng.uniform(size=n_unique_edges)
    vertex_values_igl = igl.average_from_edges_onto_vertices(
        faces_np, edges_igl, orientation_igl, edge_values_np
    )

    edges_wp = odt.as_array2d(
        wp.array(edges_igl.astype(np.int32), dtype=wp.int32, device=mesh_wp.device), wp.int32
    )
    orientation_wp = odt.as_array2d(
        wp.array(orientation_igl.astype(np.int32), dtype=wp.int32, device=mesh_wp.device), wp.int32
    )
    edge_values_wp = wp.array(edge_values_np, dtype=wp.float32, device=mesh_wp.device)
    vertex_values_wp = od.interpolation.average_from_edges_onto_vertices(
        n_vertices, mesh_wp.indices, edges_wp, orientation_wp, edge_values_wp
    )
    assert np.allclose(vertex_values_wp.numpy(), vertex_values_igl, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("bad_table", ["edges", "edges_orientation"])
def test_average_from_edges_onto_vertices_rejects_misshapen_tables(
    device: str, bad_table: str
) -> None:
    """
    Not a library comparison: either per-face edge table of the wrong shape raises, naming itself.

    Both tables are read at ``[f, j]`` for every face; a table built for another mesh would be an
    out-of-bounds read, so each is checked against ``(n_faces, 3)`` on its own.
    """
    faces_wp = wp.array([0, 1, 2, 1, 3, 2], dtype=wp.int32, device=device)
    good_np = np.array([[0, 1, 2], [3, 4, 1]], dtype=np.int32)
    good_wp = odt.as_array2d(wp.array(good_np, dtype=wp.int32, device=device), wp.int32)
    short_wp = odt.as_array2d(wp.array(good_np[:1], dtype=wp.int32, device=device), wp.int32)
    edges_wp, orientation_wp = (short_wp, good_wp) if bad_table == "edges" else (good_wp, short_wp)
    edge_values_wp = wp.ones(5, dtype=wp.float32, device=device)
    with pytest.raises(ValueError, match=rf"{bad_table} must be \(2, 3\), one row per face"):
        od.interpolation.average_from_edges_onto_vertices(
            4, faces_wp, edges_wp, orientation_wp, edge_values_wp
        )


def test_vertex_averages_are_reproducible(device: str) -> None:
    """
    Ordito against ordito: under the deterministic setting both vertex means repeat bit for bit.

    A cone fan's apex and base centre sit in every face, the slots whose arrival order the
    ``float32`` sums depend on; the exact ``float64`` sum takes the same bits however the atomics
    commit. The setting's two forms also agree at the module tolerance, so the on branch is not a
    different mean.
    """
    cone = tm.creation.cone(radius=1.0, height=2.0, sections=2048)
    n_vertices = cone.vertices.shape[0]
    faces_np = np.array(cone.faces, dtype=np.int64)
    faces_wp = wp.array(faces_np.ravel().astype(np.int32), dtype=wp.int32, device=device)
    rng = np.random.default_rng(7)
    face_values_wp = wp.array(rng.uniform(size=faces_np.shape[0]), dtype=wp.float32, device=device)
    edges_igl, orientation_igl = igl.orient_halfedges(faces_np)
    edges_wp = odt.as_array2d(
        wp.array(np.asarray(edges_igl, dtype=np.int32), dtype=wp.int32, device=device), wp.int32
    )
    orientation_wp = odt.as_array2d(
        wp.array(np.asarray(orientation_igl, dtype=np.int32), dtype=wp.int32, device=device),
        wp.int32,
    )
    edge_values_wp = wp.array(
        rng.uniform(size=int(np.max(edges_igl)) + 1), dtype=wp.float32, device=device
    )

    def averages() -> list[np.ndarray]:
        return [
            od.interpolation.average_onto_vertices(n_vertices, faces_wp, face_values_wp).numpy(),
            od.interpolation.average_from_edges_onto_vertices(
                n_vertices, faces_wp, edges_wp, orientation_wp, edge_values_wp
            ).numpy(),
        ]

    with od.config.deterministic(True):
        first = averages()
        for again in (averages(), averages()):
            assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    with od.config.deterministic(False):
        arrival = averages()
    assert all(np.allclose(a, b, rtol=1e-5, atol=1e-5) for a, b in zip(first, arrival, strict=True))


def _transfer_meshes(device: str) -> tuple[tm.Trimesh, tm.Trimesh]:
    """Build a fine source and a coarse target of one shape: the remesh/decimate situation."""
    del device
    return tm.creation.icosphere(subdivisions=3), tm.creation.icosphere(subdivisions=2)


@pytest.mark.parity("transfer_onto_vertices", "pymeshlab", "pyvista")
def test_transfer_onto_vertices_matches_pymeshlab(device: str):
    """
    Class A: ``transfer_attributes_per_vertex`` is the same barycentric pull, same values.

    pyvista's ``sample`` is the third implementation, through a VTK cell locator, and it agrees to
    **5.96e-08** on a coincident target -- which is the input class where all three do the same work
    and is why the comparison runs there. Two of its conventions decide how it is read: it
    interpolates only where the query lands *inside* a source cell and marks the rest in
    ``vtkValidPointMask`` rather than extrapolating, so the comparison is on the valid set and the
    mask's own count is asserted; and it must not be given
    ``snap_to_closest_point``, which snaps to the nearest source *vertex* rather than the nearest
    point on the surface and is measurably worse.
    """
    source_tm, target_tm = _transfer_meshes(device)
    values_np = np.ascontiguousarray(source_tm.vertices[:, 0] + 2.0, dtype=np.float64)

    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(
        ml.Mesh(
            np.ascontiguousarray(source_tm.vertices, dtype=np.float64),
            np.ascontiguousarray(source_tm.faces, dtype=np.int32),
            v_scalar_array=values_np,
        )
    )
    meshset_pml.add_mesh(
        ml.Mesh(
            np.ascontiguousarray(target_tm.vertices, dtype=np.float64),
            np.ascontiguousarray(target_tm.faces, dtype=np.int32),
        )
    )
    meshset_pml.transfer_attributes_per_vertex(
        sourcemesh=0,
        targetmesh=1,
        qualitytransfer=True,
        colortransfer=False,
        upperbound=ml.PercentageValue(50),
    )
    meshset_pml.set_current_mesh(1)
    transferred_pml = meshset_pml.current_mesh().vertex_scalar_array()

    source_vertices_wp, source_faces_wp = numpy_to_warp(source_tm.vertices, source_tm.faces, device)
    target_vertices_wp = points_to_warp(target_tm.vertices, device)
    values_wp = wp.array(values_np.astype(np.float32), dtype=wp.float32, device=device)
    transferred_wp, distance_wp = od.interpolation.transfer_onto_vertices(
        source_vertices_wp, source_faces_wp, values_wp, target_vertices_wp
    )
    assert np.allclose(transferred_wp.numpy(), transferred_pml, rtol=1e-4, atol=1e-4)
    assert np.isfinite(distance_wp.numpy()).all()

    # pyvista, on the coincident target where all three transfer the same field.
    source_pv = trimesh_to_pyvista(source_tm)
    source_pv.point_data["field"] = values_np
    sampled_pv = points_to_pyvista(source_tm.vertices).sample(source_pv)
    valid_pv = np.asarray(sampled_pv.point_data["vtkValidPointMask"]).astype(bool)
    self_wp, _self_distance = od.interpolation.transfer_onto_vertices(
        source_vertices_wp, source_faces_wp, values_wp, source_vertices_wp
    )
    assert valid_pv.all()  # a coincident target is inside a source cell everywhere
    assert np.allclose(
        self_wp.numpy()[valid_pv],
        np.asarray(sampled_pv.point_data["field"])[valid_pv],
        rtol=1e-4,
        atol=1e-4,
    )


def test_transfer_onto_vertices_vec3_field(device: str):
    """The transfer is dtype-generic: a ``wp.vec3`` field (a normal, a colour) works unchanged."""
    source_tm, target_tm = _transfer_meshes(device)
    source_vertices_wp, source_faces_wp = numpy_to_warp(source_tm.vertices, source_tm.faces, device)
    target_vertices_wp = points_to_warp(target_tm.vertices, device)
    # Transferring the source *positions* must reproduce each target vertex's closest point.
    transferred_wp, _distance = od.interpolation.transfer_onto_vertices(
        source_vertices_wp, source_faces_wp, source_vertices_wp, target_vertices_wp
    )
    closest_wp, _distance, _face = od.proximity.closest_point_on_mesh(
        source_vertices_wp, source_faces_wp, target_vertices_wp
    )
    assert np.allclose(transferred_wp.numpy(), closest_wp.numpy(), rtol=1e-4, atol=1e-4)


def test_transfer_onto_vertices_vec2_field(device: str):
    """
    Ordito against ordito: a ``wp.vec2`` UV field transfers, and componentwise like two scalars.

    Not a library comparison: pymeshlab's ``transfer_attributes_per_vertex`` moves its own named
    attributes, not an arbitrary buffer, so there is no reference to hand a bare UV pair to. The
    oracle is instead the ``wp.float32`` path this module already compares against pymeshlab --
    the transfer is linear in the field, so a ``vec2`` result must equal its two scalar transfers
    stacked, exactly.

    The dtype is the point: ``transfer_through_operator`` accepts ``wp.vec2`` and is documented as
    the one to prefer *when an operator exists*, which makes this the fallback for the same field.
    It used to raise a bare ``KeyError`` from the overload table instead, while the module's own
    docstring advertised "any Warp dtype closed under scaling and addition".
    """
    source_tm, target_tm = _transfer_meshes(device)
    source_vertices_wp, source_faces_wp = numpy_to_warp(source_tm.vertices, source_tm.faces, device)
    target_vertices_wp = points_to_warp(target_tm.vertices, device)

    uv_np = np.ascontiguousarray(source_tm.vertices[:, :2], dtype=np.float32)
    uv_wp = wp.array(uv_np, dtype=wp.vec2, device=device)
    transferred_wp, _distance = od.interpolation.transfer_onto_vertices(
        source_vertices_wp, source_faces_wp, uv_wp, target_vertices_wp
    )
    assert transferred_wp.dtype == wp.vec2
    assert float(np.ptp(transferred_wp.numpy())) > 1e-3, "a constant field compares vacuously"

    for column in range(2):
        scalar_wp = wp.array(
            np.ascontiguousarray(uv_np[:, column]), dtype=wp.float32, device=device
        )
        scalar_transfer_wp, _distance = od.interpolation.transfer_onto_vertices(
            source_vertices_wp, source_faces_wp, scalar_wp, target_vertices_wp
        )
        assert np.array_equal(transferred_wp.numpy()[:, column], scalar_transfer_wp.numpy())


def test_transfer_onto_vertices_prebuilt_mesh_changes_no_answer(device: str) -> None:
    """
    Ordito against ordito: a prebuilt ``mesh=`` only spares the BVH build.

    The source's own ``Trimesh.warp_mesh`` must give the values and distances the arrays give, on
    targets off the source surface (so the distances are not all zero). To rounding only: a target
    beside an edge is as near to both its faces, and the two trees name another of them at times
    (260 of these 642), whose weights round apart (6e-8).
    """
    source_vertices, source_faces = od.creation.icosphere(subdivisions=2, device=device)
    target_vertices, _ = od.creation.icosphere(subdivisions=3, radius=1.1, device=device)
    values = wp.array(source_vertices.numpy()[:, 2], dtype=wp.float32, device=device)

    plain = od.interpolation.transfer_onto_vertices(
        source_vertices, source_faces, values, target_vertices
    )
    given = od.interpolation.transfer_onto_vertices(
        source_vertices,
        source_faces,
        values,
        target_vertices,
        mesh=od.Trimesh(source_vertices, source_faces).warp_mesh,
    )
    assert plain[1].numpy().min() > 0.0
    assert np.allclose(given[0].numpy(), plain[0].numpy(), rtol=0.0, atol=5e-7)
    assert np.allclose(given[1].numpy(), plain[1].numpy(), rtol=0.0, atol=5e-7)


def test_transfer_onto_vertices_survives_a_sliver_source_face(device: str):
    """
    Class B: against the source field's own linear form, which a sliver must not destroy.

    A decimated or reconstructed source mesh -- the input this transfer exists for -- carries
    slivers, and a face thin enough for Cramer's Gram determinant to cancel to zero in float32 made
    the transferred value ``nan`` while the returned ``distance`` stayed finite, so the confidence
    measure a caller checks reported a healthy hit on a poisoned value. The transform naming the
    class is that the field is linear on the source, so its exact value at the closest point is
    ``direction . closest`` -- computable without any barycentric solve at all, which is what makes
    it an independent oracle rather than a restatement of the kernel.

    The source is a single sliver rather than a mesh so the query has no well-shaped face to fall
    back on; ``height`` is the one that reproduced the ``nan``.
    """
    height = 1e-5
    vertices_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, height, 0.0]], dtype=np.float32)
    faces_np = np.array([0, 1, 2], dtype=np.int32)
    direction_np = np.array([0.3, -0.6, 0.74])
    values_np = np.ascontiguousarray(vertices_np @ direction_np, dtype=np.float32)
    targets_np = np.array([[0.4, 0.2, 0.1], [0.7, -0.3, 0.0]], dtype=np.float32)

    source_vertices_wp = points_to_warp(vertices_np, device)
    source_faces_wp = wp.array(faces_np, dtype=wp.int32, device=device)
    values_wp = wp.array(values_np, dtype=wp.float32, device=device)
    targets_wp = points_to_warp(targets_np, device)

    transferred_wp, distance_wp = od.interpolation.transfer_onto_vertices(
        source_vertices_wp, source_faces_wp, values_wp, targets_wp
    )
    closest_wp, _distance, face_wp = od.proximity.closest_point_on_mesh(
        source_vertices_wp, source_faces_wp, targets_wp
    )
    assert np.all(face_wp.numpy() >= 0), "the query must land on the sliver, not miss it"
    assert np.all(np.isfinite(distance_wp.numpy()))
    assert np.all(np.isfinite(transferred_wp.numpy()))
    expected_np = closest_wp.numpy().astype(np.float64) @ direction_np
    assert np.allclose(transferred_wp.numpy(), expected_np, rtol=1e-5, atol=1e-5)


def test_transfer_onto_vertices_misses_stay_zero(device: str):
    """A target beyond ``max_dist`` keeps the zero fill and reports ``inf``."""
    source_tm, _target_tm = _transfer_meshes(device)
    source_vertices_wp, source_faces_wp = numpy_to_warp(source_tm.vertices, source_tm.faces, device)
    values_wp = wp.array(
        np.ones(source_tm.vertices.shape[0], dtype=np.float32), dtype=wp.float32, device=device
    )
    targets_wp = wp.array(
        np.array([[0.0, 0.0, 1.0], [100.0, 0.0, 0.0]], dtype=np.float32),
        dtype=wp.vec3,
        device=device,
    )
    transferred_wp, distance_wp = od.interpolation.transfer_onto_vertices(
        source_vertices_wp, source_faces_wp, values_wp, targets_wp, max_dist=0.1
    )
    assert np.isclose(transferred_wp.numpy()[0], 1.0, rtol=1e-5)
    assert transferred_wp.numpy()[1] == 0.0
    assert np.isinf(distance_wp.numpy()[1])


def test_transfer_onto_vertices_length_mismatch(device: str):
    source_vertices_wp = wp.zeros(4, dtype=wp.vec3, device=device)
    source_faces_wp = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    values_wp = wp.zeros(3, dtype=wp.float32, device=device)
    targets_wp = wp.zeros(2, dtype=wp.vec3, device=device)
    with pytest.raises(ValueError, match="one entry per source vertex"):
        od.interpolation.transfer_onto_vertices(
            source_vertices_wp, source_faces_wp, values_wp, targets_wp
        )


def test_transfer_onto_vertices_empty(device: str):
    source_vertices_wp = wp.zeros(0, dtype=wp.vec3, device=device)
    source_faces_wp = warp_empty(0, wp.int32, device)
    values_wp = wp.zeros(0, dtype=wp.float32, device=device)
    targets_wp = wp.zeros(3, dtype=wp.vec3, device=device)
    transferred_wp, distance_wp = od.interpolation.transfer_onto_vertices(
        source_vertices_wp, source_faces_wp, values_wp, targets_wp
    )
    assert np.array_equal(transferred_wp.numpy(), np.zeros(3, dtype=np.float32))
    assert np.isinf(distance_wp.numpy()).all()


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("interpolate_barycentric", "trimesh")
def test_interpolate_barycentric_matches_trimesh(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A against trimesh: the positions are the field whose interpolation trimesh computes.

    [`trimesh.triangles.barycentric_to_points`][] evaluates barycentric coordinates on triangles,
    which is this function with the vertex positions as the field. A scalar and a ``wp.vec4``
    field are checked against the same weights in NumPy, and a negative face reads zero.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    device = mesh_wp.points.device
    rng = np.random.default_rng(5)
    n_faces = mesh_wp.indices.size // 3
    face_index_np = rng.integers(0, n_faces, 500).astype(np.int32)
    barycentric_np = rng.dirichlet(np.ones(3), 500).astype(np.float32)
    face_index_wp = wp.array(face_index_np, dtype=wp.int32, device=device)
    barycentric_wp = wp.array(barycentric_np, dtype=wp.vec3, device=device)
    triangles_np = mesh_wp.points.numpy()[mesh_wp.indices.numpy().reshape(-1, 3)[face_index_np]]
    points_tm = tm.triangles.barycentric_to_points(triangles_np, barycentric_np)
    points_wp = od.interpolation.interpolate_barycentric(
        mesh_wp.indices, face_index_wp, barycentric_wp, mesh_wp.points
    )
    assert np.allclose(points_wp.numpy(), points_tm, rtol=1e-5, atol=1e-5)

    colors_np = rng.random((mesh_wp.points.size, 4)).astype(np.float32)
    colors_wp = od.interpolation.interpolate_barycentric(
        mesh_wp.indices,
        face_index_wp,
        barycentric_wp,
        wp.array(colors_np, dtype=wp.vec4, device=device),
    )
    corners_np = mesh_wp.indices.numpy().reshape(-1, 3)[face_index_np]
    colors_ref = np.einsum("pc,pcj->pj", barycentric_np, colors_np[corners_np])
    assert np.allclose(colors_wp.numpy(), colors_ref, rtol=1e-5, atol=1e-5)

    missed_wp = od.interpolation.interpolate_barycentric(
        mesh_wp.indices,
        wp.array([-1], dtype=wp.int32, device=device),
        wp.array([[1.0, 0.0, 0.0]], dtype=wp.vec3, device=device),
        wp.array(colors_np[:, 0].copy(), dtype=wp.float32, device=device),
    )
    assert missed_wp.numpy().tolist() == [0.0]
    with pytest.raises(ValueError, match="one entry per point"):
        od.interpolation.interpolate_barycentric(
            mesh_wp.indices,
            face_index_wp,
            wp.array(barycentric_np[:10], dtype=wp.vec3, device=device),
            mesh_wp.points,
        )


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("interpolate_barycentric", "pytorch3d")
def test_interpolate_barycentric_matches_pytorch3d(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B against ``pytorch3d.ops.interpolate_face_attributes``: the same blend, batched.

    The transform is the layout pytorch3d's rasterizer output has. It takes the field per face
    corner, ``(n_faces, 3, d)`` (``values[faces]``), and the face index and weights as
    ``(n, 1, 1, 1)`` and ``(n, 1, 1, 1, 3)`` pixel buffers, one "pixel" per point; its answer is
    ``(n, 1, 1, 1, d)``, asserted before the values. Both write zero where the face index is
    ``-1``, which the last third of the points carries, so the miss convention is compared too.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    device = mesh_wp.points.device
    rng = np.random.default_rng(6)
    n_faces = mesh_wp.indices.size // 3
    n_points = 600
    face_index_np = rng.integers(0, n_faces, n_points).astype(np.int32)
    face_index_np[2 * n_points // 3 :] = -1
    barycentric_np = rng.dirichlet(np.ones(3), n_points).astype(np.float32)
    colors_np = rng.random((mesh_wp.points.size, 4)).astype(np.float32)
    faces_np = mesh_wp.indices.numpy().reshape(-1, 3)

    colors_p3d = p3d_ops.interpolate_face_attributes(
        torch.as_tensor(face_index_np.astype(np.int64), device=str(device)).reshape(
            n_points, 1, 1, 1
        ),
        torch.as_tensor(barycentric_np, device=str(device)).reshape(n_points, 1, 1, 1, 3),
        torch.as_tensor(colors_np[faces_np], device=str(device)),
    )
    assert tuple(colors_p3d.shape) == (n_points, 1, 1, 1, 4)
    colors_p3d_np = colors_p3d.reshape(n_points, 4).cpu().numpy()
    assert np.ptp(colors_p3d_np[: 2 * n_points // 3]) > 0.1  # non-vacuity: the hits vary

    colors_wp = od.interpolation.interpolate_barycentric(
        mesh_wp.indices,
        wp.array(face_index_np, dtype=wp.int32, device=device),
        wp.array(barycentric_np, dtype=wp.vec3, device=device),
        wp.array(colors_np, dtype=wp.vec4, device=device),
    )
    assert np.allclose(colors_wp.numpy(), colors_p3d_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [wp.float32, wp.vec3])
def test_transfer_through_operator_matches_scipy(device: str, dtype: type) -> None:
    """
    Class A: the operator applied to a field equals scipy's sparse product, per component.

    A random sparse ``(n_out, n_source)`` operator with an empty row and duplicate triplets (summed
    on assembly, as scipy's COO conversion sums them); the empty row must come back as the additive
    identity, not left unwritten. The zero-row and zero-column operators return zeros of the
    operator's row count.
    """
    rng = np.random.default_rng(11)
    n_out, n_source, n_triplets = 40, 25, 160
    rows_np = rng.integers(0, n_out, n_triplets).astype(np.int32)
    rows_np[rows_np == 7] = 8  # row 7 stays empty
    cols_np = rng.integers(0, n_source, n_triplets).astype(np.int32)
    weights_np = rng.uniform(-1.0, 1.0, n_triplets).astype(np.float32)
    operator_sp = sp.coo_matrix(
        (weights_np.astype(np.float64), (rows_np, cols_np)), shape=(n_out, n_source)
    ).tocsr()
    operator = od.array.csr_from_triplets(
        n_out,
        n_source,
        wp.array(rows_np, dtype=wp.int32, device=device),
        wp.array(cols_np, dtype=wp.int32, device=device),
        wp.array(weights_np, dtype=wp.float32, device=device),
    )

    width = 1 if dtype == wp.float32 else 3
    field_np = rng.uniform(-2.0, 2.0, (n_source, width)).astype(np.float32)
    field_wp = wp.array(field_np if width > 1 else field_np[:, 0], dtype=dtype, device=device)
    moved_sp = np.asarray(operator_sp @ field_np.astype(np.float64))
    assert np.ptp(moved_sp) > 1e-3
    assert np.all(moved_sp[7] == 0.0)
    moved_wp = od.interpolation.transfer_through_operator(field_wp, operator)
    assert np.allclose(moved_wp.numpy().reshape(n_out, width), moved_sp, rtol=1e-5, atol=1e-5)

    empty_rows = od.array.csr_from_triplets(
        0,
        n_source,
        warp_empty(0, wp.int32, device),
        warp_empty(0, wp.int32, device),
        warp_empty(0, wp.float32, device),
    )
    assert od.interpolation.transfer_through_operator(field_wp, empty_rows).numpy().size == 0
    empty_cols = od.array.csr_from_triplets(
        n_out,
        0,
        warp_empty(0, wp.int32, device),
        warp_empty(0, wp.int32, device),
        warp_empty(0, wp.float32, device),
    )
    no_field_wp = wp.zeros(0, dtype=dtype, device=device)
    zeros_np = od.interpolation.transfer_through_operator(no_field_wp, empty_cols).numpy()
    assert np.array_equal(zeros_np.reshape(n_out, width), np.zeros((n_out, width)))
    with pytest.raises(ValueError, match="operator has 25 columns but values has 24 entries"):
        od.interpolation.transfer_through_operator(
            wp.zeros(n_source - 1, dtype=dtype, device=device), operator
        )


def _scattered_cloud(
    n_source: int = 500, n_query: int = 50
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a random source cloud carrying ``x ** 2`` and random queries, as the reference does."""
    rng = np.random.default_rng(0)
    source_np = rng.uniform(-1.0, 1.0, size=(n_source, 3))
    return source_np, source_np[:, 0] ** 2, rng.uniform(-1.0, 1.0, size=(n_query, 3))


def _interpolate_pv(
    source_np: np.ndarray,
    values_np: np.ndarray,
    query_np: np.ndarray,
    radius: float,
    sharpness: float,
    n_points: int | None = None,
) -> np.ndarray:
    """``DataSet.interpolate``: ``vtkPointInterpolator`` with a ``vtkGaussianKernel``."""
    source_pv = points_to_pyvista(source_np)
    source_pv.point_data["v"] = np.ascontiguousarray(values_np)
    interpolated_pv = points_to_pyvista(query_np).interpolate(
        source_pv, radius=radius, sharpness=sharpness, n_points=n_points, null_value=0.0
    )
    return np.asarray(interpolated_pv.point_data["v"])


def _interpolate_wp(
    source_np: np.ndarray,
    values_np: np.ndarray,
    query_np: np.ndarray,
    radius: float,
    sharpness: float,
    device: str,
    k: int | None = None,
) -> np.ndarray:
    return od.interpolation.interpolate_from_points(
        points_to_warp(source_np, device),
        wp.array(
            np.ascontiguousarray(values_np, dtype=np.float32), dtype=wp.float32, device=device
        ),
        points_to_warp(query_np, device),
        radius,
        k=k,
        sharpness=sharpness,
    ).numpy()


@pytest.mark.parametrize("dtype", [wp.bool, wp.int32, wp.float64, wp.vec3])
def test_transfer_through_index_is_a_gather_with_a_zero_fill(device: str, dtype: type) -> None:
    """
    Not a library comparison: NumPy's ``take`` is the oracle, with zero where the index is -1.

    Four dtypes cover a scalar of each kind, a ``float64`` field and a vector; a dtype outside the
    supported set is refused rather than recompiling the module.
    """
    rng = np.random.default_rng(2)
    shape = (50, 3) if dtype == wp.vec3 else (50,)
    host_dtype = {wp.bool: bool, wp.int32: np.int32, wp.float64: np.float64, wp.vec3: np.float32}
    values_np = rng.integers(0, 2, shape).astype(host_dtype[dtype])
    index_np = rng.integers(-1, 50, 80).astype(np.int32)
    values_wp = wp.array(values_np, dtype=dtype, device=device)
    carried = od.interpolation.transfer_through_index(
        values_wp, wp.array(index_np, dtype=wp.int32, device=device)
    ).numpy()
    expected = values_np[np.maximum(index_np, 0)].copy()
    expected[index_np < 0] = 0
    assert np.array_equal(carried, expected)
    with pytest.raises(TypeError, match="cannot carry"):
        od.interpolation.transfer_through_index(
            wp.zeros(2, dtype=wp.mat22, device=device), wp.zeros(1, dtype=wp.int32, device=device)
        )


def test_index_operators_round_trip(device: str) -> None:
    """
    Not a library comparison: an index map as an operator, and its largest weights back.

    The operator of an index map carries a float field as the gather does (a ``-1`` row reads
    zero), and its representatives are the index map itself. On an independently assembled
    operator the representative is the largest weight, the lower column on a tie, -1 on an empty
    row, whatever the order the entries were given in.
    """
    index_np = np.array([4, -1, 0, 4, 2], dtype=np.int32)
    index_wp = wp.array(index_np, dtype=wp.int32, device=device)
    operator = od.interpolation.operator_from_index(index_wp, 5)
    assert (int(operator.nrow), int(operator.ncol)) == (5, 5)
    values_np = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    moved = od.interpolation.transfer_through_operator(
        wp.array(values_np, dtype=wp.float32, device=device), operator
    ).numpy()
    assert np.array_equal(moved, np.where(index_np >= 0, values_np[np.maximum(index_np, 0)], 0.0))
    assert np.array_equal(od.interpolation.operator_representatives(operator).numpy(), index_np)

    rows = wp.array([0, 0, 0, 2, 2], dtype=wp.int32, device=device)
    cols = wp.array([3, 1, 2, 4, 0], dtype=wp.int32, device=device)
    weights = wp.array([0.4, 0.4, 0.2, 0.5, 0.5], dtype=wp.float32, device=device)
    assembled = od.array.csr_from_triplets(3, 5, rows, cols, weights)
    assert od.interpolation.operator_representatives(assembled).numpy().tolist() == [1, -1, 0]


def test_compose_operators_matches_scipy(device: str) -> None:
    """
    Class A against SciPy: the composed operator is the sparse product ``second @ first``.

    Random operators with repeated columns across a row's expansion, so duplicates are summed;
    a row of ``second`` with 20 entries expands past the insertion sort's 32 into the heapsort;
    mismatched shapes are refused.
    """
    rng = np.random.default_rng(9)

    def random_operator(
        n_rows: int, n_cols: int, long_row: int = 3
    ) -> tuple[sp.csr_matrix, odt.BsrMatrix[wp.float32]]:
        lengths_np = np.full(n_rows, 3)
        lengths_np[0] = long_row
        rows_np = np.repeat(np.arange(n_rows), lengths_np).astype(np.int32)
        cols_np = rng.integers(0, n_cols, rows_np.size).astype(np.int32)
        values_np = rng.random(rows_np.size).astype(np.float32)
        reference = sp.csr_matrix((values_np, (rows_np, cols_np)), shape=(n_rows, n_cols))
        operator = od.array.csr_from_triplets(
            n_rows,
            n_cols,
            wp.array(rows_np, dtype=wp.int32, device=device),
            wp.array(cols_np, dtype=wp.int32, device=device),
            wp.array(values_np, dtype=wp.float32, device=device),
        )
        return reference, operator

    first_sp, first = random_operator(40, 30)
    second_sp, second = random_operator(25, 40, long_row=20)
    # Row 0's expansion: the lengths of the ``first`` rows its columns name.
    first_lengths_np = np.diff(first_sp.indptr)
    assert first_lengths_np[second_sp[0].indices].sum() > 32
    composed = od.interpolation.compose_operators(first, second)
    assert sparse_allclose(bsr_to_csr(composed), second_sp @ first_sp)
    with pytest.raises(ValueError, match="do not chain"):
        od.interpolation.compose_operators(second, second)


def test_provenance_constructors_and_transfers(device: str) -> None:
    """
    Not a library comparison: the provenance's own algebra, on hand-built cases with known answers.

    ``from_rows`` merges a repeated source, drops a zero weight and picks the heaviest source (the
    smaller on a tie) as representative; ``from_edge_points`` places a point at its parameter;
    ``from_clusters`` averages a cluster and takes its lowest member. A float field goes through
    the weights and an integer field through the representative; a missing source reads zero;
    ``then`` equals the two transfers in turn, and a mismatched ``after`` is refused.
    """
    no_faces = warp_empty(0, wp.int32, device)
    rows = od.interpolation.Provenance.from_rows(
        wp.array([[2, 2, -1], [0, 1, 3], [3, 1, 0]], dtype=wp.int32, device=device),
        wp.array(
            [[0.5, 0.5, 0.0], [0.25, 0.75, 0.0], [0.5, 0.5, 0.0]], dtype=wp.float32, device=device
        ),
        no_faces,
        4,
        0,
    )
    assert rows.vertex_index.numpy().tolist() == [2, 1, 1]
    values_wp = wp.array([0.0, 4.0, 8.0, 12.0], dtype=wp.float32, device=device)
    assert np.allclose(rows.vertex_values(values_wp).numpy(), [8.0, 3.0, 8.0])
    labels_wp = wp.array([10, 11, 12, 13], dtype=wp.int32, device=device)
    assert rows.vertex_values(labels_wp).numpy().tolist() == [12, 11, 11]

    points = od.interpolation.Provenance.from_edge_points(
        2,
        wp.array([[0, 1], [1, 0]], dtype=wp.int32, device=device),
        no_faces,
        0,
        t=wp.array([0.25, 0.5], dtype=wp.float32, device=device),
    )
    ends_wp = wp.array([0.0, 4.0], dtype=wp.float32, device=device)
    assert np.allclose(points.vertex_values(ends_wp).numpy(), [0.0, 4.0, 1.0, 2.0])
    assert points.vertex_index.numpy().tolist() == [0, 1, 0, 0]

    clusters = od.interpolation.Provenance.from_clusters(
        wp.array([1, -1, 1, 0], dtype=wp.int32, device=device),
        3,
        wp.array([1, -1], dtype=wp.int32, device=device),
        2,
    )
    assert clusters.vertex_index.numpy().tolist() == [3, 0, -1]
    assert np.allclose(clusters.vertex_values(values_wp).numpy(), [12.0, 4.0, 0.0])
    face_labels_wp = wp.array([7, 9], dtype=wp.int32, device=device)
    assert clusters.face_values(face_labels_wp).numpy().tolist() == [9, 0]
    with pytest.raises(ValueError, match="one entry per input face"):
        clusters.face_values(labels_wp)
    with pytest.raises(TypeError, match="cannot carry"):
        clusters.vertex_values(wp.zeros(4, dtype=wp.mat22, device=device))

    chained = points.then(
        od.interpolation.Provenance.from_rows(
            wp.array([[2, 3], [1, -1]], dtype=wp.int32, device=device),
            wp.array([[0.5, 0.5], [1.0, 0.0]], dtype=wp.float32, device=device),
            no_faces,
            4,
            0,
        )
    )
    step_np = od.interpolation.Provenance.from_rows(
        wp.array([[2, 3], [1, -1]], dtype=wp.int32, device=device),
        wp.array([[0.5, 0.5], [1.0, 0.0]], dtype=wp.float32, device=device),
        no_faces,
        4,
        0,
    ).vertex_values(points.vertex_values(ends_wp))
    assert np.allclose(chained.vertex_values(ends_wp).numpy(), step_np.numpy())
    assert np.allclose(chained.vertex_values(ends_wp).numpy(), [1.5, 4.0])
    with pytest.raises(ValueError, match="is not this edit's output"):
        clusters.then(points)

    identity = od.interpolation.Provenance.identity(4, 0, device)
    assert identity.vertex_values(labels_wp).numpy().tolist() == [10, 11, 12, 13]


def test_provenance_constructors_reject_mismatched_tables(device: str) -> None:
    """
    Not a library comparison: each constructor's tables must agree in shape before any launch.

    ``from_rows`` pairs every source with its weight, so two shapes would read one past the other;
    ``from_edge_points`` places one point a row, so a parameter per edge is one a row.
    """
    no_faces = warp_empty(0, wp.int32, device)
    with pytest.raises(ValueError, match="sources and weights must have one shape"):
        od.interpolation.Provenance.from_rows(
            odt.as_array2d(wp.zeros((3, 2), dtype=wp.int32, device=device), wp.int32),
            odt.as_array2d(wp.zeros((3, 3), dtype=wp.float32, device=device), wp.float32),
            no_faces,
            4,
            0,
        )
    with pytest.raises(ValueError, match="t must have one entry per edge, got 1 for 2 edges"):
        od.interpolation.Provenance.from_edge_points(
            2,
            wp.array([[0, 1], [1, 0]], dtype=wp.int32, device=device),
            no_faces,
            0,
            t=wp.array([0.5], dtype=wp.float32, device=device),
        )


@pytest.mark.parametrize(
    ("radius", "sharpness", "k"),
    [
        pytest.param(0.2, 1.0, None, id="ball-r0.2-s1"),
        pytest.param(0.2, 8.0, None, id="ball-r0.2-s8"),
        pytest.param(1.0, 2.0, None, id="ball-r1-s2"),
        pytest.param(1.0, 2.0, 4, id="k4"),
        pytest.param(1.0, 2.0, 16, id="k16"),
    ],
)
@pytest.mark.parity("interpolate_from_points", "pyvista")
def test_interpolate_from_points_matches_pyvista(
    device: str, radius: float, sharpness: float, k: int | None
):
    """
    Class A, element-wise, against ``DataSet.interpolate`` — the same Gaussian kernel.

    The weight was **recovered** from the reference rather than read from its docs: on a two-source
    probe VTK's answer matches ``exp(-(sharpness * d / radius) ** 2)`` to eight digits and nothing
    else (a ``sharpness * (d / radius) ** 2`` form and a Shepard ``1 / d ** sharpness`` form are
    both ruled out, at 0.30153478 against 0.39651675 and 0.13793103). ``sharpness`` is swept as the
    live axis, and the sweep starts at 1.0 because VTK **clamps it up** to that — its own ``0.5``
    behaves as ``1.0``.

    The ``k`` rows are the k-nearest footprint, against ``interpolate(n_points=k)``. Measured: the
    reference still scales the weights by ``radius`` in this mode — the footprint is the only thing
    ``n_points`` changes, so a row of the same ``k`` neighbours interpolates differently at a
    different radius (0.30153478 / 0.44769209 / 0.48687801 at radius 1 / 2 / 4). That is why
    ``radius`` stays required there.
    """
    source_np, values_np, query_np = _scattered_cloud()
    interpolated_pv = _interpolate_pv(source_np, values_np, query_np, radius, sharpness, n_points=k)
    interpolated_wp = _interpolate_wp(
        source_np, values_np, query_np, radius, sharpness, device=device, k=k
    )
    # Anti-vacuity: a radius that reached nothing would make both sides the null value everywhere;
    # a k-nearest footprint always reaches ``k`` sources.
    if k is None:
        assert (interpolated_pv != 0.0).sum() > 0.8 * query_np.shape[0]
    else:
        assert (interpolated_pv != 0.0).all()
    assert np.allclose(interpolated_wp, interpolated_pv, rtol=1e-5, atol=1e-5)


@pytest.mark.parity("interpolate_from_points", "pyvista")
def test_interpolate_from_points_is_exact_at_the_sources(device: str):
    """
    A query on a data point returns that point's value, on both sides — the interpolation property.

    Class A, and it pins a convention rather than a formula: the Gaussian blend of the coincident
    point's *neighbours* would not reproduce the datum (measured 5.39 against 7.0 on a two-source
    probe), so VTK short-circuits a zero distance and ordito copies that.
    """
    source_np, values_np, _ = _scattered_cloud()
    coincident_np = source_np[:5]
    interpolated_pv = _interpolate_pv(source_np, values_np, coincident_np, 0.2, 2.0)
    interpolated_wp = _interpolate_wp(source_np, values_np, coincident_np, 0.2, 2.0, device=device)
    assert np.allclose(interpolated_pv, values_np[:5], rtol=1e-6, atol=1e-6)
    assert np.allclose(interpolated_wp, values_np[:5], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("radius", [0.3, 0.6])
def test_interpolate_from_points_few_query_walk_matches_one_thread_walk(
    device: str, monkeypatch: pytest.MonkeyPatch, radius: float
):
    """
    Ordito against ordito: the few-query walk equals the one-thread walk up to summation order.

    The few-query walk is a block a query, a lane a share of the ball's hash-grid cells, its
    lanes' sums added in a fixed tree; pyvista is the oracle of the mean itself
    (``test_interpolate_from_points_matches_pyvista``). The gate is forced off for the second call.
    A query on a source duplicated with two values reads one of them, the same on every call
    (the few-query walk keeps the higher index, the one-thread walk the last it meets). On the
    CPU both calls take the one-thread walk.
    """
    source_np, values_np, query_np = _scattered_cloud(n_query=400)
    source_np = np.concatenate([source_np, source_np[:1]])
    values_np = np.concatenate([values_np, [values_np[0] + 1.0]])
    query_np = np.concatenate([query_np, source_np[:1]])
    first_np = _interpolate_wp(source_np, values_np, query_np, radius, 2.0, device=device)
    again_np = _interpolate_wp(source_np, values_np, query_np, radius, 2.0, device=device)
    monkeypatch.setattr(od.interpolation.kernel_interpolation, "INTERPOLATE_TILED_MAX_QUERIES", 0)
    one_np = _interpolate_wp(source_np, values_np, query_np, radius, 2.0, device=device)
    assert (one_np[:-1] != 0.0).sum() > 0.8 * (query_np.shape[0] - 1)
    assert np.array_equal(first_np, again_np)
    assert np.allclose(first_np[:-1], one_np[:-1], rtol=1e-6, atol=1e-6)
    assert np.isclose(first_np[-1], values_np[0]) or np.isclose(first_np[-1], values_np[-1])


@pytest.mark.parametrize(
    ("dtype", "width"), [(wp.float32, 1), (wp.vec2, 2), (wp.vec3, 3), (wp.vec4, 4)]
)
def test_interpolate_from_points_by_warps(
    device: str, dtype: type, width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: the means over a warp's balls together are the walks' exactly.

    The walk is the PyVista comparison's above, at query counts too small for the warps. The
    queries sit on sources (some doubled), near them and out of reach.
    """
    rng = np.random.default_rng(23)
    sources_np = rng.random((4_000, 3)).astype(np.float32)
    sources_np[100:120] = sources_np[:20]
    queries_np = np.concatenate(
        [sources_np[:3_000], rng.random((5_005, 3)).astype(np.float32) * 1.5]
    )
    values_np = rng.normal(size=(4_000, width)).astype(np.float32)
    values = wp.array(values_np[:, 0] if width == 1 else values_np, dtype=dtype, device=device)
    sources, queries = points_to_warp(sources_np, device), points_to_warp(queries_np, device)
    by_warps_np, by_walks_np = by_warps_and_by_walks(
        monkeypatch,
        lambda: od.interpolation.interpolate_from_points(sources, values, queries, 0.12),
    )
    assert np.array_equal(by_warps_np, by_walks_np)
    assert np.ptp(by_walks_np) > 1.0


@pytest.mark.parity("interpolate_from_points", "pyvista")
def test_interpolate_from_points_unreached_queries_get_the_null_value(device: str):
    """Class A on the miss case: a radius reaching almost nothing leaves 47 of 50 queries null."""
    source_np, values_np, query_np = _scattered_cloud()
    interpolated_pv = _interpolate_pv(source_np, values_np, query_np, 0.05, 2.0)
    interpolated_wp = _interpolate_wp(source_np, values_np, query_np, 0.05, 2.0, device=device)
    assert (interpolated_pv == 0.0).sum() == 47
    assert np.array_equal(interpolated_wp == 0.0, interpolated_pv == 0.0)
    assert np.allclose(interpolated_wp, interpolated_pv, rtol=1e-5, atol=1e-5)

    # The null value is the caller's, and it is what an unreached query gets.
    far_np = np.array([[100.0, 100.0, 100.0]])
    filled_wp = od.interpolation.interpolate_from_points(
        points_to_warp(source_np, device),
        wp.array(
            np.ascontiguousarray(values_np, dtype=np.float32), dtype=wp.float32, device=device
        ),
        points_to_warp(far_np, device),
        0.2,
        null_value=-7.0,
    )
    assert filled_wp.numpy()[0] == -7.0


def test_interpolate_from_points_vec3_field(device: str):
    """A ``wp.vec3`` field interpolates componentwise, which is the second registered overload."""
    source_np, values_np, query_np = _scattered_cloud()
    vectors_np = np.column_stack((values_np, 2.0 * values_np, -values_np))
    interpolated_wp = od.interpolation.interpolate_from_points(
        points_to_warp(source_np, device),
        points_to_warp(vectors_np, device),
        points_to_warp(query_np, device),
        0.2,
    ).numpy()
    scalar_wp = _interpolate_wp(source_np, values_np, query_np, 0.2, 2.0, device=device)
    assert np.allclose(interpolated_wp[:, 0], scalar_wp, rtol=1e-5, atol=1e-5)
    assert np.allclose(interpolated_wp[:, 1], 2.0 * scalar_wp, rtol=1e-5, atol=1e-5)
    assert np.allclose(interpolated_wp[:, 2], -scalar_wp, rtol=1e-5, atol=1e-5)


def test_interpolate_from_points_guards_and_empty(device: str):
    source_np, values_np, query_np = _scattered_cloud()
    source_wp = points_to_warp(source_np, device)
    values_wp = wp.array(
        np.ascontiguousarray(values_np, dtype=np.float32), dtype=wp.float32, device=device
    )
    query_wp = points_to_warp(query_np, device)
    with pytest.raises(ValueError, match="one entry per source point"):
        od.interpolation.interpolate_from_points(
            source_wp, odt.as_dense(values_wp[:10]), query_wp, 0.2
        )
    with pytest.raises(ValueError, match="radius must be positive"):
        od.interpolation.interpolate_from_points(source_wp, values_wp, query_wp, 0.0)
    with pytest.raises(ValueError, match="k must be positive"):
        od.interpolation.interpolate_from_points(source_wp, values_wp, query_wp, 0.2, k=0)

    # No source points: every query takes ``null_value``, and no queries give nothing.
    empty_points = warp_empty(0, wp.vec3, device)
    empty_values = warp_empty(0, wp.float32, device)
    query_wp = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3, device=device)
    interpolated_wp = od.interpolation.interpolate_from_points(
        empty_points, empty_values, query_wp, 0.5, null_value=3.0
    )
    assert interpolated_wp.list() == [3.0]
    assert (
        od.interpolation.interpolate_from_points(empty_points, empty_values, empty_points, 0.5).size
        == 0
    )
