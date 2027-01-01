"""Regression tests for ``ordito.repair`` against libigl."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypedDict, cast

import igl
import manifold3d as m3
import numpy as np
import open3d as o3d
import pymeshlab as ml
import pytest
import trimesh as tm
import trimesh.repair as tm_repair
import warp as wp
from meshlib import mrmeshnumpy as mn
from meshlib import mrmeshpy as mm
from pymeshfix import _meshfix
from scipy.spatial import KDTree

import ordito as od
from benchmarks.meshes import BUILDERS
from benchmarks.meshes import _handles as handles_slab  # pyright: ignore[reportPrivateUsage]
from tests.comparisons import (
    assert_provenance_describes,
    assert_unordered_rows_equal,
    canonical_winding,
    hausdorff_surface_two_sided,
    lexsort_rows,
    same_partition,
    undirected_edges,
)
from tests.conftest import sphere_irregular_arrays, torus_irregular_arrays
from tests.conversions import (
    meshlib_bitset_to_numpy,
    meshlib_to_trimesh,
    numpy_to_meshlib,
    numpy_to_pymeshfix,
    numpy_to_warp,
    points_to_warp,
    pymeshfix_intersecting_faces,
    pymeshfix_to_numpy,
    trimesh_to_meshlib,
    trimesh_to_open3d,
    trimesh_to_pymeshfix,
    trimesh_to_pymeshlab,
    trimesh_to_pyvista,
    trimesh_to_warp,
    warp_empty,
    warp_to_meshlib,
    warp_to_pymeshfix,
    warp_to_trimesh,
)


class _ComponentCriteria(TypedDict, total=False):
    keep_largest: bool
    min_faces: int
    min_area: float
    min_diameter: float


class _StraightenGates(TypedDict):
    min_normal_dot: float
    max_aspect_ratio: float
    iterations: int


# --------------------------------------------------------------------------------------
# make_solid
# --------------------------------------------------------------------------------------


def _overlapping_spheres_tm() -> tm.Trimesh:
    """Two ``icosphere(2)``s translated 1.2 apart: 72 of 640 faces self-intersect."""
    first_tm = tm.creation.icosphere(subdivisions=2)
    second_tm = tm.creation.icosphere(subdivisions=2)
    second_tm.apply_translation([1.2, 0.0, 0.0])
    joined_tm = tm.util.concatenate([first_tm, second_tm])
    assert isinstance(joined_tm, tm.Trimesh)
    return joined_tm


def _spaced_bowls_tm(count: int, gap: float = 3.0) -> tm.Trimesh:
    """
    Build ``count`` open hemispherical bowls in a row, each ``gap`` apart along ``x``.

    Built here rather than from the ``hemisphere`` fixture, and the reason is a measured limit of
    the pipeline rather than convenience: that fixture is rotated 45 degrees about ``(1, 1, 0)``, so
    three spaced copies have three rims in three different planes, the loop they merge into is badly
    non-planar, and the minimum-weight patch across it self-intersects. ``make_solid`` then cuts the
    patch out and undoes the join -- measured, three separate shells back out (chi = 6), and 17 of
    them at ``gap = 4.0`` on the CPU. With the bowls unrotated the answer is byte-identical at
    ``gap`` 2.5 / 3.0 / 3.5 / 5.0 on both devices: 291 v / 578 f, chi = 2, one component.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=2, radius=1.0)
    bowl_tm = sphere_tm.slice_plane(
        plane_origin=np.zeros(3), plane_normal=np.array([0.0, 0.0, 1.0]), cap=False
    )
    bowl_tm.merge_vertices()
    shells_tm = []
    for index in range(count):
        shell_tm = bowl_tm.copy()
        shell_tm.apply_translation([gap * index, 0.0, 0.0])
        shells_tm.append(shell_tm)
    joined_tm = tm.util.concatenate(shells_tm)
    assert isinstance(joined_tm, tm.Trimesh)
    return joined_tm


def _assert_is_a_solid(vertices_wp: wp.array[wp.vec3], faces_wp: wp.array[wp.int32]) -> tm.Trimesh:
    """Assert the four post-conditions ``make_solid`` exists to establish, together."""
    solid_tm = warp_to_trimesh(vertices_wp, faces_wp)
    assert solid_tm.is_watertight
    assert solid_tm.euler_number == 2
    assert len(solid_tm.split(only_watertight=False)) == 1
    assert int(od.validation.face_self_intersecting_mask(vertices_wp, faces_wp).numpy().sum()) == 0
    return solid_tm


@pytest.mark.parity("make_solid", "pymeshfix")
def test_make_solid_matches_pymeshfix_on_interpenetrating_shells(device: str) -> None:
    """
    Class A (``od.equality.meshes_allclose``): the two answers are the same mesh, face for face.

    ``clean_from_arrays`` is pymeshfix's headline and the reason anyone installs it -- broken
    digitised surface in, single watertight solid out -- and this is ordito's composite of the same
    stages. On two ``icosphere(2)``s translated 1.2 apart (324 v / 640 f, 72 of them
    self-intersecting) both return 162 v / 320 f, watertight, Euler characteristic 2, one
    component, no self-intersecting face. Both sides delete, refill and renumber, and the numbering
    is not part of the answer: the vertices match one to one (worst match **3.3e-08**, float32
    rounding of the same float64 point) and the matched triangles are identical, with the
    identical orientation.

    Mutation probe and margin: the *unrepaired* input sits **1.192** from pymeshfix's answer, and
    keeping a different shell or refilling a hole another way changes the triangle set outright.
    """
    mesh_tm = _overlapping_spheres_tm()
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)

    solid_wp, solid_faces_wp = od.repair.make_solid(vertices_wp, faces_wp)
    _assert_is_a_solid(solid_wp, solid_faces_wp)

    vertices_pmf, faces_pmf = _meshfix.clean_from_arrays(
        np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64),
        np.ascontiguousarray(mesh_tm.faces, dtype=np.int32),
    )
    solid_pmf = tm.Trimesh(vertices_pmf, faces_pmf, process=False)

    # Non-vacuity: the reference really repaired the input rather than passing it through.
    assert faces_pmf.shape[0] < mesh_tm.faces.shape[0]
    assert solid_pmf.is_watertight
    assert solid_pmf.euler_number == 2
    vertices_pmf_wp, faces_pmf_wp = numpy_to_warp(vertices_pmf, faces_pmf, device)
    assert od.equality.meshes_allclose(
        solid_wp, solid_faces_wp, vertices_pmf_wp, faces_pmf_wp, rtol=0.0, atol=1e-6
    )


@pytest.mark.parametrize("mesh_name", ["torus_self_intersecting", "bohemian_dome"])
def test_make_solid_singular_curve_divergence(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Not a parity assert: the input class where the two pipelines part, pinned with numbers.

    A surface that crosses itself along a *curve* rather than in a band has no canonical repair --
    every implementation has to decide how much surface to sacrifice around the singularity, and the
    two decide differently. Measured, both ending in a watertight one-component solid with no
    self-intersecting face:

    | input | ordito | pymeshfix | surface distance |
    |---|---|---|---|
    | ``torus_self_intersecting`` | 419 v, volume -9.60 | 80 v, volume -6.53 | **0.400** |
    | ``bohemian_dome`` | 855 v, volume 1.42 | 747 v, volume -1.54 | **2.615** |

    pymeshfix removes far more of the torus (80 vertices of 256) where ordito cuts closer to the
    intersection; on the dome both are far from the *input* too (2.61 and 2.22), which is what says
    the gap is the question rather than either answer. So this test asserts the post-conditions on
    both sides and records the divergence instead of bounding it -- a surface bound here would
    either be loose enough to mean nothing or would pin one library's sacrifice as correct.

    [`test_make_solid_matches_pymeshfix_on_interpenetrating_shells`] is where the pair *is*
    comparable, and it carries the parity claim.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_faces = mesh_tm.faces.shape[0]
    assert (
        int(
            od.validation.face_self_intersecting_mask(mesh_wp.points, mesh_wp.indices).numpy().sum()
        )
        > 0
    )

    solid_wp, solid_faces_wp = od.repair.make_solid(mesh_wp.points, mesh_wp.indices)
    _assert_is_a_solid(solid_wp, solid_faces_wp)

    vertices_pmf, faces_pmf = _meshfix.clean_from_arrays(
        np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64),
        np.ascontiguousarray(mesh_tm.faces, dtype=np.int32),
    )
    solid_pmf = tm.Trimesh(vertices_pmf, faces_pmf, process=False)

    assert solid_pmf.is_watertight
    assert solid_pmf.euler_number == 2
    # Both sacrificed surface rather than growing it, which is the one thing they do share here.
    assert solid_faces_wp.size // 3 < 2 * n_faces
    assert faces_pmf.shape[0] < n_faces


def test_make_solid_closes_and_connects_open_shells(device: str) -> None:
    """
    Not a library comparison: what ``keep_largest`` and ``join_components`` each mean.

    Three open bowls 3.0 apart are the input that separates them, and both answers are solids --
    which is the point: the flag chooses *which* solid. ``keep_largest`` (the default, and
    ``clean_from_arrays``' own) keeps one shell and caps it, at 97 v / 190 f and volume 2.0235 --
    the same volume pymeshfix reports on this input. Turning it off and welding instead gives one
    connected solid of 291 v / 578 f and volume 6.0706 from all three, a combination no reference
    here can produce: MeshFix has ``joincomp`` but not ``joincomp`` without its component filter.

    The face count separates them independently of the volume, which is what makes the pair an
    assertion about the flags rather than about the geometry: 190 against 578.

    Both numbers are byte-identical across ``gap`` 2.5 / 3.0 / 3.5 / 5.0 and both devices. The input
    is built rather than taken from the ``hemisphere`` fixture for a reason worth reading in
    [`_spaced_bowls_tm`] -- with rotated bowls the welded path does *not* converge, which is a real
    limit of the composite and is documented on ``make_solid`` itself.

    Ordito against ordito on the same input: ``inner_iter=0`` is a valid cap, zero cut-and-refill
    passes. The documented range is non-negative, so zero must run rather than reach the
    ``fix_self_intersections`` guard against a zero pass count; open bowls never intersect, so the
    result is the default call's, byte for byte.
    """
    mesh_tm = _spaced_bowls_tm(3)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)

    largest_wp, largest_faces_wp = od.repair.make_solid(vertices_wp, faces_wp)
    largest_tm = _assert_is_a_solid(largest_wp, largest_faces_wp)

    welded_wp, welded_faces_wp = od.repair.make_solid(
        vertices_wp, faces_wp, keep_largest=False, join_components=True
    )
    welded_tm = _assert_is_a_solid(welded_wp, welded_faces_wp)

    assert largest_faces_wp.size // 3 < mesh_tm.faces.shape[0] // 2
    assert welded_tm.volume > 2.5 * largest_tm.volume
    assert welded_faces_wp.size > largest_faces_wp.size

    uncut_wp, uncut_faces_wp = od.repair.make_solid(vertices_wp, faces_wp, inner_iter=0)
    assert np.array_equal(uncut_faces_wp.numpy(), largest_faces_wp.numpy())
    assert np.array_equal(uncut_wp.numpy(), largest_wp.numpy())


def test_make_solid_reports_provenance(device: str) -> None:
    """
    Not a library comparison: no reference reports where a repaired mesh's elements came from.

    Three open bowls, under both component policies: the stages' provenances are chained into one
    from the input, which must describe the solid -- every vertex names an input vertex (the
    caps add none), the caps' faces have no source and every other face names the input face it
    is. Asking for the provenance does not change the answer.
    """
    mesh_tm = _spaced_bowls_tm(3)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    policies: list[dict[str, Any]] = [{}, {"keep_largest": False, "join_components": True}]
    for kwargs in policies:
        plain_v, plain_f = od.repair.make_solid(vertices_wp, faces_wp, **kwargs)
        new_v, new_f, provenance = od.repair.make_solid(
            vertices_wp, faces_wp, return_provenance=True, **kwargs
        )
        assert np.array_equal(new_v.numpy(), plain_v.numpy())
        assert np.array_equal(new_f.numpy(), plain_f.numpy())
        assert_provenance_describes(
            provenance, vertices_wp, faces_wp, new_v, new_f, sourceless=True
        )
        assert (provenance.vertex_index.numpy() >= 0).all()
        face_index_np = provenance.face_index.numpy()
        assert (face_index_np == -1).any()
        assert (face_index_np >= 0).any()


def test_make_solid_leaves_a_solid_alone(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: a mesh that is already a solid comes back as one, unchanged in size.

    The idempotence case, and the one that would catch a pipeline that "repairs" a clean input --
    a filler that patched a hole that was not there, or a component filter that dropped the mesh.
    The counts are asserted exactly rather than bounded, since nothing here has anything to do.
    """
    mesh_tm, mesh_wp = sphere_irregular

    solid_wp, solid_faces_wp = od.repair.make_solid(mesh_wp.points, mesh_wp.indices)
    solid_tm = _assert_is_a_solid(solid_wp, solid_faces_wp)

    assert solid_faces_wp.size // 3 == mesh_tm.faces.shape[0]
    assert solid_wp.size == mesh_tm.vertices.shape[0]
    assert np.isclose(solid_tm.volume, mesh_tm.volume, rtol=1e-5, atol=1e-5)

    # No repair round at all (only the fills and the component filter) gives the same mesh.
    rounds_off = od.repair.make_solid(mesh_wp.points, mesh_wp.indices, max_iter=0)
    assert np.array_equal(rounds_off[0].numpy(), solid_wp.numpy())
    assert np.array_equal(rounds_off[1].numpy(), solid_faces_wp.numpy())


def _resolve_duplicated_faces_ref(faces_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CPU reference mirroring ``igl::resolve_duplicated_faces``."""
    faces = np.asarray(faces_np, dtype=np.int32).reshape((-1, 3))
    n_faces = faces.shape[0]
    if n_faces == 0:
        return faces.copy(), np.empty(0, dtype=np.int32)

    sorted_faces = np.sort(faces, axis=1)
    unique_sorted, inverse = np.unique(sorted_faces, axis=0, return_inverse=True)
    num_unique = unique_sorted.shape[0]

    kept: list[int] = []
    for ui in range(num_unique):
        member = np.flatnonzero(inverse == ui)
        urow = unique_sorted[ui]
        signed_ids: list[int] = []
        count = 0
        for fi in member:
            row = faces[fi]
            consistent = (
                (row[0] == urow[0] and row[1] == urow[1] and row[2] == urow[2])
                or (row[0] == urow[1] and row[1] == urow[2] and row[2] == urow[0])
                or (row[0] == urow[2] and row[1] == urow[0] and row[2] == urow[1])
            )
            signed = int(fi + 1) if consistent else -int(fi + 1)
            signed_ids.append(signed)
            count += 1 if consistent else -1

        if member.size == 1:
            kept.append(int(member[0]))
            continue
        if count == 1:
            for fid in signed_ids:
                if fid > 0:
                    kept.append(fid - 1)
                    break
        elif count == -1:
            for fid in signed_ids:
                if fid < 0:
                    kept.append(-fid - 1)
                    break
        elif count == 0:
            continue
        else:
            raise ValueError(f"non-orientable duplicate face group {ui} with count {count}")

    if len(kept) == 0:
        return np.empty((0, 3), dtype=np.int32), np.empty(0, dtype=np.int32)
    kept_np = np.asarray(kept, dtype=np.int32)
    return faces[kept_np], kept_np


def _assert_duplicate_vertices_match(
    vertices_np: np.ndarray,
    sv_wp: wp.array[wp.vec3],
    svj_wp: wp.array[wp.int32],
    sf_wp: wp.array[wp.int32] | None = None,
    faces_np: np.ndarray | None = None,
    epsilon: float = 0.0,
) -> None:
    sv_igl, _, svj_igl, sf_igl = (
        igl.remove_duplicate_vertices(vertices_np, faces_np, epsilon)
        if faces_np is not None
        else (*igl.remove_duplicate_vertices(vertices_np, epsilon), None)
    )
    device = sv_wp.device
    # The merge itself, exactly: the two inverse maps induce one partition of the input vertices.
    # Which member represents a class is not compared -- igl's comes from an unstable sort (on
    # ``sphere_irregular`` with its first four vertices duplicated at 500-503 it keeps vertex 502 of
    # the pair {2, 502} and the lower index of the other three) where ordito keeps the first
    # occurrence.
    svj_igl_wp = wp.array(
        np.asarray(svj_igl).ravel().astype(np.int32), dtype=wp.int32, device=device
    )
    assert od.equality.partitions_equal(svj_wp, svj_igl_wp)
    # ordito keeps float32 vertices where igl works in float64, so the surviving position sets are
    # compared with a tolerance rather than exactly (exact equality happens to hold for coordinates
    # that are exactly representable, but not for a mesh with irrational ones).
    sv_igl_wp = points_to_warp(np.asarray(sv_igl), device)
    assert od.equality.points_allclose(sv_wp, sv_igl_wp, rtol=1e-5, atol=1e-5)
    sv_np, svj_np = sv_wp.numpy(), svj_wp.numpy()
    for i, vertex in enumerate(vertices_np):
        assert np.allclose(sv_np[svj_np[i]], vertex, rtol=1e-5, atol=1e-5)
    if sf_wp is not None and faces_np is not None and sf_igl is not None:
        _, sf_igl_wp = numpy_to_warp(np.asarray(sv_igl), np.asarray(sf_igl), device)
        assert od.equality.meshes_allclose(sv_wp, sf_wp, sv_igl_wp, sf_igl_wp, rtol=1e-5, atol=1e-5)


@pytest.mark.parity("remove_unreferenced_vertices", "igl")
@pytest.mark.parametrize("case", ["fully_referenced", "extra_vertices"])
def test_remove_unreferenced_vertices_matches_igl(
    request: pytest.FixtureRequest, device: str, case: str
) -> None:
    """
    Class A: all four returns against ``igl.remove_unreferenced``, with and without spares.

    On the fully referenced ``sphere_irregular`` the call is the identity; with four unreferenced
    vertices appended the compaction is real. The forward map and the inverse map are both compared,
    not just the compacted buffers: a compaction that dropped the right vertices but numbered them
    differently would pass on the first two returns alone, and every caller that keeps per-vertex
    data alongside relies on the maps. The inverse map is the provenance's ``vertex_index``, and
    the provenance describes the compaction.
    """
    if case == "fully_referenced":
        mesh_tm, _mesh_wp = request.getfixturevalue("sphere_irregular")
        vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
        faces_np = np.asarray(mesh_tm.faces, dtype=np.int32)
    else:
        rng = np.random.default_rng(0)
        triangle_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        vertices_np = np.vstack([triangle_np, rng.normal(size=(4, 3))])
        faces_np = np.array([[0, 1, 2]], dtype=np.int32)

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    nv_wp, nf_wp, remap_wp, provenance = od.repair.remove_unreferenced_vertices(
        vertices_wp, faces_wp, return_provenance=True
    )

    nv_igl, nf_igl, remap_igl, inverse_igl = igl.remove_unreferenced(vertices_np, faces_np)

    assert np.allclose(nv_wp.numpy(), nv_igl, rtol=1e-5, atol=1e-5)
    assert np.array_equal(nf_wp.numpy().reshape(-1, 3), nf_igl)
    assert np.array_equal(remap_wp.numpy(), np.asarray(remap_igl).ravel())
    assert np.array_equal(provenance.vertex_index.numpy(), np.asarray(inverse_igl).ravel())
    assert_provenance_describes(provenance, vertices_wp, faces_wp, nv_wp, nf_wp)


@pytest.mark.parity("remove_unreferenced_vertices", "open3d")
def test_remove_unreferenced_matches_open3d(device: str):
    """
    Class A on both compacted buffers -- open3d keeps first-occurrence order like ordito does.

    open3d returns no forward or inverse map (the mesh is mutated in place and read back), so
    unlike the igl tests only the vertices and faces are comparable; the maps stay pinned by igl.
    The four appended vertices make the compaction real, and the interleaved layout (an
    unreferenced vertex *between* referenced ones) is what catches a compaction that preserves
    a prefix instead of an order.
    """
    rng = np.random.default_rng(0)
    referenced_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float64
    )
    # Interleave dead vertices among live ones rather than appending them.
    vertices_full_np = np.insert(referenced_np, [1, 3, 4, 4], rng.normal(size=(4, 3)), axis=0)
    faces_np = np.array([[0, 2, 4], [2, 5, 4]], dtype=np.int32)

    vertices_wp, faces_wp = numpy_to_warp(vertices_full_np, faces_np, device)
    nv_wp, nf_wp, _remap_wp = od.repair.remove_unreferenced_vertices(vertices_wp, faces_wp)

    mesh_o3d = trimesh_to_open3d(tm.Trimesh(vertices_full_np, faces_np, process=False))
    mesh_o3d.remove_unreferenced_vertices()
    vertices_o3d = np.asarray(mesh_o3d.vertices)

    assert vertices_o3d.shape[0] == referenced_np.shape[0]  # the reference really compacted
    assert np.allclose(nv_wp.numpy(), vertices_o3d, rtol=1e-5, atol=1e-5)
    assert np.array_equal(nf_wp.numpy().reshape(-1, 3), np.asarray(mesh_o3d.triangles))


def test_remove_unreferenced_sentinel(device: str):
    vertices_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    faces_np = np.array([[0, 1, -1], [0, 2, 1]], dtype=np.int32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)

    nv_wp, nf_wp, remap_wp = od.repair.remove_unreferenced_vertices(vertices_wp, faces_wp)

    assert np.allclose(nv_wp.numpy(), vertices_np[[0, 1, 2]], rtol=1e-5, atol=1e-5)
    assert np.array_equal(nf_wp.numpy().reshape(-1, 3), faces_np)
    expected_remap = np.array([0, 1, 2], dtype=np.int32)
    assert np.array_equal(remap_wp.numpy(), expected_remap)


def test_remove_unreferenced_vertices_drops_every_vertex_of_a_faceless_mesh(device: str) -> None:
    """
    Not a library comparison: with no face, no vertex is referenced and every one is dropped.

    The remap marks each dropped vertex ``-1``; a pass that skipped the marking on an empty face
    buffer would keep the three loose vertices.
    """
    vertices_wp = points_to_warp(np.eye(3), device)
    faces_wp = warp_empty(0, wp.int32, device)

    nv_wp, nf_wp, remap_wp, provenance = od.repair.remove_unreferenced_vertices(
        vertices_wp, faces_wp, return_provenance=True
    )

    assert nv_wp.size == 0
    assert nf_wp.size == 0
    assert np.array_equal(remap_wp.numpy(), [-1, -1, -1])
    assert provenance.n_vertices == 3
    assert provenance.vertex_index.size == 0


@pytest.mark.parity("remove_unreferenced_vertices", "meshlib")
def test_remove_unreferenced_vertices_matches_meshlib_pack(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], device: str
) -> None:
    """
    Class A on both compacted buffers, and the clearest demonstration of MeshLib's ``pack()``.

    MeshLib has no ``remove_unreferenced_vertices``: dropping a face leaves its now-orphaned vertex
    in the point buffer as an *invalid* entry, and ``Mesh.pack()`` is what compacts the buffers and
    renumbers. Reading before packing is silent and wrong -- measured here on a 42-vertex sphere
    with one interior vertex orphaned: ``points.size()`` reads **42** and ``getNumpyVerts`` returns
    42 rows while ``numValidVerts`` reads **41**, so a comparison that skipped the pack would report
    a vertex ordito had removed as a disagreement. After the pack both sides read 41 and 75 faces.

    The orphaned vertex is chosen *interior* deliberately: the converter sizes its point buffer by
    ``F.max() + 1``, so a **trailing** unreferenced vertex is dropped by
    [`numpy_to_meshlib`][tests.conversions.numpy_to_meshlib] before MeshLib ever sees it and the
    comparison would be vacuous. Positions are compared after a lexsort because the two compactions
    renumber differently; the face *count* is exact on both sides.
    """
    mesh_tm, _mesh_wp = sphere_irregular
    orphan = 7
    faces_np = mesh_tm.faces[~(mesh_tm.faces == orphan).any(axis=1)]
    n_vertices = mesh_tm.vertices.shape[0]

    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, faces_np, device)
    kept_wp, kept_faces_wp, _remap_wp = od.repair.remove_unreferenced_vertices(
        vertices_wp, faces_wp
    )

    mesh_ml = numpy_to_meshlib(mesh_tm.vertices, faces_np)
    # The state pack() exists for, asserted rather than described: the buffer still holds it.
    assert mesh_ml.points.size() == n_vertices
    assert mn.getNumpyVerts(mesh_ml).shape[0] == n_vertices
    assert mesh_ml.topology.numValidVerts() == n_vertices - 1
    packed_tm = meshlib_to_trimesh(mesh_ml)

    assert packed_tm.vertices.shape[0] == n_vertices - 1  # the reference really compacted
    assert kept_wp.size == packed_tm.vertices.shape[0]
    assert kept_faces_wp.size // 3 == packed_tm.faces.shape[0]
    assert np.allclose(
        lexsort_rows(np.round(kept_wp.numpy().astype(np.float64), 5)),
        lexsort_rows(np.round(packed_tm.vertices, 5)),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parity(
    "remove_unreferenced_vertices",
    "pymeshfix",
    benchmarked=False,
    reason="load_array *is* the operation here -- it drops unreferenced vertices as part of the "
    "connectivity repair it runs before returning -- so there is nothing separable to time and a "
    "row would price the 67.9 ms load on bunny_decimated under this group's name. The answer is "
    "the loaded mesh, which is exactly what this test reads.",
)
@pytest.mark.parametrize("placement", ["trailing", "interior", "spread"])
def test_remove_unreferenced_vertices_matches_pymeshfix(device: str, placement: str) -> None:
    """
    Class A on the compacted buffer, positions equal **in order** -- the strongest form available.

    Unusual among the pymeshfix comparisons in that the reference is the *loader*: ``load_array``
    runs a connectivity fix before it returns anything, and dropping unreferenced vertices is part
    of it. So there is no call to make -- the mesh that comes back is the answer -- and unlike
    MeshLib's ``pack()`` (which renumbers in its own order and forces a lexsort) it preserves the
    survivors' relative order, so the two buffers compare element for element with no
    canonicalization at all.

    Three placements, because the two references that size their vertex buffer by ``F.max() + 1``
    behave *differently* by position and this one does not: a **trailing** spare, an **interior**
    one, and three spread through the buffer all come back as the same 162 positions in the same
    order. That is what makes the class-A claim safe here where
    [`test_remove_unreferenced_vertices_matches_meshlib_pack`] has to lexsort.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=2)
    vertices_np, faces_np = np.asarray(mesh_tm.vertices), np.asarray(mesh_tm.faces)
    if placement == "trailing":
        padded_np = np.vstack([vertices_np, [[5.0, 5.0, 5.0]]])
        shifted_np = faces_np
    elif placement == "interior":
        padded_np = np.vstack([vertices_np[:5], [[5.0, 5.0, 5.0]], vertices_np[5:]])
        shifted_np = np.where(faces_np >= 5, faces_np + 1, faces_np)
    else:
        padded_np = np.vstack(
            [
                vertices_np[:3],
                [[9.0, 0.0, 0.0]],
                vertices_np[3:20],
                [[9.0, 1.0, 0.0]],
                vertices_np[20:],
                [[9.0, 2.0, 0.0]],
            ]
        )
        shifted_np = np.where(
            faces_np >= 20, faces_np + 2, np.where(faces_np >= 3, faces_np + 1, faces_np)
        )

    vertices_wp, faces_wp = numpy_to_warp(padded_np, shifted_np, device)
    kept_wp, kept_faces_wp, _remap_wp = od.repair.remove_unreferenced_vertices(
        vertices_wp, faces_wp
    )

    kept_pmf, kept_faces_pmf = pymeshfix_to_numpy(numpy_to_pymeshfix(padded_np, shifted_np))

    # Non-vacuity: the reference really dropped the spares rather than passing the buffer through.
    assert kept_pmf.shape[0] == vertices_np.shape[0] < padded_np.shape[0]
    assert kept_faces_pmf.shape[0] == faces_np.shape[0]
    assert kept_wp.size == kept_pmf.shape[0]
    assert kept_faces_wp.size // 3 == kept_faces_pmf.shape[0]
    assert np.allclose(kept_wp.numpy().astype(np.float64), kept_pmf, rtol=1e-5, atol=1e-5)


@pytest.mark.parity("remove_unreferenced_vertices", "pymeshlab", "pyvista", "trimesh")
def test_remove_unreferenced_vertices_matches_pymeshlab_pyvista_and_trimesh(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], device: str
) -> None:
    """
    Class A on both compacted buffers, in order, against three more compactions.

    MeshLab's ``meshing_remove_unreferenced_vertices``, VTK's ``remove_unused_points`` and
    trimesh's ``Trimesh.remove_unreferenced_vertices`` all keep the survivors in input order, as
    ordito does, so the vertex buffers compare row for row and the face buffers exactly. The
    input orphans an interior vertex of ``sphere_irregular`` (its faces dropped) and inserts four
    unreferenced points at the front, the middle and the end of the buffer: a compaction that kept
    a prefix, or that sized its buffer by ``F.max() + 1``, fails on one of them. 500 + 4 vertices
    come back as 499 on every side.
    """
    mesh_tm, _mesh_wp = sphere_irregular
    orphan = 7
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.asarray(mesh_tm.faces, dtype=np.int64)
    faces_np = faces_np[~(faces_np == orphan).any(axis=1)]
    spares_np = np.random.default_rng(2).normal(size=(4, 3))
    slots = [0, 250, 250, vertices_np.shape[0]]
    padded_np = np.insert(vertices_np, slots, spares_np, axis=0)
    shift_np = np.searchsorted(np.asarray(slots), np.arange(vertices_np.shape[0]), side="right")
    padded_faces_np = (faces_np + shift_np[faces_np]).astype(np.int32)
    assert np.array_equal(padded_np[padded_faces_np], vertices_np[faces_np])

    vertices_wp, faces_wp = numpy_to_warp(padded_np, padded_faces_np, device)
    kept_wp, kept_faces_wp, _remap_wp = od.repair.remove_unreferenced_vertices(
        vertices_wp, faces_wp
    )

    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(ml.Mesh(padded_np, padded_faces_np))
    meshset_pml.meshing_remove_unreferenced_vertices()
    vertices_pml = meshset_pml.current_mesh().vertex_matrix()
    faces_pml = meshset_pml.current_mesh().face_matrix()

    kept_pv = trimesh_to_pyvista(
        tm.Trimesh(padded_np, padded_faces_np, process=False)
    ).remove_unused_points()
    vertices_pv, faces_pv = np.asarray(kept_pv.points), np.asarray(kept_pv.regular_faces)

    kept_tm = tm.Trimesh(padded_np, padded_faces_np, process=False)
    kept_tm.remove_unreferenced_vertices()
    vertices_tm, faces_tm = np.asarray(kept_tm.vertices), np.asarray(kept_tm.faces)

    n_kept = vertices_np.shape[0] - 1
    assert kept_wp.size == n_kept
    for vertices_ref, faces_ref in (
        (vertices_pml, faces_pml),
        (vertices_pv, faces_pv),
        (vertices_tm, faces_tm),
    ):
        assert vertices_ref.shape[0] == n_kept  # the reference really compacted
        assert np.allclose(kept_wp.numpy(), vertices_ref, rtol=1e-5, atol=1e-5)
        assert np.array_equal(kept_faces_wp.numpy().reshape(-1, 3), faces_ref)


_DUPLICATE_VERTEX_CASES = {
    # Two exactly coincident positions, no faces.
    "exact": ([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], None, 0.0),
    # Two pairs a hair apart, inside the tolerance.
    "epsilon": ([[0.0, 0.0, 0.0], [1e-9, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1e-9, 0.0]], None, 1e-8),
    # The exact pair again, now referenced by faces that must be remapped.
    "faces": (
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0, 1, 3], [2, 1, 3]],
        0.0,
    ),
}


@pytest.mark.parity("remove_duplicated_vertices", "igl")
@pytest.mark.parametrize("case", list(_DUPLICATE_VERTEX_CASES))
def test_remove_duplicated_vertices_matches_igl(device: str, case: str) -> None:
    """
    Class A against ``igl.remove_duplicate_vertices`` (``od.equality``): survivors, map and faces.

    Both libraries renumber the survivors, so the surviving positions are compared as a point set
    (``points_allclose``), the two maps as partitions of the input (``partitions_equal``) and, with
    faces, the remapped mesh up to numbering (``meshes_allclose``); every input vertex must also map
    onto a survivor at its own position.
    """
    vertices_list, faces_list, epsilon = _DUPLICATE_VERTEX_CASES[case]
    vertices_np = np.array(vertices_list, dtype=np.float64)
    # Non-vacuity: the reference itself merges, so what is compared below is a real weld.
    survivors_igl = np.asarray(igl.remove_duplicate_vertices(vertices_np, epsilon)[0])
    assert 0 < survivors_igl.shape[0] < vertices_np.shape[0]
    if faces_list is None:
        vertices_wp = points_to_warp(vertices_np, device)
        sv_wp, _, svj_wp, _ = od.repair.remove_duplicated_vertices(
            vertices_wp, warp_empty(0, wp.int32, device), epsilon=epsilon
        )
        _assert_duplicate_vertices_match(vertices_np, sv_wp, svj_wp, epsilon=epsilon)
    else:
        faces_np = np.array(faces_list, dtype=np.int32)
        vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
        sv_wp, _, svj_wp, sf_wp = od.repair.remove_duplicated_vertices(
            vertices_wp, faces_wp, epsilon
        )
        _assert_duplicate_vertices_match(
            vertices_np, sv_wp, svj_wp, sf_wp, faces_np, epsilon=epsilon
        )


def test_duplicate_vertex_inverse_matches_the_documented_quantization(device: str) -> None:
    """
    Class A (``od.equality.partitions_equal``): the classes are the ``epsilon`` grid cells.

    ``hash_vector_rows`` snaps each coordinate to a multiple of ``epsilon`` measured from the data's
    own minimum corner, so that is the numpy oracle. Only the *partition* is shared -- ordito names
    a class by its hash-table slot and ``np.unique`` numbers them in lexicographic order -- so the
    two are compared up to the names of their labels. Measured 34 classes on both sides, out of
    60 input positions, so the comparison is neither all-merged nor all-distinct.
    """
    epsilon = 1e-3
    rng = np.random.default_rng(9)
    positions_np = rng.integers(0, 4, size=(60, 3)).astype(np.float32) * 0.25
    # Jitter well inside one cell, so a correct implementation merges exactly the seeded collisions.
    positions_np += rng.normal(scale=1e-5, size=positions_np.shape).astype(np.float32)
    positions_wp = points_to_warp(positions_np, device)

    inverse_wp = od.repair.duplicate_vertex_inverse(positions_wp, epsilon)
    inverse_np = inverse_wp.numpy()

    cells_np = np.rint((positions_np - positions_np.min(axis=0)) / epsilon).astype(np.int64)
    _cells_np, expected_np = np.unique(cells_np, axis=0, return_inverse=True)
    assert 1 < int(expected_np.max()) + 1 < positions_np.shape[0]
    assert int(inverse_np.max()) + 1 == int(expected_np.max()) + 1
    expected_wp = wp.array(expected_np.ravel().astype(np.int32), dtype=wp.int32, device=device)
    assert od.equality.partitions_equal(inverse_wp, expected_wp)


def test_duplicate_vertex_inverse_at_zero_epsilon_collapses_bitwise_equal_positions(
    device: str,
) -> None:
    """
    The ``epsilon == 0`` branch, on the input its docstring promises it handles reliably.

    A relative bucket is not an equality test, and the Notes say so; what it *does* guarantee is
    collapsing positions that are already bitwise equal, including across ``+0.0`` / ``-0.0``. Three
    classes from five rows here, so neither the merge nor the separation is vacuous.
    """
    positions_np = np.array(
        [[0.0, 0.0, 0.0], [-0.0, -0.0, -0.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [5.0, 5.0, 5.0]],
        dtype=np.float32,
    )
    positions_wp = points_to_warp(positions_np, device)

    inverse_np = od.repair.duplicate_vertex_inverse(positions_wp, 0.0).numpy()

    assert int(inverse_np.max()) + 1 == 3
    assert inverse_np[0] == inverse_np[1]
    assert inverse_np[2] == inverse_np[3]
    assert len({int(inverse_np[0]), int(inverse_np[2]), int(inverse_np[4])}) == 3


def test_duplicate_vertex_inverse_is_what_remove_duplicated_vertices_remaps_by(device: str) -> None:
    """
    The reason it is public: the same map ``remove_duplicated_vertices`` used, for other attributes.

    A caller remapping per-vertex colors or UVs needs the map without the deduplicated buffers, so
    what has to hold is that applying it to the faces reproduces that function's own remapped face
    buffer, and that gathering the deduplicated positions by it returns the input to within
    ``epsilon``.
    """
    epsilon = 1e-3
    base_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    positions_np = np.vstack((base_np, base_np + 1e-6, base_np[[0]])).astype(np.float32)
    faces_np = np.array([[0, 1, 2], [3, 4, 5], [6, 1, 2]], dtype=np.int32)
    positions_wp, faces_wp = numpy_to_warp(positions_np, faces_np, device)

    inverse_np = od.repair.duplicate_vertex_inverse(positions_wp, epsilon).numpy()

    unique_wp, _indices_wp, _inverse_wp, unique_faces_wp = od.repair.remove_duplicated_vertices(
        positions_wp, faces_wp, epsilon
    )
    assert unique_wp.size == 3
    assert np.array_equal(unique_faces_wp.numpy(), inverse_np[faces_np.reshape(-1)])
    assert np.abs(unique_wp.numpy()[inverse_np] - positions_np).max() <= epsilon


@pytest.mark.parametrize("dtype", [wp.vec2, wp.int32])
def test_split_vertices_by_corner_values_matches_a_numpy_oracle(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], dtype: type
) -> None:
    """
    Not a library comparison: no reference splits by an ``int32`` field or returns the provenance.

    MeshLab splits by a ``vec2`` texcoord, compared in the next test.

    The oracle is the definition: one output vertex per distinct ``(vertex, value)`` pair, ordered
    by vertex. The split mesh carries each corner's own value back, sits at its sources'
    positions, keeps the input's faces as triangles of the same positions, and welding it with the
    values as a key returns the same vertex count while welding by position alone closes every
    seam. The atlas has a real seam (two charts by
    ``x``-sign), so the answer is neither the input vertices nor the corners.
    """
    mesh_tm, mesh_wp = sphere_irregular
    device = mesh_wp.points.device
    faces_np = mesh_wp.indices.numpy()
    corners_np = mesh_wp.points.numpy()[faces_np]
    chart_np = np.repeat(corners_np.reshape(-1, 3, 3).mean(axis=1)[:, 0] > mesh_tm.centroid[0], 3)
    if dtype == wp.vec2:
        values_np = (corners_np[:, :2] * 0.25 + chart_np[:, None]).astype(np.float32)
    else:
        values_np = chart_np.astype(np.int32)
    values_wp = wp.array(values_np, dtype=dtype, device=device)
    new_v, new_f, new_values, provenance = od.repair.split_vertices_by_corner_values(
        mesh_wp.points, mesh_wp.indices, values_wp, return_provenance=True
    )
    keys = sorted(
        {
            (int(v), tuple(np.atleast_1d(x).tolist()))
            for v, x in zip(faces_np, values_np, strict=True)
        }
    )
    assert mesh_wp.points.size < new_v.size == len(keys) < faces_np.size  # a real split
    assert [int(v) for v, _ in keys] == provenance.vertex_index.numpy().tolist()
    assert np.array_equal(new_values.numpy()[new_f.numpy()], values_np)
    assert_provenance_describes(provenance, mesh_wp.points, mesh_wp.indices, new_v, new_f)

    welded_v, _index, _inverse, _faces = od.repair.remove_duplicated_vertices(
        new_v, new_f, 1e-7, vertex_values=new_values
    )
    assert welded_v.size == new_v.size
    position_v, _index, _inverse, _faces = od.repair.remove_duplicated_vertices(new_v, new_f, 1e-7)
    assert position_v.size == mesh_wp.points.size


@pytest.mark.parity("split_vertices_by_corner_values", "pymeshlab")
def test_split_vertices_by_corner_values_matches_pymeshlab(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A: ``meshing_vertex_attribute_seam(texcoordmode="Wedge")`` splits by corner texcoords.

    MeshLab makes one vertex per distinct ``(vertex, wedge texcoord)`` pair and copies the
    texcoord onto it, as ordito does, but numbers the copies its own way, and the copies of one
    vertex share a position, so neither ``meshes_allclose`` nor a lexsort can match them. Each
    output vertex is named by its pair instead -- its source vertex (ordito's provenance; MeshLab's
    copies sit exactly on an input position) and its texcoord -- and the two meshes compare as the
    same set of names and the same faces over them, in the same face order. The two-chart atlas
    splits 500 vertices into 552 on both sides; ``texcoordmode="Vertex"`` would split none.
    """
    mesh_tm, mesh_wp = sphere_irregular
    device = mesh_wp.points.device
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.asarray(mesh_tm.faces, dtype=np.int32)
    corners_np = vertices_np[faces_np]
    chart_np = np.repeat(corners_np.mean(axis=1)[:, 0] > vertices_np[:, 0].mean(), 3)
    uv_np = (corners_np.reshape(-1, 3)[:, :2] * 0.25 + chart_np[:, None]).astype(np.float32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    new_v, new_f, new_uv, provenance = od.repair.split_vertices_by_corner_values(
        vertices_wp, faces_wp, wp.array(uv_np, dtype=wp.vec2, device=device), return_provenance=True
    )

    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(
        ml.Mesh(vertices_np, faces_np, w_tex_coords_matrix=uv_np.astype(np.float64))
    )
    meshset_pml.meshing_vertex_attribute_seam(texcoordmode="Wedge")
    split_pml = meshset_pml.current_mesh()
    positions_pml = split_pml.vertex_matrix()
    source_pml = np.asarray(KDTree(vertices_np).query(positions_pml)[1], dtype=np.int64)
    assert np.array_equal(vertices_np[source_pml], positions_pml)
    names_pml = [
        (int(source), tuple(uv.tolist()))
        for source, uv in zip(
            source_pml, split_pml.vertex_tex_coord_matrix().astype(np.float32), strict=True
        )
    ]
    names_wp = [
        (int(source), tuple(uv.tolist()))
        for source, uv in zip(provenance.vertex_index.numpy(), new_uv.numpy(), strict=True)
    ]

    assert vertices_np.shape[0] < len(names_pml) == len(set(names_pml))  # a real split
    assert sorted(names_wp) == sorted(names_pml)
    number = {name: index for index, name in enumerate(sorted(names_wp))}
    faces_named_wp = np.array([number[names_wp[i]] for i in new_f.numpy()])
    faces_named_pml = np.array([number[names_pml[i]] for i in split_pml.face_matrix().ravel()])
    assert np.array_equal(faces_named_wp, faces_named_pml)
    assert np.allclose(new_v.numpy(), vertices_np[provenance.vertex_index.numpy()], atol=1e-6)


@pytest.mark.parametrize("dtype", [wp.vec3, wp.int32])
def test_split_vertices_by_corner_values_ring_and_sorted_groupings_agree(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], dtype: type
) -> None:
    """
    Ordito against ordito: the ring grouping and the sort it falls back to number classes alike.

    No reference numbers ``(vertex, value)`` classes; the sorted grouping is the definition the
    ring comparison must reproduce bit for bit (values ordered by their words as unsigned
    integers, so negative floats sort after positive ones, and ``-0.0`` folded into ``0.0``). The
    values take a few levels per vertex so rings hold several distinct values and repeats.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    device = mesh_wp.points.device
    faces = mesh_wp.indices
    rng = np.random.default_rng(11)
    width = 3 if dtype == wp.vec3 else 1
    if dtype == wp.vec3:
        values_np = rng.integers(-2, 3, size=(faces.size, width)).astype(np.float32) * 0.5
        values_np[rng.random(values_np.shape) < 0.2] = -0.0
    else:
        values_np = rng.integers(-3, 3, size=faces.size).astype(np.int32)
    values = wp.array(values_np, dtype=dtype, device=device)
    words = wp.array(values_np.view(np.int32).reshape(-1), dtype=wp.int32, device=device)
    n_vertices = mesh_wp.points.size
    inverse, first = od.repair._exact_value_classes(faces, values, n_vertices)  # pyright: ignore[reportPrivateUsage]
    inverse_sorted, first_sorted = od.repair._sorted_value_classes(  # pyright: ignore[reportPrivateUsage]
        faces, words, width, dtype == wp.vec3, n_vertices
    )
    assert np.unique(inverse_sorted.numpy()).size > n_vertices  # a real split
    assert np.array_equal(inverse.numpy(), inverse_sorted.numpy())
    assert np.array_equal(first.numpy(), first_sorted.numpy())


def test_split_vertices_by_corner_values_splits_a_long_ring(device: str) -> None:
    """
    Not a library comparison: the oracle is the definition, on a hub the ring grouping hands off.

    A fan of 200 triangles gives its centre a ring of 200 corners, past ``VALUE_RING_LONG``, so the
    whole mesh is grouped by the sort; the classes are still one per distinct ``(vertex, value)``
    pair, ordered by vertex, and carry each corner's value back.
    """
    n = 200
    angles = np.arange(n) * 2.0 * np.pi / n
    rim_np = np.c_[np.cos(angles), np.sin(angles), np.zeros(n)]
    vertices_np = np.vstack([[0.0, 0.0, 0.0], rim_np]).astype(np.float32)
    faces_np = np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)], dtype=np.int32)
    vertices, faces = numpy_to_warp(vertices_np, faces_np, device)
    values_np = np.random.default_rng(5).integers(0, 4, size=faces.size).astype(np.int32)
    new_v, new_f, new_values, provenance = od.repair.split_vertices_by_corner_values(
        vertices, faces, wp.array(values_np, dtype=wp.int32, device=device), return_provenance=True
    )
    keys = sorted(set(zip(faces_np.reshape(-1).tolist(), values_np.tolist(), strict=True)))
    assert np.unique(values_np[faces_np.reshape(-1) == 0]).size == 4  # the hub splits
    assert new_v.size == len(keys)
    assert [v for v, _ in keys] == provenance.vertex_index.numpy().tolist()
    assert np.array_equal(new_values.numpy()[new_f.numpy()], values_np)


def test_split_vertices_by_corner_values_folds_negative_zero(device: str) -> None:
    """Not a library comparison: ``-0.0`` and ``0.0`` are one value, as IEEE-754 defines."""
    vertices, faces = od.creation.box(device=device)
    values_np = np.where(np.arange(faces.size) % 2 == 0, 0.0, -0.0).astype(np.float32)
    new_v, _new_f, _values = od.repair.split_vertices_by_corner_values(
        vertices, faces, wp.array(values_np, dtype=wp.float32, device=device)
    )
    assert new_v.size == vertices.size
    with pytest.raises(ValueError, match="one entry per corner"):
        od.repair.split_vertices_by_corner_values(
            vertices, faces, wp.zeros(3, dtype=wp.float32, device=device)
        )
    with pytest.raises(TypeError, match="float32 or int32"):
        od.repair.split_vertices_by_corner_values(
            vertices, faces, wp.zeros(faces.size, dtype=wp.float64, device=device)
        )


def test_remove_duplicated_vertices_keeps_vertices_whose_values_differ(device: str) -> None:
    """
    Not a library comparison: the value key is ordito's extension of the weld.

    A box soup with a colour per side welds to the cube's 8 corners by position, and to 24 (three
    colours meet at each corner) when the colours must agree too; the classes are still numbered by
    first occurrence, so the representatives ascend.
    """
    vertices, faces = od.creation.box(device=device)
    soup_np = vertices.numpy()[faces.numpy()]
    normals, _ = od.triangles.face_normals_and_areas(vertices, faces)
    colors_np = np.repeat(np.abs(normals.numpy()), 3, axis=0)
    soup_wp = wp.array(soup_np, dtype=wp.vec3, device=device)
    soup_faces = od.array.arange(faces.size, device=device)
    colors_wp = wp.array(colors_np, dtype=wp.vec3, device=device)
    by_position = od.repair.remove_duplicated_vertices(soup_wp, soup_faces, 1e-6)
    by_color = od.repair.remove_duplicated_vertices(
        soup_wp, soup_faces, 1e-6, vertex_values=colors_wp
    )
    assert (by_position[0].size, by_color[0].size) == (8, 24)
    first_np = by_color[1].numpy()
    assert np.all(np.diff(first_np) > 0)
    inverse_np = by_color[2].numpy()
    assert np.array_equal(colors_np[first_np][inverse_np], colors_np)
    with pytest.raises(ValueError, match="one entry per vertex"):
        od.repair.remove_duplicated_vertices(
            soup_wp, soup_faces, vertex_values=wp.array(colors_np[:5], dtype=wp.vec3, device=device)
        )


@pytest.mark.parametrize(
    "faces_list",
    [
        [[0, 1, 2], [0, 1, 2], [0, 2, 1], [0, 2, 1]],
        [[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 2, 1], [0, 2, 1]],
    ],
    ids=["cancelling", "keep_positive"],
)
def test_resolve_duplicated_faces_small_groups(device: str, faces_list: list[list[int]]) -> None:
    """
    Class A against ``igl.resolve_duplicated_faces`` and its NumPy transcription, on one group.

    Two copies each way cancel to nothing; three against two leave one face of the majority
    winding. Both the kept faces and the kept indices must match exactly.
    """
    faces_np = np.array(faces_list, dtype=np.int32)
    faces_wp = wp.array(
        np.ascontiguousarray(faces_np.reshape(-1), dtype=np.int32), dtype=wp.int32, device=device
    )

    f2_wp, j_wp = od.repair.resolve_duplicated_faces(faces_wp)
    f2_np, j_np = _resolve_duplicated_faces_ref(faces_np)
    f2_igl, j_igl = igl.resolve_duplicated_faces(faces_np.astype(np.int64))

    assert np.array_equal(f2_wp.numpy().reshape(-1, 3), f2_np)
    assert np.array_equal(j_wp.numpy(), j_np)
    assert np.array_equal(f2_wp.numpy().reshape(-1, 3), f2_igl)
    assert np.array_equal(j_wp.numpy(), j_igl)


def test_resolve_duplicated_faces_raises_on_a_non_orientable_group(device: str) -> None:
    """
    Not a library comparison: the raise is ordito's own contract, and its message names the group.

    Two copies of one face in the *same* winding have signed count ``2``, which no cancellation
    resolves; the singles around it must not hide the error, and the message must carry the count.
    """
    faces_np = np.array([[3, 4, 5], [0, 1, 2], [6, 7, 8], [0, 1, 2]], dtype=np.int32)
    with pytest.raises(ValueError, match="with count 2"):
        _resolve_duplicated_faces_ref(faces_np)  # the reference rejects it too
    faces_wp = wp.array(faces_np.reshape(-1), dtype=wp.int32, device=device)
    with pytest.raises(ValueError, match="with signed count 2"):
        od.repair.resolve_duplicated_faces(faces_wp)


def _faces_with_duplicate_groups_np(base_np: np.ndarray, seed: int) -> np.ndarray:
    """
    Faces exercising every branch of the signed-count rule, shuffled.

    Of ``base_np``'s rows: the first third stay single, the next fifth become cancelling pairs, and
    the rest split between groups with a positive majority (two copies against one reversed) and a
    negative one (one copy against two reversed).
    """
    n = base_np.shape[0]
    singles, pairs, positive, negative = np.split(base_np, [n // 3, n // 3 + n // 5, 3 * n // 4])
    groups = [
        singles,
        pairs,
        pairs[:, ::-1],
        positive,
        positive,
        positive[:, ::-1],
        negative,
        negative[:, ::-1],
        negative[:, ::-1],
    ]
    faces_np = np.vstack(groups)
    return np.ascontiguousarray(np.random.default_rng(seed).permutation(faces_np, axis=0))


@pytest.mark.parity("resolve_duplicated_faces", "igl")
@pytest.mark.parametrize("source", ["index_grid", "sphere_irregular"])
def test_resolve_duplicated_faces_matches_igl(
    request: pytest.FixtureRequest, device: str, source: str
) -> None:
    """
    Class A: both returns against ``igl.resolve_duplicated_faces``, up to face order.

    Both keep the first member of the majority winding; libigl emits the surviving groups ascending
    lexicographically by their sorted corners, the default in input order. So the kept indices
    compare as sets (ordito's ascending), the kept faces through
    [`faces_equal`][ordito.equality.faces_equal] and as the input rows the indices name, and
    ``method="igl"`` compares buffer for buffer, in libigl's order. The NumPy transcription of the
    rule is asserted equal too, since it is what the small-group test below rests on.

    The input exercises all four outcomes -- singles, cancelling pairs, positive and negative
    majorities -- shuffled, on a grid of index triples and on ``sphere_irregular``'s faces. igl
    *drops* a non-orientable group where the default raises
    ([`test_resolve_duplicated_faces_raises_on_a_non_orientable_group`]), so no such group is
    planted here; ``method="igl"`` drops it too
    ([`test_resolve_duplicated_faces_igl_method_drops_unorientable_groups`]).
    """
    if source == "index_grid":
        pool = np.stack(np.meshgrid(np.arange(12), np.arange(12, 24), np.arange(24, 36)), -1)
        rng = np.random.default_rng(17)
        base_np = rng.permutation(pool.reshape(-1, 3), axis=0)[:300].astype(np.int32)
    else:
        mesh_tm, _mesh_wp = request.getfixturevalue("sphere_irregular")
        base_np = np.asarray(mesh_tm.faces, dtype=np.int32)
    faces_np = _faces_with_duplicate_groups_np(base_np, seed=3)
    faces_wp = wp.array(faces_np.reshape(-1), dtype=wp.int32, device=device)

    f2_wp, j_wp = od.repair.resolve_duplicated_faces(faces_wp)
    f2_igl_order_wp, j_igl_order_wp = od.repair.resolve_duplicated_faces(faces_wp, method="igl")
    f2_igl, j_igl = igl.resolve_duplicated_faces(faces_np.astype(np.int64))
    f2_np, j_np = _resolve_duplicated_faces_ref(faces_np)

    # Non-vacuity: groups cancelled (fewer kept than distinct triangles) and some were not, and the
    # two orders differ.
    assert 0 < np.asarray(j_igl).size < base_np.shape[0]
    assert not np.array_equal(np.sort(j_igl), j_igl)
    assert np.array_equal(j_wp.numpy(), np.sort(j_igl))
    assert np.array_equal(f2_wp.numpy().reshape(-1, 3), faces_np[j_wp.numpy()])
    f2_igl_wp = wp.array(
        np.asarray(f2_igl, dtype=np.int32).reshape(-1), dtype=wp.int32, device=device
    )
    assert od.equality.faces_equal(f2_wp, f2_igl_wp)
    assert np.array_equal(j_igl_order_wp.numpy(), j_igl)
    assert np.array_equal(f2_igl_order_wp.numpy().reshape(-1, 3), f2_igl)
    assert np.array_equal(j_np, j_igl)
    assert np.array_equal(f2_np, f2_igl)


def _faces_with_unorientable_groups_np(base_np: np.ndarray, seed: int) -> np.ndarray:
    """
    ``_faces_with_duplicate_groups_np`` plus groups no cancellation resolves, shuffled.

    A tenth of the base rows gain a same-winding copy with its corners rotated (signed count 2), and
    another tenth two reversed copies against none (signed count -2), so the four first-occurrence
    and cancelling rules all disagree somewhere.
    """
    n = base_np.shape[0]
    faces_np = _faces_with_duplicate_groups_np(base_np, seed)
    rotated = np.roll(base_np[: n // 10], 1, axis=1)
    reversed_twice = base_np[n // 10 : n // 5, ::-1]
    extra = np.vstack([rotated, reversed_twice, reversed_twice])
    return np.ascontiguousarray(
        np.random.default_rng(seed + 1).permutation(np.vstack([faces_np, extra]), axis=0)
    )


@pytest.mark.parity("resolve_duplicated_faces", "igl")
def test_resolve_duplicated_faces_igl_method_drops_unorientable_groups(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A: ``method="igl"`` is ``igl.resolve_duplicated_faces`` on groups the default rejects.

    The input plants groups of signed count ``+2`` and ``-2``, on which the default raises; libigl's
    release build drops them, and so does ``"igl"``, the other groups decided as by the default.
    Both returns compare buffer for buffer.
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_np = _faces_with_unorientable_groups_np(np.asarray(mesh_tm.faces, dtype=np.int32), 5)
    faces_wp = wp.array(faces_np.reshape(-1), dtype=wp.int32, device=mesh_wp.device)

    with pytest.raises(ValueError, match="signed count"):
        od.repair.resolve_duplicated_faces(faces_wp)
    f2_wp, j_wp = od.repair.resolve_duplicated_faces(faces_wp, method="igl")
    f2_igl, j_igl = igl.resolve_duplicated_faces(faces_np.astype(np.int64))

    assert 0 < np.asarray(j_igl).size < mesh_tm.faces.shape[0]
    assert np.array_equal(j_wp.numpy(), j_igl)
    assert np.array_equal(f2_wp.numpy().reshape(-1, 3), f2_igl)


@pytest.mark.parity("resolve_duplicated_faces_open3d", "open3d")
def test_resolve_duplicated_faces_open3d_method_matches_open3d(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A: ``method="open3d"`` is ``remove_duplicated_triangles``, row for row.

    Open3D keys a face by its corners rotated to start at the smallest, so a rotated copy is a
    duplicate and a reversed one is not, and it keeps each key's first face, unrotated, in input
    order. The input has both kinds of copy, so the count sits strictly between the distinct vertex
    sets and the input.
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_np = _faces_with_unorientable_groups_np(np.asarray(mesh_tm.faces, dtype=np.int32), 7)
    faces_wp = wp.array(faces_np.reshape(-1), dtype=wp.int32, device=mesh_wp.device)

    mesh_o3d = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh_tm.vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(faces_np),
    )
    mesh_o3d.remove_duplicated_triangles()
    faces_o3d = np.asarray(mesh_o3d.triangles)
    f2_wp, j_wp = od.repair.resolve_duplicated_faces(faces_wp, method="open3d")

    assert mesh_tm.faces.shape[0] < faces_o3d.shape[0] < faces_np.shape[0]
    assert np.array_equal(f2_wp.numpy().reshape(-1, 3), faces_o3d)
    assert np.array_equal(faces_np[j_wp.numpy()], faces_o3d)


@pytest.mark.parity("resolve_duplicated_faces_meshlab", "pymeshlab")
def test_resolve_duplicated_faces_meshlab_method_matches_pymeshlab(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class B (each face's winding dropped): ``method="meshlab"`` keeps MeshLab's vertex sets.

    ``meshing_remove_duplicate_faces`` groups faces by vertex set and keeps one per group, so its
    output and ordito's hold the same vertex sets once each, both in input order of their survivor.
    Which member survives is the one MeshLab's unstable ``std::sort`` leaves last, not a rule (on a
    pair of opposite windings it varies from group to group), so the comparison is of the sorted
    rows; ordito keeps the first occurrence.
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_np = _faces_with_unorientable_groups_np(np.asarray(mesh_tm.faces, dtype=np.int32), 9)
    faces_wp = wp.array(faces_np.reshape(-1), dtype=wp.int32, device=mesh_wp.device)

    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(ml.Mesh(np.asarray(mesh_tm.vertices, dtype=np.float64), faces_np))
    meshset_pml.meshing_remove_duplicate_faces()
    faces_pml = meshset_pml.current_mesh().face_matrix()
    f2_wp, _ = od.repair.resolve_duplicated_faces(faces_wp, method="meshlab")
    sorted_wp = np.sort(f2_wp.numpy().reshape(-1, 3), axis=1)

    assert faces_pml.shape[0] == mesh_tm.faces.shape[0] < faces_np.shape[0]
    assert np.unique(sorted_wp, axis=0).shape[0] == sorted_wp.shape[0]
    assert np.array_equal(
        np.unique(sorted_wp, axis=0), np.unique(np.sort(faces_pml, axis=1), axis=0)
    )


_DedupMethod = Literal["cancel", "igl", "open3d", "meshlab"]


@pytest.mark.parametrize("method", ["cancel", "igl", "open3d", "meshlab"])
@pytest.mark.parametrize("hub", [False, True], ids=["rings", "hub"])
def test_resolve_duplicated_faces_rings_match_the_sort(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], method: _DedupMethod, hub: bool
) -> None:
    """
    Ordito against ordito: CUDA's ring grouping returns what the CPU's sort does, bit for bit.

    The references above fix each rule; this pins the two groupings to each other, on mixed
    duplicates (reversed and rotated copies, a surplus of either winding, cancelled pairs, and
    for ``"igl"`` dropped non-orientable groups) in scrambled order, and with a hub whose ring
    passes ``VALUE_RING_LONG``, where CUDA falls back to the sort.
    """
    mesh_tm, mesh_wp = sphere_irregular
    rows_np = np.asarray(mesh_tm.faces, dtype=np.int32)
    rng = np.random.default_rng(23)
    picked = rows_np[rng.choice(rows_np.shape[0], 120, replace=False)]
    # Cancelled pairs; a rotated copy and a reversed one (net +1); two reversed copies (net -1).
    parts = [rows_np, picked[:60, ::-1], np.roll(picked[60:90], 1, axis=1)]
    parts += [picked[60:90, ::-1], picked[90:, ::-1], picked[90:, ::-1]]
    if method != "cancel":
        parts += [picked[:5], picked[:5]]  # net +2: non-orientable, dropped under "igl"
    if hub:
        n = 100
        rim = rows_np.max() + 1 + np.arange(n)
        fan = np.stack([np.zeros(n, dtype=np.int32), rim, np.roll(rim, -1)], axis=1)
        parts += [fan, fan[:10, ::-1]]
    faces_np = np.concatenate(parts).astype(np.int32)
    faces_np = faces_np[rng.permutation(faces_np.shape[0])]
    n_vertices = int(faces_np.max()) + 1
    results = [
        od.repair.resolve_duplicated_faces(
            wp.array(faces_np.reshape(-1), dtype=wp.int32, device=device),
            n_vertices=n_vertices,
            method=method,
        )
        for device in (mesh_wp.device, "cpu")
    ]
    (faces_wp, kept_wp), (faces_cpu, kept_cpu) = results
    assert 0 < kept_cpu.size < faces_np.shape[0]  # something resolved, something kept
    assert np.array_equal(faces_wp.numpy(), faces_cpu.numpy())
    assert np.array_equal(kept_wp.numpy(), kept_cpu.numpy())


@pytest.mark.parametrize("hub", [False, True], ids=["rings", "hub"])
def test_resolve_duplicated_faces_cancel_keeps_input_order(device: str, hub: bool) -> None:
    """
    Not a library comparison: the default's output order is ordito's own contract.

    ``"cancel"`` returns the kept faces in input order, ``kept_indices`` strictly ascending and each
    row the input face it names, both on rings (CUDA) and on a hub whose ring passes
    ``VALUE_RING_LONG``, where CUDA falls back to the sort; ``"igl"`` on the same input returns the
    same set in libigl's lexicographic order, which differs here (the input is shuffled).
    """
    rng = np.random.default_rng(31)
    pool = np.stack(np.meshgrid(np.arange(10), np.arange(10, 20), np.arange(20, 30)), -1)
    base_np = rng.permutation(pool.reshape(-1, 3), axis=0)[:200].astype(np.int32)
    parts = [base_np, base_np[:40, ::-1], base_np[40:60, ::-1], base_np[40:60, ::-1]]
    if hub:
        n = 100
        rim = 30 + np.arange(n, dtype=np.int32)
        fan = np.stack([np.full(n, 0, dtype=np.int32), rim, np.roll(rim, -1)], axis=1)
        parts += [fan, fan[:10, ::-1]]
    faces_np = np.concatenate(parts).astype(np.int32)
    faces_np = np.ascontiguousarray(faces_np[rng.permutation(faces_np.shape[0])])
    faces_wp = wp.array(faces_np.reshape(-1), dtype=wp.int32, device=device)

    f2_wp, j_wp = od.repair.resolve_duplicated_faces(faces_wp)
    f2_igl_order_wp, j_igl_order_wp = od.repair.resolve_duplicated_faces(faces_wp, method="igl")

    assert 0 < j_wp.size < faces_np.shape[0]
    assert np.all(np.diff(j_wp.numpy()) > 0)
    assert np.array_equal(f2_wp.numpy().reshape(-1, 3), faces_np[j_wp.numpy()])
    assert not np.array_equal(j_igl_order_wp.numpy(), j_wp.numpy())
    assert np.array_equal(np.sort(j_igl_order_wp.numpy()), j_wp.numpy())
    assert od.equality.faces_equal(f2_wp, f2_igl_order_wp)


def _faces_2d(faces_wp: wp.array[wp.int32]) -> np.ndarray:
    return faces_wp.numpy().reshape(-1, 3)


@pytest.mark.parametrize("epsilon", [0.0, 1e-6])
@pytest.mark.parity("remove_duplicated_vertices", "open3d", "pymeshlab", "pyvista", "meshlib")
def test_remove_duplicated_vertices_welds_a_soup_like_the_references(
    device: str, epsilon: float, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Welding an unwelded soup, the one repair group whose ``epsilon`` sweep maps across all three.

    ``benchmarks/test_repair.py`` singles this out: MeshLab has a filter per path
    (``meshing_remove_duplicate_vertices`` for exact, ``meshing_merge_close_vertices`` for a
    tolerance) that line up with ordito's two code paths one-for-one, and Open3D's
    ``remove_duplicated_vertices`` is the exact path. So unlike its siblings in this module this is
    a straight comparison rather than a semantics negotiation. VTK's ``clean`` is a fourth
    implementation of the exact path and lands on the same 162 (measured 172 -> 162 on a mesh with
    ten duplicated vertices, matching ordito exactly).

    **``validate_mesh`` is not the oracle here** and that was measured rather than assumed: its
    ``coincident_points`` field reads *empty* on ten exactly duplicated vertices, so a comparison
    against it would report no duplicates to remove. ``clean`` is the dedup reference.

    Class A on the survivors, against every reference: all five number them by first occurrence,
    so the welded vertex buffers are equal row for row, and **exactly** (both epsilon values): the
    fixture's coordinates are ``float32`` values, so no survivor is moved and no rounding is
    needed. Open3D's welded faces are compared too, which pins the remap. Counting alone would be
    too weak -- a welder that merged the wrong pairs can still land on 500 -- which is why the
    positions are asserted and the count is only the headline. Measured: 2 988 soup positions
    collapse to exactly 500 on every side at both epsilon values, matching ``sphere_irregular``'s
    true vertex count.

    MeshLib's ``uniteCloseVertices`` welds in place and reports a *count*. The result is not
    returned -- the mesh is mutated and the return is the number of vertices merged (2 488 here,
    from 2 988 soup positions down to the mesh's 500) -- so it is read back through
    [`meshlib_to_trimesh`][tests.conversions.meshlib_to_trimesh], which packs first; without the
    pack the buffer still holds the 2 988 slots. ``uniteOnlyBd=False`` is the
    setting that matches ordito and is passed explicitly: MeshLib's default is ``True``, which
    welds only vertices on a boundary and would leave an interior soup untouched. On this input
    every position is a boundary vertex of its own triangle, so the default happens to agree --
    which is exactly why it is pinned rather than relied on. ``findCloseVertices`` is *not* the
    pairing: it flags **both** members of a close pair (2 bits for 1 duplicate, measured), where
    ordito's answer is the survivors.
    """
    mesh_tm, _mesh_tm_wp = sphere_irregular
    soup_np = np.ascontiguousarray(mesh_tm.vertices[mesh_tm.faces].reshape(-1, 3))
    faces_np = np.arange(soup_np.shape[0], dtype=np.int32).reshape(-1, 3)

    vertices_wp = points_to_warp(soup_np, device)
    faces_wp = wp.array(faces_np.reshape(-1), dtype=wp.int32, device=device)
    unique_wp, indices_wp, _inverse_wp, welded_faces_wp = od.repair.remove_duplicated_vertices(
        vertices_wp, faces_wp, epsilon
    )

    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(ml.Mesh(soup_np, faces_np))
    if epsilon > 0.0:
        meshset_pml.meshing_merge_close_vertices(threshold=ml.PureValue(epsilon))
    else:
        meshset_pml.meshing_remove_duplicate_vertices()
    vertices_pml = meshset_pml.current_mesh().vertex_matrix()

    soup_tm = tm.Trimesh(soup_np, faces_np, process=False)
    welded_o3d = trimesh_to_open3d(soup_tm).remove_duplicated_vertices()
    vertices_o3d = np.asarray(welded_o3d.vertices)
    cleaned_pv = trimesh_to_pyvista(soup_tm).clean(
        point_merging=True, tolerance=epsilon, absolute=True
    )
    vertices_pv = np.asarray(cleaned_pv.points)

    mesh_ml = numpy_to_meshlib(soup_np, faces_np)
    n_merged_ml = mm.uniteCloseVertices(mesh_ml, epsilon, False)
    vertices_ml = meshlib_to_trimesh(mesh_ml).vertices

    assert n_merged_ml == soup_np.shape[0] - mesh_tm.vertices.shape[0]  # 2 488 of 2 988
    assert unique_wp.size == len(mesh_tm.vertices)
    assert vertices_pml.shape[0] == len(mesh_tm.vertices)
    assert vertices_o3d.shape[0] == len(mesh_tm.vertices)
    assert vertices_pv.shape[0] == len(mesh_tm.vertices)
    assert vertices_ml.shape[0] == len(mesh_tm.vertices)

    survivors_wp = unique_wp.numpy().astype(np.float64)
    for vertices_ref in (vertices_pml, vertices_o3d, vertices_pv, vertices_ml):
        assert np.array_equal(survivors_wp, np.asarray(vertices_ref, dtype=np.float64))
    assert np.array_equal(welded_faces_wp.numpy().reshape(-1, 3), np.asarray(welded_o3d.triangles))
    assert np.all(np.diff(indices_wp.numpy()) > 0)

    # The trap this row is written against: validate_mesh does not see exact duplicates.
    coincident_pv = trimesh_to_pyvista(soup_tm).validate_mesh().coincident_points
    assert coincident_pv is not None
    assert len(coincident_pv) == 0


def _soup_of(mesh_tm: tm.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    """Unweld ``mesh_tm`` so every face owns its three vertices: corner ``i`` is vertex ``i``."""
    soup_np = np.ascontiguousarray(mesh_tm.vertices[mesh_tm.faces].reshape(-1, 3))
    return soup_np, np.arange(soup_np.shape[0], dtype=np.int32).reshape(-1, 3)


@pytest.mark.parametrize("epsilon", [0.0, 1e-6])
@pytest.mark.parity("remove_duplicated_vertices", "manifold3d")
def test_remove_duplicated_vertices_welds_a_soup_like_manifold3d(
    device: str, epsilon: float, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class A: the weld's partition of the soup, and the welded mesh up to numbering.

    ``Mesh.merge`` does not rewrite the mesh: it returns a copy whose ``merge_from_vert`` /
    ``merge_to_vert`` map each merged vertex to the one it joins, and welds only vertices on open
    edges -- which on a soup is every vertex. Following that map to its fixpoint gives each soup
    position a class, compared with ordito's inverse map as a partition
    (``od.equality.partitions_equal``), and the faces relabelled by it give the welded mesh,
    compared with ordito's through
    ``od.equality.meshes_allclose`` (Manifold names a class by a member it picks, ordito by its
    first occurrence). ``merge`` takes the same ``epsilon``, raised to its own floor of
    ``float32`` epsilon times the bounding box's scale, which joins no further pair of this soup.
    Measured: 2 988 soup positions, 2 488 merged, 500 classes, at both values.
    """
    mesh_tm, _mesh_wp = sphere_irregular
    soup_np, faces_np = _soup_of(mesh_tm)
    vertices_wp, faces_wp = numpy_to_warp(soup_np, faces_np, device)
    unique_wp, _indices_wp, inverse_wp, welded_faces_wp = od.repair.remove_duplicated_vertices(
        vertices_wp, faces_wp, epsilon
    )

    mesh_m3 = m3.Mesh(
        vert_properties=soup_np.astype(np.float32), tri_verts=faces_np.astype(np.uint32)
    ).merge(epsilon)
    assert len(mesh_m3.merge_from_vert) > 0  # non-vacuity: Manifold found merges to make
    class_m3 = np.arange(soup_np.shape[0])
    class_m3[np.asarray(mesh_m3.merge_from_vert)] = np.asarray(mesh_m3.merge_to_vert)
    while not np.array_equal(class_m3, class_m3[class_m3]):
        class_m3 = class_m3[class_m3]
    survivors_m3, welded_m3 = np.unique(class_m3, return_inverse=True)

    assert survivors_m3.size == mesh_tm.vertices.shape[0]
    assert unique_wp.size == survivors_m3.size
    class_m3_wp = wp.array(class_m3.astype(np.int32), dtype=wp.int32, device=device)
    assert od.equality.partitions_equal(inverse_wp, class_m3_wp)
    vertices_m3_wp, faces_m3_wp = numpy_to_warp(
        soup_np[survivors_m3], welded_m3[faces_np].astype(np.int32), device
    )
    assert od.equality.meshes_allclose(unique_wp, welded_faces_wp, vertices_m3_wp, faces_m3_wp)


@pytest.mark.parametrize(("epsilon", "digits"), [(0.0, None), (1e-6, 6)])
@pytest.mark.parity("remove_duplicated_vertices", "trimesh")
def test_remove_duplicated_vertices_welds_a_soup_like_trimesh(
    device: str, epsilon: float, digits: int | None, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class A: ``Trimesh.merge_vertices`` welds the soup to the same mesh, up to numbering.

    trimesh snaps each coordinate to ``round(v * 10**digits)``; ordito snaps to ``epsilon`` cells
    measured from the data's minimum corner, so the two grids are offset and a pair a hair apart
    can fall on one side of a cell wall in one and not the other. The soup's duplicates are exact,
    which no grid separates, so ``digits_vertex=6`` is ``epsilon=1e-6`` here and trimesh's default
    (``tol.merge``, eight digits) stands for the exact path. ``merge_vertices`` also drops
    unreferenced vertices, of which a soup has none. Partition (read off the welded faces, since
    soup corner ``i`` is vertex ``i``) and mesh are compared as against Manifold; 2 988 positions
    become 500 on both sides.
    """
    mesh_tm, _mesh_wp = sphere_irregular
    soup_np, faces_np = _soup_of(mesh_tm)
    vertices_wp, faces_wp = numpy_to_warp(soup_np, faces_np, device)
    unique_wp, _indices_wp, inverse_wp, welded_faces_wp = od.repair.remove_duplicated_vertices(
        vertices_wp, faces_wp, epsilon
    )

    welded_tm = tm.Trimesh(soup_np, faces_np, process=False)
    welded_tm.merge_vertices(digits_vertex=digits)
    class_tm = np.asarray(welded_tm.faces).reshape(-1)

    assert welded_tm.vertices.shape[0] == mesh_tm.vertices.shape[0]  # the reference welded
    assert unique_wp.size == welded_tm.vertices.shape[0]
    class_tm_wp = wp.array(class_tm.astype(np.int32), dtype=wp.int32, device=device)
    assert od.equality.partitions_equal(inverse_wp, class_tm_wp)
    vertices_tm_wp, faces_tm_wp = numpy_to_warp(welded_tm.vertices, welded_tm.faces, device)
    assert od.equality.meshes_allclose(unique_wp, welded_faces_wp, vertices_tm_wp, faces_tm_wp)


def test_reverse_winding_leaves_its_input_alone(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a parity assert: the free function allocates rather than rewriting the caller's buffer.

    Worth pinning because the kernel it launches is safe in place (``creation`` uses it that way),
    so an in-place shortcut here would pass every value test while corrupting a shared buffer.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    before = mesh_wp.indices.numpy().copy()
    reversed_faces = od.repair.reverse_winding(mesh_wp.indices)
    assert reversed_faces.ptr != mesh_wp.indices.ptr
    assert np.array_equal(mesh_wp.indices.numpy(), before)


@pytest.mark.parity("reverse_winding", "pymeshlab")
def test_reverse_winding_matches_pymeshlab(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A (``od.equality.faces_equal``): ``meshing_invert_face_orientation`` reverses every face.

    MeshLab swaps two corners where ordito writes ``(c, b, a)``, so its rows are rotations of
    ordito's (``(b, a, c)`` against ``(c, b, a)``); a rotation keeps the winding, so the faces
    compare equal up to it and a face left unreversed would not. Non-vacuous: the input is
    asserted unequal to its own reversal.
    """
    mesh_tm, mesh_wp = sphere_irregular
    reversed_wp = od.repair.reverse_winding(mesh_wp.indices)

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.meshing_invert_face_orientation(forceflip=True)
    faces_pml = meshset_pml.current_mesh().face_matrix()
    _, faces_pml_wp = numpy_to_warp(mesh_tm.vertices, faces_pml, mesh_wp.device)

    assert not od.equality.faces_equal(mesh_wp.indices, faces_pml_wp)
    assert od.equality.faces_equal(reversed_wp, faces_pml_wp)


@pytest.mark.parity("make_winding_consistent", "pymeshlab")
def test_make_winding_consistent_matches_pymeshlab(
    device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Orientation repair against MeshLab's, which reaches the identical winding on every face.

    The two algorithms are not the same -- ``benchmarks/test_repair.py`` notes MeshLab does a
    serial face-to-face visit where ordito solves the Z2 bits with a parity-carrying union-find --
    but on a connected orientable surface the answer is unique up to one global flip, so
    agreement is not
    only possible, it is required.

    Class A (``od.equality.faces_equal``): the same faces up to face order and the corner each
    starts at; a rotation preserves orientation, so a flipped face still compares unequal.
    Measured on ``sphere_irregular`` with every third face reversed, they agree face for face
    **without** needing the global-flip escape -- both anchor on the first face of the component
    -- so the test asserts the strict form and would catch a flip if one appeared.
    """
    mesh_tm, _mesh_tm_wp = sphere_irregular
    flipped_np = mesh_tm.faces.copy()
    flipped_np[::3] = flipped_np[::3][:, ::-1]

    faces_wp = wp.array(
        np.ascontiguousarray(flipped_np.reshape(-1), dtype=np.int32), dtype=wp.int32, device=device
    )
    repaired_wp = od.repair.make_winding_consistent(faces_wp)

    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(
        ml.Mesh(
            np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64),
            np.ascontiguousarray(flipped_np, dtype=np.int32),
        )
    )
    meshset_pml.meshing_re_orient_faces_coherently()
    faces_pml = meshset_pml.current_mesh().face_matrix()

    faces_pml_wp = wp.array(faces_pml.ravel().astype(np.int32), dtype=wp.int32, device=device)
    assert od.equality.faces_equal(repaired_wp, faces_pml_wp)
    assert od.validation.is_winding_consistent(repaired_wp)


@pytest.mark.parametrize("flip_seed_face", [False, True])
@pytest.mark.parity("make_winding_consistent", "meshlib")
def test_make_winding_consistent_matches_meshlib(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], device: str, flip_seed_face: bool
) -> None:
    """
    Class B: the same flip set up to a global flip, which is the gauge the two libraries fix apart.

    ``findDisorientedFaces`` returns the faces MeshLib would reverse, so the comparison is between
    two *sets of faces to flip* -- ordito's is recovered by differencing its output buffer against
    its input. They agree exactly, but only up to complementation, and the parametrization is what
    makes that visible rather than lucky: ordito's flood fill keeps the **seed face** (face 0) as
    it found it, while MeshLib decides globally by ray casting and picks the *outward* orientation.
    So with face 0 left alone the two sets are identical (40 of 320 faces, measured), and with face
    0 among the flipped ones they are exact complements (3 flagged by MeshLib against 317 by
    ordito). Either way both windings are consistent, which is the property the function promises.

    The bitset is padded to the face count through
    [`meshlib_bitset_to_numpy`][tests.conversions.meshlib_bitset_to_numpy]: it comes back at the
    length of its highest set bit, so an unpadded read fails by shape on exactly the meshes where
    few faces are wrong.
    """
    mesh_tm, _mesh_wp = sphere_irregular
    rng = np.random.default_rng(3)
    n_faces = mesh_tm.faces.shape[0]
    flipped = rng.choice(np.arange(1, n_faces), size=39, replace=False)
    flipped = np.concatenate([[0], flipped]) if flip_seed_face else flipped

    faces_np = mesh_tm.faces.copy()
    faces_np[flipped] = faces_np[flipped][:, ::-1]

    _vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, faces_np, device)
    fixed_np = od.repair.make_winding_consistent(faces_wp).numpy().reshape(-1, 3)
    flip_set_wp = ~(fixed_np == faces_np).all(axis=1)

    mesh_ml = numpy_to_meshlib(mesh_tm.vertices, faces_np)
    flip_set_ml = meshlib_bitset_to_numpy(mm.findDisorientedFaces(mesh_ml), n_faces)

    assert flip_set_ml.sum() == len(flipped)  # non-vacuity: it found every seeded flip
    if flip_seed_face:
        assert np.array_equal(flip_set_wp, ~flip_set_ml)
    else:
        assert np.array_equal(flip_set_wp, flip_set_ml)

    # Both repairs land on a consistent winding; they differ only in which global sign they pick.
    faces_ml_np = faces_np.copy()
    faces_ml_np[flip_set_ml] = faces_ml_np[flip_set_ml][:, ::-1]
    _vertices_wp, faces_ml_wp = numpy_to_warp(mesh_tm.vertices, faces_ml_np, device)
    assert od.validation.is_winding_consistent(faces_ml_wp) is True
    assert od.validation.is_winding_consistent(
        wp.array(fixed_np.reshape(-1), dtype=wp.int32, device=device)
    )


@pytest.mark.parity("make_winding_consistent", "igl", "trimesh")
def test_make_winding_consistent_matches_igl_and_trimesh(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A against igl, and Class B against trimesh, up to the global flip.

    The input has every second face reversed, asserted inconsistent first so the repair cannot pass
    by doing nothing, and must come back consistent as a pure per-face winding operation: every
    row either kept or reversed whole (``np.fliplr``), the same vertex set per face.

    igl: the repaired face table equals ``igl.bfs_orient``'s ``FF`` element for element. No global
    sign fix is needed and that is the interesting part: both libraries anchor each component on
    its lowest-numbered face, so on a connected mesh the answer is unique rather than determined up
    to a per-component flip; and both write a flipped face as the full reversal ``(c, b, a)``, so
    not even a rotation of each row separates them. ``bfs_orient``'s second
    return is the per-face **component id**, not a flip mask -- the trap recorded in
    ``tests/test_validation.py::test_face_flip_mask_matches_igl``. Here it is asserted to be
    single-valued, which is what makes "no global sign fix" a claim about the anchoring rather than
    a coincidence of this fixture.

    trimesh: ``trimesh.repair.fix_winding`` reaches a consistent state too, and on one connected
    component the two windings agree face normal for face normal up to that global flip. The
    impossible case is [`test_make_winding_consistent_on_a_non_orientable_mesh`].
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_flipped = mesh_tm.faces.copy()
    faces_flipped[::2] = faces_flipped[::2][:, ::-1]
    _, faces_wp = numpy_to_warp(mesh_tm.vertices, faces_flipped, mesh_wp.device)

    oriented_igl, components_igl = igl.bfs_orient(
        np.ascontiguousarray(faces_flipped, dtype=np.int64)
    )
    assert np.unique(components_igl).size == 1

    assert od.validation.is_winding_consistent(faces_wp) is False
    repaired_wp = od.repair.make_winding_consistent(faces_wp)
    assert od.validation.is_winding_consistent(repaired_wp) is True

    after = _faces_2d(repaired_wp)
    assert np.array_equal(after, np.asarray(oriented_igl))
    kept = np.all(after == faces_flipped, axis=1)
    assert np.all(kept | np.all(after == faces_flipped[:, ::-1], axis=1))
    assert 0 < np.count_nonzero(~kept) < after.shape[0]

    reference_tm = tm.Trimesh(vertices=mesh_tm.vertices, faces=faces_flipped, process=False)
    tm_repair.fix_winding(reference_tm)
    assert bool(reference_tm.is_winding_consistent) is True
    ours_tm = tm.Trimesh(vertices=mesh_tm.vertices, faces=after, process=False)
    assert bool(ours_tm.is_winding_consistent) is True
    same = np.allclose(ours_tm.face_normals, reference_tm.face_normals, atol=1e-5)
    opposite = np.allclose(ours_tm.face_normals, -reference_tm.face_normals, atol=1e-5)
    assert same or opposite


@pytest.mark.parametrize("flip_seed_face", [False, True])
@pytest.mark.parity("make_winding_consistent", "open3d", "pyvista")
def test_make_winding_consistent_matches_open3d_and_pyvista(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], device: str, flip_seed_face: bool
) -> None:
    """
    Class A against VTK, Class B against Open3D up to the global flip.

    ``compute_normals(consistent_normals=True, auto_orient_normals=False)`` is VTK's coherent-only
    pass: it keeps the first face's winding, as ordito keeps each component's lowest face, and
    writes a flipped face as the full reversal, so its face table equals ordito's row for row
    with face 0 flipped or not (40 and 956 of 996 faces rewritten, measured).

    ``TriangleMesh.orient_triangles`` reaches the same coherent winding but picks the global
    sign apart from the seed face and starts a flipped row at another corner: with face 0 left
    alone the two face sets are equal up to rotation (``od.equality.faces_equal``), with face 0
    among the flipped ones each equals the other's reversal. The named transform is that one
    global flip. The input is asserted inconsistent first.
    """
    mesh_tm, _mesh_wp = sphere_irregular
    rng = np.random.default_rng(3)
    n_faces = mesh_tm.faces.shape[0]
    flipped = rng.choice(np.arange(1, n_faces), size=39, replace=False)
    flipped = np.concatenate([[0], flipped]) if flip_seed_face else flipped
    faces_np = np.asarray(mesh_tm.faces, dtype=np.int32).copy()
    faces_np[flipped] = faces_np[flipped][:, ::-1]

    _vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, faces_np, device)
    assert not od.validation.is_winding_consistent(faces_wp)
    fixed_wp = od.repair.make_winding_consistent(faces_wp)
    fixed_np = _faces_2d(fixed_wp)

    input_tm = tm.Trimesh(mesh_tm.vertices, faces_np, process=False)
    oriented_pv = trimesh_to_pyvista(input_tm).compute_normals(
        consistent_normals=True, auto_orient_normals=False, split_vertices=False
    )
    assert oriented_pv.n_points == mesh_tm.vertices.shape[0]  # no seam split moved the numbering
    assert np.array_equal(fixed_np, np.asarray(oriented_pv.regular_faces))

    mesh_o3d = trimesh_to_open3d(input_tm)
    assert mesh_o3d.orient_triangles()  # it found the surface orientable
    faces_o3d = np.asarray(mesh_o3d.triangles)
    _, faces_o3d_wp = numpy_to_warp(mesh_tm.vertices, faces_o3d, device)
    _, reversed_wp = numpy_to_warp(mesh_tm.vertices, fixed_np[:, ::-1], device)
    assert od.validation.is_winding_consistent(faces_o3d_wp)
    if flip_seed_face:
        assert od.equality.faces_equal(reversed_wp, faces_o3d_wp)
    else:
        assert od.equality.faces_equal(fixed_wp, faces_o3d_wp)


def test_make_winding_consistent_on_a_non_orientable_mesh(
    mobius: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: a Moebius band admits no consistent winding, so the pass cannot win.

    What it does instead is worth pinning, because the docstring's post-condition does not hold
    here and a caller has to know what it gets: the flood-fill orients everything it reaches and the
    contradiction is confined to a seam — measured 41 of 4 524 edges, under 1%, against 39 before
    the pass, so this is *not* a repair that partially helps. It stays a pure per-face winding
    operation either way.
    """
    mesh_tm, mesh_wp = mobius
    assert od.validation.is_orientable(mesh_wp.indices) is False

    repaired_wp = od.repair.make_winding_consistent(mesh_wp.indices)
    assert od.validation.is_winding_consistent(repaired_wp) is False

    inconsistent_np = ~od.validation.edge_winding_consistent_mask(repaired_wp).numpy()
    assert 0 < inconsistent_np.sum() < 0.02 * inconsistent_np.size

    before, after = mesh_wp.indices.numpy().reshape(-1, 3), _faces_2d(repaired_wp)
    assert np.array_equal(after[:, 0], before[:, 0])
    assert np.array_equal(np.sort(after, axis=1), np.sort(before, axis=1))
    assert len(mesh_tm.faces) == after.shape[0]


@pytest.mark.parity(
    "make_winding_consistent",
    "pymeshfix",
    benchmarked=False,
    reason="rewinding happens inside load_array, so as with remove_unreferenced_vertices there is "
    "no separable call to time and a row would price the load. Measured on bunny that load is "
    "439.6 ms; the operation inside it cannot be isolated at all.",
)
@pytest.mark.parametrize("n_flipped", [1, 40])
def test_make_winding_consistent_matches_pymeshfix(device: str, n_flipped: int) -> None:
    """
    Class B: the same triangles with the same winding, face for face, **up to the global sign**.

    ``return_arrays`` reorders the faces and starts each row at a different corner even when
    nothing was repaired, but it keeps the vertex buffer as handed in (asserted bitwise), so the
    face order and rotation are not part of the answer (``od.equality.faces_equal``; a rotation
    preserves orientation, so a face one side left reversed still compares unequal). The named
    transform is the one global flip.

    The **sign** is the one free choice, and the two do disagree on it. Neither algorithm prefers
    outward -- pymeshfix leaves an *all*-backwards icosphere at volume -3.6587 rather than fixing it
    -- and each propagates from its own seed face, so which of the two orientation classes wins
    depends on the input. Measured across 1 / 10 / 40 / 160 / 300 of 320 faces flipped: the face
    sets are identical at 1, 10, 160 and 300, and exact reversals of each other at 40. Turning the
    surface inside out is [`make_normals_outward`][ordito.repair.make_normals_outward]'s job, not
    this one's, and asserting a sign here would pin an arbitrary tie-break.

    Parametrized over 1 and 40 flipped faces, which spans both the agreeing and the diverging
    cases.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=2)
    vertices_np, faces_np = np.asarray(mesh_tm.vertices), np.asarray(mesh_tm.faces).copy()
    flipped_np = np.random.default_rng(7).choice(faces_np.shape[0], n_flipped, replace=False)
    faces_np[flipped_np] = faces_np[flipped_np][:, ::-1]

    _vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    assert not od.validation.is_winding_consistent(faces_wp)  # non-vacuity: input really is broken
    fixed_wp = od.repair.make_winding_consistent(faces_wp)

    tin_pmf = numpy_to_pymeshfix(vertices_np, faces_np)
    assert tin_pmf.n_faces == faces_np.shape[0]  # the loader rewound rather than cutting
    assert tin_pmf.n_points == vertices_np.shape[0]
    vertices_pmf, faces_pmf = pymeshfix_to_numpy(tin_pmf)

    assert od.validation.is_winding_consistent(fixed_wp)
    assert np.array_equal(vertices_pmf, vertices_np)
    _, faces_pmf_wp = numpy_to_warp(vertices_pmf, faces_pmf, device)
    _, reversed_wp = numpy_to_warp(vertices_np, _faces_2d(fixed_wp)[:, ::-1], device)
    same = od.equality.faces_equal(fixed_wp, faces_pmf_wp)
    flipped = od.equality.faces_equal(reversed_wp, faces_pmf_wp)
    assert same or flipped


def test_make_winding_consistent_keeps_each_components_lowest_face(device: str) -> None:
    """
    Not a library comparison: no reference documents which face of a component keeps its winding.

    The seed is each connected component's lowest-indexed face, which pins the output to the input
    rather than to thread order. Three spheres with 30 % of their faces reversed: the result is
    consistently wound, each component's first face is untouched, and three runs agree exactly.
    A seed taken anywhere else in a component flips that component wholesale, which the first-face
    assert catches whichever face it was.
    """
    sphere = tm.creation.icosphere(subdivisions=2)
    n_per_sphere = sphere.faces.shape[0]
    n_sphere_vertices = sphere.vertices.shape[0]
    vertices_np = np.concatenate(
        [sphere.vertices + np.array([3.0 * index, 0.0, 0.0]) for index in range(3)]
    )
    faces_np = np.concatenate(
        [sphere.faces + index * n_sphere_vertices for index in range(3)]
    ).astype(np.int32)
    flipped = np.random.default_rng(5).random(faces_np.shape[0]) < 0.3
    faces_np[flipped] = faces_np[flipped][:, ::-1]
    _, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    first_faces = np.arange(3) * n_per_sphere
    # Both seed states are exercised: some first faces arrive flipped, some do not.
    assert flipped[first_faces].any()
    assert not flipped[first_faces].all()

    runs = [_faces_2d(od.repair.make_winding_consistent(faces_wp)) for _ in range(3)]
    assert all(np.array_equal(runs[0], run) for run in runs[1:])
    assert np.array_equal(runs[0][first_faces], faces_np[first_faces])
    repaired_wp = wp.array(runs[0].reshape(-1), dtype=wp.int32, device=device)
    assert od.validation.is_winding_consistent(repaired_wp) is True


@pytest.mark.parity("make_volume", "trimesh", "pyvista")
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "sphere_irregular_hollow"])
def test_make_volume_repairs_inversion(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A on the enclosed volume, and a pinned three-way split over what "orient" means.

    Reversing *every* face leaves the winding consistent, so this is the state
    ``make_winding_consistent`` cannot fix and ``make_volume`` exists for. Asserted false before and
    true after -- and then against the two libraries that make the same decision:
    ``trimesh.repair.fix_inversion`` (compared face normal for face normal) and pyvista's
    ``compute_normals(consistent_normals=True, auto_orient_normals=True)``.

    **Two other libraries have an obviously-named filter that does something else, and this fixture
    is the one that tells them apart.** Measured on ``sphere_irregular``, signed volume, target
    +21.572407:

    | input | pyvista | open3d ``orient_triangles`` | pymeshlab ``re_orient_faces_coherently`` |
    |---|---|---|---|
    | 62 of 996 faces reversed (inconsistent) | +21.572407 | +21.572407 | +21.572407 |
    | every face reversed (consistent, inward) | **+21.572407** | **-21.572407** | -21.572407 |

    On a *locally inconsistent* mesh, making the winding coherent recovers the majority orientation
    and therefore looks like this operation -- which is why a probe on that input alone reads all
    three as agreeing. On a consistently **inward** mesh, open3d leaves it inward and pymeshlab
    always does, so both are ``make_winding_consistent``'s counterparts. This test runs on the
    inward fixture and asserts their answers stay negative, so the distinction is pinned rather than
    described.

    **And pyvista parts company on a multi-shell mesh, which is why its equality runs on
    ``sphere_irregular`` only.** ``sphere_irregular_hollow`` is a shell around an inner void, so its
    enclosed solid is ``outer - cavity``; ordito returns **21.0318** and pyvista **22.1130**, i.e.
    pyvista orients each shell outward *from itself* -- including the cavity's, which then adds
    instead of subtracting -- where ordito orients for a positive total. Both are defensible
    readings of "outward" and only one is this function's contract, so the divergence is asserted
    exactly: the two sum to twice the outer shell's volume (21.5724) and differ by twice the
    cavity's (0.5406).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces_inward = mesh_tm.faces[:, ::-1].copy()  # reverse every face -> inward normals
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, faces_inward, mesh_wp.device)

    assert od.validation.is_volume(vertices_wp, faces_wp) is False
    repaired_wp = od.repair.make_volume(vertices_wp, faces_wp)
    assert od.validation.is_volume(vertices_wp, repaired_wp) is True

    # Reference: trimesh.repair.fix_inversion also produces an outward-oriented volume.
    inward_tm = tm.Trimesh(vertices=mesh_tm.vertices, faces=faces_inward, process=False)
    reference_tm = tm.Trimesh(vertices=mesh_tm.vertices, faces=faces_inward, process=False)
    tm_repair.fix_inversion(reference_tm)
    ours_tm = tm.Trimesh(vertices=mesh_tm.vertices, faces=_faces_2d(repaired_wp), process=False)
    assert inward_tm.volume < 0.0  # non-vacuity: the input really is inside out
    assert ours_tm.volume > 0.0
    assert np.allclose(ours_tm.face_normals, reference_tm.face_normals, atol=1e-5)

    mesh_o3d = trimesh_to_open3d(inward_tm)
    mesh_o3d.orient_triangles()
    volume_o3d = float(
        tm.Trimesh(
            np.asarray(mesh_o3d.vertices), np.asarray(mesh_o3d.triangles), process=False
        ).volume
    )
    oriented_pv = trimesh_to_pyvista(inward_tm).compute_normals(
        consistent_normals=True, auto_orient_normals=True
    )
    volume_pv = float(
        tm.Trimesh(
            np.asarray(oriented_pv.points), np.asarray(oriented_pv.regular_faces), process=False
        ).volume
    )
    if mesh_tm.body_count > 1:
        # Two shells: pyvista turns the cavity outward too, so its volume gains what ours loses.
        assert volume_pv > ours_tm.volume
        shells = sorted(abs(shell.volume) for shell in mesh_tm.split(only_watertight=False))
        assert np.isclose(volume_pv + ours_tm.volume, 2.0 * shells[-1], rtol=1e-6, atol=0.0)
        assert np.isclose(volume_pv - ours_tm.volume, 2.0 * shells[0], rtol=1e-6, atol=0.0)
    else:
        assert np.isclose(volume_pv, ours_tm.volume, rtol=1e-5, atol=1e-5)

    # The two coherent-but-not-outward filters, pinned on the input that separates them.
    meshset_pml = trimesh_to_pymeshlab(inward_tm)
    meshset_pml.meshing_re_orient_faces_coherently()
    volume_pml = float(
        tm.Trimesh(
            meshset_pml.current_mesh().vertex_matrix(),
            meshset_pml.current_mesh().face_matrix(),
            process=False,
        ).volume
    )
    assert np.isclose(volume_o3d, -ours_tm.volume, rtol=1e-5, atol=1e-5)
    assert np.isclose(volume_pml, -ours_tm.volume, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "sphere_irregular_cap"])
@pytest.mark.parametrize("inward", [False, True])
def test_make_volume_is_the_same_with_the_mates(
    request: pytest.FixtureRequest, mesh_name: str, inward: bool
) -> None:
    """
    Ordito against ordito: ``make_volume`` and ``make_normals_outward`` with and without the mates.

    Only a closed mesh of negative volume is reversed: an open one comes back as it is either way.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    if inward:
        faces_wp = od.repair.reverse_winding(faces_wp)
    closed = od.validation.is_edge_manifold(faces_wp, allow_boundary_edges=False)
    assert closed == (mesh_name == "sphere_irregular")
    if not inward or not closed:
        expected_np = faces_wp.numpy()
    else:
        expected_np = od.repair.reverse_winding(faces_wp).numpy()
    mates_wp = od.halfedge.halfedge_mates(faces_wp)
    for oriented_wp in (
        od.repair.make_volume(vertices_wp, faces_wp, mates=mates_wp),
        od.repair.make_volume(vertices_wp, faces_wp),
        od.repair.make_normals_outward(vertices_wp, faces_wp),
    ):
        assert np.array_equal(oriented_wp.numpy(), expected_np)
        assert oriented_wp.ptr != faces_wp.ptr


@pytest.mark.parity("make_normals_outward", "trimesh")
def test_make_normals_outward(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A: both defects at once -- inconsistent winding *and* global inversion.

    The repaired face table equals ``trimesh.repair.fix_normals``' element for element: on a
    closed mesh the outward orientation is unique, and both write a reversed face as ``np.fliplr``
    of its row.

    The composition is the claim: fixing consistency alone can leave the mesh inverted, and
    fixing orientation alone cannot run on inconsistent input, so only the pair together
    produces a volume.
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_bad = mesh_tm.faces.copy()
    faces_bad[::2] = faces_bad[::2][:, ::-1]  # inconsistent winding
    faces_bad = faces_bad[:, ::-1]  # then invert everything
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, faces_bad, mesh_wp.device)

    assert od.validation.is_volume(vertices_wp, faces_wp) is False
    repaired_wp = od.repair.make_normals_outward(vertices_wp, faces_wp)
    assert od.validation.is_winding_consistent(repaired_wp) is True
    assert od.validation.is_volume(vertices_wp, repaired_wp) is True

    reference_tm = tm.Trimesh(vertices=mesh_tm.vertices, faces=faces_bad, process=False)
    tm_repair.fix_normals(reference_tm)
    assert np.array_equal(_faces_2d(repaired_wp), reference_tm.faces)


def _inverted_and_mixed_faces_np(faces_np: np.ndarray, case: str) -> np.ndarray:
    """Wind every face backwards (``inverted``), or every second face and then all (``mixed``)."""
    faces_np = np.asarray(faces_np, dtype=np.int32).copy()
    if case == "mixed":
        faces_np[::2] = faces_np[::2][:, ::-1]
    return np.ascontiguousarray(faces_np[:, ::-1])


@pytest.mark.parity("make_normals_outward", "pymeshlab")
@pytest.mark.parametrize("case", ["inverted", "mixed"])
def test_make_normals_outward_matches_pymeshlab(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], case: str
) -> None:
    """
    Class A (``od.equality.faces_equal``): ``meshing_re_orient_faces_by_geometry`` on a closed mesh.

    MeshLab makes the winding coherent and then decides each piece's side by casting rays from it,
    where ordito takes the sign of the enclosed volume; on a closed surface the outward winding is
    unique, so both reach it. MeshLab writes a flipped face as a rotation of ordito's row, which
    ``faces_equal`` allows and a reversed face would not pass. Two inputs: wound wholly backwards,
    and inconsistent (every second face flipped) as well as backwards. Ray casting could make the
    reference vary between runs; three runs are asserted identical.
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_bad = _inverted_and_mixed_faces_np(mesh_tm.faces, case)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, faces_bad, mesh_wp.device)
    assert od.validation.is_volume(vertices_wp, faces_wp) is False
    repaired_wp = od.repair.make_normals_outward(vertices_wp, faces_wp)

    runs_pml = []
    for _ in range(3):
        meshset_pml = ml.MeshSet()
        meshset_pml.add_mesh(ml.Mesh(np.asarray(mesh_tm.vertices, dtype=np.float64), faces_bad))
        meshset_pml.meshing_re_orient_faces_by_geometry()
        runs_pml.append(meshset_pml.current_mesh().face_matrix())
    assert all(np.array_equal(runs_pml[0], run_pml) for run_pml in runs_pml[1:])
    _, faces_pml_wp = numpy_to_warp(mesh_tm.vertices, runs_pml[0], mesh_wp.device)

    assert not od.equality.faces_equal(faces_wp, faces_pml_wp)  # the reference rewrote faces
    assert od.equality.faces_equal(repaired_wp, faces_pml_wp)


@pytest.mark.parity(
    "make_normals_outward",
    "igl",
    benchmarked=False,
    reason="igl.orient_outward points each orientable patch away from the patch's centroid, where "
    "ordito takes the sign of the enclosed volume, and it rewinds nothing within a patch, so a row "
    "times bfs_orient plus a centroid test against make_winding_consistent plus make_volume. The "
    "two rules agree on the closed star-shaped fixture compared here and part on a mesh with a "
    "cavity or on the open scan meshes the make_normals_outward group times.",
)
@pytest.mark.parametrize("case", ["inverted", "mixed"])
def test_make_normals_outward_matches_igl(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], case: str
) -> None:
    """
    Class A: the face table equals ``igl.orient_outward``'s, after ``igl.bfs_orient`` when mixed.

    ``orient_outward`` flips whole patches only (``C`` from ``igl.orientable_patches``, one patch
    here), so it fixes a wholly backwards mesh alone and an inconsistent one after ``bfs_orient``
    has made the winding coherent: the same composition as ordito's. Both write a flipped face as
    the full reversal, so the tables compare element for element. Its rule is the patch centroid,
    not the volume: the two agree on this closed star-shaped surface.
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_bad = _inverted_and_mixed_faces_np(mesh_tm.faces, case)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, faces_bad, mesh_wp.device)
    repaired_wp = od.repair.make_normals_outward(vertices_wp, faces_wp)

    faces_igl = np.ascontiguousarray(faces_bad, dtype=np.int64)
    if case == "mixed":
        faces_igl, _components_igl = igl.bfs_orient(faces_igl)
    # The single-return overload; the binding stub types the call as either.
    patches_igl = cast("np.ndarray", igl.orientable_patches(faces_igl))
    assert np.unique(patches_igl).size == 1
    oriented_igl, flipped_igl = igl.orient_outward(
        np.asarray(mesh_tm.vertices, dtype=np.float64), faces_igl, patches_igl.reshape(-1, 1)
    )

    # bfs_orient keeps face 0, wound outward in the mixed input: only the inverted patch turns.
    assert np.asarray(flipped_igl).tolist() == [int(case == "inverted")]
    assert not np.array_equal(np.asarray(oriented_igl), faces_bad)  # the reference rewrote faces
    assert np.array_equal(_faces_2d(repaired_wp), np.asarray(oriented_igl))


def test_make_volume_multibody(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    mesh_tm, mesh_wp = sphere_irregular
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.asarray(mesh_tm.faces, dtype=np.int64)
    n_vertices = vertices_np.shape[0]
    n_faces = faces_np.shape[0]

    # Body A: as-is (outward). Body B: translated and inverted (inward normals).
    vertices_two = np.vstack([vertices_np, vertices_np + np.array([10.0, 0.0, 0.0])])
    faces_two = np.vstack([faces_np, faces_np[:, ::-1] + n_vertices])
    vertices_wp, faces_wp = numpy_to_warp(vertices_two, faces_two, mesh_wp.device)

    body_a = slice(0, 3 * n_faces)
    body_b = slice(3 * n_faces, 6 * n_faces)

    def _body_is_volume(flat_faces_wp: wp.array[wp.int32], body: slice) -> bool:
        sub = wp.array(flat_faces_wp.numpy()[body], dtype=wp.int32, device=mesh_wp.device)
        return od.validation.is_volume(vertices_wp, sub)

    # Initially only body B has inward-facing normals.
    assert _body_is_volume(faces_wp, body_a) is True
    assert _body_is_volume(faces_wp, body_b) is False

    # multibody corrects each connected component independently -> both outward.
    repaired_multi = od.repair.make_volume(vertices_wp, faces_wp, multibody=True)
    assert _body_is_volume(repaired_multi, body_a) is True
    assert _body_is_volume(repaired_multi, body_b) is True

    # The single-body path flips all-or-nothing and cannot orient two opposing bodies outward.
    repaired_single = od.repair.make_volume(vertices_wp, faces_wp, multibody=False)
    ok_a = _body_is_volume(repaired_single, body_a)
    ok_b = _body_is_volume(repaired_single, body_b)
    assert not (ok_a and ok_b)


@pytest.mark.parametrize("multibody", [False, True])
def test_make_volume_mates_change_no_answer(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], multibody: bool
) -> None:
    """
    Ordito against ordito: ``mates=`` only spares the pairing behind the labels and the volume.

    An inside-out sphere is turned outward either way, and the faces must match bit for bit.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    inverted_wp = od.repair.reverse_winding(mesh_wp.indices)
    mates_wp = od.halfedge.halfedge_mates(inverted_wp, mesh_wp.points.size)

    plain_np = od.repair.make_volume(mesh_wp.points, inverted_wp, multibody=multibody).numpy()
    given_np = od.repair.make_volume(
        mesh_wp.points, inverted_wp, multibody=multibody, mates=mates_wp
    ).numpy()
    assert not np.array_equal(plain_np, inverted_wp.numpy())
    assert np.array_equal(given_np, plain_np)


def test_multibody_orientation_is_reproducible_when_deterministic(
    bohemian_dome: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a parity assert: under the deterministic setting repeated calls flip the same components.

    ``multibody=True`` flips a component by the sign of its summed signed volume. The Bohemian
    dome's is near zero (it passes through itself), so the arrival-order ``float32`` atomics of
    the off mode gave either sign from one CUDA call to the next (two distinct face buffers in 30
    calls); the exact fixed-point sum decides it the same way every time.
    """
    mesh_tm, mesh_wp = bohemian_dome
    assert abs(mesh_tm.volume) < 1e-6 * mesh_tm.area  # non-vacuity: the sign is a near tie
    for repair in (od.repair.make_volume, od.repair.make_normals_outward):
        first_np = repair(mesh_wp.points, mesh_wp.indices, multibody=True).numpy()
        for _ in range(20):
            again_np = repair(mesh_wp.points, mesh_wp.indices, multibody=True).numpy()
            assert np.array_equal(again_np, first_np)


# --- degenerate / small triangle removal ----------------------------------------------------


_MERGE_TOL = (
    1e-8  # matches ordito.constants.TOLERANCE_MERGE used by triangles.face_nondegenerate_mask
)


def _nondegenerate_ref(vertices_np: np.ndarray, faces_np: np.ndarray) -> np.ndarray:
    """CPU mirror of ``triangles.face_nondegenerate_mask`` (per-edge altitude vs the tolerance)."""
    if faces_np.shape[0] == 0:
        return np.empty(0, dtype=bool)
    v0 = vertices_np[faces_np[:, 0]]
    v1 = vertices_np[faces_np[:, 1]]
    v2 = vertices_np[faces_np[:, 2]]
    e0 = v1 - v0
    e1 = v2 - v0
    area = 0.5 * np.linalg.norm(np.cross(e0, e1), axis=1)
    length_e0 = np.linalg.norm(e0, axis=1)
    length_e1 = np.linalg.norm(e1, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        height_e0 = 2.0 * area / length_e0
        height_e1 = 2.0 * area / length_e1
    return (
        (height_e0 > _MERGE_TOL)
        & (height_e1 > _MERGE_TOL)
        & (length_e0 > _MERGE_TOL)
        & (length_e1 > _MERGE_TOL)
    )


def _uf_find(parent: np.ndarray, x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = int(parent[x])
    return int(x)


def _collapse_small_triangles_ref(
    vertices_np: np.ndarray, faces_np: np.ndarray, epsilon: float
) -> np.ndarray:
    """
    Return surviving faces of the reference collapse as sorted position triples ``(m, 3, 3)``.

    Mirrors ``ordito.repair.collapse_small_triangles``: each iteration flags faces with doubled
    area below ``2 * epsilon * bbd**2``, merges the two endpoints of each flagged triangle's
    shortest edge (union-find, lowest original index as representative), drops faces that become
    degenerate, and repeats to a fixpoint. Comparing surviving triangles as sorted position triples
    is invariant to vertex reindexing and to the representative chosen among near-coincident
    endpoints.
    """
    vertices = np.asarray(vertices_np, dtype=np.float64)
    faces = np.asarray(faces_np, dtype=np.int64).reshape(-1, 3)
    if faces.shape[0] == 0 or vertices.shape[0] == 0:
        return np.empty((0, 3, 3), dtype=np.float64)

    bbd = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    min_dbl_area = 2.0 * epsilon * bbd * bbd

    while faces.shape[0] > 0:
        v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
        dbl_area = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        small = dbl_area < min_dbl_area
        if not small.any():
            break

        n = vertices.shape[0]
        parent = np.arange(n)
        for fi in np.flatnonzero(small):
            tri = faces[fi]
            edge_sq = [
                float(np.sum((vertices[tri[1]] - vertices[tri[0]]) ** 2)),
                float(np.sum((vertices[tri[2]] - vertices[tri[1]]) ** 2)),
                float(np.sum((vertices[tri[0]] - vertices[tri[2]]) ** 2)),
            ]
            e = int(np.argmin(edge_sq))
            ra, rb = _uf_find(parent, int(tri[e])), _uf_find(parent, int(tri[(e + 1) % 3]))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        labels = np.array([_uf_find(parent, i) for i in range(n)], dtype=np.int64)
        _, inverse = np.unique(labels, return_inverse=True)
        first = np.full(int(inverse.max()) + 1, n, dtype=np.int64)
        for i in range(n):
            first[inverse[i]] = min(first[inverse[i]], i)
        vertices = vertices[first]
        faces = inverse[faces]
        faces = faces[_nondegenerate_ref(vertices, faces)]

    tris = vertices[faces]
    return np.sort(tris, axis=1)


def _sorted_triangle_positions(vertices_np: np.ndarray, faces_np: np.ndarray) -> np.ndarray:
    if faces_np.shape[0] == 0:
        return np.empty((0, 3, 3), dtype=np.float64)
    return np.sort(vertices_np[faces_np], axis=1)


def _triangle_set_close(a: np.ndarray, b: np.ndarray, atol: float = 1e-4) -> bool:
    """Order-independent equality of two ``(m, 3, 3)`` sorted-triangle sets."""
    if a.shape != b.shape:
        return False
    if a.shape[0] == 0:
        return True
    a_sorted = lexsort_rows(a.reshape(a.shape[0], -1))
    b_sorted = lexsort_rows(b.reshape(b.shape[0], -1))
    return bool(np.allclose(a_sorted, b_sorted, atol=atol))


# --------------------------------------------------------------------------------------
# non-manifold input builders, shared by remove_non_manifold_faces and split_non_manifold_vertices
# --------------------------------------------------------------------------------------


def _bowtie_np() -> tuple[np.ndarray, np.ndarray]:
    """Two triangles meeting at a single vertex: edge-manifold, vertex-non-manifold."""
    vertices_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [-1.0, -1.0, 0.0]],
        dtype=np.float32,
    )
    return vertices_np, np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int32)


def _three_faces_on_one_edge_np() -> tuple[np.ndarray, np.ndarray]:
    """Build a fan of three faces on edge ``(0, 1)``, all wound the same way round it."""
    vertices_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return vertices_np, np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int32)


# --------------------------------------------------------------------------------------
# remove_non_manifold_faces
# --------------------------------------------------------------------------------------


def _remove_non_manifold_faces_np(
    vertices_np: np.ndarray, faces_np: np.ndarray, max_iter: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Drop faces carrying a >2-incident edge, iterating, then compact the vertices (numpy)."""
    faces_np = faces_np.copy()
    for _ in range(max_iter):
        if faces_np.shape[0] == 0:
            break
        # ``undirected_edges`` already orders each row min-first, face-major, three per face.
        edges_np = undirected_edges(faces_np)
        _unique_np, inverse_np, counts_np = np.unique(
            edges_np, axis=0, return_inverse=True, return_counts=True
        )
        bad_np = counts_np[inverse_np].reshape(-1, 3).max(axis=1) > 2
        if not bad_np.any():
            break
        faces_np = faces_np[~bad_np]
    used_np = np.unique(faces_np) if faces_np.size else np.zeros(0, dtype=np.int64)
    remap_np = np.full(vertices_np.shape[0], -1, dtype=np.int64)
    remap_np[used_np] = np.arange(used_np.size)
    kept_np = remap_np[faces_np] if faces_np.size else faces_np.reshape(0, 3)
    return vertices_np[used_np], kept_np


def _cascading_non_manifold_np() -> tuple[np.ndarray, np.ndarray]:
    """Build a three-face fan plus a face hanging off it, so one removal pass is not enough."""
    vertices_np, faces_np = _three_faces_on_one_edge_np()
    vertices_np = np.vstack((vertices_np, [[2.0, 0.0, 0.0]])).astype(np.float32)
    return vertices_np, np.vstack((faces_np, [[1, 2, 5]])).astype(np.int32)


def _icosahedron_plus_a_face_on_an_existing_edge_np() -> tuple[np.ndarray, np.ndarray]:
    """Glue one extra face to an existing edge of a closed mesh: most of it must survive."""
    mesh_tm = tm.creation.icosahedron()
    vertices_np = np.vstack((mesh_tm.vertices, [[3.0, 3.0, 3.0]])).astype(np.float32)
    edge_np = mesh_tm.faces[0][:2]
    extra_np = [[edge_np[0], edge_np[1], mesh_tm.vertices.shape[0]]]
    return vertices_np, np.vstack((mesh_tm.faces, extra_np)).astype(np.int32)


def _edge_manifold_igl(faces_np: np.ndarray) -> bool:
    """
    ``igl.is_edge_manifold``'s verdict, which is the ``allow_boundary_edges=True`` form.

    It returns a **5-tuple** ``(verdict, BF, E, EMAP, BE)``, so ``bool(igl.is_edge_manifold(F))`` is
    ``bool`` of a non-empty tuple and reads ``True`` for every input ever passed to it. Only ``[0]``
    is the answer.
    """
    return bool(igl.is_edge_manifold(np.ascontiguousarray(faces_np, dtype=np.int64))[0])


def _edge_manifold_o3d(vertices_np: np.ndarray, faces_np: np.ndarray) -> bool:
    """Open3D's verdict, which shares ordito's ``allow_boundary_edges`` switch exactly."""
    mesh_tm = tm.Trimesh(
        np.asarray(vertices_np, dtype=np.float64), np.asarray(faces_np), process=False
    )
    return bool(trimesh_to_open3d(mesh_tm).is_edge_manifold(allow_boundary_edges=True))


@pytest.mark.parity(
    "remove_non_manifold_faces",
    "igl",
    "open3d",
    benchmarked=False,
    reason="both are used here as the post-condition detector rather than as the repair. libigl "
    "binds no non-manifold face remover at all, so there is nothing on its side to time; Open3D's "
    "remove_non_manifold_edges is a smallest-area repair, timed under remove_non_manifold_faces_"
    "meshlab with its measured disagreement. What this claims "
    "is is_edge_manifold(allow_boundary_edges=True), which both answer identically to ordito and "
    "which is timed in the is_edge_manifold group.",
)
@pytest.mark.parametrize(
    ("mesh_kind", "n_surviving"),
    [("three_faces_on_one_edge", 0), ("cascading", 1), ("icosahedron_plus_a_face", 18)],
)
def test_remove_non_manifold_faces_matches_a_numpy_oracle(
    device: str, mesh_kind: str, n_surviving: int
) -> None:
    """
    Class A twice: the numpy oracle pins which faces go, two other libraries pin the result.

    The expected count is pinned per input because the interesting property is *which* faces go: the
    three-face fan loses all three (every one of them carries the 3-incident edge), the cascading
    input needs a second pass to reach the single survivor a one-pass implementation would miss, and
    the icosahedron keeps 18 of its 21 faces -- the substantive case, since two empty answers would
    compare equal.

    The numpy oracle pins *which* faces survive; it says nothing about whether the result is
    actually edge-manifold, because it runs the same rule ordito does. So that half was asserted
    with [`is_edge_manifold`][ordito.validation.is_edge_manifold] -- ordito's repair checked by
    ordito's detector, where a shared bug in the detector passes both sides. igl and open3d both
    answer the identical question and both flip with ordito: measured False -> True on all three
    inputs here, and on an ``icosphere(2)`` carrying one extra face (163 V / 321 F -> 162 / 318).

    **pyvista is deliberately absent.** Its ``is_manifold`` is ``n_open_edges == 0``, i.e. the
    ``allow_boundary_edges=False`` form, and removing the faces on an over-incident edge *opens* the
    surface -- measured False both before and after on that same icosphere, so it cannot see this
    post-condition at all.
    """
    builders = {
        "three_faces_on_one_edge": _three_faces_on_one_edge_np,
        "cascading": _cascading_non_manifold_np,
        "icosahedron_plus_a_face": _icosahedron_plus_a_face_on_an_existing_edge_np,
    }
    vertices_np, faces_np = builders[mesh_kind]()
    faces_wp = wp.array(np.ascontiguousarray(faces_np).ravel(), dtype=wp.int32, device=device)
    manifold_igl = _edge_manifold_igl(faces_np)
    manifold_o3d = _edge_manifold_o3d(vertices_np, faces_np)
    assert not od.validation.is_edge_manifold(faces_wp, allow_boundary_edges=True)
    assert not manifold_igl
    assert not manifold_o3d

    new_vertices_wp, new_faces_wp = od.repair.remove_non_manifold_faces(
        points_to_warp(vertices_np, device), faces_wp
    )
    new_faces_np = new_faces_wp.numpy().reshape(-1, 3)
    expected_vertices_np, expected_faces_np = _remove_non_manifold_faces_np(vertices_np, faces_np)

    assert new_faces_np.shape[0] == n_surviving
    assert np.array_equal(new_faces_np, expected_faces_np)
    assert np.allclose(new_vertices_wp.numpy(), expected_vertices_np, rtol=1e-5, atol=1e-5)
    if n_surviving > 0:
        fixed_igl = _edge_manifold_igl(new_faces_np)
        fixed_o3d = _edge_manifold_o3d(new_vertices_wp.numpy(), new_faces_np)
        assert od.validation.is_edge_manifold(new_faces_wp, allow_boundary_edges=True)
        assert fixed_igl
        assert fixed_o3d


def _sphere_with_fins_and_copies_np(
    mesh_tm: tm.Trimesh, *, reversed_copies: bool
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return ``mesh_tm`` with 20 fins on existing edges and 60 copies of existing faces appended.

    Each fin is a new apex on a random existing edge, so that edge carries three faces of distinct
    areas; each copy repeats a face, so all three of its edges carry three faces and the copy ties
    the original's area. ``reversed_copies`` winds half the copies the other way round.
    """
    rng = np.random.default_rng(1)
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float32)
    faces_np = np.asarray(mesh_tm.faces, dtype=np.int32)
    copied = faces_np[rng.choice(len(faces_np), 60, replace=False)]
    if reversed_copies:
        copied[30:] = copied[30:, ::-1]
    hinges = faces_np[rng.choice(len(faces_np), 20, replace=False), :2]
    scale = float(np.ptp(vertices_np, axis=0).max())
    apexes = vertices_np[hinges[:, 0]] + rng.normal(0.0, 0.05 * scale, (20, 3)).astype(np.float32)
    fins = np.column_stack((hinges, len(vertices_np) + np.arange(20)))
    return (
        np.vstack((vertices_np, apexes)).astype(np.float32),
        np.vstack((faces_np, copied, fins)).astype(np.int32),
    )


@pytest.mark.parity("remove_non_manifold_faces_meshlab", "pymeshlab")
@pytest.mark.parametrize("reversed_copies", [False, True], ids=["same_winding", "reversed"])
def test_remove_non_manifold_faces_meshlab_matches_pymeshlab(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], device: str, reversed_copies: bool
) -> None:
    """
    Class A: ``method="meshlab"`` is MeshLab's smallest-area-first face removal.

    MeshLab visits the faces on a non-manifold edge in ascending area and deletes one while an
    edge of it still has more than two faces. Fins and same-winding copies compare as meshes up
    to numbering, face order and rotation (``meshes_allclose``). A copy wound the other way ties
    its original's area, and which of the two MeshLab keeps is its unstable sort's choice, so with
    reversed copies the comparison is of unordered vertex triples (Class B on that input); ordito
    breaks the tie by face index, the same on both devices.

    Non-vacuous: the input is not edge-manifold, both outputs are, the meshlab method deletes
    faces, and fewer than the default, which drops every face on each crowded edge.
    """
    mesh_tm, _ = sphere_irregular
    vertices_np, faces_np = _sphere_with_fins_and_copies_np(
        mesh_tm, reversed_copies=reversed_copies
    )
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    assert not od.validation.is_edge_manifold(faces_wp)

    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(ml.Mesh(vertices_np.astype(np.float64), faces_np))
    meshset_pml.meshing_repair_non_manifold_edges(method="Remove Faces")
    # MeshLab leaves the deleted fins' apexes behind; ordito compacts them away.
    meshset_pml.meshing_remove_unreferenced_vertices()
    vertices_pml = meshset_pml.current_mesh().vertex_matrix()
    faces_pml = meshset_pml.current_mesh().face_matrix()

    new_vertices_wp, new_faces_wp = od.repair.remove_non_manifold_faces(
        vertices_wp, faces_wp, method="meshlab"
    )
    _, all_faces_wp = od.repair.remove_non_manifold_faces(vertices_wp, faces_wp)
    n_new = new_faces_wp.size // 3
    assert all_faces_wp.size // 3 < n_new < len(faces_np)
    assert n_new == len(faces_pml)
    assert od.validation.is_edge_manifold(new_faces_wp)

    if not reversed_copies:
        pml_vertices_wp, pml_faces_wp = numpy_to_warp(vertices_pml, faces_pml, device)
        assert od.equality.meshes_allclose(
            new_vertices_wp, new_faces_wp, pml_vertices_wp, pml_faces_wp
        )
        return
    # Exact positions, so both outputs map back to the input's vertex numbering by lookup.
    index_of = {tuple(point): i for i, point in enumerate(vertices_np.astype(np.float64))}
    rows_pml = np.array([index_of[tuple(p)] for p in vertices_pml])[faces_pml]
    new_vertices_np = new_vertices_wp.numpy().astype(np.float64)
    rows_wp = np.array([index_of[tuple(p)] for p in new_vertices_np])[
        new_faces_wp.numpy().reshape(-1, 3)
    ]
    assert_unordered_rows_equal(np.sort(rows_wp, axis=1), np.sort(rows_pml, axis=1))


def test_remove_non_manifold_faces_meshlab_keeps_one_copy_and_drops_the_fin(device: str) -> None:
    """
    Not a library comparison: the rule on inputs small enough to state the answer.

    A face given twice keeps one copy (the higher index, since equal areas go in index order),
    and a fin, the smallest face on its edge, goes alone where the default drops all three faces
    on that edge. An edge-manifold mesh comes back as the same buffers.
    """
    mesh_tm = tm.creation.icosahedron()
    vertices_np = np.vstack((mesh_tm.vertices, [[0.0, 0.0, 0.0]])).astype(np.float32)
    a, b = mesh_tm.faces[3][:2]
    for extra, kept_np in (
        (mesh_tm.faces[3], np.vstack((np.delete(mesh_tm.faces, 3, axis=0), mesh_tm.faces[3]))),
        ([a, b, 12], mesh_tm.faces),
    ):
        faces_np = np.vstack((mesh_tm.faces, extra)).astype(np.int32)
        vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
        _, new_faces_wp = od.repair.remove_non_manifold_faces(
            vertices_wp, faces_wp, method="meshlab"
        )
        assert np.array_equal(new_faces_wp.numpy().reshape(-1, 3), kept_np)

    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    same_vertices_wp, same_faces_wp = od.repair.remove_non_manifold_faces(
        vertices_wp, faces_wp, method="meshlab"
    )
    assert same_vertices_wp is vertices_wp
    assert same_faces_wp is faces_wp


# --------------------------------------------------------------------------------------
# remove_degenerate_and_non_manifold_faces
# --------------------------------------------------------------------------------------


def _icosahedron_with_a_degenerate_and_a_non_manifold_face_np() -> tuple[np.ndarray, np.ndarray]:
    """
    Glue a repeated-index face onto one icosahedron edge and a real face onto another.

    The degenerate face ``(a, b, b)`` carries edge ``(a, b)``, so it makes that edge 3-incident
    unless it is dropped *before* the manifold test -- the ordering the combined function must
    keep. The real extra face makes a second edge genuinely non-manifold. A trailing unreferenced
    vertex rides along so the compaction has something to drop.
    """
    mesh_tm = tm.creation.icosahedron()
    n = mesh_tm.vertices.shape[0]
    vertices_np = np.vstack((mesh_tm.vertices, [[3.0, 3.0, 3.0], [9.0, 9.0, 9.0]]))
    a, b = mesh_tm.faces[0][:2]
    c, d = mesh_tm.faces[7][1:]
    extra_np = [[a, b, b], [c, d, n]]
    faces_np = np.vstack((mesh_tm.faces[:5], extra_np[:1], mesh_tm.faces[5:], extra_np[1:]))
    return vertices_np.astype(np.float32), faces_np.astype(np.int32)


def test_remove_degenerate_and_non_manifold_faces_matches_trimesh_and_a_numpy_oracle(
    device: str,
) -> None:
    """
    Class A: trimesh picks the degenerate faces, the numpy oracle the non-manifold ones.

    The reference is the two-stage rule written out with no intermediate compaction: trimesh's
    ``nondegenerate_faces`` filters the input, and ``_remove_non_manifold_faces_np`` runs the
    manifold passes on what is left and compacts once. The fixture is chosen so both stages bite
    and so their order matters: 22 faces in, one degenerate (on an edge it would otherwise make
    non-manifold) and one genuinely non-manifold, 18 out -- where dropping the degenerate face
    *after* the manifold test would also delete the two real faces on its edge.
    """
    vertices_np, faces_np = _icosahedron_with_a_degenerate_and_a_non_manifold_face_np()
    mesh_tm = tm.Trimesh(vertices_np.astype(np.float64), faces_np, process=False)
    nondegenerate_tm = mesh_tm.nondegenerate_faces(height=_MERGE_TOL)
    assert int((~nondegenerate_tm).sum()) == 1
    expected_vertices_np, expected_faces_np = _remove_non_manifold_faces_np(
        vertices_np, faces_np[nondegenerate_tm]
    )
    assert expected_faces_np.shape[0] == 18
    assert expected_vertices_np.shape[0] < vertices_np.shape[0]

    new_vertices_wp, new_faces_wp = od.repair.remove_degenerate_and_non_manifold_faces(
        *numpy_to_warp(vertices_np, faces_np, device)
    )

    assert np.array_equal(new_faces_wp.numpy().reshape(-1, 3), expected_faces_np)
    assert np.allclose(new_vertices_wp.numpy(), expected_vertices_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("mesh_kind", "max_iter"),
    [
        # Only the cascading input needs a second pass, so only it can tell 2 from 3.
        *(("cascading", max_iter) for max_iter in (1, 2, 3)),
        ("three_faces_on_one_edge", 3),
        ("degenerate_and_nm", 1),
        ("degenerate_and_nm", 3),
    ],
)
def test_remove_degenerate_and_non_manifold_faces_equals_the_two_calls(
    device: str, mesh_kind: str, max_iter: int
) -> None:
    """
    Ordito against ordito: the one-compaction path is byte-identical to the two public calls.

    The two-call sequence carries the oracle (the numpy and trimesh comparisons above and in the
    ``remove_non_manifold_faces`` / ``remove_degenerate_faces`` tests); this pins the combined
    entry point to it exactly -- vertex bytes and face indices -- on every input shape the
    stopping rule distinguishes: everything removed, a second pass needed, one pass enough, and
    a degenerate face whose removal decides the manifold test.
    """
    builders = {
        "three_faces_on_one_edge": _three_faces_on_one_edge_np,
        "cascading": _cascading_non_manifold_np,
        "degenerate_and_nm": _icosahedron_with_a_degenerate_and_a_non_manifold_face_np,
    }
    vertices_wp, faces_wp = numpy_to_warp(*builders[mesh_kind](), device)

    staged_vertices_wp, staged_faces_wp = od.repair.remove_non_manifold_faces(
        *od.repair.remove_degenerate_faces(vertices_wp, faces_wp), max_iter=max_iter
    )
    new_vertices_wp, new_faces_wp = od.repair.remove_degenerate_and_non_manifold_faces(
        vertices_wp, faces_wp, max_iter=max_iter
    )

    assert new_vertices_wp.numpy().tobytes() == staged_vertices_wp.numpy().tobytes()
    assert np.array_equal(new_faces_wp.numpy(), staged_faces_wp.numpy())


def test_remove_degenerate_and_non_manifold_faces_empty(device: str) -> None:
    """Not a library comparison: a face-less input comes back as copies, vertices kept."""
    vertices_wp = wp.array(np.eye(3, dtype=np.float32), dtype=wp.vec3, device=device)
    faces_wp = warp_empty(0, wp.int32, device)

    new_vertices_wp, new_faces_wp = od.repair.remove_degenerate_and_non_manifold_faces(
        vertices_wp, faces_wp
    )

    assert new_faces_wp.size == 0
    assert np.array_equal(new_vertices_wp.numpy(), np.eye(3, dtype=np.float32))
    assert new_vertices_wp.ptr != vertices_wp.ptr


# --------------------------------------------------------------------------------------
# remove_small_components
# --------------------------------------------------------------------------------------


_ThreeShells = tuple[tm.Trimesh, wp.array[wp.vec3], wp.array[wp.int32]]


@pytest.fixture
def three_shells(device: str) -> _ThreeShells:
    """
    Three disjoint spheres whose face-count, area and diameter rankings all **disagree**.

    80 faces / area 11.666 / diagonal 3.464, then 320 / 12.330 / 3.464, then 80 / 1166.593 / 34.641
    at radius 10. So the component with the most *faces* is neither the largest by area nor the
    largest by diameter, which is what makes each of the four criteria testable against the others
    -- a fixture whose rankings agreed would pass for any of them.
    """
    small_tm = tm.creation.icosphere(subdivisions=1)
    dense_tm = tm.creation.icosphere(subdivisions=2)
    dense_tm.apply_translation([5.0, 0.0, 0.0])
    wide_tm = tm.creation.icosphere(subdivisions=1, radius=10.0)
    wide_tm.apply_translation([0.0, 40.0, 0.0])
    joined_tm = tm.util.concatenate([small_tm, dense_tm, wide_tm])
    assert isinstance(joined_tm, tm.Trimesh)
    return (joined_tm, *numpy_to_warp(joined_tm.vertices, joined_tm.faces, device))


def _assert_same_surviving_mesh(
    kept_wp: wp.array[wp.vec3],
    kept_faces_wp: wp.array[wp.int32],
    vertices_ref: np.ndarray,
    faces_ref: np.ndarray,
    *,
    face_order: bool = True,
) -> None:
    """
    Assert two survivor meshes are the same buffers: the same vertices in the same order.

    Every reference here compacts its vertex buffer after deleting while keeping the survivors in
    input order, as ordito does, so the vertex buffers compare directly (the ``1e-5`` tolerance is
    the ``float32`` floor: 1.87e-06 at the three-shell fixture's 43-unit radius). pymeshlab and
    open3d keep the face order too, so their face buffers compare bitwise; pymeshfix's loader
    reorders the faces and starts rows at another corner, so with ``face_order=False`` the faces
    compare through ``od.equality.faces_equal``, which still sees a reversed face.
    """
    assert np.allclose(kept_wp.numpy().astype(np.float64), vertices_ref, rtol=1e-5, atol=1e-5)
    kept_np = kept_faces_wp.numpy().reshape(-1, 3)
    if face_order:
        assert np.array_equal(kept_np, faces_ref)
    else:
        _, faces_ref_wp = numpy_to_warp(vertices_ref, faces_ref, kept_faces_wp.device)
        assert od.equality.faces_equal(kept_faces_wp, faces_ref_wp)


@pytest.mark.parity(
    "remove_small_components",
    "pymeshfix",
    benchmarked=False,
    reason="remove_smallest_components is 9-12 % of a pymeshfix round -- 6.7 ms against 67.9 ms of "
    "load on bunny_decimated, 60.5 against 439.6 on bunny -- and a PyTMesh accepts exactly one "
    "load_array, so the build cannot leave the timed callable and a row would report the load as a "
    "component filter. pymeshlab and open3d carry the timed rows.",
)
def test_remove_small_components_keep_largest_matches_pymeshfix(three_shells: _ThreeShells) -> None:
    """
    Class A (``od.equality.faces_equal``): ``keep_largest`` is ``remove_smallest_components``.

    The rule is measured, not read off a docstring, and it is the reason ``keep_largest`` ranks by
    face count: handed 80 / 320 / 80 faces where the third shell is by far the largest in area
    (1166.593 against 12.330) and in diameter (34.641 against 3.464), pymeshfix removes **2** and
    keeps the **320-face** one. So "largest" there means most triangles, and a fixture whose three
    rankings agreed could not have told the three apart.

    Both sides reduce to exactly one component, which is asserted as an invariant rather than
    inferred: nothing in the surface comparison would notice two survivors that happened to sum to
    the right area.
    """
    mesh_tm, vertices_wp, faces_wp = three_shells

    kept_wp, kept_faces_wp = od.repair.remove_small_components(
        vertices_wp, faces_wp, keep_largest=True
    )

    tin_pmf = trimesh_to_pymeshfix(mesh_tm)
    assert tin_pmf.n_faces == mesh_tm.faces.shape[0]  # the loader left the mesh alone
    assert tin_pmf.remove_smallest_components() == 2  # non-vacuity: it really removed two
    vertices_pmf, faces_pmf = pymeshfix_to_numpy(tin_pmf)

    assert faces_pmf.shape[0] == 320  # face count, not area or diameter
    _assert_same_surviving_mesh(kept_wp, kept_faces_wp, vertices_pmf, faces_pmf, face_order=False)
    assert len(warp_to_trimesh(kept_wp, kept_faces_wp).split(only_watertight=False)) == 1


@pytest.mark.parity("remove_small_components", "pymeshlab")
@pytest.mark.parametrize(("criterion", "threshold"), [("min_faces", 81), ("min_diameter", 3.4651)])
def test_remove_small_components_matches_pymeshlab(
    three_shells: _ThreeShells, criterion: str, threshold: float
) -> None:
    """
    Class A: the face-count and diameter criteria, thresholds included, buffer for buffer.

    ``min_faces`` is ``meshing_remove_connected_component_by_face_number(mincomponentsize=...)`` and
    ``min_diameter`` is ``meshing_remove_connected_component_by_diameter(mincomponentdiag=...)``,
    both keeping a component whose measure **reaches** the threshold. That inclusivity is measured
    rather than assumed, at both bounds: with the fixture's 80-face shells,
    ``mincomponentsize=80`` keeps all 480 faces and 81 keeps 320; with its 3.4641016-diagonal
    shells, ``mincomponentdiag`` at exactly that value keeps all 480 and a hair above it keeps 80.
    The thresholds parametrized here sit on the far side of each boundary, so the two criteria
    select *different* components -- 320 faces against 80 -- which is what makes the pair
    non-vacuous.

    ``mincomponentdiag`` is passed as a ``PureValue``: its own default is a ``PercentageValue`` of
    the bounding-box diagonal, and the fixture's shells are 3.464 across in a scene 58.3 across, so
    a percentage would silently be measuring something else.

    ``removeunref=True`` matches ordito, which compacts the vertex buffer of any submesh it
    extracts; at ``False`` the reference would keep the deleted components' vertices and the
    buffer comparison would fail on the vertex count alone.
    """
    mesh_tm, vertices_wp, faces_wp = three_shells

    kept_wp, kept_faces_wp = od.repair.remove_small_components(
        vertices_wp, faces_wp, **cast("_ComponentCriteria", {criterion: threshold})
    )

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    if criterion == "min_faces":
        meshset_pml.meshing_remove_connected_component_by_face_number(
            mincomponentsize=int(threshold), removeunref=True
        )
    else:
        meshset_pml.meshing_remove_connected_component_by_diameter(
            mincomponentdiag=ml.PureValue(float(threshold)), removeunref=True
        )
    vertices_pml = meshset_pml.current_mesh().vertex_matrix()
    faces_pml = meshset_pml.current_mesh().face_matrix()

    # Non-vacuity in both directions: something survived, and something was removed.
    assert 0 < faces_pml.shape[0] < mesh_tm.faces.shape[0]
    _assert_same_surviving_mesh(kept_wp, kept_faces_wp, vertices_pml, faces_pml)


@pytest.mark.parity("remove_small_components", "open3d")
def test_remove_small_components_min_area_matches_open3d(three_shells: _ThreeShells) -> None:
    """
    Class A: the area criterion against open3d, buffer for buffer, once its mask is built.

    open3d has no component *filter* -- ``cluster_connected_triangles`` returns the per-triangle
    cluster id together with each cluster's triangle count and its **area**, and the caller builds
    the mask -- so this is the reference for ``min_area`` and the transform is that mask
    construction. Its areas match trimesh's per-shell areas exactly (11.6659 / 12.3298 / 1166.5931),
    which is what makes the comparison a comparison rather than two independent thresholdings.

    The threshold sits between the fixture's two small shells, so the answer is two components of
    three: the shell with the most *faces* survives here alongside the one with the largest area,
    and the one with the fewest of both is dropped. A threshold outside that range would agree with
    ``keep_largest`` or with the identity and test nothing new.
    """
    mesh_tm, vertices_wp, faces_wp = three_shells
    min_area = 12.0

    kept_wp, kept_faces_wp = od.repair.remove_small_components(
        vertices_wp, faces_wp, min_area=min_area
    )

    mesh_o3d = trimesh_to_open3d(mesh_tm)
    clusters_o3d, _counts_o3d, areas_o3d = mesh_o3d.cluster_connected_triangles()
    areas_np = np.asarray(areas_o3d)
    assert areas_np.size == 3  # non-vacuity: the reference found the three shells
    mesh_o3d.remove_triangles_by_mask(
        cast("Sequence[bool]", areas_np[np.asarray(clusters_o3d)] < min_area)
    )
    mesh_o3d.remove_unreferenced_vertices()
    vertices_o3d = np.asarray(mesh_o3d.vertices)
    faces_o3d = np.asarray(mesh_o3d.triangles)

    assert faces_o3d.shape[0] == 400  # the two shells above the threshold, 320 + 80
    _assert_same_surviving_mesh(kept_wp, kept_faces_wp, vertices_o3d, faces_o3d)


@pytest.mark.parity("remove_small_components", "meshlib")
@pytest.mark.parametrize(("min_area", "n_kept"), [(11.0, 480), (12.0, 400), (20.0, 80)])
def test_remove_small_components_min_area_matches_meshlib(
    three_shells: _ThreeShells, min_area: float, n_kept: int
) -> None:
    """
    Class A on the kept-face mask: ``min_area`` is ``getLargeByAreaComponents``.

    MeshLib returns the faces of every component of at least ``minArea`` as a ``FaceBitSet``,
    read at the face count (``meshlib_bitset_to_numpy``); ordito's survivors are the faces its
    provenance traces back. Three thresholds keep all three shells, the two above 12, and the
    radius-10 shell alone. Both keep a component at exactly its own area, but the bound is not
    compared closer than that: an ulp above the 320-face shell's ``float64`` area MeshLib still
    keeps it (its area sums round differently). ``getLargestComponent`` is not ``keep_largest``:
    it ranks by area and keeps the 80-face radius-10 shell, where ordito (and pymeshfix) keep the
    320-face one.
    """
    mesh_tm, vertices_wp, faces_wp = three_shells
    _kept_wp, kept_faces_wp, provenance = od.repair.remove_small_components(
        vertices_wp, faces_wp, min_area=min_area, return_provenance=True
    )
    kept_np = np.zeros(mesh_tm.faces.shape[0], dtype=bool)
    kept_np[provenance.face_index.numpy()] = True

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    kept_ml = meshlib_bitset_to_numpy(
        mm.MeshComponents.getLargeByAreaComponents(
            mm.MeshPart(mesh_ml), min_area, mm.UndirectedEdgeBitSet()
        ),
        mesh_tm.faces.shape[0],
    )

    assert kept_ml.sum() == n_kept
    assert kept_faces_wp.size // 3 == n_kept
    assert np.array_equal(kept_np, kept_ml)


@pytest.mark.parity("remove_small_components", "pyvista")
def test_remove_small_components_keep_largest_matches_pyvista(three_shells: _ThreeShells) -> None:
    """
    Class A (``od.equality.meshes_allclose``): ``keep_largest`` is VTK's ``extract_largest``.

    VTK's largest region is the one with the most cells, ordito's the one with the most faces, so
    both keep the 320-face shell over the radius-10 one of 80 faces and 100 times its area.
    ``extract_largest`` drops the other shells' points but renumbers the survivors, so the mesh is
    compared up to numbering (the shell's closest vertex pair is far apart against ``atol``).
    """
    mesh_tm, vertices_wp, faces_wp = three_shells
    kept_wp, kept_faces_wp = od.repair.remove_small_components(
        vertices_wp, faces_wp, keep_largest=True
    )

    largest_pv = trimesh_to_pyvista(mesh_tm).extract_largest()
    assert largest_pv.n_cells == 320  # face count, not area
    assert largest_pv.n_points == 162
    vertices_pv_wp, faces_pv_wp = numpy_to_warp(
        np.asarray(largest_pv.points), np.asarray(largest_pv.regular_faces), vertices_wp.device
    )
    assert od.equality.meshes_allclose(kept_wp, kept_faces_wp, vertices_pv_wp, faces_pv_wp)


def test_remove_small_components_invariants(three_shells: _ThreeShells) -> None:
    """
    Not a library comparison: the three properties the criteria share, on the same fixture.

    ``min_faces=1`` is the identity (every component has at least one face), the survivors are
    always a subset of the input triangles as unordered vertex-position rows, and a threshold above
    everything empties the mesh rather than raising. None of the three is visible in a reference
    comparison, which asserts only that two implementations agree on one threshold.
    """
    mesh_tm, vertices_wp, faces_wp = three_shells
    n_faces = mesh_tm.faces.shape[0]

    identity_wp, identity_faces_wp = od.repair.remove_small_components(
        vertices_wp, faces_wp, min_faces=1
    )
    assert identity_faces_wp.size // 3 == n_faces
    assert identity_wp.size == mesh_tm.vertices.shape[0]

    kept_wp, kept_faces_wp = od.repair.remove_small_components(
        vertices_wp, faces_wp, keep_largest=True
    )
    kept_rows = np.round(warp_to_trimesh(kept_wp, kept_faces_wp).triangles, 5).reshape(-1, 9)
    input_rows = np.round(mesh_tm.triangles, 5).reshape(-1, 9)
    assert {tuple(row) for row in kept_rows} <= {tuple(row) for row in input_rows}

    _empty_wp, empty_faces_wp = od.repair.remove_small_components(
        vertices_wp, faces_wp, min_faces=n_faces + 1
    )
    assert empty_faces_wp.size == 0


def test_remove_small_components_min_area_is_reproducible_when_deterministic(
    bohemian_dome: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a parity assert: under the deterministic setting a threshold at the area keeps or drops.

    With ``min_area`` within a ``float32`` step of the one component's area, the off mode's
    arrival-order ``float32`` atomics kept the mesh in some CUDA calls and dropped it in others at
    each of the three thresholds below; the exact fixed-point sum decides each the same way every
    time. The decision itself is pinned too: the threshold one step above the area drops the
    component, so the sums are not all far from it.
    """
    mesh_tm, mesh_wp = bohemian_dome
    area = np.float32(mesh_tm.area)
    kept_counts = []
    for min_area in (np.nextafter(area, np.float32(0.0)), area, np.nextafter(area, np.inf)):
        counts = {
            od.repair.remove_small_components(
                mesh_wp.points, mesh_wp.indices, min_area=float(min_area)
            )[1].size
            for _ in range(20)
        }
        assert len(counts) == 1
        kept_counts.append(counts.pop())
    assert kept_counts[-1] == 0
    assert kept_counts[0] == 3 * mesh_tm.faces.shape[0]


@pytest.mark.parametrize("criterion", ["keep_largest", "min_faces", "min_area"])
def test_remove_small_components_labels_change_no_answer(
    three_shells: _ThreeShells, criterion: str
) -> None:
    """
    Ordito against ordito: ``labels=`` only spares the component labelling.

    The faces' own ``face_connected_component_labels`` must keep exactly the plain call's mesh,
    bit for bit, under each criterion's per-component table.
    """
    _mesh_tm, vertices_wp, faces_wp = three_shells
    labels_wp = od.adjacency.face_connected_component_labels(faces_wp, n_vertices=vertices_wp.size)

    def remove(labels: wp.array[wp.int32] | None) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
        if criterion == "keep_largest":
            return od.repair.remove_small_components(
                vertices_wp, faces_wp, keep_largest=True, labels=labels
            )
        if criterion == "min_faces":
            return od.repair.remove_small_components(
                vertices_wp, faces_wp, min_faces=100, labels=labels
            )
        return od.repair.remove_small_components(vertices_wp, faces_wp, min_area=1.0, labels=labels)

    plain = remove(None)
    given = remove(labels_wp)
    assert np.array_equal(given[0].numpy(), plain[0].numpy())
    assert np.array_equal(given[1].numpy(), plain[1].numpy())


# --------------------------------------------------------------------------------------
# split_non_manifold_vertices
# --------------------------------------------------------------------------------------


def _split_nonmanifold_wp(
    vertices_np: np.ndarray, faces_np: np.ndarray, device: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run ``split_non_manifold_vertices`` on NumPy input and bring all three results back."""
    vertices_wp = points_to_warp(vertices_np, device)
    faces_wp = wp.array(np.ascontiguousarray(faces_np).ravel(), dtype=wp.int32, device=device)
    new_vertices_wp, new_faces_wp, source_wp = od.repair.split_non_manifold_vertices(
        vertices_wp, faces_wp
    )
    return new_vertices_wp.numpy(), new_faces_wp.numpy().reshape(-1, 3), source_wp.numpy()


def _assert_split_is_manifold_and_final(
    vertices_np: np.ndarray, faces_np: np.ndarray, device: str
) -> None:
    """Assert the split's post-condition: edge-manifold out, every face kept, a fixpoint."""
    vertices_wp = points_to_warp(vertices_np, device)
    faces_wp = wp.array(np.ascontiguousarray(faces_np).ravel(), dtype=wp.int32, device=device)
    new_vertices_wp, new_faces_wp, _source_wp = od.repair.split_non_manifold_vertices(
        vertices_wp, faces_wp
    )
    assert od.validation.is_edge_manifold(new_faces_wp)
    assert new_faces_wp.size == faces_wp.size
    assert new_vertices_wp.size >= vertices_wp.size
    # Idempotent: a second pass has nothing left to split.
    again_vertices_wp, again_faces_wp, _ = od.repair.split_non_manifold_vertices(
        new_vertices_wp, new_faces_wp
    )
    assert again_vertices_wp.size == new_vertices_wp.size
    assert np.array_equal(again_faces_wp.numpy(), new_faces_wp.numpy())


@pytest.mark.parametrize(
    "mesh_kind", ["manifold", "bowtie", "three_faces_on_one_edge", "flipped_face", "boundary"]
)
@pytest.mark.parity("split_non_manifold_vertices", "igl")
def test_split_nonmanifold_matches_igl(
    mesh_kind: str, device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class B: the same vertex split as ``igl.split_nonmanifold``, up to which copy gets which index.

    Neither library's vertex numbering is meaningful -- both invent copies -- so what is compared is
    the *partition of corners* the two induce, canonicalised by first occurrence with
    [`same_partition`][tests.comparisons.same_partition]. That is exact rather than tolerant, and it
    is the whole answer: given the partition, the face table and the source map follow.

    The two implementations are unrelated. ordito takes connected components of a corner graph in
    one parallel pass; ``igl::split_nonmanifold`` explodes the mesh into ``3 * n_faces`` singleton
    vertices and greedily re-merges pairs, re-testing manifoldness after each candidate. They agree
    on every input class here, including the two that a naive implementation gets wrong: a fan of
    three faces round one edge must split into three (not two-plus-one), and a face wound against
    its neighbours must be cut free rather than silently kept.

    ``manifold`` is the identity case and is *not* vacuous coverage -- it is asserted to return the
    input unchanged, which an implementation that split on every edge would fail.

    Not a parity assert, beside it: the post-condition callers actually depend on, checked
    independently of igl -- edge-manifold out, the same face count, and a second pass with nothing
    left to split -- with each defective input first asserted to violate the precondition it
    targets (a bowtie is edge-manifold with a non-manifold vertex, a flipped face is manifold but
    not orientable). The duplicated-face input, where the two libraries split differently, carries
    the same post-condition in the next test.
    """
    if mesh_kind == "bowtie":
        vertices_np, faces_np = _bowtie_np()
        expected_new = 6
    elif mesh_kind == "three_faces_on_one_edge":
        vertices_np, faces_np = _three_faces_on_one_edge_np()
        expected_new = 9  # every corner its own vertex: no pair of the three is oppositely wound
    elif mesh_kind == "flipped_face":
        mesh_tm, _ = sphere_irregular
        vertices_np = mesh_tm.vertices.astype(np.float32)
        faces_np = mesh_tm.faces.astype(np.int32).copy()
        faces_np[-1] = faces_np[-1][::-1]
        # The flipped face is cut free of all three neighbours: one new copy per corner.
        expected_new = int(vertices_np.shape[0]) + 3
    elif mesh_kind == "boundary":
        sphere_tm, _sphere_wp = sphere_irregular
        hemisphere_tm = sphere_tm.slice_plane(
            plane_origin=sphere_tm.vertices.mean(axis=0),
            plane_normal=np.array([0.0, 0.0, 1.0]),
            cap=False,
        )
        hemisphere_tm.merge_vertices()
        vertices_np = hemisphere_tm.vertices.astype(np.float32)
        faces_np = hemisphere_tm.faces.astype(np.int32)
        expected_new = int(vertices_np.shape[0])  # a boundary is not a reason to split
    else:
        mesh_tm, _ = sphere_irregular
        vertices_np = mesh_tm.vertices.astype(np.float32)
        faces_np = mesh_tm.faces.astype(np.int32)
        expected_new = int(vertices_np.shape[0])

    input_faces_wp = wp.array(np.ascontiguousarray(faces_np).ravel(), dtype=wp.int32, device=device)
    if mesh_kind == "three_faces_on_one_edge":
        assert not od.validation.is_edge_manifold(input_faces_wp)
    elif mesh_kind == "flipped_face":
        assert not od.validation.is_winding_consistent(input_faces_wp)
    elif mesh_kind == "bowtie":
        assert not od.validation.is_vertex_manifold(input_faces_wp)

    new_vertices_np, new_faces_np, source_np = _split_nonmanifold_wp(vertices_np, faces_np, device)

    faces_igl, source_igl = igl.split_nonmanifold(
        np.ascontiguousarray(faces_np, dtype=np.int64).reshape(-1, 3)
    )
    assert np.asarray(source_igl).size == expected_new, "the reference produced the expected split"
    assert new_vertices_np.shape[0] == expected_new
    assert same_partition(new_faces_np.ravel(), np.asarray(faces_igl).ravel())

    # The split moves nothing and drops nothing: every copy sits on the vertex it came from.
    assert new_faces_np.shape == faces_np.reshape(-1, 3).shape
    assert np.allclose(new_vertices_np, vertices_np[source_np], atol=1e-6)
    assert np.array_equal(np.sort(source_igl), np.sort(source_np.astype(np.int64)))
    # The numbering is part of the contract (igl's differs, so it is pinned here): copies ascend by
    # the smallest corner they cover, and each is an exact copy of that corner's vertex.
    flat_np = new_faces_np.ravel()
    first_corner_np = np.full(expected_new, flat_np.size, dtype=np.int64)
    np.minimum.at(first_corner_np, flat_np, np.arange(flat_np.size))
    assert np.all(np.diff(first_corner_np) > 0)
    assert np.array_equal(source_np, faces_np.ravel()[first_corner_np])
    assert np.array_equal(new_vertices_np, vertices_np[source_np])
    _assert_split_is_manifold_and_final(vertices_np, faces_np, device)


@pytest.mark.parametrize("mesh_kind", ["bowtie", "three_faces_on_one_edge"])
@pytest.mark.parity("split_non_manifold_vertices", "meshlib")
def test_split_nonmanifold_matches_meshlib(mesh_kind: str, device: str) -> None:
    """
    Class B on the corner partition: ``duplicateMultiHoleVertices`` mutates and returns a count.

    The named transform is *where the split happens*, and it is not the same place on both sides.
    MeshLib's half-edge builder cannot represent a non-edge-manifold topology at all, so
    ``meshFromFacesVerts`` splits the offending vertices while **constructing** the mesh: the
    three-faces-on-one-edge input arrives with 9 vertices from a 5-vertex array, and
    ``duplicateMultiHoleVertices`` then reports **0**. On the bowtie, where the defect is a vertex
    rather than an edge, the build is faithful and the call reports **1**. So the returned count is
    not the comparable quantity -- the vertex total after both steps is, and it agrees exactly (6
    and 9), as does the face count, which neither side may change. Both keep the face order, so the
    partition of corners the two numberings induce is compared exactly with
    [`same_partition`][tests.comparisons.same_partition], as against igl above: the same corners
    end up sharing a vertex, not merely the same number of vertices. MeshLib's *positions* are not
    compared: on the bowtie the vertex it adds comes back uninitialised (measured
    ``(-1.5e13, 0, -3.6e37)``).

    That makes this the pair that pins ordito's promise to keep every face: MeshLib reaches the
    same manifold vertex set by two different routes and never drops a triangle either.
    """
    builders = {"bowtie": _bowtie_np, "three_faces_on_one_edge": _three_faces_on_one_edge_np}
    vertices_np, faces_np = builders[mesh_kind]()

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    assert not od.validation.is_vertex_manifold(faces_wp)  # non-vacuity: there is a defect to fix
    split_wp, split_faces_wp, _source_wp = od.repair.split_non_manifold_vertices(
        vertices_wp, faces_wp
    )

    mesh_ml = numpy_to_meshlib(vertices_np, faces_np)
    n_duplicated_ml = mm.duplicateMultiHoleVertices(mesh_ml)
    mesh_ml.pack()

    expected_count = {"bowtie": 1, "three_faces_on_one_edge": 0}[mesh_kind]
    assert n_duplicated_ml == expected_count
    assert split_wp.size == mesh_ml.topology.numValidVerts()
    assert split_faces_wp.size // 3 == mesh_ml.topology.numValidFaces()
    assert split_faces_wp.size // 3 == faces_np.shape[0]
    assert same_partition(split_faces_wp.numpy(), meshlib_to_trimesh(mesh_ml).faces.ravel())
    assert od.validation.is_vertex_manifold(split_faces_wp)


def _kissing_spheres_np(mesh_tm: tm.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    """Glue a translated copy of ``mesh_tm`` to it at one vertex: two closed shells, one pinch."""
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.asarray(mesh_tm.faces, dtype=np.int64)
    n_vertices = vertices_np.shape[0]
    shared, moved = int(np.argmax(vertices_np[:, 0])), int(np.argmin(vertices_np[:, 0]))
    copy_np = np.delete(vertices_np - vertices_np[moved] + vertices_np[shared], moved, axis=0)
    index = np.arange(n_vertices)
    renumber = np.where(index < moved, index + n_vertices, index + n_vertices - 1)
    renumber[moved] = shared
    return (
        np.vstack([vertices_np, copy_np]),
        np.vstack([faces_np, renumber[faces_np]]).astype(np.int32),
    )


@pytest.mark.parity("split_non_manifold_vertices", "pymeshlab")
@pytest.mark.parametrize(("mesh_kind", "n_split"), [("bowtie", 6), ("kissing_spheres", 1_000)])
def test_split_nonmanifold_matches_pymeshlab_on_edge_manifold_input(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], device: str, mesh_kind: str, n_split: int
) -> None:
    """
    Class B on the corner partition, on edge-manifold input with non-manifold vertices.

    ``meshing_repair_non_manifold_vertices(vertdispratio=0)`` splits a vertex whose faces form
    more than one fan, leaving the copies where they were, and keeps the face order, so the corners'
    vertex labels compare as partitions (``same_partition``, as against igl) and every corner sits
    at its source's position on both sides. The bowtie's centre and the vertex two closed spheres
    share each become two (5 -> 6, 999 -> 1 000). The transform is the input class: MeshLab leaves
    a non-manifold *edge* alone (three faces on one edge stay at 5 vertices, where ordito cuts 9;
    a face duplicated five times on ``sphere_irregular`` stays at 500 against ordito's 530), so
    edge defects are not compared.
    """
    if mesh_kind == "bowtie":
        vertices_np, faces_np = _bowtie_np()
    else:
        vertices_np, faces_np = _kissing_spheres_np(sphere_irregular[0])
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    assert od.validation.is_edge_manifold(faces_wp)
    assert not od.validation.is_vertex_manifold(faces_wp)
    split_wp, split_faces_wp, _source_wp = od.repair.split_non_manifold_vertices(
        vertices_wp, faces_wp
    )

    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(ml.Mesh(np.asarray(vertices_np, dtype=np.float64), faces_np))
    meshset_pml.meshing_repair_non_manifold_vertices(vertdispratio=0.0)
    vertices_pml = meshset_pml.current_mesh().vertex_matrix()
    faces_pml = meshset_pml.current_mesh().face_matrix()

    assert vertices_pml.shape[0] == n_split  # the reference split exactly the shared vertex
    assert split_wp.size == n_split
    assert faces_pml.shape == (faces_np.shape[0], 3)
    split_faces_np = split_faces_wp.numpy()
    assert same_partition(split_faces_np, faces_pml.ravel())
    assert np.allclose(
        split_wp.numpy()[split_faces_np], vertices_pml[faces_pml.ravel()], rtol=1e-5, atol=1e-5
    )


def test_split_nonmanifold_splits_a_duplicated_face_further_than_igl(
    device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class D exemption, pinned: the one documented divergence from igl, on a duplicated face.

    Where an edge carries one half-edge in one direction and several in the other -- what a
    duplicated face produces -- igl keeps one arbitrarily chosen pair joined while ordito
    splits every copy. Both answers are manifold with the input's face count; ordito's is
    order-independent and makes no arbitrary choice.

    Asserted as exact counts in both directions, so a change to either library's rule fails here
    rather than quietly altering the output of a repair function. The split's post-condition --
    edge-manifold out, every face kept, a fixpoint -- holds here as on every other input.
    """
    mesh_tm, _ = sphere_irregular
    vertices_np = mesh_tm.vertices.astype(np.float32)
    faces_np = np.vstack([mesh_tm.faces.astype(np.int32), mesh_tm.faces.astype(np.int32)[:1]])

    new_vertices_np, _new_faces_np, _source_np = _split_nonmanifold_wp(
        vertices_np, faces_np, device
    )
    _faces_igl, source_igl = igl.split_nonmanifold(
        np.ascontiguousarray(faces_np, dtype=np.int64).reshape(-1, 3)
    )

    n_vertices = vertices_np.shape[0]
    # The duplicated face's three corners each split three ways (+6); igl joins one pair (+3).
    assert new_vertices_np.shape[0] == n_vertices + 6, (
        "all three copies of each shared vertex split"
    )
    assert np.asarray(source_igl).size == n_vertices + 3, "igl keeps one pair of the three joined"
    # Both answers are legal repairs of the same input: manifold, with every face kept.
    assert _new_faces_np.shape[0] == faces_np.shape[0] == np.asarray(_faces_igl).shape[0]
    faces_wp = wp.array(np.ascontiguousarray(faces_np).ravel(), dtype=wp.int32, device=device)
    assert not od.validation.is_edge_manifold(faces_wp)
    _assert_split_is_manifold_and_final(vertices_np, faces_np, device)
    # And `resolve_duplicated_faces` is *not* the escape hatch here: libigl's cancellation rules
    # cover a +1/-1 imbalance, so a face duplicated in the *same* orientation makes it raise.
    with pytest.raises(ValueError, match="non-orientable duplicate face group"):
        od.repair.resolve_duplicated_faces(faces_wp)


@pytest.mark.parity(
    "split_non_manifold_vertices",
    "pymeshfix",
    benchmarked=False,
    reason="the cut happens inside load_array, which also drops unreferenced vertices and rewinds, "
    "so a row would price the whole loader (67.9 ms on bunny_decimated) under this group's name "
    "and would be timing three operations at once. Nor does the standalone fix_connectivity help: "
    "measured at 57.3 % of a round on bunny_decimated and provably a no-op, leaving 8 372 V / "
    "16 220 F / 86 boundaries unchanged because load_array already ran it. The cut itself is what "
    "this test compares.",
)
def test_split_non_manifold_vertices_matches_pymeshfix(device: str) -> None:
    """
    Class B on the one input where the minimal cut is **unique**: the bowtie.

    Two triangles meeting at a single vertex have exactly one way to be pulled apart -- duplicate
    that vertex -- so both sides go from 5 vertices to 6 with all 2 faces kept, and the counts
    compare directly. The transform is that pymeshfix's cut arrives through ``load_array`` rather
    than through a call of its own.

    The three-faces-on-one-edge input is deliberately **not** compared, and the numbers say why:
    pymeshfix cuts 5 vertices to **7** and ordito to **9**, both edge-manifold afterwards. Neither
    is wrong -- an edge with three faces can be separated into three boundary edges (ordito, which
    keeps two corners together only across a manifold consistently-oriented edge) or into a
    manifold pair plus one loose sheet (pymeshfix) -- and there is no canonical answer to compare
    against, so a count assert there would be pinning an arbitrary choice.
    """
    vertices_np, faces_np = _bowtie_np()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    assert not od.validation.is_vertex_manifold(faces_wp)  # non-vacuity: there is a cut to make

    split_wp, split_faces_wp, _source_wp = od.repair.split_non_manifold_vertices(
        vertices_wp, faces_wp
    )
    vertices_pmf, faces_pmf = pymeshfix_to_numpy(numpy_to_pymeshfix(vertices_np, faces_np))

    assert vertices_pmf.shape[0] == vertices_np.shape[0] + 1  # the reference really cut
    assert faces_pmf.shape[0] == faces_np.shape[0]
    assert split_wp.size == vertices_pmf.shape[0]
    assert split_faces_wp.size // 3 == faces_pmf.shape[0]
    assert od.validation.is_vertex_manifold(split_faces_wp)
    assert od.validation.is_vertex_manifold(numpy_to_warp(vertices_pmf, faces_pmf, device)[1])


def test_split_non_manifold_vertices_mates_change_no_answer(device: str) -> None:
    """
    Ordito against ordito: ``mates=`` only spares the pairing the corner graph is built from.

    The bowtie is cut either way, and all three outputs must match bit for bit.
    """
    vertices_np, faces_np = _bowtie_np()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    mates_wp = od.halfedge.halfedge_mates(faces_wp, vertices_wp.size)

    plain = od.repair.split_non_manifold_vertices(vertices_wp, faces_wp)
    given = od.repair.split_non_manifold_vertices(vertices_wp, faces_wp, mates=mates_wp)
    assert plain[0].size == vertices_wp.size + 1
    for given_wp, plain_wp in zip(given, plain, strict=True):
        assert np.array_equal(given_wp.numpy(), plain_wp.numpy())


def test_face_dropping_repairs_report_provenance(device: str) -> None:
    """
    Not a library comparison: the repairs' provenance against the meshes they returned.

    A sphere with an appended degenerate face, a duplicated face (three faces on its edges) and a
    detached shell goes through every repair that drops faces or splits vertices; each provenance
    must describe the mesh its repair returned, and the face it drops is absent from it.
    """
    sphere_v, sphere_f = od.creation.icosphere(subdivisions=2, device=device)
    shell_v, shell_f = od.creation.icosahedron(device=device)
    n_sphere = sphere_v.size
    vertices_np = np.vstack([sphere_v.numpy(), 0.1 * shell_v.numpy() + 3.0])
    faces_np = np.concatenate(
        [sphere_f.numpy(), [0, 0, 1], sphere_f.numpy()[:3], shell_f.numpy() + n_sphere]
    ).astype(np.int32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    n_sphere_faces = sphere_f.size // 3
    for call in (
        lambda v, f: od.repair.remove_degenerate_faces(v, f, return_provenance=True),
        lambda v, f: od.repair.remove_non_manifold_faces(v, f, return_provenance=True),
        lambda v, f: od.repair.remove_non_manifold_faces(
            v, f, method="meshlab", return_provenance=True
        ),
        lambda v, f: od.repair.remove_degenerate_and_non_manifold_faces(
            v, f, return_provenance=True
        ),
        lambda v, f: od.repair.remove_small_components(v, f, min_faces=30, return_provenance=True),
    ):
        new_v, new_f, provenance = call(vertices_wp, faces_wp)
        assert new_f.size < faces_wp.size
        assert_provenance_describes(provenance, vertices_wp, faces_wp, new_v, new_f)
    *_, provenance = od.repair.remove_degenerate_faces(
        vertices_wp, faces_wp, return_provenance=True
    )
    assert n_sphere_faces not in provenance.face_index.numpy()

    split_v, split_f, source, split = od.repair.split_non_manifold_vertices(
        vertices_wp, faces_wp, return_provenance=True
    )
    assert split_v.size > vertices_wp.size
    assert np.array_equal(split.vertex_index.numpy(), source.numpy())
    assert_provenance_describes(split, vertices_wp, faces_wp, split_v, split_f)


@pytest.mark.parity(
    "remove_degenerate_faces",
    "pymeshfix",
    benchmarked=False,
    reason="strong_degeneracy_removal is 7-13 % of a pymeshfix round -- 5.4 ms against 77.4 ms of "
    "load on bunny_decimated, 66.8 against 432.2 on bunny -- and a PyTMesh takes exactly one "
    "load_array, so the build cannot leave the timed callable and the row would be the load. "
    "meshlib carries the timed row for this group.",
)
@pytest.mark.parametrize("n_degenerate", [1, 3])
def test_remove_degenerate_faces_matches_pymeshfix(device: str, n_degenerate: int) -> None:
    """
    Class A (``od.equality.faces_equal``): on exactly degenerate input, the same clean mesh.

    ``strong_degeneracy_removal`` deletes zero-area faces, refills what that opens and iterates, so
    the comparison is on the recovered mesh rather than on which faces went: appending ``k``
    zero-area triangles to an ``icosphere(2)`` (each a duplicated vertex, so the area is exactly
    zero in ``float64`` and in ``float32``), both sides come back at **162 v / 320 f, watertight,
    Euler characteristic 2, volume 4.0470** -- the clean sphere, for ``k`` = 1 and 3, and the same
    buffers: the vertices in the same order (to the ``float32`` floor, 2.6e-08) and the same
    triangles with the same winding, up to the face order and the corner each row starts at, which
    pymeshfix's loader changes and which are not part of the answer.

    The near-degenerate class is where they part, and it is a *precision* difference rather than a
    tolerance one: TMesh's coordinates are ``double``, so a flat 12-column strip offset by ``1e-9``
    is **not** degenerate to it and comes back unchanged at 24 v / 22 f, where ordito's ``float32``
    altitude test removes the whole strip. On the *exactly* collinear version of the same strip both
    reduce it to 0 v / 0 f. So this comparison runs on exact degeneracy on purpose -- a
    near-degenerate fixture would be pinning float32 against float64 and calling it a disagreement.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=2)
    n_vertices = mesh_tm.vertices.shape[0]
    vertices_np = np.vstack([mesh_tm.vertices, mesh_tm.vertices[:n_degenerate]])
    zero_area_np = np.array(
        [[i, (i + 1) % n_vertices, n_vertices + i] for i in range(n_degenerate)]
    )
    faces_np = np.vstack([mesh_tm.faces, zero_area_np])

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    kept_wp, kept_faces_wp = od.repair.remove_degenerate_faces(vertices_wp, faces_wp)
    kept_tm = warp_to_trimesh(kept_wp, kept_faces_wp)

    tin_pmf = numpy_to_pymeshfix(vertices_np, faces_np)
    assert tin_pmf.n_faces == faces_np.shape[0]  # the loader kept the faces, cutting vertices only
    assert tin_pmf.strong_degeneracy_removal(3)
    vertices_pmf, faces_pmf = pymeshfix_to_numpy(tin_pmf)
    kept_pmf = tm.Trimesh(vertices_pmf, faces_pmf, process=False)

    # Non-vacuity: the reference removed the degeneracies rather than passing the mesh through.
    assert faces_pmf.shape[0] == mesh_tm.faces.shape[0] < faces_np.shape[0]
    assert vertices_pmf.shape[0] == n_vertices
    assert kept_faces_wp.size // 3 == faces_pmf.shape[0]
    assert kept_wp.size == vertices_pmf.shape[0]
    assert kept_tm.is_watertight
    assert kept_pmf.is_watertight
    assert kept_tm.euler_number == 2
    assert kept_pmf.euler_number == 2
    assert np.isclose(kept_tm.volume, kept_pmf.volume, rtol=1e-5, atol=1e-5)
    assert np.allclose(kept_wp.numpy().astype(np.float64), vertices_pmf, rtol=1e-5, atol=1e-5)
    _, faces_pmf_wp = numpy_to_warp(vertices_pmf, faces_pmf, device)
    assert od.equality.faces_equal(kept_faces_wp, faces_pmf_wp)


def test_remove_degenerate_faces_near_degenerate_divergence(device: str) -> None:
    """
    Not a parity assert: the precision boundary, pinned so the class-B pair above stays honest.

    A flat strip 12 columns long, offset by ``1e-9`` in ``y``. TMesh stores coordinates in
    ``double``, where ``1e-9`` is emphatically not zero, so ``strong_degeneracy_removal`` returns
    ``True`` having changed **nothing** (24 v / 22 f in and out); ordito's altitude test runs on
    the ``float32`` vertex buffer and removes the entire strip. Set the offset to exactly zero and
    both reduce it to 0 v / 0 f.

    Neither is wrong -- it is the same predicate at two precisions -- and recording it is what stops
    a future author reading the exact-degeneracy comparison as a general one.
    """
    columns = 12
    x_np = np.repeat(np.arange(columns, dtype=np.float64), 2)
    quads_np = np.array(
        [[2 * i, 2 * i + 2, 2 * i + 1] for i in range(columns - 1)]
        + [[2 * i + 1, 2 * i + 2, 2 * i + 3] for i in range(columns - 1)]
    )
    for offset, pmf_faces, ordito_faces in ((1e-9, 22, 0), (0.0, 0, 0)):
        vertices_np = np.stack(
            [x_np, np.tile([0.0, offset], columns), np.zeros(2 * columns)], axis=1
        )
        tin_pmf = numpy_to_pymeshfix(vertices_np, quads_np)
        tin_pmf.strong_degeneracy_removal(3)
        assert tin_pmf.n_faces == pmf_faces, offset

        vertices_wp, faces_wp = numpy_to_warp(vertices_np, quads_np, device)
        _kept_wp, kept_faces_wp = od.repair.remove_degenerate_faces(vertices_wp, faces_wp)
        assert kept_faces_wp.size // 3 == ordito_faces, offset


@pytest.mark.parity("remove_degenerate_faces", "meshlib", "trimesh", "pymeshlab")
def test_remove_degenerate_faces_matches_meshlib(device: str) -> None:
    """
    Class B (compare detection): three references report the faces this function drops.

    MeshLib and trimesh have no remover, so the transform is the same one the pymeshlab fold
    comparison makes -- compare the *mask* rather than the output mesh, then check the removal
    against it. MeshLib's ``criticalAspectRatio`` selects additional near-degenerate slivers above
    the truly degenerate ones; at its ``FLT_MAX`` default only the zero-area faces are reported,
    which is ordito's criterion, so the default is the setting compared here and is asserted to be
    insensitive over three orders of magnitude on this input. trimesh's ``nondegenerate_faces``
    returns the mask directly at a ``height`` of 1e-08, the same order as ordito's own
    ``TOLERANCE_ZERO``; pymeshlab's ``meshing_remove_null_faces`` rebuilds, so its answer is a face
    *count* and the comparison is on that.

    **open3d is deliberately absent, and the divergence is pinned here rather than assumed.**
    ``remove_degenerate_triangles`` removes a triangle that references a vertex **twice**, not one
    of zero area: on this very input it removes **nothing** where the other three all find the
    collinear face. On a repeated-index face it agrees with them, which is asserted too -- so this
    is a narrower predicate rather than a broken one, and a probe built on ``[0, 0, 1]`` would have
    read it as agreement.

    Non-vacuous by construction: one collinear triangle among two good ones, so every side returns a
    mixed answer and neither an empty nor a full mask would pass.
    """
    vertices_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        dtype=np.float64,
    )
    faces_np = np.array([[0, 1, 2], [1, 3, 2], [0, 4, 1]], dtype=np.int32)  # face 2 is collinear

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    keep_wp = od.triangles.face_nondegenerate_mask(vertices_wp, faces_wp)
    kept_vertices_wp, kept_faces_wp = od.repair.remove_degenerate_faces(vertices_wp, faces_wp)

    mesh_ml = numpy_to_meshlib(vertices_np, faces_np)
    degenerate_ml = meshlib_bitset_to_numpy(
        mm.findDegenerateFaces(mm.MeshPart(mesh_ml)), faces_np.shape[0]
    )

    mesh_tm = tm.Trimesh(vertices_np, faces_np, process=False)
    keep_tm = np.asarray(mesh_tm.nondegenerate_faces(height=1e-8))

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.meshing_remove_null_faces()
    n_kept_pml = int(meshset_pml.current_mesh().face_number())

    assert degenerate_ml.sum() == 1  # non-vacuity: the reference found exactly the collinear face
    assert int((~keep_tm).sum()) == 1
    assert n_kept_pml == 2
    assert np.array_equal(~keep_wp.numpy(), degenerate_ml)
    assert np.array_equal(keep_wp.numpy(), keep_tm)
    assert int(keep_wp.numpy().sum()) == n_kept_pml

    # open3d's criterion is repeated *indices*, not zero area -- it sees nothing here...
    mesh_o3d = trimesh_to_open3d(mesh_tm)
    mesh_o3d.remove_degenerate_triangles()
    assert len(mesh_o3d.triangles) == faces_np.shape[0]
    # ...and agrees with the other three on a face that names a vertex twice.
    repeated_np = np.array([[0, 1, 2], [1, 3, 2], [0, 1, 1]], dtype=np.int32)
    repeated_tm = tm.Trimesh(vertices_np, repeated_np, process=False)
    repeated_o3d = trimesh_to_open3d(repeated_tm)
    repeated_o3d.remove_degenerate_triangles()
    assert len(repeated_o3d.triangles) == 2
    assert int((~np.asarray(repeated_tm.nondegenerate_faces(height=1e-8))).sum()) == 1
    assert kept_faces_wp.size // 3 == int((~degenerate_ml).sum())
    assert kept_vertices_wp.size == 4  # the collinear apex is now unreferenced

    # The knob that is *not* in play: at any aspect ratio these three faces classify the same way.
    for critical_aspect_ratio in (20.0, 1e3, 1e5):
        assert np.array_equal(
            meshlib_bitset_to_numpy(
                mm.findDegenerateFaces(
                    mm.MeshPart(mesh_ml), criticalAspectRatio=critical_aspect_ratio
                ),
                faces_np.shape[0],
            ),
            degenerate_ml,
        )


@pytest.mark.parity("remove_degenerate_faces", "trimesh")
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_face_nondegenerate_mask_matches_trimesh_on_planted_slivers(
    request: pytest.FixtureRequest, device: str, mesh_name: str
) -> None:
    """
    Class A: the removal mask against ``nondegenerate_faces(height=1e-8)``, at the boundary.

    Six faces are planted on each fixture, each spanning an edge with a new vertex at its midpoint:
    collinear in ``float64``, but the midpoint is then rounded to ``float32`` -- what ordito
    reads -- and so is every library's input, so both sides judge the same coordinates. The
    rounding pushes some apexes off the edge by a ``float32`` step, and the two height rules agree
    on which of them still count as degenerate: measured 3 of 6 on ``sphere_irregular`` and 4 of
    6 on ``saddle_graded``, among the fixtures' own needles (aspect up to ~4 800), which both keep.
    So the comparison is exact on faces that sit on either side of the tolerance, not only far from
    it.
    MeshLib's ``findDegenerateFaces`` flags all six and five here (it evaluates in ``float``), which
    is why it is compared on exactly degenerate input only, above.
    """
    mesh_tm, _mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.asarray(mesh_tm.faces)
    n_vertices = vertices_np.shape[0]
    rng = np.random.default_rng(0)
    edges_np = faces_np[rng.choice(faces_np.shape[0], 6, replace=False)][:, :2]
    midpoints_np = 0.5 * (vertices_np[edges_np[:, 0]] + vertices_np[edges_np[:, 1]])
    planted_np = np.vstack([vertices_np, midpoints_np]).astype(np.float32).astype(np.float64)
    slivers_np = np.column_stack([edges_np[:, 0], n_vertices + np.arange(6), edges_np[:, 1]])
    planted_faces_np = np.vstack([faces_np, slivers_np])

    vertices_wp, faces_wp = numpy_to_warp(planted_np, planted_faces_np, device)
    keep_wp = od.triangles.face_nondegenerate_mask(vertices_wp, faces_wp).numpy()
    keep_tm = np.asarray(
        tm.Trimesh(planted_np, planted_faces_np, process=False).nondegenerate_faces(height=1e-8)
    )

    # Non-vacuity: some planted faces are degenerate and some are not, and nothing else is.
    assert 0 < int((~keep_tm).sum()) < 6
    assert keep_tm[: faces_np.shape[0]].all()
    assert np.array_equal(keep_wp, keep_tm)
    # The removal drops exactly those faces, in order (the dropped apexes are then compacted away).
    kept_vertices_wp, kept_faces_wp = od.repair.remove_degenerate_faces(vertices_wp, faces_wp)
    kept_corners_np = kept_vertices_wp.numpy()[_faces_2d(kept_faces_wp)].astype(np.float64)
    assert np.array_equal(kept_corners_np, planted_np[planted_faces_np[keep_tm]])


def _sliver_on_sphere_np() -> tuple[np.ndarray, np.ndarray, float]:
    """``sphere_irregular`` plus one sliver whose apex sits almost on the edge it spans."""
    vertices_np, faces_np = sphere_irregular_arrays()
    vertices_np = vertices_np.astype(np.float32)
    a, b = vertices_np[0], vertices_np[1]
    near_edge = a + 0.5 * (b - a) + 1e-6 * (b - a)  # almost on segment a->b
    vertices_np = np.vstack([vertices_np, near_edge]).astype(np.float32)
    faces_np = np.vstack([faces_np, [0, 1, vertices_np.shape[0] - 1]]).astype(np.int32)
    return vertices_np, faces_np, 1e-6


def _sliver_fan_chain_np() -> tuple[np.ndarray, np.ndarray, float]:
    """
    Build a row of stacked slivers sharing a spine, plus one well-shaped triangle far away.

    Several slivers become small only after their neighbours collapse, exercising the fixpoint
    loop; the far triangle keeps the mesh from collapsing entirely.
    """
    xs = np.linspace(0.0, 1.0, 6)
    top = np.stack([xs, np.full_like(xs, 1e-5), np.zeros_like(xs)], axis=1)
    bottom = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)
    vertices_np = np.vstack([top, bottom]).astype(np.float32)
    n = xs.size
    faces = []
    for i in range(n - 1):
        faces.append([i, i + 1, n + i])  # thin triangles
        faces.append([i + 1, n + i + 1, n + i])
    big_triangle = [[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.5, 1.0, 0.0]]
    vertices_np = np.vstack([vertices_np, big_triangle]).astype(np.float32)
    big = vertices_np.shape[0]
    faces.append([big - 3, big - 2, big - 1])
    return vertices_np, np.asarray(faces, dtype=np.int32), 1e-3


@pytest.mark.parametrize(
    ("build", "atol"),
    [
        pytest.param(_sliver_on_sphere_np, 1e-4, id="sliver"),
        pytest.param(_sliver_fan_chain_np, 1e-3, id="fan_chain"),
    ],
)
def test_collapse_small_triangles_matches_a_numpy_transcription(
    device: str, build: Callable[[], tuple[np.ndarray, np.ndarray, float]], atol: float
) -> None:
    """
    Class A against a NumPy transcription of igl's algorithm, as sorted triangle positions.

    ``sliver``: a near-zero-area face planted on ``sphere_irregular`` must go. ``fan_chain``: a row
    of stacked slivers sharing a spine, where several become small only after their neighbours
    collapse, exercising the fixpoint loop. On both, the libigl fixpoint guarantee holds -- no
    surviving triangle is below the threshold -- and the survivors match the transcription.
    """
    vertices_np, faces_np, epsilon = build()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    out_vertices_wp, out_faces_wp = od.repair.collapse_small_triangles(
        vertices_wp, faces_wp, epsilon=epsilon
    )

    assert out_faces_wp.size // 3 < faces_np.shape[0]  # something collapsed
    bbd = od.bounds.enclosing_diagonal(out_vertices_wp)
    _, areas_wp = od.triangles.face_normals_and_areas(out_vertices_wp, out_faces_wp)
    assert (2.0 * areas_wp.numpy()).min() >= epsilon * bbd * bbd * (1.0 - 1e-3)
    ref = _collapse_small_triangles_ref(vertices_np.astype(np.float64), faces_np, epsilon)
    collapsed_np = _sorted_triangle_positions(
        out_vertices_wp.numpy().astype(np.float64), out_faces_wp.numpy().reshape(-1, 3)
    )
    assert _triangle_set_close(collapsed_np, ref, atol=atol)


# ``icosphere_coarse``, not ``sphere_irregular``: the comparison rests on "small triangle" and
# "short edge" picking the same faces, which holds only without needles. ordito collapses by area
# (igl's rule), MeshLib by edge length; on ``sphere_irregular`` with the same 20 planted edges the
# natural needles reach 1.1e-6 of ``2 bbd**2`` while a face on a shrunk edge keeps its full height,
# so the two sets overlap at every ``epsilon`` (at 1e-5 ordito collapses 39 edges where MeshLib,
# below the mesh's shortest natural edge, collapses the 20; at 1e-7 ordito collapses 3). The area
# rule itself is checked on ``sphere_irregular`` against the transcription of igl's algorithm,
# ``test_collapse_small_triangles_matches_a_numpy_transcription``.
@pytest.mark.parity("collapse_small_triangles", "meshlib")
def test_collapse_small_triangles_matches_meshlib(
    icosphere_coarse: tuple[tm.Trimesh, wp.Mesh], device: str
) -> None:
    """
    Class C: MeshLib is the only bound reference for this function, and it collapses differently.

    libigl does not bind ``collapse_small_triangles`` despite the C++ header existing, so
    ``resolveMeshDegenerations`` -- an edge-collapse pass parameterized by ``tinyEdgeLength``
    rather than by a relative area -- is the only implementation to compare against. There is no
    correspondence between the two outputs: neither the vertex numbering nor which endpoint of a
    collapsed edge survives is shared (ordito keeps the component representative, MeshLib solves
    for a position under ``maxDeviation``), so what is asserted is a statistic.

    Three of them, on a 320-face sphere with 20 edges shrunk to a thousandth of their length:

    - both reach exactly **286 faces and 145 vertices** from 320 and 162;
    - neither output contains a single edge shorter than the critical length, where the input has
      **17** -- MeshLib's own ``findShortEdges`` is the judge on both sides;
    - the two surfaces stay within **0.0027** of each other, 7.8 % of the critical length;
    - both collapse into an input vertex (every output vertex sits exactly on one), and the two
      kept sets differ by **one vertex each way**: the chain ``13-45-49`` holds two shrunk edges,
      and MeshLib's serial queue resolves it from the ``49`` end where ordito keeps ``13``. Which
      end survives is queue order, not a convention ordito could adopt; every other one of the 145
      survivors is shared.

    Mutation probe and margin: running ordito's pass an order of magnitude weaker
    (``epsilon=1e-6``) leaves **316** faces and **15** short edges, so every threshold here is at
    least 15 counts clear of the value a mis-scaled implementation produces, and the face-count
    assert is exact rather than a bound. Keeping each class's *largest* index instead of its
    smallest makes the kept sets differ by **15** vertices each way against the one asserted --
    a mutation the surface distance cannot see (0.077 of the critical length, unchanged).
    """
    mesh_tm, _mesh_wp = icosphere_coarse
    rng = np.random.default_rng(0)
    vertices_np = mesh_tm.vertices.copy()
    edges_np = mesh_tm.edges_unique
    for edge in edges_np[rng.choice(edges_np.shape[0], size=20, replace=False)]:
        vertices_np[edge[1]] = vertices_np[edge[0]] + 1e-3 * (
            vertices_np[edge[1]] - vertices_np[edge[0]]
        )
    diagonal = float(np.linalg.norm(vertices_np.max(axis=0) - vertices_np.min(axis=0)))
    critical_length = 1e-2 * diagonal

    def short_edges_ml(mesh: tm.Trimesh) -> int:
        part = mm.MeshPart(trimesh_to_meshlib(mesh))
        return mm.findShortEdges(part, critical_length).count()

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, mesh_tm.faces, device)
    collapsed_tm = warp_to_trimesh(*od.repair.collapse_small_triangles(vertices_wp, faces_wp, 1e-5))

    mesh_ml = numpy_to_meshlib(vertices_np, mesh_tm.faces)
    settings_ml = mm.ResolveMeshDegenSettings()
    settings_ml.tinyEdgeLength = critical_length
    settings_ml.maxDeviation = 0.1 * critical_length
    assert mm.resolveMeshDegenerations(mesh_ml, settings_ml) is True
    resolved_tm = meshlib_to_trimesh(mesh_ml)

    assert short_edges_ml(tm.Trimesh(vertices_np, mesh_tm.faces, process=False)) == 17
    assert collapsed_tm.faces.shape[0] == resolved_tm.faces.shape[0] == 286
    assert collapsed_tm.vertices.shape[0] == resolved_tm.vertices.shape[0] == 145
    assert short_edges_ml(collapsed_tm) == 0
    assert short_edges_ml(resolved_tm) == 0
    assert (
        hausdorff_surface_two_sided(
            collapsed_tm.vertices, collapsed_tm.faces, resolved_tm.vertices, resolved_tm.faces
        )
        < 0.1 * critical_length
    )
    kept_wp = _kept_input_vertices(vertices_np, collapsed_tm)
    kept_ml = _kept_input_vertices(vertices_np, resolved_tm)
    assert len(kept_wp - kept_ml) <= 1
    assert len(kept_ml - kept_wp) <= 1


def test_collapse_small_triangles_bounds_change_no_answer(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: ``bounds=`` only spares the reduction that measures the box.

    The area threshold is scaled off the box diagonal, so the given box must collapse the same
    faces, bit for bit; the saddle's needles fall under ``epsilon=1e-4``, so some do collapse.
    """
    _mesh_tm, mesh_wp = saddle_graded
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices

    plain = od.repair.collapse_small_triangles(vertices_wp, faces_wp, epsilon=1e-4)
    given = od.repair.collapse_small_triangles(
        vertices_wp, faces_wp, epsilon=1e-4, bounds=od.bounds.aabb(vertices_wp)
    )
    assert plain[1].size < faces_wp.size
    assert np.array_equal(given[0].numpy(), plain[0].numpy())
    assert np.array_equal(given[1].numpy(), plain[1].numpy())


def test_collapse_small_triangles_reports_provenance(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: igl's ``collapse_small_triangles`` reports no provenance.

    Every pass's compaction map is chained into one provenance from the input: each output vertex
    copies the representative it is (so the positions carried through it are the output's) and
    each output face names the input face it was before its corners moved. A collapse moves only
    sub-threshold geometry, so a face's corners lie within a tenth of the box diagonal of its
    source's, in corner order; a shuffled face map fails that ninefold. Asking for
    the provenance does not change the answer.
    """
    _mesh_tm, mesh_wp = saddle_graded
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices

    plain = od.repair.collapse_small_triangles(vertices_wp, faces_wp, epsilon=1e-4)
    new_vertices_wp, new_faces_wp, provenance = od.repair.collapse_small_triangles(
        vertices_wp, faces_wp, epsilon=1e-4, return_provenance=True
    )
    assert new_faces_wp.size < faces_wp.size  # non-vacuity: some faces collapse
    assert np.array_equal(new_vertices_wp.numpy(), plain[0].numpy())
    assert np.array_equal(new_faces_wp.numpy(), plain[1].numpy())
    assert_provenance_describes(
        provenance, vertices_wp, faces_wp, new_vertices_wp, new_faces_wp, faces_inside_sources=False
    )
    vertices_np = vertices_wp.numpy()
    sources_np = vertices_np[faces_wp.numpy().reshape(-1, 3)[provenance.face_index.numpy()]]
    corners_np = new_vertices_wp.numpy()[new_faces_wp.numpy().reshape(-1, 3)]
    diagonal = float(np.linalg.norm(np.ptp(vertices_np, axis=0)))
    # Measured 0.048 of the diagonal (a class chained along a run of needles), and 0.89 with the
    # face map shuffled.
    assert np.linalg.norm(corners_np - sources_np, axis=2).max() < 0.1 * diagonal

    unchanged = od.repair.collapse_small_triangles(
        vertices_wp, faces_wp, epsilon=0.0, return_provenance=True
    )
    assert np.array_equal(unchanged[2].face_index.numpy(), np.arange(faces_wp.size // 3))


def test_collapse_small_triangles_can_collapse_a_whole_mesh(device: str) -> None:
    """
    Not a library comparison: a threshold above every face collapses the mesh away, pass by pass.

    The igl wheel leaves ``collapse_small_triangles`` unbound. Every face of a two-subdivision
    icosphere has a doubled area below ``2 * 0.01 * bbd ** 2``, so each pass collapses what the
    last left until no face remains, and the provenance is as empty as the mesh. The control
    threshold, below every face, leaves the mesh whole.
    """
    vertices_wp, faces_wp = od.creation.icosphere(2, device=device)

    kept = od.repair.collapse_small_triangles(vertices_wp, faces_wp, epsilon=1e-6)
    assert np.array_equal(kept[1].numpy(), faces_wp.numpy())  # the control collapses nothing
    new_vertices_wp, new_faces_wp, provenance = od.repair.collapse_small_triangles(
        vertices_wp, faces_wp, epsilon=0.01, return_provenance=True
    )
    assert new_vertices_wp.size == 0
    assert new_faces_wp.size == 0
    assert provenance.face_index.size == 0
    assert provenance.vertex_index.size == 0


def _kept_input_vertices(vertices_np: np.ndarray, output: tm.Trimesh) -> set[int]:
    # The input vertex each output vertex sits on; the float32 round trip is the only slack.
    distance, index = KDTree(vertices_np).query(np.asarray(output.vertices))
    assert np.max(distance) <= 1e-6
    return set(np.asarray(index).tolist())


def _aspect_degenerate_count(
    vertices_np: np.ndarray, faces_np: np.ndarray, critical: float, device: str
) -> int:
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    aspect = od.triangles.face_quality(vertices_wp, faces_wp, metric="aspect_ratio").numpy()
    return int((~(aspect < critical)).sum())


def _input_vertex_faces(
    vertices_np: np.ndarray, output: tm.Trimesh, tolerance: float
) -> set[tuple[int, ...]]:
    # The output's faces as sorted triples of input vertex indices: every output vertex must sit
    # on an input vertex (both libraries collapse into an endpoint and never move one).
    distance, index = KDTree(vertices_np).query(np.asarray(output.vertices))
    assert np.max(distance) <= tolerance
    rows = np.sort(np.asarray(index)[np.asarray(output.faces)], axis=1)
    return {tuple(row) for row in rows.tolist()}


# (mesh, critical aspect ratio, max_deviation over the bounding-box diagonal, least face overlap).
# The saddle's graded needles all clear, which is where a broken collapse selection shows; the
# sphere at the tight bound keeps most of its degenerate faces in both libraries, which is where a
# broken deviation bound shows.
@pytest.mark.parity("fix_degeneracies", "meshlib")
@pytest.mark.parametrize(
    ("mesh_name", "critical", "relative_deviation", "min_overlap"),
    [("saddle_graded", 100.0, 1e-3, 0.8), ("sphere_irregular", 100.0, 1e-4, 0.95)],
)
def test_fix_degeneracies_matches_meshlib(
    request: pytest.FixtureRequest,
    mesh_name: str,
    critical: float,
    relative_deviation: float,
    min_overlap: float,
    device: str,
) -> None:
    """
    Class C: MeshLib's ``fixMeshDegeneracies`` (``Decimate``): the same moves, another order.

    Both grow a region three rings around the degenerate faces, flip toward Delaunay within the
    deviation and angle bounds, and collapse every region edge up to ``maxDeviation`` into an
    endpoint. MeshLib runs one serial shortest-first queue; ordito commits conflict-free batches,
    each neighbourhood's winner by a hashed key (ranking it by length picks the same collapses
    here, ``kernels/remesh.collapse_candidates``), so the two keep different vertices: MeshLib 986
    and ordito 1 020 of 1 156, with no edge under the bound left in either. Most of the count gap
    is exact ties on the saddle's mirror-symmetric rows, where the endpoint-cost comparison keeps
    its first endpoint: jittering the input by 1e-7 / 1e-6 / 1e-5 of the diagonal gives 990 / 994
    / 999 against MeshLib's 986 / 986 / 1 000. The kept sets still differ by 59-62 vertices there
    (face overlap 0.86-0.87), which is the order itself and not reproducible without MeshLib's
    queue. Asserted:

    - every output vertex is an input vertex, and the two outputs share at least ``min_overlap``
      of their faces (intersection over union; measured 0.839 on the saddle, 0.996 on the sphere);
    - ordito leaves exactly as many degenerate faces as MeshLib, judged by one aspect-ratio rule
      on both (saddle 0 and 0 of 198; sphere 31 and 31 of 33), on both devices;
    - each output stays within ``max_deviation`` of the input surface (ordito 3.2e-7 and 3.5e-5 of
      the diagonal against bounds of 1e-3 and 1e-4) and within ``max_deviation`` of the other
      output (measured 6.8e-4 and 0.44 of it, so the sphere's margin is 2.3x).

    Mutation probes: with the collapses disabled the saddle's overlap falls to **0.74** (and it
    keeps all 198 degenerate faces); with the flips unbounded by ``max_deviation`` the sphere's
    falls to **0.66** and its output moves 5.6e-3 of the diagonal from its input, 56x the bound;
    collapsing to the edge midpoint puts saddle vertices 3.3e-4 off the input, 110x the tolerance.
    """
    mesh_tm, _mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = np.asarray(mesh_tm.vertices)
    faces_np = np.asarray(mesh_tm.faces)
    diagonal = float(np.linalg.norm(vertices_np.max(axis=0) - vertices_np.min(axis=0)))
    max_deviation = relative_deviation * diagonal

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    fixed_tm = warp_to_trimesh(
        *od.repair.fix_degeneracies(
            vertices_wp, faces_wp, max_deviation, critical_aspect_ratio=critical
        )
    )

    mesh_ml = numpy_to_meshlib(vertices_np, faces_np)
    params_ml = mm.FixMeshDegeneraciesParams()
    params_ml.maxDeviation = max_deviation
    params_ml.criticalTriAspectRatio = critical
    params_ml.mode = mm.FixMeshDegeneraciesParams.Mode.Decimate
    mm.fixMeshDegeneracies(mesh_ml, params_ml)
    fixed_ml = meshlib_to_trimesh(mesh_ml)

    tolerance = 1e-6 * diagonal
    faces_ml = _input_vertex_faces(vertices_np, fixed_ml, tolerance)
    faces_wp_set = _input_vertex_faces(vertices_np, fixed_tm, tolerance)
    assert len(faces_ml & faces_wp_set) / len(faces_ml | faces_wp_set) >= min_overlap

    degenerate_in = _aspect_degenerate_count(vertices_np, faces_np, critical, device)
    degenerate_ml = _aspect_degenerate_count(fixed_ml.vertices, fixed_ml.faces, critical, device)
    degenerate_wp = _aspect_degenerate_count(fixed_tm.vertices, fixed_tm.faces, critical, device)
    assert degenerate_ml < degenerate_in  # the reference had work to do and did some
    assert degenerate_wp == degenerate_ml

    def deviation(a: tm.Trimesh, b: tm.Trimesh) -> float:
        return hausdorff_surface_two_sided(a.vertices, a.faces, b.vertices, b.faces)

    assert deviation(mesh_tm, fixed_ml) <= max_deviation
    assert deviation(mesh_tm, fixed_tm) <= max_deviation
    assert deviation(fixed_tm, fixed_ml) <= max_deviation


def test_fix_degeneracies_collapses_a_tiny_edge_only_when_asked(device: str) -> None:
    """
    Not a library comparison: the tiny-edge rule is a length threshold, independent of shape.

    One grid vertex slid halfway to its neighbour leaves a 0.1 edge between faces of aspect ratio
    under 3, far from degenerate, while every other edge is at least 0.2. Only a
    ``tiny_edge_length`` above 0.1 collapses it, removing its two faces and nothing else.
    """
    vertices_wp, faces_wp = od.creation.grid(count=(6, 6), device=device)
    vertices_np = vertices_wp.numpy()
    vertices_np[14] = 0.5 * (vertices_np[14] + vertices_np[15])
    shrunk_wp = wp.array(vertices_np, dtype=wp.vec3, device=device)
    _same_vertices, same_faces = od.repair.fix_degeneracies(shrunk_wp, faces_wp, 0.0)
    assert np.array_equal(same_faces.numpy(), faces_wp.numpy())
    fewer_vertices, fewer_faces = od.repair.fix_degeneracies(
        shrunk_wp, faces_wp, 0.0, tiny_edge_length=0.15
    )
    assert fewer_faces.size == faces_wp.size - 6
    assert fewer_vertices.size == vertices_wp.size - 1


def test_fix_degeneracies_reports_provenance(device: str) -> None:
    """
    Not a library comparison: MeshLib's repair reports no provenance.

    The tiny-edge collapse of the grid above keeps one endpoint in place, so every output vertex
    copies an input vertex at its own position, and the faces name the input faces whose slots
    they hold; with nothing to repair the provenance is the identity. Asking for it does not
    change the answer.
    """
    vertices_wp, faces_wp = od.creation.grid(count=(6, 6), device=device)
    vertices_np = vertices_wp.numpy()
    vertices_np[14] = 0.5 * (vertices_np[14] + vertices_np[15])
    shrunk_wp = wp.array(vertices_np, dtype=wp.vec3, device=device)
    plain_v, plain_f = od.repair.fix_degeneracies(shrunk_wp, faces_wp, 0.0, tiny_edge_length=0.15)
    new_v, new_f, provenance = od.repair.fix_degeneracies(
        shrunk_wp, faces_wp, 0.0, tiny_edge_length=0.15, return_provenance=True
    )
    assert np.array_equal(new_v.numpy(), plain_v.numpy())
    assert np.array_equal(new_f.numpy(), plain_f.numpy())
    assert new_v.size == shrunk_wp.size - 1  # non-vacuity: one collapse
    assert_provenance_describes(
        provenance, shrunk_wp, faces_wp, new_v, new_f, faces_inside_sources=False
    )
    same = od.repair.fix_degeneracies(shrunk_wp, faces_wp, 0.0, return_provenance=True)
    assert np.array_equal(same[2].face_index.numpy(), np.arange(faces_wp.size // 3))


# ---------------------------------------------------------------------------
# Geometric defects: bad faces, folds and T-vertices (pymeshlab reference)
# ---------------------------------------------------------------------------


def test_remove_folded_faces_drops_exactly_the_folded_pairs(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: exactly the folded faces go, nothing else.

    A face is folded when a neighbour meets it past 160 degrees -- trimesh's
    ``face_adjacency_angles``, the angle between the two normals -- *and* its normal points against
    the sum of its neighbours' normals, so of a fold's two faces only the one turned back over its
    ring goes. The expected set is computed that way from trimesh. ``sphere_irregular`` carries one
    such pair (163.9 degrees at its sharpest spike) among 1 494 edges whose angles reach every value
    below it; the kept faces are compared by their corner positions, since the vertices are
    compacted.
    """
    mesh_tm, mesh_wp = sphere_irregular
    adjacency = mesh_tm.face_adjacency
    folded_pairs = adjacency[np.degrees(mesh_tm.face_adjacency_angles) > 160.0]
    assert folded_pairs.shape[0] > 0  # non-vacuity: the fixture does fold
    normals = np.asarray(mesh_tm.face_normals)
    consensus = np.zeros_like(normals)
    np.add.at(consensus, adjacency[:, 0], normals[adjacency[:, 1]])
    np.add.at(consensus, adjacency[:, 1], normals[adjacency[:, 0]])
    against = np.einsum("ij,ij->i", normals, consensus) < 0.0
    dropped = np.zeros(mesh_tm.faces.shape[0], dtype=bool)
    dropped[folded_pairs.ravel()] = True
    dropped &= against
    assert 0 < dropped.sum() < folded_pairs.size  # one face of the fold, not both
    expected_np = np.asarray(mesh_tm.vertices)[mesh_tm.faces[~dropped]]

    kept_vertices_wp, kept_faces_wp = od.repair.remove_folded_faces(mesh_wp.points, mesh_wp.indices)
    kept_np = kept_vertices_wp.numpy()[kept_faces_wp.numpy().reshape(-1, 3)].astype(np.float64)
    assert_unordered_rows_equal(kept_np.reshape(-1, 9), expected_np.reshape(-1, 9))


def test_remove_folded_faces_mates_change_no_answer(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: ``mates=`` only spares the pairing the fold test reads neighbours from.

    The sphere's fold is dropped either way, and the kept mesh must match bit for bit.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    mates_wp = od.halfedge.halfedge_mates(mesh_wp.indices, mesh_wp.points.size)

    plain = od.repair.remove_folded_faces(mesh_wp.points, mesh_wp.indices)
    given = od.repair.remove_folded_faces(mesh_wp.points, mesh_wp.indices, mates=mates_wp)
    assert plain[1].size < mesh_wp.indices.size
    assert np.array_equal(given[0].numpy(), plain[0].numpy())
    assert np.array_equal(given[1].numpy(), plain[1].numpy())


def _self_intersecting_count_ml(
    vertices_wp: wp.array[wp.vec3], faces_wp: wp.array[wp.int32]
) -> int:
    """Count self-intersecting faces with MeshLib, on exactly the buffer it is handed."""
    mesh_ml = warp_to_meshlib(vertices_wp, faces_wp)
    colliding_ml = mm.findSelfCollidingTrianglesBS(mm.MeshPart(mesh_ml), touchIsIntersection=False)
    return int(meshlib_bitset_to_numpy(colliding_ml, faces_wp.size // 3).sum())


def _self_intersecting_count_pmf(
    vertices_wp: wp.array[wp.vec3], faces_wp: wp.array[wp.int32]
) -> int:
    """
    Count self-intersecting faces with pymeshfix.

    No remap and no ``n_faces`` guard, deliberately: only the **count** is read, and
    ``load_array``'s connectivity repair neither creates nor removes a crossing -- it duplicates
    vertices along non-manifold edges and rewinds faces, both of which leave the point set of every
    triangle alone. Measured on every mesh this helper is called with, the load is in fact a no-op
    on the face count (512 in and out on the fixture, 26 688 on the voxel rebuild), so a remap would
    succeed; it is skipped because the face *identities* are not what is being compared.
    """
    tin_pmf = warp_to_pymeshfix(vertices_wp, faces_wp)
    return pymeshfix_intersecting_faces(tin_pmf, tris_per_cell=50, justproper=False).size


@pytest.mark.parity("fix_self_intersections", "meshlib")
def test_fix_self_intersections_local_clears_them(
    torus_self_intersecting: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A on the *post-condition*, through two detectors that are not ordito's.

    No reference does this **repair** the way this does -- MeshLib's ``localFixSelfIntersections``
    subdivides and relaxes rather than cutting and refilling, and on this very input it makes the
    problem *worse*: by this file's own detector it doubles the intersecting faces while
    quintupling the face count, where this leaves **0**. So the *outputs* are not comparable, and
    the claim about them is the contract: the intersecting faces are gone, the result is
    watertight, and the surface did not run away from the input. MeshLib's local fixer is not a
    weaker version of this repair, it is a different operation that does not converge on this
    input -- it *does* clear a self-intersecting torus built the other way (the ``tangle`` axis in
    ``benchmarks/test_repair.py``), so its behaviour is fixture-dependent and neither reading
    generalizes.

    What *is* a library comparison is the contract's own predicate. Asserting it with
    [`face_self_intersecting_mask`][ordito.validation.face_self_intersecting_mask] alone would
    check ordito's repair against ordito's detector, so a shared bug in the detector passes both
    sides -- and that detector is exactly the one MeshLib and pymeshfix are already the oracles for
    one group over. Both are therefore counted here, before and after: all three agree on the
    input's intersecting-face count and on zero after the repair.
    Agreement on the *input* is what makes the assertion non-vacuous -- the fixture's count is
    confirmed by two independent implementations rather than asserted against itself.

    Only meshlib is *claimed* here, because it is the pair this group times and a test may name a
    group once; pymeshfix's claim sits on ``test_fix_self_intersections_voxel_rebuilds``, which
    consults it on the other method. Its assert runs on both regardless.

    The two detectors are asked with the conventions they have, which makes them unequally strict
    and is worth knowing if one of them ever fails alone. MeshLib is passed
    ``touchIsIntersection=False``, ordito's convention; pymeshfix has no such switch and counts a
    *touching* pair, so its zero is the **stronger** statement -- and where the two conventions
    diverge they differ by a lot rather than a little (elsewhere in this file, dozens of faces
    against zero). The cut-and-refill leaves no touching pair, so they coincide here.

    The Hausdorff bound is the one that stops a trivial pass: deleting the whole mesh also has no
    self-intersections. It is two-sided against the input and must stay within a fraction of the
    bounding-box diagonal -- the repair cuts a band out and refills it, so it moves the surface
    locally and nowhere else.
    """
    mesh_tm, mesh_wp = torus_self_intersecting
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    before_np = od.validation.face_self_intersecting_mask(vertices_wp, faces_wp).numpy()
    assert int(before_np.sum()) > 0  # non-vacuity: the fixture really does intersect itself
    # Two independent detectors confirm the input's count, so "0 after" is a repair and not a
    # detector that stopped answering.
    before_ml = _self_intersecting_count_ml(vertices_wp, faces_wp)
    before_pmf = _self_intersecting_count_pmf(vertices_wp, faces_wp)
    assert before_ml == int(before_np.sum())
    assert before_pmf == int(before_np.sum())

    fixed_vertices_wp, fixed_faces_wp = od.repair.fix_self_intersections(vertices_wp, faces_wp)
    assert fixed_faces_wp.size > 0
    after_np = od.validation.face_self_intersecting_mask(fixed_vertices_wp, fixed_faces_wp).numpy()
    after_ml = _self_intersecting_count_ml(fixed_vertices_wp, fixed_faces_wp)
    after_pmf = _self_intersecting_count_pmf(fixed_vertices_wp, fixed_faces_wp)
    assert int(after_np.sum()) == 0
    assert after_ml == 0
    assert after_pmf == 0
    assert od.validation.is_watertight(fixed_vertices_wp, fixed_faces_wp)

    diagonal = float(np.linalg.norm(mesh_tm.vertices.max(axis=0) - mesh_tm.vertices.min(axis=0)))
    deviation = hausdorff_surface_two_sided(
        np.asarray(mesh_tm.vertices, dtype=np.float64),
        np.asarray(mesh_tm.faces),
        fixed_vertices_wp.numpy().astype(np.float64),
        fixed_faces_wp.numpy().reshape(-1, 3),
    )
    assert deviation < 0.35 * diagonal  # it patched a band, it did not rebuild the object


@pytest.mark.parity(
    "fix_self_intersections",
    "pymeshfix",
    benchmarked=False,
    reason="select_intersecting_triangles verifies the post-condition; a timed row would have "
    "to be "
    "strong_intersection_removal, which is 69.5 % of a round on bunny_decimated and is a different "
    "algorithm -- it ends with one component where this ends with two (chi 2 against 4, volume "
    "-6.53 against -10.42 on this fixture's shape), so the outputs are not comparable. The "
    "detector "
    "is timed in the face_self_intersecting_mask group.",
)
def test_fix_self_intersections_voxel_rebuilds(
    torus_self_intersecting: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A on the residual count, through two detectors that are not ordito's.

    A level set cannot self-intersect, so this always terminates -- but the *triangulation* of one
    can still carry a touching pair at an ambiguous marching-cubes cell, and that is
    resolution-dependent: measured on this fixture, **0** intersecting faces at a 1 % lattice and
    **2 of 26 688** at 1/128. The assertion is therefore "almost none, and far fewer than the input
    had" rather than zero, which is what the function promises.

    Because the answer is only *promised* to be small rather than zero, both references are asserted
    to **agree with ordito's count** rather than to read zero -- the stronger claim, and the
    resolution-independent one. Measured on this fixture at the default lattice, on both devices: 26
    688 faces out, all three detectors reading **0**, and pymeshfix's ``load_array`` leaving the
    face count untouched at 26 688, so its answer is about this mesh and not about a repaired copy
    of it.

    Also asserts the rebuild is a rebuild: the face count grows by more than an order of magnitude,
    because every part of the surface is resampled and not just the damaged band.
    """
    mesh_tm, mesh_wp = torus_self_intersecting
    n_faces = mesh_tm.faces.shape[0]
    before_np = od.validation.face_self_intersecting_mask(mesh_wp.points, mesh_wp.indices).numpy()
    assert int(before_np.sum()) > 0  # non-vacuity: "fewer than before" has to mean something

    rebuilt_vertices_wp, rebuilt_faces_wp = od.repair.fix_self_intersections(
        mesh_wp.points, mesh_wp.indices, method="voxel"
    )
    assert rebuilt_faces_wp.size // 3 > 10 * n_faces  # everything was resampled

    after_np = od.validation.face_self_intersecting_mask(
        rebuilt_vertices_wp, rebuilt_faces_wp
    ).numpy()
    after_ml = _self_intersecting_count_ml(rebuilt_vertices_wp, rebuilt_faces_wp)
    after_pmf = _self_intersecting_count_pmf(rebuilt_vertices_wp, rebuilt_faces_wp)
    assert int(after_np.sum()) < 0.001 * rebuilt_faces_wp.size // 3
    assert int(after_np.sum()) < int(before_np.sum())
    assert after_ml == int(after_np.sum())
    assert after_pmf == int(after_np.sum())


def _sheet_folded_at_its_rim() -> tuple[np.ndarray, np.ndarray]:
    """Build a wavy open sheet, its rim jittered by about an edge length so it folds over itself."""
    count = 24
    vertices_wp, faces_wp = od.creation.grid((count, count), device="cpu")
    vertices_np = vertices_wp.numpy().astype(np.float32)
    vertices_np[:, 2] = 0.05 * np.sin(5.0 * vertices_np[:, 0]) * np.cos(4.0 * vertices_np[:, 1])
    rim_np = np.abs(vertices_np[:, :2]).max(axis=1) > 0.4999
    jitter_np = np.random.default_rng(0).normal(0.0, 1.0 / (count - 1), (rim_np.sum(), 3))
    vertices_np[rim_np] += jitter_np.astype(np.float32)
    return vertices_np, faces_wp.numpy()


def test_fix_self_intersections_relax_opens_a_folded_rim(device: str) -> None:
    """
    Class A on the post-condition, through MeshLib's detector beside ordito's.

    No reference relaxes this way: MeshLib's own relaxation subdivides the mesh first, so its
    vertices are not the input's. What is claimed is the contract. The folds are gone by both
    detectors, the faces are untouched, and only vertices within two rings of a crossing face
    moved, none by more than two edge lengths.
    """
    vertices_np, faces_np = _sheet_folded_at_its_rim()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.reshape(-1, 3), device)
    before_wp = od.validation.face_self_intersecting_mask(vertices_wp, faces_wp)
    n_before = int(before_wp.numpy().sum())
    assert n_before > 50
    assert _self_intersecting_count_ml(vertices_wp, faces_wp) == n_before

    new_vertices_wp, new_faces_wp, provenance = od.repair.fix_self_intersections(
        vertices_wp, faces_wp, method="relax", return_provenance=True
    )
    assert (
        not od.validation.face_self_intersecting_mask(new_vertices_wp, new_faces_wp).numpy().any()
    )
    assert _self_intersecting_count_ml(new_vertices_wp, new_faces_wp) == 0
    assert np.array_equal(new_faces_wp.numpy(), faces_np)
    assert np.array_equal(provenance.vertex_index.numpy(), np.arange(vertices_np.shape[0]))
    assert np.array_equal(provenance.face_index.numpy(), np.arange(faces_np.size // 3))

    near_np = np.zeros(vertices_np.shape[0], dtype=bool)
    near_np[faces_np.reshape(-1, 3)[before_wp.numpy()]] = True
    for _ in range(2):
        near_np[faces_np.reshape(-1, 3)[near_np[faces_np.reshape(-1, 3)].any(axis=1)]] = True
    moved_np = np.linalg.norm(new_vertices_wp.numpy() - vertices_np, axis=1)
    assert not near_np.all()
    assert (moved_np[~near_np] == 0.0).all()
    assert 0.0 < moved_np.max() < 3.0 / 23  # the jitter's three deviations


def test_fix_self_intersections_relax_returns_its_best_step(device: str) -> None:
    """
    Not a library comparison: where relaxation cannot succeed, no step worse than the input returns.

    Two spheres that pass through each other are not smoothed apart. The result has no more
    crossing faces than the input, and a clean input comes back as an unchanged copy.
    """
    sphere_vertices_wp, sphere_faces_wp = od.creation.icosphere(subdivisions=2, device=device)
    sphere_np, faces_np = sphere_vertices_wp.numpy(), sphere_faces_wp.numpy()
    vertices_wp, faces_wp = numpy_to_warp(
        np.vstack([sphere_np, sphere_np + np.array([1.0, 0.1, 0.0])]),
        np.concatenate([faces_np, faces_np + sphere_vertices_wp.size]).reshape(-1, 3),
        device,
    )
    n_before = int(od.validation.face_self_intersecting_mask(vertices_wp, faces_wp).numpy().sum())
    new_vertices_wp, _ = od.repair.fix_self_intersections(
        vertices_wp, faces_wp, method="relax", max_iter=5
    )
    n_after = od.validation.face_self_intersecting_mask(new_vertices_wp, faces_wp).numpy().sum()
    assert 0 < n_after <= n_before

    clean_vertices_wp, _ = od.repair.fix_self_intersections(
        sphere_vertices_wp, sphere_faces_wp, method="relax"
    )
    assert clean_vertices_wp.ptr != sphere_vertices_wp.ptr
    assert np.array_equal(clean_vertices_wp.numpy(), sphere_np)


def test_fix_self_intersections_local_keeps_the_boundary_open(device: str) -> None:
    """
    Not a library comparison: no reference cuts and refills; a repair leaves an open mesh open.

    The folds lie in the sheet's one boundary loop. Every vertex of it is still a boundary vertex
    of the result, in one loop, at its own position, where closing over the cut would drop them.
    """
    vertices_np, faces_np = _sheet_folded_at_its_rim()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.reshape(-1, 3), device)
    (rim_wp,) = od.boundary.boundary_loops(vertices_wp, faces_wp)
    new_vertices_wp, new_faces_wp = od.repair.fix_self_intersections(vertices_wp, faces_wp)
    (new_rim_wp,) = od.boundary.boundary_loops(new_vertices_wp, new_faces_wp)
    rim = {tuple(row) for row in vertices_np[rim_wp.numpy()].tolist()}
    new_rim = {tuple(row) for row in new_vertices_wp.numpy()[new_rim_wp.numpy()].tolist()}
    assert len(rim) == 4 * 23
    assert rim <= new_rim


def test_fix_self_intersections_leaves_a_mesh_it_would_cut_away_whole(device: str) -> None:
    """
    Not a library comparison: a cut that would take every face is refused, the mesh kept as it is.

    Two triangles piercing each other are both self-intersecting, so the region to refill is the
    whole mesh; refilling it would delete everything. The detector does see the crossing, so the
    unchanged answer is the refusal and not a clean mesh.
    """
    vertices_np = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -0.5], [0.2, 0.2, 0.5], [1.2, 0.2, 0.0]],
        dtype=np.float32,
    )
    faces_np = np.arange(6, dtype=np.int32).reshape(2, 3)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    assert od.validation.face_self_intersecting_mask(vertices_wp, faces_wp).numpy().all()

    new_vertices_wp, new_faces_wp = od.repair.fix_self_intersections(
        vertices_wp, faces_wp, max_expand=0
    )

    assert np.array_equal(new_faces_wp.numpy(), faces_np.ravel())
    assert np.array_equal(new_vertices_wp.numpy(), vertices_np)


def test_fix_self_intersections_is_reproducible_when_deterministic(device: str) -> None:
    """
    Not a parity assert: under the deterministic setting repeated repairs agree bit for bit.

    A twenty-fifth of ``torus_irregular``'s vertices reflected through its centre: the refill
    leaves edges on four to six faces, whose cotangent weights were ``float32`` atomic sums, and
    the rims' Newell normals and perimeters were arrival-order sums too; 5 of 20 CUDA calls came
    out different, so ten calls see two answers about 94 % of the time without the fixes.
    """
    vertices_np, faces_np = torus_irregular_arrays()
    rng = np.random.default_rng(0)
    moved_np = vertices_np.copy()
    centre_np = moved_np.mean(axis=0)
    picked_np = rng.choice(moved_np.shape[0], size=moved_np.shape[0] // 25, replace=False)
    moved_np[picked_np] = centre_np + (centre_np - moved_np[picked_np]) * 0.8
    vertices_wp, faces_wp = numpy_to_warp(moved_np, faces_np, device)
    assert od.validation.face_self_intersecting_mask(vertices_wp, faces_wp).numpy().any()

    fixed_vertices_wp, fixed_faces_wp = od.repair.fix_self_intersections(vertices_wp, faces_wp)
    fixed_vertices_np, fixed_faces_np = fixed_vertices_wp.numpy(), fixed_faces_wp.numpy()
    for _ in range(9):
        again_vertices_wp, again_faces_wp = od.repair.fix_self_intersections(vertices_wp, faces_wp)
        assert np.array_equal(again_faces_wp.numpy(), fixed_faces_np)
        assert np.array_equal(again_vertices_wp.numpy(), fixed_vertices_np)


@pytest.mark.parametrize("method", ["local", "voxel"])  # "relax": in its own test
def test_fix_self_intersections_reports_provenance(
    torus_self_intersecting: tuple[tm.Trimesh, wp.Mesh], method: str
) -> None:
    """
    Not a library comparison: no reference reports where a repaired mesh's elements came from.

    ``"local"`` chains each cut-and-refill pass's provenance: what survives the cuts names its
    input element and the patch faces have none. ``"voxel"`` keeps nothing of the input, so
    nothing has a source. Asking for the provenance does not change the answer.
    """
    _, mesh_wp = torus_self_intersecting
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    kwargs: dict[str, Any] = {"method": method}
    if method == "voxel":
        kwargs["voxel_size"] = 0.1
    plain_v, plain_f = od.repair.fix_self_intersections(vertices_wp, faces_wp, **kwargs)
    new_v, new_f, provenance = od.repair.fix_self_intersections(
        vertices_wp, faces_wp, return_provenance=True, **kwargs
    )
    assert np.array_equal(new_v.numpy(), plain_v.numpy())
    assert np.array_equal(new_f.numpy(), plain_f.numpy())
    assert_provenance_describes(
        provenance,
        vertices_wp,
        faces_wp,
        new_v,
        new_f,
        positions_reproduce=False,
        faces_inside_sources=False,
        sourceless=True,
    )
    face_index_np = provenance.face_index.numpy()
    if method == "voxel":
        assert (face_index_np == -1).all()
        assert (provenance.vertex_index.numpy() == -1).all()
    else:
        assert (face_index_np == -1).any()
        assert (face_index_np >= 0).any()


@pytest.mark.parametrize("hops", [0, 1, 2, 5])
def test_fix_self_intersections_dilation_matches_expand_vertex_mask(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], hops: int
) -> None:
    """
    Ordito against ordito: the loop's face-ring dilation is ``expand_vertex_mask``'s.

    ``fix_self_intersections`` grows its cut region by hopping through faces (a face with a corner
    reached by an earlier hop reaches its other corners) instead of building a unique-edge table
    every pass. That is the same dilation only because two vertices of a triangle mesh are one-ring
    neighbours exactly when they share a face, and each hop must grow from the previous hop's
    complete reach, not from corners reached during its own launch. The reference path
    is ``expand_vertex_mask`` followed by the same any-corner face rule, which is what the loop
    called before; it carries its own oracle in ``tests/test_selection.py``. Non-vacuity: the
    seed is a few faces, and every hop grows the answer; five hops reuse each frontier code twice.
    """
    _, mesh_wp = sphere_irregular
    faces_wp = mesh_wp.indices
    n_vertices = mesh_wp.points.size
    n_faces = faces_wp.size // 3
    seed_np = np.zeros(n_faces, dtype=bool)
    seed_np[[0, 101, 222]] = True
    seed_wp = wp.array(seed_np, dtype=wp.bool, device=faces_wp.device)

    state_wp = wp.zeros(2, dtype=wp.int32, device=faces_wp.device)
    grown_wp = od.repair._dilate_face_mask(  # pyright: ignore[reportPrivateUsage]
        faces_wp, seed_wp, hops, n_vertices, state_wp, 7
    )

    faces_np = faces_wp.numpy().reshape(-1, 3)
    vertex_seed_np = np.zeros(n_vertices, dtype=bool)
    vertex_seed_np[faces_np[seed_np].ravel()] = True
    vertex_seed_wp = wp.array(vertex_seed_np, dtype=wp.bool, device=faces_wp.device)
    expanded_np = od.selection.expand_vertex_mask(faces_wp, vertex_seed_wp, hops).numpy()
    reference_np = expanded_np[faces_np].any(axis=1)
    assert np.array_equal(grown_wp.numpy(), reference_np)
    assert int(reference_np.sum()) > (int(seed_np.sum()) if hops == 0 else 3 * (hops + 1))
    assert not reference_np.all()
    assert state_wp.numpy().tolist() == [0, 7]


def _ragged_grid(device: str) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Build a flat grid with every third rim face removed, plus the intact grid for comparison.

    Planar on purpose. The notches of a *curved* rim are slivers nearly perpendicular to the faces
    they join -- on a sliced ``icosphere(3)`` rim, 21 candidates exist and every one fails both the
    default ``max_aspect_ratio`` and any ``min_normal_dot`` above 0.5 -- so a curved fixture tests
    the gates rejecting rather than the straightening working. On a plane the notch triangle is
    exactly coplanar with its neighbours and well shaped, and the correct answer is the grid itself.
    """
    vertices_wp, faces_wp = od.creation.grid(count=(8, 8), device=device)
    n_faces = faces_wp.size // 3
    rim = set(od.boundary.boundary_loops(vertices_wp, faces_wp)[0].list())
    faces_np = faces_wp.numpy().reshape(-1, 3)
    keep_np = np.ones(n_faces, dtype=bool)
    rim_faces = [
        index
        for index in range(n_faces)
        if sum(1 for corner in faces_np[index] if int(corner) in rim) >= 2
    ]
    for index in rim_faces[::3]:
        keep_np[index] = False
    ragged_vertices_wp, ragged_faces_wp = od.selection.submesh_from_face_mask(
        vertices_wp, faces_wp, wp.array(keep_np, dtype=wp.bool, device=device)
    )
    return ragged_vertices_wp, ragged_faces_wp, faces_wp


@pytest.mark.parity("straighten_boundary", "meshlib")
def test_straighten_boundary_matches_meshlib(device: str) -> None:
    """
    Class A on the triangles added, at matched thresholds -- the plan expected Class C.

    ``straightenBoundary(mesh, bd, minNeiNormalsDot, maxTriAspectRatio)`` takes the same two gates
    by the same definitions, and on a ragged planar rim the two agree exactly: both add **10**
    triangles at ``(0.9, 10.0)``, taking 88 faces to 98. The faces are compared too, up to order
    and rotation (``od.equality.faces_equal``), so agreeing on the count alone could not hide a
    different choice of notch.

    The reason the agreement can be exact here and not on a curved rim is the fixture: see
    ``_ragged_grid``. And the answer is independently known -- 98 faces is the intact grid -- which
    is what makes this stronger than two implementations agreeing with each other.
    """
    ragged_vertices_wp, ragged_faces_wp, grid_faces_wp = _ragged_grid(device)
    n_ragged = ragged_faces_wp.size // 3
    assert n_ragged < grid_faces_wp.size // 3  # non-vacuity: faces really were removed

    straightened_wp, added = od.repair.straighten_boundary(
        ragged_vertices_wp,
        ragged_faces_wp,
        min_normal_dot=0.9,
        max_aspect_ratio=10.0,
        iterations=6,
        return_count=True,
    )
    assert added > 0

    mesh_ml = numpy_to_meshlib(
        ragged_vertices_wp.numpy().astype(np.float64), ragged_faces_wp.numpy().reshape(-1, 3)
    )
    holes_ml = mesh_ml.topology.findHoleRepresentiveEdges()
    assert len(holes_ml) == 1  # one rim, so the per-rim call covers the whole boundary
    mm.straightenBoundary(mesh_ml, holes_ml[0], 0.9, 10.0)
    faces_ml = np.asarray(meshlib_to_trimesh(mesh_ml).faces)

    assert added == len(faces_ml) - n_ragged
    _, faces_ml_wp = numpy_to_warp(ragged_vertices_wp.numpy(), faces_ml, device)
    assert od.equality.faces_equal(straightened_wp, faces_ml_wp)


def test_straighten_boundary_restores_the_grid(device: str) -> None:
    """
    Not a library comparison: the answer is known, so the invariant is an equality.

    Straightening a grid whose rim faces were removed must give the **grid back** -- same face
    count, same face set, and a rim perimeter of exactly 4.0 for the unit square, down from
    6.0203. That is stronger than "the perimeter decreased", and it pins the winding of the added
    triangles as well as their choice: a reversed one would leave the mesh non-manifold.

    The gates are also asserted to *bind*. On this fixture the notches are coplanar, so
    ``min_normal_dot`` up to 0.99 accepts all ten; at ``max_aspect_ratio`` below the notch
    triangles' own ratio none is accepted, and the mesh comes back untouched. A test that only ran
    the permissive case would not distinguish the gates from constants.

    The ``return_count`` keyword's two return shapes are checked on the same call: the default is
    the bare face buffer, so this drops into a chain like the other face-returning repairs, and
    both shapes must describe the same answer, which a shape-only check would not see. The face
    sets are compared unordered: the order of the new triangles is the deterministic setting's to
    fix, and its own test's to check.
    """
    ragged_vertices_wp, ragged_faces_wp, grid_faces_wp = _ragged_grid(device)
    loops_before = od.boundary.boundary_loops(ragged_vertices_wp, ragged_faces_wp)
    perimeter_before = float(
        od.boundary.loop_perimeters(ragged_vertices_wp, loops_before).numpy().sum()
    )
    assert perimeter_before > 4.0 + 1e-3  # non-vacuity: the rim really is ragged

    straightened_wp, added = od.repair.straighten_boundary(
        ragged_vertices_wp, ragged_faces_wp, min_normal_dot=0.99, iterations=6, return_count=True
    )
    assert added == grid_faces_wp.size // 3 - ragged_faces_wp.size // 3
    # Without ``return_count`` the same call returns the bare face buffer, with the same face set.
    faces_only_wp = od.repair.straighten_boundary(
        ragged_vertices_wp, ragged_faces_wp, min_normal_dot=0.99, iterations=6
    )
    assert isinstance(faces_only_wp, wp.array)
    assert od.equality.faces_equal(faces_only_wp, straightened_wp)
    assert od.validation.is_edge_manifold(straightened_wp)
    loops_after = od.boundary.boundary_loops(ragged_vertices_wp, straightened_wp)
    assert len(loops_after) == 1
    assert np.isclose(
        float(od.boundary.loop_perimeters(ragged_vertices_wp, loops_after).numpy().sum()),
        4.0,
        rtol=1e-6,
    )
    assert od.equality.faces_equal(straightened_wp, grid_faces_wp)

    # The aspect-ratio gate binds: below the notch triangles' own ratio, nothing is accepted.
    rejected_wp, rejected = od.repair.straighten_boundary(
        ragged_vertices_wp, ragged_faces_wp, max_aspect_ratio=1.0, iterations=6, return_count=True
    )
    assert rejected == 0
    assert np.array_equal(rejected_wp.numpy(), ragged_faces_wp.numpy())


def test_straighten_boundary_repeats_when_deterministic(device: str) -> None:
    """
    Ordito against ordito: under the deterministic setting the answer is the CPU device's.

    The CPU device adds each pass's triangles in halfedge order, whatever the setting. Every corner
    of a round hole in a flat sheet is a notch, so the second and third passes choose between
    notches at triangles the pass before added, by their index: on CUDA rows taken in arrival order
    gave another order after one pass and another *set* of triangles after two, in every call.
    """
    n = 128
    angle_np = 2.0 * np.pi * np.arange(n) / n
    circle_np = np.stack([np.cos(angle_np), np.sin(angle_np), np.zeros(n)], axis=1)
    inner_np = np.arange(n)
    after_np = (inner_np + 1) % n
    faces_np = np.concatenate(
        [
            np.stack([inner_np, inner_np + n, after_np + n], axis=1),
            np.stack([inner_np, after_np + n, after_np], axis=1),
        ]
    ).astype(np.int32)
    # Shuffled, or the lowest index alone wins along the whole rim and a pass closes one notch.
    faces_np = faces_np[np.random.default_rng(0).permutation(2 * n)]
    answers: list[np.ndarray] = []
    for where in ("cpu", device):
        vertices_wp, faces_wp = numpy_to_warp(
            np.concatenate([0.5 * circle_np, circle_np]), faces_np, where
        )
        straightened_wp, added = od.repair.straighten_boundary(
            vertices_wp,
            faces_wp,
            min_normal_dot=0.0,
            max_aspect_ratio=1e9,
            iterations=3,
            return_count=True,
        )
        assert added > 80
        answers.append(straightened_wp.numpy())
    assert np.array_equal(answers[1], answers[0])


def test_straighten_boundary_closes_an_independent_set(device: str) -> None:
    """
    Not a library comparison: the one-face-per-rim-edge rule, on a fixture that reaches it.

    Two adjacent notches share a rim edge, so a pass may close only one of them or that edge ends
    up with three incident faces. **At the documented gates this rule is never exercised**: on
    ``_ragged_grid`` -- the fixture every other test in this group uses -- pass one produces 10
    candidates and *zero* adjacent pairs, so the pass converges in one round and ``iterations=6``
    does nothing. Measured directly off the notch test in
    ``collect_rim_links_and_candidates``. A test at those gates
    therefore says nothing about the rule, and both halves of it can be deleted without failing
    anything.

    Opening both gates is what reaches it: at ``min_normal_dot=-1.0`` every rim halfedge whose two
    neighbours differ qualifies, so *every* consecutive pair is adjacent and the rule has to reject
    half of them. The claim asserted is the invariant it exists for -- no rim edge carries two of
    the new triangles -- read off the emitted faces, since each is ``(following, v, previous)`` and
    so uses exactly the two rim edges ``{v, previous}`` and ``{following, v}``.

    Deleting either half of the rule takes this from 12 triangles sharing no rim edge to 18
    sharing 6. Note the output at these gates is *not* a mesh anyone wants -- the fold-over gate is
    off, so it attaches triangles that duplicate existing edges -- which is why the assertion is on
    the rim-edge count and not on manifoldness.
    """
    ragged_vertices_wp, ragged_faces_wp, _grid_faces_wp = _ragged_grid(device)
    n_faces = ragged_faces_wp.size // 3

    out_wp, added = od.repair.straighten_boundary(
        ragged_vertices_wp,
        ragged_faces_wp,
        min_normal_dot=-1.0,
        max_aspect_ratio=1e9,
        iterations=1,
        return_count=True,
    )
    rim_length = len(od.boundary.boundary_loops(ragged_vertices_wp, ragged_faces_wp)[0].numpy())
    assert 0 < added < rim_length  # non-vacuity: candidates existed and the rule rejected some

    used: Counter[frozenset[int]] = Counter()
    for following, corner, previous in out_wp.numpy().reshape(-1, 3)[n_faces:].tolist():
        used[frozenset((corner, previous))] += 1
        used[frozenset((following, corner))] += 1
    assert used  # non-vacuity: the new faces really do sit on rim edges
    assert max(used.values()) == 1


def test_straighten_boundary_closes_both_loops_at_a_bowtie(device: str) -> None:
    """
    Not a library comparison: the rim contract on a mesh edge-manifoldness does not cover.

    Two copies of ``_ragged_grid``, the second turned 180 degrees in plane and welded to the first
    at a single rim vertex. The result is still edge-manifold -- ``halfedge_twins`` raises nothing,
    which is ``straighten_boundary``'s only validation -- but that vertex now carries **two** rim
    loops, so it has two outgoing and two incoming boundary halfedges and no single
    ``previous -> v -> following``.

    Keyed by vertex, the rim tables have two writers per slot there and the three of them can be
    won by different halfedges, so the fold-over normal gate ends up testing a face that does not
    border the candidate triangle: this fixture's ancestor measured **15** triangles added on cpu
    against **10** on cuda:0, a different answer per device. Keyed by *halfedge* each loop keeps its
    own links, and the claim asserted here is the strong one -- both loops are restored **whole**,
    including the notch at the pinch itself on each side, so the count is exactly twice what one
    grid alone restores and every triangle added is a face of one of the two intact grids.

    A degree guard that merely *skipped* the pinch would pass a device-agreement check and fail
    this: it costs one notch per loop, giving 18.
    """
    ragged_vertices_wp, ragged_faces_wp, grid_faces_wp = _ragged_grid(device)
    vertices_np = ragged_vertices_wp.numpy()
    faces_np = ragged_faces_wp.numpy().reshape(-1, 3)
    n_vertices = len(vertices_np)
    loop_np = od.boundary.boundary_loops(ragged_vertices_wp, ragged_faces_wp)[0].numpy()
    pinch, welded = int(loop_np[0]), int(loop_np[len(loop_np) // 2])

    turned_np = vertices_np.copy()
    turned_np[:, :2] *= -1
    turned_np += vertices_np[pinch] - turned_np[welded]
    kept = [index for index in range(n_vertices) if index != welded]
    remap = {old: n_vertices + new for new, old in enumerate(kept)}
    remap[welded] = pinch
    pinched_vertices_wp, pinched_faces_wp = numpy_to_warp(
        np.vstack([vertices_np, turned_np[kept]]),
        np.vstack([faces_np, np.vectorize(remap.get)(faces_np)]).ravel().astype(np.int32),
        device,
    )
    assert od.validation.is_edge_manifold(pinched_faces_wp)  # non-vacuity: the guard accepts it

    gates: _StraightenGates = {"min_normal_dot": 0.9, "max_aspect_ratio": 10.0, "iterations": 6}
    out_wp, added = od.repair.straighten_boundary(
        pinched_vertices_wp, pinched_faces_wp, return_count=True, **gates
    )
    _clean_wp, clean_added = od.repair.straighten_boundary(
        ragged_vertices_wp, ragged_faces_wp, return_count=True, **gates
    )
    assert clean_added == 10  # non-vacuity: one grid on its own really is ragged
    assert added == 2 * clean_added

    added_rows = canonical_winding(out_wp.numpy().reshape(-1, 3)[2 * len(faces_np) :])
    grid_rows = canonical_winding(grid_faces_wp.numpy().reshape(-1, 3))
    intact = {tuple(row) for row in grid_rows.tolist()}
    intact |= {tuple(row) for row in canonical_winding(np.vectorize(remap.get)(grid_rows)).tolist()}
    assert {tuple(row) for row in added_rows.tolist()} <= intact
    # One triangle per loop touches the pinch, and both are closed -- the point of keying by
    # halfedge rather than by vertex.
    assert sum(1 for row in added_rows.tolist() if pinch in row) == 2


@pytest.mark.parametrize(
    ("faces_np", "message"),
    [
        pytest.param(
            np.array([0, 1, 2, 0, 1, 3, 0, 1, 4]), "three or more faces", id="nonmanifold"
        ),
        pytest.param(np.array([0, 1, 2, 0, 1, 3]), "consistently wound", id="misoriented"),
    ],
)
def test_straighten_boundary_rejects_what_the_twins_reject(
    device: str, faces_np: np.ndarray, message: str
) -> None:
    """
    Not a library comparison: the pass's twin rejections, read back with its emit count.

    The twins defer their check to the loop's one readback (``halfedge_twins(defect_counts=)``),
    so the rejection has to survive the merge: three faces on one edge, and two faces running one
    edge the same way.
    """
    vertices_wp = wp.array(
        np.random.default_rng(5).normal(size=(5, 3)), dtype=wp.vec3, device=device
    )
    faces_wp = wp.array(faces_np.astype(np.int32), dtype=wp.int32, device=device)
    with pytest.raises(ValueError, match=message):
        od.repair.straighten_boundary(vertices_wp, faces_wp)


@pytest.mark.parity("flatten_degree3_vertices", "meshlib")
def test_flatten_degree3_vertices_moves_an_independent_set(device: str) -> None:
    """
    Class A against ``hardSmoothTetrahedrons`` where every vertex is a candidate at once.

    A tetrahedron is four interior valence-3 vertices each adjacent to the other three -- the
    densest this case gets, and the counterexample to the "two of them cannot be neighbours" rule
    this function was once written against. Moving all four from the input positions maps it to
    minus a third of itself: mirrored, every normal flipped and the signed volume negated from
    -2.667 to +0.099, a repair returning an inverted mesh.

    Flattening a maximal independent set per pass, lowest index wins, and repeating is not merely
    *a* fix but exactly meshlib's: it sweeps its vertices sequentially, reading neighbours it has
    already moved, and the two rules coincide vertex for vertex, because a vertex is selected in
    the pass after the last of its lower-indexed candidate neighbours -- which is when a sequential
    index-order sweep would reach it. Measured: identical to **1.19e-07** here and to **0.0** on a
    subdivided tetrahedron. Four passes, which is what makes ``max_iter`` load-bearing rather than
    decorative -- at ``max_iter=1`` only one vertex moves.

    Asserted alongside: each moved vertex lands in its three neighbours' plane at the time it
    moves, and the signed volume does not flip. The all-four pass measured +0.099 against
    |before| = 2.667, i.e. 3.7 %, so the volume bar separates the two by ~37x.
    """
    vertices_np = np.array([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    faces_np = np.array([0, 2, 1, 0, 3, 2, 0, 1, 3, 1, 2, 3], dtype=np.int32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)

    flattened_np = od.repair.flatten_degree3_vertices(vertices_wp, faces_wp).numpy()
    mesh_ml = trimesh_to_meshlib(tm.Trimesh(vertices_np, faces_np.reshape(-1, 3), process=False))
    mm.hardSmoothTetrahedrons(mesh_ml)
    flattened_ml = mn.toNumpyArray(mesh_ml.points)
    moved_ml = np.linalg.norm(flattened_ml - vertices_np, axis=1) > 1e-6
    assert int(moved_ml.sum()) == 4  # non-vacuity: the reference moved every vertex
    assert np.allclose(flattened_np, flattened_ml, rtol=1e-5, atol=1e-5)

    # One pass is one vertex here, which is what the loop exists for.
    once_np = od.repair.flatten_degree3_vertices(vertices_wp, faces_wp, max_iter=1).numpy()
    assert int((np.linalg.norm(once_np - vertices_np, axis=1) > 1e-6).sum()) == 1

    before = tm.Trimesh(vertices_np, faces_np.reshape(-1, 3), process=False).volume
    after = tm.Trimesh(flattened_np, faces_np.reshape(-1, 3), process=False).volume
    assert before < -1.0  # non-vacuity: the input really encloses a signed volume
    assert abs(after) < 1e-3 * abs(before)  # flat is honest here; inverted is not


def test_remove_tunnels_count_is_unconditional(torus_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: that this count is *not* behind ``return_count``, deliberately.

    Unlike the three diagnostics beside it, ``removed`` is the caller's documented
    loop-termination signal -- one call cuts at most one tunnel per disjoint family, so the usage is
    to loop until it reads zero. A caller who could not see it could not use the function
    correctly, which is why it stays a third return element. Pinned so a future consistency pass
    does not sweep it up with the others.
    """
    _mesh_tm, mesh_wp = torus_irregular
    result = od.repair.remove_tunnels(mesh_wp.points, mesh_wp.indices, 1e-9)
    assert len(result) == 3
    assert isinstance(result[2], int)
    with pytest.raises(TypeError):
        od.repair.remove_tunnels(
            mesh_wp.points,
            mesh_wp.indices,
            1e-9,
            return_count=True,  # pyright: ignore[reportCallIssue]  # the rejected keyword under test
        )


def _mesh_with_a_degree3_vertex(bump: float = 0.0) -> tm.Trimesh:
    """
    Build an icosahedron with one face split at its centroid: one valence-3 vertex.

    ``bump`` pushes that vertex out along the split face's normal, which is what turns the fixture
    from "one valence-3 vertex" into "one valence-3 *pimple*" -- the flattening repair has nothing
    to do at ``0.0``, where the vertex is already at the centroid it would be moved to.
    """
    mesh_tm = tm.creation.icosahedron()
    vertices = [list(map(float, point)) for point in mesh_tm.vertices]
    faces = mesh_tm.faces.tolist()
    split = faces.pop(0)
    corners_np = np.asarray([vertices[index] for index in split])
    centroid_np = corners_np.mean(axis=0)
    if bump != 0.0:
        normal_np = np.cross(corners_np[1] - corners_np[0], corners_np[2] - corners_np[0])
        centroid_np = centroid_np + bump * normal_np / np.linalg.norm(normal_np)
    vertices.append(list(map(float, centroid_np)))
    centre = len(vertices) - 1
    faces += [
        [split[0], split[1], centre],
        [split[1], split[2], centre],
        [split[2], split[0], centre],
    ]
    return tm.Trimesh(np.array(vertices), np.array(faces), process=False)


@pytest.mark.parity("remove_degree3_vertices", "meshlib")
def test_remove_degree3_vertices_mask_matches_meshlib(device: str) -> None:
    """
    Class A on which vertices qualify, against ``findInnerVertsOfDegree(topology, 3)``.

    That predicate is the clean half of MeshLib's answer: a bitset of the interior vertices of a
    given valence, which is exactly the candidate set this removes. The removal itself is compared
    only by its *effect* -- ``eliminateDegree3Vertices`` returns a count and mutates in place -- so
    the count is asserted and the resulting mesh is checked by invariant.

    The fixture is an icosahedron with one face split at its centroid: that centroid is the only
    valence-3 interior vertex, and removing it must return the icosahedron. So the whole answer is
    known in advance, which is what makes this stronger than a comparison on a scan mesh where
    neither side's answer is independently known. Measured: MeshLib marks vertex 12 alone, and the
    result is 12 vertices and 20 faces, watertight and edge-manifold.

    The **control** matters as much: a plain icosahedron has no such vertex, so the mask is empty
    and the function is a no-op returning its input buffers -- which rules out a pass that removes
    something on any input.

    Both inputs also check the ``return_count`` keyword's two return shapes: two elements by
    default, three with the count, describing the same answer (faces as an unordered set, as in
    ``test_straighten_boundary_restores_the_grid``).
    """
    for mesh_tm, expected_removed in (
        (_mesh_with_a_degree3_vertex(), 1),
        (tm.creation.icosahedron(), 0),
    ):
        vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
        mesh_ml = trimesh_to_meshlib(mesh_tm)
        degree3_np = meshlib_bitset_to_numpy(
            mm.findInnerVertsOfDegree(mesh_ml.topology, 3), len(mesh_tm.vertices)
        )
        assert int(degree3_np.sum()) == expected_removed

        out_vertices_wp, out_faces_wp, removed = od.repair.remove_degree3_vertices(
            vertices_wp, faces_wp, return_count=True
        )
        assert removed == expected_removed
        # Without ``return_count`` the same call returns the pair alone, with the same answer.
        pair = od.repair.remove_degree3_vertices(vertices_wp, faces_wp)
        assert len(pair) == 2
        assert np.allclose(pair[0].numpy(), out_vertices_wp.numpy(), rtol=1e-5, atol=1e-5)
        assert od.equality.faces_equal(pair[1], out_faces_wp)
        assert out_vertices_wp.size == len(mesh_tm.vertices) - expected_removed
        assert out_faces_wp.size // 3 == len(mesh_tm.faces) - 2 * expected_removed
        assert od.validation.is_edge_manifold(out_faces_wp)
        assert warp_to_trimesh(out_vertices_wp, out_faces_wp).is_watertight


def test_remove_degree3_vertices_is_idempotent_and_area_preserving(device: str) -> None:
    """
    Not a library comparison: the two properties that say the collapse was the right triangle.

    Collapsing a valence-3 fan keeps the triangle its three neighbours span, so the **area is
    unchanged** -- the three faces tile exactly that triangle. Getting the replacement's winding or
    its vertices wrong changes the area, and nothing else in the output would show it. And a second
    call must remove nothing, since the pass runs to a fixpoint.
    """
    mesh_tm = _mesh_with_a_degree3_vertex()
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    out_vertices_wp, out_faces_wp, removed = od.repair.remove_degree3_vertices(
        vertices_wp, faces_wp, return_count=True
    )
    assert removed == 1  # non-vacuity
    assert np.isclose(warp_to_trimesh(out_vertices_wp, out_faces_wp).area, mesh_tm.area, rtol=1e-6)

    again_vertices_wp, again_faces_wp, again_removed = od.repair.remove_degree3_vertices(
        out_vertices_wp, out_faces_wp, return_count=True
    )
    assert again_removed == 0
    assert np.array_equal(again_faces_wp.numpy(), out_faces_wp.numpy())
    assert np.array_equal(again_vertices_wp.numpy(), out_vertices_wp.numpy())


def test_remove_degree3_vertices_reads_only_closed_fans(device: str) -> None:
    """
    Not a library comparison: the candidate test on the inputs where a face count of three lies.

    A candidate is found from its three faces alone -- their opposite edges must close into one
    directed 3-cycle -- so the cases that test has to reject are the ones where a vertex has three
    faces and is *not* an interior valence-3 vertex: a boundary fan of three (four neighbours, an
    open chain of opposite edges), and a pinched vertex joining two closed icosahedra, which is
    accepted as input and must remove nothing. The tetrahedron is the other side: every vertex is a
    candidate and each is adjacent to the rest, so the lowest index wins alone and its fan becomes
    the face opposite it with the winding reversed -- a two-face closed pillow over the other three
    vertices. And a mesh with an edge on three faces, or with an edge both of whose faces
    traverse it the same way, raises from the input validation, with the count of each.
    """
    fan_vertices_np = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], float)
    fan_faces_np = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])
    vertices_wp, faces_wp = numpy_to_warp(fan_vertices_np, fan_faces_np.ravel(), device)
    assert od.repair.remove_degree3_vertices(vertices_wp, faces_wp, return_count=True)[2] == 0

    icosahedron_tm = tm.creation.icosahedron()
    offset = len(icosahedron_tm.vertices)
    mirrored_np = 2.0 * icosahedron_tm.vertices[0] - icosahedron_tm.vertices
    second_np = icosahedron_tm.faces + offset
    second_np[second_np == offset] = 0  # share vertex 0: a pinch
    vertices_wp, faces_wp = numpy_to_warp(
        np.concatenate([icosahedron_tm.vertices, mirrored_np]),
        np.concatenate([icosahedron_tm.faces, second_np]).ravel(),
        device,
    )
    out_vertices_wp, out_faces_wp, removed = od.repair.remove_degree3_vertices(
        vertices_wp, faces_wp, return_count=True
    )
    assert removed == 0
    assert out_faces_wp.size == 2 * 3 * len(icosahedron_tm.faces)
    assert out_vertices_wp is vertices_wp  # nothing removed: the input buffers come back

    tetrahedron_np = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    tetrahedron_faces_np = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    vertices_wp, faces_wp = numpy_to_warp(tetrahedron_np, tetrahedron_faces_np.ravel(), device)
    out_vertices_wp, out_faces_wp, removed = od.repair.remove_degree3_vertices(
        vertices_wp, faces_wp, return_count=True
    )
    assert removed == 1
    assert np.allclose(out_vertices_wp.numpy(), tetrahedron_np[1:], rtol=1e-5, atol=1e-5)
    assert np.array_equal(out_faces_wp.numpy(), [0, 1, 2, 1, 0, 2])

    fin_faces_np = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    vertices_wp, faces_wp = numpy_to_warp(fan_vertices_np, fin_faces_np.ravel(), device)
    with pytest.raises(ValueError, match="edge-manifold mesh: 1 edge"):
        od.repair.remove_degree3_vertices(vertices_wp, faces_wp)

    # The other rejection: the tetrahedron with one face reversed is edge-manifold, but three of
    # its edges are traversed the same way by both faces. Checked before a pass removes anything,
    # although vertex 0 would otherwise be a candidate.
    flipped_np = tetrahedron_faces_np.copy()
    flipped_np[3] = flipped_np[3, ::-1]
    vertices_wp, faces_wp = numpy_to_warp(tetrahedron_np, flipped_np.ravel(), device)
    with pytest.raises(ValueError, match="consistently wound mesh: 3 edge"):
        od.repair.remove_degree3_vertices(vertices_wp, faces_wp)
    # ``max_iter=0`` runs no pass, so it validates nothing and returns the input.
    assert od.repair.remove_degree3_vertices(vertices_wp, faces_wp, max_iter=0)[1] is faces_wp


def _nested_face_splits(
    mesh_tm: tm.Trimesh, face_indices: list[int], depth: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split each listed face at its centroid, then split one child of that split, ``depth`` deep.

    Only the innermost centroid of each chain is valence 3; removing it drops the one before it to
    valence 3, so the chain is a cascade that needs ``depth`` removal passes and that no pass-0
    selection can see. The splits are laid over the input's own faces, so removing every centroid
    returns ``mesh_tm`` exactly.
    """
    vertices = [np.asarray(point, dtype=np.float64) for point in mesh_tm.vertices]
    faces = mesh_tm.faces.tolist()
    for face in face_indices:
        target = face
        for level in range(depth):
            a, b, c = faces[target]
            vertices.append((vertices[a] + vertices[b] + vertices[c]) / 3.0)
            centre = len(vertices) - 1
            faces[target] = [a, b, centre]
            faces.append([b, c, centre])
            faces.append([c, a, centre])
            target = len(faces) - 1 - level % 2
    return np.asarray(vertices), np.asarray(faces)


@pytest.mark.parametrize("closed", [True, False], ids=["closed", "open"])
def test_remove_degree3_vertices_runs_a_cascade_to_its_fixpoint(device: str, closed: bool) -> None:
    """
    Class A against ``findInnerVertsOfDegree``: a cascade leaves no interior valence-3 vertex.

    The pass loop stops as soon as a pass creates no new candidate, which the emit kernel counts
    from the rim vertices' face counts rather than by building the next pass's rings. A miscount
    toward zero stops a cascade early and leaves a valence-3 vertex MeshLib still finds, so this
    compares MeshLib's interior valence-3 mask of the *output* against the empty answer, and the
    removed count against the number of splits -- the assert that fails first when the kernel's
    count is mutated to undercount. The open arm splits faces touching the rim, so the count runs
    over boundary vertices too.

    Non-vacuity is asserted on the input: MeshLib finds exactly one valence-3 vertex per chain (the
    innermost), and one pass short of the chain depth leaves some behind.
    """
    depth = 4
    mesh_tm = tm.creation.icosphere(subdivisions=1)
    if not closed:
        mesh_tm = tm.Trimesh(
            mesh_tm.vertices, mesh_tm.faces[mesh_tm.triangles_center[:, 2] < 0.5], process=False
        )
        mesh_tm.remove_unreferenced_vertices()
    boundary_np = np.zeros(len(mesh_tm.vertices), dtype=bool)
    edges_np, counts_np = np.unique(np.sort(mesh_tm.edges, axis=1), axis=0, return_counts=True)
    boundary_np[edges_np[counts_np == 1].ravel()] = True
    on_rim = np.flatnonzero(boundary_np[mesh_tm.faces].any(axis=1))
    chains = [int(face) for face in (on_rim[::7] if not closed else range(0, 80, 9))]
    vertices_np, faces_np = _nested_face_splits(mesh_tm, chains, depth)
    n_splits = len(chains) * depth

    input_ml = numpy_to_meshlib(vertices_np, faces_np)
    input_degree3_ml = meshlib_bitset_to_numpy(
        mm.findInnerVertsOfDegree(input_ml.topology, 3), len(vertices_np)
    )
    assert int(input_degree3_ml.sum()) == len(chains)  # non-vacuity: one per chain

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.ravel().astype(np.int32), device)
    _, _, short_removed = od.repair.remove_degree3_vertices(
        vertices_wp, faces_wp, max_iter=depth - 1, return_count=True
    )
    assert short_removed < n_splits  # non-vacuity: the cascade really needs every pass

    out_vertices_wp, out_faces_wp, removed = od.repair.remove_degree3_vertices(
        vertices_wp, faces_wp, return_count=True
    )
    assert removed == n_splits
    assert out_vertices_wp.size == len(mesh_tm.vertices)
    assert out_faces_wp.size // 3 == len(mesh_tm.faces)
    output_ml = warp_to_meshlib(out_vertices_wp, out_faces_wp)
    output_degree3_ml = meshlib_bitset_to_numpy(
        mm.findInnerVertsOfDegree(output_ml.topology, 3), out_vertices_wp.size
    )
    assert not output_degree3_ml.any()
    _, _, again_removed = od.repair.remove_degree3_vertices(
        out_vertices_wp, out_faces_wp, return_count=True
    )
    assert again_removed == 0


def test_remove_degree3_vertices_orders_its_faces_when_deterministic(device: str) -> None:
    """
    Ordito against ordito: under the deterministic setting the answer is the CPU device's.

    The CPU device appends each pass's replacements in vertex order, whatever the setting. 256
    fans, three deep, are replaced side by side, so on CUDA rows taken in arrival order differ from
    that in every call, and with them the first corner and the source of what later passes replace.
    """
    depth = 3
    mesh_tm = tm.creation.icosphere(subdivisions=3)
    vertices_np, faces_np = _nested_face_splits(mesh_tm, list(range(0, 1280, 5)), depth)
    answers: list[list[np.ndarray]] = []
    for where in ("cpu", device):
        vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.ravel().astype(np.int32), where)
        new_vertices_wp, new_faces_wp, removed, provenance = od.repair.remove_degree3_vertices(
            vertices_wp, faces_wp, return_count=True, return_provenance=True
        )
        assert removed == 256 * depth
        answers.append(
            [
                new_vertices_wp.numpy(),
                new_faces_wp.numpy(),
                provenance.vertex_index.numpy(),
                provenance.face_index.numpy(),
            ]
        )
    for on_cpu_np, on_device_np in zip(*answers, strict=True):
        assert np.array_equal(on_device_np, on_cpu_np)


def test_remove_degree3_vertices_reports_provenance(device: str) -> None:
    """
    Not a library comparison: MeshLib's removal reports no provenance.

    A cascade of nested centroid splits on an icosphere is undone to the icosphere itself, so every
    output face is a replacement chained over passes or an untouched face. Each output vertex copies
    the input vertex it is, and each output face names an input face lying inside it: one that
    shares at least two of its corners. A replacement that took a face of another fan, or a chained
    one read from the wrong slot, fails that. Asking for the provenance does not change the answer.
    """
    depth = 3
    mesh_tm = tm.creation.icosphere(subdivisions=1)
    vertices_np, faces_np = _nested_face_splits(mesh_tm, list(range(0, 80, 9)), depth)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.ravel().astype(np.int32), device)

    plain = od.repair.remove_degree3_vertices(vertices_wp, faces_wp)
    new_vertices_wp, new_faces_wp, removed, provenance = od.repair.remove_degree3_vertices(
        vertices_wp, faces_wp, return_count=True, return_provenance=True
    )
    assert removed == 9 * depth  # non-vacuity: the cascade runs over several passes
    assert np.array_equal(new_vertices_wp.numpy(), plain[0].numpy())
    assert np.array_equal(new_faces_wp.numpy(), plain[1].numpy())
    assert_provenance_describes(
        provenance, vertices_wp, faces_wp, new_vertices_wp, new_faces_wp, faces_inside_sources=False
    )
    vertex_index_np = provenance.vertex_index.numpy()
    output_np = vertex_index_np[new_faces_wp.numpy().reshape(-1, 3)]
    sources_np = faces_np.reshape(-1, 3)[provenance.face_index.numpy()]
    shared = (output_np[:, :, None] == sources_np[:, None, :]).any(axis=2).sum(axis=1)
    assert (shared >= 2).all()

    _, _, unchanged = od.repair.remove_degree3_vertices(
        new_vertices_wp, new_faces_wp, return_provenance=True
    )
    assert np.array_equal(unchanged.face_index.numpy(), np.arange(new_faces_wp.size // 3))


@pytest.mark.parity("flatten_degree3_vertices", "meshlib")
def test_flatten_degree3_vertices_matches_meshlib(device: str) -> None:
    """
    Class A against ``hardSmoothTetrahedrons``: the same vertex moved to the same place.

    One candidate here, and the adjacent-candidate case is
    ``test_flatten_degree3_vertices_moves_an_independent_set``, which is Class A against the same
    filter on a tetrahedron -- so the pair agrees on both, and this fixture is not load-bearing for
    the scope of the claim.

    Both find the interior valence-3 vertices and hard-set each to the centroid of its three
    neighbours, so this is an element-wise position comparison. The fixture is an icosahedron with
    one face split and the new vertex pushed **0.3 out along that face's normal**, which is what
    gives the repair something to do: at ``bump=0.0`` the vertex is already at the centroid and both
    sides would return the input, passing vacuously.

    The invariant asserted alongside says the flattening happened and no comparison implies it: the
    moved vertex ends up **coplanar** with its three neighbours, which is the geometric claim the
    name makes. Its distance from their plane goes from 0.3 to zero.

    The control is the same mesh at ``bump=0.0``: every position comes back **identical**, so a pass
    that nudged everything a little would fail here rather than merely look close.
    """
    for bump, expect_move in ((0.3, True), (0.0, False)):
        mesh_tm = _mesh_with_a_degree3_vertex(bump)
        vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
        flattened_wp = od.repair.flatten_degree3_vertices(vertices_wp, faces_wp)

        mesh_ml = trimesh_to_meshlib(mesh_tm)
        mm.hardSmoothTetrahedrons(mesh_ml)
        flattened_ml = mn.toNumpyArray(mesh_ml.points)
        moved_ml = np.linalg.norm(flattened_ml - np.asarray(mesh_tm.vertices), axis=1) > 1e-6
        assert bool(moved_ml.any()) is expect_move  # non-vacuity for the bumped case
        assert np.allclose(flattened_wp.numpy(), flattened_ml, rtol=1e-5, atol=1e-5)

        if not expect_move:
            assert np.array_equal(flattened_wp.numpy(), vertices_wp.numpy())
            continue
        # The point of the name: the pimple's apex now lies in its neighbours' plane.
        apex = int(np.flatnonzero(moved_ml)[0])
        ring = np.unique(np.asarray(mesh_tm.faces)[(np.asarray(mesh_tm.faces) == apex).any(axis=1)])
        ring = ring[ring != apex]
        assert len(ring) == 3
        corners_np = flattened_wp.numpy()[ring]
        normal_np = np.cross(corners_np[1] - corners_np[0], corners_np[2] - corners_np[0])
        normal_np /= np.linalg.norm(normal_np)
        before = abs(float(np.dot(np.asarray(mesh_tm.vertices)[apex] - corners_np[0], normal_np)))
        after = abs(float(np.dot(flattened_wp.numpy()[apex] - corners_np[0], normal_np)))
        assert before > 0.25
        assert after < 1e-6
        assert flattened_wp.size == vertices_wp.size


def test_flatten_degree3_vertices_respects_its_region(device: str) -> None:
    """
    Not a library comparison: the axis meshlib carries as a params field and this takes directly.

    An empty region has to be the identity and an all-true one has to reproduce the default, so
    neither the mask nor its absence can be silently ignored. The wrong-length guard is in
    ``test_repair_rejects_invalid_arguments``.
    """
    mesh_tm = _mesh_with_a_degree3_vertex(0.3)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    n_vertices = vertices_wp.size
    default_np = od.repair.flatten_degree3_vertices(vertices_wp, faces_wp).numpy()
    assert not np.array_equal(default_np, vertices_wp.numpy())  # non-vacuity

    none_wp = wp.zeros(n_vertices, dtype=wp.bool, device=device)
    assert np.array_equal(
        od.repair.flatten_degree3_vertices(vertices_wp, faces_wp, none_wp).numpy(),
        vertices_wp.numpy(),
    )
    all_wp = wp.full(n_vertices, True, dtype=wp.bool, device=device)
    assert np.array_equal(
        od.repair.flatten_degree3_vertices(vertices_wp, faces_wp, all_wp).numpy(), default_np
    )


def _genus(faces_wp: wp.array[wp.int32]) -> int:
    """Genus of a closed connected surface, from its Euler characteristic."""
    return (2 - od.measures.euler_characteristic(faces_wp)) // 2


@pytest.fixture
def handles_64(device: str) -> tuple[tm.Trimesh, wp.Mesh]:
    """
    Build the benchmark's genus-64 slab: one call cuts a family of 23 loops at once.

    Local rather than shared because nothing else in ``tests/`` needs a genus this high. It is the
    input where one call cuts many vertex-disjoint loops together, so a family that bounded a piece
    of the slab between its loops would split it; the greedy basis's family here is independent,
    and the dependent case is pinned directly by
    ``test_remove_tunnels_keeps_one_of_two_parallel_loops``.
    """
    vertices_np, faces_np = BUILDERS["handles_64"]()
    mesh = tm.Trimesh(vertices_np, faces_np, process=False)
    return mesh, trimesh_to_warp(mesh, device)


def test_remove_tunnels_keeps_one_of_two_parallel_loops(torus: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: the independence rule, on the smallest dependent family there is.

    Two meridians of a torus, half a turn apart, are vertex-disjoint and each non-separating, but
    together they bound two annuli: cutting along both splits the torus in two, where cutting along
    one drops the genus by one. The cut labels must see two components, the rule must keep exactly
    one loop, and cutting along it and filling must leave a connected sphere.
    """
    mesh_tm, mesh_wp = torus
    vertices_np = np.asarray(mesh_tm.vertices)
    major_angle = np.arctan2(vertices_np[:, 1], vertices_np[:, 0])
    rings = []
    for angle in (major_angle[0], major_angle[0] + np.pi):
        ring = np.flatnonzero(np.isclose(np.cos(major_angle - angle), 1.0))
        radial = np.hypot(vertices_np[ring, 0], vertices_np[ring, 1]) - 1.0
        rings.append(ring[np.argsort(np.arctan2(vertices_np[ring, 2], radial))].astype(np.int32))
    assert len(rings[0]) == len(rings[1]) >= 3
    assert not set(rings[0].tolist()) & set(rings[1].tolist())  # disjoint, as the rule requires

    faces_wp = mesh_wp.indices
    twins_wp = od.halfedge.halfedge_twins(faces_wp, mesh_wp.points.size)
    labels_wp, sides = od.repair._cut_face_labels(faces_wp, rings, twins_wp)  # pyright: ignore[reportPrivateUsage]
    labels_np = labels_wp.numpy()
    assert np.unique(labels_np).size == 2  # non-vacuity: the pair really is dependent
    kept = od.repair._independent_loops(rings, labels_np, sides())  # pyright: ignore[reportPrivateUsage]
    assert len(kept) == 1

    cut_vertices_wp, cut_faces_wp = od.repair._cut_along_loops(  # pyright: ignore[reportPrivateUsage]
        mesh_wp.points, faces_wp, kept, twins_wp
    )
    filled_wp = od.holes.fill_min_weight(cast("wp.array[wp.vec3]", cut_vertices_wp), cut_faces_wp)
    assert _genus(filled_wp) == 0
    assert np.unique(od.adjacency.face_connected_component_labels(filled_wp).numpy()).size == 1


@pytest.mark.parity(
    "remove_tunnels",
    "trimesh",
    "open3d",
    benchmarked=False,
    reason="neither binds a tunnel eliminator, so there is no repair on either side to time -- and "
    "MeshLib, which does bind one, is a no-op on every input probed. What they contribute is the "
    "predicates the claim rests on: Trimesh.euler_number is an independent chi, so the genus "
    "drop is "
    "not measured by the code that performs it, and Open3D's is_edge_manifold / is_vertex_manifold "
    "are the two post-conditions that stop a shattering cut. All three are timed in their own "
    "groups.",
)
@pytest.mark.parametrize("mesh_name", ["torus_irregular", "genus_two", "handles_64"])
def test_remove_tunnels_drops_the_genus_by_the_count_it_reports(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A on the topology, through chi and the manifold predicates as other libraries read them.

    **No library performs this repair.** MeshLib's ``eliminateTunnels`` is the only binding and it
    is a **no-op** on every input probed -- measured on a 2 048-face torus and a genus-2 union, at
    ``maxTunnelLength`` of 4.0 and of 1e9, at ``maxIters`` 1 / 2 / 5 / 100, at all three
    ``TunnelLoopType`` values, with ``buildCoLoops`` off, and through the ``FillHoleNicelySettings``
    overload: identical face count and identical Euler characteristic every time. Its detector
    *does* fire on the same mesh (``detectTunnelFaces`` returns 128 faces, ``detectBasisTunnels``
    two loops), so this is the "a reference's zero is not always off" case, not a wiring mistake.

    So the *output* has nothing to be compared against, and the invariant carries the claim: cutting
    a surface along a non-separating cycle and sealing the two rims drops the genus by **one**, so
    chi must rise by exactly ``2 * removed``. What the invariant must not do is measure itself.
    Read only through [`euler_characteristic`][ordito.measures.euler_characteristic], the assertion
    is ordito's cut checked by ordito's chi, and this group has no other oracle at all -- so chi
    is read a second time off ``trimesh.Trimesh.euler_number``, and the manifold post-conditions off
    Open3D. Both are independent implementations of the predicates, not of the repair.

    Three more properties come with it -- the result stays connected, closed and edge-manifold --
    and together they exclude the failure this function's shape invites: a cut along loops that
    cross, which shatters the surface into pieces while every individual step still looks correct
    (measured, before the disjointness rule: four spheres from a genus-2 union, and chi 8). And
    disjointness alone is not enough: a disjoint family can be *dependent*, splitting the surface
    while chi still rises, which is what the component assert catches and why the parametrization
    carries a genus-64 input cutting 23 loops in one call.

    Open3D's ``is_watertight`` is **not** among them, and the reason is a measured convention rather
    than a defect on either side. It is the composition ``is_edge_manifold && is_vertex_manifold &&
    !is_self_intersecting``, and its last clause counts a *touching* pair as an intersection.
    Sealing two rims over their own vertices produces exactly that: on the torus, **97 of 1 054**
    output faces touch without crossing -- reported by ``findSelfCollidingTrianglesBS`` at
    ``touchIsIntersection=True`` and by pymeshfix's ``select_intersecting_triangles``, and reported
    as **0** by the same MeshLib call at ``touchIsIntersection=False`` and by
    [`face_self_intersecting_mask`][ordito.validation.face_self_intersecting_mask]. So the two
    manifold clauses are asserted directly, where the two libraries agree exactly, and the third is
    left to the group that owns it.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    genus_before = _genus(faces_wp)
    assert genus_before >= 1  # non-vacuity: there has to be a tunnel to eliminate
    assert warp_to_trimesh(vertices_wp, faces_wp).euler_number == (
        od.measures.euler_characteristic(faces_wp)
    )

    cut_vertices_wp, cut_faces_wp, removed = od.repair.remove_tunnels(vertices_wp, faces_wp, 1e9)
    assert removed >= 1
    assert od.measures.euler_characteristic(cut_faces_wp) == (
        od.measures.euler_characteristic(faces_wp) + 2 * removed
    )
    assert _genus(cut_faces_wp) == genus_before - removed
    assert od.validation.is_edge_manifold(cut_faces_wp)
    assert len(od.boundary.boundary_loops(cut_vertices_wp, cut_faces_wp)) == 0
    labels_np = od.adjacency.face_connected_component_labels(cut_faces_wp).numpy()
    assert np.unique(labels_np).size == 1
    # Every output position is an input position: the rims are filled over their own vertices.
    assert cut_vertices_wp.size >= vertices_wp.size

    # The genus drop, and the two properties that stop a shattering cut, read by other libraries.
    cut_tm = warp_to_trimesh(cut_vertices_wp, cut_faces_wp)
    assert cut_tm.euler_number == od.measures.euler_characteristic(faces_wp) + 2 * removed
    mesh_o3d = trimesh_to_open3d(cut_tm)
    assert mesh_o3d.is_edge_manifold(allow_boundary_edges=False)
    assert mesh_o3d.is_vertex_manifold()


def test_remove_tunnels_iterates_to_a_sphere(genus_two: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: see above. This pins the documented "call it again" contract.

    One call takes at most one loop per vertex-disjoint family, so a basis whose loops overlap
    needs another round. The docstring tells callers to loop until ``removed`` is ``0``, and this
    is that loop: a genus-2 union reaches genus 0, the counts summing to the genus, and the last
    call reports nothing, which is the termination proof.
    """
    _, mesh_wp = genus_two
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    rounds = 0
    total = 0
    while True:
        vertices_wp, faces_wp, removed = od.repair.remove_tunnels(vertices_wp, faces_wp, 1e9)
        if removed == 0:
            break
        rounds += 1
        total += removed
        assert rounds <= 4  # it must terminate; one round per handle at the most
    assert total == 2
    assert _genus(faces_wp) == 0
    assert od.validation.is_edge_manifold(faces_wp)


@pytest.fixture
def torus_with_thin_handles(device: str) -> tuple[tm.Trimesh, wp.Mesh]:
    """
    Build a ring torus with three identical thin handles fused onto its tube: genus 4.

    Local because it is the one input whose short loops sit far from the basis root: each handle's
    girth is ``2 * pi * 0.045``, about 0.28, against 2.51 and more for the ring's own loops, and
    three identical handles leave the greedy basis a choice of which ones to express as a
    combination.
    """
    ring = tm.creation.torus(1.0, 0.4, 96, 48)
    handles = []
    for angle in (0.3, 2.4, 4.2):
        handle = tm.creation.torus(0.22, 0.045, 48, 12)
        handle.apply_transform(tm.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        handle.apply_translation((1.0, 0.0, 0.4))  # astride the top of the tube
        handle.apply_transform(tm.transformations.rotation_matrix(angle, [0, 0, 1]))
        handles.append(handle)
    mesh = tm.boolean.union([ring, *handles])
    return mesh, trimesh_to_warp(mesh, device)


@pytest.fixture
def slab_with_nine_tunnels(device: str) -> tuple[tm.Trimesh, wp.Mesh]:
    """
    Build a 16 x 16 x 1 slab with 3 x 3 tunnels: genus 9, every short loop around a bar of it.

    The bars between neighbouring tunnels are about 6.3 round and the walls of the tunnels about
    10, so a ``max_length`` of 11 makes every handle a thin one. The bars between the outer tunnels
    and the slab's rim are thinner, 4.13 to 4.4 round along the edges: at a ``max_length`` of 5
    exactly the eight outer tunnels are thin, and the centre one, ringed by 6.3 bars, stays.
    """
    vertices_np, faces_np = handles_slab(3, cells=54)
    mesh = tm.Trimesh(vertices_np, faces_np, process=False)
    return mesh, trimesh_to_warp(mesh, device)


@pytest.mark.parametrize(
    ("mesh_name", "max_length", "genus_after"),
    [
        ("torus_with_thin_handles", 2.0, 1),
        ("slab_with_nine_tunnels", 11.0, 0),
        ("slab_with_nine_tunnels", 5.0, 1),
    ],
)
def test_remove_tunnels_cuts_every_handle_under_max_length(
    request: pytest.FixtureRequest, mesh_name: str, max_length: float, genus_after: int
) -> None:
    """
    Not a library comparison: see above. Looping to ``removed == 0`` must cut every short handle.

    ``0`` is the documented answer "no loop is short enough", so a call must not return it while a
    handle shorter than ``max_length`` remains. On the torus the three handles, 0.28 round, must all
    go and the ring's own tunnel, whose shortest loop is 2.51, must stay; on the slab every handle
    is under 11 and the result is a sphere. Each round's count must match its genus drop.

    A homology basis can carry a far handle only inside a combination of classes, and shortening
    within the class cannot undo that: before the greedy basis and the re-rooting, the torus stopped
    at genus 2 (one handle never cut at any ``max_length`` up to 2.0) and the slab at genus 6. The
    slab at 5 is the case re-rooting the basis still missed (it stopped at genus 2, one rim bar of
    4.13 uncut), which the search through every basis vertex closes.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    genus = _genus(faces_wp)
    assert genus > genus_after  # non-vacuity: there are handles to cut
    removed = -1
    for _ in range(genus + 1):
        vertices_wp, faces_wp, removed = od.repair.remove_tunnels(vertices_wp, faces_wp, max_length)
        assert _genus(faces_wp) == genus - removed
        genus -= removed
        if removed == 0:
            break
    assert removed == 0
    assert genus == genus_after
    assert od.validation.is_edge_manifold(faces_wp)
    labels_np = od.adjacency.face_connected_component_labels(faces_wp).numpy()
    assert np.unique(labels_np).size == 1


def test_remove_tunnels_cuts_nothing_just_under_the_thinnest_bar(
    slab_with_nine_tunnels: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: the search through every basis vertex cuts nothing over the bound.

    At 4.0 every loop of the slab is longer -- its thinnest rim bar is 4.13 round along the edges
    and every shortened basis loop is longer still -- so the call takes the complete search and
    must return the input unchanged. At 4.2 the same search must find a rim bar, the non-vacuity
    half: the bound, not the search, is what stops the first call.
    """
    _, mesh_wp = slab_with_nine_tunnels
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    kept_vertices_wp, kept_faces_wp, removed = od.repair.remove_tunnels(vertices_wp, faces_wp, 4.0)
    assert removed == 0
    assert np.array_equal(kept_faces_wp.numpy(), faces_wp.numpy())
    assert np.array_equal(kept_vertices_wp.numpy(), vertices_wp.numpy())
    _, cut_faces_wp, removed = od.repair.remove_tunnels(vertices_wp, faces_wp, 4.2)
    assert removed >= 1
    assert _genus(cut_faces_wp) == _genus(faces_wp) - removed


def test_remove_tunnels_leaves_a_long_tunnel_and_a_sphere_alone(
    torus_irregular: tuple[tm.Trimesh, wp.Mesh], sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Not a library comparison: see above. The two do-nothing branches, which are the safety claim.

    ``max_length`` below the tunnel's own girth must leave the mesh **identical**, not merely
    equivalent -- that is what makes the function safe to run on a mesh whose genus is intended. And
    a genus-0 input has no basis at all, so it returns before cutting anything.
    """
    _, torus_wp = torus_irregular
    kept_vertices_wp, kept_faces_wp, removed = od.repair.remove_tunnels(
        torus_wp.points, torus_wp.indices, 0.5
    )
    assert removed == 0
    assert np.array_equal(kept_faces_wp.numpy(), torus_wp.indices.numpy())
    assert np.array_equal(kept_vertices_wp.numpy(), torus_wp.points.numpy())

    _, sphere_wp = sphere_irregular
    assert _genus(sphere_wp.indices) == 0
    _, sphere_faces_wp, sphere_removed = od.repair.remove_tunnels(
        sphere_wp.points, sphere_wp.indices, 1e9
    )
    assert sphere_removed == 0
    assert np.array_equal(sphere_faces_wp.numpy(), sphere_wp.indices.numpy())


@pytest.mark.parametrize(
    ("mesh_kind", "threshold"),
    [
        ("t_vertex_patch", 40.0),
        ("clean_icosphere", 40.0),
        ("saddle_graded", 40.0),
        ("saddle_graded", 20.0),
        ("torus_irregular", 40.0),
    ],
)
@pytest.mark.parity("flip_t_vertices", "pymeshlab")
def test_remove_t_vertices_matches_pymeshlab(
    request: pytest.FixtureRequest,
    device: str,
    mesh_kind: str,
    threshold: float,
    t_vertex_patch: tuple[np.ndarray, np.ndarray],
) -> None:
    """
    Class A (``od.equality.faces_equal``): MeshLab's ``Edge Flip`` picks the identical flips.

    ``meshing_remove_t_vertices`` rewrites the topology in place rather than returning a face
    buffer, so ``face_matrix()`` is read back and compared up to face order and rotation (neither
    library defines a face or corner order, and a rotation keeps a face's orientation, so a flip
    that came back wound the wrong way still compares unequal). ``method="Edge Flip"`` selects the
    flip-only mode -- its other modes split edges and would change the vertex count -- and
    ``repeat=True`` is MeshLab's own iterate-to-convergence, which is what ordito's ``max_iter``
    passes are. Both are what the benchmark passes.

    Two-sided by construction, so neither answer can be reached by a constant: on the T-vertex patch
    both flip the sliver and land on the same 6 faces, **different from the input's 6**; on a clean
    icosphere neither touches anything. Vertex counts are unchanged on both sides in both cases,
    which is the check that MeshLab really took the flip path and not a split. On the icosphere no
    triangle is anywhere near the threshold, and ordito's face buffer must come back byte for byte.

    The rule is MeshLab's documented one: "flipping the opposite edge on the degenerate face if
    the triangulation quality improves", with ``threshold`` a longest edge over the height onto it
    (probed on single slivers: MeshLab flips exactly while that ratio reaches the threshold, at
    base/height 40, 20 and 100, whose ``aspect_ratio`` is 200.6, 50.6 and 1 050.8). The hard
    fixtures then agree face for face: the saddle's graded rows of needles (the same **128** faces
    at both thresholds) and ``torus_irregular`` at 40 (16). Where slivers neighbour each other the
    order still shows (faces differing between them, both devices): 4 and 36 on
    ``sphere_irregular`` at 40 and 20, 6 on the torus at 20. The sphere's 4 are two MeshLab flips
    of non-convex quads, which ordito's convexity guard refuses (they fold it to a 178.3 degree
    dihedral, 169.0 without them); the rest is order, and a serial ascending-face sweep of the same
    rule does no better (32 on the sphere at 20). Under the previous rule (``aspect_ratio``, any
    sliver edge) the differences were 172 / 234 / 130 / 196 / 128 / 0.
    """
    if mesh_kind == "torus_irregular":
        torus_tm, _torus_wp = request.getfixturevalue("torus_irregular")
        vertices_np, faces_np = np.asarray(torus_tm.vertices), np.asarray(torus_tm.faces)
        expect_change = True
    elif mesh_kind == "t_vertex_patch":
        vertices_np, faces_np = t_vertex_patch
        expect_change = True
    elif mesh_kind == "saddle_graded":
        saddle_tm, _saddle_wp = request.getfixturevalue("saddle_graded")
        vertices_np, faces_np = np.asarray(saddle_tm.vertices), np.asarray(saddle_tm.faces)
        expect_change = True
    else:
        sphere_tm = tm.creation.icosphere(subdivisions=3)
        vertices_np, faces_np = np.asarray(sphere_tm.vertices), np.asarray(sphere_tm.faces)
        expect_change = False
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)

    meshset_pml = trimesh_to_pymeshlab(tm.Trimesh(vertices_np, faces_np, process=False))
    meshset_pml.meshing_remove_t_vertices(method="Edge Flip", threshold=threshold, repeat=True)
    assert meshset_pml.current_mesh().vertex_number() == vertices_np.shape[0]
    faces_pml = np.asarray(meshset_pml.current_mesh().face_matrix())

    flipped_wp = od.repair.flip_t_vertices(vertices_wp, faces_wp, threshold=threshold)
    assert od.validation.is_winding_consistent(flipped_wp)
    flipped_np = flipped_wp.numpy()

    _, faces_pml_wp = numpy_to_warp(vertices_np, faces_pml, device)
    assert od.equality.faces_equal(flipped_wp, faces_pml_wp)
    assert (not od.equality.faces_equal(flipped_wp, faces_wp)) is expect_change
    if not expect_change:
        # Not just the same set: a clean mesh comes back as the identical buffer.
        assert np.array_equal(flipped_np, faces_wp.numpy())


# ---------------------------------------------------------------------------
# empty mesh is a no-op, across every repair operator
# ---------------------------------------------------------------------------

# (name, callable) pairs; each callable takes (vertices, faces) and returns the tuple of arrays
# the wrapper produces, normalized to a tuple even where the wrapper returns a single array.
_EMPTY_MESH_REPAIR_CASES = [
    ("make_solid", lambda v, f: od.repair.make_solid(v, f)),
    ("reverse_winding", lambda v, f: (od.repair.reverse_winding(f),)),
    ("make_winding_consistent", lambda v, f: (od.repair.make_winding_consistent(f),)),
    ("make_volume", lambda v, f: (od.repair.make_volume(v, f),)),
    ("make_normals_outward", lambda v, f: (od.repair.make_normals_outward(v, f),)),
    ("split_non_manifold_vertices", lambda v, f: od.repair.split_non_manifold_vertices(v, f)),
    ("collapse_small_triangles", lambda v, f: od.repair.collapse_small_triangles(v, f)),
    ("remove_folded_faces", lambda v, f: od.repair.remove_folded_faces(v, f)),
    ("flip_t_vertices", lambda v, f: (od.repair.flip_t_vertices(v, f),)),
    (
        "remove_unreferenced_vertices_provenance",
        lambda v, f: _provenance_arrays(
            od.repair.remove_unreferenced_vertices(v, f, return_provenance=True)
        ),
    ),
    (
        "remove_duplicated_vertices",
        lambda v, f: od.repair.remove_duplicated_vertices(v, f, epsilon=1e-6),
    ),
    ("duplicate_vertex_inverse", lambda v, _f: (od.repair.duplicate_vertex_inverse(v, 1e-6),)),
    (
        "split_vertices_by_corner_values",
        lambda v, f: od.repair.split_vertices_by_corner_values(
            v, f, warp_empty(0, wp.float32, f.device)
        ),
    ),
    ("resolve_duplicated_faces", lambda _v, f: od.repair.resolve_duplicated_faces(f)),
    ("remove_degenerate_faces", lambda v, f: od.repair.remove_degenerate_faces(v, f)),
    (
        "remove_degenerate_faces_provenance",
        lambda v, f: _provenance_arrays(
            od.repair.remove_degenerate_faces(v, f, return_provenance=True)
        ),
    ),
    (
        "remove_non_manifold_faces_meshlab",
        lambda v, f: od.repair.remove_non_manifold_faces(v, f, method="meshlab"),
    ),
    (
        "remove_degenerate_and_non_manifold_faces_provenance",
        lambda v, f: _provenance_arrays(
            od.repair.remove_degenerate_and_non_manifold_faces(v, f, return_provenance=True)
        ),
    ),
    (
        "remove_small_components_provenance",
        lambda v, f: _provenance_arrays(
            od.repair.remove_small_components(v, f, keep_largest=True, return_provenance=True)
        ),
    ),
    (
        "split_non_manifold_vertices_provenance",
        lambda v, f: _provenance_arrays(
            od.repair.split_non_manifold_vertices(v, f, return_provenance=True)
        ),
    ),
    ("fix_degeneracies", lambda v, f: od.repair.fix_degeneracies(v, f, 0.0)),
    ("fix_self_intersections", lambda v, f: od.repair.fix_self_intersections(v, f)),
    ("straighten_boundary", lambda v, f: (od.repair.straighten_boundary(v, f),)),
    ("flatten_degree3_vertices", lambda v, f: (od.repair.flatten_degree3_vertices(v, f),)),
]


def _provenance_arrays(result: tuple[object, ...]) -> tuple[wp.array[object], ...]:
    """Return a repair's arrays, then its provenance's two index maps in place of the record."""
    *arrays, provenance = result
    assert isinstance(provenance, od.interpolation.Provenance)
    return (
        *cast("list[wp.array[object]]", arrays),
        cast("wp.array[object]", provenance.vertex_index),
        cast("wp.array[object]", provenance.face_index),
    )


@pytest.mark.parametrize(
    "repair_fn",
    [case[1] for case in _EMPTY_MESH_REPAIR_CASES],
    ids=[case[0] for case in _EMPTY_MESH_REPAIR_CASES],
)
def test_repair_empty_mesh_is_a_noop(
    device: str,
    repair_fn: Callable[[wp.array[wp.vec3], wp.array[wp.int32]], tuple[wp.array[object], ...]],
) -> None:
    """
    Not a library comparison: every repair operator returns an all-empty result on an empty mesh.

    No reference is consulted here -- the claim is only that the shape stays ``(0,)`` through
    every array a repair function returns, rather than raising.
    """
    vertices_wp = warp_empty(0, wp.vec3, device)
    faces_wp = warp_empty(0, wp.int32, device)
    for result_wp in repair_fn(vertices_wp, faces_wp):
        assert result_wp.size == 0


# ---------------------------------------------------------------------------
# a clean mesh is a no-op, across the repairs that remove or rewind faces
# ---------------------------------------------------------------------------

# (name, callable) pairs; each callable takes (vertices, faces) and returns (vertices, faces), the
# input vertices standing in where the wrapper returns faces only.
_CLEAN_MESH_REPAIR_CASES = [
    ("make_winding_consistent", lambda v, f: (v, od.repair.make_winding_consistent(f))),
    ("make_volume", lambda v, f: (v, od.repair.make_volume(v, f))),
    ("remove_non_manifold_faces", lambda v, f: od.repair.remove_non_manifold_faces(v, f)),
    ("remove_degenerate_faces", lambda v, f: od.repair.remove_degenerate_faces(v, f)),
    (
        "collapse_small_triangles",
        lambda v, f: od.repair.collapse_small_triangles(v, f, epsilon=1e-9),
    ),
    # The local method's loop reads its own detector to decide whether to run at all, so a clean
    # mesh must come back as it was rather than through one round of cut-and-refill.
    ("fix_self_intersections", lambda v, f: od.repair.fix_self_intersections(v, f)),
    # Not ``remove_folded_faces``: ``sphere_irregular`` has one genuine fold (a 163.9-degree
    # dihedral at its sharpest spike, past the 160-degree default), so it is not a clean input for
    # that predicate; ``test_remove_folded_faces_drops_exactly_the_folded_pairs`` holds it to the
    # exact set instead.
    (
        "remove_degenerate_and_non_manifold_faces_provenance",
        lambda v, f: od.repair.remove_degenerate_and_non_manifold_faces(
            v, f, return_provenance=True
        )[:2],
    ),
    # ``max_iter=0`` runs no manifold pass at all.
    (
        "remove_degenerate_and_non_manifold_faces_no_pass",
        lambda v, f: od.repair.remove_degenerate_and_non_manifold_faces(v, f, max_iter=0),
    ),
    (
        "straighten_boundary_no_pass",
        lambda v, f: (v, od.repair.straighten_boundary(v, f, iterations=0)),
    ),
    (
        "flatten_degree3_vertices_no_pass",
        lambda v, f: (od.repair.flatten_degree3_vertices(v, f, max_iter=0), f),
    ),
]


@pytest.mark.parametrize(
    "repair_fn",
    [case[1] for case in _CLEAN_MESH_REPAIR_CASES],
    ids=[case[0] for case in _CLEAN_MESH_REPAIR_CASES],
)
def test_repair_clean_mesh_is_a_noop(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
    repair_fn: Callable[
        [wp.array[wp.vec3], wp.array[wp.int32]], tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    ],
) -> None:
    """
    Not a library comparison: a clean mesh comes back with the same faces and vertices.

    The icosahedron is consistently wound, outward, manifold and well shaped. This is the no-op
    direction, which a threshold that is slightly too aggressive fails while still passing every
    test that feeds it a genuinely defective face. ``collapse_small_triangles`` has no reference at
    all here -- it is unbound in the igl wheel -- so the numpy oracle covers its
    collapsing case and this its identity. ``remove_non_manifold_faces`` also hands back the
    caller's own vertex buffer, since nothing was rebuilt.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = repair_fn(mesh_wp.points, mesh_wp.indices)
    assert np.array_equal(faces_wp.numpy().reshape(-1, 3), mesh_tm.faces)
    assert np.allclose(vertices_wp.numpy(), mesh_wp.points.numpy(), rtol=1e-6, atol=1e-6)
    if repair_fn is _CLEAN_MESH_REPAIR_CASES[2][1]:
        assert vertices_wp.ptr == mesh_wp.points.ptr


# ---------------------------------------------------------------------------
# the documented argument guards
# ---------------------------------------------------------------------------

_INVALID_ARGUMENT_CASES = [
    (
        "make_solid_max_iter",
        lambda v, f: od.repair.make_solid(v, f, max_iter=-1),
        "must be non-negative",
    ),
    (
        "make_solid_inner_iter",
        lambda v, f: od.repair.make_solid(v, f, inner_iter=-1),
        "must be non-negative",
    ),
    ("components_none", lambda v, f: od.repair.remove_small_components(v, f), "exactly one"),
    (
        "components_two",
        lambda v, f: od.repair.remove_small_components(v, f, keep_largest=True, min_faces=3),
        "exactly one",
    ),
    (
        "components_two_mins",
        lambda v, f: od.repair.remove_small_components(v, f, min_area=1.0, min_diameter=1.0),
        "exactly one",
    ),
    (
        "fix_degeneracies_deviation",
        lambda v, f: od.repair.fix_degeneracies(v, f, -1.0),
        "max_deviation must be non-negative",
    ),
    (
        "fix_degeneracies_tiny_edge",
        lambda v, f: od.repair.fix_degeneracies(v, f, 0.0, tiny_edge_length=-1.0),
        "tiny_edge_length must be non-negative",
    ),
    (
        "fix_degeneracies_aspect",
        lambda v, f: od.repair.fix_degeneracies(v, f, 0.0, critical_aspect_ratio=0.5),
        "critical_aspect_ratio must be at least 1",
    ),
    (
        "fix_degeneracies_rings",
        lambda v, f: od.repair.fix_degeneracies(v, f, 0.0, region_rings=-1),
        "region_rings must be non-negative",
    ),
    (
        "fix_degeneracies_angle",
        lambda v, f: od.repair.fix_degeneracies(v, f, 0.0, max_angle_change=200.0),
        r"max_angle_change must be in \[0, 180\]",
    ),
    (
        "remove_non_manifold_faces_method",
        lambda v, f: od.repair.remove_non_manifold_faces(v, f, method="smallest"),  # pyright: ignore[reportArgumentType]
        "'all' or 'meshlab'",
    ),
    (
        "resolve_duplicated_faces_method",
        lambda _v, f: od.repair.resolve_duplicated_faces(f, method="nope"),  # pyright: ignore[reportArgumentType]
        "method must be 'cancel', 'igl', 'open3d' or 'meshlab'",
    ),
    (
        "straighten_boundary_iterations",
        lambda v, f: od.repair.straighten_boundary(v, f, iterations=-1),
        "iterations must be non-negative",
    ),
    (
        "remove_degree3_vertices_max_iter",
        lambda v, f: od.repair.remove_degree3_vertices(v, f, max_iter=-1),
        "max_iter must be non-negative",
    ),
    (
        "flatten_degree3_vertices_max_iter",
        lambda v, f: od.repair.flatten_degree3_vertices(v, f, max_iter=-1),
        "max_iter must be non-negative",
    ),
    (
        "flatten_degree3_vertices_region",
        lambda v, f: od.repair.flatten_degree3_vertices(
            v, f, wp.zeros(3, dtype=wp.bool, device=v.device)
        ),
        "region must be a length-",
    ),
    # Both ends of ``(0, 180]`` are refused.
    (
        "remove_folded_faces_angle_zero",
        lambda v, f: od.repair.remove_folded_faces(v, f, angle=0.0),
        "angle must be in",
    ),
    (
        "remove_folded_faces_angle_reflex",
        lambda v, f: od.repair.remove_folded_faces(v, f, angle=180.5),
        "angle must be in",
    ),
    (
        "fix_self_intersections_method",
        lambda v, f: od.repair.fix_self_intersections(v, f, method="nonsense"),  # pyright: ignore[reportArgumentType]
        "method must be",
    ),
    (
        "fix_self_intersections_max_expand",
        lambda v, f: od.repair.fix_self_intersections(v, f, max_expand=-1),
        "max_expand",
    ),
    (
        "fix_self_intersections_max_iter",
        lambda v, f: od.repair.fix_self_intersections(v, f, max_iter=0),
        "max_iter",
    ),
    (
        "flip_t_vertices_threshold",
        lambda v, f: od.repair.flip_t_vertices(v, f, threshold=0.0),
        "aspect_threshold must be positive",
    ),
    (
        "remove_tunnels_max_length",
        lambda v, f: od.repair.remove_tunnels(v, f, -1.0),
        "max_length must be non-negative",
    ),
]


@pytest.mark.parametrize(
    ("repair_fn", "match"),
    [(case[1], case[2]) for case in _INVALID_ARGUMENT_CASES],
    ids=[case[0] for case in _INVALID_ARGUMENT_CASES],
)
def test_repair_rejects_invalid_arguments(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
    repair_fn: Callable[[wp.array[wp.vec3], wp.array[wp.int32]], object],
    match: str,
) -> None:
    """Not a library comparison: each documented ``ValueError``, raised before any work."""
    _mesh_tm, mesh_wp = sphere_irregular
    with pytest.raises(ValueError, match=match):
        repair_fn(mesh_wp.points, mesh_wp.indices)
