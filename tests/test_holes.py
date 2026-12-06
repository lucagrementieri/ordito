"""Regression tests for ``ordito.holes``."""

from __future__ import annotations

import collections
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast

import numpy as np
import open3d as o3d
import pytest
import trimesh as tm
import trimesh.repair as tm_repair
import warp as wp
from meshlib import mrmeshnumpy as mn
from meshlib import mrmeshpy as mm

import ordito as od
import ordito.typing as odt
from ordito import _serial_mesh
from ordito.holes import _non_increasing_indices  # pyright: ignore[reportPrivateUsage]
from ordito.kernels import holes as kernel_holes
from tests.comparisons import (
    assert_provenance_describes,
    boundary_loop_sizes,
    hausdorff_surface_two_sided,
    lexsort_rows,
    same_partition,
)
from tests.conftest import (
    BOUNDARY_MESHES,
    OPEN_MESHES,
    open_cylinder_arrays,
    touching_holes_grid_arrays,
)
from tests.conversions import (
    float32_trimesh,
    meshlib_bitset_to_numpy,
    meshlib_to_trimesh,
    numpy_to_meshlib,
    numpy_to_meshlib_bitset,
    numpy_to_warp,
    pymeshfix_to_numpy,
    trimesh_to_meshlib,
    trimesh_to_open3d,
    trimesh_to_pymeshfix,
    trimesh_to_pymeshlab,
    warp_empty,
    warp_to_trimesh,
)

# Not ``conftest.OPEN_MESHES``: the open fixtures whose rims are *planar*. Two comparisons below
# rest on a planar rim -- every triangulation of it covers the same region and seals the same
# volume -- and ``saddle_graded``'s one rim is a saddle-shaped space curve, so neither identity
# holds there (and MeshLab's ``meshing_close_holes`` leaves 8 of its edges open). Nor does the
# optimality claim against Open3D: its fill of that rim reuses the two mesh edges that close the
# grid's ear corners, a non-manifold fill ``resolve_multiple_edges`` forbids, so it scores below
# ordito's (759 617 against 769 927); without that rule ordito's DP reaches 759 151.
_PLANAR_RIM_MESHES = ["sphere_irregular_cap", "sphere_irregular_band"]

if TYPE_CHECKING:
    from typing_extensions import Buffer


# Open-surface fixtures that actually have a boundary to fill.
def _fillable_loops(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32]
) -> list[wp.array[wp.int32]]:
    return [loop for loop in od.boundary.boundary_loops(vertices, faces) if loop.size >= 3]


def _loop_sizes_of(vertices: wp.array[wp.vec3], faces: wp.array[wp.int32]) -> list[int]:
    return [loop.size for loop in _fillable_loops(vertices, faces)]


def _loop_perimeters_of(vertices: wp.array[wp.vec3], faces: wp.array[wp.int32]) -> list[float]:
    return [
        od.polyline.polyline_length(od.array.gather(vertices, loop), closed=True)
        for loop in _fillable_loops(vertices, faces)
    ]


def _loop_sizes(mesh_wp: wp.Mesh) -> list[int]:
    return _loop_sizes_of(mesh_wp.points, mesh_wp.indices)


@pytest.mark.parametrize("mesh_name", _PLANAR_RIM_MESHES)
@pytest.mark.parity(
    "fill_fan",
    "meshlib",
    benchmarked=False,
    reason="MeshLib has no fan fill. fillHoleTrivially adds an apex vertex, which makes it "
    "fill_cone's operation and it is timed in that group -- a row here would price a cone under "
    "the fan's name and buy an extra vertex per loop that the fan does not pay for.",
)
def test_fill_fan_covers_the_same_rim_as_meshlib(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class C (two derived quantities): the same rims triangulated two ways span the same surface.

    MeshLib has no fan: ``fillHoleTrivially`` puts a new vertex at the rim's centroid and fans from
    *that*, which is [`fill_cone`][ordito.holes.fill_cone]'s operation and is compared to it
    element-wise one test below. So the claim available for the fan is what every triangulation of
    one rim shares: the caps' **vector area** (half the loop integral of ``x x dx``, the same for
    any triangulation, overlapping or not) and, the rims being planar, the enclosed **volume**. Not
    the unsigned area: a fan from one vertex of a non-convex rim overlaps itself, which
    ``fill_fan`` documents, so on ``sphere_irregular_cap``'s star-shaped rim it covers 9.10 where
    the polygon is 8.09 (MeshLib's centroid cone, the rim being star-shaped about it, covers exactly
    8.09); for the same reason the fan is sealed (closed and edge-manifold) but self-intersecting,
    so not ``is_watertight`` in Open3D's sense.

    Measured, the cap vector areas agree to 1.6e-16 relative and the volumes to 1.7e-08 (the
    residual is MeshLib's float32 storage); dropping one cap triangle moves the vector area by at
    least 2.6e-07 relative, 260x the bound asserted below. What it excludes is a fan that skips a
    rim vertex, emits a triangle twice, winds one backwards or walks the loop out of order. What it
    cannot see is *which* triangulation was chosen, which is what the count assertions are for.

    Not a library comparison, the count half: a fan over a ``B``-vertex loop is ``B - 2`` triangles
    and adds no vertices -- arithmetic, not another implementation -- cross-checked against the
    count ``trimesh.repair.fill_holes(use_fan=True)`` adds. The input is asserted to have open
    edges first, so the sealing claim cannot pass on a mesh that was already closed.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = mesh_wp.points.size
    loop_sizes = _loop_sizes(mesh_wp)

    assert not od.validation.is_edge_manifold(mesh_wp.indices, allow_boundary_edges=False)
    fan_faces_wp = od.holes.fill_fan(mesh_wp.points, mesh_wp.indices)
    fan_tm = warp_to_trimesh(mesh_wp.points, fan_faces_wp)

    assert od.validation.is_edge_manifold(fan_faces_wp, allow_boundary_edges=False)
    assert od.validation.is_winding_consistent(fan_faces_wp)
    n_new_faces = (fan_faces_wp.size - mesh_wp.indices.size) // 3
    assert n_new_faces == sum(size - 2 for size in loop_sizes)
    fan_ref_tm = mesh_tm.copy()
    tm_repair.fill_holes(fan_ref_tm, use_fan=True)
    assert n_new_faces == len(fan_ref_tm.faces) - len(mesh_tm.faces)

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    apex_ids_ml = [
        mm.fillHoleTrivially(mesh_ml, edge_ml).get()
        for edge_ml in mesh_ml.topology.findHoleRepresentiveEdges()
    ]
    mesh_ml.pack()  # mandatory before reading topology back
    cone_ref_tm = tm.Trimesh(
        mn.getNumpyVerts(mesh_ml), mn.getNumpyFaces(mesh_ml.topology), process=False
    )

    # Non-vacuity: MeshLib filled every rim, and both closures are real surfaces.
    assert len(apex_ids_ml) == len(loop_sizes) > 0
    assert fan_tm.is_watertight
    assert cone_ref_tm.is_watertight
    assert fan_tm.area > 1.0

    # One apex and two extra triangles per loop, on MeshLib's side only.
    assert len(cone_ref_tm.vertices) == n_vertices + len(loop_sizes)
    assert len(cone_ref_tm.faces) == len(fan_tm.faces) + 2 * len(loop_sizes)

    # The fan appends its caps after the input faces; MeshLib's caps are the faces at its apexes.
    assert np.array_equal(fan_tm.faces[: len(mesh_tm.faces)], mesh_tm.faces)
    cap_area = _vector_area(fan_tm.vertices, fan_tm.faces[len(mesh_tm.faces) :])
    cap_area_ml = _vector_area(
        cone_ref_tm.vertices, cone_ref_tm.faces[(cone_ref_tm.faces >= n_vertices).any(axis=1)]
    )
    assert np.linalg.norm(cap_area_ml) > 0.1
    assert np.linalg.norm(cap_area - cap_area_ml) < 1e-9 * np.linalg.norm(cap_area_ml)
    assert np.isclose(fan_tm.volume, cone_ref_tm.volume, rtol=1e-7, atol=1e-9)


def _vector_area(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Sum of the faces' area vectors: half the loop integral of ``x x dx`` round their boundary."""
    corners = np.asarray(vertices, dtype=np.float64)[faces]
    return 0.5 * np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]).sum(axis=0)


@pytest.mark.parametrize("mesh_name", [*OPEN_MESHES, "sphere_irregular_band"])
@pytest.mark.parity("fill_cone", "meshlib")
def test_fill_cone_matches_meshlib(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: ``fillHoleTrivially`` is the same cone -- same apex, same triangles, same winding.

    MeshLib's name says "trivially" where ordito's says "cone", but the operation is identical:
    one new vertex at the rim's centroid and one triangle per boundary edge. It returns the apex's
    ``VertId`` and writes the new faces into an optional ``FaceBitSet``, so both halves of the
    answer are directly readable rather than inferred from a count.

    Two conventions are named rather than assumed. The apex is compared at ``1e-6`` because
    MeshLib stores float32 and reads back float64, the same floor ordito's own buffer sets
    (measured 1.19e-07 here). And the triangles are compared with
    [`faces_equal`][ordito.equality.faces_equal], which ignores face order and the starting
    corner -- the two libraries pick different *starting corners* but the same orientation, and
    rotation cannot hide a flip, so the winding stays under test.

    MeshLib fills one hole per call, so a multi-rim fixture is looped on that side;
    ``sphere_irregular_band`` exercises that with two rims, which is what makes the loop
    non-vacuous.

    Not a library comparison, the structural half: the result is closed and consistently wound,
    adds one apex and ``B`` triangles per loop, references only valid vertices, and puts each apex
    at the mean of its rim's vertices (at ``1e-4``). "Closed" is trimesh's topological
    ``is_watertight``, as in [`test_fill_min_weight_matches_meshlib`]: ordito's own
    ``is_watertight`` adds a self-intersection test, and a cone over a non-planar rim may
    legitimately cut the surface -- on ``saddle_graded`` the rim's centroid is 0.06 above the
    saddle point, and 72 of the 268 cap triangles pass through the saddle.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = mesh_wp.points.size
    n_faces = mesh_wp.indices.size
    loop_sizes = _loop_sizes(mesh_wp)
    rim_centroids_np = np.array(
        [
            mesh_wp.points.numpy()[loop_wp.numpy()].mean(axis=0)
            for loop_wp in _fillable_loops(mesh_wp.points, mesh_wp.indices)
        ]
    )

    new_vertices_wp, filled_faces_wp = od.holes.fill_cone(mesh_wp.points, mesh_wp.indices)

    assert warp_to_trimesh(new_vertices_wp, filled_faces_wp).is_watertight
    assert od.validation.is_edge_manifold(filled_faces_wp, allow_boundary_edges=False)
    assert od.validation.is_winding_consistent(filled_faces_wp)
    assert new_vertices_wp.size == n_vertices + len(loop_sizes)
    assert (filled_faces_wp.size - n_faces) // 3 == sum(loop_sizes)
    filled_np = filled_faces_wp.numpy()
    assert filled_np.min() >= 0
    assert filled_np.max() < new_vertices_wp.size
    assert np.allclose(
        np.sort(new_vertices_wp.numpy()[n_vertices:], axis=0),
        np.sort(rim_centroids_np, axis=0),
        rtol=1e-4,
        atol=1e-4,
    )

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    new_faces_ml = mm.FaceBitSet()
    apex_ids_ml = [
        mm.fillHoleTrivially(mesh_ml, edge_ml, new_faces_ml).get()
        for edge_ml in mesh_ml.topology.findHoleRepresentiveEdges()
    ]
    faces_ml = mn.getNumpyFaces(mesh_ml.topology)[np.flatnonzero(mn.getNumpyBitSet(new_faces_ml))]

    # Non-vacuity, and the fixture check: a rim-less input would make every assert below trivial.
    assert len(apex_ids_ml) == new_vertices_wp.size - n_vertices > 0
    assert np.allclose(
        np.sort(mn.getNumpyVerts(mesh_ml)[apex_ids_ml], axis=0),
        np.sort(new_vertices_wp.numpy()[n_vertices:], axis=0),
        rtol=1e-6,
        atol=1e-6,
    )
    assert od.equality.faces_equal(
        odt.as_dense(filled_faces_wp[n_faces:]),
        wp.array(faces_ml.ravel().astype(np.int32), dtype=wp.int32, device=mesh_wp.device),
    )


@pytest.mark.parametrize("mesh_name", BOUNDARY_MESHES)
def test_fill_fan_and_cone_mates_change_no_answer(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: ``mates=`` only spares the boundary walk its halfedge pairing.

    Both fills, given the faces' own ``halfedge_mates``, must return what they return without them,
    bit for bit; every fixture has a rim, so the fills (where the mates are read) do run.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    mates_wp = od.halfedge.halfedge_mates(faces_wp, vertices_wp.size)

    fan_wp = od.holes.fill_fan(vertices_wp, faces_wp)
    assert fan_wp.size > faces_wp.size
    assert np.array_equal(
        od.holes.fill_fan(vertices_wp, faces_wp, mates=mates_wp).numpy(), fan_wp.numpy()
    )
    cone_vertices_wp, cone_faces_wp = od.holes.fill_cone(vertices_wp, faces_wp)
    given_vertices_wp, given_faces_wp = od.holes.fill_cone(vertices_wp, faces_wp, mates=mates_wp)
    assert np.array_equal(given_vertices_wp.numpy(), cone_vertices_wp.numpy())
    assert np.array_equal(given_faces_wp.numpy(), cone_faces_wp.numpy())


@pytest.mark.parametrize("mesh_name", BOUNDARY_MESHES)
def test_fill_fan_and_cone_report_provenance(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Not a library comparison: no reference reports where a fill's elements came from.

    Each provenance must describe the filled mesh: every input vertex and face is its own source
    and every fill triangle has none. The cone's centroids carry an operator row averaging their
    rim, so the input positions carried through it are the output's, apexes included; a provenance
    that copied the apex from a rim vertex fails there. The answer asked with a provenance is the
    one asked without, bit for bit.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    n_faces = faces_wp.size // 3

    fan_wp, fan = od.holes.fill_fan(vertices_wp, faces_wp, return_provenance=True)
    assert np.array_equal(fan_wp.numpy(), od.holes.fill_fan(vertices_wp, faces_wp).numpy())
    assert fan_wp.size > faces_wp.size  # non-vacuity: every fixture has a rim to fill
    assert_provenance_describes(fan, vertices_wp, faces_wp, vertices_wp, fan_wp, sourceless=True)
    assert np.array_equal(fan.face_index.numpy()[n_faces:], np.full(fan_wp.size // 3 - n_faces, -1))

    cone_vertices_wp, cone_faces_wp, cone = od.holes.fill_cone(
        vertices_wp, faces_wp, return_provenance=True
    )
    plain_vertices_wp, plain_faces_wp = od.holes.fill_cone(vertices_wp, faces_wp)
    assert np.array_equal(cone_vertices_wp.numpy(), plain_vertices_wp.numpy())
    assert np.array_equal(cone_faces_wp.numpy(), plain_faces_wp.numpy())
    assert cone_vertices_wp.size > vertices_wp.size
    assert cone.vertex_operator is not None
    assert_provenance_describes(
        cone, vertices_wp, faces_wp, cone_vertices_wp, cone_faces_wp, sourceless=True
    )
    assert (cone.vertex_index.numpy() >= 0).all()  # every apex has its rim as a source


@pytest.mark.parametrize("method", ["fill_fan", "fill_cone", "fill_min_weight"])
def test_fill_preserve_largest(
    sphere_irregular_band: tuple[tm.Trimesh, wp.Mesh], method: str
) -> None:
    """
    Not a library comparison: ``preserve_largest_hole`` leaves exactly the longest rim open.

    The preserved loop is the one with the greatest *perimeter*, not the most vertices; every other
    hole is filled with the method's own count (``B - 2`` triangles for a fan or the min-weight
    DP, ``B`` triangles and one apex for a cone), and the one remaining rim has the preserved
    loop's perimeter.
    """
    _, mesh_wp = sphere_irregular_band
    loop_sizes = _loop_sizes(mesh_wp)
    perimeters = _loop_perimeters_of(mesh_wp.points, mesh_wp.indices)
    # The fixture must have several holes for "preserve the largest" to be meaningful.
    assert len(loop_sizes) >= 2
    preserved = int(np.argmax(perimeters))
    preserved_size = loop_sizes[preserved]
    n_vertices_before = mesh_wp.points.size

    if method == "fill_cone":
        vertices_wp, filled_faces = od.holes.fill_cone(
            mesh_wp.points, mesh_wp.indices, preserve_largest_hole=True
        )
        # One centroid per filled hole; B triangles per filled hole.
        assert vertices_wp.size == n_vertices_before + len(loop_sizes) - 1
        expected_new_faces = sum(loop_sizes) - preserved_size
    else:
        fill = od.holes.fill_fan if method == "fill_fan" else od.holes.fill_min_weight
        vertices_wp = mesh_wp.points
        filled_faces = fill(mesh_wp.points, mesh_wp.indices, preserve_largest_hole=True)
        expected_new_faces = sum(size - 2 for size in loop_sizes) - (preserved_size - 2)

    assert (filled_faces.size - mesh_wp.indices.size) // 3 == expected_new_faces
    remaining_perimeters = _loop_perimeters_of(vertices_wp, filled_faces)
    assert len(remaining_perimeters) == 1
    assert np.isclose(remaining_perimeters[0], perimeters[preserved], rtol=1e-5, atol=1e-5)


def test_fill_holes_preserve_largest_single_hole_unchanged(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    _, mesh_wp = saddle_graded

    # With one hole, preserving the largest leaves nothing to fill.
    assert len(_loop_sizes(mesh_wp)) == 1

    filled_faces = od.holes.fill_fan(mesh_wp.points, mesh_wp.indices, preserve_largest_hole=True)
    assert np.array_equal(filled_faces.numpy(), mesh_wp.indices.numpy())

    new_vertices, cone_faces = od.holes.fill_cone(
        mesh_wp.points, mesh_wp.indices, preserve_largest_hole=True
    )
    assert np.array_equal(cone_faces.numpy(), mesh_wp.indices.numpy())
    assert new_vertices.size == mesh_wp.points.size


# --- Minimum-weight hole triangulation (``fill_min_weight``) ---------------------------

_BAD = 1e10  # kernel ``BAD_METRIC``


def _circumcircle_diameter(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ab = float(np.dot(b - a, b - a))
    ca = float(np.dot(a - c, a - c))
    bc = float(np.dot(c - b, c - b))
    if ab <= 0.0:
        return float(np.sqrt(ca))
    if ca <= 0.0:
        return float(np.sqrt(bc))
    if bc <= 0.0:
        return float(np.sqrt(ab))
    n = np.cross(b - a, c - a)
    f = float(np.dot(n, n))
    if f <= 0.0:
        return np.inf
    return float(np.sqrt(ab * ca * bc / f))


def _triangle_aspect_ratio(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    bc = float(np.linalg.norm(c - b))
    ca = float(np.linalg.norm(a - c))
    ab = float(np.linalg.norm(b - a))
    half_perimeter = (bc + ca + ab) * 0.5
    den = 8.0 * (half_perimeter - bc) * (half_perimeter - ca) * (half_perimeter - ab)
    if den <= 0.0:
        return np.inf
    return bc * ca * ab / den


FILL_METRICS = [
    "plane_normalized",
    "min_area",
    "circumscribed",
    "plane",
    "min_tri_angle",
    "edge_length",
    "universal",
    "max_dihedral",
    "complex_fill",
]
_COMBINE_MAX = {"max_dihedral"}  # metrics that accumulate with max instead of sum


def _min_triangle_angle_sin(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ab = float(np.linalg.norm(b - a))
    ca = float(np.linalg.norm(a - c))
    bc = float(np.linalg.norm(c - b))
    if ab <= 0.0 or ca <= 0.0 or bc <= 0.0:
        return 0.0
    return float(np.linalg.norm(np.cross(b - a, c - a)) * min(ab, ca, bc) / (ab * ca * bc))


def _dihedral(left: np.ndarray, right: np.ndarray, edge: np.ndarray) -> float:
    edge_dir = edge / np.linalg.norm(edge)
    return float(np.arctan2(np.dot(edge_dir, np.cross(left, right)), np.dot(left, right)))


def _tri_term(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, normal: np.ndarray, char_area: float, metric: str
) -> float:
    """Per-triangle term, ``float64`` NumPy mirror of ``kernels.holes.triangle_fill_metric``."""
    a, b, c = (x.astype(np.float64) for x in (a, b, c))
    if metric == "min_area":
        return float(np.linalg.norm(np.cross(b - a, c - a)))
    if metric == "circumscribed" or metric == "universal":
        return _circumcircle_diameter(a, b, c)
    if metric == "min_tri_angle":
        return float(np.exp(25.0 * (0.86602540378443864676 - _min_triangle_angle_sin(a, b, c))))
    if metric == "edge_length" or metric == "max_dihedral":
        return 0.0
    if metric == "complex_fill":
        aspect_ratio = _triangle_aspect_ratio(a, b, c)
        if aspect_ratio > _BAD:
            return _BAD
        return aspect_ratio + 100.0 * float(np.linalg.norm(np.cross(b - a, c - a))) * char_area
    if metric == "plane":
        if float(np.dot(normal.astype(np.float32), np.cross(b - a, c - a))) < 0.0:
            return _BAD
        return _circumcircle_diameter(a, b, c)
    # plane_normalized
    face_norm = np.cross(b - a, c - a)
    face_dbl_area_sq = float(np.dot(face_norm, face_norm))
    if face_dbl_area_sq == 0.0:
        return _BAD
    dot_res = float(np.dot(normal.astype(np.float32), face_norm))
    if dot_res < 0.0 or dot_res * dot_res * 4.0 < face_dbl_area_sq:
        return _BAD
    aspect_ratio = _triangle_aspect_ratio(a, b, c)
    if aspect_ratio > _BAD:
        return _BAD
    return _circumcircle_diameter(a, b, c) * aspect_ratio


def _edge_term(
    a: np.ndarray, b: np.ndarray, lft: np.ndarray, rgt: np.ndarray, metric: str
) -> float:
    """Per-edge term, pure-NumPy ``float64`` mirror of ``kernels.holes.fill_edge_term``."""
    a, b, lft, rgt = (x.astype(np.float64) for x in (a, b, lft, rgt))
    if metric == "edge_length":
        return float(np.linalg.norm(b - a))
    ab = b - a
    if metric == "universal":
        norm_l = np.cross(lft - a, ab)
        norm_r = np.cross(ab, rgt - a)
        dbl_area = float(np.linalg.norm(norm_l) + np.linalg.norm(norm_r))
        return float(np.sqrt(dbl_area) * np.exp(5.0 * abs(_dihedral(norm_l, norm_r, ab))))
    if metric == "max_dihedral":
        return abs(_dihedral(np.cross(lft - a, ab), np.cross(ab, rgt - a), ab))
    if metric == "complex_fill":
        norm_a = np.cross(rgt - b, -ab)
        norm_c = np.cross(lft - a, ab)
        denom = float(np.linalg.norm(norm_a) * np.linalg.norm(norm_c))
        if denom == 0.0:
            return _BAD
        cos_ac = float(np.dot(norm_a, norm_c) / denom)
        if cos_ac <= -1.0:
            return _BAD
        return ((1.0 - cos_ac) / (1.0 + cos_ac)) ** 4
    return 0.0


def _total_fill_metric(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], fill_flat: np.ndarray, metric: str
) -> float:
    """
    Score a fill triangulation exactly as ``fill_dp_span`` accumulates it.

    Validated against MeshLib's own ``calcCombinedFillMetric``: per-triangle terms plus per-edge
    (dihedral) terms — interior edges use both adjacent fill apexes, rim edges the existing face's
    opposite vertex (``smoothBd``).
    """
    from collections import defaultdict

    vertices_np = vertices.numpy()
    fill = fill_flat.reshape(-1, 3)
    is_max = metric in _COMBINE_MAX

    loops = _fillable_loops(vertices, faces)
    loop_of: dict[int, int] = {}
    normals: list[np.ndarray] = []
    char_areas: list[float] = []
    for li, loop_wp in enumerate(loops):
        loop = loop_wp.numpy()
        for vtx in loop:
            loop_of[int(vtx)] = li
        loop_pos = od.array.gather(vertices, loop_wp)
        normals.append(np.asarray(od.polyline.polyline_normal(loop_pos)))
        pos = vertices_np[loop]
        rim = np.roll(pos, -1, axis=0) - pos
        max_sq = float(np.max(np.einsum("ij,ij->i", rim, rim)))
        char_areas.append(1.0 / max_sq if max_sq > 0.0 else 1.0)

    def edge_map(triangles: np.ndarray) -> dict[tuple[int, int], list[int]]:
        out: dict[tuple[int, int], list[int]] = defaultdict(list)
        for tri in triangles:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, v, w in ((a, b, c), (b, c, a), (a, c, b)):
                out[(u, v) if u < v else (v, u)].append(w)
        return out

    fill_apex = edge_map(fill)
    orig_third = edge_map(faces.numpy().reshape(-1, 3))

    total = 0.0
    for tri in fill:
        li = loop_of[int(tri[0])]
        a, b, c = (vertices_np[int(x)] for x in tri)
        # Emitted triangles are reverse-wound vs. the DP scoring; take the accepted orientation.
        term = min(
            _tri_term(a, b, c, normals[li], char_areas[li], metric),
            _tri_term(a, c, b, normals[li], char_areas[li], metric),
        )
        total = max(total, term) if is_max else total + term
    for edge, apexes in fill_apex.items():
        pa, pb = vertices_np[edge[0]], vertices_np[edge[1]]
        if len(apexes) == 2:
            left, right = vertices_np[apexes[0]], vertices_np[apexes[1]]
        elif len(apexes) == 1:
            others = orig_third.get(edge, [])
            if len(others) != 1:
                continue
            left, right = vertices_np[others[0]], vertices_np[apexes[0]]
        else:
            continue
        term = _edge_term(pa, pb, left, right, metric)
        total = max(total, term) if is_max else total + term
    return total


# MeshLib's factory for each ``FILL_METRICS`` entry, called with the mesh and a hole edge.
_MESHLIB_FILL_METRICS: dict[str, Callable[[mm.Mesh, mm.EdgeId], mm.FillHoleMetric]] = {
    "plane_normalized": lambda m, e: mm.getPlaneNormalizedFillMetric(m, e),
    "min_area": lambda m, e: mm.getMinAreaMetric(m),
    "circumscribed": lambda m, e: mm.getCircumscribedMetric(m),
    "plane": lambda m, e: mm.getPlaneFillMetric(m, e),
    "min_tri_angle": lambda m, e: mm.getMinTriAngleMetric(m),
    "edge_length": lambda m, e: mm.getEdgeLengthFillMetric(m),
    "universal": lambda m, e: mm.getUniversalMetric(m),
    "max_dihedral": lambda m, e: mm.getMaxDihedralAngleMetric(m),
    "complex_fill": lambda m, e: mm.getComplexFillMetric(m, e),
}


def _meshlib_fill_triangles(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], metric: str
) -> np.ndarray:
    """
    Fill triangles produced by MeshLib's ``fillHole`` for the same metric, as a flat vertex buffer.

    ``maxPolygonSubdivisions`` is raised so MeshLib runs the exhaustive DP (no large-hole
    sub-sampling), matching [`fill_min_weight`]'s full search. fillHole reuses existing
    vertices, so the new faces are those not present in the original triangle set.
    """
    make_metric = _MESHLIB_FILL_METRICS[metric]
    vertices_np = np.ascontiguousarray(vertices.numpy(), dtype=np.float32)
    faces_np = np.ascontiguousarray(faces.numpy().reshape(-1, 3), dtype=np.int32)
    mesh = numpy_to_meshlib(vertices_np, faces_np)
    params = mm.FillHoleParams()
    params.maxPolygonSubdivisions = 1000
    for edge in mesh.topology.findHoleRepresentiveEdges():
        params.metric = make_metric(mesh, edge)
        mm.fillHole(mesh, edge, params)
    faces_out = mn.getNumpyFaces(mesh.topology)
    original = {tuple(sorted(int(x) for x in tri)) for tri in faces_np}
    fill = [tri for tri in faces_out if tuple(sorted(int(x) for x in tri)) not in original]
    return np.asarray(fill, dtype=np.int32).reshape(-1)


@pytest.mark.parity("fillable_loop_mask", "meshlib")
def test_fillable_loop_mask_pinch_matches_meshlib(device: str) -> None:
    """
    Class B: equal after reducing MeshLib's per-*vertex* answer to a per-*loop* one.

    ``findRepeatedVertsOnHoleBd`` marks the vertices a boundary walk visits twice, which is the
    pinch condition seen from the other end: a loop is pinched exactly when it contains one of
    them. So the transform is "unfillable if the loop meets the marked set", and the two agree.

    The fixture is the smallest mesh with a pinched rim -- two triangles meeting at one vertex and
    nowhere else -- because on a clean mesh both answers are empty and the comparison would be
    vacuous. Measured: MeshLib marks vertex 0 alone, and ordito's two loops ``[0, 1, 2]`` and
    ``[0, 3, 4]`` both come back ``False``, since each passes through the marked vertex; the clean
    control comes back ``True`` with an empty marked set, which is what rules out a mask that is
    simply always ``False``. (The vertex walk used to return one garbage loop ``[0, 0, 0, 1, 2]``
    here; the halfedge walk returns the two rims the triangles actually have.)
    """
    pinched_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    )
    pinched_faces_np = np.array([0, 1, 2, 0, 3, 4], dtype=np.int32)
    clean_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    clean_faces_np = np.array([0, 1, 2], dtype=np.int32)

    for vertices_np, faces_np, expected, n_loops in (
        (pinched_np, pinched_faces_np, False, 2),
        (clean_np, clean_faces_np, True, 1),
    ):
        vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
        loops_wp = od.boundary.boundary_loops(vertices_wp, faces_wp)
        assert len(loops_wp) == n_loops  # non-vacuity: there is a rim to judge
        fillable_np = od.holes.fillable_loop_mask(vertices_wp, faces_wp, loops_wp).numpy()

        mesh_ml = numpy_to_meshlib(vertices_np, faces_np.reshape(-1, 3))
        repeated_np = meshlib_bitset_to_numpy(
            mm.findRepeatedVertsOnHoleBd(mesh_ml.topology), len(vertices_np)
        )
        assert repeated_np.any() == (not expected)
        for fillable, loop_wp in zip(fillable_np, loops_wp, strict=True):
            assert bool(fillable) is expected
            assert (not repeated_np[loop_wp.numpy()].any()) is expected


def test_fillable_loop_mask_chord_is_conservative(device: str) -> None:
    """
    Not a library comparison: MeshLib's ``findHoleComplicatingFaces`` measures something else.

    The chord condition is ordito's own, and the reference is recorded as *not* matching it: on a
    square split by one diagonal, ``findHoleComplicatingFaces`` flags **no** face while this mask
    returns ``False``, because the rim's two opposite corners are already joined by that diagonal.
    So there is nothing to compare and the test states the behaviour instead.

    Both directions matter. A hexagonal fan has no chord and comes back ``True``, which is what
    stops the mask being trivially ``False``; the square comes back ``False``. And the docstring's
    conservatism claim is checked rather than asserted away: the square *does* fill cleanly, because
    the dynamic program picks the other diagonal -- so ``False`` means "check the result", and a
    test that treated it as "cannot be filled" would be wrong.
    """
    square_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    square_faces_np = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)
    vertices_wp, faces_wp = numpy_to_warp(square_np, square_faces_np, device)
    assert not od.holes.fillable_loop_mask(vertices_wp, faces_wp).numpy()[0]
    mesh_ml = numpy_to_meshlib(square_np, square_faces_np.reshape(-1, 3))
    assert mm.findHoleComplicatingFaces(mesh_ml).count() == 0  # the recorded divergence

    sides = 6
    fan_np = np.vstack(
        [[0.0, 0.0, 0.0]]
        + [
            [float(np.cos(2 * np.pi * k / sides)), float(np.sin(2 * np.pi * k / sides)), 0.0]
            for k in range(sides)
        ]
    )
    fan_faces_np = np.array(
        [index for k in range(sides) for index in (0, 1 + k, 1 + (k + 1) % sides)], dtype=np.int32
    )
    fan_vertices_wp, fan_faces_wp = numpy_to_warp(fan_np, fan_faces_np, device)
    assert od.holes.fillable_loop_mask(fan_vertices_wp, fan_faces_wp).numpy()[0]


def test_fillable_loop_mask_shared_vertex_disqualifies_both_loops(device: str) -> None:
    """
    Not a library comparison: the guarantee is ordito's own wording, not a reference's.

    ``fillable_loop_mask`` documents ``True`` as a *guarantee* -- "a vertex shared by two different
    rims is the same pinch spread across two loops, and disqualifies both". The pair below is that
    configuration with one twist: the loop that shares the vertex is itself clean, and the loop it
    shares with is self-pinched somewhere else. Both are unfillable, because the shared vertex is
    non-manifold whoever else touches it.

    The loops are supplied rather than derived, and deliberately: ``boundary_loops``' walk merges a
    shared boundary vertex into a single loop, so the two-loop form is reachable exactly through
    the ``loops=`` keyword -- which every caller that filters or derives its own rims uses. The
    control pair, identical except that the second loop is a disjoint triangle's rim, keeps the
    test from passing on a mask that is simply always ``False``.

    **Bug class excluded:** counting rim ownership over only the loops that survived the self-pinch
    test, which makes a clean loop sharing a vertex with a pinched one answer ``True``. **Mutation
    probe, measured against a detached pre-fix worktree:** the shared pair returns
    ``[False, True]`` there and ``[False, False]`` here, with the control ``[False, True]`` on
    both.
    """
    vertices_np = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 2.0, 0.0],
            [-1.0, 2.0, 0.0],
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [5.0, 1.0, 0.0],
        ]
    )
    faces_np = np.array([[0, 1, 2], [0, 3, 4], [2, 5, 6], [7, 8, 9]], dtype=np.int64)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)

    def loop(indices: list[int]) -> wp.array[wp.int32]:
        return wp.array(np.array(indices, dtype=np.int32), dtype=wp.int32, device=device)

    pinched = loop([0, 1, 2, 0, 3, 4])  # visits vertex 0 twice: a pinch within itself
    sharing = loop([2, 5, 6])  # clean, but meets ``pinched`` at vertex 2
    disjoint = loop([7, 8, 9])  # clean and meets nothing

    shared_np = od.holes.fillable_loop_mask(vertices_wp, faces_wp, [pinched, sharing]).numpy()
    control_np = od.holes.fillable_loop_mask(vertices_wp, faces_wp, [pinched, disjoint]).numpy()

    assert np.array_equal(shared_np, np.array([False, False]))
    assert np.array_equal(control_np, np.array([False, True]))


@pytest.mark.parametrize(
    ("mesh_name", "fillable"),
    [("saddle_graded", False), ("sphere_irregular_band", True), ("sphere_irregular", True)],
)
def test_fillable_loop_mask_on_the_fixtures(
    request: pytest.FixtureRequest, mesh_name: str, fillable: bool
) -> None:
    """
    Not a library comparison: the mask must agree with what the unprotected fill actually does.

    ``fill_min_weight(resolve_multiple_edges=False)`` is the unprotected path, and the mask is its
    precondition: ``True`` claims it leaves an edge-manifold mesh, ``False`` that it may not. Both
    answers are reached. The planar rims of ``sphere_irregular_band`` are chord-free;
    ``saddle_graded``'s rim is not -- two grid corners are ears, whose two rim neighbours an
    interior edge already joins -- and the unprotected fill duplicates that edge, while the default
    protected fill stays edge-manifold. ``sphere_irregular`` is the closed case, with no loops.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    loops_wp = od.boundary.boundary_loops(vertices_wp, faces_wp)
    fillable_np = od.holes.fillable_loop_mask(vertices_wp, faces_wp, loops_wp).numpy()
    assert fillable_np.shape == (len(loops_wp),)
    if not len(loops_wp):
        return  # the closed fixture: nothing to fill, and nothing to claim
    assert bool(fillable_np.all()) == fillable
    filled_wp = od.holes.fill_min_weight(vertices_wp, faces_wp, resolve_multiple_edges=False)
    assert filled_wp.size > faces_wp.size
    assert od.validation.is_edge_manifold(filled_wp) == fillable
    assert od.validation.is_edge_manifold(od.holes.fill_min_weight(vertices_wp, faces_wp))


@pytest.mark.parity("fill_min_weight", "trimesh")
def test_fill_min_weight_matches_trimesh_on_small_holes(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A on a triangle hole, Class B on quad holes: trimesh's ``fill_holes``, hole for hole.

    trimesh fills only holes of three and four edges (``triangulate_quads``, no fan by default)
    and leaves longer ones open, so this is the input class it answers: ``sphere_irregular`` with
    one face and two pairs of adjacent faces cut out. A triangle hole has one filling, and both
    close it with the same face, wound the same way. A quad hole has two; trimesh always splits it
    along its loop's first diagonal while the minimum-weight fill picks by its metric, and here
    the two choose differently on both quads. The named transform for those is the merge of each
    hole's triangles into the vertex set they cover, compared hole by hole, with both results
    watertight and consistently wound.
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_np = np.asarray(mesh_tm.faces)
    pairs_np = mesh_tm.face_adjacency
    holes = [[10], pairs_np[200].tolist(), pairs_np[700].tolist()]
    removed = np.zeros(len(faces_np), dtype=bool)
    removed[[face for hole in holes for face in hole]] = True
    assert removed.sum() == 5
    kept_np = faces_np[~removed]

    filled_tm = tm.Trimesh(mesh_tm.vertices, kept_np, process=False)
    tm_repair.fill_holes(filled_tm)
    new_tm = np.asarray(filled_tm.faces)[len(kept_np) :]
    filled_wp = od.holes.fill_min_weight(
        mesh_wp.points, wp.array(kept_np.reshape(-1), dtype=wp.int32, device=mesh_wp.device)
    ).numpy()
    new_wp = filled_wp.reshape(-1, 3)[len(kept_np) :]
    assert len(new_tm) == len(new_wp) == 5
    assert filled_tm.is_watertight
    assert filled_tm.is_winding_consistent
    filled_mesh_wp = tm.Trimesh(mesh_tm.vertices, filled_wp.reshape(-1, 3), process=False)
    assert filled_mesh_wp.is_watertight
    assert filled_mesh_wp.is_winding_consistent

    def rotated(rows: np.ndarray) -> list[tuple[int, ...]]:
        return sorted(tuple(np.roll(row, -int(np.argmin(row))).tolist()) for row in rows)

    for hole in holes:
        corners = set(faces_np[hole].ravel().tolist())
        hole_tm = new_tm[np.isin(new_tm, list(corners)).all(axis=1)]
        hole_wp = new_wp[np.isin(new_wp, list(corners)).all(axis=1)]
        assert len(hole_tm) == len(hole_wp) == len(hole)
        assert set(hole_tm.ravel().tolist()) == set(hole_wp.ravel().tolist()) == corners
        if len(hole) == 1:
            assert rotated(hole_tm) == rotated(hole_wp)
        else:
            assert rotated(hole_tm) != rotated(hole_wp)  # the diagonals differ: Class B here


@pytest.mark.parity(
    "fill_min_weight_chords",
    "meshlib",
    benchmarked=False,
    reason="resolve_multiple_edges defaults to True, so the marked comparison below runs "
    "this group's chords configuration without naming it. Its plain row is the same DP "
    "with the forbidden-chord pass off, which no reference has a counterpart for -- "
    "banning chords that already exist as mesh edges is ordito's own guarantee.",
)
@pytest.mark.parity("fill_min_weight", "meshlib")
@pytest.mark.parametrize("mesh_name", OPEN_MESHES)
@pytest.mark.parametrize("metric", FILL_METRICS)
def test_fill_min_weight_matches_meshlib(
    request: pytest.FixtureRequest, mesh_name: str, metric: str
) -> None:
    """
    Class C: the triangle count and the *achieved optimum*, there being no canonical triangulation.

    The interval DP has one minimum-weight cost and, in general, several triangulations that reach
    it -- a rim with cocircular vertices ties, and the two libraries break ties differently -- so
    the face buffers need not agree even when both solutions are optimal. What must agree is the
    triangle count and the total metric each answer achieves, scored here by the *same* function
    for both.

    That scorer is the part a class-C claim has to justify, and it is anchored separately:
    [`test_fill_metric_scorer_matches_meshlib`] pins ``_total_fill_metric`` against MeshLib's own
    ``calcCombinedFillMetric``, so a scorer that agreed with neither library's definition could not
    make this test pass. Excludes the bug class "the DP reaches a worse optimum" -- a greedy fan, a
    fill that misses the true minimum, an off-by-one in the interval recursion -- for each of the
    metrics in ``FILL_METRICS``, which is why the metric is an axis rather than a single choice.

    Measured on ``saddle_graded``, identical on both devices: the face sets differ on every metric
    (8 to 125 of 130 triangles, the rim being a regular grid edge full of ties) while the achieved
    totals agree to at most **1.9e-07** relative (``min_area``; ``complex_fill``,
    ``min_tri_angle`` and ``edge_length`` to 5e-16, ``circumscribed`` and ``max_dihedral``
    exactly). So the tolerance is ``rtol=1e-6``, 5x the worst reading, where it was ``2e-3``: a DP
    whose optimum is off by one triangle's worth of cost fails it. The scorer works in ``float64``:
    on ``saddle_graded``'s slivers a ``float32`` mirror of the kernel was the noise, not the
    scale.

    The ``min_tri_angle`` arm on ``saddle_graded`` is the regression test for the ``min_area``
    retry firing on a metric that never rejects a triangle: that rim's best triangulation has 172
    slivers at ``exp(25 sin 60)`` ~ 2.5e9 each, its total (3.548e11) passed ``BAD_METRIC``, and
    ordito returned a ``min_area`` fill scoring 3.685e11 under the metric asked for, 3.8 % above
    MeshLib's optimum. It now returns MeshLib's optimum exactly.

    Not a library comparison, the count identity: whichever triangulation a metric picks, it must
    be ``B - 2`` triangles over the existing vertices, and the result is closed and consistently
    wound. ordito's own ``is_watertight`` false-positives on coplanar or curved caps through its
    self-intersection test, so trimesh is the watertight oracle beside the edge-manifold check.
    """
    if mesh_name == "saddle_graded" and metric == "plane":
        pytest.skip(
            "one triangle's orientation decides the optimum, at rounding level: MeshLib's fill of "
            "this rim keeps a triangle lying in a plane through the hole normal (cosine -1.3e-08 "
            "against it in the DP winding) that ordito's flipped-normal test rejects, which costs "
            "the rest 13 % (424.8 against 375.2); without the forbidden-chord rule ordito finds "
            "365.8, below MeshLib. On CUDA the rim normal's float atomics flip the same decision "
            "between runs (376.4 or 424.8)."
        )
    _, mesh_wp = request.getfixturevalue(mesh_name)
    n_orig = mesh_wp.indices.size
    loop_sizes = _loop_sizes(mesh_wp)

    filled_faces = od.holes.fill_min_weight(mesh_wp.points, mesh_wp.indices, metric=metric)
    fill_wp = filled_faces.numpy()[n_orig:]
    fill_ml = _meshlib_fill_triangles(mesh_wp.points, mesh_wp.indices, metric)

    assert len(fill_wp) // 3 == sum(size - 2 for size in loop_sizes)
    assert od.validation.is_edge_manifold(filled_faces, allow_boundary_edges=False)
    assert od.validation.is_winding_consistent(filled_faces)
    assert len(_loop_sizes_of(mesh_wp.points, filled_faces)) == 0
    filled_tm = warp_to_trimesh(mesh_wp.points, filled_faces)
    assert filled_tm.is_watertight
    assert filled_tm.is_winding_consistent

    # Same triangle count and same achieved optimum as MeshLib's exhaustive fillHole (the exact
    # triangulation can differ under ties / MeshLib's tie-breaking, so compare the cost).
    assert len(fill_wp) // 3 == len(fill_ml) // 3
    total_wp = _total_fill_metric(mesh_wp.points, mesh_wp.indices, fill_wp, metric)
    total_ml = _total_fill_metric(mesh_wp.points, mesh_wp.indices, fill_ml, metric)
    assert total_ml > 0.0  # non-vacuity: a zero total would make the relative bound empty
    assert np.isclose(total_wp, total_ml, rtol=1e-6, atol=0.0)


def test_fill_metric_scorer_matches_meshlib(
    sphere_irregular_cap: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Anchor ``_total_fill_metric`` to MeshLib's own ``calcCombinedFillMetric`` (single-hole mesh).

    Validates that the test-side scorer used by ``test_fill_min_weight_matches_meshlib`` truly
    computes each MeshLib metric, for the metrics that expose a triangle term
    (``calcCombinedFillMetric`` cannot score the edge-only metrics — it always calls
    ``triangleMetric``, which is empty for them).

    On ``sphere_irregular_cap``, not ``saddle_graded``: MeshLib forms ``complex_fill``'s aspect
    ratio in ``float32``, which cancels on the graded saddle's needles (aspect ~4 800) and puts its
    own total 0.54 % off the ``float64`` transcription there -- the reference's arithmetic, not the
    scorer, which is what this test anchors.
    """
    _, mesh_wp = sphere_irregular_cap
    faces_np = np.ascontiguousarray(mesh_wp.indices.numpy().reshape(-1, 3), dtype=np.int32)
    verts_np = np.ascontiguousarray(mesh_wp.points.numpy(), dtype=np.float32)
    # The edge-only metrics have no triangle term for ``calcCombinedFillMetric`` to score.
    scored = {
        metric: factory
        for metric, factory in _MESHLIB_FILL_METRICS.items()
        if metric not in {"edge_length", "max_dihedral"}
    }
    for metric, factory in scored.items():
        fill = (
            od.holes.fill_min_weight(mesh_wp.points, mesh_wp.indices, metric=metric)
            .numpy()[faces_np.size :]
            .reshape(-1, 3)
        )
        mesh_orig = numpy_to_meshlib(verts_np, faces_np)
        metric_obj = factory(mesh_orig, mesh_orig.topology.findHoleRepresentiveEdges()[0])
        full = np.vstack([faces_np, fill]).astype(np.int32)
        mesh_full = numpy_to_meshlib(verts_np, full)
        region_bools = np.zeros(len(full), dtype=bool)
        region_bools[len(faces_np) :] = True
        region = mn.faceBitSetFromBools(cast("Buffer", region_bools))
        mr_cost = mm.calcCombinedFillMetric(mesh_full, region, metric_obj)
        my_cost = _total_fill_metric(mesh_wp.points, mesh_wp.indices, fill.reshape(-1), metric)
        assert np.isclose(my_cost, mr_cost, rtol=2e-3, atol=1e-3), metric


def _sealed_volume(vertices_np: np.ndarray, faces_np: np.ndarray) -> float:
    """
    Enclosed volume of a sealed mesh, after canonicalising the winding.

    The ``fix_winding`` pass is load-bearing for Open3D: ``fill_holes`` emits its cap triangles
    wound *against* the rest of the mesh, so a raw signed-volume read of its output is meaningless
    (-1.06 on an icosphere hemisphere, where the true volume is 2.02). Repairing the winding first
    is the named transform that makes the three libraries' volumes comparable.
    """
    mesh_tm = tm.Trimesh(vertices_np, np.asarray(faces_np).reshape(-1, 3), process=False)
    tm_repair.fix_winding(mesh_tm)
    return float(mesh_tm.volume)


@pytest.mark.parametrize(
    ("mesh_name", "reference"),
    [
        ("sphere_irregular_cap", "open3d"),
        ("sphere_irregular_band", "open3d"),
        ("torus_irregular_holes", "pymeshlab"),
    ],
)
@pytest.mark.parity(
    "fill_min_weight_chords",
    "open3d",
    "pymeshlab",
    benchmarked=False,
    reason="resolve_multiple_edges defaults to True, so the marked comparison below runs "
    "this group's chords configuration without naming it. Its plain row is the same DP "
    "with the forbidden-chord pass off, which no reference has a counterpart for -- "
    "banning chords that already exist as mesh edges is ordito's own guarantee.",
)
@pytest.mark.parity("fill_min_weight", "open3d", "pymeshlab")
def test_fill_min_weight_matches_open3d_and_pymeshlab(
    request: pytest.FixtureRequest, mesh_name: str, reference: str
) -> None:
    """
    Class C: three hole fillers pick three different triangulations of the same loops.

    All three seal the identical boundary with the identical budget -- ``B - 2`` triangles over the
    existing vertices only -- but no two agree triangle for triangle, so there is no correspondence
    to recover and the comparison has to be on the sealed *surface* plus the achieved optimum.
    Open3D's is read through the tensor API (``o3d.t`` ``fill_holes``) and MeshLab's through
    ``meshing_close_holes``, whose default ``maxholesize=30`` would close nothing on these rims, so
    the cap is lifted exactly as the benchmark lifts it.

    Each reference is compared where it seals every rim, which is not the same fixture: MeshLab
    reports both planar fixtures' holes closed and leaves 9 / 13 edges open
    (``sphere_irregular_cap`` / ``_band``, non-convex rims), and Open3D leaves 9 open on
    ``torus_irregular_holes`` (non-planar rims), where MeshLab's fill is complete.

    Three asserts. The counts are Class A: same vertex count, same face count, and every added
    triangle drawn only from the boundary loops. The **volume** is Class B under the named
    [`_sealed_volume`][tests.test_holes._sealed_volume] transform, on the planar rims only, where
    the enclosed volume is triangulation-invariant. And the **cost** is the optimality claim:
    ordito runs the exact minimum-weight DP, so its ``plane_normalized`` cost must be no worse than
    the reference's triangulation of the same loops.

    **Bug class excluded:** a DP that finds a valid but *suboptimal* triangulation -- the failure
    the volume and count asserts are both blind to, since every triangulation of a planar rim has
    the same volume and the same triangle count.

    **Mutation probe, measured:** costs ordito **1 884** against Open3D 29 231 (15.5x) on the cap
    and **2 637** against 159 412 (60.5x) on the band; this module's own
    [`fill_fan`][ordito.holes.fill_fan], the same ``B - 2`` triangles over the same vertices,
    scores 1.1e7 and 6.6e5 and *fails*. On the torus the costs are dominated by triangles the
    metric rejects (9 for ordito, 12 for MeshLab, 10 for the fan), so the planar arms carry the
    probe. ``zeros_like`` and "return the input faces" fail at the face-count assert.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh_tm = warp_to_trimesh(mesh_wp.points, mesh_wp.indices)
    vertices_np = mesh_tm.vertices
    n_original = mesh_wp.indices.size

    filled_wp = od.holes.fill_min_weight(mesh_wp.points, mesh_wp.indices).numpy()

    if reference == "pymeshlab":
        meshset_pml = trimesh_to_pymeshlab(mesh_tm)
        statistics_pml = meshset_pml.meshing_close_holes(maxholesize=1_000_000)
        assert statistics_pml["closed_holes"] > 0
        faces_ref = np.asarray(meshset_pml.current_mesh().face_matrix())
        assert np.allclose(meshset_pml.current_mesh().vertex_matrix(), vertices_np, atol=1e-6)
    else:
        # The tensor mesh must be held in a name: chaining ``from_legacy(...).fill_holes()`` lets
        # the temporary be collected and the result's ``positions`` then read freed memory
        # (observed as 2052.1 and 4.4e-41 in the first rows) rather than raising.
        tensor_o3d = o3d.t.geometry.TriangleMesh.from_legacy(trimesh_to_open3d(mesh_tm))
        mesh_o3d = tensor_o3d.fill_holes()
        faces_ref = mesh_o3d.triangle["indices"].numpy()
        assert np.allclose(mesh_o3d.vertex["positions"].numpy(), vertices_np, atol=1e-6)

    loop_vertices = {
        int(vertex)
        for loop_wp in _fillable_loops(mesh_wp.points, mesh_wp.indices)
        for vertex in loop_wp.numpy()
    }
    cost_wp = _total_fill_metric(
        mesh_wp.points, mesh_wp.indices, filled_wp[n_original:], "plane_normalized"
    )
    assert faces_ref.shape[0] == filled_wp.size // 3
    added_ref = np.asarray(faces_ref).reshape(-1)[n_original:].astype(np.int32)
    assert set(np.unique(added_ref).tolist()) <= loop_vertices
    if mesh_name in _PLANAR_RIM_MESHES:
        assert np.isclose(
            _sealed_volume(vertices_np, filled_wp),
            _sealed_volume(vertices_np, faces_ref),
            rtol=1e-5,
        )
    cost_ref = _total_fill_metric(mesh_wp.points, mesh_wp.indices, added_ref, "plane_normalized")
    assert cost_wp <= cost_ref, f"the minimum-weight DP scored worse: {cost_wp} > {cost_ref}"


def _punched_sphere(n_holes: int, seed: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Icosphere with ``n_holes`` scattered single-triangle holes: many independent small loops."""
    mesh_tm = tm.creation.icosphere(subdivisions=3)
    rng = np.random.default_rng(seed)
    # Only drop faces whose one-rings are disjoint, so each hole stays a separate 3-vertex loop.
    blocked: set[int] = set()
    dropped: list[int] = []
    adjacency = mesh_tm.face_adjacency
    neighbors: dict[int, set[int]] = {face: set() for face in range(len(mesh_tm.faces))}
    for left, right in adjacency:
        neighbors[int(left)].add(int(right))
        neighbors[int(right)].add(int(left))
    for face in rng.permutation(len(mesh_tm.faces)):
        face = int(face)
        if len(dropped) == n_holes or face in blocked:
            continue
        dropped.append(face)
        blocked.add(face)
        blocked.update(neighbors[face])
        for near in neighbors[face]:
            blocked.update(neighbors[near])
    keep = np.setdiff1d(np.arange(len(mesh_tm.faces)), np.asarray(dropped))
    return mesh_tm.vertices, mesh_tm.faces[keep]


@pytest.mark.parametrize("metric", ["plane_normalized", "min_area", "universal"])
def test_fill_min_weight_batched_equals_per_loop(device: str, metric: str) -> None:
    """
    Filling many holes in one call must match filling them one at a time.

    The interval DP is solved for every loop in the same launches over one ragged table, so this is
    the regression that would catch a loop bleeding into its neighbour's block -- an off-by-one in
    ``dp_offsets``, a chord marked against the wrong loop, or a min-area fallback firing for the
    whole batch instead of the loops that needed it.
    """
    vertices_np, faces_np = _punched_sphere(24)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    loops = _fillable_loops(vertices_wp, faces_wp)
    assert len(loops) >= 8

    batched_np = od.holes.fill_loops_min_weight(vertices_wp, faces_wp, loops, metric, True).numpy()
    per_loop = [
        od.holes.fill_loops_min_weight(vertices_wp, faces_wp, [loop], metric, True).numpy()[
            faces_wp.size :
        ]
        for loop in loops
    ]
    expected_np = np.concatenate([faces_wp.numpy(), *per_loop])
    assert np.array_equal(batched_np, expected_np)


def _star_tube(n: int = 64, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """
    Open tube whose free rim is a non-convex, non-planar star of ``n`` vertices.

    A rim this long (spans past ``HOLE_DP_BLOCK``, so a lane covers several apexes) and this
    irregular is what gives the interval DP genuine ties to break; a convex planar rim does not.
    """
    angle = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    radius = np.where(np.arange(n) % 2 == 0, 1.0, 0.45)
    rng = np.random.default_rng(seed)
    rim = np.stack(
        [radius * np.cos(angle), radius * np.sin(angle), rng.normal(scale=0.08, size=n)], axis=1
    )
    skirt = np.stack([1.6 * np.cos(angle), 1.6 * np.sin(angle), np.full(n, -0.5)], axis=1)
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, n + i, n + j])
        faces.append([i, n + j, j])
    return np.vstack([rim, skirt]), np.asarray(faces, dtype=np.int64)


@pytest.mark.parametrize("metric", FILL_METRICS)
@pytest.mark.parametrize("smooth_boundary", [True, False])
def test_fill_dp_span_tiled_matches_serial(
    monkeypatch: pytest.MonkeyPatch, device: str, metric: str, smooth_boundary: bool
) -> None:
    """
    The tiled per-span engine must emit the **identical face set** as the serial one.

    This is the gate the rest of the file cannot be: the interval DP's ``update_argmin`` takes the
    *smallest* apex ``k`` at equal cost, and that choice picks the triangles, so a reduction that
    resolves a tie to a different ``k`` produces an equal-count, equal-cost, **different**
    triangulation. Measured on this very fixture set: inverting the tie-break to the largest ``k``
    changes 76 of 144 (fixture, metric, flag) cases and every other test in this file still passes.
    So byte-equality against the serial reference is the only thing that pins the tiled reduction,
    and ``fill_dp_span`` stays in the module as that reference (it is also the default CPU engine).

    Runs on **both** devices. It used to skip on CPU, because the tiled kernel strided its apex loop
    by the ``HOLE_DP_BLOCK`` constant while ``wp.launch_tiled`` gives the CPU one lane per block --
    so lane 0 stepped by 32 and the DP minimized over every 32nd apex. Striding by
    ``wp.block_dim()`` instead makes the single CPU lane cover every apex, and this comparison is
    what verifies that: on CPU it is now a genuine tiled-vs-serial check rather than a skip.
    """
    vertices_np, faces_np = _star_tube()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    n_orig = faces_wp.size

    original = od.holes._run_hole_dp  # pyright: ignore[reportPrivateUsage]
    fills = {}
    for tiled in (True, False):
        monkeypatch.setattr(
            od.holes,
            "_run_hole_dp",
            lambda *args, _tiled=tiled, **kwargs: original(*args, **kwargs, tiled=_tiled),
        )
        fills[tiled] = od.holes.fill_min_weight(
            vertices_wp, faces_wp, metric=metric, smooth_boundary=smooth_boundary
        ).numpy()[n_orig:]

    assert fills[True].size > 3 * 3, "fixture produced no fill to compare"
    assert np.array_equal(fills[True], fills[False])


@pytest.mark.parametrize("metric", FILL_METRICS)
@pytest.mark.parametrize("n_rim", [64, 66])
def test_fill_dp_captured_matches_plain(
    monkeypatch: pytest.MonkeyPatch, device: str, metric: str, n_rim: int
) -> None:
    """
    Ordito against ordito: the recorded span sweep must emit the **identical face set**.

    The plain per-span loop carries the oracle -- it is what the CPU device runs and what every
    reference comparison in this file is written against. The recorded form differs only in where
    the span comes from (``HoleFillTables.span_base`` plus a per-launch offset, stepped on the
    device between groups) and in launching each group at the *first* group's grid width, so any
    drift in either shows up here as a different triangulation rather than a different cost. As in
    ``test_fill_dp_span_tiled_matches_serial``, equal totals would not be enough: the DP's
    tie-break picks the triangles.

    ``n_rim`` is the mechanism parameter. 64 leaves ``62 % HOLE_DP_GRAPH_SPANS`` spans over, so the
    last replay runs past the final span and is absorbed by the kernel's own ``span >= b`` guard;
    66 divides exactly and never reaches that branch. Both must give the same answer as the loop.

    Skipped on the CPU device, which has no stream to record and always takes the plain loop.
    """
    if not wp.get_device(device).is_cuda:
        pytest.skip("graph capture needs a CUDA stream; the CPU device runs the plain span loop")
    vertices_np, faces_np = _star_tube(n_rim)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    n_orig = faces_wp.size
    # The shipped gate must actually choose the recorded path here, or the arms below agree
    # because they are the same path twice.
    assert kernel_holes.hole_dp_captures(n_rim, 2)

    original = od.holes._run_hole_dp  # pyright: ignore[reportPrivateUsage]
    fills = {}
    for captured in (True, False):
        monkeypatch.setattr(
            od.holes,
            "_run_hole_dp",
            lambda *args, _c=captured, **kwargs: original(*args, **kwargs, captured=_c),
        )
        fills[captured] = od.holes.fill_min_weight(vertices_wp, faces_wp, metric=metric).numpy()[
            n_orig:
        ]

    assert fills[False].size > 3 * 3, "fixture produced no fill to compare"
    assert np.array_equal(fills[True], fills[False])


@pytest.mark.parametrize("metric", FILL_METRICS)
def test_fill_dp_span_widths_match_serial(
    monkeypatch: pytest.MonkeyPatch, device: str, metric: str
) -> None:
    """
    Ordito against ordito: an issued sweep switching block width by span emits identical faces.

    An issued sweep launches each span at the width its interval count picks
    (``kernels/holes.hole_dp_span_block``), so one sweep mixes narrow and wide blocks. The serial
    engine carries the oracle, as in ``test_fill_dp_span_tiled_matches_serial``. The threshold is
    lowered so the star tube's one 64-vertex rim switches at span 24 (40 intervals), and the sweep
    is issued rather than recorded; the launches are asserted to have taken both widths. Skipped on
    the CPU device, whose blocks run one lane whatever their width.
    """
    if not wp.get_device(device).is_cuda:
        pytest.skip("the CPU device runs one lane a block, so the width changes nothing there")
    monkeypatch.setattr(kernel_holes, "HOLE_DP_WIDE_INTERVALS", 40)
    vertices_np, faces_np = _star_tube()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    n_orig = faces_wp.size

    widths: set[int] = set()
    launch_tiled = od.holes._launch.launch_tiled  # pyright: ignore[reportPrivateUsage]

    def spy(kernel: wp.Kernel, *args: Any, block_dim: int, **kwargs: Any) -> None:
        if kernel is kernel_holes.fill_dp_span_tiled:
            widths.add(block_dim)
        launch_tiled(kernel, *args, block_dim=block_dim, **kwargs)

    original = od.holes._run_hole_dp  # pyright: ignore[reportPrivateUsage]
    fills = {}
    for tiled in (True, False):
        monkeypatch.setattr(
            od.holes,
            "_run_hole_dp",
            lambda *args, _t=tiled, **kwargs: original(*args, **kwargs, tiled=_t, captured=False),
        )
        with monkeypatch.context() as patch:
            patch.setattr(od.holes._launch, "launch_tiled", spy)  # pyright: ignore[reportPrivateUsage]
            fills[tiled] = od.holes.fill_min_weight(vertices_wp, faces_wp, metric=metric).numpy()[
                n_orig:
            ]

    assert widths == {kernel_holes.HOLE_DP_BLOCK, kernel_holes.HOLE_DP_BLOCK_LONG}
    assert fills[False].size > 3 * 3, "fixture produced no fill to compare"
    assert np.array_equal(fills[True], fills[False])


@pytest.mark.parametrize("tiled", [True, False], ids=["tiled", "serial"])
def test_fill_dp_ordered_matches_unordered(
    monkeypatch: pytest.MonkeyPatch, device: str, tiled: bool
) -> None:
    """
    Ordito against ordito: the span sweep over the loops longest first emits the identical faces.

    Above ``holes._HOLE_DP_ORDER_FROM`` the span launches index the loops through
    ``HoleFillTables.loop_order`` and cover only those longer than the span; below it, the loops in
    their own order. The unordered sweep is what every reference comparison in this file runs, so
    it carries the oracle. Three holes of different lengths (asserted) make the order differ from
    the loops' own; on CUDA the longest is long enough that the sweep is also recorded and replayed
    over the narrowed grids. Both span engines run (the serial one only on CUDA: the CPU device
    sweeps each loop in one thread and never reads the order).
    """
    if not tiled and not wp.get_device(device).is_cuda:
        pytest.skip("the CPU device's serial engine is the one-launch sweep, which has no order")
    vertices_wp, faces_wp = od.creation.icosphere(4, device=device)
    vertices_np, faces_np = vertices_wp.numpy(), faces_wp.numpy().reshape(-1, 3)
    centroids = vertices_np[faces_np].mean(axis=1)
    removed = np.zeros(faces_np.shape[0], dtype=bool)
    for center, radius in (
        ((0.0, 0.0, 1.0), 0.45),
        ((1.0, 0.0, 0.0), 0.2),
        ((0.0, -1.0, 0.0), 0.08),
    ):
        removed |= np.linalg.norm(centroids - np.asarray(center), axis=1) < radius
    kept_wp = wp.array(faces_np[~removed].ravel(), dtype=wp.int32, device=device)
    n_orig = kept_wp.size

    original = od.holes._run_hole_dp  # pyright: ignore[reportPrivateUsage]
    sizes: list[np.ndarray] = []

    def sweep(*args: Any, **kwargs: Any) -> Any:
        sizes.append(np.asarray(args[0].sizes_np))
        return original(*args, **kwargs, tiled=tiled)

    monkeypatch.setattr(od.holes, "_run_hole_dp", sweep)
    fills = {}
    for order_from in (0, 1 << 30):
        monkeypatch.setattr(od.holes, "_HOLE_DP_ORDER_FROM", order_from)
        fills[order_from] = od.holes.fill_min_weight(vertices_wp, kept_wp).numpy()[n_orig:]

    assert np.unique(sizes[0]).size == 3, "the fixture must leave three holes of distinct lengths"
    assert fills[0].size > 3 * 3, "fixture produced no fill to compare"
    assert np.array_equal(fills[0], fills[1 << 30])


def test_hole_dp_captures_is_bounded_at_both_ends(device: str) -> None:
    """
    Not a library comparison: the sweep's launch schedule has no counterpart to compare against.

    Pins the *shape* of the gate rather than its constants. A short sweep must decline, because
    recording costs one ordinary launch per span in the group and is wasted beside a sequence of
    the same order. A sweep whose spans each carry heavy device work must decline too, and that is
    the half a reader is likely to drop: it is not a bound on rim length but on
    ``n_loops * max_size ** 2``, so growing the rim *count* at a fixed length has to turn the gate
    off exactly as growing the length does.
    """
    del device  # the gate is host-side arithmetic and reads no device
    short, light = 8, 64
    assert not kernel_holes.hole_dp_captures(short, 1), "a sweep of a few spans must decline"
    assert kernel_holes.hole_dp_captures(light, 1), "the fixture the capture test uses must pass"
    heavy_length = kernel_holes.HOLE_DP_CAPTURE_MAX_WORK
    assert not kernel_holes.hole_dp_captures(heavy_length, 1), "one very long rim must decline"
    # Same rim length, more rims: the work bound has to see this and a length bound cannot.
    assert not kernel_holes.hole_dp_captures(light, kernel_holes.HOLE_DP_CAPTURE_MAX_WORK)


def test_fill_min_weight_is_reproducible_when_deterministic(device: str) -> None:
    """
    Not a parity assert: under the deterministic setting repeated fills agree bit for bit.

    ``preserve_largest_hole`` on the 512-section tube chooses between two rims whose perimeters tie
    up to rounding, and the hole plane's Newell sum decides the triangulation's metric ties; both
    were atomic sums in arrival order, and 24 of 100 CUDA calls closed the other rim, so ten calls
    see both answers about 94 % of the time without the fixed-order sums. Exactly one rim is left
    open either way, which keeps the comparison from passing on an unfilled mesh.
    """
    vertices_np, faces_np = open_cylinder_arrays(512)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    filled_np = od.holes.fill_min_weight(vertices_wp, faces_wp, preserve_largest_hole=True).numpy()
    assert filled_np.size == faces_np.size + 3 * (512 - 2)  # one rim closed, one left open
    # The CPU device runs its blocks in turn and is reproducible either way: one repeat there.
    for _ in range(9 if wp.get_device(device).is_cuda else 1):
        again_wp = od.holes.fill_min_weight(vertices_wp, faces_wp, preserve_largest_hole=True)
        assert np.array_equal(again_wp.numpy(), filled_np)


def test_fill_min_weight_arrival_order_agrees_with_the_default(
    torus_irregular_holes: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: with determinism off the rims' metrics are summed in arrival order.

    The hole planes and perimeters then differ from the fixed-order sums by rounding alone, which
    on three rims of a bumpy torus changes no triangle: the same faces, and every rim closed.
    """
    _mesh_tm, mesh_wp = torus_irregular_holes
    fixed_wp = od.holes.fill_min_weight(mesh_wp.points, mesh_wp.indices)
    with od.config.deterministic(False):
        arrival_wp = od.holes.fill_min_weight(mesh_wp.points, mesh_wp.indices)
    assert fixed_wp.size > mesh_wp.indices.size
    assert od.equality.faces_equal(arrival_wp, fixed_wp)


# A quad rim (0, 1, 2, 3) whose two diagonals are both mesh edges: vertices 4 and 5 each join all
# four rim vertices, giving the patch one cross-cap (see the test below for why it must be one).
_CROSS_CAP_VERTICES = np.array(
    [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0.3, 0.1, 0.7], [-0.2, 0.2, -0.7]],
    dtype=np.float64,
)
_CROSS_CAP_FACES = np.array(
    [[0, 1, 5], [1, 2, 4], [2, 3, 5], [3, 0, 4], [0, 2, 4], [0, 2, 5], [1, 3, 4], [1, 3, 5]],
    dtype=np.int32,
)


def test_fill_min_weight_leaves_a_hole_open_when_both_diagonals_are_forbidden(device: str) -> None:
    """
    A quad hole whose both diagonals are already forbidden must come back unfilled.

    A quad hole (0, 1, 2, 3) whose *both* diagonals -- 0-2 and 1-3 -- already exist as mesh edges
    elsewhere. A single forbidden diagonal still leaves one legal triangulation; here neither of
    the two possible triangulations of a 4-gon has an admissible apex, so the hole must come back
    untouched rather than filled with a triangle that reuses one of the forbidden chords.

    This configuration needs a non-orientable surrounding to exist at all (a planar/orientable
    quad's two diagonals always cross, so at most one can be a pre-existing edge without already
    making some rim vertex non-manifold) -- vertices 4 and 5 below are each connected to all four
    rim vertices, giving the patch a single cross-cap. Verified independently: every incident edge
    has the expected face count (rim edges 1, everything else 2) and every vertex's link is one
    connected fan, i.e. this is a genuine 2-manifold with one boundary loop -- (0, 1, 2, 3) -- and
    diagonals (0, 2) and (1, 3) both present with two faces each, not touching the rim.
    """
    vertices, faces = numpy_to_warp(_CROSS_CAP_VERTICES, _CROSS_CAP_FACES, device)

    loops = od.boundary.boundary_loops(vertices, faces)
    assert len(loops) == 1
    assert loops[0].numpy().tolist() == [0, 1, 2, 3]

    for metric in ["plane_normalized", "min_area", "universal"]:
        filled = od.holes.fill_min_weight(
            vertices, faces, metric=metric, resolve_multiple_edges=True
        )
        assert np.array_equal(filled.numpy(), faces.numpy())

    result_loops = od.boundary.boundary_loops(vertices, faces)
    assert len(result_loops) == 1
    assert result_loops[0].numpy().tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("metric", ["plane_normalized", "min_area"])
def test_fill_min_weight_compacts_around_a_blocked_hole(device: str, metric: str) -> None:
    """
    Not a library comparison: no reference forbids a chord and reports what it left open.

    One blocked quad (the cross-cap patch of the test above) beside an icosahedron missing one
    face. The traceback writes each rim's ``B - 2`` triangles into a padded block at the tail of
    the returned buffer, and only a rim that falls short sends the call down the compaction path --
    the only one that re-places the triangles. The fully blocked test above falls short by
    *everything* and never reaches it, so this fixture is built to fall short by part: the quad's
    two slots are empty and the triangle hole's one slot is not. The claim is that the output is
    exactly the input faces followed by the one closing triangle, with the quad's rim still open.
    """
    quad_vertices, quad_faces = _CROSS_CAP_VERTICES, _CROSS_CAP_FACES
    icosahedron = tm.creation.icosahedron()
    offset = quad_vertices.shape[0]
    vertices_np = np.vstack([quad_vertices, icosahedron.vertices + 5.0])
    faces_np = np.vstack([quad_faces, icosahedron.faces[1:] + offset])
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    loops = od.boundary.boundary_loops(vertices_wp, faces_wp)
    assert sorted(len(loop) for loop in loops) == [3, 4], "fixture must hold a quad and a triangle"

    filled_np = od.holes.fill_min_weight(vertices_wp, faces_wp, metric=metric).numpy()

    n_orig = faces_np.size
    assert np.array_equal(filled_np[:n_orig], faces_np.reshape(-1))
    assert filled_np.size == n_orig + 3, "exactly the triangle hole's one face is appended"
    assert set(filled_np[n_orig:].tolist()) == set((icosahedron.faces[0] + offset).tolist())
    filled_wp = wp.array(filled_np, dtype=wp.int32, device=device)
    remaining = od.boundary.boundary_loops(vertices_wp, filled_wp)
    assert [sorted(loop.numpy().tolist()) for loop in remaining] == [[0, 1, 2, 3]]


def test_fill_min_weight_rejects_unknown_metric(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: the documented ``ValueError`` at all four metric-taking entry points.

    ``fill_loops_min_weight`` is the one that had no guard and surfaced a bare
    ``KeyError('bogus')`` -- naming neither the argument nor the alternatives -- so it is checked
    here beside the three that did, through the one shared validator they now all call. The
    exception type is the claim: a ``pytest.raises(ValueError)`` fails on a ``KeyError``.
    """
    _, mesh_wp = saddle_graded
    loops_wp = od.boundary.boundary_loops(mesh_wp.points, mesh_wp.indices)
    assert loops_wp  # non-vacuity: the loop-taking form gets a real loop, not an empty list
    face_mask_wp = wp.zeros(mesh_wp.indices.size // 3, dtype=wp.bool, device=mesh_wp.device)

    for call in (
        lambda: od.holes.fill_min_weight(mesh_wp.points, mesh_wp.indices, metric="bogus"),
        lambda: od.holes.fill_loops_min_weight(
            mesh_wp.points, mesh_wp.indices, loops_wp, "bogus", False
        ),
        lambda: od.holes.fill_smooth(mesh_wp.points, mesh_wp.indices, metric="bogus"),
        lambda: od.holes.refill_region(
            mesh_wp.points, mesh_wp.indices, face_mask_wp, metric="bogus"
        ),
    ):
        with pytest.raises(ValueError, match="metric must be one of"):
            call()


@pytest.mark.parametrize("mesh_name", BOUNDARY_MESHES)
def test_fill_min_weight_hints_change_no_answer(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: ``n_vertices=`` and ``mates=`` only spare work.

    The bound orders the rim keys, and any bound above every index orders them alike; the mates are
    the pairing the boundary walk would do itself. So ``fill_min_weight`` and
    ``fill_loops_min_weight`` must give the faces they give without them, bit for bit. Every
    fixture has a rim, so the fill (where both are read) runs.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    mates_wp = od.halfedge.halfedge_mates(faces_wp, vertices_wp.size)

    inferred_wp = od.holes.fill_min_weight(vertices_wp, faces_wp)
    given_wp = od.holes.fill_min_weight(
        vertices_wp, faces_wp, n_vertices=vertices_wp.size, mates=mates_wp
    )
    assert inferred_wp.size > faces_wp.size
    assert np.array_equal(given_wp.numpy(), inferred_wp.numpy())

    loops = _fillable_loops(vertices_wp, faces_wp)
    loops_inferred_wp = od.holes.fill_loops_min_weight(
        vertices_wp, faces_wp, loops, "plane_normalized", True
    )
    loops_given_wp = od.holes.fill_loops_min_weight(
        vertices_wp, faces_wp, loops, "plane_normalized", True, n_vertices=vertices_wp.size
    )
    assert np.array_equal(loops_given_wp.numpy(), loops_inferred_wp.numpy())
    # No loop to fill: the faces come back as a copy.
    none_wp = od.holes.fill_loops_min_weight(vertices_wp, faces_wp, [], "plane_normalized", True)
    assert np.array_equal(none_wp.numpy(), faces_wp.numpy())
    assert none_wp.ptr != faces_wp.ptr


def test_fill_min_weight_rejects_a_face_index_past_the_bound(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: the documented ``ValueError`` for a face index outside the bound.

    The rim-edge passes check every face corner against ``n_vertices`` as they read it
    (``kernels/holes.corner_in_range``) and skip one outside rather than index the vertex-sized
    chord scratch or the vertices by it, so the fill raises instead of reading out of bounds. The
    mesh is renumbered rim first and the bound set just past the rim, so the rim itself is in range
    and only interior corners cross it; the same call at the true bound fills. Both stitch entry
    points share the passes (``_EdgeTable``); this pins the fill's flag, read with the traceback's
    shortfall.
    """
    mesh_tm, mesh_wp = saddle_graded
    rim_np = np.unique(mesh_tm.outline().entities[0].points)
    order_np = np.concatenate([rim_np, np.setdiff1d(np.arange(len(mesh_tm.vertices)), rim_np)])
    rank_np = np.empty_like(order_np)
    rank_np[order_np] = np.arange(order_np.size)
    vertices_wp, faces_wp = numpy_to_warp(
        mesh_tm.vertices[order_np], rank_np[mesh_tm.faces], str(mesh_wp.device)
    )
    loops = _fillable_loops(vertices_wp, faces_wp)
    bound = rim_np.size
    assert max(int(loop.numpy().max()) for loop in loops) < bound < vertices_wp.size
    with pytest.raises(ValueError, match="must index vertices in"):
        od.holes.fill_loops_min_weight(
            vertices_wp, faces_wp, loops, "plane_normalized", True, n_vertices=bound
        )
    filled_wp = od.holes.fill_loops_min_weight(
        vertices_wp, faces_wp, loops, "plane_normalized", True, n_vertices=vertices_wp.size
    )
    assert filled_wp.size > faces_wp.size


# ---------------------------------------------------------------------------
# fill_small
# ---------------------------------------------------------------------------


def _two_holes_of_different_size(device: str):
    """
    Cut a wide cap and a two-face pinhole into an icosphere, reporting both perimeters.

    The pinhole is two faces sharing an *edge*, so its rim is a simple 4-gon, and the cap is a
    16-gon. The south polar region is widened sixfold in ``x`` and ``y`` so the 4-gon's perimeter
    (about 3.6) exceeds the 16-gon's (2.41) -- the inversion the threshold tests turn on. An
    earlier version took the two lowest faces, which share only a corner: the rim was pinched, and
    its apparent 5-vertex, long-perimeter loop was the vertex walk's garbage (fake jumps to vertex
    0), not a hole the mesh has.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=3, radius=1.0)
    centers_np = sphere_tm.triangles_center
    keep_np = np.ones(sphere_tm.faces.shape[0], dtype=bool)
    keep_np[np.argsort(-centers_np[:, 2])[:20]] = False
    bottom = int(np.argmin(centers_np[:, 2]))
    adjacency_np = sphere_tm.face_adjacency
    pair_np = adjacency_np[(adjacency_np == bottom).any(axis=1)][0]
    keep_np[pair_np] = False
    vertices_np = sphere_tm.vertices.copy()
    vertices_np[vertices_np[:, 2] < -0.8, :2] *= 6.0
    holed_tm = tm.Trimesh(vertices_np, sphere_tm.faces[keep_np], process=False)
    holed_tm.remove_unreferenced_vertices()
    vertices_wp, faces_wp = numpy_to_warp(holed_tm.vertices, holed_tm.faces, device)
    loops_wp = od.boundary.boundary_loops(vertices_wp, faces_wp)
    perimeters = [
        float(od.polyline.polyline_length(od.array.gather(vertices_wp, loop_wp), closed=True))
        for loop_wp in loops_wp
    ]
    return vertices_wp, faces_wp, [loop_wp.size for loop_wp in loops_wp], perimeters


def test_fill_small_fills_exactly_the_loops_under_the_threshold(device: str) -> None:
    """
    Class A: the face count grows by ``n_loop - 2`` for each loop at or under ``max_perimeter``.

    A fan triangulation of an ``n``-gon is ``n - 2`` triangles, so the count is an exact oracle for
    *which* loops were filled rather than just that something was. The fixture carries a 16-vertex
    loop of perimeter 2.41 and a 4-vertex one of perimeter about 3.6 -- the shorter perimeter
    belongs to the loop with *more* vertices, so a threshold between them cannot be satisfied by a
    vertex-count rule by accident.
    """
    vertices_wp, faces_wp, loop_sizes, perimeters = _two_holes_of_different_size(device)
    n_faces = faces_wp.size // 3
    assert len(perimeters) == 2
    smaller, larger = min(perimeters), max(perimeters)
    smaller_size = loop_sizes[perimeters.index(smaller)]

    below_both_wp = od.holes.fill_small(vertices_wp, faces_wp, smaller * 0.5)
    between_wp = od.holes.fill_small(vertices_wp, faces_wp, (smaller + larger) / 2.0)
    above_both_wp = od.holes.fill_small(vertices_wp, faces_wp, larger * 1.1)

    assert below_both_wp.size // 3 == n_faces
    assert between_wp.size // 3 == n_faces + smaller_size - 2
    assert above_both_wp.size // 3 == n_faces + sum(loop_sizes) - 4
    # The prefix is the input face buffer: fill triangles are appended, never interleaved.
    assert np.array_equal(above_both_wp.numpy()[: faces_wp.size], faces_wp.numpy())


def test_fill_small_measures_holes_touching_at_a_vertex_one_by_one(device: str) -> None:
    """
    Class A: two holes touching at a vertex are filled as two, each judged by its own perimeter.

    Two square holes of perimeter 1.0 share the grid's centre vertex (non-vacuity, below: it lies
    on both). At ``max_perimeter=1.5`` each hole is small and is closed with ``4 - 2`` triangles,
    and the outer rim (perimeter 4.0) is kept: exactly four faces are added and the rim is the one
    loop left. Measured as one loop through the shared vertex twice (perimeter 2.0), the threshold
    would have filled nothing, and a triangulation of a loop that repeats a vertex is not a surface.
    """
    vertices_np, faces_np = touching_holes_grid_arrays()
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    holes = [loop.numpy() for loop in od.boundary.boundary_loops(vertices_wp, faces_wp)]
    assert sorted(loop.size for loop in holes) == [4, 4, 16]
    assert sum(12 in loop for loop in holes) == 2

    filled_wp = od.holes.fill_small(vertices_wp, faces_wp, 1.5)

    assert filled_wp.size // 3 == faces_np.shape[0] + 4
    remaining = od.boundary.boundary_loops(vertices_wp, filled_wp)
    assert [loop.size for loop in remaining] == [16]
    assert od.validation.is_edge_manifold(filled_wp)


def _two_rims_of_different_edge_count(device: str):
    """
    Cut two well-separated caps of different size out of an icosphere, reporting the rim sizes.

    Distinct from [`_two_holes_of_different_size`] in what a reference comparison needs: both rims
    are ordinary manifold loops over an *undeformed* sphere, so pymeshfix's connectivity-repairing
    loader leaves the mesh **untouched** (639 v / 1 250 f in and out, 2 boundaries), and nothing
    about the geometry was arranged to invert an ordering. The other fixture widens its south pole
    to make a 4-gon outlast a 16-gon in perimeter, which is what the threshold tests need and a
    count comparison does not. (Its pinhole was once two faces meeting only at a vertex -- a pinched
    rim that loader cuts, shifting every count by a triangle -- which is how this one came to be.)
    """
    sphere_tm = tm.creation.icosphere(subdivisions=3, radius=1.0)
    centers_np = sphere_tm.triangles_center
    keep_np = np.ones(sphere_tm.faces.shape[0], dtype=bool)
    keep_np[np.argsort(-centers_np[:, 2])[:20]] = False
    keep_np[np.argsort(centers_np[:, 2])[:10]] = False
    holed_tm = tm.Trimesh(sphere_tm.vertices, sphere_tm.faces[keep_np], process=False)
    holed_tm.remove_unreferenced_vertices()
    vertices_wp, faces_wp = numpy_to_warp(holed_tm.vertices, holed_tm.faces, device)
    sizes = [loop_wp.size for loop_wp in od.boundary.boundary_loops(vertices_wp, faces_wp)]
    return holed_tm, vertices_wp, faces_wp, sizes


@pytest.mark.parametrize("mesh_name", BOUNDARY_MESHES)
@pytest.mark.parametrize("method", ["fill_min_weight", "fill_loops_min_weight", "fill_small"])
def test_min_weight_fills_report_provenance(
    request: pytest.FixtureRequest, mesh_name: str, method: str
) -> None:
    """
    Not a library comparison: no reference reports where a fill's elements came from.

    The three entry points of the minimum-weight engine append their patch behind the input, so
    the provenance keeps every input vertex and face as its own source and gives the fill triangles
    none; it must describe the filled mesh, and asking for it must not change the faces.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    n_faces = faces_wp.size // 3
    loops = od.boundary.boundary_loops(vertices_wp, faces_wp)

    def fill(return_provenance: bool) -> Any:
        if method == "fill_min_weight":
            return od.holes.fill_min_weight(
                vertices_wp, faces_wp, return_provenance=return_provenance
            )
        if method == "fill_loops_min_weight":
            return od.holes.fill_loops_min_weight(
                vertices_wp,
                faces_wp,
                loops,
                "plane_normalized",
                True,
                return_provenance=return_provenance,
            )
        return od.holes.fill_small(
            vertices_wp, faces_wp, max_edges=1 << 20, return_provenance=return_provenance
        )

    filled_wp, provenance = fill(True)
    assert np.array_equal(filled_wp.numpy(), fill(False).numpy())
    assert filled_wp.size > faces_wp.size  # non-vacuity: every fixture has a rim to fill
    assert_provenance_describes(
        provenance, vertices_wp, faces_wp, vertices_wp, filled_wp, sourceless=True
    )
    face_index_np = provenance.face_index.numpy()
    assert np.array_equal(face_index_np[:n_faces], np.arange(n_faces))
    assert (face_index_np[n_faces:] == -1).all()


@pytest.mark.parity(
    "fill_small",
    "pymeshfix",
    "pymeshlab",
    benchmarked=False,
    reason="fill_small's benchmark group times ordito alone, and neither reference could carry a "
    "row: fill_small_boundaries is 8-10 % of a pymeshfix round (5.8 ms against 67.9 ms of load on "
    "bunny_decimated, 51.4 against 439.6 on bunny) and a PyTMesh takes exactly one load_array, so "
    "the build cannot leave the timed callable; meshing_close_holes sits behind pymeshlab's own "
    "~0.47 us/vertex MeshSet build. The threshold semantics are pinned here instead.",
)
@pytest.mark.parametrize("max_edges", [9, 10, 15, 16, 24])
def test_fill_small_max_edges_matches_the_edge_count_references(
    device: str, max_edges: int
) -> None:
    """
    Class B: the same loops are filled, after one named transform on pymeshlab's bound.

    ``max_edges`` exists because a **length** threshold is not expressible by two of the three
    references: pymeshfix's ``fill_small_boundaries(nbe, ...)`` and pymeshlab's
    ``meshing_close_holes(maxholesize=...)`` both count boundary edges, and no conversion between
    the two units exists without knowing the rim's sampling.

    The transform is the off-by-one, and it is measured rather than assumed, because the two
    references disagree with each other about it: on a 16-edge rim **pymeshfix fills at ``nbe=16``
    and pymeshlab only at ``maxholesize=17``**. So pymeshfix's bound is inclusive, pymeshlab's is
    exclusive, ordito follows pymeshfix (which is also what its own docstring gets wrong -- it says
    "less than"), and pymeshlab is called at ``max_edges + 1``.

    What is compared is the added-triangle count, which is an exact oracle for *which* loops were
    filled: an ``n``-gon patched without new vertices is ``n - 2`` triangles whatever the
    triangulation, so 8 means the 10-edge rim alone, 22 means both, 0 means neither. The
    triangulations themselves differ -- that is a separate, class-C claim -- and this row says
    nothing about them.

    Non-vacuous at both ends and in the middle: the parametrization straddles both rim sizes (10
    and 16), so two thresholds fill nothing, one fills one rim and two fill both, and a threshold
    rule that ignored its argument would fail at least one.
    """
    holed_tm, vertices_wp, faces_wp, sizes = _two_rims_of_different_edge_count(device)
    n_faces = faces_wp.size // 3
    assert sorted(sizes) == [10, 16]  # the fixture, so the thresholds above straddle both rims
    expected = sum(size - 2 for size in sizes if size <= max_edges)

    filled_wp = od.holes.fill_small(vertices_wp, faces_wp, max_edges=max_edges)

    tin_pmf = trimesh_to_pymeshfix(holed_tm)
    assert tin_pmf.n_faces == n_faces  # the loader left the mesh alone, so counts compare
    assert tin_pmf.n_boundaries == 2
    tin_pmf.fill_small_boundaries(nbe=max_edges, refine=False)
    added_pmf = tin_pmf.n_faces - n_faces

    meshset_pml = trimesh_to_pymeshlab(holed_tm)
    meshset_pml.meshing_close_holes(maxholesize=max_edges + 1, selfintersection=False)
    added_pml = meshset_pml.current_mesh().face_number() - n_faces

    assert filled_wp.size // 3 - n_faces == expected
    assert added_pmf == expected
    assert added_pml == expected


class _FillSmallThresholds(TypedDict, total=False):
    max_perimeter: float
    max_edges: int


@pytest.mark.parametrize(
    "kwargs", [{}, {"max_perimeter": 1.0, "max_edges": 8}], ids=["neither", "both"]
)
def test_fill_small_requires_exactly_one_threshold(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], kwargs: _FillSmallThresholds
) -> None:
    """The documented ``ValueError``, in both directions: no threshold and two."""
    _mesh_tm, mesh_wp = saddle_graded
    with pytest.raises(ValueError, match="exactly one"):
        od.holes.fill_small(mesh_wp.points, mesh_wp.indices, **kwargs)


@pytest.mark.parametrize("hint", ["n_vertices", "mates"])
def test_fill_small_hints_change_no_answer(device: str, hint: str) -> None:
    """
    Ordito against ordito: ``n_vertices=`` and ``mates=`` only spare work.

    The bound orders the rim keys, and any bound above every index orders them alike, so the
    trusted ``vertices.size`` must give the faces the inferred bound gives, bit for bit; the mates
    spare the boundary walk its halfedge pairing. Both rims are filled at ``max_edges=16``, so the
    fill and the walk (where the hints are read) run.
    """
    _holed_tm, vertices_wp, faces_wp, sizes = _two_rims_of_different_edge_count(device)
    assert sorted(sizes) == [10, 16]
    hints: dict[str, Any] = (
        {"n_vertices": vertices_wp.size}
        if hint == "n_vertices"
        else {"mates": od.halfedge.halfedge_mates(faces_wp, vertices_wp.size)}
    )

    inferred_wp = od.holes.fill_small(vertices_wp, faces_wp, max_edges=16)
    given_wp = od.holes.fill_small(vertices_wp, faces_wp, max_edges=16, **hints)

    assert inferred_wp.size - faces_wp.size == 3 * sum(size - 2 for size in sizes)
    assert np.array_equal(given_wp.numpy(), inferred_wp.numpy())


@pytest.mark.parity(
    "fill_min_weight",
    "pymeshfix",
    benchmarked=False,
    reason="fill_small_boundaries is 8-10 % of a pymeshfix round -- 5.8 ms against 67.9 ms of load "
    "on bunny_decimated, 51.4 against 439.6 on bunny -- and a PyTMesh accepts exactly one "
    "load_array, so the build cannot leave the timed callable. A row would report a 90 % load as a "
    "hole fill, which is the failure mode the stitch/meshlib exemption already describes.",
)
# Only ``two_rims``. Not ``saddle_graded``: its one rim is a 132-vertex saddle curve, deep enough
# that any two triangulations of it span different surfaces -- the DP's fill is 0.350 from
# pymeshfix's, and ``fill_fan``'s 0.344 -- so the distance cannot tell a right filler from a wrong
# one; nor ``torus_irregular_holes`` (DP 1.50 mean edges, fan 1.52, cone 1.31). Not the planar
# ``sphere_irregular_cap`` / ``_band`` either: pymeshfix's ear clipping folds 6 of 89 triangles
# back over the cap's non-convex rim (unsigned area 8.61 against the polygon's 8.09), so there it is
# the wrong side -- the DP's fold-free cap is the next test.
@pytest.mark.parametrize("mesh_name", ["two_rims"])
def test_fill_min_weight_matches_pymeshfix(
    request: pytest.FixtureRequest, device: str, mesh_name: str
) -> None:
    """
    Class C (a surface distance): the same patch *surface*, from a genuinely different algorithm.

    It cannot be better than C, and the reason is the algorithm rather than a tolerance. MeshFix
    patches a hole by clipping ears smallest-angle-first -- a greedy in the Barequet-Sharir family
    -- where this runs the minimum-weight interval DP to optimality. Measured on the two-rim
    fixture: both produce 22 triangles and **0 of the 22 are shared**, so no relabelling makes the
    triangulations equal. What *is* comparable is everything else, and all of it is asserted:

    - the patch triangle count is exactly ``B - 2`` per rim on both sides, with no new vertices,
      which excludes a filler that fans through an added apex, that misses a rim, or that patches
      one twice;
    - both results are watertight with Euler characteristic 2, which excludes a self-intersecting
      or non-manifold patch;
    - the two surfaces agree to under 3.5 % of the mean edge length.

    That last bound is where the numbers matter. On the ``two_rims`` case the rims are non-planar,
    the two triangulations genuinely differ in space, and the distance reads **0.00165**, 1.1 % of
    the 0.1508 mean edge. Mutation probes on that same input, replacing the DP with a different
    filler: [`fill_fan`][ordito.holes.fill_fan] measures 0.0309 (20.5 % of the mean edge) and
    [`fill_cone`][ordito.holes.fill_cone] 0.0257 (17.1 %), so the 3.5 % threshold sits 3.2x above
    the agreement and 4.9x below the nearest wrong answer.
    """
    if mesh_name == "two_rims":
        mesh_tm, vertices_wp, faces_wp, _sizes = _two_rims_of_different_edge_count(device)
    else:
        mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
        vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    n_faces = faces_wp.size // 3
    rim_sizes = [loop.size for loop in od.boundary.boundary_loops(vertices_wp, faces_wp)]
    expected = sum(size - 2 for size in rim_sizes)
    mean_edge = float(
        np.linalg.norm(
            mesh_tm.vertices[mesh_tm.edges_unique[:, 0]]
            - mesh_tm.vertices[mesh_tm.edges_unique[:, 1]],
            axis=1,
        ).mean()
    )

    filled_wp = od.holes.fill_min_weight(vertices_wp, faces_wp)
    filled_tm = warp_to_trimesh(vertices_wp, filled_wp)

    tin_pmf = trimesh_to_pymeshfix(mesh_tm)
    assert tin_pmf.n_faces == n_faces  # the loader left the mesh alone, so the counts compare
    assert tin_pmf.n_boundaries == len(rim_sizes)
    tin_pmf.fill_small_boundaries(nbe=0, refine=False)
    vertices_pmf, faces_pmf = pymeshfix_to_numpy(tin_pmf)
    filled_pmf = tm.Trimesh(vertices_pmf, faces_pmf, process=False)

    assert expected > 0  # non-vacuity: there was a hole to fill
    assert faces_pmf.shape[0] - n_faces == expected
    assert vertices_pmf.shape[0] == mesh_tm.vertices.shape[0]
    assert filled_wp.size // 3 - n_faces == expected
    assert filled_tm.is_watertight
    assert filled_pmf.is_watertight
    assert filled_tm.euler_number == 2
    assert filled_pmf.euler_number == 2
    distance = hausdorff_surface_two_sided(
        np.asarray(filled_tm.vertices), filled_tm.faces, vertices_pmf, faces_pmf
    )
    assert distance < 0.035 * mean_edge


@pytest.mark.parametrize("mesh_name", _PLANAR_RIM_MESHES)
def test_fill_min_weight_does_not_fold_a_planar_rim(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Not a library comparison: the DP's cap of a planar rim covers the polygon exactly once.

    A triangulation of a planar loop over its own vertices covers the polygon once exactly when its
    unsigned area equals the polygon's area (the length of the loop's vector area); a triangle
    folded back over the cap adds area twice. Measured on the non-convex rims of
    ``sphere_irregular_cap`` / ``_band``: equal to 2.4e-13 / 3.4e-13 relative. Mutation probe: the
    fan of the same rims, ``B - 2`` triangles over the same vertices, overlaps itself and is 12 % /
    26 % over; pymeshfix's ear clipping folds 6 of the cap's 89 triangles (6.4 % over).
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = mesh_wp.points.numpy().astype(np.float64)
    n_faces = mesh_wp.indices.size // 3
    polygon_area = 0.0
    for loop_wp in od.boundary.boundary_loops(mesh_wp.points, mesh_wp.indices):
        loop = vertices_np[loop_wp.numpy()]
        polygon_area += float(
            np.linalg.norm(0.5 * np.cross(loop, np.roll(loop, -1, axis=0)).sum(0))
        )
    assert polygon_area > 1.0
    cap = od.holes.fill_min_weight(mesh_wp.points, mesh_wp.indices).numpy().reshape(-1, 3)[n_faces:]
    corners = vertices_np[cap]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert np.isclose(0.5 * np.linalg.norm(cross, axis=1).sum(), polygon_area, rtol=1e-9, atol=0.0)


@pytest.mark.parity(
    "fill_smooth_target_edge",
    "pymeshfix",
    benchmarked=False,
    reason="this test calls fill_smooth with no max_edge, so it runs that group's derived "
    "id -- the per-rim target measurement -- and holds the result to pymeshfix's refined "
    "patch. A row would re-time the fill_smooth group, since deriving the target is a stage "
    "of the same call rather than a separable operation.",
)
@pytest.mark.parity(
    "fill_smooth",
    "pymeshfix",
    benchmarked=False,
    reason="the refinement is 8-10 % of a pymeshfix round behind a load that cannot leave the "
    "timed callable (5.8 ms against 67.9 ms on bunny_decimated, 51.4 against 439.6 on bunny), so a "
    "row would price the load. The comparison is a density criterion rather than a cost anyway, "
    "which is what this test records.",
)
@pytest.mark.parity(
    "refine_region_to_density",
    "pymeshfix",
    benchmarked=False,
    reason="pymeshfix performs this refinement only as a stage inside fill_small_boundaries, "
    "behind a load that is ~90 % of the round and cannot be hoisted out of it, so a row would "
    "price the load. The criterion is what is comparable and the refine='density' arm below is "
    "where it lands -- fill_smooth dispatches that arm straight to refine_region_to_density.",
)
# A *convex* planar rim: the surface claim needs a planar one, and the density rule refines
# whatever fill it starts from, so both starting fills must cover the same polygon -- which
# pymeshfix's ear clipping does not on a non-convex rim (6 of 89 triangles folded on
# ``sphere_irregular_cap``; refined surfaces 0.24 / 0.33 apart on the cap / band). Not
# ``saddle_graded``: its two unrefined fills are different surfaces (0.350 apart), so the counts
# there -- 5 555 inserted against pymeshfix's 1 652 -- do not compare one criterion.
@pytest.mark.parametrize("mesh_name", ["convex_irregular_cap", "convex_irregular_band"])
def test_fill_smooth_refinement_matches_pymeshfix(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class C: the same refined surface, and -- under ``refine="density"`` -- a comparable density.

    This row isolates the *refinement* stage, so ordito runs with ``smooth_curvature=False``:
    pymeshfix's ``refine=True`` densifies and Delaunay-flips the patch but never moves it off the
    triangulation it filled, and comparing against ordito's default -- which additionally smooths
    the patch into the surrounding curvature -- would confound two stages. The flag is named for the
    same reason potpourri3d's solvers are constructed with ``use_robust=False``: both sides have to
    be discretizing the same thing.

    With it off the two surfaces are **identical to float noise** -- 5.7e-08 on
    ``convex_irregular_cap`` and 7.1e-08 on ``convex_irregular_band`` -- both watertight with Euler
    characteristic 2. That the numbers are that small rather than merely small is itself the
    finding: these rims are planar sections, so every unmoved refinement of the patch stays in the
    rim plane. The surface assert therefore excludes a refinement that leaves the plane, folds, or
    breaks watertightness, and says nothing about the sampling.

    The sampling is what ``refine`` selects, and it is the reason the density criterion exists.
    Measured as inserted vertices against pymeshfix's (160 on the cap, 266 on the band):

    | ``refine`` | cap | band |
    |---|---|---|
    | ``"max_edge"`` (default) | 1 000, **6.25x** | 1 000, **3.76x** |
    | ``"density"`` | 205, **1.28x** | 234, **0.88x** |

    ``"max_edge"`` bisects against one global target length and over-refines; ``"density"`` splits
    each patch triangle at its centroid only while its own sampling is coarser than the surrounding
    mesh's, which is MeshFix's criterion and lands within 1.3x of its count. The bound asserted here
    is 2x for ``"density"`` and 8x for ``"max_edge"`` (1.3x above its worse reading), which is what
    makes the pair a comparison rather than two independent tolerances -- the default's row is
    recorded, not endorsed, and an over-refinement that grew past it would fail.

    Mutation probe for the surface bound, and it is a large one: ordito's own curvature smoothing
    moves the patch to **161 %** of the mean edge on the cap and 100 % on the band,
    orders of magnitude past the 1e-6 threshold. So the assert is not something any patch of
    roughly the right shape would pass.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = mesh_wp.points.size

    tin_pmf = trimesh_to_pymeshfix(mesh_tm)
    assert tin_pmf.n_points == n_vertices  # the loader left the mesh alone
    tin_pmf.fill_small_boundaries(nbe=0, refine=True)
    vertices_pmf, faces_pmf = pymeshfix_to_numpy(tin_pmf)
    refined_pmf = tm.Trimesh(vertices_pmf, faces_pmf, process=False)
    inserted_pmf = vertices_pmf.shape[0] - n_vertices

    assert inserted_pmf > 0  # non-vacuity: the reference really refined
    assert refined_pmf.is_watertight
    assert refined_pmf.euler_number == 2

    refines: tuple[tuple[Literal["max_edge", "density"], float], ...] = (
        ("density", 2.0),
        ("max_edge", 8.0),
    )
    for refine, ratio_bound in refines:
        refined_wp, refined_faces_wp = od.holes.fill_smooth(
            mesh_wp.points, mesh_wp.indices, smooth_curvature=False, refine=refine
        )
        refined_tm = warp_to_trimesh(refined_wp, refined_faces_wp)
        inserted_wp = refined_wp.size - n_vertices

        assert inserted_wp > 0
        assert inserted_wp / inserted_pmf < ratio_bound, (refine, inserted_wp, inserted_pmf)
        assert refined_tm.is_watertight
        assert refined_tm.euler_number == 2
        assert (
            hausdorff_surface_two_sided(
                np.asarray(refined_tm.vertices), refined_tm.faces, vertices_pmf, faces_pmf
            )
            < 1e-6
        )


# ---------------------------------------------------------------------------
# fill_smooth (MeshLib fillHoleNicely)
# ---------------------------------------------------------------------------


def _mesh_volume_area(vertices_np: np.ndarray, faces_np: np.ndarray) -> tuple[float, float]:
    mesh = tm.Trimesh(vertices_np, faces_np, process=False)
    return float(mesh.volume), float(mesh.area)


def _meshlib_fill_nicely_volume(
    vertices_np: np.ndarray, faces_np: np.ndarray, max_edge: float
) -> float:
    mesh = numpy_to_meshlib(vertices_np, faces_np)
    settings = mm.FillHoleNicelySettings()
    settings.subdivideSettings.maxEdgeLen = max_edge
    for edge in mesh.topology.findHoleRepresentiveEdges():
        mm.fillHoleNicely(mesh, edge, settings)
    verts = mn.getNumpyVerts(mesh)
    faces = mn.getNumpyFaces(mesh.topology)
    return float(tm.Trimesh(verts, faces, process=False).volume)


def test_fill_smooth_invariants(saddle_graded: tuple[tm.Trimesh, wp.Mesh]):
    """
    Not a library comparison: what ``fill_smooth`` must hold whatever it chooses to add.

    No boundary loop left, winding consistent, and the input's vertices unmoved in the prefix
    -- that last separates *filling* from remeshing the whole surface. MeshLab supplies the
    volume comparison in [`test_fill_smooth_statistics_vs_meshlib`]; it cannot supply these,
    because it closes nothing at its own default.
    """
    _, mesh_wp = saddle_graded
    n_v0 = mesh_wp.points.size

    new_vertices, new_faces, patch = od.holes.fill_smooth(
        mesh_wp.points, mesh_wp.indices, return_patch=True
    )
    verts_np = new_vertices.numpy()
    faces_np = new_faces.numpy().reshape(-1, 3)

    assert len(_loop_sizes_of(new_vertices, new_faces)) == 0
    mesh_tm = tm.Trimesh(verts_np, faces_np, process=False)
    assert mesh_tm.is_watertight
    assert mesh_tm.is_winding_consistent
    assert od.validation.is_edge_manifold(new_faces)
    assert int(patch.numpy().sum()) > 0
    assert np.allclose(verts_np[:n_v0], mesh_wp.points.numpy(), atol=1e-6)


def test_fill_smooth_triangulate_only(saddle_graded: tuple[tm.Trimesh, wp.Mesh]):
    _, mesh_wp = saddle_graded
    new_vertices, new_faces = od.holes.fill_smooth(
        mesh_wp.points, mesh_wp.indices, triangulate_only=True
    )
    expected_faces = od.holes.fill_min_weight(mesh_wp.points, mesh_wp.indices)
    assert np.array_equal(new_faces.numpy(), expected_faces.numpy())
    assert np.array_equal(new_vertices.numpy(), mesh_wp.points.numpy())


@pytest.mark.parametrize("method", ["parallel", "meshlib"])
def test_fill_smooth_cones_a_blocked_hole_like_meshlib(
    device: str, method: Literal["parallel", "meshlib"]
) -> None:
    """
    Class A (``od.equality.faces_equal``): a blocked hole is coned as MeshLib's.

    The seven-vertex torus (Csaszar's triangulation, faces ``(i, i + 1, i + 3)`` and
    ``(i, i + 3, i + 2)`` mod 7) joins every pair of its vertices by an edge, so deleting the star
    of vertex 0 opens a hexagonal hole all nine of whose diagonals are mesh edges: every
    triangulation of it repeats one. MeshLib's ``fillHole`` then fills it trivially
    (``fillHoleTrivially``: one vertex at the rim's centroid, one triangle per rim edge), and
    ``fill_smooth(triangulate_only=True)`` must append the same vertex and the same wound
    triangles, where ``fill_min_weight`` leaves the hole open. Both append the new vertex behind
    the input's (vertex 0, unreferenced now, is kept by both), so the indices agree without a map.
    The cross-cap fixture above would be the
    smaller case, but MeshLib's halfedge structure cannot hold a non-orientable surface. Both
    methods cone it; ``method="meshlib"`` also reports the cone vertex as its rim's mean.
    """
    ring = np.arange(7)
    faces_np = np.concatenate(
        [
            np.stack([ring, (ring + 1) % 7, (ring + 3) % 7], axis=1),
            np.stack([ring, (ring + 3) % 7, (ring + 2) % 7], axis=1),
        ]
    ).astype(np.int32)
    faces_np = faces_np[~(faces_np == 0).any(axis=1)]
    angle = 2.0 * np.pi * ring / 7.0
    tube = 2.0 + np.cos(3.0 * angle)
    vertices_np = np.stack(
        [tube * np.cos(angle), tube * np.sin(angle), np.sin(3.0 * angle)], axis=1
    )
    mesh_ml = numpy_to_meshlib(vertices_np, faces_np)
    holes_ml = mesh_ml.topology.findHoleRepresentiveEdges()
    assert len(holes_ml) == 1
    mm.fillHole(mesh_ml, holes_ml[0], mm.FillHoleParams())
    # Unpacked: vertex 0 lost every face with its star, and packing would renumber the rest.
    filled_ml = meshlib_to_trimesh(mesh_ml, pack=False)
    assert filled_ml.vertices.shape[0] == 8, "MeshLib must cone the hexagon"

    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    assert np.array_equal(
        od.holes.fill_min_weight(vertices_wp, faces_wp).numpy(), faces_np.reshape(-1)
    ), "the minimum-weight fill must find the hole blocked"
    if method == "meshlib":
        filled_vertices_wp, filled_faces_wp, provenance = od.holes.fill_smooth(
            vertices_wp, faces_wp, triangulate_only=True, method="meshlib", return_provenance=True
        )
        assert_provenance_describes(
            provenance, vertices_wp, faces_wp, filled_vertices_wp, filled_faces_wp
        )
    else:
        filled_vertices_wp, filled_faces_wp = od.holes.fill_smooth(
            vertices_wp, faces_wp, triangulate_only=True
        )

    assert np.allclose(filled_vertices_wp.numpy(), filled_ml.vertices, rtol=1e-5, atol=1e-5)
    assert od.equality.faces_equal(
        filled_faces_wp,
        wp.array(filled_ml.faces.ravel().astype(np.int32), dtype=wp.int32, device=device),
    )
    assert od.boundary.boundary_loops(filled_vertices_wp, filled_faces_wp) == []


def test_fill_smooth_hints_change_no_answer(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Ordito against ordito: ``n_vertices=`` and ``mates=`` only spare work.

    The saddle's one rim is filled and refined either way, and the hinted call must return the
    vertices and faces the plain one does, bit for bit.
    """
    _mesh_tm, mesh_wp = saddle_graded
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    mates_wp = od.halfedge.halfedge_mates(faces_wp, vertices_wp.size)

    plain_vertices_wp, plain_faces_wp = od.holes.fill_smooth(vertices_wp, faces_wp)
    given_vertices_wp, given_faces_wp = od.holes.fill_smooth(
        vertices_wp, faces_wp, n_vertices=vertices_wp.size, mates=mates_wp
    )
    assert plain_faces_wp.size > faces_wp.size
    assert np.array_equal(given_vertices_wp.numpy(), plain_vertices_wp.numpy())
    assert np.array_equal(given_faces_wp.numpy(), plain_faces_wp.numpy())


# Not ``saddle_graded``: a cap over its saddle-shaped rim lies on both sides of the surface, so the
# enclosed signed volume is a difference of lobes -- ordito's cap encloses 0.186, MeshLib's
# ``fillHoleNicely`` -0.124, with the two caps 0.31 apart (Hausdorff) -- not a scale for a
# relative tolerance.
# ``sphere_irregular_cap``: a volume claim needs a rim whose cap encloses something. Closing
# ``saddle_graded``'s nearly flat saddle rim encloses almost nothing (0.238 against MeshLib's
# -0.086), and on ``sphere_irregular_band`` the two smoothers move apart under refinement
# (5.2 % at ``max_edge=0.3``, 8.5 % at 0.15, against a flat fill 17 % away), so its volume cannot
# tell a right fill from a wrong one.
@pytest.mark.parametrize("mesh_name", ["sphere_irregular_cap"])
@pytest.mark.parity(
    "fill_smooth_target_edge",
    "meshlib",
    benchmarked=False,
    reason="this test passes max_edge=0.3, which is that group's explicit id, and MeshLib is "
    "handed the identical number -- so the pair covers the half the derived row is measured "
    "against. A row would re-time the fill_smooth group under a second name.",
)
@pytest.mark.parity("fill_smooth", "meshlib")
def test_fill_smooth_statistics_vs_meshlib(request: pytest.FixtureRequest, mesh_name: str):
    """
    Class C (a derived scalar): the filled volume, because the two patches share no vertices.

    MeshLab's ``fillHoleNicely`` subdivides and smooths on its own schedule, so no
    correspondence exists between the two caps -- the enclosed volume is the strongest
    comparable quantity, and it excludes a cap that bulges or collapses while still being
    watertight. Measured: 10.533 against MeshLib's 10.346 (1.8 %); the flat minimum-weight fill
    encloses 9.281 (10.3 % off), so the 6 % bound is 3.3x the agreement and fails the flat cap.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = mesh_wp.points.numpy().astype(np.float64)
    faces_np = mesh_wp.indices.numpy().reshape(-1, 3)
    max_edge = 0.3

    new_vertices, new_faces = od.holes.fill_smooth(
        mesh_wp.points, mesh_wp.indices, max_edge=max_edge
    )
    volume_od, _ = _mesh_volume_area(new_vertices.numpy(), new_faces.numpy().reshape(-1, 3))
    volume_ml = _meshlib_fill_nicely_volume(vertices_np, faces_np, max_edge)
    assert np.isclose(volume_od, volume_ml, rtol=0.06)


_FILL_NICELY_METRICS = {
    "circumscribed": lambda mesh_ml, _edge: mm.getCircumscribedMetric(mesh_ml),
    "plane_normalized": mm.getPlaneNormalizedFillMetric,
    "complex_fill": mm.getComplexFillMetric,
    "universal": lambda mesh_ml, _edge: mm.getUniversalMetric(mesh_ml),
    "plane": mm.getPlaneFillMetric,
    "min_area": lambda mesh_ml, _edge: mm.getMinAreaMetric(mesh_ml),
    "min_tri_angle": lambda mesh_ml, _edge: mm.getMinTriAngleMetric(mesh_ml),
    "edge_length": lambda mesh_ml, _edge: mm.getEdgeLengthFillMetric(mesh_ml),
    "max_dihedral": lambda mesh_ml, _edge: mm.getMaxDihedralAngleMetric(mesh_ml),
}


# Four rim shapes: a planar cut rim, the needle-graded saddle's, three holes on a genus-1 surface,
# and a band's two rims. Each case is one fill setting: the triangulation alone, the refinement and
# both smoothing solves at two target lengths (the finer one with the collar), three more metrics
# refined, each with edge terms or a plane of its own, and four more metrics triangulated alone
# (the metric decides only the triangulation; ``min_tri_angle`` has no native DP and takes the
# host one). The ``host`` cases run the five metrics a kernel serves through the host DP instead,
# the path every metric without a kernel takes, so each host term is pinned to the reference too.
# ``max_dihedral`` has its own test below.
@pytest.mark.parametrize(
    "mesh_name",
    ["sphere_irregular_cap", "saddle_graded", "torus_irregular_holes", "sphere_irregular_band"],
)
@pytest.mark.parametrize(
    ("metric", "max_edge", "triangulate_only", "natural_smooth", "host_dp"),
    [
        pytest.param("circumscribed", 0.3, True, False, False, id="triangulation"),
        pytest.param("circumscribed", 0.3, False, False, False, id="refined"),
        pytest.param("circumscribed", 0.15, False, True, False, id="fine-natural"),
        pytest.param("plane_normalized", 0.3, False, False, False, id="plane_normalized"),
        pytest.param("complex_fill", 0.3, False, False, False, id="complex_fill"),
        pytest.param("universal", 0.3, False, False, False, id="universal"),
        pytest.param("plane", 0.3, True, False, False, id="plane"),
        pytest.param("min_area", 0.3, True, False, False, id="min_area"),
        pytest.param("min_tri_angle", 0.3, True, False, False, id="min_tri_angle"),
        pytest.param("edge_length", 0.3, True, False, False, id="edge_length"),
        pytest.param("circumscribed", 0.3, True, False, True, id="host-circumscribed"),
        pytest.param("plane", 0.3, True, False, True, id="host-plane"),
        pytest.param("plane_normalized", 0.3, True, False, True, id="host-plane_normalized"),
        pytest.param("min_area", 0.3, True, False, True, id="host-min_area"),
        pytest.param("edge_length", 0.3, True, False, True, id="host-edge_length"),
        pytest.param("complex_fill", 0.3, True, False, True, id="host-complex_fill"),
    ],
)
@pytest.mark.parity("fill_smooth_meshlib", "meshlib")
def test_fill_smooth_meshlib_method_matches_meshlib(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    mesh_name: str,
    metric: str,
    max_edge: float,
    triangulate_only: bool,
    natural_smooth: bool,
    host_dp: bool,
) -> None:
    """
    Class A against ``fillHoleNicely`` called on every hole: equal meshes up to numbering.

    ``method="meshlib"`` runs that library's pipeline -- its numbering of the input's edges, its
    sub-sampled interval DP, its longest-edge queue with ties to the higher edge id, its flip fan
    around each new vertex, its two smoothing solves -- so the two meshes agree vertex for vertex
    and face for face ([`meshes_allclose`][ordito.equality.meshes_allclose]); the patch faces
    count what the reference returned for each hole. Without its builder's numbering the
    queue's ties went elsewhere on the scrambled fixtures, whose faces the builder links out of
    order (60-80 % of edge ids differed from first-face order).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh_ml = trimesh_to_meshlib(mesh_tm)
    settings_ml = mm.FillHoleNicelySettings()
    settings_ml.subdivideSettings.maxEdgeLen = max_edge
    settings_ml.triangulateOnly = triangulate_only
    settings_ml.smoothSettings.naturalSmooth = natural_smooth
    n_patch_ml = 0
    for edge_ml in mesh_ml.topology.findHoleRepresentiveEdges():
        settings_ml.triangulateParams.metric = _FILL_NICELY_METRICS[metric](mesh_ml, edge_ml)
        n_patch_ml += mm.fillHoleNicely(mesh_ml, edge_ml, settings_ml).count()
    filled_ml = meshlib_to_trimesh(mesh_ml)

    if host_dp:
        monkeypatch.setattr(_serial_mesh, "fill_metric", _without_kernel(_serial_mesh.fill_metric))
    vertices_wp, faces_wp, patch_wp = od.holes.fill_smooth(
        mesh_wp.points,
        mesh_wp.indices,
        metric,
        triangulate_only=triangulate_only,
        max_edge=max_edge,
        natural_smooth=natural_smooth,
        method="meshlib",
        return_patch=True,
    )
    assert n_patch_ml > 0  # non-vacuity: the reference patched something
    assert len(filled_ml.faces) > len(mesh_tm.faces)
    assert int(patch_wp.numpy().sum()) == n_patch_ml
    filled_ml_wp = numpy_to_warp(filled_ml.vertices, filled_ml.faces, mesh_wp.points.device)
    assert od.equality.meshes_allclose(vertices_wp, faces_wp, *filled_ml_wp)


def _no_splits(settings_ml: mm.FillHoleNicelySettings) -> None:
    settings_ml.subdivideSettings.maxEdgeSplits = 0


def _no_smooth_boundary(settings_ml: mm.FillHoleNicelySettings) -> None:
    settings_ml.triangulateParams.smoothBd = False


def _unit_weights(settings_ml: mm.FillHoleNicelySettings) -> None:
    settings_ml.smoothSettings.edgeWeights = mm.EdgeWeights.Unit


def _multiple_edges_kept(settings_ml: mm.FillHoleNicelySettings) -> None:
    settings_ml.triangulateParams.multipleEdgesResolveMode = getattr(
        mm.FillHoleParams.MultipleEdgesResolveMode, "None"
    )


# Each option ``fill_smooth`` passes on to the reference's settings, away from its default.
_FILL_NICELY_OPTIONS = {
    "no_splits": _no_splits,
    "no_smooth_boundary": _no_smooth_boundary,
    "unit_weights": _unit_weights,
    "multiple_edges_kept": _multiple_edges_kept,
}


@pytest.mark.parametrize("option", list(_FILL_NICELY_OPTIONS))
@pytest.mark.parity("fill_smooth_meshlib", "meshlib")
def test_fill_smooth_meshlib_method_options_match_meshlib(device: str, option: str) -> None:
    """
    Class A against ``fillHoleNicely`` under each option away from its default.

    No edge splits (the patch stays the triangulation, then is smoothed), no boundary smoothing
    (the DP's ``smoothBd`` and the fairing pass both off), uniform edge weights in the smoothing
    solves, and repeated edges left to the DP rather than resolved. Equal meshes up to numbering,
    the patch faces counted, on a coarse sphere with a large and a small hole; each option but the
    last also moves the answer off the default one (no chord of these holes repeats an edge, so
    the last checks only that the DP's unguarded path agrees).
    """
    sphere_tm = tm.creation.icosphere(subdivisions=3)
    centres_np = sphere_tm.triangles_center
    keep_np = (centres_np[:, 2] < 0.6) & (
        np.linalg.norm(centres_np - [0.9, 0.0, -0.3], axis=1) > 0.35
    )
    mesh_tm = float32_trimesh(
        cast(tm.Trimesh, sphere_tm.submesh([np.flatnonzero(keep_np)], append=True))
    )
    mesh_ml = trimesh_to_meshlib(mesh_tm)
    settings_ml = mm.FillHoleNicelySettings()
    settings_ml.subdivideSettings.maxEdgeLen = 0.15
    _FILL_NICELY_OPTIONS[option](settings_ml)
    holes_ml = mesh_ml.topology.findHoleRepresentiveEdges()
    assert len(holes_ml) == 2
    n_patch_ml = 0
    for edge_ml in holes_ml:
        settings_ml.triangulateParams.metric = mm.getCircumscribedMetric(mesh_ml)
        n_patch_ml += mm.fillHoleNicely(mesh_ml, edge_ml, settings_ml).count()
    filled_ml = meshlib_to_trimesh(mesh_ml)
    assert n_patch_ml > 0  # non-vacuity: the reference patched both holes

    vertices_wp, faces_wp, patch_wp = od.holes.fill_smooth(
        *numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device),
        "circumscribed",
        max_edge=0.15,
        max_edge_splits=0 if option == "no_splits" else 1000,
        edge_weights="unit" if option == "unit_weights" else "cotan",
        resolve_multiple_edges=option != "multiple_edges_kept",
        smooth_boundary=option != "no_smooth_boundary",
        method="meshlib",
        return_patch=True,
    )
    assert int(patch_wp.numpy().sum()) == n_patch_ml
    assert od.equality.meshes_allclose(
        vertices_wp, faces_wp, *numpy_to_warp(filled_ml.vertices, filled_ml.faces, device)
    )
    if option == "multiple_edges_kept":
        return  # no chord of these holes repeats an edge: the answer is the default one
    # The option is seen: the default settings give another mesh.
    assert not od.equality.meshes_allclose(
        vertices_wp,
        faces_wp,
        *od.holes.fill_smooth(
            *numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device),
            "circumscribed",
            max_edge=0.15,
            method="meshlib",
        ),
    )


@pytest.mark.parity("fill_smooth_meshlib", "meshlib")
def test_fill_smooth_meshlib_method_keeps_a_trailing_unused_vertex(device: str) -> None:
    """
    Class B against ``fillHoleNicely``: equal meshes once ordito's kept unused vertex is removed.

    An input vertex no face names, last in the array, is kept where it is, and the patch's new
    vertices are numbered after it. MeshLib's topology ends at the last vertex a face names, so
    its first new vertex takes the unused one's slot instead; dropping that vertex from ordito's
    answer (and renumbering the faces past it) is the whole transform.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=2)
    cap_tm = cast(
        tm.Trimesh,
        sphere_tm.submesh([np.flatnonzero(sphere_tm.triangles_center[:, 2] < 0.7)], append=True),
    )
    unused = len(cap_tm.vertices)
    vertices_np = np.vstack([cap_tm.vertices, [[5.0, 5.0, 5.0]]]).astype(np.float32)
    faces_np = np.asarray(cap_tm.faces, dtype=np.int32)
    mesh_ml = numpy_to_meshlib(vertices_np, faces_np)
    settings_ml = mm.FillHoleNicelySettings()
    settings_ml.subdivideSettings.maxEdgeLen = 0.3
    for edge_ml in mesh_ml.topology.findHoleRepresentiveEdges():
        settings_ml.triangulateParams.metric = mm.getCircumscribedMetric(mesh_ml)
        mm.fillHoleNicely(mesh_ml, edge_ml, settings_ml)
    filled_ml = meshlib_to_trimesh(mesh_ml)
    assert len(filled_ml.vertices) > unused  # non-vacuity: the patch added vertices

    filled_vertices_wp, filled_faces_wp = od.holes.fill_smooth(
        *numpy_to_warp(vertices_np, faces_np, device), max_edge=0.3, method="meshlib"
    )
    filled_vertices_np = filled_vertices_wp.numpy()
    filled_faces_np = filled_faces_wp.numpy().reshape(-1, 3)
    assert np.array_equal(filled_vertices_np[unused], [5.0, 5.0, 5.0])
    assert not (filled_faces_np == unused).any()
    assert od.equality.meshes_allclose(
        *numpy_to_warp(
            np.delete(filled_vertices_np, unused, axis=0),
            np.where(filled_faces_np > unused, filled_faces_np - 1, filled_faces_np),
            device,
        ),
        *numpy_to_warp(filled_ml.vertices, filled_ml.faces, device),
    )


def _without_kernel(
    fill_metric: Callable[..., _serial_mesh.Metric],
) -> Callable[..., _serial_mesh.Metric]:
    """Wrap ``_serial_mesh.fill_metric`` so every metric it returns takes the host DP."""

    def host(*args: Any) -> _serial_mesh.Metric:
        return fill_metric(*args)._replace(kernel_id=-1)

    return host


@pytest.mark.parametrize(
    "mesh_name",
    ["sphere_irregular_cap", "saddle_graded", "torus_irregular_holes", "sphere_irregular_band"],
)
@pytest.mark.parity("fill_smooth_meshlib", "meshlib")
def test_fill_smooth_meshlib_max_dihedral_reaches_meshlibs_minimax(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class C against ``fillHoleNicely`` under ``getMaxDihedralAngleMetric``: the same minimax.

    The metric combines by ``max``, so many triangulations of a rim share the optimum, and which
    one the DP keeps turns on the last ulp of each edge's ``float32`` ``atan2``: NumPy's and
    glibc's differ by one on some needle edges, and on ``saddle_graded`` 21 of the 130 patch faces
    differ (the other three rims are equal meshes). The objective itself -- the largest dihedral
    angle at a patch edge -- is what both minimize, so it is compared: equal to ``1e-9`` here.
    Excludes a DP that combines by sum (mutation probe: the largest dihedral rises by 0.32 to
    0.61 rad on all four rims) or keeps a worse apex, and a different face count.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh_ml = trimesh_to_meshlib(mesh_tm)
    settings_ml = mm.FillHoleNicelySettings()
    settings_ml.triangulateOnly = True
    for edge_ml in mesh_ml.topology.findHoleRepresentiveEdges():
        settings_ml.triangulateParams.metric = mm.getMaxDihedralAngleMetric(mesh_ml)
        mm.fillHoleNicely(mesh_ml, edge_ml, settings_ml)
    filled_ml = meshlib_to_trimesh(mesh_ml)

    vertices_wp, faces_wp = od.holes.fill_smooth(
        mesh_wp.points, mesh_wp.indices, "max_dihedral", triangulate_only=True, method="meshlib"
    )
    n_faces = len(mesh_tm.faces)
    assert len(filled_ml.faces) > n_faces  # non-vacuity: the reference patched something
    assert faces_wp.size // 3 == len(filled_ml.faces)
    assert np.isclose(
        _largest_patch_dihedral(vertices_wp.numpy(), faces_wp.numpy().reshape(-1, 3), n_faces),
        _largest_patch_dihedral(filled_ml.vertices, filled_ml.faces, n_faces),
        rtol=0.0,
        atol=1e-9,
    )


def _largest_patch_dihedral(vertices_np: np.ndarray, faces_np: np.ndarray, n_input: int) -> float:
    """Return the largest dihedral angle at an edge touching a face appended after ``n_input``."""
    mesh_tm = tm.Trimesh(vertices_np, faces_np, process=False)
    at_patch = (mesh_tm.face_adjacency >= n_input).any(axis=1)
    return float(mesh_tm.face_adjacency_angles[at_patch].max())


def test_meshlib_methods_reject_what_they_cannot_reproduce(
    torus_irregular_holes: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: the ``method="meshlib"`` guards, each reached, and one hint.

    An unknown method, the density refinement (the reference refines by edge length alone), an
    index past the vertices, a mask of the wrong length, a bridge edge off the rim, and a triangle
    list the reference's half-edge builder cannot link (a fourth face on an edge of a tetrahedron)
    all raise. ``preserve_largest_hole`` leaves exactly one of the torus's three holes open.
    """
    _, mesh_wp = torus_irregular_holes
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    device = vertices_wp.device
    with pytest.raises(ValueError, match="method"):
        od.holes.fill_smooth(vertices_wp, faces_wp, method="ordito")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="edge length"):
        od.holes.fill_smooth(vertices_wp, faces_wp, method="meshlib", refine="density")
    with pytest.raises(ValueError, match="method"):
        od.holes.stitch_smooth(
            vertices_wp,
            faces_wp,
            vertices_wp,
            faces_wp,
            method="ordito",  # pyright: ignore[reportArgumentType]
        )
    with pytest.raises(ValueError, match="index outside"):
        od.holes.fill_smooth(
            vertices_wp, faces_wp, method="meshlib", n_vertices=vertices_wp.size - 1
        )
    with pytest.raises(ValueError, match="one entry per face"):
        od.holes.refill_region(
            vertices_wp, faces_wp, wp.zeros(3, dtype=wp.bool, device=device), method="meshlib"
        )
    interior = [int(v) for v in faces_wp.numpy()[:2]]
    rim_np = od.boundary.oriented_boundary_edges(vertices_wp, faces_wp).numpy()
    with pytest.raises(ValueError, match="boundary edges"):
        od.holes.bridge_edges_smooth(
            vertices_wp,
            faces_wp,
            (interior[0], interior[1]),
            (int(rim_np[0][0]), int(rim_np[0][1])),
            0.1,
            validate=False,
            method="meshlib",
        )
    tetra_wp = wp.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
        dtype=wp.vec3,
        device=device,
    )
    fins_wp = wp.array([0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 1, 4], dtype=wp.int32, device=device)
    with pytest.raises(ValueError, match="manifold"):
        od.holes.fill_smooth(tetra_wp, fins_wp, method="meshlib")

    kept_wp, kept_faces_wp = od.holes.fill_smooth(
        vertices_wp, faces_wp, method="meshlib", preserve_largest_hole=True
    )
    assert len(od.boundary.boundary_loops(vertices_wp, faces_wp)) == 3
    assert len(od.boundary.boundary_loops(kept_wp, kept_faces_wp)) == 1


@pytest.mark.parity("refill_region", "meshlib")
def test_refill_region_matches_meshlib(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class A on the triangulation, Class C on the refinement: the same patch as ``patchMesh``.

    MeshLib's ``patchMesh`` is this operation -- delete a face region, fill the hole nicely -- and
    it triangulates with ``fillHole``'s default, the circumscribed-circle metric, so ordito is asked
    for ``metric="circumscribed"``. In ``triangulateOnly`` mode the two then return the identical
    triangles, compared as sets of corner positions: the minimum-weight DP has one answer and both
    find it. Under ordito's default ``plane_normalized`` 18 of the 930 faces differ (a different
    objective, which a regular icosphere happened to hide).

    The region is the 94 faces within 1.6 of ``sphere_irregular``'s highest face centre, one
    30-edge rim. With refinement on, the two diverge by *density* rather than by shape -- each
    subdivides on its own schedule -- so that half is the enclosed volume, which both bring back
    towards the original (measured 21.572: refined 19.845 against MeshLib's 19.740, 0.5 % apart,
    flat 18.939). The refined patch being *nearer* the original than the flat one is what matters,
    and is asserted.

    Sealed means closed and edge-manifold, not free of self-intersections: on a bumpy surface a cap
    can pass through a neighbouring bump, and both libraries' caps do at some radii (ordito's
    refined one at 1.2, where a patch triangle over three rim vertices crosses a kept face;
    MeshLib's at 1.4; both flat ones at 1.4 and 1.6). Nothing folds inside a patch.

    ``patchMesh`` mutates its mesh, so each mode gets a fresh one.
    """
    mesh_tm, mesh_wp = sphere_irregular
    n_faces = mesh_tm.faces.shape[0]
    centres = np.asarray(mesh_tm.triangles_center)
    region_np = np.linalg.norm(centres - centres[np.argmax(centres[:, 2])], axis=1) < 1.6
    assert 0 < int(region_np.sum()) < n_faces
    region_wp = wp.array(region_np, dtype=wp.bool, device=mesh_wp.points.device)
    volume_before = float(od.measures.volume(mesh_wp.points, mesh_wp.indices))

    flat_vertices_wp, flat_faces_wp = od.holes.refill_region(
        mesh_wp.points, mesh_wp.indices, region_wp, triangulate_only=True, metric="circumscribed"
    )
    mesh_flat_ml = trimesh_to_meshlib(mesh_tm)
    region_flat_ml = mm.FaceBitSet(numpy_to_meshlib_bitset(region_np))
    region_flat_ml.resize(n_faces)
    flat_settings_ml = mm.FillHoleNicelySettings()
    flat_settings_ml.triangulateOnly = True
    patch_flat_ml = mm.patchMesh(mesh_flat_ml, region_flat_ml, flat_settings_ml)
    flat_ml = meshlib_to_trimesh(mesh_flat_ml)

    assert patch_flat_ml.count() > 0  # non-vacuity: the reference filled something
    assert flat_vertices_wp.size == flat_ml.vertices.shape[0]
    assert flat_faces_wp.size // 3 == flat_ml.faces.shape[0]
    flat_corners = flat_vertices_wp.numpy().astype(np.float64)[flat_faces_wp.numpy().reshape(-1, 3)]
    assert _triangle_set(flat_corners) == _triangle_set(np.asarray(flat_ml.triangles))
    assert od.validation.is_edge_manifold(flat_faces_wp, allow_boundary_edges=False)

    refined_vertices_wp, refined_faces_wp = od.holes.refill_region(
        mesh_wp.points, mesh_wp.indices, region_wp, metric="circumscribed"
    )
    mesh_refined_ml = trimesh_to_meshlib(mesh_tm)
    region_refined_ml = mm.FaceBitSet(numpy_to_meshlib_bitset(region_np))
    region_refined_ml.resize(n_faces)
    mm.patchMesh(mesh_refined_ml, region_refined_ml, mm.FillHoleNicelySettings())
    refined_ml = meshlib_to_trimesh(mesh_refined_ml)

    # An explicit target edge length in place of the rim's mean: half the mesh's mean edge
    # refines the patch further than the derived target.
    finer_vertices_wp, finer_faces_wp = od.holes.refill_region(
        mesh_wp.points,
        mesh_wp.indices,
        region_wp,
        metric="circumscribed",
        max_edge=0.5 * float(od.edges.mean_edge_length(mesh_wp.points, mesh_wp.indices)),
    )
    assert finer_faces_wp.size > refined_faces_wp.size
    assert od.validation.is_edge_manifold(finer_faces_wp, allow_boundary_edges=False)
    assert finer_vertices_wp.size > refined_vertices_wp.size

    volume_flat = float(od.measures.volume(flat_vertices_wp, flat_faces_wp))
    volume_refined = float(od.measures.volume(refined_vertices_wp, refined_faces_wp))
    assert np.isclose(volume_refined, refined_ml.volume, rtol=0.016)  # 3x the measured 0.53 %
    # The refinement is worth having: it recovers curvature the flat cap loses.
    assert abs(volume_refined - volume_before) < abs(volume_flat - volume_before)
    assert od.validation.is_edge_manifold(refined_faces_wp, allow_boundary_edges=False)


# The region is the faces within ``radius`` of the highest face centre: a cap of the bumpy closed
# sphere at two sizes, a patch reaching the saddle's rim (the region's boundary then runs along the
# mesh's own), and a patch of the holed torus; the smaller cap also at a target edge length passed
# rather than derived from its rim.
@pytest.mark.parametrize(
    ("mesh_name", "radius", "max_edge"),
    [
        ("sphere_irregular", 1.6, None),
        ("sphere_irregular", 1.2, None),
        ("sphere_irregular", 1.2, 0.2),
        ("saddle_graded", 0.4, None),
        ("torus_irregular_holes", 0.8, None),
    ],
)
@pytest.mark.parametrize("triangulate_only", [True, False])
@pytest.mark.parity("refill_region_meshlib", "meshlib")
def test_refill_region_meshlib_method_matches_meshlib(
    request: pytest.FixtureRequest,
    mesh_name: str,
    radius: float,
    max_edge: float | None,
    triangulate_only: bool,
) -> None:
    """
    Class A against ``patchMesh``: equal meshes up to numbering, the patch faces counted.

    ``method="meshlib"`` deletes the region keeping its boundary loops (in that library's edge
    order, cut at repeated vertices), then patches each loop from its first edge with the target
    1.5 times its own mean edge length, so the two meshes agree vertex for vertex and face for face.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    centres_np = np.asarray(mesh_tm.triangles_center)
    region_np = (
        np.linalg.norm(centres_np - centres_np[np.argmax(centres_np[:, 2])], axis=1) < radius
    )
    assert 0 < int(region_np.sum()) < len(mesh_tm.faces)
    mesh_ml = trimesh_to_meshlib(mesh_tm)
    region_ml = mm.FaceBitSet(numpy_to_meshlib_bitset(region_np))
    region_ml.resize(len(mesh_tm.faces))
    settings_ml = mm.FillHoleNicelySettings()
    settings_ml.triangulateOnly = triangulate_only
    if max_edge is not None:
        settings_ml.subdivideSettings.maxEdgeLen = max_edge
    n_patch_ml = mm.patchMesh(mesh_ml, region_ml, settings_ml).count()
    patched_ml = meshlib_to_trimesh(mesh_ml)

    vertices_wp, faces_wp, patch_wp = od.holes.refill_region(
        mesh_wp.points,
        mesh_wp.indices,
        wp.array(region_np, dtype=wp.bool, device=mesh_wp.points.device),
        "circumscribed",
        triangulate_only=triangulate_only,
        max_edge=max_edge,
        method="meshlib",
        return_patch=True,
    )
    assert n_patch_ml > 0  # non-vacuity: the reference patched the region
    assert int(patch_wp.numpy().sum()) == n_patch_ml
    patched_ml_wp = numpy_to_warp(patched_ml.vertices, patched_ml.faces, mesh_wp.points.device)
    assert od.equality.meshes_allclose(vertices_wp, faces_wp, *patched_ml_wp)


@pytest.mark.parametrize("region", ["all_but_a_bowtie", "everything"])
@pytest.mark.parametrize("triangulate_only", [True, False])
@pytest.mark.parity("refill_region_meshlib", "meshlib")
def test_refill_region_meshlib_method_matches_meshlib_on_degenerate_regions(
    device: str, region: str, triangulate_only: bool
) -> None:
    """
    Class A against ``patchMesh`` on regions whose rims are not simple loops.

    ``all_but_a_bowtie`` deletes a closed sphere but two faces meeting at one vertex only: the
    region's boundary is one loop through that vertex twice, cut there into loops that are
    refilled in turn (a loop the earlier fills already closed is skipped). ``everything`` is the
    whole of an open hemisphere: its one rim is the mesh's own, with no face outside, so nothing
    is refilled and nothing is left. Equal meshes up to numbering, the patch faces counted.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=2)
    if region == "all_but_a_bowtie":
        mesh_tm = float32_trimesh(sphere_tm)
        faces_np = np.asarray(mesh_tm.faces)
        fan = np.flatnonzero((faces_np == 0).any(axis=1))
        second = next(f for f in fan[1:] if len(set(faces_np[fan[0]]) & set(faces_np[f])) == 1)
        region_np = ~np.isin(np.arange(len(faces_np)), [fan[0], second])
    else:
        lower = np.flatnonzero(sphere_tm.triangles_center[:, 2] < 0.0)
        mesh_tm = float32_trimesh(cast(tm.Trimesh, sphere_tm.submesh([lower], append=True)))
        faces_np = np.asarray(mesh_tm.faces)
        region_np = np.ones(len(faces_np), dtype=bool)
    mesh_ml = trimesh_to_meshlib(mesh_tm)
    region_ml = mm.FaceBitSet(numpy_to_meshlib_bitset(region_np))
    region_ml.resize(len(faces_np))
    settings_ml = mm.FillHoleNicelySettings()
    settings_ml.triangulateOnly = triangulate_only
    n_patch_ml = mm.patchMesh(mesh_ml, region_ml, settings_ml).count()
    patched_ml = meshlib_to_trimesh(mesh_ml)
    if region == "everything":
        assert (n_patch_ml, len(patched_ml.faces)) == (0, 0)
    else:  # non-vacuity: both triangles were refilled
        assert n_patch_ml >= 2

    vertices_wp, faces_wp, patch_wp = od.holes.refill_region(
        *numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device),
        wp.array(region_np, dtype=wp.bool, device=device),
        "circumscribed",
        triangulate_only=triangulate_only,
        method="meshlib",
        return_patch=True,
    )
    assert int(patch_wp.numpy().sum()) == n_patch_ml
    assert od.equality.meshes_allclose(
        vertices_wp, faces_wp, *numpy_to_warp(patched_ml.vertices, patched_ml.faces, device)
    )


def _triangle_set(corners: np.ndarray) -> set[tuple[tuple[float, ...], ...]]:
    """Triangles as order-free sets of corner positions, rounded to ``float32``'s precision."""
    return {
        tuple(sorted(tuple(np.round(corner, 5).tolist()) for corner in triangle))
        for triangle in corners
    }


def test_refill_region_leaves_an_untouched_mesh_alone(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: an empty region, and one whose removal opens no *new* rim.

    Both must return the surviving mesh with an all-``False`` patch rather than filling something.
    The second case is the one worth pinning: deleting a face that lies on the saddle's existing
    rim extends that rim, and the extension *is* reported as a loop -- so this asserts the opposite
    case, an empty mask, where nothing is deleted and nothing may be filled. A version that filled
    the input's own rim here would look like a working hole-filler and be the wrong function.
    """
    mesh_tm, mesh_wp = saddle_graded
    n_faces = mesh_tm.faces.shape[0]
    empty_wp = wp.zeros(n_faces, dtype=wp.bool, device=mesh_wp.points.device)

    vertices_wp, faces_wp, patch_wp = od.holes.refill_region(
        mesh_wp.points, mesh_wp.indices, empty_wp, return_patch=True
    )
    assert faces_wp.size // 3 == n_faces
    assert not bool(patch_wp.numpy().any())
    # With the provenance too: every face is its own source, and no vertex is new.
    *patched, provenance = od.holes.refill_region(
        mesh_wp.points, mesh_wp.indices, empty_wp, return_patch=True, return_provenance=True
    )
    assert np.array_equal(patched[1].numpy(), faces_wp.numpy())
    assert not bool(patched[2].numpy().any())
    assert np.array_equal(provenance.face_index.numpy(), np.arange(n_faces))
    assert np.allclose(vertices_wp.numpy(), mesh_wp.points.numpy())
    # Still open: the rim it arrived with is untouched.
    assert int(od.boundary.boundary_edges(vertices_wp, faces_wp).shape[0]) > 0

    with pytest.raises(ValueError, match="one entry per face"):
        od.holes.refill_region(
            mesh_wp.points,
            mesh_wp.indices,
            wp.zeros(3, dtype=wp.bool, device=mesh_wp.points.device),
        )


def test_fill_smooth_natural_smooth(device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]):
    """
    Not a library comparison: ``natural_smooth`` must blend the patch into the rim it meets.

    The claim is about the *rim*, which no reference exposes separately: with the flag on,
    curvature continues across the boundary instead of creasing there. trimesh supplies only
    the surface geometry the assertion is computed from.
    """
    sphere, _sphere_wp = sphere_irregular
    hemi = sphere.slice_plane(
        plane_origin=np.zeros(3), plane_normal=np.array([0.0, 0.0, 1.0]), cap=False
    )
    hemi.merge_vertices()
    vertices_np = np.ascontiguousarray(hemi.vertices.astype(np.float64))
    faces_np = np.ascontiguousarray(hemi.faces.astype(np.int32).reshape(-1))
    v_wp, f_wp = numpy_to_warp(vertices_np, faces_np, device)
    n_v0 = len(vertices_np)

    verts_off = od.holes.fill_smooth(v_wp, f_wp, natural_smooth=False)[0].numpy()
    verts_on = od.holes.fill_smooth(v_wp, f_wp, natural_smooth=True)[0].numpy()

    # naturalSmooth grows a collar past the rim, so some original vertices move.
    disp = np.linalg.norm(verts_off[:n_v0] - verts_on[:n_v0], axis=1)
    assert int((disp > 1e-5).sum()) > 0

    _, new_faces = od.holes.fill_smooth(v_wp, f_wp, natural_smooth=True)
    mesh_tm = tm.Trimesh(verts_on, new_faces.numpy().reshape(-1, 3), process=False)
    assert mesh_tm.is_watertight
    assert mesh_tm.is_winding_consistent


# ---------------------------------------------------------------------------
# empty mesh / already-watertight mesh, across every hole-filling operator
# ---------------------------------------------------------------------------

# (name, callable) pairs; each callable takes (vertices, faces) and returns the tuple of arrays
# the wrapper produces -- fill_fan and fill_min_weight return faces only, fill_cone and
# fill_smooth return (vertices, faces).
_HOLE_FILL_CASES = [
    ("fill_fan", lambda v, f: (od.holes.fill_fan(v, f),)),
    ("fill_cone", lambda v, f: od.holes.fill_cone(v, f)),
    ("fill_min_weight", lambda v, f: (od.holes.fill_min_weight(v, f),)),
    ("fill_smooth", lambda v, f: od.holes.fill_smooth(v, f)),
]

# The same callables paired with what each must equal on an already-watertight mesh -- faces
# alone for the single-output wrappers, (vertices, faces) for the pair-output ones -- so the
# comparison never has to infer which reference goes with which result from its length.
_HOLE_FILL_WATERTIGHT_CASES = [
    ("fill_fan", lambda v, f: (od.holes.fill_fan(v, f),), lambda v, f: (f,)),
    ("fill_cone", lambda v, f: od.holes.fill_cone(v, f), lambda v, f: (v, f)),
    ("fill_min_weight", lambda v, f: (od.holes.fill_min_weight(v, f),), lambda v, f: (f,)),
    ("fill_smooth", lambda v, f: od.holes.fill_smooth(v, f), lambda v, f: (v, f)),
    ("fill_small", lambda v, f: (od.holes.fill_small(v, f, 1e9),), lambda v, f: (f,)),
]


@pytest.mark.parametrize(
    ("hole_fill_fn", "reference_fn"),
    [case[1:] for case in _HOLE_FILL_WATERTIGHT_CASES],
    ids=[case[0] for case in _HOLE_FILL_WATERTIGHT_CASES],
)
def test_holes_watertight_mesh_is_unchanged(
    hole_fill_fn: Callable[[wp.array[wp.vec3], wp.array[wp.int32]], tuple[wp.array[Any], ...]],
    reference_fn: Callable[[wp.array[wp.vec3], wp.array[wp.int32]], tuple[wp.array[Any], ...]],
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: an already-closed mesh has no hole for any of these to fill.

    Each result is a copy, never the caller's own buffer, so a caller may edit it freely.
    """
    _, mesh_wp = sphere_irregular
    result = hole_fill_fn(mesh_wp.points, mesh_wp.indices)
    expected = reference_fn(mesh_wp.points, mesh_wp.indices)
    for got_wp, expected_wp in zip(result, expected, strict=True):
        assert np.array_equal(got_wp.numpy(), expected_wp.numpy())
        assert got_wp.ptr != expected_wp.ptr


# fill_smooth carries no empty-mesh case: unlike the other three, nothing in its own test file
# ever exercised it on a zero-face mesh, and this merge is a consolidation, not new coverage.
@pytest.mark.parametrize(
    "hole_fill_fn",
    [case[1] for case in _HOLE_FILL_CASES if case[0] != "fill_smooth"],
    ids=[case[0] for case in _HOLE_FILL_CASES if case[0] != "fill_smooth"],
)
def test_holes_empty_mesh_is_a_noop(
    device: str,
    hole_fill_fn: Callable[[wp.array[wp.vec3], wp.array[wp.int32]], tuple[wp.array[Any], ...]],
) -> None:
    """Not a library comparison: every output array stays empty on a zero-face mesh."""
    vertices = warp_empty(0, wp.vec3, device)
    faces = warp_empty(0, wp.int32, device)
    for result_wp in hole_fill_fn(vertices, faces):
        assert result_wp.size == 0


# --- Stitching two open meshes across one boundary loop each ----------------------------------


def _cone(
    n: int,
    apex_z: float,
    rim_z: float,
    radius: float = 1.0,
    phase: float = 0.0,
    center_x: float = 0.0,
):
    """
    Open triangle-fan cone: an apex plus one rim circle. Its boundary is the rim loop.

    Returns ``(vertices_np, faces_np)`` with vertex 0 the apex and vertices ``1..n`` the rim,
    wound so the surface is consistently oriented. ``center_x`` shifts the rim laterally, which
    makes the two-rim correspondence non-monotone and exercises the LIS correction.
    """
    angles = phase + np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    rim = np.column_stack(
        [center_x + radius * np.cos(angles), radius * np.sin(angles), np.full(n, rim_z)]
    )
    vertices = np.vstack([[center_x, 0.0, apex_z], rim]).astype(np.float64)
    apex_above_rim = apex_z > rim_z
    faces = np.empty((n, 3), dtype=np.int32)
    for i in range(n):
        first, second = 1 + i, 1 + (i + 1) % n
        faces[i] = (0, first, second) if apex_above_rim else (0, second, first)
    return vertices, faces.reshape(-1)


def _cone_wp(
    device: wp.DeviceLike,
    n: int,
    apex_z: float,
    rim_z: float,
    radius: float = 1.0,
    phase: float = 0.0,
    center_x: float = 0.0,
):
    vertices_np, faces_np = _cone(n, apex_z, rim_z, radius, phase, center_x)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    return vertices_np, faces_np, vertices_wp, faces_wp


def _capsule_halves(device: str, n_a: int, n_b: int, phase: float = 0.0, offset: float = 0.0):
    """
    Two open cones whose rims are separated in ``z`` (a real frustum band, no overlap).

    ``offset`` shifts the top rim laterally so the rim-to-rim correspondence is non-monotone,
    exercising the LIS correction; the band stays non-degenerate.
    """
    bottom = _cone_wp(device, n=n_a, apex_z=-1.0, rim_z=0.0)
    top = _cone_wp(device, n=n_b, apex_z=1.5, rim_z=0.5, phase=phase, center_x=offset)
    return bottom, top


@pytest.mark.parametrize(
    ("n_a", "n_b", "phase", "offset"), [(8, 8, 0.0, 0.0), (7, 13, 0.7, 0.0), (17, 11, 0.9, 1.2)]
)
def test_stitch_watertight(device: str, n_a: int, n_b: int, phase: float, offset: float) -> None:
    (_, _, va, fa), (_, _, vb, fb) = _capsule_halves(device, n_a, n_b, phase, offset)

    assert not od.validation.is_watertight(va, fa)
    assert not od.validation.is_watertight(vb, fb)

    new_vertices, new_faces = od.holes.stitch(va, fa, vb, fb)

    assert od.validation.is_watertight(new_vertices, new_faces)
    assert od.validation.is_winding_consistent(new_faces)

    # A + B faces plus one bridge triangle per rim edge on each side.
    n_new_faces = (new_faces.size - fa.size - fb.size) // 3
    assert n_new_faces == n_a + n_b
    assert new_vertices.size == va.size + vb.size


def test_stitch_argument_order_invariant(device: str) -> None:
    (_, _, va, fa), (_, _, vb, fb) = _capsule_halves(device, 16, 11, phase=0.3)

    vertices_ab, faces_ab = od.holes.stitch(va, fa, vb, fb)
    vertices_ba, faces_ba = od.holes.stitch(vb, fb, va, fa)

    # The larger loop is always A, so swapping the arguments yields the same mesh.
    assert np.array_equal(vertices_ab.numpy(), vertices_ba.numpy())
    assert np.array_equal(
        lexsort_rows(np.sort(faces_ab.numpy().reshape(-1, 3), axis=1)),
        lexsort_rows(np.sort(faces_ba.numpy().reshape(-1, 3), axis=1)),
    )


def test_stitch_mates_change_no_answer(device: str) -> None:
    """
    Ordito against ordito: ``mates_a=`` / ``mates_b=`` only spare the two boundary walks.

    Each mesh's own ``halfedge_mates`` must leave the stitched mesh bit for bit as it is without.
    """
    (_, _, vertices_a, faces_a), (_, _, vertices_b, faces_b) = _capsule_halves(device, 7, 13, 0.7)
    mates_a = od.halfedge.halfedge_mates(faces_a, vertices_a.size)
    mates_b = od.halfedge.halfedge_mates(faces_b, vertices_b.size)

    plain_vertices_wp, plain_faces_wp = od.holes.stitch(vertices_a, faces_a, vertices_b, faces_b)
    given_vertices_wp, given_faces_wp = od.holes.stitch(
        vertices_a, faces_a, vertices_b, faces_b, mates_a=mates_a, mates_b=mates_b
    )
    assert plain_faces_wp.size > faces_a.size + faces_b.size
    assert np.array_equal(given_vertices_wp.numpy(), plain_vertices_wp.numpy())
    assert np.array_equal(given_faces_wp.numpy(), plain_faces_wp.numpy())


@pytest.mark.parametrize(
    ("n_a", "n_b", "phase", "offset", "ratio_bound"),
    [(16, 11, 0.3, 0.0, 1.0 + 1e-6), (17, 11, 0.9, 0.4, 1.25)],
)
@pytest.mark.parity(
    "stitch",
    "meshlib",
    benchmarked=False,
    reason="MeshLib has no zipper. Its two-argument stitchHoles finds the holes itself and then "
    "runs the same minimum-weight DP its three-argument form runs, which is already timed in the "
    "stitch_min_weight group -- a row here would price that DP under the zipper's name and read as "
    "the zipper being 100x slower than it is.",
)
def test_stitch_reaches_meshlibs_optimum(
    device: str, n_a: int, n_b: int, phase: float, offset: float, ratio_bound: float
) -> None:
    """
    Class C (a derived scalar): the greedy zipper's band, scored by MeshLib's own metric.

    ``stitch`` walks the two rims from the cheapest starting correspondence and never reconsiders,
    where MeshLib's two-argument ``stitchHoles`` -- the overload that finds the holes itself, so
    ordito's loop *pairing* is compared too and not only its triangulation -- searches the whole
    space. The zipper is therefore an upper bound on the optimum by construction, and the question
    a comparison can answer is how loose a bound.

    Measured over eight rim configurations: **the zipper reaches the optimum exactly (ratio 1.0000)
    on seven of them**, and costs 18.9% more on the one whose top rim is shifted sideways, where the
    rim-to-rim correspondence stops being monotone and greed is provably not enough. Those are the
    two cases parametrized here, so the test covers both the tight branch and the loose one rather
    than only the flattering half -- and each carries its own bound: the optimum itself (``1e-6``
    relative) on the monotone rims, 1.25x on the shifted ones.

    What it excludes is a zipper that emits a *valid but badly shaped* band -- a slipped
    correspondence costs several times the optimum, not 19% -- and what it cannot see is a different
    tie-break at equal cost, which is real: 4 of the 8 bands differ from MeshLib's triangle for
    triangle at an identical score, so comparing triangles rather than cost would fail on a
    symmetric rim. The cost helper is shared with the minimum-weight section below.
    """
    (va_np, fa_np, va, fa), (vb_np, fb_np, vb, fb) = _capsule_halves(
        device, n_a, n_b, phase, offset
    )

    new_vertices, new_faces = od.holes.stitch(va, fa, vb, fb)
    n_orig = fa.size + fb.size
    band_od = new_faces.numpy()[n_orig:].reshape(-1, 3)
    # ``stitch`` puts the larger-boundary mesh first, so rebuild the prefix in the order it used.
    fa_rows, fb_rows = fa_np.reshape(-1, 3), fb_np.reshape(-1, 3)
    if n_a >= n_b:
        orig_od = np.vstack([fa_rows, fb_rows + len(va_np)]).astype(np.int32)
    else:
        orig_od = np.vstack([fb_rows, fa_rows + len(vb_np)]).astype(np.int32)

    verts_ml = np.ascontiguousarray(np.vstack([va_np, vb_np]), dtype=np.float32)
    orig_ml = np.ascontiguousarray(np.vstack([fa_rows, fb_rows + len(va_np)]), dtype=np.int32)
    mesh_ml = numpy_to_meshlib(verts_ml, orig_ml)
    assert len(mesh_ml.topology.findHoleRepresentiveEdges()) == 2  # the auto-detect's input
    assert mm.stitchHoles(mesh_ml, mm.StitchHolesParams())  # the two-argument overload, and it ran
    faces_out_ml = mn.getNumpyFaces(mesh_ml.topology)
    original = {tuple(sorted(int(x) for x in row)) for row in orig_ml}
    band_ml = np.array(
        [row for row in faces_out_ml if tuple(sorted(int(x) for x in row)) not in original],
        dtype=np.int32,
    )

    # Both close the two rims with one triangle per rim edge and no new vertex.
    assert len(band_od) == len(band_ml) == n_a + n_b
    assert new_vertices.size == len(va_np) + len(vb_np)
    assert od.validation.is_watertight(new_vertices, new_faces)

    cost_od = _meshlib_stitch_cost(new_vertices.numpy(), orig_od, band_od, "complex_stitch")
    cost_ml = _meshlib_stitch_cost(verts_ml, orig_ml, band_ml, "complex_stitch")
    assert cost_ml > 0.0  # non-vacuity: a zero optimum would make any ratio pass
    assert cost_od >= cost_ml * (1.0 - 1e-6)  # the greedy band cannot beat the exhaustive one
    assert cost_od <= ratio_bound * cost_ml  # measured 1.0000 and 1.1889 on the two configurations


# --- Minimum-weight stitching (``stitch_min_weight``) ------------------------------------------

STITCH_METRICS = ["complex_stitch", "edge_length_stitch", "vertical"]
# complex_stitch (aspect + dihedral) and vertical (area/normal) are winding-invariant, so MeshLib's
# calcCombinedFillMetric re-scores them exactly; edge_length_stitch's |c-a| term is winding-order
# sensitive, so it is checked structurally only.
STITCH_COST_METRICS = ["complex_stitch", "vertical"]


# MeshLib's factory for each ``STITCH_METRICS`` entry, called with the mesh.
_MESHLIB_STITCH_METRICS: dict[str, Callable[[mm.Mesh], mm.FillHoleMetric]] = {
    "complex_stitch": lambda m: mm.getComplexStitchMetric(m),
    "edge_length_stitch": lambda m: mm.getEdgeLengthStitchMetric(m),
    "vertical": lambda m: mm.getVerticalStitchMetric(m, mm.Vector3f(0.0, 0.0, 1.0)),
}


def _meshlib_stitch_band(
    va_np: np.ndarray, fa_np: np.ndarray, vb_np: np.ndarray, fb_np: np.ndarray, metric: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MeshLib ``stitchHoles`` band for the same metric; returns ``(verts, orig_faces, band)``."""
    make_metric = _MESHLIB_STITCH_METRICS[metric]
    verts = np.ascontiguousarray(np.vstack([va_np, vb_np]), dtype=np.float32)
    orig = np.ascontiguousarray(np.vstack([fa_np, fb_np + len(va_np)]), dtype=np.int32)
    mesh = numpy_to_meshlib(verts, orig)
    edges = mesh.topology.findHoleRepresentiveEdges()
    params = mm.StitchHolesParams()
    params.metric = make_metric(mesh)
    mm.stitchHoles(mesh, edges[0], edges[1], params)
    faces_out = mn.getNumpyFaces(mesh.topology)
    original = {tuple(sorted(int(x) for x in t)) for t in orig}
    band = np.array(
        [t for t in faces_out if tuple(sorted(int(x) for x in t)) not in original], np.int32
    )
    return verts, orig, band


def _meshlib_stitch_cost(
    verts: np.ndarray, orig: np.ndarray, band: np.ndarray, metric: str
) -> float:
    make_metric = _MESHLIB_STITCH_METRICS[metric]
    verts = np.ascontiguousarray(verts, dtype=np.float32)
    mesh_orig = numpy_to_meshlib(verts, orig)
    metric_obj = make_metric(mesh_orig)
    full = np.ascontiguousarray(np.vstack([orig, band]), dtype=np.int32)
    mesh_full = numpy_to_meshlib(verts, full)
    region_bools = np.zeros(len(full), dtype=bool)
    region_bools[len(orig) :] = True
    region = mn.faceBitSetFromBools(cast("Buffer", region_bools))
    return mm.calcCombinedFillMetric(mesh_full, region, metric_obj)


@pytest.mark.parametrize(("n_a", "n_b"), [(9, 13), (16, 11), (8, 8)])
@pytest.mark.parametrize("metric", STITCH_METRICS)
def test_stitch_min_weight_watertight(device: str, n_a: int, n_b: int, metric: str) -> None:
    """
    Not a library comparison: the band's exact triangle count, with trimesh as the oracle.

    Two rims of ``n_a`` and ``n_b`` vertices close with exactly ``n_a + n_b`` triangles and no new
    vertices, whatever the metric chooses -- an arithmetic reference, not another implementation.
    The metric's *choice* among those triangulations is what
    [`test_stitch_min_weight_matches_meshlib`] compares.
    """
    (_, _, va, fa), (_, _, vb, fb) = _capsule_halves(device, n_a, n_b)

    new_vertices, new_faces = od.holes.stitch_min_weight(va, fa, vb, fb, metric=metric)

    # A band of exactly n_a + n_b triangles over the existing vertices, closing the two rims.
    n_band = (new_faces.size - fa.size - fb.size) // 3
    assert n_band == n_a + n_b
    assert new_vertices.size == va.size + vb.size
    assert od.validation.is_winding_consistent(new_faces)
    filled_tm = warp_to_trimesh(new_vertices, new_faces)
    assert filled_tm.is_watertight


@pytest.mark.parametrize(("n_a", "n_b"), [(8, 8), (40, 37), (64, 33)])
@pytest.mark.parametrize("metric", STITCH_METRICS)
@pytest.mark.parametrize("tile", [32, 64])
def test_stitch_dp_tile_matches_diagonal(
    monkeypatch: pytest.MonkeyPatch, device: str, n_a: int, n_b: int, metric: str, tile: int
) -> None:
    """
    Ordito against ordito: the tiled band DP must emit the **identical band** as the diagonal one.

    ``stitch_dp_diag`` carries the oracle here -- it is the straight reading of the recurrence, one
    launch per anti-diagonal (on the CPU device ``stitch_dp_sweep``, the same reading in one
    row-major launch) -- and ``stitch_dp_tile`` is the fast schedule that has to agree with it.
    Both call the same ``stitch_dp_cell``, so the only thing that can differ is *ordering*: the
    tiled kernel replaces all but ``2 * ceil(n / tile)`` of the launch barriers with a block
    barrier, and a missing or mis-placed one would let a cell read a predecessor that a lane in
    another warp had not written yet. Nothing else in this file would see that -- the band would
    still be watertight, still ``n_a + n_b`` triangles, and still plausible.

    **``tile`` is parametrized because the shipped value cannot fail.** At 32 the block is a single
    warp and needs no barrier at all: deleting the ``wp.tile_sum`` leaves this green at 32 and
    fails it on every run at 64. So the 64 arm is the one that pins the barrier, and the 32 arm
    pins the one-warp square, which keeps its wavefront in registers on CUDA. The three
    ``(n_a, n_b)`` pairs cover a grid inside one tile, a grid of several whole-and-partial tiles,
    and one that is partial on one axis only.
    """
    monkeypatch.setattr(kernel_holes, "STITCH_DP_TILE", tile)
    (_, _, va, fa), (_, _, vb, fb) = _capsule_halves(device, n_a, n_b, phase=0.3)

    original = od.holes._run_stitch_dp  # pyright: ignore[reportPrivateUsage]
    bands = {}
    for tiled in (True, False):
        monkeypatch.setattr(
            od.holes,
            "_run_stitch_dp",
            lambda *args, _tiled=tiled, **kwargs: original(*args, **kwargs, tiled=_tiled),
        )
        _, faces = od.holes.stitch_min_weight(va, fa, vb, fb, metric=metric)
        bands[tiled] = faces.numpy()[fa.size + fb.size :]

    assert bands[True].size == 3 * (n_a + n_b), "fixture produced no band to compare"
    assert np.array_equal(bands[True], bands[False])


@pytest.mark.parametrize(("n_a", "n_b"), [(30, 40), (70, 33), (97, 101)])
@pytest.mark.parametrize("metric", STITCH_METRICS)
def test_stitch_dp_stripes_match_diagonal(
    monkeypatch: pytest.MonkeyPatch, device: str, n_a: int, n_b: int, metric: str
) -> None:
    """
    Ordito against ordito: the striped band DP must emit the **identical band** as the diagonal one.

    ``stitch_dp_stripes`` is the CUDA default: one launch, a warp a 32-row stripe, each stripe
    reading the row above it as the stripe above posts it. A post read too early, a stale cached
    read of a posted cell or a stripe taken out of order would hand a cell a predecessor that was
    not yet its final value, and the band would still be watertight and ``n_a + n_b`` triangles. The
    diagonal schedule carries the oracle, as in ``test_stitch_dp_tile_matches_diagonal``. The pairs
    give one stripe, three with a partial last one, and four, each with a post that lands mid-row.
    Skipped on the CPU device, which walks the grid in one thread.
    """
    if not wp.get_device(device).is_cuda:
        pytest.skip("the striped schedule is CUDA's; the CPU device walks the grid in one thread")
    (_, _, va, fa), (_, _, vb, fb) = _capsule_halves(device, n_a, n_b, phase=0.3)

    original = od.holes._run_stitch_dp  # pyright: ignore[reportPrivateUsage]
    bands = {}
    for tiled in (None, False):
        monkeypatch.setattr(
            od.holes,
            "_run_stitch_dp",
            lambda *args, _tiled=tiled, **kwargs: original(*args, **kwargs, tiled=_tiled),
        )
        _, faces = od.holes.stitch_min_weight(va, fa, vb, fb, metric=metric)
        bands[tiled] = faces.numpy()[fa.size + fb.size :]

    assert bands[None].size == 3 * (n_a + n_b), "fixture produced no band to compare"
    assert np.array_equal(bands[None], bands[False])


@pytest.mark.parity("stitch_min_weight", "meshlib")
@pytest.mark.parametrize(("n_a", "n_b"), [(9, 13), (16, 11)])
@pytest.mark.parametrize("metric", STITCH_COST_METRICS)
def test_stitch_min_weight_matches_meshlib(device: str, n_a: int, n_b: int, metric: str) -> None:
    """
    Class B (face set) on the bands, Class C (a derived scalar) on the one exact tie.

    Both sides minimize the same objective over the same rims. Measured, identical on both devices:
    the two costs agree to **3e-13** relative on every arm, and the bands are the same triangles on
    three of the four -- the fourth, ``(9, 13)`` under ``vertical``, reaches the identical cost
    (difference 0.0) through a different triangulation, a tie the two DPs break differently. So the
    band is compared row for row wherever no tie is recorded (``_STITCH_TIES``), and the cost, one
    shared scorer on both answers, at ``rtol=1e-9`` everywhere -- where it was ``3e-3``, which a
    band one suboptimal triangle off would have passed.
    """
    (va_np, fa_np, va, fa), (vb_np, fb_np, vb, fb) = _capsule_halves(device, n_a, n_b)

    new_vertices, new_faces = od.holes.stitch_min_weight(va, fa, vb, fb, metric=metric)
    n_orig = fa.size + fb.size  # flat length of the two original face buffers
    band_od = new_faces.numpy()[n_orig:].reshape(-1, 3)
    fa_rows, fb_rows = fa_np.reshape(-1, 3), fb_np.reshape(-1, 3)
    orig_od = np.vstack([fa_rows, fb_rows + len(va_np)]).astype(np.int32)

    verts_ml, orig_ml, band_ml = _meshlib_stitch_band(va_np, fa_rows, vb_np, fb_rows, metric)

    # ordito reaches MeshLib's exhaustive stitchHoles optimum (compare cost, not exact triangles).
    cost_od = _meshlib_stitch_cost(new_vertices.numpy(), orig_od, band_od, metric)
    cost_ml = _meshlib_stitch_cost(verts_ml, orig_ml, band_ml, metric)
    assert cost_ml > 0.0  # non-vacuity: a zero optimum would make the relative bound empty
    assert np.isclose(cost_od, cost_ml, rtol=1e-9, atol=0.0)
    same_band = lexsort_rows(np.sort(band_od, axis=1)).tolist() == (
        lexsort_rows(np.sort(np.asarray(band_ml).reshape(-1, 3), axis=1)).tolist()
    )
    assert same_band is ((n_a, n_b, metric) not in _STITCH_TIES)


# The one arm of ``test_stitch_min_weight_matches_meshlib`` whose optimum MeshLib reaches through
# a different triangulation at the identical cost.
_STITCH_TIES = {(9, 13, "vertical")}


@pytest.mark.parametrize(("n_a", "n_b", "offset"), [(9, 13, 0.0), (7, 11, 1.2), (16, 5, 0.6)])
def test_stitch_min_weight_edge_length_reaches_the_band_optimum(
    device: str, n_a: int, n_b: int, offset: float
) -> None:
    """
    Not a library comparison: no reference exposes this objective, so the oracle is a host DP.

    ``edge_length_stitch`` is documented as *"summed connection-edge length"*, and that objective
    has a closed form the test can brute-force in five lines: whichever rim a step advances, the
    connection edge it introduces is ``(a[i], b[j])`` -- the other two corners of the new band
    triangle were already joined at the cell it came from -- so
    ``dp[i, j] = min(dp[i - 1, j], dp[i, j - 1]) + |a_i - b_j|`` over the same aligned, rolled rims
    the wrapper builds. The band's own total is read back off its triangles: every connection edge
    is shared by exactly two consecutive band triangles and each triangle has exactly two of them,
    so half the sum over triangles is the path cost.

    **Bug class excluded:** a DP branch scoring the wrong edge, which is invisible to a
    watertightness or triangle-count check and to a cost comparison that evaluates *ordito's own*
    metric on both answers. **Mutation probe, measured against a detached pre-fix worktree:** with
    the advance-A branch scoring the A rim edge (a path-independent constant) instead of the
    connection edge, the band comes back 1.03-1.17x above the optimum and this fails; the same
    fixtures stay watertight and keep the exact ``n_a + n_b`` triangle count either way.
    """
    (va_np, _fa_np, va, fa), (vb_np, _fb_np, vb, fb) = _capsule_halves(
        device, n_a, n_b, phase=0.7, offset=offset
    )
    loop_a = od.boundary.boundary_loops(va, fa)[0]
    loop_b = od.boundary.boundary_loops(vb, fb)[0]

    new_vertices, new_faces = od.holes.stitch_loops_min_weight(
        va, fa, loop_a, vb, fb, loop_b, metric="edge_length_stitch"
    )

    offset_b = va.size
    band = new_faces.numpy()[fa.size + fb.size :].reshape(-1, 3)
    assert band.shape[0] == n_a + n_b  # non-vacuity: a full band, not a degenerate one
    positions = new_vertices.numpy()
    total = 0.0
    for triangle in band:
        for u, v in (
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ):
            if (u < offset_b) != (v < offset_b):
                total += float(np.linalg.norm(positions[u] - positions[v]))
    total *= 0.5

    assert np.isclose(total, _band_edge_length_optimum(va_np, loop_a, vb_np, loop_b), rtol=1e-5)


def test_stitch_min_weight_hints_change_no_answer(device: str) -> None:
    """
    Ordito against ordito: the vertex bounds and the mates only spare work.

    Each bound orders its rim's keys, and any bound above every index orders them alike, so
    ``stitch_min_weight`` and ``stitch_loops_min_weight`` must stitch exactly as without them.
    """
    (_, _, vertices_a, faces_a), (_, _, vertices_b, faces_b) = _capsule_halves(device, 7, 13, 0.7)
    mates_a = od.halfedge.halfedge_mates(faces_a, vertices_a.size)
    mates_b = od.halfedge.halfedge_mates(faces_b, vertices_b.size)

    plain = od.holes.stitch_min_weight(vertices_a, faces_a, vertices_b, faces_b)
    given = od.holes.stitch_min_weight(
        vertices_a,
        faces_a,
        vertices_b,
        faces_b,
        n_vertices_a=vertices_a.size,
        n_vertices_b=vertices_b.size,
        mates_a=mates_a,
        mates_b=mates_b,
    )
    assert plain[1].size > faces_a.size + faces_b.size
    assert np.array_equal(given[0].numpy(), plain[0].numpy())
    assert np.array_equal(given[1].numpy(), plain[1].numpy())

    loop_a = od.boundary.boundary_loops(vertices_a, faces_a)[0]
    loop_b = od.boundary.boundary_loops(vertices_b, faces_b)[0]
    loops_plain = od.holes.stitch_loops_min_weight(
        vertices_a, faces_a, loop_a, vertices_b, faces_b, loop_b
    )
    loops_given = od.holes.stitch_loops_min_weight(
        vertices_a,
        faces_a,
        loop_a,
        vertices_b,
        faces_b,
        loop_b,
        n_vertices_a=vertices_a.size,
        n_vertices_b=vertices_b.size,
    )
    assert np.array_equal(loops_given[1].numpy(), loops_plain[1].numpy())


def _band_edge_length_optimum(
    vertices_a_np: np.ndarray,
    loop_a: wp.array[wp.int32],
    vertices_b_np: np.ndarray,
    loop_b: wp.array[wp.int32],
) -> float:
    """
    Host optimum of the ``edge_length_stitch`` objective over the two rims, by exhaustive DP.

    Mirrors ``holes.stitch_loops_min_weight``'s alignment exactly -- rim A reversed, both rolled to
    their closest vertex pair (``numpy.argmin`` on the flattened distance matrix is that
    function's documented tie-break) -- and then walks every monotone staircase. The two cells that
    would consume a whole rim before touching the other are the kernel's own forbidden cells.
    """
    la = loop_a.numpy()[::-1].copy()
    lb = loop_b.numpy().copy()
    rim_a, rim_b = vertices_a_np[la], vertices_b_np[lb]
    distance = np.linalg.norm(rim_a[:, None, :] - rim_b[None, :, :], axis=2)
    start_a, start_b = np.unravel_index(int(np.argmin(distance)), distance.shape)
    a_pos = np.roll(rim_a, -int(start_a), axis=0).astype(np.float64)
    b_pos = np.roll(rim_b, -int(start_b), axis=0).astype(np.float64)

    n_a, n_b = len(la), len(lb)
    dp = np.full((n_a + 1, n_b + 1), np.inf)
    dp[0, 0] = 0.0
    for i in range(n_a + 1):
        for j in range(n_b + 1):
            if (i == 0 and j == 0) or (i == n_a and j == 0) or (j == n_b and i == 0):
                continue
            step = float(np.linalg.norm(a_pos[i % n_a] - b_pos[j % n_b]))
            best = np.inf
            if i >= 1:
                best = min(best, dp[i - 1, j] + step)
            if j >= 1:
                best = min(best, dp[i, j - 1] + step)
            dp[i, j] = best
    return float(dp[n_a, n_b])


# ---------------------------------------------------------------------------
# stitch_smooth (MeshLib stitchHolesNicely)
# ---------------------------------------------------------------------------


def _hemisphere_pair(device: str):
    """Two facing hemispheres (single boundary loop each) for stitch tests."""
    meshes = []
    for z_sign, z_off in ((1.0, 0.6), (-1.0, -0.6)):
        sphere = tm.creation.icosphere(subdivisions=2, radius=1.0)
        cap = sphere.slice_plane(
            plane_origin=np.zeros(3), plane_normal=np.array([0.0, 0.0, z_sign]), cap=False
        )
        cap.merge_vertices()
        cap.apply_translation([0.0, 0.0, z_off])
        v, f = numpy_to_warp(cap.vertices, cap.faces, device)
        meshes.append((v, f))
    return meshes[0], meshes[1]


def test_stitch_smooth_watertight(device: str):
    """
    Not a library comparison: the invariants ``stitch_smooth`` must hold, with trimesh as oracle.

    Watertight, winding-consistent, no boundary loop left, and the two inputs' vertices unmoved in
    the prefix -- that last is what separates *stitching* from *remeshing the whole thing*.
    """
    (va, fa), (vb, fb) = _hemisphere_pair(device)
    n_v0 = va.size + vb.size

    new_vertices, new_faces = od.holes.stitch_smooth(va, fa, vb, fb)
    verts_np = new_vertices.numpy()
    mesh_tm = tm.Trimesh(verts_np, new_faces.numpy().reshape(-1, 3), process=False)

    assert boundary_loop_sizes(new_faces.numpy().reshape(-1, 3)) == []
    assert mesh_tm.is_watertight
    assert mesh_tm.is_winding_consistent
    # Original vertices are the concatenated prefix, unchanged.
    assert np.allclose(verts_np[:n_v0], np.concatenate([va.numpy(), vb.numpy()]), atol=1e-6)


def test_stitch_smooth_triangulate_only_is_stitch_min_weight(device: str):
    """
    Ordito against ordito: ``triangulate_only`` stops after the band ``stitch_min_weight`` builds.

    ``stitch_smooth``'s MeshLib comparison (below) covers the full pipeline; this pins the early
    exit to its first stage bit for bit, and its patch mask to exactly the appended band faces.
    """
    (va, fa), (vb, fb) = _hemisphere_pair(device)
    band_vertices, band_faces, patch = od.holes.stitch_smooth(
        va, fa, vb, fb, triangulate_only=True, return_patch=True
    )
    ref_vertices, ref_faces = od.holes.stitch_min_weight(va, fa, vb, fb)

    assert np.array_equal(band_vertices.numpy(), ref_vertices.numpy())
    assert np.array_equal(band_faces.numpy(), ref_faces.numpy())
    n_before = (fa.size + fb.size) // 3
    patch_np = patch.numpy()
    assert patch_np.size == band_faces.size // 3 > n_before  # non-vacuity: a band was added
    assert not patch_np[:n_before].any()
    assert patch_np[n_before:].all()


def test_stitch_smooth_hints_change_no_answer(device: str) -> None:
    """
    Ordito against ordito: the vertex bounds and the mates only spare work.

    The hemispheres are stitched and the band refined either way, and the hinted call must return
    the plain call's mesh bit for bit.
    """
    (vertices_a, faces_a), (vertices_b, faces_b) = _hemisphere_pair(device)

    plain_vertices_wp, plain_faces_wp = od.holes.stitch_smooth(
        vertices_a, faces_a, vertices_b, faces_b
    )
    given_vertices_wp, given_faces_wp = od.holes.stitch_smooth(
        vertices_a,
        faces_a,
        vertices_b,
        faces_b,
        n_vertices_a=vertices_a.size,
        n_vertices_b=vertices_b.size,
        mates_a=od.halfedge.halfedge_mates(faces_a, vertices_a.size),
        mates_b=od.halfedge.halfedge_mates(faces_b, vertices_b.size),
    )
    assert np.array_equal(given_vertices_wp.numpy(), plain_vertices_wp.numpy())
    assert np.array_equal(given_faces_wp.numpy(), plain_faces_wp.numpy())


@pytest.mark.parity("stitch_smooth", "meshlib")
def test_stitch_smooth_statistics_vs_meshlib(device: str):
    """
    Class C (a derived scalar): the enclosed volume, because the two bands share no vertices.

    ``stitchHolesNicely`` is the same three stages in the same order -- minimum-weight band, refine
    to a target edge length, smooth the new interior into both surrounding surfaces -- and it takes
    the same knobs (``subdivideSettings.maxEdgeLen``, ``maxEdgeSplits``, ``smoothCurvature``), which
    is what makes this comparable at all. But each side subdivides on its own schedule, so no vertex
    correspondence exists and the volume is the strongest shared quantity, exactly as
    [`test_fill_smooth_statistics_vs_meshlib`] argues for the single-hole case.

    Measured on two facing hemispheres at ``max_edge=0.15``: volume within **1.9%** and area within
    **1.2%**, with 2 384 faces against MeshLib's 2 368 -- so the refinement lands within 0.7% of the
    same triangle budget from the same target length. At ``max_edge=0.3`` the volumes are 3.8%
    apart, which is the refinement schedule diverging where there are fewer splits to average over,
    and is why the finer target is the one asserted.

    What the volume excludes is a band that bulges, collapses or pinches while still being
    watertight; what it cannot see is a band that is smooth in the wrong place.

    **Mutation probe** for that claim, since a 5 % scalar bound is exactly the shape that a
    plausible-but-wrong answer can slip through. Displacing the equatorial band of a unit sphere --
    the geometry a stitched pair of hemispheres is -- and reading the same two statistics: a 2 %
    band-radius error moves the volume 1.4 % and the area 1.1 % (**passes**), 5 % moves them 3.6 %
    and 3.3 % (**passes**), and **10 % moves them 7.4 % and 7.9 %, which fails both bounds**. So the
    bound separates a band misplaced by a tenth of the radius and tolerates one misplaced by a
    twentieth -- which is the right order, because the two libraries' own refinement schedules
    already differ by the 0.7 % recorded above and by 3.8 % at the coarser target. Tightening it
    would be measuring the schedule, not the band.
    """
    (va, fa), (vb, fb) = _hemisphere_pair(device)
    max_edge = 0.15

    new_vertices, new_faces = od.holes.stitch_smooth(va, fa, vb, fb, max_edge=max_edge)
    mesh_od = warp_to_trimesh(new_vertices, new_faces)
    assert mesh_od.is_watertight

    verts_ml = np.ascontiguousarray(np.vstack([va.numpy(), vb.numpy()]), dtype=np.float32)
    orig_ml = np.ascontiguousarray(
        np.vstack([fa.numpy().reshape(-1, 3), fb.numpy().reshape(-1, 3) + va.size]), dtype=np.int32
    )
    mesh_ml = numpy_to_meshlib(verts_ml, orig_ml)
    holes_ml = mesh_ml.topology.findHoleRepresentiveEdges()
    assert len(holes_ml) == 2
    settings_ml = mm.StitchHolesNicelySettings()
    settings_ml.triangulateParams.metric = mm.getComplexStitchMetric(mesh_ml)
    settings_ml.subdivideSettings.maxEdgeLen = max_edge
    settings_ml.subdivideSettings.maxEdgeSplits = 1000
    settings_ml.smoothCurvature = True
    patch_ml = mm.stitchHolesNicely(mesh_ml, holes_ml[0], holes_ml[1], settings_ml)
    n_patch_ml = int(mn.getNumpyBitSet(patch_ml).sum())  # before pack(): the returned ids are stale
    mesh_ml.pack()  # mandatory before reading topology back
    mesh_ref = tm.Trimesh(
        mn.getNumpyVerts(mesh_ml), mn.getNumpyFaces(mesh_ml.topology), process=False
    )

    # Non-vacuity: both sides really refined the band rather than returning the plain stitch, whose
    # band is one triangle per rim edge -- an order of magnitude fewer faces than this.
    n_input_faces = fa.size // 3 + fb.size // 3
    assert n_patch_ml > 100
    assert mesh_ref.is_watertight
    assert len(mesh_ref.faces) > n_input_faces + 100
    assert len(mesh_od.faces) > n_input_faces + 100
    assert np.isclose(mesh_od.volume, mesh_ref.volume, rtol=0.05)
    assert np.isclose(mesh_od.area, mesh_ref.area, rtol=0.05)


# Two facing hemispheres -- a symmetric pair, where the band search's equal weights must pop in
# the reference's heap order -- banded alone, refined at two targets, and under the other two
# metrics (``vertical`` with an up direction off every axis); ``derived`` passes no target, which
# then is the two rims' mean edge length (MeshLib reads ``0`` as no subdivision limit, so its
# reference is handed that mean).
@pytest.mark.parametrize(
    ("metric", "max_edge", "triangulate_only", "host_band"),
    [
        pytest.param("complex_stitch", 0.15, True, False, id="band"),
        pytest.param("complex_stitch", 0.3, False, False, id="refined"),
        pytest.param("complex_stitch", 0.15, False, False, id="fine"),
        pytest.param("complex_stitch", None, False, False, id="derived"),
        pytest.param("edge_length_stitch", 0.15, False, False, id="edge_length"),
        pytest.param("vertical", 0.15, True, False, id="vertical"),
        pytest.param("complex_stitch", 0.15, True, True, id="host-band"),
        pytest.param("edge_length_stitch", 0.15, True, True, id="host-edge_length"),
        pytest.param("vertical", 0.15, True, True, id="host-vertical"),
    ],
)
@pytest.mark.parity("stitch_smooth_meshlib", "meshlib")
def test_stitch_smooth_meshlib_method_matches_meshlib(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    metric: str,
    max_edge: float | None,
    triangulate_only: bool,
    host_band: bool,
) -> None:
    """
    Class A against ``stitchHolesNicely``: equal meshes up to numbering, the band's faces counted.

    ``method="meshlib"`` runs that library's band search from the rims' closest vertex pair, with
    its priority queue's sift order, then its refinement and smoothing, so the two bodies agree
    vertex for vertex and face for face. The ``host`` cases run the search on the host instead,
    the path taken when the native search's queue outgrows its capacity.
    """
    (va, fa), (vb, fb) = _hemisphere_pair(device)
    vertices_np = np.vstack([va.numpy(), vb.numpy()])
    faces_np = np.vstack([fa.numpy().reshape(-1, 3), fb.numpy().reshape(-1, 3) + va.size])
    mesh_ml = numpy_to_meshlib(vertices_np.astype(np.float32), faces_np.astype(np.int32))
    holes_ml = mesh_ml.topology.findHoleRepresentiveEdges()
    assert len(holes_ml) == 2
    settings_ml = mm.StitchHolesNicelySettings()
    up_dir = (0.3, 0.2, 0.9)  # off every axis, so the band's tilt term is not symmetric
    metrics_ml = {
        "complex_stitch": lambda: mm.getComplexStitchMetric(mesh_ml),
        "edge_length_stitch": lambda: mm.getEdgeLengthStitchMetric(mesh_ml),
        "vertical": lambda: mm.getVerticalStitchMetric(mesh_ml, mm.Vector3f(*up_dir)),
    }
    settings_ml.triangulateParams.metric = metrics_ml[metric]()
    if max_edge is None:
        rim_lengths_np = [
            np.linalg.norm(np.diff(vertices_np[np.append(loop, loop[0])], axis=0), axis=1)
            for loop in (
                *(loop.numpy() for loop in od.boundary.boundary_loops(va, fa)),
                *(loop.numpy() + va.size for loop in od.boundary.boundary_loops(vb, fb)),
            )
        ]
        settings_ml.subdivideSettings.maxEdgeLen = float(np.concatenate(rim_lengths_np).mean())
    else:
        settings_ml.subdivideSettings.maxEdgeLen = max_edge
    settings_ml.triangulateOnly = triangulate_only
    n_band_ml = mm.stitchHolesNicely(mesh_ml, holes_ml[0], holes_ml[1], settings_ml).count()
    stitched_ml = meshlib_to_trimesh(mesh_ml)

    if host_band:
        monkeypatch.setattr(_serial_mesh, "_band_search_native", lambda *_args: None)
    vertices_wp, faces_wp, band_wp = od.holes.stitch_smooth(
        va,
        fa,
        vb,
        fb,
        metric,
        up_dir,
        max_edge=max_edge,
        triangulate_only=triangulate_only,
        method="meshlib",
        return_patch=True,
    )
    assert n_band_ml > 0  # non-vacuity: the reference built a band
    assert int(band_wp.numpy().sum()) == n_band_ml
    stitched_ml_wp = numpy_to_warp(stitched_ml.vertices, stitched_ml.faces, device)
    assert od.equality.meshes_allclose(vertices_wp, faces_wp, *stitched_ml_wp)


# ---------------------------------------------------------------------------
# The loop-level engines (``stitch_loops`` / ``stitch_loops_min_weight``)
# ---------------------------------------------------------------------------


def _stitch_loops_np(
    vertices_a: np.ndarray,
    faces_a: np.ndarray,
    loop_a: np.ndarray,
    vertices_b: np.ndarray,
    faces_b: np.ndarray,
    loop_b: np.ndarray,
) -> np.ndarray:
    """
    Pure-NumPy port of the boundary zippering, used as the CPU reference for the kernels.

    Mirrors ``ordito.holes.stitch_loops``'s greedy minimal-perimeter zippering, step for step.
    Perimeters are computed in ``float32`` so the argmin tie-breaks match the Warp kernels.
    Returns the flat ``(3 * n_faces,)`` face buffer.
    """
    vertices_a = vertices_a.astype(np.float32)
    vertices_b = vertices_b.astype(np.float32)
    n, m = loop_a.size, loop_b.size
    if n < m:
        vertices_a, vertices_b = vertices_b, vertices_a
        faces_a, faces_b = faces_b, faces_a
        loop_a, loop_b = loop_b, loop_a
        n, m = m, n

    flipped_a = loop_a[::-1]
    loop_b_shifted = loop_b + len(vertices_a)
    a_pos = vertices_a[flipped_a]
    b_pos = vertices_b[loop_b]

    difference = a_pos[:, None, :] - b_pos[None, :, :]
    distances = np.sqrt((difference**2).sum(-1)).astype(np.float32)
    perimeters = distances + np.roll(distances, -1, axis=0)

    shift_a, shift_b = np.unravel_index(int(np.argmin(perimeters)), perimeters.shape)
    flipped_a = np.roll(flipped_a, -shift_a)
    loop_b_shifted = np.roll(loop_b_shifted, -shift_b)
    perimeters = np.roll(np.roll(perimeters, -shift_a, axis=0), -shift_b, axis=1)
    edge = np.argmin(perimeters, axis=1)

    if edge[-1] == edge[0]:
        trailing = int(np.argmin(np.flip(edge) == edge[0]))
        flipped_a = np.roll(flipped_a, trailing)
        edge = np.roll(edge, trailing)
        perimeters = np.roll(perimeters, trailing, axis=0)

    if not np.all(np.diff(edge) >= 0):
        edge = np.append(edge, loop_b.size)
        perimeters = np.vstack([perimeters, perimeters[0]])
        unsorted_indices = _non_increasing_indices(edge)
        stable = np.delete(np.arange(edge.size), unsorted_indices)
        next_indices = stable[np.searchsorted(stable, unsorted_indices)]
        for index, next_index in zip(unsorted_indices, next_indices, strict=True):
            edge[index] = (
                int(np.argmin(perimeters[index, edge[index - 1] : edge[next_index] + 1]))
                + edge[index - 1]
            )
        edge = edge[:-1]

    window_a = np.lib.stride_tricks.sliding_window_view(
        np.append(flipped_a, flipped_a[0]), window_shape=2
    )
    bridge_a = np.column_stack([window_a, loop_b_shifted[edge]])
    window_b = np.lib.stride_tricks.sliding_window_view(
        np.append(loop_b_shifted, loop_b_shifted[0]), window_shape=2
    )
    apex = flipped_a[np.searchsorted(edge, np.arange(loop_b.size), side="right") % flipped_a.size]
    bridge_b = np.column_stack([np.fliplr(window_b), apex])

    faces = np.vstack(
        [faces_a.reshape(-1, 3), faces_b.reshape(-1, 3) + len(vertices_a), bridge_a, bridge_b]
    )
    return faces.reshape(-1).astype(np.int32)


@pytest.mark.parametrize(
    ("n_a", "n_b", "phase", "offset"),
    [
        (16, 11, 0.3, 0.0),
        (7, 13, 0.7, 0.0),
        (24, 5, 1.1, 0.0),
        (17, 11, 0.9, 1.2),
        # Equal-length rims take the branch where the larger-loop swap does *not* fire (it is on a
        # strict inequality), so the caller's own argument order decides which mesh is A. Every
        # other case here swaps or not by size; only this one pins the tie.
        (13, 13, 0.5, 0.0),
    ],
)
def test_stitch_loops_matches_numpy(
    device: str, n_a: int, n_b: int, phase: float, offset: float
) -> None:
    bottom, top = _capsule_halves(device, n_a, n_b, phase, offset)
    va_np, fa_np, va, fa = bottom
    vb_np, fb_np, vb, fb = top

    loop_a = od.boundary.longest_boundary_loop(va, fa)
    loop_b = od.boundary.longest_boundary_loop(vb, fb)

    _, faces_wp = od.holes.stitch_loops(va, fa, loop_a, vb, fb, loop_b)
    faces_np = _stitch_loops_np(va_np, fa_np, loop_a.numpy(), vb_np, fb_np, loop_b.numpy())

    assert np.array_equal(
        lexsort_rows(np.sort(faces_wp.numpy().reshape(-1, 3), axis=1)),
        lexsort_rows(np.sort(faces_np.reshape(-1, 3), axis=1)),
    )


def test_non_increasing_indices() -> None:
    # The longest non-decreasing subsequence keeps the repeated 1s and 4s; only 5 (at index 4)
    # falls outside it, so its index is flagged for correction.
    numbers = np.array([0, 1, 1, 2, 5, 3, 4, 4, 7], dtype=np.int64)
    assert np.array_equal(_non_increasing_indices(numbers), np.array([4]))

    # A strictly sorted sequence needs no correction.
    assert _non_increasing_indices(np.arange(6, dtype=np.int64)).size == 0


@pytest.mark.parity("extend_hole", "meshlib")
@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
def test_extend_hole_matches_meshlib(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A on the counts and on where the new rim lands, against ``extendAllHoles``.

    Both add two triangles and one vertex per rim edge, so the face and vertex counts agree exactly
    -- measured 238 to 330 faces and 143 to 189 vertices on a sliced ``icosphere(2)``, identical on
    both sides. The *positions* are also checked rather than assumed: every appended vertex must lie
    **in** the plane, which is the one thing an orthogonal projection guarantees and a bevel or an
    offset would not.

    Comparing positions element-wise would need the two libraries to enumerate the rim in the same
    order, which they do not, so the geometry is compared through invariants that do not depend on
    it: the plane residual, the surviving loop count, and edge-manifoldness.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    n_vertices = vertices_wp.size
    n_faces = faces_wp.size // 3
    loops_wp = od.boundary.boundary_loops(vertices_wp, faces_wp)
    rim_total = sum(loop.size for loop in loops_wp)
    assert rim_total > 0  # non-vacuity: an open fixture

    height = float(np.asarray(mesh_tm.vertices)[:, 2].max()) + 1.0
    extended_vertices_wp, extended_faces_wp = od.holes.extend_hole(
        vertices_wp, faces_wp, wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, height)
    )
    assert extended_vertices_wp.size == n_vertices + rim_total
    assert extended_faces_wp.size // 3 == n_faces + 2 * rim_total
    appended_np = extended_vertices_wp.numpy()[n_vertices:]
    assert np.allclose(appended_np[:, 2], height, atol=1e-5)
    assert np.array_equal(extended_vertices_wp.numpy()[:n_vertices], vertices_wp.numpy())
    assert od.validation.is_edge_manifold(extended_faces_wp)
    assert len(od.boundary.boundary_loops(extended_vertices_wp, extended_faces_wp)) == len(loops_wp)

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    mm.extendAllHoles(mesh_ml, mm.Plane3f(mm.Vector3f(0.0, 0.0, 1.0), height))
    extended_ml = meshlib_to_trimesh(mesh_ml)
    assert len(extended_ml.faces) == extended_faces_wp.size // 3
    assert len(extended_ml.vertices) == extended_vertices_wp.size


def test_extend_hole_then_fill_is_watertight(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Not a library comparison: the composition this exists for, and the empty case.

    Extending to a plane and then filling must give a **closed solid** -- that is the reason the
    function is not itself a cap. Asserted on the result rather than on the extension, because a
    bridge with a reversed quad would still be edge-manifold and would fail here.

    The check is watertightness plus **winding consistency**, not the volume's sign: this fixture is
    inward-wound, so its solid has a negative signed volume and a ``> 0`` assert would fail on a
    perfectly correct bridge. Consistency is what the bridge is actually responsible for.

    A closed input has no rim, so the call is the identity; and an explicit empty loop list is the
    same case reached differently.
    """
    mesh_tm, mesh_wp = saddle_graded
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    height = float(np.asarray(mesh_tm.vertices)[:, 2].max()) + 0.5
    extended_vertices_wp, extended_faces_wp = od.holes.extend_hole(
        vertices_wp, faces_wp, wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, height)
    )
    capped_faces_wp = od.holes.fill_min_weight(extended_vertices_wp, extended_faces_wp)
    capped_tm = warp_to_trimesh(extended_vertices_wp, capped_faces_wp)
    assert capped_tm.is_watertight
    # Winding rather than the volume's *sign*: the fixture's own orientation decides that (this one
    # comes out inward, so a positive-volume assert would fail on a correct bridge), while
    # consistency is the property the bridge actually has to have.
    assert capped_tm.is_winding_consistent
    assert abs(capped_tm.volume) > 0.0

    same_vertices_wp, same_faces_wp = od.holes.extend_hole(
        vertices_wp, faces_wp, wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, height), []
    )
    assert np.array_equal(same_faces_wp.numpy(), faces_wp.numpy())
    assert np.array_equal(same_vertices_wp.numpy(), vertices_wp.numpy())
    with pytest.raises(TypeError, match=r"expected dtype"):
        od.holes.extend_hole(
            vertices_wp,
            faces_wp,
            wp.vec3(0.0, 0.0, 1.0),
            wp.vec3(0.0, 0.0, height),
            [wp.zeros(3, dtype=wp.float32, device=faces_wp.device)],
        )


def _meshlib_hole_edge(mesh_ml: mm.Mesh, edge: tuple[int, int]) -> mm.EdgeId:
    """
    Map a ordito boundary edge ``(v0, v1)`` to the meshlib ``EdgeId`` with the hole on its left.

    ordito reports a boundary edge wound the way its own face winds it, so the *face* traverses
    ``v0 -> v1`` and the hole side is the reverse. meshlib's bridge and fill entry points all want
    the edge with **no left face**, which is therefore ``v1 -> v0``. The mapping is asserted rather
    than trusted: both ends are read back off the topology and the missing left face is checked.
    """
    edge_ml = mesh_ml.topology.findEdge(mm.VertId(int(edge[1])), mm.VertId(int(edge[0])))
    assert edge_ml.valid()
    assert mesh_ml.topology.org(edge_ml).get() == int(edge[1])
    assert mesh_ml.topology.dest(edge_ml).get() == int(edge[0])
    assert not mesh_ml.topology.left(edge_ml).valid()
    return edge_ml


@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
@pytest.mark.parity("build_bottom", "meshlib")
@pytest.mark.parametrize("hole_extension", [0.0, 0.3])
def test_build_bottom_matches_meshlib(
    request: pytest.FixtureRequest, mesh_name: str, hole_extension: float
) -> None:
    """
    Class A against ``buildBottom``: the base plane's placement, and the band's counts.

    Both sides place the plane at the rim's own extreme along ``-direction``, pushed a further
    ``hole_extension``, and bridge to it with two triangles per rim edge -- so the counts agree
    exactly and every appended vertex must land at the *same* height, which is the one number the
    choice of plane decides. That height is compared against meshlib's own extreme, not against a
    recomputation, so a disagreement about which vertex is lowest would fail here.

    Element-wise position comparison is not available: the two libraries enumerate the rim in
    different orders. The band's geometry is pinned instead by the plane residual (exact by
    construction for an orthogonal projection) plus the face and vertex counts and
    edge-manifoldness.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    direction = wp.vec3(0.0, 0.0, 1.0)
    loops_wp = od.boundary.boundary_loops(vertices_wp, faces_wp)
    assert len(loops_wp) == 1  # non-vacuity: one rim, so both sides bottom the same hole
    rim_total = loops_wp[0].size

    bottomed_vertices_wp, bottomed_faces_wp = od.holes.build_bottom(
        vertices_wp, faces_wp, direction, hole_extension
    )
    n_vertices = vertices_wp.size
    assert bottomed_vertices_wp.size == n_vertices + rim_total
    assert bottomed_faces_wp.size // 3 == faces_wp.size // 3 + 2 * rim_total
    assert np.array_equal(bottomed_vertices_wp.numpy()[:n_vertices], vertices_wp.numpy())
    assert od.validation.is_edge_manifold(bottomed_faces_wp)

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    rim_ml = mesh_ml.topology.findHoleRepresentiveEdges()
    assert rim_ml.size() == 1
    lowest_rim = float(vertices_wp.numpy()[loops_wp[0].numpy(), 2].min())
    mm.buildBottom(mesh_ml, rim_ml[0], mm.Vector3f(0.0, 0.0, 1.0), hole_extension)
    bottomed_ml = meshlib_to_trimesh(mesh_ml)
    assert len(bottomed_ml.faces) == bottomed_faces_wp.size // 3
    assert len(bottomed_ml.vertices) == bottomed_vertices_wp.size

    appended_np = bottomed_vertices_wp.numpy()[n_vertices:]
    expected_height = lowest_rim - hole_extension
    assert np.allclose(appended_np[:, 2], expected_height, atol=1e-5)
    appended_ml = np.asarray(bottomed_ml.vertices)[len(mesh_tm.vertices) :]
    assert np.allclose(appended_ml[:, 2], expected_height, atol=1e-5)


def test_build_bottom_fits_each_rim_separately(
    sphere_irregular_band: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: meshlib's ``buildBottom`` takes one hole, so it cannot show this.

    The invariant that distinguishes this function from [`extend_hole`][ordito.holes.extend_hole] is
    that each rim gets its *own* plane. ``sphere_irregular_band`` has two rims at different heights,
    so a shared plane would put both rings at one height and a per-rim plane puts them at two -- the
    assert is that the appended ring heights form exactly two groups, one per rim, each at that
    rim's own minimum.

    The closed case and the empty-loop-list case are the identity, and are checked here for the
    same reason ``extend_hole``'s are.
    """
    _, mesh_wp = sphere_irregular_band
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    loops_wp = od.boundary.boundary_loops(vertices_wp, faces_wp)
    assert len(loops_wp) == 2  # non-vacuity: two rims is what makes the per-rim plane visible

    vertices_np = vertices_wp.numpy()
    rim_minima = sorted(float(vertices_np[loop.numpy(), 2].min()) for loop in loops_wp)
    assert rim_minima[1] - rim_minima[0] > 1e-3  # the two rims genuinely sit at different heights

    bottomed_vertices_wp, _ = od.holes.build_bottom(vertices_wp, faces_wp, wp.vec3(0.0, 0.0, 1.0))
    appended_np = bottomed_vertices_wp.numpy()[vertices_wp.size :]
    heights = sorted(np.unique(np.round(appended_np[:, 2], 5)).tolist())
    assert len(heights) == 2
    assert np.allclose(heights, rim_minima, atol=1e-5)

    same_vertices_wp, same_faces_wp = od.holes.build_bottom(
        vertices_wp, faces_wp, wp.vec3(0.0, 0.0, 1.0), 0.0, []
    )
    assert np.array_equal(same_faces_wp.numpy(), faces_wp.numpy())
    assert np.array_equal(same_vertices_wp.numpy(), vertices_wp.numpy())


@pytest.mark.parametrize("method", ["extend_hole", "build_bottom"])
def test_extensions_report_provenance(
    sphere_irregular_band: tuple[tm.Trimesh, wp.Mesh], method: str
) -> None:
    """
    Not a library comparison: no reference reports where an extension's elements came from.

    Each projected vertex copies the rim vertex it was projected from, so a label carried through
    the provenance lands on the ring below its rim vertex, and the ruled triangles have no source.
    The projection is not an interpolation, so the carried positions are the rim's, not the ring's:
    the position claim is made for the input vertices only.
    """
    _, mesh_wp = sphere_irregular_band
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    n_vertices = vertices_wp.size
    up = wp.vec3(0.0, 0.0, 1.0)
    if method == "extend_hole":
        lowest = float(vertices_wp.numpy()[:, 2].min()) - 0.5
        new_vertices_wp, new_faces_wp, provenance = od.holes.extend_hole(
            vertices_wp, faces_wp, up, wp.vec3(0.0, 0.0, lowest), return_provenance=True
        )
    else:
        new_vertices_wp, new_faces_wp, provenance = od.holes.build_bottom(
            vertices_wp, faces_wp, up, 0.25, return_provenance=True
        )
    assert new_vertices_wp.size > n_vertices
    assert_provenance_describes(
        provenance,
        vertices_wp,
        faces_wp,
        new_vertices_wp,
        new_faces_wp,
        positions_reproduce=False,
        sourceless=True,
    )
    vertex_index_np = provenance.vertex_index.numpy()
    assert np.array_equal(vertex_index_np[:n_vertices], np.arange(n_vertices))
    ring_np = new_vertices_wp.numpy()[n_vertices:]
    rim_np = vertices_wp.numpy()[vertex_index_np[n_vertices:]]
    # Each ring vertex sits straight below the rim vertex it names.
    assert np.allclose(ring_np[:, :2], rim_np[:, :2], atol=1e-5)
    assert (ring_np[:, 2] < rim_np[:, 2] + 1e-6).all()
    carried_np = provenance.vertex_values(vertices_wp).numpy()
    assert np.allclose(carried_np[:n_vertices], vertices_wp.numpy())


def _rim_successors(vertices_wp: wp.array[wp.vec3], faces_wp: wp.array[wp.int32]) -> dict[int, int]:
    """Map each rim vertex to the next one along the boundary, in face-winding direction."""
    return {
        int(u): int(v)
        for u, v in od.boundary.oriented_boundary_edges(vertices_wp, faces_wp).numpy()
    }


@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
@pytest.mark.parity("bridge_edges", "meshlib")
@pytest.mark.parametrize("step", [6, 12])
def test_bridge_edges_matches_meshlib(
    request: pytest.FixtureRequest, mesh_name: str, step: int
) -> None:
    """
    Class A against ``makeBridge``: the same two triangles, including which diagonal splits them.

    The comparison is on the appended face block up to face order and starting corner
    ([`faces_equal`][ordito.equality.faces_equal]) -- both libraries add exactly two triangles
    over the same four existing vertices, so there is nothing to reindex and no tolerance involved.
    That it agrees on the *diagonal* is the substantive part: the quadrilateral admits two
    triangulations and only one of them matches, so a patch wound the other way round would fail
    here rather than merely look different.


    The edge pairs are taken at two different separations along one rim, because a bridge between
    nearly opposite edges and one between near neighbours take different branches in meshlib.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    rim_np = od.boundary.oriented_boundary_edges(vertices_wp, faces_wp).numpy()
    assert len(rim_np) > step  # non-vacuity: the rim is long enough for this separation
    edge_a = (int(rim_np[0][0]), int(rim_np[0][1]))
    edge_b = (int(rim_np[step][0]), int(rim_np[step][1]))

    n_faces = faces_wp.size // 3
    bridged_faces_wp = od.holes.bridge_edges(vertices_wp, faces_wp, edge_a, edge_b)
    patch_np = bridged_faces_wp.numpy().reshape(-1, 3)[n_faces:]
    assert len(patch_np) == 2
    assert np.array_equal(bridged_faces_wp.numpy()[: 3 * n_faces], faces_wp.numpy())
    assert od.validation.is_edge_manifold(bridged_faces_wp)
    assert warp_to_trimesh(vertices_wp, bridged_faces_wp).is_winding_consistent
    # Bridging one rim to itself splits it in two: the topological point of the operation.
    assert len(od.boundary.boundary_loops(vertices_wp, bridged_faces_wp)) == 2

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    result_ml = mm.makeBridge(
        mesh_ml.topology, _meshlib_hole_edge(mesh_ml, edge_a), _meshlib_hole_edge(mesh_ml, edge_b)
    )
    assert result_ml.newFaces == 2  # non-vacuity: meshlib built the bridge rather than refusing
    patch_ml = np.asarray(meshlib_to_trimesh(mesh_ml).faces)[n_faces:]
    assert od.equality.faces_equal(
        odt.as_dense(bridged_faces_wp[3 * n_faces :]),
        wp.array(patch_ml.ravel().astype(np.int32), dtype=wp.int32, device=mesh_wp.device),
    )


@pytest.mark.parity("bridge_edges", "meshlib")
@pytest.mark.parametrize("side", ["successor", "predecessor"])
def test_bridge_edges_shared_vertex_is_one_triangle(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], side: str
) -> None:
    """
    Class A on meshlib's other branch: two rim-consecutive edges give **one** triangle, not two.

    Both orders are covered because meshlib reaches them differently -- one is the
    ``prev(a.sym()) == b`` branch and the other swaps the two edges first -- and a port that
    handled only one would still pass the general-case test. The rim also stays a *single* loop
    here, where a general bridge splits it in two, so that count is asserted as well.
    """
    mesh_tm, mesh_wp = saddle_graded
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    rim_np = od.boundary.oriented_boundary_edges(vertices_wp, faces_wp).numpy()
    successors = _rim_successors(vertices_wp, faces_wp)
    edge_a = (int(rim_np[0][0]), int(rim_np[0][1]))
    if side == "successor":
        edge_b = (edge_a[1], successors[edge_a[1]])
    else:
        predecessors = {v: u for u, v in successors.items()}
        edge_b = (predecessors[edge_a[0]], edge_a[0])
    assert len(set(edge_a) | set(edge_b)) == 3  # non-vacuity: the two edges really do share one end

    n_faces = faces_wp.size // 3
    bridged_faces_wp = od.holes.bridge_edges(vertices_wp, faces_wp, edge_a, edge_b)
    patch_np = bridged_faces_wp.numpy().reshape(-1, 3)[n_faces:]
    assert len(patch_np) == 1
    assert od.validation.is_edge_manifold(bridged_faces_wp)
    assert warp_to_trimesh(vertices_wp, bridged_faces_wp).is_winding_consistent
    assert len(od.boundary.boundary_loops(vertices_wp, bridged_faces_wp)) == 1

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    result_ml = mm.makeBridge(
        mesh_ml.topology, _meshlib_hole_edge(mesh_ml, edge_a), _meshlib_hole_edge(mesh_ml, edge_b)
    )
    assert result_ml.newFaces == 1
    patch_ml = np.asarray(meshlib_to_trimesh(mesh_ml).faces)[n_faces:]
    assert od.equality.faces_equal(
        odt.as_dense(bridged_faces_wp[3 * n_faces :]),
        wp.array(patch_ml.ravel().astype(np.int32), dtype=wp.int32, device=mesh_wp.device),
    )


@pytest.mark.parametrize(
    ("shared", "edge_a", "edge_b", "expected"),
    [("a0 == b0", (0, 1), (0, 3), [1, 0, 3]), ("a1 == b1", (2, 0), (4, 0), [0, 2, 4])],
)
def test_bridge_edges_shared_endpoint_on_the_split_diagonal(
    device: str, shared: str, edge_a: tuple[int, int], edge_b: tuple[int, int], expected: list[int]
) -> None:
    """
    Not a library comparison: meshlib's ``makeBridge`` declines this input.

    It needs a manifold topology, so the collapsed quad's own traversal is the only available
    oracle -- which is exact, the answer being a single named triangle rather than a tolerance.

    The quad ``(a1, a0, b1, b0)`` is split along its ``a0``-``b0`` diagonal, so a shared endpoint
    *on that diagonal* is the one case the split cannot express: at ``a0 == b0`` both halves fold
    onto a line and the patch came out **empty** (``bridge_edges`` returned the mesh unchanged, with
    no error, despite documenting a 3-entry growth), and at ``a1 == b1`` the two halves were the
    same triangle wound opposite ways and the patch came out **doubled**. The rim-consecutive test
    above cannot reach either: it exercises the *crossed* endpoints (``a0 == b1`` / ``a1 == b0``),
    where the plain degeneracy filter is already correct.

    Reaching the aligned case needs two boundary loops sharing a vertex, which a single simple rim
    cannot have -- hence the explicit bowtie rather than a fixture. What the invariants exclude is
    the empty and the doubled patch; they say nothing about the general two-triangle case, which
    the meshlib comparisons above cover.
    """
    vertices_np = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], dtype=np.float64
    )
    faces_np = np.array([0, 1, 2, 0, 3, 4], dtype=np.int32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    # Non-vacuity: the two edges really are boundary edges that share exactly one endpoint.
    rim_np = od.boundary.oriented_boundary_edges(vertices_wp, faces_wp).numpy()
    rim_rows = {(int(u), int(v)) for u, v in rim_np}
    assert edge_a in rim_rows
    assert edge_b in rim_rows
    assert len(set(edge_a) | set(edge_b)) == 3

    bridged_faces_wp = od.holes.bridge_edges(vertices_wp, faces_wp, edge_a, edge_b)
    patch_np = bridged_faces_wp.numpy().reshape(-1, 3)[2:]
    assert len(patch_np) == 1, f"{shared} must give one triangle, got {len(patch_np)}"
    assert np.array_equal(patch_np[0], expected)
    # The documented growth is 3 entries for the shared-vertex case; an empty patch would leave the
    # buffer at its input length and a doubled one would add 6.
    assert bridged_faces_wp.size == faces_wp.size + 3


def test_bridge_edges_rim_check_agrees_with_the_rim_table(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: the validation's one scan of the faces is the rim table's membership.

    ``bridge_edges`` decides both halves of ``validate`` from per-pair edge counts over the faces
    rather than from an edge table, so this pins the rim half to
    [`oriented_boundary_edges`][ordito.boundary.oriented_boundary_edges], which carries the
    definition: every row of that table is accepted as ``edge_a``, while the same edge reversed and
    an interior edge are refused. The chord-duplicate half must fire as well -- two consecutive rim
    edges joined across their shared rim vertex's neighbour -- since that is the failure
    ``validate`` exists for and ``join_closest_components`` relies on it on every join.

    Not a library comparison either: meshlib returns a falsy result where this raises. The same
    edge twice is refused too, and ``validate=False`` is shown to skip every one of these checks,
    which is what the switch is for.
    """
    _, mesh_wp = saddle_graded
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    rim_np = od.boundary.oriented_boundary_edges(vertices_wp, faces_wp).numpy()
    rim = {(int(u), int(v)) for u, v in rim_np}
    assert len(rim) >= 16
    edge_far = (int(rim_np[len(rim_np) // 2][0]), int(rim_np[len(rim_np) // 2][1]))
    accepted = 0
    for u, v in rim_np:
        edge = (int(u), int(v))
        if edge == edge_far:
            continue
        # A pair near ``edge_far`` may be refused for its chord, never for being off the rim.
        try:
            od.holes.bridge_edges(vertices_wp, faces_wp, edge, edge_far)
        except ValueError as error:
            message = str(error)
        else:
            message = ""
            accepted += 1
        assert message == "" or "non-manifold" in message
    assert accepted > len(rim) // 2
    edge_a = (int(rim_np[0][0]), int(rim_np[0][1]))
    with pytest.raises(ValueError, match=r"edge_a=.*is not a boundary edge"):
        od.holes.bridge_edges(vertices_wp, faces_wp, (edge_a[1], edge_a[0]), edge_far)
    faces_np = faces_wp.numpy().reshape(-1, 3)
    # An interior edge sharing no vertex with ``edge_far``, so the unvalidated bridge below is a
    # full two-triangle patch.
    interior = next(
        (int(a), int(b))
        for a, b in faces_np[:, :2]
        if (int(a), int(b)) not in rim
        and (int(b), int(a)) not in rim
        and not {int(a), int(b)} & set(edge_far)
    )
    with pytest.raises(ValueError, match=r"edge_b=.*is not a boundary edge"):
        od.holes.bridge_edges(vertices_wp, faces_wp, edge_a, interior)
    with pytest.raises(ValueError, match="different edges"):
        od.holes.bridge_edges(vertices_wp, faces_wp, edge_a, edge_a)

    # Two rim edges one apart share no vertex, but the vertex between them already joins both ends,
    # so the patch's own side would be a second edge there.
    successors = _rim_successors(vertices_wp, faces_wp)
    middle = successors[edge_a[1]]
    edge_next = (middle, successors[middle])
    with pytest.raises(ValueError, match="non-manifold"):
        od.holes.bridge_edges(vertices_wp, faces_wp, edge_a, edge_next)

    assert (
        od.holes.bridge_edges(vertices_wp, faces_wp, interior, edge_far, False).size
        == faces_wp.size + 6
    )


def test_bridge_edges_smooth_opposed_edges_stay_finite(device: str) -> None:
    """
    Not a library comparison: meshlib fairs a different curve, so it has no opinion on this input.

    The strip's width direction is interpolated from ``edge_a``'s to ``edge_b``'s and renormalized.
    When the two edges are wound so those directions are **anti-parallel** the blend passes through
    the zero vector at the halfway sample, and the strip has to make a half turn whose axis is
    arbitrary -- a jump discontinuity, not a value. The two coplanar triangles below are that
    configuration: both edges run along ``+x``, ``edge_a``'s face is below its edge and ``edge_b``'s
    above, so ``pa0 - pa1`` and ``pb1 - pb0`` are exactly opposed.

    The documented behaviour is a twisted strip, not an error -- the function's own note already
    says a strip across nearly opposed edges can fold -- so what is pinned here is that every
    position it returns is finite and that the strip is the full one, not a collapsed fan.

    **Bug class excluded:** a division by the zero-length blend. **Mutation probe, measured against
    a detached pre-fix worktree:** the unguarded normalization returns **2 NaN rows of 10**, with
    nothing raised and only a NumPy ``RuntimeWarning`` on stderr.
    """
    vertices_np = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.0, 3.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.5, 4.0, 0.0],
        ]
    )
    faces_np = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)

    strip_vertices_wp, strip_faces_wp = od.holes.bridge_edges_smooth(
        vertices_wp, faces_wp, (0, 1), (3, 4), 0.5
    )

    positions_np = strip_vertices_wp.numpy()
    assert len(positions_np) > vertices_np.shape[0]  # non-vacuity: it really did subdivide
    assert np.isfinite(positions_np).all()
    # A full strip, not the collapsed one-segment fan: two triangles per segment.
    n_new_faces = (strip_faces_wp.size - faces_wp.size) // 3
    assert n_new_faces > 2
    _normals_wp, areas_wp = od.triangles.face_normals_and_areas(strip_vertices_wp, strip_faces_wp)
    assert np.isfinite(areas_wp.numpy()).all()


def test_bridge_edges_smooth_one_segment_is_bridge_edges(device: str) -> None:
    """
    Ordito against ordito: a ``sampling_step`` longer than the gap gives ``bridge_edges``' patch.

    Only ``bridge_edges_smooth`` has a MeshLib oracle (above); this pins its one-segment branch,
    where the strip has no interior samples, to the flat patch of
    [`bridge_edges`][ordito.holes.bridge_edges]: the same vertices and the same appended faces.
    """
    vertices_np = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.5, 2.0, 0.0],
        ]
    )
    faces_np = np.array([[0, 1, 2], [3, 5, 4]], dtype=np.int64)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)

    smooth_vertices_wp, smooth_faces_wp = od.holes.bridge_edges_smooth(
        vertices_wp, faces_wp, (0, 1), (4, 3), 100.0
    )
    flat_faces_wp = od.holes.bridge_edges(vertices_wp, faces_wp, (0, 1), (4, 3))

    assert np.array_equal(smooth_vertices_wp.numpy(), vertices_np.astype(np.float32))
    assert smooth_faces_wp.size == faces_wp.size + 6  # non-vacuity: two patch triangles
    assert np.array_equal(smooth_faces_wp.numpy(), flat_faces_wp.numpy())


def test_bridges_report_provenance(device: str) -> None:
    """
    Not a library comparison: no reference reports where a bridge's elements came from.

    Two parallel grids facing away from each other: the flat bridge appends two sourceless
    triangles, the smooth strip (either method) also appends vertices placed on its curve, which
    have no source either. Every input vertex and face is its own source, and asking for the
    provenance does not change the answer.
    """
    grid_vertices, grid_faces = od.creation.grid(count=(3, 3), device=device)
    lower = grid_vertices.numpy()
    vertices_wp = wp.array(
        np.vstack([lower, lower + np.array([0.0, 0.0, 1.0])]), dtype=wp.vec3, device=device
    )
    faces_wp = wp.array(
        np.concatenate([od.repair.reverse_winding(grid_faces).numpy(), grid_faces.numpy() + 9]),
        dtype=wp.int32,
        device=device,
    )
    n_vertices = vertices_wp.size

    bridged_wp, flat = od.holes.bridge_edges(
        vertices_wp, faces_wp, (0, 1), (10, 9), return_provenance=True
    )
    assert np.array_equal(
        bridged_wp.numpy(), od.holes.bridge_edges(vertices_wp, faces_wp, (0, 1), (10, 9)).numpy()
    )
    assert_provenance_describes(
        flat, vertices_wp, faces_wp, vertices_wp, bridged_wp, sourceless=True
    )
    assert (flat.face_index.numpy()[faces_wp.size // 3 :] == -1).all()

    for method in ("hermite", "meshlib"):
        strip_vertices_wp, strip_faces_wp, strip = od.holes.bridge_edges_smooth(
            vertices_wp, faces_wp, (0, 1), (10, 9), 0.25, method=method, return_provenance=True
        )
        plain_vertices_wp, plain_faces_wp = od.holes.bridge_edges_smooth(
            vertices_wp, faces_wp, (0, 1), (10, 9), 0.25, method=method
        )
        assert np.array_equal(strip_vertices_wp.numpy(), plain_vertices_wp.numpy())
        assert np.array_equal(strip_faces_wp.numpy(), plain_faces_wp.numpy())
        assert strip_vertices_wp.size > n_vertices  # non-vacuity: the strip has interior samples
        assert_provenance_describes(
            strip, vertices_wp, faces_wp, strip_vertices_wp, strip_faces_wp, sourceless=True
        )
        assert (strip.vertex_index.numpy()[n_vertices:] == -1).all()


# Not ``saddle_graded``: its rim edges 0 and 12 lie along one side of the grid, where the smooth
# strip and the chord nearly coincide -- ordito's strip is 0.066 from MeshLib's but the flat patch
# only 0.126, under the 0.227 bound, so the comparison could not fail a chord-spanning strip there.
@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
@pytest.mark.parity("bridge_edges_smooth", "meshlib")
def test_bridge_edges_smooth_matches_meshlib(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class C against ``makeSmoothBridge``: the two strips as surfaces, at two-sided Hausdorff.

    No correspondence exists to compare element-wise, and the two curves are not the same
    construction: ordito spans the gap with one cubic Hermite segment while meshlib fairs a
    resampled control polyline with an iterative stabilized solver, so the strips carry different
    vertex counts (measured 16 against 18 at ``sampling_step=0.25``) and no shared
    parameterization. What *is* comparable is where the strip goes, so both are extracted as
    surfaces and compared with
    [`hausdorff_surface_two_sided`][tests.comparisons.hausdorff_surface_two_sided].

    The bug class this excludes is a strip that spans the gap along the **chord** rather than
    leaving both surfaces tangentially -- the whole reason the function exists over
    [`bridge_edges`][ordito.holes.bridge_edges]. Mutation probe: the flat two-triangle patch over
    the same pair measures **0.4942** against the smooth strip's **0.0755** agreement with meshlib,
    a margin of **6.5x**. The bound is set at 3x the measured agreement, which the flat patch
    misses by 2.2x -- so a chord-spanning implementation fails here rather than passing loosely.

    Measured across three edge separations and two sampling steps, the agreement ranges 0.059 to
    0.228 and the flat-patch margin 2.8x to 8.4x; the point pinned here is the finest of them.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    rim_np = od.boundary.oriented_boundary_edges(vertices_wp, faces_wp).numpy()
    edge_a = (int(rim_np[0][0]), int(rim_np[0][1]))
    edge_b = (int(rim_np[12][0]), int(rim_np[12][1]))
    sampling_step = 0.25

    n_vertices, n_faces = vertices_wp.size, faces_wp.size // 3
    strip_vertices_wp, strip_faces_wp = od.holes.bridge_edges_smooth(
        vertices_wp, faces_wp, edge_a, edge_b, sampling_step
    )
    assert strip_vertices_wp.size > n_vertices  # non-vacuity: it really did subdivide
    assert od.validation.is_edge_manifold(strip_faces_wp)
    assert warp_to_trimesh(strip_vertices_wp, strip_faces_wp).is_winding_consistent
    assert len(od.boundary.boundary_loops(strip_vertices_wp, strip_faces_wp)) == 2

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    result_ml = mm.makeSmoothBridge(
        mesh_ml,
        _meshlib_hole_edge(mesh_ml, edge_a),
        _meshlib_hole_edge(mesh_ml, edge_b),
        sampling_step,
    )
    assert result_ml.newFaces > 2  # non-vacuity: meshlib subdivided rather than emitting one quad
    smooth_ml = meshlib_to_trimesh(mesh_ml)

    strip_tm = warp_to_trimesh(strip_vertices_wp, strip_faces_wp).submesh(
        [np.arange(n_faces, strip_faces_wp.size // 3)], append=True
    )
    strip_ml = smooth_ml.submesh([np.arange(n_faces, len(smooth_ml.faces))], append=True)
    assert isinstance(strip_tm, tm.Trimesh)
    assert isinstance(strip_ml, tm.Trimesh)
    agreement = hausdorff_surface_two_sided(
        np.asarray(strip_tm.vertices),
        np.asarray(strip_tm.faces),
        np.asarray(strip_ml.vertices),
        np.asarray(strip_ml.faces),
    )
    assert agreement < 3.0 * 0.0755

    flat_faces_wp = od.holes.bridge_edges(vertices_wp, faces_wp, edge_a, edge_b)
    flat_tm = warp_to_trimesh(vertices_wp, flat_faces_wp).submesh(
        [np.arange(n_faces, flat_faces_wp.size // 3)], append=True
    )
    assert isinstance(flat_tm, tm.Trimesh)
    # The probe that makes the bound above mean something: a chord-spanning patch is 3x further.
    assert (
        hausdorff_surface_two_sided(
            np.asarray(flat_tm.vertices),
            np.asarray(flat_tm.faces),
            np.asarray(strip_ml.vertices),
            np.asarray(strip_ml.faces),
        )
        > 3.0 * agreement
    )


# Three edge pairs of ``saddle_graded``'s rim at two sampling steps: four, eleven and twenty-four
# segments' worth of splits, so the spline is resampled to different counts in its three fits.
# Then the rim edges after and before the first, which share a vertex with it (the quadrangle is a
# triangle, joined in either order), and the one two back. The last pair is the first named
# against the rim's direction: a rim edge is an unordered vertex pair.
@pytest.mark.parametrize(
    ("second_edge", "sampling_step", "reverse"),
    [
        (12, 0.25, False),
        (30, 0.1, False),
        (5, 0.1, False),
        (1, 0.1, False),
        (-1, 0.1, False),
        (-2, 0.1, False),
        (12, 0.25, True),
    ],
)
@pytest.mark.parity("bridge_edges_smooth_meshlib", "meshlib")
def test_bridge_edges_smooth_meshlib_method_matches_meshlib(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], second_edge: int, sampling_step: float, reverse: bool
) -> None:
    """
    Class A against ``makeSmoothBridge``: equal meshes up to numbering.

    ``method="meshlib"`` builds that library's quadrangle bridge and splits it along its fair
    spline, refitted three times to the resampled polyline, so the strips agree vertex for vertex.
    The fit's right-hand side is formed in single precision, as the reference forms it: widened
    first, every one of 200 random fits differed from the reference by an ulp, enough to move the
    resampling's last sample across its remainder (one segment more or less on two of these three
    pairs).
    """
    mesh_tm, mesh_wp = saddle_graded
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    rim_np = od.boundary.oriented_boundary_edges(vertices_wp, faces_wp).numpy()
    edge_a = (int(rim_np[0][0]), int(rim_np[0][1]))
    edge_b = (int(rim_np[second_edge][0]), int(rim_np[second_edge][1]))

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    result_ml = mm.makeSmoothBridge(
        mesh_ml,
        _meshlib_hole_edge(mesh_ml, edge_a),
        _meshlib_hole_edge(mesh_ml, edge_b),
        sampling_step,
    )
    bridged_ml = meshlib_to_trimesh(mesh_ml)
    assert result_ml.newFaces > 0  # non-vacuity: the reference bridged the pair

    if reverse:
        edge_a, edge_b = (edge_a[1], edge_a[0]), (edge_b[1], edge_b[0])
    bridged_wp = od.holes.bridge_edges_smooth(
        vertices_wp, faces_wp, edge_a, edge_b, sampling_step, method="meshlib"
    )
    assert bridged_wp[1].size // 3 == len(bridged_ml.faces)
    bridged_ml_wp = numpy_to_warp(bridged_ml.vertices, bridged_ml.faces, vertices_wp.device)
    assert od.equality.meshes_allclose(*bridged_wp, *bridged_ml_wp)


# ---------------------------------------------------------------------------
# join_closest_components
# ---------------------------------------------------------------------------


def _join_rim_rows(rim: Any) -> tuple[np.ndarray, np.ndarray]:
    """``holes._JoinRim``'s current ``(n_boundary, 2)`` rows and each row's component name."""
    parity, count = rim.state.numpy()[kernel_holes.JOIN_PARITY : kernel_holes.JOIN_PARITY + 2]
    rows_np = rim.rows.numpy()[int(parity), : int(count)]
    return rows_np[:, :2], rows_np[:, 2]


def _open_shells_tm(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], count: int, gap: float = 3.0
) -> tm.Trimesh:
    """``count`` copies of ``saddle_graded`` in a row, each ``gap`` apart along ``x``."""
    mesh_tm, _mesh_wp = saddle_graded
    shells_tm = []
    for index in range(count):
        shell_tm = mesh_tm.copy()
        shell_tm.apply_translation([gap * index, 0.0, 0.0])
        shells_tm.append(shell_tm)
    return cast("tm.Trimesh", tm.util.concatenate(shells_tm))


@pytest.mark.parity("join_closest_components", "pymeshfix")
@pytest.mark.parametrize("count", [2, 3])
def test_join_closest_components_matches_pymeshfix(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], device: str, count: int
) -> None:
    """
    Class B: the same joins, compared through the counts and the join distance.

    ``join_closest_components`` picks the globally closest pair of boundary *vertices* and bridges
    an oriented edge at each, as MeshFix does. On this fixture the choice is a tie -- the shells'
    facing rims are copies a fixed gap apart, so many vertex pairs sit at exactly the minimum
    distance -- and the two libraries break it differently: measured, ordito bridges at vertices
    1122 / 1123 against 1156 / 1190 and MeshFix at 1154 / 1155 against 1188 / 1189. So the patches
    are not compared triangle for triangle; what is asserted is what both claim: the face count, the
    boundary loop count, the component count, that no vertex was added, and that **each bridge
    spans the globally closest pair** -- its shortest cross-shell edge equals the minimum distance
    between two shells' rim vertices, on both sides (measured: 1.0 everywhere).

    The transform is the counts, and the identity ``2 * (count - 1)`` faces added is what makes them
    an oracle for *how many* joins happened rather than merely that something did: each bridge is
    one quadrilateral split along a diagonal, so a filler that fanned a whole rim or added a vertex
    would fail on the count before anything else.

    The merged rim is left **open** on purpose -- one loop out, not zero -- because closing it is
    [`fill_min_weight`][ordito.holes.fill_min_weight]'s job, and asserting that is what pins the
    division of labour between the two.
    """
    mesh_tm = _open_shells_tm(saddle_graded, count)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    n_faces = faces_wp.size // 3
    assert len(od.boundary.boundary_loops(vertices_wp, faces_wp)) == count

    joined_wp = od.holes.join_closest_components(vertices_wp, faces_wp)
    joined_tm = warp_to_trimesh(vertices_wp, joined_wp)

    tin_pmf = trimesh_to_pymeshfix(mesh_tm)
    assert tin_pmf.n_boundaries == count  # the loader left the shells alone
    tin_pmf.join_closest_components()
    vertices_pmf, faces_pmf = pymeshfix_to_numpy(tin_pmf)
    joined_pmf = tm.Trimesh(vertices_pmf, faces_pmf, process=False)

    assert faces_pmf.shape[0] == n_faces + 2 * (count - 1)  # the reference really joined
    assert tin_pmf.n_boundaries == 1
    assert joined_wp.size // 3 == faces_pmf.shape[0]
    assert vertices_pmf.shape[0] == mesh_tm.vertices.shape[0]
    assert len(od.boundary.boundary_loops(vertices_wp, joined_wp)) == 1
    assert len(joined_tm.split(only_watertight=False)) == 1
    assert len(joined_pmf.split(only_watertight=False)) == 1
    # Both bridges join at the closest pair of rim vertices, whichever tied pair each picked.
    n_shell = saddle_graded[0].vertices.shape[0]
    points_np = np.asarray(mesh_tm.vertices)
    rim_np = np.unique(mesh_tm.edges_sorted[tm.grouping.group_rows(mesh_tm.edges_sorted, 1)])
    gaps_np = np.linalg.norm(points_np[rim_np][:, None] - points_np[rim_np][None], axis=2)
    closest = float(gaps_np[rim_np[:, None] // n_shell != rim_np[None] // n_shell].min())
    original_rows = {tuple(sorted(row)) for row in mesh_tm.faces.tolist()}
    for joined_rows in (joined_wp.numpy().reshape(-1, 3).tolist(), faces_pmf.tolist()):
        spans: dict[tuple[int, int], float] = {}  # shortest bridge edge per joined pair of shells
        for row in joined_rows:
            if tuple(sorted(row)) in original_rows:
                continue
            for a, b in ((row[0], row[1]), (row[1], row[2]), (row[2], row[0])):
                shells = (min(a, b) // n_shell, max(a, b) // n_shell)
                if shells[0] != shells[1]:
                    span = float(np.linalg.norm(points_np[a] - points_np[b]))
                    spans[shells] = min(spans.get(shells, float("inf")), span)
        assert len(spans) == count - 1
        assert np.allclose(list(spans.values()), closest, rtol=1e-5, atol=1e-5)
    assert od.validation.is_edge_manifold(joined_wp)
    # The prefix is the input face buffer: bridge triangles are appended, never interleaved.
    assert np.array_equal(joined_wp.numpy()[: faces_wp.size], faces_wp.numpy())


@pytest.mark.parametrize("count", [3])
def test_join_closest_components_rim_tracks_the_regrouped_boundary(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], device: str, count: int
) -> None:
    """
    Ordito against ordito: the rim edited join by join is the rim a regroup would find.

    ``join_closest_components`` no longer regroups the face buffer between joins; each round's
    launch edits its device boundary table and component labels as its patch dictates. The
    pymeshfix comparison above carries the oracle for the joins themselves. This pins the edit:
    after every join, the table
    (rows and their order, which is the pairing's tie-break) equals
    ``oriented_boundary_edges`` of the faces so far put in ascending undirected key, ties in its
    halfedge order (the order the table is built in), and the labels partition the rows as
    ``face_connected_component_labels`` does. The shells are a regular row, so the distances
    carry exact ties and the row order is live.
    """
    mesh_tm = _open_shells_tm(saddle_graded, count, gap=2.2)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    holes = od.holes
    rim = holes._join_rim(vertices_wp, faces_wp)  # pyright: ignore[reportPrivateUsage]
    assert rim is not None
    max_distance_sq = wp.float32(float("inf"))
    for _ in range(count - 1):
        holes._join_rounds(rim, max_distance_sq)  # pyright: ignore[reportPrivateUsage]
        assert not holes._join_done(rim)  # pyright: ignore[reportPrivateUsage]
        n_patch = holes._join_patch_size(rim)  # pyright: ignore[reportPrivateUsage]
        faces_np = np.concatenate([faces_wp.numpy(), rim.patch.numpy()[:n_patch]])
        current_wp = wp.array(faces_np, dtype=wp.int32, device=device)
        rows_np = od.boundary.oriented_boundary_edges(vertices_wp, current_wp).numpy()
        keys_np = rows_np.max(axis=1).astype(np.int64) * len(mesh_tm.vertices) + rows_np.min(axis=1)
        rows_np = rows_np[np.argsort(keys_np, kind="stable")]
        assert np.array_equal(_join_rim_rows(rim)[0], rows_np)
        face_labels_np = od.adjacency.face_connected_component_labels(current_wp).numpy()
        tail_faces_np = np.array(
            [
                np.flatnonzero((faces_np.reshape(-1, 3) == tail).any(axis=1))[0]
                for tail in rows_np[:, 0]
            ]
        )
        expected_np = face_labels_np[tail_faces_np]
        labels_np = _join_rim_rows(rim)[1]
        assert same_partition(labels_np, expected_np)
    holes._join_rounds(rim, max_distance_sq)  # pyright: ignore[reportPrivateUsage]
    assert holes._join_done(rim)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("max_distance", [None, 0.2])
def test_join_closest_components_one_launch_matches_a_launch_a_round(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], device: str, max_distance: float | None
) -> None:
    """
    Ordito against ordito: every round in one launch edits the rim as a launch a round does.

    The CPU device runs ``kernels/holes.join_rounds`` (one block walking the rows, then the
    bridge, round after round); the other schedule is ``join_round``, a block a row and a launch a
    round. Both run here on either device, ``join_rounds`` with the block's full lane count on
    CUDA. That does not pin its two barriers: removing the first passed three runs out of three
    (the race is real but rarely lost at 64 lanes). The pymeshfix comparison carries the oracle
    for the joins. ``max_distance=0.2`` admits the first join only, so the rounds stop early,
    which the one-launch form must do by itself.
    """
    mesh_tm = _open_shells_tm(saddle_graded, 5, gap=2.2)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    max_distance_sq = wp.float32(float("inf") if max_distance is None else max_distance**2)
    edits = []
    for serial in (True, False):
        holes = od.holes
        rim = holes._join_rim(vertices_wp, faces_wp)  # pyright: ignore[reportPrivateUsage]
        assert rim is not None
        holes._join_rounds(rim, max_distance_sq, rim.rounds, serial=serial)  # pyright: ignore[reportPrivateUsage]
        edits.append(
            (
                rim.patch.numpy()[: holes._join_patch_size(rim)],  # pyright: ignore[reportPrivateUsage]
                _join_rim_rows(rim)[0],
                holes._join_done(rim),  # pyright: ignore[reportPrivateUsage]
            )
        )
    assert edits[0][0].size > 0, "fixture joined nothing"
    assert edits[0][2] == (max_distance is not None), "the bound did not stop the rounds early"
    assert np.array_equal(edits[0][0], edits[1][0])
    assert np.array_equal(edits[0][1], edits[1][1])
    assert edits[0][2] == edits[1][2]


def test_join_closest_components_joins_the_nearest_pair(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], device: str
) -> None:
    """
    Not a library comparison: *which* shells get joined, which the count identity cannot see.

    Three shells in a row are an ambiguous test of the pairing -- every greedy order ends with one
    component -- so this places the third shell far off the line, so that the only two-join sequence
    a nearest-link rule can produce is (near pair first, distant shell second). With ``max_joins=1``
    the answer is visible directly: exactly the two close shells become one component and the far
    one is still on its own.
    """
    mesh_tm, _mesh_wp = saddle_graded
    near_tm = mesh_tm.copy()
    near_tm.apply_translation([2.5, 0.0, 0.0])
    far_tm = mesh_tm.copy()
    far_tm.apply_translation([0.0, 40.0, 0.0])
    combined_tm = tm.util.concatenate([mesh_tm, near_tm, far_tm])
    assert isinstance(combined_tm, tm.Trimesh)
    vertices_wp, faces_wp = numpy_to_warp(combined_tm.vertices, combined_tm.faces, device)
    n_faces = faces_wp.size // 3

    once_wp = od.holes.join_closest_components(vertices_wp, faces_wp, max_joins=1)
    components = warp_to_trimesh(vertices_wp, once_wp).split(only_watertight=False)

    assert once_wp.size // 3 == n_faces + 2
    assert len(components) == 2
    # The joined component is the two near shells; the untouched one is the far shell alone.
    sizes = sorted(len(component.faces) for component in components)
    assert sizes == [n_faces // 3, 2 * (n_faces // 3) + 2]
    assert max(component.vertices[:, 1].max() for component in components) > 39.0


class _JoinBounds(TypedDict, total=False):
    max_distance: float
    max_joins: int


@pytest.mark.parametrize(
    ("kwargs", "expected_joins"),
    [({"max_distance": 0.1}, 0), ({"max_distance": 10.0}, 2), ({"max_joins": 0}, 0)],
)
def test_join_closest_components_respects_its_bounds(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], device: str, kwargs: _JoinBounds, expected_joins: int
) -> None:
    """
    Not a library comparison: ``max_distance`` and ``max_joins`` have no pymeshfix counterpart.

    MeshFix joins unconditionally until the mesh is connected, which on a mesh holding genuinely
    separate objects welds them; both bounds are ordito's addition, and their defaults reproduce
    the reference (see [`test_join_closest_components_matches_pymeshfix`]). The shells here are 3.0
    apart, so a 0.1 bound admits nothing and a 10.0 bound admits everything -- straddling the gap
    rather than testing one side of it.
    """
    mesh_tm = _open_shells_tm(saddle_graded, 3)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    n_faces = faces_wp.size // 3

    joined_wp = od.holes.join_closest_components(vertices_wp, faces_wp, **kwargs)

    assert joined_wp.size // 3 == n_faces + 2 * expected_joins


def test_join_closest_components_leaves_closed_and_single_meshes_alone(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
    device: str,
) -> None:
    """
    Not a library comparison: the three inputs with nothing to join, each for a different reason.

    Two *closed* shells have no boundary to bridge to, one open shell has no second component, and
    a closed mesh has neither. All three come back as a copy of the input rather than raising or
    welding something -- which is what makes the function safe to put at a fixed point in a
    pipeline.
    """
    mesh_tm, _mesh_wp = sphere_irregular
    second_tm = mesh_tm.copy()
    second_tm.apply_translation([5.0, 0.0, 0.0])
    for source_tm in (tm.util.concatenate([mesh_tm, second_tm]), _open_shells_tm(saddle_graded, 1)):
        assert isinstance(source_tm, tm.Trimesh)
        vertices_wp, faces_wp = numpy_to_warp(source_tm.vertices, source_tm.faces, device)
        joined_wp = od.holes.join_closest_components(vertices_wp, faces_wp)
        assert np.array_equal(joined_wp.numpy(), faces_wp.numpy())
        assert joined_wp.ptr != faces_wp.ptr


def test_join_closest_components_treats_a_shared_vertex_as_connected(
    device: str, t_vertex_patch: tuple[np.ndarray, np.ndarray]
) -> None:
    """
    Not a library comparison: pymeshfix's loader rewrites a bowtie before it joins anything.

    Two face components that share a vertex (a bowtie) are one component, so nothing is bridged.
    Labelled by face adjacency instead, the shared vertex went to one side and the closest rim pair
    could be the two ends of an interior edge: the patch then reversed an input face across it and
    left an edge with three faces (1 421 of 3 000 random placements of the first connectivity
    below). ``t_vertex_patch`` shares two vertices between its face components. Each input is
    checked edge-manifold first, so the unchanged output is the answer and not a skipped input; a
    copy with one triangle moved off the shared vertex still joins, with two triangles.
    """
    bowtie_np = np.array([[0, 1, 2], [1, 0, 3], [0, 4, 5]], dtype=np.int32)
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(20):
        vertices_np = rng.normal(size=(6, 3))
        vertices_np[0] = 0.0
        cases.append((vertices_np, bowtie_np))
    cases.append(t_vertex_patch)
    for vertices_np, faces_np in cases:
        assert max(_edge_face_counts(faces_np).values()) <= 2
        vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
        joined_wp = od.holes.join_closest_components(vertices_wp, faces_wp)
        assert np.array_equal(joined_wp.numpy(), faces_wp.numpy())

    # Vertex 0 of the lone triangle split off as a new vertex 6: two components, one bridge.
    vertices_np = np.vstack([cases[0][0], np.array([[0.0, 0.0, 0.5]])])
    split_np = np.array([[0, 1, 2], [1, 0, 3], [6, 4, 5]], dtype=np.int32)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, split_np, device)
    joined_np = od.holes.join_closest_components(vertices_wp, faces_wp).numpy().reshape(-1, 3)
    assert joined_np.shape[0] == split_np.shape[0] + 2
    assert max(_edge_face_counts(joined_np).values()) <= 2


def _edge_face_counts(faces_np: np.ndarray) -> collections.Counter[tuple[int, int]]:
    """Faces on each undirected edge of a ``(n_faces, 3)`` face array."""
    counts: collections.Counter[tuple[int, int]] = collections.Counter()
    for a, b, c in faces_np.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            counts[min(u, v), max(u, v)] += 1
    return counts


def test_join_closest_components_reports_provenance(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], device: str
) -> None:
    """
    Not a library comparison: no reference reports where a join's elements came from.

    Three open shells take two joins of two triangles each, none of which has a source; every
    input vertex and face is its own, and asking for the provenance does not change the faces.
    """
    mesh_tm = _open_shells_tm(saddle_graded, 3)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
    n_faces = faces_wp.size // 3

    joined_wp, provenance = od.holes.join_closest_components(
        vertices_wp, faces_wp, return_provenance=True
    )
    assert np.array_equal(
        joined_wp.numpy(), od.holes.join_closest_components(vertices_wp, faces_wp).numpy()
    )
    assert joined_wp.size // 3 == n_faces + 4
    assert_provenance_describes(
        provenance, vertices_wp, faces_wp, vertices_wp, joined_wp, sourceless=True
    )
    assert np.array_equal(provenance.face_index.numpy()[:n_faces], np.arange(n_faces))


@pytest.mark.parametrize("method", ["parallel", "meshlib"])
@pytest.mark.parametrize("smooth_curvature", [False, True])
def test_smooth_patches_report_provenance(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
    device: str,
    smooth_curvature: bool,
    method: Literal["parallel", "meshlib"],
) -> None:
    """
    Not a library comparison: no reference reports where a smooth patch's elements came from.

    ``fill_smooth`` (a hole of ``saddle_graded``'s with a centre ring cut out), ``refill_region``
    (the top of ``sphere_irregular``) and ``stitch_smooth`` (two spherical caps, input A then B)
    each chain their patch's provenance with the refinement's. Without smoothing the input
    positions carried through it are the output's, refined patch vertices included, and the patch
    faces have no source; with it the refined vertices move, and every claim but the position one
    still holds. ``triangulate_only`` reports the patch alone. Asking for the provenance does not
    change the answer. Under ``method="meshlib"`` a split of a rim edge also cuts the face outside
    it, whose appended half names that face.
    """
    checks = []

    _, saddle_wp = saddle_graded
    vertices_wp, faces_wp = saddle_wp.points, saddle_wp.indices
    centres_np = vertices_wp.numpy()[faces_wp.numpy().reshape(-1, 3)].mean(axis=1)
    keep_wp = wp.array(
        np.linalg.norm(centres_np[:, :2], axis=1) > 0.3, dtype=wp.bool, device=vertices_wp.device
    )
    holed_wp, holed_faces_wp = od.selection.submesh_from_face_mask(vertices_wp, faces_wp, keep_wp)
    kwargs: dict[str, Any] = {
        "smooth_curvature": smooth_curvature,
        "max_edge": 0.05,
        "method": method,
    }
    checks.append(
        (
            holed_wp,
            holed_faces_wp,
            od.holes.fill_smooth(holed_wp, holed_faces_wp, **kwargs),
            od.holes.fill_smooth(holed_wp, holed_faces_wp, return_provenance=True, **kwargs),
        )
    )
    checks.append(
        (
            holed_wp,
            holed_faces_wp,
            od.holes.fill_smooth(holed_wp, holed_faces_wp, triangulate_only=True, method=method),
            od.holes.fill_smooth(
                holed_wp,
                holed_faces_wp,
                triangulate_only=True,
                return_provenance=True,
                method=method,
            ),
        )
    )

    _, sphere_wp = sphere_irregular
    sphere_v, sphere_f = sphere_wp.points, sphere_wp.indices
    sphere_centres_np = sphere_v.numpy()[sphere_f.numpy().reshape(-1, 3)].mean(axis=1)
    top = np.percentile(sphere_centres_np[:, 2], 85)
    region_wp = wp.array(sphere_centres_np[:, 2] > top, dtype=wp.bool, device=sphere_v.device)
    refill: dict[str, Any] = {"smooth_curvature": smooth_curvature, "method": method}
    checks.append(
        (
            sphere_v,
            sphere_f,
            od.holes.refill_region(sphere_v, sphere_f, region_wp, **refill),
            od.holes.refill_region(sphere_v, sphere_f, region_wp, return_provenance=True, **refill),
        )
    )

    top_v, top_f = od.creation.sphere_cap(angle=np.pi / 3, subdivisions=2, device=device)
    bottom_v = wp.array(top_v.numpy() * [1.0, 1.0, -1.0], dtype=wp.vec3, device=device)
    bottom_f = od.repair.reverse_winding(top_f)
    both_v, both_f = od.combine.concatenate([(top_v, top_f), (bottom_v, bottom_f)])
    stitch: dict[str, Any] = {
        "smooth_curvature": smooth_curvature,
        "max_edge": 0.25,
        "method": method,
    }
    checks.append(
        (
            both_v,
            both_f,
            od.holes.stitch_smooth(top_v, top_f, bottom_v, bottom_f, **stitch),
            od.holes.stitch_smooth(
                top_v, top_f, bottom_v, bottom_f, return_provenance=True, **stitch
            ),
        )
    )

    for input_v, input_f, plain, (new_v, new_f, provenance) in checks:
        assert np.array_equal(new_v.numpy(), plain[0].numpy())
        assert np.array_equal(new_f.numpy(), plain[1].numpy())
        assert new_f.size > input_f.size  # non-vacuity: every call adds a patch
        assert_provenance_describes(
            provenance,
            input_v,
            input_f,
            new_v,
            new_f,
            positions_reproduce=not smooth_curvature,
            faces_inside_sources=not smooth_curvature,
            sourceless=True,
        )
        assert (provenance.vertex_index.numpy() >= 0).all()
        assert (provenance.face_index.numpy() == -1).any()


def test_min_weight_stitches_report_provenance(device: str) -> None:
    """
    Not a library comparison: no reference reports where a stitch's elements came from.

    The input is the two caps concatenated, A first: every input vertex and face is its own source
    and the band triangles have none. Asking for the provenance does not change the answer.
    """
    top_v, top_f = od.creation.sphere_cap(angle=np.pi / 3, subdivisions=2, device=device)
    bottom_v = wp.array(top_v.numpy() * [1.0, 1.0, -1.0], dtype=wp.vec3, device=device)
    bottom_f = od.repair.reverse_winding(top_f)
    both_v, both_f = od.combine.concatenate([(top_v, top_f), (bottom_v, bottom_f)])
    n_faces = both_f.size // 3

    new_v, new_f, provenance = od.holes.stitch_min_weight(
        top_v, top_f, bottom_v, bottom_f, return_provenance=True
    )
    plain_v, plain_f = od.holes.stitch_min_weight(top_v, top_f, bottom_v, bottom_f)
    assert np.array_equal(new_v.numpy(), plain_v.numpy())
    assert np.array_equal(new_f.numpy(), plain_f.numpy())
    assert new_f.size > both_f.size
    assert_provenance_describes(provenance, both_v, both_f, new_v, new_f, sourceless=True)
    assert np.array_equal(provenance.face_index.numpy()[:n_faces], np.arange(n_faces))
    assert (provenance.face_index.numpy()[n_faces:] == -1).all()


@pytest.mark.parametrize("swapped", [False, True])
def test_greedy_stitches_report_provenance(device: str, swapped: bool) -> None:
    """
    Not a library comparison: no reference reports where a stitch's elements came from.

    The input is the caller's two meshes concatenated, A first, whichever the stitch puts first:
    with A's rim the shorter (``swapped``) the output leads with B's mesh, and a provenance that
    ignored the swap would name A's elements for B's. Every input vertex and face is its own
    source and the bridge triangles have none; ``stitch`` and ``stitch_loops`` agree, and asking
    for the provenance does not change the answer.
    """
    (_, _, small_v, small_f), (_, _, large_v, large_f) = _capsule_halves(device, 7, 13, 0.7)
    if swapped:
        va, fa, vb, fb = small_v, small_f, large_v, large_f
    else:
        va, fa, vb, fb = large_v, large_f, small_v, small_f
    both_v, both_f = od.combine.concatenate([(va, fa), (vb, fb)])
    n_vertices, n_faces = both_v.size, both_f.size // 3

    new_v, new_f, provenance = od.holes.stitch(va, fa, vb, fb, return_provenance=True)
    plain_v, plain_f = od.holes.stitch(va, fa, vb, fb)
    assert np.array_equal(new_v.numpy(), plain_v.numpy())
    assert np.array_equal(new_f.numpy(), plain_f.numpy())
    assert new_f.size > both_f.size
    assert_provenance_describes(provenance, both_v, both_f, new_v, new_f, sourceless=True)
    # The output leads with the longer rim's mesh: B's once swapped.
    vertex_shift, face_shift = (va.size, fa.size // 3) if swapped else (0, 0)
    assert np.array_equal(
        provenance.vertex_index.numpy(), (np.arange(n_vertices) + vertex_shift) % n_vertices
    )
    assert np.array_equal(
        provenance.face_index.numpy()[:n_faces], (np.arange(n_faces) + face_shift) % n_faces
    )
    assert (provenance.face_index.numpy()[n_faces:] == -1).all()

    loop_a = od.boundary.boundary_loops(va, fa)[0]
    loop_b = od.boundary.boundary_loops(vb, fb)[0]
    loop_v, loop_f, loop_provenance = od.holes.stitch_loops(
        va, fa, loop_a, vb, fb, loop_b, return_provenance=True
    )
    assert np.array_equal(loop_v.numpy(), new_v.numpy())
    assert np.array_equal(loop_f.numpy(), new_f.numpy())
    assert np.array_equal(loop_provenance.vertex_index.numpy(), provenance.vertex_index.numpy())
    assert np.array_equal(loop_provenance.face_index.numpy(), provenance.face_index.numpy())


_INVALID_ARGUMENT_CASES = [
    "fill_smooth_edge_weights",
    "stitch_watertight",
    "stitch_min_weight_watertight",
    "stitch_min_weight_metric",
    "stitch_smooth_watertight",
    "stitch_loops_two_vertex_loop",
    "join_closest_components_negative_max_joins",
    "stitch_smooth_edge_weights",
    "stitch_smooth_refine",
    "bridge_edges_smooth_sampling_step",
    "bridge_edges_smooth_method",
    "bridge_edges_smooth_unvalidated_reversed_edge",
    "stitch_loops_min_weight_two_vertex_loop",
    "stitch_loops_min_weight_face_range",
]


@pytest.mark.parametrize("case", _INVALID_ARGUMENT_CASES)
def test_invalid_arguments_raise(request: pytest.FixtureRequest, device: str, case: str) -> None:
    """
    Not a library comparison: the documented ``ValueError`` of each guard, by its message.

    The stitchers need exactly one boundary loop per side, so a watertight mesh (no loop) is
    refused; the loop-level engines need loops of at least three vertices; ``fill_smooth`` names
    its ``edge_weights`` options, ``stitch_min_weight`` its metrics and ``bridge_edges_smooth``
    its methods; ``join_closest_components`` refuses a negative join budget; a reversed rim
    edge handed to ``bridge_edges_smooth(validate=False)`` still finds no face to bridge from; and
    a face of the second mesh indexing past its ``n_vertices_b`` is named, the first mesh's faces
    being in range.
    """
    if case == "fill_smooth_edge_weights":
        _, mesh_wp = request.getfixturevalue("saddle_graded")
        with pytest.raises(ValueError, match="edge_weights must be"):
            od.holes.fill_smooth(mesh_wp.points, mesh_wp.indices, edge_weights="nope")
    elif case == "stitch_watertight":
        _, mesh_wp = request.getfixturevalue("sphere_irregular")
        _, _, va, fa = _cone_wp(device=device, n=10, apex_z=-1.0, rim_z=0.0)
        with pytest.raises(ValueError, match="exactly one boundary loop"):
            od.holes.stitch(mesh_wp.points, mesh_wp.indices, va, fa)
    elif case == "stitch_min_weight_watertight":
        _, mesh_wp = request.getfixturevalue("sphere_irregular")
        _, _, vb, fb = _cone_wp(device=device, n=8, apex_z=1.0, rim_z=0.5)
        with pytest.raises(ValueError, match="exactly one boundary loop"):
            od.holes.stitch_min_weight(mesh_wp.points, mesh_wp.indices, vb, fb)
    elif case == "stitch_min_weight_metric":
        (_, _, va, fa), (_, _, vb, fb) = _capsule_halves(device, 8, 8)
        with pytest.raises(ValueError, match="metric must be one of"):
            od.holes.stitch_min_weight(va, fa, vb, fb, metric="bogus")
    elif case == "stitch_smooth_watertight":
        _, mesh_wp = request.getfixturevalue("sphere_irregular")
        with pytest.raises(ValueError, match="exactly one boundary loop"):
            od.holes.stitch_smooth(mesh_wp.points, mesh_wp.indices, mesh_wp.points, mesh_wp.indices)
    elif case in {"stitch_loops_two_vertex_loop", "stitch_loops_min_weight_two_vertex_loop"}:
        _, _, va, fa = _cone_wp(device=device, n=8, apex_z=-1.0, rim_z=0.0)
        _, _, vb, fb = _cone_wp(device=device, n=8, apex_z=1.0, rim_z=0.5)
        loop_a = od.boundary.longest_boundary_loop(va, fa)
        tiny_loop = wp.array(np.array([0, 1], dtype=np.int32), dtype=wp.int32, device=device)
        stitcher = (
            od.holes.stitch_loops
            if case == "stitch_loops_two_vertex_loop"
            else od.holes.stitch_loops_min_weight
        )
        with pytest.raises(ValueError, match="at least 3 vertices"):
            stitcher(va, fa, loop_a, vb, fb, tiny_loop)
    elif case == "stitch_loops_min_weight_face_range":
        _, _, va, fa = _cone_wp(device=device, n=8, apex_z=-1.0, rim_z=0.0)
        _, _, vb, fb = _cone_wp(device=device, n=8, apex_z=1.0, rim_z=0.5)
        loop_a = od.boundary.longest_boundary_loop(va, fa)
        loop_b = od.boundary.longest_boundary_loop(vb, fb)
        past_np = np.concatenate([fb.numpy(), [0, 1, vb.size]]).astype(np.int32)
        past_wp = wp.array(past_np, dtype=wp.int32, device=device)
        with pytest.raises(ValueError, match=r"faces_b must index vertices in \[0, 9\)"):
            od.holes.stitch_loops_min_weight(
                va, fa, loop_a, vb, past_wp, loop_b, n_vertices_b=vb.size
            )
    elif case in {"stitch_smooth_edge_weights", "stitch_smooth_refine"}:
        (_, _, va, fa), (_, _, vb, fb) = _capsule_halves(device, 8, 8)
        if case == "stitch_smooth_edge_weights":
            with pytest.raises(ValueError, match="edge_weights must be 'cotan' or 'unit'"):
                od.holes.stitch_smooth(va, fa, vb, fb, edge_weights="nope")
        else:
            with pytest.raises(ValueError, match="unknown refine 'nope'"):
                od.holes.stitch_smooth(va, fa, vb, fb, refine="nope")  # pyright: ignore[reportArgumentType]  # deliberately off-menu
    elif case == "bridge_edges_smooth_sampling_step":
        _, mesh_wp = request.getfixturevalue("saddle_graded")
        with pytest.raises(ValueError, match="sampling_step must be positive"):
            od.holes.bridge_edges_smooth(mesh_wp.points, mesh_wp.indices, (0, 1), (2, 3), 0.0)
    elif case.startswith("bridge_edges_smooth_"):
        _, mesh_wp = request.getfixturevalue("saddle_graded")
        rim_np = od.boundary.oriented_boundary_edges(mesh_wp.points, mesh_wp.indices).numpy()
        edge_a = (int(rim_np[0][0]), int(rim_np[0][1]))
        edge_b = (int(rim_np[12][0]), int(rim_np[12][1]))
        if case == "bridge_edges_smooth_method":
            with pytest.raises(ValueError, match="method must be 'hermite' or 'meshlib'"):
                od.holes.bridge_edges_smooth(
                    mesh_wp.points,
                    mesh_wp.indices,
                    edge_a,
                    edge_b,
                    0.1,
                    method="nope",  # pyright: ignore[reportArgumentType]  # deliberately off-menu
                )
        else:
            with pytest.raises(ValueError, match="wound as their face winds"):
                od.holes.bridge_edges_smooth(
                    mesh_wp.points,
                    mesh_wp.indices,
                    (edge_a[1], edge_a[0]),
                    edge_b,
                    0.1,
                    validate=False,
                )
    else:
        mesh_tm = _open_shells_tm(request.getfixturevalue("saddle_graded"), 2)
        vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, device)
        with pytest.raises(ValueError, match="max_joins"):
            od.holes.join_closest_components(vertices_wp, faces_wp, max_joins=-1)
