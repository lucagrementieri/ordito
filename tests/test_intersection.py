"""Regression tests for ``ordito.intersection`` against Trimesh and potpourri3d."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, cast

import igl
import manifold3d as m3
import numpy as np
import numpy.typing as npt
import potpourri3d as pp3d
import pytest
import pyvista as pv
import trimesh as tm
import trimesh.intersections as tm_intersections
import warp as wp
from meshlib import mrmeshpy as mm
from scipy.spatial import KDTree, cKDTree
from vtkmodules.vtkCommonDataModel import vtkPlane, vtkPlaneCollection
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersGeneral import vtkClipClosedSurface
from vtkmodules.vtkFiltersModeling import vtkCollisionDetectionFilter

import ordito as od
from ordito import _common
from ordito.constants import TOLERANCE_MERGE
from ordito.kernels import graph as kernel_graph
from tests.comparisons import (
    assert_nearest_bijection,
    assert_provenance_describes,
    assert_unordered_rows_equal,
    hausdorff_two_sided,
    lexsort_rows,
    same_point_loops,
    without_repeated_points,
)
from tests.conftest import CLOSED_MESHES, MESHES, OPEN_MESHES
from tests.conversions import (
    meshlib_bitset_to_numpy,
    meshlib_to_trimesh,
    numpy_to_pymeshfix,
    numpy_to_warp,
    points_to_warp,
    pymeshfix_face_remap,
    pymeshfix_intersecting_faces,
    trimesh_to_meshlib,
    trimesh_to_pymeshlab,
    trimesh_to_pyvista,
    trimesh_to_warp,
    warp_empty,
    warp_to_trimesh,
)

_SPLIT_MESHES = ["sphere_irregular", "unit_box", "torus_irregular"]


def _plane_wp(normal_np: np.ndarray, origin_np: np.ndarray) -> tuple[wp.vec3, wp.vec3]:
    """Return ``(normal, origin)`` as the two ``wp.vec3`` arguments a plane entry point takes."""
    return wp.vec3(*normal_np.tolist()), wp.vec3(*origin_np.tolist())


def _plane_ml(normal_np: np.ndarray, origin_np: np.ndarray) -> mm.Plane3f:
    """
    Build a ``Plane3f`` from ordito's ``(normal, point)`` pair.

    MeshLib's plane is the ``n . x == d`` form, so the named transform on every plane pairing in
    this file is ``d = normal . origin``. Passing the origin itself would place the plane through
    the coordinate origin instead, which on a centred mesh is a plausible-looking wrong answer.
    """
    return mm.Plane3f(
        mm.Vector3f(*np.asarray(normal_np, dtype=float).tolist()),
        float(np.dot(normal_np, origin_np)),
    )


def _section_points_ml(mesh_ml: mm.Mesh, section_ml: Iterable[mm.EdgePoint]) -> np.ndarray:
    """
    Decode one ``EdgePoint`` section into ``(n, 3)`` positions.

    ``extractPlaneSections`` and ``extractIsolines`` both return *barycentric* points on edges
    rather than coordinates, so each has to go through ``Mesh.edgePoint``; reading their fields
    directly gives an edge id and a parameter, not a position.
    """
    return np.array(
        [
            [
                mesh_ml.edgePoint(point_ml).x,
                mesh_ml.edgePoint(point_ml).y,
                mesh_ml.edgePoint(point_ml).z,
            ]
            for point_ml in section_ml
        ]
    )


def _canonical_segments(lines_np: np.ndarray) -> np.ndarray:
    """Sort segments for order-independent comparison. ``lines_np`` shape ``(m, 2, 3)``."""
    if lines_np.shape[0] == 0:
        return lines_np.reshape(0, 2, 3)
    pairs = []
    for seg in lines_np:
        a, b = np.sort(seg, axis=0)
        pairs.append(np.concatenate([a, b]))
    ordered = np.array(pairs)
    return ordered[
        np.lexsort(
            (
                ordered[:, 3],
                ordered[:, 4],
                ordered[:, 5],
                ordered[:, 0],
                ordered[:, 1],
                ordered[:, 2],
            )
        )
    ].reshape(-1, 2, 3)


def _segments_equal(
    got_np: np.ndarray, exp_np: np.ndarray, *, rtol: float = 1e-5, atol: float = 1e-5
) -> bool:
    # Matched by nearest neighbour in the 6-D canonical form, not by a sort: float rows with ties
    # (a plane through a row of vertices) lexsort differently on the two sides.
    got_segments = _canonical_segments(got_np.reshape(-1, 2, 3)).reshape(-1, 6)
    expected_segments = _canonical_segments(exp_np.reshape(-1, 2, 3)).reshape(-1, 6)
    if got_segments.shape != expected_segments.shape:
        return False
    if got_segments.shape[0] == 0:
        return True
    _distance, match_np = cKDTree(expected_segments).query(got_segments)
    match_np = np.asarray(match_np)
    if np.unique(match_np).size != match_np.size:
        return False
    return bool(np.allclose(got_segments, expected_segments[match_np], rtol=rtol, atol=atol))


@pytest.mark.parity("segments_with_plane", "trimesh")
def test_segments_with_plane_axis_aligned(device: str) -> None:
    """
    Class A: crossing points and the validity mask against ``trimesh.intersections.plane_lines``.

    Four hand-built segments cover the cases the mask distinguishes: one crossing, one entirely
    on the far side, one lying in the plane and one parallel to it off the plane. Comparing the
    mask as well as the points is what makes the last three testable at all, since they produce
    no point -- only their ``False`` is a claim, and the points are compared where the mask is
    ``True`` alone, so an undefined point cannot hide a wrong one.
    """
    plane_origin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    plane_normal = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    endpoints_np = np.array(
        [
            [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.0, 1.0], [1.0, 0.0, 2.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
        ],
        dtype=np.float32,
    )
    endpoints_np = np.transpose(endpoints_np, (1, 0, 2))
    intersections_tm, valid_tm = tm_intersections.plane_lines(
        plane_origin, plane_normal, endpoints_np, line_segments=True
    )

    start_points_wp = points_to_warp(endpoints_np[0], device)
    end_points_wp = points_to_warp(endpoints_np[1], device)
    intersections_wp, valid_wp = od.intersection.segments_with_plane(
        start_points_wp, end_points_wp, *_plane_wp(plane_normal, plane_origin), line_segments=True
    )

    assert valid_tm.tolist() == [True, False, False, False]  # non-vacuity: one of each case
    assert np.array_equal(valid_wp.numpy(), valid_tm)
    assert np.allclose(
        intersections_wp.numpy()[valid_wp.numpy()], intersections_tm, rtol=1e-5, atol=1e-5
    )


def test_segments_with_plane_guards_and_empty(device: str) -> None:
    """
    Not a library comparison: mismatched endpoint arrays raise, and no segment gives no answer.

    The shape guard stops a read past the shorter array; an empty batch returns empty points and
    an empty mask rather than launching.
    """
    normal, origin = wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0)
    two_wp = points_to_warp(np.zeros((2, 3), dtype=np.float32), device)
    three_wp = points_to_warp(np.zeros((3, 3), dtype=np.float32), device)
    with pytest.raises(ValueError, match="same shape"):
        od.intersection.segments_with_plane(two_wp, three_wp, normal, origin)
    empty_wp = warp_empty(0, wp.vec3, device)
    points_wp, valid_wp = od.intersection.segments_with_plane(empty_wp, empty_wp, normal, origin)
    assert (points_wp.size, valid_wp.size) == (0, 0)


def _axis_planes(mesh_tm: tm.Trimesh) -> list[tuple[np.ndarray, np.ndarray]]:
    """Three axis-aligned planes through the centroid; none can miss the mesh."""
    mid_np = 0.5 * (mesh_tm.bounds[0] + mesh_tm.bounds[1])
    return [
        (np.array([0.0, 0.0, 1.0]), mid_np),
        (np.array([1.0, 0.0, 0.0]), mid_np),
        (np.array([0.0, 1.0, 0.0]), mid_np),
    ]


def _tilted_plane(mesh_tm: tm.Trimesh) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Build a plane aligned with no axis and no face.

    An axis-aligned plane can pass through vertices and edges of a symmetric fixture, which
    exercises the degenerate branches rather than the general one; an 11-degree tilt makes
    every crossing a clean edge interior.
    """
    axis_np = tm.unitize(np.array([1.0, 2.0, 0.3], dtype=np.float32))
    angle = np.radians(11)
    base = tm.transformations.rotation_matrix(angle=angle, direction=axis_np)
    plane_normal_np = tm.transform_points([[0.0, 0.0, 1.0]], base, translate=False)[0]
    plane_origin_np = tm.transform_points([mesh_tm.centroid], base)[0]
    return [(plane_normal_np, plane_origin_np)]


def _miss_plane(mesh_tm: tm.Trimesh) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build a plane translated well past the mesh's bounds, so it misses the mesh entirely."""
    return [(np.array([0.0, 0.0, 1.0]), mesh_tm.bounds[1] + np.array([0.0, 0.0, 10.0]))]


_MESH_WITH_PLANE_CASES = [
    *[
        pytest.param(mesh_name, _axis_planes, id=f"axis_planes-{mesh_name}")
        for mesh_name in ("sphere_irregular", "saddle_graded")
    ],
    pytest.param("saddle_graded", _tilted_plane, id="tilted_plane-saddle_graded"),
    pytest.param("sphere_irregular", _miss_plane, id="miss_plane"),
]


@pytest.mark.parametrize(("mesh_name", "plane_scenario"), _MESH_WITH_PLANE_CASES)
@pytest.mark.parity("mesh_with_plane", "trimesh")
def test_mesh_with_plane_matches_trimesh(
    request: pytest.FixtureRequest,
    mesh_name: str,
    plane_scenario: Callable[[tm.Trimesh], list[tuple[np.ndarray, np.ndarray]]],
) -> None:
    """
    Class B (segment canonicalization): the cross-section as an unordered set of segments.

    Neither library defines the segment order or which end of a segment comes first, so both
    sides go through ``_segments_equal``, which sorts endpoints within a segment and then
    segments within the set. ``miss_plane``'s expected answer is the empty set on both sides --
    ``_segments_equal`` already handles that, and this is verified directly against trimesh
    rather than only checking ordito's own output shape.

    Every plane is also cut with ``return_faces=True``, where the face index must stay paired with
    its segment: the segments are compared as the same canonicalized set, and the face indices as a
    sorted multiset -- pairing them elementwise is not possible once the segment order is
    canonicalized, which is the honest limit of this comparison.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    for plane_normal, plane_origin in plane_scenario(mesh_tm):
        lines_tm = tm_intersections.mesh_plane(
            mesh=mesh_tm, plane_normal=plane_normal, plane_origin=plane_origin
        )
        lines_wp = od.intersection.mesh_with_plane(
            mesh_wp.points, mesh_wp.indices, *_plane_wp(plane_normal, plane_origin)
        )
        assert _segments_equal(lines_wp.numpy(), cast("np.ndarray", lines_tm))

        lines_faces_tm, faces_tm = tm_intersections.mesh_plane(
            mesh=mesh_tm, plane_normal=plane_normal, plane_origin=plane_origin, return_faces=True
        )
        lines_faces_wp, faces_wp = od.intersection.mesh_with_plane(
            mesh_wp.points,
            mesh_wp.indices,
            *_plane_wp(plane_normal, plane_origin),
            return_faces=True,
        )
        assert _segments_equal(lines_faces_wp.numpy(), lines_faces_tm)
        assert np.array_equal(np.sort(faces_wp.numpy()), np.sort(faces_tm))


@pytest.mark.parity("mesh_with_plane", "meshlib")
@pytest.mark.parity("mesh_with_mesh", "meshlib")
def test_plane_and_mesh_sections_match_meshlib(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class B on the *curve*: both references order the contour where ordito returns segments.

    Neither pairing can be compared element-wise, and for the same reason in both directions:
    ``extractPlaneSections`` and ``findIntersectionContours`` walk the intersection into an ordered
    polyline, while ``mesh_with_plane`` and ``mesh_with_mesh`` emit an unordered ``(m, 2, 3)``
    segment soup. So the comparable quantities are the curve's **total length** and the point set it
    passes through, which is what a caller of either actually consumes.

    Measured on ``sphere_irregular`` cut 0.13 above its vertex mean: MeshLib returns **one**
    closed section of 92 points against ordito's 91 segments -- the same 91, with the first point
    repeated to close -- and the perimeters are **12.133768 against 12.133770**. Every decoded
    point sits at exactly the plane's ``z``, which is the assert that catches a plane built from the
    wrong ``d``.

    For the mesh-mesh half, the fixture against a copy shifted by 1.2 meets in **four** closed
    contours (169, 12, 5 and 7 points) of total length **15.580139**, which is also what a
    ``float64`` brute force over every box-overlapping face pair gives (189 segments). ordito
    returned 141 segments and 12.874939 before its broad phase stopped dropping candidates past
    ``max_triangle_collisions`` (a needle's box overlaps up to 81 faces of the other shell); this
    half is what found it.
    """
    mesh_tm, mesh_wp = sphere_irregular
    normal_np = np.array([0.0, 0.0, 1.0])
    origin_np = mesh_tm.vertices.mean(axis=0) + np.array([0.0, 0.0, 0.13])
    mesh_ml = trimesh_to_meshlib(mesh_tm)

    segments_wp = od.intersection.mesh_with_plane(
        mesh_wp.points, mesh_wp.indices, wp.vec3(*normal_np.tolist()), wp.vec3(*origin_np.tolist())
    ).numpy()
    sections_ml = mm.extractPlaneSections(mm.MeshPart(mesh_ml), _plane_ml(normal_np, origin_np))

    assert len(sections_ml) == 1  # one closed rim, so the length comparison is not over fragments
    points_ml = _section_points_ml(mesh_ml, sections_ml[0])
    assert np.allclose(points_ml[:, 2], origin_np[2], atol=1e-5)  # the plane really is where it is
    assert points_ml.shape[0] == len(segments_wp) + 1  # closed: the first point repeats

    length_wp = float(np.linalg.norm(segments_wp[:, 1] - segments_wp[:, 0], axis=1).sum())
    length_ml = float(np.linalg.norm(np.diff(points_ml, axis=0), axis=1).sum())
    assert np.isclose(length_wp, length_ml, rtol=1e-5)

    # Mesh against mesh, on two overlapping spheres.
    other_tm = mesh_tm.copy()
    other_tm.apply_translation([1.2, 0.0, 0.0])
    other_wp = trimesh_to_warp(other_tm, str(mesh_wp.points.device))
    crossing_wp = od.intersection.mesh_with_mesh(
        mesh_wp.points, mesh_wp.indices, other_wp.points, other_wp.indices
    ).numpy()
    contours_ml = mm.findIntersectionContours(mesh_ml, trimesh_to_meshlib(other_tm))

    # Several closed contours (each repeats its first point): bumpy shells meet in more than one
    # loop, so the comparison is over their total length.
    contours_np = [np.array([[point.x, point.y, point.z] for point in c]) for c in contours_ml]
    assert sum(c.shape[0] for c in contours_np) > 10  # non-vacuity: the shells really intersect
    assert np.isclose(
        float(np.linalg.norm(crossing_wp[:, 1] - crossing_wp[:, 0], axis=1).sum()),
        sum(float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum()) for c in contours_np),
        rtol=1e-5,
    )


def _lines_pv(lines_pv: object) -> np.ndarray:
    """Return VTK line output as ``(m, 2, 3)`` segments, asserting every cell is a 2-point line."""
    assert isinstance(lines_pv, pv.PolyData)
    cells_np = np.asarray(lines_pv.lines).reshape(-1, 3)
    assert np.all(cells_np[:, 0] == 2)  # a segment soup, not polylines
    return np.asarray(lines_pv.points)[cells_np[:, 1:]]


def _two_planes(mesh_tm: tm.Trimesh) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return a horizontal plane through the box centre and the tilted plane, normals unit."""
    return [
        (normal_np / np.linalg.norm(normal_np), origin_np)
        for normal_np, origin_np in [*_axis_planes(mesh_tm)[:1], *_tilted_plane(mesh_tm)]
    ]


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("mesh_with_plane", "pyvista")
def test_mesh_with_plane_matches_pyvista(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class B (segment canonicalization): ``PolyData.slice`` is the same segment soup.

    VTK's cutter returns one two-point line cell per cut face over a merged point set, the soup
    ordito returns, so both go through ``_segments_equal``.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mesh_pv = trimesh_to_pyvista(mesh_tm)
    for normal_np, origin_np in _two_planes(mesh_tm):
        lines_wp = od.intersection.mesh_with_plane(
            mesh_wp.points, mesh_wp.indices, *_plane_wp(normal_np, origin_np)
        ).numpy()
        assert len(lines_wp) > 10  # non-vacuity: a real section
        lines_pv = _lines_pv(mesh_pv.slice(normal=normal_np, origin=origin_np))
        assert _segments_equal(lines_wp, lines_pv)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity(
    "mesh_with_plane",
    "pymeshlab",
    benchmarked=False,
    reason="Tested but not timed: generate_polyline_from_planar_section raises Failed to "
    "apply filter on every scan mesh this group sweeps, at any axis, offset or reference.",
)
def test_mesh_with_plane_matches_pymeshlab(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class B (segment canonicalization): MeshLab's planar section has the same segments.

    ``generate_polyline_from_planar_section`` adds a layer whose edges are the section's segments,
    read off ``vertex_matrix()[edge_matrix()]``. Its plane is ``n . x == offset`` along a
    ``Custom Axis`` relative to the origin, so the named transform is ``offset = n . origin``.
    It raises on the non-manifold scan meshes, not on these fixtures.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    for normal_np, origin_np in _two_planes(mesh_tm):
        lines_wp = od.intersection.mesh_with_plane(
            mesh_wp.points, mesh_wp.indices, *_plane_wp(normal_np, origin_np)
        ).numpy()
        assert len(lines_wp) > 10  # non-vacuity: a real section
        meshset_pml = trimesh_to_pymeshlab(mesh_tm)
        meshset_pml.generate_polyline_from_planar_section(
            planeaxis="Custom Axis",
            customaxis=normal_np,
            planeoffset=float(normal_np @ origin_np),
            relativeto="Origin",
        )
        section_pml = meshset_pml.current_mesh()
        lines_pml = section_pml.vertex_matrix()[section_pml.edge_matrix()]
        assert _segments_equal(lines_wp, lines_pml)


def _curves_pp(
    vertices_np: np.ndarray, faces_np: np.ndarray, values_np: np.ndarray, isovalue: float
) -> tuple[list[np.ndarray], list[bool]]:
    """Decode potpourri3d's barycentric contour output into point arrays and closed flags."""
    edges_pp = np.asarray(pp3d.edges(vertices_np, faces_np))
    curves: list[np.ndarray] = []
    closed: list[bool] = []
    for curve in pp3d.marching_triangles(vertices_np, faces_np, values_np, isovalue):
        points = []
        for element, barycentric in curve:
            if len(barycentric) == 0:  # a vertex
                points.append(vertices_np[element])
            elif len(barycentric) == 1:  # a point along an edge
                start, end = edges_pp[element]
                points.append(
                    (1.0 - barycentric[0]) * vertices_np[start] + barycentric[0] * vertices_np[end]
                )
            else:  # a point inside a face
                weights = np.array(
                    [barycentric[0], barycentric[1], 1.0 - barycentric[0] - barycentric[1]]
                )
                points.append(weights @ vertices_np[faces_np[element]])
        is_closed = len(points) > 2 and np.allclose(points[0], points[-1])
        curves.append(np.array(points[:-1] if is_closed else points))
        closed.append(is_closed)
    return curves, closed


def _total_length(curves: list[np.ndarray], closed: list[bool]) -> float:
    """Sum the curve lengths, counting the closing chord of every closed curve."""
    total = 0.0
    for points, is_closed in zip(curves, closed, strict=True):
        total += float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if is_closed:
            total += float(np.linalg.norm(points[0] - points[-1]))
    return total


# ---------------------------------------------------------------------------
# marching_triangles
# ---------------------------------------------------------------------------


@pytest.mark.parity("marching_triangles", "meshlib")
@pytest.mark.parity("marching_triangles_curves", "meshlib")
def test_marching_triangles_matches_meshlib(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class B: ``extractIsolines`` returns the same level set, closed by a repeated point.

    Two transforms, both named. Its ``vertValues`` is a ``VertScalars`` filled per vertex -- there
    is no array constructor, so the fill is a Python loop over ``VertId`` keys -- and its output is
    a list of ``EdgePoint`` contours that must go through ``Mesh.edgePoint`` to become positions.
    Its closed contours repeat their first point where ordito returns the cycle once and flags it
    ``closed``, which is the same convention potpourri3d's ``marching_triangles`` uses.

    Measured on the ``z`` field of ``sphere_irregular`` 0.13 above its mean: one closed curve, 91
    points against 92, lengths **12.133768 against 12.133770**. That is the same curve
    [`test_plane_and_mesh_sections_match_meshlib`] gets from the plane section, which is the
    consistency worth having -- the level set of a coordinate *is* a plane section, and the two
    entry points reach it by different code.

    The second half covers the ``marching_triangles_curves`` group, whose question is the opposite
    one: a sinusoidal field whose level set is **many** short loops rather than one long one, where
    the linking is the work. Both libraries return **18** closed curves totalling 52.3072 against
    52.3072 -- agreeing to **1.0e-08** -- so the curve *count* is asserted as well as the length,
    which is what would break if either side split or merged a loop.
    """
    mesh_tm, mesh_wp = sphere_irregular
    isovalue = float(mesh_tm.vertices[:, 2].mean() + 0.13)
    field_np = np.ascontiguousarray(mesh_tm.vertices[:, 2], dtype=np.float32)
    field_wp = wp.array(field_np, dtype=wp.float32, device=mesh_wp.points.device)

    curves_wp, closed_wp = od.intersection.marching_triangles(
        mesh_wp.points, mesh_wp.indices, field_wp, isovalue
    )

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    values_ml = mm.VertScalars()
    values_ml.resize(mesh_ml.points.size(), 0.0)
    for index, value in enumerate(field_np):
        values_ml[mm.VertId(index)] = float(value)
    isolines_ml = mm.extractIsolines(mesh_ml.topology, values_ml, isovalue)

    assert len(isolines_ml) == len(curves_wp) == 1
    assert closed_wp == [True]
    points_ml = _section_points_ml(mesh_ml, isolines_ml[0])
    curve_np = curves_wp[0].numpy()

    assert points_ml.shape[0] == len(curve_np) + 1  # its closed contour repeats the first point
    assert np.allclose(points_ml[0], points_ml[-1], atol=1e-6)
    length_wp = float(
        np.linalg.norm(np.diff(np.vstack([curve_np, curve_np[:1]]), axis=0), axis=1).sum()
    )
    assert np.isclose(
        length_wp, float(np.linalg.norm(np.diff(points_ml, axis=0), axis=1).sum()), rtol=1e-5
    )

    # The many-curve field: same count, same total length, and the linking is what could differ.
    wave_np = np.ascontiguousarray(
        np.sin(6.0 * mesh_tm.vertices[:, 0])
        * np.cos(6.0 * mesh_tm.vertices[:, 1])
        * np.sin(6.0 * mesh_tm.vertices[:, 2]),
        dtype=np.float32,
    )
    wave_curves_wp, wave_closed_wp = od.intersection.marching_triangles(
        mesh_wp.points,
        mesh_wp.indices,
        wp.array(wave_np, dtype=wp.float32, device=mesh_wp.points.device),
        0.0,
    )
    wave_values_ml = mm.VertScalars()
    wave_values_ml.resize(mesh_ml.points.size(), 0.0)
    for index, value in enumerate(wave_np):
        wave_values_ml[mm.VertId(index)] = float(value)
    wave_lines_ml = mm.extractIsolines(mesh_ml.topology, wave_values_ml, 0.0)

    assert len(wave_curves_wp) > 5  # non-vacuity: this field really is multi-curve
    assert len(wave_lines_ml) == len(wave_curves_wp)
    total_wp = sum(
        float(
            np.linalg.norm(
                np.diff(
                    np.vstack([curve.numpy(), curve.numpy()[:1]]) if is_closed else curve.numpy(),
                    axis=0,
                ),
                axis=1,
            ).sum()
        )
        for curve, is_closed in zip(wave_curves_wp, wave_closed_wp, strict=True)
    )
    total_ml = sum(
        float(np.linalg.norm(np.diff(_section_points_ml(mesh_ml, line_ml), axis=0), axis=1).sum())
        for line_ml in wave_lines_ml
    )
    assert np.isclose(total_wp, total_ml, rtol=1e-5)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parametrize("field", ["height", "wave"])
@pytest.mark.parity("marching_triangles", "pyvista")
def test_marching_triangles_matches_pyvista(
    request: pytest.FixtureRequest, mesh_name: str, field: str
) -> None:
    """
    Class B: ``PolyData.contour`` on a triangle mesh is the same level set, as a segment soup.

    VTK's contour filter cuts each crossed triangle into one two-point line cell; ordito links the
    same segments into curves. The transform splits ordito's curves back into consecutive point
    pairs (a closed curve's last point joins its first) and compares the two soups through
    ``_segments_equal``. ``wave`` is the many-curve field of
    ``test_marching_triangles_matches_meshlib``, ``height`` one long curve (two arcs on the open
    fixture, which end on the rim).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = np.asarray(mesh_tm.vertices)
    if field == "height":
        field_np = np.ascontiguousarray(vertices_np[:, 2], dtype=np.float32)
        isovalue = float(vertices_np[:, 2].mean() + 0.013 * np.ptp(vertices_np[:, 2]))
    else:
        field_np = np.ascontiguousarray(
            np.sin(6.0 * vertices_np[:, 0])
            * np.cos(6.0 * vertices_np[:, 1])
            * np.sin(6.0 * vertices_np[:, 2]),
            dtype=np.float32,
        )
        isovalue = 0.0
    curves_wp, closed_wp = od.intersection.marching_triangles(
        mesh_wp.points,
        mesh_wp.indices,
        wp.array(field_np, dtype=wp.float32, device=mesh_wp.points.device),
        isovalue,
    )
    segments = []
    for curve_wp, is_closed in zip(curves_wp, closed_wp, strict=True):
        points_np = curve_wp.numpy()
        if is_closed:
            points_np = np.vstack([points_np, points_np[:1]])
        segments.append(np.stack([points_np[:-1], points_np[1:]], axis=1))
    segments_wp = np.concatenate(segments)
    assert segments_wp.shape[0] > 10  # non-vacuity: a real level set

    mesh_pv = trimesh_to_pyvista(mesh_tm)
    mesh_pv.point_data["field"] = field_np
    lines_pv = _lines_pv(mesh_pv.contour([isovalue], scalars="field"))
    assert _segments_equal(segments_wp, lines_pv)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parametrize("axis", [0, 2])
@pytest.mark.parity("marching_triangles", "potpourri3d", "igl")
@pytest.mark.parity("marching_triangles_curves", "igl")
def test_marching_triangles_matches_potpourri3d_and_igl(
    request: pytest.FixtureRequest, mesh_name: str, axis: int
) -> None:
    """
    Class B against both references, each through its own named transform.

    **potpourri3d** reports hits in its own element numbering. The decode is
    ``(element_index, coords)`` pairs dispatched on ``len(coords)`` through ``pp3d.edges``, and its
    closed curves repeat their first point where ordito's do not. Both transforms are on the
    reference side; curve count, closed flags, total length and the point sets are then compared
    directly.

    **igl.isolines** returns a segment **soup**, so the linking must be undone first: it gives
    ``(points, segments, segment_values)`` with no curve structure at all -- every crossing is an
    independent 2-point segment -- where ``marching_triangles`` returns polylines. The named
    transform is therefore to reduce ordito's curves to the same soup: each consecutive pair of a
    curve is a segment, plus the closing pair for a closed curve. Two quantities are then directly
    comparable and both are asserted: the total segment length, and the point sets through a
    two-sided Hausdorff distance. Segment *count* is not compared, and that is deliberate: a
    polyline of ``n`` points contributes ``n - 1`` segments (``n`` closed), so ordito's count is
    derived from its linking while igl's is the raw crossing count -- they agree here but the
    equality is a property of this input rather than of the two algorithms. Both this group and
    ``marching_triangles_curves`` are covered by the igl comparison because the transform is the
    same for one long contour and for a thousand short ones; the linking count is what differs,
    and it is exactly what this comparison steps around.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.ascontiguousarray(mesh_tm.faces, dtype=np.int32)
    # A coordinate function, contoured a little off centre so the level set misses the vertices: an
    # exact vertex hit is a genuine convention difference (see the dedicated test below).
    values_np = np.ascontiguousarray(vertices_np[:, axis])
    isovalue = float(0.5137 * values_np.min() + 0.4863 * values_np.max())
    values_wp = wp.array(values_np, dtype=wp.float64, device=mesh_wp.device)

    curves_wp, closed_wp = od.intersection.marching_triangles(
        mesh_wp.points, mesh_wp.indices, values_wp, isovalue, n_vertices=len(vertices_np)
    )
    curves_pp, closed_pp = _curves_pp(vertices_np, faces_np, values_np, isovalue)

    assert len(curves_wp) == len(curves_pp)
    assert sorted(closed_wp) == sorted(closed_pp)
    assert np.isclose(
        _total_length([curve.numpy() for curve in curves_wp], closed_wp),
        _total_length(curves_pp, closed_pp),
        rtol=1e-5,
        atol=1e-5,
    )
    # The level sets must coincide as point sets, not merely in total length.
    bounding_diagonal = float(np.linalg.norm(vertices_np.max(axis=0) - vertices_np.min(axis=0)))
    points_wp = np.concatenate([curve.numpy() for curve in curves_wp])
    assert hausdorff_two_sided(points_wp, np.concatenate(curves_pp)) < 1e-6 * bounding_diagonal

    points_igl, segments_igl, _values_igl = igl.isolines(
        vertices_np, faces_np.astype(np.int64), values_np, np.array([isovalue])
    )
    points_igl, segments_igl = np.asarray(points_igl), np.asarray(segments_igl)
    assert segments_igl.shape[0] > 0
    length_igl = float(
        np.linalg.norm(
            points_igl[segments_igl[:, 0]] - points_igl[segments_igl[:, 1]], axis=1
        ).sum()
    )
    assert np.isclose(
        _total_length([curve.numpy() for curve in curves_wp], closed_wp),
        length_igl,
        rtol=1e-5,
        atol=1e-5,
    )
    assert hausdorff_two_sided(points_wp, points_igl) < 1e-5 * bounding_diagonal


@pytest.mark.parity("marching_triangles_curves", "potpourri3d")
def test_marching_triangles_many_components_matches_potpourri3d(device: str) -> None:
    """
    Class B, same decoding, on a field whose level set breaks into many small loops.

    The single-contour test above exercises the per-face crossing arithmetic; this exercises
    the segment *linking*, which is where a many-component field can drop or merge a loop while
    every individual crossing stays right.
    """
    # An oscillating field breaks the level set into many small loops, which is what exercises the
    # segment linking rather than the per-face crossing arithmetic.
    mesh_tm = od.creation.icosphere(subdivisions=3)
    vertices_np = np.ascontiguousarray(mesh_tm[0].numpy(), dtype=np.float64)
    faces_np = np.ascontiguousarray(mesh_tm[1].numpy().reshape(-1, 3), dtype=np.int32)
    values_np = np.ascontiguousarray(
        np.sin(8.0 * vertices_np[:, 0]) * np.cos(8.0 * vertices_np[:, 1])
    )
    isovalue = 0.1370

    vertices_wp = points_to_warp(vertices_np, device)
    faces_wp = wp.array(faces_np.reshape(-1), dtype=wp.int32, device=device)
    values_wp = wp.array(values_np, dtype=wp.float64, device=device)

    curves_wp, closed_wp = od.intersection.marching_triangles(
        vertices_wp, faces_wp, values_wp, isovalue, n_vertices=len(vertices_np)
    )
    curves_pp, closed_pp = _curves_pp(vertices_np, faces_np, values_np, isovalue)

    assert len(curves_wp) > 10
    assert len(curves_wp) == len(curves_pp)
    assert all(closed_wp)
    assert np.isclose(
        _total_length([curve.numpy() for curve in curves_wp], closed_wp),
        _total_length(curves_pp, closed_pp),
        rtol=1e-5,
        atol=1e-5,
    )


def test_marching_triangles_open_curve_ends_on_the_boundary(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    mesh_tm, mesh_wp = saddle_graded
    vertices_np = np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64)
    # The hemisphere's rim is a single loop, so a level set of x has to run into it.
    values_np = np.ascontiguousarray(vertices_np[:, 0])
    isovalue = float(values_np.mean())
    values_wp = wp.array(values_np, dtype=wp.float64, device=mesh_wp.device)

    curves_wp, closed_wp = od.intersection.marching_triangles(
        mesh_wp.points, mesh_wp.indices, values_wp, isovalue, n_vertices=len(vertices_np)
    )

    assert not all(closed_wp)
    boundary_vertices = mesh_wp.points.numpy()[
        od.boundary.boundary_vertex_indices(mesh_wp.points, mesh_wp.indices).numpy()
    ]
    for points, is_closed in zip([curve.numpy() for curve in curves_wp], closed_wp, strict=True):
        if is_closed:
            continue
        # Both ends of an open curve sit on a boundary edge, hence within one edge length of a
        # boundary vertex.
        edge_length = od.edges.mean_edge_length(mesh_wp.points, mesh_wp.indices)
        for end in (points[0], points[-1]):
            assert np.linalg.norm(boundary_vertices - end, axis=1).min() <= edge_length


def test_marching_triangles_exact_vertex_hit_is_reported_once(device: str) -> None:
    # Two triangles sharing edge (1, 2), with the field vanishing exactly at both shared vertices,
    # so the level set *is* that edge. Counting a value equal to the isovalue as positive leaves the
    # all-positive face with nothing to report and the mixed-sign face with one segment along the
    # shared edge: the curve appears exactly once rather than twice or not at all.
    vertices_wp = wp.array(
        np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        dtype=wp.vec3,
        device=device,
    )
    faces_wp = wp.array(np.array([0, 1, 2, 3, 2, 1], dtype=np.int32), dtype=wp.int32, device=device)
    values_wp = wp.array(np.array([-1.0, 0.0, 0.0, 1.0], dtype=np.float32), device=device)

    curves_wp, closed_wp = od.intersection.marching_triangles(
        vertices_wp, faces_wp, values_wp, 0.0, n_vertices=4
    )

    assert len(curves_wp) == 1
    assert closed_wp == [False]
    assert curves_wp[0].shape == (2,)
    # The two endpoints are the shared vertices themselves.
    assert np.allclose(
        np.sort(curves_wp[0].numpy(), axis=0),
        np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parity("marching_triangles_with_offsets", "manifold3d")
@pytest.mark.parametrize("shape", ["sphere", "torus"])
@pytest.mark.parametrize("height", [0.1234, -0.0567])
def test_marching_triangles_of_height_match_manifold3d_slice(
    device: str, shape: str, height: float
) -> None:
    """
    The level set of the height is Manifold's ``slice``: the same loops through the same points.

    Class B, after one named transform: each loop compared up to its starting point and
    direction (Manifold winds the section's outer loops counter-clockwise, ordito follows the
    faces), the height dropped, at ``1e-6``. The heights miss every vertex, where the two break
    ties differently; the torus has two loops.
    """
    mesh_tm = (
        tm.creation.icosphere(subdivisions=3)
        if shape == "sphere"
        else tm.creation.torus(1.0, 0.3, 24, 12)
    )
    vertices_np = np.array(mesh_tm.vertices, dtype=np.float32)
    mesh_m3 = m3.Manifold(
        m3.Mesh(vert_properties=vertices_np, tri_verts=np.array(mesh_tm.faces, dtype=np.uint32))
    )
    loops_m3 = [np.asarray(loop) for loop in mesh_m3.slice(height).to_polygons()]
    assert len(loops_m3) == (1 if shape == "sphere" else 2)
    vertices, faces = numpy_to_warp(vertices_np, mesh_tm.faces, device)
    values = wp.array(vertices_np[:, 2].astype(np.float64), dtype=wp.float64, device=device)
    points, offsets, closed = od.intersection.marching_triangles_with_offsets(
        vertices, faces, values, height
    )
    assert closed.numpy().all()
    points_np, offsets_np = points.numpy(), offsets.numpy()
    loops = [
        without_repeated_points(points_np[offsets_np[i] : offsets_np[i + 1], :2].astype(np.float64))
        for i in range(len(offsets_np) - 1)
    ]
    assert same_point_loops(loops, loops_m3, atol=1e-6, either_direction=True)


def test_marching_triangles_level_set_is_the_piecewise_linear_one(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    mesh_tm, mesh_wp = sphere_irregular
    vertices_np = np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.asarray(mesh_tm.faces)
    values_np = np.ascontiguousarray(vertices_np[:, 2])
    isovalue = 0.1234
    values_wp = wp.array(values_np, dtype=wp.float64, device=mesh_wp.device)

    curves_wp, _ = od.intersection.marching_triangles(
        mesh_wp.points, mesh_wp.indices, values_wp, isovalue, n_vertices=len(vertices_np)
    )

    # One segment per face whose vertex values straddle the isovalue, and every segment lands in a
    # curve: the total point count equals the cut-face count for an all-closed level set.
    positive = values_np[faces_np] >= isovalue
    cut_faces = int((~(positive.all(axis=1) | (~positive).all(axis=1))).sum())
    assert sum(curve.size for curve in curves_wp) == cut_faces


def test_marching_triangles_no_crossing(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """An isovalue above the field (or an empty mesh) is no curves: packed, ``[0]`` offsets."""
    mesh_tm, mesh_wp = sphere_irregular
    values_wp = wp.array(
        np.ascontiguousarray(np.asarray(mesh_tm.vertices)[:, 2]),
        dtype=wp.float64,
        device=mesh_wp.device,
    )
    assert od.intersection.marching_triangles(mesh_wp.points, mesh_wp.indices, values_wp, 1e6) == (
        [],
        [],
    )
    points_wp, offsets_wp, closed_wp = od.intersection.marching_triangles_with_offsets(
        mesh_wp.points, mesh_wp.indices, values_wp, 1e6
    )
    assert points_wp.size == 0
    assert closed_wp.size == 0
    assert offsets_wp.numpy().tolist() == [0]
    # An empty mesh is no curves too.
    device = mesh_wp.device
    assert od.intersection.marching_triangles(
        warp_empty(0, wp.vec3, device),
        warp_empty(0, wp.int32, device),
        warp_empty(0, wp.float32, device),
    ) == ([], [])


@pytest.mark.parametrize("field", ["plane", "wave"])
def test_marching_triangles_is_its_packed_form_split(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], field: str
) -> None:
    """
    Ordito against ordito: the list form is the packed form, curve by curve.

    ``marching_triangles`` carries the potpourri3d, igl and MeshLib comparisons above; this pins
    ``marching_triangles_with_offsets`` to it -- the same points in the same order, total-terminated
    offsets bounding each curve, and the same closed flags. ``wave`` gives many curves, ``plane``
    one.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    if field == "plane":
        values_np = vertices_np[:, 2]
    else:
        values_np = np.sin(9.0 * vertices_np[:, 0]) * np.cos(7.0 * vertices_np[:, 1])
    values_wp = wp.array(values_np, dtype=wp.float64, device=mesh_wp.device)

    curves_wp, closed_wp = od.intersection.marching_triangles(
        mesh_wp.points, mesh_wp.indices, values_wp, 0.05
    )
    points_wp, offsets_wp, closed_packed_wp = od.intersection.marching_triangles_with_offsets(
        mesh_wp.points, mesh_wp.indices, values_wp, 0.05
    )

    offsets_np = offsets_wp.numpy()
    assert len(curves_wp) == 1 if field == "plane" else len(curves_wp) > 10
    assert offsets_np.size == len(curves_wp) + 1
    assert offsets_np[0] == 0
    assert offsets_np[-1] == points_wp.size
    assert closed_packed_wp.numpy().tolist() == closed_wp
    for c, curve_wp in enumerate(curves_wp):
        assert np.array_equal(
            curve_wp.numpy(), points_wp.numpy()[offsets_np[c] : offsets_np[c + 1]]
        )


def _marching_triangles_both_links(
    monkeypatch: pytest.MonkeyPatch,
    vertices_wp: wp.array[wp.vec3],
    faces_wp: wp.array[wp.int32],
    values_wp: wp.array[wp.float32] | wp.array[wp.float64],
    isovalue: float,
) -> list[tuple[list[np.ndarray], list[bool]]]:
    """
    Run ``marching_triangles`` through the host link, then the device link twice.

    The device link reads its scanned weights back whole below ``_LINK_HEADS_ON_DEVICE_FROM``
    endpoints and finds its curves' heads on the device from it, which no fixture reaches: the
    gate is forced each way.
    """
    results = []
    for on_device, heads_from in ((False, 0), (True, 1 << 30), (True, 0)):
        monkeypatch.setattr(
            od.intersection, "_links_on_device", lambda device, n, on_device=on_device: on_device
        )
        monkeypatch.setattr(od.intersection, "_LINK_HEADS_ON_DEVICE_FROM", heads_from)
        curves_wp, closed_wp = od.intersection.marching_triangles(
            vertices_wp, faces_wp, values_wp, isovalue
        )
        results.append(([curve.numpy() for curve in curves_wp], closed_wp))
    return results


@pytest.mark.parametrize("hops", [2, 3, 16])
@pytest.mark.parametrize("field", ["random", "wave"])
@pytest.mark.parametrize("mesh_name", MESHES)
def test_marching_triangles_device_link_matches_host_link(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    mesh_name: str,
    field: str,
    hops: int,
) -> None:
    """
    Ordito against ordito: the device link returns the host link's curves exactly.

    The host link (``_link_segments``) carries the oracle, through the potpourri3d, igl and
    MeshLib comparisons above; this pins the device link to it -- the same curves in the same
    order, each from the same first point, with the same closed flags -- on both devices, with the
    gate forced each way. The open meshes put open contours in the set, which rank from their
    unique first segment rather than from their lowest one, and ``hops`` -- the widest jump
    ``graph.pointer_jump_schedule`` may take -- walks the pointer-jumping rounds through several
    round counts, 2 and 3 putting the curve lengths on both sides of many round boundaries.
    """
    monkeypatch.setattr(kernel_graph, "POINTER_JUMP_MAX_HOPS", hops)
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    rng = np.random.default_rng(23)
    if field == "random":
        values_np = rng.standard_normal(len(vertices_np))
    else:
        values_np = np.sin(9.0 * vertices_np[:, 0]) * np.cos(7.0 * vertices_np[:, 1])
    values_wp = wp.array(values_np, dtype=wp.float64, device=mesh_wp.device)

    (curves_host, closed_host), *device_links = _marching_triangles_both_links(
        monkeypatch, mesh_wp.points, mesh_wp.indices, values_wp, 0.1
    )

    assert len(curves_host) > 0
    if mesh_name in OPEN_MESHES:
        assert not all(closed_host)
    for curves_device, closed_device in device_links:
        assert closed_device == closed_host
        assert len(curves_device) == len(curves_host)
        for points_device, points_host in zip(curves_device, curves_host, strict=True):
            assert np.array_equal(points_device, points_host)


@pytest.mark.usefixtures("set_bit_launch")
@pytest.mark.parametrize("mesh_name", MESHES)
def test_cut_faces_as_counted_bits_match_flags(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, mesh_name: str
) -> None:
    """
    Ordito against ordito: the cut faces' counted bits give the flags' answer exactly.

    ``mesh_with_plane`` and ``marching_triangles`` flag their cut faces as a counted bit a face
    from ``_CUT_BITS_FROM_FACES`` faces on CUDA, which no fixture reaches: the gate is forced each
    way and the segments, their faces and the curves (through both links) must be equal bit for
    bit, under both shapes of the bits' compaction (``set_bit_launch``). The flags carry the
    trimesh, potpourri3d, igl and MeshLib comparisons above.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    if not mesh_wp.device.is_cuda:
        pytest.skip("the counted bits are a CUDA form")
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    center = vertices_np.mean(axis=0)
    values_wp = wp.array(
        np.sin(9.0 * vertices_np[:, 0]) * np.cos(7.0 * vertices_np[:, 1]),
        dtype=wp.float32,
        device=mesh_wp.device,
    )
    results = []
    for gate in (1 << 40, 0):
        monkeypatch.setattr(od.intersection, "_CUT_BITS_FROM_FACES", gate)
        lines_wp, faces_wp = od.intersection.mesh_with_plane(
            mesh_wp.points,
            mesh_wp.indices,
            wp.vec3(0.3, 0.5, 0.8),
            wp.vec3(*center.tolist()),
            return_faces=True,
        )
        links = _marching_triangles_both_links(
            monkeypatch, mesh_wp.points, mesh_wp.indices, values_wp, 0.1
        )
        results.append((lines_wp.numpy(), faces_wp.numpy(), links))

    (lines_np, faces_np, links_np), (lines_bits, faces_bits, links_bits) = results
    assert lines_np.shape[0] > 0
    assert len(links_np[0][0]) > 0
    assert np.array_equal(lines_bits, lines_np)
    assert np.array_equal(faces_bits, faces_np)
    for (curves_bits, closed_bits), (curves_flags, closed_flags) in zip(
        links_bits, links_np, strict=True
    ):
        assert closed_bits == closed_flags
        assert len(curves_bits) == len(curves_flags)
        for points_bits, points_flags in zip(curves_bits, curves_flags, strict=True):
            assert np.array_equal(points_bits, points_flags)


def test_marching_triangles_rejects_inconsistent_winding(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """
    Not a library comparison: a face wound against its neighbours makes both links raise.

    A reversed face on the contour starts its segment on the edge its neighbour's also starts on,
    which the host link reports as inconsistent winding; the device link hands such a level set
    to the host link rather than chaining it.
    """
    vertices_np, faces_np = (array.numpy() for array in od.creation.icosphere(subdivisions=2))
    faces_np = faces_np.reshape(-1, 3).copy()
    values_np = vertices_np[:, 2].astype(np.float64) - 0.1
    positive = values_np[faces_np] >= 0.0
    straddles = np.flatnonzero(positive.any(axis=1) & ~positive.all(axis=1))
    faces_np[straddles[0]] = faces_np[straddles[0], ::-1]
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.reshape(-1), device)
    values_wp = wp.array(values_np, dtype=wp.float64, device=device)

    for on_device, heads_from in ((False, 0), (True, 1 << 30), (True, 0)):
        monkeypatch.setattr(
            od.intersection, "_links_on_device", lambda device, n, on_device=on_device: on_device
        )
        monkeypatch.setattr(od.intersection, "_LINK_HEADS_ON_DEVICE_FROM", heads_from)
        with pytest.raises(ValueError, match="not consistently oriented"):
            od.intersection.marching_triangles(vertices_wp, faces_wp, values_wp, 0.0)


def _pyvista_intersection_segments(mesh1_pv: pv.PolyData, mesh2_pv: pv.PolyData) -> np.ndarray:
    intersection_pv = cast(
        pv.PolyData, mesh1_pv.intersection(mesh2_pv, split_first=False, split_second=False)[0]
    )
    if intersection_pv.n_cells == 0:
        return np.empty((0, 2, 3), dtype=np.float64)
    pairs_np = np.reshape(intersection_pv.lines, (-1, 3))[:, 1:]
    return intersection_pv.points[pairs_np]


def _segment_total_length(segments_np: np.ndarray) -> float:
    """Total length of a segment soup -- the one scalar an unordered curve comparison can share."""
    segments_np = segments_np.reshape(-1, 2, 3)
    return float(np.sum(np.linalg.norm(segments_np[:, 1] - segments_np[:, 0], axis=1)))


def _intersection_curves_match(
    got_segments_np: np.ndarray,
    ref_segments_np: np.ndarray,
    *,
    ref_atol: float = 1e-5,
    got_atol: float = 1e-5,
) -> bool:
    """Check both segment sets describe the same intersection curves."""
    got_segments_np = got_segments_np.reshape(-1, 2, 3)
    ref_segments_np = ref_segments_np.reshape(-1, 2, 3)
    if ref_segments_np.shape[0] == 0:
        return got_segments_np.shape[0] == 0
    if got_segments_np.shape[0] == 0:
        return False
    got_pts_np = got_segments_np.reshape(-1, 3)
    ref_pts_np = ref_segments_np.reshape(-1, 3)
    ref_distances_np = KDTree(got_pts_np).query(ref_pts_np, distance_upper_bound=ref_atol)[0]
    got_distances_np = KDTree(ref_pts_np).query(got_pts_np, distance_upper_bound=got_atol)[0]
    return bool(np.all(np.isfinite(ref_distances_np)) and np.all(np.isfinite(got_distances_np)))


@pytest.mark.parity("mesh_with_mesh", "pyvista")
def test_mesh_with_mesh_matches_pyvista_on_nested_shells(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
    sphere_irregular_hollow: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class B: the same crossing curve as ``vtkIntersectionPolyDataFilter``, as an unordered set.

    Both sides emit a segment soup over the same crossing, so the transform is only that neither
    ordering is meaningful -- matched by two-sided nearest-neighbour containment plus the two
    quantities an ordering cannot affect: the segment **count** and the **total curve length**.
    Measured on this pairing (``sphere_irregular`` against the hollow shell moved onto its
    centroid): 174 = 174 segments, a **bit-identical** length of 12.604246140 and a segment-midpoint
    Hausdorff of 4.85e-07 both ways.

    MeshLib's ``findIntersectionContours`` covers the same group and does strictly more (it links
    the crossing into ordered contours); VTK's filter returns the soup ordito returns, which is why
    this is Class B where that pairing is Class C.
    """
    ico_tm, ico_wp = sphere_irregular
    cave_tm, _ = sphere_irregular_hollow
    cave_at_ico_tm = cave_tm.copy()
    cave_at_ico_tm.apply_translation(ico_tm.centroid)
    cave_wp = trimesh_to_warp(cave_at_ico_tm, ico_wp.device)

    ref_segments_np = _pyvista_intersection_segments(
        trimesh_to_pyvista(ico_tm), trimesh_to_pyvista(cave_at_ico_tm)
    )
    lines_wp = od.intersection.mesh_with_mesh(
        ico_wp.points, ico_wp.indices, cave_wp.points, cave_wp.indices
    )
    segments_np = lines_wp.numpy().reshape(-1, 2, 3)

    assert ref_segments_np.shape[0] > 0  # non-vacuity: VTK found the crossing
    assert segments_np.shape[0] == ref_segments_np.shape[0]
    assert _intersection_curves_match(segments_np, ref_segments_np)
    assert np.isclose(_segment_total_length(segments_np), _segment_total_length(ref_segments_np))


def test_mesh_with_mesh_near_tangent_pair_is_not_dropped(device: str) -> None:
    """
    A pair crossing at a very small dihedral angle is not silently dropped by the narrow phase.

    ``triangle_intersection_segment`` computes ``line_direction = cross(normal, other_normal)`` in
    float32; for two triangles related by a tiny tilt about a *generic* (non-axis-aligned) axis,
    this cross product used to underflow to the exact zero vector via catastrophic cancellation --
    two float32 products agreeing to more digits than float32 carries -- even though the two
    triangles genuinely cross (confirmed independently by the float64 broad-phase test that admits
    the pair). The fix does the whole computation in float64, the same precedent
    ``predicates.triangles_intersect`` already sets one level up. This exact vertex pair was found
    by searching random rigid rotations for one that reproduces the failure; it is pinned here
    rather than re-searched.
    """
    a = np.array(
        [
            [-4.6970606, -2.4794655, -4.6679626],
            [2.8626564, -6.442955, 0.54178125],
            [0.917202, 4.4612103, 2.0630906],
        ],
        dtype=np.float32,
    )
    b = np.array(
        [
            [-4.69706, -2.4794652, -4.667963],
            [2.8626568, -6.442955, 0.5417808],
            [0.9172017, 4.4612103, 2.063091],
        ],
        dtype=np.float32,
    )
    verts_np = np.concatenate([a, b], axis=0)
    faces_a_np = np.array([0, 1, 2], dtype=np.int32)
    faces_b_np = np.array([3, 4, 5], dtype=np.int32)
    verts_wp = wp.array(verts_np, dtype=wp.vec3, device=device)
    faces_a_wp = wp.array(faces_a_np, dtype=wp.int32, device=device)
    faces_b_wp = wp.array(faces_b_np, dtype=wp.int32, device=device)

    crossing = od.intersection._colliding_face_pairs(  # pyright: ignore[reportPrivateUsage]
        verts_wp, faces_a_wp, verts_wp, faces_b_wp, 16, "probe"
    )
    assert crossing is not None, "the float64 broad phase must confirm this pair genuinely crosses"

    segments_wp = od.intersection.mesh_with_mesh(verts_wp, faces_a_wp, verts_wp, faces_b_wp)
    assert int(segments_wp.shape[0]) == 1
    p0, p1 = segments_wp.numpy()[0]
    assert np.linalg.norm(p1 - p0) > 1e-5, "the recovered segment must not itself be degenerate"


# --- marching_triangles: isocontours of a scalar field (potpourri3d reference) ---------

SphereAndBox = tuple[tm.Trimesh, wp.Mesh, tm.Trimesh, wp.Mesh]


@pytest.fixture
def sphere_and_box(sphere_irregular: tuple[tm.Trimesh, wp.Mesh], device: str) -> SphereAndBox:
    """
    Return ``sphere_irregular`` and a 0.5-wide box pushed into its side, ``(sphere, box)``.

    The box is centred on the sphere's ``+x`` extreme, level with its centroid. They collide on
    (44, 10) faces, with the box the side with fewer faces -- the one whose BVH the broad phase
    builds.
    """
    sphere_tm, sphere_wp = sphere_irregular
    box_tm = tm.creation.box(extents=[0.5, 0.5, 0.5])
    centre_np = sphere_tm.centroid.copy()
    centre_np[0] = sphere_tm.bounds[1, 0]
    box_tm.apply_translation(centre_np)
    return sphere_tm, sphere_wp, box_tm, trimesh_to_warp(box_tm, device)


@pytest.mark.parity("mesh_collision_pairs", "meshlib")
@pytest.mark.parity("collision_masks", "meshlib")
def test_mesh_collision_pairs_matches_meshlib(sphere_and_box: SphereAndBox) -> None:
    """
    Class A: the same colliding faces as ``findCollidingTriangleBitsets``, both masks.

    A sphere against a small box pushed into its side, which is also the configuration that
    exercises the **query/target swap**: the broad phase queries the larger mesh's faces against
    the smaller one's BVH, so the pair columns come out in face-count order and have to be put back
    into the caller's. Both argument orders are tested for that reason -- measured (44, 10) faces
    one way and (10, 44) the other, matching MeshLib element for element in both.

    A pair list is also checked against the masks it reduces to, since the two entry points share a
    helper and could disagree only by the reduction.
    """
    mesh_tm, sphere_wp, box_tm, box_wp = sphere_and_box
    colliding_ml = mm.findCollidingTriangleBitsets(
        mm.MeshPart(trimesh_to_meshlib(mesh_tm)), mm.MeshPart(trimesh_to_meshlib(box_tm))
    )
    sphere_ml = meshlib_bitset_to_numpy(colliding_ml[0], mesh_tm.faces.shape[0])
    box_ml = meshlib_bitset_to_numpy(colliding_ml[1], box_tm.faces.shape[0])
    assert int(sphere_ml.sum()) > 0  # non-vacuity: the reference found the collision

    sphere_mask_wp, box_mask_wp = od.intersection.collision_masks(
        sphere_wp.points, sphere_wp.indices, box_wp.points, box_wp.indices
    )
    assert np.array_equal(sphere_mask_wp.numpy(), sphere_ml)
    assert np.array_equal(box_mask_wp.numpy(), box_ml)

    # The reversed argument order, where the swap fires the other way.
    box_first_wp, sphere_second_wp = od.intersection.collision_masks(
        box_wp.points, box_wp.indices, sphere_wp.points, sphere_wp.indices
    )
    assert np.array_equal(box_first_wp.numpy(), box_ml)
    assert np.array_equal(sphere_second_wp.numpy(), sphere_ml)

    # The pairs reduce to those masks, and every index is in range for its own mesh.
    pairs_np = od.intersection.mesh_collision_pairs(
        sphere_wp.points, sphere_wp.indices, box_wp.points, box_wp.indices
    ).numpy()
    assert len(pairs_np) > 0
    assert pairs_np[:, 0].max() < mesh_tm.faces.shape[0]
    assert pairs_np[:, 1].max() < box_tm.faces.shape[0]
    assert set(pairs_np[:, 0].tolist()) == set(np.flatnonzero(sphere_ml).tolist())
    assert set(pairs_np[:, 1].tolist()) == set(np.flatnonzero(box_ml).tolist())


def _vtk_contact_pairs(mesh_a_tm: tm.Trimesh, mesh_b_tm: tm.Trimesh) -> np.ndarray:
    """Return the ``(n, 2)`` cell pairs ``vtkCollisionDetectionFilter`` reports, every contact."""
    collision_vtk = vtkCollisionDetectionFilter()
    collision_vtk.SetInputData(0, trimesh_to_pyvista(mesh_a_tm))
    collision_vtk.SetInputData(1, trimesh_to_pyvista(mesh_b_tm))
    collision_vtk.SetTransform(0, vtkTransform())
    collision_vtk.SetTransform(1, vtkTransform())
    collision_vtk.SetCollisionModeToAllContacts()
    collision_vtk.Update()
    n_contacts = collision_vtk.GetNumberOfContacts()
    cells = [collision_vtk.GetContactCells(side) for side in (0, 1)]
    return np.array(
        [[cells[0].GetValue(i), cells[1].GetValue(i)] for i in range(n_contacts)], dtype=np.int64
    ).reshape(-1, 2)


@pytest.mark.parity("mesh_collision_pairs", "pyvista")
@pytest.mark.parametrize("configuration", ["shifted_copy", "box"])
def test_mesh_collision_pairs_matches_pyvista(
    sphere_and_box: SphereAndBox, device: str, configuration: str
) -> None:
    """
    Class A in general position: VTK's contact pairs are the crossing pairs, pair for pair.

    ``vtkCollisionDetectionFilter`` (behind ``PolyData.collision``) runs a triangle-triangle test
    on the leaf pairs of two OBB trees and, in all-contacts mode, reports every pair that touches.
    Where no two triangles are coplanar that is the set of crossing pairs: ``sphere_irregular``
    against a turned and shifted copy of itself (the benchmark's input) and against a box pushed
    into its side agree as pair sets, and ``PolyData.collision``'s count and first-mesh cells are
    the same contacts. Coplanar triangles are where the two part: against an identical copy VTK
    reports every face touching its twin and more, where no two triangles cross, and ordito
    returns none -- asserted, so the convention is pinned from both sides.
    """
    sphere_tm, sphere_wp, box_tm, box_wp = sphere_and_box
    if configuration == "box":
        other_tm, other_wp = box_tm, box_wp
    else:
        other_tm = sphere_tm.copy()
        other_tm.apply_transform(tm.transformations.rotation_matrix(0.3, [1.0, 2.0, 3.0]))
        other_tm.apply_translation(0.3 * sphere_tm.extents)
        other_wp = trimesh_to_warp(other_tm, device)

    pairs_vtk = _vtk_contact_pairs(sphere_tm, other_tm)
    assert len(pairs_vtk) > 0  # non-vacuity: the reference found the collision
    pairs_wp = od.intersection.mesh_collision_pairs(
        sphere_wp.points, sphere_wp.indices, other_wp.points, other_wp.indices
    ).numpy()
    assert_unordered_rows_equal(pairs_wp.astype(np.int64), pairs_vtk)

    collided_pv, n_contacts_pv = trimesh_to_pyvista(sphere_tm).collision(
        trimesh_to_pyvista(other_tm), contact_mode=0
    )
    assert n_contacts_pv == len(pairs_wp)
    contact_cells_pv = np.asarray(collided_pv.field_data["ContactCells"])
    assert np.array_equal(np.sort(contact_cells_pv), np.sort(pairs_wp[:, 0]))

    # An identical copy: every triangle is coplanar with its twin, which VTK counts as contact.
    assert len(_vtk_contact_pairs(sphere_tm, sphere_tm)) >= len(sphere_tm.faces)
    assert (
        od.intersection.mesh_collision_pairs(
            sphere_wp.points, sphere_wp.indices, sphere_wp.points, sphere_wp.indices
        ).shape[0]
        == 0
    )


@pytest.mark.parametrize("box_first", [False, True], ids=["sphere_first", "box_first"])
def test_mesh_collision_pairs_prebuilt_mesh_matches(
    sphere_and_box: SphereAndBox, box_first: bool
) -> None:
    """
    Ordito against ordito: a prebuilt ``mesh_a`` / ``mesh_b`` gives the same answers as the arrays.

    The meshlib comparison above carries the oracle for the default path; this pins the prebuilt
    path to it, for the pairs, the masks and the crossing segments alike. The pairs and segments
    are compared up to their order: on CUDA the internal tree has a face a leaf, the prebuilt one
    Warp's default, so their walks list the rows differently. Both argument orders,
    because only the side with fewer faces (the box) supplies the BVH, so ``mesh_a`` is read in one
    order and ``mesh_b`` in the other. The prebuilt meshes come from
    [`ordito.Trimesh.warp_mesh`][ordito.mesh.Trimesh.warp_mesh], the documented source.
    """
    _sphere_tm, sphere_wp, _box_tm, box_wp = sphere_and_box
    first, second = (box_wp, sphere_wp) if box_first else (sphere_wp, box_wp)
    arrays = (first.points, first.indices, second.points, second.indices)
    mesh_a = od.Trimesh(first.points, first.indices).warp_mesh
    mesh_b = od.Trimesh(second.points, second.indices).warp_mesh

    default_np = od.intersection.mesh_collision_pairs(*arrays).numpy()
    assert len(default_np) > 0  # non-vacuity: the two meshes cross
    prebuilt_np = od.intersection.mesh_collision_pairs(
        *arrays, mesh_a=mesh_a, mesh_b=mesh_b
    ).numpy()
    assert_unordered_rows_equal(prebuilt_np, default_np)
    for default_wp, prebuilt_wp in zip(
        od.intersection.collision_masks(*arrays),
        od.intersection.collision_masks(*arrays, mesh_a=mesh_a, mesh_b=mesh_b),
        strict=True,
    ):
        assert np.array_equal(prebuilt_wp.numpy(), default_wp.numpy())
    # Bitwise-equal segments in another order: each segment's six coordinates sorted as a row.
    segments_prebuilt_np = od.intersection.mesh_with_mesh(
        *arrays, mesh_a=mesh_a, mesh_b=mesh_b
    ).numpy()
    segments_default_np = od.intersection.mesh_with_mesh(*arrays).numpy()
    assert len(segments_default_np) > 0
    assert np.array_equal(
        lexsort_rows(segments_prebuilt_np.reshape(-1, 6)),
        lexsort_rows(segments_default_np.reshape(-1, 6)),
    )


@pytest.mark.parametrize("margin", [0.0, 0.07])
@pytest.mark.parametrize("n_cells", [1 << 9, 1 << 17])
def test_crop_to_overlap_keeps_every_near_face(
    device: str, margin: float, n_cells: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: the crop is held against every pair of face boxes, by brute force.

    A face whose box comes within ``margin`` of a face box of the other mesh along each axis must be
    kept, on a coarse and on a fine lattice; a face the lattice drops lies apart from all of them.
    Fewer than the boxes alone keep, or the lattice did nothing.
    """
    first_tm = tm.creation.icosphere(subdivisions=3, radius=1.0)
    first_tm.apply_transform(tm.transformations.rotation_matrix(0.3, [1.0, 2.0, 3.0]))
    second_tm = first_tm.copy()
    second_tm.apply_translation([0.3, 0.2, -0.1])
    arrays = (
        *numpy_to_warp(first_tm.vertices, first_tm.faces, device),
        *numpy_to_warp(second_tm.vertices, second_tm.faces, device),
    )

    def kept() -> list[np.ndarray]:
        crop = _common.crop_to_overlap(*arrays, margin=margin, target_share=1.0)
        assert crop is not None
        n_faces = arrays[1].size // 3
        return [np.arange(n_faces) if index is None else index.numpy() for _faces, index in crop]

    monkeypatch.setattr(_common, "CROP_SHARE", 1.0)
    by_boxes = kept()
    monkeypatch.setattr(_common, "_OVERLAP_CELLS_FROM_FACES", 0)
    monkeypatch.setattr(_common, "_OVERLAP_CELLS_FROM_FACES_EACH", 0)
    monkeypatch.setattr(_common, "_OVERLAP_CELLS_MIN", 1)
    monkeypatch.setattr(_common, "_OVERLAP_CELLS", n_cells)
    by_cells = kept()

    corners = [
        arrays[2 * side].numpy()[arrays[2 * side + 1].numpy().reshape(-1, 3)] for side in range(2)
    ]
    (lower_a, lower_b), (upper_a, upper_b) = (
        [side.min(axis=1) for side in corners],
        [side.max(axis=1) for side in corners],
    )
    near = (lower_a[:, None] <= upper_b[None] + margin) & (
        lower_b[None] <= upper_a[:, None] + margin
    )
    pairs = near.all(axis=2)
    for side in range(2):
        needed = np.flatnonzero(pairs.any(axis=1 - side))
        assert needed.size > 0
        assert np.isin(needed, by_cells[side]).all()
        assert np.isin(by_cells[side], by_boxes[side]).all()
        assert by_cells[side].size < by_boxes[side].size


@pytest.mark.parametrize("lattice", [False, True], ids=["boxes", "lattice"])
@pytest.mark.parametrize("prebuilt", [False, True], ids=["arrays", "prebuilt"])
@pytest.mark.parametrize("configuration", ["shifted_copy", "box", "box_first"])
def test_mesh_collision_pairs_of_cropped_meshes_match(
    sphere_and_box: SphereAndBox,
    device: str,
    configuration: str,
    prebuilt: bool,
    lattice: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ordito against ordito: cropping two large meshes to their overlap leaves the answer alone.

    The library comparisons above run below the size at which the broad phase first drops the faces
    outside the overlap of the two meshes' boxes, so here that size is lowered to zero and the
    pairs, the masks and the segments are held against the uncropped ones, up to the rows' order.
    Each configuration drops faces of the query mesh, and of the other too unless its tree is
    handed in; the last assertion takes the meshes apart along an axis, where nothing is left.
    ``lattice`` lowers the gates of the lattice of covered cells too; the box's large triangles
    cover too many of them, so its configurations take the way back to the boxes.
    """
    if lattice:
        monkeypatch.setattr(_common, "_OVERLAP_CELLS_FROM_FACES", 0)
        monkeypatch.setattr(_common, "_OVERLAP_CELLS_FROM_FACES_EACH", 0)
    sphere_tm, sphere_wp, _box_tm, box_wp = sphere_and_box
    if configuration == "shifted_copy":
        other_tm = sphere_tm.copy()
        other_tm.apply_transform(tm.transformations.rotation_matrix(0.3, [1.0, 2.0, 3.0]))
        other_tm.apply_translation([0.6 * sphere_tm.extents[0], 0.0, 0.0])
        first, second = sphere_wp, trimesh_to_warp(other_tm, device)
    else:
        first, second = (box_wp, sphere_wp) if configuration == "box_first" else (sphere_wp, box_wp)
    arrays = (first.points, first.indices, second.points, second.indices)
    mesh_a, mesh_b = (first, second) if prebuilt else (None, None)

    def answers() -> list[np.ndarray]:
        pairs = od.intersection.mesh_collision_pairs(*arrays, mesh_a=mesh_a, mesh_b=mesh_b)
        masks = od.intersection.collision_masks(*arrays, mesh_a=mesh_a, mesh_b=mesh_b)
        segments = od.intersection.mesh_with_mesh(*arrays, mesh_a=mesh_a, mesh_b=mesh_b)
        rows = [lexsort_rows(pairs.numpy()), lexsort_rows(segments.numpy().reshape(-1, 6))]
        return [*rows, *(mask.numpy() for mask in masks)]

    whole = answers()
    assert len(whole[0]) > 0  # non-vacuity: the two meshes cross
    kept: list[tuple[int, int] | None] = []
    crop_to_overlap = _common.crop_to_overlap

    def recorded(*args: Any, **kwargs: Any) -> Any:
        crop = crop_to_overlap(*args, **kwargs)
        kept.append(None if crop is None else (crop[0][0].size // 3, crop[1][0].size // 3))
        return crop

    monkeypatch.setattr(od.intersection, "_CROP_FROM_FACES", 0)
    monkeypatch.setattr(od.intersection, "crop_to_overlap", recorded)
    for cropped_np, whole_np in zip(answers(), whole, strict=True):
        assert np.array_equal(cropped_np, whole_np)
    n_query = max(first.indices.size, second.indices.size) // 3
    assert len(kept) == 3
    assert all(sizes is not None and sizes[0] < n_query for sizes in kept)

    apart = wp.array(second.points.numpy() + 10.0 * sphere_tm.extents, dtype=wp.vec3, device=device)
    pairs = od.intersection.mesh_collision_pairs(first.points, first.indices, apart, second.indices)
    assert pairs.shape == (0, 2)
    assert kept[-1] is None


@pytest.mark.parity(
    "mesh_collision_pairs",
    "pymeshfix",
    benchmarked=False,
    reason="pymeshfix has no two-mesh collision entry point at all -- the answer comes from "
    "running its single-mesh select_intersecting_triangles over the concatenation, so a row "
    "would time the wrong operation on the wrong input shape, behind a load that is 49-50 % of "
    "the round. "
    "meshlib's findCollidingTriangleBitsets is the two-mesh call and carries the timed row.",
)
@pytest.mark.parametrize("kind", ["sphere_and_box", "two_spheres"])
def test_mesh_collision_pairs_matches_pymeshfix(device: str, kind: str) -> None:
    """
    Class B: the two masks, unioned into one face set over the concatenated buffer.

    pymeshfix answers a *self*-intersection question, so the transform is to concatenate the two
    meshes and offset the second mesh's face indices -- which is only equivalent because neither
    input self-intersects, asserted here by checking each mesh alone flags nothing. The second half
    of the transform is [`pymeshfix_face_remap`][tests.conversions.pymeshfix_face_remap]:
    ``load_array`` returns a *reordering* of the face buffer even when it repairs nothing, so a raw
    index comparison fails on a mesh whose counts match. Measured on the sphere pair, that failure
    looks like a real disagreement rather than a plumbing one -- 42 faces on each side both ways,
    with only **7 of 42** indices in common. Through the remap the sets are **equal**.

    Both fixtures agree exactly, on both devices: (26, 8) faces for the sphere against the box and
    (42, 42) for the two spheres, i.e. 34 and 84 faces of the concatenation.

    Worth knowing if this ever fails alone: pymeshfix counts a *touching* pair where ordito and
    MeshLib (at ``touchIsIntersection=False``) do not, so its answer is a superset in general and
    equal here only because both configurations interpenetrate cleanly. ``tests/test_repair.py``
    carries a measured case where the two conventions differ by 97 faces.
    """
    if kind == "sphere_and_box":
        first_tm = tm.creation.icosphere(subdivisions=3)
        second_tm = tm.creation.box(extents=[0.5, 0.5, 0.5])
        second_tm.apply_translation([0.9, 0.0, 0.0])
        n_expected = (26, 8)
    else:
        first_tm = tm.creation.icosphere(subdivisions=2)
        second_tm = tm.creation.icosphere(subdivisions=2)
        second_tm.apply_translation([0.7, 0.0, 0.0])
        n_expected = (42, 42)

    first_wp = trimesh_to_warp(first_tm, device)
    second_wp = trimesh_to_warp(second_tm, device)
    first_mask_np, second_mask_np = (
        mask_wp.numpy()
        for mask_wp in od.intersection.collision_masks(
            first_wp.points, first_wp.indices, second_wp.points, second_wp.indices
        )
    )
    assert (int(first_mask_np.sum()), int(second_mask_np.sum())) == n_expected

    # The transform is only valid because neither input crosses itself.
    for mesh_tm in (first_tm, second_tm):
        alone_pmf = numpy_to_pymeshfix(mesh_tm.vertices, mesh_tm.faces)
        assert pymeshfix_intersecting_faces(alone_pmf, tris_per_cell=50, justproper=False).size == 0

    n_first = first_tm.faces.shape[0]
    vertices_np = np.vstack([first_tm.vertices, second_tm.vertices])
    faces_np = np.vstack(
        [np.asarray(first_tm.faces), np.asarray(second_tm.faces) + first_tm.vertices.shape[0]]
    )
    tin_pmf = numpy_to_pymeshfix(vertices_np, faces_np)
    assert tin_pmf.n_faces == faces_np.shape[0]  # the remap below needs an untouched load
    faces_pmf = pymeshfix_face_remap(tin_pmf, faces_np)[
        pymeshfix_intersecting_faces(tin_pmf, tris_per_cell=50, justproper=False)
    ]

    expected = set(np.flatnonzero(first_mask_np).tolist()) | set(
        (np.flatnonzero(second_mask_np) + n_first).tolist()
    )
    assert set(faces_pmf.tolist()) == expected


def test_mesh_collision_pairs_beats_meshlib_on_axis_aligned_boxes(device: str) -> None:
    """
    Not a parity assert: the input class where the two disagree, arbitrated rather than tolerated.

    Two unit boxes offset by ``(0.5, 0.5, 0.5)`` interpenetrate at a corner, and every crossing
    there is between axis-aligned triangles whose edges are parallel -- the configuration a
    separating-axis narrow phase gets wrong and an interval test does not. An exact ``float64``
    Moller test over all 144 face pairs says **(6, 6)**; ordito reports (6, 6) and MeshLib says
    **(5, 4)**, missing one face on the first mesh and two on the second.

    So this is recorded as a place ordito is *more* accurate, which is worth pinning for two
    reasons: the equality above must not be generalized into "the two always agree", and a future
    change that made ordito match MeshLib here would be a regression rather than a fix.
    """
    first_tm = tm.creation.box()
    second_tm = tm.creation.box()
    second_tm.apply_translation([0.5, 0.5, 0.5])
    first_wp = trimesh_to_warp(first_tm, device)
    second_wp = trimesh_to_warp(second_tm, device)

    first_mask_wp, second_mask_wp = od.intersection.collision_masks(
        first_wp.points, first_wp.indices, second_wp.points, second_wp.indices
    )
    assert int(first_mask_wp.numpy().sum()) == 6
    assert int(second_mask_wp.numpy().sum()) == 6

    colliding_ml = mm.findCollidingTriangleBitsets(
        mm.MeshPart(trimesh_to_meshlib(first_tm)), mm.MeshPart(trimesh_to_meshlib(second_tm))
    )
    first_ml = meshlib_bitset_to_numpy(colliding_ml[0], first_tm.faces.shape[0])
    # MeshLib finds a strict subset here, which is the divergence being pinned.
    assert int(first_ml.sum()) < 6
    assert np.all(first_mask_wp.numpy()[first_ml])


def test_mesh_collision_pairs_degenerate(device: str) -> None:
    """
    Not a library comparison: separated meshes, an empty mesh, and the candidate-cap guard.

    Two boxes three units apart must report no collision at all, nor a crossing segment from
    ``mesh_with_mesh`` -- the case a broad phase that forgot its narrow phase would fail -- and an
    empty face buffer must give empty answers rather than raising, since ``collision_masks`` still
    owes a mask per mesh.
    """
    first_tm = tm.creation.box()
    far_tm = tm.creation.box()
    far_tm.apply_translation([3.0, 0.0, 0.0])
    first_wp = trimesh_to_warp(first_tm, device)
    far_wp = trimesh_to_warp(far_tm, device)

    pairs_wp = od.intersection.mesh_collision_pairs(
        first_wp.points, first_wp.indices, far_wp.points, far_wp.indices
    )
    assert pairs_wp.shape == (0, 2)
    first_mask_wp, far_mask_wp = od.intersection.collision_masks(
        first_wp.points, first_wp.indices, far_wp.points, far_wp.indices
    )
    assert not bool(first_mask_wp.numpy().any())
    assert not bool(far_mask_wp.numpy().any())
    segments_wp = od.intersection.mesh_with_mesh(
        first_wp.points, first_wp.indices, far_wp.points, far_wp.indices
    )
    assert segments_wp.shape == (0, 2)

    empty_faces_wp = warp_empty(0, wp.int32, device)
    empty_pairs_wp = od.intersection.mesh_collision_pairs(
        first_wp.points, first_wp.indices, first_wp.points, empty_faces_wp
    )
    assert empty_pairs_wp.shape == (0, 2)
    _mask_wp, empty_mask_wp = od.intersection.collision_masks(
        first_wp.points, first_wp.indices, first_wp.points, empty_faces_wp
    )
    assert empty_mask_wp.shape == (0,)

    with pytest.raises(ValueError, match="max_triangle_collisions"):
        od.intersection.mesh_collision_pairs(
            first_wp.points,
            first_wp.indices,
            far_wp.points,
            far_wp.indices,
            max_triangle_collisions=0,
        )


@pytest.mark.parametrize("capacity", [1, 256])
def test_face_box_candidates_finds_every_overlapping_box(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], capacity: int
) -> None:
    """
    Class A against NumPy: each query face's candidates are every target face whose box meets its.

    The query is ``sphere_irregular`` against a copy shifted by 1.2, whose needle faces' boxes
    overlap up to 81 target faces. At ``capacity=1`` every face with a candidate overflows the
    table and its excess goes to the overflow tail; at 256 none does. Both must give the exact
    overlap sets (the BVH tests every primitive's own box). A broad phase that stops at its
    capacity keeps one candidate a face at 1, which the set comparison sees.
    """
    mesh_tm, mesh_wp = sphere_irregular
    other_tm = mesh_tm.copy()
    other_tm.apply_translation([1.2, 0.0, 0.0])
    other_wp = trimesh_to_warp(other_tm, str(mesh_wp.points.device))

    targets_wp, counts_wp, stride = od.intersection.face_box_candidates(
        mesh_wp.points, mesh_wp.indices, other_wp, capacity=capacity
    )
    candidates_np = _face_box_candidate_sets(targets_wp.numpy(), counts_wp.numpy(), stride)
    expected_np = _box_overlap_sets(mesh_tm.triangles, other_tm.triangles)
    assert stride == capacity
    for face, overlap_np in enumerate(expected_np):
        assert np.array_equal(candidates_np[face], overlap_np)
    # Non-vacuity: the old default capacity would have overflowed.
    assert max(overlap_np.size for overlap_np in expected_np) > 16
    with pytest.raises(ValueError, match="capacity must be >= 1"):
        od.intersection.face_box_candidates(mesh_wp.points, mesh_wp.indices, other_wp, capacity=0)


def test_face_box_candidates_overflow_is_sized_by_the_excess(device: str) -> None:
    """
    Class A against NumPy: one huge query face spills into a tail, not into every face's block.

    A fine sphere plus one triangle spanning the scene, against a coarser sphere: the big face's
    box meets the 142 target faces it spans while the others meet a few. The table must stay
    ``capacity`` slots a face with the big face's excess in the tail, so the slot count is the
    table plus the excess exactly -- growing the stride to the largest count instead made the
    table ``n_query`` times it (95x on ``icosphere(5)``) -- and the candidate sets must still be
    the exact box overlaps.
    """
    query_tm = tm.creation.icosphere(subdivisions=3)
    query_tm.apply_translation([0.3, 0.0, 0.0])
    big_np = np.array([[-3.0, -3.0, 0.0], [3.0, -3.0, 0.0], [0.0, 3.0, 0.5]])
    n_sphere = len(query_tm.vertices)
    vertices_np = np.vstack([query_tm.vertices, big_np]).astype(np.float32)
    faces_np = np.vstack([query_tm.faces, [[n_sphere, n_sphere + 1, n_sphere + 2]]])
    target_tm = tm.creation.icosphere(subdivisions=2)
    query_vertices_wp, query_faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    target_wp = trimesh_to_warp(target_tm, device)
    capacity = 16

    targets_wp, counts_wp, stride = od.intersection.face_box_candidates(
        query_vertices_wp, query_faces_wp, target_wp, capacity=capacity
    )
    counts_np = counts_wp.numpy()
    excess = int(np.maximum(counts_np - capacity, 0).sum())
    assert stride == capacity
    assert targets_wp.size == len(faces_np) * capacity + excess
    assert counts_np[-1] > 4 * capacity  # non-vacuity: the big face overflows the table
    candidates_np = _face_box_candidate_sets(targets_wp.numpy(), counts_np, stride)
    target_np = target_tm.vertices.astype(np.float32)[target_tm.faces]
    expected_np = _box_overlap_sets(vertices_np[faces_np], target_np)
    for face, overlap_np in enumerate(expected_np):
        assert np.array_equal(candidates_np[face], overlap_np)

    # The pairs built on the tail are the pairs a table wide enough for every face gives.
    inputs = (query_vertices_wp, query_faces_wp, target_wp.points, target_wp.indices)
    pairs = [
        lexsort_rows(
            od.intersection.mesh_collision_pairs(*inputs, max_triangle_collisions=c).numpy()
        )
        for c in (capacity, len(target_tm.faces))
    ]
    assert pairs[0].shape[0] > 0
    assert np.array_equal(pairs[0], pairs[1])


def _face_box_candidate_sets(
    targets_np: np.ndarray, counts_np: np.ndarray, stride: int
) -> list[np.ndarray]:
    """Each query face's sorted candidates, read from its table block and its overflow tail."""
    n_table = counts_np.size * stride
    excess_np = np.maximum(counts_np - stride, 0)
    tail_np = np.concatenate([[0], np.cumsum(excess_np)]) + n_table
    return [
        np.sort(
            np.concatenate(
                [
                    targets_np[q * stride : q * stride + min(int(count), stride)],
                    targets_np[tail_np[q] : tail_np[q + 1]],
                ]
            )
        )
        for q, count in enumerate(counts_np)
    ]


def _box_overlap_sets(query_np: np.ndarray, target_np: np.ndarray) -> list[np.ndarray]:
    """For each ``(3, 3)`` query triangle, the sorted target triangles whose boxes meet its."""
    target_lower_np, target_upper_np = target_np.min(axis=1), target_np.max(axis=1)
    return [
        np.flatnonzero(
            np.all(
                (target_lower_np <= triangle_np.max(axis=0))
                & (target_upper_np >= triangle_np.min(axis=0)),
                axis=1,
            )
        )
        for triangle_np in query_np
    ]


def test_triangle_pair_answers_do_not_depend_on_the_capacity(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], bohemian_dome: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Ordito against ordito: ``max_triangle_collisions`` reserves slots, it does not cap the answer.

    The oracle for the curve is ``test_plane_and_mesh_sections_match_meshlib``; this pins that the
    capacity cannot change any of the triangle-pair answers built on the shared broad phase: the
    two-mesh pairs and curve on overlapping ``sphere_irregular`` copies, and the self-intersection
    mask on ``bohemian_dome`` (which self-intersects). At a capacity of 1 the broad phase used to
    keep one candidate a face, and on the copies 141 of 189 crossing segments at the default 16.
    """
    mesh_tm, mesh_wp = sphere_irregular
    other_tm = mesh_tm.copy()
    other_tm.apply_translation([1.2, 0.0, 0.0])
    other_wp = trimesh_to_warp(other_tm, str(mesh_wp.points.device))
    inputs = (mesh_wp.points, mesh_wp.indices, other_wp.points, other_wp.indices)

    pairs = [
        lexsort_rows(
            od.intersection.mesh_collision_pairs(*inputs, max_triangle_collisions=c).numpy()
        )
        for c in (1, 256)
    ]
    assert pairs[0].shape[0] > 0
    assert np.array_equal(pairs[0], pairs[1])
    curves = [
        od.intersection.mesh_with_mesh(*inputs, max_triangle_collisions=c).numpy() for c in (1, 256)
    ]
    assert curves[0].shape == curves[1].shape
    # The masks re-walk an overflowing face on the device rather than growing the table.
    collisions = [
        od.intersection.collision_masks(*inputs, max_triangle_collisions=c) for c in (1, 256)
    ]
    for side in range(2):
        assert collisions[0][side].numpy().any()
        assert np.array_equal(collisions[0][side].numpy(), collisions[1][side].numpy())

    _, dome_wp = bohemian_dome
    masks = [
        od.validation.face_self_intersecting_mask(
            dome_wp.points, dome_wp.indices, max_triangle_collisions=c
        ).numpy()
        for c in (1, 256)
    ]
    assert masks[0].any()
    assert np.array_equal(masks[0], masks[1])
    assert od.validation.is_self_intersecting(dome_wp, max_triangle_collisions=1)


def _assert_sliced_meshes_equivalent(
    vertices_a_np: np.ndarray,
    faces_a_np: np.ndarray,
    vertices_b_np: np.ndarray,
    faces_b_np: np.ndarray,
    plane_normal: np.ndarray,
    plane_origin: np.ndarray,
) -> None:
    """
    Assert two sliced meshes hold the same triangles, winding included, up to face order.

    Each triangle is matched by its centroid (a nearest-neighbour bijection), and the matched pair
    must then agree corner for corner at ``1e-5`` under one of the three *cyclic* rotations -- so a
    flipped triangle, a different quad diagonal or a missing face fails. The vertex counts must
    agree too, which pins the duplication convention along the cut.
    """
    assert len(faces_a_np) == len(faces_b_np)
    assert len(vertices_a_np) == len(vertices_b_np)
    if len(faces_a_np) == 0:
        # A plane that touches without cutting (test_slice_mesh_with_plane_on_plane) leaves both
        # sides with no faces and nothing left to compare.
        return
    corners_a_np = np.asarray(vertices_a_np, dtype=np.float64)[faces_a_np]
    corners_b_np = np.asarray(vertices_b_np, dtype=np.float64)[faces_b_np]
    match_np = assert_nearest_bijection(corners_b_np.mean(axis=1), corners_a_np.mean(axis=1), 1e-5)
    matched_a_np = corners_a_np[match_np]
    rotations_agree_np = np.stack(
        [
            np.isclose(
                np.roll(matched_a_np, shift, axis=1), corners_b_np, rtol=1e-5, atol=1e-5
            ).all(axis=(1, 2))
            for shift in range(3)
        ]
    )
    assert rotations_agree_np.any(axis=0).all()
    dots_b_np = np.dot(corners_b_np.reshape(-1, 3) - plane_origin, plane_normal)
    assert np.min(dots_b_np) >= -max(TOLERANCE_MERGE, 1e-5)


def _box_corner_plane(mesh_tm: tm.Trimesh) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build a corner cut crossing three faces at once, so the retriangulation has a real choice."""
    return [(mesh_tm.bounds[1], mesh_tm.bounds[1] - 0.05)]


def _box_top_plane(mesh_tm: tm.Trimesh) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build a face-parallel cut: whole faces fall on one side rather than being split."""
    return [(np.array([0.0, 0.0, 1.0]), mesh_tm.bounds[1] - 0.05)]


def _on_plane(mesh_tm: tm.Trimesh) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build a plane exactly at the bounding box's top: touches the mesh without cutting it."""
    return [(np.array([0.0, 0.0, 1.0]), mesh_tm.bounds[1])]


_SLICE_MESH_WITH_PLANE_CASES = [
    pytest.param("unit_box", _box_corner_plane, 5, id="box_corner"),
    pytest.param("unit_box", _box_top_plane, 14, id="box_top"),
    *[
        pytest.param(mesh_name, _axis_planes, None, id=f"axis_planes-{mesh_name}")
        for mesh_name in ("sphere_irregular", "saddle_graded")
    ],
    pytest.param("sphere_irregular", _on_plane, None, id="on_plane"),
]


@pytest.mark.parametrize(
    ("mesh_name", "plane_scenario", "expected_face_count"), _SLICE_MESH_WITH_PLANE_CASES
)
@pytest.mark.parity("slice_mesh_with_plane", "trimesh")
def test_slice_mesh_with_plane_matches_trimesh(
    request: pytest.FixtureRequest,
    mesh_name: str,
    plane_scenario: Callable[[tm.Trimesh], list[tuple[np.ndarray, np.ndarray]]],
    expected_face_count: int | None,
) -> None:
    """
    Class B: cross-sections against ``slice_faces_plane``, triangle for triangle up to face order.

    The named transform is the face order alone: every triangle is matched by centroid and must
    agree corner for corner, winding included, and the vertex counts must agree -- ordito follows
    trimesh in giving each cut face its own crossing points, so the slice is open along the cut on
    both sides.

    ``box_corner`` and ``box_top`` share the ``unit_box`` fixture and pin the retriangulation on
    flat faces with clean corners -- one crossing three faces at once, the case where the
    retriangulation has a real choice, the other face-parallel, where whole faces should stay
    untouched rather than being split; each carries its own expected face count, which no other
    scenario needs. ``axis_planes`` runs the same comparison on curved and open fixtures, where the
    cut meets many small faces and, on ``hemisphere``, an existing boundary.
    ``on_plane`` is the boundary between *cut* and *miss*, where a strict-versus-inclusive side
    test changes the answer -- trimesh's convention is the reference, and both sides end up
    empty, which ``_assert_sliced_meshes_equivalent`` handles directly rather than needing a
    separate assertion.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    for plane_normal_np, plane_origin_np in plane_scenario(mesh_tm):
        vertices_tm, faces_tm, _ = tm_intersections.slice_faces_plane(
            mesh_tm.vertices, mesh_tm.faces, plane_normal_np, plane_origin_np
        )
        vertices_wp, faces_wp = od.intersection.slice_mesh_with_plane(
            mesh_wp.points, mesh_wp.indices, *_plane_wp(plane_normal_np, plane_origin_np)
        )
        vertices_wp_np = vertices_wp.numpy()
        faces_wp_np = faces_wp.numpy().reshape(-1, 3)
        _assert_sliced_meshes_equivalent(
            vertices_tm, faces_tm, vertices_wp_np, faces_wp_np, plane_normal_np, plane_origin_np
        )
        if expected_face_count is not None:
            assert len(faces_tm) == expected_face_count


# ---------------------------------------------------------------------------
# split_mesh_with_plane
# ---------------------------------------------------------------------------


@pytest.mark.parity("slice_mesh_with_plane", "meshlib")
@pytest.mark.parity("split_mesh_with_plane", "meshlib")
def test_slice_and_split_with_plane_match_meshlib(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class B on the retriangulation: the same face counts and the same area, from two mutating calls.

    ``trimWithPlane`` keeps the **positive** side, which is ordito's convention, and
    ``subdivideWithPlane`` inserts the section as real edges and returns the ``FaceBitSet`` of that
    side -- exactly the ``(vertices, faces, side_mask)`` triple ``split_mesh_with_plane`` returns.
    Both mutate the mesh they are given and return something else, so each gets its own.

    Measured on ``sphere_irregular`` 0.13 above its vertex mean, and the agreement is stronger than
    the class suggests: the slice is **493 faces** on both sides with an area of **25.178629**
    against 25.178628, and the split is **1 178 faces, 591 vertices and 493 positive faces** on
    both, with an area of **49.355791**. What is *not* shared is the vertex count of the slice --
    384 against 293 -- since
    ordito emits a cut vertex per crossing edge where MeshLib reuses its half-edge topology, which
    is why this is a count-and-area comparison rather than a buffer one. The welded slice is
    already a composition, so no ``weld=`` keyword is owed (no in-repo caller welds a slice
    either): ``submesh_from_face_mask(*split_mesh_with_plane(...))`` keeps the split's shared
    crossings and has MeshLib's **293** vertices, the 293 distinct positions of the slice's 384.

    The plane's ``d`` is the transform, and the assert that catches it getting lost is the z-range:
    both results start exactly at the cut.
    """
    mesh_tm, mesh_wp = sphere_irregular
    normal_np = np.array([0.0, 0.0, 1.0])
    origin_np = mesh_tm.vertices.mean(axis=0) + np.array([0.0, 0.0, 0.13])
    plane_ml = _plane_ml(normal_np, origin_np)

    sliced_vertices_wp, sliced_faces_wp = od.intersection.slice_mesh_with_plane(
        mesh_wp.points, mesh_wp.indices, wp.vec3(*normal_np.tolist()), wp.vec3(*origin_np.tolist())
    )
    sliced_tm = warp_to_trimesh(sliced_vertices_wp, sliced_faces_wp)

    trimmed_ml = trimesh_to_meshlib(mesh_tm)
    trim_params_ml = mm.TrimWithPlaneParams()
    trim_params_ml.plane = plane_ml
    assert mm.trimWithPlane(trimmed_ml, trim_params_ml) is None  # mutates, returns nothing
    trimmed_tm = meshlib_to_trimesh(trimmed_ml)

    assert 0 < trimmed_tm.faces.shape[0] < mesh_tm.faces.shape[0]  # it really trimmed
    assert sliced_tm.faces.shape[0] == trimmed_tm.faces.shape[0]
    assert np.isclose(sliced_tm.area, trimmed_tm.area, rtol=1e-5)
    assert np.isclose(sliced_tm.vertices[:, 2].min(), origin_np[2], atol=1e-5)
    assert np.isclose(trimmed_tm.vertices[:, 2].min(), origin_np[2], atol=1e-5)

    # The splitting form: the same cut, both sides kept, with the positive side as a mask.
    split_vertices_wp, split_faces_wp, side_wp = od.intersection.split_mesh_with_plane(
        mesh_wp.points, mesh_wp.indices, wp.vec3(*normal_np.tolist()), wp.vec3(*origin_np.tolist())
    )
    split_tm = warp_to_trimesh(split_vertices_wp, split_faces_wp)

    subdivided_ml = trimesh_to_meshlib(mesh_tm)
    positive_ml = mm.subdivideWithPlane(subdivided_ml, plane_ml)
    subdivided_tm = meshlib_to_trimesh(subdivided_ml)

    assert split_tm.faces.shape[0] == subdivided_tm.faces.shape[0]
    assert split_tm.vertices.shape[0] == subdivided_tm.vertices.shape[0]
    assert int(side_wp.numpy().sum()) == positive_ml.count()
    assert int(side_wp.numpy().sum()) == sliced_tm.faces.shape[0]  # and it is the sliced side
    assert np.isclose(split_tm.area, subdivided_tm.area, rtol=1e-5)
    assert np.isclose(split_tm.area, mesh_tm.area, rtol=1e-5)  # splitting conserves the surface

    # The welded slice: the split's positive side, compacted, is MeshLib's trimmed mesh.
    welded_vertices_wp, welded_faces_wp = od.selection.submesh_from_face_mask(
        split_vertices_wp, split_faces_wp, side_wp
    )[:2]
    assert welded_vertices_wp.size == trimmed_tm.vertices.shape[0]
    assert welded_vertices_wp.size < sliced_vertices_wp.size  # the slice itself is unwelded
    assert welded_faces_wp.size == sliced_faces_wp.size


@pytest.mark.parity("split_mesh_with_plane", "pyvista")
def test_split_mesh_with_plane_matches_pyvista(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class B against ``PolyData.clip(return_clipped=True)``, VTK's both-sides plane clip.

    The named transform is the **side convention**: pyvista's ``clip`` keeps the side the normal
    points *away* from, so its ``kept`` is ordito's ``~above`` and its ``clipped`` is ``above``
    (measured ``kept z in [-1, 0.1]`` against a plane at ``z = 0.1`` with normal ``+z``). Take the
    names at face value and the two areas are swapped, which the per-side asserts below catch.

    Compared as the *union's* geometry plus the label partition rather than cell-for-cell: VTK
    numbers its output points in its own traversal order and splits the two-crossing quad on its own
    diagonal, so there is no face correspondence to assert. What is asserted is stronger than a
    total: each side's area separately, which pins the partition, and both point sets
    bidirectionally (measured 5.4e-08).

    VTK 9.7's clip emits a triangle cut with two corners kept as **one quad** (its linear-cell
    clip now reads ``vtkMarchingCellsClipCases``), where earlier releases and ordito emit two
    triangles, so the reference is ``triangulate()``-d before any count is compared.
    """
    mesh_tm, mesh_wp = sphere_irregular
    height = 0.1

    vertices_wp, faces_wp, above_wp = od.intersection.split_mesh_with_plane(
        mesh_wp.points, mesh_wp.indices, wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, height)
    )
    kept_pv, clipped_pv = trimesh_to_pyvista(mesh_tm).clip(
        normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, height), return_clipped=True
    )
    kept_pv, clipped_pv = kept_pv.triangulate(), clipped_pv.triangulate()

    # Anti-vacuity: a plane that missed, or that kept one side only, would pass everything below.
    above_np = above_wp.numpy()
    assert 0 < int(above_np.sum()) < above_np.size
    assert kept_pv.n_cells > 0
    assert clipped_pv.n_cells > 0

    faces_np = faces_wp.numpy().reshape(-1, 3)
    points_np = vertices_wp.numpy().astype(np.float64)
    assert faces_np.shape[0] == kept_pv.n_cells + clipped_pv.n_cells

    # ``clipped`` is the +normal side, so it pairs with ``above``.
    assert np.isclose(
        tm.Trimesh(points_np, faces_np[above_np], process=False).area, clipped_pv.area, rtol=1e-5
    )
    assert np.isclose(
        tm.Trimesh(points_np, faces_np[~above_np], process=False).area, kept_pv.area, rtol=1e-5
    )

    union_pv = np.vstack([np.asarray(kept_pv.points), np.asarray(clipped_pv.points)])
    assert np.max(KDTree(union_pv).query(points_np)[0]) < 1e-5
    assert np.max(KDTree(points_np).query(union_pv)[0]) < 1e-5


@pytest.mark.parametrize("mesh_name", ["sphere_irregular_hollow", "saddle_graded"])
def test_split_mesh_with_plane_refines_without_cracking(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Not a library comparison: crack-free, on-plane, side-pure and area-preserving invariants.

    Every one of these would fail for a per-face cut like
    [`slice_mesh_with_plane`][ordito.intersection.slice_mesh_with_plane]'s, which is the point of
    the function: a closed input stays closed, the Euler characteristic is unchanged (inserting a
    curve of edges into a triangulation adds equal numbers of vertices, edges and faces), and no
    output face straddles the plane, which is what makes the ``above`` label well defined.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    normal_np = np.array([0.3, -0.5, 1.0])
    normal_np = normal_np / np.linalg.norm(normal_np)
    origin_np = mesh_tm.vertices.mean(axis=0)
    n_vertices_in = mesh_wp.points.size
    closed_in = od.validation.is_edge_manifold(mesh_wp.indices, allow_boundary_edges=False)

    vertices_wp, faces_wp, above_wp = od.intersection.split_mesh_with_plane(
        mesh_wp.points, mesh_wp.indices, wp.vec3(*normal_np.tolist()), wp.vec3(*origin_np.tolist())
    )
    points_np = vertices_wp.numpy().astype(np.float64)
    faces_np = faces_wp.numpy().reshape(-1, 3)
    above_np = above_wp.numpy()

    # Anti-vacuity: a plane through the centroid must actually cut.
    assert len(points_np) > n_vertices_in
    assert 0 < int(above_np.sum()) < above_np.size

    # Every inserted vertex lies on the plane.
    inserted = points_np[n_vertices_in:]
    assert np.abs((inserted - origin_np) @ normal_np).max() < 1e-5

    # No face straddles, so the label is exact rather than a majority vote.
    dots = (points_np[faces_np] - origin_np) @ normal_np
    assert not ((dots > 1e-6).any(axis=1) & (dots < -1e-6).any(axis=1)).any()
    assert (above_np == (dots.max(axis=1) > 1e-6)).all()

    # Crack-free: manifoldness and area survive, and so does the Euler characteristic.
    assert od.validation.is_edge_manifold(faces_wp, allow_boundary_edges=not closed_in) is True
    if closed_in:
        assert od.validation.is_edge_manifold(faces_wp, allow_boundary_edges=False) is True
    assert np.isclose(tm.Trimesh(points_np, faces_np, process=False).area, mesh_tm.area, rtol=1e-5)
    assert od.measures.euler_characteristic(faces_wp) == od.measures.euler_characteristic(
        mesh_wp.indices
    )


@pytest.mark.parametrize("mesh_name", MESHES)
def test_splits_report_provenance(mesh_name: str, request: pytest.FixtureRequest) -> None:
    """
    Not a library comparison: no reference reports where a split's crossings came from.

    Both splits' crossings are carried by their edge's endpoints at the crossing's parameter,
    which reproduces their positions, and every child face lies in the face it was cut from. A
    field carried through the field split reads the isovalue at every crossing.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    device = mesh_wp.points.device
    heights_np = (mesh_wp.points.numpy() - mesh_tm.centroid) @ np.array([0.3, 0.2, 1.0])
    heights_wp = wp.array(heights_np.astype(np.float32), dtype=wp.float32, device=device)
    new_v, new_f, _positive, provenance = od.intersection.split_faces_along_field(
        mesh_wp.points, mesh_wp.indices, heights_wp, 0.05, return_provenance=True
    )
    n_new = new_v.size - mesh_wp.points.size
    assert n_new > 0
    assert_provenance_describes(provenance, mesh_wp.points, mesh_wp.indices, new_v, new_f)
    carried_np = provenance.vertex_values(heights_wp).numpy()
    assert np.allclose(carried_np[mesh_wp.points.size :], 0.05, rtol=0.0, atol=1e-5)

    plane_v, plane_f, _above, plane = od.intersection.split_mesh_with_plane(
        mesh_wp.points,
        mesh_wp.indices,
        wp.vec3(0.3, 0.2, 1.0),
        wp.vec3(*mesh_tm.centroid.tolist()),
        return_provenance=True,
    )
    assert plane_v.size > mesh_wp.points.size
    assert_provenance_describes(plane, mesh_wp.points, mesh_wp.indices, plane_v, plane_f)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_split_mesh_with_plane_above_block_is_the_slice(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    The ``above`` submesh is exactly what ``slice_mesh_with_plane`` returns.

    Not ordito-compared-with-itself for its own sake: the two share no code path — the slice cuts
    per face into three compacted classes, this splits per *edge* and labels afterwards — so
    agreeing on face count and area to ``1e-6`` is a real cross-check of the label convention, which
    is the one thing a caller has to get right. It also pins the documented promise that the two
    agree, including the in-plane-face tie-break.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    normal = wp.vec3(0.0, 0.0, 1.0)
    origin = wp.vec3(*mesh_tm.vertices.mean(axis=0).tolist())

    split_v, split_f, above = od.intersection.split_mesh_with_plane(
        mesh_wp.points, mesh_wp.indices, normal, origin
    )
    above_v, above_f = od.selection.submesh_from_face_mask(split_v, split_f, above)
    slice_v, slice_f = od.intersection.slice_mesh_with_plane(
        mesh_wp.points, mesh_wp.indices, normal, origin
    )

    assert above_f.size > 0
    assert above_f.size == slice_f.size
    assert np.isclose(
        warp_to_trimesh(above_v, above_f).area, warp_to_trimesh(slice_v, slice_f).area, rtol=1e-6
    )


def test_split_mesh_with_plane_through_a_vertex_inserts_nothing_there(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    A vertex already on the plane is used as the crossing rather than duplicated beside it.

    This is what the ``tolerance`` parameter buys, and the assert that bites is the *count*: without
    the strict-opposite-signs test every edge incident to the on-plane vertex would also be
    "crossed" at a point coinciding with it, giving a fan of zero-length edges and degenerate
    faces. Checked by the count of inserted vertices and by the absence of a degenerate face.
    """
    mesh_tm, mesh_wp = sphere_irregular
    apex = int(np.argmax(mesh_tm.vertices[:, 2]))
    normal_np = np.array([0.0, 0.0, 1.0])
    origin_np = mesh_tm.vertices[apex]
    n_vertices_in = mesh_wp.points.size

    vertices_wp, faces_wp, _ = od.intersection.split_mesh_with_plane(
        mesh_wp.points, mesh_wp.indices, wp.vec3(*normal_np.tolist()), wp.vec3(*origin_np.tolist())
    )
    points_np = vertices_wp.numpy().astype(np.float64)

    # The apex is the unique highest vertex of an icosahedron, so a plane through it touches the
    # surface at that point alone: nothing is crossed and nothing is inserted.
    assert len(points_np) == n_vertices_in
    assert faces_wp.size == mesh_wp.indices.size
    # No zero-area face was introduced anywhere.
    assert (
        tm.Trimesh(points_np, faces_wp.numpy().reshape(-1, 3), process=False).area_faces.min() > 0
    )


def test_split_mesh_with_plane_misses_the_mesh(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """A plane clear of the mesh returns it unchanged with a constant label."""
    mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp, above_wp = od.intersection.split_mesh_with_plane(
        mesh_wp.points,
        mesh_wp.indices,
        wp.vec3(0.0, 0.0, 1.0),
        wp.vec3(0.0, 0.0, float(mesh_tm.bounds[1][2]) + 1.0),
    )
    assert np.array_equal(faces_wp.numpy(), mesh_wp.indices.numpy())
    assert np.allclose(vertices_wp.numpy(), mesh_wp.points.numpy())
    assert not above_wp.numpy().any()


# ---------------------------------------------------------------------------
# clip_mesh_with_field
# ---------------------------------------------------------------------------


def _height_field(mesh_tm: tm.Trimesh, device: str) -> wp.array[wp.float32]:
    """Take the z coordinate as a per-vertex ``float32`` field: a horizontal plane's distance."""
    return wp.array(
        np.ascontiguousarray(mesh_tm.vertices[:, 2], dtype=np.float32),
        dtype=wp.float32,
        device=device,
    )


@pytest.mark.parity("clip_mesh_with_field", "pyvista")
def test_clip_mesh_with_field_matches_pyvista_clip_scalar(
    device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class A on the kept surface, against ``PolyData.clip_scalar`` over the identical field.

    VTK cuts the same triangles at the same crossings, so the face counts are equal and the
    positions agree as point sets — measured 1.4e-07 on ``sphere_irregular`` (947 faces each). The
    vertex *order* differs because each side appends its crossing points in its own traversal order,
    hence the nearest-neighbour comparison rather than an element-wise one.

    ``invert=False`` is not optional and is the trap in this row: ``clip_scalar``'s **default keeps
    the low side** (measured 219 faces below ``z = 0.1`` against 947 above), where ordito keeps
    ``values >= isovalue``. Take the default and the two answers are different regions of the same
    mesh, which the face-count assert catches only because they happen to differ in size.

    VTK 9.7's clip emits a triangle cut with two corners kept as **one quad** (its linear-cell
    clip now reads ``vtkMarchingCellsClipCases``), where earlier releases and ordito emit two
    triangles, so the reference is ``triangulate()``-d before any count is compared.
    """
    mesh_tm, mesh_wp = sphere_irregular
    isovalue = 0.1

    clipped_v, clipped_f = od.intersection.clip_mesh_with_field(
        mesh_wp.points, mesh_wp.indices, _height_field(mesh_tm, device), isovalue
    )
    mesh_pv = trimesh_to_pyvista(mesh_tm)
    mesh_pv.point_data["height"] = np.ascontiguousarray(mesh_tm.vertices[:, 2])
    clipped_pv = mesh_pv.clip_scalar(scalars="height", value=isovalue, invert=False).triangulate()

    # Anti-vacuity: a clip that kept nothing, or everything, would pass the comparisons below.
    assert 0 < clipped_pv.n_faces < len(mesh_tm.faces)
    assert clipped_f.size // 3 == clipped_pv.n_faces
    points_np = clipped_v.numpy().astype(np.float64)
    points_pv = np.asarray(clipped_pv.points)
    assert np.max(KDTree(points_pv).query(points_np)[0]) < 1e-5
    assert np.max(KDTree(points_np).query(points_pv)[0]) < 1e-5
    assert np.isclose(
        tm.Trimesh(points_np, clipped_f.numpy().reshape(-1, 3), process=False).area,
        clipped_pv.area,
        rtol=1e-5,
    )
    # Nothing below the isovalue survived.
    assert points_np[:, 2].min() >= isovalue - 1e-5


@pytest.mark.parity("clip_mesh_with_field", "pyvista")
@pytest.mark.parametrize("subdivisions", [4])
@pytest.mark.parametrize("height_fraction", [0.3, 0.5, 0.81])
def test_clip_mesh_with_field_capped_matches_pyvista_clip_closed_surface(
    device: str, subdivisions: int, height_fraction: float
) -> None:
    """
    Class A on the solid, against ``clip_closed_surface`` -- VTK's capped plane clip.

    A height field's section is planar, so both cappers triangulate it as a polygon, each with its
    own triangulator; the comparison is therefore the vertex set, the face count and the *solid*:
    the same points (matched both ways by nearest neighbour), the same count and the same volume to
    seven digits at every level probed. Watertightness and edge-manifoldness are asserted on both
    sides, which is what the cap exists to restore and what a cracked section rim would break.

    The level is a height quantile, so it falls between vertices at irregular offsets: the case that
    broke the earlier cap, which welded the clip's output with a relative-bucket tolerance and so
    merged crossing points into input vertices a bucket away -- ``icosphere(4)`` at the 0.81
    quantile came back with 136 open and 12 non-manifold edges and 142 faces short of VTK's.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    mesh_wp = trimesh_to_warp(mesh_tm, device)
    isovalue = float(np.quantile(mesh_tm.vertices[:, 2], height_fraction))

    capped_v, capped_f = od.intersection.clip_mesh_with_field(
        mesh_wp.points, mesh_wp.indices, _height_field(mesh_tm, device), isovalue, cap=True
    )
    capped_tm = warp_to_trimesh(capped_v, capped_f)
    mesh_pv = trimesh_to_pyvista(mesh_tm)
    closed_pv = mesh_pv.clip_closed_surface(
        normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, isovalue)
    ).triangulate()

    assert closed_pv.n_open_edges == 0
    assert capped_tm.is_watertight
    assert od.validation.is_edge_manifold(capped_f, allow_boundary_edges=False)
    assert len(capped_tm.faces) == closed_pv.n_faces
    # Both caps reuse the section's own points, so the vertex sets are the same set: as many points
    # on each side, and every point of each within float32 rounding of one of the other's.
    points_np = capped_tm.vertices.astype(np.float64)
    points_pv = np.asarray(closed_pv.points, dtype=np.float64)
    assert len(points_np) == len(points_pv)
    assert np.max(KDTree(points_pv).query(points_np)[0]) < 1e-5
    assert np.max(KDTree(points_np).query(points_pv)[0]) < 1e-5
    assert np.isclose(capped_tm.volume, closed_pv.volume, rtol=1e-5)
    # The cap is not free: without it the same clip is open.
    _, uncapped_f = od.intersection.clip_mesh_with_field(
        mesh_wp.points, mesh_wp.indices, _height_field(mesh_tm, device), isovalue
    )
    assert capped_f.size > uncapped_f.size


@pytest.mark.parametrize("offset", [0.0, 5e-9, -5e-9])
def test_clip_mesh_with_field_capped_seals_a_vertex_within_tolerance_of_the_level(
    device: str, offset: float
) -> None:
    """
    Ordito against ordito: a vertex the classifier puts on the level set is on the cap's section.

    The level is an input vertex's own height, moved by ``offset``: inside the classifier's
    tolerance, so the cut emits no crossing at that vertex and the section must pass through the
    vertex itself. The cap's section test once read only an exactly-zero value as on the level set,
    so at a nonzero offset the loop broke at that vertex and the cap was skipped (open, 662 faces
    against 746). The oracle is the ``offset=0`` clip, which
    ``test_clip_mesh_with_field_capped_matches_pyvista_clip_closed_surface`` pins to VTK: the
    result must be watertight with the same face count at every offset.
    """
    vertices_wp, faces_wp = od.creation.icosphere(subdivisions=3, device=device)
    heights_np = vertices_wp.numpy()[:, 2].astype(np.float64)
    level = float(heights_np[np.argmin(np.abs(heights_np - 0.1))])
    heights_wp = wp.array(heights_np, dtype=wp.float64, device=device)

    reference_v, reference_f = od.intersection.clip_mesh_with_field(
        vertices_wp, faces_wp, heights_wp, level, cap=True
    )
    capped_v, capped_f = od.intersection.clip_mesh_with_field(
        vertices_wp, faces_wp, heights_wp, level - offset, cap=True
    )
    assert od.validation.is_watertight(reference_v, reference_f)
    assert od.validation.is_watertight(capped_v, capped_f)
    assert capped_f.size == reference_f.size


def test_clip_mesh_with_field_capped_closes_around_a_collapsed_cut_face(device: str) -> None:
    """
    Ordito against ordito: a cut face whose two crossings merge into one point is sealed.

    Vertex 0 sits just outside the level set's tolerance on the dropped side and every neighbour
    far on the kept side, so each crossing on its edges interpolates to its own position (from it,
    the lower-numbered endpoint) and the cut faces between two of those neighbours collapse: their
    rim edge joins the merged crossing to itself. Kept in the section, that edge gave the crossing
    a second successor, which the chaining chose by arrival, and the cap could take the one-vertex
    cycle and leave the real loop open (scan meshes: lucy's single loop came out whole on some
    calls and as six pieces on others). The section must close: apart from the collapsed faces,
    whose repeated vertex no cap can remove, the result is watertight, and it repeats call to call.
    """
    vertices_wp, faces_wp = od.creation.icosphere(subdivisions=3, device=device)
    faces_np = faces_wp.numpy().reshape(-1, 3)
    field_np = vertices_wp.numpy()[:, 2].astype(np.float64) - vertices_wp.numpy()[0, 2] + 0.2
    neighbours = np.setdiff1d(faces_np[(faces_np == 0).any(axis=1)], [0])
    assert np.all(field_np[neighbours] > 0.0)
    field_np[0] = -1e-4
    field_np[neighbours] = 1e7
    field_wp = wp.array(field_np, dtype=wp.float32, device=device)

    results = [
        od.intersection.clip_mesh_with_field(vertices_wp, faces_wp, field_wp, cap=True)
        for _ in range(2)
    ]
    capped_v, capped_f = results[0]
    assert np.array_equal(results[1][1].numpy(), capped_f.numpy())
    rows_np = capped_f.numpy().reshape(-1, 3)
    collapsed = (
        (rows_np[:, 0] == rows_np[:, 1])
        | (rows_np[:, 1] == rows_np[:, 2])
        | (rows_np[:, 0] == rows_np[:, 2])
    )
    assert collapsed.sum() > 0  # non-vacuity: the cut collapsed faces
    proper_wp = wp.array(rows_np[~collapsed].reshape(-1), dtype=wp.int32, device=device)
    assert od.validation.is_watertight(capped_v, proper_wp)


def test_clip_mesh_with_field_capped_splits_a_pinched_section(device: str) -> None:
    """
    Ordito against ordito: a section passing one point twice is capped as two loops.

    Vertex 0 sits just outside the level set's tolerance on the dropped side with its fan's
    neighbours far kept, far kept, dropped, far kept, far kept: every crossing on its edges is its
    own position, so they merge into one point the section passes twice (two edges in, two out).
    The vertex chaining keeps one of its two successors; its ranks then collided and the cap was
    built on a vertex off the section (seven open edges, self-intersecting). The section must be
    split at the point into loops the cap closes: the only boundary edges left are the collapsed
    faces' one-vertex edges, the cap crosses nothing, and the result repeats call to call.
    """
    vertices_wp, faces_wp = od.creation.icosphere(subdivisions=2, device=device)
    heights_np = vertices_wp.numpy()[:, 2].astype(np.float64)
    faces_np = faces_wp.numpy().reshape(-1, 3)
    neighbours = np.setdiff1d(faces_np[(faces_np == 0).any(axis=1)], [0])
    assert neighbours.size == 5
    field_np = heights_np - heights_np[0] + 0.3 * np.sign(heights_np[0])
    field_np[0] = -1e-4
    field_np[neighbours] = np.where(np.array([True, True, False, True, True]), 1e7, -0.5)
    field_wp = wp.array(field_np, dtype=wp.float32, device=device)

    results = [
        od.intersection.clip_mesh_with_field(vertices_wp, faces_wp, field_wp, cap=True)
        for _ in range(2)
    ]
    capped_v, capped_f = results[0]
    assert np.array_equal(results[1][1].numpy(), capped_f.numpy())
    boundary_np = od.boundary.boundary_edges(capped_v, capped_f).numpy()
    assert len(boundary_np) > 0  # non-vacuity: the cut collapsed faces
    assert np.array_equal(boundary_np[:, 0], boundary_np[:, 1])
    assert not od.validation.is_self_intersecting(wp.Mesh(points=capped_v, indices=capped_f))


@pytest.mark.parametrize("height_fraction", [0.81])
def test_clip_mesh_with_field_planar_cap_matches_the_min_weight_cap(
    device: str, height_fraction: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: a planar section's ear clip closes the solid the min-weight fill does.

    Forcing every loop through the min-weight fill (a negative planarity tolerance) is the second
    entry point; the pyvista comparison above carries the oracle for the default one. Both caps
    hold ``B - 2`` triangles per loop over the same points, so the face count, watertightness,
    winding consistency and volume must agree; the triangles themselves differ.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=4, radius=1.0)
    mesh_wp = trimesh_to_warp(mesh_tm, device)
    isovalue = float(np.quantile(mesh_tm.vertices[:, 2], height_fraction))
    field = _height_field(mesh_tm, device)
    fills: list[int] = []
    fill = od.holes.fill_loops_min_weight

    def counted_fill(*args: Any, **kwargs: Any) -> wp.array[wp.int32]:
        fills.append(1)
        return fill(*args, **kwargs)

    monkeypatch.setattr(od.holes, "fill_loops_min_weight", counted_fill)
    ear_v, ear_f = od.intersection.clip_mesh_with_field(
        mesh_wp.points, mesh_wp.indices, field, isovalue, cap=True
    )
    assert not fills  # a plane field's section never reaches the min-weight fill
    monkeypatch.setattr(od.intersection, "_CAP_PLANAR_TOLERANCE", -1.0)
    dp_v, dp_f = od.intersection.clip_mesh_with_field(
        mesh_wp.points, mesh_wp.indices, field, isovalue, cap=True
    )
    assert fills

    ear_tm = warp_to_trimesh(ear_v, ear_f)
    dp_tm = warp_to_trimesh(dp_v, dp_f)
    assert ear_f.size == dp_f.size
    assert ear_tm.is_watertight
    assert ear_tm.is_winding_consistent
    assert dp_tm.is_watertight
    assert dp_tm.is_winding_consistent
    assert np.isclose(ear_tm.volume, dp_tm.volume, rtol=1e-6)


def test_clip_mesh_with_field_non_planar_section_takes_the_min_weight_cap(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: which cap a section gets is ordito's own dispatch.

    A wavy level set's section is not planar, so the ear clip (which would triangulate a shadow of
    it) must not be used; the min-weight fill must be, and must still close the solid.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=4, radius=1.0)
    mesh_wp = trimesh_to_warp(mesh_tm, device)
    vertices_np = mesh_tm.vertices
    wavy = vertices_np[:, 2] + 0.2 * np.sin(4.0 * vertices_np[:, 0])
    field = wp.array(np.ascontiguousarray(wavy, dtype=np.float32), dtype=wp.float32, device=device)
    fills: list[int] = []
    fill = od.holes.fill_loops_min_weight

    def counted_fill(*args: Any, **kwargs: Any) -> wp.array[wp.int32]:
        fills.append(1)
        return fill(*args, **kwargs)

    monkeypatch.setattr(od.holes, "fill_loops_min_weight", counted_fill)
    capped_v, capped_f = od.intersection.clip_mesh_with_field(
        mesh_wp.points, mesh_wp.indices, field, 0.1, cap=True
    )
    assert fills
    capped_tm = warp_to_trimesh(capped_v, capped_f)
    assert capped_tm.is_watertight
    assert capped_tm.is_winding_consistent


def _vtk_clip_closed_surface(
    mesh_tm: tm.Trimesh, origin: npt.ArrayLike, normal: npt.ArrayLike
) -> pv.PolyData:
    """
    Run ``vtkClipClosedSurface`` itself, keeping the ``normal`` side of the plane, triangulated.

    pyvista's ``clip_closed_surface`` refuses any input with an open edge before VTK sees it; the
    VTK class accepts one, caps the cut's own loops and leaves every other boundary open, which is
    the behaviour the open-input comparisons below are against.
    """
    plane = vtkPlane()
    plane.SetOrigin(*np.asarray(origin, dtype=np.float64).tolist())
    plane.SetNormal(*np.asarray(normal, dtype=np.float64).tolist())
    planes = vtkPlaneCollection()
    planes.AddItem(plane)
    clipper = vtkClipClosedSurface()
    clipper.SetClippingPlanes(planes)
    clipper.SetInputData(trimesh_to_pyvista(mesh_tm))
    clipper.Update()
    return pv.wrap(clipper.GetOutput()).triangulate()


@pytest.mark.parametrize("mesh_name", ["saddle_graded"])
@pytest.mark.parity("clip_mesh_with_field", "pyvista")
def test_clip_mesh_with_field_capped_leaves_an_input_boundary_open(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A against ``vtkClipClosedSurface`` on an open input: only the section is sealed.

    The cut is across the dome's axis, keeping the band next to the rim, so the kept region holds
    the input's own boundary as well as the section. VTK caps the cut and leaves the rim open; this
    must do the same -- same vertex and face counts, the same number of open edges (the rim's, all
    of them), the same area (an open surface has no volume to compare). Sealing every boundary
    loop instead would close the rim and fail the open-edge count.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    device = str(mesh_wp.device)
    # The fixture's dome axis and rim centre, as it rotates and translates a z-up hemisphere.
    rim_np = mesh_tm.vertices[
        np.unique(mesh_tm.edges[tm.grouping.group_rows(mesh_tm.edges_sorted, require_count=1)])
    ]
    center_np = rim_np.mean(axis=0)
    axis_np = mesh_tm.vertices.mean(axis=0) - center_np
    axis_np /= np.linalg.norm(axis_np)
    height = 0.5
    # Kept where the height above the rim plane is at most ``height``.
    field_wp = wp.array(
        np.ascontiguousarray(-(mesh_tm.vertices - center_np) @ axis_np, dtype=np.float32),
        dtype=wp.float32,
        device=device,
    )
    capped_v, capped_f = od.intersection.clip_mesh_with_field(
        mesh_wp.points, mesh_wp.indices, field_wp, -height, cap=True
    )
    capped_tm = warp_to_trimesh(capped_v, capped_f)
    clipped_pv = _vtk_clip_closed_surface(mesh_tm, center_np + height * axis_np, -axis_np)

    rim_edges = int(od.boundary.boundary_edges(capped_v, capped_f).shape[0])
    assert rim_edges > 0  # non-vacuity: the input's rim survives the clip
    assert rim_edges == clipped_pv.n_open_edges
    assert len(capped_tm.vertices) == clipped_pv.n_points
    assert len(capped_tm.faces) == clipped_pv.n_faces
    assert np.isclose(capped_tm.area, clipped_pv.area, rtol=1e-5)


@pytest.mark.parity("clip_mesh_with_field", "pyvista")
def test_clip_mesh_with_field_capped_keeps_coincident_input_vertices(device: str) -> None:
    """
    Class A against ``vtkClipClosedSurface``: coincident input vertices are not merged.

    Two closed icospheres placed so one vertex of each lands on the same point, each with its own
    copy. VTK merges only the points the cut creates, so both copies survive and the parts stay
    disjoint; this must return the same vertex count, face count and volume, and two components.
    Merging the copies -- which the earlier cap's weld did -- would join the parts at a pinch vertex
    and lose one vertex.
    """
    sphere_a = tm.creation.icosphere(subdivisions=2)
    sphere_b = sphere_a.copy()
    touching = sphere_a.vertices[:, 0].argmax()
    sphere_b.apply_translation(
        sphere_a.vertices[touching] - sphere_b.vertices[sphere_b.vertices[:, 0].argmin()]
    )
    mesh_tm = tm.Trimesh(
        np.vstack([sphere_a.vertices, sphere_b.vertices]),
        np.vstack([sphere_a.faces, sphere_b.faces + len(sphere_a.vertices)]),
        process=False,
    )
    mesh_wp = trimesh_to_warp(mesh_tm, device)
    isovalue = -0.1
    assert mesh_tm.vertices[touching, 2] > isovalue  # the coincident pair is kept

    capped_v, capped_f = od.intersection.clip_mesh_with_field(
        mesh_wp.points, mesh_wp.indices, _height_field(mesh_tm, device), isovalue, cap=True
    )
    capped_tm = warp_to_trimesh(capped_v, capped_f)
    clipped_pv = _vtk_clip_closed_surface(mesh_tm, (0.0, 0.0, isovalue), (0.0, 0.0, 1.0))

    assert len(capped_tm.vertices) == clipped_pv.n_points
    assert len(capped_tm.faces) == clipped_pv.n_faces
    assert np.isclose(capped_tm.volume, clipped_pv.volume, rtol=1e-5)
    assert capped_tm.is_watertight
    assert len(capped_tm.split(only_watertight=False)) == 2


@pytest.mark.parametrize("mesh_name", ["sphere_irregular"])
def test_clip_mesh_with_field_reproduces_slice_mesh_with_plane(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    The plane clip *is* this function over the plane's signed distance, so the two must agree.

    No reference: this pins the delegation itself. The one documented difference is the face lying
    in the level set, which the plane resolves from its normal and the field cannot — so the plane
    used here misses every vertex, keeping the two paths comparable face for face.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    plane_origin_np = 0.5 * (mesh_tm.bounds[0] + mesh_tm.bounds[1])
    plane_normal_np = np.array([0.0, 0.0, 1.0])
    field_wp = wp.array(
        np.ascontiguousarray(
            (mesh_tm.vertices - plane_origin_np) @ plane_normal_np, dtype=np.float32
        ),
        dtype=wp.float32,
        device=mesh_wp.device,
    )

    sliced_v, sliced_f = od.intersection.slice_mesh_with_plane(
        mesh_wp.points, mesh_wp.indices, *_plane_wp(plane_normal_np, plane_origin_np)
    )
    clipped_v, clipped_f = od.intersection.clip_mesh_with_field(
        mesh_wp.points, mesh_wp.indices, field_wp
    )
    assert sliced_f.size > 0
    assert np.array_equal(clipped_f.numpy(), sliced_f.numpy())
    assert np.allclose(clipped_v.numpy(), sliced_v.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("cap", [False, True])
@pytest.mark.parametrize("mesh_name", MESHES)
def test_clips_report_provenance(mesh_name: str, cap: bool, request: pytest.FixtureRequest) -> None:
    """
    Not a library comparison: no reference reports where a clip's crossings came from.

    Each crossing is carried by its edge's endpoints at its parameter along the edge, which
    reproduces its position, each kept vertex is a copy, every cut face lies in the face it was cut
    from, and a cap face has no source. A field carried through the clip reads the isovalue at
    every crossing. The provenance changes nothing else: both arms return the same mesh.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    device = mesh_wp.points.device
    heights_np = (mesh_wp.points.numpy() - mesh_tm.centroid) @ np.array([0.3, 0.2, 1.0])
    heights_wp = wp.array(heights_np.astype(np.float32), dtype=wp.float32, device=device)
    new_v, new_f, provenance = od.intersection.clip_mesh_with_field(
        mesh_wp.points, mesh_wp.indices, heights_wp, 0.05, cap=cap, return_provenance=True
    )
    plain_v, plain_f = od.intersection.clip_mesh_with_field(
        mesh_wp.points, mesh_wp.indices, heights_wp, 0.05, cap=cap
    )
    assert np.array_equal(new_v.numpy(), plain_v.numpy())
    assert np.array_equal(new_f.numpy(), plain_f.numpy())
    assert_provenance_describes(provenance, mesh_wp.points, mesh_wp.indices, new_v, new_f)
    copied_np = np.all(
        new_v.numpy() == mesh_wp.points.numpy()[provenance.vertex_index.numpy()], axis=1
    )
    assert not copied_np.all()  # the clip really cut
    carried_np = provenance.vertex_values(heights_wp).numpy()
    assert np.allclose(carried_np[~copied_np], 0.05, rtol=0.0, atol=1e-5)
    assert (carried_np[copied_np] >= 0.05 - 1e-5).all()
    face_index_np = provenance.face_index.numpy()
    if cap and mesh_name in CLOSED_MESHES:
        assert (face_index_np == -1).any()  # the cap's faces have no source
    else:
        assert (face_index_np >= 0).all()

    sliced_v, sliced_f, sliced = od.intersection.slice_mesh_with_plane(
        mesh_wp.points,
        mesh_wp.indices,
        wp.vec3(0.3, 0.2, 1.0),
        wp.vec3(*mesh_tm.centroid.tolist()),
        return_provenance=True,
    )
    assert sliced_f.size > 0
    assert_provenance_describes(sliced, mesh_wp.points, mesh_wp.indices, sliced_v, sliced_f)


def test_clip_mesh_with_field_through_a_saddle_vertex_reuses_it(device: str) -> None:
    """
    A saddle vertex within tolerance of the level set is reused exactly, not interpolated nearby.

    ``test_split_mesh_with_plane_through_a_vertex_inserts_nothing_there`` covers the *local
    extremum* case (a plane through the icosahedron's apex, whose whole ring is on one side), which
    ``classify_faces_for_split``'s ``SPLIT_CLASS_CUT_CORNER`` and this function's slice/clip path
    both handle safely without reaching the cut-triangle kernel at all. This is the other case that
    class exists for: a *saddle* on-plane vertex, whose ring straddles the level set, which used to
    land in ``SLICE_CLASS_CUT_TRI`` alongside a genuine two-crossing cut and get a new,
    near-duplicate vertex interpolated next to it instead of reusing it.
    """
    # One triangle: corner 0 sits within TOLERANCE_MERGE of the level set (but not exactly on it,
    # so a naive interpolation would land a hair's breadth away rather than exactly on it), corner
    # 1 is strictly kept, corner 2 is strictly dropped.
    vertices_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    faces_np = np.array([0, 1, 2], dtype=np.int32)
    values_np = np.array([0.5 * TOLERANCE_MERGE, 1.0, -1.0], dtype=np.float32)

    vertices_wp = wp.array(vertices_np, dtype=wp.vec3, device=device)
    faces_wp = wp.array(faces_np, dtype=wp.int32, device=device)
    values_wp = wp.array(values_np, dtype=wp.float32, device=device)

    new_v, new_f = od.intersection.clip_mesh_with_field(vertices_wp, faces_wp, values_wp, 0.0)
    positions_np = new_v.numpy()

    # Exactly one genuine crossing (corner 1 to corner 2) plus the reused on-plane corner: three
    # vertices, one triangle -- not four vertices from two independently-interpolated corners.
    assert len(positions_np) == 3
    assert new_f.size == 3
    assert np.any(np.all(positions_np == vertices_np[0], axis=1)), (
        "the on-plane vertex must be reused bit-exactly, not interpolated near it"
    )
    mesh_out = tm.Trimesh(positions_np, new_f.numpy().reshape(-1, 3), process=False)
    assert mesh_out.area_faces.min() > 0


def test_clip_mesh_with_field_section_is_the_marching_triangles_curve(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Round trip for the region/level-set pair: the clip's rim is the contour, edge for edge.

    [`marching_triangles`][ordito.intersection.marching_triangles] returns the level set and this
    returns the region on one side of it, so the boundary of the region has to *be* the level set.
    Compared as total length plus a two-sided point-set distance, because the clip's rim carries one
    vertex per crossing where the contour carries one per segment endpoint.

    The isovalue deliberately misses every vertex, asserted below. Four of the icosahedron's twelve
    sit at exactly the centroid's height, and a contour through a vertex is where the two functions
    legitimately differ: the contour reports a zero-length segment there (documented) while the clip
    has a single rim vertex, so the counts stop matching for a reason that is not a bug.
    """
    mesh_tm, mesh_wp = sphere_irregular
    isovalue = float(mesh_tm.centroid[2]) + 0.17
    field_np = mesh_tm.vertices[:, 2]
    assert np.abs(field_np - isovalue).min() > 1e-3, "the isovalue must miss every vertex"
    field_wp = wp.array(
        np.ascontiguousarray(field_np, dtype=np.float32), dtype=wp.float32, device=mesh_wp.device
    )

    curves, closed = od.intersection.marching_triangles(
        mesh_wp.points, mesh_wp.indices, field_wp, isovalue
    )
    assert len(curves) == 1
    contour_np = curves[0].numpy().astype(np.float64)

    clipped_v, clipped_f = od.intersection.clip_mesh_with_field(
        mesh_wp.points, mesh_wp.indices, field_wp, isovalue
    )
    welded_v, _unique, _inverse, welded_f = od.repair.remove_duplicated_vertices(
        clipped_v, clipped_f
    )
    rim_edges_np = od.boundary.boundary_edges(welded_v, welded_f).numpy()
    positions_np = welded_v.numpy().astype(np.float64)
    rim_np = positions_np[np.unique(rim_edges_np)]
    assert len(rim_np) == len(contour_np)
    assert hausdorff_two_sided(rim_np, contour_np) < 1e-5

    rim_segments_np = positions_np[rim_edges_np]
    rim_length = float(np.linalg.norm(rim_segments_np[:, 1] - rim_segments_np[:, 0], axis=1).sum())
    contour_length = _total_length([curve.numpy().astype(np.float64) for curve in curves], closed)
    assert np.isclose(rim_length, contour_length, rtol=1e-5)


def test_clip_mesh_with_field_accepts_a_float64_field(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """A ``float64`` field — what ``heat_geodesic`` returns — clips the same region as its cast."""
    mesh_tm, mesh_wp = sphere_irregular
    field_np = mesh_tm.vertices[:, 2] - mesh_tm.centroid[2]
    isovalue = 0.05
    clipped_64 = od.intersection.clip_mesh_with_field(
        mesh_wp.points,
        mesh_wp.indices,
        wp.array(np.ascontiguousarray(field_np), dtype=wp.float64, device=mesh_wp.device),
        isovalue,
    )
    clipped_32 = od.intersection.clip_mesh_with_field(
        mesh_wp.points,
        mesh_wp.indices,
        wp.array(
            np.ascontiguousarray(field_np, dtype=np.float32),
            dtype=wp.float32,
            device=mesh_wp.device,
        ),
        isovalue,
    )
    assert clipped_64[1].size > 0
    assert np.array_equal(clipped_64[1].numpy(), clipped_32[1].numpy())
    assert np.allclose(clipped_64[0].numpy(), clipped_32[0].numpy(), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# empty mesh is a no-op, across mesh_with_plane / slice_mesh_with_plane /
# split_mesh_with_plane / clip_mesh_with_field
# ---------------------------------------------------------------------------

# (name, callable, expected shapes) triples; each callable takes (vertices, faces) and returns
# the tuple of arrays the wrapper produces, paired with the exact shape each must have on an
# empty mesh -- kept per-function rather than normalized to "shape[0] == 0", since
# mesh_with_plane's line-segment array is 2D and the original test pinned both dimensions.
_INTERSECTION_EMPTY_MESH_CASES = [
    (
        "mesh_with_plane",
        lambda v, f: (
            od.intersection.mesh_with_plane(v, f, wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0)),
        ),
        ((0, 2),),
    ),
    (
        "slice_mesh_with_plane",
        lambda v, f: od.intersection.slice_mesh_with_plane(
            v, f, wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0)
        ),
        ((0,), (0,)),
    ),
    (
        "split_mesh_with_plane",
        lambda v, f: od.intersection.split_mesh_with_plane(
            v, f, wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0)
        ),
        ((0,), (0,), (0,)),
    ),
    (
        "clip_mesh_with_field",
        lambda v, f: od.intersection.clip_mesh_with_field(
            v, f, warp_empty(0, wp.float32, f.device)
        ),
        ((0,), (0,)),
    ),
]


@pytest.mark.parametrize(
    ("intersection_fn", "expected_shapes"),
    [case[1:] for case in _INTERSECTION_EMPTY_MESH_CASES],
    ids=[case[0] for case in _INTERSECTION_EMPTY_MESH_CASES],
)
def test_intersection_empty_mesh_is_a_noop(
    device: str,
    intersection_fn: Callable[[wp.array[wp.vec3], wp.array[wp.int32]], tuple[wp.array[Any], ...]],
    expected_shapes: tuple[tuple[int, ...], ...],
) -> None:
    """Not a library comparison: every operator returns an all-empty result on an empty mesh."""
    vertices_wp = warp_empty(0, wp.vec3, device)
    faces_wp = warp_empty(0, wp.int32, device)
    result = intersection_fn(vertices_wp, faces_wp)
    for got_wp, expected_shape in zip(result, expected_shapes, strict=True):
        assert got_wp.shape == expected_shape


def test_intersection_faceless_mesh_is_empty(device: str) -> None:
    """
    Not a library comparison: a mesh with vertices but no faces cuts and crosses nothing.

    The zero-vertex case is the test above; here the vertex buffer is not empty, so each operator
    must still return no segment, no face and (for the clips) no vertex, with the per-face arrays
    ``return_faces`` and ``split_faces_along_field`` owe empty too, and a second mesh against it
    crosses nowhere.
    """
    vertices_wp = wp.array(np.eye(3, dtype=np.float32), dtype=wp.vec3, device=device)
    faces_wp = warp_empty(0, wp.int32, device)
    values_wp = wp.array(np.array([-1.0, 1.0, 2.0], dtype=np.float32), device=device)
    normal, origin = wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0)
    segments_wp, segment_faces_wp = od.intersection.mesh_with_plane(
        vertices_wp, faces_wp, normal, origin, return_faces=True
    )
    assert (segments_wp.shape, segment_faces_wp.size) == ((0, 2), 0)
    for kept_vertices_wp, kept_faces_wp in (
        od.intersection.slice_mesh_with_plane(vertices_wp, faces_wp, normal, origin),
        od.intersection.clip_mesh_with_field(vertices_wp, faces_wp, values_wp, cap=True),
    ):
        assert (kept_vertices_wp.size, kept_faces_wp.size) == (0, 0)
    split_vertices_wp, split_faces_wp, positive_wp = od.intersection.split_faces_along_field(
        vertices_wp, faces_wp, values_wp
    )
    assert np.array_equal(split_vertices_wp.numpy(), vertices_wp.numpy())
    assert (split_faces_wp.size, positive_wp.size) == (0, 0)
    triangle_wp = wp.array(np.array([0, 1, 2], dtype=np.int32), device=device)
    crossing_wp = od.intersection.mesh_with_mesh(vertices_wp, triangle_wp, vertices_wp, faces_wp)
    assert crossing_wp.shape == (0, 2)


def _off_vertex_isovalue(mesh_tm: tm.Trimesh) -> float:
    """
    Pick a height strictly between two vertex heights, so no corner lies *on* the level set.

    A quantile of the data is often a data point, and an isovalue that coincides with a vertex is a
    different case with a different answer: ordito splits such a face into two triangles where VTK
    emits three, so the parity row would fail on a convention rather than on a defect.

    The midpoint of the **largest gap** rather than of an arbitrary neighbouring pair, because
    ``np.unique`` on a float64 height column separates values that differ at 1e-17 -- on the
    ``torus`` fixture a ring's heights are equal to within that, so a midpoint taken there lands
    back on a vertex and cuts nothing.
    """
    heights_np = np.unique(np.asarray(mesh_tm.vertices[:, 2], dtype=np.float64))
    widest = int(np.argmax(np.diff(heights_np)))
    return float(0.5 * (heights_np[widest] + heights_np[widest + 1]))


def _split_sides(
    mesh_wp: wp.Mesh, field_wp: wp.array[wp.float32], isovalue: float
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], tm.Trimesh, tm.Trimesh, tm.Trimesh]:
    """Split along the level set: the raw buffers, then the whole result and both sides."""
    vertices_wp, faces_wp, positive_wp = od.intersection.split_faces_along_field(
        mesh_wp.points, mesh_wp.indices, field_wp, isovalue
    )
    positive_np = positive_wp.numpy()
    negative_wp = wp.array(~positive_np, dtype=wp.bool, device=faces_wp.device)
    return (
        vertices_wp,
        faces_wp,
        warp_to_trimesh(vertices_wp, faces_wp),
        warp_to_trimesh(*od.selection.submesh_from_face_mask(vertices_wp, faces_wp, positive_wp)),
        warp_to_trimesh(*od.selection.submesh_from_face_mask(vertices_wp, faces_wp, negative_wp)),
    )


@pytest.mark.parity("split_faces_along_field", "pyvista")
@pytest.mark.parametrize("mesh_name", _SPLIT_MESHES)
def test_split_faces_along_field_matches_pyvista_clip_scalar_both(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B: equal after one named transform -- VTK returns its two halves *low side first*.

    ``clip_scalar(both=True)`` is the two-sided form of the filter the clip is already pinned
    against, and it returns a **tuple** ``(below, above)`` where this function's mask marks the
    ``>= isovalue`` side. So block 1 pairs with the mask and block 0 with its negation; taking the
    tuple in order compares each side against the other one, which on a symmetric mesh would still
    pass on area. Both orders are asserted here for that reason.

    At that pairing it is exact: face counts equal and areas equal to six decimals on all three
    fixtures. Areas rather than positions, because each side appends its crossing points in its own
    order -- the same reason the clip's own row uses a nearest-neighbour compare.

    VTK 9.7's clip emits a triangle cut with two corners kept as **one quad** (its linear-cell
    clip now reads ``vtkMarchingCellsClipCases``), where earlier releases and ordito emit two
    triangles, so the reference is ``triangulate()``-d before any count is compared.

    Not a library comparison, the second half: the properties that make the result *one* mesh. A
    reference agreeing on both sides' areas says nothing about whether they are joined. Four things
    say that, and none of them is visible in an area: the output is still **watertight** and
    edge-manifold, which needs the crossing vertices to be shared by the faces on both sides of
    every cut edge rather than duplicated per face; the total area is unchanged, so nothing was
    dropped or double-counted; the two sides' areas **sum** to it, so the mask is a partition and
    not two overlapping selections; and every input vertex is still at its own position and its own
    index, which is what lets a caller carry per-vertex data across. The per-face crossing is the
    failure this excludes, and it is the natural implementation: it gives the right areas, the
    right face counts and a **non**-watertight result, which is why
    ``clip_mesh_with_field(cap=True)`` has to merge its crossings before it can fill.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    isovalue = _off_vertex_isovalue(mesh_tm)
    # The row's precondition: no corner sits on the level set, so every cut is edge-to-edge.
    assert np.abs(np.asarray(mesh_tm.vertices[:, 2]) - isovalue).min() > 1e-4
    vertices_wp, faces_wp, whole_tm, positive_tm, negative_tm = _split_sides(
        mesh_wp, _height_field(mesh_tm, str(mesh_wp.device)), isovalue
    )

    mesh_pv = trimesh_to_pyvista(mesh_tm)
    mesh_pv.point_data["height"] = np.ascontiguousarray(mesh_tm.vertices[:, 2])
    below_pv, above_pv = mesh_pv.clip_scalar(scalars="height", value=isovalue, both=True)
    assert above_pv is not None
    assert below_pv is not None
    below_pv, above_pv = below_pv.triangulate(), above_pv.triangulate()

    # Non-vacuity: an isovalue outside the field's range would leave one side empty and every
    # comparison below trivially true. Note a clipped side can carry *more* cells than the whole
    # input, since cutting a face emits two or three, so the input's count is not an upper bound.
    assert above_pv.n_cells > 0
    assert below_pv.n_cells > 0
    assert len(positive_tm.faces) > 0
    assert len(negative_tm.faces) > 0

    assert len(positive_tm.faces) == above_pv.n_cells
    assert len(negative_tm.faces) == below_pv.n_cells
    assert np.isclose(positive_tm.area, above_pv.area, rtol=1e-5)
    assert np.isclose(negative_tm.area, below_pv.area, rtol=1e-5)
    # And the transform is load-bearing wherever the two sides differ in size, so the swapped
    # pairing fails rather than passing by accident. ``unit_box`` is exactly the case where it
    # cannot bite -- its widest height gap is the midplane, which halves it symmetrically into two
    # areas of 3.0 -- which is why the other two fixtures are in this row.
    if not np.isclose(positive_tm.area, negative_tm.area, rtol=1e-5):
        assert not np.isclose(positive_tm.area, below_pv.area, rtol=1e-5)

    assert faces_wp.size // 3 > len(mesh_tm.faces)  # non-vacuity: faces were cut
    assert od.validation.is_edge_manifold(faces_wp)
    assert whole_tm.is_watertight == mesh_tm.is_watertight
    assert np.isclose(whole_tm.area, mesh_tm.area, rtol=1e-5)
    assert np.isclose(positive_tm.area + negative_tm.area, mesh_tm.area, rtol=1e-5)
    n_vertices = mesh_wp.points.size
    assert vertices_wp.size > n_vertices
    assert np.array_equal(vertices_wp.numpy()[:n_vertices], mesh_wp.points.numpy())


def test_split_faces_along_field_degenerate_level_sets(
    torus_irregular: tuple[tm.Trimesh, wp.Mesh], sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Not a library comparison: the three level sets that cut nothing, each for a different reason.

    A level set that already **lies on mesh edges** cuts no face: on ``torus_irregular`` the field
    is ``0`` on the vertices separating those above the median height from the rest, ``+1`` above
    and ``-1`` below, so every face meets the level set at a vertex or along an edge, the surface
    comes back byte-identical and only the labels are new. An isovalue **outside the field's range**
    puts every face on one side. And a field with a vertex *exactly* at the isovalue exercises the
    two-triangle class: a face with one corner on the level set splits along the segment from that
    corner to the single opposite crossing, so it emits two triangles rather than three, and
    emitting three would leave a zero-area sliver.
    """
    torus_tm, torus_wp = torus_irregular
    above_np = torus_tm.vertices[:, 2] > np.median(torus_tm.vertices[:, 2])
    edges_np = torus_tm.edges_unique
    separating_np = np.zeros(above_np.shape[0], dtype=bool)
    crossing_np = above_np[edges_np[:, 0]] != above_np[edges_np[:, 1]]
    separating_np[edges_np[crossing_np][above_np[edges_np[crossing_np]]]] = True
    field_np = np.where(separating_np, 0.0, np.where(above_np, 1.0, -1.0)).astype(np.float32)
    assert separating_np.sum() > 0  # the level set really runs along edges
    field_wp = wp.array(field_np, dtype=wp.float32, device=torus_wp.device)
    vertices_wp, faces_wp, positive_wp = od.intersection.split_faces_along_field(
        torus_wp.points, torus_wp.indices, field_wp, 0.0
    )
    assert np.array_equal(faces_wp.numpy(), torus_wp.indices.numpy())
    assert np.array_equal(vertices_wp.numpy(), torus_wp.points.numpy())
    assert 0 < int(positive_wp.numpy().sum()) < faces_wp.size // 3

    sphere_tm, sphere_wp = sphere_irregular
    sphere_field_wp = _height_field(sphere_tm, str(sphere_wp.device))
    for isovalue in (float(sphere_tm.vertices[:, 2].max()) + 1.0, -10.0):
        _v, out_faces_wp, out_positive_wp = od.intersection.split_faces_along_field(
            sphere_wp.points, sphere_wp.indices, sphere_field_wp, isovalue
        )
        assert np.array_equal(out_faces_wp.numpy(), sphere_wp.indices.numpy())
        assert len(np.unique(out_positive_wp.numpy())) == 1

    # A vertex exactly on the level set: its incident faces take the two-triangle class, so the
    # face count grows by less than two per crossed face and no output triangle is degenerate.
    on_vertex = float(sphere_tm.vertices[17, 2])
    corner_v_wp, corner_f_wp, _ = od.intersection.split_faces_along_field(
        sphere_wp.points, sphere_wp.indices, sphere_field_wp, on_vertex
    )
    _normals_wp, areas_wp = od.triangles.face_normals_and_areas(corner_v_wp, corner_f_wp)
    areas_np = areas_wp.numpy()
    assert areas_np.min() > 0.0
    assert np.isclose(areas_np.sum(), sphere_tm.area, rtol=1e-5)
