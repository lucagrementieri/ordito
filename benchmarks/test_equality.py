"""
Benchmarks for ``ordito.equality``: equality of meshes, point sets, rows and partitions.

Every row compares a scan mesh with a renumbered, reordered and rotated copy of itself, built on
the host outside the timed callable, so each call does the whole comparison and answers ``True``.
The vertex comparisons need distinct points (two equal points tie in the nearest-point match and
fail the bijection), and the scans repeat some: dragon 2 100 positions, happy_buddha 128, lucy 2.
Both sides therefore take the scan's vertices with each repeat moved by a few ulps in ``x``,
which keeps every vertex and face; merging them instead would collapse up to 242 faces.
``canonical_faces`` is a counting sort of the face rows; ``faces_equal`` sorts nothing: one side's
rows are bucketed by their first corner and the other's each claim an equal one there;
``meshes_allclose`` adds a nearest-vertex query and the bijection check before that.
``triangles_allclose`` is a nearest-centroid query and a corner check.

Ordito only: no reference library compares meshes up to numbering. The tests' NumPy oracle (a
per-row rotation and a ``lexsort``) is not a mesh library.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import ordito as od
import ordito.typing as odt
from conftest import BenchCase

_Mesh = tuple[wp.array[wp.vec3], wp.array[wp.int32]]
_shuffled_cache: dict[tuple[str, str], tuple[wp.array[wp.vec3], _Mesh]] = {}


def _shuffled(bench_case: BenchCase) -> tuple[wp.array[wp.vec3], _Mesh]:
    """
    Return the case's distinct vertices and a copy of the mesh over them, shuffled on the host.

    The copy is renumbered, its faces reordered and rotated; both share the distinct positions.
    """
    assert bench_case.device is not None
    key = (bench_case.mesh_name, str(bench_case.device))
    if key not in _shuffled_cache:
        rng = np.random.default_rng(0)
        vertices_np, faces_np = _distinct_points(bench_case.vertices_np), bench_case.faces_np
        order_np = rng.permutation(len(vertices_np))
        faces_np = np.argsort(order_np)[faces_np][rng.permutation(len(faces_np))]
        roll_np = rng.integers(0, 3, len(faces_np))
        faces_np = np.take_along_axis(faces_np, (roll_np[:, None] + np.arange(3)) % 3, axis=1)
        _shuffled_cache[key] = (
            wp.array(vertices_np, dtype=wp.vec3, device=bench_case.device),
            (
                wp.array(vertices_np[order_np], dtype=wp.vec3, device=bench_case.device),
                wp.array(
                    faces_np.ravel().astype(np.int32), dtype=wp.int32, device=bench_case.device
                ),
            ),
        )
    return _shuffled_cache[key]


def _distinct_points(points_np: np.ndarray) -> np.ndarray:
    """Return ``float32`` points, each repeated position moved up an ulp in ``x`` until distinct."""
    points_np = points_np.astype(np.float32)
    while True:
        _unique, first = np.unique(points_np, axis=0, return_index=True)
        repeats = np.setdiff1d(np.arange(len(points_np)), first)
        if repeats.size == 0:
            return points_np
        points_np[repeats, 0] = np.nextafter(points_np[repeats, 0], np.float32(np.inf))


@pytest.mark.benchmark(group="meshes_allclose")
@pytest.mark.benchlibs("ordito")
def test_meshes_allclose(bench_case: BenchCase) -> None:
    """
    The whole comparison: a nearest-vertex query, the bijection check and the faces' claims.

    Both sides take the distinct vertices, which the nearest-neighbour match needs.
    """
    vertices_ref, (vertices_wp, faces_wp) = _shuffled(bench_case)
    faces_ref = bench_case.faces_wp
    equal = bench_case.run(
        lambda: od.equality.meshes_allclose(vertices_ref, faces_ref, vertices_wp, faces_wp)
    )
    assert equal


_soup_cache: dict[tuple[str, str], _Mesh] = {}


@pytest.mark.benchmark(group="triangles_allclose")
@pytest.mark.benchlibs("ordito")
def test_triangles_allclose(bench_case: BenchCase) -> None:
    """
    The scan mesh against its triangle soup: two centroid passes, a nearest-centroid query, a check.

    The soup gives every face its own three vertices, faces reordered and rotated, built on the
    host. The scan's own vertices are compared as they are, repeats included: no vertex is matched.
    """
    assert bench_case.device is not None
    key = (bench_case.mesh_name, str(bench_case.device))
    if key not in _soup_cache:
        rng = np.random.default_rng(3)
        faces_np = bench_case.faces_np[rng.permutation(bench_case.n_faces)]
        roll_np = rng.integers(0, 3, len(faces_np))
        faces_np = np.take_along_axis(faces_np, (roll_np[:, None] + np.arange(3)) % 3, axis=1)
        corners_np = bench_case.vertices_np[faces_np].reshape(-1, 3)
        _soup_cache[key] = (
            wp.array(corners_np, dtype=wp.vec3, device=bench_case.device),
            wp.array(np.arange(len(corners_np), dtype=np.int32), device=bench_case.device),
        )
    soup_vertices, soup_faces = _soup_cache[key]
    vertices_ref, faces_ref = bench_case.vertices_wp, bench_case.faces_wp
    equal = bench_case.run(
        lambda: od.equality.triangles_allclose(vertices_ref, faces_ref, soup_vertices, soup_faces)
    )
    assert equal


@pytest.mark.benchmark(group="faces_equal")
@pytest.mark.benchlibs("ordito")
def test_faces_equal(bench_case: BenchCase) -> None:
    """One side's faces bucketed and the other's claiming them there, the bound passed in."""
    assert bench_case.device is not None
    rng = np.random.default_rng(1)
    faces_np = bench_case.faces_np[rng.permutation(bench_case.n_faces)]
    roll_np = rng.integers(0, 3, len(faces_np))
    faces_np = np.take_along_axis(faces_np, (roll_np[:, None] + np.arange(3)) % 3, axis=1)
    reordered = wp.array(
        faces_np.ravel().astype(np.int32), dtype=wp.int32, device=bench_case.device
    )
    faces_ref = bench_case.faces_wp
    n_vertices = bench_case.n_vertices
    equal = bench_case.run(
        lambda: od.equality.faces_equal(faces_ref, reordered, n_vertices=n_vertices)
    )
    assert equal


@pytest.mark.benchmark(group="canonical_faces")
@pytest.mark.benchlibs("ordito")
def test_canonical_faces(bench_case: BenchCase) -> None:
    """One counting sort of the rotated face rows, with the bound passed in."""
    _vertices_ref, (_vertices_wp, faces_wp) = _shuffled(bench_case)
    n_vertices = bench_case.n_vertices
    canonical = bench_case.run(lambda: od.equality.canonical_faces(faces_wp, n_vertices=n_vertices))
    assert canonical.size == faces_wp.size


@pytest.mark.benchmark(group="points_allclose")
@pytest.mark.benchlibs("ordito")
def test_points_allclose(bench_case: BenchCase) -> None:
    """The vertex half of ``meshes_allclose``: the nearest-point query and the bijection check."""
    vertices_ref, (vertices_wp, _faces_wp) = _shuffled(bench_case)
    equal = bench_case.run(lambda: od.equality.points_allclose(vertices_ref, vertices_wp))
    assert equal


_edge_rows_cache: dict[tuple[str, str], tuple[odt.Array2dInt32, odt.Array2dInt32]] = {}


def _edge_rows(bench_case: BenchCase) -> tuple[odt.Array2dInt32, odt.Array2dInt32]:
    """Return the ``(3 * n_faces, 2)`` directed face edges and a row-shuffled copy, host-built."""
    assert bench_case.device is not None
    key = (bench_case.mesh_name, str(bench_case.device))
    if key not in _edge_rows_cache:
        edges_np = bench_case.faces_np[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).astype(np.int32)
        shuffled_np = edges_np[np.random.default_rng(2).permutation(len(edges_np))]
        edges, shuffled = (
            odt.as_array2d(
                wp.array(np.ascontiguousarray(rows_np), dtype=wp.int32, device=bench_case.device),
                wp.int32,
            )
            for rows_np in (edges_np, shuffled_np)
        )
        _edge_rows_cache[key] = (edges, shuffled)
    return _edge_rows_cache[key]


@pytest.mark.benchmark(group="rows_equal")
@pytest.mark.benchlibs("ordito")
def test_rows_equal(bench_case: BenchCase) -> None:
    """The directed face edges against a row-shuffled copy, whose claims land at random."""
    edges, shuffled = _edge_rows(bench_case)
    equal = bench_case.run(lambda: od.equality.rows_equal(edges, shuffled))
    assert equal


@pytest.mark.benchmark(group="partitions_equal")
@pytest.mark.benchlibs("ordito")
def test_partitions_equal(bench_case: BenchCase) -> None:
    """
    Each face's smallest corner as its label, against the same labels renamed by a permutation.

    Two passes over the items through a table of the labels, and one readback.
    """
    assert bench_case.device is not None
    rng = np.random.default_rng(3)
    labels_np = bench_case.faces_np.min(axis=1).astype(np.int32)
    renamed_np = rng.permutation(bench_case.n_vertices).astype(np.int32)[labels_np]
    labels = wp.array(labels_np, dtype=wp.int32, device=bench_case.device)
    renamed = wp.array(renamed_np, dtype=wp.int32, device=bench_case.device)
    equal = bench_case.run(lambda: od.equality.partitions_equal(labels, renamed))
    assert equal
