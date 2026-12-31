"""
Regression tests for ``ordito.neighbors`` ball / k-nearest query APIs.

Against SciPy ``KDTree`` (BVH and HashGrid backends), and ``igl.knn`` as a second exact k-NN.
"""

from __future__ import annotations

import heapq
import math
import warnings
from collections import deque
from collections.abc import Callable
from functools import partial
from typing import Any, Literal, cast

import igl
import numpy as np
import open3d as o3d
import pytest
import pytorch3d.ops as p3d_ops
import trimesh as tm
import warp as wp
from meshlib import mrmeshpy as mm
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra
from scipy.spatial import KDTree

import ordito as od
import ordito.typing as odt
from ordito import _common, _launch
from ordito.kernels import neighbors as kernel_neighbors
from ordito.kernels.algorithms import bfs as kernel_bfs
from ordito.kernels.algorithms import box_runs as kernel_box_runs
from ordito.kernels.algorithms.bfs import CERTIFIED_ENTRIES, CERTIFIED_VERTICES
from tests.conversions import (
    meshlib_indices_to_numpy,
    meshlib_scalars_to_numpy,
    numpy_to_meshlib_bitset,
    numpy_to_meshlib_coords,
    numpy_to_warp,
    points_to_meshlib,
    points_to_open3d,
    points_to_torch,
    points_to_warp,
    trimesh_to_meshlib,
    warp_empty,
)


def test_hashgrid_from_points_sizes_its_default_grid_from_the_point_count(device: str) -> None:
    """
    Not a library comparison for the resolution, which no reference has; Class A for the answer.

    ``grid_bins=None`` keeps 128 bins up to ``128 ** 3 / 2`` points and grows past it (the next
    multiple of 32 whose cube holds two bins a point), while an explicit resolution is honoured
    as given. The resolution is read off Warp's own ``HashGrid`` dimensions. The answer must not
    depend on it: a three-bin grid folds every cell of the cloud onto 27 buckets, and its ball
    counts still equal ``KDTree``'s and the default grid's.
    """
    at_threshold = od.neighbors.hashgrid_from_points(
        points_to_warp(np.zeros((128**3 // 2, 3), np.float32), device), 1.0
    )
    past_threshold = od.neighbors.hashgrid_from_points(
        points_to_warp(np.zeros((128**3 // 2 + 1, 3), np.float32), device), 1.0
    )
    assert (at_threshold._dim_x, at_threshold._dim_y, at_threshold._dim_z) == (128, 128, 128)  # pyright: ignore[reportPrivateUsage]
    assert (past_threshold._dim_x, past_threshold._dim_y, past_threshold._dim_z) == (160,) * 3  # pyright: ignore[reportPrivateUsage]

    rng = np.random.default_rng(11)
    points = rng.random((2_000, 3), dtype=np.float32) * 4.0
    radius = 0.3
    counts_kd = KDTree(points).query_ball_point(points, radius, return_length=True)
    assert np.ptp(counts_kd) > 0
    points_wp = points_to_warp(points, device)
    for grid_bins in (None, 3):
        grid = od.neighbors.hashgrid_from_points(points_wp, radius, grid_bins)
        assert grid._dim_x == (128 if grid_bins is None else grid_bins)  # pyright: ignore[reportPrivateUsage]
        counts_wp = od.neighbors.query_ball_count(points_wp, points_wp, radius, grid_bins=grid_bins)
        assert np.array_equal(counts_wp.numpy(), counts_kd)


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parity("query_ball_bvh", "scipy")
@pytest.mark.parity("query_ball_hashgrid", "scipy")
@pytest.mark.parity("query_ball", "scipy")
def test_query_ball_batch(device: str, backend: Literal["bvh", "hashgrid"]):
    """
    Class B: per-query neighbour lists against ``KDTree.query_ball_point``, sorted by distance.

    scipy returns each list unordered, so the named transform sorts it by distance to match
    ``return_sorted=True``; the ``return_sorted=False`` call is then compared against ordito's
    own sorted answer, since only the *set* is defined there. Both backends, three queries.
    """
    rng = np.random.default_rng(1)
    points = rng.random((50, 3), dtype=np.float32) * 3.0
    kdtree = KDTree(points)
    queries = points[[10, 20, 30]].copy()
    radius = 0.5

    query_indices_np = [
        np.asarray(indices)
        for indices in kdtree.query_ball_point(queries, radius, return_sorted=False)
    ]
    query_distances_np = [
        np.linalg.norm(points[indices] - query, axis=1)
        for indices, query in zip(query_indices_np, queries, strict=False)
    ]
    orders = [np.argsort(distances) for distances in query_distances_np]
    query_indices_np = [
        indices[order] for indices, order in zip(query_indices_np, orders, strict=False)
    ]
    query_distances_np = [
        distances[order] for distances, order in zip(query_distances_np, orders, strict=False)
    ]

    points_wp = points_to_warp(points, device)
    query_wp = points_to_warp(queries, device)
    query_ball = partial(od.neighbors.query_ball, backend=backend)

    query_indices_wp, query_distances_wp = query_ball(
        points_wp, query_wp, radius, return_sorted=True
    )

    for single_query_indices_wp, single_query_indices_np in zip(
        query_indices_wp, query_indices_np, strict=False
    ):
        assert np.array_equal(single_query_indices_wp.numpy(), single_query_indices_np)
    for single_query_distances_wp, single_query_distances_np in zip(
        query_distances_wp, query_distances_np, strict=False
    ):
        assert np.allclose(
            single_query_distances_wp.numpy(), single_query_distances_np, rtol=1e-5, atol=1e-5
        )

    query_indices_unsorted_wp, query_distances_unsorted_wp = query_ball(
        points_wp, query_wp, radius, return_sorted=False
    )
    for single_query_indices_unsorted_wp, single_query_indices_wp in zip(
        query_indices_unsorted_wp, query_indices_wp, strict=False
    ):
        assert np.array_equal(
            np.sort(single_query_indices_unsorted_wp.numpy()),
            np.sort(single_query_indices_wp.numpy()),
        )
    for single_query_distances_unsorted_wp, single_query_distances_wp in zip(
        query_distances_unsorted_wp, query_distances_wp, strict=False
    ):
        assert np.allclose(
            np.sort(single_query_distances_unsorted_wp.numpy()),
            np.sort(single_query_distances_wp.numpy()),
            rtol=1e-5,
            atol=1e-5,
        )


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parity("query_ball_count", "scipy")
def test_query_ball_count_matches_scipy_and_the_list_form(
    device: str, backend: Literal["bvh", "hashgrid"]
) -> None:
    """
    Class A: the per-query counts equal ``KDTree.query_ball_point`` lengths, on both backends.

    Also cross-checked against the ``with_offsets`` form of the same query, since the count is
    exactly what that function's offsets differ by -- a count kernel that disagreed with the
    gather it sizes is the failure worth catching. Measured counts on this cloud: 2, 3, 3, 10, 7,
    so no query is empty and none holds the whole cloud.
    """
    rng = np.random.default_rng(1)
    points_np = rng.random((200, 3), dtype=np.float32) * 3.0
    queries_np = points_np[[10, 20, 30, 55, 120]].copy()
    radius = 0.5

    points_wp = points_to_warp(points_np, device)
    queries_wp = points_to_warp(queries_np, device)
    query_ball_count = partial(od.neighbors.query_ball_count, backend=backend)
    query_ball_with_offsets = partial(od.neighbors.query_ball_with_offsets, backend=backend)

    counts_wp = query_ball_count(points_wp, queries_wp, radius)
    counts_np = np.array(
        [
            len(indices)
            for indices in cast(
                "list[list[int]]", KDTree(points_np).query_ball_point(queries_np, radius)
            )
        ],
        dtype=np.int32,
    )

    assert counts_np.min() > 0
    assert counts_np.max() < points_np.shape[0]
    assert np.array_equal(counts_wp.numpy(), counts_np)

    indices_wp, _distances_wp, offsets_wp = query_ball_with_offsets(points_wp, queries_wp, radius)
    assert np.array_equal(np.diff(offsets_wp.numpy()), counts_np)
    assert indices_wp.size == int(counts_np.sum())


def test_query_ball_count_and_offsets_on_their_degenerate_forms(device: str) -> None:
    """
    Class A against ``scipy.spatial.KDTree.query_ball_point`` (``od.equality.rows_equal``).

    A bare ``wp.vec3`` query to ``query_ball_with_offsets`` is one row whose index set must equal
    SciPy's ball up to order, with offsets ``[0, count]``. Against an empty cloud every
    query's count is ``0`` (SciPy's empty tree answers empty balls too).
    """
    rng = np.random.default_rng(5)
    points_np = rng.random((200, 3), dtype=np.float32)
    query_np = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    radius = 0.2
    ball_np = np.sort(KDTree(points_np).query_ball_point(query_np, radius))
    assert ball_np.size > 1

    points_wp = points_to_warp(points_np, device)
    indices_wp, distances_wp, offsets_wp = od.neighbors.query_ball_with_offsets(
        points_wp, wp.vec3(*query_np.tolist()), radius
    )
    ball_wp = wp.array(ball_np.astype(np.int32).reshape(-1, 1), dtype=wp.int32, device=device)
    assert od.equality.rows_equal(
        odt.as_array2d(indices_wp.reshape((-1, 1)), wp.int32), odt.as_array2d(ball_wp, wp.int32)
    )
    assert offsets_wp.numpy().tolist() == [0, ball_np.size]
    expected_np = np.linalg.norm(points_np[indices_wp.numpy()] - query_np, axis=1)
    assert np.allclose(distances_wp.numpy(), expected_np, rtol=1e-5, atol=1e-5)

    queries_wp = points_to_warp(points_np[:7], device)
    counts_wp = od.neighbors.query_ball_count(warp_empty(0, wp.vec3, device), queries_wp, radius)
    assert np.array_equal(counts_wp.numpy(), np.zeros(7, dtype=np.int32))


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parametrize("term", ["values", "directions"])
@pytest.mark.parity("query_ball_sum", "scipy")
def test_query_ball_sum_matches_scipy_balls_summed(
    device: str, backend: Literal["bvh", "hashgrid"], term: str
) -> None:
    """
    Class A: counts equal ``KDTree.query_ball_point``'s lengths and sums its balls' terms.

    The reference sums the same term over SciPy's index lists in ``float64``: a value per point,
    or each neighbor's offset along a per-query direction of length 0.5 to 2 (not unit, so a
    wrapper normalizing it would fail). The cloud is a scrambled unit-cube sample, the queries are
    40 of its points (each counting itself) and 40 off them. Measured counts 1 to 15, sums spread
    over several units, so no ball is empty everywhere and no sum is constant.
    """
    rng = np.random.default_rng(31)
    points_np = rng.random((600, 3), dtype=np.float32) * 3.0
    queries_np = np.concatenate(
        [points_np[rng.choice(600, 40, replace=False)], rng.random((40, 3), np.float32) * 3.0]
    )
    radius = 0.4
    balls = cast("list[list[int]]", KDTree(points_np).query_ball_point(queries_np, radius))
    counts_np = np.array([len(ball) for ball in balls], dtype=np.int32)
    values_np = rng.normal(size=600).astype(np.float32)
    directions_np = rng.normal(size=(80, 3)).astype(np.float32)
    directions_np *= (rng.uniform(0.5, 2.0, 80) / np.linalg.norm(directions_np, axis=1))[:, None]
    if term == "values":
        sums_np = np.array([values_np[ball].astype(np.float64).sum() for ball in balls])
    else:
        sums_np = np.array(
            [
                ((points_np[ball] - queries_np[k]).astype(np.float64) @ directions_np[k]).sum()
                for k, ball in enumerate(balls)
            ]
        )
    assert counts_np.min() > 0
    assert np.ptp(sums_np) > 1.0

    points_wp = points_to_warp(points_np, device)
    queries_wp = points_to_warp(queries_np, device)
    if term == "values":
        sums_wp, counts_wp = od.neighbors.query_ball_sum(
            points_wp,
            queries_wp,
            radius,
            wp.array(values_np, dtype=wp.float32, device=device),
            backend=backend,
        )
    else:
        sums_wp, counts_wp = od.neighbors.query_ball_sum(
            points_wp,
            queries_wp,
            radius,
            directions=points_to_warp(directions_np, device),
            backend=backend,
        )
    assert np.array_equal(counts_wp.numpy(), counts_np)
    assert np.allclose(sums_wp.numpy(), sums_np, rtol=1e-5, atol=1e-5)


def test_query_ball_sum_on_its_degenerate_forms_and_guards(device: str) -> None:
    """
    Not a library comparison: the empty forms and the argument checks, which SciPy has no analog of.

    An empty cloud gives every query a zero sum and count, no queries give empty outputs, and a
    call must pass exactly one term whose length matches what it is indexed by (a short ``values``
    or ``directions`` would be read out of bounds).
    """
    rng = np.random.default_rng(32)
    points_wp = points_to_warp(rng.random((50, 3)), device)
    values_wp = wp.array(rng.random(50), dtype=wp.float32, device=device)
    queries_wp = points_to_warp(rng.random((7, 3)), device)

    sums_wp, counts_wp = od.neighbors.query_ball_sum(
        warp_empty(0, wp.vec3, device), queries_wp, 0.3, warp_empty(0, wp.float32, device)
    )
    assert np.array_equal(sums_wp.numpy(), np.zeros(7, np.float32))
    assert np.array_equal(counts_wp.numpy(), np.zeros(7, np.int32))
    sums_wp, counts_wp = od.neighbors.query_ball_sum(
        points_wp, warp_empty(0, wp.vec3, device), 0.3, values_wp
    )
    assert sums_wp.size == counts_wp.size == 0

    with pytest.raises(ValueError, match="exactly one of values and directions"):
        od.neighbors.query_ball_sum(points_wp, queries_wp, 0.3)
    with pytest.raises(ValueError, match="exactly one of values and directions"):
        od.neighbors.query_ball_sum(points_wp, queries_wp, 0.3, values_wp, directions=queries_wp)
    with pytest.raises(ValueError, match="one entry per point"):
        od.neighbors.query_ball_sum(
            points_wp, queries_wp, 0.3, wp.array(rng.random(40), dtype=wp.float32, device=device)
        )
    with pytest.raises(ValueError, match="one entry per query"):
        od.neighbors.query_ball_sum(points_wp, queries_wp, 0.3, directions=points_wp)


@pytest.mark.parametrize("copy", [False, True])
def test_query_ball_is_its_packed_form_split(device: str, copy: bool) -> None:
    """
    Ordito against ordito: the list form equals ``query_ball_with_offsets`` split per query.

    The packed form carries the scipy oracle (``test_query_ball_*``); this pins the list to it, and
    ``copy`` to views of the packed buffers or to independent storage.
    """
    rng = np.random.default_rng(12)
    points_wp = points_to_warp(rng.random((300, 3)).astype(np.float32), device)
    queries_wp = points_to_warp(rng.random((25, 3)).astype(np.float32), device)
    radius = 0.2

    indices_wp, distances_wp = od.neighbors.query_ball(points_wp, queries_wp, radius, copy=copy)
    flat_wp, flat_distances_wp, offsets_wp = od.neighbors.query_ball_with_offsets(
        points_wp, queries_wp, radius
    )
    bounds_np = offsets_wp.numpy()
    assert len(indices_wp) == len(distances_wp) == bounds_np.size - 1 == 25
    assert int(bounds_np[-1]) > 25  # non-vacuous: most queries find neighbours
    for query, (index_wp, distance_wp) in enumerate(zip(indices_wp, distances_wp, strict=True)):
        begin, end = int(bounds_np[query]), int(bounds_np[query + 1])
        assert np.array_equal(index_wp.numpy(), flat_wp.numpy()[begin:end])
        assert np.array_equal(distance_wp.numpy(), flat_distances_wp.numpy()[begin:end])
        assert (index_wp._ref is None) == copy  # pyright: ignore[reportPrivateUsage]


def test_query_bvh_ball_matches_a_brute_force_ball_overlap(device: str) -> None:
    """
    Class A: the broad-phase hits are exactly the boxes the ball of ``radius`` reaches.

    Not a library comparison for the *shape*: no reference binds a broad-phase ball query over
    arbitrary bounds, so the oracle is the exact point-to-AABB squared distance
    ``sum(max(lower - q, q - upper, 0)**2) <= radius**2``, which is what
    ``wp.bvh_query_sphere``'s node test computes.

    The assert that matters is the *strict* containment against the cube query on the same bounds
    and the same radius: the ball's hits must be a proper subset, or this function is returning the
    cube's answer under a ball's name -- which is precisely how a query that silently ignored the
    radius would pass an exactness check against itself.
    """
    rng = np.random.default_rng(4)
    lower_np = (rng.random((40, 3)) * 2.0).astype(np.float32)
    upper_np = (lower_np + rng.random((40, 3)) * 0.3).astype(np.float32)
    queries_np = (rng.random((6, 3)) * 2.0).astype(np.float32)
    radius = 0.25
    n_queries = queries_np.shape[0]

    bvh = od.neighbors.bvh_from_bounds(
        points_to_warp(lower_np, device), points_to_warp(upper_np, device)
    )
    queries_wp = points_to_warp(queries_np, device)
    indices_wp, offsets_wp = od.neighbors.query_bvh_ball(bvh, queries_wp, radius)
    indices_np = indices_wp.numpy()
    bounds_np = offsets_wp.numpy()

    assert bounds_np.shape == (n_queries + 1,)
    assert indices_np.size > 0
    assert int(bounds_np[-1]) == indices_np.size

    n_matched = 0
    for query_index, query_np in enumerate(queries_np):
        gap_np = np.maximum(np.maximum(lower_np - query_np, query_np - upper_np), 0.0)
        within_np = np.flatnonzero((gap_np * gap_np).sum(axis=1) <= radius * radius)
        hits_np = indices_np[bounds_np[query_index] : bounds_np[query_index + 1]]
        assert np.array_equal(np.sort(hits_np), within_np)
        n_matched += within_np.size > 0
    assert n_matched >= 3

    # The ball is strictly inside the cube of the same half extent, so its hits must be a proper
    # subset of what ``query_bvh_box`` returns for that cube -- a query ignoring the radius would
    # return the cube's answer and still pass the exactness check above, since it would then be
    # compared against a cube oracle it happens to match.
    cube_lower_wp = points_to_warp(queries_np - radius, device)
    cube_upper_wp = points_to_warp(queries_np + radius, device)
    cube_indices_wp, _cube_offsets_wp = od.neighbors.query_bvh_box(
        bvh, cube_lower_wp, cube_upper_wp
    )
    assert int(indices_np.size) < cube_indices_wp.size


@pytest.mark.parity("query_bvh_box", "open3d")
def test_query_bvh_box_matches_exact_containment(device: str) -> None:
    """
    Class A: on a point BVH the hits are exactly the points inside each query box.

    A degenerate leaf bound intersects the query box iff the point is in it, so there is no
    broad-phase superset here and the comparison is an equality against two independent exact
    answers: NumPy's ``lower <= p <= upper`` and open3d's
    ``AxisAlignedBoundingBox.get_point_indices_within_bounding_box``. Both share Warp's
    **inclusive** convention, which is the one thing a caller can get wrong here -- measured on Warp
    1.20 and open3d 0.20, a point exactly on a face is inside the box for both -- so the last case
    below constructs one point on the lower face and one on the upper face rather than trusting
    random data to land there.

    Also pins the total-terminated offsets shape the ball sibling's test pins.
    """
    rng = np.random.default_rng(11)
    points_np = rng.random((400, 3)).astype(np.float32)
    centers_np = rng.random((12, 3)).astype(np.float32)
    lower_np = np.ascontiguousarray(centers_np - 0.12, dtype=np.float32)
    upper_np = np.ascontiguousarray(centers_np + 0.18, dtype=np.float32)
    n_queries = centers_np.shape[0]

    points_wp = points_to_warp(points_np, device)
    bvh = od.neighbors.bvh_from_points(points_wp)
    indices_wp, offsets_wp = od.neighbors.query_bvh_box(
        bvh, points_to_warp(lower_np, device), points_to_warp(upper_np, device)
    )
    indices_np = indices_wp.numpy()
    offsets_np = offsets_wp.numpy()
    assert offsets_np.shape == (n_queries + 1,)
    assert int(offsets_np[-1]) == indices_np.size

    cloud_o3d = points_to_open3d(points_np.astype(np.float64))
    n_nonempty = 0
    for query_index in range(n_queries):
        box_lower_np, box_upper_np = lower_np[query_index], upper_np[query_index]
        inside_np = np.flatnonzero(
            np.all((points_np >= box_lower_np) & (points_np <= box_upper_np), axis=1)
        )
        hits_np = np.sort(indices_np[offsets_np[query_index] : offsets_np[query_index + 1]])
        assert np.array_equal(hits_np, inside_np)

        box_o3d = o3d.geometry.AxisAlignedBoundingBox(
            box_lower_np.astype(np.float64), box_upper_np.astype(np.float64)
        )
        assert np.array_equal(
            np.sort(np.asarray(box_o3d.get_point_indices_within_bounding_box(cloud_o3d.points))),
            inside_np,
        )

        n_nonempty += inside_np.size > 0
    # 9 of the 12 boxes hold at least one point here; a run where none did would pass vacuously.
    assert n_nonempty >= 9

    # Inclusive on both faces, and an inverted box selects nothing.
    face_np = np.array([[0.0, 0.5, 0.5], [1.0, 0.5, 0.5], [0.5, 0.5, 0.5]], dtype=np.float32)
    face_bvh = od.neighbors.bvh_from_points(points_to_warp(face_np, device))
    face_indices_wp, face_offsets_wp = od.neighbors.query_bvh_box(
        face_bvh,
        wp.array(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], np.float32), wp.vec3, device=device),
        wp.array(np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], np.float32), wp.vec3, device=device),
    )
    assert np.array_equal(np.sort(face_indices_wp.numpy()), np.array([0, 1, 2]))
    assert np.array_equal(face_offsets_wp.numpy(), np.array([0, 3, 3]))


@pytest.mark.parity(
    "query_bvh_box",
    "meshlib",
    benchmarked=False,
    reason="findPointsInBox reports every hit through a Python callback, so a timed row would "
    "price the interpreter rather than the search; it is exact as a correctness oracle, and open3d "
    "carries the timed row for this group instead.",
)
def test_query_bvh_box_matches_meshlib(device: str) -> None:
    """
    Class A: the same hit set as ``findPointsInBox``, which is the third exact box query.

    Separate from the open3d comparison because meshlib's is the one that cannot be benchmarked --
    it reports each hit through a ``func_void_from_Id_VertTag_Vector3_float`` callback, so a timed
    row would measure the interpreter. As a correctness oracle it is exact, and it agrees on the
    inclusive-face convention: the second box below has a point on each of its faces.
    """
    rng = np.random.default_rng(17)
    points_np = rng.random((200, 3)).astype(np.float32)
    lower_np = np.array([[0.2, 0.2, 0.2], [0.0, 0.0, 0.0]], dtype=np.float32)
    upper_np = np.array([[0.6, 0.7, 0.55], [1.0, 1.0, 1.0]], dtype=np.float32)

    bvh = od.neighbors.bvh_from_points(points_to_warp(points_np, device))
    indices_wp, offsets_wp = od.neighbors.query_bvh_box(
        bvh, points_to_warp(lower_np, device), points_to_warp(upper_np, device)
    )
    indices_np, offsets_np = indices_wp.numpy(), offsets_wp.numpy()

    def collect_into(sink: list[int]) -> Callable[[int, object], None]:
        """Each hit arrives as ``(VertId, Vector3f)``, so the sink cannot be ``list.append``."""
        return lambda vertex_id, _position: sink.append(int(vertex_id))

    cloud_ml = points_to_meshlib(points_np)
    for query_index in range(lower_np.shape[0]):
        hits_ml: list[int] = []
        mm.findPointsInBox(
            cloud_ml,
            mm.Box3f(
                mm.Vector3f(*lower_np[query_index].tolist()),
                mm.Vector3f(*upper_np[query_index].tolist()),
            ),
            cast("mm.func_void_from_Id_VertTag_Vector3_float", collect_into(hits_ml)),
        )
        hits_wp = indices_np[offsets_np[query_index] : offsets_np[query_index + 1]]
        assert np.array_equal(np.sort(np.asarray(hits_ml, dtype=np.int32)), np.sort(hits_wp))
    # The second box holds the whole cloud, so neither side's answer is empty.
    assert int(offsets_np[-1]) - int(offsets_np[-2]) == points_np.shape[0]


def test_query_bvh_ball_and_box_degenerate_inputs(device: str) -> None:
    """
    An empty query set and a query that hits nothing, for both BVH queries; mismatched box corners.

    Not a library comparison: these are the wrappers' own early returns and the box query's one
    guard. The offsets shape has to match the general path in both early returns, since a caller
    reading the trailing total would otherwise index past the end.
    """
    points_wp = wp.array(
        np.zeros((4, 3), dtype=np.float32) + np.array([0.0, 0.0, 0.0]), dtype=wp.vec3, device=device
    )
    bvh = od.neighbors.bvh_from_points(points_wp)
    empty_wp = warp_empty(0, wp.vec3, device)

    indices_wp, offsets_wp = od.neighbors.query_bvh_box(bvh, empty_wp, empty_wp)
    assert indices_wp.shape == (0,)
    assert np.array_equal(offsets_wp.numpy(), np.zeros(1, np.int32))

    far_lower_wp = wp.array(np.full((1, 3), 99.0, np.float32), dtype=wp.vec3, device=device)
    far_upper_wp = wp.array(np.full((1, 3), 100.0, np.float32), dtype=wp.vec3, device=device)
    miss_indices_wp, miss_offsets_wp = od.neighbors.query_bvh_box(bvh, far_lower_wp, far_upper_wp)
    assert miss_indices_wp.shape == (0,)
    assert np.array_equal(miss_offsets_wp.numpy(), np.zeros(2, np.int32))

    with pytest.raises(ValueError, match="same length"):
        od.neighbors.query_bvh_box(
            bvh, wp.array(np.zeros((2, 3), np.float32), wp.vec3, device=device), empty_wp
        )

    # The ball query over a bounds BVH takes the same two early returns.
    bounds_bvh = od.neighbors.bvh_from_bounds(
        points_to_warp(np.zeros((4, 3), dtype=np.float32), device),
        points_to_warp(np.full((4, 3), 0.1, dtype=np.float32), device),
    )
    ball_indices_wp, ball_offsets_wp = od.neighbors.query_bvh_ball(bounds_bvh, empty_wp, 0.25)
    assert ball_indices_wp.shape == (0,)
    assert np.array_equal(ball_offsets_wp.numpy(), np.zeros(1, np.int32))
    far_wp = points_to_warp(np.array([[99.0, 99.0, 99.0]], dtype=np.float32), device)
    ball_miss_indices_wp, ball_miss_offsets_wp = od.neighbors.query_bvh_ball(
        bounds_bvh, far_wp, 0.25
    )
    assert ball_miss_indices_wp.shape == (0,)
    assert np.array_equal(ball_miss_offsets_wp.numpy(), np.zeros(2, np.int32))


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
def test_query_ball_empty(device: str, backend: Literal["bvh", "hashgrid"]):
    """
    Not a library comparison: empty clouds, empty query sets and a ball that contains nothing.

    Each comes back as empty buffers (or one empty row per query) rather than raising.
    """
    rng = np.random.default_rng(0)
    points = rng.random((10, 3), dtype=np.float32)

    points_wp = points_to_warp(points, device)
    empty_points_wp = warp_empty(0, wp.vec3, device)
    empty_queries_wp = warp_empty(0, wp.vec3, device)
    query_wp = wp.vec3(points[0][0], points[0][1], points[0][2])
    queries_wp = points_to_warp(points[-3:], device)
    radius = 0.5
    query_ball = partial(od.neighbors.query_ball, backend=backend)

    indices, distances = query_ball(empty_points_wp, query_wp, radius)
    assert indices.shape == (0,)
    assert distances.shape == (0,)

    indices, distances = query_ball(empty_points_wp, queries_wp, radius)
    assert len(indices) == queries_wp.size
    assert len(distances) == queries_wp.size
    for single_indices, single_distances in zip(indices, distances, strict=False):
        assert single_indices.shape == (0,)
        assert single_distances.shape == (0,)

    indices, distances = query_ball(points_wp, empty_queries_wp, radius)
    assert len(indices) == 0
    assert len(distances) == 0

    # A ball far from every point is empty, sorted or not.
    far_indices_wp, far_distances_wp = query_ball(
        points_wp, wp.vec3(10.0, 10.0, 10.0), radius, return_sorted=True
    )
    assert far_indices_wp.shape == (0,)
    assert far_distances_wp.shape == (0,)


def test_knn_initial_radius_matches_uniform_density(device: str):
    rng = np.random.default_rng(3)
    points = rng.random((4000, 3), dtype=np.float32)
    points_wp = points_to_warp(points, device)

    for k in (1, 8):
        radius_wp = od.neighbors.knn_initial_radius(points_wp, k)
        # Expected count in a ball of that radius under the uniform model that defines it.
        volume_np = float(np.prod(points.max(axis=0) - points.min(axis=0)))
        expected_np = (3.0 * (k / 4000) * volume_np / (4.0 * math.pi)) ** (1.0 / 3.0)
        assert np.isclose(radius_wp, expected_np, rtol=1e-6)
        # It really does find about k neighbours: the median count should be within a factor of a
        # few of k, which is what makes a single scan the common case.
        counts_np = np.asarray(
            KDTree(points).query_ball_point(points[:200], radius_wp, return_length=True)
        )
        assert k <= np.median(counts_np) <= 12 * k + 12


def test_knn_initial_radius_degenerate_clouds(device: str):
    """Flat, collinear, coincident and ``k >= n`` clouds all get a usable (or infinite) radius."""
    rng = np.random.default_rng(4)
    planar_np = rng.random((500, 3), dtype=np.float32)
    planar_np[:, 2] = 0.0
    collinear_np = np.zeros((500, 3), dtype=np.float32)
    collinear_np[:, 0] = np.linspace(0.0, 1.0, 500)
    coincident_np = np.zeros((10, 3), dtype=np.float32)

    def radius_of(points_np: np.ndarray, k: int = 4) -> float:
        return od.neighbors.knn_initial_radius(points_to_warp(points_np, device), k)

    # d = 2: pi r^2 = (k / n) * area
    area_np = float(np.prod(planar_np[:, :2].max(axis=0) - planar_np[:, :2].min(axis=0)))
    assert np.isclose(radius_of(planar_np), math.sqrt((4 / 500) * area_np / math.pi), rtol=1e-6)
    # d = 1: 2 r = (k / n) * length
    assert np.isclose(radius_of(collinear_np), 0.5 * (4 / 500) * 1.0, rtol=1e-5)
    # Degenerate box and k >= n both mean "one complete scan".
    assert radius_of(coincident_np) == math.inf
    assert radius_of(planar_np, k=500) == math.inf
    assert od.neighbors.knn_initial_radius(warp_empty(0, wp.vec3, device), 1) == math.inf


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parametrize(
    ("query_form", "k"), [("single", 1), ("single", 40), ("batch", 1), ("batch", 10)]
)
@pytest.mark.parametrize("max_radius", [math.inf, 0.5])
@pytest.mark.parity("query_nearest_bvh_k1", "scipy")
@pytest.mark.parity("query_nearest_hashgrid_k1", "scipy")
@pytest.mark.parity("query_nearest_bvh_k7", "scipy")
@pytest.mark.parity("query_nearest_hashgrid_k7", "scipy")
@pytest.mark.parity("bvh_from_points", "scipy")
@pytest.mark.parity("hashgrid_from_points", "scipy")
def test_query_nearest_matches_kdtree(
    device: str,
    backend: Literal["bvh", "hashgrid"],
    query_form: Literal["single", "batch"],
    k: int,
    max_radius: float,
):
    """
    Class A: k-nearest indices and distances against ``KDTree.query``, over k and ``max_radius``.

    ``single`` passes one ``wp.vec3`` (at a data point), ``batch`` an array of queries offset
    ``+ 0.5`` off the cloud so some fall short of k: querying *at* a data point makes the first
    neighbour trivially itself at distance zero, which hides an off-by-one in the heap. Exact
    rather than set-compared because the clouds are random and tie-free, so the k-th neighbour is
    unambiguous; [`test_query_nearest_ties`] handles the constructed case where it is not. The
    ``max_radius`` axis is what pins the sentinel written for a query with fewer than k
    neighbours in range.
    """
    rng = np.random.default_rng(0)
    points_wp: wp.array[wp.vec3]
    query_wp: wp.vec3 | wp.array[wp.vec3]
    if query_form == "single":
        points = rng.random((50, 3), dtype=np.float32) * 4.0
        queries = points[0].copy()
        query_wp = wp.vec3(queries[0], queries[1], queries[2])
    else:
        points = rng.random((50, 3), dtype=np.float32) * 2.0
        queries = points[[10, 20, 30]] + 0.5
        query_wp = points_to_warp(queries, device)
    points_wp = points_to_warp(points, device)
    query_distances_np, query_indices_np = KDTree(points).query(
        queries, k=k, distance_upper_bound=max_radius
    )
    query_indices_np = np.atleast_1d(np.asarray(query_indices_np))
    query_indices_np[query_indices_np == len(points)] = -1
    query_distances_np = np.atleast_1d(np.asarray(query_distances_np))

    query_indices_wp, query_distances_wp = od.neighbors.query_nearest(
        points_wp, query_wp, k=k, max_radius=max_radius, backend=backend
    )

    assert np.array_equal(query_indices_wp.numpy(), query_indices_np)
    assert np.allclose(query_distances_wp.numpy(), query_distances_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("tree", ["built", "leaf_4", "padded"])
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parity("query_nearest_bvh_k1", "scipy")
@pytest.mark.parity("bvh_from_points", "scipy")
def test_query_nearest_k1_descends_any_point_tree(
    device: str, tree: str, wide: bool, ordered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A against ``KDTree``: the ``k = 1`` BVH search is a nearest-point descent of any tree.

    ``query_nearest(k=1, backend="bvh")`` descends the tree it builds (one point a leaf), a
    caller's [`bvh_from_points`][ordito.neighbors.bvh_from_points] tree with four points a leaf,
    and a caller's tree over boxes padded around each point, which the descent must not mistake
    for the points: it prunes by the boxes and tests the points themselves. Queries sit up to a
    cloud diameter off the cloud, the regime the descent exists for; indices and distances are
    both compared, and a ``max_radius`` row with nothing in range is left unfilled. ``wide``
    drops the query count that switches the launch to its wide block (a separate build of the
    kernel) to zero, so the small input here takes it on CUDA too. ``ordered`` drops the gates of
    ``_common.search_order`` so the rows are answered in Hilbert order, written back by row.
    """
    if ordered:
        monkeypatch.setattr(_common, "SEARCH_ORDER_MIN_QUERIES", 0)
        monkeypatch.setattr(_common, "SEARCH_ORDER_LONG_FRACTION", 0.0)
    if wide:
        monkeypatch.setattr(kernel_neighbors, "DESCENT_WIDE_BLOCKS_PER_SM", 0)
    block_dim = kernel_neighbors.descent_block_dim(80, wp.get_device(device))
    assert block_dim == (
        kernel_neighbors.DESCENT_WIDE_BLOCK_DIM if wide and "cuda" in device else 256
    )
    rng = np.random.default_rng(3)
    points = rng.random((500, 3), dtype=np.float32)
    queries = np.ascontiguousarray(rng.random((80, 3), dtype=np.float32) * 3.0 - 1.0)
    points_wp = points_to_warp(points, device)
    accelerator = None
    if tree == "leaf_4":
        accelerator = od.neighbors.bvh_from_points(points_wp, leaf_size=4)
    elif tree == "padded":
        pad = np.float32(0.05)
        accelerator = wp.Bvh(
            points_to_warp(points - pad, device), points_to_warp(points + pad, device)
        )
    distances_kd, indices_kd = KDTree(points).query(queries)
    assert np.ptp(distances_kd) > 0.5  # queries both on and well off the cloud
    indices_wp, distances_wp = od.neighbors.query_nearest(
        points_wp, points_to_warp(queries, device), k=1, backend="bvh", accelerator=accelerator
    )
    assert np.array_equal(indices_wp.numpy(), indices_kd)
    assert np.allclose(distances_wp.numpy(), distances_kd, rtol=1e-5, atol=1e-5)

    max_radius = float(np.median(distances_kd))
    indices_wp, distances_wp = od.neighbors.query_nearest(
        points_wp,
        points_to_warp(queries, device),
        k=1,
        backend="bvh",
        accelerator=accelerator,
        max_radius=max_radius,
    )
    within = np.asarray(distances_kd <= max_radius)
    assert 0 < np.count_nonzero(within) < within.size
    assert np.array_equal(indices_wp.numpy(), np.where(within, indices_kd, -1))
    assert np.all(np.isinf(distances_wp.numpy()[~within]))


def _uneven_cloud(name: str) -> np.ndarray:
    """``(n, 3)`` clouds a lattice over their box does not tell apart, and tiny ones."""
    rng = np.random.default_rng(97)
    bulk = rng.random((6000, 3))
    clouds = {
        "outliers": lambda: np.concatenate([bulk, 1e5 * rng.standard_normal((20, 3))]),
        "clump": lambda: np.concatenate([bulk, 0.5 + 1e-3 * rng.random((6000, 3))]),
        "duplicates": lambda: np.repeat(bulk[:700], 9, axis=0),
        "lattice": lambda: np.argwhere(np.ones((18, 18, 18))) / 16.0,
        "coincident": lambda: np.full((300, 3), 2.5),
        "line": lambda: bulk[:2000] * [1.0, 0.0, 0.0],
        **{f"n_{n}": partial(lambda n: bulk[:n], n) for n in (2, 3, 8, 9, 33)},
    }
    points = clouds[name]().astype(np.float32)
    return np.ascontiguousarray(points[rng.permutation(points.shape[0])])


@pytest.mark.parametrize(
    "cloud",
    ["outliers", "clump", "duplicates", "lattice", "coincident", "line"]
    + [f"n_{n}" for n in (2, 3, 8, 9, 33)],
)
def test_nearest_point_of_an_uneven_cloud(device: str, cloud: str) -> None:
    """
    Class A against ``KDTree``: one nearest point over clouds with outliers, clumps and ties.

    The ``k = 1`` search from near, far and exact queries, with a radius a row (half of them under
    the answer), the self-excluding search of ``nearest_neighbor_distance``, ``closest_pair`` and
    both directions of a pair. Points tie here, so the index is checked by the distance it gives:
    a wrong one, the point itself in a self search or a point the walk pruned, fails it.
    """
    points = _uneven_cloud(cloud)
    rng = np.random.default_rng(98)
    picked = points[rng.integers(0, points.shape[0], 900)]
    queries = np.concatenate(
        [picked[:300], picked[300:600] + 0.01 * rng.random((300, 3)), 9.0 * rng.random((300, 3))]
    ).astype(np.float32)
    points_wp, queries_wp = points_to_warp(points, device), points_to_warp(queries, device)
    wide = points.astype(np.float64)
    distances_kd = np.asarray(KDTree(wide).query(queries.astype(np.float64))[0])

    indices_wp, distances_wp = od.neighbors.query_nearest(points_wp, queries_wp, backend="bvh")
    assert np.allclose(distances_wp.numpy(), distances_kd, rtol=1e-5, atol=1e-5)
    named = np.linalg.norm(wide[indices_wp.numpy()] - queries, axis=1)
    assert np.allclose(named, distances_kd, rtol=1e-5, atol=1e-5)

    radii = np.where(np.arange(900) % 2 == 0, 0.5, 2.0) * np.maximum(distances_kd, 1e-3)
    radii_wp = wp.array(radii.astype(np.float32), dtype=wp.float32, device=device)
    indices_wp, distances_wp = od.neighbors.query_nearest(
        points_wp, queries_wp, backend="bvh", max_radius=radii_wp
    )
    inside = distances_kd <= radii
    assert np.array_equal(indices_wp.numpy() >= 0, inside)
    assert np.any(inside)
    assert np.allclose(distances_wp.numpy()[inside], distances_kd[inside], rtol=1e-5, atol=1e-5)

    others_kd = np.asarray(KDTree(wide).query(wide, k=2)[0])[:, 1]
    others_wp = od.neighbors.nearest_neighbor_distance(points_wp)
    assert np.allclose(others_wp.numpy(), others_kd, rtol=1e-5, atol=1e-5)
    index_a, index_b, distance = od.neighbors.closest_pair(points_wp)
    assert index_a != index_b
    assert np.isclose(distance, others_kd.min(), rtol=1e-5, atol=1e-5)
    assert np.isclose(np.linalg.norm(wide[index_a] - wide[index_b]), distance, atol=1e-5)

    _, both_wp = _common.nearest_both_ways(queries_wp, points_wp)
    back_kd = np.asarray(KDTree(queries.astype(np.float64)).query(wide)[0])
    assert np.allclose(
        both_wp.numpy(), np.concatenate([distances_kd, back_kd]), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("prebuilt", [False, True])
def test_nearest_point_among_points_that_are_not_finite(device: str, prebuilt: bool) -> None:
    """
    Class A against ``KDTree`` over the finite points: the others change no row's answer.

    A query that is not finite has no nearest point, over the call's tree or a caller's.
    """
    rng = np.random.default_rng(99)
    points = rng.random((5000, 3), dtype=np.float32)
    queries = rng.random((600, 3), dtype=np.float32) * 2.0
    bad = rng.choice(5000, 40, replace=False)
    points[bad, rng.integers(0, 3, 40)] = np.tile([np.nan, np.inf, -np.inf, np.nan], 10)
    queries[::50, 1] = np.tile([np.nan, np.inf, -np.inf], 4)
    points_wp = points_to_warp(points, device)
    finite = np.flatnonzero(np.isfinite(points).all(axis=1))
    asked = np.isfinite(queries).all(axis=1)
    distances_kd, rows_kd = KDTree(points[finite]).query(queries[asked])
    # A caller's tree holds the finite points alone: Warp's build has no box for the others.
    if prebuilt:
        points_wp = points_to_warp(points[finite], device)
    indices_wp, distances_wp = od.neighbors.query_nearest(
        points_wp,
        points_to_warp(queries, device),
        backend="bvh",
        accelerator=od.neighbors.bvh_from_points(points_wp) if prebuilt else None,
    )
    assert np.array_equal(indices_wp.numpy()[asked], rows_kd if prebuilt else finite[rows_kd])
    assert np.allclose(distances_wp.numpy()[asked], distances_kd, rtol=1e-5, atol=1e-5)
    assert np.all(indices_wp.numpy()[~asked] == -1)
    assert np.all(np.isinf(distances_wp.numpy()[~asked]))


@pytest.mark.parametrize("backend", ["hashgrid", "bvh"])
@pytest.mark.parametrize("k", [1, 3])
def test_query_nearest_max_radius_is_inclusive(
    device: str, k: int, backend: od.neighbors.QueryBackend
) -> None:
    """
    Not a library comparison: a point at exactly ``max_radius`` is in range, zero included.

    ``KDTree.query``'s ``distance_upper_bound`` is exclusive, so it has no answer to compare. The
    distances are exact in ``float32``: 0, 0.5, 3 and 5 (a 3-4-5 triangle) from the origin.
    """
    points_wp = points_to_warp(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 3.0], [3.0, 4.0, 0.0]]), device
    )
    for index, (offset, radius) in enumerate(
        [((0.0, 0.0, 0.0), 0.0), ((0.0, 0.0, 9.0), 6.0), ((3.0, 4.0, 5.0), 5.0)]
    ):
        query_wp = points_to_warp(np.array([offset]), device)
        found, distances = od.neighbors.query_nearest(
            points_wp, query_wp, k=k, max_radius=radius, backend=backend
        )
        assert int(found.numpy().ravel()[0]) == [0, 2, 3][index]
        assert float(distances.numpy().ravel()[0]) == radius


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parametrize("k", [1, 10, 70])
@pytest.mark.parity("query_nearest_bvh_k7", "scipy")
@pytest.mark.parity("query_nearest_hashgrid_k7", "scipy")
def test_query_nearest_per_query_radius(device: str, backend: Literal["bvh", "hashgrid"], k: int):
    """
    Class A: a ``(m,)`` ``max_radius`` caps each row at its own radius, against ``KDTree.query``.

    Each row is compared with SciPy's query of that row alone at its own
    ``distance_upper_bound`` (a negative radius taken as empty, which SciPy reads as unbounded).
    The radii span negative (nothing in range), zero, a few neighbours,
    more than ``k`` and unbounded, so rows end filled, part-filled and empty (asserted). Half the
    queries sit a cloud's width off a 20 000-point cloud, so under ``"hashgrid"`` the rows the
    walk cannot certify go to the deferred finishes, which must read the row's radius too; ``k``
    covers the single-neighbour descent, a register-row bucket and the global row past them.
    Which slots are filled is compared exactly, the indices through the distances they name.
    """
    rng = np.random.default_rng(31)
    points = rng.random((20_000, 3), dtype=np.float32)
    queries = rng.random((300, 3), dtype=np.float32)
    queries[150:] += np.float32(2.0)
    nearest_kd = KDTree(points).query(queries, k=1)[0]
    radii = (nearest_kd * rng.uniform(0.0, 6.0, size=queries.shape[0])).astype(np.float32)
    radii[::7] = -1.0
    radii[1::11] = 0.0
    radii[2::13] = np.inf
    kdtree = KDTree(points)
    # SciPy answers a negative bound as if unbounded; a negative radius fills nothing here.
    bounds_kd = np.maximum(radii, 0.0)
    rows = [
        kdtree.query(q, k=k, distance_upper_bound=r)
        for q, r in zip(queries, bounds_kd, strict=True)
    ]
    distances_kd = np.array([np.atleast_1d(row[0]) for row in rows], dtype=np.float64)
    indices_kd = np.array([np.atleast_1d(row[1]) for row in rows], dtype=np.int64)
    indices_kd[indices_kd == points.shape[0]] = -1
    indices_kd[radii < 0.0] = -1
    distances_kd[radii < 0.0] = np.inf
    filled = np.count_nonzero(indices_kd >= 0, axis=1)
    assert (filled == 0).any()
    assert (filled == k).any()
    assert k == 1 or ((filled > 0) & (filled < k)).any()

    indices_wp, distances_wp = od.neighbors.query_nearest(
        points_to_warp(points, device),
        points_to_warp(queries, device),
        k=k,
        backend=backend,
        max_radius=wp.array(radii, dtype=wp.float32, device=device),
    )
    indices_np = indices_wp.numpy().reshape(queries.shape[0], k)
    distances_np = distances_wp.numpy().reshape(queries.shape[0], k)
    assert np.array_equal(indices_np >= 0, indices_kd >= 0)
    assert np.allclose(distances_np, distances_kd, rtol=1e-5, atol=1e-5)
    # Indices through the distance they name: a float32 near-tie among the far rows' neighbours
    # may order two differently from the float64 tree, which the distance row cannot see.
    named = np.linalg.norm(points[np.maximum(indices_np, 0)] - queries[:, None], axis=2)
    assert np.allclose(named[indices_np >= 0], distances_kd[indices_kd >= 0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parametrize(
    "k", sorted({size + past for size in kernel_neighbors.KNN_ROW_BUCKETS for past in (0, 1)})
)
@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parity("query_nearest_bvh_k7", "scipy")
@pytest.mark.parity("query_nearest_hashgrid_k7", "scipy")
@pytest.mark.parity("query_nearest_bvh_k64", "scipy")
def test_query_nearest_row_buckets(
    device: str,
    backend: Literal["bvh", "hashgrid"],
    k: int,
    ordered: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Class A. Every candidate-row bucket size and one ``k`` past each, against ``KDTree``.

    The row lives in a ``wp.types.vector(length=K)`` register value whose ``K`` is one of
    ``kernels.neighbors.KNN_ROW_BUCKETS``, so a ``k`` that does not equal its bucket keeps ``K``
    neighbours and returns the first ``k``. An off-by-one in that tail is invisible at ``k == K``
    and shows only just above and just below a boundary, which is what this sweep pins. ``k=65``
    is past the largest bucket and exercises the global-memory fallback kernel.

    The cloud is random in a box, so no two points tie in ``float32`` distance from a query and the
    index comparison is exact; ties are covered by
    [`test_query_nearest_ties`][tests.test_neighbors.test_query_nearest_ties]. ``ordered`` drops
    the gates of ``_common.search_order`` so every kernel answers its rows in Hilbert order,
    written back by row; the orders taken are counted so the arm is not vacuous.
    """
    orders = _order_every_search(monkeypatch) if ordered else []
    rng = np.random.default_rng(11)
    points = rng.random((300, 3), dtype=np.float32) * 5.0
    queries = rng.random((40, 3), dtype=np.float32) * 5.0

    points_wp = points_to_warp(points, device)
    queries_wp = points_to_warp(queries, device)
    query_nearest = partial(od.neighbors.query_nearest, backend=backend)
    query_indices_wp, query_distances_wp = query_nearest(points_wp, queries_wp, k=k)
    assert len(orders) == int(ordered)
    query_distances_np, query_indices_np = KDTree(points).query(queries, k=k)

    assert np.array_equal(query_indices_wp.numpy(), np.asarray(query_indices_np))
    assert np.allclose(query_distances_wp.numpy(), query_distances_np, rtol=1e-5, atol=1e-5)


def _order_every_search(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Drop ``_common.search_order``'s gates for every search, and list the orders taken."""
    monkeypatch.setattr(_common, "SEARCH_ORDER_MIN_QUERIES", 0)
    monkeypatch.setattr(_common, "SEARCH_ORDER_LONG_FRACTION", 0.0)
    monkeypatch.setattr(od.neighbors, "_KNN_ORDER_MIN_QUERIES", 0)
    orders: list[int] = []

    # The tree searches take the first order, the grid's the second.
    for name in ("space_filling_order", "robust_curve_order"):
        order_of = cast("Callable[[wp.array[wp.vec3]], wp.array[wp.int32]]", getattr(_common, name))

        def spy(
            points: wp.array[wp.vec3],
            order_of: Callable[[wp.array[wp.vec3]], wp.array[wp.int32]] = order_of,
        ) -> wp.array[wp.int32]:
            orders.append(points.size)
            return order_of(points)

        monkeypatch.setattr(_common, name, spy)
    return orders


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parametrize("k", [1, 7, 64])
@pytest.mark.parity("query_nearest_bvh_k1", "igl", "open3d")
@pytest.mark.parity("query_nearest_bvh_k7", "igl", "open3d")
@pytest.mark.parity("query_nearest_bvh_k64", "igl", "open3d")
@pytest.mark.parity("query_nearest_hashgrid_k1", "igl", "open3d")
@pytest.mark.parity("query_nearest_hashgrid_k7", "igl", "open3d")
@pytest.mark.parity("bvh_from_points", "igl")
@pytest.mark.parity("hashgrid_from_points", "igl")
def test_query_nearest_matches_igl_and_open3d(
    device: str, backend: Literal["bvh", "hashgrid"], k: int
):
    """
    Class A, against the second and third exact k-NN, at the three benchmarked ``k``.

    ``igl.knn`` returns ``(n_queries, k)`` ``int64`` neighbour indices sorted by distance -- the
    same layout and the same order as ``KDTree``'s -- so this is a direct comparison and not a set
    one. It is a genuinely independent implementation: an octree walk against ordito's BVH / hash
    grid and scipy's k-d tree, three different structures for one answer.

    The ``backend`` axis is what carries the four hash-grid markers alongside the four BVH ones:
    igl's answer does not depend on which structure ordito asks, so one comparison covers both
    groups and the benchmark pair reads as ordito's index being the only difference.

    The two ``*_from_points`` markers ride here for the reason the scipy ones do: a structure build
    has no output to compare, so it is validated through the query that consumes it -- and on the
    igl side the octree is quite literally an argument to ``igl.knn``, passed as
    ``*igl.octree(points)[:4]``.

    **open3d**'s batched tensor search ``o3d.core.nns.NearestNeighborSearch.knn_search`` (not the
    legacy ``KDTreeFlann`` per-query loop) returns ``(n_queries, k)`` indices sorted by distance in
    ``KDTree``'s layout, plus **squared** distances -- the square root is the named transform that
    makes the distance half Class B on its own; the index half needs none. open3d's answer is
    likewise the same whichever structure ordito asks, which is why the two benchmark groups carry
    the identical reference row.

    The cloud is random in a box, so no two points tie in ``float32`` distance from a query and the
    index comparison is exact.
    """
    rng = np.random.default_rng(11)
    points = rng.random((300, 3)) * 5.0
    queries = rng.random((40, 3)) * 5.0

    points_wp = points_to_warp(points, device)
    queries_wp = points_to_warp(queries, device)
    query_nearest = partial(od.neighbors.query_nearest, backend=backend)
    query_indices_wp, query_distances_wp = query_nearest(points_wp, queries_wp, k=k)
    query_indices_igl = igl.knn(queries, points, k, *igl.octree(points)[:4])

    assert np.array_equal(query_indices_wp.numpy().reshape(queries.shape[0], k), query_indices_igl)

    nns_o3d = o3d.core.nns.NearestNeighborSearch(o3d.core.Tensor(points))  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults
    assert nns_o3d.knn_index()
    indices_o3d, squared_o3d = nns_o3d.knn_search(o3d.core.Tensor(queries), k)  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults

    assert np.array_equal(
        query_indices_wp.numpy().reshape(queries.shape[0], k), indices_o3d.numpy()
    )
    assert np.allclose(
        query_distances_wp.numpy().reshape(queries.shape[0], k),
        np.sqrt(squared_o3d.numpy()),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parametrize("k", [1, 7])
@pytest.mark.parity("query_nearest_bvh_k1", "pytorch3d")
@pytest.mark.parity("query_nearest_bvh_k7", "pytorch3d")
@pytest.mark.parity("query_nearest_hashgrid_k1", "pytorch3d")
@pytest.mark.parity("query_nearest_hashgrid_k7", "pytorch3d")
def test_query_nearest_matches_pytorch3d(
    device: str, backend: Literal["bvh", "hashgrid"], k: int
) -> None:
    """
    Class B, against the fourth exact k-NN: ``ops.knn_points``, whose distances are **squared**.

    That square root is the whole transform -- measured **0.0** afterwards on the CPU device and
    1.19e-07 on CUDA, where pytorch3d's own kernel is a different reduction order -- and the
    indices need none, measured **exactly** equal on both devices and at both ``k``. pytorch3d is a
    genuinely independent implementation and the most different of the four: no spatial structure
    at all, just the pairwise loop, against ordito's BVH / hash grid, scipy's k-d tree and igl's
    octree. That is also what makes it the crossover row the benchmark exists for -- brute force
    with perfect coalescing beats a BVH descent at 20 000 points and loses by 98x at 200 000.

    ``k=64`` is left out because there is no ``query_nearest_hashgrid_k64`` group to pair with, and
    the two BVH-only markers would then read as a different claim than the four here.

    The batched wrap is the trap this asserts against first: ``knn_points`` handed a bare
    ``(P, 3)`` reads it as ``(N=P, P1=3, D)`` and compares three points without complaint, so the
    reference's output shape is checked before its values.
    """
    rng = np.random.default_rng(3)
    points_np = rng.normal(size=(500, 3)).astype(np.float32)
    queries_np = rng.normal(size=(300, 3)).astype(np.float32)
    nearest_p3d = p3d_ops.knn_points(
        points_to_torch(queries_np, device), points_to_torch(points_np, device), K=k
    )
    indices_wp, distances_wp = od.neighbors.query_nearest(
        points_to_warp(points_np, device), points_to_warp(queries_np, device), k=k, backend=backend
    )

    assert nearest_p3d.idx.shape == (1, queries_np.shape[0], k)
    assert np.array_equal(
        indices_wp.numpy().reshape(queries_np.shape[0], k), nearest_p3d.idx[0].cpu().numpy()
    )
    assert np.allclose(
        distances_wp.numpy().reshape(queries_np.shape[0], k),
        np.sqrt(nearest_p3d.dists[0].cpu().numpy()),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parity("query_ball_bvh", "pytorch3d")
@pytest.mark.parity("query_ball_hashgrid", "pytorch3d")
def test_query_ball_matches_pytorch3d(device: str, backend: Literal["bvh", "hashgrid"]) -> None:
    """
    Class B: ``ops.ball_query`` after removing its ``K`` cap, compared per query in index order.

    Two named transforms, both forced by pytorch3d's fixed-width output. It returns a dense
    ``(N, P, K)`` block padded with ``-1``, so ``K`` has to be passed at or above the largest true
    neighbour count -- **26** on this cloud, and a smaller ``K`` is a silent truncation rather than
    an error. And the fill order is ascending **index**, not ascending distance (asserted below),
    so the second transform sorts ordito's row by index; ``return_sorted`` has no counterpart to
    pin against. Rows are compared as arrays rather than sets, so a repeated neighbour cannot hide,
    and the distances ride along: pytorch3d's are **squared**, so their square root is compared.

    The cap is asserted not to bite, which is the anti-vacuity check that matters here: a ``K``
    swallowing every row would make the row comparison trivially true on the truncated prefix.
    Some rows are legitimately **empty** at this radius (the cloud is Gaussian, so the tails are
    sparse), which is why the second assert is on the total rather than on the per-row minimum.
    """
    rng = np.random.default_rng(3)
    points_np = rng.normal(size=(500, 3)).astype(np.float32)
    queries_np = rng.normal(size=(50, 3)).astype(np.float32)
    radius = 0.6
    ball_p3d = p3d_ops.ball_query(
        points_to_torch(queries_np, device), points_to_torch(points_np, device), K=40, radius=radius
    )
    indices_p3d = ball_p3d.idx[0].cpu().numpy()
    squared_p3d = ball_p3d.dists[0].cpu().numpy()
    flat_wp, distances_wp, offsets_wp = od.neighbors.query_ball_with_offsets(
        points_to_warp(points_np, device),
        points_to_warp(queries_np, device),
        radius,
        backend=backend,
    )

    counts_p3d = (indices_p3d >= 0).sum(axis=1)
    assert counts_p3d.max() < 40, "the K cap truncated a row; raise it"
    assert int(counts_p3d.sum()) > queries_np.shape[0]
    flat_np, distances_np, offsets_np = flat_wp.numpy(), distances_wp.numpy(), offsets_wp.numpy()
    for query in range(queries_np.shape[0]):
        found_p3d = indices_p3d[query] >= 0
        row_p3d = indices_p3d[query][found_p3d]
        assert np.all(np.diff(row_p3d) > 0)  # pytorch3d fills in ascending index order
        row_wp = slice(offsets_np[query], offsets_np[query + 1])
        order_wp = np.argsort(flat_np[row_wp])
        assert np.array_equal(flat_np[row_wp][order_wp], row_p3d)
        assert np.allclose(
            distances_np[row_wp][order_wp],
            np.sqrt(squared_p3d[query][found_p3d]),
            rtol=1e-5,
            atol=1e-5,
        )


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parity("query_ball_bvh", "open3d")
@pytest.mark.parity("query_ball_hashgrid", "open3d")
def test_query_ball_matches_open3d(device: str, backend: Literal["bvh", "hashgrid"]) -> None:
    """
    Class A on the neighbour sets: ``fixed_radius_search`` against the ``*_with_offsets`` form.

    Open3D returns the same CSR-like ``(indices, distances, offsets)`` triple ordito's offsets
    form does, with squared distances. Each query's row is compared after sorting both sides by
    index (order within a radius query is not part of either contract) -- as arrays, so a repeated
    neighbour cannot hide -- and its distances against the square root of Open3D's, row-aligned by
    that sort; the counts vector is compared exactly. The
    cloud is random, so no point sits at exactly the radius and the two libraries' boundary rules
    (Open3D's radius searches are exclusive at exactly ``r``; ordito's inclusive) cannot differ.
    """
    rng = np.random.default_rng(3)
    points = rng.random((400, 3)) * 3.0
    queries = rng.random((60, 3)) * 3.0
    radius = 0.4

    points_wp = points_to_warp(points, device)
    queries_wp = points_to_warp(queries, device)
    query_ball_with_offsets = partial(od.neighbors.query_ball_with_offsets, backend=backend)
    neighbors_wp, distances_wp, offsets_wp = query_ball_with_offsets(points_wp, queries_wp, radius)

    nns_o3d = o3d.core.nns.NearestNeighborSearch(o3d.core.Tensor(points))  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults
    assert nns_o3d.fixed_radius_index(radius)
    indices_o3d, squared_o3d, offsets_o3d = nns_o3d.fixed_radius_search(
        o3d.core.Tensor(queries),  # pyright: ignore[reportCallIssue]  # the stub drops dtype/device defaults
        radius,
    )
    indices_o3d = indices_o3d.numpy()
    squared_o3d = squared_o3d.numpy()
    offsets_o3d = offsets_o3d.numpy()

    neighbors_np = neighbors_wp.numpy()
    distances_np = distances_wp.numpy()
    bounds_np = offsets_wp.numpy()
    assert int(bounds_np[-1]) == neighbors_np.size
    starts_np, ends_np = bounds_np[:-1], bounds_np[1:]
    assert np.array_equal(ends_np - starts_np, np.diff(offsets_o3d))
    for query_index in range(queries.shape[0]):
        row_wp = slice(starts_np[query_index], ends_np[query_index])
        row_o3d = slice(offsets_o3d[query_index], offsets_o3d[query_index + 1])
        order_wp = np.argsort(neighbors_np[row_wp])
        order_o3d = np.argsort(indices_o3d[row_o3d])
        assert np.array_equal(neighbors_np[row_wp][order_wp], indices_o3d[row_o3d][order_o3d])
        assert np.allclose(
            distances_np[row_wp][order_wp],
            np.sqrt(squared_o3d[row_o3d][order_o3d]),
            rtol=1e-5,
            atol=1e-5,
        )
    assert neighbors_np.size > 0  # non-vacuous: the radius actually finds neighbours


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parametrize("k", sorted(kernel_neighbors.KNN_ROW_BUCKETS))
def test_query_nearest_ties(device: str, backend: Literal["bvh", "hashgrid"], k: int):
    """
    Class B (reduction: which of two equidistant points wins a slot is not specified).

    On an integer lattice a query has dozens of *exactly* tied neighbours, so the row's insert
    order is exercised rather than assumed — a shift chain that mishandles a run of equal distances
    keeps a farther point and reports a distance ``KDTree`` does not, which no random cloud reveals.
    Half the queries sit on lattice points (maximal ties), half at cell centres. ``k`` runs over
    every ``KNN_ROW_BUCKETS`` size because the register-row carry is written out inline once per
    bucket (see the comment above ``_bvh_nearest_row_kernel``), so each copy meets the lattice here.

    The ``k`` distances must match ``KDTree`` exactly and every returned index must actually sit at
    the distance reported for it; the *identity* of a tied neighbour is not compared, because both
    choices are correct answers — the same thing
    [`query_nearest`][ordito.neighbors.query_nearest] tells callers.
    """
    axis = np.arange(12, dtype=np.float32)
    lattice = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    rng = np.random.default_rng(12)
    on_lattice = lattice[rng.choice(lattice.shape[0], size=30, replace=False)]
    at_centers = lattice[rng.choice(lattice.shape[0], size=30, replace=False)] + 0.5
    queries = np.ascontiguousarray(np.vstack([on_lattice, at_centers]), dtype=np.float32)

    points_wp = points_to_warp(lattice, device)
    queries_wp = points_to_warp(queries, device)
    query_nearest = partial(od.neighbors.query_nearest, backend=backend)
    query_indices_wp, query_distances_wp = query_nearest(points_wp, queries_wp, k=k)
    # ``k == 1`` returns length-m 1D arrays on both sides; reshape so one comparison covers all k.
    rows = (queries.shape[0], k)
    query_distances_np = np.reshape(KDTree(lattice).query(queries, k=k)[0], rows)

    if k > 1:
        # Non-vacuity: the fixture must actually put runs of equal float32 distances in the rows,
        # or the insert's tie handling is never exercised and this is a plain smoke test.
        assert np.any(query_distances_np[:, 1:] == query_distances_np[:, :-1])
    assert np.allclose(
        query_distances_wp.numpy().reshape(rows), query_distances_np, rtol=1e-5, atol=1e-5
    )
    gathered = np.linalg.norm(
        lattice[query_indices_wp.numpy().reshape(rows)] - queries[:, None, :], axis=-1
    )
    assert np.allclose(gathered, query_distances_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
def test_query_nearest_exact_duplicates_answer_a_nearest(
    device: str, backend: Literal["bvh", "hashgrid"]
) -> None:
    """
    Class B against ``KDTree`` (reduction: which copy of a duplicated point wins is unspecified).

    Every point is stored twice, so every ``k = 1`` query ties exactly between two indices. The
    three ``k = 1`` searches break that tie differently -- the BVH-backend mesh query takes
    whichever collapsed triangle its descent reaches first -- and all of them are correct, so the
    claim pinned is that the index returned is *a* nearest: one of the two copies of ``KDTree``'s
    answer, at exactly the distance reported. Queries on the cloud and a cloud diameter off it.
    """
    rng = np.random.default_rng(21)
    base = rng.random((300, 3), dtype=np.float32)
    points = np.ascontiguousarray(np.vstack([base, base]))
    queries = np.ascontiguousarray(
        np.vstack([rng.random((50, 3)), rng.random((50, 3)) + 1.0]), dtype=np.float32
    )
    indices_wp, distances_wp = od.neighbors.query_nearest(
        points_to_warp(points, device), points_to_warp(queries, device), k=1, backend=backend
    )
    distances_kd, indices_kd = KDTree(base).query(queries)
    indices_np = indices_wp.numpy()
    assert np.array_equal(indices_np % base.shape[0], indices_kd)
    assert np.allclose(distances_wp.numpy(), distances_kd, rtol=1e-5, atol=1e-5)
    gathered = np.linalg.norm(points[indices_np] - queries, axis=-1)
    assert np.allclose(gathered, distances_wp.numpy(), rtol=1e-6, atol=1e-6)


def test_knn_sorted_insert_rejects_nan_instead_of_writing_past_its_row(device: str):
    """
    Not a library comparison: no reference can observe an out-of-bounds kernel write.

    ``knn_sorted_insert`` admits a candidate on two comparisons and then places it with
    ``binary_search_index`` (``searchsorted(side="right")``) plus ``array_shift_insert``. Every
    comparison against a NaN is false, so a NaN distance passes *both* admissions (``NaN > radius``
    and ``NaN >= inf`` are each false), the search's ``values[mid] > value`` probe never fires, and
    it returns ``n`` -- whereupon ``array_shift_insert`` writes ``row[n]``, one element past the
    caller's ``k``-wide row.

    A NaN query reaches it: ``wp.hash_grid_query`` clamps a NaN centre into the guard region and
    enumerates a real cell, and ``knn_linear_scan`` walks the whole cloud unconditionally, so every
    candidate arrives with ``d`` NaN. Only the global-memory row path is exposed -- the register-row
    kernels bound their carry by ``row_size`` -- so ``k`` must exceed the largest
    ``KNN_ROW_BUCKETS`` entry, which is what makes this a kernel-level test rather than a
    ``query_nearest`` one: the public call allocates exactly ``(m, k)``, so the overrun of the last
    query's row lands past the whole allocation and is invisible from Python (host-heap corruption
    on the CPU device).

    The canary is the second row of a two-row output with **one** thread launched, so nothing is
    entitled to touch it. Mutation probe: deleting the ``wp.isnan`` guard from
    ``knn_sorted_insert`` fails the two canary asserts on both devices, with row 1 holding the NaN
    and the offending point index; the ``row0`` assert passes either way, so it is the canary that
    carries this test and not the answer.
    """
    k = max(kernel_neighbors.KNN_ROW_BUCKETS) + 6
    rng = np.random.default_rng(0)
    points = rng.random((200, 3), dtype=np.float32) * 0.1
    points_wp = points_to_warp(points, device)
    grid = wp.HashGrid(16, 16, 16, device=device)
    grid.build(points_wp, 0.05)

    indices_wp = odt.empty_2d((2, k), wp.int32, device=device)
    distances_wp = odt.empty_2d((2, k), wp.float32, device=device)
    indices_wp.fill_(-7)
    distances_wp.fill_(-7.0)
    queries_wp = points_to_warp(np.full((1, 3), np.nan, dtype=np.float32), device)
    wp.launch(
        kernel_neighbors.query_hashgrid_nearest_neighbors,
        dim=1,
        inputs=[
            points_wp,
            queries_wp,
            grid.id,
            wp.int32(k),
            wp.float32(1e30),
            None,  # no per-row radius
            wp.float32(0.05),
            wp.float32(1.0),
            wp.vec3(0.0, 0.0, 0.0),
            wp.vec3(0.1, 0.1, 0.1),
            wp.int32(0),  # no deferral: this global-row kernel serves k above every bucket
            kernel_neighbors.START_OFF,
            None,
            None,  # index order
            wp.int32(1),  # one thread for the one query
            wp.zeros(1, dtype=wp.int32, device=device),
            indices_wp,
            distances_wp,
        ],
        device=device,
    )
    # A NaN query matches nothing, which is the answer the row itself should carry.
    assert np.array_equal(distances_wp.numpy()[0], np.full(k, np.inf, dtype=np.float32))
    # The canary: no thread was launched over row 1, so it must still hold the fill.
    assert np.array_equal(distances_wp.numpy()[1], np.full(k, -7.0, dtype=np.float32))
    assert np.array_equal(indices_wp.numpy()[1], np.full(k, -7, dtype=np.int32))


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parametrize("k", [1, 2])
def test_query_nearest_empty(device: str, backend: Literal["bvh", "hashgrid"], k: int):
    """
    Class A on the shape, against ``KDTree.query``: a degenerate input keeps its rank.

    ``query_nearest`` collapses the trailing axis at ``k == 1``, exactly as ``KDTree.query`` does,
    so the rank is a function of ``k`` and the form of ``queries`` alone -- never of whether an
    answer was found. Both degenerate inputs used to bypass that collapse and come back rank-2 at
    ``k == 1`` while every populated call returned rank-1, so ``indices[i]`` was a scalar on an
    ordinary cloud and a length-1 row on an empty one.

    **``k`` is the parametrization because ``k = 2`` was this test's hardcoded value and is the one
    value that cannot see the defect.** The mutation probe is the fix itself: routing the two early
    returns back through ``odt.empty_2d`` / an unshaped ``_empty_nearest`` fails all four ``k == 1``
    cells on the rank asserts below, and leaves every ``k == 2`` cell passing.

    Class B on the values, one named difference: a slot with no neighbour is ``-1`` here and the
    tree size (so ``0`` for an empty cloud) in SciPy, which is why only the distances are compared
    element-wise.
    """
    rng = np.random.default_rng(0)
    points = rng.random((10, 3), dtype=np.float32)
    empty = np.empty((0, 3), dtype=np.float32)

    points_wp = points_to_warp(points, device)
    empty_points_wp = warp_empty(0, wp.vec3, device)
    empty_queries_wp = warp_empty(0, wp.vec3, device)
    query_wp = wp.vec3(points[0][0], points[0][1], points[0][2])
    queries_wp = points_to_warp(points[-3:], device)
    query_nearest = partial(od.neighbors.query_nearest, backend=backend)

    # A single `wp.vec3` query is rank-1 of length k whatever k is -- SciPy returns a 0-d scalar at
    # k == 1 instead, the one place the two conventions differ, since Warp has no 0-d array.
    indices, distances = query_nearest(empty_points_wp, query_wp, k=k)
    assert np.array_equal(indices.numpy(), -np.ones(k))
    assert np.array_equal(distances.numpy(), np.full(k, np.inf))

    # The anchor: whatever rank a populated call returns is the rank both degenerate calls owe.
    populated_distances_np = np.asarray(KDTree(points).query(points[-3:], k=k)[0])
    indices, distances = query_nearest(points_wp, queries_wp, k=k)
    assert indices.shape == populated_distances_np.shape
    assert distances.shape == populated_distances_np.shape

    for points_arg, queries_arg, points_np, queries_np in (
        (empty_points_wp, queries_wp, empty, points[-3:]),
        (points_wp, empty_queries_wp, points, empty),
    ):
        distances_np = np.asarray(KDTree(points_np).query(queries_np, k=k)[0])
        indices, distances = query_nearest(points_arg, queries_arg, k=k)
        assert indices.shape == distances_np.shape
        assert distances.shape == distances_np.shape
        assert np.array_equal(distances.numpy(), distances_np.astype(np.float32))
        assert np.array_equal(indices.numpy(), np.full(distances_np.shape, -1, dtype=np.int32))


@pytest.mark.parametrize(
    ("radii_np", "error", "match"),
    [
        pytest.param(np.ones(8, dtype=np.float64), TypeError, "must be float32", id="float64"),
        pytest.param(np.ones(7, dtype=np.float32), ValueError, r"must be \(8,\)", id="short"),
    ],
)
def test_query_nearest_rejects_a_mismatched_radius_array(
    device: str, radii_np: np.ndarray, error: type[Exception], match: str
) -> None:
    """Not a library comparison: a per-query ``max_radius`` is one ``float32`` a query row."""
    points_wp = points_to_warp(np.random.default_rng(0).random((8, 3), dtype=np.float32), device)
    radii_wp = wp.array(radii_np, dtype=wp.dtype_from_numpy(radii_np.dtype), device=device)
    with pytest.raises(error, match=match):
        od.neighbors.query_nearest(points_wp, points_wp, k=2, max_radius=radii_wp)


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        pytest.param({"k": 0}, "k must be >= 1", id="k-zero"),
        pytest.param({"k": 2, "max_radius": -1.0}, "max_radius must be >= 0", id="max-radius"),
        pytest.param({"k": 1, "initial_radius": -1.0}, "initial_radius", id="initial-radius"),
    ],
)
def test_query_nearest_rejects_bad_parameters(
    device: str, backend: Literal["bvh", "hashgrid"], kwargs: dict[str, float], match: str
) -> None:
    """
    Not a library comparison: ``k``, ``max_radius`` and ``initial_radius`` guards, on both backends.

    ``KDTree.query`` rejects ``k=0`` as well; the claim is ordito's own message, raised before any
    index is built.
    """
    points_wp = points_to_warp(np.random.default_rng(0).random((8, 3), dtype=np.float32), device)
    query_nearest = cast("Callable[..., object]", od.neighbors.query_nearest)
    with pytest.raises(ValueError, match=match):
        query_nearest(points_wp, points_wp, backend=backend, **kwargs)


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parametrize("k", [1, 3])
def test_query_nearest_initial_radius_invariance(
    device: str, backend: Literal["bvh", "hashgrid"], k: int
):
    """
    ``initial_radius`` is a speed knob: every value must give byte-identical output.

    The three values exercise all three loop paths — the default estimate (usually one certified
    scan), ``inf`` (one forced complete scan), and a radius far too small (repeated geometric
    growth, which is also the case that would double-insert if a scan forgot to reset its row).
    """
    rng = np.random.default_rng(5)
    points = rng.random((400, 3), dtype=np.float32) * 3.0
    queries = rng.random((60, 3), dtype=np.float32) * 3.0
    diagonal = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))

    points_wp = points_to_warp(points, device)
    queries_wp = points_to_warp(queries, device)
    query_nearest = partial(od.neighbors.query_nearest, backend=backend)

    reference_indices_wp, reference_distances_wp = query_nearest(points_wp, queries_wp, k=k)
    for initial_radius in (math.inf, 1e-6 * diagonal, 0.0):
        indices_wp, distances_wp = query_nearest(
            points_wp, queries_wp, k=k, initial_radius=initial_radius
        )
        assert np.array_equal(indices_wp.numpy(), reference_indices_wp.numpy())
        assert np.array_equal(distances_wp.numpy(), reference_distances_wp.numpy())

    query_distances_np, query_indices_np = KDTree(points).query(queries, k=k)
    assert np.array_equal(reference_indices_wp.numpy(), np.asarray(query_indices_np))
    assert np.allclose(reference_distances_wp.numpy(), query_distances_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
def test_query_nearest_clustered(device: str, backend: Literal["bvh", "hashgrid"]):
    """
    Tight clusters in a mostly empty box: the density estimate under-shoots badly on purpose.

    Queries sit in the void between clusters, so the first scans come back empty and the search
    has to grow geometrically. On the hash-grid backend the radius outruns the cell width, which
    is the path that hands off to the exact linear scan.
    """
    rng = np.random.default_rng(6)
    centers = rng.random((6, 3)) * 100.0
    points = np.concatenate([c + rng.normal(scale=0.01, size=(150, 3)) for c in centers])
    points = np.ascontiguousarray(points, dtype=np.float32)
    queries = np.ascontiguousarray(rng.random((80, 3)) * 100.0, dtype=np.float32)

    points_wp = points_to_warp(points, device)
    queries_wp = points_to_warp(queries, device)
    query_nearest = partial(od.neighbors.query_nearest, backend=backend)

    for k in (1, 5):
        indices_wp, distances_wp = query_nearest(points_wp, queries_wp, k=k)
        query_distances_np, query_indices_np = KDTree(points).query(queries, k=k)
        assert np.array_equal(indices_wp.numpy(), np.asarray(query_indices_np))
        assert np.allclose(distances_wp.numpy(), query_distances_np, rtol=1e-5, atol=1e-5)


def test_query_nearest_k1_default_takes_the_descent(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: an unconfigured ``k = 1`` query is the point tree's descent.

    Pins the dispatch, which only ``backend=None`` reaches (the descent and the grid have their
    own comparisons against ``scipy.spatial.KDTree``): with nothing chosen for the grid the call
    builds no hash grid and answers exactly as ``backend="bvh"`` does, bit for bit; an
    ``initial_radius`` keeps the grid, and so does a cloud past the size gate. On CUDA that is past
    the few or sparse queries the runs answer, whose gate is closed here.
    """
    monkeypatch.setattr(od.neighbors, "_KNN_RUNS_TO", ((1, 0),))
    rng = np.random.default_rng(14)
    points_wp = points_to_warp(rng.random((2000, 3)), device)
    queries_wp = points_to_warp(rng.random((600, 3)), device)
    grids: list[int] = []
    build_grid = cast("Callable[..., wp.HashGrid]", od.neighbors.hashgrid_from_points)

    def counting_grid(*args: object, **kwargs: object) -> wp.HashGrid:
        grids.append(1)
        return build_grid(*args, **kwargs)

    monkeypatch.setattr(od.neighbors, "hashgrid_from_points", counting_grid)
    indices_wp, distances_wp = od.neighbors.query_nearest(points_wp, queries_wp)
    assert not grids
    indices_bvh, distances_bvh = od.neighbors.query_nearest(points_wp, queries_wp, backend="bvh")
    assert np.array_equal(indices_wp.numpy(), indices_bvh.numpy())
    assert np.array_equal(distances_wp.numpy(), distances_bvh.numpy())
    od.neighbors.query_nearest(points_wp, queries_wp, initial_radius=0.05)
    assert len(grids) == 1
    monkeypatch.setattr(od.neighbors, "_nearest_descends", lambda *_args: False)
    od.neighbors.query_nearest(points_wp, queries_wp)
    assert len(grids) == 2


def _count_runs_searches(monkeypatch: pytest.MonkeyPatch, calls: list[Any], entry: object) -> None:
    """Append ``entry`` to ``calls`` at every search of the points' runs of boxes (CUDA only)."""
    search = od.neighbors._nearest_in_runs  # pyright: ignore[reportPrivateUsage]

    def counting_search(*args: Any) -> None:
        calls.append(entry)
        search(*args)

    monkeypatch.setattr(od.neighbors, "_nearest_in_runs", counting_search)


@pytest.mark.parametrize("ordered", [False, True])
def test_query_nearest_defers_far_rows_to_a_closest_point_query(
    device: str, ordered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``scipy.spatial.KDTree``: a ``k = 1`` row the grid gives up on is still exact.

    The hash-grid backend hands a row it cannot certify within its widest walk to a nearest-point
    descent of a point tree, which builds a ``wp.Bvh``, or on CUDA to the tree of boxes over runs
    of the points (``_nearest_in_runs``). Counting those is what makes the
    comparison non-vacuous: the displaced queries must reach the second pass and the on-cloud ones
    must not, or the test is checking the grid twice. ``max_radius`` is honoured on the deferred
    rows too -- a row whose nearest point is out of range comes back unfilled. ``ordered`` takes
    the grid and its finish in Hilbert order.
    """
    if ordered:
        _order_every_search(monkeypatch)
    rng = np.random.default_rng(12)
    points_np = rng.random((4000, 3), dtype=np.float32)
    far_np = np.ascontiguousarray(points_np[:500] + 5.0, dtype=np.float32)
    near_np = np.ascontiguousarray(points_np[:500] + 1e-4, dtype=np.float32)
    points_wp = points_to_warp(points_np, device)
    builds = []
    original = cast("Callable[..., None]", wp.Bvh.__init__)

    def counting_init(self: wp.Bvh, *args: object, **kwargs: object) -> None:
        builds.append(1)
        original(self, *args, **kwargs)

    _count_runs_searches(monkeypatch, builds, 1)
    wp.Bvh.__init__ = counting_init
    try:
        for queries_np, expect_deferral in ((far_np, True), (near_np, False)):
            builds.clear()
            indices_wp, distances_wp = od.neighbors.query_nearest(
                points_wp, points_to_warp(queries_np, device), k=1, backend="hashgrid"
            )
            assert bool(builds) == expect_deferral
            distances_np, indices_np = KDTree(points_np).query(queries_np, k=1)
            assert np.array_equal(indices_wp.numpy(), indices_np)
            assert np.allclose(distances_wp.numpy(), distances_np, rtol=1e-5, atol=1e-5)
        builds.clear()
        cap = float(np.median(KDTree(points_np).query(far_np, k=1)[0]))
        indices_wp, distances_wp = od.neighbors.query_nearest(
            points_wp, points_to_warp(far_np, device), k=1, backend="hashgrid", max_radius=cap
        )
        assert builds
    finally:
        wp.Bvh.__init__ = original
    distances_np, indices_np = KDTree(points_np).query(far_np, k=1, distance_upper_bound=cap)
    in_range = np.isfinite(distances_np)
    assert 0 < in_range.sum() < len(far_np)  # non-vacuity: both kinds of row occur
    assert np.array_equal(indices_wp.numpy()[in_range], np.asarray(indices_np)[in_range])
    assert (indices_wp.numpy()[~in_range] == -1).all()
    assert np.isinf(distances_wp.numpy()[~in_range]).all()


@pytest.mark.parametrize("ordered", [False, True])
def test_query_nearest_defers_unfinished_rows_to_a_tree(
    device: str, ordered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``scipy.spatial.KDTree``: a ``k > 1`` row the grid defers is still exact.

    The hash grid hands every row its widest walk cannot certify to a tree, by what the walk saw:
    a row with a point inside the walk goes to the BVH's ball search seeded with its nearest
    distance (``DEFERRED_ROW``), a row whose walks came back empty to a nearest-point descent of a
    one-point-a-leaf tree that seeds the ball instead (``DEFERRED_FAR_ROW``). On CUDA both kinds go
    to the tree of boxes over runs of the points instead (``_nearest_in_runs``). Counting the two
    builds, told apart by their leaf size, and that search is what keeps each case non-vacuous,
    since a skipped pass would leave its rows marked and fail the comparison:

    * a self-query on a cloud whose density falls by two decades along one axis: the sparse end
      outgrows the walk with its nearest point at distance zero -- the BVH only;
    * the same cloud queried a little off itself: the sparse-end rows still find their nearest
      point, at a positive distance, which is the seed -- the BVH only;
    * a uniform cloud queried from a box beside it: every walk is empty -- the far tree only;
    * the same far queries on a cloud under ``_KNN_DEFER_MIN_POINTS``: nothing deferred, the rows
      take the linear scan.

    ``max_radius`` is honoured on both finishes, including rows with no point in range at all.
    ``ordered`` takes the grid and both finishes in Hilbert order.
    """
    if ordered:
        _order_every_search(monkeypatch)
    rng = np.random.default_rng(23)
    n = 20_000
    decades = 2.0 * np.log(10.0)
    x = np.log1p(rng.random(n) * np.expm1(decades)) / decades
    graded_np = np.ascontiguousarray(
        np.stack([x, 0.2 * rng.random(n), 0.2 * rng.random(n)], axis=1), dtype=np.float32
    )
    lifted_np = np.ascontiguousarray(graded_np + np.array([0.0, 0.0, 0.01]), dtype=np.float32)
    uniform_np = rng.random((n, 3), dtype=np.float32)
    far_np = np.ascontiguousarray(uniform_np[:500] * 1.5 + 2.0, dtype=np.float32)
    small_np = np.ascontiguousarray(uniform_np[:4000], dtype=np.float32)
    builds: list[str] = []
    bvh_from_points = od.neighbors.bvh_from_points

    def counting_bvh(points: wp.array[wp.vec3], leaf_size: int = 4) -> wp.Bvh:
        builds.append("far" if leaf_size == 1 else "bvh")
        return bvh_from_points(points, leaf_size)

    monkeypatch.setattr(od.neighbors, "bvh_from_points", counting_bvh)
    _count_runs_searches(monkeypatch, builds, "runs")
    is_cuda = wp.get_device(device).is_cuda
    for points_np, queries_np, expected in (
        (graded_np, graded_np, {"bvh"}),
        (graded_np, lifted_np, {"bvh"}),
        (uniform_np, far_np, {"far"}),
        (small_np, far_np, set()),
    ):
        points_wp = points_to_warp(points_np, device)
        for k in (8, 30):
            builds.clear()
            indices_wp, distances_wp = od.neighbors.query_nearest(
                points_wp, points_to_warp(queries_np, device), k=k, backend="hashgrid"
            )
            assert set(builds) == ({"runs"} if expected and is_cuda else expected)
            distances_np = KDTree(points_np).query(queries_np, k=k)[0]
            assert np.allclose(distances_wp.numpy(), distances_np, rtol=1e-5, atol=1e-6)
            # Indices through the distance they name: a float32 near-tie may order two
            # neighbours differently from the float64 tree, which the distance row cannot see.
            named = np.linalg.norm(points_np[indices_wp.numpy()] - queries_np[:, None], axis=2)
            assert np.allclose(named, distances_np, rtol=1e-5, atol=1e-6)

    for points_np, queries_np, expected, quantile in (
        (graded_np, graded_np, {"bvh"}, 0.99),
        (uniform_np, far_np, {"far"}, 0.5),
    ):
        distances_np = np.asarray(KDTree(points_np).query(queries_np, k=8)[0])
        cap = float(np.quantile(distances_np[:, -1 if quantile > 0.9 else 0], quantile))
        builds.clear()
        indices_wp, distances_wp = od.neighbors.query_nearest(
            points_to_warp(points_np, device),
            points_to_warp(queries_np, device),
            k=8,
            backend="hashgrid",
            max_radius=cap,
        )
        assert set(builds) == ({"runs"} if is_cuda else expected)
        in_range = distances_np <= cap
        assert 0 < (~in_range).sum() < in_range.size  # non-vacuity: both kinds of slot occur
        assert np.allclose(distances_wp.numpy()[in_range], distances_np[in_range], rtol=1e-5)
        assert (indices_wp.numpy()[~in_range] == -1).all()
        assert np.isinf(distances_wp.numpy()[~in_range]).all()


def test_query_nearest_grid_filling_its_table_defers_nothing(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``scipy.spatial.KDTree``: a cloud filling one hash period stays in the grid.

    A cell width at the ``extent / grid_bins`` floor makes the cloud fill one period of
    ``wp.HashGrid``'s table, so a walk stepping off one face also enumerates the opposite face's
    bucket. Those far points used to fill the rows of the queries near a face, which were then
    deferred with a ball of the cloud's width: a tree build and a near-whole-cloud search per row
    (a 1 M uniform cube at ``k = 2`` took 288 ms instead of 1.5). The walks now admit only points
    their cells can hold (``kernel_neighbors.grid_walk_reach``). Counting the tree builds is the
    bite: without the filter this case builds the BVH, with it nothing is deferred, and the answer
    is exact either way.
    """
    rng = np.random.default_rng(31)
    # A million points: fewer and the widest walk under the floor cell is shorter than a row's
    # ``k``-th distance, so rows defer by design and the count cannot tell.
    points_np = rng.random((1_000_000, 3), dtype=np.float32)
    points_wp = points_to_warp(points_np, device)
    builds: list[str] = []
    bvh_from_points = od.neighbors.bvh_from_points

    def counting_bvh(points: wp.array[wp.vec3], leaf_size: int = 4) -> wp.Bvh:
        builds.append("bvh")
        return bvh_from_points(points, leaf_size)

    monkeypatch.setattr(od.neighbors, "bvh_from_points", counting_bvh)
    # Under the floor (``extent / 128``), so the cell is the floor and the cloud fills the period.
    indices_wp, distances_wp = od.neighbors.query_nearest(
        points_wp, points_wp, k=4, backend="hashgrid", initial_radius=0.004
    )
    assert builds == []
    distances_np = KDTree(points_np).query(points_np, k=4)[0]
    assert np.allclose(distances_wp.numpy(), distances_np, rtol=1e-5, atol=1e-6)
    named = np.linalg.norm(points_np[indices_wp.numpy()] - points_np[:, None], axis=2)
    assert np.allclose(named, distances_np, rtol=1e-5, atol=1e-6)


def test_query_nearest_samples_its_start_radius(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``backend="bvh"``: a grid search started from a sampled radius is exact.

    From ``_KNN_START_SAMPLE_MIN_QUERIES`` queries the grid walk starts at a quantile of a sample's
    neighbour counts rather than at the volume estimate (``kernel_neighbors.knn_start_sample``);
    the gate is lowered here to reach it on small clouds. The sample's histogram is read back to
    keep each case non-vacuous: on a 100 k-point sphere's surface sample, where the estimate is two
    to three times the answer's radius (the ratio grows with the point count), it moves the start
    (fewer than a tenth of the rows land past the fractions, so the 0.9 quantile is one of them),
    and on a solid cube and on queries far off the sphere it leaves it (more than a tenth do). The
    comparison is bitwise: the BVH and the grid form the same float32 distances.
    """
    rng = np.random.default_rng(29)
    n = 100_000
    sphere_np = rng.normal(size=(n, 3)).astype(np.float32)
    sphere_np /= np.linalg.norm(sphere_np, axis=1, keepdims=True)
    far_np = np.ascontiguousarray(sphere_np[: n // 5] * 1.5, dtype=np.float32)
    cube_np = rng.random((n, 3), dtype=np.float32)
    histograms: list[wp.array[wp.int32]] = []

    def capturing(real_launch: Callable[..., object]):
        def capturing_launch(*args: object, **kwargs: object):
            if kwargs.get("kernel", args[0] if args else None) is kernel_neighbors.knn_start_sample:
                histograms.append(cast("list[wp.array[wp.int32]]", kwargs["inputs"])[-1])
            return real_launch(*args, **kwargs)

        return capturing_launch

    monkeypatch.setattr(od.neighbors, "_KNN_START_SAMPLE_MIN_QUERIES", 1)
    monkeypatch.setattr(_launch, "launch", capturing(_launch.launch))
    monkeypatch.setattr(wp, "launch", capturing(wp.launch))
    beyond = kernel_neighbors.START_BEYOND
    for points_np, queries_np, moves in (
        (sphere_np, sphere_np[: n // 5], True),
        (cube_np, cube_np[: n // 5], False),
        (sphere_np, far_np, False),
    ):
        points_wp, queries_wp = (
            points_to_warp(points_np, device),
            points_to_warp(queries_np, device),
        )
        for k in (4, 16, 32):
            histograms.clear()
            indices_wp, distances_wp = od.neighbors.query_nearest(
                points_wp, queries_wp, k=k, backend="hashgrid"
            )
            # ``_launch.launch`` may forward to the patched ``wp.launch``: one launch, two records.
            assert len({id(histogram) for histogram in histograms}) == 1
            histogram_np = histograms[0].numpy()
            assert histogram_np.sum() == kernel_neighbors.START_SAMPLE_ROWS
            assert bool(histogram_np[beyond] < 0.1 * histogram_np.sum()) is moves
            bvh_indices_wp, bvh_distances_wp = od.neighbors.query_nearest(
                points_wp, queries_wp, k=k, backend="bvh"
            )
            assert np.array_equal(distances_wp.numpy(), bvh_distances_wp.numpy())
            # Indices through the distance they name: a tie may list two neighbours either way.
            named = np.linalg.norm(points_np[indices_wp.numpy()] - queries_np[:, None], axis=2)
            assert np.allclose(named, bvh_distances_wp.numpy(), rtol=1e-6, atol=1e-7)
            assert bvh_indices_wp.shape == indices_wp.shape


@pytest.mark.parametrize("cell_scale", [0.4, 1.0, 2.5])
def test_query_ball_by_warps(
    device: str, cell_scale: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``backend="bvh"``: the balls a CUDA warp answers together are the same balls.

    ``_common.WARP_BALL_MIN_QUERIES`` gates the ``*_together`` kernels and is lowered here. Counts
    and rows (as sets) are exact, the distances bitwise and the sums at tolerance, over cells finer
    and coarser than the radius, clouds whose balls hold from one point to a thousand (many times
    the warp's buffer), queries off the cloud and too far apart to be taken together, a query count
    that is no multiple of the warp's, a NaN query and a zero radius.
    """
    rng = np.random.default_rng(41)
    n = 6_011
    graded_np = rng.normal(size=(n, 3))
    graded_np /= np.linalg.norm(graded_np, axis=1, keepdims=True)
    graded_np[:, :2] *= (0.1 + np.abs(graded_np[:, 2:])) ** 2
    stacked_np = np.vstack([rng.random((n, 3)), np.full((1000, 3), 0.5)])
    near_np = graded_np + rng.normal(scale=0.05, size=graded_np.shape)
    near_np[77] = np.nan
    launched: list[str] = []

    def recording(real_launch: Callable[..., object]):
        def recording_launch(*args: object, **kwargs: object):
            kernel = kwargs.get("kernel", args[0] if args else None)
            launched.append(cast("wp.Kernel", kernel).key)
            return real_launch(*args, **kwargs)

        return recording_launch

    monkeypatch.setattr(od._common, "WARP_BALL_MIN_QUERIES", 1)
    monkeypatch.setattr(_launch, "launch", recording(_launch.launch))
    counts_seen: list[int] = []
    for points_np, queries_np, radii in (
        (graded_np, graded_np, (0.0, 0.02, 0.2)),
        (stacked_np, stacked_np, (0.05, 0.15)),
        (graded_np, near_np, (0.1,)),
        (graded_np, 3.0 * graded_np[::7], (0.1, 2.5)),
    ):
        points_wp = points_to_warp(points_np.astype(np.float32), device)
        queries_wp = points_to_warp(queries_np.astype(np.float32), device)
        # A NaN query has no neighbor on the grid; the BVH's sphere test accepts every point.
        bvh_queries_np = np.where(np.isnan(queries_np), 1e6, queries_np).astype(np.float32)
        bvh_queries_wp = points_to_warp(bvh_queries_np, device)
        directions_np = rng.normal(size=queries_np.shape).astype(np.float32)
        directions_wp = points_to_warp(directions_np, device)
        for radius in radii:
            grid = od.neighbors.hashgrid_from_points(points_wp, max(radius, 0.02) * cell_scale)
            counts_np = od.neighbors.query_ball_count(
                points_wp, queries_wp, radius, accelerator=grid
            ).numpy()
            indices, distances, offsets = od.neighbors.query_ball_with_offsets(
                points_wp, queries_wp, radius, accelerator=grid
            )
            sums, sum_counts = od.neighbors.query_ball_sum(
                points_wp, queries_wp, radius, directions=directions_wp, accelerator=grid
            )
            bvh_indices, bvh_distances, bvh_offsets = od.neighbors.query_ball_with_offsets(
                points_wp, bvh_queries_wp, radius, backend="bvh"
            )
            bvh_sums, _ = od.neighbors.query_ball_sum(
                points_wp, bvh_queries_wp, radius, directions=directions_wp, backend="bvh"
            )
            offsets_np = offsets.numpy()
            assert np.array_equal(offsets_np, bvh_offsets.numpy())
            assert np.array_equal(counts_np, np.diff(offsets_np))
            assert np.array_equal(sum_counts.numpy(), counts_np)
            # The rounding of a float32 sum follows its terms, not their cancelled total.
            scale = max(1.0, radius * int(counts_np.max()))
            assert np.allclose(sums.numpy(), bvh_sums.numpy(), rtol=1e-5, atol=1e-5 * scale)
            rows_np = np.repeat(np.arange(len(queries_np)), counts_np)
            order = np.lexsort((indices.numpy(), rows_np))
            bvh_order = np.lexsort((bvh_indices.numpy(), rows_np))
            assert np.array_equal(indices.numpy()[order], bvh_indices.numpy()[bvh_order])
            assert np.array_equal(distances.numpy()[order], bvh_distances.numpy()[bvh_order])
            counts_seen += [int(counts_np.min()), int(counts_np.max())]
    assert min(counts_seen) == 0
    assert max(counts_seen) > 1000
    for name in ("query_ball_count", "query_ball_sum", "query_ball_neighbors"):
        assert (f"{name}_together" in launched) == wp.get_device(device).is_cuda


def _nearest_cases(k: int) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    """
    Clouds and queries a k-nearest search gets wrong in different ways, as float32 rows.

    A surface whose density falls off a hundredfold, a solid cube, a lattice of exact ties, a stack
    of coincident points, queries on, off and far from the cloud, one of them NaN, and shells whose
    points lie within a few float32 steps of one distance from the queries at their centres. The
    third entry says whether queries lie close enough together, for their ``k``, that a warp sharing
    one neighbourhood answers most of them.
    """
    rng = np.random.default_rng(37)
    n = 20_011
    graded_np = rng.normal(size=(n, 3))
    graded_np /= np.linalg.norm(graded_np, axis=1, keepdims=True)
    graded_np[:, :2] *= (0.1 + np.abs(graded_np[:, 2:])) ** 2
    cube_np = rng.random((n, 3))
    axis = np.arange(27.0)
    lattice_np = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    stacked_np = np.vstack([cube_np, np.full((1000, 3), 0.5)])
    near_np = graded_np + rng.normal(scale=0.01, size=graded_np.shape)
    near_np[77] = np.nan
    centers_np = rng.random((100, 3)).astype(np.float32)
    shells_np = rng.normal(size=(100, 200, 3))
    shells_np *= 0.01 / np.linalg.norm(shells_np, axis=2, keepdims=True)
    shells_np = (shells_np + centers_np[:, None]).reshape(-1, 3)
    return [
        (points_np.astype(np.float32), queries_np.astype(np.float32), dense)
        for points_np, queries_np, dense in (
            (graded_np, graded_np, True),
            (cube_np, cube_np, True),
            (lattice_np, lattice_np, 9 <= k < 64),
            (stacked_np, stacked_np, True),
            (graded_np, near_np, True),
            (shells_np, np.repeat(centers_np, 64, axis=0), False),
            (graded_np, 3.0 * graded_np[:6001], False),
        )
    ]


def _assert_rows_equal_the_bvhs(
    points_np: np.ndarray,
    queries_np: np.ndarray,
    k: int,
    max_radius: float | wp.array[wp.float32],
    rows: tuple[odt.ArrayNd, odt.ArrayNd],
    device: str,
) -> None:
    """
    Assert a k-nearest answer has the ``backend="bvh"`` distances to the bit.

    Its indices are compared through the distance they name, since a tie may be listed either way,
    and each row must name a point once.
    """
    indices_np, distances_np = (rows_wp.numpy().reshape(len(queries_np), k) for rows_wp in rows)
    _, bvh_distances_wp = od.neighbors.query_nearest(
        points_to_warp(points_np, device),
        points_to_warp(queries_np, device),
        k=k,
        backend="bvh",
        max_radius=max_radius,
    )
    assert np.array_equal(distances_np, bvh_distances_wp.numpy().reshape(distances_np.shape))
    found = indices_np >= 0
    assert np.array_equal(found, np.isfinite(distances_np))
    named = np.linalg.norm(points_np[indices_np] - queries_np[:, None], axis=2)
    assert np.allclose(named[found], distances_np[found], rtol=1e-5, atol=1e-6)
    ranked = np.sort(np.where(found, indices_np, -1 - np.arange(k)), axis=1)
    assert np.all(ranked[:, 1:] != ranked[:, :-1])


@pytest.mark.parametrize("k", [1, 2, 9, 32, 33, 64])
def test_query_nearest_in_runs(device: str, k: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Class A, against ``backend="bvh"``: a search of the points' runs of boxes is exact.

    ``_KNN_RUNS_TO`` gates it and is opened here for every query count. Besides ``_nearest_cases``:
    clouds of one run, of one box and fewer points than ``k``, a cloud of three levels of boxes, and
    points that are not finite, which no query may name. The comparison is bitwise. On the CPU
    device the unconfigured search is the grid's or the descent's, so there the test compares
    backends only.
    """
    monkeypatch.setattr(od.neighbors, "_KNN_RUNS_TO", ((1, 1 << 30),))
    searches: list[Any] = []
    _count_runs_searches(monkeypatch, searches, 1)
    rng = np.random.default_rng(41)
    few_np = rng.random((1100, 3), dtype=np.float32)
    many_np = rng.random((40_003, 3), dtype=np.float32) * np.array(
        [1.0, 1.0, 0.01], dtype=np.float32
    )
    broken_np = few_np.copy()
    broken_np[[3, 500]] = np.nan
    broken_np[901] = np.inf
    cases = [(points_np, queries_np) for points_np, queries_np, _ in _nearest_cases(k)]
    cases += [(few_np[:count], few_np) for count in (1, 7, 32, 33, 1023, 1100)]
    cases.append((many_np, many_np))
    if wp.get_device(device).is_cuda:
        # The hash grid cannot size its cells to a cloud with a point at infinity.
        cases.append((broken_np, few_np))
    for points_np, queries_np in cases:
        points_wp = points_to_warp(points_np, device)
        queries_wp = points_wp if queries_np is points_np else points_to_warp(queries_np, device)
        radii_np = rng.uniform(-0.01, 0.2, len(queries_np)).astype(np.float32)
        for max_radius in (math.inf, 0.05, wp.array(radii_np, dtype=wp.float32, device=device)):
            searches.clear()
            rows = od.neighbors.query_nearest(points_wp, queries_wp, k=k, max_radius=max_radius)
            assert len(searches) == int(wp.get_device(device).is_cuda)
            _assert_rows_equal_the_bvhs(points_np, queries_np, k, max_radius, rows, device)


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("k", [1, 2, 9, 16, 30, 33, 64])
def test_query_nearest_by_shared_neighborhoods(
    device: str, k: int, sampled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``backend="bvh"``: rows a CUDA warp answers from one gathered box are exact.

    ``_KNN_SHARED_FROM`` gates ``kernel_neighbors.shared_nearest_kernel``; it is lowered here to
    reach it on small clouds. ``_nearest_cases`` holds what the pass must get right or hand over (a
    reach that shrinks in places and is too short in others, points no box holds, a query count
    that is no multiple of the warp's). The comparison is bitwise, and the count of rows left over
    keeps it non-vacuous: but for the far queries, and the lattice at the narrowest and widest
    rows, the warps answer a third or more of them. On the CPU device the walk alone answers, so
    there the test compares two backends only.
    """
    rng = np.random.default_rng(38)
    left_counts: list[wp.array[wp.int32]] = []
    shared_kernel = kernel_neighbors.shared_nearest_kernel(k)

    def capturing(real_launch: Callable[..., object]):
        def capturing_launch(*args: object, **kwargs: object):
            if kwargs.get("kernel", args[0] if args else None) is shared_kernel:
                left_counts.append(cast("list[wp.array[wp.int32]]", kwargs["inputs"])[-4])
            return real_launch(*args, **kwargs)

        return capturing_launch

    monkeypatch.setattr(od.neighbors, "_KNN_SHARED_FROM", ((1, 1),))
    if sampled:
        monkeypatch.setattr(od.neighbors, "_KNN_START_SAMPLE_MIN_QUERIES", 1)
    monkeypatch.setattr(_launch, "launch", capturing(_launch.launch))
    monkeypatch.setattr(wp, "launch", capturing(wp.launch))
    for points_np, queries_np, dense in _nearest_cases(k):
        points_wp = points_to_warp(points_np, device)
        queries_wp = points_to_warp(queries_np, device)
        radii_np = rng.uniform(0.0, 0.2, len(queries_np)).astype(np.float32)
        for max_radius in (math.inf, 0.05, wp.array(radii_np, dtype=wp.float32, device=device)):
            left_counts.clear()
            rows = od.neighbors.query_nearest(
                points_wp, queries_wp, k=k, backend="hashgrid", max_radius=max_radius
            )
            if wp.get_device(device).is_cuda:
                left = int(left_counts[0].numpy()[0])
                if dense and max_radius is math.inf:
                    assert left < 0.7 * len(queries_np)
            _assert_rows_equal_the_bvhs(points_np, queries_np, k, max_radius, rows, device)


@pytest.mark.parametrize("path", ["runs", "shared", "walk", "bvh"])
@pytest.mark.parametrize("k", [1, 2, 30, 64, 70])
def test_query_nearest_without_distances(
    device: str, k: int, path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: ``return_distances=False`` names the neighbours the full answer does.

    The gates are moved to reach each search in turn over ``_nearest_cases`` (far and crowded
    queries, ties, a NaN query), at the widths where a CUDA search holds no distances and at those
    where it still does. The tables asked for say which: without them the kernels skip a write, and
    decide a row the shared pass cannot settle, from what they hold in registers.
    """
    never, always = ((1, 0),), ((1, 1 << 30),)
    monkeypatch.setattr(od.neighbors, "_KNN_RUNS_TO", always if path == "runs" else never)
    monkeypatch.setattr(
        od.neighbors, "_KNN_SHARED_FROM", ((1, 1 if path == "shared" else 1 << 30),)
    )
    tables: list[tuple[int, ...]] = []
    real_empty = odt.empty_2d

    def recording_empty(shape: tuple[int, int], dtype: Any, **kwargs: Any) -> Any:
        if dtype is wp.float32:
            tables.append(shape)
        return real_empty(shape, dtype, **kwargs)

    monkeypatch.setattr(odt, "empty_2d", recording_empty)
    backend = "bvh" if path == "bvh" else None
    is_cuda = wp.get_device(device).is_cuda
    skips = is_cuda and 1 < k <= 64
    # The CPU's kernels write both tables whatever is asked, so one cloud pins its shaping.
    for points_np, queries_np, _ in _nearest_cases(k)[: None if is_cuda else 1]:
        points_wp = points_to_warp(points_np, device)
        queries_wp = points_to_warp(queries_np, device)
        for max_radius in (math.inf, 0.05):
            tables.clear()
            indices_wp = od.neighbors.query_nearest(
                points_wp,
                queries_wp,
                k,
                backend=backend,
                max_radius=max_radius,
                return_distances=False,
            )
            assert tables[0] == (0 if skips else len(queries_np), k)
            full_wp, _ = od.neighbors.query_nearest(
                points_wp, queries_wp, k, backend=backend, max_radius=max_radius
            )
            assert indices_wp.shape == full_wp.shape
            assert np.array_equal(indices_wp.numpy(), full_wp.numpy())


@pytest.mark.parametrize("k", [1, 3])
def test_query_nearest_without_distances_keeps_the_rank(device: str, k: int) -> None:
    """Not a library comparison: the indices alone have the rank of the pair's, found or not."""
    points_wp = points_to_warp(np.eye(3, dtype=np.float32), device)
    none_wp = wp.empty(0, dtype=wp.vec3, device=device)
    for points, queries in (
        (points_wp, points_wp),
        (points_wp, wp.vec3(0.9, 0.0, 0.0)),
        (none_wp, points_wp),
        (points_wp, none_wp),
    ):
        indices_wp = od.neighbors.query_nearest(points, queries, k, return_distances=False)
        full_wp, _ = od.neighbors.query_nearest(points, queries, k)
        assert indices_wp.shape == full_wp.shape
        assert np.array_equal(indices_wp.numpy(), full_wp.numpy())


@pytest.mark.parametrize("cloud", ["outliers", "clump"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("k", [2, 4, 30])
def test_query_nearest_hands_over_crowded_cells(
    device: str, k: int, shared: bool, cloud: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against ``backend="bvh"``: a cloud that crowds a few cells of its grid is exact.

    Outliers a thousand radii off, or a clump of half the points, leave the queries beside them
    thousands of points a cell. The gates are moved to reach the grid's walk and the shared pass on
    a small cloud; on CUDA both hand such rows to the runs, which the width of the launch over them
    checks.
    """
    monkeypatch.setattr(od.neighbors, "_KNN_RUNS_TO", ((1, 0),))
    monkeypatch.setattr(od.neighbors, "_KNN_SHARED_FROM", ((1, 1 if shared else 1 << 30),))
    monkeypatch.setattr(od.neighbors, "_KNN_START_SAMPLE_MIN_QUERIES", 1)
    rng = np.random.default_rng(45)
    # The CPU's walk reads the crowded cells through.
    n = 30_000 if wp.get_device(device).is_cuda else 3_000
    if cloud == "outliers":
        points_np = rng.normal(size=(n, 3))
        points_np /= np.linalg.norm(points_np, axis=1, keepdims=True)
        points_np[:10] *= 1000.0
    else:
        points_np = np.vstack([rng.random((n // 2, 3)), 1e-3 * rng.random((n // 2, 3))])
        points_np = rng.permutation(points_np)
    points_np = points_np.astype(np.float32)
    points_wp = points_to_warp(points_np, device)
    runs_kernel = kernel_box_runs.nearest_in_runs_kernel(k)
    handed: list[int] = []
    real_launch = _launch.launch

    def counting_launch(kernel: Any, *args: Any, **kwargs: Any) -> object:
        if kernel is runs_kernel:
            handed.append(kwargs["dim"] // kernel_box_runs.RUN_ITEMS)
        return real_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(_launch, "launch", counting_launch)
    rows = od.neighbors.query_nearest(points_wp, points_wp, k=k)
    if wp.get_device(device).is_cuda:
        assert sum(handed) > n // 4
    _assert_rows_equal_the_bvhs(points_np, points_np, k, math.inf, rows, device)


def test_query_nearest_descends_for_a_large_cloud_off_the_points(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A, against SciPy's k-d tree: near and far query sets past the shared pass's gate.

    The gates are lowered to reach the choice on a small cloud. On CUDA the far set takes the point
    tree's descent and the near one does not, which is what the counted trees check.
    """
    monkeypatch.setattr(od.neighbors, "_KNN_SHARED_FROM", ((1, 1),))
    monkeypatch.setattr(od.neighbors, "_KNN_RUNS_TO", ((1, 0),))
    monkeypatch.setattr(od.neighbors, "_KNN_START_SAMPLE_MIN_QUERIES", 1)
    monkeypatch.setattr(od.neighbors, "_nearest_descends", lambda *_args: False)
    trees: list[object] = []
    real_tree = od.neighbors.searched_cloud

    def counting_tree(*args: Any) -> _common.SearchedCloud:
        trees.append(args)
        return real_tree(*args)

    monkeypatch.setattr(od.neighbors, "searched_cloud", counting_tree)
    rng = np.random.default_rng(43)
    points_np = rng.random((6000, 3), dtype=np.float32)
    points_wp = points_to_warp(points_np, device)
    for offset, descends in ((0.001, 0), (5.0, 1)):
        queries_np = (points_np + np.float32(offset)).astype(np.float32)
        trees.clear()
        _, distances_wp = od.neighbors.query_nearest(points_wp, points_to_warp(queries_np, device))
        if wp.get_device(device).is_cuda:
            assert len(trees) == descends
        distances_np, _ = KDTree(points_np).query(queries_np)
        assert np.allclose(distances_wp.numpy().ravel(), distances_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("n_points", [2, 8, 9, 33, 20000])
def test_point_tree_from_its_leaves_answers_alike(
    device: str, monkeypatch: pytest.MonkeyPatch, n_points: int
) -> None:
    """
    Ordito against ordito, then Class A against SciPy's k-d tree: the two climbs of a point tree.

    They build one tree, so even the neighbour named among coincident points is the same. The cloud
    holds a clump, whose equal codes only positions part, and a point that is not finite.
    """
    rng = np.random.default_rng(107)
    points_np = rng.random((n_points, 3), dtype=np.float32)
    points_np[: n_points // 3] = points_np[0]
    if n_points > 8:
        points_np[n_points // 2] = np.nan
    finite_np = np.isfinite(points_np).all(axis=1)
    points_wp = points_to_warp(points_np, device)
    some_wp = points_to_warp(points_np[: n_points // 2 + 1], device)
    answers: list[list[np.ndarray]] = []
    for gate in (1 << 30, 2):
        monkeypatch.setattr(_common, "_TREE_BY_LEAVES_FROM", gate)
        both = _common.nearest_both_ways(points_wp, some_wp)
        own = od.neighbors.nearest_neighbor_distance(points_wp)
        answers.append([array.numpy() for array in (*both, own)])
    for by_items, by_leaves in zip(*answers, strict=True):
        assert np.array_equal(by_items, by_leaves, equal_nan=True)
    distances_np, _ = KDTree(points_np[finite_np]).query(points_np[finite_np], k=[2])
    distances_np = np.ravel(distances_np)
    assert np.ptp(distances_np) > 1e-3 or n_points == 2
    assert np.allclose(answers[1][2][finite_np], distances_np, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
def test_query_nearest_degenerate_clouds(device: str, backend: Literal["bvh", "hashgrid"]):
    """Coincident, collinear and planar clouds: zero-extent axes must not break the search."""
    rng = np.random.default_rng(7)
    coincident_np = np.full((20, 3), 2.5, dtype=np.float32)
    collinear_np = np.zeros((60, 3), dtype=np.float32)
    collinear_np[:, 0] = np.linspace(-1.0, 1.0, 60)
    planar_np = rng.random((60, 3), dtype=np.float32)
    planar_np[:, 2] = 0.75

    query_nearest = partial(od.neighbors.query_nearest, backend=backend)
    for points in (coincident_np, collinear_np, planar_np):
        # Queries on the cloud and far outside it (the latter has an unbounded complete radius).
        queries = np.ascontiguousarray(np.vstack((points[:5], points[:5] + 40.0)), dtype=np.float32)
        points_wp = points_to_warp(points, device)
        queries_wp = points_to_warp(queries, device)

        indices_wp, distances_wp = query_nearest(points_wp, queries_wp, k=3)
        query_distances_np, _query_indices_np = KDTree(points).query(queries, k=3)
        # Coincident points tie at every slot, so compare the distances (and that the indices are
        # in range and distinct), not the arbitrary index order.
        assert np.allclose(distances_wp.numpy(), query_distances_np, rtol=1e-5, atol=1e-5)
        assert indices_wp.numpy().min() >= 0
        assert all(len(set(row.tolist())) == 3 for row in indices_wp.numpy())


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
def test_query_nearest_prebuilt_index(device: str, backend: Literal["bvh", "hashgrid"]):
    """A hoisted BVH / hash grid gives the same answer as letting the query build its own."""
    rng = np.random.default_rng(8)
    points = rng.random((300, 3), dtype=np.float32) * 2.0
    queries = rng.random((40, 3), dtype=np.float32) * 2.0
    points_wp = points_to_warp(points, device)
    queries_wp = points_to_warp(queries, device)

    k = 4
    initial_radius = od.neighbors.knn_initial_radius(points_wp, k)
    accelerator = (
        od.neighbors.bvh_from_points(points_wp)
        if backend == "bvh"
        else od.neighbors.hashgrid_from_points(points_wp, initial_radius)
    )

    # No ``backend=`` on this call: the prebuilt structure selects it by its own type, which is the
    # merged API's dispatch rule.
    indices_wp, distances_wp = od.neighbors.query_nearest(
        points_wp, queries_wp, k=k, initial_radius=initial_radius, accelerator=accelerator
    )
    built_indices_wp, built_distances_wp = od.neighbors.query_nearest(
        points_wp, queries_wp, k=k, backend=backend
    )
    assert np.array_equal(indices_wp.numpy(), built_indices_wp.numpy())
    assert np.array_equal(distances_wp.numpy(), built_distances_wp.numpy())


def test_backend_and_accelerator_must_agree(device: str) -> None:
    """
    Not a library comparison: the one new failure mode the merged query API introduced.

    ``backend`` and ``accelerator`` can disagree, and the answer is to be loud rather than to
    silently prefer one -- a caller who passes a ``wp.Bvh`` and writes ``backend="hashgrid"`` has a
    bug, not a preference. Checked on all five entry points, since each resolves the pair itself.

    The two positive branches matter as much as the raise: a prebuilt structure alone must be
    accepted (it selects the backend by its type), and a matching pair must be accepted too, or the
    guard would be rejecting correct calls.

    """
    points_wp = points_to_warp(np.random.default_rng(0).random((32, 3)), device)
    bvh = od.neighbors.bvh_from_points(points_wp)
    grid = od.neighbors.hashgrid_from_points(points_wp, 0.25)

    # Five signatures behind one loop: typed as the common call shape, not their union.
    cases = cast(
        "tuple[tuple[Callable[..., object], dict[str, object]], ...]",
        (
            (od.neighbors.query_ball, {"r": 0.25}),
            (od.neighbors.query_ball_count, {"r": 0.25}),
            (od.neighbors.query_ball_sum, {"r": 0.25, "directions": points_wp}),
            (od.neighbors.query_ball_with_offsets, {"r": 0.25}),
            (od.neighbors.query_nearest, {"k": 2}),
        ),
    )
    for query, extra in cases:
        with pytest.raises(ValueError, match="contradicts the accelerator"):
            query(points_wp, points_wp, accelerator=bvh, backend="hashgrid", **extra)
        with pytest.raises(ValueError, match="contradicts the accelerator"):
            query(points_wp, points_wp, accelerator=grid, backend="bvh", **extra)
        with pytest.raises(ValueError, match='backend must be "hashgrid" or "bvh"'):
            query(points_wp, points_wp, backend="kdtree", **extra)

        # An accelerator on its own, and a matching pair, are both fine.
        query(points_wp, points_wp, accelerator=bvh, **extra)
        query(points_wp, points_wp, accelerator=grid, backend="hashgrid", **extra)


def test_the_two_backends_agree(device: str) -> None:
    """
    Ordito against ordito: the two backends are one function, so they must answer identically.

    Not a parity assert -- scipy carries the oracle for both, in the class-A tests above. This pins
    the claim the merge rests on: ``backend`` is a *cost* choice, so a divergence here would mean
    the keyword changed the answer and the shared ``query_ball_count`` group name is a lie.
    """
    rng = np.random.default_rng(7)
    points_wp = points_to_warp(rng.random((400, 3)), device)
    queries_wp = points_to_warp(rng.random((60, 3)), device)

    counts_bvh = od.neighbors.query_ball_count(points_wp, queries_wp, 0.3, backend="bvh")
    counts_grid = od.neighbors.query_ball_count(points_wp, queries_wp, 0.3, backend="hashgrid")
    assert int(counts_bvh.numpy().sum()) > 0  # non-vacuity: the radius finds neighbours
    assert np.array_equal(counts_bvh.numpy(), counts_grid.numpy())

    idx_bvh, dist_bvh = od.neighbors.query_nearest(points_wp, queries_wp, k=5, backend="bvh")
    idx_grid, dist_grid = od.neighbors.query_nearest(points_wp, queries_wp, k=5, backend="hashgrid")
    assert np.array_equal(idx_bvh.numpy(), idx_grid.numpy())
    assert np.allclose(dist_bvh.numpy(), dist_grid.numpy(), rtol=1e-5, atol=1e-5)

    # ``k = 1`` has three searches -- the grid (deferring far rows to the collapsed-triangle mesh),
    # the BVH backend's mesh query, and a caller's ``wp.Bvh`` walked by radius deepening -- and
    # every one computes the distance as ``wp.length`` of the same difference, so they agree to the
    # bit. The shifted queries sit off the cloud, where the grid defers and the walk deepens.
    shifted_wp = points_to_warp(rng.random((60, 3)) + 1.5, device)
    for queries in (queries_wp, shifted_wp):
        answers = [
            od.neighbors.query_nearest(points_wp, queries, k=1, backend="bvh"),
            od.neighbors.query_nearest(points_wp, queries, k=1, backend="hashgrid"),
            od.neighbors.query_nearest(
                points_wp, queries, k=1, accelerator=od.neighbors.bvh_from_points(points_wp)
            ),
        ]
        for indices, distances in answers[1:]:
            assert np.array_equal(indices.numpy(), answers[0][0].numpy())
            assert np.array_equal(distances.numpy(), answers[0][1].numpy())


@pytest.mark.parity(
    "query_weighted_nearest",
    "meshlib",
    benchmarked=False,
    reason="findClosestWeightedPoint reads every site's weight through a Python callback and "
    "answers one query per call, so a timed row would price the interpreter twice over; no other "
    "installed reference has an additively weighted query at all.",
)
def test_query_weighted_nearest_matches_meshlib(device: str) -> None:
    """
    Class A: the winner and its weighted distance, against MeshLib and brute force.

    Three answers again, one of them exhaustive: the ``O(n*m)`` score matrix settles the truth and
    MeshLib confirms the convention, which is the part worth confirming. Probed on the wheel, its
    ``dist`` is exactly ``min(|p - q| - w(p))`` and its ``vId`` the argmin, so ordito's return
    needs no transform. Its ``pointWeight`` is a per-vertex Python callback and ``maxWeight``
    defaults to **0.0**, which would silently prune the true winner on any positive weight set; both
    are set explicitly here.

    Non-vacuity is the real risk in this test, and it is measured rather than asserted loosely: with
    weights drawn over 0.4 on a unit cube, **81%** of queries have a different winner than the
    unweighted query, so the comparison could not pass by accident on a weight-blind implementation.
    That fraction is asserted.
    """
    rng = np.random.default_rng(7)
    points_np = rng.random((2000, 3)).astype(np.float32)
    weights_np = (rng.random(2000) * 0.4).astype(np.float32)
    queries_np = (rng.random((200, 3)) * 1.2 - 0.1).astype(np.float32)

    score_np = np.linalg.norm(queries_np[:, None, :] - points_np[None], axis=-1) - weights_np[None]
    nearest_np, weighted_np = score_np.argmin(1), score_np.min(1)
    plain_np = np.linalg.norm(queries_np[:, None, :] - points_np[None], axis=-1).argmin(1)
    assert (nearest_np != plain_np).mean() > 0.5  # the weights decide most queries, so not vacuous

    index_wp, distance_wp = od.neighbors.query_weighted_nearest(
        points_to_warp(points_np, device),
        wp.array(weights_np, dtype=wp.float32, device=device),
        points_to_warp(queries_np, device),
    )
    assert np.array_equal(index_wp.numpy(), nearest_np)
    assert np.allclose(distance_wp.numpy(), weighted_np, rtol=1e-5, atol=1e-5)

    # The caller's weight bound, tree or leaf size only spare work: the same answer, bit for bit.
    sites_wp = points_to_warp(points_np, device)
    weights_wp = wp.array(weights_np, dtype=wp.float32, device=device)
    queries_wp = points_to_warp(queries_np, device)
    tree_wp = od.neighbors.bvh_from_points(sites_wp, leaf_size=1)
    for hinted_index_wp, hinted_distance_wp in (
        od.neighbors.query_weighted_nearest(
            sites_wp, weights_wp, queries_wp, max_weight=float(weights_np.max())
        ),
        od.neighbors.query_weighted_nearest(sites_wp, weights_wp, queries_wp, accelerator=tree_wp),
        od.neighbors.query_weighted_nearest(sites_wp, weights_wp, queries_wp, leaf_size=4),
    ):
        assert np.array_equal(hinted_index_wp.numpy(), index_wp.numpy())
        assert np.array_equal(hinted_distance_wp.numpy(), distance_wp.numpy())

    tree_ml = mm.AABBTreePoints(points_to_meshlib(points_np))
    params_ml = mm.DistanceFromWeightedPointsComputeParams()
    params_ml.pointWeight = cast(
        "mm.func_float_from_Id_VertTag", lambda vertex_id: float(weights_np[int(vertex_id)])
    )
    params_ml.maxWeight = float(weights_np.max())
    params_ml.minWeight = float(weights_np.min())
    for query_index in range(0, queries_np.shape[0], 8):  # every 8th: one Python call per query
        result_ml = mm.findClosestWeightedPoint(
            mm.Vector3f(*queries_np[query_index].tolist()), tree_ml, params_ml
        )
        assert int(result_ml.vId) == int(nearest_np[query_index])
        assert np.isclose(result_ml.dist, weighted_np[query_index], rtol=1e-5, atol=1e-5)


def test_query_weighted_nearest_conventions(device: str) -> None:
    """
    Not a library comparison: the ``w = 0`` identity, negative distances, and the two empty inputs.

    Two claims that make the function's contract legible. At zero weights it *is*
    [`query_nearest`][ordito.neighbors.query_nearest] -- pinned as a
    ordito-against-ordito check, where the oracle lives on the unweighted side (scipy, in the k-NN
    tests above). And a query inside a site's radius reports a **negative** weighted distance, which
    is the sign a caller reads to mean "covered".
    """
    rng = np.random.default_rng(8)
    points_np = rng.random((300, 3)).astype(np.float32)
    queries_np = rng.random((50, 3)).astype(np.float32)
    points_wp = points_to_warp(points_np, device)
    queries_wp = points_to_warp(queries_np, device)

    zero_wp = wp.zeros(300, dtype=wp.float32, device=device)
    index_wp, distance_wp = od.neighbors.query_weighted_nearest(points_wp, zero_wp, queries_wp)
    plain_index_wp, plain_distance_wp = od.neighbors.query_nearest(
        points_wp, queries_wp, k=1, backend="bvh"
    )
    assert np.array_equal(index_wp.numpy(), plain_index_wp.numpy())
    assert np.allclose(distance_wp.numpy(), plain_distance_wp.numpy(), rtol=1e-6, atol=1e-6)

    covered_wp = wp.full(300, wp.float32(2.0), dtype=wp.float32, device=device)
    _covered_index_wp, covered_distance_wp = od.neighbors.query_weighted_nearest(
        points_wp, covered_wp, queries_wp
    )
    assert np.all(covered_distance_wp.numpy() < 0.0)  # every query is inside every site's radius

    empty_index_wp, empty_distance_wp = od.neighbors.query_weighted_nearest(
        points_wp, zero_wp, warp_empty(0, wp.vec3, device)
    )
    assert empty_index_wp.shape == (0,)
    assert empty_distance_wp.shape == (0,)

    no_sites_index_wp, no_sites_distance_wp = od.neighbors.query_weighted_nearest(
        warp_empty(0, wp.vec3, device), warp_empty(0, wp.float32, device), queries_wp
    )
    assert np.all(no_sites_index_wp.numpy() == -1)
    assert np.all(np.isinf(no_sites_distance_wp.numpy()))

    with pytest.raises(ValueError, match="one entry per point"):
        od.neighbors.query_weighted_nearest(
            points_wp, wp.zeros(2, dtype=wp.float32, device=device), queries_wp
        )


@pytest.fixture(params=["descent", "grid"])
def nearest_search(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Run a test once over each nearest search a cloud's own size picks between.

    ``nearest_neighbor_distance``, ``closest_pair`` and ``mutual_nearest`` descend point trees
    below a size gate and take the grid's searches past it (``mutual_nearest`` on CUDA only);
    ``"grid"`` forces the second on the test's small clouds, on either device.
    """
    if request.param == "grid":
        monkeypatch.setattr(od.neighbors, "_nearest_descends", lambda *_args: False)


@pytest.mark.usefixtures("nearest_search")
@pytest.mark.parity("nearest_neighbor_distance", "open3d", "meshlib")
def test_nearest_neighbor_distance_matches_open3d_and_meshlib(device: str) -> None:
    """
    Class A: element for element against ``PointCloud.compute_nearest_neighbor_distance``.

    The distance to the nearest *other* point, so the self-match in slot 0 of the k-NN table must be
    skipped -- an implementation returning column 0 would report all zeros, which is what the
    strictly-positive assert below excludes, and the descent that never accepts the point itself
    must still accept everything else. On the grid search it also pins the strided-column read:
    column 1 of an ``(n, 2)`` table is a non-contiguous view, and the value comparison here is the
    check that the copy out of it is the column and not the buffer's leading entries.

    Also asserted, since no reference has an opinion on it: the mean of this array is a *scale*, so
    scaling the cloud must scale it by the same factor (both ``reconstruction`` call sites divide a
    length by it).

    Class B against MeshLib (an index where ordito returns a length): the same neighbour, exactly.
    ``findNClosestPointsPerPoint(cloud, 1)`` returns the *index* of each point's closest **other**
    point -- self is excluded, so the ``k=2``-and-drop-column-0 transform ordito's own
    implementation needs has no counterpart here -- and the distance is then taken from the index.
    Against a ``float64`` scipy oracle the reference's own indices reproduce its distances to
    **0.0**, so the only error in the comparison is ordito's ``float32`` arithmetic.

    **``numNei`` above 1 is a heap, not a sorted list**, which is why the pair is written at 1.
    Measured on this cloud: the ``k`` returned ids are exactly scipy's ``k`` nearest (set equality
    1.0000 at ``k=3``) but only **90.8 %** of the rows come back in decreasing-distance order, and
    the *nearest* is the last entry rather than the first. At ``numNei=2`` the last entry is the
    nearest in 100 % of rows -- a two-element heap is ordered by construction -- so a pair written
    at 2 would pass while resting on an accident of the heap size.
    """
    rng = np.random.default_rng(11)
    points_np = rng.random((600, 3))

    distance_o3d = np.asarray(points_to_open3d(points_np).compute_nearest_neighbor_distance())

    points_wp = points_to_warp(points_np, device)
    distance_wp = od.neighbors.nearest_neighbor_distance(points_wp)

    assert distance_o3d.min() > 0.0  # non-vacuity: a random cloud has no coincident points
    assert np.allclose(distance_wp.numpy(), distance_o3d, rtol=1e-5, atol=1e-5)

    nearest_ml = meshlib_indices_to_numpy(
        # MeshLib's stub omits ``VertId.__index__``, which it implements at runtime.
        mm.findNClosestPointsPerPoint(points_to_meshlib(points_np), 1)  # pyright: ignore[reportArgumentType]
    )
    assert nearest_ml.shape == (points_np.shape[0],)
    assert np.all(nearest_ml != np.arange(points_np.shape[0]))  # the closest *other* point
    distance_ml = np.linalg.norm(points_np[nearest_ml] - points_np, axis=1)
    assert distance_ml.min() > 0.0
    assert np.allclose(distance_wp.numpy(), distance_ml, rtol=1e-5, atol=1e-5)

    scaled_wp = points_to_warp(3.0 * points_np, device)
    scaled_distance_wp = od.neighbors.nearest_neighbor_distance(scaled_wp)
    assert np.allclose(scaled_distance_wp.numpy(), 3.0 * distance_wp.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.usefixtures("nearest_search")
def test_nearest_neighbor_distance_coincident_and_degenerate(device: str) -> None:
    """
    Not a library comparison: the two cases Open3D answers differently, plus the exact-zero one.

    Two coincident points are at distance zero from each other and both libraries say so, but a
    cloud of fewer than two points has no answer at all -- Open3D reports ``0.0`` there and this
    reports ``inf``, the value its own k-NN uses for a slot it could not fill. The divergence is
    documented rather than papered over, so it is pinned here rather than in the parity test.
    """
    coincident_np = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=np.float32)
    coincident_wp = points_to_warp(coincident_np, device)
    distance_wp = od.neighbors.nearest_neighbor_distance(coincident_wp).numpy()
    assert np.array_equal(distance_wp, np.array([0.0, 0.0, 5.0], dtype=np.float32))

    for n_points in (0, 1):
        sparse_wp = wp.array(
            np.zeros((n_points, 3), dtype=np.float32), dtype=wp.vec3, device=device
        )
        answer_wp = od.neighbors.nearest_neighbor_distance(sparse_wp).numpy()
        assert answer_wp.shape == (n_points,)
        assert np.all(np.isinf(answer_wp))


@pytest.mark.usefixtures("nearest_search")
@pytest.mark.parity("closest_pair", "meshlib", "scipy")
def test_closest_pair_matches_meshlib(device: str) -> None:
    """
    Class A against ``findTwoClosestPoints``, Class B against scipy, plus an exhaustive oracle.

    scipy's transform is the one its benchmark row runs: ``KDTree.query(points, k=2)`` gives every
    point's nearest *other* point, and an ``argmin`` over the second column reduces that to this
    function's answer -- the same reduction the sibling ``nearest_neighbor_distance`` group leaves
    out, which is what makes the two scipy rows differ by exactly it.

    Four answers compared, three of them independent implementations and one exhaustive: the
    ``O(n^2)`` NumPy distance matrix settles what the answer *is*, so the meshlib row proves the
    reference agrees rather than defining the truth. The cloud is random and therefore tie-free,
    which is what makes the *pair* comparable at all -- ties are a real possibility on a lattice and
    the two libraries need not break them the same way.

    Also asserts the pair is the argmin of
    [`nearest_neighbor_distance`][ordito.neighbors.nearest_neighbor_distance], the per-point form
    of the same query: that is the invariant tying the two entry points together, and it is what
    would break if the int64 key packing lost a bit.
    """
    rng = np.random.default_rng(5)
    points_np = rng.random((500, 3)).astype(np.float32)

    distance_np = np.linalg.norm(points_np[:, None, :] - points_np[None, :, :], axis=2)
    np.fill_diagonal(distance_np, np.inf)
    index_a_np, index_b_np = np.unravel_index(np.argmin(distance_np), distance_np.shape)

    points_wp = points_to_warp(points_np, device)
    index_a_wp, index_b_wp, distance_wp = od.neighbors.closest_pair(points_wp)
    assert {index_a_wp, index_b_wp} == {int(index_a_np), int(index_b_np)}
    assert np.isclose(distance_wp, distance_np[index_a_np, index_b_np], rtol=1e-5, atol=1e-5)

    pair_ml = mm.findTwoClosestPoints(points_to_meshlib(points_np))
    assert {int(pair_ml[0]), int(pair_ml[1])} == {index_a_wp, index_b_wp}

    per_point_wp = od.neighbors.nearest_neighbor_distance(points_wp).numpy()
    assert int(np.argmin(per_point_wp)) == index_a_wp
    assert np.isclose(float(per_point_wp.min()), distance_wp, rtol=1e-6, atol=1e-6)

    # scipy, through the k=2 self-query its benchmark row times, reduced by an argmin.
    distances_np, indices_np = KDTree(points_np).query(points_np, k=2)
    distances_np, indices_np = np.asarray(distances_np), np.asarray(indices_np)
    nearest_np = int(np.argmin(distances_np[:, 1]))
    assert nearest_np == index_a_np
    assert int(indices_np[nearest_np, 1]) == index_b_np
    assert np.isclose(float(distances_np[nearest_np, 1]), distance_wp, rtol=1e-6, atol=1e-6)


@pytest.mark.usefixtures("nearest_search")
def test_closest_pair_ties_and_degenerate(device: str) -> None:
    """
    Not a library comparison: the tie rule and the ``n < 2`` guard.

    Exact duplicates make the distance zero at *two* indices, so the answer is a convention rather
    than a measurement: the ``int64`` key stores the index in its low half, so a ``min`` reduction
    defers to the smaller index. Pinned because a caller deduplicating a cloud reads ``index_a`` as
    "the first offender" and a change here would silently move it.
    """
    duplicated_np = np.array(
        [[0.0, 0.0, 0.0], [9.0, 0.0, 0.0], [0.0, 0.0, 0.0], [4.0, 4.0, 4.0]], dtype=np.float32
    )
    duplicated_wp = points_to_warp(duplicated_np, device)
    index_a_wp, index_b_wp, distance_wp = od.neighbors.closest_pair(duplicated_wp)
    assert (index_a_wp, index_b_wp) == (0, 2)
    assert distance_wp == 0.0

    for n_points in (0, 1):
        with pytest.raises(ValueError, match="at least two points"):
            od.neighbors.closest_pair(
                wp.array(np.zeros((n_points, 3), dtype=np.float32), dtype=wp.vec3, device=device)
            )


def _mutual_nearest_scipy(
    a_np: np.ndarray, b_np: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mutual nearest pairs from two SciPy ``KDTree`` queries, ascending in ``a``."""
    distances, nearest_in_b = KDTree(b_np).query(a_np)
    distances_np, nearest_in_b_np = np.asarray(distances), np.asarray(nearest_in_b)
    nearest_in_a_np = np.asarray(KDTree(a_np).query(b_np)[1])
    a_indices_np = np.flatnonzero(nearest_in_a_np[nearest_in_b_np] == np.arange(a_np.shape[0]))
    return a_indices_np, nearest_in_b_np[a_indices_np], distances_np[a_indices_np]


@pytest.mark.usefixtures("nearest_search")
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_mutual_nearest_matches_scipy(mesh_name: str, request: pytest.FixtureRequest) -> None:
    """
    Class A: mutual nearest pairs against two ``scipy.spatial.KDTree`` queries, one each way.

    ``a`` is the fixture's vertices and ``b`` a ``trimesh.sample.sample_surface`` cloud of the same
    mesh, jittered off it, so the two clouds overlap with neither inside the other. Pairs compare
    index for index (``a`` ascending on both sides) and distances to float32 rounding. Both answers
    keep some pairs and drop others (asserted), and every point appears at most once.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    device = mesh_wp.device
    a_np = np.asarray(mesh_tm.vertices, dtype=np.float32)
    samples_np = np.asarray(tm.sample.sample_surface(mesh_tm, 3 * a_np.shape[0], seed=41)[0])
    jitter_np = np.random.default_rng(42).normal(scale=0.002, size=samples_np.shape)
    b_np = (samples_np + jitter_np).astype(np.float32)
    a_scipy, b_scipy, distances_scipy = _mutual_nearest_scipy(a_np, b_np)
    assert 0 < a_scipy.size < a_np.shape[0]
    a_wp, b_wp, distances_wp = od.neighbors.mutual_nearest(
        points_to_warp(a_np, device), points_to_warp(b_np, device)
    )
    assert np.array_equal(a_wp.numpy(), a_scipy)
    assert np.array_equal(b_wp.numpy(), b_scipy)
    assert np.allclose(distances_wp.numpy(), distances_scipy, rtol=1e-5, atol=1e-5)
    assert np.unique(b_wp.numpy()).size == b_wp.size


def test_mutual_nearest_of_a_cloud_and_its_shuffled_copy(device: str) -> None:
    """
    Class A: a cloud against its own permutation pairs every point with its copy, at distance 0.

    The reference answer is the inverse permutation itself, which ``scipy.spatial.KDTree`` also
    returns (asserted), so the check is not against ordito's own query.
    """
    rng = np.random.default_rng(43)
    a_np = rng.random((5_000, 3)).astype(np.float32)
    permutation_np = rng.permutation(a_np.shape[0])
    b_np = a_np[permutation_np]
    a_scipy, b_scipy, _ = _mutual_nearest_scipy(a_np, b_np)
    inverse_np = np.argsort(permutation_np)
    assert np.array_equal(a_scipy, np.arange(a_np.shape[0]))
    assert np.array_equal(b_scipy, inverse_np)
    a_wp, b_wp, distances_wp = od.neighbors.mutual_nearest(
        points_to_warp(a_np, device), points_to_warp(b_np, device)
    )
    assert np.array_equal(a_wp.numpy(), a_scipy)
    assert np.array_equal(b_wp.numpy(), inverse_np)
    assert np.all(distances_wp.numpy() == 0.0)


@pytest.mark.parametrize(("n_a", "n_b"), [(0, 4), (4, 0), (0, 0)])
def test_mutual_nearest_of_an_empty_cloud(device: str, n_a: int, n_b: int) -> None:
    """Not a library comparison: an empty cloud on either side gives no pairs."""
    points_np = np.random.default_rng(44).random((4, 3)).astype(np.float32)
    a_wp, b_wp, distances_wp = od.neighbors.mutual_nearest(
        points_to_warp(points_np[:n_a], device), points_to_warp(points_np[:n_b], device)
    )
    assert (a_wp.shape, b_wp.shape, distances_wp.shape) == ((0,), (0,), (0,))


def _geodesic_ball_neighborhoods_oracle(
    vertices_np: np.ndarray, faces_np: np.ndarray, radius: float, min_count: int = 6
) -> tuple[list[list[int]], np.ndarray]:
    """
    Host NumPy reference (the original ``_geodesic_ball_neighborhoods``) used as the oracle.

    Returns the per-vertex collected lists and the reference-neighbor array.
    """
    n = vertices_np.shape[0]
    adjacency: list[list[int]] = [[] for _ in range(n)]
    seen: set[tuple[int, int]] = set()
    for tri in faces_np:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            a, b = int(a), int(b)
            key = (a, b) if a < b else (b, a)
            if key in seen:
                continue
            seen.add(key)
            adjacency[a].append(b)
            adjacency[b].append(a)
    reference = np.array(
        [min(adjacency[i]) if adjacency[i] else i for i in range(n)], dtype=np.int32
    )
    per_vertex: list[list[int]] = []
    for i in range(n):
        center = vertices_np[i]
        visited = {i}
        queue = deque([i])
        collected: list[int] = []
        extras: list[tuple[float, int]] = []
        while queue:
            current = queue.popleft()
            collected.append(current)
            for neighbor in adjacency[current]:
                if neighbor in visited:
                    continue
                distance = float(np.linalg.norm(center - vertices_np[neighbor]))
                if distance < radius:
                    queue.append(neighbor)
                elif len(collected) < min_count:
                    heapq.heappush(extras, (distance, neighbor))
                visited.add(neighbor)
        while extras and len(collected) < min_count:
            _, cand = heapq.heappop(extras)
            collected.append(cand)
            for neighbor in adjacency[cand]:
                if neighbor in visited:
                    continue
                distance = float(np.linalg.norm(center - vertices_np[neighbor]))
                heapq.heappush(extras, (distance, neighbor))
                visited.add(neighbor)
        per_vertex.append(collected)
    return per_vertex, reference


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_geodesic_ball_neighborhoods(mesh_name: str, request: pytest.FixtureRequest) -> None:
    """On-device geodesic balls match the NumPy/libigl oracle (per-row set equality)."""
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = np.array(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.array(mesh_tm.faces, dtype=np.int32)

    vertices_wp = points_to_warp(vertices_np, mesh_wp.device)
    faces_wp = wp.array(mesh_wp.indices, dtype=wp.int32, device=mesh_wp.device)

    radius = 3.0 * od.edges.mean_edge_length(vertices_wp, faces_wp)
    neighbor_indices_wp, offsets_wp, reference_wp = od.neighbors.geodesic_ball(
        vertices_wp, faces_wp, radius
    )
    per_vertex_oracle, reference_oracle = _geodesic_ball_neighborhoods_oracle(
        vertices_np, faces_np, radius
    )

    assert np.array_equal(reference_wp.numpy(), reference_oracle)

    neighbor_indices = neighbor_indices_wp.numpy()
    offsets = offsets_wp.numpy()
    n = vertices_np.shape[0]
    assert offsets.shape == (n + 1,)
    assert int(offsets[n]) == neighbor_indices.size
    for i in range(n):
        start = int(offsets[i])
        end = int(offsets[i + 1])
        neighbors_wp = {int(x) for x in neighbor_indices[start:end]}
        assert neighbors_wp == set(per_vertex_oracle[i]), f"vertex {i} neighborhood differs"


@pytest.mark.parity(
    "query_geodesic_ball",
    "meshlib",
    benchmarked=False,
    reason="computeSurfaceDistances answers one source per call, so a row would time a Python loop "
    "over the vertex buffer rather than MeshLib -- the per-element rule. It is nonetheless the "
    "only reference that answers this question at all, and it agrees exactly, which is what "
    "this test "
    "records; its own timed row is in the fast_marching_distance group.",
)
def test_geodesic_ball_matches_meshlib(device: str) -> None:
    """
    Class A on the ball's membership set: the same vertices, on every source sampled.

    MeshLib is the only reference that answers this at all -- ``computeSurfaceDistances`` runs a
    fast-marching front from a ``VertBitSet`` of sources and truncates it at ``maxDist``, so
    thresholding its field at the radius *is* the geodesic ball. Measured on ``icosphere(3)`` at
    three mean edges, over seven sampled sources: **31, 33, 33, 34, 33, 33, 34** on both sides,
    exactly.

    Two things make that agreement meaningful rather than lucky. The front is **not** Dijkstra over
    the edge graph -- it crosses triangle interiors -- so the two implementations reach the same set
    by different routes and a shared off-by-one in the traversal is excluded. And the radius is
    chosen so ``min_count`` cannot bind: that argument *expands* a ball to reach its floor, so at a
    radius where a ball holds six or fewer vertices ordito would legitimately return more than the
    distance field does. Every ball here holds 31 or more.

    It answers one source per call, which is why this samples rather than sweeping every vertex --
    and why there is no benchmark row.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=3)
    vertices_np = np.asarray(sphere_tm.vertices)
    n_vertices = vertices_np.shape[0]

    vertices_wp = points_to_warp(vertices_np, device)
    faces_wp = wp.array(
        np.ascontiguousarray(sphere_tm.faces).ravel().astype(np.int32),
        dtype=wp.int32,
        device=device,
    )
    radius = 3.0 * float(od.edges.mean_edge_length(vertices_wp, faces_wp))
    neighbor_indices_wp, offsets_wp, _reference_wp = od.neighbors.geodesic_ball(
        vertices_wp, faces_wp, radius
    )
    neighbor_indices_np = neighbor_indices_wp.numpy()
    offsets_np = offsets_wp.numpy()

    mesh_ml = trimesh_to_meshlib(sphere_tm)
    for source in range(0, n_vertices, 97):
        ball_wp = set(
            neighbor_indices_np[int(offsets_np[source]) : int(offsets_np[source + 1])].tolist()
        )

        seeds_np = np.arange(n_vertices) == source
        seeds_ml = mm.VertBitSet(numpy_to_meshlib_bitset(seeds_np))
        distance_ml = meshlib_scalars_to_numpy(
            mm.computeSurfaceDistances(mesh_ml, seeds_ml, radius)
        )
        ball_ml = set(np.flatnonzero(distance_ml <= radius).tolist())

        assert len(ball_ml) > 6, (
            "min_count cannot be allowed to bind, or the two disagree by design"
        )
        assert ball_wp == ball_ml, f"source {source}"


def test_geodesic_ball_without_faces_is_each_vertex_alone(device: str) -> None:
    """
    Not a library comparison: with no edge to walk, every ball holds its own vertex only.

    MeshLib's ball needs a topology to start from. A face-free vertex set has an empty adjacency,
    so vertex ``i``'s row is ``[i]`` at any radius; an empty vertex set returns the one ``[0]``
    offset of the CSR form and no rows.
    """
    vertices_wp = points_to_warp(np.random.default_rng(1).random((4, 3), dtype=np.float32), device)
    no_faces_wp = warp_empty(0, wp.int32, device)
    neighbors_wp, offsets_wp, _ = od.neighbors.geodesic_ball(vertices_wp, no_faces_wp, 10.0)
    assert neighbors_wp.numpy().tolist() == [0, 1, 2, 3]
    assert offsets_wp.numpy().tolist() == [0, 1, 2, 3, 4]

    empty_wp = warp_empty(0, wp.vec3, device)
    neighbors_wp, offsets_wp, reference_wp = od.neighbors.geodesic_ball(empty_wp, no_faces_wp, 1.0)
    assert neighbors_wp.shape == (0,)
    assert offsets_wp.numpy().tolist() == [0]
    assert reference_wp.shape == (0,)


@pytest.mark.parametrize("radius_scale", [3.0, 100.0], ids=["ball", "clipped"])
def test_geodesic_ball_chunks_agree(
    device: str, monkeypatch: pytest.MonkeyPatch, radius_scale: float
) -> None:
    """
    Ordito against ordito: sources split over several launches give the one-launch answer.

    A mesh larger than one chunk of sources is walked a chunk at a time, re-filling the shared
    scratch pools between launches and stitching the per-chunk rows together; no fixture in this
    suite is that large, so the chunk is forced down to an uneven split. The one-launch call carries
    the oracle (the libigl and meshlib comparisons above). Rows, offsets, reference neighbours and
    the clipped-source warning must be identical, on a ball and on a radius that clips every source;
    the clipped arm also pins that warning's count and the 512-entry clamp.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=4)
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(mesh_tm.vertices), np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1), device
    )
    radius = radius_scale * float(od.edges.mean_edge_length(vertices_wp, faces_wp))
    with warnings.catch_warnings(record=True) as whole_warnings:
        warnings.simplefilter("always")
        whole = od.neighbors.geodesic_ball(vertices_wp, faces_wp, radius)
    monkeypatch.setattr(od.neighbors, "_GEODESIC_BALL_CHUNK", 700)
    assert vertices_wp.size > 3 * 700
    with warnings.catch_warnings(record=True) as chunked_warnings:
        warnings.simplefilter("always")
        chunked = od.neighbors.geodesic_ball(vertices_wp, faces_wp, radius)
    for whole_wp, chunked_wp in zip(whole, chunked, strict=True):
        assert np.array_equal(whole_wp.numpy(), chunked_wp.numpy())
    assert [str(w.message) for w in whole_warnings] == [str(w.message) for w in chunked_warnings]
    assert len(whole_warnings) == (1 if radius_scale > 10.0 else 0)
    if radius_scale > 10.0:
        # Every ball is the whole mesh, past the 512 cap: each source is clipped and counted once,
        # and clamped rather than crashed.
        n_vertices = vertices_wp.size
        assert n_vertices > 512
        assert issubclass(whole_warnings[0].category, UserWarning)
        assert f"{n_vertices} of {n_vertices} neighborhoods exceeded the fixed capacity" in str(
            whole_warnings[0].message
        )
        assert np.diff(whole[1].numpy()).max() <= 512


@pytest.mark.skipif(not wp.is_cuda_available(), reason="the patch walk is the CUDA form")
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded", "sphere_well_shaped"])
@pytest.mark.parametrize(
    ("radius_scale", "min_count"), [(0.5, 6), (3.0, 6), (3.0, 40), (8.0, 1), (100.0, 1)]
)
def test_geodesic_ball_walk_patches_match_the_plain_walk(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    mesh_name: str,
    radius_scale: float,
    min_count: int,
) -> None:
    """
    Ordito against ordito: sources that share a patch of the graph get the plain walk's rows.

    ``kernels/neighbors.query_geodesic_ball_collect_patches`` is taken by a CUDA walk of more than
    one chunk whose numbering is not scattered, so the chunk is lowered and the numbering declared
    one or the other. The rows must agree entry for entry and the clipped sources in number: on
    balls the nearest fallback completes, on balls a patch holds, on patches past their capacity
    and on balls past their row, which a patch of 768 vertices can hold and a row of 512 cannot.
    """
    mesh_tm, _ = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(mesh_tm.vertices),
        np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1),
        "cuda:0",
    )
    radius = radius_scale * float(od.edges.mean_edge_length(vertices_wp, faces_wp))
    monkeypatch.setattr(od.neighbors, "_GEODESIC_BALL_CHUNK", max(33, vertices_wp.size // 3))
    # Never the truncated patches of the test below, which larger balls would take.
    monkeypatch.setattr(od.neighbors, "_TRUNCATED_BALL_FROM_VERTICES", 1 << 40)
    walked: list[tuple[list[np.ndarray], np.ndarray, int]] = []
    for scattered in (True, False):
        monkeypatch.setattr(od.neighbors, "is_scattered", lambda _points, s=scattered: s)
        walk = od.neighbors.GeodesicBallWalk(vertices_wp, faces_wp, radius, min_count)
        walk._certified._judged = True  # pyright: ignore[reportPrivateUsage]
        rows: list[np.ndarray] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for start, m in walk.chunks():
                counts_np = walk.counts.numpy()[start : start + m]
                rows_np = walk.rows.numpy()[:m]
                rows.append(rows_np[np.arange(rows_np.shape[1])[None, :] < counts_np[:, None]])
        assert (walk._patches is None) == scattered  # pyright: ignore[reportPrivateUsage]
        overflow = int(walk._overflow.numpy()[0])  # pyright: ignore[reportPrivateUsage]
        walked.append((rows, walk.counts.numpy(), overflow))
    (plain_rows, plain_counts, plain_clipped), (rows, counts, clipped) = walked
    assert len(rows) >= 3
    assert plain_counts.max() > 1
    assert np.array_equal(counts, plain_counts)
    assert all(np.array_equal(a, b) for a, b in zip(rows, plain_rows, strict=True))
    assert clipped == plain_clipped


@pytest.mark.skipif(not wp.is_cuda_available(), reason="the certified pass is a CUDA form")
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded", "icosphere_5", "fan"])
@pytest.mark.parametrize("walk_name", ["geodesic", "edge_path"])
@pytest.mark.parametrize("radius_fraction", [0.1, 0.25, 0.4, 3.0])
def test_ball_walk_certified_pass_matches_the_plain_walk(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    mesh_name: str,
    walk_name: str,
    radius_fraction: float,
) -> None:
    """
    Ordito against ordito: balls read breadth first off a truncated patch are the plain walk's.

    ``kernels/neighbors.query_truncated_balls`` and ``query_certified_balls`` are taken where most
    balls are large, so the choice is forced: every chunk runs them, and what they leave goes to the
    walk. The radii run from balls that end at the radius, which the edge-path pass must leave to
    the walk, to balls the whole mesh fits in, which both must answer themselves. The icosphere
    outgrows a patch, whose cut the walk off it must notice, and so does the fan's hub, by its row
    alone; the two fixtures fit in one. Rows must agree entry for entry, clipped sources in number.
    """
    if mesh_name == "icosphere_5":
        mesh_tm = tm.creation.icosphere(subdivisions=5)
        assert len(mesh_tm.vertices) > 2 * CERTIFIED_VERTICES
    elif mesh_name == "fan":
        n_rim = CERTIFIED_ENTRIES + 1000
        angles_np = np.linspace(0.0, 2.0 * np.pi, n_rim, endpoint=False)
        rim_np = np.stack([np.cos(angles_np), np.sin(angles_np), np.zeros(n_rim)], axis=1)
        around_np = np.arange(n_rim)
        faces_np = np.stack([np.full(n_rim, n_rim), around_np, (around_np + 1) % n_rim], axis=1)
        mesh_tm = tm.Trimesh(np.concatenate([rim_np, np.zeros((1, 3))]), faces_np, process=False)
    else:
        mesh_tm, _ = request.getfixturevalue(mesh_name)
        assert len(mesh_tm.vertices) < CERTIFIED_VERTICES
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(mesh_tm.vertices),
        np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1),
        "cuda:0",
    )
    n = vertices_wp.size
    radius = radius_fraction * float(np.linalg.norm(np.ptp(mesh_tm.vertices, axis=0)))
    chunk = max(65, n // 3)
    monkeypatch.setattr(od.neighbors, "_GEODESIC_BALL_CHUNK", chunk)
    monkeypatch.setattr(od.neighbors, "_EDGE_PATH_BALL_CHUNK", chunk)
    monkeypatch.setattr(od.neighbors, "_EDGE_PATH_BALL_LAUNCH", chunk // 2)
    monkeypatch.setattr(od.neighbors, "is_scattered", lambda _points: False)
    monkeypatch.setattr(od.neighbors, "_TRUNCATED_BALL_FROM_VERTICES", 1 << 40)

    def walked(certified: bool) -> tuple[list[np.ndarray], np.ndarray, int, int]:
        walk: Any = (
            od.neighbors.GeodesicBallWalk(vertices_wp, faces_wp, radius, 1)
            if walk_name == "geodesic"
            else od.neighbors.EdgePathBallWalk(faces_wp, n, radius)
        )
        if certified:
            # As after a first chunk whose balls were all clipped, and never judged again.
            walk._overflow.fill_(n)
            walk._certified.judge(vertices_wp, n)
            walk._overflow.zero_()
            assert walk._certified._listed is not None
        walk._certified._expected = walk._certified._judged = True
        rows: list[np.ndarray] = []
        left = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for start, m in walk.chunks() if walk_name == "geodesic" else walk.chunks(vertices_wp):
                counts_np = walk.counts.numpy()[start : start + m]
                rows_np = walk.rows.numpy()[:m]
                rows.append(rows_np[np.arange(rows_np.shape[1])[None, :] < counts_np[:, None]])
                left += walk._certified._n_left
        return rows, walk.counts.numpy(), int(walk._overflow.numpy()[0]), left

    plain_rows, plain_counts, plain_clipped, _ = walked(False)
    rows, counts, clipped, left = walked(True)
    assert len(rows) >= 3
    if radius_fraction == 3.0 and mesh_name != "fan":
        assert left == 0 if mesh_name != "icosphere_5" else left < counts.shape[0] // 2
    if radius_fraction == 0.1 and walk_name == "edge_path":
        assert left > 0
    assert np.array_equal(counts, plain_counts)
    assert all(np.array_equal(a, b) for a, b in zip(rows, plain_rows, strict=True))
    assert clipped == plain_clipped


@pytest.mark.skipif(not wp.is_cuda_available(), reason="the certified pass is a CUDA form")
@pytest.mark.parametrize("walk_name", ["geodesic", "edge_path"])
@pytest.mark.parametrize(("radius_scale", "large"), [(3.0, False), (16.0, True)])
def test_ball_walk_expects_large_balls(
    monkeypatch: pytest.MonkeyPatch, walk_name: str, radius_scale: float, large: bool
) -> None:
    """
    Ordito against ordito: a walk takes the truncated patches from its first chunk for large balls.

    A sphere's ball of three mean edges holds some thirty vertices and one of sixteen overfills its
    row. The rows of either form are the test above's concern.
    """
    vertices_wp, faces_wp = od.creation.icosphere(5, device="cuda:0")
    monkeypatch.setattr(od.neighbors, "_GEODESIC_BALL_CHUNK", vertices_wp.size // 3)
    monkeypatch.setattr(od.neighbors, "_EDGE_PATH_BALL_CHUNK", vertices_wp.size // 3)
    radius = radius_scale * float(od.edges.mean_edge_length(vertices_wp, faces_wp))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if walk_name == "geodesic":
            walk: Any = od.neighbors.GeodesicBallWalk(vertices_wp, faces_wp, radius, 1)
            next(iter(walk.chunks()))
        else:
            walk = od.neighbors.EdgePathBallWalk(faces_wp, vertices_wp.size, radius)
            next(iter(walk.chunks(vertices_wp)))
    assert (walk._certified._listed is not None) == large


def test_geodesic_ball_refuses_a_list_past_its_offsets(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: a packed list longer than its ``int32`` offsets hold raises.

    The real bound is ``2**31 - 1`` entries, which needs a scan of millions of vertices; the bound
    is lowered instead, between the first chunk's total and the whole list's, so the refusal must
    come from the running total and not from the last chunk alone. At the true bound the same list
    is returned.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=4)
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(mesh_tm.vertices), np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1), device
    )
    radius = 3.0 * float(od.edges.mean_edge_length(vertices_wp, faces_wp))
    monkeypatch.setattr(od.neighbors, "_GEODESIC_BALL_CHUNK", 700)
    _, offsets_wp, _ = od.neighbors.geodesic_ball(vertices_wp, faces_wp, radius)
    offsets_np = offsets_wp.numpy()
    assert offsets_np[700] < offsets_np[1400] - 1
    monkeypatch.setattr(od.neighbors, "_PACKED_ENTRIES_MAX", int(offsets_np[1400]) - 1)
    with pytest.raises(ValueError, match="after 1400 of"):
        od.neighbors.geodesic_ball(vertices_wp, faces_wp, radius)


@pytest.mark.parametrize("max_epoch", [None, 3], ids=["tagged", "refilled"])
@pytest.mark.parametrize("radius_scale", [3.0, 100.0], ids=["ball", "clipped"])
def test_geodesic_ball_walk_rows_are_geodesic_ball(
    device: str, monkeypatch: pytest.MonkeyPatch, radius_scale: float, max_epoch: int | None
) -> None:
    """
    Ordito against ordito: each chunk's rows are ``geodesic_ball``'s packed rows, entry for entry.

    ``geodesic_ball`` carries the oracle (the libigl and meshlib comparisons above); the walk is its
    streaming form. The chunk is forced below the mesh so three chunks reuse the rows, and the
    clipped radius checks the walk warns once over two full walks. Its eight chunks share one
    visited pool under eight tags, or, with the epochs capped at three, refill it twice.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=4)
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(mesh_tm.vertices), np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1), device
    )
    radius = radius_scale * float(od.edges.mean_edge_length(vertices_wp, faces_wp))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        packed_wp, offsets_wp, reference_wp = od.neighbors.geodesic_ball(
            vertices_wp, faces_wp, radius
        )
    packed_np, offsets_np = packed_wp.numpy(), offsets_wp.numpy()
    monkeypatch.setattr(od.neighbors, "_GEODESIC_BALL_CHUNK", 700)
    walk = od.neighbors.GeodesicBallWalk(vertices_wp, faces_wp, radius)
    if max_epoch is not None:
        walk._max_epoch = max_epoch  # pyright: ignore[reportPrivateUsage]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            starts: list[int] = []
            for start, m in walk.chunks():
                starts.append(start)
                rows_np = walk.rows.numpy()[:m]
                counts_np = walk.counts.numpy()[start : start + m]
                for t in range(m):
                    row = packed_np[offsets_np[start + t] : offsets_np[start + t + 1]]
                    assert np.array_equal(rows_np[t, : counts_np[t]], row)
            assert starts == [0, 700, 1400, 2100]
    assert len(caught) == (1 if radius_scale > 10.0 else 0)
    assert np.array_equal(walk.reference.numpy(), reference_wp.numpy())


def test_edge_path_ball_walk_matches_scipy(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Class A on each ball's membership set against SciPy's Dijkstra truncated at the radius.

    ``scipy.sparse.csgraph.dijkstra(limit=radius)`` over the edge-length graph reaches exactly the
    vertices a path of length at most ``radius`` reaches (``limit`` is inclusive like the walk).
    The positions are moved between two walks so the balls must follow them, and the chunk is
    forced below the mesh. Not vacuous: ball sizes vary across vertices.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=3)
    rng = np.random.default_rng(7)
    moved_np = mesh_tm.vertices * rng.uniform(0.8, 1.2, size=(len(mesh_tm.vertices), 1))
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(mesh_tm.vertices), np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1), device
    )
    moved_wp = wp.array(moved_np.astype(np.float32), dtype=wp.vec3, device=device)
    monkeypatch.setattr(od.neighbors, "_EDGE_PATH_BALL_CHUNK", 200)
    radius = 3.0 * float(mesh_tm.edges_unique_length.mean())
    walk = od.neighbors.EdgePathBallWalk(faces_wp, vertices_wp.size, radius)
    for positions_np, positions_wp in ((mesh_tm.vertices, vertices_wp), (moved_np, moved_wp)):
        edges = mesh_tm.edges_unique
        points = positions_np.astype(np.float32).astype(np.float64)
        lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
        n = len(points)
        graph = coo_matrix(
            (
                np.r_[lengths, lengths],
                (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]),
            ),
            shape=(n, n),
        ).tocsr()
        distances = dijkstra(graph, limit=radius)
        sizes: list[int] = []
        for start, m in walk.chunks(positions_wp):
            rows_np = walk.rows.numpy()[:m]
            counts_np = walk.counts.numpy()[start : start + m]
            for t in range(m):
                ball_wp = set(rows_np[t, : counts_np[t]].tolist())
                ball_np = set(np.flatnonzero(np.isfinite(distances[start + t])).tolist())
                assert ball_wp == ball_np, f"source {start + t}"
                sizes.append(len(ball_np))
        assert len(sizes) == n
        assert min(sizes) < max(sizes)


def test_edge_path_ball_walk_clips_to_the_first_discovered(device: str) -> None:
    """
    Class A on each clipped row, entry for entry, against SciPy's breadth-first order.

    With a radius no path of the mesh exceeds, distances decide nothing and the walk discovers
    vertices breadth first, each row's neighbours in ascending order, which is
    ``scipy.sparse.csgraph.breadth_first_order`` over a CSR with sorted columns. Every ball is
    clipped at the row's capacity, so a row is that order's first ``PER_SOURCE_MAX_NEIGHBORS``
    entries, and the walk warns with the number of clipped balls.
    """
    mesh_tm = tm.creation.icosphere(subdivisions=4)
    vertices_wp, faces_wp = numpy_to_warp(
        np.asarray(mesh_tm.vertices), np.asarray(mesh_tm.faces, dtype=np.int32).reshape(-1), device
    )
    n = len(mesh_tm.vertices)
    capacity = kernel_bfs.PER_SOURCE_MAX_NEIGHBORS
    assert n > capacity
    edges = mesh_tm.edges_unique
    graph = coo_matrix(
        (
            np.ones(2 * len(edges)),
            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]),
        ),
        shape=(n, n),
    ).tocsr()
    graph.sort_indices()
    walk = od.neighbors.EdgePathBallWalk(faces_wp, n, 100.0)
    with pytest.warns(UserWarning, match=f"{n} of {n} edge-path balls exceeded"):
        ((start, m),) = list(walk.chunks(vertices_wp))
    assert (start, m) == (0, n)
    assert np.array_equal(walk.counts.numpy(), np.full(n, capacity))
    rows_np = walk.rows.numpy()
    for source in range(0, n, 97):
        order = breadth_first_order(graph, source, return_predecessors=False)
        assert np.array_equal(rows_np[source], order[:capacity]), f"source {source}"


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parity(
    "query_ball_bvh",
    "meshlib",
    benchmarked=False,
    reason="findPointsInBall reports each neighbour through a Python callback, so a benchmark row "
    "would time 20 000 queries' worth of callback dispatch rather than MeshLib's traversal -- the "
    "same reason a per-vertex Python loop is not a benchmark row. There is no batched "
    "radius form: PointsProjector answers k=1 only (and does carry the query_nearest_bvh_k1 row), "
    "and findNClosestPointsPerPoint takes a neighbour count rather than a radius. scipy and open3d "
    "carry the timed rows for this group.",
)
def test_query_ball_matches_meshlib(device: str, backend: Literal["bvh", "hashgrid"]) -> None:
    """
    Class B: ``findPointsInBall`` reports its neighbours through a *callback*, one at a time.

    Two transforms, both forced by the interface. The results arrive by callback rather than as an
    array, so they are accumulated in Python and each query's row is compared sorted by index --
    order is all either contract leaves free for a radius query, and an array comparison rather
    than a set one keeps a repeated neighbour visible. And the callback's ``distSq`` is squared, so
    the square root is the second transform, the same one the open3d comparison above makes.

    ``Ball3f`` is likewise built from a centre and a **squared** radius (``radiusSq``), which is the
    field a call written against a plain radius would silently get wrong by a square -- so the
    counts are asserted to be non-trivial rather than merely equal.

    Unlike open3d's ``KDTreeFlann``, MeshLib's ball search is **inclusive at exactly ``r``**, which
    is ordito's rule too: measured on three points placed at distance exactly 1.0 from the query,
    both return all three. The random cloud here cannot show that, so it is pinned separately in
    the second half of this test.
    """
    rng = np.random.default_rng(3)
    points_np = rng.random((400, 3)) * 3.0
    queries_np = rng.random((60, 3)) * 3.0
    radius = 0.4

    points_wp = points_to_warp(points_np, device)
    queries_wp = points_to_warp(queries_np, device)
    query_ball = partial(od.neighbors.query_ball, backend=backend)
    neighbours_wp, distances_wp = query_ball(points_wp, queries_wp, radius)

    cloud_ml = points_to_meshlib(points_np)
    total_found = 0
    for query_index, query_np in enumerate(queries_np):
        found_ml: list[tuple[int, float]] = []

        def collect(
            result_ml: mm.PointsProjectionResult,
            *_args: object,
            found: list[tuple[int, float]] = found_ml,
        ) -> mm.Processing:
            found.append((int(result_ml.vId), float(result_ml.distSq)))
            return mm.Processing.Continue

        ball_ml = mm.Ball3f()
        ball_ml.center = mm.Vector3f(*query_np.tolist())
        ball_ml.radiusSq = radius * radius
        mm.findPointsInBall(
            cloud_ml,
            ball_ml,
            cast(
                "mm.func_Processing_from_PointsProjectionResult_Vector3_float_Ball_Vector3_float",
                collect,
            ),
        )

        indices_ml = np.array([index for index, _distance in found_ml], dtype=np.int32)
        squared_ml = np.array([distance for _index, distance in found_ml])
        order_ml = np.argsort(indices_ml)
        order_wp = np.argsort(neighbours_wp[query_index].numpy())

        assert np.array_equal(neighbours_wp[query_index].numpy()[order_wp], indices_ml[order_ml])
        assert np.allclose(
            distances_wp[query_index].numpy()[order_wp],
            np.sqrt(squared_ml[order_ml]),
            rtol=1e-5,
            atol=1e-5,
        )
        total_found += indices_ml.size
    assert total_found > queries_np.shape[0]  # non-vacuity: the balls are not empty

    # The boundary rule, which the random cloud cannot reach: both are inclusive at exactly r.
    tie_np = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.0, 0.0]])
    tie_wp = points_to_warp(tie_np, device)
    tie_indices_wp, _tie_distances_wp = query_ball(tie_wp, wp.vec3(0.0, 0.0, 0.0), 1.0)
    tie_found: list[int] = []

    def collect_tie(result_ml: mm.PointsProjectionResult, *_args: object) -> mm.Processing:
        tie_found.append(int(result_ml.vId))
        return mm.Processing.Continue

    tie_ball_ml = mm.Ball3f()
    tie_ball_ml.center = mm.Vector3f(0.0, 0.0, 0.0)
    tie_ball_ml.radiusSq = 1.0
    mm.findPointsInBall(
        points_to_meshlib(tie_np),
        tie_ball_ml,
        cast(
            "mm.func_Processing_from_PointsProjectionResult_Vector3_float_Ball_Vector3_float",
            collect_tie,
        ),
    )
    assert sorted(tie_found) == [0, 1, 2, 3]
    assert sorted(tie_indices_wp.list()) == [0, 1, 2, 3]


@pytest.mark.parametrize("backend", ["bvh", "hashgrid"])
@pytest.mark.parametrize("k", [1, 7])
@pytest.mark.parity("query_nearest_bvh_k1", "meshlib")
@pytest.mark.parity("query_nearest_hashgrid_k1", "meshlib")
@pytest.mark.parity(
    "query_nearest_bvh_k7",
    "meshlib",
    benchmarked=False,
    reason="findNClosestPointsPerPoint takes no query set -- it answers the cloud against itself, "
    "so at the benchmark's 20 000 displaced queries against 35 947 vertices it would be timing a "
    "different amount of work than every other row in the group. MeshLib's only batched form that "
    "accepts a query cloud is PointsProjector, which is k=1 and carries the "
    "query_nearest_bvh_k1 row; findFewClosestPoints is per query and would time a Python loop. "
    "scipy, igl and open3d carry the timed rows at k=7 and k=64.",
)
@pytest.mark.parity(
    "query_nearest_hashgrid_k7",
    "meshlib",
    benchmarked=False,
    reason="the same k=1-only limitation the query_nearest_bvh_k7 declaration above records, and "
    "for the same reason: PointsProjector is meshlib's only batched query-cloud form and it "
    "answers one neighbour. The hash-grid group therefore times scipy, igl and open3d at k=7, "
    "exactly as its BVH sibling does, while this test still compares both backends here.",
)
def test_query_nearest_matches_meshlib(
    device: str, backend: Literal["bvh", "hashgrid"], k: int
) -> None:
    """
    Class B: ``findNClosestPointsPerPoint`` is self-excluding, unordered, and cloud-against-itself.

    Three transforms, and each is a property of the reference rather than a formatting choice. It
    takes only a ``PointCloud`` and a neighbour count -- there is no separate query set -- so the
    comparison is the cloud against itself; it **excludes** each point from its own neighbour list,
    so ordito is asked for ``k + 1`` and its first column (the point itself, at distance 0) is
    dropped; and its rows are *not* distance-ordered, so both rows are sorted by index and compared
    as arrays (a set would hide a repeated neighbour).

    The flat ``Buffer_VertId`` is reshaped to ``(n_points, k)`` -- there is no shape on the returned
    buffer, only ``n * k`` ids in row-major order, so a wrong ``k`` reshapes silently into a
    plausible-looking answer. The self-column assert is what pins that: ordito's own first column
    must be the identity before anything is dropped.

    Both backends, as every other k-NN comparison in this file: meshlib's answer does not depend on
    which structure ordito asks, so the ``k=1`` markers cover the hash-grid group as well as the
    BVH one.

    This is the batched form deliberately. ``findFewClosestPoints`` is per query and a Python loop
    over it would time the loop, which is why ``mrmeshnumpy``'s
    batched curvature calls.
    """
    rng = np.random.default_rng(11)
    points_np = rng.random((300, 3)) * 5.0
    points_wp = points_to_warp(points_np, device)
    query_nearest = partial(od.neighbors.query_nearest, backend=backend)

    neighbours_ml = np.array(
        [
            int(vertex_ml)
            for vertex_ml in mm.findNClosestPointsPerPoint(points_to_meshlib(points_np), k)
        ]
    ).reshape(points_np.shape[0], k)

    indices_wp, _distances_wp = query_nearest(points_wp, points_wp, k=k + 1)
    indices_np = indices_wp.numpy().reshape(points_np.shape[0], k + 1)

    assert np.array_equal(indices_np[:, 0], np.arange(points_np.shape[0]))  # the self column
    assert neighbours_ml.shape == (points_np.shape[0], k)
    assert np.array_equal(np.sort(indices_np[:, 1:], axis=1), np.sort(neighbours_ml, axis=1))

    if k != 1:
        return
    # The other batched form, and the only one that accepts a *query* cloud: exact at k=1, indices
    # and distances alike, which is what the query_nearest_bvh_k1 benchmark row times. The cloud
    # must be held in a name -- ``setPointCloud`` stores a raw pointer, so a temporary segfaults
    # rather than raising, the same trap ``PointsToMeshProjector`` carries in test_proximity.py.
    queries_np = rng.random((40, 3)) * 5.0
    queries_wp = points_to_warp(queries_np, device)
    queries_ml = numpy_to_meshlib_coords(queries_np)
    cloud_ml = points_to_meshlib(points_np)  # must outlive the projector: it holds a raw pointer
    projector_ml = mm.PointsProjector()
    projector_ml.setPointCloud(cloud_ml)
    projections_ml = mm.std_vector_PointsProjectionResult()
    projector_ml.findProjections(projections_ml, queries_ml, mm.FindProjectionOnPointsSettings())

    nearest_wp, distances_wp = query_nearest(points_wp, queries_wp, k=1)
    assert np.array_equal(
        nearest_wp.numpy(), np.array([int(result.vId) for result in projections_ml])
    )
    assert np.allclose(
        distances_wp.numpy(),
        np.sqrt([result.distSq for result in projections_ml]),
        rtol=1e-5,
        atol=1e-5,
    )
