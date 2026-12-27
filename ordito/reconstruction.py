"""
Building a triangle mesh whose triangulation is the method's own, not any input's.

- **From an oriented point cloud.**
  [`screened_poisson`][ordito.reconstruction.screened_poisson] fits an implicit indicator function
  and contours it, so it closes gaps and returns a watertight surface that need not pass through
  any input point; [`ball_pivoting`][ordito.reconstruction.ball_pivoting] instead *interpolates*
  the points, rolling a ball over them, and leaves a hole wherever the ball falls through.
  [`triangulate_point_cloud`][ordito.reconstruction.triangulate_point_cloud] picks between them.
- **From a mesh.** [`resample_uniform`][ordito.reconstruction.resample_uniform] samples an
  existing mesh's signed distance field on a uniform grid and re-extracts it, which is the way to
  get a clean, uniformly-sampled surface out of a self-intersecting or badly-triangulated one. It
  is shelved with the reconstructors rather than with the mesh edits because it shares their
  defining property: the output's triangulation comes from the grid, not from the input, so no
  vertex, edge or face survives the call.
- **In the plane.** [`delaunay_triangulation`][ordito.reconstruction.delaunay_triangulation]
  triangulates a 2D point set.

Extracting a level set of a field you already hold is
[`levelset.marching_cubes`][ordito.levelset.marching_cubes], not a reconstruction: it lives with
its consumers in [`ordito.levelset`][ordito.levelset], and ``screened_poisson`` and
``resample_uniform`` both end in it.
"""

from __future__ import annotations

import concurrent.futures
import functools
import heapq
import itertools
import math
import os
import warnings
from collections.abc import Callable, Sequence
from typing import Any, Literal, NamedTuple, cast

import numpy as np
import warp as wp
from warp.geometry import delaunay_edge_flip

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    component_labels,
    prefers_tiled_reduction,
    read_array,
    read_scalar,
    read_values,
    require_same_device,
    run_device_loop,
    scoped_capture,
)
from ordito.config import is_deterministic
from ordito.constants import INT32_MAX, TILE_1D
from ordito.kernels import array as kernel_array
from ordito.kernels import halfedge as kernel_halfedge
from ordito.kernels import levelset as kernel_levelset
from ordito.kernels import reconstruction as kernel_reconstruction
from ordito.kernels import reduce as kernel_reduce
from ordito.kernels import remesh as kernel_remesh
from ordito.kernels import scatter as kernel_scatter
from ordito.kernels.algorithms import ball_pivoting as kernel_bpa
from ordito.kernels.algorithms import conjugate_gradient as kernel_cg
from ordito.kernels.algorithms import connected_components as kernel_connected_components
from ordito.kernels.algorithms import mesh_builder as kernel_mesh_builder
from ordito.kernels.algorithms import poisson_band as kernel_poisson_band
from ordito.kernels.algorithms import poisson_octree as kernel_octree

# Points from which the CUDA flip phase starts with Warp's own ``delaunay_edge_flip`` and lets the
# float64 flip loop below finish from its output. Warp's pass alone is about twice as fast as the
# loop from 0.5 M points but not exact (at 1 M random points it left two edges that fail the exact
# in-circle test); the loop that follows repairs them, so the answer is the loop's own, face for
# face. Whole call: 0.90x at 0.1 M points, 1.04x at 0.5 M, 1.08x at 1 M, 1.10x at 2 M (the
# single-threaded seed is most of it).
_NATIVE_DELAUNAY_FLIP_FROM = 1 << 19


def delaunay_triangulation(points: wp.array[wp.vec2], max_iter: int = 1000) -> wp.array[wp.int32]:
    """
    Delaunay triangulation of a 2D point set.

    Ports ``igl::delaunay_triangulation``: a sequential lexicographic incremental triangulation
    seeds the mesh, then interior edges are flipped until every one satisfies the empty-circumcircle
    (Delaunay) criterion. The flip loop reuses the parallel edge-flip machinery of
    [`flip_to_delaunay`][ordito.remesh.flip_to_delaunay] with a float64 in-circle predicate; ties
    (cocircular points) are left unflipped, which guarantees termination.

    Parameters
    ----------
    points
        ``(n,)`` 2D point positions on the target device.
    max_iter
        Maximum number of parallel flip passes.

    Returns
    -------
    wp.array[wp.int32]
        ``(3 * n_faces,)`` flat buffer of CCW triangles over the input point indices, on
        ``points.device``. Empty when the points are collinear. Coincident points are triangulated
        once: the faces name the first copy in input order of each, and leave the others
        unreferenced.

    Raises
    ------
    ValueError
        If fewer than 3 points are given, or if a degenerate input (duplicate or collinear points)
        drives the seed past the ``2 * n`` triangle bound a triangulation obeys.

    See Also
    --------
    [`flip_to_delaunay`][ordito.remesh.flip_to_delaunay]
    [`triangulate_point_cloud`][ordito.reconstruction.triangulate_point_cloud]

    Notes
    -----
    The seed triangulation is an inherently sequential hull sweep, so it runs single-threaded on the
    **CPU** device and only the flips run on ``points.device`` -- a sequential sweep is genuinely
    faster on the CPU than as a single CUDA thread. A float64 in-circle determinant is used rather
    than exact predicates, so near-cocircular inputs may resolve either ambiguous diagonal.

    Examples
    --------
    The corners of a square and its centre triangulate into four triangles, each using the centre:

    ```python
    import warp as wp

    import ordito as od

    points = wp.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]], dtype=wp.vec2
    )
    faces = od.reconstruction.delaunay_triangulation(points)
    print(faces.shape[0] // 3)  # 4
    print(bool((faces.numpy().reshape(-1, 3) == 4).any(axis=1).all()))  # True
    ```
    """
    device = points.device
    n = points.size
    if n < 3:
        raise ValueError(f"delaunay_triangulation requires at least 3 points, got {n}")

    faces = _lexicographic_triangulation(points)
    if faces.size == 0:
        return faces

    def launch(
        round_state: wp.array[wp.int32],
        adjacency: odt.Array2dInt32,
        adjacency_edges: odt.Array2dInt32,
        unshared: odt.Array2dInt32,
        sorted_keys: wp.array[wp.uint64],
        edge_set: wp.array[wp.uint64],
        edge_set_mask: wp.int32,
        key_base: wp.uint64,
        out_flip: wp.array[wp.bool],
        out_quad: odt.Array2dInt32,
        settled: wp.array[wp.int32],
    ) -> None:
        _launch.launch(
            kernel_remesh.incircle_flip_candidates,
            dim=int(adjacency.shape[0]),
            inputs=[
                round_state,
                points,
                faces,
                adjacency,
                adjacency_edges,
                unshared,
                sorted_keys,
                edge_set,
                edge_set_mask,
                key_base,
                settled,
                out_flip,
                out_quad,
            ],
            device=device,
        )

    if wp.get_device(device).is_cuda and n >= _NATIVE_DELAUNAY_FLIP_FROM:
        # Warp annotates the triangles ``wp.array2d``, a static helper no runtime array is typed as.
        delaunay_edge_flip(points, cast("wp.array2d[wp.int32]", faces.reshape((-1, 3))))
    od.remesh._flip_interior_edges(faces, n, launch, max_iter)  # pyright: ignore[reportPrivateUsage]
    return faces


def _lexicographic_triangulation(points: wp.array[wp.vec2]) -> wp.array[wp.int32]:
    """
    Sequential lexicographic incremental triangulation (``igl::lexicographic_triangulation``).

    Returns the ``(3 * n_faces,)`` flat buffer of CCW triangles over the input point indices on
    ``points.device``, empty when the points are collinear. The output is not yet Delaunay — the
    caller flips it to Delaunay on device. On the CPU device it is a prefix view of the sweep's
    own buffer.

    The lex sort is a radix sort on the points' device; the sweep itself runs in
    [`lexicographic_triangulation`][ordito.kernels.reconstruction.lexicographic_triangulation]
    on the CPU device, single-threaded; see that kernel for why.
    """
    device = cast("wp.Device", points.device)
    n = points.size
    # The lex order is a stable radix sort of one packed sortable key per point, on the points'
    # own device, which is ``numpy.lexsort((y, x))`` exactly.
    keys, order = _launch.sort_buffers(n, wp.uint64, device)
    _launch.launch(
        kernel_reconstruction.lexicographic_keys, dim=n, inputs=[points, keys, order], device=device
    )
    _launch.radix_sort_pairs(keys, order, count=n)
    # The sweep's inputs, on the CPU device it runs on (a no-op view when that is already theirs):
    # a device-to-host ``wp.copy`` into a fresh CPU array, with no NumPy round trip in between.
    if device.is_cuda:
        points_cpu = _launch.empty(n, dtype=wp.vec2, device="cpu")
        order_cpu = _launch.empty(n, dtype=wp.int32, device="cpu")
        _launch.copy(points_cpu, points)
        _launch.copy(order_cpu, order, count=n)
    else:
        points_cpu = points
        order_cpu = odt.as_dense(order[:n])

    # A triangulation of n points has 2n - 2 - h <= 2n - 5 triangles; 2n is the guard capacity.
    max_faces = 2 * n
    hull = _launch.empty(2 * (n + 1), dtype=wp.int32, device="cpu")
    faces_cpu = _launch.empty(3 * max_faces, dtype=wp.int32, device="cpu")
    counts = _launch.zeros(2, dtype=wp.int32, device="cpu")

    _launch.launch(
        kernel_reconstruction.lexicographic_triangulation,
        dim=1,
        inputs=[points_cpu, order_cpu, wp.int32(max_faces), hull, faces_cpu, counts],
        device="cpu",
    )

    written, wanted = (int(value) for value in read_array(counts))
    if wanted > written:
        raise ValueError(
            f"delaunay_triangulation's seed wanted {wanted} triangles for {n} points but a "
            f"triangulation admits at most {max_faces}; the input is degenerate (duplicate or "
            "collinear points)."
        )
    if written == 0:
        return _launch.empty(0, dtype=wp.int32, device=device)
    if not device.is_cuda:
        return _launch.view(faces_cpu, 0, 3 * written)
    faces = _launch.empty(3 * written, dtype=wp.int32, device=device)
    _launch.copy(faces, faces_cpu, count=3 * written)
    return faces


def triangulate_point_cloud(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3] | None = None,
    *,
    num_neighbours: int = 0,
    radius: float = 0.0,
    crit_angle: float = math.pi / 2.0,
    boundary_angle: float = 0.9 * math.pi,
    max_neighbours: int = 32,
    crit_hole_length: float = -1.0,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Reconstruct a triangle mesh from an (optionally oriented) point cloud.

    Local-triangulation reconstruction, on the GPU. Each point independently builds a local
    triangle fan over its nearest neighbours in the tangent plane, greedily
    optimised toward a Delaunay-like fan (``build_local_triangulations``). A fan whose search may
    have missed a neighbour is built again from a wider one: a fan with a border (an angular gap
    wider than ``boundary_angle``) searches twice its first radius, and any other fan as far as its
    triangles' circumcircles reach, up to that double. Triangles that recur in two or three of
    these local triangulations are kept and assembled into a triangle-soup mesh (vertices are the
    input points). Non-manifold and degenerate faces are dropped and small boundary holes are
    filled, each hole measured on its own where two touch at a vertex.

    Supplied ``normals`` are **trusted**: each face is wound to agree with them, so an
    inward-facing cloud gives an inward-facing mesh. Leave them ``None`` to estimate them by PCA
    ([`estimate_normals`][ordito.points.estimate_normals]); their signs are then ignored, and the
    fans are wound against one another before they are compared. Each first faces away from the
    cloud's bounding-box centre; then, from the point of each connected part farthest from that
    centre, the fans are visited one at a time, the next always the one its visited neighbours
    agree on most, and turned to agree with them. A closed, orientable surface therefore faces
    outward whatever its shape; an open one, which has no outside, faces away from the centre at
    its farthest point. Where neighbouring fans conflict, the better-supported winding wins.

    Parameters
    ----------
    points
        ``(n,)`` point positions on the target device.
    normals
        ``(n,)`` oriented unit normals. When ``None``, unoriented normals are estimated and the
        result's orientation is derived from the mesh.
    num_neighbours
        Number of nearest neighbours used per point when ``radius <= 0``. Defaults to
        ``max_neighbours`` when neither ``num_neighbours`` nor ``radius`` is set.
    radius
        When positive, only neighbours within this distance are used (still capped at
        ``max_neighbours`` nearest). Mutually exclusive with ``num_neighbours``.
    crit_angle
        Maximum dihedral angle (radians) tolerated in a fan triangle before an edge is flipped.
    boundary_angle
        A point is a fan boundary when its neighbour ring has an angular gap wider than this.
    max_neighbours
        Per-point neighbour cap. Must not exceed
        ``kernels.reconstruction.MAX_NEIGHBOURS`` (the compile-time scratch size).
    crit_hole_length
        Boundary loops with perimeter at most this value are filled. When negative, defaults to
        ``0.1 *`` the point-cloud bounding-box diagonal.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(m,)`` referenced input points, compacted from index zero (unreferenced points dropped),
        on ``points.device``, ``m <= n``.
    faces : wp.array[wp.int32]
        ``(3 * n_faces,)`` flat triangle index buffer into ``vertices``.

    Raises
    ------
    ValueError
        If both ``num_neighbours`` and ``radius`` are positive, or ``max_neighbours`` exceeds the
        compile-time cap.
    RuntimeError
        If ``points`` and ``normals`` are not all on one device.

    Notes
    -----
    The first fan of each point is bounded by ``max_neighbours`` and a rebuilt one by
    ``max(2 * k, 100)`` neighbours (``k`` the first fan's count), and the radius grows once, to at
    most twice the first: very sparse or highly non-uniform clouds may still leave extra boundary
    holes. The doubled search of a border fan also triangulates across a gap in the cloud narrower
    than about that radius, so a hole that small closes whatever ``crit_hole_length`` says.

    See Also
    --------
    [`fill_min_weight`][ordito.holes.fill_min_weight]
    [`ordito.repair.remove_degenerate_faces`][]

    Examples
    --------
    The vertices of a sphere, with their positions as normals, reconnect into one closed surface:

    ```python
    import numpy as np

    import ordito as od

    points, _ = od.creation.icosphere(subdivisions=3)
    vertices, faces = od.reconstruction.triangulate_point_cloud(points, points)
    print(od.validation.is_watertight(vertices, faces))  # True
    labels = od.adjacency.face_connected_component_labels(faces).numpy()
    print(np.unique(labels).shape[0])  # 1
    ```
    """
    require_same_device(points=points, normals=normals)
    if num_neighbours > 0 and radius > 0.0:
        raise ValueError("pass at most one of num_neighbours and radius")
    if max_neighbours > kernel_reconstruction.MAX_NEIGHBOURS:
        raise ValueError(
            "max_neighbours must be <= "
            f"{kernel_reconstruction.MAX_NEIGHBOURS}, got {max_neighbours}"
        )

    device = points.device
    n = points.size
    if n == 0:
        # Cloned, like every other exit from this module: the returned vertices are the function's
        # own buffer on the populated path (`_clean_reconstruction`), so handing
        # back the caller's array here would make the degenerate input the one case where mutating
        # the result mutates the input.
        return _launch.clone(points), _launch.empty(0, dtype=wp.int32, device=device)

    k = num_neighbours if num_neighbours > 0 else max_neighbours
    k = min(k, max_neighbours)

    # One box serves the neighbour search and the default hole length, which would otherwise each
    # reduce the cloud and read the corners back.
    bounds = od.bounds.aabb(points)
    if crit_hole_length < 0.0:
        crit_hole_length = 0.1 * od.bounds.box_diagonal(*bounds)
    # Dense (n, k+1) nearest-neighbour table; slot 0 is the point itself and is skipped in-kernel.
    neighbor_idx, neighbor_dist = od.neighbors.query_nearest(points, points, k=k + 1, bounds=bounds)

    oriented = normals is not None
    if normals is None:
        normals = od.points.estimate_normals(points, neighbor_idx, orientation="centroid")

    # Per-point local fan triangulation: point ``v``'s fan fills ``out_tris[v, :count]``. The fans
    # in an allocation of their own, released once packed; their counts and the grown points'
    # flags in another.
    out_tris = _launch.empty(3 * n * k, dtype=wp.int32, device=device).reshape((n, k, 3))
    fan_counts, grown_flags = _launch.carve(wp.int32, [n, n], device)
    normals_mode = (
        kernel_reconstruction.NORMALS_ORIENTED
        if oriented
        else kernel_reconstruction.NORMALS_UNORIENTED
    )
    grown_radii = _launch.empty(n, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_reconstruction.build_local_triangulations,
        dim=n,
        inputs=[
            points,
            normals,
            neighbor_idx,
            neighbor_dist,
            wp.float32(radius),
            wp.float32(crit_angle),
            wp.float32(boundary_angle),
            normals_mode,
        ],
        outputs=[out_tris, fan_counts, grown_radii, grown_flags],
        device=device,
    )
    # The neighbour table's last reader: released before the fans are assembled, where the call
    # peaks.
    del neighbor_idx, neighbor_dist
    _rebuild_grown_fans(
        points,
        normals,
        grown_radii,
        grown_flags,
        k,
        bounds,
        crit_angle,
        boundary_angle,
        normals_mode,
        out_tris,
        fan_counts,
    )
    del grown_radii, normals
    # Scanned in place: each fan's packed offset is its predecessor's inclusive total, and the last
    # entry sizes the candidate buffers.
    _launch.array_scan(fan_counts, out_array=fan_counts, inclusive=True)
    # Readback: the candidate count sizes the sort buffers.
    n_candidates = int(read_scalar(fan_counts))
    if n_candidates == 0:
        return _launch.clone(points), _launch.empty(0, dtype=wp.int32, device=device)
    # The fans fill about six of a point's ``k`` slots: packed before the assembly, where the call
    # peaks, and the padded table released.
    fans = odt.empty_2d((n_candidates, 3), wp.int32, device=device)
    _launch.launch(
        kernel_array.pack_padded_rows,
        dim=(n, k),
        inputs=[out_tris, fan_counts],
        outputs=[fans],
        device=device,
    )
    del out_tris

    # Fans built without trusted normals are first wound by the flood from the farthest points of
    # the box (``_orient_fans``); trusted ones keep their winding. The candidates are the triangles
    # two or three fans agree on in one winding, sorted (``_oriented_candidate_rows``). They are
    # added one at a time in that order, the first of any two that conflict kept; where every
    # candidate around a vertex forms one fan the order changes nothing, so only the rows near a
    # conflict go through the serial builder (``_contested_rows_kept``). The small holes left are
    # filled by the gap at a pinch, with the circumscribed-circle metric, a hole no triangulation
    # closes left open.
    packed = _Fans(fans, fan_counts, k)
    keys, slots = _sorted_candidate_keys(packed, n_candidates, n)
    if not oriented:
        _orient_fans(points, packed, keys, slots, n_candidates, bounds)
    rows, rep3 = _oriented_candidate_rows(points, packed, keys, slots, n_candidates)
    if rows.shape[0] == 0:
        return _launch.clone(points), _launch.empty(0, dtype=wp.int32, device=device)
    faces = _contested_rows_kept(points, rows, rep3)
    vertices, faces, _ = od.repair.remove_unreferenced_vertices(points, faces)
    if crit_hole_length != 0.0 and faces.size > 0:
        faces = od.holes._fill_small(  # pyright: ignore[reportPrivateUsage]
            vertices,
            faces,
            crit_hole_length,
            n_vertices=vertices.size,
            metric="circumscribed",
            pinches="gap",
            all_or_nothing=True,
        )
    return vertices, faces


class _Fans(NamedTuple):
    """Every point's fan of local triangles, packed (``kernels/array.pack_padded_rows``)."""

    rows: odt.Array2dInt32
    """``(n_candidates, 3)`` the fans' triangles, a fan's contiguous, its center first."""
    inclusive_counts: wp.array[wp.int32]
    """``(n,)`` the inclusive scan of the fans' triangle counts."""
    width: int
    """The slots a fan was built in: fan slot ``v * width + j`` names point ``v``'s ``j``-th."""


def _rebuild_grown_fans(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    grown_radii: wp.array[wp.float32],
    grown_flags: wp.array[wp.int32],
    k: int,
    bounds: tuple[wp.vec3, wp.vec3],
    crit_angle: float,
    boundary_angle: float,
    normals_mode: wp.int32,
    out_tris: odt.ArrayNdInt32,
    fan_counts: wp.array[wp.int32],
) -> None:
    """
    Rebuild every fan whose radius grew, from the neighbours inside its grown radius.

    The automatic radius increase: the first fans used ``k`` neighbours, and each one that
    has a border, or whose triangles' circumcircles reach past that search, is triangulated again
    from up to ``max(2 * k, GROWN_NEIGHBOURS_MIN)`` nearest neighbours inside the radius
    ``build_local_triangulations`` gave it, which also flagged it in ``grown_flags`` (consumed).
    Its triangles replace its first fan's in its own slots.
    """
    grown_points = od.array.flatnonzero_in_place(grown_flags)
    n_grown = grown_points.size
    if n_grown == 0:
        return
    k_grown = min(max(2 * k, kernel_reconstruction.GROWN_NEIGHBOURS_MIN), points.size - 1)
    queries = od.array.gather(points, grown_points)
    # Each fan keeps only the neighbours inside its own grown radius, so its search stops there
    # (``kernel_reconstruction.grown_query_radii``): the rows agree inside the radius and the
    # slots past it stay unfilled, which the fan skips. The walks otherwise run on to all
    # ``k_grown`` neighbours, about 3x the query's time on 8 192-point crown clouds (fewer than 80
    # neighbours inside any grown radius); stopped at the largest grown radius instead, a scanned
    # cloud's queries took 4.5-5.2x (dragon, happy_buddha: the largest is 3-4x the median).
    query_radii = _launch.empty(n_grown, dtype=wp.float32, device=points.device)
    _launch.launch(
        kernel_reconstruction.grown_query_radii,
        dim=n_grown,
        inputs=[grown_points, grown_radii],
        outputs=[query_radii],
        device=points.device,
    )
    # Few grown fans get a warp each, so their serial optimizations do not wait on one another in
    # a shared warp. Measured on the rebuild kernel (CUDA): 182 fans (a crown cloud) 6.9 ms at one
    # lane, 1.35 at 32; 12 762 fans 5.6 at one, 3.7 at 8; 99 778 fans 7.4 at one, 9.5 at two.
    lanes = _launch.walk_lanes(n_grown, points.device)
    neighbor_idx, neighbor_dist = od.neighbors.query_nearest(
        points, queries, k=k_grown + 1, bounds=bounds, max_radius=query_radii
    )
    _launch.launch(
        kernel_reconstruction.rebuild_grown_local_triangulations,
        dim=n_grown * lanes,
        inputs=[
            points,
            normals,
            grown_points,
            grown_radii,
            neighbor_idx,
            neighbor_dist,
            wp.float32(crit_angle),
            wp.float32(boundary_angle),
            normals_mode,
            wp.int32(lanes),
        ],
        outputs=[out_tris, fan_counts],
        device=points.device,
    )


# The threads of each CUDA flood launch, striding over the frontier: a launch over every fan costs
# its width in device time each round, and a frontier is a band of the surface. A round's launches
# are each a chain of dependent loads a thread, so a thread's share of the frontier's rows sets
# their time: 65 536 took the flood 0.87x the time of 16 384 on dragon (131 072: 0.98x more, and
# 1.01x on bunny); fewer lanes walking a fan's rows each lost (two a fan: 1.45x on bunny).
_FLOOD_CUDA_LANES = 65536
# The round pairs a replay of the recorded loop runs between reads of its going flag: each read is
# a conditional node of its own, and the rounds past the last are no-ops (two: 0.94-0.95x on bunny
# and dragon against one; four: 0.97x more on dragon, 1.02x on bunny).
_FLOOD_REPLAY_PAIRS = 2
# The block that runs the flood's narrow rounds ahead of each pair
# (``kernels/reconstruction.flood_narrow_rounds``), and the stale fans past which a round is the
# launches' (64 to 256 alike within 2 %).
_FLOOD_NARROW_LANES = 1024
kernel_array.declare_block_dims(kernel_reconstruction.flood_narrow_rounds, (_FLOOD_NARROW_LANES,))
_FLOOD_NARROW_STALE = 128


def _orient_fans(
    points: wp.array[wp.vec3],
    fans: _Fans,
    sorted_keys: wp.array[wp.uint64],
    sorted_slots: wp.array[wp.int32],
    n_candidates: int,
    bounds: tuple[wp.vec3, wp.vec3],
) -> None:
    """
    Wind the fans of a cloud without trusted normals consistently, in place.

    Each fan first faces away from the box centre by a majority of its triangles. A flood then
    visits the fans in rounds from each component's farthest point: every round weighs the fans
    next to the visited ones by the votes of the visited fans sharing their triangles, turns each
    to its majority, and visits those whose margin reaches ``min(top, 3)`` (``top`` the round's
    largest). A round with no positive margin seeds instead: every touched fan that shares no
    triangle above the largest one that does, else that one, else the farthest unvisited point
    (``kernels/reconstruction.count_flood_votes`` and the kernels after it). Where no two fans
    conflict this is the reference's one-at-a-time flood, and where they do it places the seams
    near where that flood does. A closed surface ends facing outward and an open one away from
    the centre at its farthest point.

    Each round touches only its frontier, the unvisited fans next to visited ones, one thread a
    fan row where the work is per row. Every decision is an integer vote, a maximum or an exact
    sign, so both devices wind alike.
    """
    device = points.device
    n = points.size
    rows, inclusive_counts = fans.rows, fans.inclusive_counts
    codes = _launch.empty(n_candidates, dtype=wp.vec3i, device=device)
    _launch.launch(
        kernel_reconstruction.pack_flood_candidates,
        dim=n_candidates,
        inputs=[sorted_keys, sorted_slots, rows, inclusive_counts, wp.int32(fans.width)],
        outputs=[codes],
        device=device,
    )
    lower = np.array(bounds[0], dtype=np.float32)
    upper = np.array(bounds[1], dtype=np.float32)
    extent = upper - lower
    # The seed priority's floor: a quarter of the box diagonal squared, widened by a tenth so that
    # no point's priority is positive, in the same ``float32`` steps as the reference.
    diagonal_sq = extent[0] * extent[0] + extent[1] * extent[1] + extent[2] * extent[2]
    max_distance_sq = diagonal_sq / np.float32(4.0) * np.float32(1.1)
    center = wp.vec3(*(np.float32(0.5) * (lower + upper)))

    flipped, visited, touched, inert, margin, far_order, frontier, far_keys = _launch.carve_typed(
        [(wp.int32, n)] * 5 + [(wp.int32, 2 * n), (wp.int32, 2 * n), (wp.uint64, 2 * n)], device
    )
    stale, chosen, votes = _launch.carve(wp.int32, [n, n, 2 * n], device, zeroed=True)
    _launch.launch(
        kernel_reconstruction.start_fan_flood,
        dim=n,
        inputs=[points, rows, inclusive_counts, codes, center, wp.float32(max_distance_sq)],
        outputs=[flipped, visited, touched, inert, margin, far_keys, far_order],
        device=device,
    )
    _launch.radix_sort_pairs(far_keys, far_order, count=n)
    # The order alone; its upper half was the sort's scratch.
    far_order = _launch.view(far_order, 0, n)
    # The cursor, the going flag, the first unvisited position, and each round parity's largest
    # margin, seed, frontier count and largest inert fan.
    state = wp.array([0, 1, n, 0, -1, 0, -1, 0, -1, 0, -1, 0], dtype=wp.int32, device=device)

    fan_width = wp.int32(fans.width)

    def flood_round(slot: int, width: int) -> None:
        parity = wp.int32(slot)
        lanes = wp.int32(width)
        _launch.launch(
            kernel_reconstruction.count_flood_votes,
            dim=width,
            inputs=[
                inclusive_counts,
                codes,
                visited,
                flipped,
                stale,
                frontier,
                fan_width,
                wp.int32(n),
                parity,
                lanes,
                state,
                votes,
            ],
            device=device,
        )
        _launch.launch(
            kernel_reconstruction.settle_flood_fans,
            dim=width,
            inputs=[
                visited,
                inert,
                frontier,
                far_order,
                parity,
                lanes,
                flipped,
                stale,
                votes,
                margin,
                state,
            ],
            device=device,
        )
        _launch.launch(
            kernel_reconstruction.choose_flood_visits,
            dim=width,
            inputs=[
                rows,
                inclusive_counts,
                margin,
                inert,
                far_order,
                parity,
                lanes,
                state,
                visited,
                touched,
                stale,
                chosen,
                frontier,
            ],
            device=device,
        )
        _launch.launch(
            kernel_reconstruction.spread_flood_visits,
            dim=width,
            inputs=[
                rows,
                inclusive_counts,
                chosen,
                fan_width,
                parity,
                lanes,
                state,
                visited,
                touched,
                stale,
                frontier,
            ],
            device=device,
        )

    if wp.get_device(device).is_cpu:
        # The CPU device runs a launch's threads one after another, so every round runs in one
        # thread, each round's lanes exactly its frontier's: no launch or readback a round.
        _launch.launch(
            kernel_reconstruction.flood_rounds_serial,
            dim=1,
            inputs=[rows, inclusive_counts, codes, inert, far_order, fan_width],
            outputs=[flipped, visited, touched, stale, votes, margin, chosen, frontier, state],
            device=device,
        )
    else:
        # CUDA runs the rounds as one recorded device loop until the going flag clears, every
        # launch ``_FLOOD_CUDA_LANES`` threads striding over the frontier, whose count the kernels
        # read. A replay is ``_FLOOD_REPLAY_PAIRS`` pairs of rounds, one of each parity, each pair
        # after one block that runs the narrow rounds ahead of it; a round after the last is a
        # no-op. The block's lists, its margin counts and its seed bitsets (zeroed, and left so).
        live, stale_list, visit_list, classes = _launch.carve_typed(
            [(wp.int32, n), (wp.int32, 2 * n), (wp.int32, n), (wp.int32, 3 * n)], device
        )
        seeds = _launch.zeros(2 * ((n + 31) // 32), dtype=wp.uint32, device=device)
        hist, narrow = _launch.carve_typed(
            [(wp.int32, fans.width + 1), (wp.int32, kernel_reconstruction.NARROW_WORDS)], device
        )

        def both_parities() -> None:
            for _ in range(_FLOOD_REPLAY_PAIRS):
                _launch.launch_tiled(
                    kernel_reconstruction.flood_narrow_rounds,
                    dim=1,
                    inputs=[
                        rows,
                        inclusive_counts,
                        codes,
                        inert,
                        far_order,
                        fan_width,
                        wp.int32(_FLOOD_NARROW_STALE),
                        flipped,
                        visited,
                        touched,
                        stale,
                        votes,
                        margin,
                        frontier,
                        state,
                        live,
                        stale_list,
                        visit_list,
                        classes,
                        hist,
                        narrow,
                        seeds,
                    ],
                    device=device,
                    block_dim=_FLOOD_NARROW_LANES,
                )
                flood_round(0, _FLOOD_CUDA_LANES)
                flood_round(1, _FLOOD_CUDA_LANES)

        going = kernel_reconstruction.FLOOD_GOING
        run_device_loop(device, odt.as_dense(state[going : going + 1]), both_parities)
    _launch.launch(
        kernel_reconstruction.flip_fan_windings,
        dim=(n, fans.width),
        inputs=[flipped, inclusive_counts, rows],
        device=device,
    )


def _oriented_candidate_rows(
    points: wp.array[wp.vec3],
    fans: _Fans,
    keys: wp.array[wp.uint64],
    slots: wp.array[wp.int32],
    n_candidates: int,
) -> tuple[odt.Array2dInt32, wp.array[wp.int32]]:
    """
    Return the candidate triangles as rows in the order the builder adds them, and the ``t3`` count.

    The count stays on the device, a ``(1,)`` array: only a cloud with a contested region reads it
    ([`_contested_rows_kept`][ordito.reconstruction._contested_rows_kept]).

    A triangle three fans agree on in one winding (``t3``), else two (``t2``); a degenerate one is
    kept, as the builder rejects only a repeated vertex. Each row is stored lowest vertex
    first and the rows ascend lexicographically, the ``t3`` rows first, by two stable sorts.
    ``keys`` and ``slots`` are the fan slots grouped by vertex set
    ([`_sorted_candidate_keys`][ordito.reconstruction._sorted_candidate_keys]).
    """
    device = points.device
    n = points.size
    fan_args = [fans.rows, fans.inclusive_counts, wp.int32(fans.width)]
    # The flags and the codes in the payload's upper half and a buffer of their own.
    flags = _launch.view(slots, n_candidates, 2 * n_candidates)
    codes = _launch.empty(n_candidates, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_reconstruction.classify_oriented_repeats,
        dim=n_candidates,
        inputs=[keys, slots, *fan_args, wp.int32(n_candidates)],
        outputs=[flags, codes],
        device=device,
    )
    _launch.array_scan(flags, out_array=flags, inclusive=True)
    rep3 = _launch.zeros(1, dtype=wp.int32, device=device)
    # Readback: the candidate count sizes the rows, and its sort.
    m = int(read_scalar(flags))
    rows = odt.empty_2d((m, 3), wp.int32, device=device)
    if m == 0:
        return rows, rep3
    low, high, high_sorted, order = _launch.carve_typed(
        ((wp.uint64, 2 * m), (wp.uint64, 2 * m), (wp.uint64, 2 * m), (wp.int32, 2 * m)), device
    )
    _launch.launch(
        kernel_reconstruction.emit_oriented_repeats,
        dim=n_candidates,
        inputs=[flags, codes, slots, *fan_args, wp.uint64(n)],
        outputs=[rows, low, high, order, rep3],
        device=device,
    )
    # Least significant key first: the stable second sort keeps the first one's order on ties.
    _launch.radix_sort_pairs(low, order, count=m, end_bit=max(1, (n * n - 1).bit_length()))
    _launch.copy(high_sorted, od.array.gather(_launch.view(high, 0, m), _launch.view(order, 0, m)))
    _launch.radix_sort_pairs(high_sorted, order, count=m, end_bit=max(1, (2 * n - 1).bit_length()))
    ordered = od.array.gather(rows, _launch.view(order, 0, m))
    return odt.as_array2d(ordered, wp.int32), rep3


# How far from a conflict the builder runs: the rows that touch a vertex within this many rings
# of one. One ring makes every vertex a deleted face touches keep its whole star in the builder,
# and each delete-and-add round can reach one ring further.
_CONTESTED_RINGS = 1 + kernel_mesh_builder.COMPLICATING_ROUNDS


def _contested_rows_kept(
    points: wp.array[wp.vec3], rows: odt.Array2dInt32, rep3: wp.array[wp.int32]
) -> wp.array[wp.int32]:
    """
    Return the candidate rows the builder keeps, flat, in their order.

    ``rep3`` is the ``(1,)`` device count of the ``t3`` rows, which lead ``rows``.

    A vertex is *clean* when its rows share no directed edge and chain into one fan: the builder
    adds such rows whatever its order. Every other vertex seeds a contested region, and only the
    rows within ``_CONTESTED_RINGS`` of a seed run through the serial builder, in their global
    order (``kernels/algorithms/mesh_builder``). Its decisions near the seeds read only rings that
    are complete in the region, and the hole walk of its delete rounds continues past them along
    the clean vertices' single hole edges.

    The builder runs on the CPU device whatever the input's: a CUDA thread chasing the rings
    measured about 16x slower. A region of many rows splits by its components, which assemble on
    host threads ([`_run_mesh_builder`][ordito.reconstruction._run_mesh_builder]).
    """
    device = rows.device
    m = rows.shape[0]
    n = points.size
    keys, edge_rows = _launch.sort_buffers(3 * m, wp.uint64, device)
    _launch.launch(
        kernel_reconstruction.directed_edge_keys,
        dim=(m, 3),
        inputs=[rows, wp.uint64(n)],
        outputs=[keys, edge_rows],
        device=device,
    )
    _launch.radix_sort_pairs(keys, edge_rows, count=3 * m, end_bit=max(1, (n * n - 1).bit_length()))
    # The zeroed tables (the row conflicts, the contested vertices) in one allocation, and the
    # unfilled ones (each vertex's ring distance and hole successor, the contested rows) in another.
    conflict, vertex_flags = _launch.carve(wp.int32, [m, n], device, zeroed=True)
    distance, hole_next, row_flags = _launch.carve(wp.int32, [n, n, m], device)
    _launch.launch(
        kernel_reconstruction.mark_shared_directed_edges,
        dim=3 * m,
        inputs=[keys, edge_rows, wp.int32(3 * m)],
        outputs=[conflict],
        device=device,
    )
    flat_rows = cast(wp.array[wp.int32], rows.flatten())
    vertex_rows, offsets = od.adjacency.vertex_face_adjacency(flat_rows, n_vertices=n)
    _launch.launch(
        kernel_reconstruction.classify_candidate_stars,
        dim=n,
        inputs=[rows, vertex_rows, offsets, conflict],
        outputs=[distance, hole_next],
        device=device,
    )
    # One ring past the region, so its outermost vertices know their stars are not complete.
    for ring in range(1, _CONTESTED_RINGS + 2):
        _launch.launch(
            kernel_reconstruction.grow_seed_rings,
            dim=m,
            inputs=[rows, wp.int32(ring), distance],
            device=device,
        )
    _launch.launch(
        kernel_reconstruction.mark_contested_rows,
        dim=m,
        inputs=[rows, distance, wp.int32(_CONTESTED_RINGS)],
        outputs=[row_flags, vertex_flags],
        device=device,
    )
    contested = od.array.flatnonzero_in_place(row_flags)
    if contested.size == 0:
        return flat_rows
    used = od.array.flatnonzero_in_place(vertex_flags)
    global_to_local = _launch.full(n, -1, dtype=wp.int32, device=device)
    complete = _launch.empty(used.size, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_reconstruction.localize_contested_vertices,
        dim=used.size,
        inputs=[used, distance, wp.int32(_CONTESTED_RINGS)],
        outputs=[global_to_local, complete],
        device=device,
    )
    local_rows = odt.empty_2d((contested.size, 3), wp.int32, device=device)
    _launch.launch(
        kernel_reconstruction.localize_rows,
        dim=contested.size,
        inputs=[contested, rows, global_to_local],
        outputs=[local_rows],
        device=device,
    )
    # Readback: the region's rows below the class boundary (``rep3``, the ``t3`` count) are the
    # builder's first call; the contested rows ascend, so it is one search of them on the host.
    # Read here, not where the count is formed, so that a cloud with no contested row reads
    # neither.
    contested_np = read_array(contested)
    n_rep3 = int(read_scalar(rep3, index=0))
    n_rep3_local = int(np.searchsorted(contested_np, n_rep3))
    state = _run_mesh_builder(
        od.array.gather(points, used),
        local_rows,
        n_rep3_local,
        complete,
        used,
        global_to_local,
        hole_next,
    )
    keep = _launch.ones(m, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_reconstruction.apply_builder_state,
        dim=contested.size,
        inputs=[contested, _launch.clone(state, device=device), kernel_mesh_builder.FACE_ADDED],
        outputs=[keep],
        device=device,
    )
    kept = od.array.flatnonzero_in_place(keep)
    return cast(wp.array[wp.int32], od.array.gather(rows, kept).flatten())


def _run_mesh_builder(
    points: wp.array[wp.vec3],
    rows: odt.Array2dInt32,
    n_rep3: int,
    complete: wp.array[wp.int32],
    local_to_global: wp.array[wp.int32],
    global_to_local: wp.array[wp.int32],
    hole_next: wp.array[wp.int32],
) -> wp.array[wp.int32]:
    """
    Run ``mesh_builder``'s assembly on the CPU device; return each row's state.

    The region's components share no vertex, so they assemble apart: packed into groups of
    about equal rows, a group a launch, the groups' launches of each phase running on as many
    host threads (a CPU launch releases the interpreter), and the rounds' stopping tests summed
    over them between phases ([`_builder_groups`][ordito.reconstruction._builder_groups]).
    """
    host = "cpu"
    n_rows = rows.shape[0]
    if _builder_group_count(n_rows) == 1:
        return _run_mesh_builder_serial(
            points, rows, n_rep3, complete, local_to_global, global_to_local, hole_next
        )
    rows_np, face_order, face_offsets, rep3_ends, vertices, vertex_offsets = _builder_groups(
        rows, points.size, n_rep3
    )
    n_groups = face_offsets.size - 1
    capacity = 6 * n_rows
    records = _launch.empty(4 * capacity, dtype=wp.int32, device=host)
    edge_per_vertex = _launch.full(points.size, -1, dtype=wp.int32, device=host)
    edge_per_face = _launch.empty(n_rows, dtype=wp.int32, device=host)
    cursors, counts = _launch.carve(wp.int32, [n_groups, _BUILDER_MARK_SPLIT * n_groups], host)
    tris = wp.array(rows_np[face_order], dtype=wp.int32, device=host)
    vertex_list = wp.array(vertices, dtype=wp.int32, device=host)
    state = _launch.empty(n_rows, dtype=wp.int32, device=host)
    active = _launch.empty(n_rows, dtype=wp.int32, device=host)
    marked = _launch.empty(n_rows, dtype=wp.int32, device=host)
    vacant = _launch.empty(capacity // 2, dtype=wp.int32, device=host)
    shared = [
        _launch.clone(points, device=host),
        _launch.clone(complete, device=host),
        _launch.clone(local_to_global, device=host),
        _launch.clone(global_to_local, device=host),
        _launch.clone(hole_next, device=host),
    ]
    starts, marks, renews = [], [], []
    for g in range(n_groups):
        topology = kernel_halfedge.HalfEdges()
        topology.next = _launch.view(records, 0, capacity)
        topology.prev = _launch.view(records, capacity, 2 * capacity)
        topology.org = _launch.view(records, 2 * capacity, 3 * capacity)
        topology.left = _launch.view(records, 3 * capacity, 4 * capacity)
        topology.edge_per_vertex = edge_per_vertex
        topology.edge_per_face = edge_per_face
        topology.count = _launch.view(cursors, g, g + 1)
        faces = [wp.int32(int(face_offsets[g])), wp.int32(int(face_offsets[g + 1]))]
        group_vertices = [
            vertex_list,
            wp.int32(int(vertex_offsets[g])),
            wp.int32(int(vertex_offsets[g + 1])),
        ]
        first_edge = wp.int32(6 * int(face_offsets[g]))
        starts.append(
            wp.launch(
                kernel_mesh_builder.start_candidate_group,
                dim=1,
                inputs=[
                    tris,
                    faces[0],
                    wp.int32(int(rep3_ends[g])),
                    faces[1],
                    *group_vertices,
                    first_edge,
                    topology,
                    active,
                    marked,
                ],
                outputs=[state],
                device=host,
                record_cmd=True,
            )
        )
        # The marking only reads the rings, so it splits the vertices instead, in more ranges
        # than threads: its hole walks crowd in a few.
        for k in range(_BUILDER_MARK_SPLIT * g, _BUILDER_MARK_SPLIT * (g + 1)):
            n_ranges = _BUILDER_MARK_SPLIT * n_groups
            mark_range = [
                wp.int32(vertices.size * k // n_ranges),
                wp.int32(vertices.size * (k + 1) // n_ranges),
            ]
            marks.append(
                wp.launch(
                    kernel_mesh_builder.mark_candidate_group,
                    dim=1,
                    inputs=[*shared, vertex_list, *mark_range, wp.int32(k), topology, marked],
                    outputs=[counts],
                    device=host,
                    record_cmd=True,
                )
            )
        renews.append(
            wp.launch(
                kernel_mesh_builder.renew_candidate_group,
                dim=1,
                inputs=[
                    tris,
                    *faces,
                    *group_vertices,
                    first_edge,
                    wp.int32(g),
                    topology,
                    active,
                    marked,
                    vacant,
                ],
                outputs=[state, counts],
                device=host,
                record_cmd=True,
            )
        )

    with concurrent.futures.ThreadPoolExecutor(n_groups) as pool:

        def run(commands: list[Any]) -> int:
            # One phase's launches; the sum of the counts they wrote, one a launch (a start
            # writes none).
            if n_groups == 1:
                for command in commands:
                    command.launch()
            else:
                list(pool.map(lambda command: command.launch(), commands))
            return int(read_array(counts)[: len(commands)].sum())

        run(starts)
        for _ in range(kernel_mesh_builder.COMPLICATING_ROUNDS):
            if run(marks) == 0:
                break
            if run(renews) == 0:
                break
    by_row = np.empty(n_rows, dtype=np.int32)
    by_row[face_order] = read_array(state)
    return wp.array(by_row, dtype=wp.int32, device=host)


def _run_mesh_builder_serial(
    points: wp.array[wp.vec3],
    rows: odt.Array2dInt32,
    n_rep3: int,
    complete: wp.array[wp.int32],
    local_to_global: wp.array[wp.int32],
    global_to_local: wp.array[wp.int32],
    hole_next: wp.array[wp.int32],
) -> wp.array[wp.int32]:
    """Run ``mesh_builder.build_candidate_mesh``, the whole region in one launch."""
    host = "cpu"
    n_rows = rows.shape[0]
    capacity = 6 * n_rows
    topology = kernel_halfedge.HalfEdges()
    records = _launch.empty(4 * capacity, dtype=wp.int32, device=host)
    topology.next = _launch.view(records, 0, capacity)
    topology.prev = _launch.view(records, capacity, 2 * capacity)
    topology.org = _launch.view(records, 2 * capacity, 3 * capacity)
    topology.left = _launch.view(records, 3 * capacity, 4 * capacity)
    topology.edge_per_vertex = _launch.empty(points.size, dtype=wp.int32, device=host)
    topology.edge_per_face = _launch.empty(n_rows, dtype=wp.int32, device=host)
    topology.count = _launch.empty(1, dtype=wp.int32, device=host)
    state = _launch.empty(n_rows, dtype=wp.int32, device=host)
    _launch.launch(
        kernel_mesh_builder.build_candidate_mesh,
        dim=1,
        inputs=[
            _launch.clone(points, device=host),
            _launch.clone(rows, device=host),
            wp.int32(n_rep3),
            _launch.clone(complete, device=host),
            _launch.clone(local_to_global, device=host),
            _launch.clone(global_to_local, device=host),
            _launch.clone(hole_next, device=host),
            wp.array(np.arange(points.size, dtype=np.int32), dtype=wp.int32, device=host),
            topology,
            _launch.empty(n_rows, dtype=wp.int32, device=host),
            _launch.empty(n_rows, dtype=wp.int32, device=host),
            _launch.empty(capacity // 2, dtype=wp.int32, device=host),
        ],
        outputs=[state],
        device=host,
    )
    return state


# The builder's groups: at most this many, each of at least this many rows (fewer rows run as one),
# and the vertex ranges a group's thread marks.
_BUILDER_GROUPS = 8
_BUILDER_GROUP_ROWS = 8192
_BUILDER_MARK_SPLIT = 4


def _builder_group_count(n_rows: int) -> int:
    """Return the builder's group count for ``n_rows`` region rows."""
    return min(_BUILDER_GROUPS, os.cpu_count() or 1, max(1, n_rows // _BUILDER_GROUP_ROWS))


def _builder_groups(
    rows: odt.Array2dInt32, n_vertices: int, n_rep3: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Pack the region's components into the builder's groups, about equal in rows.

    Returns the rows on the host, the order that puts them in groups (each group's ascending),
    the groups' row offsets, each group's end of its ``t3`` rows, the rows' vertices in group
    order, and the groups' vertex offsets. The largest components go first, each to the group
    holding fewest rows.
    """
    n_rows = rows.shape[0]
    n_groups = _builder_group_count(n_rows)
    rows_np = read_array(rows)  # Readback: the builder runs on the host and reads these rows.
    in_rows = np.zeros(n_vertices, dtype=bool)
    in_rows[rows_np.ravel()] = True
    vertices = np.flatnonzero(in_rows).astype(np.int32)
    row_group = np.zeros(n_rows, dtype=np.uint8)
    vertex_group = np.zeros(vertices.size, dtype=np.uint8)
    if n_groups > 1:
        # Readback: the grouping is host bookkeeping for the host builder. A label is the
        # smallest vertex of its component, so the sizes are a count by label. The rows are
        # triangles, hooked as the threads form their edges from the flat buffer.
        labels = read_array(
            component_labels(
                kernel_connected_components.ecl_init_parent_faces,
                kernel_connected_components.ecl_hook_faces,
                [rows.flatten()],
                n_rows,
                n_vertices,
                rows.device,
            )
        )
        row_labels = labels[rows_np[:, 0]]
        sizes = np.bincount(row_labels, minlength=n_vertices)
        components = np.flatnonzero(sizes)
        loads = [(0, g) for g in range(n_groups)]
        component_group = np.zeros(n_vertices, dtype=np.uint8)
        for c in components[np.argsort(-sizes[components], kind="stable")]:
            load, g = heapq.heappop(loads)
            component_group[c] = g
            heapq.heappush(loads, (load + int(sizes[c]), g))
        row_group = component_group[row_labels]
        vertex_group = component_group[labels[vertices]]
    face_order = np.argsort(row_group, kind="stable").astype(np.int32)
    group_rows = np.bincount(row_group, minlength=n_groups)
    face_offsets = np.concatenate([[0], np.cumsum(group_rows)])
    rep3_ends = face_offsets[:-1] + np.bincount(row_group[:n_rep3], minlength=n_groups)
    vertex_order = np.argsort(vertex_group, kind="stable")
    vertex_offsets = np.concatenate([[0], np.cumsum(np.bincount(vertex_group, minlength=n_groups))])
    return rows_np, face_order, face_offsets, rep3_ends, vertices[vertex_order], vertex_offsets


def _sorted_candidate_keys(
    fans: _Fans, n_candidates: int, n: int
) -> tuple[wp.array[wp.uint64], wp.array[wp.int32]]:
    """
    Sort the fan slots by their triangle's unoriented key, the slot as payload.

    The flood that winds unoriented fans and the oriented classes both read the fans' triangles
    grouped by vertex set this way. The buffers are double-width, the radix sort's scratch in
    their upper halves, which the classes reuse.
    """
    device = fans.rows.device
    keys, slots = _launch.sort_buffers(n_candidates, wp.uint64, device)
    _launch.launch(
        kernel_reconstruction.candidate_triangle_keys,
        dim=(n, fans.width),
        inputs=[fans.rows, fans.inclusive_counts, wp.int32(fans.width), wp.uint64(n)],
        outputs=[keys, slots],
        device=device,
    )
    # Three indices below ``n`` pack below ``n ** 3``, so the sort orders only those low bits.
    _launch.radix_sort_pairs(
        keys, slots, count=n_candidates, end_bit=min(64, max(1, (n**3 - 1).bit_length()))
    )
    return keys, slots


def screened_poisson(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    *,
    depth: int = 8,
    full_depth: int = 5,
    scale: float = 1.1,
    point_weight: float | None = None,
    solver_iterations: int | None = None,
    solver_tolerance: float = 1e-5,
    confidence: bool = False,
    method: Literal["dense", "adaptive", "octree"] = "dense",
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Screened-Poisson surface reconstruction from an oriented point cloud (Kazhdan PoissonRecon).

    GPU-native reimplementation of the screened-Poisson filter (PyMeshLab's
    ``generate_surface_reconstruction_screened_poisson``, ``open3d``'s
    ``create_from_point_cloud_poisson``). A dense node-centered grid over a padded bounding cube is
    used instead of PoissonRecon's octree: the oriented normals are trilinearly splatted into a
    smoothed vector field ``V`` (with a density weight ``W``), the indicator function ``x`` is
    recovered by solving the screened-Poisson system ``(L_N + point_weight * W) x = -div V``
    matrix-free with a multigrid-preconditioned conjugate gradient, and the iso-surface is
    extracted with [`levelset.marching_cubes`][ordito.levelset.marching_cubes] at the iso-value
    given by the average of ``x`` over the input points. A **cascadic** coarse-to-fine schedule
    solves the system from ``full_depth`` up to ``depth``, prolonging each level's solution as the
    next level's initial guess (mirroring PoissonRecon's multigrid hierarchy); ``method`` describes
    the adaptive backend's variant of the schedule, and ``method="octree"`` instead reproduces
    PoissonRecon's own system and solver, the surface ``open3d`` returns.

    ``normals`` are **required** and must be globally consistently oriented (all pointing outward or
    all inward): the reconstruction encodes the surface orientation in the sign of the vector field,
    and [`estimate_normals`][ordito.points.estimate_normals] performs no global orientation.

    Parameters
    ----------
    points
        ``(n,)`` point positions on the target device (``n >= 3``).
    normals
        ``(n,)`` oriented unit normals (their magnitude is used as a confidence weight when
        ``confidence`` is set).
    depth
        Finest grid depth: the finest grid has ``2**depth + 1`` nodes per axis. Memory grows as the
        cube of this; ``depth=8`` (a ``257**3`` grid) is a safe default, and a ``depth`` above
        ``10`` raises. This is the single biggest lever on both cost and quality — see Notes before
        lowering it.
    full_depth
        Coarsest depth of the cascade (``3 <= full_depth <= depth``). The dense backend solves the
        system at every depth from ``full_depth`` to ``depth``; the adaptive one solves its dense
        base at ``max(full_depth, depth - 2)`` and a band level at every depth above it.
    scale
        Ratio between the reconstruction cube's side and the point cloud's largest bounding-box
        extent (``>= 1``, so the cube always contains the cloud); ``1.1`` pads the cloud by 10 %.
    point_weight
        Screening weight ``alpha`` tying the iso-surface to the input samples. ``0`` recovers the
        unscreened Poisson reconstruction (a tiny epsilon is still added to keep the operator SPD).
        ``None`` is ``4`` for ``"dense"`` and ``"adaptive"``, and ``2`` for ``"octree"``, which
        multiplies it by the samples' mean area weight as PoissonRecon does.
    solver_iterations
        Maximum conjugate-gradient iterations per dense level (every level of the dense backend,
        the adaptive backend's dense base). The default leaves room: the multigrid-preconditioned
        solve reaches the default tolerance in a dozen or so at any depth. The adaptive backend's
        band levels instead run a fixed, smaller number of Jacobi-preconditioned rounds, capped by
        this value: each only corrects its coarser level's solution near the surface. ``None`` is
        ``100``, and for ``"octree"`` ``8``: the Gauss-Seidel sweeps of each depth.
    solver_tolerance
        Relative residual tolerance for the conjugate-gradient solves (not read by ``"octree"``).
        A dense level that stops at ``solver_iterations`` above it warns; an adaptive band level
        stops at it or at its fixed round count and never warns. The system is solved in
        ``float32``, whose rounding bounds the relative residual either backend can actually reach
        at a few ``1e-6`` -- a tolerance below that is never met and only spends the whole
        iteration budget.
    confidence
        When ``True``, weight each sample's splat by ``|normals[i]|`` (treating the normal magnitude
        as a per-sample confidence), matching PoissonRecon's ``confidence`` flag. Not available
        with ``"octree"``, which, like ``open3d``, uses unit normals.
    method
        Solver backend. ``"dense"`` (default) solves on the whole node lattice described above.
        ``"adaptive"`` solves the same lattice's system stored only near the surface: below
        ``max(full_depth, depth - 2)`` the lattice is dense, and every finer level keeps only the
        ``8**3``-node bricks around the samples and around the coarser level's surface, solving for
        that band with the lattice away from it held at the coarser solution (every coarser level's
        data is the finest level's, restricted, so that solution is a valid boundary value). Its
        surface agrees with ``dense`` to a small fraction of a cell, its cost follows the surface
        rather than the volume, and it runs at ``depth=10``, whose dense lattice does not fit a
        32 GB device. With ``depth == full_depth`` there is no band and it is the dense solve.
        ``"octree"`` solves PoissonRecon's system the way ``open3d``'s
        ``create_from_point_cloud_poisson`` does, at the same parameters: hierarchical trilinear
        elements of every depth, active only near the samples above ``full_depth``, a normal field
        splatted at each sample's estimated depth, screening scaled by the samples' mean area, and
        one cascadic pass of ``solver_iterations`` Gauss-Seidel sweeps per depth -- not a converged
        solve, and the surface follows that. Its mesh is ``open3d``'s, run on one thread: the same
        vertices and triangles, stitched across changes of depth as ``open3d`` stitches them,
        except where ``open3d``'s minimal-area split of a polygon is decided by rounding (a few
        percent of the triangles; the surface is the same). Those triangles are returned as is:
        not filtered for degeneracy nor reoriented.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_vertices,)`` iso-surface vertices on ``points.device``.
    faces : wp.array[wp.int32]
        ``(3 * n_faces,)`` flat triangle index buffer. With ``"dense"`` and ``"adaptive"`` it is
        free of degenerate triangles in
        [`face_nondegenerate_mask`][ordito.triangles.face_nondegenerate_mask]'s sense and oriented
        outward ([`make_normals_outward`][ordito.repair.make_normals_outward]); with ``"octree"``
        it is ``open3d``'s winding. Every extraction keeps every vertex a small fraction of a
        lattice edge off the lattice nodes, which bounds every marching-cubes triangle's altitudes
        away from zero without changing the surface's topology, so the guarantee costs no hole; a
        lattice so fine that its spacing nears the merge tolerance falls back to dropping the faces
        ([`remove_degenerate_faces`][ordito.repair.remove_degenerate_faces]).

    Raises
    ------
    ValueError
        If ``points`` has fewer than 3 points, ``normals`` does not have one entry per point, the
        depth/scale parameters are out of range, ``method`` is not ``"dense"``, ``"adaptive"`` or
        ``"octree"``, or with ``"octree"`` ``confidence`` is set or no normal is nonzero.
    RuntimeError
        If ``points`` and ``normals`` are not all on one device.

    Warns
    -----
    UserWarning
        When a dense level's conjugate-gradient solve (any level of the dense backend, the adaptive
        backend's dense base) stops at ``solver_iterations`` with its residual still above
        ``solver_tolerance``: the surface is then extracted from an unconverged field. The
        adaptive backend's band levels are not checked (see ``solver_iterations``).
    UserWarning
        With ``method="adaptive"``, when the extraction meets crossing cells its narrow band cannot
        hold (as a degenerate, for instance coplanar, cloud does): those cells are dropped and the
        surface has holes.

    See Also
    --------
    [`triangulate_point_cloud`][ordito.reconstruction.triangulate_point_cloud]
    [`ball_pivoting`][ordito.reconstruction.ball_pivoting]
    [`estimate_normals`][ordito.points.estimate_normals]

    Notes
    -----
    The whole system is solved in index space (grid spacing ``1``); the world scale is reapplied by
    marching cubes via the cube bounds, so the extracted level set is invariant to that scale. The
    per-node density normalization ``V /= max(W, eps)`` is cruder than PoissonRecon's kernel-density
    estimate and can bulge on strongly anisotropic clouds. The screening weight ``point_weight`` is
    not area-normalized as in PoissonRecon, so its numeric scale differs; ``4`` is a reasonable
    default for unit-scale clouds.

    Under [`is_deterministic`][ordito.config.is_deterministic] the splat and the adaptive
    backend's restriction add their terms in one fixed order, so repeated calls return identical
    buffers on CUDA; otherwise they add in arrival order and the surface can move in its last bits
    between calls.

    **Choosing ``depth``.** The useful depth follows the cloud's *sampling density*, not its size,
    and past that point extra depth costs time without buying fidelity -- once the grid outruns the
    samples, accuracy can get worse rather than better. The default of ``8`` matches PoissonRecon's
    own; for a known cloud density it is worth lowering. The ``adaptive`` backend makes a finer
    lattice affordable -- its cost follows the surface -- but not more faithful than the sampling
    supports.

    **``point_weight=0`` is ill-conditioned.** Screening is what conditions the operator; at ``0``
    only the ``1e-4`` floor above keeps it SPD, so the conjugate gradient stops on a solution whose
    level set is genuinely uncertain and can move between runs on the same input. So ``0`` is for
    comparing *against* a screened reconstruction, not for producing one -- and do not pin a count
    taken from it.

    Examples
    --------
    A closed surface from the oriented vertices of a sphere, on a coarse lattice:

    ```python
    import numpy as np

    import ordito as od

    points, _ = od.creation.icosphere(subdivisions=3)
    vertices, faces = od.reconstruction.screened_poisson(points, points, depth=5, full_depth=4)
    print(od.validation.is_watertight(vertices, faces))  # True
    labels = od.adjacency.face_connected_component_labels(faces).numpy()
    print(np.unique(labels).shape[0])  # 1
    ```
    """
    require_same_device(points=points, normals=normals)
    if not (3 <= full_depth <= depth <= 10):
        raise ValueError(
            "screened_poisson requires 3 <= full_depth <= depth <= 10, got "
            f"full_depth={full_depth}, depth={depth}."
        )
    if scale < 1.0:
        # A cube smaller than the cloud's own bounding box leaves points outside
        # ``[cube_lower, cube_upper]``; the grid samplers clamp their cell index into range rather
        # than raising, so those points would silently splat onto the boundary node instead of
        # being rejected or the cube being grown.
        raise ValueError(f"screened_poisson requires scale >= 1, got {scale}.")
    if method not in ("dense", "adaptive", "octree"):
        raise ValueError(
            f"screened_poisson method must be 'dense', 'adaptive' or 'octree', got {method!r}."
        )
    if method == "octree" and confidence:
        raise ValueError("screened_poisson with method='octree' does not take confidence=True.")
    if point_weight is None:
        point_weight = 2.0 if method == "octree" else 4.0
    if solver_iterations is None:
        solver_iterations = 8 if method == "octree" else 100

    device = points.device
    n = points.size
    if n < 3:
        raise ValueError(f"screened_poisson requires at least 3 points, got {n}.")
    if normals.size != n:
        # Every splat and sampling kernel reads ``normals[i]`` for each point ``i``.
        raise ValueError(
            f"screened_poisson requires one normal per point, got {normals.size} normals for "
            f"{n} points."
        )

    bounds = od.bounds.aabb(points)
    cube_lower, cube_upper, cube_size = _poisson_cube(points, scale, bounds=bounds)
    # Effective screening weight: a floor keeps the operator SPD even at point_weight == 0.
    screen = max(float(point_weight), 1e-4)

    if method == "octree":
        return _screened_poisson_octree(
            points,
            normals,
            bounds,
            scale=scale,
            depth=depth,
            full_depth=full_depth,
            point_weight=float(point_weight),
            iterations=solver_iterations,
        )
    if method == "adaptive" and full_depth < depth:
        vertices, faces = _screened_poisson_band(
            points,
            normals,
            cube_lower,
            cube_size,
            depth=depth,
            full_depth=full_depth,
            screen=screen,
            solver_iterations=solver_iterations,
            solver_tolerance=solver_tolerance,
            confidence=confidence,
        )
    else:
        solution, res = _poisson_dense_solve(
            points,
            normals,
            cube_lower,
            cube_size,
            depth,
            full_depth,
            screen,
            confidence,
            solver_iterations,
            solver_tolerance,
            device,
        )
        iso = _field_iso_value(
            solution, res, cube_lower, float(res - 1) / cube_size, points, normals, confidence
        )
        vertices, faces = od.levelset.marching_cubes(
            odt.as_array3d(solution.reshape((res, res, res)), wp.float32),
            iso,
            bounds=(cube_lower, cube_upper),
            edge_margin=kernel_levelset.lattice_edge_margin(cube_size / float(res - 1)),
        )

    # Both extractions keep every vertex ``kernel_levelset.lattice_edge_margin`` of an edge off the
    # lattice nodes, which is what makes the surface free of degenerate faces: without it a vertex
    # lands within rounding of a node wherever the level set grazes one, and the slivers around it
    # fall under ``face_nondegenerate_mask``'s absolute tolerance -- dozens a call at depth 9, and
    # removing
    # them opened the closed surface, since their neighbours do not share their vertices. This
    # drop is then a guard for a lattice so fine its spacing nears that tolerance. It is
    # deliberately *not* the full ``_clean_reconstruction`` tail the other three reconstructions
    # use: welding coincident vertices manufactures non-manifold edges.
    vertices, faces = od.repair.remove_degenerate_faces(vertices, faces)
    if faces.size > 0:
        faces = od.repair.make_normals_outward(vertices, faces)
    return vertices, faces


def _screened_poisson_octree(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    bounds: tuple[wp.vec3, wp.vec3],
    *,
    scale: float,
    depth: int,
    full_depth: int,
    point_weight: float,
    iterations: int,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Back [`screened_poisson`][ordito.reconstruction.screened_poisson]'s ``method="octree"``.

    ``kernels/algorithms/poisson_octree`` has the system and the schedule: merge the points per
    finest cell, estimate their density and depth, splat the normals, mark the active nodes, form
    every depth's right-hand side, run the cascade, take the iso-value at the samples and extract
    each depth's leaf cells.
    """
    device = points.device
    n = points.size
    kernel_depth = depth - 2
    # The extraction's dense cell numbering.
    cell_offsets_host = [sum(8**e for e in range(d)) for d in range(depth + 2)]
    cell_offsets = _launch.array(np.asarray(cell_offsets_host, np.int32), wp.int32, device=device)

    # The unit-cube map ``(1 / side, -corner / side)`` in the upstream's ``float32`` arithmetic:
    # the cube's side and corner rounded the way PoissonRecon forms them (centre and extent of the
    # ``float32`` bounding box, ``1 / side`` taken in ``float64`` and rounded). The clouds this
    # backend is matched against often sit on a lattice whose planes the octree's cell faces land
    # on, where a last-bit difference moves a point into the next cell.
    box_lower = np.asarray(odt.vec3_floats(bounds[0]), dtype=np.float32)
    box_upper = np.asarray(odt.vec3_floats(bounds[1]), dtype=np.float32)
    center = (box_upper + box_lower) / np.float32(2.0)
    side = np.float32((box_upper - box_lower).max()) * np.float32(scale)
    corner = center - side / np.float32(2.0)
    side_inverse = np.float32(1.0 / float(side))
    unit_scale = wp.float32(float(side_inverse))
    unit_shift = wp.vec3(*(-corner * side_inverse).tolist())
    keys = _launch.empty(n, dtype=wp.int32, device=device)
    positions, unit_normals = _launch.carve(wp.vec3, [n, n], device)
    _launch.launch(
        kernel_octree.octree_point_keys,
        dim=n,
        inputs=[points, normals, unit_scale, unit_shift, depth],
        outputs=[keys, positions, unit_normals],
        device=device,
    )
    sentinel = 8**depth
    sample_keys, inverse, sample_counts = od.grouping.unique_1d(
        keys, return_inverse=True, return_counts=True, max_value=sentinel
    )
    n_groups = sample_keys.size
    # The last group holds the points with no usable normal, when there are any.
    n_samples = n_groups
    n_merged = n
    if int(read_scalar(sample_keys)) == sentinel:
        n_samples -= 1
        # The dropped points' count, read only when there are any: the iso-value's divisor.
        n_merged -= int(read_scalar(sample_counts))
    if n_samples == 0:
        raise ValueError("screened_poisson requires at least one point with a nonzero normal.")
    sample_positions = _octree_group_sums(positions, inverse, n_groups)
    sample_normals = _octree_group_sums(unit_normals, inverse, n_groups)
    # The per-point tables are dead once merged.
    del keys, inverse, positions, unit_normals
    # Every per-cell and per-node table is stored by brick, for the bricks a write or a read can
    # reach (``kernels/algorithms/poisson_octree``'s storage note): the cells' decided from the
    # samples, the nodes' from the flags.
    #
    # The cell bricks every per-cell table but the carried-up data lives in, marked, numbered and
    # sized from the samples before any value exists, finest first where a depth keeps what its
    # next depth needs: the sample windows, then the flag bound. ``cells``' header also holds each
    # depth's first entry, which the kernels read.
    cell_axis = [
        (2**d + 2 + 2**kernel_octree.BRICK_SHIFT - 1) >> kernel_octree.BRICK_SHIFT
        for d in range(depth + 1)
    ]
    cell_brick_offsets = np.cumsum(
        [int(kernel_octree.BRICK_HEAD)] + [count**3 for count in cell_axis]
    ).tolist()
    cell_bits = _brick_bitset(cell_brick_offsets, device)
    _launch.launch(
        kernel_octree.octree_sample_cells,
        dim=n_samples,
        inputs=[sample_keys, depth, cell_bits],
        device=device,
    )
    for d in reversed(range(depth)):
        _launch.launch(
            kernel_octree.octree_flag_cells,
            dim=cell_axis[d] ** 3,
            inputs=[d, depth, full_depth, cell_bits],
            device=device,
        )
    cell_firsts = _launch.view(cell_bits, depth + 2, 2 * (depth + 2))
    cells = _number_bricks(cell_bits, cell_brick_offsets, depth, cell_firsts)
    cell_tables = [cells.bricks, cells.slots]
    n_coarse_cells = cells.firsts[depth]
    # The cells holding a sample (a sample's cell and its ancestors), one bit a stored cell: their
    # ranks index the point counts, the position sums and the screening records.
    n_occupied_words = (cells.firsts[depth + 1] + 31) // 32
    occupied, occupied_ranks = _launch.carve_typed(
        ((wp.uint32, n_occupied_words), (wp.int32, n_occupied_words)), device, zeroed=True
    )
    _launch.launch(
        kernel_octree.octree_occupied_cells,
        dim=n_samples,
        inputs=[sample_keys, depth, cells.bricks],
        outputs=[occupied, occupied_ranks],
        device=device,
    )
    # The marked bits' word counts, scanned in place into the ranks.
    _launch.array_scan(occupied_ranks, occupied_ranks, inclusive=True)
    # One read sizes the occupied cells' tables.
    n_occupied = int(read_scalar(occupied_ranks))
    # Each word of the bits beside the rank before it: a rank is one read (``occupied_rank``).
    occupancy = _launch.empty(occupied.size, dtype=wp.uint64, device=device)
    _launch.launch(
        kernel_octree.octree_pack_occupancy,
        dim=occupied.size,
        inputs=[occupied, occupied_ranks],
        outputs=[occupancy],
        device=device,
    )
    del occupied, occupied_ranks

    # Every occupied cell's point count and position sum: the samples', then finest first.
    counts = _launch.empty(n_occupied, dtype=wp.float32, device=device)
    position_sums = _launch.empty(n_occupied, dtype=wp.vec3, device=device)
    _launch.launch(
        kernel_octree.octree_sample_aggregates,
        dim=n_samples,
        inputs=[sample_keys, sample_counts, sample_positions, depth, cells.bricks, occupancy],
        outputs=[counts, position_sums],
        device=device,
    )
    for d in reversed(range(depth)):
        _launch.launch(
            kernel_octree.octree_child_aggregates,
            dim=cells.firsts[d + 1] - cells.firsts[d],
            inputs=[depth, cells.firsts[d], *cell_tables, occupancy, counts, position_sums],
            device=device,
        )

    # The density, at depths 0 ..= kernel_depth and the aliased kernel_depth + 1 (every term is one
    # child's: at most 6**3 of a depth and as many aliased from the one below).
    density_sums = _launch.group_sums(n_coarse_cells, wp.float32, 2 * 6**3, device)
    _launch.launch_group_sums(
        kernel_octree.octree_density_splat,
        dim=cells.firsts[kernel_depth + 2] - cells.firsts[1],
        inputs=[depth, counts, position_sums, *cell_tables, occupancy],
        sums=density_sums,
        device=device,
    )
    density = _launch.finish_group_sums(density_sums)

    # The depth estimates and both weight terms in one allocation.
    sample_depths, area_terms, count_terms = _launch.carve(wp.float32, [n_samples] * 3, device)
    _launch.launch(
        kernel_octree.octree_sample_weights,
        dim=n_samples,
        inputs=[
            sample_counts,
            sample_positions,
            sample_normals,
            density,
            cells.bricks,
            kernel_depth,
        ],
        outputs=[sample_depths, area_terms, count_terms],
        device=device,
    )
    # The mean area weight scales the screening, so the host needs it: both sums in one read.
    weight_sums = _launch.zeros(2, dtype=wp.float32, device=device)
    for slot, terms in enumerate((area_terms, count_terms)):
        od.reduce.sum_of_terms(
            kernel_reduce.ARRAY_SUM,
            [terms],
            n_samples,
            out=_launch.view(weight_sums, slot, slot + 1),
            device=device,
        )
    area_sum, count_sum = read_values(weight_sums, 0, 2)
    alpha = point_weight * area_sum / count_sum
    # The density is read only by the weights: released before the normal splat allocates.
    del density_sums, density

    own_normals = _octree_normal_splat(
        sample_keys, sample_counts, sample_positions, sample_normals, sample_depths, cells, depth
    )
    del sample_normals

    # One bit a cell, laid out as the coarser depths' brick tables (``flag_bit``).
    n_flag_bits = kernel_octree.BRICK_CELLS * (cells.offsets[depth] - cells.offsets[0])
    flags = _launch.zeros((n_flag_bits + 31) // 32, dtype=wp.uint32, device=device)
    for d in reversed(range(depth)):
        _launch.launch(
            kernel_octree.octree_clip_flags,
            dim=cells.firsts[d + 1] - cells.firsts[d],
            inputs=[d, depth, full_depth, *own_normals, *cell_tables, flags],
            device=device,
        )
    for d in range(depth - 1, full_depth, -1):
        _launch.launch(
            kernel_octree.octree_dilate_flags,
            dim=cells.firsts[d] - cells.firsts[d - 1],
            inputs=[d, depth, *cell_tables, flags],
            device=device,
        )
    # The node bricks the right-hand sides and the fields live in, marked, numbered and sized
    # finest first, from the samples' corners and the flags. ``nodes``' header holds ``depth + 2``
    # offsets, then each depth's first entry and their total.
    node_axis = [(2**d >> kernel_octree.BRICK_SHIFT) + 1 for d in range(depth + 1)]
    node_brick_offsets = np.cumsum(
        [int(kernel_octree.BRICK_HEAD)] + [count**3 for count in node_axis]
    ).tolist()
    node_bits = _brick_bitset(node_brick_offsets, device)
    _launch.launch(
        kernel_octree.octree_sample_node_bricks,
        dim=n_samples,
        inputs=[sample_keys, depth],
        outputs=[node_bits],
        device=device,
    )
    for d in reversed(range(depth + 1)):
        _launch.launch(
            kernel_octree.octree_node_bricks,
            dim=node_axis[d] ** 3,
            inputs=[d, depth, full_depth, cells.bricks, flags, node_bits],
            device=device,
        )
    node_firsts = _launch.view(node_bits, depth + 2, 2 * (depth + 2))
    nodes = _number_bricks(node_bits, node_brick_offsets, depth, node_firsts)

    system = [depth, full_depth, wp.float32(alpha)]
    screen_args = [flags, cells.bricks, counts, position_sums, occupancy]
    constraints, base = _octree_constraints(own_normals, cells, nodes, system, screen_args)
    # Every stored node's field. Its finest depth's slots are written only by the finest depth's
    # prolongation, after every coarser sweep: until then they hold the coarser right-hand sides
    # (when they fit), whose own buffer is released before the solve allocates.
    coarse_b, finest_b = constraints
    del constraints
    split = nodes.firsts[depth]
    fields = _launch.empty(nodes.firsts[-1], dtype=wp.float32, device=device)
    if 2 * split <= fields.size:
        _launch.copy(fields, coarse_b, dest_offset=split, count=split)
        coarse_b = _launch.view(fields, split, 2 * split)
    # Every occupied cell's screening weight and corner hat values, at its rank, formed once for
    # every sweep that reads them.
    screen = _launch.empty(
        n_occupied * kernel_octree.SCREEN_RECORD, dtype=wp.float32, device=device
    )
    _launch.launch(
        kernel_octree.octree_screen_records,
        dim=cells.firsts[depth + 1],
        inputs=[*system, cells.slots, *screen_args],
        outputs=[screen],
        device=device,
    )
    # The point counts and position sums are read by the records alone: released before the
    # cascade.
    del screen_args, counts, position_sums
    _octree_cascade(
        fields,
        [coarse_b, finest_b],
        base,
        nodes,
        cells,
        depth,
        full_depth,
        iterations,
        alpha,
        [flags, occupancy, screen],
    )
    # The solve's inputs are dead: released before the extraction allocates, which is where the
    # call's memory would otherwise peak.
    del coarse_b, finest_b, screen

    # The samples' iso terms summed as they are formed, in ``float64``.
    iso_terms = kernel_octree.IsoSampleTerms()
    iso_terms.n = n_samples
    iso_terms.sample_counts = sample_counts
    iso_terms.sample_positions = sample_positions
    iso_terms.fields = fields
    iso_terms.node_bricks = nodes.bricks
    iso_terms.depth = depth
    iso_total = od.reduce.sum_of_terms(
        kernel_octree.ISO_SAMPLE_SUM, [iso_terms], n_samples, device=device
    )
    # The extraction takes the iso-value as a host scalar.
    iso = float(read_scalar(iso_total, 0)) / n_merged
    segments = _octree_segments(fields, nodes, iso, depth, full_depth, flags, cells, cell_offsets)
    # The solve's tables are dead once the segments are: released before the loops and faces.
    del fields, nodes, flags, cells, cell_tables, occupancy
    unit_vertices, faces = _octree_triangulate(segments)
    del segments
    # The unit cube back to the cloud's frame, as the upstream's inverse transform.
    scale = 1.0 / float(unit_scale)
    shift = [-float(c) * scale for c in odt.vec3_floats(unit_shift)]
    to_world = wp.mat44(
        scale,
        0.0,
        0.0,
        shift[0],
        0.0,
        scale,
        0.0,
        shift[1],
        0.0,
        0.0,
        scale,
        shift[2],
        0.0,
        0.0,
        0.0,
        1.0,
    )
    return od.transform.transform_points(unit_vertices, to_world, out=unit_vertices), faces


def _octree_normal_splat(
    sample_keys: wp.array[wp.int32],
    sample_counts: wp.array[wp.int32],
    sample_positions: wp.array[wp.vec3],
    sample_normals: wp.array[wp.vec3],
    sample_depths: wp.array[wp.float32],
    cells: _OctreeBricks,
    depth: int,
) -> list[wp.array[Any]]:
    """
    Splat the samples' normals at their depth estimates, packed by the cells they reach.

    The splat sums into the cells it reaches only, ranked from a bit a stored cell
    (``octree_splat_targets``): with the deterministic setting on, the exact group sum's words (a
    field and a word a component) are held for those alone. Returns the sums, the target bits and
    their ranks (``own_normal``): the clip flags and the own divergence read them so, and the
    carry-up forms its field from them once the nodes are known.
    """
    device = sample_keys.device
    # One depth estimate a sample (the merged groups may end in the dropped points' sentinel).
    n_samples = sample_depths.size
    n_cells = cells.firsts[depth + 1]
    n_words = (n_cells + 31) // 32
    targets, ranks = _launch.carve_typed(
        ((wp.uint32, n_words), (wp.int32, n_words)), device, zeroed=True
    )
    _launch.launch(
        kernel_octree.octree_splat_targets,
        dim=n_samples,
        inputs=[sample_keys, sample_normals, sample_depths, cells.bricks, depth],
        outputs=[targets, ranks],
        device=device,
    )
    # The marked bits' word counts, scanned in place into the ranks.
    _launch.array_scan(ranks, ranks, inclusive=True)
    # One read sizes the sums.
    n_targets = int(read_scalar(ranks))
    sums = _launch.group_sums(max(n_targets, 1), wp.vec3, 2 * n_samples, device)
    _launch.launch_group_sums(
        kernel_octree.octree_normal_splat,
        dim=n_samples,
        inputs=[
            sample_keys,
            sample_counts,
            sample_positions,
            sample_normals,
            sample_depths,
            cells.bricks,
            targets,
            ranks,
            depth,
        ],
        sums=sums,
        device=device,
    )
    return [_launch.finish_group_sums(sums), targets, ranks]


def _octree_group_sums(
    values: wp.array[wp.vec3], groups: wp.array[wp.int32], n_groups: int
) -> wp.array[wp.vec3]:
    """
    [`scatter_sum`][ordito.reduce.scatter_sum] of per-point vectors into their merged samples.

    Without its validation: the groups are ``unique_1d``'s inverse, so the index range needs no
    read.
    """
    device = values.device
    sums = _launch.group_sums(n_groups, wp.vec3, values.size, device)
    _launch.launch_group_sums(
        kernel_scatter.SCATTER_SUM_VECTORS[wp.vec3],
        values.size,
        [values, groups, kernel_scatter.scatter_sum_pooling(values.size, n_groups)],
        sums,
        device=device,
    )
    return _launch.finish_group_sums(sums)


class _OctreeBricks(NamedTuple):
    """Stored bricks of one kind (``kernels/algorithms/poisson_octree``'s storage note)."""

    bricks: wp.array[wp.int32]
    """The header, then every depth's brick table as one rank-packed bitset."""
    slots: wp.array[wp.int32]
    """``(n_bricks,)`` each stored brick's table position."""
    firsts: list[int]
    """Each depth's first entry in the brick-packed values, then their count."""
    offsets: list[int]
    """Each depth's first table position, then their end."""


def _brick_bitset(offsets: list[int], device: wp.DeviceLike) -> wp.array[wp.int32]:
    """
    Allocate a brick kind's zeroed bitset over the table positions ``offsets`` lays out.

    ``offsets`` is each depth's first table position, then their end, and the header holds them;
    the first is ``kernels/algorithms/poisson_octree.BRICK_HEAD``, the header's length. The bits
    come in pairs of words (``kernels/algorithms/poisson_octree``'s storage note), one more pair
    past the end so the last depth's end has a rank to read.
    """
    head = offsets[0]
    n_pairs = ((offsets[-1] - head) >> 5) + 1
    bricks = _launch.zeros(head + 2 * n_pairs, dtype=wp.int32, device=device)
    header = _launch.array(np.asarray(offsets, np.int32), wp.int32, device=device)
    _launch.copy(bricks, header, count=len(offsets))
    return bricks


def _octree_constraints(
    own_normals: list[wp.array[Any]],
    cells: _OctreeBricks,
    nodes: _OctreeBricks,
    system: Sequence[object],
    screen_args: Sequence[object],
) -> tuple[list[wp.array[wp.float32]], list[float]]:
    """
    Every depth's right-hand side: the divergence of the multi-depth normal field, then screening.

    Own and finer data first (``own_normals``, the splat packed by target rank, emptied once
    read), restricted down
    depth by depth; coarser data enters only through the parent depth's coefficients carried up
    (``octree_upsample_coarse_data``, over the cells ``_octree_data_cells`` marks from the
    nodes), after the restriction so it is not restricted twice. Returns the right-hand sides at
    the stored nodes, the coarser depths' and the finest depth's apart (the finest's entry ``e``
    at ``e - nodes.firsts[depth]``: the solve moves the coarser ones into the finest depth's
    slots of its field), and depth 0's eight entries followed by its one cell's point count and
    position sum.
    """
    device = cells.bricks.device
    depth = len(nodes.firsts) - 2
    split = nodes.firsts[depth]
    node_tables = [nodes.bricks, nodes.slots]
    coarse = _launch.empty(split, dtype=wp.float32, device=device)
    finest = _launch.empty(nodes.firsts[-1] - split, dtype=wp.float32, device=device)
    # Each kernel writing them runs once a part: ``(first entry, entries, shift, part)``.
    parts = [(0, split, 0, coarse), (split, finest.size, -split, finest)]
    # Every depth's 1-D hat-against-B-spline integrals, which both divergences read.
    n_integrals = 8 * (2 ** (depth + 1) - 1 + depth + 1)
    integrals = _launch.empty(n_integrals, dtype=wp.vec2d, device=device)
    _launch.launch(
        kernel_octree.octree_axis_integrals,
        dim=n_integrals,
        inputs=[depth],
        outputs=[integrals],
        device=device,
    )
    for first, count, shift, part in parts:
        _launch.launch(
            kernel_octree.octree_own_constraints,
            dim=count,
            inputs=[depth, first, shift, *own_normals, cells.bricks, *node_tables, integrals],
            outputs=[part],
            device=device,
        )
    for d in reversed(range(depth)):
        first = nodes.firsts[d]
        fine = [finest, -split] if d + 1 == depth else [coarse, 0]
        _launch.launch(
            kernel_octree.octree_restrict_add,
            dim=nodes.firsts[d + 1] - first,
            inputs=[depth, first, *node_tables, *fine, coarse],
            device=device,
        )
    data = _octree_data_cells(cells, nodes, depth)
    accumulated = _launch.zeros(data.firsts[depth], dtype=wp.vec3, device=device)
    for d in range(depth):
        _launch.launch(
            kernel_octree.octree_upsample_coarse_data,
            dim=data.firsts[d + 1] - data.firsts[d],
            inputs=[d, depth, *own_normals, cells.bricks, data.bricks, data.slots],
            outputs=[accumulated],
            device=device,
        )
    # The carry-up is the splat's last read: released (the caller's list emptied) before the last
    # pass, where the phase peaks.
    own_normals.clear()
    base = _launch.empty(12, dtype=wp.float32, device=device)
    for first, count, shift, part in parts:
        _launch.launch(
            kernel_octree.octree_coarse_screening_constraints,
            dim=count,
            inputs=[
                *system,
                first,
                shift,
                accumulated,
                data.bricks,
                *screen_args,
                *node_tables,
                integrals,
            ],
            outputs=[part, base],
            device=device,
        )
    # The host solves depth 0.
    return [coarse, finest], read_values(base, 0, 12)


def _octree_data_cells(cells: _OctreeBricks, nodes: _OctreeBricks, depth: int) -> _OctreeBricks:
    """
    Mark, number and size the cell bricks the carried-up normal data lives in.

    From the stored nodes, finest first: the cells the coarser data's divergence at a stored node
    reads, with every parent their carried-up values read (``octree_carried_cells``). The cells'
    layout with an empty finest table, whose data is never carried up.
    """
    device = cells.bricks.device
    shift = kernel_octree.BRICK_SHIFT
    cell_axis = [(2**d + 2 + 2**shift - 1) >> shift for d in range(depth)]
    offsets = [*cells.offsets[: depth + 1], cells.offsets[depth]]
    data = _brick_bitset(offsets, device)
    for d in reversed(range(depth)):
        _launch.launch(
            kernel_octree.octree_carried_cells,
            dim=cell_axis[d] ** 3,
            inputs=[d, depth, nodes.bricks, data],
            device=device,
        )
    firsts = _launch.view(data, depth + 2, 2 * (depth + 2))
    return _number_bricks(data, offsets, depth, firsts)


def _number_bricks(
    bricks: wp.array[wp.int32], offsets: list[int], depth: int, firsts: wp.array[wp.int32]
) -> _OctreeBricks:
    """Give the bricks marked in ``bricks``' bitset (laid out by ``offsets``) numbers."""
    device = bricks.device
    n_pairs = (bricks.size - offsets[0]) // 2
    ranks = _launch.empty(n_pairs, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_octree.octree_brick_word_counts,
        dim=n_pairs,
        inputs=[bricks],
        outputs=[ranks],
        device=device,
    )
    _launch.array_scan(ranks, ranks, inclusive=False)
    _launch.launch(
        kernel_octree.octree_brick_word_ranks, dim=n_pairs, inputs=[bricks, ranks], device=device
    )
    del ranks
    _launch.launch(
        kernel_octree.octree_brick_firsts,
        dim=depth + 1,
        inputs=[bricks],
        outputs=[firsts],
        device=device,
    )
    # One read sizes every depth's stored entries.
    starts = [int(n) for n in read_values(firsts, 0, depth + 2)]
    slots = _launch.empty(
        max(starts[-1] // kernel_octree.BRICK_CELLS, 1), dtype=wp.int32, device=device
    )
    _launch.launch(
        kernel_octree.octree_brick_slots,
        dim=n_pairs,
        inputs=[bricks],
        outputs=[slots],
        device=device,
    )
    return _OctreeBricks(bricks, slots, starts, offsets)


def _octree_cascade(
    fields: wp.array[wp.float32],
    constraints: Sequence[wp.array[wp.float32]],
    base: list[float],
    nodes: _OctreeBricks,
    cells: _OctreeBricks,
    depth: int,
    full_depth: int,
    iterations: int,
    alpha: float,
    screening: Sequence[wp.array[Any]],
) -> None:
    """
    Run the cascade into ``fields``: depth 0 on the host, then ``iterations`` sweeps a depth.

    ``constraints`` holds the stored nodes' right-hand sides, the coarser depths' and the finest
    depth's apart (``_octree_constraints``), and ``base`` depth 0's eight entries, its cell's
    point count and position sum. ``screening`` is the activity flags, the
    packed occupancy and the screening records; each depth's sweeps look a cell's record up in a
    table of that depth's stored cells (``octree_prolong``), one buffer every depth reuses.
    Every stored node's field is written (the extraction's slopes form each depth's prolonged
    coarser field again from it).
    """
    device = fields.device
    flags, occupancy, screen = screening
    coarse_b, finest_b = constraints
    record_index = _launch.empty(
        max(cells.firsts[d + 1] - cells.firsts[d] for d in range(1, depth + 1)),
        dtype=wp.int32,
        device=device,
    )
    sweep_args = [flags, cells.bricks, record_index, screen, nodes.bricks]

    # Depth 0's eight unknowns: its right-hand side and its one cell's screening sample. They fill
    # depth 0's one brick, the first stored, at their in-brick slots.
    b0 = np.asarray(base[:8], dtype=np.float64)
    count0 = base[8]
    centroid0 = np.asarray(base[9:12], dtype=np.float64) / max(count0, 1.0)
    x0 = _octree_base_solve(b0, alpha * count0, centroid0)
    side = 2**kernel_octree.BRICK_SHIFT
    brick0 = np.zeros(kernel_octree.BRICK_CELLS, dtype=np.float32)
    for i, j, k in itertools.product(range(2), repeat=3):
        brick0[(i * side + j) * side + k] = x0[4 * i + 2 * j + k]
    _launch.copy(fields, _launch.array(brick0, wp.float32, device=device), count=brick0.size)
    serial = not wp.get_device(device).is_cuda
    sweep_lists, sweep_keys, widest, listed = _octree_sweep_bricks(
        nodes, cells, flags, depth, full_depth, serial
    )
    # The CUDA depths' brick rows (``octree_sweep_brick_rows``), one buffer every depth reuses, and
    # each depth's wave counter (``octree_gauss_seidel_wave``).
    rows = wave_base = None
    if not serial and max(listed) > 0:
        rows = _launch.empty(max(listed) * kernel_octree.SWEEP_ROW, dtype=wp.int32, device=device)
        wave_base = _launch.zeros(depth + 1, dtype=wp.int32, device=device)
    for d in range(1, depth + 1):
        # The depth's right-hand sides: entry ``e`` at ``e + shift`` of ``b``.
        b = [finest_b, -nodes.firsts[depth]] if d == depth else [coarse_b, 0]
        res = 2**d + 1
        start = nodes.firsts[d]
        n_nodes = nodes.firsts[d + 1] - start
        n_cells = cells.firsts[d + 1] - cells.firsts[d]
        if serial:
            # The CPU runs a launch's threads in order anyway: the prolongation and every wave in
            # one launch.
            _launch.launch(
                kernel_octree.octree_gauss_seidel_depth,
                dim=1,
                inputs=[
                    d,
                    depth,
                    full_depth,
                    iterations,
                    *sweep_lists[d],
                    *b,
                    *sweep_args,
                    start,
                    n_nodes,
                    nodes.slots,
                    cells.firsts[d],
                    n_cells,
                    occupancy,
                ],
                outputs=[fields],
                device=device,
            )
            continue
        _launch.launch(
            kernel_octree.octree_prolong,
            dim=max(n_nodes, n_cells),
            inputs=[
                depth,
                start,
                n_nodes,
                nodes.bricks,
                nodes.slots,
                cells.firsts[d],
                n_cells,
                occupancy,
                fields,
            ],
            outputs=[record_index],
            device=device,
        )
        if widest[d] == 0:
            # No active node: the depth's field is the coarser one prolonged.
            continue
        assert rows is not None
        assert wave_base is not None
        _launch.launch(
            kernel_octree.octree_sweep_brick_rows,
            dim=listed[d],
            inputs=[
                d,
                full_depth,
                sweep_keys[d],
                sweep_lists[d][1],
                flags,
                cells.bricks,
                nodes.bricks,
            ],
            outputs=[rows],
            device=device,
        )
        wave_args = [wave_base, *sweep_lists[d], rows, *b, cells.bricks, record_index, screen]
        n_waves = res + 2 * (iterations - 1)
        # One group of waves recorded and replayed until every wave has run, each wave read off
        # ``wave_base`` and every sweep launched (those with no slice on a wave return). The waves'
        # module is loaded (``octree_sweep_brick_rows`` just ran), so no other is.
        group = _OCTREE_WAVE_GROUP
        with scoped_capture(device, force_module_load=False) as capture:
            for offset in range(group):
                for colour in range(4):
                    _launch.launch(
                        kernel_octree.octree_gauss_seidel_wave,
                        dim=(iterations, 4 * widest[d]),
                        inputs=[d, depth, offset, colour, *wave_args],
                        outputs=[fields],
                        device=device,
                    )
            _launch.launch(
                kernel_octree.octree_advance_waves,
                dim=1,
                inputs=[d, group],
                outputs=[wave_base],
                device=device,
            )
        graph = capture.graph
        assert graph is not None
        for _ in range(-(-n_waves // group)):
            wp.capture_launch(graph)


# The waves a CUDA depth's recorded group holds. A wave's device time is a few microseconds, below
# a launch's host time, so the sweeps were launch-bound and replaying their waves wins at every
# depth, from depth 1's 17 waves up (2026-11-02, the call new/old with the brick rows: ``bunny``
# depths 7-10 0.63-0.80x, ``dragon`` 0.73-0.82x; issuing the waves of the depths with fewer than 32
# instead lost 1.02-1.03x). Groups of 4 to 16 measured alike; 32 lost 1.03-1.07x (more no-op waves
# past a depth's last).
_OCTREE_WAVE_GROUP = 8


def _octree_sweep_bricks(
    nodes: _OctreeBricks,
    cells: _OctreeBricks,
    flags: wp.array[wp.uint32],
    depth: int,
    full_depth: int,
    serial: bool,
) -> tuple[list[list[wp.array[wp.int32]]], list[wp.array[wp.int32] | None], list[int], list[int]]:
    """
    List the stored node bricks holding an active node by ``z`` layer, for the listed sweeps.

    Returns, per depth (index 0 unused), its layer offsets and its bricks sorted by layer
    (``kernels/algorithms/poisson_octree``'s sweeps' bricks section), their sorted layers (the
    brick rows' ``z``), its largest layer's brick count (the waves' launch width, 0 for a depth
    with no active node) and its listed brick count. The activity is known before any value, so
    the lists are formed up front and read once; the CPU's one-launch sweeps read the offsets
    themselves, with no read (widths -1, counts 0).
    """
    device = flags.device
    shift = kernel_octree.BRICK_SHIFT
    n_bricks = [
        (nodes.firsts[d + 1] - nodes.firsts[d]) // kernel_octree.BRICK_CELLS
        for d in range(depth + 1)
    ]
    n_layers = [(2**d >> shift) + 1 for d in range(depth + 1)]
    starts = np.cumsum([0] + [n + 2 for n in n_layers]).tolist()
    offsets = _launch.zeros(starts[-1], dtype=wp.int32, device=device)
    tables = _launch.carve(wp.int32, [4 * n for n in n_bricks], device)
    lists: list[list[wp.array[wp.int32]]] = [[]]
    sorted_keys: list[wp.array[wp.int32] | None] = [None]
    for d in range(1, depth + 1):
        count = n_bricks[d]
        layer_offsets = _launch.view(offsets, starts[d], starts[d + 1])
        if count == 0:
            lists.append([layer_offsets, tables[d]])
            sorted_keys.append(None)
            continue
        keys = _launch.view(tables[d], 0, 2 * count)
        bricks = _launch.view(tables[d], 2 * count, 4 * count)
        lists.append([layer_offsets, bricks])
        sorted_keys.append(keys)
        _launch.launch(
            kernel_octree.octree_sweep_brick_keys,
            dim=count,
            inputs=[
                d,
                depth,
                full_depth,
                nodes.firsts[d] // kernel_octree.BRICK_CELLS,
                n_layers[d],
                flags,
                cells.bricks,
                nodes.bricks,
                nodes.slots,
            ],
            outputs=[keys, bricks],
            device=device,
        )
        _launch.radix_sort_pairs(keys, bricks, count, end_bit=n_layers[d].bit_length())
        _launch.launch(
            kernel_octree.octree_sweep_layer_offsets,
            dim=n_layers[d] + 1,
            inputs=[_launch.view(keys, 0, count), n_layers[d]],
            outputs=[layer_offsets],
            device=device,
        )
    if serial:
        return lists, sorted_keys, [-1] * (depth + 1), [0] * (depth + 1)
    # One read sizes every listed depth's waves and brick rows.
    read = read_values(offsets, 0, starts[-1])
    return (
        lists,
        sorted_keys,
        [int(read[starts[d] + n_layers[d] + 1]) for d in range(depth + 1)],
        [int(read[starts[d] + n_layers[d]]) for d in range(depth + 1)],
    )


def _octree_base_solve(b: np.ndarray, screen: float, centroid: np.ndarray) -> np.ndarray:
    """
    Depth 0's correction: the upstream conjugate gradient on its eight unknowns.

    The hat stiffness of the unit cube's eight corners plus ``screen`` times the outer product of
    their values at ``centroid``; at most eight rounds to a relative residual of ``1e-3``, and no
    round when ``|b|**2`` is already under ``1e-6`` (the upstream absolute exit).
    """
    mass = np.array([[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]])
    stiffness = np.array([[1.0, -1.0], [-1.0, 1.0]])
    operator = (
        np.kron(np.kron(stiffness, mass), mass)
        + np.kron(np.kron(mass, stiffness), mass)
        + np.kron(np.kron(mass, mass), stiffness)
    )
    hats = [np.array([1.0 - c, c]) for c in centroid]
    phi = np.kron(np.kron(hats[0], hats[1]), hats[2])
    operator = operator + screen * np.outer(phi, phi)
    eps = 1e-6
    x = np.zeros(8)
    r = b.copy()
    d = r.copy()
    delta = float(r @ r)
    if delta <= eps:
        return x
    delta0 = delta
    for _ in range(8):
        if delta <= eps * delta0:
            break
        q = operator @ d
        dq = float(d @ q)
        if dq == 0.0:
            break
        step = delta / dq
        x += step * d
        r -= step * q
        old, delta = delta, float(r @ r)
        d = r + (delta / old) * d
    return x


class _OctreeSegments(NamedTuple):
    """The extraction's state between the segments and the loops (``_octree_segments``)."""

    positions: wp.array[wp.vec3]
    """``(n_vertices,)`` the unit-cube vertices."""
    created: wp.array[wp.uint32]
    """One bit an edge of the stored nodes: whether it creates a vertex."""
    created_ranks: wp.array[wp.int32]
    """The inclusive scan of ``created``'s word bit counts."""
    partners: wp.array[wp.int32]
    """``(n_vertices,)`` each vertex's pair across a refined edge (-1 for none)."""
    segments: wp.array[wp.vec2i]
    """Every band leaf's directed segments, packed by leaf."""
    segment_offsets: wp.array[wp.int32]
    """``(n_band,)`` the inclusive scan of the band leaves' segment counts."""


def _octree_segments(
    fields: wp.array[wp.float32],
    nodes: _OctreeBricks,
    iso: float,
    depth: int,
    full_depth: int,
    flags: wp.array[wp.uint32],
    cells: _OctreeBricks,
    cell_offsets: wp.array[wp.int32],
) -> _OctreeSegments:
    """
    PoissonRecon's extraction up to every leaf's segments: the vertices and the band's segments.

    ``kernels/algorithms/poisson_octree``'s extraction note has the rules. Per depth, finest
    first, the corner sources and the edges' vertices over the stored nodes; then the borrowed
    faces sorted into their coarse faces' order and every band leaf's segments, the last pass
    that reads the solve's tables. A vertex's number is its creating edge's bit's rank among the
    created bits (``vertex_of``). ``_octree_triangulate`` walks the loops and emits the faces.
    """
    device = fields.device
    first = max(full_depth, 1)
    table = _octree_extraction_table(wp.get_device(device).alias)
    iso32 = wp.float32(iso)
    node_bricks = nodes.bricks
    cell_tables = [cells.bricks, cells.slots]
    firsts = nodes.firsts

    # A depth or -1 a stored node: ``int8`` holds it.
    sources = _launch.empty(firsts[-1], dtype=wp.int8, device=device)
    # One bit an edge each, three edges a stored node: whether it holds a vertex (``edge_owner``
    # names it), and whether it creates one.
    n_words = (3 * firsts[-1] + 31) // 32
    # The created bits' word counts beside them, scanned in place into their ranks below.
    holds, created, ranks = _launch.carve_typed(
        ((wp.uint32, n_words), (wp.uint32, n_words), (wp.int32, n_words)), device, zeroed=True
    )
    activity = [flags, cells.bricks]
    for d in range(depth, first - 1, -1):
        n_stored = firsts[d + 1] - firsts[d]
        _launch.launch(
            kernel_octree.corner_sources,
            dim=n_stored,
            inputs=[d, depth, full_depth, *activity, node_bricks, nodes.slots],
            outputs=[sources],
            device=device,
        )
        _launch.launch(
            kernel_octree.classify_edges,
            dim=3 * n_stored,
            inputs=[
                d,
                depth,
                full_depth,
                iso32,
                fields,
                node_bricks,
                sources,
                *activity,
                nodes.slots,
            ],
            outputs=[holds, created, ranks],
            device=device,
        )
    _launch.array_scan(ranks, ranks, inclusive=True)
    # One read sizes the vertices.
    n_vertices = int(read_scalar(ranks))
    vertex_tables = [created, ranks]
    positions = _launch.empty(n_vertices, dtype=wp.vec3, device=device)
    # Each vertex's pair across a refined edge, by vertex number (-1 for none).
    partners = _launch.full(max(n_vertices, 1), -1, dtype=wp.int32, device=device)
    if depth > first:
        _launch.launch(
            kernel_octree.pair_edge_vertices,
            dim=3 * (firsts[depth] - firsts[first]),
            inputs=[
                first,
                depth,
                full_depth,
                *activity,
                node_bricks,
                nodes.slots,
                holds,
                *vertex_tables,
            ],
            outputs=[partners],
            device=device,
        )
    for d in range(first, depth + 1):
        margin = kernel_levelset.lattice_edge_margin(1.0 / 2**d)
        _launch.launch(
            kernel_octree.place_edge_vertices,
            dim=3 * (firsts[d + 1] - firsts[d]),
            inputs=[
                d,
                depth,
                full_depth,
                iso32,
                wp.float32(margin),
                fields,
                node_bricks,
                sources,
                *activity,
                nodes.slots,
                *vertex_tables,
            ],
            outputs=[positions],
            device=device,
        )

    # The leaves that can have segments, in cell order: the per-cell passes below run over these
    # alone, and every count and slot they scan follows the same order. Every leaf is a child of
    # a stored coarser cell (``band_child``): found from those, then sorted.
    n_candidates = 8 * (cells.firsts[depth] - cells.firsts[first - 1])
    common = [first, depth, full_depth, iso32, fields, node_bricks, sources, *activity]
    n_band_words = (n_candidates + 31) // 32
    band_bits, band_ranks = _launch.carve_typed(
        ((wp.uint32, n_band_words), (wp.int32, n_band_words)), device, zeroed=True
    )
    _launch.launch(
        kernel_octree.extraction_band,
        dim=n_candidates,
        inputs=[*common, cells.slots],
        outputs=[band_bits, band_ranks],
        device=device,
    )
    # The band bits' word counts, scanned in place into the ranks.
    _launch.array_scan(band_ranks, band_ranks, inclusive=True)
    # One read sizes the band.
    n_band = int(read_scalar(band_ranks))
    # Twice the band: the sort's room.
    band = _launch.empty(2 * max(n_band, 1), dtype=wp.int32, device=device)
    order = _launch.empty(2 * max(n_band, 1), dtype=wp.int32, device=device)
    if n_band > 0:
        _launch.launch(
            kernel_octree.band_cells,
            dim=band_bits.size,
            inputs=[first, depth, *cell_tables, cell_offsets, band_bits, band_ranks],
            outputs=[band],
            device=device,
        )
        _launch.radix_sort_pairs(band, order, n_band)
    del band_bits, band_ranks, order
    band = _launch.view(band, 0, max(n_band, 1))

    n_faces = 6 * n_band
    face_args = [*common, cell_offsets, table, holds, created]
    face_offsets = _launch.empty(n_faces, dtype=wp.int32, device=device)
    # The counting pass: no key buffer (a null array reads as empty in the kernel).
    _launch.launch(
        kernel_octree.borrowed_faces,
        dim=n_faces,
        inputs=[*face_args, band, face_offsets],
        outputs=[None, None],
        device=device,
    )
    _launch.array_scan(face_offsets, face_offsets, inclusive=True)
    # One read sizes the borrowed faces' sort.
    n_borrowed = int(read_scalar(face_offsets))
    keys = _launch.empty(max(2 * n_borrowed, 2), dtype=wp.uint64, device=device)
    borrowed = _launch.empty(max(2 * n_borrowed, 2), dtype=wp.int32, device=device)
    if n_borrowed > 0:
        _launch.launch(
            kernel_octree.borrowed_faces,
            dim=n_faces,
            inputs=[*face_args, band, face_offsets],
            outputs=[keys, borrowed],
            device=device,
        )
        _launch.radix_sort_pairs(keys, borrowed, n_borrowed)
    del face_offsets
    keys = _launch.view(keys, 0, n_borrowed)

    segment_offsets = _launch.empty(n_band, dtype=wp.int32, device=device)
    segment_args = [*face_args, keys, borrowed, band, segment_offsets]
    _launch.launch(
        kernel_octree.cell_segments, dim=n_band, inputs=segment_args, outputs=[None], device=device
    )
    _launch.array_scan(segment_offsets, segment_offsets, inclusive=True)
    # One read sizes the segments.
    n_segments = int(read_scalar(segment_offsets))
    segments = _launch.empty(max(n_segments, 1), dtype=wp.vec2i, device=device)
    _launch.launch(
        kernel_octree.cell_segments,
        dim=n_band,
        inputs=segment_args,
        outputs=[segments],
        device=device,
    )
    return _OctreeSegments(positions, created, ranks, partners, segments, segment_offsets)


def _octree_triangulate(state: _OctreeSegments) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Every band leaf's segments walked into loops as the upstream walks them, and their triangles.

    Returns the unit-cube vertices and the faces (``kernels/algorithms/poisson_octree``'s
    extraction note).
    """
    positions, created, ranks, partners, segments, segment_offsets = state
    del state
    vertex_tables = [created, ranks]
    device = positions.device
    n_band = segment_offsets.size
    n_segments = segments.size
    if n_band == 0:
        return positions, _launch.empty(0, dtype=wp.int32, device=device)
    loops = _launch.empty(max(2 * n_segments, 1), dtype=wp.int32, device=device)
    sizes = _launch.zeros(max(n_segments, 1), dtype=wp.int32, device=device)
    loop_counts = _launch.empty(n_band, dtype=wp.vec2i, device=device)
    _launch.launch(
        kernel_octree.cell_loops,
        dim=n_band,
        inputs=[segment_offsets, *vertex_tables, partners, segments],
        outputs=[loops, sizes, loop_counts],
        device=device,
    )
    # The segments are consumed by the walk.
    del segments, partners
    _launch.array_scan(loop_counts, loop_counts, inclusive=True)
    # One read sizes the faces and the minimal-area search's scratch.
    totals = read_scalar(loop_counts)
    n_triangles, n_scratch = int(totals[0]), int(totals[1])
    scratch = _launch.empty(max(n_scratch, 1), dtype=wp.float32, device=device)
    choices = _launch.empty(max(n_scratch, 1), dtype=wp.int32, device=device)
    faces = _launch.empty(3 * n_triangles, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_octree.triangulate_loops,
        dim=n_band,
        inputs=[
            segment_offsets,
            loop_counts,
            *vertex_tables,
            positions,
            loops,
            sizes,
            scratch,
            choices,
        ],
        outputs=[faces],
        device=device,
    )
    return positions, faces


@functools.cache
def _octree_extraction_table(device: str) -> wp.array[wp.int32]:
    """``kernels/algorithms/poisson_octree.EXTRACTION_TABLE`` on ``device``, uploaded once."""
    return _launch.array(kernel_octree.EXTRACTION_TABLE, dtype=wp.int32, device=device)


def _poisson_cube(
    points: wp.array[wp.vec3], scale: float, *, bounds: tuple[wp.vec3, wp.vec3] | None = None
) -> tuple[wp.vec3, wp.vec3, float]:
    """
    Return the padded cubic reconstruction domain (lower, upper, side) around the cloud AABB.

    ``bounds`` is the cloud's [`aabb`][ordito.bounds.aabb] when the caller holds it.
    """
    lo, hi = od.bounds.aabb(points) if bounds is None else bounds
    center = 0.5 * (lo + hi)
    max_extent = max(b - a for a, b in zip(odt.vec3_floats(lo), odt.vec3_floats(hi), strict=True))
    if max_extent <= 0.0:
        raise ValueError("screened_poisson requires points with a non-degenerate bounding box.")
    cube_size = scale * max_extent
    half = wp.vec3(0.5 * cube_size, 0.5 * cube_size, 0.5 * cube_size)
    return center - half, center + half, cube_size


def _field_iso_value(
    field: wp.array[wp.float32],
    res: int,
    cube_lower: wp.vec3,
    inv_cell: float,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    confidence: bool,
) -> float:
    """``_poisson_iso_value`` of the ``res**3`` node ``field`` at the samples."""
    device = points.device
    terms = kernel_reconstruction.FieldSampleTerms()
    terms.n = points.size
    terms.field = field
    terms.res = res
    terms.cube_lower = cube_lower
    terms.inv_cell = inv_cell

    def sample() -> wp.array[wp.float32]:
        sampled = _launch.empty(points.size, dtype=wp.float32, device=device)
        _launch.launch(
            kernel_reconstruction.sample_field_trilinear,
            dim=points.size,
            inputs=[field, res, cube_lower, wp.float32(inv_cell), points],
            outputs=[sampled],
            device=device,
        )
        return sampled

    terms.points = points
    return _poisson_iso_value(
        kernel_reconstruction.FIELD_SAMPLE_SUM, terms, sample, normals, confidence
    )


def _poisson_iso_value(
    sum_kernels: kernel_reduce.TermSum,
    terms: object,
    sample: Callable[[], wp.array[wp.float32]],
    normals: wp.array[wp.vec3],
    confidence: bool,
) -> float:
    """
    Iso-value for the extraction: the mean of the solution at the input samples.

    PoissonRecon's ``GetIsoValue``. With ``confidence`` set, the mean is weighted by
    ``|normals[i]|`` (the same per-sample confidence the splat/quadrature weights use) instead of
    uniform; the two weightings are deliberately kept distinct rather than unified. Shared by both
    backends, whose only difference is how the solution is sampled: ``sum_kernels`` sums the
    samples over ``terms`` without storing them -- ``reduce.mean`` of the sampled values, bit for
    bit -- and ``sample`` stores them, for the weighted mean.

    Both branches reduce on the device rather than reading the fields back.
    """
    n = normals.size
    if not confidence:
        total = od.reduce.sum_of_terms(sum_kernels, [terms], n, device=normals.device)
        # The mean's one readback: the extraction takes the iso-value as a host scalar.
        return float(read_scalar(total, 0)) / n
    sampled = sample()
    lengths = odt.empty_1d(normals.size, wp.float32, device=normals.device)
    _launch.map(wp.length, normals, out=lengths)
    total_weight = od.reduce.sum(lengths)
    if total_weight <= 0.0:
        return 0.0
    return od.reduce.weighted_sum(sampled, lengths) / total_weight


def _poisson_dense_solve(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    cube_lower: wp.vec3,
    cube_size: float,
    depth: int,
    full_depth: int,
    screen: float,
    confidence: bool,
    solver_iterations: int,
    solver_tolerance: float,
    device: wp.DeviceLike,
) -> tuple[wp.array[wp.float32], int]:
    """Run the cascadic dense solve, returning the finest solution buffer and its resolution."""
    prev_solution: wp.array[wp.float32] | None = None
    prev_res = 0
    # Every level's iteration count, read back once after the whole cascade rather than after each
    # level: a read between levels would stall the host until that level's solve drained, where
    # without it the next level's splat, setup and graph recording are issued while it runs.
    levels = range(full_depth, depth + 1)
    counts = _launch.empty(len(levels), dtype=wp.int32, device=device)
    level_results: list[tuple[int, wp.array[wp.float64]]] = []
    for k, level in enumerate(levels):
        res = (1 << level) + 1
        inv_cell = float(res - 1) / cube_size
        n_nodes = res * res * res
        if prev_solution is None:
            initial = _launch.zeros(n_nodes, dtype=wp.float32, device=device)
        else:
            initial = _launch.empty(n_nodes, dtype=wp.float32, device=device)
            _launch.launch(
                kernel_reconstruction.prolong_grid,
                dim=(res, res, res),
                inputs=[prev_solution, prev_res, res, initial],
                device=device,
            )
        residual_tolerance = _poisson_solve_level(
            points,
            normals,
            cube_lower,
            inv_cell,
            res,
            screen,
            confidence,
            initial,
            solver_iterations,
            solver_tolerance,
            odt.as_dense(counts[k : k + 1]),
            device,
        )
        level_results.append((res, residual_tolerance))
        prev_solution = initial
        prev_res = res

    assert prev_solution is not None
    # One read of the counts, and one more only for a level that used its whole budget: a level
    # that stops at ``solver_iterations`` above its tolerance says so, as ``linalg.solve_spd`` does.
    for iterations, (res, residual_tolerance) in zip(
        read_array(counts), level_results, strict=True
    ):
        _warn_if_unconverged(res, int(iterations), residual_tolerance, solver_iterations)
    return prev_solution, prev_res


def _warn_if_unconverged(
    res: int, iterations: int, residual_tolerance: wp.array[wp.float64], solver_iterations: int
) -> None:
    """
    Warn when a ``res**3`` level's solve used its whole budget and ended above its tolerance.

    ``residual_tolerance`` is ``_solve_screened_poisson``'s device pair (squared threshold, squared
    residual), read only for a level that hit the cap -- as ``linalg.solve_spd`` reports.
    """
    if iterations < solver_iterations:
        return
    tolerance_sq, residual_sq = read_array(residual_tolerance)
    residual, tolerance = math.sqrt(float(residual_sq)), math.sqrt(float(tolerance_sq))
    if residual > tolerance:
        warnings.warn(
            f"screened_poisson: the {res}^3 level's conjugate gradient hit its "
            f"{solver_iterations}-iteration cap with residual norm {residual:.3e} against "
            f"tolerance {tolerance:.3e}; raise solver_iterations or solver_tolerance.",
            stacklevel=4,
        )


def _poisson_solve_level(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    cube_lower: wp.vec3,
    inv_cell: float,
    res: int,
    screen: float,
    confidence: bool,
    initial: wp.array[wp.float32],
    solver_iterations: int,
    solver_tolerance: float,
    iterations: wp.array[wp.int32],
    device: wp.DeviceLike,
) -> wp.array[wp.float64]:
    """
    Solve one cascade level ``(L_N + screen * W) x = -div V`` matrix-free from ``initial``.

    Splats the oriented normals into the vector field ``V`` and density weight ``W`` on a
    ``res**3`` node grid, normalizes ``V``, builds the negative-divergence right-hand side, and runs
    ``_solve_screened_poisson``'s multigrid-preconditioned conjugate gradient with the screened
    Laplacian applied matrix-free. ``initial`` is the warm start and is solved in place;
    ``iterations`` receives the round count, and the returned device pair is the squared threshold
    and squared residual (``_solve_screened_poisson``) -- nothing is read back here.
    """
    n_nodes = res * res * res
    # The splat's four accumulators borrow the solve's allocation: the weights lead it, ahead of
    # the conjugate gradient's vectors, and the vector field ``V`` rides in ``r``, ``u`` and ``p``,
    # which nothing reads before the solve's initial launch writes them; one memset zeroes the
    # four. The right-hand side rides in ``w``, which nothing reads after that launch before the
    # first round's mat-vec writes it, and the smoother lives as long as the solve.
    work = _poisson_workspace(res, [n_nodes], device, leading=1)
    r, u, w, p, _s = work.vectors
    _launch.zero_(_launch.view(work.head, 0, 4 * work.stride))
    weights = _launch.view(work.head, 0, n_nodes)
    vx, vy, vz, rhs = (_launch.view(vector, 0, n_nodes) for vector in (r, u, p, w))
    smoother = work.extra[0]
    if is_deterministic() and wp.get_device(device).is_cuda:
        _splat_ordered(
            kernel_reconstruction.splat_corner_keys,
            [points, cube_lower, wp.float32(inv_cell), res, None, 0, n_nodes],
            points,
            normals,
            cube_lower,
            inv_cell,
            res,
            confidence,
            n_nodes,
            [vx, vy, vz, weights],
        )
    else:
        _launch.launch(
            kernel_reconstruction.splat_normals,
            dim=points.size,
            inputs=[
                points,
                normals,
                cube_lower,
                wp.float32(inv_cell),
                res,
                wp.int32(1 if confidence else 0),
                None,
                0,
                vx,
                vy,
                vz,
                weights,
            ],
            device=device,
        )
    _launch.launch(
        kernel_reconstruction.poisson_level_setup,
        dim=(res, res, res),
        inputs=[vx, vy, vz, weights, wp.float32(screen), res, wp.float32(_MG_OMEGA)],
        outputs=[rhs, smoother],
        device=device,
    )

    return _solve_screened_poisson(
        weights,
        screen,
        res,
        rhs,
        smoother,
        initial,
        solver_iterations,
        solver_tolerance,
        iterations,
        device,
        work,
    )


def _poisson_workspace(
    res: int, tables: list[int], device: wp.DeviceLike, *, leading: int = 0
) -> _CgWorkspace:
    """
    ``_solve_screened_poisson``'s workspace on a ``res**3`` grid, with ``tables`` more views.

    The caller's ``tables`` lead ``extra`` and the V-cycle's storage is ``extra[-1]``; ``leading``
    vectors precede the conjugate gradient's (``_cg_workspace``).
    """
    span, blocks, _fold = kernel_cg.cg_layout(res * res * res, od.linalg.CG_FOLD_MAX_BLOCKS)
    return _cg_workspace(
        blocks * span, blocks, [*tables, _mg_footprint(res)], 0, device, leading=leading
    )


def _solve_screened_poisson(
    weights: wp.array[wp.float32],
    screen: float,
    res: int,
    rhs: wp.array[wp.float32],
    smoother: wp.array[wp.float32],
    solution: wp.array[wp.float32],
    maxiter: int,
    tol: float,
    iterations: wp.array[wp.int32],
    device: wp.DeviceLike,
    work: _CgWorkspace | None = None,
) -> wp.array[wp.float64]:
    """
    Multigrid-preconditioned conjugate gradient on the grid's screened Laplacian, from ``solution``.

    The Chronopoulos-Gear round ``linalg``'s own solver runs -- two launches, the mat-vec with its
    three dots (``poisson_cg_matvec_dots``) and the shared update ``cg_update`` -- with the
    stencil applied matrix-free, since a CSR of it would be seven entries a node. The vectors stay
    ``float32``: at ``2 ** 8 + 1`` nodes a side a round is bound by the bytes it moves, and doubling
    them would double it; the dots' fold across blocks and ``alpha`` and ``beta`` are ``float64``.
    The stopping rule is ``warp.optim.linear.cg``'s with ``atol = 0`` -- the relative residual
    ``tol`` or ``maxiter`` rounds -- tested on device, so the loop is one recorded graph and nothing
    is read back: the round count lands in ``iterations`` and the squared threshold and residual in
    the returned length-2 array, for the caller to test once every level has been issued.
    ``work`` is ``_poisson_workspace(res, ...)``'s, when the caller allocated it.
    """
    n = res * res * res
    tile = int(kernel_cg.CG_TILE)
    span, blocks, fold = kernel_cg.cg_layout(n, od.linalg.CG_FOLD_MAX_BLOCKS)
    stride = blocks * span
    # The V-cycle's vectors and coarse operators ride in the solve's ``float32`` allocation, which
    # ``work`` is when the caller cut its own tables from it too.
    if work is None:
        work = _poisson_workspace(res, [], device)
    r, u, w, p, s = work.vectors
    partials, atol_sq, dots, coefficients = (
        work.partials,
        work.atol_sq,
        work.dots,
        work.coefficients,
    )
    gamma_old, alpha_old, gamma_new, alpha_new = work.recurrence
    state = work.state
    screen_f = wp.float32(screen)
    multigrid = _poisson_multigrid(weights, screen, res, smoother, work.extra[-1], w, device)
    # The V-cycle's first pre-smoothing sweep is pointwise, so the launches that produce the
    # residual write it too -- this one and every round's ``cg_update``, whose Jacobi apply with
    # ``smoother`` as the scaling is that sweep exactly.
    start = multigrid.levels[0].start
    _launch.launch_tiled(
        kernel_reconstruction.poisson_cg_initial,
        dim=(blocks,),
        inputs=[n, span, res, weights, screen_f, rhs, solution, smoother],
        outputs=[r, u, p, s, start, partials],
        block_dim=tile,
        device=device,
    )
    _launch.launch_tiled(
        kernel_cg.cg_seed,
        dim=(1,),
        inputs=[wp.float64(tol * tol), wp.float64(0.0), blocks, partials],
        outputs=[atol_sq, gamma_new, alpha_new, iterations, state],
        block_dim=tile,
        device=device,
    )
    if not (_MG_SWEEPS == 1 and wp.get_device(device).is_cpu):
        _mg_apply(multigrid, r, u)
    else:
        # The CPU device runs a launch's blocks one after another: the first V-cycle and every
        # round, its V-cycle included, in one launch, block by block in the launches' order
        # (``poisson_cg_rounds_serial``).
        _launch.launch_tiled(
            kernel_reconstruction.poisson_cg_rounds_serial,
            dim=[1],
            inputs=[
                n,
                span,
                stride,
                tile,
                maxiter,
                1 if fold else 0,
                blocks,
                res,
                weights,
                screen_f,
                _MG_COARSEST,
                _MG_COARSE_SWEEPS,
                smoother,
                work.extra[-1],
                atol_sq,
                r,
                u,
                p,
                s,
                gamma_old,
                alpha_old,
                gamma_new,
                alpha_new,
                state,
            ],
            outputs=[w, partials, coefficients, solution, dots, iterations],
            block_dim=1,
            device=device,
        )
        return work.residual_pair

    def round_() -> None:
        _launch.launch_tiled(
            kernel_reconstruction.poisson_cg_matvec_dots,
            dim=(blocks,),
            inputs=[n, span, res, weights, screen_f, r, u, gamma_new, alpha_new],
            outputs=[w, partials, gamma_old, alpha_old, state],
            block_dim=tile,
            device=device,
        )
        if not fold:
            _launch.launch_tiled(
                kernel_cg.cg_coefficients,
                dim=(1,),
                inputs=[1, maxiter, blocks, partials, gamma_old, alpha_old, atol_sq, state],
                outputs=[coefficients, gamma_new, alpha_new, dots, iterations],
                block_dim=tile,
                device=device,
            )
        _launch.launch_tiled(
            kernel_cg.CG_UPDATE[wp.float32],
            # One tile a block: a pure stream unless it folds; see ``linalg._BatchedCg``.
            dim=(1, stride // tile),
            inputs=[
                stride,
                tile,
                n,
                1,
                maxiter,
                1 if fold else 0,
                blocks,
                # The "Jacobi apply" at ``smoother`` is the V-cycle's zero-start sweep, into its
                # start vector; the V-cycle writes ``u`` after the update.
                1,
                partials,
                coefficients,
                gamma_old,
                alpha_old,
                atol_sq,
                smoother,
                w,
                p,
                s,
                r,
                u,
                state,
            ],
            outputs=[solution, start, gamma_new, alpha_new, dots, iterations],
            block_dim=tile,
            device=device,
        )
        _mg_apply(multigrid, r, u)

    # Declined (2026-11-10): two or four rounds a replayed body, to pay the conditional-graph test
    # (about 3 us a round) once a pair. A round past convergence takes no step (``cg_step_scalars``)
    # but is not idle: it runs the mat-vec and the V-cycle whole. Same meshes; on ``bunny``, CUDA
    # new/old, 2 rounds 1.11x at depth 6 and 1.02-1.03x at depth 8 (dense), 1.12-1.14x and
    # 1.04-1.06x (adaptive, this loop and ``_solve_band_level``'s), 4 rounds 1.14-1.46x. A level
    # takes 13-16 rounds of ~0.1-0.5 ms, so even rounds past convergence made free (every CG and
    # V-cycle kernel returning on the condition) could save at most half the test, under 1.5 %.
    run_device_loop(device, odt.as_dense(state[kernel_array.LOOP_CONDITION_VIEW]), round_)
    return work.residual_pair


# Damped-Jacobi sweeps before and after each coarse-grid correction, the damping, the sweeps on the
# coarsest level and its size. Swept on ``bunny`` at depth 8 to ``tol = 1e-5``: one sweep a side at
# ``6/7`` (the classical optimum for the 7-point stencil in 3-D) was fastest at every level; two
# sweeps, ``2/3``, or eight coarsest sweeps all cost 5-15 % more for no fewer iterations. Coarsening
# to three nodes a side makes the coarsest level 27 unknowns, which four sweeps all but solve.
_MG_SWEEPS = 1
_MG_OMEGA = 6.0 / 7.0
# At least two: the coarsest level's first sweep is the zero-start one its restriction writes.
_MG_COARSE_SWEEPS = 4
_MG_COARSEST = 3


class _GridLevel(NamedTuple):
    """
    One level of a ``_PoissonMultigrid``: its grid, operator and working vectors.

    ``b`` and ``x`` are ``None`` on the finest level, whose right-hand side and result are the
    caller's vectors, and its ``tmp`` and ``residual`` are one scratch vector of the caller's.
    """

    res: int
    lap: wp.float32
    weights: wp.array[wp.float32]
    smoother: wp.array[wp.float32]
    b: wp.array[wp.float32] | None
    x: wp.array[wp.float32] | None
    start: wp.array[wp.float32]
    tmp: wp.array[wp.float32]
    residual: wp.array[wp.float32]


class _PoissonMultigrid(NamedTuple):
    """
    Geometric V-cycle on the dense grid's nested node grids, as a conjugate-gradient preconditioner.

    Levels ``res, (res - 1) / 2 + 1, ...`` down to ``_MG_COARSEST`` nodes a side, level ``l``'s
    operator ``2 ** l * L_l + screen * W_l`` (see the V-cycle note in ``kernels/reconstruction``),
    ``_MG_SWEEPS`` damped-Jacobi sweeps at ``_MG_OMEGA`` before and after each coarse-grid
    correction and ``_MG_COARSE_SWEEPS`` on the coarsest level. Every level is ``float32`` and
    matrix-free. It keeps the iteration count near a dozen whatever the resolution, where Jacobi's
    grows with it -- to the point that a 100-iteration cap left the finer levels two orders of
    magnitude short of their tolerance.

    Every level's cycle starts from a zero guess, where the first sweep ``omega D^-1 b`` reads no
    neighbour, so it is not a launch of its own: the launch that writes a level's right-hand side
    writes that sweep into the level's ``start`` too (``poisson_mg_restrict`` on the coarse levels;
    on the finest, the caller -- the conjugate gradient's initial-residual and update kernels --
    into ``levels[0].start`` before each ``_mg_apply``). A cycle is then four launches a level,
    which the CPU device runs as one (``kernels/reconstruction.poisson_mg_vcycle_serial``).

    The finest level's residual is read only by the restriction, before the prolongation writes
    the corrected start, so with one sweep a side the two share ``scratch``: a vector of the
    caller's that is free while a cycle runs (the conjugate gradient's ``w``, read by each round's
    update before the cycle and written by the next round's mat-vec after it).
    """

    device: wp.DeviceLike
    screen: wp.float32
    storage: wp.array[wp.float32]
    scratch: wp.array[wp.float32]
    levels: list[_GridLevel]


def _poisson_multigrid(
    weights: wp.array[wp.float32],
    screen: float,
    res: int,
    smoother: wp.array[wp.float32],
    storage: wp.array[wp.float32],
    scratch: wp.array[wp.float32],
    device: wp.DeviceLike,
) -> _PoissonMultigrid:
    """Build the hierarchy below ``res`` in ``storage``, cut into the views ``_mg_widths(res)``."""
    screen_f = wp.float32(screen)
    levels: list[_GridLevel] = []
    widths = _mg_widths(res)
    starts = itertools.accumulate((_mg_stride(width) for width in widths), initial=0)
    views = (
        _launch.view(storage, start, start + width)
        for start, width in zip(starts, widths, strict=False)
    )
    lap = 1.0
    w, smooth = weights, smoother
    finest = True
    # The CPU device runs a launch's threads one after another: every level's coarsening in
    # one launch (``poisson_mg_coarsen_serial``), after the views are cut.
    serial = wp.get_device(device).is_cpu
    while True:
        if finest:
            vectors = [next(views), scratch, scratch]
            b, x = None, None
        else:
            vectors = [next(views) for _ in range(5)]
            b, x = vectors.pop(), vectors.pop()
        levels.append(_GridLevel(res, wp.float32(lap), w, smooth, b, x, *vectors))
        finest = False
        if res <= _MG_COARSEST:
            break
        res_c = (res - 1) // 2 + 1
        lap *= 2.0
        w_c = next(views)
        smooth_c = next(views)
        if not serial:
            _launch.launch(
                kernel_reconstruction.poisson_mg_coarsen,
                dim=(res_c, res_c, res_c),
                inputs=[w, res, res_c, wp.float32(lap), screen_f, wp.float32(_MG_OMEGA)],
                outputs=[w_c, smooth_c],
                device=device,
            )
        res, w, smooth = res_c, w_c, smooth_c
    if serial and len(levels) > 1:
        finest_level = levels[0]
        _launch.launch(
            kernel_reconstruction.poisson_mg_coarsen_serial,
            dim=1,
            inputs=[
                finest_level.res,
                screen_f,
                _MG_COARSEST,
                wp.float32(_MG_OMEGA),
                finest_level.weights,
                storage,
            ],
            device=device,
        )
    return _PoissonMultigrid(device, screen_f, storage, scratch, levels)


def _mg_apply(
    multigrid: _PoissonMultigrid, source: wp.array[wp.float32], destination: wp.array[wp.float32]
) -> None:
    """``destination = M^-1 source`` by one V-cycle from zero; finest ``start`` holds its sweep."""
    device = multigrid.device
    if _MG_SWEEPS == 1 and wp.get_device(device).is_cpu:
        finest = multigrid.levels[0]
        _launch.launch(
            kernel_reconstruction.poisson_mg_vcycle_serial,
            dim=1,
            inputs=[
                finest.res,
                multigrid.screen,
                _MG_COARSEST,
                _MG_COARSE_SWEEPS,
                finest.weights,
                finest.smoother,
                source,
                multigrid.storage,
                multigrid.scratch,
            ],
            outputs=[destination],
            device=device,
        )
        return
    _mg_cycle(multigrid, 0, source, destination)


def _mg_cycle(
    multigrid: _PoissonMultigrid, index: int, b: wp.array[wp.float32], out: wp.array[wp.float32]
) -> None:
    """``out = V_index(b)`` from a zero guess, whose first sweep is already in ``start``."""
    levels, device, screen = multigrid.levels, multigrid.device, multigrid.screen
    level = levels[index]
    res = level.res
    if index == len(levels) - 1:
        _mg_sweeps(level, screen, b, level.start, _MG_COARSE_SWEEPS - 1, out, device)
        return
    # The pre-smoothing's remaining sweeps, ping-ponging between ``tmp`` and ``out`` (neither is
    # read before the post-smoothing writes it).
    cur = level.start
    for sweep in range(1, _MG_SWEEPS):
        nxt = level.tmp if sweep % 2 == 1 else out
        _mg_smooth(level, screen, b, cur, nxt, device)
        cur = nxt
    _launch.launch(
        kernel_reconstruction.poisson_mg_residual,
        dim=(res, res, res),
        inputs=[res, level.lap, level.weights, screen, b, cur],
        outputs=[level.residual],
        device=device,
    )
    coarse = levels[index + 1]
    assert coarse.b is not None
    assert coarse.x is not None
    res_c = coarse.res
    _launch.launch(
        kernel_reconstruction.poisson_mg_restrict,
        dim=(res_c, res_c, res_c),
        inputs=[level.residual, res, res_c, coarse.smoother],
        outputs=[coarse.b, coarse.start],
        device=device,
    )
    _mg_cycle(multigrid, index + 1, coarse.b, coarse.x)
    # Corrected into whichever of ``tmp`` / ``out`` lets the post-smoothing's alternation end in
    # ``out``; in place when ``cur`` is already that vector, which the kernel allows.
    corrected = level.tmp if _MG_SWEEPS % 2 == 1 else out
    _launch.launch(
        kernel_reconstruction.poisson_mg_prolong_add,
        dim=(res, res, res),
        inputs=[coarse.x, res_c, res, cur],
        outputs=[corrected],
        device=device,
    )
    _mg_sweeps(level, screen, b, corrected, _MG_SWEEPS, out, device)


def _mg_sweeps(
    level: _GridLevel,
    screen: wp.float32,
    b: wp.array[wp.float32],
    x: wp.array[wp.float32],
    count: int,
    out: wp.array[wp.float32],
    device: wp.DeviceLike,
) -> None:
    """``count >= 1`` sweeps from ``x``, alternating with ``level.tmp``, the last in ``out``."""
    cur = x
    for sweep in range(count):
        target = out if (count - 1 - sweep) % 2 == 0 else level.tmp
        _mg_smooth(level, screen, b, cur, target, device)
        cur = target


def _mg_smooth(
    level: _GridLevel,
    screen: wp.float32,
    b: wp.array[wp.float32],
    x: wp.array[wp.float32],
    out: wp.array[wp.float32],
    device: wp.DeviceLike,
) -> None:
    """One damped-Jacobi sweep at ``level`` from ``x`` into ``out``."""
    res = level.res
    _launch.launch(
        kernel_reconstruction.poisson_mg_smooth,
        dim=(res, res, res),
        inputs=[res, level.lap, level.weights, screen, level.smoother, b, x],
        outputs=[out],
        device=device,
    )


def _mg_footprint(res: int) -> int:
    """Return the length of the one buffer the vectors of ``_mg_widths(res)`` are cut from."""
    return sum(_mg_stride(width) for width in _mg_widths(res))


def _mg_widths(res: int) -> list[int]:
    """
    Return the widths of the vectors below a ``res`` grid, in ``_poisson_multigrid``'s order.

    Every vector is a view of one buffer (``_mg_footprint(res)`` long), each starting on a multiple
    of ``kernels/reconstruction.POISSON_MG_ALIGN``, so the whole hierarchy is one allocation
    (the caller's), laid out as ``kernels/reconstruction.poisson_mg_level_layout`` reads it.
    """
    widths = [res**3]
    while res > _MG_COARSEST:
        res = (res - 1) // 2 + 1
        widths += [res**3] * 2
        widths += [res**3] * 5
    return widths


def _mg_stride(width: int) -> int:
    """``width`` rounded up to ``kernels/reconstruction.POISSON_MG_ALIGN``."""
    align = kernel_reconstruction.POISSON_MG_ALIGN
    return -(-width // align) * align


# Levels below ``depth`` solved on the dense base lattice by the band backend, and the conjugate-
# gradient rounds a band level runs. A band level starts from the prolonged coarse solution and
# solves only the correction the finer lattice adds near the surface, which is local, so a fixed
# handful of rounds settles it. The finest level is the most expensive and the least in need of
# rounds, since every coarser level has already placed the surface. The cascade alone leaves each
# band at its coarse level's rediscretized operator -- the gap to the dense backend's surface that
# no band width or round count closes -- so one FAS cycle follows it: restrict
# each band's composite residual with its solution injected where it covers the level below,
# solve the dense base's tau-corrected system (a few rounds from that start), then correct and
# re-solve each band (``kernels/algorithms/poisson_band`` has the scheme and its measurements).
_BAND_DENSE_LEVELS_BELOW = 2
_BAND_ROUNDS = 30
_BAND_ROUNDS_FINEST = 8
_BAND_FAS_ROUNDS = 30
_BAND_FAS_ROUNDS_FINEST = 8
_BAND_FAS_BASE_ROUNDS = 4


class _BandLevel(NamedTuple):
    """
    One narrow-band lattice level: which ``8**3``-node bricks of the ``res**3`` grid are stored.

    ``brick_map`` maps a brick to its slot or ``-1``; ``brick_coords`` is each slot's brick; a band
    node's storage index is ``slot * 512 + local`` (``kernels/algorithms/poisson_band``).
    """

    res: int
    nbk: int
    brick_map: wp.array[wp.int32]
    brick_coords: wp.array[wp.vec3i]
    n_nodes: int


def _screened_poisson_band(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    cube_lower: wp.vec3,
    cube_size: float,
    *,
    depth: int,
    full_depth: int,
    screen: float,
    solver_iterations: int,
    solver_tolerance: float,
    confidence: bool,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Solve the screened-Poisson system on a narrow band of the dense lattice and extract it.

    Backs [`screened_poisson`][ordito.reconstruction.screened_poisson]'s ``method="adaptive"``.
    The finest level's splat is the only data; the levels between a dense base lattice and the
    finest are stored only near the surface, in ``8**3``-node bricks, and each solves for its band
    with every out-of-band neighbour held at the prolonged coarser solution. A coarse level's data
    is the ``P^T`` restriction of the finest one's and its operator the dense multigrid's coarse
    operator, so a coarse solution approximates the fine one and its prolongation is a valid
    boundary value -- which an independently splatted coarse level is not: the converged depth-8
    and depth-9 dense solutions differ by a factor that varies across the domain, since screening is
    not normalized per level.

    Two passes: the band of the bricks the samples touch carries all the data, so the dense base is
    solved from its restriction; then the bricks the base's iso-surface crosses are added -- where
    the surface closes a hole the samples leave open -- and the band levels are solved coarse to
    fine, then one FAS cycle makes each coarser level's solution the finer one's
    where the finer band covers it (``kernels/algorithms/poisson_band``). The surface is extracted
    from the composite field (band values, prolonged coarse ones off the band) over the finest band
    grown by a brick, with ``levelset.marching_cubes``' numbering and edge margin. Two counts are
    kept on the device and read with the extraction's totals: coarse nodes a restriction or a ghost
    found absent (the nesting makes it zero) and crossing cells the extraction band could not own
    (each a hole); either being nonzero warns.
    """
    device = points.device
    n = points.size
    base = max(full_depth, depth - _BAND_DENSE_LEVELS_BELOW)
    res_f = (1 << depth) + 1
    nbk_f = (res_f + 7) // 8
    res_b = (1 << base) + 1
    missing = _launch.zeros(1, dtype=wp.int32, device=device)

    # Pass 1: the sample bands, the finest data and its restriction to the dense base.
    sample_flags = _launch.zeros(nbk_f**3, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_poisson_band.mark_sample_bricks,
        dim=n,
        inputs=[points, cube_lower, wp.float32((res_f - 1) / cube_size), res_f, nbk_f],
        outputs=[sample_flags],
        device=device,
    )
    final_flags = _launch.clone(sample_flags)
    sample_levels = _band_hierarchy_flags(sample_flags, depth, base, device)
    sample_built, _ = _compact_bands(list(sample_levels.values()), device)
    sample_bands = dict(zip(sample_levels, sample_built, strict=True))
    data = _band_data(
        sample_bands, points, normals, cube_lower, cube_size, confidence, missing, device
    )
    base_b, base_w = _launch.carve(wp.float32, [res_b**3] * 2, device, zeroed=True)
    _restrict_band(sample_bands[base + 1], *data[base + 1], None, res_b, base_b, base_w, missing)

    lap_b = float(1 << (depth - base))
    rhs, smoother = _launch.carve(wp.float32, [res_b**3] * 2, device)
    _launch.launch(
        kernel_poisson_band.dense_base_setup,
        dim=(res_b, res_b, res_b),
        inputs=[
            base_b,
            base_w,
            res_b,
            wp.float32(1.0 / lap_b),
            wp.float32(screen / lap_b),
            wp.float32(_MG_OMEGA),
        ],
        outputs=[rhs, smoother],
        device=device,
    )
    base_x = _launch.zeros(res_b**3, dtype=wp.float32, device=device)
    base_rounds = _launch.empty(1, dtype=wp.int32, device=device)
    base_residual = _solve_screened_poisson(
        base_w,
        screen / lap_b,
        res_b,
        rhs,
        smoother,
        base_x,
        solver_iterations,
        solver_tolerance,
        base_rounds,
        device,
    )

    # Pass 2: add the bricks the base surface crosses, and move the data onto the final bands.
    base_iso = _field_iso_value(
        base_x, res_b, cube_lower, (res_b - 1) / cube_size, points, normals, confidence
    )
    _launch.launch(
        kernel_poisson_band.mark_crossing_bricks,
        dim=(res_b - 1, res_b - 1, res_b - 1),
        inputs=[base_x, res_b, wp.float32(base_iso), (res_f - 1) // (res_b - 1), res_f, nbk_f],
        outputs=[final_flags],
        device=device,
    )
    extract_flags = _launch.empty_like(final_flags)
    _launch.launch(
        kernel_poisson_band.dilate_bricks,
        dim=(nbk_f, nbk_f, nbk_f),
        inputs=[final_flags, nbk_f],
        outputs=[extract_flags],
        device=device,
    )
    final_levels = _band_hierarchy_flags(final_flags, depth, base, device)
    # Every final band's brick count, the extraction band's and the base solve's round count in
    # one read, which waits for the base solve that the crossing bricks already depend on.
    built, (base_iterations,) = _compact_bands(
        [*final_levels.values(), (extract_flags, res_f)], device, tail=base_rounds
    )
    *final_built, extract = built
    bands = dict(zip(final_levels, final_built, strict=True))
    _warn_if_unconverged(res_b, base_iterations, base_residual, solver_iterations)

    # The band levels, coarse to fine, each from the prolonged level below it; then the FAS cycle.
    states: dict[int, _BandState] = {}
    for level in range(base + 1, depth + 1):
        band = bands[level]
        source = sample_bands[level]
        # The data, weights and solution in one allocation; the solution's zeros are overwritten by
        # its first start.
        b, w, x = _launch.carve(wp.float32, [band.n_nodes] * 3, device, zeroed=True)
        # The sample band's data has no reader past its embedding: dropping it frees the finest
        # splat's storage before the finest level's solve, rather than after the extraction.
        _launch.launch(
            kernel_poisson_band.embed_band_data,
            dim=source.n_nodes,
            inputs=[source.brick_coords, source.res, *data.pop(level), band.brick_map, band.nbk],
            outputs=[b, w],
            device=device,
        )
        states[level] = _BandState(band, float(1 << (depth - level)), b, w, b, x, None)
        rounds = _BAND_ROUNDS_FINEST if level == depth else _BAND_ROUNDS
        _band_level_solve(
            states[level],
            states.get(level - 1),
            base_x,
            res_b,
            screen,
            min(rounds, solver_iterations),
            solver_tolerance,
            missing,
            device,
        )
    base_previous = base_x
    # The FAS cycle. Down: each level's composite residual restricted, with its solution injected
    # where it covers the level below, into that level's tau-corrected right-hand side.
    for level in range(depth, base, -1):
        fine, coarse = states[level], states.get(level - 1)
        residual = _launch.empty(fine.band.n_nodes, dtype=wp.float32, device=device)
        _launch.launch(
            kernel_poisson_band.band_residual,
            dim=fine.band.n_nodes,
            inputs=[
                *_band_level_args(fine, screen),
                *_band_coarse_args(coarse, base_x, res_b),
                fine.rhs,
                fine.x,
            ],
            outputs=[residual],
            device=device,
        )
        if coarse is None:
            base_previous = _launch.empty(res_b**3, dtype=wp.float32, device=device)
            coarse_args = [None, None, 0, res_b, wp.float32(lap_b), base_w, wp.float32(screen)]
            coarse_x, coarse_data, previous, out_rhs, scale = (
                base_x,
                base_b,
                base_previous,
                rhs,
                1.0 / lap_b,
            )
        else:
            if coarse.previous is None:
                tau_rhs, previous = _launch.carve(wp.float32, [coarse.band.n_nodes] * 2, device)
                states[level - 1] = coarse = coarse._replace(rhs=tau_rhs, previous=previous)
            assert coarse.previous is not None
            coarse_args = [
                coarse.band.brick_coords,
                coarse.band.brick_map,
                coarse.band.nbk,
                coarse.band.res,
                wp.float32(coarse.lap),
                coarse.weights,
                wp.float32(screen),
            ]
            coarse_x, coarse_data, previous, out_rhs, scale = (
                coarse.x,
                coarse.data,
                coarse.previous,
                coarse.rhs,
                1.0,
            )
        fine_args = [fine.band.brick_map, fine.band.nbk, fine.band.res]
        _launch.launch(
            kernel_poisson_band.fas_inject,
            dim=previous.size,
            inputs=[coarse_args[0], coarse_args[3], *fine_args, fine.x, coarse_x],
            outputs=[previous],
            device=device,
        )
        _launch.launch(
            kernel_poisson_band.fas_rhs,
            dim=previous.size,
            inputs=[*coarse_args, coarse_data, previous, *fine_args, residual, wp.float32(scale)],
            outputs=[out_rhs],
            device=device,
        )
    _solve_screened_poisson(
        base_w,
        screen / lap_b,
        res_b,
        rhs,
        smoother,
        base_x,
        min(_BAND_FAS_BASE_ROUNDS, solver_iterations),
        solver_tolerance,
        _launch.empty(1, dtype=wp.int32, device=device),
        device,
    )
    # Up: each band level corrected by its coarse level's change and solved again.
    for level in range(base + 1, depth + 1):
        rounds = _BAND_FAS_ROUNDS_FINEST if level == depth else _BAND_FAS_ROUNDS
        coarse = states.get(level - 1)
        _band_level_solve(
            states[level],
            coarse,
            base_x,
            res_b,
            screen,
            min(rounds, solver_iterations),
            solver_tolerance,
            missing,
            device,
            previous=base_previous if coarse is None else coarse.previous,
        )

    fine_x = states[depth].x
    coarse_state = states.get(depth - 1)
    coarse_map, coarse_x, coarse_nbk, coarse_res = (
        (None, base_x, 0, res_b)
        if coarse_state is None
        else (
            coarse_state.band.brick_map,
            coarse_state.x,
            coarse_state.band.nbk,
            coarse_state.band.res,
        )
    )
    finest = bands[depth]
    terms = kernel_poisson_band.BandSampleTerms()
    terms.n = n
    terms.points = points
    terms.lower = cube_lower
    terms.inv_cell = (res_f - 1) / cube_size
    terms.res = res_f
    terms.brick_map = finest.brick_map
    terms.nbk = finest.nbk
    terms.x = fine_x

    def sample_band() -> wp.array[wp.float32]:
        sampled = _launch.empty(n, dtype=wp.float32, device=device)
        _launch.launch(
            kernel_poisson_band.band_sample,
            dim=n,
            inputs=[
                points,
                cube_lower,
                wp.float32((res_f - 1) / cube_size),
                res_f,
                finest.brick_map,
                finest.nbk,
                fine_x,
            ],
            outputs=[sampled],
            device=device,
        )
        return sampled

    iso = _poisson_iso_value(
        kernel_poisson_band.BAND_SAMPLE_SUM, terms, sample_band, normals, confidence
    )
    composite = [
        finest.brick_map,
        fine_x,
        coarse_map,
        coarse_x,
        coarse_nbk,
        coarse_res,
        res_f,
        wp.float32(iso),
    ]
    table = _marching_cubes_table(wp.get_device(device).alias)
    # The per-node counts, then one slot the counts kernel accumulates ``(missing, skipped)`` into
    # (zeroed for it), so the scan's totals and the diagnostics come back in one read.
    extract_nodes = extract.n_nodes
    counts_and_diagnostics = _launch.zeros(extract_nodes + 1, dtype=wp.vec2i, device=device)
    counts = odt.as_dense(counts_and_diagnostics[:extract_nodes])
    _launch.launch(
        kernel_poisson_band.band_marching_cubes_counts,
        dim=extract_nodes,
        inputs=[extract.brick_coords, extract.brick_map, extract.nbk, *composite, table, missing],
        outputs=[counts, odt.as_dense(counts_and_diagnostics[extract_nodes:])],
        device=device,
    )
    _launch.array_scan(counts, counts, inclusive=True)
    # The totals size the outputs, so they are read; the diagnostics ride in the same copy.
    totals, (n_missing, n_skipped) = read_values(counts_and_diagnostics, extract_nodes - 1, 2)
    if n_missing > 0 or n_skipped > 0:
        warnings.warn(
            f"screened_poisson: the adaptive extraction dropped {n_skipped} crossing cell(s) its "
            f"band could not hold and {n_missing} coarse node(s) absent from a band, so the "
            "surface has holes.",
            stacklevel=3,
        )
    vertices = _launch.empty(int(totals[0]), dtype=wp.vec3, device=device)
    faces = _launch.empty(3 * int(totals[1]), dtype=wp.int32, device=device)
    if vertices.size > 0:
        spacing = cube_size / float(res_f - 1)
        _launch.launch(
            kernel_poisson_band.band_marching_cubes_emit,
            dim=extract.n_nodes,
            inputs=[
                extract.brick_coords,
                extract.brick_map,
                extract.nbk,
                *composite,
                cube_lower,
                wp.vec3(spacing, spacing, spacing),
                wp.float32(kernel_levelset.lattice_edge_margin(cube_size / float(res_f - 1))),
                table,
                counts,
            ],
            outputs=[vertices, faces],
            device=device,
        )
    return vertices, faces


class _BandState(NamedTuple):
    """
    One band level's system and solution through the cascade and the FAS cycle.

    ``data`` is the level's restricted data, ``rhs`` the right-hand side it solves before the ghost
    fold (``data`` itself until an FAS cycle tau-corrects it), ``x`` its solution and ``previous``
    the injected start of its last FAS coarse solve (``None`` on the finest level).
    """

    band: _BandLevel
    lap: float
    data: wp.array[wp.float32]
    weights: wp.array[wp.float32]
    rhs: wp.array[wp.float32]
    x: wp.array[wp.float32]
    previous: wp.array[wp.float32] | None


def _band_level_args(state: _BandState, screen: float) -> list[object]:
    """Return the ``(brick_coords, brick_map, nbk, res, lap, weights, screen)`` a band row reads."""
    band = state.band
    return [
        band.brick_coords,
        band.brick_map,
        band.nbk,
        band.res,
        wp.float32(state.lap),
        state.weights,
        wp.float32(screen),
    ]


def _band_coarse_args(
    coarse: _BandState | None, base_x: wp.array[wp.float32], res_b: int
) -> list[object]:
    """``(coarse_map, coarse, nbk_c, res_c)`` of the level below a band level, band or base."""
    if coarse is None:
        return [None, base_x, 0, res_b]
    return [coarse.band.brick_map, coarse.x, coarse.band.nbk, coarse.band.res]


def _band_level_solve(
    state: _BandState,
    coarse: _BandState | None,
    base_x: wp.array[wp.float32],
    res_b: int,
    screen: float,
    rounds: int,
    tol: float,
    missing: wp.array[wp.int32],
    device: wp.DeviceLike,
    *,
    previous: wp.array[wp.float32] | None = None,
) -> None:
    """
    Fold one band level's ghosts onto its right-hand side, start it and solve it in place.

    The start is the prolonged coarse solution, or with ``previous`` the level's own solution
    corrected by the prolonged change of the coarse one since ``previous``.
    """
    band = state.band
    work = _band_workspace(band.n_nodes, device)
    inv_diag = work.extra[0]
    # The folded right-hand side rides in ``w``: the solve's initial launch is its one reader, and
    # nothing writes ``w`` before the first round's mat-vec.
    rhs = _launch.view(work.vectors[2], 0, band.n_nodes)
    coarse_map, coarse_x, nbk_c, res_c = _band_coarse_args(coarse, base_x, res_b)
    _launch.launch(
        kernel_poisson_band.band_level_setup,
        dim=band.n_nodes,
        inputs=[
            *_band_level_args(state, screen),
            coarse_map,
            coarse_x,
            previous,
            nbk_c,
            res_c,
            state.rhs,
            state.x,
        ],
        outputs=[rhs, inv_diag, missing],
        device=device,
    )
    _solve_band_level(
        band, state.lap, state.weights, screen, rhs, state.x, inv_diag, rounds, tol, device, work
    )


def _band_workspace(n: int, device: wp.DeviceLike) -> _CgWorkspace:
    """``_solve_band_level``'s workspace for ``n`` band nodes, its ``extra[0]`` the Jacobi scale."""
    span, blocks, _fold = kernel_cg.cg_layout(n, od.linalg.CG_FOLD_MAX_BLOCKS)
    return _cg_workspace(blocks * span, blocks, [n], 1, device)


def _band_hierarchy_flags(
    flags: wp.array[wp.int32], depth: int, base: int, device: wp.DeviceLike
) -> dict[int, tuple[wp.array[wp.int32], int]]:
    """
    Every band level's brick flags and resolution, from ``depth`` down to ``base + 1``.

    The finest level's flags are ``flags``; each coarser level holds the bricks covering its finer
    level's, grown by one coarse brick, so every ghost a finer level reads and every node its data
    restricts into is stored. Every set is built before ``_compact_bands`` scans any in place.
    """
    level_flags = {depth: (flags, (1 << depth) + 1)}
    for level in range(depth - 1, base, -1):
        nbk_f = ((1 << (level + 1)) + 8) // 8
        nbk_c = ((1 << level) + 8) // 8
        # The projection's zeroed flags and the dilation's (written whole), in one allocation.
        projected, grown = _launch.carve(wp.int32, [nbk_c**3] * 2, device, zeroed=True)
        _launch.launch(
            kernel_poisson_band.project_bricks,
            dim=(nbk_f, nbk_f, nbk_f),
            inputs=[level_flags[level + 1][0], nbk_f, nbk_c],
            outputs=[projected],
            device=device,
        )
        _launch.launch(
            kernel_poisson_band.dilate_bricks,
            dim=(nbk_c, nbk_c, nbk_c),
            inputs=[projected, nbk_c],
            outputs=[grown],
            device=device,
        )
        level_flags[level] = (grown, (1 << level) + 1)
    return level_flags


def _compact_bands(
    flag_sets: list[tuple[wp.array[wp.int32], int]],
    device: wp.DeviceLike,
    *,
    tail: wp.array[wp.int32] | None = None,
) -> tuple[list[_BandLevel], list[int]]:
    """
    Compact each ``(flags, res)`` brick set into a ``_BandLevel``, scanning ``flags`` in place.

    The brick counts size the bands' storage, so they are read -- every set's in one copy, with
    ``tail[0]`` (a device count the caller wants at the same point) appended to the read and
    returned as the second item.
    """
    n_sets = len(flag_sets)
    totals = _launch.empty(n_sets + (0 if tail is None else 1), dtype=wp.int32, device=device)
    for k, (flags, _res) in enumerate(flag_sets):
        _launch.array_scan(flags, flags, inclusive=True)
        _launch.copy(totals, flags, dest_offset=k, src_offset=flags.size - 1, count=1)
    if tail is not None:
        _launch.copy(totals, tail, dest_offset=n_sets, count=1)
    values = [int(value) for value in read_values(totals, 0, totals.size)]
    # Every set's brick map in one allocation, and every set's brick coordinates in another.
    nbks = [(res + 7) // 8 for _flags, res in flag_sets]
    maps = _launch.carve(wp.int32, [nbk**3 for nbk in nbks], device)
    coords = _launch.carve(wp.vec3i, [max(n, 1) for n in values[:n_sets]], device)
    levels: list[_BandLevel] = []
    for (flags, res), n_bricks, nbk, brick_map, brick_coords in zip(
        flag_sets, values[:n_sets], nbks, maps, coords, strict=True
    ):
        _launch.launch(
            kernel_poisson_band.compact_bricks,
            dim=nbk**3,
            inputs=[flags, nbk],
            outputs=[brick_map, brick_coords],
            device=device,
        )
        levels.append(
            _BandLevel(
                res, nbk, brick_map, brick_coords, n_bricks * int(kernel_reconstruction.BRICK_NODES)
            )
        )
    return levels, values[n_sets:]


def _band_data(
    bands: dict[int, _BandLevel],
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    cube_lower: wp.vec3,
    cube_size: float,
    confidence: bool,
    missing: wp.array[wp.int32],
    device: wp.DeviceLike,
) -> dict[int, tuple[wp.array[wp.float32], wp.array[wp.float32]]]:
    """Every band level's ``(b, W)``: the finest splat's right-hand side, restricted down."""
    depth = max(bands)
    finest = bands[depth]
    n_nodes = finest.n_nodes
    splat = _launch.zeros(4 * n_nodes, dtype=wp.float32, device=device)
    vx, vy, vz, weights = (odt.as_dense(splat[k * n_nodes : (k + 1) * n_nodes]) for k in range(4))
    inv_cell = (finest.res - 1) / cube_size
    if is_deterministic() and wp.get_device(device).is_cuda:
        _splat_ordered(
            kernel_reconstruction.splat_corner_keys,
            [
                points,
                cube_lower,
                wp.float32(inv_cell),
                finest.res,
                finest.brick_map,
                finest.nbk,
                n_nodes,
            ],
            points,
            normals,
            cube_lower,
            inv_cell,
            finest.res,
            confidence,
            n_nodes,
            [vx, vy, vz, weights],
        )
    else:
        _launch.launch(
            kernel_reconstruction.splat_normals,
            dim=points.size,
            inputs=[
                points,
                normals,
                cube_lower,
                wp.float32(inv_cell),
                finest.res,
                wp.int32(1 if confidence else 0),
                finest.brick_map,
                finest.nbk,
            ],
            outputs=[vx, vy, vz, weights],
            device=device,
        )
    b = _launch.empty(n_nodes, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_poisson_band.band_rhs,
        dim=n_nodes,
        inputs=[finest.brick_coords, finest.brick_map, finest.nbk, finest.res, vx, vy, vz, weights],
        outputs=[b],
        device=device,
    )
    data = {depth: (b, weights)}
    for level in range(depth - 1, min(bands) - 1, -1):
        coarse = bands[level]
        coarse_b, coarse_w = _launch.carve(wp.float32, [coarse.n_nodes] * 2, device, zeroed=True)
        _restrict_band(
            bands[level + 1], *data[level + 1], coarse, coarse.res, coarse_b, coarse_w, missing
        )
        data[level] = (coarse_b, coarse_w)
    return data


def _splat_ordered(
    key_kernel: odt.Kernel,
    key_inputs: list[object],
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    lower: wp.vec3,
    inv_cell: float,
    res: int,
    confidence: bool,
    n_nodes: int,
    outputs: list[wp.array[wp.float32]],
) -> None:
    """
    Splat the normals into the zeroed ``outputs`` (``V`` and ``W``) in one fixed order.

    The deterministic setting's form on CUDA (the CPU device's atomic splat adds in sample order
    on every call). ``key_kernel`` writes each sample's eight node keys (the dense grid's or a
    band's index, the sentinel ``n_nodes`` for none) with the term ``8 s + corner`` as payload; a
    stable sort lists each node's terms in ascending sample order, and
    ``kernels/reconstruction.sum_splat_chunks`` and ``sum_splat_runs`` add each node's run in
    fixed-size chunks of it, so a coarse level's long runs do not serialise.
    """
    device = points.device
    count = 8 * points.size
    keys, order = _launch.sort_buffers(count, wp.int32, device)
    _launch.launch(
        key_kernel, dim=points.size, inputs=key_inputs, outputs=[keys, order], device=device
    )
    _launch.radix_sort_pairs(keys, order, count, end_bit=n_nodes.bit_length())
    # Chunks of 16 to 128 terms, about ``2**15`` of them: long chunks shorten the second pass's
    # walk over a coarse level's long runs, short ones keep a small cloud's first pass parallel.
    chunk = min(128, max(16, 1 << (count >> 15).bit_length()))
    n_chunks = -(-count // chunk)
    pieces = _launch.empty(2 * n_chunks, dtype=wp.vec4, device=device)
    heads, tails = odt.as_dense(pieces[:n_chunks]), odt.as_dense(pieces[n_chunks:])
    _launch.launch(
        kernel_reconstruction.sum_splat_chunks,
        dim=n_chunks,
        inputs=[
            keys,
            order,
            count,
            points,
            normals,
            lower,
            wp.float32(inv_cell),
            res,
            wp.int32(1 if confidence else 0),
            chunk,
        ],
        outputs=[heads, tails, *outputs],
        device=device,
    )
    _launch.launch(
        kernel_reconstruction.sum_splat_runs,
        dim=n_chunks,
        inputs=[keys, count, chunk, heads, tails],
        outputs=outputs,
        device=device,
    )


def _restrict_band(
    fine: _BandLevel,
    b: wp.array[wp.float32],
    weights: wp.array[wp.float32],
    coarse: _BandLevel | None,
    res_c: int,
    out_b: wp.array[wp.float32],
    out_weights: wp.array[wp.float32],
    missing: wp.array[wp.int32],
) -> None:
    """
    ``P^T`` of ``fine``'s data into the band ``coarse``, or the dense ``res_c**3`` grid.

    With the deterministic setting on each target gathers its fine terms in a fixed order
    (``kernels/algorithms/poisson_band.restrict_band_ordered``) instead of the atomic scatter.
    """
    if is_deterministic():
        n_targets = res_c**3 if coarse is None else coarse.n_nodes
        _launch.launch(
            kernel_poisson_band.restrict_band_ordered,
            dim=max(fine.n_nodes, n_targets),
            inputs=[
                fine.brick_coords,
                fine.brick_map,
                fine.nbk,
                fine.res,
                b,
                weights,
                None if coarse is None else coarse.brick_coords,
                None if coarse is None else coarse.brick_map,
                0 if coarse is None else coarse.nbk,
                res_c,
                n_targets,
            ],
            outputs=[out_b, out_weights, missing],
            device=b.device,
        )
        return
    _launch.launch(
        kernel_poisson_band.restrict_band,
        dim=fine.n_nodes,
        inputs=[
            fine.brick_coords,
            fine.res,
            b,
            weights,
            None if coarse is None else coarse.brick_map,
            0 if coarse is None else coarse.nbk,
            res_c,
        ],
        outputs=[out_b, out_weights, missing],
        device=b.device,
    )


def _solve_band_level(
    band: _BandLevel,
    lap: float,
    weights: wp.array[wp.float32],
    screen: float,
    rhs: wp.array[wp.float32],
    solution: wp.array[wp.float32],
    inv_diag: wp.array[wp.float32],
    maxiter: int,
    tol: float,
    device: wp.DeviceLike,
    work: _CgWorkspace,
) -> None:
    """
    Jacobi-preconditioned conjugate gradient on one band level, from ``solution`` in place.

    ``_solve_screened_poisson``'s Chronopoulos-Gear round with the band's row in place of the dense
    stencil and Jacobi in place of the V-cycle: the shared ``cg_seed`` / ``cg_coefficients`` /
    ``cg_update`` kernels, one recorded device loop, nothing read back. ``work`` is
    ``_band_workspace``'s.
    """
    n = band.n_nodes
    tile = int(kernel_cg.CG_TILE)
    span, blocks, fold = kernel_cg.cg_layout(n, od.linalg.CG_FOLD_MAX_BLOCKS)
    stride = blocks * span
    r, u, w, p, s = work.vectors
    partials, atol_sq, dots, coefficients = (
        work.partials,
        work.atol_sq,
        work.dots,
        work.coefficients,
    )
    gamma_old, alpha_old, gamma_new, alpha_new = work.recurrence
    state = work.state
    iterations = work.counts
    assert iterations is not None
    level = [band.brick_coords, band.brick_map, band.nbk, band.res, wp.float32(lap), weights]
    screen_f = wp.float32(screen)
    _launch.launch_tiled(
        kernel_poisson_band.band_cg_initial,
        dim=(blocks,),
        inputs=[n, span, *level, screen_f, rhs, solution, inv_diag],
        outputs=[r, u, p, s, partials],
        block_dim=tile,
        device=device,
    )
    _launch.launch_tiled(
        kernel_cg.cg_seed,
        dim=(1,),
        inputs=[wp.float64(tol * tol), wp.float64(0.0), blocks, partials],
        outputs=[atol_sq, gamma_new, alpha_new, iterations, state],
        block_dim=tile,
        device=device,
    )
    if wp.get_device(device).is_cpu:
        # The CPU device runs a launch's blocks one after another: every round in one launch,
        # block by block in the launches' order (``band_cg_rounds_serial``).
        _launch.launch_tiled(
            kernel_poisson_band.band_cg_rounds_serial,
            dim=[1],
            inputs=[
                n,
                span,
                stride,
                tile,
                maxiter,
                1 if fold else 0,
                blocks,
                *level,
                screen_f,
                atol_sq,
                inv_diag,
                r,
                u,
                p,
                s,
                gamma_old,
                alpha_old,
                gamma_new,
                alpha_new,
                state,
            ],
            outputs=[w, partials, coefficients, solution, dots, iterations],
            block_dim=1,
            device=device,
        )
        return

    def round_() -> None:
        _launch.launch_tiled(
            kernel_poisson_band.band_cg_matvec_dots,
            dim=(blocks,),
            inputs=[n, span, *level, screen_f, r, u, gamma_new, alpha_new],
            outputs=[w, partials, gamma_old, alpha_old, state],
            block_dim=tile,
            device=device,
        )
        if not fold:
            _launch.launch_tiled(
                kernel_cg.cg_coefficients,
                dim=(1,),
                inputs=[1, maxiter, blocks, partials, gamma_old, alpha_old, atol_sq, state],
                outputs=[coefficients, gamma_new, alpha_new, dots, iterations],
                block_dim=tile,
                device=device,
            )
        _launch.launch_tiled(
            kernel_cg.CG_UPDATE[wp.float32],
            dim=(1, stride // tile),
            inputs=[
                stride,
                tile,
                n,
                1,
                maxiter,
                1 if fold else 0,
                blocks,
                1,
                partials,
                coefficients,
                gamma_old,
                alpha_old,
                atol_sq,
                inv_diag,
                w,
                p,
                s,
                r,
                u,
                state,
            ],
            outputs=[solution, u, gamma_new, alpha_new, dots, iterations],
            block_dim=tile,
            device=device,
        )

    # Two rounds a replayed body lost, as ``_solve_screened_poisson``'s did (its note).
    run_device_loop(device, odt.as_dense(state[kernel_array.LOOP_CONDITION_VIEW]), round_)


def _cg_workspace(
    stride: int,
    blocks: int,
    extra: list[int],
    counts: int,
    device: wp.DeviceLike,
    *,
    leading: int = 0,
) -> _CgWorkspace:
    """
    One conjugate-gradient solve's buffers in two allocations.

    ``leading`` vectors of ``stride`` entries for the caller, then the five ``float32`` vectors,
    laid out ``r, u, p, s, w`` (``head`` spans the two groups, so the caller can zero the leading
    vectors with ``r``, ``u`` and ``p`` in one memset), then a view per ``extra`` width (a
    preconditioner's vectors, or the caller's own tables of the solve's lifetime); and, cut from
    one smaller allocation, the ``(3, 1, blocks)`` dot partials and the ten per-solve scalars in
    ``float64`` and the loop state and ``counts`` more ``int32`` slots. The small one is apart
    because the caller keeps the residual pair past the solve, which must not hold the vectors.
    Every entry is written before it is read, by the solve's initial launch or the seed.
    """
    head, *tables = _launch.carve(wp.float32, [(leading + 5) * stride, *extra], device)
    r, u, p, s, w = (
        _launch.view(head, (leading + k) * stride, (leading + k + 1) * stride) for k in range(5)
    )
    reals, ints = _launch.carve_typed(
        ((wp.float64, 3 * blocks + 10), (wp.int32, kernel_array.LOOP_STATE_SIZE + counts)), device
    )
    scalars = _launch.view(reals, 3 * blocks, 3 * blocks + 10)
    return _CgWorkspace(
        [r, u, w, p, s],
        tables,
        head,
        stride,
        _launch.view(reals, 0, 3 * blocks).reshape((3, 1, blocks)),
        _launch.view(scalars, 0, 1),
        odt.as_array2d(_launch.view(scalars, 1, 3).reshape((2, 1)), wp.float64),
        odt.as_array2d(_launch.view(scalars, 3, 6).reshape((3, 1)), wp.float64),
        [_launch.view(scalars, row, row + 1) for row in range(6, 10)],
        _launch.view(scalars, 0, 2),
        _launch.view(ints, 0, kernel_array.LOOP_STATE_SIZE),
        _launch.view(ints, kernel_array.LOOP_STATE_SIZE, ints.size) if counts > 0 else None,
    )


class _CgWorkspace(NamedTuple):
    """``_cg_workspace``'s views."""

    vectors: list[wp.array[wp.float32]]
    """``r, u, w, p, s``."""
    extra: list[wp.array[wp.float32]]
    """One view per requested width."""
    head: wp.array[wp.float32]
    """The leading vectors and the five, ``stride`` apart."""
    stride: int
    """Each vector's footprint in ``head``."""
    partials: wp.array[wp.float64]
    """``(3, 1, blocks)`` per-block dot partials."""
    atol_sq: wp.array[wp.float64]
    """``(1,)`` squared threshold."""
    dots: odt.Array2dFloat64
    """``(2, 1)`` ``(r.r, gamma)``."""
    coefficients: odt.Array2dFloat64
    """``(3, 1)`` step coefficients."""
    recurrence: list[wp.array[wp.float64]]
    """``gamma_old, alpha_old, gamma_new, alpha_new``, each ``(1,)``."""
    residual_pair: wp.array[wp.float64]
    """``(2,)`` squared threshold and squared residual, the pair the caller tests."""
    state: wp.array[wp.int32]
    """``(kernel_array.LOOP_STATE_SIZE,)`` device loop state."""
    counts: wp.array[wp.int32] | None
    """The requested ``int32`` slots, ``None`` for none."""


@functools.cache
def _marching_cubes_table(device: str) -> wp.array[wp.int32]:
    """``kernels/levelset.MARCHING_CUBES_TABLE`` on the device ``device`` names, uploaded once."""
    return _launch.array(kernel_levelset.MARCHING_CUBES_TABLE, dtype=wp.int32, device=device)


def resample_uniform(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    voxel_size: float | None = None,
    offset: float = 0.0,
    sign_mode: Literal["parity", "winding"] = "winding",
    method: Literal["padded", "igl", "meshlib", "meshlab"] = "padded",
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Rebuild a mesh by sampling its signed distance field on a uniform grid and re-extracting it.

    MeshLab's ``generate_resampled_uniform_mesh``. Three uses, all the same call:

    - **Regularize.** The output triangulation comes from the grid, not from the input, so every
      pathology of the input topology — self-intersections, non-manifold edges, duplicated or
      inverted faces, a soup — is simply not carried over. This is the bluntest repair there is and
      the one that always works.
    - **Offset.** A positive ``offset`` extracts the level set *outside* the surface (a dilation)
      and a negative one inside (an erosion): how shells, clearances and tool paths are built.
    - **Shrink-wrap.** A coarse ``voxel_size`` with ``offset=0`` gives a watertight envelope of a
      complicated input.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    voxel_size
        Grid spacing. Defaults to ``1 %`` of the bounding-box diagonal, which is a ~100-cell grid
        across the mesh. **Cost is cubic in the reciprocal**, so halving it is eight times the field
        evaluation; and no feature thinner than a voxel survives.
    offset
        Level set to extract, in world units. ``0`` (the default) reproduces the surface.
    sign_mode
        How the sign of the distance field is decided, forwarded to
        [`signed_distance_on_mesh`][ordito.proximity.signed_distance_on_mesh]. The default here is
        ``"winding"`` rather than that function's ``"parity"``: resampling is usually applied to a
        mesh that is *broken*, and ray parity has no principled answer through a hole, while the
        generalized winding number degrades gracefully. Not read by ``method="meshlab"``, which
        signs as MeshLab does.
    method
        The lattice. ``"padded"`` (the default) pads the bounding box by three voxels plus
        ``offset`` and keeps every vertex off the lattice nodes, then cleans the extraction (see
        ``Notes``). ``"igl"`` is ``igl.offset_surface``'s: ``round(longest_extent / voxel_size)``
        nodes along the box's longest axis, one of them padding at each end, the box grown by
        ``offset``, the lattice centred on it; the field is sampled and its crossings interpolated
        in ``float64``, and the extraction is returned as marched, as igl does. Its spacing is
        therefore near ``voxel_size`` rather than equal to it. ``"meshlib"`` is a
        voxel-centred lattice of exactly ``voxel_size``: the box grown by ``|offset|`` and then
        by two voxels a side, ``floor(width / voxel_size) + 1`` voxels an axis, a sample at each
        voxel's centre (all in ``float32``), the extraction returned as marched. ``"meshlab"``
        is MeshLab's ``generate_resampled_uniform_mesh`` (see ``Notes``).

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` resampled vertex positions on ``vertices.device``.
    faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` flat triangle index buffer over the ``n_out_faces`` output triangles.

    Raises
    ------
    ValueError
        If ``voxel_size`` is not positive, if ``method`` is not ``"padded"``, ``"igl"``,
        ``"meshlib"`` or ``"meshlab"``, if under ``"igl"`` it leaves fewer than four nodes along
        the longest axis, or if under ``"meshlab"`` the lattice has ``2**31`` nodes or more or the
        surface more vertices or triangles than ``int32`` indices address.
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    See Also
    --------
    [`marching_cubes`][ordito.levelset.marching_cubes]
    [`ordito.proximity.signed_distance_on_mesh`][ordito.proximity.signed_distance_on_mesh]
    [`ordito.remesh.cluster_decimate`][ordito.remesh.cluster_decimate]
    [`ordito.voxels.voxelize_mesh`][ordito.voxels.voxelize_mesh]

    Notes
    -----
    The grid is padded by three voxels beyond the bounding box *plus* ``offset``, so a dilated level
    set is never clipped by the lattice boundary and the extracted surface is always closed. That
    padding is why the memory cost is a little above ``(extent / voxel_size) ** 3``.

    ``method="meshlab"`` reproduces MeshLab's resampler, mesh for mesh on an ordinary mesh:

    - **The lattice.** The vertex box grows by a tenth of its diagonal plus ``|offset|`` a side,
      and the cells, ``(side / voxel_size)`` rounded per axis and multiplied, are shared out in
      proportion to the sides, so the spacing is near ``voxel_size`` and differs slightly per
      axis. ``voxel_size`` and ``offset`` are rounded to ``float32`` first, as MeshLab stores them.
    - **The field.** A node takes the face of least distance under MeshLab's point-face distance,
      which measures from the edge whose side the point's projection first leaves and so can
      overstate a needle's distance and pick another face. It is negative behind that face's
      normal, or, where the point measured to is within ``1e-5`` (barycentric) of the face's rim,
      behind the angle-weighted vertex normals interpolated there. A node with no face nearer
      than ``3.5 * voxel_size + |offset|`` has no value, and no cell it is a corner of is
      triangulated: past that reach an open or far-offset surface is left open.
    - **The extraction.** Lewiner's topologically controlled marching cubes (MC33): ambiguous
      faces and cell interiors are resolved by the field rather than a fixed table, and some
      subcases add a vertex inside the cell, at the mean of the crossings MeshLab's slice-by-slice
      walk has made before it reaches the cell. Returned as marched, with no cleanup.

    !!! note "Where the result can differ from MeshLab's"
        Two kinds of lattice node can be signed otherwise than MeshLab signs them, and around
        each such node a few vertices differ, or a small closed blob of a cell or two appears or
        vanishes; everywhere else the mesh is MeshLab's.

        - **An exact tie between faces signed apart**, which needs coincident geometry wound
          against itself: duplicated faces of opposite winding, or two sheets meeting on
          coincident but distinct vertices, as at the seams of some scanned meshes. MeshLab
          takes the face its kd-tree search happens to reach first; this takes the lower face
          index.
        - **A sign test at rounding level**, where opposite faces cancel a vertex normal to
          nothing: the sign is the rounding of the cancelled sum, which differs with the order of
          operations, and on CUDA with fused multiply-adds.

        On meshes with neither, every node agrees and so does the mesh. Measured on scanned
        meshes with duplicated or seamed faces, at a 1-5 % cell: tens of vertices out of
        thousands.

    One ambiguous subcase (6.1.2, a tunnel through the cell) takes nine triangles around a cell
    vertex, Lewiner's corrected tiling, where MeshLab's table has seven and no cell vertex.

    Examples
    --------
    Re-extract a unit cube on a ``0.07`` grid, and a shell offset ``0.1`` outside it:

    ```python
    import numpy as np

    import ordito as od

    cube, cube_faces = od.creation.box()
    vertices, faces = od.reconstruction.resample_uniform(cube, cube_faces, voxel_size=0.07)
    print(od.validation.is_watertight(vertices, faces))  # True
    labels = od.adjacency.face_connected_component_labels(faces).numpy()
    print(np.unique(labels).shape[0])  # 1
    shell, _ = od.reconstruction.resample_uniform(cube, cube_faces, voxel_size=0.07, offset=0.1)
    print(f"{shell.numpy()[:, 0].max():.1f}")  # 0.6
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    n_faces = faces.size // 3
    if n_faces == 0:
        return _launch.clone(vertices), _launch.clone(faces)

    lower, upper = od.bounds.aabb(vertices)
    # ``math.dist`` rather than ``float(wp.length(upper - lower))``: a Warp operator and a
    # Warp builtin at Python scope each route through builtin dispatch, several times dearer. It
    # computes in float64 where ``wp.length`` is float32, i.e. the correctly-rounded answer for
    # float32 corners.
    diagonal = math.dist(lower, upper)
    if voxel_size is None:
        voxel_size = 0.01 * diagonal
    if voxel_size <= 0.0:
        raise ValueError(f"resample_uniform requires voxel_size > 0, got {voxel_size}")
    if method not in ("padded", "igl", "meshlib", "meshlab"):
        raise ValueError(f"method must be 'padded', 'igl', 'meshlib' or 'meshlab', got {method!r}")
    if method == "meshlab":
        return _meshlab_resample(vertices, faces, lower, upper, offset, voxel_size)
    if method != "padded":
        lattice = _igl_offset_lattice if method == "igl" else _voxel_centred_lattice
        shape, bounds = lattice(lower, upper, offset, voxel_size)
        return od.levelset.signed_distance_level_set(
            vertices, faces, offset, shape, bounds=bounds, sign_mode=sign_mode
        )

    # Three voxels of slack beyond the box and beyond the offset, so a dilated level set closes
    # inside the lattice instead of being cut off by it.
    pad = 3.0 * voxel_size + max(offset, 0.0)
    grid_lower = wp.vec3(*(component - pad for component in odt.vec3_floats(lower)))
    grid_upper = wp.vec3(*(component + pad for component in odt.vec3_floats(upper)))
    # The ``float32`` corners just built, as floats: the extents below are taken from the rounded
    # lattice the kernels see, not from the host values before rounding.
    grid_lower_f, grid_upper_f = odt.vec3_floats(grid_lower), odt.vec3_floats(grid_upper)
    # Carry the extents as plain ints and build the ``wp.vec3i`` once, where the launch needs it:
    # a ``wp.vec3i`` has to be unpacked with ``int(...)`` at every use anyway.
    n_x, n_y, n_z = (
        max(2, math.ceil((grid_upper_f[axis] - grid_lower_f[axis]) / voxel_size) + 1)
        for axis in range(3)
    )
    out_vertices, out_faces = od.levelset.signed_distance_level_set(
        vertices,
        faces,
        offset,
        (n_x, n_y, n_z),
        bounds=(grid_lower, grid_upper),
        sign_mode=sign_mode,
        edge_margin=kernel_levelset.lattice_edge_margin(voxel_size),
    )
    # The margin keeps every vertex off the lattice nodes. Without it a node landing on the level
    # set (a unit cube on a 0.05 grid puts whole planes of nodes on its faces) leaves slivers the
    # cleanup's degenerate-face filter deletes, and deleting them opens the surface, since their
    # neighbours do not share their vertices. Hole filling is off (``crit_hole_length=0``): a level
    # set of a signed field is already closed, so any hole here would be a symptom worth surfacing
    # rather than patching over.
    return _clean_reconstruction(out_vertices, out_faces, 0.0)


def _igl_offset_lattice(
    lower: wp.vec3, upper: wp.vec3, offset: float, voxel_size: float
) -> tuple[tuple[int, int, int], tuple[wp.vec3d, wp.vec3d]]:
    """
    ``igl::voxel_grid(V, offset, s, 1)``'s node counts and corner nodes, with ``s`` from a spacing.

    ``s = round(longest_extent / voxel_size)`` nodes along the longest axis of the vertex box,
    which is ``igl.offset_surface``'s ``s`` for that spacing. The box grows by ``offset``; its
    longest axis takes ``s - 2`` nodes and every other ``ceil`` of its share, one node of padding
    is added at each end, and the lattice, scaled by the axis that needs the widest spacing, is
    centred on the box. Host arithmetic in ``float64``, as igl forms it, and the corners returned
    at that precision, so the level set is sampled and interpolated in ``float64`` as igl's is.
    """
    low = [component - offset for component in odt.vec3_floats(lower)]
    high = [component + offset for component in odt.vec3_floats(upper)]
    extents = [high[axis] - low[axis] for axis in range(3)]
    longest = max(range(3), key=lambda axis: (extents[axis], -axis))
    nodes = round(
        max(odt.vec3_floats(upper)[a] - odt.vec3_floats(lower)[a] for a in range(3)) / voxel_size
    )
    if nodes < 4:
        raise ValueError(
            f"method='igl' needs at least 4 nodes along the longest axis, got {nodes}; "
            "pass a smaller voxel_size"
        )
    inner = nodes - 2
    side = [
        inner if axis == longest else math.ceil(inner * extents[axis] / extents[longest])
        for axis in range(3)
    ]
    side = [count + 2 for count in side]
    stretch = [extents[axis] / (1.0 - 2.0 / (side[axis] - 1.0)) for axis in range(3)]
    widest = max(range(3), key=lambda axis: (stretch[axis], -axis))
    span = [stretch[widest] * (side[axis] - 1.0) / (side[widest] - 1.0) for axis in range(3)]
    centre = [0.5 * (low[axis] + high[axis]) for axis in range(3)]
    grid_lower = wp.vec3d(*(centre[axis] - 0.5 * span[axis] for axis in range(3)))
    grid_upper = wp.vec3d(*(centre[axis] + 0.5 * span[axis] for axis in range(3)))
    return (side[0], side[1], side[2]), (grid_lower, grid_upper)


def _voxel_centred_lattice(
    lower: wp.vec3, upper: wp.vec3, offset: float, voxel_size: float
) -> tuple[tuple[int, int, int], tuple[wp.vec3, wp.vec3]]:
    """
    ``resample_uniform(method="meshlib")``'s lattice: its sample counts and corner samples.

    The vertex box grown by ``|offset|``, the origin two voxels below it, and
    ``int((max + 2 v - origin) / v) + 1`` voxels an axis; a sample sits at each voxel's centre,
    ``origin + (i + 0.5) v``. Every step in ``float32``, as the reference forms it.
    """
    v = np.float32(voxel_size)
    grown = np.float32(abs(offset))
    box_min = np.asarray(odt.vec3_floats(lower), dtype=np.float32) - grown
    box_max = np.asarray(odt.vec3_floats(upper), dtype=np.float32) + grown
    origin = box_min - np.float32(2.0) * v
    counts = ((box_max + np.float32(2.0) * v - origin) / v).astype(np.int32) + 1
    first = origin + np.float32(0.5) * v
    last = origin + (counts.astype(np.float32) - np.float32(0.5)) * v
    shape = (int(counts[0]), int(counts[1]), int(counts[2]))
    return shape, (wp.vec3(*first.tolist()), wp.vec3(*last.tolist()))


def _meshlab_resample(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    lower: wp.vec3,
    upper: wp.vec3,
    offset: float,
    voxel_size: float,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    ``resample_uniform(method="meshlab")``: MeshLab's field on MeshLab's lattice, marched by MC33.

    The field is ``kernels/reconstruction.meshlab_signed_distance`` less ``offset``, signed by the
    angle-weighted vertex normals near a face's rim; a node with no face within
    ``3.5 * voxel_size + |offset|`` has none, and no cell touching it is triangulated.
    """
    shape, origin, spacing, reach, level = _meshlab_lattice(lower, upper, offset, voxel_size)
    n_nodes = shape[0] * shape[1] * shape[2]
    # The kernels index nodes, and the scan counts vertices and triangles, in ``int32``.
    if n_nodes > INT32_MAX:
        raise ValueError(f"the lattice has {n_nodes} nodes, past the int32 limit of {INT32_MAX}")
    device = vertices.device
    n_vertices = vertices.size
    vertex_faces, offsets = od.adjacency.vertex_face_adjacency(faces, n_vertices=n_vertices)
    n_faces = faces.size // 3
    face_terms = _launch.empty((n_faces, 6), dtype=wp.float64, device=device)
    _launch.launch(
        kernel_reconstruction.corner_angle_face_terms,
        dim=n_faces,
        inputs=[vertices, faces],
        outputs=[face_terms],
        device=device,
    )
    normals = _launch.empty(n_vertices, dtype=wp.vec3d, device=device)
    _launch.launch(
        kernel_reconstruction.corner_angle_weighted_normals,
        dim=n_vertices,
        inputs=[faces, vertex_faces, offsets, face_terms],
        outputs=[normals],
        device=device,
    )
    del face_terms
    mesh = wp.Mesh(points=vertices, indices=faces)
    field = odt.empty_3d(shape, wp.float64, device=device)
    lattice_lower = wp.vec3d(*origin)
    _launch.launch(
        kernel_reconstruction.meshlab_signed_distance,
        dim=shape,
        inputs=[mesh.id, normals, lattice_lower, wp.vec3d(*spacing), reach, level],
        outputs=[field],
        device=device,
    )
    last = tuple(origin[axis] + (shape[axis] - 1) * spacing[axis] for axis in range(3))
    return od.levelset.marching_cubes(
        field, bounds=(lattice_lower, wp.vec3d(*last)), method="lewiner"
    )


def _meshlab_lattice(
    lower: wp.vec3, upper: wp.vec3, offset: float, voxel_size: float
) -> tuple[
    tuple[int, int, int], tuple[float, float, float], tuple[float, float, float], float, float
]:
    """
    MeshLab's resampling lattice: node counts, first node, spacing, search reach and level.

    The cell size and offset are rounded to ``float32`` as MeshLab stores them. The vertex box
    grows by a tenth of its diagonal plus ``|offset|`` a side; ``n`` cells, rounded to the nearest
    per axis, are shared out in proportion to the box's sides (each rounded down, at least one),
    so the spacing is the side over its count and differs slightly per axis. The search reach is
    ``3.5`` cells plus ``|offset|`` in ``float32``, the level ``-offset``. Host arithmetic in
    ``float64`` otherwise.
    """
    cell = float(np.float32(voxel_size))
    shift = float(np.float32(offset))
    low, high = odt.vec3_floats(lower), odt.vec3_floats(upper)
    extent = [high[axis] - low[axis] for axis in range(3)]
    pad = math.sqrt(extent[0] * extent[0] + extent[1] * extent[1] + extent[2] * extent[2]) / 10.0
    pad += abs(shift)
    origin = [low[axis] - pad for axis in range(3)]
    size = [(high[axis] + pad) - origin[axis] for axis in range(3)]
    cells = 1
    for side in size:
        cells *= int(side / cell + 0.5)
    tolerance = math.sqrt(size[0] * size[0] + size[1] * size[1] + size[2] * size[2]) * 1e-4
    counts = [1, 1, 1]
    # The padding makes every side at least a fifth of the diagonal, so only a box of one point
    # and no offset is flat; MeshLab's two-dimensional and one-dimensional shares are not reached.
    if min(size) > tolerance:
        scale = (max(cells, 1) / (size[0] * size[1] * size[2])) ** (1.0 / 3.0)
        counts = [max(int(side * scale), 1) for side in size]
    spacing = (size[0] / counts[0], size[1] / counts[1], size[2] / counts[2])
    reach = float(np.float32(np.float32(cell * 3.5) + np.float32(abs(shift))))
    shape = (counts[0] + 1, counts[1] + 1, counts[2] + 1)
    return shape, (origin[0], origin[1], origin[2]), spacing, reach, -shift


def ball_pivoting(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3] | None = None,
    *,
    radius: float = 0.0,
    clustering: float = 0.2,
    crease_angle: float = math.pi / 2.0,
    max_waves: int = 0,
    crit_hole_length: float = 0.0,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """

    Ball-pivoting surface reconstruction from an oriented point cloud (interpolating).

    GPU-native, wave-parallel port of the ball-pivoting algorithm (PyMeshLab's
    ``generate_surface_reconstruction_ball_pivoting``, ``open3d``'s
    ``create_from_point_cloud_ball_pivoting``, vcglib BPA). A ball of the given ``radius`` is rolled
    over the oriented points; wherever it rests on three points without containing another point it
    forms a triangle, and it then pivots around each boundary edge of the growing front to add the
    next triangle. The output mesh **interpolates** the input points (its vertices are a subset of
    ``points``), unlike the implicit
    [`screened_poisson`][ordito.reconstruction.screened_poisson].

    The advancing front is a **persistent** device-side structure — an edge hash table plus a
    compacted list of its boundary edges, mutated in place as triangles commit. Each wave pivots
    every live front edge independently through a hash-grid ball query and commits a conflict-free
    independent set via a two-phase vertex claim. Manifoldness is protected by an interior-edge
    guard (an edge already shared by two triangles never gains a third). Every triangle is wound so
    its normal agrees with the point normals: a seed triangle by its vertices' normals, every later
    one consistently with the triangle it pivots from. The result is passed through the standard
    cleanup tail (deduplicate, drop degenerate / non-manifold faces, optionally fill small holes),
    which keeps that winding.


    Parameters
    ----------
    points
        ``(n,)`` point positions on the target device (``n >= 3``).
    normals
        ``(n,)`` oriented unit normals. When ``None``, they are estimated by PCA oriented
        outward from the centroid ([`estimate_normals`][ordito.points.estimate_normals]; valid for
        star-shaped clouds only).
    radius
        Ball radius. When ``<= 0``, it is auto-guessed as ``1.5 x`` the mean nearest-neighbour
        spacing, summed in a fixed order so that the guess repeats from call to call.
    clustering
        Candidate points closer than ``clustering * radius`` to an edge endpoint are rejected
        (vcglib clustering, as a fraction of ``radius``).
    crease_angle
        Maximum dihedral angle (radians) between a new triangle and the one it pivots from; larger
        folds are rejected. Use ``>= pi`` to disable the crease guard.
    max_waves
        Maximum number of parallel waves, where each wave either pivots the current front or seeds
        orphan triangles. ``0`` picks a generous safety cap from the point count.
    crit_hole_length
        Boundary loops with perimeter at most this value are filled at the end. ``0`` disables hole
        filling; a negative value defaults to ``0.1 x`` the bounding-box diagonal.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(m,)`` referenced input points, compacted from index zero, on ``points.device``,
        ``m <= n``.
    faces : wp.array[wp.int32]
        ``(3 * n_faces,)`` flat triangle index buffer, wound consistently with ``normals`` (outward
        when they point outward).

    Raises
    ------
    ValueError
        If fewer than 3 points are given.
    RuntimeError
        If ``points`` and ``normals`` are not all on one device.

    See Also
    --------
    [`screened_poisson`][ordito.reconstruction.screened_poisson]
    [`triangulate_point_cloud`][ordito.reconstruction.triangulate_point_cloud]
    [`estimate_normals`][ordito.points.estimate_normals]

    Notes
    -----
    A single radius is used (the classic multi-radius schedule is a documented follow-up), and the
    triangle budget grows on demand rather than raising.

    The triangulation is **reproducible at an explicit ``radius``**: repeated runs on one device and
    build return the same set of triangles, because a wave resolves competing proposals by a key
    packed from their own vertices and the wave counter rather than by the order they reached an
    atomic counter -- device state the loop advances deterministically, so the ordering varies
    between waves (which keeps a front edge from being starved by a globally fixed key) without
    varying between runs; the default ``radius <= 0`` guesses its radius with a fixed-order sum, so
    it is covered too. The faces' *row order* follows the
    [`deterministic`][ordito.config.deterministic] setting: with it on, each face starts at its
    smallest corner and the rows come in lexicographic order, so repeated runs return the same
    buffers; with it off, rows come in the order the waves append them, which can change from one
    call to the next.

    Results are not comparable across devices, where floating-point contraction differs.

    A point closer to a ball's sphere than single precision can resolve is placed in double
    precision, and a ball resting on four or more points at once -- the corners of every cell of a
    regular grid -- is resolved by a fixed rule on the points' indices rather than by rounding. So
    four points sampled co-circular, exactly or nearly, get exactly one triangulation, consistently
    wound, on every device.

    The result is **interpolating and edge-manifold**, and on a densely, uniformly sampled closed
    surface it is watertight in practice: a subdivided icosphere reconstructs to exactly ``2 v - 4``
    faces with no boundary edge at all. Watertightness is not *guaranteed* -- the wave-parallel
    front has no per-vertex fan structure to align colliding sheets with, so pathological sampling
    can still leave a seam. Regions sampled too sparsely for the ball to rest are left as holes by
    construction (widen ``radius`` or set ``crit_hole_length``); for an implicit surface that is
    watertight by construction use [`screened_poisson`][ordito.reconstruction.screened_poisson].

    Examples
    --------
    A ball a little wider than the spacing of a sphere's vertices rolls over all of them:

    ```python
    import numpy as np

    import ordito as od

    points, _ = od.creation.icosphere(subdivisions=3)
    vertices, faces = od.reconstruction.ball_pivoting(points, points, radius=0.15)
    print(od.validation.is_watertight(vertices, faces))  # True
    labels = od.adjacency.face_connected_component_labels(faces).numpy()
    print(np.unique(labels).shape[0])  # 1
    ```
    """
    require_same_device(points=points, normals=normals)
    device = points.device
    n = points.size
    if n < 3:
        return _launch.clone(points), _launch.empty(0, dtype=wp.int32, device=device)

    # Nearest-neighbour table drives both the radius auto-guess and (if needed) normal estimation.
    neighbor_idx, neighbor_dist = od.neighbors.query_nearest(points, points, k=7)
    if radius <= 0.0:
        # The mean spacing: the mean of the table's strictly positive finite distances, since a
        # zero per self-match and an ``inf`` per unfilled slot belong in no mean spacing. The whole
        # table, not columns ``1:``: the self-distance in slot 0 is exactly zero and the
        # positive-finite filter drops it, so flattening costs nothing and keeps the reduction on
        # the device -- a column slice would be strided and could not be flattened at all. The sum
        # and the count fold in one pass into one buffer, rather than reading the table back.
        distances = neighbor_dist.flatten()
        blocks = kernel_reduce.blocks_1d(distances.size)
        sum_and_count, stride = _launch.block_partials(blocks, 2, wp.float64, device)
        _launch.launch_tiled(
            kernel_reconstruction.positive_finite_sum_and_count,
            dim=[blocks],
            inputs=[distances, stride, sum_and_count],
            block_dim=TILE_1D,
            device=device,
        )
        # Read back: the mean spacing sets the ball radius, a host parameter.
        total, filled = (float(x) for x in read_values(sum_and_count, 0, 2))
        radius = 1.5 * (total / filled if filled != 0.0 else 1.0)
    if normals is None:
        normals = od.points.estimate_normals(points, neighbor_idx, orientation="centroid")

    # Cell width equal to the ball radius, not to the ``2 * radius`` neighbourhood the pivot
    # searches: the inner empty-ball test is by far the most frequent query, and a cell twice its
    # radius makes it enumerate roughly 8x the points it needs. Going finer than this loses more to
    # cell-probe overhead than it saves in point tests.
    grid = od.neighbors.hashgrid_from_points(points, radius)
    # The pivot search walks this cooperatively (one warp an edge); the empty-ball test inside
    # it stays on the hash grid, which is the better structure for a *serial* per-lane query.
    bvh = od.neighbors.bvh_from_points(points)
    crease_cos = math.cos(crease_angle) if crease_angle < math.pi else -1.0

    cloud, budget = _bpa_state(
        points, normals, grid, bvh, radius, clustering, crease_cos, 4 * n + 16
    )
    count, budget = _bpa_run(cloud, budget, max_waves if max_waves > 0 else 16 * n)
    # A prefix view, not a copy: nothing writes the face buffer after the run, and the cleanup
    # below returns faces of its own, so the view never reaches the caller.
    faces = (
        odt.as_dense(budget.all_faces[: count * 3])
        if count > 0
        else _launch.empty(0, dtype=wp.int32, device=device)
    )
    if is_deterministic() and count > 0:
        # The waves append faces at an atomic cursor, so their rows come in arrival order; under
        # the deterministic setting one sort puts them in canonical order (each rotated to start
        # at its smallest corner, winding kept), which the cleanup below preserves.
        faces = od.equality.canonical_faces(faces, n_vertices=n)
    # Orientation is not re-derived (``orient=False``): every triangle is already wound from the
    # normals, and ``make_normals_outward`` would rewind an inward-normal cloud's mesh outward.
    return _clean_reconstruction(points, faces, crit_hole_length, orient=False)


class _BpaCloud(NamedTuple):
    """
    A ball-pivoting run's parameters and cloud-sized buffers, allocated once and mutated in place.

    The wave loop does no allocation and no host synchronisation, which is what keeps it cheap.
    What scales with the triangle budget is a ``_BpaBudget``, which only ``_bpa_grow`` replaces.
    """

    points: wp.array[wp.vec3]
    normals: wp.array[wp.vec3]
    grid: wp.HashGrid
    bvh: wp.Bvh
    radius: wp.float32
    clustering: wp.float32
    crease_cos: wp.float32
    device: wp.DeviceLike
    n: int
    key_base: wp.uint64
    boundary_degree: wp.array[wp.int32]
    seed_failed_wave: wp.array[wp.int32]
    counters: wp.array[wp.int32]
    overfull: wp.array[wp.int32]
    point_used: wp.array[wp.bool]
    seed_blocker: wp.array[wp.int32]
    seed_stamps: odt.ArrayNdInt32
    owner: wp.array[wp.uint64]
    # What a seeding wave looks at: the first ``n_seed_points`` of ``seed_points``, or of all
    # points while it is empty; none while the queued waves only pivot (``_bpa_run``).
    # ``hold_seeding`` stops the loop before a wave that would seed.
    seed_points: wp.array[wp.int32]
    n_seed_points: int
    hold_seeding: int


class _BpaBudget(NamedTuple):
    """
    Every ball-pivoting buffer that scales with the triangle budget ``max_faces``.

    ``front_in`` holds the live front; a wave reads it and writes ``front_out``, and the host swaps
    the pair after each wave (``_bpa_swap_fronts``).
    """

    max_faces: int
    edge_mask: wp.int32
    edge_key: wp.array[wp.uint64]
    edge_count: wp.array[wp.int32]
    edge_state: wp.array[wp.int32]
    all_faces: wp.array[wp.int32]
    edge_opp: wp.array[wp.int32]
    edge_cand: wp.array[wp.int32]
    front_in: wp.array[wp.int32]
    front_out: wp.array[wp.int32]
    tri_a: wp.array[wp.int32]
    tri_b: wp.array[wp.int32]
    tri_c: wp.array[wp.int32]
    front_capacity: int
    front_grid: int
    claim_grid: int
    # The ``BpaEdgeTable`` view of the edge arrays.
    edge_table: object


def _bpa_state(
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    grid: wp.HashGrid,
    bvh: wp.Bvh,
    radius: float,
    clustering: float,
    crease_cos: float,
    max_faces: int,
) -> tuple[_BpaCloud, _BpaBudget]:
    """Allocate the persistent state for a cloud of ``points`` and a triangle budget."""
    device = points.device
    n = points.size
    key_base = wp.uint64(n)

    # One zeroed allocation holds the counters and, after them, the node bitset of the point
    # BVH's leaves too large for ``pivot_front_edges``' cooperative walk
    # (``kernel_bpa.mark_overfull_point_leaves``); a binary tree over ``n`` points has fewer
    # than ``2 * n`` nodes. ``counters`` is a prefix view, so its readbacks stay small.
    #
    # The bitset is filled only where a block runs more than one lane
    # (``prefers_tiled_reduction``: CUDA, or the CPU under ``wp.config.enable_cpu_blocks``).
    # On the plain cpu device the cooperative walk is a serial query with no result buffer to
    # overrun, so the bitset stays zero there and every pivot search takes the builtin.
    n_nodes = 2 * n
    # ``boundary_degree`` and ``seed_failed_wave`` are zeroed too, and ride in the same
    # allocation. ``seed_failed_wave`` persists across every seeding wave for the run's whole
    # lifetime -- see ``kernel_bpa.seed_triangles`` for why a point that once exhausted its
    # candidates without seeding can never succeed later (its candidate set only shrinks),
    # which is what makes never resetting it safe.
    state_words, boundary_degree, seed_failed_wave = _launch.carve(
        wp.int32, [kernel_bpa.BPA_COUNTERS + (n_nodes + 31) // 32, n, n], device, zeroed=True
    )
    counters = odt.as_dense(state_words[: kernel_bpa.BPA_COUNTERS])
    overfull = odt.as_dense(state_words[kernel_bpa.BPA_COUNTERS :])
    if prefers_tiled_reduction(device):
        _launch.launch(
            kernel_bpa.mark_overfull_point_leaves,
            dim=n_nodes,
            inputs=[bvh.id, overfull],
            device=device,
        )
    _launch.fill_(counters[kernel_bpa.CNT_SEEDING : kernel_bpa.CNT_SEEDING + 1], 1)
    point_used = _launch.zeros(n, dtype=wp.bool, device=device)
    # The orphan each point last deferred to, or whether it can ever seed; see the same kernel.
    seed_blocker = _launch.full(n, int(kernel_bpa.SEED_UNKNOWN), dtype=wp.int32, device=device)
    # ``uint64`` because the per-wave vertex claim is a ``wp.atomic_min`` over a *packed vertex
    # pair* rather than over a proposal index — see ``kernel_bpa.proposal_key``, which is what
    # makes a run reproducible. Doubling one n-sized buffer is the whole memory cost.
    owner = _launch.empty(n, dtype=wp.uint64, device=device)
    # The last wave a point became used in, a region of the hash grid at a time
    # (``kernel_bpa.stamp_seed_region``).
    regions = grid.resolution // int(kernel_bpa.SEED_REGION_CELLS)  # pyright: ignore[reportAttributeAccessIssue]
    seed_stamps = _launch.zeros((regions,) * 3, dtype=wp.int32, device=device)
    cloud = _BpaCloud(
        points,
        normals,
        grid,
        bvh,
        wp.float32(radius),
        wp.float32(clustering),
        wp.float32(crease_cos),
        device,
        n,
        key_base,
        boundary_degree,
        seed_failed_wave,
        counters,
        overfull,
        point_used,
        seed_blocker,
        seed_stamps,
        owner,
        _launch.empty(0, dtype=wp.int32, device=device),
        n,
        1,
    )
    return cloud, _bpa_budget(cloud, max_faces)


# Floor on the launch width of the grid-strided wave kernels (``_bpa_grid``), for fronts too small
# to fill the device on their own.
_BPA_MIN_GRID = 1 << 12


# Waves queued between host synchronisations. The wave loop is device-driven — ``end_wave`` keeps
# the seeding flag, the progress test and the continue flag in ``counters`` — so the host only ever
# needs to look in order to *stop*, and it can queue a batch and let the device run ahead. A wave
# that runs after the flag clears costs four or five no-op launches, which is far less than a sync.
#
# ``wp.capture_while`` is not used here: its conditional-graph per-iteration overhead is larger
# than the sync it would replace, because a batch already amortises the sync over eight waves.
_BPA_WAVES_PER_BATCH = 8

# Host round-trips beyond the batching are only taken to grow the budget (doubling, so
# logarithmically many) or to compact a front that ``pivot_front_edges`` left sparse (which needs
# the front to have grown 4x against its live count, so also rare).
_BPA_MAX_BATCHES = 1 << 16


def _bpa_run(cloud: _BpaCloud, budget: _BpaBudget, max_waves: int) -> tuple[int, _BpaBudget]:
    """
    Drive the wave loop until the front and the orphan set are both exhausted.

    Return the face count, off the last batch's counter readback, and the budget the faces are in
    (a grown one when the run outgrew ``budget``).

    The host is woken once per batch, and only acts when the device asks it to — to grow the
    triangle budget, to compact a sparse front, or to stop.

    The invariant every batch boundary restores is that **``front_in`` holds the live front**: a
    wave reads ``front_in`` and writes ``front_out``, so one host swap per wave hands the result to
    the next one. The batch is queued blind, though, and the device may stop partway through it —
    every wave kernel opens with ``if counters[CNT_CONTINUE] == 0: return`` — so the trailing waves
    of a batch write nothing while the loop below swaps for them regardless. An odd number of those
    leaves the pair exchanged, and ``_bpa_compact`` then reads the buffer the *previous* wave wrote
    (in the first batch, one that ``wp.empty`` never wrote at all). ``CNT_WAVE`` counts only the
    waves that ran, and the batch's counter readback is already paid for, so the correction is a
    parity test on a number the host is holding.

    Only the run's first wave looks at every point for a seed. The waves after it pivot, with no
    seeding launch, until the front is exhausted (``hold_seeding`` stops the loop there); the host
    then lists the points that may still seed, a few percent of a scan, and every later wave
    launches both.
    """
    counters_d = cloud.counters
    _launch.fill_(counters_d[kernel_bpa.CNT_CONTINUE : kernel_bpa.CNT_CONTINUE + 1], 1)
    waves_run = 0
    # A batch that follows one the device kept going through starts from the reset its last
    # ``end_wave`` did, so only the first batch and one resuming a loop the host stopped open with
    # ``begin_wave``.
    resumed = True
    # The CPU device runs a launch's threads one after another, so a batch is one launch there.
    serial = wp.get_device(cloud.device).is_cpu
    for _ in range(_BPA_MAX_BATCHES):
        if serial:
            _bpa_waves_serial(cloud, budget, max_waves, begin=resumed)
        for wave in range(_BPA_WAVES_PER_BATCH):
            if not serial:
                _bpa_wave(cloud, budget, max_waves, begin=resumed and wave == 0)
            budget = _bpa_swap_fronts(budget)
            if cloud.hold_seeding:
                cloud = cloud._replace(n_seed_points=0)
        resumed = False
        counters = read_array(counters_d)
        no_op_waves = _BPA_WAVES_PER_BATCH - (int(counters[kernel_bpa.CNT_WAVE]) - waves_run)
        waves_run = int(counters[kernel_bpa.CNT_WAVE])
        if no_op_waves % 2:
            budget = _bpa_swap_fronts(budget)
        grid = _bpa_grid(int(counters[kernel_bpa.CNT_FRONT]), cloud.n)
        budget = budget._replace(front_grid=grid, claim_grid=grid)
        if counters[kernel_bpa.CNT_CONTINUE]:
            continue
        if counters[kernel_bpa.CNT_DONE] or counters[kernel_bpa.CNT_WAVE] >= max_waves:
            return int(counters[kernel_bpa.CNT_FACE]), budget
        if counters[kernel_bpa.CNT_SEEDING] and cloud.hold_seeding:
            cloud = _bpa_list_seed_points(cloud)
            if not cloud.n_seed_points:
                # A seeding wave with no point to seed from commits nothing and ends the run.
                return int(counters[kernel_bpa.CNT_FACE]), budget
        if counters[kernel_bpa.CNT_GROW]:
            budget = _bpa_grow(cloud, budget)
        elif counters[kernel_bpa.CNT_NEXT_FRONT] > 4 * counters[kernel_bpa.CNT_LIVE] + 1024:
            # The compaction test of ``end_wave``; a loop held for seeding alone fails it.
            budget = _bpa_compact(cloud, budget)
        _launch.fill_(counters_d[kernel_bpa.CNT_CONTINUE : kernel_bpa.CNT_CONTINUE + 1], 1)
        resumed = True
    # Out of batches: the counters have moved since the last read.
    return int(read_scalar(counters_d, kernel_bpa.CNT_FACE)), budget


def _bpa_list_seed_points(cloud: _BpaCloud) -> _BpaCloud:
    """Return the cloud with its open seed points listed, for waves that seed as well as pivot."""
    seed_points = _launch.empty(cloud.n, dtype=wp.int32, device=cloud.device)
    _launch.launch(
        kernel_bpa.list_seed_points,
        dim=cloud.n,
        inputs=[cloud.point_used, cloud.seed_blocker, cloud.counters],
        outputs=[seed_points],
        device=cloud.device,
    )
    # Read back: the count is the seeding launch's width.
    n_seed_points = int(read_scalar(cloud.counters, kernel_bpa.CNT_SEED_POINTS))
    return cloud._replace(seed_points=seed_points, n_seed_points=n_seed_points, hold_seeding=0)


def _bpa_waves_serial(cloud: _BpaCloud, budget: _BpaBudget, max_waves: int, *, begin: bool) -> None:
    """
    Queue a batch of ``_BPA_WAVES_PER_BATCH`` waves on the CPU device as one launch.

    That device runs a launch's threads and blocks one after another, so the five launches a wave
    buy no parallelism there: ``waves_serial`` runs each wave's kernels' bodies in launch order,
    alternating the front buffers as the host's per-wave swap does.
    """
    _launch.launch_tiled(
        kernel_bpa.waves_serial,
        dim=[1],
        inputs=[
            _BPA_WAVES_PER_BATCH,
            1 if begin else 0,
            cloud.seed_points,
            cloud.n_seed_points,
            cloud.hold_seeding,
            budget.front_grid,
            budget.claim_grid,
            max_waves,
            budget.max_faces,
            cloud.points,
            cloud.normals,
            cloud.seed_failed_wave,
            cloud.seed_blocker,
            cloud.seed_stamps,
            cloud.grid.id,
            cloud.bvh.id,
            cloud.overfull,
            cloud.radius,
            cloud.clustering,
            cloud.crease_cos,
            wp.int32(budget.front_capacity),
            cloud.point_used,
            cloud.boundary_degree,
            cloud.counters,
            budget.edge_table,
            cloud.owner,
            budget.front_in,
            budget.front_out,
            budget.tri_a,
            budget.tri_b,
            budget.tri_c,
        ],
        outputs=[budget.all_faces],
        block_dim=1,
        device=cloud.device,
    )


def _bpa_wave(cloud: _BpaCloud, budget: _BpaBudget, max_waves: int, *, begin: bool) -> None:
    """
    Queue one wave: seed or pivot, claim, commit, advance. No allocations, no readbacks.

    ``begin`` opens a batch with the counter reset; otherwise the previous wave's ``end_wave``
    has done it already.
    """
    device = cloud.device
    if begin:
        _launch.launch(kernel_bpa.begin_wave, dim=1, inputs=[cloud.counters], device=device)
    if cloud.n_seed_points:
        seed_blocks = _bpa_seed_blocks(cloud.n_seed_points)
        _launch.launch_tiled(
            kernel_bpa.seed_triangles,
            dim=[seed_blocks],
            block_dim=kernel_bpa.BPA_SEED_BLOCK,
            inputs=[
                seed_blocks,
                cloud.seed_points,
                cloud.n_seed_points,
                cloud.points,
                cloud.normals,
                cloud.point_used,
                cloud.seed_failed_wave,
                cloud.seed_blocker,
                cloud.seed_stamps,
                cloud.grid.id,
                cloud.radius,
                cloud.clustering,
                wp.int32(budget.front_capacity),
                cloud.counters,
                cloud.owner,
                budget.tri_a,
                budget.tri_b,
                budget.tri_c,
            ],
            device=device,
        )
    _launch.launch_tiled(
        kernel_bpa.pivot_front_edges,
        dim=[budget.front_grid],
        block_dim=kernel_bpa.BPA_PIVOT_BLOCK,
        inputs=[
            cloud.points,
            cloud.normals,
            cloud.grid.id,
            cloud.bvh.id,
            cloud.overfull,
            cloud.radius,
            cloud.clustering,
            cloud.crease_cos,
            cloud.point_used,
            cloud.boundary_degree,
            budget.front_in,
            budget.front_grid,
            wp.int32(budget.front_capacity),
            cloud.counters,
            budget.edge_table,
            cloud.owner,
            budget.front_out,
            budget.tri_a,
            budget.tri_b,
            budget.tri_c,
        ],
        device=device,
    )
    _launch.launch(
        kernel_bpa.claim_triangle_vertices,
        dim=budget.claim_grid,
        inputs=[
            budget.tri_a,
            budget.tri_b,
            budget.tri_c,
            budget.claim_grid,
            wp.int32(budget.front_capacity),
            cloud.counters,
            cloud.owner,
        ],
        device=device,
    )
    _launch.launch(
        kernel_bpa.commit_triangles,
        dim=budget.claim_grid,
        inputs=[
            budget.tri_a,
            budget.tri_b,
            budget.tri_c,
            cloud.owner,
            wp.int32(budget.max_faces),
            budget.claim_grid,
            cloud.point_used,
            cloud.boundary_degree,
            wp.int32(budget.front_capacity),
            cloud.counters,
            budget.edge_table,
            cloud.points,
            cloud.grid.id,
            cloud.seed_stamps,
            budget.front_out,
            budget.all_faces,
        ],
        device=device,
    )
    _launch.launch(
        kernel_bpa.end_wave,
        dim=1,
        inputs=[wp.int32(max_waves), wp.int32(cloud.hold_seeding), cloud.counters],
        device=device,
    )


def _bpa_seed_blocks(n_points: int) -> int:
    """Return the blocks of a seeding launch over ``n_points``: a block a point up to the floor."""
    packed = (n_points + kernel_bpa.BPA_SEED_BLOCK - 1) // kernel_bpa.BPA_SEED_BLOCK
    return max(packed, min(n_points, _BPA_MIN_GRID))


def _bpa_swap_fronts(budget: _BpaBudget) -> _BpaBudget:
    """Hand the front a wave wrote (``front_out``) to the next wave as ``front_in``."""
    return budget._replace(front_in=budget.front_out, front_out=budget.front_in)


def _bpa_grow(cloud: _BpaCloud, budget: _BpaBudget) -> _BpaBudget:
    """
    Return the budget doubled, preserving the run in progress.

    Slot indices move when the edge table is rehashed, so the front list is rebuilt from the
    new table rather than remapped.
    """
    device, counters_d = cloud.device, cloud.counters
    old_capacity = budget.edge_key.size
    old_count = min(int(read_scalar(counters_d, kernel_bpa.CNT_FACE)), budget.max_faces)

    grown = _bpa_budget(cloud, 2 * budget.max_faces)
    if old_count > 0:
        # The guard is the API's, not the algorithm's: ``wp.copy`` reads ``count=0`` as "copy
        # the entire source" for backwards compatibility, so a budget grown before the first
        # triangle commits would copy the whole stale buffer instead of nothing. In bounds
        # (the destination is twice the size) and unreachable today, since the initial budget
        # is ``4 n + 16`` and a wave proposes at most one triangle per front edge -- but the
        # count is derived from device state, which is exactly the shape that rule is about.
        _launch.copy(grown.all_faces, budget.all_faces, count=old_count * 3)
    _launch.launch(
        kernel_bpa.rehash_edges,
        dim=old_capacity,
        inputs=[
            budget.edge_key,
            budget.edge_count,
            budget.edge_opp,
            budget.edge_state,
            budget.edge_cand,
            grown.edge_mask,
            grown.edge_key,
            grown.edge_count,
            grown.edge_opp,
            grown.edge_state,
            grown.edge_cand,
        ],
        device=device,
    )
    # The over-increment from the losing threads of the overflowing wave never wrote a face.
    counters = read_array(counters_d)
    counters[kernel_bpa.CNT_FACE] = old_count
    counters[kernel_bpa.CNT_NEXT_FRONT] = 0
    counters[kernel_bpa.CNT_GROW] = 0
    counters_d.assign(counters)
    _launch.launch(
        kernel_bpa.collect_front_from_table,
        dim=grown.edge_key.size,
        inputs=[wp.int32(grown.front_capacity), counters_d, grown.edge_table],
        outputs=[grown.front_in],
        device=device,
    )
    _bpa_adopt_next_front(counters_d)
    return grown


def _bpa_compact(cloud: _BpaCloud, budget: _BpaBudget) -> _BpaBudget:
    """Drop closed and retired edges from the front list; return the budget with it in front."""
    counters_d = cloud.counters
    _launch.zero_(counters_d[kernel_bpa.CNT_NEXT_FRONT : kernel_bpa.CNT_NEXT_FRONT + 1])
    _launch.launch(
        kernel_bpa.compact_front,
        dim=budget.front_grid,
        inputs=[
            budget.front_in,
            budget.front_grid,
            wp.int32(budget.front_capacity),
            counters_d,
            budget.edge_table,
            budget.front_out,
        ],
        device=cloud.device,
    )
    budget = _bpa_swap_fronts(budget)
    _bpa_adopt_next_front(counters_d)
    return budget


def _bpa_adopt_next_front(counters: wp.array[wp.int32]) -> None:
    """Make the front count the last pass wrote the live one."""
    _launch.copy(
        counters[kernel_bpa.CNT_FRONT : kernel_bpa.CNT_FRONT + 1],
        counters[kernel_bpa.CNT_NEXT_FRONT : kernel_bpa.CNT_NEXT_FRONT + 1],
    )


def _bpa_budget(cloud: _BpaCloud, max_faces: int) -> _BpaBudget:
    """Allocate everything that scales with the triangle budget."""
    n, device = cloud.n, cloud.device
    # A triangle soup of ``max_faces`` faces has at most ``3 * max_faces`` distinct edges, and
    # the insert probe does not terminate on a full table, so the hash is sized for a load
    # factor of at most 3/4 at that bound; a real run fills about an eighth of it (``dragon``:
    # ~1 M edges in 8.4 M slots), so the probes stay short. The front and the proposal list
    # share a smaller bound, the cloud plus half the budget: a seeding wave proposes at most a
    # triangle a point and a pivot wave one a front edge, so the proposals never outgrow it
    # while the front fits, and a front that would outgrow it raises the same grow request
    # the budget does, after which ``_bpa_grow`` rebuilds it from the table
    # (``kernel_bpa.push_front_edge``).
    capacity = 1 << (4 * max_faces - 1).bit_length()
    front_capacity = min(3 * max_faces + n, n + max_faces // 2)
    edge_mask = wp.int32(capacity - 1)
    # The zeroed tables in one allocation, and the unfilled ones in another.
    edge_key, edge_count, edge_state = _launch.carve_typed(
        ((wp.uint64, capacity), (wp.int32, capacity), (wp.int32, capacity)), device, zeroed=True
    )
    unfilled = [max_faces * 3] + [capacity] * 2 + [front_capacity] * 5
    all_faces, edge_opp, edge_cand, front_in, front_out, tri_a, tri_b, tri_c = _launch.carve(
        wp.int32, unfilled, device
    )
    # Seven of the wave kernels' arguments live in the ``BpaEdgeTable`` view, so binding them
    # once here rather than per launch avoids re-marshalling them across the whole wave loop.
    table = kernel_bpa.BpaEdgeTable()
    table.key = edge_key
    table.count = edge_count
    table.opp = edge_opp
    table.state = edge_state
    table.cand = edge_cand
    table.mask = edge_mask
    table.key_base = cloud.key_base

    # Grid-stride bounds until the first batch's counters are read (``_bpa_grid``): a guess at the
    # first waves' front, an eighth of the points.
    front_grid = _bpa_grid(n // 16, n)
    return _BpaBudget(
        max_faces,
        edge_mask,
        edge_key,
        edge_count,
        edge_state,
        all_faces,
        edge_opp,
        edge_cand,
        front_in,
        front_out,
        tri_a,
        tri_b,
        tri_c,
        front_capacity,
        front_grid,
        front_grid,
        table,
    )


def _bpa_grid(front_size: int, n: int) -> int:
    """
    Return the launch width of the grid-strided wave kernels, for a front of ``front_size`` edges.

    A thread past the front's end still costs its scheduling, and the pivot search runs 32 lanes an
    edge: launched over every point, the idle blocks were two thirds of its time on ``dragon``,
    whose front peaks at 3 % of the points. The kernels stride over their lists, so a front that
    outgrows the width within a batch costs time and never an edge. Twice the last count read,
    rounded up to a power of two so few distinct widths are launched.
    """
    return min(max(_BPA_MIN_GRID, 1 << (2 * front_size).bit_length()), max(_BPA_MIN_GRID, n))


def _clean_reconstruction(
    points: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    crit_hole_length: float,
    *,
    orient: bool = True,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Shared reconstruction cleanup: dedup, drop degenerate/non-manifold, orient, fill small holes.

    Duplicate faces go first, then degenerate ones (which also compacts the vertex set), then faces
    on non-manifold edges so the result is edge-manifold — required before boundary extraction,
    since both hole filling and ``boundary_loops`` assume a manifold boundary. ``crit_hole_length``
    follows the public convention: ``0`` skips hole filling, a negative value means ``0.1 x`` the
    point-cloud bounding-box diagonal. ``orient=False`` keeps the incoming winding for callers
    that already have a trusted orientation.
    """
    if faces.size == 0:
        return _launch.clone(points), faces

    faces, _ = od.repair.resolve_duplicated_faces(faces, n_vertices=points.size)
    # One vertex compaction for both filters, rather than one after each: the faces here are
    # this package's own, so their indices are in range, which the combined filter requires.
    vertices, faces = od.repair.remove_degenerate_and_non_manifold_faces(points, faces)

    if faces.size > 0:
        if orient:
            faces = od.repair.make_normals_outward(vertices, faces)
        if crit_hole_length != 0.0:
            hole_length = crit_hole_length
            if hole_length < 0.0:
                hole_length = 0.1 * od.bounds.enclosing_diagonal(points)
            # The faces are this function's own, so a mesh with nothing to fill keeps them rather
            # than copying them, and their indices are below ``vertices.size`` (compacted above).
            faces = od.holes._fill_small(  # pyright: ignore[reportPrivateUsage]
                vertices, faces, hole_length, n_vertices=vertices.size
            )
    return vertices, faces
