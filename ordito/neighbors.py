"""
Point-set acceleration structures (BVH/HashGrid) and raw neighbor queries.

**The accelerator is a keyword, not a function name.** There are two questions here -- "everything
within ``r``" and "the ``k`` nearest" -- and each is one function:
[`query_ball`][ordito.neighbors.query_ball] (with
[`query_ball_count`][ordito.neighbors.query_ball_count] and
[`query_ball_with_offsets`][ordito.neighbors.query_ball_with_offsets] for the count alone and the
flat CSR form) and [`query_nearest`][ordito.neighbors.query_nearest]. Which broad phase runs is a
[`QueryBackend`][ordito.neighbors.QueryBackend] keyword -- ``"hashgrid"`` or ``"bvh"`` -- or is
inferred from a prebuilt structure passed as ``accelerator``. Both backends are **exact and return
the same answer**; the choice is a cost one, and ``query_nearest``'s docstring carries guidance on
which to pick. The kernel side is one warp-uniform kernel branching on an ``ACCEL_*`` selector.

The BVH-only queries keep the structure in their names, because naming it is informative rather
than redundant there: these index arbitrary **bounds** rather than points, which a hash grid
cannot, and they are broad phase only -- every bound the query region reaches is returned, with no
narrow-phase filter on the primitive's own geometry.
[`query_bvh_ball`][ordito.neighbors.query_bvh_ball] is the ball and
[`query_bvh_box`][ordito.neighbors.query_bvh_box] the per-query box; both return the same flat
``(indices, offsets)`` pair, so neither carries a ``_with_offsets`` suffix -- unlike
``query_ball_with_offsets``, which needs one to separate it from ``query_ball``'s dense form.
**Prefer the ball whenever the predicate is a ball**: it is not merely tighter, its traversal is
substantially cheaper per candidate than the box one (see ``query_bvh_ball``).

Also home to [`geodesic_ball`][ordito.neighbors.geodesic_ball], the surface-aware counterpart to
the spatial ball queries here: it returns the same CSR ``(indices, offsets)`` shape but walks the
mesh edge graph, so it excludes vertices that are close in space yet across a fold of the surface.

[`nearest_neighbor_distance`][ordito.neighbors.nearest_neighbor_distance] is the one derived
quantity rather than a raw query: the per-point distance to the closest other point, which is what a
cloud's scale is normally estimated from.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator
from typing import Any, Literal, cast, overload

import numpy as np
import warp as wp

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    bounds_and_search_order,
    is_scattered,
    offsets_buffer,
    point_runs,
    read_array,
    read_scalar,
    read_values,
    require_same_device,
    robust_curve_order,
    scan_count,
    search_order,
    search_order_and_spread,
    space_filling_order,
    tiled_ball_walk,
    warp_ball_order,
)
from ordito.constants import INT64_MAX, TILE_1D
from ordito.kernels import array as kernel_array
from ordito.kernels import neighbors as kernel_neighbors
from ordito.kernels import reduce as kernel_reduce
from ordito.kernels.algorithms import bfs as kernel_bfs
from ordito.kernels.algorithms import box_runs as kernel_box_runs

# An axis counts towards a point cloud's effective dimension when its extent is at least this
# fraction of the largest one. Below that the cloud is flat (or collinear) along that axis and the
# volume-based density estimate in [`knn_initial_radius`][ordito.neighbors.knn_initial_radius]
# would invert a (near-)zero volume.
_FLAT_AXIS_FRACTION = 1e-6

# Cost of one hash-grid cell probe, expressed in linear-scan point tests. Sets where
# [`query_nearest`][ordito.neighbors.query_nearest] stops widening its cell walk
# under ``backend="hashgrid"``
# and scans exactly instead; see ``_knn_widest_grid_radius``.
_CELL_PROBE_POINTS = 600

# Smallest cloud a ``k > 1`` hash-grid search defers its unfinished self-query rows to the BVH at.
# Below it the scan those rows would otherwise take is short enough that the tree build, the
# second launch and the readback deciding them cost more than they save. Re-probed with the
# size-gated leaf on ``lucy`` vertex subsets (self queries): deferring is 0.82-0.87x at ``k = 7``
# up to 8 k points and 4.1-13.6x from 16 k; at ``k = 64`` 0.77x at 2 k, 1.13-1.81x at 4-16 k.
_KNN_DEFER_MIN_POINTS = 8192
# Fewest queries whose grid k-NN start radius is measured on a sample of them
# (``kernel_neighbors.knn_start_sample``) rather than taken from the estimate. The sample is one
# launch of ``START_SAMPLE_ROWS`` threads, each a serial cell walk, so it costs a row's latency
# (0.1-0.3 ms on bunny and dragon) whatever the query count, and only a long main launch hides it.
# Interleaved A/B, min of two rounds: from 1 M queries (``lucy`` subsets, a uniform cube) it is
# 1.26-3.0x where it moves the start (self queries, 8 spacings off at ``k >= 16``) and at least
# 0.96x where it does not (the cube, queries 1-10 % of the diagonal off); at 437-543 k
# (``dragon``, ``happy_buddha``) 1.04-1.27x on self queries but 0.81-0.93x off the cloud, and at
# 5-100 k 0.74-0.95x.
_KNN_START_SAMPLE_MIN_QUERIES = 1_000_000

# Default hash-grid resolution: ``wp.HashGrid`` folds cell coordinates modulo its bins, so a cloud
# occupying more cells than the table has bins aliases unrelated cells onto one bucket and every
# probe walks their points too. ``_resolve_grid_bins`` sizes the table so ``bins ** 3`` is at least
# ``_GRID_BINS_PER_POINT`` bins a point -- occupied cells never exceed the point count, and at a
# ball radius of a couple of spacings they are about a third of it -- and never below
# ``_GRID_BINS_MIN``, which every cloud up to about a million points keeps. The cost of a table
# too small grows with the cloud; past a few bins per occupied cell it is flat, while a build
# clears both ``int32`` per-bin tables every time, so ``_GRID_BINS_MAX`` caps them at ~450 MB.
# Sources per ``geodesic_ball`` launch: the per-source scratch pools (queue, visited row,
# nearest-fallback pool, a few kilobytes a source) are sized for one chunk. The walk is
# latency-bound, so the chunk is also the launch's thread count, and it is as large as it can be
# before the pools stop fitting in the device's L2 cache.
_GEODESIC_BALL_CHUNK = 1 << 16
# Sources per edge-path ball launch. Each source's scratch (its row, a queue of table slots, and a
# table of vertex and distance pairs twice the row's capacity) is about twice the breadth-first
# walk's, and the walk ran fastest at half ``_GEODESIC_BALL_CHUNK``'s count: against ``1 << 14``,
# 0.85x on a 164 k-vertex sphere and 0.64x on dragon; ``1 << 16`` lost 1.14x on the sphere. With
# rows read four entries a step ``1 << 14`` still loses (1.25x on dragon) and so does ``1 << 16``
# (1.23x), though it wins on a cloud of small balls (0.75x on bunny).
_EDGE_PATH_BALL_LAUNCH = 1 << 15
# Vertices a flat geodesic ball should hold for the walk to go off truncated patches from its first
# chunk (``_CertifiedBalls.expects``; an edge-path ball must fill its row), and the faces sampled to
# tell. The walk at 7 / 8 / 9 / 10 mean edges, whole patches against truncated: ``lucy`` 439 / 617 /
# 1 018 / 2 029 ms against 477 / 613 / 749 / 907, ``dragon`` 30 / 33 / 40 / 52 against 29 / 31 /
# 31 / 32, an ``icosphere(7)`` 3.9 / 5.2 / 6.8 / 10.9 against 4.4 / 5.6 / 7.2 / 8.5.
_TRUNCATED_BALL_FROM_VERTICES = 256
_FULL_BALL_SAMPLES = 1024
# Sources whose rows an edge-path chunk holds: the count the certified pass runs fastest at
# (``_CertifiedBalls``), which needs none of that scratch. On ``lucy`` 1 020 / 870 / 2 080 ms a walk
# at ``1 << 15`` / ``16`` / ``17``: half the device idles, then its pools outgrow the L2 cache.
_EDGE_PATH_BALL_CHUNK = 1 << 16
# Entries the packed ``geodesic_ball`` list can hold: its offsets are ``int32``.
_PACKED_ENTRIES_MAX = 2**31 - 1

_GRID_BINS_MIN = 128
_GRID_BINS_MAX = 384
_GRID_BINS_PER_POINT = 2
_GRID_BINS_STEP = 32

# BVH leaf sizes. A ball query's walk is fastest with one point a leaf at every cloud size, radius
# and query offset measured (1.07-1.35x over four leaves, growing with the radius), while a nearest
# query's optimum grows with the cloud: 8-16 points a leaf at 8 k points, 16-32 at 0.4-1 M, 32-64
# from 4 M (up to 1.59x over four). The gate below stays within 0.97x of the best leaf on every
# k-NN cell measured and within 0.92x on the weighted query, where a fixed 4 fell to 0.63x / 0.73x.
_BALL_LEAF_SIZE = 1
_NEAREST_LEAF_SIZES = ((100_000, 16), (2_000_000, 32))
_NEAREST_LEAF_SIZE_LARGE = 64

# Cloud size from which ``nearest_neighbor_distance`` and ``closest_pair`` take the grid's ``k=2``
# self-query on CUDA rather than one self-excluding descent a point over a one-point-a-leaf tree,
# and ``mutual_nearest`` its two grid searches rather than one two-way descent. Self-query CUDA
# call time descent / grid: 0.83-0.85x at 8 k points, 0.67-0.74x at 36 k, 0.74-0.79x on
# dragon (437 k) and 0.50-0.52x on it scrambled, 0.81-0.88x at 0.5-1 M (happy_buddha, a lucy
# stride), then 1.05-1.08x at 2 M and 1.26x on lucy (14 M), where the tree's build alone is the
# grid's whole call. ``mutual_nearest`` against a jittered copy: 0.67-0.75x up to 36 k points and
# on scrambled dragon, 0.94x on dragon, at par at 1-2 M, 1.16x on lucy. Since the grid answers
# ``k = 1`` a warp at a time (2026-12-30, ``_KNN_SHARED_FROM``) grid / descent of one search is
# 1.1-1.8x below 200 k points, 0.97-1.2x at 0.4-1 M, 0.65x at 2 M and 0.41x on lucy: same gate.
_DESCENT_MAX_POINTS_CUDA = 1 << 20
# The CPU's self-query gate: descent / grid 0.51-0.54x at 8 k points, 0.72-0.78x at 36 k,
# 0.74-0.85x on scrambled dragon, 0.77-0.80x on happy_buddha (543 k), then 1.04-1.10x at 1 M and
# 1.09-1.12x at 2 M. ``mutual_nearest`` keeps the grid on the CPU, whose threads run in turn so
# one two-way launch buys nothing: 0.61x at 8 k points but 1.23x on bunny and 1.31x on scrambled
# dragon.
_SELF_DESCENT_MAX_POINTS_CPU = 3 << 18
# ``query_nearest``'s ``k = 1`` default: the descent below ``_DESCENT_MAX_POINTS_CUDA`` on CUDA
# and below this on the CPU, the grid past them. Jittered queries (a tenth of the spacing), descent
# / grid, CUDA: 0.72-0.74x to 36 k points, par on dragon, 0.66x on it scrambled, 0.94-0.95x at
# 1-2 M; an exact self-match 0.70x on bunny, 0.86x on dragon, par at 543 k, 0.86x at 1 M. CPU:
# 0.68x at 8 k, then 1.25-1.75x from 36 k to 1 M (the grid's one-ring walk is cheap there and the
# CPU gains nothing from the descent's occupancy).
_NEAREST_DESCENT_MAX_POINTS_CPU = 1 << 14
# ``_common.search_order``'s gates for ``query_nearest``'s cell walks and ball searches (every
# path but the ``k = 1`` descent, which keeps the module's), whose test rides on the box's
# readback (``_common.bounds_and_search_order``). CUDA calls new/old, sort included, jittered
# vertices (0.3 of the spacing) at ``k`` 7 and 16 and ``k = 7`` under ``backend="bvh"``: a
# scrambled order 0.67-0.78x at 64 k queries, 0.17-0.57x from 128 k to dragon, happy_buddha and an
# icosphere of 655 k, 0.08-0.24x on lucy (its ``k = 1`` grid 249 -> 19 ms); a scan's own order
# 0.73-0.90x from 2^18 (dragon, happy_buddha, a 384 k stretch of lucy; 0.88-1.03x at 256 k) and
# 0.83-0.97x on lucy, so CUDA orders every query set from there. Between the gates a coherent
# order pays the test alone (1.00-1.04x); below the floor nothing pays (32 k: a scrambled lucy
# stretch 0.8x, a scrambled icosphere of 41 k 1.09x).
_KNN_ORDER_MIN_QUERIES = 1 << 16
_KNN_ORDER_ALWAYS_QUERIES_CUDA = 1 << 18
# Which of three searches an unconfigured ``query_nearest`` takes on CUDA, as ``(k, m)`` pairs, the
# first whose ``k`` is no more than the call's deciding. Up to ``_KNN_RUNS_TO`` queries, or a
# quarter as many as there are points, a warp a query searches a tree of boxes over runs of the
# points (``_nearest_in_runs``), with no grid; from ``_KNN_SHARED_FROM`` the queries are answered a
# warp at a time out of one gathered neighbourhood (``kernel_neighbors.shared_nearest_kernel``);
# between them each query walks the grid's cells. CUDA self queries, ms runs / shared / walk:
#
#     k             2                  8                  30                 64
#     36 k   0.29/0.37/0.30     0.29/0.43/0.39     0.32/0.53/0.93     0.48/0.76/1.86
#     109 k  0.51/0.46/0.41     0.52/0.60/0.58     0.65/0.82/1.56     1.14/1.39/4.29
#     219 k  0.85/0.61/0.58     0.95/0.72/0.90     1.24/1.12/3.53     2.42/2.26/11.6
#     438 k  1.59/0.90/0.75     1.67/1.11/1.02     2.39/1.84/5.05     4.83/4.11/17.2
#     2 M    8.15/2.35/2.91     9.67/3.13/3.73     15.8/7.04/18.4     30.5/16.3/61.2
#
# The shared column predates its rows' sort by key, 0.7-0.9 of it at ``k`` 30 and 64; on a surface
# the runs and the shared pass still meet at about 100 k queries, on a uniform cube at 85 k.
#
# ``k = 1`` takes the point tree's descent past the runs' queries, up to
# ``_DESCENT_MAX_POINTS_CUDA`` points, and the shared pass past them (a fold of its own,
# ``kernel_neighbors.shared_nearest_point``). Jittered queries by the jitter in spacings, call, ms,
# descent / shared: ``lucy`` 0.1 14.5/5.9, 3 17/8.6, 10 25/18, 60 87/56; 2 M points 2.05/1.28,
# 2.6/2.05, 3.8/3.1, 10.4/8.3. Against the walk 0.7x at 2 M, 1.05x at 1 M, 1.4x at 164 k.
# Kept loss: queries about five spacings off a cloud of millions at ``k`` 4-12, where the shared
# pass certifies next to nothing and the runs then answer it all (``lucy``, ``k = 8``, 71 -> 96 ms).
_KNN_RUNS_TO = ((6, 1 << 17), (2, 1 << 16), (1, 1 << 14))
_KNN_SHARED_FROM = ((8, 1 << 17), (2, 3 << 19), (1, 1 << 20))
# Points a query from which neighbouring queries no longer share enough of them, and from which the
# grid over all of them costs more than it saves.
_KNN_POINTS_PER_QUERY = 4
# Rows the shared pass finds in crowded cells, as a share of the queries, from which their order
# along the box's lattice is taken for no order, and the runs sort one of their own.
_KNN_CROWDED_SHARE = 1 / 4
# The shared pass leaves the rows it cannot certify, 5 % of ``lucy``'s at ``k = 30``, to the runs,
# but at the fewest neighbours to the grid's walk while they are this small a share of the queries:
# on ``lucy`` at ``k = 2`` the walk is over before the runs' boxes are taken (13.7 ms against 16.2).
# At ``k = 1`` only a few boxes too wide to gather are left near a cloud, and rows off it, which the
# walk is slow at: 64 ms against 37 for 4 % of ``lucy``'s.
_KNN_WALK_LEFT_SHARES = ((1, 1 / 1024), (4, 1 / 16))

# Share of the sampled queries with no point within the initial radius above which a ``k = 1``
# search past ``_KNN_SHARED_FROM`` descends the point tree after all. A cloud and its copy 2 % of
# the diagonal off leave 0.94-0.96 of them, 10 % 0.99, and lost 1.2-1.7x to the descent; a jitter of
# 60 spacings leaves 0.92-0.94 and gains 0.65-0.8x. Descending for the rows the pass leaves instead
# was slower than the runs at every share.
_KNN_FAR_SHARE = 15 / 16

# Points below which their runs keep the points' own order: the sort costs more than its boxes save.
_RUNS_ORDER_POINTS_FROM = 1 << 10


def bvh_from_points(points: wp.array[wp.vec3], leaf_size: int = 4) -> wp.Bvh:
    """
    Build a bounding-volume hierarchy over ``points`` for radius queries.

    Each point is its own degenerate box (``points`` serves as both bounds, aliased rather than
    copied, so do not mutate it while the tree is in use), matching the broad-phase pattern used
    by
    [`query_ball`][ordito.neighbors.query_ball] and
    [`query_nearest`][ordito.neighbors.query_nearest].

    Parameters
    ----------
    points
        ``(n,)`` positions.
    leaf_size
        Maximum primitives per leaf; forwarded to ``warp.Bvh``. The query families want different
        leaves: the ball queries and the ``k = 1`` nearest query are fastest at one to four points
        a leaf, the ``k > 1`` nearest queries at larger leaves the larger the cloud (what
        [`query_nearest`][ordito.neighbors.query_nearest] picks when it builds its own tree). The
        default sits between them, for a tree shared by all of them.

    Returns
    -------
    warp.Bvh
        BVH suited for the ``query_ball*`` and ``query_nearest`` family; pass it as their
        ``accelerator``, which selects ``backend="bvh"`` by its type.

    See Also
    --------
    [`query_ball`][ordito.neighbors.query_ball]
    [`query_nearest`][ordito.neighbors.query_nearest]

    Examples
    --------
    One tree over a 5 x 5 grid of unit spacing, shared by a ball count and a nearest query. The
    centre has four neighbours at distance 1, a corner two:

    ```python
    import warp as wp

    import ordito as od

    points, _ = od.creation.grid(count=(5, 5), extents=(4.0, 4.0))  # unit spacing, 25 points
    bvh = od.neighbors.bvh_from_points(points)
    queries = wp.array([[0.0, 0.0, 0.0], [-2.0, -2.0, 0.0]], dtype=wp.vec3)
    counts = od.neighbors.query_ball_count(points, queries, 1.0, accelerator=bvh)
    print(counts.numpy().tolist())  # [5, 3]
    indices, distances = od.neighbors.query_nearest(points, queries, k=2, accelerator=bvh)
    print(distances.numpy().tolist())  # [[0.0, 1.0], [0.0, 1.0]]
    ```
    """
    return wp.Bvh(points, points, leaf_size=leaf_size)


def hashgrid_from_points(
    points: wp.array[wp.vec3], radius: float, grid_bins: int | None = None
) -> wp.HashGrid:
    """
    Build a 3D hash grid over ``points`` for radius queries.

    Parameters
    ----------
    points
        ``(n,)`` positions.
    radius
        Cell size passed to ``warp.HashGrid.build`` and used by
        the ``query_ball*`` and ``query_nearest`` kernels under ``backend="hashgrid"``.
    grid_bins
        Resolution of the hash grid along each axis. ``None`` (the default) sizes it from the point
        count: 128 up to about a million points, then growing with the cube root of the count so
        the table keeps at least two bins a point, up to 384. The grid wraps cell coordinates
        modulo this resolution, so a cloud spanning more cells than it has bins shares buckets
        between distant cells; the answer of every query is unaffected, only its cost.

    Returns
    -------
    warp.HashGrid
        Hash grid suited for the ``query_ball*`` and ``query_nearest`` family,
        and related kernels. The cell width is recorded on the returned object as
        ``cell_width``, which
        [`query_nearest`][ordito.neighbors.query_nearest] reads back to size its
        search, and the resolution along each axis as ``resolution`` (``warp.HashGrid`` itself
        keeps neither).

    See Also
    --------
    [`query_ball_count`][ordito.neighbors.query_ball_count]
    [`query_ball`][ordito.neighbors.query_ball]
    [`query_nearest`][ordito.neighbors.query_nearest]

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    points, _ = od.creation.grid(count=(5, 5), extents=(4.0, 4.0))  # unit spacing, 25 points
    grid = od.neighbors.hashgrid_from_points(points, radius=1.0)
    print(grid.cell_width)  # 1.0
    queries = wp.array([[0.0, 0.0, 0.0], [-2.0, -2.0, 0.0]], dtype=wp.vec3)
    counts = od.neighbors.query_ball_count(points, queries, 1.0, accelerator=grid)
    print(counts.numpy().tolist())  # [5, 3]
    ```
    """
    n = points.size
    bins = _resolve_grid_bins(grid_bins, n)
    grid = wp.HashGrid(bins, bins, bins, device=points.device)
    grid.reserve(n)
    grid.build(points, radius)
    # Documented on the returned object; ``warp.HashGrid`` declares no such attribute.
    grid.cell_width = float(radius)  # pyright: ignore[reportAttributeAccessIssue]
    grid.resolution = bins  # pyright: ignore[reportAttributeAccessIssue]
    return grid


def bvh_from_bounds(
    lower: wp.array[wp.vec3], upper: wp.array[wp.vec3], leaf_size: int = 4
) -> wp.Bvh:
    """
    Build a bounding-volume hierarchy over axis-aligned bounds.

    Each primitive ``i`` is represented by ``lower[i]`` and ``upper[i]`` corner
    positions, suitable for
    [`query_bvh_ball`][ordito.neighbors.query_bvh_ball] and
    [`query_bvh_box`][ordito.neighbors.query_bvh_box]
    broad-phase intersection tests.

    Parameters
    ----------
    lower
        ``(n,)`` minimum corner of each bound.
    upper
        ``(n,)`` maximum corner of each bound.
    leaf_size
        Maximum primitives per leaf; forwarded to ``warp.Bvh``.

    Returns
    -------
    warp.Bvh
        BVH suited for AABB intersection queries.

    Raises
    ------
    RuntimeError
        If ``lower`` and ``upper`` are not all on one device.

    Examples
    --------
    Three unit boxes in a row along ``x``; a ball between the first two reaches both:

    ```python
    import warp as wp

    import ordito as od

    lower = wp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=wp.vec3)
    upper = wp.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0], [5.0, 1.0, 1.0]], dtype=wp.vec3)
    bvh = od.neighbors.bvh_from_bounds(lower, upper)
    queries = wp.array([[1.5, 0.5, 0.5]], dtype=wp.vec3)
    hits, offsets = od.neighbors.query_bvh_ball(bvh, queries, 0.6)
    print(sorted(hits.numpy().tolist()))  # [0, 1]
    ```
    """
    require_same_device(lower=lower, upper=upper)
    return wp.Bvh(lower, upper, leaf_size=leaf_size)


def query_bvh_ball(
    bvh: wp.Bvh, queries: wp.array[wp.vec3], radius: float
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Low-level BVH ball query: primitive indices in one flat buffer plus offsets.

    For each query center ``q``, tests whether every primitive bound in ``bvh`` comes within
    ``radius`` of ``q`` -- the exact bound-to-point distance, so the returned set is the ball's and
    not its enclosing cube's. Like
    [`query_bvh_box`][ordito.neighbors.query_bvh_box] and unlike
    [`query_ball_with_offsets`][ordito.neighbors.query_ball_with_offsets], there is no
    narrow-phase filter on the primitive's own geometry: every bound the ball reaches is returned.

    Parameters
    ----------
    bvh
        Pre-built BVH from [`bvh_from_bounds`][ordito.neighbors.bvh_from_bounds]
        or [`bvh_from_points`][ordito.neighbors.bvh_from_points].
    queries
        ``(m,)`` query centers.
    radius
        Ball radius about each query center.

    Returns
    -------
    candidate_indices_flat, offsets
        ``(n_hits,)`` candidate indices and ``(m + 1,)`` offsets, exactly the packing
        [`query_bvh_box`][ordito.neighbors.query_bvh_box] returns: ``offsets`` is the
        total-terminated prefix sum of per-query hit counts, and query ``k`` owns
        ``candidate_indices_flat[offsets[k] : offsets[k + 1]]``.

    Raises
    ------
    RuntimeError
        If ``bvh`` and ``queries`` are not all on one device.

    Notes
    -----
    Prefer this over the cube query wherever the caller's predicate is a ball, and not only for the
    candidates it does not return: the ball traversal is *substantially cheaper per candidate* than
    the box one, enough that the cube query loses even when handed the inscribed cube and therefore
    strictly fewer candidates. The margin grows with the radius, which is where a cube broad phase
    hurts most.

    See Also
    --------
    [`query_bvh_box`][ordito.neighbors.query_bvh_box]
        The same packing for an axis-aligned **box**, given per query. A box is a different
        predicate and not a looser ball -- it admits corners the ball excludes -- so reach for it
        when the neighbourhood really is axis-aligned, and for this when it is a ball.
    [`query_ball_with_offsets`][ordito.neighbors.query_ball_with_offsets]
        The same ball, over a **point** cloud and with a narrow-phase distance filter.

    Examples
    --------
    Three unit boxes in a row along ``x``. The first query sits in the gap between the first two,
    ``0.5`` from each; the second is ``2.5`` from the nearest box and finds nothing:

    ```python
    import warp as wp

    import ordito as od

    lower = wp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=wp.vec3)
    upper = wp.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0], [5.0, 1.0, 1.0]], dtype=wp.vec3)
    bvh = od.neighbors.bvh_from_bounds(lower, upper)
    queries = wp.array([[1.5, 0.5, 0.5], [3.5, 3.5, 0.5]], dtype=wp.vec3)
    hits, offsets = od.neighbors.query_bvh_ball(bvh, queries, 1.0)
    print(offsets.numpy().tolist())  # [0, 2, 2]
    print(sorted(hits.numpy().tolist()))  # [0, 1]
    ```
    """
    require_same_device(bvh=bvh, queries=queries)
    device = queries.device
    m = queries.size

    if m == 0:
        return _launch.empty_packed(wp.int32, device)

    # The counts land behind the leading zero of the ``m + 1`` offsets buffer and are scanned there
    # in place, so no separate count buffer is allocated.
    offsets, hit_counts = offsets_buffer(m, device)
    lanes = _launch.walk_lanes(m, device)
    _launch.launch(
        kernel_neighbors.query_bvh_ball_count,
        dim=m * lanes,
        inputs=[queries, bvh.id, wp.float32(radius), wp.int32(lanes), hit_counts],
        device=device,
    )

    # The total sizes the candidate buffer.
    total_hits = scan_count(hit_counts)
    if total_hits == 0:
        return _launch.empty(0, dtype=wp.int32, device=device), offsets

    candidate_indices_flat = _launch.empty(total_hits, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_neighbors.query_bvh_ball_neighbors,
        dim=m * lanes,
        inputs=[
            queries,
            bvh.id,
            wp.float32(radius),
            offsets,
            wp.int32(lanes),
            candidate_indices_flat,
        ],
        device=device,
    )

    return candidate_indices_flat, offsets


def query_bvh_box(
    bvh: wp.Bvh, query_lower: wp.array[wp.vec3], query_upper: wp.array[wp.vec3]
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Primitives overlapping one axis-aligned box **per query**, in the same CSR packing.

    The box counterpart of the ball queries, and the per-query generalization of
    [`query_bvh_ball`][ordito.neighbors.query_bvh_ball]: each query
    carries its own ``(lower, upper)`` corners rather than sharing one cube size. On a BVH built by
    [`bvh_from_points`][ordito.neighbors.bvh_from_points], whose leaf bounds are degenerate, a hit
    means the point is **inside** the box, so the answer is exact and no narrow phase is needed; on
    one built by [`bvh_from_bounds`][ordito.neighbors.bvh_from_bounds] it is box-versus-box
    overlap, like every other broad phase here.

    Parameters
    ----------
    bvh
        Pre-built BVH over points or bounds.
    query_lower, query_upper
        ``(m,)`` corners of the query boxes, one pair per query.

    Returns
    -------
    candidate_indices_flat, offsets
        ``(n_hits,)`` candidate indices and ``(m + 1,)`` offsets: query ``k`` owns
        ``candidate_indices_flat[offsets[k] : offsets[k + 1]]``, with ``offsets`` the
        total-terminated prefix sum of per-query hit counts.

    Raises
    ------
    ValueError
        If ``query_lower`` and ``query_upper`` do not have the same length.
    RuntimeError
        If ``bvh``, ``query_lower`` and ``query_upper`` are not all on one device.

    Notes
    -----
    The test is **inclusive** on every face: a point exactly on a box face (lower or upper) is
    inside it. A box with any ``upper < lower`` component matches nothing, and that is not checked
    -- the check would cost a host readback per call to reject a caller error whose answer is
    already empty.

    There is no list-returning sibling, so the name carries no ``_with_offsets`` suffix: this
    query's consumers are kernels that recover the owning query from ``offsets``, and a Python list
    of per-query arrays would add ``O(m)`` host slicing to a query whose whole point is that it is
    batched.

    See Also
    --------
    [`query_bvh_ball`][ordito.neighbors.query_bvh_ball]
        The same packing over the same bounds for a **ball**, and the one to prefer wherever the
        predicate is a ball rather than an axis-aligned region -- not only because the box admits
        corners the ball excludes, but because the box *traversal* is itself several times more
        expensive per candidate returned: the cost is dominated by the node test itself, not by
        how many candidates come back.
    [`ordito.points.half_space_mask`][ordito.points.half_space_mask]
        The unbounded counterpart: selection by one plane rather than by a box.

    Examples
    --------
    On a point tree a hit means the point lies inside the box, faces included: the second box has
    the four grid points ``(-2..-1, -2..-1)`` on its corners:

    ```python
    import warp as wp

    import ordito as od

    points, _ = od.creation.grid(count=(5, 5), extents=(4.0, 4.0))  # unit spacing, 25 points
    bvh = od.neighbors.bvh_from_points(points)
    query_lower = wp.array([[-0.5, -0.5, -1.0], [-2.0, -2.0, 0.0]], dtype=wp.vec3)
    query_upper = wp.array([[1.5, 0.5, 1.0], [-1.0, -1.0, 0.0]], dtype=wp.vec3)
    hits, offsets = od.neighbors.query_bvh_box(bvh, query_lower, query_upper)
    print(offsets.numpy().tolist())  # [0, 2, 6]
    print(sorted(hits.numpy()[:2].tolist()))  # [12, 17]
    ```
    """
    require_same_device(bvh=bvh, query_lower=query_lower, query_upper=query_upper)
    device = query_lower.device
    m = query_lower.size
    if query_upper.size != m:
        raise ValueError("query_lower and query_upper must have the same length")

    if m == 0:
        return _launch.empty_packed(wp.int32, device)

    offsets, hit_counts = offsets_buffer(m, device)
    lanes = _launch.walk_lanes(m, device)
    _launch.launch(
        kernel_neighbors.query_bvh_box_count,
        dim=m * lanes,
        inputs=[query_lower, query_upper, bvh.id, wp.int32(lanes), hit_counts],
        device=device,
    )

    # The total sizes the candidate buffer.
    total_hits = scan_count(hit_counts)
    if total_hits == 0:
        return _launch.empty(0, dtype=wp.int32, device=device), offsets

    candidate_indices_flat = _launch.empty(total_hits, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_neighbors.query_bvh_box_neighbors,
        dim=m * lanes,
        inputs=[query_lower, query_upper, bvh.id, offsets, wp.int32(lanes), candidate_indices_flat],
        device=device,
    )

    return candidate_indices_flat, offsets


# Which broad phase a query runs. Public and named because it appears in four public signatures;
# both values are exact and return the same answer, so this is a cost choice -- see
# ``query_nearest``'s docstring for guidance.
QueryBackend = Literal["hashgrid", "bvh"]


@overload
def query_ball(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    r: float,
    *,
    accelerator: wp.HashGrid | wp.Bvh | None = ...,
    backend: QueryBackend | None = ...,
    grid_bins: int | None = ...,
    leaf_size: int = ...,
    return_sorted: bool = ...,
    copy: bool = ...,
) -> tuple[list[wp.array[wp.int32]], list[wp.array[wp.float32]]]: ...
@overload
def query_ball(
    points: wp.array[wp.vec3],
    queries: wp.vec3,
    r: float,
    *,
    accelerator: wp.HashGrid | wp.Bvh | None = ...,
    backend: QueryBackend | None = ...,
    grid_bins: int | None = ...,
    leaf_size: int = ...,
    return_sorted: bool = ...,
    copy: bool = ...,
) -> tuple[wp.array[wp.int32], wp.array[wp.float32]]: ...
def query_ball(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3] | wp.vec3,
    r: float,
    *,
    accelerator: wp.HashGrid | wp.Bvh | None = None,
    backend: QueryBackend | None = None,
    grid_bins: int | None = None,
    leaf_size: int = _BALL_LEAF_SIZE,
    return_sorted: bool = False,
    copy: bool = False,
) -> (
    tuple[list[wp.array[wp.int32]], list[wp.array[wp.float32]]]
    | tuple[wp.array[wp.int32], wp.array[wp.float32]]
):
    """
    Find all data points within distance ``r`` of each query center (per-query arrays).

    Same exact search as [`scipy.spatial.KDTree.query_ball_point`][] with ``p=2`` and ``eps=0``;
    only the spatial index differs, and which index is a keyword rather than a function name (see
    ``backend``). High-level wrapper around
    [`query_ball_with_offsets`][ordito.neighbors.query_ball_with_offsets].

    Unlike SciPy's object array of lists, multi-query results are two Python lists of length ``m``,
    each element a rank-1 ``wp.array`` for that query. A single ``wp.vec3`` query returns one
    ``(indices, distances)`` pair directly (not wrapped in lists). This is
    [`split`][ordito.array.split] over
    [`query_ball_with_offsets`][ordito.neighbors.query_ball_with_offsets]'s packed result; call
    that instead for one flat buffer plus offsets on device.

    !!! note "The returned arrays are views"
        Each query's arrays slice the two flat buffers the packed query produced, which costs no
        device memory and no launches. Holding on to one query's arrays keeps the *whole* buffers
        alive, and writing into one writes into the shared allocation. Pass ``copy=True`` for
        independent buffers.

    Parameters
    ----------
    points
        ``(n,)`` data points.
    queries
        ``(m,)`` query centers as ``wp.array[wp.vec3]``, or a single ``wp.vec3`` (treated as one
        query).
    r
        Inclusion radius; cast to ``float32`` in kernels (non-negative).
    accelerator
        A prebuilt ``warp.HashGrid`` or ``warp.Bvh`` over ``points``, to reuse across queries. It
        selects the backend by its own type, so ``backend`` is redundant when this is given and
        raises if it names the other one.
    backend
        Which broad phase to use when ``accelerator`` is ``None``: ``"hashgrid"`` (the default)
        enumerates the cells overlapping the query cube, ``"bvh"`` descends an AABB tree. The
        narrow phase and the answer are identical -- this is a cost choice, not a semantic one.
    grid_bins
        Grid resolution when building a hash grid; ``None`` sizes it from the point count, as in
        [`hashgrid_from_points`][ordito.neighbors.hashgrid_from_points]. Ignored under
        ``backend="bvh"`` and whenever ``accelerator`` is given.
    leaf_size
        Maximum primitives per leaf when building a BVH; one point a leaf is the fastest walk for
        a ball query. Ignored under ``backend="hashgrid"`` and whenever ``accelerator`` is given.
    return_sorted
        If ``True``, neighbors within each query are ordered by increasing distance. If ``False``,
        order follows the broad phase's traversal (undefined ordering).
    copy
        Return independent buffers instead of views into the packed result.

    Returns
    -------
    neighbor_indices, neighbor_distances
        If ``queries`` has ``m`` rows: ``list[wp.array[wp.int32]]`` and
        ``list[wp.array[wp.float32]]``, each of length ``m``. Element ``k`` lists neighbors
        of ``queries[k]`` (indices into ``points`` and distances ``‖points[i] - q‖₂``).

        If ``queries`` is a single ``wp.vec3``: two ``(n_neighbors,)`` arrays (possibly empty), not
        lists.

        Empty ``points`` yields empty neighbor arrays and per-query empty slices; duplicate
        neighbors are not produced.

    Raises
    ------
    ValueError
        If ``backend`` is neither name, or contradicts the type of ``accelerator``.
    RuntimeError
        If ``points``, ``queries`` and ``accelerator`` are not all on one device.

    Notes
    -----
    SciPy may sort indices when ``return_sorted`` is left default on multi-point queries; here
    sorting only occurs when ``return_sorted=True``, and sorts by distance, not by index. Ball
    boundaries use ``float32`` arithmetic; extremely tight radii near representable limits may
    disagree slightly with pure ``float64`` SciPy runs.

    See Also
    --------
    [`query_ball_with_offsets`][ordito.neighbors.query_ball_with_offsets]
        The flat CSR form, without cloning a segment per query.
    [`query_ball_count`][ordito.neighbors.query_ball_count]
        The counts alone, when the neighbors themselves are not wanted.
    [`hashgrid_from_points`][ordito.neighbors.hashgrid_from_points]
    [`bvh_from_points`][ordito.neighbors.bvh_from_points]
    [`scipy.spatial.KDTree.query_ball_point`][]

    Examples
    --------
    On a 5 x 5 grid of unit spacing the ball of radius 1 (inclusive) about the centre, index 12,
    holds it and its four axis neighbours; about a corner, three points:

    ```python
    import warp as wp

    import ordito as od

    points, _ = od.creation.grid(count=(5, 5), extents=(4.0, 4.0))  # unit spacing, 25 points
    queries = wp.array([[0.0, 0.0, 0.0], [-2.0, -2.0, 0.0]], dtype=wp.vec3)
    indices, distances = od.neighbors.query_ball(points, queries, 1.0)
    print(len(indices))  # 2
    print(sorted(indices[0].numpy().tolist()))  # [7, 11, 12, 13, 17]
    print(sorted(indices[1].numpy().tolist()))  # [0, 1, 5]
    ```

    A single ``wp.vec3`` query returns its arrays directly, here sorted by distance:

    ```python
    import warp as wp

    import ordito as od

    points, _ = od.creation.grid(count=(5, 5), extents=(4.0, 4.0))  # unit spacing, 25 points
    query = wp.vec3(0.0, 0.0, 0.0)
    indices, distances = od.neighbors.query_ball(points, query, 1.0, return_sorted=True)
    print(indices.numpy()[0])  # 12
    print(distances.numpy().tolist())  # [0.0, 1.0, 1.0, 1.0, 1.0]
    ```
    """
    require_same_device(points=points, queries=queries, accelerator=accelerator)
    device = points.device

    single_query = not isinstance(queries, wp.array)
    if single_query:
        queries = _launch.array([queries], dtype=wp.vec3, device=device)

    # The per-query views need host bounds: read once, in place of the total the query would
    # read to size its buffers, and shared by both splits.
    neighbor_indices_flat, neighbor_distances_flat, _, bounds = _ball_query(
        points, queries, r, accelerator, backend, grid_bins, leaf_size, return_sorted, True
    )
    assert bounds is not None
    neighbor_indices = od.array.split(neighbor_indices_flat, bounds, copy=copy)
    neighbor_distances = od.array.split(neighbor_distances_flat, bounds, copy=copy)

    if single_query:
        return neighbor_indices[0], neighbor_distances[0]
    return neighbor_indices, neighbor_distances


def query_ball_count(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    r: float,
    *,
    accelerator: wp.HashGrid | wp.Bvh | None = None,
    backend: QueryBackend | None = None,
    grid_bins: int | None = None,
    leaf_size: int = _BALL_LEAF_SIZE,
) -> wp.array[wp.int32]:
    """
    Count neighbors of each query within Euclidean distance ``r``.

    For each query center ``q``, returns how many entries ``p`` in ``points`` satisfy
    ``‖p - q‖₂ ≤ r``. This matches [`scipy.spatial.KDTree.query_ball_point`][] with ``p=2``,
    ``eps=0``, and ``return_length=True`` (exact search; only the spatial index differs).

    The narrow phase keeps points with ``float32`` Euclidean distance at most ``r`` whichever
    broad phase ran, so the count does not depend on ``backend``.

    Parameters
    ----------
    points
        ``(n,)`` data points.
    queries
        ``(m,)`` query centers.
    r
        Inclusion radius; cast to ``float32`` in kernels (non-negative).
    accelerator, backend, grid_bins, leaf_size
        As in [`query_ball`][ordito.neighbors.query_ball].

    Returns
    -------
    wp.array[wp.int32]
        ``(m,)`` device array whose ``k``-th element is the neighbor count for
        ``queries[k]``. If ``n == 0``, returns zeros.

    Raises
    ------
    ValueError
        If ``backend`` is neither name, or contradicts the type of ``accelerator``.
    RuntimeError
        If ``points``, ``queries`` and ``accelerator`` are not all on one device.

    See Also
    --------
    [`query_ball`][ordito.neighbors.query_ball]
    [`hashgrid_from_points`][ordito.neighbors.hashgrid_from_points]
    [`bvh_from_points`][ordito.neighbors.bvh_from_points]
    [`scipy.spatial.KDTree.query_ball_point`][]

    Examples
    --------
    The centre, a corner and a point above the grid; the counts do not depend on the backend:

    ```python
    import warp as wp

    import ordito as od

    points, _ = od.creation.grid(count=(5, 5), extents=(4.0, 4.0))  # unit spacing, 25 points
    queries = wp.array([[0.0, 0.0, 0.0], [-2.0, -2.0, 0.0], [0.0, 0.0, 5.0]], dtype=wp.vec3)
    print(od.neighbors.query_ball_count(points, queries, 1.0).numpy().tolist())  # [5, 3, 0]
    counts = od.neighbors.query_ball_count(points, queries, 1.5, backend="bvh")
    print(counts.numpy().tolist())  # [9, 4, 0]
    ```
    """
    require_same_device(points=points, queries=queries, accelerator=accelerator)
    kind, accelerator = _resolve_accelerator(accelerator, backend)
    device = points.device
    n = points.size
    m = queries.size
    if n == 0:
        return _launch.zeros(m, dtype=wp.int32, device=device)

    neighbor_counts = _launch.empty(m, dtype=wp.int32, device=device)
    if kind == "hashgrid":
        if accelerator is None:
            accelerator = hashgrid_from_points(points, r, grid_bins)
        walk = tiled_ball_walk(accelerator, m, device, kernel_neighbors.TILED_BALL_WALK_MAX_QUERIES)
        if walk is not None and r > 0.0:
            # Few queries: a block a query, its lanes counting the query's cells side by side.
            _launch.launch_tiled(
                kernel_neighbors.query_ball_count_tiled,
                dim=[m],
                inputs=[points, queries, accelerator.id, wp.float32(r), *walk],
                outputs=[neighbor_counts],
                device=device,
                block_dim=kernel_neighbors.TILED_BALL_WALK_BLOCK_DIM,
            )
            return neighbor_counts
        order = warp_ball_order(queries)
        if order is not None:
            _count_balls_together(points, queries, r, accelerator, order, neighbor_counts)
            return neighbor_counts
        accel_selector = kernel_neighbors.ACCEL_HASHGRID
    else:
        if accelerator is None:
            accelerator = bvh_from_points(points, leaf_size)
        accel_selector = kernel_neighbors.ACCEL_BVH

    lanes = _launch.walk_lanes(m, device)
    _launch.launch(
        kernel_neighbors.query_ball_count,
        dim=m * lanes,
        inputs=[
            points,
            queries,
            accel_selector,
            accelerator.id,
            wp.float32(r),
            wp.int32(lanes),
            neighbor_counts,
        ],
        device=device,
    )
    return neighbor_counts


def _count_balls_together(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    r: float,
    grid: wp.HashGrid | wp.Bvh,
    order: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:  # cuda only
    """Count each query's ball over ``grid``, a warp's balls together, in ``warp_ball_order``."""
    _launch.launch(
        kernel_neighbors.query_ball_count_together,
        dim=_launch.whole_blocks(queries.size, kernel_neighbors.WARP_BALL_BLOCK_DIM),
        inputs=[points, queries, grid.id, wp.float32(r), order],
        outputs=[out_counts],
        device=points.device,
        block_dim=kernel_neighbors.WARP_BALL_BLOCK_DIM,
    )


def query_ball_sum(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    r: float,
    values: wp.array[wp.float32] | None = None,
    *,
    directions: wp.array[wp.vec3] | None = None,
    accelerator: wp.HashGrid | wp.Bvh | None = None,
    backend: QueryBackend | None = None,
    grid_bins: int | None = None,
    leaf_size: int = _BALL_LEAF_SIZE,
) -> tuple[wp.array[wp.float32], wp.array[wp.int32]]:
    """
    Sum a per-neighbor term over each query's ball of radius ``r``, with the neighbor count.

    For each query center ``q``, the neighbors are the ``points[j]`` with ``‖points[j] - q‖₂ ≤ r``,
    exactly those [`query_ball_count`][ordito.neighbors.query_ball_count] counts, and the sum is
    over one of two terms:

    - ``values[j]``, a value carried by each data point (pass ``values``): the ball's total, or
      its mean once divided by the count;
    - ``(points[j] - q) · directions[k]``, each neighbor's offset from query ``k`` along that
      query's own direction (pass ``directions``): with unit normals at the queries, how far the
      neighborhood sits above or below each query's tangent plane, in total.

    It is [`query_ball_with_offsets`][ordito.neighbors.query_ball_with_offsets] followed by the
    term and a per-query sum, without storing a single neighbor pair: memory stays proportional
    to the queries whatever the neighborhoods hold.

    Parameters
    ----------
    points
        ``(n,)`` data points.
    queries
        ``(m,)`` query centers. A query that is itself one of ``points`` counts itself, at offset
        zero.
    r
        Inclusion radius; cast to ``float32`` in kernels (non-negative).
    values
        ``(n,)`` the value of each data point. Exactly one of ``values`` and ``directions``.
    directions
        ``(m,)`` a direction at each query; need not be unit length (the offset is scaled by its
        length). Exactly one of ``values`` and ``directions``.
    accelerator, backend, grid_bins, leaf_size
        As in [`query_ball`][ordito.neighbors.query_ball].

    Returns
    -------
    sums : wp.array[wp.float32]
        ``(m,)`` the term summed over each query's neighbors, in ``float32``; ``0`` for a query
        with none.
    counts : wp.array[wp.int32]
        ``(m,)`` the number of neighbors of each query, equal to
        [`query_ball_count`][ordito.neighbors.query_ball_count]'s.

    Raises
    ------
    ValueError
        If neither or both of ``values`` and ``directions`` are given, if ``values`` does not
        hold one entry per point or ``directions`` one per query, or if ``backend`` is neither
        name or contradicts the type of ``accelerator``.
    RuntimeError
        If ``points``, ``queries``, ``values``, ``directions`` and ``accelerator`` are not all on
        one device.

    See Also
    --------
    [`query_ball_count`][ordito.neighbors.query_ball_count]
    [`query_ball_with_offsets`][ordito.neighbors.query_ball_with_offsets]
    [`segment_sum`][ordito.reduce.segment_sum]

    Notes
    -----
    Each query's terms are added one after another in the accelerator's walk order, so a call
    repeats bit for bit over one accelerator; the two backends add in different orders and may
    differ by rounding.

    Examples
    --------
    On a flat grid every neighbor lies in the plane, so the offsets along the normal sum to zero;
    lifting the centre point shows up at its neighbors:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    points, _ = od.creation.grid(count=(5, 5), extents=(4.0, 4.0))  # unit spacing, 25 points
    normals = wp.array(np.tile([0.0, 0.0, 1.0], (25, 1)), dtype=wp.vec3)
    sums, counts = od.neighbors.query_ball_sum(points, points, 1.2, directions=normals)
    print(counts.numpy()[12], float(np.abs(sums.numpy()).max()))  # 5 0.0
    lifted_np = points.numpy()
    lifted_np[12, 2] = 0.5  # the centre point, whose four nearest neighbors are 7, 11, 13, 17
    lifted = wp.array(lifted_np, dtype=wp.vec3)
    sums, _ = od.neighbors.query_ball_sum(lifted, lifted, 1.2, directions=normals)
    print(sums.numpy()[[0, 7, 12]].tolist())  # [0.0, 0.5, -2.0]
    heights = wp.array(lifted_np[:, 2], dtype=wp.float32)
    totals, _ = od.neighbors.query_ball_sum(lifted, lifted, 1.2, heights)
    print(totals.numpy()[[0, 7]].tolist())  # [0.0, 0.5]
    ```
    """
    require_same_device(
        points=points,
        queries=queries,
        values=values,
        directions=directions,
        accelerator=accelerator,
    )
    if (values is None) == (directions is None):
        raise ValueError("query_ball_sum takes exactly one of values and directions.")
    if values is not None and values.size != points.size:
        raise ValueError(
            f"values must hold one entry per point ({points.size}), got {values.size}."
        )
    if directions is not None and directions.size != queries.size:
        raise ValueError(
            f"directions must hold one entry per query ({queries.size}), got {directions.size}."
        )
    kind, accelerator = _resolve_accelerator(accelerator, backend)
    device = points.device
    m = queries.size
    if points.size == 0:
        return (
            _launch.zeros(m, dtype=wp.float32, device=device),
            _launch.zeros(m, dtype=wp.int32, device=device),
        )
    sums = _launch.empty(m, dtype=wp.float32, device=device)
    counts = _launch.empty(m, dtype=wp.int32, device=device)
    if m == 0:
        return sums, counts
    if kind == "hashgrid":
        if accelerator is None:
            accelerator = hashgrid_from_points(points, r, grid_bins)
        accel_selector = kernel_neighbors.ACCEL_HASHGRID
    else:
        if accelerator is None:
            accelerator = bvh_from_points(points, leaf_size)
        accel_selector = kernel_neighbors.ACCEL_BVH
    if values is not None:
        term = kernel_neighbors.BALL_TERM_VALUES
        values_in, directions_in = values, _launch.empty(0, dtype=wp.vec3, device=device)
    else:
        assert directions is not None
        term = kernel_neighbors.BALL_TERM_OFFSET
        values_in, directions_in = _launch.empty(0, dtype=wp.float32, device=device), directions
    order = warp_ball_order(queries) if kind == "hashgrid" else None
    if order is not None:
        _launch.launch(
            kernel_neighbors.query_ball_sum_together,
            dim=_launch.whole_blocks(m, kernel_neighbors.WARP_BALL_BLOCK_DIM),
            inputs=[
                points,
                queries,
                accelerator.id,
                wp.float32(r),
                term,
                values_in,
                directions_in,
                order,
            ],
            outputs=[sums, counts],
            device=device,
            block_dim=kernel_neighbors.WARP_BALL_BLOCK_DIM,
        )
        return sums, counts
    _launch.launch(
        kernel_neighbors.query_ball_sum,
        dim=m,
        inputs=[
            points,
            queries,
            accel_selector,
            accelerator.id,
            wp.float32(r),
            term,
            values_in,
            directions_in,
        ],
        outputs=[sums, counts],
        device=device,
    )
    return sums, counts


def query_ball_with_offsets(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3] | wp.vec3,
    r: float,
    *,
    accelerator: wp.HashGrid | wp.Bvh | None = None,
    backend: QueryBackend | None = None,
    grid_bins: int | None = None,
    leaf_size: int = _BALL_LEAF_SIZE,
    return_sorted: bool = False,
) -> tuple[wp.array[wp.int32], wp.array[wp.float32], wp.array[wp.int32]]:
    """
    Low-level ball query: neighbors in one concatenated pair plus per-query offsets.

    Same geometry as [`query_ball`][ordito.neighbors.query_ball] (broad phase out to ``r``,
    ``float32`` test ``‖points[i] - q‖₂ ≤ r``). Semantics match
    [`scipy.spatial.KDTree.query_ball_point`][] with ``p=2`` and ``eps=0``.

    Prefer [`query_ball`][ordito.neighbors.query_ball] for a Python list of one array per query;
    use this when you want a single flat buffer on device (e.g. fused downstream kernels) and
    CSR-style boundaries without cloning each segment.

    Parameters
    ----------
    points
        ``(n,)`` data points.
    queries
        ``(m,)`` query centers as ``wp.array[wp.vec3]``, or a single ``wp.vec3`` (treated as one
        query).
    r
        Inclusion radius; cast to ``float32`` in kernels (non-negative).
    accelerator, backend, grid_bins, leaf_size
        As in [`query_ball`][ordito.neighbors.query_ball].
    return_sorted
        If ``True``, neighbors within each query are ordered by increasing distance.

    Returns
    -------
    neighbor_indices_flat, neighbor_distances_flat, offsets
        ``(n_total,)``, ``(n_total,)`` and ``(m + 1,)`` arrays, with ``m = queries.shape[0]`` after
        any ``wp.vec3`` wrap and ``n_total`` the total neighbor count.

        ``offsets`` is the total-terminated prefix sum of per-query
        neighbor counts: query ``k`` owns ``neighbor_indices_flat[offsets[k] : offsets[k + 1]]``,
        and ``offsets[m]`` is ``neighbor_indices_flat.shape[0]`` (the total neighbor count).

        ``neighbor_indices_flat`` and ``neighbor_distances_flat`` have that total length
        and list point indices and distances ``‖points[i] - q‖₂`` in parallel. Empty
        ``points`` still returns zero ``offsets``; empty neighbor sets yield
        length-0 flat arrays and zero ``offsets``.

    Raises
    ------
    ValueError
        If ``backend`` is neither name, or contradicts the type of ``accelerator``.
    RuntimeError
        If ``points``, ``queries`` and ``accelerator`` are not all on one device.

    Notes
    -----
    SciPy may sort indices when ``return_sorted`` is left default on multi-point queries; here
    sorting only occurs when ``return_sorted=True``, and sorts by distance, not by index. Ball
    boundaries use ``float32`` arithmetic; extremely tight radii near representable limits may
    disagree slightly with pure ``float64`` SciPy runs.

    See Also
    --------
    [`query_ball`][ordito.neighbors.query_ball]
    [`query_ball_count`][ordito.neighbors.query_ball_count]
    [`hashgrid_from_points`][ordito.neighbors.hashgrid_from_points]
    [`bvh_from_points`][ordito.neighbors.bvh_from_points]
    [`scipy.spatial.KDTree.query_ball_point`][]

    Examples
    --------
    The centre's five neighbours come first, then the corner's three:

    ```python
    import warp as wp

    import ordito as od

    points, _ = od.creation.grid(count=(5, 5), extents=(4.0, 4.0))  # unit spacing, 25 points
    queries = wp.array([[0.0, 0.0, 0.0], [-2.0, -2.0, 0.0]], dtype=wp.vec3)
    indices, distances, offsets = od.neighbors.query_ball_with_offsets(
        points, queries, 1.0, return_sorted=True
    )
    print(offsets.numpy().tolist())  # [0, 5, 8]
    print(distances.numpy()[5:8].tolist())  # [0.0, 1.0, 1.0]
    ```
    """
    require_same_device(points=points, queries=queries, accelerator=accelerator)
    indices, distances, offsets, _ = _ball_query(
        points, queries, r, accelerator, backend, grid_bins, leaf_size, return_sorted, False
    )
    return indices, distances, offsets


def _ball_query(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3] | wp.vec3,
    r: float,
    accelerator: wp.HashGrid | wp.Bvh | None,
    backend: QueryBackend | None,
    grid_bins: int | None,
    leaf_size: int,
    return_sorted: bool,
    host_offsets: bool,
) -> tuple[wp.array[wp.int32], wp.array[wp.float32], wp.array[wp.int32], list[int] | None]:
    """
    [`query_ball_with_offsets`][ordito.neighbors.query_ball_with_offsets] past its device check.

    With ``host_offsets`` the offsets are also returned as a host list, read back in place of the
    total the emission is sized by, so a caller splitting per query pays one sync; else ``None``.
    """
    kind, resolved = _resolve_accelerator(accelerator, backend)
    if kind == "hashgrid":
        return _ball_with_offsets(
            points,
            queries,
            r,
            build_accelerator=lambda: (
                resolved if resolved is not None else hashgrid_from_points(points, r, grid_bins)
            ),
            accel=kernel_neighbors.ACCEL_HASHGRID,
            return_sorted=return_sorted,
            host_offsets=host_offsets,
        )
    return _ball_with_offsets(
        points,
        queries,
        r,
        build_accelerator=lambda: (
            resolved if resolved is not None else bvh_from_points(points, leaf_size)
        ),
        accel=kernel_neighbors.ACCEL_BVH,
        return_sorted=return_sorted,
        host_offsets=host_offsets,
    )


def _ball_with_offsets(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3] | wp.vec3,
    r: float,
    *,
    build_accelerator: Callable[[], wp.HashGrid | wp.Bvh],
    accel: wp.int32,
    return_sorted: bool,
    host_offsets: bool,
) -> tuple[wp.array[wp.int32], wp.array[wp.float32], wp.array[wp.int32], list[int] | None]:
    """
    Count, scan, gather and optionally sort one ball query -- the body both accelerators share.

    The two backends of [`query_ball_with_offsets`][ordito.neighbors.query_ball_with_offsets]
    differ only in which structure they build and which traversal the shared counting and
    neighbour kernels take (``accel``, one of ``kernels.neighbors.ACCEL_*``); everything else --
    the empty guards, the CSR scan, the ``2x`` sort scratch and the trailing compaction -- is
    identical. The accelerator is built lazily so an empty query never pays for one. The counts
    are [`query_ball_count`][ordito.neighbors.query_ball_count]'s launch, written behind the
    leading zero of the offsets buffer so they are scanned in place.
    """
    device = points.device

    if not isinstance(queries, wp.array):
        queries = _launch.array([queries], dtype=wp.vec3, device=device)
    m = queries.size

    if points.size == 0 or m == 0:
        return (
            _launch.empty(0, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=wp.float32, device=device),
            _launch.zeros(m + 1, dtype=wp.int32, device=device),
            [0] * (m + 1) if host_offsets else None,
        )

    accelerator = build_accelerator()
    # The total-terminated offsets are also the segment-bounds array ``segmented_sort_pairs``
    # wants below.
    offsets, neighbor_counts = offsets_buffer(m, device)
    lanes = _launch.walk_lanes(m, device)
    order = warp_ball_order(queries) if accel == kernel_neighbors.ACCEL_HASHGRID else None
    if order is not None:
        _count_balls_together(points, queries, r, accelerator, order, neighbor_counts)
    else:
        _launch.launch(
            kernel_neighbors.query_ball_count,
            dim=m * lanes,
            inputs=[
                points,
                queries,
                accel,
                accelerator.id,
                wp.float32(r),
                wp.int32(lanes),
                neighbor_counts,
            ],
            device=device,
        )
    _launch.array_scan(neighbor_counts, out_array=neighbor_counts, inclusive=True)
    bounds = None
    if host_offsets:
        # Readback: the caller's per-query split needs every bound, and the total is the last.
        bounds = read_array(offsets).tolist()
        total_neighbors = int(bounds[-1])
    else:
        # Readback: the total sizes the neighbour buffers.
        total_neighbors = int(read_scalar(offsets))
    if total_neighbors == 0:
        return (
            _launch.empty(0, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=wp.float32, device=device),
            offsets,
            bounds,
        )

    flat_len = total_neighbors * (2 if return_sorted else 1)
    neighbor_indices_flat = _launch.empty(flat_len, dtype=wp.int32, device=device)
    neighbor_distances_flat = _launch.empty(flat_len, dtype=wp.float32, device=device)
    if order is not None:
        _launch.launch(
            kernel_neighbors.query_ball_neighbors_together,
            dim=_launch.whole_blocks(m, kernel_neighbors.WARP_BALL_BLOCK_DIM),
            inputs=[points, queries, accelerator.id, wp.float32(r), offsets, order],
            outputs=[neighbor_indices_flat, neighbor_distances_flat],
            device=device,
            block_dim=kernel_neighbors.WARP_BALL_BLOCK_DIM,
        )
    else:
        _launch.launch(
            kernel_neighbors.query_ball_neighbors,
            dim=m * lanes,
            inputs=[
                points,
                queries,
                accel,
                accelerator.id,
                wp.float32(r),
                offsets,
                wp.int32(lanes),
                neighbor_indices_flat,
                neighbor_distances_flat,
            ],
            device=device,
        )

    if not return_sorted:
        # Sized exactly, so the buffers are the answer as they stand.
        return neighbor_indices_flat, neighbor_distances_flat, offsets, bounds
    wp.utils.segmented_sort_pairs(
        neighbor_distances_flat, neighbor_indices_flat, total_neighbors, offsets
    )
    # The sort needs a second half of scratch; copying the sorted half out lets it go.
    return (
        _launch.clone(odt.as_dense(neighbor_indices_flat[:total_neighbors])),
        _launch.clone(odt.as_dense(neighbor_distances_flat[:total_neighbors])),
        offsets,
        bounds,
    )


def knn_initial_radius(
    points: wp.array[wp.vec3], k: int, *, bounds: tuple[wp.vec3, wp.vec3] | None = None
) -> float:
    """
    Radius at which a ``k``-nearest search is expected to succeed on the first try.

    Inverts a uniform-density model of ``points``: the smallest ball expected to hold ``k`` of
    ``n`` points is the one whose volume is ``k / n`` of the bounding box's. This is the default
    ``initial_radius`` of [`query_nearest`][ordito.neighbors.query_nearest], which deepens from it
    until each row certifies itself, so the value affects **speed only** and never the result.

    A cloud that is flat or collinear has a (near-)zero box volume, which the 3-D formula would
    invert into a useless radius, so the effective dimension ``d`` is taken to be the number of
    axes whose extent is non-negligible against the largest, and the matching formula is used:
    ``d = 3`` gives ``(3 f V / 4pi)^(1/3)``, ``d = 2`` gives ``(f A / pi)^(1/2)`` and ``d = 1``
    gives ``f L / 2``, with fill fraction ``f = k / n``.

    Parameters
    ----------
    points
        ``(n,)`` data points.
    k
        Number of neighbors the search will ask for; must be ``>= 1``.
    bounds
        Optional ``(min_bound, max_bound)`` from
        [`aabb`][ordito.bounds.aabb]. Pass it to reuse a reduction you already ran;
        otherwise it is computed here (one device reduction plus one readback). Trusted, not
        validated — but only the estimate depends on it, so a wrong box costs speed and not
        correctness, unlike the identically named argument of
        [`query_nearest`][ordito.neighbors.query_nearest].

    Returns
    -------
    float
        The estimated radius, or ``math.inf`` when no finite estimate is meaningful — ``n == 0``,
        ``k >= n`` (every point is a neighbor) or a degenerate box (all points coincident). The
        query kernels read ``math.inf`` as "one complete scan", which is the right answer in each
        of those cases.

    See Also
    --------
    [`query_nearest`][ordito.neighbors.query_nearest]
    [`aabb`][ordito.bounds.aabb]

    Examples
    --------
    The grid is flat, so the 2-D formula applies: ``sqrt((4 / 25) * 16 / pi)``. Asking for every
    point gives ``inf``, one complete scan:

    ```python
    import ordito as od

    points, _ = od.creation.grid(count=(5, 5), extents=(4.0, 4.0))  # unit spacing, 25 points
    print(f"{od.neighbors.knn_initial_radius(points, 4):.3f}")  # 0.903
    print(od.neighbors.knn_initial_radius(points, 25))  # inf
    ```
    """
    n = points.size
    if n == 0 or k >= n:
        return math.inf

    if bounds is None:
        bounds = od.bounds.aabb(points)
    lower, upper = (odt.vec3_floats(corner) for corner in bounds)
    extents = sorted((upper[axis] - lower[axis] for axis in range(3)), reverse=True)
    if extents[0] <= 0.0:
        return math.inf

    fill = k / n
    dimension = sum(extent > _FLAT_AXIS_FRACTION * extents[0] for extent in extents)
    if dimension == 3:
        volume = extents[0] * extents[1] * extents[2]
        return (3.0 * fill * volume / (4.0 * math.pi)) ** (1.0 / 3.0)
    if dimension == 2:
        return math.sqrt(fill * extents[0] * extents[1] / math.pi)
    return 0.5 * fill * extents[0]


@overload
def query_nearest(
    points: wp.array[wp.vec3],
    queries: wp.vec3,
    k: int,
    *,
    accelerator: wp.HashGrid | wp.Bvh | None = ...,
    backend: QueryBackend | None = ...,
    max_radius: float | wp.array[wp.float32] = ...,
    grid_bins: int | None = ...,
    leaf_size: int | None = ...,
    initial_radius: float | None = ...,
    bounds: tuple[wp.vec3, wp.vec3] | None = ...,
) -> tuple[odt.Array1dInt32, odt.Array1dFloat32]: ...
@overload
def query_nearest(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3] | wp.vec3,
    k: Literal[1] = 1,
    *,
    accelerator: wp.HashGrid | wp.Bvh | None = ...,
    backend: QueryBackend | None = ...,
    max_radius: float | wp.array[wp.float32] = ...,
    grid_bins: int | None = ...,
    leaf_size: int | None = ...,
    initial_radius: float | None = ...,
    bounds: tuple[wp.vec3, wp.vec3] | None = ...,
    # Rank 1, not 2: a single neighbour per query collapses the trailing axis away, whichever form
    # `queries` took. `scipy.spatial.KDTree.query` does the same at `k=1`.
) -> tuple[odt.Array1dInt32, odt.Array1dFloat32]: ...
@overload
def query_nearest(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    k: int,
    *,
    accelerator: wp.HashGrid | wp.Bvh | None = ...,
    backend: QueryBackend | None = ...,
    max_radius: float | wp.array[wp.float32] = ...,
    grid_bins: int | None = ...,
    leaf_size: int | None = ...,
    initial_radius: float | None = ...,
    bounds: tuple[wp.vec3, wp.vec3] | None = ...,
) -> tuple[odt.Array2dInt32, odt.Array2dFloat32]: ...
def query_nearest(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3] | wp.vec3,
    k: int = 1,
    *,
    accelerator: wp.HashGrid | wp.Bvh | None = None,
    backend: QueryBackend | None = None,
    max_radius: float | wp.array[wp.float32] = math.inf,
    grid_bins: int | None = None,
    leaf_size: int | None = None,
    initial_radius: float | None = None,
    bounds: tuple[wp.vec3, wp.vec3] | None = None,
) -> tuple[odt.Array2dInt32 | odt.Array1dInt32, odt.Array2dFloat32 | odt.Array1dFloat32]:
    """
    For each query center, find the ``k`` nearest data points.

    Iterative deepening: each query grows a search radius from ``initial_radius`` until its ``k``-th
    neighbour is closer than the radius, which certifies the row -- so the answer is exact and does
    not depend on ``backend``. The candidate row is register-resident for ``k <= 64``.

    !!! note "Which backend to use"
        With neither ``backend`` nor ``accelerator`` given, nor ``initial_radius`` or
        ``grid_bins``, the search is chosen by ``k`` and the sizes. On CUDA up to about a hundred
        thousand queries, and any number up to a quarter of the points, search a tree of boxes over
        runs of neighbouring points, which needs no radius and costs the same wherever the queries
        lie. Otherwise ``k == 1`` takes ``"bvh"``'s nearest-point descent on a cloud of up to about
        a million points (CUDA) or sixteen thousand (CPU), and everything else ``"hashgrid"``. That
        choice is the one to keep unless a structure is reused across calls.

        ``"hashgrid"`` is the faster broad phase for ``k > 1`` when the query scale matches the
        cloud's density, because ``initial_radius`` sets the cell width: the walk visits
        ``(2 ceil(r / cell) + 1) ** 3`` cells, so a radius **f** times too large costs ``f ** 3``.
        A row the walk cannot certify within a few cells is finished by a tree over the cloud
        rather than by a scan of every point: on CUDA the tree of boxes above, for ``k`` up to 64.
        On the CPU a row whose walk found points goes to the BVH's
        radius search, started where the walk stopped; a row whose first walks found nothing goes
        to a nearest-point descent of a point tree, whose cost does not grow with how far the query
        is from the cloud -- the answer itself at ``k == 1``, and the radius search's starting
        distance above it. So a query beside a sparse
        patch of the cloud, or far from it, costs a tree search. Clouds under 8192 points, and
        ``k`` above 64, finish such rows with an exact linear scan of the cloud instead.

        ``"bvh"`` has no cell width to get wrong, so it is the one to reach for when the query scale
        is far from the cloud's own density and no ``initial_radius`` can say it. Its own cost
        grows with ``k`` faster than the grid's. At ``k == 1`` it is not a radius search at all but
        a nearest-point descent of the tree, whose cost does not grow with the queries' distance
        from the cloud.

        Both are exact; this is a cost choice only. Reuse the structure across calls by passing it
        as ``accelerator`` when several queries share one cloud.

    Parameters
    ----------
    points
        ``(n,)`` data points.
    queries
        ``(m,)`` query centers as ``wp.array[wp.vec3]``, or a single ``wp.vec3``.
    k
        Number of neighbours per query, ``>= 1``.
    accelerator
        A prebuilt ``warp.HashGrid`` or ``warp.Bvh`` over ``points``, to reuse across queries. It
        selects the backend by its own type, so ``backend`` is redundant when this is given and
        raises if it names the other one. A hash grid passed here keeps its own ``cell_width``
        rather than one derived from ``initial_radius``.
    backend
        ``"hashgrid"`` or ``"bvh"``, when ``accelerator`` is ``None``; ``None`` (the default)
        chooses by ``k`` and the cloud's size, as the note above says.
    max_radius
        Stop deepening past this distance and leave the remaining slots unfilled (index ``-1``,
        distance ``inf``). Defaults to unbounded. A ``(m,)`` ``float32`` array gives each query
        its own (``(1,)`` for a single ``wp.vec3`` query); a negative entry fills nothing in its
        row. The rows inside a smaller radius are those a larger one finds, cut there.
    grid_bins
        Grid resolution when building a hash grid; ``None`` sizes it from the point count, as in
        [`hashgrid_from_points`][ordito.neighbors.hashgrid_from_points]. Ignored under
        ``backend="bvh"`` and whenever ``accelerator`` is given.
    leaf_size
        Maximum primitives per leaf when building a BVH; ``None`` picks it from the point count
        (larger leaves for larger clouds, where the walk is faster with them). Ignored whenever
        ``accelerator`` is given and at ``k == 1`` under ``backend="bvh"``, where the tree has one
        point a leaf. The ``"hashgrid"`` backend builds a BVH only on the CPU, to finish the rows
        its cell walk cannot certify.
    initial_radius
        First search radius. Defaults to
        [`knn_initial_radius`][ordito.neighbors.knn_initial_radius], which estimates it from the
        *cloud's* density -- so pass it explicitly when the queries are at a different scale, since
        under ``"hashgrid"`` this also sets the cell width. With the default, ``"hashgrid"`` and
        a million queries or more, the first walk starts instead at the fraction of the estimate
        that a sample of the queries needs, which is smaller on a surface sample; the cell width
        stays the estimate's. Either way the value affects speed only.
    bounds
        ``(min_bound, max_bound)`` of ``points``, to skip
        [`ordito.bounds.aabb`][ordito.bounds.aabb] and its readback. **Trusted, not validated, and
        not only a shortcut**: it also fixes the per-query radius at which a scan is provably
        complete, so a box that does not contain ``points`` can end the search early and leave
        slots unfilled (``-1`` and ``inf``) rather than merely running slower. Pass the real
        bounding box, or leave it ``None``. Neither this nor ``initial_radius`` is read by the
        ``k == 1`` BVH-backend query, which has no radius to deepen.

    Returns
    -------
    neighbor_indices, neighbor_distances
        ``(m, k)`` indices into ``points`` and ``(m, k)`` distances, each row sorted by increasing
        distance. A slot no neighbour was found for holds ``-1`` and
        ``inf``.

        The trailing axis collapses when there is only one of it, as
        [`scipy.spatial.KDTree.query`][] does: at ``k == 1`` the two are ``(m,)``, and for a single
        ``wp.vec3`` query they are ``(k,)``. The rank depends only on
        ``k`` and the form of ``queries``, never on whether an answer was found — an empty
        ``points`` or an empty ``queries`` returns the same rank a populated one would.

    Raises
    ------
    TypeError
        If ``max_radius`` is an array but not ``float32``.
    ValueError
        If ``k < 1``, ``max_radius < 0``, ``initial_radius < 0``, ``backend`` is neither name or
        contradicts the type of ``accelerator``, or ``max_radius`` is an array but not ``(m,)``.
    RuntimeError
        If ``points``, ``queries``, ``accelerator`` and a ``max_radius`` array are not all on one
        device.

    See Also
    --------
    [`knn_initial_radius`][ordito.neighbors.knn_initial_radius]
        The default first radius, and the one parameter worth passing by hand.
    [`query_ball`][ordito.neighbors.query_ball]
        A fixed radius rather than a fixed count.
    [`nearest_neighbor_distance`][ordito.neighbors.nearest_neighbor_distance]
        The ``k=2`` self-query, which is the cloud's spacing.
    [`hashgrid_from_points`][ordito.neighbors.hashgrid_from_points]
    [`bvh_from_points`][ordito.neighbors.bvh_from_points]
    [`scipy.spatial.KDTree.query`][]

    Examples
    --------
    At ``k == 1`` the result is ``(m,)``; the grid's centre is index 12 and its far corner 24:

    ```python
    import warp as wp

    import ordito as od

    points, _ = od.creation.grid(count=(5, 5), extents=(4.0, 4.0))  # unit spacing, 25 points
    queries = wp.array([[0.1, 0.2, 0.0], [2.0, 2.0, 1.0]], dtype=wp.vec3)
    indices, distances = od.neighbors.query_nearest(points, queries)
    print(indices.numpy().tolist())  # [12, 24]
    print(f"{distances.numpy()[0]:.4f}")  # 0.2236
    ```

    A larger ``k`` adds a trailing axis, and ``max_radius`` leaves the slots it cannot fill at
    ``-1`` and ``inf``:

    ```python
    import warp as wp

    import ordito as od

    points, _ = od.creation.grid(count=(5, 5), extents=(4.0, 4.0))  # unit spacing, 25 points
    queries = wp.array([[0.1, 0.2, 0.0], [2.0, 2.0, 1.0]], dtype=wp.vec3)
    indices, distances = od.neighbors.query_nearest(points, queries, k=3, max_radius=1.2)
    print(indices.shape)  # (2, 3)
    print(distances.numpy()[1].tolist())  # [1.0, inf, inf]
    ```
    """
    # Every kernel takes the radius as a bound and, per row, the smaller of it and the row's entry
    # (``kernel_neighbors.row_max_radius``); ``None`` is the empty array that leaves the bound.
    row_radii = max_radius if isinstance(max_radius, wp.array) else None
    bound = math.inf if isinstance(max_radius, wp.array) else float(max_radius)
    require_same_device(
        points=points, queries=queries, accelerator=accelerator, max_radius=row_radii
    )
    kind, resolved = _resolve_accelerator(accelerator, backend)
    if k < 1:
        raise ValueError("k must be >= 1")
    if bound < 0:
        raise ValueError("max_radius must be >= 0")
    if initial_radius is not None and initial_radius < 0:
        raise ValueError("initial_radius must be >= 0")
    unconfigured = (
        backend is None and accelerator is None and initial_radius is None and grid_bins is None
    )
    if k == 1 and unconfigured and _nearest_descends(points, _NEAREST_DESCENT_MAX_POINTS_CPU):
        # With nothing chosen for the grid, one nearest point is the point tree's descent below
        # the size where its build is the call (``_DESCENT_MAX_POINTS_CUDA``).
        kind = "bvh"

    device = points.device
    single_query = not isinstance(queries, wp.array)
    if single_query:
        queries = _launch.array([queries], dtype=wp.vec3, device=device)

    m = queries.size
    n = points.size
    if row_radii is not None:
        if row_radii.dtype != wp.float32:
            raise TypeError(f"a max_radius array must be float32, got {row_radii.dtype}")
        if row_radii.ndim != 1 or row_radii.size != m:
            raise ValueError(f"a max_radius array must be ({m},), got {row_radii.shape}")

    # Both degenerate inputs answer "every slot unfilled" over `(m, k)`, which is empty of its own
    # accord when there are no queries -- and both must go through the same shaping as the general
    # path, or `k == 1` comes back rank-2 here and rank-1 everywhere else.
    if m == 0 or n == 0:
        return _empty_nearest(m, k, single_query, device)

    # ``wp.empty``, not ``wp.full``: every row is written in full by the kernel, so pre-filling
    # here would be two wasted launches.
    neighbor_indices = odt.empty_2d((m, k), wp.int32, device=device)
    neighbor_distances = odt.empty_2d((m, k), wp.float32, device=device)
    is_cuda = wp.get_device(device).is_cuda
    if (
        unconfigured
        and is_cuda
        and k <= kernel_box_runs.MAX_NEIGHBORS
        and (m <= n // _KNN_POINTS_PER_QUERY or m <= _from_least_k(_KNN_RUNS_TO, k))
    ):
        _nearest_in_runs(
            points, queries, k, bound, row_radii, None, None, neighbor_indices, neighbor_distances
        )
        return _shape_nearest(neighbor_indices, neighbor_distances, k, single_query)
    if kind == "bvh" and k == 1:
        # One nearest point is a nearest-point descent of the tree: it needs no radius to deepen,
        # so neither the bounding box nor the density estimate (two reductions and their
        # readbacks) is computed, and a query far off the cloud costs what an on-surface one does.
        # The distances are the radius search's to the bit. One point a leaf when the call builds
        # the tree; a caller's tree is searched with whatever leaves it has.
        # The order is chosen before the tree is built, so the read it may take waits on no build.
        order, spread = search_order_and_spread(queries, points.size)
        _descend_to_nearest(
            points,
            cast("wp.Bvh | None", resolved),
            queries,
            bound,
            row_radii,
            order,
            spread,
            neighbor_indices,
            neighbor_distances,
        )
        return _shape_nearest(neighbor_indices, neighbor_distances, k, single_query)

    # The cell walks and the ball searches take scattered queries in a Hilbert order too, and from
    # fewer queries than the descent (``_KNN_ORDER_MIN_QUERIES``); the order's test rides on the
    # box's readback when the call reads the box.
    shares = (
        is_cuda
        and kind == "hashgrid"
        and k <= min(kernel_neighbors.KNN_ROW_BUCKETS[-1], n - 1)
        and m >= n // _KNN_POINTS_PER_QUERY
        and m >= _from_least_k(_KNN_SHARED_FROM, k)
    )
    order_from, order_always = _KNN_ORDER_MIN_QUERIES, _KNN_ORDER_ALWAYS_QUERIES_CUDA
    if shares:
        order_from = order_always = m
    if bounds is None:
        bounds, order = bounds_and_search_order(points, queries, order_from, order_always)
    else:
        order = search_order(queries, order_from, order_always)
    min_bound, max_bound = bounds
    estimated = initial_radius is None
    if initial_radius is None:
        initial_radius = knn_initial_radius(points, k, bounds=bounds)
    search = [points, queries]
    shared = [wp.int32(k), wp.float32(bound), row_radii, wp.float32(initial_radius)]
    outputs = [neighbor_indices, neighbor_distances]
    lanes = _nearest_row_lanes(k, m, device)
    if kind == "bvh":
        bvh = resolved if resolved is not None else _nearest_bvh(points, leaf_size)
        # The BVH follows an unbounded radius, so it needs no linear-scan cutover argument.
        _launch.launch(
            kernel_neighbors.bvh_nearest_kernel(k, per_row=row_radii is not None),
            dim=m * lanes,
            inputs=[
                *search,
                bvh.id,
                *shared,
                min_bound,
                max_bound,
                wp.int32(0),
                order,
                wp.int32(lanes),
                *outputs,
            ],
            device=device,
            block_dim=kernel_neighbors.nearest_row_block_dim(k, device),
        )
        return _shape_nearest(neighbor_indices, neighbor_distances, k, single_query)

    if resolved is None:
        bins = _resolve_grid_bins(grid_bins, n)
        cell_size = _knn_cell_size(initial_radius, min_bound, max_bound, bins)
        if grid_bins is None and k > 1:
            cell_size, bins = _knn_unfolded_grid(cell_size, min_bound, max_bound, bins, n)
        grid = hashgrid_from_points(points, cell_size, bins)
    else:
        grid = resolved
        cell_size = float(getattr(grid, "cell_width", initial_radius))
    # A row the cell walk cannot certify is *deferred* to a tree rather than finished by a linear
    # scan over the whole cloud. That scan runs on the row's one thread, so even a single such row
    # -- a query beside a sparse patch of a scanned cloud -- holds the launch for ``n`` point
    # tests, while a tree answers it in time that grows with the size of its answer's ball. So the
    # walk stays the fast path for queries on or near the cloud, and only the rows it gives up on
    # pay for a tree. The walk gives up at the same radius it hands over to the scan at: bringing
    # that in shortens a displaced row's walk, but it also defers the odd outlier of an on-surface
    # query set, and one deferred row pays for the whole tree. Above ``k == 1`` a row whose first
    # walks all came back empty is handed over before the costly widest ones
    # (``kernel_neighbors.FAR_AFTER_EMPTY_WALKS``).
    #
    # The tree's ball starts from what the walk learned, or from the nearest distance when it
    # learned nothing (``kernel_neighbors.DEFERRED_ROW``): grown from the query instead, a row off
    # the cloud doubles past the surface and encloses a cap of it several times the answer's. A
    # cloud smaller than ``_KNN_DEFER_MIN_POINTS`` and the global-row kernel past the largest
    # register bucket never defer above ``k == 1``.
    defer = k == 1 or (k <= kernel_neighbors.KNN_ROW_BUCKETS[-1] and n >= _KNN_DEFER_MIN_POINTS)
    # The deferral counters exist only when rows may be deferred; otherwise the kernel never
    # touches them and takes a null descriptor. Slot 0 counts ``DEFERRED_FAR_ROW`` rows, the only
    # kind at ``k == 1``, slot 1 ``DEFERRED_ROW`` rows.
    counters = (1 if k == 1 else 2) if defer else 0
    # The estimated initial radius models a solid cloud; a surface sample's neighbours sit several
    # times closer. So when the radius is the estimate, the walk's start is measured instead: one
    # short launch counts the neighbours of a strided sample of the rows, and the main launch
    # starts each row from a quantile of their histogram, read on the device
    # (``kernel_neighbors.knn_start_sample``). The cell width stays the estimate's. The histogram
    # takes the deferral counters' zeroed buffer, after them.
    sample = (
        estimated
        and (1 < k or shares)
        and k <= kernel_neighbors.KNN_ROW_BUCKETS[-1]
        and m >= _KNN_START_SAMPLE_MIN_QUERIES
    )
    deferred = None
    start_histogram = None
    if sample:
        scratch = _launch.zeros(
            counters + kernel_neighbors.START_BEYOND + 1, dtype=wp.int32, device=device
        )
        deferred = odt.as_dense(scratch[:counters]) if defer else None
        start_histogram = odt.as_dense(scratch[counters:])
        sample_rows = kernel_neighbors.START_SAMPLE_ROWS
        _launch.launch(
            kernel_neighbors.knn_start_sample,
            dim=sample_rows,
            inputs=[
                points,
                queries,
                grid.id,
                wp.int32(k),
                wp.float32(initial_radius),
                wp.int32(m // sample_rows),
                start_histogram,
            ],
            device=device,
        )
        # Queries off the cloud leave their warps nothing to share: one small read of the sample
        # spares them the pass, which would be a quarter of the call.
        if (
            k == 1
            and unconfigured
            and read_array(start_histogram)[-1] > _KNN_FAR_SHARE * sample_rows
        ):
            _descend_to_nearest(
                points,
                None,
                queries,
                bound,
                row_radii,
                order,
                0,
                neighbor_indices,
                neighbor_distances,
            )
            return _shape_nearest(neighbor_indices, neighbor_distances, k, single_query)
    elif defer:
        deferred = _launch.zeros(counters, dtype=wp.int32, device=device)
    start_mode = (
        kernel_neighbors.START_OFF if start_histogram is None else kernel_neighbors.START_SCALED
    )
    # On CUDA the runs answer a deferred row anywhere, so the walk need not try hard.
    late = kernel_neighbors.DEFER_LATE if defer else wp.int32(0)
    deferral = kernel_neighbors.DEFER_EARLY if defer and is_cuda else late
    if shares:
        # The warps answer the rows they can together.
        left_count = _launch.zeros(2, dtype=wp.int32, device=device)
        left = _launch.empty(m, dtype=wp.int32, device=device)
        block = kernel_neighbors.SHARED_NEAREST_BLOCK_DIM
        _launch.launch(
            kernel_neighbors.shared_nearest_kernel(k),
            dim=_launch.whole_blocks(m, block),
            inputs=[
                *search,
                grid.id,
                *shared,
                min_bound,
                max_bound,
                start_mode,
                start_histogram,
                order,
                left_count,
                left,
                *outputs,
            ],
            device=device,
            block_dim=block,
        )
        # The size of the next launch, which is only known here, and whether crowds caused it.
        n_left, crowded = (int(count) for count in read_values(left_count, 0, 2))
        if n_left == 0:
            return _shape_nearest(neighbor_indices, neighbor_distances, k, single_query)
        left = _launch.view(left, 0, n_left)
        walk_share = next((most for to_k, most in _KNN_WALK_LEFT_SHARES if k <= to_k), 0.0)
        if n_left > walk_share * m or crowded:
            # The queries' order is the points' own when they are the same points.
            ordered = _is_same_array(queries, points) and crowded <= _KNN_CROWDED_SHARE * m
            _nearest_in_runs(
                points,
                queries,
                k,
                bound,
                row_radii,
                left,
                order if ordered else None,
                neighbor_indices,
                neighbor_distances,
            )
            return _shape_nearest(neighbor_indices, neighbor_distances, k, single_query)
        m, order = n_left, left
        lanes = _nearest_row_lanes(k, m, device)
        deferral = late
    _launch.launch(
        kernel_neighbors.hashgrid_nearest_kernel(k),
        dim=m * lanes,
        inputs=[
            *search,
            grid.id,
            *shared,
            wp.float32(_knn_widest_grid_radius(cell_size, n)),
            min_bound,
            max_bound,
            deferral,
            start_mode,
            start_histogram,
            order,
            wp.int32(lanes),
            deferred,
            *outputs,
        ],
        device=device,
        block_dim=kernel_neighbors.nearest_row_block_dim(k, device),
    )
    if deferred is not None:
        _finish_deferred_nearest(
            points,
            queries,
            k,
            bound,
            row_radii,
            initial_radius,
            (min_bound, max_bound),
            leaf_size,
            m,
            order,
            deferred,
            neighbor_indices,
            neighbor_distances,
        )
    return _shape_nearest(neighbor_indices, neighbor_distances, k, single_query)


def _descend_to_nearest(
    points: wp.array[wp.vec3],
    tree: wp.Bvh | None,
    queries: wp.array[wp.vec3],
    max_radius: float,
    row_radii: wp.array[wp.float32] | None,
    order: wp.array[wp.int32] | None,
    spread: int,
    neighbor_indices: odt.Array2dInt32,
    neighbor_distances: odt.Array2dFloat32,
) -> None:
    """
    Answer a ``k = 1`` search by the point tree's descent, the queries taken in ``order``.

    ``tree`` is built over ``points`` when not supplied, with one point a leaf. ``order`` and
    ``spread`` are ``search_order_and_spread``'s.
    """
    device = points.device
    if tree is None:
        tree = bvh_from_points(points, leaf_size=1)
    m = queries.size
    lanes = _launch.walk_lanes(m, device, tree_items=spread)
    _launch.launch(
        kernel_neighbors.query_nearest_via_bvh,
        dim=m * lanes,
        inputs=[
            tree.id,
            points,
            queries,
            wp.float32(max_radius),
            row_radii,
            order,
            wp.int32(lanes),
        ],
        outputs=[neighbor_indices, neighbor_distances],
        device=device,
        block_dim=kernel_neighbors.descent_block_dim(m, device),
    )


def _from_least_k(gates: tuple[tuple[int, int], ...], k: int) -> int:
    """Return the query count of the first of ``gates``' ``(k, m)`` pairs that ``k`` reaches."""
    return next(most for least_k, most in gates if k >= least_k)


def _is_same_array(a: wp.array[wp.vec3], b: wp.array[wp.vec3]) -> bool:
    """Whether two arrays are one buffer read the same way."""
    return a.ptr == b.ptr and a.size == b.size and a.strides == b.strides


def _nearest_in_runs(  # cuda only
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    k: int,
    max_radius: float,
    row_radii: wp.array[wp.float32] | None,
    rows: wp.array[wp.int32] | None,
    point_order: wp.array[wp.int32] | None,
    neighbor_indices: odt.Array2dInt32,
    neighbor_distances: odt.Array2dFloat32,
) -> None:
    """
    Answer ``rows`` of a k-nearest search, or every one for ``None``, a warp a row.

    Over a tree of boxes over runs of the points (``kernels/algorithms/box_runs``), which is built
    here: ``point_order`` is the points' space-filling order where the caller has it. ``row_radii``
    is [`query_nearest`][ordito.neighbors.query_nearest]'s per-row radius, or ``None``.
    """
    if point_order is None and points.size >= _RUNS_ORDER_POINTS_FROM:
        point_order = robust_curve_order(points, even=True)
    tree = point_runs(points, point_order)
    if rows is None:
        rows = point_order if _is_same_array(queries, points) else search_order(queries)
    m = queries.size if rows is None else rows.size
    _launch.launch(
        kernel_box_runs.nearest_in_runs_kernel(k),
        dim=m * kernel_box_runs.RUN_ITEMS,
        inputs=[*tree, queries, rows, wp.int32(k), wp.float32(max_radius), row_radii],
        outputs=[neighbor_indices, neighbor_distances],
        device=points.device,
    )


def _nearest_row_lanes(k: int, m: int, device: wp.DeviceLike) -> int:
    """
    Threads a query for a k-NN launch over ``m`` queries (``_launch.walk_lanes``).

    The more slots a register row has, the fewer threads fill the device, so the budget follows the
    row bucket ``k`` falls in; past the largest bucket the row lives in the output arrays and the
    kernel takes the general budget.
    """
    threads = _launch.WALK_THREADS
    if k <= 24:
        threads = _launch.WALK_THREADS_NARROW
    elif k <= kernel_neighbors.KNN_ROW_BUCKETS[-1]:
        threads = _launch.WALK_THREADS_WIDE_ROW
    return _launch.walk_lanes(m, device, threads)


def _finish_deferred_nearest(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    k: int,
    max_radius: float,
    row_radii: wp.array[wp.float32] | None,
    initial_radius: float,
    bounds: tuple[wp.vec3, wp.vec3],
    leaf_size: int | None,
    m: int,
    order: wp.array[wp.int32] | None,
    deferred: wp.array[wp.int32],
    neighbor_indices: odt.Array2dInt32,
    neighbor_distances: odt.Array2dFloat32,
) -> None:
    """
    Answer the rows the grid deferred, by a tree over the cloud.

    One readback of the counters decides which trees to build, since each is a build over the
    whole cloud: a query set the grid certified in full pays only that read. On CUDA one tree of
    boxes over runs of the points answers every kind (``_nearest_in_runs``). On the CPU a row
    whose walk held a point goes to the BVH's ball search seeded from the walk; a row with no point
    inside the walk goes to a nearest-point descent of a point tree with one point a leaf -- the
    whole answer at ``k = 1``, the ball's seed above it, walked over the same tree. ``row_radii``
    is [`query_nearest`][ordito.neighbors.query_nearest]'s per-row radius, or ``None``; ``order``
    the ``m`` rows the grid's walk took, in its order, which the finishing searches keep (every row
    in turn when ``None``).
    """
    # The one sync deferral adds, and it decides whether a whole-cloud build is needed.
    if k == 1:
        far, seeded = int(read_scalar(deferred, 0)), 0
    else:
        far, seeded = (int(count) for count in read_values(deferred, 0, 2))
    if seeded == 0 and far == 0:
        return
    device = points.device
    if wp.get_device(device).is_cuda:
        rows = _launch.empty(far + seeded, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_neighbors.list_deferred_rows,
            dim=m,
            inputs=[order, neighbor_indices],
            outputs=[_launch.zeros(1, dtype=wp.int32, device=device), rows],
            device=device,
        )
        _nearest_in_runs(
            points,
            queries,
            k,
            max_radius,
            row_radii,
            rows,
            None,
            neighbor_indices,
            neighbor_distances,
        )
        return
    if k == 1:
        # Every ``k = 1`` deferral is far: a nearest point inside the walk certifies the row.
        tree = bvh_from_points(points, leaf_size=1)
        lanes = _launch.walk_lanes(m, device)
        _launch.launch(
            kernel_neighbors.nearest_point_via_bvh,
            dim=m * lanes,
            inputs=[
                tree.id,
                points,
                queries,
                wp.float32(max_radius),
                row_radii,
                order,
                wp.int32(lanes),
            ],
            outputs=[neighbor_indices, neighbor_distances],
            device=device,
        )
        return
    kernel = kernel_neighbors.bvh_deferred_kernel(k)
    # The tree objects, not their ids: a ``wp.Bvh`` frees its device tree when it is collected,
    # which would be before the launch that reads it.
    finishes: list[tuple[wp.Bvh, object]] = []
    if seeded:
        finishes.append((_nearest_bvh(points, leaf_size), kernel_neighbors.DEFERRED_ROW))
    if far:
        finishes.append((bvh_from_points(points, leaf_size=1), kernel_neighbors.DEFERRED_FAR_ROW))
    lanes = _nearest_row_lanes(k, m, device)
    for tree, finish in finishes:
        _launch.launch(
            kernel,
            dim=m * lanes,
            inputs=[
                points,
                queries,
                tree.id,
                wp.int32(k),
                wp.float32(max_radius),
                row_radii,
                wp.float32(initial_radius),
                bounds[0],
                bounds[1],
                finish,
                order,
                wp.int32(lanes),
                neighbor_indices,
                neighbor_distances,
            ],
            device=device,
            block_dim=kernel_neighbors.nearest_row_block_dim(k, device),
        )


def _resolve_grid_bins(grid_bins: int | None, n: int) -> int:
    """
    Resolve the hash-grid resolution: ``grid_bins`` itself, or the point-count default at ``None``.

    The default is the smallest multiple of ``_GRID_BINS_STEP`` whose cube holds
    ``_GRID_BINS_PER_POINT`` bins a point, clamped to ``[_GRID_BINS_MIN, _GRID_BINS_MAX]``.
    """
    if grid_bins is not None:
        return int(grid_bins)
    side = math.ceil((_GRID_BINS_PER_POINT * n) ** (1.0 / 3.0) / _GRID_BINS_STEP) * _GRID_BINS_STEP
    return min(max(side, _GRID_BINS_MIN), _GRID_BINS_MAX)


def _knn_cell_size(
    initial_radius: float, min_bound: wp.vec3, max_bound: wp.vec3, grid_bins: int
) -> float:
    """
    Hash-grid cell width for a k-NN search starting at ``initial_radius``.

    **This width, not the deepening ladder's starting radius, is what actually governs the cost of a
    hash-grid k-NN search.** Too narrow a cell and a query abandons the grid for an exact linear
    scan of the whole cloud; too wide and every cell probe scans far more points than it needs to.
    The true optimum depends on how far the query points sit from the data cloud, which the cloud's
    own density says nothing about -- so this uses a simple, safe default, bounded between one grid
    period and the cloud's full extent. The failure mode of a bad width is a slower query, never a
    wrong one: every row still certifies itself.

    **An automatic query-aware width was built, measured and declined -- on its cost, not its
    accuracy. Do not re-propose it without making the probe cheaper.** The missing term really is
    the query displacement, and a cheap probe recovers it: brute-force the nearest distance for a
    small query subsample against a small subsample of the cloud, subtract *that subsample's* own
    expected spacing (``knn_initial_radius(subsample, 1)`` -- without this correction the estimate
    inherits the subsample's sparsity and over-widens severalfold at the near end), and add
    ``knn_initial_radius(points, k)``. It is sound: near-neutral where nothing was wrong, several
    times faster through the middle band of displacements, and better than ``backend="bvh"`` there
    too. Two things sink it as a *default*. The probe is itself a few slices, copies, a launch and a
    reduction, which on its own doubles the on-surface call that is the benchmarked operating point;
    and at a large displacement a wide cell is a loss, because by then abandoning the grid for the
    linear scan is genuinely the right algorithm. A gate for either would have to decide *without*
    the probe, which is the thing that cannot be done cheaply.

    The lever that remains is the public one: pass ``initial_radius=`` when the caller knows the
    scale, which is what ``metrics.chamfer_points_to_points`` already does by seeding its backward
    search from the forward half's answer.

    A block-cooperative walk (one warp per query) is separately refuted here. The grid walk itself
    cannot be split across lanes at all -- ``wp.HashGrid`` exposes no per-cell entry point -- and
    the linear-scan fallback, which can, is not load-imbalanced in the regime that costs: once the
    displacement is large enough to trigger it, nearly every row takes it and the launch is
    uniformly expensive rather than held up by stragglers.
    """
    lower, upper = odt.vec3_floats(min_bound), odt.vec3_floats(max_bound)
    extent = max(upper[axis] - lower[axis] for axis in range(3))
    if extent <= 0.0:
        # Every point is at the same position, so any positive width buckets them together.
        return 1.0
    # Lower bound ``extent / grid_bins`` keeps the cloud inside one period of the spatial hash;
    # upper bound ``extent`` keeps a huge ``initial_radius`` (``k >= n`` gives ``inf``) finite.
    return min(max(initial_radius, extent / grid_bins), extent)


def _knn_unfolded_grid(
    cell_size: float, min_bound: wp.vec3, max_bound: wp.vec3, grid_bins: int, n: int
) -> tuple[float, int]:
    """
    Grow the default hash-grid bins so no ``k > 1`` walk from inside the cloud wraps a period.

    ``wp.HashGrid`` folds cell coordinates modulo its bins, so a walk whose cells run past one
    period of the table also enumerates a cell a period away. With the cloud filling the period (a
    cell at the ``extent / grid_bins`` floor, where a solid cloud's small-``k`` estimate lands) a
    walk stepping off one face read the opposite face's points; an unfilled row took one as its
    ``k``-th distance and was deferred with a ball of the cloud's width (a 1 M uniform cube at
    ``k = 2``: 278 ms instead of 1.3; at ``k = 7`` with a small ``initial_radius``, 3 s instead of
    3 ms). The cloud spans up to ``extent / cell + 1`` cells and a walk no wider than
    ``_knn_widest_grid_radius`` reaches its span (rounded up) plus one cell past either face; the
    bins grow to hold them all (no further: the table's build is the cost, about 0.1 ms from 128
    to 160 bins), and past ``_GRID_BINS_MAX`` the cell widens instead. A ``k = 1`` row is filled
    by any one point, so a folded one cannot strand it, and those searches keep the grid as it
    was.

    Measured against the alternatives, each of which slowed the searches it did not fix: widening
    the cell to fit cost 0.84-0.91x on ``k = 2 .. 7`` ``lucy`` queries (those sit at the floor too
    and a wider cell loads more points a walk), and filtering the walks' far candidates in the
    kernel cost 0.39-0.53x on ``k = 1`` queries off a 1 M cube, whose far rows the folded points
    hand over early.
    """
    lower, upper = odt.vec3_floats(min_bound), odt.vec3_floats(max_bound)
    extent = max(upper[axis] - lower[axis] for axis in range(3))
    reach = 2 * (math.ceil(_knn_walk_span(n)) + 1)
    needed = math.ceil(extent / cell_size) + 1 + reach
    if needed <= grid_bins:
        return cell_size, grid_bins
    if needed <= _GRID_BINS_MAX:
        return cell_size, needed
    return max(cell_size, extent / max(grid_bins - 1 - reach, 1)), grid_bins


def _knn_widest_grid_radius(cell_size: float, n: int) -> float:
    """
    Radius past which an exact linear scan beats widening the hash-grid walk.

    ``wp.hash_grid_query`` visits ``(2 ceil(r / cell) + 1) ** 3`` cells, and each visit is a hash
    plus two dependent, uncoalesced global loads. The linear scan it falls back to is the opposite:
    every thread in a warp reads the *same* ``points[j]``, so it streams out of L2 as a broadcast.
    One cell probe costs on the order of ``_CELL_PROBE_POINTS`` point tests, which makes the
    break-even span grow as ``n ** (1/3)`` -- a small cloud needs only one cell of slack, a much
    larger one several. A fixed span gets one of those two badly wrong.
    """
    return _knn_walk_span(n) * cell_size


def _knn_walk_span(n: int) -> float:
    """Widest hash-grid walk radius in cells, for ``n`` points (see ``_knn_widest_grid_radius``)."""
    span = 0.5 * ((n / _CELL_PROBE_POINTS) ** (1.0 / 3.0) - 1.0)
    # Never below one cell: the 3x3x3 walk is what the grid was built for and is cheap at any n.
    return max(span, 1.0)


def _empty_nearest(
    m: int, k: int, single_query: bool, device: wp.DeviceLike
) -> tuple[odt.Array2dInt32 | odt.Array1dInt32, odt.Array2dFloat32 | odt.Array1dFloat32]:
    """
    Build the result rows for a query that can find nothing: every slot unfilled.

    Serves both degenerate inputs -- no data points, and no queries at all, where ``m`` is zero and
    the two buffers come out empty. Shapes through
    [`_shape_nearest`][ordito.neighbors._shape_nearest] rather than returning rank-2 directly, so
    that the rank a caller sees does not depend on whether the answer happened to be empty.
    """
    neighbor_indices = _launch.full((m, k), -1, dtype=wp.int32, device=device)
    neighbor_distances = _launch.full((m, k), math.inf, dtype=wp.float32, device=device)
    return _shape_nearest(neighbor_indices, neighbor_distances, k, single_query)


def _shape_nearest(
    neighbor_indices: odt.ArrayNdInt32,
    neighbor_distances: odt.ArrayNdFloat32,
    k: int,
    single_query: bool,
) -> tuple[odt.Array2dInt32 | odt.Array1dInt32, odt.Array2dFloat32 | odt.Array1dFloat32]:
    """Collapse the ``(m, k)`` result to the rank the caller's ``queries`` / ``k`` imply."""
    if k == 1:
        return (
            cast(odt.Array1dInt32, neighbor_indices.reshape(-1)),
            cast(odt.Array1dFloat32, neighbor_distances.reshape(-1)),
        )
    if single_query:
        return (
            cast(odt.Array1dInt32, neighbor_indices[0]),
            cast(odt.Array1dFloat32, neighbor_distances[0]),
        )
    return odt.as_array2d(neighbor_indices, wp.int32), odt.as_array2d(
        neighbor_distances, wp.float32
    )


def _resolve_accelerator(
    accelerator: wp.HashGrid | wp.Bvh | None, backend: QueryBackend | None
) -> tuple[QueryBackend, wp.HashGrid | wp.Bvh | None]:
    """
    Settle ``backend`` against ``accelerator``, the one new failure mode the merged API has.

    ``backend`` is ``None`` rather than ``"hashgrid"`` in the signatures so that "not passed" is
    distinguishable from "passed as hashgrid": a caller who hands over a ``wp.Bvh`` and nothing else
    must not be told it contradicts a default they never wrote. The *effective* default here is
    ``"hashgrid"``, and it applies only when no accelerator is given; ``query_nearest`` turns it to
    ``"bvh"`` for an unconfigured ``k == 1`` search below its size gate.

    A prebuilt accelerator already knows what it is, so it wins the dispatch -- but a ``backend``
    that names the other one is a mistake in the call rather than a preference to be silently
    dropped, and it raises.
    """
    if accelerator is None:
        if backend is None:
            return "hashgrid", None
        if backend not in ("hashgrid", "bvh"):
            raise ValueError(f'backend must be "hashgrid" or "bvh", got {backend!r}')
        return backend, None

    inferred: QueryBackend = "hashgrid" if isinstance(accelerator, wp.HashGrid) else "bvh"
    if backend is not None and backend != inferred:
        raise ValueError(
            f"backend={backend!r} contradicts the accelerator passed, which is a "
            f"{type(accelerator).__name__} ({inferred!r}). Pass one or the other."
        )
    return inferred, accelerator


def query_weighted_nearest(
    points: wp.array[wp.vec3],
    weights: wp.array[wp.float32],
    queries: wp.array[wp.vec3],
    *,
    max_weight: float | None = None,
    accelerator: wp.Bvh | None = None,
    leaf_size: int | None = None,
) -> tuple[wp.array[wp.int32], wp.array[wp.float32]]:
    """
    Nearest site under the weighted distance ``|p - q| - w(p)``.

    Each site carries a radius, and the winner is the one whose *surface* is closest rather than
    whose centre is -- the additively weighted (Apollonius) nearest-neighbour query, which is what
    picks the influencing site when the sites have different scales: a sphere set, a level-of-detail
    cluster, a set of samples with per-sample confidence. Plain
    [`query_nearest`][ordito.neighbors.query_nearest] is the ``w = 0`` case, and the two
    genuinely differ -- on a random 40-site cloud, 1 query in 6 had a different winner.

    Parameters
    ----------
    points
        ``(n,)`` site positions.
    weights
        ``(n,)`` per-site weights, subtracted from the distance. Larger wins ties of distance; may
        be negative, which pushes a site away.
    queries
        ``(m,)`` query positions.
    max_weight
        An **upper bound** on ``weights``, which is what makes the search prunable. ``None`` reduces
        ``weights`` on the device and reads the maximum back (one readback), so pass it when the
        bound is already known -- a radius cap, or a previous call's reduction.
    accelerator
        A prebuilt ``wp.Bvh`` over ``points``, to reuse across queries. Spelled the way the four
        [`query_ball`][ordito.neighbors.query_ball] /
        [`query_nearest`][ordito.neighbors.query_nearest] entry points spell it, but with no
        ``backend`` beside it: this query has only the BVH broad phase, so there is nothing to
        select between.
    leaf_size
        Maximum primitives per BVH leaf when one is built here; ``None`` picks it from the point
        count, as [`query_nearest`][ordito.neighbors.query_nearest] does.

    Returns
    -------
    index, weighted_distance
        ``(m,)`` winning site per query and its ``|p - q| - w(p)``, which is **negative** wherever a
        query lies inside a site's radius. A query with no site at all (an empty cloud) reports
        ``-1`` and ``inf``.

    Raises
    ------
    ValueError
        If ``weights`` does not have one entry per point.
    RuntimeError
        If ``points``, ``weights``, ``queries`` and ``accelerator`` are not all on one device.

    Notes
    -----
    ``max_weight`` is trusted, not checked: a bound *smaller* than some weight can silently prune
    the true winner, and verifying it would cost the very reduction the parameter exists to avoid.
    The default is therefore the safe one.

    Exactness is the same argument the k-NN queries use, with the weight folded in: a site outside
    the cube of half-extent ``r`` is farther than ``r``, so it scores worse than ``r - max_weight``,
    and a best score at or below that bound cannot be beaten. Unlike a plain nearest query this
    means the search radius must exceed the answer's distance *by the weight range*, so a wide
    weight distribution costs more scans than a narrow one.

    See Also
    --------
    [`query_nearest`][ordito.neighbors.query_nearest]
        The unweighted query, and the ``k > 1`` form. This one answers ``k = 1`` only, because no
        caller has needed more.

    Examples
    --------
    The site at ``x = 3`` has weight ``2.5``, so from ``x = 1`` it scores ``2 - 2.5 = -0.5`` and
    beats the unweighted site at distance 1; from ``x = -1`` it does not:

    ```python
    import warp as wp

    import ordito as od

    points = wp.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=wp.vec3)
    weights = wp.array([0.0, 2.5], dtype=wp.float32)
    queries = wp.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=wp.vec3)
    index, weighted_distance = od.neighbors.query_weighted_nearest(points, weights, queries)
    print(index.numpy().tolist())  # [1, 0]
    print(weighted_distance.numpy().tolist())  # [-0.5, 1.0]
    print(od.neighbors.query_nearest(points, queries)[0].numpy().tolist())  # [0, 0]
    ```
    """
    require_same_device(points=points, weights=weights, queries=queries, accelerator=accelerator)
    device = points.device
    n = points.size
    m = queries.size
    if weights.size != n:
        raise ValueError("weights must have one entry per point")

    if m == 0:
        return (
            _launch.empty(0, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=wp.float32, device=device),
        )
    if n == 0:
        return (
            _launch.full(m, -1, dtype=wp.int32, device=device),
            _launch.full(m, float("inf"), dtype=wp.float32, device=device),
        )

    if accelerator is None:
        accelerator = _nearest_bvh(points, leaf_size)
    if max_weight is None:
        max_weight = float(od.reduce.max(weights))
    min_bound, max_bound = od.bounds.aabb(points)
    # First radius: the mean spacing's own estimate plus the weight bound, since a query cannot be
    # certified below it however close its winner is.
    initial_radius = knn_initial_radius(points, 1, bounds=(min_bound, max_bound)) + max(
        max_weight, 0.0
    )

    out_indices = _launch.empty(m, dtype=wp.int32, device=device)
    out_distances = _launch.empty(m, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_neighbors.query_weighted_nearest_neighbors,
        dim=m,
        inputs=[
            points,
            weights,
            queries,
            accelerator.id,
            wp.float32(max_weight),
            wp.float32(initial_radius),
            min_bound,
            max_bound,
            out_indices,
            out_distances,
        ],
        device=device,
    )
    return out_indices, out_distances


def _nearest_bvh(points: wp.array[wp.vec3], leaf_size: int | None) -> wp.Bvh:
    """Build the BVH a nearest query walks, at ``leaf_size`` or the point count's gated leaf."""
    if leaf_size is None:
        n = points.size
        leaf_size = next(
            (size for below, size in _NEAREST_LEAF_SIZES if n < below), _NEAREST_LEAF_SIZE_LARGE
        )
    return bvh_from_points(points, leaf_size)


def nearest_neighbor_distance(points: wp.array[wp.vec3]) -> wp.array[wp.float32]:
    """
    Distance from each point to the closest *other* point of the same cloud.

    The standard scale estimate for an unstructured cloud, and what a sampling-driven parameter is
    normally derived from: the mean of this array is the cloud's mean spacing, which is how
    [`ball_pivoting`][ordito.reconstruction.ball_pivoting] guesses its ball radius and how
    [`screened_poisson`][ordito.reconstruction.screened_poisson] caps its octree depth. The
    ``k=2`` self-query's second column: each point's nearest neighbour other than itself.

    Parameters
    ----------
    points
        ``(n,)`` point positions.

    Returns
    -------
    wp.array[wp.float32]
        ``(n,)`` distances on ``points.device``. Zero where two points coincide exactly.

    Notes
    -----
    A cloud of fewer than two points has no answer, and this reports ``inf`` for every entry —
    the value [`query_nearest`][ordito.neighbors.query_nearest] already uses for a slot it
    could not fill. Open3D's ``compute_nearest_neighbor_distance`` reports ``0.0`` in that one
    case; on any cloud of two or more points the two agree, because every point then has a nearest
    neighbour. The distances are ``float32`` (``wp.length``), so they can differ from a
    ``float64`` reference in the last digits.

    See Also
    --------
    [`query_nearest`][ordito.neighbors.query_nearest]
        The underlying query; call it directly to reuse a BVH across several queries of one cloud.
    [`ordito.points.farthest_point_sample`][ordito.points.farthest_point_sample]

    Examples
    --------
    Two pairs of points, one unit and one half unit apart:

    ```python
    import warp as wp

    import ordito as od

    points = wp.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 0.5]], dtype=wp.vec3
    )
    print(od.neighbors.nearest_neighbor_distance(points).numpy().tolist())  # [1.0, 1.0, 0.5, 0.5]
    ```
    """
    device = points.device
    n = points.size
    if n < 2:
        return _launch.full(n, math.inf, dtype=wp.float32, device=device)

    if _nearest_descends(points, _SELF_DESCENT_MAX_POINTS_CPU):
        distances, _tree = _nearest_other_distances(points)
        return distances
    _indices, distances = query_nearest(points, points, k=2)
    # Column 1 of the ``(n, 2)`` table, which is a *strided* view -- so it is copied into a dense
    # buffer rather than returned, both because callers expect a plain ``wp.array`` and because a
    # strided array is the shape that silently corrupts a downstream Python-scope gather.
    nearest = _launch.empty(n, dtype=wp.float32, device=device)
    _launch.copy(nearest, distances[:, 1])
    return nearest


def closest_pair(points: wp.array[wp.vec3]) -> tuple[int, int, float]:
    """
    Find the two closest points of a cloud, and the distance between them.

    The global minimum of
    [`nearest_neighbor_distance`][ordito.neighbors.nearest_neighbor_distance], with the partner
    recovered: the same per-point search, reduced instead of returned.
    Answers "does this cloud contain a near-duplicate, and where" in one call, which is the question
    a tolerance for
    [`ordito.points.point_duplicate_mask`][ordito.points.point_duplicate_mask] is normally chosen
    from.

    Parameters
    ----------
    points
        ``(n,)`` point positions, ``n >= 2``.

    Returns
    -------
    index_a, index_b, distance
        The two point indices — ``index_a < n``, ``index_b`` its nearest neighbour — and their
        Euclidean distance, all as Python scalars.

    Raises
    ------
    ValueError
        If ``points`` holds fewer than two points, which have no pair.

    Notes
    -----
    Ties are broken toward the **lowest** ``index_a``: the reduction is a ``min`` over one ``int64``
    per point holding the distance in the high half and the index in the low, so a shorter distance
    wins and an equal distance defers to the smaller index. Exact duplicates therefore report the
    first duplicated point at distance ``0.0``.

    One host readback, of two elements: the reduction's result and ``index_b``. No per-point
    table is written or moved across the bus. ``index_b`` differs from ``index_a`` even where
    the two coincide.

    See Also
    --------
    [`nearest_neighbor_distance`][ordito.neighbors.nearest_neighbor_distance]
        The per-point form, when every distance is wanted rather than the smallest.
    [`ordito.points.point_duplicate_mask`][ordito.points.point_duplicate_mask]
        Exact coincidence rather than proximity, and a mask rather than one pair.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    points = wp.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 0.5]], dtype=wp.vec3
    )
    print(od.neighbors.closest_pair(points))  # (2, 3, 0.5)
    ```
    """
    n = points.size
    if n < 2:
        raise ValueError("closest_pair needs at least two points")

    device = points.device
    n_blocks = kernel_reduce.blocks_1d(n)
    result = _launch.full(3, INT64_MAX, dtype=wp.int64, device=device)
    if _nearest_descends(points, _SELF_DESCENT_MAX_POINTS_CPU):
        distances, tree = _nearest_other_distances(points)
        kernel = kernel_neighbors.closest_pair_key
        inputs = [tree.id, points, distances]
    else:
        indices, distances = query_nearest(points, points, k=2)
        # Column 1 of the table, as strided views -- column 0 is each point itself. The kernel
        # only indexes them, so neither needs a dense copy.
        kernel = kernel_neighbors.nearest_key_pair
        inputs = [distances[:, 1], indices[:, 1]]
    _launch.launch_tiled(
        kernel, dim=n_blocks, inputs=[*inputs, n_blocks, result], block_dim=TILE_1D, device=device
    )
    key, index_b = (int(value) for value in read_values(result, 0, 2))
    # The key's high half is the distance's own float32 bits, so it decodes on the host for free.
    distance = float(np.array([key >> 32], dtype=np.uint32).view(np.float32)[0])
    return key & 0xFFFFFFFF, index_b, distance


def _nearest_other_distances(points: wp.array[wp.vec3]) -> tuple[wp.array[wp.float32], wp.Bvh]:
    """
    Each point's distance to its nearest other point, and the point tree that answered it.

    One descent a point over a tree with one point a leaf, never accepting the point itself: a
    ``k=2`` self-query's second column without the first, the table or the grid search's sizing.
    """
    device = points.device
    n = points.size
    tree = bvh_from_points(points, leaf_size=1)
    distances = _launch.empty(n, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_neighbors.nearest_other_distances,
        dim=n,
        inputs=[tree.id, points],
        outputs=[distances],
        device=device,
        block_dim=kernel_neighbors.descent_block_dim(n, device),
    )
    return distances, tree


def mutual_nearest(
    a: wp.array[wp.vec3], b: wp.array[wp.vec3]
) -> tuple[odt.Array1dInt32, odt.Array1dInt32, odt.Array1dFloat32]:
    """
    Pairs of points of two clouds that are each other's nearest neighbour, and their distances.

    Point ``a[i]`` and point ``b[j]`` pair when ``b[j]`` is the nearest point of ``b`` to
    ``a[i]`` and ``a[i]`` the nearest point of ``a`` to ``b[j]``. Each point is in at most one
    pair, so the pairs are a one-to-one correspondence between subsets of the two clouds: the
    usual filter on putative matches before a rigid fit (mutual, or reciprocal, nearest
    neighbours).

    Parameters
    ----------
    a
        ``(n_a,)`` first cloud.
    b
        ``(n_b,)`` second cloud.

    Returns
    -------
    a_indices, b_indices, distances
        ``(n_pairs,)`` ``wp.int32`` indices into ``a`` (ascending) and into ``b``, and the
        ``(n_pairs,)`` ``wp.float32`` Euclidean distance of each pair. Empty when either cloud
        is.

    Raises
    ------
    RuntimeError
        If ``a`` and ``b`` are not on one device.

    Notes
    -----
    Two nearest-neighbour searches, one each way (the ``k=1`` search of
    [`query_nearest`][ordito.neighbors.query_nearest]), then one pass keeping the pairs that
    agree. Where a point's nearest neighbour is tied, the query's choice among the tied points
    decides whether it pairs.

    See Also
    --------
    [`query_nearest`][ordito.neighbors.query_nearest]
        The one-way nearest neighbours.
    [`ordito.registration.procrustes`][ordito.registration.procrustes]
        The rigid fit to the pairs.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    a = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=wp.vec3)
    b = wp.array([[0.1, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=wp.vec3)
    a_indices, b_indices, distances = od.neighbors.mutual_nearest(a, b)
    print(a_indices.numpy().tolist(), b_indices.numpy().tolist())  # [0, 2] [0, 1]
    print([round(float(d), 3) for d in distances.numpy()])  # [0.1, 1.0]
    ```
    """
    require_same_device(a=a, b=b)
    device = a.device
    n_a = a.size
    if n_a == 0 or b.size == 0:
        return (
            _launch.empty(0, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=wp.float32, device=device),
        )
    if _nearest_descends(a, 0) and _nearest_descends(b, 0):
        # Both directions in one launch over two point trees, ``a``'s rows first: two nearest
        # searches launched apart are each too few threads to fill the device. The leading rows
        # serve as ``a``'s answer as they stand, the kernels reading only their own index.
        # The orders are chosen before the trees are built, as ``metrics``' pairs choose them.
        order_a, spread_a = search_order_and_spread(a, b.size)
        order_b, spread_b = search_order_and_spread(b, n_a)
        tree_a = bvh_from_points(a, leaf_size=1)
        tree_b = bvh_from_points(b, leaf_size=1)
        n_rows = n_a + b.size
        nearest_in_b = _launch.empty(n_rows, dtype=wp.int32, device=device)
        distances = _launch.empty(n_rows, dtype=wp.float32, device=device)
        lanes = _launch.walk_lanes(n_rows, device, tree_items=min(spread_a, spread_b))
        _launch.launch(
            kernel_neighbors.nearest_points_both_ways,
            dim=n_rows * lanes,
            inputs=[tree_a.id, a, tree_b.id, b, order_a, order_b, wp.int32(lanes)],
            outputs=[nearest_in_b, distances],
            device=device,
            block_dim=kernel_neighbors.descent_block_dim(n_rows, device),
        )
        nearest_in_a = _launch.view(nearest_in_b, n_a, n_rows)
    else:
        # Past the size where the trees' builds are the call, the grid's two searches.
        nearest_in_b, distances = query_nearest(b, a)
        nearest_in_a, _ = query_nearest(a, b)
    flags = _launch.empty(n_a, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_array.round_trip_flags,
        dim=n_a,
        inputs=[nearest_in_b, nearest_in_a, flags],
        device=device,
    )
    n_pairs = scan_count(flags)
    a_indices = _launch.empty(n_pairs, dtype=wp.int32, device=device)
    b_indices = _launch.empty(n_pairs, dtype=wp.int32, device=device)
    pair_distances = _launch.empty(n_pairs, dtype=wp.float32, device=device)
    if n_pairs > 0:
        _launch.launch(
            kernel_neighbors.emit_mutual_pairs,
            dim=n_a,
            inputs=[flags, nearest_in_b, distances, a_indices, b_indices, pair_distances],
            device=device,
        )
    return a_indices, b_indices, pair_distances


def _nearest_descends(points: wp.array[wp.vec3], max_points_cpu: int) -> bool:
    """
    Whether a nearest search over ``points`` built by the call descends a point tree.

    Below ``_DESCENT_MAX_POINTS_CUDA`` on CUDA, or ``max_points_cpu`` on the CPU, a tree with one
    point a leaf and one descent a query beat the grid's search; past it the tree's build is the
    call.
    """
    device = wp.get_device(points.device)
    limit = _DESCENT_MAX_POINTS_CUDA if device.is_cuda else max_points_cpu
    return points.size < limit


def geodesic_ball(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], radius: float, min_count: int = 6
) -> tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Per-vertex geodesic-ball neighborhoods, and the reference neighbor that frames each one.

    For each vertex this is a breadth-first traversal of the mesh edge graph, enqueueing a neighbor
    only when it lies within Euclidean ``radius`` of the center — i.e. the connected component of
    the center within the radius ball. This is a *geodesic* ball rather than a pure Euclidean one,
    so it excludes vertices that are spatially close but lie across a fold of the surface (e.g. the
    opposite wall of a torus tube), which a Euclidean hash-grid query would wrongly include and
    which corrupts the quadric fit. When fewer than ``min_count`` vertices are reachable, the
    nearest out-of-ball vertices are appended (libigl's ``extra_candidates`` path).

    Also returns the per-vertex reference neighbor used to build the tangent frame: the
    lowest-indexed edge neighbor, matching libigl's ``adjacency_list[i][0]``. libigl's symmetrized
    shape operator is frame-dependent, so reproducing its principal values (
    [`principal_curvature`][ordito.curvature.principal_curvature] with ``frame_independent=False``)
    requires this exact frame; the default frame-independent computation does not depend on it.
    Isolated vertices reference themselves.

    The traversal runs entirely on device. Vertex adjacency is built as a CSR graph with sorted
    rows -- the buffer [`edges_unique`][ordito.edges.edges_unique] +
    [`edges_to_neighbor_lists`][ordito.graph.edges_to_neighbor_lists] would give -- from one radix
    sort of both directions of every face edge, then a single-pass BFS collects each ball into its
    per-source queue row (the queue prefix *is* the result) and a scan + gather compacts the rows
    into the CSR neighbor buffer. Each source uses fixed-capacity scratch of
    ``PER_SOURCE_MAX_NEIGHBORS`` neighbors (``ordito.kernels.algorithms.bfs``, currently 512); if a
    vertex collects more than that the surplus is dropped and a warning reports how many vertices'
    neighborhoods were clipped.

    !!! note

        Distances and tie-breaking are computed in ``float32`` (set-equivalent to the libigl
        reference; borderline ties between equidistant neighbors may resolve differently but leave
        the order-independent quadric fit unchanged).

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    radius
        Geodesic-ball radius in world units.
    min_count
        Minimum neighbors per vertex; the nearest out-of-ball vertices backfill any shortfall.

    Returns
    -------
    tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32]]
        ``(n_total,)``, ``(n_vertices + 1,)`` and ``(n_vertices,)`` arrays
        ``(neighbor_indices, offsets, reference_neighbors)``. ``offsets`` is the exclusive prefix
        sum of per-vertex neighbor counts (CSR row bounds); vertex ``i`` owns
        ``neighbor_indices[offsets[i] : offsets[i + 1]]`` and ``offsets[n_vertices]`` is the total
        ``n_total``.

    Raises
    ------
    ValueError
        If the neighborhoods hold more than ``2**31 - 1`` entries in total, past the range of the
        ``int32`` offsets.
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    Examples
    --------
    On an icosahedron inscribed in the unit sphere the edges are about ``1.05`` long, so a radius of
    ``1.1`` reaches each vertex's five edge neighbours and the ball holds six vertices, the centre
    included. At ``1.8`` it holds every vertex but the antipode:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosahedron()
    neighbors, offsets, reference = od.neighbors.geodesic_ball(vertices, faces, radius=1.1)
    print(offsets.numpy()[:4].tolist())  # [0, 6, 12, 18]
    print(sorted(neighbors.numpy()[:6].tolist()))  # [0, 1, 5, 7, 10, 11]
    _, offsets, _ = od.neighbors.geodesic_ball(vertices, faces, radius=1.8)
    print(offsets.numpy()[:4].tolist())  # [0, 11, 22, 33]
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    device = vertices.device
    n = vertices.size
    if n == 0:
        # A single zero rather than an empty buffer: the CSR row-bounds form is ``n + 1`` long.
        return (
            *_launch.empty_packed(wp.int32, device),
            _launch.empty(0, dtype=wp.int32, device=device),
        )

    # Per-source scratch is sized for one chunk of sources (``GeodesicBallWalk``); this packs each
    # chunk's queue rows into its own flat buffer before the next chunk reuses them.
    chunk = min(n, _GEODESIC_BALL_CHUNK)
    # CSR row bounds in the length-``n + 1`` form. The leading zero from ``wp.zeros`` is the first
    # exclusive offset and the inclusive scan fills the rest, so ``offsets[n]`` holds the total --
    # ``array.counts_to_offsets``' convention, open-coded here because that helper reads the total
    # back to the host and no caller here wants it. The terminator belongs at this producer rather
    # than in each consumer's kernel: both of them read ``offsets[i + 1]`` as the row end.
    single_chunk = n <= chunk
    # With one chunk the global scan *is* the chunk's: its prefix is the exclusive offsets and its
    # terminator the total, so no chunk-local scan or total buffer is needed. The overflow counter
    # sits right after the total -- in the offsets' own buffer on one chunk, beside the chunk total
    # on several -- so the last chunk reads both in one copy.
    if single_chunk:
        totals = _launch.zeros(n + 2, dtype=wp.int32, device=device)
        total_at = n
        offsets = odt.as_dense(totals[: n + 1])
        local_offsets = odt.as_dense(offsets[:n])
    else:
        totals = _launch.zeros(2, dtype=wp.int32, device=device)
        total_at = 0
        offsets = _launch.zeros(n + 1, dtype=wp.int32, device=device)
        local_offsets = _launch.empty(chunk, dtype=wp.int32, device=device)
    # The walk's clip counter sits beside the totals, so the last chunk reads both in one copy: a
    # constructor argument no public caller should see, hence the module's own access.
    walk = GeodesicBallWalk.__new__(GeodesicBallWalk)
    walk._setup(  # pyright: ignore[reportPrivateUsage]
        vertices, faces, radius, min_count, odt.as_dense(totals[total_at + 1 : total_at + 2])
    )
    counts = walk.counts
    chunk_flats: list[wp.array[wp.int32]] = []
    n_overflow = 0
    n_total = 0
    for start, m in walk.chunks():
        # Gather this chunk's queue rows before the next chunk reuses the pools: chunk-local
        # exclusive scan of counts, one 4-byte readback for the chunk total, then a coalesced
        # 2D copy into the chunk's flat buffer.
        if single_chunk:
            _launch.array_scan(counts, out_array=offsets[1:], inclusive=True)
        else:
            _launch.array_scan(
                counts[start : start + m], out_array=local_offsets[:m], inclusive=False
            )
            _launch.map(
                wp.add, local_offsets[m - 1 : m], counts[start + m - 1 : start + m], out=totals[:1]
            )
        if start + m == n:
            chunk_total, n_overflow = read_values(totals, total_at, 2)
        else:
            chunk_total = int(read_scalar(totals, 0))
        # The offsets are ``int32``: a list past their range would wrap them silently, so it is
        # refused here, on the totals already read back, before the next chunk is walked.
        n_total += chunk_total
        if n_total > _PACKED_ENTRIES_MAX:
            raise ValueError(
                f"geodesic_ball: the packed neighbor list passes {_PACKED_ENTRIES_MAX} entries "
                f"after {start + m} of {n} vertices; radius {radius} is too large for int32 "
                "offsets on this mesh"
            )
        if start + m == n:
            # Before the walk resumes, so its own end-of-walk check finds the warning given.
            walk._warn_clipped(n_overflow, stacklevel=3)  # pyright: ignore[reportPrivateUsage]
        flat_chunk = _launch.empty(chunk_total, dtype=wp.int32, device=device)
        if chunk_total > 0:
            _launch.launch(
                kernel_neighbors.gather_queue_rows,
                dim=(m, kernel_bfs.PER_SOURCE_MAX_NEIGHBORS),
                inputs=[walk.rows, counts, local_offsets, wp.int32(start), flat_chunk],
                device=device,
            )
        chunk_flats.append(flat_chunk)

    if single_chunk:
        # Single chunk (n <= chunk): the chunk buffer already is the global CSR neighbor buffer.
        return chunk_flats[0], offsets, walk.reference

    _launch.array_scan(counts, out_array=offsets[1:], inclusive=True)

    # Chunk order equals ascending source order, so concatenation lines up with the global scan.
    # Same per-segment ``wp.copy`` loop either way -- that is the packing floor -- one call for it.
    return od.array.concatenate(chunk_flats), offsets, walk.reference


class GeodesicBallWalk:
    """
    Every vertex's geodesic ball, walked a chunk of sources at a time into reused rows.

    The streaming form of [`geodesic_ball`][ordito.neighbors.geodesic_ball], for a consumer that
    reads each ball once (a per-vertex fit): [`chunks`][ordito.neighbors.GeodesicBallWalk.chunks]
    walks [`chunk`][ordito.neighbors.GeodesicBallWalk.chunk] sources at a time and yields
    ``(start, m)`` once sources ``start .. start + m`` hold their balls in
    ``rows[t, : counts[start + t]]``: the walk's queue in visit order, which is
    [`geodesic_ball`][ordito.neighbors.geodesic_ball]'s packed row entry for entry. The next chunk
    reuses the rows, so a consumer launches on a chunk before resuming the iterator, and never
    holds more than one chunk of neighbours, where the packed list is up to ``max_neighbors``
    entries a vertex: on a scan of millions of vertices at a radius of a few percent of its
    diagonal that list is past both the device's memory and ``int32`` offsets.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer; its edges are the graph the walk follows.
    radius
        Geodesic-ball radius in world units.
    min_count
        Minimum neighbors per vertex; the nearest out-of-ball vertices backfill any shortfall.

    Attributes
    ----------
    rows
        ``(chunk, max_neighbors)`` the current chunk's balls, row ``t`` for source ``start + t``.
    counts
        ``(n_vertices,)`` each source's ball size, written as its chunk is walked.
    reference
        ``(n_vertices,)`` each vertex's reference neighbour (the smallest adjacent vertex), as
        [`geodesic_ball`][ordito.neighbors.geodesic_ball] returns it.
    chunk
        Sources a chunk holds at most.

    Raises
    ------
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    Warns
    -----
    UserWarning
        Once, after the first full walk, if any ball exceeded ``max_neighbors`` entries; its surplus
        neighbours were dropped.

    Notes
    -----
    The adjacency rows are sorted, so a ball's visit order, and with it any fit accumulated along
    the row, does not depend on the face order's permutation of each vertex's neighbours. Per-source
    scratch lives in pools sized for one chunk, not in per-thread local arrays.

    See Also
    --------
    [`geodesic_ball`][ordito.neighbors.geodesic_ball]
    [`EdgePathBallWalk`][ordito.neighbors.EdgePathBallWalk]

    Examples
    --------
    The ball sizes of an icosahedron at a radius just past its edge length, one chunk at a time:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosahedron()
    walk = od.neighbors.GeodesicBallWalk(vertices, faces, radius=1.1)
    for start, m in walk.chunks():
        rows = walk.rows.numpy()[:m]
        print(start, m, sorted(rows[0, :6].tolist()))  # 0 12 [0, 1, 5, 7, 10, 11]
    print(walk.counts.numpy()[:4].tolist())  # [6, 6, 6, 6]
    ```
    """

    reference: wp.array[wp.int32]
    counts: wp.array[wp.int32]
    rows: odt.Array2dInt32
    chunk: int

    def __init__(
        self,
        vertices: wp.array[wp.vec3],
        faces: wp.array[wp.int32],
        radius: float,
        min_count: int = 6,
    ) -> None:
        """Build the sorted adjacency and the chunk's pools; no ball is walked yet."""
        require_same_device(vertices=vertices, faces=faces)
        self._setup(vertices, faces, radius, min_count, None)

    def _setup(
        self,
        vertices: wp.array[wp.vec3],
        faces: wp.array[wp.int32],
        radius: float,
        min_count: int,
        overflow: wp.array[wp.int32] | None,
    ) -> None:
        """
        Allocate the walk; ``geodesic_ball`` hands in the clip counter beside its totals.

        Each walk adds the sources it clipped to ``overflow`` (a fresh one-element counter when not
        given), so ``geodesic_ball`` reads it in the same copy as its last chunk total.
        """
        device = vertices.device
        n = vertices.size
        self._vertices = vertices
        self._radius = wp.float32(radius)
        self._min_count = wp.int32(min_count)
        self._n = n
        self._columns, self._offsets, self.reference = _sorted_vertex_adjacency(faces, n)
        # At least one row, so an empty mesh walks nothing without a zero-sized pool.
        self.chunk = max(1, min(n, _GEODESIC_BALL_CHUNK))
        stride = kernel_bfs.PER_SOURCE_MAX_NEIGHBORS
        # The queue rows and the per-source counts in one allocation.
        rows_flat, self.counts = _launch.carve(wp.int32, [self.chunk * stride, n], device)
        self.rows = odt.as_array2d(rows_flat.reshape((self.chunk, stride)), wp.int32)
        self._visited_pool = _launch.full(
            (self.chunk, kernel_bfs.VISITED_HASH_CAPACITY), -1, dtype=wp.int32, device=device
        )
        self._ext_dist_pool = odt.empty_2d(
            (self.chunk, kernel_bfs.EXTRAS_CAPACITY), wp.float32, device=device
        )
        self._ext_idx_pool = odt.empty_2d(
            (self.chunk, kernel_bfs.EXTRAS_CAPACITY), wp.int32, device=device
        )
        self._overflow = (
            _launch.zeros(1, dtype=wp.int32, device=device) if overflow is None else overflow
        )
        self._warned = False
        # Each chunk tags its visited entries ``epoch << bits`` above the vertex index's ``bits``,
        # and an entry of another tag reads empty (``kernels/algorithms/bfs.bfs_visited_insert``),
        # so the pool is refilled only when the epochs run out. A mesh whose indices leave no bit
        # free walks untagged and refills before every chunk after the first.
        bits = max(1, (n - 1).bit_length())
        self._max_epoch = (1 << (31 - bits)) - 1 if bits < 31 else 0
        self._tag_shift = bits
        self._epoch = 0
        self._patches: tuple[wp.array[Any, Any], ...] | None = None
        self._certified = _CertifiedBalls(
            self._offsets,
            self._columns,
            self._radius,
            self.rows,
            self.counts,
            self._overflow,
            self._min_count,
        )
        # Asked ahead of the order, whose sorts its readback would wait for.
        large = self._certified.expects(vertices, faces)
        self._order = _chunk_source_order(vertices, self.chunk)
        if large and self._order is not None:
            self._certified.take(vertices, self._order)

    def _patch_scratch(self) -> tuple[wp.array[Any, Any], ...] | None:
        """
        Allocate the patch walk's pools at its first chunk; ``None`` for the plain walk.

        Each chunk's sources go in Hilbert order, so a block's share a patch. A scrambled
        numbering spreads one chunk's sources over the whole mesh, and keeps the plain walk; so
        does a mesh of one chunk, whose walk is too short to repay the order (a 36 k-vertex scan
        1.03x, spheres of 2.5 k and 10 k vertices 1.05x and 1.25x).
        """
        if self._patches is None and self._order is not None:
            self._patches = (
                self._order,
                *_patch_pools(
                    self.chunk,
                    kernel_bfs.PATCH_SOURCES,
                    kernel_bfs.PATCH_SLOTS,
                    kernel_bfs.PATCH_VERTICES,
                    kernel_bfs.PATCH_ENTRIES,
                    self._order.device,
                ),
            )
        return self._patches

    def chunks(self) -> Iterator[tuple[int, int]]:
        """
        Walk the sources a chunk at a time, yielding ``(start, m)`` with each chunk's rows.

        Yields
        ------
        tuple[int, int]
            ``(start, m)``: sources ``start .. start + m`` hold their balls in ``rows[:m]``, until
            the iterator resumes.

        Warns
        -----
        UserWarning
            Once, after the first full walk, if any ball exceeded ``max_neighbors`` entries.
        """
        for start in range(0, self._n, self.chunk):
            m = min(self.chunk, self._n - start)
            # The pool is allocated holding -1; a chunk past the last epoch, a second walk's
            # included, clears what the earlier ones left and starts the epochs over.
            if self._epoch >= max(self._max_epoch, 1):
                _launch.fill_(self._visited_pool, -1)
                self._epoch = 0
            self._epoch += 1
            if self._max_epoch > 0:
                tag, tag_mask = self._epoch << self._tag_shift, -(1 << self._tag_shift)
            else:
                tag = tag_mask = 0
            left = self._certified.walk(self._vertices, start, m)
            graph = (self._vertices, self._offsets, self._columns, self._radius, self._min_count)
            scratch = (
                self.rows,
                self._visited_pool,
                self._ext_dist_pool,
                self._ext_idx_pool,
                tag,
                tag_mask,
                self.counts,
                self._overflow,
            )
            patches = self._patch_scratch() if left is None else None
            if patches is None:
                n_walks = m if left is None else left.size
                lanes = 1 if left is None else _launch.walk_lanes(n_walks, self._vertices.device)
                if n_walks > 0:
                    _launch.launch(
                        kernel_neighbors.query_geodesic_ball_collect,
                        dim=n_walks * lanes,
                        inputs=[*graph, wp.int32(start), left, lanes, *scratch],
                        device=self._vertices.device,
                    )
            else:
                _launch.launch_tiled(
                    kernel_neighbors.query_geodesic_ball_collect_patches,
                    dim=[-(-m // kernel_bfs.PATCH_SOURCES)],
                    inputs=[*graph, start, start + m, *patches, *scratch],
                    block_dim=kernel_bfs.PATCH_SOURCES,
                    device=self._vertices.device,
                )
            if self._order is not None:
                self._certified.judge(self._vertices, m, self._order)
            yield start, m
        self._warn_clipped(stacklevel=4)

    def _warn_clipped(self, n_overflow: int | None = None, *, stacklevel: int) -> None:
        """
        Warn once about the balls the first full walk clipped at their row's capacity.

        ``n_overflow`` is the counter when the caller already read it back; otherwise it is read
        here. Later calls do nothing, so a caller walking once per pass reports the first pass,
        before the counter accumulates over the next.
        """
        if self._warned:
            return
        self._warned = True
        if n_overflow is None:
            # The one readback a consumer pays: whether to warn is a host decision.
            n_overflow = int(read_scalar(self._overflow, 0))
        if n_overflow > 0:
            warnings.warn(
                f"geodesic_ball: {n_overflow} of {self._n} neighborhoods exceeded the fixed "
                f"capacity of {kernel_bfs.PER_SOURCE_MAX_NEIGHBORS}; their surplus neighbors were "
                "dropped.",
                stacklevel=stacklevel,
            )


def _sorted_vertex_adjacency(
    faces: wp.array[wp.int32], n_vertices: int
) -> tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32]]:
    """
    ``(columns, offsets, reference)``: the mesh's vertex adjacency with ascending rows.

    Row for row ``edges_unique`` + ``edges_to_neighbor_lists(sort_rows=True)`` over the faces
    (indices trusted, as at ``validate=False``), and each vertex's lowest neighbour, itself when it
    has none. Both directions of every corner edge are packed source-major and radix-sorted, so
    each row is a run of ascending targets and its first occurrences are the row: a count, a scan
    and one emit that also writes the row bounds and the references. No count is read back --
    ``columns`` is sized for the ``6 * n_faces`` keys, its tail past ``offsets[n_vertices]``
    unwritten.
    """
    device = faces.device
    n_keys = 6 * (faces.size // 3)
    reference = _launch.empty(n_vertices, dtype=wp.int32, device=device)
    if n_keys == 0:
        offsets = _launch.zeros(n_vertices + 1, dtype=wp.int32, device=device)
        columns = _launch.empty(0, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_neighbors.geodesic_ball_reference_neighbors,
            dim=n_vertices,
            inputs=[offsets, columns, reference],
            device=device,
        )
        return columns, offsets, reference
    # Double width, as the radix sort wants. The payload carries nothing: its upper half, free once
    # the sort has run, holds the slot counts and their scan.
    keys, payload = _launch.sort_buffers(n_keys, wp.uint64, device)
    columns = _launch.empty(n_keys, dtype=wp.int32, device=device)
    offsets = _launch.empty(n_vertices + 1, dtype=wp.int32, device=device)
    radix = _launch.key_radix(n_vertices)
    base = wp.uint64(radix)
    _launch.launch(
        kernel_neighbors.directed_face_edge_keys,
        dim=n_keys // 6,
        inputs=[faces, base, keys],
        device=device,
    )
    _launch.radix_sort_pairs(keys, payload, count=n_keys, end_bit=_launch.key_bits(radix * radix))
    sorted_keys = odt.as_dense(keys[:n_keys])
    ranks = odt.as_dense(payload[n_keys:])
    _launch.launch(
        kernel_neighbors.directed_neighbor_slots,
        dim=n_keys,
        inputs=[sorted_keys, base, ranks],
        device=device,
    )
    _launch.array_scan(ranks, out_array=ranks, inclusive=True)
    _launch.launch(
        kernel_neighbors.emit_directed_neighbor_lists,
        dim=n_keys,
        inputs=[sorted_keys, ranks, base, wp.int32(n_vertices), columns, offsets, reference],
        device=device,
    )
    return columns, offsets, reference


class EdgePathBallWalk:
    """
    Every vertex's shortest-edge-path ball, walked a chunk of sources at a time into reused rows.

    The ball of a vertex is every vertex reachable along mesh edges by a path of total length at
    most ``radius``. The adjacency is built once; the balls follow whatever positions each
    [`chunks`][ordito.neighbors.EdgePathBallWalk.chunks] call is handed, so a caller moving the mesh
    (a smoothing pass) walks again over the moved positions. Each call yields ``(start, m)`` once
    sources ``start .. start + m`` hold their balls in ``rows[t, : counts[start + t]]``, the layout
    of [`GeodesicBallWalk`][ordito.neighbors.GeodesicBallWalk]; the next chunk reuses the rows.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer; its edges are the paths' steps.
    n_vertices
        Number of vertices the faces index.
    radius
        Largest path length a ball reaches, in world units (inclusive).

    Attributes
    ----------
    rows
        ``(chunk, max_neighbors)`` the current chunk's balls, row ``t`` for source ``start + t``.
    counts
        ``(n_vertices,)`` each source's ball size, written as its chunk is walked.
    chunk
        Sources a chunk holds at most.

    Warns
    -----
    UserWarning
        Once, after the first full walk, if any ball exceeded ``max_neighbors`` entries; its surplus
        neighbours were dropped.

    See Also
    --------
    [`GeodesicBallWalk`][ordito.neighbors.GeodesicBallWalk]

    Examples
    --------
    On an icosahedron inscribed in the unit sphere the edges are about ``1.05`` long, so a path
    budget of ``1.1`` reaches each vertex's five edge neighbours:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosahedron()
    walk = od.neighbors.EdgePathBallWalk(faces, vertices.size, radius=1.1)
    for start, m in walk.chunks(vertices):
        print(start, m, int(walk.counts.numpy()[start : start + m].sum()))  # 0 12 72
    ```
    """

    counts: wp.array[wp.int32]
    rows: odt.Array2dInt32
    chunk: int

    def __init__(self, faces: wp.array[wp.int32], n_vertices: int, radius: float) -> None:
        """Build the sorted adjacency and the chunk's pools; no ball is walked yet."""
        device = faces.device
        self._faces = faces
        self._radius = wp.float32(radius)
        self._n = n_vertices
        self._columns, self._offsets, _reference = _sorted_vertex_adjacency(faces, n_vertices)
        self.chunk = max(1, min(n_vertices, _EDGE_PATH_BALL_CHUNK))
        walks = min(self.chunk, _EDGE_PATH_BALL_LAUNCH)
        stride = kernel_bfs.PER_SOURCE_MAX_NEIGHBORS
        rows_flat, self.counts, pending_flat = _launch.carve(
            wp.int32, [self.chunk * stride, n_vertices, walks * stride], device
        )
        self.rows = odt.as_array2d(rows_flat.reshape((self.chunk, stride)), wp.int32)
        self._pending = odt.as_array2d(pending_flat.reshape((walks, stride)), wp.int32)
        # A walk leaves its keys behind; filling the table before the next chunk costs less than
        # clearing them, which would probe every ball vertex once more.
        self._table = _launch.full(
            (walks, kernel_neighbors.EDGE_PATH_HASH_CAPACITY),
            wp.vec2i(-1, -1),
            dtype=wp.vec2i,
            device=device,
        )
        self._table_dirty = False
        self._overflow = _launch.zeros(1, dtype=wp.int32, device=device)
        self._warned = False
        self._certified = _CertifiedBalls(
            self._offsets, self._columns, self._radius, self.rows, self.counts, self._overflow
        )

    def chunks(self, positions: wp.array[wp.vec3]) -> Iterator[tuple[int, int]]:
        """
        Walk the balls over ``positions`` a chunk at a time, yielding ``(start, m)``.

        Parameters
        ----------
        positions
            ``(n_vertices,)`` the vertex positions the path lengths are measured on.

        Yields
        ------
        tuple[int, int]
            ``(start, m)``: sources ``start .. start + m`` hold their balls in ``rows[:m]``, until
            the iterator resumes.

        Raises
        ------
        RuntimeError
            If ``positions`` is not on the device of the walk's faces.

        Warns
        -----
        UserWarning
            Once, after the first full walk, if any ball exceeded ``max_neighbors`` entries.
        """
        require_same_device(positions=positions, faces=self._faces)
        if self._certified.expects(positions, self._faces):
            self._certified.take(positions)
        for start in range(0, self._n, self.chunk):
            m = min(self.chunk, self._n - start)
            left = self._certified.walk(positions, start, m)
            n_walks = m if left is None else left.size
            for first in range(0, n_walks, _EDGE_PATH_BALL_LAUNCH):
                k = min(_EDGE_PATH_BALL_LAUNCH, n_walks - first)
                if left is None:
                    chunk_start, listed, lanes = start + first, None, 1
                    rows = self.rows[first : first + k]
                else:
                    chunk_start, rows = start, self.rows
                    listed = _launch.view(left, first, first + k)
                    lanes = _launch.walk_lanes(k, positions.device)
                if self._table_dirty:
                    _launch.fill_(self._table[:k], wp.vec2i(-1, -1))
                self._table_dirty = True
                _launch.launch(
                    kernel_neighbors.query_edge_path_ball_collect,
                    dim=k * lanes,
                    inputs=[
                        positions,
                        self._offsets,
                        self._columns,
                        self._radius,
                        wp.int32(chunk_start),
                        listed,
                        lanes,
                        rows,
                        self._pending,
                        self._table,
                        self.counts,
                        self._overflow,
                    ],
                    device=positions.device,
                )
            self._certified.judge(positions, m)
            yield start, m
        self._warn_clipped()

    def _warn_clipped(self) -> None:
        """Warn once about the balls the first walk clipped at their row's capacity."""
        if self._warned:
            return
        self._warned = True
        # The one readback the walk costs: whether to warn is a host decision.
        n_overflow = int(read_scalar(self._overflow, 0))
        if n_overflow > 0:
            warnings.warn(
                f"{n_overflow} of {self._n} edge-path balls exceeded the fixed capacity of "
                f"{kernel_bfs.PER_SOURCE_MAX_NEIGHBORS}; their surplus neighbors were dropped.",
                stacklevel=4,
            )


def _patch_pools(
    chunk: int, sources: int, slots: int, vertices: int, entries: int, device: wp.DeviceLike
) -> tuple[odt.Array2dInt32, ...]:
    """Allocate the per-block pools of ``kernels/algorithms/bfs.shared_patch_build``."""
    blocks = -(-chunk // sources)
    return tuple(
        odt.empty_2d((blocks, width), wp.int32, device=device)
        for width in (2 * slots, vertices, vertices, entries, 2)
    )


def _chunk_source_order(vertices: wp.array[wp.vec3], chunk: int) -> wp.array[wp.int32] | None:
    """
    Order each chunk's sources along a Hilbert curve, for walks that share a patch a block.

    ``None`` where no such walk pays: on the CPU, on a mesh of one chunk, and under a scrambled
    numbering, which spreads one chunk's sources over the whole mesh.
    """
    device, n = wp.get_device(vertices.device), vertices.size
    if not device.is_cuda or n <= chunk or is_scattered(vertices):
        return None
    # A stable sort of the Hilbert order by chunk.
    keys, sources = _launch.carve(wp.int32, (2 * n, 2 * n), device)
    _launch.copy(sources, space_filling_order(vertices), count=n)
    _launch.launch(
        kernel_neighbors.order_chunk_keys,
        dim=n,
        inputs=[chunk, sources],
        outputs=[keys],
        device=device,
    )
    _launch.radix_sort_pairs(keys, sources, count=n, end_bit=((n - 1) // chunk).bit_length())
    # Copied out of the sort's double-width buffers, which die here.
    return _launch.clone(_launch.view(sources, 0, n))


class _CertifiedBalls:
    """
    The pass ahead of a ball walk whose balls mostly fill their rows, and the choice to take it.

    ``kernels/neighbors.query_certified_balls`` (an edge-path walk's) and
    ``query_truncated_balls`` (a geodesic walk's, which hands in its ``min_count``) answer such
    balls several times faster than the walks and hardly any other. So the pass is taken from the
    first chunk where the faces are small enough for it (``expects``), else on the second where at
    least half of the first's balls were clipped, and kept only where it answers a quarter of its
    first chunk (an edge-path chunk with a third answered takes 0.77x the walk alone): at most two
    reads a walk object, then one a chunk. The rows are the plain walk's.
    """

    def __init__(
        self,
        offsets: wp.array[wp.int32],
        columns: wp.array[wp.int32],
        radius: wp.float32,
        rows: odt.Array2dInt32,
        counts: wp.array[wp.int32],
        overflow: wp.array[wp.int32],
        min_count: wp.int32 | None = None,
    ) -> None:
        """Hold the walk's graph and outputs; nothing is allocated until the pass is taken."""
        self._graph = (offsets, columns, radius)
        self._outputs = (rows, counts, overflow)
        self._chunk = rows.shape[0]
        self._kernel: odt.Kernel = kernel_neighbors.query_certified_balls
        self._from_vertices = kernel_bfs.PER_SOURCE_MAX_NEIGHBORS
        self._bounds: tuple[wp.int32, ...] = ()
        if min_count is not None:
            self._kernel = kernel_neighbors.query_truncated_balls
            self._bounds = (min_count,)
            self._from_vertices = _TRUNCATED_BALL_FROM_VERTICES
        self._order: wp.array[wp.int32] | None = None
        self._pools: tuple[wp.array[Any, Any], ...] = ()
        self._listed: tuple[wp.array[wp.int32], wp.array[wp.int32]] | None = None
        self._n_left = 0
        self._expected = self._judged = (
            not wp.get_device(rows.device).is_cuda or counts.size <= self._chunk
        )

    def expects(self, positions: wp.array[wp.vec3], faces: wp.array[wp.int32]) -> bool:
        """Whether most balls should be large enough for the pass; asked once, then ``False``."""
        if self._expected:
            return False
        self._expected = True
        count = _launch.empty(1, dtype=wp.int32, device=positions.device)
        # A flat ball holds a vertex for every two of its faces.
        ball_area = math.pi * float(self._graph[2]) ** 2
        _launch.launch_tiled(
            kernel_neighbors.count_small_faces,
            dim=[1],
            inputs=[positions, faces, ball_area / (2 * self._from_vertices), _FULL_BALL_SAMPLES],
            outputs=[count],
            block_dim=TILE_1D,
            device=positions.device,
        )
        # A host decision between two forms of the walk.
        return 2 * int(read_scalar(count, 0)) >= _FULL_BALL_SAMPLES

    def walk(self, positions: wp.array[wp.vec3], start: int, m: int) -> wp.array[wp.int32] | None:
        """Answer what the pass can of a chunk; return the rest, ``None`` for every source."""
        if self._listed is None:
            return None
        listed, n_listed = self._listed
        n_listed.zero_()
        _launch.launch_tiled(
            self._kernel,
            dim=[-(-m // kernel_bfs.CERTIFIED_SOURCES)],
            inputs=[
                positions,
                *self._graph,
                *self._bounds,
                start,
                start + m,
                self._order,
                *self._pools,
            ],
            outputs=[*self._outputs, listed, n_listed],
            block_dim=kernel_bfs.CERTIFIED_SOURCES,
            device=positions.device,
        )
        # Sizes the walk's launch over the rest, and spares it where there is none: one walk alone
        # in a launch takes as long as a chunk of them.
        self._n_left = int(read_scalar(n_listed, 0))
        return _launch.view(listed, 0, self._n_left)

    def judge(
        self, positions: wp.array[wp.vec3], m: int, order: wp.array[wp.int32] | None = None
    ) -> None:
        """Decide, after a walk's first chunk and after the pass's first, whether to take it."""
        if self._judged:
            return
        if self._listed is None:
            # A host decision between two forms of the walk.
            clipped = int(read_scalar(self._outputs[2], 0))
            if 2 * clipped >= m:
                self.take(positions, order)
            self._judged = self._listed is None
            return
        self._judged = True
        if 4 * self._n_left > 3 * m:
            self._listed, self._order, self._pools = None, None, ()

    def take(self, positions: wp.array[wp.vec3], order: wp.array[wp.int32] | None = None) -> None:
        """Allocate the pass, unless the numbering is scattered: no sources then share a patch."""
        self._order = _chunk_source_order(positions, self._chunk) if order is None else order
        if self._order is None:
            return
        device = positions.device
        blocks = -(-self._chunk // kernel_bfs.CERTIFIED_SOURCES)
        self._pools = (
            *_patch_pools(
                self._chunk,
                kernel_bfs.CERTIFIED_SOURCES,
                kernel_bfs.CERTIFIED_SLOTS,
                kernel_bfs.CERTIFIED_VERTICES,
                kernel_bfs.CERTIFIED_ENTRIES,
                device,
            ),
            odt.empty_2d((blocks, kernel_bfs.CERTIFIED_VERTICES), wp.vec3, device=device),
        )
        self._listed = (
            _launch.empty(self._chunk, dtype=wp.int32, device=device),
            _launch.empty(1, dtype=wp.int32, device=device),
        )
