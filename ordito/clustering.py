"""
Clustering of points: k-means in any dimension, spectral clustering of a mesh, and DBSCAN.

[`kmeans`][ordito.clustering.kmeans] partitions a point cloud, or the rows of an ``(n, d)`` array
(spectral embeddings, per-vertex descriptors, colours), into ``k`` clusters and returns their
centroids and each point's cluster. Three methods minimize the same objective, the mean squared
distance of a point to its centroid:

- ``"emeans"`` (the default): e-means (Bessa et al. 2026), mini-batch k-means whose centroids are
  exponential moving averages of the batches' means, with a batch size and step schedule set from
  the problem's size by fitted scaling laws, dead centroids revived by splitting busy ones, and the
  final centroids the means of the last pass. On data of a dozen dimensions or more it reaches a
  lower error than Lloyd's iteration run to convergence, in a few passes over the points.
- ``"omeans"``: o-means, e-means with a two-level assignment that compares each point with the
  centroids of a few nearby groups of centroids only. The same schedule at a fraction of the
  distance evaluations when ``k`` is in the thousands; below about 2 000 clusters every group is
  searched and the assignment is exact.
- ``"lloyd"``: Lloyd's iteration (the classical k-means), assigning every point and moving every
  centroid to its points' mean until no point changes cluster.

[`kmeans_plusplus`][ordito.clustering.kmeans_plusplus] draws spread-out starting centroids (the
k-means++ seeding), which ``kmeans(init="k-means++")`` starts from, and
[`nearest_centroid`][ordito.clustering.nearest_centroid] assigns points to given centroids, which
is how new points are labelled after training.

[`spectral_clustering`][ordito.clustering.spectral_clustering] partitions points of a spectral
space (a mesh's leading Laplacian eigenvectors from
[`laplacian_eigenpairs`][ordito.spectral.laplacian_eigenpairs], or its
[`spectral_embedding`][ordito.spectral.spectral_embedding]) into parts, and
[`dbscan`][ordito.clustering.dbscan] groups points by density (DBSCAN), with no
cluster count to choose. Every function takes the same points: a ``wp.vec3`` cloud or ``(n, d)``
``float32`` / ``float64`` rows.
"""

from __future__ import annotations

import math
import struct
import warnings
from collections.abc import Callable, Mapping
from typing import Literal, NamedTuple, cast, overload

import numpy as np
import numpy.typing as npt
import warp as wp

import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    ball_grid_cell_width,
    read_scalar,
    require_same_device,
    run_device_loop,
    warp_ball_order,
)
from ordito.array import arange
from ordito.config import is_deterministic
from ordito.kernels import array as kernel_array
from ordito.kernels import clustering as kernel_clustering
from ordito.kernels import neighbors as kernel_neighbors
from ordito.neighbors import hashgrid_from_points
from ordito.reduce import minmax

KMeansMethod = Literal["emeans", "omeans", "lloyd"]
_METHODS = ("emeans", "omeans", "lloyd")
KMeansInit = Literal["random", "k-means++"]
_INITS = ("random", "k-means++")

# Seed of spectral clustering's k-means++ draws, so a segmentation is reproducible.
_SPECTRAL_SEED = 20261126

# Passes over the points of an e-means or o-means run, and Lloyd iterations at most, by default.
_DEFAULT_EPOCHS = 5
_DEFAULT_LLOYD_ITERATIONS = 300

# e-means' recipe, as faiss's ``contrib/e_means`` ships it (MIT; "E-Means: Scaling Laws for
# Mini-Batch K-Means", arXiv:2611.09501). The batch law ``B = C_B k**b_k n**b_n T**b_T`` (Eq. 7)
# as ``(C_B, b_k, b_n, b_T)``, ``T`` the passes; the quality law is one eighth of the throughput
# batch, chosen at or below ``_AUTO_QUALITY_MAX_D`` dimensions.
_BATCH_LAWS = {
    "throughput": (0.035134, 0.134749, 0.876473, 0.813344),
    "quality": (0.00439175, 0.134749, 0.876473, 0.813344),
}
_AUTO_QUALITY_MAX_D = 16
# The step law ``alpha0 = C k**a_k B**a_B n**a_n T**a_T`` (Eq. 6) as ``(C, a_k, a_B, a_n, a_T)``,
# clamped to ``[1e-4, 1]``; the cosine schedule anneals it to ``_ALPHA_MIN_FACTOR`` of itself
# (Eq. 5).
_ALPHA_LAW = (0.8244, -0.4617, 0.9003, -0.4498, -0.1057)
_ALPHA_MIN_FACTOR = 0.1
# Every this many updates, centroids whose mass is below ``_UNUSED_THRESHOLD`` of the mean are
# revived by splitting busy ones, apart from data of at most ``_NO_REVIVAL_MAX_D`` dimensions,
# where reviving by mass costs held-out error.
_CHECK_UNUSED_EVERY = 5
_UNUSED_THRESHOLD = 0.1
_NO_REVIVAL_MAX_D = 2
# A centroid's initial mass (``c_j`` is ``S_j / N_j``).
_INIT_USAGE = 2.0**-16
# A split moves the donor and the revived centroid apart by this relative amount.
_SPLIT_EPSILON = 1e-4

# The exact assignment's warp a point (``kernels/clustering.assign_batch_lanes``) against a thread a
# point, by the launch's threads at a warp a point: from ``_LANES_MIN_CLUSTERS`` centroids within
# ``_LANES_MAX_THREADS``, with fewer within ``_LANES_FEW_MAX_THREADS``; points with no register row
# (``float64``, or wider than the widest) take it at any size from that many centroids, and with
# fewer within ``_LANES_GENERIC_FEW_MAX_THREADS``. A thread a point on the CPU.
_LANES_MIN_CLUSTERS = 32
_LANES_MAX_THREADS = 1 << 18
_LANES_FEW_MAX_THREADS = 1 << 15
_LANES_GENERIC_FEW_MAX_THREADS = 1 << 17
# The warp form's block width (``_assign_lanes``): the widest of
# ``kernels/clustering.ASSIGN_LANE_WIDTHS`` at most half the centroids within
# ``_LANES_WIDE_MAX_THREADS`` threads, and 64 lanes past that for points of at most
# ``_LANES_SHORT_ROW_MAX_D`` coordinates from ``max(_LANES_SHORT_ROW_FROM_CLUSTERS, batch / 2)``
# centroids, where a lane's walk is latency-bound.
_LANES_WIDE_MAX_THREADS = 1 << 16
_LANES_SHORT_ROW_MAX_D = 4
_LANES_SHORT_ROW_FROM_CLUSTERS = 1024

# Below this many centroids each centroid's sums and member counts are kept in ``_SLOT_COPIES``
# copies, a warp adding into one (``kernels/clustering.commit_row``).
_COPIES_BELOW_CLUSTERS = 32
_SLOT_COPIES = 16

# o-means' additions (owlgebra-ai's ``contrib/o_means``, MIT): the batch law by size rather than
# dimension, the cells and probes of the two-level assignment, how often the cells are rebuilt,
# and the recency-weighted closing mean of a short run.
_THROUGHPUT_MAX_N = 2 * 10**6
_RECENCY_CLOSE_BELOW = 2.0
_RECENCY_MIN_COUNT = 1e-3
_FIRST_BUILD_ITERATIONS = 4
_REBUILD_ITERATIONS = 2

# k-means++ draws every seed in one block (``kernels/clustering.plusplus_block``) on the CPU, and on
# CUDA for clouds of at most this many coordinates (``n d``); larger ones take a scan and two
# launches a seed, whose ~18 us a seed holds to 164 k points where the one block streams the cloud
# through one SM. Interleaved A/B against the launch-a-seed form (RTX 5090, 2026-11-29), seeds
# identical: d = 3, 2.5 k points 0.22-0.54x at k = 8-1 024 (512 lanes), 8 000 points 0.62x
# (1 024 lanes), 12 000 at par, 20 000 1.7x, 41 k 2.8-3.9x; d = 8, 3 000 points 0.54x, 6 000 1.2x;
# d = 16, 2 000 points at par, 4 000 1.8x.
_PLUSPLUS_BLOCK_MAX_COORDINATES = 24_576

# e-means' exact steps run in one block on CUDA (``kernels/clustering.emeans_block``) for steps of
# at most ``_ONE_BLOCK_MAX_BATCH`` points that read at most ``_ONE_BLOCK_MAX_COORDINATES`` centroid
# coordinates (``batch k d``): 3-8 us a step where a launch and its replay hold it to 14-19.
# Interleaved A/B of the whole ``kmeans`` against the forms below (RTX 5090, 2026-12-29), answers
# identical: d = 3, batches of 16-32 points 0.31-0.43x at k = 8-256 and 0.89x at 1 024; of 128
# 0.47-0.53x at k = 8-64; of 256 0.47x, 0.54x and 0.92x at k = 8, 64 and 256; d = 5-8, 32 points
# 0.36-0.63x, 256 points 0.54-0.79x at k = 16-64. Past the gates: 1 024 points 0.97x and 1.17x at
# k = 8 and 64, 512 points at k = 256 1.9-2.4x. Rows of 16 lose from 256 points or k = 64
# (1.10-1.39x, 1 024 lanes) and have no kernel.
_ONE_BLOCK_MAX_BATCH = 256
_ONE_BLOCK_MAX_COORDINATES = 3 << 16

# e-means' exact steps replay as groups of ``_CHECK_UNUSED_EVERY`` steps on CUDA
# (``_replay_step_groups``) for runs of at least ``_REPLAY_MIN_STEPS`` steps over at most
# ``_REPLAY_MAX_COORDINATES`` centroid coordinates, where a step is host-bound. Interleaved A/B
# against direct launches (RTX 5090, 2026-11-29), d = 3, 405-805 steps of 32-1 024 points: k = 16-64
# 0.72-0.74x, 128 0.76-0.77x, 256 0.81-0.84x, 512 0.97-1.00x, 1 024 1.07x; d = 16, 395-785 steps:
# k = 16 0.96x, 64 0.92x, 256 1.10x. A step of many coordinates is device-bound, and its replay
# costs more than its launches did. Runs of 50-105 steps lose (1.05-1.23x, o-means' throughput
# batches and d = 32): the recording costs what issuing a group does. Bodies of two to eight
# groups lose more (k = 64: 0.73x, 0.77x, 0.86x).
_REPLAY_MIN_STEPS = 200
_REPLAY_MAX_COORDINATES = 1024


@overload
def kmeans(
    points: wp.array[wp.vec3],
    k: int,
    *,
    method: KMeansMethod = "emeans",
    nepochs: float | None = None,
    init: KMeansInit | wp.array[wp.vec3] = "random",
    seed: int = 0,
) -> tuple[wp.array[wp.vec3], odt.Array1dInt32]: ...
@overload
def kmeans(
    points: odt.Array2dFloat32,
    k: int,
    *,
    method: KMeansMethod = "emeans",
    nepochs: float | None = None,
    init: KMeansInit | odt.Array2dFloat32 = "random",
    seed: int = 0,
) -> tuple[odt.Array2dFloat32, odt.Array1dInt32]: ...
@overload
def kmeans(
    points: odt.Array2dFloat64,
    k: int,
    *,
    method: KMeansMethod = "emeans",
    nepochs: float | None = None,
    init: KMeansInit | odt.Array2dFloat64 = "random",
    seed: int = 0,
) -> tuple[odt.Array2dFloat64, odt.Array1dInt32]: ...
def kmeans(
    points: wp.array[wp.vec3] | odt.Array2dFloat,
    k: int,
    *,
    method: KMeansMethod = "emeans",
    nepochs: float | None = None,
    init: KMeansInit | wp.array[wp.vec3] | odt.Array2dFloat = "random",
    seed: int = 0,
) -> tuple[wp.array[wp.vec3] | odt.Array2dFloat, odt.Array1dInt32]:
    """
    Return ``k`` cluster centroids of the points and each point's cluster.

    Minimizes the mean squared distance from each point to its cluster's centroid by one of three
    methods (see the module summary): e-means (the default), o-means for thousands of clusters, or
    Lloyd's iteration. Every centroid is the mean of the points labelled with it, as SciPy's
    ``kmeans2`` returns them, except after an o-means run of fewer than two passes, whose
    centroids are a mean over the whole run that weights recent passes more. The labels of e-means
    and o-means are those of the last pass, taken while the centroids still moved, so a point near
    the boundary of two clusters may be nearer the other's final centroid;
    [`nearest_centroid`][ordito.clustering.nearest_centroid] gives the exact assignment.

    Parameters
    ----------
    points
        ``(n,)`` points, or ``(n, d)`` ``float32`` or ``float64`` rows.
    k
        Number of clusters, from 1 to ``n``.
    method
        ``"emeans"``, ``"omeans"`` or ``"lloyd"``.
    nepochs
        Passes over the points, at least 1 and possibly fractional (one pass then covers a random
        part of the points): 5 by default. For ``"lloyd"``, the most iterations, 300 by
        default, the iteration ending once no point changes cluster.
    init
        The initial centroids: ``"random"`` (the default), ``k`` distinct points drawn uniformly;
        ``"k-means++"``, the spread-out draw of
        [`kmeans_plusplus`][ordito.clustering.kmeans_plusplus]; or ``(k,)`` / ``(k, d)``
        centroids of the points' dtype.
    seed
        Seed of the initial draw, each pass's shuffle and the revivals' draws.

    Returns
    -------
    centroids : wp.array[wp.vec3] | odt.Array2dFloat
        ``(k,)`` or ``(k, d)`` centroids, of the points' dtype.
    labels : odt.Array1dInt32
        ``(n,)`` cluster of each point, in ``[0, k)``.

    Raises
    ------
    ValueError
        If ``points`` is neither ``(n,)`` ``wp.vec3`` nor ``(n, d)`` ``float32`` / ``float64``,
        ``k`` is outside ``[1, n]``, ``method`` is not one of the three, ``nepochs`` is below 1
        (or not whole for ``"lloyd"``), or ``init`` is neither ``"random"``, ``"k-means++"`` nor
        ``k`` centroids of the points' dtype and layout.
    RuntimeError
        If ``points`` and ``init`` are not on one device.

    Warns
    -----
    RuntimeWarning
        If Lloyd's iteration still moves points after ``nepochs`` iterations.

    See Also
    --------
    [`nearest_centroid`][ordito.clustering.nearest_centroid]
        Labels points by given centroids.
    [`spectral_clustering`][ordito.clustering.spectral_clustering]
        Lloyd's iteration from k-means++ seeds over a mesh's spectral embedding.

    Notes
    -----
    e-means (Bessa et al. 2026, "E-Means: Scaling Laws for Mini-Batch K-Means") keeps each
    centroid as a sum ``S_j`` and mass ``N_j`` updated from each batch's sums ``s_j`` and counts
    ``n_j`` as ``S_j <- (1 - alpha) S_j + alpha s_j`` and ``N_j <- (1 - alpha) N_j + alpha n_j``,
    ``alpha`` annealed by a cosine schedule from a step set by the batch size. The recipe (batch
    and step laws, revival every five updates of centroids below a tenth of the mean mass by
    splitting donors drawn in proportion to their mass, the last pass's means as the result) is
    the paper's Algorithm 1 as faiss's ``contrib/e_means`` runs it with mass-based revival (its
    later default revives by removal cost instead); data of one or two dimensions are not revived.
    o-means (Bajaj, Nupur and Garg
    2026) groups the centroids into ``k / 128`` cells, rounded up to a multiple of 16, by a few
    Lloyd iterations over the centroids, compares each point with the centroids of its 16 nearest
    cells (12 from 512 dimensions, 24 above 16 384 clusters), and rebuilds the cells every five
    updates in the first pass and every half pass after; here the cells are also re-sorted after
    each revival check, where o-means records each split's child for the search instead. Its
    assignment can miss a point's nearest centroid.

    On well-separated groups of very unequal sizes a random start can leave a small group without
    a centroid and give a large one two, which no revival undoes (neither centroid is starved);
    ``init="k-means++"`` spreads the start over the groups, at the cost of ``k`` dependent passes
    over the points. e-means and o-means also treat a centroid holding less than a tenth of the
    mean share of the points as dead and move it to split a busy one, so a genuine group that
    small is merged into a neighbour whatever the start; Lloyd's iteration keeps it.

    With [`ordito.config.is_deterministic`][ordito.config.is_deterministic] on, the batches' sums
    are exact, so the result is reproducible; off, they are added in arrival order and a point all
    but equidistant from two centroids may change cluster between calls. Each pass's shuffle and
    the random draws are the same on both devices.

    Examples
    --------
    Three separated blobs are three clusters:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    rng = np.random.default_rng(0)
    blobs = np.concatenate([rng.normal(center, 0.1, (500, 3)) for center in (0.0, 5.0, 10.0)])
    points = wp.array(blobs, dtype=wp.vec3)
    centroids, labels = od.clustering.kmeans(points, 3, seed=1)
    print(centroids.shape, labels.shape)  # (3,) (1500,)
    print(np.unique(labels.numpy()[:500]).size)  # 1
    print(sorted(round(float(x)) for x in centroids.numpy()[:, 0]))  # [0, 5, 10]
    ```
    """
    require_same_device(points=points, init=None if isinstance(init, str) else init)
    rows = _rows(points, "points")
    _require_clusters("kmeans", "k", k, rows)
    if method not in _METHODS:
        raise ValueError(f"kmeans: method={method!r} is not one of {_METHODS}")
    if isinstance(init, str) and init not in _INITS:
        raise ValueError(f"kmeans: init={init!r} is not one of {_INITS} nor an array of centroids")
    lloyd = method == "lloyd"
    if nepochs is None:
        nepochs = _DEFAULT_LLOYD_ITERATIONS if lloyd else _DEFAULT_EPOCHS
    if not nepochs >= 1 or (lloyd and not float(nepochs).is_integer()):
        kind = "a whole number of iterations" if lloyd else "a number of passes"
        raise ValueError(f"kmeans: nepochs={nepochs} is not {kind} of at least 1")
    centroids, labels, settled = _kmeans(rows, k, method, nepochs, init, seed)
    if not settled:
        warnings.warn(
            f"kmeans: labels still changed after {int(nepochs)} Lloyd iterations",
            RuntimeWarning,
            stacklevel=2,
        )
    if points.dtype == wp.vec3:
        return centroids.view(wp.vec3), labels
    return centroids, labels


@overload
def kmeans_plusplus(points: wp.array[wp.vec3], k: int, *, seed: int = 0) -> wp.array[wp.vec3]: ...
@overload
def kmeans_plusplus(points: odt.Array2dFloat32, k: int, *, seed: int = 0) -> odt.Array2dFloat32: ...
@overload
def kmeans_plusplus(points: odt.Array2dFloat64, k: int, *, seed: int = 0) -> odt.Array2dFloat64: ...
def kmeans_plusplus(
    points: wp.array[wp.vec3] | odt.Array2dFloat, k: int, *, seed: int = 0
) -> wp.array[wp.vec3] | odt.Array2dFloat:
    """
    Return ``k`` spread-out starting centroids drawn from the points: the k-means++ seeding.

    The first centroid is a point drawn uniformly, each next a point drawn in proportion to its
    squared distance from the nearest centroid so far (Arthur and Vassilvitskii 2007), so the
    centroids spread over the cloud's groups and a k-means started from them begins within
    ``O(log k)`` of the optimal objective in expectation. ``k`` dependent passes over the points;
    the draws happen on the device, the host supplying only the uniform fractions, which come from
    ``seed``, so both devices draw alike.

    Parameters
    ----------
    points
        ``(n,)`` points, or ``(n, d)`` ``float32`` or ``float64`` rows.
    k
        Number of centroids, from 1 to ``n``.
    seed
        Seed of the draws.

    Returns
    -------
    wp.array[wp.vec3] | odt.Array2dFloat
        ``(k,)`` or ``(k, d)`` centroids, each one of the points. Once every point sits on a
        centroid (fewer distinct points than ``k``), the rest repeat the last point.

    Raises
    ------
    ValueError
        If ``points`` is neither ``(n,)`` ``wp.vec3`` nor ``(n, d)`` ``float32`` / ``float64``, or
        ``k`` is outside ``[1, n]``.

    See Also
    --------
    [`kmeans`][ordito.clustering.kmeans]
        Starts from these centroids with ``init="k-means++"``.

    Examples
    --------
    One centroid in each of three blobs:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    rng = np.random.default_rng(0)
    blobs = np.concatenate([rng.normal(center, 0.1, (200, 3)) for center in (0.0, 5.0, 10.0)])
    centroids = od.clustering.kmeans_plusplus(wp.array(blobs, dtype=wp.vec3), 3)
    print(sorted(round(float(x) / 5.0) for x in centroids.numpy()[:, 0]))  # [0, 1, 2]
    ```
    """
    rows = _rows(points, "points")
    _require_clusters("kmeans_plusplus", "k", k, rows)
    centroids = odt.empty_2d((k, int(rows.shape[1])), rows.dtype, device=rows.device)
    _plusplus_seeds(rows, centroids, seed % 2**31)
    if points.dtype == wp.vec3:
        return centroids.view(wp.vec3)
    return centroids


@overload
def nearest_centroid(
    points: wp.array[wp.vec3], centroids: wp.array[wp.vec3]
) -> tuple[odt.Array1dInt32, odt.Array1dFloat32]: ...
@overload
def nearest_centroid(
    points: odt.Array2dFloat32, centroids: odt.Array2dFloat32
) -> tuple[odt.Array1dInt32, odt.Array1dFloat32]: ...
@overload
def nearest_centroid(
    points: odt.Array2dFloat64, centroids: odt.Array2dFloat64
) -> tuple[odt.Array1dInt32, odt.Array1dFloat64]: ...
def nearest_centroid(
    points: wp.array[wp.vec3] | odt.Array2dFloat, centroids: wp.array[wp.vec3] | odt.Array2dFloat
) -> tuple[odt.Array1dInt32, odt.Array1dFloat]:
    """
    Return each point's nearest centroid and its squared distance to it.

    The assignment step of k-means, as SciPy's ``scipy.cluster.vq.vq`` computes it: every point
    is compared with every centroid, the lowest index winning a tie.

    Parameters
    ----------
    points
        ``(n,)`` points, or ``(n, d)`` ``float32`` or ``float64`` rows.
    centroids
        ``(k,)`` or ``(k, d)`` centroids, of the points' dtype and layout.

    Returns
    -------
    labels : odt.Array1dInt32
        ``(n,)`` index of each point's nearest centroid.
    distances : odt.Array1dFloat
        ``(n,)`` squared distance from each point to that centroid, in the points' scalar dtype.

    Raises
    ------
    ValueError
        If ``points`` or ``centroids`` is neither ``(n,)`` ``wp.vec3`` nor ``(n, d)`` ``float32`` /
        ``float64``, is empty, or the two differ in dtype or dimension.
    RuntimeError
        If ``points`` and ``centroids`` are not on one device.

    See Also
    --------
    [`kmeans`][ordito.clustering.kmeans]
        Finds the centroids.

    Examples
    --------
    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    points = wp.array(np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [3.0, 0.0, 0.0]]), dtype=wp.vec3)
    centroids = wp.array(np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]), dtype=wp.vec3)
    labels, distances = od.clustering.nearest_centroid(points, centroids)
    print(labels.numpy().tolist())  # [0, 0, 1]
    print([round(float(distance), 2) for distance in distances.numpy()])  # [0.0, 0.81, 1.0]
    ```
    """
    require_same_device(points=points, centroids=centroids)
    rows = _rows(points, "points")
    table = _rows(centroids, "centroids")
    if table.dtype != rows.dtype or int(table.shape[1]) != int(rows.shape[1]):
        raise ValueError("nearest_centroid: points and centroids differ in dtype or dimension")
    n = int(rows.shape[0])
    labels = _launch.empty(n, dtype=wp.int32, device=rows.device)
    distances = cast("odt.Array1dFloat", _launch.empty(n, dtype=rows.dtype, device=rows.device))
    _launch.launch(
        _row_kernel(
            rows,
            kernel_clustering.NEAREST_CENTROIDS_ROWS,
            kernel_clustering.NEAREST_CENTROIDS,
            table,
        ),
        dim=n,
        inputs=[rows, table],
        outputs=[labels, distances],
        device=rows.device,
    )
    return labels, distances


def spectral_clustering(
    points: wp.array[wp.vec3] | odt.Array2dFloat, n_clusters: int, *, maxiter: int = 300
) -> odt.Array1dInt32:
    """
    Return a partition of points of a spectral space into ``n_clusters`` parts.

    Spectral clustering's last step: each point is a vertex's (or any item's) row of leading
    eigenvector values, and k-means partitions its first ``n_clusters`` coordinates. Given a
    mesh's [`laplacian_eigenpairs`][ordito.spectral.laplacian_eigenpairs] as
    ``eigenvectors.transpose()``, the rows are its first eigenvectors, constant modes included:
    Shi and Malik's normalized spectral clustering, whose parts, with the mass matrix as the
    eigenproblem's weight, approximate the surface's minimum normalized cuts (regions joined across
    short, narrow necks separate first, and disconnected components always). Given a
    [`spectral_embedding`][ordito.spectral.spectral_embedding], the rows are the nonzero modes,
    scaled as the embedding scales them.

    Parameters
    ----------
    points
        ``(n,)`` points, or ``(n, d)`` ``float32`` or ``float64`` rows, one per item, their
        coordinates in ascending order of eigenvalue; the first ``n_clusters`` are read.
    n_clusters
        Number of parts, from 1 to ``min(d, n)``.
    maxiter
        Lloyd iterations run at most; a clustering still changing then warns and returns its
        current labels.

    Returns
    -------
    odt.Array1dInt32
        ``(n,)`` part of each point, in ``[0, n_clusters)``.

    Raises
    ------
    ValueError
        If ``points`` is neither ``(n,)`` ``wp.vec3`` nor ``(n, d)`` ``float32`` / ``float64``,
        ``n_clusters`` is outside ``[1, min(d, n)]``, or ``maxiter`` is below 1.

    Warns
    -----
    RuntimeWarning
        If labels still change after ``maxiter`` iterations.

    See Also
    --------
    [`kmeans`][ordito.clustering.kmeans]
        k-means over every coordinate, by any method and from any start.

    Notes
    -----
    k-means starts from [`kmeans_plusplus`][ordito.clustering.kmeans_plusplus] seeds drawn from a
    fixed seed and runs Lloyd's iteration ([`kmeans`][ordito.clustering.kmeans] with
    ``method="lloyd"``) until no label changes. With
    [`ordito.config.is_deterministic`][ordito.config.is_deterministic] on, each centroid's members
    are summed in a fixed order, so the labels are reproducible; off, they are added in arrival
    order, and a point all but equidistant from two centroids may change part between calls.

    Examples
    --------
    Two spheres side by side are two components, and so two parts:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    points = vertices.numpy()
    both = wp.array(np.concatenate([points, points + 3.0]), dtype=wp.vec3)
    indices = faces.numpy()
    doubled = wp.array(np.concatenate([indices, indices + len(points)]), dtype=wp.int32)
    values, vectors = od.spectral.laplacian_eigenpairs(both, doubled, 2)
    labels = od.clustering.spectral_clustering(vectors.transpose(), 2).numpy()
    print(np.unique(labels[: len(points)]).size, np.unique(labels[len(points) :]).size)  # 1 1
    print(labels[0] != labels[-1])  # True
    ```
    """
    rows = _rows(points, "points")
    n, d = int(rows.shape[0]), int(rows.shape[1])
    if not 1 <= n_clusters <= min(d, n):
        raise ValueError(
            f"spectral_clustering: n_clusters={n_clusters} is outside [1, {min(d, n)}]"
        )
    if maxiter < 1:
        raise ValueError(f"spectral_clustering: maxiter={maxiter} is below 1")
    leading = (
        rows if n_clusters == d else odt.as_array2d(odt.as_dense(rows[:, :n_clusters]), rows.dtype)
    )
    _, labels, settled = _kmeans(leading, n_clusters, "lloyd", maxiter, "k-means++", _SPECTRAL_SEED)
    if not settled:
        warnings.warn(
            f"spectral_clustering: labels still changed after {maxiter} iterations",
            RuntimeWarning,
            stacklevel=2,
        )
    return labels


def dbscan(
    points: wp.array[wp.vec3] | odt.Array2dFloat,
    radius: float,
    min_points: int = 1,
    *,
    grid: wp.HashGrid | None = None,
) -> odt.Array1dInt32:
    """
    Label each point with its DBSCAN cluster under ``radius`` and ``min_points``, ``-1`` for noise.

    A point is a *core* point when at least ``min_points`` points, itself included, lie within
    ``radius`` of it. Core points within ``radius`` of each other share a cluster; a non-core point
    within ``radius`` of a core point is a *border* point and joins a cluster of one of them; every
    other point is noise. With the default ``min_points=1`` every point is core and the clusters
    are the connected components of the radius graph: Euclidean cluster extraction, the labelling
    behind [`cluster_outlier_mask`][ordito.points.cluster_outlier_mask].

    Clusters are numbered ``0, 1, ...`` in ascending order of their smallest core point's index,
    and a border point within reach of several clusters takes the lowest-numbered. That is the
    order in which Open3D's sequential ``cluster_dbscan`` grows its clusters and the cluster it
    leaves such a point in, so the labels are its labels, not only the same partition.

    Points of any dimension cluster alike, in their own precision: the neighbours are found in a
    hash grid over each point's first three coordinates (zero past its dimension), whose distance
    is at most the points' own, and decided by the distance in every coordinate.

    Parameters
    ----------
    points
        ``(n,)`` points, or ``(n, d)`` ``float32`` or ``float64`` rows.
    radius
        Neighbourhood radius (DBSCAN's ``eps``), inclusive at exactly ``radius``. Must be ``> 0``.
    min_points
        Fewest points, the point itself included, within ``radius`` of a core point. Must be
        ``>= 1``.
    grid
        Optional pre-built hash grid over ``(n,)`` points (or ``(n, 3)`` ``float32`` rows), from
        [`hashgrid_from_points`][ordito.neighbors.hashgrid_from_points].

    Returns
    -------
    odt.Array1dInt32
        ``(n,)`` cluster labels on ``points.device``, ``-1`` for noise.

    Raises
    ------
    ValueError
        If ``radius <= 0``, ``min_points < 1``, ``points`` is neither ``(n,)`` ``wp.vec3`` nor
        ``(n, d)`` ``float32`` / ``float64``, or ``grid`` is given with rows of another layout.
    RuntimeError
        If ``points`` and ``grid`` are not all on one device.

    See Also
    --------
    [`cluster_outlier_mask`][ordito.points.cluster_outlier_mask]
    [`radius_outlier_mask`][ordito.points.radius_outlier_mask]

    Examples
    --------
    Two clumps and a straggler; the straggler has no core point in reach and is noise:

    ```python
    import warp as wp

    import ordito as od

    cloud = wp.array(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [5.0, 0.0, 0.0], [5.1, 0.0, 0.0],
         [5.0, 0.1, 0.0], [9.0, 0.0, 0.0]],
        dtype=wp.vec3,
    )
    labels = od.clustering.dbscan(cloud, 0.2, min_points=3)
    print(labels.numpy().tolist())  # [0, 0, 0, 1, 1, 1, -1]
    ```
    """
    require_same_device(points=points, grid=grid)
    if radius <= 0.0:
        raise ValueError(f"radius must be > 0, got {radius}")
    if min_points < 1:
        raise ValueError(f"min_points must be >= 1, got {min_points}")
    device = wp.get_device(points.device)
    n = int(points.shape[0])
    if n == 0 and points.dtype in (wp.vec3, wp.float32, wp.float64):
        return _launch.empty(0, dtype=wp.int32, device=device)
    rows = _rows(points, "points")
    # The hash grid's positions, its query radius and whether the rows decide a neighbour. A
    # ``wp.vec3`` cloud, or ``(n, 3)`` ``float32`` rows viewed as one, is its own grid and decides
    # with ``in_ball`` (``0``). Other rows are projected onto their first three coordinates in
    # ``float32`` and decided by their own distance (``1``); ``float64`` rows widen the grid's
    # radius by the projection's rounding, at most ``2**-24`` of the largest magnitude a coordinate.
    if points.dtype == wp.vec3:
        positions, grid_radius, exact_rows = cast("wp.array[wp.vec3]", points), radius, 0
    elif rows.dtype == wp.float32 and int(rows.shape[1]) == 3 and rows.is_contiguous:
        positions, grid_radius, exact_rows = rows.view(wp.vec3), radius, 0
    else:
        positions = _launch.empty(n, dtype=wp.vec3, device=device)
        _launch.launch(
            kernel_clustering.PROJECT_POINTS[rows.dtype],
            dim=n,
            inputs=[rows],
            outputs=[positions],
            device=device,
        )
        slack = 0.0
        if rows.dtype == wp.float64:
            # Read back: the largest magnitude bounds the projection's rounding.
            low, high = minmax(rows)
            slack = 2.0**-22 * max(abs(low), abs(high))
        grid_radius, exact_rows = (radius + slack) * (1.0 + 2.0**-22), 1
    if grid is not None and exact_rows:
        raise ValueError("dbscan: grid holds 3-D points; other rows build their own")
    accelerator = (
        hashgrid_from_points(
            positions,
            ball_grid_cell_width(
                grid_radius,
                n,
                device,
                kernel_neighbors.BALL_GRID_WIDE_CELL_QUERIES_CUDA,
                kernel_neighbors.BALL_GRID_WIDE_CELL_QUERIES_CPU,
            ),
        )
        if grid is None
        else grid
    )
    walk = [rows, positions, accelerator.id, grid_radius, radius, exact_rows]
    # Every point is core at ``min_points == 1`` (a ball holds its own center), so the count walk
    # and every core test are skipped there through a null ``core``.
    core = None
    block = kernel_neighbors.WARP_BALL_BLOCK_DIM
    order = warp_ball_order(positions)
    if min_points > 1:
        core = _launch.empty(n, dtype=wp.bool, device=device)
        if order is not None:
            _launch.launch(
                kernel_clustering.BALL_CORE_FLAGS_TOGETHER[rows.dtype],
                dim=_launch.whole_blocks(n, block),
                inputs=[*walk, min_points, order],
                outputs=[core],
                device=device,
                block_dim=block,
            )
        else:
            _launch.launch(
                kernel_clustering.BALL_CORE_FLAGS[rows.dtype],
                dim=n,
                inputs=[*walk, min_points],
                outputs=[core],
                device=device,
            )
    # The core points' radius graph hooked in the walk that finds it, as
    # ``points.cluster_outlier_mask`` does over every point.
    parents = arange(n, device=device)
    if order is not None:
        _launch.launch(
            kernel_clustering.BALL_GRAPH_HOOK_TOGETHER[rows.dtype],
            dim=_launch.whole_blocks(n, block),
            inputs=[*walk, core, order, parents],
            device=device,
            block_dim=block,
        )
    else:
        _launch.launch(
            kernel_clustering.BALL_GRAPH_HOOK[rows.dtype],
            dim=n,
            inputs=[*walk, core, parents],
            device=device,
        )
    roots = _launch.empty(n, dtype=wp.int32, device=device)
    ranks = _launch.empty(n, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_clustering.core_root_flags,
        dim=n,
        inputs=[parents, core],
        outputs=[roots, ranks],
        device=device,
    )
    _launch.array_scan(ranks, ranks, inclusive=True)
    out_labels = _launch.empty(n, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_clustering.DBSCAN_LABELS[rows.dtype],
        dim=n,
        inputs=[*walk, core, roots, ranks],
        outputs=[out_labels],
        device=device,
    )
    return out_labels


def _kmeans(
    rows: odt.Array2dFloat,
    k: int,
    method: str,
    nepochs: float,
    init: str | wp.array[wp.vec3] | odt.Array2dFloat,
    seed: int,
) -> tuple[odt.Array2dFloat, odt.Array1dInt32, bool]:
    """
    Run k-means over validated rows; return the centroids, the labels and whether Lloyd settled.

    ``init`` is ``"random"``, ``"k-means++"`` or the caller's centroids; e-means and o-means always
    settle (they run their passes).
    """
    n, d = int(rows.shape[0]), int(rows.shape[1])
    # The kernels draw from an ``int32`` seed.
    seed %= 2**31
    centroids = odt.empty_2d((k, d), rows.dtype, device=rows.device)
    if isinstance(init, str):
        if init == "random":
            _launch.launch(
                kernel_clustering.INITIAL_ROWS[rows.dtype],
                dim=(k, d),
                inputs=[rows, seed, _half_bits(n)],
                outputs=[centroids],
                device=rows.device,
            )
        else:
            _plusplus_seeds(rows, centroids, seed)
    else:
        start = _rows(init, "init")
        if start.dtype != rows.dtype or tuple(start.shape) != (k, d):
            raise ValueError(f"kmeans: init must be {k} centroids of the points' dtype and layout")
        _launch.copy(centroids, start)
    if method == "lloyd":
        labels, settled = _lloyd(rows, centroids, int(nepochs))
        return centroids, labels, settled
    return centroids, _emeans(rows, centroids, method, float(nepochs), seed), True


def _lloyd(
    rows: odt.Array2dFloat, centroids: odt.Array2dFloat, maxiter: int
) -> tuple[odt.Array1dInt32, bool]:
    """
    Run Lloyd's iteration from ``centroids`` (updated in place); return the last labels.

    And whether the labels settled within ``maxiter`` rounds.

    One step over every row in order with a step size of one, repeated as a device-side loop (after
    a first round issued directly) until a round moves no label; the update after the last
    assignment leaves each centroid the mean of its members.
    """
    device = wp.get_device(rows.device)
    n, d = int(rows.shape[0]), int(rows.shape[1])
    k = int(centroids.shape[0])
    # The state word, the one-step table and the weights, cut from one native fill. The state's
    # loop condition starts set (``wp.capture_while`` reads it before the first round), the step is
    # every row of epoch 0, and the weights are a step of one and no closing weight, written as
    # their ``float64`` bit patterns. One fill, not three uploads, each of which would wait on the
    # work already queued.
    state_size = kernel_clustering.STATE_SIZE
    step_columns = kernel_clustering.STEP_COLUMNS
    initial_state = [0] * state_size
    initial_state[int(kernel_array.LOOP_CONDITION)] = 1
    weight_words = struct.unpack("<4i", struct.pack("<2d", 1.0, 0.0))
    # The weights start on an 8-byte boundary.
    pad = [0] * ((state_size + step_columns) % 2)
    words = _launch.pattern([*initial_state, 0, n, 0, *pad, *weight_words], wp.int32, device)
    weights_start = 4 * (state_size + step_columns + len(pad))
    state = _launch.alias(words, wp.int32, 0, state_size)
    steps = odt.as_array2d(
        _launch.alias(words, wp.int32, 4 * state_size, step_columns).reshape((1, step_columns)),
        wp.int32,
    )
    weights = odt.as_array2d(
        _launch.alias(words, wp.float64, weights_start, kernel_clustering.WEIGHT_COLUMNS).reshape(
            (1, kernel_clustering.WEIGHT_COLUMNS)
        ),
        wp.float64,
    )
    labels = _launch.full(n, -1, dtype=wp.int32, device=device)
    # Two halves of counts and masses, by round parity (``kernels/clustering.step_half``).
    counts = _launch.zeros(2 * _slot_copies(k) * k, dtype=wp.int32, device=device)
    # The masses (written, never read: a step of one replaces them) and the closing sums (a closing
    # weight of zero touches none) share one buffer.
    scratch = _launch.zeros(2 * k, dtype=wp.float64, device=device)
    sums = _batch_sums(rows, k, n)
    assignment = _exact_assignment(device, rows, k, n)
    update = kernel_clustering.UPDATE_CENTROIDS[rows.dtype]

    def lloyd_round() -> None:
        _assign_exact(
            assignment, rows, centroids, steps, n, (0, 0, -1, 0), sums, counts, labels, state
        )
        _launch.launch(
            update,
            dim=(k, d),
            inputs=[sums.launch_pass, sums.out, weights, 0],
            outputs=[counts, scratch, centroids, scratch, scratch, state],
            device=device,
        )
        _launch.launch(
            kernel_array.loop_advance, dim=1, inputs=[maxiter], outputs=[state], device=device
        )

    # The first round runs before the loop is recorded, so the device works while the host
    # records; its closing advance seeds the loop's condition.
    lloyd_round()
    run_device_loop(device, odt.as_dense(state[kernel_array.LOOP_CONDITION_VIEW]), lloyd_round)
    # Read back: whether the last round moved a label decides the caller's warning.
    settled = int(read_scalar(state, int(kernel_clustering.STATE_LAST_PROGRESS))) == 0
    return odt.as_dense(labels), settled


def _emeans(
    rows: odt.Array2dFloat, centroids: odt.Array2dFloat, method: str, nepochs: float, seed: int
) -> odt.Array1dInt32:
    """
    Train ``centroids`` (in place) by e-means or o-means; return the last pass's labels.

    A host loop over the schedule's steps, each step's launches reading their batch and weights
    from its row of the step tables; the revival checks and o-means' cell builds run between steps.
    No step reads anything back. On CUDA a long run of short exact steps is a replayed loop of
    step groups (``_replay_step_groups``).
    """
    device = wp.get_device(rows.device)
    n, d = int(rows.shape[0]), int(rows.shape[1])
    k = int(centroids.shape[0])
    dtype = rows.dtype
    schedule = _schedule(n, d, k, nepochs, method)
    batch = schedule.batch_size
    steps = odt.as_array2d(wp.array(schedule.steps, dtype=wp.int32, device=device), wp.int32)
    weights = odt.as_array2d(
        wp.array(schedule.weights, dtype=wp.float64, device=device), wp.float64
    )
    labels = _launch.full(n, -1, dtype=wp.int32, device=device)
    # Two halves of masses, by step parity (``kernels/clustering.step_half``).
    usage = _launch.full(2 * k, _INIT_USAGE, dtype=wp.float64, device=device)
    close_sums = _launch.zeros(k * d, dtype=wp.float64, device=device)
    close_counts = _launch.zeros(k, dtype=wp.float64, device=device)

    def close() -> odt.Array1dInt32:
        # The closing mean, once every step has run.
        _launch.launch(
            kernel_clustering.CLOSING_CENTROIDS[dtype],
            dim=(k, d),
            inputs=[close_sums, close_counts, schedule.min_count],
            outputs=[centroids],
            device=device,
        )
        return odt.as_dense(labels)

    if not _searches_cells(schedule) and _runs_in_one_block(rows, k, batch):
        _emeans_block(
            rows, centroids, schedule, (steps, weights), seed,
            (labels, usage, close_sums, close_counts),
        )  # fmt: skip
        return close()
    state = _launch.zeros(kernel_clustering.STATE_SIZE, dtype=wp.int32, device=device)
    # Two halves of counts, as the masses'.
    counts = _launch.zeros(2 * _slot_copies(k) * k, dtype=wp.int32, device=device)
    sums = _batch_sums(rows, k, batch)
    half_bits = _half_bits(n)
    revival = _Revival(k, device) if schedule.checks.any() else None
    cells = _Cells(rows, centroids, schedule, seed) if _searches_cells(schedule) else None
    assignment = _exact_assignment(device, rows, k, batch)
    update = kernel_clustering.UPDATE_CENTROIDS[dtype]

    def update_step(t: int) -> None:
        # Step ``t``'s update (``t`` past the state's step base).
        _launch.launch(
            update,
            dim=(k, d),
            inputs=[sums.launch_pass, sums.out, weights, t],
            outputs=[counts, usage, centroids, close_sums, close_counts, state],
            device=device,
        )

    def exact_step(t: int) -> None:
        # Step ``t``'s exact assignment and update.
        walk = (t, seed, half_bits, schedule.last_epoch)
        _assign_exact(assignment, rows, centroids, steps, batch, walk, sums, counts, labels, state)
        update_step(t)

    def check(t: int) -> None:
        # The revival check after step ``t`` (``t`` past the state's step base).
        assert revival is not None
        revival.check(usage, centroids, close_sums, close_counts, schedule, (seed, t), state)

    n_steps = len(schedule.steps)
    if cells is None and _replays_step_groups(device, n_steps, k, d):
        _replay_step_groups(n_steps, exact_step, None if revival is None else check, state)
    elif cells is None:
        for t in range(n_steps):
            exact_step(t)
            if revival is not None and schedule.checks[t]:
                check(t)
    else:
        rows_done = 0
        since_build: int | None = None
        refresh = False
        for t in range(n_steps):
            # o-means' cadence: a build before the first step, re-sorted every five updates in
            # the first pass and rebuilt every half pass after, and here re-sorted after every
            # revival check too.
            first_pass = rows_done < n
            every = _CHECK_UNUSED_EVERY if first_pass else schedule.rebuild_every
            if since_build is None:
                cells.build(_FIRST_BUILD_ITERATIONS, seeded=True)
                since_build = 0
            elif since_build >= every:
                cells.build(0 if first_pass else _REBUILD_ITERATIONS)
                since_build = 0
            elif refresh:
                cells.build(0)
            refresh = False
            since_build += 1
            walk = (t, seed, half_bits, schedule.last_epoch)
            cells.assign(steps, walk, sums, counts, labels, state)
            update_step(t)
            rows_done += int(schedule.steps[t, 1])
            if revival is not None and schedule.checks[t]:
                check(t)
                refresh = True
    return close()


def _runs_in_one_block(rows: odt.Array2dFloat, k: int, batch: int) -> bool:
    """Whether e-means' exact steps run in one block: on CUDA, for steps of few distances."""
    coordinates = k * int(rows.shape[1])
    return (
        wp.get_device(rows.device).is_cuda
        and rows.dtype == wp.float32
        and _register_walk(rows)[0] in kernel_clustering.EMEANS_BLOCK_ROWS
        and k <= kernel_clustering.EMEANS_BLOCK_CLUSTERS
        and coordinates <= kernel_clustering.EMEANS_BLOCK_COORDINATES
        and batch <= _ONE_BLOCK_MAX_BATCH
        and batch * coordinates <= _ONE_BLOCK_MAX_COORDINATES
    )


def _emeans_block(  # cuda only
    rows: odt.Array2dFloat,
    centroids: odt.Array2dFloat,
    schedule: _Schedule,
    tables: tuple[odt.Array2dInt32, odt.Array2dFloat64],
    seed: int,
    outputs: tuple[
        wp.array[wp.int32], wp.array[wp.float64], wp.array[wp.float64], wp.array[wp.float64]
    ],
) -> None:
    """
    Run every step of ``schedule`` and its revival checks in one launch of one block.

    ``tables`` are the uploaded steps and weights; ``outputs`` the labels, the masses and the
    closing sums and counts, which the closing mean reads.
    """
    device = wp.get_device(rows.device)
    n, k = int(rows.shape[0]), int(centroids.shape[0])
    block = kernel_clustering.EMEANS_BLOCK
    # Lanes of a warp sharing one batch point: as many as the batch leaves the block.
    share = max(1, min(block >> (schedule.batch_size - 1).bit_length(), 32))
    labels, usage, close_sums, close_counts = outputs
    revival = _Revival(k, device) if schedule.checks.any() else None
    _launch.launch_tiled(
        kernel_clustering.EMEANS_BLOCK_KERNELS[_register_walk(rows)[0]],
        dim=1,
        inputs=[
            rows,
            *tables,
            seed,
            _half_bits(n),
            n.bit_length(),
            schedule.last_epoch,
            share,
            0 if revival is None else _CHECK_UNUSED_EVERY,
            int(schedule.recency),
            schedule.threshold,
            _SPLIT_EPSILON,
        ],
        outputs=[
            labels,
            usage,
            centroids,
            close_sums,
            close_counts,
            *((None,) * 3 if revival is None else (revival.keys, revival.order, revival.dead)),
        ],
        device=device,
        block_dim=block,
    )


def _replays_step_groups(device: wp.Device, n_steps: int, k: int, d: int) -> bool:
    """Whether e-means' exact steps run as replayed groups: on CUDA, for many short steps."""
    return (
        device.is_cuda
        and n_steps >= _REPLAY_MIN_STEPS
        and k * d <= _REPLAY_MAX_COORDINATES
        and wp.is_conditional_graph_supported()
    )


def _replay_step_groups(  # cuda only
    n_steps: int,
    exact_step: Callable[[int], None],
    check: Callable[[int], None] | None,
    state: wp.array[wp.int32],
) -> None:
    """
    Run ``n_steps`` exact steps as groups of five, each closed by its revival check, replayed.

    The steps between two revival checks issue the same launches whatever their index, so a group
    is recorded once and replayed by ``wp.capture_while``, each launch reading its step as its
    place in the group past the state's step base, which the group's closing
    ``advance_step_group`` moves on. The steps after the last whole group follow directly.
    """
    device = state.device
    group = _CHECK_UNUSED_EVERY
    first_tail = n_steps - n_steps % group

    def step_group() -> None:
        for t in range(group):
            exact_step(t)
        if check is not None:
            check(group - 1)
        _launch.launch(
            kernel_clustering.advance_step_group,
            dim=1,
            inputs=[group, first_tail],
            outputs=[state],
            device=device,
        )

    # The first group runs before the loop is recorded: the device works while the host records,
    # the revival's sort reserves its scratch outside the recording, and the group's closing
    # advance seeds the loop's condition.
    step_group()
    run_device_loop(device, odt.as_dense(state[kernel_array.LOOP_CONDITION_VIEW]), step_group)
    # The base now stands at ``first_tail``; no revival check falls among the remaining steps.
    for t in range(n_steps - first_tail):
        exact_step(t)


class _Schedule(NamedTuple):
    """An e-means or o-means run, decided from ``(n, d, k, nepochs)`` alone."""

    batch_size: int
    # ``(n_steps, STEP_COLUMNS)`` batches and ``(n_steps, WEIGHT_COLUMNS)`` step weights.
    steps: npt.NDArray[np.int32]
    weights: npt.NDArray[np.float64]
    # Whether a revival check follows each step.
    checks: npt.NDArray[np.bool_]
    threshold: float
    last_epoch: int
    # The closing mean's: the least count a centroid keeps it at, and whether a split shares it.
    min_count: float
    recency: bool
    nlist: int
    nprobe: int
    rebuild_every: int


def _schedule(n: int, d: int, k: int, nepochs: float, method: str) -> _Schedule:
    """Resolve the batch size, the steps and their weights, the revivals and o-means' cells."""
    omeans = method == "omeans"
    if omeans:
        law = "throughput" if n <= _THROUGHPUT_MAX_N else "quality"
    else:
        law = "quality" if d <= _AUTO_QUALITY_MAX_D else "throughput"
    coefficient, k_exponent, n_exponent, epoch_exponent = _BATCH_LAWS[law]
    batch = _round_power_of_two(
        coefficient * k**k_exponent * n**n_exponent * nepochs**epoch_exponent
    )
    batch = min(batch, _round_power_of_two(n / 2) if law == "throughput" else n // 2)
    batch = max(1, min(batch, n))
    alpha_coefficient, ak, ab, an, at = _ALPHA_LAW
    alpha0 = min(max(alpha_coefficient * k**ak * batch**ab * n**an * nepochs**at, 1e-4), 1.0)
    epoch_rows = _epoch_rows(n, nepochs)
    rows: list[tuple[int, int, int]] = []
    for epoch, count in enumerate(epoch_rows):
        rows.extend((start, min(batch, count - start), epoch) for start in range(0, count, batch))
    steps = np.array(rows, dtype=np.int32)
    total = len(rows)
    t = np.arange(total)
    cosine = 0.5 * (1.0 + np.cos(math.pi * t / max(1, total)))
    weights = np.zeros((total, kernel_clustering.WEIGHT_COLUMNS))
    weights[:, 0] = alpha0 * (_ALPHA_MIN_FACTOR + (1.0 - _ALPHA_MIN_FACTOR) * cosine)
    last_epoch = len(epoch_rows) - 1
    recency = omeans and nepochs < _RECENCY_CLOSE_BELOW
    if recency:
        # Each batch weighted by exp(-(rows processed after it) / n), over the whole run.
        done = np.cumsum(steps[:, 1])
        weights[:, 1] = np.exp(-(done[-1] - done) / n)
    else:
        weights[:, 1] = (steps[:, 2] == last_epoch).astype(np.float64)
    threshold = 0.0 if d <= _NO_REVIVAL_MAX_D else _UNUSED_THRESHOLD
    checks = (threshold > 0) & ((t + 1) % _CHECK_UNUSED_EVERY == 0)
    steps_per_pass = -(-n // batch)
    nlist = nprobe = 0
    if omeans:
        nlist = min(max(16, -(-(k // 128) // 16) * 16), k)
        nprobe = min(24 if k > 16384 else 12 if d >= 512 else 16, nlist)
    return _Schedule(
        batch_size=batch,
        steps=steps,
        weights=weights,
        checks=checks,
        threshold=threshold,
        last_epoch=last_epoch,
        min_count=_RECENCY_MIN_COUNT if recency else 0.0,
        recency=recency,
        nlist=nlist,
        nprobe=nprobe,
        rebuild_every=max(_CHECK_UNUSED_EVERY, -(-steps_per_pass // 2)),
    )


def _round_power_of_two(value: float) -> int:
    """Round a positive value to the nearest power of two."""
    if value <= 1:
        return 1
    low = 2 ** math.floor(math.log2(value))
    return low if value / low < 2 * low / value else 2 * low


def _epoch_rows(n: int, nepochs: float) -> list[int]:
    """Rows of each pass: whole passes, the fractional part a partial pass before the last."""
    whole = math.floor(nepochs)
    remainder = round((nepochs - whole) * n)
    return [n] * (whole - 1) + ([remainder] if remainder else []) + [n]


def _searches_cells(schedule: _Schedule) -> bool:
    """Whether o-means' assignment searches cells: with every cell probed it is the exact one."""
    return 0 < schedule.nprobe < schedule.nlist


class _Revival:
    """The scratch of the revival checks, and the check itself."""

    def __init__(self, k: int, device: wp.Device) -> None:
        """Allocate the sort's keys and payload (twice ``k``, as the radix sort needs) and list."""
        self.k = k
        self.keys = _launch.empty(2 * k, dtype=wp.float32, device=device)
        self.order = _launch.empty(2 * k, dtype=wp.int32, device=device)
        self.dead = _launch.empty(k, dtype=wp.int32, device=device)

    def check(
        self,
        usage: wp.array[wp.float64],
        centroids: odt.Array2dFloat,
        close_sums: wp.array[wp.float64],
        close_counts: wp.array[wp.float64],
        schedule: _Schedule,
        draw: tuple[int, int],
        state: wp.array[wp.int32],
    ) -> None:
        """
        Split the donors with the largest keys into the dead centroids, all on the device.

        ``draw`` is the seed and the step, which seed the donors' keys.
        """
        device = usage.device
        # Four or more centroids a lane: the keys first, a thread a centroid.
        keyed = self.k >= kernel_clustering.REVIVAL_KEYED_FROM
        if keyed:
            _launch.launch(
                kernel_clustering.revival_keys,
                dim=self.k,
                inputs=[usage, *draw],
                outputs=[self.keys, state],
                device=device,
            )
        _launch.launch_tiled(
            kernel_clustering.revival_candidates,
            dim=1,
            inputs=[usage, schedule.threshold, *draw, int(keyed)],
            outputs=[self.keys, self.order, self.dead, state],
            device=device,
            block_dim=kernel_clustering.REVIVAL_LANES,
        )
        _launch.radix_sort_pairs(self.keys, self.order, self.k)
        _launch.launch(
            kernel_clustering.SPLIT_CENTROIDS[centroids.dtype],
            dim=self.k // 2 + 1,
            inputs=[self.order, self.dead, _SPLIT_EPSILON, int(schedule.recency), draw[1]],
            outputs=[usage, centroids, close_sums, close_counts, state],
            device=device,
        )


class _Cells:
    """o-means' cells over the centroids, and the two-level assignment that searches them."""

    def __init__(
        self, rows: odt.Array2dFloat, centroids: odt.Array2dFloat, schedule: _Schedule, seed: int
    ) -> None:
        """Allocate the cells, their member list and the per-step buckets."""
        device = rows.device
        k, d = int(centroids.shape[0]), int(centroids.shape[1])
        nlist, batch = schedule.nlist, schedule.batch_size
        self.rows = rows
        self.centroids = centroids
        self.seed = seed
        self.nlist = nlist
        self.nprobe = schedule.nprobe
        self.batch = batch
        self.centres = odt.empty_2d((nlist, d), rows.dtype, device=device)
        self.keys = _launch.empty(2 * k, dtype=wp.int32, device=device)
        self.members = _launch.empty(2 * k, dtype=wp.int32, device=device)
        self.offsets = _launch.empty(nlist + 1, dtype=wp.int32, device=device)
        self.batch_rows = _launch.empty(batch, dtype=wp.int32, device=device)
        self.bucket_counts = _launch.zeros(nlist, dtype=wp.int32, device=device)
        self.buckets = _launch.empty(nlist * batch, dtype=wp.int32, device=device)
        self.best = _launch.empty(batch, dtype=wp.uint64, device=device)
        self.end_bit = max(1, (nlist - 1).bit_length())
        # The walks' kernels: a register row's probe keeps a list of exactly ``nprobe`` slots when
        # it can, and its scan reads quads where the dimension allows.
        self.probe = kernel_clustering.PROBE_CELLS[rows.dtype]
        self.scan = kernel_clustering.SCAN_CELLS[rows.dtype]
        width, quads = _register_walk(rows)
        if width:
            short = self.nprobe == kernel_clustering.NPROBE_SHORT
            length = kernel_clustering.NPROBE_SHORT if short else kernel_clustering.NPROBE_MAX
            self.probe = kernel_clustering.PROBE_CELLS_ROWS[width, length]
            self.scan = kernel_clustering.SCAN_CELLS_ROWS[width, quads]

    def build(self, iterations: int, *, seeded: bool = False) -> None:
        """
        Group the centroids into cells by their nearest cell centre.

        The centres start from ``nlist`` centroids drawn at random when ``seeded``, else from the
        current centres, and take ``iterations`` Lloyd updates before the last sort.
        """
        device = self.rows.device
        dtype = self.rows.dtype
        k, d = int(self.centroids.shape[0]), int(self.centroids.shape[1])
        if seeded:
            _launch.launch(
                kernel_clustering.SEED_CELLS[dtype],
                dim=(self.nlist, d),
                inputs=[self.centroids, self.seed, _half_bits(k)],
                outputs=[self.centres],
                device=device,
            )
        for _ in range(iterations):
            self._sort_members()
            _launch.launch(
                kernel_clustering.CELL_MEANS[dtype],
                dim=(self.nlist, d),
                inputs=[self.centroids, self.members, self.offsets],
                outputs=[self.centres],
                device=device,
            )
        self._sort_members()

    def _sort_members(self) -> None:
        """Sort the centroids by nearest cell; write each cell's run offsets."""
        device = self.rows.device
        k = int(self.centroids.shape[0])
        _launch.launch(
            kernel_clustering.NEAREST_CELLS[self.rows.dtype],
            dim=k,
            inputs=[self.centroids, self.centres],
            outputs=[self.keys, self.members],
            device=device,
        )
        _launch.radix_sort_pairs(self.keys, self.members, k, end_bit=self.end_bit)
        _launch.launch(
            kernel_clustering.cell_offsets,
            dim=self.nlist + 1,
            inputs=[_launch.view(self.keys, 0, k)],
            outputs=[self.offsets],
            device=device,
        )

    def assign(
        self,
        steps: odt.Array2dInt32,
        walk: tuple[int, int, int, int],
        sums: _launch.GroupSums,
        counts: wp.array[wp.int32],
        labels: wp.array[wp.int32],
        state: wp.array[wp.int32],
    ) -> None:
        """
        One step's two-level assignment: probe the nearest cells, scan them, commit.

        ``walk`` is the step index and the shuffle's ``(seed, half_bits, capture_epoch)``.
        """
        device = self.rows.device
        dtype = self.rows.dtype
        step, seed, half_bits, capture_epoch = walk
        _launch.launch(
            self.probe,
            dim=self.batch,
            inputs=[
                self.rows,
                self.centres,
                self.offsets,
                steps,
                step,
                seed,
                half_bits,
                self.nprobe,
            ],
            outputs=[self.batch_rows, self.bucket_counts, self.buckets, self.best, state],
            device=device,
        )
        _launch.launch(
            self.scan,
            dim=self.nlist * self.batch,
            inputs=[
                self.rows,
                self.centroids,
                self.members,
                self.offsets,
                self.batch_rows,
                self.bucket_counts,
                self.buckets,
            ],
            outputs=[self.best],
            device=device,
        )
        _launch.launch_group_sums(
            kernel_clustering.SCATTER_BATCH[dtype],
            dim=self.batch,
            inputs=[
                self.rows,
                steps,
                step,
                capture_epoch,
                int(self.centroids.shape[0]),
                self.batch_rows,
                self.best,
            ],
            sums=sums,
            outputs=[counts, labels, self.bucket_counts, state],
            device=device,
        )


def _require_clusters(caller: str, name: str, k: int, rows: odt.Array2dFloat) -> None:
    """Raise unless a cluster count ``k`` is between 1 and the number of points."""
    n = int(rows.shape[0])
    if not 1 <= k <= n:
        raise ValueError(f"{caller}: {name}={k} is outside [1, {n}]")


def _rows(points: wp.array[wp.vec3] | odt.Array2dFloat, name: str) -> odt.Array2dFloat:
    """Return points as ``(n, d)`` scalar rows: a ``wp.vec3`` cloud viewed as ``float32``."""
    if points.ndim == 1 and points.dtype == wp.vec3:
        return odt.as_array2d(points.view(wp.float32), wp.float32)
    if points.ndim != 2 or points.dtype not in (wp.float32, wp.float64):
        raise ValueError(f"{name} must be (n,) wp.vec3 or (n, d) float32 / float64 rows")
    if int(points.shape[0]) == 0 or int(points.shape[1]) == 0:
        raise ValueError(f"{name} is empty")
    return cast("odt.Array2dFloat", points)


def _half_bits(n: int) -> int:
    """Half the bits of the shuffle's Feistel domain, whose ``4**half_bits`` covers ``[0, n)``."""
    return (max(1, (n - 1).bit_length()) + 1) // 2


def _plusplus_seeds(rows: odt.Array2dFloat, centroids: odt.Array2dFloat, seed: int) -> None:
    """
    Draw k-means++ seeds into ``centroids``, from ``seed``.

    The first uniformly, each next in proportion to its squared distance from the nearest seed so
    far; the draws happen on the device, the host supplying only the uniform fractions. One block
    on the CPU and for a small cloud on CUDA (``kernels/clustering.plusplus_block``), else a scan
    and two launches a seed.
    """
    device = wp.get_device(rows.device)
    n, d = int(rows.shape[0]), int(rows.shape[1])
    k = int(centroids.shape[0])
    rng = np.random.default_rng(seed)
    first = int(rng.integers(n))
    distance = _launch.empty(n, dtype=wp.float32, device=device)
    if device.is_cpu or n * d <= _PLUSPLUS_BLOCK_MAX_COORDINATES:
        # Seed 0's fraction is unused: the first draw is ``first``.
        fractions = np.zeros(k, dtype=np.float32)
        fractions[1:] = rng.random(k - 1)
        width = (
            kernel_clustering.PLUSPLUS_BLOCK_LARGE
            if n * d > kernel_clustering.PLUSPLUS_BLOCK_LARGE_FROM
            else kernel_clustering.PLUSPLUS_BLOCK_SMALL
        )
        _launch.launch_tiled(
            kernel_clustering.PLUSPLUS_BLOCK[rows.dtype],
            dim=1,
            inputs=[
                rows,
                _launch.array(fractions, dtype=wp.float32, device=device),
                first,
                distance,
            ],
            outputs=[centroids],
            device=device,
            block_dim=width,
        )
        return
    cumulative = _launch.empty(n, dtype=wp.float32, device=device)
    draw = kernel_clustering.DRAW_SEED[rows.dtype]
    lower = kernel_clustering.SEED_DISTANCES[rows.dtype]
    for seed_index in range(k):
        fraction = 0.0
        if seed_index > 0:
            _launch.array_scan(distance, cumulative, inclusive=True)
            fraction = float(rng.random())
        _launch.launch(
            draw,
            dim=1,
            inputs=[rows, cumulative, fraction, first if seed_index == 0 else -1, seed_index],
            outputs=[centroids],
            device=device,
        )
        if seed_index < k - 1:
            _launch.launch(
                lower,
                dim=n,
                inputs=[rows, centroids, seed_index, int(seed_index == 0)],
                outputs=[distance],
                device=device,
            )


def _assign_exact(
    assignment: tuple[odt.Kernel, int | None],
    rows: odt.Array2dFloat,
    centroids: odt.Array2dFloat,
    steps: odt.Array2dInt32,
    batch: int,
    walk: tuple[int, int, int, int],
    sums: _launch.GroupSums,
    counts: wp.array[wp.int32],
    labels: wp.array[wp.int32],
    state: wp.array[wp.int32],
) -> None:
    """
    Launch one step's exact assignment over up to ``batch`` points.

    ``assignment`` is the run's kernel and block width from ``_exact_assignment``; ``walk`` is the
    step index and the shuffle's ``(seed, half_bits, capture_epoch)``.
    """
    kernel, lanes = assignment
    inputs = [rows, centroids, steps, *walk]
    outputs = [counts, labels, state]
    _launch.launch_group_sums(
        kernel,
        dim=batch,
        inputs=inputs,
        sums=sums,
        outputs=outputs,
        device=rows.device,
        block_dim=lanes,
    )


def _exact_assignment(
    device: wp.Device, rows: odt.Array2dFloat, k: int, batch: int
) -> tuple[odt.Kernel, int | None]:
    """
    Return the exact assignment's kernel for a run's steps, and its block width if tiled.

    A warp form at the width ``_assign_lanes`` picks, or a thread a point; decided once a run,
    since the steps differ only in which rows they read.
    """
    if device.is_cuda and _assigns_by_warp(rows, k, batch * kernel_clustering.ASSIGN_LANES):
        lanes = _assign_lanes(k, batch, int(rows.shape[1]))
        return kernel_clustering.ASSIGN_BATCH_LANES[lanes][rows.dtype], lanes
    return _row_kernel(
        rows, kernel_clustering.ASSIGN_BATCH_ROWS, kernel_clustering.ASSIGN_BATCH
    ), None


def _batch_sums(rows: odt.Array2dFloat, k: int, max_terms: int) -> _launch.GroupSums:
    """
    Allocate the per-centroid coordinate sums of a step, one ``float64`` group a coordinate.

    With the deterministic setting on, every term is a coordinate of the points, so their largest
    magnitude bounds them all and the sums need no field pass.
    """
    bound = None
    if is_deterministic():
        # Read back: the bound sets the exact sums' scale, once a call.
        low, high = minmax(rows)
        bound = max(abs(low), abs(high))
    d = int(rows.shape[1])
    groups = _slot_copies(k) * k * d
    return _launch.group_sums(groups, wp.float64, max_terms, rows.device, bound=bound, fused=True)


def _slot_copies(k: int) -> int:
    """Return the copies of each centroid's sums and member count, more for few centroids."""
    return _SLOT_COPIES if k < _COPIES_BELOW_CLUSTERS else 1


def _row_kernel(
    rows: odt.Array2dFloat,
    by_walk: Mapping[tuple[int, bool], odt.Kernel],
    generic: kernel_array.OverloadTable,
    table: odt.Array2dFloat | None = None,
) -> odt.Kernel:
    """
    Return a walk's register-row kernel for ``float32`` rows that fit one, else its generic one.

    ``by_walk`` is the kernel's variants keyed as ``_register_walk`` returns; ``float64`` rows and
    points of more coordinates than the widest register row take ``generic``. ``table`` is a
    caller's table the walk reads (see ``_register_walk``).
    """
    walk = _register_walk(rows, table)
    return by_walk[walk] if walk[0] else generic[rows.dtype]


def _register_walk(
    rows: odt.Array2dFloat, table: odt.Array2dFloat | None = None
) -> tuple[int, bool]:
    """
    Return a walk's register-row width (``0`` for the generic kernels) and whether it reads quads.

    The register rows read a table row's coordinates as one contiguous run, and on CUDA in quads
    of 16 aligned bytes where the dimension is a multiple of 4. ordito's own tables are both; a
    caller's ``table`` is checked. The CPU reads one coordinate at a time: its quad walks hold the
    point and two sums past the vector registers and spill on every trip.
    """
    width = kernel_clustering.row_width(int(rows.shape[1])) if rows.dtype == wp.float32 else 0
    quads = wp.get_device(rows.device).is_cuda and int(rows.shape[1]) % 4 == 0
    if table is not None:
        if table.strides[1] != 4:
            width = 0
        row_bytes = table.strides[0] or 0
        quads = quads and row_bytes % 16 == 0 and (table.ptr or 0) % 16 == 0
    return width, quads


def _assigns_by_warp(rows: odt.Array2dFloat, k: int, threads: int) -> bool:  # cuda only
    """Whether an exact assignment of ``threads`` threads at a warp a point takes the warp form."""
    few = k < _LANES_MIN_CLUSTERS
    if rows.dtype == wp.float32 and kernel_clustering.row_width(int(rows.shape[1])):
        return threads <= (_LANES_FEW_MAX_THREADS if few else _LANES_MAX_THREADS)
    return not few or threads <= _LANES_GENERIC_FEW_MAX_THREADS


def _assign_lanes(k: int, batch: int, d: int) -> int:  # cuda only
    """Return the lanes a block of the exact assignment's warp form walks ``k`` centroids with."""
    lanes = kernel_clustering.ASSIGN_LANES
    for width in kernel_clustering.ASSIGN_LANE_WIDTHS:
        if 2 * width <= k and batch * width <= _LANES_WIDE_MAX_THREADS:
            lanes = width
    if (
        lanes == kernel_clustering.ASSIGN_LANES
        and d <= _LANES_SHORT_ROW_MAX_D
        and k >= max(_LANES_SHORT_ROW_FROM_CLUSTERS, batch // 2)
    ):
        lanes = 2 * kernel_clustering.ASSIGN_LANES
    return lanes
