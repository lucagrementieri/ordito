"""
Benchmarks for ``ordito.clustering``: k-means, k-means++, spectral clustering and DBSCAN.

The k-means groups (``kmeans_*``, ``kmeans_plusplus``, ``nearest_centroid``) take a **scale**-axis
mesh's vertices, a ``wp.vec3`` cloud of 2.5 k to 164 k points, with the cluster count as the
second axis: few clusters, where a step is short, and many, where the assignment's ``n k``
distance evaluations are the cost. A count above the cloud's size skips. ``spectral_clustering``
runs on the same sweep from 20 eigenpairs computed outside the timed region, and
``dbscan_labels`` (DBSCAN) on the registry's meshes at two mean edges, as the other ball queries
of [`test_points.py`](test_points.py) do.

References
----------
**SciPy** is the one reference library with k-means: ``scipy.cluster.vq.kmeans2`` (Lloyd's
iteration, a NumPy update around the C assignment ``vq``) and ``vq`` itself. ``kmeans_lloyd`` and
``nearest_centroid`` compute what it computes (``tests/test_clustering.py``). ``kmeans_emeans`` and
``kmeans_omeans`` time it as the baseline the e-means paper measures against, Lloyd's iteration at
25 iterations from k-means++ seeds; their results are other local minima of the same objective, so
those rows are not comparable. Every ``kmeans2`` row runs ``minit="++"`` from a fixed seed and
``iter=25`` (``kmeans2`` has no convergence test), and stops at ``n k = 2**24``: its k-means++
start recomputes every point's distance to every seed so far, ``n k**2`` evaluations, so 41 k
points and 1 024 clusters took 54 s a call on one core. **open3d**'s ``cluster_dbscan`` gives
DBSCAN's labels exactly. No reference library computes a spectral clustering of a mesh.
"""

from __future__ import annotations

import warnings

import numpy as np
import open3d as o3d
import pytest
import scipy.cluster.vq as vq
import warp as wp

import ordito as od
import ordito.typing as odt
from conftest import BenchCase

# Cluster counts of each group: few, then many (o-means' two-level search starts above 2 048).
_EMEANS_CLUSTERS = [64, 1024]
_OMEANS_CLUSTERS = [64, 4096]
_LLOYD_CLUSTERS = [16, 256]
_NEAREST_CLUSTERS = [64, 1024]
_PLUSPLUS_CLUSTERS = [8, 64]
# Eigenpairs of each mesh, the input of ``spectral_clustering``, computed once per mesh and device.
_PAIRS = 20
_pairs_cache: dict[tuple[str, str], tuple[wp.array[wp.float64], odt.Array2dFloat64]] = {}
# Lloyd's iterations in both rows of ``kmeans_lloyd``, and SciPy's in every group.
_LLOYD_ITERATIONS = 25
# The largest ``n k`` a ``kmeans2`` row takes.
_KMEANS2_MAX_EVALUATIONS = 1 << 24


def _eigenpairs(bench_case: BenchCase) -> tuple[wp.array[wp.float64], odt.Array2dFloat64]:
    """Return the mesh's ``_PAIRS`` smallest eigenpairs, computed once per mesh and device."""
    key = (bench_case.mesh_name, str(bench_case.device))
    if key not in _pairs_cache:
        _pairs_cache[key] = od.spectral.laplacian_eigenpairs(
            bench_case.vertices_wp, bench_case.faces_wp, _PAIRS
        )
    return _pairs_cache[key]


def _skip_unless_fits(bench_case: BenchCase, k: int) -> None:
    """Skip a cluster count above the cloud's size."""
    if k > bench_case.n_vertices:
        pytest.skip(f"{k} clusters exceed the {bench_case.n_vertices} points")


def _scipy_kmeans(bench_case: BenchCase, k: int) -> None:
    """Time ``kmeans2`` at 25 iterations from k-means++ seeds, the e-means paper's baseline."""
    if bench_case.n_vertices * k > _KMEANS2_MAX_EVALUATIONS:
        pytest.skip("kmeans2's k-means++ start costs n k**2; capped at n k = 2**24")
    points_np = bench_case.vertices_np
    centroids_sp, labels_sp = bench_case.run(
        lambda: vq.kmeans2(
            points_np, k, iter=_LLOYD_ITERATIONS, minit="++", seed=np.random.default_rng(0)
        ),
        rounds=3,
    )
    assert centroids_sp.shape == (k, 3)
    assert labels_sp.shape == (bench_case.n_vertices,)


@pytest.mark.benchmark(group="kmeans_emeans")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito", "scipy")
@pytest.mark.noparity(
    "scipy",
    reason="a different algorithm: e-means' mini-batch moving averages and Lloyd's full passes "
    "end at different local minima of the objective (an 8-dimensional mixture, 8 000 points, 32 "
    "clusters: mean squared distance 0.893 for e-means against 0.951 for kmeans2, medians over "
    "five seeds, the best and worst seeds of each 0.86-0.96 and 0.86-1.05)",
)
@pytest.mark.parametrize("k", _EMEANS_CLUSTERS)
def test_kmeans_emeans(bench_case: BenchCase, k: int) -> None:
    """
    k-means by e-means at its default five passes, against SciPy's Lloyd at 25 iterations.

    The steps run one after another, each a batch assignment and a centroid update: at three
    dimensions the quality batch law takes batches of a few hundred to a few thousand points, so a
    small cloud is a few hundred short steps, and the cost grows with the cloud more slowly than
    its size.
    """
    _skip_unless_fits(bench_case, k)
    if bench_case.kind == "scipy":
        _scipy_kmeans(bench_case, k)
        return
    points = bench_case.vertices_wp
    centroids, labels = bench_case.run(lambda: od.clustering.kmeans(points, k))
    assert centroids.shape == (k,)
    assert labels.shape == (bench_case.n_vertices,)


@pytest.mark.benchmark(group="kmeans_omeans")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito", "scipy")
@pytest.mark.noparity(
    "scipy",
    reason="a different algorithm: o-means' mini-batch moving averages and Lloyd's full passes "
    "end at different local minima of the objective (an 8-dimensional mixture, 8 000 points, 32 "
    "clusters: mean squared distance 0.947 for o-means against 0.951 for kmeans2, medians over "
    "five seeds, the best and worst seeds of each 0.89-1.01 and 0.86-1.05)",
)
@pytest.mark.parametrize("k", _OMEANS_CLUSTERS)
def test_kmeans_omeans(bench_case: BenchCase, k: int) -> None:
    """
    k-means by o-means at its default five passes, against SciPy's Lloyd at 25 iterations.

    At 64 clusters every cell is searched, so the assignment is e-means' exact one under o-means'
    throughput batch law (larger batches, fewer steps); at 4 096 each point searches 16 of 32
    cells, about half the centroids.
    """
    _skip_unless_fits(bench_case, k)
    if bench_case.kind == "scipy":
        _scipy_kmeans(bench_case, k)
        return
    points = bench_case.vertices_wp
    centroids, labels = bench_case.run(lambda: od.clustering.kmeans(points, k, method="omeans"))
    assert centroids.shape == (k,)
    assert labels.shape == (bench_case.n_vertices,)


@pytest.mark.benchmark(group="kmeans_lloyd")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito", "scipy")
@pytest.mark.parametrize("k", _LLOYD_CLUSTERS)
def test_kmeans_lloyd(bench_case: BenchCase, k: int) -> None:
    """
    Lloyd's iteration, at most 25 iterations in both rows.

    ordito's iteration ends early once no point changes cluster, which SciPy's ``kmeans2`` does
    not test for; each of its rounds is a device-side loop iteration with no readback. The rows
    start from different seeds (random points against k-means++), so their iteration counts
    differ; the tests compare the two from the same seeds.
    """
    _skip_unless_fits(bench_case, k)
    if bench_case.kind == "scipy":
        _scipy_kmeans(bench_case, k)
        return
    points = bench_case.vertices_wp
    with warnings.catch_warnings():
        # Not settled within 25 iterations: expected on the larger clouds.
        warnings.simplefilter("ignore", RuntimeWarning)
        centroids, labels = bench_case.run(
            lambda: od.clustering.kmeans(points, k, method="lloyd", nepochs=_LLOYD_ITERATIONS)
        )
    assert centroids.shape == (k,)
    assert labels.shape == (bench_case.n_vertices,)


@pytest.mark.benchmark(group="kmeans_plusplus")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito")
@pytest.mark.parametrize("k", _PLUSPLUS_CLUSTERS)
def test_kmeans_plusplus(bench_case: BenchCase, k: int) -> None:
    """
    k-means++ seeds: ``k`` dependent rounds of a draw, a weight pass and a scan.

    Each round draws a point in proportion to the weights, lowers every point's weight to its
    distance from the new seed, and scans the weights. Ordito-only: SciPy's k-means++ is private to
    ``kmeans2`` (its ``minit="++"`` rows above pay for it inside the call).
    """
    _skip_unless_fits(bench_case, k)
    points = bench_case.vertices_wp
    centroids = bench_case.run(lambda: od.clustering.kmeans_plusplus(points, k))
    assert centroids.shape == (k,)


@pytest.mark.benchmark(group="nearest_centroid")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito", "scipy")
@pytest.mark.parametrize("k", _NEAREST_CLUSTERS)
def test_nearest_centroid(bench_case: BenchCase, k: int) -> None:
    """
    Every point's nearest of ``k`` centroids (every ``n / k``-th point), by a full comparison.

    One pass of ``n k`` distance evaluations, a thread a point; SciPy's ``vq`` is the same loop in
    C on one core and returns the Euclidean distance where ordito returns its square.
    """
    _skip_unless_fits(bench_case, k)
    step = bench_case.n_vertices // k
    if bench_case.kind == "scipy":
        points_np = bench_case.vertices_np
        centroids_np = points_np[::step][:k].copy()
        labels_sp, _ = bench_case.run(lambda: vq.vq(points_np, centroids_np))
        assert labels_sp.shape == (bench_case.n_vertices,)
        return
    points = bench_case.vertices_wp
    centroids_np = bench_case.vertices_np[::step][:k]
    centroids = wp.array(centroids_np, dtype=wp.vec3, device=points.device)
    labels, distances = bench_case.run(lambda: od.clustering.nearest_centroid(points, centroids))
    assert labels.shape == (bench_case.n_vertices,)
    assert distances.shape == (bench_case.n_vertices,)


@pytest.mark.benchmark(group="spectral_clustering")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito")
def test_spectral_clustering(bench_case: BenchCase) -> None:
    """
    Eight parts by k-means over the first eight eigenvectors: seeding and Lloyd to a fixpoint.

    From 20 eigenpairs computed outside the timed region and kept per mesh.
    """
    _, vectors = _eigenpairs(bench_case)
    rows = vectors.transpose()
    labels = bench_case.run(lambda: od.clustering.spectral_clustering(rows, 8))
    assert labels.shape == (bench_case.n_vertices,)


@pytest.mark.benchmark(group="dbscan_labels")
@pytest.mark.benchlibs("ordito", "open3d")
def test_dbscan_labels(bench_case: BenchCase) -> None:
    """
    DBSCAN at two mean edges and ``min_points = 6``: a count walk, a hook walk, a label walk.

    open3d's ``cluster_dbscan`` stores every point's radius search and grows its clusters on one
    thread; the labels are equal (``tests/test_clustering.py``).
    """
    radius = 2.0 * bench_case.mean_edge
    if bench_case.kind == "open3d":
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(bench_case.vertices_np))
        labels_o3d = bench_case.run(lambda: pcd.cluster_dbscan(eps=radius, min_points=6))
        assert len(labels_o3d) == bench_case.n_vertices
        return
    points = bench_case.vertices_wp
    labels = bench_case.run(lambda: od.clustering.dbscan_labels(points, radius, 6))
    assert labels.shape == (bench_case.n_vertices,)
