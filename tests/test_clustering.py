"""Tests for ``ordito.clustering``: k-means, k-means++, spectral clustering and DBSCAN."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import scipy.cluster.vq as vq
import scipy.spatial
import trimesh as tm
import warp as wp

import ordito.clustering as od
import ordito.spectral as od_spectral
import ordito.typing as odt
from ordito.kernels import clustering as kernel_clustering
from tests.comparisons import by_warps_and_by_walks, same_partition
from tests.conftest import MESHES, bounds_checked
from tests.conversions import points_to_open3d, points_to_warp, warp_empty

# Points of the synthetic mixtures: an overlapping Gaussian mixture, as embeddings are, of
# ``_CENTRES`` components of different spreads and weights.
_CENTRES = 24


def _mixture(n: int, d: int, seed: int) -> np.ndarray:
    """Return ``(n, d)`` ``float64`` points of an overlapping Gaussian mixture."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0.0, 1.0, (_CENTRES, d))
    spreads = rng.uniform(0.05, 0.4, _CENTRES)
    labels = rng.choice(_CENTRES, n, p=rng.dirichlet(np.full(_CENTRES, 2.0)))
    return centres[labels] + rng.normal(0.0, 1.0, (n, d)) * spreads[labels, None]


@pytest.mark.parity("kmeans_lloyd", "scipy")
@pytest.mark.parametrize("mesh_name", MESHES)
def test_kmeans_lloyd_matches_scipy(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A, against ``scipy.cluster.vq.kmeans2`` from the same seeds, on a mesh's vertices.

    Both run Lloyd's iteration from the same 12 vertices (``minit="matrix"``) on the same
    ``float64`` points, which ends at one fixed point: the labels must agree exactly and every
    centroid be its members' mean, as SciPy returns it. SciPy runs 300 iterations, past the fixed
    point; ordito stops there. A wrong assignment rule, an update off the members' mean or a loop
    stopping early would each leave another partition.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    points_np = mesh_wp.points.numpy().astype(np.float64)
    seeds_np = points_np[np.random.default_rng(5).choice(len(points_np), 12, replace=False)]
    centroids_sp, labels_sp = vq.kmeans2(points_np, seeds_np.copy(), iter=300, minit="matrix")
    assert np.unique(labels_sp).size == 12
    device = mesh_wp.points.device
    points_wp = wp.array(points_np, dtype=wp.float64, device=device)
    seeds_wp = wp.array(seeds_np, dtype=wp.float64, device=device)

    centroids_wp, labels_wp = od.kmeans(points_wp, 12, method="lloyd", init=seeds_wp)

    assert np.array_equal(labels_wp.numpy(), labels_sp)
    assert np.allclose(centroids_wp.numpy(), centroids_sp, rtol=1e-5, atol=1e-5)


def test_kmeans_takes_vec3_points(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """Ordito against ordito: a ``wp.vec3`` cloud clusters as its ``(n, 3)`` ``float32`` rows."""
    _, mesh_wp = sphere_irregular
    points = mesh_wp.points
    rows = wp.array(points.numpy(), dtype=wp.float32, device=points.device)

    centroids_vec3, labels_vec3 = od.kmeans(points, 16)
    centroids_rows, labels_rows = od.kmeans(rows, 16)

    assert centroids_vec3.dtype == wp.vec3
    assert centroids_vec3.shape == (16,)
    assert np.array_equal(labels_vec3.numpy(), labels_rows.numpy())
    assert np.array_equal(centroids_vec3.numpy(), centroids_rows.numpy())
    assert np.unique(labels_vec3.numpy()).size == 16


@pytest.mark.parametrize(
    ("method", "nepochs", "d"),
    [("emeans", 3.0, 2), ("emeans", 2.5, 5), ("omeans", 1.5, 4), ("omeans", 3.0, 3)],
)
def test_kmeans_follows_the_recipe(
    device: str, method: od.KMeansMethod, nepochs: float, d: int
) -> None:
    """
    Not a library comparison: e-means and o-means as their recipes step, ported to NumPy.

    The reference implementations (faiss's ``contrib/e_means``, owlgebra-ai's ``contrib/o_means``)
    are not test dependencies, so their recipes are ported here (``_reference_emeans``) and run
    over the same shuffles and random draws, which the port derives from Warp's hash as the
    kernels do. The port takes the steps and weights ``ordito.clustering._schedule`` resolves
    (pinned to faiss's laws by ``test_schedule_follows_faiss_laws``) and replays every update,
    revival check and closing step on the host in ``float64``, so the labels must agree exactly and
    the centroids to rounding. The cases cover two dimensions (no revival), a fractional pass, five
    dimensions with revival and o-means' recency-weighted closing (``nepochs < 2``). An update off
    the EMA, a revival splitting other pairs or a closing over the wrong rows would each move the
    centroids.
    """
    points_np = _mixture(3000, d, seed=d)
    k = 20
    points_wp = wp.array(points_np, dtype=wp.float64, device=device)
    centroids_np, labels_np = _reference_emeans(points_np, k, method, nepochs, seed=7)
    assert np.unique(labels_np).size > 1

    centroids_wp, labels_wp = od.kmeans(points_wp, k, method=method, nepochs=nepochs, seed=7)

    assert np.array_equal(labels_wp.numpy(), labels_np)
    assert np.allclose(centroids_wp.numpy(), centroids_np, rtol=1e-9, atol=1e-9)


def _reference_emeans(
    points: np.ndarray, k: int, method: str, nepochs: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run e-means (or o-means with every cell probed) as faiss's ``NumpyEmeans`` steps it.

    Algorithm 1 of the e-means paper over ``_schedule``'s steps: each step's rows are the epoch's
    shuffle at the step's positions, assigned to their nearest centroid; the masses decay and the
    centroids move towards the batch means by ``alpha n_j / N_j``; every revival check splits the
    donors with the largest Gumbel keys into the dead centroids; the closing sums give the result.
    """
    n, d = points.shape
    schedule = od._schedule(n, d, k, nepochs, method)
    half_bits = od._half_bits(n)
    centroids = points[_shuffled(np.arange(k), n, half_bits, _epoch_key(seed, -1))].copy()
    usage = np.full(k, od._INIT_USAGE)
    close_sums = np.zeros((k, d))
    close_counts = np.zeros(k)
    labels = np.full(n, -1)
    orders: dict[int, np.ndarray] = {}
    for t, (start, count, epoch) in enumerate(schedule.steps):
        if epoch not in orders:
            orders[epoch] = _shuffled(np.arange(n), n, half_bits, _epoch_key(seed, int(epoch)))
        rows = orders[epoch][start : start + count]
        batch = points[rows]
        nearest = ((batch[:, None, :] - centroids[None]) ** 2).sum(axis=2).argmin(axis=1)
        if epoch == schedule.last_epoch:
            labels[rows] = nearest
        members = np.bincount(nearest, minlength=k).astype(np.float64)
        sums = np.zeros((k, d))
        np.add.at(sums, nearest, batch)
        alpha, close = schedule.weights[t]
        touched = members > 0
        if alpha != 1.0:
            usage *= 1.0 - alpha
        else:
            usage[touched] = 0.0
        usage[touched] += alpha * members[touched]
        weight = alpha * members[touched] / usage[touched]
        means = sums[touched] / members[touched, None]
        position = centroids[touched]
        centroids[touched] = np.where(
            (weight == 1.0)[:, None], means, position + weight[:, None] * (means - position)
        )
        if close > 0:
            close_sums += close * sums
            close_counts += close * members
        if schedule.checks[t]:
            _reference_revival(centroids, usage, close_sums, close_counts, schedule, seed, t)
    kept = close_counts > schedule.min_count
    centroids[kept] = close_sums[kept] / close_counts[kept, None]
    return centroids, labels


def _reference_revival(
    centroids: np.ndarray,
    usage: np.ndarray,
    close_sums: np.ndarray,
    close_counts: np.ndarray,
    schedule: od._Schedule,
    seed: int,
    step: int,
) -> None:
    """Revive by mass in place, as faiss does, splitting as o-means does."""
    k = usage.size
    limit = schedule.threshold * usage.sum() / k
    dead = usage < limit
    donors = ~dead & (usage > 0)
    check_seed = int(_rand_init(np.uint32(seed), np.uint32(step))[0] >> np.uint32(1))
    uniform = _randf(_rand_init(np.uint32(check_seed), np.arange(k, dtype=np.uint32)))
    uniform = np.maximum(uniform.astype(np.float64), 1e-300)
    with np.errstate(divide="ignore"):
        keys = (-(np.log(usage) - np.log(-np.log(uniform)))).astype(np.float32)
    keys[~donors] = np.float32(3.0e38)
    order = np.argsort(keys, kind="stable")
    dead_list = np.flatnonzero(dead)
    epsilon = np.where(
        np.arange(centroids.shape[1]) % 2 == 0, od._SPLIT_EPSILON, -od._SPLIT_EPSILON
    )
    for donor, child in zip(order, dead_list[: min(dead.sum(), donors.sum())], strict=False):
        value = centroids[donor].copy()
        centroids[donor] = value * (1.0 - epsilon)
        centroids[child] = value * (1.0 + epsilon)
        if np.array_equal(centroids[donor], centroids[child]):
            centroids[child, 0] += 1e-30
        usage[donor] = usage[child] = 0.5 * usage[donor]
        if schedule.recency:
            close_sums[donor] = close_sums[child] = 0.5 * close_sums[donor]
            close_counts[donor] = close_counts[child] = 0.5 * close_counts[donor]


def _shuffled(positions: np.ndarray, n: int, half_bits: int, key: int) -> np.ndarray:
    """``kernels/clustering.shuffled_position`` over an array: the cycle-walked Feistel network."""
    mask = np.uint32((1 << half_bits) - 1)
    shift = np.uint32(half_bits)
    x = positions.astype(np.uint32)
    walking = np.ones(x.size, dtype=bool)
    while walking.any():
        left = x[walking] >> shift
        right = x[walking] & mask
        for r in range(6):
            mixed = _rand_init(np.uint32(key + r), right) & mask
            left, right = right, left ^ mixed
        x[walking] = (left << shift) | right
        walking &= x >= n
    return x.astype(np.int64)


def _epoch_key(seed: int, epoch: int) -> int:
    """``kernels/clustering.epoch_key``: the shuffle key of an epoch."""
    return int(_rand_init(np.uint32(seed), np.uint32(epoch + 1))[0] >> np.uint32(1))


def _rand_init(seed: np.uint32, offset: np.ndarray | np.uint32) -> np.ndarray:
    """Warp's ``rand_init(seed, offset)``: ``rand_pcg(seed + rand_pcg(offset))``."""
    with np.errstate(over="ignore"):
        return _rand_pcg(np.uint32(seed) + _rand_pcg(np.asarray(offset, dtype=np.uint32)))


def _rand_pcg(state: np.ndarray) -> np.ndarray:
    """Warp's ``rand_pcg`` hash, in wrapping ``uint32`` arithmetic."""
    state = np.atleast_1d(np.asarray(state, dtype=np.uint32))
    with np.errstate(over="ignore"):
        b = state * np.uint32(747796405) + np.uint32(2891336453)
        c = ((b >> ((b >> np.uint32(28)) + np.uint32(4))) ^ b) * np.uint32(277803737)
    return (c >> np.uint32(22)) ^ c


def _randf(state: np.ndarray) -> np.ndarray:
    """Warp's ``randf`` of a state: the top 24 bits of the next hash, in ``[0, 1)``."""
    return (_rand_pcg(state) >> np.uint32(8)).astype(np.float32) * np.float32(1.0 / 16777216.0)


@pytest.mark.parametrize(
    ("n", "k", "d", "nepochs", "law"),
    [
        (3000, 20, 2, 3.0, "quality"),
        (200_000, 1000, 64, 5.0, "throughput"),
        (100, 7, 3, 1.5, "quality"),
    ],
)
def test_schedule_follows_faiss_laws(n: int, k: int, d: int, nepochs: float, law: str) -> None:
    """
    Not a library comparison: the batch and step laws against faiss's, transcribed.

    faiss's ``contrib/e_means`` is not a test dependency, so its laws are transcribed
    (``_faiss_recipe``, from ``base.py``) and the batch size, initial step, rows a pass and
    cosine-annealed steps compared with ``_schedule``'s. The cases take both batch laws and a
    fractional pass; a constant or a law's exponent off would move the batch.
    """
    batch_faiss, alpha0_faiss, epoch_rows_faiss = _faiss_recipe(n, k, nepochs, law)
    schedule = od._schedule(n, d, k, nepochs, "emeans")
    epoch_rows = np.bincount(schedule.steps[:, 2], weights=schedule.steps[:, 1]).astype(int)

    assert schedule.batch_size == batch_faiss
    assert epoch_rows.tolist() == epoch_rows_faiss
    total = len(schedule.steps)
    for t in (0, total // 3, total - 1):
        cosine = 0.5 * (1.0 + math.cos(math.pi * t / total))
        assert math.isclose(schedule.weights[t, 0], alpha0_faiss * (0.1 + 0.9 * cosine))


def _faiss_recipe(n: int, k: int, nepochs: float, law: str) -> tuple[int, float, list[int]]:
    """Return the batch, step and rows of faiss's ``_resolve_recipe`` and ``_epoch_rows`` (MIT)."""
    coefficient, k_exp, n_exp, iter_exp = {
        "throughput": (0.035134, 0.134749, 0.876473, 0.813344),
        "quality": (0.00439175, 0.134749, 0.876473, 0.813344),
    }[law]

    def round_power_of_two(value: float) -> int:
        if value <= 1:
            return 1
        low = 2 ** math.floor(math.log2(value))
        high = 2 * low
        return low if value / low < high / value else high

    batch = round_power_of_two(coefficient * k**k_exp * n**n_exp * nepochs**iter_exp)
    batch = min(batch, round_power_of_two(n / 2)) if law == "throughput" else min(batch, n // 2)
    batch = max(1, min(batch, n))
    alpha0 = 0.8244 * k**-0.4617 * batch**0.9003 * n**-0.4498 * nepochs**-0.1057
    alpha0 = min(max(alpha0, 1e-4), 1.0)
    whole = math.floor(nepochs)
    remainder = round((nepochs - whole) * n)
    rows = [n] * (whole - 1) + ([remainder] if remainder else []) + [n]
    return batch, alpha0, rows


@pytest.mark.parametrize("method", ["emeans", "omeans", "lloyd"])
def test_kmeans_centroids_are_label_means(device: str, method: od.KMeansMethod) -> None:
    """
    Not a library comparison: an invariant of every method's result, checked by NumPy.

    Each centroid with points is the mean of the points labelled with it (the last pass's means,
    or Lloyd's last update), which every label must point at, so ``kmeans2``'s convention holds;
    an empty centroid keeps a position. A closing step over another pass, or labels taken before
    the last pass, would break it.
    """
    points_np = _mixture(4000, 6, seed=1)
    points_wp = wp.array(points_np, dtype=wp.float64, device=device)

    centroids_wp, labels_wp = od.kmeans(
        points_wp, 30, method=method, nepochs=3 if method != "lloyd" else None
    )

    labels_np = labels_wp.numpy()
    centroids_np = centroids_wp.numpy()
    assert labels_np.min() >= 0
    assert labels_np.max() < 30
    used = np.unique(labels_np)
    assert used.size > 20
    for j in used:
        assert np.allclose(
            centroids_np[j], points_np[labels_np == j].mean(axis=0), rtol=1e-9, atol=1e-12
        )


def test_kmeans_two_level_search_is_exact_with_every_cell_probed(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: o-means' two-level search, probing every cell, is the exact assignment.

    3 000 clusters make 32 cells, so o-means searches cells. Run three ways from one seed: with the
    exact assignment forced, with every cell probed, and as it ships (16 of the 32 cells). The
    second must label every point as the first does, and so leave the same centroids: a probe
    dropping a cell, a scan missing a member or a packed key read back wrongly would each change a
    label. The third may miss a point's nearest centroid, at a cost bounded by its objective within
    2 % of the exact run's; in eight dimensions it does miss some, so it is checked to differ.
    """
    points_np = np.random.default_rng(3).random((12_000, 8)).astype(np.float32)
    points_wp = wp.array(points_np, dtype=wp.float32, device=device)
    original = od._schedule

    def every_cell(n: int, d: int, k: int, nepochs: float, method: str) -> od._Schedule:
        schedule = original(n, d, k, nepochs, method)
        assert schedule.nprobe < schedule.nlist == 32
        return schedule._replace(nprobe=schedule.nlist)

    with monkeypatch.context() as patch:
        patch.setattr(od, "_searches_cells", lambda _: False)
        exact_centroids, exact_labels = od.kmeans(
            points_wp, 3000, method="omeans", nepochs=2, seed=4
        )
    with monkeypatch.context() as patch:
        patch.setattr(od, "_schedule", every_cell)
        patch.setattr(od, "_searches_cells", lambda schedule: schedule.nlist > 0)
        probed_centroids, probed_labels = od.kmeans(
            points_wp, 3000, method="omeans", nepochs=2, seed=4
        )
    searched_centroids, _ = od.kmeans(points_wp, 3000, method="omeans", nepochs=2, seed=4)

    assert np.array_equal(probed_labels.numpy(), exact_labels.numpy())
    assert np.array_equal(probed_centroids.numpy(), exact_centroids.numpy())
    assert not np.array_equal(searched_centroids.numpy(), exact_centroids.numpy())
    _, exact_distances = od.nearest_centroid(points_wp, exact_centroids)
    _, searched_distances = od.nearest_centroid(points_wp, searched_centroids)
    assert searched_distances.numpy().mean() < 1.02 * exact_distances.numpy().mean()


@pytest.mark.parametrize(("d", "nprobe"), [(5, 16), (5, 20), (8, 16), (8, 20)])
def test_kmeans_two_level_register_rows_match_the_generic_kernels(
    device: str, monkeypatch: pytest.MonkeyPatch, d: int, nprobe: int
) -> None:
    """
    Ordito against ordito: o-means' register-row walks label as the generic kernels do.

    The register-row probe and scan read the table a row (or a quad) at a time and keep the probe
    list in registers, but sum the same terms in the same order, so a run with every walk on the
    generic kernels (``_register_walk`` giving width 0) must give the same labels and centroids
    bit for bit. 3 000 clusters make 32 cells. Five dimensions take the scan's one member a trip,
    eight its quads and two members a trip; 16 probes take the probe's short list, 20 its 32 slots
    with the last 12 skipped. A probe list keeping the wrong cells, a pair compared out of member
    order or a coordinate read off its row would each move a label. The bucket appends are shared
    with the generic probe; the every-cell test above pins them to the exact assignment.
    """
    points_np = np.random.default_rng(d).random((12_000, d)).astype(np.float32)
    points_wp = wp.array(points_np, dtype=wp.float32, device=device)
    original = od._schedule

    def probing(n: int, dim: int, k: int, nepochs: float, method: str) -> od._Schedule:
        schedule = original(n, dim, k, nepochs, method)
        assert schedule.nlist == 32
        return schedule._replace(nprobe=nprobe)

    monkeypatch.setattr(od, "_schedule", probing)
    row_centroids, row_labels = od.kmeans(points_wp, 3000, method="omeans", nepochs=2, seed=5)
    monkeypatch.setattr(od, "_register_walk", lambda *_: (0, False))
    generic_centroids, generic_labels = od.kmeans(
        points_wp, 3000, method="omeans", nepochs=2, seed=5
    )

    assert np.unique(generic_labels.numpy()).size > 2000
    assert np.array_equal(row_labels.numpy(), generic_labels.numpy())
    assert np.array_equal(row_centroids.numpy(), generic_centroids.numpy())


@pytest.mark.parametrize("method", ["emeans", "lloyd"])
@pytest.mark.parametrize("d", [5, 8])
def test_kmeans_exact_register_rows_match_the_generic_kernels(
    device: str, monkeypatch: pytest.MonkeyPatch, method: od.KMeansMethod, d: int
) -> None:
    """
    Ordito against ordito: the exact assignment's register rows label as the generic kernel does.

    A thread a point (the warp form held off) walks every centroid against a register row; five
    dimensions read one coordinate at a time, eight two centroids a trip in quads. Both sum the
    terms of ``row_square_distance`` in its order and compare in index order, so the run must give
    the generic kernel's labels and centroids bit for bit: a pair compared out of order, a
    trailing centroid of an odd count skipped or a quad read off its row would move a label.
    """
    points_np = np.random.default_rng(d).random((6000, d)).astype(np.float32)
    points_wp = wp.array(points_np, dtype=wp.float32, device=device)
    monkeypatch.setattr(od, "_assigns_by_warp", lambda *_: False)
    monkeypatch.setattr(od, "_ONE_BLOCK_MAX_BATCH", 0)
    row_centroids, row_labels = od.kmeans(points_wp, 101, method=method, seed=3)
    monkeypatch.setattr(od, "_register_walk", lambda *_: (0, False))
    generic_centroids, generic_labels = od.kmeans(points_wp, 101, method=method, seed=3)

    assert np.unique(generic_labels.numpy()).size > 90
    assert np.array_equal(row_labels.numpy(), generic_labels.numpy())
    assert np.array_equal(row_centroids.numpy(), generic_centroids.numpy())


@pytest.mark.parametrize(
    ("method", "nepochs", "n", "d", "k"),
    [("emeans", 5, 700, 3, 60), ("emeans", 2.5, 3000, 8, 40), ("omeans", 1.5, 1500, 5, 300)],
)
def test_kmeans_in_one_block_matches_the_launches(
    device: str,
    monkeypatch: pytest.MonkeyPatch,
    method: od.KMeansMethod,
    nepochs: float,
    n: int,
    d: int,
    k: int,
) -> None:
    """
    Ordito against ordito: a small run's one block trains the centroids its launches do.

    On CUDA a run of small steps keeps its centroids and batch sums in one block's memory
    (``kernels/clustering.emeans_block``), the launch-a-step form scattering the same exact sums, so
    labels are equal and centroids agree to rounding. The cases revive centroids (asserted: with the
    checks off the centroids differ), and the o-means one closes on the recency-weighted mean, whose
    sums a split shares. The CPU has the launches alone.
    """
    if device == "cpu":
        pytest.skip("one block runs one lane on the CPU, which keeps the launches")
    points_wp = wp.array(_mixture(n, d, seed=8), dtype=wp.float32, device=device)
    blocks: list[int] = []
    in_one_block = od._emeans_block

    def counted(*args: Any) -> None:
        blocks.append(1)
        in_one_block(*args)

    monkeypatch.setattr(od, "_emeans_block", counted)
    centroids, labels = od.kmeans(points_wp, k, method=method, nepochs=nepochs, seed=4)
    assert len(blocks) == 1
    with monkeypatch.context() as patch:
        patch.setattr(od, "_CHECK_UNUSED_EVERY", 10**6)
        unrevived, _ = od.kmeans(points_wp, k, method=method, nepochs=nepochs, seed=4)
    assert not np.allclose(centroids.numpy(), unrevived.numpy(), rtol=1e-5, atol=1e-5)
    blocks.clear()
    monkeypatch.setattr(od, "_ONE_BLOCK_MAX_BATCH", 0)
    launched, launched_labels = od.kmeans(points_wp, k, method=method, nepochs=nepochs, seed=4)
    assert not blocks
    assert np.unique(launched_labels.numpy()).size > 1
    assert np.array_equal(labels.numpy(), launched_labels.numpy())
    assert np.allclose(centroids.numpy(), launched.numpy(), rtol=1e-5, atol=1e-5)


def test_kmeans_is_reproducible(device: str) -> None:
    """Ordito against ordito: with the deterministic setting on, a call repeats bit for bit."""
    points_np = _mixture(3000, 5, seed=2)
    points_wp = wp.array(points_np, dtype=wp.float32, device=device)
    first_centroids, first_labels = od.kmeans(points_wp, 25, seed=3)
    second_centroids, second_labels = od.kmeans(points_wp, 25, seed=3)
    assert np.array_equal(first_labels.numpy(), second_labels.numpy())
    assert np.array_equal(first_centroids.numpy(), second_centroids.numpy())
    assert np.unique(first_labels.numpy()).size > 1


def test_kmeans_k_equal_to_n_keeps_every_point(device: str) -> None:
    """
    Not a library comparison: with one cluster a point, each point is its own centroid.

    In two dimensions, where e-means revives no centroid (a revival may move a centroid off its
    point, which another then shares).
    """
    points_np = _mixture(64, 2, seed=4)
    points_wp = wp.array(points_np, dtype=wp.float64, device=device)
    for method in ("emeans", "lloyd"):
        centroids_wp, labels_wp = od.kmeans(points_wp, 64, method=method)
        labels_np = labels_wp.numpy()
        assert np.unique(labels_np).size == 64
        assert np.allclose(centroids_wp.numpy()[labels_np], points_np)


def test_kmeans_lloyd_warns_when_out_of_iterations(device: str) -> None:
    """Not a parity assert: one Lloyd iteration moves every label from unassigned, so it warns."""
    points_wp = wp.array(_mixture(500, 3, seed=5), dtype=wp.float64, device=device)
    with pytest.warns(RuntimeWarning, match="still changed"):
        od.kmeans(points_wp, 8, method="lloyd", nepochs=1)


def test_kmeans_rejects_bad_arguments(device: str) -> None:
    """Not a parity assert: every documented ``ValueError`` of ``kmeans``."""
    points_wp = wp.array(_mixture(100, 3, seed=6), dtype=wp.float64, device=device)
    with pytest.raises(ValueError, match="outside"):
        od.kmeans(points_wp, 0)
    with pytest.raises(ValueError, match="outside"):
        od.kmeans(points_wp, 101)
    with pytest.raises(ValueError, match="init"):
        od.kmeans(points_wp, 4, init="kmeans++")  # pyright: ignore[reportCallIssue, reportArgumentType]
    with pytest.raises(ValueError, match="method"):
        od.kmeans(points_wp, 4, method="kmeans++")  # pyright: ignore[reportCallIssue, reportArgumentType]
    with pytest.raises(ValueError, match="nepochs"):
        od.kmeans(points_wp, 4, nepochs=0.5)
    with pytest.raises(ValueError, match="nepochs"):
        od.kmeans(points_wp, 4, method="lloyd", nepochs=2.5)
    with pytest.raises(ValueError, match="init"):
        od.kmeans(points_wp, 4, init=wp.zeros((3, 3), dtype=wp.float64, device=device))
    with pytest.raises(ValueError, match="init"):
        od.kmeans(points_wp, 4, init=wp.zeros((4, 3), dtype=wp.float32, device=device))
    with pytest.raises(ValueError, match="points"):
        od.kmeans(wp.zeros(10, dtype=wp.float64, device=device), 2)


def test_kmeans_plusplus_spreads_over_separated_blobs(device: str) -> None:
    """
    Not a library comparison: k-means++ seeds spread one to each of three far blobs.

    SciPy's k-means++ (``kmeans2``'s ``minit="++"``) draws from its own stream, so no reference
    draws these seeds; the seeding's defining property is checked instead. Three blobs 50 spreads
    apart: a draw in proportion to squared distance puts the second and third seeds in the empty
    blobs with odds of about ``1 - 1e-4`` each, so every one of twenty seeds must take one point
    from each blob, and each centroid must be one of the points. A uniform draw (the seeding
    without its weights) puts two in one blob on most seeds.
    """
    rng = np.random.default_rng(0)
    centres_np = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
    points_np = np.concatenate([rng.normal(c, 0.1, (300, 3)) for c in centres_np])
    points_wp = wp.array(points_np, dtype=wp.float64, device=device)
    for seed in range(20):
        centroids_np = od.kmeans_plusplus(points_wp, 3, seed=seed).numpy()
        nearest_np = np.linalg.norm(centroids_np[:, None, :] - centres_np[None], axis=2).argmin(1)
        assert sorted(nearest_np.tolist()) == [0, 1, 2]
        assert all(np.any(np.all(points_np == c, axis=1)) for c in centroids_np)


def test_kmeans_plusplus_takes_vec3_points(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """Ordito against ordito: a ``wp.vec3`` cloud seeds as its ``(n, 3)`` ``float32`` rows."""
    _, mesh_wp = sphere_irregular
    points = mesh_wp.points
    rows = wp.array(points.numpy(), dtype=wp.float32, device=points.device)
    seeds_vec3 = od.kmeans_plusplus(points, 12, seed=2)
    assert seeds_vec3.dtype == wp.vec3
    assert np.array_equal(seeds_vec3.numpy(), od.kmeans_plusplus(rows, 12, seed=2).numpy())
    assert np.unique(seeds_vec3.numpy(), axis=0).shape[0] == 12


def test_kmeans_starts_from_kmeans_plusplus(device: str) -> None:
    """
    Ordito against ordito: ``init="k-means++"`` is ``kmeans_plusplus``'s centroids from ``seed``.

    Lloyd's iteration from either start must end at the same partition and centroids.
    """
    points_np = _mixture(2000, 4, seed=10)
    points_wp = wp.array(points_np, dtype=wp.float64, device=device)
    seeds_wp = od.kmeans_plusplus(points_wp, 15, seed=6)
    named_centroids, named_labels = od.kmeans(
        points_wp, 15, method="lloyd", init="k-means++", seed=6
    )
    given_centroids, given_labels = od.kmeans(points_wp, 15, method="lloyd", init=seeds_wp)
    assert np.array_equal(named_labels.numpy(), given_labels.numpy())
    assert np.array_equal(named_centroids.numpy(), given_centroids.numpy())


def test_kmeans_plusplus_start_finds_separated_blobs(device: str) -> None:
    """
    Not a library comparison: Lloyd's iteration from k-means++ seeds against random ones.

    The optimum is known (the blobs' own means), so each start is measured against it. Sixteen
    separated blobs of Dirichlet weights in four dimensions, where a random start leaves blobs
    without a centroid (8 seeds: 4.6-51x the optimal mean squared distance, median ~11x) and the
    k-means++ start gives 0.97-2.4x (median ~1.5x): its median must be under half the random one,
    and some seed must end within 1 % of the optimum. A seeding without its distance weights is the
    random start.
    """
    rng = np.random.default_rng(11)
    centres_np = rng.uniform(-10.0, 10.0, (16, 4))
    blob_np = rng.choice(16, 3000, p=rng.dirichlet(np.ones(16)))
    points_np = centres_np[blob_np] + rng.normal(0.0, 0.3, (3000, 4))
    means_np = np.array([points_np[blob_np == j].mean(axis=0) for j in range(16)])
    optimum = np.mean(np.sum((points_np - means_np[blob_np]) ** 2, axis=1))
    points_wp = wp.array(points_np, dtype=wp.float64, device=device)

    def ratio(init: od.KMeansInit, seed: int) -> float:
        centroids_wp, _ = od.kmeans(points_wp, 16, method="lloyd", init=init, seed=seed)
        _, distances_wp = od.nearest_centroid(points_wp, centroids_wp)
        return float(distances_wp.numpy().mean()) / optimum

    plusplus = [ratio("k-means++", seed) for seed in range(8)]
    random = [ratio("random", seed) for seed in range(8)]
    assert np.median(plusplus) < 0.5 * np.median(random)
    assert min(plusplus) < 1.01


def test_kmeans_plusplus_rejects_bad_arguments(device: str) -> None:
    """Not a parity assert: every documented ``ValueError`` of ``kmeans_plusplus``."""
    points_wp = wp.array(_mixture(50, 3, seed=12), dtype=wp.float64, device=device)
    with pytest.raises(ValueError, match="outside"):
        od.kmeans_plusplus(points_wp, 0)
    with pytest.raises(ValueError, match="outside"):
        od.kmeans_plusplus(points_wp, 51)
    with pytest.raises(ValueError, match="points"):
        od.kmeans_plusplus(wp.zeros(10, dtype=wp.int32, device=device), 2)


@pytest.mark.parity("nearest_centroid", "scipy")
@pytest.mark.parametrize("dtype", [wp.float32, wp.float64])
def test_nearest_centroid_matches_scipy_vq(device: str, dtype: type) -> None:
    """
    Class B, against ``scipy.cluster.vq.vq``, after squaring its Euclidean distances.

    Every point against 40 centroids of the same mixture, in both precisions: the labels must
    agree exactly and the squared distances to rounding. The labels are checked to use most
    centroids, so a rule returning one centroid fails.
    """
    points_np = _mixture(2000, 7, seed=8)
    centroids_np = _mixture(40, 7, seed=9)
    labels_sp, distances_sp = vq.vq(points_np, centroids_np)
    assert np.unique(labels_sp).size > 20
    numpy_dtype = np.float32 if dtype is wp.float32 else np.float64
    points_wp = wp.array(points_np.astype(numpy_dtype), dtype=dtype, device=device)
    centroids_wp = wp.array(centroids_np.astype(numpy_dtype), dtype=dtype, device=device)

    labels_wp, distances_wp = od.nearest_centroid(points_wp, centroids_wp)

    assert np.array_equal(labels_wp.numpy(), labels_sp)
    assert np.allclose(distances_wp.numpy(), distances_sp**2, rtol=1e-5, atol=1e-5)


def test_nearest_centroid_takes_vec3_points(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """Class B, against ``scipy.cluster.vq.vq`` on a mesh's vertices as ``wp.vec3`` points."""
    _, mesh_wp = sphere_irregular
    points_np = mesh_wp.points.numpy()
    centroids_np = points_np[:: max(1, len(points_np) // 30)][:30]
    labels_sp, distances_sp = vq.vq(points_np.astype(np.float64), centroids_np.astype(np.float64))
    centroids_wp = wp.array(centroids_np, dtype=wp.vec3, device=mesh_wp.points.device)

    labels_wp, distances_wp = od.nearest_centroid(mesh_wp.points, centroids_wp)

    assert np.array_equal(labels_wp.numpy(), labels_sp)
    assert np.allclose(distances_wp.numpy(), distances_sp**2, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("layout", ["contiguous", "transposed", "window"])
def test_nearest_centroid_register_rows_match_the_generic_kernel(
    device: str, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """
    Ordito against ordito: each layout of a centroid table labels as the generic kernel does.

    Eight dimensions, so a contiguous table takes the register row's quads (two centroids a trip,
    16-byte loads). A transposed view's coordinates are strided, so it must take the generic
    kernel; columns ``[1, 9)`` of a wider table are contiguous but start 4 bytes into a quad, so
    they must take the register row's one-coordinate loads. Each must answer bit for bit as the
    generic kernel does on the contiguous table: strided coordinates read as contiguous would mix
    centroids, and a quad load off a 16-byte boundary faults.
    """
    points_np = _mixture(2000, 8, seed=8).astype(np.float32)
    centroids_np = _mixture(40, 8, seed=9).astype(np.float32)
    points_wp = wp.array(points_np, dtype=wp.float32, device=device)
    centroids_wp = wp.array(centroids_np, dtype=wp.float32, device=device)
    if layout == "contiguous":
        table_wp = centroids_wp
    elif layout == "transposed":
        table_wp = wp.array(centroids_np.T.copy(), dtype=wp.float32, device=device).transpose()
        assert table_wp.strides[1] != 4
    else:
        wide_np = np.zeros((40, 12), dtype=np.float32)
        wide_np[:, 1:9] = centroids_np
        table_wp = odt.as_dense(wp.array(wide_np, dtype=wp.float32, device=device)[:, 1:9])
        assert (table_wp.ptr or 0) % 16 != 0

    labels_wp, distances_wp = od.nearest_centroid(points_wp, table_wp)
    monkeypatch.setattr(od, "_register_walk", lambda *_: (0, False))
    generic_labels_wp, generic_distances_wp = od.nearest_centroid(points_wp, centroids_wp)

    assert np.unique(generic_labels_wp.numpy()).size > 20
    assert np.array_equal(labels_wp.numpy(), generic_labels_wp.numpy())
    assert np.array_equal(distances_wp.numpy(), generic_distances_wp.numpy())


def test_nearest_centroid_rejects_mismatches(device: str) -> None:
    """Not a parity assert: every documented ``ValueError`` of ``nearest_centroid``."""
    points_wp = wp.zeros((10, 3), dtype=wp.float32, device=device)
    with pytest.raises(ValueError, match="differ"):
        od.nearest_centroid(points_wp, wp.zeros((2, 4), dtype=wp.float32, device=device))
    with pytest.raises(ValueError, match="differ"):
        od.nearest_centroid(points_wp, wp.zeros((2, 3), dtype=wp.float64, device=device))
    with pytest.raises(ValueError, match="empty"):
        od.nearest_centroid(points_wp, wp.zeros((0, 3), dtype=wp.float32, device=device))


def test_spectral_clustering_separates_components(
    sphere_irregular_hollow: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A, against trimesh's connected components: two components are two clusters.

    The two zero modes are the components' indicators (mass-normalized), so the embedding has two
    distinct points and k-means can only split them apart; ``partitions_equal`` makes the label
    names irrelevant. A clustering by coordinates (the inner sphere is inside the outer) would mix
    them on no seed; one cutting either sphere fails it.
    """
    mesh_tm, mesh_wp = sphere_irregular_hollow
    labels_tm = tm.graph.connected_component_labels(mesh_tm.face_adjacency, len(mesh_tm.faces))
    vertex_labels_tm = np.empty(len(mesh_tm.vertices), dtype=np.int64)
    vertex_labels_tm[mesh_tm.faces.ravel()] = np.repeat(labels_tm, 3)
    assert np.unique(vertex_labels_tm).size == 2
    _, vectors_wp, _, _ = _pairs(mesh_wp, 2)

    labels_wp = od.spectral_clustering(vectors_wp.transpose(), 2)

    assert same_partition(labels_wp.numpy(), vertex_labels_tm)


@pytest.mark.parametrize("n_clusters", [2, 5])
def test_spectral_clustering_iterates_like_scipy_kmeans(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], n_clusters: int
) -> None:
    """
    Class A, against ``scipy.cluster.vq.kmeans2`` from the same k-means++ seeds, on one surface.

    The seeds are ordito's (``kmeans_plusplus`` from spectral clustering's seed, drawn on the
    device), handed to SciPy as ``minit="matrix"``; from there
    both run Lloyd's iteration on the same points, which ends at one fixed point, so the partitions
    must agree exactly. The seeds are checked to be distinct vertices' embeddings.
    """
    _, mesh_wp = saddle_graded
    _, vectors_wp, _, vectors_np = _pairs(mesh_wp, 6)
    points_np = vectors_np[:n_clusters].T
    rows_wp = wp.array(points_np.copy(), dtype=wp.float64, device=mesh_wp.points.device)
    seeds_np = od.kmeans_plusplus(rows_wp, n_clusters, seed=od._SPECTRAL_SEED).numpy()
    for seed_np in seeds_np:
        assert np.any(np.all(points_np == seed_np, axis=1))
    assert np.unique(seeds_np, axis=0).shape[0] == n_clusters
    _, labels_sp = vq.kmeans2(points_np, seeds_np.copy(), iter=300, minit="matrix")
    assert np.unique(labels_sp).size == n_clusters

    labels_wp = od.spectral_clustering(vectors_wp.transpose(), n_clusters)

    assert same_partition(labels_wp.numpy(), labels_sp)


def test_spectral_clustering_is_reproducible(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """Ordito against ordito: the seeds are drawn from a fixed seed, so a call repeats exactly."""
    _, mesh_wp = saddle_graded
    _, vectors_wp, _, _ = _pairs(mesh_wp, 6)
    first_np = od.spectral_clustering(vectors_wp.transpose(), 4).numpy()
    assert np.array_equal(first_np, od.spectral_clustering(vectors_wp.transpose(), 4).numpy())
    assert np.unique(first_np).size == 4


def test_spectral_clustering_warns_when_out_of_iterations(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """Not a library comparison: one Lloyd iteration leaves labels moving, and the call says so."""
    _, mesh_wp = saddle_graded
    _, vectors_wp, _, _ = _pairs(mesh_wp, 6)
    with pytest.warns(RuntimeWarning, match="still changed"):
        labels_wp = od.spectral_clustering(vectors_wp.transpose(), 5, maxiter=1)
    assert labels_wp.numpy().min() >= 0
    assert labels_wp.numpy().max() < 5


def test_spectral_clustering_takes_an_embedding(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Ordito against ordito: an embedding's rows cluster as k-means over their leading columns.

    The Global Point Signature of six modes, its first four coordinates partitioned into four
    parts, must be Lloyd's iteration from the k-means++ seeds of spectral clustering's fixed seed
    over those four columns, which ``kmeans`` runs on a contiguous copy.
    """
    _, mesh_wp = saddle_graded
    values_wp, vectors_wp, _, _ = _pairs(mesh_wp, 6)
    embedding_wp = od_spectral.spectral_embedding(values_wp, vectors_wp, "gps")
    leading_wp = wp.array(
        embedding_wp.numpy()[:, :4].copy(), dtype=wp.float64, device=mesh_wp.points.device
    )

    labels_wp = od.spectral_clustering(embedding_wp, 4)

    _, labels_kmeans = od.kmeans(
        leading_wp, 4, method="lloyd", init="k-means++", seed=od._SPECTRAL_SEED
    )
    assert np.array_equal(labels_wp.numpy(), labels_kmeans.numpy())
    assert np.unique(labels_wp.numpy()).size == 4


def test_spectral_clustering_rejects_invalid_arguments(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """Not a parity assert: every documented ``ValueError`` of ``spectral_clustering``."""
    _, mesh_wp = saddle_graded
    device = mesh_wp.device
    _, vectors_wp, _, _ = _pairs(mesh_wp, 4)
    for n_clusters in (0, 5):
        with pytest.raises(ValueError, match="outside"):
            od.spectral_clustering(vectors_wp.transpose(), n_clusters)
    with pytest.raises(ValueError, match="maxiter"):
        od.spectral_clustering(vectors_wp.transpose(), 2, maxiter=0)
    with pytest.raises(ValueError, match="points"):
        od.spectral_clustering(wp.zeros(10, dtype=wp.float64, device=device), 2)


def _pairs(
    mesh_wp: wp.Mesh, k: int
) -> tuple[wp.array[wp.float64], odt.Array2dFloat64, np.ndarray, np.ndarray]:
    """Return ordito's eigenpairs of a mesh, and the same read back as NumPy arrays."""
    values_wp, vectors_wp = od_spectral.laplacian_eigenpairs(mesh_wp.points, mesh_wp.indices, k)
    return values_wp, vectors_wp, values_wp.numpy(), vectors_wp.numpy()


@pytest.mark.parametrize("min_points", [1, 5, 12])
@pytest.mark.parity("dbscan", "open3d")
def test_dbscan_matches_open3d(device: str, min_points: int) -> None:
    """
    Class A: Open3D's ``cluster_dbscan`` labels, numbering and border assignment included.

    Open3D seeds clusters in index order and a border point keeps the first cluster to reach it;
    ordito numbers clusters by their smallest core index and gives a border point the
    lowest-numbered cluster in reach, which is the same assignment. Two clumps of different density
    plus uniform noise: ``min_points`` from 1 (every point core, no noise) to 12 (the sparse clump
    dissolves into noise and border points appear), each answer checked to have several clusters,
    and above 1 noise and border points (non-vacuity). Open3D's radius search is exclusive at
    ``eps``; no pair here lies within ``1e-5`` of it.
    """
    rng = np.random.default_rng(21)
    dense_np = 0.3 * rng.standard_normal((600, 3))
    sparse_np = 0.6 * rng.standard_normal((300, 3)) + [3.0, 0.0, 0.0]
    noise_np = rng.uniform(-3.0, 6.0, (200, 3))
    points_np = rng.permutation(np.vstack([dense_np, sparse_np, noise_np])).astype(np.float32)
    eps = 0.26
    distances_np = scipy.spatial.distance.pdist(points_np.astype(np.float64))
    assert np.abs(distances_np - eps).min() > 1e-5
    pcd = points_to_open3d(points_np.astype(np.float64))
    labels_o3d = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=min_points))
    assert labels_o3d.max() >= 1
    if min_points > 1:
        counts_np = (scipy.spatial.distance.squareform(distances_np) <= eps).sum(axis=1)
        border_np = (counts_np < min_points) & (labels_o3d >= 0)
        assert (labels_o3d == -1).any()
        assert border_np.any()

    labels_wp = od.dbscan(points_to_warp(points_np, device), eps, min_points)
    assert np.array_equal(labels_wp.numpy(), labels_o3d)


@pytest.mark.parametrize("min_points", [1, 6])
def test_dbscan_in_five_dimensions_match_open3d(device: str, min_points: int) -> None:
    """
    Class B (an isometry): Open3D's labels, ordito's on the points rotated into five dimensions.

    Ordito labels the same 3-D points as ``float64`` rows after a random rotation of five
    dimensions. A rotation keeps every distance, so DBSCAN's answer is the same; after it the
    rows' first three coordinates are a mix of all five, so the hash grid over them only proposes
    candidates and the five-dimensional distance decides. Two clumps of different density and
    uniform noise, no pair within ``1e-5`` of ``eps`` (the rotation moves a distance by ~1e-15).
    """
    rng = np.random.default_rng(31)
    dense_np = 0.3 * rng.standard_normal((500, 3))
    sparse_np = 0.6 * rng.standard_normal((250, 3)) + [3.0, 0.0, 0.0]
    noise_np = rng.uniform(-3.0, 6.0, (150, 3))
    points_np = rng.permutation(np.vstack([dense_np, sparse_np, noise_np]))
    eps = 0.275
    distances_np = scipy.spatial.distance.pdist(points_np)
    assert np.abs(distances_np - eps).min() > 1e-5
    labels_o3d = np.asarray(
        points_to_open3d(points_np).cluster_dbscan(eps=eps, min_points=min_points)
    )
    assert labels_o3d.max() >= 1
    rotation_np, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    rotated_np = np.hstack([points_np, np.zeros((len(points_np), 2))]) @ rotation_np.T
    assert np.abs(rotated_np[:, 3:]).max() > 1.0

    labels_wp = od.dbscan(wp.array(rotated_np, dtype=wp.float64, device=device), eps, min_points)

    assert np.array_equal(labels_wp.numpy(), labels_o3d)


def test_dbscan_of_planar_rows_match_open3d(device: str) -> None:
    """
    Class B (a zero coordinate appended): Open3D's labels on ``(x, y, 0)``, ordito's on ``(x, y)``.

    Ordito labels the ``(n, 2)`` ``float32`` rows. Three clumps and noise in the plane at
    ``min_points=5``, the rows deciding in their own two coordinates; non-vacuity as above.
    """
    rng = np.random.default_rng(32)
    clumps_np = np.concatenate([rng.normal(c, 0.15, (150, 2)) for c in ([0, 0], [2, 0], [0, 2])])
    points_np = rng.permutation(
        np.concatenate([clumps_np, rng.uniform(-1.0, 3.0, (80, 2))])
    ).astype(np.float32)
    eps = 0.115
    distances_np = scipy.spatial.distance.pdist(points_np.astype(np.float64))
    assert np.abs(distances_np - eps).min() > 1e-5
    planar_np = np.hstack([points_np, np.zeros((len(points_np), 1), dtype=np.float32)])
    labels_o3d = np.asarray(
        points_to_open3d(planar_np.astype(np.float64)).cluster_dbscan(eps=eps, min_points=5)
    )
    assert labels_o3d.max() >= 2
    assert (labels_o3d == -1).any()

    labels_wp = od.dbscan(wp.array(points_np, dtype=wp.float32, device=device), eps, 5)

    assert np.array_equal(labels_wp.numpy(), labels_o3d)


def test_dbscan_takes_rows_of_three_floats(device: str) -> None:
    """Ordito against ordito: ``(n, 3)`` ``float32`` rows label as the ``wp.vec3`` cloud."""
    points_np = np.random.default_rng(33).random((800, 3)).astype(np.float32)
    rows_wp = wp.array(points_np, dtype=wp.float32, device=device)
    labels_rows = od.dbscan(rows_wp, 0.06, 4).numpy()
    assert np.array_equal(
        labels_rows, od.dbscan(points_to_warp(points_np, device), 0.06, 4).numpy()
    )
    assert np.unique(labels_rows).size > 2


@pytest.mark.parametrize("dimension", [3, 5])
@pytest.mark.parametrize("min_points", [1, 8])
def test_dbscan_by_warps(
    device: str, dimension: int, min_points: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: the labels from a warp's balls together are the walks' exactly.

    The walk is the Open3D comparisons' above, whose clouds are too small for the warps.
    """
    rows_np = _mixture(7_003, dimension, seed=9).astype(np.float32)
    rows = odt.as_array2d(wp.array(rows_np, dtype=wp.float32, device=device), wp.float32)
    radius = 0.12 if dimension == 3 else 0.35
    by_warps_np, by_walks_np = by_warps_and_by_walks(
        monkeypatch, lambda: od.dbscan(rows, radius, min_points=min_points)
    )
    assert np.array_equal(by_warps_np, by_walks_np)
    assert np.unique(by_walks_np).shape[0] > 3


def test_dbscan_border_point_takes_the_first_cluster(device: str) -> None:
    """
    Ordito against ordito: a border point between two clusters joins the lower-numbered one.

    Open3D has the same rule (the parity test above meets it only where borders happen to touch
    two clusters). Here a lone point sits within ``radius`` of a core point of each of two
    four-point clusters and is not core itself: it must take cluster ``0``,
    the one whose smallest core index is lower, whatever order the device visits it in.
    """
    points_np = np.array(
        [
            [1.45, 0.0, 0.0],  # cluster 0, listed first
            [1.6, 0.0, 0.0],
            [1.6, 0.1, 0.0],
            [1.6, -0.1, 0.0],
            [1.0, 0.0, 0.0],  # the border point: two core points and itself in reach
            [0.55, 0.0, 0.0],  # cluster 1
            [0.4, 0.0, 0.0],
            [0.4, 0.1, 0.0],
            [0.4, -0.1, 0.0],
        ],
        dtype=np.float32,
    )
    labels_wp = od.dbscan(points_to_warp(points_np, device), 0.5, 4)
    labels_o3d = np.asarray(points_to_open3d(points_np.astype(np.float64)).cluster_dbscan(0.5, 4))
    assert labels_wp.numpy().tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1]
    assert labels_wp.numpy().tolist() == labels_o3d.tolist()


def test_dbscan_reads_no_rank_for_noise(device: str) -> None:
    """
    Class A: Open3D's labels on GitHub issue 2's cloud, its kernels bounds-checked.

    Twelve tight clumps and uniform noise at ``min_points=75``: every noise point has no core point
    in reach, the case where the labelling kernel once read ``cluster_ranks[INT32_MAX]`` in a
    ``wp.where`` arm (CUDA error 700 on an L4, a silently discarded read on an RTX 5090, so the
    parity test above never failed here). Under ``bounds_checked`` that read fails an assertion on
    every device. Non-vacuity: Open3D finds twelve clusters and 200 noise points; no pair lies
    within ``1e-5`` of ``eps``, where Open3D's exclusive search and the debug build's unfused
    rounding could part.
    """
    rng = np.random.default_rng(0)
    centers_np = np.stack([np.arange(12) * 6.0, np.zeros(12), np.zeros(12)], axis=1)
    clumps_np = (centers_np[:, None, :] + rng.normal(0.0, 0.1, (12, 100, 3))).reshape(-1, 3)
    noise_np = rng.uniform([-5.0, -20.0, -5.0], [75.0, 20.0, 5.0], (200, 3))
    points_np = np.concatenate([clumps_np, noise_np]).astype(np.float32)
    eps = 1.0
    distances_np = scipy.spatial.distance.pdist(points_np.astype(np.float64))
    assert np.abs(distances_np - eps).min() > 1e-5
    pcd = points_to_open3d(points_np.astype(np.float64))
    labels_o3d = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=75))
    assert labels_o3d.max() == 11
    assert (labels_o3d == -1).sum() == 200

    with bounds_checked(kernel_clustering):
        labels_wp = od.dbscan(points_to_warp(points_np, device), eps, 75)
        assert np.array_equal(labels_wp.numpy(), labels_o3d)


def test_dbscan_rejects_invalid_arguments(device: str) -> None:
    """Not a parity assert: each documented ``ValueError`` is raised."""
    points_wp = points_to_warp(np.random.default_rng(3).random((20, 3)), device)
    with pytest.raises(ValueError, match="radius"):
        od.dbscan(points_wp, 0.0)
    with pytest.raises(ValueError, match="min_points"):
        od.dbscan(points_wp, 0.1, 0)
    rows_wp = wp.zeros((20, 4), dtype=wp.float64, device=device)
    with pytest.raises(ValueError, match="grid"):
        od.dbscan(rows_wp, 0.1, grid=wp.HashGrid(8, 8, 8, device=device))


def test_dbscan_of_an_empty_cloud_are_empty(device: str) -> None:
    """Not a library comparison: an empty cloud has no point to label."""
    assert od.dbscan(warp_empty(0, wp.vec3, device), 0.1).size == 0
