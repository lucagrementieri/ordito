"""
Kernels for the spectral shape descriptors and clustering (``ordito/spectral.py``).

Every kernel reads the eigenvectors in the ``(k, n)`` layout ``linalg.eigsh`` returns, one
vector a row, so vertex ``v``'s spectral coordinates are the column ``vectors[:, v]``.

The signatures are one kernel: the heat and the wave kernel signature are both
``sum_i c[i, t] phi_i(v)^2`` and differ only in their coefficient table, which
``signature_coefficients`` forms on the device from the eigenvalues and the host's scalar choices
(``exp(-lambda_i t)`` against a log-normal band filter over ``log lambda_i``). The k-means of
``spectral_clustering`` sums each cluster's members in the assignment pass itself, through the
shared per-group sum (``kernels/scatter.scatter_add``), so its centroids follow
``ordito.config``'s deterministic setting: arrival order off, exact sums on.

A centroid sum by chunks of vertices, then over the chunks in order (reproducible whatever the
setting, no atomic), read ``K (K + 1) n`` labels a round in two latency-bound serial launches. The
scattered form reads ``(K + 1) n`` terms in the pass that assigns them: a round costs 0.39-0.52x
off and 0.48-0.57x on (RTX 5090, eight clusters, 2.5 k-164 k vertices; 0.86x on with the 164 k
vertices scrambled), and 0.56x / 0.74x on the CPU.
"""

import warp as wp

from ordito.kernels.array import (
    LOOP_PROGRESS,
    LOOP_ROUND,
    binary_search_index,
    declare_block_dims,
    declare_map_signatures,
    map_probe,
)
from ordito.kernels.reduce import (
    GroupSumPass,
    block_sum,
    copy_slot,
    group_sum_adding_pass,
    peer_counted_add,
    take_read_group_sum,
)
from ordito.kernels.scatter import ARRIVAL_POOL_PEERS, scatter_add

wp.set_module_options({"enable_backward": False})


# The two signatures' coefficient tables (``signature_coefficients``'s ``kind``).
SIGNATURE_HEAT = wp.int32(0)
SIGNATURE_WAVE = wp.int32(1)


@wp.func
def signature_sample(
    samples: wp.array[wp.float64],
    first: wp.float64,
    last: wp.float64,
    kind: wp.int32,
    t: wp.int32,
    count: wp.int32,
) -> wp.float64:
    # Sample ``t`` of ``count``: the caller's ``samples[t]`` when it passed any, else the default
    # spacing from ``first`` to ``last`` (both exact), as NumPy spaces them: geometric for the
    # heat kernel's times (``np.geomspace``), even for the wave kernel's log-energies
    # (``np.linspace``).
    if samples.shape[0] > 0:
        return samples[t]
    if t == 0:
        return first
    if t == count - 1:
        return last
    if kind == SIGNATURE_HEAT:
        return first * wp.exp(wp.float64(t) * wp.log(last / first) / wp.float64(count - 1))
    return wp.float64(t) * ((last - first) / wp.float64(count - 1)) + first


# Lanes of a ``signature_coefficients`` block, one sample a block: the modes are split across them,
# so each lane forms one or two of a column's ``float64`` exponentials (and logarithms) where a
# thread a sample formed all ``k`` in turn. Device time 0.15x for the wave kernel's table (100
# samples, 20 modes), 0.39x for the heat kernel's.
SIGNATURE_COEFFICIENT_LANES = 32


@wp.kernel(module="unique")
def signature_coefficients(
    eigenvalues: wp.array[wp.float64],
    samples: wp.array[wp.float64],
    first: wp.float64,
    last: wp.float64,
    kind: wp.int32,
    threshold: wp.float64,
    sigma: wp.float64,
    out_coefficients: wp.array2d[wp.float64],
) -> None:
    # Column ``t`` of a signature's ``(k, n_samples)`` coefficient table, a block a sample and its
    # lanes over the modes, from the eigenvalues' magnitudes: the heat kernel's
    # ``exp(-|lambda_i| t)``, or the wave kernel's log-normal filter
    # ``exp(-(e - log |lambda_i|)^2 / (2 sigma^2))`` over the modes above ``threshold`` (zero for
    # the rest), divided by its sum over the modes where that is positive (a block sum; a CPU block
    # is one lane, which walks every mode). Its own module (``module="unique"``), launched at
    # ``SIGNATURE_COEFFICIENT_LANES``.
    t, lane = wp.tid()
    sample = signature_sample(samples, first, last, kind, t, out_coefficients.shape[1])
    partial = wp.float64(0.0)
    i = lane
    while i < eigenvalues.shape[0]:
        magnitude = wp.abs(eigenvalues[i])
        weight = wp.float64(0.0)
        if kind == SIGNATURE_HEAT:
            weight = wp.exp(-(magnitude * sample))
        elif magnitude > threshold:
            offset = sample - wp.log(magnitude)
            weight = wp.exp(-(offset * offset) / (wp.float64(2.0) * sigma * sigma))
        out_coefficients[i, t] = weight
        partial += weight
        i += wp.block_dim()
    total = block_sum(partial)
    if kind == SIGNATURE_WAVE and total > wp.float64(0.0):
        i = lane
        while i < eigenvalues.shape[0]:
            out_coefficients[i, t] = out_coefficients[i, t] / total
            i += wp.block_dim()


# Samples a signature thread sums at once. Each squared eigenvector value then serves this many
# samples, so a term is one ``float64`` FMA where a sample a thread spent a multiply and an FMA on
# it: device time 0.55x / 0.58x / 0.76x the sample-a-thread kernel at 164 k / 41 k / 2.5 k
# vertices (RTX 5090, 100 samples, 20 modes; the FMA floor is ~0.45x). 4 samples 0.60x / 0.61x,
# 16 0.57x / 0.59x (registers). A thread's samples are ``block + w * n_blocks``, so a warp's
# lanes read and write consecutive samples; the ``(k, n_samples)`` table makes the reads
# consecutive too (alone it changed nothing: the multiplies, not the loads, were the bound).
SIGNATURE_SAMPLES_PER_THREAD = 8
_SignatureTotals = wp.types.vector(length=SIGNATURE_SAMPLES_PER_THREAD, dtype=wp.float64)


@wp.kernel
def spectral_signature(
    vectors: wp.array2d[wp.float64],
    coefficients: wp.array2d[wp.float64],
    out_signature: wp.array2d[wp.float64],
) -> None:
    # Entries ``(v, t)`` of a heat or wave kernel signature for this thread's samples ``t``: the
    # squared eigenvector values at ``v`` weighted by column ``t`` of the host's ``(k, n_samples)``
    # coefficient table, summed in eigenvalue order. A thread past the last sample reads the last
    # column and writes nothing.
    v, block = wp.tid()
    count = coefficients.shape[1]
    n_blocks = (count + SIGNATURE_SAMPLES_PER_THREAD - 1) // SIGNATURE_SAMPLES_PER_THREAD
    totals = _SignatureTotals()
    for i in range(coefficients.shape[0]):
        value = vectors[i, v]
        square = value * value
        for w in range(wp.static(SIGNATURE_SAMPLES_PER_THREAD)):
            totals[w] += coefficients[i, wp.min(block + w * n_blocks, count - 1)] * square
    for w in range(wp.static(SIGNATURE_SAMPLES_PER_THREAD)):
        t = block + w * n_blocks
        if t < count:
            out_signature[v, t] = totals[w]


@wp.kernel
def spectral_coordinates(
    vectors: wp.array2d[wp.float64],
    rows: wp.array[wp.int32],
    scales: wp.array[wp.float64],
    out_coordinates: wp.array2d[wp.float64],
) -> None:
    # Coordinate ``j`` of vertex ``v`` in a spectral embedding: eigenvector ``rows[j]`` at ``v``,
    # scaled by ``scales[j]`` (1, or ``1 / sqrt(lambda)`` for the Global Point Signature).
    # Declined (2026-11-28): a thread a vertex walking all ``k`` modes, a zero scale marking a
    # dropped one, would save the ``rows`` upload (the host's largest piece of a small call) but
    # writes its row strided across the warp: device time 2.3x / 2.3x / 2.5x this kernel's at
    # 2.5 k / 41 k / 164 k vertices (19 coordinates), more than the upload at the large end.
    v, j = wp.tid()
    out_coordinates[v, j] = scales[j] * vectors[rows[j], v]


@wp.func
def centroid_square_distance(
    vectors: wp.array2d[wp.float64], v: wp.int32, centroids: wp.array2d[wp.float64], c: wp.int32
) -> wp.float64:
    # Squared distance from vertex ``v``'s embedding (the first ``centroids.shape[1]`` eigenvectors)
    # to centroid ``c``: what the seeding and the assignment both measure.
    total = wp.float64(0.0)
    for j in range(centroids.shape[1]):
        difference = vectors[j, v] - centroids[c, j]
        total += difference * difference
    return total


@wp.kernel
def draw_seed(
    vectors: wp.array2d[wp.float64],
    cumulative: wp.array[wp.float32],
    fraction: wp.float32,
    first: wp.int32,
    centroid: wp.int32,
    out_centroids: wp.array2d[wp.float64],
) -> None:
    # Seed ``centroid`` of k-means++ becomes a vertex's embedding: vertex ``first`` when it is not
    # negative (the uniform first draw, made on the host), else the vertex whose share of the
    # inclusive weight scan holds ``fraction`` of the total, a draw proportional to the weights
    # made on the device so no seed is read back. A total of zero (all vertices on a seed already)
    # draws the last vertex. One thread: the draw and its ``k`` coordinates.
    chosen = first
    if first < 0:
        n = cumulative.shape[0]
        chosen = wp.min(binary_search_index(cumulative, fraction * cumulative[n - 1]), n - 1)
    for j in range(out_centroids.shape[1]):
        out_centroids[centroid, j] = vectors[j, chosen]


@wp.kernel
def seed_distances(
    vectors: wp.array2d[wp.float64],
    centroids: wp.array2d[wp.float64],
    centroid: wp.int32,
    first: wp.int32,
    out_distance: wp.array[wp.float32],
) -> None:
    # k-means++'s weight: each vertex's squared distance to its nearest seed so far, lowered by
    # seed ``centroid`` (set outright for the first). ``float32``: the weights only steer the
    # sampling, and their scan is then reproducible (``_launch.array_scan``).
    v = wp.int32(wp.tid())
    distance = wp.float32(centroid_square_distance(vectors, v, centroids, centroid))
    if first == 0:
        distance = wp.min(distance, out_distance[v])
    out_distance[v] = distance


@wp.func
def nearest_centroid(
    vectors: wp.array2d[wp.float64], v: wp.int32, centroids: wp.array2d[wp.float64]
) -> wp.int32:
    # Lloyd's assignment rule: the centroid nearest vertex ``v``'s embedding, the lowest index on a
    # tie.
    best = wp.int32(0)
    best_distance = centroid_square_distance(vectors, v, centroids, 0)
    for c in range(1, centroids.shape[0]):
        distance = centroid_square_distance(vectors, v, centroids, c)
        if distance < best_distance:
            best = c
            best_distance = distance
    return best


# ``spectral_clustering``'s Lloyd loop runs on ``kernels/array.py``'s publish-at-the-back slot table
# (a round raises ``LOOP_PROGRESS`` when a label moves, ``loop_advance`` closes it), with this slot
# appended: the last finished round's progress, which tells a loop that settled on its last allowed
# round from one that ran out of rounds once ``loop_advance`` has re-armed the flag.
KMEANS_LAST_PROGRESS = wp.int32(3)
KMEANS_STATE_SIZE = 4


@wp.kernel
def assign_clusters(
    vectors: wp.array2d[wp.float64],
    centroids: wp.array2d[wp.float64],
    replicas: wp.int32,
    sums: GroupSumPass,
    out_sums: wp.array[wp.float64],
    out_counts: wp.array[wp.int32],
    out_labels: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # Lloyd's assignment and the sums of the next update in one pass: vertex ``v`` takes its
    # nearest centroid in place, raises the round's progress flag when its label moved (the loop's
    # stopping test), adds its coordinates to its cluster's slots and a 1 to its member count. Each
    # slot and count has ``replicas`` copies, a warp adding into one (``reduce.copy_slot``): a
    # cluster's slots are hot across the launch, so a warp's peers pool (``ARRIVAL_POOL_PEERS``)
    # and the copies spread what the pooling leaves where a warp holds many labels. The counts
    # alternate between two halves by round parity (``cluster_centroids`` clears the other).
    # Copies against 16 (``spectral._KMEANS_REPLICAS``), a round off / on, RTX 5090, eight
    # clusters: one copy 1.81x / 5.10x on 164 k scrambled vertices (pooling peers leaves ~370 k
    # ``float64`` atomics on 72 addresses, and the on-mode words pool only uniform warps), 1.01x /
    # 3.80x in icosphere order; 4 copies 1.18x / 1.58x and 1.00x / 1.41x; 32 at par within 0.89-
    # 1.12x, 2.5 k vertices included. The CPU is flat in the count.
    # With the setting on, the first round's field pass repeats the assignment, which writes the
    # same labels and raises the same flag; the member counts are added in the adding pass alone.
    v = wp.int32(wp.tid())
    best = nearest_centroid(vectors, v, centroids)
    if best != out_labels[v]:
        out_labels[v] = best
        out_state[LOOP_PROGRESS] = 1
    k = centroids.shape[0]
    dims = centroids.shape[1]
    for j in range(dims):
        slot = copy_slot(best * dims + j, k * dims, replicas, v)
        scatter_add(out_sums, sums, slot, vectors[j, v], ARRIVAL_POOL_PEERS)
    if group_sum_adding_pass(sums) != 0:
        parity = out_state[LOOP_ROUND] % 2
        peer_counted_add(out_counts, parity * replicas * k + copy_slot(best, k, replicas, v))


@wp.kernel
def cluster_centroids(
    sums: GroupSumPass,
    cluster_sums: wp.array[wp.float64],
    replicas: wp.int32,
    counts: wp.array[wp.int32],
    out_centroids: wp.array2d[wp.float64],
    out_state: wp.array[wp.int32],
) -> None:
    # Lloyd's update, one thread a centroid coordinate: the mean of the cluster's members, from the
    # copies ``assign_clusters`` scattered, added in copy order. It takes the coordinate's sums and
    # leaves them zeroed for the next round; the counts of this round's parity are read by every
    # coordinate of the cluster, so coordinate 0 clears the other half's, last read a round ago.
    # An empty cluster keeps its centroid. A round that moved no label ends the loop and leaves the
    # centroids as they are; thread ``(0, 0)`` records its progress for the host.
    c, j = wp.tid()
    progress = out_state[LOOP_PROGRESS]
    if c == 0 and j == 0:
        out_state[KMEANS_LAST_PROGRESS] = progress
    if progress == 0:
        return
    k = out_centroids.shape[0]
    dims = out_centroids.shape[1]
    parity = out_state[LOOP_ROUND] % 2
    total = wp.float64(0.0)
    count = wp.int32(0)
    for r in range(replicas):
        total += take_read_group_sum(cluster_sums, sums, (r * k + c) * dims + j)
        count += counts[(parity * replicas + r) * k + c]
    if count > 0:
        out_centroids[c, j] = total / wp.float64(count)
    if j == 0:
        for r in range(replicas):
            counts[((1 - parity) * replicas + r) * k + c] = 0


@wp.func
def nonnegative(value: wp.float64) -> wp.float64:
    # A semi-definite operator's eigenvalue, its rounding below zero removed.
    return wp.max(value, wp.float64(0.0))


def _declare_map_kernels() -> None:
    """Declare the ``wp.map`` signatures of this module's mapped ``@wp.func``s (precompile)."""
    declare_map_signatures([(nonnegative, (map_probe(wp.float64),), wp.float64)])


_declare_map_kernels()


def _declare_block_dims() -> None:
    """Declare the launch widths of this module's tiled kernels (precompile)."""
    declare_block_dims(signature_coefficients, (SIGNATURE_COEFFICIENT_LANES,))


_declare_block_dims()
