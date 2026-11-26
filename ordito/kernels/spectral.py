"""
Kernels for the spectral shape descriptors and clustering (``ordito/spectral.py``).

Every kernel reads the eigenvectors in the ``(k, n)`` layout ``linalg.eigsh`` returns, one
vector a row, so vertex ``v``'s spectral coordinates are the column ``vectors[:, v]``.

The signatures are one kernel: the heat and the wave kernel signature are both
``sum_i c[t, i] phi_i(v)^2`` and differ only in the coefficient table the host forms
(``exp(-lambda_i t)`` against a log-normal band filter over ``log lambda_i``). The k-means of
``spectral_clustering`` sums each cluster's members over chunks of vertices and then over the
chunks in order, the shape of ``kernels/linalg.block_gram_partials``, so its centroids are
reproducible on both devices with no atomic.
"""

import warp as wp

from ordito.kernels.array import binary_search_index, declare_map_signatures, map_probe

wp.set_module_options({"enable_backward": False})


@wp.kernel
def spectral_signature(
    vectors: wp.array2d[wp.float64],
    coefficients: wp.array2d[wp.float64],
    out_signature: wp.array2d[wp.float64],
) -> None:
    # Entry ``(v, t)`` of a heat or wave kernel signature: the squared eigenvector values at ``v``
    # weighted by row ``t`` of the host's coefficient table, summed in eigenvalue order.
    v, t = wp.tid()
    total = wp.float64(0.0)
    for i in range(coefficients.shape[1]):
        value = vectors[i, v]
        total += coefficients[t, i] * value * value
    out_signature[v, t] = total


@wp.kernel
def spectral_coordinates(
    vectors: wp.array2d[wp.float64],
    rows: wp.array[wp.int32],
    scales: wp.array[wp.float64],
    out_coordinates: wp.array2d[wp.float64],
) -> None:
    # Coordinate ``j`` of vertex ``v`` in a spectral embedding: eigenvector ``rows[j]`` at ``v``,
    # scaled by ``scales[j]`` (1, or ``1 / sqrt(lambda)`` for the Global Point Signature).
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
def copy_embedding_point(
    vectors: wp.array2d[wp.float64],
    chosen: wp.array[wp.int32],
    centroid: wp.int32,
    out_centroids: wp.array2d[wp.float64],
) -> None:
    # Centroid ``centroid`` becomes the embedding of vertex ``chosen[0]``, picked on the device.
    j = wp.int32(wp.tid())
    out_centroids[centroid, j] = vectors[j, chosen[0]]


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


@wp.kernel
def sample_by_weight(
    cumulative: wp.array[wp.float32], fraction: wp.float32, out_chosen: wp.array[wp.int32]
) -> None:
    # The vertex whose share of the inclusive weight scan holds ``fraction`` of the total: a draw
    # proportional to the weights, made on the device so no seed is read back. A total of zero (all
    # vertices on a seed already) draws the last vertex.
    n = cumulative.shape[0]
    target = fraction * cumulative[n - 1]
    out_chosen[0] = wp.min(binary_search_index(cumulative, target), n - 1)


@wp.kernel
def assign_clusters(
    vectors: wp.array2d[wp.float64],
    centroids: wp.array2d[wp.float64],
    labels: wp.array[wp.int32],
    out_labels: wp.array[wp.int32],
    out_changed: wp.array[wp.int32],
) -> None:
    # Lloyd's assignment: the nearest centroid, the lowest index on a tie; counts the vertices whose
    # label moved, the loop's stopping test (an integer count, so reproducible).
    v = wp.int32(wp.tid())
    best = wp.int32(0)
    best_distance = centroid_square_distance(vectors, v, centroids, 0)
    for c in range(1, centroids.shape[0]):
        distance = centroid_square_distance(vectors, v, centroids, c)
        if distance < best_distance:
            best = c
            best_distance = distance
    out_labels[v] = best
    if best != labels[v]:
        wp.atomic_add(out_changed, 0, 1)


@wp.kernel
def cluster_sum_partials(
    vectors: wp.array2d[wp.float64],
    labels: wp.array[wp.int32],
    rows_per_chunk: wp.int32,
    out_partials: wp.array3d[wp.float64],
) -> None:
    # One chunk's sum of cluster ``c``'s members along coordinate ``j``, in vertex order; slot
    # ``j = dims`` counts the members. ``cluster_centroids`` sums the chunks in order.
    chunk, c, j = wp.tid()
    dims = out_partials.shape[2] - 1
    start = chunk * rows_per_chunk
    stop = wp.min(start + rows_per_chunk, labels.shape[0])
    total = wp.float64(0.0)
    for v in range(start, stop):
        if labels[v] == c:
            if j < dims:
                total += vectors[j, v]
            else:
                total += wp.float64(1.0)
    out_partials[chunk, c, j] = total


@wp.kernel
def cluster_centroids(
    partials: wp.array3d[wp.float64], out_centroids: wp.array2d[wp.float64]
) -> None:
    # Lloyd's update: each centroid the mean of its members, summed over the chunks in order. An
    # empty cluster keeps its centroid.
    c, j = wp.tid()
    dims = partials.shape[2] - 1
    total = wp.float64(0.0)
    count = wp.float64(0.0)
    for chunk in range(partials.shape[0]):
        total += partials[chunk, c, j]
        count += partials[chunk, c, dims]
    if count > wp.float64(0.0):
        out_centroids[c, j] = total / count


@wp.func
def nonnegative(value: wp.float64) -> wp.float64:
    # A semi-definite operator's eigenvalue, its rounding below zero removed.
    return wp.max(value, wp.float64(0.0))


def _declare_map_kernels() -> None:
    """Declare the ``wp.map`` signatures of this module's mapped ``@wp.func``s (precompile)."""
    declare_map_signatures([(nonnegative, (map_probe(wp.float64),), wp.float64)])


_declare_map_kernels()
