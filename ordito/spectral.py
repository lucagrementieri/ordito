"""
Spectral shape analysis: the Laplacian's eigenpairs and what is built from them.

[`laplacian_eigenpairs`][ordito.spectral.laplacian_eigenpairs] returns a mesh's smoothest
vibration modes, and the rest of the module turns them into per-vertex descriptors and a
segmentation:

- [`heat_kernel_signature`][ordito.spectral.heat_kernel_signature] and
  [`wave_kernel_signature`][ordito.spectral.wave_kernel_signature]: intrinsic multi-scale
  descriptors, unchanged by an isometric deformation, for matching and retrieval;
- [`spectral_embedding`][ordito.spectral.spectral_embedding]: the vertices as points of a
  spectral space, by Laplacian eigenmaps or the Global Point Signature;
- [`spectral_clustering`][ordito.spectral.spectral_clustering]: a segmentation into parts by
  k-means over the leading eigenvectors.

Each takes the ``(eigenvalues, eigenvectors)`` pair that
[`laplacian_eigenpairs`][ordito.spectral.laplacian_eigenpairs] or
[`eigsh`][ordito.linalg.eigsh] returns, so one eigensolve serves all of them: eigenvalues
``(k,)``, eigenvectors ``(k, n)``, one per row, orthonormal under the mass matrix. An eigenvalue
whose magnitude is below ``1e-8`` of the largest counts as zero: a constant mode, one per
connected component.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt
import warp as wp

import ordito.typing as odt
from ordito import _launch
from ordito._common import read_array, read_scalar, require_same_device, run_device_loop
from ordito.array import bsr_with_values
from ordito.kernels import array as kernel_array
from ordito.kernels import spectral as kernel_spectral
from ordito.laplacian import cotmatrix, mass_matrix_entries
from ordito.linalg import eigsh

SpectralEmbeddingMethod = Literal["eigenmaps", "gps"]

# An eigenvalue whose magnitude is below this fraction of the largest is a zero mode.
_ZERO_EIGENVALUE = 1e-8
# Aubry et al.'s wave kernel band: each energy's log-normal filter has a standard deviation of
# this many energy spacings, and the default energies stop two deviations inside the log spectrum.
_WKS_BANDWIDTH_SPACINGS = 7.0
_WKS_MARGIN_BANDWIDTHS = 2.0
# Seed of the k-means++ draws, so a clustering is reproducible.
_KMEANS_SEED = 20261126
# A k-means round's cluster sums and member counts are kept in this many copies, a warp adding into
# one, so a cluster's slots stay uncontended where a warp's lanes hold many labels.
_KMEANS_REPLICAS = 16


def laplacian_eigenpairs(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], k: int, *, tol: float = 1e-8
) -> tuple[wp.array[wp.float64], odt.Array2dFloat64]:
    """
    Return the ``k`` smallest eigenpairs of the mesh's cotangent Laplacian under its lumped mass.

    The generalized problem ``-L x = lambda M x``, with ``L`` the
    [`cotmatrix`][ordito.laplacian.cotmatrix] and ``M`` the barycentric
    [`mass_matrix_entries`][ordito.laplacian.mass_matrix_entries]: the eigenvalues are
    nonnegative, the first ``0`` on a connected mesh, and the eigenvectors the surface's vibration
    modes, smoothest first. The input every other function of this module takes.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    k
        Number of eigenpairs, from 1 to ``n_vertices``.
    tol
        Residual tolerance, as for [`eigsh`][ordito.linalg.eigsh].

    Returns
    -------
    eigenvalues : wp.array[wp.float64]
        ``(k,)`` eigenvalues in ascending order.
    eigenvectors : odt.Array2dFloat64
        ``(k, n_vertices)`` eigenvectors, row ``i`` belonging to eigenvalue ``i``, orthonormal
        under the mass matrix.

    Raises
    ------
    ValueError
        If ``k`` is outside ``[1, n_vertices]``, ``tol`` is not positive, a vertex belongs to no
        face (its mass is zero), or the factorization would exceed
        [`CHOLESKY_MEMORY_BUDGET`][ordito.cholesky.CHOLESKY_MEMORY_BUDGET].
    RuntimeError
        If ``vertices`` and ``faces`` are not on one device.

    Warns
    -----
    RuntimeWarning
        If the pairs do not meet ``tol`` within [`eigsh`][ordito.linalg.eigsh]'s iterations.

    See Also
    --------
    [`eigsh`][ordito.linalg.eigsh]
        The eigensolver, for any other operator or mass.

    Examples
    --------
    A unit sphere's spectrum is ``l (l + 1)``, each eigenvalue ``2 l + 1`` times:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    values, vectors = od.spectral.laplacian_eigenpairs(vertices, faces, 9)
    print(vectors.shape)  # (9, 642)
    spectrum = " ".join(f"{value:.1f}" for value in values.numpy())
    print(spectrum)  # 0.0 2.0 2.0 2.0 6.0 6.0 6.0 6.0 6.0
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    laplacian = cotmatrix(vertices, faces, dtype=wp.float64)
    stiffness = _launch.empty(laplacian.values.shape[0], dtype=wp.float64, device=vertices.device)
    wp.map(wp.neg, laplacian.values, out=stiffness)
    mass = mass_matrix_entries(vertices, faces, dtype=wp.float64)
    values, vectors = eigsh(
        bsr_with_values(laplacian, stiffness), k, mass, coordinates=vertices, tol=tol
    )
    # ``-L`` is semi-definite: a zero mode computed a rounding below zero is zero.
    wp.map(kernel_spectral.nonnegative, values, out=values)
    return values, vectors


def heat_kernel_signature(
    eigenvalues: wp.array[wp.float64],
    eigenvectors: odt.Array2dFloat64,
    times: Sequence[float] | int = 100,
) -> odt.Array2dFloat64:
    """
    Return the heat kernel signature of every vertex at each diffusion time.

    ``HKS(v, t) = sum_i exp(-lambda_i t) phi_i(v)^2``: the heat a unit source at ``v`` keeps at
    ``v`` after time ``t`` (Sun, Ovsjanikov and Guibas 2009). Small times describe a vertex's
    immediate neighbourhood, large ones its place in the whole shape; an isometric deformation
    leaves it unchanged.

    Parameters
    ----------
    eigenvalues
        ``(k,)`` eigenvalues, as [`laplacian_eigenpairs`][ordito.spectral.laplacian_eigenpairs]
        returns them; their magnitudes are used, so either Laplacian sign convention serves.
    eigenvectors
        ``(k, n_vertices)`` eigenvectors, one per row, orthonormal under the mass matrix.
    times
        The diffusion times, or a count of them: Sun et al.'s default, that many times spaced
        logarithmically from ``4 ln 10 / lambda_max`` to ``4 ln 10 / lambda_min``, the largest and
        the smallest nonzero eigenvalue.

    Returns
    -------
    odt.Array2dFloat64
        ``(n_vertices, n_times)`` signature, one row per vertex.

    Raises
    ------
    ValueError
        If ``eigenvalues`` and ``eigenvectors`` are not ``float64`` of shapes ``(k,)`` and
        ``(k, n_vertices)``, ``times`` is empty or a count below 1, or a count is given and no
        eigenvalue is nonzero.
    RuntimeError
        If ``eigenvalues`` and ``eigenvectors`` are not on one device.

    See Also
    --------
    [`wave_kernel_signature`][ordito.spectral.wave_kernel_signature]
        The band-pass counterpart, sharper in the shape's fine features.

    Examples
    --------
    Heat spreads until only the constant mode is left, so at long times every vertex holds the
    reciprocal of the surface area:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    values, vectors = od.spectral.laplacian_eigenpairs(vertices, faces, 16)
    signature = od.spectral.heat_kernel_signature(values, vectors, times=[0.1, 1.0, 10.0])
    print(signature.shape)  # (642, 3)
    area = od.laplacian.mass_matrix_entries(vertices, faces).numpy().sum()
    print(f"{signature.numpy()[:, -1].mean() * area:.3f}")  # 1.000
    ```
    """
    magnitudes = _eigenvalue_magnitudes(eigenvalues, eigenvectors)
    if isinstance(times, int):
        if times < 1:
            raise ValueError(f"heat_kernel_signature: times={times} is not a positive count")
        positive = magnitudes[_nonzero_modes(magnitudes, "heat_kernel_signature")]
        scale = 4.0 * math.log(10.0)
        first, last = scale / float(positive.max()), scale / float(positive.min())
        return _signature(
            eigenvalues, eigenvectors, times, int(kernel_spectral.SIGNATURE_HEAT), first, last
        )
    return _signature(
        eigenvalues, eigenvectors, _samples(times, "times"), int(kernel_spectral.SIGNATURE_HEAT)
    )


def wave_kernel_signature(
    eigenvalues: wp.array[wp.float64],
    eigenvectors: odt.Array2dFloat64,
    energies: Sequence[float] | int = 100,
    *,
    bandwidth: float | None = None,
) -> odt.Array2dFloat64:
    """
    Return the wave kernel signature of every vertex at each energy.

    ``WKS(v, e) = sum_i f_e(lambda_i) phi_i(v)^2 / sum_i f_e(lambda_i)``, with
    ``f_e(lambda) = exp(-(e - log lambda)^2 / (2 sigma^2))`` a log-normal band filter: the average
    probability of finding at ``v`` a quantum particle of energy ``e`` (Aubry, Schlickewei and
    Cremers 2011). Each energy selects a band of frequencies, so it separates fine features the
    heat kernel signature blurs together; it is unchanged by an isometric deformation and by a
    uniform scaling up to a shift of the energies. Zero eigenvalues take no part.

    Parameters
    ----------
    eigenvalues
        ``(k,)`` eigenvalues, as [`laplacian_eigenpairs`][ordito.spectral.laplacian_eigenpairs]
        returns them; their magnitudes are used.
    eigenvectors
        ``(k, n_vertices)`` eigenvectors, one per row, orthonormal under the mass matrix.
    energies
        The log-energies ``e``, or a count of them: Aubry et al.'s default, that many spaced
        evenly over ``[log lambda_min + 2 sigma, log lambda_max - 2 sigma]``, ``lambda_min`` the
        smallest nonzero eigenvalue.
    bandwidth
        The filter's ``sigma``. When ``None``, seven times the spacing of the energies: of the
        default energies, ``7 (log lambda_max - log lambda_min) / count``.

    Returns
    -------
    odt.Array2dFloat64
        ``(n_vertices, n_energies)`` signature, one row per vertex.

    Raises
    ------
    ValueError
        If ``eigenvalues`` and ``eigenvectors`` are not ``float64`` of shapes ``(k,)`` and
        ``(k, n_vertices)``, no eigenvalue is nonzero, ``energies`` is empty or a count below 1,
        ``bandwidth`` is not positive, or it is ``None`` with fewer than two distinct energies
        given.
    RuntimeError
        If ``eigenvalues`` and ``eigenvectors`` are not on one device.

    See Also
    --------
    [`heat_kernel_signature`][ordito.spectral.heat_kernel_signature]

    Examples
    --------
    Each energy averages the probability densities ``phi_i^2`` of its band, so over a sphere's
    vertices the signature averages the reciprocal of the surface area:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    values, vectors = od.spectral.laplacian_eigenpairs(vertices, faces, 16)
    signature = od.spectral.wave_kernel_signature(values, vectors, energies=8)
    print(signature.shape)  # (642, 8)
    area = od.laplacian.mass_matrix_entries(vertices, faces).numpy().sum()
    print(f"{signature.numpy().mean() * area:.3f}")  # 1.000
    ```
    """
    magnitudes = _eigenvalue_magnitudes(eigenvalues, eigenvectors)
    threshold = _zero_threshold(magnitudes)
    nonzero = _nonzero_modes(magnitudes, "wave_kernel_signature")
    logarithms = np.log(magnitudes[nonzero])
    if bandwidth is not None and not bandwidth > 0.0:
        raise ValueError(f"wave_kernel_signature: bandwidth={bandwidth} is not positive")
    if isinstance(energies, int):
        if energies < 1:
            raise ValueError(f"wave_kernel_signature: energies={energies} is not a positive count")
        low, high = float(logarithms.min()), float(logarithms.max())
        sigma = bandwidth or _WKS_BANDWIDTH_SPACINGS * (high - low) / energies
        margin = _WKS_MARGIN_BANDWIDTHS * sigma
        return _signature(
            eigenvalues,
            eigenvectors,
            energies,
            int(kernel_spectral.SIGNATURE_WAVE),
            low + margin,
            high - margin,
            threshold,
            sigma,
        )
    samples = _samples(energies, "energies")
    spacing = float(np.ptp(samples)) / max(samples.size - 1, 1)
    if bandwidth is None and not spacing > 0.0:
        raise ValueError(
            "wave_kernel_signature: bandwidth is needed with fewer than two distinct energies"
        )
    sigma = bandwidth or _WKS_BANDWIDTH_SPACINGS * spacing
    return _signature(
        eigenvalues,
        eigenvectors,
        samples,
        int(kernel_spectral.SIGNATURE_WAVE),
        threshold=threshold,
        sigma=sigma,
    )


def spectral_embedding(
    eigenvalues: wp.array[wp.float64],
    eigenvectors: odt.Array2dFloat64,
    method: SpectralEmbeddingMethod = "eigenmaps",
) -> odt.Array2dFloat64:
    """
    Return each vertex's coordinates in the spectral space of the nonzero modes.

    Vertex ``v`` maps to ``(phi_1(v), phi_2(v), ...)`` over the eigenvectors whose eigenvalue is
    not zero; the constant modes carry no position.

    Parameters
    ----------
    eigenvalues
        ``(k,)`` eigenvalues, as [`laplacian_eigenpairs`][ordito.spectral.laplacian_eigenpairs]
        returns them; their magnitudes are used.
    eigenvectors
        ``(k, n_vertices)`` eigenvectors, one per row, orthonormal under the mass matrix.
    method
        - ``"eigenmaps"`` (default): the eigenvectors as they are, Belkin and Niyogi's Laplacian
          eigenmaps.
        - ``"gps"``: each scaled by ``1 / sqrt(lambda_i)``, Rustamov's Global Point Signature,
          whose distances approximate the commute-time distance and weigh the smooth modes most.

    Returns
    -------
    odt.Array2dFloat64
        ``(n_vertices, d)`` coordinates, ``d`` the number of nonzero eigenvalues, in eigenvalue
        order.

    Raises
    ------
    ValueError
        If ``eigenvalues`` and ``eigenvectors`` are not ``float64`` of shapes ``(k,)`` and
        ``(k, n_vertices)``, no eigenvalue is nonzero, or ``method`` is not one of the names
        above.
    RuntimeError
        If ``eigenvalues`` and ``eigenvectors`` are not on one device.

    Examples
    --------
    A sphere's first three nonzero modes are its coordinate functions, so the embedding is the
    sphere again, scaled:

    ```python
    import numpy as np

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    values, vectors = od.spectral.laplacian_eigenpairs(vertices, faces, 4)
    points = od.spectral.spectral_embedding(values, vectors).numpy()
    print(points.shape)  # (642, 3)
    radii = np.linalg.norm(points, axis=1)
    print(bool(np.ptp(radii) < 0.01 * radii.mean()))  # True
    ```
    """
    if method not in ("eigenmaps", "gps"):
        raise ValueError(f"spectral_embedding: method={method!r} is not one of 'eigenmaps', 'gps'")
    magnitudes = _eigenvalue_magnitudes(eigenvalues, eigenvectors)
    rows = np.flatnonzero(_nonzero_modes(magnitudes, "spectral_embedding"))
    scales = np.ones(rows.size) if method == "eigenmaps" else 1.0 / np.sqrt(magnitudes[rows])
    device = eigenvectors.device
    n = int(eigenvectors.shape[1])
    coordinates = odt.empty_2d((n, rows.size), wp.float64, device=device)
    _launch.launch(
        kernel_spectral.spectral_coordinates,
        dim=(n, rows.size),
        inputs=[
            eigenvectors,
            wp.array(rows.astype(np.int32), dtype=wp.int32, device=device),
            wp.array(scales, dtype=wp.float64, device=device),
        ],
        outputs=[coordinates],
        device=device,
    )
    return coordinates


def spectral_clustering(
    eigenvectors: odt.Array2dFloat64, n_clusters: int, *, maxiter: int = 300
) -> odt.Array1dInt32:
    """
    Return a partition of the vertices into ``n_clusters`` parts, by their leading eigenvectors.

    Shi and Malik's normalized spectral clustering: each vertex is the point of its first
    ``n_clusters`` eigenvector values, and k-means partitions those points. With the mass matrix as
    the eigenproblem's weight, the parts approximate the surface's minimum normalized cuts: regions
    joined across short, narrow necks are separated first, and disconnected components always.

    Parameters
    ----------
    eigenvectors
        ``(k, n_vertices)`` eigenvectors in ascending order of eigenvalue, one per row, as
        [`laplacian_eigenpairs`][ordito.spectral.laplacian_eigenpairs] returns them; the first
        ``n_clusters`` are read.
    n_clusters
        Number of parts, from 1 to ``k``.
    maxiter
        Lloyd iterations run at most; a clustering still changing then warns and returns its
        current labels.

    Returns
    -------
    odt.Array1dInt32
        ``(n_vertices,)`` part of each vertex, in ``[0, n_clusters)``.

    Raises
    ------
    ValueError
        If ``eigenvectors`` is not a ``(k, n_vertices)`` ``float64`` array, ``n_clusters`` is
        outside ``[1, min(k, n_vertices)]``, or ``maxiter`` is below 1.

    Warns
    -----
    RuntimeWarning
        If labels still change after ``maxiter`` iterations.

    Notes
    -----
    k-means starts from k-means++ seeds (Arthur and Vassilvitskii 2007) drawn from a fixed seed and
    runs Lloyd's iteration until no label changes. With
    [`ordito.config.is_deterministic`][ordito.config.is_deterministic] on, each centroid's members
    are summed in a fixed order, so the labels are reproducible; off, they are added in arrival
    order, and a vertex all but equidistant from two centroids may change part between calls.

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
    labels = od.spectral.spectral_clustering(vectors, 2).numpy()
    print(np.unique(labels[: len(points)]).size, np.unique(labels[len(points) :]).size)  # 1 1
    print(labels[0] != labels[-1])  # True
    ```
    """
    if eigenvectors.dtype != wp.float64 or eigenvectors.ndim != 2:
        raise ValueError("spectral_clustering: eigenvectors must be a (k, n) float64 array")
    k, n = int(eigenvectors.shape[0]), int(eigenvectors.shape[1])
    if not 1 <= n_clusters <= min(k, n):
        raise ValueError(
            f"spectral_clustering: n_clusters={n_clusters} is outside [1, {min(k, n)}]"
        )
    if maxiter < 1:
        raise ValueError(f"spectral_clustering: maxiter={maxiter} is below 1")
    centroids = _kmeans_plus_plus(eigenvectors, n_clusters)
    labels, converged = _lloyd(eigenvectors, centroids, maxiter)
    if not converged:
        warnings.warn(
            f"spectral_clustering: labels still changed after {maxiter} iterations",
            RuntimeWarning,
            stacklevel=2,
        )
    return labels


def _kmeans_plus_plus(eigenvectors: odt.Array2dFloat64, n_clusters: int) -> odt.Array2dFloat64:
    """
    Draw ``n_clusters`` k-means++ seeds among the vertices' embeddings, from a fixed seed.

    The first uniformly, each next in proportion to its squared distance from the nearest seed so
    far; the draws happen on the device, the host supplying only the uniform fractions.
    """
    device = eigenvectors.device
    n = int(eigenvectors.shape[1])
    rng = np.random.default_rng(_KMEANS_SEED)
    centroids = odt.empty_2d((n_clusters, n_clusters), wp.float64, device=device)
    distance = _launch.empty(n, dtype=wp.float32, device=device)
    cumulative = _launch.empty(n, dtype=wp.float32, device=device)
    first = int(rng.integers(n))
    for centroid in range(n_clusters):
        fraction = 0.0
        if centroid > 0:
            _launch.array_scan(distance, cumulative, inclusive=True)
            fraction = float(rng.random())
        _launch.launch(
            kernel_spectral.draw_seed,
            dim=1,
            inputs=[eigenvectors, cumulative, fraction, first if centroid == 0 else -1, centroid],
            outputs=[centroids],
            device=device,
        )
        if centroid < n_clusters - 1:
            _launch.launch(
                kernel_spectral.seed_distances,
                dim=n,
                inputs=[eigenvectors, centroids, centroid, int(centroid == 0)],
                outputs=[distance],
                device=device,
            )
    return centroids


def _lloyd(
    eigenvectors: odt.Array2dFloat64, centroids: odt.Array2dFloat64, maxiter: int
) -> tuple[odt.Array1dInt32, bool]:
    """
    Run Lloyd's iteration from ``centroids`` (updated in place) until no label changes.

    Returns the labels and whether they settled within ``maxiter`` assignments. The rounds run as
    a device-side loop with no per-round readback.
    """
    device = eigenvectors.device
    n = int(eigenvectors.shape[1])
    n_clusters = int(centroids.shape[0])
    replicas = _KMEANS_REPLICAS
    # One field for every slot: each round scatters the same values, only regrouped, so the field
    # the first round raises bounds every later one.
    sums = _launch.group_sums(
        replicas * n_clusters * n_clusters, wp.float64, n, device, shared_scale=True, fused=True
    )
    counts = _launch.zeros(2 * replicas * n_clusters, dtype=wp.int32, device=device)
    labels = _launch.full(n, -1, dtype=wp.int32, device=device)
    state = _launch.zeros(kernel_spectral.KMEANS_STATE_SIZE, dtype=wp.int32, device=device)

    def lloyd_round(round_sums: _launch.GroupSums) -> None:
        _launch.launch_group_sums(
            kernel_spectral.assign_clusters,
            dim=n,
            inputs=[eigenvectors, centroids, replicas],
            sums=round_sums,
            outputs=[counts, labels, state],
            device=device,
        )
        _launch.launch(
            kernel_spectral.cluster_centroids,
            dim=(n_clusters, n_clusters),
            inputs=[round_sums.launch_pass, round_sums.out, replicas, counts],
            outputs=[centroids, state],
            device=device,
        )
        _launch.launch(
            kernel_array.loop_advance, dim=1, inputs=[maxiter], outputs=[state], device=device
        )

    # The first round raises the sums' field with the setting on, so it runs before the recorded
    # loop, whose rounds add only; its closing advance seeds the loop's condition.
    lloyd_round(sums)
    later_rounds = sums.add_only()
    run_device_loop(
        device,
        odt.as_dense(state[kernel_array.LOOP_CONDITION_VIEW]),
        lambda: lloyd_round(later_rounds),
    )
    # Read back: whether the last round moved a label decides the warning.
    last_progress = int(read_scalar(state, int(kernel_spectral.KMEANS_LAST_PROGRESS)))
    return odt.as_dense(labels), last_progress == 0


def _eigenvalue_magnitudes(
    eigenvalues: wp.array[wp.float64], eigenvectors: odt.Array2dFloat64
) -> npt.NDArray[np.float64]:
    """Validate an eigenpair set and read its eigenvalues' magnitudes back to the host."""
    require_same_device(eigenvalues=eigenvalues, eigenvectors=eigenvectors)
    if (
        eigenvalues.dtype != wp.float64
        or eigenvectors.dtype != wp.float64
        or eigenvalues.ndim != 1
        or eigenvectors.ndim != 2
        or int(eigenvectors.shape[0]) != eigenvalues.size
    ):
        raise ValueError("eigenvalues and eigenvectors must be float64 of shapes (k,) and (k, n)")
    # Read back: the coefficient tables are formed on the host from k values.
    return np.abs(read_array(eigenvalues))


def _nonzero_modes(magnitudes: npt.NDArray[np.float64], caller: str) -> npt.NDArray[np.bool_]:
    """Return which eigenvalues are above the zero threshold; raise when none is."""
    nonzero = magnitudes > _zero_threshold(magnitudes)
    if not nonzero.any():
        raise ValueError(f"{caller}: no eigenvalue is nonzero")
    return nonzero


def _zero_threshold(magnitudes: npt.NDArray[np.float64]) -> float:
    """Return the magnitude at or below which an eigenvalue counts as zero."""
    return _ZERO_EIGENVALUE * float(magnitudes.max(initial=0.0))


def _samples(values: Sequence[float], name: str) -> npt.NDArray[np.float64]:
    """Return a sequence of sample points as a host array; raise when it is empty."""
    samples = np.asarray(values, dtype=np.float64).ravel()
    if samples.size == 0:
        raise ValueError(f"{name} is empty")
    return samples


def _signature(
    eigenvalues: wp.array[wp.float64],
    eigenvectors: odt.Array2dFloat64,
    samples: npt.NDArray[np.float64] | int,
    kind: int,
    first: float = 0.0,
    last: float = 0.0,
    threshold: float = 0.0,
    sigma: float = 0.0,
) -> odt.Array2dFloat64:
    """
    ``sum_i c[i, t] phi_i(v)^2`` for every vertex ``v`` and sample ``t``, ``c`` formed on device.

    ``samples`` is the caller's samples, or a count of them spaced by default from ``first`` to
    ``last``; ``kind`` picks the heat or the wave kernel's coefficients (``threshold`` and
    ``sigma`` are the wave kernel's).
    """
    device = eigenvectors.device
    n = int(eigenvectors.shape[1])
    count = samples if isinstance(samples, int) else samples.size
    sample_array = (
        None if isinstance(samples, int) else wp.array(samples, dtype=wp.float64, device=device)
    )
    table = odt.empty_2d((eigenvalues.size, count), wp.float64, device=device)
    _launch.launch_tiled(
        kernel_spectral.signature_coefficients,
        dim=count,
        inputs=[eigenvalues, sample_array, first, last, kind, threshold, sigma],
        outputs=[table],
        device=device,
        block_dim=kernel_spectral.SIGNATURE_COEFFICIENT_LANES,
    )
    signature = odt.empty_2d((n, count), wp.float64, device=device)
    per_thread = kernel_spectral.SIGNATURE_SAMPLES_PER_THREAD
    _launch.launch(
        kernel_spectral.spectral_signature,
        dim=(n, -(-count // per_thread)),
        inputs=[eigenvectors, table],
        outputs=[signature],
        device=device,
    )
    return signature
