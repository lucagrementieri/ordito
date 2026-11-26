"""Tests for ``ordito.spectral``: the Laplacian eigenpairs, signatures, embedding, clustering."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import igl
import numpy as np
import pytest
import scipy.cluster.vq as vq
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import trimesh as tm
import warp as wp

import ordito.spectral as od
import ordito.typing as odt
from tests.comparisons import assert_nonconstant, same_partition
from tests.conftest import MESHES
from tests.conversions import mesh_igl


def _reference_eigenpairs(mesh_tm: tm.Trimesh, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return libigl's operators' ``k`` smallest eigenpairs by SciPy, and libigl's lumped masses.

    ``igl.cotmatrix`` and the barycentric ``igl.massmatrix`` assembled from the mesh, solved by
    ``scipy.sparse.linalg.eigsh`` in shift-invert mode: an independent operator *and* solver.
    Returns the eigenvalues ``(k,)``, the eigenvectors ``(n, k)`` and the masses ``(n,)``.
    """
    vertices_np, faces_np = mesh_igl(mesh_tm)
    # libigl's binding annotates its result ``csc_matrix[float]``, which scipy-stubs cannot match.
    laplacian_igl = igl.cotmatrix(vertices_np, faces_np)
    stiffness_sp = -sp.csr_matrix(laplacian_igl, dtype=np.float64)  # pyright: ignore[reportArgumentType, reportCallIssue]
    mass_np = np.asarray(
        igl.massmatrix(vertices_np, faces_np, igl.MASSMATRIX_TYPE_BARYCENTRIC).diagonal(),
        dtype=np.float64,
    )
    values_sp, vectors_sp = spla.eigsh(stiffness_sp, k, sp.diags(mass_np), sigma=-1e-8)
    return values_sp, vectors_sp, mass_np


def _pairs(
    mesh_wp: wp.Mesh, k: int
) -> tuple[wp.array[wp.float64], odt.Array2dFloat64, np.ndarray, np.ndarray]:
    """Return ordito's eigenpairs of a mesh, and the same read back as NumPy arrays."""
    values_wp, vectors_wp = od.laplacian_eigenpairs(mesh_wp.points, mesh_wp.indices, k)
    return values_wp, vectors_wp, values_wp.numpy(), vectors_wp.numpy()


@pytest.mark.parity("laplacian_eigenpairs", "scipy")
@pytest.mark.parametrize("mesh_name", MESHES)
def test_laplacian_eigenpairs_matches_igl_operators_solved_by_scipy(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A for the eigenvalues; Class B for the eigenvectors, equal after an orthogonal gauge.

    Against libigl's ``cotmatrix`` and barycentric ``massmatrix`` solved by SciPy's ``eigsh``. A
    repeated eigenvalue's eigenvectors are defined up to a rotation of its eigenspace (the round
    ``sphere_irregular`` has clusters of ``2 l + 1``), so they are compared after the orthogonal
    Procrustes rotation, once every singular value of ``X M V`` shows the two span one subspace.
    ``k = 9`` closes the ``l = 2`` cluster.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    k = 9
    values_ref, vectors_ref, mass_ref = _reference_eigenpairs(mesh_tm, k)
    assert_nonconstant(values_ref, 1e-3)

    _, vectors_wp, values_np, vectors_np = _pairs(mesh_wp, k)

    assert vectors_wp.shape == (k, mesh_tm.vertices.shape[0])
    assert np.all(values_np >= 0.0)
    assert np.allclose(values_np, values_ref, rtol=1e-5, atol=1e-5)
    left, singular, right = np.linalg.svd(vectors_np @ (mass_ref[:, None] * vectors_ref))
    assert np.allclose(singular, 1.0, rtol=0.0, atol=1e-6)
    rotated_np = (left @ right).T @ vectors_np
    scale = np.abs(vectors_ref).max()
    assert np.allclose(rotated_np / scale, vectors_ref.T / scale, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "times", [pytest.param(24, id="default"), pytest.param([0.01, 0.1], id="given")]
)
def test_heat_kernel_signature_matches_its_definition(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], times: int | list[float]
) -> None:
    """
    Not a library comparison: no installed library computes the heat kernel signature.

    Against Sun et al.'s definition evaluated by NumPy on libigl's operators' SciPy eigenpairs,
    with the default times as Sun et al. (and pyFM's ``auto_HKS``) choose them: geometrically
    spaced from ``4 ln 10 / lambda_max`` to ``4 ln 10 / lambda_1``. A transposed output, a dropped
    square or the zero mode left out each moves every entry.
    """
    mesh_tm, mesh_wp = saddle_graded
    k = 12
    values_ref, vectors_ref, _ = _reference_eigenpairs(mesh_tm, k)
    values_wp, vectors_wp, _, _ = _pairs(mesh_wp, k)
    if isinstance(times, int):
        scale = 4.0 * np.log(10.0)
        times_np = np.geomspace(scale / values_ref[-1], scale / values_ref[1], times)
    else:
        times_np = np.asarray(times)
    signature_ref = np.square(vectors_ref) @ np.exp(-np.outer(values_ref, times_np))
    assert_nonconstant(signature_ref[:, 0], 1e-3)

    signature_wp = od.heat_kernel_signature(values_wp, vectors_wp, times)

    assert np.allclose(signature_wp.numpy(), signature_ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("energies", "bandwidth"),
    [
        pytest.param(16, None, id="default"),
        pytest.param([1.0, 1.5, 2.0], None, id="given"),
        pytest.param([1.2], 0.3, id="given-bandwidth"),
    ],
)
def test_wave_kernel_signature_matches_its_definition(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], energies: int | list[float], bandwidth: float | None
) -> None:
    """
    Not a library comparison: no installed library computes the wave kernel signature.

    Against Aubry et al.'s definition as pyFM's ``WKS`` / ``auto_WKS`` write it, evaluated by NumPy
    on libigl's operators' SciPy eigenpairs: the zero mode excluded, a log-normal filter of width
    seven energy spacings, the default energies two widths inside the log spectrum, each row
    normalized by its filter's sum. Dropping the normalization scales every column apart.
    """
    mesh_tm, mesh_wp = saddle_graded
    k = 12
    values_ref, vectors_ref, _ = _reference_eigenpairs(mesh_tm, k)
    values_wp, vectors_wp, _, _ = _pairs(mesh_wp, k)
    logs = np.log(values_ref[1:])
    if isinstance(energies, int):
        sigma = 7.0 * (logs[-1] - logs[0]) / energies
        energies_np = np.linspace(logs[0] + 2 * sigma, logs[-1] - 2 * sigma, energies)
    else:
        energies_np = np.asarray(energies)
        sigma = bandwidth if bandwidth is not None else 7.0 * (energies_np[1] - energies_np[0])
    filters = np.exp(-np.square(energies_np[:, None] - logs[None, :]) / (2 * sigma**2))
    signature_ref = (np.square(vectors_ref[:, 1:]) @ filters.T) / filters.sum(axis=1)
    assert_nonconstant(signature_ref[:, 0], 1e-3)

    signature_wp = od.wave_kernel_signature(values_wp, vectors_wp, energies, bandwidth=bandwidth)

    assert np.allclose(signature_wp.numpy(), signature_ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("method", ["eigenmaps", "gps"])
def test_spectral_embedding_drops_every_zero_mode(
    sphere_irregular_hollow: tuple[tm.Trimesh, wp.Mesh], method: od.SpectralEmbeddingMethod
) -> None:
    """
    Not a library comparison: Laplacian eigenmaps and the Global Point Signature, by definition.

    ``sphere_irregular_hollow`` has two components, so two zero eigenvalues: both constant modes
    are dropped (a single-component fixture would not tell "drop the first" from "drop the
    zeros"), and the rest are the eigenvectors as columns, scaled by ``1 / sqrt(lambda)`` for GPS.
    """
    _, mesh_wp = sphere_irregular_hollow
    k = 7
    values_wp, vectors_wp, values_np, vectors_np = _pairs(mesh_wp, k)
    assert np.count_nonzero(values_np < 1e-8 * values_np.max()) == 2
    scales = np.ones(k - 2) if method == "eigenmaps" else 1.0 / np.sqrt(values_np[2:])

    coordinates_wp = od.spectral_embedding(values_wp, vectors_wp, method)

    assert coordinates_wp.shape == (vectors_np.shape[1], k - 2)
    assert np.allclose(coordinates_wp.numpy(), vectors_np[2:].T * scales, rtol=1e-12, atol=0.0)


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

    labels_wp = od.spectral_clustering(vectors_wp, 2)

    assert same_partition(labels_wp.numpy(), vertex_labels_tm)


@pytest.mark.parametrize("n_clusters", [2, 5])
def test_spectral_clustering_iterates_like_scipy_kmeans(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], n_clusters: int
) -> None:
    """
    Class A, against ``scipy.cluster.vq.kmeans2`` from the same k-means++ seeds, on one surface.

    The seeds are ordito's (drawn on the device), handed to SciPy as ``minit="matrix"``; from there
    both run Lloyd's iteration on the same points, which ends at one fixed point, so the partitions
    must agree exactly. The seeds are checked to be distinct vertices' embeddings.
    """
    _, mesh_wp = saddle_graded
    _, vectors_wp, _, vectors_np = _pairs(mesh_wp, 6)
    points_np = vectors_np[:n_clusters].T
    seeds_np = od._kmeans_plus_plus(vectors_wp, n_clusters).numpy()
    for seed_np in seeds_np:
        assert np.any(np.all(points_np == seed_np, axis=1))
    assert np.unique(seeds_np, axis=0).shape[0] == n_clusters
    _, labels_sp = vq.kmeans2(points_np, seeds_np.copy(), iter=300, minit="matrix")
    assert np.unique(labels_sp).size == n_clusters

    labels_wp = od.spectral_clustering(vectors_wp, n_clusters)

    assert same_partition(labels_wp.numpy(), labels_sp)


def test_spectral_clustering_is_reproducible(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """Ordito against ordito: the seeds are drawn from a fixed seed, so a call repeats exactly."""
    _, mesh_wp = saddle_graded
    _, vectors_wp, _, _ = _pairs(mesh_wp, 6)
    first_np = od.spectral_clustering(vectors_wp, 4).numpy()
    assert np.array_equal(first_np, od.spectral_clustering(vectors_wp, 4).numpy())
    assert np.unique(first_np).size == 4


def test_spectral_clustering_warns_when_out_of_iterations(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """Not a library comparison: one Lloyd iteration leaves labels moving, and the call says so."""
    _, mesh_wp = saddle_graded
    _, vectors_wp, _, _ = _pairs(mesh_wp, 6)
    with pytest.warns(RuntimeWarning, match="still changed"):
        labels_wp = od.spectral_clustering(vectors_wp, 5, maxiter=1)
    assert labels_wp.numpy().min() >= 0
    assert labels_wp.numpy().max() < 5


def test_spectral_functions_reject_invalid_arguments(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """Not a library comparison: each guard raises on the argument it names."""
    _, mesh_wp = saddle_graded
    device = mesh_wp.device
    values_wp, vectors_wp, values_np, _ = _pairs(mesh_wp, 4)
    short_wp = wp.array(values_np[:3], dtype=wp.float64, device=device)
    with pytest.raises(ValueError, match="shapes"):
        od.heat_kernel_signature(short_wp, vectors_wp)
    zeros_wp = wp.zeros(4, dtype=wp.float64, device=device)
    for call in (od.heat_kernel_signature, od.wave_kernel_signature, od.spectral_embedding):
        with pytest.raises(ValueError, match="no eigenvalue is nonzero"):
            call(zeros_wp, vectors_wp)
    with pytest.raises(ValueError, match="positive count"):
        od.heat_kernel_signature(values_wp, vectors_wp, 0)
    with pytest.raises(ValueError, match="empty"):
        od.heat_kernel_signature(values_wp, vectors_wp, [])
    with pytest.raises(ValueError, match="positive count"):
        od.wave_kernel_signature(values_wp, vectors_wp, 0)
    with pytest.raises(ValueError, match="bandwidth"):
        od.wave_kernel_signature(values_wp, vectors_wp, 4, bandwidth=0.0)
    with pytest.raises(ValueError, match="two distinct energies"):
        od.wave_kernel_signature(values_wp, vectors_wp, [1.0])
    with pytest.raises(ValueError, match="method"):
        od.spectral_embedding(values_wp, vectors_wp, "diffusion")  # pyright: ignore[reportArgumentType]
    for n_clusters in (0, 5):
        with pytest.raises(ValueError, match="outside"):
            od.spectral_clustering(vectors_wp, n_clusters)
    with pytest.raises(ValueError, match="maxiter"):
        od.spectral_clustering(vectors_wp, 2, maxiter=0)
    single_wp = odt.as_array2d(wp.zeros((2, 3), dtype=wp.float32, device=device), wp.float32)
    with pytest.raises(ValueError, match="float64"):
        # The wrong precision is the point: the guard is what stands between it and the kernels.
        od.spectral_clustering(single_wp, 2)  # pyright: ignore[reportArgumentType]
