"""
Benchmarks for ``ordito.spectral``: the Laplacian's eigenpairs and the descriptors built on them.

Two axes, for two kinds of cost. ``laplacian_eigenpairs`` is an eigensolve, whose cost follows the
spectrum as much as the size: it runs on the **quality** pair, the axis of
[`test_linalg.py`](test_linalg.py)'s ``eigsh`` row, against SciPy's ``eigsh`` in shift-invert mode
(ARPACK over a SuperLU factor) on the same operator read back. The round spheres of the scale axis
are left out there: their spectrum is degenerate in clusters, which slows ARPACK out of proportion
(242 s at ``sphere_large`` for ten pairs).

The four functions that consume eigenpairs -- the two signatures, the embedding and the clustering
-- cost a pass over ``n_vertices`` times the eigenpairs or the samples, so they run on the
**scale** sweep, from 20 eigenpairs computed outside the timed region and kept per mesh. They are
ordito-only: none of the reference libraries computes a heat or wave kernel signature, a spectral
embedding of a mesh or a spectral clustering (scikit-learn's and pyFM's are not dependencies), and
the tests check them against their definitions evaluated by NumPy.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import warp as wp

import ordito as od
import ordito.typing as odt
from conftest import BenchCase

_PAIRS = 20
_pairs_cache: dict[tuple[str, str], tuple[wp.array[wp.float64], odt.Array2dFloat64]] = {}


def _eigenpairs(bench_case: BenchCase) -> tuple[wp.array[wp.float64], odt.Array2dFloat64]:
    """Return the mesh's ``_PAIRS`` smallest eigenpairs, computed once per mesh and device."""
    key = (bench_case.mesh_name, str(bench_case.device))
    if key not in _pairs_cache:
        _pairs_cache[key] = od.spectral.laplacian_eigenpairs(
            bench_case.vertices_wp, bench_case.faces_wp, _PAIRS
        )
    return _pairs_cache[key]


@pytest.mark.benchmark(group="laplacian_eigenpairs")
@pytest.mark.benchaxis("quality")
@pytest.mark.benchlibs("ordito", "scipy")
def test_laplacian_eigenpairs(bench_case: BenchCase) -> None:
    """
    The 20 smallest eigenpairs of the cotangent Laplacian under its lumped mass, from the mesh.

    The ordito row assembles both operators and solves; the SciPy row solves ``-L x = lambda M x``
    with ``eigsh(sigma=0)`` on the same operators, assembled by ordito and read back outside the
    timed region, so it is charged for the eigensolve alone.
    """
    if bench_case.kind == "scipy":
        device = wp.get_preferred_device()
        vertices = wp.array(bench_case.vertices_np, dtype=wp.vec3, device=device)
        faces = wp.array(bench_case.faces_np.ravel(), dtype=wp.int32, device=device)
        laplacian = od.laplacian.cotmatrix(vertices, faces, dtype=wp.float64)
        n = bench_case.n_vertices
        offsets_np: np.ndarray = laplacian.offsets.numpy()[: n + 1]
        count = int(offsets_np[-1])
        stiffness_sp = -sp.csr_matrix(
            (laplacian.values.numpy()[:count], laplacian.columns.numpy()[:count], offsets_np),
            shape=(n, n),
        )
        mass_np: np.ndarray = od.laplacian.mass_matrix_entries(
            vertices, faces, dtype=wp.float64
        ).numpy()
        mass_sp = sp.diags(mass_np)
        values_sp = bench_case.run(
            lambda: spla.eigsh(stiffness_sp, _PAIRS, mass_sp, sigma=0.0, return_eigenvectors=False),
            rounds=3,
        )
        assert values_sp.shape == (_PAIRS,)
        return
    values, vectors = bench_case.run(
        lambda: od.spectral.laplacian_eigenpairs(
            bench_case.vertices_wp, bench_case.faces_wp, _PAIRS
        ),
        rounds=3,
    )
    assert values.shape == (_PAIRS,)
    assert vectors.shape == (_PAIRS, bench_case.n_vertices)


@pytest.mark.benchmark(group="heat_kernel_signature")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito")
def test_heat_kernel_signature(bench_case: BenchCase) -> None:
    """The heat kernel signature at Sun et al.'s 100 default times, from 20 eigenpairs."""
    values, vectors = _eigenpairs(bench_case)
    signature = bench_case.run(lambda: od.spectral.heat_kernel_signature(values, vectors))
    assert signature.shape == (bench_case.n_vertices, 100)


@pytest.mark.benchmark(group="wave_kernel_signature")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito")
def test_wave_kernel_signature(bench_case: BenchCase) -> None:
    """The wave kernel signature at Aubry et al.'s 100 default energies, from 20 eigenpairs."""
    values, vectors = _eigenpairs(bench_case)
    signature = bench_case.run(lambda: od.spectral.wave_kernel_signature(values, vectors))
    assert signature.shape == (bench_case.n_vertices, 100)


@pytest.mark.benchmark(group="spectral_embedding")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito")
def test_spectral_embedding(bench_case: BenchCase) -> None:
    """The Global Point Signature over the 19 nonzero modes of 20 eigenpairs."""
    values, vectors = _eigenpairs(bench_case)
    coordinates = bench_case.run(lambda: od.spectral.spectral_embedding(values, vectors, "gps"))
    assert coordinates.shape == (bench_case.n_vertices, _PAIRS - 1)


@pytest.mark.benchmark(group="spectral_clustering")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito")
def test_spectral_clustering(bench_case: BenchCase) -> None:
    """Eight parts by k-means over the first eight eigenvectors: seeding and Lloyd to a fixpoint."""
    _, vectors = _eigenpairs(bench_case)
    labels = bench_case.run(lambda: od.spectral.spectral_clustering(vectors, 8))
    assert labels.shape == (bench_case.n_vertices,)
