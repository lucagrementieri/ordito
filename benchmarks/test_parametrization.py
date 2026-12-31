"""
Benchmarks for ``ordito.parametrization``.

Two axes, because these solvers have two independent cost drivers and mesh size is neither outright:

* **patch** — ``saddle_small`` / ``saddle`` / ``hemisphere``, the disk-topology inputs these solvers
  are actually for, flat and curved. This is the size sweep, restricted to meshes that *have* a
  single boundary loop to pin.
* **quality** — ``saddle`` against ``saddle_graded``: same vertices, faces and boundary, differing
  only in the spacing along one axis, which pushes the worst aspect ratio from 1.6 to 4 719.
  Cotangent weights go large and the free-block condition number with them, so the CG iteration
  count moves while nothing else does. That is the cleanest available measurement of conditioning
  cost, and it is invisible to any face-count sweep.

Setup that is *not* part of the measured operation is precomputed and cached: the boundary loop, its
circle map, and the harmonic warm start ARAP iterates from. What stays inside the timed callable is
operator assembly plus the CG solve, because that is what the batched-CG work targets.

References
----------
**libigl** runs on every mesh in both axes. It goes through a direct LDLT factorization of the
cotangent system, which fails outright on the scanned registry meshes (``Failed to compute harmonic
map`` / ``igl::lscm failed``): they are not disk topology and their cotangent Laplacian is not
positive definite on the free set. The patch and quality meshes are disk topology by construction,
so the comparison is drawn on exactly the meshes ordito is measured on. That also makes the quality
axis a genuine A/B between an iterative and a direct solver: CG pays for conditioning in iterations,
LDLT in fill-in, and they need not move together.

``rim_long`` is deliberately **not** used. It is an annulus, and pinning only one of its rims leaves
ARAP free to fold: ordito returns 32 767 flipped faces out of 131 072, disagrees with libigl by
0.35 regardless of CG tolerance (the two land on different local minima of a non-convex energy), and
burns 8 200 CG iterations per solve on the resulting near-singular system. Timing that measures a
pathology, not the algorithm.

**open3d** has no mesh parametrization at all. **pymeshlab** covers ``harmonic`` and ``lscm``, and
its own filter descriptions say why it is a *second* reference rather than a third implementation:
both state that they use "the original code provided in the libigl library". So they wrap the solver
the ``igl`` rows call directly, and the gap between them is MeshLab's boundary detection, attribute
plumbing and MeshSet build rather than a different algorithm. Worth having — it prices what a
*library wrapper* adds over the bare call — but not independent evidence, and it should not be read
as such.

**Its ``harm_function`` parameter is documented as ordito's ``k`` (1 harmonic, 2 biharmonic) and is
a no-op in pymeshlab 2025.7**: ``harm_function=1``, ``2`` and ``3`` return **bit-identical** texture
coordinates at identical cost, where libigl's own ``k=2`` costs several times its ``k=1``. So the
harmonic order axis does not map and the pymeshlab row appears at ``k=1`` only. A row tracking
ordito's ``k=2`` would be silently reporting the ``k=1`` solve.

LSCM takes no parameters at all: MeshLab pins the boundary condition itself rather than accepting a
pin set, so unlike ordito's two-pin call there is nothing to match. And **it rejects closed meshes
outright** — a boundary loop is required — which is why a pymeshlab parametrization row can never
move to the scan sweep or the ``scale`` axis. Both filters rewrite the per-vertex texture
coordinates, so the MeshSet is rebuilt per round; on the ``patch`` axis that build is a small share.
"""

from __future__ import annotations

from typing import cast

import igl
import numpy as np
import pytest
import scipy.sparse as sp
import warp as wp

import ordito as od
import ordito.typing as odt
from conftest import BenchCase

# Local/global alternations for ARAP. The pair brackets "converged early" against "ran the full
# schedule": each iteration is a per-face SVD pass plus a CG solve, so the slope is the per-
# iteration cost and the intercept is the operator assembly.
_ARAP_ITERATIONS = [3, 10]

# Harmonic order. k=2 is the bilaplacian: the operator is squared, so it is both denser and far
# worse conditioned than k=1 at identical mesh size -- a second conditioning handle alongside the
# quality axis, and one that moves nnz as well.
_HARMONIC_ORDERS = [1, 2]

_boundary_cache: dict[tuple[str, str], tuple[wp.array[wp.int32], wp.array[wp.vec2]]] = {}
_warm_start_cache: dict[tuple[str, str], wp.array[wp.vec2]] = {}


def _boundary(bench_case: BenchCase) -> tuple[wp.array[wp.int32], wp.array[wp.vec2]]:
    """Longest boundary loop and its unit-circle UV, cached per ``(mesh, device)``."""
    key = (bench_case.mesh_name, str(bench_case.device))
    if key not in _boundary_cache:
        vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
        loop = od.boundary.longest_boundary_loop(vertices, faces)
        _boundary_cache[key] = (loop, od.parametrization.map_vertices_to_circle(vertices, loop))
    return _boundary_cache[key]


def _warm_start(bench_case: BenchCase) -> wp.array[wp.vec2]:
    """Harmonic UV used as the ARAP initial guess, cached per ``(mesh, device)``."""
    key = (bench_case.mesh_name, str(bench_case.device))
    if key not in _warm_start_cache:
        loop, loop_uv = _boundary(bench_case)
        _warm_start_cache[key] = od.parametrization.harmonic(
            bench_case.vertices_wp, bench_case.faces_wp, loop, loop_uv
        )
    return _warm_start_cache[key]


def _igl_boundary(bench_case: BenchCase) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(vertices, faces_i64, loop)`` for the libigl branches."""
    faces_np = bench_case.faces_np.astype(np.int64)
    return bench_case.vertices_np, faces_np, np.asarray(igl.boundary_loop(faces_np))


def _projected_uv(bench_case: BenchCase) -> wp.array[wp.vec2]:
    """Return the vertices projected onto ``xy``, where a closed mesh flips about half its faces."""
    return wp.array(
        np.ascontiguousarray(bench_case.vertices_np[:, :2]), dtype=wp.vec2, device=bench_case.device
    )


@pytest.mark.benchmark(group="face_flipped_mask")
@pytest.mark.benchlibs("ordito", "igl")
def test_face_flipped_mask(bench_case: BenchCase) -> None:
    """
    One signed-area test per face: a per-face map, so the scan sweep is its axis.

    The planar input is the mesh projected onto ``xy``, where about half the faces are inverted.
    **libigl**'s ``flipped_triangles`` returns the indices, not a mask, so its row is the same call
    as in the ``face_flipped_indices`` group: the mask is its one-line scatter on the host.
    """
    if bench_case.kind == "igl":
        uv_np, faces_np = _projected_uv_np(bench_case)
        flipped_igl = bench_case.run(lambda: igl.flipped_triangles(uv_np, faces_np))
        assert 0 < flipped_igl.shape[0] < bench_case.n_faces
        return
    uv, faces = _projected_uv(bench_case), bench_case.faces_wp
    mask = bench_case.run(lambda: od.parametrization.face_flipped_mask(uv, faces))
    assert mask.shape == (bench_case.n_faces,)


@pytest.mark.benchmark(group="face_flipped_indices")
@pytest.mark.benchlibs("ordito", "igl")
def test_face_flipped_indices(bench_case: BenchCase) -> None:
    """
    The same test compacted to indices: read against ``face_flipped_mask``, the compaction.

    **libigl**'s ``flipped_triangles`` is the Class A oracle in ``tests/test_parametrization.py``.
    """
    if bench_case.kind == "igl":
        uv_np, faces_np = _projected_uv_np(bench_case)
        flipped_igl = bench_case.run(lambda: igl.flipped_triangles(uv_np, faces_np))
        assert 0 < flipped_igl.shape[0] < bench_case.n_faces
        return
    uv, faces = _projected_uv(bench_case), bench_case.faces_wp
    indices = bench_case.run(lambda: od.parametrization.face_flipped_indices(uv, faces))
    assert 0 < indices.shape[0] < bench_case.n_faces


def _projected_uv_np(bench_case: BenchCase) -> tuple[np.ndarray, np.ndarray]:
    """``(uv, faces_i64)``: the ``xy`` projection and faces as libigl takes them, built untimed."""
    return (
        np.ascontiguousarray(bench_case.vertices_np[:, :2], dtype=np.float64),
        np.ascontiguousarray(bench_case.faces_np, dtype=np.int64),
    )


@pytest.mark.benchmark(group="map_vertices_to_circle")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito", "igl")
def test_map_vertices_to_circle(bench_case: BenchCase) -> None:
    """
    Arc-length parametrization of the rim: driven by loop length, not by mesh size.

    These rims (268 and 384 vertices) take the one-block form: one launch where the lengths, a scan
    and the positions were three issues (CUDA 0.39x, CPU 0.48-0.49x at these lengths).
    """
    if bench_case.kind == "ordito":
        vertices = bench_case.vertices_wp
        loop, _loop_uv = _boundary(bench_case)
        circle = bench_case.run(lambda: od.parametrization.map_vertices_to_circle(vertices, loop))
        assert circle.size == loop.size
    else:
        vertices_np, _faces_np, loop_np = _igl_boundary(bench_case)
        circle_igl = bench_case.run(lambda: igl.map_vertices_to_circle(vertices_np, loop_np))
        assert circle_igl.shape[0] == loop_np.size


def _run_harmonic_pml(bench_case: BenchCase, order: int) -> None:
    """
    Time MeshLab's harmonic parametrization at ``k = 1``, the only order it actually honours.

    ``harm_function`` is a no-op in pymeshlab 2025.7 -- see the module docstring for the
    measurement. Higher orders are skipped rather than run, so the table cannot show a ``k=2`` row
    that is really solving ``k=1``.
    """
    if order != min(_HARMONIC_ORDERS):
        pytest.skip("MeshLab's harm_function is a no-op in 2025.7: identical output at every order")
    bench_case.run(
        lambda: bench_case.new_meshset_pml().compute_texcoord_parametrization_harmonic(
            harm_function=order
        )
    )


@pytest.mark.benchmark(group="harmonic")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito", "igl", "pymeshlab")
@pytest.mark.parametrize("order", _HARMONIC_ORDERS)
def test_harmonic(bench_case: BenchCase, order: int) -> None:
    """
    Fixed-boundary harmonic map, at the Laplacian and the much stiffer bilaplacian.

    **Declined (2026-10-07): solving ``k=2`` by a sparse Cholesky of the reduced system.** With the
    symbolic analysis on the device and paid by every call, a factored solve is 0.48x / 0.85x /
    1.15x the iteration on ``saddle_small`` / ``saddle`` / ``hemisphere``; it read faster only while
    ``ordito.cholesky`` kept each pattern's analysis across calls, a cache that is not
    kept. Off this axis, on ``saddle_graded``, the ``k=2`` system is past what
    any iteration converges on (condition number ~1e17): the solve is verified and falls back to a
    factorization after ``linalg.CG_FACTOR_AFTER_POLYNOMIAL_ROUNDS`` rounds, where it used to run
    its whole cap (13.5 s) and return a map 54 % of the range off (then 1 000 rounds, 105 ms; at
    64 rounds a 1.6 k-vertex graded ``k=2`` system 0.11x that and ``k=1`` on ``saddle_graded``
    0.65x, 2026-11-10). The verification costs ~0.1 ms on
    these rows (0.95x at ``k=1``, 0.99-1.0x at ``k=2``).

    **A factorization prepared on a ``Trimesh`` is the reuse path** (2026-10-07,
    ``FixedVertexSolver.factor``): it costs 9-16 ms once, after which each call fixing the same
    vertices is a factored solve of 0.25-0.37 ms -- 7-37x the one-shot iteration at ``k=1``, 21-69x
    at ``k=2`` (CUDA, min of 3x5 interleaved, ``saddle_small`` / ``saddle`` / ``hemisphere`` /
    ``saddle_graded``). These rows time the one-shot form, which keeps nothing.
    """
    if bench_case.kind == "pymeshlab":
        _run_harmonic_pml(bench_case, order)
        return
    if bench_case.kind == "ordito":
        vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
        loop, loop_uv = _boundary(bench_case)
        uv = bench_case.run(
            lambda: od.parametrization.harmonic(vertices, faces, loop, loop_uv, k=order)
        )
        assert uv.size == vertices.size
    else:
        vertices_np, faces_np, loop_np = _igl_boundary(bench_case)
        circle_np = igl.map_vertices_to_circle(vertices_np, loop_np)
        uv_igl = bench_case.run(
            lambda: igl.harmonic(vertices_np, faces_np, loop_np, circle_np, order)
        )
        assert uv_igl.shape[0] == vertices_np.shape[0]


@pytest.mark.benchmark(group="harmonic_conditioning")
@pytest.mark.benchaxis("quality")
@pytest.mark.benchlibs("ordito", "igl", "pymeshlab")
def test_harmonic_conditioning(bench_case: BenchCase) -> None:
    """
    The same harmonic solve on the same connectivity, well- and ill-conditioned.

    ``saddle`` and ``saddle_graded`` have identical vertex counts, face arrays and boundary loops;
    only the spacing differs. Any gap between these two rows is conditioning and nothing else --
    for ordito, CG iterations; for libigl, LDLT fill-in. The pymeshlab row wraps libigl's own
    solver, so it should track the ``igl`` row's *shape* and differ only by a constant; a pair that
    diverges here would mean MeshLab's boundary detection is doing something size-dependent.
    """
    if bench_case.kind == "pymeshlab":
        _run_harmonic_pml(bench_case, 1)
        return
    if bench_case.kind == "ordito":
        vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
        loop, loop_uv = _boundary(bench_case)
        uv = bench_case.run(lambda: od.parametrization.harmonic(vertices, faces, loop, loop_uv))
        assert uv.size == vertices.size
    else:
        vertices_np, faces_np, loop_np = _igl_boundary(bench_case)
        circle_np = igl.map_vertices_to_circle(vertices_np, loop_np)
        uv_igl = bench_case.run(lambda: igl.harmonic(vertices_np, faces_np, loop_np, circle_np, 1))
        assert uv_igl.shape[0] == vertices_np.shape[0]


@pytest.mark.benchmark(group="tutte")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito", "igl")
def test_tutte(bench_case: BenchCase) -> None:
    """
    Uniform-Laplacian embedding with the rim on the unit circle: ``harmonic`` with unit weights.

    libigl has no ``tutte``; its row is the reference the test compares against, the uniform
    Laplacian ``D - A`` from ``igl.adjacency_matrix`` handed to ``igl.min_quad_with_fixed`` --
    assembly and a direct solve inside the timed call, as ordito's row assembles and solves.
    """
    if bench_case.kind == "ordito":
        vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
        loop, loop_uv = _boundary(bench_case)
        uv = bench_case.run(lambda: od.parametrization.tutte(vertices, faces, loop, loop_uv))
        assert uv.size == vertices.size
        return
    vertices_np, faces_np, loop_np = _igl_boundary(bench_case)
    circle_np = igl.map_vertices_to_circle(vertices_np, loop_np)
    n_vertices = vertices_np.shape[0]
    zeros_np = np.zeros((n_vertices, 2))

    def tutte_igl() -> np.ndarray:
        # igl's binding types the matrix ``csc_matrix[int]``, which scipy-stubs' ``sum`` rejects.
        adjacency = cast("sp.csc_matrix[np.int64]", igl.adjacency_matrix(faces_np))
        degree = sp.diags(np.asarray(adjacency.sum(axis=1)).ravel().astype(np.float64))
        return np.asarray(
            igl.min_quad_with_fixed((degree - adjacency).tocsc(), zeros_np, loop_np, circle_np)
        )

    uv_igl = bench_case.run(tutte_igl)
    assert uv_igl.shape == (n_vertices, 2)


@pytest.mark.benchmark(group="arap")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito", "igl")
@pytest.mark.parametrize("iterations", _ARAP_ITERATIONS)
def test_arap(bench_case: BenchCase, iterations: int) -> None:
    """
    Local/global ARAP from a harmonic warm start: per-face SVD plus a CG solve per iteration.

    The patch meshes' warm-started solves are short (1-20 rounds) with the whole rim pinned, so
    these rows iterate on CUDA; ``arap_free_boundary`` has the long ones, which ``arap`` gives up
    for a factorization inside the first solve. The CPU factors before the first step.
    """
    if bench_case.kind == "ordito":
        vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
        loop, loop_uv = _boundary(bench_case)
        uv_init = _warm_start(bench_case)
        uv = bench_case.run(
            lambda: od.parametrization.arap(
                vertices, faces, loop, loop_uv, uv_init, max_iterations=iterations
            )
        )
        assert uv.size == vertices.size
    else:
        vertices_np, faces_np, loop_np = _igl_boundary(bench_case)
        circle_np = igl.map_vertices_to_circle(vertices_np, loop_np)
        uv_init_np = np.ascontiguousarray(
            igl.harmonic(vertices_np, faces_np, loop_np, circle_np, 1)
        )

        # ordito's ``arap`` rebuilds its operator on every call, so the igl side includes
        # ``arap_precomputation`` for a like-for-like comparison rather than solve-only.
        def run() -> np.ndarray:
            data = igl.ARAPData()
            data.max_iter = iterations
            igl.arap_precomputation(vertices_np, faces_np, 2, loop_np.astype(np.int32), data)
            return np.asarray(igl.arap_solve(circle_np, data, uv_init_np))

        uv_igl = bench_case.run(run)
        assert uv_igl.shape[0] == vertices_np.shape[0]


@pytest.mark.benchmark(group="arap_free_boundary")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito")
def test_arap_free_boundary(bench_case: BenchCase) -> None:
    """
    ``arap`` with two rim vertices pinned and the rest of the boundary free.

    Read against the ``arap`` group's ten iterations: with so few pins every global step is a long
    solve (40-70 rounds of the polynomial against 1-20), so the operator is factored once the first
    solve is seen to be one of them.
    """
    vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
    loop, _ = _boundary(bench_case)
    uv_init = _warm_start(bench_case)
    pins = wp.clone(odt.as_dense(loop[:2]))
    pins_uv = od.array.gather(uv_init, pins)
    uv = bench_case.run(lambda: od.parametrization.arap(vertices, faces, pins, pins_uv, uv_init))
    assert uv.size == vertices.size


@pytest.mark.benchmark(group="arap_direct")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito")
@pytest.mark.parametrize("start", ["harmonic", "tutte"])
@pytest.mark.parametrize("iterations", _ARAP_ITERATIONS)
def test_arap_direct(bench_case: BenchCase, start: str, iterations: int) -> None:
    """
    ``arap(solver="direct")``: the operator factored before the first global step.

    Read against the ``arap`` group. From the harmonic start the warm-started solves are short
    (1-20 rounds) and the factorization is mostly overhead; from a Tutte start every solve is tens
    of rounds, which ``"auto"`` finds out inside the first one: ``"direct"`` spares it those few
    rounds and the state that runs them.
    """
    vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
    loop, loop_uv = _boundary(bench_case)
    uv_init = (
        _warm_start(bench_case)
        if start == "harmonic"
        else od.parametrization.tutte(vertices, faces, loop, loop_uv)
    )
    uv = bench_case.run(
        lambda: od.parametrization.arap(
            vertices, faces, loop, loop_uv, uv_init, max_iterations=iterations, solver="direct"
        )
    )
    assert uv.size == vertices.size


_SLIM_IGL_ITERATIONS = 20
_slim_start_cache: dict[str, np.ndarray] = {}


def _slim_start(bench_case: BenchCase) -> np.ndarray:
    """
    Return SLIM's start, a Tutte disk scaled to the surface's area, per mesh, as ``float32`` values.

    libigl's uniform Laplacian with the rim on the unit circle (the ``tutte`` row's reference), so
    the reference rows, which hold no device, build it too; both libraries start from these values.
    """
    if bench_case.mesh_name not in _slim_start_cache:
        vertices_np, faces_np, loop_np = _igl_boundary(bench_case)
        circle_np = igl.map_vertices_to_circle(vertices_np, loop_np)
        adjacency = cast("sp.csc_matrix[np.int64]", igl.adjacency_matrix(faces_np))
        degree = sp.diags(np.asarray(adjacency.sum(axis=1)).ravel().astype(np.float64))
        disk_np = np.asarray(
            igl.min_quad_with_fixed(
                (degree - adjacency).tocsc(),
                np.zeros((vertices_np.shape[0], 2)),
                loop_np,
                circle_np,
            )
        )
        surface = 0.5 * np.asarray(igl.doublearea(vertices_np, faces_np)).sum()
        chart = 0.5 * np.abs(np.asarray(igl.doublearea(disk_np, faces_np))).sum()
        _slim_start_cache[bench_case.mesh_name] = (disk_np * np.sqrt(surface / chart)).astype(
            np.float32
        )
    return _slim_start_cache[bench_case.mesh_name]


@pytest.mark.benchmark(group="slim")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito", "igl")
def test_slim(bench_case: BenchCase) -> None:
    """
    Free-boundary symmetric Dirichlet SLIM from a Tutte disk scaled to the surface's area.

    ordito runs at its default tolerance, refactoring its proxy every eight iterations; libigl runs
    ``_SLIM_IGL_ITERATIONS`` iterations, each a factorization, from the same start, precomputation
    included as ordito builds its pattern on every call. Twenty is the count that lands as close
    to the converged chart as ordito's default stop (after a rigid alignment: 6e-4 to 7e-3 mean
    edges against 2e-3 to 1.6e-2 on the three patches; ten land 2e-2 to 6e-2 away).
    """
    start_np = _slim_start(bench_case)
    if bench_case.kind == "ordito":
        vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
        start = wp.array(start_np, dtype=wp.vec2, device=bench_case.device)
        uv = bench_case.run(lambda: od.parametrization.slim(vertices, faces, start))
        assert uv.size == vertices.size
    else:
        vertices_np = np.asfortranarray(bench_case.vertices_np, dtype=np.float64)
        faces_np = np.asfortranarray(bench_case.faces_np.reshape(-1, 3), dtype=np.int32)
        start_f64 = np.asfortranarray(start_np, dtype=np.float64)

        def run() -> np.ndarray:
            data = igl.slim_precompute(
                vertices_np,
                faces_np,
                start_f64,
                igl.MappingEnergyType.SYMMETRIC_DIRICHLET,
                np.zeros(0, dtype=np.int32),
                np.zeros((0, 2), dtype=np.float64, order="F"),
                0.0,
            )
            return np.asarray(igl.slim_solve(data, _SLIM_IGL_ITERATIONS))

        uv_igl = bench_case.run(run)
        assert uv_igl.shape[0] == vertices_np.shape[0]


@pytest.mark.benchmark(group="low_distortion_parametrization")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito")
def test_low_distortion_parametrization(bench_case: BenchCase) -> None:
    """
    Pin-free free-boundary ARAP chart through a coarse level, at the default cell.

    The cell is five mean edges, the ratio of the dental scan crops the method was written for:
    ``saddle_small`` (4 624 vertices) is under the 6 000-vertex default and iterates directly,
    ``saddle`` and ``hemisphere`` take the coarse level and its smoothing passes. No reference
    library computes this map (libigl's ARAP needs pins and a start), so the row is ordito's only.
    """
    vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
    uv = bench_case.run(lambda: od.parametrization.low_distortion_parametrization(vertices, faces))
    assert uv.size == vertices.size


@pytest.mark.benchmark(group="arap_parametrization")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito")
@pytest.mark.parametrize("init", ["harmonic", "tutte", "lscm"])
def test_arap_parametrization(bench_case: BenchCase, init: str) -> None:
    """
    Pin-free free-boundary ARAP chart from each start, iterated on the full mesh.

    Every call finds the longest boundary loop and checks the mesh is connected, solves the start
    and factors the full mesh's proximal system before iterating, all timed. ordito's only row, as
    above.
    """
    vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
    uv = bench_case.run(
        lambda: od.parametrization.arap_parametrization(
            vertices,
            faces,
            init=init,  # pyright: ignore[reportArgumentType]
        )
    )
    assert uv.size == vertices.size


@pytest.mark.benchmark(group="arap_parametrization_pinned")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito")
@pytest.mark.parametrize("init", ["harmonic", "tutte", "lscm"])
def test_arap_parametrization_pinned(bench_case: BenchCase, init: str) -> None:
    """
    ``arap_parametrization(pin_boundary=True)``: fixed-boundary ARAP iterated until it settles.

    The rim stays on the circle of the surface's area (LSCM's two pins where its start puts them).
    A harmonic start is the first solve of the ARAP operator's own factorization, so its row
    factors once where the others solve a start system first; read against ``arap`` and
    ``arap_direct`` for the same work split over two calls. ordito's only row.
    """
    vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
    uv = bench_case.run(
        lambda: od.parametrization.arap_parametrization(
            vertices,
            faces,
            init=init,  # pyright: ignore[reportArgumentType]
            pin_boundary=True,
        )
    )
    assert uv.size == vertices.size


@pytest.mark.benchmark(group="arap_parametrization_direct")
@pytest.mark.benchaxis("quality")
@pytest.mark.benchlibs("ordito")
@pytest.mark.parametrize("init", ["tutte", "lscm"])
def test_arap_parametrization_direct(bench_case: BenchCase, init: str) -> None:
    """
    ``arap_parametrization(solver="direct")``: a start solved on its own, factored at once.

    Read against the ``arap_parametrization_pinned`` (Tutte, pinned) and
    ``arap_parametrization`` (LSCM, free) groups: the starts the keyword governs, a free harmonic
    or Tutte one being solved over the iterations' own analysis under either value. On ``saddle``
    a Tutte start's verified iteration converges and ``"direct"`` only adds a factorization; on
    ``saddle_graded`` (same connectivity, graded spacing) it fails its check and ``"auto"``
    factors after it, so ``"direct"`` saves the failed rounds for the same chart. ordito's only
    row.
    """
    vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
    uv = bench_case.run(
        lambda: od.parametrization.arap_parametrization(
            vertices,
            faces,
            init=init,  # pyright: ignore[reportArgumentType]
            pin_boundary=init == "tutte",
            solver="direct",
        )
    )
    assert uv.size == vertices.size


@pytest.mark.benchmark(group="arap_parametrization_components")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito")
def test_arap_parametrization_components(bench_case: BenchCase) -> None:
    """
    Free ARAP charts of three pieces in one call: the patch, and two half-size copies beside it.

    The shape of a jaw's context components (one large, smaller ones), where the call issues one
    chart's launches for all three; read against three ``arap_parametrization`` (harmonic) rows of
    the pieces. Building the joined mesh is outside the timing. ordito's only row.
    """
    points_np = bench_case.vertices_np.astype(np.float32)
    corners_np = bench_case.faces_np.astype(np.int32)
    n = points_np.shape[0]
    extent = float(np.ptp(points_np, axis=0).max())
    copies = [points_np] + [0.5 * points_np + [2.0 * k * extent, 0.0, 0.0] for k in (1, 2)]
    device = bench_case.device
    vertices = wp.array(np.concatenate(copies), dtype=wp.vec3, device=device)
    faces = wp.array(
        np.concatenate([corners_np + k * n for k in range(3)]).ravel(),
        dtype=wp.int32,
        device=device,
    )
    uv, labels = bench_case.run(
        lambda: od.parametrization.arap_parametrization_components(vertices, faces)
    )
    assert uv.size == vertices.size
    assert labels.size == vertices.size


@pytest.mark.benchmark(group="slim_parametrization")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito")
@pytest.mark.parametrize("init", ["free", "harmonic", "tutte", "lscm"])
def test_slim_parametrization(bench_case: BenchCase, init: str) -> None:
    """
    The whole SLIM unwrap: the start built from the mesh, then ``slim`` from it, timed together.

    libigl's SLIM takes a start rather than building one; the ``slim`` group compares the
    iteration itself against it. ordito's only row.
    """
    vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
    uv = bench_case.run(
        lambda: od.parametrization.slim_parametrization(
            vertices,
            faces,
            init=init,  # pyright: ignore[reportArgumentType]
        )
    )
    assert uv.size == vertices.size


@pytest.mark.benchmark(group="lscm")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito", "igl", "pymeshlab")
def test_lscm(bench_case: BenchCase) -> None:
    """
    Free-boundary conformal map: two pins, so the free block is nearly the whole system.

    **Declined (2026-10-07): a sparse Cholesky of the reduced system.** With the analysis on the
    device and paid by every call it is 0.51x / 0.95x / 0.66x the iteration on ``saddle_small`` /
    ``saddle`` / ``hemisphere``, and 2.11x on ``saddle_graded`` (off this axis). The verified
    fallback does not take that 2.11x: on ``saddle_graded`` the iteration converges (855 rounds,
    backward error 1.7e-8), so its result is kept. A factorization prepared on a ``Trimesh``
    (``FixedVertexSolver.factor("lscm", pins)``, 11-18 ms once) makes each later call with the same
    pins 0.30-0.39 ms: 22x / 50x / 40x / 114x the one-shot iteration on the four meshes.

    **Declined (2026-12-01): ordering the free vertices and factoring the interleaved ``(u, v)``
    system as their pattern's 2 x 2 expansion** (``cholesky.sparse_cholesky_expanded``) in place of
    an ordering of the stacked system's own ``2 n`` rows: the same fill (within 0.5 %), but
    1.10-1.23x the build on ``saddle_small`` / ``saddle`` / ``hemisphere`` (CUDA): deriving the
    expansion's analysis costs more than the native ordering of twice the rows saves.
    """
    if bench_case.kind == "pymeshlab":  # MeshLab picks its own pins; there is no pin set to pass
        bench_case.run(
            lambda: (
                bench_case.new_meshset_pml()
            ).compute_texcoord_parametrization_least_squares_conformal_maps()
        )
        return
    if bench_case.kind == "ordito":
        vertices, faces = bench_case.vertices_wp, bench_case.faces_wp
        loop, _loop_uv = _boundary(bench_case)
        # LSCM needs only enough pins to kill the similarity freedom: two opposite loop vertices.
        loop_np = loop.numpy()
        pins_np = np.array([loop_np[0], loop_np[len(loop_np) // 2]], dtype=np.int32)
        pins = wp.array(pins_np, dtype=wp.int32, device=bench_case.device)
        pins_uv = wp.array(
            np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32),
            dtype=wp.vec2,
            device=bench_case.device,
        )
        uv = bench_case.run(lambda: od.parametrization.lscm(vertices, faces, pins, pins_uv))
        assert uv.size == vertices.size
    else:
        vertices_np, faces_np, loop_np = _igl_boundary(bench_case)
        pins_np = np.array([loop_np[0], loop_np[len(loop_np) // 2]], dtype=np.int64)
        pins_uv_np = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        uv_igl, _hessian = bench_case.run(
            lambda: igl.lscm(vertices_np, faces_np, pins_np, pins_uv_np)
        )
        assert uv_igl.shape[0] == vertices_np.shape[0]


@pytest.mark.benchmark(group="fixed_vertex_solver_factor")
@pytest.mark.benchaxis("patch")
@pytest.mark.benchlibs("ordito")
def test_fixed_vertex_solver_factor(bench_case: BenchCase) -> None:
    """
    ``FixedVertexSolver.factor`` for the harmonic map with the rim fixed: the reuse path's price.

    Every call assembles and factors the reduced system again (a held one is replaced), so one
    solver is timed throughout. Read against the ``harmonic`` group: this is paid once, after which
    each call fixing the same rim is a factored solve.
    """
    mesh = od.Trimesh(bench_case.vertices_wp, bench_case.faces_wp)
    solver = mesh.fixed_vertex_solver()
    loop, _loop_uv = _boundary(bench_case)
    factored = bench_case.run(lambda: solver.factor("harmonic", loop), rounds=3)
    assert factored
